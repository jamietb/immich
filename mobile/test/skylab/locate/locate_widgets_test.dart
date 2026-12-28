// SL-007 – View in timeline on screen: upstream's `Timeline` widget brought to one asset and
// the tile marked; the action as the viewer's menu runs it; the timeline of a partner for
// the occasion; what has no place in a timeline; and the way back.
//
// The timelines are lists held in memory behind upstream's `TimelineService`, the database
// lookups are the fake of the device database, and the screen the asset is opened from is a
// stand-in for the viewer: a page of the app's router with the timeline it was opened from in
// its provider scope, as the viewer has. The real viewer and the real database are driven on
// a simulator (integration_test/skylab/locate_ui_test.dart).

import 'dart:async';

import 'package:auto_route/auto_route.dart';
import 'package:easy_localization/easy_localization.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/constants/enums.dart';
import 'package:immich_mobile/constants/locales.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/config/app_config.dart';
import 'package:immich_mobile/domain/models/timeline.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/domain/utils/background_sync.dart';
import 'package:immich_mobile/domain/utils/event_stream.dart';
import 'package:immich_mobile/generated/codegen_loader.g.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/presentation/widgets/images/thumbnail_tile.widget.dart';
import 'package:immich_mobile/presentation/widgets/timeline/timeline.widget.dart';
import 'package:immich_mobile/providers/background_sync.provider.dart';
import 'package:immich_mobile/providers/infrastructure/settings.provider.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/providers/timeline/multiselect.provider.dart';
import 'package:immich_mobile/skylab/locate/locate_action.dart';
import 'package:immich_mobile/skylab/locate/locate_binding.dart';
import 'package:immich_mobile/skylab/locate/locate_highlight.dart';
import 'package:immich_mobile/skylab/locate/locate_model.dart';
import 'package:immich_mobile/skylab/locate/locate_providers.dart';
import 'package:immich_mobile/skylab/locate/locate_search.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/perf/performance.provider.dart';
import 'package:immich_mobile/skylab/search/search.providers.dart';
import 'package:immich_mobile/utils/action_button.utils.dart';
import 'package:mocktail/mocktail.dart';

import '../library/library_harness.dart';
import '../partner_search/helpers.dart';

const _stranger = '00000000-0000-4000-8000-0000000000f9';

/// A library held in memory: [perDay] assets of each owner on each of [days] days.
class _Library {
  _Library(Iterable<String> owners) {
    for (final owner in owners) {
      for (var d = 0; d < days; d++) {
        for (var i = 0; i < perDay; i++) {
          final taken = DateTime(2026, 6, 30, 9).subtract(Duration(days: d)).add(Duration(minutes: 11 * i));
          assets.add(
            RemoteAsset(
              id: '${_short(owner)}-$d-$i',
              name: 'IMG_${d}_$i.jpg',
              ownerId: owner,
              checksum: 'checksum-${_short(owner)}-$d-$i',
              type: i == 3 ? AssetType.video : AssetType.image,
              createdAt: taken,
              updatedAt: taken,
              width: 4000,
              height: 3000,
              durationMs: i == 3 ? 12000 : 0,
              isEdited: false,
            ),
          );
        }
      }
    }
  }

  static const days = 120;
  static const perDay = 7;
  final List<RemoteAsset> assets = [];

  /// How many pages each timeline made from this library has read.
  int pageReads = 0;

  static String _short(String owner) => owner.substring(owner.length - 2);

  RemoteAsset of(String owner, int day, int index) =>
      assets.firstWhere((asset) => asset.id == '${_short(owner)}-$day-$index');

  /// What a timeline of [owners] shows, in its order.
  List<RemoteAsset> shown(Set<String> owners) =>
      assets.where((asset) => owners.contains(asset.ownerId) && asset.visibility == AssetVisibility.timeline).toList()
        ..sort((a, b) => b.createdAt.compareTo(a.createdAt));

  TimelineQuery query(Set<String> owners, TimelineOrigin origin) {
    final list = shown(owners);
    final buckets = <Bucket>[];
    for (final asset in list) {
      final day = DateTime(asset.createdAt.year, asset.createdAt.month, asset.createdAt.day);
      if (buckets.isNotEmpty && (buckets.last as TimeBucket).date == day) {
        buckets[buckets.length - 1] = TimeBucket(date: day, assetCount: buckets.last.assetCount + 1);
      } else {
        buckets.add(TimeBucket(date: day, assetCount: 1));
      }
    }
    return (
      assetSource: (offset, count) async {
        pageReads++;
        return list.skip(offset).take(count).toList();
      },
      bucketSource: () => Stream.value(buckets),
      origin: origin,
    );
  }
}

/// Upstream's timeline factory over a [_Library].
class _Timelines extends Fake implements TimelineFactory {
  _Timelines(this.library);

  final _Library library;
  final List<List<String>> mainUsers = [];

  @override
  GroupAssetsBy get groupBy => GroupAssetsBy.day;

  @override
  TimelineService main(List<String> timelineUsers) {
    mainUsers.add(timelineUsers);
    return TimelineService(library.query(timelineUsers.toSet(), TimelineOrigin.main));
  }

  @override
  TimelineService fromAssets(List<BaseAsset> assets, TimelineOrigin type) => TimelineService((
    assetSource: (offset, count) async => assets.skip(offset).take(count).toList(),
    bucketSource: () => Stream.value(assets.isEmpty ? const [] : [Bucket(assetCount: assets.length)]),
    origin: type,
  ));
}

/// A sync that brings what the test says, when asked.
class _Sync extends Fake implements BackgroundSyncManager {
  int runs = 0;
  FutureOr<bool> Function()? onSync;

  @override
  Future<bool> syncRemote({bool enqueue = false}) async {
    runs++;
    return await onSync?.call() ?? true;
  }
}

/// Stands for the viewer: a page above the screen an asset was opened from, with that
/// screen's timeline in its scope, and a button that is the menu item.
class _Viewer extends StatelessWidget {
  const _Viewer({required this.asset, required this.origin});

  final BaseAsset asset;
  final TimelineService origin;

  @override
  Widget build(BuildContext context) {
    return ProviderScope(
      overrides: [timelineServiceProvider.overrideWithValue(origin)],
      child: Scaffold(
        backgroundColor: Colors.black,
        body: Center(
          child: Builder(
            builder: (context) => TextButton(
              key: const Key('view_in_timeline'),
              onPressed: () => skylabViewInTimeline(context, asset),
              child: Text(context.t.view_in_timeline),
            ),
          ),
        ),
      ),
    );
  }
}

void main() {
  late ScopeWidgetFixture fixture;
  late _Library library;
  late _Timelines timelines;
  late _Sync sync;
  late String me;
  var browseOnly = false;

  /// What a search would have found: assets from all over the library, in no order of time.
  late List<RemoteAsset> results;
  TimelineService? made;
  int resultReads = 0;

  /// The timeline of the results. Made when the screen first asks for it, as in the app: a
  /// service made before the test's clock runs never hears of its own buckets.
  TimelineService resultsService() => made ??= TimelineService((
    assetSource: (offset, count) async {
      resultReads++;
      return results.skip(offset).take(count).toList();
    },
    bucketSource: () => Stream.value([Bucket(assetCount: results.length)]),
    origin: TimelineOrigin.search,
  ));

  setUp(() async {
    fixture = await ScopeWidgetFixture.create();
    me = fixture.me;
    library = _Library([me, alexId, caseyId, _stranger]);
    timelines = _Timelines(library);
    sync = _Sync();
    browseOnly = false;
    fixture.local.assets.addAll(library.assets);
    resultReads = 0;
    results = [
      library.of(me, 3, 1),
      library.of(caseyId, 70, 2),
      library.of(me, 60, 4),
      library.of(alexId, 118, 6),
      library.of(_stranger, 10, 0),
      library.of(me, 119, 6),
      library.of(me, 0, 0),
      library.of(alexId, 30, 3),
    ];
    made = null;
    when(() => fixture.context.service.user.service.watch(any())).thenAnswer((_) => Stream.value(null));
  });

  tearDown(() async {
    await made?.dispose();
    await fixture.dispose();
  });

  List<Override> overrides() => [
    ...fixture.context.overrides,
    skylabLibraryScopeStoreProvider.overrideWithValue(fixture.store),
    skylabServerUrlProvider.overrideWithValue(testServerUrl),
    fixedDirectoryOverride(fixture.directory),
    skylabLocalSearchProvider.overrideWithValue(fixture.local),
    timelineFactoryProvider.overrideWithValue(timelines),
    timelineUsersProvider.overrideWith((ref) => Stream.value([alexId, me])),
    skylabOwnerLibraryProvider.overrideWithValue(
      (owners, groupBy) => library.query(owners.toSet(), TimelineOrigin.remoteAssets),
    ),
    skylabBrowseOnlyProvider.overrideWith((ref) => browseOnly),
    backgroundSyncProvider.overrideWithValue(sync),
    appConfigProvider.overrideWithValue(const AppConfig()),
  ];

  /// The app with one screen under its router: [home]. Returns the router.
  Future<StackRouter> pumpApp(
    WidgetTester tester,
    Widget home, {
    Size surface = const Size(390, 844),
    bool reducedMotion = false,
  }) async {
    tester.view.physicalSize = surface * 3;
    tester.view.devicePixelRatio = 3;
    tester.view.padding = const FakeViewPadding(top: 141, bottom: 102);
    addTearDown(tester.view.reset);
    final router = RootStackRouter.build(
      routes: [
        AutoRoute(initial: true, page: PageInfo('Home', builder: (_) => home)),
        AutoRoute(
          path: '/viewer',
          page: PageInfo(
            'Viewer',
            builder: (data) => _Viewer(asset: data.argsAs<BaseAsset>(), origin: resultsService()),
          ),
        ),
      ],
    );
    await tester.pumpWidget(
      EasyLocalization(
        supportedLocales: locales.values.toList(),
        path: translationsPath,
        startLocale: locales.values.first,
        fallbackLocale: locales.values.first,
        saveLocale: false,
        useFallbackTranslations: true,
        assetLoader: const CodegenLoader(),
        child: ProviderScope(
          overrides: overrides(),
          child: Builder(
            builder: (context) => MaterialApp.router(
              debugShowCheckedModeBanner: false,
              localizationsDelegates: context.localizationDelegates,
              supportedLocales: context.supportedLocales,
              locale: context.locale,
              builder: (context, child) => MediaQuery(
                data: MediaQuery.of(context).copyWith(disableAnimations: reducedMotion),
                child: child!,
              ),
              routerConfig: router.config(),
            ),
          ),
        ),
      ),
    );
    // As after a start of the app: the stored choice of libraries is read.
    final container = ProviderScope.containerOf(tester.element(find.byType(MaterialApp)));
    container.read(skylabLibraryPrefsProvider);
    await tester.pump();
    await tester.pump();
    return router;
  }

  /// Time passes in frames, as on a device; nothing may go wrong on the way. (A ring that
  /// beats never settles.)
  Future<void> frames(WidgetTester tester, [int count = 12]) async {
    for (var i = 0; i < count; i++) {
      await tester.pump(const Duration(milliseconds: 50));
    }
    expect(tester.takeException(), isNull);
  }

  /// How [request] ended. Frames pass while it runs: a timeline moves between frames.
  Future<LocateResult> finished(WidgetTester tester, LocateRequest request) async {
    LocateResult? result;
    unawaited(request.done.then((value) => result = value));
    for (var i = 0; i < 80 && result == null; i++) {
      await tester.pump(const Duration(milliseconds: 50));
    }
    expect(result, isNotNull, reason: 'the search ended');
    await frames(tester, 2);
    return result!;
  }

  /// The screen an asset is opened from: a grid of search results.
  Widget resultsPage() => Scaffold(
    appBar: AppBar(title: const Text('Results')),
    body: ProviderScope(
      overrides: [timelineServiceProvider.overrideWith((ref) => resultsService())],
      child: const Timeline(key: Key('results'), appBar: null, groupBy: GroupAssetsBy.none, withScrubber: false),
    ),
  );

  /// The app's main timeline as a screen.
  Widget mainPage() => const Scaffold(
    body: Timeline(
      key: Key('main'),
      appBar: SliverAppBar(floating: true, title: Text('Photos')),
    ),
  );

  Finder tileOf(BaseAsset asset, {Finder? within}) {
    final tile = find.byWidgetPredicate(
      (widget) => widget is ThumbnailTile && widget.asset?.remoteId == asset.remoteId,
    );
    return within == null ? tile : find.descendant(of: within, matching: tile);
  }

  final ring = find.byKey(const Key('skylab_locate_ring'));
  final located = find.byKey(const Key('skylab_locate_timeline'));
  final refusal = find.byKey(const Key('skylab_locate_refusal'));

  /// The asset whose tile carries the ring.
  String? ringedAsset(WidgetTester tester) {
    final tiles = find.ancestor(of: ring, matching: find.byType(ThumbnailTile));
    return tiles.evaluate().isEmpty ? null : tester.widget<ThumbnailTile>(tiles.first).asset?.remoteId;
  }

  ScrollPosition positionOf(WidgetTester tester, Finder timeline) =>
      tester.state<ScrollableState>(find.descendant(of: timeline, matching: find.byType(Scrollable)).first).position;

  group('a timeline on screen', () {
    Future<LocateResult> ask(WidgetTester tester, RemoteAsset asset, {TimelineService? service}) async {
      final container = ProviderScope.containerOf(tester.element(find.byType(Timeline)));
      final request = LocateRequest(
        key: LocateKey.remote(asset.id),
        day: FakeLocalSearch.dayOf(asset.createdAt),
        createdAt: asset.createdAt,
      );
      EventStream.shared.emit(LocateInTimelineEvent(service ?? container.read(timelineServiceProvider), request));
      await frames(tester, 2);
      if (!request.taken) {
        request.abandon();
      }
      return finished(tester, request);
    }

    testWidgets('jumps to the asset, in the middle of what is visible, and marks its tile', (tester) async {
      await pumpApp(tester, mainPage());
      await frames(tester);
      final timeline = find.byKey(const Key('main'));
      final target = library.of(me, 60, 4);
      expect(tileOf(target), findsNothing, reason: 'two months down: not built, not read');
      final readsBefore = library.pageReads;

      final result = await ask(tester, target);

      expect(result.found, isTrue);
      expect(result.index, library.shown({me, alexId}).indexOf(target));
      expect(result.reads, 1);
      expect(library.pageReads - readsBefore, lessThanOrEqualTo(2), reason: 'the day, and nothing on the way to it');
      expect(tileOf(target), findsOneWidget);
      expect(ringedAsset(tester), target.id);
      expect(ring, findsOneWidget, reason: 'one tile, not its neighbours');

      // In the middle of what is visible between the status bar and the bottom edge.
      final tile = tester.getRect(tileOf(target));
      final view = tester.getRect(timeline);
      final middle = (view.top + 47 + view.bottom - 34) / 2;
      expect((tile.center.dy - middle).abs(), lessThan(tile.height), reason: '$tile in $view');

      // Marked, and nothing else: not selected, not opened.
      final container = ProviderScope.containerOf(tester.element(timeline));
      expect(container.read(multiSelectProvider).selectedAssets, isEmpty);
      expect(container.read(multiSelectProvider).isEnabled, isFalse);
      expect(find.byKey(const Key('view_in_timeline')), findsNothing);

      // The ring goes by itself.
      await tester.pump(kLocateHighlightFor);
      await tester.pump();
      expect(ring, findsNothing);
      expect(tileOf(target), findsOneWidget, reason: 'the timeline stays where it is');
    });

    testWidgets('the newest and the oldest asset: as far as the timeline goes, and marked', (tester) async {
      await pumpApp(tester, mainPage());
      await frames(tester);
      final position = positionOf(tester, find.byKey(const Key('main')));
      final shown = library.shown({me, alexId});

      expect((await ask(tester, shown.last)).index, shown.length - 1);
      expect(ringedAsset(tester), shown.last.id);
      expect(position.pixels, position.maxScrollExtent);

      expect((await ask(tester, shown.first)).index, 0);
      expect(ringedAsset(tester), shown.first.id);
      expect(position.pixels, 0);
    });

    testWidgets('a wide screen with more tiles in a row: the same asset, in view', (tester) async {
      await pumpApp(tester, mainPage(), surface: const Size(1366, 1024));
      await frames(tester);
      final target = library.of(alexId, 100, 2);

      final result = await ask(tester, target);

      expect(result.found, isTrue);
      expect(ringedAsset(tester), target.id);
      final tile = tester.getRect(tileOf(target));
      expect(tile.top, greaterThanOrEqualTo(0));
      expect(tile.bottom, lessThanOrEqualTo(1024));
    });

    testWidgets('an asset the timeline does not show: its day comes into view and nothing is marked', (tester) async {
      await pumpApp(tester, mainPage());
      await frames(tester);
      // Casey shares outside the timeline: the day is there, the asset is not.
      final absent = library.of(caseyId, 60, 4);

      final result = await ask(tester, absent);

      expect(result.end, LocateEnd.notInItsDay);
      expect(ring, findsNothing);
      expect(tileOf(absent), findsNothing);
      expect(tileOf(library.of(me, 60, 6)), findsOneWidget, reason: 'the day it was taken on');
    });

    testWidgets('a request for another timeline moves nothing', (tester) async {
      await pumpApp(tester, mainPage());
      await frames(tester);
      final position = positionOf(tester, find.byKey(const Key('main')));

      final result = await ask(tester, library.of(me, 60, 4), service: resultsService());

      expect(result.end, LocateEnd.cancelled);
      expect(position.pixels, 0);
      expect(ring, findsNothing);
    });

    testWidgets('with reduced motion the ring stands still', (tester) async {
      await pumpApp(tester, mainPage(), reducedMotion: true);
      await frames(tester);

      await ask(tester, library.of(me, 60, 4));

      expect(ring, findsOneWidget);
      double width() {
        final inner = tester.widget<DecoratedBox>(find.descendant(of: ring, matching: find.byType(DecoratedBox)));
        return (inner.decoration as BoxDecoration).border!.top.width;
      }

      final before = width();
      await tester.pump(const Duration(milliseconds: 250));
      expect(width(), before, reason: 'no beat');
      await tester.pump(kLocateHighlightFor);
      await tester.pump();
      expect(ring, findsNothing);
    });

    testWidgets('a timeline that goes away ends the search, and no timer is left behind', (tester) async {
      await pumpApp(tester, mainPage());
      await frames(tester);
      final container = ProviderScope.containerOf(tester.element(find.byType(Timeline)));
      final request = LocateRequest(
        key: const LocateKey.remote('nowhere'),
        day: '2026-06-30',
        createdAt: DateTime(2026, 6, 30),
      );
      EventStream.shared.emit(LocateInTimelineEvent(container.read(timelineServiceProvider), request));
      await tester.pumpWidget(const SizedBox());

      expect((await finished(tester, request)).found, isFalse);
    });
  });

  group('from an asset that is open', () {
    Future<StackRouter> open(WidgetTester tester, RemoteAsset asset, {Size surface = const Size(390, 844)}) async {
      final router = await pumpApp(tester, resultsPage(), surface: surface);
      await frames(tester);
      unawaited(router.push(PageRouteInfo<Object>('Viewer', args: asset)));
      await frames(tester);
      expect(find.byKey(const Key('view_in_timeline')), findsOneWidget);
      return router;
    }

    Future<void> choose(WidgetTester tester) async {
      await tester.tap(find.byKey(const Key('view_in_timeline')));
      await frames(tester, 30);
    }

    testWidgets('the asset is shown in the app\'s timeline, above the screen it was opened from', (tester) async {
      final target = library.of(me, 60, 4);
      final router = await open(tester, target);
      final prefsBefore = tester.container.read(skylabLibraryPrefsProvider).prefs;
      final readsBefore = resultReads;

      await choose(tester);

      // The viewer is gone, the timeline is there, and the asset is in it, marked.
      expect(find.byKey(const Key('view_in_timeline')), findsNothing);
      expect(located, findsOneWidget);
      expect(find.text(tester.t.skylab_locate_title), findsOneWidget);
      expect(tileOf(target, within: located), findsOneWidget);
      expect(ringedAsset(tester), target.id);
      expect(find.byKey(const Key('skylab_locate_scope')), findsNothing, reason: 'the libraries the app shows');
      expect(find.byKey(const Key('skylab_locate_progress')), findsNothing);
      expect(timelines.mainUsers.last, [alexId, me]);
      // Around it: what was taken the same day and the days before and after.
      expect(tileOf(library.of(me, 60, 3), within: located), findsOneWidget);
      expect(tileOf(library.of(alexId, 60, 4), within: located), findsOneWidget);
      // It can be browsed from there.
      await tester.drag(located, const Offset(0, -900));
      await frames(tester);
      expect(tileOf(library.of(me, 62, 0), within: located), findsOneWidget);

      // Back: the results as they were, and the asset that was looked at marked among them.
      await router.maybePop();
      await frames(tester, 20);
      expect(located, findsNothing);
      expect(find.byKey(const Key('results')), findsOneWidget);
      expect(find.byKey(const Key('view_in_timeline')), findsNothing, reason: 'the viewer was closed, not kept below');
      expect(tileOf(target), findsOneWidget);
      expect(ringedAsset(tester), target.id);
      expect(resultReads, readsBefore, reason: 'nothing was fetched again');
      expect(tester.container.read(skylabLibraryPrefsProvider).prefs, prefsBefore);

      await tester.pump(kLocateReturnHighlight);
      await tester.pump();
      expect(ring, findsNothing);
    });

    testWidgets('the oldest asset of all: the timeline stands at its end, and nothing moves when the search is over', (
      tester,
    ) async {
      // At the end of a timeline a change of its height moves it during layout, and upstream's
      // scrubber answers a scroll that starts there by writing state (an assertion in a debug
      // build). So the page must not change the timeline's height once it stands at the asset.
      final target = library.shown({me, alexId}).last;
      results = [target, ...results];
      await open(tester, target);

      await choose(tester);

      expect(ringedAsset(tester), target.id);
      final position = positionOf(tester, located);
      expect(position.pixels, position.maxScrollExtent);
      final height = tester.getSize(located).height;
      await frames(tester, 40);
      expect(tester.getSize(located).height, height);
      expect(position.pixels, position.maxScrollExtent);
      expect(find.byKey(const Key('skylab_locate_progress')), findsNothing);
    });

    testWidgets('back at once, while the asset is still marked in the timeline: it is marked where it came from', (
      tester,
    ) async {
      final target = library.of(me, 3, 1);
      final router = await open(tester, target);
      await tester.tap(find.byKey(const Key('view_in_timeline')));
      for (var i = 0; i < 60 && !tester.any(ring); i++) {
        await tester.pump(const Duration(milliseconds: 20));
      }
      expect(ringedAsset(tester), target.id);
      expect(find.descendant(of: located, matching: ring), findsOneWidget);

      await router.maybePop();
      await frames(tester, 12);

      expect(located, findsNothing);
      expect(find.descendant(of: find.byKey(const Key('results')), matching: ring), findsOneWidget);
      expect(ringedAsset(tester), target.id);
    });

    testWidgets('a partner in the timeline is found in the same timeline', (tester) async {
      final target = library.of(alexId, 118, 6);
      await open(tester, target);

      await choose(tester);

      expect(tileOf(target, within: located), findsOneWidget);
      expect(ringedAsset(tester), target.id);
      expect(find.byKey(const Key('skylab_locate_scope')), findsNothing);
    });

    testWidgets('a partner outside the timeline: that library for the occasion, and the choice for the app untouched', (
      tester,
    ) async {
      final target = library.of(caseyId, 70, 2);
      final router = await open(tester, target);
      final prefsBefore = tester.container.read(skylabLibraryPrefsProvider).prefs;
      final stored = await fixture.remembered();

      await choose(tester);

      expect(tileOf(target, within: located), findsOneWidget);
      expect(ringedAsset(tester), target.id);
      expect(
        tester.textOf('skylab_locate_scope'),
        tester.t.skylab_locate_scope_partner(user: 'Casey Hidden'),
        reason: 'says whose library this is',
      );
      // Casey's library alone: nothing of the user's or of anybody else's around it.
      final owners = {
        for (final tile in tester.widgetList<ThumbnailTile>(
          find.descendant(of: located, matching: find.byType(ThumbnailTile)),
        ))
          (tile.asset as RemoteAsset?)?.ownerId,
      };
      expect(owners, {caseyId});

      // Nothing was changed for the app, here or on the server.
      expect(tester.container.read(skylabLibraryPrefsProvider).prefs, prefsBefore);
      expect(await fixture.remembered(), stored);
      verifyNever(
        () => fixture.context.service.partner.service.update(
          sharedById: any(named: 'sharedById'),
          sharedWithId: any(named: 'sharedWithId'),
          inTimeline: any(named: 'inTimeline'),
        ),
      );

      await router.maybePop();
      await frames(tester, 20);
      expect(located, findsNothing);
      expect(tester.container.read(skylabLibraryPrefsProvider).prefs, prefsBefore);
    });

    testWidgets('a partner who stops sharing while the timeline is open: it empties and says so', (tester) async {
      await open(tester, library.of(caseyId, 70, 2));
      await choose(tester);
      expect(find.descendant(of: located, matching: find.byType(ThumbnailTile)), findsWidgets);

      fixture.directory.replace(fixture.directoryWith([partnerLibrary(alexId, 'Alex Partner')]));
      await frames(tester, 20);

      expect(find.descendant(of: located, matching: find.byType(ThumbnailTile)), findsNothing);
      expect(tester.textOf('skylab_locate_scope'), tester.t.skylab_locate_scope_partner_gone);
    });

    testWidgets('the app limited to a partner: the user\'s own asset is shown in the user\'s own library', (
      tester,
    ) async {
      await fixture.remember(LibraryPreferences(global: LibraryScope.custom(const {alexId})));
      final target = library.of(me, 3, 1);
      await open(tester, target);
      final prefsBefore = tester.container.read(skylabLibraryPrefsProvider).prefs;
      expect(prefsBefore.global, LibraryScope.custom(const {alexId}));

      await choose(tester);

      expect(ringedAsset(tester), target.id);
      expect(tester.textOf('skylab_locate_scope'), tester.t.skylab_locate_scope_own);
      expect(timelines.mainUsers.last, [me]);
      expect(tester.container.read(skylabLibraryPrefsProvider).prefs, prefsBefore);
    });

    testWidgets('an asset of somebody who shares no library is explained, and the viewer stays', (tester) async {
      final target = library.of(_stranger, 10, 0);
      await open(tester, target);

      await tester.tap(find.byKey(const Key('view_in_timeline')));
      // The owner's name is looked for, for a moment, before the explanation.
      await tester.pump(const Duration(milliseconds: 100));
      await tester.pump(const Duration(seconds: 3));
      await frames(tester);

      expect(refusal, findsOneWidget);
      expect(find.text(tester.t.skylab_locate_why_album_only), findsOneWidget);
      expect(located, findsNothing);
      expect(fixture.local.placementOwners, isEmpty, reason: 'nothing of it was looked up');

      await tester.tap(find.text(tester.t.ok));
      await frames(tester);
      expect(refusal, findsNothing);
      expect(find.byKey(const Key('view_in_timeline')), findsOneWidget, reason: 'still looking at the asset');
    });

    for (final (state, text) in [
      (AssetVisibility.archive, (Translations t) => t.skylab_locate_why_archived),
      (AssetVisibility.locked, (Translations t) => t.skylab_locate_why_locked),
      (AssetVisibility.hidden, (Translations t) => t.skylab_locate_why_hidden),
    ]) {
      testWidgets('an asset that is ${state.name} is explained and left as it is', (tester) async {
        final original = library.of(me, 60, 4);
        final changed = RemoteAsset(
          id: original.id,
          name: original.name,
          ownerId: original.ownerId,
          checksum: original.checksum,
          type: original.type,
          createdAt: original.createdAt,
          updatedAt: original.updatedAt,
          visibility: state,
          isEdited: false,
        );
        fixture.local.assets
          ..removeWhere((asset) => asset.id == original.id)
          ..add(changed);
        await open(tester, changed);

        await choose(tester);

        expect(refusal, findsOneWidget);
        expect(find.text(text(tester.t)), findsOneWidget);
        expect(located, findsNothing);
        expect(fixture.local.assets.firstWhere((asset) => asset.id == original.id).visibility, state);
      });
    }

    testWidgets('an asset behind another in a stack: the stack is marked, and said to be', (tester) async {
      final primary = library.of(me, 60, 4);
      final member = RemoteAsset(
        id: 'member-of-stack',
        name: 'IMG_member.jpg',
        ownerId: me,
        checksum: 'checksum-member',
        type: AssetType.image,
        createdAt: primary.createdAt.add(const Duration(days: 2)),
        updatedAt: primary.createdAt,
        stackId: 'stack-1',
        isEdited: false,
      );
      fixture.local.assets
        ..removeWhere((asset) => asset.id == primary.id)
        ..addAll([
          RemoteAsset(
            id: primary.id,
            name: primary.name,
            ownerId: me,
            checksum: primary.checksum,
            type: primary.type,
            createdAt: primary.createdAt,
            updatedAt: primary.updatedAt,
            stackId: 'stack-1',
            isEdited: false,
          ),
          member,
        ]);
      fixture.local.stackPrimaries['stack-1'] = primary.id;
      await open(tester, member);

      await choose(tester);

      expect(ringedAsset(tester), primary.id);
      expect(tester.textOf('skylab_locate_stack'), tester.t.skylab_locate_in_stack);
    });

    testWidgets('an asset the device does not hold yet: one sync, then the timeline', (tester) async {
      final target = library.of(me, 60, 4);
      fixture.local.assets.removeWhere((asset) => asset.id == target.id);
      final arrived = Completer<bool>();
      sync.onSync = () => arrived.future;
      await open(tester, target);

      await tester.tap(find.byKey(const Key('view_in_timeline')));
      await frames(tester);
      expect(find.byKey(const Key('skylab_locate_syncing')), findsOneWidget);
      expect(find.text(tester.t.skylab_locate_syncing), findsOneWidget);
      expect(sync.runs, 1);

      fixture.local.assets.add(target);
      arrived.complete(true);
      await frames(tester, 30);

      expect(find.byKey(const Key('skylab_locate_syncing')), findsNothing);
      expect(ringedAsset(tester), target.id);
      expect(sync.runs, 1, reason: 'one sync, not a loop of them');
    });

    testWidgets('the sync that looks for it can be given up, and one that brings nothing is said so', (tester) async {
      final target = library.of(me, 60, 4);
      fixture.local.assets.removeWhere((asset) => asset.id == target.id);
      final never = Completer<bool>();
      sync.onSync = () => never.future;
      await open(tester, target);

      await tester.tap(find.byKey(const Key('view_in_timeline')));
      await frames(tester);
      await tester.tap(find.text(tester.t.cancel));
      await frames(tester);
      expect(find.byKey(const Key('skylab_locate_syncing')), findsNothing);
      expect(refusal, findsNothing);
      expect(located, findsNothing);
      expect(find.byKey(const Key('view_in_timeline')), findsOneWidget);
      never.complete(false);
      await frames(tester);
      expect(located, findsNothing, reason: 'given up is given up');

      // Once more, with a sync that ends without the asset.
      sync.onSync = () => true;
      await tester.tap(find.byKey(const Key('view_in_timeline')));
      await frames(tester, 20);
      expect(refusal, findsOneWidget);
      expect(find.text(tester.t.skylab_locate_why_not_synchronised), findsOneWidget);
      expect(sync.runs, 2);
    });

    testWidgets('on a tablet in landscape: the same, and back works', (tester) async {
      final target = library.of(me, 119, 6);
      final router = await open(tester, target, surface: const Size(1366, 1024));

      await choose(tester);

      expect(ringedAsset(tester), target.id);
      final tile = tester.getRect(tileOf(target, within: located));
      expect(tile.bottom, lessThanOrEqualTo(1024));
      await router.maybePop();
      await frames(tester, 20);
      expect(find.byKey(const Key('results')), findsOneWidget);
      expect(located, findsNothing);
    });
  });

  group('the menu item', () {
    ActionButtonContext menu(
      BaseAsset asset, {
      required TimelineOrigin origin,
      bool isOwner = true,
      bool locked = false,
      bool archived = false,
    }) => ActionButtonContext(
      asset: asset,
      isOwner: isOwner,
      isArchived: archived,
      isStacked: false,
      isInLockedView: locked,
      currentAlbum: null,
      advancedTroubleshooting: false,
      source: ActionSource.viewer,
      timelineOrigin: origin,
    );

    test('is offered wherever an asset with a place in a timeline is opened, whoever owns it', () {
      final own = library.of(me, 1, 1);
      final partners = library.of(caseyId, 1, 1);
      for (final origin in TimelineOrigin.values) {
        final expected = !const {
          TimelineOrigin.trash,
          TimelineOrigin.archive,
          TimelineOrigin.lockedFolder,
        }.contains(origin);
        expect(ActionButtonType.viewInTimeline.shouldShow(menu(own, origin: origin)), expected, reason: origin.name);
        expect(
          ActionButtonType.viewInTimeline.shouldShow(menu(partners, origin: origin, isOwner: false)),
          expected,
          reason: 'a partner\'s, from ${origin.name}',
        );
      }
      expect(
        ActionButtonType.viewInTimeline.shouldShow(menu(own, origin: TimelineOrigin.search, locked: true)),
        isFalse,
      );
    });

    testWidgets('has upstream\'s label and a calendar, and is in the viewer\'s menu', (tester) async {
      expect(ActionButtonBuilder.defaultViewerKebabMenuOrder, contains(ActionButtonType.viewInTimeline));
      expect(ActionButtonBuilder.defaultViewerBottomBarButtons, isNot(contains(ActionButtonType.viewInTimeline)));

      final context = menu(library.of(alexId, 1, 1), origin: TimelineOrigin.search, isOwner: false);
      await pumpApp(
        tester,
        Scaffold(
          body: Builder(
            builder: (buildContext) => ActionButtonType.viewInTimeline.buildButton(context, buildContext, false, true),
          ),
        ),
      );
      await frames(tester);

      expect(find.text('View in timeline'), findsOneWidget);
      expect(find.byIcon(Icons.calendar_month_outlined), findsOneWidget);
    });
  });
}
