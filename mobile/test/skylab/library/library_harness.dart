// Shared set-up for the SL-002 tests: a signed-in account whose stored library
// choices, partner list, device database and timeline factory the test controls.

import 'dart:async';

import 'package:drift/drift.dart' hide Column;
import 'package:drift/native.dart';
import 'package:easy_localization/easy_localization.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/constants/locales.dart';
import 'package:immich_mobile/data/db/main/database.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/timeline.model.dart';
import 'package:immich_mobile/domain/models/user.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/generated/codegen_loader.g.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/providers/infrastructure/settings.provider.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/providers/infrastructure/user.provider.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope_store.dart';
import 'package:immich_mobile/skylab/search/search.providers.dart';
import 'package:mocktail/mocktail.dart';

import '../../service.mocks.dart';
import '../../unit/presentation/presentation_context.dart';
import '../partner_search/helpers.dart';

const testServerUrl = 'https://home.example';

/// A store whose first read can be held back, to stand for the moments after launch.
class GatedStore implements LibraryScopeStore {
  final MemoryLibraryScopeStore _inner = MemoryLibraryScopeStore();
  Completer<void>? _gate;

  /// Makes every read wait until [release] is called.
  void hold() => _gate = Completer<void>();

  void release() => _gate?.complete();

  @override
  Future<LibraryPreferences?> read(String accountKey) async {
    await _gate?.future;
    return _inner.read(accountKey);
  }

  @override
  Future<void> write(String accountKey, LibraryPreferences preferences) => _inner.write(accountKey, preferences);
}

/// Stands in for upstream's timeline factory and records what it was asked for.
class FakeTimelineFactory extends Fake implements TimelineFactory {
  /// The owner lists upstream's main timeline was built for.
  final List<List<String>> mainUsers = [];

  /// The origins of the timelines built from a fixed list, with the list.
  final List<(List<BaseAsset>, TimelineOrigin)> fixedLists = [];

  final List<TimelineService> services = [];

  @override
  GroupAssetsBy get groupBy => GroupAssetsBy.month;

  TimelineService _service(TimelineOrigin origin, List<BaseAsset> assets) {
    final service = TimelineService((
      assetSource: (int index, int count) async => assets.skip(index).take(count).toList(),
      bucketSource: () => Stream.value([Bucket(assetCount: assets.length)]),
      origin: origin,
    ));
    services.add(service);
    return service;
  }

  @override
  TimelineService main(List<String> timelineUsers) {
    mainUsers.add(timelineUsers);
    return _service(TimelineOrigin.main, const []);
  }

  @override
  TimelineService fromAssets(List<BaseAsset> assets, TimelineOrigin type) {
    fixedLists.add((assets, type));
    return _service(type, assets);
  }
}

UserDto ownerDto({String id = ownerId, String name = 'Olivia Owner'}) =>
    UserDto(id: id, email: 'olivia@skylab.test', name: name, profileChangedAt: DateTime.utc(2026, 1, 1));

/// A signed-in account in a plain [ProviderContainer].
class LibraryHarness {
  final MockUserService userService = MockUserService();
  final StreamController<UserDto?> users = StreamController<UserDto?>.broadcast();
  final GatedStore store = GatedStore();
  final FakeLocalSearch local = FakeLocalSearch();
  final FakeTimelineFactory timelines = FakeTimelineFactory();
  late final FixedDirectory directory;
  late final ProviderContainer container;

  /// [stored] is what the account chose in an earlier session. With [holdStore]
  /// the stored choices are not read until [GatedStore.release]. [directory]
  /// defaults to Alex and Blake in the timeline and Casey hidden from it.
  LibraryHarness._(LibraryDirectory? initialDirectory) {
    directory = FixedDirectory(initialDirectory);
    when(() => userService.tryGetMyUser()).thenReturn(ownerDto());
    when(() => userService.watchMyUser()).thenAnswer((_) => users.stream);
    when(() => userService.watch(any())).thenAnswer((_) => const Stream.empty());
    container = ProviderContainer(overrides: overrides);
  }

  static Future<LibraryHarness> create({
    LibraryPreferences? stored,
    bool holdStore = false,
    bool directoryKnown = true,
    LibraryDirectory? directory,
  }) async {
    final harness = LibraryHarness._(directoryKnown ? (directory ?? standardDirectory()) : null);
    if (stored != null) {
      await harness.store.write(libraryScopeAccountKey(serverUrl: testServerUrl, userId: ownerId), stored);
    }
    if (holdStore) {
      harness.store.hold();
    }
    // Start reading the stored choices, as the first screen does.
    harness.container.listen(skylabLibraryPrefsProvider, (_, _) {});
    if (!holdStore) {
      await harness.notifier.ready;
    }
    return harness;
  }

  List<Override> get overrides => [
    userServiceProvider.overrideWithValue(userService),
    currentUserProvider.overrideWith((ref) => CurrentUserProvider(userService)),
    skylabLibraryScopeStoreProvider.overrideWithValue(store),
    skylabServerUrlProvider.overrideWithValue(testServerUrl),
    fixedDirectoryOverride(directory),
    skylabLocalSearchProvider.overrideWithValue(local),
    timelineFactoryProvider.overrideWithValue(timelines),
  ];

  LibraryPrefsNotifier get notifier => container.read(skylabLibraryPrefsProvider.notifier);

  /// Lets the held-back stored choices arrive.
  Future<void> finishLoading() async {
    store.release();
    await notifier.ready;
    await pumpEventQueue();
  }

  Future<void> dispose() async {
    container.dispose();
    await users.close();
  }
}

/// A surface as wide as a phone and tall enough to show a whole library sheet at once.
const tallPhone = Size(390, 2400);

/// A router with one page. A `Timeline` and the bottom sheets listen for the
/// back button through the app's router, so the widget under test needs one.
class SinglePageDelegate extends RouterDelegate<Object> with ChangeNotifier, PopNavigatorRouterDelegateMixin<Object> {
  SinglePageDelegate(this.child);

  final Widget child;

  @override
  final GlobalKey<NavigatorState> navigatorKey = GlobalKey<NavigatorState>();

  @override
  Widget build(BuildContext context) => Navigator(
    key: navigatorKey,
    pages: [MaterialPage<void>(child: child)],
    onDidRemovePage: (_) {},
  );

  @override
  Future<void> setNewRoutePath(Object configuration) async {}
}

/// Pumps [widget] in an app shell with every override in ONE [ProviderScope].
/// Riverpod only lets a nested scope override a provider when all of its
/// dependents declare that, which app providers do not.
///
/// The surface is phone-sized by default, because lazy lists need one. The test
/// font is twice as wide as a real one, so a sheet that fits a phone does not fit
/// here: [tallPhone] lays a whole sheet out without scrolling.
Future<void> pumpInOneScope(
  WidgetTester tester,
  Widget widget,
  List<Override> overrides, {
  ThemeData? theme,
  Size surface = const Size(390, 844),
}) async {
  tester.view.physicalSize = surface * 3;
  tester.view.devicePixelRatio = 3;
  addTearDown(tester.view.reset);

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
        overrides: overrides,
        child: Builder(
          builder: (context) => MaterialApp.router(
            debugShowCheckedModeBanner: false,
            theme: theme,
            localizationsDelegates: context.localizationDelegates,
            supportedLocales: context.supportedLocales,
            locale: context.locale,
            routerDelegate: SinglePageDelegate(Scaffold(body: widget)),
            backButtonDispatcher: RootBackButtonDispatcher(),
          ),
        ),
      ),
    ),
  );
  await tester.pumpAndSettle();
}

/// What a widget test of the library controls needs: the app's test context
/// (signed-in user, localisation, mocked services) plus the stored choices, the
/// partner list and the device database, all under the test's control.
class ScopeWidgetFixture {
  ScopeWidgetFixture._(this.context);

  final PresentationContext context;
  final GatedStore store = GatedStore();
  final FakeLocalSearch local = FakeLocalSearch();
  late FixedDirectory directory = FixedDirectory(
    directoryWith([
      partnerLibrary(alexId, 'Alex Partner'),
      partnerLibrary(blakeId, 'Blake Partner'),
      partnerLibrary(caseyId, 'Casey Hidden', inTimeline: false),
    ]),
  );

  static Future<ScopeWidgetFixture> create() async => ScopeWidgetFixture._(await PresentationContext.create());

  /// The signed-in user's ID.
  String get me => context.currentUser.id;

  String get accountKey => libraryScopeAccountKey(serverUrl: testServerUrl, userId: me);

  LibraryDirectory directoryWith(Iterable<PartnerLibrary> partners) =>
      LibraryDirectory(ownUserId: me, partners: partners);

  /// What the account chose in an earlier session.
  Future<void> remember(LibraryPreferences preferences) => store.write(accountKey, preferences);

  Future<LibraryPreferences?> remembered() => store.read(accountKey);

  /// A grid of results is the app's own timeline, and since Immich v4 it builds its timeline
  /// service as soon as it is on screen, from the database object. The test context's database
  /// is a mock that knows nothing of timelines; a list of search results needs no table, only
  /// the repository's bookkeeping, so an empty database in memory serves.
  static Drift? _timelineDb;

  List<Override> overrides([List<Override> more = const []]) => [
    ...context.overrides,
    skylabLibraryScopeStoreProvider.overrideWithValue(store),
    skylabServerUrlProvider.overrideWithValue(testServerUrl),
    fixedDirectoryOverride(directory),
    skylabLocalSearchProvider.overrideWithValue(local),
    timelineFactoryProvider.overrideWith(
      (ref) => TimelineFactory(
        timelineRepository: (_timelineDb ??= Drift(
          DatabaseConnection(NativeDatabase.memory(), closeStreamsSynchronously: true),
        )).timelineRepository,
        settingsRepository: ref.watch(settingsProvider),
      ),
    ),
    ...more,
  ];

  Future<void> dispose() => context.dispose();
}

extension ScopeWidgetTester on WidgetTester {
  /// The container of the widget tree, for reading and changing provider state.
  ProviderContainer get container => ProviderScope.containerOf(element(find.byType(Scaffold).first));

  LibraryPrefsNotifier get libraryPrefs => container.read(skylabLibraryPrefsProvider.notifier);

  /// The app's texts in the language of the test, to say which text is expected
  /// without repeating its wording here.
  Translations get t => element(find.byType(Scaffold).first).t;

  /// The text of the `Text` widget with [key].
  String? textOf(String key) => widget<Text>(find.byKey(Key(key))).data;

  /// Dismisses an open bottom sheet the way a tap outside it does.
  Future<void> dismissSheet() async {
    await tapAt(const Offset(20, 20));
    await pumpAndSettle();
  }

  /// Fails when a text on screen is a translation key instead of its translation.
  void expectEverythingTranslated() {
    for (final text in widgetList<Text>(find.byType(Text))) {
      final shown = text.data ?? text.textSpan?.toPlainText() ?? '';
      expect(shown, isNot(contains('skylab_')), reason: 'an untranslated key is shown');
    }
  }
}

/// A widget test that cannot pass yet because of a defect in the code under
/// test. `testWidgets` only takes a bool for `skip`, so a group carries the
/// reason into the test report.
void testWidgetsSkippedForBug(String description, String bug, WidgetTesterCallback body) =>
    group(description, skip: bug, () => testWidgets('(skipped: known bug)', body));
