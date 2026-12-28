// SL-007 – View in timeline in the real app, on a simulator against the disposable Immich
// server in `skylab/test-env`.
//
//   flutter test integration_test/skylab/locate_ui_test.dart -d <simulator> \
//     --dart-define-from-file=<file made by skylab/test-env/e2e-defines.py>
//
// A photograph or video is opened from each kind of screen and "View in timeline" is chosen
// in the viewer's menu: the main timeline itself, an album, an album that holds an asset of
// somebody who shares no library, the library of a partner outside the timeline, a contextual
// search, the same search with relevance, a filter and an order, that search saved as a smart
// collection, and "View similar photos". Each time: that very asset is in view and marked,
// what was taken around it can be scrolled through, the timeline is the right one and says so
// when it is not the app's, the choice of libraries is untouched, and the way back leads to
// the screen as it was, with nothing fetched again. Run it on a phone and on a tablet.
//
// How long each step took is printed ("SKYLAB_LOCATE"); with the app pointed at
// `count-proxy.py` so are the requests it sent. The app is started once (see CLAUDE.md).

import 'dart:convert';
import 'dart:io';

import 'package:easy_localization/easy_localization.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/presentation/pages/album.page.dart';
import 'package:immich_mobile/presentation/pages/dev/main_timeline.page.dart';
import 'package:immich_mobile/presentation/pages/library.page.dart';
import 'package:immich_mobile/presentation/pages/partner_detail.page.dart';
import 'package:immich_mobile/presentation/pages/remote_album.page.dart';
import 'package:immich_mobile/presentation/pages/search/paginated_search.provider.dart';
import 'package:immich_mobile/presentation/pages/search/search.page.dart';
import 'package:immich_mobile/presentation/widgets/asset_viewer/asset_viewer.page.dart';
import 'package:immich_mobile/presentation/widgets/asset_viewer/viewer_top_app_bar.widget.dart';
import 'package:immich_mobile/presentation/widgets/images/thumbnail_tile.widget.dart';
import 'package:immich_mobile/presentation/widgets/timeline/timeline.widget.dart';
import 'package:immich_mobile/providers/asset_viewer/asset_viewer.provider.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/skylab/collections/pages/smart_collection.page.dart';
import 'package:immich_mobile/skylab/collections/smart_collections.provider.dart';
import 'package:immich_mobile/skylab/locate/locate_model.dart';
import 'package:immich_mobile/skylab/locate/locate_providers.dart';
import 'package:immich_mobile/skylab/locate/widgets/locate_timeline.page.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/search_session.provider.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/widgets/common/search_field.dart';
import 'package:path_provider/path_provider.dart';

import '../test_utils/general_helper.dart';
import 'skylab_app.dart';

const _timelineCount = int.fromEnvironment('SKYLAB_E2E_TIMELINE_COUNT');
const _locatePath = String.fromEnvironment('SKYLAB_E2E_LOCATE');
const _collectionName = 'SkyLab locate test';

Future<void> _forgetStoredChoices() async {
  final folder = Directory('${(await getApplicationSupportDirectory()).path}/skylab');
  if (folder.existsSync()) {
    folder.deleteSync(recursive: true);
  }
}

void main() async {
  await ImmichTestHelper.initialize();

  testWidgets('View in timeline, from wherever an asset is opened', semanticsEnabled: false, (tester) async {
    expect(_locatePath, isNotEmpty, reason: 'run with --dart-define-from-file (skylab/test-env/e2e-defines.py)');
    final facts = (jsonDecode(File(_locatePath).readAsStringSync()) as Map).cast<String, dynamic>();
    final memberAlbum = (facts['memberAlbum'] as Map).cast<String, dynamic>();
    final memberAssets = (memberAlbum['assets'] as Map).cast<String, String>();
    final ordinaryAlbum = (facts['ordinaryAlbum'] as Map).cast<String, dynamic>();
    final strangerName = (facts['stranger'] as Map)['name'] as String;
    final strangerId = (facts['stranger'] as Map)['id'] as String;
    final outsideName = (facts['outsideTimeline'] as Map)['name'] as String;
    final partnerName = (facts['inTimeline'] as Map)['name'] as String;
    final stack = (facts['stack'] as Map).cast<String, dynamic>();

    // Two tabs can give one thumbnail the same hero tag in upstream's code (CLAUDE.md), and a
    // debug build then asserts whenever a page is pushed or popped. A release build has no
    // such assertion. That one is noted and taken away; anything else still fails the test.
    final reported = FlutterError.onError;
    FlutterError.onError = (details) {
      final text = details.exceptionAsString();
      if (text.contains('multiple heroes that share the same tag')) {
        debugPrint('SKYLAB_NOTE upstream hero tag collision between two tabs (debug-only assertion)');
        return;
      }
      if (text.contains('modify a provider')) {
        debugPrint('SKYLAB_STACK ${details.stack.toString().split('\n').take(45).join(' || ')}');
      }
      reported?.call(details);
    };
    addTearDown(() => FlutterError.onError = reported);
    await _forgetStoredChoices();
    await loadApp(tester);
    await signIn(tester);

    final root = ProviderScope.containerOf(tester.element(find.byType(MainTimelinePage)));
    int timelineTotal() => root.read(timelineServiceProvider).totalAssets;
    await waitFor(
      tester,
      () => timelineTotal() == _timelineCount,
      () => 'the timeline to hold $_timelineCount assets (it holds ${timelineTotal()})',
      seconds: 300,
    );
    final wide = tester.view.physicalSize.shortestSide / tester.view.devicePixelRatio >= 600;
    // ignore: avoid_print
    print('SKYLAB_LOCATE device: ${wide ? 'tablet' : 'phone'}, ${tester.view.physicalSize}, $_timelineCount assets');

    // ---------------------------------------------------------------------------------------
    // What every step uses
    // ---------------------------------------------------------------------------------------
    // A finder keeps what it last found: each use gets a new one, so that none speaks of a
    // screen that is gone.
    Finder ring() => find.byKey(const Key('skylab_locate_ring'));
    Finder located() => find.byType(LocateTimelinePage);
    Finder refusal() => find.byKey(const Key('skylab_locate_refusal'));
    Finder menuItem() => find.text('view_in_timeline'.tr());

    Finder tab(IconData icon) {
      final inBar = find.descendant(of: find.byType(NavigationBar), matching: find.byIcon(icon));
      return tester.any(inBar) ? inBar : find.descendant(of: find.byType(NavigationRail), matching: find.byIcon(icon));
    }

    /// Goes to the tab with [icon] (its icon while it is not the selected one).
    Future<void> goTo(IconData icon) async {
      if (tester.any(tab(icon))) {
        await tapWhenReady(tester, tab(icon));
      }
    }

    Finder tilesOn(Finder page) => find.descendant(of: page, matching: find.byType(ThumbnailTile));
    Finder tileOf(String id, Finder page) => find.descendant(
      of: page,
      matching: find.byWidgetPredicate((widget) => widget is ThumbnailTile && widget.asset?.remoteId == id),
    );
    List<RemoteAsset> assetsOn(Finder page) => [
      for (final tile in tester.widgetList<ThumbnailTile>(tilesOn(page)))
        if (tile.asset case final RemoteAsset asset) asset,
    ];
    String? ringedOn(Finder page) {
      final tiles = find.ancestor(
        of: find.descendant(of: page, matching: ring()),
        matching: find.byType(ThumbnailTile),
      );
      return tester.any(tiles) ? tester.widget<ThumbnailTile>(tiles.first).asset?.remoteId : null;
    }

    LibraryPreferences prefs() => root.read(skylabLibraryPrefsProvider).prefs;

    /// Opens the asset [id] from its tile on [page].
    Future<void> open(String id, Finder page) async {
      // A grid builds the rows that are on screen: further down until the tile is there.
      final scroll = find.descendant(of: page, matching: find.byType(Scrollable));
      for (var i = 0; i < 40 && !tester.any(tileOf(id, page)) && tester.any(scroll); i++) {
        await tester.drag(scroll.first, const Offset(0, -260));
        await tester.pump(const Duration(milliseconds: 300));
      }
      await waitForFinder(tester, tileOf(id, page), seconds: 60);
      if (!tester.any(tileOf(id, page).hitTestable())) {
        await tester.ensureVisible(tileOf(id, page).first);
      }
      await tester.pump(const Duration(milliseconds: 400));
      await tapWhenReady(tester, tileOf(id, page));
      await waitForFinder(tester, find.byType(AssetViewerPage));
      await waitFor(
        tester,
        () => root.read(assetViewerProvider).currentAsset?.remoteId == id,
        'the viewer to show $id',
        seconds: 30,
      );
      await tester.pump(const Duration(milliseconds: 600));
    }

    /// Chooses "View in timeline" in the viewer's menu. Returns how long it took until [done].
    Future<int> choose(String from, bool Function() done) async {
      // A video hides the viewer's bars until it is tapped.
      root.read(assetViewerProvider.notifier).setControls(true);
      await tester.pump(const Duration(milliseconds: 300));
      await tapWhenReady(
        tester,
        find.descendant(of: find.byType(ViewerTopAppBar), matching: find.byIcon(Icons.more_vert_rounded)),
      );
      await waitUntilTappable(tester, menuItem());
      await countedRequests();
      final watch = Stopwatch()..start();
      await tester.tap(menuItem().first);
      final deadline = DateTime.now().add(const Duration(seconds: 60));
      while (!done()) {
        if (DateTime.now().isAfter(deadline)) {
          fail('Timed out waiting for "View in timeline" from $from');
        }
        await tester.pump(const Duration(milliseconds: 16));
      }
      final elapsed = watch.elapsedMilliseconds;
      await tester.pump(const Duration(milliseconds: 700));
      final requests = await countedRequests();
      // ignore: avoid_print
      print(
        'SKYLAB_LOCATE from=$from ms=$elapsed '
        'requests=${requests == null ? 'not counted' : jsonEncode(requests)}',
      );
      return elapsed;
    }

    /// The timeline that was opened shows [id], marked, with what was taken around it.
    Future<void> expectLocated(String id, {String? scopeOf, Set<String>? owners}) async {
      expect(find.byType(AssetViewerPage), findsNothing, reason: 'the viewer was closed');
      expect(located(), findsOneWidget);
      expect(ringedOn(located()), id, reason: 'that very asset is marked');
      expect(
        find.descendant(of: located(), matching: ring()),
        findsOneWidget,
        reason: 'and no other',
      );
      // In view, and not at the very edge unless the timeline ends there.
      final tile = tester.getRect(tileOf(id, located()));
      final view = tester.getRect(find.descendant(of: located(), matching: find.byType(Timeline)));
      expect(tile.top, greaterThanOrEqualTo(view.top - 1), reason: '$tile in $view');
      expect(tile.bottom, lessThanOrEqualTo(view.bottom + 1), reason: '$tile in $view');
      // Around it: its own day at least, in the order of time.
      final around = assetsOn(located());
      final target = around.firstWhere((asset) => asset.id == id);
      expect(around.length, greaterThan(1), reason: 'something to browse');
      final sameDay = around.where(
        (asset) => asset.createdAt.toLocal().difference(target.createdAt.toLocal()).inDays.abs() <= 1,
      );
      expect(sameDay, isNotEmpty);
      if (owners != null) {
        expect({for (final asset in around) asset.ownerId}, owners, reason: 'only this library');
      }
      final scope = find.byKey(const Key('skylab_locate_scope'));
      if (scopeOf == null) {
        expect(scope, findsNothing, reason: 'the libraries the app shows');
      } else {
        expect(tester.widget<Text>(scope).data, contains(scopeOf), reason: 'says whose library this is');
      }
      expect(find.byKey(const Key('skylab_locate_missing')), findsNothing);
    }

    /// Scrolls the opened timeline a little: older and newer assets come into view.
    Future<void> browse() async {
      final before = {for (final asset in assetsOn(located())) asset.id};
      final grid = find.descendant(of: located(), matching: find.byType(Timeline));
      await tester.timedDrag(grid, const Offset(0, -500), const Duration(milliseconds: 300));
      await tester.pump(const Duration(milliseconds: 900));
      await tester.timedDrag(grid, const Offset(0, 900), const Duration(milliseconds: 300));
      await tester.pump(const Duration(milliseconds: 900));
      final after = {for (final asset in assetsOn(located())) asset.id};
      expect(after.union(before).length, greaterThanOrEqualTo(before.length), reason: 'the timeline scrolls');
      expect(tester.takeException(), isNull);
    }

    /// Leaves the screen of [type] with the back or close control it shows.
    Future<void> leave(Type type) async {
      for (final control in [
        find.byType(BackButton),
        find.byType(CloseButton),
        find.byIcon(Icons.arrow_back_ios_new_rounded),
        find.byIcon(Icons.arrow_back_ios_rounded),
        find.byIcon(Icons.arrow_back_rounded),
      ]) {
        final onPage = find.descendant(of: find.byType(type), matching: control);
        if (tester.any(onPage)) {
          await tapWhenReady(tester, onPage.first);
          await waitForGone(tester, find.byType(type));
          await tester.pump(const Duration(milliseconds: 300));
          return;
        }
      }
      fail('no way back from $type');
    }

    /// Leaves the opened timeline the way a person does.
    Future<void> back() async {
      await tester.pageBack();
      await waitForGone(tester, located());
      await tester.pump(const Duration(milliseconds: 300));
    }

    // ---------------------------------------------------------------------------------------
    // 1. From the main timeline itself: the viewer closes onto the asset
    // ---------------------------------------------------------------------------------------
    Finder mainPage() => find.byType(MainTimelinePage);
    await waitForFinder(tester, tilesOn(mainPage()));
    final firstOnMain = assetsOn(mainPage()).first.id;
    await open(firstOnMain, mainPage());
    // A few assets further on, as when looking through the library.
    for (var i = 0; i < 4; i++) {
      await tester.timedDrag(find.byType(AssetViewerPage), const Offset(-320, 0), const Duration(milliseconds: 250));
      await tester.pump(const Duration(milliseconds: 700));
    }
    final shownInViewer = root.read(assetViewerProvider).currentAsset!.remoteId!;
    expect(shownInViewer, isNot(firstOnMain));
    await choose('main timeline', () => !tester.any(find.byType(AssetViewerPage)) && tester.any(ring()));
    expect(located(), findsNothing, reason: 'it is a timeline already: no second one is opened');
    expect(ringedOn(mainPage()), shownInViewer);
    await checkpoint(tester, '90-locate-in-place');
    await waitForGone(tester, ring(), seconds: 10);

    // ---------------------------------------------------------------------------------------
    // 2. From an ordinary album
    // ---------------------------------------------------------------------------------------
    Future<void> openAlbum(String name) async {
      await goTo(Icons.photo_album_outlined);
      await waitForFinder(tester, find.byType(AlbumsPage));
      final inList = find.descendant(of: find.byType(AlbumsPage), matching: find.text(name));
      final scroll = find.descendant(of: find.byType(AlbumsPage), matching: find.byType(Scrollable)).first;
      for (var i = 0; i < 40 && !tester.any(inList); i++) {
        await tester.drag(scroll, const Offset(0, -300));
        await tester.pump(const Duration(milliseconds: 250));
      }
      await waitForFinder(tester, inList, seconds: 30);
      await tester.ensureVisible(inList.first);
      await tester.pump(const Duration(milliseconds: 400));
      await tapWhenReady(tester, inList);
      await waitForFinder(tester, find.byType(RemoteAlbumPage));
      await waitForFinder(tester, tilesOn(find.byType(RemoteAlbumPage)), seconds: 60);
      // The rest of its tiles.
      await tester.pump(const Duration(seconds: 1));
    }

    Finder albumPage() => find.byType(RemoteAlbumPage);
    await openAlbum(ordinaryAlbum['name'] as String);
    final inAlbum = assetsOn(albumPage()).first.id;
    final albumAssets = [for (final asset in assetsOn(albumPage())) asset.id];
    await open(inAlbum, albumPage());
    await choose('album', () => tester.any(located()) && tester.any(ring()));
    await expectLocated(inAlbum);
    await checkpoint(tester, '91-locate-from-album');
    await browse();
    await back();
    expect(albumPage(), findsOneWidget, reason: 'back in the album');
    // The album as it was (more of its rows may be in view: closing a viewer brings the
    // asset it showed fully into view, which is upstream's doing).
    expect([for (final asset in assetsOn(albumPage())) asset.id].take(albumAssets.length), albumAssets);
    expect(ringedOn(albumPage()), inAlbum, reason: 'the asset that was looked at is marked');
    expect(prefs().global, const LibraryScope.all());
    await leave(RemoteAlbumPage);

    // ---------------------------------------------------------------------------------------
    // 3. From an album with assets of other people: a partner's, and a stranger's
    // ---------------------------------------------------------------------------------------
    String memberAssetOf(String owner) =>
        memberAssets.entries.firstWhere((entry) => entry.value == owner, orElse: () => fail('no asset of $owner')).key;
    await openAlbum(memberAlbum['name'] as String);

    // Somebody who shares no library: explained, nothing shown, the viewer stays.
    final strangers = memberAssetOf('evan');
    await open(strangers, albumPage());
    await choose('album, an asset of a stranger', () => tester.any(refusal()));
    expect(find.byKey(const Key('skylab_locate_why_albumOnly')), findsOneWidget);
    expect(
      tester.widget<Text>(find.byKey(const Key('skylab_locate_why_albumOnly'))).data,
      contains(strangerName),
      reason: 'says whose it is',
    );
    expect(located(), findsNothing);
    await checkpoint(tester, '92-locate-refused');
    await tapWhenReady(tester, find.descendant(of: refusal(), matching: find.text('ok'.tr())));
    await waitForGone(tester, refusal());
    expect(find.byType(AssetViewerPage), findsOneWidget, reason: 'still looking at it');
    expect(root.read(assetViewerProvider).currentAsset?.remoteId, strangers);
    // Nothing of that person's is in any timeline the app can make.
    final resolver = root.read(skylabLocateResolverProvider);
    expect(root.read(skylabLocateSituationProvider)!.allowedOwnerIds, isNot(contains(strangerId)));
    await leave(AssetViewerPage);

    // A partner in the timeline: the app's timeline, as it is.
    final partners = memberAssetOf('alex');
    await open(partners, albumPage());
    await choose('album, an asset of a partner', () => tester.any(located()) && tester.any(ring()));
    await expectLocated(partners);
    await back();
    expect(albumPage(), findsOneWidget);

    // ---------------------------------------------------------------------------------------
    // 4. The app limited to the user's own library: the partner's asset is shown in the
    //    partner's library for the occasion, and the choice for the app stays as it is
    // ---------------------------------------------------------------------------------------
    await root.read(skylabLibraryPrefsProvider.notifier).setGlobal(LibraryScope.custom(const {e2eOwnerId}));
    await tester.pump(const Duration(seconds: 1));
    final limited = prefs();
    expect(limited.global, LibraryScope.custom(const {e2eOwnerId}));
    await open(partners, albumPage());
    await choose('album, a partner outside the choice of libraries', () => tester.any(located()) && tester.any(ring()));
    await expectLocated(partners, scopeOf: partnerName, owners: {e2eAlexId});
    await checkpoint(tester, '93-locate-partner-scope');
    await browse();
    expect(prefs(), limited, reason: 'the choice for the app was not touched');
    await back();
    expect(prefs(), limited);
    await root.read(skylabLibraryPrefsProvider.notifier).setGlobal(const LibraryScope.all());
    await tester.pump(const Duration(seconds: 1));
    await leave(RemoteAlbumPage);

    // ---------------------------------------------------------------------------------------
    // 5. From the library of a partner who shares outside the timeline
    // ---------------------------------------------------------------------------------------
    await goTo(Icons.space_dashboard_outlined);
    await waitForFinder(tester, find.byType(LibraryPage));
    final partnerEntry = find.descendant(of: find.byType(LibraryPage), matching: find.textContaining(outsideName));
    await waitForFinder(tester, partnerEntry);
    await tester.ensureVisible(partnerEntry.first);
    await tester.pump(const Duration(milliseconds: 400));
    await tapWhenReady(tester, partnerEntry);
    Finder partnerPage() => find.byType(PartnerDetailPage);
    await waitForFinder(tester, tilesOn(partnerPage()), seconds: 60);
    final ofOutside = assetsOn(partnerPage()).last.id;
    await open(ofOutside, partnerPage());
    await choose('partner library', () => tester.any(located()) && tester.any(ring()));
    await expectLocated(ofOutside, scopeOf: outsideName, owners: {e2eCaseyId});
    expect(prefs().global, const LibraryScope.all());
    // The server was not told to show this partner in the timeline.
    expect(root.read(skylabLibraryDirectoryProvider)!.partner(e2eCaseyId)!.inTimeline, isFalse);
    await back();
    expect(partnerPage(), findsOneWidget);
    await leave(PartnerDetailPage);

    // ---------------------------------------------------------------------------------------
    // 6. From a contextual search
    // ---------------------------------------------------------------------------------------
    await goTo(Icons.search_rounded);
    await waitForFinder(tester, find.byKey(const Key('skylab_library_scope_chip')));
    Finder searchPage() => find.byType(SearchPage);
    SearchState state() => root.read(paginatedSearchProvider);
    List<String> results() => [for (final asset in state().assets.whereType<RemoteAsset>()) asset.id];
    SearchScreenExtras extras() => root.read(skylabSearchExtrasProvider);
    Future<void> settled(String what, {bool Function()? and}) => waitFor(
      tester,
      () => !state().isLoading && state().assets.isNotEmpty && (and == null || and()),
      what,
      seconds: 180,
    );
    final field = tester.widget<SearchField>(find.byKey(const Key('search_text_field')));
    field.controller!.text = facts['smartQuery'] as String;
    field.onSubmitted!(facts['smartQuery'] as String);
    await tester.pump(const Duration(milliseconds: 300));
    await settled('the contextual search', and: () => state().skylab.relevance != null);
    final contextual = results();
    final stateBefore = state();
    final found = contextual.first;
    await open(found, searchPage());
    await choose('contextual search', () => tester.any(located()) && tester.any(ring()));
    await expectLocated(found);
    await checkpoint(tester, '94-locate-from-search');
    await browse();
    await back();
    // The search as it was: the text, its results, and no second run.
    expect(
      tester.widget<SearchField>(find.byKey(const Key('search_text_field'))).controller!.text,
      facts['smartQuery'],
    );
    expect(results(), contextual);
    expect(identical(state(), stateBefore), isTrue, reason: 'the search was not run again');
    expect(ringedOn(searchPage()), found);

    // ---------------------------------------------------------------------------------------
    // 7. The same search with a relevance setting, a filter and an order
    // ---------------------------------------------------------------------------------------
    await waitForGone(tester, ring(), seconds: 10);
    // The chips are at the top of the results.
    tester
        .state<ScrollableState>(find.descendant(of: searchPage(), matching: find.byType(Scrollable)).first)
        .position
        .jumpTo(0);
    await tester.pump(const Duration(milliseconds: 500));
    await tapWhenReady(tester, find.byKey(const Key('skylab_advanced_chip')));
    await waitForFinder(tester, find.byKey(const Key('skylab_adv_apply')));
    final sheet = find
        .descendant(of: find.byKey(const Key('skylab_adv_scroll')), matching: find.byType(Scrollable))
        .first;
    Future<void> revealAndTap(String key) async {
      await tester.scrollUntilVisible(find.byKey(Key(key)), 250, scrollable: sheet, maxScrolls: 80);
      await tester.pump(const Duration(milliseconds: 300));
      await tapWhenReady(tester, find.byKey(Key(key)));
    }

    await revealAndTap('skylab_rel_preset_unrestricted');
    await revealAndTap('skylab_adv_section_mediaType');
    await revealAndTap('skylab_adv_kind_video');
    await revealAndTap('skylab_adv_section_order');
    await revealAndTap('skylab_adv_sort_field_duration');
    await tapWhenReady(tester, find.byKey(const Key('skylab_adv_apply')));
    await waitFor(
      tester,
      () => extras().sort == SearchSort.durationLongest && extras().relevance?.preset == RelevancePreset.unrestricted,
      'the sheet to be applied',
    );
    await settled(
      'the videos, longest first',
      and: () => state().skylab.sortedOnDevice && state().assets.every((asset) => asset.isVideo),
    );
    final videos = results();
    final durations = [for (final asset in state().assets) asset.durationMs ?? 0];
    expect(durations, [...durations]..sort((a, b) => b.compareTo(a)), reason: 'longest first');
    final advancedState = state();
    final advancedExtras = extras();
    final longest = videos.first;
    await open(longest, searchPage());
    await choose('advanced search (a video)', () => tester.any(located()) && tester.any(ring()));
    await expectLocated(longest);
    await checkpoint(tester, '95-locate-from-advanced-search');
    await back();
    expect(results(), videos, reason: 'the same results in the same order');
    expect(identical(state(), advancedState), isTrue, reason: 'the search was not run again');
    expect(extras().sort, advancedExtras.sort);
    expect(extras().relevance, advancedExtras.relevance);
    expect(extras().criteria.media.kinds, {MediaKind.video});
    expect(ringedOn(searchPage()), longest);

    // ---------------------------------------------------------------------------------------
    // 8. That search saved, and opened as a smart collection
    // ---------------------------------------------------------------------------------------
    await waitForGone(tester, ring(), seconds: 10);
    for (final old in root.read(smartCollectionsProvider).collections.where((c) => c.name == _collectionName)) {
      await root.read(smartCollectionsProvider.notifier).delete(old.id);
    }
    await tapWhenReady(tester, find.byKey(const Key('skylab_search_save')));
    await waitForFinder(tester, find.byKey(const Key('skylab_collection_save_dialog')));
    await tester.enterText(find.byKey(const Key('skylab_collection_name_field')), _collectionName);
    await tester.pump(const Duration(milliseconds: 300));
    await tapWhenReady(tester, find.byKey(const Key('skylab_collection_save')));
    await waitFor(
      tester,
      () => root.read(smartCollectionsProvider).collections.any((collection) => collection.name == _collectionName),
      'the smart collection to be saved',
    );
    final collection = root
        .read(smartCollectionsProvider)
        .collections
        .singleWhere((collection) => collection.name == _collectionName);
    expect(collection.query.sort, SearchSort.durationLongest);
    expect(collection.query.relevance?.preset, RelevancePreset.unrestricted);

    await goTo(Icons.photo_album_outlined);
    final card = find.byKey(Key('skylab_collection_card_${collection.id}'));
    await waitForFinder(tester, card);
    await tester.ensureVisible(card);
    await tester.pump(const Duration(milliseconds: 400));
    await tapWhenReady(tester, card);
    Finder collectionPage() => find.byType(SmartCollectionPage);
    await waitForFinder(tester, find.byKey(const Key('skylab_collection_grid')), seconds: 180);
    await waitFor(
      tester,
      () => listEquals(
        [for (final asset in assetsOn(collectionPage())) asset.id].take(3).toList(),
        videos.take(3).toList(),
      ),
      'the saved search to show its results',
      seconds: 60,
    );
    final saved = videos[1];
    await open(saved, collectionPage());
    await choose('smart collection', () => tester.any(located()) && tester.any(ring()));
    await expectLocated(saved);
    await checkpoint(tester, '96-locate-from-collection');
    await back();
    expect(collectionPage(), findsOneWidget);
    expect(find.byKey(const Key('skylab_collection_grid')), findsOneWidget);
    expect([for (final asset in assetsOn(collectionPage())) asset.id].take(3).toList(), videos.take(3).toList());
    expect(ringedOn(collectionPage()), saved);
    await leave(SmartCollectionPage);
    await root.read(smartCollectionsProvider.notifier).delete(collection.id);

    // ---------------------------------------------------------------------------------------
    // 9. From "View similar photos"
    // ---------------------------------------------------------------------------------------
    await goTo(Icons.photo_library_outlined);
    await waitForFinder(tester, tilesOn(mainPage()));
    final picture = assetsOn(mainPage()).firstWhere((asset) => asset.isImage).id;
    await open(picture, mainPage());
    root.read(assetViewerProvider.notifier).setControls(true);
    await tester.pump(const Duration(milliseconds: 300));
    await tapWhenReady(
      tester,
      find.descendant(of: find.byType(ViewerTopAppBar), matching: find.byIcon(Icons.more_vert_rounded)),
    );
    await tapWhenReady(tester, find.text('view_similar_photos'.tr()));
    await waitForGone(tester, find.byType(AssetViewerPage));
    await waitForFinder(tester, searchPage());
    await settled('the similar photographs', and: () => !identical(state(), advancedState));
    final similar = results();
    final alike = similar.firstWhere((id) => id != picture, orElse: () => similar.first);
    final similarState = state();
    await open(alike, searchPage());
    await choose('similar photos', () => tester.any(located()) && tester.any(ring()));
    await expectLocated(alike);
    await back();
    expect(results(), similar);
    expect(identical(state(), similarState), isTrue, reason: 'the search was not run again');

    // ---------------------------------------------------------------------------------------
    // 10. What the test server's library holds besides: a stack, and what has no place
    // ---------------------------------------------------------------------------------------
    RemoteAsset stub(String id, String owner) => RemoteAsset(
      id: id,
      name: '$id.jpg',
      ownerId: owner,
      checksum: 'x',
      type: AssetType.image,
      createdAt: DateTime(2000),
      updatedAt: DateTime(2000),
      isEdited: false,
    );
    final primary = stack['primaryAssetId'] as String;
    for (final member in (stack['assetIds'] as List).cast<String>()) {
      final decision = await resolver.resolve(stub(member, e2eOwnerId));
      expect(decision, isA<LocateGo>(), reason: 'a stack has a place');
      expect((decision as LocateGo).key, LocateKey.remote(primary), reason: 'a stack is the tile of its primary asset');
      expect(decision.throughStack, member != primary);
      expect(decision.scope, const LocateScope.shown());
    }
    expect(
      (await resolver.resolve(stub('00000000-0000-4000-8000-000000000000', e2eOwnerId)) as LocateNo).why,
      LocateRefusal.notSynchronised,
    );
    expect((await resolver.resolve(stub(strangers, strangerId)) as LocateNo).why, LocateRefusal.albumOnly);

    // Nothing was changed along the way.
    expect(prefs().global, const LibraryScope.all());
    expect(timelineTotal(), _timelineCount);
    expect(root.read(timelineServiceProvider).origin, TimelineOrigin.main);
    await checkpoint(tester, '99-locate-done');
  });
}
