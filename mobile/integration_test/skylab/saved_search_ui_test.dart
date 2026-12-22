// Saved searches with albums, advanced filters and an order, on a simulator against the
// disposable Immich v3.4.2 server in `skylab/test-env`.
//
//   flutter test integration_test/skylab/saved_search_ui_test.dart -d <simulator> \
//     --dart-define-from-file=<file made by skylab/test-env/e2e-defines.py>
//
// The test data is the `sav_` set (`skylab/test-env/seed_saved.py`): three albums, assets of
// four owners in them, nine videos of different lengths of which the longest is the oldest
// asset the account can see. What every search must return, in which order, is in the `saved`
// part of `expectations.json`, computed from the server's own data without the app.
//
// First: every one of those ordered results, through the code every search in the app runs
// through. Then the whole way a person goes: build a search in the Advanced sheet (an album,
// videos, longest first), save it, open it from the Albums tab, and see it follow the album
// when the album changes on the server. The app is started once (see CLAUDE.md).

import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/store.model.dart';
import 'package:immich_mobile/domain/services/log.service.dart';
// ignore: library_prefixes
import 'package:immich_mobile/entities/store.entity.dart' as dbStore;
import 'package:immich_mobile/presentation/pages/dev/main_timeline.page.dart';
import 'package:immich_mobile/presentation/pages/search/paginated_search.provider.dart';
import 'package:immich_mobile/presentation/widgets/timeline/timeline.widget.dart';
import 'package:immich_mobile/providers/api.provider.dart';
import 'package:immich_mobile/providers/background_sync.provider.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/providers/server_info.provider.dart';
import 'package:immich_mobile/skylab/collections/pages/smart_collection.page.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_store.dart';
import 'package:immich_mobile/skylab/collections/smart_collections.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope_store.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/search.providers.dart';
import 'package:immich_mobile/skylab/search/search_executor.dart';
import 'package:immich_mobile/skylab/search/search_session.provider.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/widgets/common/search_field.dart';
import 'package:openapi/api.dart' as api;
import 'package:path_provider/path_provider.dart';

import '../test_utils/general_helper.dart';
import 'expectation_queries.dart';
import 'skylab_app.dart';

const _timelineCount = int.fromEnvironment('SKYLAB_E2E_TIMELINE_COUNT');

/// Where an ordered smart search stops by itself in this test (see `loadApp` below).
const _wholeSmartMatches = 500;
const _expectationsPath = String.fromEnvironment('SKYLAB_E2E_EXPECTATIONS');
const _alexApiKey = String.fromEnvironment('SKYLAB_E2E_ALEX_API_KEY');

const _savedName = 'Album videos, longest first';
const _shortestName = 'Album videos, shortest first';
const _throwawayPrefix = 'SkyLab saved-search test';

Finder _tab(IconData icon) => find.descendant(of: find.byType(NavigationBar), matching: find.byIcon(icon));

Future<void> _forgetStoredChoices() async {
  final folder = Directory('${(await getApplicationSupportDirectory()).path}/skylab');
  if (folder.existsSync()) {
    folder.deleteSync(recursive: true);
  }
}

void main() async {
  await ImmichTestHelper.initialize();

  testWidgets('saved searches with albums and an order on a real v3.4.2 server', semanticsEnabled: false, (
    tester,
  ) async {
    expect(_expectationsPath, isNotEmpty, reason: 'run skylab/test-env/expectations.py and e2e-defines.py first');
    final expectations = (jsonDecode(File(_expectationsPath).readAsStringSync()) as Map).cast<String, dynamic>();
    final owners = (expectations['owners'] as Map).cast<String, String>();
    final saved = (expectations['saved'] as Map).cast<String, dynamic>();
    final albums = (saved['albums'] as Map).cast<String, dynamic>();
    final cases = (saved['cases'] as List).cast<Map<String, dynamic>>();
    final facts = (saved['assets'] as Map).cast<String, dynamic>();
    final olderFacts = (expectations['assets'] as Map).cast<String, dynamic>();
    final smart = (saved['smart'] as Map).cast<String, dynamic>();
    final today = expectationDay(expectations['today'] as String);
    final ownerId = owners['owner']!;
    final alexId = owners['alex']!;
    final blakeId = owners['blake']!;
    final videosAlbumId = (albums['videos'] as Map)['id'] as String;
    final videosAlbumName = (albums['videos'] as Map)['name'] as String;
    final mixedAlbumId = (albums['mixed'] as Map)['id'] as String;
    final memberId = (saved['nonPartnerMember'] as Map)['userId'] as String;

    Map<String, dynamic> caseNamed(String name) => cases.firstWhere((c) => c['name'] == name);
    List<String> expectedOf(String name) => (caseNamed(name)['expectedIds'] as List).cast<String>();
    int durationOf(String id) => ((facts[id] ?? olderFacts[id]) as Map)['durationMs'] as int? ?? 0;

    await _forgetStoredChoices();
    // An ordered smart search stops by itself at its 1,500 best matches. The test library is
    // smaller than that, so here it stops at 500, to have a ranking that goes on.
    await loadApp(
      tester,
      overrides: [
        skylabSearchLimitsProvider.overrideWithValue(
          const ScopedSearchLimits(wholeSmartMatches: _wholeSmartMatches, wholeSmartPages: 10),
        ),
      ],
    );
    await signIn(tester);

    final root = ProviderScope.containerOf(tester.element(find.byType(MainTimelinePage)));
    final search = root.read(skylabLocalSearchProvider);
    final executor = root.read(skylabSearchExecutorProvider);
    final collections = root.read(smartCollectionsProvider.notifier);
    final server = root.read(apiServiceProvider);
    int timelineTotal() => root.read(timelineServiceProvider).totalAssets;

    // --- The first sync: assets, partners and albums are on the device ----------------------------
    await waitFor(
      tester,
      () => timelineTotal() == _timelineCount,
      () => 'the timeline to hold $_timelineCount assets (it holds ${timelineTotal()})',
      seconds: 300,
    );
    await root.read(skylabLibraryDirectoryProvider.notifier).refresh();
    await waitFor(
      tester,
      () => (root.read(skylabLibraryDirectoryProvider)?.partners.length ?? 0) >= 3,
      'the partner list',
      seconds: 120,
    );
    var known = <String, String>{};
    Future<void> readAlbums() async => known = await search.albums();
    await waitFor(
      tester,
      () {
        unawaited(readAlbums());
        return [for (final album in albums.values) (album as Map)['id']].every(known.containsKey);
      },
      'the three albums of the test data',
      seconds: 120,
    );
    expect(known[videosAlbumId], videosAlbumName);
    final directory = root.read(skylabLibraryDirectoryProvider)!;

    // "timeline" as a choice of libraries: the user and the partners shown in the timeline, named.
    ResolvedLibraryScope scopeOf(String ownerSet) => resolveLibraryScope(
      switch (ownerSet) {
        'album-members' => const LibraryScope.all(),
        'owner' => LibraryScope.custom({ownerId}),
        'alex' => LibraryScope.custom({alexId}),
        'owner+alex' => LibraryScope.custom({ownerId, alexId}),
        'timeline' => LibraryScope.custom({ownerId, alexId, blakeId}),
        _ => throw StateError('unknown owner set $ownerSet'),
      },
      ownUserId: ownerId,
      directory: directory,
    );

    /// Every result of [query], batch by batch, as a results screen fetches them.
    Future<({List<RemoteAsset> assets, ScopedSearchStatus status})> run(
      SkylabQuery query,
      ResolvedLibraryScope scope, {
      int maxBatches = 20,
    }) async {
      final accumulator = SearchAccumulator();
      for (var i = 0; i < maxBatches && accumulator.hasMore; i++) {
        accumulator.apply(
          await executor.fetch(query: query, scope: scope, cursor: accumulator.cursor),
          query: query,
        );
      }
      return (assets: accumulator.results, status: accumulator.status);
    }

    List<String> idsOf(Iterable<BaseAsset> assets) => [for (final asset in assets) (asset as RemoteAsset).id];

    // --- 1. Every ordered result of expectations.json -----------------------------------------------
    final mismatches = <String>[];
    for (final c in cases) {
      final name = c['name'] as String;
      final translated = translateExpectation(
        (c['filter'] as Map).cast<String, dynamic>(),
        scope: 'timeline',
        today: today,
      );
      expect(translated, isNotNull, reason: 'the app can express "$name"');
      final query = translated!.copyWith(sort: SearchSort.values.byName(c['sort'] as String));
      final result = await run(query, scopeOf(c['ownerSet'] as String));
      final expected = (c['expectedIds'] as List).cast<String>();
      final actual = idsOf(result.assets);
      if (!listEquals(actual, expected)) {
        final firstDifference = Iterable<int>.generate(
          actual.length < expected.length ? actual.length : expected.length,
        ).firstWhere((i) => actual[i] != expected[i], orElse: () => -1);
        mismatches.add(
          '$name: ${actual.length} results, ${expected.length} expected, first difference at $firstDifference',
        );
      }
      expect(result.status.isComplete, isTrue, reason: '$name is answered by the device, completely');
      expect(result.status.total, expected.length, reason: '$name: the count is exact');
    }
    debugPrint('SKYLAB_SAVED_CASES checked=${cases.length} mismatches=${mismatches.length}');
    expect(mismatches, isEmpty);

    // The point of it all, once more by name: the longest video is the account's oldest asset,
    // and it comes first; a member who is no partner is in the album's results and nowhere else.
    final longestFirst = expectedOf('videos-album-videos/album-members/durationLongest');
    expect((facts[longestFirst.first] as Map)['originalFileName'], 'sav_ow_v2_22s.mp4');
    final memberVideo = longestFirst.singleWhere((id) => (facts[id] as Map)['ownerId'] == memberId);
    final everythingOfTimeline = await run(
      SkylabQuery(base: emptySearchFilter(), sort: SearchSort.durationLongest),
      scopeOf('album-members'),
    );
    expect(idsOf(everythingOfTimeline.assets), isNot(contains(memberVideo)));
    expect(
      idsOf(everythingOfTimeline.assets).first,
      longestFirst.first,
      reason: 'first of ${everythingOfTimeline.assets.length}',
    );

    // --- 2. Smart search inside an album ------------------------------------------------------------
    SkylabQuery smartIn(String albumId, {SearchSort sort = SearchSort.automatic}) => SkylabQuery(
      base: emptySearchFilter().copyWith(context: smart['query'] as String),
      advanced: AdvancedCriteria(
        organisation: OrganisationCriteria(
          albumsAny: [NamedRef(id: albumId, name: '')],
        ),
      ),
      sort: sort,
    );
    final inMixed = await run(smartIn(mixedAlbumId), scopeOf('album-members'));
    final ranking = idsOf(inMixed.assets);
    final mixedIds = ((albums['mixed'] as Map)['assetIds'] as List).cast<String>().toSet();
    expect(ranking.toSet(), mixedIds, reason: 'the album and nothing else, ranked by the server');
    final circles = (smart['circleIds'] as List).cast<String>();
    final squares = (smart['squareIds'] as List).cast<String>();
    for (final circle in circles) {
      for (final square in squares) {
        expect(ranking.indexOf(circle), lessThan(ranking.indexOf(square)), reason: 'circles rank before squares');
      }
    }
    expect(inMixed.status.smart, isTrue);
    expect(inMixed.status.albumAssetsNotCovered, 0, reason: 'everything in this album is the user\'s own');

    // In the album with four owners the server's smart search leaves the non-partner member out,
    // and the app says how much that is.
    final inVideos = await run(smartIn(videosAlbumId), scopeOf('album-members'));
    expect(idsOf(inVideos.assets), isNot(contains(memberVideo)));
    expect(inVideos.status.albumAssetsNotCovered, 1);
    expect(inVideos.assets.map((asset) => asset.ownerId).toSet(), {ownerId, alexId, blakeId});

    // Another order for a smart search: applied to the matches the server returned.
    final smartByDuration = await run(
      smartIn(videosAlbumId, sort: SearchSort.durationLongest),
      scopeOf('album-members'),
    );
    expect(smartByDuration.status.sortedOnDevice, isTrue);
    final durations = [for (final id in idsOf(smartByDuration.assets)) durationOf(id)];
    final withDuration = durations.where((duration) => duration > 0).toList();
    expect(withDuration, [...withDuration]..sort((a, b) => b.compareTo(a)), reason: 'longest first');
    expect(durations.skip(withDuration.length).every((duration) => duration == 0), isTrue, reason: 'pictures last');
    final smartBySize = await run(smartIn(videosAlbumId, sort: SearchSort.fileSizeSmallest), scopeOf('album-members'));
    expect(smartBySize.status.sortUnavailable, isFalse, reason: 'file sizes come from the device');
    final sizes = [for (final id in idsOf(smartBySize.assets)) (facts[id] as Map)['fileSizeInByte'] as int];
    expect(sizes, [...sizes]..sort(), reason: 'smallest first');

    // --- 2b. A smart search in an order of its own is fetched as a whole ------------------------------
    // Reported from release 003: the first page was shown in order and every page that scrolling
    // brought was sorted in among it. Now the best matches are all there before anything is shown.
    expect(const ScopedSearchLimits().wholeSmartMatches, 1500, reason: 'what the app ships with');
    expect(root.read(skylabSearchLimitsProvider).wholeSmartMatches, _wholeSmartMatches);
    const wholeSize = _wholeSmartMatches;
    final smartLongestFirst = SkylabQuery(
      base: emptySearchFilter().copyWith(context: smart['query'] as String),
      sort: SearchSort.durationLongest,
    );
    int knownDuration(RemoteAsset asset) =>
        ((facts[asset.id] ?? olderFacts[asset.id]) as Map?)?['durationMs'] as int? ?? asset.durationMs ?? 0;
    void expectLongestFirst(List<RemoteAsset> assets, String what) {
      final durations = [for (final asset in assets) knownDuration(asset)];
      final videos = durations.where((duration) => duration > 0).toList();
      expect(videos, [...videos]..sort((a, b) => b.compareTo(a)), reason: '$what: longest first');
      expect(durations.skip(videos.length).every((duration) => duration == 0), isTrue, reason: '$what: pictures last');
    }

    // Immich v4 answers a smart search from its vector index or from a full sort, as Postgres
    // sees fit, and the two orders differ by a few places. Two readings of "the best matches"
    // can then differ at their margin and two pages can overlap (`pagesAgree` in
    // test/skylab/e2e/partner_search_server_test.dart has the details). v3.4.2 always answers
    // alike. What the app promises holds on both: one list, in order, that scrolling never changes.
    await root.read(serverInfoProvider.notifier).getServerVersion();
    final stableRanking = root.read(serverInfoProvider).serverVersion.major < 4;
    void expectSameBestMatches(List<String> actual, List<String> expected, String reason) {
      if (stableRanking) {
        expect(actual, expected, reason: reason);
      } else {
        expect(
          actual.toSet().intersection(expected.toSet()).length,
          greaterThanOrEqualTo((expected.length * 0.95).floor()),
          reason: '$reason (but for the margin of the ranking)',
        );
      }
    }

    final everywhere = scopeOf('album-members');
    final firstWhole = await executor.fetch(query: smartLongestFirst, scope: everywhere);
    final wholeSoFar = SearchAccumulator()..apply(firstWhole, query: smartLongestFirst);
    expect(firstWhole.whole, isTrue);
    expect(wholeSoFar.results, hasLength(wholeSize), reason: 'the best matches of $_timelineCount assets');
    expect(wholeSoFar.status.isBestMatchesOnly, isTrue);
    expect(wholeSoFar.status.found, wholeSize);
    expect(wholeSoFar.continuesOnScroll, isFalse);
    expectLongestFirst(wholeSoFar.results, 'the $wholeSize best matches');
    final bestMatches = idsOf(wholeSoFar.results);
    // The same search again gives the same list: nothing depends on how far somebody scrolled.
    final again = SearchAccumulator()
      ..apply(
        await executor.fetch(query: smartLongestFirst, scope: everywhere),
        query: smartLongestFirst,
      );
    expectSameBestMatches(idsOf(again.results), bestMatches, 'the same search again');
    expectLongestFirst(again.results, 'the same search again');
    // Asked for more, to the end of the ranking: then it is everything the server's smart search
    // covers, in exactly the order the device's database gives the same assets.
    final wholeRanking = await run(smartLongestFirst, everywhere);
    expect(wholeRanking.status.isComplete, isTrue);
    expect(wholeRanking.assets.length, greaterThan(wholeSize));
    expectLongestFirst(wholeRanking.assets, 'the whole ranking');
    final ranked = idsOf(wholeRanking.assets).toSet();
    final onDevice = await run(
      SkylabQuery(base: emptySearchFilter(), sort: SearchSort.durationLongest),
      scopeOf('timeline'),
    );
    expect(
      idsOf(wholeRanking.assets),
      idsOf(onDevice.assets).where(ranked.contains).toList(),
      reason: 'one order, whoever answers: the server\'s results ordered on the device, and the database',
    );
    debugPrint(
      'SKYLAB_WHOLE best=${bestMatches.length} ranking=${wholeRanking.assets.length} device=${onDevice.assets.length}',
    );

    // --- 3. The way a person goes: build the search in the Advanced sheet ----------------------------
    await tapWhenReady(tester, _tab(Icons.search_rounded));
    await tapWhenReady(tester, find.byKey(const Key('skylab_advanced_chip')));
    await waitForFinder(tester, find.byKey(const Key('skylab_adv_apply')));
    final sheetScroll = find.descendant(
      of: find.byKey(const Key('skylab_adv_scroll')),
      matching: find.byType(Scrollable),
    );

    /// Brings the control [key] of the open Advanced sheet on screen, wherever the sheet is scrolled to.
    Future<void> reveal(Key key) async {
      final target = find.byKey(key);
      for (final step in const [-250.0, 250.0]) {
        for (var i = 0; i < 50 && !tester.any(target); i++) {
          if (!tester.any(sheetScroll)) {
            await checkpoint(tester, 'reveal-no-sheet');
            fail('The Advanced sheet is not open while looking for $key');
          }
          await tester.drag(sheetScroll.first, Offset(0, step));
          await tester.pump(const Duration(milliseconds: 120));
        }
      }
      if (!tester.any(target)) {
        await checkpoint(tester, 'reveal-not-found');
        fail('$key is nowhere in the Advanced sheet');
      }
      await tester.ensureVisible(target.first);
      await tester.pump(const Duration(milliseconds: 300));
    }

    /// Opens the section [section] of the sheet unless it is open already (a section with an
    /// active filter starts open), and brings [control] in it on screen.
    Future<void> openSection(String section, Key control) async {
      await reveal(Key('skylab_adv_section_$section'));
      if (!tester.any(find.byKey(control))) {
        await tapWhenReady(tester, find.byKey(Key('skylab_adv_section_$section')));
      }
      await reveal(control);
    }

    // Media type: videos.
    await openSection('mediaType', const Key('skylab_adv_kind_video'));
    await tapWhenReady(tester, find.byKey(const Key('skylab_adv_kind_video')));
    // The album.
    await openSection('organisation', const Key('skylab_adv_select_albumsAny'));
    await _chooseAlbum(tester, videosAlbumId);
    // Order: duration, longest first.
    await openSection('order', const Key('skylab_adv_sort_field_duration'));
    await tapWhenReady(tester, find.byKey(const Key('skylab_adv_sort_field_duration')));
    await tester.pump(const Duration(milliseconds: 300));
    await checkpoint(tester, '70-advanced-album-order');
    await tapWhenReady(tester, find.byKey(const Key('skylab_adv_apply')));

    List<String> searchResults() => idsOf(root.read(paginatedSearchProvider).assets);
    await waitFor(
      tester,
      () => !root.read(paginatedSearchProvider).isLoading && listEquals(searchResults(), longestFirst),
      () => 'the album\'s videos, longest first (${searchResults().length} shown, ${longestFirst.length} expected)',
    );
    final extras = root.read(skylabSearchExtrasProvider);
    expect(extras.sort, SearchSort.durationLongest);
    expect(extras.criteria.organisation.albumsAny.single.id, videosAlbumId);
    expect(root.read(paginatedSearchProvider).skylab.total, longestFirst.length);
    await checkpoint(tester, '71-album-videos-longest-first');

    // --- 4. Save it: filters and order are ticked because the search has them ------------------------
    await tapWhenReady(tester, find.byKey(const Key('skylab_search_save')));
    await waitForFinder(tester, find.byKey(const Key('skylab_collection_save_dialog')));
    bool ticked(String key) => tester.widget<CheckboxListTile>(find.byKey(Key(key))).value ?? false;
    expect(ticked('skylab_save_keep_filters'), isTrue);
    expect(ticked('skylab_save_keep_order'), isTrue);
    expect(ticked('skylab_save_keep_libraries'), isFalse, reason: 'the search uses the libraries shown in the app');
    await tester.enterText(find.byKey(const Key('skylab_collection_name_field')), _savedName);
    await tester.pump(const Duration(milliseconds: 300));
    await checkpoint(tester, '72-save-search');
    await tapWhenReady(tester, find.byKey(const Key('skylab_collection_save')));
    await waitFor(
      tester,
      () => root.read(smartCollectionsProvider).collections.any((collection) => collection.name == _savedName),
      'the smart collection to be saved',
    );
    SmartCollection named(String name) =>
        root.read(smartCollectionsProvider).collections.singleWhere((collection) => collection.name == name);
    final first = named(_savedName);
    expect(first.query.base.isEmpty, isTrue, reason: 'no search text is needed');
    expect(first.query.advanced.media.kinds, {MediaKind.video});
    expect(first.query.advanced.organisation.albumsAny.single.id, videosAlbumId);
    expect(first.query.advanced.organisation.albumsAny.single.name, videosAlbumName);
    expect(first.query.sort, SearchSort.durationLongest);
    expect(first.libraries.followsApp, isTrue);

    // --- 5. Open it from the Albums tab: the same search, run again ------------------------------------
    await tapWhenReady(tester, _tab(Icons.photo_album_outlined));
    await waitForFinder(tester, find.byKey(Key('skylab_collection_card_${first.id}')));
    await tapWhenReady(tester, find.byKey(Key('skylab_collection_card_${first.id}')));
    await waitForFinder(tester, find.byType(SmartCollectionPage));
    List<String> shown(String id) => idsOf(root.read(smartCollectionResultsProvider(id)).assets);
    await waitFor(
      tester,
      () => listEquals(shown(first.id), longestFirst),
      () => 'the collection to show the album\'s videos, longest first (${shown(first.id).length})',
    );
    await checkpoint(tester, '73-collection-longest-first');

    Future<void> syncAndRefresh(String collectionId, bool Function() done, Object what) async {
      final synced = await root.read(backgroundSyncProvider).syncRemote();
      debugPrint('SKYLAB_SYNC returned $synced');
      if (!synced) {
        for (final message in (await LogService.I.getMessages()).take(12)) {
          debugPrint('SKYLAB_LOG ${message.level.name} ${message.logger}: ${message.message} ${message.error ?? ''}');
        }
      }
      await tapWhenReady(tester, find.byKey(const Key('skylab_collection_menu')));
      await tapWhenReady(tester, find.byKey(const Key('skylab_collection_action_refresh')));
      try {
        await waitFor(tester, done, what, seconds: 20);
      } on TestFailure {
        // The change may reach the device a moment after the first sync returned.
        await root.read(backgroundSyncProvider).syncRemote();
        await tapWhenReady(tester, find.byKey(const Key('skylab_collection_menu')));
        await tapWhenReady(tester, find.byKey(const Key('skylab_collection_action_refresh')));
        await waitFor(tester, done, what, seconds: 60);
      }
    }

    // --- 6. It follows the album: a video is added on the server, then taken out again ---------------
    final added = olderFacts.entries
        .firstWhere((entry) => (entry.value as Map)['originalFileName'] == 'adv_ow_26_long_big.mp4')
        .key;
    addTearDown(() => server.albumsApi.removeAssetFromAlbum(videosAlbumId, api.BulkIdsDto(ids: [added])));
    final addition = await server.albumsApi.addAssetsToAlbum(videosAlbumId, api.BulkIdsDto(ids: [added]));
    expect(
      addition?.single.success,
      isTrue,
      reason: 'the server added the video to the album: ${addition?.single.error}',
    );
    final withAdded = [...longestFirst]..insert(1, added);
    var inAlbumOnDevice = -1;
    Future<void> countAlbum() async => inAlbumOnDevice = await search.count(
      LocalSearchRequest(
        query: first.query,
        ownerIds: {ownerId, alexId, blakeId, memberId},
        currentUserId: ownerId,
        now: DateTime.now(),
      ),
    );
    await syncAndRefresh(
      first.id,
      () {
        unawaited(countAlbum());
        return listEquals(shown(first.id), withAdded);
      },
      () =>
          'the added 20 s video to appear second, after the 22 s one (the page shows ${shown(first.id).length}, '
          'the device\'s database holds $inAlbumOnDevice videos of the album, '
          'the added one is at ${shown(first.id).indexOf(added)})',
    );
    await checkpoint(tester, '74-collection-after-album-gained-a-video');
    await server.albumsApi.removeAssetFromAlbum(videosAlbumId, api.BulkIdsDto(ids: [added]));
    await syncAndRefresh(first.id, () => listEquals(shown(first.id), longestFirst), 'the removed video to be gone');

    // --- 7. The album is renamed on the server: the same album, under its new name -------------------
    addTearDown(
      () => server.albumsApi.updateAlbumInfo(
        videosAlbumId,
        api.UpdateAlbumDto(albumName: api.Optional.present(videosAlbumName)),
      ),
    );
    await server.albumsApi.updateAlbumInfo(
      videosAlbumId,
      api.UpdateAlbumDto(albumName: const api.Optional.present('sav album renamed')),
    );
    await root.read(backgroundSyncProvider).syncRemote();
    await waitFor(
      tester,
      () {
        unawaited(readAlbums());
        return known[videosAlbumId] == 'sav album renamed';
      },
      'the new album name to reach the device',
      seconds: 60,
    );
    await syncAndRefresh(first.id, () => listEquals(shown(first.id), longestFirst), 'the renamed album to be searched');
    expect(root.read(smartCollectionResultsProvider(first.id)).status.unavailableAlbumIds, isEmpty);
    await waitFor(tester, () => tester.any(find.textContaining('sav album renamed')), 'the page to show the new name');
    await checkpoint(tester, '75-collection-album-renamed');
    await server.albumsApi.updateAlbumInfo(
      videosAlbumId,
      api.UpdateAlbumDto(albumName: api.Optional.present(videosAlbumName)),
    );
    await root.read(backgroundSyncProvider).syncRemote();

    // --- 8. Details: the whole definition without opening the filters ---------------------------------
    await tapWhenReady(tester, find.byKey(const Key('skylab_collection_menu')));
    await tapWhenReady(tester, find.byKey(const Key('skylab_collection_menu_details')));
    await waitForFinder(tester, find.byKey(const Key('skylab_collection_details')));
    await checkpoint(tester, '76-collection-details');
    await tester.tapAt(const Offset(20, 60));
    await waitForGone(tester, find.byKey(const Key('skylab_collection_details')));

    // --- 9. Edit it and save the change as a NEW saved search; the first one stays as it was ----------
    await tapWhenReady(tester, find.byKey(const Key('skylab_collection_menu')));
    await tapWhenReady(tester, find.byKey(const Key('skylab_collection_action_edit')));
    await waitForFinder(tester, find.byKey(const Key('skylab_search_editing')));
    expect(
      root.read(skylabSearchExtrasProvider).sort,
      SearchSort.durationLongest,
      reason: 'the saved order is restored',
    );
    expect(root.read(skylabSearchExtrasProvider).criteria, first.query.advanced, reason: 'and every filter');
    await waitFor(tester, () => listEquals(searchResults(), longestFirst), 'the saved search to run as a preview');

    await tapWhenReady(tester, find.byKey(const Key('skylab_advanced_chip')));
    await waitForFinder(tester, find.byKey(const Key('skylab_adv_apply')));
    await openSection('order', const Key('skylab_adv_sort_asc'));
    await tapWhenReady(tester, find.byKey(const Key('skylab_adv_sort_asc')));
    await tapWhenReady(tester, find.byKey(const Key('skylab_adv_apply')));
    final shortestFirst = expectedOf('videos-album-videos/album-members/durationShortest');
    await waitFor(
      tester,
      () => !root.read(paginatedSearchProvider).isLoading && listEquals(searchResults(), shortestFirst),
      'the preview to show the shortest first',
    );
    // Browsing with other filters has not changed what is saved.
    expect(named(_savedName).query, first.query);

    await tapWhenReady(tester, find.byKey(const Key('skylab_search_save')));
    await waitForFinder(tester, find.byKey(const Key('skylab_collection_save_dialog')));
    await tester.enterText(find.byKey(const Key('skylab_collection_name_field')), _shortestName);
    await tester.pump(const Duration(milliseconds: 300));
    await checkpoint(tester, '77-save-as-new-or-update');
    await tapWhenReady(tester, find.byKey(const Key('skylab_collection_save_as_new')));
    await waitFor(
      tester,
      () => root.read(smartCollectionsProvider).collections.any((collection) => collection.name == _shortestName),
      'the second smart collection',
    );
    await tester.pump(const Duration(seconds: 1));
    _allowUpstreamHeroCollision(tester);
    final second = named(_shortestName);
    expect(second.id, isNot(first.id));
    expect(second.query.sort, SearchSort.durationShortest);
    expect(second.query.advanced, first.query.advanced);
    // The saved search that was being edited is untouched. (What its last refresh found is
    // remembered with it and is not part of what was saved.)
    expect(named(_savedName).definition, first.definition);
    expect(named(_savedName).updatedAt, first.updatedAt);
    expect(named(_savedName).id, first.id);
    await waitForFinder(tester, find.byType(SmartCollectionPage));
    await waitFor(tester, () => listEquals(shown(second.id), shortestFirst), 'the new collection, shortest first');
    await checkpoint(tester, '78-second-collection-shortest-first');

    // --- 10. An album that is deleted, and one that is no longer shared -------------------------------
    final twoVideos = longestFirst.where((id) => (facts[id] as Map)['ownerId'] == ownerId).take(2).toList();
    final throwaway = await server.albumsApi.createAlbum(
      api.CreateAlbumDto(
        albumName: '$_throwawayPrefix ${DateTime.now().millisecondsSinceEpoch}',
        assetIds: api.Optional.present(twoVideos),
      ),
    );
    var deleted = false;
    addTearDown(() async {
      if (!deleted) {
        await server.albumsApi.deleteAlbum(throwaway!.id);
      }
    });
    await root.read(backgroundSyncProvider).syncRemote();
    await waitFor(
      tester,
      () {
        unawaited(readAlbums());
        return known.containsKey(throwaway!.id);
      },
      'the new album to reach the device',
      seconds: 60,
    );
    final ofThrowaway = SkylabQuery(
      base: emptySearchFilter(),
      advanced: AdvancedCriteria(
        organisation: OrganisationCriteria(
          albumsAny: [NamedRef(id: throwaway!.id, name: throwaway.albumName)],
        ),
      ),
      sort: SearchSort.durationLongest,
    );
    final doomed = await collections.create(
      name: 'Of an album that will go',
      query: ofThrowaway,
      libraries: const CollectionLibraries.followApp(),
    );
    expect(idsOf((await run(ofThrowaway, scopeOf('album-members'))).assets), twoVideos);

    await server.albumsApi.deleteAlbum(throwaway.id);
    deleted = true;
    await root.read(backgroundSyncProvider).syncRemote();
    await waitFor(
      tester,
      () {
        unawaited(readAlbums());
        return !known.containsKey(throwaway.id);
      },
      'the deletion to reach the device',
      seconds: 60,
    );
    final afterDeletion = await run(ofThrowaway, scopeOf('album-members'));
    expect(afterDeletion.assets, isEmpty, reason: 'not the videos of the whole library instead');
    expect(afterDeletion.status.unavailableAlbumIds, {throwaway.id});
    expect(root.read(smartCollectionsProvider).byId(doomed.id)?.query, ofThrowaway, reason: 'the definition is kept');
    // On its page: the reason, not "no results".
    await tester.pageBack();
    await tester.pump(const Duration(seconds: 1));
    _allowUpstreamHeroCollision(tester);
    await tapWhenReady(tester, _tab(Icons.photo_album_outlined));
    // The cards are a row that scrolls sideways; the third one starts off screen.
    await waitForFinder(tester, find.byKey(Key('skylab_collection_card_${doomed.id}')));
    await tester.ensureVisible(find.byKey(Key('skylab_collection_card_${doomed.id}')));
    await tester.pump(const Duration(milliseconds: 500));
    await tapWhenReady(tester, find.byKey(Key('skylab_collection_card_${doomed.id}')));
    await waitForFinder(tester, find.byType(SmartCollectionPage));
    await tester.pump(const Duration(seconds: 1));
    _allowUpstreamHeroCollision(tester);
    await waitForFinder(tester, find.byKey(const Key('skylab_search_album_gone')));
    await checkpoint(tester, '79-collection-album-gone');

    // An album of a partner, shared with the user and then not any more.
    expect(_alexApiKey, isNotEmpty);
    final alex = api.AlbumsApi(api.ApiClient(basePath: '$e2eServer/api')..addDefaultHeader('x-api-key', _alexApiKey));
    final alexAssets = expectedOf('shared-album/alex/takenNewest').take(2).toList();
    final shared = await alex.createAlbum(
      api.CreateAlbumDto(
        albumName: '$_throwawayPrefix shared ${DateTime.now().millisecondsSinceEpoch}',
        assetIds: api.Optional.present(alexAssets),
        albumUsers: api.Optional.present([api.AlbumUserCreateDto(role: api.AlbumUserRole.viewer, userId: ownerId)]),
      ),
    );
    addTearDown(() => alex.deleteAlbum(shared!.id));
    await root.read(backgroundSyncProvider).syncRemote();
    await waitFor(
      tester,
      () {
        unawaited(readAlbums());
        return known.containsKey(shared!.id);
      },
      'the shared album to reach the device',
      seconds: 60,
    );
    final ofShared = SkylabQuery(
      base: emptySearchFilter(),
      advanced: AdvancedCriteria(
        organisation: OrganisationCriteria(
          albumsAny: [NamedRef(id: shared!.id, name: shared.albumName)],
        ),
      ),
    );
    expect(idsOf((await run(ofShared, scopeOf('album-members'))).assets).toSet(), alexAssets.toSet());

    await alex.removeUserFromAlbum(shared.id, ownerId);
    await root.read(backgroundSyncProvider).syncRemote();
    await waitFor(
      tester,
      () {
        unawaited(readAlbums());
        return !known.containsKey(shared.id);
      },
      'the end of the sharing to reach the device',
      seconds: 60,
    );
    final afterRevocation = await run(ofShared, scopeOf('album-members'));
    expect(afterRevocation.assets, isEmpty);
    expect(afterRevocation.status.unavailableAlbumIds, {shared.id});
    // The partner's library is still shared: without the album those assets are found as before.
    expect(
      idsOf((await run(SkylabQuery(base: emptySearchFilter().copyWith(filename: 'sav_')), scopeOf('alex'))).assets),
      containsAll(alexAssets),
    );

    await collections.delete(doomed.id);
    await tester.pump(const Duration(seconds: 1));

    // --- The search screen: an ordered smart search does not grow, or move, by scrolling ------------
    await tester.pageBack();
    await tester.pump(const Duration(seconds: 1));
    _allowUpstreamHeroCollision(tester);
    await tapWhenReady(tester, _tab(Icons.search_rounded));
    await waitForFinder(tester, find.byKey(const Key('search_text_field')));
    // A search without a relevance setting, as one that was saved before SL-005 is when it is
    // edited here: it takes its best matches, whatever they show. (A new search ends where its
    // results stop being relevant: relevance_ui_test.dart.)
    root.read(skylabSearchExtrasProvider.notifier)
      ..stopEditing()
      ..set(criteria: AdvancedCriteria.none, sort: SearchSort.durationLongest, relevance: () => null);
    await tester.pump(const Duration(milliseconds: 300));
    final field = tester.widget<SearchField>(find.byKey(const Key('search_text_field')));
    field.controller!.text = smart['query'] as String;
    field.onSubmitted!(smart['query'] as String);
    await tester.pump(const Duration(milliseconds: 300));
    await waitFor(
      tester,
      () => !root.read(paginatedSearchProvider).isLoading && searchResults().length == wholeSize,
      () => 'the $wholeSize best matches, all at once (${searchResults().length} shown)',
      seconds: 60,
    );
    final onScreen = searchResults();
    expectSameBestMatches(onScreen, bestMatches, 'the screen and the search engine agree');
    expectLongestFirst(
      root.read(paginatedSearchProvider).assets.whereType<RemoteAsset>().toList(),
      'the $wholeSize best matches on the screen',
    );
    expect(find.byKey(const Key('skylab_search_note_sorted')), findsOneWidget);
    await checkpoint(tester, '80-ordered-smart-search');

    // To the end of the list, the way the grid reports it while a finger scrolls.
    final resultList = find.descendant(of: find.byType(Timeline), matching: find.byType(Scrollable)).first;
    final bestMatchesFooter = find.byKey(const Key('skylab_search_best_matches'));
    for (var i = 0; i < 40 && !tester.any(bestMatchesFooter); i++) {
      final position = tester.state<ScrollableState>(resultList).position;
      position.jumpTo(position.maxScrollExtent);
      await tester.pump(const Duration(milliseconds: 400));
    }
    await waitForFinder(tester, bestMatchesFooter);
    await tester.pump(const Duration(seconds: 2));
    expect(root.read(paginatedSearchProvider).isLoading, isFalse, reason: 'the end of the list fetches nothing');
    expect(searchResults(), onScreen, reason: 'nothing was added and nothing moved');
    await checkpoint(tester, '81-ordered-smart-search-end');

    // More, because it was asked for: the next best matches, in order among the others.
    await tester.ensureVisible(find.byKey(const Key('skylab_search_status_action')));
    await tapWhenReady(tester, find.byKey(const Key('skylab_search_status_action')));
    // On v4 the next page can repeat a few of the first; the app shows each result once.
    final atLeast = stableRanking ? 2 * wholeSize : (2 * wholeSize * 0.95).floor();
    await waitFor(
      tester,
      () => !root.read(paginatedSearchProvider).isLoading && searchResults().length >= atLeast,
      () => '${2 * wholeSize} best matches after asking for more (${searchResults().length} shown)',
      seconds: 60,
    );
    expect(searchResults().length, lessThanOrEqualTo(2 * wholeSize));
    expect(searchResults().toSet(), hasLength(searchResults().length), reason: 'no result is shown twice');
    expectLongestFirst(
      root.read(paginatedSearchProvider).assets.whereType<RemoteAsset>().toList(),
      'the ${2 * wholeSize} best matches',
    );
    expect(searchResults().toSet(), containsAll(onScreen));
    await checkpoint(tester, '82-ordered-smart-search-more');
    root.read(skylabSearchExtrasProvider.notifier).clear();
    await tester.pump(const Duration(seconds: 1));
  });

  testWidgets('the saved searches are still there after the app restarts', (tester) async {
    // A new store over the same files is what a relaunch gives the app.
    final expectations = (jsonDecode(File(_expectationsPath).readAsStringSync()) as Map).cast<String, dynamic>();
    final owners = (expectations['owners'] as Map).cast<String, String>();
    final videosAlbumId = ((((expectations['saved'] as Map)['albums'] as Map)['videos']) as Map)['id'] as String;
    final accountKey = libraryScopeAccountKey(
      serverUrl: dbStore.Store.tryGet(StoreKey.serverUrl),
      userId: owners['owner']!,
    );

    final stored = await FileSmartCollectionStore(getApplicationSupportDirectory).read(accountKey);
    final byName = {for (final collection in stored.collections) collection.name: collection};
    expect(byName.keys, containsAll([_savedName, _shortestName]));
    for (final (name, sort) in [
      (_savedName, SearchSort.durationLongest),
      (_shortestName, SearchSort.durationShortest),
    ]) {
      final collection = byName[name]!;
      expect(collection.query.sort, sort, reason: name);
      expect(collection.query.base.isEmpty, isTrue);
      expect(collection.query.advanced.media.kinds, {MediaKind.video});
      expect(collection.query.advanced.organisation.albumsAny.single.id, videosAlbumId);
      expect(collection.libraries.followsApp, isTrue);
    }

    // Other test files expect the defaults.
    await _forgetStoredChoices();
  });
}

/// Ticks the album [albumId] under "In any of these albums" in the open Advanced sheet.
Future<void> _chooseAlbum(WidgetTester tester, String albumId) async {
  await tapWhenReady(tester, find.byKey(const Key('skylab_adv_select_albumsAny')));
  await waitForFinder(tester, find.byKey(const Key('skylab_adv_picker_done')));
  final row = find.byKey(Key('skylab_adv_option_$albumId'));
  if (!tester.any(row)) {
    await tester.scrollUntilVisible(row, 200, scrollable: find.byType(Scrollable).last);
  }
  await tapWhenReady(tester, row);
  await tapWhenReady(tester, find.byKey(const Key('skylab_adv_picker_done')));
  await waitForGone(tester, find.byKey(const Key('skylab_adv_picker_done')));
  await waitForFinder(tester, find.byKey(Key('skylab_adv_selected_albumsAny_$albumId')));
}

/// Upstream tags a thumbnail's "hero" animation with the index of the tab that is active when
/// the thumbnail is built. An asset that is on screen in two tabs (at the top of the main
/// timeline and in the search results, say) can so carry the same tag twice, and a debug build
/// of Flutter then asserts when a page is pushed. A release build has no such assertion. This
/// takes that one assertion away so that the test goes on; anything else still fails it.
void _allowUpstreamHeroCollision(WidgetTester tester) {
  final error = tester.takeException();
  if (error == null) {
    return;
  }
  if (!error.toString().contains('multiple heroes that share the same tag')) {
    // Not the known one: hand it back to the test.
    throw error;
  }
  debugPrint('SKYLAB_NOTE upstream hero tag collision between two tabs (debug-only assertion)');
}
