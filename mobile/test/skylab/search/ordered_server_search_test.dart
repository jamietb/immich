// SL-004: a search with an order of its own is never shown piece by piece.
//
// Reported from release 003: a smart search ordered "longest first" showed the
// first results it had fetched, and every further page that scrolling brought
// was sorted in among them, so results appeared above ones that were already
// on screen. An order is only right over everything it is applied to. So the
// server's results are fetched as a whole first (to the end; for a smart
// search, which has no end, a stated number of best matches), ordered once,
// and more comes only when the user asks for it.
//
// The real planner and the real page scanner run here over a fake server and a
// fake device database.

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/presentation/pages/search/paginated_search.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/search_executor.dart';
import 'package:immich_mobile/skylab/search/search_results.controller.dart';
import 'package:immich_mobile/skylab/search/search_session.provider.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:mocktail/mocktail.dart';
import 'package:openapi/api.dart' as api;

import '../../infrastructure/repository.mock.dart';
import '../partner_search/helpers.dart';

void main() {
  // A screenful is 2 matches and one page; the whole of a smart search is its 6 best matches.
  const limits = ScopedSearchLimits(
    minMatches: 2,
    maxMetadataPages: 1,
    maxSmartPages: 1,
    smartPageSize: 500,
    wholeSmartMatches: 6,
    wholeSmartPages: 5,
    wholeMetadataPages: 4,
  );
  final smart = textFilter(context: 'a dog on a beach');
  final inPictures = textFilter(ocr: 'invoice');

  ResolvedLibraryScope resolve(LibraryScope chosen) =>
      resolveLibraryScope(chosen, ownUserId: ownerId, directory: standardDirectory());
  final allLibraries = resolve(const LibraryScope.all());
  final onlyAlex = resolve(LibraryScope.custom(const {alexId}));

  late FakeSearchServer server;
  late FakeLocalSearch local;

  SkylabSearchExecutor newExecutor() => SkylabSearchExecutor(
    server: ScopedSearchService(server.fetch, limits: limits),
    local: local,
  );

  api.AssetResponseDto video(String id, int seconds, {String owner = ownerId}) =>
      assetDto(owner, id: id, durationMs: seconds * 1000);

  /// A ranking of videos, three to a page, in which the longest come late:
  /// page 1 holds 3, 8 and 2 seconds, page 2 holds 17, 4 and 11, page 3 holds 22, 6 and 14.
  List<List<api.AssetResponseDto>> ranking() => [
    [video('v-3', 3), video('v-8', 8), video('v-2', 2)],
    [video('v-17', 17), video('v-4', 4), video('v-11', 11)],
    [video('v-22', 22), video('v-6', 6), video('v-14', 14)],
  ];
  const everyVideoLongestFirst = ['v-22', 'v-17', 'v-14', 'v-11', 'v-8', 'v-6', 'v-4', 'v-3', 'v-2'];

  setUp(() {
    server = FakeSearchServer([]);
    local = FakeLocalSearch();
  });

  group('the search engine', () {
    test('a smart search in an order of its own is fetched as a whole: the longest video is first, '
        'although the server ranked it on a later page', () async {
      server = FakeSearchServer(ranking().sublist(0, 2));
      final query = SkylabQuery(base: smart, sort: SearchSort.durationLongest);

      final batch = await newExecutor().fetch(query: query, scope: allLibraries);
      final accumulator = SearchAccumulator()..apply(batch, query: query);

      expect(server.requestedPages, [1, 2], reason: 'both pages before anything is returned');
      expect(batch.whole, isTrue);
      expect(batch.next, isNull);
      expect(accumulator.results.ids, ['v-17', 'v-11', 'v-8', 'v-4', 'v-3', 'v-2']);
      expect(accumulator.status.sortedOnDevice, isTrue);
      expect(accumulator.status.isComplete, isTrue);
      expect(accumulator.hasMore, isFalse);
    });

    test('a smart search has no end: the order covers a number of best matches, and that is said', () async {
      server = FakeSearchServer(ranking());
      final query = SkylabQuery(base: smart, sort: SearchSort.durationLongest);

      final batch = await newExecutor().fetch(query: query, scope: allLibraries);
      final accumulator = SearchAccumulator()..apply(batch, query: query);

      expect(server.requestedPages, [1, 2], reason: 'the 6 best matches are on two pages');
      expect(batch.stop, ScopedSearchStop.enough);
      expect(batch.next, const SearchCursor(SearchPlanKind.server, 3));
      expect(accumulator.results.ids, ['v-17', 'v-11', 'v-8', 'v-4', 'v-3', 'v-2']);
      expect(accumulator.status.isBestMatchesOnly, isTrue);
      expect(accumulator.status.found, 6);
      expect(accumulator.status.isComplete, isFalse, reason: 'never presented as everything');
      expect(accumulator.hasMore, isTrue);
      expect(accumulator.continuesOnScroll, isFalse, reason: 'page 3 would put 22 seconds above all of these');
    });

    test('more best matches that were asked for are sorted in among the others', () async {
      server = FakeSearchServer(ranking());
      final query = SkylabQuery(base: smart, sort: SearchSort.durationLongest);
      final executor = newExecutor();
      final accumulator = SearchAccumulator()
        ..apply(
          await executor.fetch(query: query, scope: allLibraries),
          query: query,
        );

      accumulator.apply(
        await executor.fetch(query: query, scope: allLibraries, cursor: accumulator.cursor),
        query: query,
      );

      expect(server.requestedPages, [1, 2, 3]);
      expect(accumulator.results.ids, everyVideoLongestFirst);
      expect(accumulator.status.isBestMatchesOnly, isFalse, reason: 'the server has no more');
      expect(accumulator.status.isComplete, isTrue);
      expect(accumulator.status.found, 9);
    });

    test('shortest first: the same whole, the other way round', () async {
      server = FakeSearchServer(ranking().sublist(0, 2));
      final query = SkylabQuery(base: smart, sort: SearchSort.durationShortest);

      final accumulator = SearchAccumulator()
        ..apply(
          await newExecutor().fetch(query: query, scope: allLibraries),
          query: query,
        );

      expect(accumulator.results.ids, ['v-2', 'v-3', 'v-4', 'v-8', 'v-11', 'v-17']);
    });

    test('text in pictures is not ranked: in an order of its own it is read to its end', () async {
      server = FakeSearchServer([
        [assetDto(ownerId, id: 'c', name: 'c.jpg'), assetDto(ownerId, id: 'e', name: 'e.jpg')],
        [assetDto(ownerId, id: 'a', name: 'a.jpg'), assetDto(ownerId, id: 'd', name: 'd.jpg')],
        [assetDto(ownerId, id: 'b', name: 'b.jpg')],
      ]);
      final query = SkylabQuery(base: inPictures, sort: SearchSort.fileName);

      final batch = await newExecutor().fetch(query: query, scope: allLibraries);
      final accumulator = SearchAccumulator()..apply(batch, query: query);

      expect(server.requestedPages, [1, 2, 3]);
      expect(batch.whole, isTrue);
      expect(accumulator.results.ids, ['a', 'b', 'c', 'd', 'e']);
      expect(accumulator.status.isComplete, isTrue);
      expect(accumulator.status.isBestMatchesOnly, isFalse);
    });

    test('a very large result of that kind stops at a limit, says so, and goes on when asked', () async {
      server = FakeSearchServer([
        for (var page = 0; page < 6; page++) [assetDto(ownerId, id: 'p$page', name: 'name-${9 - page}.jpg')],
      ]);
      final query = SkylabQuery(base: inPictures, sort: SearchSort.fileName);
      final executor = newExecutor();
      final accumulator = SearchAccumulator()
        ..apply(
          await executor.fetch(query: query, scope: allLibraries),
          query: query,
        );

      expect(server.requestedPages, [1, 2, 3, 4]);
      expect(accumulator.status.isIncomplete, isTrue, reason: 'the limit is said, not hidden');
      expect(accumulator.status.isComplete, isFalse);
      expect(accumulator.continuesOnScroll, isFalse);
      expect(accumulator.results.ids, ['p3', 'p2', 'p1', 'p0']);

      accumulator.apply(
        await executor.fetch(query: query, scope: allLibraries, cursor: accumulator.cursor),
        query: query,
      );
      expect(accumulator.results.ids, ['p5', 'p4', 'p3', 'p2', 'p1', 'p0']);
      expect(accumulator.status.isComplete, isTrue);
    });

    test('chosen libraries and advanced filters: the whole is what passes them', () async {
      // Alex's videos, one to a page, among the owner's.
      server = FakeSearchServer([
        [video('o-1', 30), video('alex-5', 5, owner: alexId)],
        [video('o-2', 40), video('alex-9', 9, owner: alexId)],
        [video('alex-7', 7, owner: alexId), video('o-3', 50)],
      ]);
      local.assets.addAll([
        remoteAsset(alexId, id: 'alex-5', type: AssetType.video, durationMs: 5000),
        remoteAsset(alexId, id: 'alex-9', type: AssetType.video, durationMs: 9000),
        remoteAsset(alexId, id: 'alex-7', type: AssetType.video, durationMs: 7000),
      ]);
      final query = SkylabQuery(
        base: smart,
        advanced: const AdvancedCriteria(media: MediaCriteria(kinds: {MediaKind.video})),
        sort: SearchSort.durationLongest,
      );

      final batch = await newExecutor().fetch(query: query, scope: onlyAlex);
      final accumulator = SearchAccumulator()..apply(batch, query: query);

      expect(server.requestedPages, [1, 2, 3], reason: 'a screenful (2 matches) was there after page 2');
      expect(accumulator.results.ids, ['alex-9', 'alex-7', 'alex-5']);
      expect(accumulator.results.owners.toSet(), {alexId});
    });

    test('values the results do not carry are read for the whole result, however large', () async {
      const count = 4500;
      final page = [for (var i = 0; i < count; i++) assetDto(ownerId, id: 'a$i')];
      server = FakeSearchServer([page]);
      local.assets.addAll([for (var i = 0; i < count; i++) remoteAsset(ownerId, id: 'a$i')]);
      local.sortValuesAnswer = {for (var i = 0; i < count; i++) 'a$i': i};
      final query = SkylabQuery(base: inPictures, sort: SearchSort.fileSizeLargest);

      final batch = await newExecutor().fetch(query: query, scope: allLibraries);
      final accumulator = SearchAccumulator()..apply(batch, query: query);

      expect(batch.sortValues, hasLength(count));
      expect(local.sortValueReads, 3, reason: 'in parts, so that no request names thousands of IDs');
      expect(accumulator.results.first.id, 'a${count - 1}');
      expect(accumulator.results.last.id, 'a0');
      expect(accumulator.status.sortUnavailable, isFalse);
    });

    test('in the server\'s own order nothing changes: page by page, as the list is scrolled', () async {
      server = FakeSearchServer(ranking());
      final query = SkylabQuery(base: smart);

      final batch = await newExecutor().fetch(query: query, scope: allLibraries);
      final accumulator = SearchAccumulator()..apply(batch, query: query);

      expect(server.requestedPages, [1]);
      expect(server.requests.single.size, isNull, reason: 'upstream\'s request');
      expect(batch.whole, isFalse);
      expect(accumulator.results.ids, ['v-3', 'v-8', 'v-2']);
      expect(accumulator.continuesOnScroll, isTrue);
    });

    test('a search the device answers is in order from the database and pages by scrolling', () async {
      local.assets.addAll(storedFor(ownerId, 3));
      final query = SkylabQuery(base: emptySearchFilter(), sort: SearchSort.durationLongest);

      final batch = await newExecutor().fetch(query: query, scope: allLibraries);

      expect(batch.kind, SearchPlanKind.local);
      expect(batch.whole, isFalse);
      expect(server.requests, isEmpty);
    });
  });

  group('a smart collection', () {
    late SearchResultsController controller;

    setUp(() {
      server = FakeSearchServer(ranking());
      controller = SearchResultsController(
        executor: newExecutor(),
        resolveScope: ({required bool refreshPartners}) async => allLibraries,
      );
    });

    tearDown(() => controller.dispose());

    final longestFirst = SkylabQuery(base: smart, sort: SearchSort.durationLongest);

    test('the list reaching its end fetches nothing and moves nothing', () async {
      await controller.run(longestFirst);
      final shown = controller.assets.ids;
      expect(shown, ['v-17', 'v-11', 'v-8', 'v-4', 'v-3', 'v-2']);

      await controller.loadMore();
      await controller.loadMore();

      expect(server.requestedPages, [1, 2], reason: 'no request because of scrolling');
      expect(controller.assets.ids, shown);
      expect(controller.state.hasMore, isTrue, reason: 'the ranking goes on, and the screen offers it');
      expect(controller.state.status.isBestMatchesOnly, isTrue);
      expect(controller.state.exactCount, isNull, reason: 'six best matches are not "6 results"');
    });

    test('asking for more brings more, in order among the others', () async {
      await controller.run(longestFirst);

      await controller.loadMore(asked: true);

      expect(server.requestedPages, [1, 2, 3]);
      expect(controller.assets.ids, everyVideoLongestFirst);
      expect(controller.state.hasMore, isFalse);
      expect(controller.state.exactCount, 9);
    });

    test('a refresh fetches the whole again', () async {
      await controller.run(longestFirst);
      await controller.run(longestFirst, keepShowing: true);

      expect(server.requestedPages, [1, 2, 1, 2]);
      expect(controller.assets.ids, ['v-17', 'v-11', 'v-8', 'v-4', 'v-3', 'v-2']);
    });

    test('in the server\'s own order the end of the list still brings the next page', () async {
      await controller.run(SkylabQuery(base: smart));
      expect(controller.assets.ids, ['v-3', 'v-8', 'v-2']);

      await controller.loadMore();

      expect(server.requestedPages, [1, 2]);
      expect(controller.assets.ids, ['v-3', 'v-8', 'v-2', 'v-17', 'v-4', 'v-11'], reason: 'appended, never mixed in');
    });
  });

  group('the search screen', () {
    late PaginatedSearchNotifier notifier;
    late SearchScreenExtras extras;

    setUp(() {
      registerFallbackValue(AssetVisibility.timeline);
      final remoteAssets = MockRemoteAssetRepository();
      when(() => remoteAssets.watchDeletedAssetIds(any(), any())).thenAnswer((_) => const Stream.empty());
      server = FakeSearchServer(ranking());
      extras = const SearchScreenExtras(sort: SearchSort.durationLongest);
      notifier = PaginatedSearchNotifier(
        newExecutor(),
        remoteAssets,
        ({required bool refreshPartners}) async => allLibraries,
        () => extras,
      );
    });

    tearDown(() => notifier.dispose());

    test('scrolling to the end never puts a result above one that is already shown', () async {
      await notifier.search(smart);
      final shown = notifier.state.assets.ids;
      expect(shown, ['v-17', 'v-11', 'v-8', 'v-4', 'v-3', 'v-2']);

      // What the result grid does whenever the list is near its end.
      await notifier.search(smart);
      await notifier.search(smart);

      expect(server.requestedPages, [1, 2]);
      expect(notifier.state.assets.ids, shown);
      expect(notifier.state.nextPage, isNotNull, reason: 'not "no more results": more can be asked for');
      expect(notifier.state.skylab.isBestMatchesOnly, isTrue);
      expect(notifier.state.skylab.found, 6);
    });

    test('"Include more matches" brings the next best matches, in order among the others', () async {
      await notifier.search(smart);

      await notifier.search(smart, asked: true);

      expect(server.requestedPages, [1, 2, 3]);
      expect(notifier.state.assets.ids, everyVideoLongestFirst);
      expect(notifier.state.nextPage, isNull);
      expect(notifier.state.skylab.isComplete, isTrue);
    });

    test('a new search after that one starts again, whatever its order', () async {
      await notifier.search(smart);
      notifier.clear();
      extras = const SearchScreenExtras();

      await notifier.search(smart);

      expect(notifier.state.assets.ids, ['v-3', 'v-8', 'v-2'], reason: 'the server\'s order, first page');
      await notifier.search(smart);
      expect(notifier.state.assets.ids, ['v-3', 'v-8', 'v-2', 'v-17', 'v-4', 'v-11']);
    });

    test('a request that fails while the whole is fetched is retried when asked, not by scrolling', () async {
      server = FakeSearchServer(ranking(), failingPages: {2});
      final remoteAssets = MockRemoteAssetRepository();
      when(() => remoteAssets.watchDeletedAssetIds(any(), any())).thenAnswer((_) => const Stream.empty());
      final failing = PaginatedSearchNotifier(
        newExecutor(),
        remoteAssets,
        ({required bool refreshPartners}) async => allLibraries,
        () => extras,
      );
      addTearDown(failing.dispose);

      await failing.search(smart);
      expect(failing.state.skylab.hasFailed, isTrue);
      expect(failing.state.assets.ids, ['v-8', 'v-3', 'v-2'], reason: 'what was found is kept, in order');

      await failing.search(smart);
      expect(server.requestedPages, [1, 2], reason: 'scrolling does not retry a whole');

      // The retry goes on from the page that failed, for as many best matches again.
      server.failingPages.clear();
      await failing.search(smart, asked: true);
      expect(server.requestedPages, [1, 2, 2, 3]);
      expect(failing.state.assets.ids, everyVideoLongestFirst);
      expect(failing.state.skylab.hasFailed, isFalse);
    });
  });
}
