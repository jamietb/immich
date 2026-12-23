// SL-005 – relevance before order, in the one search path.
//
// The executor every search runs through hands a ranked search that has a relevance setting to
// the relevance engine, and what comes back is the list of results: an order then only orders
// it. What matters here:
//   * changing the order never changes which assets are results, and asks the server nothing;
//   * a search without a setting (every search saved before SL-005) is read as it always was;
//   * a candidate limit is where the search stops until the person asks for more;
//   * the chosen libraries, the advanced conditions, the albums and what was taken out by hand
//     all still hold.

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/extensions/asset_extensions.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/relevance/ranked_search.service.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/search_executor.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:openapi/api.dart' as api;

import '../partner_search/helpers.dart';
import 'fake_ranking.dart';

const strict = RelevanceSettings(preset: RelevancePreset.strict);
const unrestricted = RelevanceSettings(preset: RelevancePreset.unrestricted);
const holiday = NamedRef(id: 'album-holiday', name: 'Holiday');
const gone = NamedRef(id: 'album-gone', name: 'Deleted trip');

void main() {
  final clock = DateTime(2026, 12, 22, 10);
  ResolvedLibraryScope resolve(LibraryScope scope) =>
      resolveLibraryScope(scope, ownUserId: ownerId, directory: standardDirectory());
  final allLibraries = resolve(const LibraryScope.all());
  final onlyAlex = resolve(LibraryScope.custom(const {alexId}));

  late FakeRankingServer ranking;
  late FakeSearchServer legacy;
  late FakeLocalSearch local;
  late SkylabSearchExecutor executor;

  /// The engine over [server], and a device database that knows every asset the server ranks.
  void serve(FakeRankingServer server) {
    ranking = server;
    legacy = FakeSearchServer([
      [for (final ranked in server.ranking.take(40)) ranked.item],
    ]);
    local = FakeLocalSearch([for (final ranked in server.ranking) ranked.item.toDto()]);
    executor = SkylabSearchExecutor(
      server: ScopedSearchService(legacy.fetch),
      local: local,
      now: () => clock,
      ranked: RankedSearchService(server.fetch, count: server.count),
      account: () => 'https://photos.skylab.test|$ownerId',
    );
  }

  setUp(() => serve(FakeRankingServer.typical()));

  SkylabQuery motorbikes({
    SearchSort sort = SearchSort.automatic,
    SearchSort? thenBy,
    RelevanceSettings? relevance = strict,
    AdvancedCriteria advanced = AdvancedCriteria.none,
    Set<String> excluded = const {},
  }) => SkylabQuery(
    base: textFilter(context: 'a motorbike'),
    advanced: advanced,
    sort: sort,
    thenBy: thenBy,
    relevance: relevance,
    excluded: excluded,
  );

  Set<String> idsOf(SearchBatch batch) => {for (final asset in batch.assets) asset.id};
  Set<String> relevant() => ranking.idsLabelled('relevant').toSet();

  group('which search is read how', () {
    test('a ranked search with a relevance setting is read by the engine, and ends where relevance does', () async {
      final batch = await executor.fetch(query: motorbikes(), scope: allLibraries);

      expect(idsOf(batch), relevant());
      expect(batch.assets, hasLength(30));
      expect(batch.stop, ScopedSearchStop.exhausted);
      expect(batch.next, isNull, reason: 'the results are all there: nothing follows');
      expect(batch.whole, isTrue);
      expect(batch.replaces, isTrue);
      expect(batch.relevance!.evidence, RelevanceEvidence.distance);
      expect(batch.relevance!.stop, RankedStop.boundary);
      expect(batch.relevance!.settings, strict);
      expect(batch.ranks!.values.toSet(), {for (var rank = 1; rank <= 30; rank++) rank});
      expect(legacy.requests, isEmpty, reason: 'the page-by-page search is not used');
      expect(executor.usesRelevance(motorbikes()), isTrue);
    });

    test('without a setting it is read as before SL-005: by pages, without a cut', () async {
      final query = motorbikes(relevance: null);
      final batch = await executor.fetch(query: query, scope: allLibraries);

      expect(executor.usesRelevance(query), isFalse);
      expect(legacy.requests, isNotEmpty);
      expect(ranking.requests, isEmpty);
      expect(batch.relevance, isNull);
      expect(batch.ranks, isNull);
      expect(batch.assets, hasLength(40), reason: 'everything the server returned, relevant or not');
    });

    test('a search the server does not rank has no relevance, whatever its setting says', () async {
      final query = SkylabQuery(
        base: textFilter(filename: 'asset'),
        relevance: strict,
      );
      final batch = await executor.fetch(query: query, scope: allLibraries);

      expect(executor.usesRelevance(query), isFalse);
      expect(query.effectiveRelevance, isNull);
      expect(batch.relevance, isNull);
      expect(ranking.requests, isEmpty);
    });

    test('an executor without the engine reads every ranked search the old way', () async {
      final plain = SkylabSearchExecutor(server: ScopedSearchService(legacy.fetch), local: local, now: () => clock);
      final batch = await plain.fetch(query: motorbikes(), scope: allLibraries);

      expect(plain.usesRelevance(motorbikes()), isFalse);
      expect(batch.relevance, isNull);
      expect(legacy.requests, isNotEmpty);
    });
  });

  group('an order is an order of what qualified', () {
    test('changing the order alone changes no result and asks the server nothing more', () async {
      final byRelevance = await executor.fetch(query: motorbikes(), scope: allLibraries);
      final asked = ranking.requests.length;

      for (final sort in SearchSort.values) {
        final ordered = await executor.fetch(
          query: motorbikes(sort: sort),
          scope: allLibraries,
        );
        expect(idsOf(ordered), idsOf(byRelevance), reason: sort.name);
        expect(ordered.whole, isTrue, reason: sort.name);
      }
      expect(ranking.requests, hasLength(asked), reason: 'what was read for the search is used again');
    });

    test('videos only, strict, longest first: the relevant videos by length, and no other video', () async {
      // Three relevant videos among photographs, and unrelated videos that are far longer.
      serve(
        FakeRankingServer.typical(
          durationOfRelevant: (index) => switch (index) {
            2 => 30000,
            9 => 600000,
            17 => 120000,
            _ => null,
          },
          durationOfUnrelated: (index) => index % 40 == 0 ? 3600000 : null,
        ),
      );
      final query = SkylabQuery(
        base: textFilter(context: 'a motorbike').copyWith(mediaType: AssetType.video),
        sort: SearchSort.durationLongest,
        relevance: strict,
      );
      final accumulator = SearchAccumulator()
        ..apply(
          await executor.fetch(query: query, scope: allLibraries),
          query: query,
        );

      expect(accumulator.results.map((asset) => asset.durationMs), [600000, 120000, 30000]);
      expect(accumulator.results.map((asset) => asset.id), ['relevant-9', 'relevant-17', 'relevant-2']);
      expect(accumulator.status.sortedOnDevice, isTrue);
      expect(accumulator.status.relevance!.stop, RankedStop.boundary);
      expect(accumulator.hasMore, isFalse);
      expect(ranking.asked.last.filter['type'], {
        'in': ['VIDEO'],
      }, reason: 'the server ranks the videos only');
    });

    test('results an order leaves equal go by the ranking: best match first', () async {
      // Every relevant result is a video of one of two lengths.
      serve(FakeRankingServer.typical(durationOfRelevant: (index) => index.isEven ? 60000 : 20000));
      final query = motorbikes(sort: SearchSort.durationLongest);
      final accumulator = SearchAccumulator()
        ..apply(
          await executor.fetch(query: query, scope: allLibraries),
          query: query,
        );

      final ranks = [for (final asset in accumulator.results) accumulator.rankOf(asset.id)!];
      expect(accumulator.results.take(15).map((asset) => asset.durationMs), everyElement(60000));
      expect(accumulator.results.skip(15).map((asset) => asset.durationMs), everyElement(20000));
      expect(ranks.take(15), [for (var rank = 1; rank <= 30; rank += 2) rank]);
      expect(ranks.skip(15), [for (var rank = 2; rank <= 30; rank += 2) rank]);
    });

    test('a second order of one\'s own comes before the ranking', () async {
      serve(FakeRankingServer.typical(durationOfRelevant: (index) => index.isEven ? 60000 : 20000));
      final query = motorbikes(sort: SearchSort.durationLongest, thenBy: SearchSort.fileNameDescending);
      final accumulator = SearchAccumulator()
        ..apply(
          await executor.fetch(query: query, scope: allLibraries),
          query: query,
        );

      final names = [for (final asset in accumulator.results.take(15)) asset.name];
      expect(names, [...names]..sort((a, b) => b.compareTo(a)), reason: 'Z to A within one length');
      expect(accumulator.results.take(15).map((asset) => asset.durationMs), everyElement(60000));
    });

    test('an order by something only the database knows reads it for the results, and for no more', () async {
      local.sortValuesAnswer = {for (final (index, id) in ranking.idsLabelled('relevant').indexed) id: 1000 - index};
      final query = motorbikes(sort: SearchSort.fileSizeSmallest, thenBy: SearchSort.ratingHighest);
      final batch = await executor.fetch(query: query, scope: allLibraries);
      final accumulator = SearchAccumulator()..apply(batch, query: query);

      expect(batch.sortValues, hasLength(30));
      expect(batch.thenValues, hasLength(30));
      expect(accumulator.results.first.id, 'relevant-29', reason: 'the smallest file');
      expect(accumulator.status.sortUnavailable, isFalse);
    });
  });

  group('how far the search looks', () {
    test('a candidate limit is where it stops, and more is looked at only when asked', () async {
      final query = motorbikes(relevance: const RelevanceSettings(preset: RelevancePreset.strict, candidateLimit: 25));
      final accumulator = SearchAccumulator();
      final first = await executor.fetch(query: query, scope: allLibraries);
      accumulator.apply(first, query: query);

      expect(first.assets, hasLength(25));
      expect(first.stop, ScopedSearchStop.budget);
      expect(first.relevance!.stop, RankedStop.limit);
      expect(first.relevance!.stoppedAtLimit, isTrue);
      expect(first.next, const SearchCursor(SearchPlanKind.server, 1, limit: 50));
      expect(accumulator.status.isAtCandidateLimit, isTrue);
      expect(accumulator.hasMore, isTrue);
      expect(accumulator.continuesOnScroll, isFalse, reason: 'the end of the list is not a request for more');

      accumulator.apply(
        await executor.fetch(query: query, scope: allLibraries, cursor: accumulator.cursor),
        query: query,
      );
      expect(accumulator.results, hasLength(30), reason: 'the 25 and the five that follow, not 25 + 30');
      expect(accumulator.status.relevance!.stop, RankedStop.boundary);
      expect(accumulator.status.scanned, lessThan(60));
      expect(accumulator.hasMore, isFalse);
    });

    test('"Unrestricted" in the server\'s order comes a screenful at a time', () async {
      final query = motorbikes(relevance: unrestricted);
      final accumulator = SearchAccumulator();
      final first = await executor.fetch(query: query, scope: allLibraries);
      accumulator.apply(first, query: query);

      expect(first.assets, hasLength(SkylabSearchExecutor.rankedScreenful));
      expect(first.whole, isFalse);
      expect(first.stop, ScopedSearchStop.enough);
      expect(accumulator.continuesOnScroll, isTrue);
      expect(accumulator.results.take(30).map((asset) => asset.id).toSet(), relevant(), reason: 'best matches first');

      accumulator.apply(
        await executor.fetch(query: query, scope: allLibraries, cursor: accumulator.cursor),
        query: query,
      );
      expect(accumulator.results, hasLength(2 * SkylabSearchExecutor.rankedScreenful));
      expect({for (final asset in accumulator.results) asset.id}, hasLength(accumulator.results.length));
    });

    test('"Unrestricted" stops at the automatic limit, and says so', () async {
      final query = motorbikes(relevance: unrestricted, sort: SearchSort.takenNewest);
      final batch = await executor.fetch(query: query, scope: allLibraries);

      expect(batch.assets, hasLength(const RelevanceRules().automaticLimit));
      expect(batch.whole, isTrue, reason: 'put in an order of its own: shown when it is all there');
      expect(batch.relevance!.stoppedAtLimit, isTrue);
      expect(batch.next!.limit, 2 * const RelevanceRules().automaticLimit);
    });

    test('nothing fits closely enough: no results, and the report says why', () async {
      serve(FakeRankingServer.typical(relevant: 0));
      final query = motorbikes(relevance: const RelevanceSettings(preset: RelevancePreset.veryStrict));
      final accumulator = SearchAccumulator()
        ..apply(
          await executor.fetch(query: query, scope: allLibraries),
          query: query,
        );

      expect(accumulator.results, isEmpty);
      expect(accumulator.status.nothingQualifies, isTrue);
      expect(accumulator.status.isComplete, isTrue);
      expect(accumulator.hasMore, isFalse);
    });

    test('a refresh asks the server again; anything else uses what was read', () async {
      await executor.fetch(query: motorbikes(), scope: allLibraries);
      final asked = ranking.requests.length;

      await executor.fetch(query: motorbikes(), scope: allLibraries);
      expect(ranking.requests, hasLength(asked));

      await executor.fetch(query: motorbikes(), scope: allLibraries, fresh: true);
      expect(ranking.requests.length, greaterThan(asked));
    });

    test('a failure is reported, and the search can be tried again from where it was', () async {
      ranking.failNext = Exception('offline');
      final query = motorbikes();
      final accumulator = SearchAccumulator();
      final failed = await executor.fetch(query: query, scope: allLibraries);
      accumulator.apply(failed, query: query);

      expect(failed.stop, ScopedSearchStop.error);
      expect(accumulator.status.hasFailed, isTrue);
      expect(accumulator.status.nothingQualifies, isFalse);
      expect(accumulator.hasMore, isTrue);

      accumulator.apply(
        await executor.fetch(query: query, scope: allLibraries, cursor: accumulator.cursor),
        query: query,
      );
      expect({for (final asset in accumulator.results) asset.id}, relevant());
    });
  });

  group('what else a search asks for still holds', () {
    test('chosen libraries: only their assets are results', () async {
      serve(FakeRankingServer.typical(ownerOfRelevant: (index) => index % 3 == 0 ? alexId : ownerId));
      final batch = await executor.fetch(query: motorbikes(), scope: onlyAlex);

      expect(batch.assets, hasLength(10));
      expect(batch.assets.map((asset) => asset.ownerId), everyElement(alexId));
      expect(batch.restricted, isTrue);
    });

    test('advanced conditions are checked on the device, for the chosen owners only', () async {
      local.matches = (request, asset) => asset.id.endsWith('7');
      final query = motorbikes(
        advanced: const AdvancedCriteria(media: MediaCriteria(megapixels: NumRange(min: 12))),
      );
      final batch = await executor.fetch(query: query, scope: allLibraries);

      expect(idsOf(batch), {'relevant-7', 'relevant-17', 'relevant-27'});
      final checks = local.callsOf(LocalCallKind.filterIds);
      expect(checks, isNotEmpty);
      expect(checks.first.request!.query.advanced, query.advanced);
      expect(checks.first.request!.query.base.context, isNull, reason: 'the text is the server\'s to judge');
    });

    test('albums are the server\'s to search, any of them, and gone albums are told', () async {
      local.albumNames = {holiday.id: 'Holiday'};
      local.albumAssets = {
        holiday.id: {'relevant-1', 'relevant-2', 'unrelated-5'},
      };
      final query = motorbikes(
        advanced: const AdvancedCriteria(organisation: OrganisationCriteria(albumsAny: [holiday, gone])),
      );
      final batch = await executor.fetch(query: query, scope: allLibraries);

      expect(ranking.asked.last.filter['albumIds'], {
        'any': [holiday.id],
      });
      expect(idsOf(batch), {'relevant-1', 'relevant-2'});
      expect(batch.unavailableAlbumIds, {gone.id});
    });

    test('a search limited to albums that are all gone asks nobody', () async {
      final query = motorbikes(
        advanced: const AdvancedCriteria(organisation: OrganisationCriteria(albumsAny: [gone])),
      );
      final batch = await executor.fetch(query: query, scope: allLibraries);

      expect(batch.assets, isEmpty);
      expect(batch.unavailableAlbumIds, {gone.id});
      expect(ranking.requests, isEmpty, reason: 'never replaced by a wider search');
    });

    test('what was taken out by hand is not a result, and stays out in every order', () async {
      const out = {'relevant-0', 'relevant-12'};
      for (final sort in [SearchSort.automatic, SearchSort.fileName]) {
        final batch = await executor.fetch(
          query: motorbikes(sort: sort, excluded: out),
          scope: allLibraries,
        );
        expect(idsOf(batch), relevant().difference(out), reason: sort.name);
      }
    });

    test('a search by picture does not find the picture itself', () async {
      final query = SkylabQuery(
        base: emptySearchFilter().copyWith(assetId: 'relevant-0'),
        relevance: const RelevanceSettings(preset: RelevancePreset.unrestricted, candidateLimit: 50),
      );
      final batch = await executor.fetch(query: query, scope: allLibraries);

      expect(ranking.asked.last.assetId, 'relevant-0');
      expect(ranking.asked.last.text, isNull);
      expect(idsOf(batch), isNot(contains('relevant-0')));
      expect(batch.assets, hasLength(50));
    });

    test('a picture that is gone is reported as that, and nothing is searched in its place', () async {
      final query = SkylabQuery(
        base: emptySearchFilter().copyWith(assetId: 'deleted-asset'),
        relevance: strict,
      );
      ranking.failAlways = api.ApiException(400, '{"message":"Not found or no asset.read access"}');
      final accumulator = SearchAccumulator()
        ..apply(
          await executor.fetch(query: query, scope: allLibraries),
          query: query,
        );

      expect(accumulator.status.referenceUnavailable, isTrue);
      expect(accumulator.status.hasFailed, isFalse, reason: 'trying again would give the same answer');
      expect(accumulator.results, isEmpty);
      expect(accumulator.hasMore, isFalse);
      expect(
        ranking.requests.length,
        lessThanOrEqualTo(5),
        reason: 'the requests that go out together, and none after the refusal',
      );
    });

    test('the same refusal of a search by text is a failure like any other', () async {
      ranking.failNext = api.ApiException(400, 'Bad Request');
      final query = motorbikes();
      final accumulator = SearchAccumulator()
        ..apply(
          await executor.fetch(query: query, scope: allLibraries),
          query: query,
        );

      expect(accumulator.status.referenceUnavailable, isFalse);
      expect(accumulator.status.hasFailed, isTrue);
    });

    test('a search without a setting leaves out what was taken out by hand, too', () async {
      final out = {legacy.pages.first.first.id};
      final batch = await executor.fetch(
        query: motorbikes(relevance: null, excluded: out),
        scope: allLibraries,
      );

      expect(idsOf(batch).intersection(out), isEmpty);
      expect(batch.assets, hasLength(39));
    });
  });

  group('what the library is measured on, and what is handed on beside the results', () {
    test('the sample is of everything the server searches for the account, whatever libraries are chosen', () async {
      await executor.fetch(query: motorbikes(), scope: onlyAlex);

      final sampled = local.callsOf(LocalCallKind.sampleIds).single;
      expect(
        sampled.ownerIds,
        {ownerId, alexId, blakeId},
        reason:
            'the user and the partners in the timeline: how well a picture fits a text does not depend on the choice',
      );
      expect(sampled.limit, 300);
    });

    test('what follows the results comes with them, apart: not a result, in the server\'s order', () async {
      final query = motorbikes(sort: SearchSort.fileName);
      final batch = await executor.fetch(query: query, scope: allLibraries);
      final accumulator = SearchAccumulator()..apply(batch, query: query);

      expect(idsOf(batch), relevant());
      expect(batch.weaker, hasLength(24));
      expect(batch.weaker.map((asset) => asset.id), ranking.ranking.skip(30).take(24).map((ranked) => ranked.item.id));
      expect(accumulator.results, hasLength(30), reason: 'the results, and only those, are put in the order');
      expect(accumulator.status.weaker, batch.weaker);
      expect(accumulator.status.relevance!.weaker, 24);
      expect(accumulator.hasMore, isFalse, reason: 'what was left out is not "more of the search"');
    });

    test('what follows the results is of the chosen libraries and passes the other conditions too', () async {
      serve(FakeRankingServer.typical(ownerOfUnrelated: (i) => i.isEven ? alexId : ownerId));
      local.matches = (request, asset) => !asset.id.endsWith('3');
      final query = motorbikes(
        relevance: const RelevanceSettings(preset: RelevancePreset.veryStrict),
        advanced: const AdvancedCriteria(media: MediaCriteria(megapixels: NumRange(min: 12))),
      );
      final batch = await executor.fetch(query: query, scope: onlyAlex);

      expect(batch.assets, isEmpty, reason: 'what fits belongs to somebody else');
      expect(batch.weaker, isNotEmpty);
      expect(batch.weaker.map((asset) => asset.ownerId), everyElement(alexId));
      expect(batch.weaker.map((asset) => asset.id), everyElement(isNot(endsWith('3'))));
    });

    test('a number of best matches: those, and no more by scrolling', () async {
      final query = motorbikes(relevance: const RelevanceSettings.bestMatches(50));
      final batch = await executor.fetch(query: query, scope: allLibraries);
      final accumulator = SearchAccumulator()..apply(batch, query: query);

      expect(batch.assets, hasLength(50));
      expect(batch.relevance!.rankReason, RankReason.chosen);
      expect(accumulator.hasMore, isFalse);
      expect(accumulator.continuesOnScroll, isFalse);
      expect(accumulator.status.weaker, hasLength(24));
    });
  });

  group('an empty result says which of several things it is', () {
    Future<ScopedSearchStatus> statusOf(SkylabQuery query, ResolvedLibraryScope scope) async {
      final accumulator = SearchAccumulator()
        ..apply(
          await executor.fetch(query: query, scope: scope),
          query: query,
        );
      expect(accumulator.results, isEmpty);
      return accumulator.status;
    }

    test('the server returned nothing', () async {
      serve(FakeRankingServer([]));
      final status = await statusOf(motorbikes(), allLibraries);
      expect(status.emptyReason, EmptyReason.noCandidates);
      expect(status.nothingQualifies, isFalse);
      expect(status.weaker, isEmpty);
    });

    test('what fits is not in the chosen libraries', () async {
      final status = await statusOf(motorbikes(), onlyAlex);
      expect(status.emptyReason, EmptyReason.outsideLibraries);
      expect(status.relevance!.outsideLibraries, 30);
    });

    test('what fits fails another condition', () async {
      local.matches = (request, asset) => false;
      final status = await statusOf(
        motorbikes(
          advanced: const AdvancedCriteria(media: MediaCriteria(megapixels: NumRange(min: 12))),
        ),
        allLibraries,
      );
      expect(status.emptyReason, EmptyReason.failedConditions);
      expect(status.relevance!.failedConditions, 30);
    });

    test('what fits was taken out by hand', () async {
      final status = await statusOf(motorbikes(excluded: relevant()), allLibraries);
      expect(status.emptyReason, EmptyReason.takenOut);
      expect(status.relevance!.takenOut, 30);
    });

    test('nothing stands out enough for the setting', () async {
      serve(FakeRankingServer.typical(relevant: 0));
      final status = await statusOf(
        motorbikes(relevance: const RelevanceSettings(preset: RelevancePreset.veryStrict)),
        allLibraries,
      );
      expect(status.emptyReason, EmptyReason.notRelevantEnough);
      expect(status.nothingQualifies, isTrue);
      expect(status.weaker, hasLength(24), reason: 'the closest there are, to look at');
    });

    test('the search stopped before it found anything', () async {
      local.matches = (request, asset) => false;
      final query = motorbikes(
        relevance: unrestricted,
        advanced: const AdvancedCriteria(media: MediaCriteria(megapixels: NumRange(min: 12))),
      );
      executor = SkylabSearchExecutor(
        server: ScopedSearchService(legacy.fetch),
        local: local,
        now: () => clock,
        ranked: RankedSearchService(ranking.fetch, count: ranking.count, rules: const RelevanceRules(scanBudget: 200)),
        account: () => 'https://photos.skylab.test|$ownerId',
      );
      final status = await statusOf(query.copyWith(sort: SearchSort.fileName), allLibraries);
      expect(status.emptyReason, EmptyReason.stoppedEarly);
      expect(status.isIncomplete, isTrue);
    });

    test('a search that has results, or failed, has no such reason', () async {
      final query = motorbikes();
      final found = SearchAccumulator()
        ..apply(
          await executor.fetch(query: query, scope: allLibraries),
          query: query,
        );
      expect(found.status.emptyReason, isNull);

      ranking.failNext = api.ApiException(503, 'down');
      final failed = SearchAccumulator()
        ..apply(
          await executor.fetch(query: query, scope: allLibraries, fresh: true),
          query: query,
        );
      expect(failed.status.hasFailed, isTrue);
      expect(failed.status.emptyReason, isNull);
    });
  });

  group('the order the device applies', () {
    final a = remoteAsset(ownerId, id: 'a', name: 'b.jpg', durationMs: 5000, createdAt: DateTime.utc(2025, 1, 3));
    final b = remoteAsset(ownerId, id: 'b', name: 'a.jpg', durationMs: 5000, createdAt: DateTime.utc(2025, 1, 2));
    final c = remoteAsset(ownerId, id: 'c', name: 'c.jpg', durationMs: 9000, createdAt: DateTime.utc(2025, 1, 1));
    final photo = remoteAsset(ownerId, id: 'p', name: 'p.jpg', createdAt: DateTime.utc(2025, 1, 4));
    List<String> sorted(Comparator<RemoteAsset> order) => ([a, b, c, photo]..sort(order)).map((x) => x.id).toList();

    test('equal results: the second order, then the ranking, then newest first', () {
      expect(sorted(deviceComparator(SearchSort.durationLongest)!), ['c', 'a', 'b', 'p'], reason: 'newest first');
      expect(sorted(deviceComparator(SearchSort.durationLongest, ranks: const {'b': 1, 'a': 2, 'c': 3, 'p': 4})!), [
        'c',
        'b',
        'a',
        'p',
      ], reason: 'best match first');
      expect(
        sorted(
          deviceComparator(
            SearchSort.durationLongest,
            thenBy: SearchSort.fileNameDescending,
            ranks: const {'b': 1, 'a': 2, 'c': 3, 'p': 4},
          )!,
        ),
        ['c', 'a', 'b', 'p'],
        reason: 'the second order comes before the ranking',
      );
    });

    test('a second order by the same thing says nothing', () {
      expect(
        sorted(deviceComparator(SearchSort.durationLongest, thenBy: SearchSort.durationShortest)!),
        sorted(deviceComparator(SearchSort.durationLongest)!),
      );
    });

    test('a second order by something only the database knows needs its values', () {
      final order = deviceComparator(
        SearchSort.durationLongest,
        thenBy: SearchSort.fileSizeLargest,
        thenValues: const {'a': 10, 'b': 20},
      )!;
      expect(sorted(order), ['c', 'b', 'a', 'p']);
      // Without the values the second order is passed over; the first still stands.
      expect(sorted(deviceComparator(SearchSort.durationLongest, thenBy: SearchSort.fileSizeLargest)!), [
        'c',
        'a',
        'b',
        'p',
      ]);
    });

    test('the automatic order is the ranking when there is one, and nothing the device can apply otherwise', () {
      expect(deviceComparator(SearchSort.automatic), isNull);
      expect(sorted(deviceComparator(SearchSort.automatic, ranks: const {'p': 1, 'c': 2, 'b': 3, 'a': 4})!), [
        'p',
        'c',
        'b',
        'a',
      ]);
    });
  });
}
