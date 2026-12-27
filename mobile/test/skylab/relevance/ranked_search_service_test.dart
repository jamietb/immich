// SL-005 – relevance before order: the cut of a ranked search.
//
// A fake server stands in for Immich v4's smart search (fake_ranking.dart): what the app can
// and cannot learn from it is the same. The numbers the settings use are measured against a
// real server and labelled photographs in test/skylab/e2e/relevance_quality_test.dart.

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/relevance/ranked_request.dart';
import 'package:immich_mobile/skylab/relevance/ranked_search.service.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:openapi/api.dart' as api;

import '../partner_search/helpers.dart';
import 'fake_ranking.dart';

const _request = RankedRequest(text: 'a motorbike');
const _everybody = UnrestrictedOwners();
const _strict = RelevanceSettings(preset: RelevancePreset.strict);

void main() {
  RankedSearchService serviceFor(FakeRankingServer server, {RelevanceRules rules = const RelevanceRules()}) =>
      RankedSearchService(server.fetch, count: server.count, rules: rules);

  Future<RankedResult> search(
    RankedSearchService service,
    FakeRankingServer server, {
    RelevanceSettings settings = _strict,
    OwnerFilter owners = _everybody,
    Future<Set<String>> Function(List<String>)? check,
    LibrarySampler? sample,
    bool noSample = false,
    Set<String> excluded = const {},
    int? take,
    int? limit,
    bool fresh = false,
    bool Function()? isCancelled,
    String account = 'server|me',
    RankedRequest request = _request,
  }) => service.run(
    account: account,
    request: request,
    settings: settings,
    owners: owners,
    check: check,
    sample: noSample ? null : (sample ?? server.sample),
    excluded: excluded,
    take: take,
    limit: limit,
    fresh: fresh,
    isCancelled: isCancelled,
  );

  Set<String> ids(RankedResult result) => result.assets.map((asset) => asset.id).toSet();
  int sampleRequests(FakeRankingServer server) => server.requests.length - server.unnamedRequests.length;

  group('with distances (Immich v4)', () {
    test('a strict search returns what is relevant and nothing of the bulk', () async {
      final server = FakeRankingServer.typical();
      final result = await search(serviceFor(server), server);

      expect(result.evidence, RelevanceEvidence.distance);
      expect(ids(result), server.idsLabelled('relevant').toSet());
      expect(result.assets.first.id, 'relevant-0', reason: 'best match first');
      expect(result.ranks['relevant-0'], 1);
      expect(result.stop, RankedStop.boundary);
      expect(result.bestMatchTooWeak, isFalse);

      final report = result.report;
      expect(report.rankReason, isNull);
      expect(report.bulk!.centre, closeTo(0.81, 0.005));
      expect(report.bulk!.spread, closeTo(0.018, 0.004));
      expect(report.bulk!.sampleSize, 300);
      expect(report.bestDistance, 0.64);
      expect(report.bestScore, greaterThan(8));
      expect(report.requiredScore, 4.25);
      expect(report.threshold, closeTo(0.81 - 4.25 * 0.018, 0.02));
      expect(report.qualified, 30);
      expect(report.candidates, 30);
      expect(report.libraryAssets, 1530);
      expect(report.reachesFarSide, isTrue);
      expect(report.warnings, isEmpty);
    });

    test('a new text costs a handful of requests, not thirty', () async {
      final server = FakeRankingServer.typical();
      final result = await search(serviceFor(server), server);

      // The best match, three readings of the sample, how far the ranking reaches, the first
      // results beyond the end, the page of results and one beyond it for the weaker matches.
      expect(server.requests, hasLength(lessThanOrEqualTo(8)));
      expect(sampleRequests(server), 3);
      expect(server.counts, 2, reason: 'how much of the sample the server has, and how much it searches in all');
      expect(result.report.requests, server.requests.length + server.counts);
    });

    test('a looser strictness never loses what a stricter one has, step by step along the whole scale', () async {
      // A bulk with its real tail: the loose settings reach into it.
      final server = FakeRankingServer.of(
        relevant: [for (var i = 0; i < 30; i++) 0.64 + i * 0.002],
        unrelated: Distances.heavyTailed(3000),
      );
      final service = serviceFor(server);

      Set<String>? looser;
      for (var level = RelevanceSettings.minLevel; level <= RelevanceSettings.maxLevel; level++) {
        final result = await search(
          service,
          server,
          settings: RelevanceSettings.standard.atStrictness(level).withLimit(RelevanceSettings.unlimited),
        );
        final found = ids(result);
        if (looser != null) {
          expect(looser.containsAll(found), isTrue, reason: 'level $level has a result that level ${level - 1} lacks');
        }
        if (level <= RelevanceSettings.levels[RelevancePreset.veryStrict]!) {
          expect(found.containsAll(server.idsLabelled('relevant')), isTrue, reason: 'level $level');
        }
        looser = found;
      }
      // And the ends are not the same thing.
      final loosest = await search(service, server, settings: const RelevanceSettings.custom(0));
      final strictest = await search(service, server, settings: const RelevanceSettings.custom(20));
      expect(loosest.assets.length, greaterThan(100));
      expect(strictest.assets.length, lessThan(loosest.assets.length ~/ 3));
    });

    test('a strictness of one\'s own lies between the named ones around it', () async {
      final server = FakeRankingServer.of(
        relevant: [for (var i = 0; i < 30; i++) 0.64 + i * 0.002],
        unrelated: Distances.bell(4000),
      );
      final service = serviceFor(server);
      Future<int> count(RelevanceSettings settings) async =>
          (await search(service, server, settings: settings)).assets.length;

      final broad = await count(const RelevanceSettings(preset: RelevancePreset.broad));
      final between = await count(const RelevanceSettings.custom(5));
      final balanced = await count(RelevanceSettings.standard);
      expect(between, inInclusiveRange(balanced, broad));
      expect(balanced, lessThan(broad));

      final asBalanced = await search(service, server, settings: const RelevanceSettings.custom(7));
      expect(asBalanced.assets.length, balanced, reason: 'position 7 is Balanced');
      expect(asBalanced.report.requiredScore, 3.5);
    });

    test('a search limited to a handful of videos is judged by the whole library, not by the handful', () async {
      // The fault this feature is for: 3 videos of the thing, 14 longer ones of other things.
      final plain = FakeRankingServer.typical();
      final server = FakeRankingServer([
        ...plain.ranking,
        for (final (index, seconds) in const [600, 120, 30].indexed)
          Ranked(
            assetDto(ownerId, id: 'video-relevant-$seconds', durationMs: seconds * 1000),
            0.66 + index * 0.01,
            'relevant video',
            isVideo: true,
          ),
        for (var i = 0; i < 14; i++)
          Ranked(
            assetDto(ownerId, id: 'video-unrelated-$i', durationMs: (i + 20) * 60000),
            0.79 + i * 0.004,
            'unrelated video',
            isVideo: true,
          ),
      ]);
      const videos = RankedRequest(
        text: 'a motorbike',
        filter: {
          'type': {
            'in': ['VIDEO'],
          },
        },
      );

      final strict = await search(serviceFor(server), server, request: videos);
      expect(strict.evidence, RelevanceEvidence.distance);
      expect(ids(strict), {'video-relevant-600', 'video-relevant-120', 'video-relevant-30'});
      expect(
        strict.weaker.map((asset) => asset.id).first,
        'video-unrelated-0',
        reason: 'the closest that did not make it',
      );
      for (var i = 0; i < server.requests.length; i++) {
        if (server.asked[i].filter.containsKey('or')) {
          expect(server.asked[i].filter.containsKey('type'), isFalse, reason: 'the library is measured as a whole');
        }
      }

      final unrestricted = await search(
        serviceFor(server),
        server,
        request: videos,
        settings: const RelevanceSettings(preset: RelevancePreset.unrestricted),
      );
      expect(
        unrestricted.assets,
        hasLength(17),
        reason: 'every video there is: what an order then puts the longest of first',
      );
    });

    test('searches for the same text measure the library once, whatever else they ask for', () async {
      final server = FakeRankingServer.typical(durationOfRelevant: (i) => i.isEven ? 1000 : null);
      final service = serviceFor(server);
      await search(service, server);
      final afterFirst = sampleRequests(server);
      await search(
        service,
        server,
        request: const RankedRequest(
          text: 'a motorbike',
          filter: {
            'type': {
              'in': ['VIDEO'],
            },
          },
        ),
      );
      expect(sampleRequests(server), afterFirst, reason: 'the same text: the same bulk');
      expect(server.counts, 2);

      // Another text is another bulk; what is known about the library and the server is kept.
      await search(service, server, request: const RankedRequest(text: 'a sunflower'));
      expect(sampleRequests(server), afterFirst * 2);
      expect(server.counts, 2);
    });

    test('results that were read are let go after their time, or at once when memory is short (SL-006)', () async {
      final server = FakeRankingServer.typical();
      var now = DateTime(2026, 12, 26, 10);
      final service = RankedSearchService(server.fetch, count: server.count, now: () => now);

      await search(service, server);
      final first = server.requests.length;
      await search(service, server);
      expect(server.requests.length, first, reason: 'the same search again is answered from what was read');

      // Within their time they stay; the owner of the service asks now and then.
      now = now.add(const Duration(minutes: 2));
      service.releaseExpired();
      await search(service, server);
      expect(server.requests.length, first);

      // After it they go, without a new search having to push them out.
      now = now.add(const Duration(minutes: 2));
      service.releaseExpired();
      await search(service, server);
      final second = server.requests.length;
      expect(second, greaterThan(first), reason: 'read again from the server');
      // What was found out about the library is kept: fewer requests than the very first search.
      expect(second - first, lessThan(first));

      // A memory warning lets the results go at once; what was measured of the library stays,
      // so reading them again costs no more than before.
      service.releaseResults();
      await search(service, server);
      expect(server.requests.length - second, inInclusiveRange(1, second - first));
    });

    test('nothing stands out: no results, said why, and the closest are handed back apart', () async {
      final server = FakeRankingServer.of(relevant: const [], unrelated: Distances.bell(1500));
      final result = await search(
        serviceFor(server),
        server,
        settings: const RelevanceSettings(preset: RelevancePreset.veryStrict),
      );

      expect(result.assets, isEmpty, reason: 'nothing is put into an empty answer to fill it');
      expect(result.stop, RankedStop.boundary);
      expect(result.bestMatchTooWeak, isTrue);
      expect(result.report.scanned, 0);
      expect(result.report.bestScore, lessThan(5));
      // What a looser setting would bring first, in the server's order. Not results.
      expect(result.weaker, hasLength(24));
      expect(result.weaker.map((asset) => asset.id), server.ranking.take(24).map((ranked) => ranked.item.id));
      expect(result.report.weaker, 24);
    });

    test('an unrestricted search is not cut by relevance at all, and measures nothing', () async {
      final server = FakeRankingServer.typical();
      final result = await search(
        serviceFor(server),
        server,
        settings: const RelevanceSettings(preset: RelevancePreset.unrestricted),
      );
      expect(result.assets, hasLength(500), reason: 'the automatic limit');
      expect(result.stop, RankedStop.limit);
      expect(result.weaker, isEmpty, reason: 'what follows a limit is more of the search, not weaker matches');
      expect(sampleRequests(server), 0);
      expect(server.counts, 0);
    });

    test('best matches: a number of them, whatever they show, and no judgement', () async {
      final server = FakeRankingServer.typical();
      final result = await search(serviceFor(server), server, settings: const RelevanceSettings.bestMatches(50));

      expect(result.assets, hasLength(50));
      expect(result.assets.map((asset) => asset.id), server.ranking.take(50).map((ranked) => ranked.item.id));
      expect(result.evidence, RelevanceEvidence.rank);
      expect(result.report.rankReason, RankReason.chosen);
      expect(result.report.isRankOnly, isFalse, reason: 'it is what was asked for');
      expect(result.report.rankCap, 50);
      expect(result.stop, RankedStop.boundary);
      expect(result.weaker, hasLength(24));
      expect(result.weaker.first.id, server.ranking[50].item.id);
      expect(sampleRequests(server), 0, reason: 'nothing is measured for a number');
    });

    test('the limit is on candidates, and does not add results to a strict search', () async {
      final server = FakeRankingServer.typical();
      final wide = await search(
        serviceFor(server),
        server,
        settings: const RelevanceSettings(preset: RelevancePreset.strict, candidateLimit: 2000),
      );
      expect(wide.assets, hasLength(30));
      expect(wide.stop, RankedStop.boundary);

      final narrow = await search(
        serviceFor(server),
        server,
        settings: const RelevanceSettings(preset: RelevancePreset.strict, candidateLimit: 25),
      );
      expect(narrow.assets, hasLength(25));
      expect(narrow.stop, RankedStop.limit);
      expect(narrow.report.stoppedAtLimit, isTrue);
    });

    test('"no limit of my own" still ends at the safety limit', () async {
      final server = FakeRankingServer.typical();
      final result = await search(
        serviceFor(server, rules: const RelevanceRules(safetyLimit: 120)),
        server,
        settings: const RelevanceSettings(
          preset: RelevancePreset.unrestricted,
          candidateLimit: RelevanceSettings.unlimited,
        ),
      );
      expect(result.assets, hasLength(120));
      expect(result.stop, RankedStop.limit);
    });

    test('candidates are the results in the chosen libraries; ranks stay those of the server', () async {
      final server = FakeRankingServer.typical(ownerOfRelevant: (i) => i.isEven ? ownerId : alexId);
      final result = await search(serviceFor(server), server, owners: OnlyOwners(const [alexId]));
      expect(result.assets, hasLength(15));
      expect(result.assets.map((asset) => asset.ownerId), everyElement(alexId));
      expect(result.ranks['relevant-1'], 2, reason: 'second in the server\'s ranking, first of the candidates');
      expect(result.report.outsideLibraries, 15);
      expect(result.report.scanned, 30);
    });

    test('conditions only the device can check are checked before a candidate counts', () async {
      final server = FakeRankingServer.typical();
      final checked = <List<String>>[];
      final result = await search(
        serviceFor(server),
        server,
        check: (candidates) async {
          checked.add(candidates);
          return candidates.where((id) => id.endsWith('0') || id.endsWith('5')).toSet();
        },
      );
      expect(ids(result), {
        for (final id in server.idsLabelled('relevant'))
          if (id.endsWith('0') || id.endsWith('5')) id,
      });
      expect(result.report.failedConditions, 24);
      expect(checked, isNotEmpty);
      // What follows the results passes the same conditions.
      expect(result.weaker.map((asset) => asset.id), everyElement(anyOf(endsWith('0'), endsWith('5'))));
    });

    test('assets taken out by hand are no candidates', () async {
      final server = FakeRankingServer.typical();
      final result = await search(serviceFor(server), server, excluded: {'relevant-0', 'relevant-7'});
      expect(result.assets, hasLength(28));
      expect(ids(result), isNot(contains('relevant-0')));
      expect(result.report.takenOut, 2);
    });

    test('another setting, limit or person asking again starts from what was read', () async {
      final server = FakeRankingServer.typical();
      final service = serviceFor(server);
      await search(service, server);
      final afterFirst = server.requests.length;

      final again = await search(service, server);
      expect(server.requests, hasLength(afterFirst), reason: 'the same search costs nothing');
      expect(again.report.requests, 0);
      expect(again.assets, hasLength(30));

      final looser = await search(service, server, settings: const RelevanceSettings(preset: RelevancePreset.broad));
      expect(looser.assets, hasLength(30));
      expect(server.requests.length - afterFirst, lessThanOrEqualTo(2), reason: 'where the looser cut is, no more');
      expect(sampleRequests(server), 3);

      await search(service, server, fresh: true);
      expect(sampleRequests(server), 6, reason: 'a refresh asks everything again');
    });

    test('what was read for one account never answers another', () async {
      final server = FakeRankingServer.typical();
      final service = serviceFor(server);
      await search(service, server, account: 'server|me');
      final afterFirst = server.requests.length;
      await search(service, server, account: 'server|someone-else');
      expect(server.requests.length, afterFirst * 2);

      service.forget('server|me');
      await search(service, server, account: 'server|someone-else');
      expect(server.requests.length, afterFirst * 2, reason: 'forgetting one account leaves the other');
    });

    test('a ranking read a screenful at a time continues where it stopped', () async {
      final server = FakeRankingServer.typical();
      final service = serviceFor(server);
      const unrestricted = RelevanceSettings(preset: RelevancePreset.unrestricted);
      final first = await search(service, server, settings: unrestricted, take: 100);
      expect(first.assets, hasLength(100));
      expect(first.stop, RankedStop.enough);
      expect(first.canContinue, isTrue);

      final second = await search(service, server, settings: unrestricted, take: 200);
      expect(second.assets, hasLength(200));
      expect(second.assets.take(100).map((asset) => asset.id), first.assets.map((asset) => asset.id));
    });

    test('a result the server gives twice is a result once', () async {
      final plain = FakeRankingServer.typical();
      final twice = plain.ranking.firstWhere((ranked) => ranked.item.id == 'relevant-3');
      final server = FakeRankingServer([...plain.ranking, Ranked(twice.item, 0.668, 'relevant')]);
      final result = await search(serviceFor(server), server);
      expect(result.assets, hasLength(30));
      expect(ids(result), hasLength(30));
    });
  });

  group('libraries that are not mostly unrelated', () {
    test('a third of the library is what is searched for: it still stands out', () async {
      // A library about trains, searched for trains. Against the middle of all its distances
      // even the best train is nothing special; against what is not a train it is.
      final server = FakeRankingServer.of(
        relevant: Distances.bell(700, centre: 0.72, spread: 0.0216, seed: 3),
        unrelated: Distances.bell(1300),
      );
      final result = await search(
        serviceFor(server),
        server,
        settings: const RelevanceSettings(preset: RelevancePreset.strict, candidateLimit: 2000),
      );

      expect(result.evidence, RelevanceEvidence.distance);
      expect(result.assets.length, greaterThan(350));
      expect(
        ids(result).difference(server.idsLabelled('relevant').toSet()),
        hasLength(lessThan(8)),
        reason: 'next to nothing that is not what was searched for',
      );
      expect(result.report.bulk!.setAside, greaterThan(0.25));
      expect(result.report.bulk!.centre, closeTo(0.81, 0.012), reason: 'the centre of what is not a train');
      expect(result.report.warnings, contains(RelevanceWarning.lopsidedLibrary));
    });

    test('nearly everything is what is searched for: nothing stands out, and that is what is said', () async {
      final server = FakeRankingServer.of(
        relevant: Distances.bell(1900, centre: 0.78, spread: 0.02, seed: 3),
        unrelated: Distances.bell(100),
      );
      final result = await search(serviceFor(server), server);
      // Not an answer of thousands, and not an invented one either: the way out is a number
      // of best matches, and the closest are there to look at.
      expect(result.assets.length, lessThan(40));
      expect(result.weaker, isNotEmpty);
      expect(result.weaker.map((asset) => asset.id), everyElement(startsWith('relevant-')));
    });
  });

  group('a server that shows a search only part of a large library', () {
    FakeRankingServer large() {
      final server = FakeRankingServer.typical(unrelated: 4000);
      // What is near the search is there; of the rest, one asset in eight.
      server.reachable = {
        ...server.idsLabelled('relevant'),
        for (final (i, id) in server.idsLabelled('unrelated').indexed)
          if (i % 8 == 0) id,
      };
      return server;
    }

    test('the library is still measured as a whole, and the relevant are found', () async {
      final server = large();
      final result = await search(serviceFor(server), server);

      expect(result.evidence, RelevanceEvidence.distance);
      expect(ids(result), server.idsLabelled('relevant').toSet());
      expect(
        result.report.bulk!.centre,
        closeTo(0.81, 0.005),
        reason: 'of the library, not of the part the ranking shows',
      );
      expect(result.report.bulk!.spread, closeTo(0.018, 0.004));
      // And it is noticed, and said.
      expect(result.report.libraryAssets, 4030);
      expect(result.report.reachesFarSide, isFalse);
      expect(result.report.reachShare, lessThan(0.3));
      expect(result.report.warnings, contains(RelevanceWarning.partialRanking));
    });

    test('two requests do not see quite the same part: the results are still results', () async {
      final server = large()..flickering = true;
      final service = serviceFor(server);
      final strict = await search(service, server);
      expect(strict.stop, RankedStop.boundary);
      expect(strict.assets.length, greaterThanOrEqualTo(25));
      expect(ids(strict).difference(server.idsLabelled('relevant').toSet()), isEmpty);

      final broad = await search(service, server, settings: const RelevanceSettings(preset: RelevancePreset.broad));
      expect(ids(strict).difference(ids(broad)), hasLength(lessThanOrEqualTo(2)));
      expect(ids(broad).difference(server.idsLabelled('relevant').toSet()), isEmpty);
    });
  });

  group('without distances', () {
    test('a server whose cursors say nothing: a strictness is a number of best matches, and says so', () async {
      final server = FakeRankingServer.typical()..opaqueCursors = true;
      final service = serviceFor(server);
      final strict = await search(service, server);

      expect(strict.evidence, RelevanceEvidence.rank);
      expect(strict.report.rankReason, RankReason.noDistances);
      expect(strict.report.isRankOnly, isTrue);
      expect(strict.assets, hasLength(25));
      expect(strict.report.rankCap, 25);
      expect(strict.report.warnings, contains(RelevanceWarning.cursorUnreadable));
      expect(sampleRequests(server), 3, reason: 'asked beside the first results, before the cursors were seen');

      // The next text does not ask again: this server's cursors say nothing.
      await search(service, server, request: const RankedRequest(text: 'a sunflower'));
      expect(sampleRequests(server), 3);

      Future<int> count(RelevanceSettings settings) async =>
          (await search(service, server, settings: settings)).assets.length;
      expect(await count(const RelevanceSettings(preset: RelevancePreset.veryStrict)), 10);
      expect(await count(RelevanceSettings.standard), 50);
      expect(await count(const RelevanceSettings(preset: RelevancePreset.broad)), 150);
      // Between the named ones, and beyond them.
      expect(await count(const RelevanceSettings.custom(8)), inInclusiveRange(25, 50));
      expect(await count(const RelevanceSettings.custom(20)), lessThan(10));
      expect(await count(const RelevanceSettings.custom(0)), greaterThan(150));
    });

    test('the stand-in numbers fall as the strictness rises', () {
      const rules = RelevanceRules();
      var before = rules.rankAt(RelevanceSettings.minLevel);
      for (var level = RelevanceSettings.minLevel + 1; level <= RelevanceSettings.maxLevel; level++) {
        expect(rules.rankAt(level), lessThanOrEqualTo(before), reason: 'level $level');
        before = rules.rankAt(level);
      }
      expect(rules.rankAt(RelevanceSettings.maxLevel), greaterThanOrEqualTo(3));
      // And the scores rise, a quarter of a spread a step.
      expect(rules.scoreAt(4), 2.75);
      expect(rules.scoreAt(7), 3.5);
      expect(rules.scoreAt(10), 4.25);
      expect(rules.scoreAt(13), 5.0);
    });

    test('the app has not read the library yet: said as that', () async {
      final server = FakeRankingServer.typical();
      final none = await search(serviceFor(server), server, noSample: true);
      expect(none.report.rankReason, RankReason.noSample);
      expect(none.assets, hasLength(25));

      final service = serviceFor(server);
      var read = false;
      Future<List<String>> sample(int count, {required bool archive}) async =>
          read ? await server.sample(count, archive: archive) : const [];
      final empty = await search(service, server, sample: sample);
      expect(empty.report.rankReason, RankReason.noSample);

      // A moment later the database holds the library: the same search is then judged.
      read = true;
      final judged = await search(service, server, sample: sample, fresh: true);
      expect(judged.evidence, RelevanceEvidence.distance);
      expect(judged.assets, hasLength(30));
    });

    test('a library too small to show a bulk is ranked, not judged', () async {
      final server = FakeRankingServer.typical(relevant: 4, unrelated: 36);
      final result = await search(serviceFor(server), server);
      expect(result.evidence, RelevanceEvidence.rank);
      expect(result.report.rankReason, RankReason.tooFewAssets);
      expect(result.assets, hasLength(25));
    });

    test('a single match, or none, is an answer too', () async {
      final one = FakeRankingServer.typical(relevant: 1, unrelated: 0);
      final single = await search(serviceFor(one), one);
      expect(single.assets, hasLength(1));
      expect(single.stop, RankedStop.exhausted);

      final nothing = FakeRankingServer([]);
      final empty = await search(serviceFor(nothing), nothing);
      expect(empty.assets, isEmpty);
      expect(empty.stop, RankedStop.exhausted);
      expect(empty.bestMatchTooWeak, isFalse, reason: 'there was no match to be too weak');
    });

    test('a server that does not take the request for the sample', () async {
      final server = FakeRankingServer.typical()..refuseSamples = true;
      final result = await search(serviceFor(server), server);
      expect(result.report.rankReason, RankReason.refused);
      expect(result.stop, RankedStop.boundary);
      expect(result.assets, hasLength(25));
    });

    test('a server that has embedded only part of the library', () async {
      final server = FakeRankingServer.typical();
      server.notEmbedded = {
        for (final (i, ranked) in server.ranking.indexed)
          if (i % 3 != 0) ranked.item.id,
      };
      final result = await search(serviceFor(server), server);
      // It counts 300 sampled assets and can rank a third of them: no reading to trust.
      expect(result.report.rankReason, RankReason.incomplete);
    });

    test('the rank stand-ins are candidates of the chosen libraries too', () async {
      final server = FakeRankingServer.typical(ownerOfUnrelated: (i) => i.isEven ? ownerId : alexId)
        ..opaqueCursors = true;
      final result = await search(serviceFor(server), server, owners: OnlyOwners(const [ownerId]));
      expect(result.assets, hasLength(25));
      expect(result.assets.map((asset) => asset.ownerId), everyElement(ownerId));
    });
  });

  group('a server that is not quite what was expected', () {
    test('it takes no cursor of the app\'s making: the end is found with its own cursors', () async {
      final server = FakeRankingServer.typical()..refuseForeignCursors = true;
      final result = await search(serviceFor(server), server);

      expect(result.evidence, RelevanceEvidence.distance, reason: 'the sample needs no cursor of the app\'s making');
      expect(ids(result), server.idsLabelled('relevant').toSet());
      expect(result.stop, RankedStop.boundary);
      expect(result.report.warnings, contains(RelevanceWarning.cutRefused));
      expect(result.report.reachesFarSide, isNull, reason: 'not found out: that question needs such a cursor');
      // The page that holds the end was read again in halves, six times at most.
      expect(server.requests.length, lessThanOrEqualTo(18));

      // A looser setting goes on from there, and a stricter one finds its end the same way.
      final service = serviceFor(server);
      final broad = await search(service, server, settings: const RelevanceSettings(preset: RelevancePreset.broad));
      final strict = await search(service, server);
      expect(ids(broad), ids(strict));
    });

    test('some sampled assets are gone from the server: the readings are of what it has', () async {
      final server = FakeRankingServer.typical();
      Future<List<String>> sample(int count, {required bool archive}) async => [
        ...(await server.sample(count, archive: archive)).skip(20),
        for (var i = 0; i < 20; i++) 'deleted-since-$i',
      ];
      final result = await search(serviceFor(server), server, sample: sample);
      expect(result.evidence, RelevanceEvidence.distance);
      expect(result.report.bulk!.sampleSize, 280);
      expect(result.report.warnings, contains(RelevanceWarning.sampleShort));
      expect(ids(result), server.idsLabelled('relevant').toSet());
    });

    test('it cannot count: the sample is taken at its word', () async {
      final server = FakeRankingServer.typical()..refuseCounts = true;
      final result = await search(serviceFor(server), server);
      expect(result.evidence, RelevanceEvidence.distance);
      expect(result.assets, hasLength(30));
      expect(result.report.warnings, contains(RelevanceWarning.countUnavailable));
      expect(result.report.libraryAssets, isNull);
    });

    test('a search by picture does not measure the library on the picture itself', () async {
      final server = FakeRankingServer.typical();
      const byPicture = RankedRequest(assetId: 'relevant-0');
      final sampled = await server.sample(300, archive: false);
      await search(
        serviceFor(server),
        server,
        request: byPicture,
        sample: (count, {required archive}) async => [...sampled, 'relevant-0'],
      );
      for (var i = 0; i < server.requests.length; i++) {
        final any = server.asked[i].filter['or'];
        if (any is List) {
          expect(any, isNot(contains(containsPair('id', containsPair('eq', 'relevant-0')))));
        }
      }
    });
  });

  group('when something goes wrong', () {
    test('a failed request ends the search as failed, with what was found', () async {
      final server = FakeRankingServer.typical();
      final service = serviceFor(server);
      server.failNext = api.ApiException(503, 'down');
      final failed = await search(service, server);
      expect(failed.stop, RankedStop.error);
      expect(failed.error, isA<api.ApiException>());

      final retried = await search(service, server);
      expect(retried.stop, RankedStop.boundary);
      expect(retried.assets, hasLength(30));
    });

    test('a superseded search stops and returns nothing to show', () async {
      final server = FakeRankingServer.typical();
      var calls = 0;
      final result = await search(serviceFor(server), server, isCancelled: () => ++calls > 1);
      expect(result.stop, RankedStop.cancelled);
    });

    test('a search that fills its limit from sparse candidates gives up at the scan budget', () async {
      final server = FakeRankingServer.typical(unrelated: 3000);
      final result = await search(
        serviceFor(server, rules: const RelevanceRules(scanBudget: 600)),
        server,
        settings: const RelevanceSettings(preset: RelevancePreset.unrestricted),
        check: (candidates) async => {},
      );
      expect(result.assets, isEmpty);
      expect(result.stop, RankedStop.budget);
      expect(result.scanned, lessThanOrEqualTo(1000));
    });

    test('two searches for the same thing at once do not read the ranking twice', () async {
      final server = FakeRankingServer.typical();
      final service = serviceFor(server);
      final both = await Future.wait([search(service, server), search(service, server)]);
      expect(ids(both[0]), ids(both[1]));
      expect(sampleRequests(server), 3, reason: 'the second waits for the first and uses what it read');
    });

    test('what lies beyond the results cannot be read: the results are still there', () async {
      final server = FakeRankingServer.typical();
      final result = await search(
        serviceFor(server),
        server,
        // The results can be checked; what follows them cannot.
        check: (candidates) async => candidates.any((id) => id.startsWith('unrelated'))
            ? throw StateError('database closed')
            : candidates.toSet(),
      );
      expect(result.stop, RankedStop.boundary);
      expect(result.assets, hasLength(30));
      expect(result.weaker, isEmpty);
      expect(result.report.warnings, contains(RelevanceWarning.weakerUnavailable));
    });
  });
}
