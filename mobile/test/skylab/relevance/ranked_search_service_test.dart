// SL-005 – relevance before order: the cut of a ranked search.
//
// A fake server stands in for Immich v4's smart search (fake_ranking.dart): what the app can
// and cannot learn from it is the same. The numbers the presets use are measured against a real
// server and labelled photographs in test/skylab/e2e/relevance_server_test.dart.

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

void main() {
  RankedSearchService serviceFor(FakeRankingServer server, {RelevanceRules rules = const RelevanceRules()}) =>
      RankedSearchService(server.fetch, rules: rules);

  Future<RankedResult> search(
    RankedSearchService service, {
    RelevancePreset preset = RelevancePreset.strict,
    int? limit,
    OwnerFilter owners = _everybody,
    Future<Set<String>> Function(List<String>)? check,
    Set<String> excluded = const {},
    int? take,
    bool fresh = false,
    bool Function()? isCancelled,
    String account = 'server|me',
    RankedRequest request = _request,
  }) => service.run(
    account: account,
    request: request,
    settings: RelevanceSettings(preset: preset, candidateLimit: limit),
    owners: owners,
    check: check,
    excluded: excluded,
    take: take,
    fresh: fresh,
    isCancelled: isCancelled,
  );

  Set<String> ids(RankedResult result) => result.assets.map((asset) => asset.id).toSet();

  group('with distances (Immich v4)', () {
    test('a strict search returns what is relevant and nothing of the bulk', () async {
      final server = FakeRankingServer.typical();
      final result = await search(serviceFor(server));

      expect(result.evidence, RelevanceEvidence.distance);
      expect(result.stop, RankedStop.boundary);
      expect(ids(result), server.idsLabelled('relevant').toSet());
      expect(result.assets.map((asset) => asset.id).toList(), server.idsLabelled('relevant'), reason: 'best first');
      expect(result.ranks['relevant-0'], 1);
      expect(result.ranks['relevant-29'], 30);
      expect(result.approximateBoundary, isFalse);
      expect(result.canContinue, isFalse, reason: 'what follows is not relevant: there is nothing to continue with');
    });

    test('every preset keeps the relevant; only the loosest ones reach into the bulk', () async {
      final server = FakeRankingServer.typical();
      final service = serviceFor(server);
      final counts = <RelevancePreset, int>{};
      for (final preset in RelevancePreset.values) {
        final result = await search(service, preset: preset);
        counts[preset] = result.assets.length;
        if (preset != RelevancePreset.unrestricted) {
          expect(ids(result), containsAll(server.idsLabelled('relevant')), reason: preset.name);
        }
      }
      expect(counts[RelevancePreset.veryStrict], 30);
      expect(counts[RelevancePreset.strict], 30);
      expect(counts[RelevancePreset.balanced], 30);
      expect(counts[RelevancePreset.broad], greaterThanOrEqualTo(30));
      expect(counts[RelevancePreset.unrestricted], 500, reason: 'the ranking as it is, as far as the limit goes');
      for (final pair in [
        (RelevancePreset.veryStrict, RelevancePreset.strict),
        (RelevancePreset.strict, RelevancePreset.balanced),
        (RelevancePreset.balanced, RelevancePreset.broad),
        (RelevancePreset.broad, RelevancePreset.unrestricted),
      ]) {
        expect(counts[pair.$1], lessThanOrEqualTo(counts[pair.$2]!), reason: '${pair.$1.name} <= ${pair.$2.name}');
      }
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

      final strict = await search(serviceFor(server), request: videos);
      expect(strict.evidence, RelevanceEvidence.distance);
      expect(ids(strict), {'video-relevant-600', 'video-relevant-120', 'video-relevant-30'});

      final unrestricted = await search(serviceFor(server), request: videos, preset: RelevancePreset.unrestricted);
      expect(
        unrestricted.assets,
        hasLength(17),
        reason: 'every video there is: what an order then puts the longest of first',
      );
    });

    test('searches for the same text measure the library once, whatever else they ask for', () async {
      final server = FakeRankingServer.typical();
      final service = serviceFor(server);
      await search(service);
      final first = server.requests.length;
      await search(
        service,
        request: const RankedRequest(
          text: 'a motorbike',
          filter: {
            'isFavorite': {'eq': true},
          },
        ),
      );
      expect(server.requests.length - first, lessThan(first ~/ 2), reason: 'the bulk of the text is known already');
    });

    test('nothing in the library fits: no results, and it is said why', () async {
      // The best match is one of the bulk.
      final server = FakeRankingServer.typical(relevant: 0);
      final result = await search(serviceFor(server));

      expect(result.assets, isEmpty);
      expect(result.bestMatchTooWeak, isTrue);
      expect(result.stop, RankedStop.boundary);
    });

    test('an unrestricted search is not cut by relevance at all', () async {
      final server = FakeRankingServer.typical();
      final result = await search(serviceFor(server), preset: RelevancePreset.unrestricted, limit: 100);

      expect(result.assets, hasLength(100));
      expect(result.stop, RankedStop.limit);
      expect(result.canContinue, isTrue);
      expect(ids(result), containsAll(server.idsLabelled('relevant')));
    });

    test('the limit is on candidates, and does not add results to a strict search', () async {
      final server = FakeRankingServer.typical();
      final service = serviceFor(server);

      final wide = await search(service, limit: 2000);
      expect(wide.assets, hasLength(30), reason: 'up to 2,000 does not mean 2,000');
      expect(wide.limit, 2000);

      final narrow = await search(service, limit: 25);
      expect(narrow.assets, hasLength(25));
      expect(narrow.stop, RankedStop.limit, reason: 'the limit came before the end of what is relevant');
      expect(narrow.canContinue, isTrue);
    });

    test('"no limit of my own" still ends at the safety limit', () async {
      final server = FakeRankingServer.typical(unrelated: 400);
      final result = await search(
        serviceFor(server, rules: const RelevanceRules(safetyLimit: 120)),
        preset: RelevancePreset.unrestricted,
        limit: RelevanceSettings.unlimited,
      );
      expect(result.assets, hasLength(120));
      expect(result.stop, RankedStop.limit);
    });

    test('candidates are the results in the chosen libraries; ranks stay those of the server', () async {
      final server = FakeRankingServer.typical(
        ownerOfRelevant: (index) => index.isEven ? ownerId : alexId,
        ownerOfUnrelated: (index) => index % 3 == 0 ? alexId : ownerId,
      );
      final result = await search(serviceFor(server), owners: OnlyOwners(const {alexId}));

      expect(result.assets, hasLength(15));
      expect(result.assets.every((asset) => asset.ownerId == alexId), isTrue);
      expect(result.ranks['relevant-1'], 2, reason: 'the second best match of all, the first of this library');
      expect(result.candidates, 15);
      expect(result.scanned, greaterThanOrEqualTo(30));
    });

    test('conditions only the device can check are checked before a candidate counts', () async {
      final server = FakeRankingServer.typical();
      final asked = <List<String>>[];
      final result = await search(
        serviceFor(server),
        limit: 25,
        check: (candidates) async {
          asked.add(candidates);
          return {
            for (final id in candidates)
              if (id.endsWith('0') || id.endsWith('5')) id,
          };
        },
      );

      expect(ids(result), {'relevant-0', 'relevant-5', 'relevant-10', 'relevant-15', 'relevant-20', 'relevant-25'});
      expect(result.candidates, 6, reason: 'the limit of 25 is on what passed the check');
      expect(result.stop, RankedStop.boundary);
      expect(asked.expand((batch) => batch).toSet(), hasLength(asked.expand((batch) => batch).length));
    });

    test('assets taken out by hand are no candidates', () async {
      final server = FakeRankingServer.typical();
      final result = await search(serviceFor(server), excluded: {'relevant-3', 'relevant-4'});

      expect(result.assets, hasLength(28));
      expect(ids(result), isNot(contains('relevant-3')));
      expect(result.ranks['relevant-5'], 6, reason: 'the rank is the server\'s, whatever was taken out');
    });

    test('another preset, limit or person asking again starts from what was read', () async {
      final server = FakeRankingServer.typical();
      final service = serviceFor(server);

      await search(service, preset: RelevancePreset.strict);
      final afterFirst = server.requests.length;
      await search(service, preset: RelevancePreset.strict);
      expect(server.requests.length, afterFirst, reason: 'the same search again asks the server nothing');

      await search(service, preset: RelevancePreset.veryStrict);
      // A stricter cut lies within what was read: only "what is the first result beyond it?" is asked.
      expect(server.requests.length, afterFirst + 1);

      await search(service, preset: RelevancePreset.strict, fresh: true);
      expect(server.requests.length, greaterThan(afterFirst + 5), reason: 'a refresh starts from the server');
    });

    test('what was read for one account never answers another', () async {
      final server = FakeRankingServer.typical();
      final service = serviceFor(server);
      await search(service, account: 'server|me');
      final afterFirst = server.requests.length;
      await search(service, account: 'server|somebody-else');
      expect(server.requests.length, afterFirst * 2);

      service.forget('server|me');
      await search(service, account: 'server|somebody-else');
      expect(server.requests.length, afterFirst * 2, reason: 'forgetting one account leaves the other');
      await search(service, account: 'server|me');
      expect(server.requests.length, afterFirst * 3);
    });

    test('a ranking read a screenful at a time continues where it stopped', () async {
      final server = FakeRankingServer.typical();
      final service = serviceFor(server);

      final first = await search(service, preset: RelevancePreset.unrestricted, take: 40);
      expect(first.assets, hasLength(40));
      expect(first.stop, RankedStop.enough);

      final more = await search(service, preset: RelevancePreset.unrestricted, take: 80);
      expect(more.assets, hasLength(80));
      expect(more.assets.take(40).map((asset) => asset.id), first.assets.map((asset) => asset.id));
    });

    test('a search with a single match, or none, needs no distances', () async {
      final one = FakeRankingServer([Ranked(assetDto(ownerId, id: 'only'), 0.7, 'relevant')]);
      final single = await search(serviceFor(one));
      expect(ids(single), {'only'});
      expect(single.stop, RankedStop.exhausted);

      final none = await search(serviceFor(FakeRankingServer([])));
      expect(none.assets, isEmpty);
      expect(none.stop, RankedStop.exhausted);
      expect(none.bestMatchTooWeak, isFalse);
    });

    test('a library too small to have a bulk is ranked, not judged', () async {
      // Twelve assets: no density to speak of.
      final server = FakeRankingServer([
        for (var i = 0; i < 12; i++) Ranked(assetDto(ownerId, id: 'a$i'), 0.70 + i * 0.01, 'any'),
      ]);
      final result = await search(serviceFor(server), preset: RelevancePreset.veryStrict);

      expect(result.evidence, RelevanceEvidence.rank);
      expect(result.assets, hasLength(10), reason: 'the ten best matches stand in for "very strict"');
    });
  });

  group('without distances', () {
    test('a server whose cursors say nothing: a preset is a number of best matches, and says so', () async {
      final server = FakeRankingServer.typical()..opaqueCursors = true;
      final service = serviceFor(server);

      final strict = await search(service, preset: RelevancePreset.strict);
      expect(strict.evidence, RelevanceEvidence.rank);
      expect(strict.assets, hasLength(25));
      expect(strict.stop, RankedStop.boundary);
      expect(strict.assets.first.id, 'relevant-0');

      final broad = await search(service, preset: RelevancePreset.broad);
      expect(broad.assets, hasLength(150));
      expect(
        server.requests.where((request) => request.cursor != null && !request.cursor!.startsWith('page-after-')),
        isEmpty,
        reason: 'no cursor of the app\'s own making is sent to a server whose cursors it cannot read',
      );
    });

    test('a server that takes only its own cursors: the same, after one refusal', () async {
      final server = FakeRankingServer.typical()..refuseForeignCursors = true;
      final service = serviceFor(server);

      final result = await search(service, preset: RelevancePreset.balanced);
      expect(result.evidence, RelevanceEvidence.rank);
      expect(result.assets, hasLength(50));
      expect(result.stop, RankedStop.boundary);

      final before = server.requests.length;
      await search(service, preset: RelevancePreset.strict);
      expect(server.requests.length, before, reason: 'it is not tried again for the same search');
    });

    test('the rank stand-ins are candidates of the chosen libraries too', () async {
      final server = FakeRankingServer.typical(ownerOfRelevant: (index) => index.isEven ? ownerId : alexId)
        ..opaqueCursors = true;
      final result = await search(
        serviceFor(server),
        preset: RelevancePreset.veryStrict,
        owners: OnlyOwners(const {alexId}),
      );
      expect(result.assets, hasLength(10));
      expect(result.assets.every((asset) => asset.ownerId == alexId), isTrue);
    });
  });

  group('when something goes wrong', () {
    test('a failed request ends the search as failed, with what was found', () async {
      final server = FakeRankingServer.typical();
      final service = serviceFor(server);
      server.failNext = api.ApiException(503, 'down');
      final failed = await search(service);
      expect(failed.stop, RankedStop.error);
      expect(failed.error, isA<api.ApiException>());

      final retried = await search(service);
      expect(retried.stop, RankedStop.boundary);
      expect(retried.assets, hasLength(30));
    });

    test('a superseded search stops and returns nothing to show', () async {
      final server = FakeRankingServer.typical();
      var calls = 0;
      final result = await search(serviceFor(server), isCancelled: () => ++calls > 1);
      expect(result.stop, RankedStop.cancelled);
    });

    test('a search that fills its limit from sparse candidates gives up at the scan budget', () async {
      final server = FakeRankingServer.typical(unrelated: 3000);
      final result = await search(
        serviceFor(server, rules: const RelevanceRules(scanBudget: 600)),
        preset: RelevancePreset.unrestricted,
        check: (candidates) async => {},
      );
      expect(result.assets, isEmpty);
      expect(result.stop, RankedStop.budget);
      expect(result.scanned, lessThanOrEqualTo(1000));
    });

    test('two searches for the same thing at once do not read the ranking twice', () async {
      final server = FakeRankingServer.typical();
      final service = serviceFor(server);
      final both = await Future.wait([search(service), search(service)]);
      expect(ids(both[0]), ids(both[1]));
      final pages = server.requests.where((request) => request.size >= 49).length;
      expect(pages, lessThanOrEqualTo(2), reason: 'the second waits for the first and uses what it read');
    });
  });
}
