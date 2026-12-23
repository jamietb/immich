// SL-005 – relevance before order, against the real test server and its labelled photographs
// (skylab/test-env/seed_relevance.py: 36 categories of Caltech-101, and videos that are each a
// still of one category shown for a known time).
//
//   SKYLAB_E2E_MANIFEST=<skylab/test-env/.state/manifest.json> flutter test test/skylab/e2e
//
// The first group is the fault as it was reported, kept as a test of the search that has no
// relevance setting (every search saved before SL-005): it must go on behaving as it did.

import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/infrastructure/repositories/search_api.repository.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/relevance/ranked_request.dart';
import 'package:immich_mobile/skylab/relevance/ranked_search.service.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/search/search_executor.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:openapi/api.dart' as api;

final _manifestPath = Platform.environment['SKYLAB_E2E_MANIFEST'];

void main() {
  final manifestPath = _manifestPath;
  if (manifestPath == null) {
    test('search relevance on the server', () {}, skip: 'set SKYLAB_E2E_MANIFEST to run against the test server');
    return;
  }
  final manifest = jsonDecode(File(manifestPath).readAsStringSync()) as Map<String, dynamic>;
  final serverUrl = manifest['server']['url'] as String;
  if (!{'127.0.0.1', 'localhost', '::1'}.contains(Uri.parse(serverUrl).host)) {
    throw StateError('Refusing to run against $serverUrl: these tests are for the local test server only');
  }
  final relevance = manifest['relevance'] as Map<String, dynamic>?;
  if (relevance == null) {
    test('search relevance on the server', () {}, skip: 'run skylab/test-env/seed_relevance.py first');
    return;
  }

  final labelled = {
    for (final asset in (relevance['assets'] as List).cast<Map<String, dynamic>>()) asset['id'] as String: asset,
  };
  String categoryOf(RemoteAsset asset) => labelled[asset.id]!['category'] as String;
  final client = api.ApiClient(basePath: '$serverUrl/api')
    ..addDefaultHeader('x-api-key', manifest['users'][relevance['user']]['apiKey'] as String);
  final legacy = ScopedSearchService(SearchApiRepository(api.SearchApi(client)).search);

  group('the fault as reported: a smart search in an order of its own, without a relevance setting', () {
    test('"a motorbike", videos only, longest first: the longest videos come first, whatever they show', () async {
      final query = SkylabQuery(
        base: emptySearchFilter().copyWith(context: 'a motorbike', mediaType: AssetType.video),
        sort: SearchSort.durationLongest,
      );
      // What the executor does for an ordered server search: the "whole" of a smart search is its
      // 1,500 best matches. The account has 17 videos, so that is every video there is.
      final result = await legacy.fetch(
        filter: query.base,
        owners: const UnrestrictedOwners(),
        startPage: 1,
        whole: true,
      );
      final ordered = [...result.assets]..sort(deviceComparator(query.sort));

      expect(result.stop, ScopedSearchStop.exhausted);
      expect(ordered, hasLength(17), reason: 'every video of the account, not only those of motorbikes');
      expect(ordered.take(3).map(categoryOf), ['grand_piano', 'stop_sign', 'ketch']);
      expect(ordered.first.durationMs, 3600 * 1000, reason: 'an hour of a piano');
      final firstMotorbike = ordered.indexWhere((asset) => categoryOf(asset) == 'Motorbikes');
      expect(
        firstMotorbike,
        7,
        reason: 'the 10-minute motorbike video comes after seven longer videos of other things',
      );
      // The text was not lost on the way: in the server's own order the motorbikes lead.
      expect(result.assets.take(3).map(categoryOf), everyElement('Motorbikes'));
    });
  });

  group('relevance before order, with the distances of an Immich v4 server', () {
    final queries = (relevance['queries'] as List).cast<Map<String, dynamic>>();
    final server = SmartSearchV4Api(client);
    final ranked = RankedSearchService(server.fetch, count: server.count);
    final account = '$serverUrl|${relevance['user']}';
    // What the app's database does for the engine: every k-th asset of the library.
    final library = labelled.keys.toList()..sort();
    Future<List<String>> sample(int count, {required bool archive}) async => [
      for (var n = 1; n <= library.length; n++)
        if (library.length <= count || (n * count) ~/ library.length > ((n - 1) * count) ~/ library.length)
          library[n - 1],
    ];
    // The named settings, strictest first, and the ranking as it is.
    const presets = [
      RelevancePreset.veryStrict,
      RelevancePreset.strict,
      RelevancePreset.balanced,
      RelevancePreset.broad,
      RelevancePreset.unrestricted,
    ];

    Future<RankedResult> search(SkylabQuery query, {RelevancePreset preset = RelevancePreset.strict, int? limit}) =>
        ranked.run(
          account: account,
          request: rankedRequestFor(query),
          settings: RelevanceSettings(preset: preset, candidateLimit: limit),
          owners: const UnrestrictedOwners(),
          sample: sample,
        );

    test('"a motorbike", videos only, strict, longest first: the motorbike videos, and only those', () async {
      final query = SkylabQuery(
        base: emptySearchFilter().copyWith(context: 'a motorbike', mediaType: AssetType.video),
        sort: SearchSort.durationLongest,
      );
      final result = await search(query);
      final ordered = [...result.assets]..sort(deviceComparator(query.sort));

      expect(result.evidence, RelevanceEvidence.distance);
      expect(ordered.map(categoryOf), everyElement('Motorbikes'), reason: 'no hour of a piano');
      expect(ordered.map((asset) => asset.durationMs! ~/ 1000), [600, 120, 30], reason: 'longest first');
      expect(result.stop, RankedStop.boundary);
    });

    test('changing the order alone never changes which assets are results', () async {
      final base = emptySearchFilter().copyWith(context: 'an airplane');
      final byRelevance = await search(SkylabQuery(base: base));
      final byDuration = await search(SkylabQuery(base: base, sort: SearchSort.durationLongest));
      final byName = await search(SkylabQuery(base: base, sort: SearchSort.fileName));
      final ids = byRelevance.assets.map((asset) => asset.id).toSet();

      expect(ids, isNotEmpty);
      expect(byDuration.assets.map((asset) => asset.id).toSet(), ids);
      expect(byName.assets.map((asset) => asset.id).toSet(), ids);
    });

    test('precision and recall of every preset on the labelled photographs', () async {
      final report = StringBuffer();
      final measured = <RelevancePreset, ({double precision, double recall, List<int> nothingToFind})>{};
      for (final preset in presets) {
        final precisions = <double>[];
        final recalls = <double>[];
        final nothingToFind = <int>[];
        for (final query in queries) {
          final wanted = (query['relevant'] as List).cast<String>().toSet();
          final relevantInLibrary = labelled.values.where((asset) => wanted.contains(asset['category'])).length;
          final result = await search(
            SkylabQuery(base: emptySearchFilter().copyWith(context: query['text'] as String)),
            preset: preset,
          );
          expect(result.stop, isNot(RankedStop.error), reason: '${query['text']}: ${result.error}');
          expect(result.evidence, RelevanceEvidence.distance, reason: query['text'] as String);
          final hits = result.assets.where((asset) => wanted.contains(categoryOf(asset))).length;
          if (relevantInLibrary == 0) {
            nothingToFind.add(result.assets.length);
          } else {
            precisions.add(result.assets.isEmpty ? 1 : hits / result.assets.length);
            recalls.add(hits / relevantInLibrary);
          }
        }
        double mean(List<double> values) => values.reduce((a, b) => a + b) / values.length;
        measured[preset] = (precision: mean(precisions), recall: mean(recalls), nothingToFind: nothingToFind);
        report.writeln(
          'SKYLAB_RELEVANCE model=${relevance['clipModel']} preset=${preset.name} '
          'precision=${mean(precisions).toStringAsFixed(3)} recall=${mean(recalls).toStringAsFixed(3)} '
          'worstPrecision=${precisions.reduce((a, b) => a < b ? a : b).toStringAsFixed(2)} '
          'worstRecall=${recalls.reduce((a, b) => a < b ? a : b).toStringAsFixed(2)} '
          'nothingToFind=$nothingToFind',
        );
      }
      // ignore: avoid_print
      print(report);

      // What the presets promise, with room for the model the server happens to use. The exact
      // figures of two models are in docs/skylab/search-relevance.md.
      final veryStrict = measured[RelevancePreset.veryStrict]!;
      final strict = measured[RelevancePreset.strict]!;
      final balanced = measured[RelevancePreset.balanced]!;
      final broad = measured[RelevancePreset.broad]!;
      // (Clean pictures of one thing each. On everyday photographs the same settings find less
      // and are right less often: relevance_quality_test.dart.)
      expect(veryStrict.precision, greaterThanOrEqualTo(0.95));
      expect(strict.precision, greaterThanOrEqualTo(0.9));
      expect(strict.recall, greaterThanOrEqualTo(0.7));
      expect(balanced.precision, greaterThanOrEqualTo(0.8));
      expect(balanced.recall, greaterThanOrEqualTo(0.85));
      expect(broad.recall, greaterThanOrEqualTo(0.9));
      expect(veryStrict.recall, lessThanOrEqualTo(strict.recall + 1e-9));
      expect(strict.recall, lessThanOrEqualTo(balanced.recall + 1e-9));
      expect(balanced.recall, lessThanOrEqualTo(broad.recall + 1e-9));
      // Asked for things the library does not hold, a strict search returns next to nothing.
      // (Not nothing at all: a model can see a snowy mountain behind a pagoda that the labels,
      // which name one thing per picture, do not.)
      expect(veryStrict.nothingToFind.every((count) => count <= 8), isTrue, reason: '${veryStrict.nothingToFind}');
      expect(strict.nothingToFind.every((count) => count <= 20), isTrue, reason: '${strict.nothingToFind}');
    }, timeout: const Timeout(Duration(minutes: 10)));

    test('search by picture ("find similar"): precision and recall of every preset', () async {
      // The first photograph of every third category is the picture to find the likes of; what is
      // of the same category counts as similar, which is stricter than the eye (two categories of
      // aircraft, two of pianos and keyboards ...).
      final photos = labelled.values.where((asset) => asset['kind'] == 'photo').toList()
        ..sort((a, b) => (a['name'] as String).compareTo(b['name'] as String));
      final categories = photos.map((asset) => asset['category'] as String).toSet().toList()..sort();
      final references = [
        for (final (index, category) in categories.indexed)
          if (index % 3 == 0) photos.firstWhere((asset) => asset['category'] == category),
      ];
      final report = StringBuffer();
      for (final preset in presets) {
        final precisions = <double>[];
        final recalls = <double>[];
        final sizes = <int>[];
        for (final reference in references) {
          final id = reference['id'] as String;
          final category = reference['category'] as String;
          final alike = labelled.values.where((asset) => asset['category'] == category && asset['id'] != id).length;
          final result = await ranked.run(
            account: account,
            request: rankedRequestFor(SkylabQuery(base: emptySearchFilter().copyWith(assetId: id))),
            settings: RelevanceSettings(preset: preset),
            owners: const UnrestrictedOwners(),
            sample: sample,
            excluded: {id},
          );
          expect(result.stop, isNot(RankedStop.error), reason: '$category: ${result.error}');
          expect(result.assets.map((asset) => asset.id), isNot(contains(id)), reason: 'the picture itself');
          final hits = result.assets.where((asset) => categoryOf(asset) == category).length;
          sizes.add(result.assets.length);
          if (result.assets.isNotEmpty) {
            precisions.add(hits / result.assets.length);
          }
          recalls.add(hits / alike);
          if (preset != RelevancePreset.unrestricted) {
            expect(result.evidence, RelevanceEvidence.distance, reason: category);
          }
        }
        double mean(List<double> values) => values.isEmpty ? 0 : values.reduce((a, b) => a + b) / values.length;
        report.writeln(
          'SKYLAB_SIMILAR model=${relevance['clipModel']} preset=${preset.name} '
          'precision=${mean(precisions).toStringAsFixed(3)} recall=${mean(recalls).toStringAsFixed(3)} '
          'results=$sizes',
        );
      }
      // ignore: avoid_print
      print(report);
    });

    test('what it costs: requests and time, against the search without a setting', () async {
      // Numbers for docs/skylab/performance.md. The server is on the same machine, so the times
      // say how the two ways compare, not what a phone on a network sees.
      final report = StringBuffer();
      for (final (name, base) in [
        ('all', emptySearchFilter().copyWith(context: 'a motorbike')),
        ('videos', emptySearchFilter().copyWith(context: 'a motorbike', mediaType: AssetType.video)),
      ]) {
        var requests = 0;
        final before = ScopedSearchService((filter, page, {size}) {
          requests++;
          return SearchApiRepository(api.SearchApi(client)).search(filter, page, size: size);
        });
        var watch = Stopwatch()..start();
        final old = await before.fetch(filter: base, owners: const UnrestrictedOwners(), startPage: 1, whole: true);
        report.writeln(
          'SKYLAB_RELEVANCE_PERF $name before: ${old.assets.length} results, $requests requests, '
          '${watch.elapsedMilliseconds} ms',
        );

        for (final preset in [RelevancePreset.strict, RelevancePreset.balanced, RelevancePreset.unrestricted]) {
          requests = 0;
          final fresh = RankedSearchService(
            (request, {required size, cursor, abort}) {
              requests++;
              return server.fetch(request, size: size, cursor: cursor, abort: abort);
            },
            count: (request, {abort}) {
              requests++;
              return server.count(request, abort: abort);
            },
          );
          Future<RankedResult> run() => fresh.run(
            account: account,
            request: rankedRequestFor(SkylabQuery(base: base)),
            settings: RelevanceSettings(preset: preset),
            owners: const UnrestrictedOwners(),
            sample: sample,
          );
          watch = Stopwatch()..start();
          final first = await run();
          final firstMs = watch.elapsedMilliseconds;
          final firstRequests = requests;
          watch = Stopwatch()..start();
          final again = await run();
          report.writeln(
            'SKYLAB_RELEVANCE_PERF $name ${preset.name}: ${first.assets.length} results of ${first.scanned} '
            'looked at, $firstRequests requests, $firstMs ms; in another order: ${requests - firstRequests} '
            'requests, ${watch.elapsedMilliseconds} ms',
          );
          expect(again.assets.map((asset) => asset.id), first.assets.map((asset) => asset.id));
          expect(requests, firstRequests, reason: 'another order of the same search asks the server nothing');
        }
      }
      // ignore: avoid_print
      print(report);
    });
  });
}
