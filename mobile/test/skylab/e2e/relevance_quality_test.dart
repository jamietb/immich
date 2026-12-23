// SL-005 – how well the relevance engine does on libraries that look like real ones, and how
// the engine of release 4.0.1-002 did on the same searches.
//
//   python3 -I skylab/test-env/judge_realworld.py
//   SKYLAB_E2E_REALWORLD=<skylab/test-env/.state/realworld-judged.json> \
//     flutter test test/skylab/e2e/relevance_quality_test.dart
//
// Every test search of skylab/test-env/realworld_queries.py is run through the app's own
// engine against the test server, at every named strictness, and judged against what the
// pictures are known to show. The numbers this prints are the ones in
// docs/skylab/search-relevance.md; run it with each model (clip-model.py), and with the
// server's index built as for a large library (big-index.py), before changing a rule.
//
// SKYLAB_E2E_ACCOUNTS=morgan,val limits it to some accounts. SKYLAB_E2E_VIA=http://127.0.0.1:2290
// sends the requests through another address of the same server (delay-proxy.py: a slow
// network).
//
// What must hold whatever the numbers are, and fails the test otherwise:
//   * a looser setting never returns fewer of the results of a stricter one;
//   * no result comes twice;
//   * Balanced and Broad are not empty for more than a few searches that have answers.

import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/relevance/ranked_request.dart';
import 'package:immich_mobile/skylab/relevance/ranked_search.service.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:openapi/api.dart' as api;

import 'release_002/ranked_search_002.dart' as release002;

final _path = Platform.environment['SKYLAB_E2E_REALWORLD'];

/// Only the accounts named here, separated by commas (all without it).
final _only = Platform.environment['SKYLAB_E2E_ACCOUNTS']?.split(',').toSet();

/// Another address of the test server to send the requests to.
final _via = Platform.environment['SKYLAB_E2E_VIA'];

/// What the app's database does for the engine: every k-th asset in the order of the IDs.
List<String> evenSample(List<String> sortedIds, int count) {
  final total = sortedIds.length;
  if (total <= count) {
    return sortedIds;
  }
  return [
    for (var n = 1; n <= total; n++)
      if ((n * count) ~/ total > ((n - 1) * count) ~/ total) sortedIds[n - 1],
  ];
}

class _Tally {
  final precision = <double>[];
  final recall = <double>[];
  var withAnswers = 0;
  var empty = 0;
  final results = <int>[];
  final unrelated = <int>[];

  static double mean(List<num> values) =>
      values.isEmpty ? double.nan : values.fold<double>(0, (sum, value) => sum + value) / values.length;

  String get line =>
      'precision ${mean(precision).toStringAsFixed(2)}  recall ${mean(recall).toStringAsFixed(2)}  '
      'empty $empty of $withAnswers  results/search ${mean(results).toStringAsFixed(0)}  '
      'nothing-to-find returns ${unrelated.isEmpty ? '-' : mean(unrelated).toStringAsFixed(1)}';

  void add(Set<String> found, Set<String> yes, Set<String> maybe, {required int limit, required bool nothingToFind}) {
    final right = found.where(yes.contains).length;
    final wrong = found.where((id) => !yes.contains(id) && !maybe.contains(id)).length;
    if (yes.length >= 3) {
      withAnswers++;
      results.add(found.length);
      if (found.isEmpty) {
        empty++;
      }
      if (right + wrong > 0) {
        precision.add(right / (right + wrong));
      }
      recall.add(right / (yes.length < limit ? yes.length : limit));
    } else if (nothingToFind) {
      unrelated.add(found.length);
    }
  }
}

void main() {
  final path = _path;
  if (path == null) {
    test('relevance on real-world libraries', () {}, skip: 'set SKYLAB_E2E_REALWORLD to run against the test server');
    return;
  }
  final judged = jsonDecode(File(path).readAsStringSync()) as Map<String, dynamic>;
  final serverUrl = judged['server'] as String;
  final sendTo = _via ?? serverUrl;
  for (final address in [serverUrl, sendTo]) {
    if (!{'127.0.0.1', 'localhost', '::1'}.contains(Uri.parse(address).host)) {
      throw StateError('Refusing to run against $address: these tests are for the local test server only');
    }
  }
  final accounts = (judged['accounts'] as Map<String, dynamic>).cast<String, Map<String, dynamic>>();
  final partners = (judged['partners'] as Map<String, dynamic>).map(
    (key, value) => MapEntry(key, (value as List).cast<String>()),
  );
  final searches = (judged['searches'] as List).cast<Map<String, dynamic>>();

  const settings = [
    RelevanceSettings(preset: RelevancePreset.veryStrict),
    RelevanceSettings(preset: RelevancePreset.strict),
    RelevanceSettings.standard,
    RelevanceSettings(preset: RelevancePreset.broad),
  ];

  final only = _only;
  for (final key in accounts.keys) {
    if (only != null && !only.contains(key)) {
      continue;
    }
    test('$key: precision, recall and empty results at every strictness (${judged['clipModel']})', () async {
      final account = accounts[key]!;
      final client = api.ApiClient(basePath: '$sendTo/api')..addDefaultHeader('x-api-key', account['apiKey'] as String);
      final server = SmartSearchV4Api(client);
      final ranked = RankedSearchService(server.fetch, count: server.count);
      // The engine of the release before, on the same server, counted the same way.
      var requestsBefore = 0;
      final before = release002.RankedSearchService((request, {required size, cursor, abort}) {
        requestsBefore++;
        return server.fetch(request, size: size, cursor: cursor, abort: abort);
      });
      // The server searches the account's library and its partners'; the bulk is measured on both.
      final universe = [
        ...(account['assetIds'] as List).cast<String>(),
        for (final partner in partners[key] ?? const <String>[])
          ...(accounts[partner]!['assetIds'] as List).cast<String>(),
      ]..sort();
      Future<List<String>> sample(int count, {required bool archive}) async => evenSample(universe, count);

      final now = <String, Map<RelevancePreset, _Tally>>{};
      final then = <String, Map<RelevancePreset, _Tally>>{};
      final notes = <String>[];
      final requests = <int>[];
      final time = <int>[];
      final requestsThen = <int>[];
      final timeThen = <int>[];
      bool? reaches;
      double? reachShare;
      var lostAtBorder = 0;

      for (final search in searches.where((s) => s['account'] == key)) {
        final of = search['of'] as String? ?? key;
        final ids = (accounts[of]!['assetIds'] as List).cast<String>();
        final yes = {for (final n in (search['yes'] as List).cast<int>()) ids[n]};
        final maybe = {for (final n in (search['maybe'] as List).cast<int>()) ids[n]};
        final owners = OnlyOwners([accounts[of]!['id'] as String]);
        final group = '${search['half']}${of == key ? '' : ' (partner library)'}';
        final nothingToFind = search['kind'] == 'nothing';
        final request = rankedRequestFor(
          SkylabQuery(base: emptySearchFilter().copyWith(context: search['text'] as String)),
        );

        Set<String>? stricter;
        for (final setting in settings) {
          final result = await ranked.run(
            account: '$serverUrl|$key',
            request: request,
            settings: setting,
            owners: owners,
            sample: sample,
          );
          expect(result.stop, isNot(RankedStop.error), reason: '"${search['text']}": ${result.error}');
          expect(
            result.evidence,
            RelevanceEvidence.distance,
            reason: '"${search['text']}" was cut at a number of matches: ${result.report.rankReason}',
          );
          if (setting == settings.first) {
            requests.add(result.report.requests);
            time.add(result.report.elapsed.inMilliseconds);
            reaches ??= result.report.reachesFarSide;
            reachShare ??= result.report.reachShare;
          }
          final found = result.assets.map((asset) => asset.id).toSet();
          expect(found.length, result.assets.length, reason: 'no result twice');
          if (stricter != null && !result.report.stoppedAtLimit) {
            // A server that shows each request a part of a large library does not show two
            // requests quite the same part: a result or two at the border can differ.
            final lost = stricter.difference(found).length;
            expect(
              lost,
              lessThanOrEqualTo(result.report.reachesFarSide == false ? 2 : 0),
              reason: '"${search['text']}": ${setting.preset.name} lost $lost results that a stricter setting has',
            );
            lostAtBorder += lost;
          }
          stricter = found;
          now
              .putIfAbsent(group, () => {})
              .putIfAbsent(setting.preset, _Tally.new)
              .add(found, yes, maybe, limit: result.limit, nothingToFind: nothingToFind);
          if (found.isEmpty &&
              yes.length >= 3 &&
              (setting.preset == RelevancePreset.balanced || setting.preset == RelevancePreset.broad)) {
            notes.add(
              '  empty at ${setting.preset.name}: "${search['text']}" (${yes.length} to find, best score '
              '${result.report.bestScore?.toStringAsFixed(2)})',
            );
          }
        }

        for (final setting in settings) {
          requestsBefore = 0;
          final clock = Stopwatch()..start();
          final result = await before.run(
            account: '$serverUrl|$key',
            request: request,
            settings: setting,
            owners: owners,
          );
          expect(result.stop, isNot(release002.RankedStop.error));
          if (setting == settings.first) {
            requestsThen.add(requestsBefore);
            timeThen.add(clock.elapsedMilliseconds);
          }
          then
              .putIfAbsent(group, () => {})
              .putIfAbsent(setting.preset, _Tally.new)
              .add(
                result.assets.map((asset) => asset.id).toSet(),
                yes,
                maybe,
                limit: result.limit,
                nothingToFind: nothingToFind,
              );
        }
      }

      int median(List<int> values) => (values.toList()..sort())[values.length ~/ 2];
      int most(List<int> values) => values.reduce((a, b) => a > b ? a : b);
      final report = StringBuffer()
        ..writeln(
          '== $key, ${universe.length} assets searched, ${judged['clipModel']}${_via == null ? '' : ', via $_via'}',
        )
        ..writeln(
          '   the server\'s ranking covers the whole library: ${reaches ?? 'not found out'} '
          '(filled to ${reachShare?.toStringAsFixed(2) ?? '?'} of what its size implies); '
          'results a looser setting lost: $lostAtBorder',
        )
        ..writeln(
          '   a new text: now ${_Tally.mean(requests).toStringAsFixed(1)} requests, ${median(time)} ms (median), '
          '${most(time)} ms (slowest); release 4.0.1-002 ${_Tally.mean(requestsThen).toStringAsFixed(1)} requests, '
          '${median(timeThen)} ms, ${most(timeThen)} ms',
        );
      for (final group in now.keys) {
        report.writeln('   $group');
        for (final preset in now[group]!.keys) {
          report
            ..writeln('     ${preset.name.padRight(11)} ${now[group]![preset]!.line}')
            ..writeln('       release 002 ${then[group]![preset]!.line}');
        }
      }
      notes.forEach(report.writeln);
      // ignore: avoid_print
      print(report);

      // A library of a few hundred assets has too few of anything for these bounds.
      if (universe.length >= 2000) {
        for (final byPreset in now.values) {
          for (final preset in const [RelevancePreset.balanced, RelevancePreset.broad]) {
            final tally = byPreset[preset]!;
            expect(
              tally.empty,
              lessThanOrEqualTo((tally.withAnswers * (preset == RelevancePreset.broad ? 0.03 : 0.06)).ceil()),
              reason:
                  '${preset.name} returned nothing for ${tally.empty} of ${tally.withAnswers} searches that have answers',
            );
          }
        }
      }
    }, timeout: const Timeout(Duration(minutes: 30)));
  }

  // Albums: a search limited to an album is the same search, of fewer assets. How well a
  // picture fits a text does not depend on what else the search asks for, so what an album
  // search returns is what the search of the whole library returns, as far as it is in the album.
  final morgan = accounts['morgan'];
  final albums = (judged['albums'] as List? ?? const []).cast<Map<String, dynamic>>();
  if (morgan != null && albums.isNotEmpty && (only == null || only.contains('morgan'))) {
    test('albums: small, large and mostly one thing (${judged['clipModel']})', () async {
      final ids = (morgan['assetIds'] as List).cast<String>();
      final client = api.ApiClient(basePath: '$sendTo/api')..addDefaultHeader('x-api-key', morgan['apiKey'] as String);
      final server = SmartSearchV4Api(client);
      final ranked = RankedSearchService(server.fetch, count: server.count);
      final universe = [
        ...ids,
        for (final partner in partners['morgan'] ?? const <String>[])
          ...(accounts[partner]!['assetIds'] as List).cast<String>(),
      ]..sort();
      Future<List<String>> sample(int count, {required bool archive}) async => evenSample(universe, count);
      final owners = OnlyOwners([morgan['id'] as String]);
      Future<RankedResult> run(String text, RelevanceSettings setting, {String? albumId}) => ranked.run(
        account: '$serverUrl|morgan',
        request: rankedRequestFor(
          SkylabQuery(base: emptySearchFilter().copyWith(context: text)),
          albums: (included: {?albumId}, excluded: const {}),
        ),
        settings: setting,
        owners: owners,
        sample: sample,
      );

      const wide = RelevanceSettings(preset: RelevancePreset.balanced, candidateLimit: RelevanceSettings.unlimited);
      final report = StringBuffer()..writeln('== morgan: searches limited to an album, at Balanced');
      for (final album in albums) {
        final members = (album['assetIds'] as List).cast<String>().toSet();
        for (final text in const ['a dog', 'cat', 'a train', 'people', 'food']) {
          final search = searches.firstWhere((s) => s['account'] == 'morgan' && s['of'] == null && s['text'] == text);
          final yes = {for (final n in (search['yes'] as List).cast<int>()) ids[n]}.intersection(members);
          final maybe = {for (final n in (search['maybe'] as List).cast<int>()) ids[n]};
          final everywhere = await run(text, wide);
          final inAlbum = await run(text, wide, albumId: album['id'] as String);
          expect(inAlbum.stop, isNot(RankedStop.error), reason: '${inAlbum.error}');
          expect(inAlbum.evidence, RelevanceEvidence.distance);
          final found = inAlbum.assets.map((asset) => asset.id).toSet();
          expect(members.containsAll(found), isTrue, reason: 'only what is in the album');
          final expected = everywhere.assets.map((asset) => asset.id).toSet().intersection(members);
          // The same threshold, so the same assets. (A server that shows a search of the whole
          // library only a part of it shows the album all of it: more can be found there.)
          final partial = everywhere.report.reachesFarSide == false;
          expect(found.containsAll(expected), isTrue, reason: '"$text" in ${album['name']}');
          if (!partial) {
            // The same assets, but for the few a long ranking loses on the way: read page by
            // page, a smart search of thousands comes back a percent or two short (Immich v4:
            // an asset its index returns out of order, after the page it belongs before, is
            // never returned), and an album of a few hundred does not. "cat" is the worst of
            // the test searches: one qualifying cat in twelve never comes.
            expect(
              found.difference(expected),
              hasLength(lessThanOrEqualTo((found.length * 0.2).ceil() + 2)),
              reason: '"$text" in ${album['name']}',
            );
          }
          final right = found.where(yes.contains).length;
          final wrong = found.where((id) => !yes.contains(id) && !maybe.contains(id)).length;
          report.writeln(
            '     ${(album['name'] as String).padRight(15)} ${text.padRight(8)} ${found.length} results, '
            '$right right, $wrong wrong, of ${yes.length} to find among ${members.length}',
          );
        }
      }
      // ignore: avoid_print
      print(report);
    }, timeout: const Timeout(Duration(minutes: 10)));
  }

  // Bursts: the same scene nine times over, each picture a little different. A search by one
  // of them ("View similar photos") has eight certain answers.
  final nico = accounts['nico'];
  if (nico != null && (only == null || only.contains('nico'))) {
    test('near-duplicates: a picture of a burst finds the rest of it (${judged['clipModel']})', () async {
      final ids = (nico['assetIds'] as List).cast<String>();
      final bursts = [for (final burst in nico['bursts'] as List) (burst as List).cast<int>()];
      expect(bursts, isNotEmpty);
      final client = api.ApiClient(basePath: '$sendTo/api')..addDefaultHeader('x-api-key', nico['apiKey'] as String);
      final server = SmartSearchV4Api(client);
      final ranked = RankedSearchService(server.fetch, count: server.count);
      final universe = [...ids]..sort();
      Future<List<String>> sample(int count, {required bool archive}) async => evenSample(universe, count);

      final found = {for (final setting in settings) setting.preset: <double>[]};
      final sizes = {for (final setting in settings) setting.preset: <int>[]};
      for (final burst in bursts) {
        final reference = ids[burst.first];
        final siblings = {for (final n in burst.skip(1)) ids[n]};
        for (final setting in settings) {
          final result = await ranked.run(
            account: '$serverUrl|nico',
            request: rankedRequestFor(SkylabQuery(base: emptySearchFilter().copyWith(assetId: reference))),
            settings: setting,
            owners: const UnrestrictedOwners(),
            sample: sample,
            excluded: {reference},
          );
          expect(result.stop, isNot(RankedStop.error), reason: '${result.error}');
          final results = result.assets.map((asset) => asset.id).toSet();
          expect(results, isNot(contains(reference)), reason: 'the picture itself is the question');
          found[setting.preset]!.add(results.intersection(siblings).length / siblings.length);
          sizes[setting.preset]!.add(results.length);
        }
      }
      final report = StringBuffer()..writeln('== nico: ${bursts.length} bursts of nine, searched by one of the nine');
      for (final setting in settings) {
        final preset = setting.preset;
        report.writeln(
          '     ${preset.name.padRight(11)} of the other eight found: ${_Tally.mean(found[preset]!).toStringAsFixed(2)}  '
          'bursts with none found: ${found[preset]!.where((share) => share == 0).length}  '
          'results/search ${_Tally.mean(sizes[preset]!).toStringAsFixed(0)}',
        );
      }
      // ignore: avoid_print
      print(report);
      expect(_Tally.mean(found[RelevancePreset.balanced]!), greaterThan(0.9));
      expect(_Tally.mean(found[RelevancePreset.veryStrict]!), greaterThan(0.7));
    }, timeout: const Timeout(Duration(minutes: 10)));
  }
}
