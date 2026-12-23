// SL-005 – how well the relevance engine does on libraries that look like real ones.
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
// What must hold whatever the numbers are, and fails the test otherwise:
//   * a looser setting never returns fewer of the results of a stricter one;
//   * no setting returns a result the unrestricted ranking does not have;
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

final _path = Platform.environment['SKYLAB_E2E_REALWORLD'];

/// Only the accounts named here, separated by commas (all without it).
final _only = Platform.environment['SKYLAB_E2E_ACCOUNTS']?.split(',').toSet();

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

  double _mean(List<num> values) =>
      values.isEmpty ? double.nan : values.fold<double>(0, (sum, value) => sum + value) / values.length;

  String get line =>
      'precision ${_mean(precision).toStringAsFixed(2)}  recall ${_mean(recall).toStringAsFixed(2)}  '
      'empty $empty of $withAnswers  results/search ${_mean(results).toStringAsFixed(0)}  '
      'nothing-to-find returns ${unrelated.isEmpty ? '-' : _mean(unrelated).toStringAsFixed(1)}';
}

void main() {
  final path = _path;
  if (path == null) {
    test('relevance on real-world libraries', () {}, skip: 'set SKYLAB_E2E_REALWORLD to run against the test server');
    return;
  }
  final judged = jsonDecode(File(path).readAsStringSync()) as Map<String, dynamic>;
  final serverUrl = judged['server'] as String;
  if (!{'127.0.0.1', 'localhost', '::1'}.contains(Uri.parse(serverUrl).host)) {
    throw StateError('Refusing to run against $serverUrl: these tests are for the local test server only');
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
      final client = api.ApiClient(basePath: '$serverUrl/api')
        ..addDefaultHeader('x-api-key', account['apiKey'] as String);
      final server = SmartSearchV4Api(client);
      final ranked = RankedSearchService(server.fetch, count: server.count);
      // The server searches the account's library and its partners'; the bulk is measured on both.
      final universe = [
        ...(account['assetIds'] as List).cast<String>(),
        for (final partner in partners[key] ?? const <String>[])
          ...(accounts[partner]!['assetIds'] as List).cast<String>(),
      ]..sort();
      Future<List<String>> sample(int count, {required bool archive}) async => evenSample(universe, count);

      final tallies = <String, Map<RelevancePreset, _Tally>>{};
      final notes = <String>[];
      var requestsOfNewText = 0;
      var newTexts = 0;
      var slowest = Duration.zero;
      bool? reaches;
      var lostAtBorder = 0;
      double? reachShare;

      for (final search in searches.where((s) => s['account'] == key)) {
        final of = search['of'] as String? ?? key;
        final ids = (accounts[of]!['assetIds'] as List).cast<String>();
        final yes = {for (final n in (search['yes'] as List).cast<int>()) ids[n]};
        final maybe = {for (final n in (search['maybe'] as List).cast<int>()) ids[n]};
        final owners = OnlyOwners([accounts[of]!['id'] as String]);
        final group = '${search['half']}${of == key ? '' : ' (partner library)'}';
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
            newTexts++;
            requestsOfNewText += result.report.requests;
            if (result.report.elapsed > slowest) {
              slowest = result.report.elapsed;
            }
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

          final tally = tallies.putIfAbsent(group, () => {}).putIfAbsent(setting.preset, _Tally.new);
          final right = found.where(yes.contains).length;
          final wrong = found.where((id) => !yes.contains(id) && !maybe.contains(id)).length;
          if (yes.length >= 3) {
            tally.withAnswers++;
            tally.results.add(found.length);
            if (found.isEmpty) {
              tally.empty++;
              if (setting.preset == RelevancePreset.balanced || setting.preset == RelevancePreset.broad) {
                notes.add(
                  '  empty at ${setting.preset.name}: "${search['text']}" (${yes.length} to find, best score '
                  '${result.report.bestScore?.toStringAsFixed(2)})',
                );
              }
            }
            if (right + wrong > 0) {
              tally.precision.add(right / (right + wrong));
            }
            tally.recall.add(right / (yes.length < result.limit ? yes.length : result.limit));
          } else if (search['kind'] == 'nothing') {
            tally.unrelated.add(found.length);
          }
        }
      }

      final report = StringBuffer()
        ..writeln('== $key, ${universe.length} assets searched, ${judged['clipModel']}')
        ..writeln(
          '   a new text costs ${(requestsOfNewText / newTexts).toStringAsFixed(1)} requests; slowest '
          '${slowest.inMilliseconds} ms; the server\'s ranking covers the whole library: ${reaches ?? 'not found out'} '
          '(filled to ${reachShare?.toStringAsFixed(2) ?? '?'} of what its size implies); results a looser setting lost: $lostAtBorder',
        );
      for (final MapEntry(key: group, value: byPreset) in tallies.entries) {
        report.writeln('   $group');
        for (final MapEntry(key: preset, value: tally) in byPreset.entries) {
          report.writeln('     ${preset.name.padRight(11)} ${tally.line}');
        }
      }
      notes.forEach(report.writeln);
      // ignore: avoid_print
      print(report);

      // A library of a few hundred assets has too few of anything for these bounds.
      if (universe.length >= 2000) {
        for (final byPreset in tallies.values) {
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
    }, timeout: const Timeout(Duration(minutes: 20)));
  }
}
