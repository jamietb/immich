// SL-005 – what happened in a search, written down so that it can be handed to someone else.
//
// A relevance rule that works on a test library can fail on a real one, and the person who
// can see the real one is its owner, not whoever maintains the rule. This turns what the
// engine knows about one search into a text that says enough to find the cause and nothing
// about the library itself: numbers, distances and reasons. Never the search text (unless
// asked for), a server address, an account, an album or an asset ID.
//
// The keys of the text are fixed English names, whatever language the app is shown in: it is
// written to be read by a program, or pasted into a conversation, as well as by a person.

import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/providers/api.provider.dart';
import 'package:immich_mobile/providers/server_info.provider.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/relevance/ranked_search.service.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:package_info_plus/package_info_plus.dart';

/// What the app and the server are, as far as this account may know.
@immutable
class DiagnosticsEnvironment {
  /// "4.0.1 (40001003)".
  final String? appVersion;

  /// "4.0.1".
  final String? serverVersion;
  final bool isAdmin;

  /// The model the server's smart search uses. Only an administrator's account can read it.
  final String? searchModel;

  /// Photographs and videos on the server, of every account. The server builds its search
  /// index by this number, and only an administrator's account can read it.
  final int? serverAssets;

  const DiagnosticsEnvironment({
    this.appVersion,
    this.serverVersion,
    this.isAdmin = false,
    this.searchModel,
    this.serverAssets,
  });
}

/// Reads what there is to know. Nothing here is needed for anything else, so nothing fails
/// when a part of it cannot be read.
final skylabDiagnosticsEnvironmentProvider = FutureProvider.autoDispose<DiagnosticsEnvironment>((ref) async {
  String? app;
  try {
    final info = await PackageInfo.fromPlatform();
    app = '${info.version} (${info.buildNumber})';
  } on Object {
    app = null;
  }
  final version = ref.read(serverInfoProvider).serverVersion;
  final server = version.major == 0 && version.minor == 0 && version.patch == 0
      ? null
      : '${version.major}.${version.minor}.${version.patch}';
  final isAdmin = ref.read(currentUserProvider)?.isAdmin ?? false;
  String? model;
  int? assets;
  if (isAdmin) {
    final api = ref.read(apiServiceProvider);
    try {
      model = (await api.systemConfigApi.getConfig())?.machineLearning.clip.modelName;
    } on Object {
      model = null;
    }
    try {
      final statistics = await api.serverInfoApi.getServerStatistics();
      assets = statistics == null ? null : statistics.photos + statistics.videos;
    } on Object {
      assets = null;
    }
  }
  return DiagnosticsEnvironment(
    appVersion: app,
    serverVersion: server,
    isAdmin: isAdmin,
    searchModel: model,
    serverAssets: assets,
  );
});

double? _rounded(double? value, [int digits = 5]) =>
    value == null || !value.isFinite ? null : double.parse(value.toStringAsFixed(digits));

/// [report] and [environment] as the text that is copied. [text] is the search text, and only
/// goes in when the person asked for it; [byPicture] says the search was by picture instead.
Map<String, Object?> diagnosticsOf(
  RelevanceReport report, {
  DiagnosticsEnvironment environment = const DiagnosticsEnvironment(),
  String? text,
  bool byPicture = false,
}) {
  final bulk = report.bulk;
  final settings = report.settings;
  return {
    'skylabDiagnostics': 1,
    'app': environment.appVersion,
    'server': environment.serverVersion,
    'relevanceAlgorithm': relevanceAlgorithmVersion,
    'searchModel': environment.searchModel,
    'serverAssets': environment.serverAssets,
    'search': {'by': byPicture ? 'picture' : 'text', 'text': ?text},
    'setting': settings.toJson(),
    'strictness': settings.strictness,
    'candidateLimit': report.limit,
    'judgedBy': report.evidence.name,
    'rankReason': report.rankReason?.name,
    'library': {
      'assets': report.libraryAssets,
      'serverReachesWholeLibrary': report.reachesFarSide,
      'rankingDensityAtMiddle': _rounded(report.reachShare, 3),
      'sample': bulk?.sampleSize,
      'readings': [
        for (final point in bulk?.points ?? const <({double share, double distance})>[])
          [_rounded(point.share, 4), _rounded(point.distance)],
      ],
      'nearOverFar': _rounded(bulk?.lopsidedness, 3),
      'setAside': _rounded(bulk?.setAside, 3),
      'nearSpreadUsed': bulk?.nearSpreadUsed,
    },
    'bulk': {'centre': _rounded(bulk?.centre), 'spread': _rounded(bulk?.spread)},
    'bestMatch': {'distance': _rounded(report.bestDistance), 'score': _rounded(report.bestScore, 3)},
    'requiredScore': _rounded(report.requiredScore, 3),
    'thresholdDistance': _rounded(report.threshold),
    'matchesKept': report.rankCap,
    'stoppedAtBestMatch': report.bestMatchTooWeak && report.scanned == 0,
    'looked': {
      'serverResults': report.scanned,
      'notInLibraries': report.outsideLibraries,
      'takenOut': report.takenOut,
      'failedConditions': report.failedConditions,
      'candidates': report.candidates,
      'results': report.qualified,
      'beyondResults': report.weaker,
    },
    'stop': report.stop.name,
    'requests': report.requests,
    'milliseconds': report.elapsed.inMilliseconds,
    'warnings': [for (final warning in report.warnings) warning.name],
  };
}

/// The diagnostics as the text that goes to the clipboard.
String diagnosticsText(
  RelevanceReport report, {
  DiagnosticsEnvironment environment = const DiagnosticsEnvironment(),
  String? text,
  bool byPicture = false,
}) => const JsonEncoder.withIndent(
  '  ',
).convert(diagnosticsOf(report, environment: environment, text: text, byPicture: byPicture));

/// Whether a relevance setting says how many candidates to look at.
bool settingHasLimit(RelevanceSettings settings) => settings.preset != RelevancePreset.bestMatches;
