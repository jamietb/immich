// SL-005 – Search relevance: what a person chooses.
//
// A smart search ranks every asset by how well it fits a text or a reference picture and has
// no cut-off of its own: the last result is as much "a result" as the first. These settings
// say where the results end, before any other order is applied to them:
//
//   * how strict the search is about what counts as a match: one of four named settings, or
//     a position of one's own on the same scale ([RelevancePreset.custom]);
//   * or, instead of a judgement of how well they fit, simply a number of best matches
//     ([RelevancePreset.bestMatches]);
//   * how far down the ranking it looks at most ([RelevanceSettings.candidateLimit]).
//
// The limit is independent of the strictness. "Up to 500" never means 500 results whatever
// their relevance.
//
// See docs/skylab/search-relevance.md.

import 'package:collection/collection.dart';
import 'package:flutter/foundation.dart';

/// How the results of a ranked search end.
///
/// The names are what a stored search holds: never rename or reuse one.
enum RelevancePreset {
  /// Only what clearly fits. Fewer results, next to nothing unrelated.
  veryStrict,

  /// Leaves out most of what fits weakly or not at all.
  strict,

  /// Between precision and the number of results.
  balanced,

  /// Also what fits loosely.
  broad,

  /// The ranking as the server gives it, as far as [RelevanceSettings.candidateLimit] goes.
  unrestricted,

  /// A strictness of one's own: [RelevanceSettings.level].
  custom,

  /// The best matches, a number of them ([RelevanceSettings.best]), without any judgement of
  /// how well they fit.
  bestMatches;

  /// The four named strictnesses, loosest first.
  static const named = [broad, balanced, strict, veryStrict];

  /// Whether the results end where they stop fitting the search (and not at a number, or
  /// nowhere).
  bool get judgesFit => this != unrestricted && this != bestMatches;
}

@immutable
class RelevanceSettings {
  /// The limits a person can choose. Null is "automatic": the app's own limit for the preset.
  static const candidateLimits = <int?>[null, 25, 50, 100, 250, 500, 1000, 2000, unlimited];

  /// No limit of the person's own. The app's safety limit still applies.
  static const unlimited = 0;

  /// The strictness scale. Its positions are what a stored search holds, so they keep their
  /// meaning whatever a later release measures relevance with: 4 is Broad, 7 Balanced, 10
  /// Strict and 13 Very strict, with two positions between neighbours, four below Broad and
  /// seven above Very strict.
  static const minLevel = 0;
  static const maxLevel = 20;
  static const levels = {
    RelevancePreset.broad: 4,
    RelevancePreset.balanced: 7,
    RelevancePreset.strict: 10,
    RelevancePreset.veryStrict: 13,
  };

  /// The numbers of best matches that are offered. Any number from 1 to [maxBest] can be stored.
  static const bestCounts = [10, 25, 50, 100, 250];
  static const maxBest = 2000;

  /// What a new search starts with, unless the person chose another default.
  static const standard = RelevanceSettings();

  final RelevancePreset preset;

  /// How many of the server's best matches are looked at, at most. Null: automatic.
  /// [unlimited]: as many as the app's safety limit allows. Always null with
  /// [RelevancePreset.bestMatches], whose number is its own limit.
  final int? candidateLimit;

  /// With [RelevancePreset.custom]: the position on the strictness scale. Null otherwise.
  final int? level;

  /// With [RelevancePreset.bestMatches]: how many. Null otherwise.
  final int? best;

  const RelevanceSettings({this.preset = RelevancePreset.balanced, this.candidateLimit})
    : level = null,
      best = null,
      assert(preset != RelevancePreset.custom && preset != RelevancePreset.bestMatches);

  /// A strictness of one's own, at [level] of the scale.
  const RelevanceSettings.custom(int this.level, {this.candidateLimit})
    : preset = RelevancePreset.custom,
      best = null,
      assert(level >= minLevel && level <= maxLevel);

  /// The [best] best matches, whatever their fit.
  const RelevanceSettings.bestMatches(int this.best)
    : preset = RelevancePreset.bestMatches,
      level = null,
      candidateLimit = null,
      assert(best >= 1 && best <= maxBest);

  /// Where on the strictness scale these settings are, or null when they do not judge fit.
  int? get strictness => preset == RelevancePreset.custom ? level : levels[preset];

  /// The named setting at [strictness], if it is exactly at one.
  static RelevancePreset? namedAt(int strictness) =>
      levels.entries.firstWhereOrNull((entry) => entry.value == strictness)?.key;

  /// The same limit with the strictness at [strictness]: the named setting when there is one
  /// there, a custom one otherwise.
  RelevanceSettings atStrictness(int strictness) {
    final clamped = strictness.clamp(minLevel, maxLevel);
    final name = namedAt(clamped);
    return name != null
        ? RelevanceSettings(preset: name, candidateLimit: candidateLimit)
        : RelevanceSettings.custom(clamped, candidateLimit: candidateLimit);
  }

  /// The next looser settings a person would try: the next named strictness below, then no
  /// judgement at all. Null when there is nothing looser.
  RelevanceSettings? get broader {
    final now = strictness;
    if (now == null) {
      return null;
    }
    final below = RelevancePreset.named.lastWhereOrNull((name) => levels[name]! < now);
    return RelevanceSettings(preset: below ?? RelevancePreset.unrestricted, candidateLimit: candidateLimit);
  }

  RelevanceSettings withLimit(int? limit) => switch (preset) {
    RelevancePreset.custom => RelevanceSettings.custom(level!, candidateLimit: limit),
    RelevancePreset.bestMatches => this,
    _ => RelevanceSettings(preset: preset, candidateLimit: limit),
  };

  Map<String, Object?> toJson() => {
    'preset': preset.name,
    if (candidateLimit != null) 'candidates': candidateLimit,
    if (level != null) 'level': level,
    if (best != null) 'best': best,
  };

  /// Null when anything is not as this version writes it: a stored search with settings this
  /// version does not know is refused, not run with others.
  static RelevanceSettings? fromJson(Object? json) {
    if (json is! Map || !json.keys.every(const {'preset', 'candidates', 'level', 'best'}.contains)) {
      return null;
    }
    final preset = RelevancePreset.values.firstWhereOrNull((value) => value.name == json['preset']);
    final limit = json['candidates'];
    final level = json['level'];
    final best = json['best'];
    if (preset == null || (limit != null && (limit is! int || !candidateLimits.contains(limit)))) {
      return null;
    }
    switch (preset) {
      case RelevancePreset.custom:
        if (level is! int || level < minLevel || level > maxLevel || best != null) {
          return null;
        }
        return RelevanceSettings.custom(level, candidateLimit: limit as int?);
      case RelevancePreset.bestMatches:
        if (best is! int || best < 1 || best > maxBest || level != null || limit != null) {
          return null;
        }
        return RelevanceSettings.bestMatches(best);
      default:
        if (level != null || best != null) {
          return null;
        }
        return RelevanceSettings(preset: preset, candidateLimit: limit as int?);
    }
  }

  @override
  bool operator ==(Object other) =>
      other is RelevanceSettings &&
      other.preset == preset &&
      other.candidateLimit == candidateLimit &&
      other.level == level &&
      other.best == best;

  @override
  int get hashCode => Object.hash(preset, candidateLimit, level, best);

  @override
  String toString() => switch (preset) {
    RelevancePreset.custom => 'RelevanceSettings(custom $level, candidates: ${candidateLimit ?? 'automatic'})',
    RelevancePreset.bestMatches => 'RelevanceSettings(best $best)',
    _ => 'RelevanceSettings(${preset.name}, candidates: ${candidateLimit ?? 'automatic'})',
  };
}
