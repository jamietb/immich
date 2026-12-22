// SL-005 – Search relevance: what a person chooses.
//
// A smart search ranks every asset by how well it fits a text or a reference picture and has
// no cut-off of its own: the last result is as much "a result" as the first. These settings
// say where the results end, before any other order is applied to them:
//
//   * how strict the search is about what counts as a match ([RelevancePreset]);
//   * how far down the ranking it looks at most ([RelevanceSettings.candidateLimit]).
//
// The two are independent. "Up to 500" never means 500 results whatever their relevance.
//
// See docs/skylab/search-relevance.md.

import 'package:collection/collection.dart';
import 'package:flutter/foundation.dart';

/// How well an asset must fit the search to be a result.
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
  unrestricted;

  /// The next looser preset, or null for the loosest.
  RelevancePreset? get broader => this == unrestricted ? null : values[index + 1];

  /// The next stricter preset, or null for the strictest.
  RelevancePreset? get stricter => this == veryStrict ? null : values[index - 1];
}

@immutable
class RelevanceSettings {
  /// The limits a person can choose. Null is "automatic": the app's own limit for the preset.
  static const candidateLimits = <int?>[null, 25, 50, 100, 250, 500, 1000, 2000, unlimited];

  /// No limit of the person's own. The app's safety limit still applies.
  static const unlimited = 0;

  /// What a new search starts with, unless the person chose another default.
  static const standard = RelevanceSettings();

  final RelevancePreset preset;

  /// How many of the server's best matches are looked at, at most. Null: automatic.
  /// [unlimited]: as many as the app's safety limit allows.
  final int? candidateLimit;

  const RelevanceSettings({this.preset = RelevancePreset.balanced, this.candidateLimit});

  RelevanceSettings copyWith({RelevancePreset? preset, int? Function()? candidateLimit}) => RelevanceSettings(
    preset: preset ?? this.preset,
    candidateLimit: candidateLimit == null ? this.candidateLimit : candidateLimit(),
  );

  Map<String, Object?> toJson() => {'preset': preset.name, if (candidateLimit != null) 'candidates': candidateLimit};

  /// Null when anything is not as this version writes it: a stored search with settings this
  /// version does not know is refused, not run with others.
  static RelevanceSettings? fromJson(Object? json) {
    if (json is! Map || !json.keys.every(const {'preset', 'candidates'}.contains)) {
      return null;
    }
    final preset = RelevancePreset.values.firstWhereOrNull((value) => value.name == json['preset']);
    final limit = json['candidates'];
    if (preset == null || (limit != null && (limit is! int || !candidateLimits.contains(limit)))) {
      return null;
    }
    return RelevanceSettings(preset: preset, candidateLimit: limit as int?);
  }

  @override
  bool operator ==(Object other) =>
      other is RelevanceSettings && other.preset == preset && other.candidateLimit == candidateLimit;

  @override
  int get hashCode => Object.hash(preset, candidateLimit);

  @override
  String toString() => 'RelevanceSettings(${preset.name}, candidates: ${candidateLimit ?? 'automatic'})';
}
