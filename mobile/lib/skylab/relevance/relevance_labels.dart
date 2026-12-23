// SL-005 – Search relevance in words.

import 'package:flutter/widgets.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/skylab/relevance/ranked_search.service.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';

String describePreset(BuildContext context, RelevancePreset preset) => switch (preset) {
  RelevancePreset.veryStrict => context.t.skylab_rel_preset_veryStrict,
  RelevancePreset.strict => context.t.skylab_rel_preset_strict,
  RelevancePreset.balanced => context.t.skylab_rel_preset_balanced,
  RelevancePreset.broad => context.t.skylab_rel_preset_broad,
  RelevancePreset.unrestricted => context.t.skylab_rel_preset_unrestricted,
  RelevancePreset.custom => context.t.skylab_rel_preset_custom,
  RelevancePreset.bestMatches => context.t.skylab_rel_preset_bestMatches,
};

/// What choosing [preset] does to the results, in a sentence.
String describePresetEffect(BuildContext context, RelevancePreset preset) => switch (preset) {
  RelevancePreset.veryStrict => context.t.skylab_rel_preset_veryStrict_note,
  RelevancePreset.strict => context.t.skylab_rel_preset_strict_note,
  RelevancePreset.balanced => context.t.skylab_rel_preset_balanced_note,
  RelevancePreset.broad => context.t.skylab_rel_preset_broad_note,
  RelevancePreset.unrestricted => context.t.skylab_rel_preset_unrestricted_note,
  RelevancePreset.custom => context.t.skylab_rel_preset_custom_note,
  RelevancePreset.bestMatches => context.t.skylab_rel_preset_bestMatches_note,
};

/// Where [level] lies on the strictness scale, by the named settings around it: "As
/// Balanced", "Between Balanced and Strict", "Broader than Broad". Never a number: a
/// position on this scale is not a share of anything.
String describeStrictness(BuildContext context, int level) {
  final t = context.t;
  const named = RelevancePreset.named;
  int at(RelevancePreset preset) => RelevanceSettings.levels[preset]!;
  final exact = RelevanceSettings.namedAt(level);
  if (exact != null) {
    return t.skylab_rel_level_at(preset: describePreset(context, exact));
  }
  if (level < at(named.first)) {
    return t.skylab_rel_level_below(preset: describePreset(context, named.first));
  }
  if (level > at(named.last)) {
    return t.skylab_rel_level_above(preset: describePreset(context, named.last));
  }
  final looser = named.lastWhere((preset) => at(preset) < level);
  final stricter = named.firstWhere((preset) => at(preset) > level);
  return t.skylab_rel_level_between(
    looser: describePreset(context, looser),
    stricter: describePreset(context, stricter),
  );
}

/// What [settings] are called where there is room for a few words: the name of a named
/// setting, where a custom one lies, how many best matches.
String describeSetting(BuildContext context, RelevanceSettings settings) => switch (settings.preset) {
  RelevancePreset.custom => context.t.skylab_rel_setting_custom(position: describeStrictness(context, settings.level!)),
  RelevancePreset.bestMatches => context.t.skylab_rel_setting_best(count: settings.best!),
  final preset => describePreset(context, preset),
};

/// A candidate limit as a person chooses it. Null is "automatic".
String describeCandidateLimit(BuildContext context, int? limit) => switch (limit) {
  null => context.t.skylab_rel_limit_auto,
  RelevanceSettings.unlimited => context.t.skylab_rel_limit_none,
  _ => context.t.skylab_rel_limit_count(count: limit),
};

/// The relevance setting of a search on one line. Null stands for a search that was saved
/// before there were such settings.
String describeRelevance(BuildContext context, RelevanceSettings? settings) {
  if (settings == null) {
    return context.t.skylab_summary_relevance_legacy;
  }
  final name = describeSetting(context, settings);
  final limit = settings.candidateLimit;
  return limit == null || limit == RelevanceSettings.unlimited
      ? context.t.skylab_summary_relevance(preset: name)
      : context.t.skylab_summary_relevance_limit(preset: name, count: limit);
}

/// Why a search was answered with a number of best matches instead of a judgement of fit.
String describeRankReason(BuildContext context, RankReason reason) => switch (reason) {
  RankReason.chosen => context.t.skylab_rel_reason_chosen,
  RankReason.noDistances => context.t.skylab_rel_reason_noDistances,
  RankReason.noSample => context.t.skylab_rel_reason_noSample,
  RankReason.tooFewAssets => context.t.skylab_rel_reason_tooFewAssets,
  RankReason.refused => context.t.skylab_rel_reason_refused,
  RankReason.incomplete => context.t.skylab_rel_reason_incomplete,
  RankReason.noBulk => context.t.skylab_rel_reason_noBulk,
};

String describeWarning(BuildContext context, RelevanceWarning warning) => switch (warning) {
  RelevanceWarning.cursorUnreadable => context.t.skylab_diag_warn_cursorUnreadable,
  RelevanceWarning.cutRefused => context.t.skylab_diag_warn_cutRefused,
  RelevanceWarning.lopsidedLibrary => context.t.skylab_diag_warn_lopsidedLibrary,
  RelevanceWarning.farSideIgnored => context.t.skylab_diag_warn_farSideIgnored,
  RelevanceWarning.sampleShort => context.t.skylab_diag_warn_sampleShort,
  RelevanceWarning.countUnavailable => context.t.skylab_diag_warn_countUnavailable,
  RelevanceWarning.weakerUnavailable => context.t.skylab_diag_warn_weakerUnavailable,
  RelevanceWarning.partialRanking => context.t.skylab_diag_warn_partialRanking,
};

String describeRankedStop(BuildContext context, RankedStop stop) => switch (stop) {
  RankedStop.boundary => context.t.skylab_diag_stop_boundary,
  RankedStop.limit => context.t.skylab_diag_stop_limit,
  RankedStop.enough => context.t.skylab_diag_stop_enough,
  RankedStop.exhausted => context.t.skylab_diag_stop_exhausted,
  RankedStop.budget => context.t.skylab_diag_stop_budget,
  RankedStop.cancelled => context.t.skylab_diag_stop_cancelled,
  RankedStop.error => context.t.skylab_diag_stop_error,
};
