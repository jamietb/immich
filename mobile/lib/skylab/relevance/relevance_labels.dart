// SL-005 – Search relevance in words.

import 'package:flutter/widgets.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';

String describePreset(BuildContext context, RelevancePreset preset) => switch (preset) {
  RelevancePreset.veryStrict => context.t.skylab_rel_preset_veryStrict,
  RelevancePreset.strict => context.t.skylab_rel_preset_strict,
  RelevancePreset.balanced => context.t.skylab_rel_preset_balanced,
  RelevancePreset.broad => context.t.skylab_rel_preset_broad,
  RelevancePreset.unrestricted => context.t.skylab_rel_preset_unrestricted,
};

/// What choosing [preset] does to the results, in a sentence.
String describePresetEffect(BuildContext context, RelevancePreset preset) => switch (preset) {
  RelevancePreset.veryStrict => context.t.skylab_rel_preset_veryStrict_note,
  RelevancePreset.strict => context.t.skylab_rel_preset_strict_note,
  RelevancePreset.balanced => context.t.skylab_rel_preset_balanced_note,
  RelevancePreset.broad => context.t.skylab_rel_preset_broad_note,
  RelevancePreset.unrestricted => context.t.skylab_rel_preset_unrestricted_note,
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
  final preset = describePreset(context, settings.preset);
  final limit = settings.candidateLimit;
  return limit == null || limit == RelevanceSettings.unlimited
      ? context.t.skylab_summary_relevance(preset: preset)
      : context.t.skylab_summary_relevance_limit(preset: preset, count: limit);
}
