// Relevance settings of every kind, for tests that say "whatever the setting".

import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';

/// Every named setting with every limit, strictnesses of one's own from one end of the scale
/// to the other, and numbers of best matches, offered ones and others.
final everyRelevanceSetting = <RelevanceSettings>[
  for (final preset in RelevancePreset.values)
    if (preset != RelevancePreset.custom && preset != RelevancePreset.bestMatches)
      for (final limit in RelevanceSettings.candidateLimits) RelevanceSettings(preset: preset, candidateLimit: limit),
  for (final level in const [RelevanceSettings.minLevel, 5, 7, 12, RelevanceSettings.maxLevel])
    RelevanceSettings.custom(level),
  const RelevanceSettings.custom(8, candidateLimit: 250),
  const RelevanceSettings.custom(3, candidateLimit: RelevanceSettings.unlimited),
  for (final best in const [1, 10, 37, 250, RelevanceSettings.maxBest]) RelevanceSettings.bestMatches(best),
];
