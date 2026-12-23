// SL-005 – what a person can do when a search by relevance shows less than they hoped for.
//
// An empty list is five different things (the server found nothing; what it found is not in
// the chosen libraries, fails another condition, or was taken out by hand; nothing stands out
// enough for the setting), and each has its own way out. Nothing here changes a search by
// itself: every way out is a button.
//
// The closest matches that did not make it are shown apart, in the server's order, so that a
// person can see what a looser setting would bring before choosing one. They are never mixed
// into the results, and no order of the results applies to them.

import 'package:flutter/material.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/presentation/widgets/images/thumbnail.widget.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/relevance/ranked_search.service.dart';
import 'package:immich_mobile/skylab/relevance/relevance_labels.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';

/// What the screen that shows a search lets a person do about it. A null entry is a way out
/// the screen does not have (a saved search is changed by editing it, not from its results).
@immutable
class RelevanceWaysOut {
  /// Runs the search again with other relevance settings.
  final void Function(RelevanceSettings settings)? onSettings;

  /// Opens the place where the relevance of the search is set.
  final VoidCallback? onAdjust;

  /// Puts back what was taken out of the search by hand.
  final VoidCallback? onPutBack;

  /// Opens the choice of libraries.
  final VoidCallback? onLibraries;

  /// Opens the other conditions of the search.
  final VoidCallback? onConditions;

  const RelevanceWaysOut({this.onSettings, this.onAdjust, this.onPutBack, this.onLibraries, this.onConditions});
}

/// Why a search by relevance is empty, in a sentence. Null when [ScopedSearchStatus.emptyReason] is.
String? describeEmptyReason(BuildContext context, ScopedSearchStatus status) {
  final report = status.relevance;
  final reason = status.emptyReason;
  if (report == null || reason == null) {
    return null;
  }
  final t = context.t;
  return switch (reason) {
    EmptyReason.noCandidates => t.skylab_rel_empty_no_candidates,
    EmptyReason.outsideLibraries => t.skylab_rel_empty_outside(count: report.outsideLibraries),
    EmptyReason.failedConditions => t.skylab_rel_empty_conditions(count: report.failedConditions),
    EmptyReason.takenOut => t.skylab_rel_empty_taken_out(count: report.takenOut),
    EmptyReason.notRelevantEnough => t.skylab_rel_none_qualify(preset: describeSetting(context, report.settings)),
    EmptyReason.stoppedEarly => t.skylab_rel_limit_reached(count: report.candidates),
  };
}

/// The smallest of the offered numbers of best matches that holds [atLeast].
int bestCountFor(int atLeast) => RelevanceSettings.bestCounts.firstWhere(
  (count) => count >= atLeast,
  orElse: () => RelevanceSettings.bestCounts.last,
);

/// The buttons that loosen a search by relevance: the next named strictness, a number of
/// best matches, no judgement at all, and the settings themselves.
class RelevanceActions extends StatelessWidget {
  final RelevanceReport report;

  /// How many results and weaker matches are on screen: the number of best matches that is
  /// offered holds at least these.
  final int shown;
  final RelevanceWaysOut waysOut;

  const RelevanceActions({super.key, required this.report, required this.shown, required this.waysOut});

  @override
  Widget build(BuildContext context) {
    final t = context.t;
    final settings = report.settings;
    final change = waysOut.onSettings;
    final broader = settings.broader;
    final best = bestCountFor(shown + 1);
    return Wrap(
      alignment: WrapAlignment.center,
      spacing: 8,
      runSpacing: 4,
      children: [
        if (change != null && broader != null && broader.preset != RelevancePreset.unrestricted)
          FilledButton.tonal(
            key: const Key('skylab_rel_action_broaden'),
            onPressed: () => change(broader),
            child: Text(t.skylab_rel_broaden(preset: describeSetting(context, broader))),
          ),
        if (change != null && settings.preset != RelevancePreset.bestMatches)
          OutlinedButton(
            key: const Key('skylab_rel_action_best'),
            onPressed: () => change(RelevanceSettings.bestMatches(best)),
            child: Text(t.skylab_rel_use_best(count: best)),
          ),
        if (change != null && settings.preset != RelevancePreset.unrestricted)
          OutlinedButton(
            key: const Key('skylab_rel_action_unrestricted'),
            onPressed: () => change(
              RelevanceSettings(preset: RelevancePreset.unrestricted, candidateLimit: settings.candidateLimit),
            ),
            child: Text(t.skylab_rel_use_unrestricted),
          ),
        if (waysOut.onAdjust != null)
          TextButton(
            key: const Key('skylab_rel_action_adjust'),
            onPressed: waysOut.onAdjust,
            child: Text(t.skylab_rel_adjust),
          ),
      ],
    );
  }
}

/// The candidates that follow the results of a ranked search: a row of pictures, best match
/// first. For looking at; they are not results.
class WeakerMatchesStrip extends StatelessWidget {
  final List<RemoteAsset> assets;

  /// Whether the search has no results at all: these are then "the closest matches" and not
  /// "the next closest".
  final bool closest;

  const WeakerMatchesStrip({super.key, required this.assets, this.closest = false});

  static const double _side = 92;

  @override
  Widget build(BuildContext context) {
    final t = context.t;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        Padding(
          padding: const EdgeInsets.symmetric(horizontal: 16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                closest
                    ? t.skylab_rel_weaker_title_closest(count: assets.length)
                    : t.skylab_rel_weaker_title(count: assets.length),
                key: const Key('skylab_rel_weaker_title'),
                style: context.textTheme.titleSmall,
              ),
              const SizedBox(height: 2),
              Text(
                t.skylab_rel_weaker_note,
                style: context.textTheme.bodySmall?.copyWith(color: context.colorScheme.onSurfaceVariant),
              ),
            ],
          ),
        ),
        const SizedBox(height: 8),
        SizedBox(
          height: _side,
          child: ListView.separated(
            key: const Key('skylab_rel_weaker_strip'),
            scrollDirection: Axis.horizontal,
            padding: const EdgeInsets.symmetric(horizontal: 16),
            itemCount: assets.length,
            separatorBuilder: (_, _) => const SizedBox(width: 4),
            itemBuilder: (context, index) => Semantics(
              image: true,
              label: t.skylab_rel_weaker_item(position: index + 1),
              child: ClipRRect(
                borderRadius: const BorderRadius.all(Radius.circular(8)),
                child: SizedBox(
                  key: Key('skylab_rel_weaker_${assets[index].id}'),
                  width: _side,
                  height: _side,
                  child: Thumbnail.fromAsset(asset: assets[index]),
                ),
              ),
            ),
          ),
        ),
      ],
    );
  }
}

/// What a search by relevance left out, under its results: the weaker matches and the ways
/// to have them. Nothing when the search did not end at a cut.
class WeakerMatchesSection extends StatelessWidget {
  final ScopedSearchStatus status;
  final RelevanceWaysOut waysOut;

  const WeakerMatchesSection({super.key, required this.status, required this.waysOut});

  /// Whether there is anything to show under the results of [status].
  static bool appliesTo(ScopedSearchStatus status) =>
      status.relevance != null && status.weaker.isNotEmpty && status.found > 0 && !status.hasFailed;

  @override
  Widget build(BuildContext context) {
    final report = status.relevance;
    if (report == null || !appliesTo(status)) {
      return const SizedBox.shrink();
    }
    return Padding(
      key: const Key('skylab_rel_weaker_section'),
      padding: const EdgeInsets.only(top: 20, bottom: 24),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: [
          const Divider(height: 1, indent: 16, endIndent: 16),
          const SizedBox(height: 16),
          WeakerMatchesStrip(assets: status.weaker),
          const SizedBox(height: 12),
          RelevanceActions(report: report, shown: status.found + status.weaker.length, waysOut: waysOut),
        ],
      ),
    );
  }
}

/// A search by relevance that has no results: why, what can be done, and the closest matches
/// there are, to look at.
class RelevanceEmptyState extends StatelessWidget {
  final ScopedSearchStatus status;
  final RelevanceWaysOut waysOut;

  const RelevanceEmptyState({super.key, required this.status, required this.waysOut});

  @override
  Widget build(BuildContext context) {
    final report = status.relevance!;
    final reason = status.emptyReason!;
    final t = context.t;
    final (IconData icon, String? actionLabel, VoidCallback? action) = switch (reason) {
      EmptyReason.noCandidates => (Icons.search_off_rounded, null, null),
      EmptyReason.outsideLibraries => (Icons.photo_library_outlined, t.skylab_scope_choose, waysOut.onLibraries),
      EmptyReason.failedConditions => (Icons.filter_alt_off_outlined, t.skylab_adv_title, waysOut.onConditions),
      EmptyReason.takenOut => (Icons.remove_circle_outline_rounded, t.skylab_rel_put_back, waysOut.onPutBack),
      EmptyReason.notRelevantEnough => (Icons.track_changes_rounded, null, null),
      EmptyReason.stoppedEarly => (Icons.manage_search_rounded, null, null),
    };
    return Padding(
      key: Key('skylab_search_empty_${reason.name}'),
      padding: const EdgeInsets.symmetric(vertical: 32),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(icon, size: 56, color: context.colorScheme.onSurfaceVariant),
          const SizedBox(height: 16),
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 32),
            child: Text(
              describeEmptyReason(context, status)!,
              key: const Key('skylab_search_empty_message'),
              textAlign: TextAlign.center,
              style: context.textTheme.bodyLarge?.copyWith(color: context.colorScheme.onSurfaceVariant),
            ),
          ),
          const SizedBox(height: 16),
          if (action != null)
            FilledButton.tonal(
              key: const Key('skylab_search_status_action'),
              onPressed: action,
              child: Text(actionLabel!),
            ),
          if (reason == EmptyReason.notRelevantEnough)
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 16),
              child: RelevanceActions(report: report, shown: status.weaker.length, waysOut: waysOut),
            ),
          if (status.weaker.isNotEmpty) ...[
            const SizedBox(height: 24),
            Align(
              alignment: AlignmentDirectional.centerStart,
              child: WeakerMatchesStrip(assets: status.weaker, closest: true),
            ),
          ],
        ],
      ),
    );
  }
}
