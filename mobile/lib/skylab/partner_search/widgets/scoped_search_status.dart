// SL-001 – Partner Library Search Filtering.
//
// What the search screen says about a scoped search: which libraries are being
// searched, and whether an empty or short result list means "nothing matches",
// "not everything was checked yet" or "the request failed".

import 'dart:async';

import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/presentation/pages/search/paginated_search.provider.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/partner_search/widgets/library_scope_picker.dart';
import 'package:immich_mobile/skylab/relevance/ranked_search.service.dart';
import 'package:immich_mobile/skylab/relevance/relevance_labels.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/relevance/widgets/relevance_recovery.dart';
import 'package:immich_mobile/skylab/search/advanced_filter_labels.dart';
import 'package:immich_mobile/skylab/search/search_session.provider.dart';
import 'package:immich_mobile/skylab/search/widgets/advanced_filter_sheet.dart';

/// Shown under the filter chips while the search covers less than everything,
/// on the search screen and above the results alike. Says whether the choice is
/// the search screen's own or the app-wide one, and offers the way back.
class LibraryScopeBanner extends ConsumerWidget {
  const LibraryScopeBanner({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final prefsState = ref.watch(skylabLibraryPrefsProvider);
    final directory = ref.watch(skylabLibraryDirectoryProvider);
    final ownUserId = ref.watch(currentUserProvider.select((user) => user?.id));
    final edited = ref.watch(skylabEditedSearchScopeProvider);
    final scope = searchScopeOf(prefsState.prefs, edited);
    // A choice that is not the app-wide one: the search screen's own, or the edited saved search's.
    final isOwnChoice = edited == null ? prefsState.prefs.searchOverride != null : edited.fixed != null;
    final removed = prefsState.removedLibraryNames;

    // An own choice of "all libraries" still deserves a line when the rest of the app is narrower.
    final overridesNarrowerApp = isOwnChoice && scope.isAll && !prefsState.prefs.global.isAll;
    if (scope.isAll && removed.isEmpty && !overridesNarrowerApp) {
      return const SliverToBoxAdapter(child: SizedBox.shrink());
    }

    final label = libraryScopeLabel(context, scope, ownUserId: ownUserId, directory: directory);

    return SliverToBoxAdapter(
      child: Padding(
        padding: const EdgeInsets.fromLTRB(16, 4, 8, 4),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            if (removed.isNotEmpty)
              Semantics(
                liveRegion: true,
                child: Row(
                  children: [
                    Icon(Icons.info_outline_rounded, size: 18, color: context.colorScheme.error),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        context.t.skylab_scope_removed_notice(libraries: removed.join(', ')),
                        key: const Key('skylab_scope_removed_notice'),
                        style: context.textTheme.bodySmall,
                      ),
                    ),
                    IconButton(
                      icon: const Icon(Icons.close_rounded, size: 18),
                      tooltip: context.t.close,
                      onPressed: () => ref.read(skylabLibraryPrefsProvider.notifier).acknowledgeRemovedLibraries(),
                    ),
                  ],
                ),
              ),
            if (!scope.isAll || overridesNarrowerApp)
              Row(
                children: [
                  Icon(Icons.filter_alt_outlined, size: 18, color: context.colorScheme.primary),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          context.t.skylab_scope_banner(libraries: label),
                          key: const Key('skylab_scope_banner'),
                          style: context.textTheme.bodyMedium,
                        ),
                        if (isOwnChoice)
                          Text(
                            context.t.skylab_scope_search_only,
                            key: const Key('skylab_scope_search_only'),
                            style: context.textTheme.bodySmall?.copyWith(color: context.colorScheme.onSurfaceVariant),
                          ),
                      ],
                    ),
                  ),
                  // With a choice of its own the search returns to the app-wide one. Without, the
                  // restriction is the app's, and the way to search wider is to choose here.
                  // Flexible, so that at large text sizes the label wraps instead of overflowing.
                  Flexible(
                    child: TextButton(
                      key: const Key('skylab_scope_banner_reset'),
                      onPressed: () {
                        if (!isOwnChoice) {
                          unawaited(chooseSearchLibraries(context, ref));
                        } else if (edited != null) {
                          ref.read(skylabEditedSearchScopeProvider.notifier).state = const EditedSearchScope(null);
                        } else {
                          unawaited(ref.read(skylabLibraryPrefsProvider.notifier).setSearchOverride(null));
                        }
                      },
                      child: Text(
                        isOwnChoice ? context.t.skylab_scope_use_app_setting : context.t.skylab_scope_change,
                        textAlign: TextAlign.end,
                      ),
                    ),
                  ),
                ],
              ),
          ],
        ),
      ),
    );
  }
}

/// A message with up to two actions, centred like upstream's "no results" view.
class _StatusMessage extends StatelessWidget {
  final IconData icon;
  final String message;
  final String? actionLabel;
  final VoidCallback? onAction;
  final String? secondaryLabel;
  final VoidCallback? onSecondary;
  final bool compact;

  const _StatusMessage({
    super.key,
    required this.icon,
    required this.message,
    this.actionLabel,
    this.onAction,
    this.secondaryLabel,
    this.onSecondary,
    this.compact = false,
  });

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: EdgeInsets.all(compact ? 24 : 48),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(icon, size: compact ? 32 : 72, color: context.colorScheme.onSurfaceVariant),
          SizedBox(height: compact ? 12 : 24),
          Text(
            message,
            textAlign: TextAlign.center,
            style: (compact ? context.textTheme.bodyMedium : context.textTheme.bodyLarge)?.copyWith(
              color: context.colorScheme.onSurfaceVariant,
            ),
          ),
          if (actionLabel != null || secondaryLabel != null) const SizedBox(height: 12),
          Wrap(
            alignment: WrapAlignment.center,
            spacing: 8,
            children: [
              if (secondaryLabel != null) OutlinedButton(onPressed: onSecondary, child: Text(secondaryLabel!)),
              if (actionLabel != null)
                FilledButton.tonal(
                  key: const Key('skylab_search_status_action'),
                  onPressed: onAction,
                  child: Text(actionLabel!),
                ),
            ],
          ),
        ],
      ),
    );
  }
}

String _incompleteMessage(BuildContext context, ScopedSearchStatus status) => status.isAtCandidateLimit
    ? context.t.skylab_rel_limit_reached(count: status.relevance!.candidates)
    : status.smart
    ? context.t.skylab_search_incomplete_smart(count: status.scanned)
    : context.t.skylab_search_incomplete(count: status.scanned);

String _continueLabel(BuildContext context, ScopedSearchStatus status) =>
    status.isAtCandidateLimit ? context.t.skylab_rel_look_further : context.t.skylab_search_keep_searching;

/// What the results of a ranked search with a relevance setting are, in a line: how many
/// qualified out of how many candidates, or that it is a number of best matches and why.
/// Null for every other search.
String? relevanceSummary(BuildContext context, ScopedSearchStatus status) {
  final report = status.relevance;
  if (report == null || status.hasFailed) {
    return null;
  }
  final t = context.t;
  if (report.settings.preset == RelevancePreset.unrestricted) {
    return t.skylab_rel_unrestricted_summary(count: status.found);
  }
  if (report.settings.preset == RelevancePreset.bestMatches) {
    return t.skylab_rel_best_summary(count: status.found);
  }
  if (report.isRankOnly) {
    // Not what was asked for: say what it is instead, and why.
    return t.skylab_rel_rank_only(
      count: status.found,
      reason: describeRankReason(context, report.rankReason ?? RankReason.noDistances),
    );
  }
  return [
    t.skylab_rel_chip(preset: describeSetting(context, report.settings)),
    t.skylab_rel_summary(count: status.found, candidates: report.candidates),
    // The ranking goes on below the cut; say so, so that nobody takes the cut for the end of the library.
    if (report.stop == RankedStop.boundary && status.weaker.isNotEmpty) t.skylab_rel_summary_weaker_follow,
  ].join(' · ');
}

/// The ways out of a search by relevance that the search screen has.
RelevanceWaysOut searchScreenWaysOut(BuildContext context, WidgetRef ref, {required bool ranked}) => RelevanceWaysOut(
  onSettings: (settings) => ref.read(skylabSearchExtrasProvider.notifier).setRelevance(settings),
  onAdjust: () => unawaited(editSearchScreenFilters(context, ranked: ranked)),
  onPutBack: () => ref.read(skylabSearchExtrasProvider.notifier).restoreExcluded(),
  onLibraries: () => unawaited(chooseSearchLibraries(context, ref)),
  onConditions: () => unawaited(editSearchScreenFilters(context, ranked: ranked)),
);

/// What a search by relevance left out, under the results of the search screen.
class SearchScreenWeakerMatches extends ConsumerWidget {
  const SearchScreenWeakerMatches({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final status = ref.watch(paginatedSearchProvider.select((state) => state.skylab));
    return WeakerMatchesSection(
      status: status,
      waysOut: searchScreenWaysOut(context, ref, ranked: status.smart),
    );
  }
}

/// Replaces upstream's "no results" view when there is more to say: the scope
/// cannot be searched, the request failed, the albums the search is limited to
/// are gone, or the scan stopped at its budget.
class ScopedSearchEmptyState extends ConsumerWidget {
  /// Upstream's own "no results" sliver, used when no scope is in effect.
  final Widget fallback;

  /// Continues or retries the search from where it stopped.
  final VoidCallback onContinue;

  const ScopedSearchEmptyState({super.key, required this.fallback, required this.onContinue});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final status = ref.watch(paginatedSearchProvider.select((state) => state.skylab));
    final organisation = ref.watch(skylabSearchExtrasProvider.select((extras) => extras.criteria.organisation));

    final Widget message;
    if (status.problem != ScopeProblem.none) {
      message = _StatusMessage(
        key: const Key('skylab_search_scope_problem'),
        icon: Icons.photo_library_outlined,
        message: status.problem == ScopeProblem.noPartners
            ? context.t.skylab_scope_no_partners
            : context.t.skylab_scope_empty,
        actionLabel: context.t.skylab_scope_choose,
        onAction: () => unawaited(chooseSearchLibraries(context, ref)),
        secondaryLabel: context.t.skylab_scope_all_libraries,
        onSecondary: () {
          if (ref.read(skylabEditedSearchScopeProvider) != null) {
            ref.read(skylabEditedSearchScopeProvider.notifier).state = const EditedSearchScope(LibraryScope.all());
          } else {
            unawaited(ref.read(skylabLibraryPrefsProvider.notifier).setSearchOverride(const LibraryScope.all()));
          }
        },
      );
    } else if (status.hasFailed) {
      message = _StatusMessage(
        key: const Key('skylab_search_error'),
        icon: Icons.cloud_off_rounded,
        message: context.t.skylab_search_error,
        actionLabel: context.t.retry,
        onAction: onContinue,
      );
    } else if (everyIncludedAlbumIsUnavailable(organisation, status.unavailableAlbumIds)) {
      // Not "no results": nothing was searched, because there is nothing left to search in.
      final gone = organisation.albumsAny;
      message = _StatusMessage(
        key: const Key('skylab_search_album_gone'),
        icon: Icons.photo_album_outlined,
        message: context.t.skylab_search_album_gone(count: gone.length, albums: albumNamesForMessage(context, gone)),
        actionLabel: context.t.skylab_adv_title,
        onAction: () => unawaited(editSearchScreenFilters(context, ranked: status.smart)),
      );
    } else if (status.referenceUnavailable) {
      message = _StatusMessage(
        key: const Key('skylab_search_reference_gone'),
        icon: Icons.image_not_supported_outlined,
        message: context.t.skylab_similar_unavailable,
      );
    } else if (status.emptyReason != null && status.emptyReason != EmptyReason.stoppedEarly) {
      // Said as what it is, with its own way out. Never broadened silently, and never filled
      // with what did not qualify: the closest of that is shown apart, to look at.
      return SliverToBoxAdapter(
        child: RelevanceEmptyState(
          status: status,
          waysOut: searchScreenWaysOut(context, ref, ranked: status.smart),
        ),
      );
    } else if (status.isIncomplete) {
      message = _StatusMessage(
        key: const Key('skylab_search_incomplete'),
        icon: Icons.manage_search_rounded,
        message: _incompleteMessage(context, status),
        actionLabel: _continueLabel(context, status),
        onAction: onContinue,
      );
    } else if (status.restricted) {
      message = _StatusMessage(
        key: const Key('skylab_search_no_result_in_scope'),
        icon: Icons.search_off_rounded,
        message: context.t.skylab_search_no_result_in_scope,
      );
    } else {
      return fallback;
    }

    return SliverFillRemaining(hasScrollBody: false, child: Center(child: message));
  }
}

/// The sliver under the result grid when the search failed or stopped at its
/// budget. Returns null when upstream's own footer applies.
///
/// [waysOut] says what can be done about a search by relevance from the screen that shows
/// it. Without it the screen is the search screen.
Widget? scopedSearchFooter(
  BuildContext context,
  ScopedSearchStatus status, {
  required VoidCallback onContinue,
  RelevanceWaysOut? waysOut,
}) {
  if (status.hasFailed) {
    return SliverToBoxAdapter(
      child: _StatusMessage(
        key: const Key('skylab_search_error'),
        icon: Icons.cloud_off_rounded,
        message: context.t.skylab_search_error,
        actionLabel: context.t.retry,
        onAction: onContinue,
        compact: true,
      ),
    );
  }
  if (status.isIncomplete) {
    return SliverToBoxAdapter(
      child: _StatusMessage(
        key: const Key('skylab_search_incomplete'),
        icon: Icons.manage_search_rounded,
        message: _incompleteMessage(context, status),
        actionLabel: _continueLabel(context, status),
        onAction: onContinue,
        compact: true,
      ),
    );
  }
  if (WeakerMatchesSection.appliesTo(status)) {
    return SliverToBoxAdapter(
      child: waysOut == null
          ? const SearchScreenWeakerMatches()
          : WeakerMatchesSection(status: status, waysOut: waysOut),
    );
  }
  if (status.isBestMatchesOnly) {
    // The end of what was put in order, not of the search: more comes when asked for, and is
    // then sorted in among these.
    return SliverToBoxAdapter(
      child: _StatusMessage(
        key: const Key('skylab_search_best_matches'),
        icon: Icons.sort_rounded,
        message: context.t.skylab_search_best_matches(count: status.found),
        actionLabel: context.t.skylab_search_more_matches,
        onAction: onContinue,
        compact: true,
      ),
    );
  }
  return null;
}

/// What to say above results that the device put in order when that order does
/// not cover everything, or null when it does (or when there is no such order).
String? sortedCoverageNote(BuildContext context, ScopedSearchStatus status) {
  if (status.relevance != null) {
    // The order of a search that is cut by relevance covers exactly what qualified, whatever
    // made the search stop: it never adds a result.
    return status.sortedOnDevice ? context.t.skylab_rel_sorted_note : null;
  }
  if (!status.sortedOnDevice || status.isComplete) {
    return null;
  }
  return status.isBestMatchesOnly
      ? context.t.skylab_search_sorted_best_matches(count: status.found)
      : context.t.skylab_search_sorted_found_only;
}
