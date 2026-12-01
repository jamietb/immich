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

/// Shown under the filter chips while a restricted scope is in effect, on the
/// search screen and above the results alike.
class LibraryScopeBanner extends ConsumerWidget {
  const LibraryScopeBanner({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final scopeState = ref.watch(skylabLibraryScopeProvider);
    final directory = ref.watch(skylabLibraryDirectoryProvider);
    final ownUserId = ref.watch(currentUserProvider.select((user) => user?.id));
    final scope = scopeState.scope;
    final removed = scopeState.removedLibraryNames;

    if (scope.isAll && removed.isEmpty) {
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
                      onPressed: () => ref.read(skylabLibraryScopeProvider.notifier).acknowledgeRemovedLibraries(),
                    ),
                  ],
                ),
              ),
            if (!scope.isAll)
              Row(
                children: [
                  Icon(Icons.filter_alt_outlined, size: 18, color: context.colorScheme.primary),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      context.t.skylab_scope_banner(libraries: label),
                      key: const Key('skylab_scope_banner'),
                      style: context.textTheme.bodyMedium,
                    ),
                  ),
                  TextButton(
                    key: const Key('skylab_scope_banner_reset'),
                    onPressed: () => unawaited(ref.read(skylabLibraryScopeProvider.notifier).reset()),
                    child: Text(context.t.reset),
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

String _incompleteMessage(BuildContext context, ScopedSearchStatus status) => status.smart
    ? context.t.skylab_search_incomplete_smart(count: status.scanned)
    : context.t.skylab_search_incomplete(count: status.scanned);

/// Replaces upstream's "no results" view when there is more to say: the scope
/// cannot be searched, the request failed, or the scan stopped at its budget.
class ScopedSearchEmptyState extends ConsumerWidget {
  /// Upstream's own "no results" sliver, used when no scope is in effect.
  final Widget fallback;

  /// Continues or retries the search from where it stopped.
  final VoidCallback onContinue;

  const ScopedSearchEmptyState({super.key, required this.fallback, required this.onContinue});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final status = ref.watch(paginatedSearchProvider.select((state) => state.skylab));

    final Widget message;
    if (status.problem != ScopeProblem.none) {
      message = _StatusMessage(
        key: const Key('skylab_search_scope_problem'),
        icon: Icons.photo_library_outlined,
        message: status.problem == ScopeProblem.noPartners
            ? context.t.skylab_scope_no_partners
            : context.t.skylab_scope_empty,
        actionLabel: context.t.skylab_scope_choose,
        onAction: () => unawaited(showLibraryScopeSheet(context)),
        secondaryLabel: context.t.skylab_scope_all_libraries,
        onSecondary: () => unawaited(ref.read(skylabLibraryScopeProvider.notifier).reset()),
      );
    } else if (status.hasFailed) {
      message = _StatusMessage(
        key: const Key('skylab_search_error'),
        icon: Icons.cloud_off_rounded,
        message: context.t.skylab_search_error,
        actionLabel: context.t.retry,
        onAction: onContinue,
      );
    } else if (status.isIncomplete) {
      message = _StatusMessage(
        key: const Key('skylab_search_incomplete'),
        icon: Icons.manage_search_rounded,
        message: _incompleteMessage(context, status),
        actionLabel: context.t.skylab_search_keep_searching,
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
Widget? scopedSearchFooter(BuildContext context, ScopedSearchStatus status, {required VoidCallback onContinue}) {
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
        actionLabel: context.t.skylab_search_keep_searching,
        onAction: onContinue,
        compact: true,
      ),
    );
  }
  return null;
}
