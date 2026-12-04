// SL-002 – Global Library Filtering.
//
// The line a screen shows while the app is limited to chosen libraries: which
// ones, and the way to change that. It stays out of the way (nothing is shown
// for "all libraries") and is the empty state too, because a timeline with
// nothing in it must say why.

import 'dart:async';

import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/widgets/library_scope_picker.dart';

class AppScopeNotice extends ConsumerWidget {
  /// For screens whose content only exists in the user's own library
  /// (favourites): explains an empty screen when that library is not shown.
  final bool ownLibraryOnly;

  const AppScopeNotice({super.key, this.ownLibraryOnly = false});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    // With all libraries shown this line is not there, and it must not rebuild either: it is a
    // sliver of the timeline, and the partner list changes exactly when the database is emptied
    // at sign-out. So the cheap questions come first and the partner list is only watched when
    // there is something to say.
    final loaded = ref.watch(skylabLibraryPrefsProvider.select((state) => state.loaded));
    final restricted = ref.watch(skylabLibraryPrefsProvider.select((state) => !state.prefs.global.isAll));
    final hasNotice = ref.watch(skylabLibraryPrefsProvider.select((state) => state.removedLibraryNames.isNotEmpty));
    if (!loaded || (!restricted && !hasNotice)) {
      return const SliverToBoxAdapter(child: SizedBox.shrink());
    }

    final prefsState = ref.watch(skylabLibraryPrefsProvider);
    final scope = ref.watch(skylabGlobalScopeProvider);
    final directory = ref.watch(skylabLibraryDirectoryProvider);
    final ownUserId = ref.watch(currentUserProvider.select((user) => user?.id));
    final removed = prefsState.removedLibraryNames;

    final label = libraryScopeLabel(context, scope.scope, ownUserId: ownUserId, directory: directory);
    final String? problem = switch (scope.problem) {
      ScopeProblem.nothingSelected => context.t.skylab_scope_app_empty,
      ScopeProblem.noPartners => context.t.skylab_scope_no_partners,
      ScopeProblem.none => ownLibraryOnly && !scope.includesOwn ? context.t.skylab_scope_favourites_note : null,
    };
    final muted = context.textTheme.bodySmall?.copyWith(color: context.colorScheme.onSurfaceVariant);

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
                        key: const Key('skylab_app_scope_removed_notice'),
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
            if (scope.isRestricted)
              Row(
                children: [
                  Icon(Icons.filter_alt_outlined, size: 18, color: context.colorScheme.primary),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          context.t.skylab_scope_app_banner(libraries: label),
                          key: const Key('skylab_app_scope_notice'),
                          style: context.textTheme.bodyMedium,
                        ),
                        if (problem != null) Text(problem, key: const Key('skylab_app_scope_problem'), style: muted),
                      ],
                    ),
                  ),
                  TextButton(
                    key: const Key('skylab_app_scope_change'),
                    onPressed: () => unawaited(chooseAppLibraries(context, ref)),
                    child: Text(context.t.skylab_scope_change),
                  ),
                ],
              ),
          ],
        ),
      ),
    );
  }
}
