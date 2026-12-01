// SL-001 – Partner Library Search Filtering.
//
// The "Search libraries" control on the search screen: a chip that shows the
// current scope and a bottom sheet for choosing libraries. Built from the same
// pieces as the other search filters so it looks and behaves like them.

import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_hooks/flutter_hooks.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/user.model.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/widgets/common/user_circle_avatar.dart';
import 'package:immich_mobile/widgets/search/search_filter/search_filter_chip.dart';
import 'package:immich_mobile/widgets/search/search_filter/search_filter_utils.dart';

/// A short description of [scope] for the chip and the results banner.
///
/// Partners are named from [directory] by their user ID, so a changed display
/// name shows up without touching the stored choice.
String libraryScopeLabel(
  BuildContext context,
  LibraryScope scope, {
  required String? ownUserId,
  required LibraryDirectory? directory,
}) {
  switch (scope.mode) {
    case LibraryScopeMode.all:
      return context.t.skylab_scope_all_libraries;
    case LibraryScopeMode.allPartners:
      return context.t.skylab_scope_all_partners;
    case LibraryScopeMode.custom:
      final names = <String>[
        if (ownUserId != null && scope.ownerIds.contains(ownUserId)) context.t.skylab_scope_my_library,
        if (directory != null)
          for (final partner in directory.partners)
            if (scope.ownerIds.contains(partner.userId)) _displayName(partner.user),
      ];
      // Selected partners that are not named yet (the list is still loading).
      final unnamed = scope.ownerIds.length - names.length;
      if (names.isEmpty) {
        return unnamed > 0
            ? context.t.skylab_scope_library_count(count: unnamed)
            : context.t.skylab_scope_none_selected;
      }
      const shown = 2;
      final more = (names.length - shown).clamp(0, names.length) + unnamed.clamp(0, scope.ownerIds.length);
      final label = names.take(shown).join(', ');
      return more > 0 ? context.t.skylab_scope_and_more(libraries: label, count: more) : label;
  }
}

String _displayName(User user) => user.name.trim().isNotEmpty ? user.name : user.email;

/// Opens the sheet for choosing which libraries a search covers.
Future<void> showLibraryScopeSheet(BuildContext context) => showFilterBottomSheet<void>(
  context: context,
  isScrollControlled: true,
  child: const FractionallySizedBox(heightFactor: 0.8, child: LibraryScopeSheet()),
);

/// The first chip in the search filter row. Shows the scope that is in effect.
class LibraryScopeChip extends ConsumerWidget {
  const LibraryScopeChip({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final scope = ref.watch(skylabLibraryScopeProvider.select((state) => state.scope));
    final directory = ref.watch(skylabLibraryDirectoryProvider);
    final ownUserId = ref.watch(currentUserProvider.select((user) => user?.id));
    final label = libraryScopeLabel(context, scope, ownUserId: ownUserId, directory: directory);

    return Semantics(
      button: true,
      excludeSemantics: true,
      label: context.t.skylab_scope_chip_semantics(libraries: label),
      child: SearchFilterChip(
        key: const Key('skylab_library_scope_chip'),
        icon: Icons.photo_library_outlined,
        label: label,
        onTap: () => unawaited(showLibraryScopeSheet(context)),
        currentFilter: scope.isAll
            ? null
            : ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 220),
                child: Text(label, overflow: TextOverflow.ellipsis, style: context.textTheme.labelLarge),
              ),
      ),
    );
  }
}

class LibraryScopeSheet extends HookConsumerWidget {
  const LibraryScopeSheet({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final currentUser = ref.watch(currentUserProvider);
    final directory = ref.watch(skylabLibraryDirectoryProvider);
    final selection = useState(ref.read(skylabLibraryScopeProvider).scope);

    // Ask the server for the current partner list once, so a share that was
    // added or revoked moments ago is reflected here.
    useEffect(() {
      unawaited(Future.microtask(() => ref.read(skylabLibraryDirectoryProvider.notifier).refresh()));
      return null;
    }, const []);

    final ownUserId = currentUser?.id;
    final partners = directory?.partners ?? const <PartnerLibrary>[];
    final searchablePartnerIds = directory?.searchablePartnerIds ?? const <String>{};
    final hasUnsearchablePartners = partners.any((partner) => !partner.searchable);

    // What the current selection covers right now, with stale IDs ignored.
    final effective = ownUserId == null
        ? null
        : resolveLibraryScope(selection.value, ownUserId: ownUserId, directory: directory);
    final canApply = effective != null && effective.canSearch;

    bool isChecked(String userId, {required bool isOwn}) => switch (selection.value.mode) {
      LibraryScopeMode.all => true,
      LibraryScopeMode.allPartners => !isOwn,
      LibraryScopeMode.custom => selection.value.ownerIds.contains(userId),
    };

    void toggle(String userId) {
      // Ticking a single box always produces an explicit list of libraries.
      final explicit = switch (selection.value.mode) {
        LibraryScopeMode.all => {?ownUserId, ...searchablePartnerIds},
        LibraryScopeMode.allPartners => {...searchablePartnerIds},
        LibraryScopeMode.custom => {
          ...selection.value.ownerIds.where((id) => id == ownUserId || searchablePartnerIds.contains(id)),
        },
      };
      if (!explicit.add(userId)) {
        explicit.remove(userId);
      }
      selection.value = LibraryScope.custom(explicit);
    }

    Future<void> apply() async {
      final navigator = Navigator.of(context);
      await ref.read(skylabLibraryScopeProvider.notifier).select(effective?.scope ?? selection.value);
      navigator.pop();
    }

    Future<void> reset() async {
      final navigator = Navigator.of(context);
      await ref.read(skylabLibraryScopeProvider.notifier).reset();
      navigator.pop();
    }

    final noteStyle = context.textTheme.bodySmall?.copyWith(color: context.colorScheme.onSurfaceVariant);

    return SafeArea(
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Padding(
            padding: const EdgeInsets.all(16.0),
            child: Text(context.t.skylab_search_libraries_title, style: context.textTheme.headlineSmall),
          ),
          Expanded(
            child: ListView(
              key: const Key('skylab_library_scope_list'),
              children: [
                Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 4),
                  child: Wrap(
                    spacing: 8,
                    runSpacing: 4,
                    children: [
                      ChoiceChip(
                        key: const Key('skylab_scope_all_libraries'),
                        label: Text(context.t.skylab_scope_all_libraries),
                        selected: selection.value.mode == LibraryScopeMode.all,
                        onSelected: (_) => selection.value = const LibraryScope.all(),
                      ),
                      ChoiceChip(
                        key: const Key('skylab_scope_all_partners'),
                        label: Text(context.t.skylab_scope_all_partners),
                        selected: selection.value.mode == LibraryScopeMode.allPartners,
                        onSelected: searchablePartnerIds.isEmpty
                            ? null
                            : (_) => selection.value = const LibraryScope.allPartners(),
                      ),
                    ],
                  ),
                ),
                if (currentUser != null)
                  CheckboxListTile(
                    key: const Key('skylab_scope_own_library'),
                    value: isChecked(currentUser.id, isOwn: true),
                    onChanged: (_) => toggle(currentUser.id),
                    secondary: currentUser.name.isEmpty ? null : UserCircleAvatar(user: currentUser, size: 36),
                    title: Text(context.t.skylab_scope_my_library),
                    subtitle: Text(_displayName(_asUser(currentUser))),
                  ),
                if (directory != null && partners.isEmpty)
                  Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                    child: Text(context.t.skylab_scope_no_partners, style: noteStyle),
                  ),
                for (final partner in partners)
                  CheckboxListTile(
                    key: Key('skylab_scope_partner_${partner.userId}'),
                    value: partner.searchable && isChecked(partner.userId, isOwn: false),
                    enabled: partner.searchable,
                    onChanged: partner.searchable ? (_) => toggle(partner.userId) : null,
                    secondary: partner.user.name.isEmpty
                        ? null
                        : UserCircleAvatar.fromUser(
                            user: partner.user,
                            size: 36,
                            opacity: partner.searchable ? 1 : 0.5,
                          ),
                    title: Text(_displayName(partner.user)),
                    subtitle: Text(partner.searchable ? partner.user.email : context.t.skylab_scope_not_searchable),
                  ),
                if (hasUnsearchablePartners)
                  Padding(
                    padding: const EdgeInsets.fromLTRB(16, 8, 16, 4),
                    child: Text(context.t.skylab_scope_not_searchable_help, style: noteStyle),
                  ),
                if (effective != null && effective.isRestricted && effective.canSearch)
                  Padding(
                    padding: const EdgeInsets.fromLTRB(16, 8, 16, 4),
                    child: Text(context.t.skylab_scope_smart_note, style: noteStyle),
                  ),
                if (effective != null && !effective.canSearch)
                  Padding(
                    padding: const EdgeInsets.fromLTRB(16, 8, 16, 4),
                    child: Text(
                      context.t.skylab_scope_select_one,
                      key: const Key('skylab_scope_select_one'),
                      style: context.textTheme.bodySmall?.copyWith(color: context.colorScheme.error),
                    ),
                  ),
              ],
            ),
          ),
          Padding(
            padding: const EdgeInsets.all(8.0),
            child: Row(
              mainAxisAlignment: MainAxisAlignment.end,
              children: [
                OutlinedButton(key: const Key('skylab_scope_reset'), onPressed: reset, child: Text(context.t.reset)),
                const SizedBox(width: 8),
                ElevatedButton(
                  key: const Key('skylab_scope_apply'),
                  onPressed: canApply ? apply : null,
                  child: Text(context.t.search_filter_apply),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

User _asUser(UserDto dto) => User(
  id: dto.id,
  name: dto.name,
  email: dto.email,
  profileChangedAt: dto.profileChangedAt,
  hasProfileImage: dto.hasProfileImage,
  avatarColor: dto.avatarColor,
);
