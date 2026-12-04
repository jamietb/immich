// SL-001 / SL-002 – choosing libraries.
//
// One sheet for every place a set of libraries is chosen: the whole app, the
// search screen alone, or a smart collection. Built from the same pieces as the
// other search filters so it looks and behaves like them.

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

/// A short description of [scope] for chips, buttons and banners.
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

/// The names of the libraries in [ownerIds], for messages about them.
String libraryNames(BuildContext context, Iterable<String> ownerIds, {required LibraryDirectory? directory}) {
  final names = [
    for (final id in ownerIds)
      if (directory?.partner(id) case final partner?) _displayName(partner.user),
  ];
  final unnamed = ownerIds.length - names.length;
  return [...names, if (unnamed > 0) context.t.skylab_scope_library_count(count: unnamed)].join(', ');
}

String _displayName(User user) => user.name.trim().isNotEmpty ? user.name : user.email;

/// What the user chose in the sheet.
@immutable
class LibraryScopeChoice {
  /// The chosen libraries, or null for "same as the rest of the app".
  final LibraryScope? scope;

  const LibraryScopeChoice(this.scope);

  bool get followsGlobal => scope == null;
}

/// Opens the sheet for choosing libraries and returns the choice, or null when
/// it was dismissed.
///
/// With [offerFollowGlobal] the sheet also offers "same as the rest of the app";
/// [followsGlobal] says whether that is the current state.
Future<LibraryScopeChoice?> showLibraryScopeSheet(
  BuildContext context, {
  required String title,
  required LibraryScope initial,
  bool offerFollowGlobal = false,
  bool followsGlobal = false,
}) => showFilterBottomSheet<LibraryScopeChoice?>(
  context: context,
  isScrollControlled: true,
  child: FractionallySizedBox(
    heightFactor: 0.8,
    child: LibraryScopeSheet(
      title: title,
      initial: initial,
      offerFollowGlobal: offerFollowGlobal,
      followsGlobal: followsGlobal,
    ),
  ),
);

/// Lets the user choose the libraries the whole app shows.
Future<void> chooseAppLibraries(BuildContext context, WidgetRef ref) async {
  final choice = await showLibraryScopeSheet(
    context,
    title: context.t.skylab_scope_app_title,
    initial: ref.read(skylabLibraryPrefsProvider).prefs.global,
  );
  if (choice?.scope case final scope?) {
    await ref.read(skylabLibraryPrefsProvider.notifier).setGlobal(scope);
  }
}

/// Lets the user choose the libraries the search screen covers, or return it to
/// following the app-wide choice. While a saved search is being edited the
/// choice belongs to that saved search and nothing is stored.
Future<void> chooseSearchLibraries(BuildContext context, WidgetRef ref) async {
  final prefs = ref.read(skylabLibraryPrefsProvider).prefs;
  final edited = ref.read(skylabEditedSearchScopeProvider);
  final choice = await showLibraryScopeSheet(
    context,
    title: context.t.skylab_search_libraries_title,
    initial: searchScopeOf(prefs, edited),
    offerFollowGlobal: true,
    followsGlobal: edited == null ? prefs.searchOverride == null : edited.fixed == null,
  );
  if (choice == null) {
    return;
  }
  if (edited != null) {
    ref.read(skylabEditedSearchScopeProvider.notifier).state = EditedSearchScope(choice.scope);
  } else {
    await ref.read(skylabLibraryPrefsProvider.notifier).setSearchOverride(choice.scope);
  }
}

/// The first chip in the search filter row. Shows the libraries the search covers.
class LibraryScopeChip extends ConsumerWidget {
  const LibraryScopeChip({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final scope = searchScopeOf(
      ref.watch(skylabLibraryPrefsProvider.select((state) => state.prefs)),
      ref.watch(skylabEditedSearchScopeProvider),
    );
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
        onTap: () => unawaited(chooseSearchLibraries(context, ref)),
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

/// The app bar button of the main timeline. A dot marks a restricted choice, so
/// the state is visible without taking room.
class AppLibraryScopeButton extends ConsumerWidget {
  const AppLibraryScopeButton({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final scope = ref.watch(skylabLibraryPrefsProvider.select((state) => state.prefs.global));
    // "All libraries" needs no names, so the partner list is not watched for it: the button sits
    // on the timeline and should not rebuild when that list changes for an unrestricted app.
    final directory = scope.isAll ? null : ref.watch(skylabLibraryDirectoryProvider);
    final ownUserId = ref.watch(currentUserProvider.select((user) => user?.id));
    final label = context.t.skylab_scope_app_button(
      libraries: libraryScopeLabel(context, scope, ownUserId: ownUserId, directory: directory),
    );

    return IconButton(
      key: const Key('skylab_app_scope_button'),
      tooltip: label,
      onPressed: () => unawaited(chooseAppLibraries(context, ref)),
      icon: Badge(
        isLabelVisible: !scope.isAll,
        smallSize: 10,
        backgroundColor: context.colorScheme.primary,
        child: Icon(
          scope.isAll ? Icons.photo_library_outlined : Icons.photo_library_rounded,
          color: scope.isAll ? null : context.colorScheme.primary,
          semanticLabel: label,
        ),
      ),
    );
  }
}

class LibraryScopeSheet extends HookConsumerWidget {
  final String title;
  final LibraryScope initial;
  final bool offerFollowGlobal;
  final bool followsGlobal;

  const LibraryScopeSheet({
    super.key,
    required this.title,
    required this.initial,
    this.offerFollowGlobal = false,
    this.followsGlobal = false,
  });

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final currentUser = ref.watch(currentUserProvider);
    final directory = ref.watch(skylabLibraryDirectoryProvider);
    final appScope = ref.watch(skylabLibraryPrefsProvider.select((state) => state.prefs.global));
    final selection = useState(initial);
    final following = useState(offerFollowGlobal && followsGlobal);

    // Ask the server for the current partner list once, so a share that was
    // added or revoked moments ago is reflected here.
    useEffect(() {
      unawaited(Future.microtask(() => ref.read(skylabLibraryDirectoryProvider.notifier).refresh()));
      return null;
    }, const []);

    final ownUserId = currentUser?.id;
    final partners = directory?.partners ?? const <PartnerLibrary>[];
    final timelinePartnerIds = directory?.searchablePartnerIds ?? const <String>{};
    final allPartnerIds = directory?.partnerIds ?? const <String>{};
    final hasHiddenPartners = partners.any((partner) => !partner.inTimeline);
    // While following the app, the boxes show what the app-wide choice covers.
    final shown = following.value ? appScope : selection.value;

    // What the current selection covers right now, with stale IDs ignored.
    final effective = ownUserId == null ? null : resolveLibraryScope(shown, ownUserId: ownUserId, directory: directory);
    final canApply = following.value || (effective != null && effective.canSearch);

    bool isChecked(PartnerLibrary? partner) => switch (shown.mode) {
      LibraryScopeMode.all => partner == null || partner.inTimeline,
      LibraryScopeMode.allPartners => partner != null && partner.inTimeline,
      LibraryScopeMode.custom => shown.ownerIds.contains(partner?.userId ?? ownUserId),
    };

    void choose(LibraryScope scope) {
      following.value = false;
      selection.value = scope;
    }

    void toggle(String userId) {
      // Ticking a single box always produces an explicit list of libraries.
      final explicit = switch (shown.mode) {
        LibraryScopeMode.all => {?ownUserId, ...timelinePartnerIds},
        LibraryScopeMode.allPartners => {...timelinePartnerIds},
        LibraryScopeMode.custom => {...shown.ownerIds.where((id) => id == ownUserId || allPartnerIds.contains(id))},
      };
      if (!explicit.add(userId)) {
        explicit.remove(userId);
      }
      choose(LibraryScope.custom(explicit));
    }

    void apply() =>
        Navigator.of(context).pop(LibraryScopeChoice(following.value ? null : (effective?.scope ?? selection.value)));

    // Back to the default: the rest of the app where that is offered, otherwise everything.
    void reset() => Navigator.of(context).pop(LibraryScopeChoice(offerFollowGlobal ? null : const LibraryScope.all()));

    final noteStyle = context.textTheme.bodySmall?.copyWith(color: context.colorScheme.onSurfaceVariant);
    final isOnlyOwn =
        !following.value &&
        shown.mode == LibraryScopeMode.custom &&
        shown.ownerIds.length == 1 &&
        shown.ownerIds.contains(ownUserId);

    return SafeArea(
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Padding(
            padding: const EdgeInsets.all(16.0),
            child: Text(title, style: context.textTheme.headlineSmall),
          ),
          Expanded(
            child: ListView(
              key: const Key('skylab_library_scope_list'),
              children: [
                if (offerFollowGlobal)
                  SwitchListTile.adaptive(
                    key: const Key('skylab_scope_follow_app'),
                    value: following.value,
                    onChanged: (value) => following.value = value,
                    title: Text(context.t.skylab_scope_follow_app),
                    subtitle: Text(
                      context.t.skylab_scope_follow_app_now(
                        libraries: libraryScopeLabel(context, appScope, ownUserId: ownUserId, directory: directory),
                      ),
                    ),
                  ),
                Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 4),
                  child: Wrap(
                    spacing: 8,
                    runSpacing: 4,
                    children: [
                      ChoiceChip(
                        key: const Key('skylab_scope_all_libraries'),
                        label: Text(context.t.skylab_scope_all_libraries),
                        selected: !following.value && shown.mode == LibraryScopeMode.all,
                        onSelected: (_) => choose(const LibraryScope.all()),
                      ),
                      if (ownUserId != null)
                        ChoiceChip(
                          key: const Key('skylab_scope_only_own'),
                          label: Text(context.t.skylab_scope_my_library),
                          selected: isOnlyOwn,
                          onSelected: (_) => choose(LibraryScope.custom({ownUserId})),
                        ),
                      ChoiceChip(
                        key: const Key('skylab_scope_all_partners'),
                        label: Text(context.t.skylab_scope_all_partners),
                        selected: !following.value && shown.mode == LibraryScopeMode.allPartners,
                        onSelected: timelinePartnerIds.isEmpty ? null : (_) => choose(const LibraryScope.allPartners()),
                      ),
                    ],
                  ),
                ),
                if (currentUser != null)
                  CheckboxListTile(
                    key: const Key('skylab_scope_own_library'),
                    value: isChecked(null),
                    onChanged: (_) => toggle(currentUser.id),
                    secondary: currentUser.name.isEmpty ? null : UserCircleAvatar(user: currentUser, size: 36),
                    title: Text(context.t.skylab_scope_my_library),
                    subtitle: Text(_displayName(_asUser(currentUser))),
                  ),
                if (directory != null && partners.isEmpty)
                  Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                    child: Text(context.t.skylab_scope_no_partner_shares, style: noteStyle),
                  ),
                for (final partner in partners)
                  CheckboxListTile(
                    key: Key('skylab_scope_partner_${partner.userId}'),
                    value: isChecked(partner),
                    onChanged: (_) => toggle(partner.userId),
                    secondary: partner.user.name.isEmpty
                        ? null
                        : UserCircleAvatar.fromUser(user: partner.user, size: 36),
                    title: Text(_displayName(partner.user)),
                    subtitle: Text(partner.inTimeline ? partner.user.email : context.t.skylab_scope_not_searchable),
                  ),
                if (hasHiddenPartners)
                  Padding(
                    padding: const EdgeInsets.fromLTRB(16, 8, 16, 4),
                    child: Text(context.t.skylab_scope_not_searchable_help, style: noteStyle),
                  ),
                if (effective != null && effective.isRestricted && effective.canSearch)
                  Padding(
                    padding: const EdgeInsets.fromLTRB(16, 8, 16, 4),
                    child: Text(context.t.skylab_scope_smart_note, style: noteStyle),
                  ),
                if (!following.value && effective != null && !effective.canSearch)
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
