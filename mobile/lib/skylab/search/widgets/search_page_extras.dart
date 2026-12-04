// SL-003 / SL-004 – what the fork adds to the search screen besides the
// library chip: the Advanced chip, the row of active advanced filters, saving
// the search as a smart collection, and editing a smart collection's search.
//
// Upstream's search page gets one widget for the chip row and one sliver under
// it; everything else lives here.

import 'dart:async';

import 'package:auto_route/auto_route.dart';
import 'package:flutter/material.dart';
import 'package:flutter_hooks/flutter_hooks.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/presentation/pages/search/paginated_search.provider.dart';
import 'package:immich_mobile/routing/router.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_entry_points.dart';
import 'package:immich_mobile/skylab/collections/smart_collections.provider.dart';
import 'package:immich_mobile/skylab/collections/widgets/save_search_dialog.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/widgets/library_scope_picker.dart';
import 'package:immich_mobile/skylab/search/search_session.provider.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/skylab/search/widgets/active_filter_chips.dart';
import 'package:immich_mobile/skylab/search/widgets/advanced_filter_sheet.dart';
import 'package:immich_mobile/widgets/common/immich_toast.dart';
import 'package:immich_mobile/widgets/search/search_filter/search_filter_chip.dart';

/// The chip that opens the advanced filters. It is highlighted, with the number
/// of filters, while any is set.
class AdvancedSearchChip extends ConsumerWidget {
  /// Whether the current search is ranked by the server (smart search).
  final bool ranked;

  const AdvancedSearchChip({super.key, required this.ranked});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final extras = ref.watch(skylabSearchExtrasProvider);
    final count = extras.criteria.activeCount + (extras.sort == SearchSort.automatic ? 0 : 1);

    Future<void> open() async {
      final result = await showAdvancedFilterSheet(
        context,
        criteria: extras.criteria,
        sort: extras.sort,
        ranked: ranked,
      );
      if (result != null) {
        ref.read(skylabSearchExtrasProvider.notifier).set(criteria: result.criteria, sort: result.sort);
      }
    }

    return Semantics(
      button: true,
      excludeSemantics: true,
      label: count == 0 ? context.t.skylab_search_advanced : context.t.skylab_search_advanced_count(count: count),
      child: SearchFilterChip(
        key: const Key('skylab_advanced_chip'),
        icon: Icons.tune_rounded,
        label: context.t.skylab_search_advanced,
        onTap: () => unawaited(open()),
        currentFilter: count == 0
            ? null
            : Text(context.t.skylab_search_advanced_count(count: count), style: context.textTheme.labelLarge),
      ),
    );
  }
}

/// Loads [collection] into the search screen so its search can be changed there,
/// with the results as a live preview. Nothing is saved until "Save changes".
void editCollectionOnSearchScreen(BuildContext context, SmartCollection collection) {
  final container = ProviderScope.containerOf(context, listen: false);
  final router = context.router;

  container
      .read(skylabSearchExtrasProvider.notifier)
      .edit(collectionId: collection.id, criteria: collection.query.advanced, sort: collection.query.sort);
  container.read(skylabEditedSearchScopeProvider.notifier).state = EditedSearchScope(collection.libraries.fixedScope);
  container.read(searchPreFilterProvider.notifier).setFilter(collection.query.base);

  // The collection screens were pushed on top of the tabs; the search screen is one of the tabs.
  Navigator.of(context).popUntil((route) => route.settings is Page);
  unawaited(router.navigate(const SearchRoute()));
}

/// Takes the user to the search screen to build a search, which "Save search" then keeps.
void newCollectionOnSearchScreen(BuildContext context) {
  final container = ProviderScope.containerOf(context, listen: false);
  final router = context.router;
  final message = context.t.skylab_search_new_collection_hint;

  container.read(skylabSearchExtrasProvider.notifier).clear();
  container.read(skylabEditedSearchScopeProvider.notifier).state = null;
  container.read(searchPreFilterProvider.notifier).clear();
  ImmichToast.show(context: context, msg: message, durationInSecond: 5);

  Navigator.of(context).popUntil((route) => route.settings is Page);
  unawaited(router.navigate(const SearchRoute()));
}

/// The sliver under the filter chips: what is being edited, the active advanced
/// filters, what the search found, and the Save action.
class SearchExtrasBar extends HookConsumerWidget {
  /// Upstream's own filter, as the search screen holds it.
  final SearchFilter filter;

  const SearchExtrasBar({super.key, required this.filter});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final extras = ref.watch(skylabSearchExtrasProvider);
    final editing = extras.editingCollectionId == null
        ? null
        : ref.watch(smartCollectionProvider(extras.editingCollectionId!));
    final hasSearch = !filter.isEmpty || !extras.criteria.isEmpty;
    final container = ProviderScope.containerOf(context, listen: false);

    useEffect(() {
      // A saved search that consists of advanced filters only leaves upstream's filter empty,
      // so upstream's code does not start it. Start it here.
      unawaited(
        Future.microtask(() {
          if (!filter.isEmpty || container.read(skylabSearchExtrasProvider).criteria.isEmpty) {
            return;
          }
          final search = container.read(paginatedSearchProvider);
          if (search.assets.isEmpty && !search.isLoading && search.skylab.lastStop == null) {
            unawaited(container.read(paginatedSearchProvider.notifier).search(filter));
          }
        }),
      );
      // The search screen starts afresh every time it is opened; so do its extras.
      return () => unawaited(
        Future.microtask(() {
          try {
            container.read(skylabSearchExtrasProvider.notifier).clear();
            container.read(skylabEditedSearchScopeProvider.notifier).state = null;
          } on StateError {
            // The whole app is being torn down: there is nothing left to reset.
          }
        }),
      );
    }, const []);

    Future<void> save() async {
      final prefs = ref.read(skylabLibraryPrefsProvider).prefs;
      final edited = ref.read(skylabEditedSearchScopeProvider);
      final saved = await showSaveSearchDialog(
        context,
        query: SkylabQuery(base: filter, advanced: extras.criteria, sort: extras.sort),
        searchScope: searchScopeOf(prefs, edited),
        searchScopeIsOwnChoice: edited == null ? prefs.searchOverride != null : edited.fixed != null,
        editing: editing,
      );
      if (saved == null || !context.mounted) {
        return;
      }
      if (editing != null) {
        // Back to the collection, which now shows the changed search.
        ref.read(skylabSearchExtrasProvider.notifier).stopEditing();
        ref.read(skylabEditedSearchScopeProvider.notifier).state = null;
        await openSmartCollection(context, saved.id);
      } else {
        ImmichToast.show(
          context: context,
          msg: context.t.skylab_search_saved(name: saved.name),
          toastType: ToastType.success,
        );
      }
    }

    void stopEditing() {
      ref.read(skylabSearchExtrasProvider.notifier).stopEditing();
      ref.read(skylabEditedSearchScopeProvider.notifier).state = null;
    }

    return SliverToBoxAdapter(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          if (extras.editingCollectionId != null)
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 4, 8, 0),
              child: Row(
                children: [
                  Icon(Icons.auto_awesome_outlined, size: 18, color: context.colorScheme.primary),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      context.t.skylab_search_editing(name: editing?.name ?? ''),
                      key: const Key('skylab_search_editing'),
                      style: context.textTheme.bodyMedium?.copyWith(fontWeight: FontWeight.w600),
                    ),
                  ),
                  TextButton(
                    key: const Key('skylab_search_stop_editing'),
                    onPressed: stopEditing,
                    child: Text(context.t.skylab_search_stop_editing),
                  ),
                ],
              ),
            ),
          ActiveFilterChips(
            criteria: extras.criteria,
            sort: extras.sort,
            onChanged: (criteria) => ref.read(skylabSearchExtrasProvider.notifier).setCriteria(criteria),
            onSortCleared: () => ref.read(skylabSearchExtrasProvider.notifier).setSort(SearchSort.automatic),
          ),
          if (hasSearch)
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 0, 8, 0),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.center,
                children: [
                  const Expanded(child: _SearchNotes()),
                  TextButton.icon(
                    key: const Key('skylab_search_save'),
                    onPressed: () => unawaited(save()),
                    icon: Icon(editing != null ? Icons.save_outlined : Icons.bookmark_add_outlined, size: 18),
                    label: Text(editing != null ? context.t.skylab_search_save_changes : context.t.skylab_search_save),
                  ),
                ],
              ),
            ),
        ],
      ),
    );
  }
}

/// What the search found, beyond the results themselves. Only built while there
/// is a search, because looking at the results is what starts the search machinery.
class _SearchNotes extends ConsumerWidget {
  const _SearchNotes();

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final status = ref.watch(paginatedSearchProvider.select((state) => state.skylab));
    final isLoading = ref.watch(paginatedSearchProvider.select((state) => state.isLoading));
    final directory = ref.watch(skylabLibraryDirectoryProvider);
    final muted = context.textTheme.bodySmall?.copyWith(color: context.colorScheme.onSurfaceVariant);
    final notes = <String>[
      if (!isLoading && status.total != null) context.t.skylab_search_total(count: status.total!),
      if (status.sortedOnDevice && !status.isComplete) context.t.skylab_search_sorted_found_only,
      if (status.sortUnavailable) context.t.skylab_search_sort_unavailable,
      if (status.uncoveredOwnerIds.isNotEmpty)
        context.t.skylab_search_uncovered(
          libraries: libraryNames(context, status.uncoveredOwnerIds, directory: directory),
        ),
    ];

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        for (final (index, note) in notes.indexed) Text(note, key: Key('skylab_search_note_$index'), style: muted),
      ],
    );
  }
}
