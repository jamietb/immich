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
import 'package:immich_mobile/skylab/partner_search/widgets/scoped_search_status.dart';
import 'package:immich_mobile/skylab/relevance/relevance_labels.dart';
import 'package:immich_mobile/skylab/relevance/widgets/search_diagnostics.page.dart';
import 'package:immich_mobile/skylab/search/advanced_filter_labels.dart';
import 'package:immich_mobile/skylab/search/search.providers.dart';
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

    return Semantics(
      button: true,
      excludeSemantics: true,
      label: count == 0 ? context.t.skylab_search_advanced : context.t.skylab_search_advanced_count(count: count),
      child: SearchFilterChip(
        key: const Key('skylab_advanced_chip'),
        icon: Icons.tune_rounded,
        label: context.t.skylab_search_advanced,
        onTap: () => unawaited(editSearchScreenFilters(context, ranked: ranked)),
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

  container.read(skylabSearchExtrasProvider.notifier).edit(collectionId: collection.id, query: collection.query);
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
    // The app's albums are only looked at when the search names one: a simple search needs none of this.
    final albums = extras.criteria.organisation.albumIds.isEmpty ? null : ref.watch(skylabAlbumsProvider).valueOrNull;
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
        query: extras.queryFor(filter),
        searchScope: searchScopeOf(prefs, edited),
        searchScopeIsOwnChoice: edited == null ? prefs.searchOverride != null : edited.fixed != null,
        editing: editing,
      );
      if (saved == null || !context.mounted) {
        return;
      }
      if (editing != null) {
        // Back to a collection: the edited one, which now shows the changed search, or the
        // new one that was saved beside it. Either way the editing is over.
        ref.read(skylabSearchExtrasProvider.notifier).stopEditing();
        ref.read(skylabEditedSearchScopeProvider.notifier).state = null;
        if (saved.id != editing.id) {
          ImmichToast.show(
            context: context,
            msg: context.t.skylab_search_saved(name: saved.name),
            toastType: ToastType.success,
          );
        }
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
            albums: albums,
            onChanged: (criteria) => ref.read(skylabSearchExtrasProvider.notifier).setCriteria(criteria),
            onSortCleared: () => ref.read(skylabSearchExtrasProvider.notifier).setSort(SearchSort.automatic),
            // Where a ranked search ends is part of what it is: always on show, one tap from changing it.
            relevanceLabel: !filter.isRanked
                ? null
                : extras.relevance == null
                // A search saved before there were settings, being edited: said in a chip's length.
                ? context.t.skylab_rel_legacy
                : describeRelevance(context, extras.relevance),
            onRelevanceTap: () => unawaited(editSearchScreenFilters(context, ranked: filter.isRanked)),
            excludedCount: extras.excluded.length,
            onExcludedRestored: () => ref.read(skylabSearchExtrasProvider.notifier).restoreExcluded(),
          ),
          if (hasSearch)
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 0, 8, 0),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.center,
                children: [
                  Expanded(
                    child: _SearchNotes(
                      ranked: filter.isRanked,
                      text: filter.context,
                      byPicture: (filter.assetId ?? '').isNotEmpty && (filter.context ?? '').isEmpty,
                    ),
                  ),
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
///
/// Each note has a key of its own: `skylab_search_note_total`, `…_relevance`,
/// `…_relevance_partial`, `…_diagnostics`, `…_excluded` (with the button `…_excluded_restore`), `…_sorted`,
/// `…_sort_unavailable`, `…_uncovered`, `…_album_unavailable` (with the button
/// `…_album_unavailable_action`) and `…_album_members`.
class _SearchNotes extends ConsumerWidget {
  /// Whether the search is ranked by the server (smart search).
  final bool ranked;

  /// What is searched for, for the diagnostics, where it only appears when asked for.
  final String? text;
  final bool byPicture;

  const _SearchNotes({required this.ranked, this.text, this.byPicture = false});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final t = context.t;
    final status = ref.watch(paginatedSearchProvider.select((state) => state.skylab));
    final isLoading = ref.watch(paginatedSearchProvider.select((state) => state.isLoading));
    final hasResults = ref.watch(paginatedSearchProvider.select((state) => state.assets.isNotEmpty));
    final directory = ref.watch(skylabLibraryDirectoryProvider);
    final organisation = ref.watch(skylabSearchExtrasProvider.select((extras) => extras.criteria.organisation));
    final muted = context.textTheme.bodySmall?.copyWith(color: context.colorScheme.onSurfaceVariant);

    // Albums the search names that are gone, under the names the search knows them by.
    final gone = unavailableAlbumsOf(organisation, status.unavailableAlbumIds);
    final notCovered = status.albumAssetsNotCovered;

    Widget note(String id, String text, {TextStyle? style}) =>
        Text(text, key: Key('skylab_search_note_$id'), style: style ?? muted);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        if (!isLoading && status.total != null) note('total', t.skylab_search_total(count: status.total!)),
        if (!isLoading)
          if (relevanceSummary(context, status) case final summary?) note('relevance', summary),
        // A server that shows a search only part of a large library: said once, plainly.
        if (!isLoading && status.relevance?.reachesFarSide == false)
          note('relevance_partial', t.skylab_rel_partial_ranking),
        // How this search was carried out, for looking into one that did not do what was expected.
        if (!isLoading && status.relevance != null)
          TextButton(
            key: const Key('skylab_search_note_diagnostics'),
            style: TextButton.styleFrom(padding: EdgeInsets.zero, alignment: AlignmentDirectional.centerStart),
            onPressed: () => unawaited(openSearchDiagnostics(context, text: text, byPicture: byPicture)),
            child: Text(t.skylab_diag_title),
          ),
        if (sortedCoverageNote(context, status) case final coverage?) note('sorted', coverage),
        // Back to the ranking itself, without opening the filters.
        if (!isLoading && status.relevance != null && status.sortedOnDevice)
          TextButton(
            key: const Key('skylab_search_note_relevance_order'),
            style: TextButton.styleFrom(padding: EdgeInsets.zero, alignment: AlignmentDirectional.centerStart),
            onPressed: () => ref.read(skylabSearchExtrasProvider.notifier).setSort(SearchSort.automatic),
            child: Text(t.skylab_rel_restore_order),
          ),
        // With nothing found there is nothing that could be in the wrong order.
        if (status.sortUnavailable && hasResults) note('sort_unavailable', t.skylab_search_sort_unavailable),
        if (status.uncoveredOwnerIds.isNotEmpty)
          note(
            'uncovered',
            t.skylab_search_uncovered(libraries: libraryNames(context, status.uncoveredOwnerIds, directory: directory)),
          ),
        if (gone.isNotEmpty) ...[
          Semantics(
            liveRegion: true,
            child: note(
              'album_unavailable',
              t.skylab_search_note_album_unavailable(count: gone.length, albums: albumNamesForMessage(context, gone)),
              style: muted?.copyWith(color: context.colorScheme.error),
            ),
          ),
          // The way to take the album out of the search, or to choose another.
          TextButton(
            key: const Key('skylab_search_note_album_unavailable_action'),
            // In line with the notes; the button keeps its full height to be easy to hit.
            style: TextButton.styleFrom(padding: EdgeInsets.zero, alignment: AlignmentDirectional.centerStart),
            onPressed: () => unawaited(editSearchScreenFilters(context, ranked: ranked)),
            child: Text(t.skylab_adv_title),
          ),
        ],
        if (notCovered > 0)
          note(
            'album_members',
            organisation.albumsAny.length > 1
                ? t.skylab_search_note_album_members_many(count: notCovered)
                : t.skylab_search_note_album_members(count: notCovered),
          ),
      ],
    );
  }
}
