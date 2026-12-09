// SL-003 / SL-004 – what the search screen holds besides upstream's own filter,
// and the executor every search in the app runs through.

import 'package:flutter/foundation.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/providers/infrastructure/search.provider.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/search.providers.dart';
import 'package:immich_mobile/skylab/search/search_executor.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

final skylabSearchExecutorProvider = Provider<SkylabSearchExecutor>(
  (ref) => SkylabSearchExecutor(
    server: ref.watch(skylabScopedSearchServiceProvider),
    local: ref.watch(skylabLocalSearchProvider),
    // Read when a search names an album, not before: most searches never need it.
    inAlbums: (albumIds) =>
        (filter, page, {size}) =>
            ref.read(searchApiRepositoryProvider).search(filter, page, size: size, albumIds: albumIds),
  ),
);

/// The advanced conditions and sort order of the search screen, and whether the
/// screen is being used to edit a smart collection.
@immutable
class SearchScreenExtras {
  final AdvancedCriteria criteria;
  final SearchSort sort;

  /// The smart collection whose definition is being edited, if any. While set,
  /// the search screen offers "Save changes" instead of "Save search".
  final String? editingCollectionId;

  const SearchScreenExtras({
    this.criteria = AdvancedCriteria.none,
    this.sort = SearchSort.automatic,
    this.editingCollectionId,
  });

  bool get isEmpty => criteria.isEmpty && sort == SearchSort.automatic;

  @override
  bool operator ==(Object other) =>
      other is SearchScreenExtras &&
      other.criteria == criteria &&
      other.sort == sort &&
      other.editingCollectionId == editingCollectionId;

  @override
  int get hashCode => Object.hash(criteria, sort, editingCollectionId);
}

final skylabSearchExtrasProvider = NotifierProvider<SearchExtrasNotifier, SearchScreenExtras>(SearchExtrasNotifier.new);

class SearchExtrasNotifier extends Notifier<SearchScreenExtras> {
  @override
  SearchScreenExtras build() {
    // A different account starts with a clean search screen.
    ref.watch(currentUserProvider.select((user) => user?.id));
    return const SearchScreenExtras();
  }

  void setCriteria(AdvancedCriteria criteria) =>
      state = SearchScreenExtras(criteria: criteria, sort: state.sort, editingCollectionId: state.editingCollectionId);

  void setSort(SearchSort sort) =>
      state = SearchScreenExtras(criteria: state.criteria, sort: sort, editingCollectionId: state.editingCollectionId);

  void set({required AdvancedCriteria criteria, required SearchSort sort}) =>
      state = SearchScreenExtras(criteria: criteria, sort: sort, editingCollectionId: state.editingCollectionId);

  /// Loads a smart collection's conditions for editing on the search screen.
  void edit({required String collectionId, required AdvancedCriteria criteria, required SearchSort sort}) =>
      state = SearchScreenExtras(criteria: criteria, sort: sort, editingCollectionId: collectionId);

  /// Leaves editing mode and keeps the conditions on screen.
  void stopEditing() => state = SearchScreenExtras(criteria: state.criteria, sort: state.sort);

  void clear() => state = const SearchScreenExtras();
}
