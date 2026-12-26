// SL-003 / SL-004 / SL-005 – what the search screen holds besides upstream's own filter,
// and the executor every search in the app runs through.

import 'dart:async';

import 'package:collection/collection.dart';
import 'package:flutter/foundation.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/providers/api.provider.dart';
import 'package:immich_mobile/providers/infrastructure/search.provider.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/perf/perf_monitor.dart';
import 'package:immich_mobile/skylab/relevance/ranked_request.dart';
import 'package:immich_mobile/skylab/relevance/ranked_search.service.dart';
import 'package:immich_mobile/skylab/relevance/relevance_default.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/search.providers.dart';
import 'package:immich_mobile/skylab/search/search_executor.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

/// Reads the server's ranking for searches that have a relevance setting. What it has read
/// is kept for a few minutes, for one account: another account gets another one.
///
/// Without it (null) every ranked search is read as before SL-005, by pages and without a
/// cut: that is the path searches saved before SL-005 still take, and tests of it say so here.
final skylabRankedSearchServiceProvider = Provider<RankedSearchService?>((ref) {
  ref.watch(skylabAccountKeyProvider);
  final server = SmartSearchV4Api(ref.watch(apiServiceProvider).apiClient);
  final service = RankedSearchService(server.fetch, count: server.count);
  // SL-006: results read for a search are let go on a memory warning, and with the service.
  PerfMonitor.instance.onMemoryShort.add(service.releaseResults);
  // And once they are older than a search may be answered from again (they used to stay until
  // the next search).
  final expiry = Timer.periodic(const Duration(minutes: 1), (_) => service.releaseExpired());
  ref.onDispose(() {
    expiry.cancel();
    PerfMonitor.instance.onMemoryShort.remove(service.releaseResults);
    service.forget();
  });
  return service;
});

final skylabSearchExecutorProvider = Provider<SkylabSearchExecutor>(
  (ref) => SkylabSearchExecutor(
    server: ref.watch(skylabScopedSearchServiceProvider),
    local: ref.watch(skylabLocalSearchProvider),
    // Read when a search names an album, not before: most searches never need it.
    inAlbums: (albumIds) =>
        (filter, page, {size}) =>
            ref.read(searchApiRepositoryProvider).search(filter, page, size: size, albumIds: albumIds),
    ranked: ref.watch(skylabRankedSearchServiceProvider),
    account: () => ref.read(skylabAccountKeyProvider) ?? '',
  ),
);

/// The advanced conditions, the order and the relevance setting of the search screen, and
/// whether the screen is being used to edit a smart collection.
@immutable
class SearchScreenExtras {
  final AdvancedCriteria criteria;
  final SearchSort sort;

  /// The order among results [sort] leaves equal. Null: the usual one.
  final SearchSort? thenBy;

  /// Where the results of a ranked search end. A new search starts with the person's default
  /// (see [SearchExtrasNotifier]). Null is "nowhere": a search that was saved before there
  /// were such settings, loaded for editing, and nothing else.
  final RelevanceSettings? relevance;

  /// Assets taken out of the results by hand.
  final Set<String> excluded;

  /// The smart collection whose definition is being edited, if any. While set,
  /// the search screen offers "Save changes" instead of "Save search".
  final String? editingCollectionId;

  const SearchScreenExtras({
    this.criteria = AdvancedCriteria.none,
    this.sort = SearchSort.automatic,
    this.thenBy,
    this.relevance = RelevanceSettings.standard,
    this.excluded = const {},
    this.editingCollectionId,
  });

  bool get isEmpty => criteria.isEmpty && sort == SearchSort.automatic && excluded.isEmpty;

  /// Whether [other] asks for the same results in the same order: everything but which saved
  /// search is being edited.
  bool sameSearchAs(SearchScreenExtras other) =>
      other.criteria == criteria &&
      other.sort == sort &&
      other.thenBy == thenBy &&
      other.relevance == relevance &&
      const SetEquality<String>().equals(other.excluded, excluded);

  /// The whole search: upstream's [base] filter with everything the screen holds besides.
  SkylabQuery queryFor(SearchFilter base) => SkylabQuery(
    base: base,
    advanced: criteria,
    sort: sort,
    thenBy: sort == SearchSort.automatic ? null : thenBy,
    relevance: relevance,
    excluded: excluded,
  );

  SearchScreenExtras copyWith({
    AdvancedCriteria? criteria,
    SearchSort? sort,
    SearchSort? Function()? thenBy,
    RelevanceSettings? Function()? relevance,
    Set<String>? excluded,
    String? Function()? editingCollectionId,
  }) => SearchScreenExtras(
    criteria: criteria ?? this.criteria,
    sort: sort ?? this.sort,
    thenBy: thenBy == null ? this.thenBy : thenBy(),
    relevance: relevance == null ? this.relevance : relevance(),
    excluded: excluded ?? this.excluded,
    editingCollectionId: editingCollectionId == null ? this.editingCollectionId : editingCollectionId(),
  );

  @override
  bool operator ==(Object other) =>
      other is SearchScreenExtras &&
      other.criteria == criteria &&
      other.sort == sort &&
      other.thenBy == thenBy &&
      other.relevance == relevance &&
      const SetEquality<String>().equals(other.excluded, excluded) &&
      other.editingCollectionId == editingCollectionId;

  @override
  int get hashCode =>
      Object.hash(criteria, sort, thenBy, relevance, const SetEquality<String>().hash(excluded), editingCollectionId);
}

final skylabSearchExtrasProvider = NotifierProvider<SearchExtrasNotifier, SearchScreenExtras>(SearchExtrasNotifier.new);

class SearchExtrasNotifier extends Notifier<SearchScreenExtras> {
  SearchScreenExtras _fresh() => SearchScreenExtras(relevance: ref.read(skylabRelevanceDefaultProvider));

  @override
  SearchScreenExtras build() {
    // A different account starts with a clean search screen.
    ref.watch(currentUserProvider.select((user) => user?.id));
    // The person's default is read from a file and can arrive after the screen is up, and it
    // can be changed from the filter sheet. A search that still has the old default follows;
    // one whose setting was chosen, or that belongs to a saved search, does not.
    ref.listen(skylabRelevanceDefaultProvider, (previous, next) {
      if (state.editingCollectionId == null && state.relevance == previous) {
        state = state.copyWith(relevance: () => next);
      }
    });
    return _fresh();
  }

  void setCriteria(AdvancedCriteria criteria) => state = state.copyWith(criteria: criteria);

  void setSort(SearchSort sort) =>
      state = state.copyWith(sort: sort, thenBy: sort == SearchSort.automatic ? () => null : null);

  void set({
    required AdvancedCriteria criteria,
    required SearchSort sort,
    SearchSort? thenBy,
    RelevanceSettings? Function()? relevance,
  }) => state = state.copyWith(criteria: criteria, sort: sort, thenBy: () => thenBy, relevance: relevance);

  void setRelevance(RelevanceSettings? relevance) => state = state.copyWith(relevance: () => relevance);

  /// Takes [assetIds] out of the results of this search. Nothing is deleted anywhere.
  /// False when the search cannot hold that many (see [maxExcludedAssets]): nothing changes then.
  bool exclude(Iterable<String> assetIds) {
    final excluded = {...state.excluded, ...assetIds};
    if (excluded.length > maxExcludedAssets) {
      return false;
    }
    state = state.copyWith(excluded: excluded);
    return true;
  }

  void restoreExcluded() => state = state.copyWith(excluded: const {});

  /// Puts back exactly [excluded], for undoing the last "take out".
  void setExcluded(Set<String> excluded) => state = state.copyWith(excluded: excluded);

  /// Loads a smart collection's search for editing on the search screen, exactly as it was
  /// saved: one from before there were relevance settings stays without one.
  void edit({required String collectionId, required SkylabQuery query}) => state = SearchScreenExtras(
    criteria: query.advanced,
    sort: query.sort,
    thenBy: query.thenBy,
    // A search the server does not rank stores no setting; if it is made into a ranked one
    // while it is edited, it is a new ranked search and starts with the default.
    relevance: query.base.isRanked ? query.relevance : ref.read(skylabRelevanceDefaultProvider),
    excluded: query.excluded,
    editingCollectionId: collectionId,
  );

  /// Leaves editing mode and keeps the search on screen.
  void stopEditing() => state = state.copyWith(editingCollectionId: () => null);

  void clear() => state = _fresh();
}
