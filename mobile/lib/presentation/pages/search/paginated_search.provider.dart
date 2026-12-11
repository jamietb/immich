import 'dart:async';

import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/infrastructure/repositories/remote_asset.repository.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/providers/infrastructure/db.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/search/search_executor.dart';
import 'package:immich_mobile/skylab/search/search_session.provider.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

final searchPreFilterProvider = NotifierProvider<SearchFilterProvider, SearchFilter?>(SearchFilterProvider.new);

class SearchFilterProvider extends Notifier<SearchFilter?> {
  @override
  SearchFilter? build() {
    return null;
  }

  void setFilter(SearchFilter? filter) {
    state = filter;
  }

  void clear() {
    state = null;
  }
}

class SearchState {
  final List<BaseAsset> assets;
  final int? nextPage;
  final bool isLoading;

  // SKYLAB(SL-001): how the scoped search is going (scan progress, failure, unusable scope)
  final ScopedSearchStatus skylab;

  const SearchState({
    this.assets = const [],
    this.nextPage = 1,
    this.isLoading = false,
    this.skylab = const ScopedSearchStatus(),
  });
}

final paginatedSearchProvider = StateNotifierProvider<PaginatedSearchNotifier, SearchState>(
  // SKYLAB(SL-001, SL-004): searches run through the fork's executor, so the chosen libraries
  // and the advanced filters are honoured
  (ref) => PaginatedSearchNotifier(
    ref.watch(skylabSearchExecutorProvider),
    ref.watch(driftProvider).remoteAssetRepository,
    ref.watch(skylabSearchScopeResolverProvider),
    () => ref.read(skylabSearchExtrasProvider),
  ),
);

class PaginatedSearchNotifier extends StateNotifier<SearchState> {
  final SkylabSearchExecutor _executor;
  final RemoteAssetRepository _remoteAssetRepository;
  final SearchScopeResolver _resolveScope;
  final SearchScreenExtras Function() _readExtras;
  final _assetCountController = StreamController<int>.broadcast();

  StreamSubscription<Set<String>>? _deletedIdsSubscription;

  // SKYLAB(SL-001): bumped by [clear] so a superseded search can tell its results are stale
  int _generation = 0;
  final SearchAccumulator _accumulator = SearchAccumulator();
  Set<String> _deletedIds = const {};

  PaginatedSearchNotifier(this._executor, this._remoteAssetRepository, this._resolveScope, this._readExtras)
    : super(const SearchState());

  Stream<int> get assetCount => _assetCountController.stream.distinct();

  // SKYLAB(SL-004): [asked] tells a tap on "more" from the list reaching its end
  Future<void> search(SearchFilter filter, {bool asked = false}) async {
    if (state.nextPage == null || state.isLoading) {
      return;
    }
    // SKYLAB(SL-004): results that were fetched as a whole and put in order do not grow by
    // scrolling. More of them would be sorted in among those on screen.
    if (!asked && !_accumulator.continuesOnScroll) {
      return;
    }

    // SKYLAB(SL-001, SL-004): the rest of this method differs from upstream. The search is
    // planned and run by the fork's executor, a superseded search is dropped, and failures are
    // reported instead of hidden.
    final generation = _generation;
    bool isStale() => !mounted || generation != _generation;
    final isFirstBatch = _accumulator.cursor == null;
    final extras = _readExtras();
    final query = SkylabQuery(base: filter, advanced: extras.criteria, sort: extras.sort);

    state = SearchState(assets: state.assets, nextPage: state.nextPage, isLoading: true, skylab: state.skylab);

    final scope = await _resolveScope(refreshPartners: isFirstBatch);
    if (isStale()) {
      return;
    }

    if (!scope.canSearch) {
      // Nothing is requested: an unusable scope is never widened to other libraries.
      _accumulator.applyProblem(scope.problem, ranked: filter.isRanked);
      _emit(_deletedIds);
      return;
    }

    final batch = await _executor.fetch(query: query, scope: scope, cursor: _accumulator.cursor, isCancelled: isStale);
    if (isStale() || batch.stop == ScopedSearchStop.cancelled) {
      return;
    }

    _accumulator.apply(batch, query: query);
    _emit(_deletedIds);
    _watchDeletedIds(filter.display.isArchive ? AssetVisibility.archive : AssetVisibility.timeline);
  }

  void clear() {
    unawaited(_deletedIdsSubscription?.cancel());
    _deletedIdsSubscription = null;
    // SKYLAB(SL-001)
    _generation++;
    _accumulator.reset();
    _emit(const {});
  }

  void _watchDeletedIds(AssetVisibility visibility) {
    unawaited(_deletedIdsSubscription?.cancel());

    final ids = _accumulator.results.map((asset) => asset.id);
    _deletedIdsSubscription = _remoteAssetRepository.watchDeletedAssetIds(ids, visibility).listen(_emit);
  }

  void _emit(Set<String> deletedIds) {
    _deletedIds = deletedIds;
    final results = _accumulator.results;
    final List<BaseAsset> visible = deletedIds.isEmpty
        ? results
        : results.where((asset) => !deletedIds.contains(asset.id)).toList(growable: false);

    state = SearchState(
      assets: visible,
      nextPage: _accumulator.hasMore ? (_accumulator.cursor?.position ?? 1) : null,
      skylab: _accumulator.status,
    );
    _assetCountController.add(visible.length);
  }

  @override
  void dispose() {
    unawaited(_deletedIdsSubscription?.cancel());
    unawaited(_assetCountController.close());
    super.dispose();
  }
}
