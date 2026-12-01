import 'dart:async';

import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/infrastructure/repositories/remote_asset.repository.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/providers/infrastructure/db.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';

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
  // SKYLAB(SL-001): searches go through the scoped search so the chosen libraries are honoured
  (ref) => PaginatedSearchNotifier(
    ref.watch(skylabScopedSearchServiceProvider),
    ref.watch(driftProvider).remoteAssetRepository,
    ref.watch(skylabSearchScopeResolverProvider),
  ),
);

class PaginatedSearchNotifier extends StateNotifier<SearchState> {
  final ScopedSearchService _scopedSearch;
  final RemoteAssetRepository _remoteAssetRepository;
  final SearchScopeResolver _resolveScope;
  final _assetCountController = StreamController<int>.broadcast();

  StreamSubscription<Set<String>>? _deletedIdsSubscription;
  List<BaseAsset> _results = const [];
  int? _nextPage = 1;

  // SKYLAB(SL-001): bumped by [clear] so a superseded search can tell its results are stale
  int _generation = 0;
  ScopedSearchStatus _status = const ScopedSearchStatus();
  Set<String> _deletedIds = const {};
  final Set<String> _seenIds = {};

  PaginatedSearchNotifier(this._scopedSearch, this._remoteAssetRepository, this._resolveScope)
    : super(const SearchState());

  Stream<int> get assetCount => _assetCountController.stream.distinct();

  Future<void> search(SearchFilter filter) async {
    if (state.nextPage == null || state.isLoading) {
      return;
    }

    // SKYLAB(SL-001): the rest of this method differs from upstream. Results are filtered to the
    // chosen libraries, a superseded search is dropped, and failures are reported instead of hidden.
    final generation = _generation;
    bool isStale() => !mounted || generation != _generation;
    final startPage = state.nextPage!;
    final smart = isSmartSearch(filter);

    state = SearchState(assets: state.assets, nextPage: startPage, isLoading: true, skylab: state.skylab);

    final scope = await _resolveScope(refreshPartners: startPage == 1);
    if (isStale()) {
      return;
    }

    if (!scope.canSearch) {
      // Nothing is requested: an unusable scope is never widened to other libraries.
      _status = ScopedSearchStatus(restricted: true, smart: smart, problem: scope.problem);
      _emit(_deletedIds);
      return;
    }

    final result = await _scopedSearch.fetch(
      filter: filter,
      owners: scope.owners,
      startPage: startPage,
      isCancelled: isStale,
    );
    if (isStale() || result.stop == ScopedSearchStop.cancelled) {
      return;
    }

    // Offset paging can repeat an asset when the library changes between requests. Only the same
    // asset ID counts as a repeat: equal checksums under different owners are distinct results.
    final fresh = result.assets.where((asset) => _seenIds.add(asset.id)).toList(growable: false);
    _results = [..._results, ...fresh];
    _nextPage = result.nextPage;
    _status = ScopedSearchStatus(
      lastStop: result.stop,
      scanned: _status.scanned + result.scanned,
      restricted: scope.isRestricted,
      smart: smart,
    );
    _emit(_deletedIds);
    _watchDeletedIds(filter.display.isArchive ? AssetVisibility.archive : AssetVisibility.timeline);
  }

  void clear() {
    unawaited(_deletedIdsSubscription?.cancel());
    _deletedIdsSubscription = null;
    _results = const [];
    _nextPage = 1;
    // SKYLAB(SL-001)
    _generation++;
    _status = const ScopedSearchStatus();
    _seenIds.clear();
    _emit(const {});
  }

  void _watchDeletedIds(AssetVisibility visibility) {
    unawaited(_deletedIdsSubscription?.cancel());

    final ids = _results.whereType<RemoteAsset>().map((asset) => asset.id);
    _deletedIdsSubscription = _remoteAssetRepository.watchDeletedAssetIds(ids, visibility).listen(_emit);
  }

  void _emit(Set<String> deletedIds) {
    _deletedIds = deletedIds;
    final visible = deletedIds.isEmpty
        ? _results
        : _results.where((asset) => asset is! RemoteAsset || !deletedIds.contains(asset.id)).toList(growable: false);

    state = SearchState(assets: visible, nextPage: _nextPage, skylab: _status);
    _assetCountController.add(visible.length);
  }

  @override
  void dispose() {
    unawaited(_deletedIdsSubscription?.cancel());
    unawaited(_assetCountController.close());
    super.dispose();
  }
}
