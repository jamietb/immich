// SL-003 – the results of one saved search, as a screen shows them.
//
// Runs a [SkylabQuery] through the same executor as the search screen and keeps
// the growing list of results, so a smart collection and a search can never
// disagree about what a query finds.

import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/search/search_executor.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

@immutable
class SearchResultsState {
  final List<RemoteAsset> assets;
  final bool isLoading;

  /// Whether [SearchResultsController.loadMore] could bring more results.
  final bool hasMore;
  final ScopedSearchStatus status;

  /// When the first batch of the current run arrived. Null until then.
  final DateTime? refreshedAt;

  const SearchResultsState({
    this.assets = const [],
    this.isLoading = false,
    this.hasMore = true,
    this.status = const ScopedSearchStatus(),
    this.refreshedAt,
  });

  /// The number of matches, if it is known exactly: either the device counted
  /// them, or the server has been read to the end.
  int? get exactCount {
    if (status.total != null) {
      return status.total;
    }
    return status.lastStop == ScopedSearchStop.exhausted && !status.hasFailed ? assets.length : null;
  }
}

class SearchResultsController extends StateNotifier<SearchResultsState> {
  final SkylabSearchExecutor _executor;
  final ScopeResolver _resolveScope;
  final DateTime Function() _now;
  final _accumulator = SearchAccumulator();
  final _assetCountController = StreamController<int>.broadcast();

  SkylabQuery? _query;
  int _generation = 0;
  DateTime? _refreshedAt;
  List<RemoteAsset>? _kept;

  /// The run under way is a refresh: it asks the server again and uses nothing read before.
  bool _refreshing = false;

  SearchResultsController({required this._executor, required this._resolveScope, this._now = DateTime.now})
    : super(const SearchResultsState());

  /// The number of results, for `TimelineFactory.fromAssetStream`.
  Stream<int> get assetCount => _assetCountController.stream.distinct();

  List<RemoteAsset> get assets => state.assets;

  /// Starts [query] from the beginning. A run that is still under way is dropped.
  ///
  /// With [keepShowing] the results of the previous run stay on screen until
  /// the new ones arrive (a refresh); otherwise the list is emptied first. A
  /// refresh asks the server again; any other run may use what a search for the
  /// same thing read a moment ago.
  Future<void> run(SkylabQuery query, {bool keepShowing = false}) {
    _generation++;
    _query = query;
    _refreshing = keepShowing;
    _accumulator.reset();
    _refreshedAt = null;
    // A refresh that fails leaves what was on screen; one that succeeds replaces it.
    _kept = keepShowing ? state.assets : null;
    if (!keepShowing) {
      state = const SearchResultsState(isLoading: true);
      _assetCountController.add(0);
    }
    return _fetch(first: true);
  }

  /// Fetches the next batch of the current query, if there is one.
  ///
  /// Without [asked] this is the list reaching its end, which does nothing for
  /// results that were fetched as a whole and put in order: more of them would
  /// be sorted in among those on screen. With [asked] the user wants more.
  Future<void> loadMore({bool asked = false}) async {
    if (_query == null || state.isLoading || !_accumulator.hasMore) {
      return;
    }
    if (!asked && !_accumulator.continuesOnScroll) {
      return;
    }
    await _fetch(first: false);
  }

  Future<void> _fetch({required bool first}) async {
    final query = _query;
    if (query == null) {
      return;
    }
    final generation = _generation;
    bool isStale() => !mounted || generation != _generation;

    state = SearchResultsState(
      assets: state.assets,
      isLoading: true,
      hasMore: state.hasMore,
      status: state.status,
      refreshedAt: state.refreshedAt,
    );

    if (query.isEmpty) {
      // Nothing is asked for, so nothing is fetched: an empty definition is not "everything".
      _accumulator.reset();
      _publish(hasMore: false);
      return;
    }

    final scope = await _resolveScope(refreshPartners: first);
    if (isStale()) {
      return;
    }
    if (!scope.canSearch) {
      _accumulator.applyProblem(scope.problem, ranked: query.base.isRanked);
      _publish();
      return;
    }

    final batch = await _executor.fetch(
      query: query,
      scope: scope,
      cursor: _accumulator.cursor,
      isCancelled: isStale,
      fresh: first && _refreshing,
    );
    if (isStale() || batch.stop == ScopedSearchStop.cancelled) {
      return;
    }
    _accumulator.apply(batch, query: query);
    if (batch.stop != ScopedSearchStop.error) {
      _refreshedAt ??= _now();
      _kept = null;
    }
    _publish();
  }

  void _publish({bool? hasMore}) {
    final failedRefresh = _accumulator.status.hasFailed && _accumulator.results.isEmpty ? _kept : null;
    state = SearchResultsState(
      assets: failedRefresh ?? _accumulator.results,
      hasMore: hasMore ?? _accumulator.hasMore,
      status: _accumulator.status,
      refreshedAt: _refreshedAt,
    );
    _assetCountController.add(state.assets.length);
  }

  @override
  void dispose() {
    _generation++;
    unawaited(_assetCountController.close());
    super.dispose();
  }
}
