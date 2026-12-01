// SL-001 – Partner Library Search Filtering.
//
// Immich v3.4.2 has no owner filter on its search endpoints (see
// docs/skylab/partner-search.md), so a search limited to chosen libraries is
// done here: server pages are fetched in the server's own order and only the
// assets owned by the chosen libraries are kept. When a page holds too few of
// them, more pages are fetched, up to a budget, so that sparse matches are still
// found without downloading a whole library.

import 'package:flutter/foundation.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/extensions/asset_extensions.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:logging/logging.dart';
import 'package:openapi/api.dart' show SearchResponseDto;

/// Fetches one page of server search results. Matches `SearchApiRepository.search`.
typedef SearchPageFetcher = Future<SearchResponseDto?> Function(SearchFilter filter, int page, {int? size});

/// Why a [ScopedSearchService.fetch] call returned.
enum ScopedSearchStop {
  /// Enough in-scope results were collected for now and the server has more pages.
  enough,

  /// The server has no more results: everything it returns for this search was checked.
  exhausted,

  /// The scan budget ran out before enough in-scope results were found. The
  /// server has more pages, so more matches may exist.
  budget,

  /// The search was superseded (query or scope changed) and its results must be dropped.
  cancelled,

  /// A request failed. Results collected before the failure are still returned.
  error,
}

/// Tunable limits for scanning. One "fetch" answers one screenful request.
@immutable
class ScopedSearchLimits {
  /// Stop scanning once this many in-scope results were collected in one fetch.
  final int minMatches;

  /// Most metadata pages (1000 results each) to scan in one fetch.
  final int maxMetadataPages;

  /// Most smart search pages to scan in one fetch.
  final int maxSmartPages;

  /// Page size for smart search while results are filtered by owner. Upstream
  /// uses 100. A larger page finds sparse partner results in fewer requests.
  final int smartPageSize;

  const ScopedSearchLimits({
    this.minMatches = 40,
    this.maxMetadataPages = 5,
    this.maxSmartPages = 4,
    this.smartPageSize = 500,
  });
}

@immutable
class ScopedSearchResult {
  /// In-scope assets in the server's order.
  final List<RemoteAsset> assets;

  /// The server page to continue from, or null when the server is exhausted.
  /// After an error this is the page that failed, so a retry resumes there.
  final int? nextPage;

  /// Server results examined by this fetch, in scope or not.
  final int scanned;

  final int pagesFetched;
  final ScopedSearchStop stop;
  final Object? error;

  const ScopedSearchResult({
    required this.assets,
    required this.nextPage,
    required this.scanned,
    required this.pagesFetched,
    required this.stop,
    this.error,
  });
}

/// Whether [filter] is answered by the smart (CLIP) endpoint. Mirrors the rule
/// in `SearchApiRepository.search`.
bool isSmartSearch(SearchFilter filter) =>
    (filter.context != null && filter.context!.isNotEmpty) || (filter.assetId != null && filter.assetId!.isNotEmpty);

class ScopedSearchService {
  final SearchPageFetcher _fetchPage;
  final ScopedSearchLimits limits;
  final _log = Logger('ScopedSearchService');

  ScopedSearchService(this._fetchPage, {this.limits = const ScopedSearchLimits()});

  /// Fetches server pages from [startPage] and keeps the assets [owners] accepts.
  ///
  /// With an unrestricted filter exactly one page is fetched, as upstream does.
  /// Otherwise pages are fetched until [ScopedSearchLimits.minMatches] results
  /// are in scope, the server runs out, or the budget is spent. [isCancelled] is
  /// checked between requests so a superseded search stops early.
  Future<ScopedSearchResult> fetch({
    required SearchFilter filter,
    required OwnerFilter owners,
    required int startPage,
    bool Function()? isCancelled,
  }) async {
    final smart = isSmartSearch(filter);
    final restricted = !owners.isUnrestricted;
    final maxPages = !restricted ? 1 : (smart ? limits.maxSmartPages : limits.maxMetadataPages);
    final size = restricted && smart ? limits.smartPageSize : null;

    final assets = <RemoteAsset>[];
    var scanned = 0;
    var pagesFetched = 0;
    int? page = startPage;

    ScopedSearchResult result(ScopedSearchStop stop, {Object? error}) => ScopedSearchResult(
      assets: assets,
      nextPage: page,
      scanned: scanned,
      pagesFetched: pagesFetched,
      stop: stop,
      error: error,
    );

    while (true) {
      if (isCancelled?.call() ?? false) {
        return result(ScopedSearchStop.cancelled);
      }

      final SearchResponseDto? response;
      try {
        response = await _fetchPage(filter, page!, size: size);
      } catch (error, stack) {
        _log.severe('Search request failed on page $page', error, stack);
        return result(ScopedSearchStop.error, error: error);
      }

      pagesFetched++;
      final items = response?.assets.items ?? const [];
      scanned += items.length;
      for (final item in items) {
        if (owners.accepts(item.ownerId)) {
          assets.add(item.toDto());
        }
      }

      page = int.tryParse(response?.assets.nextPage ?? '');
      if (page == null || items.isEmpty) {
        page = null;
        return result(ScopedSearchStop.exhausted);
      }
      if (!restricted || assets.length >= limits.minMatches) {
        return result(ScopedSearchStop.enough);
      }
      if (pagesFetched >= maxPages) {
        return result(ScopedSearchStop.budget);
      }
    }
  }
}

/// What the search screen needs to know about the current search besides its results.
@immutable
class ScopedSearchStatus {
  /// How the latest fetch ended. Null before the first fetch completes.
  final ScopedSearchStop? lastStop;

  /// Server results examined so far in this search.
  final int scanned;

  /// Whether results are being filtered by owner.
  final bool restricted;

  /// Whether this is a smart (ranked) search.
  final bool smart;

  /// Set when the chosen scope cannot be searched; no request was made.
  final ScopeProblem problem;

  const ScopedSearchStatus({
    this.lastStop,
    this.scanned = 0,
    this.restricted = false,
    this.smart = false,
    this.problem = ScopeProblem.none,
  });

  /// The scan stopped at its budget: more matches may exist further on.
  bool get isIncomplete => lastStop == ScopedSearchStop.budget;

  bool get hasFailed => lastStop == ScopedSearchStop.error;

  @override
  bool operator ==(Object other) =>
      other is ScopedSearchStatus &&
      other.lastStop == lastStop &&
      other.scanned == scanned &&
      other.restricted == restricted &&
      other.smart == smart &&
      other.problem == problem;

  @override
  int get hashCode => Object.hash(lastStop, scanned, restricted, smart, problem);
}
