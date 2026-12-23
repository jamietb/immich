// SL-001 – Partner Library Search Filtering.
//
// Immich v3.4.2 has no owner filter on its search endpoints (see
// docs/skylab/partner-search.md), so a server search limited to chosen
// libraries is done here: server pages are fetched in the server's own order and
// only the assets owned by the chosen libraries are kept. When a page holds too
// few of them, more pages are fetched, up to a budget, so that sparse matches
// are still found without downloading a whole library.
//
// Since SL-004 the same scan also checks candidates against conditions the
// server cannot evaluate (see search_executor.dart): [CandidateCheck].

import 'package:collection/collection.dart';
import 'package:flutter/foundation.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/extensions/asset_extensions.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/relevance/ranked_search.service.dart' show RelevanceReport;
import 'package:logging/logging.dart';
import 'package:openapi/api.dart' show SearchResponseDto;

/// Fetches one page of server search results. Matches `SearchApiRepository.search`.
typedef SearchPageFetcher = Future<SearchResponseDto?> Function(SearchFilter filter, int page, {int? size});

/// Says which of the server's candidates (asset IDs, already limited to the
/// chosen owners) satisfy the conditions only the device can check.
typedef CandidateCheck = Future<Set<String>> Function(List<String> assetIds);

/// Why a ranked search with a relevance setting came back without results.
enum EmptyReason {
  /// The server returned nothing at all for the search.
  noCandidates,

  /// What the server returned is not in the libraries the search covers.
  outsideLibraries,

  /// What the server returned fails the other conditions of the search.
  failedConditions,

  /// What the server returned was taken out of the search by hand.
  takenOut,

  /// The server has matches, and none fits as closely as the relevance setting asks.
  notRelevantEnough,

  /// The search stopped at its limit before it found anything.
  stoppedEarly,
}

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

  /// For a search that is fetched as a whole (see [ScopedSearchService.fetch]):
  /// how many of the best matches of a smart search make up that whole. The
  /// server ranks everything it has for a text and gives no score, so "all
  /// matches" does not exist; this many is what an order is applied to.
  /// 1,500 is the owner's choice (11 December 2026).
  final int wholeSmartMatches;

  /// Most smart search pages to scan in one fetch of a whole search.
  final int wholeSmartPages;

  /// Most metadata pages (1000 results each) to scan in one fetch of a whole search.
  final int wholeMetadataPages;

  const ScopedSearchLimits({
    this.minMatches = 40,
    this.maxMetadataPages = 5,
    this.maxSmartPages = 4,
    this.smartPageSize = 500,
    this.wholeSmartMatches = 1500,
    this.wholeSmartPages = 20,
    this.wholeMetadataPages = 20,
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

  /// Fetches server pages from [startPage] and keeps the assets [owners] accepts
  /// and, when given, [check] confirms.
  ///
  /// With an unrestricted filter and no check exactly one page is fetched, as
  /// upstream does. Otherwise pages are fetched until
  /// [ScopedSearchLimits.minMatches] results are kept, the server runs out, or
  /// the budget is spent. [isCancelled] is checked between requests so a
  /// superseded search stops early.
  ///
  /// With [whole] the fetch does not stop at a screenful. It is for results
  /// that are put into another order on the device, which is only right once
  /// they are all there. A search that is not ranked is read to its end. A
  /// smart search has no end: its whole is its best
  /// [ScopedSearchLimits.wholeSmartMatches] matches. Either stops at a budget
  /// too ([ScopedSearchStop.budget]), which the caller has to say.
  Future<ScopedSearchResult> fetch({
    required SearchFilter filter,
    required OwnerFilter owners,
    required int startPage,
    CandidateCheck? check,
    bool Function()? isCancelled,
    SearchPageFetcher? via,
    bool whole = false,
  }) async {
    final fetchPage = via ?? _fetchPage;
    final smart = isSmartSearch(filter);
    final restricted = !owners.isUnrestricted || check != null;
    final int maxPages;
    final int? size;
    // How many kept results end the fetch while the server has more. Null: none do.
    final int? enough;
    if (whole) {
      maxPages = smart ? limits.wholeSmartPages : limits.wholeMetadataPages;
      // Smart search in large pages also when nothing is filtered: fewer requests for the same.
      size = smart ? limits.smartPageSize : null;
      enough = smart ? limits.wholeSmartMatches : null;
    } else {
      maxPages = !restricted ? 1 : (smart ? limits.maxSmartPages : limits.maxMetadataPages);
      size = restricted && smart ? limits.smartPageSize : null;
      enough = restricted ? limits.minMatches : 0;
    }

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
        response = await fetchPage(filter, page!, size: size);
      } catch (error, stack) {
        _log.severe('Search request failed on page $page', error, stack);
        return result(ScopedSearchStop.error, error: error);
      }

      final items = response?.assets.items ?? const [];
      final inScope = [
        for (final item in items)
          if (owners.accepts(item.ownerId)) item,
      ];
      if (check == null || inScope.isEmpty) {
        assets.addAll(inScope.map((item) => item.toDto()));
      } else {
        final Set<String> confirmed;
        try {
          confirmed = await check([for (final item in inScope) item.id]);
        } catch (error, stack) {
          _log.severe('Checking search candidates failed on page $page', error, stack);
          return result(ScopedSearchStop.error, error: error);
        }
        if (isCancelled?.call() ?? false) {
          return result(ScopedSearchStop.cancelled);
        }
        // The server's order is kept.
        assets.addAll(inScope.where((item) => confirmed.contains(item.id)).map((item) => item.toDto()));
      }
      // Counted only now: a page whose check failed is fetched again on a retry.
      pagesFetched++;
      scanned += items.length;

      page = int.tryParse(response?.assets.nextPage ?? '');
      if (page == null || items.isEmpty) {
        page = null;
        return result(ScopedSearchStop.exhausted);
      }
      if (enough != null && assets.length >= enough) {
        return result(ScopedSearchStop.enough);
      }
      if (pagesFetched >= maxPages) {
        return result(ScopedSearchStop.budget);
      }
    }
  }
}

/// What a results screen needs to know about a search besides its results.
@immutable
class ScopedSearchStatus {
  /// How the latest fetch ended. Null before the first fetch completes.
  final ScopedSearchStop? lastStop;

  /// Server results examined so far in this search.
  final int scanned;

  /// Results found so far in this search.
  final int found;

  /// Whether results are being filtered on the device (by owner or by other conditions).
  final bool restricted;

  /// Whether this is a smart (ranked) search.
  final bool smart;

  /// Set when the chosen scope cannot be searched; no request was made.
  final ScopeProblem problem;

  /// Whether the device's own database answered the search. Such a search is
  /// complete, and [total] is exact.
  final bool local;

  /// The exact number of matches, when it is known.
  final int? total;

  /// Chosen libraries this search could not cover: the server leaves partners
  /// that are hidden from the timeline out of smart search and text recognition.
  final Set<String> uncoveredOwnerIds;

  /// Whether a sort order was applied on the device to server results.
  final bool sortedOnDevice;

  /// Whether the chosen sort order could not be applied: a server search does
  /// not return file sizes or ratings to sort by.
  final bool sortUnavailable;

  /// Whether the results are server results that were fetched as a whole before
  /// they were shown, because the search has an order of its own. More of the
  /// search is then fetched when the user asks for it, not by scrolling: it
  /// would be sorted in among what is on screen.
  final bool whole;

  /// Albums the search names that the app cannot find any more: deleted, or no
  /// longer shared with this account. Nothing is searched in their place.
  final Set<String> unavailableAlbumIds;

  /// How many assets of the chosen albums belong to people whose libraries the
  /// server's smart search does not cover (members of a shared album who are
  /// not partners). They were not searched.
  final int albumAssetsNotCovered;

  /// For a ranked search with a relevance setting (SL-005): how its results were cut. Null
  /// for every other search, and for a ranked one that has no such setting.
  final RelevanceReport? relevance;

  /// For such a search: the candidates that follow its results in the ranking, best first.
  /// What a looser setting would add next. They are not results, and no order of the results
  /// applies to them.
  final List<RemoteAsset> weaker;

  /// The picture a search by picture looks for the likes of is gone, or is not this account's
  /// to see any more. Nothing was searched in its place.
  final bool referenceUnavailable;

  const ScopedSearchStatus({
    this.lastStop,
    this.scanned = 0,
    this.found = 0,
    this.restricted = false,
    this.smart = false,
    this.problem = ScopeProblem.none,
    this.local = false,
    this.total,
    this.uncoveredOwnerIds = const {},
    this.sortedOnDevice = false,
    this.sortUnavailable = false,
    this.whole = false,
    this.unavailableAlbumIds = const {},
    this.albumAssetsNotCovered = 0,
    this.relevance,
    this.weaker = const [],
    this.referenceUnavailable = false,
  });

  /// The scan stopped at its budget: more matches may exist further on.
  bool get isIncomplete => lastStop == ScopedSearchStop.budget;

  /// A ranked search reached its candidate limit: what lies further down the ranking was not
  /// looked at, and some of it might qualify.
  bool get isAtCandidateLimit => relevance != null && relevance!.stoppedAtLimit && !hasFailed;

  /// A ranked search found matches, but none that fits as closely as its relevance setting asks.
  bool get nothingQualifies => emptyReason == EmptyReason.notRelevantEnough;

  /// Why a ranked search with a relevance setting has no results. Null when it has some, when
  /// it failed, and for every other kind of search.
  ///
  /// These are different things to find on an empty screen, and each has its own way out.
  EmptyReason? get emptyReason {
    final report = relevance;
    if (report == null || found > 0 || hasFailed || lastStop == null || lastStop == ScopedSearchStop.cancelled) {
      return null;
    }
    if (report.stoppedAtLimit) {
      return EmptyReason.stoppedEarly;
    }
    if (report.scanned == 0) {
      // Nothing was looked at: either the ranking is empty, or its very best match is
      // already beyond what the setting accepts.
      return report.bestMatchTooWeak ? EmptyReason.notRelevantEnough : EmptyReason.noCandidates;
    }
    // Something fitted closely enough, and none of it was a candidate. Whatever turned most
    // of it away is the reason.
    final turnedAway = {
      EmptyReason.outsideLibraries: report.outsideLibraries,
      EmptyReason.failedConditions: report.failedConditions,
      EmptyReason.takenOut: report.takenOut,
    };
    final most = turnedAway.entries.reduce((a, b) => b.value > a.value ? b : a);
    return most.value > 0 ? most.key : EmptyReason.notRelevantEnough;
  }

  bool get hasFailed => lastStop == ScopedSearchStop.error;

  /// Nothing that matches is missing from what the search has found or can still page to.
  bool get isComplete => !hasFailed && (local || lastStop == ScopedSearchStop.exhausted);

  /// The results are the best matches of a smart search, in the order of the
  /// search, and the ranking goes on: the order covers these and no more until
  /// the user asks for more.
  bool get isBestMatchesOnly => whole && smart && relevance == null && lastStop == ScopedSearchStop.enough;

  @override
  bool operator ==(Object other) =>
      other is ScopedSearchStatus &&
      other.lastStop == lastStop &&
      other.scanned == scanned &&
      other.found == found &&
      other.restricted == restricted &&
      other.smart == smart &&
      other.problem == problem &&
      other.local == local &&
      other.total == total &&
      other.sortedOnDevice == sortedOnDevice &&
      other.sortUnavailable == sortUnavailable &&
      other.whole == whole &&
      other.albumAssetsNotCovered == albumAssetsNotCovered &&
      other.relevance == relevance &&
      const ListEquality<RemoteAsset>().equals(other.weaker, weaker) &&
      other.referenceUnavailable == referenceUnavailable &&
      const SetEquality<String>().equals(other.unavailableAlbumIds, unavailableAlbumIds) &&
      const SetEquality<String>().equals(other.uncoveredOwnerIds, uncoveredOwnerIds);

  @override
  int get hashCode => Object.hash(
    lastStop,
    scanned,
    found,
    restricted,
    smart,
    problem,
    local,
    total,
    sortedOnDevice,
    sortUnavailable,
    whole,
    albumAssetsNotCovered,
    relevance,
    referenceUnavailable,
    const SetEquality<String>().hash(unavailableAlbumIds),
    const SetEquality<String>().hash(uncoveredOwnerIds),
  );
}
