// SL-002 / SL-003 / SL-004 – how a search is carried out.
//
// One place decides, for every search in the app (the search screen and smart
// collections alike), who answers it:
//
//   * the server alone, exactly as upstream does, when no fork feature is in
//     use (all libraries, no advanced filter, default order);
//   * the device's own database, when the search has no part that needs the
//     server. The answer is exact and complete, has a true count and works
//     offline;
//   * the server for candidates plus the device for checking them, when the
//     search needs something only the server has (smart ranking, text
//     recognition, tags). Candidates are scanned page by page in the server's
//     order, within a budget, and the result says honestly whether everything
//     was checked.
//
// A search with an order of its own is never shown piece by piece. The device's
// database returns it in that order. Server results come in the server's order,
// so they are fetched as a whole first and ordered once ([SearchBatch.whole]):
// a later page sorted in among results that are already on screen would move
// them. For a smart search, which has no end, the whole is a stated number of
// best matches.
//
// A ranked search with a relevance setting (SL-005) is cut where its results stop being
// relevant before any of this: see relevance/ranked_search.service.dart. The order then is
// an order of what qualified, and of nothing else.
//
// See docs/skylab/advanced-search.md and docs/skylab/search-relevance.md.

import 'package:collection/collection.dart';
import 'package:flutter/foundation.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/relevance/ranked_request.dart';
import 'package:immich_mobile/skylab/relevance/ranked_search.service.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:logging/logging.dart';
import 'package:openapi/api.dart' as api;

/// Who supplies the results of a search.
enum SearchPlanKind {
  /// The device's database.
  local,

  /// Server pages, filtered on the device where needed.
  server,
}

/// Where the next batch of a search starts.
@immutable
class SearchCursor {
  final SearchPlanKind kind;

  /// A server page number, or an offset into the local result.
  final int position;

  /// For a ranked search with a relevance setting: how many results the next batch is to
  /// hold (a ranking shown a screenful at a time grows by this).
  final int? take;

  /// For a ranked search with a relevance setting: the candidate limit of the next batch,
  /// when the person asked for more candidates than the settings say.
  final int? limit;

  const SearchCursor(this.kind, this.position, {this.take, this.limit});

  @override
  bool operator ==(Object other) =>
      other is SearchCursor &&
      other.kind == kind &&
      other.position == position &&
      other.take == take &&
      other.limit == limit;

  @override
  int get hashCode => Object.hash(kind, position, take, limit);

  @override
  String toString() =>
      'SearchCursor(${kind.name} $position${take == null ? '' : ' take $take'}'
      '${limit == null ? '' : ' limit $limit'})';
}

/// One batch of results.
@immutable
class SearchBatch {
  final List<RemoteAsset> assets;

  /// Where to continue, or null when there is nothing more. After an error it
  /// points at the part that failed, so a retry resumes there.
  final SearchCursor? next;
  final SearchPlanKind kind;
  final ScopedSearchStop stop;

  /// Server results examined for this batch.
  final int scanned;

  /// The exact number of matches. Only known for local searches, on their first batch.
  final int? total;

  /// Whether the device filtered anything (owners or other conditions).
  final bool restricted;

  /// Chosen libraries the server could not cover for this search.
  final Set<String> uncoveredOwnerIds;

  /// Albums the search names that the database does not hold (any more).
  final Set<String> unavailableAlbumIds;

  /// Assets of the chosen albums whose owners the server's smart search leaves out.
  final int albumAssetsNotCovered;

  /// For server results in an order the results themselves cannot be put in:
  /// the value to order by, per asset ID, read from the database.
  final Map<String, num>? sortValues;

  /// The same for the second order of the search ([SkylabQuery.thenBy]).
  final Map<String, num>? thenValues;

  /// For a ranked search with a relevance setting: the place of each result in the server's
  /// ranking (1 is the best match of all).
  final Map<String, int>? ranks;

  /// How such a search was cut.
  final RelevanceReport? relevance;

  /// The candidates that follow its results in the ranking, best first. Not results.
  final List<RemoteAsset> weaker;

  /// The batch is the whole list of results so far, not what follows the batches before it.
  final bool replaces;

  /// The picture a search by picture looks for the likes of cannot be read (any more).
  final bool referenceUnavailable;

  /// Server results that were fetched as a whole, to be put in the order of the
  /// search on the device. What [next] leads to is more of the same search
  /// (further down a smart ranking, or past a budget) and belongs in among
  /// these results, not after them: it is fetched when the user asks for it,
  /// never because they scrolled.
  final bool whole;
  final Object? error;

  const SearchBatch({
    required this.assets,
    required this.next,
    required this.kind,
    required this.stop,
    this.scanned = 0,
    this.total,
    this.restricted = false,
    this.uncoveredOwnerIds = const {},
    this.unavailableAlbumIds = const {},
    this.albumAssetsNotCovered = 0,
    this.sortValues,
    this.thenValues,
    this.ranks,
    this.relevance,
    this.weaker = const [],
    this.replaces = false,
    this.referenceUnavailable = false,
    this.whole = false,
    this.error,
  });
}

/// Whether the results of a server search carry what [field] orders by. For the
/// other fields the values are read from the database ([SearchBatch.sortValues]).
bool sortNeedsDatabase(SortField field) =>
    field == SortField.fileSize || field == SortField.rating || field == SortField.modified;

/// An order the device can apply to results it already holds. File size, rating
/// and the modification time are not part of a search result; for those
/// [values] must hold what the database says, per asset ID, and without it the
/// answer is null: the order cannot be applied.
///
/// It is the order of the database search (see [SearchSort]): assets without a
/// value last in both directions. Assets the order leaves equal go by [thenBy]
/// when there is one, then best match first when the [ranks] of a ranked search
/// are known, then newest first and by ID.
///
/// With [SearchSort.automatic] and [ranks] the order is the ranking itself.
Comparator<RemoteAsset>? deviceComparator(
  SearchSort sort, {
  Map<String, num>? values,
  SearchSort? thenBy,
  Map<String, num>? thenValues,
  Map<String, int>? ranks,
}) {
  int byIdentity(RemoteAsset a, RemoteAsset b) {
    final newest = b.createdAt.compareTo(a.createdAt);
    return newest != 0 ? newest : a.id.compareTo(b.id);
  }

  int byRank(RemoteAsset a, RemoteAsset b) {
    final left = ranks?[a.id];
    final right = ranks?[b.id];
    if (left == null || right == null) {
      return left == right ? 0 : (left == null ? 1 : -1);
    }
    return left.compareTo(right);
  }

  // Zero for assets the order leaves equal: what breaks the tie comes after.
  Comparator<RemoteAsset> by<T extends Comparable<Object>>(SearchSort order, T? Function(RemoteAsset asset) value) =>
      (a, b) {
        final left = value(a);
        final right = value(b);
        if (left == null || right == null) {
          return left == right ? 0 : (left == null ? 1 : -1);
        }
        return order.descending ? right.compareTo(left) : left.compareTo(right);
      };

  /// The order by [order] alone, or null when it cannot be applied here.
  Comparator<RemoteAsset>? keyed(SearchSort order, Map<String, num>? known) => switch (order.field) {
    SortField.automatic => ranks == null ? null : byRank,
    SortField.fileSize ||
    SortField.rating ||
    SortField.modified => known == null ? null : by<num>(order, (asset) => known[asset.id]),
    SortField.taken =>
      (a, b) => order.descending ? b.createdAt.compareTo(a.createdAt) : a.createdAt.compareTo(b.createdAt),
    SortField.uploaded => by<num>(order, (asset) => asset.uploadedAt?.millisecondsSinceEpoch),
    SortField.fileName => by<String>(order, (asset) => asset.name.toLowerCase()),
    SortField.resolution => by<num>(
      order,
      (asset) => asset.width == null || asset.height == null ? null : asset.width! * asset.height!,
    ),
    SortField.duration => by<num>(order, (asset) => (asset.durationMs ?? 0) == 0 ? null : asset.durationMs),
  };

  final first = keyed(sort, values);
  if (first == null) {
    return null;
  }
  final second = thenBy == null || thenBy.field == sort.field ? null : keyed(thenBy, thenValues);
  return (a, b) {
    var order = first(a, b);
    if (order == 0 && second != null) {
      order = second(a, b);
    }
    if (order == 0 && ranks != null) {
      order = byRank(a, b);
    }
    return order != 0 ? order : byIdentity(a, b);
  };
}

class SkylabSearchExecutor {
  /// Rows read from the device's database per batch.
  static const localPageSize = 500;

  /// Asset IDs per database request when values to order by are read.
  static const _sortValueChunk = 2000;

  final ScopedSearchService _server;
  final LocalAssetSearch _local;
  final DateTime Function() _now;

  /// Reads ranked searches that have a relevance setting. Without it they are read as
  /// before SL-005, by pages and without a cut.
  final RankedSearchService? _ranked;

  /// The server and account the search is for: what was read for one never answers another.
  final String Function()? _account;

  /// A way of asking the server that limits the search to one album. Without it
  /// the server is asked about everything and the album is checked on the device.
  final SearchPageFetcher Function(List<String> albumIds)? _inAlbums;
  final _log = Logger('SkylabSearchExecutor');

  SkylabSearchExecutor({
    required this._server,
    required this._local,
    this._now = DateTime.now,
    this._inAlbums,
    this._ranked,
    this._account,
  });

  /// How many results a ranking that is shown as it comes grows by when its end is reached.
  static const rankedScreenful = 100;

  /// Who answers [query] under [scope].
  SearchPlanKind planFor(SkylabQuery query, ResolvedLibraryScope scope) {
    if (query.base.needsServer) {
      return SearchPlanKind.server;
    }
    // With no fork feature in use the request is exactly upstream's.
    final upstreamOnly = !scope.isRestricted && query.advanced.isEmpty && query.sort == SearchSort.automatic;
    return upstreamOnly ? SearchPlanKind.server : SearchPlanKind.local;
  }

  /// Fetches the next batch of [query] within [scope], from [cursor] (null starts over).
  ///
  /// The caller must not call this for an empty query or for a scope with a problem. With
  /// [fresh] nothing that was read for the same search before is used.
  Future<SearchBatch> fetch({
    required SkylabQuery query,
    required ResolvedLibraryScope scope,
    SearchCursor? cursor,
    bool Function()? isCancelled,
    bool fresh = false,
  }) {
    final kind = cursor?.kind ?? planFor(query, scope);
    if (kind == SearchPlanKind.local) {
      return _fetchLocal(query, scope, cursor?.position ?? 0, isCancelled);
    }
    return usesRelevance(query)
        ? _fetchRanked(query, scope, cursor, isCancelled, fresh)
        : _fetchServer(query, scope, cursor?.position ?? 1, isCancelled);
  }

  /// Whether [query] is a ranked search that is cut by relevance before it is ordered.
  bool usesRelevance(SkylabQuery query) => _ranked != null && query.effectiveRelevance != null;

  Future<SearchBatch> _fetchLocal(
    SkylabQuery query,
    ResolvedLibraryScope scope,
    int offset,
    bool Function()? isCancelled,
  ) async {
    try {
      final albums = await _albumsOf(query);
      if (albums.nothingToSearch) {
        // Every album the search is limited to is gone. Nothing is searched in its place.
        return SearchBatch(
          assets: const [],
          next: null,
          kind: SearchPlanKind.local,
          stop: ScopedSearchStop.exhausted,
          total: 0,
          restricted: true,
          unavailableAlbumIds: albums.unavailable,
        );
      }
      final request = LocalSearchRequest(
        query: query,
        ownerIds: await _ownersFor(scope, albums, scope.ownerIds),
        currentUserId: scope.ownUserId,
        now: _now(),
      );
      final total = offset == 0 ? await _local.count(request) : null;
      final assets = await _local.page(request, offset: offset, limit: localPageSize);
      if (isCancelled?.call() ?? false) {
        return SearchBatch(
          assets: const [],
          next: SearchCursor(SearchPlanKind.local, offset),
          kind: SearchPlanKind.local,
          stop: ScopedSearchStop.cancelled,
        );
      }
      final more = assets.length == localPageSize;
      return SearchBatch(
        assets: assets,
        next: more ? SearchCursor(SearchPlanKind.local, offset + assets.length) : null,
        kind: SearchPlanKind.local,
        stop: more ? ScopedSearchStop.enough : ScopedSearchStop.exhausted,
        total: total,
        restricted: scope.isRestricted || !query.advanced.isEmpty,
        unavailableAlbumIds: albums.unavailable,
      );
    } catch (error, stack) {
      _log.severe('Local search failed at offset $offset', error, stack);
      return SearchBatch(
        assets: const [],
        next: SearchCursor(SearchPlanKind.local, offset),
        kind: SearchPlanKind.local,
        stop: ScopedSearchStop.error,
        error: error,
      );
    }
  }

  Future<SearchBatch> _fetchServer(
    SkylabQuery query,
    ResolvedLibraryScope scope,
    int page,
    bool Function()? isCancelled,
  ) async {
    // The server's order is not the order asked for: everything first, then the order.
    final whole = query.sort != SearchSort.automatic;
    // The server leaves partners that are hidden from the timeline out of its search.
    final uncovered = scope.isRestricted ? scope.notServerSearchable : const <String>{};
    final restricted = scope.isRestricted || !query.advanced.isEmpty;
    SearchBatch nothing({Set<String> unavailableAlbumIds = const {}}) => SearchBatch(
      assets: const [],
      next: null,
      kind: SearchPlanKind.server,
      stop: ScopedSearchStop.exhausted,
      restricted: true,
      uncoveredOwnerIds: uncovered,
      unavailableAlbumIds: unavailableAlbumIds,
    );
    if (scope.isRestricted && scope.serverOwnerIds.isEmpty) {
      return nothing();
    }

    final _Albums albums;
    final Set<String> checkOwners;
    var notCovered = 0;
    try {
      albums = await _albumsOf(query);
      if (albums.nothingToSearch) {
        return nothing(unavailableAlbumIds: albums.unavailable);
      }
      checkOwners = await _ownersFor(scope, albums, scope.serverOwnerIds);
      if (page == 1 && query.base.isRanked && albums.included.isNotEmpty) {
        // A smart search covers the user's library and the partners in the timeline, whatever
        // album it is limited to. What other members put into the album is counted, and said.
        final others = checkOwners.difference(scope.serverOwnerIds);
        if (others.isNotEmpty) {
          notCovered = await _local.count(
            LocalSearchRequest(
              query: _albumsOnly(query),
              ownerIds: others,
              currentUserId: scope.ownUserId,
              now: _now(),
            ),
          );
        }
      }
    } catch (error, stack) {
      _log.severe('Reading the albums of a search failed', error, stack);
      return SearchBatch(
        assets: const [],
        next: SearchCursor(SearchPlanKind.server, page),
        kind: SearchPlanKind.server,
        stop: ScopedSearchStop.error,
        whole: whole,
        error: error,
      );
    }

    CandidateCheck? check;
    if (!query.advanced.isEmpty) {
      // The server has already applied the upstream filters. Only the extra
      // conditions are checked here, against the same kind of assets (archived or not).
      final extras = SkylabQuery(
        base: emptySearchFilter().copyWith(
          display: SearchDisplayFilters(
            isNotInAlbum: false,
            isArchive: query.base.display.isArchive,
            isFavorite: false,
          ),
        ),
        advanced: query.advanced,
      );
      final request = LocalSearchRequest(
        query: extras,
        ownerIds: checkOwners,
        currentUserId: scope.ownUserId,
        now: _now(),
      );
      check = (assetIds) => _local.filterIds(request, assetIds);
    }

    // One album: the server can limit the search to it, so that its best matches are those of
    // the album and not a handful among the best matches of everything. (Given several albums
    // the server wants assets that are in all of them, which is not what "any of these" means,
    // so those are checked on the device like every other condition.)
    final inAlbums = _inAlbums;
    final via = inAlbums != null && albums.included.length == 1 ? inAlbums(albums.included.toList()) : null;

    final result = await _server.fetch(
      filter: query.base,
      owners: scope.owners,
      startPage: page,
      check: check,
      isCancelled: isCancelled,
      via: via,
      whole: whole,
    );
    // Taken out of the search by hand (SL-005).
    final assets = query.excluded.isEmpty
        ? result.assets
        : result.assets.where((asset) => !query.excluded.contains(asset.id)).toList();

    Future<Map<String, num>?> valuesFor(SortField field) async {
      if (!sortNeedsDatabase(field)) {
        return null;
      }
      try {
        // Nothing to read for an empty batch, which is not the same as not having been able to.
        final values = <String, num>{};
        for (final ids in assets.map((asset) => asset.id).slices(_sortValueChunk)) {
          values.addAll(await _local.sortValues(checkOwners, ids, field));
        }
        return values;
      } catch (error, stack) {
        // The results are still right; only their order falls back to the server's.
        _log.warning('Reading the values to sort by failed', error, stack);
        return null;
      }
    }

    final sortValues = await valuesFor(query.sort.field);
    final thenBy = query.sort == SearchSort.automatic ? null : query.thenBy;

    return SearchBatch(
      assets: assets,
      thenValues: thenBy == null ? null : await valuesFor(thenBy.field),
      next: result.nextPage == null ? null : SearchCursor(SearchPlanKind.server, result.nextPage!),
      kind: SearchPlanKind.server,
      stop: result.stop,
      scanned: result.scanned,
      restricted: restricted,
      uncoveredOwnerIds: uncovered,
      unavailableAlbumIds: albums.unavailable,
      albumAssetsNotCovered: notCovered,
      sortValues: sortValues,
      whole: whole,
      error: result.error,
    );
  }

  /// A ranked search with a relevance setting: what qualifies, the whole of it or (for a
  /// ranking shown as it comes) as far as the screen has got.
  Future<SearchBatch> _fetchRanked(
    SkylabQuery query,
    ResolvedLibraryScope scope,
    SearchCursor? cursor,
    bool Function()? isCancelled,
    bool fresh,
  ) async {
    final settings = query.effectiveRelevance!;
    final uncovered = scope.isRestricted ? scope.notServerSearchable : const <String>{};
    final restricted = scope.isRestricted || !query.advanced.isEmpty;
    // A ranking in the server's own order and without a cut can be shown as it comes. Everything
    // else is put in order, or ends somewhere, and is shown when it is all there.
    final asItComes = query.sort == SearchSort.automatic && settings.preset == RelevancePreset.unrestricted;
    SearchBatch nothing({Set<String> unavailableAlbumIds = const {}}) => SearchBatch(
      assets: const [],
      next: null,
      kind: SearchPlanKind.server,
      stop: ScopedSearchStop.exhausted,
      restricted: true,
      uncoveredOwnerIds: uncovered,
      unavailableAlbumIds: unavailableAlbumIds,
      replaces: true,
      whole: !asItComes,
    );
    if (scope.isRestricted && scope.serverOwnerIds.isEmpty) {
      return nothing();
    }

    final _Albums albums;
    final Set<String> checkOwners;
    try {
      albums = await _albumsOf(query);
      if (albums.nothingToSearch) {
        return nothing(unavailableAlbumIds: albums.unavailable);
      }
      checkOwners = await _ownersFor(scope, albums, scope.serverOwnerIds);
    } catch (error, stack) {
      _log.severe('Reading the albums of a search failed', error, stack);
      return SearchBatch(
        assets: const [],
        next: cursor ?? const SearchCursor(SearchPlanKind.server, 1),
        kind: SearchPlanKind.server,
        stop: ScopedSearchStop.error,
        whole: !asItComes,
        error: error,
      );
    }

    CandidateCheck? check;
    if (!query.advanced.isEmpty) {
      final request = LocalSearchRequest(
        query: SkylabQuery(
          base: emptySearchFilter().copyWith(
            display: SearchDisplayFilters(
              isNotInAlbum: false,
              isArchive: query.base.display.isArchive,
              isFavorite: false,
            ),
          ),
          advanced: query.advanced,
        ),
        ownerIds: checkOwners,
        currentUserId: scope.ownUserId,
        now: _now(),
      );
      check = (assetIds) => _local.filterIds(request, assetIds);
    }

    final take = asItComes ? (cursor?.take ?? rankedScreenful) : null;
    // The server limits the search to the albums itself, to any of them, and then covers
    // what every member put into them.
    final request = rankedRequestFor(query, albums: (included: albums.included, excluded: albums.excluded));
    final result = await _ranked!.run(
      account: _account?.call() ?? scope.ownUserId,
      request: request,
      settings: settings,
      owners: scope.owners,
      check: check,
      // What "unrelated" looks like for the search is measured on the whole library the
      // server searches for this account, whatever part of it the search itself is limited to.
      sample: (count, {required archive}) =>
          _local.sampleIds({scope.ownUserId, ...scope.searchablePartnerIds}, count, archive: archive),
      // The picture a search looks for the likes of is the question, not one of the answers.
      excluded: {...query.excluded, ?request.assetId},
      take: take,
      limit: cursor?.limit,
      fresh: fresh && cursor == null,
      isCancelled: isCancelled,
    );

    // The server refuses a picture it does not have, or that is not this account's to see,
    // before it searches anything. That is an answer, not a failure to try again: the search
    // has nothing to look for, and nothing else is looked for in its place.
    final refused = result.error;
    if (result.stop == RankedStop.error &&
        request.assetId != null &&
        result.scanned == 0 &&
        refused is api.ApiException &&
        (refused.code == 400 || refused.code == 404)) {
      return SearchBatch(
        assets: const [],
        next: null,
        kind: SearchPlanKind.server,
        stop: ScopedSearchStop.exhausted,
        restricted: restricted,
        uncoveredOwnerIds: uncovered,
        unavailableAlbumIds: albums.unavailable,
        replaces: true,
        referenceUnavailable: true,
        whole: !asItComes,
      );
    }

    Future<Map<String, num>?> valuesFor(SortField field) async {
      if (!sortNeedsDatabase(field)) {
        return null;
      }
      try {
        final values = <String, num>{};
        for (final ids in result.assets.map((asset) => asset.id).slices(_sortValueChunk)) {
          values.addAll(await _local.sortValues(checkOwners, ids, field));
        }
        return values;
      } catch (error, stack) {
        // The results are still right; only their order falls back to the ranking.
        _log.warning('Reading the values to sort by failed', error, stack);
        return null;
      }
    }

    final SearchCursor? next = switch (result.stop) {
      RankedStop.enough => SearchCursor(
        SearchPlanKind.server,
        1,
        take: (take ?? result.assets.length) + rankedScreenful,
      ),
      // More candidates, when the person asks for them: twice as many as were looked at.
      RankedStop.limit ||
      RankedStop.budget => SearchCursor(SearchPlanKind.server, 1, take: take, limit: result.limit * 2),
      RankedStop.error => cursor ?? const SearchCursor(SearchPlanKind.server, 1),
      RankedStop.boundary || RankedStop.exhausted || RankedStop.cancelled => null,
    };
    return SearchBatch(
      assets: result.assets,
      next: next,
      kind: SearchPlanKind.server,
      stop: switch (result.stop) {
        RankedStop.boundary || RankedStop.exhausted => ScopedSearchStop.exhausted,
        RankedStop.enough => ScopedSearchStop.enough,
        RankedStop.limit || RankedStop.budget => ScopedSearchStop.budget,
        RankedStop.cancelled => ScopedSearchStop.cancelled,
        RankedStop.error => ScopedSearchStop.error,
      },
      scanned: result.scanned,
      restricted: restricted,
      uncoveredOwnerIds: uncovered,
      unavailableAlbumIds: albums.unavailable,
      sortValues: await valuesFor(query.sort.field),
      thenValues: query.thenBy == null ? null : await valuesFor(query.thenBy!.field),
      ranks: result.ranks,
      relevance: result.report,
      weaker: result.weaker,
      replaces: true,
      whole: !asItComes,
      error: result.error,
    );
  }

  /// Which of the albums [query] names the database still holds.
  Future<_Albums> _albumsOf(SkylabQuery query) async {
    final organisation = query.advanced.organisation;
    final included = {for (final album in organisation.albumsAny) album.id};
    final excluded = {for (final album in organisation.albumsNone) album.id};
    if (included.isEmpty && excluded.isEmpty) {
      return const _Albums();
    }
    final known = (await _local.albums()).keys.toSet();
    return _Albums(
      included: included.intersection(known),
      excluded: excluded.intersection(known),
      unavailable: {...included, ...excluded}.difference(known),
      nothingToSearch: included.isNotEmpty && included.intersection(known).isEmpty,
    );
  }

  /// Whose assets a search may return. Chosen libraries are exactly that. With
  /// all libraries shown, a search that is limited to albums also covers what
  /// other members put into those albums: being able to open an album is what
  /// gives access to its assets, as on the album's own page and in the server's
  /// own album search.
  Future<Set<String>> _ownersFor(ResolvedLibraryScope scope, _Albums albums, Set<String> owners) async {
    if (scope.isRestricted || albums.included.isEmpty) {
      return owners;
    }
    return {...owners, ...await _local.albumOwnerIds(albums.included)};
  }

  /// [query] reduced to its album conditions.
  SkylabQuery _albumsOnly(SkylabQuery query) => SkylabQuery(
    base: emptySearchFilter().copyWith(
      display: SearchDisplayFilters(isNotInAlbum: false, isArchive: query.base.display.isArchive, isFavorite: false),
    ),
    advanced: AdvancedCriteria(
      organisation: OrganisationCriteria(
        albumsAny: query.advanced.organisation.albumsAny,
        albumsNone: query.advanced.organisation.albumsNone,
      ),
    ),
  );
}

/// The albums of one search, checked against the database.
class _Albums {
  /// The albums the search is limited to that exist.
  final Set<String> included;

  /// The albums whose assets the search leaves out that exist.
  final Set<String> excluded;

  /// Albums the search names, to include or to exclude, that do not exist (any more).
  final Set<String> unavailable;

  /// The search is limited to albums and none of them exists.
  final bool nothingToSearch;

  const _Albums({
    this.included = const {},
    this.excluded = const {},
    this.unavailable = const {},
    this.nothingToSearch = false,
  });
}

/// Collects the batches of one search into the list a results screen shows.
///
/// Offset paging can repeat an asset when the library changes between requests.
/// Only the same asset ID counts as a repeat: equal pictures under different
/// owners are distinct results.
class SearchAccumulator {
  List<RemoteAsset> _results = const [];
  final Set<String> _seenIds = {};
  SearchCursor? _cursor;
  bool _started = false;
  ScopedSearchStatus _status = const ScopedSearchStatus();

  /// What the database says about the results, for orders they cannot be put in by themselves,
  /// and whether it has been read at all.
  final Map<String, num> _sortValues = {};
  bool _hasSortValues = false;
  final Map<String, num> _thenValues = {};
  bool _hasThenValues = false;

  /// The places of the results in the server's ranking, for a ranked search that has them.
  Map<String, int>? _ranks;

  /// The place of [assetId] in the server's ranking (1 is the best match), if it is known.
  int? rankOf(String assetId) => _ranks?[assetId];

  /// What follows the results of a ranked search in the ranking, best first.
  List<RemoteAsset> _weaker = const [];

  List<RemoteAsset> get results => _results;

  SearchCursor? get cursor => _cursor;

  ScopedSearchStatus get status => _status;

  /// Whether another fetch could bring more results.
  bool get hasMore => !_started || _cursor != null;

  /// Whether more results may be fetched because the user reached the end of
  /// the list. Not for results that were fetched as a whole and put in order:
  /// more of those would be sorted in among what is already on screen, so they
  /// come when asked for only.
  ///
  /// Nor past a candidate limit: looking at more than the search was told to is asked for.
  bool get continuesOnScroll => hasMore && !_status.whole && !(_status.relevance?.stoppedAtLimit ?? false);

  void reset() {
    _results = const [];
    _seenIds.clear();
    _sortValues.clear();
    _hasSortValues = false;
    _thenValues.clear();
    _hasThenValues = false;
    _ranks = null;
    _weaker = const [];
    _cursor = null;
    _started = false;
    _status = const ScopedSearchStatus();
  }

  /// Records that the scope cannot be searched. Nothing was requested, and what
  /// was found while it could be searched goes: it may belong to a library that
  /// is no longer shared.
  void applyProblem(ScopeProblem problem, {required bool ranked}) {
    _results = const [];
    _seenIds.clear();
    _weaker = const [];
    _started = true;
    _cursor = null;
    _status = ScopedSearchStatus(restricted: true, smart: ranked, problem: problem);
  }

  void apply(SearchBatch batch, {required SkylabQuery query}) {
    _started = true;
    _cursor = batch.next;
    if (batch.replaces) {
      // The batch is the list as it now stands, not what follows the batches before.
      _seenIds.clear();
      _results = const [];
    }
    final fresh = batch.assets.where((asset) => _seenIds.add(asset.id));
    var results = [..._results, ...fresh];
    _ranks = batch.ranks ?? (batch.replaces ? null : _ranks);
    if (batch.replaces) {
      _weaker = batch.weaker;
    }

    // The device's database returns results in the asked order. Server results
    // come in the server's order and can only be re-ordered among themselves.
    var sortedOnDevice = false;
    var sortUnavailable = false;
    if (batch.kind == SearchPlanKind.server && query.sort != SearchSort.automatic) {
      final values = batch.sortValues;
      if (values != null) {
        _sortValues.addAll(values);
        _hasSortValues = true;
      }
      final thenValues = batch.thenValues;
      if (thenValues != null) {
        _thenValues.addAll(thenValues);
        _hasThenValues = true;
      }
      final comparator = deviceComparator(
        query.sort,
        values: _hasSortValues ? _sortValues : null,
        thenBy: query.thenBy,
        thenValues: _hasThenValues ? _thenValues : null,
        ranks: _ranks,
      );
      if (comparator != null) {
        results = results..sort(comparator);
        sortedOnDevice = true;
      } else {
        // The values to order by could not be read: the server's order stands.
        sortUnavailable = true;
      }
    }
    _results = results;
    _status = ScopedSearchStatus(
      lastStop: batch.stop,
      scanned: batch.replaces ? batch.scanned : _status.scanned + batch.scanned,
      found: results.length,
      restricted: batch.restricted,
      smart: query.base.isRanked,
      local: batch.kind == SearchPlanKind.local,
      total: batch.total ?? _status.total,
      uncoveredOwnerIds: batch.uncoveredOwnerIds,
      sortedOnDevice: sortedOnDevice,
      sortUnavailable: sortUnavailable,
      whole: batch.whole,
      unavailableAlbumIds: batch.unavailableAlbumIds,
      // Counted with the first batch of a search and kept for the following ones.
      albumAssetsNotCovered: batch.albumAssetsNotCovered > 0
          ? batch.albumAssetsNotCovered
          : (batch.replaces ? 0 : _status.albumAssetsNotCovered),
      relevance: batch.relevance,
      weaker: _weaker,
      referenceUnavailable: batch.referenceUnavailable,
    );
  }
}
