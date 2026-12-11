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
// See docs/skylab/advanced-search.md.

import 'package:collection/collection.dart';
import 'package:flutter/foundation.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:logging/logging.dart';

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

  const SearchCursor(this.kind, this.position);

  @override
  bool operator ==(Object other) => other is SearchCursor && other.kind == kind && other.position == position;

  @override
  int get hashCode => Object.hash(kind, position);

  @override
  String toString() => 'SearchCursor(${kind.name} $position)';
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
/// value last in both directions, equal assets newest first and then by ID.
Comparator<RemoteAsset>? deviceComparator(SearchSort sort, {Map<String, num>? values}) {
  int byIdentity(RemoteAsset a, RemoteAsset b) {
    final newest = b.createdAt.compareTo(a.createdAt);
    return newest != 0 ? newest : a.id.compareTo(b.id);
  }

  Comparator<RemoteAsset> by<T extends Comparable<Object>>(T? Function(RemoteAsset asset) value) => (a, b) {
    final left = value(a);
    final right = value(b);
    if (left == null || right == null) {
      return left == right ? byIdentity(a, b) : (left == null ? 1 : -1);
    }
    final order = sort.descending ? right.compareTo(left) : left.compareTo(right);
    return order != 0 ? order : byIdentity(a, b);
  };

  switch (sort.field) {
    case SortField.automatic:
      return null;
    case SortField.fileSize:
    case SortField.rating:
    case SortField.modified:
      return values == null ? null : by<num>((asset) => values[asset.id]);
    case SortField.taken:
      return sort.descending ? byIdentity : (a, b) => byIdentity(b, a);
    case SortField.uploaded:
      return by<num>((asset) => asset.uploadedAt?.millisecondsSinceEpoch);
    case SortField.fileName:
      return by<String>((asset) => asset.name.toLowerCase());
    case SortField.resolution:
      return by<num>((asset) => asset.width == null || asset.height == null ? null : asset.width! * asset.height!);
    case SortField.duration:
      return by<num>((asset) => (asset.durationMs ?? 0) == 0 ? null : asset.durationMs);
  }
}

class SkylabSearchExecutor {
  /// Rows read from the device's database per batch.
  static const localPageSize = 500;

  /// Asset IDs per database request when values to order by are read.
  static const _sortValueChunk = 2000;

  final ScopedSearchService _server;
  final LocalAssetSearch _local;
  final DateTime Function() _now;

  /// A way of asking the server that limits the search to one album. Without it
  /// the server is asked about everything and the album is checked on the device.
  final SearchPageFetcher Function(List<String> albumIds)? _inAlbums;
  final _log = Logger('SkylabSearchExecutor');

  SkylabSearchExecutor({required this._server, required this._local, this._now = DateTime.now, this._inAlbums});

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
  /// The caller must not call this for an empty query or for a scope with a problem.
  Future<SearchBatch> fetch({
    required SkylabQuery query,
    required ResolvedLibraryScope scope,
    SearchCursor? cursor,
    bool Function()? isCancelled,
  }) {
    final kind = cursor?.kind ?? planFor(query, scope);
    return kind == SearchPlanKind.local
        ? _fetchLocal(query, scope, cursor?.position ?? 0, isCancelled)
        : _fetchServer(query, scope, cursor?.position ?? 1, isCancelled);
  }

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

    Map<String, num>? sortValues;
    if (sortNeedsDatabase(query.sort.field)) {
      try {
        // Nothing to read for an empty batch, which is not the same as not having been able to.
        final values = <String, num>{};
        for (final ids in result.assets.map((asset) => asset.id).slices(_sortValueChunk)) {
          values.addAll(await _local.sortValues(checkOwners, ids, query.sort.field));
        }
        sortValues = values;
      } catch (error, stack) {
        // The results are still right; only their order falls back to the server's.
        _log.warning('Reading the values to sort by failed', error, stack);
      }
    }

    return SearchBatch(
      assets: result.assets,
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

  /// Albums the search names, to include or to exclude, that do not exist (any more).
  final Set<String> unavailable;

  /// The search is limited to albums and none of them exists.
  final bool nothingToSearch;

  const _Albums({this.included = const {}, this.unavailable = const {}, this.nothingToSearch = false});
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

  List<RemoteAsset> get results => _results;

  SearchCursor? get cursor => _cursor;

  ScopedSearchStatus get status => _status;

  /// Whether another fetch could bring more results.
  bool get hasMore => !_started || _cursor != null;

  /// Whether more results may be fetched because the user reached the end of
  /// the list. Not for results that were fetched as a whole and put in order:
  /// more of those would be sorted in among what is already on screen, so they
  /// come when asked for only.
  bool get continuesOnScroll => hasMore && !_status.whole;

  void reset() {
    _results = const [];
    _seenIds.clear();
    _sortValues.clear();
    _hasSortValues = false;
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
    _started = true;
    _cursor = null;
    _status = ScopedSearchStatus(restricted: true, smart: ranked, problem: problem);
  }

  void apply(SearchBatch batch, {required SkylabQuery query}) {
    _started = true;
    _cursor = batch.next;
    final fresh = batch.assets.where((asset) => _seenIds.add(asset.id));
    var results = [..._results, ...fresh];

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
      final comparator = deviceComparator(query.sort, values: _hasSortValues ? _sortValues : null);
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
      scanned: _status.scanned + batch.scanned,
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
          : _status.albumAssetsNotCovered,
    );
  }
}
