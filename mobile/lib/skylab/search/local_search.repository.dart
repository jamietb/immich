// SL-002 / SL-003 / SL-004 – searching the app's own database.
//
// Runs the statements of local_search.sql.dart against the Drift database and
// turns the rows into the app's objects. One statement per call. The statement
// does all the selecting, ordering and counting, so a count is always the
// count of what a page or a timeline returns.

import 'dart:math' as math;

import 'package:drift/drift.dart';
import 'package:immich_mobile/data/db/main/database.dart';
import 'package:immich_mobile/data/db/main/table/remote/asset.dart';
import 'package:immich_mobile/data/db/util/datetime_clamp_type.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/timeline.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/skylab/locate/locate_model.dart';
import 'package:immich_mobile/skylab/perf/steady_watch.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/local_search.sql.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

/// What a file extension offered in the filter sheet looks like (the same rule stored searches are held to).
final _extension = RegExp(r'^[a-z0-9]{1,10}$');

class DriftLocalAssetSearch implements LocalAssetSearch {
  final Drift _db;

  const DriftLocalAssetSearch(this._db);

  @override
  Future<List<RemoteAsset>> page(LocalSearchRequest request, {required int offset, required int limit}) {
    final statement = limit <= 0 ? null : searchPageSql(request, offset: math.max(0, offset), limit: limit);
    return _assets(statement, request.ownerIds);
  }

  @override
  Future<int> count(LocalSearchRequest request) async {
    final statement = searchCountSql(request);
    if (statement == null) {
      return 0;
    }
    return _select(statement).map((row) => row.read<int>('asset_count')).getSingle();
  }

  @override
  Future<Set<String>> filterIds(LocalSearchRequest request, Iterable<String> assetIds) async {
    final statement = searchFilterIdsSql(request, assetIds);
    if (statement == null) {
      return const {};
    }
    final ids = await _select(statement).map((row) => row.read<String>('id')).get();
    return ids.toSet();
  }

  @override
  Future<SearchFacets> facets(Set<String> ownerIds) async {
    final statement = searchFacetsSql(ownerIds);
    if (statement == null) {
      return const SearchFacets();
    }
    final rows = await _select(statement).get();
    final counts = <String, Map<String, int>>{};
    for (final row in rows) {
      counts.putIfAbsent(row.read<String>('facet'), () => {})[row.read<String>('value')] = row.read<int>('asset_count');
    }

    // By name, whatever the case of the letters ("samsung" next to "Sony").
    List<String> names(String facet) => (counts[facet]?.keys.toList() ?? <String>[])
      ..sort((a, b) {
        final order = a.toLowerCase().compareTo(b.toLowerCase());
        return order != 0 ? order : a.compareTo(b);
      });

    // The most frequent first, then by name.
    final extensions = [
      for (final MapEntry(key: extension, value: count) in (counts[SearchFacetKind.extension] ?? const {}).entries)
        if (_extension.hasMatch(extension)) (extension, count),
    ]..sort((a, b) => a.$2 != b.$2 ? b.$2.compareTo(a.$2) : a.$1.compareTo(b.$1));
    return SearchFacets(
      makes: names(SearchFacetKind.make),
      models: names(SearchFacetKind.model),
      lenses: names(SearchFacetKind.lens),
      countries: names(SearchFacetKind.country),
      states: names(SearchFacetKind.state),
      cities: names(SearchFacetKind.city),
      extensions: [for (final (extension, _) in extensions) extension],
    );
  }

  @override
  TimelineQuery timeline(
    LocalSearchRequest request, {
    required GroupAssetsBy groupBy,
    required TimelineOrigin origin,
    bool collapseStacks = false,
  }) => (
    bucketSource: () => _watchBuckets(request, groupBy: groupBy, collapseStacks: collapseStacks),
    assetSource: (offset, count) {
      final statement = count <= 0
          ? null
          : searchTimelineAssetsSql(request, collapseStacks: collapseStacks, offset: math.max(0, offset), limit: count);
      return _assets(statement, request.ownerIds);
    },
    origin: origin,
  );

  @override
  Future<List<ScopedPlace>> places(Set<String> ownerIds) async {
    final statement = searchPlacesSql(ownerIds);
    if (statement == null) {
      return const [];
    }
    return _select(
      statement,
    ).map((row) => ScopedPlace(city: row.read<String>('city'), assetId: row.read<String>('asset_id'))).get();
  }

  @override
  Future<List<String>> sampleIds(Set<String> ownerIds, int count, {bool archive = false}) async {
    final statement = searchSampleIdsSql(ownerIds, count, archive: archive);
    if (statement == null) {
      return const [];
    }
    return _select(statement).map((row) => row.read<String>('id')).get();
  }

  @override
  Future<Set<String>> personIdsIn(Set<String> ownerIds) async {
    final statement = searchPersonIdsSql(ownerIds);
    if (statement == null) {
      return const {};
    }
    final ids = await _select(statement).map((row) => row.read<String>('person_id')).get();
    return ids.toSet();
  }

  @override
  Future<Map<String, String>> albums() => _albums().get().then(_byId);

  @override
  Stream<Map<String, String>> watchAlbums() => _albums().watch().map(_byId);

  Selectable<(String, String)> _albums() =>
      _select(searchAlbumsSql()).map((row) => (row.read<String>('id'), row.read<String>('name')));

  static Map<String, String> _byId(List<(String, String)> rows) => {for (final (id, name) in rows) id: name};

  @override
  Future<Set<String>> albumOwnerIds(Set<String> albumIds) async {
    final statement = searchAlbumOwnersSql(albumIds);
    if (statement == null) {
      return const {};
    }
    final owners = await _select(statement).map((row) => row.read<String>('owner_id')).get();
    return owners.toSet();
  }

  @override
  Future<Map<String, num>> sortValues(Set<String> ownerIds, Iterable<String> assetIds, SortField field) async {
    final statement = searchSortValuesSql(ownerIds, assetIds, field);
    if (statement == null) {
      return const {};
    }
    final rows = await _select(statement).map((row) => (row.read<String>('id'), row.read<double>('sort_value'))).get();
    return {for (final (id, value) in rows) id: value};
  }

  @override
  Future<List<AssetPlacement>> placements(Set<String> ownerIds, String assetId) async {
    final statement = searchPlacementSql(ownerIds, assetId);
    if (statement == null) {
      return const [];
    }
    final rows = await _select(statement)
        .map(
          (row) => AssetPlacement(
            assetId: row.read<String>('id'),
            ownerId: row.read<String>('owner_id'),
            visibility: AssetVisibility.values[row.read<int>('visibility')],
            trashed: row.read<bool>('trashed'),
            day: row.readNullable<String>('group_date'),
            createdAt: row.readWithType<DateTime>(clampedDateTime, 'created_at'),
            stackPrimaryId: row.readNullable<String>('primary_id'),
          ),
        )
        .get();
    // As everywhere here: the statement named the owners, and a mistake in it shows nothing.
    return rows.where((row) => ownerIds.contains(row.ownerId)).toList(growable: false);
  }

  @override
  Future<DevicePlacement?> devicePlacement(String localId) {
    if (localId.isEmpty) {
      return Future.value(null);
    }
    return _db
        .customSelect(
          'SELECT id, group_date, created_at FROM local_asset_entity WHERE id = ?1',
          variables: [Variable<String>(localId)],
          readsFrom: {_db.localAssetEntity},
        )
        .map(
          (row) => DevicePlacement(
            localId: row.read<String>('id'),
            day: row.readNullable<String>('group_date'),
            createdAt: row.readWithType<DateTime>(clampedDateTime, 'created_at'),
          ),
        )
        .getSingleOrNull();
  }

  Stream<List<Bucket>> _watchBuckets(
    LocalSearchRequest request, {
    required GroupAssetsBy groupBy,
    required bool collapseStacks,
  }) {
    final statement = searchBucketsSql(request, groupBy: groupBy, collapseStacks: collapseStacks);
    if (statement == null) {
      return Stream.value(const []);
    }
    if (groupBy == GroupAssetsBy.none) {
      return _select(statement).map((row) => row.read<int>('asset_count')).watchSingle().map(_singleBucket);
    }
    // SL-006: a query that a sync cannot keep restarting (see perf/steady_watch.dart). The tables
    // are those the statement reads, as for `watch()`.
    return _select(statement)
        .map<Bucket>(
          (row) =>
              TimeBucket(date: _bucketDate(row.read<String>('bucket_date')), assetCount: row.read<int>('asset_count')),
        )
        .steady(
          _db,
          tables: [for (final table in statement.tables) _table(table) as TableInfo],
          name: 'timeline.buckets.scoped',
        );
  }

  Future<List<RemoteAsset>> _assets(SearchStatement? statement, Set<String> ownerIds) async {
    if (statement == null) {
      return const [];
    }
    final assets = await _select(statement).map((row) => _db.remoteAssetEntity.map(row.data).toDto()).get();
    // The statement has already restricted the owners. Checking once more costs
    // nothing and means a mistake in a statement can never show someone else's photo.
    return assets.where((asset) => ownerIds.contains(asset.ownerId)).toList(growable: false);
  }

  Selectable<QueryRow> _select(SearchStatement statement) => _db.customSelect(
    statement.sql,
    variables: statement.variables,
    readsFrom: {for (final table in statement.tables) _table(table)},
  );

  ResultSetImplementation<dynamic, dynamic> _table(SearchTable table) => switch (table) {
    SearchTable.asset => _db.remoteAssetEntity,
    SearchTable.exif => _db.remoteExifEntity,
    SearchTable.face => _db.assetFaceEntity,
    SearchTable.person => _db.personEntity,
    SearchTable.albumAsset => _db.remoteAlbumAssetEntity,
    SearchTable.stack => _db.stackEntity,
    SearchTable.album => _db.remoteAlbumEntity,
  };
}

/// As upstream's timelines do without grouping: one bucket for everything, none for nothing.
List<Bucket> _singleBucket(int count) => count == 0 ? const [] : [Bucket(assetCount: count)];

/// The device-local start of the day (`yyyy-MM-dd`) or month (`yyyy-MM`) a bucket stands for.
DateTime _bucketDate(String value) {
  final parts = value.split('-').map(int.parse).toList();
  return DateTime(parts[0], parts[1], parts.length > 2 ? parts[2] : 1);
}
