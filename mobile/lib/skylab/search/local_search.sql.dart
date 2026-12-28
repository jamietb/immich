// SL-002 / SL-003 / SL-004 – the SQL of a search in the app's own database.
//
// Turns a [LocalSearchRequest] into SQLite statements. Nothing here touches the
// database: local_search.repository.dart runs what this file builds, so every
// rule of a search can be read in one place.
//
// What holds for every statement built here:
//   * the owner restriction is always part of it, and a request without owners
//     gives no statement at all. The asset table also holds assets of former
//     partners and of other members of shared albums;
//   * every value that comes from the request is bound as a numbered parameter
//     (`?1`, `?2` …). The only things written into the SQL text are the column
//     names and enum indexes of this file, never text the user typed;
//   * conditions are complete, parenthesised booleans joined with AND, so a
//     condition can only narrow a search;
//   * a condition on a value an asset does not have is not met. SQL's NULL
//     does that by itself while a condition is used as it stands, but NOT turns
//     NULL into NULL, not into true: every condition that can be negated is
//     therefore written so that it is never NULL (COALESCE, IS NULL, EXISTS).

import 'dart:convert';
import 'dart:math' as math;

import 'package:drift/drift.dart';
import 'package:flutter/foundation.dart';
import 'package:immich_mobile/data/db/util/datetime_clamp_type.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/timeline.model.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/date_criterion.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/utils/option.dart';

/// The tables a statement reads. A watched statement runs again when one of them changes.
enum SearchTable { asset, exif, face, person, albumAsset, stack, album }

/// A statement, the values of its numbered parameters (`?1` is `variables[0]`)
/// and the tables it reads.
@immutable
class SearchStatement {
  final String sql;
  final List<Variable<Object>> variables;
  final Set<SearchTable> tables;

  const SearchStatement({required this.sql, required this.variables, required this.tables});

  @override
  String toString() => sql;
}

/// Names of the facet rows of [searchFacetsSql].
abstract final class SearchFacetKind {
  static const make = 'make';
  static const model = 'model';
  static const lens = 'lens';
  static const country = 'country';
  static const state = 'state';
  static const city = 'city';
  static const extension = 'extension';
}

/// [text] with the wildcards of LIKE made literal, for use with `ESCAPE '\'`.
String escapeLike(String text) => text.replaceAllMapped(RegExp(r'[\\%_]'), (match) => '\\${match[0]}');

/// The matching assets in the query's order. Columns: those of `remote_asset_entity`.
SearchStatement? searchPageSql(LocalSearchRequest request, {required int offset, required int limit}) {
  if (request.ownerIds.isEmpty) {
    return null;
  }
  final sql = _Builder();
  final where = sql.all(sql.conditions(request));
  // A second order belongs to an order that was chosen; after the default one it says nothing.
  final thenBy = request.query.sort == SearchSort.automatic ? null : request.query.thenBy;
  final order = sql.orderBy(request.query.effectiveSort, thenBy: thenBy);
  return sql.statement(
    'SELECT rae.* ${sql.from()} WHERE $where ORDER BY $order LIMIT ${sql.integer(limit)} OFFSET ${sql.integer(offset)}',
  );
}

/// How many assets match. Column: `asset_count`.
SearchStatement? searchCountSql(LocalSearchRequest request) {
  if (request.ownerIds.isEmpty) {
    return null;
  }
  final sql = _Builder();
  final where = sql.all(sql.conditions(request));
  return sql.statement('SELECT COUNT(*) AS asset_count ${sql.from()} WHERE $where');
}

/// The members of [assetIds] that match. Column: `id`.
SearchStatement? searchFilterIdsSql(LocalSearchRequest request, Iterable<String> assetIds) {
  final ids = assetIds.toSet();
  if (request.ownerIds.isEmpty || ids.isEmpty) {
    return null;
  }
  final sql = _Builder();
  final where = sql.all([
    ...sql.conditions(request),
    // One JSON array however many IDs there are: no limit on the number of parameters applies.
    'rae.id IN (SELECT value FROM json_each(${sql.text(jsonEncode(ids.toList()))}))',
  ]);
  return sql.statement('SELECT rae.id AS id ${sql.from()} WHERE $where');
}

/// The buckets of a timeline of the matching assets, newest first. Columns:
/// `bucket_date` (`yyyy-MM-dd`, or `yyyy-MM` for months) and `asset_count`;
/// with [GroupAssetsBy.none] a single row with only `asset_count`.
SearchStatement? searchBucketsSql(
  LocalSearchRequest request, {
  required GroupAssetsBy groupBy,
  required bool collapseStacks,
}) {
  if (request.ownerIds.isEmpty) {
    return null;
  }
  final sql = _Builder();
  final timeline = _TimelineOrder.of(request.query);
  final where = sql.all(sql.timelineConditions(request, timeline, collapseStacks: collapseStacks));
  if (groupBy == GroupAssetsBy.none) {
    return sql.statement('SELECT COUNT(*) AS asset_count ${sql.from()} WHERE $where');
  }
  final bucket = groupBy == GroupAssetsBy.month ? 'SUBSTR(${timeline.day}, 1, 7)' : timeline.day;
  return sql.statement(
    'SELECT $bucket AS bucket_date, COUNT(*) AS asset_count ${sql.from()} WHERE $where '
    'GROUP BY bucket_date ORDER BY bucket_date DESC',
  );
}

/// The assets of the timeline whose buckets [searchBucketsSql] counts: the same
/// rows, in the order of those buckets. Columns: those of `remote_asset_entity`.
SearchStatement? searchTimelineAssetsSql(
  LocalSearchRequest request, {
  required bool collapseStacks,
  required int offset,
  required int limit,
}) {
  if (request.ownerIds.isEmpty) {
    return null;
  }
  final sql = _Builder();
  final timeline = _TimelineOrder.of(request.query);
  final where = sql.all(sql.timelineConditions(request, timeline, collapseStacks: collapseStacks));
  return sql.statement(
    'SELECT rae.* ${sql.from()} WHERE $where ORDER BY ${timeline.order} '
    'LIMIT ${sql.integer(limit)} OFFSET ${sql.integer(offset)}',
  );
}

/// The distinct camera, lens and place names and the file extensions among the
/// timeline-visible assets of [ownerIds]. Columns: `facet` (a [SearchFacetKind]),
/// `value` and `asset_count`.
SearchStatement? searchFacetsSql(Set<String> ownerIds) {
  if (ownerIds.isEmpty) {
    return null;
  }
  final sql = _Builder();
  const columns = {
    SearchFacetKind.make: 'make',
    SearchFacetKind.model: 'model',
    SearchFacetKind.lens: 'lens',
    SearchFacetKind.country: 'country',
    SearchFacetKind.state: 'state',
    SearchFacetKind.city: 'city',
  };
  final selected = ['rae.name AS name', for (final column in columns.values) '${sql.exif(column)} AS $column'];
  final where = sql.all(sql.scope(ownerIds, archive: false));
  // The assets are read once; each list is then a small GROUP BY over that set.
  // `<> ''` also leaves out NULL.
  String list(String kind, String value, String source) =>
      "SELECT '$kind' AS facet, $value AS value, COUNT(*) AS asset_count FROM $source "
      "WHERE $value <> '' GROUP BY $value";
  final lists = [
    for (final MapEntry(key: kind, value: column) in columns.entries) list(kind, column, 'scoped'),
    list(SearchFacetKind.extension, 'extension', '(SELECT ${_extensionOf('name')} AS extension FROM scoped)'),
  ];
  return sql.statement(
    'WITH scoped AS MATERIALIZED (SELECT ${selected.join(', ')} ${sql.from()} WHERE $where) ${lists.join(' UNION ALL ')}',
  );
}

/// One row per city among the timeline-visible assets of [ownerIds], by name,
/// with the most recent asset taken there. Columns: `city` and `asset_id`.
SearchStatement? searchPlacesSql(Set<String> ownerIds) {
  if (ownerIds.isEmpty) {
    return null;
  }
  final sql = _Builder();
  final city = sql.exif('city');
  final where = sql.all([...sql.scope(ownerIds, archive: false), '$city IS NOT NULL']);
  // SQLite takes the other columns of a row with a single MAX() from the row that holds the maximum.
  return sql.statement(
    'SELECT $city AS city, rae.id AS asset_id, MAX(rae.created_at) AS latest ${sql.from()} WHERE $where '
    'GROUP BY $city ORDER BY $city ASC',
  );
}

/// The people with a visible face on a timeline-visible asset of [ownerIds]. Column: `person_id`.
SearchStatement? searchPersonIdsSql(Set<String> ownerIds) {
  if (ownerIds.isEmpty) {
    return null;
  }
  final sql = _Builder();
  sql.tables.add(SearchTable.face);
  final where = sql.all([...sql.scope(ownerIds, archive: false), 'afe.person_id IS NOT NULL', _visibleFace]);
  return sql.statement(
    'SELECT DISTINCT afe.person_id AS person_id FROM asset_face_entity afe '
    'INNER JOIN remote_asset_entity rae ON rae.id = afe.asset_id WHERE $where',
  );
}

/// An even sample of the visible assets of [ownerIds] (of the archive when [archive] is set):
/// every k-th in the order of their IDs, [count] of them, or all when there are no more than
/// that. The same assets every time, until the library changes. Column: `id`.
///
/// "Even" and not "random" on purpose: an ID says nothing about what a picture shows, so
/// every k-th is as good a sample as a draw, and a search that is asked twice measures the
/// library on the same assets twice.
SearchStatement? searchSampleIdsSql(Set<String> ownerIds, int count, {required bool archive}) {
  if (ownerIds.isEmpty || count <= 0) {
    return null;
  }
  final sql = _Builder();
  final where = sql.all(sql.scope(ownerIds, archive: archive));
  final take = sql.integer(count);
  // Row n of `total` is taken when n * count / total passes a whole number: `count` rows, evenly.
  return sql.statement(
    'SELECT id FROM (SELECT rae.id AS id, ROW_NUMBER() OVER (ORDER BY rae.id) AS n, COUNT(*) OVER () AS total '
    'FROM remote_asset_entity rae WHERE $where) '
    'WHERE total <= $take OR (n * $take / total) > ((n - 1) * $take / total) ORDER BY id',
  );
}

/// Every album the database holds. Columns: `id`, `name`.
SearchStatement searchAlbumsSql() => const SearchStatement(
  sql: 'SELECT rale.id AS id, rale.name AS name FROM remote_album_entity rale',
  variables: [],
  tables: {SearchTable.album},
);

/// The owners of the assets in [albumIds]. Column: `owner_id`.
SearchStatement? searchAlbumOwnersSql(Set<String> albumIds) {
  if (albumIds.isEmpty) {
    return null;
  }
  final sql = _Builder();
  sql.tables.add(SearchTable.albumAsset);
  return sql.statement(
    'SELECT DISTINCT rae.owner_id AS owner_id FROM remote_album_asset_entity raae '
    'INNER JOIN remote_asset_entity rae ON rae.id = raae.asset_id '
    'WHERE ${sql.isIn('raae.album_id', albumIds)} AND rae.deleted_at IS NULL',
  );
}

/// What [field] orders by for each of [assetIds] owned by [ownerIds]. Columns:
/// `id` and `sort_value`, a number; assets without a value are left out. Null
/// for a field whose value the assets themselves carry.
SearchStatement? searchSortValuesSql(Set<String> ownerIds, Iterable<String> assetIds, SortField field) {
  final ids = assetIds.toSet();
  if (ownerIds.isEmpty || ids.isEmpty) {
    return null;
  }
  final sql = _Builder();
  final String? value = switch (field) {
    SortField.fileSize => sql.exif('file_size'),
    SortField.rating => sql.exif('rating'),
    SortField.modified => sql.moment('rae.updated_at'),
    _ => null,
  };
  if (value == null) {
    return null;
  }
  final where = sql.all([
    sql.isIn('rae.owner_id', ownerIds),
    'rae.id IN (SELECT value FROM json_each(${sql.text(jsonEncode(ids.toList()))}))',
    '$value IS NOT NULL',
  ]);
  return sql.statement('SELECT rae.id AS id, $value AS sort_value ${sql.from()} WHERE $where');
}

/// Where [assetId] lies, for SL-007 (View in timeline): the asset and, when it is in a stack,
/// the stack's primary asset, each only if it belongs to [ownerIds]. Columns: `id`,
/// `owner_id`, `visibility`, `trashed`, `group_date`, `created_at`, `primary_id`. Both are
/// read by their IDs: the cost does not grow with the library.
SearchStatement? searchPlacementSql(Set<String> ownerIds, String assetId) {
  if (ownerIds.isEmpty || assetId.isEmpty) {
    return null;
  }
  final sql = _Builder()..tables.add(SearchTable.stack);
  final id = sql.text(assetId);
  final primary =
      'SELECT ps.primary_asset_id FROM remote_asset_entity member '
      'INNER JOIN stack_entity ps ON ps.id = member.stack_id WHERE member.id = $id';
  final where = sql.all([sql.isIn('rae.owner_id', ownerIds), 'rae.id = $id OR rae.id = ($primary)']);
  return sql.statement(
    'SELECT rae.id AS id, rae.owner_id AS owner_id, rae.visibility AS visibility, '
    'rae.deleted_at IS NOT NULL AS trashed, rae.group_date AS group_date, rae.created_at AS created_at, '
    'se.primary_asset_id AS primary_id ${sql.from()} WHERE $where',
  );
}

// ---------------------------------------------------------------------------------------------
// Pieces of SQL without values
// ---------------------------------------------------------------------------------------------

/// Lists of this size and below are written as parameters; longer ones travel as one JSON array.
const _maxInlineValues = 50;

const _kilometresPerDegree = 111.195;

/// A face that counts: shown by the server and not removed.
const _visibleFace = 'afe.is_visible = 1 AND afe.deleted_at IS NULL';

/// Space, tab, line feed, carriage return.
const _whitespace = 'CHAR(32, 9, 10, 13)';

/// True when [expression] is NULL or holds nothing but white space. Never NULL.
String _blank(String expression) => "TRIM(COALESCE($expression, ''), $_whitespace) = ''";

/// True when [expression] is NULL or the empty text. Never NULL.
String _empty(String expression) => "COALESCE($expression, '') = ''";

/// The lower-case extension of the file name in [name]: what follows its last
/// dot. NULL when the name has no dot.
///
/// RTRIM with the name's own non-dot characters as the set to remove strips
/// everything after the last dot; what is left tells where the extension starts.
String _extensionOf(String name) =>
    "CASE WHEN INSTR($name, '.') > 0 "
    "THEN LOWER(SUBSTR($name, LENGTH(RTRIM($name, REPLACE($name, '.', ''))) + 1)) END";

/// True when the text [expression] is a plain number: digits with at most one decimal point.
String _isNumber(String expression) =>
    "($expression GLOB '*[0-9]*' AND $expression NOT GLOB '*[^0-9.]*' "
    "AND LENGTH($expression) - LENGTH(REPLACE($expression, '.', '')) <= 1)";

/// The exposure time in seconds from text such as `1/125` or `0.5`. NULL when
/// there is none or it cannot be read.
String _exposureSeconds(String column) {
  final raw = 'TRIM($column)';
  final slash = "INSTR($raw, '/')";
  final numerator = 'SUBSTR($raw, 1, $slash - 1)';
  final denominator = 'SUBSTR($raw, $slash + 1)';
  return '(CASE '
      'WHEN $slash = 0 THEN CASE WHEN ${_isNumber(raw)} THEN CAST($raw AS REAL) END '
      'WHEN ${_isNumber(numerator)} AND ${_isNumber(denominator)} AND CAST($denominator AS REAL) <> 0 '
      'THEN CAST($numerator AS REAL) / CAST($denominator AS REAL) '
      'END)';
}

String _dayText(DateTime day) =>
    '${day.year.toString().padLeft(4, '0')}-${day.month.toString().padLeft(2, '0')}-${day.day.toString().padLeft(2, '0')}';

/// The instant at which the device's clock shows the wall-clock time [wallClock].
DateTime _onDevice(DateTime wallClock) => DateTime(
  wallClock.year,
  wallClock.month,
  wallClock.day,
  wallClock.hour,
  wallClock.minute,
  wallClock.second,
  wallClock.millisecond,
).toUtc();

/// The term as typed and in other letter cases, when it has letters outside
/// ASCII. LIKE ignores the case of ASCII letters only; trying the usual
/// spellings finds "Österreich" for "österreich" all the same.
Set<String> _caseVariants(String term) {
  if (term.codeUnits.every((unit) => unit < 0x80)) {
    return {term};
  }
  final lower = term.toLowerCase();
  final capitalised = lower.replaceAllMapped(
    RegExp(r'(^|[^\p{L}\p{N}])(\p{L})', unicode: true),
    (match) => '${match[1]}${match[2]!.toUpperCase()}',
  );
  return {term, lower, term.toUpperCase(), capitalised};
}

/// How a timeline of search results is grouped and ordered.
class _TimelineOrder {
  /// The calendar day an asset is listed under, as `yyyy-MM-dd`.
  final String day;
  final String order;

  const _TimelineOrder._(this.day, this.order);

  /// By the day of upload on the device's clock.
  static const uploaded = _TimelineOrder._(
    "DATE(rae.uploaded_at, 'localtime')",
    "DATE(rae.uploaded_at, 'localtime') DESC, rae.uploaded_at DESC, rae.created_at DESC, rae.id ASC",
  );

  /// By the day the main timeline shows the asset under.
  static const taken = _TimelineOrder._('rae.group_date', 'rae.group_date DESC, rae.created_at DESC, rae.id ASC');

  static _TimelineOrder of(SkylabQuery query) => query.effectiveSort == SearchSort.uploadedNewest ? uploaded : taken;
}

// ---------------------------------------------------------------------------------------------
// The builder
// ---------------------------------------------------------------------------------------------

/// Collects the parameters and tables of one statement while its text is put together.
///
/// Parameters are numbered, so the text may be assembled in any order and a
/// value may be used in several places.
class _Builder {
  final variables = <Variable<Object>>[];
  final tables = <SearchTable>{SearchTable.asset};

  SearchStatement statement(String sql) =>
      SearchStatement(sql: sql, variables: List.unmodifiable(variables), tables: Set.unmodifiable(tables));

  String _bind(Variable<Object> variable) {
    variables.add(variable);
    return '?${variables.length}';
  }

  String text(String value) => _bind(Variable<String>(value));

  String integer(int value) => _bind(Variable<int>(value));

  String number(double value) => _bind(Variable<double>(value));

  /// A moment in time, comparable with [moment] of a column.
  String instant(DateTime value) => 'JULIANDAY(${_bind(Variable<DateTime>(value.toUtc(), clampedDateTime))})';

  /// A date-time column as a number. Date-times are stored as text, which does
  /// not compare reliably as text; Drift's own comparisons do the same.
  String moment(String column) => 'JULIANDAY($column)';

  /// A column of the EXIF row. An asset may have none: every column is then NULL.
  String exif(String column) {
    tables.add(SearchTable.exif);
    return 'rxe.$column';
  }

  String from() => [
    'FROM remote_asset_entity rae',
    if (tables.contains(SearchTable.exif)) 'LEFT JOIN remote_exif_entity rxe ON rxe.asset_id = rae.id',
    if (tables.contains(SearchTable.stack)) 'LEFT JOIN stack_entity se ON se.id = rae.stack_id',
  ].join(' ');

  /// Every one of [conditions] holds.
  String all(List<String> conditions) => conditions.isEmpty ? '1' : conditions.map((c) => '($c)').join(' AND ');

  /// At least one of [conditions] holds.
  String any(List<String> conditions) => conditions.isEmpty ? '0' : conditions.map((c) => '($c)').join(' OR ');

  /// [expression] is one of [values] (or, [negated], none of them; the expression must not be NULL then).
  String isIn(String expression, Iterable<String> values, {bool negated = false}) {
    final distinct = values.toSet();
    if (distinct.isEmpty) {
      return negated ? '1' : '0';
    }
    final list = distinct.length > _maxInlineValues
        ? 'SELECT value FROM json_each(${text(jsonEncode(distinct.toList()))})'
        : distinct.map(text).join(', ');
    return '$expression ${negated ? 'NOT IN' : 'IN'} ($list)';
  }

  String isInIntegers(String expression, Iterable<int> values) =>
      values.isEmpty ? '0' : '$expression IN (${values.toSet().map(integer).join(', ')})';

  /// The EXIF [column] lies in [range]. Null, and no join, when the range is open on both sides.
  String? exifWithin(String column, NumRange range) => range.isEmpty ? null : within(exif(column), range);

  /// [expression] lies in [range], both ends included. Null when the range is open on both sides.
  String? within(String expression, NumRange range) {
    final min = range.min;
    final max = range.max;
    if (min != null && max != null) {
      return '$expression BETWEEN ${number(min)} AND ${number(max)}';
    }
    if (min != null) {
      return '$expression >= ${number(min)}';
    }
    return max == null ? null : '$expression <= ${number(max)}';
  }

  /// One of [expressions] contains [term], whatever the case of its letters.
  /// The expressions must not be NULL.
  String contains(List<String> expressions, String term) {
    final patterns = [for (final variant in _caseVariants(term)) text('%${escapeLike(variant)}%')];
    return any([
      for (final expression in expressions)
        for (final pattern in patterns) "$expression LIKE $pattern ESCAPE '\\'",
    ]);
  }

  /// The asset has a face that counts and meets [condition].
  String face([String? condition]) {
    tables.add(SearchTable.face);
    return 'EXISTS (SELECT 1 FROM asset_face_entity afe WHERE afe.asset_id = rae.id AND $_visibleFace'
        '${condition == null ? '' : ' AND ($condition)'})';
  }

  /// The asset is in an album that meets [condition].
  /// The asset is in at least one of the albums [albumIds].
  String inAlbums(Iterable<String> albumIds) {
    tables.add(SearchTable.albumAsset);
    return 'rae.id IN (SELECT raae.asset_id FROM remote_album_asset_entity raae '
        'WHERE ${isIn('raae.album_id', albumIds)})';
  }

  String album([String? condition]) {
    tables.add(SearchTable.albumAsset);
    return 'EXISTS (SELECT 1 FROM remote_album_asset_entity raae WHERE raae.asset_id = rae.id'
        '${condition == null ? '' : ' AND ($condition)'})';
  }

  // --- conditions ----------------------------------------------------------------------------

  /// Whose assets, and which of them, a statement may see at all.
  ///
  /// With [startFromAlbum] the owner condition is written so that SQLite does not start from its
  /// index on owners (the unary plus says "do not use an index for this"): a search that is
  /// limited to albums then starts from the albums' few assets, not from the whole library.
  List<String> scope(Set<String> ownerIds, {required bool archive, bool startFromAlbum = false}) => [
    isIn(startFromAlbum ? '+rae.owner_id' : 'rae.owner_id', ownerIds),
    'rae.deleted_at IS NULL',
    'rae.visibility = ${(archive ? AssetVisibility.archive : AssetVisibility.timeline).index}',
  ];

  /// Everything [request] asks for.
  List<String> conditions(LocalSearchRequest request) {
    final base = request.query.base;
    final advanced = request.query.advanced;
    return [
      ...scope(
        request.ownerIds,
        archive: base.display.isArchive,
        startFromAlbum: advanced.organisation.albumsAny.isNotEmpty,
      ),
      ..._base(base),
      ..._keywords(advanced.keywords),
      ..._people(advanced.people, base.people.map((person) => person.id).toSet(), request.currentUserId),
      for (final date in advanced.dates) ..._date(date, request.now),
      ..._location(advanced.location),
      ..._media(advanced.media),
      ..._camera(advanced.camera),
      ..._organisation(advanced.organisation),
      // Taken out of the search by hand (SL-005). One JSON array however many there are.
      if (request.query.excluded.isNotEmpty)
        'rae.id NOT IN (SELECT value FROM json_each(${text(jsonEncode(request.query.excluded.toList()..sort()))}))',
    ];
  }

  /// [conditions] for a timeline: only assets that have the day they are listed
  /// under and, with [collapseStacks], only the primary asset of each stack.
  List<String> timelineConditions(LocalSearchRequest request, _TimelineOrder timeline, {required bool collapseStacks}) {
    if (collapseStacks) {
      tables.add(SearchTable.stack);
    }
    return [
      ...conditions(request),
      '${timeline.day} IS NOT NULL',
      if (collapseStacks) 'rae.stack_id IS NULL OR rae.id = se.primary_asset_id',
    ];
  }

  /// The filters of the upstream search screen, as the server applies them.
  /// Smart text, "similar to", text recognition and tags are the server's.
  List<String> _base(SearchFilter base) {
    final filename = base.filename;
    final description = base.description;
    final location = base.location;
    final camera = base.camera;
    final takenAfter = base.date.takenAfter;
    final takenBefore = base.date.takenBefore;
    return [
      if (filename != null && filename.isNotEmpty) contains(['rae.name'], filename),
      if (description != null && description.isNotEmpty)
        contains(["COALESCE(${exif('description')}, '')"], description),
      for (final person in base.people) face('afe.person_id = ${text(person.id)}'),
      if (location.country != null) '${exif('country')} = ${text(location.country!)}',
      if (location.state != null) '${exif('state')} = ${text(location.state!)}',
      if (location.city != null) '${exif('city')} = ${text(location.city!)}',
      if (camera.make != null) '${exif('make')} = ${text(camera.make!)}',
      if (camera.model != null) '${exif('model')} = ${text(camera.model!)}',
      if (takenAfter != null) '${moment('rae.created_at')} >= ${instant(takenAfter)}',
      if (takenBefore != null) '${moment('rae.created_at')} <= ${instant(takenBefore)}',
      ...switch (base.rating.rating) {
        None() => const <String>[],
        Some(value: null) => ['${exif('rating')} IS NULL'],
        Some(value: final stars?) => ['${exif('rating')} = ${integer(stars)}'],
      },
      if (base.display.isNotInAlbum) 'NOT ${album()}',
      if (base.display.isFavorite) 'rae.is_favorite = 1',
      if (base.mediaType != AssetType.other) 'rae.type = ${base.mediaType.index}',
    ];
  }

  List<String> _keywords(KeywordCriteria keywords) {
    String matches(String term) => contains(['rae.name', "COALESCE(${exif('description')}, '')"], term);
    // Lists, not lazy iterables: each term must be bound exactly once.
    final include = [for (final term in keywords.include) matches(term)];
    final exclude = [for (final term in keywords.exclude) matches(term)];
    return [
      if (include.isNotEmpty) keywords.includeMatch == TermMatch.all ? all(include) : any(include),
      if (exclude.isNotEmpty) 'NOT (${any(exclude)})',
    ];
  }

  List<String> _people(PeopleCriteria people, Set<String> required, String currentUserId) {
    final anyIds = people.any.map((ref) => ref.id).toSet();
    final allowed = {...required, ...anyIds};
    return [
      if (anyIds.isNotEmpty) face(isIn('afe.person_id', anyIds)),
      if (people.none.isNotEmpty) 'NOT ${face(isIn('afe.person_id', people.none.map((ref) => ref.id)))}',
      if (people.onlySelected)
        'NOT ${face(all(['afe.person_id IS NOT NULL', isIn('afe.person_id', allowed, negated: true)]))}',
      // Faces are only known for the signed-in user's own assets: of anyone
      // else's asset the app cannot say whether it shows a face.
      if (people.faces != null) 'rae.owner_id = ${text(currentUserId)}',
      ...switch (people.faces) {
        null => const <String>[],
        FacePresence.recognised => [face('afe.person_id IS NOT NULL')],
        FacePresence.unnamed => [_unnamedFace()],
        FacePresence.none => ['NOT ${face()}'],
      },
    ];
  }

  /// A face that counts and has no name: no person, or a person without one.
  String _unnamedFace() {
    tables.addAll([SearchTable.face, SearchTable.person]);
    return 'EXISTS (SELECT 1 FROM asset_face_entity afe LEFT JOIN person_entity pe ON pe.id = afe.person_id '
        'WHERE afe.asset_id = rae.id AND $_visibleFace AND (afe.person_id IS NULL OR ${_blank('pe.name')}))';
  }

  List<String> _date(DateFilter filter, DateTime now) {
    final when = filter.criterion.resolve(now);
    return switch (filter.field) {
      DateField.taken => _dayConditions(when),
      DateField.uploaded => _instantConditions('rae.uploaded_at', when),
      DateField.modified => _instantConditions('rae.updated_at', when),
    };
  }

  /// [when] for the calendar day the timeline shows an asset under (`yyyy-MM-dd` text).
  List<String> _dayConditions(ResolvedDate when) {
    const day = 'rae.group_date';
    const year = 'CAST(SUBSTR(rae.group_date, 1, 4) AS INTEGER)';
    const month = 'CAST(SUBSTR(rae.group_date, 6, 2) AS INTEGER)';
    const dayOfMonth = 'CAST(SUBSTR(rae.group_date, 9, 2) AS INTEGER)';
    return [
      '$day IS NOT NULL',
      if (when.intervals.isNotEmpty)
        any([
          for (final interval in when.intervals)
            all([
              if (interval.start != null) '$day >= ${text(_dayText(interval.start!))}',
              if (interval.end != null) '$day < ${text(_dayText(interval.end!))}',
            ]),
        ]),
      if (when.years.isNotEmpty) isInIntegers(year, when.years),
      if (when.months.isNotEmpty) isInIntegers(month, when.months),
      if (when.day != null) '$dayOfMonth = ${integer(when.day!)}',
      if (when.beforeYear != null) '$year < ${integer(when.beforeYear!)}',
    ];
  }

  /// [when] for a column that holds a moment in time: calendar days are those of the device.
  List<String> _instantConditions(String column, ResolvedDate when) {
    String part(String format) => "CAST(STRFTIME('$format', $column, 'localtime') AS INTEGER)";
    return [
      '$column IS NOT NULL',
      if (when.intervals.isNotEmpty)
        any([
          for (final interval in when.intervals)
            all([
              if (interval.start != null) '${moment(column)} >= ${instant(_onDevice(interval.start!))}',
              if (interval.end != null) '${moment(column)} < ${instant(_onDevice(interval.end!))}',
            ]),
        ]),
      if (when.years.isNotEmpty) isInIntegers(part('%Y'), when.years),
      if (when.months.isNotEmpty) isInIntegers(part('%m'), when.months),
      if (when.day != null) '${part('%d')} = ${integer(when.day!)}',
      if (when.beforeYear != null) '${part('%Y')} < ${integer(when.beforeYear!)}',
    ];
  }

  List<String> _location(LocationCriteria location) {
    final near = location.near;
    return [
      if (location.countries.isNotEmpty) isIn(exif('country'), location.countries),
      if (location.states.isNotEmpty) isIn(exif('state'), location.states),
      if (location.cities.isNotEmpty) isIn(exif('city'), location.cities),
      if (location.hasGps == true) '${exif('latitude')} IS NOT NULL AND ${exif('longitude')} IS NOT NULL',
      if (location.hasGps == false) '${exif('latitude')} IS NULL OR ${exif('longitude')} IS NULL',
      if (near != null) _near(near),
    ];
  }

  /// Within the radius of a point, on a flat map around that point: exact
  /// enough for "near", and it needs no trigonometry inside SQLite.
  String _near(GeoRadius near) {
    final latitude = exif('latitude');
    final longitude = exif('longitude');
    final centreLatitude = number(near.latitude);
    final centreLongitude = number(near.longitude);
    // A little wider than the circle, so that rounding cannot cut off its edge.
    final reach = near.kilometres / _kilometresPerDegree * 1.000001 + 1e-9;
    final shrink = number(math.cos(near.latitude * math.pi / 180));
    final north = '(($latitude - $centreLatitude) * $_kilometresPerDegree)';
    // The shorter way round the globe, so that the date line is no barrier.
    final degreesEast = 'MIN(ABS($longitude - $centreLongitude), 360.0 - ABS($longitude - $centreLongitude))';
    final east = '($degreesEast * $_kilometresPerDegree * $shrink)';
    return all([
      '$latitude IS NOT NULL AND $longitude IS NOT NULL',
      // Lets the index on the coordinates leave out most of the world first.
      '$latitude BETWEEN ${number(near.latitude - reach)} AND ${number(near.latitude + reach)}',
      '$east * $east + $north * $north <= ${number(near.kilometres * near.kilometres)}',
    ]);
  }

  List<String> _media(MediaCriteria media) {
    final types = {
      if (media.kinds.contains(MediaKind.photo)) AssetType.image,
      if (media.kinds.contains(MediaKind.video)) AssetType.video,
      if (media.kinds.contains(MediaKind.other)) ...[AssetType.audio, AssetType.other],
    };
    final megapixels = within('(rae.width * rae.height) / 1000000.0', media.megapixels);
    final aspectRatio = within('CAST(rae.width AS REAL) / rae.height', media.aspectRatio);
    // In seconds, like the bounds: dividing the column keeps a bound such as 1.001 s exact.
    final duration = within('rae.duration_ms / 1000.0', media.duration);
    return [
      if (media.kinds.isNotEmpty) 'rae.type IN (${types.map((type) => type.index).join(', ')})',
      if (media.livePhoto != null) 'rae.live_photo_video_id IS ${media.livePhoto! ? 'NOT NULL' : 'NULL'}',
      if (media.screenshot != null) '${media.screenshot! ? '' : 'NOT '}${_likelyScreenshot()}',
      if (media.edited != null) 'rae.is_edited = ${media.edited! ? 1 : 0}',
      if (media.formats.isNotEmpty || media.extensions.isNotEmpty) _extension(media),
      ?exifWithin('file_size', media.fileSize),
      ?within('rae.width', media.width),
      ?within('rae.height', media.height),
      ?megapixels,
      if (aspectRatio != null) 'rae.height > 0 AND $aspectRatio',
      if (media.orientations.isNotEmpty)
        any([
          if (media.orientations.contains(PictureOrientation.portrait)) 'rae.height > rae.width',
          if (media.orientations.contains(PictureOrientation.landscape)) 'rae.width > rae.height',
          if (media.orientations.contains(PictureOrientation.square)) 'rae.width = rae.height',
        ]),
      if (duration != null) 'rae.type = ${AssetType.video.index} AND $duration',
    ];
  }

  /// An estimate, there being no such flag: a picture whose name says so, or a
  /// PNG that no camera has signed. Never NULL.
  String _likelyScreenshot() =>
      '(rae.type = ${AssetType.image.index} AND ('
      "LOWER(rae.name) LIKE '%screenshot%' OR "
      "(LOWER(rae.name) LIKE '%.png' AND ${_empty(exif('make'))} AND ${_empty(exif('model'))})))";

  /// The file name ends in a dot and one of the extensions asked for.
  String _extension(MediaCriteria media) {
    final wanted = {
      for (final format in media.formats) ...format.extensions,
      for (final extension in media.extensions) extension.trim().toLowerCase().replaceFirst(RegExp(r'^\.+'), ''),
    }..remove('');
    final simple = wanted.where((extension) => !extension.contains('.'));
    return any([
      if (simple.isNotEmpty) isIn(_extensionOf('rae.name'), simple),
      // "tar.gz" is not what follows the last dot; compare the end of the name instead.
      for (final extension in wanted.where((extension) => extension.contains('.')))
        "LOWER(rae.name) LIKE ${text('%.${escapeLike(extension)}')} ESCAPE '\\'",
    ]);
  }

  List<String> _camera(CameraCriteria camera) {
    final hasCameraInfo = camera.hasCameraInfo;
    return [
      if (camera.makes.isNotEmpty) isIn(exif('make'), camera.makes),
      if (camera.models.isNotEmpty) isIn(exif('model'), camera.models),
      if (camera.lenses.isNotEmpty) isIn(exif('lens'), camera.lenses),
      ?exifWithin('iso', camera.iso),
      ?exifWithin('f_number', camera.aperture),
      ?exifWithin('focal_length', camera.focalLength),
      if (!camera.exposure.isEmpty) ?within(_exposureSeconds(exif('exposure_time')), camera.exposure),
      if (hasCameraInfo != null) '${hasCameraInfo ? 'NOT ' : ''}(${_empty(exif('make'))} AND ${_empty(exif('model'))})',
    ];
  }

  List<String> _organisation(OrganisationCriteria organisation) => [
    if (organisation.favourite != null) 'rae.is_favorite = ${organisation.favourite! ? 1 : 0}',
    if (organisation.inAnyAlbum != null) '${organisation.inAnyAlbum! ? '' : 'NOT '}${album()}',
    // Written as a list of the albums' assets, not as a test per asset: the album is then where
    // the search starts, a few hundred rows instead of the whole library.
    if (organisation.albumsAny.isNotEmpty) inAlbums(organisation.albumsAny.map((ref) => ref.id)),
    if (organisation.albumsNone.isNotEmpty)
      'NOT ${album(isIn('raae.album_id', organisation.albumsNone.map((ref) => ref.id)))}',
    if (organisation.stacked != null) 'rae.stack_id IS ${organisation.stacked! ? 'NOT NULL' : 'NULL'}',
    if (organisation.hasDescription != null)
      '${organisation.hasDescription! ? 'NOT ' : ''}(${_blank(exif('description'))})',
    ?exifWithin('rating', organisation.rating),
  ];

  // --- order ---------------------------------------------------------------------------------

  /// The order of [searchPageSql]. It always ends in the asset ID, so the order
  /// is total and pages never overlap. SQLite puts NULL last when descending;
  /// it is spelled out where it matters.
  ///
  /// Date-times are ordered as they are stored, exactly as the main timeline
  /// orders them: the sync stores them all in UTC, which sorts correctly as
  /// text, and an index can then supply the order.
  ///
  /// [thenBy] orders what [sort] leaves equal (SL-005). It says nothing after the automatic
  /// order or when it names the field of [sort].
  String orderBy(SearchSort sort, {SearchSort? thenBy}) {
    String by(SearchSort order) {
      final direction = order.descending ? 'DESC' : 'ASC';
      return switch (order.field) {
        SortField.automatic => 'rae.group_date DESC',
        SortField.taken =>
          order.descending ? 'rae.group_date DESC' : 'rae.group_date ASC NULLS LAST, rae.created_at ASC',
        SortField.uploaded => 'rae.uploaded_at $direction NULLS LAST',
        SortField.modified => 'rae.updated_at $direction NULLS LAST',
        SortField.fileName => 'rae.name COLLATE NOCASE $direction',
        SortField.fileSize => '${exif('file_size')} $direction NULLS LAST',
        SortField.resolution => 'rae.width * rae.height $direction NULLS LAST',
        // A photo has no duration; the sync stores that as 0 or as nothing.
        SortField.duration => 'NULLIF(rae.duration_ms, 0) $direction NULLS LAST',
        SortField.rating => '${exif('rating')} $direction NULLS LAST',
      };
    }

    final second = thenBy == null || sort.field == SortField.automatic || thenBy.field == sort.field
        ? null
        : by(thenBy);
    return [by(sort), ?second, 'rae.created_at DESC', 'rae.id ASC'].join(', ');
  }
}
