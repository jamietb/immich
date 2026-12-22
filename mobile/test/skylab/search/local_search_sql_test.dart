// SL-002 / SL-003 / SL-004 – the shape of the statements a local search runs.
//
// What they find is tested against a database in
// local_search_repository_test.dart. Here: the properties that must hold for
// every statement whatever the search, because a search decides whose photos
// are shown.

import 'dart:convert';

import 'package:drift/drift.dart' hide isNotNull, isNull;
import 'package:drift/native.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/data/db/main/database.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/person.model.dart';
import 'package:immich_mobile/domain/models/tag.model.dart';
import 'package:immich_mobile/domain/models/timeline.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/date_criterion.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/local_search.repository.dart';
import 'package:immich_mobile/skylab/search/local_search.sql.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/utils/option.dart';

const owners = {'owner-1', 'owner-2'};

/// Text no column or keyword of the statements contains.
const typed = 'Zq%_\\\'"; DROP';

LocalSearchRequest req(SkylabQuery query, {Set<String> ownerIds = owners}) =>
    LocalSearchRequest(query: query, ownerIds: ownerIds, currentUserId: 'owner-1', now: DateTime(2026, 12, 4, 15, 30));

SkylabQuery advanced(AdvancedCriteria criteria, {SearchSort sort = SearchSort.automatic}) =>
    SkylabQuery(base: emptySearchFilter(), advanced: criteria, sort: sort);

/// A search with every condition there is, all of them carrying [typed] where text goes.
final everything = SkylabQuery(
  base: SearchFilter(
    context: typed,
    filename: typed,
    description: typed,
    ocr: typed,
    language: typed,
    assetId: typed,
    tags: {const Tag(id: typed, value: typed)},
    people: {const Person(id: typed, name: typed)},
    location: const SearchLocationFilter(country: typed, state: typed, city: typed),
    camera: const SearchCameraFilter(make: typed, model: typed),
    date: SearchDateFilter(takenAfter: DateTime.utc(2020), takenBefore: DateTime(2030)),
    rating: const SearchRatingFilter(rating: Option.some(3)),
    display: const SearchDisplayFilters(isNotInAlbum: true, isArchive: true, isFavorite: true),
    mediaType: AssetType.image,
  ),
  advanced: AdvancedCriteria(
    keywords: const KeywordCriteria(include: [typed, '$typed 2'], exclude: [typed]),
    people: const PeopleCriteria(
      any: [NamedRef(id: typed, name: typed)],
      none: [NamedRef(id: '$typed 3', name: typed)],
      onlySelected: true,
      faces: FacePresence.unnamed,
    ),
    dates: [
      const DateFilter(criterion: PresetDate(RelativeDatePreset.last30Days)),
      const DateFilter(field: DateField.uploaded, criterion: OnThisDay()),
      DateFilter(
        field: DateField.modified,
        criterion: CalendarDates(years: const {2024}, months: const {5}),
      ),
      DateFilter(criterion: FixedDates(start: DateTime.utc(2020, 2, 3))),
    ],
    location: const LocationCriteria(
      countries: {typed},
      states: {typed},
      cities: {typed},
      hasGps: true,
      near: GeoRadius(latitude: 1, longitude: 2, kilometres: 3, label: typed),
    ),
    media: const MediaCriteria(
      kinds: {MediaKind.photo, MediaKind.other},
      livePhoto: false,
      screenshot: false,
      edited: true,
      formats: {FileFormat.raw},
      extensions: {typed},
      fileSize: NumRange(min: 1, max: 2),
      width: NumRange(min: 3),
      height: NumRange(max: 4),
      megapixels: NumRange(min: 5, max: 6),
      aspectRatio: NumRange(min: 7),
      orientations: {PictureOrientation.portrait, PictureOrientation.square},
      duration: NumRange(max: 8),
    ),
    camera: const CameraCriteria(
      makes: {typed},
      models: {typed},
      lenses: {typed},
      iso: NumRange(min: 9),
      aperture: NumRange(max: 10),
      focalLength: NumRange(min: 11, max: 12),
      exposure: NumRange(min: 13, max: 14),
      hasCameraInfo: false,
    ),
    organisation: const OrganisationCriteria(
      favourite: false,
      inAnyAlbum: true,
      albumsAny: [NamedRef(id: typed, name: typed)],
      albumsNone: [NamedRef(id: '$typed 4', name: typed)],
      stacked: true,
      hasDescription: false,
      rating: NumRange(min: 1, max: 5),
    ),
  ),
  sort: SearchSort.fileSizeLargest,
);

/// Every statement of a search for [query], by name.
Map<String, SearchStatement?> statementsOf(SkylabQuery query, {Set<String> ownerIds = owners}) {
  final request = req(query, ownerIds: ownerIds);
  return {
    'page': searchPageSql(request, offset: 5, limit: 10),
    'count': searchCountSql(request),
    'filterIds': searchFilterIdsSql(request, const ['a', 'b']),
    for (final groupBy in GroupAssetsBy.values)
      for (final collapse in [false, true])
        'buckets by ${groupBy.name}${collapse ? ', collapsed' : ''}': searchBucketsSql(
          request,
          groupBy: groupBy,
          collapseStacks: collapse,
        ),
    for (final collapse in [false, true])
      'timeline assets${collapse ? ', collapsed' : ''}': searchTimelineAssetsSql(
        request,
        collapseStacks: collapse,
        offset: 5,
        limit: 10,
      ),
  };
}

Map<String, SearchStatement?> libraryStatements(Set<String> ownerIds) => {
  'facets': searchFacetsSql(ownerIds),
  'places': searchPlacesSql(ownerIds),
  'personIds': searchPersonIdsSql(ownerIds),
};

/// The searches the shape tests run through: nothing, everything, each order, and each part alone.
List<SkylabQuery> get searches => [
  SkylabQuery.empty(),
  everything,
  for (final sort in SearchSort.values) everything.copyWith(sort: sort),
  for (final sort in SearchSort.values) SkylabQuery.empty().copyWith(sort: sort),
  SkylabQuery(base: everything.base),
  advanced(AdvancedCriteria(keywords: everything.advanced.keywords)),
  advanced(AdvancedCriteria(people: everything.advanced.people)),
  advanced(AdvancedCriteria(dates: everything.advanced.dates)),
  advanced(AdvancedCriteria(location: everything.advanced.location)),
  advanced(AdvancedCriteria(media: everything.advanced.media)),
  advanced(AdvancedCriteria(camera: everything.advanced.camera)),
  advanced(AdvancedCriteria(organisation: everything.advanced.organisation)),
  advanced(
    const AdvancedCriteria(
      keywords: KeywordCriteria(include: ['a', 'b'], includeMatch: TermMatch.any),
    ),
  ),
];

/// The conditions of the outermost WHERE of [sql] that are joined by AND, and
/// whether an OR stands between any of them.
({List<String> conditions, bool hasOr}) outerWhere(String sql) {
  // Positions of everything that is not inside brackets or quotes.
  var depth = 0;
  var quoted = false;
  final outer = StringBuffer();
  for (final char in sql.split('')) {
    if (char == "'") {
      quoted = !quoted;
    }
    if (!quoted && char == ')') {
      depth--;
    }
    // Keeps the length, so positions in `outer` are positions in `sql`.
    outer.write(depth == 0 && !quoted ? char : '#');
    if (!quoted && char == '(') {
      depth++;
    }
  }
  expect(depth, 0, reason: 'unbalanced brackets in $sql');
  expect(quoted, isFalse, reason: 'unbalanced quotes in $sql');

  final flat = outer.toString();
  final start = flat.indexOf(' WHERE ');
  expect(start, greaterThan(0), reason: 'no outer WHERE in $sql');
  expect(flat.indexOf(' WHERE ', start + 1), -1, reason: 'two outer WHEREs in $sql');
  final ends = [
    for (final keyword in [' GROUP BY ', ' ORDER BY ', ' LIMIT ', ' UNION '])
      if (flat.indexOf(keyword, start) > 0) flat.indexOf(keyword, start),
    flat.length,
  ]..sort();
  final from = start + ' WHERE '.length;
  final where = sql.substring(from, ends.first);
  final flatWhere = flat.substring(from, ends.first);

  final conditions = <String>[];
  var position = 0;
  for (final match in ' AND '.allMatches(flatWhere)) {
    conditions.add(where.substring(position, match.start));
    position = match.end;
  }
  conditions.add(where.substring(position));
  return (conditions: conditions, hasOr: flatWhere.contains(' OR '));
}

void main() {
  group('without owners', () {
    test('there is no statement at all', () {
      for (final query in searches) {
        for (final MapEntry(key: name, value: statement) in statementsOf(query, ownerIds: const {}).entries) {
          expect(statement, isNull, reason: name);
        }
      }
      for (final MapEntry(key: name, value: statement) in libraryStatements(const {}).entries) {
        expect(statement, isNull, reason: name);
      }
    });

    test('nor without candidates', () {
      expect(searchFilterIdsSql(req(SkylabQuery.empty()), const []), isNull);
      expect(searchFilterIdsSql(req(SkylabQuery.empty()), const ['a']), isNotNull);
    });
  });

  group('owners', () {
    test('a search limited to albums lists the albums\' assets and still names its owners', () {
      const inAlbum = AdvancedCriteria(
        organisation: OrganisationCriteria(
          albumsAny: [NamedRef(id: 'album-1', name: 'One')],
        ),
      );
      final sql = searchPageSql(
        req(SkylabQuery(base: emptySearchFilter(), advanced: inAlbum)),
        offset: 0,
        limit: 10,
      )!.sql;

      expect(sql, contains('(+rae.owner_id IN (?1, ?2))'));
      expect(
        sql,
        contains('rae.id IN (SELECT raae.asset_id FROM remote_album_asset_entity raae WHERE raae.album_id IN ('),
      );
      // An excluded album does not make the search start anywhere else.
      const notInAlbum = AdvancedCriteria(
        organisation: OrganisationCriteria(
          albumsNone: [NamedRef(id: 'album-1', name: 'One')],
        ),
      );
      final excluded = searchPageSql(
        req(SkylabQuery(base: emptySearchFilter(), advanced: notInAlbum)),
        offset: 0,
        limit: 10,
      )!.sql;
      expect(excluded, contains('(rae.owner_id IN (?1, ?2))'));
      expect(excluded, contains('NOT EXISTS (SELECT 1 FROM remote_album_asset_entity raae'));
    });

    test('every search statement is: these owners AND … AND …, nothing else', () {
      for (final query in searches) {
        for (final MapEntry(key: name, value: statement) in statementsOf(query).entries) {
          final where = outerWhere(statement!.sql);
          final reason = '$name: ${statement.sql}';
          expect(where.hasOr, isFalse, reason: reason);
          // A search that is limited to albums starts from the albums: the plus sign tells SQLite
          // not to start from its index on owners. The condition itself is the same.
          final startsFromAlbum = query.advanced.organisation.albumsAny.isNotEmpty;
          expect(
            where.conditions.first,
            startsFromAlbum ? '(+rae.owner_id IN (?1, ?2))' : '(rae.owner_id IN (?1, ?2))',
            reason: reason,
          );
          expect(where.conditions[1], '(rae.deleted_at IS NULL)', reason: reason);
          expect(where.conditions[2], '(rae.visibility = ${query.base.display.isArchive ? 2 : 0})', reason: reason);
          for (final condition in where.conditions) {
            expect(condition, startsWith('('), reason: reason);
            expect(condition, endsWith(')'), reason: reason);
            // The whole condition is one bracket, not "(a) OR (b)".
            expect(RegExp(r'^#+$').hasMatch(_flat(condition)), isTrue, reason: reason);
          }
          expect(statement.variables[0].value, 'owner-1', reason: reason);
          expect(statement.variables[1].value, 'owner-2', reason: reason);
          expect(statement.sql, contains('FROM remote_asset_entity rae'), reason: reason);
        }
      }
    });

    test('the statements about a library are restricted in the same way', () {
      final statements = libraryStatements(owners);
      for (final MapEntry(key: name, value: statement) in statements.entries) {
        expect(
          statement!.sql,
          contains('WHERE (rae.owner_id IN (?1, ?2)) AND (rae.deleted_at IS NULL) AND (rae.visibility = 0)'),
          reason: name,
        );
        expect(statement.variables.map((variable) => variable.value), ['owner-1', 'owner-2'], reason: name);
      }
      for (final name in ['places', 'personIds']) {
        final where = outerWhere(statements[name]!.sql);
        expect(where.hasOr, isFalse);
        expect(where.conditions.first, '(rae.owner_id IN (?1, ?2))');
      }
    });

    test('hidden and locked assets are out of reach: the visibility is one of two constants', () {
      expect(AssetVisibility.timeline.index, 0);
      expect(AssetVisibility.archive.index, 2);
      final archive = SkylabQuery(
        base: emptySearchFilter().copyWith(
          display: const SearchDisplayFilters(isNotInAlbum: false, isArchive: true, isFavorite: false),
        ),
      );
      expect(searchCountSql(req(archive))!.sql, contains('(rae.visibility = 2)'));
      expect(searchCountSql(req(SkylabQuery.empty()))!.sql, contains('(rae.visibility = 0)'));
    });

    test('many owners travel as one JSON array', () {
      final many = {for (var i = 0; i < 80; i++) 'owner-$i'};
      final statement = searchCountSql(req(SkylabQuery.empty(), ownerIds: many))!;
      expect(outerWhere(statement.sql).conditions.first, '(rae.owner_id IN (SELECT value FROM json_each(?1)))');
      expect(jsonDecode(statement.variables.single.value! as String), many.toList());
    });
  });

  group('parameters', () {
    test('are numbered without gaps, each one used', () {
      for (final query in searches) {
        final all = {...statementsOf(query), ...libraryStatements(owners)};
        for (final MapEntry(key: name, value: statement) in all.entries) {
          final used = {for (final match in RegExp(r'\?(\d+)').allMatches(statement!.sql)) int.parse(match.group(1)!)};
          expect(used, {for (var i = 1; i <= statement.variables.length; i++) i}, reason: '$name: ${statement.sql}');
          expect(RegExp(r'\?(?!\d)').hasMatch(statement.sql), isFalse, reason: 'an unnumbered parameter in $name');
        }
      }
    });

    test('text from the request is bound, never written into the statement', () {
      for (final MapEntry(key: name, value: statement) in statementsOf(everything).entries) {
        expect(statement!.sql, isNot(contains('Zq')), reason: name);
        expect(statement.sql, isNot(contains('DROP')), reason: name);
        expect(statement.sql, isNot(contains('owner-')), reason: name);
        final texts = statement.variables.map((variable) => variable.value).whereType<String>();
        expect(texts.where((text) => text.toLowerCase().contains('zq')), isNotEmpty, reason: name);
      }
      final statement = searchPageSql(req(everything), offset: 5, limit: 10)!;
      final values = statement.variables.map((variable) => variable.value).toList();
      // The texts that are compared as they are …
      expect(values.where((value) => value == typed), hasLength(greaterThan(10)));
      // … and the ones that are looked for inside other text, with LIKE's wildcards made literal.
      expect(values, contains('%Zq\\%\\_\\\\\'"; DROP%'));
      // Numbers are bound as well.
      expect(values, containsAll([13.0, 14.0, 5, 10]));
    });

    test('the smart text, the similar asset, recognised text, tags and the language are not used at all', () {
      const marker = 'Yx-marker';
      final statement = searchPageSql(
        req(
          SkylabQuery(
            base: emptySearchFilter().copyWith(
              context: marker,
              assetId: marker,
              ocr: marker,
              language: marker,
              tags: {const Tag(id: marker, value: marker)},
            ),
          ),
        ),
        offset: 0,
        limit: 10,
      )!;
      expect(statement.variables.map((variable) => variable.value), ['owner-1', 'owner-2', 10, 0]);
      expect(statement.sql, isNot(contains(marker)));
    });

    test('long lists travel as one JSON array', () {
      final albums = [for (var i = 0; i < 200; i++) NamedRef(id: 'album-$i', name: '')];
      final statement = searchCountSql(
        req(
          advanced(
            AdvancedCriteria(
              organisation: OrganisationCriteria(albumsAny: albums, albumsNone: albums),
            ),
          ),
        ),
      )!;
      expect(statement.variables, hasLength(4));
      expect(jsonDecode(statement.variables[2].value! as String), hasLength(200));
      expect(statement.sql, contains('raae.album_id IN (SELECT value FROM json_each(?3))'));
    });

    test('2,000 candidate IDs are one parameter', () {
      final ids = [for (var i = 0; i < 2000; i++) 'asset-$i'];
      final statement = searchFilterIdsSql(req(SkylabQuery.empty()), [...ids, ...ids])!;
      expect(statement.variables, hasLength(3));
      expect(jsonDecode(statement.variables.last.value! as String), ids);
      expect(outerWhere(statement.sql).conditions.last, '(rae.id IN (SELECT value FROM json_each(?3)))');
    });
  });

  group('escapeLike', () {
    test('makes the wildcards and the escape character literal', () {
      expect(escapeLike('plain text'), 'plain text');
      expect(escapeLike('100%'), r'100\%');
      expect(escapeLike('a_b'), r'a\_b');
      expect(escapeLike(r'C:\dir'), r'C:\\dir');
      expect(escapeLike(r'\%_'), r'\\\%\_');
      expect(escapeLike(''), '');
    });
  });

  group('tables', () {
    Set<SearchTable> tablesOf(SkylabQuery query) => searchCountSql(req(query))!.tables;

    test('a search reads only the tables its conditions need', () {
      const none = AdvancedCriteria.none;
      expect(tablesOf(SkylabQuery.empty()), {SearchTable.asset});
      expect(searchCountSql(req(SkylabQuery.empty()))!.sql, isNot(contains('JOIN')));
      expect(
        tablesOf(
          advanced(
            none.copyWith(
              media: const MediaCriteria(kinds: {MediaKind.video}, width: NumRange(min: 1)),
            ),
          ),
        ),
        {SearchTable.asset},
      );
      expect(tablesOf(advanced(none.copyWith(camera: const CameraCriteria(iso: NumRange(min: 1))))), {
        SearchTable.asset,
        SearchTable.exif,
      });
      expect(tablesOf(advanced(none.copyWith(keywords: const KeywordCriteria(exclude: ['a'])))), {
        SearchTable.asset,
        SearchTable.exif,
      });
      expect(tablesOf(advanced(none.copyWith(people: const PeopleCriteria(onlySelected: true)))), {
        SearchTable.asset,
        SearchTable.face,
      });
      expect(tablesOf(advanced(none.copyWith(people: const PeopleCriteria(faces: FacePresence.unnamed)))), {
        SearchTable.asset,
        SearchTable.face,
        SearchTable.person,
      });
      expect(tablesOf(advanced(none.copyWith(organisation: const OrganisationCriteria(inAnyAlbum: false)))), {
        SearchTable.asset,
        SearchTable.albumAsset,
      });
      expect(tablesOf(everything), {
        SearchTable.asset,
        SearchTable.exif,
        SearchTable.face,
        SearchTable.person,
        SearchTable.albumAsset,
      });
    });

    test('an order by EXIF data reads the EXIF table, a count does not', () {
      for (final sort in [SearchSort.fileSizeLargest, SearchSort.ratingHighest]) {
        final query = SkylabQuery.empty().copyWith(sort: sort);
        final page = searchPageSql(req(query), offset: 0, limit: 1)!;
        expect(page.tables, {SearchTable.asset, SearchTable.exif});
        expect(page.sql, contains('LEFT JOIN remote_exif_entity rxe ON rxe.asset_id = rae.id'));
        expect(searchCountSql(req(query))!.tables, {SearchTable.asset});
      }
    });

    test('collapsing stacks reads the stacks', () {
      final request = req(SkylabQuery.empty());
      for (final collapse in [false, true]) {
        final statements = [
          searchBucketsSql(request, groupBy: GroupAssetsBy.day, collapseStacks: collapse)!,
          searchBucketsSql(request, groupBy: GroupAssetsBy.none, collapseStacks: collapse)!,
          searchTimelineAssetsSql(request, collapseStacks: collapse, offset: 0, limit: 1)!,
        ];
        for (final statement in statements) {
          expect(statement.tables, {SearchTable.asset, if (collapse) SearchTable.stack});
          expect(statement.sql.contains('LEFT JOIN stack_entity se ON se.id = rae.stack_id'), collapse);
          expect(statement.sql.contains('(rae.stack_id IS NULL OR rae.id = se.primary_asset_id)'), collapse);
        }
      }
    });

    test('the statements about a library', () {
      expect(searchFacetsSql(owners)!.tables, {SearchTable.asset, SearchTable.exif});
      expect(searchPlacesSql(owners)!.tables, {SearchTable.asset, SearchTable.exif});
      expect(searchPersonIdsSql(owners)!.tables, {SearchTable.asset, SearchTable.face});
    });
  });

  group('what reaches the database', () {
    late _Statements statements;
    late Drift db;
    late DriftLocalAssetSearch search;

    setUp(() async {
      statements = _Statements();
      db = Drift(
        DatabaseConnection(NativeDatabase.memory().interceptWith(statements), closeStreamsSynchronously: true),
      );
      search = DriftLocalAssetSearch(db);
      // Opens the (empty) database, which runs statements of its own.
      await db.customSelect('SELECT 1').get();
      statements.selects.clear();
    });

    tearDown(() async {
      await db.close();
    });

    /// How many statements [call] runs.
    Future<int> counted(Future<Object?> Function() call) async {
      statements.selects.clear();
      await call();
      return statements.selects.length;
    }

    test('each call runs one statement, and SQLite accepts it', () async {
      for (final query in searches) {
        final request = req(query);
        final ids = [for (var i = 0; i < 2000; i++) 'id-$i'];
        expect(await counted(() => search.page(request, offset: 0, limit: 50)), 1);
        expect(await counted(() => search.count(request)), 1);
        expect(await counted(() => search.filterIds(request, ids)), 1);
        for (final groupBy in GroupAssetsBy.values) {
          for (final collapse in [false, true]) {
            final timeline = search.timeline(
              request,
              groupBy: groupBy,
              origin: TimelineOrigin.search,
              collapseStacks: collapse,
            );
            expect(await counted(() => timeline.assetSource(0, 50)), 1);
            expect(await counted(() => timeline.bucketSource().first), 1);
          }
        }
      }
      expect(await counted(() => search.facets(owners)), 1);
      expect(await counted(() => search.places(owners)), 1);
      expect(await counted(() => search.personIdsIn(owners)), 1);
    });

    test('nothing is asked of the database when the answer is known to be nothing', () async {
      final nobody = req(everything, ownerIds: const {});
      final timeline = search.timeline(nobody, groupBy: GroupAssetsBy.day, origin: TimelineOrigin.search);
      expect(await counted(() => search.page(nobody, offset: 0, limit: 50)), 0);
      expect(await counted(() => search.count(nobody)), 0);
      expect(await counted(() => search.filterIds(nobody, ['an-asset'])), 0);
      expect(await counted(() => search.facets(const {})), 0);
      expect(await counted(() => search.places(const {})), 0);
      expect(await counted(() => search.personIdsIn(const {})), 0);
      expect(await counted(() => timeline.assetSource(0, 50)), 0);
      expect(await counted(() => timeline.bucketSource().first), 0);

      final someone = req(everything);
      expect(await counted(() => search.filterIds(someone, const [])), 0);
      expect(await counted(() => search.page(someone, offset: 0, limit: 0)), 0);
      expect(
        await counted(
          () => search.timeline(someone, groupBy: GroupAssetsBy.day, origin: TimelineOrigin.search).assetSource(0, 0),
        ),
        0,
      );
    });

    test('what the user typed arrives as an argument, not as SQL', () async {
      await search.page(req(everything), offset: 0, limit: 10);
      final (sql, arguments) = statements.selects.single;
      expect(sql, isNot(contains('Zq')));
      expect(sql, isNot(contains('DROP')));
      expect(arguments.whereType<String>().where((argument) => argument.contains('DROP')), hasLength(greaterThan(20)));
      // Moments in time arrive as UTC text, whatever clock the request used.
      expect(arguments, containsAll(['2020-01-01T00:00:00.000Z', DateTime(2030).toUtc().toIso8601String()]));
    });
  });

  group('order', () {
    String orderOf(SearchSort sort) {
      final sql = searchPageSql(req(SkylabQuery.empty().copyWith(sort: sort)), offset: 0, limit: 1)!.sql;
      return sql.substring(sql.indexOf(' ORDER BY ') + ' ORDER BY '.length, sql.indexOf(' LIMIT '));
    }

    test('every order ends with the newest first and then the ID, so it is total', () {
      for (final sort in SearchSort.values) {
        expect(orderOf(sort), endsWith('rae.created_at DESC, rae.id ASC'), reason: '$sort');
      }
    });

    test('each order', () {
      expect(orderOf(SearchSort.automatic), 'rae.group_date DESC, rae.created_at DESC, rae.id ASC');
      expect(orderOf(SearchSort.takenNewest), orderOf(SearchSort.automatic));
      expect(orderOf(SearchSort.takenOldest), startsWith('rae.group_date ASC NULLS LAST, rae.created_at ASC, '));
      expect(orderOf(SearchSort.uploadedNewest), startsWith('rae.uploaded_at DESC NULLS LAST, '));
      expect(orderOf(SearchSort.uploadedOldest), startsWith('rae.uploaded_at ASC NULLS LAST, '));
      expect(orderOf(SearchSort.modifiedNewest), startsWith('rae.updated_at DESC NULLS LAST, '));
      expect(orderOf(SearchSort.modifiedOldest), startsWith('rae.updated_at ASC NULLS LAST, '));
      expect(orderOf(SearchSort.fileName), startsWith('rae.name COLLATE NOCASE ASC, '));
      expect(orderOf(SearchSort.fileNameDescending), startsWith('rae.name COLLATE NOCASE DESC, '));
      expect(orderOf(SearchSort.fileSizeLargest), startsWith('rxe.file_size DESC NULLS LAST, '));
      expect(orderOf(SearchSort.fileSizeSmallest), startsWith('rxe.file_size ASC NULLS LAST, '));
      expect(orderOf(SearchSort.resolutionHighest), startsWith('rae.width * rae.height DESC NULLS LAST, '));
      expect(orderOf(SearchSort.resolutionLowest), startsWith('rae.width * rae.height ASC NULLS LAST, '));
      // A photo has no duration: 0 and nothing both go last, whichever way the videos are ordered.
      expect(orderOf(SearchSort.durationLongest), startsWith('NULLIF(rae.duration_ms, 0) DESC NULLS LAST, '));
      expect(orderOf(SearchSort.durationShortest), startsWith('NULLIF(rae.duration_ms, 0) ASC NULLS LAST, '));
      expect(orderOf(SearchSort.ratingHighest), startsWith('rxe.rating DESC NULLS LAST, '));
      expect(orderOf(SearchSort.ratingLowest), startsWith('rxe.rating ASC NULLS LAST, '));
    });

    test('a second order comes after the first and before "newest first, then the ID"', () {
      String orderWith(SearchSort sort, SearchSort? thenBy) {
        final query = SkylabQuery.empty().copyWith(sort: sort, thenBy: () => thenBy);
        final sql = searchPageSql(req(query), offset: 0, limit: 1)!.sql;
        return sql.substring(sql.indexOf(' ORDER BY ') + ' ORDER BY '.length, sql.indexOf(' LIMIT '));
      }

      expect(
        orderWith(SearchSort.durationLongest, SearchSort.fileName),
        'NULLIF(rae.duration_ms, 0) DESC NULLS LAST, rae.name COLLATE NOCASE ASC, rae.created_at DESC, rae.id ASC',
      );
      expect(
        orderWith(SearchSort.fileName, SearchSort.fileSizeLargest),
        'rae.name COLLATE NOCASE ASC, rxe.file_size DESC NULLS LAST, rae.created_at DESC, rae.id ASC',
      );
      // By the same thing again, or after an order nobody chose: nothing is added.
      expect(orderWith(SearchSort.durationLongest, SearchSort.durationShortest), orderOf(SearchSort.durationLongest));
      expect(orderWith(SearchSort.automatic, SearchSort.fileName), orderOf(SearchSort.automatic));
      for (final sort in SearchSort.values) {
        for (final thenBy in SearchSort.values) {
          expect(orderWith(sort, thenBy), endsWith('rae.created_at DESC, rae.id ASC'), reason: '$sort, $thenBy');
        }
      }
    });

    test('assets taken out by hand are one more condition, bound as one value however many they are', () {
      final query = SkylabQuery.empty().copyWith(excluded: {'b', 'a', typed});
      final statements = {
        'page': searchPageSql(req(query), offset: 0, limit: 10)!,
        'count': searchCountSql(req(query))!,
        'filter': searchFilterIdsSql(req(query), ['a', 'c'])!,
      };
      for (final MapEntry(key: name, value: statement) in statements.entries) {
        expect(statement.sql, contains('rae.id NOT IN (SELECT value FROM json_each(?'), reason: name);
        expect(statement.sql, isNot(contains(typed)), reason: name);
        expect(
          statement.variables.map((variable) => variable.value),
          contains(jsonEncode(['a', 'b', typed]..sort())),
          reason: name,
        );
      }
      expect(
        searchPageSql(req(SkylabQuery.empty()), offset: 0, limit: 10)!.sql,
        isNot(contains('NOT IN (SELECT value')),
      );
    });

    test('whichever way a field is ordered, assets without a value come last', () {
      for (final sort in SearchSort.values) {
        if (const {SortField.automatic, SortField.taken, SortField.fileName}.contains(sort.field)) {
          continue;
        }
        expect(orderOf(sort), contains(' NULLS LAST, rae.created_at DESC'), reason: sort.name);
      }
    });

    test('every field has both directions, and reversing an order twice gives it back', () {
      for (final field in SortField.values) {
        final orders = SearchSort.values.where((sort) => sort.field == field).toList();
        expect(orders, hasLength(field == SortField.automatic ? 1 : 2), reason: field.name);
        for (final sort in orders) {
          expect(sort.reversed.field, field);
          expect(sort.reversed.reversed, sort);
          expect(SearchSort.of(field, descending: sort.descending), sort);
          if (field != SortField.automatic) {
            expect(sort.reversed, isNot(sort));
          }
        }
        expect(SearchSort.startingWith(field).descending, field != SortField.fileName, reason: field.name);
      }
    });

    test('a timeline is ordered by the day its buckets are made of', () {
      String timelineOrder(SearchSort sort) {
        final request = req(SkylabQuery.empty().copyWith(sort: sort));
        final sql = searchTimelineAssetsSql(request, collapseStacks: false, offset: 0, limit: 1)!.sql;
        return sql.substring(sql.indexOf(' ORDER BY ') + ' ORDER BY '.length, sql.indexOf(' LIMIT '));
      }

      String bucketOf(SearchSort sort, GroupAssetsBy groupBy) {
        final request = req(SkylabQuery.empty().copyWith(sort: sort));
        final sql = searchBucketsSql(request, groupBy: groupBy, collapseStacks: false)!.sql;
        return sql.substring('SELECT '.length, sql.indexOf(' AS bucket_date'));
      }

      for (final sort in SearchSort.values.where((sort) => sort != SearchSort.uploadedNewest)) {
        expect(timelineOrder(sort), 'rae.group_date DESC, rae.created_at DESC, rae.id ASC', reason: '$sort');
        expect(bucketOf(sort, GroupAssetsBy.day), 'rae.group_date');
        expect(bucketOf(sort, GroupAssetsBy.auto), 'rae.group_date');
        expect(bucketOf(sort, GroupAssetsBy.month), 'SUBSTR(rae.group_date, 1, 7)');
      }
      const uploadDay = "DATE(rae.uploaded_at, 'localtime')";
      expect(timelineOrder(SearchSort.uploadedNewest), startsWith('$uploadDay DESC, rae.uploaded_at DESC, '));
      expect(bucketOf(SearchSort.uploadedNewest, GroupAssetsBy.day), uploadDay);
      expect(bucketOf(SearchSort.uploadedNewest, GroupAssetsBy.month), 'SUBSTR($uploadDay, 1, 7)');
    });
  });
}

/// Records the SELECT statements a database is asked to run.
class _Statements extends QueryInterceptor {
  final selects = <(String, List<Object?>)>[];

  @override
  Future<List<Map<String, Object?>>> runSelect(QueryExecutor executor, String statement, List<Object?> args) {
    selects.add((statement, args));
    return super.runSelect(executor, statement, args);
  }
}

/// [condition] with everything inside brackets or quotes, and the outermost brackets themselves, blanked out.
String _flat(String condition) {
  var depth = 0;
  var quoted = false;
  final flat = StringBuffer();
  for (final char in condition.split('')) {
    if (char == "'") {
      quoted = !quoted;
    }
    if (!quoted && char == ')') {
      depth--;
    }
    flat.write(depth == 0 && !quoted && char != '(' && char != ')' ? char : '#');
    if (!quoted && char == '(') {
      depth++;
    }
  }
  return flat.toString();
}
