// SL-003 / SL-004: searches that are limited to albums, and orders the server's
// results do not carry the values of.
//
// What matters here is who may appear and what is said about it:
//   * an album and a choice of libraries are two different restrictions, and
//     both hold;
//   * an album that is gone is never replaced by anything wider;
//   * a smart search inside an album is asked of the server for that album, and
//     what the server leaves out is counted and reported, not hidden.

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/search_executor.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:openapi/api.dart' as api;

import '../partner_search/helpers.dart';

const holiday = NamedRef(id: 'album-holiday', name: 'Holiday');
const family = NamedRef(id: 'album-family', name: 'Family');
const gone = NamedRef(id: 'album-gone', name: 'Deleted trip');

/// A request the album-aware fetcher received.
typedef AlbumRequest = ({List<String> albumIds, SearchFilter filter, int page, int? size});

void main() {
  const limits = ScopedSearchLimits(minMatches: 5, maxMetadataPages: 3, maxSmartPages: 2, smartPageSize: 500);
  final clock = DateTime(2026, 12, 9, 10, 30);
  final smart = textFilter(context: 'red circle');

  ResolvedLibraryScope resolve(LibraryScope scope) =>
      resolveLibraryScope(scope, ownUserId: ownerId, directory: standardDirectory());
  final allLibraries = resolve(const LibraryScope.all());
  final onlyAlex = resolve(LibraryScope.custom(const {alexId}));
  final ownAndAlex = resolve(LibraryScope.custom(const {ownerId, alexId}));

  SkylabQuery inAlbums(
    List<NamedRef> any, {
    List<NamedRef> none = const [],
    SearchFilter? base,
    SearchSort sort = SearchSort.automatic,
    MediaCriteria media = const MediaCriteria(),
  }) => SkylabQuery(
    base: base ?? emptySearchFilter(),
    advanced: AdvancedCriteria(
      organisation: OrganisationCriteria(albumsAny: any, albumsNone: none),
      media: media,
    ),
    sort: sort,
  );

  // The household. Evan shares no library with the owner; he is a member of the Holiday album.
  late FakeLocalSearch local;
  late FakeSearchServer server;
  late List<AlbumRequest> albumRequests;

  SkylabSearchExecutor executorWith(ScopedSearchLimits limits) => SkylabSearchExecutor(
    server: ScopedSearchService((filter, page, {size}) => server.fetch(filter, page, size: size), limits: limits),
    local: local,
    now: () => clock,
    inAlbums: (albumIds) => (filter, page, {size}) {
      albumRequests.add((albumIds: albumIds, filter: filter, page: page, size: size));
      return server.fetch(filter, page, size: size);
    },
  );

  late RemoteAsset mine;
  late RemoteAsset mineElsewhere;
  late RemoteAsset alexInHoliday;
  late RemoteAsset alexElsewhere;
  late RemoteAsset blakeInHoliday;
  late RemoteAsset caseyInHoliday;
  late RemoteAsset evanInHoliday;
  late RemoteAsset evanElsewhere;
  late RemoteAsset mineInFamily;
  late SkylabSearchExecutor executor;

  setUp(() {
    mine = remoteAsset(ownerId, id: 'mine', createdAt: DateTime.utc(2026, 1, 9));
    mineElsewhere = remoteAsset(ownerId, id: 'mine-elsewhere', createdAt: DateTime.utc(2026, 1, 8));
    alexInHoliday = remoteAsset(alexId, id: 'alex', createdAt: DateTime.utc(2026, 1, 7));
    alexElsewhere = remoteAsset(alexId, id: 'alex-elsewhere', createdAt: DateTime.utc(2026, 1, 6));
    blakeInHoliday = remoteAsset(blakeId, id: 'blake', createdAt: DateTime.utc(2026, 1, 5));
    caseyInHoliday = remoteAsset(caseyId, id: 'casey', createdAt: DateTime.utc(2026, 1, 4));
    evanInHoliday = remoteAsset(evanId, id: 'evan', createdAt: DateTime.utc(2026, 1, 3));
    evanElsewhere = remoteAsset(evanId, id: 'evan-elsewhere', createdAt: DateTime.utc(2026, 1, 2));
    mineInFamily = remoteAsset(ownerId, id: 'mine-family', createdAt: DateTime.utc(2026, 1, 1));

    local =
        FakeLocalSearch([
            mine,
            mineElsewhere,
            alexInHoliday,
            alexElsewhere,
            blakeInHoliday,
            caseyInHoliday,
            evanInHoliday,
            evanElsewhere,
            mineInFamily,
          ])
          ..albumNames = {holiday.id: 'Holiday', family.id: 'Family'}
          ..albumAssets = {
            holiday.id: {'mine', 'alex', 'blake', 'casey', 'evan'},
            family.id: {'mine-family', 'alex'},
          };
    server = FakeSearchServer([]);
    albumRequests = [];
    executor = executorWith(limits);
  });

  List<String> ids(SearchBatch batch) => [for (final asset in batch.assets) asset.id];

  group('an album and a choice of libraries are two restrictions', () {
    test('all libraries: everything in the album, whoever put it there', () async {
      final batch = await executor.fetch(query: inAlbums([holiday]), scope: allLibraries);

      expect(batch.kind, SearchPlanKind.local);
      expect(ids(batch), ['mine', 'alex', 'blake', 'casey', 'evan']);
      expect(batch.total, 5);
      expect(batch.stop, ScopedSearchStop.exhausted);
      expect(batch.unavailableAlbumIds, isEmpty);
      // Still named one by one: the owners of what is in the album, and the libraries shown.
      expect(local.callsOf(LocalCallKind.page).single.ownerIds, {ownerId, alexId, blakeId, caseyId, evanId});
    });

    test('a member who shares no library appears with the album only, never with anything else of theirs', () async {
      final batch = await executor.fetch(query: inAlbums([holiday]), scope: allLibraries);
      expect(ids(batch), isNot(contains('evan-elsewhere')));

      // Without an album the same person's assets are not part of any search.
      final everything = await executor.fetch(
        query: SkylabQuery(base: emptySearchFilter(), sort: SearchSort.takenOldest),
        scope: allLibraries,
      );
      expect(everything.assets.map((asset) => asset.ownerId).toSet(), {ownerId, alexId, blakeId});
      expect(local.callsOf(LocalCallKind.page).last.ownerIds, {ownerId, alexId, blakeId});
    });

    test('chosen libraries: what is in the album AND belongs to them', () async {
      final alex = await executor.fetch(query: inAlbums([holiday]), scope: onlyAlex);
      expect(ids(alex), ['alex']);
      expect(local.callsOf(LocalCallKind.page).last.ownerIds, {alexId}, reason: 'no album member is added');

      final two = await executor.fetch(query: inAlbums([holiday]), scope: ownAndAlex);
      expect(ids(two), ['mine', 'alex']);
      expect(two.total, 2);
    });

    test('several albums mean "in any of them"; an excluded album takes its assets out', () async {
      final either = await executor.fetch(query: inAlbums([holiday, family]), scope: allLibraries);
      expect(ids(either), ['mine', 'alex', 'blake', 'casey', 'evan', 'mine-family']);

      final notFamily = await executor.fetch(
        query: inAlbums([holiday], none: [family]),
        scope: allLibraries,
      );
      expect(ids(notFamily), ['mine', 'blake', 'casey', 'evan'], reason: 'alex\'s photo is in both albums');
    });

    test('excluding an album adds nobody: the libraries shown stay what they are', () async {
      final batch = await executor.fetch(
        query: inAlbums(const [], none: [holiday]),
        scope: allLibraries,
      );
      expect(ids(batch), ['mine-elsewhere', 'alex-elsewhere', 'mine-family']);
      expect(local.callsOf(LocalCallKind.page).single.ownerIds, {ownerId, alexId, blakeId});
    });

    test('a search that names no album does not look at the albums at all', () async {
      await executor.fetch(
        query: SkylabQuery(
          base: textFilter(filename: 'x'),
          sort: SearchSort.durationLongest,
        ),
        scope: allLibraries,
      );
      expect(local.albumReads, 0);
    });
  });

  group('an album that is gone is never replaced by anything wider', () {
    test('the only album: nothing is searched, nothing is asked, and the result says which album', () async {
      for (final scope in [allLibraries, onlyAlex]) {
        local.calls.clear();
        final batch = await executor.fetch(query: inAlbums([gone]), scope: scope);

        expect(batch.assets, isEmpty);
        expect(batch.total, 0);
        expect(batch.next, isNull);
        expect(batch.stop, ScopedSearchStop.exhausted);
        expect(batch.unavailableAlbumIds, {gone.id});
        expect(batch.restricted, isTrue);
        expect(local.calls, isEmpty, reason: 'no query that could return the rest of the library');
      }
      expect(server.requests, isEmpty);
    });

    test('one of several: the others are searched and the missing one is reported', () async {
      final batch = await executor.fetch(query: inAlbums([holiday, gone]), scope: ownAndAlex);

      expect(ids(batch), ['mine', 'alex']);
      expect(batch.unavailableAlbumIds, {gone.id});
    });

    test('an excluded album that is gone excludes nothing, and that is reported too', () async {
      final batch = await executor.fetch(
        query: inAlbums([holiday], none: [gone]),
        scope: onlyAlex,
      );

      expect(ids(batch), ['alex']);
      expect(batch.unavailableAlbumIds, {gone.id});
    });

    test('a smart search limited to a gone album sends no request either', () async {
      server = FakeSearchServer([ownedBy(ownerId, 3)]);
      final batch = await executor.fetch(
        query: inAlbums([gone], base: smart),
        scope: allLibraries,
      );

      expect(batch.kind, SearchPlanKind.server);
      expect(batch.assets, isEmpty);
      expect(batch.next, isNull);
      expect(batch.unavailableAlbumIds, {gone.id});
      expect(server.requests, isEmpty);
      expect(albumRequests, isEmpty);
    });

    test('an album that comes back (shared again, or synced) is searched again: the definition was kept', () async {
      final query = inAlbums([gone]);
      expect((await executor.fetch(query: query, scope: allLibraries)).unavailableAlbumIds, {gone.id});

      local
        ..albumNames[gone.id] = 'Deleted trip'
        ..albumAssets[gone.id] = {'mine-elsewhere'};
      final again = await executor.fetch(query: query, scope: allLibraries);
      expect(ids(again), ['mine-elsewhere']);
      expect(again.unavailableAlbumIds, isEmpty);
    });

    test('the accumulator carries the missing albums into the status the screens read', () async {
      final query = inAlbums([holiday, gone]);
      final accumulator = SearchAccumulator()
        ..apply(
          await executor.fetch(query: query, scope: allLibraries),
          query: query,
        );

      expect(accumulator.status.unavailableAlbumIds, {gone.id});
      expect(accumulator.status.local, isTrue);
      expect(accumulator.results, hasLength(5));
    });
  });

  group('a smart search inside an album', () {
    List<api.AssetResponseDto> dtos(Iterable<RemoteAsset> assets) => [
      for (final asset in assets) assetDto(asset.ownerId, id: asset.id),
    ];

    test('one album: the server is asked about that album', () async {
      // What the server returns for the album: the user's and the timeline partners' assets in it.
      server = FakeSearchServer([
        dtos([alexInHoliday, mine, blakeInHoliday]),
      ]);

      final batch = await executor.fetch(
        query: inAlbums([holiday], base: smart),
        scope: allLibraries,
      );

      expect(albumRequests, hasLength(1));
      expect(albumRequests.single.albumIds, [holiday.id]);
      expect(albumRequests.single.filter.context, 'red circle');
      expect(ids(batch), ['alex', 'mine', 'blake'], reason: 'the server\'s ranking is kept');
      expect(batch.stop, ScopedSearchStop.exhausted);
    });

    test('what other members put into the album is counted and reported: smart search leaves it out', () async {
      server = FakeSearchServer([
        dtos([alexInHoliday, mine, blakeInHoliday]),
      ]);
      final query = inAlbums([holiday], base: smart);

      final batch = await executor.fetch(query: query, scope: allLibraries);

      // Casey is hidden from the timeline and Evan is no partner: two assets of the album.
      expect(batch.albumAssetsNotCovered, 2);
      final accumulator = SearchAccumulator()..apply(batch, query: query);
      expect(accumulator.status.albumAssetsNotCovered, 2);
      expect(accumulator.status.smart, isTrue);
    });

    test('with chosen libraries nothing is "not covered": other members were never asked for', () async {
      server = FakeSearchServer([
        dtos([alexInHoliday, mine, blakeInHoliday]),
      ]);

      final batch = await executor.fetch(
        query: inAlbums([holiday], base: smart),
        scope: onlyAlex,
      );

      expect(ids(batch), ['alex']);
      expect(batch.albumAssetsNotCovered, 0);
    });

    test('the count is taken with the first page and kept while more pages are read', () async {
      server = FakeSearchServer([
        dtos([alexInHoliday]),
        dtos([mine]),
      ]);
      final query = inAlbums([holiday], base: smart);
      final accumulator = SearchAccumulator();
      // One result is enough for a batch here, so that the second page is a second fetch.
      final pageByPage = executorWith(const ScopedSearchLimits(minMatches: 1, maxSmartPages: 2));

      accumulator.apply(
        await pageByPage.fetch(query: query, scope: allLibraries),
        query: query,
      );
      expect(accumulator.cursor, const SearchCursor(SearchPlanKind.server, 2));
      final countsAfterFirst = local.callsOf(LocalCallKind.count).length;
      accumulator.apply(
        await pageByPage.fetch(query: query, scope: allLibraries, cursor: accumulator.cursor),
        query: query,
      );

      expect(local.callsOf(LocalCallKind.count).length, countsAfterFirst, reason: 'not counted again');
      expect(accumulator.status.albumAssetsNotCovered, 2);
      expect(accumulator.results.map((asset) => asset.id), ['alex', 'mine']);
    });

    test('several albums: the server would want assets that are in all of them, so it is asked about '
        'everything and the albums are checked on the device', () async {
      server = FakeSearchServer([
        dtos([alexElsewhere, mineInFamily, alexInHoliday, mineElsewhere, mine]),
      ]);

      final batch = await executor.fetch(
        query: inAlbums([holiday, family], base: smart),
        scope: allLibraries,
      );

      expect(albumRequests, isEmpty);
      expect(server.requests, hasLength(1));
      expect(ids(batch), ['mine-family', 'alex', 'mine'], reason: 'in either album, in the server\'s order');
    });

    test('an excluded album is checked on the device', () async {
      server = FakeSearchServer([
        dtos([alexInHoliday, mine, blakeInHoliday]),
      ]);

      final batch = await executor.fetch(
        query: inAlbums([holiday], none: [family], base: smart),
        scope: allLibraries,
      );

      expect(albumRequests.single.albumIds, [holiday.id]);
      expect(ids(batch), ['mine', 'blake']);
    });

    test('the other advanced conditions are checked against the album\'s candidates', () async {
      final video = remoteAsset(ownerId, id: 'mine-video', type: AssetType.video, durationMs: 9000);
      local
        ..assets.add(video)
        ..albumAssets[holiday.id]!.add('mine-video')
        ..matches = (request, asset) => request.query.advanced.media.kinds.isEmpty || asset.type == AssetType.video;
      server = FakeSearchServer([
        dtos([alexInHoliday, video, mine]),
      ]);

      final batch = await executor.fetch(
        query: inAlbums(
          [holiday],
          base: smart,
          media: const MediaCriteria(kinds: {MediaKind.video}),
        ),
        scope: allLibraries,
      );

      expect(ids(batch), ['mine-video']);
      expect(batch.restricted, isTrue);
    });

    test('without a way to name an album to the server, the album is checked on the device instead', () async {
      final plain = SkylabSearchExecutor(
        server: ScopedSearchService(server.fetch, limits: limits),
        local: local,
        now: () => clock,
      );
      server.pages.add(dtos([alexElsewhere, alexInHoliday, mine]));

      final batch = await plain.fetch(
        query: inAlbums([holiday], base: smart),
        scope: allLibraries,
      );

      expect(ids(batch), ['alex', 'mine']);
    });
  });

  group('an order the server\'s results do not carry the values of', () {
    List<api.AssetResponseDto> ranking() => [
      assetDto(ownerId, id: 'mine'),
      assetDto(alexId, id: 'alex'),
      assetDto(ownerId, id: 'mine-elsewhere'),
    ];

    test('file size, rating and modification time are read from the database for what the server returned', () async {
      for (final sort in [SearchSort.fileSizeLargest, SearchSort.ratingLowest, SearchSort.modifiedNewest]) {
        server = FakeSearchServer([ranking()]);
        local
          ..sortValueReads = 0
          ..sortValuesAnswer = {'mine': 10, 'alex': 300};
        final query = SkylabQuery(base: smart, sort: sort);

        final batch = await executor.fetch(query: query, scope: allLibraries);

        expect(local.sortValueReads, 1, reason: sort.name);
        expect(batch.sortValues, {'mine': 10, 'alex': 300});
        final accumulator = SearchAccumulator()..apply(batch, query: query);
        expect(accumulator.status.sortedOnDevice, isTrue);
        expect(accumulator.status.sortUnavailable, isFalse);
        expect(
          accumulator.results.map((asset) => asset.id),
          sort.descending ? ['alex', 'mine', 'mine-elsewhere'] : ['mine', 'alex', 'mine-elsewhere'],
          reason: '${sort.name}: the asset without a value is last either way',
        );
      }
    });

    test('a search without results is not "an order that could not be applied"', () async {
      server = FakeSearchServer([[]]);
      local.sortValueReads = 0;
      final query = SkylabQuery(base: smart, sort: SearchSort.fileSizeLargest);

      final batch = await executor.fetch(query: query, scope: allLibraries);
      final accumulator = SearchAccumulator()..apply(batch, query: query);

      expect(batch.sortValues, isEmpty);
      expect(local.sortValueReads, 0, reason: 'nothing to read values for');
      expect(accumulator.status.sortUnavailable, isFalse);
      expect(accumulator.results, isEmpty);
    });

    test('when the values cannot be read, the server\'s order stands and the status says so', () async {
      server = FakeSearchServer([ranking()]);
      final failing = _FailingSortValues([mine, alexInHoliday, mineElsewhere]);
      final unlucky = SkylabSearchExecutor(
        server: ScopedSearchService(server.fetch, limits: limits),
        local: failing,
        now: () => clock,
      );
      final query = SkylabQuery(base: smart, sort: SearchSort.ratingHighest);

      final batch = await unlucky.fetch(query: query, scope: allLibraries);
      final accumulator = SearchAccumulator()..apply(batch, query: query);

      expect(batch.sortValues, isNull);
      expect(batch.stop, isNot(ScopedSearchStop.error), reason: 'the results are still right');
      expect(accumulator.results.map((asset) => asset.id), ['mine', 'alex', 'mine-elsewhere']);
      expect(accumulator.status.sortUnavailable, isTrue);
      expect(accumulator.status.sortedOnDevice, isFalse);
    });

    test('the other orders need nothing from the database', () async {
      for (final sort in SearchSort.values.where((sort) => !sortNeedsDatabase(sort.field))) {
        server = FakeSearchServer([ranking()]);
        local.sortValueReads = 0;

        final batch = await executor.fetch(
          query: SkylabQuery(base: smart, sort: sort),
          scope: allLibraries,
        );

        expect(local.sortValueReads, 0, reason: sort.name);
        expect(batch.sortValues, isNull);
      }
    });

    test('values of later pages are added, and the whole list found so far is ordered again', () async {
      server = FakeSearchServer([
        [assetDto(ownerId, id: 'mine'), assetDto(alexId, id: 'alex')],
        [assetDto(ownerId, id: 'mine-elsewhere')],
      ]);
      local.sortValuesAnswer = {'mine': 10, 'alex': 300, 'mine-elsewhere': 50};
      final query = SkylabQuery(base: smart, sort: SearchSort.fileSizeLargest);
      final accumulator = SearchAccumulator();

      accumulator.apply(
        await executor.fetch(query: query, scope: allLibraries),
        query: query,
      );
      expect(accumulator.results.map((asset) => asset.id), ['alex', 'mine']);
      expect(accumulator.status.isComplete, isFalse, reason: 'ordered among what was looked at so far');

      accumulator.apply(
        await executor.fetch(query: query, scope: allLibraries, cursor: accumulator.cursor),
        query: query,
      );
      expect(accumulator.results.map((asset) => asset.id), ['alex', 'mine-elsewhere', 'mine']);
      expect(accumulator.status.isComplete, isTrue);
    });

    test('a device search needs no such values: the database already returns it in order', () async {
      local.sortValueReads = 0;
      final batch = await executor.fetch(
        query: SkylabQuery(base: emptySearchFilter(), sort: SearchSort.fileSizeLargest),
        scope: allLibraries,
      );

      expect(batch.kind, SearchPlanKind.local);
      expect(batch.sortValues, isNull);
      expect(local.sortValueReads, 0);
    });
  });
}

/// A database whose sort values cannot be read.
class _FailingSortValues extends FakeLocalSearch {
  _FailingSortValues(super.assets);

  @override
  Future<Map<String, num>> sortValues(Set<String> ownerIds, Iterable<String> assetIds, SortField field) =>
      Future.error(StateError('database is busy'));
}
