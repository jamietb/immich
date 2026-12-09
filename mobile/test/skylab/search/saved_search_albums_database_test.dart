// SL-003 / SL-004: a saved search that is limited to albums and ordered, run
// through the real executor against a real (in-memory) database.
//
// A saved search stores a definition, never a list of assets. So everything
// here is asked again after the data changed: a longer video added to the
// album, an asset taken out, an album renamed, deleted, or no longer shared.

import 'package:drift/drift.dart' hide isNotNull, isNull;
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/data/db/main/table/remote/album.drift.dart';
import 'package:immich_mobile/data/db/main/table/remote/album_asset.drift.dart';
import 'package:immich_mobile/data/db/main/table/remote/asset.drift.dart';
import 'package:immich_mobile/data/db/main/table/remote/exif.drift.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/local_search.repository.dart';
import 'package:immich_mobile/skylab/search/search_executor.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:intl/date_symbol_data_local.dart';

import '../../medium/repository_context.dart';
import '../partner_search/helpers.dart' show FakeSearchServer, testUser;

const me = 'me';
const partner = 'partner';
const hiddenPartner = 'hidden-partner';
const member = 'album-member';

const trip = NamedRef(id: 'album-trip', name: 'Trip');
const other = NamedRef(id: 'album-other', name: 'Other');

void main() {
  late MediumRepositoryContext ctx;
  late DriftLocalAssetSearch database;
  late SkylabSearchExecutor executor;
  final clock = DateTime(2026, 12, 9, 12);

  final directory = LibraryDirectory(
    ownUserId: me,
    partners: [
      PartnerLibrary(user: testUser(partner, 'Partner'), inTimeline: true),
      PartnerLibrary(user: testUser(hiddenPartner, 'Hidden'), inTimeline: false),
    ],
  );
  ResolvedLibraryScope resolve(LibraryScope scope) => resolveLibraryScope(scope, ownUserId: me, directory: directory);
  final allLibraries = resolve(const LibraryScope.all());
  final mineOnly = resolve(LibraryScope.custom(const {me}));
  final mineAndPartner = resolve(LibraryScope.custom(const {me, partner}));

  var minute = 0;

  /// A video of [seconds] (0 for a photo) taken on [day] of January 2020, in [albums].
  Future<void> add(
    String id,
    String owner, {
    int seconds = 0,
    int day = 1,
    int year = 2020,
    List<NamedRef> albums = const [],
    int? bytes,
    int? rating,
    bool storeNoDuration = false,
  }) async {
    final taken = DateTime.utc(year, 1, day, 12, minute++ % 60);
    await ctx.newRemoteAsset(
      id: id,
      ownerId: owner,
      type: seconds > 0 ? AssetType.video : AssetType.image,
      createdAt: taken,
      localDateTime: taken,
      updatedAt: taken,
      durationMs: seconds * 1000,
      width: 100,
      height: 100,
    );
    if (storeNoDuration) {
      // The newer sync message leaves a photo's duration out instead of sending 0.
      await (ctx.db.update(
        ctx.db.remoteAssetEntity,
      )..where((row) => row.id.equals(id))).write(const RemoteAssetEntityCompanion(durationMs: Value(null)));
    }
    if (bytes != null || rating != null) {
      await ctx.db
          .into(ctx.db.remoteExifEntity)
          .insert(RemoteExifEntityCompanion.insert(assetId: id, fileSize: Value(bytes), rating: Value(rating)));
    }
    for (final album in albums) {
      await ctx.newRemoteAlbumAsset(albumId: album.id, assetId: id);
    }
  }

  SkylabQuery inAlbums(
    List<NamedRef> any, {
    List<NamedRef> none = const [],
    SearchSort sort = SearchSort.automatic,
    MediaCriteria media = const MediaCriteria(),
  }) => SkylabQuery(
    base: emptySearchFilter(),
    advanced: AdvancedCriteria(
      organisation: OrganisationCriteria(albumsAny: any, albumsNone: none),
      media: media,
    ),
    sort: sort,
  );
  const videos = MediaCriteria(kinds: {MediaKind.video});

  /// Every result of [query], fetched batch by batch as a screen does.
  Future<({List<String> ids, ScopedSearchStatus status, int batches})> run(
    SkylabQuery query,
    ResolvedLibraryScope scope,
  ) async {
    final accumulator = SearchAccumulator();
    var batches = 0;
    while (accumulator.hasMore) {
      accumulator.apply(
        await executor.fetch(query: query, scope: scope, cursor: accumulator.cursor),
        query: query,
      );
      batches++;
    }
    return (ids: [for (final asset in accumulator.results) asset.id], status: accumulator.status, batches: batches);
  }

  setUpAll(() async {
    await initializeDateFormatting();
  });

  setUp(() async {
    minute = 0;
    ctx = MediumRepositoryContext();
    database = DriftLocalAssetSearch(ctx.db);
    executor = SkylabSearchExecutor(
      server: ScopedSearchService(FakeSearchServer([]).fetch),
      local: database,
      now: () => clock,
    );
    for (final user in [me, partner, hiddenPartner, member]) {
      await ctx.newUser(id: user);
    }
    await ctx.newPartner(sharedById: partner, sharedWithId: me, inTimeline: true);
    await ctx.newPartner(sharedById: hiddenPartner, sharedWithId: me, inTimeline: false);
    await ctx.newRemoteAlbum(id: trip.id, name: 'Trip', ownerId: me);
    await ctx.newRemoteAlbum(id: other.id, name: 'Other', ownerId: partner);

    // Deliberately: the longest video is the oldest asset, the shortest the newest.
    await add('mine-22s', me, seconds: 22, day: 1, year: 2012, albums: [trip], bytes: 900, rating: 2);
    await add('partner-17s', partner, seconds: 17, day: 5, albums: [trip, other], bytes: 100);
    await add('mine-8s', me, seconds: 8, day: 9, albums: [trip], bytes: 5000, rating: 5);
    await add('member-6s', member, seconds: 6, day: 12, albums: [trip], bytes: 300);
    await add('hidden-4s', hiddenPartner, seconds: 4, day: 15, albums: [trip]);
    await add('mine-2s', me, seconds: 2, day: 20, year: 2026, albums: [trip], bytes: 50);
    await add('mine-photo', me, day: 18, albums: [trip], bytes: 7000);
    await add('mine-photo-no-duration', me, day: 17, albums: [trip], storeNoDuration: true);
    await add('mine-outside-30s', me, seconds: 30, day: 25);
    await add('partner-outside-9s', partner, seconds: 9, day: 26, albums: [other]);
    await add('member-outside-40s', member, seconds: 40, day: 27);
  });

  tearDown(() async {
    await ctx.dispose();
  });

  group('what the database knows about albums', () {
    test('lists the albums the account can open under their current names', () async {
      expect(await database.albums(), {trip.id: 'Trip', other.id: 'Other'});
    });

    test('follows a rename and a removal', () async {
      final seen = <Map<String, String>>[];
      final subscription = database.watchAlbums().listen(seen.add);
      await pumpEventQueue();

      await (ctx.db.update(ctx.db.remoteAlbumEntity)..where((row) => row.id.equals(trip.id))).write(
        const RemoteAlbumEntityCompanion(name: Value('Trip to the coast')),
      );
      await pumpEventQueue();
      await (ctx.db.delete(ctx.db.remoteAlbumEntity)..where((row) => row.id.equals(other.id))).go();
      await pumpEventQueue();
      await subscription.cancel();

      expect(seen.first, {trip.id: 'Trip', other.id: 'Other'});
      expect(seen.last, {trip.id: 'Trip to the coast'});
    });

    test('names the owners of what an album holds, and nobody for no album', () async {
      expect(await database.albumOwnerIds({trip.id}), {me, partner, member, hiddenPartner});
      expect(await database.albumOwnerIds({other.id}), {partner});
      expect(await database.albumOwnerIds({trip.id, other.id}), {me, partner, member, hiddenPartner});
      expect(await database.albumOwnerIds(const {}), isEmpty);
      expect(await database.albumOwnerIds(const {'no-such-album'}), isEmpty);
    });

    test('the owner of a trashed asset no longer counts as someone in the album', () async {
      await (ctx.db.update(ctx.db.remoteAssetEntity)..where((row) => row.id.equals('member-6s'))).write(
        RemoteAssetEntityCompanion(deletedAt: Value(DateTime.utc(2026, 12, 1))),
      );
      expect(await database.albumOwnerIds({trip.id}), {me, partner, hiddenPartner});
    });
  });

  group('videos of one album, by duration', () {
    test('all libraries: longest first is the oldest asset, shortest first the newest, whoever owns them', () async {
      final longest = await run(inAlbums([trip], media: videos, sort: SearchSort.durationLongest), allLibraries);
      expect(longest.ids, ['mine-22s', 'partner-17s', 'mine-8s', 'member-6s', 'hidden-4s', 'mine-2s']);
      expect(longest.status.total, 6);
      expect(longest.status.isComplete, isTrue);
      expect(longest.status.local, isTrue);

      final shortest = await run(inAlbums([trip], media: videos, sort: SearchSort.durationShortest), allLibraries);
      expect(shortest.ids, longest.ids.reversed);
    });

    test('nothing outside the album appears, however long it is and whoever owns it', () async {
      final result = await run(inAlbums([trip], media: videos, sort: SearchSort.durationLongest), allLibraries);
      expect(result.ids, isNot(contains('mine-outside-30s')));
      expect(result.ids, isNot(contains('member-outside-40s')));
      expect(result.ids, isNot(contains('partner-outside-9s')));
    });

    test('chosen libraries: the album AND the libraries', () async {
      final mine = await run(inAlbums([trip], media: videos, sort: SearchSort.durationLongest), mineOnly);
      expect(mine.ids, ['mine-22s', 'mine-8s', 'mine-2s']);

      final two = await run(inAlbums([trip], media: videos, sort: SearchSort.durationShortest), mineAndPartner);
      expect(two.ids, ['mine-2s', 'mine-8s', 'partner-17s', 'mine-22s']);
      expect(two.status.total, 4);
    });

    test('with pictures in the result, what has no duration comes after every video, either way', () async {
      final longest = await run(inAlbums([trip], sort: SearchSort.durationLongest), mineOnly);
      expect(longest.ids, ['mine-22s', 'mine-8s', 'mine-2s', 'mine-photo', 'mine-photo-no-duration']);

      final shortest = await run(inAlbums([trip], sort: SearchSort.durationShortest), mineOnly);
      expect(shortest.ids, ['mine-2s', 'mine-8s', 'mine-22s', 'mine-photo', 'mine-photo-no-duration']);
    });

    test('a minimum and a maximum duration', () async {
      final atLeast = await run(
        inAlbums(
          [trip],
          media: const MediaCriteria(duration: NumRange(min: 6)),
          sort: SearchSort.durationShortest,
        ),
        allLibraries,
      );
      expect(atLeast.ids, ['member-6s', 'mine-8s', 'partner-17s', 'mine-22s']);

      final between = await run(
        inAlbums(
          [trip],
          media: const MediaCriteria(duration: NumRange(min: 4, max: 17)),
          sort: SearchSort.durationLongest,
        ),
        allLibraries,
      );
      expect(between.ids, ['partner-17s', 'mine-8s', 'member-6s', 'hidden-4s']);
    });
  });

  group('several albums, excluded albums and no album', () {
    test('in any of several albums', () async {
      final result = await run(inAlbums([trip, other], media: videos, sort: SearchSort.durationLongest), allLibraries);
      expect(result.ids, [
        'mine-22s',
        'partner-17s',
        'partner-outside-9s',
        'mine-8s',
        'member-6s',
        'hidden-4s',
        'mine-2s',
      ]);
    });

    test('in one album but not in another', () async {
      final result = await run(
        inAlbums([trip], none: [other], media: videos, sort: SearchSort.durationLongest),
        allLibraries,
      );
      expect(result.ids, ['mine-22s', 'mine-8s', 'member-6s', 'hidden-4s', 'mine-2s']);
    });

    test('in no album at all, for the libraries shown: no album member is added', () async {
      final query = SkylabQuery(
        base: emptySearchFilter(),
        advanced: const AdvancedCriteria(media: videos, organisation: OrganisationCriteria(inAnyAlbum: false)),
        sort: SearchSort.durationLongest,
      );
      final result = await run(query, allLibraries);
      expect(result.ids, ['mine-outside-30s'], reason: 'the member\'s 40 s video is nobody\'s library here');
    });

    test('other orders across the album: file size and rating, missing values last either way', () async {
      final largest = await run(inAlbums([trip], sort: SearchSort.fileSizeLargest), mineAndPartner);
      expect(largest.ids, ['mine-photo', 'mine-8s', 'mine-22s', 'partner-17s', 'mine-2s', 'mine-photo-no-duration']);
      final smallest = await run(inAlbums([trip], sort: SearchSort.fileSizeSmallest), mineAndPartner);
      expect(smallest.ids, ['mine-2s', 'partner-17s', 'mine-22s', 'mine-8s', 'mine-photo', 'mine-photo-no-duration']);

      final best = await run(inAlbums([trip], sort: SearchSort.ratingHighest), mineOnly);
      expect(best.ids.take(2), ['mine-8s', 'mine-22s']);
      final worst = await run(inAlbums([trip], sort: SearchSort.ratingLowest), mineOnly);
      expect(worst.ids.take(2), ['mine-22s', 'mine-8s']);
      expect(worst.ids.skip(2), best.ids.skip(2), reason: 'the unrated ones follow in the same order');
    });
  });

  group('an order holds across pages', () {
    test('the longest video is first although it is the oldest of more assets than one page holds', () async {
      // 620 more videos in the album, all newer and shorter than the 22 s one; a page is 500.
      await ctx.db.batch((batch) {
        for (var i = 0; i < 620; i++) {
          final taken = DateTime.utc(2021, 1, 1).add(Duration(hours: i));
          final id = 'bulk-${i.toString().padLeft(3, '0')}';
          batch.insert(
            ctx.db.remoteAssetEntity,
            RemoteAssetEntityCompanion.insert(
              id: id,
              name: '$id.mp4',
              type: AssetType.video,
              createdAt: Value(taken),
              updatedAt: Value(taken),
              ownerId: me,
              checksum: 'checksum-$id',
              visibility: AssetVisibility.timeline,
              // 1.000 to 1.619 seconds: all distinct, all shorter than every other video.
              durationMs: Value(1000 + i),
              localDateTime: Value(taken),
            ),
          );
          batch.insert(
            ctx.db.remoteAlbumAssetEntity,
            RemoteAlbumAssetEntityCompanion.insert(albumId: trip.id, assetId: id),
          );
        }
      });

      final longest = await run(inAlbums([trip], media: videos, sort: SearchSort.durationLongest), mineOnly);
      expect(longest.batches, greaterThan(1), reason: 'more than one page was needed');
      expect(longest.status.total, 623);
      expect(longest.ids, hasLength(623));
      expect(longest.ids.toSet(), hasLength(623), reason: 'no asset twice');
      expect(longest.ids.take(4), ['mine-22s', 'mine-8s', 'mine-2s', 'bulk-619']);
      expect(longest.ids.last, 'bulk-000');

      final shortest = await run(inAlbums([trip], media: videos, sort: SearchSort.durationShortest), mineOnly);
      expect(shortest.ids, longest.ids.reversed);
      expect(shortest.ids.last, 'mine-22s', reason: 'and last the other way round, on the second page');
    });
  });

  group('a saved search is a definition: it is asked again after the data changed', () {
    final longestInTrip = inAlbums([trip], media: videos, sort: SearchSort.durationLongest);

    test('a longer video added to the album comes first the next time', () async {
      expect((await run(longestInTrip, allLibraries)).ids.first, 'mine-22s');

      await add('mine-new-35s', me, seconds: 35, day: 28, year: 2026, albums: [trip]);

      final again = await run(longestInTrip, allLibraries);
      expect(again.ids.take(2), ['mine-new-35s', 'mine-22s']);
      expect(again.status.total, 7);
    });

    test('an asset added to the album appears; one taken out of it is gone', () async {
      await ctx.newRemoteAlbumAsset(albumId: trip.id, assetId: 'mine-outside-30s');
      expect((await run(longestInTrip, allLibraries)).ids.first, 'mine-outside-30s');

      await (ctx.db.delete(
        ctx.db.remoteAlbumAssetEntity,
      )..where((row) => row.albumId.equals(trip.id) & row.assetId.equals('mine-22s'))).go();
      final after = await run(longestInTrip, allLibraries);
      expect(after.ids, isNot(contains('mine-22s')));
      expect(after.ids.take(2), ['mine-outside-30s', 'partner-17s']);
    });

    test('a deleted asset is gone, and a changed duration moves it', () async {
      await (ctx.db.update(ctx.db.remoteAssetEntity)..where((row) => row.id.equals('partner-17s'))).write(
        RemoteAssetEntityCompanion(deletedAt: Value(DateTime.utc(2026, 12, 8))),
      );
      await (ctx.db.update(
        ctx.db.remoteAssetEntity,
      )..where((row) => row.id.equals('mine-2s'))).write(const RemoteAssetEntityCompanion(durationMs: Value(60000)));

      final result = await run(longestInTrip, allLibraries);
      expect(result.ids, ['mine-2s', 'mine-22s', 'mine-8s', 'member-6s', 'hidden-4s']);
    });

    test('a renamed album is still the same album', () async {
      await (ctx.db.update(ctx.db.remoteAlbumEntity)..where((row) => row.id.equals(trip.id))).write(
        const RemoteAlbumEntityCompanion(name: Value('Trip to the coast')),
      );

      final result = await run(longestInTrip, allLibraries);
      expect(result.ids, hasLength(6));
      expect(result.status.unavailableAlbumIds, isEmpty);
      // The definition can show the name of today.
      final renamed = longestInTrip.advanced.organisation.withAlbumNames(await database.albums());
      expect(renamed.albumsAny.single.name, 'Trip to the coast');
      expect(renamed, longestInTrip.advanced.organisation, reason: 'the same conditions: an album is its ID');
    });

    test('a deleted album, or one that is no longer shared: nothing is shown and the search says why', () async {
      // The sync removes the album; its links go with it. The assets stay in the database.
      await (ctx.db.delete(ctx.db.remoteAlbumEntity)..where((row) => row.id.equals(trip.id))).go();

      for (final scope in [allLibraries, mineOnly]) {
        final result = await run(longestInTrip, scope);
        expect(result.ids, isEmpty, reason: 'not the videos of the whole library instead');
        expect(result.status.unavailableAlbumIds, {trip.id});
        expect(result.status.total, 0);
      }
    });

    test('one album of two is gone: the other is still searched, the missing one is named', () async {
      await (ctx.db.delete(ctx.db.remoteAlbumEntity)..where((row) => row.id.equals(trip.id))).go();

      final result = await run(inAlbums([trip, other], media: videos, sort: SearchSort.durationLongest), allLibraries);
      expect(result.ids, ['partner-17s', 'partner-outside-9s']);
      expect(result.status.unavailableAlbumIds, {trip.id});
    });

    test('a partner who no longer shares: their assets leave the search with chosen libraries', () async {
      // The partner list no longer has the partner: the choice resolves without them.
      final withoutPartner = resolveLibraryScope(
        LibraryScope.custom(const {me, partner}),
        ownUserId: me,
        directory: LibraryDirectory(ownUserId: me, partners: const []),
      );

      final result = await run(longestInTrip, withoutPartner);
      expect(result.ids, ['mine-22s', 'mine-8s', 'mine-2s']);
    });
  });

  group('values to order server results by', () {
    test('file size, rating and modification time, for the assets asked about and the owners allowed', () async {
      final ids = ['mine-22s', 'mine-8s', 'partner-17s', 'hidden-4s', 'no-such-asset'];

      expect(await database.sortValues({me, partner}, ids, SortField.fileSize), {
        'mine-22s': 900,
        'mine-8s': 5000,
        'partner-17s': 100,
      });
      expect(await database.sortValues({me}, ids, SortField.fileSize), {'mine-22s': 900, 'mine-8s': 5000});
      expect(await database.sortValues({me, partner}, ids, SortField.rating), {'mine-22s': 2, 'mine-8s': 5});

      final modified = await database.sortValues({me, partner}, ids, SortField.modified);
      expect(modified.keys, unorderedEquals(['mine-22s', 'mine-8s', 'partner-17s']));
      final (oldest, middle, newest) = (
        modified['mine-22s'] ?? 0,
        modified['partner-17s'] ?? 0,
        modified['mine-8s'] ?? 0,
      );
      expect(oldest, lessThan(middle), reason: '2012 is before 2020');
      expect(middle, lessThan(newest));
    });

    test('nothing for nobody, for no asset, and for fields the results carry themselves', () async {
      expect(await database.sortValues(const {}, ['mine-22s'], SortField.fileSize), isEmpty);
      expect(await database.sortValues({me}, const [], SortField.fileSize), isEmpty);
      for (final field in SortField.values.where((field) => !sortNeedsDatabase(field))) {
        expect(await database.sortValues({me}, ['mine-22s'], field), isEmpty, reason: field.name);
      }
    });
  });
}
