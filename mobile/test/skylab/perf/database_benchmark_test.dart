// How long the fork's database queries take next to upstream's own, on a large library.
//
//   SKYLAB_BENCH=1 flutter test test/skylab/perf/database_benchmark_test.dart
//
// Skipped in a normal test run: it fills an in-memory database with 150,000 assets, which
// takes a while and proves nothing about correctness. Results are the lines starting with
// "SKYLAB_BENCH". They are from the Mac's SQLite, so they compare queries with each other;
// an iPhone is slower by a factor that is the same for all of them.

// ignore_for_file: avoid_print

import 'dart:io';
import 'dart:math' as math;

import 'package:drift/drift.dart' hide isNotNull, isNull;
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/data/db/main/table/remote/album_asset.drift.dart';
import 'package:immich_mobile/data/db/main/table/remote/asset.drift.dart';
import 'package:immich_mobile/data/db/main/table/remote/exif.drift.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/timeline.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/infrastructure/repositories/timeline.repository.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/date_criterion.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/local_search.repository.dart';
import 'package:immich_mobile/skylab/search/local_search.sql.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/utils/datetime_helpers.dart';
import 'package:intl/date_symbol_data_local.dart';

import '../../medium/repository_context.dart';

const _smallAlbum = 'album-small';
const _largeAlbum = 'album-large';
const _me = 'me';
const _partnerA = 'partner-a';
const _partnerB = 'partner-b';

/// Assets per library: a large own library and two partners.
const _sizes = {_me: 100000, _partnerA: 30000, _partnerB: 20000};

final _now = DateTime(2026, 12, 4, 15, 30);

void main() {
  final enabled = Platform.environment['SKYLAB_BENCH'] == '1';

  late MediumRepositoryContext ctx;
  late TimelineRepository upstream;
  late DriftLocalAssetSearch fork;

  setUpAll(() async {
    if (!enabled) {
      return;
    }
    await initializeDateFormatting();
    ctx = MediumRepositoryContext();
    upstream = TimelineRepository(ctx.db);
    fork = DriftLocalAssetSearch(ctx.db);

    final fill = Stopwatch()..start();
    for (final owner in _sizes.keys) {
      await ctx.newUser(id: owner, email: '$owner@skylab.test');
    }
    const makes = ['Apple', 'Canon', 'Sony', 'Fujifilm', null];
    const cities = ['Leeds', 'Lyon', 'Kyoto', 'Porto', null];
    // The same library on every run, with properties that do not depend on each other.
    final random = math.Random(42);
    var number = 0;
    for (final MapEntry(key: owner, value: size) in _sizes.entries) {
      for (var start = 0; start < size; start += 5000) {
        await ctx.db.batch((batch) {
          for (var i = start; i < start + 5000 && i < size; i++) {
            final n = number++;
            // Spread over about eleven years, a few dozen a day.
            final taken = DateTime.utc(2026, 12, 4, 12).subtract(Duration(minutes: random.nextInt(11 * 365 * 24 * 60)));
            final isVideo = random.nextInt(12) == 0;
            final isScreenshot = !isVideo && random.nextInt(40) == 0;
            final make = isScreenshot ? null : makes[random.nextInt(makes.length)];
            final city = cities[random.nextInt(cities.length)];
            final landscape = random.nextBool();
            final id = '$owner-${i.toString().padLeft(6, '0')}';
            batch.insert(
              ctx.db.remoteAssetEntity,
              RemoteAssetEntityCompanion.insert(
                id: id,
                name: isVideo ? 'MOV_$n.mov' : (isScreenshot ? 'Screenshot $n.png' : 'IMG_$n.jpg'),
                type: isVideo ? AssetType.video : AssetType.image,
                createdAt: Value(taken),
                updatedAt: Value(taken),
                ownerId: owner,
                checksum: 'checksum-$id',
                visibility: random.nextInt(50) == 0 ? AssetVisibility.archive : AssetVisibility.timeline,
                durationMs: Value(isVideo ? 1000 + random.nextInt(900000) : 0),
                width: Value(landscape ? 4032 : 3024),
                height: Value(landscape ? 3024 : 4032),
                isFavorite: Value(owner == _me && random.nextInt(25) == 0),
                localDateTime: Value(taken),
                groupDate: Value(timelineGroupDate(taken)),
                uploadedAt: Value(taken.add(const Duration(hours: 1))),
              ),
            );
            batch.insert(
              ctx.db.remoteExifEntity,
              RemoteExifEntityCompanion.insert(
                assetId: id,
                make: Value(make),
                model: Value(make == null ? null : 'Model ${random.nextInt(7)}'),
                iso: Value(make == null ? null : 100 * (1 + random.nextInt(32))),
                fNumber: Value(make == null ? null : 1.8 + random.nextInt(10) / 2),
                fileSize: Value(500000 + random.nextInt(40000000)),
                city: Value(city),
                country: Value(city == null ? null : 'Country ${random.nextInt(4)}'),
                latitude: Value(city == null ? null : 40 + random.nextInt(1000) / 100),
                longitude: Value(city == null ? null : -5 + random.nextInt(1500) / 100),
                description: Value(random.nextInt(200) == 0 ? 'receipt for the garden $n' : null),
                rating: Value(random.nextInt(30) == 0 ? 1 + random.nextInt(5) : null),
              ),
            );
          }
        });
      }
    }
    // Two albums: a small one (500 assets of all three owners) and a large one (20,000).
    await ctx.newRemoteAlbum(id: _smallAlbum, name: 'Small album', ownerId: _me);
    await ctx.newRemoteAlbum(id: _largeAlbum, name: 'Large album', ownerId: _me);
    await ctx.db.batch((batch) {
      for (final MapEntry(key: owner, value: size) in _sizes.entries) {
        for (var i = 0; i < size; i++) {
          final id = '$owner-${i.toString().padLeft(6, '0')}';
          if (i % (size ~/ 167) == 0) {
            batch.insert(
              ctx.db.remoteAlbumAssetEntity,
              RemoteAlbumAssetEntityCompanion.insert(albumId: _smallAlbum, assetId: id),
            );
          }
          if (owner == _me && i % 5 == 0) {
            batch.insert(
              ctx.db.remoteAlbumAssetEntity,
              RemoteAlbumAssetEntityCompanion.insert(albumId: _largeAlbum, assetId: id),
            );
          }
        }
      }
    });
    print('SKYLAB_BENCH filled $number assets in ${fill.elapsedMilliseconds} ms');
  });

  tearDownAll(() async {
    if (enabled) {
      await ctx.dispose();
    }
  });

  /// The median of five runs, in milliseconds, after one run to warm the page cache.
  Future<double> time(Future<Object?> Function() run) async {
    await run();
    final samples = <int>[];
    for (var i = 0; i < 5; i++) {
      final watch = Stopwatch()..start();
      await run();
      samples.add(watch.elapsedMicroseconds);
    }
    samples.sort();
    return samples[2] / 1000;
  }

  Future<void> report(String name, Future<Object?> Function() run, {Object? size}) async {
    final ms = await time(run);
    final result = size == null ? '' : ' ($size)';
    print('SKYLAB_BENCH ${name.padRight(58)} ${ms.toStringAsFixed(1).padLeft(8)} ms$result');
  }

  LocalSearchRequest request(Set<String> owners, [SkylabQuery? query]) =>
      LocalSearchRequest(query: query ?? SkylabQuery.empty(), ownerIds: owners, currentUserId: _me, now: _now);

  SkylabQuery advanced(AdvancedCriteria criteria, [SearchSort sort = SearchSort.automatic]) =>
      SkylabQuery(base: emptySearchFilter(), advanced: criteria, sort: sort);

  Future<int> buckets(TimelineQuery query) async {
    final first = await query.bucketSource().first;
    return first.fold<int>(0, (sum, bucket) => sum + bucket.assetCount);
  }

  test('timelines: upstream next to the fork', skip: enabled ? false : 'set SKYLAB_BENCH=1', () async {
    final everyone = [_me, _partnerA, _partnerB];

    // What the app does when it shows all libraries: upstream's own query, in both releases.
    final main = upstream.main(everyone, GroupAssetsBy.day);
    await report('upstream main timeline, buckets (all libraries)', () => buckets(main), size: await buckets(main));
    await report('upstream main timeline, first 1,024 assets', () => main.assetSource(0, 1024));
    await report('upstream main timeline, 1,024 assets at 75,000', () => main.assetSource(75000, 1024));

    // Upstream's query for one library (the partner screen), as a yardstick for the fork's.
    final remote = upstream.remote(_partnerA, GroupAssetsBy.day);
    await report('upstream one-library timeline, buckets', () => buckets(remote), size: await buckets(remote));
    await report('upstream one-library timeline, first 1,024 assets', () => remote.assetSource(0, 1024));

    // The fork's timeline when the app is limited to chosen libraries.
    for (final (label, owners) in [
      ('one partner', {_partnerA}),
      ('my library', {_me}),
      ('my library and one partner', {_me, _partnerA}),
    ]) {
      final scoped = fork.timeline(
        request(owners),
        groupBy: GroupAssetsBy.day,
        origin: TimelineOrigin.main,
        collapseStacks: true,
      );
      await report('fork timeline, buckets ($label)', () => buckets(scoped), size: await buckets(scoped));
      await report('fork timeline, first 1,024 assets ($label)', () => scoped.assetSource(0, 1024));
    }
    final deep = fork.timeline(
      request({_me}),
      groupBy: GroupAssetsBy.day,
      origin: TimelineOrigin.main,
      collapseStacks: true,
    );
    await report('fork timeline, 1,024 assets at 75,000 (my library)', () => deep.assetSource(75000, 1024));

    // The category screens: upstream's query for the own library, the fork's for chosen ones.
    final videos = upstream.video(_me, GroupAssetsBy.day);
    await report('upstream videos, buckets (my library)', () => buckets(videos), size: await buckets(videos));
    final scopedVideos = fork.timeline(
      request(everyone.toSet(), advanced(const AdvancedCriteria(media: MediaCriteria(kinds: {MediaKind.video})))),
      groupBy: GroupAssetsBy.day,
      origin: TimelineOrigin.video,
    );
    await report(
      'fork videos, buckets (all three libraries)',
      () => buckets(scopedVideos),
      size: await buckets(scopedVideos),
    );
  });

  test('searches answered by the database', skip: enabled ? false : 'set SKYLAB_BENCH=1', () async {
    final all = {_me, _partnerA, _partnerB};
    final cases = <(String, SkylabQuery)>[
      ('file name contains "Screenshot"', SkylabQuery(base: emptySearchFilter().copyWith(filename: 'Screenshot'))),
      ('description contains "receipt"', SkylabQuery(base: emptySearchFilter().copyWith(description: 'receipt'))),
      (
        'videos longer than 5 minutes',
        advanced(
          const AdvancedCriteria(
            media: MediaCriteria(kinds: {MediaKind.video}, duration: NumRange(min: 300)),
          ),
        ),
      ),
      (
        'taken in the last 30 days',
        advanced(
          const AdvancedCriteria(
            dates: [DateFilter(field: DateField.taken, criterion: PresetDate(RelativeDatePreset.last30Days))],
          ),
        ),
      ),
      (
        'on this day in earlier years',
        advanced(
          const AdvancedCriteria(
            dates: [DateFilter(field: DateField.taken, criterion: OnThisDay())],
          ),
        ),
      ),
      (
        'camera make Canon or Sony, ISO from 1600',
        advanced(
          const AdvancedCriteria(
            camera: CameraCriteria(makes: {'Canon', 'Sony'}, iso: NumRange(min: 1600)),
          ),
        ),
      ),
      (
        'city Kyoto or Porto, with GPS',
        advanced(const AdvancedCriteria(location: LocationCriteria(cities: {'Kyoto', 'Porto'}, hasGps: true))),
      ),
      (
        'within 50 km of a place',
        advanced(
          const AdvancedCriteria(
            location: LocationCriteria(near: GeoRadius(latitude: 45, longitude: 2, kilometres: 50)),
          ),
        ),
      ),
      (
        'file size from 30 MB, largest first',
        advanced(
          const AdvancedCriteria(
            media: MediaCriteria(fileSize: NumRange(min: 30 * 1048576)),
          ),
          SearchSort.fileSizeLargest,
        ),
      ),
      (
        'likely screenshots, not in any album',
        advanced(
          const AdvancedCriteria(
            media: MediaCriteria(screenshot: true),
            organisation: OrganisationCriteria(inAnyAlbum: false),
          ),
        ),
      ),
      (
        'rated 4 or more, highest first',
        advanced(
          const AdvancedCriteria(organisation: OrganisationCriteria(rating: NumRange(min: 4))),
          SearchSort.ratingHighest,
        ),
      ),
    ];

    for (final (label, query) in cases) {
      final wanted = request(all, query);
      final total = await fork.count(wanted);
      await report('$label: first 500', () => fork.page(wanted, offset: 0, limit: 500), size: '$total found');
      await report('$label: exact count', () => fork.count(wanted));
    }

    // Searches limited to an album: the album is a few hundred assets among 150,000.
    AdvancedCriteria inAlbum(String id, [MediaCriteria media = const MediaCriteria()]) => AdvancedCriteria(
      media: media,
      organisation: OrganisationCriteria(
        albumsAny: [NamedRef(id: id, name: '')],
      ),
    );
    const onlyVideos = MediaCriteria(kinds: {MediaKind.video});
    for (final (label, query) in [
      ('small album, videos, longest first', advanced(inAlbum(_smallAlbum, onlyVideos), SearchSort.durationLongest)),
      ('small album, everything, largest file first', advanced(inAlbum(_smallAlbum), SearchSort.fileSizeLargest)),
      ('large album, videos, shortest first', advanced(inAlbum(_largeAlbum, onlyVideos), SearchSort.durationShortest)),
      (
        'not in the large album, newest first',
        advanced(
          const AdvancedCriteria(
            organisation: OrganisationCriteria(
              albumsNone: [NamedRef(id: _largeAlbum, name: '')],
            ),
          ),
        ),
      ),
    ]) {
      final wanted = request(all, query);
      final total = await fork.count(wanted);
      await report('$label: first 500', () => fork.page(wanted, offset: 0, limit: 500), size: '$total found');
      await report('$label: exact count', () => fork.count(wanted));
    }
    await report('albums and their names', () => fork.albums());
    await report('owners of what the small album holds', () => fork.albumOwnerIds({_smallAlbum}));
    await report(
      'values to sort 500 server results by file size',
      () => fork.sortValues(all, [
        for (var i = 0; i < 500; i++) '$_me-${(i * 97).toString().padLeft(6, '0')}',
      ], SortField.fileSize),
    );
    final albumPlan = searchPageSql(
      request(all, advanced(inAlbum(_smallAlbum, onlyVideos), SearchSort.durationLongest)),
      offset: 0,
      limit: 500,
    )!;
    for (final row
        in await ctx.db.customSelect('EXPLAIN QUERY PLAN ${albumPlan.sql}', variables: albumPlan.variables).get()) {
      print('SKYLAB_BENCH plan for an album search: ${row.data['detail']}');
    }

    // A page of smart-search results checked against the database (one query per server page).
    final candidates = [for (var i = 0; i < 1000; i++) '$_me-${(i * 97).toString().padLeft(6, '0')}'];
    final check = request({_partnerA, _me}, cases[2].$2);
    await report('1,000 server candidates checked', () => fork.filterIds(check, candidates));

    await report('lists for the filter sheet (cameras, places, …)', () => fork.facets(all));
    await report('places in chosen libraries', () => fork.places({_me, _partnerA}));

    // Which index each kind of statement uses.
    for (final (label, statement) in [
      ('timeline buckets', searchBucketsSql(request({_partnerA}), groupBy: GroupAssetsBy.day, collapseStacks: true)),
      ('search page', searchPageSql(request(all, cases[0].$2), offset: 0, limit: 500)),
      ('search page, camera', searchPageSql(request(all, cases[5].$2), offset: 0, limit: 500)),
    ]) {
      final plan = await ctx.db
          .customSelect('EXPLAIN QUERY PLAN ${statement!.sql}', variables: statement.variables)
          .get();
      for (final row in plan) {
        print('SKYLAB_BENCH plan for $label: ${row.data['detail']}');
      }
    }
  });
}
