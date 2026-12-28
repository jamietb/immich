// SL-007 – View in timeline on a large library: 160,000 asset records of three owners in the
// app's database (410,000 with SKYLAB_BENCH=1), and what finding one of them costs wherever
// it lies: at the newest end, in the middle, at the oldest end, in a day of 6,000, among 300
// that share an instant, in a partner's library, grouped by day and by month.
//
//   flutter test test/skylab/locate/locate_large_library_test.dart
//   SKYLAB_BENCH=1 flutter test test/skylab/locate/locate_large_library_test.dart
//
// What is asserted is what does not depend on the machine: the position is the timeline's
// own, and the number of pages and of assets read is small and does not grow with what lies
// before the asset. The times are printed (lines starting "SKYLAB_LOCATE"); they are from the
// Mac's SQLite and say how the steps compare, not what a device takes.

// ignore_for_file: avoid_print

import 'dart:io';
import 'dart:math';

import 'package:drift/drift.dart' hide isNotNull, isNull;
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/data/db/main/table/remote/asset.drift.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/timeline.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/infrastructure/repositories/timeline.repository.dart';
import 'package:immich_mobile/skylab/locate/locate_model.dart';
import 'package:immich_mobile/skylab/locate/locate_providers.dart';
import 'package:immich_mobile/skylab/locate/locate_search.dart';
import 'package:immich_mobile/skylab/perf/timeline_index.dart';
import 'package:immich_mobile/skylab/perf/timeline_window.dart';
import 'package:immich_mobile/skylab/search/local_search.repository.dart';
import 'package:immich_mobile/utils/datetime_helpers.dart';
import 'package:intl/date_symbol_data_local.dart';

import '../../medium/repository_context.dart';

const _me = 'me';
const _alex = 'alex';
const _casey = 'casey';

/// A timeline that counts what is read from it.
class _Counted {
  _Counted(TimelineQuery query) {
    service = TimelineService((
      assetSource: (offset, count) async {
        final watch = Stopwatch()..start();
        final page = await query.assetSource(offset, count);
        pages++;
        assets += page.length;
        micros += watch.elapsedMicroseconds;
        return page;
      },
      bucketSource: query.bucketSource,
      origin: query.origin,
    ));
  }

  late final TimelineService service;
  int pages = 0;
  int assets = 0;
  int micros = 0;
  List<LocateBucket> buckets = const [];

  Future<void> ready() async {
    final watch = Stopwatch()..start();
    final list = await service.watchBuckets().first;
    bucketMillis = watch.elapsedMilliseconds;
    await pumpEventQueue();
    var first = 0;
    buckets = [
      for (final bucket in list) (bucket: bucket, firstAssetIndex: (first += bucket.assetCount) - bucket.assetCount),
    ];
    reset();
  }

  int bucketMillis = 0;

  int get total => buckets.isEmpty ? 0 : buckets.last.firstAssetIndex + buckets.last.bucket.assetCount;

  void reset() {
    pages = 0;
    assets = 0;
    micros = 0;
  }
}

void main() {
  final large = Platform.environment['SKYLAB_BENCH'] == '1';
  // Assets per owner: the user, a partner in the timeline, a partner outside it.
  final sizes = large ? {_me: 250000, _alex: 100000, _casey: 60000} : {_me: 100000, _alex: 40000, _casey: 20000};
  final total = sizes.values.reduce((a, b) => a + b);

  late MediumRepositoryContext ctx;
  late DriftLocalAssetSearch search;
  late LocateResolver resolver;
  final createdAt = <String, DateTime>{};

  const import = 6000;
  const burst = 300;
  final importDay = DateTime(2021, 3, 14, 9);
  final burstInstant = DateTime(2019, 8, 2, 16, 20, 5);

  setUpAll(() async {
    await initializeDateFormatting('en');
    ctx = MediumRepositoryContext();
    search = DriftLocalAssetSearch(ctx.db);
    const situation = LocateSituation(
      ownUserId: _me,
      shownOwnerIds: {_me, _alex},
      shownIncludesDevice: true,
      sharingPartnerIds: {_alex, _casey},
      browseOnly: false,
    );
    resolver = LocateResolver(search: search, situation: () => situation);

    final fill = Stopwatch()..start();
    for (final owner in sizes.keys) {
      await ctx.newUser(id: owner, email: '$owner@skylab.test');
    }
    // The same library on every run: about eleven years, a few dozen a day, with one day
    // that holds an import of 6,000 and one instant shared by 300 (a burst, or files
    // without a date of their own).
    final random = Random(2026);
    for (final MapEntry(key: owner, value: size) in sizes.entries) {
      for (var start = 0; start < size; start += 5000) {
        await ctx.db.batch((batch) {
          for (var i = start; i < start + 5000 && i < size; i++) {
            final DateTime taken;
            if (owner == _me && i < import) {
              taken = importDay.add(Duration(seconds: i * 7));
            } else if (owner == _me && i < import + burst) {
              taken = burstInstant;
            } else {
              taken = DateTime(2026, 12, 20, 12).subtract(Duration(minutes: random.nextInt(11 * 365 * 24 * 60)));
            }
            final id = '$owner-${i.toString().padLeft(6, '0')}';
            createdAt[id] = taken;
            final isVideo = i % 13 == 0;
            batch.insert(
              ctx.db.remoteAssetEntity,
              RemoteAssetEntityCompanion.insert(
                id: id,
                name: isVideo ? 'MOV_$i.mov' : 'IMG_$i.jpg',
                type: isVideo ? AssetType.video : AssetType.image,
                createdAt: Value(taken),
                updatedAt: Value(taken),
                ownerId: owner,
                checksum: 'checksum-$id',
                visibility: i % 53 == 52 ? AssetVisibility.archive : AssetVisibility.timeline,
                durationMs: Value(isVideo ? 9000 : 0),
                width: const Value(4032),
                height: const Value(3024),
                localDateTime: Value(taken),
                groupDate: Value(timelineGroupDate(taken)),
                uploadedAt: Value(taken.add(const Duration(hours: 1))),
              ),
            );
          }
        });
      }
    }
    await ensureTimelineIndex(ctx.db);
    print(
      'SKYLAB_LOCATE library: $total asset records of ${sizes.length} owners, filled in ${fill.elapsedMilliseconds} ms',
    );
  });

  tearDownAll(() => ctx.dispose());

  RemoteAsset viewed(String id) => RemoteAsset(
    id: id,
    name: '$id.jpg',
    ownerId: id.substring(0, id.indexOf('-')),
    checksum: 'c',
    type: AssetType.image,
    createdAt: DateTime(2000),
    updatedAt: DateTime(2000),
    isEdited: false,
  );

  /// Resolves and finds [id] in [timeline], several times over, and reports the median.
  Future<({LocateResult result, LocateGo go, int resolveMicros, int findMicros, int pages, int assets})> locate(
    _Counted timeline,
    String id,
  ) async {
    final resolveTimes = <int>[];
    final findTimes = <int>[];
    late LocateResult result;
    late LocateGo go;
    var pages = 0;
    var assets = 0;
    for (var run = 0; run < 5; run++) {
      final resolving = Stopwatch()..start();
      go = await resolver.resolve(viewed(id)) as LocateGo;
      resolveTimes.add(resolving.elapsedMicroseconds);
      // Each time from elsewhere: the timeline holds another part of the library, as it does
      // when an asset is opened from a search.
      await timeline.service.loadAssets((run.isEven ? 0 : timeline.total ~/ 3) + run, 1);
      timeline.reset();
      final finding = Stopwatch()..start();
      result = await findInTimeline(
        service: timeline.service,
        buckets: timeline.buckets,
        key: go.key,
        day: go.day,
        createdAt: go.createdAt,
      );
      findTimes.add(finding.elapsedMicroseconds);
      pages = timeline.pages;
      assets = timeline.assets;
    }
    resolveTimes.sort();
    findTimes.sort();
    return (
      result: result,
      go: go,
      resolveMicros: resolveTimes[2],
      findMicros: findTimes[2],
      pages: pages,
      assets: assets,
    );
  }

  String ms(int micros) => (micros / 1000).toStringAsFixed(1);

  /// The newest, a middle and the oldest asset that [owners]' timeline shows.
  Future<List<String>> ends(List<String> owners) async {
    final marks = owners.map((_) => '?').join(', ');
    final rows = await ctx.db
        .customSelect(
          'SELECT id FROM remote_asset_entity WHERE owner_id IN ($marks) AND visibility = 0 '
          'ORDER BY group_date DESC, created_at DESC',
          variables: [for (final owner in owners) Variable<String>(owner)],
        )
        .map((row) => row.read<String>('id'))
        .get();
    return [rows.first, rows[rows.length ~/ 2], rows.last];
  }

  for (final groupBy in const [GroupAssetsBy.day, GroupAssetsBy.month]) {
    test(
      'the main timeline, grouped by ${groupBy.name}: an asset is found at its position, with a page or a few',
      () async {
        final timeline = _Counted(TimelineRepository(ctx.db).main([_me, _alex], groupBy));
        await timeline.ready();
        addTearDown(timeline.service.dispose);
        final shown = sizes[_me]! + sizes[_alex]!;
        expect(timeline.total, inInclusiveRange((shown * 0.97).floor(), shown));
        print(
          'SKYLAB_LOCATE ${groupBy.name}: ${timeline.total} assets shown in ${timeline.buckets.length} buckets '
          '(read in ${timeline.bucketMillis} ms, as for any timeline)',
        );

        // The timeline's own order, to compare with: every ID once.
        final truth = <String, int>{};
        final whole = await TimelineRepository(ctx.db).main([_me, _alex], groupBy).assetSource(0, 2000000);
        for (var i = 0; i < whole.length; i++) {
          truth[whole[i].remoteId!] = i;
        }
        expect(truth.length, timeline.total);

        final [newest, middle, oldest] = await ends([_me, _alex]);
        // A day of this library is a few dozen assets, a month about a thousand: one page, or
        // one or two more until what is older for certain is reached.
        final ordinary = groupBy == GroupAssetsBy.day ? 1 : 4;
        final cases = <(String, String, int)>[
          ('the newest asset', newest, ordinary),
          ('an asset in the middle', middle, ordinary),
          ('the oldest asset', oldest, ordinary),
          ('of an import of 6,000: the newest', 'me-${(import - 1).toString().padLeft(6, '0')}', 14),
          ('of an import of 6,000: one in the middle', 'me-003000', 14),
          ('of an import of 6,000: the oldest', 'me-000000', 14),
          ('one of 300 at one instant', 'me-${(import + 137).toString().padLeft(6, '0')}', 14),
          ('a partner\'s, in the timeline', 'alex-020000', 14),
        ];
        for (final (what, id, mostPages) in cases) {
          final found = await locate(timeline, id);

          expect(found.result.end, LocateEnd.found, reason: '$what ($id)');
          expect(found.result.index, truth[id], reason: '$what: the timeline\'s own position');
          expect(found.go.scope, const LocateScope.shown());
          expect(found.pages, lessThanOrEqualTo(mostPages), reason: what);
          // Never the way to the asset: what is read does not grow with what lies before it.
          expect(found.assets, lessThanOrEqualTo(mostPages * (kLocatePage + 256)), reason: what);
          print(
            'SKYLAB_LOCATE ${groupBy.name}: $what, at ${found.result.index} of ${timeline.total}: '
            'where it lies ${ms(found.resolveMicros)} ms, its position ${ms(found.findMicros)} ms '
            '(${found.pages} pages, ${found.assets} assets read)',
          );
        }
      },
      timeout: const Timeout(Duration(minutes: 5)),
    );
  }

  test('a partner outside the timeline: found in that partner\'s library alone', () async {
    final timeline = _Counted(remoteOnlyTimeline(ctx.db, [_casey], GroupAssetsBy.day, TimelineOrigin.remoteAssets));
    await timeline.ready();
    addTearDown(timeline.service.dispose);
    final whole = await remoteOnlyTimeline(
      ctx.db,
      [_casey],
      GroupAssetsBy.day,
      TimelineOrigin.remoteAssets,
    ).assetSource(0, 2000000);
    expect(whole.every((asset) => (asset as RemoteAsset).ownerId == _casey), isTrue);
    expect(timeline.total, whole.length);

    final ids = await ends([_casey]);
    for (final (what, id) in [('the newest', ids[0]), ('one in the middle', ids[1]), ('the oldest', ids[2])]) {
      final found = await locate(timeline, id);

      expect(found.go.scope, const LocateScope.partner(_casey));
      expect(found.result.index, whole.indexWhere((asset) => asset.remoteId == id), reason: what);
      expect(found.pages, lessThanOrEqualTo(1));
      print(
        'SKYLAB_LOCATE partner library of ${timeline.total}: $what, at ${found.result.index}: '
        'where it lies ${ms(found.resolveMicros)} ms, its position ${ms(found.findMicros)} ms '
        '(${found.pages} pages, ${found.assets} assets read)',
      );
    }
  });

  test('what has no place is known from one lookup, and nothing of the timeline is read', () async {
    // Every 53rd asset is archived.
    final watch = Stopwatch()..start();
    final decision = await resolver.resolve(viewed('me-050031'));
    print('SKYLAB_LOCATE an archived asset: said so in ${ms(watch.elapsedMicroseconds)} ms');

    expect(createdAt.containsKey('me-050031'), isTrue);
    expect(50031 % 53, 52);
    expect((decision as LocateNo).why, LocateRefusal.archived);
    expect((await resolver.resolve(viewed('me-999999')) as LocateNo).why, LocateRefusal.notSynchronised);
  });
}
