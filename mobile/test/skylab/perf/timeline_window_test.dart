// SL-006 – a page of the main timeline read from the days it lies in is the page upstream
// reads from the whole library: the same assets, in the same order, for every page.
//
// When upstream changes its statement (`mergedAsset` in merged_asset.drift) or the way it
// turns a row into an asset, this test fails until `timeline_window.dart` follows.

import 'dart:math';

import 'package:drift/drift.dart' hide isNull;
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/data/db/main/table/remote/stack.drift.dart';
import 'package:immich_mobile/domain/models/album/local_album.model.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/timeline.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/infrastructure/repositories/timeline.repository.dart';
import 'package:immich_mobile/skylab/perf/timeline_index.dart';
import 'package:immich_mobile/skylab/perf/timeline_window.dart';
import 'package:intl/date_symbol_data_local.dart';

import '../../medium/repository_context.dart';

String _id(BaseAsset asset) => asset is RemoteAsset ? 'r:${asset.id}' : 'l:${(asset as LocalAsset).id}';

void main() {
  group('TimelinePages', () {
    TimeBucket day(int year, int month, int day, int count) =>
        TimeBucket(date: DateTime(year, month, day), assetCount: count);

    test('the days a page lies in, and where it starts among them', () {
      final pages = TimelinePages(GroupAssetsBy.day)
        ..remember([day(2026, 12, 26, 10), day(2026, 12, 24, 5), day(2026, 3, 1, 20), day(2019, 7, 4, 1)]);
      // Positions: 0-9, 10-14, 15-34, 35.
      expect('${pages.of(0, 3)}', '2026-12-26..2026-12-26+0');
      expect('${pages.of(9, 1)}', '2026-12-26..2026-12-26+9');
      expect('${pages.of(9, 2)}', '2026-12-24..2026-12-26+9');
      expect('${pages.of(10, 5)}', '2026-12-24..2026-12-24+0');
      expect('${pages.of(12, 10)}', '2026-03-01..2026-12-24+2');
      expect('${pages.of(34, 1)}', '2026-03-01..2026-03-01+19');
      expect('${pages.of(35, 1)}', '2019-07-04..2019-07-04+0');
      expect('${pages.of(0, 1024)}', '2019-07-04..2026-12-26+0', reason: 'more than there is: to the last day');
      expect('${pages.of(20, 1024)}', '2019-07-04..2026-03-01+5');
    });

    test('a month is all of its days', () {
      final pages = TimelinePages(GroupAssetsBy.month)..remember([day(2026, 12, 1, 10), day(2026, 2, 1, 5)]);
      expect('${pages.of(0, 3)}', '2026-12-01..2026-12-31+0');
      expect('${pages.of(8, 5)}', '2026-02-01..2026-12-31+8');
      expect('${pages.of(12, 2)}', '2026-02-01..2026-02-31+2');
    });

    test('nothing to go by: no buckets yet, a page beyond the end, buckets without dates', () {
      final pages = TimelinePages(GroupAssetsBy.day);
      expect(pages.of(0, 10), isNull);
      pages.remember([day(2026, 1, 1, 4)]);
      expect(pages.of(4, 10), isNull);
      expect(pages.of(-1, 10), isNull);
      expect(pages.of(0, 0), isNull);
      pages.remember(const [Bucket(assetCount: 9)]);
      expect(pages.of(0, 5), isNull);
    });
  });

  group('against upstream\'s statement', () {
    late MediumRepositoryContext ctx;
    late List<String> owners;

    setUpAll(() => initializeDateFormatting('en'));

    setUp(() async {
      ctx = MediumRepositoryContext();
      final random = Random(6);
      final me = (await ctx.newUser()).id;
      final partner = (await ctx.newUser()).id;
      final other = (await ctx.newUser()).id;
      final stranger = (await ctx.newUser()).id;
      owners = [me, partner, other];

      // 700 assets of four owners on 90 days over three years, no two at the same instant.
      final stacks = <String>[];
      for (var i = 0; i < 700; i++) {
        final owner = [me, me, me, partner, partner, other, stranger][random.nextInt(7)];
        final taken = DateTime(2024, 1, 1, 8).add(Duration(days: random.nextInt(90) * 12, seconds: i * 37));
        final roll = random.nextInt(100);
        String? stack;
        if (roll < 6 && owner == me) {
          // Three stacks: the first asset of each is its primary and the only one shown.
          if (stacks.length < 3) {
            stacks.add('stack-${stacks.length}');
            await ctx.db
                .into(ctx.db.stackEntity)
                .insert(StackEntityCompanion.insert(id: stacks.last, ownerId: me, primaryAssetId: 'asset-$i'));
          }
          stack = stacks[random.nextInt(stacks.length)];
        }
        await ctx.newRemoteAsset(
          id: 'asset-$i',
          ownerId: owner,
          createdAt: taken,
          // Some far from home: the day they are shown under is not the day of the instant.
          localDateTime: roll > 90 ? taken.add(const Duration(hours: 11)) : null,
          deletedAt: roll == 50 ? DateTime(2026) : null,
          visibility: roll == 51 || roll == 52 ? AssetVisibility.archive : null,
          type: roll > 80 ? AssetType.video : null,
          isFavorite: roll == 7,
          stackId: stack,
          checksum: 'checksum-$i',
        );
      }

      // On the device: photographs in an album chosen for backup (shown), in an excluded album
      // (not shown), in no album (not shown), and one that is on the server already (shown once).
      final chosen = await ctx.newLocalAlbum(backupSelection: BackupSelection.selected);
      final excluded = await ctx.newLocalAlbum(backupSelection: BackupSelection.excluded);
      for (var i = 0; i < 60; i++) {
        final local = await ctx.newLocalAsset(
          id: 'local-$i',
          createdAt: DateTime(2024, 2, 1, 9).add(Duration(days: random.nextInt(90) * 12, seconds: i * 53)),
        );
        if (i % 3 != 2) {
          await ctx.newLocalAlbumAsset(albumId: chosen.id, assetId: local.id);
        }
        if (i % 10 == 0) {
          await ctx.newLocalAlbumAsset(albumId: excluded.id, assetId: local.id);
        }
      }
    });

    tearDown(() async {
      await ctx.dispose();
    });

    for (final groupBy in const [GroupAssetsBy.day, GroupAssetsBy.month]) {
      test('every page is upstream\'s page, grouped by ${groupBy.name}', () async {
        final query = TimelineRepository(ctx.db).main(owners, groupBy);
        // Before the buckets are known a page is upstream's own.
        final whole = await query.assetSource(0, 100000);
        expect(whole.length, inInclusiveRange(550, 720));
        expect(whole.whereType<LocalAsset>(), isNotEmpty);
        expect(
          whole.whereType<RemoteAsset>().where((asset) => asset.stackId != null),
          isNotEmpty,
          reason: 'a stack shows as one',
        );

        final buckets = await query.bucketSource().first;
        expect(buckets.fold<int>(0, (sum, bucket) => sum + bucket.assetCount), whole.length);
        expect(buckets.length, greaterThan(groupBy == GroupAssetsBy.day ? 60 : 20));

        var pages = 0;
        for (final count in const [1, 7, 64, 300, 1024]) {
          for (var offset = 0; offset < whole.length; offset += count == 1 ? 13 : max(1, count ~/ 3)) {
            final expected = whole.sublist(offset, min(offset + count, whole.length));
            final page = await query.assetSource(offset, count);
            expect(page.map(_id), expected.map(_id), reason: 'offset $offset, count $count');
            expect(page, expected, reason: 'the same assets field by field (offset $offset, count $count)');
            pages++;
          }
        }
        expect(pages, greaterThan(150));
      });
    }

    for (final groupBy in const [GroupAssetsBy.day, GroupAssetsBy.month]) {
      test(
        'Browse-only mode: upstream\'s timeline without the photographs of the device, by ${groupBy.name}',
        () async {
          final upstream = await TimelineRepository(ctx.db).main(owners, groupBy).assetSource(0, 100000);
          final onServer = upstream.whereType<RemoteAsset>().toList();
          expect(onServer.length, lessThan(upstream.length), reason: 'the library of this test has both');

          final query = remoteOnlyTimeline(ctx.db, owners, groupBy, TimelineOrigin.main);
          // Before the buckets are known: by position, as upstream.
          expect((await query.assetSource(0, 100000)).map(_id), onServer.map(_id));
          expect((await query.assetSource(40, 25)).map(_id), onServer.sublist(40, 65).map(_id));

          final buckets = await query.bucketSource().first;
          expect(buckets.fold<int>(0, (sum, bucket) => sum + bucket.assetCount), onServer.length);
          // The days are upstream's days, less those that only the device has photographs of.
          final days = <DateTime, int>{};
          for (final bucket in (await TimelineRepository(
            ctx.db,
          ).main(owners, groupBy).bucketSource().first).cast<TimeBucket>()) {
            days[bucket.date] = bucket.assetCount;
          }
          for (final bucket in buckets.cast<TimeBucket>()) {
            expect(days.containsKey(bucket.date), isTrue, reason: '${bucket.date}');
            expect(bucket.assetCount, lessThanOrEqualTo(days[bucket.date]!));
          }
          for (final count in const [1, 64, 1024]) {
            for (var offset = 0; offset < onServer.length; offset += count == 1 ? 17 : count ~/ 2) {
              final page = await query.assetSource(offset, count);
              expect(
                page,
                onServer.sublist(offset, min(offset + count, onServer.length)),
                reason: 'offset $offset, count $count',
              );
            }
          }
        },
      );
    }

    test('the fork\'s index: made once, harmless twice, and what upstream\'s bucket query then reads', () async {
      Future<String> plan() async =>
          (await ctx.db
                  .customSelect(
                    'EXPLAIN QUERY PLAN SELECT COUNT(*), rae.group_date FROM remote_asset_entity rae '
                    'LEFT JOIN stack_entity se ON rae.stack_id = se.id WHERE rae.deleted_at IS NULL AND rae.visibility = 0 '
                    'AND rae.owner_id IN (?1, ?2) AND rae.group_date IS NOT NULL '
                    'AND (rae.stack_id IS NULL OR rae.id = se.primary_asset_id) GROUP BY rae.group_date',
                    variables: [Variable(owners[0]), Variable(owners[1])],
                  )
                  .get())
              .map((row) => row.read<String>('detail'))
              .join(' | ');

      expect(await plan(), isNot(contains(kTimelineIndex)));
      final before = await TimelineRepository(ctx.db).main(owners, GroupAssetsBy.day).assetSource(0, 100000);
      final bucketsBefore = await ctx.db.mergedAssetDrift.mergedBucket(groupBy: 0, userIds: owners).get();

      forgetTimelineIndex();
      await ensureTimelineIndex(ctx.db);
      await ctx.db.customStatement(kTimelineIndexStatement);
      expect(await plan(), contains('COVERING INDEX $kTimelineIndex'), reason: 'the table is not gone to any more');

      // Nothing about what is read has changed.
      final bucketsAfter = await ctx.db.mergedAssetDrift.mergedBucket(groupBy: 0, userIds: owners).get();
      expect(
        bucketsAfter.map((bucket) => (bucket.bucketDate, bucket.assetCount)),
        bucketsBefore.map((bucket) => (bucket.bucketDate, bucket.assetCount)),
      );
      expect(await TimelineRepository(ctx.db).main(owners, GroupAssetsBy.day).assetSource(0, 100000), before);
      forgetTimelineIndex();
    });

    test('a page is asked for with the window of its days', () async {
      final query = TimelineRepository(ctx.db).main(owners, GroupAssetsBy.day);
      final buckets = (await query.bucketSource().first).cast<TimeBucket>();
      final pages = TimelinePages(GroupAssetsBy.day)..remember(buckets);
      final window = pages.of(buckets.first.assetCount, 5)!;
      expect(window.offset, 0);
      final page = await mainTimelinePage(ctx.db, owners, window, 5);
      expect(page, hasLength(5));
      final statement = await ctx.db
          .customSelect(
            "EXPLAIN QUERY PLAN SELECT id FROM remote_asset_entity rae WHERE rae.deleted_at IS NULL AND rae.visibility = 0 "
            "AND rae.owner_id IN (?1, ?2) AND rae.group_date >= ?3 AND rae.group_date <= ?4",
            variables: [Variable(owners[0]), Variable(owners[1]), Variable(window.from), Variable(window.to)],
          )
          .get();
      expect(
        statement.map((row) => row.read<String>('detail')).join(' '),
        allOf(anyOf(contains('idx_remote_asset_group'), contains(kTimelineIndex)), contains('group_date>')),
        reason: 'the index answers the window: the days are found, not looked for',
      );
    });
  });
}
