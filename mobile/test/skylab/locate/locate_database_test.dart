// SL-007 – View in timeline against the app's database: what is read about an asset, and
// that every asset of a library is found at the position its timeline has it at.
//
// The timelines are the real ones: upstream's main timeline with the fork's pages by day
// (grouped by day and by month), the library of one partner, and the fork's own timeline of
// chosen partner libraries.

import 'dart:math';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/data/db/main/table/remote/stack.drift.dart';
import 'package:immich_mobile/domain/models/album/local_album.model.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/timeline.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/infrastructure/repositories/timeline.repository.dart';
import 'package:immich_mobile/skylab/locate/locate_model.dart';
import 'package:immich_mobile/skylab/locate/locate_providers.dart';
import 'package:immich_mobile/skylab/locate/locate_search.dart';
import 'package:immich_mobile/skylab/perf/timeline_window.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/local_search.repository.dart';
import 'package:immich_mobile/skylab/search/local_search.sql.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/utils/datetime_helpers.dart';
import 'package:intl/date_symbol_data_local.dart';

import '../../medium/repository_context.dart';

/// A timeline with its buckets and everything it shows, in its order.
class _Shown {
  _Shown(this.service, this.buckets, this.whole);

  final TimelineService service;
  final List<LocateBucket> buckets;
  final List<BaseAsset> whole;

  static Future<_Shown> of(TimelineQuery query) async {
    final service = TimelineService(query);
    final buckets = await service.watchBuckets().first;
    await pumpEventQueue();
    var first = 0;
    final located = <LocateBucket>[];
    for (final bucket in buckets) {
      located.add((bucket: bucket, firstAssetIndex: first));
      first += bucket.assetCount;
    }
    return _Shown(service, located, await query.assetSource(0, 1000000));
  }

  int positionOf(LocateKey key) => whole.indexWhere(key.matches);

  Future<LocateResult> find(LocateGo go) =>
      findInTimeline(service: service, buckets: buckets, key: go.key, day: go.day, createdAt: go.createdAt);
}

void main() {
  late MediumRepositoryContext ctx;
  late DriftLocalAssetSearch search;
  late String me;
  late String alex;
  late String blake;
  late String stranger;

  setUpAll(() => initializeDateFormatting('en'));

  LocateSituation situation({Set<String>? shown, bool browseOnly = false}) {
    final owners = shown ?? {me, alex};
    return LocateSituation(
      ownUserId: me,
      shownOwnerIds: owners,
      shownIncludesDevice: owners.contains(me) && !browseOnly,
      sharingPartnerIds: {alex, blake},
      browseOnly: browseOnly,
    );
  }

  LocateResolver resolver(LocateSituation situation) => LocateResolver(search: search, situation: () => situation);

  RemoteAsset viewed(String id, String owner) => RemoteAsset(
    id: id,
    name: '$id.jpg',
    ownerId: owner,
    checksum: 'c-$id',
    type: AssetType.image,
    createdAt: DateTime(2000),
    updatedAt: DateTime(2000),
    isEdited: false,
  );

  group('what is read about an asset', () {
    final taken = DateTime(2024, 5, 17, 10, 30);

    setUp(() async {
      ctx = MediumRepositoryContext();
      search = DriftLocalAssetSearch(ctx.db);
      me = (await ctx.newUser()).id;
      alex = (await ctx.newUser()).id;
      blake = (await ctx.newUser()).id;
      stranger = (await ctx.newUser()).id;

      await ctx.newRemoteAsset(id: 'own', ownerId: me, createdAt: taken);
      // Taken far from home: late on the 17th here, the morning of the 18th there.
      await ctx.newRemoteAsset(
        id: 'far',
        ownerId: me,
        createdAt: DateTime(2024, 5, 17, 21),
        localDateTime: DateTime(2024, 5, 18, 8),
      );
      await ctx.newRemoteAsset(id: 'archived', ownerId: me, createdAt: taken, visibility: AssetVisibility.archive);
      await ctx.newRemoteAsset(id: 'locked', ownerId: me, createdAt: taken, visibility: AssetVisibility.locked);
      await ctx.newRemoteAsset(id: 'hidden', ownerId: me, createdAt: taken, visibility: AssetVisibility.hidden);
      await ctx.newRemoteAsset(id: 'trashed', ownerId: me, createdAt: taken, deletedAt: DateTime(2026));
      await ctx.newRemoteAsset(id: 'of-alex', ownerId: alex, createdAt: taken);
      await ctx.newRemoteAsset(id: 'of-blake', ownerId: blake, createdAt: taken);
      await ctx.newRemoteAsset(id: 'of-stranger', ownerId: stranger, createdAt: taken);

      await ctx.db
          .into(ctx.db.stackEntity)
          .insert(StackEntityCompanion.insert(id: 'stack', ownerId: me, primaryAssetId: 'primary'));
      await ctx.newRemoteAsset(id: 'primary', ownerId: me, createdAt: DateTime(2024, 3, 1, 9), stackId: 'stack');
      await ctx.newRemoteAsset(id: 'member', ownerId: me, createdAt: DateTime(2024, 3, 2, 9), stackId: 'stack');
      await ctx.newLocalAsset(id: 'on-device', createdAt: DateTime(2024, 6, 1, 12));
    });

    tearDown(() => ctx.dispose());

    test('an asset: its owner, its state, the day it is shown under and its instant', () async {
      final rows = await search.placements({me, alex, blake}, 'own');

      expect(rows, hasLength(1));
      expect(rows.single.assetId, 'own');
      expect(rows.single.ownerId, me);
      expect(rows.single.visibility, AssetVisibility.timeline);
      expect(rows.single.trashed, isFalse);
      expect(rows.single.day, timelineGroupDate(taken));
      expect(rows.single.createdAt.isAtSameMomentAs(taken), isTrue);
      expect(rows.single.stackPrimaryId, isNull);
    });

    test('the day is the one the timeline shows it under, not the day of its instant', () async {
      final row = (await search.placements({me}, 'far')).single;
      expect(row.day, '2024-05-18');
      final go = await resolver(situation()).resolve(viewed('far', me)) as LocateGo;
      expect(go.day, '2024-05-18');
    });

    test('an asset behind another in a stack comes with the stack\'s primary asset', () async {
      final rows = await search.placements({me}, 'member');

      expect(rows.map((row) => row.assetId).toSet(), {'member', 'primary'});
      expect(rows.every((row) => row.stackPrimaryId == 'primary'), isTrue);

      final go = await resolver(situation()).resolve(viewed('member', me)) as LocateGo;
      expect(go.key, const LocateKey.remote('primary'));
      expect(go.day, '2024-03-01');
      expect(go.throughStack, isTrue);

      // The primary asset itself is one row and its own tile.
      expect(await search.placements({me}, 'primary'), hasLength(1));
      expect((await resolver(situation()).resolve(viewed('primary', me)) as LocateGo).throughStack, isFalse);
    });

    test('nothing of an owner who was not named, and nothing without owners', () async {
      expect(await search.placements({me, alex, blake}, 'of-stranger'), isEmpty);
      expect(await search.placements({me}, 'of-alex'), isEmpty);
      expect(await search.placements(const {}, 'own'), isEmpty);
      expect(await search.placements({me}, 'no-such-asset'), isEmpty);
      expect(await search.placements({me}, ''), isEmpty);
      // The row is there: it is the owners that keep it out.
      expect(await search.placements({stranger}, 'of-stranger'), hasLength(1));
      expect(searchPlacementSql(const {}, 'own'), isNull);
    });

    test('each state that keeps an asset out of a timeline', () async {
      Future<LocateRefusal> why(String id, {String? owner}) async =>
          (await resolver(situation()).resolve(viewed(id, owner ?? me)) as LocateNo).why;

      expect(await why('archived'), LocateRefusal.archived);
      expect(await why('locked'), LocateRefusal.locked);
      expect(await why('hidden'), LocateRefusal.hidden);
      expect(await why('trashed'), LocateRefusal.trashed);
      expect(await why('not-here-yet'), LocateRefusal.notSynchronised);
      expect(await why('of-stranger', owner: stranger), LocateRefusal.albumOnly);
    });

    test('whose timeline: the app\'s, or the owner\'s for the occasion', () async {
      Future<LocateScope> scope(String id, String owner, LocateSituation situation) async =>
          (await resolver(situation).resolve(viewed(id, owner)) as LocateGo).scope;

      expect(await scope('own', me, situation()), const LocateScope.shown());
      expect(await scope('of-alex', alex, situation()), const LocateScope.shown());
      expect(await scope('of-blake', blake, situation()), LocateScope.partner(blake));
      expect(await scope('own', me, situation(shown: {alex})), const LocateScope.own());
      expect(await scope('of-blake', blake, situation(shown: {alex})), LocateScope.partner(blake));
    });

    test('a photograph of the device', () async {
      final row = (await search.devicePlacement('on-device'))!;
      expect(row.day, '2024-06-01');
      expect(row.createdAt.isAtSameMomentAs(DateTime(2024, 6, 1, 12)), isTrue);
      expect(await search.devicePlacement('no-such-photo'), isNull);
      expect(await search.devicePlacement(''), isNull);
    });

    test('the lookup reads by ID: its cost does not grow with the library', () async {
      final statement = searchPlacementSql({me, alex, blake}, 'member')!;
      final plan = await ctx.db
          .customSelect('EXPLAIN QUERY PLAN ${statement.sql}', variables: statement.variables)
          .map((row) => row.read<String>('detail'))
          .get();

      expect(plan, isNotEmpty);
      expect(plan.where((step) => step.startsWith('SCAN')), isEmpty, reason: plan.join(' | '));
      expect(
        plan.where((step) => step.startsWith('SEARCH')).every((step) => step.contains('PRIMARY KEY')),
        isTrue,
        reason: plan.join(' | '),
      );
    });
  });

  group('every asset of a library', () {
    final assetIds = <String>[];
    final stackOf = <String, String>{};
    late List<String> localIds;

    setUp(() async {
      ctx = MediumRepositoryContext();
      search = DriftLocalAssetSearch(ctx.db);
      final random = Random(7);
      me = (await ctx.newUser()).id;
      alex = (await ctx.newUser()).id;
      blake = (await ctx.newUser()).id;
      stranger = (await ctx.newUser()).id;
      assetIds.clear();
      stackOf.clear();

      // 760 assets of four owners on 90 days over three years: stacks, archived and deleted
      // ones, some taken far from home, and sixty that share one instant.
      final stacks = <String>[];
      for (var i = 0; i < 760; i++) {
        final burst = i >= 700;
        final owner = burst ? me : [me, me, me, alex, alex, blake, stranger][random.nextInt(7)];
        final taken = burst
            ? DateTime(2025, 8, 9, 14)
            : DateTime(2024, 1, 1, 8).add(Duration(days: random.nextInt(90) * 12, seconds: i * 37));
        final roll = burst ? 20 : random.nextInt(100);
        String? stack;
        if (roll < 6 && owner == me) {
          if (stacks.length < 3) {
            stacks.add('stack-${stacks.length}');
            await ctx.db
                .into(ctx.db.stackEntity)
                .insert(StackEntityCompanion.insert(id: stacks.last, ownerId: me, primaryAssetId: 'asset-$i'));
          }
          stack = stacks[random.nextInt(stacks.length)];
          stackOf['asset-$i'] = stack;
        }
        await ctx.newRemoteAsset(
          id: 'asset-$i',
          ownerId: owner,
          createdAt: taken,
          localDateTime: roll > 90 ? taken.add(const Duration(hours: 11)) : null,
          deletedAt: roll == 50 ? DateTime(2026) : null,
          visibility: roll == 51 || roll == 52 ? AssetVisibility.archive : null,
          type: roll > 80 ? AssetType.video : null,
          stackId: stack,
          checksum: 'checksum-$i',
        );
        assetIds.add('asset-$i');
      }

      final chosen = await ctx.newLocalAlbum(backupSelection: BackupSelection.selected);
      final excluded = await ctx.newLocalAlbum(backupSelection: BackupSelection.excluded);
      localIds = [];
      for (var i = 0; i < 60; i++) {
        final local = await ctx.newLocalAsset(
          id: 'local-$i',
          createdAt: DateTime(2024, 2, 1, 9).add(Duration(days: random.nextInt(90) * 12, seconds: i * 53)),
        );
        localIds.add(local.id);
        if (i % 3 != 2) {
          await ctx.newLocalAlbumAsset(albumId: chosen.id, assetId: local.id);
        }
        if (i % 10 == 0) {
          await ctx.newLocalAlbumAsset(albumId: excluded.id, assetId: local.id);
        }
      }
    });

    tearDown(() => ctx.dispose());

    Future<Map<String, String>> owners() async => {
      for (final row in await ctx.db.select(ctx.db.remoteAssetEntity).get()) row.id: row.ownerId,
    };

    for (final groupBy in const [GroupAssetsBy.day, GroupAssetsBy.month]) {
      test('is found where the main timeline has it, grouped by ${groupBy.name}', () async {
        final shown = await _Shown.of(TimelineRepository(ctx.db).main([me, alex], groupBy));
        final ownerOf = await owners();
        final locate = resolver(situation());
        var found = 0;
        var throughStacks = 0;
        final refused = <LocateRefusal, int>{};
        final elsewhere = <LocateScopeKind, int>{};

        for (final id in assetIds) {
          final decision = await locate.resolve(viewed(id, ownerOf[id]!));
          if (decision is LocateNo) {
            refused[decision.why] = (refused[decision.why] ?? 0) + 1;
            expect(shown.positionOf(LocateKey.remote(id)), -1, reason: '$id is in no timeline, and not in this one');
            continue;
          }
          final go = decision as LocateGo;
          if (go.scope != const LocateScope.shown()) {
            elsewhere[go.scope.kind] = (elsewhere[go.scope.kind] ?? 0) + 1;
            expect(shown.positionOf(go.key), -1, reason: '$id belongs to another library');
            continue;
          }
          final result = await shown.find(go);
          expect(result.end, LocateEnd.found, reason: '$id on ${go.day}');
          expect(result.index, shown.positionOf(go.key), reason: id);
          expect(go.key.matches(shown.whole[result.index!]), isTrue);
          expect(result.reads, lessThanOrEqualTo(2), reason: '$id: a day, or a month, of this library is a page');
          found++;
          if (go.throughStack) {
            throughStacks++;
            // What is marked is the stack's tile, not the asset that was asked for.
            expect(go.key.remoteId, isNot(id));
            expect((shown.whole[result.index!] as RemoteAsset).stackId, stackOf[id]);
          }
        }

        // Every tile of the server's assets in the timeline was reached, and nothing else.
        final tiles = shown.whole.whereType<RemoteAsset>().length;
        expect(found - throughStacks, tiles);
        expect(found, greaterThan(400));
        expect(throughStacks, greaterThan(0));
        expect(refused.keys, containsAll([LocateRefusal.albumOnly, LocateRefusal.trashed, LocateRefusal.archived]));
        // This library has a stack whose primary asset is itself behind another stack, as a
        // sync can leave it for a moment: its assets are given no place rather than a wrong one.
        expect(refused[LocateRefusal.notSynchronised] ?? 0, lessThan(20));
        expect(elsewhere.keys, [LocateScopeKind.partner], reason: 'Blake shares outside the timeline');
      });
    }

    test('photographs of the device are found too, and those the timeline leaves out are not', () async {
      final shown = await _Shown.of(TimelineRepository(ctx.db).main([me, alex], GroupAssetsBy.day));
      final locate = resolver(situation());
      var found = 0;
      var leftOut = 0;

      for (final id in localIds) {
        final local = LocalAsset(
          id: id,
          name: '$id.jpg',
          checksum: null,
          type: AssetType.image,
          createdAt: DateTime(2000),
          updatedAt: DateTime(2000),
          playbackStyle: AssetPlaybackStyle.image,
          isEdited: false,
        );
        final go = await locate.resolve(local) as LocateGo;
        expect(go.scope, const LocateScope.shown());
        final result = await shown.find(go);
        final position = shown.positionOf(go.key);
        if (position < 0) {
          // In no album that is backed up, or in one that is excluded.
          expect(result.found, isFalse, reason: id);
          leftOut++;
        } else {
          expect(result.index, position, reason: id);
          found++;
        }
      }

      expect(found, greaterThan(20));
      expect(leftOut, greaterThan(10));
      // In Browse-only mode none of them has a timeline.
      final browsing = resolver(situation(browseOnly: true));
      final device = LocalAsset(
        id: localIds.first,
        name: 'x.jpg',
        checksum: null,
        type: AssetType.image,
        createdAt: DateTime(2000),
        updatedAt: DateTime(2000),
        playbackStyle: AssetPlaybackStyle.image,
        isEdited: false,
      );
      expect((await browsing.resolve(device) as LocateNo).why, LocateRefusal.deviceNotShown);
    });

    for (final groupBy in const [GroupAssetsBy.day, GroupAssetsBy.month]) {
      test('a partner outside the timeline: found in that partner\'s library, by ${groupBy.name}', () async {
        final library = await _Shown.of(remoteOnlyTimeline(ctx.db, [blake], groupBy, TimelineOrigin.remoteAssets));
        final ownerOf = await owners();
        final locate = resolver(situation());
        expect(library.whole, isNotEmpty);
        expect(library.whole.whereType<RemoteAsset>().every((asset) => asset.ownerId == blake), isTrue);
        var found = 0;

        for (final id in assetIds.where((id) => ownerOf[id] == blake)) {
          final decision = await locate.resolve(viewed(id, blake));
          if (decision is! LocateGo) {
            continue;
          }
          expect(decision.scope, LocateScope.partner(blake));
          final result = await library.find(decision);
          expect(result.index, library.positionOf(decision.key), reason: id);
          expect(result.found, isTrue, reason: id);
          found++;
        }
        expect(found, library.whole.length);
      });
    }

    test('the app limited to partner libraries: found in the fork\'s own timeline of them', () async {
      final request = LocalSearchRequest(
        query: SkylabQuery.empty(),
        ownerIds: {alex, blake},
        currentUserId: me,
        now: DateTime(2026, 12, 28),
      );
      final shown = await _Shown.of(
        search.timeline(request, groupBy: GroupAssetsBy.day, origin: TimelineOrigin.main, collapseStacks: true),
      );
      final ownerOf = await owners();
      final locate = resolver(situation(shown: {alex, blake}));
      var found = 0;

      for (final id in assetIds) {
        final decision = await locate.resolve(viewed(id, ownerOf[id]!));
        if (decision is! LocateGo) {
          continue;
        }
        if (ownerOf[id] == me) {
          expect(decision.scope, const LocateScope.own(), reason: 'the user\'s own library is not shown');
          continue;
        }
        expect(decision.scope, const LocateScope.shown());
        final result = await shown.find(decision);
        expect(result.index, shown.positionOf(decision.key), reason: id);
        expect(result.found, isTrue, reason: id);
        found++;
      }
      expect(found, shown.whole.length);
      expect(found, greaterThan(150));
    });
  });
}
