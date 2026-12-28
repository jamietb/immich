// SL-007 – View in timeline in the real app with a large library (the accounts of
// `skylab/test-env/big-library.py`: 150,000 assets in five accounts, or any other size).
//
//   ./big-locate.sh 150k <simulator id>       (in skylab/test-env; see that script)
//
// After the first sync an asset is opened in the viewer as a search result is (a timeline of
// its own, away from the main one) and "View in timeline" is chosen in the menu, for assets
// at the newest end, a quarter, the middle, three quarters and the oldest end of the app's
// timeline, and for the library of the partner who shares outside the timeline. Reported
// ("SKYLAB_LOCATE_BIG"): the time from the tap until the asset is marked on screen, what the
// database was asked and how long it took, the pages of the timeline that were read, the
// requests the app sent meanwhile (through `count-proxy.py`), and the memory of the process.
//
// A debug build on a simulator: the numbers say what the feature costs next to the rest of
// the app and that it does not grow with the library, not what a device takes.

// ignore_for_file: avoid_print

import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:drift/drift.dart' hide Column, isNotNull, isNull;
import 'package:easy_localization/easy_localization.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/data/db/main/table/remote/asset.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/presentation/pages/dev/main_timeline.page.dart';
import 'package:immich_mobile/presentation/widgets/asset_viewer/asset_viewer.page.dart';
import 'package:immich_mobile/presentation/widgets/asset_viewer/viewer_top_app_bar.widget.dart';
import 'package:immich_mobile/presentation/widgets/images/thumbnail_tile.widget.dart';
import 'package:immich_mobile/providers/asset_viewer/asset_viewer.provider.dart';
import 'package:immich_mobile/providers/infrastructure/db.provider.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/routing/router.dart';
import 'package:immich_mobile/skylab/locate/widgets/locate_timeline.page.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/perf/perf_log.dart';

import '../test_utils/general_helper.dart';
import 'skylab_app.dart';

const _settingsFile = String.fromEnvironment('SKYLAB_BIG_FILE');
final Map<String, dynamic> _settings = (jsonDecode(File(_settingsFile).readAsStringSync()) as Map)
    .cast<String, dynamic>();

String _setting(String name, [String fallback = '']) => (_settings[name] ?? fallback).toString();

final _tier = _setting('SKYLAB_BIG_TIER');
final _timelineCount = int.parse(_setting('SKYLAB_BIG_TIMELINE_COUNT', '0'));
final _email = _setting('SKYLAB_E2E_EMAIL');
final _password = _setting('SKYLAB_E2E_PASSWORD');

int _megabytes(int bytes) => (bytes / (1024 * 1024)).round();

void main() async {
  await ImmichTestHelper.initialize();

  testWidgets('View in timeline with a large library', semanticsEnabled: false, (tester) async {
    expect(_timelineCount, greaterThan(0), reason: 'run through skylab/test-env/big-locate.sh');
    await loadApp(tester);
    await signIn(tester, email: _email, password: _password);

    final root = ProviderScope.containerOf(tester.element(find.byType(MainTimelinePage)));
    int timelineTotal() => root.read(timelineServiceProvider).totalAssets;
    final syncing = Stopwatch()..start();
    await waitFor(
      tester,
      () => timelineTotal() == _timelineCount,
      () => 'the timeline to hold $_timelineCount assets (it holds ${timelineTotal()})',
      seconds: 900,
    );
    await tester.pump(const Duration(seconds: 3));
    print(
      'SKYLAB_LOCATE_BIG $_tier library: $_timelineCount assets in the timeline after '
      '${syncing.elapsed.inSeconds} s, rss=${_megabytes(ProcessInfo.currentRss)} MB',
    );

    final db = root.read(driftProvider);
    final directory = root.read(skylabLibraryDirectoryProvider)!;
    final own = directory.ownUserId;
    final shown = (root.read(timelineUsersProvider).valueOrNull ?? const <String>[]).toSet();
    final outside = directory.partners.where((partner) => !partner.inTimeline).map((partner) => partner.userId);
    expect(shown, contains(own));
    expect(outside, isNotEmpty, reason: 'the library has a partner outside the timeline');

    /// The asset at [fraction] of the way through what a timeline of [owners] shows.
    Future<({RemoteAsset asset, int index, int total})> at(Set<String> owners, double fraction) async {
      final marks = owners.map((_) => '?').join(', ');
      const shownOnly =
          'visibility = 0 AND deleted_at IS NULL AND group_date IS NOT NULL AND (stack_id IS NULL OR id = '
          '(SELECT primary_asset_id FROM stack_entity WHERE stack_entity.id = remote_asset_entity.stack_id))';
      final variables = [for (final owner in owners) Variable<String>(owner)];
      final total = await db
          .customSelect(
            'SELECT COUNT(*) AS n FROM remote_asset_entity WHERE owner_id IN ($marks) AND $shownOnly',
            variables: variables,
          )
          .map((row) => row.read<int>('n'))
          .getSingle();
      final index = ((total - 1) * fraction).round();
      final id = await db
          .customSelect(
            'SELECT id FROM remote_asset_entity WHERE owner_id IN ($marks) AND $shownOnly '
            'ORDER BY group_date DESC, created_at DESC LIMIT 1 OFFSET $index',
            variables: variables,
          )
          .map((row) => row.read<String>('id'))
          .getSingle();
      final row = await (db.select(db.remoteAssetEntity)..where((asset) => asset.id.equals(id))).getSingle();
      return (asset: row.toDto(), index: index, total: total);
    }

    Finder ring() => find.byKey(const Key('skylab_locate_ring'));
    Finder located() => find.byType(LocateTimelinePage);
    final router = root.read(appRouterProvider);

    int counter(String name) => PerfLog.instance.counters[name] ?? 0;
    String lastMs(String name) {
      final timing = PerfLog.instance.timings[name];
      return timing == null ? '-' : (timing.lastMicros / 1000).toStringAsFixed(1);
    }

    Future<void> locate(String where, RemoteAsset asset, int index, int total, {String? scopeOf}) async {
      // As a search result is opened: a timeline of its own, away from the main one.
      final single = root.read(timelineFactoryProvider).fromAssets([asset], TimelineOrigin.search);
      await waitFor(tester, () => single.totalAssets == 1, 'the result to be ready', seconds: 20);
      root.read(assetViewerProvider.notifier)
        ..reset()
        ..setAsset(asset)
        ..setControls(true);
      unawaited(router.push(AssetViewerRoute(initialIndex: 0, timelineService: single)));
      await waitForFinder(tester, find.byType(AssetViewerPage));
      await tester.pump(const Duration(milliseconds: 900));
      root.read(assetViewerProvider.notifier).setControls(true);
      await tester.pump(const Duration(milliseconds: 300));

      final rssBefore = _megabytes(ProcessInfo.currentRss);
      final pagesBefore = counter('locate.pages_read');
      await tapWhenReady(
        tester,
        find.descendant(of: find.byType(ViewerTopAppBar), matching: find.byIcon(Icons.more_vert_rounded)),
      );
      await waitUntilTappable(tester, find.text('view_in_timeline'.tr()));
      await countedRequests();
      final watch = Stopwatch()..start();
      await tester.tap(find.text('view_in_timeline'.tr()).first);
      final deadline = DateTime.now().add(const Duration(seconds: 60));
      while (!(tester.any(located()) && tester.any(ring()))) {
        if (DateTime.now().isAfter(deadline)) {
          fail('Timed out waiting for the asset $where to be marked');
        }
        await tester.pump(const Duration(milliseconds: 16));
      }
      final elapsed = watch.elapsedMilliseconds;
      await tester.pump(const Duration(milliseconds: 1500));
      final requests = await countedRequests();

      // That asset, and the right timeline.
      final tiles = find.ancestor(of: ring(), matching: find.byType(ThumbnailTile));
      expect(tester.widget<ThumbnailTile>(tiles.first).asset?.remoteId, asset.id, reason: where);
      expect(find.byType(AssetViewerPage), findsNothing);
      final scope = find.byKey(const Key('skylab_locate_scope'));
      if (scopeOf == null) {
        expect(scope, findsNothing);
      } else {
        expect(tester.widget<Text>(scope).data, contains(scopeOf));
        final owners = {
          for (final tile in tester.widgetList<ThumbnailTile>(
            find.descendant(of: located(), matching: find.byType(ThumbnailTile)),
          ))
            if (tile.asset case final RemoteAsset shown) shown.ownerId,
        };
        expect(owners, {asset.ownerId}, reason: 'only this library');
      }
      expect(tester.takeException(), isNull);

      print(
        'SKYLAB_LOCATE_BIG $_tier $where: at $index of $total, marked after $elapsed ms; '
        'where it lies ${lastMs('locate.resolve')} ms, its position ${lastMs('locate.find')} ms '
        '(${counter('locate.pages_read') - pagesBefore} pages), '
        'requests=${requests == null ? 'not counted' : jsonEncode(requests)}, '
        'rss $rssBefore -> ${_megabytes(ProcessInfo.currentRss)} MB',
      );

      await tester.pageBack();
      await waitForGone(tester, located());
      await tester.pump(const Duration(milliseconds: 600));
      await single.dispose();
    }

    // The app's own timeline: the newest end, a quarter, the middle, three quarters, the oldest end.
    for (final (where, fraction) in [
      ('the newest asset', 0.0),
      ('a quarter of the way', 0.25),
      ('the middle', 0.5),
      ('three quarters of the way', 0.75),
      ('the oldest asset', 1.0),
    ]) {
      final target = await at(shown, fraction);
      expect(target.total, _timelineCount);
      await locate(where, target.asset, target.index, target.total);
    }

    // A partner outside the timeline: that library alone, for the occasion.
    final partner = directory.partner(outside.first)!;
    final partnerName = partner.user.name.trim().isNotEmpty ? partner.user.name.trim() : partner.user.email;
    for (final (where, fraction) in [
      ('a partner outside the timeline, the newest', 0.0),
      ('a partner outside the timeline, the middle', 0.5),
      ('a partner outside the timeline, the oldest', 1.0),
    ]) {
      final target = await at({partner.userId}, fraction);
      await locate(where, target.asset, target.index, target.total, scopeOf: partnerName);
    }

    expect(root.read(skylabLibraryPrefsProvider).prefs.global, const LibraryScope.all());
    expect(timelineTotal(), _timelineCount);
    print(
      'SKYLAB_LOCATE_BIG $_tier end: rss=${_megabytes(ProcessInfo.currentRss)} MB, '
      'most ${_megabytes(ProcessInfo.maxRss)} MB; '
      'database asked ${PerfLog.instance.timings['locate.resolve']?.count ?? 0} times where an asset lies '
      '(worst ${PerfLog.instance.timings['locate.resolve']?.worstMicros == null ? '-' : (PerfLog.instance.timings['locate.resolve']!.worstMicros / 1000).toStringAsFixed(1)} ms), '
      'position found ${PerfLog.instance.timings['locate.find']?.count ?? 0} times '
      '(worst ${PerfLog.instance.timings['locate.find']?.worstMicros == null ? '-' : (PerfLog.instance.timings['locate.find']!.worstMicros / 1000).toStringAsFixed(1)} ms)',
    );
  });
}
