// SL-006 – the real app on a simulator: the Performance settings, Browse-only mode, the
// diagnostics, and a server that goes away and comes back.
//
//   cd skylab/test-env && python3 count-proxy.py &      (for the part with the server away)
//   ./ui-tests.sh performance
//
// What it checks: the Performance section is in the settings and its choices change what
// they say they change (image memory, thumbnail requests at once); Browse-only mode keeps
// the device's photo library from being read while the timeline still shows the whole
// library of the server, and turning it off has it read again; the diagnostics page opens,
// counts what the test server holds, and what it copies names no server, account, person
// or file; a paused sync says so on the timeline and resumes from there; and a sync that
// fails because the server is away is said to have failed and succeeds by itself when the
// server is back.

// ignore_for_file: avoid_print

import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/presentation/pages/dev/main_timeline.page.dart';
import 'package:immich_mobile/presentation/widgets/images/thumbnail_tile.widget.dart';
import 'package:immich_mobile/providers/background_sync.provider.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/routing/router.dart';
import 'package:immich_mobile/skylab/perf/perf_log.dart';
import 'package:immich_mobile/skylab/perf/perf_monitor.dart';
import 'package:immich_mobile/skylab/perf/performance.provider.dart';
import 'package:immich_mobile/skylab/perf/performance_settings.dart';
import 'package:immich_mobile/skylab/perf/sync_manager.dart';
import 'package:immich_mobile/skylab/perf/system_channel.dart';
import 'package:immich_mobile/skylab/perf/widgets/diagnostics.page.dart';

import '../test_utils/general_helper.dart';
import 'skylab_app.dart';

const _timelineCount = int.fromEnvironment('SKYLAB_E2E_TIMELINE_COUNT');
const _alexName = String.fromEnvironment('SKYLAB_E2E_ALEX_NAME');

Finder get _tiles => find.descendant(of: find.byType(MainTimelinePage), matching: find.byType(ThumbnailTile));

/// Asks the proxy to take the server away. False when the app does not go through the proxy.
Future<bool> _outage(int seconds) async {
  final client = HttpClient();
  try {
    final request = await client.getUrl(Uri.parse('$e2eServer/__outage?seconds=$seconds'));
    final response = await request.close();
    final body = await utf8.decodeStream(response);
    return response.statusCode == 200 && body == 'ok';
  } on Object {
    return false;
  } finally {
    client.close(force: true);
  }
}

void main() async {
  await ImmichTestHelper.initialize();

  testWidgets(
    'performance settings, Browse-only mode, diagnostics and a server that goes away',
    semanticsEnabled: false,
    (tester) async {
      await loadApp(tester);
      await signIn(tester);
      final container = ProviderScope.containerOf(tester.element(find.byType(NavigationBar)));
      final manager = container.read(backgroundSyncProvider) as ServerOnlySync;
      final router = container.read(appRouterProvider);

      await waitFor(
        tester,
        () => container.read(timelineServiceProvider).totalAssets == _timelineCount,
        () => 'the timeline ($_timelineCount assets, has ${container.read(timelineServiceProvider).totalAssets})',
      );
      await waitFor(tester, () => manager.health.value.phase == SyncPhase.inSync, 'the first sync to end well');
      expect(find.byKey(const Key('skylab_sync_notice')), findsNothing, reason: 'a sync that works says nothing');
      expect(find.byKey(const Key('skylab_slow_load_notice')), findsNothing);
      await checkpoint(tester, '70-timeline-in-sync');

      // The monitor runs, and knows the device.
      await waitFor(tester, () => PerfMonitor.instance.memory.value != null, 'a reading of the memory');
      expect(PerfMonitor.instance.memory.value!.footprintMb, greaterThan(50));
      expect(PerfMonitor.instance.frames.frames, greaterThan(10), reason: 'frames are counted');
      expect('${PerfMonitor.instance.device?['model']}', contains('simulator'));
      print('SKYLAB_PERF marks: ${PerfLog.instance.marks}');
      // (The first frame is not marked here: a test binding holds it back.)
      expect(PerfLog.instance.marks.keys, containsAll(['timeline.buckets', 'timeline.page']));

      // --- The settings ---------------------------------------------------------------------------
      // Not awaited: the future of a pushed route completes when the route is left.
      unawaited(router.push(const SettingsRoute()));
      final card = find.text('Performance');
      await waitForFinder(tester, card);
      await tester.scrollUntilVisible(card, 200, scrollable: find.byType(Scrollable).last);
      await tapWhenReady(tester, card);
      await waitForFinder(tester, find.byKey(const Key('skylab_perf_settings')));
      await checkpoint(tester, '71-performance-settings');

      // A profile changes what it says it changes.
      final automatic = PerfMonitor.instance.budget.value;
      expect(automatic.thumbnailRequests, isNull);
      await tapWhenReady(tester, find.byKey(const Key('skylab_perf_profile_memoryEfficient')));
      await waitFor(
        tester,
        () => PerfMonitor.instance.budget.value.thumbnailRequests == 4,
        'the memory-efficient profile to be in force',
      );
      expect(PaintingBinding.instance.imageCache.maximumSizeBytes, 48 * 1024 * 1024);
      expect(PerfMonitor.instance.budget.value.thumbnailScale, 0.75);
      await waitFor(tester, () => true, 'a moment', seconds: 1);
      await tester.pump(const Duration(milliseconds: 500));
      final scheduler = await SkylabSystemChannel.instance.images();
      expect(scheduler?['limit'], 4, reason: 'the native scheduler was told');
      expect(scheduler?['adaptive'], isFalse);
      await tapWhenReady(tester, find.byKey(const Key('skylab_perf_profile_automatic')));
      await waitFor(tester, () => PerfMonitor.instance.budget.value.thumbnailRequests == null, 'automatic again');
      expect(PaintingBinding.instance.imageCache.maximumSizeBytes, automatic.imageCacheBytes);

      // --- Browse-only mode ------------------------------------------------------------------------
      final before = [...manager.deviceCalls];
      await tapWhenReady(tester, find.byKey(const Key('skylab_perf_browse_only')));
      await waitForFinder(tester, find.byKey(const Key('skylab_perf_browse_only_confirm')));
      await checkpoint(tester, '72-browse-only-asks');
      await tapWhenReady(tester, find.byKey(const Key('skylab_perf_browse_only_confirm')));
      await waitFor(tester, () => container.read(skylabBrowseOnlyProvider), 'Browse-only mode to be on');
      // Everything that would look at the device's photo library is asked for, and none of it runs.
      await manager.syncLocal(full: true);
      await manager.hashAssets();
      await manager.syncCloudIds();
      await manager.syncLinkedAlbum();
      expect(manager.deviceCalls, before, reason: 'the device library is left alone');
      expect(PerfLog.instance.counters['browse_only.local_sync_skipped'], 1);
      expect(PerfLog.instance.counters['browse_only.hashing_skipped'], 1);
      // The library of the server is all there, read without the device's tables.
      await waitFor(
        tester,
        () => container.read(timelineServiceProvider).totalAssets == _timelineCount,
        () => 'the timeline in Browse-only mode (has ${container.read(timelineServiceProvider).totalAssets})',
      );
      expect(await manager.syncRemote(), isTrue, reason: 'the server is still synced');
      expect(PerfLog.instance.timings.keys, contains('timeline.buckets.remote'));
      // It is kept: a new holder reads it from the file.
      expect((await PerformanceSettingsStore().read()).browseOnly, isTrue);

      // --- The diagnostics ---------------------------------------------------------------------------
      await tester.scrollUntilVisible(
        find.byKey(const Key('skylab_perf_open_diagnostics')),
        200,
        scrollable: find
            .descendant(of: find.byKey(const Key('skylab_perf_settings')), matching: find.byType(Scrollable))
            .first,
      );
      await tapWhenReady(tester, find.byKey(const Key('skylab_perf_open_diagnostics')));
      await waitForFinder(tester, find.byType(PerformanceDiagnosticsPage));
      // The list builds what is on screen: its first section is there when the numbers are read.
      await waitForFinder(tester, find.text('Device and app'));
      await checkpoint(tester, '73-diagnostics');

      await tapWhenReady(tester, find.byKey(const Key('skylab_perf_diag_copy')));
      await tester.pump(const Duration(seconds: 1));
      final copied = (await Clipboard.getData(Clipboard.kTextPlain))?.text ?? '';
      print('SKYLAB_DIAGNOSTICS ${copied.length} characters');
      for (final line in copied.split('\n').take(70)) {
        print('SKYLAB_DIAGNOSTICS | $line');
      }
      expect(copied, contains('Performance diagnostics'));
      expect(copied, contains('(simulator)'));
      expect(copied, contains('Browse-only mode: On'));
      expect(copied, contains('In sync'));
      expect(copied, contains('Left alone (Browse-only mode), 4 times'));
      expect(copied, matches(RegExp(r'Assets of the server known here: \d{4}')));
      expect(copied, contains('Partner libraries: '));
      // Nothing of the server, the account or the library.
      final server = Uri.parse(e2eServer);
      for (final secret in [server.host, '${server.port}', e2eEmail, _alexName, 'http', '.jpg', '.mp4']) {
        expect(copied.toLowerCase(), isNot(contains(secret.toLowerCase())), reason: 'the diagnostics name "$secret"');
      }
      expect(RegExp(r'[0-9a-f]{8}-[0-9a-f]{4}-').hasMatch(copied), isFalse, reason: 'no asset or user ID');

      // Memory is freed and the cache on the device emptied, the second only after a question.
      await tapWhenReady(tester, find.byKey(const Key('skylab_perf_clear_memory')));
      await tester.pump(const Duration(milliseconds: 600));
      expect(PaintingBinding.instance.imageCache.currentSizeBytes, lessThan(4 * 1024 * 1024));
      await tapWhenReady(tester, find.byKey(const Key('skylab_perf_clear_disk')));
      await waitForFinder(tester, find.byKey(const Key('skylab_perf_clear_disk_confirm')));
      expect(find.textContaining('no photo or video is deleted'), findsOneWidget);
      await checkpoint(tester, '74-empty-cache-asks');
      await tapWhenReady(tester, find.byKey(const Key('skylab_perf_clear_disk_confirm')));
      await tester.pump(const Duration(seconds: 2));
      final afterClear = await SkylabSystemChannel.instance.images();
      expect(afterClear?['diskUsageMb'], lessThan(3));

      // --- A paused sync says so on the timeline, and resumes from there ---------------------------------
      await tapWhenReady(tester, find.byKey(const Key('skylab_perf_pause_sync')));
      await waitFor(tester, () => manager.health.value.phase == SyncPhase.paused, 'the sync to be paused');
      expect(await manager.syncRemote(), isFalse, reason: 'nothing starts while it is paused');
      unawaited(router.maybePop());
      await tester.pump(const Duration(milliseconds: 600));
      router.popUntilRoot();
      await waitForFinder(tester, find.byKey(const Key('skylab_sync_notice')));
      expect(find.text('Synchronisation is paused'), findsOneWidget);
      await checkpoint(tester, '75-paused-notice');
      await tapWhenReady(tester, find.byKey(const Key('skylab_sync_notice_action')));
      await waitFor(tester, () => manager.health.value.phase == SyncPhase.inSync, 'the sync to resume and end well');
      await waitForGone(tester, find.byKey(const Key('skylab_sync_notice')));

      // --- Browse-only mode off: the device library is read again, as at a start ---------------------------
      await container
          .read(skylabPerformanceSettingsProvider.notifier)
          .change((current) => current.copyWith(browseOnly: false));
      await manager.syncLocal(full: true);
      await manager.hashAssets();
      expect(manager.deviceCalls.sublist(before.length), ['local-full', 'hash']);
      await waitFor(
        tester,
        () => container.read(timelineServiceProvider).totalAssets == _timelineCount,
        'the timeline with Browse-only mode off again',
      );
      await waitForFinder(tester, _tiles);

      // --- The server goes away and comes back ---------------------------------------------------------------
      if (!await _outage(22)) {
        print('SKYLAB_PERF outage: not run (the app does not go through count-proxy.py)');
        return;
      }
      final failedAt = Stopwatch()..start();
      expect(await manager.syncRemote(), isFalse, reason: 'the server cannot be reached');
      expect(manager.health.value.phase, SyncPhase.failed);
      expect(manager.health.value.nextRetry, isNotNull);
      await waitForFinder(tester, find.byKey(const Key('skylab_sync_notice')));
      expect(find.textContaining('the last attempt failed'), findsOneWidget, reason: 'stale is not called in sync');
      expect(find.text('Retry'), findsOneWidget);
      await checkpoint(tester, '76-sync-failed-notice');
      // The timeline is still there and still scrolls.
      expect(tester.any(_tiles), isTrue);
      await tester.flingFrom(tester.getCenter(find.byType(MainTimelinePage)), const Offset(0, -400), 2000);
      await tester.pump(const Duration(seconds: 1));
      // Nobody touches anything: the app tries again by itself (after 15 s, then 30 s) and the server is back.
      await waitFor(
        tester,
        () => manager.health.value.phase == SyncPhase.inSync,
        () =>
            'the sync to succeed by itself (phase ${manager.health.value.phase}, failures ${manager.health.value.failures})',
        seconds: 120,
      );
      print('SKYLAB_PERF outage: in sync again ${failedAt.elapsed.inSeconds} s after the failure, without a tap');
      await waitForGone(tester, find.byKey(const Key('skylab_sync_notice')));
      expect(PerfLog.instance.counters.keys.where((name) => name.startsWith('error.')), isNotEmpty);
      await checkpoint(tester, '77-in-sync-again');
    },
  );
}
