// SL-006 – what the timeline says about a sync, and the card over a timeline that does not load.

import 'package:fake_async/fake_async.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/events.model.dart';
import 'package:immich_mobile/domain/utils/background_sync.dart';
import 'package:immich_mobile/domain/utils/event_stream.dart';
import 'package:immich_mobile/providers/background_sync.provider.dart';
import 'package:immich_mobile/skylab/perf/perf_log.dart';
import 'package:immich_mobile/skylab/perf/perf_monitor.dart';
import 'package:immich_mobile/skylab/perf/performance.provider.dart';
import 'package:immich_mobile/skylab/perf/performance_settings.dart';
import 'package:immich_mobile/skylab/perf/sync_manager.dart';
import 'package:immich_mobile/skylab/perf/widgets/sync_notice.dart';

import '../../widget_tester_extensions.dart';

class _Health extends SyncHealthNotifier {
  _Health(this._health);

  final SyncHealth? _health;

  @override
  SyncHealth? build() => _health;
}

class _Manager extends SkylabSyncManager {
  _Manager() : super(listenForProgress: false);

  final calls = <String>[];

  @override
  Future<bool> upstreamSyncRemote({bool enqueue = false}) async {
    calls.add('remote');
    return true;
  }

  @override
  Future<void> cancelResumeSyncs() async {}

  @override
  Future<void> cancel() async {}
}

void main() {
  setUp(() => PerfLog.instance = PerfLog());

  Future<_Manager> pump(WidgetTester tester, SyncHealth? health) async {
    final manager = _Manager();
    await tester.pumpConsumerWidget(
      const CustomScrollView(slivers: [SyncNotice()]),
      overrides: [
        skylabSyncHealthProvider.overrideWith(() => _Health(health)),
        backgroundSyncProvider.overrideWith((ref) => manager as BackgroundSyncManager),
      ],
    );
    return manager;
  }

  group('SyncNotice', () {
    testWidgets('a sync that works says nothing', (tester) async {
      for (final health in [
        null,
        const SyncHealth(),
        const SyncHealth(phase: SyncPhase.running, changes: 300),
        SyncHealth(phase: SyncPhase.inSync, lastSuccess: DateTime(2026, 12, 26, 9)),
      ]) {
        await pump(tester, health);
        expect(find.byKey(const Key('skylab_sync_notice')), findsNothing, reason: '${health?.phase}');
      }
    });

    testWidgets('a failed sync is said to have failed, since when, with a way to try again', (tester) async {
      final manager = await pump(
        tester,
        SyncHealth(phase: SyncPhase.failed, failures: 2, lastSuccess: DateTime(2026, 12, 26, 14, 2)),
      );
      expect(find.textContaining('Not synchronised since'), findsOneWidget);
      expect(find.textContaining('the last attempt failed'), findsOneWidget);
      await tester.tap(find.byKey(const Key('skylab_sync_notice_action')));
      await tester.pump();
      expect(manager.calls, ['remote']);
    });

    testWidgets('never in sync since the start: no time is made up', (tester) async {
      await pump(tester, const SyncHealth(phase: SyncPhase.failed, failures: 1));
      expect(find.text('Not synchronised: the last attempt failed'), findsOneWidget);
    });

    testWidgets('a paused sync says so and resumes from the line', (tester) async {
      await pump(tester, const SyncHealth(phase: SyncPhase.paused));
      expect(find.text('Synchronisation is paused'), findsOneWidget);
      expect(find.text('Resume'), findsOneWidget);
    });

    testWidgets('a long first sync says how far it is, and offers nothing to press', (tester) async {
      await pump(tester, const SyncHealth(phase: SyncPhase.running, changes: 120000));
      expect(find.text('Synchronising: 120,000 changes received'), findsOneWidget);
      expect(find.byKey(const Key('skylab_sync_notice_action')), findsNothing);
    });
  });

  group('SlowLoadNotice', () {
    testWidgets('nothing while the timeline loads in time', (tester) async {
      await tester.pumpConsumerWidget(const SlowLoadNotice(child: Text('timeline')));
      await tester.pump(const Duration(seconds: 3));
      EventStream.shared.emit(const TimelineReloadEvent());
      await tester.pump(const Duration(seconds: 20));
      expect(find.byKey(const Key('skylab_slow_load_notice')), findsNothing);
      expect(find.text('timeline'), findsOneWidget);
    });

    testWidgets('after eight seconds of nothing: a way to the diagnostics and to another attempt', (tester) async {
      await tester.pumpConsumerWidget(const SlowLoadNotice(child: Text('timeline')));
      await tester.pump(const Duration(seconds: 7));
      expect(find.byKey(const Key('skylab_slow_load_notice')), findsNothing);
      await tester.pump(const Duration(seconds: 2));
      expect(find.byKey(const Key('skylab_slow_load_notice')), findsOneWidget);
      expect(find.text('The library is taking long to load'), findsOneWidget);
      expect(find.byKey(const Key('skylab_slow_load_diagnostics')), findsOneWidget);
      expect(find.byKey(const Key('skylab_slow_load_retry')), findsOneWidget);
      expect(find.text('timeline'), findsOneWidget, reason: 'what is under it stays');

      // It goes by itself when the timeline has loaded after all.
      EventStream.shared.emit(const TimelineReloadEvent());
      await tester.pump();
      await tester.pump();
      expect(find.byKey(const Key('skylab_slow_load_notice')), findsNothing);
    });
  });

  group('how far ahead a timeline loads', () {
    test('left to the app: about 120 thumbnails in all, between half a screen and two', () {
      fakeAsync((_) {
        final monitor = PerfMonitor.instance;
        monitor.budget.value = PerformanceBudget.of(const PerformanceSettings(), const DeviceRoom());
        // An iPad in portrait at four columns: 21 tiles a screen.
        expect(monitor.prefetchScreens(screenHeight: 1366, tileExtent: 256, columns: 4), 2.0);
        // A phone at four columns: 35 a screen.
        expect(monitor.prefetchScreens(screenHeight: 844, tileExtent: 96, columns: 4), closeTo(1.2, 0.05));
        // An iPad at six columns: 48 a screen.
        expect(monitor.prefetchScreens(screenHeight: 1366, tileExtent: 170, columns: 6), closeTo(0.75, 0.05));
        // Ten columns: 190 a screen.
        expect(monitor.prefetchScreens(screenHeight: 1366, tileExtent: 100, columns: 10), 0.5);
      });
    });

    test('set by hand or by a profile: exactly that', () {
      final monitor = PerfMonitor.instance;
      monitor.budget.value = PerformanceBudget.of(
        const PerformanceSettings(prefetch: ThumbnailPrefetch.near),
        const DeviceRoom(),
      );
      expect(monitor.prefetchScreens(screenHeight: 1366, tileExtent: 100, columns: 10), 1.0);
      monitor.budget.value = PerformanceBudget.of(
        const PerformanceSettings(profile: PerformanceProfile.memoryEfficient),
        const DeviceRoom(),
      );
      expect(monitor.prefetchScreens(screenHeight: 844, tileExtent: 96, columns: 4), 0.5);
      monitor.budget.value = PerformanceBudget.of(const PerformanceSettings(), const DeviceRoom());
    });
  });
}
