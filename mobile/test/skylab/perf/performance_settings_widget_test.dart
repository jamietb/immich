// SL-006 – the Performance section of the settings: what each control stores, and that
// Browse-only mode is never turned on without the question.

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/utils/background_sync.dart';
import 'package:immich_mobile/providers/background_sync.provider.dart';
import 'package:immich_mobile/skylab/perf/perf_log.dart';
import 'package:immich_mobile/skylab/perf/performance_settings.dart';
import 'package:immich_mobile/skylab/perf/sync_manager.dart';
import 'package:immich_mobile/skylab/perf/widgets/performance_settings.dart';

import '../../widget_tester_extensions.dart';

class _MemoryStore extends PerformanceSettingsStore {
  PerformanceSettings stored = const PerformanceSettings();
  var writes = 0;

  @override
  Future<PerformanceSettings> read() async => stored;

  @override
  Future<void> write(PerformanceSettings settings) async {
    writes++;
    stored = settings;
  }
}

class _Manager extends SkylabSyncManager {
  _Manager({required super.settings}) : super(listenForProgress: false);

  final calls = <String>[];

  @override
  Future<bool> upstreamSyncLocal({bool full = false}) async {
    calls.add(full ? 'local-full' : 'local');
    return true;
  }

  @override
  Future<void> upstreamHashAssets() async => calls.add('hash');

  @override
  Future<void> cancel() async {}
}

void main() {
  late _MemoryStore store;
  late PerformanceSettingsHolder holder;
  late _Manager manager;
  late PerformanceSettingsHolder appHolder;

  setUp(() {
    PerfLog.instance = PerfLog();
    store = _MemoryStore();
    holder = PerformanceSettingsHolder(store);
    appHolder = PerformanceSettingsHolder.instance;
    PerformanceSettingsHolder.instance = holder;
    manager = _Manager(settings: holder);
  });

  tearDown(() => PerformanceSettingsHolder.instance = appHolder);

  Future<void> pump(WidgetTester tester) async {
    tester.view.physicalSize = const Size(1200, 3000);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);
    await tester.pumpConsumerWidget(
      const Scaffold(body: PerformanceSettingsSection()),
      overrides: [backgroundSyncProvider.overrideWith((ref) => manager as BackgroundSyncManager)],
    );
    await tester.pumpAndSettle();
  }

  testWidgets('as installed: Browse-only mode is off and the app chooses the rest', (tester) async {
    await pump(tester);
    expect(tester.widget<SwitchListTile>(find.byKey(const Key('skylab_perf_browse_only'))).value, isFalse);
    expect(tester.widget<SwitchListTile>(find.byKey(const Key('skylab_perf_adaptive'))).value, isTrue);
    expect(find.text('Automatic'), findsWidgets);
    expect(find.textContaining('Your backup settings are kept'), findsOneWidget);
    expect(store.writes, 0, reason: 'looking at the settings changes nothing');
  });

  testWidgets('Browse-only mode asks first; cancelling leaves it off', (tester) async {
    await pump(tester);
    await tester.tap(find.byKey(const Key('skylab_perf_browse_only')));
    await tester.pumpAndSettle();
    expect(find.text('Turn on Browse-only mode?'), findsOneWidget);
    expect(find.textContaining('are not backed up while it is on'), findsOneWidget);
    await tester.tap(find.text('Cancel'));
    await tester.pumpAndSettle();
    expect(holder.now.browseOnly, isFalse);
    expect(store.writes, 0);

    await tester.tap(find.byKey(const Key('skylab_perf_browse_only')));
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const Key('skylab_perf_browse_only_confirm')));
    await tester.pumpAndSettle();
    expect(holder.now.browseOnly, isTrue);
    expect(store.stored.browseOnly, isTrue);
    expect(manager.calls, isEmpty, reason: 'nothing of the device is read when it is turned on');
  });

  testWidgets('turning Browse-only mode off needs no question and has the device library read again', (tester) async {
    store.stored = const PerformanceSettings(browseOnly: true);
    await pump(tester);
    expect(tester.widget<SwitchListTile>(find.byKey(const Key('skylab_perf_browse_only'))).value, isTrue);
    await tester.tap(find.byKey(const Key('skylab_perf_browse_only')));
    await tester.pumpAndSettle();
    expect(find.text('Turn on Browse-only mode?'), findsNothing);
    expect(holder.now.browseOnly, isFalse);
    expect(manager.calls, ['local-full', 'hash'], reason: 'as at a start');
  });

  testWidgets('a profile, the thumbnails ahead and the cache size are stored as chosen', (tester) async {
    await pump(tester);
    await tester.tap(find.byKey(const Key('skylab_perf_profile_memoryEfficient')));
    await tester.pumpAndSettle();
    expect(store.stored.profile, PerformanceProfile.memoryEfficient);

    await tester.tap(find.byKey(const Key('skylab_perf_prefetch')));
    await tester.pumpAndSettle();
    await tester.tap(find.text('One screen ahead').last);
    await tester.pumpAndSettle();
    expect(store.stored.prefetch, ThumbnailPrefetch.near);

    await tester.tap(find.byKey(const Key('skylab_perf_disk_cache')));
    await tester.pumpAndSettle();
    await tester.tap(find.text('2 GB').last);
    await tester.pumpAndSettle();
    expect(store.stored.diskCacheMb, 2048);

    await tester.tap(find.byKey(const Key('skylab_perf_adaptive')));
    await tester.pumpAndSettle();
    expect(store.stored.adaptiveThumbnails, isFalse);
    expect(store.stored.browseOnly, isFalse, reason: 'none of these touches Browse-only mode');
  });
}
