// SL-006 – the sync manager: Browse-only mode, the truth about a sync, and trying again.

import 'dart:async';

import 'package:fake_async/fake_async.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/perf/perf_log.dart';
import 'package:immich_mobile/skylab/perf/performance_settings.dart';
import 'package:immich_mobile/skylab/perf/sync_manager.dart';

class _MemoryStore extends PerformanceSettingsStore {
  _MemoryStore(this.stored);

  PerformanceSettings stored;

  @override
  Future<PerformanceSettings> read() async => stored;

  @override
  Future<void> write(PerformanceSettings settings) async => stored = settings;
}

/// The manager with upstream's work replaced by what a test decides.
class _Manager extends SkylabSyncManager {
  _Manager({required super.settings, required super.now}) : super(listenForProgress: false);

  final calls = <String>[];

  /// The results of the next syncs with the server; a completer means "still running".
  final remote = <Object>[];
  var cancelled = 0;
  Completer<bool>? _running;

  @override
  Future<bool> upstreamSyncRemote({bool enqueue = false}) {
    calls.add('remote');
    final next = remote.isEmpty ? true : remote.removeAt(0);
    if (next is Completer<bool>) {
      _running = next;
      return next.future;
    }
    return Future.value(next as bool);
  }

  @override
  Future<bool> upstreamSyncLocal({bool full = false}) async {
    calls.add(full ? 'local-full' : 'local');
    return true;
  }

  @override
  Future<void> upstreamHashAssets() async => calls.add('hash');

  @override
  Future<void> upstreamSyncCloudIds() async => calls.add('cloud-ids');

  @override
  Future<void> upstreamSyncLinkedAlbum() async => calls.add('linked-albums');

  @override
  Future<void> cancelResumeSyncs() async {
    // What is under way now is what is given up, whatever is started next.
    final running = _running;
    _running = null;
    cancelled++;
    await super.cancelResumeSyncs();
    if (running != null && !running.isCompleted) {
      running.complete(false);
    }
  }

  @override
  Future<void> cancel() async {}
}

void main() {
  setUp(() => PerfLog.instance = PerfLog());

  _Manager manager(FakeAsync? async, {bool browseOnly = false}) {
    final start = DateTime(2026, 12, 26, 9);
    return _Manager(
      settings: PerformanceSettingsHolder(_MemoryStore(PerformanceSettings(browseOnly: browseOnly))),
      now: () => async == null ? DateTime.now() : start.add(async.elapsed),
    );
  }

  group('Browse-only mode', () {
    test('off: everything runs as upstream runs it', () async {
      final sut = manager(null);
      await sut.syncLocal(full: true);
      await sut.hashAssets();
      await sut.syncCloudIds();
      await sut.syncLinkedAlbum();
      await sut.syncRemote();
      expect(sut.calls, ['local-full', 'hash', 'cloud-ids', 'linked-albums', 'remote']);
    });

    test('on: the device\'s photo library is left alone, the server is still synced', () async {
      final sut = manager(null, browseOnly: true);
      expect(await sut.syncLocal(full: true), isTrue, reason: 'nothing to wait for, nothing failed');
      await sut.syncLocal();
      await sut.hashAssets();
      await sut.syncCloudIds();
      await sut.syncLinkedAlbum();
      await sut.syncRemote();
      expect(sut.calls, ['remote']);
      expect(PerfLog.instance.counters['browse_only.local_sync_skipped'], 2);
      expect(PerfLog.instance.counters['browse_only.hashing_skipped'], 1);
    });

    test('turned on while the app runs, it holds from the next call', () async {
      final holder = PerformanceSettingsHolder(_MemoryStore(const PerformanceSettings()));
      final sut = _Manager(settings: holder, now: DateTime.now);
      await sut.hashAssets();
      await holder.update((current) => current.copyWith(browseOnly: true));
      await sut.hashAssets();
      await holder.update((current) => current.copyWith(browseOnly: false));
      await sut.hashAssets();
      expect(sut.calls, ['hash', 'hash']);
    });
  });

  group('the sync with the server', () {
    test('a sync that ends well: in sync, with the time it took', () {
      fakeAsync((async) {
        final sut = manager(async);
        final running = Completer<bool>();
        sut.remote.add(running);
        unawaited(sut.syncRemote());
        async.flushMicrotasks();
        expect(sut.health.value.phase, SyncPhase.running);
        async.elapse(const Duration(seconds: 40));
        running.complete(true);
        async.flushMicrotasks();
        final health = sut.health.value;
        expect(health.phase, SyncPhase.inSync);
        expect(health.lastDuration, const Duration(seconds: 40));
        expect(health.lastSuccess, DateTime(2026, 12, 26, 9, 0, 40));
        expect(health.failures, 0);
      });
    });

    test('a sync that fails is not reported as done, and is tried again with longer pauses', () {
      fakeAsync((async) {
        final sut = manager(async);
        sut.remote.addAll([false, false, false, false, false, false, false, true]);
        unawaited(sut.syncRemote());
        async.flushMicrotasks();
        expect(sut.health.value.phase, SyncPhase.failed);
        expect(sut.health.value.failures, 1);
        expect(sut.health.value.lastSuccess, isNull, reason: 'stale data is not called in sync');
        expect(sut.health.value.nextRetry, DateTime(2026, 12, 26, 9, 0, 15));

        final attempts = <Duration>[];
        var seen = 1;
        while (sut.health.value.phase != SyncPhase.inSync && async.elapsed < const Duration(hours: 1)) {
          async.elapse(const Duration(seconds: 1));
          if (sut.calls.length > seen) {
            seen = sut.calls.length;
            attempts.add(async.elapsed);
          }
        }
        expect(attempts, const [
          Duration(seconds: 15),
          Duration(seconds: 45),
          Duration(seconds: 105),
          Duration(seconds: 225),
          Duration(seconds: 525),
          Duration(seconds: 825),
          Duration(seconds: 1125),
        ], reason: '15 s, 30 s, 1 min, 2 min, then every 5 min');
        expect(sut.health.value.failures, 0);
        expect(sut.health.value.nextRetry, isNull);
      });
    });

    test('nothing is tried again while the app is in the back', () {
      fakeAsync((async) {
        final sut = manager(async);
        sut.remote.add(false);
        unawaited(sut.syncRemote());
        async.flushMicrotasks();
        sut.setInFront(false);
        async.elapse(const Duration(hours: 2));
        expect(sut.calls, ['remote']);
        expect(sut.health.value.phase, SyncPhase.failed);
        expect(sut.health.value.nextRetry, isNull);
      });
    });

    test('retry now does not wait for the pause', () {
      fakeAsync((async) {
        final sut = manager(async);
        sut.remote.addAll([false, true]);
        unawaited(sut.syncRemote());
        async.flushMicrotasks();
        unawaited(sut.retryNow());
        async.flushMicrotasks();
        expect(sut.health.value.phase, SyncPhase.inSync);
        async.elapse(const Duration(minutes: 10));
        expect(sut.calls, ['remote', 'remote'], reason: 'the pending attempt is dropped');
      });
    });

    test('paused: the running sync ends and nothing starts until it is resumed', () {
      fakeAsync((async) {
        final sut = manager(async);
        sut.remote.add(Completer<bool>());
        unawaited(sut.syncRemote());
        async.flushMicrotasks();
        unawaited(sut.pause());
        async.flushMicrotasks();
        expect(sut.cancelled, 1);
        expect(sut.health.value.phase, SyncPhase.paused);
        unawaited(sut.syncRemote());
        async.elapse(const Duration(hours: 1));
        expect(sut.calls, ['remote'], reason: 'neither a retry nor a new sync');

        unawaited(sut.resume());
        async.flushMicrotasks();
        expect(sut.calls, ['remote', 'remote']);
        expect(sut.health.value.phase, SyncPhase.inSync);
      });
    });

    test('a second call joins the sync that is running and does not report its end twice', () {
      fakeAsync((async) {
        final sut = manager(async);
        final running = Completer<bool>();
        sut.remote.addAll([running, running]);
        unawaited(sut.syncRemote());
        async.flushMicrotasks();
        unawaited(sut.syncRemote(enqueue: true));
        async.flushMicrotasks();
        running.complete(true);
        async.flushMicrotasks();
        expect(PerfLog.instance.timings['sync.remote']!.count, 1);
        expect(sut.health.value.phase, SyncPhase.inSync);
      });
    });

    test('the app comes back to the front during a sync: the one given up is not a failure', () {
      fakeAsync((async) {
        // Upstream ends the sync that was under way and starts another, without waiting.
        final sut = manager(async);
        final old = Completer<bool>();
        final renewed = Completer<bool>();
        sut.remote.addAll([old, renewed]);
        unawaited(sut.syncRemote());
        async.elapse(const Duration(seconds: 5));
        unawaited(sut.cancelResumeSyncs());
        unawaited(sut.syncRemote());
        async.flushMicrotasks();

        expect(sut.calls, ['remote', 'remote']);
        expect(sut.health.value.phase, SyncPhase.running, reason: 'the new one runs; nothing has failed');
        expect(sut.health.value.failures, 0);
        expect(sut.health.value.nextRetry, isNull);
        async.elapse(const Duration(minutes: 1));
        expect(sut.calls, ['remote', 'remote'], reason: 'no retry for a sync that was only replaced');

        renewed.complete(true);
        async.flushMicrotasks();
        expect(sut.health.value.phase, SyncPhase.inSync, reason: 'the end of the new one is reported');
        expect(sut.health.value.failures, 0);
        expect(PerfLog.instance.timings['sync.remote']!.count, 1);
      });
    });

    test('a sync that says nothing for two minutes is ended and started again, three times at most', () {
      fakeAsync((async) {
        final sut = manager(async);
        sut.remote.addAll([for (var i = 0; i < 6; i++) Completer<bool>()]);
        unawaited(sut.syncRemote());
        async.elapse(const Duration(minutes: 30));
        expect(sut.cancelled, 3);
        expect(sut.calls, hasLength(4), reason: 'the first and three restarts');
        expect(sut.health.value.restartedStalled, 3);
        expect(sut.health.value.phase, SyncPhase.running, reason: 'the fourth is left alone; its end will say');
        expect(sut.health.value.failures, 0, reason: 'a restart is not a failure');
      });
    });
  });
}
