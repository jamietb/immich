// SL-006 – the app's sync manager with three things added:
//
// 1. Browse-only mode. The device's own photo library is not enumerated, hashed or matched
//    with iCloud, and albums are not linked: every one of those calls ends at once. Nothing
//    of upstream's backup settings is touched, so turning the mode off brings everything back.
// 2. The truth about a sync. Upstream reports a sync that failed as complete (its "success"
//    status is set whatever the result). [SyncHealth] says what happened: running, in sync
//    since when, or failed how often, and when the next attempt comes.
// 3. A failed sync is tried again by itself, with longer and longer pauses (15 s to 5 min),
//    for as long as the app is in front. Upstream tries again only when the app is next
//    opened or the server sends an event, so one failure left a library stale without a word.
//    A sync that reports no progress for two minutes is ended and started again.

import 'dart:async';
import 'dart:isolate';
import 'dart:ui' show IsolateNameServer;

import 'package:flutter/widgets.dart';
import 'package:immich_mobile/domain/utils/background_sync.dart';
import 'package:immich_mobile/skylab/perf/perf_log.dart';
import 'package:immich_mobile/skylab/perf/perf_monitor.dart';
import 'package:immich_mobile/skylab/perf/performance_settings.dart';
import 'package:immich_mobile/skylab/perf/sync_watch.dart';

enum SyncPhase {
  /// Nothing was tried yet since the app started.
  unknown,
  running,

  /// The last sync ended well.
  inSync,

  /// The last sync failed; the next attempt is at [SyncHealth.nextRetry] unless paused.
  failed,

  /// Stopped by the person; nothing runs until it is resumed.
  paused,
}

@immutable
class SyncHealth {
  const SyncHealth({
    this.phase = SyncPhase.unknown,
    this.startedAt,
    this.lastSuccess,
    this.lastDuration,
    this.failures = 0,
    this.nextRetry,
    this.changes = 0,
    this.receivedBytes = 0,
    this.requestsEndedEarly = 0,
    this.restartedStalled = 0,
    this.mostWaitingBytes = 0,
    this.totalChanges = 0,
    this.totalReceivedBytes = 0,
    this.totalRequestsEndedEarly = 0,
  });

  final SyncPhase phase;

  /// When the sync that is running (or ran last) started.
  final DateTime? startedAt;
  final DateTime? lastSuccess;
  final Duration? lastDuration;

  /// Failures in a row.
  final int failures;
  final DateTime? nextRetry;

  /// Changes written to the database by the sync that is running (or ran last).
  final int changes;
  final int receivedBytes;

  /// Requests ended to keep the answer from piling up in memory (see `sync_watch.dart`).
  final int requestsEndedEarly;

  /// Syncs ended and started again because they reported nothing for too long.
  final int restartedStalled;

  /// The most of a server's answer that waited in memory at once, since the app started.
  final int mostWaitingBytes;

  /// Over every sync since the app started.
  final int totalChanges;
  final int totalReceivedBytes;
  final int totalRequestsEndedEarly;

  SyncHealth copyWith({
    SyncPhase? phase,
    DateTime? startedAt,
    DateTime? lastSuccess,
    Duration? lastDuration,
    int? failures,
    DateTime? Function()? nextRetry,
    int? changes,
    int? receivedBytes,
    int? requestsEndedEarly,
    int? restartedStalled,
    int? mostWaitingBytes,
    int? totalChanges,
    int? totalReceivedBytes,
    int? totalRequestsEndedEarly,
  }) => SyncHealth(
    phase: phase ?? this.phase,
    startedAt: startedAt ?? this.startedAt,
    lastSuccess: lastSuccess ?? this.lastSuccess,
    lastDuration: lastDuration ?? this.lastDuration,
    failures: failures ?? this.failures,
    nextRetry: nextRetry == null ? this.nextRetry : nextRetry(),
    changes: changes ?? this.changes,
    receivedBytes: receivedBytes ?? this.receivedBytes,
    requestsEndedEarly: requestsEndedEarly ?? this.requestsEndedEarly,
    restartedStalled: restartedStalled ?? this.restartedStalled,
    mostWaitingBytes: mostWaitingBytes ?? this.mostWaitingBytes,
    totalChanges: totalChanges ?? this.totalChanges,
    totalReceivedBytes: totalReceivedBytes ?? this.totalReceivedBytes,
    totalRequestsEndedEarly: totalRequestsEndedEarly ?? this.totalRequestsEndedEarly,
  );
}

/// The pauses between attempts after 1, 2, 3 … failures in a row.
const kSyncRetryPauses = [
  Duration(seconds: 15),
  Duration(seconds: 30),
  Duration(minutes: 1),
  Duration(minutes: 2),
  Duration(minutes: 5),
];

/// A sync that has reported nothing for this long is taken to be stuck.
const kSyncStallAfter = Duration(minutes: 2);

/// A stuck sync is started again this often by itself; after that it counts as failed.
const kSyncStallRestarts = 3;

class SkylabSyncManager extends BackgroundSyncManager {
  SkylabSyncManager({
    super.onRemoteSyncStart,
    super.onRemoteSyncComplete,
    super.onRemoteSyncError,
    super.onLocalSyncStart,
    super.onLocalSyncComplete,
    super.onLocalSyncError,
    super.onHashingStart,
    super.onHashingComplete,
    super.onHashingError,
    super.onCloudIdSyncStart,
    super.onCloudIdSyncComplete,
    super.onCloudIdSyncError,
    PerformanceSettingsHolder? settings,
    DateTime Function()? now,
    bool listenForProgress = true,
  }) : _settings = settings ?? PerformanceSettingsHolder.instance,
       _now = now ?? DateTime.now {
    if (listenForProgress) {
      _listen();
      WidgetsBinding.instance.addObserver(_lifecycle = _Lifecycle(this));
      PerfMonitor.instance.syncRunning = () => health.value.phase == SyncPhase.running;
    }
  }

  _Lifecycle? _lifecycle;

  final PerformanceSettingsHolder _settings;
  final DateTime Function() _now;

  /// What the sync with the server is doing, for the status line and the diagnostics.
  final ValueNotifier<SyncHealth> health = ValueNotifier(const SyncHealth());

  ReceivePort? _port;
  Timer? _retry;
  Timer? _stall;
  DateTime? _lastProgress;
  var _inFront = true;
  var _stallRestarts = 0;
  var _disposed = false;

  /// As set now: read from the file once, then whatever it was changed to since.
  Future<bool> get _browseOnly async {
    await _settings.ready;
    return _settings.now.browseOnly;
  }

  // Upstream's own work, apart so that tests can stand in for it (it starts isolates).
  @protected
  Future<bool> upstreamSyncRemote({bool enqueue = false}) => super.syncRemote(enqueue: enqueue);
  @protected
  Future<bool> upstreamSyncLocal({bool full = false}) => super.syncLocal(full: full);
  @protected
  Future<void> upstreamHashAssets() => super.hashAssets();
  @protected
  Future<void> upstreamSyncCloudIds() => super.syncCloudIds();
  @protected
  Future<void> upstreamSyncLinkedAlbum() => super.syncLinkedAlbum();

  // ---------------------------------------------------------------------------------------
  // The device's own photo library: left alone in Browse-only mode.

  @override
  Future<bool> syncLocal({bool full = false}) async {
    if (await _browseOnly) {
      PerfLog.instance.count('browse_only.local_sync_skipped');
      return true;
    }
    return PerfLog.instance.measure('sync.local', () => upstreamSyncLocal(full: full));
  }

  @override
  Future<void> hashAssets() async {
    if (await _browseOnly) {
      PerfLog.instance.count('browse_only.hashing_skipped');
      return;
    }
    return PerfLog.instance.measure('sync.hashing', upstreamHashAssets);
  }

  @override
  Future<void> syncCloudIds() async {
    if (await _browseOnly) {
      PerfLog.instance.count('browse_only.cloud_ids_skipped');
      return;
    }
    return PerfLog.instance.measure('sync.cloud_ids', upstreamSyncCloudIds);
  }

  @override
  Future<void> syncLinkedAlbum() async {
    if (await _browseOnly) {
      PerfLog.instance.count('browse_only.linked_albums_skipped');
      return;
    }
    return upstreamSyncLinkedAlbum();
  }

  // ---------------------------------------------------------------------------------------
  // The sync with the server.

  /// Counts up whenever what is running is given up: upstream ends the sync that was under
  /// way when the app comes back to the front, and so do a pause and a restart after a stall.
  /// The end of a sync that was given up is nobody's news.
  var _generation = 0;

  /// The generation of the sync whose end will be reported; null when none is under way.
  int? _reporting;

  @override
  Future<bool> syncRemote({bool enqueue = false}) async {
    if (health.value.phase == SyncPhase.paused) {
      return false;
    }
    _retry?.cancel();
    _retry = null;
    // A sync started since the last giving-up is still under way: this call joins it.
    final joining = _reporting == _generation;
    final mine = _generation;
    final started = _now();
    if (!joining) {
      _reporting = mine;
      _lastProgress = started;
      health.value = health.value.copyWith(
        phase: SyncPhase.running,
        startedAt: started,
        nextRetry: () => null,
        changes: 0,
        receivedBytes: 0,
        requestsEndedEarly: 0,
      );
      PerfLog.instance.event('sync.remote.started');
      _watchForStall();
    }
    final ok = await upstreamSyncRemote(enqueue: enqueue);
    if (joining || mine != _generation || _disposed) {
      // Joined (whoever started it reports its end), or given up meanwhile (what replaced it does).
      return ok;
    }
    _reporting = null;
    _stall?.cancel();
    _stall = null;
    if (health.value.phase == SyncPhase.paused) {
      return ok;
    }
    final took = _now().difference(started);
    PerfLog.instance.time('sync.remote', took);
    if (ok) {
      _stallRestarts = 0;
      health.value = health.value.copyWith(
        phase: SyncPhase.inSync,
        lastSuccess: _now(),
        lastDuration: took,
        failures: 0,
        nextRetry: () => null,
      );
      PerfLog.instance.event('sync.remote.done', took.inMilliseconds);
    } else {
      final failures = health.value.failures + 1;
      PerfLog.instance.event('sync.remote.failed', failures);
      health.value = health.value.copyWith(phase: SyncPhase.failed, lastDuration: took, failures: failures);
      _scheduleRetry();
    }
    return ok;
  }

  @override
  Future<void> cancelResumeSyncs() {
    _generation++;
    return super.cancelResumeSyncs();
  }

  /// Tries again now, whatever the pause would have been.
  Future<bool> retryNow() {
    if (health.value.phase == SyncPhase.paused) {
      health.value = health.value.copyWith(phase: SyncPhase.unknown);
    }
    return syncRemote();
  }

  /// Ends the sync that is running and starts none until [resume]. What was written stays; the
  /// next sync continues after the last acknowledgement.
  Future<void> pause() async {
    _retry?.cancel();
    _retry = null;
    _stall?.cancel();
    _stall = null;
    health.value = health.value.copyWith(phase: SyncPhase.paused, nextRetry: () => null);
    PerfLog.instance.event('sync.remote.paused');
    await cancelResumeSyncs();
  }

  Future<bool> resume() {
    PerfLog.instance.event('sync.remote.resumed');
    return retryNow();
  }

  /// The app went to the back or came to the front. In the back nothing is retried: iOS
  /// suspends the app, and upstream starts a sync of its own when it comes back.
  void setInFront(bool inFront) {
    _inFront = inFront;
    if (!inFront) {
      _retry?.cancel();
      _retry = null;
      _stall?.cancel();
      _stall = null;
      if (health.value.nextRetry != null) {
        health.value = health.value.copyWith(nextRetry: () => null);
      }
    } else if (health.value.phase == SyncPhase.running) {
      _lastProgress = _now();
      _watchForStall();
    }
  }

  void _scheduleRetry() {
    if (!_inFront || _disposed) {
      return;
    }
    final failures = health.value.failures;
    final pause = kSyncRetryPauses[(failures - 1).clamp(0, kSyncRetryPauses.length - 1)];
    health.value = health.value.copyWith(nextRetry: () => _now().add(pause));
    _retry?.cancel();
    _retry = Timer(pause, () {
      _retry = null;
      if (_inFront && !_disposed && health.value.phase == SyncPhase.failed) {
        PerfLog.instance.event('sync.remote.retry', failures);
        unawaited(syncRemote());
      }
    });
  }

  void _watchForStall() {
    _stall?.cancel();
    _stall = Timer.periodic(const Duration(seconds: 20), (_) {
      final last = _lastProgress;
      if (health.value.phase != SyncPhase.running || last == null || _now().difference(last) < kSyncStallAfter) {
        return;
      }
      _stall?.cancel();
      _stall = null;
      PerfLog.instance.event('sync.remote.stalled', _now().difference(last).inSeconds);
      if (_stallRestarts >= kSyncStallRestarts) {
        // Not started again by itself any more: its end, whenever it comes, is a failure
        // with the usual pauses, and the status says so until then.
        return;
      }
      _stallRestarts++;
      health.value = health.value.copyWith(restartedStalled: health.value.restartedStalled + 1);
      unawaited(_restart());
    });
  }

  Future<void> _restart() async {
    // The running sync ends as "failed" in [syncRemote], which schedules the next attempt;
    // here it is started at once instead.
    await cancelResumeSyncs();
    if (_inFront && !_disposed && health.value.phase != SyncPhase.paused) {
      unawaited(syncRemote());
    }
  }

  void _listen() {
    final port = _port = ReceivePort('skylab.sync.progress');
    IsolateNameServer.removePortNameMapping(kSyncProgressPort);
    IsolateNameServer.registerPortWithName(port.sendPort, kSyncProgressPort);
    port.listen(_progress);
  }

  void _progress(Object? message) {
    if (message is! List || message.isEmpty) {
      return;
    }
    _lastProgress = _now();
    if (message.first == 'cut') {
      PerfLog.instance.count('sync.remote.requests_ended_early');
      health.value = health.value.copyWith(
        requestsEndedEarly: health.value.requestsEndedEarly + 1,
        totalRequestsEndedEarly: health.value.totalRequestsEndedEarly + 1,
      );
    } else if (message.first == 'batch' && message.length >= 4) {
      final changes = message[1] as int;
      PerfLog.instance.count('sync.remote.changes', changes);
      PerfLog.instance.gauge('sync.remote.waiting_mb', (message[3] as int) / (1024 * 1024));
      health.value = health.value.copyWith(
        changes: health.value.changes + changes,
        receivedBytes: health.value.receivedBytes + (message[2] as int),
        totalChanges: health.value.totalChanges + changes,
        totalReceivedBytes: health.value.totalReceivedBytes + (message[2] as int),
        mostWaitingBytes: message[3] as int > health.value.mostWaitingBytes ? message[3] as int : null,
      );
    }
  }

  @override
  Future<void> cancel() {
    _generation++;
    _retry?.cancel();
    _retry = null;
    _stall?.cancel();
    _stall = null;
    return super.cancel();
  }

  /// Ends the manager for good (the provider that made it is gone).
  Future<void> dispose() async {
    _disposed = true;
    final lifecycle = _lifecycle;
    if (lifecycle != null) {
      WidgetsBinding.instance.removeObserver(lifecycle);
      _lifecycle = null;
    }
    final port = _port;
    if (port != null) {
      IsolateNameServer.removePortNameMapping(kSyncProgressPort);
      port.close();
      _port = null;
    }
    await cancel();
  }
}

class _Lifecycle with WidgetsBindingObserver {
  _Lifecycle(this._manager);

  final SkylabSyncManager _manager;

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.resumed) {
      _manager.setInFront(true);
    } else if (state == AppLifecycleState.paused || state == AppLifecycleState.detached) {
      _manager.setInFront(false);
    }
  }
}
