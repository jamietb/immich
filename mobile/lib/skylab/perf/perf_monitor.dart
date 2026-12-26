// SL-006 – watches the running app and keeps it within what the device gives it.
//
// Started once, before the first screen. It
//
// - turns the performance settings into numbers (`PerformanceBudget`) and applies them: the
//   size of the image cache, the thumbnail scheduler's limit, the disk cache's size;
// - answers a memory warning of iOS: decoded images that are not on screen are let go, the
//   budget is halved until the app next comes to the front, and what the fork itself holds
//   for later (search results it could show again) is dropped;
// - notes what the diagnostics page shows: how long the start took, slow frames, moments in
//   which the interface stood still, the memory the process uses, errors by kind;
// - writes a few numbers of the session to a file now and then, so that after the app was
//   ended by the system the next start can say how the last one ended.
//
// It costs a timer four times a second while the app is in front, one reading of the
// process's memory every 15 seconds, and one small file every minute.

import 'dart:async';
import 'dart:convert';
import 'dart:developer' as developer;
import 'dart:io';

import 'package:flutter/scheduler.dart';
import 'package:flutter/widgets.dart';
import 'package:immich_mobile/skylab/perf/perf_log.dart';
import 'package:immich_mobile/skylab/perf/perf_switches.dart';
import 'package:immich_mobile/skylab/perf/performance_settings.dart';
import 'package:immich_mobile/skylab/perf/system_channel.dart';
import 'package:logging/logging.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

/// How the session before this one ended, as far as the file it left says.
class PreviousSession {
  const PreviousSession({
    required this.endedInFront,
    required this.uptimeSeconds,
    required this.footprintMb,
    required this.peakMb,
    required this.memoryWarnings,
    required this.syncRunning,
    required this.build,
    this.stalls = 0,
    this.stalledSeconds = 0,
  });

  /// The last thing the session wrote was written while the app was in front: it did not
  /// leave by going to the back. It crashed, was ended by the system (memory), or was
  /// swiped away.
  final bool endedInFront;
  final int uptimeSeconds;
  final int? footprintMb;
  final int? peakMb;
  final int memoryWarnings;
  final bool syncRunning;
  final String? build;

  /// Times the interface stood still for 300 ms or more, and for how long in all.
  final int stalls;
  final int stalledSeconds;

  static PreviousSession? fromJson(Object? json) {
    if (json is! Map || json['uptimeSeconds'] is! int) {
      return null;
    }
    final frames = json['frames'];
    return PreviousSession(
      endedInFront: json['inFront'] == true,
      uptimeSeconds: json['uptimeSeconds'] as int,
      footprintMb: json['footprintMb'] as int?,
      peakMb: json['peakMb'] as int?,
      memoryWarnings: json['memoryWarnings'] as int? ?? 0,
      syncRunning: json['syncRunning'] == true,
      build: json['build'] as String?,
      stalls: frames is Map && frames['stalls'] is int ? frames['stalls'] as int : 0,
      stalledSeconds: frames is Map && frames['stalledMs'] is int ? (frames['stalledMs'] as int) ~/ 1000 : 0,
    );
  }
}

/// Frames since the app started.
///
/// Counted twice over. The app counts every frame it builds and how long its own thread took
/// ([frames], [busy], [worstBusyMs]). The engine reports, a little later and in batches, how
/// long each frame took from start to end including the drawing thread ([timed] and the rest).
class FrameCounts {
  int frames = 0;

  /// Frames whose building and laying out alone took longer than 16.7 ms.
  int busy = 0;
  int worstBusyMs = 0;

  /// Frames the engine has reported on.
  int timed = 0;

  /// Longer than one refresh of a 60 Hz screen (16.7 ms) from start to end.
  int slow = 0;

  /// 100 ms or more: seen as a hitch.
  int verySlow = 0;

  /// 700 ms or more: the interface stood still.
  int frozen = 0;
  int worstMs = 0;
  int worstBuildMs = 0;
  int worstRasterMs = 0;

  /// Times the main isolate did not answer for 300 ms or more, frames or not.
  int stalls = 0;
  int stalledMs = 0;
  int worstStallMs = 0;

  Map<String, Object?> toJson() => {
    'frames': frames,
    'busy': busy,
    'worstBusyMs': worstBusyMs,
    'timed': timed,
    'slow': slow,
    'verySlow': verySlow,
    'frozen': frozen,
    'worstMs': worstMs,
    'worstBuildMs': worstBuildMs,
    'worstRasterMs': worstRasterMs,
    'stalls': stalls,
    'stalledMs': stalledMs,
    'worstStallMs': worstStallMs,
  };
}

class PerfMonitor with WidgetsBindingObserver {
  PerfMonitor._();

  static final PerfMonitor instance = PerfMonitor._();

  static const _beat = Duration(milliseconds: 250);
  static const _memoryEvery = Duration(seconds: 15);
  static const _sessionFile = 'perf_session.json';

  final _log = Logger('SkylabPerf');
  final frames = FrameCounts();

  /// The numbers in force. Read where they are used; they change with the settings and
  /// after a memory warning.
  final ValueNotifier<PerformanceBudget> budget = ValueNotifier(
    PerformanceBudget.of(const PerformanceSettings(), const DeviceRoom()),
  );

  /// The latest reading of the process's memory. Null before the first, and in tests.
  final ValueNotifier<MemoryReading?> memory = ValueNotifier(null);

  PreviousSession? previous;
  Map<String, Object?>? device;
  int? launchToDartMs;
  String? build;

  /// Says whether a sync is running, for the session file. Set by whoever knows.
  bool Function()? syncRunning;

  /// Called on a memory warning, after the image caches were emptied: for whoever holds
  /// something that can be read again.
  final List<VoidCallback> onMemoryShort = [];

  var _started = false;
  var _inFront = true;
  var _memoryShort = false;
  var _room = const DeviceRoom();
  Timer? _beatTimer;
  Timer? _memoryTimer;
  Timer? _sessionTimer;
  final _beatClock = Stopwatch();
  var _lastBeat = Duration.zero;

  /// Half of the memory installed: what a process may use where iOS does not say.
  static int? _half(Object? megabytes) => megabytes is int ? megabytes ~/ 2 : null;

  bool get memoryShort => _memoryShort;
  DeviceRoom get room => _room;

  /// Ends the timers (for tests; the app's monitor runs as long as the app).
  @visibleForTesting
  void stop() {
    _beatTimer?.cancel();
    _memoryTimer?.cancel();
    _sessionTimer?.cancel();
    _beatTimer = _memoryTimer = _sessionTimer = null;
  }

  /// Starts the monitor. Safe to call more than once; never throws.
  Future<void> start({String? build}) async {
    if (_started) {
      return;
    }
    _started = true;
    this.build = build;
    try {
      final binding = WidgetsBinding.instance..addObserver(this);
      SchedulerBinding.instance
        ..addTimingsCallback(_frames)
        ..addPersistentFrameCallback(_frameBuilt);
      PerfLog.instance.event('app.dart_started');
      unawaited(binding.waitUntilFirstFrameRasterized.then((_) => PerfLog.instance.mark('app.first_frame')));
      _startBeat();
      Logger.root.onRecord.listen(_record);
      PerformanceSettingsHolder.instance.settings.addListener(_apply);

      final system = SkylabSystemChannel.instance;
      system.memoryWarnings.listen(_memoryWarning);
      previous = await _readPrevious();
      await PerformanceSettingsHolder.instance.ready;
      final results = await Future.wait([system.device(), system.memory(), system.storage(), system.sinceLaunchMs()]);
      device = results[0] as Map<String, Object?>?;
      final reading = results[1] as MemoryReading?;
      final storage = results[2] as Map<String, Object?>?;
      launchToDartMs = results[3] as int?;
      if (launchToDartMs != null) {
        // Asked a little after Dart started: what the log has run since is taken off.
        launchToDartMs = launchToDartMs! - PerfLog.instance.uptimeMs;
      }
      _room = DeviceRoom(
        memoryLimitMb: reading?.limitMb ?? _half(device?['memoryMb']),
        freeStorageMb: storage?['freeMb'] as int?,
      );
      _noteMemory(reading);
      _apply();
      _memoryTimer = Timer.periodic(_memoryEvery, (_) => unawaited(sampleMemory()));
      _sessionTimer = Timer.periodic(const Duration(minutes: 1), (_) => unawaited(_writeSession()));
      unawaited(_writeSession());
    } on Object catch (error, stack) {
      _log.warning('The performance monitor could not start', error, stack);
    }
  }

  // ---------------------------------------------------------------------------------------
  // The budget.

  void _apply() {
    final settings = PerformanceSettingsHolder.instance.now;
    final next = PerformanceBudget.of(settings, _room, memoryShort: _memoryShort);
    budget.value = next;
    PaintingBinding.instance.imageCache.maximumSizeBytes = next.imageCacheBytes;
    unawaited(
      SkylabSystemChannel.instance.configureImages(
        enabled: PerfSwitches.imageScheduler,
        concurrency: next.thumbnailRequests,
        diskCacheMb: next.diskCacheMb,
      ),
    );
    PerfLog.instance.gauge('budget.image_cache_mb', next.imageCacheBytes ~/ (1024 * 1024));
  }

  /// How far beyond the visible screen a timeline builds its rows, in screens: what the
  /// settings say, or enough for about 120 thumbnails in all when they leave it to the app.
  double prefetchScreens({required double screenHeight, required double tileExtent, required int columns}) {
    final fixed = budget.value.prefetchScreens;
    if (fixed != null || tileExtent <= 0 || screenHeight <= 0) {
      return fixed ?? 2.0;
    }
    final tiles = columns * (screenHeight / tileExtent);
    final ahead = ((120 / tiles) - 1) / 2;
    final most = _memoryShort ? 1.0 : 2.0;
    return ahead.clamp(0.5, most);
  }

  // ---------------------------------------------------------------------------------------
  // Memory.

  Future<MemoryReading?> sampleMemory() async {
    final reading = await SkylabSystemChannel.instance.memory();
    _noteMemory(reading);
    return reading;
  }

  void _noteMemory(MemoryReading? reading) {
    if (reading == null) {
      return;
    }
    memory.value = reading;
    PerfLog.instance
      ..gauge('memory.footprint_mb', reading.footprintMb)
      ..gauge('memory.available_mb', reading.availableMb);
    final cache = PaintingBinding.instance.imageCache;
    PerfLog.instance
      ..gauge('images.cached_mb', cache.currentSizeBytes ~/ (1024 * 1024))
      ..gauge('images.live', cache.liveImageCount);
  }

  void _memoryWarning(MemoryReading? reading) {
    PerfLog.instance
      ..count('memory.warnings')
      ..event('memory.warning', reading?.footprintMb);
    _noteMemory(reading);
    shedMemory();
  }

  @override
  void didHaveMemoryPressure() {
    // Flutter empties the image cache itself; the rest is ours.
    PerfLog.instance.count('memory.pressure');
    shedMemory();
  }

  /// Lets go of what can be read again, and makes do with less until the app next comes to
  /// the front. Nothing on disk is touched.
  void shedMemory() {
    final cache = PaintingBinding.instance.imageCache;
    final before = cache.currentSizeBytes;
    cache.clear();
    PerfLog.instance.event('memory.images_released_mb', before ~/ (1024 * 1024));
    for (final release in [...onMemoryShort]) {
      try {
        release();
      } on Object catch (error, stack) {
        _log.warning('Could not release memory', error, stack);
      }
    }
    if (!_memoryShort) {
      _memoryShort = true;
      _apply();
    }
  }

  /// Empties the cache of decoded images in memory. What is on screen stays.
  int clearImageMemory() {
    final cache = PaintingBinding.instance.imageCache;
    final megabytes = cache.currentSizeBytes ~/ (1024 * 1024);
    cache.clear();
    PerfLog.instance.event('images.memory_cleared_mb', megabytes);
    return megabytes;
  }

  // ---------------------------------------------------------------------------------------
  // Frames and stalls.

  var _thumbnailSeen = false;

  /// Runs at the end of every frame the app builds, after building, laying out and painting.
  /// It asks for no frame itself.
  void _frameBuilt(Duration _) {
    frames.frames++;
    if (!_thumbnailSeen && PaintingBinding.instance.imageCache.liveImageCount > 0) {
      _thumbnailSeen = PerfLog.instance.mark('thumbnail.first') || true;
    }
    // From the moment the engine began the frame to now, on the app's own thread.
    final began = SchedulerBinding.instance.currentSystemFrameTimeStamp.inMicroseconds;
    final took = developer.Timeline.now - began;
    if (took > 16700 && took < 60000000) {
      frames.busy++;
      final milliseconds = took ~/ 1000;
      if (milliseconds > frames.worstBusyMs) {
        frames.worstBusyMs = milliseconds;
      }
    }
  }

  void _frames(List<FrameTiming> timings) {
    for (final timing in timings) {
      final total = timing.totalSpan.inMilliseconds;
      frames.timed++;
      if (timing.totalSpan.inMicroseconds > 16700) {
        frames.slow++;
      }
      if (total >= 100) {
        frames.verySlow++;
      }
      if (total >= 700) {
        frames.frozen++;
        PerfLog.instance.event('frame.frozen', total);
      }
      if (total > frames.worstMs) {
        frames.worstMs = total;
        frames.worstBuildMs = timing.buildDuration.inMilliseconds;
        frames.worstRasterMs = timing.rasterDuration.inMilliseconds;
      }
    }
  }

  void _startBeat() {
    _beatClock
      ..reset()
      ..start();
    _lastBeat = Duration.zero;
    _beatTimer?.cancel();
    _beatTimer = Timer.periodic(_beat, (_) {
      final now = _beatClock.elapsed;
      final late = now - _lastBeat - _beat;
      _lastBeat = now;
      // A timer that comes 300 ms late: the main isolate was busy with one thing that long.
      if (late.inMilliseconds >= 300 && _inFront) {
        frames.stalls++;
        frames.stalledMs += late.inMilliseconds;
        if (late.inMilliseconds > frames.worstStallMs) {
          frames.worstStallMs = late.inMilliseconds;
        }
        PerfLog.instance.event('interface.stalled', late.inMilliseconds);
      }
    });
  }

  // ---------------------------------------------------------------------------------------
  // Errors: the kind, never the text.

  void _record(LogRecord record) {
    if (record.level < Level.SEVERE) {
      return;
    }
    final logger = record.loggerName.replaceAll(RegExp('[^A-Za-z0-9]'), '').toLowerCase();
    final kind = (record.error?.runtimeType.toString() ?? 'message')
        .replaceAll(RegExp('[^A-Za-z0-9]'), '')
        .toLowerCase();
    final name = 'error.${logger.isEmpty ? 'app' : logger}.${kind.isEmpty ? 'error' : kind}';
    final short = name.length > 64 ? name.substring(0, 64) : name;
    if (PerfLog.isName(short)) {
      PerfLog.instance
        ..count(short)
        ..event(short);
    }
  }

  // ---------------------------------------------------------------------------------------
  // The session file.

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.resumed) {
      _inFront = true;
      PerfLog.instance.event('app.to_front');
      // A new chance with the full budget.
      if (_memoryShort) {
        _memoryShort = false;
        _apply();
      }
      _startBeat();
      unawaited(sampleMemory());
    } else if (state == AppLifecycleState.paused || state == AppLifecycleState.detached) {
      _inFront = false;
      PerfLog.instance.event('app.to_back');
      _beatTimer?.cancel();
      _beatTimer = null;
    }
    unawaited(_writeSession());
  }

  Future<File> _file() async {
    final directory = Directory(p.join((await getApplicationSupportDirectory()).path, 'skylab'));
    await directory.create(recursive: true);
    return File(p.join(directory.path, _sessionFile));
  }

  Future<PreviousSession?> _readPrevious() async {
    try {
      final file = await _file();
      if (!file.existsSync()) {
        return null;
      }
      return PreviousSession.fromJson(jsonDecode(await file.readAsString()));
    } on Object {
      return null;
    }
  }

  Future<void> _writeSession() async {
    try {
      final reading = memory.value;
      final file = await _file();
      await file.writeAsString(
        jsonEncode({
          'inFront': _inFront,
          'uptimeSeconds': PerfLog.instance.uptimeMs ~/ 1000,
          'footprintMb': reading?.footprintMb,
          'peakMb': reading?.peakMb,
          'memoryWarnings': reading?.warnings ?? 0,
          'syncRunning': syncRunning?.call() ?? false,
          'build': build,
          'frames': frames.toJson(),
        }),
      );
    } on Object {
      // The next minute tries again.
    }
  }
}

/// What a decoded thumbnail's size is multiplied by (see [PerformanceBudget.thumbnailScale]).
double skylabThumbnailScale() => PerfMonitor.instance.budget.value.thumbnailScale;
