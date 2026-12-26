// SL-006 – what only the system knows: the process's memory, the device, free storage, and the
// counts of the native thumbnail scheduler (`ios/Runner/Core/SkylabDiagnosticsApi.swift`).

import 'dart:async';

import 'package:flutter/services.dart';

/// What the process uses, as iOS judges it.
class MemoryReading {
  const MemoryReading({
    required this.footprintMb,
    required this.peakMb,
    required this.availableMb,
    required this.warnings,
    this.lastWarningSecondsAgo,
  });

  /// The memory iOS counts against the app.
  final int footprintMb;

  /// The most it has been since the process started.
  final int peakMb;

  /// How much more iOS would let the process take before it ends it. 0: the system did not say.
  final int availableMb;

  /// Memory warnings received since the process started.
  final int warnings;
  final int? lastWarningSecondsAgo;

  /// The limit iOS holds the process to, as far as it can be told: what it uses plus what is left.
  int? get limitMb => availableMb > 0 ? footprintMb + availableMb : null;

  static MemoryReading? fromMap(Object? map) {
    if (map is! Map || map['footprintMb'] is! int) {
      return null;
    }
    return MemoryReading(
      footprintMb: map['footprintMb'] as int,
      peakMb: map['peakMb'] as int? ?? map['footprintMb'] as int,
      availableMb: map['availableMb'] as int? ?? 0,
      warnings: map['warnings'] as int? ?? 0,
      lastWarningSecondsAgo: map['lastWarningSecondsAgo'] as int?,
    );
  }
}

/// The channel to the native side. Every call answers null (or does nothing) where the native
/// side is not there: in tests, and in a background engine.
class SkylabSystemChannel {
  SkylabSystemChannel._();

  static final SkylabSystemChannel instance = SkylabSystemChannel._();

  static const _channel = MethodChannel('skylab/diagnostics');

  final _warnings = StreamController<MemoryReading?>.broadcast();
  var _listening = false;

  /// A memory warning of iOS, with the reading at that moment.
  Stream<MemoryReading?> get memoryWarnings {
    if (!_listening) {
      _listening = true;
      _channel.setMethodCallHandler((call) async {
        if (call.method == 'memoryWarning') {
          _warnings.add(MemoryReading.fromMap(call.arguments));
        }
      });
    }
    return _warnings.stream;
  }

  Future<T?> _ask<T>(String method, [Object? arguments]) async {
    try {
      return await _channel.invokeMethod<T>(method, arguments);
    } on MissingPluginException {
      return null;
    } on PlatformException {
      return null;
    }
  }

  Future<Map<String, Object?>?> _map(String method) async => (await _ask<Map>(method))?.cast<String, Object?>();

  /// `model` ("iPad8,12"), `system`, `memoryMb`, `processors`, `lowPower`, `thermal` (0 to 3).
  Future<Map<String, Object?>?> device() => _map('device');

  Future<MemoryReading?> memory() async => MemoryReading.fromMap(await _ask<Map>('memory'));

  /// `freeMb`, `totalMb`.
  Future<Map<String, Object?>?> storage() => _map('storage');

  /// The thumbnail scheduler: `hits`, `misses`, `inFlight`, `waiting`, `peakInFlight`,
  /// `peakWaiting`, `withdrawn`, `direct`, `limit`, `adaptive`, `enabled`, `lastFetchMs`, and
  /// the disk cache: `diskUsageMb`, `diskCapacityMb`.
  Future<Map<String, Object?>?> images() => _map('images');

  /// [concurrency] null: the scheduler follows the server's answers. [diskCacheMb] null: as it is.
  Future<void> configureImages({required bool enabled, int? concurrency, int? diskCacheMb}) =>
      _ask<void>('configureImages', {'enabled': enabled, 'concurrency': ?concurrency, 'diskCacheMb': ?diskCacheMb});

  /// Milliseconds since the process started. Null where it cannot be told.
  Future<int?> sinceLaunchMs() async {
    final value = await _ask<int>('launch');
    return value == null || value < 0 ? null : value;
  }
}
