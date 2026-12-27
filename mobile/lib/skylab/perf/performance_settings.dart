// SL-006 – how the app spends memory, network and the device's photo library: the settings a
// person can change, where they are kept, and the numbers they turn into.
//
// The settings belong to the device, not to an account: an iPad that only shows a library
// stays one whoever signs in. They are kept in `skylab/performance.json` in the app's support
// directory, apart from upstream's settings, so that nothing of upstream's (the backup
// switches above all) is written when Browse-only mode is turned on or off.

import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:logging/logging.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

/// Stored by name: add values, never rename one.
enum PerformanceProfile {
  /// The app chooses from what the device gives it.
  automatic,

  /// Less memory and fewer requests at once, for a device that runs short.
  memoryEfficient,

  /// More kept ready, for a device and a network with room.
  highPerformance,
}

/// How many screens of thumbnails beyond the visible one are loaded ahead. Stored by name.
enum ThumbnailPrefetch { automatic, off, near, far }

class PerformanceSettings {
  const PerformanceSettings({
    this.profile = PerformanceProfile.automatic,
    this.browseOnly = false,
    this.diskCacheMb,
    this.prefetch = ThumbnailPrefetch.automatic,
    this.adaptiveThumbnails = true,
  });

  final PerformanceProfile profile;

  /// The device only shows the library: no backup, and its own photo library is left alone.
  final bool browseOnly;

  /// The size of the cache of thumbnails and previews on disk; null: the app chooses.
  final int? diskCacheMb;

  final ThumbnailPrefetch prefetch;

  /// Thumbnails are decoded smaller when memory is short.
  final bool adaptiveThumbnails;

  /// The sizes offered for [diskCacheMb].
  static const diskCacheChoices = [512, 1024, 2048, 4096, 8192];

  PerformanceSettings copyWith({
    PerformanceProfile? profile,
    bool? browseOnly,
    int? Function()? diskCacheMb,
    ThumbnailPrefetch? prefetch,
    bool? adaptiveThumbnails,
  }) => PerformanceSettings(
    profile: profile ?? this.profile,
    browseOnly: browseOnly ?? this.browseOnly,
    diskCacheMb: diskCacheMb == null ? this.diskCacheMb : diskCacheMb(),
    prefetch: prefetch ?? this.prefetch,
    adaptiveThumbnails: adaptiveThumbnails ?? this.adaptiveThumbnails,
  );

  Map<String, Object?> toJson() => {
    'version': 1,
    'profile': profile.name,
    'browseOnly': browseOnly,
    'diskCacheMb': diskCacheMb,
    'prefetch': prefetch.name,
    'adaptiveThumbnails': adaptiveThumbnails,
  };

  /// Anything not understood is the default: a damaged file never turns backup off or on.
  static PerformanceSettings fromJson(Object? json) {
    if (json is! Map) {
      return const PerformanceSettings();
    }
    T named<T extends Enum>(List<T> values, Object? name, T fallback) =>
        values.where((value) => value.name == name).firstOrNull ?? fallback;
    final cache = json['diskCacheMb'];
    return PerformanceSettings(
      profile: named(PerformanceProfile.values, json['profile'], PerformanceProfile.automatic),
      browseOnly: json['browseOnly'] == true,
      diskCacheMb: cache is int && diskCacheChoices.contains(cache) ? cache : null,
      prefetch: named(ThumbnailPrefetch.values, json['prefetch'], ThumbnailPrefetch.automatic),
      adaptiveThumbnails: json['adaptiveThumbnails'] != false,
    );
  }

  @override
  bool operator ==(Object other) =>
      other is PerformanceSettings &&
      other.profile == profile &&
      other.browseOnly == browseOnly &&
      other.diskCacheMb == diskCacheMb &&
      other.prefetch == prefetch &&
      other.adaptiveThumbnails == adaptiveThumbnails;

  @override
  int get hashCode => Object.hash(profile, browseOnly, diskCacheMb, prefetch, adaptiveThumbnails);
}

/// What the device gives the app to work with, as far as it can be told.
class DeviceRoom {
  const DeviceRoom({this.memoryLimitMb, this.freeStorageMb});

  /// The memory iOS lets the process use before it ends it. Null: not known.
  final int? memoryLimitMb;
  final int? freeStorageMb;
}

/// The numbers the settings turn into on this device.
class PerformanceBudget {
  const PerformanceBudget({
    required this.imageCacheBytes,
    required this.prefetchScreens,
    required this.thumbnailRequests,
    required this.thumbnailScale,
    required this.diskCacheMb,
  });

  /// Decoded thumbnails kept in memory beyond those on screen.
  final int imageCacheBytes;

  /// Screens of the timeline built (and their thumbnails loaded) above and below the visible
  /// one. Null: the timeline works it out from how many thumbnails a screen holds, so that
  /// about 120 are built in all (`PerfMonitor.prefetchScreens`).
  final double? prefetchScreens;

  /// Thumbnail requests under way at once (upstream: as many as are asked for, up to 64).
  final int thumbnailRequests;

  /// A thumbnail is decoded at this share of the pixels its tile has (1: all of them).
  final double thumbnailScale;

  final int diskCacheMb;

  static const _mb = 1024 * 1024;

  static PerformanceBudget of(PerformanceSettings settings, DeviceRoom room, {bool memoryShort = false}) {
    final limit = room.memoryLimitMb;
    final (int cacheMb, double? screens, int requests) = switch (settings.profile) {
      // A thirtieth of what iOS allows, between 64 and 128 MB; 96 MB when it does not say.
      // (Upstream: 100 MB on every device.)
      PerformanceProfile.automatic => (limit == null ? 96 : (limit ~/ 30).clamp(64, 128), null, 16),
      PerformanceProfile.memoryEfficient => (48, 0.5, 8),
      PerformanceProfile.highPerformance => (limit == null ? 192 : (limit ~/ 12).clamp(128, 384), 2.0, 32),
    };
    final ahead = switch (settings.prefetch) {
      ThumbnailPrefetch.automatic => screens,
      ThumbnailPrefetch.off => 0.25,
      ThumbnailPrefetch.near => 1.0,
      ThumbnailPrefetch.far => 2.0,
    };
    // After a memory warning: half the memory, and thumbnails at three quarters of their size
    // (a little over half the bytes) where the setting allows it.
    final scale = settings.adaptiveThumbnails
        ? (memoryShort ? 0.75 : (settings.profile == PerformanceProfile.memoryEfficient ? 0.75 : 1.0))
        : 1.0;
    final free = room.freeStorageMb;
    final disk =
        settings.diskCacheMb ??
        switch (settings.profile) {
          PerformanceProfile.memoryEfficient => 1024,
          // A tenth of what is free, between 1 and 4 GB (8 GB for the high profile).
          PerformanceProfile.automatic => free == null ? 2048 : (free ~/ 10).clamp(1024, 4096),
          PerformanceProfile.highPerformance => free == null ? 4096 : (free ~/ 5).clamp(2048, 8192),
        };
    return PerformanceBudget(
      imageCacheBytes: (memoryShort ? cacheMb ~/ 2 : cacheMb) * _mb,
      prefetchScreens: memoryShort && ahead != null && ahead > 1.0 ? 1.0 : ahead,
      thumbnailRequests: requests,
      thumbnailScale: scale,
      diskCacheMb: disk,
    );
  }
}

/// Reads and writes the settings file.
class PerformanceSettingsStore {
  PerformanceSettingsStore([Future<Directory> Function()? directory])
    : _directory = directory ?? getApplicationSupportDirectory;

  static const _fileName = 'performance.json';

  final Future<Directory> Function() _directory;
  final _log = Logger('PerformanceSettingsStore');
  Future<void> _queue = Future.value();

  Future<File> _file() async {
    final directory = Directory(p.join((await _directory()).path, 'skylab'));
    await directory.create(recursive: true);
    return File(p.join(directory.path, _fileName));
  }

  Future<PerformanceSettings> read() async {
    try {
      final file = await _file();
      if (file.existsSync()) {
        return PerformanceSettings.fromJson(jsonDecode(await file.readAsString()));
      }
    } on Object catch (error, stack) {
      _log.warning('Could not read the performance settings', error, stack);
    }
    return const PerformanceSettings();
  }

  Future<void> write(PerformanceSettings settings) {
    final done = _queue.then((_) async {
      final file = await _file();
      final temporary = File('${file.path}.tmp');
      await temporary.writeAsString(jsonEncode(settings.toJson()), flush: true);
      await temporary.rename(file.path);
    });
    _queue = done.then<void>((_) {}, onError: (_) {});
    return done;
  }
}

/// The settings of the running app. Everything that needs them before the first screen
/// (whether to look at the device's photo library at all) waits for [ready].
class PerformanceSettingsHolder {
  PerformanceSettingsHolder(this._store);

  /// The holder of the running app. Tests put their own here.
  static PerformanceSettingsHolder instance = PerformanceSettingsHolder(PerformanceSettingsStore());

  final PerformanceSettingsStore _store;
  final ValueNotifier<PerformanceSettings> settings = ValueNotifier(const PerformanceSettings());
  Future<PerformanceSettings>? _loading;

  /// The stored settings, read once.
  Future<PerformanceSettings> get ready => _loading ??= _store.read().then((stored) => settings.value = stored);

  /// The settings when they are needed at once: the defaults until [ready] has completed.
  PerformanceSettings get now => settings.value;

  Future<void> update(PerformanceSettings Function(PerformanceSettings current) change) async {
    final next = change(await ready);
    if (next == settings.value) {
      return;
    }
    settings.value = next;
    await _store.write(next);
  }
}

/// Whether the device only shows the library, as stored. For code that runs outside the
/// interface (a background run reads the file itself).
Future<bool> skylabBrowseOnly() async {
  final holder = PerformanceSettingsHolder.instance;
  await holder.ready;
  return holder.now.browseOnly;
}
