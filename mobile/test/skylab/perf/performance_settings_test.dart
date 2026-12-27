// SL-006 – the performance settings: what is stored, and the numbers they turn into.

import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/perf/performance_settings.dart';

void main() {
  const mb = 1024 * 1024;

  group('stored settings', () {
    test('there and back', () {
      const settings = PerformanceSettings(
        profile: PerformanceProfile.memoryEfficient,
        browseOnly: true,
        diskCacheMb: 4096,
        prefetch: ThumbnailPrefetch.near,
        adaptiveThumbnails: false,
      );
      expect(PerformanceSettings.fromJson(jsonDecode(jsonEncode(settings.toJson()))), settings);
    });

    test('what is not understood is the default: a damaged file never turns Browse-only on', () {
      for (final damaged in [
        null,
        'x',
        7,
        <String, Object?>{},
        {'browseOnly': 'yes'},
        {'profile': 'turbo', 'diskCacheMb': 77},
      ]) {
        final settings = PerformanceSettings.fromJson(damaged);
        expect(settings.browseOnly, isFalse);
        expect(settings.profile, PerformanceProfile.automatic);
        expect(settings.diskCacheMb, isNull);
        expect(settings.adaptiveThumbnails, isTrue);
      }
    });

    test('the names of the choices are what later builds read', () {
      expect(PerformanceProfile.values.map((value) => value.name), ['automatic', 'memoryEfficient', 'highPerformance']);
      expect(ThumbnailPrefetch.values.map((value) => value.name), ['automatic', 'off', 'near', 'far']);
    });

    test('a file as release 4.0.1-004 wrote it', () {
      final settings = PerformanceSettings.fromJson(
        jsonDecode(
          '{"version":1,"profile":"highPerformance","browseOnly":true,"diskCacheMb":2048,"prefetch":"far","adaptiveThumbnails":true}',
        ),
      );
      expect(settings.profile, PerformanceProfile.highPerformance);
      expect(settings.browseOnly, isTrue);
      expect(settings.diskCacheMb, 2048);
      expect(settings.prefetch, ThumbnailPrefetch.far);
    });

    test('kept in a file of their own; the holder reads it once and writes every change', () async {
      final directory = await Directory.systemTemp.createTemp('skylab_perf');
      addTearDown(() => directory.delete(recursive: true));
      final holder = PerformanceSettingsHolder(PerformanceSettingsStore(() async => directory));
      expect(holder.now.browseOnly, isFalse);
      expect((await holder.ready).browseOnly, isFalse);

      await holder.update((current) => current.copyWith(browseOnly: true, diskCacheMb: () => 1024));
      expect(holder.now.browseOnly, isTrue);
      final file = File('${directory.path}/skylab/performance.json');
      expect(jsonDecode(file.readAsStringSync()), containsPair('browseOnly', true));

      final again = PerformanceSettingsHolder(PerformanceSettingsStore(() async => directory));
      expect((await again.ready).browseOnly, isTrue);
      expect(again.now.diskCacheMb, 1024);

      await again.update((current) => current.copyWith(diskCacheMb: () => null));
      expect(again.now.diskCacheMb, isNull);
      expect(again.now.browseOnly, isTrue, reason: 'only what was changed changes');
    });
  });

  group('the numbers the settings turn into', () {
    const small = DeviceRoom(memoryLimitMb: 1400, freeStorageMb: 6000);
    const large = DeviceRoom(memoryLimitMb: 5000, freeStorageMb: 200000);

    test('automatic follows the device', () {
      final onSmall = PerformanceBudget.of(const PerformanceSettings(), small);
      final onLarge = PerformanceBudget.of(const PerformanceSettings(), large);
      expect(onSmall.imageCacheBytes, 64 * mb);
      expect(onLarge.imageCacheBytes, 128 * mb);
      expect(
        PerformanceBudget.of(const PerformanceSettings(), const DeviceRoom(memoryLimitMb: 3000)).imageCacheBytes,
        100 * mb,
      );
      expect(onSmall.diskCacheMb, 1024, reason: 'a tenth of what is free, at least 1 GB');
      expect(onLarge.diskCacheMb, 4096);
      expect(onSmall.thumbnailRequests, 16);
      expect(onSmall.prefetchScreens, isNull, reason: 'the timeline works it out from its tiles');
      expect(onSmall.thumbnailScale, 1.0);
    });

    test('a device that does not say what it allows gets a middle value', () {
      final budget = PerformanceBudget.of(const PerformanceSettings(), const DeviceRoom());
      expect(budget.imageCacheBytes, 96 * mb);
      expect(budget.diskCacheMb, 2048);
    });

    test('the profiles differ in everything they govern', () {
      final efficient = PerformanceBudget.of(
        const PerformanceSettings(profile: PerformanceProfile.memoryEfficient),
        large,
      );
      final automatic = PerformanceBudget.of(const PerformanceSettings(), large);
      final high = PerformanceBudget.of(const PerformanceSettings(profile: PerformanceProfile.highPerformance), large);
      expect(efficient.imageCacheBytes, lessThan(automatic.imageCacheBytes));
      expect(automatic.imageCacheBytes, lessThan(high.imageCacheBytes));
      expect(efficient.thumbnailRequests, 8);
      expect(high.thumbnailRequests, 32);
      expect(efficient.prefetchScreens, 0.5);
      expect(high.prefetchScreens, 2.0);
      expect(efficient.thumbnailScale, 0.75);
      expect(high.thumbnailScale, 1.0);
      expect(efficient.diskCacheMb, lessThan(high.diskCacheMb));
    });

    test('what is set by hand wins over the profile', () {
      final budget = PerformanceBudget.of(
        const PerformanceSettings(
          profile: PerformanceProfile.highPerformance,
          diskCacheMb: 512,
          prefetch: ThumbnailPrefetch.off,
        ),
        large,
      );
      expect(budget.diskCacheMb, 512);
      expect(budget.prefetchScreens, 0.25);
      final fixed = PerformanceBudget.of(
        const PerformanceSettings(profile: PerformanceProfile.memoryEfficient, adaptiveThumbnails: false),
        small,
      );
      expect(fixed.thumbnailScale, 1.0, reason: 'thumbnails stay sharp when the person says so');
    });

    test('after a memory warning: half the image memory, smaller thumbnails, no more than one screen ahead', () {
      final before = PerformanceBudget.of(const PerformanceSettings(prefetch: ThumbnailPrefetch.far), large);
      final short = PerformanceBudget.of(
        const PerformanceSettings(prefetch: ThumbnailPrefetch.far),
        large,
        memoryShort: true,
      );
      expect(short.imageCacheBytes, before.imageCacheBytes ~/ 2);
      expect(short.thumbnailScale, 0.75);
      expect(short.prefetchScreens, 1.0);
      expect(short.diskCacheMb, before.diskCacheMb, reason: 'the disk is not what is short');
    });
  });
}
