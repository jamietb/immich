// SL-006 – the performance settings and the sync's state for widgets.

import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/providers/background_sync.provider.dart';
import 'package:immich_mobile/skylab/perf/performance_settings.dart';
import 'package:immich_mobile/skylab/perf/sync_manager.dart';

/// The settings as they are now; the stored ones once they are read.
final skylabPerformanceSettingsProvider = NotifierProvider<PerformanceSettingsNotifier, PerformanceSettings>(
  PerformanceSettingsNotifier.new,
);

class PerformanceSettingsNotifier extends Notifier<PerformanceSettings> {
  @override
  PerformanceSettings build() {
    final holder = PerformanceSettingsHolder.instance;
    void changed() => state = holder.now;
    holder.settings.addListener(changed);
    ref.onDispose(() => holder.settings.removeListener(changed));
    // The file is read once; until then these are the defaults.
    holder.ready.ignore();
    return holder.now;
  }

  Future<void> change(PerformanceSettings Function(PerformanceSettings current) change) =>
      PerformanceSettingsHolder.instance.update(change);
}

/// Whether the device only shows the library. A timeline built on it is built again when
/// the mode changes.
final skylabBrowseOnlyProvider = Provider<bool>(
  (ref) => ref.watch(skylabPerformanceSettingsProvider.select((settings) => settings.browseOnly)),
);

/// What the sync with the server is doing. Null where the app's own sync manager is not the
/// fork's (tests that put their own in).
final skylabSyncHealthProvider = NotifierProvider<SyncHealthNotifier, SyncHealth?>(SyncHealthNotifier.new);

class SyncHealthNotifier extends Notifier<SyncHealth?> {
  @override
  SyncHealth? build() {
    final manager = ref.watch(backgroundSyncProvider);
    if (manager is! SkylabSyncManager) {
      return null;
    }
    void changed() => state = manager.health.value;
    manager.health.addListener(changed);
    ref.onDispose(() => manager.health.removeListener(changed));
    return manager.health.value;
  }
}
