// SL-006 – what the fork puts into upstream's timeline code (see `SKYLAB(SL-006)` there).

import 'package:drift/drift.dart';
import 'package:immich_mobile/data/db/main/database.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/skylab/perf/perf_log.dart';
import 'package:immich_mobile/skylab/perf/perf_switches.dart';
import 'package:immich_mobile/skylab/perf/steady_watch.dart';

export 'package:immich_mobile/skylab/perf/bucket_date.dart' show skylabBucketDate;
export 'package:immich_mobile/skylab/perf/timeline_window.dart' show skylabWindowedTimeline;

extension SkylabWatch<T> on Selectable<T> {
  /// `watch()` for a query whose tables a sync writes to all the time (`steady_watch.dart`).
  Stream<List<T>> skylabWatch(GeneratedDatabase db, {required Iterable<TableInfo> tables, String? name}) =>
      PerfSwitches.steadyBuckets ? steady(db, tables: tables, name: name) : watch();
}

/// The tables the main timeline's buckets are read from (`mergedBucket` in
/// `data/db/main/query/merged_asset.drift`): a change of one of them reads the buckets again.
List<TableInfo> skylabMainTimelineTables(Drift db) => [
  db.remoteAssetEntity,
  db.stackEntity,
  db.localAssetEntity,
  db.localAlbumAssetEntity,
  db.localAlbumEntity,
];

/// [source], with the time of every page it loads noted for the diagnostics.
TimelineAssetSource skylabTimedAssets(TimelineAssetSource source, TimelineOrigin origin) {
  final name = origin == TimelineOrigin.main ? 'timeline.page' : 'timeline.page.other';
  return (int index, int count) async {
    final page = await PerfLog.instance.measure<List<BaseAsset>>(name, () => source(index, count));
    if (origin == TimelineOrigin.main) {
      PerfLog.instance.mark('timeline.page');
    }
    return page;
  };
}
