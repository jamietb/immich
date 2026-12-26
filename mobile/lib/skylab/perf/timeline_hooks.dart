// SL-006 – what the fork puts into upstream's timeline code (see `SKYLAB(SL-006)` there).

import 'package:drift/drift.dart';
import 'package:immich_mobile/data/db/main/database.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/skylab/perf/perf_log.dart';
import 'package:immich_mobile/skylab/perf/perf_switches.dart';
import 'package:immich_mobile/skylab/perf/steady_watch.dart';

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

final _bucketDates = <String, DateTime>{};

/// The date of a bucket ("2024-05-17" or "2024-05"), parsed once. Upstream builds a date
/// format and parses with it for every bucket of every reload of every timeline: several
/// thousand times per reload in a large library, on the thread that draws.
DateTime skylabBucketDate(String text, DateTime Function() parse) {
  if (!PerfSwitches.bucketDateCache) {
    return parse();
  }
  final known = _bucketDates[text];
  if (known != null) {
    return known;
  }
  if (_bucketDates.length >= 50000) {
    _bucketDates.clear();
  }
  return _bucketDates[text] = parse();
}

/// [source], with the time of every page it loads noted for the diagnostics.
TimelineAssetSource skylabTimedAssets(TimelineAssetSource source, TimelineOrigin origin) {
  final name = origin == TimelineOrigin.main ? 'timeline.page' : 'timeline.page.other';
  return (int index, int count) => PerfLog.instance.measure<List<BaseAsset>>(name, () => source(index, count));
}
