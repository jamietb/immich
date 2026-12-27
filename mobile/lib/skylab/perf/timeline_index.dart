// SL-006 – one index of the fork's own, for the query every timeline waits on.
//
// The timeline's buckets ("how many assets on each day") are read at every start and after
// every change of the library. Upstream's index finds the rows of an owner by day, but the
// query also needs each row's stack, which is not in that index: SQLite goes to the table
// for every asset of the library. On the app's own database of the 150,000-asset test library
// the query takes 0.27 s on a Mac; with an index that also holds the stack it takes 0.03 s
// (creating it took 0.3 s once, and the database grew by 6 %).
//
// The index is made if it is missing, after the database is open, on every start: it is not
// part of upstream's schema or of its migrations. A migration of upstream's that rebuilds the
// table takes the index with it, and the next start makes it again. Should upstream ever
// rename one of its columns the statement fails, that is noted, and the queries are as fast
// as upstream's own.

import 'dart:async';

import 'package:drift/drift.dart';
import 'package:immich_mobile/skylab/perf/perf_log.dart';
import 'package:immich_mobile/skylab/perf/perf_switches.dart';
import 'package:logging/logging.dart';

const kTimelineIndex = 'skylab_idx_remote_asset_timeline';

/// Owner, visibility and deletion as upstream's `idx_remote_asset_group` has them (so that the
/// same rows are found the same way), then the day, then the stack: everything the bucket
/// query reads of an asset.
const kTimelineIndexStatement =
    'CREATE INDEX IF NOT EXISTS $kTimelineIndex '
    'ON remote_asset_entity (owner_id, visibility, deleted_at, group_date DESC, stack_id)';

Future<void>? _ensured;

/// Makes the index if it is not there. Once per start; never throws.
Future<void> ensureTimelineIndex(GeneratedDatabase db) => _ensured ??= _ensure(db);

/// For tests, which open more than one database in a run.
void forgetTimelineIndex() => _ensured = null;

Future<void> _ensure(GeneratedDatabase db) async {
  if (!PerfSwitches.timelineIndex) {
    return;
  }
  final watch = Stopwatch()..start();
  try {
    await db.customStatement(kTimelineIndexStatement);
    PerfLog.instance.time('db.timeline_index', watch.elapsed);
  } on Object catch (error, stack) {
    PerfLog.instance.event('db.timeline_index_failed');
    Logger('SkylabTimelineIndex').warning('The timeline index could not be made', error, stack);
  }
}
