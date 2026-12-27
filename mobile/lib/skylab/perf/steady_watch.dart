// SL-006 – a watched query for a database that does not stop changing.
//
// drift's own `watch()` answers a change of a table it reads by throwing away the query that
// is under way and starting it again. A first sync of a large library commits a batch every
// fraction of a second for minutes, and so do hashing and the sync of the device's own
// photographs: a query that takes longer than the gap between two commits is then restarted
// before it ever finishes, and whatever waits for it (the timeline) shows nothing until the
// writing stops. Each restart also leaves the abandoned statement running on a reader.
//
// The stream here never abandons a query. It runs one at a time; a change during a run means
// one more run afterwards, however many changes there were; and it leaves the database alone
// for a while between two runs, the longer the slower the query is. What it emits is at most
// one commit behind, and is followed by the next result as soon as that is read.

import 'dart:async';

import 'package:drift/drift.dart';
import 'package:flutter/foundation.dart' show visibleForTesting;
import 'package:immich_mobile/skylab/perf/perf_log.dart';

/// At least this long between the start of two runs of one query.
const kSteadyMinInterval = Duration(milliseconds: 300);

/// A run is followed by a rest of this many times its own duration: a query that takes two
/// seconds on an old device runs at most every six, not back to back.
const kSteadyRestFactor = 2;

/// Runs [fetch] now and again after each of [changes], as described at the top of this file.
///
/// The stream is for one listener (see [shareLatest] for more). Nothing runs while nobody
/// listens. An error of a run is passed on and the next change tries again.
Stream<T> steadyStream<T>({
  required Stream<void> changes,
  required Future<T> Function() fetch,
  String? name,
  Duration minInterval = kSteadyMinInterval,
  int restFactor = kSteadyRestFactor,
  @visibleForTesting Duration Function()? elapsed,
}) {
  // Never closed: like a watched query, it ends when its listener leaves.
  // ignore: close_sinks
  late final StreamController<T> controller;
  StreamSubscription<void>? subscription;
  Timer? timer;
  var running = false;
  var dirty = false;
  var closed = false;
  var notBefore = Duration.zero;
  final watch = Stopwatch()..start();
  final now = elapsed ?? () => watch.elapsed;

  late final void Function() schedule;

  Future<void> run() async {
    running = true;
    dirty = false;
    final started = now();
    try {
      final data = await fetch();
      if (!closed) {
        controller.add(data);
      }
    } on Object catch (error, stack) {
      if (!closed) {
        controller.addError(error, stack);
      }
    } finally {
      final took = now() - started;
      if (name != null) {
        PerfLog.instance.time(name, took);
      }
      final rest = took * restFactor;
      notBefore = started + (rest > minInterval ? took + rest : minInterval);
      running = false;
      if (dirty && !closed) {
        schedule();
      }
    }
  }

  schedule = () {
    if (closed || running || timer != null) {
      return;
    }
    final wait = notBefore - now();
    if (wait <= Duration.zero) {
      unawaited(run());
    } else {
      timer = Timer(wait, () {
        timer = null;
        if (!closed && !running) {
          unawaited(run());
        }
      });
    }
  };

  controller = StreamController<T>(
    onListen: () {
      subscription = changes.listen((_) {
        if (running) {
          dirty = true;
        } else {
          dirty = true;
          schedule();
        }
      });
      unawaited(run());
    },
    onCancel: () {
      closed = true;
      timer?.cancel();
      timer = null;
      return subscription?.cancel();
    },
  );
  return controller.stream;
}

extension SteadySelectable<T> on Selectable<T> {
  /// Like `watch()`, for a query whose tables a sync writes to all the time: see the top of
  /// this file. [tables] are the tables the query reads.
  Stream<List<T>> steady(GeneratedDatabase db, {required Iterable<TableInfo> tables, String? name}) =>
      steadyStream(changes: db.tableUpdates(TableUpdateQuery.onAllTables(tables)), fetch: get, name: name);
}

/// Turns [source], a function that starts a new stream at every call, into one whose calls
/// all share one run of it. A listener that comes later gets the latest value first.
///
/// Nothing is delivered while a listener is still in its call to `listen`: a value handed
/// over inside that call re-enters whoever is listening (a timeline that listens while it
/// builds never finished building).
///
/// A timeline asks for its buckets twice (the service that loads the assets and the layout):
/// two streams would be two queries for one answer.
Stream<T> Function() shareLatest<T>(Stream<T> Function() source) {
  final listeners = <MultiStreamController<T>>{};
  // Cancelled when the last listener leaves.
  // ignore: cancel_subscriptions
  StreamSubscription<T>? subscription;
  var hasLatest = false;
  late T latest;

  return () => Stream<T>.multi((listener) {
    if (hasLatest) {
      listener.add(latest);
    }
    listeners.add(listener);
    subscription ??= source().listen(
      (value) {
        hasLatest = true;
        latest = value;
        for (final each in [...listeners]) {
          each.add(value);
        }
      },
      onError: (Object error, StackTrace stack) {
        for (final each in [...listeners]) {
          each.addError(error, stack);
        }
      },
      onDone: () {
        for (final each in [...listeners]) {
          unawaited(each.close());
        }
        listeners.clear();
        subscription = null;
      },
    );
    listener.onCancel = () {
      listeners.remove(listener);
      if (listeners.isEmpty) {
        final ending = subscription;
        subscription = null;
        // What comes next starts from the database again, not from a value of before.
        hasLatest = false;
        return ending?.cancel();
      }
      return null;
    };
  });
}
