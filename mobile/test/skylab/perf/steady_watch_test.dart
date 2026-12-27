// SL-006 – a watched query that a database which keeps changing cannot starve.

// The controllers here stand for a database or a network; they end with the test.
// ignore_for_file: close_sinks

import 'dart:async';

import 'package:fake_async/fake_async.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/perf/perf_log.dart';
import 'package:immich_mobile/skylab/perf/steady_watch.dart';

void main() {
  setUp(() => PerfLog.instance = PerfLog());

  group('steadyStream', () {
    test('reads once when somebody listens, and not before', () {
      fakeAsync((async) {
        var runs = 0;
        final changes = StreamController<void>.broadcast();
        final stream = steadyStream(changes: changes.stream, elapsed: () => async.elapsed, fetch: () async => ++runs);
        async.elapse(const Duration(seconds: 5));
        expect(runs, 0);

        final seen = <int>[];
        final subscription = stream.listen(seen.add);
        async.flushMicrotasks();
        expect(seen, [1]);
        async.elapse(const Duration(seconds: 5));
        expect(seen, [1], reason: 'nothing changed');
        unawaited(subscription.cancel());
      });
    });

    test('a database that changes all the time: every query that starts also finishes', () {
      fakeAsync((async) {
        // The query takes 400 ms; a commit comes every 50 ms for a minute. drift's watch()
        // would start the query 1,200 times and show nothing until the minute is over.
        var started = 0;
        final changes = StreamController<void>.broadcast();
        final stream = steadyStream(
          changes: changes.stream,
          elapsed: () => async.elapsed,
          fetch: () async {
            final run = ++started;
            await Future<void>.delayed(const Duration(milliseconds: 400));
            return run;
          },
        );
        final seen = <(int, Duration)>[];
        final subscription = stream.listen((value) => seen.add((value, async.elapsed)));
        final writer = Timer.periodic(const Duration(milliseconds: 50), (_) => changes.add(null));
        async.elapse(const Duration(seconds: 60));
        writer.cancel();
        async.elapse(const Duration(seconds: 5));

        expect(seen.map((entry) => entry.$1), List.generate(started, (index) => index + 1), reason: 'none abandoned');
        expect(
          seen.first.$2,
          const Duration(milliseconds: 400),
          reason: 'the first result does not wait for the writing to stop',
        );
        // 400 ms of work, then 800 ms of rest: about fifty runs in a minute, not 1,200.
        expect(started, inInclusiveRange(40, 56));
        // And what is shown last is read after the last change.
        expect(seen.last.$2, greaterThan(const Duration(seconds: 60)));
        unawaited(subscription.cancel());
      });
    });

    test('many changes during one run mean one more run', () {
      fakeAsync((async) {
        var runs = 0;
        final changes = StreamController<void>.broadcast();
        final gate = <Completer<void>>[];
        final stream = steadyStream(
          changes: changes.stream,
          elapsed: () => async.elapsed,
          fetch: () {
            runs++;
            gate.add(Completer<void>());
            return gate.last.future.then((_) => runs);
          },
        );
        final seen = <int>[];
        final subscription = stream.listen(seen.add);
        async.flushMicrotasks();
        for (var i = 0; i < 100; i++) {
          changes.add(null);
        }
        async.flushMicrotasks();
        expect(runs, 1, reason: 'one at a time');
        gate.last.complete();
        async.elapse(const Duration(seconds: 2));
        expect(runs, 2);
        gate.last.complete();
        async.elapse(const Duration(seconds: 10));
        expect(runs, 2, reason: 'a hundred changes, one more run');
        expect(seen, [1, 2]);
        unawaited(subscription.cancel());
      });
    });

    test('a single change with nothing under way is read at once', () {
      fakeAsync((async) {
        var runs = 0;
        final changes = StreamController<void>.broadcast();
        final stream = steadyStream(changes: changes.stream, elapsed: () => async.elapsed, fetch: () async => ++runs);
        final seen = <int>[];
        final subscription = stream.listen(seen.add);
        async.elapse(const Duration(seconds: 3));
        changes.add(null);
        async.flushMicrotasks();
        expect(seen, [1, 2], reason: 'a favourite set by hand shows without a wait');
        unawaited(subscription.cancel());
      });
    });

    test('a slow query rests for twice its own time before it runs again', () {
      fakeAsync((async) {
        final starts = <Duration>[];
        final changes = StreamController<void>.broadcast();
        final stream = steadyStream(
          changes: changes.stream,
          elapsed: () => async.elapsed,
          fetch: () async {
            starts.add(async.elapsed);
            await Future<void>.delayed(const Duration(seconds: 2));
            return 0;
          },
        );
        final subscription = stream.listen((_) {});
        final writer = Timer.periodic(const Duration(milliseconds: 100), (_) => changes.add(null));
        async.elapse(const Duration(seconds: 20));
        writer.cancel();
        expect(starts.take(3), const [Duration.zero, Duration(seconds: 6), Duration(seconds: 12)]);
        unawaited(subscription.cancel());
        async.elapse(const Duration(seconds: 10));
      });
    });

    test('an error is passed on, and the next change reads again', () {
      fakeAsync((async) {
        var runs = 0;
        final changes = StreamController<void>.broadcast();
        final stream = steadyStream<int>(
          changes: changes.stream,
          elapsed: () => async.elapsed,
          fetch: () async => ++runs == 1 ? throw StateError('database is busy') : runs,
        );
        final seen = <Object>[];
        final subscription = stream.listen(seen.add, onError: (Object error) => seen.add('error'));
        async.flushMicrotasks();
        changes.add(null);
        async.elapse(const Duration(seconds: 1));
        expect(seen, ['error', 2]);
        unawaited(subscription.cancel());
      });
    });

    test('nothing runs after the listener has left', () {
      fakeAsync((async) {
        var runs = 0;
        final changes = StreamController<void>.broadcast();
        final stream = steadyStream(
          changes: changes.stream,
          elapsed: () => async.elapsed,
          fetch: () async {
            runs++;
            await Future<void>.delayed(const Duration(milliseconds: 500));
            return runs;
          },
        );
        final seen = <int>[];
        final subscription = stream.listen(seen.add);
        async.elapse(const Duration(milliseconds: 100));
        changes.add(null);
        unawaited(subscription.cancel());
        async.elapse(const Duration(seconds: 30));
        changes.add(null);
        async.elapse(const Duration(seconds: 30));
        expect(runs, 1);
        expect(seen, isEmpty);
        expect(changes.hasListener, isFalse);
      });
    });

    test('the time of every run is noted under the name of the query', () {
      fakeAsync((async) {
        final changes = StreamController<void>.broadcast();
        final stream = steadyStream(
          changes: changes.stream,
          elapsed: () => async.elapsed,
          name: 'timeline.buckets',
          fetch: () => Future<int>.delayed(const Duration(milliseconds: 700), () => 1),
        );
        final subscription = stream.listen((_) {});
        async.elapse(const Duration(seconds: 1));
        final timing = PerfLog.instance.timings['timeline.buckets']!;
        expect(timing.count, 1);
        expect(timing.worstMicros, 700000);
        expect(timing.slow, 1, reason: 'longer than a quarter of a second');
        unawaited(subscription.cancel());
      });
    });
  });

  group('shareLatest', () {
    test('two listeners, one run of the source; a late listener gets the latest at once', () async {
      var started = 0;
      var cancelled = 0;
      late StreamController<int> source;
      final shared = shareLatest<int>(() {
        started++;
        source = StreamController<int>(onCancel: () => cancelled++);
        return source.stream;
      });

      final first = <int>[];
      final firstSubscription = shared().listen(first.add);
      await pumpEventQueue();
      source.add(1);
      await pumpEventQueue();

      final second = <int>[];
      final secondSubscription = shared().listen(second.add);
      await pumpEventQueue();
      expect(second, [1]);
      source.add(2);
      await pumpEventQueue();
      expect(first, [1, 2]);
      expect(second, [1, 2]);
      expect(started, 1);

      await firstSubscription.cancel();
      expect(cancelled, 0, reason: 'somebody still listens');
      await secondSubscription.cancel();
      expect(cancelled, 1);

      // Later the database is asked again: no value of before.
      final third = <int>[];
      final thirdSubscription = shared().listen(third.add);
      await pumpEventQueue();
      expect(third, isEmpty);
      expect(started, 2);
      source.add(7);
      await pumpEventQueue();
      expect(third, [7]);
      await thirdSubscription.cancel();
    });

    test('an error reaches every listener', () async {
      late StreamController<int> source;
      final shared = shareLatest<int>(() => (source = StreamController<int>()).stream);
      final errors = <Object>[];
      final a = shared().listen((_) {}, onError: errors.add);
      final b = shared().listen((_) {}, onError: errors.add);
      await pumpEventQueue();
      source.addError(StateError('x'));
      await pumpEventQueue();
      expect(errors, hasLength(2));
      await a.cancel();
      await b.cancel();
    });
  });
}
