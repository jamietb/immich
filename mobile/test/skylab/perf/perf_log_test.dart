// SL-006 – the record behind the diagnostics page: bounded, and unable to hold anything of a library.

import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/perf/perf_log.dart';

void main() {
  test('a name is a fixed word of the code', () {
    expect(PerfLog.isName('timeline.buckets'), isTrue);
    expect(PerfLog.isName('sync.remote.first_2'), isTrue);
    for (final not in ['', 'IMG_0001.jpg', 'http://server', 'a b', 'Über', 'x' * 65, '1st', 'a/b', 'a@b.c', 'a-b']) {
      expect(PerfLog.isName(not), isFalse, reason: not);
    }
  });

  test('what is not a name is not kept (and fails in a debug build)', () {
    final log = PerfLog();
    expect(() => log.event('Holiday in Wales 2024.jpg'), throwsA(isA<AssertionError>()));
    expect(() => log.count('https://photos.example'), throwsA(isA<AssertionError>()));
    expect(log.events, isEmpty);
    expect(log.counters, isEmpty);
  });

  test('keeps the most recent events and says how many it dropped', () {
    final log = PerfLog(capacity: 5);
    for (var i = 0; i < 12; i++) {
      log.event('sync.batch', i);
    }
    expect(log.events.map((event) => event.value), [7, 8, 9, 10, 11]);
    expect(log.dropped, 7);
  });

  test('times add up per name; a slow one is an event', () {
    final log = PerfLog();
    log.time('timeline.page', const Duration(milliseconds: 40));
    log.time('timeline.page', const Duration(milliseconds: 60));
    log.time('timeline.page', const Duration(milliseconds: 500));
    final timing = log.timings['timeline.page']!;
    expect(timing.count, 3);
    expect(timing.averageMs, closeTo(200, 0.01));
    expect(timing.worstMicros, 500000);
    expect(timing.lastMicros, 500000);
    expect(timing.slow, 1);
    expect(log.events.single.name, 'slow.timeline.page');
    expect(log.events.single.value, 500);
  });

  test('measure notes the time also when the work fails', () async {
    final log = PerfLog();
    await expectLater(log.measure<int>('db.query', () async => throw StateError('no')), throwsStateError);
    expect(await log.measure('db.query', () async => 3), 3);
    expect(log.timings['db.query']!.count, 2);
  });

  test('a mark is the first time only', () {
    final log = PerfLog();
    expect(log.mark('timeline.shown'), isTrue);
    final at = log.marks['timeline.shown'];
    expect(log.mark('timeline.shown'), isFalse);
    expect(log.marks['timeline.shown'], at);
    expect(log.events.where((event) => event.name == 'first.timeline.shown'), hasLength(1));
  });

  test('a gauge keeps the highest value', () {
    final log = PerfLog();
    log.gauge('memory.footprint_mb', 300);
    log.gauge('memory.footprint_mb', 900);
    log.gauge('memory.footprint_mb', 450);
    expect(log.gauges['memory.footprint_mb']!.now, 450);
    expect(log.gauges['memory.footprint_mb']!.peak, 900);
  });

  test('as JSON: names and numbers, and an event survives the way there and back', () {
    final log = PerfLog()
      ..event('sync.remote.started')
      ..count('thumbnail.hit', 3)
      ..gauge('memory.footprint_mb', 512)
      ..time('timeline.buckets', const Duration(milliseconds: 120))
      ..mark('timeline.shown');
    final json = jsonDecode(jsonEncode(log.toJson())) as Map<String, dynamic>;
    expect(json['counters'], {'thumbnail.hit': 3});
    expect(json['gauges']['memory.footprint_mb'], {'now': 512, 'peak': 512});
    expect(json['timings']['timeline.buckets']['count'], 1);
    final events = (json['events'] as List).map(PerfEvent.fromJson).toList();
    expect(events.map((event) => event!.name), ['sync.remote.started', 'first.timeline.shown']);
    // Every string in it is a name.
    void check(Object? value) {
      if (value is Map) {
        for (final entry in value.entries) {
          expect(
            PerfLog.isName(entry.key as String) ||
                const {'uptimeMs', 'eventsDropped', 'averageMs', 'worstMs', 'lastMs'}.contains(entry.key),
            isTrue,
            reason: '${entry.key}',
          );
          check(entry.value);
        }
      } else if (value is List) {
        value.forEach(check);
      } else if (value is String) {
        expect(PerfLog.isName(value), isTrue, reason: value);
      }
    }

    check(json);
  });

  test('an event read from a file is refused when its name is not one', () {
    expect(PerfEvent.fromJson({'at': 1, 'name': 'IMG_0001.HEIC'}), isNull);
    expect(PerfEvent.fromJson({'at': 'x', 'name': 'ok'}), isNull);
    expect(PerfEvent.fromJson({'at': 1, 'name': 'ok', 'value': 'text'})!.value, isNull);
  });
}
