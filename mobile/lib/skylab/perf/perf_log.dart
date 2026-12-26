// SL-006 – what the app did and how long it took: the record behind the diagnostics page.
//
// It holds numbers under names that are written in the code. It never holds a server address,
// an account, a file, album or person name, an asset ID or a message text: there is no way to
// put one in. A name is a fixed word like `timeline.buckets`; what comes with it is a number.
// Everything is bounded: a fixed number of recent events, one line of totals per name.

import 'dart:collection';

/// One thing that happened, [at] milliseconds after the app started.
class PerfEvent {
  const PerfEvent(this.at, this.name, [this.value]);

  final int at;
  final String name;

  /// What the name says it is: mostly milliseconds, sometimes a count or megabytes.
  final num? value;

  Map<String, Object?> toJson() => {'at': at, 'name': name, 'value': ?value};

  static PerfEvent? fromJson(Object? json) {
    if (json is! Map || json['at'] is! int || json['name'] is! String || !PerfLog.isName(json['name'] as String)) {
      return null;
    }
    final value = json['value'];
    return PerfEvent(json['at'] as int, json['name'] as String, value is num ? value : null);
  }
}

/// How long one kind of operation took, over all its runs since the app started.
class PerfTiming {
  int count = 0;
  int slow = 0;
  int totalMicros = 0;
  int worstMicros = 0;
  int lastMicros = 0;

  double get averageMs => count == 0 ? 0 : totalMicros / count / 1000;

  Map<String, Object?> toJson() => {
    'count': count,
    'slow': slow,
    'averageMs': double.parse(averageMs.toStringAsFixed(1)),
    'worstMs': (worstMicros / 1000).round(),
    'lastMs': (lastMicros / 1000).round(),
  };
}

/// A value that goes up and down; the highest it has been is kept.
class PerfGauge {
  num now = 0;
  num peak = 0;

  Map<String, Object?> toJson() => {'now': now, 'peak': peak};
}

class PerfLog {
  PerfLog({this.capacity = 240, this.slow = const Duration(milliseconds: 250)});

  /// The record of the running app. Tests put their own here.
  static PerfLog instance = PerfLog();

  static final _name = RegExp(r'^[a-z][a-z0-9_.]{0,63}$');

  /// A name is a short fixed word of the code, never something read from a library.
  static bool isName(String name) => _name.hasMatch(name);

  /// The number of recent events kept.
  final int capacity;

  /// An operation that takes this long or longer is counted as slow and noted as an event.
  final Duration slow;

  final _clock = Stopwatch()..start();
  final _events = ListQueue<PerfEvent>();
  final _timings = SplayTreeMap<String, PerfTiming>();
  final _counters = SplayTreeMap<String, int>();
  final _gauges = SplayTreeMap<String, PerfGauge>();
  final _marks = SplayTreeMap<String, int>();
  var _dropped = 0;

  /// Milliseconds since the app started (since this record was made).
  int get uptimeMs => _clock.elapsedMilliseconds;

  List<PerfEvent> get events => List.unmodifiable(_events);
  Map<String, PerfTiming> get timings => UnmodifiableMapView(_timings);
  Map<String, int> get counters => UnmodifiableMapView(_counters);
  Map<String, PerfGauge> get gauges => UnmodifiableMapView(_gauges);

  /// The first time each named thing happened, in milliseconds since the start.
  Map<String, int> get marks => UnmodifiableMapView(_marks);

  /// Events that were pushed out by newer ones.
  int get dropped => _dropped;

  void event(String name, [num? value]) {
    assert(isName(name), 'not a diagnostics name: $name');
    if (!isName(name)) {
      return;
    }
    _events.addLast(PerfEvent(uptimeMs, name, value));
    while (_events.length > capacity) {
      _events.removeFirst();
      _dropped++;
    }
  }

  /// Adds one run of [name] that took [took].
  void time(String name, Duration took) {
    assert(isName(name), 'not a diagnostics name: $name');
    if (!isName(name)) {
      return;
    }
    final timing = _timings.putIfAbsent(name, PerfTiming.new);
    final micros = took.inMicroseconds;
    timing
      ..count += 1
      ..totalMicros += micros
      ..lastMicros = micros;
    if (micros > timing.worstMicros) {
      timing.worstMicros = micros;
    }
    if (took >= slow) {
      timing.slow += 1;
      event('slow.$name', took.inMilliseconds);
    }
  }

  /// Runs [run] and adds how long it took under [name], also when it throws.
  Future<T> measure<T>(String name, Future<T> Function() run) async {
    final watch = Stopwatch()..start();
    try {
      return await run();
    } finally {
      time(name, watch.elapsed);
    }
  }

  void count(String name, [int by = 1]) {
    assert(isName(name), 'not a diagnostics name: $name');
    if (isName(name)) {
      _counters[name] = (_counters[name] ?? 0) + by;
    }
  }

  void gauge(String name, num value) {
    assert(isName(name), 'not a diagnostics name: $name');
    if (!isName(name)) {
      return;
    }
    final gauge = _gauges.putIfAbsent(name, PerfGauge.new)..now = value;
    if (value > gauge.peak) {
      gauge.peak = value;
    }
  }

  /// Notes the first time [name] happened; later calls change nothing. True the first time.
  bool mark(String name) {
    assert(isName(name), 'not a diagnostics name: $name');
    if (!isName(name) || _marks.containsKey(name)) {
      return false;
    }
    final at = uptimeMs;
    _marks[name] = at;
    event('first.$name', at);
    return true;
  }

  Map<String, Object?> toJson() => {
    'uptimeMs': uptimeMs,
    'marks': {..._marks},
    'counters': {..._counters},
    'gauges': {for (final entry in _gauges.entries) entry.key: entry.value.toJson()},
    'timings': {for (final entry in _timings.entries) entry.key: entry.value.toJson()},
    'events': [for (final event in _events) event.toJson()],
    'eventsDropped': _dropped,
  };
}
