// SL-007 – View in timeline: what makes a timeline on screen show one asset.
//
// Every timeline of the app is upstream's `Timeline` widget. Its state owns the scroll
// position and knows where a row lies; this file is the part of the fork that state holds
// (two lines in timeline.widget.dart). A request reaches it in one of two ways: a timeline
// that was opened for an asset finds the request in its provider scope, and a timeline that
// is already on screen is sent an event naming its service.
//
// The asset's position comes from locate_search.dart. The grid then jumps there (no
// scrolling through what lies between), with the asset's row in the middle of what is
// visible, and the tile is marked for a few seconds.

import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/rendering.dart';
import 'package:flutter/widgets.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/domain/utils/event_stream.dart';
import 'package:immich_mobile/presentation/widgets/timeline/timeline.state.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/skylab/locate/locate_highlight.dart';
import 'package:immich_mobile/skylab/locate/locate_model.dart';
import 'package:immich_mobile/skylab/locate/locate_search.dart';
import 'package:immich_mobile/skylab/perf/perf_log.dart';

/// One asset to be shown in one timeline.
class LocateRequest {
  LocateRequest({required this.key, required this.day, required this.createdAt});

  LocateRequest.of(LocateGo go) : this(key: go.key, day: go.day, createdAt: go.createdAt);

  final LocateKey key;
  final String day;
  final DateTime createdAt;

  final _done = Completer<LocateResult>();
  var _taken = false;

  /// How it ended. Completes once, whatever happens to the timeline.
  Future<LocateResult> get done => _done.future;

  /// Whether a timeline on screen took it up.
  bool get taken => _taken;

  /// No timeline took it up, and none shall any more.
  void abandon() {
    _taken = true;
    _finish(const LocateResult(LocateEnd.cancelled));
  }

  void _finish(LocateResult result) {
    if (!_done.isCompleted) {
      _done.complete(result);
    }
  }
}

/// Asks the timeline that shows [service], if one is on screen, to show an asset.
class LocateInTimelineEvent extends Event {
  final TimelineService service;
  final LocateRequest request;

  const LocateInTimelineEvent(this.service, this.request);
}

/// The asset a timeline was opened for. Null everywhere except below the page that sets it.
final skylabLocateRequestProvider = Provider<LocateRequest?>((ref) => null, dependencies: const []);

/// How long a timeline is given to know its days before the search is given up.
const kLocateBucketsTimeout = Duration(seconds: 20);

typedef LocateRow = ({double top, double bottom});

/// Held by the state of a `Timeline` widget.
class TimelineLocator {
  TimelineLocator({
    required this._ref,
    required this._mounted,
    required this._scroll,
    required this._rowOf,
    required this._list,
    required this._context,
  });

  final WidgetRef _ref;
  final bool Function() _mounted;
  final ScrollController Function() _scroll;

  /// Where the row of the asset at a position lies within the list of the timeline.
  final LocateRow? Function(int assetIndex) _rowOf;

  /// The list of the timeline, once it is laid out.
  final RenderSliver? Function() _list;
  final BuildContext Function() _context;

  StreamSubscription<LocateInTimelineEvent>? _events;
  final _running = <LocateRequest>{};
  final _waiting = <Completer<bool>>{};
  var _disposed = false;

  /// Called from `initState`.
  void attach() {
    _events = EventStream.shared.listen<LocateInTimelineEvent>((event) {
      if (!_disposed && _mounted() && identical(event.service, _ref.read(timelineServiceProvider))) {
        _take(event.request);
      }
    });
    final opened = _ref.read(skylabLocateRequestProvider);
    if (opened != null) {
      _take(opened);
    }
  }

  void dispose() {
    _disposed = true;
    unawaited(_events?.cancel());
    for (final wait in _waiting.toList()) {
      if (!wait.isCompleted) {
        wait.complete(false);
      }
    }
    for (final request in _running.toList()) {
      request._finish(const LocateResult(LocateEnd.cancelled));
    }
    _running.clear();
  }

  bool get _alive => !_disposed && _mounted();

  void _take(LocateRequest request) {
    if (request._taken) {
      return;
    }
    request._taken = true;
    _running.add(request);
    unawaited(_run(request));
  }

  Future<void> _run(LocateRequest request) async {
    final watch = Stopwatch()..start();
    var result = const LocateResult(LocateEnd.cancelled);
    try {
      if (!await _bucketsKnown()) {
        result = const LocateResult(LocateEnd.changed);
        return;
      }
      // A timeline that a sync is writing to can change between its buckets and a read.
      for (var attempt = 0; attempt < 4 && _alive; attempt++) {
        final service = _ref.read(timelineServiceProvider);
        final segments = _ref.read(timelineSegmentProvider).valueOrNull ?? const [];
        result = await findInTimeline(
          service: service,
          buckets: [for (final segment in segments) (bucket: segment.bucket, firstAssetIndex: segment.firstAssetIndex)],
          key: request.key,
          day: request.day,
          createdAt: request.createdAt,
          cancelled: () => !_alive,
        );
        if (result.end != LocateEnd.changed) {
          break;
        }
        await Future<void>.delayed(const Duration(milliseconds: 250));
      }
      if (!_alive) {
        result = LocateResult(LocateEnd.cancelled, reads: result.reads);
        return;
      }
      PerfLog.instance
        ..time('locate.find', watch.elapsed)
        ..count('locate.pages_read', result.reads);
      final index = result.index;
      final dayIndex = result.dayIndex;
      if (index != null) {
        if (await _jumpTo(index, centred: true)) {
          _ref.read(skylabLocateHighlightProvider.notifier).show(request.key, _ref.read(timelineServiceProvider));
          PerfLog.instance.event('locate.shown', watch.elapsedMilliseconds);
        }
      } else if (dayIndex != null) {
        // The day is there and the asset is not: the day is shown and nothing is marked.
        await _jumpTo(dayIndex, centred: false);
        PerfLog.instance.event('locate.day_only');
      } else {
        PerfLog.instance.event('locate.not_found');
      }
    } on Object {
      result = const LocateResult(LocateEnd.changed);
    } finally {
      _running.remove(request);
      request._finish(result);
    }
  }

  /// Waits until the timeline knows its days.
  Future<bool> _bucketsKnown() async {
    if (_ref.read(timelineSegmentProvider).hasValue) {
      return true;
    }
    final known = Completer<bool>();
    final subscription = _ref.listenManual(timelineSegmentProvider, (_, next) {
      if (next.hasValue && !known.isCompleted) {
        known.complete(true);
      }
    });
    final timeout = Timer(kLocateBucketsTimeout, () {
      if (!known.isCompleted) {
        known.complete(false);
      }
    });
    // A timeline that goes away ends the wait (see dispose).
    _waiting.add(known);
    try {
      return await known.future;
    } finally {
      _waiting.remove(known);
      timeout.cancel();
      subscription.close();
    }
  }

  /// Puts the row of the asset at [assetIndex] into view: in the middle of what is visible
  /// when [centred], else near its top.
  Future<bool> _jumpTo(int assetIndex, {required bool centred}) async {
    // A position means something only once the list is laid out with the days it was found in.
    for (var frame = 0; frame < 20; frame++) {
      if (!_alive) {
        return false;
      }
      final scroll = _scroll();
      final list = _list();
      final row = _rowOf(assetIndex);
      // Laid out with the days the asset was found in: the list reaches as far as its row.
      final laidOut = list != null && list.geometry != null && list.geometry!.scrollExtent + 1 >= (row?.top ?? 0);
      if (row != null && laidOut && scroll.hasClients && scroll.position.hasContentDimensions) {
        final position = scroll.position;
        final padding = MediaQuery.paddingOf(_context());
        final topInset = math.max(list.constraints.overlap, padding.top);
        final visible = position.viewportDimension - topInset - padding.bottom;
        final top = list.constraints.precedingScrollExtent + row.top;
        final bottom = list.constraints.precedingScrollExtent + row.bottom;
        final target = centred ? (top + bottom) / 2 - topInset - visible / 2 : top - topInset - 72;
        scroll.jumpTo(target.clamp(0.0, position.maxScrollExtent));
        return true;
      }
      await WidgetsBinding.instance.endOfFrame;
    }
    return false;
  }
}
