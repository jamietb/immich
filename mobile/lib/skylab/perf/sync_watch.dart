// SL-006 – the answer of a sync, kept within bounds and reported.
//
// The app asks the server for everything that changed in one request and reads the answer as
// it comes. On iOS the answer cannot be slowed down: the system hands over what the network
// delivers whether or not the app has worked through what it already has. A first sync of a
// large library is several hundred megabytes of text (300 MB for 150,000 assets of the test
// library), and a device that writes it to its database slower than the network delivers it
// ends up holding most of it in memory at once. Upstream issue #33899 (an app killed by iOS at
// 2.8 GB during the first sync of 1.19 million assets) fits that picture.
//
// [SyncStreamWatch] counts what has arrived and is not worked through yet. When that passes
// [limit] it ends the request. What has arrived is still worked through and acknowledged, and
// the next request (`SyncApiRepository.streamChanges` sends it) continues after the last
// acknowledgement: nothing is read twice and nothing is skipped, because the server sends
// what comes after the acknowledgements it has.

import 'dart:async';
import 'dart:ui' show IsolateNameServer;

/// The most that may wait in memory: enough for seven batches of 5,000 changes. A build made
/// with `--dart-define=SKYLAB_SYNC_BACKLOG_MB=100000` has no limit in practice: that is how the
/// probe measures what waits without one.
const kSyncBacklogLimit = int.fromEnvironment('SKYLAB_SYNC_BACKLOG_MB', defaultValue: 24) * 1024 * 1024;

/// The name under which the app's main isolate listens for the progress of a sync.
const kSyncProgressPort = 'skylab.sync.progress';

class SyncStreamWatch {
  SyncStreamWatch({Future<void>? abortSignal, int? limit}) : limit = limit ?? defaultLimit {
    unawaited(
      abortSignal?.whenComplete(() {
        _callerEnded = true;
        if (!_trigger.isCompleted) {
          _trigger.complete();
        }
      }),
    );
  }

  /// What a watch allows to wait unless it is told otherwise. Tests lower it.
  static int defaultLimit = kSyncBacklogLimit;

  final int limit;
  final _trigger = Completer<void>();
  var _waiting = 0;
  var _cutShort = false;
  var _callerEnded = false;

  /// Bytes received over all requests of this isolate's sync.
  static int received = 0;

  /// The most that waited at once.
  static int peakWaiting = 0;

  /// Ends the request: when the caller's own signal does, or when too much waits.
  Future<void> get abortTrigger => _trigger.future;

  /// The request was ended here, on purpose: its end is not an error, and the rest of what
  /// the server has comes with the next request.
  bool get cutShort => _cutShort && !_callerEnded;

  /// [source] unchanged, counted. It is never paused: it could not be slowed down anyway, and
  /// what a paused stream holds back cannot be counted.
  Stream<List<int>> watch(Stream<List<int>> source) {
    late final StreamController<List<int>> controller;
    StreamSubscription<List<int>>? subscription;
    controller = StreamController<List<int>>(
      onListen: () {
        subscription = source.listen(
          (chunk) {
            _waiting += chunk.length;
            received += chunk.length;
            if (_waiting > peakWaiting) {
              peakWaiting = _waiting;
            }
            controller.add(chunk);
            if (_waiting > limit && !_trigger.isCompleted) {
              _cutShort = true;
              _trigger.complete();
            }
          },
          onError: controller.addError,
          onDone: controller.close,
        );
      },
      onCancel: () => subscription?.cancel(),
    );
    return controller.stream.map((chunk) {
      _waiting -= chunk.length;
      return chunk;
    });
  }

  static int _reported = 0;

  /// Tells the main isolate that [changes] more changes are in the database: with the bytes
  /// received since the last time it was told, and the most that waited at once so far.
  static void progress(int changes) {
    final bytes = received - _reported;
    _reported = received;
    _send(['batch', changes, bytes, peakWaiting]);
  }

  /// Tells the main isolate that a request was ended because too much was waiting.
  static void cut() => _send(const ['cut']);

  static void _send(List<Object> message) => IsolateNameServer.lookupPortByName(kSyncProgressPort)?.send(message);
}
