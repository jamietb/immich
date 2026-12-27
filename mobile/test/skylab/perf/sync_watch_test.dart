// SL-006 – the answer of a sync is kept within bounds: a request whose answer piles up in
// memory is ended, and the next request continues after what was acknowledged.

// The controllers here stand for a database or a network; they end with the test.
// ignore_for_file: close_sinks

import 'dart:async';
import 'dart:convert';

import 'package:drift/drift.dart';
import 'package:drift/native.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:immich_mobile/data/db/main/database.dart';
import 'package:immich_mobile/domain/models/sync_event.model.dart';
import 'package:immich_mobile/domain/services/store.service.dart';
import 'package:immich_mobile/infrastructure/repositories/store.repository.dart';
import 'package:immich_mobile/infrastructure/repositories/sync_api.repository.dart';
import 'package:immich_mobile/models/server_info/server_version.model.dart';
import 'package:immich_mobile/skylab/perf/sync_watch.dart';
import 'package:mocktail/mocktail.dart';
import 'package:openapi/api.dart';

import '../../service.mocks.dart';

class _MockApiClient extends Mock implements ApiClient {}

/// A server that sends everything after the last acknowledgement at once, the way a network
/// delivers it: it does not wait for the app. An ended request ends with an error.
class _ImpatientServer extends http.BaseClient {
  _ImpatientServer(this.lines);

  final List<String> lines;
  var acknowledged = 0;
  var requests = 0;
  final sentPerRequest = <int>[];

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) async {
    requests++;
    final controller = StreamController<List<int>>();
    var ended = false;
    if (request case http.Abortable(:final abortTrigger?)) {
      unawaited(
        abortTrigger.whenComplete(() {
          if (!ended) {
            ended = true;
            controller.addError(http.RequestAbortedException(request.url));
            unawaited(controller.close());
          }
        }),
      );
    }
    final from = acknowledged;
    unawaited(() async {
      var sent = 0;
      // 700 bytes at a time, cutting lines anywhere, as a network does.
      final bytes = utf8.encode(lines.sublist(from).join());
      for (var offset = 0; offset < bytes.length && !ended; offset += 700) {
        controller.add(bytes.sublist(offset, offset + 700 > bytes.length ? bytes.length : offset + 700));
        sent++;
        if (sent % 8 == 0) {
          await Future<void>.delayed(Duration.zero);
        }
      }
      sentPerRequest.add(sent);
      if (!ended) {
        ended = true;
        await controller.close();
      }
    }());
    return http.StreamedResponse(controller.stream, 200);
  }
}

String _line(int number) =>
    '${jsonEncode({
      'type': 'AssetDeleteV1',
      'data': {'assetId': 'asset-$number'},
      'ack': '$number',
    })}\n';

void main() {
  late SyncApiRepository repository;

  setUpAll(() async {
    final db = Drift(DatabaseConnection(NativeDatabase.memory(), closeStreamsSynchronously: true));
    await StoreService.init(storeRepository: StoreRepository(db));
  });

  setUp(() {
    final api = MockApiService();
    final client = _MockApiClient();
    when(() => api.apiClient).thenReturn(client);
    when(() => client.basePath).thenReturn('http://test.invalid/api');
    repository = SyncApiRepository(api);
    SyncStreamWatch.defaultLimit = kSyncBacklogLimit;
  });

  tearDown(() => SyncStreamWatch.defaultLimit = kSyncBacklogLimit);

  Future<List<String>> sync(_ImpatientServer server, {Duration work = const Duration(milliseconds: 2)}) async {
    final seen = <String>[];
    await repository.streamChanges(
      (List<SyncEvent> events, Function() abort, Function() reset) async {
        // The database is slower than the network.
        await Future<void>.delayed(work);
        seen.addAll(events.map((event) => event.ack));
        server.acknowledged = int.parse(events.last.ack);
      },
      serverVersion: const ServerVersion(major: 4, minor: 0, patch: 1),
      batchSize: 50,
      httpClient: server,
    );
    return seen;
  }

  group('SyncStreamWatch', () {
    test('counts what waits and asks for the end past the limit', () async {
      final watch = SyncStreamWatch(limit: 1000);
      final source = StreamController<List<int>>();
      final taken = <int>[];
      final subscription = watch.watch(source.stream).listen((chunk) => taken.add(chunk.length));
      var ended = false;
      unawaited(watch.abortTrigger.then((_) => ended = true));

      subscription.pause();
      source.add(List.filled(600, 0));
      await pumpEventQueue();
      expect(ended, isFalse);
      source.add(List.filled(600, 0));
      await pumpEventQueue();
      expect(ended, isTrue, reason: '1,200 bytes wait, 1,000 may');
      expect(watch.cutShort, isTrue);

      subscription.resume();
      await pumpEventQueue();
      expect(taken, [600, 600], reason: 'what arrived is still handed on');
      await subscription.cancel();
    });

    test('a consumer that keeps up is never cut short', () async {
      final watch = SyncStreamWatch(limit: 1000);
      final source = StreamController<List<int>>();
      final subscription = watch.watch(source.stream).listen((_) {});
      for (var i = 0; i < 50; i++) {
        source.add(List.filled(600, 0));
        await pumpEventQueue();
      }
      expect(watch.cutShort, isFalse);
      await subscription.cancel();
    });

    test('the end the caller asks for is the caller\'s, not a cut', () async {
      final caller = Completer<void>();
      final watch = SyncStreamWatch(abortSignal: caller.future, limit: 1000);
      caller.complete();
      await watch.abortTrigger;
      expect(watch.cutShort, isFalse);
    });
  });

  group('a sync whose answer comes faster than it is worked through', () {
    test('is read in several requests: every change once, in order', () async {
      final server = _ImpatientServer([for (var i = 1; i <= 2000; i++) _line(i)]);
      SyncStreamWatch.defaultLimit = 8 * 1024; // the whole answer is about 150 kB
      final seen = await sync(server);
      expect(seen, [for (var i = 1; i <= 2000; i++) '$i']);
      expect(server.requests, greaterThan(3), reason: 'ended and continued more than once');
    });

    test('with room for the whole answer it is one request, as before', () async {
      final server = _ImpatientServer([for (var i = 1; i <= 2000; i++) _line(i)]);
      final seen = await sync(server);
      expect(seen, hasLength(2000));
      expect(server.requests, 1);
    });

    test('a failure of the network is still a failure', () async {
      final server = _FailingServer();
      SyncStreamWatch.defaultLimit = 8 * 1024;
      await expectLater(
        repository.streamChanges(
          (events, abort, reset) async {},
          serverVersion: const ServerVersion(major: 4, minor: 0, patch: 1),
          httpClient: server,
        ),
        throwsA(isA<http.ClientException>()),
      );
    });

    test('a sync the caller cancels ends and is not continued', () async {
      final server = _ImpatientServer([for (var i = 1; i <= 2000; i++) _line(i)]);
      SyncStreamWatch.defaultLimit = 8 * 1024;
      final cancel = Completer<void>();
      var batches = 0;
      final done = repository.streamChanges(
        (events, abort, reset) async {
          batches++;
          await Future<void>.delayed(const Duration(milliseconds: 2));
          server.acknowledged = int.parse(events.last.ack);
          if (batches == 2) {
            cancel.complete();
          }
        },
        serverVersion: const ServerVersion(major: 4, minor: 0, patch: 1),
        batchSize: 50,
        httpClient: server,
        abortSignal: cancel.future,
      );
      await expectLater(done, throwsA(anything));
      final requests = server.requests;
      await Future<void>.delayed(const Duration(milliseconds: 100));
      expect(server.requests, requests, reason: 'no request after the cancellation');
      expect(server.acknowledged, lessThan(2000));
    });
  });
}

class _FailingServer extends http.BaseClient {
  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) async {
    final controller = StreamController<List<int>>();
    controller.add(utf8.encode(_line(1)));
    controller.addError(http.ClientException('connection lost', request.url));
    unawaited(controller.close());
    return http.StreamedResponse(controller.stream, 200);
  }
}
