// Shared by the fork's simulator tests: starts the real app against the disposable
// Immich server in `skylab/test-env` (or the rehearsal of an upgrade on a copy of its data) and
// signs in through the normal login screen.
//
// Values come from --dart-define-from-file (see skylab/test-env/e2e-defines.py).

import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:math';
import 'dart:ui' as ui;

import 'package:easy_localization/easy_localization.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/constants/enums.dart';
import 'package:immich_mobile/data/store.dart';
import 'package:immich_mobile/domain/models/store.model.dart';
import 'package:immich_mobile/domain/services/log.service.dart';
// ignore: library_prefixes
import 'package:immich_mobile/entities/store.entity.dart' as dbStore;
import 'package:immich_mobile/infrastructure/repositories/network.repository.dart';
import 'package:immich_mobile/infrastructure/repositories/settings.repository.dart';
import 'package:immich_mobile/main.dart' as app;
import 'package:immich_mobile/providers/background_sync.provider.dart';
import 'package:immich_mobile/providers/gallery_permission.provider.dart';
import 'package:immich_mobile/services/api.service.dart';
import 'package:immich_mobile/skylab/perf/perf_monitor.dart';
import 'package:immich_mobile/skylab/perf/sync_manager.dart';
import 'package:immich_mobile/utils/bootstrap.dart';
import 'package:immich_mobile/wm_executor.dart';
import 'package:immich_ui/immich_ui.dart';

const e2eServer = String.fromEnvironment('SKYLAB_E2E_SERVER');
const e2eEmail = String.fromEnvironment('SKYLAB_E2E_EMAIL');
const e2ePassword = String.fromEnvironment('SKYLAB_E2E_PASSWORD');
const e2eOwnerId = String.fromEnvironment('SKYLAB_E2E_OWNER_ID');
const e2eAlexId = String.fromEnvironment('SKYLAB_E2E_ALEX_ID');
const e2eBlakeId = String.fromEnvironment('SKYLAB_E2E_BLAKE_ID');
const e2eCaseyId = String.fromEnvironment('SKYLAB_E2E_CASEY_ID');
const _shots = String.fromEnvironment('SKYLAB_E2E_SHOTS');

/// Pumps frames until [condition] holds. [what] may be a String or a `String Function()`;
/// the function form is evaluated at the moment of failure, so it can report current values.
Future<void> waitFor(WidgetTester tester, bool Function() condition, Object what, {int seconds = 90}) async {
  final deadline = DateTime.now().add(Duration(seconds: seconds));
  while (!condition()) {
    if (DateTime.now().isAfter(deadline)) {
      fail('Timed out after ${seconds}s waiting for ${what is String Function() ? what() : what}');
    }
    await tester.pump(const Duration(milliseconds: 200));
  }
}

Future<void> waitForFinder(WidgetTester tester, Finder finder, {int seconds = 90}) =>
    waitFor(tester, () => tester.any(finder), '$finder', seconds: seconds);

Future<void> waitForGone(WidgetTester tester, Finder finder, {int seconds = 30}) =>
    waitFor(tester, () => !tester.any(finder), '$finder to go away', seconds: seconds);

/// Taps [finder] (its first match) once a tap at its centre would really reach it. While a
/// list is still settling, or a route is still sliding in, a tap lands on something else.
Future<void> tapWhenReady(WidgetTester tester, Finder finder, {int seconds = 30}) async {
  await waitUntilTappable(tester, finder, seconds: seconds);
  await tester.tap(finder.first);
  await tester.pump(const Duration(milliseconds: 100));
}

/// Waits until a tap at the centre of [finder] (its first match) would really reach it.
Future<void> waitUntilTappable(WidgetTester tester, Finder finder, {int seconds = 30}) async {
  final target = finder.first;
  await waitFor(
    tester,
    () {
      if (!tester.any(finder)) {
        return false;
      }
      final renderObject = tester.renderObject(target);
      if (renderObject is! RenderBox || !renderObject.hasSize) {
        return false;
      }
      final centre = renderObject.localToGlobal(renderObject.size.center(Offset.zero));
      return tester.hitTestOnBinding(centre).path.any((entry) => entry.target == renderObject);
    },
    '$finder to be tappable',
    seconds: seconds,
  );
}

/// Taps [finder] and reports, as a "SKYLAB_PERF" line, how long it takes until [done] holds.
/// It looks every frame, where [waitFor] looks every 200 ms. With the app pointed at
/// `skylab/test-env/count-proxy.py` the requests sent in that time are reported too.
Future<void> tapAndTime(WidgetTester tester, Finder finder, String name, bool Function() done) async {
  await waitUntilTappable(tester, finder);
  await tester.pump(const Duration(milliseconds: 300));
  await countedRequests();
  final watch = Stopwatch()..start();
  await tester.tap(finder.first);
  final deadline = DateTime.now().add(const Duration(seconds: 90));
  while (!done()) {
    if (DateTime.now().isAfter(deadline)) {
      fail('Timed out after 90s waiting for $name');
    }
    await tester.pump(const Duration(milliseconds: 16));
  }
  final elapsed = watch.elapsedMilliseconds;
  await tester.pump(const Duration(seconds: 2));
  final requests = await countedRequests();
  // ignore: avoid_print
  print('SKYLAB_PERF $name=$elapsed ms, requests=${requests == null ? 'not counted' : jsonEncode(requests)}');
}

/// What `count-proxy.py` saw since the last call, by kind of request; starts a new count.
/// Null when the app talks to the server directly.
Future<Map<String, int>?> countedRequests() async {
  final client = HttpClient();
  try {
    final request = await client.getUrl(Uri.parse('$e2eServer/__count'));
    final response = await request.close();
    final body = await utf8.decodeStream(response);
    final json = response.statusCode == 200 ? jsonDecode(body) : null;
    return json is Map && json['requests'] is Map ? (json['requests'] as Map).cast<String, int>() : null;
  } on Object {
    return null;
  } finally {
    client.close(force: true);
  }
}

/// Marks a moment worth looking at. With SKYLAB_E2E_SHOTS set to a folder, the app's own
/// rendering is saved there as a PNG (system alerts are not part of it).
Future<void> checkpoint(WidgetTester tester, String name) async {
  await tester.pump(const Duration(milliseconds: 800));
  // ignore: avoid_print
  print('SKYLAB_CHECKPOINT $name');
  if (_shots.isEmpty) {
    return;
  }
  final view = tester.binding.renderViews.first;
  final layer = view.debugLayer! as OffsetLayer;
  // The layer is in physical pixels; half size keeps the files small.
  final image = await layer.toImage(Offset.zero & (view.size * view.flutterView.devicePixelRatio), pixelRatio: 0.5);
  final bytes = await image.toByteData(format: ui.ImageByteFormat.png);
  image.dispose();
  File('$_shots/$name.png').writeAsBytesSync(bytes!.buffer.asUint8List());
}

/// Answers "photo access?" without the system prompt, which no test can tap. The features
/// under test only need the server, so the photo library is simply reported as not allowed.
class _NoPromptGalleryPermission extends GalleryPermissionNotifier {
  _NoPromptGalleryPermission(super.service);

  @override
  Future<DevicePermissionStatus> requestGalleryPermission() async => state = DevicePermissionStatus.denied;

  @override
  Future<DevicePermissionStatus> getGalleryPermissionStatus() async => state = DevicePermissionStatus.denied;
}

/// Syncs with the server as usual but leaves the device's photo library alone. The local
/// photo sync raises a full-screen system prompt on first run, which stops the app drawing.
///
/// It is the app's own manager (SL-006) with upstream's work on the device replaced by a note
/// that it was asked for: what Browse-only mode keeps from running is seen in [deviceCalls].
class ServerOnlySync extends SkylabSyncManager {
  final List<String> deviceCalls = [];

  @override
  Future<bool> upstreamSyncLocal({bool full = false}) async {
    deviceCalls.add(full ? 'local-full' : 'local');
    return true;
  }

  @override
  Future<void> upstreamHashAssets() async => deviceCalls.add('hash');

  @override
  Future<void> upstreamSyncLinkedAlbum() async => deviceCalls.add('linked-albums');

  @override
  Future<void> upstreamSyncCloudIds() async => deviceCalls.add('cloud-ids');
}

/// Starts the real app, signed out, like `ImmichTestHelper.loadApp`. [overrides] are for
/// numbers a small test library could not reach otherwise, never for the code under test.
/// With [keepSession] the app starts as it was left by the run before: signed in, with its
/// database (`upgrade_ui_test.dart`, where the server changes between two runs).
Future<void> loadApp(WidgetTester tester, {List<Override> overrides = const [], bool keepSession = false}) async {
  await EasyLocalization.ensureInitialized();
  // As `main()` does. Without it the background isolates are kept and reused, and upstream's
  // `Store` (a value that is read once per isolate) then points at a store that the previous
  // task closed: every sync after the first one fails for want of a server address.
  await workerManagerPatch.init(dynamicSpawning: true, isolatesCount: max(Platform.numberOfProcessors - 1, 5));
  // As `main()` does (SL-006): memory, frames, and the budgets the performance settings turn into.
  unawaited(PerfMonitor.instance.start());
  final (dataController, apiService) = await Bootstrap.initDomain();
  if (!keepSession) {
    await dbStore.Store.clear();
  } else {
    // On a phone the session cookie outlives the app's process. In the simulator's debug build
    // it does not: signing in and starting the app again, against one and the same server,
    // ends at the login screen with "401 Authentication required" (control run, 22 December
    // 2026). It is put back from the token the app stored, the way upstream's own migration of
    // older installs does (`utils/migration.dart`).
    final token = dbStore.Store.tryGet(StoreKey.accessToken);
    expect(token, isNotNull, reason: 'the run before was to leave the app signed in');
    await NetworkRepository.setHeaders(ApiService.getRequestHeaders(), ApiService.getServerUrls(), token: token);
  }
  await tester.pumpWidget(
    ProviderScope(
      overrides: [
        ...Store.overrideWith(dataController: dataController, apiService: apiService),
        galleryPermissionNotifier.overrideWith(
          (ref) => _NoPromptGalleryPermission(ref.watch(galleryPermissionServiceProvider)),
        ),
        backgroundSyncProvider.overrideWith((ref) {
          final manager = ServerOnlySync();
          ref.onDispose(manager.dispose);
          return manager;
        }),
        ...overrides,
      ],
      child: const app.MainWidget(),
    ),
  );
  await EasyLocalization.ensureInitialized();
}

Finder fieldIn(Type inputType) => find.descendant(of: find.byType(inputType), matching: find.byType(EditableText));

/// Signs in through the normal login screen and waits for the main screen.
/// Also checks that a fresh sign-in leaves backup switched off.
///
/// [email] and [password] are for a test that needs another account of the test server than
/// the usual one.
Future<void> signIn(WidgetTester tester, {String email = e2eEmail, String password = e2ePassword}) async {
  expect(e2eServer, isNotEmpty, reason: 'run with --dart-define-from-file (see skylab/test-env/e2e-defines.py)');

  await waitForFinder(tester, find.byType(ImmichURLInput));
  await checkpoint(tester, '01-login-server');
  await tester.enterText(fieldIn(ImmichURLInput), e2eServer);
  await tester.pump();
  await tester.testTextInput.receiveAction(TextInputAction.next);

  await waitForFinder(tester, find.byType(ImmichPasswordInput));
  await tester.enterText(fieldIn(ImmichEmailInput), email);
  await tester.enterText(fieldIn(ImmichPasswordInput), password);
  await tester.pump();
  await checkpoint(tester, '02-login-credentials');
  await tester.testTextInput.receiveAction(TextInputAction.go);

  try {
    await waitForFinder(tester, find.byIcon(Icons.search_rounded), seconds: 120);
  } on TestFailure {
    // Say why: was the form never sent (it is still there, no request in the log), or did the
    // server refuse or the app fail to read its answer (the app's log has it)?
    // ignore: avoid_print
    print(
      'SKYLAB_SIGN_IN failed: login form still shown=${tester.any(find.byType(ImmichPasswordInput))}, '
      'on screen: ${tester.widgetList<Text>(find.byType(Text)).map((text) => text.data).whereType<String>().take(12).toList()}',
    );
    for (final message in (await LogService.I.getMessages()).take(15)) {
      // ignore: avoid_print
      print('SKYLAB_LOG ${message.level.name} ${message.logger}: ${message.message} ${message.error ?? ''}');
    }
    rethrow;
  }
  // A first launch shows the "What's new" sheet over the tabs.
  await tester.pump(const Duration(seconds: 2));
  if (tester.any(find.text('Skip'))) {
    await tapWhenReady(tester, find.text('Skip'));
    await waitForGone(tester, find.text('Skip'));
  }
  expect(SettingsRepository.instance.appConfig.backup.enabled, isFalse, reason: 'backup must stay off by default');
  await tester.pump(const Duration(seconds: 3));
  await checkpoint(tester, '03-timeline');
}
