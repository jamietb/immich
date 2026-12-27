// A performance probe: the real app on a simulator against the disposable test server.
//
//   python3 skylab/test-env/count-proxy.py &          (counts the requests the app sends)
//   flutter test integration_test/skylab/perf_ui_test.dart -d <simulator> \
//     --dart-define-from-file=<e2e defines> --dart-define=SKYLAB_E2E_SERVER=http://127.0.0.1:2290
//
// It only uses what release 001 already had, so the same file runs on an older checkout and
// the numbers can be compared. Uninstall the app from the simulator first: every run then
// starts from an empty database. Results are the lines starting with "SKYLAB_PERF".
//
// The numbers are from a debug build on a simulator. They say how two versions compare under
// the same conditions, not how fast the app is on an iPhone.

// ignore_for_file: avoid_print

import 'dart:convert';
import 'dart:io';

import 'package:easy_localization/easy_localization.dart';
import 'package:flutter/material.dart';
import 'package:flutter/scheduler.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/constants/enums.dart';
import 'package:immich_mobile/data/store.dart';
import 'package:immich_mobile/domain/utils/background_sync.dart';
import 'package:immich_mobile/main.dart' as app;
import 'package:immich_mobile/presentation/pages/album.page.dart';
import 'package:immich_mobile/presentation/pages/dev/main_timeline.page.dart';
import 'package:immich_mobile/presentation/pages/search/paginated_search.provider.dart';
import 'package:immich_mobile/presentation/widgets/images/thumbnail_tile.widget.dart';
import 'package:immich_mobile/providers/background_sync.provider.dart';
import 'package:immich_mobile/providers/gallery_permission.provider.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/utils/bootstrap.dart';
import 'package:immich_mobile/widgets/common/search_field.dart';

import '../test_utils/general_helper.dart';
import 'skylab_app.dart';

const _timelineCount = int.fromEnvironment('SKYLAB_E2E_TIMELINE_COUNT');
const _starts = 3;

void _report(String name, Object value) => print('SKYLAB_PERF $name=$value');

int _megabytes(int bytes) => (bytes / (1024 * 1024)).round();

/// What the counting proxy saw since the last call; starts a new count. Null without the proxy.
Future<Map<String, int>?> _requests() async {
  final client = HttpClient();
  try {
    final request = await client.getUrl(Uri.parse('$e2eServer/__count'));
    final response = await request.close();
    final body = await utf8.decodeStream(response);
    if (response.statusCode != 200) {
      return null;
    }
    final json = jsonDecode(body);
    return json is Map && json['requests'] is Map ? (json['requests'] as Map).cast<String, int>() : null;
  } on Object {
    return null;
  } finally {
    client.close(force: true);
  }
}

Future<void> _reportRequests(String name) async {
  final requests = await _requests();
  if (requests == null) {
    _report('$name.requests', 'not counted (run through count-proxy.py)');
    return;
  }
  int matching(bool Function(String key) test) =>
      requests.entries.where((entry) => test(entry.key)).fold<int>(0, (sum, entry) => sum + entry.value);
  bool isImage(String key) => key.contains('/thumbnail') || key.contains('/original') || key.contains('/profile-image');
  _report('$name.requests', requests.values.fold<int>(0, (sum, count) => sum + count));
  _report('$name.requests.search', matching((key) => key.contains('/api/search/')));
  _report('$name.requests.images', matching(isImage));
  _report('$name.requests.sync', matching((key) => key.contains('/api/sync/')));
  _report(
    '$name.requests.other',
    jsonEncode({
      for (final entry in requests.entries)
        if (!entry.key.contains('/api/search/') && !isImage(entry.key) && !entry.key.contains('/api/sync/'))
          entry.key: entry.value,
    }),
  );
}

/// Like [waitFor], but looks every frame (16 ms) instead of every 200 ms: for what is timed.
Future<void> _until(WidgetTester tester, bool Function() condition, String what, {int seconds = 120}) async {
  final deadline = DateTime.now().add(Duration(seconds: seconds));
  while (!condition()) {
    if (DateTime.now().isAfter(deadline)) {
      fail('Timed out after ${seconds}s waiting for $what');
    }
    await tester.pump(const Duration(milliseconds: 16));
  }
}

class _NoPromptGalleryPermission extends GalleryPermissionNotifier {
  _NoPromptGalleryPermission(super.service);

  @override
  Future<DevicePermissionStatus> requestGalleryPermission() async => state = DevicePermissionStatus.denied;

  @override
  Future<DevicePermissionStatus> getGalleryPermissionStatus() async => state = DevicePermissionStatus.denied;
}

class _ServerOnlySync extends BackgroundSyncManager {
  @override
  Future<bool> syncLocal({bool full = false}) async => true;

  @override
  Future<void> hashAssets() async {}

  @override
  Future<void> syncLinkedAlbum() async {}

  @override
  Future<void> syncCloudIds() async {}
}

/// Starts the app the way [loadApp] does, but keeps the session: the app opens signed in.
Future<void> _startSignedIn(WidgetTester tester) async {
  await EasyLocalization.ensureInitialized();
  final (dataController, apiService) = await Bootstrap.initDomain();
  await tester.pumpWidget(
    ProviderScope(
      overrides: [
        ...Store.overrideWith(dataController: dataController, apiService: apiService),
        galleryPermissionNotifier.overrideWith(
          (ref) => _NoPromptGalleryPermission(ref.watch(galleryPermissionServiceProvider)),
        ),
        backgroundSyncProvider.overrideWith((ref) {
          final manager = _ServerOnlySync();
          ref.onDispose(manager.cancel);
          return manager;
        }),
      ],
      child: const app.MainWidget(),
    ),
  );
}

Finder _tab(IconData icon) => find.descendant(of: find.byType(NavigationBar), matching: find.byIcon(icon));

Finder get _timelineTiles => find.descendant(of: find.byType(MainTimelinePage), matching: find.byType(ThumbnailTile));

String _summary(List<int> microseconds) {
  if (microseconds.isEmpty) {
    return 'no frames';
  }
  final sorted = [...microseconds]..sort();
  double ms(int value) => value / 1000;
  final average = sorted.reduce((a, b) => a + b) / sorted.length / 1000;
  final p90 = ms(sorted[((sorted.length - 1) * 0.9).round()]);
  return 'avg=${average.toStringAsFixed(1)}ms p90=${p90.toStringAsFixed(1)}ms '
      'worst=${ms(sorted.last).toStringAsFixed(1)}ms frames=${sorted.length}';
}

void main() async {
  await ImmichTestHelper.initialize();

  testWidgets('first sign-in and first sync', semanticsEnabled: false, (tester) async {
    await loadApp(tester);
    await _requests();
    final watch = Stopwatch()..start();
    await signIn(tester);
    final container = ProviderScope.containerOf(tester.element(find.byType(NavigationBar)));
    await _until(
      tester,
      () => container.read(timelineServiceProvider).totalAssets == _timelineCount,
      'the first sync ($_timelineCount assets)',
      seconds: 300,
    );
    _report('first_sign_in_and_sync_ms', watch.elapsedMilliseconds);
    await tester.pump(const Duration(seconds: 5));
    await _reportRequests('first_sign_in_and_sync');
    _report('first_sign_in_and_sync.rss_mb', _megabytes(ProcessInfo.currentRss));
  });

  for (var start = 1; start <= _starts; start++) {
    testWidgets('start $start of $_starts, signed in', semanticsEnabled: false, (tester) async {
      await _requests();
      final watch = Stopwatch()..start();
      await _startSignedIn(tester);
      await _until(tester, () => tester.any(_timelineTiles), 'the timeline after a start');
      _report('start_to_timeline_ms.$start', watch.elapsedMilliseconds);
      final container = ProviderScope.containerOf(tester.element(find.byType(NavigationBar)));
      await _until(
        tester,
        () => container.read(timelineServiceProvider).totalAssets == _timelineCount,
        'the whole timeline',
      );
      _report('start_to_whole_timeline_ms.$start', watch.elapsedMilliseconds);
      await tester.pump(const Duration(seconds: 4));
      await _reportRequests('start.$start');
      _report('start.$start.rss_mb', _megabytes(ProcessInfo.currentRss));
      if (start < _starts) {
        return;
      }

      // --- Scrolling the timeline ---------------------------------------------------------------
      // The time the UI thread spends on each frame in which the timeline moved: from the start
      // of the frame (animation) to the end of build, layout and paint. The engine's own frame
      // timings, which would add the raster thread, are reported as well when they arrive.
      final position = tester
          .state<ScrollableState>(
            find.descendant(of: find.byType(MainTimelinePage), matching: find.byType(Scrollable)).first,
          )
          .position;
      final ui = <int>[];
      final build = <int>[];
      final raster = <int>[];
      var measuring = true;
      var lastPixels = position.pixels;
      void frame(Duration _) {
        if (!measuring) {
          return;
        }
        final watch = Stopwatch()..start();
        SchedulerBinding.instance.addPostFrameCallback((_) {
          if (position.pixels != lastPixels) {
            ui.add(watch.elapsedMicroseconds);
            lastPixels = position.pixels;
          }
        });
        SchedulerBinding.instance.scheduleFrameCallback(frame);
      }

      void collect(List<FrameTiming> timings) {
        for (final timing in timings) {
          build.add(timing.buildDuration.inMicroseconds);
          raster.add(timing.rasterDuration.inMicroseconds);
        }
      }

      SchedulerBinding.instance.addTimingsCallback(collect);
      SchedulerBinding.instance.scheduleFrameCallback(frame);
      final middle = tester.getCenter(find.byType(MainTimelinePage));
      for (var i = 0; i < 8; i++) {
        await tester.flingFrom(middle, const Offset(0, -500), 2500);
        await tester.pump(const Duration(milliseconds: 1500));
      }
      for (var i = 0; i < 8; i++) {
        await tester.flingFrom(middle, const Offset(0, 500), 2500);
        await tester.pump(const Duration(milliseconds: 1500));
      }
      measuring = false;
      await tester.pump(const Duration(seconds: 2));
      SchedulerBinding.instance.removeTimingsCallback(collect);
      _report('timeline_scroll.ui_thread', _summary(ui));
      _report('timeline_scroll.engine_build', _summary(build));
      _report('timeline_scroll.engine_raster', _summary(raster));
      await _reportRequests('timeline_scroll');
      _report('timeline_scroll.rss_mb', _megabytes(ProcessInfo.currentRss));

      // --- Searching ----------------------------------------------------------------------------
      await tapWhenReady(tester, _tab(Icons.search_rounded));
      final chip = find.byKey(const Key('skylab_library_scope_chip'));
      await waitForFinder(tester, chip);

      Future<void> chooseTextSearch(IconData icon) async {
        await tester.tap(find.byIcon(Icons.more_vert_rounded));
        await tester.pump(const Duration(milliseconds: 600));
        await tester.tap(find.byIcon(icon).last);
        await tester.pump(const Duration(milliseconds: 600));
      }

      bool settled() {
        final state = container.read(paginatedSearchProvider);
        return !state.isLoading && (state.assets.isNotEmpty || state.skylab.lastStop != null);
      }

      /// Submits [text] and returns the time until the first results (or the final "none") are there.
      Future<int> submitAndTime(String name, String text) async {
        final field = tester.widget<SearchField>(find.byKey(const Key('search_text_field')));
        field.controller!.text = text;
        final before = container.read(paginatedSearchProvider);
        final search = Stopwatch()..start();
        field.onSubmitted!(text);
        // The search starts within a frame or two; until then "settled" still describes the last one.
        await _until(
          tester,
          () {
            final state = container.read(paginatedSearchProvider);
            return state.isLoading || !identical(state, before);
          },
          '$name to start',
          seconds: 10,
        );
        await _until(tester, settled, name);
        return search.elapsedMilliseconds;
      }

      Future<void> timedSearch(String name, String text) async {
        await tester.pump(const Duration(seconds: 2));
        await _requests();
        final first = await submitAndTime(name, text);
        _report('$name.first_results_ms', first);
        final state = container.read(paginatedSearchProvider);
        _report('$name.results', state.assets.length);
        _report('$name.checked_on_server', state.skylab.scanned);
        _report('$name.stopped', state.skylab.lastStop?.name ?? 'none');
        await tester.pump(const Duration(seconds: 3));
        await _reportRequests(name);

        // The same search four more times: one reading says little on a simulator.
        final samples = [first];
        for (var i = 0; i < 4; i++) {
          // The screen ignores a text that has not changed, so another search goes in between.
          await tester.pump(const Duration(milliseconds: 500));
          await submitAndTime('$name (in between)', 'qqzz');
          await tester.pump(const Duration(milliseconds: 700));
          samples.add(await submitAndTime(name, text));
        }
        samples.sort();
        _report('$name.five_samples_ms', samples.join(' '));
        _report('$name.median_ms', samples[2]);
        await tester.pump(const Duration(seconds: 2));
      }

      await chooseTextSearch(Icons.abc_rounded);
      await timedSearch('search_file_name_all_libraries', 'beach');
      await timedSearch('search_file_name_all_libraries_many', 'bulk');
      await chooseTextSearch(Icons.image_search_rounded);
      await timedSearch('search_smart_all_libraries', 'red circle');

      // One partner's library only, chosen in the library sheet as a user does.
      await chooseTextSearch(Icons.abc_rounded);
      await tester.tap(chip);
      await waitForFinder(tester, find.byKey(const Key('skylab_scope_apply')));
      await tester.tap(find.byKey(const Key('skylab_scope_own_library')));
      await tester.pump(const Duration(milliseconds: 300));
      await tester.tap(find.byKey(const Key('skylab_scope_partner_$e2eBlakeId')));
      await tester.pump(const Duration(milliseconds: 300));
      await tester.tap(find.byKey(const Key('skylab_scope_apply')));
      await waitForGone(tester, find.byKey(const Key('skylab_scope_apply')));
      await tester.pump(const Duration(seconds: 3));
      await timedSearch('search_file_name_one_partner', 'beach');
      await timedSearch('search_file_name_one_partner_many', 'bulk');
      await chooseTextSearch(Icons.image_search_rounded);
      await timedSearch('search_smart_one_partner', 'red circle');
      _report('search.rss_mb', _megabytes(ProcessInfo.currentRss));

      // --- The Albums tab -----------------------------------------------------------------------
      await _requests();
      final albums = Stopwatch()..start();
      await tester.tap(_tab(Icons.photo_album_outlined));
      await _until(tester, () => tester.any(find.byType(AlbumsPage)), 'the albums tab');
      await tester.pump();
      _report('albums_tab_ms', albums.elapsedMilliseconds);
      await tester.pump(const Duration(seconds: 3));
      await _reportRequests('albums_tab');

      _report('end.rss_mb', _megabytes(ProcessInfo.currentRss));
      _report('end.max_rss_mb', _megabytes(ProcessInfo.maxRss));
    });
  }
}
