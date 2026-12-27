// SL-006 – the real app on a simulator against a large library of the disposable test server.
//
//   cd skylab/test-env && python3 big-library.py up 150k && python3 count-proxy.py &
//   ./big-probe.sh 150k <simulator> [parts]        (uninstalls the app first: the first sync starts empty)
//
// What it measures: the first sign-in and the first sync of the whole library (how long until
// the timeline shows anything, whether it grows while the sync runs, how long the interface
// stands still, how much memory the process takes), starting the app with the library already
// on the device, scrolling near the top and far down, jumps over years, and a sync of a few
// thousand changes while the timeline is on screen.
//
// It uses nothing of the fork, so the same file runs on a checkout of upstream Immich (copy it
// and `skylab_app.dart` and `cpu_profile.dart` there). SKYLAB_BIG_PARTS chooses what runs:
// first,start,scroll,jump,change,soak (soak: thirty rounds of jumping, scrolling, opening
// photographs, changing tabs, searching and turning the screen, to see whether memory grows),
// and "outage" next to "first" (the server goes away for 20 seconds a third of the way through).
//
// The numbers are from a debug build on a simulator: they compare two versions under the same
// conditions and show what grows with the library. They are not the speed of an iPad.

// ignore_for_file: avoid_print

import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:math';

import 'package:flutter/material.dart';
import 'package:flutter/scheduler.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/events.model.dart';
import 'package:immich_mobile/domain/utils/event_stream.dart';
import 'package:immich_mobile/presentation/pages/dev/main_timeline.page.dart';
import 'package:immich_mobile/presentation/widgets/asset_viewer/asset_viewer.page.dart';
import 'package:immich_mobile/presentation/widgets/images/thumbnail_tile.widget.dart';
import 'package:immich_mobile/providers/background_sync.provider.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/routing/router.dart';
import 'package:immich_mobile/widgets/common/search_field.dart';
import 'package:path_provider/path_provider.dart';

import '../test_utils/general_helper.dart';
import 'cpu_profile.dart';
import 'skylab_app.dart';

// One build serves every library and every part: the settings are read when the test runs, from
// a file on the Mac (a simulator app can read the host's files).
const _settingsFile = String.fromEnvironment('SKYLAB_BIG_FILE');
final Map<String, dynamic> _settings = (jsonDecode(File(_settingsFile).readAsStringSync()) as Map)
    .cast<String, dynamic>();

String _setting(String name, [String fallback = '']) => (_settings[name] ?? fallback).toString();

final _tier = _setting('SKYLAB_BIG_TIER');
final _timelineCount = int.parse(_setting('SKYLAB_BIG_TIMELINE_COUNT', '0'));
final _parts = _setting('SKYLAB_BIG_PARTS', 'first,start,scroll,jump,change');
final _control = _setting('SKYLAB_BIG_CONTROL');
final _starts = int.parse(_setting('SKYLAB_BIG_STARTS', '3'));
final _profile = _setting('SKYLAB_BIG_PROFILE') == '1';
final _email = _setting('SKYLAB_E2E_EMAIL');
final _password = _setting('SKYLAB_E2E_PASSWORD');

bool _has(String part) => _parts.split(',').contains(part);

void _report(String name, Object value) => print('SKYLAB_BIG $_tier $name=$value');

int _megabytes(int bytes) => (bytes / (1024 * 1024)).round();

Finder get _tiles => find.descendant(of: find.byType(MainTimelinePage), matching: find.byType(ThumbnailTile));

/// Pumps frames and notes every time the interface stood still: a frame that should have
/// come after 16 ms and came after a quarter of a second or more.
class _Frames {
  _Frames(this.tester);

  final WidgetTester tester;
  final List<int> stalls = [];
  final List<int> all = [];

  Future<void> pump([int milliseconds = 16]) async {
    final watch = Stopwatch()..start();
    await tester.pump(Duration(milliseconds: milliseconds));
    final over = watch.elapsedMilliseconds - milliseconds;
    all.add(over);
    if (over >= 250) {
      stalls.add(over);
    }
  }

  Future<void> wait(int milliseconds) async {
    final watch = Stopwatch()..start();
    while (watch.elapsedMilliseconds < milliseconds) {
      await pump();
    }
  }

  /// Until [condition] holds; false when [seconds] passed first.
  Future<bool> until(bool Function() condition, {required int seconds, void Function()? each}) async {
    final watch = Stopwatch()..start();
    while (!condition()) {
      if (watch.elapsed.inSeconds >= seconds) {
        return false;
      }
      await pump();
      each?.call();
    }
    return true;
  }

  String summary() {
    if (all.isEmpty) {
      return 'no frames';
    }
    final sorted = [...all]..sort();
    final total = stalls.fold<int>(0, (sum, stall) => sum + stall);
    return 'frames=${all.length} late_p50=${sorted[sorted.length ~/ 2]}ms late_p95=${sorted[(sorted.length - 1) * 95 ~/ 100]}ms '
        'worst=${sorted.last}ms stalls_250ms=${stalls.length} stalled_total=${total}ms';
  }

  void reset() {
    stalls.clear();
    all.clear();
  }
}

/// What the counting proxy saw since the last call. Null without the proxy.
Future<Map<String, dynamic>?> _counted() async {
  final client = HttpClient();
  try {
    final request = await client.getUrl(Uri.parse('$e2eServer/__count'));
    final response = await request.close();
    final body = await utf8.decodeStream(response);
    return response.statusCode == 200 ? (jsonDecode(body) as Map).cast<String, dynamic>() : null;
  } on Object {
    return null;
  } finally {
    client.close(force: true);
  }
}

Future<void> _reportRequests(String name) async {
  final counted = await _counted();
  if (counted == null) {
    _report('$name.requests', 'not counted (run through count-proxy.py)');
    return;
  }
  final requests = (counted['requests'] as Map).cast<String, int>();
  int matching(bool Function(String key) test) =>
      requests.entries.where((entry) => test(entry.key)).fold<int>(0, (sum, entry) => sum + entry.value);
  _report(
    '$name.requests',
    'all=${counted['total']} thumbnails=${matching((key) => key.contains('/thumbnail'))} '
        'sync=${matching((key) => key.contains('/api/sync/'))} '
        'most_at_once=${counted['peakOpen'] ?? '?'} most_in_a_second=${counted['peakPerSecond'] ?? '?'} '
        'megabytes=${counted['megabytes'] ?? '?'}',
  );
}

/// Has the proxy drop every connection to the server for so many seconds.
Future<void> _outage(int seconds) async {
  final client = HttpClient();
  try {
    final request = await client.getUrl(Uri.parse('$e2eServer/__outage?seconds=$seconds'));
    await (await request.close()).drain<void>();
  } on Object {
    // Without the proxy there is no outage, and the report says when it would have been.
  } finally {
    client.close(force: true);
  }
}

/// Asks the helper on the Mac (`big-control.py`) to change the library on the server; returns
/// what the timeline must hold afterwards. Null without the helper.
Future<int?> _change(String what, int amount) async {
  if (_control.isEmpty) {
    return null;
  }
  final client = HttpClient();
  try {
    final request = await client.getUrl(Uri.parse('$_control/$what?tier=$_tier&amount=$amount'));
    final response = await request.close();
    final body = await utf8.decodeStream(response);
    return response.statusCode == 200 ? int.parse((jsonDecode(body) as Map)['timeline'].toString()) : null;
  } on Object {
    return null;
  } finally {
    client.close(force: true);
  }
}

ScrollPosition _position(WidgetTester tester) => tester
    .state<ScrollableState>(find.descendant(of: find.byType(MainTimelinePage), matching: find.byType(Scrollable)).first)
    .position;

ProviderContainer _container(WidgetTester tester) =>
    ProviderScope.containerOf(tester.element(find.byType(NavigationBar)));

/// The time the UI thread spends on each frame in which the timeline moved.
Future<String> _scrollFrames(WidgetTester tester, Future<void> Function() scroll) async {
  final position = _position(tester);
  final ui = <int>[];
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

  SchedulerBinding.instance.scheduleFrameCallback(frame);
  await scroll();
  measuring = false;
  await tester.pump(const Duration(milliseconds: 500));
  if (ui.isEmpty) {
    return 'no frames';
  }
  ui.sort();
  double ms(int value) => value / 1000;
  final average = ui.reduce((a, b) => a + b) / ui.length / 1000;
  return 'avg=${average.toStringAsFixed(1)}ms p50=${ms(ui[ui.length ~/ 2]).toStringAsFixed(1)}ms '
      'p95=${ms(ui[(ui.length - 1) * 95 ~/ 100]).toStringAsFixed(1)}ms worst=${ms(ui.last).toStringAsFixed(1)}ms '
      'over_16ms=${ui.where((t) => t > 16667).length} over_100ms=${ui.where((t) => t > 100000).length} frames=${ui.length}';
}

/// What the app's own sync manager says about the answer of the sync (SL-006 builds; read
/// without naming its class, so that this file also runs on a checkout that has none).
String _syncAnswer(ProviderContainer container) {
  try {
    final dynamic health = (container.read(backgroundSyncProvider) as dynamic).health.value;
    return 'changes=${health.totalChanges} received=${(health.totalReceivedBytes as int) ~/ (1024 * 1024)}MB '
        'most_waiting=${(health.mostWaitingBytes as int) ~/ (1024 * 1024)}MB requests_ended_early=${health.totalRequestsEndedEarly}';
  } on Object {
    return 'not reported';
  }
}

void main() async {
  await ImmichTestHelper.initialize();

  var reloads = 0;
  EventStream.shared.listen<TimelineReloadEvent>((_) => reloads++);

  if (_has('first')) {
    testWidgets('first sign-in and first sync of the whole library', semanticsEnabled: false, (tester) async {
      expect(_timelineCount, greaterThan(0), reason: 'run with the defines of big-library.py');
      await loadApp(tester);
      await _counted();
      final frames = _Frames(tester);
      final watch = Stopwatch()..start();
      await signIn(tester, email: _email, password: _password);
      _report('first.signed_in_ms', watch.elapsedMilliseconds);
      final container = _container(tester);
      final profile = _profile ? await MainIsolateProfile.start() : null;

      // How the timeline grows: (seconds, assets in the timeline, megabytes of the process).
      final growth = <String>[];
      int? firstTiles;
      int? firstAssets;
      var lastSample = -10000;
      var peak = 0;
      void sample() {
        final total = container.read(timelineServiceProvider).totalAssets;
        final now = watch.elapsedMilliseconds;
        if (firstAssets == null && total > 0) {
          firstAssets = now;
        }
        if (firstTiles == null && tester.any(_tiles)) {
          firstTiles = now;
        }
        if (now - lastSample >= 5000) {
          lastSample = now;
          final rss = _megabytes(ProcessInfo.currentRss);
          peak = rss > peak ? rss : peak;
          growth.add('${now ~/ 1000}s:$total:${rss}MB');
        }
      }

      sample();
      // With "outage": a third of the way through, the server cannot be reached for 20 seconds.
      // Nothing is touched afterwards: does the sync go on by itself?
      var outageAt = -1;
      final whole = await frames.until(
        () => container.read(timelineServiceProvider).totalAssets == _timelineCount,
        seconds: _has('outage') ? 300 : 3600,
        each: () {
          sample();
          if (_has('outage') &&
              outageAt < 0 &&
              container.read(timelineServiceProvider).totalAssets > _timelineCount ~/ 3) {
            outageAt = watch.elapsedMilliseconds;
            unawaited(_outage(20));
          }
        },
      );
      if (_has('outage')) {
        _report('first.outage', 'the server was away for 20 s from ${outageAt}ms');
      }
      _report('first.timeline_has_anything_ms', firstAssets ?? 'never');
      _report('first.first_thumbnail_tiles_ms', firstTiles ?? 'never');
      _report(
        'first.whole_timeline_ms',
        whole
            ? watch.elapsedMilliseconds
            : 'not within ${_has('outage') ? 'five minutes' : 'an hour'} '
                  '(${container.read(timelineServiceProvider).totalAssets} of $_timelineCount)',
      );
      _report('first.until_whole_timeline.frames', frames.summary());
      _report('first.until_whole_timeline.timeline_reloads', reloads);
      // The rest of the sync (albums, people, text in pictures) goes on after the last asset.
      frames.reset();
      final sync = container.read(backgroundSyncProvider).syncRemote();
      var done = false;
      unawaited(sync.whenComplete(() => done = true));
      await frames.until(() => done, seconds: 3600, each: sample);
      _report('first.sync_finished_ms', watch.elapsedMilliseconds);
      _report('first.sync_answer', _syncAnswer(container));
      // A copy of the app's database for looking at its queries on the Mac.
      final copyTo = _setting('SKYLAB_BIG_COPY_DB');
      if (copyTo.isNotEmpty) {
        final documents = (await getApplicationDocumentsDirectory()).path;
        for (final suffix in const ['', '-wal', '-shm']) {
          final file = File('$documents/immich.sqlite$suffix');
          if (file.existsSync()) {
            file.copySync('$copyTo$suffix');
          }
        }
        _report('first.database_copied_mb', _megabytes(File(copyTo).lengthSync()));
      }
      for (final line in await profile?.top() ?? const <String>[]) {
        _report('first.main_isolate', line);
      }
      _report('first.after_whole_timeline.frames', frames.summary());
      _report('first.growth', growth.join(' '));
      _report('first.rss_peak_sampled_mb', peak);
      _report('first.rss_mb', _megabytes(ProcessInfo.currentRss));
      _report('first.max_rss_mb', _megabytes(ProcessInfo.maxRss));
      _report('first.timeline_reloads', reloads);
      await frames.wait(3000);
      await _reportRequests('first');
    });
  }

  for (var start = 1; start <= _starts; start++) {
    if (!_has('start')) {
      break;
    }
    testWidgets('start $start of $_starts with the library on the device', semanticsEnabled: false, (tester) async {
      reloads = 0;
      await _counted();
      final frames = _Frames(tester);
      final watch = Stopwatch()..start();
      await loadApp(tester, keepSession: true);
      _report('start.$start.app_loaded_ms', watch.elapsedMilliseconds);
      final tiles = await frames.until(() => tester.any(_tiles), seconds: 600);
      _report('start.$start.first_thumbnail_tiles_ms', tiles ? watch.elapsedMilliseconds : 'not within ten minutes');
      final container = _container(tester);
      final whole = await frames.until(
        () => container.read(timelineServiceProvider).totalAssets == _timelineCount,
        seconds: 600,
      );
      _report('start.$start.whole_timeline_ms', whole ? watch.elapsedMilliseconds : 'not within ten minutes');
      // The sync that every start runs: nothing has changed on the server.
      final sync = container.read(backgroundSyncProvider).syncRemote();
      var done = false;
      unawaited(sync.whenComplete(() => done = true));
      await frames.until(() => done, seconds: 600);
      _report('start.$start.sync_finished_ms', watch.elapsedMilliseconds);
      await frames.wait(4000);
      _report('start.$start.frames', frames.summary());
      _report('start.$start.timeline_reloads', reloads);
      _report('start.$start.rss_mb', _megabytes(ProcessInfo.currentRss));
      await _reportRequests('start.$start');
      if (start < _starts) {
        return;
      }

      final middle = tester.getCenter(find.byType(MainTimelinePage));
      final position = _position(tester);

      if (_has('scroll')) {
        // --- Scrolling at the top ---------------------------------------------------------------
        await _counted();
        frames.reset();
        _report(
          'scroll.top.ui_thread',
          await _scrollFrames(tester, () async {
            for (var i = 0; i < 10; i++) {
              await tester.flingFrom(middle, const Offset(0, -500), 3000);
              await frames.wait(1200);
            }
            for (var i = 0; i < 10; i++) {
              await tester.flingFrom(middle, const Offset(0, 500), 3000);
              await frames.wait(1200);
            }
          }),
        );
        _report('scroll.top.frames', frames.summary());
        await frames.wait(2000);
        await _reportRequests('scroll.top');
        _report('scroll.top.rss_mb', _megabytes(ProcessInfo.currentRss));

        // --- The same far down: four fifths of the way through the library ---------------------------
        position.jumpTo(position.maxScrollExtent * 0.8);
        await frames.wait(6000);
        await _counted();
        frames.reset();
        _report(
          'scroll.deep.ui_thread',
          await _scrollFrames(tester, () async {
            for (var i = 0; i < 10; i++) {
              await tester.flingFrom(middle, const Offset(0, -500), 3000);
              await frames.wait(1200);
            }
            for (var i = 0; i < 10; i++) {
              await tester.flingFrom(middle, const Offset(0, 500), 3000);
              await frames.wait(1200);
            }
          }),
        );
        _report('scroll.deep.frames', frames.summary());
        await frames.wait(2000);
        await _reportRequests('scroll.deep');
        _report('scroll.deep.rss_mb', _megabytes(ProcessInfo.currentRss));
      }

      if (_has('jump')) {
        // --- Jumps over years, as the scrubber makes them ---------------------------------------
        final times = <int>[];
        final twenty = <int>[];
        final settled = <int>[];
        for (final share in const [0.5, 0.1, 0.9, 0.3, 0.7, 0.0, 0.6, 0.2, 1.0, 0.4]) {
          await _counted();
          frames.reset();
          final jump = Stopwatch()..start();
          position.jumpTo(position.maxScrollExtent * share);
          // Tiles of the new place: the old ones are gone with the first frame.
          await frames.pump();
          final shown = await frames.until(() => tester.any(_tiles), seconds: 120);
          times.add(shown ? jump.elapsedMilliseconds : -1);
          // Their pictures. First twenty of them (about a screen: what a person looks at), in
          // whatever order the app loads them; then all, those built beyond the screen too.
          final cache = PaintingBinding.instance.imageCache;
          await frames.pump();
          final asked = cache.pendingImageCount;
          final enough = asked > 20 ? asked - 20 : 0;
          await frames.until(() => cache.pendingImageCount <= enough, seconds: 120);
          twenty.add(jump.elapsedMilliseconds);
          await frames.until(() => cache.pendingImageCount == 0, seconds: 120);
          settled.add(jump.elapsedMilliseconds);
          await frames.wait(1500);
        }
        _report('jump.tiles_shown_ms', times.join(' '));
        _report('jump.first_twenty_pictures_ms', twenty.join(' '));
        _report('jump.pictures_loaded_ms', settled.join(' '));
        _report('jump.frames', frames.summary());
        await _reportRequests('jump (the last one)');
        _report('jump.rss_mb', _megabytes(ProcessInfo.currentRss));
        final cache = PaintingBinding.instance.imageCache;
        _report(
          'jump.image_cache',
          'kept=${cache.currentSize} live=${cache.liveImageCount} megabytes=${_megabytes(cache.currentSizeBytes)}',
        );
        position.jumpTo(0);
        await frames.wait(3000);
      }

      if (_has('change')) {
        // --- A sync of changes while the timeline is on screen ------------------------------------
        for (final (what, amount) in const [('grow', 2000), ('touch', 3000), ('remove', 500)]) {
          final expected = await _change(what, amount);
          if (expected == null) {
            _report('change.$what', 'not run (start big-control.py and pass SKYLAB_BIG_CONTROL)');
            continue;
          }
          reloads = 0;
          frames.reset();
          await _counted();
          final changeProfile = _profile ? await MainIsolateProfile.start() : null;
          final change = Stopwatch()..start();
          final sync = container.read(backgroundSyncProvider).syncRemote();
          var done = false;
          unawaited(sync.whenComplete(() => done = true));
          final seen = await frames.until(
            () => container.read(timelineServiceProvider).totalAssets == expected,
            seconds: 600,
          );
          _report('change.$what.$amount.timeline_ms', seen ? change.elapsedMilliseconds : 'not within ten minutes');
          await frames.until(() => done, seconds: 600);
          _report('change.$what.$amount.sync_finished_ms', change.elapsedMilliseconds);
          await frames.wait(3000);
          _report('change.$what.$amount.frames', frames.summary());
          _report('change.$what.$amount.timeline_reloads', reloads);
          for (final line in await changeProfile?.top() ?? const <String>[]) {
            _report('change.$what.main_isolate', line);
          }
          await _reportRequests('change.$what.$amount');
        }
      }

      if (_has('soak')) {
        // --- Long use: the same things again and again; does the memory keep growing? ------------
        final rounds = int.parse(_setting('SKYLAB_BIG_SOAK_ROUNDS', '30'));
        final cache = PaintingBinding.instance.imageCache;
        final random = Random(7);
        final router = container.read(appRouterProvider);
        final memory = <String>[];
        final portrait = tester.view.physicalSize;
        var opened = 0;
        var searches = 0;
        // A tab by its icon, in the bar at the bottom or, on a wide screen, in the rail at the side.
        Future<void> tabTo(IconData icon) async {
          final found = find.byIcon(icon);
          if (tester.any(found)) {
            await tester.tap(found.first, warnIfMissed: false);
          }
        }

        frames.reset();
        await _counted();
        for (var round = 1; round <= rounds; round++) {
          // Somewhere else in the library, a scroll, a photograph opened and its neighbours looked at.
          // (The timeline's scroll position is asked for anew: turning the screen makes a new one.)
          await frames.until(() => tester.any(find.byType(MainTimelinePage)), seconds: 20);
          final here = _position(tester);
          here.jumpTo(here.maxScrollExtent * random.nextDouble());
          await frames.until(() => tester.any(_tiles), seconds: 60);
          await frames.until(() => cache.pendingImageCount == 0, seconds: 30);
          await tester.flingFrom(middle, const Offset(0, -500), 3000);
          await frames.wait(900);
          // The list has to stand still for a tap to be a tap.
          await frames.until(() => !_position(tester).isScrollingNotifier.value, seconds: 10);
          await frames.wait(300);
          if (tester.any(_tiles)) {
            try {
              await tapWhenReady(tester, _tiles.at(_tiles.evaluate().length ~/ 2), seconds: 5);
            } on TestFailure {
              // Not reachable this round (under a header or the bar): the next round tries again.
            }
            if (await frames.until(() => tester.any(find.byType(AssetViewerPage)), seconds: 8)) {
              opened++;
              await frames.wait(1200);
              for (var swipe = 0; swipe < 3; swipe++) {
                await tester.timedDrag(
                  find.byType(AssetViewerPage),
                  const Offset(-320, 0),
                  const Duration(milliseconds: 250),
                );
                await frames.wait(900);
              }
              unawaited(router.maybePop());
              await frames.until(() => !tester.any(find.byType(AssetViewerPage)), seconds: 15);
              await frames.wait(500);
            }
          }
          // The other tabs and back; a search by file name on the way.
          await tabTo(Icons.search_rounded);
          await frames.wait(700);
          final field = find.byKey(const Key('search_text_field'));
          if (tester.any(field)) {
            final search = tester.widget<SearchField>(field);
            if (search.controller != null && search.onSubmitted != null) {
              search.controller!.text = 'IMG_${round % 10}';
              search.onSubmitted!(search.controller!.text);
              searches++;
              await frames.wait(1500);
            }
          }
          await tabTo(Icons.photo_album_outlined);
          await frames.wait(700);
          await tabTo(Icons.space_dashboard_outlined);
          await frames.wait(500);
          await tabTo(Icons.photo_library_outlined);
          await frames.wait(700);
          // Every fifth round the screen is turned, and turned back two rounds later.
          if (round % 5 == 0) {
            tester.view.physicalSize = Size(portrait.height, portrait.width);
            await frames.wait(1500);
          } else if (round % 5 == 2) {
            tester.view.physicalSize = portrait;
            await frames.wait(1500);
          }
          if (round % 5 == 0 || round == 1) {
            memory.add(
              '$round:${_megabytes(ProcessInfo.currentRss)}MB/${_megabytes(cache.currentSizeBytes)}MB/${cache.liveImageCount}',
            );
          }
        }
        tester.view.physicalSize = portrait;
        await frames.wait(3000);
        _report('soak.rounds', '$rounds (photographs opened: $opened, searches: $searches)');
        _report('soak.memory', '${memory.join(' ')}   (round:process/decoded images kept/images in use)');
        _report('soak.frames', frames.summary());
        await _reportRequests('soak');
      }

      _report('end.rss_mb', _megabytes(ProcessInfo.currentRss));
      _report('end.max_rss_mb', _megabytes(ProcessInfo.maxRss));
    });
  }
}
