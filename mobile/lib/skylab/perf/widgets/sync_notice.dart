// SL-006 – what the main timeline says about the sync, and what it offers when it does not
// load: a line under the app bar, and a card over a timeline that has shown nothing yet.
//
// A sync that works shows nothing here. A sync that failed is said to have failed (upstream
// reports it as complete), with a way to try again; a paused one says so; the first sync of
// a library says how far it is.

import 'dart:async';

import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/events.model.dart';
import 'package:immich_mobile/domain/utils/event_stream.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/providers/background_sync.provider.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/skylab/perf/perf_log.dart';
import 'package:immich_mobile/skylab/perf/performance.provider.dart';
import 'package:immich_mobile/skylab/perf/sync_manager.dart';
import 'package:immich_mobile/skylab/perf/widgets/diagnostics.page.dart';

/// A sync that has received this many changes is a first sync (or one after a long absence):
/// worth a line.
const kSyncNoticeFrom = 20000;

/// A sliver for the top of the main timeline.
class SyncNotice extends ConsumerWidget {
  const SyncNotice({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final t = context.t;
    final health = ref.watch(skylabSyncHealthProvider);
    if (health == null) {
      return const SliverToBoxAdapter(child: SizedBox.shrink());
    }
    final manager = ref.read(backgroundSyncProvider);
    final (String? text, String? action, VoidCallback? onAction) = switch (health.phase) {
      SyncPhase.failed => (
        health.lastSuccess == null
            ? t.skylab_perf_st_failed
            : t.skylab_perf_st_failed_since(time: TimeOfDay.fromDateTime(health.lastSuccess!).format(context)),
        t.skylab_perf_st_retry,
        () => manager is SkylabSyncManager ? unawaited(manager.retryNow()) : null,
      ),
      SyncPhase.paused => (
        t.skylab_perf_st_paused,
        t.skylab_perf_st_resume,
        () => manager is SkylabSyncManager ? unawaited(manager.resume()) : null,
      ),
      SyncPhase.running when health.changes >= kSyncNoticeFrom => (
        t.skylab_perf_st_first(count: health.changes),
        null,
        null,
      ),
      _ => (null, null, null),
    };
    if (text == null) {
      return const SliverToBoxAdapter(child: SizedBox.shrink());
    }
    final warning = health.phase == SyncPhase.failed;
    return SliverToBoxAdapter(
      child: Semantics(
        liveRegion: warning,
        child: Padding(
          key: const Key('skylab_sync_notice'),
          padding: const EdgeInsets.fromLTRB(16, 4, 8, 4),
          child: Row(
            children: [
              Icon(
                warning ? Icons.sync_problem_rounded : Icons.sync_rounded,
                size: 18,
                color: warning ? context.colorScheme.error : context.colorScheme.onSurfaceVariant,
              ),
              const SizedBox(width: 8),
              Expanded(
                child: GestureDetector(
                  behavior: HitTestBehavior.opaque,
                  onTap: () => unawaited(openPerformanceDiagnostics(context)),
                  child: Text(
                    text,
                    style: context.textTheme.bodyMedium?.copyWith(color: context.colorScheme.onSurfaceVariant),
                  ),
                ),
              ),
              if (action != null)
                TextButton(key: const Key('skylab_sync_notice_action'), onPressed: onAction, child: Text(action)),
            ],
          ),
        ),
      ),
    );
  }
}

/// How long a timeline may show nothing before the card comes.
const kSlowLoadAfter = Duration(seconds: 8);

/// Lays a card over [child] while the timeline has not been given its days for
/// [kSlowLoadAfter]: a way to the diagnostics and to another attempt that does not need the
/// timeline (whose own app bar is not there while it loads).
class SlowLoadNotice extends ConsumerStatefulWidget {
  const SlowLoadNotice({super.key, required this.child});

  final Widget child;

  @override
  ConsumerState<SlowLoadNotice> createState() => _SlowLoadNoticeState();
}

class _SlowLoadNoticeState extends ConsumerState<SlowLoadNotice> {
  Timer? _timer;
  StreamSubscription<TimelineReloadEvent>? _loads;
  var _slow = false;
  var _loaded = false;

  @override
  void initState() {
    super.initState();
    // A timeline says so when it has its days and its first page, empty or not.
    _loads = EventStream.shared.listen<TimelineReloadEvent>((_) {
      _loaded = true;
      _timer?.cancel();
      if (_slow && mounted) {
        setState(() => _slow = false);
      }
    });
    _arm();
  }

  void _arm() {
    _loaded = false;
    _timer?.cancel();
    _timer = Timer(kSlowLoadAfter, () {
      if (!_loaded && mounted) {
        PerfLog.instance.event('timeline.slow_to_load', kSlowLoadAfter.inSeconds);
        setState(() => _slow = true);
      }
    });
  }

  @override
  void dispose() {
    _timer?.cancel();
    unawaited(_loads?.cancel());
    super.dispose();
  }

  void _retry() {
    PerfLog.instance.event('timeline.reloaded_by_hand');
    setState(() => _slow = false);
    ref.invalidate(timelineServiceProvider);
    final manager = ref.read(backgroundSyncProvider);
    if (manager is SkylabSyncManager) {
      unawaited(manager.retryNow());
    }
    _arm();
  }

  @override
  Widget build(BuildContext context) {
    if (!_slow) {
      return widget.child;
    }
    final t = context.t;
    return Stack(
      children: [
        widget.child,
        Positioned(
          left: 16,
          right: 16,
          bottom: context.padding.bottom + 96,
          child: Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 480),
              child: Card(
                key: const Key('skylab_slow_load_notice'),
                child: Padding(
                  padding: const EdgeInsets.fromLTRB(16, 14, 8, 6),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(t.skylab_perf_n_slow, style: context.textTheme.titleSmall),
                      const SizedBox(height: 4),
                      Text(t.skylab_perf_n_slow_detail, style: context.textTheme.bodyMedium),
                      Row(
                        mainAxisAlignment: MainAxisAlignment.end,
                        children: [
                          TextButton(
                            key: const Key('skylab_slow_load_diagnostics'),
                            onPressed: () => unawaited(openPerformanceDiagnostics(context)),
                            child: Text(t.skylab_perf_n_diagnostics),
                          ),
                          TextButton(
                            key: const Key('skylab_slow_load_retry'),
                            onPressed: _retry,
                            child: Text(t.skylab_perf_n_retry),
                          ),
                        ],
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        ),
      ],
    );
  }
}
