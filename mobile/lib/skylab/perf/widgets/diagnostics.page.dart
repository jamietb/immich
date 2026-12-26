// SL-006 – the performance diagnostics page.
//
// It stands on its own: it reads what the app wrote down and what the system says, asks the
// server for nothing and needs no timeline, so that it opens when the timeline does not.

import 'dart:async';

import 'package:auto_route/auto_route.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/providers/background_sync.provider.dart';
import 'package:immich_mobile/providers/infrastructure/platform.provider.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/routing/router.dart';
import 'package:immich_mobile/skylab/perf/diagnostics_report.dart';
import 'package:immich_mobile/skylab/perf/perf_log.dart';
import 'package:immich_mobile/skylab/perf/perf_monitor.dart';
import 'package:immich_mobile/skylab/perf/performance.provider.dart';
import 'package:immich_mobile/skylab/perf/sync_manager.dart';
import 'package:share_plus/share_plus.dart';

Future<void> openPerformanceDiagnostics(BuildContext context) => Navigator.of(
  context,
  rootNavigator: true,
).push(MaterialPageRoute<void>(builder: (_) => const PerformanceDiagnosticsPage()));

class PerformanceDiagnosticsPage extends ConsumerStatefulWidget {
  const PerformanceDiagnosticsPage({super.key});

  @override
  ConsumerState<PerformanceDiagnosticsPage> createState() => _PerformanceDiagnosticsPageState();
}

class _PerformanceDiagnosticsPageState extends ConsumerState<PerformanceDiagnosticsPage> {
  List<DiagnosticsSection>? _sections;
  Timer? _refresh;
  var _reading = false;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) => unawaited(_read()));
    // What is shown is a few seconds old at most; reading it costs a handful of counts.
    _refresh = Timer.periodic(const Duration(seconds: 4), (_) => unawaited(_read()));
  }

  @override
  void dispose() {
    _refresh?.cancel();
    super.dispose();
  }

  Future<void> _read() async {
    if (_reading || !mounted) {
      return;
    }
    _reading = true;
    try {
      final sections = await gatherDiagnostics(ref, context.t);
      if (mounted) {
        setState(() => _sections = sections);
      }
    } finally {
      _reading = false;
    }
  }

  Future<String> _text() async {
    final t = context.t;
    final sections = await gatherDiagnostics(ref, t);
    return diagnosticsAsText('SkyLab Photos: ${t.skylab_perf_diag_title}', sections);
  }

  Future<void> _copy() async {
    final copied = context.t.skylab_perf_diag_copied;
    final messenger = ScaffoldMessenger.maybeOf(context);
    await Clipboard.setData(ClipboardData(text: await _text()));
    _say(messenger, copied);
  }

  Future<void> _share() async {
    final box = context.findRenderObject() as RenderBox?;
    final origin = box == null ? null : box.localToGlobal(Offset.zero) & box.size;
    final subject = context.t.skylab_perf_diag_title;
    await Share.share(await _text(), subject: subject, sharePositionOrigin: origin);
  }

  SkylabSyncManager? get _manager {
    final manager = ref.read(backgroundSyncProvider);
    return manager is SkylabSyncManager ? manager : null;
  }

  Future<void> _clearDisk() async {
    final t = context.t;
    final messenger = ScaffoldMessenger.maybeOf(context);
    final removed = t.skylab_perf_a_cleared_disk;
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (dialog) => AlertDialog(
        title: Text(t.skylab_perf_a_clear_disk_title),
        content: Text(t.skylab_perf_a_clear_disk_body),
        actions: [
          TextButton(onPressed: () => Navigator.of(dialog).pop(false), child: Text(t.cancel)),
          TextButton(
            key: const Key('skylab_perf_clear_disk_confirm'),
            onPressed: () => Navigator.of(dialog).pop(true),
            child: Text(t.skylab_perf_a_clear_disk_confirm),
          ),
        ],
      ),
    );
    if (confirmed != true) {
      return;
    }
    final bytes = await remoteImageApi.clearCache();
    PerfLog.instance.event('images.disk_cleared_mb', bytes ~/ (1024 * 1024));
    _say(messenger, removed(count: bytes ~/ (1024 * 1024)));
    if (mounted) {
      unawaited(_read());
    }
  }

  /// A word at the bottom of the screen. It belongs to the app, not to this page: leaving the
  /// page while it shows is nothing (a toast of the page's own threw when the page was gone).
  void _say(ScaffoldMessengerState? messenger, String message) {
    messenger
      ?..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text(message), duration: const Duration(seconds: 3)));
  }

  @override
  Widget build(BuildContext context) {
    final t = context.t;
    final sections = _sections;
    final health = ref.watch(skylabSyncHealthProvider);
    final manager = _manager;
    final paused = health?.phase == SyncPhase.paused;

    return Scaffold(
      appBar: AppBar(
        centerTitle: false,
        title: Text(t.skylab_perf_diag_title),
        actions: [
          IconButton(
            key: const Key('skylab_perf_diag_share'),
            tooltip: t.skylab_perf_diag_share,
            icon: const Icon(Icons.ios_share_rounded),
            onPressed: () => unawaited(_share()),
          ),
        ],
      ),
      body: ListView(
        key: const Key('skylab_perf_diag_list'),
        padding: EdgeInsets.fromLTRB(16, 8, 16, context.padding.bottom + 24),
        children: [
          Text(t.skylab_perf_diag_note, style: context.textTheme.bodyMedium),
          const SizedBox(height: 12),
          Wrap(
            spacing: 12,
            runSpacing: 8,
            children: [
              FilledButton.icon(
                key: const Key('skylab_perf_diag_copy'),
                onPressed: () => unawaited(_copy()),
                icon: const Icon(Icons.copy_rounded, size: 18),
                label: Text(t.skylab_perf_diag_copy),
              ),
              OutlinedButton.icon(
                key: const Key('skylab_perf_diag_share_button'),
                onPressed: () => unawaited(_share()),
                icon: const Icon(Icons.ios_share_rounded, size: 18),
                label: Text(t.skylab_perf_diag_share),
              ),
            ],
          ),
          _Actions(
            title: t.skylab_perf_sec_actions,
            children: [
              if (manager != null && !paused)
                _Action(
                  actionKey: const Key('skylab_perf_sync_now'),
                  icon: Icons.sync_rounded,
                  title: t.skylab_perf_a_sync_now,
                  onTap: () => unawaited(manager.retryNow()),
                ),
              if (manager != null)
                _Action(
                  actionKey: const Key('skylab_perf_pause_sync'),
                  icon: paused ? Icons.play_arrow_rounded : Icons.pause_rounded,
                  title: paused ? t.skylab_perf_a_resume : t.skylab_perf_a_pause,
                  detail: paused ? null : t.skylab_perf_a_pause_detail,
                  onTap: () => unawaited(paused ? manager.resume() : manager.pause()),
                ),
              _Action(
                actionKey: const Key('skylab_perf_reload_timeline'),
                icon: Icons.refresh_rounded,
                title: t.skylab_perf_a_reload,
                onTap: () {
                  PerfLog.instance.event('timeline.reloaded_by_hand');
                  ref.invalidate(timelineServiceProvider);
                },
              ),
              _Action(
                actionKey: const Key('skylab_perf_clear_memory'),
                icon: Icons.memory_rounded,
                title: t.skylab_perf_a_clear_memory,
                detail: t.skylab_perf_a_clear_memory_detail,
                onTap: () {
                  final freed = PerfMonitor.instance.clearImageMemory();
                  _say(ScaffoldMessenger.maybeOf(context), t.skylab_perf_a_cleared_memory(count: freed));
                  unawaited(_read());
                },
              ),
              _Action(
                actionKey: const Key('skylab_perf_clear_disk'),
                icon: Icons.delete_sweep_outlined,
                title: t.skylab_perf_a_clear_disk,
                detail: t.skylab_perf_a_clear_disk_detail,
                onTap: () => unawaited(_clearDisk()),
              ),
              _Action(
                actionKey: const Key('skylab_perf_sync_status'),
                icon: Icons.build_outlined,
                title: t.skylab_perf_a_sync_status,
                detail: t.skylab_perf_a_sync_status_detail,
                onTap: () => unawaited(context.pushRoute(const SyncStatusRoute())),
              ),
            ],
          ),
          if (sections == null)
            const Padding(
              padding: EdgeInsets.all(32),
              child: Center(child: CircularProgressIndicator()),
            )
          else
            for (final section in sections) _Section(section),
        ],
      ),
    );
  }
}

class _Actions extends StatelessWidget {
  const _Actions({required this.title, required this.children});

  final String title;
  final List<Widget> children;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.only(top: 20),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(title, style: context.textTheme.titleSmall?.copyWith(color: context.colorScheme.primary)),
          ...children,
        ],
      ),
    );
  }
}

class _Action extends StatelessWidget {
  const _Action({required this.actionKey, required this.icon, required this.title, required this.onTap, this.detail});

  final Key actionKey;
  final IconData icon;
  final String title;
  final String? detail;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return ListTile(
      key: actionKey,
      contentPadding: EdgeInsets.zero,
      dense: true,
      leading: Icon(icon),
      title: Text(title),
      subtitle: detail == null ? null : Text(detail!),
      onTap: onTap,
    );
  }
}

class _Section extends StatelessWidget {
  const _Section(this.section);

  final DiagnosticsSection section;

  @override
  Widget build(BuildContext context) {
    final muted = context.textTheme.bodyMedium?.copyWith(color: context.colorScheme.onSurfaceVariant);
    return Padding(
      padding: const EdgeInsets.only(top: 20),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(section.title, style: context.textTheme.titleSmall?.copyWith(color: context.colorScheme.primary)),
          const SizedBox(height: 4),
          for (final (label, value) in section.rows)
            Padding(
              padding: const EdgeInsets.symmetric(vertical: 4),
              child: label.isEmpty
                  ? Text(value, style: context.textTheme.bodySmall)
                  // A screen reader says the pair as one thing.
                  : MergeSemantics(
                      child: Row(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Expanded(flex: 5, child: Text(label, style: muted)),
                          const SizedBox(width: 12),
                          Expanded(
                            flex: 5,
                            child: Text(value, textAlign: TextAlign.end, style: context.textTheme.bodyMedium),
                          ),
                        ],
                      ),
                    ),
            ),
        ],
      ),
    );
  }
}
