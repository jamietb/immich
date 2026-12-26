// SL-006 – the Performance section of the settings.

import 'dart:async';

import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/providers/background_sync.provider.dart';
import 'package:immich_mobile/skylab/perf/performance.provider.dart';
import 'package:immich_mobile/skylab/perf/performance_settings.dart';
import 'package:immich_mobile/skylab/perf/widgets/diagnostics.page.dart';

String _megabytes(Translations t, int megabytes) => megabytes >= 1024 && megabytes % 1024 == 0
    ? t.skylab_perf_gigabytes(count: megabytes ~/ 1024)
    : t.skylab_perf_megabytes(count: megabytes);

class PerformanceSettingsSection extends ConsumerWidget {
  const PerformanceSettingsSection({super.key});

  Future<void> _setBrowseOnly(BuildContext context, WidgetRef ref, bool value) async {
    final t = context.t;
    if (value) {
      // Turning it on stops backups from this device: said before it happens.
      final confirmed = await showDialog<bool>(
        context: context,
        builder: (dialog) => AlertDialog(
          title: Text(t.skylab_perf_browse_only_on_title),
          content: Text(t.skylab_perf_browse_only_on_body),
          actions: [
            TextButton(onPressed: () => Navigator.of(dialog).pop(false), child: Text(t.cancel)),
            TextButton(
              key: const Key('skylab_perf_browse_only_confirm'),
              onPressed: () => Navigator.of(dialog).pop(true),
              child: Text(t.skylab_perf_browse_only_turn_on),
            ),
          ],
        ),
      );
      if (confirmed != true) {
        return;
      }
    }
    await ref.read(skylabPerformanceSettingsProvider.notifier).change((current) => current.copyWith(browseOnly: value));
    if (!value) {
      // Back to a device that backs up: what was left alone is looked at again now, as at a start.
      final manager = ref.read(backgroundSyncProvider);
      unawaited(manager.syncLocal(full: true).then((_) => manager.hashAssets()));
    }
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final t = context.t;
    final settings = ref.watch(skylabPerformanceSettingsProvider);
    final notifier = ref.read(skylabPerformanceSettingsProvider.notifier);
    final heading = context.textTheme.titleSmall?.copyWith(color: context.colorScheme.primary);

    Widget title(String text) => Padding(
      padding: const EdgeInsets.fromLTRB(16, 20, 16, 4),
      child: Text(text, style: heading),
    );

    return ListView(
      key: const Key('skylab_perf_settings'),
      padding: EdgeInsets.only(bottom: context.padding.bottom + 24),
      children: [
        SwitchListTile.adaptive(
          key: const Key('skylab_perf_browse_only'),
          value: settings.browseOnly,
          onChanged: (value) => unawaited(_setBrowseOnly(context, ref, value)),
          title: Text(t.skylab_perf_browse_only),
          subtitle: Text(t.skylab_perf_browse_only_detail),
        ),
        const Divider(height: 1),
        title(t.skylab_perf_profile),
        RadioGroup<PerformanceProfile>(
          groupValue: settings.profile,
          onChanged: (value) {
            if (value != null) {
              unawaited(notifier.change((current) => current.copyWith(profile: value)));
            }
          },
          child: Column(
            children: [
              for (final (profile, name, detail) in [
                (PerformanceProfile.automatic, t.skylab_perf_profile_automatic, t.skylab_perf_profile_automatic_detail),
                (
                  PerformanceProfile.memoryEfficient,
                  t.skylab_perf_profile_efficient,
                  t.skylab_perf_profile_efficient_detail,
                ),
                (PerformanceProfile.highPerformance, t.skylab_perf_profile_high, t.skylab_perf_profile_high_detail),
              ])
                RadioListTile<PerformanceProfile>.adaptive(
                  key: Key('skylab_perf_profile_${profile.name}'),
                  value: profile,
                  title: Text(name),
                  subtitle: Text(detail),
                ),
            ],
          ),
        ),
        const Divider(height: 1),
        ListTile(
          title: Text(t.skylab_perf_prefetch),
          subtitle: Text(t.skylab_perf_prefetch_detail),
          trailing: DropdownButton<ThumbnailPrefetch>(
            key: const Key('skylab_perf_prefetch'),
            value: settings.prefetch,
            underline: const SizedBox.shrink(),
            onChanged: (value) {
              if (value != null) {
                unawaited(notifier.change((current) => current.copyWith(prefetch: value)));
              }
            },
            items: [
              for (final (value, name) in [
                (ThumbnailPrefetch.automatic, t.skylab_perf_prefetch_automatic),
                (ThumbnailPrefetch.off, t.skylab_perf_prefetch_off),
                (ThumbnailPrefetch.near, t.skylab_perf_prefetch_near),
                (ThumbnailPrefetch.far, t.skylab_perf_prefetch_far),
              ])
                DropdownMenuItem(value: value, child: Text(name)),
            ],
          ),
        ),
        SwitchListTile.adaptive(
          key: const Key('skylab_perf_adaptive'),
          value: settings.adaptiveThumbnails,
          onChanged: (value) => unawaited(notifier.change((current) => current.copyWith(adaptiveThumbnails: value))),
          title: Text(t.skylab_perf_adaptive),
          subtitle: Text(t.skylab_perf_adaptive_detail),
        ),
        ListTile(
          title: Text(t.skylab_perf_disk_cache),
          subtitle: Text(t.skylab_perf_disk_cache_detail),
          trailing: DropdownButton<int?>(
            key: const Key('skylab_perf_disk_cache'),
            value: settings.diskCacheMb,
            underline: const SizedBox.shrink(),
            onChanged: (value) => unawaited(notifier.change((current) => current.copyWith(diskCacheMb: () => value))),
            items: [
              DropdownMenuItem(value: null, child: Text(t.skylab_perf_disk_cache_automatic)),
              for (final megabytes in PerformanceSettings.diskCacheChoices)
                DropdownMenuItem(value: megabytes, child: Text(_megabytes(t, megabytes))),
            ],
          ),
        ),
        const Divider(height: 1),
        ListTile(
          key: const Key('skylab_perf_open_diagnostics'),
          leading: const Icon(Icons.monitor_heart_outlined),
          title: Text(t.skylab_perf_open_diagnostics),
          subtitle: Text(t.skylab_perf_open_diagnostics_detail),
          trailing: const Icon(Icons.chevron_right_rounded),
          onTap: () => unawaited(openPerformanceDiagnostics(context)),
        ),
      ],
    );
  }
}
