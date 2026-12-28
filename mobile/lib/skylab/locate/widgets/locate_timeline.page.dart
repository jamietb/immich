// SL-007 – View in timeline: the timeline an asset is shown in.
//
// Upstream's `Timeline` widget over the timeline of locate_providers.dart, opened on top of
// wherever the asset was looked at, so that going back returns there with nothing run again.
// A timeline other than the one the app shows says whose it is, and is gone with this page:
// the choice of libraries for the app is not touched.

import 'dart:async';

import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/presentation/widgets/bottom_sheet/general_bottom_sheet.widget.dart';
import 'package:immich_mobile/presentation/widgets/bottom_sheet/partner_detail_bottom_sheet.widget.dart';
import 'package:immich_mobile/presentation/widgets/timeline/timeline.widget.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/skylab/library/widgets/app_scope_notice.dart';
import 'package:immich_mobile/skylab/library/widgets/app_scoped.dart';
import 'package:immich_mobile/skylab/locate/locate_binding.dart';
import 'package:immich_mobile/skylab/locate/locate_model.dart';
import 'package:immich_mobile/skylab/locate/locate_providers.dart';
import 'package:immich_mobile/skylab/locate/locate_search.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';

class LocateTimelinePage extends ConsumerStatefulWidget {
  const LocateTimelinePage({super.key, required this.go});

  final LocateGo go;

  @override
  ConsumerState<LocateTimelinePage> createState() => _LocateTimelinePageState();
}

class _LocateTimelinePageState extends ConsumerState<LocateTimelinePage> {
  late final _request = LocateRequest.of(widget.go);
  LocateResult? _result;

  @override
  void initState() {
    super.initState();
    unawaited(
      _request.done.then((result) {
        if (mounted) {
          setState(() => _result = result);
        }
      }),
    );
  }

  @override
  Widget build(BuildContext context) {
    final scope = widget.go.scope;
    final result = _result;
    return Scaffold(
      appBar: AppBar(
        title: Text(context.t.skylab_locate_title),
        // Looking for the asset: the way back cancels it.
        bottom: result == null
            ? const PreferredSize(
                preferredSize: Size.fromHeight(2),
                child: LinearProgressIndicator(key: Key('skylab_locate_progress'), minHeight: 2),
              )
            : null,
      ),
      body: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          // Above the timeline, not in it: it stays in view wherever the asset lies.
          _Notice(scope: scope, throughStack: widget.go.throughStack, result: result),
          Expanded(
            child: ProviderScope(
              overrides: [
                timelineServiceProvider.overrideWith((ref) => skylabLocateTimeline(ref, scope)),
                skylabLocateRequestProvider.overrideWithValue(_request),
              ],
              child: AppScoped(
                child: Timeline(
                  key: const Key('skylab_locate_timeline'),
                  appBar: null,
                  // The libraries the app is limited to, as on the main timeline.
                  topSliverWidget: scope.temporary ? null : const AppScopeNotice(),
                  bottomSheet: scope.kind == LocateScopeKind.partner
                      ? const PartnerDetailBottomSheet()
                      : const GeneralBottomSheet(minChildSize: 0.23),
                  showStorageIndicator: scope.kind != LocateScopeKind.partner,
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}

/// Whose timeline this is when it is not the app's, and what became of the search.
class _Notice extends ConsumerWidget {
  const _Notice({required this.scope, required this.throughStack, required this.result});

  final LocateScope scope;
  final bool throughStack;
  final LocateResult? result;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final lines = <(IconData, String, Key)>[];

    switch (scope.kind) {
      case LocateScopeKind.shown:
        break;
      case LocateScopeKind.own:
        lines.add((Icons.photo_library_outlined, context.t.skylab_locate_scope_own, const Key('skylab_locate_scope')));
      case LocateScopeKind.partner:
        final partner = ref.watch(
          skylabLibraryDirectoryProvider.select((directory) => directory?.partner(scope.partnerId ?? '')?.user),
        );
        final name = partner == null ? null : (partner.name.trim().isNotEmpty ? partner.name.trim() : partner.email);
        lines.add((
          Icons.photo_library_outlined,
          name == null
              // The partner no longer shares: the timeline is empty, and says why.
              ? context.t.skylab_locate_scope_partner_gone
              : context.t.skylab_locate_scope_partner(user: name),
          const Key('skylab_locate_scope'),
        ));
    }

    final result = this.result;
    if (result != null && result.end != LocateEnd.cancelled) {
      if (result.found) {
        if (throughStack) {
          lines.add((Icons.burst_mode_outlined, context.t.skylab_locate_in_stack, const Key('skylab_locate_stack')));
        }
      } else {
        lines.add((
          Icons.info_outline,
          result.dayIndex != null ? context.t.skylab_locate_day_only : context.t.skylab_locate_not_found,
          const Key('skylab_locate_missing'),
        ));
      }
    }

    if (lines.isEmpty) {
      return const SizedBox.shrink();
    }
    final style = context.textTheme.bodySmall?.copyWith(color: context.colorScheme.onSurfaceVariant);
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 8, 16, 4),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          for (final (icon, text, key) in lines)
            Padding(
              padding: const EdgeInsets.symmetric(vertical: 2),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Padding(
                    padding: const EdgeInsets.only(top: 1, right: 8),
                    child: Icon(icon, size: 16, color: context.colorScheme.onSurfaceVariant),
                  ),
                  Expanded(
                    child: Text(text, key: key, style: style),
                  ),
                ],
              ),
            ),
        ],
      ),
    );
  }
}
