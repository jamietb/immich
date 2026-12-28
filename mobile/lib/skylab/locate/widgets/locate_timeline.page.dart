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
  var _noteDismissed = false;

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
        // Looking for the asset: the way back cancels it. The line keeps its place when the
        // search is over. Nothing on this page may change the height of the timeline once it
        // stands at the asset: at the end of a timeline a change of height moves it during
        // layout, and upstream's scrubber answers a scroll that starts there by writing state.
        bottom: PreferredSize(
          preferredSize: const Size.fromHeight(2),
          child: SizedBox(
            height: 2,
            child: result == null
                ? const LinearProgressIndicator(key: Key('skylab_locate_progress'), minHeight: 2)
                : null,
          ),
        ),
      ),
      body: Stack(
        children: [
          Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // Above the timeline, not in it: it stays in view wherever the asset lies.
              _ScopeLine(scope: scope),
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
          // What became of the search, over the timeline and not beside it (see above).
          if (!_noteDismissed && result != null)
            _ResultNote(
              result: result,
              throughStack: widget.go.throughStack,
              onDismissed: () => setState(() => _noteDismissed = true),
            ),
        ],
      ),
    );
  }
}

/// Whose timeline this is, when it is not the app's.
class _ScopeLine extends ConsumerWidget {
  const _ScopeLine({required this.scope});

  final LocateScope scope;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final String text;
    switch (scope.kind) {
      case LocateScopeKind.shown:
        return const SizedBox.shrink();
      case LocateScopeKind.own:
        text = context.t.skylab_locate_scope_own;
      case LocateScopeKind.partner:
        final partner = ref.watch(
          skylabLibraryDirectoryProvider.select((directory) => directory?.partner(scope.partnerId ?? '')?.user),
        );
        final name = partner == null ? null : (partner.name.trim().isNotEmpty ? partner.name.trim() : partner.email);
        text = name == null
            // The partner no longer shares: the timeline is empty, and says why.
            ? context.t.skylab_locate_scope_partner_gone
            : context.t.skylab_locate_scope_partner(user: name);
    }
    final colour = context.colorScheme.onSurfaceVariant;
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 8, 16, 6),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Padding(
            padding: const EdgeInsets.only(top: 1, right: 8),
            child: Icon(Icons.photo_library_outlined, size: 16, color: colour),
          ),
          Expanded(
            child: Text(
              text,
              key: const Key('skylab_locate_scope'),
              style: context.textTheme.bodySmall?.copyWith(color: colour),
            ),
          ),
        ],
      ),
    );
  }
}

/// A card at the foot of the page: the asset is shown through its stack, or was not found.
/// Nothing when the asset was found as itself.
class _ResultNote extends StatelessWidget {
  const _ResultNote({required this.result, required this.throughStack, required this.onDismissed});

  final LocateResult result;
  final bool throughStack;
  final VoidCallback onDismissed;

  @override
  Widget build(BuildContext context) {
    if (result.end == LocateEnd.cancelled || (result.found && !throughStack)) {
      return const SizedBox.shrink();
    }
    final (IconData icon, String text, Key key) = result.found
        ? (Icons.burst_mode_outlined, context.t.skylab_locate_in_stack, const Key('skylab_locate_stack'))
        : (
            Icons.info_outline,
            result.dayIndex != null ? context.t.skylab_locate_day_only : context.t.skylab_locate_not_found,
            const Key('skylab_locate_missing'),
          );
    final scheme = context.colorScheme;
    return Positioned(
      left: 12,
      right: 12,
      bottom: MediaQuery.paddingOf(context).bottom + 12,
      child: Material(
        elevation: 3,
        color: scheme.inverseSurface,
        borderRadius: const BorderRadius.all(Radius.circular(12)),
        child: Padding(
          padding: const EdgeInsets.fromLTRB(14, 6, 4, 6),
          child: Row(
            children: [
              Icon(icon, size: 18, color: scheme.onInverseSurface),
              const SizedBox(width: 10),
              Expanded(
                child: Text(
                  text,
                  key: key,
                  style: context.textTheme.bodyMedium?.copyWith(color: scheme.onInverseSurface),
                ),
              ),
              IconButton(
                key: const Key('skylab_locate_note_close'),
                tooltip: context.t.close,
                visualDensity: VisualDensity.compact,
                icon: Icon(Icons.close, size: 18, color: scheme.onInverseSurface),
                onPressed: onDismissed,
              ),
            ],
          ),
        ),
      ),
    );
  }
}
