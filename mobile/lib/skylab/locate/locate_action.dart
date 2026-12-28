// SL-007 – View in timeline: the action of the viewer's menu.
//
// Upstream's menu has the item already. It switched to the Photos tab, which closes whatever
// the asset was opened from, scrolled to the header of the asset's day, and was offered for
// the user's own assets only. The fork keeps the item and the label and replaces what it does
// (two lines in utils/action_button.utils.dart):
//
// 1. Where the asset lies is read from the app's database (two rows by ID).
// 2. An asset without a place in a timeline is explained, and the viewer stays open.
// 3. From a timeline that is chronological already the viewer closes onto the asset.
// 4. From anywhere else the viewer closes and the timeline opens on top of the screen the
//    asset was opened from. Going back returns to that screen as it was: its results are
//    not fetched again, and the asset that was looked at is marked there.
//
// The viewer is closed rather than kept below the timeline. The app has one "current asset"
// for all viewers, and a viewer answers any timeline's reload by making the asset of its own
// page the current one when it does not find the current one in its own timeline
// (`_onTimelineReloadEvent` in asset_viewer.page.dart). As that code reads, a viewer left
// below a second one could so hand the menu of the viewer on screen another photograph. That
// was read, not reproduced; closing the first viewer makes the question moot, and frees the
// picture it holds.

import 'dart:async';

import 'package:auto_route/auto_route.dart';
import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/domain/utils/event_stream.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/providers/background_sync.provider.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/skylab/library/widgets/owner_badge.dart';
import 'package:immich_mobile/skylab/locate/locate_binding.dart';
import 'package:immich_mobile/skylab/locate/locate_highlight.dart';
import 'package:immich_mobile/skylab/locate/locate_model.dart';
import 'package:immich_mobile/skylab/locate/locate_providers.dart';
import 'package:immich_mobile/skylab/locate/locate_search.dart';
import 'package:immich_mobile/skylab/locate/widgets/locate_timeline.page.dart';
import 'package:immich_mobile/skylab/perf/perf_log.dart';
import 'package:immich_mobile/utils/action_button.utils.dart';

/// A calendar: the action goes to a date, where upstream's magnifying glass over a picture
/// reads as one more search next to "View similar photos".
const IconData skylabViewInTimelineIcon = Icons.calendar_month_outlined;

/// Whether the viewer's menu offers "View in timeline".
///
/// Everywhere a photograph or video that has a place in a timeline can be opened, whoever
/// owns it. Not in the trash, the archive and the locked folder: nothing there has one
/// (upstream and the web application leave it out there too). An asset that turns out to
/// have none, for a reason the menu cannot know, is explained when the item is chosen.
bool skylabOffersViewInTimeline(ActionButtonContext context) =>
    !context.isInLockedView &&
    context.timelineOrigin != TimelineOrigin.trash &&
    context.timelineOrigin != TimelineOrigin.archive &&
    context.timelineOrigin != TimelineOrigin.lockedFolder;

/// How long the one sync is given that looks for an asset the database does not hold.
const kLocateSyncTimeout = Duration(seconds: 20);

/// How long the tile of the asset that was looked at is marked after the way back.
const kLocateReturnHighlight = Duration(milliseconds: 2200);

/// Shows [asset] where it lies in its timeline. [context] is the viewer's.
Future<void> skylabViewInTimeline(BuildContext context, BaseAsset asset) async {
  final watch = Stopwatch()..start();
  final container = ProviderScope.containerOf(context, listen: false);
  final navigator = Navigator.of(context);
  final route = ModalRoute.of(context);
  final router = context.router;
  // The timeline the asset was opened from, where there is one.
  TimelineService? origin;
  try {
    origin = container.read(timelineServiceProvider);
  } on Object {
    origin = null;
  }

  // Right after a start the stored choice of libraries may still be on its way.
  await _situationKnown(container);
  final resolver = container.read(skylabLocateResolverProvider);
  var decision = await resolver.resolve(asset);
  PerfLog.instance.time('locate.resolve', watch.elapsed);
  if (!context.mounted) {
    return;
  }

  // Not in the app's copy of the library: one sync, which can be given up, then once more.
  if (decision case LocateNo(why: LocateRefusal.notSynchronised) when asset.hasRemote) {
    final again = await _afterOneSync(context, container, () => resolver.resolve(asset));
    if (again == null || !context.mounted) {
      return;
    }
    decision = again;
  }

  switch (decision) {
    case LocateNo():
      PerfLog.instance.event('locate.refused');
      await _explain(context, container, decision);
    case LocateGo():
      if (origin != null && (origin.origin == TimelineOrigin.main || skylabIsLocateTimeline(origin))) {
        if (await _inPlace(origin, decision)) {
          if (context.mounted) {
            await router.maybePop();
          }
          return;
        }
        if (!context.mounted) {
          return;
        }
      }
      await _open(go: decision, asset: asset, origin: origin, navigator: navigator, route: route, router: router);
  }
}

/// Waits, briefly, until it is known which libraries the app shows.
Future<void> _situationKnown(ProviderContainer container) async {
  if (container.read(skylabLocateSituationProvider) != null) {
    return;
  }
  final known = Completer<void>();
  final subscription = container.listen(skylabLocateSituationProvider, (_, situation) {
    if (situation != null && !known.isCompleted) {
      known.complete();
    }
  });
  try {
    await known.future.timeout(const Duration(seconds: 3), onTimeout: () {});
  } finally {
    subscription.close();
  }
}

/// The timeline below the viewer shows the asset, if it is a timeline on screen and has it.
Future<bool> _inPlace(TimelineService origin, LocateGo go) async {
  final request = LocateRequest.of(go);
  EventStream.shared.emit(LocateInTimelineEvent(origin, request));
  // Events are delivered in a turn of their own. A request nobody took has no timeline.
  await Future<void>.delayed(Duration.zero);
  if (!request.taken) {
    request.abandon();
    return false;
  }
  final result = await request.done.timeout(
    const Duration(seconds: 6),
    onTimeout: () => const LocateResult(LocateEnd.cancelled),
  );
  return result.found;
}

Future<void> _open({
  required LocateGo go,
  required BaseAsset asset,
  required TimelineService? origin,
  required NavigatorState navigator,
  required ModalRoute<Object?>? route,
  required StackRouter router,
}) async {
  // The viewer goes first, and is gone before the timeline comes: a route pushed above one
  // that is leaving belongs to it and leaves with it.
  final closed = await router.maybePop();
  if (closed && route != null) {
    try {
      await route.completed.timeout(const Duration(milliseconds: 1500));
    } on TimeoutException {
      // Shown above the viewer then; the way back still works.
    }
  }
  if (!navigator.mounted) {
    return;
  }
  PerfLog.instance.event('locate.opened');
  await navigator.push(MaterialPageRoute<void>(builder: (_) => LocateTimelinePage(go: go)));

  // Back where the asset was opened from: its tile is marked for a moment, nothing moves.
  final key = LocateKey.of(asset);
  if (origin != null && key != null && navigator.mounted) {
    try {
      ProviderScope.containerOf(
        navigator.context,
        listen: false,
      ).read(skylabLocateHighlightProvider.notifier).show(key, origin, duration: kLocateReturnHighlight);
    } on Object {
      // The app is closing, or signed out meanwhile.
    }
  }
}

/// Runs one sync with the server under a dialog that can be cancelled, then [resolve] again.
/// Null when it was cancelled.
Future<LocateDecision?> _afterOneSync(
  BuildContext context,
  ProviderContainer container,
  Future<LocateDecision> Function() resolve,
) async {
  final navigator = Navigator.of(context, rootNavigator: true);
  var open = true;
  var cancelled = false;
  unawaited(
    showDialog<void>(
      context: context,
      barrierDismissible: false,
      builder: (dialog) => AlertDialog(
        key: const Key('skylab_locate_syncing'),
        content: Row(
          children: [
            const SizedBox(width: 24, height: 24, child: CircularProgressIndicator(strokeWidth: 3)),
            const SizedBox(width: 20),
            Expanded(child: Text(dialog.t.skylab_locate_syncing)),
          ],
        ),
        actions: [
          TextButton(
            onPressed: () {
              cancelled = true;
              Navigator.of(dialog).pop();
            },
            child: Text(dialog.t.cancel),
          ),
        ],
      ),
    ).whenComplete(() => open = false),
  );

  LocateDecision decision = const LocateNo(LocateRefusal.notSynchronised);
  try {
    await container.read(backgroundSyncProvider).syncRemote().timeout(kLocateSyncTimeout, onTimeout: () => false);
    if (!cancelled) {
      decision = await resolve();
    }
  } on Object {
    // No connection, or the sync failed: the asset is still not there.
  }
  if (open && navigator.mounted) {
    navigator.pop();
  }
  PerfLog.instance.event('locate.synced');
  return cancelled ? null : decision;
}

Future<void> _explain(BuildContext context, ProviderContainer container, LocateNo no) async {
  String? ownerName;
  final ownerId = no.ownerId;
  if (ownerId != null) {
    try {
      final owner = await container.read(skylabOwnerProvider(ownerId).future).timeout(const Duration(seconds: 2));
      ownerName = owner == null ? null : (owner.name.trim().isNotEmpty ? owner.name.trim() : owner.email);
    } on Object {
      ownerName = null;
    }
  }
  if (!context.mounted) {
    return;
  }
  await showDialog<void>(
    context: context,
    builder: (dialog) => AlertDialog(
      key: const Key('skylab_locate_refusal'),
      title: Text(dialog.t.skylab_locate_refused_title),
      content: Text(
        locateRefusalText(dialog, no.why, ownerName: ownerName),
        key: Key('skylab_locate_why_${no.why.name}'),
      ),
      actions: [TextButton(onPressed: () => Navigator.of(dialog).pop(), child: Text(dialog.t.ok))],
    ),
  );
}

/// The sentence for each reason an asset has no place in a timeline.
String locateRefusalText(BuildContext context, LocateRefusal why, {String? ownerName}) => switch (why) {
  LocateRefusal.trashed => context.t.skylab_locate_why_trashed,
  LocateRefusal.archived => context.t.skylab_locate_why_archived,
  LocateRefusal.locked => context.t.skylab_locate_why_locked,
  LocateRefusal.hidden => context.t.skylab_locate_why_hidden,
  LocateRefusal.albumOnly =>
    ownerName == null
        ? context.t.skylab_locate_why_album_only
        : context.t.skylab_locate_why_album_only_named(user: ownerName),
  LocateRefusal.notSynchronised => context.t.skylab_locate_why_not_synchronised,
  LocateRefusal.deviceNotShown => context.t.skylab_locate_why_device,
  LocateRefusal.noDate => context.t.skylab_locate_why_no_date,
  LocateRefusal.unknown => context.t.skylab_locate_why_unknown,
};
