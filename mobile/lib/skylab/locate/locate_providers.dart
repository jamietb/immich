// SL-007 – View in timeline: what is known when the question is asked, and the timelines
// that answer it.
//
// No timeline is made for this feature. An asset is shown in the app's main timeline as it
// is (the libraries chosen for the app), or, when it is not among them, in the timeline of
// its owner's library alone: upstream's main timeline of the user for the user's own assets,
// and the server's assets of one partner (the statement of SL-006's Browse-only timeline)
// for a partner's. Every one of them names its owners, and a partner is one only for as long
// as the list of partners says so.

import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/timeline.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/providers/infrastructure/db.provider.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/library/scoped_screens.dart';
import 'package:immich_mobile/skylab/locate/locate_model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/perf/performance.provider.dart';
import 'package:immich_mobile/skylab/perf/timeline_window.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/search.providers.dart';

/// What the app shows now and who shares with this account. Null while the stored choice of
/// libraries is still being read, or nobody is signed in: nothing is decided then.
final skylabLocateSituationProvider = Provider<LocateSituation?>((ref) {
  final ownUserId = ref.watch(currentUserProvider.select((user) => user?.id));
  if (ownUserId == null) {
    return null;
  }
  final restricted = skylabAppRestricted(ref);
  if (restricted == null) {
    return null;
  }
  final browseOnly = ref.watch(skylabBrowseOnlyProvider);
  final directory = ref.watch(skylabLibraryDirectoryProvider);
  final Set<String> shown;
  if (restricted) {
    final scope = ref.watch(skylabGlobalScopeProvider);
    shown = scope.canSearch ? scope.ownerIds : const {};
  } else {
    // Upstream's main timeline: the user and the partners shown in the timeline.
    shown = {ownUserId, ...?ref.watch(timelineUsersProvider).valueOrNull};
  }
  return LocateSituation(
    ownUserId: ownUserId,
    shownOwnerIds: shown,
    shownIncludesDevice: shown.contains(ownUserId) && !browseOnly,
    // The list that decides what the app shows anywhere: read from the database it is not
    // the server's word, and still nothing of a library that is missing from it is shown.
    sharingPartnerIds: directory?.partnerIds ?? const {},
    browseOnly: browseOnly,
  );
});

/// Where an asset lies, from the app's own database.
class LocateResolver {
  const LocateResolver({required this.search, required this.situation});

  final LocalAssetSearch search;
  final LocateSituation? Function() situation;

  Future<LocateDecision> resolve(BaseAsset asset) async {
    final situation = this.situation();
    final key = LocateKey.of(asset);
    if (situation == null || key == null) {
      return const LocateNo(LocateRefusal.unknown);
    }
    final remoteId = key.remoteId;
    if (remoteId == null) {
      return decideForDevice(placement: await search.devicePlacement(key.localId!), situation: situation);
    }
    // Somebody who shares no library: said by the asset itself, and nothing is looked up.
    final stranger = ownerWithoutLibrary(asset, situation);
    if (stranger != null) {
      return LocateNo(LocateRefusal.albumOnly, ownerId: stranger);
    }
    final rows = await search.placements(situation.allowedOwnerIds, remoteId);
    final placement = rows.where((row) => row.assetId == remoteId).firstOrNull;
    final primaryId = placement?.stackPrimaryId;
    final primary = primaryId == null ? null : rows.where((row) => row.assetId == primaryId).firstOrNull;
    return decideForRemote(placement: placement, primary: primary, situation: situation);
  }
}

final skylabLocateResolverProvider = Provider<LocateResolver>(
  (ref) => LocateResolver(
    search: ref.watch(skylabLocalSearchProvider),
    situation: () => ref.read(skylabLocateSituationProvider),
  ),
);

/// The assets one owner has on the server, as a timeline: the statement of SL-006's
/// Browse-only timeline (days from a query a sync cannot starve, pages read by day). The
/// database is reached through this provider so that a test can stand in for it.
final skylabOwnerLibraryProvider = Provider<TimelineQuery Function(List<String> ownerIds, GroupAssetsBy groupBy)>((
  ref,
) {
  final db = ref.watch(driftProvider);
  return (ownerIds, groupBy) => remoteOnlyTimeline(db, ownerIds, groupBy, TimelineOrigin.remoteAssets);
});

/// The timelines that were opened to show an asset. A viewer opened from one of them is in
/// a chronological timeline already, as one opened from the main timeline is.
final _opened = Expando<bool>('skylab.locate.timeline');

bool skylabIsLocateTimeline(TimelineService service) => _opened[service] ?? false;

TimelineService _mark(TimelineService service) {
  _opened[service] = true;
  return service;
}

/// The timeline of [scope], for the page that shows an asset in it.
TimelineService skylabLocateTimeline(Ref ref, LocateScope scope) {
  TimelineService nothing(TimelineOrigin origin) {
    final service = ref.watch(timelineFactoryProvider).fromAssets(const [], origin);
    ref.onDispose(service.dispose);
    return service;
  }

  switch (scope.kind) {
    case LocateScopeKind.shown:
      // As `timelineServiceProvider` builds the main timeline (providers/infrastructure/
      // timeline.provider.dart): the fork's own under a choice of libraries, else upstream's.
      final scoped = skylabMainTimeline(ref);
      if (scoped != null) {
        return _mark(scoped);
      }
      final users = ref.watch(timelineUsersProvider).valueOrNull ?? const <String>[];
      final service = ref.watch(timelineFactoryProvider).main(users);
      ref.onDispose(service.dispose);
      return _mark(service);

    case LocateScopeKind.own:
      final ownUserId = ref.watch(currentUserProvider.select((user) => user?.id));
      if (ownUserId == null) {
        return nothing(TimelineOrigin.main);
      }
      // Browse-only mode changes what the user's timeline is read from.
      ref.watch(skylabBrowseOnlyProvider);
      final service = ref.watch(timelineFactoryProvider).main([ownUserId]);
      ref.onDispose(service.dispose);
      return _mark(service);

    case LocateScopeKind.partner:
      final ownUserId = ref.watch(currentUserProvider.select((user) => user?.id));
      final directory = ref.watch(skylabLibraryDirectoryProvider);
      final partnerId = scope.partnerId;
      // A partner is one for as long as the list says so, and only a list that is there
      // says so: without it nothing of anybody else is shown.
      if (ownUserId == null || directory == null || partnerId == null || partnerId == ownUserId) {
        return nothing(TimelineOrigin.remoteAssets);
      }
      final resolved = resolveLibraryScope(
        LibraryScope.custom({partnerId}),
        ownUserId: ownUserId,
        directory: directory,
      );
      if (!resolved.canSearch || resolved.ownerIds.isEmpty) {
        return nothing(TimelineOrigin.remoteAssets);
      }
      final service = TimelineService(
        ref.watch(skylabOwnerLibraryProvider)(
          resolved.ownerIds.toList()..sort(),
          ref.watch(timelineFactoryProvider).groupBy,
        ),
      );
      ref.onDispose(service.dispose);
      return _mark(service);
  }
}
