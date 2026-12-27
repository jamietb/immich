// SL-002 – Global Library Filtering.
//
// What the screens outside search show under the app-wide choice of libraries.
// Each function is called from a one-line hook in an upstream screen and returns
// null when the choice is "all libraries", so upstream's own code runs unchanged.
//
// Everything here reads the device's database with an explicit list of owners.
// That matters twice over: it is efficient (the database filters, nothing is
// loaded to be thrown away), and it is the only safe way, because the same
// table still holds the assets of people who stopped sharing.

import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/person.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/perf/performance.provider.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/search.providers.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

/// The category screens that follow the app-wide choice.
enum ScopedCategory { videos, recentlyTaken, recentlyAdded, favourites }

/// The app-wide choice, or null while the stored choice is still being read.
/// Until it is known nothing may be shown: a restriction must not be bypassed
/// during the first moments after launch.
ResolvedLibraryScope? _appScope(Ref ref) {
  final loaded = ref.watch(skylabLibraryPrefsProvider.select((state) => state.loaded));
  return loaded ? ref.watch(skylabGlobalScopeProvider) : null;
}

/// Whether the app is limited to chosen libraries. Null until the stored choice has been read.
/// It depends on the choice alone, not on who shares at the moment.
bool? skylabAppRestricted(Ref ref) {
  final loaded = ref.watch(skylabLibraryPrefsProvider.select((state) => state.loaded));
  return loaded ? ref.watch(skylabLibraryPrefsProvider.select((state) => !state.prefs.global.isAll)) : null;
}

TimelineService _empty(Ref ref, TimelineOrigin origin) {
  final service = ref.watch(timelineFactoryProvider).fromAssets(const [], origin);
  ref.onDispose(service.dispose);
  return service;
}

TimelineService _fromDatabase(
  Ref ref,
  ResolvedLibraryScope scope,
  SkylabQuery query,
  TimelineOrigin origin, {
  bool collapseStacks = false,
}) {
  final request = LocalSearchRequest(
    query: query,
    ownerIds: scope.ownerIds,
    currentUserId: scope.ownUserId,
    now: DateTime.now(),
  );
  final service = TimelineService(
    ref
        .watch(skylabLocalSearchProvider)
        .timeline(
          request,
          groupBy: ref.watch(timelineFactoryProvider).groupBy,
          origin: origin,
          collapseStacks: collapseStacks,
        ),
  );
  ref.onDispose(service.dispose);
  return service;
}

/// The main timeline under the app-wide choice, or null to use upstream's own.
TimelineService? skylabMainTimeline(Ref ref) {
  // SL-006: Browse-only mode changes what the main timeline is read from (the server's library
  // alone); the timeline is built again when the mode is turned on or off.
  ref.watch(skylabBrowseOnlyProvider);
  // With all libraries shown this must rebuild upstream's timeline exactly when upstream would,
  // and never because the partner list changed: at sign-out the database is emptied under the
  // timeline, and a timeline created at that moment asks for assets that are gone.
  final restricted = skylabAppRestricted(ref);
  if (restricted == false) {
    return null;
  }
  final scope = _appScope(ref);
  if (scope == null || !scope.canSearch) {
    return _empty(ref, TimelineOrigin.main);
  }
  if (scope.includesOwn) {
    // The user's own library is in: upstream's timeline does the job for the chosen owners,
    // including photos on the device that are not uploaded yet.
    final service = ref.watch(timelineFactoryProvider).main(scope.ownerIds.toList()..sort());
    ref.onDispose(service.dispose);
    return service;
  }
  // Partner libraries only. Upstream's timeline query always adds the photos on
  // this device, which are the user's own, so the database is asked directly.
  return _fromDatabase(ref, scope, SkylabQuery.empty(), TimelineOrigin.main, collapseStacks: true);
}

/// The owners whose assets the map shows, or null to use upstream's own rule
/// (the user, plus timeline partners when the map's partner switch is on).
List<String>? skylabMapUsers(Ref ref) {
  final scope = _appScope(ref);
  if (scope == null) {
    return const [];
  }
  return scope.isRestricted ? (scope.ownerIds.toList()..sort()) : null;
}

/// A category screen under the app-wide choice, or null to use upstream's own.
TimelineService? skylabCategoryTimeline(Ref ref, ScopedCategory category) {
  final scope = _appScope(ref);
  final origin = switch (category) {
    ScopedCategory.videos => TimelineOrigin.video,
    ScopedCategory.recentlyTaken => TimelineOrigin.remoteAssets,
    ScopedCategory.recentlyAdded => TimelineOrigin.recentlyAdded,
    ScopedCategory.favourites => TimelineOrigin.favorite,
  };
  if (scope == null || (scope.isRestricted && !scope.canSearch)) {
    return _empty(ref, origin);
  }
  if (!scope.isRestricted) {
    return null;
  }
  switch (category) {
    case ScopedCategory.favourites:
      // Favourites are personal: the server never reports a partner's asset as a
      // favourite. Upstream's screen is right whenever the own library is shown.
      return scope.includesOwn ? null : _empty(ref, origin);
    case ScopedCategory.videos:
      return _fromDatabase(
        ref,
        scope,
        SkylabQuery(
          base: emptySearchFilter(),
          advanced: const AdvancedCriteria(media: MediaCriteria(kinds: {MediaKind.video})),
        ),
        origin,
      );
    case ScopedCategory.recentlyTaken:
      return _fromDatabase(ref, scope, SkylabQuery.empty(), origin);
    case ScopedCategory.recentlyAdded:
      return _fromDatabase(ref, scope, SkylabQuery(base: emptySearchFilter(), sort: SearchSort.uploadedNewest), origin);
  }
}

/// The photos of one city. Always answered from the database with explicit
/// owners: upstream's own query has no owner condition at all, so it would also
/// list assets of people who no longer share with this account.
TimelineService skylabPlaceTimeline(Ref ref, String place) {
  final scope = _appScope(ref);
  if (scope == null || (scope.isRestricted && !scope.canSearch)) {
    return _empty(ref, TimelineOrigin.place);
  }
  final query = SkylabQuery(
    base: emptySearchFilter().copyWith(location: SearchLocationFilter(city: place)),
  );
  if (scope.isRestricted) {
    return _fromDatabase(ref, scope, query, TimelineOrigin.place);
  }
  // Everything this account may see: its own library and every partner who shares.
  final everyone = resolveLibraryScope(
    LibraryScope.custom({scope.ownUserId, ...scope.partnerIds}),
    ownUserId: scope.ownUserId,
    directory: ref.watch(skylabLibraryDirectoryProvider),
  );
  return _fromDatabase(ref, everyone, query, TimelineOrigin.place);
}

/// The photos of one person under the app-wide choice, or null to use upstream's own.
TimelineService? skylabPersonTimeline(Ref ref, Person person) {
  final scope = _appScope(ref);
  if (scope == null || (scope.isRestricted && !scope.canSearch)) {
    return _empty(ref, TimelineOrigin.person);
  }
  if (!scope.isRestricted) {
    return null;
  }
  return _fromDatabase(
    ref,
    scope,
    SkylabQuery(base: emptySearchFilter().copyWith(people: {person})),
    TimelineOrigin.person,
  );
}

/// The cities with photos under the app-wide choice, or null to use upstream's
/// own list (the user's own library).
Future<List<(String, String)>>? skylabPlaces(Ref ref) {
  final scope = _appScope(ref);
  if (scope == null || (scope.isRestricted && !scope.canSearch)) {
    return Future.value(const []);
  }
  if (!scope.isRestricted) {
    return null;
  }
  return ref
      .watch(skylabLocalSearchProvider)
      .places(scope.ownerIds)
      .then((places) => [for (final place in places) (place.city, place.assetId)]);
}

/// The people who appear in the libraries chosen for the app, or null when
/// every person is to be listed (the choice is "all libraries").
final skylabPeopleInScopeProvider = FutureProvider.autoDispose<Set<String>?>((ref) async {
  final scope = _appScope(ref);
  if (scope == null || (scope.isRestricted && !scope.canSearch)) {
    return const {};
  }
  if (!scope.isRestricted) {
    return null;
  }
  return ref.watch(skylabLocalSearchProvider).personIdsIn(scope.ownerIds);
});

/// Whether a person is listed, given [skylabPeopleInScopeProvider]. Nobody is
/// listed until the answer is known.
bool skylabPersonShown(AsyncValue<Set<String>?> inScope, String personId) =>
    inScope.maybeWhen(data: (ids) => ids == null || ids.contains(personId), orElse: () => false);

/// Whether the user's own library is among the libraries the app shows. Things
/// that only exist for the own library (memories, favourites) follow it.
///
/// It counts as shown until the stored choice is known to exclude it: what
/// depends on this is the user's own data, so there is nobody else's to protect
/// while the choice is still being read.
final skylabOwnLibraryShownProvider = Provider<bool>((ref) {
  try {
    if (!ref.watch(skylabLibraryPrefsProvider.select((state) => state.loaded))) {
      return true;
    }
    final scope = ref.watch(skylabGlobalScopeProvider);
    return !scope.isRestricted || (scope.canSearch && scope.includesOwn);
  } on Object {
    // The stored choice cannot be read at all. The own library is then shown: see above.
    return true;
  }
});

/// An asset's owner, when it is not the signed-in user.
String? foreignOwnerId(BaseAsset? asset, String? ownUserId) =>
    asset is RemoteAsset && ownUserId != null && asset.ownerId != ownUserId ? asset.ownerId : null;
