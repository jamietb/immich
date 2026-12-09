// SL-002 / SL-003 / SL-004 – Riverpod wiring for searching the app's own database.

import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/providers/infrastructure/db.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/local_search.repository.dart';

/// Answers searches from the app's own database.
final skylabLocalSearchProvider = Provider<LocalAssetSearch>((ref) => DriftLocalAssetSearch(ref.watch(driftProvider)));

/// The values the filter pickers offer: those that exist in the libraries the
/// search screen currently covers.
final skylabSearchFacetsProvider = FutureProvider.autoDispose<SearchFacets>((ref) {
  final scope = ref.watch(skylabResolvedScopeProvider);
  return ref.watch(skylabLocalSearchProvider).facets(scope.ownerIds);
});

/// The albums this account can open, ID to current name, kept current by the
/// sync. A saved search stores album IDs; this is where their names of today
/// come from, and an ID that is not in it is an album that was deleted or is no
/// longer shared.
final skylabAlbumsProvider = StreamProvider<Map<String, String>>(
  (ref) => ref.watch(skylabLocalSearchProvider).watchAlbums(),
);
