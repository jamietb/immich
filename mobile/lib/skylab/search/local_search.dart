// SL-002 / SL-003 / SL-004 – searching the app's own database.
//
// The app keeps every asset it may show (the user's and every partner's, with
// EXIF, albums, people and faces) in a local database that the sync keeps
// current. Most conditions of a search can therefore be answered on the device:
// exactly, completely, with a true count, and offline. This file is the
// contract for that; the implementation is local_search.repository.dart.
//
// Only three things need the server, because the app does not hold their data:
// smart (ranked) search, text recognition search and tags. For those the server
// supplies candidates and [LocalAssetSearch.filterIds] checks them.

import 'package:flutter/foundation.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/timeline.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/skylab/locate/locate_model.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

/// One search as the local database has to answer it.
@immutable
class LocalSearchRequest {
  final SkylabQuery query;

  /// The only owners whose assets may be returned. Assets of anyone else are in
  /// the same table (former partners, other members of shared albums) and must
  /// never match, so this is always applied and an empty set matches nothing.
  final Set<String> ownerIds;

  /// The signed-in user. Favourites and face data are only known for this user's own assets.
  final String currentUserId;

  /// The device's local time, for relative dates.
  final DateTime now;

  const LocalSearchRequest({
    required this.query,
    required this.ownerIds,
    required this.currentUserId,
    required this.now,
  });
}

/// Values that exist in the chosen libraries, for the pickers of the filter sheet.
@immutable
class SearchFacets {
  final List<String> makes;
  final List<String> models;
  final List<String> lenses;
  final List<String> countries;
  final List<String> states;
  final List<String> cities;

  /// Lower-case file extensions without the dot, most frequent first.
  final List<String> extensions;

  const SearchFacets({
    this.makes = const [],
    this.models = const [],
    this.lenses = const [],
    this.countries = const [],
    this.states = const [],
    this.cities = const [],
    this.extensions = const [],
  });
}

/// A place with photos in the chosen libraries.
@immutable
class ScopedPlace {
  final String city;

  /// An asset taken there, for the cover picture.
  final String assetId;

  const ScopedPlace({required this.city, required this.assetId});
}

abstract interface class LocalAssetSearch {
  /// The matching assets in the query's order, [limit] of them from [offset].
  ///
  /// The parts of the base filter that only the server can answer (smart text,
  /// "similar to" asset, text recognition, tags) are not evaluated here.
  Future<List<RemoteAsset>> page(LocalSearchRequest request, {required int offset, required int limit});

  /// How many assets match. Exact.
  Future<int> count(LocalSearchRequest request);

  /// The members of [assetIds] that match [request]. Used to check candidates
  /// the server returned. An ID the database does not know never matches.
  Future<Set<String>> filterIds(LocalSearchRequest request, Iterable<String> assetIds);

  /// Distinct values among the timeline-visible assets of [ownerIds].
  Future<SearchFacets> facets(Set<String> ownerIds);

  /// A live timeline of the matching assets, grouped by date like every other
  /// timeline in the app. It re-reads itself when the underlying data changes.
  ///
  /// With [collapseStacks] only the primary asset of each stack is listed, as
  /// the main timeline does. With `SearchSort.uploadedNewest` assets are grouped
  /// and ordered by upload date; otherwise by the date taken, newest first.
  TimelineQuery timeline(
    LocalSearchRequest request, {
    required GroupAssetsBy groupBy,
    required TimelineOrigin origin,
    bool collapseStacks = false,
  });

  /// An even sample of the visible assets of [ownerIds] (of the archive when [archive] is
  /// set): at most [count] IDs, the same ones every time until the library changes. Empty
  /// when the database holds none of them.
  Future<List<String>> sampleIds(Set<String> ownerIds, int count, {bool archive = false});

  /// The cities with photos among the timeline-visible assets of [ownerIds], by name.
  Future<List<ScopedPlace>> places(Set<String> ownerIds);

  /// The people who appear (visible face) on at least one timeline-visible asset of [ownerIds].
  Future<Set<String>> personIdsIn(Set<String> ownerIds);

  /// The albums this account can open (its own and those shared with it), as
  /// the sync last brought them: ID to current name. An album that was deleted,
  /// or that the account no longer has access to, is not in it.
  Future<Map<String, String>> albums();

  /// [albums], again whenever an album is added, renamed or removed.
  Stream<Map<String, String>> watchAlbums();

  /// Who owns the assets in [albumIds]. An album can hold assets of several
  /// people, and being able to open the album is what gives access to them.
  Future<Set<String>> albumOwnerIds(Set<String> albumIds);

  /// Where [assetId] lies (SL-007), when it belongs to one of [ownerIds]: its own row, and
  /// the row of its stack's primary asset when another asset stands for it in a timeline.
  /// Empty when the database does not hold it or it belongs to somebody else. Two rows at
  /// most, read by their IDs.
  Future<List<AssetPlacement>> placements(Set<String> ownerIds, String assetId);

  /// Where a photograph of the device lies (SL-007). The device's photographs are the
  /// user's own, so no owner is named.
  Future<DevicePlacement?> devicePlacement(String localId);

  /// What [field] orders by, as a number, for each of [assetIds] that belongs
  /// to [ownerIds] and has a value. For the fields a search result from the
  /// server does not carry: file size, rating and the file's modification time.
  Future<Map<String, num>> sortValues(Set<String> ownerIds, Iterable<String> assetIds, SortField field);
}
