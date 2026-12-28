// Shared builders and fakes for the SkyLab tests (SL-001, SL-002, SL-004): synthetic owners,
// assets, server pages, a fake search endpoint and a fake device database.

import 'dart:async';

import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/timeline.model.dart';
import 'package:immich_mobile/domain/models/user.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/locate/locate_model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:openapi/api.dart' as api;

/// Stable synthetic user IDs. Tests assert on these, never on names.
const ownerId = '00000000-0000-4000-8000-00000000000a';
const alexId = '00000000-0000-4000-8000-0000000000a1';
const blakeId = '00000000-0000-4000-8000-0000000000b1';
const caseyId = '00000000-0000-4000-8000-0000000000c1';
const evanId = '00000000-0000-4000-8000-0000000000e1';

User testUser(String id, String name, {AvatarColor avatarColor = AvatarColor.primary}) => User(
  id: id,
  name: name,
  email: '${name.toLowerCase().replaceAll(' ', '.')}@skylab.test',
  profileChangedAt: DateTime.utc(2026, 1, 1),
  hasProfileImage: false,
  avatarColor: avatarColor,
);

PartnerLibrary partnerLibrary(String id, String name, {bool inTimeline = true}) =>
    PartnerLibrary(user: testUser(id, name), inTimeline: inTimeline);

LibraryDirectory directoryOf(Iterable<PartnerLibrary> partners, {String ownUserId = ownerId}) =>
    LibraryDirectory(ownUserId: ownUserId, partners: partners);

/// Alex and Blake are shown in the timeline, Casey shares but is hidden from it.
/// Evan is nobody's partner: a stranger, or somebody who stopped sharing.
LibraryDirectory standardDirectory({String ownUserId = ownerId}) => directoryOf([
  partnerLibrary(alexId, 'Alex Partner'),
  partnerLibrary(blakeId, 'Blake Partner'),
  partnerLibrary(caseyId, 'Casey Hidden', inTimeline: false),
], ownUserId: ownUserId);

SearchFilter textFilter({String? filename, String? context, String? description, String? ocr}) => SearchFilter(
  filename: filename,
  context: context,
  description: description,
  ocr: ocr,
  people: const {},
  location: const SearchLocationFilter(),
  camera: const SearchCameraFilter(),
  date: const SearchDateFilter(),
  display: const SearchDisplayFilters(isNotInAlbum: false, isArchive: false, isFavorite: false),
  rating: const SearchRatingFilter(),
  mediaType: AssetType.other,
);

var _assetCounter = 0;

/// A server search result owned by [owner]. Every call makes a distinct asset
/// unless [id] is given. [checksum] may repeat across owners on purpose. With
/// [durationMs] it is a video of that length.
api.AssetResponseDto assetDto(String owner, {String? id, String? checksum, String? name, int? durationMs}) {
  final n = _assetCounter++;
  final assetId = id ?? 'asset-${n.toString().padLeft(6, '0')}';
  final date = DateTime.utc(2025, 1, 1).subtract(Duration(minutes: n));
  return api.AssetResponseDto(
    checksum: checksum ?? 'checksum-$assetId',
    createdAt: date,
    duration: durationMs,
    fileCreatedAt: date,
    fileModifiedAt: date,
    hasMetadata: true,
    height: 100,
    id: assetId,
    isArchived: false,
    isEdited: false,
    isFavorite: false,
    isOffline: false,
    isTrashed: false,
    localDateTime: date,
    originalFileName: name ?? '$assetId.jpg',
    originalPath: '/data/$assetId.jpg',
    ownerId: owner,
    thumbhash: null,
    type: durationMs == null ? api.AssetTypeEnum.IMAGE : api.AssetTypeEnum.VIDEO,
    updatedAt: date,
    visibility: api.AssetVisibility.timeline,
    width: 100,
  );
}

List<api.AssetResponseDto> ownedBy(String owner, int count) => [for (var i = 0; i < count; i++) assetDto(owner)];

/// An asset as the device's database holds it. Every call makes a distinct
/// asset unless [id] is given; later calls are older, like [assetDto].
RemoteAsset remoteAsset(
  String owner, {
  String? id,
  String? name,
  DateTime? createdAt,
  DateTime? uploadedAt,
  int? width = 100,
  int? height = 100,
  int? durationMs,
  AssetType type = AssetType.image,
}) {
  final n = _assetCounter++;
  final assetId = id ?? 'asset-${n.toString().padLeft(6, '0')}';
  final date = createdAt ?? DateTime.utc(2025, 1, 1).subtract(Duration(minutes: n));
  return RemoteAsset(
    id: assetId,
    name: name ?? '$assetId.jpg',
    ownerId: owner,
    checksum: 'checksum-$assetId',
    type: type,
    createdAt: date,
    updatedAt: date,
    uploadedAt: uploadedAt,
    width: width,
    height: height,
    durationMs: durationMs,
    isEdited: false,
  );
}

List<RemoteAsset> storedFor(String owner, int count, {String? name}) => [
  for (var i = 0; i < count; i++) remoteAsset(owner, name: name),
];

api.SearchResponseDto searchResponse(List<api.AssetResponseDto> items, {int? nextPage}) => api.SearchResponseDto(
  assets: api.SearchAssetResponseDto(
    count: items.length,
    items: items,
    nextCursor: null,
    nextPage: nextPage?.toString(),
  ),
);

/// One recorded request to the fake server.
typedef PageRequest = ({SearchFilter filter, int page, int? size});

/// A fake search endpoint that serves a fixed list of pages and records requests.
class FakeSearchServer {
  /// Pages in server order; page numbers start at 1.
  final List<List<api.AssetResponseDto>> pages;

  /// Pages (1-based) whose request throws.
  final Set<int> failingPages;

  final List<PageRequest> requests = [];

  /// Called before each page is served, e.g. to cancel or to delay.
  Future<void> Function(int page)? beforeServe;

  FakeSearchServer(this.pages, {Set<int>? failingPages}) : failingPages = failingPages ?? {};

  List<int> get requestedPages => [for (final request in requests) request.page];

  Future<api.SearchResponseDto?> fetch(SearchFilter filter, int page, {int? size}) async {
    requests.add((filter: filter, page: page, size: size));
    await beforeServe?.call(page);
    if (failingPages.contains(page)) {
      throw Exception('network down on page $page');
    }
    if (page > pages.length) {
      return searchResponse(const []);
    }
    return searchResponse(pages[page - 1], nextPage: page < pages.length ? page + 1 : null);
  }
}

/// What the fake device database was asked.
enum LocalCallKind { count, page, filterIds, facets, timeline, places, personIdsIn, sampleIds }

/// One recorded call to [FakeLocalSearch].
class LocalCall {
  final LocalCallKind kind;

  /// The owners the call was limited to.
  final Set<String> ownerIds;
  final LocalSearchRequest? request;
  final int? offset;
  final int? limit;

  /// The candidates of a `filterIds` call.
  final List<String>? assetIds;

  // Only for `timeline` calls.
  final GroupAssetsBy? groupBy;
  final TimelineOrigin? origin;
  final bool? collapseStacks;

  const LocalCall(
    this.kind, {
    required this.ownerIds,
    this.request,
    this.offset,
    this.limit,
    this.assetIds,
    this.groupBy,
    this.origin,
    this.collapseStacks,
  });

  @override
  String toString() => 'LocalCall(${kind.name}, ${ownerIds.length} owners, offset $offset, limit $limit)';
}

/// A hand-written stand-in for the device's database.
///
/// Like the real table it holds assets of every owner it ever saw, including
/// people who do not share (any more), so a test notices when a query is not
/// limited to the owners it was given. An asset matches a request when its
/// owner is one of `request.ownerIds`, its name contains the file-name text of
/// the base filter (if any) and [matches] agrees. Results are newest first.
class FakeLocalSearch implements LocalAssetSearch {
  final List<RemoteAsset> assets;

  /// Decides the conditions this fake does not evaluate itself (advanced criteria and so on).
  bool Function(LocalSearchRequest request, RemoteAsset asset)? matches;

  /// Called before a call is answered: to delay it, to fail it or to cancel the search.
  Future<void> Function(LocalCall call)? before;

  final List<LocalCall> calls = [];

  Map<String, List<ScopedPlace>> placesByOwner = {};
  Map<String, Set<String>> peopleByOwner = {};
  SearchFacets facetsAnswer = const SearchFacets();

  /// The albums the account can open: ID to current name.
  Map<String, String> albumNames = {};

  /// Which assets each album holds: album ID to asset IDs.
  Map<String, Set<String>> albumAssets = {};

  /// What the database knows to sort by (file size, rating, modification time), per asset ID.
  Map<String, num> sortValuesAnswer = {};

  /// How often the albums and the sort values were asked for.
  int albumReads = 0;
  int sortValueReads = 0;

  /// SL-007: the primary asset of each stack (stack ID to asset ID), the day an asset is
  /// shown under when it is not the day of its instant, the photographs of the device, and
  /// the owners each placement was asked with.
  Map<String, String> stackPrimaries = {};
  Map<String, String?> days = {};
  Map<String, DevicePlacement> devicePhotos = {};
  final List<Set<String>> placementOwners = [];

  FakeLocalSearch([Iterable<RemoteAsset> assets = const []]) : assets = assets.toList();

  Iterable<LocalCall> callsOf(LocalCallKind kind) => calls.where((call) => call.kind == kind);

  /// Every owner ID that appeared in any call.
  Set<String> get requestedOwnerIds => {for (final call in calls) ...call.ownerIds};

  List<RemoteAsset> _matching(LocalSearchRequest request) {
    final text = request.query.base.filename?.toLowerCase() ?? '';
    final organisation = request.query.advanced.organisation;
    bool inOneOf(RemoteAsset asset, Iterable<NamedRef> albums) =>
        albums.any((album) => albumAssets[album.id]?.contains(asset.id) ?? false);
    return assets
        .where(
          (asset) =>
              request.ownerIds.contains(asset.ownerId) &&
              (text.isEmpty || asset.name.toLowerCase().contains(text)) &&
              (organisation.albumsAny.isEmpty || inOneOf(asset, organisation.albumsAny)) &&
              !inOneOf(asset, organisation.albumsNone) &&
              (matches?.call(request, asset) ?? true),
        )
        .toList()
      ..sort((a, b) {
        final newest = b.createdAt.compareTo(a.createdAt);
        return newest != 0 ? newest : a.id.compareTo(b.id);
      });
  }

  Future<void> _record(LocalCall call) async {
    calls.add(call);
    await before?.call(call);
  }

  @override
  Future<List<RemoteAsset>> page(LocalSearchRequest request, {required int offset, required int limit}) async {
    await _record(
      LocalCall(LocalCallKind.page, ownerIds: request.ownerIds, request: request, offset: offset, limit: limit),
    );
    return _matching(request).skip(offset).take(limit).toList();
  }

  @override
  Future<int> count(LocalSearchRequest request) async {
    await _record(LocalCall(LocalCallKind.count, ownerIds: request.ownerIds, request: request));
    return _matching(request).length;
  }

  @override
  Future<Set<String>> filterIds(LocalSearchRequest request, Iterable<String> assetIds) async {
    final candidates = assetIds.toList();
    await _record(
      LocalCall(LocalCallKind.filterIds, ownerIds: request.ownerIds, request: request, assetIds: candidates),
    );
    final known = {for (final asset in _matching(request)) asset.id};
    return candidates.where(known.contains).toSet();
  }

  @override
  Future<Map<String, String>> albums() async {
    albumReads++;
    return Map.of(albumNames);
  }

  @override
  Stream<Map<String, String>> watchAlbums() => Stream.value(Map.of(albumNames));

  @override
  Future<Set<String>> albumOwnerIds(Set<String> albumIds) async => {
    for (final asset in assets)
      if (albumIds.any((album) => albumAssets[album]?.contains(asset.id) ?? false)) asset.ownerId,
  };

  @override
  Future<List<AssetPlacement>> placements(Set<String> ownerIds, String assetId) async {
    placementOwners.add(ownerIds);
    AssetPlacement of(RemoteAsset asset) => AssetPlacement(
      assetId: asset.id,
      ownerId: asset.ownerId,
      visibility: asset.visibility,
      trashed: asset.deletedAt != null,
      day: days.containsKey(asset.id) ? days[asset.id] : dayOf(asset.createdAt),
      createdAt: asset.createdAt,
      stackPrimaryId: stackPrimaries[asset.stackId],
    );
    final asked = assets.where((asset) => asset.id == assetId).firstOrNull;
    final primaryId = stackPrimaries[asked?.stackId];
    return [
      for (final asset in assets)
        if ((asset.id == assetId || asset.id == primaryId) && ownerIds.contains(asset.ownerId)) of(asset),
    ];
  }

  @override
  Future<DevicePlacement?> devicePlacement(String localId) async => devicePhotos[localId];

  /// The day the device shows an instant under, as the database writes days.
  static String dayOf(DateTime instant) {
    final local = instant.toLocal();
    return '${local.year.toString().padLeft(4, '0')}-${local.month.toString().padLeft(2, '0')}-'
        '${local.day.toString().padLeft(2, '0')}';
  }

  @override
  Future<Map<String, num>> sortValues(Set<String> ownerIds, Iterable<String> assetIds, SortField field) async {
    sortValueReads++;
    final owned = {
      for (final asset in assets)
        if (ownerIds.contains(asset.ownerId)) asset.id,
    };
    return {
      for (final id in assetIds)
        if (owned.contains(id) && sortValuesAnswer.containsKey(id)) id: sortValuesAnswer[id]!,
    };
  }

  @override
  Future<SearchFacets> facets(Set<String> ownerIds) async {
    await _record(LocalCall(LocalCallKind.facets, ownerIds: ownerIds));
    return facetsAnswer;
  }

  @override
  TimelineQuery timeline(
    LocalSearchRequest request, {
    required GroupAssetsBy groupBy,
    required TimelineOrigin origin,
    bool collapseStacks = false,
  }) {
    calls.add(
      LocalCall(
        LocalCallKind.timeline,
        ownerIds: request.ownerIds,
        request: request,
        groupBy: groupBy,
        origin: origin,
        collapseStacks: collapseStacks,
      ),
    );
    return (
      assetSource: (int index, int count) async => _matching(request).skip(index).take(count).toList(),
      bucketSource: () => Stream.value([Bucket(assetCount: _matching(request).length)]),
      origin: origin,
    );
  }

  @override
  Future<List<ScopedPlace>> places(Set<String> ownerIds) async {
    await _record(LocalCall(LocalCallKind.places, ownerIds: ownerIds));
    return [for (final owner in ownerIds.toList()..sort()) ...?placesByOwner[owner]];
  }

  @override
  Future<Set<String>> personIdsIn(Set<String> ownerIds) async {
    await _record(LocalCall(LocalCallKind.personIdsIn, ownerIds: ownerIds));
    return {for (final owner in ownerIds) ...?peopleByOwner[owner]};
  }

  /// Every k-th asset of [ownerIds] in the order of the IDs, as the database does it.
  @override
  Future<List<String>> sampleIds(Set<String> ownerIds, int count, {bool archive = false}) async {
    await _record(LocalCall(LocalCallKind.sampleIds, ownerIds: ownerIds, limit: count));
    final ids = [
      for (final asset in assets)
        if (ownerIds.contains(asset.ownerId)) asset.id,
    ]..sort();
    return [
      for (var n = 1; n <= ids.length; n++)
        if (ids.length <= count || (n * count) ~/ ids.length > ((n - 1) * count) ~/ ids.length) ids[n - 1],
    ];
  }
}

/// A partner list the test controls directly, standing in for the synced database.
class FixedDirectory extends LibraryDirectoryNotifier {
  FixedDirectory(this._initial);

  final LibraryDirectory? _initial;

  /// How often the server was asked for the partner list.
  int refreshes = 0;

  /// What a refresh from the server brings, when set.
  LibraryDirectory? Function()? onRefresh;

  @override
  LibraryDirectory? build() => _initial;

  @override
  Future<void> refresh() async {
    refreshes++;
    final fresh = onRefresh?.call();
    if (fresh != null) {
      state = fresh;
    }
  }

  void replace(LibraryDirectory? directory) => state = directory;
}

/// The override that puts [directory] in place of the partner list.
Override fixedDirectoryOverride(FixedDirectory directory) =>
    skylabLibraryDirectoryProvider.overrideWith(() => directory);

extension OwnerIds on Iterable<BaseAsset> {
  /// Owner IDs of the results, in result order.
  List<String> get owners => [for (final asset in this) (asset as RemoteAsset).ownerId];

  List<String> get ids => [for (final asset in this) (asset as RemoteAsset).id];
}
