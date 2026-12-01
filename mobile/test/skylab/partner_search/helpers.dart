// Shared builders for the SL-001 tests: synthetic owners, assets and server pages.

import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/user.model.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:openapi/api.dart' as api;

/// Stable synthetic user IDs. Tests assert on these, never on names.
const ownerId = '00000000-0000-4000-8000-00000000000a';
const alexId = '00000000-0000-4000-8000-0000000000a1';
const blakeId = '00000000-0000-4000-8000-0000000000b1';
const caseyId = '00000000-0000-4000-8000-0000000000c1';
const evanId = '00000000-0000-4000-8000-0000000000e1';

User testUser(String id, String name) => User(
  id: id,
  name: name,
  email: '${name.toLowerCase().replaceAll(' ', '.')}@skylab.test',
  profileChangedAt: DateTime.utc(2026, 1, 1),
  hasProfileImage: false,
);

PartnerLibrary partnerLibrary(String id, String name, {bool searchable = true}) =>
    PartnerLibrary(user: testUser(id, name), searchable: searchable);

LibraryDirectory directoryOf(Iterable<PartnerLibrary> partners) =>
    LibraryDirectory(ownUserId: ownerId, partners: partners);

/// Alex and Blake are searchable, Casey shares but is not shown in the timeline.
LibraryDirectory standardDirectory() => directoryOf([
  partnerLibrary(alexId, 'Alex Partner'),
  partnerLibrary(blakeId, 'Blake Partner'),
  partnerLibrary(caseyId, 'Casey Hidden', searchable: false),
]);

SearchFilter textFilter({String? filename, String? context}) => SearchFilter(
  filename: filename,
  context: context,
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
/// unless [id] is given. [checksum] may repeat across owners on purpose.
api.AssetResponseDto assetDto(String owner, {String? id, String? checksum, String? name}) {
  final n = _assetCounter++;
  final assetId = id ?? 'asset-${n.toString().padLeft(6, '0')}';
  final date = DateTime.utc(2025, 1, 1).subtract(Duration(minutes: n));
  return api.AssetResponseDto(
    checksum: checksum ?? 'checksum-$assetId',
    createdAt: date,
    duration: null,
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
    type: api.AssetTypeEnum.IMAGE,
    updatedAt: date,
    visibility: api.AssetVisibility.timeline,
    width: 100,
  );
}

api.SearchResponseDto searchResponse(List<api.AssetResponseDto> items, {int? nextPage}) => api.SearchResponseDto(
  albums: api.SearchAlbumResponseDto(count: 0, total: 0),
  assets: api.SearchAssetResponseDto(
    count: items.length,
    total: items.length,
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

extension OwnerIds on Iterable<BaseAsset> {
  /// Owner IDs of the results, in result order.
  List<String> get owners => [for (final asset in this) (asset as RemoteAsset).ownerId];

  List<String> get ids => [for (final asset in this) (asset as RemoteAsset).id];
}
