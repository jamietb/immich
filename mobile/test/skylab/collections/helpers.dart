// Shared builders and fakes for the SL-003 tests. Everything here is synthetic:
// no real names, servers, accounts or photos.

import 'dart:async';

import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/user.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_store.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope_store.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/date_criterion.dart';
import 'package:immich_mobile/skylab/search/search_executor.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

/// A made-up server. Tests assert that it never ends up in an export.
const serverHost = 'photos.example';
const serverUrl = 'https://$serverHost';

/// Stable synthetic user IDs.
const ownerId = '00000000-0000-4000-8000-00000000000a';
const otherAccountId = '00000000-0000-4000-8000-00000000000b';
const alexId = '00000000-0000-4000-8000-0000000000a1';
const blakeId = '00000000-0000-4000-8000-0000000000b1';
const caseyId = '00000000-0000-4000-8000-0000000000c1';

String accountKeyOf(String userId) => libraryScopeAccountKey(serverUrl: serverUrl, userId: userId);

final ownerKey = accountKeyOf(ownerId);
final otherKey = accountKeyOf(otherAccountId);

User _user(String id, String name) => User(
  id: id,
  name: name,
  email: '${name.toLowerCase().replaceAll(' ', '.')}@skylab.test',
  profileChangedAt: DateTime.utc(2026, 1, 1),
  hasProfileImage: false,
);

PartnerLibrary partnerLibrary(String id, String name, {bool inTimeline = true}) =>
    PartnerLibrary(user: _user(id, name), inTimeline: inTimeline);

/// Alex and Blake are shown in the timeline, Casey shares but is hidden from it.
LibraryDirectory standardDirectory({String ownUserId = ownerId}) => LibraryDirectory(
  ownUserId: ownUserId,
  partners: [
    partnerLibrary(alexId, 'Alex Partner'),
    partnerLibrary(blakeId, 'Blake Partner'),
    partnerLibrary(caseyId, 'Casey Hidden', inTimeline: false),
  ],
);

/// A partner list the test controls directly, standing in for the synced database.
class FixedDirectory extends LibraryDirectoryNotifier {
  FixedDirectory(this._initial);

  final LibraryDirectory? _initial;

  @override
  LibraryDirectory? build() => _initial;

  @override
  Future<void> refresh() async {}

  void replace(LibraryDirectory directory) => state = directory;
}

/// A search for files whose name contains [fileName]: answered by the device.
SkylabQuery fileNameQuery(String fileName) => SkylabQuery(base: emptySearchFilter().copyWith(filename: fileName));

/// A search that uses most kinds of condition, among them a relative date.
SkylabQuery richQuery() => SkylabQuery(
  base: emptySearchFilter().copyWith(filename: 'receipt'),
  advanced: const AdvancedCriteria(
    keywords: KeywordCriteria(include: ['invoice']),
    dates: [DateFilter(criterion: PresetDate(RelativeDatePreset.last30Days))],
    people: PeopleCriteria(
      any: [NamedRef(id: 'person-1', name: 'Sample Person')],
    ),
  ),
  sort: SearchSort.takenOldest,
);

final createdAt = DateTime.utc(2026, 3, 1, 9);

SmartCollection collection({
  String id = 'c-1',
  String name = 'Receipts',
  SkylabQuery? query,
  CollectionLibraries libraries = const CollectionLibraries.followApp(),
  bool pinned = false,
  String? coverAssetId,
  SmartCollectionCache? cache,
}) => SmartCollection(
  id: id,
  name: name,
  query: query ?? fileNameQuery('receipt'),
  libraries: libraries,
  pinned: pinned,
  coverAssetId: coverAssetId,
  createdAt: createdAt,
  updatedAt: createdAt,
  cache: cache,
);

SmartCollectionCache cacheOf(int? count, {bool exact = true, List<String> previews = const ['asset-1', 'asset-2']}) =>
    SmartCollectionCache(
      refreshedAt: DateTime.utc(2026, 3, 2, 10, 30),
      count: count,
      countIsExact: exact,
      previewAssetIds: previews,
    );

RemoteAsset remoteAsset(String id, {String owner = ownerId}) => RemoteAsset(
  id: id,
  name: '$id.jpg',
  ownerId: owner,
  checksum: 'checksum-$id',
  type: AssetType.image,
  createdAt: DateTime.utc(2025, 1, 1),
  updatedAt: DateTime.utc(2025, 1, 1),
  width: 100,
  height: 100,
  isEdited: false,
);

List<RemoteAsset> remoteAssets(int count, {String prefix = 'asset', String owner = ownerId}) => [
  for (var i = 1; i <= count; i++) remoteAsset('$prefix-$i', owner: owner),
];

/// A complete answer from the device's database.
SearchBatch completeBatch(List<RemoteAsset> assets, {int? total}) => SearchBatch(
  assets: assets,
  next: null,
  kind: SearchPlanKind.local,
  stop: ScopedSearchStop.exhausted,
  total: total ?? assets.length,
);

/// A server scan that stopped at its budget: more matches may exist.
SearchBatch partialBatch(List<RemoteAsset> assets, {int scanned = 2000, Set<String> uncovered = const {}}) =>
    SearchBatch(
      assets: assets,
      next: const SearchCursor(SearchPlanKind.server, 5),
      kind: SearchPlanKind.server,
      stop: ScopedSearchStop.budget,
      scanned: scanned,
      restricted: true,
      uncoveredOwnerIds: uncovered,
    );

SearchBatch failedBatch() => SearchBatch(
  assets: const [],
  next: const SearchCursor(SearchPlanKind.server, 1),
  kind: SearchPlanKind.server,
  stop: ScopedSearchStop.error,
  error: Exception('offline'),
);

typedef ExecutorCall = ({SkylabQuery query, ResolvedLibraryScope scope, SearchCursor? cursor, bool fresh});

/// Stands in for the search engine: records what it was asked and answers with
/// whatever the test decides.
class FakeSearchExecutor implements SkylabSearchExecutor {
  final List<ExecutorCall> calls = [];

  /// Makes the answer to each call.
  SearchBatch Function(ExecutorCall call) answer;

  /// While set, every call waits for it before answering.
  Completer<void>? gate;

  FakeSearchExecutor([SearchBatch Function(ExecutorCall call)? answer])
    : answer = answer ?? ((_) => completeBatch(const []));

  @override
  SearchPlanKind planFor(SkylabQuery query, ResolvedLibraryScope scope) => SearchPlanKind.local;

  @override
  bool usesRelevance(SkylabQuery query) => query.effectiveRelevance != null;

  @override
  Future<SearchBatch> fetch({
    required SkylabQuery query,
    required ResolvedLibraryScope scope,
    SearchCursor? cursor,
    bool Function()? isCancelled,
    bool fresh = false,
  }) async {
    final call = (query: query, scope: scope, cursor: cursor, fresh: fresh);
    calls.add(call);
    await gate?.future;
    if (isCancelled?.call() ?? false) {
      return SearchBatch(assets: const [], next: cursor, kind: SearchPlanKind.local, stop: ScopedSearchStop.cancelled);
    }
    return answer(call);
  }
}

/// A store whose writes can be made to fail, and that counts them.
class FlakyStore implements SmartCollectionStore {
  final MemorySmartCollectionStore _inner = MemorySmartCollectionStore();
  StoredSmartCollections? readAnswer;
  Exception? writeError;
  int writes = 0;

  @override
  Future<StoredSmartCollections> read(String accountKey) async => readAnswer ?? await _inner.read(accountKey);

  @override
  Future<void> write(String accountKey, List<SmartCollection> collections) async {
    writes++;
    final error = writeError;
    if (error != null) {
      throw error;
    }
    await _inner.write(accountKey, collections);
  }
}

/// The signed-in account of a test, switchable. Null means signed out.
final testAccountKeyProvider = StateProvider<String?>((ref) => ownerKey);

/// Library choices kept in memory, for tests that change the app-wide choice.
MemoryLibraryScopeStore memoryScopeStore() => MemoryLibraryScopeStore();

/// The last page of a server scan: everything has been checked now.
SearchBatch lastServerBatch(List<RemoteAsset> assets) => SearchBatch(
  assets: assets,
  next: null,
  kind: SearchPlanKind.server,
  stop: ScopedSearchStop.exhausted,
  scanned: assets.length,
  restricted: true,
);

/// A first page from the device's database with more to come.
SearchBatch firstOfMany(List<RemoteAsset> assets, {required int total}) => SearchBatch(
  assets: assets,
  next: SearchCursor(SearchPlanKind.local, assets.length),
  kind: SearchPlanKind.local,
  stop: ScopedSearchStop.enough,
  total: total,
);
