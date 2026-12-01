import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/presentation/pages/search/paginated_search.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:mocktail/mocktail.dart';
import 'package:openapi/api.dart' as api;

import '../../infrastructure/repository.mock.dart';
import 'helpers.dart';

List<api.AssetResponseDto> ownedBy(String owner, int count) => [for (var i = 0; i < count; i++) assetDto(owner)];

void main() {
  const limits = ScopedSearchLimits(minMatches: 5, maxMetadataPages: 2, maxSmartPages: 2, smartPageSize: 500);
  late MockRemoteAssetRepository remoteAssets;
  late ResolvedLibraryScope scope;
  late List<bool> refreshRequests;

  ResolvedLibraryScope resolve(LibraryScope chosen, {LibraryDirectory? directory}) =>
      resolveLibraryScope(chosen, ownUserId: ownerId, directory: directory ?? standardDirectory());

  PaginatedSearchNotifier notifierFor(FakeSearchServer server) => PaginatedSearchNotifier(
    ScopedSearchService(server.fetch, limits: limits),
    remoteAssets,
    ({required bool refreshPartners}) async {
      refreshRequests.add(refreshPartners);
      return scope;
    },
  );

  setUp(() {
    registerFallbackValue(AssetVisibility.timeline);
    remoteAssets = MockRemoteAssetRepository();
    when(() => remoteAssets.watchDeletedAssetIds(any(), any())).thenAnswer((_) => const Stream.empty());
    scope = resolve(const LibraryScope.all());
    refreshRequests = [];
  });

  test('all libraries returns every owner the server returns', () async {
    final server = FakeSearchServer([
      [...ownedBy(ownerId, 2), ...ownedBy(alexId, 2), ...ownedBy(blakeId, 1)],
    ]);
    final notifier = notifierFor(server);

    await notifier.search(textFilter(filename: 'beach'));

    expect(notifier.state.assets.owners, [ownerId, ownerId, alexId, alexId, blakeId]);
    expect(notifier.state.skylab.restricted, isFalse);
    expect(notifier.state.isLoading, isFalse);
    expect(notifier.state.nextPage, isNull);
  });

  test('a restricted scope shows only the chosen owner across pages', () async {
    scope = resolve(LibraryScope.custom(const {alexId}));
    final server = FakeSearchServer([
      ownedBy(ownerId, 10),
      [...ownedBy(ownerId, 4), ...ownedBy(alexId, 6)],
      [...ownedBy(blakeId, 3), ...ownedBy(alexId, 2)],
    ]);
    final notifier = notifierFor(server);
    final filter = textFilter(filename: 'bulk');

    await notifier.search(filter);
    expect(notifier.state.assets.owners, List.filled(6, alexId));
    expect(notifier.state.skylab.restricted, isTrue);
    expect(notifier.state.skylab.scanned, 20);
    expect(notifier.state.nextPage, 3);

    await notifier.search(filter);
    expect(notifier.state.assets.owners, List.filled(8, alexId));
    expect(notifier.state.assets.owners, isNot(contains(ownerId)));
    expect(notifier.state.assets.owners, isNot(contains(blakeId)));
    expect(notifier.state.nextPage, isNull);
    expect(refreshRequests, [true, false], reason: 'the partner list is only re-checked when a search starts');
  });

  test('an unfinished scan is flagged as incomplete, and continuing resumes it', () async {
    scope = resolve(LibraryScope.custom(const {alexId}));
    final server = FakeSearchServer([ownedBy(ownerId, 10), ownedBy(ownerId, 10), ownedBy(alexId, 3)]);
    final notifier = notifierFor(server);
    final filter = textFilter(context: 'red circle');

    await notifier.search(filter);
    expect(notifier.state.assets, isEmpty);
    expect(notifier.state.skylab.isIncomplete, isTrue);
    expect(notifier.state.skylab.smart, isTrue);
    expect(notifier.state.skylab.scanned, 20);
    expect(notifier.state.nextPage, isNotNull, reason: 'not presented as "no more results"');

    await notifier.search(filter);
    expect(notifier.state.assets.owners, [alexId, alexId, alexId]);
    expect(notifier.state.skylab.isIncomplete, isFalse);
    expect(notifier.state.nextPage, isNull);
  });

  test('no matches is a complete answer, not an incomplete one', () async {
    scope = resolve(LibraryScope.custom(const {alexId}));
    final notifier = notifierFor(FakeSearchServer([ownedBy(ownerId, 4)]));

    await notifier.search(textFilter(filename: 'nothing'));

    expect(notifier.state.assets, isEmpty);
    expect(notifier.state.skylab.isIncomplete, isFalse);
    expect(notifier.state.skylab.hasFailed, isFalse);
    expect(notifier.state.skylab.lastStop, ScopedSearchStop.exhausted);
    expect(notifier.state.nextPage, isNull);
  });

  test('a failed request is reported and a retry resumes from the failed page', () async {
    scope = resolve(LibraryScope.custom(const {alexId}));
    final server = FakeSearchServer(
      [
        [...ownedBy(ownerId, 9), ...ownedBy(alexId, 1)],
        ownedBy(alexId, 4),
      ],
      failingPages: {2},
    );
    final notifier = notifierFor(server);
    final filter = textFilter(filename: 'beach');

    await notifier.search(filter);
    expect(notifier.state.skylab.hasFailed, isTrue);
    expect(notifier.state.assets, hasLength(1), reason: 'results found before the failure stay');
    expect(notifier.state.nextPage, 2);
    expect(notifier.state.isLoading, isFalse);

    server.failingPages.clear();
    await notifier.search(filter);
    expect(notifier.state.skylab.hasFailed, isFalse);
    expect(notifier.state.assets.owners, List.filled(5, alexId));
  });

  test('a scope that cannot be searched makes no request and shows nothing', () async {
    scope = resolve(
      LibraryScope.custom(const {alexId}),
      directory: directoryOf([partnerLibrary(blakeId, 'Blake Partner')]),
    );
    final server = FakeSearchServer([
      [...ownedBy(ownerId, 3), ...ownedBy(blakeId, 3)],
    ]);
    final notifier = notifierFor(server);

    await notifier.search(textFilter(filename: 'beach'));

    expect(server.requests, isEmpty, reason: 'a revoked selection must not fall back to another library');
    expect(notifier.state.assets, isEmpty);
    expect(notifier.state.skylab.problem, ScopeProblem.nothingSelected);
    expect(notifier.state.isLoading, isFalse);
  });

  test('results of a superseded search never appear', () async {
    scope = resolve(LibraryScope.custom(const {alexId}));
    final gate = Completer<void>();
    final server = FakeSearchServer([
      [assetDto(alexId, id: 'old-alex'), assetDto(ownerId, id: 'old-owner')],
    ]);
    server.beforeServe = (_) => gate.future;
    final notifier = notifierFor(server);

    // The first search is still waiting for the server...
    final first = notifier.search(textFilter(filename: 'old'));
    await pumpEventQueue();
    expect(notifier.state.isLoading, isTrue);

    // ...when the query and the scope change.
    notifier.clear();
    scope = resolve(LibraryScope.custom(const {blakeId}));
    server.beforeServe = null;
    server.pages
      ..clear()
      ..add([assetDto(blakeId, id: 'new-blake'), assetDto(alexId, id: 'new-alex')]);
    await notifier.search(textFilter(filename: 'new'));
    expect(notifier.state.assets.ids, ['new-blake']);

    // The old response arrives late and must be ignored.
    gate.complete();
    await first;
    await pumpEventQueue();

    expect(notifier.state.assets.ids, ['new-blake']);
    expect(notifier.state.assets.owners, [blakeId]);
    expect(notifier.state.isLoading, isFalse);
  });

  test('rapid changes leave only the latest search on screen', () async {
    final gates = <Completer<void>>[];
    final server = FakeSearchServer([]);
    server.beforeServe = (_) {
      final gate = Completer<void>();
      gates.add(gate);
      return gate.future;
    };
    final notifier = notifierFor(server);
    final pending = <Future<void>>[];

    for (final owner in [ownerId, alexId, blakeId]) {
      notifier.clear();
      scope = resolve(LibraryScope.custom({owner}));
      pending.add(notifier.search(textFilter(filename: 'query-$owner')));
      await pumpEventQueue();
    }
    expect(gates, hasLength(3));

    // Responses arrive out of order, the latest search first.
    server.pages.add([assetDto(ownerId, id: 'o'), assetDto(alexId, id: 'a'), assetDto(blakeId, id: 'b')]);
    for (final gate in gates.reversed) {
      gate.complete();
      await pumpEventQueue();
    }
    await Future.wait(pending);

    expect(notifier.state.assets.ids, ['b'], reason: 'only the last scope (Blake) may be shown');
  });

  test('clearing during the scope lookup drops that search', () async {
    final lookup = Completer<ResolvedLibraryScope>();
    final server = FakeSearchServer([ownedBy(ownerId, 3)]);
    final notifier = PaginatedSearchNotifier(
      ScopedSearchService(server.fetch, limits: limits),
      remoteAssets,
      ({required bool refreshPartners}) => lookup.future,
    );

    final search = notifier.search(textFilter(filename: 'beach'));
    await pumpEventQueue();
    notifier.clear();
    lookup.complete(resolve(const LibraryScope.all()));
    await search;

    expect(server.requests, isEmpty);
    expect(notifier.state.assets, isEmpty);
  });

  test('an asset served twice is shown once, but equal checksums under different owners are kept', () async {
    scope = resolve(LibraryScope.custom(const {alexId, blakeId}));
    final repeated = assetDto(alexId, id: 'a-1', checksum: 'same-bytes');
    final server = FakeSearchServer([
      [repeated, ...ownedBy(ownerId, 9)],
      [repeated, assetDto(blakeId, id: 'b-1', checksum: 'same-bytes')],
    ]);
    final notifier = notifierFor(server);

    await notifier.search(textFilter(filename: 'shared-duplicate'));

    expect(notifier.state.assets.ids, ['a-1', 'b-1']);
  });
}
