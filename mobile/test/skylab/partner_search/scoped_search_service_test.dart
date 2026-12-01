import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:openapi/api.dart' as api;

import 'helpers.dart';

List<api.AssetResponseDto> ownedBy(String owner, int count) => [for (var i = 0; i < count; i++) assetDto(owner)];

void main() {
  const limits = ScopedSearchLimits(minMatches: 5, maxMetadataPages: 3, maxSmartPages: 2, smartPageSize: 500);
  final metadata = textFilter(filename: 'beach');
  final smart = textFilter(context: 'red circle');

  ScopedSearchService serviceFor(FakeSearchServer server) => ScopedSearchService(server.fetch, limits: limits);

  group('all libraries (default)', () {
    test('fetches exactly one page with upstream page sizes and filters nothing', () async {
      final server = FakeSearchServer([
        [...ownedBy(ownerId, 2), ...ownedBy(alexId, 1), ...ownedBy(blakeId, 1)],
        ownedBy(alexId, 3),
      ]);

      final result = await serviceFor(server).fetch(filter: smart, owners: const UnrestrictedOwners(), startPage: 1);

      expect(server.requests, hasLength(1));
      expect(server.requests.single.size, isNull);
      expect(result.assets.owners, [ownerId, ownerId, alexId, blakeId]);
      expect(result.nextPage, 2);
      expect(result.stop, ScopedSearchStop.enough);
    });
  });

  group('restricted scope', () {
    test('keeps only the selected partner and preserves the server order', () async {
      final page = [
        assetDto(ownerId, id: 'o1'),
        assetDto(alexId, id: 'a1'),
        assetDto(blakeId, id: 'b1'),
        assetDto(alexId, id: 'a2'),
        assetDto(evanId, id: 'e1'),
        assetDto(alexId, id: 'a3'),
      ];
      final result = await serviceFor(
        FakeSearchServer([page]),
      ).fetch(filter: metadata, owners: OnlyOwners(const {alexId}), startPage: 1);

      expect(result.assets.ids, ['a1', 'a2', 'a3']);
      expect(result.assets.owners.toSet(), {alexId});
      expect(result.scanned, 6);
      expect(result.stop, ScopedSearchStop.exhausted);
      expect(result.nextPage, isNull);
    });

    test('several partners return those partners only', () async {
      final page = [...ownedBy(ownerId, 3), ...ownedBy(alexId, 2), ...ownedBy(blakeId, 2), ...ownedBy(caseyId, 1)];
      final result = await serviceFor(
        FakeSearchServer([page]),
      ).fetch(filter: metadata, owners: OnlyOwners(const {alexId, blakeId}), startPage: 1);

      expect(result.assets.owners, [alexId, alexId, blakeId, blakeId]);
    });

    test('all partners excludes the user\'s own assets', () async {
      final page = [...ownedBy(ownerId, 3), ...ownedBy(alexId, 1), ...ownedBy(blakeId, 1)];
      final result = await serviceFor(
        FakeSearchServer([page]),
      ).fetch(filter: metadata, owners: const AllExceptOwner(ownerId), startPage: 1);

      expect(result.assets.owners, [alexId, blakeId]);
    });

    test('my library plus one partner', () async {
      final page = [...ownedBy(ownerId, 2), ...ownedBy(alexId, 1), ...ownedBy(blakeId, 4)];
      final result = await serviceFor(
        FakeSearchServer([page]),
      ).fetch(filter: metadata, owners: OnlyOwners(const {ownerId, alexId}), startPage: 1);

      expect(result.assets.owners, [ownerId, ownerId, alexId]);
    });

    test('keeps fetching when early pages hold no selected-partner assets', () async {
      final server = FakeSearchServer([
        ownedBy(ownerId, 10),
        ownedBy(ownerId, 10),
        [...ownedBy(ownerId, 4), ...ownedBy(alexId, 6)],
        ownedBy(alexId, 2),
      ]);

      final result = await serviceFor(server).fetch(filter: metadata, owners: OnlyOwners(const {alexId}), startPage: 1);

      expect(server.requests.map((request) => request.page), [1, 2, 3]);
      expect(result.assets.owners, List.filled(6, alexId));
      expect(result.scanned, 30);
      expect(result.stop, ScopedSearchStop.enough);
      expect(result.nextPage, 4, reason: 'the next load continues after the last scanned page');
    });

    test('reports an incomplete search when the budget runs out before enough matches', () async {
      final server = FakeSearchServer([
        ownedBy(ownerId, 10),
        ownedBy(ownerId, 10),
        [...ownedBy(ownerId, 9), ...ownedBy(alexId, 1)],
        ownedBy(alexId, 50),
      ]);

      final result = await serviceFor(server).fetch(filter: metadata, owners: OnlyOwners(const {alexId}), startPage: 1);

      expect(server.requests, hasLength(3), reason: 'maxMetadataPages');
      expect(result.assets, hasLength(1));
      expect(result.stop, ScopedSearchStop.budget);
      expect(result.nextPage, 4, reason: 'more pages exist, so this is not "no more results"');
    });

    test('a later load resumes where the previous one stopped', () async {
      final server = FakeSearchServer([
        ownedBy(ownerId, 10),
        ownedBy(ownerId, 10),
        ownedBy(ownerId, 10),
        ownedBy(alexId, 7),
      ]);
      final service = serviceFor(server);

      final first = await service.fetch(filter: metadata, owners: OnlyOwners(const {alexId}), startPage: 1);
      final second = await service.fetch(
        filter: metadata,
        owners: OnlyOwners(const {alexId}),
        startPage: first.nextPage!,
      );

      expect(first.assets, isEmpty);
      expect(first.stop, ScopedSearchStop.budget);
      expect(second.assets, hasLength(7));
      expect(second.stop, ScopedSearchStop.exhausted);
      expect(server.requests.map((request) => request.page), [1, 2, 3, 4]);
    });

    test('no matching results is reported as exhausted, not as incomplete', () async {
      final server = FakeSearchServer([ownedBy(ownerId, 10), ownedBy(blakeId, 3)]);

      final result = await serviceFor(server).fetch(filter: metadata, owners: OnlyOwners(const {alexId}), startPage: 1);

      expect(result.assets, isEmpty);
      expect(result.stop, ScopedSearchStop.exhausted);
      expect(result.nextPage, isNull);
    });

    test('an empty server response is exhausted', () async {
      final result = await serviceFor(
        FakeSearchServer([]),
      ).fetch(filter: metadata, owners: OnlyOwners(const {alexId}), startPage: 1);

      expect(result.assets, isEmpty);
      expect(result.stop, ScopedSearchStop.exhausted);
    });

    test('distinct assets with the same checksum from different owners are all kept', () async {
      final page = [
        assetDto(ownerId, id: 'o-dup', checksum: 'same-bytes'),
        assetDto(alexId, id: 'a-dup', checksum: 'same-bytes'),
        assetDto(blakeId, id: 'b-dup', checksum: 'same-bytes'),
      ];
      final result = await serviceFor(
        FakeSearchServer([page]),
      ).fetch(filter: metadata, owners: OnlyOwners(const {alexId, blakeId}), startPage: 1);

      expect(result.assets.ids, ['a-dup', 'b-dup']);
    });
  });

  group('smart search', () {
    test('uses a larger page and its own budget while filtering by owner', () async {
      final server = FakeSearchServer([
        ownedBy(ownerId, 10),
        [...ownedBy(ownerId, 8), ...ownedBy(alexId, 2)],
        ownedBy(alexId, 9),
      ]);

      final result = await serviceFor(server).fetch(filter: smart, owners: OnlyOwners(const {alexId}), startPage: 1);

      expect(server.requests.map((request) => request.size), [500, 500]);
      expect(result.assets, hasLength(2));
      expect(result.stop, ScopedSearchStop.budget, reason: 'maxSmartPages reached with fewer than minMatches');
      expect(result.scanned, 20);
      expect(result.nextPage, 3);
    });

    test('recognises smart searches by query text or by reference asset', () {
      expect(isSmartSearch(textFilter(context: 'beach')), isTrue);
      expect(isSmartSearch(textFilter(context: '')), isFalse);
      expect(isSmartSearch(textFilter(filename: 'beach')), isFalse);
      expect(isSmartSearch(textFilter().copyWith(assetId: 'asset-1')), isTrue);
    });
  });

  group('failures and cancellation', () {
    test('a failed first request reports an error and can be retried from the same page', () async {
      final server = FakeSearchServer([ownedBy(alexId, 3)], failingPages: {1});
      final service = serviceFor(server);

      final failed = await service.fetch(filter: metadata, owners: OnlyOwners(const {alexId}), startPage: 1);
      expect(failed.stop, ScopedSearchStop.error);
      expect(failed.error, isNotNull);
      expect(failed.assets, isEmpty);
      expect(failed.nextPage, 1);

      server.failingPages.clear();
      final retried = await service.fetch(
        filter: metadata,
        owners: OnlyOwners(const {alexId}),
        startPage: failed.nextPage!,
      );
      expect(retried.assets, hasLength(3));
    });

    test('a failure on a later page keeps what was already found', () async {
      final server = FakeSearchServer(
        [
          [...ownedBy(ownerId, 5), ...ownedBy(alexId, 2)],
          ownedBy(alexId, 5),
        ],
        failingPages: {2},
      );

      final result = await serviceFor(server).fetch(filter: metadata, owners: OnlyOwners(const {alexId}), startPage: 1);

      expect(result.stop, ScopedSearchStop.error);
      expect(result.assets, hasLength(2));
      expect(result.nextPage, 2);
    });

    test('a failure in the default scope is reported too', () async {
      final server = FakeSearchServer([ownedBy(ownerId, 3)], failingPages: {1});

      final result = await serviceFor(server).fetch(filter: metadata, owners: const UnrestrictedOwners(), startPage: 1);

      expect(result.stop, ScopedSearchStop.error);
    });

    test('stops between pages once the search is cancelled', () async {
      final server = FakeSearchServer([ownedBy(ownerId, 10), ownedBy(ownerId, 10), ownedBy(alexId, 10)]);
      var cancelled = false;
      server.beforeServe = (page) async {
        if (page == 1) {
          cancelled = true;
        }
      };

      final result = await serviceFor(
        server,
      ).fetch(filter: metadata, owners: OnlyOwners(const {alexId}), startPage: 1, isCancelled: () => cancelled);

      expect(result.stop, ScopedSearchStop.cancelled);
      expect(server.requests, hasLength(1), reason: 'no further requests after cancellation');
    });
  });
}
