import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';

import 'helpers.dart';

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

    test('a search that is already cancelled asks nothing', () async {
      final server = FakeSearchServer([ownedBy(alexId, 3)]);

      final result = await serviceFor(
        server,
      ).fetch(filter: metadata, owners: OnlyOwners(const {alexId}), startPage: 1, isCancelled: () => true);

      expect(result.stop, ScopedSearchStop.cancelled);
      expect(server.requests, isEmpty);
      expect(result.assets, isEmpty);
      expect(result.nextPage, 1);
    });
  });

  group('checking candidates on the device', () {
    /// A check that confirms the IDs in [confirmed] and records what it was asked.
    (CandidateCheck, List<List<String>>) checkFor(Set<String> confirmed) {
      final asked = <List<String>>[];
      Future<Set<String>> check(List<String> ids) async {
        asked.add(ids);
        return ids.where(confirmed.contains).toSet();
      }

      return (check, asked);
    }

    test('only confirmed candidates are kept, in the server\'s order', () async {
      final page = [
        assetDto(alexId, id: 'a1'),
        assetDto(alexId, id: 'a2'),
        assetDto(alexId, id: 'a3'),
        assetDto(alexId, id: 'a4'),
      ];
      final (check, asked) = checkFor({'a4', 'a2'});

      final result = await serviceFor(
        FakeSearchServer([page]),
      ).fetch(filter: metadata, owners: OnlyOwners(const {alexId}), startPage: 1, check: check);

      expect(result.assets.ids, ['a2', 'a4']);
      expect(asked, [
        ['a1', 'a2', 'a3', 'a4'],
      ]);
      expect(result.scanned, 4);
      expect(result.stop, ScopedSearchStop.exhausted);
    });

    test('the check is only asked about candidates of the chosen owners', () async {
      final page = [
        assetDto(ownerId, id: 'o1'),
        assetDto(alexId, id: 'a1'),
        assetDto(evanId, id: 'e1'),
        assetDto(blakeId, id: 'b1'),
        assetDto(alexId, id: 'a2'),
      ];
      // Even a check that would confirm everything cannot bring another owner back in.
      final (check, asked) = checkFor({'o1', 'a1', 'e1', 'b1', 'a2'});

      final result = await serviceFor(
        FakeSearchServer([page]),
      ).fetch(filter: metadata, owners: OnlyOwners(const {alexId}), startPage: 1, check: check);

      expect(asked, [
        ['a1', 'a2'],
      ]);
      expect(result.assets.owners, [alexId, alexId]);
    });

    test('an ID the check invents is not turned into a result', () async {
      final result = await serviceFor(FakeSearchServer([ownedBy(ownerId, 2)])).fetch(
        filter: metadata,
        owners: OnlyOwners(const {alexId, ownerId}),
        startPage: 1,
        check: (ids) async => {...ids, 'not-a-candidate'},
      );

      expect(result.assets, hasLength(2));
      expect(result.assets.ids, isNot(contains('not-a-candidate')));
    });

    test('a page without candidates of the chosen owners does not trouble the device', () async {
      final (check, asked) = checkFor(const {});

      final result = await serviceFor(
        FakeSearchServer([ownedBy(ownerId, 4)]),
      ).fetch(filter: metadata, owners: OnlyOwners(const {alexId}), startPage: 1, check: check);

      expect(asked, isEmpty);
      expect(result.assets, isEmpty);
      expect(result.stop, ScopedSearchStop.exhausted);
    });

    test('scanning continues while too few candidates are confirmed', () async {
      final pages = [
        [for (var i = 0; i < 4; i++) assetDto(alexId, id: 'p1-$i')],
        [for (var i = 0; i < 4; i++) assetDto(alexId, id: 'p2-$i')],
        [for (var i = 0; i < 4; i++) assetDto(alexId, id: 'p3-$i')],
        ownedBy(alexId, 4),
      ];
      final server = FakeSearchServer(pages);
      // Two of every page: five (minMatches) are reached on the third page.
      final (check, asked) = checkFor({
        for (var page = 1; page <= 4; page++) ...{'p$page-0', 'p$page-3'},
      });

      final result = await serviceFor(
        server,
      ).fetch(filter: metadata, owners: OnlyOwners(const {alexId}), startPage: 1, check: check);

      expect(server.requestedPages, [1, 2, 3]);
      expect(asked, hasLength(3));
      expect(result.assets.ids, ['p1-0', 'p1-3', 'p2-0', 'p2-3', 'p3-0', 'p3-3']);
      expect(result.stop, ScopedSearchStop.enough);
      expect(result.nextPage, 4);
      expect(result.scanned, 12);
    });

    test('the budget still ends a scan in which nothing is confirmed', () async {
      final server = FakeSearchServer([for (var i = 0; i < 6; i++) ownedBy(alexId, 5)]);
      final (check, asked) = checkFor(const {});

      final result = await serviceFor(
        server,
      ).fetch(filter: metadata, owners: OnlyOwners(const {alexId}), startPage: 1, check: check);

      expect(server.requestedPages, [1, 2, 3], reason: 'maxMetadataPages');
      expect(asked, hasLength(3));
      expect(result.assets, isEmpty);
      expect(result.stop, ScopedSearchStop.budget);
      expect(result.nextPage, 4);
    });

    test('with every owner accepted a check still makes it a scan, not a single page', () async {
      final pages = [
        [assetDto(ownerId, id: 'x1'), assetDto(alexId, id: 'x2')],
        [assetDto(blakeId, id: 'x3'), assetDto(ownerId, id: 'x4')],
      ];
      final server = FakeSearchServer(pages);
      final (check, asked) = checkFor({'x2', 'x3'});

      final result = await serviceFor(
        server,
      ).fetch(filter: metadata, owners: const UnrestrictedOwners(), startPage: 1, check: check);

      expect(server.requestedPages, [1, 2]);
      expect(asked, [
        ['x1', 'x2'],
        ['x3', 'x4'],
      ]);
      expect(result.assets.ids, ['x2', 'x3']);
      expect(result.stop, ScopedSearchStop.exhausted);
    });

    test('a smart search with a check uses the larger page and the smart budget', () async {
      final server = FakeSearchServer([for (var i = 0; i < 5; i++) ownedBy(ownerId, 5)]);
      final (check, _) = checkFor(const {});

      final result = await serviceFor(
        server,
      ).fetch(filter: smart, owners: const UnrestrictedOwners(), startPage: 1, check: check);

      expect(server.requests.map((request) => request.size), [500, 500]);
      expect(result.stop, ScopedSearchStop.budget, reason: 'maxSmartPages');
    });

    test('a failing check ends the fetch with an error and keeps what was confirmed before', () async {
      final pages = [
        [assetDto(alexId, id: 'p1-0'), assetDto(alexId, id: 'p1-1')],
        [assetDto(alexId, id: 'p2-0'), assetDto(alexId, id: 'p2-1')],
        ownedBy(alexId, 2),
      ];
      final server = FakeSearchServer(pages);
      var failing = true;
      Future<Set<String>> check(List<String> ids) async {
        if (failing && ids.contains('p2-0')) {
          throw StateError('database is locked');
        }
        return ids.toSet();
      }

      final service = serviceFor(server);
      final failed = await service.fetch(
        filter: metadata,
        owners: OnlyOwners(const {alexId}),
        startPage: 1,
        check: check,
      );

      expect(failed.stop, ScopedSearchStop.error);
      expect(failed.error, isStateError);
      expect(failed.assets.ids, ['p1-0', 'p1-1'], reason: 'nothing unconfirmed slips through');
      expect(failed.nextPage, 2, reason: 'a retry starts at the page that could not be checked');
      expect(server.requestedPages, [1, 2]);

      failing = false;
      final retried = await service.fetch(
        filter: metadata,
        owners: OnlyOwners(const {alexId}),
        startPage: failed.nextPage!,
        check: check,
      );
      expect(retried.assets.ids.take(2), ['p2-0', 'p2-1']);
      expect(retried.stop, ScopedSearchStop.exhausted);
    });

    test('a page whose check failed is not counted as examined: the retry examines it', () async {
      final server = FakeSearchServer([ownedBy(alexId, 4), ownedBy(alexId, 4)]);
      final service = serviceFor(server);

      final failed = await service.fetch(
        filter: metadata,
        owners: OnlyOwners(const {alexId}),
        startPage: 1,
        check: (ids) async => throw StateError('database is locked'),
      );
      final retried = await service.fetch(
        filter: metadata,
        owners: OnlyOwners(const {alexId}),
        startPage: failed.nextPage!,
        check: (ids) async => ids.toSet(),
      );

      expect(failed.scanned + retried.scanned, 8, reason: 'the server only has eight results');
    });

    test('a search cancelled while the device was checking adds nothing and asks nothing more', () async {
      final server = FakeSearchServer([ownedBy(alexId, 2), ownedBy(alexId, 2)]);
      var cancelled = false;

      final result = await serviceFor(server).fetch(
        filter: metadata,
        owners: OnlyOwners(const {alexId}),
        startPage: 1,
        check: (ids) async {
          cancelled = true;
          return ids.toSet();
        },
        isCancelled: () => cancelled,
      );

      expect(result.stop, ScopedSearchStop.cancelled);
      expect(result.assets, isEmpty);
      expect(server.requestedPages, [1]);
    });
  });

  group('a whole search, for results that are put in another order on the device', () {
    const wholeLimits = ScopedSearchLimits(
      minMatches: 2,
      maxMetadataPages: 1,
      maxSmartPages: 1,
      smartPageSize: 500,
      wholeSmartMatches: 5,
      wholeSmartPages: 4,
      wholeMetadataPages: 3,
    );
    ScopedSearchService wholeService(FakeSearchServer server) => ScopedSearchService(server.fetch, limits: wholeLimits);

    test('the numbers the app ships with: 1,500 best matches, the owner\'s choice, in three requests', () {
      const shipped = ScopedSearchLimits();
      expect(shipped.wholeSmartMatches, 1500);
      expect(shipped.smartPageSize, 500, reason: 'so that an unfiltered whole is exactly 1,500');
      expect(shipped.wholeSmartPages, 20, reason: 'up to 10,000 results looked at when libraries or filters thin them');
      expect(shipped.wholeMetadataPages, 20, reason: 'up to 20,000 results before the screen asks whether to go on');
    });

    test('a search that is not ranked is read to its end, not to a screenful', () async {
      final server = FakeSearchServer([ownedBy(ownerId, 3), ownedBy(alexId, 3), ownedBy(blakeId, 2)]);

      final result = await wholeService(
        server,
      ).fetch(filter: metadata, owners: const UnrestrictedOwners(), startPage: 1, whole: true);

      expect(server.requestedPages, [
        1,
        2,
        3,
      ], reason: 'one page would do for a screen, and the budget of a screen is 1');
      expect(result.assets, hasLength(8));
      expect(result.stop, ScopedSearchStop.exhausted);
      expect(result.nextPage, isNull);
      expect(result.scanned, 8);
    });

    test('with chosen libraries it is still everything of those libraries', () async {
      final server = FakeSearchServer([
        [...ownedBy(alexId, 3), ...ownedBy(ownerId, 2)],
        [...ownedBy(ownerId, 4), ...ownedBy(alexId, 1)],
      ]);

      final result = await wholeService(
        server,
      ).fetch(filter: metadata, owners: OnlyOwners(const {alexId}), startPage: 1, whole: true);

      expect(server.requestedPages, [1, 2], reason: 'three matches on page 1 are a screenful, not the whole');
      expect(result.assets.owners, [alexId, alexId, alexId, alexId]);
      expect(result.stop, ScopedSearchStop.exhausted);
    });

    test('a very large result stops at the budget and says so; asking again goes on from there', () async {
      final server = FakeSearchServer([for (var page = 0; page < 5; page++) ownedBy(ownerId, 2)]);
      final service = wholeService(server);

      final first = await service.fetch(
        filter: metadata,
        owners: const UnrestrictedOwners(),
        startPage: 1,
        whole: true,
      );
      expect(server.requestedPages, [1, 2, 3]);
      expect(first.stop, ScopedSearchStop.budget, reason: 'not the end, and not presented as one');
      expect(first.nextPage, 4);
      expect(first.assets, hasLength(6));

      final rest = await service.fetch(
        filter: metadata,
        owners: const UnrestrictedOwners(),
        startPage: first.nextPage!,
        whole: true,
      );
      expect(server.requestedPages, [1, 2, 3, 4, 5]);
      expect(rest.stop, ScopedSearchStop.exhausted);
      expect(rest.assets, hasLength(4));
    });

    test('a smart search has no end: its whole is a number of best matches', () async {
      final server = FakeSearchServer([for (var page = 0; page < 6; page++) ownedBy(ownerId, 3)]);

      final result = await wholeService(
        server,
      ).fetch(filter: smart, owners: const UnrestrictedOwners(), startPage: 1, whole: true);

      expect(server.requestedPages, [1, 2], reason: 'five best matches are wanted; two pages of three hold them');
      expect(result.assets, hasLength(6), reason: 'the page is not cut: these are the 6 best matches, in rank order');
      expect(result.stop, ScopedSearchStop.enough);
      expect(result.nextPage, 3, reason: 'the ranking goes on');
      expect(server.requests.map((request) => request.size), everyElement(500), reason: 'large pages: fewer requests');
    });

    test('a smart search that the server has less of than that number ends where the server ends', () async {
      final server = FakeSearchServer([ownedBy(ownerId, 2), ownedBy(alexId, 1)]);

      final result = await wholeService(
        server,
      ).fetch(filter: smart, owners: const UnrestrictedOwners(), startPage: 1, whole: true);

      expect(result.assets, hasLength(3));
      expect(result.stop, ScopedSearchStop.exhausted);
      expect(result.nextPage, isNull);
    });

    test('best matches are counted after the libraries and the device\'s check, within a budget', () async {
      // One match per page: five are wanted, the budget is four pages.
      final server = FakeSearchServer([
        for (var page = 0; page < 6; page++) [...ownedBy(ownerId, 4), assetDto(alexId, id: 'alex-$page')],
      ]);

      final result = await wholeService(server).fetch(
        filter: smart,
        owners: OnlyOwners(const {alexId}),
        startPage: 1,
        check: (ids) async => ids.toSet(),
        whole: true,
      );

      expect(server.requestedPages, [1, 2, 3, 4]);
      expect(result.assets.ids, ['alex-0', 'alex-1', 'alex-2', 'alex-3']);
      expect(result.stop, ScopedSearchStop.budget);
      expect(result.nextPage, 5);
      expect(result.scanned, 20);
    });

    test('a request that fails part-way keeps what was found and can be retried from that page', () async {
      final server = FakeSearchServer(
        [ownedBy(ownerId, 2), ownedBy(ownerId, 2), ownedBy(ownerId, 2)],
        failingPages: {2},
      );

      final result = await wholeService(
        server,
      ).fetch(filter: metadata, owners: const UnrestrictedOwners(), startPage: 1, whole: true);

      expect(result.stop, ScopedSearchStop.error);
      expect(result.assets, hasLength(2));
      expect(result.nextPage, 2);
    });

    test('a superseded search stops between pages', () async {
      final server = FakeSearchServer([ownedBy(ownerId, 2), ownedBy(ownerId, 2), ownedBy(ownerId, 2)]);
      var cancelled = false;
      server.beforeServe = (page) async => cancelled = page == 2;

      final result = await wholeService(server).fetch(
        filter: metadata,
        owners: const UnrestrictedOwners(),
        startPage: 1,
        isCancelled: () => cancelled,
        whole: true,
      );

      expect(result.stop, ScopedSearchStop.cancelled);
      expect(server.requestedPages, [1, 2]);
    });

    test('without it nothing changes: one page as upstream, a screenful when filtering', () async {
      final server = FakeSearchServer([ownedBy(ownerId, 3), ownedBy(ownerId, 3)]);
      final service = wholeService(server);

      final plain = await service.fetch(filter: smart, owners: const UnrestrictedOwners(), startPage: 1);
      expect(server.requestedPages, [1]);
      expect(server.requests.single.size, isNull);
      expect(plain.stop, ScopedSearchStop.enough);
    });
  });

  group('ScopedSearchStatus', () {
    test('starts as "nothing known yet"', () {
      const status = ScopedSearchStatus();
      expect(status.lastStop, isNull);
      expect(status.scanned, 0);
      expect(status.restricted, isFalse);
      expect(status.local, isFalse);
      expect(status.total, isNull);
      expect(status.uncoveredOwnerIds, isEmpty);
      expect(status.sortedOnDevice, isFalse);
      expect(status.whole, isFalse);
      expect(status.found, 0);
      expect(status.isBestMatchesOnly, isFalse);
      expect(status.problem, ScopeProblem.none);
      expect(status.isComplete, isFalse);
      expect(status.isIncomplete, isFalse);
      expect(status.hasFailed, isFalse);
    });

    test('says how a server search ended', () {
      const budget = ScopedSearchStatus(lastStop: ScopedSearchStop.budget);
      expect(budget.isIncomplete, isTrue);
      expect(budget.isComplete, isFalse);

      const enough = ScopedSearchStatus(lastStop: ScopedSearchStop.enough);
      expect(enough.isIncomplete, isFalse);
      expect(enough.isComplete, isFalse, reason: 'the server has more pages');

      const exhausted = ScopedSearchStatus(lastStop: ScopedSearchStop.exhausted);
      expect(exhausted.isComplete, isTrue);
      expect(exhausted.hasFailed, isFalse);

      const failed = ScopedSearchStatus(lastStop: ScopedSearchStop.error);
      expect(failed.hasFailed, isTrue);
      expect(failed.isComplete, isFalse);
    });

    test('the best matches of a smart search in an order of its own are just that', () {
      const best = ScopedSearchStatus(
        lastStop: ScopedSearchStop.enough,
        smart: true,
        whole: true,
        sortedOnDevice: true,
      );
      expect(best.isBestMatchesOnly, isTrue);
      expect(best.isComplete, isFalse, reason: 'the ranking goes on');

      // Read to the end, stopped at the budget, failed, or not fetched as a whole at all.
      for (final other in const [
        ScopedSearchStatus(lastStop: ScopedSearchStop.exhausted, smart: true, whole: true),
        ScopedSearchStatus(lastStop: ScopedSearchStop.budget, smart: true, whole: true),
        ScopedSearchStatus(lastStop: ScopedSearchStop.error, smart: true, whole: true),
        ScopedSearchStatus(lastStop: ScopedSearchStop.enough, smart: true),
        ScopedSearchStatus(lastStop: ScopedSearchStop.enough, whole: true),
      ]) {
        expect(other.isBestMatchesOnly, isFalse, reason: '${other.lastStop} smart=${other.smart} whole=${other.whole}');
      }
    });

    test('a search the device answered is complete', () {
      expect(const ScopedSearchStatus(local: true, lastStop: ScopedSearchStop.exhausted, total: 3).isComplete, isTrue);
      expect(
        const ScopedSearchStatus(local: true, lastStop: ScopedSearchStop.enough, total: 900).isComplete,
        isTrue,
        reason: 'more rows are only a matter of paging',
      );
    });

    test('a device search that failed is not complete', () {
      const failed = ScopedSearchStatus(local: true, lastStop: ScopedSearchStop.error);
      expect(failed.hasFailed, isTrue);
      expect(failed.isComplete, isFalse);
    });

    test('compares by value, including every new field', () {
      ScopedSearchStatus status({
        ScopedSearchStop? lastStop = ScopedSearchStop.enough,
        int scanned = 10,
        bool restricted = true,
        bool smart = true,
        ScopeProblem problem = ScopeProblem.none,
        bool local = false,
        int? total = 7,
        Set<String> uncovered = const {caseyId},
        bool sortedOnDevice = true,
        bool whole = true,
        int found = 4,
      }) => ScopedSearchStatus(
        lastStop: lastStop,
        scanned: scanned,
        found: found,
        whole: whole,
        restricted: restricted,
        smart: smart,
        problem: problem,
        local: local,
        total: total,
        uncoveredOwnerIds: uncovered,
        sortedOnDevice: sortedOnDevice,
      );

      expect(status(), status());
      expect(status().hashCode, status().hashCode);
      expect(status(uncovered: {caseyId}), status(), reason: 'sets compare by content');
      final different = [
        status(lastStop: ScopedSearchStop.budget),
        status(scanned: 11),
        status(restricted: false),
        status(smart: false),
        status(problem: ScopeProblem.noPartners),
        status(local: true),
        status(total: 8),
        status(total: null),
        status(uncovered: const {}),
        status(uncovered: const {caseyId, alexId}),
        status(sortedOnDevice: false),
        status(whole: false),
        status(found: 5),
      ];
      for (final other in different) {
        expect(other, isNot(status()));
      }
    });
  });
}
