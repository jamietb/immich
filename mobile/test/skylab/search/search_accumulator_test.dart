import 'dart:math';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/search/search_executor.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

import '../partner_search/helpers.dart';

DateTime day(int n) => DateTime.utc(2025, 1, n);

void main() {
  final byName = SkylabQuery(base: textFilter(filename: 'beach'));
  final smart = SkylabQuery(base: textFilter(context: 'red circle'));

  SearchBatch localBatch(
    List<RemoteAsset> assets, {
    SearchCursor? next,
    int? total,
    ScopedSearchStop? stop,
    bool restricted = true,
  }) => SearchBatch(
    assets: assets,
    next: next,
    kind: SearchPlanKind.local,
    stop: stop ?? (next == null ? ScopedSearchStop.exhausted : ScopedSearchStop.enough),
    total: total,
    restricted: restricted,
  );

  SearchBatch serverBatch(
    List<RemoteAsset> assets, {
    SearchCursor? next,
    ScopedSearchStop? stop,
    int scanned = 0,
    bool restricted = true,
    Set<String> uncovered = const {},
    bool whole = false,
    Object? error,
  }) => SearchBatch(
    assets: assets,
    next: next,
    kind: SearchPlanKind.server,
    stop: stop ?? (next == null ? ScopedSearchStop.exhausted : ScopedSearchStop.enough),
    scanned: scanned,
    restricted: restricted,
    uncoveredOwnerIds: uncovered,
    whole: whole,
    error: error,
  );

  group('an order the device can apply to results it holds', () {
    test('exists for every order the results carry the values of, and for the others once the database gave them', () {
      for (final sort in SearchSort.values) {
        final fromDatabase = const {SortField.fileSize, SortField.rating, SortField.modified}.contains(sort.field);
        expect(sortNeedsDatabase(sort.field), fromDatabase, reason: sort.name);
        expect(
          deviceComparator(sort) == null,
          sort == SearchSort.automatic || fromDatabase,
          reason: '${sort.name} without values from the database',
        );
        expect(
          deviceComparator(sort, values: const {}) == null,
          sort == SearchSort.automatic,
          reason: '${sort.name} with values from the database',
        );
      }
    });

    test('file size, rating and modification time are ordered by what the database says', () {
      final assets = [
        remoteAsset(alexId, id: 'small', createdAt: day(5)),
        remoteAsset(alexId, id: 'unknown-older', createdAt: day(1)),
        remoteAsset(alexId, id: 'large', createdAt: day(2)),
        remoteAsset(alexId, id: 'unknown-newer', createdAt: day(9)),
        remoteAsset(alexId, id: 'medium', createdAt: day(3)),
      ];
      const values = {'small': 10, 'large': 3000, 'medium': 200};
      List<String> by(SearchSort sort) =>
          ([...assets]..sort(deviceComparator(sort, values: values))).map((asset) => asset.id).toList();

      for (final (largest, smallest) in [
        (SearchSort.fileSizeLargest, SearchSort.fileSizeSmallest),
        (SearchSort.ratingHighest, SearchSort.ratingLowest),
        (SearchSort.modifiedNewest, SearchSort.modifiedOldest),
      ]) {
        expect(by(largest), ['large', 'medium', 'small', 'unknown-newer', 'unknown-older'], reason: largest.name);
        expect(by(smallest), ['small', 'medium', 'large', 'unknown-newer', 'unknown-older'], reason: smallest.name);
      }
    });

    List<String> sorted(SearchSort sort, List<RemoteAsset> assets) =>
        ([...assets]..sort(deviceComparator(sort))).map((asset) => asset.id).toList();

    test('date taken, newest first; equal dates by ID', () {
      final assets = [
        remoteAsset(alexId, id: 'old', createdAt: day(1)),
        remoteAsset(alexId, id: 'new', createdAt: day(9)),
        remoteAsset(alexId, id: 'mid-b', createdAt: day(5)),
        remoteAsset(alexId, id: 'mid-a', createdAt: day(5)),
      ];
      expect(sorted(SearchSort.takenNewest, assets), ['new', 'mid-a', 'mid-b', 'old']);
    });

    test('date taken, oldest first', () {
      final assets = [
        remoteAsset(alexId, id: 'mid', createdAt: day(5)),
        remoteAsset(alexId, id: 'new', createdAt: day(9)),
        remoteAsset(alexId, id: 'old', createdAt: day(1)),
      ];
      expect(sorted(SearchSort.takenOldest, assets), ['old', 'mid', 'new']);
      expect(
        sorted(SearchSort.takenOldest, assets),
        sorted(SearchSort.takenNewest, assets).reversed,
        reason: 'the exact reverse of newest first',
      );
    });

    test('date uploaded, newest first; an unknown upload date goes last', () {
      final assets = [
        remoteAsset(alexId, id: 'unknown-old', createdAt: day(1)),
        remoteAsset(alexId, id: 'uploaded-early', createdAt: day(9), uploadedAt: day(2)),
        remoteAsset(alexId, id: 'unknown-new', createdAt: day(8)),
        remoteAsset(alexId, id: 'uploaded-late', createdAt: day(1), uploadedAt: day(20)),
        remoteAsset(alexId, id: 'uploaded-late-taken-later', createdAt: day(3), uploadedAt: day(20)),
      ];
      expect(sorted(SearchSort.uploadedNewest, assets), [
        'uploaded-late-taken-later',
        'uploaded-late',
        'uploaded-early',
        'unknown-new',
        'unknown-old',
      ]);
    });

    test('file name from A to Z, whatever the case; equal names newest first', () {
      final assets = [
        remoteAsset(alexId, id: '1', name: 'banana.jpg', createdAt: day(1)),
        remoteAsset(alexId, id: '2', name: 'Cherry.jpg', createdAt: day(1)),
        remoteAsset(alexId, id: '3', name: 'apple.jpg', createdAt: day(1)),
        remoteAsset(alexId, id: '4', name: 'APPLE.JPG', createdAt: day(7)),
        remoteAsset(alexId, id: '5', name: 'apple.jpg', createdAt: day(1)),
      ];
      expect(sorted(SearchSort.fileName, assets), ['4', '3', '5', '1', '2']);
    });

    test('resolution, highest first; unknown dimensions go last', () {
      final assets = [
        remoteAsset(alexId, id: 'small', width: 100, height: 100),
        remoteAsset(alexId, id: 'no-height', width: 9000, height: null, createdAt: day(2)),
        remoteAsset(alexId, id: 'large', width: 4000, height: 3000),
        remoteAsset(alexId, id: 'no-width', width: null, height: 9000, createdAt: day(9)),
        remoteAsset(alexId, id: 'wide', width: 6000, height: 1000),
        remoteAsset(alexId, id: 'none', width: null, height: null, createdAt: day(1)),
      ];
      expect(sorted(SearchSort.resolutionHighest, assets), ['large', 'wide', 'small', 'no-width', 'no-height', 'none']);
    });

    test('duration, both ways; what has no duration goes last either way, and zero is no duration', () {
      final assets = [
        remoteAsset(alexId, id: 'photo', createdAt: day(3)),
        remoteAsset(alexId, id: 'short', durationMs: 1500, type: AssetType.video),
        remoteAsset(alexId, id: 'zero', durationMs: 0, createdAt: day(5)),
        remoteAsset(alexId, id: 'long', durationMs: 600000, type: AssetType.video),
        remoteAsset(alexId, id: 'photo-newer', createdAt: day(8)),
      ];
      // The sync stores a photo's duration as 0 or as nothing, depending on the server's message.
      expect(sorted(SearchSort.durationLongest, assets), ['long', 'short', 'photo-newer', 'zero', 'photo']);
      expect(sorted(SearchSort.durationShortest, assets), ['short', 'long', 'photo-newer', 'zero', 'photo']);
    });

    test('the other fields the results carry, the other way round', () {
      final assets = [
        remoteAsset(alexId, id: 'b', name: 'Beta.jpg', width: 100, height: 100, createdAt: day(2)),
        remoteAsset(alexId, id: 'a', name: 'alpha.jpg', width: 4000, height: 3000, createdAt: day(1)),
        remoteAsset(alexId, id: 'c', name: 'gamma.jpg', width: null, height: null, createdAt: day(3)),
      ];
      expect(sorted(SearchSort.fileNameDescending, assets), ['c', 'b', 'a']);
      expect(sorted(SearchSort.resolutionLowest, assets), ['b', 'a', 'c'], reason: 'unknown dimensions last');
      expect(sorted(SearchSort.takenOldest, assets), ['a', 'b', 'c']);
    });

    test('every order is total: the same set always ends in the same sequence', () {
      // Many ties and many unknown values, the cases an inconsistent comparator trips over.
      final sample = [
        for (var i = 0; i < 60; i++)
          remoteAsset(
            everyThird(i, alexId, blakeId, ownerId),
            id: 'id-${(i * 37) % 60}',
            name: ['a.jpg', 'A.JPG', 'b.jpg', 'B.jpg'][i % 4],
            createdAt: day(1 + i % 5),
            uploadedAt: i % 3 == 0 ? null : day(1 + i % 4),
            width: i % 4 == 0 ? null : 100 * (1 + i % 3),
            height: i % 5 == 0 ? null : 100 * (1 + i % 2),
            durationMs: i % 2 == 0 ? null : 1000 * (i % 3),
          ),
      ];
      expect({for (final asset in sample) asset.id}, hasLength(sample.length));

      for (final sort in SearchSort.values) {
        final compare = deviceComparator(sort);
        if (compare == null) {
          continue;
        }
        for (final a in sample) {
          expect(compare(a, a), 0, reason: '${sort.name}: an asset equals itself');
          for (final b in sample) {
            expect(compare(a, b).sign, -compare(b, a).sign, reason: '${sort.name}: ${a.id} against ${b.id}');
            if (a.id != b.id) {
              expect(compare(a, b), isNot(0), reason: '${sort.name}: two assets never tie (${a.id}, ${b.id})');
            }
          }
        }
        final reference = ([...sample]..sort(compare)).map((asset) => asset.id).toList();
        final random = Random(7);
        for (var round = 0; round < 5; round++) {
          final shuffled = [...sample]..shuffle(random);
          expect((shuffled..sort(compare)).map((asset) => asset.id).toList(), reference, reason: sort.name);
        }
        for (var i = 0; i + 2 < reference.length; i++) {
          final byId = {for (final asset in sample) asset.id: asset};
          final a = byId[reference[i]]!;
          final c = byId[reference[i + 2]]!;
          expect(compare(a, c), lessThan(0), reason: '${sort.name}: transitive at $i');
        }
      }
    });
  });

  group('SearchAccumulator', () {
    late SearchAccumulator accumulator;

    setUp(() => accumulator = SearchAccumulator());

    test('starts with nothing, and with everything still to fetch', () {
      expect(accumulator.results, isEmpty);
      expect(accumulator.cursor, isNull);
      expect(accumulator.hasMore, isTrue);
      expect(accumulator.status, const ScopedSearchStatus());
    });

    test('a device batch is taken as it comes, with its exact total', () {
      final assets = [remoteAsset(alexId, id: 'b'), remoteAsset(alexId, id: 'a'), remoteAsset(blakeId, id: 'c')];

      accumulator.apply(
        localBatch(assets, total: 900, next: const SearchCursor(SearchPlanKind.local, 3)),
        query: SkylabQuery(
          base: textFilter(filename: 'beach'),
          sort: SearchSort.fileName,
        ),
      );

      expect(accumulator.results.ids, ['b', 'a', 'c'], reason: 'the database already applied the order');
      expect(accumulator.cursor, const SearchCursor(SearchPlanKind.local, 3));
      expect(accumulator.hasMore, isTrue);
      expect(
        accumulator.status,
        const ScopedSearchStatus(
          lastStop: ScopedSearchStop.enough,
          found: 3,
          restricted: true,
          local: true,
          total: 900,
        ),
      );
      expect(accumulator.status.sortedOnDevice, isFalse);
      expect(accumulator.status.isComplete, isTrue);
      expect(accumulator.continuesOnScroll, isTrue, reason: 'more rows of a list that is already in order');
    });

    test('later batches are appended and the total of the first batch is kept', () {
      accumulator.apply(
        localBatch(storedFor(alexId, 3), total: 5, next: const SearchCursor(SearchPlanKind.local, 3)),
        query: byName,
      );
      accumulator.apply(localBatch(storedFor(alexId, 2)), query: byName);

      expect(accumulator.results, hasLength(5));
      expect(accumulator.status.total, 5);
      expect(accumulator.status.lastStop, ScopedSearchStop.exhausted);
      expect(accumulator.cursor, isNull);
      expect(accumulator.hasMore, isFalse);
    });

    test('a result the server sends twice is shown once, where it first came', () {
      // Immich v4 can repeat a result of a smart search on a later page (its pages are not cut
      // from one ranking: see `pagesAgree` in test/skylab/e2e/partner_search_server_test.dart).
      final first = [remoteAsset(alexId, id: 'a'), remoteAsset(alexId, id: 'b'), remoteAsset(blakeId, id: 'c')];
      accumulator.apply(serverBatch(first, next: const SearchCursor(SearchPlanKind.server, 2)), query: smart);
      accumulator.apply(
        serverBatch([remoteAsset(alexId, id: 'b'), remoteAsset(alexId, id: 'd'), remoteAsset(alexId, id: 'd')]),
        query: smart,
      );

      expect(accumulator.results.ids, ['a', 'b', 'c', 'd']);
      expect(accumulator.status.found, 4);
    });

    test('a list that was handed out is not changed by later batches', () {
      accumulator.apply(
        serverBatch(storedFor(alexId, 2), next: const SearchCursor(SearchPlanKind.server, 2)),
        query: smart,
      );
      final shown = accumulator.results;
      final shownIds = shown.ids;

      accumulator.apply(
        serverBatch([remoteAsset(alexId, createdAt: day(28))]),
        query: SkylabQuery(base: smart.base, sort: SearchSort.takenNewest),
      );

      expect(shown.ids, shownIds);
      expect(accumulator.results, hasLength(3));
    });

    group('repeats', () {
      test('the same asset ID is shown once, within a batch and across batches', () {
        final repeated = remoteAsset(alexId, id: 'a-1');

        accumulator.apply(
          serverBatch([
            repeated,
            remoteAsset(alexId, id: 'a-2'),
            repeated,
          ], next: const SearchCursor(SearchPlanKind.server, 2)),
          query: smart,
        );
        accumulator.apply(serverBatch([remoteAsset(alexId, id: 'a-3'), repeated]), query: smart);

        expect(accumulator.results.ids, ['a-1', 'a-2', 'a-3']);
      });

      test('offset paging on the device may repeat a row when the library changes: it is shown once', () {
        final rows = storedFor(alexId, 4);

        accumulator.apply(
          localBatch(rows.sublist(0, 3), total: 4, next: const SearchCursor(SearchPlanKind.local, 3)),
          query: byName,
        );
        // A new asset arrived at the top, so the next page starts with the row already shown.
        accumulator.apply(localBatch(rows.sublist(2, 4)), query: byName);

        expect(accumulator.results.ids, rows.ids);
      });

      test('equal pictures under different IDs are different results, also under different owners', () {
        RemoteAsset copy(String id, String owner) => RemoteAsset(
          id: id,
          name: 'IMG_0001.jpg',
          ownerId: owner,
          checksum: 'same-bytes',
          type: AssetType.image,
          createdAt: day(1),
          updatedAt: day(1),
          isEdited: false,
        );

        accumulator.apply(
          serverBatch([copy('a-dup', alexId), copy('b-dup', blakeId), copy('a-dup-2', alexId)]),
          query: smart,
        );

        expect(accumulator.results.ids, ['a-dup', 'b-dup', 'a-dup-2']);
      });
    });

    group('server results in an order of their own, fetched as a whole', () {
      final longestFirst = SkylabQuery(base: smart.base, sort: SearchSort.durationLongest);
      RemoteAsset video(String id, int seconds) =>
          remoteAsset(alexId, id: id, type: AssetType.video, durationMs: seconds * 1000);

      test('before anything was fetched, the first fetch is not held back', () {
        expect(accumulator.continuesOnScroll, isTrue);
      });

      test('are put in order once, and do not go on because the list was scrolled to its end', () {
        accumulator.apply(
          serverBatch(
            [video('v-3', 3), video('v-22', 22), video('v-8', 8)],
            next: const SearchCursor(SearchPlanKind.server, 2),
            whole: true,
          ),
          query: longestFirst,
        );

        expect(accumulator.results.ids, ['v-22', 'v-8', 'v-3']);
        expect(accumulator.hasMore, isTrue, reason: 'the ranking goes on');
        expect(accumulator.continuesOnScroll, isFalse, reason: 'more would be sorted in among these');
        expect(accumulator.status.whole, isTrue);
        expect(accumulator.status.found, 3);
        expect(accumulator.status.isBestMatchesOnly, isTrue);
      });

      test('more that was asked for is sorted in among them, and the count follows', () {
        accumulator
          ..apply(
            serverBatch(
              [video('v-3', 3), video('v-22', 22)],
              next: const SearchCursor(SearchPlanKind.server, 2),
              whole: true,
            ),
            query: longestFirst,
          )
          ..apply(serverBatch([video('v-17', 17), video('v-1', 1)], whole: true), query: longestFirst);

        expect(accumulator.results.ids, ['v-22', 'v-17', 'v-3', 'v-1']);
        expect(accumulator.status.found, 4);
        expect(accumulator.status.isBestMatchesOnly, isFalse);
        expect(accumulator.status.isComplete, isTrue);
        expect(accumulator.continuesOnScroll, isFalse, reason: 'there is nothing more');
      });

      test('a whole that stopped at its budget or failed waits to be asked as well', () {
        for (final stop in [ScopedSearchStop.budget, ScopedSearchStop.error]) {
          accumulator
            ..reset()
            ..apply(
              serverBatch(
                [video('v-3', 3)],
                next: const SearchCursor(SearchPlanKind.server, 2),
                stop: stop,
                whole: true,
              ),
              query: longestFirst,
            );
          expect(accumulator.hasMore, isTrue, reason: stop.name);
          expect(accumulator.continuesOnScroll, isFalse, reason: stop.name);
          expect(accumulator.status.isBestMatchesOnly, isFalse, reason: stop.name);
        }
      });

      test('results in the server\'s own order go on by scrolling, as before', () {
        accumulator.apply(
          serverBatch(storedFor(alexId, 2), next: const SearchCursor(SearchPlanKind.server, 2)),
          query: smart,
        );
        expect(accumulator.continuesOnScroll, isTrue);
        expect(accumulator.status.whole, isFalse);
      });

      test('reset forgets that the last search was fetched as a whole', () {
        accumulator
          ..apply(
            serverBatch([video('v-3', 3)], next: const SearchCursor(SearchPlanKind.server, 2), whole: true),
            query: longestFirst,
          )
          ..reset();

        expect(accumulator.continuesOnScroll, isTrue);
        expect(accumulator.status, const ScopedSearchStatus());
      });
    });

    group('status', () {
      test('adds up what was scanned and reports how the latest batch ended', () {
        accumulator.apply(
          serverBatch(
            const [],
            next: const SearchCursor(SearchPlanKind.server, 3),
            stop: ScopedSearchStop.budget,
            scanned: 1000,
          ),
          query: smart,
        );
        expect(accumulator.status.isIncomplete, isTrue);
        expect(accumulator.status.scanned, 1000);
        expect(accumulator.status.smart, isTrue);
        expect(accumulator.status.local, isFalse);
        expect(accumulator.status.total, isNull);
        expect(accumulator.hasMore, isTrue, reason: 'not "no more results"');

        accumulator.apply(serverBatch(storedFor(alexId, 2), scanned: 250), query: smart);
        expect(accumulator.status.scanned, 1250);
        expect(accumulator.status.lastStop, ScopedSearchStop.exhausted);
        expect(accumulator.status.isIncomplete, isFalse);
        expect(accumulator.status.isComplete, isTrue);
        expect(accumulator.hasMore, isFalse);
      });

      test('"smart" follows the query, "restricted" and the uncovered libraries follow the batch', () {
        accumulator.apply(serverBatch(const [], restricted: false), query: byName);
        expect(accumulator.status.smart, isFalse);
        expect(accumulator.status.restricted, isFalse);
        expect(accumulator.status.uncoveredOwnerIds, isEmpty);

        accumulator
          ..reset()
          ..apply(serverBatch(const [], uncovered: const {caseyId}), query: smart);
        expect(accumulator.status.smart, isTrue);
        expect(accumulator.status.restricted, isTrue);
        expect(accumulator.status.uncoveredOwnerIds, {caseyId});

        accumulator
          ..reset()
          ..apply(
            serverBatch(const []),
            query: SkylabQuery(base: emptySearchFilter().copyWith(assetId: 'asset-1')),
          );
        expect(accumulator.status.smart, isTrue, reason: '"similar photos" is ranked too');
      });

      test('a failed batch keeps what was found and points at the part to retry', () {
        accumulator.apply(
          serverBatch(storedFor(alexId, 2), next: const SearchCursor(SearchPlanKind.server, 2), scanned: 10),
          query: smart,
        );
        accumulator.apply(
          serverBatch(
            const [],
            next: const SearchCursor(SearchPlanKind.server, 2),
            stop: ScopedSearchStop.error,
            error: Exception('offline'),
          ),
          query: smart,
        );

        expect(accumulator.results, hasLength(2));
        expect(accumulator.status.hasFailed, isTrue);
        expect(accumulator.status.scanned, 10);
        expect(accumulator.cursor, const SearchCursor(SearchPlanKind.server, 2));
        expect(accumulator.hasMore, isTrue, reason: 'a retry is possible');
      });

      test('a failed later page of a device search keeps the total', () {
        accumulator.apply(
          localBatch(storedFor(alexId, 2), total: 700, next: const SearchCursor(SearchPlanKind.local, 500)),
          query: byName,
        );
        accumulator.apply(
          const SearchBatch(
            assets: [],
            next: SearchCursor(SearchPlanKind.local, 500),
            kind: SearchPlanKind.local,
            stop: ScopedSearchStop.error,
          ),
          query: byName,
        );

        expect(accumulator.status.total, 700);
        expect(accumulator.status.hasFailed, isTrue);
        expect(accumulator.results, hasLength(2));
      });
    });

    group('ordering server results on the device', () {
      final newestFirst = SkylabQuery(base: smart.base, sort: SearchSort.takenNewest);

      test('the automatic order keeps the server\'s ranking', () {
        final ranked = [
          remoteAsset(alexId, id: 'best', createdAt: day(1)),
          remoteAsset(alexId, id: 'second', createdAt: day(9)),
          remoteAsset(alexId, id: 'third', createdAt: day(5)),
        ];

        accumulator.apply(serverBatch(ranked), query: smart);

        expect(accumulator.results.ids, ['best', 'second', 'third']);
        expect(accumulator.status.sortedOnDevice, isFalse);
      });

      test('a chosen order sorts everything found so far, across batches, and says so', () {
        accumulator.apply(
          serverBatch([
            remoteAsset(alexId, id: 'd5', createdAt: day(5)),
            remoteAsset(alexId, id: 'd1', createdAt: day(1)),
          ], next: const SearchCursor(SearchPlanKind.server, 2)),
          query: newestFirst,
        );
        expect(accumulator.results.ids, ['d5', 'd1']);
        expect(accumulator.status.sortedOnDevice, isTrue);

        accumulator.apply(
          serverBatch([
            remoteAsset(alexId, id: 'd3', createdAt: day(3)),
            remoteAsset(alexId, id: 'd9', createdAt: day(9)),
          ]),
          query: newestFirst,
        );
        expect(accumulator.results.ids, ['d9', 'd5', 'd3', 'd1'], reason: 'the new batch is merged in, not appended');
        expect(accumulator.status.sortedOnDevice, isTrue);
      });

      test('every order the device can apply is applied', () {
        final assets = [
          remoteAsset(alexId, id: 'x', name: 'b.jpg', createdAt: day(2), uploadedAt: day(9), width: 10, height: 10),
          remoteAsset(alexId, id: 'y', name: 'a.jpg', createdAt: day(9), uploadedAt: day(2), width: 99, height: 99),
          remoteAsset(alexId, id: 'z', name: 'c.jpg', createdAt: day(5), durationMs: 5000, width: 50, height: 50),
        ];
        final expected = {
          SearchSort.takenNewest: ['y', 'z', 'x'],
          SearchSort.takenOldest: ['x', 'z', 'y'],
          SearchSort.uploadedNewest: ['x', 'y', 'z'],
          SearchSort.fileName: ['y', 'x', 'z'],
          SearchSort.resolutionHighest: ['y', 'z', 'x'],
          SearchSort.durationLongest: ['z', 'y', 'x'],
        };
        expected.forEach((sort, ids) {
          final fresh = SearchAccumulator()
            ..apply(
              serverBatch(assets),
              query: SkylabQuery(base: smart.base, sort: sort),
            );
          expect(fresh.results.ids, ids, reason: sort.name);
          expect(fresh.status.sortedOnDevice, isTrue, reason: sort.name);
        });
      });

      test('an order that needs EXIF data leaves the server\'s order, and is not reported as applied', () {
        final ranked = [
          remoteAsset(alexId, id: 'best', createdAt: day(1)),
          remoteAsset(alexId, id: 'second', createdAt: day(9)),
        ];
        for (final sort in [SearchSort.fileSizeLargest, SearchSort.ratingHighest]) {
          final fresh = SearchAccumulator()
            ..apply(
              serverBatch(ranked),
              query: SkylabQuery(base: smart.base, sort: sort),
            );
          expect(fresh.results.ids, ['best', 'second'], reason: sort.name);
          expect(fresh.status.sortedOnDevice, isFalse, reason: sort.name);
        }
      });

      test('device results are never re-ordered here, whatever the order asked for', () {
        final rows = [
          remoteAsset(alexId, id: 'first', createdAt: day(1)),
          remoteAsset(alexId, id: 'second', createdAt: day(9)),
        ];
        for (final sort in SearchSort.values) {
          final fresh = SearchAccumulator()
            ..apply(
              localBatch(rows, total: 2),
              query: SkylabQuery(base: byName.base, sort: sort),
            );
          expect(fresh.results.ids, ['first', 'second'], reason: sort.name);
          expect(fresh.status.sortedOnDevice, isFalse, reason: sort.name);
        }
      });
    });

    group('a scope that cannot be searched', () {
      test('is recorded with its reason, and there is nothing more to fetch', () {
        accumulator.applyProblem(ScopeProblem.nothingSelected, ranked: false);

        expect(accumulator.results, isEmpty);
        expect(accumulator.cursor, isNull);
        expect(accumulator.hasMore, isFalse);
        expect(accumulator.status, const ScopedSearchStatus(restricted: true, problem: ScopeProblem.nothingSelected));
        expect(accumulator.status.lastStop, isNull, reason: 'nothing was requested');
      });

      test('keeps the kind of search and the kind of problem', () {
        accumulator.applyProblem(ScopeProblem.noPartners, ranked: true);

        expect(accumulator.status.problem, ScopeProblem.noPartners);
        expect(accumulator.status.smart, isTrue);
      });

      test('what was found under the scope while it was usable does not linger', () {
        accumulator.apply(
          serverBatch(storedFor(alexId, 3), next: const SearchCursor(SearchPlanKind.server, 2), scanned: 3),
          query: smart,
        );

        // The next batch finds the chosen library gone.
        accumulator.applyProblem(ScopeProblem.nothingSelected, ranked: true);

        expect(accumulator.results, isEmpty, reason: 'a revoked partner\'s assets must not stay on screen');
      });
    });

    test('reset returns to the very beginning', () {
      accumulator.apply(
        serverBatch(
          [remoteAsset(alexId, id: 'a-1')],
          next: const SearchCursor(SearchPlanKind.server, 2),
          scanned: 40,
          uncovered: const {caseyId},
        ),
        query: SkylabQuery(base: smart.base, sort: SearchSort.takenNewest),
      );

      accumulator.reset();

      expect(accumulator.results, isEmpty);
      expect(accumulator.cursor, isNull);
      expect(accumulator.hasMore, isTrue);
      expect(accumulator.status, const ScopedSearchStatus());

      // Nothing of the previous search is remembered: the same asset is new again.
      accumulator.apply(serverBatch([remoteAsset(alexId, id: 'a-1')], scanned: 1), query: smart);
      expect(accumulator.results.ids, ['a-1']);
      expect(accumulator.status.scanned, 1);
    });

    test('reset after a problem makes the search runnable again', () {
      accumulator
        ..applyProblem(ScopeProblem.noPartners, ranked: false)
        ..reset();

      expect(accumulator.hasMore, isTrue);
      expect(accumulator.status.problem, ScopeProblem.none);
    });
  });
}

String everyThird(int i, String a, String b, String c) => [a, b, c][i % 3];
