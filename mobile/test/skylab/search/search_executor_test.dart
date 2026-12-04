import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/person.model.dart';
import 'package:immich_mobile/domain/models/tag.model.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/search_executor.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/utils/option.dart';
import 'package:openapi/api.dart' as api;

import '../partner_search/helpers.dart';

const everyOwner = [ownerId, alexId, blakeId, caseyId, evanId];

/// Only videos: a condition the server cannot evaluate.
const videosOnly = AdvancedCriteria(media: MediaCriteria(kinds: {MediaKind.video}));

void main() {
  const limits = ScopedSearchLimits(minMatches: 5, maxMetadataPages: 3, maxSmartPages: 2, smartPageSize: 500);
  final clock = DateTime(2026, 12, 4, 10, 30);
  final empty = emptySearchFilter();
  final smart = textFilter(context: 'red circle');
  final byName = textFilter(filename: 'beach');

  ResolvedLibraryScope resolve(LibraryScope scope, {LibraryDirectory? directory}) =>
      resolveLibraryScope(scope, ownUserId: ownerId, directory: directory ?? standardDirectory());

  SkylabSearchExecutor executorFor({FakeSearchServer? server, FakeLocalSearch? local}) => SkylabSearchExecutor(
    server: ScopedSearchService((server ?? FakeSearchServer([])).fetch, limits: limits),
    local: local ?? FakeLocalSearch(),
    now: () => clock,
  );

  /// A device database in which the advanced condition "videos only" really selects the videos.
  FakeLocalSearch databaseOf(Iterable<RemoteAsset> assets) =>
      FakeLocalSearch(assets)
        ..matches = (request, asset) =>
            request.query.advanced.media.kinds.isEmpty ||
            request.query.advanced.media.kinds.contains(MediaKind.video) == (asset.type == AssetType.video);

  final allLibraries = resolve(const LibraryScope.all());
  final onlyAlex = resolve(LibraryScope.custom(const {alexId}));

  group('who answers a search', () {
    final needingServer = <String, SearchFilter>{
      'smart text': smart,
      'similar to an asset': empty.copyWith(assetId: 'asset-1'),
      'text recognition': textFilter(ocr: 'invoice'),
      'tags': empty.copyWith(
        tags: {const Tag(id: 'tag-1', value: 'family')},
      ),
      'smart text with other filters': smart.copyWith(
        people: {const Person(id: 'person-1', name: 'Ada')},
        mediaType: AssetType.video,
      ),
    };
    final answerableOnDevice = <String, SearchFilter>{
      'nothing but advanced conditions or an order': empty,
      'file name': byName,
      'description': textFilter(description: 'birthday'),
      'people': empty.copyWith(
        people: {const Person(id: 'person-1', name: 'Ada')},
      ),
      'place': empty.copyWith(location: const SearchLocationFilter(city: 'Paris')),
      'camera': empty.copyWith(camera: const SearchCameraFilter(make: 'Apple')),
      'date': empty.copyWith(date: SearchDateFilter(takenAfter: DateTime.utc(2024))),
      'rating': empty.copyWith(rating: const SearchRatingFilter(rating: Option.some(5))),
      'display flags': empty.copyWith(
        display: const SearchDisplayFilters(isNotInAlbum: true, isArchive: true, isFavorite: true),
      ),
      'media type': empty.copyWith(mediaType: AssetType.video),
      'empty texts and no tags, as the search screen leaves them': byName.copyWith(
        context: '',
        ocr: '',
        assetId: '',
        tags: const {},
      ),
    };
    final scopes = <String, ResolvedLibraryScope>{
      'all libraries': allLibraries,
      'all partners': resolve(const LibraryScope.allPartners()),
      'my library': resolve(LibraryScope.custom(const {ownerId})),
      'one partner': onlyAlex,
      'a hidden partner': resolve(LibraryScope.custom(const {caseyId})),
      'all libraries, partner list unknown': resolveLibraryScope(
        const LibraryScope.all(),
        ownUserId: ownerId,
        directory: null,
      ),
    };
    final criteria = <String, AdvancedCriteria>{
      'no advanced conditions': AdvancedCriteria.none,
      'advanced': videosOnly,
    };

    test('anything only the server can answer goes to the server, whatever else is set', () {
      final executor = executorFor();
      needingServer.forEach((what, base) {
        scopes.forEach((where, scope) {
          criteria.forEach((how, advanced) {
            for (final sort in SearchSort.values) {
              expect(
                executor.planFor(SkylabQuery(base: base, advanced: advanced, sort: sort), scope),
                SearchPlanKind.server,
                reason: '$what / $where / $how / ${sort.name}',
              );
            }
          });
        });
      });
    });

    test('everything else is the server\'s only while no fork feature is in use', () {
      final executor = executorFor();
      answerableOnDevice.forEach((what, base) {
        scopes.forEach((where, scope) {
          criteria.forEach((how, advanced) {
            for (final sort in SearchSort.values) {
              final upstreamOnly = scope.scope.isAll && advanced.isEmpty && sort == SearchSort.automatic;
              expect(
                executor.planFor(SkylabQuery(base: base, advanced: advanced, sort: sort), scope),
                upstreamOnly ? SearchPlanKind.server : SearchPlanKind.local,
                reason: '$what / $where / $how / ${sort.name}',
              );
            }
          });
        });
      });
    });

    test('each fork feature alone is enough for the device to answer', () {
      final executor = executorFor();
      expect(executor.planFor(SkylabQuery(base: byName), allLibraries), SearchPlanKind.server);
      expect(executor.planFor(SkylabQuery(base: byName), onlyAlex), SearchPlanKind.local, reason: 'libraries');
      expect(
        executor.planFor(SkylabQuery(base: byName, advanced: videosOnly), allLibraries),
        SearchPlanKind.local,
        reason: 'an advanced condition',
      );
      expect(
        executor.planFor(SkylabQuery(base: byName, sort: SearchSort.takenNewest), allLibraries),
        SearchPlanKind.local,
        reason: 'an order',
      );
    });

    test('a fetch goes where the plan says, and nowhere else', () async {
      final queries = [
        for (final base in [smart, textFilter(ocr: 'invoice'), byName, empty.copyWith(mediaType: AssetType.video)])
          for (final advanced in criteria.values)
            for (final sort in [SearchSort.automatic, SearchSort.fileName])
              SkylabQuery(base: base, advanced: advanced, sort: sort),
      ];
      for (final query in queries) {
        for (final scope in [allLibraries, onlyAlex]) {
          final server = FakeSearchServer([ownedBy(alexId, 2)]);
          final local = databaseOf(storedFor(alexId, 2));
          final executor = executorFor(server: server, local: local);
          final reason = '${query.toJson()} in ${scope.scope}';

          final batch = await executor.fetch(query: query, scope: scope);

          expect(batch.kind, executor.planFor(query, scope), reason: reason);
          if (batch.kind == SearchPlanKind.local) {
            expect(server.requests, isEmpty, reason: 'no server request: $reason');
            expect(local.callsOf(LocalCallKind.page), hasLength(1), reason: reason);
          } else {
            expect(server.requests, isNotEmpty, reason: reason);
            expect(local.callsOf(LocalCallKind.page), isEmpty, reason: 'no rows read from the device: $reason');
            expect(local.callsOf(LocalCallKind.count), isEmpty, reason: reason);
          }
        }
      }
    });

    test('a batch that continues stays with the source it started on', () async {
      final server = FakeSearchServer([ownedBy(alexId, 2)]);
      final local = FakeLocalSearch(storedFor(alexId, 3));
      final executor = executorFor(server: server, local: local);

      // On its own this query would be the server's.
      final batch = await executor.fetch(
        query: SkylabQuery(base: byName.copyWith(filename: 'asset')),
        scope: allLibraries,
        cursor: const SearchCursor(SearchPlanKind.local, 1),
      );

      expect(batch.kind, SearchPlanKind.local);
      expect(server.requests, isEmpty);
      expect(batch.assets, hasLength(2), reason: 'from offset 1');
    });
  });

  group('answered by the device', () {
    final query = SkylabQuery(base: byName);

    test('the first batch counts and reads one page, with the chosen owners and nothing else', () async {
      final local = FakeLocalSearch([
        for (final owner in everyOwner) ...storedFor(owner, 3, name: 'beach.jpg'),
        ...storedFor(alexId, 2, name: 'mountain.jpg'),
      ]);
      final scope = resolve(LibraryScope.custom(const {alexId, caseyId}));

      final batch = await executorFor(local: local).fetch(query: query, scope: scope);

      expect(local.calls.map((call) => call.kind), [LocalCallKind.count, LocalCallKind.page]);
      for (final call in local.calls) {
        expect(call.ownerIds, {alexId, caseyId}, reason: 'exactly the resolved owners');
        expect(call.request!.currentUserId, ownerId);
        expect(call.request!.now, clock);
        expect(call.request!.query, query, reason: 'the whole query goes to the database');
      }
      final page = local.callsOf(LocalCallKind.page).single;
      expect(page.offset, 0);
      expect(page.limit, SkylabSearchExecutor.localPageSize);

      expect(batch.kind, SearchPlanKind.local);
      expect(batch.assets, hasLength(6));
      expect(batch.assets.owners.toSet(), {alexId, caseyId}, reason: 'a hidden partner is on the device');
      expect(batch.total, 6, reason: 'an exact count');
      expect(batch.stop, ScopedSearchStop.exhausted);
      expect(batch.next, isNull);
      expect(batch.restricted, isTrue);
      expect(batch.scanned, 0, reason: 'no server results were examined');
      expect(batch.uncoveredOwnerIds, isEmpty, reason: 'the device covers every chosen library');
      expect(batch.error, isNull);
    });

    test('a long result comes in pages; only the first batch counts', () async {
      const size = SkylabSearchExecutor.localPageSize;
      final local = FakeLocalSearch(storedFor(alexId, size * 2 + 200, name: 'beach.jpg'));
      final executor = executorFor(local: local);

      final first = await executor.fetch(query: query, scope: onlyAlex);
      expect(first.assets, hasLength(size));
      expect(first.total, size * 2 + 200);
      expect(first.stop, ScopedSearchStop.enough);
      expect(first.next, const SearchCursor(SearchPlanKind.local, size));

      final second = await executor.fetch(query: query, scope: onlyAlex, cursor: first.next);
      expect(second.assets, hasLength(size));
      expect(second.total, isNull, reason: 'the total is known from the first batch');
      expect(second.next, const SearchCursor(SearchPlanKind.local, size * 2));

      final third = await executor.fetch(query: query, scope: onlyAlex, cursor: second.next);
      expect(third.assets, hasLength(200));
      expect(third.stop, ScopedSearchStop.exhausted);
      expect(third.next, isNull);

      expect(local.callsOf(LocalCallKind.count), hasLength(1));
      expect(local.callsOf(LocalCallKind.page).map((call) => call.offset), [0, size, size * 2]);
      final ids = [...first.assets, ...second.assets, ...third.assets].ids;
      expect(ids.toSet(), hasLength(size * 2 + 200), reason: 'no row twice, none missing');
    });

    test('a result of exactly one page ends with an empty batch', () async {
      const size = SkylabSearchExecutor.localPageSize;
      final executor = executorFor(local: FakeLocalSearch(storedFor(alexId, size, name: 'beach.jpg')));

      final first = await executor.fetch(query: query, scope: onlyAlex);
      expect(first.total, size);
      expect(first.next, isNotNull);

      final second = await executor.fetch(query: query, scope: onlyAlex, cursor: first.next);
      expect(second.assets, isEmpty);
      expect(second.stop, ScopedSearchStop.exhausted);
      expect(second.next, isNull);
    });

    test('no match is a complete answer with a count of zero', () async {
      final batch = await executorFor(
        local: FakeLocalSearch(storedFor(ownerId, 4)),
      ).fetch(query: query, scope: onlyAlex);

      expect(batch.assets, isEmpty);
      expect(batch.total, 0);
      expect(batch.stop, ScopedSearchStop.exhausted);
      expect(batch.next, isNull);
    });

    test('what makes it a "restricted" search: libraries or advanced conditions, not an order', () async {
      final local = FakeLocalSearch(storedFor(ownerId, 1));
      final executor = executorFor(local: local);

      final sorted = await executor.fetch(
        query: SkylabQuery(base: empty, sort: SearchSort.fileName),
        scope: allLibraries,
      );
      expect(sorted.kind, SearchPlanKind.local);
      expect(sorted.restricted, isFalse);

      final filtered = await executor.fetch(
        query: SkylabQuery(base: empty, advanced: videosOnly),
        scope: allLibraries,
      );
      expect(filtered.restricted, isTrue);

      final scoped = await executor.fetch(
        query: SkylabQuery(base: empty, sort: SearchSort.fileName),
        scope: resolve(LibraryScope.custom(const {ownerId})),
      );
      expect(scoped.restricted, isTrue);
    });

    test('"all libraries" asks the device for the user and the timeline partners', () async {
      final local = FakeLocalSearch([for (final owner in everyOwner) ...storedFor(owner, 1)]);

      final batch = await executorFor(local: local).fetch(
        query: SkylabQuery(base: empty, sort: SearchSort.takenOldest),
        scope: allLibraries,
      );

      expect(local.requestedOwnerIds, {ownerId, alexId, blakeId});
      expect(batch.assets.owners.toSet(), {ownerId, alexId, blakeId});
    });

    test('a failure is reported and a retry starts at the part that failed', () async {
      const size = SkylabSearchExecutor.localPageSize;
      final local = FakeLocalSearch(storedFor(alexId, size + 10, name: 'beach.jpg'));
      final executor = executorFor(local: local);

      // The count of the first batch fails.
      local.before = (call) async => throw StateError('database is locked');
      final failedFirst = await executor.fetch(query: query, scope: onlyAlex);
      expect(failedFirst.stop, ScopedSearchStop.error);
      expect(failedFirst.error, isStateError);
      expect(failedFirst.assets, isEmpty);
      expect(failedFirst.next, const SearchCursor(SearchPlanKind.local, 0));
      expect(failedFirst.kind, SearchPlanKind.local);

      // The page of the first batch fails after a successful count.
      local.before = (call) async => call.kind == LocalCallKind.page ? throw StateError('database is locked') : null;
      final failedPage = await executor.fetch(query: query, scope: onlyAlex, cursor: failedFirst.next);
      expect(failedPage.stop, ScopedSearchStop.error);
      expect(failedPage.next, const SearchCursor(SearchPlanKind.local, 0));
      expect(failedPage.total, isNull, reason: 'a count without its rows is not reported');

      local.before = null;
      final first = await executor.fetch(query: query, scope: onlyAlex, cursor: failedPage.next);
      expect(first.assets, hasLength(size));
      expect(first.total, size + 10);

      // A later page fails.
      local.before = (call) async => throw StateError('database is locked');
      final failedSecond = await executor.fetch(query: query, scope: onlyAlex, cursor: first.next);
      expect(failedSecond.stop, ScopedSearchStop.error);
      expect(failedSecond.next, const SearchCursor(SearchPlanKind.local, size), reason: 'the part that failed');

      local.before = null;
      final second = await executor.fetch(query: query, scope: onlyAlex, cursor: failedSecond.next);
      expect(second.assets, hasLength(10));
      expect(second.next, isNull);
    });

    test('a search superseded while the database was busy returns nothing', () async {
      final local = FakeLocalSearch(storedFor(alexId, 3, name: 'beach.jpg'));
      var cancelled = false;
      local.before = (call) async => cancelled = true;

      final batch = await executorFor(local: local).fetch(query: query, scope: onlyAlex, isCancelled: () => cancelled);

      expect(batch.stop, ScopedSearchStop.cancelled);
      expect(batch.assets, isEmpty);
      expect(batch.total, isNull);
    });
  });

  group('answered by the server', () {
    test('with no fork feature in use the request is exactly upstream\'s: one page, nothing filtered', () async {
      final server = FakeSearchServer([
        [for (final owner in everyOwner) assetDto(owner)],
        ownedBy(ownerId, 3),
      ]);
      final local = FakeLocalSearch();
      final filter = byName.copyWith(language: 'en-GB', mediaType: AssetType.image);

      final batch = await executorFor(server: server, local: local).fetch(
        query: SkylabQuery(base: filter),
        scope: allLibraries,
      );

      expect(server.requests, hasLength(1));
      expect(server.requests.single.filter, filter);
      expect(server.requests.single.page, 1);
      expect(server.requests.single.size, isNull, reason: 'upstream\'s own page size');
      expect(local.calls, isEmpty, reason: 'the device is not consulted');
      expect(batch.kind, SearchPlanKind.server);
      expect(batch.assets.owners, everyOwner, reason: 'whatever the server returns, in its order');
      expect(batch.restricted, isFalse);
      expect(batch.total, isNull);
      expect(batch.uncoveredOwnerIds, isEmpty);
      expect(batch.stop, ScopedSearchStop.enough);
      expect(batch.next, const SearchCursor(SearchPlanKind.server, 2));
    });

    test('chosen libraries filter the server\'s results by owner; the device is not asked', () async {
      final server = FakeSearchServer([
        [for (final owner in everyOwner) assetDto(owner), ...ownedBy(alexId, 2)],
      ]);
      final local = FakeLocalSearch();

      final batch = await executorFor(server: server, local: local).fetch(
        query: SkylabQuery(base: smart),
        scope: onlyAlex,
      );

      expect(batch.assets.owners, [alexId, alexId, alexId]);
      expect(batch.restricted, isTrue);
      expect(batch.scanned, 7);
      expect(batch.stop, ScopedSearchStop.exhausted);
      expect(batch.next, isNull);
      expect(server.requests.single.size, 500, reason: 'the larger page while filtering a ranked search');
      expect(server.requests.single.filter, smart, reason: 'the server gets the upstream filter unchanged');
      expect(local.calls, isEmpty);
    });

    test('the scan continues from the cursor, within its budget', () async {
      final server = FakeSearchServer([ownedBy(ownerId, 10), ownedBy(ownerId, 10), ownedBy(alexId, 3)]);
      final executor = executorFor(server: server);
      final query = SkylabQuery(base: smart);

      final first = await executor.fetch(query: query, scope: onlyAlex);
      expect(first.assets, isEmpty);
      expect(first.stop, ScopedSearchStop.budget);
      expect(first.scanned, 20);
      expect(first.next, const SearchCursor(SearchPlanKind.server, 3));

      final second = await executor.fetch(query: query, scope: onlyAlex, cursor: first.next);
      expect(second.assets.owners, [alexId, alexId, alexId]);
      expect(second.stop, ScopedSearchStop.exhausted);
      expect(second.next, isNull);
      expect(server.requestedPages, [1, 2, 3]);
    });

    test('a failed request is reported and the cursor points at the page that failed', () async {
      final server = FakeSearchServer(
        [
          [...ownedBy(ownerId, 9), ...ownedBy(alexId, 1)],
          ownedBy(alexId, 4),
        ],
        failingPages: {2},
      );
      final executor = executorFor(server: server);
      final query = SkylabQuery(base: smart);

      final failed = await executor.fetch(query: query, scope: onlyAlex);
      expect(failed.stop, ScopedSearchStop.error);
      expect(failed.error, isNotNull);
      expect(failed.assets, hasLength(1), reason: 'what was found before the failure is kept');
      expect(failed.next, const SearchCursor(SearchPlanKind.server, 2));

      server.failingPages.clear();
      final retried = await executor.fetch(query: query, scope: onlyAlex, cursor: failed.next);
      expect(retried.assets, hasLength(4));
      expect(server.requestedPages, [1, 2, 2]);
    });

    test('a superseded search stops', () async {
      final server = FakeSearchServer([ownedBy(ownerId, 10), ownedBy(alexId, 10)]);
      var cancelled = false;
      server.beforeServe = (_) async => cancelled = true;

      final batch = await executorFor(server: server).fetch(
        query: SkylabQuery(base: smart),
        scope: onlyAlex,
        isCancelled: () => cancelled,
      );

      expect(batch.stop, ScopedSearchStop.cancelled);
      expect(server.requests, hasLength(1));
    });

    group('with advanced conditions', () {
      // The server ranks; only the device knows which of its candidates are videos.
      late List<api.AssetResponseDto> page;
      late FakeLocalSearch local;

      setUp(() {
        page = [
          assetDto(ownerId, id: 'own-photo'),
          assetDto(ownerId, id: 'own-video'),
          assetDto(alexId, id: 'alex-video'),
          assetDto(alexId, id: 'alex-photo'),
          assetDto(blakeId, id: 'blake-video'),
          assetDto(alexId, id: 'alex-video-2'),
        ];
        local = databaseOf([
          for (final dto in page)
            remoteAsset(dto.ownerId, id: dto.id, type: dto.id.contains('video') ? AssetType.video : AssetType.image),
        ]);
      });

      test('the device confirms the candidates of the chosen owners, and the server\'s order is kept', () async {
        final batch = await executorFor(server: FakeSearchServer([page]), local: local).fetch(
          query: SkylabQuery(base: smart, advanced: videosOnly),
          scope: onlyAlex,
        );

        expect(batch.kind, SearchPlanKind.server);
        expect(batch.assets.ids, ['alex-video', 'alex-video-2']);
        expect(batch.restricted, isTrue);
        final check = local.calls.single;
        expect(check.kind, LocalCallKind.filterIds);
        expect(check.assetIds, ['alex-video', 'alex-photo', 'alex-video-2'], reason: 'only in-scope candidates');
      });

      test('with all libraries the device still checks every candidate', () async {
        final batch = await executorFor(server: FakeSearchServer([page]), local: local).fetch(
          query: SkylabQuery(base: smart, advanced: videosOnly),
          scope: allLibraries,
        );

        expect(batch.assets.ids, ['own-video', 'alex-video', 'blake-video', 'alex-video-2']);
        expect(batch.restricted, isTrue, reason: 'the device filtered');
        expect(local.calls.single.assetIds, hasLength(6));
        expect(local.calls.single.ownerIds, {ownerId, alexId, blakeId});
      });

      test('the check carries only the advanced conditions and the archive flag', () async {
        final base = smart.copyWith(
          language: 'en-GB',
          people: {const Person(id: 'person-1', name: 'Ada')},
          location: const SearchLocationFilter(country: 'France', city: 'Paris'),
          camera: const SearchCameraFilter(make: 'Apple'),
          date: SearchDateFilter(takenAfter: DateTime.utc(2024)),
          rating: const SearchRatingFilter(rating: Option.some(5)),
          display: const SearchDisplayFilters(isNotInAlbum: true, isArchive: true, isFavorite: true),
          mediaType: AssetType.image,
        );
        final scope = resolve(LibraryScope.custom(const {ownerId, alexId, caseyId}));

        await executorFor(server: FakeSearchServer([page]), local: local).fetch(
          query: SkylabQuery(base: base, advanced: videosOnly, sort: SearchSort.durationLongest),
          scope: scope,
        );

        final request = local.calls.single.request!;
        expect(
          request.query.base,
          empty.copyWith(display: const SearchDisplayFilters(isNotInAlbum: false, isArchive: true, isFavorite: false)),
          reason: 'the server already applied the upstream filters; only "archived or not" is repeated',
        );
        expect(request.query.advanced, videosOnly);
        expect(request.query.sort, SearchSort.automatic, reason: 'a check has no order');
        expect(request.ownerIds, {ownerId, alexId}, reason: 'the owners the server searched');
        expect(request.ownerIds, scope.serverOwnerIds);
        expect(request.currentUserId, ownerId);
        expect(request.now, clock);
      });

      test('a search outside the archive checks outside the archive', () async {
        await executorFor(server: FakeSearchServer([page]), local: local).fetch(
          query: SkylabQuery(base: smart, advanced: videosOnly),
          scope: onlyAlex,
        );

        expect(local.calls.single.request!.query.base, empty);
      });

      test('a candidate the device does not know is not a result', () async {
        final server = FakeSearchServer([
          [...page, assetDto(alexId, id: 'alex-video-not-synced-yet')],
        ]);

        final batch = await executorFor(server: server, local: local).fetch(
          query: SkylabQuery(base: smart, advanced: videosOnly),
          scope: onlyAlex,
        );

        expect(batch.assets.ids, ['alex-video', 'alex-video-2']);
      });

      test('a failing check is a failed batch that can be retried from the same page', () async {
        final server = FakeSearchServer([page]);
        final executor = executorFor(server: server, local: local);
        final query = SkylabQuery(base: smart, advanced: videosOnly);
        local.before = (call) async => throw StateError('database is locked');

        final failed = await executor.fetch(query: query, scope: onlyAlex);
        expect(failed.stop, ScopedSearchStop.error);
        expect(failed.error, isStateError);
        expect(failed.assets, isEmpty, reason: 'nothing unchecked is shown');
        expect(failed.next, const SearchCursor(SearchPlanKind.server, 1));

        local.before = null;
        final retried = await executor.fetch(query: query, scope: onlyAlex, cursor: failed.next);
        expect(retried.assets.ids, ['alex-video', 'alex-video-2']);
      });
    });

    group('and libraries the server does not search', () {
      final scopeWithHidden = resolve(LibraryScope.custom(const {ownerId, caseyId}));
      final onlyHidden = resolve(LibraryScope.custom(const {caseyId}));

      test('the covered libraries are searched and the others are reported', () async {
        final server = FakeSearchServer([
          [assetDto(ownerId, id: 'own-1'), assetDto(alexId, id: 'alex-1')],
        ]);

        final batch = await executorFor(server: server).fetch(
          query: SkylabQuery(base: smart),
          scope: scopeWithHidden,
        );

        expect(batch.assets.ids, ['own-1']);
        expect(batch.uncoveredOwnerIds, {caseyId});
        expect(batch.restricted, isTrue);
      });

      test('a choice the server cannot search at all asks nothing and says so', () async {
        final server = FakeSearchServer([
          [for (final owner in everyOwner) assetDto(owner)],
        ]);
        final local = FakeLocalSearch([for (final owner in everyOwner) ...storedFor(owner, 2)]);

        for (final query in [
          SkylabQuery(base: smart),
          SkylabQuery(base: textFilter(ocr: 'invoice')),
          SkylabQuery(base: smart, advanced: videosOnly, sort: SearchSort.takenNewest),
        ]) {
          final batch = await executorFor(server: server, local: local).fetch(query: query, scope: onlyHidden);

          expect(batch.kind, SearchPlanKind.server);
          expect(batch.assets, isEmpty);
          expect(batch.next, isNull);
          expect(batch.stop, ScopedSearchStop.exhausted);
          expect(batch.restricted, isTrue);
          expect(batch.uncoveredOwnerIds, {caseyId});
          expect(batch.scanned, 0);
        }
        expect(server.requests, isEmpty, reason: 'no request for a search that cannot find anything');
        expect(local.calls, isEmpty);
      });

      test('the same choice is answered in full by the device when the search needs no server', () async {
        final local = FakeLocalSearch([for (final owner in everyOwner) ...storedFor(owner, 2, name: 'beach.jpg')]);

        final batch = await executorFor(local: local).fetch(
          query: SkylabQuery(base: byName),
          scope: onlyHidden,
        );

        expect(batch.kind, SearchPlanKind.local);
        expect(batch.assets.owners, [caseyId, caseyId]);
        expect(batch.uncoveredOwnerIds, isEmpty);
      });

      test('"all libraries" never reports anything as left out', () async {
        final batch = await executorFor(server: FakeSearchServer([ownedBy(ownerId, 1)])).fetch(
          query: SkylabQuery(base: smart),
          scope: allLibraries,
        );

        expect(batch.uncoveredOwnerIds, isEmpty);
      });

      test('a chosen partner is searched on the server while the partner list is still unknown', () async {
        final server = FakeSearchServer([
          [assetDto(ownerId, id: 'own-1'), assetDto(alexId, id: 'alex-1')],
        ]);
        final unknown = resolveLibraryScope(LibraryScope.custom(const {alexId}), ownUserId: ownerId, directory: null);

        final batch = await executorFor(server: server).fetch(
          query: SkylabQuery(base: smart),
          scope: unknown,
        );

        expect(server.requests, hasLength(1), reason: 'nothing says the server cannot search Alex');
        expect(batch.assets.ids, ['alex-1']);
        expect(batch.uncoveredOwnerIds, isEmpty);
      });
    });
  });

  group('never a result from a library that was not chosen', () {
    // The server and the device both hold assets of everybody, strangers included.
    FakeSearchServer serverOfEverybody() => FakeSearchServer([
      [for (final owner in everyOwner) ...ownedBy(owner, 2)],
      [for (final owner in everyOwner.reversed) ...ownedBy(owner, 2)],
    ]);
    FakeLocalSearch databaseOfEverybody() =>
        FakeLocalSearch([for (final owner in everyOwner) ...storedFor(owner, 3, name: 'beach.jpg')]);

    final chosen = <String, ResolvedLibraryScope>{
      'my library': resolve(LibraryScope.custom(const {ownerId})),
      'one partner': onlyAlex,
      'two partners': resolve(LibraryScope.custom(const {alexId, blakeId})),
      'a hidden partner': resolve(LibraryScope.custom(const {caseyId})),
      'me and a hidden partner': resolve(LibraryScope.custom(const {ownerId, caseyId})),
      'a stranger was selected': resolve(LibraryScope.custom(const {alexId, evanId})),
      'a partner list still unknown': resolveLibraryScope(
        LibraryScope.custom(const {alexId}),
        ownUserId: ownerId,
        directory: null,
      ),
    };
    final queries = <String, SkylabQuery>{
      'file name (device)': SkylabQuery(base: byName),
      'advanced only (device)': SkylabQuery(base: empty, advanced: videosOnly),
      'smart (server)': SkylabQuery(base: smart),
      'text recognition (server)': SkylabQuery(base: textFilter(ocr: 'invoice')),
      'smart with advanced (server and device)': SkylabQuery(
        base: smart,
        advanced: const AdvancedCriteria(media: MediaCriteria(kinds: {MediaKind.photo})),
      ),
    };

    chosen.forEach((where, scope) {
      queries.forEach((what, query) {
        test('$what in $where', () async {
          final server = serverOfEverybody();
          final local = databaseOfEverybody();
          // The candidates of the server are known to the device too.
          local.assets.addAll([
            for (final page in server.pages)
              for (final dto in page) remoteAsset(dto.ownerId, id: dto.id),
          ]);
          final executor = executorFor(server: server, local: local);

          final emitted = <RemoteAsset>[];
          SearchCursor? cursor;
          do {
            final batch = await executor.fetch(query: query, scope: scope, cursor: cursor);
            emitted.addAll(batch.assets);
            cursor = batch.next;
          } while (cursor != null);

          expect(scope.ownerIds.containsAll(emitted.owners), isTrue, reason: 'emitted ${emitted.owners.toSet()}');
          expect(emitted.owners, isNot(contains(evanId)));
          expect(scope.ownerIds.containsAll(local.requestedOwnerIds), isTrue, reason: 'asked the device for more');
        });
      });
    });

    test('"all partners": the device is asked for the timeline partners only', () async {
      final scope = resolve(const LibraryScope.allPartners());
      final local = databaseOfEverybody();

      final batch = await executorFor(local: local).fetch(
        query: SkylabQuery(base: byName),
        scope: scope,
      );

      expect(local.requestedOwnerIds, {alexId, blakeId});
      expect(batch.assets.owners.toSet(), {alexId, blakeId});
    });

    test('"all partners" on the server: the user\'s own results are dropped', () async {
      final scope = resolve(const LibraryScope.allPartners());
      final server = FakeSearchServer([
        [...ownedBy(ownerId, 3), ...ownedBy(alexId, 2), ...ownedBy(blakeId, 1)],
      ]);

      final batch = await executorFor(server: server).fetch(
        query: SkylabQuery(base: smart),
        scope: scope,
      );

      expect(batch.assets.owners, [alexId, alexId, blakeId]);
    });

    test('"all partners" on the server: nothing from an owner outside the resolved libraries', () async {
      final scope = resolve(const LibraryScope.allPartners());

      final batch = await executorFor(server: serverOfEverybody()).fetch(
        query: SkylabQuery(base: smart),
        scope: scope,
      );

      expect(scope.ownerIds, {alexId, blakeId});
      expect(scope.ownerIds.containsAll(batch.assets.owners), isTrue, reason: 'emitted ${batch.assets.owners.toSet()}');
    });

    test('after a partner stopped sharing, their ID is in no request and their assets in no result', () async {
      final chosenBefore = LibraryScope.custom(const {alexId, blakeId});
      final afterRevocation = resolve(chosenBefore, directory: directoryOf([partnerLibrary(blakeId, 'Blake Partner')]));
      expect(afterRevocation.removedOwnerIds, {alexId});

      for (final query in queries.values) {
        final server = serverOfEverybody();
        final local = databaseOfEverybody();
        local.assets.addAll([
          for (final page in server.pages)
            for (final dto in page) remoteAsset(dto.ownerId, id: dto.id),
        ]);

        final batch = await executorFor(server: server, local: local).fetch(query: query, scope: afterRevocation);

        expect(local.requestedOwnerIds, isNot(contains(alexId)), reason: 'the device still holds Alex\'s assets');
        expect(batch.assets.owners, isNot(contains(alexId)));
        expect(batch.assets.owners.toSet().difference({blakeId}), isEmpty);
      }
    });

    test('a scope with a problem yields nothing even if a caller forgot to check', () async {
      final problems = [
        resolve(LibraryScope.custom(const {})),
        resolve(LibraryScope.custom(const {evanId})),
        resolve(const LibraryScope.allPartners(), directory: directoryOf(const [])),
      ];
      for (final scope in problems) {
        expect(scope.canSearch, isFalse);
        for (final query in queries.values) {
          final server = serverOfEverybody();
          final local = databaseOfEverybody();

          final batch = await executorFor(server: server, local: local).fetch(query: query, scope: scope);

          expect(batch.assets, isEmpty, reason: '${scope.problem} / ${query.toJson()}');
          expect(server.requests, isEmpty, reason: 'no server request for ${scope.problem}');
          expect(local.requestedOwnerIds, isEmpty, reason: 'no owner was named to the device');
        }
      }
    });
  });

  test('a cursor says where it points', () {
    expect(const SearchCursor(SearchPlanKind.local, 500), const SearchCursor(SearchPlanKind.local, 500));
    expect(
      const SearchCursor(SearchPlanKind.local, 500).hashCode,
      const SearchCursor(SearchPlanKind.local, 500).hashCode,
    );
    expect(const SearchCursor(SearchPlanKind.local, 2), isNot(const SearchCursor(SearchPlanKind.server, 2)));
    expect(const SearchCursor(SearchPlanKind.server, 2), isNot(const SearchCursor(SearchPlanKind.server, 3)));
    expect(const SearchCursor(SearchPlanKind.server, 2).toString(), 'SearchCursor(server 2)');
  });

  test('a local search request holds what the database needs', () {
    final request = LocalSearchRequest(
      query: SkylabQuery(base: byName),
      ownerIds: const {alexId},
      currentUserId: ownerId,
      now: clock,
    );
    expect(request.ownerIds, {alexId});
    expect(request.currentUserId, ownerId);
    expect(request.now, clock);
  });
}
