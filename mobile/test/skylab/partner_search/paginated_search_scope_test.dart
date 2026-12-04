import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/tag.model.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/presentation/pages/search/paginated_search.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/search_executor.dart';
import 'package:immich_mobile/skylab/search/search_session.provider.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:mocktail/mocktail.dart';

import '../../infrastructure/repository.mock.dart';
import 'helpers.dart';

const everyOwner = [ownerId, alexId, blakeId, caseyId, evanId];
const videosOnly = AdvancedCriteria(media: MediaCriteria(kinds: {MediaKind.video}));

void main() {
  const limits = ScopedSearchLimits(minMatches: 5, maxMetadataPages: 2, maxSmartPages: 2, smartPageSize: 500);
  const pageSize = SkylabSearchExecutor.localPageSize;
  late MockRemoteAssetRepository remoteAssets;
  late FakeLocalSearch local;
  late ResolvedLibraryScope scope;
  late SearchScreenExtras extras;
  late List<bool> refreshRequests;
  final notifiers = <PaginatedSearchNotifier>[];

  ResolvedLibraryScope resolve(LibraryScope chosen, {LibraryDirectory? directory}) =>
      resolveLibraryScope(chosen, ownUserId: ownerId, directory: directory ?? standardDirectory());

  /// The real planner and the real page scanner, over a fake server and a fake device database.
  PaginatedSearchNotifier notifierFor(FakeSearchServer server, {SearchScopeResolver? resolver}) {
    final notifier = PaginatedSearchNotifier(
      SkylabSearchExecutor(
        server: ScopedSearchService(server.fetch, limits: limits),
        local: local,
      ),
      remoteAssets,
      resolver ??
          ({required bool refreshPartners}) async {
            refreshRequests.add(refreshPartners);
            return scope;
          },
      () => extras,
    );
    notifiers.add(notifier);
    return notifier;
  }

  setUp(() {
    registerFallbackValue(AssetVisibility.timeline);
    remoteAssets = MockRemoteAssetRepository();
    when(() => remoteAssets.watchDeletedAssetIds(any(), any())).thenAnswer((_) => const Stream.empty());
    local = FakeLocalSearch()
      ..matches = (request, asset) =>
          request.query.advanced.media.kinds.isEmpty ||
          request.query.advanced.media.kinds.contains(MediaKind.video) == (asset.type == AssetType.video);
    scope = resolve(const LibraryScope.all());
    extras = const SearchScreenExtras();
    refreshRequests = [];
  });

  tearDown(() {
    for (final notifier in notifiers) {
      if (notifier.mounted) {
        notifier.dispose();
      }
    }
    notifiers.clear();
  });

  group('all libraries, no fork feature in use (upstream behaviour)', () {
    test('returns every owner the server returns, from one page, without touching the device', () async {
      final server = FakeSearchServer([
        [...ownedBy(ownerId, 2), ...ownedBy(alexId, 2), ...ownedBy(blakeId, 1)],
      ]);
      final notifier = notifierFor(server);

      await notifier.search(textFilter(filename: 'beach'));

      expect(notifier.state.assets.owners, [ownerId, ownerId, alexId, alexId, blakeId]);
      expect(notifier.state.skylab.restricted, isFalse);
      expect(notifier.state.skylab.local, isFalse);
      expect(notifier.state.skylab.total, isNull);
      expect(notifier.state.isLoading, isFalse);
      expect(notifier.state.nextPage, isNull);
      expect(server.requests, hasLength(1));
      expect(server.requests.single.size, isNull);
      expect(local.calls, isEmpty);
    });

    test('loads page after page as the user scrolls', () async {
      final server = FakeSearchServer([ownedBy(ownerId, 3), ownedBy(alexId, 3), ownedBy(blakeId, 1)]);
      final notifier = notifierFor(server);
      final filter = textFilter(context: 'beach');

      await notifier.search(filter);
      expect(notifier.state.assets, hasLength(3));
      expect(notifier.state.nextPage, 2);

      await notifier.search(filter);
      await notifier.search(filter);
      expect(notifier.state.assets.owners, [ownerId, ownerId, ownerId, alexId, alexId, alexId, blakeId]);
      expect(notifier.state.nextPage, isNull);
      expect(server.requestedPages, [1, 2, 3]);

      await notifier.search(filter);
      expect(server.requestedPages, [1, 2, 3], reason: 'nothing more to ask for');
    });
  });

  group('a file-name or description search in chosen libraries is answered by the device', () {
    for (final (what, filter) in [
      ('file name', textFilter(filename: 'beach')),
      ('description', textFilter(description: 'birthday')),
    ]) {
      test('$what: in one go, with an exact total and nothing left to scan', () async {
        scope = resolve(LibraryScope.custom(const {alexId}));
        local.assets.addAll([
          ...storedFor(alexId, 7, name: 'beach.jpg'),
          ...storedFor(ownerId, 20, name: 'beach.jpg'),
          ...storedFor(blakeId, 5, name: 'beach.jpg'),
        ]);
        // The server would need three pages for the same answer. It is not asked.
        final server = FakeSearchServer([ownedBy(ownerId, 10), ownedBy(ownerId, 10), ownedBy(alexId, 7)]);
        final notifier = notifierFor(server);

        await notifier.search(filter);

        expect(notifier.state.assets.owners, List.filled(7, alexId));
        expect(notifier.state.skylab.local, isTrue);
        expect(notifier.state.skylab.total, 7);
        expect(notifier.state.skylab.restricted, isTrue);
        expect(notifier.state.skylab.isComplete, isTrue);
        expect(notifier.state.skylab.isIncomplete, isFalse, reason: 'no "keep searching"');
        expect(notifier.state.skylab.scanned, 0);
        expect(notifier.state.skylab.lastStop, ScopedSearchStop.exhausted);
        expect(notifier.state.nextPage, isNull);
        expect(notifier.state.isLoading, isFalse);
        expect(server.requests, isEmpty);
        expect(local.requestedOwnerIds, {alexId});
        expect(refreshRequests, [true]);
      });
    }

    test('a partner hidden from the timeline is found, although the server would not search it', () async {
      scope = resolve(LibraryScope.custom(const {caseyId}));
      local.assets.addAll([...storedFor(caseyId, 3, name: 'beach.jpg'), ...storedFor(ownerId, 3, name: 'beach.jpg')]);
      final notifier = notifierFor(FakeSearchServer([]));

      await notifier.search(textFilter(filename: 'beach'));

      expect(notifier.state.assets.owners, [caseyId, caseyId, caseyId]);
      expect(notifier.state.skylab.uncoveredOwnerIds, isEmpty);
      expect(notifier.state.skylab.total, 3);
    });

    test('no match is a complete answer with a total of zero', () async {
      scope = resolve(LibraryScope.custom(const {alexId}));
      local.assets.addAll(storedFor(ownerId, 4, name: 'nothing.jpg'));
      final notifier = notifierFor(FakeSearchServer([ownedBy(ownerId, 4)]));

      await notifier.search(textFilter(filename: 'nothing'));

      expect(notifier.state.assets, isEmpty);
      expect(notifier.state.skylab.total, 0);
      expect(notifier.state.skylab.isIncomplete, isFalse);
      expect(notifier.state.skylab.hasFailed, isFalse);
      expect(notifier.state.skylab.lastStop, ScopedSearchStop.exhausted);
      expect(notifier.state.skylab.restricted, isTrue, reason: 'so the screen can say "none in these libraries"');
      expect(notifier.state.nextPage, isNull);
    });

    test('a long answer is read in pages while the total stays exact', () async {
      scope = resolve(LibraryScope.custom(const {alexId}));
      local.assets.addAll(storedFor(alexId, pageSize + 40, name: 'beach.jpg'));
      final notifier = notifierFor(FakeSearchServer([]));
      final filter = textFilter(filename: 'beach');

      await notifier.search(filter);
      expect(notifier.state.assets, hasLength(pageSize));
      expect(notifier.state.skylab.total, pageSize + 40);
      expect(notifier.state.nextPage, isNotNull);
      expect(notifier.state.skylab.isIncomplete, isFalse);

      await notifier.search(filter);
      expect(notifier.state.assets, hasLength(pageSize + 40));
      expect(notifier.state.assets.ids.toSet(), hasLength(pageSize + 40));
      expect(notifier.state.skylab.total, pageSize + 40);
      expect(notifier.state.nextPage, isNull);
      expect(local.callsOf(LocalCallKind.count), hasLength(1));
      expect(refreshRequests, [true, false], reason: 'the partner list is only re-checked when a search starts');
    });

    test('a database failure is reported and a retry resumes', () async {
      scope = resolve(LibraryScope.custom(const {alexId}));
      local.assets.addAll(storedFor(alexId, 3, name: 'beach.jpg'));
      final notifier = notifierFor(FakeSearchServer([]));
      final filter = textFilter(filename: 'beach');
      local.before = (_) async => throw StateError('database is locked');

      await notifier.search(filter);
      expect(notifier.state.skylab.hasFailed, isTrue);
      expect(notifier.state.assets, isEmpty);
      expect(notifier.state.nextPage, isNotNull, reason: 'not presented as "no more results"');
      expect(notifier.state.isLoading, isFalse);

      local.before = null;
      await notifier.search(filter);
      expect(notifier.state.skylab.hasFailed, isFalse);
      expect(notifier.state.assets, hasLength(3));
      expect(notifier.state.skylab.total, 3);
    });

    test('a failed device search is not reported as complete', () async {
      scope = resolve(LibraryScope.custom(const {alexId}));
      local.before = (_) async => throw StateError('database is locked');
      final notifier = notifierFor(FakeSearchServer([]));

      await notifier.search(textFilter(filename: 'beach'));

      expect(notifier.state.skylab.hasFailed, isTrue);
      expect(notifier.state.skylab.isComplete, isFalse);
    });
  });

  group('advanced conditions and a chosen order (read from the search screen when the search starts)', () {
    test('an advanced condition makes the device answer, even for all libraries', () async {
      extras = const SearchScreenExtras(criteria: videosOnly);
      local.assets.addAll([
        remoteAsset(ownerId, id: 'own-video', name: 'beach.mov', type: AssetType.video),
        remoteAsset(ownerId, id: 'own-photo', name: 'beach.jpg'),
        remoteAsset(alexId, id: 'alex-video', name: 'beach.mov', type: AssetType.video),
        remoteAsset(caseyId, id: 'casey-video', name: 'beach.mov', type: AssetType.video),
        remoteAsset(evanId, id: 'evan-video', name: 'beach.mov', type: AssetType.video),
      ]);
      final server = FakeSearchServer([ownedBy(ownerId, 3)]);
      final notifier = notifierFor(server);

      await notifier.search(textFilter(filename: 'beach'));

      expect(notifier.state.assets.ids, unorderedEquals(['own-video', 'alex-video']));
      expect(notifier.state.skylab.local, isTrue);
      expect(notifier.state.skylab.total, 2);
      expect(notifier.state.skylab.restricted, isTrue);
      expect(server.requests, isEmpty);
      expect(local.requestedOwnerIds, {ownerId, alexId, blakeId}, reason: 'the user and the timeline partners');
      expect(local.calls.first.request!.query.advanced, videosOnly);
    });

    test('an order alone makes the device answer too, and the database applies it', () async {
      extras = const SearchScreenExtras(sort: SearchSort.fileName);
      local.assets.addAll(storedFor(ownerId, 3, name: 'beach.jpg'));
      final server = FakeSearchServer([ownedBy(ownerId, 3)]);
      final notifier = notifierFor(server);

      await notifier.search(textFilter(filename: 'beach'));

      expect(notifier.state.skylab.local, isTrue);
      expect(notifier.state.skylab.restricted, isFalse, reason: 'nothing was filtered');
      expect(notifier.state.skylab.sortedOnDevice, isFalse, reason: 'the database returned them in order');
      expect(local.calls.first.request!.query.sort, SearchSort.fileName);
      expect(server.requests, isEmpty);
    });

    test('a smart search with advanced conditions: server candidates, confirmed on the device', () async {
      scope = resolve(LibraryScope.custom(const {alexId}));
      extras = const SearchScreenExtras(criteria: videosOnly);
      final page = [
        assetDto(alexId, id: 'alex-photo'),
        assetDto(alexId, id: 'alex-video'),
        assetDto(ownerId, id: 'own-video'),
        assetDto(alexId, id: 'alex-video-2'),
      ];
      local.assets.addAll([
        for (final dto in page)
          remoteAsset(dto.ownerId, id: dto.id, type: dto.id.contains('video') ? AssetType.video : AssetType.image),
      ]);
      final server = FakeSearchServer([page]);
      final notifier = notifierFor(server);

      await notifier.search(textFilter(context: 'red circle'));

      expect(notifier.state.assets.ids, ['alex-video', 'alex-video-2']);
      expect(notifier.state.skylab.local, isFalse);
      expect(notifier.state.skylab.smart, isTrue);
      expect(notifier.state.skylab.restricted, isTrue);
      expect(notifier.state.skylab.total, isNull);
      expect(server.requests, hasLength(1));
      final check = local.calls.single;
      expect(check.kind, LocalCallKind.filterIds);
      expect(check.assetIds, ['alex-photo', 'alex-video', 'alex-video-2']);
      expect(check.ownerIds, {alexId});
    });

    test('a smart search in a chosen order sorts what was found so far, and says so', () async {
      scope = resolve(LibraryScope.custom(const {alexId}));
      extras = const SearchScreenExtras(sort: SearchSort.fileName);
      final server = FakeSearchServer([
        [assetDto(alexId, id: 'c', name: 'c.jpg'), assetDto(alexId, id: 'a', name: 'a.jpg')],
        [assetDto(alexId, id: 'b', name: 'b.jpg')],
      ]);
      final notifier = notifierFor(server);

      await notifier.search(textFilter(context: 'red circle'));

      expect(notifier.state.assets.ids, ['a', 'b', 'c']);
      expect(notifier.state.skylab.sortedOnDevice, isTrue);
    });
  });

  group('smart, text-recognition and tag searches in chosen libraries scan the server\'s pages', () {
    final scanning = <String, SearchFilter>{
      'smart': textFilter(context: 'red circle'),
      'text recognition': textFilter(ocr: 'invoice'),
      'tags': textFilter().copyWith(
        tags: {const Tag(id: 'tag-1', value: 'family')},
      ),
    };

    scanning.forEach((what, filter) {
      test('$what: shows only the chosen owner across pages', () async {
        scope = resolve(LibraryScope.custom(const {alexId}));
        final server = FakeSearchServer([
          ownedBy(ownerId, 10),
          [...ownedBy(ownerId, 4), ...ownedBy(alexId, 6)],
          [...ownedBy(blakeId, 3), ...ownedBy(alexId, 2)],
        ]);
        final notifier = notifierFor(server);

        await notifier.search(filter);
        expect(notifier.state.assets.owners, List.filled(6, alexId));
        expect(notifier.state.skylab.restricted, isTrue);
        expect(notifier.state.skylab.local, isFalse);
        expect(notifier.state.skylab.scanned, 20);
        expect(notifier.state.skylab.total, isNull);
        expect(notifier.state.nextPage, 3);

        await notifier.search(filter);
        expect(notifier.state.assets.owners, List.filled(8, alexId));
        expect(notifier.state.assets.owners, isNot(contains(ownerId)));
        expect(notifier.state.assets.owners, isNot(contains(blakeId)));
        expect(notifier.state.nextPage, isNull);
        expect(refreshRequests, [true, false], reason: 'the partner list is only re-checked when a search starts');
        expect(local.calls, isEmpty);
      });

      test('$what: an unfinished scan is flagged as incomplete, and continuing resumes it', () async {
        scope = resolve(LibraryScope.custom(const {alexId}));
        final server = FakeSearchServer([ownedBy(ownerId, 10), ownedBy(ownerId, 10), ownedBy(alexId, 3)]);
        final notifier = notifierFor(server);

        await notifier.search(filter);
        expect(notifier.state.assets, isEmpty);
        expect(notifier.state.skylab.isIncomplete, isTrue);
        expect(notifier.state.skylab.isComplete, isFalse);
        expect(notifier.state.skylab.smart, filter.isRanked);
        expect(notifier.state.skylab.scanned, 20);
        expect(notifier.state.nextPage, isNotNull, reason: 'not presented as "no more results"');

        await notifier.search(filter);
        expect(notifier.state.assets.owners, [alexId, alexId, alexId]);
        expect(notifier.state.skylab.isIncomplete, isFalse);
        expect(notifier.state.skylab.isComplete, isTrue);
        expect(notifier.state.skylab.scanned, 23);
        expect(notifier.state.nextPage, isNull);
      });
    });

    test('no matches is a complete answer, not an incomplete one', () async {
      scope = resolve(LibraryScope.custom(const {alexId}));
      final notifier = notifierFor(FakeSearchServer([ownedBy(ownerId, 4)]));

      await notifier.search(textFilter(context: 'nothing'));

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
      final filter = textFilter(context: 'beach');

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

    test('a failure with all libraries is reported too', () async {
      final server = FakeSearchServer([ownedBy(ownerId, 3)], failingPages: {1});
      final notifier = notifierFor(server);

      await notifier.search(textFilter(context: 'beach'));

      expect(notifier.state.skylab.hasFailed, isTrue);
      expect(notifier.state.nextPage, isNotNull);
      expect(notifier.state.isLoading, isFalse);
    });

    test('a hidden partner among the chosen libraries is named as not covered', () async {
      scope = resolve(LibraryScope.custom(const {ownerId, caseyId}));
      final server = FakeSearchServer([
        [...ownedBy(ownerId, 2), ...ownedBy(alexId, 2)],
      ]);
      final notifier = notifierFor(server);

      await notifier.search(textFilter(context: 'beach'));

      expect(notifier.state.assets.owners, [ownerId, ownerId]);
      expect(notifier.state.skylab.uncoveredOwnerIds, {caseyId});
    });

    test('a choice the server does not search at all asks nothing and says which libraries are left out', () async {
      scope = resolve(LibraryScope.custom(const {caseyId}));
      final server = FakeSearchServer([
        [for (final owner in everyOwner) assetDto(owner)],
      ]);
      final notifier = notifierFor(server);

      await notifier.search(textFilter(context: 'beach'));

      expect(server.requests, isEmpty);
      expect(local.calls, isEmpty);
      expect(notifier.state.assets, isEmpty);
      expect(notifier.state.skylab.uncoveredOwnerIds, {caseyId});
      expect(notifier.state.skylab.restricted, isTrue);
      expect(notifier.state.nextPage, isNull);
      expect(notifier.state.isLoading, isFalse);
    });
  });

  group('a scope that cannot be searched', () {
    final revoked = resolveLibraryScope(
      LibraryScope.custom(const {alexId}),
      ownUserId: ownerId,
      directory: directoryOf([partnerLibrary(blakeId, 'Blake Partner')]),
    );
    final noPartners = resolveLibraryScope(
      const LibraryScope.allPartners(),
      ownUserId: ownerId,
      directory: directoryOf(const []),
    );

    for (final (what, filter) in [
      ('file name', textFilter(filename: 'beach')),
      ('smart', textFilter(context: 'beach')),
      ('text recognition', textFilter(ocr: 'beach')),
    ]) {
      test('$what: makes no request of any kind and shows nothing', () async {
        for (final (problemScope, problem) in [
          (revoked, ScopeProblem.nothingSelected),
          (noPartners, ScopeProblem.noPartners),
        ]) {
          scope = problemScope;
          extras = const SearchScreenExtras(criteria: videosOnly, sort: SearchSort.takenNewest);
          local.assets.addAll([for (final owner in everyOwner) ...storedFor(owner, 2, name: 'beach.jpg')]);
          final server = FakeSearchServer([
            [...ownedBy(ownerId, 3), ...ownedBy(blakeId, 3)],
          ]);
          final notifier = notifierFor(server);

          await notifier.search(filter);

          expect(server.requests, isEmpty, reason: 'a revoked selection must not fall back to another library');
          expect(local.calls, isEmpty, reason: 'nor to the device');
          expect(notifier.state.assets, isEmpty);
          expect(notifier.state.skylab.problem, problem);
          expect(notifier.state.skylab.restricted, isTrue);
          expect(notifier.state.skylab.smart, filter.isRanked);
          expect(notifier.state.isLoading, isFalse);
          expect(notifier.state.nextPage, isNull);

          await notifier.search(filter);
          expect(server.requests, isEmpty, reason: 'asking again changes nothing');
          expect(local.calls, isEmpty);
        }
      });
    }

    test('after the user chooses again, the search runs', () async {
      scope = revoked;
      local.assets.addAll(storedFor(blakeId, 2, name: 'beach.jpg'));
      final notifier = notifierFor(FakeSearchServer([]));
      final filter = textFilter(filename: 'beach');
      await notifier.search(filter);
      expect(notifier.state.skylab.problem, ScopeProblem.nothingSelected);

      notifier.clear();
      scope = resolve(LibraryScope.custom(const {blakeId}));
      await notifier.search(filter);

      expect(notifier.state.skylab.problem, ScopeProblem.none);
      expect(notifier.state.assets.owners, [blakeId, blakeId]);
    });
  });

  group('superseded searches', () {
    test('results of a superseded server search never appear', () async {
      scope = resolve(LibraryScope.custom(const {alexId}));
      final gate = Completer<void>();
      final server = FakeSearchServer([
        [assetDto(alexId, id: 'old-alex'), assetDto(ownerId, id: 'old-owner')],
      ]);
      server.beforeServe = (_) => gate.future;
      final notifier = notifierFor(server);

      // The first search is still waiting for the server...
      final first = notifier.search(textFilter(context: 'old'));
      await pumpEventQueue();
      expect(notifier.state.isLoading, isTrue);

      // ...when the query and the scope change.
      notifier.clear();
      scope = resolve(LibraryScope.custom(const {blakeId}));
      server.beforeServe = null;
      server.pages
        ..clear()
        ..add([assetDto(blakeId, id: 'new-blake'), assetDto(alexId, id: 'new-alex')]);
      await notifier.search(textFilter(context: 'new'));
      expect(notifier.state.assets.ids, ['new-blake']);

      // The old response arrives late and must be ignored.
      gate.complete();
      await first;
      await pumpEventQueue();

      expect(notifier.state.assets.ids, ['new-blake']);
      expect(notifier.state.assets.owners, [blakeId]);
      expect(notifier.state.isLoading, isFalse);
    });

    test('results of a superseded device search never appear', () async {
      scope = resolve(LibraryScope.custom(const {alexId}));
      local.assets.addAll([
        remoteAsset(alexId, id: 'old-alex', name: 'old.jpg'),
        remoteAsset(blakeId, id: 'new-blake', name: 'new.jpg'),
        remoteAsset(alexId, id: 'new-alex', name: 'new.jpg'),
      ]);
      final gate = Completer<void>();
      local.before = (_) => gate.future;
      final notifier = notifierFor(FakeSearchServer([]));

      final first = notifier.search(textFilter(filename: 'old'));
      await pumpEventQueue();
      expect(notifier.state.isLoading, isTrue);

      notifier.clear();
      scope = resolve(LibraryScope.custom(const {blakeId}));
      local.before = null;
      await notifier.search(textFilter(filename: 'new'));
      expect(notifier.state.assets.ids, ['new-blake']);

      gate.complete();
      await first;
      await pumpEventQueue();

      expect(notifier.state.assets.ids, ['new-blake']);
      expect(notifier.state.skylab.total, 1);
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
        pending.add(notifier.search(textFilter(context: 'query-$owner')));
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

    test('rapid changes between device searches leave only the latest on screen', () async {
      local.assets.addAll([
        remoteAsset(ownerId, id: 'o', name: 'beach.jpg'),
        remoteAsset(alexId, id: 'a', name: 'beach.jpg'),
        remoteAsset(blakeId, id: 'b', name: 'beach.jpg'),
      ]);
      final gates = <Completer<void>>[];
      local.before = (call) {
        if (call.kind != LocalCallKind.count) {
          return Future.value();
        }
        final gate = Completer<void>();
        gates.add(gate);
        return gate.future;
      };
      final notifier = notifierFor(FakeSearchServer([]));
      final pending = <Future<void>>[];

      for (final owner in [ownerId, alexId, blakeId]) {
        notifier.clear();
        scope = resolve(LibraryScope.custom({owner}));
        pending.add(notifier.search(textFilter(filename: 'beach')));
        await pumpEventQueue();
      }
      expect(gates, hasLength(3));

      for (final gate in gates.reversed) {
        gate.complete();
        await pumpEventQueue();
      }
      await Future.wait(pending);

      expect(notifier.state.assets.ids, ['b']);
    });

    test('clearing during the scope lookup drops that search', () async {
      final lookup = Completer<ResolvedLibraryScope>();
      final server = FakeSearchServer([ownedBy(ownerId, 3)]);
      local.assets.addAll(storedFor(ownerId, 3, name: 'beach.jpg'));
      final notifier = notifierFor(server, resolver: ({required bool refreshPartners}) => lookup.future);

      final search = notifier.search(textFilter(filename: 'beach'));
      await pumpEventQueue();
      notifier.clear();
      lookup.complete(resolve(const LibraryScope.all()));
      await search;

      expect(server.requests, isEmpty);
      expect(local.calls, isEmpty);
      expect(notifier.state.assets, isEmpty);
      expect(notifier.state.isLoading, isFalse);
    });

    test('a second request while one is under way is ignored', () async {
      scope = resolve(LibraryScope.custom(const {alexId}));
      final gate = Completer<void>();
      final server = FakeSearchServer([ownedBy(alexId, 2)]);
      server.beforeServe = (_) => gate.future;
      final notifier = notifierFor(server);
      final filter = textFilter(context: 'beach');

      final first = notifier.search(filter);
      await pumpEventQueue();
      await notifier.search(filter);
      gate.complete();
      await first;

      expect(server.requests, hasLength(1));
      expect(notifier.state.assets, hasLength(2));
    });

    test('clear returns to the state before any search', () async {
      scope = resolve(LibraryScope.custom(const {alexId}));
      final notifier = notifierFor(FakeSearchServer([ownedBy(alexId, 2)]));
      await notifier.search(textFilter(context: 'beach'));
      expect(notifier.state.assets, hasLength(2));

      notifier.clear();

      expect(notifier.state.assets, isEmpty);
      expect(notifier.state.nextPage, 1);
      expect(notifier.state.isLoading, isFalse);
      expect(notifier.state.skylab, const ScopedSearchStatus());
    });
  });

  group('repeats', () {
    test('an asset served twice is shown once, but equal checksums under different owners are kept', () async {
      scope = resolve(LibraryScope.custom(const {alexId, blakeId}));
      final repeated = assetDto(alexId, id: 'a-1', checksum: 'same-bytes');
      final server = FakeSearchServer([
        [repeated, ...ownedBy(ownerId, 9)],
        [repeated, assetDto(blakeId, id: 'b-1', checksum: 'same-bytes')],
      ]);
      final notifier = notifierFor(server);

      await notifier.search(textFilter(context: 'shared-duplicate'));

      expect(notifier.state.assets.ids, ['a-1', 'b-1']);
    });
  });

  group('never a result from a library that was not chosen', () {
    final filters = <String, SearchFilter>{
      'file name (device)': textFilter(filename: 'beach'),
      'smart (server)': textFilter(context: 'beach'),
      'text recognition (server)': textFilter(ocr: 'beach'),
    };
    final chosen = <String, LibraryScope>{
      'my library': LibraryScope.custom(const {ownerId}),
      'one partner': LibraryScope.custom(const {alexId}),
      'a hidden partner and me': LibraryScope.custom(const {ownerId, caseyId}),
      'two partners and a stranger': LibraryScope.custom(const {alexId, blakeId, evanId}),
    };

    chosen.forEach((where, choice) {
      filters.forEach((what, filter) {
        for (final criteria in [
          AdvancedCriteria.none,
          const AdvancedCriteria(media: MediaCriteria(kinds: {MediaKind.photo})),
        ]) {
          test('$what in $where${criteria.isEmpty ? '' : ' with an advanced condition'}', () async {
            scope = resolve(choice);
            extras = SearchScreenExtras(criteria: criteria);
            final server = FakeSearchServer([
              [for (final owner in everyOwner) ...ownedBy(owner, 2)],
              [for (final owner in everyOwner.reversed) ...ownedBy(owner, 2)],
            ]);
            local.assets.addAll([
              for (final owner in everyOwner) ...storedFor(owner, 3, name: 'beach.jpg'),
              for (final page in server.pages)
                for (final dto in page) remoteAsset(dto.ownerId, id: dto.id),
            ]);
            final notifier = notifierFor(server);

            while (notifier.state.nextPage != null) {
              await notifier.search(filter);
            }

            final shown = notifier.state.assets.owners.toSet();
            expect(scope.ownerIds.containsAll(shown), isTrue, reason: 'shown: $shown');
            expect(shown, isNot(contains(evanId)));
            expect(scope.ownerIds.containsAll(local.requestedOwnerIds), isTrue, reason: 'asked the device for more');
          });
        }
      });
    });

    test('after a partner stopped sharing, no request names them and none of their assets is shown', () async {
      final choice = LibraryScope.custom(const {alexId, blakeId});
      scope = resolve(choice);
      local.assets.addAll([...storedFor(alexId, 2, name: 'beach.jpg'), ...storedFor(blakeId, 2, name: 'beach.jpg')]);
      final server = FakeSearchServer([
        [...ownedBy(alexId, 2), ...ownedBy(blakeId, 2)],
      ]);
      // The device knows the server's candidates too.
      local.assets.addAll([for (final dto in server.pages.single) remoteAsset(dto.ownerId, id: dto.id)]);
      final notifier = notifierFor(server);
      await notifier.search(textFilter(filename: 'beach'));
      expect(notifier.state.assets.owners.toSet(), {alexId, blakeId});

      // The partner list changes: Alex no longer shares. The device and the server still hold Alex's assets.
      final previous = scope;
      scope = resolve(choice, directory: directoryOf([partnerLibrary(blakeId, 'Blake Partner')]));
      expect(scope.invalidatesResultsOf(previous), isTrue, reason: 'the screen re-runs the search');
      local.calls.clear();

      for (final filter in [textFilter(filename: 'beach'), textFilter(context: 'beach')]) {
        for (final criteria in [
          AdvancedCriteria.none,
          const AdvancedCriteria(media: MediaCriteria(kinds: {MediaKind.photo})),
        ]) {
          extras = SearchScreenExtras(criteria: criteria);
          notifier.clear();
          await notifier.search(filter);

          expect(notifier.state.assets.owners.toSet(), {blakeId}, reason: '$filter');
        }
      }
      expect(local.requestedOwnerIds, {blakeId}, reason: 'Alex\'s ID is in no request to the device');
    });
  });

  group('results that are deleted while they are shown', () {
    test('disappear from the list, and the count follows', () async {
      scope = resolve(LibraryScope.custom(const {alexId}));
      final deleted = StreamController<Set<String>>();
      addTearDown(deleted.close);
      when(() => remoteAssets.watchDeletedAssetIds(any(), any())).thenAnswer((_) => deleted.stream);
      final server = FakeSearchServer([
        [assetDto(alexId, id: 'a-1'), assetDto(alexId, id: 'a-2'), assetDto(alexId, id: 'a-3')],
      ]);
      final notifier = notifierFor(server);
      final counts = <int>[];
      final subscription = notifier.assetCount.listen(counts.add);

      await notifier.search(textFilter(context: 'beach'));
      expect(notifier.state.assets.ids, ['a-1', 'a-2', 'a-3']);

      deleted.add({'a-2'});
      await pumpEventQueue();

      expect(notifier.state.assets.ids, ['a-1', 'a-3']);
      expect(counts, [3, 2]);
      final watched = verify(() => remoteAssets.watchDeletedAssetIds(captureAny(), AssetVisibility.timeline)).captured;
      expect((watched.single as Iterable<String>).toList(), ['a-1', 'a-2', 'a-3']);
      await subscription.cancel();
    });

    test('a search in the archive watches the archive', () async {
      local.assets.addAll(storedFor(ownerId, 1));
      final notifier = notifierFor(FakeSearchServer([ownedBy(ownerId, 1)]));

      await notifier.search(
        textFilter(
          filename: 'asset',
        ).copyWith(display: const SearchDisplayFilters(isNotInAlbum: false, isArchive: true, isFavorite: false)),
      );

      verify(() => remoteAssets.watchDeletedAssetIds(any(), AssetVisibility.archive)).called(1);
    });
  });
}
