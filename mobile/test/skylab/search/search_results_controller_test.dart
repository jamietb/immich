import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/search_executor.dart';
import 'package:immich_mobile/skylab/search/search_results.controller.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

import '../partner_search/helpers.dart';

void main() {
  const limits = ScopedSearchLimits(minMatches: 5, maxMetadataPages: 2, maxSmartPages: 2, smartPageSize: 500);
  const pageSize = SkylabSearchExecutor.localPageSize;
  final byName = SkylabQuery(base: textFilter(filename: 'beach'));
  final smart = SkylabQuery(base: textFilter(context: 'red circle'));

  late FakeSearchServer server;
  late FakeLocalSearch local;
  late ResolvedLibraryScope scope;
  late List<bool> refreshRequests;
  late DateTime clock;
  late SearchResultsController controller;

  ResolvedLibraryScope resolve(LibraryScope chosen, {LibraryDirectory? directory}) =>
      resolveLibraryScope(chosen, ownUserId: ownerId, directory: directory ?? standardDirectory());

  SearchResultsController newController({ScopeResolver? resolver}) => SearchResultsController(
    executor: SkylabSearchExecutor(
      server: ScopedSearchService(server.fetch, limits: limits),
      local: local,
      now: () => clock,
    ),
    resolveScope:
        resolver ??
        ({required bool refreshPartners}) async {
          refreshRequests.add(refreshPartners);
          return scope;
        },
    now: () => clock,
  );

  setUp(() {
    server = FakeSearchServer([]);
    local = FakeLocalSearch();
    scope = resolve(LibraryScope.custom(const {alexId}));
    refreshRequests = [];
    clock = DateTime(2026, 12, 4, 9);
    controller = newController();
  });

  tearDown(() {
    if (controller.mounted) {
      controller.dispose();
    }
  });

  test('before the first run there is nothing, and nothing is known', () {
    expect(controller.state.assets, isEmpty);
    expect(controller.assets, isEmpty);
    expect(controller.state.isLoading, isFalse);
    expect(controller.state.hasMore, isTrue);
    expect(controller.state.refreshedAt, isNull);
    expect(controller.state.exactCount, isNull);
    expect(controller.state.status, const ScopedSearchStatus());
  });

  group('run', () {
    test('a search the device answers arrives complete, with its exact count and the time', () async {
      local.assets.addAll([...storedFor(alexId, 3, name: 'beach.jpg'), ...storedFor(ownerId, 2, name: 'beach.jpg')]);

      await controller.run(byName);

      expect(controller.state.assets.owners, [alexId, alexId, alexId]);
      expect(controller.assets, controller.state.assets);
      expect(controller.state.isLoading, isFalse);
      expect(controller.state.hasMore, isFalse);
      expect(controller.state.status.local, isTrue);
      expect(controller.state.status.isComplete, isTrue);
      expect(controller.state.exactCount, 3);
      expect(controller.state.refreshedAt, clock);
      expect(refreshRequests, [true], reason: 'a run checks the partner list');
      expect(server.requests, isEmpty);
    });

    test('while it runs the list is emptied and marked as loading', () async {
      local.assets.addAll(storedFor(alexId, 3, name: 'beach.jpg'));
      await controller.run(byName);
      final gate = Completer<void>();
      local.before = (_) => gate.future;

      final running = controller.run(byName);
      await pumpEventQueue();

      expect(controller.state.isLoading, isTrue);
      expect(controller.state.assets, isEmpty);
      expect(controller.state.refreshedAt, isNull, reason: 'the new run has not delivered yet');

      gate.complete();
      await running;
      expect(controller.state.isLoading, isFalse);
      expect(controller.state.assets, hasLength(3));
    });

    test('a refresh keeps the previous results on screen until the new ones arrive', () async {
      local.assets.addAll(storedFor(alexId, 3, name: 'beach.jpg'));
      await controller.run(byName);
      final firstRefresh = controller.state.refreshedAt;
      final gate = Completer<void>();
      local.before = (_) => gate.future;
      local.assets.addAll(storedFor(alexId, 2, name: 'beach.jpg'));
      clock = clock.add(const Duration(minutes: 5));

      final running = controller.run(byName, keepShowing: true);
      await pumpEventQueue();

      expect(controller.state.isLoading, isTrue);
      expect(controller.state.assets, hasLength(3), reason: 'still the previous results');
      expect(controller.state.refreshedAt, firstRefresh);

      gate.complete();
      await running;
      expect(controller.state.assets, hasLength(5));
      expect(controller.state.exactCount, 5);
      expect(controller.state.refreshedAt, clock);
      expect(controller.state.refreshedAt, isNot(firstRefresh));
    });

    test('a refresh that finds less shows less', () async {
      local.assets.addAll(storedFor(alexId, 3, name: 'beach.jpg'));
      await controller.run(byName);
      local.assets.removeLast();

      await controller.run(byName, keepShowing: true);

      expect(controller.state.assets, hasLength(2));
      expect(controller.state.exactCount, 2);
    });

    test('a search the server answers reports how far it got', () async {
      server.pages.addAll([ownedBy(ownerId, 10), ownedBy(ownerId, 10), ownedBy(alexId, 3)]);

      await controller.run(smart);

      expect(controller.state.assets, isEmpty);
      expect(controller.state.status.isIncomplete, isTrue);
      expect(controller.state.status.scanned, 20);
      expect(controller.state.status.smart, isTrue);
      expect(controller.state.hasMore, isTrue);
      expect(controller.state.exactCount, isNull, reason: 'more may follow');
      expect(controller.state.refreshedAt, clock, reason: 'the batch itself succeeded');
      expect(local.calls, isEmpty);
    });

    test('the status carries what the screen has to say about the search', () async {
      scope = resolve(LibraryScope.custom(const {ownerId, caseyId}));
      server.pages.add([assetDto(ownerId, id: 'older'), assetDto(alexId), assetDto(ownerId, id: 'newer')]);

      await controller.run(SkylabQuery(base: smart.base, sort: SearchSort.fileName));

      expect(controller.state.assets.ids, ['newer', 'older'], reason: 'ordered among what was found');
      expect(controller.state.status.sortedOnDevice, isTrue);
      expect(controller.state.status.uncoveredOwnerIds, {caseyId});
      expect(controller.state.status.restricted, isTrue);
    });
  });

  group('loadMore', () {
    test('fetches the next part of a long device result without asking for the partner list again', () async {
      local.assets.addAll(storedFor(alexId, pageSize + 120, name: 'beach.jpg'));

      await controller.run(byName);
      expect(controller.state.assets, hasLength(pageSize));
      expect(controller.state.hasMore, isTrue);
      expect(controller.state.exactCount, pageSize + 120, reason: 'the count is exact from the first batch on');
      final firstBatchAt = controller.state.refreshedAt;

      clock = clock.add(const Duration(minutes: 1));
      await controller.loadMore();
      expect(controller.state.assets, hasLength(pageSize + 120));
      expect(controller.state.assets.ids.toSet(), hasLength(pageSize + 120));
      expect(controller.state.hasMore, isFalse);
      expect(controller.state.exactCount, pageSize + 120);
      expect(controller.state.refreshedAt, firstBatchAt, reason: 'the time of the first batch');
      expect(refreshRequests, [true, false]);
      expect(local.callsOf(LocalCallKind.count), hasLength(1));
    });

    test('continues a server scan from where the budget stopped it', () async {
      server.pages.addAll([ownedBy(ownerId, 10), ownedBy(ownerId, 10), ownedBy(alexId, 3)]);
      await controller.run(smart);

      await controller.loadMore();

      expect(server.requestedPages, [1, 2, 3]);
      expect(controller.state.assets.owners, [alexId, alexId, alexId]);
      expect(controller.state.status.scanned, 23);
      expect(controller.state.hasMore, isFalse);
      expect(controller.state.exactCount, 3, reason: 'the server was read to the end');
    });

    test('does nothing before a run', () async {
      await controller.loadMore();

      expect(refreshRequests, isEmpty);
      expect(server.requests, isEmpty);
      expect(local.calls, isEmpty);
      expect(controller.state.isLoading, isFalse);
    });

    test('does nothing when everything has been fetched', () async {
      local.assets.addAll(storedFor(alexId, 2, name: 'beach.jpg'));
      await controller.run(byName);
      final calls = local.calls.length;

      await controller.loadMore();
      await controller.loadMore();

      expect(local.calls, hasLength(calls));
      expect(refreshRequests, [true]);
    });

    test('does nothing while a batch is under way', () async {
      local.assets.addAll(storedFor(alexId, pageSize + 5, name: 'beach.jpg'));
      await controller.run(byName);
      final gate = Completer<void>();
      local.before = (_) => gate.future;

      final first = controller.loadMore();
      await pumpEventQueue();
      await controller.loadMore();
      await controller.loadMore();
      gate.complete();
      await first;

      expect(local.callsOf(LocalCallKind.page), hasLength(2), reason: 'the run and one more page');
      expect(controller.state.assets, hasLength(pageSize + 5));
    });

    test('retries a failed batch from the part that failed', () async {
      server.pages.addAll([
        [...ownedBy(ownerId, 9), ...ownedBy(alexId, 1)],
        ownedBy(alexId, 4),
      ]);
      server.failingPages.add(2);

      await controller.run(smart);
      expect(controller.state.status.hasFailed, isTrue);
      expect(controller.state.assets, hasLength(1), reason: 'what was found before the failure stays');
      expect(controller.state.hasMore, isTrue);
      expect(controller.state.isLoading, isFalse);
      expect(controller.state.exactCount, isNull);

      server.failingPages.clear();
      await controller.loadMore();
      expect(controller.state.status.hasFailed, isFalse);
      expect(controller.state.assets.owners, List.filled(5, alexId));
      expect(server.requestedPages, [1, 2, 2]);
    });
  });

  group('superseded runs', () {
    test('a run that is overtaken by another never shows its results', () async {
      local.assets.addAll([
        remoteAsset(alexId, id: 'old-1', name: 'old.jpg'),
        remoteAsset(alexId, id: 'new-1', name: 'new.jpg'),
      ]);
      final gate = Completer<void>();
      local.before = (_) => gate.future;

      final first = controller.run(SkylabQuery(base: textFilter(filename: 'old')));
      await pumpEventQueue();

      local.before = null;
      await controller.run(SkylabQuery(base: textFilter(filename: 'new')));
      expect(controller.state.assets.ids, ['new-1']);

      gate.complete();
      await first;
      await pumpEventQueue();

      expect(controller.state.assets.ids, ['new-1']);
      expect(controller.state.isLoading, isFalse);
      expect(controller.state.exactCount, 1);
    });

    test('responses that arrive out of order leave the latest run on screen', () async {
      final gates = <Completer<void>>[];
      server.beforeServe = (_) {
        final gate = Completer<void>();
        gates.add(gate);
        return gate.future;
      };
      server.pages.add([assetDto(ownerId, id: 'o'), assetDto(alexId, id: 'a'), assetDto(blakeId, id: 'b')]);
      final pending = <Future<void>>[];

      for (final owner in [ownerId, alexId, blakeId]) {
        scope = resolve(LibraryScope.custom({owner}));
        pending.add(controller.run(SkylabQuery(base: textFilter(context: 'query for $owner'))));
        await pumpEventQueue();
      }
      expect(gates, hasLength(3));

      for (final gate in gates.reversed) {
        gate.complete();
        await pumpEventQueue();
      }
      await Future.wait(pending);

      expect(controller.state.assets.ids, ['b'], reason: 'only the last scope (Blake) may be shown');
      expect(controller.state.isLoading, isFalse);
    });

    test('a run overtaken while its libraries were being resolved asks for nothing', () async {
      local.assets.addAll(storedFor(alexId, 2, name: 'beach.jpg'));
      final lookups = <Completer<ResolvedLibraryScope>>[];
      controller.dispose();
      controller = newController(
        resolver: ({required bool refreshPartners}) {
          final lookup = Completer<ResolvedLibraryScope>();
          lookups.add(lookup);
          return lookup.future;
        },
      );

      final first = controller.run(SkylabQuery(base: textFilter(filename: 'asset')));
      await pumpEventQueue();
      final second = controller.run(byName);
      await pumpEventQueue();

      lookups[0].complete(resolve(LibraryScope.custom(const {ownerId, alexId, blakeId})));
      await first;
      expect(local.calls, isEmpty, reason: 'the overtaken run fetched nothing');

      lookups[1].complete(scope);
      await second;
      expect(local.calls.every((call) => call.request!.query == byName), isTrue);
      expect(controller.state.assets, hasLength(2));
    });

    test('a controller that was closed while it ran stays quiet', () async {
      local.assets.addAll(storedFor(alexId, 2, name: 'beach.jpg'));
      final gate = Completer<void>();
      local.before = (_) => gate.future;

      final running = controller.run(byName);
      await pumpEventQueue();
      controller.dispose();
      gate.complete();

      await expectLater(running, completes);
    });
  });

  group('nothing to search, or nowhere to search', () {
    test('an empty query fetches nothing: an empty definition is not "everything"', () async {
      local.assets.addAll(storedFor(alexId, 3));
      server.pages.add(ownedBy(alexId, 3));

      await controller.run(SkylabQuery.empty());

      expect(controller.state.assets, isEmpty);
      expect(controller.state.isLoading, isFalse);
      expect(controller.state.hasMore, isFalse);
      expect(controller.state.refreshedAt, isNull);
      expect(controller.state.exactCount, isNull);
      expect(refreshRequests, isEmpty, reason: 'not even the libraries are resolved');
      expect(server.requests, isEmpty);
      expect(local.calls, isEmpty);

      await controller.loadMore();
      expect(server.requests, isEmpty);
      expect(local.calls, isEmpty);
    });

    test('an order alone is still an empty query', () async {
      local.assets.addAll(storedFor(alexId, 3));

      await controller.run(SkylabQuery(base: emptySearchFilter(), sort: SearchSort.takenOldest));

      expect(controller.state.assets, isEmpty);
      expect(local.calls, isEmpty);
    });

    test('an empty query after a real one clears the list', () async {
      local.assets.addAll(storedFor(alexId, 3, name: 'beach.jpg'));
      await controller.run(byName);
      expect(controller.state.assets, hasLength(3));

      await controller.run(SkylabQuery.empty(), keepShowing: true);

      expect(controller.state.assets, isEmpty);
      expect(controller.state.exactCount, isNull);
    });

    for (final (name, problemScope, problem) in [
      (
        'the chosen partner no longer shares',
        resolveLibraryScope(
          LibraryScope.custom(const {alexId}),
          ownUserId: ownerId,
          directory: directoryOf([partnerLibrary(blakeId, 'Blake Partner')]),
        ),
        ScopeProblem.nothingSelected,
      ),
      (
        '"all partners" without a partner',
        resolveLibraryScope(const LibraryScope.allPartners(), ownUserId: ownerId, directory: directoryOf(const [])),
        ScopeProblem.noPartners,
      ),
    ]) {
      test('$name: no request at all, and the reason is reported', () async {
        scope = problemScope;
        local.assets.addAll([
          for (final owner in [ownerId, alexId, blakeId]) ...storedFor(owner, 2, name: 'beach.jpg'),
        ]);
        server.pages.add([...ownedBy(ownerId, 3), ...ownedBy(alexId, 3), ...ownedBy(blakeId, 3)]);

        for (final query in [
          byName,
          smart,
          SkylabQuery(
            base: smart.base,
            advanced: const AdvancedCriteria(media: MediaCriteria(kinds: {MediaKind.photo})),
          ),
        ]) {
          await controller.run(query);

          expect(controller.state.assets, isEmpty, reason: 'never widened to another library');
          expect(controller.state.status.problem, problem);
          expect(controller.state.status.restricted, isTrue);
          expect(controller.state.status.smart, query.base.isRanked);
          expect(controller.state.isLoading, isFalse);
          expect(controller.state.hasMore, isFalse);
          expect(controller.state.refreshedAt, isNull);
          expect(controller.state.exactCount, isNull);

          await controller.loadMore();
        }
        expect(server.requests, isEmpty);
        expect(local.calls, isEmpty);
      });
    }

    test('results found before a library was revoked do not stay when the next batch finds it gone', () async {
      server.pages.addAll([ownedBy(alexId, 5), ownedBy(alexId, 5)]);
      await controller.run(smart);
      expect(controller.state.assets, hasLength(5));
      expect(controller.state.hasMore, isTrue);

      scope = resolve(
        LibraryScope.custom(const {alexId}),
        directory: directoryOf([partnerLibrary(blakeId, 'Blake Partner')]),
      );
      await controller.loadMore();

      expect(controller.state.status.problem, ScopeProblem.nothingSelected);
      expect(server.requestedPages, [1], reason: 'nothing more was requested');
      expect(controller.state.assets, isEmpty, reason: 'Alex\'s assets must not linger');
    });
  });

  group('exactCount', () {
    test('is the device\'s count, not the number fetched so far', () async {
      local.assets.addAll(storedFor(alexId, pageSize + 1, name: 'beach.jpg'));

      await controller.run(byName);

      expect(controller.state.assets, hasLength(pageSize));
      expect(controller.state.exactCount, pageSize + 1);
    });

    test('is zero for a device search without a match', () async {
      await controller.run(byName);

      expect(controller.state.exactCount, 0);
    });

    test('is the number of results once the server was read to the end', () async {
      server.pages.add([...ownedBy(ownerId, 4), ...ownedBy(alexId, 2)]);

      await controller.run(smart);

      expect(controller.state.status.lastStop, ScopedSearchStop.exhausted);
      expect(controller.state.exactCount, 2);
    });

    test('is unknown while the server has more pages', () async {
      scope = resolve(const LibraryScope.all());
      server.pages.addAll([ownedBy(ownerId, 3), ownedBy(ownerId, 3)]);

      await controller.run(smart);

      expect(controller.state.status.lastStop, ScopedSearchStop.enough);
      expect(controller.state.assets, hasLength(3));
      expect(controller.state.exactCount, isNull);
    });

    test('is unknown after a failure', () async {
      server.pages.add(ownedBy(alexId, 2));
      server.failingPages.add(1);

      await controller.run(smart);

      expect(controller.state.status.hasFailed, isTrue);
      expect(controller.state.exactCount, isNull);
    });

    test('stays the device\'s count when a later page fails', () async {
      local.assets.addAll(storedFor(alexId, pageSize + 7, name: 'beach.jpg'));
      await controller.run(byName);
      local.before = (_) async => throw StateError('database is locked');

      await controller.loadMore();

      expect(controller.state.status.hasFailed, isTrue);
      expect(controller.state.assets, hasLength(pageSize));
      expect(controller.state.exactCount, pageSize + 7);
      expect(controller.state.hasMore, isTrue);
    });
  });

  group('refreshedAt', () {
    test('is not set by a first batch that failed', () async {
      local.before = (_) async => throw StateError('database is locked');

      await controller.run(byName);

      expect(controller.state.status.hasFailed, isTrue);
      expect(controller.state.refreshedAt, isNull);
      expect(controller.state.isLoading, isFalse);
    });

    test('a failed refresh forgets the time of the previous one', () async {
      local.assets.addAll(storedFor(alexId, 2, name: 'beach.jpg'));
      await controller.run(byName);
      expect(controller.state.refreshedAt, isNotNull);
      local.before = (_) async => throw StateError('database is locked');

      await controller.run(byName, keepShowing: true);

      expect(controller.state.refreshedAt, isNull, reason: 'what is shown is not a fresh result');
      expect(controller.state.status.hasFailed, isTrue);
    });

    test('is set again by the next successful run', () async {
      local.before = (_) async => throw StateError('database is locked');
      await controller.run(byName);
      local.before = null;
      clock = clock.add(const Duration(seconds: 30));

      await controller.run(byName);

      expect(controller.state.refreshedAt, clock);
    });

    test('is set when the first batch succeeds on a retry', () async {
      local.assets.addAll(storedFor(alexId, 2, name: 'beach.jpg'));
      local.before = (_) async => throw StateError('database is locked');
      await controller.run(byName);
      local.before = null;

      // The retry continues from the part that failed, which is the first batch.
      await controller.loadMore();

      expect(controller.state.assets, hasLength(2));
      expect(controller.state.refreshedAt, isNotNull);
    });
  });

  group('assetCount', () {
    test('announces an emptied list and then every new length, without repeats', () async {
      local.assets.addAll(storedFor(alexId, pageSize + 3, name: 'beach.jpg'));
      final counts = <int>[];
      final subscription = controller.assetCount.listen(counts.add);

      await controller.run(byName);
      await controller.loadMore();
      await controller.loadMore();
      await pumpEventQueue();

      expect(counts, [0, pageSize, pageSize + 3]);
      await subscription.cancel();
    });

    test('a refresh that keeps the list on screen does not announce an empty list', () async {
      local.assets.addAll(storedFor(alexId, 2, name: 'beach.jpg'));
      await controller.run(byName);
      final counts = <int>[];
      final subscription = controller.assetCount.listen(counts.add);
      local.assets.addAll(storedFor(alexId, 1, name: 'beach.jpg'));

      await controller.run(byName, keepShowing: true);
      await pumpEventQueue();

      expect(counts, [3]);
      await subscription.cancel();
    });

    test('an unusable scope announces an empty list', () async {
      local.assets.addAll(storedFor(alexId, 2, name: 'beach.jpg'));
      await controller.run(byName);
      final counts = <int>[];
      final subscription = controller.assetCount.listen(counts.add);
      scope = resolve(LibraryScope.custom(const {}));

      await controller.run(byName, keepShowing: true);
      await pumpEventQueue();

      expect(counts, [0]);
      await subscription.cancel();
    });

    test('ends when the controller is closed', () async {
      final done = Completer<void>();
      controller.assetCount.listen((_) {}, onDone: done.complete);

      controller.dispose();

      await expectLater(done.future, completes);
    });
  });

  group('never a result from a library that was not chosen', () {
    test('device and server results of every other owner are left out', () async {
      scope = resolve(LibraryScope.custom(const {alexId, caseyId}));
      local.assets.addAll([
        for (final owner in [ownerId, alexId, blakeId, caseyId, evanId]) ...storedFor(owner, 2, name: 'beach.jpg'),
      ]);
      server.pages.add([
        for (final owner in [ownerId, alexId, blakeId, caseyId, evanId]) ...ownedBy(owner, 2),
      ]);

      await controller.run(byName);
      expect(controller.state.assets.owners.toSet(), {alexId, caseyId});

      await controller.run(smart);
      expect(scope.ownerIds.containsAll(controller.state.assets.owners), isTrue);
      expect(controller.state.assets.owners, isNot(contains(evanId)));
      expect(local.requestedOwnerIds, {alexId, caseyId});
    });

    test('after a partner stopped sharing, a refresh asks nothing about them and shows nothing of theirs', () async {
      scope = resolve(LibraryScope.custom(const {alexId, blakeId}));
      local.assets.addAll([...storedFor(alexId, 2, name: 'beach.jpg'), ...storedFor(blakeId, 2, name: 'beach.jpg')]);
      await controller.run(byName);
      expect(controller.state.assets.owners.toSet(), {alexId, blakeId});
      local.calls.clear();

      // Alex stops sharing. The device still holds Alex's assets until the next sync.
      scope = resolve(
        LibraryScope.custom(const {alexId, blakeId}),
        directory: directoryOf([partnerLibrary(blakeId, 'Blake Partner')]),
      );
      await controller.run(byName, keepShowing: true);

      expect(local.requestedOwnerIds, {blakeId});
      expect(controller.state.assets.owners.toSet(), {blakeId});
      expect(controller.state.exactCount, 2);
    });
  });
}
