import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/user.model.dart';
import 'package:immich_mobile/providers/infrastructure/user.provider.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_store.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_transfer.dart';
import 'package:immich_mobile/skylab/collections/smart_collections.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope_store.dart';
import 'package:immich_mobile/skylab/search/search_results.controller.dart';
import 'package:immich_mobile/skylab/search/search_session.provider.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:mocktail/mocktail.dart';

import '../../service.mocks.dart';
import 'helpers.dart';

/// A store whose reads wait until the test lets them through.
class SlowStore implements SmartCollectionStore {
  final MemorySmartCollectionStore inner = MemorySmartCollectionStore();
  final Map<String, Completer<void>> gates = {};

  @override
  Future<StoredSmartCollections> read(String accountKey) async {
    await (gates[accountKey] ??= Completer<void>()).future;
    return inner.read(accountKey);
  }

  @override
  Future<void> write(String accountKey, List<SmartCollection> collections) => inner.write(accountKey, collections);
}

/// A signed-in account with a controllable store, clock, partner list and search engine.
class Harness {
  final SmartCollectionStore store;
  final FakeSearchExecutor executor = FakeSearchExecutor();
  final MemoryLibraryScopeStore scopeStore = MemoryLibraryScopeStore();
  final MockUserService userService = MockUserService();
  late final FixedDirectory directory;
  DateTime now = DateTime.utc(2026, 12, 4, 11, 30);

  late final ProviderContainer container;

  Harness({SmartCollectionStore? store, LibraryDirectory? partners}) : store = store ?? MemorySmartCollectionStore() {
    directory = FixedDirectory(partners ?? standardDirectory());
    when(() => userService.tryGetMyUser()).thenReturn(
      UserDto(
        id: ownerId,
        email: 'owner@skylab.test',
        name: 'Olivia Owner',
        profileChangedAt: DateTime.utc(2026, 1, 1),
      ),
    );
    when(() => userService.watchMyUser()).thenAnswer((_) => const Stream.empty());

    container = ProviderContainer(
      overrides: [
        userServiceProvider.overrideWithValue(userService),
        currentUserProvider.overrideWith((ref) => CurrentUserProvider(userService)),
        skylabAccountKeyProvider.overrideWith((ref) => ref.watch(testAccountKeyProvider)),
        skylabLibraryScopeStoreProvider.overrideWithValue(scopeStore),
        skylabLibraryDirectoryProvider.overrideWith(() => directory),
        skylabSearchExecutorProvider.overrideWithValue(executor),
        smartCollectionStoreProvider.overrideWithValue(this.store),
        smartCollectionClockProvider.overrideWithValue(() => now),
      ],
    );
    // Keep the list alive like a screen does.
    container.listen(smartCollectionsProvider, (_, _) {});
  }

  SmartCollectionsNotifier get notifier => container.read(smartCollectionsProvider.notifier);
  SmartCollectionsState get state => container.read(smartCollectionsProvider);
  List<String> get names => [for (final collection in state.ordered) collection.name];
  LibraryPrefsNotifier get prefs => container.read(skylabLibraryPrefsProvider.notifier);

  void switchAccount(String? accountKey) => container.read(testAccountKeyProvider.notifier).state = accountKey;

  /// Opens a collection the way its page does and waits for the search to settle.
  Future<SearchResultsController> open(String id) async {
    container.listen(smartCollectionResultsProvider(id), (_, _) {});
    await pumpEventQueue();
    return container.read(smartCollectionResultsProvider(id).notifier);
  }

  SearchResultsState results(String id) => container.read(smartCollectionResultsProvider(id));

  /// What a fresh start of the app would read from the same store.
  Future<List<SmartCollection>> stored([String? accountKey]) async =>
      (await store.read(accountKey ?? ownerKey)).collections;

  void dispose() => container.dispose();
}

void main() {
  late Harness harness;

  tearDown(() => harness.dispose());

  Future<SmartCollection> create(
    String name, {
    SkylabQuery? query,
    CollectionLibraries? libraries,
    bool pinned = false,
  }) => harness.notifier.create(
    name: name,
    query: query ?? fileNameQuery(name.toLowerCase()),
    libraries: libraries ?? const CollectionLibraries.followApp(),
    pinned: pinned,
  );

  group('loading', () {
    test('the stored collections of the account appear once they have been read', () async {
      final store = MemorySmartCollectionStore();
      await store.write(ownerKey, [collection(id: 'c-1'), collection(id: 'c-2', name: 'Holidays')]);
      harness = Harness(store: store);

      expect(harness.state.loaded, isFalse);
      expect(harness.state.collections, isEmpty);

      await harness.notifier.ready;

      expect(harness.state.loaded, isTrue);
      expect(harness.names, ['Receipts', 'Holidays']);
      expect(harness.state.byId('c-2')!.name, 'Holidays');
      expect(harness.state.byId('nope'), isNull);
    });

    test('signed out there are no collections and nothing can be saved', () async {
      harness = Harness();
      harness.switchAccount(null);

      expect(harness.state.loaded, isTrue);
      expect(harness.state.collections, isEmpty);
      await expectLater(create('Receipts'), throwsA(isA<SmartCollectionsUnavailableException>()));
      expect(await harness.stored(), isEmpty);
    });

    test('problems the store reports are passed on', () async {
      final store = FlakyStore()
        ..readAnswer = StoredSmartCollections(
          collections: [collection()],
          skipped: 2,
          problem: SmartCollectionStoreProblem.damaged,
        );
      harness = Harness(store: store);
      await harness.notifier.ready;

      expect(harness.state.problem, SmartCollectionStoreProblem.damaged);
      expect(harness.state.skipped, 2);
      expect(harness.state.canSave, isTrue);
      expect(harness.names, ['Receipts']);
    });

    test('collections saved by a newer version cannot be changed and are not overwritten', () async {
      final store = FlakyStore()
        ..readAnswer = const StoredSmartCollections(problem: SmartCollectionStoreProblem.newerVersion);
      harness = Harness(store: store);
      await harness.notifier.ready;

      expect(harness.state.canSave, isFalse);
      await expectLater(
        create('Receipts'),
        throwsA(
          isA<SmartCollectionStoreException>().having(
            (error) => error.problem,
            'problem',
            SmartCollectionStoreProblem.newerVersion,
          ),
        ),
      );
      expect(store.writes, 0);
      expect(harness.state.collections, isEmpty);
    });
  });

  group('changes', () {
    setUp(() => harness = Harness());

    test('create saves a new collection at the end, with a new ID and the time of saving', () async {
      final receipts = await create('  Receipts  ');
      final holidays = await create(
        'Holidays',
        libraries: CollectionLibraries.fixed(LibraryScope.custom(const {alexId})),
      );

      expect(receipts.name, 'Receipts');
      expect(receipts.id, matches(RegExp(r'^[0-9a-f-]{36}$')));
      expect(receipts.id, isNot(holidays.id));
      expect(receipts.createdAt, harness.now);
      expect(receipts.updatedAt, harness.now);
      expect(receipts.pinned, isFalse);
      expect(receipts.cache, isNull);
      expect(receipts.coverAssetId, isNull);
      expect(holidays.libraries.fixedScope, LibraryScope.custom(const {alexId}));
      expect(harness.names, ['Receipts', 'Holidays']);
      expect(await harness.stored(), [receipts, holidays]);
    });

    test('a name that cannot be used is refused and nothing is saved', () async {
      await expectLater(create('   '), throwsArgumentError);
      await expectLater(create('x' * 81), throwsArgumentError);

      expect(harness.state.collections, isEmpty);
      expect(await harness.stored(), isEmpty);
    });

    test('rename changes the name and the time of change, nothing else', () async {
      final receipts = await create('Receipts');
      await harness.notifier.recordRefresh(receipts.id, cacheOf(12));
      harness.now = harness.now.add(const Duration(hours: 1));

      final renamed = await harness.notifier.rename(receipts.id, ' Paperwork ');

      expect(renamed!.name, 'Paperwork');
      expect(renamed.id, receipts.id);
      expect(renamed.definition, receipts.definition);
      expect(renamed.createdAt, receipts.createdAt);
      expect(renamed.updatedAt, harness.now);
      expect(renamed.cache, cacheOf(12), reason: 'a new name finds the same things');
      expect(await harness.stored(), [renamed]);
      await expectLater(harness.notifier.rename(receipts.id, ''), throwsArgumentError);
      expect(await harness.notifier.rename('no-such-id', 'Name'), isNull);
    });

    test('changing the search or the libraries forgets what the last refresh found', () async {
      final receipts = await create('Receipts');
      await harness.notifier.recordRefresh(receipts.id, cacheOf(12));
      await harness.notifier.setCover(receipts.id, 'asset-7');

      final requeried = await harness.notifier.update(receipts.id, query: fileNameQuery('invoice'));
      expect(requeried!.query, fileNameQuery('invoice'));
      expect(requeried.cache, isNull);
      expect(requeried.coverAssetId, 'asset-7', reason: 'the cover is the user\'s choice');

      await harness.notifier.recordRefresh(receipts.id, cacheOf(3));
      final rescoped = await harness.notifier.update(
        receipts.id,
        libraries: const CollectionLibraries.fixed(LibraryScope.allPartners()),
      );
      expect(rescoped!.libraries, const CollectionLibraries.fixed(LibraryScope.allPartners()));
      expect(rescoped.cache, isNull);
      expect(await harness.stored(), [rescoped]);
    });

    test('a change that changes nothing is not saved again', () async {
      final store = FlakyStore();
      harness.dispose();
      harness = Harness(store: store);
      final receipts = await create('Receipts');
      harness.now = harness.now.add(const Duration(hours: 1));
      final writes = store.writes;

      final same = await harness.notifier.update(receipts.id, name: 'Receipts', query: receipts.query);
      await harness.notifier.setPinned(receipts.id, false);
      await harness.notifier.setCover(receipts.id, null);

      expect(same, receipts);
      expect(store.writes, writes);
      expect(harness.state.byId(receipts.id)!.updatedAt, receipts.updatedAt);
    });

    test('duplicate adds an unpinned, never refreshed copy right after the original', () async {
      final receipts = await create('Receipts', pinned: true);
      await create('Holidays');
      await harness.notifier.recordRefresh(receipts.id, cacheOf(12));
      await harness.notifier.setCover(receipts.id, 'asset-7');

      final copy = await harness.notifier.duplicate(receipts.id);

      expect(copy!.name, 'Receipts copy');
      expect(copy.id, isNot(receipts.id));
      expect(copy.definition, receipts.definition);
      expect(copy.pinned, isFalse);
      expect(copy.cache, isNull);
      expect(copy.coverAssetId, 'asset-7');
      expect(harness.state.collections.map((c) => c.name), ['Receipts', 'Receipts copy', 'Holidays']);
      expect(await harness.stored(), harness.state.collections);

      final second = await harness.notifier.duplicate(receipts.id);
      expect(second!.name, 'Receipts copy (2)');
      expect(await harness.notifier.duplicate('no-such-id'), isNull);
    });

    test('duplicate takes the copy\'s name from the caller and keeps it within the limit', () async {
      final receipts = await create('Receipts');
      final long = await create('n' * 80);

      expect(
        (await harness.notifier.duplicate(receipts.id, copyName: (name) => 'Copy of $name'))!.name,
        'Copy of Receipts',
      );
      final copy = await harness.notifier.duplicate(long.id);
      expect(copy!.name, '${'n' * 76} (2)');
    });

    test('delete removes the collection and only the collection', () async {
      final receipts = await create('Receipts');
      final holidays = await create('Holidays');

      expect(await harness.notifier.delete(receipts.id), isTrue);

      expect(harness.names, ['Holidays']);
      expect(await harness.stored(), [holidays]);
      expect(await harness.notifier.delete(receipts.id), isFalse, reason: 'it is already gone');
      expect(harness.executor.calls, isEmpty, reason: 'deleting looks at no asset');
    });

    test('pinned collections come first, each group in the user\'s order', () async {
      final a = await create('A');
      await create('B');
      final c = await create('C');

      await harness.notifier.setPinned(c.id, true);
      expect(harness.names, ['C', 'A', 'B']);
      await harness.notifier.setPinned(a.id, true);
      expect(harness.names, ['A', 'C', 'B'], reason: 'pinned ones keep their relative order');
      expect((await harness.stored()).where((c) => c.pinned).map((c) => c.name), ['A', 'C']);

      await harness.notifier.setPinned(a.id, false);
      expect(harness.names, ['C', 'A', 'B']);
      expect(await harness.notifier.setPinned('no-such-id', true), isNull);
    });

    test('reorder moves a collection to where it was dropped', () async {
      for (final name in ['A', 'B', 'C', 'D']) {
        await create(name);
      }

      await harness.notifier.reorder(3, 0);
      expect(harness.names, ['D', 'A', 'B', 'C']);
      await harness.notifier.reorder(0, 2);
      expect(harness.names, ['A', 'B', 'D', 'C']);
      expect((await harness.stored()).map((c) => c.name), ['A', 'B', 'D', 'C']);

      await harness.notifier.reorder(1, 1);
      await harness.notifier.reorder(-1, 2);
      await harness.notifier.reorder(0, 9);
      expect(harness.names, ['A', 'B', 'D', 'C'], reason: 'positions that do not exist change nothing');
    });

    test('reorder keeps pinned collections ahead of the others', () async {
      final a = await create('A');
      final b = await create('B');
      await create('C');
      await create('D');
      await harness.notifier.setPinned(a.id, true);
      await harness.notifier.setPinned(b.id, true);
      expect(harness.names, ['A', 'B', 'C', 'D']);

      await harness.notifier.reorder(1, 0);
      expect(harness.names, ['B', 'A', 'C', 'D'], reason: 'within the pinned group');
      await harness.notifier.reorder(3, 2);
      expect(harness.names, ['B', 'A', 'D', 'C'], reason: 'within the others');
      await harness.notifier.reorder(3, 0);
      expect(harness.names, ['B', 'A', 'C', 'D'], reason: 'an unpinned one cannot go above the pinned ones');
      expect((await harness.stored()).map((c) => c.name), ['B', 'A', 'C', 'D']);
    });

    test('a cover can be chosen and returned to automatic', () async {
      final receipts = await create('Receipts');
      await harness.notifier.recordRefresh(receipts.id, cacheOf(12));

      final chosen = await harness.notifier.setCover(receipts.id, 'asset-7');
      expect(chosen!.coverAssetId, 'asset-7');
      expect(chosen.effectiveCoverAssetId, 'asset-7');
      expect((await harness.stored()).single.coverAssetId, 'asset-7');

      final automatic = await harness.notifier.setCover(receipts.id, null);
      expect(automatic!.coverAssetId, isNull);
      expect(automatic.effectiveCoverAssetId, 'asset-1', reason: 'the first result of the last refresh');
      expect((await harness.stored()).single.coverAssetId, isNull);

      await expectLater(harness.notifier.setCover(receipts.id, 'not an id'), throwsArgumentError);
    });

    test('a refresh result is remembered without counting as a change by the user', () async {
      final receipts = await create('Receipts');
      harness.now = harness.now.add(const Duration(hours: 1));

      await harness.notifier.recordRefresh(receipts.id, cacheOf(40, exact: false));

      final stored = (await harness.stored()).single;
      expect(stored.cache, cacheOf(40, exact: false));
      expect(stored.updatedAt, receipts.updatedAt);
      expect(stored.definition, receipts.definition);
      await harness.notifier.recordRefresh('no-such-id', cacheOf(1));
    });

    test('a refresh result for a search the collection no longer has is dropped', () async {
      final receipts = await create('Receipts');
      final edited = await harness.notifier.update(receipts.id, query: fileNameQuery('invoice'));

      // The search with the old conditions finishes only now.
      await harness.notifier.recordRefresh(receipts.id, cacheOf(12), of: receipts.definition);
      expect(harness.state.byId(receipts.id)!.cache, isNull, reason: 'that count belongs to another search');

      await harness.notifier.recordRefresh(receipts.id, cacheOf(3), of: edited!.definition);
      expect(harness.state.byId(receipts.id)!.cache, cacheOf(3));
    });

    test('every change is there after a restart', () async {
      final a = await create('A');
      final b = await create('B');
      await create('C');
      await harness.notifier.rename(a.id, 'A renamed');
      await harness.notifier.setPinned(b.id, true);
      await harness.notifier.duplicate(b.id);
      await harness.notifier.setCover(a.id, 'asset-9');
      await harness.notifier.reorder(3, 1);
      await harness.notifier.recordRefresh(a.id, cacheOf(5));
      final before = harness.state.collections;
      final store = harness.store;

      harness.dispose();
      harness = Harness(store: store);
      await harness.notifier.ready;

      expect(harness.state.collections, before);
      expect(harness.names, ['B', 'C', 'A renamed', 'B copy']);
    });

    test('a change that cannot be saved is reported and not shown', () async {
      final store = FlakyStore();
      harness.dispose();
      harness = Harness(store: store);
      final receipts = await create('Receipts');

      store.writeError = const SmartCollectionStoreException(SmartCollectionStoreProblem.unreadable);
      await expectLater(create('Holidays'), throwsA(isA<SmartCollectionStoreException>()));
      await expectLater(harness.notifier.rename(receipts.id, 'Renamed'), throwsA(isA<SmartCollectionStoreException>()));
      await expectLater(harness.notifier.delete(receipts.id), throwsA(isA<SmartCollectionStoreException>()));

      expect(harness.state.collections, [receipts], reason: 'the list shows what is really stored');

      // Remembering a refresh is not worth an error message.
      await harness.notifier.recordRefresh(receipts.id, cacheOf(3));
      expect(harness.state.collections, [receipts]);

      store.writeError = null;
      await create('Holidays');
      expect(harness.names, ['Receipts', 'Holidays']);
    });
  });

  group('import and export', () {
    setUp(() => harness = Harness());

    test('export holds every collection in the order shown and nothing about the account', () async {
      await create('Receipts');
      final holidays = await create('Holidays', pinned: true);
      await harness.notifier.recordRefresh(holidays.id, cacheOf(12, previews: const ['asset-preview']));

      final text = await harness.notifier.exportText();

      expect(text.indexOf('Holidays'), lessThan(text.indexOf('Receipts')), reason: 'pinned first');
      expect(text, isNot(contains(holidays.id)));
      expect(text, isNot(contains('asset-preview')));
      expect(text, isNot(contains(ownerKey)));
      expect(text, isNot(contains(serverHost)));
      expect(text, isNot(contains(ownerId)));
    });

    test('import adds what the file holds, renamed where a name is taken, and saves it', () async {
      final receipts = await create('Receipts');
      final text = await harness.notifier.exportText();
      harness.now = harness.now.add(const Duration(days: 1));

      final result = await harness.notifier.importText(text);

      expect(result.error, isNull);
      expect(result.collections.single.name, 'Receipts (2)');
      expect(result.collections.single.id, isNot(receipts.id));
      expect(result.collections.single.createdAt, harness.now);
      expect(harness.names, ['Receipts', 'Receipts (2)']);
      expect(await harness.stored(), harness.state.collections);
      expect(harness.state.collections.first, receipts, reason: 'nothing existing is overwritten');

      await harness.notifier.importText(text);
      expect(harness.names, ['Receipts', 'Receipts (2)', 'Receipts (3)']);
    });

    test('a file that cannot be used adds nothing and says why', () async {
      final store = FlakyStore();
      harness.dispose();
      harness = Harness(store: store);
      await create('Receipts');
      final writes = store.writes;

      final result = await harness.notifier.importText('{"format": "something-else"}');

      expect(result.error, SmartCollectionImportError.wrongFormat);
      expect(result.collections, isEmpty);
      expect(harness.names, ['Receipts']);
      expect(store.writes, writes, reason: 'nothing is stored');
    });

    test('collections move between accounts only through a file', () async {
      await create('Receipts');
      final text = await harness.notifier.exportText();

      harness.switchAccount(otherKey);
      await harness.notifier.ready;
      expect(harness.names, isEmpty);
      await harness.notifier.importText(text);

      expect(harness.names, ['Receipts']);
      expect((await harness.stored(otherKey)).single.name, 'Receipts');
      expect((await harness.stored(ownerKey)).single.id, isNot((await harness.stored(otherKey)).single.id));
    });
  });

  group('accounts', () {
    test('switching account shows the other account\'s collections and never mixes them', () async {
      final store = MemorySmartCollectionStore();
      await store.write(otherKey, [collection(id: 'o-1', name: 'Theirs')]);
      harness = Harness(store: store);
      await create('Mine');

      harness.switchAccount(otherKey);
      expect(harness.state.loaded, isFalse, reason: 'the previous account\'s list is not shown meanwhile');
      expect(harness.state.collections, isEmpty);
      await harness.notifier.ready;
      expect(harness.names, ['Theirs']);

      await create('Also theirs');
      expect((await harness.stored(otherKey)).map((c) => c.name), ['Theirs', 'Also theirs']);
      expect((await harness.stored(ownerKey)).map((c) => c.name), ['Mine']);

      harness.switchAccount(ownerKey);
      await harness.notifier.ready;
      expect(harness.names, ['Mine']);

      harness.switchAccount(null);
      expect(harness.state.collections, isEmpty);
      expect(harness.state.loaded, isTrue);
    });

    test('a list that arrives after the account changed is dropped', () async {
      final store = SlowStore();
      await store.inner.write(ownerKey, [collection(id: 'c-1', name: 'Mine')]);
      await store.inner.write(otherKey, [collection(id: 'o-1', name: 'Theirs')]);
      harness = Harness(store: store);
      harness.state;

      harness.switchAccount(otherKey);
      harness.state;
      store.gates[otherKey]!.complete();
      await harness.notifier.ready;
      expect(harness.names, ['Theirs']);

      // The first account's read finishes only now.
      store.gates[ownerKey]!.complete();
      await pumpEventQueue();

      expect(harness.names, ['Theirs']);
    });

    test('a change asked for one account is not applied to the next', () async {
      final store = SlowStore();
      harness = Harness(store: store);
      harness.state;

      // Asked for before the first account has even been read.
      final pending = create('Receipts');
      harness.switchAccount(otherKey);
      harness.state;
      store.gates[ownerKey]!.complete();
      store.gates[otherKey]!.complete();

      await expectLater(pending, throwsA(isA<SmartCollectionsUnavailableException>()));
      await harness.notifier.ready;
      expect(harness.state.collections, isEmpty);
      expect(await store.inner.read(ownerKey).then((stored) => stored.collections), isEmpty);
      expect(await store.inner.read(otherKey).then((stored) => stored.collections), isEmpty);
    });
  });

  group('results', () {
    setUp(() => harness = Harness());

    test('the list alone never searches; opening a collection does, once', () async {
      final receipts = await create('Receipts');
      await create('Holidays');
      await harness.notifier.rename(receipts.id, 'Paperwork');
      await harness.notifier.duplicate(receipts.id);
      await harness.notifier.exportText();
      await pumpEventQueue();
      expect(harness.executor.calls, isEmpty);

      await harness.open(receipts.id);

      expect(harness.executor.calls, hasLength(1));
      expect(harness.executor.calls.single.query, receipts.query);
      expect(harness.executor.calls.single.cursor, isNull);
    });

    test('a completed run is recorded: exact count, first four results, time', () async {
      harness.executor.answer = (_) => completeBatch(remoteAssets(6), total: 6);
      final receipts = await create('Receipts');

      await harness.open(receipts.id);

      final results = harness.results(receipts.id);
      expect(results.assets, hasLength(6));
      expect(results.isLoading, isFalse);
      final cache = harness.state.byId(receipts.id)!.cache!;
      expect(cache.count, 6);
      expect(cache.countIsExact, isTrue);
      expect(cache.previewAssetIds, ['asset-1', 'asset-2', 'asset-3', 'asset-4']);
      expect(cache.refreshedAt, harness.now);
      expect(results.refreshedAt, harness.now);
      expect((await harness.stored()).single.cache, cache, reason: 'the list screen reads it after a restart');
      expect(harness.executor.calls, hasLength(1), reason: 'recording a result does not start another search');
    });

    test('a run that did not check everything records "at least" what it found', () async {
      harness.executor.answer = (_) => partialBatch(remoteAssets(3));
      final receipts = await create('Receipts');

      await harness.open(receipts.id);

      final cache = harness.state.byId(receipts.id)!.cache!;
      expect(cache.count, 3);
      expect(cache.countIsExact, isFalse);
      expect(harness.results(receipts.id).status.isIncomplete, isTrue);
    });

    test('a partial run that found nothing records no number at all', () async {
      harness.executor.answer = (_) => partialBatch(const []);
      final receipts = await create('Receipts');

      await harness.open(receipts.id);

      final cache = harness.state.byId(receipts.id)!.cache!;
      expect(cache.count, isNull);
      expect(cache.countIsExact, isFalse);
      expect(cache.previewAssetIds, isEmpty);
    });

    test('a failed run leaves the last good result in place', () async {
      final receipts = await create('Receipts');
      await harness.notifier.recordRefresh(receipts.id, cacheOf(12));
      harness.executor.answer = (_) => failedBatch();

      await harness.open(receipts.id);

      expect(harness.results(receipts.id).status.hasFailed, isTrue);
      expect(harness.state.byId(receipts.id)!.cache, cacheOf(12));
    });

    test('a collection without conditions asks for nothing and shows nothing', () async {
      final empty = await create('Empty', query: SkylabQuery.empty());

      await harness.open(empty.id);

      expect(harness.executor.calls, isEmpty, reason: 'an empty definition is not "everything"');
      expect(harness.results(empty.id).assets, isEmpty);
      expect(harness.state.byId(empty.id)!.cache, isNull);
    });

    test('changing the definition runs the search again; other changes do not', () async {
      final receipts = await create('Receipts');
      await harness.open(receipts.id);
      expect(harness.executor.calls, hasLength(1));

      await harness.notifier.rename(receipts.id, 'Paperwork');
      await harness.notifier.setPinned(receipts.id, true);
      await harness.notifier.setCover(receipts.id, 'asset-7');
      await harness.notifier.recordRefresh(receipts.id, cacheOf(99));
      await pumpEventQueue();
      expect(harness.executor.calls, hasLength(1));

      await harness.notifier.update(receipts.id, query: fileNameQuery('invoice'));
      await pumpEventQueue();
      expect(harness.executor.calls, hasLength(2));
      expect(harness.executor.calls.last.query, fileNameQuery('invoice'));

      await harness.notifier.update(
        receipts.id,
        libraries: CollectionLibraries.fixed(LibraryScope.custom(const {blakeId})),
      );
      await pumpEventQueue();
      expect(harness.executor.calls, hasLength(3));
      expect(harness.executor.calls.last.scope.ownerIds, {blakeId});
    });

    test('a refresh keeps the results on screen until the new ones arrive', () async {
      harness.executor.answer = (_) => completeBatch(remoteAssets(3));
      final receipts = await create('Receipts');
      final controller = await harness.open(receipts.id);

      harness.executor.gate = Completer<void>();
      harness.executor.answer = (_) => completeBatch(remoteAssets(5));
      final refresh = controller.run(receipts.query, keepShowing: true);
      await pumpEventQueue();

      expect(harness.results(receipts.id).assets, hasLength(3));
      expect(harness.results(receipts.id).isLoading, isTrue);

      harness.executor.gate!.complete();
      await refresh;
      await pumpEventQueue();

      expect(harness.results(receipts.id).assets, hasLength(5));
      expect(harness.state.byId(receipts.id)!.cache!.count, 5);
    });

    test('closing the collection stops its search', () async {
      final receipts = await create('Receipts');
      final subscription = harness.container.listen(smartCollectionResultsProvider(receipts.id), (_, _) {});
      await pumpEventQueue();
      final controller = harness.container.read(smartCollectionResultsProvider(receipts.id).notifier);

      subscription.close();
      await pumpEventQueue();

      expect(controller.mounted, isFalse);
    });
  });

  group('libraries', () {
    setUp(() => harness = Harness());

    test('a collection that follows the app uses the app-wide choice of the moment', () async {
      final following = await create('Following');
      await harness.open(following.id);

      expect(harness.executor.calls.single.scope.scope, const LibraryScope.all());
      expect(harness.executor.calls.single.scope.ownerIds, {ownerId, alexId, blakeId});

      await harness.prefs.setGlobal(LibraryScope.custom(const {alexId}));
      await pumpEventQueue();

      expect(harness.executor.calls, hasLength(2), reason: 'the open collection starts again');
      expect(harness.executor.calls.last.scope.scope, LibraryScope.custom(const {alexId}));
      expect(harness.executor.calls.last.scope.ownerIds, {alexId});
      expect(harness.state.byId(following.id)!.libraries, const CollectionLibraries.followApp());
    });

    test('a collection with fixed libraries is not affected by the app-wide choice', () async {
      final fixed = await create('Fixed', libraries: CollectionLibraries.fixed(LibraryScope.custom(const {blakeId})));
      await harness.open(fixed.id);

      expect(harness.executor.calls.single.scope.scope, LibraryScope.custom(const {blakeId}));
      expect(harness.executor.calls.single.scope.ownerIds, {blakeId});

      await harness.prefs.setGlobal(LibraryScope.custom(const {alexId}));
      await pumpEventQueue();
      expect(harness.executor.calls, hasLength(1), reason: 'nothing changed for this collection');

      await harness.container
          .read(smartCollectionResultsProvider(fixed.id).notifier)
          .run(fixed.query, keepShowing: true);
      expect(harness.executor.calls.last.scope.scope, LibraryScope.custom(const {blakeId}));
      expect(harness.executor.calls.last.scope.ownerIds, {blakeId});
      expect(harness.state.byId(fixed.id)!.libraries, CollectionLibraries.fixed(LibraryScope.custom(const {blakeId})));
    });

    test('"always all libraries" stays all libraries when the app shows fewer', () async {
      await harness.prefs.setGlobal(LibraryScope.custom(const {alexId}));
      final everything = await create('Everything', libraries: const CollectionLibraries.fixed(LibraryScope.all()));

      await harness.open(everything.id);

      expect(harness.executor.calls.single.scope.scope, const LibraryScope.all());
      expect(harness.executor.calls.single.scope.ownerIds, {ownerId, alexId, blakeId});
    });

    test('the app-wide choice stored from an earlier launch is used on the first run', () async {
      await harness.scopeStore.write(ownerKey, LibraryPreferences(global: LibraryScope.custom(const {blakeId})));
      final following = await create('Following');

      await harness.open(following.id);

      expect(harness.executor.calls.last.scope.ownerIds, {blakeId});
      expect(
        harness.executor.calls.every((call) => call.scope.ownerIds.length == 1),
        isTrue,
        reason: 'the default is never searched while the stored choice is being read',
      );
    });

    test('a partner who stops sharing leaves fixed libraries smaller, never replaced', () async {
      final fixed = await create(
        'Fixed',
        libraries: CollectionLibraries.fixed(LibraryScope.custom(const {alexId, blakeId})),
      );
      await harness.open(fixed.id);
      expect(harness.executor.calls.single.scope.ownerIds, {alexId, blakeId});

      // Alex revokes the share.
      harness.directory.replace(
        LibraryDirectory(ownUserId: ownerId, partners: [partnerLibrary(blakeId, 'Blake Partner')]),
      );
      await pumpEventQueue();

      expect(harness.executor.calls, hasLength(2), reason: 'results of a revoked library must not stay on screen');
      final after = harness.executor.calls.last.scope;
      expect(after.ownerIds, {blakeId});
      expect(after.removedOwnerIds, {alexId});
      expect(after.ownerIds.difference({alexId, blakeId}), isEmpty, reason: 'nothing was added in its place');
      expect(after.includesOwn, isFalse, reason: 'the user\'s own library does not step in');
      expect(
        harness.state.byId(fixed.id)!.libraries,
        CollectionLibraries.fixed(LibraryScope.custom(const {alexId, blakeId})),
        reason: 'the definition itself is not rewritten',
      );
    });

    test('when every fixed library is gone nothing is searched at all', () async {
      final fixed = await create('Fixed', libraries: CollectionLibraries.fixed(LibraryScope.custom(const {alexId})));
      await harness.open(fixed.id);
      expect(harness.executor.calls, hasLength(1));
      await harness.notifier.recordRefresh(fixed.id, cacheOf(12));

      harness.directory.replace(
        LibraryDirectory(ownUserId: ownerId, partners: [partnerLibrary(blakeId, 'Blake Partner')]),
      );
      await pumpEventQueue();

      expect(harness.executor.calls, hasLength(1), reason: 'no request is made for libraries that are gone');
      final results = harness.results(fixed.id);
      expect(results.status.problem, ScopeProblem.nothingSelected);
      expect(results.assets, isEmpty);
      expect(harness.state.byId(fixed.id)!.cache, cacheOf(12), reason: 'a run that could not search records nothing');
    });

    test('a partner change that does not touch a fixed collection does not restart it', () async {
      final fixed = await create('Fixed', libraries: CollectionLibraries.fixed(LibraryScope.custom(const {ownerId})));
      await harness.open(fixed.id);

      harness.directory.replace(standardDirectory());
      await pumpEventQueue();

      expect(harness.executor.calls, hasLength(1));
    });
  });
}
