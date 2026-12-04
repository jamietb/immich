import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_store.dart';
import 'package:path/path.dart' as p;

import 'helpers.dart';

void main() {
  late Directory directory;
  final now = DateTime.utc(2026, 12, 4, 11, 30);

  FileSmartCollectionStore newStore() => FileSmartCollectionStore(() async => directory, now: () => now);
  File storeFile() => File(p.join(directory.path, 'skylab', FileSmartCollectionStore.fileName));
  List<String> filesKept() =>
      Directory(p.join(directory.path, 'skylab')).listSync().map((entry) => p.basename(entry.path)).toList()..sort();

  Future<void> writeRaw(Object? document) async {
    await storeFile().parent.create(recursive: true);
    await storeFile().writeAsString(document is String ? document : jsonEncode(document));
  }

  Map<String, Object?> onDisk() => jsonDecode(storeFile().readAsStringSync()) as Map<String, Object?>;
  Map<Object?, Object?> accountsOnDisk() => onDisk()['accounts']! as Map;

  setUp(() async => directory = await Directory.systemTemp.createTemp('skylab_collections_test'));
  tearDown(() async => directory.delete(recursive: true));

  final receipts = collection(id: 'c-1', name: 'Receipts', cache: cacheOf(12));
  final holidays = collection(id: 'c-2', name: 'Holidays', query: richQuery(), pinned: true);
  final pets = collection(id: 'c-3', name: 'Pets');

  group('file store', () {
    test('nothing stored reads as an empty list without a problem', () async {
      final stored = await newStore().read(ownerKey);

      expect(stored.collections, isEmpty);
      expect(stored.problem, isNull);
      expect(stored.skipped, 0);
      expect(stored.canSave, isTrue);
      expect(storeFile().existsSync(), isFalse, reason: 'reading creates no file');
    });

    test('collections survive a restart, in the order they were saved', () async {
      await newStore().write(ownerKey, [pets, receipts, holidays]);

      final stored = await newStore().read(ownerKey);

      expect(stored.collections, [pets, receipts, holidays]);
      expect(stored.problem, isNull);
      expect(stored.collections[1].cache, cacheOf(12), reason: 'the cache is kept with the collection');
    });

    test('the file is versioned and lives in the skylab folder', () async {
      await newStore().write(ownerKey, [receipts]);

      expect(onDisk()['version'], 1);
      expect(accountsOnDisk().keys, [ownerKey]);
      expect(filesKept(), ['smart_collections.json'], reason: 'no temporary file is left behind');
    });

    test('accounts are kept apart and every write preserves the others', () async {
      final store = newStore();
      await store.write(ownerKey, [receipts]);
      await store.write(otherKey, [holidays, pets]);
      await store.write(ownerKey, [receipts, pets]);

      expect((await store.read(ownerKey)).collections, [receipts, pets]);
      expect((await store.read(otherKey)).collections, [holidays, pets]);
      expect((await newStore().read(accountKeyOf('nobody'))).collections, isEmpty);
    });

    test('data of another account that this app cannot read is written back untouched', () async {
      final foreign = {
        'collections': [
          {'future': 'shape'},
        ],
        'somethingElse': 7,
      };
      await writeRaw({
        'version': 1,
        'accounts': {otherKey: foreign},
      });

      await newStore().write(ownerKey, [receipts]);

      expect(accountsOnDisk()[otherKey], foreign);
      expect((await newStore().read(ownerKey)).collections, [receipts]);
    });

    test('writes that overlap are applied in order', () async {
      final store = newStore();
      await Future.wait([
        store.write(ownerKey, [receipts]),
        store.write(otherKey, [holidays]),
        store.write(ownerKey, [receipts, pets]),
      ]);

      expect((await store.read(ownerKey)).collections, [receipts, pets]);
      expect((await store.read(otherKey)).collections, [holidays]);
    });

    test('a write that fails half-way leaves the previous file whole', () async {
      final store = newStore();
      await store.write(ownerKey, [receipts]);
      // The temporary file cannot be created while a folder has its name.
      final blocker = Directory('${storeFile().path}.tmp');
      await blocker.create();

      await expectLater(store.write(ownerKey, [receipts, pets]), throwsA(isA<FileSystemException>()));

      expect((await newStore().read(ownerKey)).collections, [receipts]);
      await blocker.delete();
      await store.write(ownerKey, [receipts, pets]);
      expect((await newStore().read(ownerKey)).collections, [receipts, pets]);
    });

    group('a damaged file', () {
      for (final MapEntry(key: what, value: content) in <String, String>{
        'that is not JSON': '{"version": 1, "accounts": {',
        'that is empty': '',
        'that holds a list': '[1, 2, 3]',
        'without a version': '{"accounts": {}}',
        'with a version that is not a number': '{"version": "1", "accounts": {}}',
        'with version zero': '{"version": 0, "accounts": {}}',
        'whose accounts are not an object': '{"version": 1, "accounts": []}',
      }.entries) {
        test('$what is kept aside and a fresh list is started', () async {
          await writeRaw(content);

          final stored = await newStore().read(ownerKey);

          expect(stored.collections, isEmpty);
          expect(stored.problem, SmartCollectionStoreProblem.damaged);
          expect(stored.canSave, isTrue);
          expect(filesKept(), ['smart_collections.json.corrupt-20261204T113000Z']);
          expect(
            File(p.join(directory.path, 'skylab', filesKept().single)).readAsStringSync(),
            content,
            reason: 'the damaged content is kept exactly',
          );

          await newStore().write(ownerKey, [receipts]);
          expect((await newStore().read(ownerKey)).collections, [receipts]);
          expect((await newStore().read(ownerKey)).problem, isNull, reason: 'the damage is reported once');
          expect(filesKept(), ['smart_collections.json', 'smart_collections.json.corrupt-20261204T113000Z']);
        });
      }

      test('is also kept aside when the first thing that happens is a write', () async {
        await writeRaw('not json at all');

        await newStore().write(ownerKey, [receipts]);

        expect(filesKept(), ['smart_collections.json', 'smart_collections.json.corrupt-20261204T113000Z']);
        expect((await newStore().read(ownerKey)).collections, [receipts]);
      });

      test('never replaces an earlier damaged file', () async {
        await writeRaw('first damage');
        await newStore().read(ownerKey);
        await writeRaw('second damage');
        await newStore().read(ownerKey);

        expect(filesKept(), [
          'smart_collections.json.corrupt-20261204T113000Z',
          'smart_collections.json.corrupt-20261204T113000Z-2',
        ]);
      });

      test('in one account only keeps a copy and leaves the other accounts in place', () async {
        await writeRaw({
          'version': 1,
          'accounts': {
            ownerKey: {'collections': 'not a list'},
            otherKey: {
              'collections': [holidays.toJson()],
            },
          },
        });

        final stored = await newStore().read(ownerKey);

        expect(stored.collections, isEmpty);
        expect(stored.problem, SmartCollectionStoreProblem.damaged);
        expect(filesKept(), ['smart_collections.json', 'smart_collections.json.corrupt-20261204T113000Z']);
        expect((await newStore().read(otherKey)).collections, [holidays]);
        expect((await newStore().read(ownerKey)).problem, isNull, reason: 'the damage is reported once');

        await newStore().write(ownerKey, [receipts]);
        expect((await newStore().read(ownerKey)).collections, [receipts]);
        expect((await newStore().read(otherKey)).collections, [holidays]);
      });
    });

    group('a file from a newer version of the app', () {
      final newer = jsonEncode({
        'version': 2,
        'accounts': {
          ownerKey: {
            'collections': [
              {'id': 'c-9', 'title': 'A shape this app does not know'},
            ],
          },
        },
      });

      test('is reported as unreadable and left untouched', () async {
        await writeRaw(newer);

        final stored = await newStore().read(ownerKey);

        expect(stored.collections, isEmpty);
        expect(stored.problem, SmartCollectionStoreProblem.newerVersion);
        expect(stored.canSave, isFalse);
        expect(storeFile().readAsStringSync(), newer);
        expect(filesKept(), ['smart_collections.json'], reason: 'it is not treated as damaged');
      });

      test('is never overwritten', () async {
        await writeRaw(newer);

        await expectLater(
          newStore().write(ownerKey, [receipts]),
          throwsA(
            isA<SmartCollectionStoreException>().having(
              (error) => error.problem,
              'problem',
              SmartCollectionStoreProblem.newerVersion,
            ),
          ),
        );

        expect(storeFile().readAsStringSync(), newer);
        expect(filesKept(), ['smart_collections.json']);
      });
    });

    group('one invalid collection', () {
      Future<void> writeWithBadEntry() => writeRaw({
        'version': 1,
        'accounts': {
          ownerKey: {
            'collections': [
              receipts.toJson(),
              {'id': 'c-broken', 'name': '', 'query': 'nonsense'},
              pets.toJson(),
            ],
          },
        },
      });

      test('is skipped and counted, and the rest is read', () async {
        await writeWithBadEntry();

        final stored = await newStore().read(ownerKey);

        expect(stored.collections, [receipts, pets]);
        expect(stored.skipped, 1);
        expect(stored.problem, isNull);
        expect(stored.canSave, isTrue);
      });

      test('is carried along by later writes instead of being thrown away', () async {
        await writeWithBadEntry();
        final store = newStore();

        await store.write(ownerKey, [pets, receipts, holidays]);

        final account = accountsOnDisk()[ownerKey]! as Map;
        expect(account['unreadable'], [
          {'id': 'c-broken', 'name': '', 'query': 'nonsense'},
        ]);
        final stored = await newStore().read(ownerKey);
        expect(stored.collections, [pets, receipts, holidays]);
        expect(stored.skipped, 1);
      });

      test('comes back once it can be read', () async {
        await writeRaw({
          'version': 1,
          'accounts': {
            ownerKey: {
              'collections': [receipts.toJson()],
              'unreadable': [holidays.toJson(), 'still nonsense'],
            },
          },
        });

        final stored = await newStore().read(ownerKey);

        expect(stored.collections, [receipts, holidays]);
        expect(stored.skipped, 1);
      });

      test('a repeated ID counts as invalid: the first one wins', () async {
        await writeRaw({
          'version': 1,
          'accounts': {
            ownerKey: {
              'collections': [receipts.toJson(), receipts.copyWith(name: 'Impostor').toJson()],
            },
          },
        });

        final stored = await newStore().read(ownerKey);

        expect(stored.collections, [receipts]);
        expect(stored.skipped, 1);
      });
    });

    test('an account whose entry has no collections reads as empty', () async {
      await writeRaw({
        'version': 1,
        'accounts': {ownerKey: <String, Object?>{}},
      });

      final stored = await newStore().read(ownerKey);

      expect(stored.collections, isEmpty);
      expect(stored.problem, isNull);
    });
  });

  group('memory store', () {
    test('keeps accounts apart and returns what was written', () async {
      final store = MemorySmartCollectionStore();
      await store.write(ownerKey, [receipts, pets]);
      await store.write(otherKey, [holidays]);

      expect((await store.read(ownerKey)).collections, [receipts, pets]);
      expect((await store.read(otherKey)).collections, [holidays]);
      expect((await store.read(accountKeyOf('nobody'))).collections, isEmpty);
    });

    test('is not changed by later changes to the list it was given', () async {
      final store = MemorySmartCollectionStore();
      final list = <SmartCollection>[receipts];
      await store.write(ownerKey, list);
      list.add(pets);

      expect((await store.read(ownerKey)).collections, [receipts]);
    });
  });
}
