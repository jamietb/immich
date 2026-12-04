import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope_store.dart';

import 'helpers.dart';

void main() {
  late Directory directory;

  setUp(() async => directory = await Directory.systemTemp.createTemp('skylab_scope_store_test'));
  tearDown(() async => directory.delete(recursive: true));

  FileLibraryScopeStore newStore() => FileLibraryScopeStore(() async => directory);

  File storeFile() => File('${directory.path}/skylab/library_scope.json');

  Future<void> writeRawFile(String content) async {
    await Directory('${directory.path}/skylab').create(recursive: true);
    await storeFile().writeAsString(content);
  }

  Future<Map<String, Object?>> readRawFile() async =>
      (jsonDecode(await storeFile().readAsString()) as Map).cast<String, Object?>();

  final ownerOnHome = libraryScopeAccountKey(serverUrl: 'https://home.example', userId: ownerId);
  final alexOnHome = libraryScopeAccountKey(serverUrl: 'https://home.example', userId: alexId);
  final ownerOnWork = libraryScopeAccountKey(serverUrl: 'https://work.example', userId: ownerId);

  final everything = LibraryPreferences(
    global: LibraryScope.custom(const {ownerId, caseyId}),
    searchOverride: LibraryScope.custom(const {alexId, blakeId}),
    ownerBadges: false,
  );

  test('nothing is stored on first use', () async {
    expect(await newStore().read(ownerOnHome), isNull);
  });

  test('every part of the choice survives an app restart', () async {
    await newStore().write(ownerOnHome, everything);

    final restored = await newStore().read(ownerOnHome);
    expect(restored, everything);
    expect(restored!.global, LibraryScope.custom(const {ownerId, caseyId}));
    expect(restored.searchOverride, LibraryScope.custom(const {alexId, blakeId}));
    expect(restored.ownerBadges, isFalse);
  });

  test('"search follows the app" survives a restart as such', () async {
    await newStore().write(ownerOnHome, const LibraryPreferences(global: LibraryScope.allPartners()));

    final restored = await newStore().read(ownerOnHome);
    expect(restored!.searchOverride, isNull);
    expect(restored.search, const LibraryScope.allPartners());
  });

  test('each server and account has its own choice', () async {
    final store = newStore();

    await store.write(ownerOnHome, LibraryPreferences(global: LibraryScope.custom(const {alexId})));
    await store.write(alexOnHome, const LibraryPreferences(searchOverride: LibraryScope.allPartners()));

    expect(await store.read(ownerOnHome), LibraryPreferences(global: LibraryScope.custom(const {alexId})));
    expect(await store.read(alexOnHome), const LibraryPreferences(searchOverride: LibraryScope.allPartners()));
    expect(await store.read(ownerOnWork), isNull, reason: 'a different server starts from the default');
  });

  test('the latest choice replaces the earlier one', () async {
    final store = newStore();
    await store.write(ownerOnHome, everything);
    await store.write(ownerOnHome, const LibraryPreferences());

    expect(await newStore().read(ownerOnHome), const LibraryPreferences());
  });

  test('concurrent writes do not lose each other', () async {
    final store = newStore();
    final keys = [
      for (var i = 0; i < 10; i++) libraryScopeAccountKey(serverUrl: 'https://s$i.example', userId: ownerId),
    ];

    await Future.wait([
      for (final (index, key) in keys.indexed)
        store.write(key, LibraryPreferences(global: LibraryScope.custom({alexId, 'owner-$index'}))),
    ]);

    for (final (index, key) in keys.indexed) {
      expect(await store.read(key), LibraryPreferences(global: LibraryScope.custom({alexId, 'owner-$index'})));
    }
  });

  test('a read that is asked for during a write sees the written value', () async {
    final store = newStore();
    final write = store.write(ownerOnHome, everything);
    final read = store.read(ownerOnHome);

    expect(await read, everything);
    await write;
  });

  test('a damaged file reads as nothing stored and can be written again', () async {
    await writeRawFile('{not json');
    final store = newStore();

    expect(await store.read(ownerOnHome), isNull);
    await store.write(ownerOnHome, const LibraryPreferences(global: LibraryScope.allPartners()));
    expect(await store.read(ownerOnHome), const LibraryPreferences(global: LibraryScope.allPartners()));
  });

  test('a file of the wrong shape reads as nothing stored', () async {
    for (final content in ['[]', '"text"', '{"version": 2}', '{"version": 2, "accounts": []}', '']) {
      await writeRawFile(content);
      expect(await newStore().read(ownerOnHome), isNull, reason: content);
    }
  });

  test('one damaged account does not take the others with it', () async {
    await writeRawFile(
      jsonEncode({
        'version': 2,
        'accounts': {
          ownerOnHome: {
            'global': {'mode': 'nonsense'},
          },
          alexOnHome: everything.toJson(),
        },
      }),
    );

    expect(await newStore().read(ownerOnHome), isNull);
    expect(await newStore().read(alexOnHome), everything);
  });

  test('the file is version 2: preferences per account key, and nothing else', () async {
    await newStore().write(ownerOnHome, everything);

    final file = await readRawFile();
    expect(file.keys, unorderedEquals(['version', 'accounts']));
    expect(file['version'], 2);
    expect(file['accounts'], {
      ownerOnHome: {
        'global': {
          'mode': 'custom',
          'ownerIds': [ownerId, caseyId],
        },
        'search': {
          'mode': 'custom',
          'ownerIds': [alexId, blakeId],
        },
        'ownerBadges': false,
      },
    });
  });

  test('no temporary file is left behind', () async {
    final store = newStore();
    await store.write(ownerOnHome, everything);
    await store.write(alexOnHome, const LibraryPreferences());

    final names = Directory('${directory.path}/skylab').listSync().map((entry) => entry.uri.pathSegments.last);
    expect(names, ['library_scope.json']);
  });

  group('a file written by release 001 (version 1: a bare search scope per account)', () {
    // Exactly the text release 001 wrote.
    final version1 =
        '{"version":1,"accounts":{'
        '"$ownerOnHome":{"mode":"custom","ownerIds":["$alexId","$blakeId"]},'
        '"$alexOnHome":{"mode":"allPartners"},'
        '"$ownerOnWork":{"mode":"all"}}}';

    setUp(() => writeRawFile(version1));

    test('each account\'s scope is read as its search choice; the rest of the app is not limited', () async {
      final store = newStore();

      final owner = await store.read(ownerOnHome);
      expect(owner!.global, const LibraryScope.all());
      expect(owner.searchOverride, LibraryScope.custom(const {alexId, blakeId}));
      expect(owner.ownerBadges, isTrue);

      final alex = await store.read(alexOnHome);
      expect(alex!.global, const LibraryScope.all());
      expect(alex.searchOverride, const LibraryScope.allPartners());

      expect(await store.read(ownerOnWork), const LibraryPreferences(), reason: '"all" was the default: no override');
    });

    test('reading alone does not rewrite the file', () async {
      await newStore().read(ownerOnHome);

      expect(await storeFile().readAsString(), version1);
    });

    test('after a save the file is version 2 and every account still has its choice', () async {
      final store = newStore();
      final migrated = (await store.read(ownerOnHome))!;

      // The first change the new release makes for this account.
      await store.write(ownerOnHome, migrated.copyWith(global: LibraryScope.custom(const {ownerId})));

      final file = await readRawFile();
      expect(file['version'], 2);
      final accounts = (file['accounts']! as Map).cast<String, Object?>();
      expect(accounts.keys, unorderedEquals([ownerOnHome, alexOnHome, ownerOnWork]), reason: 'no account was dropped');
      expect(accounts[ownerOnHome], {
        'global': {
          'mode': 'custom',
          'ownerIds': [ownerId],
        },
        'search': {
          'mode': 'custom',
          'ownerIds': [alexId, blakeId],
        },
      });

      // A fresh start of the app reads the same choices for everybody.
      final restarted = newStore();
      expect(
        await restarted.read(ownerOnHome),
        LibraryPreferences(
          global: LibraryScope.custom(const {ownerId}),
          searchOverride: LibraryScope.custom(const {alexId, blakeId}),
        ),
      );
      expect(await restarted.read(alexOnHome), const LibraryPreferences(searchOverride: LibraryScope.allPartners()));
      expect(await restarted.read(ownerOnWork), const LibraryPreferences());
    });

    test('saving the migrated choice unchanged keeps the search libraries', () async {
      final store = newStore();
      await store.write(ownerOnHome, (await store.read(ownerOnHome))!);

      expect((await newStore().read(ownerOnHome))!.search, LibraryScope.custom(const {alexId, blakeId}));
      expect((await newStore().read(ownerOnHome))!.global, const LibraryScope.all());
    });

    test('a damaged version-1 entry reads as nothing stored, the others still migrate', () async {
      await writeRawFile(
        jsonEncode({
          'version': 1,
          'accounts': {
            ownerOnHome: {'mode': 'custom', 'ownerIds': 'not-a-list'},
            alexOnHome: {
              'mode': 'custom',
              'ownerIds': [blakeId],
            },
          },
        }),
      );

      expect(await newStore().read(ownerOnHome), isNull);
      expect((await newStore().read(alexOnHome))!.searchOverride, LibraryScope.custom(const {blakeId}));
    });
  });

  test('the memory store keeps each account apart', () async {
    final store = MemoryLibraryScopeStore();
    expect(await store.read(ownerOnHome), isNull);

    await store.write(ownerOnHome, everything);
    await store.write(alexOnHome, const LibraryPreferences());

    expect(await store.read(ownerOnHome), everything);
    expect(await store.read(alexOnHome), const LibraryPreferences());
    expect(await store.read(ownerOnWork), isNull);
  });

  test('the account key ignores case and trailing slashes in the server URL', () {
    expect(
      libraryScopeAccountKey(serverUrl: 'https://Home.Example/', userId: ownerId),
      libraryScopeAccountKey(serverUrl: 'https://home.example', userId: ownerId),
    );
    expect(
      libraryScopeAccountKey(serverUrl: '  https://home.example//  ', userId: ownerId),
      libraryScopeAccountKey(serverUrl: 'https://home.example', userId: ownerId),
    );
    expect(
      libraryScopeAccountKey(serverUrl: 'https://home.example', userId: ownerId),
      isNot(libraryScopeAccountKey(serverUrl: 'https://home.example', userId: alexId)),
    );
    expect(
      libraryScopeAccountKey(serverUrl: 'https://home.example', userId: ownerId),
      isNot(libraryScopeAccountKey(serverUrl: 'https://work.example', userId: ownerId)),
    );
    expect(libraryScopeAccountKey(serverUrl: null, userId: ownerId), '|$ownerId');
  });
}
