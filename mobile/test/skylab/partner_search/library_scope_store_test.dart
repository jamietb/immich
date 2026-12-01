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

  final ownerOnHome = libraryScopeAccountKey(serverUrl: 'https://home.example', userId: ownerId);

  test('nothing is stored on first use', () async {
    expect(await newStore().read(ownerOnHome), isNull);
  });

  test('a choice survives an app restart', () async {
    await newStore().write(ownerOnHome, LibraryScope.custom(const {alexId, blakeId}));

    expect(await newStore().read(ownerOnHome), LibraryScope.custom(const {alexId, blakeId}));
  });

  test('each server and account has its own choice', () async {
    final otherAccount = libraryScopeAccountKey(serverUrl: 'https://home.example', userId: alexId);
    final otherServer = libraryScopeAccountKey(serverUrl: 'https://work.example', userId: ownerId);
    final store = newStore();

    await store.write(ownerOnHome, LibraryScope.custom(const {alexId}));
    await store.write(otherAccount, const LibraryScope.allPartners());

    expect(await store.read(ownerOnHome), LibraryScope.custom(const {alexId}));
    expect(await store.read(otherAccount), const LibraryScope.allPartners());
    expect(await store.read(otherServer), isNull, reason: 'a different server starts from the default');
  });

  test('the latest choice replaces the earlier one', () async {
    final store = newStore();
    await store.write(ownerOnHome, LibraryScope.custom(const {alexId}));
    await store.write(ownerOnHome, const LibraryScope.all());

    expect(await newStore().read(ownerOnHome), const LibraryScope.all());
  });

  test('concurrent writes do not lose each other', () async {
    final store = newStore();
    final keys = [
      for (var i = 0; i < 10; i++) libraryScopeAccountKey(serverUrl: 'https://s$i.example', userId: ownerId),
    ];

    await Future.wait([
      for (final key in keys) store.write(key, LibraryScope.custom(const {alexId})),
    ]);

    for (final key in keys) {
      expect(await store.read(key), LibraryScope.custom(const {alexId}));
    }
  });

  test('a damaged file reads as nothing stored and can be written again', () async {
    await Directory('${directory.path}/skylab').create(recursive: true);
    await File('${directory.path}/skylab/library_scope.json').writeAsString('{not json');
    final store = newStore();

    expect(await store.read(ownerOnHome), isNull);
    await store.write(ownerOnHome, const LibraryScope.allPartners());
    expect(await store.read(ownerOnHome), const LibraryScope.allPartners());
  });

  test('the account key ignores case and trailing slashes in the server URL', () {
    expect(
      libraryScopeAccountKey(serverUrl: 'https://Home.Example/', userId: ownerId),
      libraryScopeAccountKey(serverUrl: 'https://home.example', userId: ownerId),
    );
    expect(
      libraryScopeAccountKey(serverUrl: 'https://home.example', userId: ownerId),
      isNot(libraryScopeAccountKey(serverUrl: 'https://home.example', userId: alexId)),
    );
  });
}
