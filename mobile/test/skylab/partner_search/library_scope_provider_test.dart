import 'dart:async';

import 'package:fake_async/fake_async.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/constants/enums.dart';
import 'package:immich_mobile/domain/models/user.model.dart';
import 'package:immich_mobile/providers/infrastructure/user.provider.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope_store.dart';
import 'package:mocktail/mocktail.dart';

import '../../service.mocks.dart';
import 'helpers.dart';

const homeServer = 'https://home.example';

UserDto userDto(String id, String name) =>
    UserDto(id: id, email: '$name@skylab.test', name: name, profileChangedAt: DateTime.utc(2026, 1, 1));

Partner partner(String id, String name, {bool inTimeline = true}) => Partner(
  id: id,
  name: name,
  email: '$name@skylab.test',
  profileChangedAt: DateTime.utc(2026, 1, 1),
  hasProfileImage: false,
  inTimeline: inTimeline,
);

/// A store whose reads can be held back and whose reads and writes can be made to fail.
class ControlledStore implements LibraryScopeStore {
  final MemoryLibraryScopeStore inner = MemoryLibraryScopeStore();

  /// Reads of these account keys wait until the completer is completed.
  final Map<String, Completer<void>> readGates = {};
  bool failReads = false;
  bool failWrites = false;
  final List<String> reads = [];
  final List<(String, LibraryPreferences)> writes = [];

  @override
  Future<LibraryPreferences?> read(String accountKey) async {
    reads.add(accountKey);
    await readGates[accountKey]?.future;
    if (failReads) {
      throw const FileSystemExceptionLike('cannot read');
    }
    return inner.read(accountKey);
  }

  @override
  Future<void> write(String accountKey, LibraryPreferences preferences) async {
    writes.add((accountKey, preferences));
    if (failWrites) {
      throw const FileSystemExceptionLike('disk full');
    }
    await inner.write(accountKey, preferences);
  }
}

class FileSystemExceptionLike implements Exception {
  final String message;

  const FileSystemExceptionLike(this.message);
}

/// The resolver the rest of the app uses for the app-wide choice.
final globalResolverProvider = Provider<ScopeResolver>((ref) => skylabScopeResolver(ref, (prefs) => prefs.global));

/// A signed-in account with a controllable partner list, server answer and store.
class Harness {
  final MockUserService userService = MockUserService();
  final MockPartnerService partnerService = MockPartnerService();
  final StreamController<UserDto?> users = StreamController<UserDto?>.broadcast();
  final StreamController<Iterable<Partner>> partners = StreamController<Iterable<Partner>>.broadcast();
  final LibraryScopeStore store;

  /// What `GET /partners?direction=shared-with` answers. Null makes the request fail.
  List<PartnerLibrary>? serverPartners;

  /// When set, the partner request waits for it.
  Completer<void>? serverGate;
  int serverRequests = 0;

  late final ProviderContainer container;
  bool _disposed = false;

  Harness({LibraryScopeStore? store, String serverUrl = homeServer, UserDto? user, bool signedIn = true})
    : store = store ?? MemoryLibraryScopeStore() {
    registerFallbackValue(PartnerDirection.sharedBy);
    when(() => userService.tryGetMyUser()).thenReturn(signedIn ? (user ?? userDto(ownerId, 'Olivia Owner')) : null);
    when(() => userService.watchMyUser()).thenAnswer((_) => users.stream);
    when(() => partnerService.search(any(), any())).thenAnswer((_) => partners.stream);

    container = ProviderContainer(
      overrides: [
        userServiceProvider.overrideWithValue(userService),
        currentUserProvider.overrideWith((ref) => CurrentUserProvider(userService)),
        partnerServiceProvider.overrideWithValue(partnerService),
        skylabLibraryScopeStoreProvider.overrideWithValue(this.store),
        skylabServerUrlProvider.overrideWithValue(serverUrl),
        skylabIncomingPartnerFetcherProvider.overrideWithValue(() async {
          serverRequests++;
          await serverGate?.future;
          final answer = serverPartners;
          if (answer == null) {
            throw Exception('offline');
          }
          return answer;
        }),
      ],
    );
    // Keep the providers alive like the screens do.
    container.listen(skylabResolvedScopeProvider, (_, _) {});
    container.listen(skylabGlobalScopeProvider, (_, _) {});
    container.listen(skylabLibraryPrefsProvider, (_, _) {});
  }

  LibraryPrefsNotifier get notifier => container.read(skylabLibraryPrefsProvider.notifier);
  LibraryPrefsState get state => container.read(skylabLibraryPrefsProvider);
  LibraryPreferences get prefs => state.prefs;

  /// What the search screen uses.
  ResolvedLibraryScope get searchScope => container.read(skylabResolvedScopeProvider);

  /// What the rest of the app uses.
  ResolvedLibraryScope get appScope => container.read(skylabGlobalScopeProvider);
  ScopeResolver get searchResolver => container.read(skylabSearchScopeResolverProvider);
  ScopeResolver get appResolver => container.read(globalResolverProvider);

  /// What the app's database holds, which the sync keeps current. On its own it never removes a
  /// library from a stored choice: see [shareEnded].
  Future<void> emitPartners(Iterable<Partner> list) async {
    partners.add(list);
    await pumpEventQueue();
  }

  /// A share ended and [remaining] are the partners left: the sync brings that to the database
  /// and the server, asked whether it is true, says the same.
  Future<void> shareEnded(Iterable<Partner> remaining) async {
    serverPartners = [
      for (final partner in remaining) partnerLibrary(partner.id, partner.name, inTimeline: partner.inTimeline),
    ];
    await emitPartners(remaining);
  }

  Future<void> signIn(UserDto user) async {
    users.add(user);
    await pumpEventQueue();
  }

  Future<void> dispose() async {
    if (_disposed) {
      return;
    }
    _disposed = true;
    container.dispose();
    await users.close();
    await partners.close();
  }
}

void main() {
  late Harness harness;

  final ownerKey = libraryScopeAccountKey(serverUrl: homeServer, userId: ownerId);
  final blakeKey = libraryScopeAccountKey(serverUrl: homeServer, userId: blakeId);
  final onlyAlex = LibraryScope.custom(const {alexId});
  final onlyBlake = LibraryScope.custom(const {blakeId});
  final onlyOwn = LibraryScope.custom(const {ownerId});

  tearDown(() async => harness.dispose());

  group('remembering the choices', () {
    test('first use shows and searches all libraries, exactly like upstream', () async {
      harness = Harness();
      await harness.notifier.ready;

      expect(harness.state.loaded, isTrue);
      expect(harness.prefs, const LibraryPreferences());
      expect(harness.appScope.owners.isUnrestricted, isTrue);
      expect(harness.searchScope.owners.isUnrestricted, isTrue);
      expect(harness.container.read(skylabSearchOverridesGlobalProvider), isFalse);
      expect(harness.container.read(skylabOwnerBadgesProvider), isTrue);
    });

    test('every choice is restored after an app restart', () async {
      final store = MemoryLibraryScopeStore();
      harness = Harness(store: store);
      await harness.notifier.ready;
      await harness.notifier.setGlobal(onlyOwn);
      await harness.notifier.setSearchOverride(onlyAlex);
      await harness.notifier.setOwnerBadges(false);
      await harness.dispose();

      harness = Harness(store: store);
      await harness.notifier.ready;

      expect(harness.prefs, LibraryPreferences(global: onlyOwn, searchOverride: onlyAlex, ownerBadges: false));
      expect(harness.appScope.ownerIds, {ownerId});
      expect(harness.searchScope.ownerIds, {alexId});
      expect(harness.container.read(skylabOwnerBadgesProvider), isFalse);
    });

    test('every change is saved at once', () async {
      final store = MemoryLibraryScopeStore();
      harness = Harness(store: store);
      await harness.notifier.ready;

      await harness.notifier.setGlobal(onlyOwn);
      expect(await store.read(ownerKey), LibraryPreferences(global: onlyOwn));

      await harness.notifier.setSearchOverride(onlyAlex);
      expect(await store.read(ownerKey), LibraryPreferences(global: onlyOwn, searchOverride: onlyAlex));

      await harness.notifier.setOwnerBadges(false);
      expect(
        await store.read(ownerKey),
        LibraryPreferences(global: onlyOwn, searchOverride: onlyAlex, ownerBadges: false),
      );

      await harness.notifier.setSearchOverride(null);
      expect(await store.read(ownerKey), LibraryPreferences(global: onlyOwn, ownerBadges: false));
    });

    test('what release 001 stored becomes the search choice and leaves the app unrestricted', () async {
      final store = MemoryLibraryScopeStore();
      // What the store hands back for a version-1 entry.
      await store.write(
        ownerKey,
        LibraryPreferences.fromJson({
          'mode': 'custom',
          'ownerIds': [alexId],
        })!,
      );
      harness = Harness(store: store);
      await harness.emitPartners([partner(alexId, 'Alex Partner')]);
      await harness.notifier.ready;

      expect(harness.appScope.isRestricted, isFalse);
      expect(harness.searchScope.ownerIds, {alexId});
      expect(harness.container.read(skylabSearchOverridesGlobalProvider), isTrue);
    });

    test('each account and each server keeps its own choices', () async {
      final store = MemoryLibraryScopeStore();
      harness = Harness(store: store);
      await harness.notifier.ready;
      await harness.notifier.setGlobal(onlyAlex);
      await harness.notifier.setOwnerBadges(false);

      // Another account signs in on the same server.
      await harness.signIn(userDto(blakeId, 'Blake Partner'));
      await harness.notifier.ready;
      expect(harness.prefs, const LibraryPreferences(), reason: 'a new account starts from the default');
      expect(harness.appScope.ownUserId, blakeId);
      await harness.notifier.setSearchOverride(const LibraryScope.allPartners());

      // The first account signs back in.
      await harness.signIn(userDto(ownerId, 'Olivia Owner'));
      await harness.notifier.ready;
      expect(harness.prefs, LibraryPreferences(global: onlyAlex, ownerBadges: false));
      expect(
        await store.read(blakeKey),
        const LibraryPreferences(searchOverride: LibraryScope.allPartners()),
        reason: 'the other account kept its own',
      );
      await harness.dispose();

      // The same user ID on a different server does not inherit it.
      harness = Harness(store: store, serverUrl: 'https://work.example');
      await harness.notifier.ready;
      expect(harness.prefs, const LibraryPreferences());
    });

    test('a removal notice does not follow the user to another account', () async {
      harness = Harness();
      await harness.emitPartners([partner(alexId, 'Alex Partner'), partner(blakeId, 'Blake Partner')]);
      await harness.notifier.setGlobal(LibraryScope.custom(const {alexId, blakeId}));
      await harness.shareEnded([partner(blakeId, 'Blake Partner')]);
      expect(harness.state.removedLibraryNames, ['Alex Partner']);

      await harness.signIn(userDto(caseyId, 'Casey Hidden'));
      await harness.notifier.ready;

      expect(harness.state.removedLibraryNames, isEmpty);
    });

    test('signed out there is nothing to load, nothing to restrict and nothing is written', () async {
      final store = ControlledStore();
      harness = Harness(store: store, signedIn: false);

      expect(harness.container.read(skylabAccountKeyProvider), isNull);
      expect(harness.state.loaded, isTrue);
      await harness.notifier.ready;
      await harness.notifier.setGlobal(onlyAlex);

      expect(store.reads, isEmpty);
      expect(store.writes, isEmpty);
    });

    test('a store that cannot be read means the default, and the app is not held up', () async {
      final store = ControlledStore()..failReads = true;
      harness = Harness(store: store);

      await harness.notifier.ready;

      expect(harness.state.loaded, isTrue);
      expect(harness.prefs, const LibraryPreferences());
    });

    test('a store that cannot be written still applies the choice for this session', () async {
      final store = ControlledStore()..failWrites = true;
      harness = Harness(store: store);
      await harness.notifier.ready;

      await expectLater(harness.notifier.setGlobal(onlyOwn), completes);

      expect(harness.prefs.global, onlyOwn);
      expect(harness.appScope.ownerIds, {ownerId});
    });
  });

  group('until the stored choices have been read', () {
    late ControlledStore store;
    late Completer<void> gate;

    setUp(() async {
      store = ControlledStore();
      await store.inner.write(ownerKey, LibraryPreferences(global: onlyOwn, searchOverride: onlyAlex));
      gate = store.readGates[ownerKey] = Completer<void>();
    });

    test('the state says "not loaded" and `ready` waits', () async {
      harness = Harness(store: store);
      var ready = false;
      unawaited(harness.notifier.ready.then((_) => ready = true));
      await pumpEventQueue();

      expect(harness.state.loaded, isFalse);
      expect(ready, isFalse);

      gate.complete();
      await pumpEventQueue();

      expect(ready, isTrue);
      expect(harness.state.loaded, isTrue);
      expect(harness.prefs, LibraryPreferences(global: onlyOwn, searchOverride: onlyAlex));
    });

    test('a search that starts early waits and then honours the stored choice', () async {
      harness = Harness(store: store);
      await harness.emitPartners([partner(alexId, 'Alex Partner')]);
      ResolvedLibraryScope? resolved;
      unawaited(harness.searchResolver(refreshPartners: false).then((scope) => resolved = scope));
      await pumpEventQueue();

      expect(resolved, isNull, reason: 'must not run unrestricted while loading');

      gate.complete();
      await pumpEventQueue();

      expect(resolved!.owners.accepts(alexId), isTrue);
      expect(resolved!.owners.accepts(ownerId), isFalse);
      expect(resolved!.ownerIds, {alexId});
    });

    test('the app-wide resolver waits too', () async {
      harness = Harness(store: store);
      await harness.emitPartners([partner(alexId, 'Alex Partner')]);
      ResolvedLibraryScope? resolved;
      unawaited(harness.appResolver(refreshPartners: false).then((scope) => resolved = scope));
      await pumpEventQueue();
      expect(resolved, isNull);

      gate.complete();
      await pumpEventQueue();

      expect(resolved!.ownerIds, {ownerId});
    });

    test('a choice made in the meantime wins over the stored one', () async {
      harness = Harness(store: store);
      await harness.notifier.setGlobal(onlyBlake);
      expect(harness.prefs.global, onlyBlake, reason: 'the choice shows at once');
      expect(harness.state.loaded, isFalse, reason: 'the stored choices are still being read');

      // "Ready" means the stored choices have been read; the early choice is then applied on top.
      gate.complete();
      await harness.notifier.ready;
      await pumpEventQueue();

      expect(harness.prefs.global, onlyBlake);
      expect(harness.state.loaded, isTrue);
    });

    test('changing one setting in the meantime does not discard the other stored choices', () async {
      harness = Harness(store: store);

      // For example the owner-badge switch, touched before the file was read.
      await harness.notifier.setOwnerBadges(false);
      gate.complete();
      await pumpEventQueue();

      expect(harness.prefs.ownerBadges, isFalse);
      expect(harness.prefs.global, onlyOwn, reason: 'the stored restriction of the app must survive');
      expect(harness.prefs.searchOverride, onlyAlex);
      expect((await store.inner.read(ownerKey))!.global, onlyOwn);
    });

    test('a read that belongs to the previous account is ignored', () async {
      await store.inner.write(blakeKey, LibraryPreferences(global: onlyAlex));
      harness = Harness(store: store);
      await pumpEventQueue();
      expect(harness.state.loaded, isFalse);

      // Another account signs in while the first account's file is still being read.
      await harness.signIn(userDto(blakeId, 'Blake Partner'));
      await harness.notifier.ready;
      expect(harness.prefs, LibraryPreferences(global: onlyAlex));

      gate.complete();
      await pumpEventQueue();

      expect(harness.prefs, LibraryPreferences(global: onlyAlex), reason: 'the first account\'s choices arrive late');
      expect(harness.appScope.ownUserId, blakeId);
    });

    test('libraries that stopped sharing in the meantime are pruned as soon as the choices are read', () async {
      await store.inner.write(ownerKey, LibraryPreferences(global: LibraryScope.custom(const {alexId, blakeId})));
      harness = Harness(store: store);
      await harness.shareEnded([partner(blakeId, 'Blake Partner')]);
      expect(harness.state.loaded, isFalse);

      gate.complete();
      await pumpEventQueue();

      expect(harness.prefs.global, onlyBlake);
      expect(harness.appScope.ownerIds, {blakeId});
    });
  });

  group('the app-wide choice and the search screen\'s own', () {
    setUp(() async {
      harness = Harness();
      await harness.emitPartners([
        partner(alexId, 'Alex Partner'),
        partner(blakeId, 'Blake Partner'),
        partner(caseyId, 'Casey Hidden', inTimeline: false),
      ]);
      await harness.notifier.ready;
    });

    test('without an own choice the search follows the app', () async {
      await harness.notifier.setGlobal(onlyAlex);

      expect(harness.prefs.searchOverride, isNull);
      expect(harness.container.read(skylabSearchOverridesGlobalProvider), isFalse);
      expect(harness.searchScope, harness.appScope);
      expect(harness.searchScope.ownerIds, {alexId});

      await harness.notifier.setGlobal(const LibraryScope.allPartners());
      expect(harness.searchScope.ownerIds, {alexId, blakeId}, reason: 'it keeps following');
    });

    test('an own choice for search leaves the app-wide one alone', () async {
      await harness.notifier.setGlobal(onlyOwn);
      await harness.notifier.setSearchOverride(onlyAlex);

      expect(harness.prefs.global, onlyOwn);
      expect(harness.appScope.ownerIds, {ownerId});
      expect(harness.searchScope.ownerIds, {alexId});
      expect(harness.container.read(skylabSearchOverridesGlobalProvider), isTrue);
    });

    test('changing the app-wide choice leaves an own search choice alone', () async {
      await harness.notifier.setSearchOverride(onlyAlex);
      await harness.notifier.setGlobal(onlyBlake);

      expect(harness.prefs.searchOverride, onlyAlex);
      expect(harness.searchScope.ownerIds, {alexId});
      expect(harness.appScope.ownerIds, {blakeId});
    });

    test('search may be wider than the app', () async {
      await harness.notifier.setGlobal(onlyOwn);
      await harness.notifier.setSearchOverride(const LibraryScope.all());

      expect(harness.appScope.isRestricted, isTrue);
      expect(harness.searchScope.isRestricted, isFalse);
      expect(harness.container.read(skylabSearchOverridesGlobalProvider), isTrue);
    });

    test('giving up the own choice returns the search to the app-wide one', () async {
      await harness.notifier.setGlobal(onlyOwn);
      await harness.notifier.setSearchOverride(onlyAlex);
      await harness.notifier.setSearchOverride(null);

      expect(harness.prefs, LibraryPreferences(global: onlyOwn));
      expect(harness.searchScope.ownerIds, {ownerId});
      expect(harness.container.read(skylabSearchOverridesGlobalProvider), isFalse);
    });

    test('the owner badge switch changes neither choice', () async {
      await harness.notifier.setGlobal(onlyOwn);
      await harness.notifier.setSearchOverride(onlyAlex);

      await harness.notifier.setOwnerBadges(false);
      expect(harness.container.read(skylabOwnerBadgesProvider), isFalse);
      expect(harness.prefs.global, onlyOwn);
      expect(harness.prefs.searchOverride, onlyAlex);

      await harness.notifier.setOwnerBadges(true);
      expect(harness.container.read(skylabOwnerBadgesProvider), isTrue);
    });

    test('a partner hidden from the timeline can be chosen in either place', () async {
      await harness.notifier.setGlobal(LibraryScope.custom(const {caseyId}));
      await harness.notifier.setSearchOverride(LibraryScope.custom(const {ownerId, caseyId}));

      expect(harness.appScope.ownerIds, {caseyId});
      expect(harness.appScope.canSearch, isTrue);
      expect(harness.searchScope.ownerIds, {ownerId, caseyId});
      expect(harness.searchScope.notServerSearchable, {caseyId});
      expect(harness.state.removedLibraryNames, isEmpty);
    });
  });

  group('partner discovery', () {
    test('lists the partners who share with the user, never the ones the user shares with', () async {
      harness = Harness();
      await harness.emitPartners([
        partner(alexId, 'Alex Partner'),
        partner(caseyId, 'Casey Hidden', inTimeline: false),
      ]);

      verify(() => harness.partnerService.search(ownerId, PartnerDirection.sharedWith)).called(1);
      verifyNever(() => harness.partnerService.search(any(), PartnerDirection.sharedBy));

      final directory = harness.container.read(skylabLibraryDirectoryProvider)!;
      expect(directory.partners.map((p) => p.userId), [alexId, caseyId]);
      expect(directory.partnerIds, {alexId, caseyId});
      expect(directory.searchablePartnerIds, {alexId}, reason: 'timeline display off means not server-searchable');
    });

    test('the partner list is unknown until the database has answered', () async {
      harness = Harness();

      expect(harness.container.read(skylabLibraryDirectoryProvider), isNull);
      expect(harness.appScope.directoryKnown, isFalse);
    });

    test('an account with no partners has an empty directory', () async {
      harness = Harness();
      await harness.emitPartners(const []);

      expect(harness.container.read(skylabLibraryDirectoryProvider)!.partners, isEmpty);
      await harness.notifier.ready;
      expect(harness.searchScope.canSearch, isTrue);
      expect(harness.appScope.ownerIds, {ownerId});
    });

    test('a renamed partner keeps the selection and shows the new name', () async {
      harness = Harness();
      await harness.emitPartners([partner(alexId, 'Alex Partner')]);
      await harness.notifier.setGlobal(onlyAlex);
      await harness.notifier.setSearchOverride(onlyAlex);

      await harness.emitPartners([partner(alexId, 'Alexandra Renamed')]);

      expect(harness.prefs, LibraryPreferences(global: onlyAlex, searchOverride: onlyAlex));
      expect(harness.state.removedLibraryNames, isEmpty);
      expect(harness.container.read(skylabLibraryDirectoryProvider)!.partner(alexId)!.user.name, 'Alexandra Renamed');
    });

    test('the partner list of the server replaces the database\'s when asked for', () async {
      harness = Harness();
      await harness.emitPartners([partner(alexId, 'Alex Partner')]);
      harness.serverPartners = [partnerLibrary(alexId, 'Alex Partner'), partnerLibrary(blakeId, 'Blake Partner')];

      await harness.container.read(skylabLibraryDirectoryProvider.notifier).refresh();

      expect(harness.container.read(skylabLibraryDirectoryProvider)!.partnerIds, {alexId, blakeId});
    });

    test('an answer for the previous account is dropped', () async {
      harness = Harness();
      await harness.emitPartners([partner(alexId, 'Alex Partner')]);
      harness
        ..serverGate = Completer<void>()
        ..serverPartners = [partnerLibrary(evanId, 'Evan Other')];

      final refresh = harness.container.read(skylabLibraryDirectoryProvider.notifier).refresh();
      await harness.signIn(userDto(blakeId, 'Blake Partner'));
      harness.serverGate!.complete();
      await refresh;

      final directory = harness.container.read(skylabLibraryDirectoryProvider);
      expect(directory?.partnerIds ?? const <String>{}, isNot(contains(evanId)));
    });
  });

  group('a search that runs before the database has answered with the partner list', () {
    setUp(() => harness = Harness(signedIn: false));

    test('waits briefly, so "all libraries" is not resolved to the own library alone', () {
      fakeAsync((async) {
        final local = Harness();
        async.flushMicrotasks();

        ResolvedLibraryScope? resolved;
        unawaited(local.searchResolver(refreshPartners: true).then((scope) => resolved = scope));
        async.elapse(const Duration(milliseconds: 300));
        expect(resolved, isNull);

        local.partners.add([partner(alexId, 'Alex Partner')]);
        async.elapse(const Duration(milliseconds: 100));

        expect(resolved, isNotNull);
        expect(resolved!.directoryKnown, isTrue);
        expect(resolved!.ownerIds, {ownerId, alexId});
        expect(local.serverRequests, 0, reason: 'still no extra request for the default scope');

        local.container.dispose();
        async.flushMicrotasks();
      });
    });

    test('gives up after two seconds and resolves with the list unknown', () {
      fakeAsync((async) {
        final local = Harness();
        async.flushMicrotasks();

        ResolvedLibraryScope? resolved;
        unawaited(local.searchResolver(refreshPartners: false).then((scope) => resolved = scope));
        async.elapse(const Duration(milliseconds: 1900));
        expect(resolved, isNull);

        async.elapse(const Duration(milliseconds: 200));
        expect(resolved, isNotNull);
        expect(resolved!.directoryKnown, isFalse);
        expect(resolved!.ownerIds, {ownerId});

        local.container.dispose();
        async.flushMicrotasks();
      });
    });

    test('does not wait when nobody is signed in', () async {
      final resolved = await harness.searchResolver(refreshPartners: true).timeout(const Duration(milliseconds: 500));

      expect(resolved.directoryKnown, isFalse);
      expect(harness.serverRequests, 0);
    });
  });

  group('a saved search that is being edited on the search screen', () {
    final edited = skylabEditedSearchScopeProvider;

    setUp(() async {
      harness = Harness()..serverPartners = [partnerLibrary(alexId, 'Alex Partner'), partnerLibrary(blakeId, 'Blake')];
      await harness.emitPartners([partner(alexId, 'Alex Partner'), partner(blakeId, 'Blake Partner')]);
      await harness.notifier.ready;
      await harness.notifier.setGlobal(onlyOwn);
      await harness.notifier.setSearchOverride(onlyAlex);
    });

    test('the precedence is: the saved search, the search screen\'s own choice, the app-wide choice', () {
      final prefs = LibraryPreferences(global: onlyOwn, searchOverride: onlyAlex);
      expect(searchScopeOf(prefs, null), onlyAlex);
      expect(searchScopeOf(LibraryPreferences(global: onlyOwn), null), onlyOwn);
      expect(searchScopeOf(prefs, EditedSearchScope(onlyBlake)), onlyBlake);
      expect(
        searchScopeOf(prefs, const EditedSearchScope(null)),
        onlyOwn,
        reason: 'a saved search that follows the app does not pick up the search screen\'s own choice',
      );
      expect(const EditedSearchScope(null), const EditedSearchScope(null));
      expect(EditedSearchScope(onlyBlake), EditedSearchScope(LibraryScope.custom(const {blakeId})));
      expect(EditedSearchScope(onlyBlake), isNot(const EditedSearchScope(null)));
    });

    test('nothing is being edited to begin with', () {
      expect(harness.container.read(edited), isNull);
      expect(harness.searchScope.ownerIds, {alexId});
    });

    test('its fixed libraries are what the search screen uses, and nothing stored changes', () async {
      harness.container.read(edited.notifier).state = EditedSearchScope(onlyBlake);

      expect(harness.searchScope.ownerIds, {blakeId});
      expect((await harness.searchResolver(refreshPartners: false)).ownerIds, {blakeId});
      expect(harness.prefs, LibraryPreferences(global: onlyOwn, searchOverride: onlyAlex));
      expect(harness.appScope.ownerIds, {ownerId});
    });

    test('when it follows the app, the search screen uses the app-wide choice', () async {
      harness.container.read(edited.notifier).state = const EditedSearchScope(null);

      expect(harness.searchScope.ownerIds, {ownerId});
      expect((await harness.searchResolver(refreshPartners: false)).ownerIds, {ownerId});
    });

    test('the partner list is refreshed for its libraries, not for the stored choice', () async {
      await harness.notifier.setGlobal(const LibraryScope.all());
      await harness.notifier.setSearchOverride(null);

      harness.container.read(edited.notifier).state = EditedSearchScope(onlyBlake);
      await harness.searchResolver(refreshPartners: true);
      expect(harness.serverRequests, 1);

      harness.container.read(edited.notifier).state = const EditedSearchScope(LibraryScope.all());
      await harness.searchResolver(refreshPartners: true);
      expect(harness.serverRequests, 1, reason: 'the edited search covers everything: nothing to check');
    });

    test('when editing ends the search screen is back on its own choice', () {
      harness.container.read(edited.notifier).state = EditedSearchScope(onlyBlake);
      harness.container.read(edited.notifier).state = null;

      expect(harness.searchScope.ownerIds, {alexId});
    });

    test('editing never carries over to another account', () async {
      harness.container.read(edited.notifier).state = EditedSearchScope(onlyBlake);

      await harness.signIn(userDto(blakeId, 'Blake Partner'));

      expect(harness.container.read(edited), isNull);
    });
  });

  group('resolving at the moment a search runs', () {
    setUp(() async {
      harness = Harness()
        ..serverPartners = [partnerLibrary(alexId, 'Alex Partner'), partnerLibrary(blakeId, 'Blake Partner')];
      await harness.emitPartners([partner(alexId, 'Alex Partner'), partner(blakeId, 'Blake Partner')]);
      await harness.notifier.ready;
    });

    test('the default scope makes no extra partner request', () async {
      final resolved = await harness.searchResolver(refreshPartners: true);

      expect(harness.serverRequests, 0);
      expect(resolved.isRestricted, isFalse);
      expect(resolved.ownerIds, {ownerId, alexId, blakeId});
    });

    test('a restricted search choice asks the server for the partner list once per search', () async {
      await harness.notifier.setSearchOverride(onlyAlex);

      await harness.searchResolver(refreshPartners: true);
      expect(harness.serverRequests, 1);

      await harness.searchResolver(refreshPartners: false);
      expect(harness.serverRequests, 1, reason: 'later batches of the same search do not ask again');
    });

    test('a restricted app-wide choice that search follows asks too', () async {
      await harness.notifier.setGlobal(const LibraryScope.allPartners());

      final resolved = await harness.searchResolver(refreshPartners: true);

      expect(harness.serverRequests, 1);
      expect(resolved.ownerIds, {alexId, blakeId});
    });

    test('search set to "all" over a restricted app asks nothing; the app-wide resolver does', () async {
      await harness.notifier.setGlobal(onlyAlex);
      await harness.notifier.setSearchOverride(const LibraryScope.all());

      final search = await harness.searchResolver(refreshPartners: true);
      expect(harness.serverRequests, 0);
      expect(search.isRestricted, isFalse);

      final app = await harness.appResolver(refreshPartners: true);
      expect(harness.serverRequests, 1);
      expect(app.ownerIds, {alexId});
    });

    test('a restricted search over an unrestricted app: only the search resolver asks', () async {
      await harness.notifier.setSearchOverride(onlyAlex);

      final app = await harness.appResolver(refreshPartners: true);
      expect(harness.serverRequests, 0);
      expect(app.isRestricted, isFalse);

      final search = await harness.searchResolver(refreshPartners: true);
      expect(harness.serverRequests, 1);
      expect(search.ownerIds, {alexId});
    });

    test('each resolver picks its own scope', () async {
      await harness.notifier.setGlobal(onlyOwn);
      await harness.notifier.setSearchOverride(onlyBlake);

      expect((await harness.appResolver(refreshPartners: false)).ownerIds, {ownerId});
      expect((await harness.searchResolver(refreshPartners: false)).ownerIds, {blakeId});
    });

    test('a partner request that hangs does not hold the search up for ever', () {
      // Built inside the fake clock so its timers belong to it.
      unawaited(harness.dispose());
      fakeAsync((async) {
        final local = Harness()..serverGate = Completer<void>();
        local.partners.add([partner(alexId, 'Alex Partner')]);
        async.flushMicrotasks();
        unawaited(local.notifier.setSearchOverride(onlyAlex));
        async.flushMicrotasks();

        ResolvedLibraryScope? resolved;
        unawaited(local.searchResolver(refreshPartners: true).then((scope) => resolved = scope));
        async.elapse(const Duration(seconds: 4));
        expect(resolved, isNull);

        async.elapse(const Duration(seconds: 2));
        expect(resolved, isNotNull, reason: 'the last known partner list is used');
        expect(resolved!.ownerIds, {alexId});

        local.container.dispose();
        async.flushMicrotasks();
      });
    });
  });

  group('the database alone never removes a library from a stored choice', () {
    final both = [partner(alexId, 'Alex Partner'), partner(blakeId, 'Blake Partner')];

    test('signing out empties the database: the choice is kept, nothing is shown, nothing is widened', () async {
      final store = MemoryLibraryScopeStore();
      harness = Harness(store: store);
      await harness.emitPartners(both);
      await harness.notifier.setGlobal(onlyAlex);
      await harness.notifier.setSearchOverride(LibraryScope.custom(const {ownerId, blakeId}));
      final stored = await store.read(ownerKey);

      // Sign-out: the tables are emptied while the session is ending, and the server no longer answers.
      harness.serverPartners = null;
      await harness.emitPartners(const []);

      expect(harness.prefs.global, onlyAlex, reason: 'the choice itself is untouched');
      expect(harness.prefs.searchOverride, LibraryScope.custom(const {ownerId, blakeId}));
      expect(await store.read(ownerKey), stored, reason: 'and so is the file');
      expect(harness.state.removedLibraryNames, isEmpty, reason: 'nobody stopped sharing');
      expect(harness.serverRequests, 1, reason: 'the server was asked whether it is true');

      expect(harness.appScope.canSearch, isFalse);
      expect(harness.appScope.ownerIds, isEmpty, reason: 'nothing of a library the database does not list');
      expect(harness.searchScope.ownerIds, {ownerId}, reason: 'never widened: only what was chosen and is there');
      for (final id in [alexId, blakeId]) {
        expect(harness.appScope.owners.accepts(id), isFalse);
        expect(harness.searchScope.owners.accepts(id), isFalse);
      }

      // Signed in again, the sync fills the database: the choices work as before.
      await harness.emitPartners(both);
      expect(harness.appScope.ownerIds, {alexId});
      expect(harness.searchScope.ownerIds, {ownerId, blakeId});
      expect(await store.read(ownerKey), stored);
    });

    test('before the first sync the server is asked, and its answer makes the choice usable at once', () async {
      final store = MemoryLibraryScopeStore();
      await store.write(ownerKey, LibraryPreferences(global: onlyAlex));
      harness = Harness(store: store);
      await harness.notifier.ready;
      harness.serverPartners = [partnerLibrary(alexId, 'Alex Partner'), partnerLibrary(blakeId, 'Blake Partner')];

      // A fresh sign-in: the database has no partner yet.
      await harness.emitPartners(const []);

      expect(harness.serverRequests, 1);
      expect(harness.prefs.global, onlyAlex);
      expect(harness.appScope.ownerIds, {alexId}, reason: 'the server says Alex shares');
      expect(harness.state.removedLibraryNames, isEmpty);
      expect(await store.read(ownerKey), LibraryPreferences(global: onlyAlex));
    });

    test('the server is not asked when nothing that was chosen is missing', () async {
      harness = Harness();
      await harness.emitPartners(both);
      await harness.notifier.setGlobal(onlyAlex);

      await harness.emitPartners([partner(alexId, 'Alex Partner')]);

      expect(harness.serverRequests, 0, reason: 'Blake was not part of any choice');
      expect(harness.appScope.ownerIds, {alexId});
    });

    test('with all libraries shown the database is simply followed, and the server is not asked', () async {
      harness = Harness();
      await harness.emitPartners(both);
      await harness.emitPartners(const []);

      expect(harness.serverRequests, 0);
      expect(harness.prefs.global, const LibraryScope.all());
    });

    test('once the server confirms that the share ended, the choice is changed and the library named', () async {
      final store = MemoryLibraryScopeStore();
      harness = Harness(store: store);
      await harness.emitPartners(both);
      await harness.notifier.setGlobal(LibraryScope.custom(const {alexId, blakeId}));

      // The database says Alex is gone, the server cannot be reached: nothing is decided yet.
      await harness.emitPartners([partner(blakeId, 'Blake Partner')]);
      expect(harness.prefs.global, LibraryScope.custom(const {alexId, blakeId}));
      expect(harness.appScope.ownerIds, {blakeId}, reason: 'but nothing of Alex is shown meanwhile');

      // The next check with the server reaches it.
      harness.serverPartners = [partnerLibrary(blakeId, 'Blake Partner')];
      await harness.appResolver(refreshPartners: true);

      expect(harness.prefs.global, onlyBlake);
      expect(harness.state.removedLibraryNames, ['Alex Partner']);
      expect(await store.read(ownerKey), LibraryPreferences(global: onlyBlake));
    });
  });

  group('partner access changes', () {
    test('a revoked partner is removed at the next search and the scope is not widened', () async {
      final store = MemoryLibraryScopeStore();
      harness = Harness(store: store);
      await harness.emitPartners([partner(alexId, 'Alex Partner'), partner(blakeId, 'Blake Partner')]);
      await harness.notifier.setSearchOverride(onlyAlex);

      // The local database has not synced yet, but the server no longer lists Alex.
      harness.serverPartners = [partnerLibrary(blakeId, 'Blake Partner')];
      final resolved = await harness.searchResolver(refreshPartners: true);

      expect(harness.serverRequests, 1);
      expect(resolved.canSearch, isFalse);
      expect(resolved.problem, ScopeProblem.nothingSelected);
      expect(resolved.ownerIds, isEmpty);
      for (final id in [ownerId, alexId, blakeId]) {
        expect(resolved.owners.accepts(id), isFalse, reason: 'must not broaden to $id');
      }
      expect(harness.state.removedLibraryNames, ['Alex Partner']);
      expect(
        await store.read(ownerKey),
        LibraryPreferences(searchOverride: LibraryScope.custom(const {})),
        reason: 'the pruned choice is what is remembered, and it is still the search\'s own',
      );

      harness.notifier.acknowledgeRemovedLibraries();
      expect(harness.state.removedLibraryNames, isEmpty);
    });

    test('revoking one of several selected partners keeps the others only', () async {
      harness = Harness();
      await harness.emitPartners([partner(alexId, 'Alex Partner'), partner(blakeId, 'Blake Partner')]);
      await harness.notifier.setGlobal(LibraryScope.custom(const {alexId, blakeId}));

      await harness.shareEnded([partner(blakeId, 'Blake Partner')]);

      expect(harness.prefs.global, onlyBlake);
      for (final scope in [harness.appScope, harness.searchScope]) {
        expect(scope.ownerIds, {blakeId});
        expect(scope.owners.accepts(blakeId), isTrue);
        expect(scope.owners.accepts(alexId), isFalse);
        expect(scope.owners.accepts(ownerId), isFalse);
      }
    });

    test('both choices are pruned, the pruned choices are saved and the library is named once', () async {
      final store = MemoryLibraryScopeStore();
      harness = Harness(store: store);
      await harness.emitPartners([partner(alexId, 'Alex Partner'), partner(blakeId, 'Blake Partner')]);
      await harness.notifier.setGlobal(LibraryScope.custom(const {ownerId, alexId}));
      await harness.notifier.setSearchOverride(LibraryScope.custom(const {alexId, blakeId}));

      await harness.shareEnded([partner(blakeId, 'Blake Partner')]);

      expect(harness.prefs.global, onlyOwn);
      expect(harness.prefs.searchOverride, onlyBlake);
      expect(harness.state.removedLibraryNames, ['Alex Partner'], reason: 'named once although chosen twice');
      expect(await store.read(ownerKey), LibraryPreferences(global: onlyOwn, searchOverride: onlyBlake));

      // The same partner list again, and a later check by a search: nothing new to report.
      await harness.emitPartners([partner(blakeId, 'Blake Partner')]);
      harness.serverPartners = [partnerLibrary(blakeId, 'Blake Partner')];
      await harness.searchResolver(refreshPartners: true);
      expect(harness.state.removedLibraryNames, ['Alex Partner']);

      harness.notifier.acknowledgeRemovedLibraries();
      await harness.emitPartners([partner(blakeId, 'Blake Partner')]);
      expect(harness.state.removedLibraryNames, isEmpty, reason: 'an acknowledged notice does not come back');
    });

    test('only the choice that named the library is changed', () async {
      harness = Harness();
      await harness.emitPartners([partner(alexId, 'Alex Partner'), partner(blakeId, 'Blake Partner')]);
      await harness.notifier.setGlobal(onlyBlake);
      await harness.notifier.setSearchOverride(LibraryScope.custom(const {alexId}));

      await harness.shareEnded([partner(blakeId, 'Blake Partner')]);

      expect(harness.prefs.global, onlyBlake);
      expect(harness.prefs.searchOverride, LibraryScope.custom(const {}), reason: 'emptied, not dropped');
      expect(harness.searchScope.problem, ScopeProblem.nothingSelected);
      expect(harness.appScope.problem, ScopeProblem.none);
    });

    test('an emptied search choice does not fall back to the app-wide one', () async {
      harness = Harness();
      await harness.emitPartners([partner(alexId, 'Alex Partner')]);
      await harness.notifier.setSearchOverride(onlyAlex);

      await harness.emitPartners(const []);

      expect(harness.prefs.searchOverride, isNotNull);
      expect(harness.searchScope.canSearch, isFalse);
      expect(harness.searchScope.ownerIds, isEmpty);
    });

    test('several revoked partners are all named', () async {
      harness = Harness();
      await harness.emitPartners([partner(alexId, 'Alex Partner'), partner(blakeId, 'Blake Partner')]);
      await harness.notifier.setGlobal(LibraryScope.custom(const {ownerId, alexId, blakeId}));

      await harness.shareEnded(const []);

      expect(harness.state.removedLibraryNames, unorderedEquals(['Alex Partner', 'Blake Partner']));
      expect(harness.prefs.global, onlyOwn);
    });

    test('a later change of libraries keeps a notice that was not yet acknowledged', () async {
      harness = Harness();
      await harness.emitPartners([partner(alexId, 'Alex Partner'), partner(blakeId, 'Blake Partner')]);
      await harness.notifier.setGlobal(LibraryScope.custom(const {alexId, blakeId}));
      await harness.shareEnded([partner(blakeId, 'Blake Partner')]);

      await harness.notifier.setGlobal(onlyOwn);

      expect(harness.state.removedLibraryNames, ['Alex Partner']);
    });

    test('hiding a selected partner from the timeline keeps it in the choice', () async {
      harness = Harness();
      await harness.emitPartners([partner(alexId, 'Alex Partner')]);
      await harness.notifier.setGlobal(LibraryScope.custom(const {alexId, ownerId}));
      final before = harness.appScope;

      await harness.emitPartners([partner(alexId, 'Alex Partner', inTimeline: false)]);

      expect(harness.prefs.global, LibraryScope.custom(const {alexId, ownerId}));
      expect(harness.state.removedLibraryNames, isEmpty);
      expect(harness.appScope.ownerIds, {alexId, ownerId});
      expect(harness.appScope.notServerSearchable, {alexId});
      expect(harness.appScope.invalidatesResultsOf(before), isTrue, reason: 'what a smart search covers changed');
    });

    test('"all partner libraries" with the last partner revoked cannot be used', () async {
      harness = Harness();
      await harness.emitPartners([partner(alexId, 'Alex Partner')]);
      await harness.notifier.setGlobal(const LibraryScope.allPartners());
      final before = harness.searchScope;

      await harness.emitPartners(const []);

      for (final scope in [harness.appScope, harness.searchScope]) {
        expect(scope.problem, ScopeProblem.noPartners);
        expect(scope.ownerIds, isEmpty);
        expect(scope.owners.accepts(ownerId), isFalse);
      }
      expect(harness.searchScope.invalidatesResultsOf(before), isTrue, reason: 'shown results must be dropped');
      expect(harness.prefs.global, const LibraryScope.allPartners(), reason: 'the rule itself is kept');
    });

    test('"all partner libraries" with the last partner hidden cannot be used and is not widened to it', () async {
      harness = Harness();
      await harness.emitPartners([partner(alexId, 'Alex Partner')]);
      await harness.notifier.setGlobal(const LibraryScope.allPartners());

      await harness.emitPartners([partner(alexId, 'Alex Partner', inTimeline: false)]);

      expect(harness.appScope.problem, ScopeProblem.noPartners);
      expect(harness.appScope.ownerIds, isEmpty);
    });

    test('a failed partner request keeps the last known list', () async {
      harness = Harness();
      await harness.emitPartners([partner(alexId, 'Alex Partner')]);
      await harness.notifier.setSearchOverride(onlyAlex);

      harness.serverPartners = null;
      final resolved = await harness.searchResolver(refreshPartners: true);

      expect(harness.serverRequests, 1);
      expect(resolved.canSearch, isTrue);
      expect(resolved.ownerIds, {alexId});
      expect(resolved.owners.accepts(alexId), isTrue);
      expect(resolved.owners.accepts(ownerId), isFalse);
    });

    test('a partner list of another account changes nothing', () async {
      harness = Harness();
      await harness.emitPartners([partner(alexId, 'Alex Partner')]);
      await harness.notifier.setGlobal(onlyAlex);

      harness.notifier.reconcile(LibraryDirectory(ownUserId: blakeId, partners: const []));
      harness.notifier.reconcile(null);

      expect(harness.prefs.global, onlyAlex);
      expect(harness.state.removedLibraryNames, isEmpty);
    });
  });
}
