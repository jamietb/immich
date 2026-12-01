import 'dart:async';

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

/// A signed-in account with a controllable partner list, server answer and store.
class Harness {
  final MockUserService userService = MockUserService();
  final MockPartnerService partnerService = MockPartnerService();
  final StreamController<UserDto?> users = StreamController<UserDto?>.broadcast();
  final StreamController<Iterable<Partner>> partners = StreamController<Iterable<Partner>>.broadcast();
  final LibraryScopeStore store;

  /// What `GET /partners?direction=shared-with` answers. Null makes the request fail.
  List<PartnerLibrary>? serverPartners;
  int serverRequests = 0;

  late final ProviderContainer container;

  Harness({LibraryScopeStore? store, String serverUrl = 'https://home.example', UserDto? user})
    : store = store ?? MemoryLibraryScopeStore() {
    registerFallbackValue(PartnerDirection.sharedBy);
    when(() => userService.tryGetMyUser()).thenReturn(user ?? userDto(ownerId, 'Olivia Owner'));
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
          final answer = serverPartners;
          if (answer == null) {
            throw Exception('offline');
          }
          return answer;
        }),
      ],
    );
    // Keep the providers alive like the search screen does.
    container.listen(skylabResolvedScopeProvider, (_, _) {});
    container.listen(skylabLibraryScopeProvider, (_, _) {});
  }

  LibraryScopeNotifier get scopeNotifier => container.read(skylabLibraryScopeProvider.notifier);
  LibraryScopeState get scopeState => container.read(skylabLibraryScopeProvider);
  ResolvedLibraryScope get resolved => container.read(skylabResolvedScopeProvider);
  SearchScopeResolver get resolver => container.read(skylabSearchScopeResolverProvider);

  Future<void> emitPartners(Iterable<Partner> list) async {
    partners.add(list);
    await pumpEventQueue();
  }

  Future<void> dispose() async {
    container.dispose();
    await users.close();
    await partners.close();
  }
}

void main() {
  late Harness harness;

  tearDown(() async => harness.dispose());

  group('remembering the choice', () {
    test('first use searches all libraries, exactly like upstream', () async {
      harness = Harness();
      await harness.scopeNotifier.ready;

      expect(harness.scopeState.loaded, isTrue);
      expect(harness.scopeState.scope, const LibraryScope.all());
      expect(harness.resolved.owners.isUnrestricted, isTrue);
    });

    test('a choice is restored after an app restart', () async {
      final store = MemoryLibraryScopeStore();
      harness = Harness(store: store);
      await harness.scopeNotifier.ready;
      await harness.scopeNotifier.select(LibraryScope.custom(const {alexId}));
      await harness.dispose();

      harness = Harness(store: store);
      await harness.scopeNotifier.ready;

      expect(harness.scopeState.scope, LibraryScope.custom(const {alexId}));
    });

    test('a search started before the stored choice is read still honours it', () async {
      final store = MemoryLibraryScopeStore();
      await store.write(
        libraryScopeAccountKey(serverUrl: 'https://home.example', userId: ownerId),
        LibraryScope.custom(const {alexId}),
      );
      harness = Harness(store: store);

      // No waiting for `ready` here: the resolver must do that itself.
      final resolved = await harness.resolver(refreshPartners: false);

      expect(resolved.owners.accepts(alexId), isTrue);
      expect(resolved.owners.accepts(ownerId), isFalse, reason: 'must not run unrestricted while loading');
    });

    test('each account and each server keeps its own choice', () async {
      final store = MemoryLibraryScopeStore();
      harness = Harness(store: store);
      await harness.scopeNotifier.ready;
      await harness.scopeNotifier.select(LibraryScope.custom(const {alexId}));

      // Another account signs in on the same server.
      harness.users.add(userDto(blakeId, 'Blake Partner'));
      await pumpEventQueue();
      await harness.scopeNotifier.ready;
      expect(harness.scopeState.scope, const LibraryScope.all(), reason: 'a new account starts from the default');
      await harness.scopeNotifier.select(const LibraryScope.allPartners());

      // The first account signs back in.
      harness.users.add(userDto(ownerId, 'Olivia Owner'));
      await pumpEventQueue();
      await harness.scopeNotifier.ready;
      expect(harness.scopeState.scope, LibraryScope.custom(const {alexId}));
      await harness.dispose();

      // The same user ID on a different server does not inherit it.
      harness = Harness(store: store, serverUrl: 'https://work.example');
      await harness.scopeNotifier.ready;
      expect(harness.scopeState.scope, const LibraryScope.all());
    });

    test('reset returns to all libraries and remembers that', () async {
      final store = MemoryLibraryScopeStore();
      harness = Harness(store: store);
      await harness.scopeNotifier.select(LibraryScope.custom(const {alexId}));
      await harness.scopeNotifier.reset();
      await harness.dispose();

      harness = Harness(store: store);
      await harness.scopeNotifier.ready;
      expect(harness.scopeState.scope, const LibraryScope.all());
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
      expect(directory.searchablePartnerIds, {alexId}, reason: 'timeline display off means not searchable');
    });

    test('an account with no partners has an empty directory', () async {
      harness = Harness();
      await harness.emitPartners(const []);

      expect(harness.container.read(skylabLibraryDirectoryProvider)!.partners, isEmpty);
      await harness.scopeNotifier.ready;
      expect(harness.resolved.canSearch, isTrue);
    });

    test('a renamed partner keeps the selection and shows the new name', () async {
      harness = Harness();
      await harness.emitPartners([partner(alexId, 'Alex Partner')]);
      await harness.scopeNotifier.select(LibraryScope.custom(const {alexId}));

      await harness.emitPartners([partner(alexId, 'Alexandra Renamed')]);

      expect(harness.scopeState.scope, LibraryScope.custom(const {alexId}));
      expect(harness.scopeState.removedLibraryNames, isEmpty);
      expect(harness.container.read(skylabLibraryDirectoryProvider)!.partner(alexId)!.user.name, 'Alexandra Renamed');
    });

    test('the default scope makes no extra partner request', () async {
      harness = Harness()..serverPartners = [];
      await harness.resolver(refreshPartners: true);

      expect(harness.serverRequests, 0);
    });
  });

  group('partner access changes', () {
    test('a revoked partner is removed at the next search and the scope is not widened', () async {
      final store = MemoryLibraryScopeStore();
      harness = Harness(store: store);
      await harness.emitPartners([partner(alexId, 'Alex Partner'), partner(blakeId, 'Blake Partner')]);
      await harness.scopeNotifier.select(LibraryScope.custom(const {alexId}));

      // The local database has not synced yet, but the server no longer lists Alex.
      harness.serverPartners = [partnerLibrary(blakeId, 'Blake Partner')];
      final resolved = await harness.resolver(refreshPartners: true);

      expect(harness.serverRequests, 1);
      expect(resolved.canSearch, isFalse);
      expect(resolved.problem, ScopeProblem.nothingSelected);
      for (final id in [ownerId, alexId, blakeId]) {
        expect(resolved.owners.accepts(id), isFalse, reason: 'must not broaden to $id');
      }
      expect(harness.scopeState.removedLibraryNames, ['Alex Partner']);
      expect(
        await store.read(libraryScopeAccountKey(serverUrl: 'https://home.example', userId: ownerId)),
        LibraryScope.custom(const {}),
        reason: 'the pruned scope is what is remembered',
      );

      harness.scopeNotifier.acknowledgeRemovedLibraries();
      expect(harness.scopeState.removedLibraryNames, isEmpty);
    });

    test('revoking one of several selected partners keeps the others only', () async {
      harness = Harness();
      await harness.emitPartners([partner(alexId, 'Alex Partner'), partner(blakeId, 'Blake Partner')]);
      await harness.scopeNotifier.select(LibraryScope.custom(const {alexId, blakeId}));

      await harness.emitPartners([partner(blakeId, 'Blake Partner')]);

      expect(harness.scopeState.scope, LibraryScope.custom(const {blakeId}));
      expect(harness.resolved.owners.accepts(blakeId), isTrue);
      expect(harness.resolved.owners.accepts(alexId), isFalse);
      expect(harness.resolved.owners.accepts(ownerId), isFalse);
    });

    test('turning timeline display off for a selected partner removes it from the scope', () async {
      harness = Harness();
      await harness.emitPartners([partner(alexId, 'Alex Partner')]);
      await harness.scopeNotifier.select(LibraryScope.custom(const {alexId, ownerId}));

      await harness.emitPartners([partner(alexId, 'Alex Partner', inTimeline: false)]);

      expect(harness.scopeState.scope, LibraryScope.custom(const {ownerId}));
      expect(harness.scopeState.removedLibraryNames, ['Alex Partner']);
    });

    test('"all partner libraries" with the last partner revoked cannot be searched', () async {
      harness = Harness();
      await harness.emitPartners([partner(alexId, 'Alex Partner')]);
      await harness.scopeNotifier.select(const LibraryScope.allPartners());
      final before = harness.resolved;

      await harness.emitPartners(const []);

      expect(harness.resolved.problem, ScopeProblem.noPartners);
      expect(harness.resolved.owners.accepts(ownerId), isFalse);
      expect(harness.resolved.invalidatesResultsOf(before), isTrue, reason: 'shown results must be dropped');
    });

    test('a failed partner request keeps the last known list', () async {
      harness = Harness();
      await harness.emitPartners([partner(alexId, 'Alex Partner')]);
      await harness.scopeNotifier.select(LibraryScope.custom(const {alexId}));

      harness.serverPartners = null;
      final resolved = await harness.resolver(refreshPartners: true);

      expect(harness.serverRequests, 1);
      expect(resolved.canSearch, isTrue);
      expect(resolved.owners.accepts(alexId), isTrue);
      expect(resolved.owners.accepts(ownerId), isFalse);
    });
  });
}
