// SL-001 – Partner Library Search Filtering.
//
// Riverpod wiring: which libraries exist (the directory), which ones the user
// chose (the scope, remembered per server and account), and the two combined
// into the owner filter that search results are checked against.

import 'dart:async';

import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/constants/enums.dart';
import 'package:immich_mobile/domain/models/store.model.dart';
import 'package:immich_mobile/domain/models/user.model.dart';
import 'package:immich_mobile/domain/services/store.service.dart';
import 'package:immich_mobile/infrastructure/utils/user.converter.dart';
import 'package:immich_mobile/providers/api.provider.dart';
import 'package:immich_mobile/providers/infrastructure/search.provider.dart';
import 'package:immich_mobile/providers/infrastructure/user.provider.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope_store.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:logging/logging.dart';
import 'package:openapi/api.dart' as api;
import 'package:path_provider/path_provider.dart';

final _log = Logger('SkylabLibraryScope');

/// Where the chosen scope is remembered between launches.
final skylabLibraryScopeStoreProvider = Provider<LibraryScopeStore>(
  (ref) => FileLibraryScopeStore(getApplicationSupportDirectory),
);

/// The URL the user signed in with. Overridable in tests.
final skylabServerUrlProvider = Provider<String?>((ref) {
  ref.watch(currentUserProvider.select((user) => user?.id));
  return StoreService.I.tryGet(StoreKey.serverUrl);
});

/// Identifies the signed-in account on its server, or null when signed out.
final skylabAccountKeyProvider = Provider<String?>((ref) {
  final userId = ref.watch(currentUserProvider.select((user) => user?.id));
  if (userId == null) {
    return null;
  }
  return libraryScopeAccountKey(serverUrl: ref.watch(skylabServerUrlProvider), userId: userId);
});

/// Asks the server which partners share their library with the signed-in user.
///
/// Uses the existing `GET /partners?direction=shared-with` endpoint, so only
/// libraries the account has real access to are ever listed.
typedef IncomingPartnerFetcher = Future<List<PartnerLibrary>> Function();

final skylabIncomingPartnerFetcherProvider = Provider<IncomingPartnerFetcher>((ref) {
  final partnersApi = ref.watch(apiServiceProvider).partnersApi;
  return () => fetchIncomingPartnerLibraries(partnersApi);
});

/// Lists the partners who share their library with the signed-in user.
///
/// `shared-with` is the incoming direction. Partners the user shares *to* are
/// not requested, so they can never be offered as a library to search.
Future<List<PartnerLibrary>> fetchIncomingPartnerLibraries(api.PartnersApi partnersApi) async {
  final partners = await partnersApi.getPartners(api.PartnerDirection.sharedWith) ?? const [];
  return [
    for (final dto in partners)
      PartnerLibrary(
        user: _toUser(UserConverter.fromPartnerDto(dto)),
        searchable: dto.inTimeline.orElse(null) ?? false,
      ),
  ];
}

/// A plain [User] copy. `Partner` overrides equality covariantly, so directories
/// built from the database and from the API must not mix the two classes.
User _plainUser(User user) => User(
  id: user.id,
  name: user.name,
  email: user.email,
  profileChangedAt: user.profileChangedAt,
  hasProfileImage: user.hasProfileImage,
  avatarColor: user.avatarColor,
);

User _toUser(UserDto dto) => User(
  id: dto.id,
  name: dto.name,
  email: dto.email,
  profileChangedAt: dto.profileChangedAt,
  hasProfileImage: dto.hasProfileImage,
  avatarColor: dto.avatarColor,
);

/// The signed-in user's own library and the partner libraries shared with them.
///
/// Null until the partner list is first known. It follows the local database,
/// which the sync keeps current, and [LibraryDirectoryNotifier.refresh] asks the
/// server directly so a revoked share is noticed before the next sync.
final skylabLibraryDirectoryProvider = NotifierProvider<LibraryDirectoryNotifier, LibraryDirectory?>(
  LibraryDirectoryNotifier.new,
);

class LibraryDirectoryNotifier extends Notifier<LibraryDirectory?> {
  @override
  LibraryDirectory? build() {
    final userId = ref.watch(currentUserProvider.select((user) => user?.id));
    if (userId == null) {
      return null;
    }

    final subscription = ref
        .watch(partnerServiceProvider)
        .search(userId, PartnerDirection.sharedWith)
        .listen(
          (partners) => state = LibraryDirectory(
            ownUserId: userId,
            partners: partners.map(
              (partner) => PartnerLibrary(user: _plainUser(partner), searchable: partner.inTimeline),
            ),
          ),
          onError: (Object error, StackTrace stack) => _log.warning('Partner list stream failed', error, stack),
        );
    ref.onDispose(subscription.cancel);

    return null;
  }

  /// Fetches the partner list from the server. Failures keep the last known list.
  Future<void> refresh() async {
    final userId = ref.read(currentUserProvider)?.id;
    if (userId == null) {
      return;
    }
    try {
      final partners = await ref.read(skylabIncomingPartnerFetcherProvider)();
      if (ref.read(currentUserProvider)?.id == userId) {
        state = LibraryDirectory(ownUserId: userId, partners: partners);
      }
    } catch (error, stack) {
      _log.warning('Could not refresh the partner list', error, stack);
    }
  }
}

/// The chosen scope plus what the screen needs to explain changes to it.
class LibraryScopeState {
  final LibraryScope scope;

  /// False until the stored choice for this account has been read.
  final bool loaded;

  /// Names of libraries that were removed from the scope because they are no
  /// longer searchable. Shown once, then cleared by the screen.
  final List<String> removedLibraryNames;

  const LibraryScopeState({required this.scope, required this.loaded, this.removedLibraryNames = const []});

  LibraryScopeState copyWith({LibraryScope? scope, bool? loaded, List<String>? removedLibraryNames}) =>
      LibraryScopeState(
        scope: scope ?? this.scope,
        loaded: loaded ?? this.loaded,
        removedLibraryNames: removedLibraryNames ?? this.removedLibraryNames,
      );
}

final skylabLibraryScopeProvider = NotifierProvider<LibraryScopeNotifier, LibraryScopeState>(LibraryScopeNotifier.new);

class LibraryScopeNotifier extends Notifier<LibraryScopeState> {
  String? _accountKey;
  String? _ownUserId;
  Completer<void> _ready = Completer<void>();

  /// Last known display name per user ID, so a removed partner can still be named.
  final Map<String, String> _knownNames = {};

  @override
  LibraryScopeState build() {
    final accountKey = ref.watch(skylabAccountKeyProvider);
    final store = ref.watch(skylabLibraryScopeStoreProvider);
    _accountKey = accountKey;
    _ownUserId = ref.read(currentUserProvider)?.id;
    _knownNames.clear();
    final ready = _ready = Completer<void>();

    ref.listen(skylabLibraryDirectoryProvider, (_, directory) => reconcile(directory));

    if (accountKey == null) {
      ready.complete();
      return const LibraryScopeState(scope: LibraryScope.all(), loaded: true);
    }

    unawaited(
      store.read(accountKey).then<LibraryScope?>((scope) => scope, onError: (_) => null).then((stored) {
        // Ignore a read that belongs to an earlier account, and keep an explicit
        // choice made before the read finished.
        if (identical(_ready, ready) && !state.loaded) {
          state = LibraryScopeState(scope: stored ?? const LibraryScope.all(), loaded: true);
          reconcile(ref.read(skylabLibraryDirectoryProvider));
        }
        if (!ready.isCompleted) {
          ready.complete();
        }
      }),
    );

    return const LibraryScopeState(scope: LibraryScope.all(), loaded: false);
  }

  /// Completes once the stored scope for the current account has been read.
  /// Searches wait for it so a restricted scope is never bypassed at startup.
  Future<void> get ready => _ready.future;

  /// Records an explicit choice by the user and remembers it for this account.
  Future<void> select(LibraryScope scope) async {
    state = LibraryScopeState(scope: scope, loaded: true);
    if (!_ready.isCompleted) {
      _ready.complete();
    }
    await _persist(scope);
  }

  /// Returns to the default: everything the server searches.
  Future<void> reset() => select(const LibraryScope.all());

  void acknowledgeRemovedLibraries() {
    if (state.removedLibraryNames.isNotEmpty) {
      state = state.copyWith(removedLibraryNames: const []);
    }
  }

  /// Drops libraries that are no longer searchable from a custom scope.
  ///
  /// The scope only ever shrinks here. If nothing is left it stays empty, and
  /// the search screen asks the user to choose again.
  void reconcile(LibraryDirectory? directory) {
    final ownUserId = _ownUserId;
    if (directory == null || ownUserId == null || directory.ownUserId != ownUserId) {
      return;
    }

    final removedNames = <String>[];
    if (state.loaded) {
      final resolved = resolveLibraryScope(state.scope, ownUserId: ownUserId, directory: directory);
      if (resolved.removedOwnerIds.isNotEmpty) {
        removedNames.addAll(
          resolved.removedOwnerIds.map((id) => _knownNames[id] ?? '').where((name) => name.isNotEmpty),
        );
        state = state.copyWith(
          scope: resolved.scope,
          removedLibraryNames: {...state.removedLibraryNames, ...removedNames}.toList(),
        );
        unawaited(_persist(resolved.scope));
      }
    }

    for (final partner in directory.partners) {
      _knownNames[partner.userId] = partner.user.name;
    }
  }

  Future<void> _persist(LibraryScope scope) async {
    final accountKey = _accountKey;
    if (accountKey == null) {
      return;
    }
    try {
      await ref.read(skylabLibraryScopeStoreProvider).write(accountKey, scope);
    } catch (error, stack) {
      _log.warning('Could not save the search scope', error, stack);
    }
  }
}

/// The chosen scope checked against the libraries that exist right now.
final skylabResolvedScopeProvider = Provider<ResolvedLibraryScope>((ref) {
  final ownUserId = ref.watch(currentUserProvider.select((user) => user?.id)) ?? '';
  final scope = ref.watch(skylabLibraryScopeProvider.select((state) => state.scope));
  final directory = ref.watch(skylabLibraryDirectoryProvider);
  return resolveLibraryScope(scope, ownUserId: ownUserId, directory: directory);
});

/// Resolves the scope a search must use, at the moment the search runs.
typedef SearchScopeResolver = Future<ResolvedLibraryScope> Function({required bool refreshPartners});

final skylabSearchScopeResolverProvider = Provider<SearchScopeResolver>((ref) {
  return ({required bool refreshPartners}) async {
    final scopeNotifier = ref.read(skylabLibraryScopeProvider.notifier);
    await scopeNotifier.ready;

    // The default scope behaves exactly like upstream: no extra request.
    if (refreshPartners && !ref.read(skylabLibraryScopeProvider).scope.isAll) {
      await ref
          .read(skylabLibraryDirectoryProvider.notifier)
          .refresh()
          .timeout(const Duration(seconds: 5), onTimeout: () {});
    }

    scopeNotifier.reconcile(ref.read(skylabLibraryDirectoryProvider));
    return ref.read(skylabResolvedScopeProvider);
  };
});

final skylabScopedSearchServiceProvider = Provider<ScopedSearchService>(
  (ref) => ScopedSearchService(ref.watch(searchApiRepositoryProvider).search),
);
