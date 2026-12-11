// SL-001 / SL-002 – library choices.
//
// Riverpod wiring: which libraries exist (the directory), which ones the user
// chose (app-wide, and optionally for the search screen alone; remembered per
// server and account), and the two combined into the set of owners that every
// scoped screen and search uses.

import 'dart:async';

import 'package:flutter/foundation.dart';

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
        inTimeline: dto.inTimeline.orElse(null) ?? false,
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
          // What the database holds, which is not the server's word: see [LibraryDirectory.confirmed].
          (partners) => state = LibraryDirectory(
            ownUserId: userId,
            partners: partners.map(
              (partner) => PartnerLibrary(user: _plainUser(partner), inTimeline: partner.inTimeline),
            ),
            confirmed: false,
          ),
          onError: (Object error, StackTrace stack) => _log.warning('Partner list stream failed', error, stack),
        );
    ref.onDispose(subscription.cancel);

    return null;
  }

  Future<void>? _refreshing;

  /// Fetches the partner list from the server. Failures keep the last known list.
  /// Calls made while a request is under way share it.
  Future<void> refresh() => _refreshing ??= _refresh().whenComplete(() => _refreshing = null);

  Future<void> _refresh() async {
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

/// The stored choices plus what the screens need to explain changes to them.
class LibraryPrefsState {
  final LibraryPreferences prefs;

  /// False until the stored choices for this account have been read.
  final bool loaded;

  /// Names of libraries that were removed from a choice because they are no
  /// longer shared. Shown once, then cleared by the screen.
  final List<String> removedLibraryNames;

  const LibraryPrefsState({required this.prefs, required this.loaded, this.removedLibraryNames = const []});

  LibraryPrefsState copyWith({LibraryPreferences? prefs, bool? loaded, List<String>? removedLibraryNames}) =>
      LibraryPrefsState(
        prefs: prefs ?? this.prefs,
        loaded: loaded ?? this.loaded,
        removedLibraryNames: removedLibraryNames ?? this.removedLibraryNames,
      );
}

final skylabLibraryPrefsProvider = NotifierProvider<LibraryPrefsNotifier, LibraryPrefsState>(LibraryPrefsNotifier.new);

class LibraryPrefsNotifier extends Notifier<LibraryPrefsState> {
  String? _accountKey;
  String? _ownUserId;
  Completer<void> _ready = Completer<void>();

  /// Last known display name per user ID, so a removed partner can still be named.
  final Map<String, String> _knownNames = {};

  /// Changes made before the stored choices were read, to be applied on top of them.
  final List<LibraryPreferences Function(LibraryPreferences prefs)> _early = [];

  /// Whether the server is being asked if a chosen library is really gone.
  bool _asking = false;

  @override
  LibraryPrefsState build() {
    final accountKey = ref.watch(skylabAccountKeyProvider);
    final store = ref.watch(skylabLibraryScopeStoreProvider);
    _accountKey = accountKey;
    _ownUserId = ref.read(currentUserProvider)?.id;
    _knownNames.clear();
    _early.clear();
    _asking = false;
    final ready = _ready = Completer<void>();

    ref.listen(skylabLibraryDirectoryProvider, (_, directory) => reconcile(directory));

    if (accountKey == null) {
      ready.complete();
      return const LibraryPrefsState(prefs: LibraryPreferences(), loaded: true);
    }

    unawaited(
      store.read(accountKey).then<LibraryPreferences?>((prefs) => prefs, onError: (_) => null).then((stored) {
        // Ignore a read that belongs to an earlier account.
        if (identical(_ready, ready) && !state.loaded) {
          var prefs = stored ?? const LibraryPreferences();
          // Choices made while the read was under way are kept, on top of what was stored.
          final early = [..._early];
          _early.clear();
          for (final change in early) {
            prefs = change(prefs);
          }
          state = LibraryPrefsState(prefs: prefs, loaded: true);
          if (early.isNotEmpty) {
            unawaited(_persist(prefs));
          }
          reconcile(ref.read(skylabLibraryDirectoryProvider));
        }
        if (!ready.isCompleted) {
          ready.complete();
        }
      }),
    );

    return const LibraryPrefsState(prefs: LibraryPreferences(), loaded: false);
  }

  /// Completes once the stored choices for the current account have been read.
  /// Scoped screens and searches wait for it so a restriction is never bypassed at startup.
  Future<void> get ready => _ready.future;

  /// Applies [change]. Before the stored choices have been read the change shows
  /// at once and is applied again on top of them when they arrive, so that it
  /// neither waits nor discards the settings it does not touch.
  Future<void> _update(LibraryPreferences Function(LibraryPreferences prefs) change) async {
    final prefs = change(state.prefs);
    state = LibraryPrefsState(prefs: prefs, loaded: state.loaded, removedLibraryNames: state.removedLibraryNames);
    if (!state.loaded) {
      _early.add(change);
      return;
    }
    await _persist(prefs);
  }

  /// Records the app-wide choice.
  Future<void> setGlobal(LibraryScope scope) => _update((prefs) => prefs.copyWith(global: scope));

  /// Records a choice for the search screen alone. Null returns the search
  /// screen to following the app-wide choice.
  Future<void> setSearchOverride(LibraryScope? scope) =>
      _update((prefs) => prefs.copyWith(searchOverride: () => scope));

  Future<void> setOwnerBadges(bool enabled) => _update((prefs) => prefs.copyWith(ownerBadges: enabled));

  void acknowledgeRemovedLibraries() {
    if (state.removedLibraryNames.isNotEmpty) {
      state = state.copyWith(removedLibraryNames: const []);
    }
  }

  /// Drops libraries that are no longer shared from the stored choices.
  ///
  /// A choice only ever shrinks here. If nothing is left it stays empty, and the
  /// screens ask the user to choose again.
  void reconcile(LibraryDirectory? directory) {
    final ownUserId = _ownUserId;
    if (directory == null || ownUserId == null || directory.ownUserId != ownUserId) {
      return;
    }

    if (state.loaded) {
      final prefs = state.prefs;
      final global = resolveLibraryScope(prefs.global, ownUserId: ownUserId, directory: directory);
      final search = prefs.searchOverride == null
          ? null
          : resolveLibraryScope(prefs.searchOverride!, ownUserId: ownUserId, directory: directory);
      final removed = {...global.removedOwnerIds, ...?search?.removedOwnerIds};
      if (removed.isNotEmpty && !directory.confirmed) {
        // The database no longer lists a chosen library. That happens when a share ends, but
        // also when the database is emptied at sign-out and before the first sync after
        // sign-in. The stored choice is left alone and the server is asked; its answer comes
        // back here as a confirmed list. Until then nothing of that library is shown.
        if (!_asking) {
          _asking = true;
          unawaited(ref.read(skylabLibraryDirectoryProvider.notifier).refresh().whenComplete(() => _asking = false));
        }
      } else if (removed.isNotEmpty) {
        final pruned = prefs.copyWith(global: global.scope, searchOverride: () => search?.scope);
        final names = removed.map((id) => _knownNames[id] ?? '').where((name) => name.isNotEmpty);
        state = state.copyWith(prefs: pruned, removedLibraryNames: {...state.removedLibraryNames, ...names}.toList());
        unawaited(_persist(pruned));
      }
    }

    for (final partner in directory.partners) {
      _knownNames[partner.userId] = partner.user.name;
    }
  }

  Future<void> _persist(LibraryPreferences prefs) async {
    final accountKey = _accountKey;
    if (accountKey == null) {
      return;
    }
    try {
      await ref.read(skylabLibraryScopeStoreProvider).write(accountKey, prefs);
    } catch (error, stack) {
      _log.warning('Could not save the library choices', error, stack);
    }
  }
}

ResolvedLibraryScope _resolve(Ref ref, LibraryScope scope) {
  final ownUserId = ref.watch(currentUserProvider.select((user) => user?.id)) ?? '';
  final directory = ref.watch(skylabLibraryDirectoryProvider);
  return resolveLibraryScope(scope, ownUserId: ownUserId, directory: directory);
}

/// The app-wide choice checked against the libraries that exist right now.
/// Timeline, map, categories and the search screen (unless overridden) use it.
final skylabGlobalScopeProvider = Provider<ResolvedLibraryScope>(
  (ref) => _resolve(ref, ref.watch(skylabLibraryPrefsProvider.select((state) => state.prefs.global))),
);

/// Whether the search screen has a choice of its own.
final skylabSearchOverridesGlobalProvider = Provider<bool>(
  (ref) => ref.watch(skylabLibraryPrefsProvider.select((state) => state.prefs.searchOverride != null)),
);

/// The libraries of a saved search while it is being edited on the search screen.
/// Not stored: it lives as long as the editing does.
@immutable
class EditedSearchScope {
  /// The saved search's own libraries, or null when it follows the app-wide choice.
  final LibraryScope? fixed;

  const EditedSearchScope(this.fixed);

  @override
  bool operator ==(Object other) => other is EditedSearchScope && other.fixed == fixed;

  @override
  int get hashCode => Object.hash(EditedSearchScope, fixed);
}

final skylabEditedSearchScopeProvider = StateProvider<EditedSearchScope?>((ref) {
  // Editing never carries over to another account.
  ref.watch(currentUserProvider.select((user) => user?.id));
  return null;
});

/// The libraries the search screen covers. In order of precedence: the saved
/// search being edited, the search screen's own choice, the app-wide choice.
LibraryScope searchScopeOf(LibraryPreferences prefs, EditedSearchScope? edited) =>
    edited == null ? prefs.search : (edited.fixed ?? prefs.global);

/// The scope the search screen uses, checked against the libraries that exist right now.
final skylabResolvedScopeProvider = Provider<ResolvedLibraryScope>(
  (ref) => _resolve(
    ref,
    searchScopeOf(
      ref.watch(skylabLibraryPrefsProvider.select((state) => state.prefs)),
      ref.watch(skylabEditedSearchScopeProvider),
    ),
  ),
);

/// Whether thumbnails of other people's assets carry an owner badge.
final skylabOwnerBadgesProvider = Provider<bool>(
  (ref) => ref.watch(skylabLibraryPrefsProvider.select((state) => state.prefs.ownerBadges)),
);

/// Resolves a scope at the moment a search runs: waits for the stored choices,
/// optionally asks the server for the current partner list, and prunes libraries
/// that are gone. [pick] chooses which scope of the preferences is meant.
typedef ScopeResolver = Future<ResolvedLibraryScope> Function({required bool refreshPartners});

ScopeResolver skylabScopeResolver(Ref ref, LibraryScope Function(LibraryPreferences prefs) pick) {
  return ({required bool refreshPartners}) async {
    final notifier = ref.read(skylabLibraryPrefsProvider.notifier);
    await notifier.ready;

    final ownUserId = ref.read(currentUserProvider)?.id ?? '';
    // The default scope behaves exactly like upstream: no extra request.
    if (refreshPartners && !pick(ref.read(skylabLibraryPrefsProvider).prefs).isAll) {
      await ref
          .read(skylabLibraryDirectoryProvider.notifier)
          .refresh()
          .timeout(const Duration(seconds: 5), onTimeout: () {});
    }

    // The partner list comes from the database a moment after sign-in. Without it "all
    // libraries" would resolve to the user's library alone, so wait for it briefly.
    for (
      var waited = 0;
      ref.read(skylabLibraryDirectoryProvider) == null && ownUserId.isNotEmpty && waited < 40;
      waited++
    ) {
      await Future<void>.delayed(const Duration(milliseconds: 50));
    }

    final directory = ref.read(skylabLibraryDirectoryProvider);
    notifier.reconcile(directory);
    return resolveLibraryScope(
      pick(ref.read(skylabLibraryPrefsProvider).prefs),
      ownUserId: ownUserId,
      directory: directory,
    );
  };
}

/// Resolves the scope the search screen must use, at the moment the search runs.
typedef SearchScopeResolver = ScopeResolver;

final skylabSearchScopeResolverProvider = Provider<SearchScopeResolver>(
  (ref) => skylabScopeResolver(ref, (prefs) => searchScopeOf(prefs, ref.read(skylabEditedSearchScopeProvider))),
);

/// How far a server search goes by itself. A provider so that a test against a small
/// library can make the numbers small enough to meet.
final skylabSearchLimitsProvider = Provider<ScopedSearchLimits>((ref) => const ScopedSearchLimits());

final skylabScopedSearchServiceProvider = Provider<ScopedSearchService>(
  (ref) =>
      ScopedSearchService(ref.watch(searchApiRepositoryProvider).search, limits: ref.watch(skylabSearchLimitsProvider)),
);
