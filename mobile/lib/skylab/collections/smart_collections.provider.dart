// SL-003 – Saved Searches and Smart Collections.
//
// Riverpod wiring: the smart collections of the signed-in account, every change
// the screens can make to them, and the results of one collection.
//
// Two rules shape this file:
//   * the list of collections never runs a search. It only knows what the last
//     refresh of each collection recorded. A search runs when a collection is
//     opened or refreshed by the user, and at no other time;
//   * a collection that fixes its libraries keeps exactly those, whatever is
//     chosen for the rest of the app, and one that follows the app-wide choice
//     uses that choice as it is at the moment the search runs.

import 'dart:async';

import 'package:collection/collection.dart';
import 'package:flutter/foundation.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_store.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_transfer.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/search/search_results.controller.dart';
import 'package:immich_mobile/skylab/search/search_session.provider.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:logging/logging.dart';
import 'package:path_provider/path_provider.dart';
import 'package:uuid/uuid.dart';

final _log = Logger('SmartCollections');

/// Where smart collections are kept between launches.
final smartCollectionStoreProvider = Provider<SmartCollectionStore>(
  (ref) => FileSmartCollectionStore(getApplicationSupportDirectory),
);

/// The clock smart collections are stamped with. Overridable in tests.
final smartCollectionClockProvider = Provider<DateTime Function()>((ref) => DateTime.now);

/// Thrown when a change is asked for while no account is signed in, or while
/// the account is being switched.
class SmartCollectionsUnavailableException implements Exception {
  const SmartCollectionsUnavailableException();

  @override
  String toString() => 'SmartCollectionsUnavailableException';
}

@immutable
class SmartCollectionsState {
  /// The collections of the signed-in account, in the user's own order.
  final List<SmartCollection> collections;

  /// False until the stored collections of this account have been read.
  final bool loaded;

  /// Set when the stored collections could not simply be read.
  final SmartCollectionStoreProblem? problem;

  /// How many stored collections were left out because they were not valid.
  final int skipped;

  const SmartCollectionsState({this.collections = const [], required this.loaded, this.problem, this.skipped = 0});

  /// The collections as the screens list them: pinned ones first.
  List<SmartCollection> get ordered => inDisplayOrder(collections);

  SmartCollection? byId(String id) => collections.firstWhereOrNull((collection) => collection.id == id);

  /// False when nothing can be saved without overwriting data the app could not read.
  bool get canSave =>
      problem != SmartCollectionStoreProblem.newerVersion && problem != SmartCollectionStoreProblem.unreadable;

  SmartCollectionsState withCollections(List<SmartCollection> collections) =>
      SmartCollectionsState(collections: collections, loaded: loaded, problem: problem, skipped: skipped);
}

final smartCollectionsProvider = NotifierProvider<SmartCollectionsNotifier, SmartCollectionsState>(
  SmartCollectionsNotifier.new,
);

/// One collection of the signed-in account, or null when there is none with this ID.
final smartCollectionProvider = Provider.autoDispose.family<SmartCollection?, String>(
  (ref, id) => ref.watch(smartCollectionsProvider.select((state) => state.byId(id))),
);

class SmartCollectionsNotifier extends Notifier<SmartCollectionsState> {
  String? _accountKey;
  Completer<void> _ready = Completer<void>();

  /// Saves run one after the other, in the order the changes were made.
  Future<void> _saves = Future.value();

  @override
  SmartCollectionsState build() {
    final accountKey = ref.watch(skylabAccountKeyProvider);
    final store = ref.watch(smartCollectionStoreProvider);
    _accountKey = accountKey;
    _saves = Future.value();
    final ready = _ready = Completer<void>();
    // Whatever is still under way for this account must not touch the next one, or a notifier that is gone.
    ref.onDispose(() {
      _accountKey = null;
      _ready = Completer<void>()..complete();
    });

    if (accountKey == null) {
      ready.complete();
      return const SmartCollectionsState(loaded: true);
    }

    unawaited(
      store
          .read(accountKey)
          .then<StoredSmartCollections>(
            (stored) => stored,
            onError: (Object error, StackTrace stack) {
              _log.severe('Could not read the smart collections', error, stack);
              return const StoredSmartCollections(problem: SmartCollectionStoreProblem.unreadable);
            },
          )
          .then((stored) {
            // A read that belongs to an account that is no longer current is dropped.
            if (identical(_ready, ready)) {
              state = SmartCollectionsState(
                collections: stored.collections,
                loaded: true,
                problem: stored.problem,
                skipped: stored.skipped,
              );
            }
            ready.complete();
          }),
    );

    return const SmartCollectionsState(loaded: false);
  }

  /// Completes once the stored collections of the current account have been read.
  Future<void> get ready => _ready.future;

  DateTime _now() => ref.read(smartCollectionClockProvider)().toUtc();

  /// Applies [change] to the list and saves the outcome.
  ///
  /// [change] returns the new list, or null to leave everything as it is. The
  /// screens see the new list at once. If saving fails, the list is read again
  /// from the store, so the screens never show something that was not kept, and
  /// the failure is passed on to the caller.
  Future<void> _change(List<SmartCollection>? Function(List<SmartCollection> current) change) async {
    final ready = _ready;
    await ready.future;
    final accountKey = _accountKey;
    if (!identical(ready, _ready) || accountKey == null) {
      throw const SmartCollectionsUnavailableException();
    }
    if (!state.canSave) {
      throw SmartCollectionStoreException(state.problem!);
    }
    final changed = change(state.collections);
    if (changed == null) {
      return;
    }
    final next = List<SmartCollection>.unmodifiable(changed);
    state = state.withCollections(next);

    final store = ref.read(smartCollectionStoreProvider);
    final save = _saves.then((_) => store.write(accountKey, next));
    _saves = save.then<void>((_) {}, onError: (_) {});
    try {
      await save;
    } catch (error, stack) {
      _log.severe('Could not save the smart collections', error, stack);
      if (identical(ready, _ready)) {
        final stored = await store.read(accountKey);
        if (identical(ready, _ready)) {
          state = SmartCollectionsState(
            collections: stored.collections,
            loaded: true,
            problem: stored.problem,
            skipped: stored.skipped,
          );
        }
      }
      rethrow;
    }
  }

  /// Replaces the collection [id] with what [edit] makes of it. Returns the
  /// new version, the unchanged one when [edit] changed nothing, or null when
  /// there is no such collection.
  Future<SmartCollection?> _edit(String id, SmartCollection Function(SmartCollection collection) edit) async {
    SmartCollection? result;
    await _change((current) {
      final index = current.indexWhere((collection) => collection.id == id);
      if (index < 0) {
        return null;
      }
      final edited = result = edit(current[index]);
      return edited == current[index] ? null : ([...current]..[index] = edited);
    });
    return result;
  }

  static String _validName(String name) {
    final valid = normaliseCollectionName(name);
    if (valid == null) {
      throw ArgumentError.value(name, 'name', 'not a usable name for a smart collection');
    }
    return valid;
  }

  /// Saves a new collection at the end of the list.
  Future<SmartCollection> create({
    required String name,
    required SkylabQuery query,
    required CollectionLibraries libraries,
    bool pinned = false,
  }) async {
    final valid = _validName(name);
    late final SmartCollection created;
    await _change((current) {
      final now = _now();
      created = SmartCollection(
        id: const Uuid().v4(),
        name: valid,
        query: query.canonical,
        libraries: libraries,
        pinned: pinned,
        createdAt: now,
        updatedAt: now,
      );
      return [...current, created];
    });
    return created;
  }

  /// Changes the name, the search or the libraries of a collection.
  ///
  /// When the search or the libraries change, what the last refresh found no
  /// longer describes the collection and is forgotten.
  Future<SmartCollection?> update(String id, {String? name, SkylabQuery? query, CollectionLibraries? libraries}) async {
    final valid = name == null ? null : _validName(name);
    return _edit(id, (collection) {
      final edited = collection.copyWith(name: valid, query: query?.canonical, libraries: libraries);
      if (edited == collection) {
        return collection;
      }
      final sameResults = edited.definition == collection.definition;
      return edited.copyWith(updatedAt: _now(), cache: sameResults ? null : () => null);
    });
  }

  Future<SmartCollection?> rename(String id, String name) => update(id, name: name);

  /// Adds a copy of a collection right after it: same search, libraries and
  /// cover, not pinned, never refreshed. [copyName] makes the copy's name from
  /// the original's (by default the name followed by " copy").
  Future<SmartCollection?> duplicate(String id, {String Function(String name)? copyName}) async {
    SmartCollection? copy;
    await _change((current) {
      final index = current.indexWhere((collection) => collection.id == id);
      if (index < 0) {
        return null;
      }
      final original = current[index];
      // A name that would become too long keeps the original's and gets a number instead.
      final name = normaliseCollectionName((copyName ?? (name) => '$name copy')(original.name)) ?? original.name;
      final now = _now();
      final made = copy = SmartCollection(
        id: const Uuid().v4(),
        name: uniqueCollectionName(name, current.map((collection) => collection.name)),
        query: original.query,
        libraries: original.libraries,
        coverAssetId: original.coverAssetId,
        createdAt: now,
        updatedAt: now,
      );
      return [...current]..insert(index + 1, made);
    });
    return copy;
  }

  /// Removes a collection. Only the saved search goes: no asset is touched,
  /// because a collection never held any.
  Future<bool> delete(String id) async {
    var removed = false;
    await _change((current) {
      final remaining = current.where((collection) => collection.id != id).toList();
      removed = remaining.length != current.length;
      return removed ? remaining : null;
    });
    return removed;
  }

  /// Moves the collection shown at position [from] to position [to]. Both
  /// count in the order the screens show ([SmartCollectionsState.ordered]).
  ///
  /// Pinned collections stay ahead of the others: a move across that line
  /// changes the order within the collection's own group only.
  Future<void> reorder(int from, int to) => _change((current) {
    final shown = inDisplayOrder(current);
    if (from < 0 || from >= shown.length || to < 0 || to >= shown.length || from == to) {
      return null;
    }
    shown.insert(to, shown.removeAt(from));
    return inDisplayOrder(shown);
  });

  Future<SmartCollection?> setPinned(String id, bool pinned) => _edit(
    id,
    (collection) => collection.pinned == pinned ? collection : collection.copyWith(pinned: pinned, updatedAt: _now()),
  );

  /// Sets the cover the user chose, or with null returns to the automatic cover.
  Future<SmartCollection?> setCover(String id, String? assetId) async {
    if (assetId != null && !isCollectionIdentifier(assetId)) {
      throw ArgumentError.value(assetId, 'assetId');
    }
    return _edit(
      id,
      (collection) => collection.coverAssetId == assetId
          ? collection
          : collection.copyWith(coverAssetId: () => assetId, updatedAt: _now()),
    );
  }

  /// Remembers what a successful refresh of a collection found. This is not a
  /// change the user made, so failing to save it is only logged.
  ///
  /// [of] is the definition the search ran with. A result for a definition the
  /// collection no longer has says nothing about it and is dropped.
  Future<void> recordRefresh(String id, SmartCollectionCache cache, {SmartCollectionDefinition? of}) async {
    try {
      await _edit(
        id,
        (collection) => collection.cache == cache || (of != null && collection.definition != of)
            ? collection
            : collection.copyWith(cache: () => cache),
      );
    } catch (error, stack) {
      _log.warning('Could not remember the result of refreshing a smart collection', error, stack);
    }
  }

  /// Adds the collections of an export file. Nothing is added when the file as
  /// a whole is not acceptable; the result says what happened either way.
  Future<SmartCollectionImport> importText(String text) async {
    late final SmartCollectionImport result;
    await _change((current) {
      result = parseSmartCollectionImport(
        text,
        existingNames: current.map((collection) => collection.name),
        now: _now(),
      );
      return result.collections.isEmpty ? null : [...current, ...result.collections];
    });
    return result;
  }

  /// The definitions of all collections as the text of an export file.
  Future<String> exportText() async {
    await ready;
    return exportSmartCollections(state.ordered, now: _now());
  }
}

/// The results of one smart collection.
///
/// Creating it runs the collection's search; nothing else in the app does. It
/// starts again when the collection's search or libraries change, and when the
/// libraries it covers change under it (the app-wide choice for a collection
/// that follows it, or a partner who stopped sharing). Each successful run is
/// recorded on the collection, for the list screen to show.
final smartCollectionResultsProvider = StateNotifierProvider.autoDispose
    .family<SearchResultsController, SearchResultsState, String>((ref, collectionId) {
      final definition = ref.watch(smartCollectionsProvider.select((state) => state.byId(collectionId)?.definition));
      final fixed = definition?.libraries.fixedScope;
      LibraryScope pick(LibraryPreferences prefs) => fixed ?? prefs.global;

      // The libraries the current search was started with, to notice when they stop being right.
      ResolvedLibraryScope? used;
      var asked = 0;
      var answered = 0;
      final resolveScope = skylabScopeResolver(ref, pick);
      final controller = SearchResultsController(
        executor: ref.watch(skylabSearchExecutorProvider),
        now: ref.watch(smartCollectionClockProvider),
        resolveScope: ({required bool refreshPartners}) async {
          final call = ++asked;
          final resolved = await resolveScope(refreshPartners: refreshPartners);
          if (call == asked) {
            used = resolved;
            answered = call;
          }
          return resolved;
        },
      );
      if (definition == null) {
        return controller;
      }

      void runAgainIfLibrariesChanged() {
        final before = used;
        if (before == null || answered != asked) {
          // A search is working out its libraries right now: it will use the current ones.
          return;
        }
        final now = resolveLibraryScope(
          pick(ref.read(skylabLibraryPrefsProvider).prefs),
          ownUserId: ref.read(currentUserProvider)?.id ?? '',
          directory: ref.read(skylabLibraryDirectoryProvider),
        );
        if (now.invalidatesResultsOf(before)) {
          unawaited(controller.run(definition.query));
        }
      }

      if (fixed == null) {
        ref.listen(
          skylabLibraryPrefsProvider.select((state) => state.prefs.global),
          (_, _) => runAgainIfLibrariesChanged(),
        );
      }
      ref.listen(skylabLibraryDirectoryProvider, (_, _) => runAgainIfLibrariesChanged());

      controller.addListener((results) {
        final refreshedAt = results.refreshedAt;
        if (results.isLoading ||
            refreshedAt == null ||
            results.status.hasFailed ||
            results.status.problem != ScopeProblem.none) {
          return;
        }
        final exact = results.exactCount;
        final found = results.assets.length;
        unawaited(
          ref
              .read(smartCollectionsProvider.notifier)
              .recordRefresh(
                collectionId,
                SmartCollectionCache(
                  refreshedAt: refreshedAt,
                  // Without an exact count only what was found is known: "at least" that many.
                  count: exact ?? (found > 0 ? found : null),
                  countIsExact: exact != null,
                  previewAssetIds: results.assets.take(smartCollectionPreviewCount).map((asset) => asset.id),
                ),
                of: definition,
              ),
        );
      }, fireImmediately: false);

      unawaited(controller.run(definition.query));
      return controller;
    });
