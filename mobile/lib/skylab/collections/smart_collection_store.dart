// SL-003 – Saved Searches and Smart Collections.
//
// Keeps the smart collections of each account in a small JSON file in the
// app's own support directory, next to the library choices and for the same
// reasons: no database migration in the fork, and nothing upstream merges can
// disturb. Nothing is sent anywhere: smart collections exist on this device only.
//
// File format, version 1:
//
//   {"version": 1,
//    "accounts": {"<server>|<user id>": {"collections": [<SmartCollection>, …],
//                                        "unreadable": [<anything>, …]}}}
//
// The order of `collections` is the user's order. `unreadable` holds entries
// that could not be understood when the file was last read. They are carried
// along untouched instead of being thrown away, and tried again on every read.
//
// Rules for a file that is not as expected:
//   * a newer `version` than this app knows is left exactly as it is, and
//     nothing is written until the app has been updated;
//   * a file that cannot be read at all (an I/O error) is treated the same way;
//   * a file that is not valid (not JSON, wrong shape) is renamed to
//     `smart_collections.json.corrupt-<timestamp>` and a fresh one is started;
//   * one invalid collection in an otherwise good file is skipped and counted.

import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:logging/logging.dart';
import 'package:path/path.dart' as p;

/// Why the stored collections are not simply what was last saved.
enum SmartCollectionStoreProblem {
  /// The file was not valid. It was kept aside and the list starts empty.
  damaged,

  /// The file was written by a newer version of the app. It is left untouched
  /// and nothing can be saved.
  newerVersion,

  /// The file could not be read. It is left untouched and nothing can be saved.
  unreadable,
}

/// What a store holds for one account.
@immutable
class StoredSmartCollections {
  /// The collections in the user's order.
  final List<SmartCollection> collections;

  /// How many stored entries were left out because they were not valid.
  final int skipped;

  final SmartCollectionStoreProblem? problem;

  const StoredSmartCollections({this.collections = const [], this.skipped = 0, this.problem});

  /// False when saving would overwrite something this app could not read.
  bool get canSave =>
      problem != SmartCollectionStoreProblem.newerVersion && problem != SmartCollectionStoreProblem.unreadable;
}

/// Thrown by [SmartCollectionStore.write] when saving would destroy data the app could not read.
class SmartCollectionStoreException implements Exception {
  final SmartCollectionStoreProblem problem;

  const SmartCollectionStoreException(this.problem);

  @override
  String toString() => 'SmartCollectionStoreException(${problem.name})';
}

abstract interface class SmartCollectionStore {
  /// The collections stored for [accountKey]. Never throws.
  Future<StoredSmartCollections> read(String accountKey);

  /// Replaces the collections of [accountKey] with [collections], in that order.
  /// Other accounts are not touched.
  ///
  /// Throws a [SmartCollectionStoreException] when the stored data cannot be
  /// replaced safely, and whatever the file system throws when writing fails.
  Future<void> write(String accountKey, List<SmartCollection> collections);
}

/// Keeps collections in memory only. Used in tests and as a fallback.
class MemorySmartCollectionStore implements SmartCollectionStore {
  final Map<String, List<SmartCollection>> _collections = {};

  @override
  Future<StoredSmartCollections> read(String accountKey) async =>
      StoredSmartCollections(collections: List.unmodifiable(_collections[accountKey] ?? const []));

  @override
  Future<void> write(String accountKey, List<SmartCollection> collections) async =>
      _collections[accountKey] = List.of(collections);
}

/// The file as it was found, narrowed to one account.
class _Loaded {
  /// Every account's raw data. Other accounts are written back exactly as read.
  final Map<String, Object?> accounts;
  final List<SmartCollection> collections;

  /// Raw entries of this account that are not valid collections.
  final List<Object?> unreadable;
  final SmartCollectionStoreProblem? problem;

  /// False when a damaged file is still in place because it could not be moved.
  final bool safeToReplace;

  const _Loaded({
    this.accounts = const {},
    this.collections = const [],
    this.unreadable = const [],
    this.problem,
    this.safeToReplace = true,
  });
}

class FileSmartCollectionStore implements SmartCollectionStore {
  static const fileName = 'smart_collections.json';
  static const currentVersion = 1;

  final Future<Directory> Function() _directory;
  final DateTime Function() _now;
  final _log = Logger('FileSmartCollectionStore');

  /// Serialises reads and writes so two saves cannot interleave.
  Future<void> _queue = Future.value();

  FileSmartCollectionStore(this._directory, {this._now = DateTime.now});

  Future<File> _file() async {
    final directory = Directory(p.join((await _directory()).path, 'skylab'));
    await directory.create(recursive: true);
    return File(p.join(directory.path, fileName));
  }

  Future<T> _enqueue<T>(Future<T> Function() action) {
    final result = _queue.then((_) => action());
    _queue = result.then<void>((_) {}, onError: (_) {});
    return result;
  }

  /// Brings a document written by an older version of the app to the current
  /// shape. Returns null when [document] is not a document of [version].
  ///
  /// There is only version 1 so far. A later version adds a case here that
  /// rewrites the older shape, and the next save stores it under the new number.
  Map<String, Object?>? _migrate(Map<Object?, Object?> document, int version) {
    switch (version) {
      case 1:
        final accounts = document['accounts'] ?? const <String, Object?>{};
        if (accounts is! Map || accounts.keys.any((key) => key is! String)) {
          return null;
        }
        return {'version': currentVersion, 'accounts': Map<String, Object?>.from(accounts)};
      default:
        return null;
    }
  }

  /// Puts a file that cannot be used out of the way without deleting it.
  ///
  /// With [copy] the file itself stays (other accounts in it are fine) and a
  /// copy is kept. Returns whether the damaged content is now safe.
  Future<bool> _keepAside(File file, {bool copy = false}) async {
    final stamp = _now().toUtc().toIso8601String().replaceAll(RegExp(r'[-:]|\.\d+'), '');
    try {
      var target = '${file.path}.corrupt-$stamp';
      for (var attempt = 2; File(target).existsSync(); attempt++) {
        target = '${file.path}.corrupt-$stamp-$attempt';
      }
      if (copy) {
        await file.copy(target);
      } else {
        await file.rename(target);
      }
      _log.warning('The stored smart collections were damaged. The file was kept as ${p.basename(target)}');
      return true;
    } catch (error, stack) {
      _log.severe('Could not keep the damaged smart collections file aside', error, stack);
      return false;
    }
  }

  Future<_Loaded> _load(String accountKey) async {
    final file = await _file();
    if (!file.existsSync()) {
      return const _Loaded();
    }

    final List<int> bytes;
    try {
      bytes = await file.readAsBytes();
    } catch (error, stack) {
      _log.severe('Could not read the stored smart collections', error, stack);
      return const _Loaded(problem: SmartCollectionStoreProblem.unreadable, safeToReplace: false);
    }

    Future<_Loaded> damaged() async =>
        _Loaded(problem: SmartCollectionStoreProblem.damaged, safeToReplace: await _keepAside(file));

    final Object? document;
    try {
      document = jsonDecode(utf8.decode(bytes));
    } on FormatException {
      return damaged();
    }
    final version = document is Map ? document['version'] : null;
    if (document is! Map || version is! int || version < 1) {
      return damaged();
    }
    if (version > currentVersion) {
      _log.warning('The stored smart collections have version $version, newer than this app understands');
      return const _Loaded(problem: SmartCollectionStoreProblem.newerVersion, safeToReplace: false);
    }
    final accounts = _migrate(document, version)?['accounts'] as Map<String, Object?>?;
    if (accounts == null) {
      return damaged();
    }

    final entry = accounts[accountKey];
    if (entry == null) {
      return _Loaded(accounts: accounts);
    }
    final rawCollections = entry is Map ? entry['collections'] ?? const <Object?>[] : null;
    final rawUnreadable = entry is Map ? entry['unreadable'] ?? const <Object?>[] : null;
    if (rawCollections is! List || rawUnreadable is! List) {
      // Only this account's part is damaged. A copy of the whole file is kept,
      // and the other accounts stay where they are.
      final kept = await _keepAside(file, copy: true);
      if (kept) {
        accounts.remove(accountKey);
        try {
          await _replace(file, accounts);
        } catch (error, stack) {
          _log.warning('Could not remove the damaged part of the smart collections file', error, stack);
        }
      }
      return _Loaded(accounts: accounts, problem: SmartCollectionStoreProblem.damaged, safeToReplace: kept);
    }

    final collections = <SmartCollection>[];
    final unreadable = <Object?>[];
    final seen = <String>{};
    for (final raw in [...rawCollections, ...rawUnreadable]) {
      final collection = SmartCollection.fromJson(raw);
      if (collection != null && seen.add(collection.id)) {
        collections.add(collection);
      } else {
        unreadable.add(raw);
      }
    }
    if (unreadable.isNotEmpty) {
      _log.warning('${unreadable.length} stored smart collections are not valid and were skipped');
    }
    return _Loaded(accounts: accounts, collections: collections, unreadable: unreadable);
  }

  /// Writes [accounts] next to [file] and renames the result over it, so a
  /// crash half-way leaves the old file whole.
  Future<void> _replace(File file, Map<String, Object?> accounts) async {
    final temporary = File('${file.path}.tmp');
    await temporary.writeAsString(jsonEncode({'version': currentVersion, 'accounts': accounts}), flush: true);
    await temporary.rename(file.path);
  }

  @override
  Future<StoredSmartCollections> read(String accountKey) => _enqueue(() async {
    try {
      final loaded = await _load(accountKey);
      return StoredSmartCollections(
        collections: List.unmodifiable(loaded.collections),
        skipped: loaded.unreadable.length,
        // A damaged file that could not be moved is still in the way of saving.
        problem: loaded.problem == SmartCollectionStoreProblem.damaged && !loaded.safeToReplace
            ? SmartCollectionStoreProblem.unreadable
            : loaded.problem,
      );
    } catch (error, stack) {
      _log.severe('Could not read the stored smart collections', error, stack);
      return const StoredSmartCollections(problem: SmartCollectionStoreProblem.unreadable);
    }
  });

  @override
  Future<void> write(String accountKey, List<SmartCollection> collections) => _enqueue(() async {
    final loaded = await _load(accountKey);
    if (!loaded.safeToReplace) {
      throw SmartCollectionStoreException(loaded.problem ?? SmartCollectionStoreProblem.unreadable);
    }
    final accounts = Map<String, Object?>.of(loaded.accounts);
    accounts[accountKey] = {
      'collections': [for (final collection in collections) collection.toJson()],
      if (loaded.unreadable.isNotEmpty) 'unreadable': loaded.unreadable,
    };
    await _replace(await _file(), accounts);
  });
}
