// SL-001 / SL-002 – library choices.
//
// Remembers the chosen libraries per server and account, in a small JSON file
// in the app's own support directory. It is kept apart from upstream's store so
// the fork adds no database migration and upstream merges cannot disturb it.
//
// File format, version 2: {"version": 2, "accounts": {"<server>|<user id>": <LibraryPreferences>}}.
// Version 1 (release 001) stored a bare search scope per account; it is read
// as that account's search choice and rewritten in the new shape on the next save.

import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:logging/logging.dart';
import 'package:path/path.dart' as p;

/// Identifies one account on one server.
///
/// The server part is the URL the user signed in with, which stays the same when
/// the app switches between a local and an external endpoint for the same server.
String libraryScopeAccountKey({required String? serverUrl, required String userId}) {
  final server = (serverUrl ?? '').trim().toLowerCase().replaceFirst(RegExp(r'/+$'), '');
  return '$server|$userId';
}

abstract interface class LibraryScopeStore {
  /// The stored choices for [accountKey], or null when nothing was ever chosen.
  Future<LibraryPreferences?> read(String accountKey);

  Future<void> write(String accountKey, LibraryPreferences preferences);
}

/// Keeps choices in memory only. Used in tests and as a fallback.
class MemoryLibraryScopeStore implements LibraryScopeStore {
  final Map<String, LibraryPreferences> _preferences = {};

  @override
  Future<LibraryPreferences?> read(String accountKey) async => _preferences[accountKey];

  @override
  Future<void> write(String accountKey, LibraryPreferences preferences) async => _preferences[accountKey] = preferences;
}

class FileLibraryScopeStore implements LibraryScopeStore {
  static const _fileName = 'library_scope.json';
  static const _version = 2;

  final Future<Directory> Function() _directory;
  final _log = Logger('FileLibraryScopeStore');

  /// Serialises reads and writes so two saves cannot interleave.
  Future<void> _queue = Future.value();

  FileLibraryScopeStore(this._directory);

  Future<File> _file() async {
    final directory = Directory(p.join((await _directory()).path, 'skylab'));
    await directory.create(recursive: true);
    return File(p.join(directory.path, _fileName));
  }

  Future<Map<String, Object?>> _readAccounts() async {
    try {
      final file = await _file();
      if (!file.existsSync()) {
        return {};
      }
      final json = jsonDecode(await file.readAsString());
      if (json is Map && json['accounts'] is Map) {
        return Map<String, Object?>.from(json['accounts'] as Map);
      }
    } catch (error, stack) {
      // A damaged file means "nothing chosen yet": the app falls back to the default scope.
      _log.warning('Could not read the stored library choices', error, stack);
    }
    return {};
  }

  Future<T> _enqueue<T>(Future<T> Function() action) {
    final result = _queue.then((_) => action());
    _queue = result.then<void>((_) {}, onError: (_) {});
    return result;
  }

  @override
  Future<LibraryPreferences?> read(String accountKey) =>
      _enqueue(() async => LibraryPreferences.fromJson((await _readAccounts())[accountKey]));

  @override
  Future<void> write(String accountKey, LibraryPreferences preferences) => _enqueue(() async {
    final accounts = await _readAccounts();
    accounts[accountKey] = preferences.toJson();
    final file = await _file();
    final temporary = File('${file.path}.tmp');
    await temporary.writeAsString(jsonEncode({'version': _version, 'accounts': accounts}), flush: true);
    await temporary.rename(file.path);
  });
}
