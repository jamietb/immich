// SL-005 – the relevance setting new searches start with.
//
// A person's own default, per server and account, in a small JSON file next to the fork's
// other two (library choices, smart collections) and for the same reasons: no database
// migration in the fork, and nothing an upstream merge can disturb. Saved searches do not
// read it: each keeps the setting it was saved with.
//
// File format, version 1:
//   {"version": 1, "accounts": {"<server>|<user id>": {"relevance": <RelevanceSettings>}}}
//
// A file that cannot be read, or an entry this version does not understand, means "no default
// of one's own": new searches then start with [RelevanceSettings.standard].

import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:logging/logging.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

abstract interface class RelevanceDefaultStore {
  /// The default stored for [accountKey], or null when none was ever chosen.
  Future<RelevanceSettings?> read(String accountKey);

  Future<void> write(String accountKey, RelevanceSettings settings);
}

/// Keeps defaults in memory only. For tests.
class MemoryRelevanceDefaultStore implements RelevanceDefaultStore {
  final Map<String, RelevanceSettings> _settings = {};

  @override
  Future<RelevanceSettings?> read(String accountKey) async => _settings[accountKey];

  @override
  Future<void> write(String accountKey, RelevanceSettings settings) async => _settings[accountKey] = settings;
}

class FileRelevanceDefaultStore implements RelevanceDefaultStore {
  static const fileName = 'search_preferences.json';
  static const _version = 1;

  final Future<Directory> Function() _directory;
  final _log = Logger('FileRelevanceDefaultStore');

  /// Serialises reads and writes so two saves cannot interleave.
  Future<void> _queue = Future.value();

  FileRelevanceDefaultStore(this._directory);

  Future<File> _file() async {
    final directory = Directory(p.join((await _directory()).path, 'skylab'));
    await directory.create(recursive: true);
    return File(p.join(directory.path, fileName));
  }

  /// The accounts of the file, or null when it was written by a newer version of the app:
  /// that file is left as it is.
  Future<Map<String, Object?>?> _readAccounts() async {
    try {
      final file = await _file();
      if (!file.existsSync()) {
        return {};
      }
      final json = jsonDecode(await file.readAsString());
      if (json is Map && json['version'] is int && (json['version'] as int) > _version) {
        return null;
      }
      if (json is Map && json['accounts'] is Map) {
        return Map<String, Object?>.from(json['accounts'] as Map);
      }
    } catch (error, stack) {
      _log.warning('Could not read the stored search preferences', error, stack);
    }
    return {};
  }

  Future<T> _enqueue<T>(Future<T> Function() action) {
    final result = _queue.then((_) => action());
    _queue = result.then<void>((_) {}, onError: (_) {});
    return result;
  }

  @override
  Future<RelevanceSettings?> read(String accountKey) => _enqueue(() async {
    final entry = (await _readAccounts())?[accountKey];
    return entry is Map ? RelevanceSettings.fromJson(entry['relevance']) : null;
  });

  @override
  Future<void> write(String accountKey, RelevanceSettings settings) => _enqueue(() async {
    final accounts = await _readAccounts();
    if (accounts == null) {
      // A newer version's file: not this version's to rewrite.
      return;
    }
    accounts[accountKey] = {'relevance': settings.toJson()};
    final file = await _file();
    final temporary = File('${file.path}.tmp');
    await temporary.writeAsString(jsonEncode({'version': _version, 'accounts': accounts}), flush: true);
    await temporary.rename(file.path);
  });
}

final skylabRelevanceDefaultStoreProvider = Provider<RelevanceDefaultStore>(
  (ref) => FileRelevanceDefaultStore(getApplicationSupportDirectory),
);

/// The relevance setting new searches start with: the person's own, or the standard one
/// until that has been read and when there is none.
final skylabRelevanceDefaultProvider = NotifierProvider<RelevanceDefaultNotifier, RelevanceSettings>(
  RelevanceDefaultNotifier.new,
);

class RelevanceDefaultNotifier extends Notifier<RelevanceSettings> {
  final _log = Logger('RelevanceDefaultNotifier');
  String? _accountKey;

  @override
  RelevanceSettings build() {
    final accountKey = ref.watch(skylabAccountKeyProvider);
    _accountKey = accountKey;
    if (accountKey != null) {
      final store = ref.watch(skylabRelevanceDefaultStoreProvider);
      unawaited(
        store.read(accountKey).then<RelevanceSettings?>((stored) => stored, onError: (_) => null).then((stored) {
          // Another account may have signed in meanwhile, or a default may have been chosen.
          if (stored != null && _accountKey == accountKey && state == RelevanceSettings.standard) {
            state = stored;
          }
        }),
      );
    }
    return RelevanceSettings.standard;
  }

  /// Makes [settings] what new searches start with. It is in force at once; if it cannot be
  /// stored it lasts until the app is closed.
  Future<void> set(RelevanceSettings settings) async {
    state = settings;
    final accountKey = _accountKey;
    if (accountKey == null) {
      return;
    }
    try {
      await ref.read(skylabRelevanceDefaultStoreProvider).write(accountKey, settings);
    } catch (error, stack) {
      _log.warning('Could not store the relevance setting for new searches', error, stack);
    }
  }
}
