// SL-003 – Saved Searches and Smart Collections: export and import.
//
// Smart collections are not synchronised anywhere. To move them to another
// device, or to keep a backup, the user exports them to a file and imports that
// file again. Both directions are pure functions of text, so every rule can be
// unit tested.
//
// Export format, version 1 (UTF-8 JSON):
//
//   {"format": "skylab-smart-collections",
//    "version": 1,
//    "exportedAt": "<ISO 8601, UTC>",
//    "collections": [
//      {"name": "<1 to 80 characters>",
//       "query": <SkylabQuery>,
//       "scope": {"follow": true} | {"libraries": <LibraryScope>},
//       "pinned": true | false,
//       "coverAssetId": "<asset ID>"        (only when the user chose a cover)
//      }, …]}
//
// What a file never contains: collection IDs, cached counts, covers that were
// picked automatically, refresh times, the account, the server address,
// credentials or anything else about the user. It does contain the opaque
// server identifiers that are part of a definition (people, albums, the owners
// of fixed libraries, a chosen cover). On another server or account those may
// refer to nothing; the collection is then simply empty until it is edited.
//
// Import rules. Nothing is stored unless the file as a whole is acceptable:
//   * at most 1 MB, valid JSON, the right `format`, a `version` this app knows,
//     at most 500 collections;
//   * every collection is checked strictly. One that is not valid is left out
//     and reported; the others are still imported;
//   * an imported collection gets a new ID, fresh timestamps, no cache, and a
//     name that is not in use ("Receipts (2)"). Importing never overwrites, so
//     importing the same file twice makes copies;
//   * keys this version does not know are ignored and never stored.

import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:uuid/uuid.dart';

const smartCollectionsExportFormat = 'skylab-smart-collections';
const smartCollectionsExportVersion = 1;

/// The largest file an import accepts, in bytes.
const smartCollectionsImportMaxBytes = 1048576;

/// The most collections one file may hold.
const smartCollectionsImportMaxCount = 500;

/// The definitions of [collections] as the text of an export file.
String exportSmartCollections(Iterable<SmartCollection> collections, {required DateTime now}) =>
    const JsonEncoder.withIndent('  ').convert({
      'format': smartCollectionsExportFormat,
      'version': smartCollectionsExportVersion,
      'exportedAt': now.toUtc().toIso8601String(),
      'collections': [
        for (final collection in collections)
          {
            'name': collection.name,
            'query': collection.query.toJson(),
            'scope': collection.libraries.toJson(),
            'pinned': collection.pinned,
            if (collection.coverAssetId != null) 'coverAssetId': collection.coverAssetId,
          },
      ],
    });

/// Why a file cannot be imported at all.
enum SmartCollectionImportError {
  /// Larger than [smartCollectionsImportMaxBytes].
  tooLarge,

  /// Not JSON.
  notJson,

  /// JSON, but not an export of smart collections.
  wrongFormat,

  /// Exported by a newer version of the app.
  newerVersion,

  /// More than [smartCollectionsImportMaxCount] collections.
  tooMany,
}

/// Why one collection of a file was left out.
enum SmartCollectionImportIssue {
  /// Not a collection at all.
  notACollection,

  /// The name is missing, empty or too long.
  name,

  /// The search conditions are missing or not valid.
  query,

  /// The libraries are missing or not valid.
  libraries,

  /// Another part (pinned, cover) is not valid.
  other,
}

@immutable
class SmartCollectionImportProblem {
  /// The position of the collection in the file, counted from 1.
  final int position;

  /// The collection's name, when it could be read.
  final String? name;
  final SmartCollectionImportIssue issue;

  const SmartCollectionImportProblem({required this.position, required this.issue, this.name});

  @override
  bool operator ==(Object other) =>
      other is SmartCollectionImportProblem && other.position == position && other.name == name && other.issue == issue;

  @override
  int get hashCode => Object.hash(position, name, issue);

  @override
  String toString() => 'SmartCollectionImportProblem(#$position ${issue.name})';
}

/// What importing a file would add, or did add.
@immutable
class SmartCollectionImport {
  /// The collections to add, in the order of the file.
  final List<SmartCollection> collections;

  /// The collections of the file that were left out, and why.
  final List<SmartCollectionImportProblem> problems;

  /// Set when the file as a whole cannot be used. [collections] is then empty.
  final SmartCollectionImportError? error;

  const SmartCollectionImport({this.collections = const [], this.problems = const [], this.error});

  const SmartCollectionImport.failed(SmartCollectionImportError this.error)
    : collections = const [],
      problems = const [];
}

/// Reads the [text] of an export file.
///
/// Nothing is stored here: the result says what would be added. [existingNames]
/// are the names already in use, which imported collections must not repeat.
SmartCollectionImport parseSmartCollectionImport(
  String text, {
  required Iterable<String> existingNames,
  required DateTime now,
  String Function()? newId,
}) {
  // A string never has more UTF-16 units than UTF-8 bytes, so the cheap test comes first.
  if (text.length > smartCollectionsImportMaxBytes || utf8.encode(text).length > smartCollectionsImportMaxBytes) {
    return const SmartCollectionImport.failed(SmartCollectionImportError.tooLarge);
  }

  final Object? document;
  try {
    document = jsonDecode(text);
  } on FormatException {
    return const SmartCollectionImport.failed(SmartCollectionImportError.notJson);
  }
  if (document is! Map || document['format'] != smartCollectionsExportFormat) {
    return const SmartCollectionImport.failed(SmartCollectionImportError.wrongFormat);
  }
  final version = document['version'];
  final entries = document['collections'];
  if (version is! int || version < 1 || entries is! List) {
    return const SmartCollectionImport.failed(SmartCollectionImportError.wrongFormat);
  }
  if (version > smartCollectionsExportVersion) {
    return const SmartCollectionImport.failed(SmartCollectionImportError.newerVersion);
  }
  if (entries.length > smartCollectionsImportMaxCount) {
    return const SmartCollectionImport.failed(SmartCollectionImportError.tooMany);
  }

  final makeId = newId ?? const Uuid().v4;
  final names = existingNames.toList();
  final collections = <SmartCollection>[];
  final problems = <SmartCollectionImportProblem>[];

  for (var index = 0; index < entries.length; index++) {
    final entry = entries[index];
    final name = entry is Map ? normaliseCollectionName(entry['name']) : null;
    void reject(SmartCollectionImportIssue issue) =>
        problems.add(SmartCollectionImportProblem(position: index + 1, issue: issue, name: name));

    if (entry is! Map) {
      reject(SmartCollectionImportIssue.notACollection);
      continue;
    }
    if (name == null) {
      reject(SmartCollectionImportIssue.name);
      continue;
    }
    final query = SkylabQuery.fromJson(entry['query']);
    if (query == null) {
      reject(SmartCollectionImportIssue.query);
      continue;
    }
    final libraries = CollectionLibraries.fromJson(entry['scope']);
    if (libraries == null) {
      reject(SmartCollectionImportIssue.libraries);
      continue;
    }
    final pinned = entry['pinned'];
    final cover = entry['coverAssetId'];
    if ((pinned != null && pinned is! bool) || (cover != null && !isCollectionIdentifier(cover))) {
      reject(SmartCollectionImportIssue.other);
      continue;
    }

    final unique = uniqueCollectionName(name, names);
    names.add(unique);
    collections.add(
      SmartCollection(
        id: makeId(),
        name: unique,
        query: query,
        libraries: libraries,
        pinned: pinned == true,
        coverAssetId: cover as String?,
        createdAt: now,
        updatedAt: now,
      ),
    );
  }

  return SmartCollectionImport(collections: List.unmodifiable(collections), problems: List.unmodifiable(problems));
}
