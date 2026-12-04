// SL-003 – Saved Searches and Smart Collections.
//
// A smart collection is a saved search: a name, a query and a choice of
// libraries. It is not an album and holds no photos. What it shows is worked
// out again every time it is opened, so deleting one can never touch an asset.
//
// A collection has two clearly separated parts:
//   * the definition, which the user made and which can be exported;
//   * a cache of what the last successful refresh found (count, time, a few
//     asset IDs for an automatic cover). The cache only saves the list screen
//     from running searches. It is never exported and may be lost at any time.
//
// Pure data: nothing here talks to Riverpod, the database or the network.

import 'package:collection/collection.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/widgets.dart' show StringCharacters;
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

/// The longest name a smart collection may have, in characters as the user sees them.
const smartCollectionNameMaxLength = 80;

/// How many of the first results are remembered for an automatic cover.
const smartCollectionPreviewCount = 4;

const _maxOwners = 200;
final _identifier = RegExp(r'^[A-Za-z0-9_-]{1,64}$');

/// Whether [value] looks like an identifier the app or the server made.
bool isCollectionIdentifier(Object? value) => value is String && _identifier.hasMatch(value);

bool _hasControlCharacter(String text) => text.runes.any((rune) => rune < 0x20 || (rune >= 0x7f && rune < 0xa0));

/// The name as it is stored: trimmed, 1 to [smartCollectionNameMaxLength]
/// characters, on one line. Null when [value] cannot be used as a name.
String? normaliseCollectionName(Object? value) {
  if (value is! String) {
    return null;
  }
  final name = value.trim();
  if (name.isEmpty || name.characters.length > smartCollectionNameMaxLength || _hasControlCharacter(name)) {
    return null;
  }
  return name;
}

/// [name], or [name] with " (2)", " (3)" … added, so that it differs from every
/// name in [taken]. Upper and lower case are not told apart.
String uniqueCollectionName(String name, Iterable<String> taken) {
  String key(String value) => value.trim().toLowerCase();
  final used = {for (final other in taken) key(other)};
  if (!used.contains(key(name))) {
    return name;
  }
  for (var number = 2; ; number++) {
    final suffix = ' ($number)';
    final room = smartCollectionNameMaxLength - suffix.length;
    final candidate = '${name.characters.take(room).toString().trimRight()}$suffix';
    if (!used.contains(key(candidate))) {
      return candidate;
    }
  }
}

/// Which libraries a smart collection covers.
///
/// There are exactly two cases, and they are different classes so that one can
/// never be read as the other: a collection either follows whatever the user
/// chooses for the whole app, or it always covers the libraries fixed here.
@immutable
sealed class CollectionLibraries {
  const CollectionLibraries();

  /// Covers the libraries chosen for the whole app, whatever they are when the collection is opened.
  const factory CollectionLibraries.followApp() = FollowAppLibraries;

  /// Always covers [scope]. A change of the app-wide choice does not affect it.
  const factory CollectionLibraries.fixed(LibraryScope scope) = FixedLibraries;

  bool get followsApp => this is FollowAppLibraries;

  /// The fixed libraries, or null when the collection follows the app-wide choice.
  LibraryScope? get fixedScope => switch (this) {
    FollowAppLibraries() => null,
    FixedLibraries(:final scope) => scope,
  };

  /// `{"follow": true}` or `{"libraries": <LibraryScope>}`.
  Map<String, Object?> toJson() => switch (this) {
    FollowAppLibraries() => {'follow': true},
    FixedLibraries(:final scope) => {'libraries': scope.toJson()},
  };

  /// Parses what [toJson] wrote. Null for anything else: a collection whose
  /// libraries are unclear must not be guessed into covering more than was chosen.
  static CollectionLibraries? fromJson(Object? json) {
    if (json is! Map) {
      return null;
    }
    final hasFollow = json.containsKey('follow');
    final hasLibraries = json.containsKey('libraries');
    if (hasFollow == hasLibraries) {
      return null;
    }
    if (hasFollow) {
      return json['follow'] == true ? const FollowAppLibraries() : null;
    }
    final scope = LibraryScope.fromJson(json['libraries']);
    if (scope == null) {
      return null;
    }
    if (scope.mode == LibraryScopeMode.custom &&
        (scope.ownerIds.isEmpty ||
            scope.ownerIds.length > _maxOwners ||
            !scope.ownerIds.every(isCollectionIdentifier))) {
      return null;
    }
    return FixedLibraries(scope);
  }
}

class FollowAppLibraries extends CollectionLibraries {
  const FollowAppLibraries();

  @override
  bool operator ==(Object other) => other is FollowAppLibraries;

  @override
  int get hashCode => (FollowAppLibraries).hashCode;

  @override
  String toString() => 'CollectionLibraries.followApp';
}

class FixedLibraries extends CollectionLibraries {
  final LibraryScope scope;

  const FixedLibraries(this.scope);

  @override
  bool operator ==(Object other) => other is FixedLibraries && other.scope == scope;

  @override
  int get hashCode => Object.hash(FixedLibraries, scope);

  @override
  String toString() => 'CollectionLibraries.fixed($scope)';
}

/// What defines the results of a smart collection. Two collections with equal
/// definitions find the same assets.
typedef SmartCollectionDefinition = ({SkylabQuery query, CollectionLibraries libraries});

/// What the last successful refresh of a smart collection found.
///
/// Not part of the definition and never exported.
@immutable
class SmartCollectionCache {
  /// When the collection was last refreshed successfully (UTC).
  final DateTime refreshedAt;

  /// The number of results at that time, or null when it is not known at all.
  final int? count;

  /// Whether [count] is the exact number of matches. When false, [count] is
  /// only how many had been found: there may be more.
  final bool countIsExact;

  /// The first results, at most [smartCollectionPreviewCount], for an automatic cover.
  final List<String> previewAssetIds;

  SmartCollectionCache({
    required DateTime refreshedAt,
    required this.count,
    required bool countIsExact,
    Iterable<String> previewAssetIds = const [],
  }) : refreshedAt = refreshedAt.toUtc(),
       countIsExact = count != null && countIsExact,
       previewAssetIds = List.unmodifiable(previewAssetIds.take(smartCollectionPreviewCount));

  Map<String, Object?> toJson() => {
    'refreshedAt': refreshedAt.toIso8601String(),
    if (count != null) 'count': count,
    if (countIsExact) 'exact': true,
    if (previewAssetIds.isNotEmpty) 'previewAssetIds': previewAssetIds,
  };

  /// Parses a stored cache. Null when anything is off: a cache is only a
  /// convenience, so a doubtful one is dropped rather than shown.
  static SmartCollectionCache? fromJson(Object? json) {
    if (json is! Map) {
      return null;
    }
    final refreshedAt = _instant(json['refreshedAt']);
    final count = json['count'];
    final exact = json['exact'];
    final previews = json['previewAssetIds'] ?? const <Object?>[];
    if (refreshedAt == null ||
        (count != null && (count is! int || count < 0)) ||
        (exact != null && exact is! bool) ||
        previews is! List ||
        previews.length > smartCollectionPreviewCount ||
        !previews.every(isCollectionIdentifier)) {
      return null;
    }
    return SmartCollectionCache(
      refreshedAt: refreshedAt,
      count: count as int?,
      countIsExact: exact == true,
      previewAssetIds: previews.cast<String>(),
    );
  }

  @override
  bool operator ==(Object other) =>
      other is SmartCollectionCache &&
      other.refreshedAt == refreshedAt &&
      other.count == count &&
      other.countIsExact == countIsExact &&
      const ListEquality<String>().equals(other.previewAssetIds, previewAssetIds);

  @override
  int get hashCode => Object.hash(refreshedAt, count, countIsExact, const ListEquality<String>().hash(previewAssetIds));
}

DateTime? _instant(Object? value) => value is String ? DateTime.tryParse(value)?.toUtc() : null;

@immutable
class SmartCollection {
  /// A UUID made when the collection is created. It never changes.
  final String id;

  /// 1 to [smartCollectionNameMaxLength] characters, trimmed.
  final String name;

  final SkylabQuery query;
  final CollectionLibraries libraries;

  /// Pinned collections are listed first.
  final bool pinned;

  /// The asset the user chose as the cover. Null means "automatic": the first result.
  final String? coverAssetId;

  final DateTime createdAt;

  /// When the user last changed the collection. A refresh does not count.
  final DateTime updatedAt;

  /// What the last successful refresh found. Null when there has not been one
  /// since the definition last changed.
  final SmartCollectionCache? cache;

  SmartCollection({
    required this.id,
    required this.name,
    required this.query,
    required this.libraries,
    this.pinned = false,
    this.coverAssetId,
    required DateTime createdAt,
    required DateTime updatedAt,
    this.cache,
  }) : createdAt = createdAt.toUtc(),
       updatedAt = updatedAt.toUtc();

  SmartCollectionDefinition get definition => (query: query, libraries: libraries);

  /// The asset to show as the cover: the user's choice, or else the first
  /// result of the last refresh. Null when neither is known.
  String? get effectiveCoverAssetId => coverAssetId ?? cache?.previewAssetIds.firstOrNull;

  SmartCollection copyWith({
    String? name,
    SkylabQuery? query,
    CollectionLibraries? libraries,
    bool? pinned,
    String? Function()? coverAssetId,
    DateTime? updatedAt,
    SmartCollectionCache? Function()? cache,
  }) => SmartCollection(
    id: id,
    name: name ?? this.name,
    query: query ?? this.query,
    libraries: libraries ?? this.libraries,
    pinned: pinned ?? this.pinned,
    coverAssetId: coverAssetId == null ? this.coverAssetId : coverAssetId(),
    createdAt: createdAt,
    updatedAt: updatedAt ?? this.updatedAt,
    cache: cache == null ? this.cache : cache(),
  );

  /// The definition under its stored keys, followed by the cache under `cache`.
  Map<String, Object?> toJson() => {
    'id': id,
    'name': name,
    'query': query.toJson(),
    'scope': libraries.toJson(),
    'pinned': pinned,
    if (coverAssetId != null) 'coverAssetId': coverAssetId,
    'createdAt': createdAt.toIso8601String(),
    'updatedAt': updatedAt.toIso8601String(),
    if (cache != null) 'cache': cache!.toJson(),
  };

  /// Parses a stored collection. Returns null when any part of the definition
  /// is invalid: a saved search that silently lost a condition would show too
  /// much. Only the cache is forgiving, because nothing depends on it.
  static SmartCollection? fromJson(Object? json) {
    if (json is! Map) {
      return null;
    }
    final id = json['id'];
    final name = normaliseCollectionName(json['name']);
    final query = SkylabQuery.fromJson(json['query']);
    final libraries = CollectionLibraries.fromJson(json['scope']);
    final pinned = json['pinned'];
    final cover = json['coverAssetId'];
    final createdAt = _instant(json['createdAt']);
    final updatedAt = _instant(json['updatedAt']);
    if (!isCollectionIdentifier(id) ||
        name == null ||
        query == null ||
        libraries == null ||
        (pinned != null && pinned is! bool) ||
        (cover != null && !isCollectionIdentifier(cover)) ||
        createdAt == null ||
        updatedAt == null) {
      return null;
    }
    return SmartCollection(
      id: id as String,
      name: name,
      query: query,
      libraries: libraries,
      pinned: pinned == true,
      coverAssetId: cover as String?,
      createdAt: createdAt,
      updatedAt: updatedAt,
      cache: SmartCollectionCache.fromJson(json['cache']),
    );
  }

  @override
  bool operator ==(Object other) =>
      other is SmartCollection &&
      other.id == id &&
      other.name == name &&
      other.query == query &&
      other.libraries == libraries &&
      other.pinned == pinned &&
      other.coverAssetId == coverAssetId &&
      other.createdAt == createdAt &&
      other.updatedAt == updatedAt &&
      other.cache == cache;

  @override
  int get hashCode => Object.hash(id, name, query, libraries, pinned, coverAssetId, createdAt, updatedAt, cache);

  @override
  String toString() => 'SmartCollection($id, "$name"${pinned ? ', pinned' : ''})';
}

/// [collections] as the screens list them: pinned ones first, each group in the user's own order.
List<SmartCollection> inDisplayOrder(Iterable<SmartCollection> collections) => [
  ...collections.where((collection) => collection.pinned),
  ...collections.where((collection) => !collection.pinned),
];
