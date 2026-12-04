import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

import 'helpers.dart';

/// Through text and back, as the store does.
Object? viaText(Object? json) => jsonDecode(jsonEncode(json));

void main() {
  group('names', () {
    test('are trimmed and kept within 1 to 80 characters', () {
      expect(normaliseCollectionName('  Receipts  '), 'Receipts');
      expect(normaliseCollectionName('x' * 80), 'x' * 80);
      expect(normaliseCollectionName('x' * 81), isNull);
      expect(normaliseCollectionName(''), isNull);
      expect(normaliseCollectionName('   '), isNull);
      expect(normaliseCollectionName(42), isNull);
      expect(normaliseCollectionName(null), isNull);
      expect(normaliseCollectionName('two\nlines'), isNull, reason: 'a name is one line');
    });

    test('count characters as people see them', () {
      // Each family emoji is one character on screen and several code units in memory.
      const family = '\u{1F468}‍\u{1F469}‍\u{1F467}';
      expect(normaliseCollectionName(family * 80), family * 80);
      expect(normaliseCollectionName(family * 81), isNull);
    });

    test('a name in use gets a number, counting up, whatever the case', () {
      expect(uniqueCollectionName('Receipts', const []), 'Receipts');
      expect(uniqueCollectionName('Receipts', const ['Holidays']), 'Receipts');
      expect(uniqueCollectionName('Receipts', const ['Receipts']), 'Receipts (2)');
      expect(uniqueCollectionName('Receipts', const ['receipts', 'Receipts (2)']), 'Receipts (3)');
    });

    test('a numbered name never exceeds the limit', () {
      final long = 'n' * 80;
      final unique = uniqueCollectionName(long, [long]);
      expect(unique, '${'n' * 76} (2)');
      expect(normaliseCollectionName(unique), unique);
    });
  });

  group('libraries', () {
    test('follow and fixed are different things and survive storage', () {
      const follow = CollectionLibraries.followApp();
      final fixed = CollectionLibraries.fixed(LibraryScope.custom(const {alexId, ownerId}));
      const fixedAll = CollectionLibraries.fixed(LibraryScope.all());

      expect(follow.followsApp, isTrue);
      expect(follow.fixedScope, isNull);
      expect(fixed.followsApp, isFalse);
      expect(fixed.fixedScope, LibraryScope.custom(const {alexId, ownerId}));
      expect(fixedAll, isNot(follow), reason: '"always all libraries" is not "whatever the app shows"');

      expect(follow.toJson(), {'follow': true});
      for (final libraries in [follow, fixed, fixedAll, const CollectionLibraries.fixed(LibraryScope.allPartners())]) {
        expect(CollectionLibraries.fromJson(viaText(libraries.toJson())), libraries);
      }
    });

    final bad = <String, Object?>{
      'null': null,
      'a string': 'follow',
      'an empty object': <String, Object?>{},
      'follow false': {'follow': false},
      'follow as text': {'follow': 'true'},
      'both at once': {
        'follow': true,
        'libraries': {'mode': 'all'},
      },
      'an unknown mode': {
        'libraries': {'mode': 'everything'},
      },
      'a custom scope without owners': {
        'libraries': {'mode': 'custom', 'ownerIds': <String>[]},
      },
      'an owner that is not an ID': {
        'libraries': {
          'mode': 'custom',
          'ownerIds': ['not an id'],
        },
      },
      'libraries as text': {'libraries': 'all'},
    };
    for (final MapEntry(key: what, value: json) in bad.entries) {
      test('rejects $what', () => expect(CollectionLibraries.fromJson(json), isNull));
    }
  });

  group('collection', () {
    final full = collection(
      id: '0d6a4a0e-5c1f-4f0e-9d53-3f1f1c9b7a11',
      name: 'Last month on paper',
      query: richQuery(),
      libraries: CollectionLibraries.fixed(LibraryScope.custom(const {alexId})),
      pinned: true,
      coverAssetId: 'asset-9',
      cache: cacheOf(128),
    );

    test('survives storage unchanged, cache included', () {
      expect(SmartCollection.fromJson(viaText(full.toJson())), full);

      final plain = collection();
      final json = plain.toJson();
      expect(json.containsKey('cache'), isFalse);
      expect(json.containsKey('coverAssetId'), isFalse);
      expect(SmartCollection.fromJson(viaText(json)), plain);
    });

    test('keeps the cache apart from the definition', () {
      final json = full.toJson();
      expect(json['cache'], {
        'refreshedAt': '2026-03-02T10:30:00.000Z',
        'count': 128,
        'exact': true,
        'previewAssetIds': ['asset-1', 'asset-2'],
      });
      expect(json.keys.where((key) => key != 'cache'), [
        'id',
        'name',
        'query',
        'scope',
        'pinned',
        'coverAssetId',
        'createdAt',
        'updatedAt',
      ]);
    });

    test('times are kept in UTC', () {
      final local = DateTime(2026, 3, 1, 12);
      final made = SmartCollection(
        id: 'c-1',
        name: 'Receipts',
        query: fileNameQuery('receipt'),
        libraries: const CollectionLibraries.followApp(),
        createdAt: local,
        updatedAt: local,
      );
      expect(made.createdAt.isUtc, isTrue);
      expect(made.createdAt, local.toUtc());
      expect(SmartCollection.fromJson(viaText(made.toJson()))!.updatedAt.isUtc, isTrue);
    });

    test('equality is by value', () {
      expect(collection(), collection());
      expect(collection().hashCode, collection().hashCode);
      expect(collection(name: 'Other'), isNot(collection()));
      expect(collection(pinned: true), isNot(collection()));
      expect(collection(cache: cacheOf(1)), isNot(collection()));
      expect(collection(cache: cacheOf(1)), isNot(collection(cache: cacheOf(2))));
      expect(collection(query: fileNameQuery('other')), isNot(collection()));
      expect(collection(libraries: const CollectionLibraries.fixed(LibraryScope.all())), isNot(collection()));
    });

    test('the definition is the search and the libraries, nothing else', () {
      final base = collection();
      expect(base.copyWith(name: 'Renamed', pinned: true, cache: () => cacheOf(3)).definition, base.definition);
      expect(base.copyWith(query: fileNameQuery('other')).definition, isNot(base.definition));
      expect(
        base.copyWith(libraries: const CollectionLibraries.fixed(LibraryScope.all())).definition,
        isNot(base.definition),
      );
    });

    test('the cover is the chosen asset, else the first result of the last refresh, else nothing', () {
      expect(collection().effectiveCoverAssetId, isNull);
      expect(collection(cache: cacheOf(2)).effectiveCoverAssetId, 'asset-1');
      expect(collection(cache: cacheOf(2), coverAssetId: 'asset-7').effectiveCoverAssetId, 'asset-7');
      expect(collection(cache: cacheOf(0, previews: const [])).effectiveCoverAssetId, isNull);
    });

    test('a relative date is stored as a rule, not as dates', () {
      final text = jsonEncode(full.toJson());
      expect(text, contains('"preset":"last30Days"'));
      final restored = SmartCollection.fromJson(jsonDecode(text))!;
      expect(restored.query.advanced.dates.single.criterion.isRelative, isTrue);
    });

    Map<String, Object?> valid() => Map<String, Object?>.from(viaText(full.toJson())! as Map);
    Map<String, Object?> without(String key) => valid()..remove(key);
    Map<String, Object?> having(String key, Object? value) => valid()..[key] = value;

    final bad = <String, Object? Function()>{
      'something that is not an object': () => 'collection',
      'a list': () => [valid()],
      'no id': () => without('id'),
      'an empty id': () => having('id', ''),
      'an id with odd characters': () => having('id', '../../etc'),
      'a numeric id': () => having('id', 7),
      'no name': () => without('name'),
      'an empty name': () => having('name', '   '),
      'a name of 81 characters': () => having('name', 'x' * 81),
      'a name that is not text': () => having('name', 12),
      'no query': () => without('query'),
      'a query that is not an object': () => having('query', 'receipt'),
      'a query with an unknown sort': () => having('query', {'base': <String, Object?>{}, 'sort': 'random'}),
      'a query with a damaged condition': () => having('query', {
        'base': {'rating': 9},
      }),
      'a query with damaged advanced criteria': () => having('query', {
        'base': <String, Object?>{},
        'advanced': {
          'dates': [
            {'criterion': 'yesterday'},
          ],
        },
      }),
      'no libraries': () => without('scope'),
      'libraries that say nothing': () => having('scope', <String, Object?>{}),
      'pinned as text': () => having('pinned', 'yes'),
      'a cover that is not an ID': () => having('coverAssetId', 'not an id'),
      'no creation time': () => without('createdAt'),
      'a creation time that is not a time': () => having('createdAt', 'yesterday'),
      'no update time': () => without('updatedAt'),
      'an update time as a number': () => having('updatedAt', 1700000000),
    };
    for (final MapEntry(key: what, value: make) in bad.entries) {
      test('rejects $what', () => expect(SmartCollection.fromJson(make()), isNull));
    }

    test('the table of bad inputs starts from a valid collection', () {
      expect(SmartCollection.fromJson(valid()), full);
    });

    final badCaches = <String, Object?>{
      'not an object': 'cache',
      'without a time': {'count': 3},
      'with a negative count': {'refreshedAt': '2026-03-02T10:30:00.000Z', 'count': -1},
      'with a count that is text': {'refreshedAt': '2026-03-02T10:30:00.000Z', 'count': 'many'},
      'with five previews': {
        'refreshedAt': '2026-03-02T10:30:00.000Z',
        'previewAssetIds': ['a', 'b', 'c', 'd', 'e'],
      },
      'with a preview that is not an ID': {
        'refreshedAt': '2026-03-02T10:30:00.000Z',
        'previewAssetIds': ['a b'],
      },
    };
    for (final MapEntry(key: what, value: cache) in badCaches.entries) {
      test('a cache $what is dropped and the collection kept', () {
        final restored = SmartCollection.fromJson(having('cache', cache));
        expect(restored, isNotNull);
        expect(restored!.cache, isNull);
        expect(restored.definition, full.definition);
      });
    }

    test('an absent pinned flag means not pinned', () {
      expect(SmartCollection.fromJson(without('pinned'))!.pinned, isFalse);
    });
  });

  group('cache', () {
    test('keeps at most four previews and never claims an exact unknown count', () {
      final cache = SmartCollectionCache(
        refreshedAt: DateTime.utc(2026, 3, 2),
        count: null,
        countIsExact: true,
        previewAssetIds: const ['a', 'b', 'c', 'd', 'e', 'f'],
      );
      expect(cache.previewAssetIds, ['a', 'b', 'c', 'd']);
      expect(cache.countIsExact, isFalse);
      expect(SmartCollectionCache.fromJson(viaText(cache.toJson())), cache);
    });

    test('an inexact count survives storage as inexact', () {
      final cache = cacheOf(40, exact: false);
      final restored = SmartCollectionCache.fromJson(viaText(cache.toJson()))!;
      expect(restored.count, 40);
      expect(restored.countIsExact, isFalse);
    });
  });

  test('pinned collections are listed first, each group in the stored order', () {
    final list = [
      collection(id: 'a'),
      collection(id: 'b', pinned: true),
      collection(id: 'c'),
      collection(id: 'd', pinned: true),
    ];
    expect(inDisplayOrder(list).map((c) => c.id), ['b', 'd', 'a', 'c']);
  });

  test('an empty query is a valid definition', () {
    final empty = collection(query: SkylabQuery.empty());
    expect(SmartCollection.fromJson(viaText(empty.toJson())), empty);
    expect(empty.query.isEmpty, isTrue);
  });
}
