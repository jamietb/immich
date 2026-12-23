// SL-003: what a saved search holds, and that it survives releases.
//
// `fixtures/store_v1_release_002.json` and `fixtures/export_v1_release_002.json`
// are a store file and an export file exactly as release 002 wrote them (the
// code that writes them has not changed since). They hold a saved search that
// uses every kind of condition, a plain one, and one without any text. These
// tests fail when a later change would stop an existing file from being read,
// would read it as something else, or would write it differently.
//
// `fixtures/*_release_4.0.1-003.json` are the same for release 4.0.1-003 (a strictness of one's
// own, a number of best matches).
// `fixtures/store_v1_release_4.0.1-002.json` and `fixtures/export_v1_release_4.0.1-002.json`
// are the same for release 4.0.1-002, which added the relevance setting, the second order and
// the assets taken out by hand (SL-005). The file format and its version did not change: a
// search without those parts is stored exactly as before.

import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_store.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_transfer.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:path/path.dart' as p;

import 'golden_fixture.dart';

String fixture(String name) => File(p.join('test', 'skylab', 'collections', 'fixtures', name)).readAsStringSync();

void main() {
  late Directory directory;
  final now = DateTime.utc(2026, 12, 9, 10);

  File storeFile() => File(p.join(directory.path, 'skylab', 'smart_collections.json'));
  FileSmartCollectionStore newStore() => FileSmartCollectionStore(() async => directory, now: () => now);

  void place(String text) {
    storeFile().parent.createSync(recursive: true);
    storeFile().writeAsStringSync(text);
  }

  setUp(() async => directory = await Directory.systemTemp.createTemp('skylab_saved_search_compat'));
  tearDown(() => directory.deleteSync(recursive: true));

  group('the fixture', () {
    test('uses every advanced condition there is', () {
      // A new condition has to be added to the fixture, and so to every test below.
      final used = {for (final filter in everyAdvancedCondition().active) filter.key};
      expect(used, AdvancedFilterKey.values.toSet());
    });

    test('uses every part of the upstream filter that goes with smart text', () {
      expect(searchFilterToJson(everyBaseFilter()).keys.toSet(), {
        'context',
        'language',
        'tags',
        'people',
        'country',
        'state',
        'city',
        'make',
        'model',
        'takenAfter',
        'takenBefore',
        'rating',
        'isArchive',
        'isFavorite',
        'mediaType',
      });
    });
  });

  group('a store file written by release 002', () {
    test('is read as what was saved: names, identifiers, conditions, order, libraries', () async {
      place(fixture('store_v1_release_002.json'));

      final stored = await newStore().read(goldenAccount);

      expect(stored.skipped, 0);
      expect(stored.collections, goldenCollections());
      final [everything, receipts, holiday] = stored.collections;
      expect(everything.id, '0f1e2d3c-4b5a-4978-8695-a4b3c2d1e0f1');
      expect(everything.query.sort, SearchSort.durationLongest);
      expect(everything.query.advanced, everyAdvancedCondition());
      expect(everything.query.advanced.organisation.albumsAny.map((album) => album.id).toSet(), {
        'album-holiday',
        'album-family',
      });
      expect(everything.query.advanced.organisation.albumsNone.single.id, 'album-work');
      expect(
        everything.libraries,
        CollectionLibraries.fixed(LibraryScope.custom(const {'user-owner', 'user-partner'})),
      );
      expect(everything.pinned, isTrue);
      expect(everything.coverAssetId, 'asset-cover');
      expect(everything.cache?.count, 12);

      // A saved search without advanced conditions or an order is what it always was.
      expect(receipts.name, 'Receipts');
      expect(receipts.query.base.filename, 'receipt');
      expect(receipts.query.advanced.isEmpty, isTrue);
      expect(receipts.query.sort, SearchSort.automatic);
      expect(receipts.query.effectiveSort, SearchSort.takenNewest, reason: 'the default for a search without ranking');
      expect(receipts.libraries.followsApp, isTrue);

      // One without any text: conditions and an order only.
      expect(holiday.query.base.isEmpty, isTrue);
      expect(holiday.query.isEmpty, isFalse);
      expect(holiday.query.sort, SearchSort.takenOldest);
      expect(holiday.libraries.fixedScope, const LibraryScope.allPartners());
    });

    test('is written back unchanged: this release stores a saved search the same way', () async {
      place(fixture('store_v1_release_002.json'));
      final store = newStore();

      await store.write(goldenAccount, (await store.read(goldenAccount)).collections);

      expect(jsonDecode(storeFile().readAsStringSync()), jsonDecode(fixture('store_v1_release_002.json')));
    });

    test('keeps the saved searches of other accounts when one account saves', () async {
      final file = jsonDecode(fixture('store_v1_release_002.json')) as Map<String, dynamic>;
      final accounts = file['accounts'] as Map<String, dynamic>;
      accounts[goldenOtherAccount] = accounts[goldenAccount];
      place(jsonEncode(file));
      final store = newStore();

      await store.write(goldenAccount, const []);

      expect((await store.read(goldenAccount)).collections, isEmpty);
      expect((await store.read(goldenOtherAccount)).collections, goldenCollections());
    });

    test('survives a restart of the app: a new store over the same file reads the same', () async {
      place(fixture('store_v1_release_002.json'));
      final first = await newStore().read(goldenAccount);
      final second = await newStore().read(goldenAccount);
      expect(second.collections, first.collections);
    });
  });

  group('the order of a saved search', () {
    SmartCollection withSort(SearchSort sort) =>
        goldenCollections()[2].copyWith(query: goldenCollections()[2].query.copyWith(sort: sort));

    test('every order is stored under its own name and read back', () {
      for (final sort in SearchSort.values) {
        final json = jsonDecode(jsonEncode(withSort(sort).toJson())) as Map<String, dynamic>;
        final query = json['query'] as Map<String, dynamic>;
        if (sort == SearchSort.automatic) {
          expect(query.containsKey('sort'), isFalse, reason: 'no order saved means the default of the search');
        } else {
          expect(query['sort'], sort.name);
        }
        expect(SmartCollection.fromJson(json)?.query.sort, sort, reason: sort.name);
      }
    });

    test('the names release 002 knew still mean the same order', () {
      const known = {
        'takenNewest': (SortField.taken, true),
        'takenOldest': (SortField.taken, false),
        'uploadedNewest': (SortField.uploaded, true),
        'fileName': (SortField.fileName, false),
        'fileSizeLargest': (SortField.fileSize, true),
        'resolutionHighest': (SortField.resolution, true),
        'durationLongest': (SortField.duration, true),
        'ratingHighest': (SortField.rating, true),
      };
      known.forEach((name, order) {
        final sort = SearchSort.values.byName(name);
        expect((sort.field, sort.descending), order, reason: name);
      });
    });

    test('an order a build does not know makes it leave that saved search alone, not reorder it', () async {
      final file = jsonDecode(fixture('store_v1_release_002.json')) as Map<String, dynamic>;
      final collections = ((file['accounts'] as Map)[goldenAccount] as Map)['collections'] as List;
      ((collections[2] as Map)['query'] as Map)['sort'] = 'byColour';
      place(jsonEncode(file));
      final store = newStore();

      final stored = await store.read(goldenAccount);
      expect(stored.collections.map((collection) => collection.name), ['Everything at once', 'Receipts']);
      expect(stored.skipped, 1);

      // Saving the others does not throw the unreadable one away.
      await store.write(goldenAccount, stored.collections);
      final raw = jsonDecode(storeFile().readAsStringSync()) as Map<String, dynamic>;
      final unreadable = ((raw['accounts'] as Map)[goldenAccount] as Map)['unreadable'] as List;
      expect(unreadable, hasLength(1));
      expect(((unreadable.single as Map)['query'] as Map)['sort'], 'byColour');
    });

    test('leaving the order or the advanced conditions out of what is saved leaves nothing of them behind', () {
      final full = goldenCollections().first.query;

      final withoutOrder = full.copyWith(sort: SearchSort.automatic).toJson();
      expect(withoutOrder.keys, ['base', 'advanced']);

      final withoutConditions = full.copyWith(advanced: AdvancedCriteria.none).toJson();
      expect(withoutConditions.keys, ['base', 'sort']);

      final plain = full.copyWith(advanced: AdvancedCriteria.none, sort: SearchSort.automatic);
      expect(plain.toJson().keys, ['base']);
      expect(SkylabQuery.fromJson(plain.toJson()), plain);
      expect(SkylabQuery.fromJson(plain.toJson())?.advanced.isEmpty, isTrue);
    });
  });

  group('an export file written by release 002', () {
    test('is imported with every condition, the order and the libraries', () {
      final result = parseSmartCollectionImport(
        fixture('export_v1_release_002.json'),
        existingNames: const [],
        now: now,
      );

      expect(result.error, isNull);
      expect(result.problems, isEmpty);
      expect(result.collections.map((collection) => collection.name), [
        'Everything at once',
        'Receipts',
        'Holiday videos, oldest first',
      ]);
      final golden = goldenCollections();
      for (var i = 0; i < golden.length; i++) {
        expect(result.collections[i].definition, golden[i].definition, reason: golden[i].name);
        expect(result.collections[i].id, isNot(golden[i].id), reason: 'an import never takes over an identifier');
        expect(result.collections[i].cache, isNull);
        expect(result.collections[i].pinned, golden[i].pinned);
      }
      expect(result.collections.first.coverAssetId, 'asset-cover');
    });

    test('is what this release exports for the same saved searches', () {
      final exported = exportSmartCollections(goldenCollections(), now: DateTime.utc(2026, 12, 5, 9));
      expect(jsonDecode(exported), jsonDecode(fixture('export_v1_release_002.json')));
    });

    test('importing next to saved searches of the same name makes copies, never overwrites', () {
      final result = parseSmartCollectionImport(
        fixture('export_v1_release_002.json'),
        existingNames: const ['Receipts'],
        now: now,
      );
      expect(result.collections.map((collection) => collection.name), contains('Receipts (2)'));
    });
  });

  group('relevance settings (release 4.0.1-002, SL-005)', () {
    test('a ranked search saved by an earlier release has no setting, and reading and writing gives it none', () async {
      place(fixture('store_v1_release_002.json'));
      final store = newStore();

      final everything = (await store.read(goldenAccount)).collections.first;
      expect(everything.query.base.isRanked, isTrue);
      expect(everything.query.relevance, isNull, reason: 'it goes on taking the best matches, as it was saved');
      expect(everything.query.effectiveRelevance, isNull);
      expect(everything.query.thenBy, isNull);
      expect(everything.query.excluded, isEmpty);

      await store.write(goldenAccount, (await store.read(goldenAccount)).collections);
      final raw = jsonDecode(storeFile().readAsStringSync()) as Map<String, dynamic>;
      final queries = [
        for (final collection in ((raw['accounts'] as Map)[goldenAccount] as Map)['collections'] as List)
          (collection as Map)['query'] as Map,
      ];
      for (final query in queries) {
        expect(query.keys.toSet().intersection({'relevance', 'thenBy', 'excluded'}), isEmpty);
      }
    });

    test('a store file written by this release is read as what was saved', () async {
      place(fixture('store_v1_release_4.0.1-002.json'));

      final stored = await newStore().read(goldenAccount);

      expect(stored.skipped, 0);
      expect(stored.collections, goldenRelevanceCollections());
      final [motorbikes, harbour] = stored.collections;
      expect(motorbikes.query.base.context, 'a motorbike');
      expect(motorbikes.query.advanced.organisation.albumsAny.single.id, 'album-holiday');
      expect(motorbikes.libraries.fixedScope, const LibraryScope.allPartners());
      expect(motorbikes.query.base.mediaType, AssetType.video);
      expect(motorbikes.query.relevance, const RelevanceSettings(preset: RelevancePreset.strict, candidateLimit: 250));
      expect(motorbikes.query.sort, SearchSort.durationLongest);
      expect(motorbikes.query.thenBy, isNull, reason: 'the usual second order: best match first');
      expect(motorbikes.query.excluded, {'asset-not-a-motorbike', 'asset-a-bicycle'});

      expect(harbour.query.base.assetId, 'asset-harbour');
      expect(harbour.query.base.isRanked, isTrue);
      expect(harbour.query.sort, SearchSort.ratingHighest);
      expect(harbour.query.thenBy, SearchSort.takenOldest);
      expect(
        harbour.query.relevance,
        const RelevanceSettings(preset: RelevancePreset.broad, candidateLimit: RelevanceSettings.unlimited),
      );
    });

    test('and is written back exactly as it was', () async {
      place(fixture('store_v1_release_4.0.1-002.json'));
      final store = newStore();

      await store.write(goldenAccount, (await store.read(goldenAccount)).collections);

      expect(storeFile().readAsStringSync(), fixture('store_v1_release_4.0.1-002.json'));
    });

    test('an export file written by this release is imported with every setting', () {
      final result = parseSmartCollectionImport(
        fixture('export_v1_release_4.0.1-002.json'),
        existingNames: const [],
        now: now,
      );

      expect(result.error, isNull);
      expect(result.problems, isEmpty);
      expect(
        [for (final collection in result.collections) collection.definition],
        [for (final collection in goldenRelevanceCollections()) collection.definition],
      );
      expect(
        jsonDecode(exportSmartCollections(goldenRelevanceCollections(), now: goldenRelevanceSaved)),
        jsonDecode(fixture('export_v1_release_4.0.1-002.json')),
      );
    });

    test('the names a stored setting uses mean what they meant', () {
      expect(RelevancePreset.values.map((preset) => preset.name), [
        'veryStrict',
        'strict',
        'balanced',
        'broad',
        'unrestricted',
        // Added by release 4.0.1-003. Names are added; none is renamed or reused.
        'custom',
        'bestMatches',
      ]);
      expect(RelevanceSettings.candidateLimits, [null, 25, 50, 100, 250, 500, 1000, 2000, 0]);
      expect(RelevanceSettings.unlimited, 0);
      expect(const RelevanceSettings(preset: RelevancePreset.strict, candidateLimit: 250).toJson(), {
        'preset': 'strict',
        'candidates': 250,
      });
      expect(RelevanceSettings.standard.toJson(), {'preset': 'balanced'});
    });

    test('the strictness scale keeps its positions: the named settings are where they were put', () {
      // A stored custom strictness is a position on this scale. Whatever a later release
      // measures relevance with, 7 stays "as Balanced" and 5 "between Broad and Balanced".
      expect(RelevanceSettings.levels, {
        RelevancePreset.broad: 4,
        RelevancePreset.balanced: 7,
        RelevancePreset.strict: 10,
        RelevancePreset.veryStrict: 13,
      });
      expect((RelevanceSettings.minLevel, RelevanceSettings.maxLevel), (0, 20));
      expect(const RelevanceSettings.custom(5, candidateLimit: 1000).toJson(), {
        'preset': 'custom',
        'candidates': 1000,
        'level': 5,
      });
      expect(const RelevanceSettings.bestMatches(50).toJson(), {'preset': 'bestMatches', 'best': 50});
      expect(RelevanceSettings.maxBest, 2000);
    });

    test('a setting that is not whole, or more than whole, is refused', () {
      for (final stored in <Map<String, Object?>>[
        {'preset': 'custom'},
        {'preset': 'custom', 'level': 21},
        {'preset': 'custom', 'level': -1},
        {'preset': 'custom', 'level': 5.5},
        {'preset': 'custom', 'level': 5, 'best': 10},
        {'preset': 'bestMatches'},
        {'preset': 'bestMatches', 'best': 0},
        {'preset': 'bestMatches', 'best': 2001},
        {'preset': 'bestMatches', 'best': 50, 'candidates': 100},
        {'preset': 'bestMatches', 'best': 50, 'level': 7},
        {'preset': 'strict', 'level': 10},
        {'preset': 'strict', 'best': 10},
        {'preset': 'strict', 'score': 4.0},
      ]) {
        expect(RelevanceSettings.fromJson(stored), isNull, reason: '$stored');
      }
    });

    test('a setting a build does not know makes it leave that saved search alone, not run it with another', () async {
      final file = jsonDecode(fixture('store_v1_release_4.0.1-002.json')) as Map<String, dynamic>;
      final collections = ((file['accounts'] as Map)[goldenAccount] as Map)['collections'] as List;
      (((collections[0] as Map)['query'] as Map)['relevance'] as Map)['preset'] = 'clairvoyant';
      place(jsonEncode(file));
      final store = newStore();

      final stored = await store.read(goldenAccount);
      expect(stored.collections.map((collection) => collection.name), ['Like the picture of the harbour']);
      expect(stored.skipped, 1);

      await store.write(goldenAccount, stored.collections);
      final raw = jsonDecode(storeFile().readAsStringSync()) as Map<String, dynamic>;
      final unreadable = ((raw['accounts'] as Map)[goldenAccount] as Map)['unreadable'] as List;
      expect((((unreadable.single as Map)['query'] as Map)['relevance'] as Map)['preset'], 'clairvoyant');
    });
  });

  group('a strictness of one\'s own and a number of best matches (release 4.0.1-003)', () {
    test('a store file written by this release is read as what was saved', () async {
      place(fixture('store_v1_release_4.0.1-003.json'));

      final stored = await newStore().read(goldenAccount);

      expect(stored.skipped, 0);
      expect(stored.collections, goldenStrictnessCollections());
      final [dogs, sunsets] = stored.collections;
      expect(dogs.query.relevance, const RelevanceSettings.custom(5, candidateLimit: 1000));
      expect(dogs.query.relevance!.strictness, 5);
      expect(sunsets.query.relevance, const RelevanceSettings.bestMatches(50));
      expect(sunsets.query.relevance!.strictness, isNull, reason: 'a number is no judgement of fit');
      expect(sunsets.query.excluded, {'asset-a-lamp'});
    });

    test('and is written back exactly as it was', () async {
      place(fixture('store_v1_release_4.0.1-003.json'));
      final store = newStore();

      await store.write(goldenAccount, (await store.read(goldenAccount)).collections);

      expect(storeFile().readAsStringSync(), fixture('store_v1_release_4.0.1-003.json'));
    });

    test('an export file written by this release is imported with every setting', () {
      final result = parseSmartCollectionImport(
        fixture('export_v1_release_4.0.1-003.json'),
        existingNames: const [],
        now: now,
      );

      expect(result.error, isNull);
      expect(result.problems, isEmpty);
      expect(
        [for (final collection in result.collections) collection.definition],
        [for (final collection in goldenStrictnessCollections()) collection.definition],
      );
      expect(
        jsonDecode(exportSmartCollections(goldenStrictnessCollections(), now: goldenStrictnessSaved)),
        jsonDecode(fixture('export_v1_release_4.0.1-003.json')),
      );
    });

    test('the files of the release before still read as they did, next to these', () async {
      // What release 4.0.1-002 saved keeps its setting by name: "strict" stays "strict".
      place(fixture('store_v1_release_4.0.1-002.json'));
      final stored = await newStore().read(goldenAccount);
      expect(stored.collections, goldenRelevanceCollections());
      expect(stored.collections.first.query.relevance!.strictness, RelevanceSettings.levels[RelevancePreset.strict]);
    });
  });

  group('exporting and importing today', () {
    test('a search with new orders goes out and comes back the same', () {
      final collections = [
        for (final sort in [SearchSort.durationShortest, SearchSort.fileSizeSmallest, SearchSort.modifiedNewest])
          goldenCollections()[2].copyWith(
            name: 'Holiday, ${sort.name}',
            query: goldenCollections()[2].query.copyWith(sort: sort),
          ),
      ];

      final text = exportSmartCollections(collections, now: now);
      final result = parseSmartCollectionImport(text, existingNames: const [], now: now);

      expect(result.problems, isEmpty);
      expect(
        [for (final collection in result.collections) collection.definition],
        [for (final collection in collections) collection.definition],
      );
      expect(text, contains('"sort": "durationShortest"'));
    });

    test('a file holds definitions only: no identifiers of saved searches, no results, no account', () {
      final document = jsonDecode(exportSmartCollections(goldenCollections(), now: now)) as Map<String, dynamic>;

      expect(document.keys, ['format', 'version', 'exportedAt', 'collections']);
      for (final collection in (document['collections'] as List).cast<Map<String, dynamic>>()) {
        expect(collection.keys.toSet().difference({'name', 'query', 'scope', 'pinned', 'coverAssetId'}), isEmpty);
      }
      final text = jsonEncode(document);
      expect(text, isNot(contains(goldenAccount)));
      expect(text, isNot(contains('0f1e2d3c-4b5a-4978-8695-a4b3c2d1e0f1')));
      expect(text, isNot(contains('previewAssetIds')));
    });

    test('a file from a newer release is refused as a whole; a single saved search this build '
        'cannot read is left out and named', () {
      final newer = jsonDecode(fixture('export_v1_release_002.json')) as Map<String, dynamic>..['version'] = 2;
      expect(
        parseSmartCollectionImport(jsonEncode(newer), existingNames: const [], now: now).error,
        SmartCollectionImportError.newerVersion,
      );

      final oneUnknown = jsonDecode(fixture('export_v1_release_002.json')) as Map<String, dynamic>;
      (((oneUnknown['collections'] as List)[1] as Map)['query'] as Map)['sort'] = 'byColour';
      final result = parseSmartCollectionImport(jsonEncode(oneUnknown), existingNames: const [], now: now);
      expect(result.error, isNull);
      expect(result.collections.map((collection) => collection.name), [
        'Everything at once',
        'Holiday videos, oldest first',
      ]);
      expect(result.problems.single.name, 'Receipts');
      expect(result.problems.single.issue, SmartCollectionImportIssue.query);
    });
  });
}
