import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/collections/skylab_files.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_transfer.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/search/date_criterion.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:path/path.dart' as p;

import 'helpers.dart';

void main() {
  final exportedAt = DateTime.utc(2026, 12, 4, 11, 30);
  final importedAt = DateTime.utc(2027, 1, 2, 8);

  final receipts = collection(
    id: '0d6a4a0e-5c1f-4f0e-9d53-3f1f1c9b7a11',
    name: 'Receipts',
    query: richQuery(),
    libraries: CollectionLibraries.fixed(LibraryScope.custom(const {alexId, ownerId})),
    pinned: true,
    coverAssetId: 'asset-cover',
    cache: cacheOf(128, previews: const ['asset-preview-1', 'asset-preview-2']),
  );
  final holidays = collection(id: 'c2f7c0f4-0b0f-4f3e-8a57-0d2c1f6f5b22', name: 'Holidays', cache: cacheOf(7));

  String export(List<SmartCollection> collections) => exportSmartCollections(collections, now: exportedAt);

  var nextId = 0;
  SmartCollectionImport import(String text, {List<String> existing = const []}) =>
      parseSmartCollectionImport(text, existingNames: existing, now: importedAt, newId: () => 'new-${++nextId}');

  /// An export file with [entries] as its collections.
  String fileWith(List<Object?> entries, {Object? format = smartCollectionsExportFormat, Object? version = 1}) =>
      jsonEncode({
        'format': format,
        'version': version,
        'exportedAt': '2026-12-04T11:30:00.000Z',
        'collections': entries,
      });

  Map<String, Object?> entry({String name = 'Receipts'}) => {
    'name': name,
    'query': fileNameQuery('receipt').toJson(),
    'scope': {'follow': true},
    'pinned': false,
  };

  setUp(() => nextId = 0);

  group('export', () {
    test('writes the documented format', () {
      final document = jsonDecode(export([receipts, holidays])) as Map<String, Object?>;

      expect(document.keys, ['format', 'version', 'exportedAt', 'collections']);
      expect(document['format'], 'skylab-smart-collections');
      expect(document['version'], 1);
      expect(document['exportedAt'], '2026-12-04T11:30:00.000Z');
      final collections = document['collections']! as List;
      expect(collections, hasLength(2));
      expect((collections[0] as Map).keys, ['name', 'query', 'scope', 'pinned', 'coverAssetId']);
      expect((collections[0] as Map)['scope'], {
        'libraries': {
          'mode': 'custom',
          'ownerIds': [ownerId, alexId],
        },
      });
      expect((collections[1] as Map).keys, ['name', 'query', 'scope', 'pinned']);
      expect((collections[1] as Map)['scope'], {'follow': true});
    });

    test('holds no ID, no cache and nothing about the account or the server', () {
      final text = export([receipts, holidays]);

      expect(text, isNot(contains(receipts.id)));
      expect(text, isNot(contains(holidays.id)));
      expect(text, isNot(contains('asset-preview')), reason: 'automatic covers are cache');
      expect(text, isNot(contains('refreshedAt')));
      expect(text, isNot(contains('"count"')));
      expect(text, isNot(contains('cache')));
      expect(text, isNot(contains('createdAt')));
      expect(text, isNot(contains('updatedAt')));
      expect(text, isNot(contains(ownerKey)), reason: 'the account key');
      expect(text, isNot(contains(serverHost)), reason: 'the server address');
      expect(text, isNot(contains('http')));
      expect(text, isNot(contains('@')), reason: 'no e-mail address');
      for (final word in ['token', 'password', 'apiKey', 'accessToken', 'email', 'endpoint', 'serverUrl']) {
        expect(text.toLowerCase(), isNot(contains(word.toLowerCase())), reason: word);
      }
    });

    test('of nothing is still a valid file', () {
      final result = import(export(const []));

      expect(result.error, isNull);
      expect(result.collections, isEmpty);
      expect(result.problems, isEmpty);
    });

    test('is named after the day it was made', () {
      expect(smartCollectionsExportFileName(DateTime(2026, 12, 4, 23, 59)), 'SkyLab-smart-collections-2026-12-04.json');
      expect(smartCollectionsExportFileName(DateTime(2027, 1, 9)), 'SkyLab-smart-collections-2027-01-09.json');
    });
  });

  group('round trip', () {
    test('brings back every definition, with new IDs, fresh times and no cache', () {
      final result = import(export([receipts, holidays]));

      expect(result.error, isNull);
      expect(result.problems, isEmpty);
      expect(result.collections, hasLength(2));

      final [first, second] = result.collections;
      expect(first.name, 'Receipts');
      expect(first.definition, receipts.definition);
      expect(first.pinned, isTrue);
      expect(first.coverAssetId, 'asset-cover');
      expect(second.name, 'Holidays');
      expect(second.definition, holidays.definition);
      expect(second.libraries, const CollectionLibraries.followApp());
      expect(second.coverAssetId, isNull);

      for (final imported in result.collections) {
        expect(imported.cache, isNull);
        expect(imported.createdAt, importedAt);
        expect(imported.updatedAt, importedAt);
      }
      expect(result.collections.map((c) => c.id), ['new-1', 'new-2']);
    });

    test('gives real UUIDs when no ID maker is passed', () {
      final result = parseSmartCollectionImport(export([receipts]), existingNames: const [], now: importedAt);
      final id = result.collections.single.id;

      expect(id, isNot(receipts.id));
      expect(id, matches(RegExp(r'^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$')));
    });

    test('a relative date stays a rule and is not turned into dates', () {
      final text = export([receipts]);
      expect(text, contains('last30Days'));
      expect(text, isNot(contains('2026-11')), reason: 'no resolved date of the day of the export');

      final criterion = import(text).collections.single.query.advanced.dates.single.criterion;
      expect(criterion, const PresetDate(RelativeDatePreset.last30Days));
      expect(criterion.isRelative, isTrue);
      // The same rule means something else on another day.
      expect(
        criterion.resolve(DateTime(2027, 6, 30)).intervals.single.start,
        isNot(criterion.resolve(DateTime(2026, 12, 4)).intervals.single.start),
      );
    });

    test('importing the same file twice makes copies and overwrites nothing', () {
      final text = export([receipts, holidays]);

      final once = import(text);
      final twice = import(text, existing: once.collections.map((c) => c.name).toList());

      expect(once.collections.map((c) => c.name), ['Receipts', 'Holidays']);
      expect(twice.collections.map((c) => c.name), ['Receipts (2)', 'Holidays (2)']);
      expect({...once.collections.map((c) => c.id), ...twice.collections.map((c) => c.id)}, hasLength(4));
      expect(twice.collections.first.definition, receipts.definition);
    });
  });

  group('names', () {
    test('a name already in use gets a number', () {
      final result = import(fileWith([entry()]), existing: ['Receipts', 'Holidays']);

      expect(result.collections.single.name, 'Receipts (2)');
    });

    test('numbers count up past names that are taken', () {
      final result = import(fileWith([entry()]), existing: ['receipts', 'Receipts (2)', 'Receipts (3)']);

      expect(result.collections.single.name, 'Receipts (4)');
    });

    test('two collections with the same name in one file do not collide either', () {
      final result = import(fileWith([entry(), entry(), entry(name: ' Receipts ')]));

      expect(result.collections.map((c) => c.name), ['Receipts', 'Receipts (2)', 'Receipts (3)']);
    });
  });

  group('a file that cannot be used at all', () {
    test('larger than 1 MB', () {
      final big = fileWith([entry(name: 'x' * 80)]).padRight(smartCollectionsImportMaxBytes + 1);

      final result = import(big);

      expect(result.error, SmartCollectionImportError.tooLarge);
      expect(result.collections, isEmpty);
    });

    test('larger than 1 MB only once it is counted in bytes', () {
      // Fewer characters than the limit, more bytes: the limit is about the file.
      final wide = 'é' * (smartCollectionsImportMaxBytes ~/ 2 + 1);
      expect(wide.length, lessThan(smartCollectionsImportMaxBytes));

      expect(import(wide).error, SmartCollectionImportError.tooLarge);
    });

    test('exactly 1 MB is still read', () {
      final exact = fileWith([entry()]).padRight(smartCollectionsImportMaxBytes);

      expect(utf8.encode(exact), hasLength(smartCollectionsImportMaxBytes));
      expect(import(exact).error, isNull);
    });

    for (final MapEntry(key: what, value: text) in <String, String>{
      'empty': '',
      'plain text': 'These are my collections',
      'cut off': '{"format": "skylab-smart-collections", "version": 1, "collections": [',
    }.entries) {
      test('not JSON: $what', () => expect(import(text).error, SmartCollectionImportError.notJson));
    }

    for (final MapEntry(key: what, value: text) in <String, String>{
      'a list': '[]',
      'a number': '7',
      'an object of something else': '{"albums": []}',
      'another format': fileWith([entry()], format: 'some-other-export'),
      'no format': jsonEncode({
        'version': 1,
        'collections': [entry()],
      }),
      'no version': jsonEncode({
        'format': smartCollectionsExportFormat,
        'collections': [entry()],
      }),
      'a version that is text': fileWith([entry()], version: '1'),
      'version zero': fileWith([entry()], version: 0),
      'no collections': jsonEncode({'format': smartCollectionsExportFormat, 'version': 1}),
      'collections that are not a list': jsonEncode({
        'format': smartCollectionsExportFormat,
        'version': 1,
        'collections': {'Receipts': entry()},
      }),
    }.entries) {
      test('not an export: $what', () => expect(import(text).error, SmartCollectionImportError.wrongFormat));
    }

    test('made by a newer version', () {
      final result = import(fileWith([entry()], version: 2));

      expect(result.error, SmartCollectionImportError.newerVersion);
      expect(result.collections, isEmpty);
    });

    test('more than 500 collections', () {
      final entries = [for (var i = 0; i < smartCollectionsImportMaxCount + 1; i++) entry(name: 'Collection $i')];

      final result = import(fileWith(entries));

      expect(result.error, SmartCollectionImportError.tooMany);
      expect(result.collections, isEmpty);
    });

    test('exactly 500 collections are accepted', () {
      final entries = [for (var i = 0; i < smartCollectionsImportMaxCount; i++) entry(name: 'Collection $i')];

      final result = import(fileWith(entries));

      expect(result.error, isNull);
      expect(result.collections, hasLength(smartCollectionsImportMaxCount));
    });
  });

  group('a collection that is not valid', () {
    Map<String, Object?> having(String key, Object? value) => entry()..[key] = value;
    Map<String, Object?> without(String key) => entry()..remove(key);

    final cases = <String, (Object?, SmartCollectionImportIssue)>{
      'text instead of a collection': ('Receipts', SmartCollectionImportIssue.notACollection),
      'null': (null, SmartCollectionImportIssue.notACollection),
      'no name': (without('name'), SmartCollectionImportIssue.name),
      'an empty name': (having('name', '  '), SmartCollectionImportIssue.name),
      'a name of 81 characters': (having('name', 'x' * 81), SmartCollectionImportIssue.name),
      'a name that is a number': (having('name', 5), SmartCollectionImportIssue.name),
      'no query': (without('query'), SmartCollectionImportIssue.query),
      'a query with a damaged condition': (
        having('query', {
          'base': {'mediaType': 'hologram'},
        }),
        SmartCollectionImportIssue.query,
      ),
      'a query with an unknown order': (
        having('query', {'base': <String, Object?>{}, 'sort': 'shuffled'}),
        SmartCollectionImportIssue.query,
      ),
      'no libraries': (without('scope'), SmartCollectionImportIssue.libraries),
      'libraries that follow and are fixed at once': (
        having('scope', {
          'follow': true,
          'libraries': {'mode': 'all'},
        }),
        SmartCollectionImportIssue.libraries,
      ),
      'fixed libraries with no library': (
        having('scope', {
          'libraries': {'mode': 'custom', 'ownerIds': <String>[]},
        }),
        SmartCollectionImportIssue.libraries,
      ),
      'pinned as text': (having('pinned', 'true'), SmartCollectionImportIssue.other),
      'a cover that is not an ID': (having('coverAssetId', '../secret'), SmartCollectionImportIssue.other),
    };

    for (final MapEntry(key: what, value: (bad, issue)) in cases.entries) {
      test('$what is left out and reported, and the others are imported', () {
        final result = import(fileWith([entry(name: 'Before'), bad, entry(name: 'After')]));

        expect(result.error, isNull);
        expect(result.collections.map((c) => c.name), ['Before', 'After']);
        expect(result.problems.single.position, 2);
        expect(result.problems.single.issue, issue);
      });
    }

    test('is reported with its name when the name could be read', () {
      final result = import(fileWith([entry(name: 'Broken one')..remove('query'), 'junk']));

      expect(result.collections, isEmpty);
      expect(result.problems, const [
        SmartCollectionImportProblem(position: 1, issue: SmartCollectionImportIssue.query, name: 'Broken one'),
        SmartCollectionImportProblem(position: 2, issue: SmartCollectionImportIssue.notACollection),
      ]);
    });
  });

  group('what an import never takes over', () {
    test('IDs, times and caches written into the file by hand', () {
      final forged = entry()
        ..['id'] = 'forged-id'
        ..['createdAt'] = '2001-01-01T00:00:00.000Z'
        ..['updatedAt'] = '2001-01-01T00:00:00.000Z'
        ..['cache'] = {
          'refreshedAt': '2026-03-02T10:30:00.000Z',
          'count': 99999,
          'exact': true,
          'previewAssetIds': ['forged-preview'],
        }
        ..['account'] = ownerKey;

      final imported = import(fileWith([forged])).collections.single;

      expect(imported.id, 'new-1');
      expect(imported.createdAt, importedAt);
      expect(imported.updatedAt, importedAt);
      expect(imported.cache, isNull);
      expect(jsonEncode(imported.toJson()), isNot(contains('forged')));
      expect(jsonEncode(imported.toJson()), isNot(contains(serverHost)));
    });

    test('an empty search is a valid collection', () {
      final imported = import(fileWith([entry()..['query'] = SkylabQuery.empty().toJson()])).collections.single;

      expect(imported.query.isEmpty, isTrue);
    });
  });

  group('sharing a file', () {
    late Directory directory;

    setUp(() async => directory = await Directory.systemTemp.createTemp('skylab_share_test'));
    tearDown(() async => directory.delete(recursive: true));

    test('the text is written to a file of the given name, shared, and deleted again', () async {
      String? sharedPath;
      String? sharedText;

      await shareTextFile(
        fileName: 'SkyLab-smart-collections-2026-12-04.json',
        text: '{"format": "skylab-smart-collections"}',
        directory: () async => directory,
        share: (path, origin) async {
          sharedPath = path;
          sharedText = await File(path).readAsString();
        },
      );

      expect(p.basename(sharedPath!), 'SkyLab-smart-collections-2026-12-04.json');
      expect(sharedText, '{"format": "skylab-smart-collections"}');
      expect(File(sharedPath!).existsSync(), isFalse);
      expect(directory.listSync(), isEmpty, reason: 'nothing is left in the temporary folder');
    });

    test('the file is deleted even when sharing fails', () async {
      await expectLater(
        shareTextFile(
          fileName: 'export.json',
          text: '{}',
          directory: () async => directory,
          share: (path, origin) async => throw const FileSystemException('share sheet failed'),
        ),
        throwsA(isA<FileSystemException>()),
      );

      expect(directory.listSync(), isEmpty);
    });

    test('a file name cannot point outside the temporary folder', () async {
      String? sharedPath;

      await shareTextFile(
        fileName: '../../outside.json',
        text: '{}',
        directory: () async => directory,
        share: (path, origin) async => sharedPath = path,
      );

      expect(p.basename(sharedPath!), 'outside.json');
      expect(p.isWithin(directory.path, sharedPath!), isTrue);
    });
  });
}
