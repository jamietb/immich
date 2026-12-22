import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/person.model.dart';
import 'package:immich_mobile/domain/models/tag.model.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/date_criterion.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/utils/option.dart';

import '../partner_search/helpers.dart';

/// Through real JSON text, as a file or an export would carry it.
Object? throughText(Object? json) => jsonDecode(jsonEncode(json));

/// Every key of a JSON value, at any depth.
Set<String> allKeys(Object? json) => switch (json) {
  final Map<Object?, Object?> map => {
    for (final entry in map.entries) ...{entry.key! as String, ...allKeys(entry.value)},
  },
  final List<Object?> list => {for (final item in list) ...allKeys(item)},
  _ => const {},
};

void main() {
  final empty = emptySearchFilter();

  /// A filter with every field set.
  final full = SearchFilter(
    context: 'sunrise on the beach',
    language: 'en-GB',
    assetId: 'asset-similar-to',
    tags: {
      const Tag(id: 'tag-2', value: 'holiday/2024'),
      const Tag(id: 'tag-1', value: 'family'),
    },
    people: {
      const Person(id: 'person-2', name: ''),
      const Person(id: 'person-1', name: 'Ada'),
    },
    location: const SearchLocationFilter(country: 'France', state: 'Île-de-France', city: 'Paris'),
    camera: const SearchCameraFilter(make: 'Apple', model: 'iPhone 17 Pro'),
    date: SearchDateFilter(takenAfter: DateTime.utc(2024, 1, 1), takenBefore: DateTime.utc(2024, 12, 31, 23, 59, 59)),
    rating: const SearchRatingFilter(rating: Option.some(4)),
    display: const SearchDisplayFilters(isNotInAlbum: true, isArchive: true, isFavorite: true),
    mediaType: AssetType.video,
  );

  group('the search text of a filter', () {
    test('each text mode is recognised and its text returned', () {
      final cases = {
        textFilter(context: 'red circle'): (SearchTextMode.smart, 'red circle'),
        textFilter(filename: 'IMG_0001'): (SearchTextMode.fileName, 'IMG_0001'),
        textFilter(description: 'birthday'): (SearchTextMode.description, 'birthday'),
        textFilter(ocr: 'invoice'): (SearchTextMode.ocr, 'invoice'),
      };
      cases.forEach((filter, expected) {
        expect(filter.textMode, expected.$1);
        expect(filter.searchText, expected.$2);
      });
    });

    test('a search without text has no text mode', () {
      expect(empty.textMode, isNull);
      expect(empty.searchText, '');
    });

    test('empty texts do not count: the search screen blanks the three modes it is not using', () {
      final asTheScreenBuildsIt = empty.copyWith(filename: 'IMG_0001', context: '', description: '', ocr: '');
      expect(asTheScreenBuildsIt.textMode, SearchTextMode.fileName);
      expect(asTheScreenBuildsIt.searchText, 'IMG_0001');
      expect(empty.copyWith(filename: '', context: '', description: '', ocr: '').textMode, isNull);
    });

    test('a ranked search is one with smart text or a reference asset', () {
      expect(textFilter(context: 'beach').isRanked, isTrue);
      expect(empty.copyWith(assetId: 'asset-1').isRanked, isTrue);
      expect(textFilter(context: '').isRanked, isFalse);
      expect(empty.copyWith(assetId: '').isRanked, isFalse);
      expect(textFilter(filename: 'beach').isRanked, isFalse);
      expect(textFilter(description: 'beach').isRanked, isFalse);
      expect(textFilter(ocr: 'beach').isRanked, isFalse);
      expect(empty.isRanked, isFalse);
    });

    test('only smart text, a reference asset, text recognition and tags need the server', () {
      expect(textFilter(context: 'beach').needsServer, isTrue);
      expect(empty.copyWith(assetId: 'asset-1').needsServer, isTrue);
      expect(textFilter(ocr: 'invoice').needsServer, isTrue);
      expect(
        empty
            .copyWith(
              tags: {const Tag(id: 't', value: 'family')},
            )
            .needsServer,
        isTrue,
      );
    });

    test('everything else can be answered on the device', () {
      final local = [
        empty,
        textFilter(filename: 'IMG'),
        textFilter(description: 'birthday'),
        textFilter(context: '', ocr: ''),
        empty.copyWith(tags: const {}),
        empty.copyWith(assetId: ''),
        empty.copyWith(language: 'en-GB'),
        empty.copyWith(
          people: {const Person(id: 'p', name: 'Ada')},
        ),
        empty.copyWith(
          location: const SearchLocationFilter(country: 'France', state: 'Brittany', city: 'Brest'),
        ),
        empty.copyWith(
          camera: const SearchCameraFilter(make: 'Apple', model: 'iPhone'),
        ),
        empty.copyWith(
          date: SearchDateFilter(takenAfter: DateTime.utc(2024), takenBefore: DateTime.utc(2025)),
        ),
        empty.copyWith(rating: const SearchRatingFilter(rating: Option.some(null))),
        empty.copyWith(rating: const SearchRatingFilter(rating: Option.some(5))),
        empty.copyWith(display: const SearchDisplayFilters(isNotInAlbum: true, isArchive: true, isFavorite: true)),
        empty.copyWith(mediaType: AssetType.video),
      ];
      for (final filter in local) {
        expect(filter.needsServer, isFalse, reason: '$filter');
      }
    });

    test('the filter with nothing set is empty', () {
      expect(empty.isEmpty, isTrue);
      expect(full.isEmpty, isFalse);
    });
  });

  group('a filter as JSON', () {
    test('nothing set writes nothing, and nothing reads as nothing set', () {
      expect(searchFilterToJson(empty), isEmpty);
      expect(searchFilterFromJson(null), empty);
      expect(searchFilterFromJson(const <String, Object?>{}), empty);
    });

    test('every field survives, also through JSON text', () {
      final single = <SearchFilter>[
        empty.copyWith(context: 'sunrise on the beach'),
        empty.copyWith(filename: 'IMG_0001.heic'),
        empty.copyWith(description: 'grandma\'s "90th" birthday – café'),
        empty.copyWith(ocr: 'TOTAL 12,50 €'),
        empty.copyWith(language: 'pt-BR'),
        empty.copyWith(assetId: 'asset-similar-to'),
        empty.copyWith(
          tags: {
            const Tag(id: 'tag-1', value: 'family'),
            const Tag(id: 'tag-2', value: 'holiday/2024'),
          },
        ),
        empty.copyWith(
          people: {
            const Person(id: 'person-1', name: 'Ada'),
            const Person(id: 'person-2', name: ''),
          },
        ),
        empty.copyWith(location: const SearchLocationFilter(country: 'France')),
        empty.copyWith(location: const SearchLocationFilter(state: 'Île-de-France')),
        empty.copyWith(location: const SearchLocationFilter(city: 'Paris')),
        empty.copyWith(camera: const SearchCameraFilter(make: 'Apple')),
        empty.copyWith(camera: const SearchCameraFilter(model: 'iPhone 17 Pro')),
        empty.copyWith(date: SearchDateFilter(takenAfter: DateTime.utc(2024, 2, 29, 12, 30, 15, 250))),
        empty.copyWith(date: SearchDateFilter(takenBefore: DateTime.utc(1999, 12, 31, 23, 59, 59))),
        empty.copyWith(rating: const SearchRatingFilter(rating: Option.some(null))),
        for (var stars = 1; stars <= 5; stars++) empty.copyWith(rating: SearchRatingFilter(rating: Option.some(stars))),
        empty.copyWith(display: const SearchDisplayFilters(isNotInAlbum: true, isArchive: false, isFavorite: false)),
        empty.copyWith(display: const SearchDisplayFilters(isNotInAlbum: false, isArchive: true, isFavorite: false)),
        empty.copyWith(display: const SearchDisplayFilters(isNotInAlbum: false, isArchive: false, isFavorite: true)),
        for (final type in AssetType.values) empty.copyWith(mediaType: type),
        full,
      ];
      for (final filter in single) {
        final json = searchFilterToJson(filter);
        expect(searchFilterFromJson(json), filter, reason: '$json');
        expect(searchFilterFromJson(throughText(json)), filter, reason: 'as text: $json');
      }
    });

    test('the three states of the rating filter stay apart', () {
      expect(searchFilterToJson(empty).containsKey('rating'), isFalse);
      expect(
        searchFilterToJson(empty.copyWith(rating: const SearchRatingFilter(rating: Option.some(null))))['rating'],
        'unrated',
      );
      expect(searchFilterToJson(empty.copyWith(rating: const SearchRatingFilter(rating: Option.some(3))))['rating'], 3);

      expect(searchFilterFromJson({'rating': 'unrated'})!.rating.rating, const Option<int?>.some(null));
      expect(searchFilterFromJson({'rating': 3})!.rating.rating, const Option<int?>.some(3));
      expect(searchFilterFromJson(const <String, Object?>{})!.rating.rating.isNone, isTrue);
    });

    test('each text mode is written under its own key', () {
      expect(searchFilterToJson(textFilter(context: 'a')), {'context': 'a'});
      expect(searchFilterToJson(textFilter(filename: 'b')), {'filename': 'b'});
      expect(searchFilterToJson(textFilter(description: 'c')), {'description': 'c'});
      expect(searchFilterToJson(textFilter(ocr: 'd')), {'ocr': 'd'});
    });

    test('a date is written as a UTC instant and comes back as the same instant', () {
      final local = DateTime(2024, 5, 1, 0, 0, 0);
      final json = searchFilterToJson(empty.copyWith(date: SearchDateFilter(takenAfter: local)));

      expect(json['takenAfter'], local.toUtc().toIso8601String());
      expect((json['takenAfter']! as String).endsWith('Z'), isTrue);
      expect(searchFilterFromJson(json)!.date.takenAfter!.isAtSameMomentAs(local), isTrue);
    });

    test('what is stored does not depend on the order things were chosen in', () {
      const ada = Person(id: 'person-1', name: 'Ada');
      const bob = Person(id: 'person-2', name: 'Bob');
      const family = Tag(id: 'tag-1', value: 'family');
      const holiday = Tag(id: 'tag-2', value: 'holiday');

      final one = jsonEncode(searchFilterToJson(empty.copyWith(people: {ada, bob}, tags: {family, holiday})));
      final other = jsonEncode(searchFilterToJson(empty.copyWith(people: {bob, ada}, tags: {holiday, family})));

      expect(one, other);
    });

    test('a person is stored by ID and name only', () {
      final withDates = Person(
        id: 'person-1',
        name: 'Ada',
        updatedAt: DateTime.utc(2026, 1, 1),
        birthDate: DateTime.utc(1990, 6, 1),
      );
      final json = searchFilterToJson(empty.copyWith(people: {withDates}));

      expect(json['people'], [
        {'id': 'person-1', 'name': 'Ada'},
      ]);
      expect(searchFilterFromJson(json)!.people, {const Person(id: 'person-1', name: 'Ada')});
    });

    test('empty texts and an empty tag set are not stored; they come back as absent', () {
      final asTheScreenBuildsIt = empty.copyWith(
        filename: 'IMG',
        context: '',
        description: '',
        ocr: '',
        tags: const {},
      );
      final json = searchFilterToJson(asTheScreenBuildsIt);

      expect(json, {'filename': 'IMG'});
      final restored = searchFilterFromJson(json)!;
      expect(restored.filename, 'IMG');
      expect(restored.context, isNull);
      expect(restored.description, isNull);
      expect(restored.ocr, isNull);
      expect(restored.tags, isNull);
      // The same search, by every measure the planner uses.
      expect(restored.textMode, asTheScreenBuildsIt.textMode);
      expect(restored.searchText, asTheScreenBuildsIt.searchText);
      expect(restored.needsServer, asTheScreenBuildsIt.needsServer);
      expect(restored.isEmpty, asTheScreenBuildsIt.isEmpty);
    });

    test('an empty text in a file reads as "not set"', () {
      final restored = searchFilterFromJson({'context': '', 'filename': '', 'country': '', 'make': ''})!;
      expect(restored, empty);
    });

    test('rejects anything that is not exactly a stored filter', () {
      final tooLong = 'x' * 2001;
      const person = {'id': 'person-1', 'name': 'Ada'};
      const tag = {'id': 'tag-1', 'value': 'family'};
      final invalid = <String, Object?>{
        'not a map: text': 'context=beach',
        'not a map: list': const <Object?>[],
        'not a map: number': 7,
        'context is a number': {'context': 5},
        'filename is a list': {
          'filename': ['a'],
        },
        'description is a bool': {'description': true},
        'ocr is a map': {'ocr': const <String, Object?>{}},
        'language is a number': {'language': 1},
        'assetId is a number': {'assetId': 12},
        'context too long': {'context': tooLong},
        'filename too long': {'filename': tooLong},
        'city too long': {'city': tooLong},
        'country is a number': {'country': 33},
        'state is a list': {'state': const <Object?>[]},
        'city is a bool': {'city': false},
        'make is a number': {'make': 1},
        'model is a map': {'model': const <String, Object?>{}},
        'people is not a list': {'people': person},
        'people entry is not a map': {
          'people': ['person-1'],
        },
        'person without id': {
          'people': [
            {'name': 'Ada'},
          ],
        },
        'person with empty id': {
          'people': [
            {'id': '', 'name': 'Ada'},
          ],
        },
        'person with numeric id': {
          'people': [
            {'id': 1, 'name': 'Ada'},
          ],
        },
        'person without name': {
          'people': [
            {'id': 'person-1'},
          ],
        },
        'one bad person among good ones': {
          'people': [person, 'x'],
        },
        'too many people': {
          'people': [
            for (var i = 0; i < 201; i++) {'id': 'person-$i', 'name': ''},
          ],
        },
        'tags is not a list': {'tags': 'family'},
        'tag without id': {
          'tags': [
            {'value': 'family'},
          ],
        },
        'tag with empty id': {
          'tags': [
            {'id': '', 'value': 'family'},
          ],
        },
        'tag without value': {
          'tags': [
            {'id': 'tag-1'},
          ],
        },
        'tag with numeric value': {
          'tags': [
            {'id': 'tag-1', 'value': 3},
          ],
        },
        'one bad tag among good ones': {
          'tags': [tag, null],
        },
        'too many tags': {
          'tags': [
            for (var i = 0; i < 201; i++) {'id': 'tag-$i', 'value': 'v'},
          ],
        },
        'rating 0': {'rating': 0},
        'rating 6': {'rating': 6},
        'rating negative': {'rating': -1},
        'rating as text': {'rating': '3'},
        'rating fractional': {'rating': 2.5},
        'rating bool': {'rating': true},
        'rating unknown word': {'rating': 'none'},
        'mediaType unknown': {'mediaType': 'gif'},
        'mediaType wrong case': {'mediaType': 'Video'},
        'mediaType number': {'mediaType': 2},
        'isNotInAlbum as text': {'isNotInAlbum': 'true'},
        'isArchive as number': {'isArchive': 1},
        'isFavorite as list': {'isFavorite': const <Object?>[]},
        'takenAfter is not a date': {'takenAfter': 'last tuesday'},
        'takenBefore is a number': {'takenBefore': 1704067200},
        'takenAfter is a bool': {'takenAfter': true},
      };
      invalid.forEach((reason, json) {
        expect(searchFilterFromJson(json), isNull, reason: reason);
        expect(SkylabQuery.fromJson({'base': json}), isNull, reason: 'inside a query: $reason');
      });
    });

    test('the limits themselves are accepted', () {
      final atLimit = empty.copyWith(
        context: 'x' * 500,
        people: {for (var i = 0; i < 200; i++) Person(id: 'person-$i', name: '')},
        tags: {for (var i = 0; i < 200; i++) Tag(id: 'tag-$i', value: 'v')},
      );
      expect(searchFilterFromJson(throughText(searchFilterToJson(atLimit))), atLimit);
    });

    test('whatever is written can be read: a search text of more than 500 characters', () {
      final long = empty.copyWith(description: 'x' * 501);
      expect(searchFilterFromJson(searchFilterToJson(long)), isNotNull);
    });

    test('holds the conditions and nothing about the account, the server or the libraries', () {
      const allowed = {
        'context', 'filename', 'description', 'ocr', 'language', 'assetId', 'tags', 'people', 'country', 'state', //
        'city', 'make', 'model', 'takenAfter', 'takenBefore', 'rating', 'isNotInAlbum', 'isArchive', 'isFavorite',
        'mediaType',
      };
      final json = searchFilterToJson(full.copyWith(filename: 'IMG', description: 'birthday', ocr: 'invoice'));

      expect(json.keys.toSet(), allowed, reason: 'every field is written, and no other');
      expect(allKeys(json).difference({...allowed, 'id', 'name', 'value'}), isEmpty);
    });
  });

  group('SkylabQuery', () {
    const advanced = AdvancedCriteria(
      keywords: KeywordCriteria(include: ['beach']),
      dates: [DateFilter(criterion: PresetDate(RelativeDatePreset.last30Days))],
    );

    test('a query with nothing asked for is empty, whatever its order', () {
      expect(SkylabQuery.empty().isEmpty, isTrue);
      expect(
        SkylabQuery(base: empty, sort: SearchSort.fileName).isEmpty,
        isTrue,
        reason: 'an order asks for nothing',
      );
      expect(
        SkylabQuery(
          base: empty.copyWith(filename: '', tags: const {}),
        ).isEmpty,
        isTrue,
      );
    });

    test('a base filter or an advanced condition alone makes it a search', () {
      expect(SkylabQuery(base: textFilter(filename: 'IMG')).isEmpty, isFalse);
      expect(SkylabQuery(base: empty, advanced: advanced).isEmpty, isFalse);
      expect(
        SkylabQuery(
          base: empty,
          advanced: const AdvancedCriteria(organisation: OrganisationCriteria(favourite: false)),
        ).isEmpty,
        isFalse,
      );
    });

    test('defaults: no advanced conditions, automatic order', () {
      final query = SkylabQuery(base: textFilter(filename: 'IMG'));
      expect(query.advanced, AdvancedCriteria.none);
      expect(query.advanced.isEmpty, isTrue);
      expect(query.sort, SearchSort.automatic);
    });

    group('the order results really come in', () {
      test('automatic is best match first for a ranked search', () {
        expect(SkylabQuery(base: textFilter(context: 'beach')).effectiveSort, SearchSort.automatic);
        expect(SkylabQuery(base: empty.copyWith(assetId: 'asset-1')).effectiveSort, SearchSort.automatic);
      });

      test('automatic is newest first for every other search', () {
        for (final base in [empty, textFilter(filename: 'IMG'), textFilter(description: 'x'), textFilter(ocr: 'x')]) {
          expect(SkylabQuery(base: base).effectiveSort, SearchSort.takenNewest, reason: '$base');
        }
        expect(SkylabQuery(base: empty, advanced: advanced).effectiveSort, SearchSort.takenNewest);
      });

      test('an explicit order is used as chosen, ranked search or not', () {
        for (final sort in SearchSort.values.where((sort) => sort != SearchSort.automatic)) {
          expect(
            SkylabQuery(
              base: textFilter(context: 'beach'),
              sort: sort,
            ).effectiveSort,
            sort,
          );
          expect(
            SkylabQuery(
              base: textFilter(filename: 'beach'),
              sort: sort,
            ).effectiveSort,
            sort,
          );
        }
      });
    });

    test('copyWith changes one part', () {
      final query = SkylabQuery(
        base: textFilter(filename: 'IMG'),
        advanced: advanced,
        sort: SearchSort.fileName,
      );

      expect(query.copyWith(), query);
      expect(query.copyWith(base: empty).base, empty);
      expect(query.copyWith(base: empty).advanced, advanced);
      expect(query.copyWith(advanced: AdvancedCriteria.none).advanced.isEmpty, isTrue);
      expect(query.copyWith(advanced: AdvancedCriteria.none).sort, SearchSort.fileName);
      expect(query.copyWith(sort: SearchSort.automatic).sort, SearchSort.automatic);
      expect(query.copyWith(sort: SearchSort.automatic).base, query.base);
    });

    test('compares by value', () {
      // Built at run time, so the two sides of each comparison are different objects.
      final word = ['be', 'ach'].join();
      SkylabQuery make() => SkylabQuery(
        base: textFilter(filename: 'IMG'),
        advanced: AdvancedCriteria(
          keywords: KeywordCriteria(include: [word]),
          dates: [DateFilter(criterion: RollingDate(word.length, RollingUnit.days))],
        ),
        sort: SearchSort.fileName,
      );
      expect(identical(make().advanced, make().advanced), isFalse);

      expect(make(), make());
      expect(make().hashCode, make().hashCode);
      expect(make().copyWith(sort: SearchSort.takenOldest), isNot(make()));
      expect(make().copyWith(base: textFilter(filename: 'IMG2')), isNot(make()));
      expect(make().copyWith(advanced: AdvancedCriteria.none), isNot(make()));
    });

    group('as JSON', () {
      test('writes the base always, the rest only when set', () {
        expect(SkylabQuery.empty().toJson(), {'base': const <String, Object?>{}});
        expect(
          SkylabQuery(
            base: textFilter(filename: 'IMG'),
            advanced: advanced,
            sort: SearchSort.fileName,
          ).toJson(),
          {
            'base': {'filename': 'IMG'},
            'advanced': advanced.toJson(),
            'sort': 'fileName',
          },
        );
      });

      test('round-trips with every order, with and without advanced conditions', () {
        for (final sort in SearchSort.values) {
          for (final criteria in [AdvancedCriteria.none, advanced]) {
            for (final base in [empty, full, textFilter(ocr: 'invoice')]) {
              final query = SkylabQuery(base: base, advanced: criteria, sort: sort);
              expect(SkylabQuery.fromJson(query.toJson()), query);
              expect(SkylabQuery.fromJson(throughText(query.toJson())), query);
            }
          }
        }
      });

      group('relevance, the second order and assets taken out (SL-005)', () {
        const strict = RelevanceSettings(preset: RelevancePreset.strict, candidateLimit: 250);
        final smart = textFilter(context: 'a motorbike');

        test('are written only where they say something', () {
          final query = SkylabQuery(
            base: smart,
            sort: SearchSort.durationLongest,
            thenBy: SearchSort.fileName,
            relevance: strict,
            excluded: const {'b', 'a'},
          );
          expect(query.toJson(), {
            'base': {'context': 'a motorbike'},
            'sort': 'durationLongest',
            'thenBy': 'fileName',
            'relevance': {'preset': 'strict', 'candidates': 250},
            'excluded': ['a', 'b'],
          });
          expect(SkylabQuery.fromJson(throughText(query.toJson())), query);

          // A search the server does not rank has nothing to cut: no setting is stored for it.
          final onDevice = SkylabQuery(
            base: textFilter(filename: 'IMG'),
            relevance: strict,
          );
          expect(onDevice.toJson().keys, ['base']);
          expect(onDevice.canonical.relevance, isNull);
          // A second order after the default order, or by the field of the first, says nothing.
          expect(SkylabQuery(base: smart, thenBy: SearchSort.fileName).toJson().keys, ['base']);
          expect(
            SkylabQuery(base: smart, sort: SearchSort.fileName, thenBy: SearchSort.fileNameDescending).toJson().keys,
            ['base', 'sort'],
          );
        });

        test('a search without them is stored exactly as before, and reads back without them', () {
          final before = SkylabQuery(base: smart, advanced: advanced, sort: SearchSort.durationLongest);

          expect(before.toJson().keys, ['base', 'advanced', 'sort']);
          final read = SkylabQuery.fromJson(before.toJson())!;
          expect(read.relevance, isNull, reason: 'no setting is not "the standard setting"');
          expect(read.effectiveRelevance, isNull);
          expect(read.thenBy, isNull);
          expect(read.excluded, isEmpty);
        });

        test('every preset and every limit survives', () {
          for (final preset in RelevancePreset.values) {
            for (final limit in RelevanceSettings.candidateLimits) {
              final query = SkylabQuery(
                base: smart,
                relevance: RelevanceSettings(preset: preset, candidateLimit: limit),
              );
              expect(SkylabQuery.fromJson(throughText(query.toJson())), query, reason: '$preset, $limit');
            }
          }
        });

        test('equality and copies take them into account', () {
          final query = SkylabQuery(base: smart, sort: SearchSort.fileName, relevance: strict);

          expect(query, SkylabQuery(base: smart, sort: SearchSort.fileName, relevance: strict));
          expect(query, isNot(query.copyWith(relevance: () => null)));
          expect(query, isNot(query.copyWith(relevance: () => RelevanceSettings.standard)));
          expect(query, isNot(query.copyWith(thenBy: () => SearchSort.takenOldest)));
          expect(query, isNot(query.copyWith(excluded: const {'a'})));
          expect(query.copyWith(sort: SearchSort.takenNewest).relevance, strict, reason: 'kept unless named');
          expect(query.copyWith(excluded: const {'a'}).hashCode, query.copyWith(excluded: const {'a'}).hashCode);
        });

        test('rejects what this version would not have written', () {
          Map<String, Object?> stored(String key, Object? value) => {
            'base': {'context': 'a motorbike'},
            'sort': 'durationLongest',
            key: value,
          };
          final invalid = <String, Map<String, Object?>>{
            'a preset that does not exist': stored('relevance', {'preset': 'psychic'}),
            'no preset': stored('relevance', {'candidates': 250}),
            'a limit that cannot be chosen': stored('relevance', {'preset': 'strict', 'candidates': 123}),
            'a limit that is not a number': stored('relevance', {'preset': 'strict', 'candidates': '250'}),
            'a threshold of somebody else\'s making': stored('relevance', {'preset': 'strict', 'maxDistance': 0.7}),
            'a setting that is not a map': stored('relevance', 'strict'),
            'an order that does not exist': stored('thenBy', 'byColour'),
            'excluded that is not a list': stored('excluded', 'asset-1'),
            'an excluded ID that is not text': stored('excluded', [1]),
            'an empty excluded ID': stored('excluded', ['']),
            'more excluded than a search holds': stored('excluded', [
              for (var i = 0; i <= maxExcludedAssets; i++) 'asset-$i',
            ]),
            'a part of a later version': stored('minimumScore', 0.4),
          };
          invalid.forEach((what, json) => expect(SkylabQuery.fromJson(json), isNull, reason: what));
          expect(
            SkylabQuery.fromJson(stored('excluded', [for (var i = 0; i < maxExcludedAssets; i++) 'asset-$i'])),
            isNotNull,
            reason: 'the limit itself is accepted',
          );
        });
      });

      test('absent parts read as their defaults', () {
        expect(SkylabQuery.fromJson(const <String, Object?>{}), SkylabQuery.empty());
        final query = SkylabQuery.fromJson({
          'base': {'filename': 'IMG'},
        })!;
        expect(query.advanced.isEmpty, isTrue);
        expect(query.sort, SearchSort.automatic);
      });

      test('rejects a query when any part of it is invalid', () {
        const base = {'filename': 'IMG'};
        final invalid = <String, Object?>{
          'null': null,
          'text': 'IMG',
          'list': const <Object?>[],
          'base is a list': {'base': const <Object?>[]},
          'base is text': {'base': 'IMG'},
          'base with a bad field': {
            'base': {'rating': 9},
          },
          'unknown sort': {'base': base, 'sort': 'random'},
          'sort wrong case': {'base': base, 'sort': 'FileName'},
          'sort is a number': {'base': base, 'sort': 3},
          'advanced is a list': {'base': base, 'advanced': const <Object?>[]},
          'advanced with a bad range': {
            'base': base,
            'advanced': {
              'camera': {
                'iso': {'min': 800, 'max': 100},
              },
            },
          },
          'advanced with a bad date': {
            'base': base,
            'advanced': {
              'dates': [
                {
                  'field': 'taken',
                  'when': {'kind': 'preset', 'preset': 'someday'},
                },
              ],
            },
          },
        };
        invalid.forEach((reason, json) => expect(SkylabQuery.fromJson(json), isNull, reason: reason));
      });

      test('a relative date is stored as the rule, not as dates', () {
        final json = jsonEncode(SkylabQuery(base: empty, advanced: advanced).toJson());
        expect(json, contains('last30Days'));
        expect(json, isNot(contains('${DateTime.now().year}-')));
      });

      test('nothing in it names an account, a server or a library', () {
        final everything = SkylabQuery(
          base: full,
          advanced: const AdvancedCriteria(
            keywords: KeywordCriteria(include: ['a'], exclude: ['b']),
            people: PeopleCriteria(
              any: [NamedRef(id: 'person-1', name: 'Ada')],
              none: [NamedRef(id: 'person-2', name: 'Bob')],
              onlySelected: true,
              faces: FacePresence.recognised,
            ),
            dates: [DateFilter(criterion: OnThisDay())],
            location: LocationCriteria(
              countries: {'France'},
              hasGps: true,
              near: GeoRadius(latitude: 48.85, longitude: 2.35, kilometres: 5, label: 'Paris'),
            ),
            media: MediaCriteria(kinds: {MediaKind.photo}, fileSize: NumRange(min: 1)),
            camera: CameraCriteria(makes: {'Apple'}, iso: NumRange(max: 800)),
            organisation: OrganisationCriteria(
              favourite: true,
              albumsAny: [NamedRef(id: 'album-1', name: 'Trips')],
              rating: NumRange(min: 3),
            ),
          ),
          sort: SearchSort.ratingHighest,
        ).toJson();

        expect(everything.keys.toSet(), {'base', 'advanced', 'sort'});
        final suspicious = RegExp(
          'owner|user|account|server|url|host|token|librar|scope|email|session',
          caseSensitive: false,
        );
        expect(allKeys(everything).where(suspicious.hasMatch), isEmpty);
        final text = jsonEncode(everything);
        for (final secret in [ownerId, alexId, 'https://', 'http://', '@']) {
          expect(text, isNot(contains(secret)));
        }
      });
    });
  });
}
