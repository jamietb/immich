import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/date_criterion.dart';

/// Through real JSON text, as a file or an export would carry it.
Object? throughText(Object? json) => jsonDecode(jsonEncode(json));

const ada = NamedRef(id: 'person-ada', name: 'Ada');
const bob = NamedRef(id: 'person-bob', name: 'Bob');
const trips = NamedRef(id: 'album-trips', name: 'Trips');
const work = NamedRef(id: 'album-work', name: 'Work');
const paris = GeoRadius(latitude: 48.8566, longitude: 2.3522, kilometres: 12.5, label: 'Paris');

const lastMonth = DateFilter(criterion: PresetDate(RelativeDatePreset.lastMonth));
final uploadedIn2024 = DateFilter(
  field: DateField.uploaded,
  criterion: CalendarDates(years: const [2024]),
);

/// Criteria with exactly one condition switched on, for every condition there is.
final Map<AdvancedFilterKey, AdvancedCriteria> single = {
  AdvancedFilterKey.includeTerms: const AdvancedCriteria(keywords: KeywordCriteria(include: ['beach', 'sunset'])),
  AdvancedFilterKey.excludeTerms: const AdvancedCriteria(keywords: KeywordCriteria(exclude: ['screenshot'])),
  AdvancedFilterKey.peopleAny: const AdvancedCriteria(people: PeopleCriteria(any: [ada, bob])),
  AdvancedFilterKey.peopleNone: const AdvancedCriteria(people: PeopleCriteria(none: [bob])),
  AdvancedFilterKey.peopleOnlySelected: const AdvancedCriteria(people: PeopleCriteria(onlySelected: true)),
  AdvancedFilterKey.faces: const AdvancedCriteria(people: PeopleCriteria(faces: FacePresence.unnamed)),
  AdvancedFilterKey.date: const AdvancedCriteria(dates: [lastMonth]),
  AdvancedFilterKey.countries: const AdvancedCriteria(location: LocationCriteria(countries: {'France', 'Italy'})),
  AdvancedFilterKey.states: const AdvancedCriteria(location: LocationCriteria(states: {'Brittany'})),
  AdvancedFilterKey.cities: const AdvancedCriteria(location: LocationCriteria(cities: {'Brest'})),
  AdvancedFilterKey.hasGps: const AdvancedCriteria(location: LocationCriteria(hasGps: false)),
  AdvancedFilterKey.near: const AdvancedCriteria(location: LocationCriteria(near: paris)),
  AdvancedFilterKey.kinds: const AdvancedCriteria(media: MediaCriteria(kinds: {MediaKind.photo, MediaKind.other})),
  AdvancedFilterKey.livePhoto: const AdvancedCriteria(media: MediaCriteria(livePhoto: true)),
  AdvancedFilterKey.screenshot: const AdvancedCriteria(media: MediaCriteria(screenshot: false)),
  AdvancedFilterKey.edited: const AdvancedCriteria(media: MediaCriteria(edited: true)),
  AdvancedFilterKey.formats: const AdvancedCriteria(media: MediaCriteria(formats: {FileFormat.heic, FileFormat.raw})),
  AdvancedFilterKey.extensions: const AdvancedCriteria(media: MediaCriteria(extensions: {'dng', 'mp4'})),
  AdvancedFilterKey.fileSize: const AdvancedCriteria(media: MediaCriteria(fileSize: NumRange(min: 1048576))),
  AdvancedFilterKey.width: const AdvancedCriteria(media: MediaCriteria(width: NumRange(min: 1920))),
  AdvancedFilterKey.height: const AdvancedCriteria(media: MediaCriteria(height: NumRange(max: 1080))),
  AdvancedFilterKey.megapixels: const AdvancedCriteria(media: MediaCriteria(megapixels: NumRange(min: 12, max: 48))),
  AdvancedFilterKey.aspectRatio: const AdvancedCriteria(
    media: MediaCriteria(aspectRatio: NumRange(min: 1.3, max: 1.8)),
  ),
  AdvancedFilterKey.orientations: const AdvancedCriteria(
    media: MediaCriteria(orientations: {PictureOrientation.portrait, PictureOrientation.square}),
  ),
  AdvancedFilterKey.duration: const AdvancedCriteria(media: MediaCriteria(duration: NumRange(min: 10, max: 600))),
  AdvancedFilterKey.makes: const AdvancedCriteria(camera: CameraCriteria(makes: {'Apple', 'FUJIFILM'})),
  AdvancedFilterKey.models: const AdvancedCriteria(camera: CameraCriteria(models: {'X-T5'})),
  AdvancedFilterKey.lenses: const AdvancedCriteria(camera: CameraCriteria(lenses: {'XF 35mm F1.4 R'})),
  AdvancedFilterKey.iso: const AdvancedCriteria(camera: CameraCriteria(iso: NumRange(min: 100, max: 800))),
  AdvancedFilterKey.aperture: const AdvancedCriteria(camera: CameraCriteria(aperture: NumRange(max: 2.8))),
  AdvancedFilterKey.focalLength: const AdvancedCriteria(camera: CameraCriteria(focalLength: NumRange(min: 35))),
  AdvancedFilterKey.exposure: const AdvancedCriteria(camera: CameraCriteria(exposure: NumRange(max: 0.004))),
  AdvancedFilterKey.hasCameraInfo: const AdvancedCriteria(camera: CameraCriteria(hasCameraInfo: false)),
  AdvancedFilterKey.favourite: const AdvancedCriteria(organisation: OrganisationCriteria(favourite: true)),
  AdvancedFilterKey.inAnyAlbum: const AdvancedCriteria(organisation: OrganisationCriteria(inAnyAlbum: false)),
  AdvancedFilterKey.albumsAny: const AdvancedCriteria(organisation: OrganisationCriteria(albumsAny: [trips, work])),
  AdvancedFilterKey.albumsNone: const AdvancedCriteria(organisation: OrganisationCriteria(albumsNone: [work])),
  AdvancedFilterKey.stacked: const AdvancedCriteria(organisation: OrganisationCriteria(stacked: true)),
  AdvancedFilterKey.hasDescription: const AdvancedCriteria(organisation: OrganisationCriteria(hasDescription: false)),
  AdvancedFilterKey.rating: const AdvancedCriteria(
    organisation: OrganisationCriteria(rating: NumRange(min: 3, max: 5)),
  ),
};

/// Criteria with every condition switched on, and two date conditions.
final everything = AdvancedCriteria(
  keywords: const KeywordCriteria(include: ['beach', 'sunset'], includeMatch: TermMatch.any, exclude: ['screenshot']),
  people: const PeopleCriteria(
    any: [ada, bob],
    none: [NamedRef(id: 'person-eve', name: '')],
    onlySelected: true,
    faces: FacePresence.recognised,
  ),
  dates: [lastMonth, uploadedIn2024],
  location: const LocationCriteria(
    countries: {'France', 'Italy'},
    states: {'Brittany'},
    cities: {'Brest', 'Roma'},
    hasGps: true,
    near: paris,
  ),
  media: const MediaCriteria(
    kinds: {MediaKind.photo, MediaKind.video},
    livePhoto: false,
    screenshot: false,
    edited: true,
    formats: {FileFormat.jpeg, FileFormat.heic},
    extensions: {'jpg', 'heic'},
    fileSize: NumRange(min: 1024, max: 52428800),
    width: NumRange(min: 1920),
    height: NumRange(min: 1080),
    megapixels: NumRange(min: 2, max: 61),
    aspectRatio: NumRange(min: 1.3, max: 1.8),
    orientations: {PictureOrientation.landscape},
    duration: NumRange(max: 90),
  ),
  camera: const CameraCriteria(
    makes: {'Apple'},
    models: {'iPhone 17 Pro'},
    lenses: {'iPhone 17 Pro back triple camera 6.765mm f/1.78'},
    iso: NumRange(min: 50, max: 3200),
    aperture: NumRange(min: 1.4, max: 8),
    focalLength: NumRange(min: 13, max: 120),
    exposure: NumRange(min: 0.0005, max: 0.033),
    hasCameraInfo: true,
  ),
  organisation: const OrganisationCriteria(
    favourite: false,
    inAnyAlbum: true,
    albumsAny: [trips],
    albumsNone: [work],
    stacked: false,
    hasDescription: true,
    rating: NumRange(min: 4),
  ),
);

void main() {
  group('the register of conditions', () {
    test('this test knows every condition there is', () {
      expect(
        single.keys.toSet(),
        AdvancedFilterKey.values.toSet(),
        reason: 'a new AdvancedFilterKey needs an entry in `single`, and so a place in every test below',
      );
    });

    test('no conditions: empty, nothing active, nothing written', () {
      expect(AdvancedCriteria.none.isEmpty, isTrue);
      expect(AdvancedCriteria.none.active, isEmpty);
      expect(AdvancedCriteria.none.activeCount, 0);
      expect(AdvancedCriteria.none.toJson(), isEmpty);
    });

    for (final key in AdvancedFilterKey.values) {
      group(key.name, () {
        // Looked up when the test runs, so a missing entry fails the test above, not the file.
        AdvancedCriteria criteria() => single[key]!;

        test('alone it is the one active condition', () {
          expect(criteria().isEmpty, isFalse);
          expect(criteria().active, [ActiveFilter(key)]);
          expect(criteria().activeCount, 1);
        });

        test('switching it off leaves nothing', () {
          final without = criteria().without(ActiveFilter(key));
          expect(without, AdvancedCriteria.none);
          expect(without.isEmpty, isTrue);
          expect(without.toJson(), isEmpty);
        });

        test('switching it off among all the others removes exactly this one', () {
          final without = everything.without(ActiveFilter(key));
          final expected = [...everything.active]..remove(ActiveFilter(key));
          if (key == AdvancedFilterKey.date) {
            // The second date condition moves up to index 0.
            expect(without.active.where((filter) => filter.key == key), [const ActiveFilter(AdvancedFilterKey.date)]);
            expect(without.dates, [uploadedIn2024]);
            expect(without.activeCount, everything.activeCount - 1);
          } else {
            expect(without.active, expected);
          }
          for (final other in AdvancedFilterKey.values.where((other) => other != key)) {
            expect(without.active.any((filter) => filter.key == other), isTrue, reason: '${other.name} must stay');
          }
          expect(without, isNot(everything));
        });

        test('switching another condition off leaves it alone', () {
          for (final other in AdvancedFilterKey.values.where((other) => other != key)) {
            expect(criteria().without(ActiveFilter(other)), criteria(), reason: 'without ${other.name}');
          }
        });

        test('survives storage unchanged, also through JSON text', () {
          final json = criteria().toJson();
          expect(json, hasLength(1), reason: 'one section is written');
          expect(AdvancedCriteria.fromJson(json), criteria());
          expect(AdvancedCriteria.fromJson(throughText(json)), criteria());
          expect(AdvancedCriteria.fromJson(throughText(json))!.active, [ActiveFilter(key)]);
        });

        test('makes the criteria differ from "no conditions" and from every other condition', () {
          expect(criteria(), isNot(AdvancedCriteria.none));
          for (final other in AdvancedFilterKey.values.where((other) => other != key)) {
            expect(criteria(), isNot(single[other]), reason: other.name);
          }
        });
      });
    }
  });

  group('all conditions together', () {
    test('are listed once each, in the order of the filter sheet', () {
      final keys = everything.active.map((filter) => filter.key).toList();
      expect(keys.toSet().toList(), AdvancedFilterKey.values, reason: 'the order of AdvancedFilterKey');
      expect(everything.activeCount, AdvancedFilterKey.values.length + 1, reason: 'two date conditions');
      expect(everything.active.where((filter) => filter.key == AdvancedFilterKey.date), [
        const ActiveFilter(AdvancedFilterKey.date),
        const ActiveFilter(AdvancedFilterKey.date, 1),
      ]);
    });

    test('survive storage unchanged, also through JSON text', () {
      final json = everything.toJson();
      expect(json.keys, ['keywords', 'people', 'dates', 'location', 'media', 'camera', 'organisation']);
      expect(AdvancedCriteria.fromJson(json), everything);
      final restored = AdvancedCriteria.fromJson(throughText(json))!;
      expect(restored, everything);
      expect(restored.hashCode, everything.hashCode);
      expect(restored.active, everything.active);
      expect(jsonEncode(restored.toJson()), jsonEncode(json), reason: 'writing is stable');
    });

    test('switching them off one by one ends with nothing', () {
      var criteria = everything;
      while (criteria.active.isNotEmpty) {
        final before = criteria.activeCount;
        criteria = criteria.without(criteria.active.first);
        expect(criteria.activeCount, before - 1);
      }
      expect(criteria, AdvancedCriteria.none);
    });

    test('each date condition is switched off by its own index', () {
      final three = AdvancedCriteria(
        dates: [
          lastMonth,
          uploadedIn2024,
          const DateFilter(criterion: OnThisDay()),
        ],
      );

      expect(three.without(const ActiveFilter(AdvancedFilterKey.date, 1)).dates, [
        lastMonth,
        const DateFilter(criterion: OnThisDay()),
      ]);
      expect(three.without(const ActiveFilter(AdvancedFilterKey.date, 2)).dates, [lastMonth, uploadedIn2024]);
      expect(three.without(const ActiveFilter(AdvancedFilterKey.date)).dates.first, uploadedIn2024);
      expect(three.without(const ActiveFilter(AdvancedFilterKey.date, 7)), three, reason: 'no such condition');
    });

    test('switching the words to look for off keeps the words to leave out, and the other way round', () {
      const both = AdvancedCriteria(
        keywords: KeywordCriteria(include: ['a'], exclude: ['b']),
      );
      expect(both.without(const ActiveFilter(AdvancedFilterKey.includeTerms)).keywords.exclude, ['b']);
      expect(both.without(const ActiveFilter(AdvancedFilterKey.excludeTerms)).keywords.include, ['a']);
    });
  });

  group('equality', () {
    test('does not depend on the order values were chosen in', () {
      const one = AdvancedCriteria(
        people: PeopleCriteria(any: [ada, bob]),
        location: LocationCriteria(countries: {'France', 'Italy'}),
        media: MediaCriteria(kinds: {MediaKind.photo, MediaKind.video}, extensions: {'jpg', 'png'}),
        organisation: OrganisationCriteria(albumsAny: [trips, work]),
      );
      const other = AdvancedCriteria(
        people: PeopleCriteria(any: [bob, ada]),
        location: LocationCriteria(countries: {'Italy', 'France'}),
        media: MediaCriteria(kinds: {MediaKind.video, MediaKind.photo}, extensions: {'png', 'jpg'}),
        organisation: OrganisationCriteria(albumsAny: [work, trips]),
      );
      expect(one, other);
      expect(one.hashCode, other.hashCode);
      expect(jsonEncode(one.toJson()), jsonEncode(other.toJson()), reason: 'and neither does what is stored');
    });

    test('the order of the words and of the date conditions does matter', () {
      expect(const KeywordCriteria(include: ['a', 'b']), isNot(const KeywordCriteria(include: ['b', 'a'])));
      expect(
        AdvancedCriteria(dates: [lastMonth, uploadedIn2024]),
        isNot(AdvancedCriteria(dates: [uploadedIn2024, lastMonth])),
      );
    });

    test('a person or album is the same whatever name it carries', () {
      expect(ada, const NamedRef(id: 'person-ada', name: 'Ada Lovelace'));
      expect(ada.hashCode, const NamedRef(id: 'person-ada', name: 'Ada Lovelace').hashCode);
      expect(ada, isNot(bob));
      expect(
        const PeopleCriteria(any: [ada]),
        const PeopleCriteria(
          any: [NamedRef(id: 'person-ada', name: 'renamed')],
        ),
      );
    });

    test('a place is the same whatever label it carries', () {
      const unlabelled = GeoRadius(latitude: 48.8566, longitude: 2.3522, kilometres: 12.5);
      expect(paris, unlabelled);
      expect(paris.hashCode, unlabelled.hashCode);
      expect(paris, isNot(const GeoRadius(latitude: 48.8566, longitude: 2.3522, kilometres: 13)));
    });

    test('"all" or "any" only matters while there are words to look for', () {
      expect(
        const KeywordCriteria(exclude: ['x'], includeMatch: TermMatch.any),
        const KeywordCriteria(exclude: ['x'], includeMatch: TermMatch.all),
      );
      expect(
        const KeywordCriteria(exclude: ['x'], includeMatch: TermMatch.any).hashCode,
        const KeywordCriteria(exclude: ['x'], includeMatch: TermMatch.all).hashCode,
      );
      expect(
        const KeywordCriteria(include: ['x'], includeMatch: TermMatch.any),
        isNot(const KeywordCriteria(include: ['x'], includeMatch: TermMatch.all)),
      );
    });

    test('every single difference is noticed', () {
      final variants = <AdvancedCriteria>[
        everything.copyWith(keywords: everything.keywords.copyWith(include: const ['beach'])),
        everything.copyWith(keywords: everything.keywords.copyWith(includeMatch: TermMatch.all)),
        everything.copyWith(keywords: everything.keywords.copyWith(exclude: const [])),
        everything.copyWith(people: everything.people.copyWith(any: const [ada])),
        everything.copyWith(people: everything.people.copyWith(none: const [])),
        everything.copyWith(people: everything.people.copyWith(onlySelected: false)),
        everything.copyWith(people: everything.people.copyWith(faces: () => FacePresence.none)),
        everything.copyWith(people: everything.people.copyWith(faces: () => null)),
        everything.copyWith(dates: [lastMonth]),
        everything.copyWith(location: everything.location.copyWith(countries: const {'France'})),
        everything.copyWith(location: everything.location.copyWith(states: const {})),
        everything.copyWith(location: everything.location.copyWith(cities: const {'Brest'})),
        everything.copyWith(location: everything.location.copyWith(hasGps: () => false)),
        everything.copyWith(location: everything.location.copyWith(hasGps: () => null)),
        everything.copyWith(location: everything.location.copyWith(near: () => null)),
        everything.copyWith(media: everything.media.copyWith(kinds: const {MediaKind.photo})),
        everything.copyWith(media: everything.media.copyWith(livePhoto: () => true)),
        everything.copyWith(media: everything.media.copyWith(screenshot: () => null)),
        everything.copyWith(media: everything.media.copyWith(edited: () => false)),
        everything.copyWith(media: everything.media.copyWith(formats: const {FileFormat.jpeg})),
        everything.copyWith(media: everything.media.copyWith(extensions: const {'jpg'})),
        everything.copyWith(media: everything.media.copyWith(fileSize: const NumRange(min: 1024))),
        everything.copyWith(media: everything.media.copyWith(width: const NumRange(min: 1921))),
        everything.copyWith(media: everything.media.copyWith(height: NumRange.none)),
        everything.copyWith(media: everything.media.copyWith(megapixels: const NumRange(min: 2))),
        everything.copyWith(media: everything.media.copyWith(aspectRatio: const NumRange(max: 1.8))),
        everything.copyWith(media: everything.media.copyWith(orientations: const {})),
        everything.copyWith(media: everything.media.copyWith(duration: const NumRange(max: 91))),
        everything.copyWith(camera: everything.camera.copyWith(makes: const {'Sony'})),
        everything.copyWith(camera: everything.camera.copyWith(models: const {})),
        everything.copyWith(camera: everything.camera.copyWith(lenses: const {})),
        everything.copyWith(camera: everything.camera.copyWith(iso: const NumRange(min: 50))),
        everything.copyWith(camera: everything.camera.copyWith(aperture: NumRange.none)),
        everything.copyWith(camera: everything.camera.copyWith(focalLength: const NumRange(min: 13))),
        everything.copyWith(camera: everything.camera.copyWith(exposure: const NumRange(max: 0.033))),
        everything.copyWith(camera: everything.camera.copyWith(hasCameraInfo: () => null)),
        everything.copyWith(organisation: everything.organisation.copyWith(favourite: () => true)),
        everything.copyWith(organisation: everything.organisation.copyWith(inAnyAlbum: () => null)),
        everything.copyWith(organisation: everything.organisation.copyWith(albumsAny: const [])),
        everything.copyWith(organisation: everything.organisation.copyWith(albumsNone: const [trips])),
        everything.copyWith(organisation: everything.organisation.copyWith(stacked: () => true)),
        everything.copyWith(organisation: everything.organisation.copyWith(hasDescription: () => false)),
        everything.copyWith(organisation: everything.organisation.copyWith(rating: const NumRange(min: 5))),
      ];
      for (final (index, variant) in variants.indexed) {
        expect(variant, isNot(everything), reason: 'variant $index');
        expect(AdvancedCriteria.fromJson(throughText(variant.toJson())), variant, reason: 'variant $index is storable');
      }
      expect(variants.toSet(), hasLength(variants.length), reason: 'and they all differ from each other');
    });

    test('copyWith without arguments changes nothing, in every section', () {
      expect(everything.copyWith(), everything);
      expect(everything.keywords.copyWith(), everything.keywords);
      expect(everything.people.copyWith(), everything.people);
      expect(everything.location.copyWith(), everything.location);
      expect(everything.media.copyWith(), everything.media);
      expect(everything.camera.copyWith(), everything.camera);
      expect(everything.organisation.copyWith(), everything.organisation);
    });
  });

  group('NumRange', () {
    test('is inclusive at both ends, and either end may be open', () {
      const range = NumRange(min: 2, max: 4);
      expect(range.contains(2), isTrue);
      expect(range.contains(4), isTrue);
      expect(range.contains(3.5), isTrue);
      expect(range.contains(1.99), isFalse);
      expect(range.contains(4.01), isFalse);
      expect(const NumRange(min: 2).contains(1e12), isTrue);
      expect(const NumRange(max: 4).contains(-5), isTrue);
      expect(NumRange.none.contains(0), isTrue);
    });

    test('a missing value is never inside a range: missing is not zero', () {
      expect(const NumRange(min: 0).contains(null), isFalse);
      expect(const NumRange(max: 100).contains(null), isFalse);
      expect(NumRange.none.contains(null), isFalse);
    });

    test('stores only the ends that are set', () {
      expect(NumRange.none.toJson(), isNull);
      expect(NumRange.none.isEmpty, isTrue);
      expect(const NumRange(min: 1).toJson(), {'min': 1.0});
      expect(const NumRange(max: 2.5).toJson(), {'max': 2.5});
      expect(const NumRange(min: 1, max: 2).toJson(), {'min': 1.0, 'max': 2.0});
    });

    test('reads what it wrote, whole numbers included', () {
      for (final range in const [
        NumRange(min: 1),
        NumRange(max: 2.5),
        NumRange(min: 0, max: 0),
        NumRange(min: 3, max: 9),
      ]) {
        expect(NumRange.fromJson(range.toJson()), range);
        expect(NumRange.fromJson(throughText(range.toJson())), range, reason: 'JSON text turns 3.0 into 3');
      }
      expect(NumRange.fromJson(null), NumRange.none);
      expect(NumRange.fromJson(const <String, Object?>{}), NumRange.none);
      expect(NumRange.fromJson({'min': 5}), const NumRange(min: 5));
    });

    test('rejects anything that is not a sensible range', () {
      final invalid = <String, Object?>{
        'text': '1-5',
        'list': [1, 5],
        'number': 5,
        'min as text': {'min': '1'},
        'max as bool': {'max': true},
        'min as list': {
          'min': [1],
        },
        'negative': {'min': -1},
        'negative max': {'max': -0.5},
        'too large': {'max': 1e16},
        'infinite': {'max': double.infinity},
        'minus infinite': {'min': double.negativeInfinity},
        'not a number': {'min': double.nan},
        'max not a number': {'max': double.nan},
        'min above max': {'min': 5, 'max': 1},
        'min barely above max': {'min': 1.0001, 'max': 1},
      };
      invalid.forEach((reason, json) => expect(NumRange.fromJson(json), isNull, reason: reason));
    });

    test('keeps to the limits it is given', () {
      expect(NumRange.fromJson({'min': 1, 'max': 5}, lowest: 1, highest: 5), const NumRange(min: 1, max: 5));
      expect(NumRange.fromJson({'min': 0.99}, lowest: 1, highest: 5), isNull);
      expect(NumRange.fromJson({'max': 5.01}, lowest: 1, highest: 5), isNull);
      expect(NumRange.fromJson({'max': 1e15}), const NumRange(max: 1e15), reason: 'the default limit itself');
    });

    test('a number written as 1e999 in a file is rejected, not read as infinity', () {
      expect(NumRange.fromJson(jsonDecode('{"max": 1e999}')), isNull);
    });
  });

  group('NamedRef', () {
    test('reads what it wrote; the name may be empty', () {
      for (final ref in const [ada, NamedRef(id: 'person-x', name: '')]) {
        final restored = NamedRef.fromJson(throughText(ref.toJson()))!;
        expect(restored.id, ref.id);
        expect(restored.name, ref.name);
      }
    });

    test('rejects a reference without a usable ID or name', () {
      final invalid = <String, Object?>{
        'null': null,
        'text': 'person-ada',
        'no id': {'name': 'Ada'},
        'empty id': {'id': '', 'name': 'Ada'},
        'blank id': {'id': '   ', 'name': 'Ada'},
        'numeric id': {'id': 7, 'name': 'Ada'},
        'id too long': {'id': 'x' * 201, 'name': 'Ada'},
        'no name': {'id': 'person-ada'},
        'numeric name': {'id': 'person-ada', 'name': 7},
        'name too long': {'id': 'person-ada', 'name': 'x' * 201},
      };
      invalid.forEach((reason, json) => expect(NamedRef.fromJson(json), isNull, reason: reason));
    });

    test('a list reads as a list without repeats; absent is empty', () {
      expect(NamedRef.listFromJson(null), isEmpty);
      expect(NamedRef.listFromJson(const <Object?>[]), isEmpty);
      final refs = NamedRef.listFromJson([ada.toJson(), bob.toJson(), ada.toJson()])!;
      expect(refs.map((ref) => ref.id), ['person-ada', 'person-bob']);
    });

    test('rejects a list with anything wrong in it', () {
      final invalid = <String, Object?>{
        'not a list': ada.toJson(),
        'text': 'person-ada',
        'a bad entry': [ada.toJson(), 'person-bob'],
        'an entry without id': [
          {'name': 'Ada'},
        ],
        'too long': [
          for (var i = 0; i < 201; i++) {'id': 'person-$i', 'name': ''},
        ],
      };
      invalid.forEach((reason, json) => expect(NamedRef.listFromJson(json), isNull, reason: reason));
      expect(
        NamedRef.listFromJson([
          for (var i = 0; i < 200; i++) {'id': 'person-$i', 'name': ''},
        ]),
        hasLength(200),
      );
    });
  });

  group('words', () {
    test('absent is "no words"; "all of these" is the default', () {
      expect(KeywordCriteria.fromJson(null), const KeywordCriteria());
      expect(const KeywordCriteria().isEmpty, isTrue);
      expect(const KeywordCriteria().toJson(), isNull);
      expect(
        KeywordCriteria.fromJson({
          'include': ['a'],
        })!.includeMatch,
        TermMatch.all,
      );
    });

    test('both ways of matching survive storage', () {
      for (final match in TermMatch.values) {
        final criteria = KeywordCriteria(include: const ['beach', 'dog'], includeMatch: match, exclude: const ['cat']);
        expect(KeywordCriteria.fromJson(throughText(criteria.toJson())), criteria);
        expect(KeywordCriteria.fromJson(throughText(criteria.toJson()))!.includeMatch, match);
      }
    });

    test('a phrase keeps its inner spaces and loses the outer ones', () {
      final criteria = KeywordCriteria.fromJson({
        'include': ['  new york  '],
      })!;
      expect(criteria.include, ['new york']);
    });

    test('rejects anything that is not a list of short texts', () {
      final invalid = <String, Object?>{
        'text': 'beach',
        'list': ['beach'],
        'include is text': {'include': 'beach'},
        'include has a number': {
          'include': ['beach', 3],
        },
        'include has an empty text': {
          'include': [''],
        },
        'include has a blank text': {
          'include': ['   '],
        },
        'include has a text too long': {
          'include': ['x' * 201],
        },
        'include is too long a list': {
          'include': [for (var i = 0; i < 201; i++) 'w$i'],
        },
        'exclude is a map': {'exclude': const <String, Object?>{}},
        'exclude has null': {
          'exclude': [null],
        },
        'unknown way of matching': {
          'include': ['a'],
          'includeMatch': 'some',
        },
        'way of matching is a number': {
          'include': ['a'],
          'includeMatch': 1,
        },
      };
      invalid.forEach((reason, json) {
        expect(KeywordCriteria.fromJson(json), isNull, reason: reason);
        expect(AdvancedCriteria.fromJson({'keywords': json}), isNull, reason: 'inside criteria: $reason');
      });
      expect(
        KeywordCriteria.fromJson({
          'include': [for (var i = 0; i < 200; i++) 'w$i'],
          'exclude': ['x' * 200],
        }),
        isNotNull,
        reason: 'the limits themselves are fine',
      );
    });
  });

  group('people', () {
    test('absent is "no condition"', () {
      expect(PeopleCriteria.fromJson(null), const PeopleCriteria());
      expect(const PeopleCriteria().isEmpty, isTrue);
      expect(const PeopleCriteria().toJson(), isNull);
    });

    test('every kind of face condition survives storage', () {
      for (final faces in FacePresence.values) {
        final criteria = PeopleCriteria(faces: faces);
        expect(PeopleCriteria.fromJson(throughText(criteria.toJson())), criteria);
      }
    });

    test('rejects anything invalid', () {
      final invalid = <String, Object?>{
        'text': 'ada',
        'any is not a list': {'any': ada.toJson()},
        'any has a bad entry': {
          'any': [
            {'id': '', 'name': 'x'},
          ],
        },
        'none has a bad entry': {
          'none': ['person-bob'],
        },
        'onlySelected as text': {'onlySelected': 'yes'},
        'onlySelected as number': {'onlySelected': 1},
        'unknown faces': {'faces': 'some'},
        'faces as bool': {'faces': true},
      };
      invalid.forEach((reason, json) {
        expect(PeopleCriteria.fromJson(json), isNull, reason: reason);
        expect(AdvancedCriteria.fromJson({'people': json}), isNull, reason: 'inside criteria: $reason');
      });
    });
  });

  group('dates', () {
    test('every date field survives storage; "taken" is the default', () {
      for (final field in DateField.values) {
        final filter = DateFilter(field: field, criterion: const RollingDate(3, RollingUnit.weeks));
        expect(DateFilter.fromJson(throughText(filter.toJson())), filter);
      }
      expect(
        DateFilter.fromJson({
          'when': {'kind': 'onThisDay'},
        })!.field,
        DateField.taken,
      );
      expect(lastMonth.field, DateField.taken);
    });

    test('rejects anything invalid', () {
      const when = {'kind': 'onThisDay'};
      final invalid = <String, Object?>{
        'null': null,
        'text': 'lastMonth',
        'no criterion': {'field': 'taken'},
        'unknown field': {'field': 'deleted', 'when': when},
        'field as number': {'field': 1, 'when': when},
        'bad criterion': {
          'field': 'taken',
          'when': {'kind': 'rolling', 'amount': 0, 'unit': 'days'},
        },
        'criterion as text': {'field': 'taken', 'when': 'today'},
      };
      invalid.forEach((reason, json) {
        expect(DateFilter.fromJson(json), isNull, reason: reason);
        expect(
          AdvancedCriteria.fromJson({
            'dates': [lastMonth.toJson(), json],
          }),
          isNull,
          reason: 'one bad date among good ones: $reason',
        );
      });
    });

    test('the list of date conditions must be a list of at most twenty', () {
      expect(AdvancedCriteria.fromJson({'dates': lastMonth.toJson()}), isNull);
      expect(AdvancedCriteria.fromJson({'dates': 'lastMonth'}), isNull);
      expect(
        AdvancedCriteria.fromJson({
          'dates': [for (var i = 0; i < 21; i++) lastMonth.toJson()],
        }),
        isNull,
      );
      expect(
        AdvancedCriteria.fromJson({
          'dates': [for (var i = 0; i < 20; i++) lastMonth.toJson()],
        })!.dates,
        hasLength(20),
      );
    });
  });

  group('location', () {
    test('absent is "no condition"', () {
      expect(LocationCriteria.fromJson(null), const LocationCriteria());
      expect(const LocationCriteria().toJson(), isNull);
    });

    test('"with GPS" and "without GPS" are both conditions', () {
      for (final hasGps in [true, false]) {
        final criteria = LocationCriteria(hasGps: hasGps);
        expect(criteria.isEmpty, isFalse);
        expect(LocationCriteria.fromJson(throughText(criteria.toJson()))!.hasGps, hasGps);
      }
    });

    test('a place keeps its coordinates, radius and label', () {
      final restored = GeoRadius.fromJson(throughText(paris.toJson()))!;
      expect(restored.latitude, 48.8566);
      expect(restored.longitude, 2.3522);
      expect(restored.kilometres, 12.5);
      expect(restored.label, 'Paris');
      expect(GeoRadius.fromJson({'lat': -90, 'lon': 180, 'km': 20000})!.label, '', reason: 'the limits themselves');
      expect(GeoRadius.fromJson({'lat': 90, 'lon': -180, 'km': 0.001}), isNotNull);
    });

    test('rejects a place that is not on the globe or has no sensible radius', () {
      final invalid = <String, Object?>{
        'null': null,
        'text': 'Paris',
        'no latitude': {'lon': 2, 'km': 5},
        'no longitude': {'lat': 48, 'km': 5},
        'no radius': {'lat': 48, 'lon': 2},
        'latitude as text': {'lat': '48', 'lon': 2, 'km': 5},
        'latitude too far north': {'lat': 90.01, 'lon': 2, 'km': 5},
        'latitude too far south': {'lat': -91, 'lon': 2, 'km': 5},
        'longitude too far east': {'lat': 48, 'lon': 180.5, 'km': 5},
        'longitude too far west': {'lat': 48, 'lon': -181, 'km': 5},
        'radius zero': {'lat': 48, 'lon': 2, 'km': 0},
        'radius negative': {'lat': 48, 'lon': 2, 'km': -1},
        'radius larger than the planet': {'lat': 48, 'lon': 2, 'km': 20001},
        'radius infinite': {'lat': 48, 'lon': 2, 'km': double.infinity},
        'label as number': {'lat': 48, 'lon': 2, 'km': 5, 'label': 5},
        'label too long': {'lat': 48, 'lon': 2, 'km': 5, 'label': 'x' * 201},
      };
      invalid.forEach((reason, json) {
        expect(GeoRadius.fromJson(json), isNull, reason: reason);
        if (json != null) {
          expect(LocationCriteria.fromJson({'near': json}), isNull, reason: 'inside location: $reason');
        }
      });
    });

    test('rejects coordinates that are not numbers at all', () {
      expect(GeoRadius.fromJson({'lat': double.nan, 'lon': 2, 'km': 5}), isNull);
      expect(GeoRadius.fromJson({'lat': 48, 'lon': double.nan, 'km': 5}), isNull);
      expect(GeoRadius.fromJson({'lat': 48, 'lon': 2, 'km': double.nan}), isNull);
    });

    test('rejects anything invalid', () {
      final invalid = <String, Object?>{
        'text': 'France',
        'countries as text': {'countries': 'France'},
        'countries with a number': {
          'countries': ['France', 33],
        },
        'states with an empty text': {
          'states': [''],
        },
        'cities too long a list': {
          'cities': [for (var i = 0; i < 201; i++) 'city $i'],
        },
        'cities with a text too long': {
          'cities': ['x' * 201],
        },
        'hasGps as text': {'hasGps': 'true'},
        'hasGps as number': {'hasGps': 0},
        'near as text': {'near': 'Paris'},
      };
      invalid.forEach((reason, json) {
        expect(LocationCriteria.fromJson(json), isNull, reason: reason);
        expect(AdvancedCriteria.fromJson({'location': json}), isNull, reason: 'inside criteria: $reason');
      });
    });
  });

  group('media and file', () {
    test('absent is "no condition"', () {
      expect(MediaCriteria.fromJson(null), const MediaCriteria());
      expect(const MediaCriteria().toJson(), isNull);
    });

    test('every kind, format and orientation survives storage', () {
      final criteria = MediaCriteria(
        kinds: MediaKind.values.toSet(),
        formats: FileFormat.values.toSet(),
        orientations: PictureOrientation.values.toSet(),
      );
      expect(MediaCriteria.fromJson(throughText(criteria.toJson())), criteria);
    });

    test('"only" and "exclude" are both conditions, for each yes/no property', () {
      for (final value in [true, false]) {
        final criteria = MediaCriteria(livePhoto: value, screenshot: value, edited: value);
        final restored = MediaCriteria.fromJson(throughText(criteria.toJson()))!;
        expect(restored.livePhoto, value);
        expect(restored.screenshot, value);
        expect(restored.edited, value);
      }
    });

    test('no file extension belongs to two formats, and all are in the stored form', () {
      final seen = <String, FileFormat>{};
      for (final format in FileFormat.values) {
        expect(format.extensions, isNotEmpty, reason: format.name);
        for (final extension in format.extensions) {
          expect(RegExp(r'^[a-z0-9]{1,10}$').hasMatch(extension), isTrue, reason: '$extension of ${format.name}');
          expect(seen.containsKey(extension), isFalse, reason: '$extension is in ${seen[extension]} and $format');
          seen[extension] = format;
          expect(
            MediaCriteria.fromJson({
              'extensions': [extension],
            }),
            isNotNull,
            reason: extension,
          );
        }
      }
    });

    test('rejects anything invalid', () {
      final invalid = <String, Object?>{
        'text': 'photo',
        'kinds as text': {'kinds': 'photo'},
        'unknown kind': {
          'kinds': ['photo', 'hologram'],
        },
        'kind as number': {
          'kinds': [1],
        },
        'unknown format': {
          'formats': ['bmp'],
        },
        'formats as map': {'formats': const <String, Object?>{}},
        'unknown orientation': {
          'orientations': ['diagonal'],
        },
        'extensions as text': {'extensions': 'jpg'},
        'extension in upper case': {
          'extensions': ['JPG'],
        },
        'extension with a dot': {
          'extensions': ['.jpg'],
        },
        'extension with a wildcard': {
          'extensions': ['jp%'],
        },
        'extension with a quote': {
          'extensions': ["jpg'"],
        },
        'extension too long': {
          'extensions': ['abcdefghijk'],
        },
        'extension empty': {
          'extensions': [''],
        },
        'extension as number': {
          'extensions': [3],
        },
        'too many extensions': {
          'extensions': [for (var i = 0; i < 201; i++) 'e$i'],
        },
        'livePhoto as text': {'livePhoto': 'true'},
        'screenshot as number': {'screenshot': 1},
        'edited as list': {'edited': const <Object?>[]},
        'file size negative': {
          'fileSize': {'min': -1},
        },
        'file size min above max': {
          'fileSize': {'min': 10, 'max': 1},
        },
        'file size as text': {'fileSize': '1MB'},
        'width beyond the limit': {
          'width': {'max': 1000001},
        },
        'height beyond the limit': {
          'height': {'min': 1000001},
        },
        'megapixels beyond the limit': {
          'megapixels': {'max': 1000001},
        },
        'aspect ratio beyond the limit': {
          'aspectRatio': {'max': 1001},
        },
        'aspect ratio min above max': {
          'aspectRatio': {'min': 2, 'max': 1.5},
        },
        'duration beyond the limit': {
          'duration': {'max': 1e9 + 1},
        },
        'duration negative': {
          'duration': {'min': -5},
        },
      };
      invalid.forEach((reason, json) {
        expect(MediaCriteria.fromJson(json), isNull, reason: reason);
        expect(AdvancedCriteria.fromJson({'media': json}), isNull, reason: 'inside criteria: $reason');
      });
    });

    test('the limits themselves are accepted', () {
      expect(
        MediaCriteria.fromJson({
          'extensions': ['abcdefghij', '3gp', 'a'],
          'width': {'max': 1000000},
          'height': {'max': 1000000},
          'megapixels': {'max': 1000000},
          'aspectRatio': {'min': 0, 'max': 1000},
          'duration': {'max': 1e9},
          'fileSize': {'max': 1e15},
        }),
        isNotNull,
      );
    });
  });

  group('camera', () {
    test('absent is "no condition"', () {
      expect(CameraCriteria.fromJson(null), const CameraCriteria());
      expect(const CameraCriteria().toJson(), isNull);
    });

    test('"has camera details" and "has none" are both conditions', () {
      for (final value in [true, false]) {
        expect(
          CameraCriteria.fromJson(throughText(CameraCriteria(hasCameraInfo: value).toJson()))!.hasCameraInfo,
          value,
        );
      }
    });

    test('rejects anything invalid', () {
      final invalid = <String, Object?>{
        'text': 'Apple',
        'makes as text': {'makes': 'Apple'},
        'models with a number': {
          'models': [17],
        },
        'lenses with an empty text': {
          'lenses': [''],
        },
        'makes too long a list': {
          'makes': [for (var i = 0; i < 201; i++) 'make $i'],
        },
        'iso negative': {
          'iso': {'min': -100},
        },
        'iso beyond the limit': {
          'iso': {'max': 1e8 + 1},
        },
        'iso min above max': {
          'iso': {'min': 800, 'max': 100},
        },
        'aperture beyond the limit': {
          'aperture': {'max': 1001},
        },
        'focal length beyond the limit': {
          'focalLength': {'max': 100001},
        },
        'exposure beyond the limit': {
          'exposure': {'max': 1000001},
        },
        'exposure as text': {'exposure': '1/250'},
        'hasCameraInfo as text': {'hasCameraInfo': 'no'},
      };
      invalid.forEach((reason, json) {
        expect(CameraCriteria.fromJson(json), isNull, reason: reason);
        expect(AdvancedCriteria.fromJson({'camera': json}), isNull, reason: 'inside criteria: $reason');
      });
    });
  });

  group('albums and organisation', () {
    test('absent is "no condition"', () {
      expect(OrganisationCriteria.fromJson(null), const OrganisationCriteria());
      expect(const OrganisationCriteria().toJson(), isNull);
    });

    test('yes and no are both conditions, for each property', () {
      for (final value in [true, false]) {
        final criteria = OrganisationCriteria(
          favourite: value,
          inAnyAlbum: value,
          stacked: value,
          hasDescription: value,
        );
        expect(criteria.isEmpty, isFalse);
        final restored = OrganisationCriteria.fromJson(throughText(criteria.toJson()))!;
        expect(restored, criteria);
        expect(restored.favourite, value);
        expect(restored.inAnyAlbum, value);
        expect(restored.stacked, value);
        expect(restored.hasDescription, value);
      }
    });

    test('a rating is between one and five stars', () {
      expect(
        OrganisationCriteria.fromJson({
          'rating': {'min': 1, 'max': 5},
        })!.rating,
        const NumRange(min: 1, max: 5),
      );
      final invalid = <String, Object?>{
        'zero stars': {'min': 0},
        'six stars': {'max': 6},
        'min above max': {'min': 4, 'max': 2},
        'as a number': 4,
        'as text': {'min': 'four'},
      };
      invalid.forEach((reason, json) {
        expect(OrganisationCriteria.fromJson({'rating': json}), isNull, reason: reason);
      });
    });

    test('rejects anything invalid', () {
      final invalid = <String, Object?>{
        'text': 'favourite',
        'favourite as text': {'favourite': 'yes'},
        'inAnyAlbum as number': {'inAnyAlbum': 1},
        'stacked as list': {'stacked': const <Object?>[]},
        'hasDescription as text': {'hasDescription': 'false'},
        'albumsAny as map': {'albumsAny': trips.toJson()},
        'albumsNone with a bad entry': {
          'albumsNone': [
            {'id': '', 'name': 'x'},
          ],
        },
        'albumsAny too long a list': {
          'albumsAny': [
            for (var i = 0; i < 201; i++) {'id': 'album-$i', 'name': ''},
          ],
        },
      };
      invalid.forEach((reason, json) {
        expect(OrganisationCriteria.fromJson(json), isNull, reason: reason);
        expect(AdvancedCriteria.fromJson({'organisation': json}), isNull, reason: 'inside criteria: $reason');
      });
    });
  });

  group('the criteria as a whole', () {
    test('absent or empty is "no conditions"', () {
      expect(AdvancedCriteria.fromJson(null), AdvancedCriteria.none);
      expect(AdvancedCriteria.fromJson(const <String, Object?>{}), AdvancedCriteria.none);
    });

    test('anything that is not a JSON object is rejected', () {
      for (final json in <Object>['none', 3, true, const <Object?>[]]) {
        expect(AdvancedCriteria.fromJson(json), isNull, reason: '$json');
      }
    });

    test('one invalid section spoils the whole: a damaged condition is never silently dropped', () {
      final good = everything.toJson();
      for (final section in ['keywords', 'people', 'location', 'media', 'camera', 'organisation']) {
        expect(AdvancedCriteria.fromJson({...good, section: 'damaged'}), isNull, reason: section);
        expect(AdvancedCriteria.fromJson({...good, section: const <Object?>[]}), isNull, reason: section);
      }
      expect(AdvancedCriteria.fromJson({...good, 'dates': 'damaged'}), isNull);
    });
  });
}
