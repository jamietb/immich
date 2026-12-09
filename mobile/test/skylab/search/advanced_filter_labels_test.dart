import 'package:easy_localization/easy_localization.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/constants/locales.dart';
import 'package:immich_mobile/generated/codegen_loader.g.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/advanced_filter_labels.dart';
import 'package:immich_mobile/skylab/search/date_criterion.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

import '../../test_utils.dart';

const megabyte = 1024.0 * 1024;

/// Pumps an app with the English translations and returns a context to describe things with.
Future<BuildContext> pumpContext(WidgetTester tester) async {
  late BuildContext captured;
  await tester.pumpWidget(
    EasyLocalization(
      supportedLocales: locales.values.toList(),
      path: translationsPath,
      startLocale: locales.values.first,
      fallbackLocale: locales.values.first,
      saveLocale: false,
      useFallbackTranslations: true,
      assetLoader: const CodegenLoader(),
      child: Builder(
        builder: (context) => MaterialApp(
          localizationsDelegates: context.localizationDelegates,
          supportedLocales: context.supportedLocales,
          locale: context.locale,
          home: Builder(
            builder: (context) {
              captured = context;
              return const SizedBox.shrink();
            },
          ),
        ),
      ),
    ),
  );
  await tester.pumpAndSettle();
  return captured;
}

AdvancedCriteria media(MediaCriteria media) => AdvancedCriteria(media: media);
AdvancedCriteria camera(CameraCriteria camera) => AdvancedCriteria(camera: camera);
AdvancedCriteria location(LocationCriteria location) => AdvancedCriteria(location: location);
AdvancedCriteria people(PeopleCriteria people) => AdvancedCriteria(people: people);
AdvancedCriteria organisation(OrganisationCriteria organisation) => AdvancedCriteria(organisation: organisation);

/// For every kind of condition: criteria with only that condition switched on,
/// and the English text it is described with. The first entry of each list is
/// the plain case; the others are the variants of the same condition.
///
/// A new [AdvancedFilterKey] without an entry here fails the test below.
final cases = <AdvancedFilterKey, List<(AdvancedCriteria, String)>>{
  AdvancedFilterKey.includeTerms: [
    (const AdvancedCriteria(keywords: KeywordCriteria(include: ['beach', 'sunset'])), 'Contains all of: beach, sunset'),
    (
      const AdvancedCriteria(
        keywords: KeywordCriteria(include: ['beach', 'sunset'], includeMatch: TermMatch.any),
      ),
      'Contains any of: beach, sunset',
    ),
    (const AdvancedCriteria(keywords: KeywordCriteria(include: ['beach'])), 'Contains: beach'),
  ],
  AdvancedFilterKey.excludeTerms: [
    (const AdvancedCriteria(keywords: KeywordCriteria(exclude: ['draft', 'copy'])), 'Does not contain: draft, copy'),
  ],
  AdvancedFilterKey.peopleAny: [
    (
      people(
        const PeopleCriteria(
          any: [
            NamedRef(id: 'p2', name: 'Ben'),
            NamedRef(id: 'p1', name: 'Anna'),
          ],
        ),
      ),
      'People: Anna, Ben',
    ),
  ],
  AdvancedFilterKey.peopleNone: [
    (
      people(
        const PeopleCriteria(
          none: [
            NamedRef(id: 'p3', name: 'Carl'),
            NamedRef(id: 'p4', name: ''),
          ],
        ),
      ),
      'Without: Carl, No name',
    ),
  ],
  AdvancedFilterKey.peopleOnlySelected: [
    (people(const PeopleCriteria(onlySelected: true)), 'No other recognised people'),
  ],
  AdvancedFilterKey.faces: [
    (people(const PeopleCriteria(faces: FacePresence.unnamed)), 'Unnamed faces'),
    (people(const PeopleCriteria(faces: FacePresence.recognised)), 'Recognised faces'),
    (people(const PeopleCriteria(faces: FacePresence.none)), 'No detected faces'),
  ],
  AdvancedFilterKey.date: [
    (
      const AdvancedCriteria(dates: [DateFilter(criterion: PresetDate(RelativeDatePreset.last30Days))]),
      'Taken: last 30 days',
    ),
    (
      AdvancedCriteria(
        dates: [
          DateFilter(
            field: DateField.uploaded,
            criterion: FixedDates(start: DateTime.utc(2024, 6, 1), end: DateTime.utc(2024, 6, 30)),
          ),
        ],
      ),
      'Uploaded: 1 Jun 2024 – 30 Jun 2024',
    ),
    (
      AdvancedCriteria(
        dates: [
          DateFilter(
            field: DateField.modified,
            criterion: CalendarDates(years: const [2023, 2022], months: const [12]),
          ),
        ],
      ),
      'Modified: December 2022, 2023',
    ),
    (const AdvancedCriteria(dates: [DateFilter(criterion: OnThisDay())]), 'Taken: on this day in earlier years'),
  ],
  AdvancedFilterKey.countries: [
    (location(const LocationCriteria(countries: {'Italy', 'France'})), 'Countries: France, Italy'),
    (location(const LocationCriteria(countries: {'France'})), 'Country: France'),
  ],
  AdvancedFilterKey.states: [
    (location(const LocationCriteria(states: {'Bavaria'})), 'State or region: Bavaria'),
    (location(const LocationCriteria(states: {'Bavaria', 'Tyrol'})), 'States or regions: Bavaria, Tyrol'),
  ],
  AdvancedFilterKey.cities: [
    (location(const LocationCriteria(cities: {'Paris'})), 'City: Paris'),
    (
      location(const LocationCriteria(cities: {'Paris', 'Lyon', 'Nice', 'Lille', 'Metz'})),
      'Cities: Lille, Lyon, Metz +2',
    ),
  ],
  AdvancedFilterKey.hasGps: [
    (location(const LocationCriteria(hasGps: true)), 'Has GPS position'),
    (location(const LocationCriteria(hasGps: false)), 'No GPS position'),
  ],
  AdvancedFilterKey.near: [
    (
      location(
        const LocationCriteria(near: GeoRadius(latitude: 48.8566, longitude: 2.3522, kilometres: 25, label: 'Paris')),
      ),
      'Within 25 km of Paris',
    ),
    (
      location(const LocationCriteria(near: GeoRadius(latitude: -33.8688, longitude: 151.2093, kilometres: 2.5))),
      'Within 2.5 km of -33.8688, 151.2093',
    ),
  ],
  AdvancedFilterKey.kinds: [
    (media(const MediaCriteria(kinds: {MediaKind.video, MediaKind.photo})), 'Media type: Photos, Videos'),
    (media(const MediaCriteria(kinds: {MediaKind.other})), 'Media type: Other'),
  ],
  AdvancedFilterKey.livePhoto: [
    (media(const MediaCriteria(livePhoto: true)), 'Live Photos only'),
    (media(const MediaCriteria(livePhoto: false)), 'No Live Photos'),
  ],
  AdvancedFilterKey.screenshot: [
    (media(const MediaCriteria(screenshot: true)), 'Screenshots only (estimate)'),
    (media(const MediaCriteria(screenshot: false)), 'No screenshots (estimate)'),
  ],
  AdvancedFilterKey.edited: [
    (media(const MediaCriteria(edited: true)), 'Edited only'),
    (media(const MediaCriteria(edited: false)), 'Not edited'),
  ],
  AdvancedFilterKey.formats: [
    (media(const MediaCriteria(formats: {FileFormat.raw, FileFormat.jpeg})), 'Format: JPEG, RAW'),
    (media(const MediaCriteria(formats: {FileFormat.otherVideo})), 'Format: Other video'),
  ],
  AdvancedFilterKey.extensions: [
    (media(const MediaCriteria(extensions: {'png', 'jpg'})), 'Extensions: .jpg, .png'),
    (media(const MediaCriteria(extensions: {'dng'})), 'Extension: .dng'),
  ],
  AdvancedFilterKey.fileSize: [
    (media(const MediaCriteria(fileSize: NumRange(min: 500 * megabyte))), 'Larger than 500 MB'),
    (media(const MediaCriteria(fileSize: NumRange(max: 2048 * megabyte))), 'Smaller than 2 GB'),
    (
      media(
        const MediaCriteria(
          fileSize: NumRange(min: 100 * megabyte, max: 500 * megabyte),
        ),
      ),
      'File size 100–500 MB',
    ),
    (
      media(
        const MediaCriteria(
          fileSize: NumRange(min: 500 * megabyte, max: 2048 * megabyte),
        ),
      ),
      'File size 500 MB–2 GB',
    ),
    (media(const MediaCriteria(fileSize: NumRange(min: 1.5 * megabyte))), 'Larger than 1.5 MB'),
  ],
  AdvancedFilterKey.width: [
    (media(const MediaCriteria(width: NumRange(min: 1000, max: 4000))), 'Width 1000–4000 px'),
    (media(const MediaCriteria(width: NumRange(min: 1000))), 'Width at least 1000 px'),
    (media(const MediaCriteria(width: NumRange(min: 1920, max: 1920))), 'Width 1920 px'),
  ],
  AdvancedFilterKey.height: [(media(const MediaCriteria(height: NumRange(max: 1080))), 'Height at most 1080 px')],
  AdvancedFilterKey.megapixels: [
    (media(const MediaCriteria(megapixels: NumRange(min: 12))), 'Resolution at least 12 MP'),
    (media(const MediaCriteria(megapixels: NumRange(min: 12, max: 48))), 'Resolution 12–48 MP'),
  ],
  AdvancedFilterKey.aspectRatio: [
    (media(MediaCriteria(aspectRatio: const AspectRatioPreset(16, 9).range)), 'Aspect ratio 16:9'),
    (media(MediaCriteria(aspectRatio: const AspectRatioPreset(3, 4).range)), 'Aspect ratio 3:4'),
    (media(const MediaCriteria(aspectRatio: NumRange(min: 1.5, max: 1.8))), 'Aspect ratio 1.5–1.8'),
    (media(const MediaCriteria(aspectRatio: NumRange(min: 2))), 'Aspect ratio at least 2'),
  ],
  AdvancedFilterKey.orientations: [
    (
      media(const MediaCriteria(orientations: {PictureOrientation.square, PictureOrientation.landscape})),
      'Orientation: Landscape, Square',
    ),
    (media(const MediaCriteria(orientations: {PictureOrientation.portrait})), 'Orientation: Portrait'),
  ],
  AdvancedFilterKey.duration: [
    (media(const MediaCriteria(duration: NumRange(min: 30))), 'Longer than 30 s'),
    (media(const MediaCriteria(duration: NumRange(max: 120))), 'Shorter than 2 min'),
    (media(const MediaCriteria(duration: NumRange(min: 30, max: 90))), 'Duration 30 s–1 min 30 s'),
    (media(const MediaCriteria(duration: NumRange(min: 3900))), 'Longer than 1 h 5 min'),
  ],
  AdvancedFilterKey.makes: [
    (camera(const CameraCriteria(makes: {'Canon'})), 'Camera make: Canon'),
    (camera(const CameraCriteria(makes: {'Sony', 'Canon'})), 'Camera makes: Canon, Sony'),
  ],
  AdvancedFilterKey.models: [
    (camera(const CameraCriteria(models: {'EOS R5', 'A7 IV'})), 'Camera models: A7 IV, EOS R5'),
  ],
  AdvancedFilterKey.lenses: [
    (camera(const CameraCriteria(lenses: {'RF 50mm F1.8'})), 'Lens: RF 50mm F1.8'),
  ],
  AdvancedFilterKey.iso: [
    (camera(const CameraCriteria(iso: NumRange(min: 100, max: 800))), 'ISO 100–800'),
    (camera(const CameraCriteria(iso: NumRange(min: 1600))), 'ISO at least 1600'),
    (camera(const CameraCriteria(iso: NumRange(max: 400))), 'ISO at most 400'),
  ],
  AdvancedFilterKey.aperture: [
    (camera(const CameraCriteria(aperture: NumRange(min: 1.8, max: 4))), 'Aperture f/1.8–4'),
    (camera(const CameraCriteria(aperture: NumRange(max: 2.8))), 'Aperture at most f/2.8'),
  ],
  AdvancedFilterKey.focalLength: [
    (camera(const CameraCriteria(focalLength: NumRange(min: 24, max: 70))), 'Focal length 24–70 mm'),
    (camera(const CameraCriteria(focalLength: NumRange(min: 200))), 'Focal length at least 200 mm'),
  ],
  AdvancedFilterKey.exposure: [
    (camera(const CameraCriteria(exposure: NumRange(max: 1 / 250))), 'Shutter speed 1/250 s or faster'),
    (camera(const CameraCriteria(exposure: NumRange(min: 2))), 'Shutter speed 2 s or slower'),
    (
      camera(
        const CameraCriteria(
          exposure: NumRange(min: 1 / 1000, max: 1 / 60),
        ),
      ),
      'Shutter speed 1/1000–1/60 s',
    ),
  ],
  AdvancedFilterKey.hasCameraInfo: [
    (camera(const CameraCriteria(hasCameraInfo: true)), 'Has camera details'),
    (camera(const CameraCriteria(hasCameraInfo: false)), 'No camera details'),
  ],
  AdvancedFilterKey.favourite: [
    (organisation(const OrganisationCriteria(favourite: true)), 'Favourites only'),
    (organisation(const OrganisationCriteria(favourite: false)), 'Not favourites'),
  ],
  AdvancedFilterKey.inAnyAlbum: [
    (organisation(const OrganisationCriteria(inAnyAlbum: true)), 'In an album'),
    (organisation(const OrganisationCriteria(inAnyAlbum: false)), 'Not in any album'),
  ],
  AdvancedFilterKey.albumsAny: [
    (
      organisation(
        const OrganisationCriteria(
          albumsAny: [
            NamedRef(id: 'a1', name: 'Family'),
            NamedRef(id: 'a3', name: 'Alps'),
          ],
        ),
      ),
      'In: Alps, Family',
    ),
  ],
  AdvancedFilterKey.albumsNone: [
    (
      organisation(
        const OrganisationCriteria(
          albumsNone: [NamedRef(id: 'a2', name: 'Holiday 2024')],
        ),
      ),
      'Not in: Holiday 2024',
    ),
  ],
  AdvancedFilterKey.stacked: [
    (organisation(const OrganisationCriteria(stacked: true)), 'Stacked'),
    (organisation(const OrganisationCriteria(stacked: false)), 'Not stacked'),
  ],
  AdvancedFilterKey.hasDescription: [
    (organisation(const OrganisationCriteria(hasDescription: true)), 'Has a description'),
    (organisation(const OrganisationCriteria(hasDescription: false)), 'No description'),
  ],
  AdvancedFilterKey.rating: [
    (organisation(const OrganisationCriteria(rating: NumRange(min: 3, max: 5))), 'Rating 3–5 stars'),
    (organisation(const OrganisationCriteria(rating: NumRange(min: 4))), 'Rating at least 4 stars'),
    (organisation(const OrganisationCriteria(rating: NumRange(max: 1))), 'Rating at most 1 star'),
    (organisation(const OrganisationCriteria(rating: NumRange(min: 5, max: 5))), 'Rating 5 stars'),
  ],
};

void main() {
  setUpAll(TestUtils.init);

  group('describeActiveFilter', () {
    testWidgets('has English text for every kind of condition', (tester) async {
      final context = await pumpContext(tester);

      for (final key in AdvancedFilterKey.values) {
        final variants = cases[key];
        expect(variants, isNotNull, reason: 'no expected text for ${key.name}: add it to the table');
        for (final (criteria, expected) in variants!) {
          expect(criteria.active, [ActiveFilter(key)], reason: 'the case for ${key.name} sets exactly that condition');
          expect(describeActiveFilter(context, criteria, ActiveFilter(key)), expected, reason: key.name);
          expect(describeCriteria(context, criteria), [expected], reason: key.name);
        }
      }
    });

    testWidgets('says nothing about a condition that is not switched on', (tester) async {
      final context = await pumpContext(tester);

      for (final key in AdvancedFilterKey.values) {
        expect(describeActiveFilter(context, AdvancedCriteria.none, ActiveFilter(key)), '', reason: key.name);
      }
      expect(describeCriteria(context, AdvancedCriteria.none), isEmpty);
    });

    testWidgets('tells several date conditions apart by their position', (tester) async {
      final context = await pumpContext(tester);
      final criteria = AdvancedCriteria(
        dates: [
          const DateFilter(criterion: PresetDate(RelativeDatePreset.thisYear)),
          DateFilter(
            field: DateField.uploaded,
            criterion: CalendarDates(months: const [7, 8]),
          ),
        ],
      );

      expect(describeActiveFilter(context, criteria, const ActiveFilter(AdvancedFilterKey.date)), 'Taken: this year');
      expect(
        describeActiveFilter(context, criteria, const ActiveFilter(AdvancedFilterKey.date, 1)),
        'Uploaded: July, August, any year',
      );
      expect(describeActiveFilter(context, criteria, const ActiveFilter(AdvancedFilterKey.date, 2)), '');
    });
  });

  group('describeCriteria', () {
    testWidgets('lists every active condition once, in the order of criteria.active', (tester) async {
      final context = await pumpContext(tester);
      final criteria = AdvancedCriteria(
        keywords: const KeywordCriteria(include: ['beach'], exclude: ['draft']),
        people: const PeopleCriteria(faces: FacePresence.none),
        dates: [
          const DateFilter(criterion: RollingDate(3, RollingUnit.weeks)),
          DateFilter(criterion: FixedDates(end: DateTime.utc(2020, 12, 31))),
        ],
        location: const LocationCriteria(hasGps: false),
        media: const MediaCriteria(
          kinds: {MediaKind.video},
          duration: NumRange(min: 60),
          fileSize: NumRange(min: megabyte),
        ),
        camera: const CameraCriteria(iso: NumRange(min: 100, max: 800)),
        organisation: const OrganisationCriteria(
          albumsNone: [NamedRef(id: 'a2', name: 'Holiday 2024')],
          rating: NumRange(min: 4),
        ),
      );

      final lines = describeCriteria(context, criteria);

      expect(lines, [
        'Contains: beach',
        'Does not contain: draft',
        'No detected faces',
        'Taken: last 3 weeks',
        'Taken: until 31 Dec 2020',
        'No GPS position',
        'Media type: Videos',
        'Larger than 1 MB',
        'Longer than 1 min',
        'ISO 100–800',
        'Not in: Holiday 2024',
        'Rating at least 4 stars',
      ]);
      expect(lines, [for (final filter in criteria.active) describeActiveFilter(context, criteria, filter)]);
    });
  });

  group('describeDateCriterion', () {
    testWidgets('names every preset', (tester) async {
      final context = await pumpContext(tester);
      const expected = {
        RelativeDatePreset.today: 'Today',
        RelativeDatePreset.yesterday: 'Yesterday',
        RelativeDatePreset.last7Days: 'Last 7 days',
        RelativeDatePreset.last30Days: 'Last 30 days',
        RelativeDatePreset.last90Days: 'Last 90 days',
        RelativeDatePreset.last12Months: 'Last 12 months',
        RelativeDatePreset.thisMonth: 'This month',
        RelativeDatePreset.lastMonth: 'Last month',
        RelativeDatePreset.thisYear: 'This year',
        RelativeDatePreset.lastYear: 'Last year',
      };

      for (final preset in RelativeDatePreset.values) {
        expect(describeDateCriterion(context, PresetDate(preset)), expected[preset], reason: preset.name);
        expect(describeDatePreset(context, preset), expected[preset], reason: preset.name);
      }
    });

    testWidgets('describes rolling ranges, fixed dates, this day and calendar parts', (tester) async {
      final context = await pumpContext(tester);
      final june1 = DateTime.utc(2024, 6, 1);
      final june30 = DateTime.utc(2024, 6, 30);

      expect(describeDateCriterion(context, const RollingDate(30, RollingUnit.days)), 'Last 30 days');
      expect(describeDateCriterion(context, const RollingDate(1, RollingUnit.days)), 'Last 1 day');
      expect(describeDateCriterion(context, const RollingDate(3, RollingUnit.weeks)), 'Last 3 weeks');
      expect(describeDateCriterion(context, const RollingDate(1, RollingUnit.months)), 'Last 1 month');
      expect(describeDateCriterion(context, const RollingDate(2, RollingUnit.years)), 'Last 2 years');

      expect(describeDateCriterion(context, FixedDates(start: june1, end: june30)), '1 Jun 2024 – 30 Jun 2024');
      expect(describeDateCriterion(context, FixedDates(start: june1)), 'From 1 Jun 2024');
      expect(describeDateCriterion(context, FixedDates(end: june30)), 'Until 30 Jun 2024');
      expect(describeDateCriterion(context, FixedDates(start: june1, end: june1)), '1 Jun 2024');

      expect(describeDateCriterion(context, const OnThisDay()), 'On this day in earlier years');

      expect(
        describeDateCriterion(context, CalendarDates(years: const [2023, 2022], months: const [12])),
        'December 2022, 2023',
      );
      expect(describeDateCriterion(context, CalendarDates(months: const [12])), 'December, any year');
      expect(describeDateCriterion(context, CalendarDates(months: const [8, 7])), 'July, August, any year');
      expect(describeDateCriterion(context, CalendarDates(years: const [2023, 2022])), '2022, 2023');
    });
  });

  group('describeSort', () {
    testWidgets('names every order', (tester) async {
      final context = await pumpContext(tester);
      const expected = {
        SearchSort.automatic: 'Default order',
        SearchSort.takenNewest: 'Date taken, newest first',
        SearchSort.takenOldest: 'Date taken, oldest first',
        SearchSort.uploadedNewest: 'Date uploaded, newest first',
        SearchSort.uploadedOldest: 'Date uploaded, oldest first',
        SearchSort.modifiedNewest: 'Date modified, newest first',
        SearchSort.modifiedOldest: 'Date modified, oldest first',
        SearchSort.fileName: 'File name, A to Z',
        SearchSort.fileNameDescending: 'File name, Z to A',
        SearchSort.fileSizeLargest: 'File size, largest first',
        SearchSort.fileSizeSmallest: 'File size, smallest first',
        SearchSort.resolutionHighest: 'Resolution, highest first',
        SearchSort.resolutionLowest: 'Resolution, lowest first',
        SearchSort.durationLongest: 'Duration, longest first',
        SearchSort.durationShortest: 'Duration, shortest first',
        SearchSort.ratingHighest: 'Rating, highest first',
        SearchSort.ratingLowest: 'Rating, lowest first',
      };
      expect(expected.keys.toSet(), SearchSort.values.toSet());

      for (final sort in SearchSort.values) {
        expect(describeSort(context, sort), expected[sort], reason: sort.name);
      }
    });
  });

  group('order, as a field and a direction', () {
    testWidgets('names every field', (tester) async {
      final context = await pumpContext(tester);
      const expected = {
        SortField.automatic: 'Default',
        SortField.taken: 'Date taken',
        SortField.uploaded: 'Date uploaded',
        SortField.modified: 'Date modified',
        SortField.fileName: 'File name',
        SortField.fileSize: 'File size',
        SortField.resolution: 'Resolution (megapixels)',
        SortField.duration: 'Duration',
        SortField.rating: 'Rating',
      };
      expect(expected.keys.toSet(), SortField.values.toSet());

      for (final field in SortField.values) {
        expect(describeSortField(context, field), expected[field], reason: field.name);
      }
    });

    testWidgets('names the two directions of every field for what the field is', (tester) async {
      final context = await pumpContext(tester);
      // Descending first.
      const expected = {
        SortField.taken: ('Newest first', 'Oldest first'),
        SortField.uploaded: ('Newest first', 'Oldest first'),
        SortField.modified: ('Newest first', 'Oldest first'),
        SortField.fileName: ('Z to A', 'A to Z'),
        SortField.fileSize: ('Largest first', 'Smallest first'),
        SortField.resolution: ('Highest first', 'Lowest first'),
        SortField.duration: ('Longest first', 'Shortest first'),
        SortField.rating: ('Highest first', 'Lowest first'),
      };

      for (final field in SortField.values) {
        final descending = describeSortDirection(context, field, descending: true);
        final ascending = describeSortDirection(context, field, descending: false);
        if (field == SortField.automatic) {
          expect((descending, ascending), ('', ''), reason: 'the default order has no direction');
          continue;
        }
        expect((descending, ascending), expected[field], reason: field.name);
        // A field and a direction say what the one name of the order says.
        for (final sort in SearchSort.values.where((sort) => sort.field == field)) {
          final direction = describeSortDirection(context, field, descending: sort.descending);
          expect(
            describeSort(context, sort).toLowerCase(),
            endsWith(', ${direction.toLowerCase()}'),
            reason: sort.name,
          );
        }
      }
    });
  });

  group('albums', () {
    const holiday = NamedRef(id: 'a1', name: 'Holiday 2024');
    const family = NamedRef(id: 'a2', name: 'Family');
    const camp = NamedRef(id: 'gone-1', name: 'Summer camp');
    const drafts = NamedRef(id: 'gone-2', name: 'Drafts');
    const today = {'a1': 'Holiday in Wales', 'a2': 'Family', 'a3': '  '};

    testWidgets('an album is named as it is called today, or marked when it is gone', (tester) async {
      final context = await pumpContext(tester);

      expect(describeAlbum(context, holiday, albums: today), 'Holiday in Wales');
      expect(describeAlbum(context, family, albums: today), 'Family');
      expect(describeAlbum(context, camp, albums: today), 'Summer camp (not available)');
      expect(
        describeAlbum(
          context,
          const NamedRef(id: 'a3', name: 'Was named'),
          albums: today,
        ),
        'No name',
      );
      expect(
        describeAlbum(
          context,
          const NamedRef(id: 'gone', name: ''),
          albums: today,
        ),
        'No name (not available)',
      );
      expect(isAlbumUnavailable(camp, today), isTrue);
      expect(isAlbumUnavailable(holiday, today), isFalse);
    });

    testWidgets('while the albums are not known, the saved name is shown and nothing is called gone', (tester) async {
      final context = await pumpContext(tester);

      expect(describeAlbum(context, holiday), 'Holiday 2024');
      expect(describeAlbum(context, camp), 'Summer camp');
      expect(isAlbumUnavailable(camp, null), isFalse);
      expect(isAlbumUnavailable(camp, const {}), isTrue, reason: 'known, and it holds no album');
    });

    testWidgets('the album conditions use today\'s names when they are given', (tester) async {
      final context = await pumpContext(tester);
      const criteria = AdvancedCriteria(
        organisation: OrganisationCriteria(albumsAny: [holiday, camp], albumsNone: [family, drafts]),
      );
      String any({Map<String, String>? albums}) =>
          describeActiveFilter(context, criteria, const ActiveFilter(AdvancedFilterKey.albumsAny), albums: albums);
      String none({Map<String, String>? albums}) =>
          describeActiveFilter(context, criteria, const ActiveFilter(AdvancedFilterKey.albumsNone), albums: albums);

      // Callers that do not know the albums keep getting what they always got.
      expect(any(), 'In: Holiday 2024, Summer camp');
      expect(none(), 'Not in: Drafts, Family');
      expect(describeCriteria(context, criteria), ['In: Holiday 2024, Summer camp', 'Not in: Drafts, Family']);

      expect(any(albums: today), 'In: Summer camp (not available), Holiday in Wales');
      expect(none(albums: today), 'Not in: Drafts (not available), Family');
      expect(describeCriteria(context, criteria, albums: today), [
        'In: Summer camp (not available), Holiday in Wales',
        'Not in: Drafts (not available), Family',
      ]);
    });

    testWidgets('an album that is gone is never hidden behind "+2"', (tester) async {
      final context = await pumpContext(tester);
      const many = [
        NamedRef(id: 'b1', name: 'Alps'),
        NamedRef(id: 'b2', name: 'Berlin'),
        NamedRef(id: 'b3', name: 'Coast'),
        NamedRef(id: 'b4', name: 'Dunes'),
        NamedRef(id: 'gone', name: 'Zoo'),
      ];
      const known = {'b1': 'Alps', 'b2': 'Berlin', 'b3': 'Coast', 'b4': 'Dunes'};

      expect(describeAlbumNames(context, many), 'Alps, Berlin, Coast +2');
      expect(describeAlbumNames(context, many, albums: known), 'Zoo (not available), Alps, Berlin +2');
      expect(albumsInDisplayOrder(context, many, albums: known).map((album) => album.id), [
        'gone',
        'b1',
        'b2',
        'b3',
        'b4',
      ]);
    });

    testWidgets('only the album conditions change with the albums', (tester) async {
      final context = await pumpContext(tester);

      for (final MapEntry(key: key, value: variants) in cases.entries) {
        if (key == AdvancedFilterKey.albumsAny || key == AdvancedFilterKey.albumsNone) {
          continue;
        }
        for (final (criteria, text) in variants) {
          expect(
            describeActiveFilter(context, criteria, criteria.active.single, albums: const {}),
            text,
            reason: key.name,
          );
        }
      }
    });

    test('the albums of a search that are gone are found by ID, included and excluded alike', () {
      const criteria = OrganisationCriteria(albumsAny: [holiday, camp], albumsNone: [family, drafts]);

      expect(unavailableAlbumsOf(criteria, const {}), isEmpty);
      expect(unavailableAlbumsOf(criteria, const {'gone-1'}).map((album) => album.name), ['Summer camp']);
      expect(unavailableAlbumsOf(criteria, const {'gone-1', 'gone-2', 'elsewhere'}).map((album) => album.name), [
        'Summer camp',
        'Drafts',
      ]);
      expect(unavailableAlbumsOf(const OrganisationCriteria(), const {'gone-1'}), isEmpty);
    });

    test('a search finds nothing for want of albums only when every album it is limited to is gone', () {
      bool allGone(OrganisationCriteria criteria, Set<String> gone) => everyIncludedAlbumIsUnavailable(criteria, gone);

      expect(allGone(const OrganisationCriteria(albumsAny: [camp]), const {'gone-1'}), isTrue);
      expect(allGone(const OrganisationCriteria(albumsAny: [camp, drafts]), const {'gone-1', 'gone-2'}), isTrue);
      expect(allGone(const OrganisationCriteria(albumsAny: [camp, holiday]), const {'gone-1'}), isFalse);
      expect(allGone(const OrganisationCriteria(albumsAny: [holiday]), const {}), isFalse);
      expect(
        allGone(const OrganisationCriteria(albumsNone: [camp]), const {'gone-1'}),
        isFalse,
        reason: 'an excluded album that is gone excludes nothing: the search still runs',
      );
      expect(allGone(const OrganisationCriteria(), const {'gone-1'}), isFalse);
    });

    testWidgets('a message names albums by the names they were saved with, in order', (tester) async {
      final context = await pumpContext(tester);

      expect(albumNamesForMessage(context, const [camp, drafts]), 'Drafts, Summer camp');
      expect(albumNamesForMessage(context, const [NamedRef(id: 'x', name: '')]), 'No name');
      expect(albumNamesForMessage(context, const []), '');
    });
  });

  group('numbers', () {
    test('are shown without exponent or trailing zeros', () {
      expect(formatFilterNumber(4), '4');
      expect(formatFilterNumber(1.8), '1.8');
      expect(formatFilterNumber(1.30666666), '1.3067');
      expect(formatFilterNumber(123456789012), '123456789012');
      expect(formatFilterNumber(0.5, decimals: 2), '0.5');
    });

    test('exposure times are shown as fractions where cameras do', () {
      expect(formatExposureTime(1 / 250), '1/250');
      expect(formatExposureTime(0.004), '1/250');
      expect(formatExposureTime(1 / 8000), '1/8000');
      expect(formatExposureTime(0.3), '0.3');
      expect(formatExposureTime(1), '1');
      expect(formatExposureTime(2.5), '2.5');
    });
  });

  group('aspect ratio presets', () {
    test('are ranges that do not overlap', () {
      final ranges = [for (final preset in AspectRatioPreset.all) preset.range]
        ..sort((a, b) => a.min!.compareTo(b.min!));
      for (var i = 1; i < ranges.length; i++) {
        expect(ranges[i].min, greaterThan(ranges[i - 1].max!));
      }
    });

    test('contain the exact ratio and common sizes close to it, and are recognised again', () {
      for (final preset in AspectRatioPreset.all) {
        expect(preset.range.contains(preset.ratio), isTrue, reason: preset.label);
        expect(AspectRatioPreset.matching(preset.range), preset, reason: preset.label);
      }
      expect(const AspectRatioPreset(16, 9).range.contains(4000 / 2252), isTrue);
      expect(const AspectRatioPreset(4, 3).range.contains(3 / 2), isFalse);
      expect(AspectRatioPreset.matching(const NumRange(min: 1.5, max: 1.8)), isNull);
      expect(AspectRatioPreset.matching(NumRange.none), isNull);
    });
  });
}
