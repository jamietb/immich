import 'dart:async';

import 'package:easy_localization/easy_localization.dart';
import 'package:flutter/material.dart';
import 'package:flutter/semantics.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/constants/locales.dart';
import 'package:immich_mobile/data/store.dart';
import 'package:immich_mobile/domain/models/person.model.dart';
import 'package:immich_mobile/generated/codegen_loader.g.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/relevance/relevance_default.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/advanced_filter_labels.dart';
import 'package:immich_mobile/skylab/search/date_criterion.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/search.providers.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/skylab/search/widgets/advanced_controls.dart';
import 'package:immich_mobile/skylab/search/widgets/advanced_filter_form.dart';
import 'package:immich_mobile/skylab/search/widgets/advanced_filter_sheet.dart';
import 'package:immich_mobile/skylab/search/widgets/advanced_place_lookup.dart';

import '../../unit/presentation/presentation_context.dart';

const megabyte = 1024.0 * 1024;

/// What exists in the libraries being searched. More than eight cities, so the city list gets a search field.
const facets = SearchFacets(
  makes: ['Canon', 'Sony'],
  models: ['EOS R5', 'A7 IV'],
  lenses: ['RF 50mm F1.8', 'FE 24-70mm F2.8'],
  countries: ['France', 'Italy'],
  states: ['Bavaria', 'Tyrol'],
  cities: ['Berlin', 'Lille', 'Lyon', 'Metz', 'Munich', 'Nice', 'Paris', 'Rome', 'Turin', 'Zürich'],
  extensions: ['jpg', 'heic', 'mov'],
);

const people = [Person(id: 'p2', name: 'Ben'), Person(id: 'p3', name: ''), Person(id: 'p1', name: 'Anna')];

/// The albums the account can open, as the app's database has them: ID to current name.
const albums = {'a2': 'Holiday 2024', 'a1': 'Family'};

const paris = PlaceSuggestion(name: 'Paris', region: 'Île-de-France', latitude: 48.8566, longitude: 2.3522);
const parisTexas = PlaceSuggestion(
  name: 'Paris',
  region: 'Texas',
  district: 'Lamar County',
  latitude: 33.6609,
  longitude: -95.5555,
);

/// The two directions of every field, as the sheet words them: the one a field starts with first.
const directionWords = {
  SortField.taken: ['Newest first', 'Oldest first'],
  SortField.uploaded: ['Newest first', 'Oldest first'],
  SortField.modified: ['Newest first', 'Oldest first'],
  SortField.fileName: ['A to Z', 'Z to A'],
  SortField.fileSize: ['Largest first', 'Smallest first'],
  SortField.resolution: ['Highest first', 'Lowest first'],
  SortField.duration: ['Longest first', 'Shortest first'],
  SortField.rating: ['Highest first', 'Lowest first'],
};

/// Every kind of condition at once, with a person and a city that are no longer
/// offered and a file size that is not a round number of megabytes.
final full = AdvancedCriteria(
  keywords: const KeywordCriteria(include: ['beach', 'sunset'], includeMatch: TermMatch.any, exclude: ['draft']),
  people: const PeopleCriteria(
    any: [NamedRef(id: 'p1', name: 'Anna')],
    none: [NamedRef(id: 'gone', name: 'Zoe')],
    onlySelected: true,
    faces: FacePresence.recognised,
  ),
  dates: [
    const DateFilter(criterion: PresetDate(RelativeDatePreset.last30Days)),
    DateFilter(
      field: DateField.uploaded,
      criterion: FixedDates(start: DateTime.utc(2024, 6, 1), end: DateTime.utc(2024, 6, 30)),
    ),
  ],
  location: const LocationCriteria(
    countries: {'France'},
    states: {'Bavaria'},
    cities: {'Paris', 'Atlantis'},
    hasGps: true,
    near: GeoRadius(latitude: 48.8566, longitude: 2.3522, kilometres: 25, label: 'Paris'),
  ),
  media: MediaCriteria(
    kinds: const {MediaKind.photo},
    livePhoto: false,
    screenshot: false,
    edited: true,
    formats: const {FileFormat.jpeg, FileFormat.heic},
    extensions: const {'jpg'},
    fileSize: const NumRange(min: 123456789, max: 500 * megabyte),
    width: const NumRange(min: 1000, max: 4000),
    height: const NumRange(max: 3000),
    megapixels: const NumRange(min: 12.5),
    aspectRatio: const AspectRatioPreset(4, 3).range,
    orientations: const {PictureOrientation.landscape},
    duration: const NumRange(min: 120, max: 600),
  ),
  camera: const CameraCriteria(
    makes: {'Canon'},
    models: {'EOS R5'},
    lenses: {'RF 50mm F1.8'},
    iso: NumRange(min: 100, max: 800),
    aperture: NumRange(min: 1.8, max: 4),
    focalLength: NumRange(min: 24, max: 70),
    exposure: NumRange(min: 1 / 1000, max: 1 / 60),
    hasCameraInfo: true,
  ),
  organisation: const OrganisationCriteria(
    favourite: false,
    inAnyAlbum: true,
    albumsAny: [NamedRef(id: 'a1', name: 'Family')],
    albumsNone: [NamedRef(id: 'a2', name: 'Holiday 2024')],
    stacked: false,
    hasDescription: true,
    rating: NumRange(min: 3, max: 5),
  ),
);

/// The three-way switches of the sheet: where each lives and what it sets.
final triStates = <AdvancedFilterKey, bool? Function(AdvancedCriteria)>{
  AdvancedFilterKey.hasGps: (criteria) => criteria.location.hasGps,
  AdvancedFilterKey.livePhoto: (criteria) => criteria.media.livePhoto,
  AdvancedFilterKey.screenshot: (criteria) => criteria.media.screenshot,
  AdvancedFilterKey.edited: (criteria) => criteria.media.edited,
  AdvancedFilterKey.hasCameraInfo: (criteria) => criteria.camera.hasCameraInfo,
  AdvancedFilterKey.favourite: (criteria) => criteria.organisation.favourite,
  AdvancedFilterKey.inAnyAlbum: (criteria) => criteria.organisation.inAnyAlbum,
  AdvancedFilterKey.stacked: (criteria) => criteria.organisation.stacked,
  AdvancedFilterKey.hasDescription: (criteria) => criteria.organisation.hasDescription,
};

const unavailableRows = {
  'frameRate': 'Not available with Immich v4.0.1',
  'codec': 'Not available with Immich v4.0.1',
  'hdr': 'Not available with Immich v4.0.1',
  'flash': 'Not available with Immich v4.0.1',
  'exposureCompensation': 'Not available with Immich v4.0.1',
  'tags': 'Not available here. Use the Tags filter on the search screen.',
};

/// The sections that hold conditions and the order. "Search relevance" is the other one: it says
/// something for a ranked search only, and is tested in test/skylab/relevance/relevance_sheet_test.dart.
final conditionSections = [
  for (final section in AdvancedSection.values)
    if (section != AdvancedSection.relevance) section,
];

Finder byName(String name) => find.byKey(Key(name));

Finder sectionHeader(AdvancedSection section) => byName('skylab_adv_section_${section.name}');

Finder sectionBody(AdvancedSection section) => byName('skylab_adv_section_body_${section.name}');

final applyButton = byName('skylab_adv_apply');

void main() {
  late PresentationContext context;
  late List<AdvancedFilterResult> applied;

  setUp(() async {
    context = await PresentationContext.create();
    applied = [];
  });

  tearDown(() async => context.dispose());

  List<Override> overrides({
    SearchFacets? facetsValue,
    Object? facetsError,
    PlaceLookup? lookup,
    List<Person> peopleValue = people,
    Stream<Map<String, String>>? albumsValue,
  }) => [
    skylabSearchFacetsProvider.overrideWith((ref) {
      if (facetsError != null) {
        return Future<SearchFacets>.error(facetsError);
      }
      return facetsValue ?? facets;
    }),
    Store.people.all().overrideWith((ref) => Stream.value(peopleValue)),
    skylabAlbumsProvider.overrideWith((ref) => albumsValue ?? Stream.value(albums)),
    if (lookup != null) skylabPlaceLookupProvider.overrideWithValue(lookup),
  ];

  /// Pumps [home] with the English translations and every override in one
  /// [ProviderScope], on a phone-sized surface.
  Future<void> pumpApp(
    WidgetTester tester,
    Widget home, {
    List<Override>? extra,
    ThemeData? theme,
    double textScale = 1,
    Size size = const Size(390, 844),
    bool settle = true,
  }) async {
    tester.view.physicalSize = size * 3;
    tester.view.devicePixelRatio = 3;
    addTearDown(tester.view.reset);

    await tester.pumpWidget(
      EasyLocalization(
        supportedLocales: locales.values.toList(),
        path: translationsPath,
        startLocale: locales.values.first,
        fallbackLocale: locales.values.first,
        saveLocale: false,
        useFallbackTranslations: true,
        assetLoader: const CodegenLoader(),
        child: ProviderScope(
          overrides: [...context.overrides, ...extra ?? overrides()],
          child: Builder(
            builder: (context) => MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: theme,
              localizationsDelegates: context.localizationDelegates,
              supportedLocales: context.supportedLocales,
              locale: context.locale,
              builder: (context, app) => MediaQuery(
                data: MediaQuery.of(context).copyWith(textScaler: TextScaler.linear(textScale)),
                child: app!,
              ),
              home: Scaffold(body: home),
            ),
          ),
        ),
      ),
    );
    if (settle) {
      await tester.pumpAndSettle();
    } else {
      // Something on screen keeps moving (a list that is still being read shows a spinner).
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 300));
    }
  }

  /// Pumps the body of the sheet. "Apply" adds to [applied].
  Future<void> pumpSheet(
    WidgetTester tester, {
    AdvancedCriteria criteria = AdvancedCriteria.none,
    SearchSort sort = SearchSort.automatic,
    bool ranked = false,
    SearchSort? thenBy,
    RelevanceSettings? relevance = RelevanceSettings.standard,
    List<Widget> leadingSections = const [],
    List<Override>? extra,
    ThemeData? theme,
    double textScale = 1,
    Size size = const Size(390, 844),
    bool settle = true,
  }) => pumpApp(
    tester,
    AdvancedFilterSheet(
      criteria: criteria,
      sort: sort,
      thenBy: thenBy,
      relevance: relevance,
      ranked: ranked,
      leadingSections: leadingSections,
      onApply: applied.add,
    ),
    extra: extra,
    theme: theme,
    textScale: textScale,
    size: size,
    settle: settle,
  );

  /// Scrolls to [finder] and taps it.
  Future<void> tapOn(WidgetTester tester, Finder finder) async {
    await tester.ensureVisible(finder);
    await tester.pumpAndSettle();
    await tester.tap(finder);
    await tester.pumpAndSettle();
  }

  Future<void> open(WidgetTester tester, AdvancedSection section) async {
    if (sectionBody(section).evaluate().isEmpty) {
      await tapOn(tester, sectionHeader(section));
    }
  }

  Future<void> type(WidgetTester tester, String name, String text) async {
    await tester.ensureVisible(byName(name));
    await tester.pumpAndSettle();
    await tester.enterText(byName(name), text);
    await tester.pumpAndSettle();
  }

  String textIn(WidgetTester tester, String name) => tester
      .widget<EditableText>(find.descendant(of: byName(name), matching: find.byType(EditableText)))
      .controller
      .text;

  /// Opens the list of [field], ticks or unticks [optionIds], and presses "Done".
  Future<void> choose(WidgetTester tester, AdvancedFilterKey field, List<String> optionIds) async {
    await tapOn(tester, byName('skylab_adv_select_${field.name}'));
    for (final id in optionIds) {
      await tapOn(tester, byName('skylab_adv_option_$id'));
    }
    await tapOn(tester, byName('skylab_adv_picker_done'));
  }

  Future<AdvancedFilterResult> apply(WidgetTester tester) async {
    final before = applied.length;
    await tapOn(tester, applyButton);
    expect(applied, hasLength(before + 1), reason: 'Apply reports once');
    return applied.last;
  }

  bool canApply(WidgetTester tester) => tester.widget<ElevatedButton>(applyButton).onPressed != null;

  TriState triState(WidgetTester tester, AdvancedFilterKey key) =>
      tester.widget<SegmentedButton<TriState>>(byName('skylab_adv_tri_${key.name}')).selected.single;

  bool isSelected(WidgetTester tester, String chip) {
    final widget = tester.widget(byName(chip));
    return switch (widget) {
      FilterChip(:final selected) => selected,
      ChoiceChip(:final selected) => selected,
      _ => throw StateError('$chip is not a chip'),
    };
  }

  String countOf(WidgetTester tester, AdvancedSection section) =>
      tester.widget<Text>(byName('skylab_adv_count_${section.name}')).data!;

  Finder fieldChip(SortField field) => byName('skylab_adv_sort_field_${field.name}');

  /// The field the order section shows as chosen.
  SortField chosenField(WidgetTester tester) =>
      SortField.values.singleWhere((field) => tester.widget<ChoiceChip>(fieldChip(field)).selected);

  /// Whether the direction control is on "descending". Null when there is no direction to choose.
  bool? chosenDescending(WidgetTester tester) => byName('skylab_adv_sort').evaluate().isEmpty
      ? null
      : tester.widget<SegmentedButton<bool>>(byName('skylab_adv_sort')).selected.single;

  /// Chooses [sort] the way a person does: the field, then the direction if it is not the one the field starts with.
  Future<void> chooseOrder(WidgetTester tester, SearchSort sort) async {
    await tapOn(tester, fieldChip(sort.field));
    if (sort != SearchSort.startingWith(sort.field)) {
      await tapOn(tester, byName(sort.descending ? 'skylab_adv_sort_desc' : 'skylab_adv_sort_asc'));
    }
  }

  /// Types a date into the platform date picker that is open, and confirms it.
  Future<void> pickDate(WidgetTester tester, String usDate) async {
    await tester.tap(find.byTooltip('Switch to input'));
    await tester.pumpAndSettle();
    await tester.enterText(
      find.descendant(of: find.byType(DatePickerDialog), matching: find.byType(TextField)),
      usDate,
    );
    await tester.tap(find.text('OK'));
    await tester.pumpAndSettle();
  }

  group('opening', () {
    testWidgets('an empty sheet has a title, every section collapsed, and nothing to apply', (tester) async {
      await pumpSheet(tester);

      expect(find.text('Advanced filters'), findsOneWidget);
      for (final section in AdvancedSection.values) {
        expect(sectionHeader(section), findsOneWidget, reason: section.name);
        expect(sectionBody(section), findsNothing, reason: '${section.name} starts collapsed');
        expect(byName('skylab_adv_count_${section.name}'), findsNothing, reason: section.name);
      }
      expect(find.descendant(of: applyButton, matching: find.text('Apply')), findsOneWidget);
      expect(canApply(tester), isTrue);
      expect(find.byType(TextField), findsNothing, reason: 'collapsed sections build no controls');
    });

    testWidgets('the sections come in the agreed order, after the caller\'s own', (tester) async {
      await pumpSheet(
        tester,
        leadingSections: const [
          AdvancedFilterSection(
            id: 'libraries',
            title: 'Libraries',
            activeCount: 1,
            children: [Text('library choice')],
          ),
        ],
      );

      final titles = [
        'Libraries',
        'Search relevance',
        'Words',
        'People',
        'Date and time',
        'Location',
        'Media type',
        'Image properties',
        'Video properties',
        'File properties',
        'Camera and EXIF',
        'Albums and organisation',
        'Order',
      ];
      final tops = [for (final title in titles) tester.getTopLeft(find.text(title)).dy];
      expect(tops, [...tops]..sort(), reason: 'top to bottom');
      expect(find.text('library choice'), findsOneWidget, reason: 'a leading section with something active is open');
    });

    testWidgets('existing criteria pre-fill every section and expand those in use', (tester) async {
      await pumpSheet(tester, criteria: full, sort: SearchSort.fileSizeLargest);

      const counts = {
        AdvancedSection.words: '2',
        AdvancedSection.people: '4',
        AdvancedSection.dates: '2',
        AdvancedSection.location: '5',
        AdvancedSection.mediaType: '4',
        AdvancedSection.image: '5',
        AdvancedSection.video: '1',
        AdvancedSection.file: '3',
        AdvancedSection.camera: '8',
        AdvancedSection.organisation: '7',
        AdvancedSection.order: '1',
      };
      for (final section in conditionSections) {
        expect(sectionBody(section), findsOneWidget, reason: '${section.name} is in use, so it is open');
        expect(countOf(tester, section), counts[section], reason: section.name);
      }
      // Not a ranked search: where its results end is not a question.
      expect(sectionBody(AdvancedSection.relevance), findsNothing);
      expect(byName('skylab_adv_count_relevance'), findsNothing);
      expect(find.descendant(of: applyButton, matching: find.text('Apply (${full.activeCount})')), findsOneWidget);
      expect(full.activeCount, 41);

      // Words
      expect(find.descendant(of: byName('skylab_adv_include_term_0'), matching: find.text('beach')), findsOneWidget);
      expect(find.descendant(of: byName('skylab_adv_include_term_1'), matching: find.text('sunset')), findsOneWidget);
      expect(find.descendant(of: byName('skylab_adv_exclude_term_0'), matching: find.text('draft')), findsOneWidget);
      expect(tester.widget<SegmentedButton<TermMatch>>(byName('skylab_adv_match')).selected, {TermMatch.any});

      // People: one who still exists, one who is remembered by name only.
      expect(
        find.descendant(of: byName('skylab_adv_selected_peopleAny_p1'), matching: find.text('Anna')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: byName('skylab_adv_selected_peopleNone_gone'), matching: find.text('Zoe')),
        findsOneWidget,
      );
      expect(tester.widget<SwitchListTile>(byName('skylab_adv_only_selected')).value, isTrue);
      expect(isSelected(tester, 'skylab_adv_faces_recognised'), isTrue);
      expect(isSelected(tester, 'skylab_adv_faces_any'), isFalse);

      // Dates
      expect(tester.widget<Text>(byName('skylab_adv_date_0')).data, 'Taken: last 30 days');
      expect(tester.widget<Text>(byName('skylab_adv_date_1')).data, 'Uploaded: 1 Jun 2024 – 30 Jun 2024');

      // Location
      expect(byName('skylab_adv_selected_countries_France'), findsOneWidget);
      expect(byName('skylab_adv_selected_states_Bavaria'), findsOneWidget);
      expect(byName('skylab_adv_selected_cities_Paris'), findsOneWidget);
      expect(byName('skylab_adv_selected_cities_Atlantis'), findsOneWidget, reason: 'kept although no longer offered');
      expect(triState(tester, AdvancedFilterKey.hasGps), TriState.yes);
      expect(textIn(tester, 'skylab_adv_near_latitude'), '48.8566');
      expect(textIn(tester, 'skylab_adv_near_longitude'), '2.3522');
      expect(textIn(tester, 'skylab_adv_near_radius'), '25');
      expect(tester.widget<Text>(byName('skylab_adv_near_selected')).data, 'Place: Paris');

      // Media type
      expect(isSelected(tester, 'skylab_adv_kind_photo'), isTrue);
      expect(isSelected(tester, 'skylab_adv_kind_video'), isFalse);
      expect(triState(tester, AdvancedFilterKey.livePhoto), TriState.no);
      expect(triState(tester, AdvancedFilterKey.screenshot), TriState.no);
      expect(triState(tester, AdvancedFilterKey.edited), TriState.yes);

      // Image properties
      expect(textIn(tester, 'skylab_adv_width_min'), '1000');
      expect(textIn(tester, 'skylab_adv_width_max'), '4000');
      expect(textIn(tester, 'skylab_adv_height_min'), '');
      expect(textIn(tester, 'skylab_adv_height_max'), '3000');
      expect(textIn(tester, 'skylab_adv_megapixels_min'), '12.5');
      expect(isSelected(tester, 'skylab_adv_orientation_landscape'), isTrue);
      expect(isSelected(tester, 'skylab_adv_orientation_portrait'), isFalse);
      expect(isSelected(tester, 'skylab_adv_ratio_4_3'), isTrue);
      expect(isSelected(tester, 'skylab_adv_ratio_16_9'), isFalse);
      expect(textIn(tester, 'skylab_adv_aspectRatio_min'), '1.3067');
      expect(textIn(tester, 'skylab_adv_aspectRatio_max'), '1.36');

      // Video properties: whole minutes are shown as minutes.
      expect(tester.widget<SegmentedButton<DurationUnit>>(byName('skylab_adv_duration_unit')).selected, {
        DurationUnit.minutes,
      });
      expect(find.text('Duration (min)'), findsOneWidget);
      expect(textIn(tester, 'skylab_adv_duration_min'), '2');
      expect(textIn(tester, 'skylab_adv_duration_max'), '10');

      // File properties
      expect(textIn(tester, 'skylab_adv_fileSize_min'), '117.7376');
      expect(textIn(tester, 'skylab_adv_fileSize_max'), '500');
      expect(isSelected(tester, 'skylab_adv_format_jpeg'), isTrue);
      expect(isSelected(tester, 'skylab_adv_format_heic'), isTrue);
      expect(isSelected(tester, 'skylab_adv_format_raw'), isFalse);
      expect(
        find.descendant(of: byName('skylab_adv_selected_extensions_jpg'), matching: find.text('.jpg')),
        findsOneWidget,
      );

      // Camera and EXIF
      expect(byName('skylab_adv_selected_makes_Canon'), findsOneWidget);
      expect(byName('skylab_adv_selected_models_EOS R5'), findsOneWidget);
      expect(byName('skylab_adv_selected_lenses_RF 50mm F1.8'), findsOneWidget);
      expect(textIn(tester, 'skylab_adv_iso_min'), '100');
      expect(textIn(tester, 'skylab_adv_iso_max'), '800');
      expect(textIn(tester, 'skylab_adv_aperture_min'), '1.8');
      expect(textIn(tester, 'skylab_adv_aperture_max'), '4');
      expect(textIn(tester, 'skylab_adv_focalLength_min'), '24');
      expect(textIn(tester, 'skylab_adv_focalLength_max'), '70');
      expect(textIn(tester, 'skylab_adv_exposure_min'), '1/1000');
      expect(textIn(tester, 'skylab_adv_exposure_max'), '1/60');
      expect(triState(tester, AdvancedFilterKey.hasCameraInfo), TriState.yes);

      // Albums and organisation
      expect(triState(tester, AdvancedFilterKey.favourite), TriState.no);
      expect(triState(tester, AdvancedFilterKey.inAnyAlbum), TriState.yes);
      expect(
        find.descendant(of: byName('skylab_adv_selected_albumsAny_a1'), matching: find.text('Family')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: byName('skylab_adv_selected_albumsNone_a2'), matching: find.text('Holiday 2024')),
        findsOneWidget,
      );
      expect(triState(tester, AdvancedFilterKey.stacked), TriState.no);
      expect(triState(tester, AdvancedFilterKey.hasDescription), TriState.yes);
      expect(textIn(tester, 'skylab_adv_rating_min'), '3');
      expect(textIn(tester, 'skylab_adv_rating_max'), '5');

      // Order
      expect(chosenField(tester), SortField.fileSize);
      expect(chosenDescending(tester), isTrue);
      expect(applied, isEmpty, reason: 'opening reports nothing');
    });

    testWidgets('applying untouched criteria hands back exactly what was opened', (tester) async {
      await pumpSheet(tester, criteria: full, sort: SearchSort.fileSizeLargest);

      final result = await apply(tester);

      expect(result, AdvancedFilterResult(criteria: full, sort: SearchSort.fileSizeLargest));
      // Equality ignores remembered names and place labels; the stored form does not.
      expect(result.criteria.toJson(), full.toJson());
      expect(result.criteria.media.fileSize.min, 123456789, reason: 'not rounded to what the field shows');
    });
  });

  group('applying', () {
    testWidgets('one condition in each section gives exactly those criteria', (tester) async {
      await pumpSheet(tester);

      await open(tester, AdvancedSection.words);
      await type(tester, 'skylab_adv_include_field', 'beach');
      await tapOn(tester, byName('skylab_adv_include_add'));
      // Left in the field without pressing "add": it still counts.
      await type(tester, 'skylab_adv_exclude_field', 'draft');

      await open(tester, AdvancedSection.people);
      await choose(tester, AdvancedFilterKey.peopleAny, ['p1']);
      await tapOn(tester, byName('skylab_adv_faces_unnamed'));

      await open(tester, AdvancedSection.dates);
      await tapOn(tester, byName('skylab_adv_date_add'));
      await tapOn(tester, byName('skylab_adv_date_field_uploaded'));
      await tapOn(tester, byName('skylab_adv_date_preset_thisYear'));
      await tapOn(tester, byName('skylab_adv_date_done'));

      await open(tester, AdvancedSection.location);
      await choose(tester, AdvancedFilterKey.countries, ['France']);
      await tapOn(tester, byName('skylab_adv_tri_hasGps_yes'));

      await open(tester, AdvancedSection.mediaType);
      await tapOn(tester, byName('skylab_adv_kind_video'));
      await tapOn(tester, byName('skylab_adv_tri_screenshot_no'));

      await open(tester, AdvancedSection.image);
      await type(tester, 'skylab_adv_width_min', '1920');
      await tapOn(tester, byName('skylab_adv_orientation_landscape'));

      await open(tester, AdvancedSection.video);
      await type(tester, 'skylab_adv_duration_max', '90');

      await open(tester, AdvancedSection.file);
      await type(tester, 'skylab_adv_fileSize_min', '500');
      await tapOn(tester, byName('skylab_adv_format_raw'));

      await open(tester, AdvancedSection.camera);
      await choose(tester, AdvancedFilterKey.makes, ['Canon']);
      await type(tester, 'skylab_adv_iso_min', '100');
      await type(tester, 'skylab_adv_iso_max', '800');
      await type(tester, 'skylab_adv_exposure_max', '1/250');

      await open(tester, AdvancedSection.organisation);
      await tapOn(tester, byName('skylab_adv_tri_favourite_yes'));
      await choose(tester, AdvancedFilterKey.albumsNone, ['a2']);
      await type(tester, 'skylab_adv_rating_min', '4');

      await open(tester, AdvancedSection.order);
      await chooseOrder(tester, SearchSort.takenOldest);

      expect(applied, isEmpty, reason: 'nothing is reported until Apply');
      expect(find.descendant(of: applyButton, matching: find.text('Apply (20)')), findsOneWidget);

      final result = await apply(tester);

      const expected = AdvancedCriteria(
        keywords: KeywordCriteria(include: ['beach'], exclude: ['draft']),
        people: PeopleCriteria(
          any: [NamedRef(id: 'p1', name: 'Anna')],
          faces: FacePresence.unnamed,
        ),
        dates: [DateFilter(field: DateField.uploaded, criterion: PresetDate(RelativeDatePreset.thisYear))],
        location: LocationCriteria(countries: {'France'}, hasGps: true),
        media: MediaCriteria(
          kinds: {MediaKind.video},
          screenshot: false,
          formats: {FileFormat.raw},
          fileSize: NumRange(min: 500 * megabyte),
          width: NumRange(min: 1920),
          orientations: {PictureOrientation.landscape},
          duration: NumRange(max: 90),
        ),
        camera: CameraCriteria(
          makes: {'Canon'},
          iso: NumRange(min: 100, max: 800),
          exposure: NumRange(max: 1 / 250),
        ),
        organisation: OrganisationCriteria(
          favourite: true,
          albumsNone: [NamedRef(id: 'a2', name: 'Holiday 2024')],
          rating: NumRange(min: 4),
        ),
      );
      expect(result, const AdvancedFilterResult(criteria: expected, sort: SearchSort.takenOldest));
      expect(result.criteria.toJson(), expected.toJson(), reason: 'names of people and albums included');
      expect(AdvancedCriteria.fromJson(result.criteria.toJson()), expected, reason: 'what is applied can be stored');
    });

    testWidgets('three-way switches reach all three states', (tester) async {
      await pumpSheet(tester);

      for (final MapEntry(key: key, value: read) in triStates.entries) {
        await open(tester, sectionOf(key));
        expect(triState(tester, key), TriState.any, reason: key.name);

        await tapOn(tester, byName('skylab_adv_tri_${key.name}_yes'));
        expect(triState(tester, key), TriState.yes, reason: key.name);
        var result = await apply(tester);
        expect(read(result.criteria), isTrue, reason: key.name);
        expect(result.criteria.active, [ActiveFilter(key)], reason: key.name);

        await tapOn(tester, byName('skylab_adv_tri_${key.name}_no'));
        expect(triState(tester, key), TriState.no, reason: key.name);
        result = await apply(tester);
        expect(read(result.criteria), isFalse, reason: key.name);
        expect(result.criteria.active, [ActiveFilter(key)], reason: key.name);

        await tapOn(tester, byName('skylab_adv_tri_${key.name}_any'));
        expect(triState(tester, key), TriState.any, reason: key.name);
        result = await apply(tester);
        expect(read(result.criteria), isNull, reason: key.name);
        expect(result.criteria.isEmpty, isTrue, reason: key.name);
      }
    });

    testWidgets('three-way switches are worded for what they ask', (tester) async {
      await pumpSheet(tester);
      await open(tester, AdvancedSection.location);
      await open(tester, AdvancedSection.mediaType);

      String wordOn(String segment) => tester.widget<Text>(byName(segment)).data!;

      expect(
        [for (final state in TriState.values) wordOn('skylab_adv_tri_hasGps_${state.name}')],
        ['Any', 'Yes', 'No'],
      );
      expect(
        [for (final state in TriState.values) wordOn('skylab_adv_tri_livePhoto_${state.name}')],
        ['Any', 'Only', 'Exclude'],
      );
    });

    testWidgets('the order round-trips, and every order is reached through a field and a direction', (tester) async {
      await pumpSheet(tester, sort: SearchSort.ratingHighest);

      expect(sectionBody(AdvancedSection.order), findsOneWidget, reason: 'a chosen order opens the section');
      expect(chosenField(tester), SortField.rating);
      expect(chosenDescending(tester), isTrue);
      expect((await apply(tester)).sort, SearchSort.ratingHighest);

      // Ends on the default order.
      for (final sort in SearchSort.values.reversed) {
        await chooseOrder(tester, sort);

        expect(chosenField(tester), sort.field, reason: sort.name);
        expect(chosenDescending(tester), sort == SearchSort.automatic ? isNull : sort.descending, reason: sort.name);
        final result = await apply(tester);
        expect(result.sort, sort);
        expect(result.criteria.isEmpty, isTrue, reason: 'the order is not a filter');
      }
      expect(find.descendant(of: applyButton, matching: find.text('Apply')), findsOneWidget);
      expect(byName('skylab_adv_count_order'), findsNothing, reason: 'back on the default order');
    });

    testWidgets('choosing a field starts with its usual direction, and the other direction is one tap away', (
      tester,
    ) async {
      await pumpSheet(tester);
      await open(tester, AdvancedSection.order);
      expect(chosenField(tester), SortField.automatic);
      expect(byName('skylab_adv_sort'), findsNothing, reason: 'the default order has no direction to choose');

      for (final field in SortField.values.where((field) => field != SortField.automatic)) {
        await tapOn(tester, fieldChip(field));
        final starting = SearchSort.startingWith(field);
        expect((await apply(tester)).sort, starting, reason: field.name);
        expect(countOf(tester, AdvancedSection.order), '1');

        await tapOn(tester, byName(starting.descending ? 'skylab_adv_sort_asc' : 'skylab_adv_sort_desc'));
        expect((await apply(tester)).sort, starting.reversed, reason: field.name);

        // Choosing the field again goes back to the direction it starts with.
        await tapOn(tester, fieldChip(field));
        expect((await apply(tester)).sort, starting, reason: field.name);
      }
    });

    testWidgets('fields and directions are named for what they are', (tester) async {
      await pumpSheet(tester);
      await open(tester, AdvancedSection.order);

      String wordOn(String key) => tester.widget<Text>(byName(key)).data!;
      String labelOf(SortField field) =>
          tester.widget<Text>(find.descendant(of: fieldChip(field), matching: find.byType(Text))).data!;

      expect(
        [for (final field in SortField.values) labelOf(field)],
        [
          'Default',
          'Date taken',
          'Date uploaded',
          'Date modified',
          'File name',
          'File size',
          'Resolution (megapixels)',
          'Duration',
          'Rating',
        ],
      );
      expect(directionWords.keys.toSet(), SortField.values.toSet()..remove(SortField.automatic));
      for (final MapEntry(key: field, value: words) in directionWords.entries) {
        await tapOn(tester, fieldChip(field));

        final starting = SearchSort.startingWith(field);
        final first = starting.descending ? 'skylab_adv_sort_desc' : 'skylab_adv_sort_asc';
        final second = starting.descending ? 'skylab_adv_sort_asc' : 'skylab_adv_sort_desc';
        expect([wordOn(first), wordOn(second)], words, reason: field.name);
        expect(
          tester.getTopLeft(byName(first)).dx,
          lessThan(tester.getTopLeft(byName(second)).dx),
          reason: 'the direction ${field.name} starts with comes first',
        );
        // The chip row and the stored order say the same thing in the same words.
        final context = tester.element(byName('skylab_adv_sort'));
        expect(describeSort(context, starting).toLowerCase(), endsWith(words.first.toLowerCase()), reason: field.name);
        expect(describeSort(context, starting.reversed).toLowerCase(), endsWith(words.last.toLowerCase()));
      }
    });

    testWidgets('ordering by duration or rating says where items without one go', (tester) async {
      await pumpSheet(tester);
      await open(tester, AdvancedSection.order);
      const note = 'Items that have no value for this order come last, in both directions.';
      expect(find.text(note), findsNothing);

      await tapOn(tester, fieldChip(SortField.duration));
      expect(find.text(note), findsOneWidget);
      await tapOn(tester, fieldChip(SortField.rating));
      expect(find.text(note), findsOneWidget);
      await tapOn(tester, fieldChip(SortField.taken));
      expect(find.text(note), findsNothing);
    });

    testWidgets('explains the default order', (tester) async {
      await pumpSheet(tester);
      await open(tester, AdvancedSection.order);

      expect(find.text('The default is newest first.'), findsOneWidget);
      expect(find.textContaining('best match first'), findsNothing);
    });

    testWidgets('for a ranked search every order can still be chosen, and the sheet says what it then means', (
      tester,
    ) async {
      await pumpSheet(tester, ranked: true);
      await open(tester, AdvancedSection.order);

      expect(find.text('The default is newest first.'), findsNothing);
      expect(
        find.text(
          'With smart search the default is best match first. '
          'Any other order puts the results that qualify under "Search relevance" in that order; it adds none.',
        ),
        findsOneWidget,
      );
      for (final field in SortField.values) {
        expect(tester.widget<ChoiceChip>(fieldChip(field)).onSelected, isNotNull, reason: '${field.name} is enabled');
      }
      await chooseOrder(tester, SearchSort.fileSizeSmallest);
      expect((await apply(tester)).sort, SearchSort.fileSizeSmallest);
      await chooseOrder(tester, SearchSort.ratingHighest);
      expect((await apply(tester)).sort, SearchSort.ratingHighest);
    });
  });

  group('clearing', () {
    testWidgets('Clear empties one section and leaves the others alone', (tester) async {
      await pumpSheet(tester, criteria: full, sort: SearchSort.fileSizeLargest);

      await tapOn(tester, byName('skylab_adv_clear_camera'));

      expect(textIn(tester, 'skylab_adv_iso_min'), '');
      expect(textIn(tester, 'skylab_adv_exposure_max'), '');
      expect(byName('skylab_adv_selected_makes_Canon'), findsNothing);
      expect(triState(tester, AdvancedFilterKey.hasCameraInfo), TriState.any);
      expect(byName('skylab_adv_count_camera'), findsNothing);
      expect(byName('skylab_adv_clear_camera'), findsNothing, reason: 'nothing left to clear');
      expect(sectionBody(AdvancedSection.camera), findsOneWidget, reason: 'the section stays open');

      final result = await apply(tester);
      expect(
        result,
        AdvancedFilterResult(
          criteria: full.copyWith(camera: const CameraCriteria()),
          sort: SearchSort.fileSizeLargest,
        ),
      );
    });

    testWidgets('Clear works in every section', (tester) async {
      await pumpSheet(tester, criteria: full, sort: SearchSort.fileSizeLargest);

      var remaining = full;
      for (final section in conditionSections) {
        await tapOn(tester, byName('skylab_adv_clear_${section.name}'));
        final result = await apply(tester);

        if (section == AdvancedSection.order) {
          expect(result.sort, SearchSort.automatic);
          continue;
        }
        for (final filter in remaining.active.reversed.where((filter) => sectionOf(filter.key) == section)) {
          remaining = remaining.without(filter);
        }
        expect(result.criteria, remaining, reason: section.name);
        expect(result.criteria.toJson(), remaining.toJson(), reason: section.name);
        expect(result.sort, SearchSort.fileSizeLargest, reason: section.name);
      }
      expect(remaining.isEmpty, isTrue, reason: 'every condition belongs to a section');
      expect(textIn(tester, 'skylab_adv_near_latitude'), '');
      expect(textIn(tester, 'skylab_adv_near_radius'), '');
    });

    testWidgets('Reset all empties everything, and only Apply reports it', (tester) async {
      await pumpSheet(tester, criteria: full, sort: SearchSort.fileSizeLargest);
      await type(tester, 'skylab_adv_include_field', 'not added yet');
      await type(tester, 'skylab_adv_width_min', 'nonsense');
      expect(canApply(tester), isFalse);

      await tapOn(tester, byName('skylab_adv_reset_all'));

      expect(applied, isEmpty);
      expect(canApply(tester), isTrue);
      expect(find.descendant(of: applyButton, matching: find.text('Apply')), findsOneWidget);
      expect(textIn(tester, 'skylab_adv_include_field'), '');
      expect(textIn(tester, 'skylab_adv_width_min'), '');
      expect(textIn(tester, 'skylab_adv_near_latitude'), '');
      expect(byName('skylab_adv_include_term_0'), findsNothing);
      expect(byName('skylab_adv_date_0'), findsNothing);
      for (final section in AdvancedSection.values) {
        expect(byName('skylab_adv_count_${section.name}'), findsNothing, reason: section.name);
      }

      final result = await apply(tester);
      expect(result, const AdvancedFilterResult(criteria: AdvancedCriteria.none, sort: SearchSort.automatic));
      expect(result.criteria.toJson(), isEmpty);
    });
  });

  group('typed values', () {
    testWidgets('an invalid number shows an error and blocks Apply until it is corrected', (tester) async {
      await pumpSheet(tester);

      // (section, field, what is typed, the error shown)
      const invalid = [
        (AdvancedSection.image, 'width_min', 'abc', 'Enter a number'),
        (AdvancedSection.image, 'width_min', '-5', 'Enter a number greater than 0'),
        (AdvancedSection.image, 'width_max', '0', 'Enter a number greater than 0'),
        (AdvancedSection.image, 'height_min', '1.5', 'Enter a whole number'),
        (AdvancedSection.image, 'height_max', '1,000', 'Enter a whole number'),
        (AdvancedSection.image, 'megapixels_max', '1e3', 'Enter a number'),
        (AdvancedSection.image, 'megapixels_min', '2000000', 'Enter 1000000 or less'),
        (AdvancedSection.image, 'aspectRatio_min', 'wide', 'Enter a number or a ratio such as 3:2'),
        (AdvancedSection.image, 'aspectRatio_max', '3:0', 'Enter a number or a ratio such as 3:2'),
        (AdvancedSection.video, 'duration_min', '-1', 'Enter 0 or more'),
        (AdvancedSection.file, 'fileSize_max', '-0.5', 'Enter 0 or more'),
        (AdvancedSection.camera, 'iso_min', '0', 'Enter a number greater than 0'),
        (AdvancedSection.camera, 'aperture_min', 'f/2', 'Enter a number'),
        (AdvancedSection.camera, 'focalLength_max', '−50', 'Enter a number greater than 0'),
        (AdvancedSection.camera, 'exposure_min', '1/0', 'Enter seconds or a fraction such as 1/250'),
        (AdvancedSection.camera, 'exposure_max', 'fast', 'Enter seconds or a fraction such as 1/250'),
        (AdvancedSection.organisation, 'rating_min', '0', 'Enter a value from 1 to 5'),
        (AdvancedSection.organisation, 'rating_max', '6', 'Enter a value from 1 to 5'),
        (AdvancedSection.organisation, 'rating_min', '2.5', 'Enter a whole number'),
        (AdvancedSection.location, 'near_radius', '5', 'Enter the latitude and longitude, or look up a place'),
      ];

      for (final (section, field, text, error) in invalid) {
        final reason = '$field "$text"';
        await open(tester, section);
        await type(tester, 'skylab_adv_$field', text);

        expect(find.text(error), findsOneWidget, reason: reason);
        expect(canApply(tester), isFalse, reason: reason);
        expect(byName('skylab_adv_fix_errors'), findsOneWidget, reason: reason);
        expect(byName('skylab_adv_section_error_${section.name}'), findsOneWidget, reason: reason);

        await type(tester, 'skylab_adv_$field', '');

        expect(find.text(error), findsNothing, reason: reason);
        expect(canApply(tester), isTrue, reason: reason);
        expect(byName('skylab_adv_fix_errors'), findsNothing, reason: reason);
        expect(byName('skylab_adv_section_error_${section.name}'), findsNothing, reason: reason);
      }
      expect(applied, isEmpty);
    });

    testWidgets('a minimum above the maximum is an error in every range', (tester) async {
      await pumpSheet(tester);

      for (final input in RangeInput.values) {
        await open(tester, input.section);
        await type(tester, 'skylab_adv_${input.name}_min', '5');
        await type(tester, 'skylab_adv_${input.name}_max', '4');

        expect(find.text('The minimum is greater than the maximum'), findsOneWidget, reason: input.name);
        expect(canApply(tester), isFalse, reason: input.name);

        await type(tester, 'skylab_adv_${input.name}_max', '5');

        expect(find.text('The minimum is greater than the maximum'), findsNothing, reason: input.name);
        expect(canApply(tester), isTrue, reason: 'equal ends are a valid range (${input.name})');
        await tapOn(tester, byName('skylab_adv_clear_${input.section.name}'));
      }
    });

    testWidgets('an error in a collapsed section still shows on its header', (tester) async {
      await pumpSheet(tester);
      await open(tester, AdvancedSection.camera);
      await type(tester, 'skylab_adv_iso_min', 'high');

      await tapOn(tester, sectionHeader(AdvancedSection.camera));

      expect(sectionBody(AdvancedSection.camera), findsNothing);
      expect(byName('skylab_adv_section_error_camera'), findsOneWidget);
      expect(canApply(tester), isFalse);

      await tapOn(tester, sectionHeader(AdvancedSection.camera));
      expect(textIn(tester, 'skylab_adv_iso_min'), 'high', reason: 'what was typed is still there to correct');
      expect(find.text('Enter a number'), findsOneWidget);
    });

    testWidgets('coordinates and radius are checked against their limits', (tester) async {
      await pumpSheet(tester);
      await open(tester, AdvancedSection.location);

      // (latitude, longitude, radius, the error shown or null when all is well)
      const cases = [
        ('91', '0', '5', 'Enter a latitude from −90 to 90'),
        ('-90.5', '0', '5', 'Enter a latitude from −90 to 90'),
        ('north', '0', '5', 'Enter a latitude from −90 to 90'),
        ('0', '181', '5', 'Enter a longitude from −180 to 180'),
        ('0', '', '5', 'Enter a longitude from −180 to 180'),
        ('0', '0', '0', 'Enter a radius greater than 0, up to 20000 km'),
        ('0', '0', '', 'Enter a radius greater than 0, up to 20000 km'),
        ('0', '0', '-3', 'Enter a radius greater than 0, up to 20000 km'),
        ('0', '0', '20001', 'Enter a radius greater than 0, up to 20000 km'),
        ('90', '-180', '20000', null),
        ('−33.8688', '151,2093', '2.5', null),
      ];

      for (final (latitude, longitude, radius, error) in cases) {
        final reason = '$latitude / $longitude / $radius';
        await type(tester, 'skylab_adv_near_latitude', latitude);
        await type(tester, 'skylab_adv_near_longitude', longitude);
        await type(tester, 'skylab_adv_near_radius', radius);

        expect(canApply(tester), error == null, reason: reason);
        if (error != null) {
          expect(find.text(error), findsOneWidget, reason: reason);
        }
      }

      final near = (await apply(tester)).criteria.location.near!;
      expect(near, const GeoRadius(latitude: -33.8688, longitude: 151.2093, kilometres: 2.5));
      expect(near.label, '');

      await tapOn(tester, byName('skylab_adv_near_clear'));
      expect((await apply(tester)).criteria.isEmpty, isTrue);
    });

    testWidgets('numbers are read in the unit of their field', (tester) async {
      await pumpSheet(tester);
      for (final section in [
        AdvancedSection.image,
        AdvancedSection.video,
        AdvancedSection.file,
        AdvancedSection.camera,
      ]) {
        await open(tester, section);
      }

      await type(tester, 'skylab_adv_megapixels_min', '1,5');
      await type(tester, 'skylab_adv_megapixels_max', '48.');
      await type(tester, 'skylab_adv_aspectRatio_min', '3:2');
      await type(tester, 'skylab_adv_aspectRatio_max', '16/9');
      await type(tester, 'skylab_adv_duration_min', '0');
      await type(tester, 'skylab_adv_duration_max', '2.5');
      await type(tester, 'skylab_adv_fileSize_min', '0.5');
      await type(tester, 'skylab_adv_fileSize_max', '2048');
      await type(tester, 'skylab_adv_exposure_min', '1/1000');
      await type(tester, 'skylab_adv_exposure_max', '2');
      await type(tester, 'skylab_adv_aperture_min', '.95');

      final criteria = (await apply(tester)).criteria;

      expect(criteria.media.megapixels, const NumRange(min: 1.5, max: 48));
      expect(criteria.media.aspectRatio, const NumRange(min: 1.5, max: 16 / 9));
      expect(criteria.media.duration, const NumRange(min: 0, max: 2.5));
      expect(criteria.media.fileSize, const NumRange(min: 0.5 * megabyte, max: 2048 * megabyte));
      expect(criteria.camera.exposure, const NumRange(min: 0.001, max: 2));
      expect(criteria.camera.aperture, const NumRange(min: 0.95));
      expect(AdvancedCriteria.fromJson(criteria.toJson()), criteria);
    });

    testWidgets('changing the duration unit keeps the meaning of what is typed', (tester) async {
      await pumpSheet(tester);
      await open(tester, AdvancedSection.video);
      expect(find.text('Duration (s)'), findsOneWidget);
      await type(tester, 'skylab_adv_duration_min', '120');
      await type(tester, 'skylab_adv_duration_max', '150');

      await tapOn(tester, byName('skylab_adv_duration_unit_minutes'));

      expect(find.text('Duration (min)'), findsOneWidget);
      expect(textIn(tester, 'skylab_adv_duration_min'), '2');
      expect(textIn(tester, 'skylab_adv_duration_max'), '2.5');
      expect((await apply(tester)).criteria.media.duration, const NumRange(min: 120, max: 150));

      await type(tester, 'skylab_adv_duration_max', '1.5');
      expect(canApply(tester), isFalse, reason: '1.5 minutes is below the minimum of 2 minutes');
      await type(tester, 'skylab_adv_duration_min', '0.7');
      expect((await apply(tester)).criteria.media.duration, const NumRange(min: 42, max: 90));

      await tapOn(tester, byName('skylab_adv_duration_unit_seconds'));
      expect(textIn(tester, 'skylab_adv_duration_min'), '42');
      expect(textIn(tester, 'skylab_adv_duration_max'), '90');
    });

    testWidgets('an aspect ratio preset fills the range, and the range shows the preset', (tester) async {
      await pumpSheet(tester);
      await open(tester, AdvancedSection.image);

      await tapOn(tester, byName('skylab_adv_ratio_16_9'));

      const preset = AspectRatioPreset(16, 9);
      expect(isSelected(tester, 'skylab_adv_ratio_16_9'), isTrue);
      expect(textIn(tester, 'skylab_adv_aspectRatio_min'), '1.7422');
      expect(textIn(tester, 'skylab_adv_aspectRatio_max'), '1.8133');
      expect((await apply(tester)).criteria.media.aspectRatio, preset.range);

      await type(tester, 'skylab_adv_aspectRatio_max', '2');
      expect(isSelected(tester, 'skylab_adv_ratio_16_9'), isFalse, reason: 'no longer the preset');
      expect((await apply(tester)).criteria.media.aspectRatio, NumRange(min: preset.range.min, max: 2));

      await tapOn(tester, byName('skylab_adv_ratio_9_16'));
      expect(isSelected(tester, 'skylab_adv_ratio_9_16'), isTrue);
      await tapOn(tester, byName('skylab_adv_ratio_9_16'));
      expect(isSelected(tester, 'skylab_adv_ratio_9_16'), isFalse);
      expect(textIn(tester, 'skylab_adv_aspectRatio_min'), '');
      expect((await apply(tester)).criteria.isEmpty, isTrue);

      for (final preset in AspectRatioPreset.all) {
        expect(byName('skylab_adv_ratio_${preset.width}_${preset.height}'), findsOneWidget);
      }
    });
  });

  group('words', () {
    testWidgets('words are added, not repeated, removed, and matched all or any', (tester) async {
      await pumpSheet(tester);
      await open(tester, AdvancedSection.words);
      expect(
        find.text(
          'Finds items whose file name or description contains exactly this text. '
          'This is not smart search. Smart search itself cannot exclude things.',
        ),
        findsOneWidget,
      );

      for (final word in ['beach', '  sunset walk ', 'Beach', '']) {
        await type(tester, 'skylab_adv_include_field', word);
        await tapOn(tester, byName('skylab_adv_include_add'));
      }
      expect(textIn(tester, 'skylab_adv_include_field'), '');
      await type(tester, 'skylab_adv_exclude_field', 'draft');
      await tester.testTextInput.receiveAction(TextInputAction.done);
      await tester.pumpAndSettle();

      var keywords = (await apply(tester)).criteria.keywords;
      expect(keywords.include, ['beach', 'sunset walk']);
      expect(keywords.includeMatch, TermMatch.all);
      expect(keywords.exclude, ['draft']);

      await tapOn(tester, byName('skylab_adv_match_any'));
      await tapOn(tester, find.byTooltip('Remove beach'));
      keywords = (await apply(tester)).criteria.keywords;
      expect(keywords.include, ['sunset walk']);
      expect(keywords.includeMatch, TermMatch.any);

      await tapOn(tester, find.byTooltip('Remove draft'));
      expect((await apply(tester)).criteria.active, const [ActiveFilter(AdvancedFilterKey.includeTerms)]);
    });

    testWidgets('clearing the words also puts "all of these" back', (tester) async {
      await pumpSheet(tester, criteria: full);
      expect(tester.widget<SegmentedButton<TermMatch>>(byName('skylab_adv_match')).selected, {TermMatch.any});

      await tapOn(tester, byName('skylab_adv_clear_words'));

      expect(tester.widget<SegmentedButton<TermMatch>>(byName('skylab_adv_match')).selected, {TermMatch.all});
      await type(tester, 'skylab_adv_include_field', 'new');
      expect((await apply(tester)).criteria.keywords.toJson(), {
        'include': ['new'],
        'includeMatch': 'all',
      });
    });
  });

  group('people and albums', () {
    testWidgets('people come from the app\'s people list, named ones first', (tester) async {
      await pumpSheet(tester);
      await open(tester, AdvancedSection.people);
      expect(find.text('Face information only exists for your own library.'), findsOneWidget);
      expect(find.text('People who were not recognised may still be in the picture.'), findsOneWidget);

      await tapOn(tester, byName('skylab_adv_select_peopleAny'));

      final names = tester
          .widgetList<CheckboxListTile>(find.byType(CheckboxListTile))
          .map((tile) => (tile.title! as Text).data)
          .toList();
      expect(names, ['Anna', 'Ben', 'No name']);
      await tapOn(tester, byName('skylab_adv_option_p2'));
      await tapOn(tester, byName('skylab_adv_option_p3'));
      await tapOn(tester, byName('skylab_adv_picker_done'));
      await tapOn(tester, byName('skylab_adv_only_selected'));

      final chosen = (await apply(tester)).criteria.people;
      expect(
        chosen,
        const PeopleCriteria(
          any: [
            NamedRef(id: 'p2', name: 'Ben'),
            NamedRef(id: 'p3', name: ''),
          ],
          onlySelected: true,
        ),
      );
      expect(chosen.any.map((ref) => ref.name).toSet(), {'Ben', ''});
    });

    testWidgets('a person or album cannot be both wanted and unwanted', (tester) async {
      await pumpSheet(tester);
      await open(tester, AdvancedSection.people);
      await choose(tester, AdvancedFilterKey.peopleAny, ['p1', 'p2']);

      await choose(tester, AdvancedFilterKey.peopleNone, ['p1']);

      var criteria = (await apply(tester)).criteria;
      expect(criteria.people.any, const [NamedRef(id: 'p2', name: 'Ben')]);
      expect(criteria.people.none, const [NamedRef(id: 'p1', name: 'Anna')]);

      await open(tester, AdvancedSection.organisation);
      await choose(tester, AdvancedFilterKey.albumsNone, ['a1', 'a2']);
      await choose(tester, AdvancedFilterKey.albumsAny, ['a2']);

      criteria = (await apply(tester)).criteria;
      expect(criteria.organisation.albumsAny, const [NamedRef(id: 'a2', name: 'Holiday 2024')]);
      expect(criteria.organisation.albumsNone, const [NamedRef(id: 'a1', name: 'Family')]);
      expect(criteria.organisation.albumsAny.single.name, 'Holiday 2024');
    });

    testWidgets('a chosen value is removed with its chip, and closing the list without Done changes nothing', (
      tester,
    ) async {
      await pumpSheet(tester, criteria: full);

      await tapOn(tester, find.byTooltip('Remove Zoe'));
      await tapOn(tester, byName('skylab_adv_select_albumsAny'));
      await tapOn(tester, byName('skylab_adv_option_a2'));
      await tapOn(tester, byName('skylab_adv_picker_cancel'));

      final criteria = (await apply(tester)).criteria;
      expect(criteria.people.none, isEmpty);
      expect(criteria.organisation, full.organisation);
    });
  });

  group('albums', () {
    const stored = AdvancedCriteria(
      organisation: OrganisationCriteria(
        albumsAny: [
          NamedRef(id: 'a1', name: 'Family (old name)'),
          NamedRef(id: 'gone-1', name: 'Summer camp'),
        ],
        albumsNone: [NamedRef(id: 'gone-2', name: 'Drafts')],
      ),
    );

    String chipLabel(WidgetTester tester, String chip) =>
        tester.widget<Text>(find.descendant(of: byName(chip), matching: find.byType(Text))).data!;

    testWidgets('are offered from the app\'s own album list, by name, for both pickers', (tester) async {
      await pumpSheet(
        tester,
        extra: overrides(
          albumsValue: Stream.value(const {'a3': '', 'a2': 'Holiday 2024', 'a1': 'Family', 'a4': 'family'}),
        ),
      );
      await open(tester, AdvancedSection.organisation);

      for (final picker in [AdvancedFilterKey.albumsAny, AdvancedFilterKey.albumsNone]) {
        await tapOn(tester, byName('skylab_adv_select_${picker.name}'));
        final tiles = tester.widgetList<CheckboxListTile>(find.byType(CheckboxListTile)).toList();
        expect(
          [for (final tile in tiles) tile.key],
          const [
            Key('skylab_adv_option_a3'),
            Key('skylab_adv_option_a1'),
            Key('skylab_adv_option_a4'),
            Key('skylab_adv_option_a2'),
          ],
          reason: picker.name,
        );
        expect(
          [for (final tile in tiles) (tile.title! as Text).data],
          ['No name', 'Family', 'family', 'Holiday 2024'],
          reason: picker.name,
        );
        await tapOn(tester, byName('skylab_adv_picker_cancel'));
      }

      await choose(tester, AdvancedFilterKey.albumsAny, ['a2']);
      expect((await apply(tester)).criteria.organisation.albumsAny.single.toJson(), {
        'id': 'a2',
        'name': 'Holiday 2024',
      });
    });

    testWidgets('a chosen album is shown under the name it has today', (tester) async {
      await pumpSheet(tester, criteria: stored);

      expect(chipLabel(tester, 'skylab_adv_selected_albumsAny_a1'), 'Family');
      expect(find.text('Family (old name)'), findsNothing);
      expect(byName('skylab_adv_selected_gone_albumsAny_a1'), findsNothing, reason: 'it exists');
    });

    testWidgets('an album that is gone stays chosen and visible under its saved name, marked "not available"', (
      tester,
    ) async {
      await pumpSheet(tester, criteria: stored);

      expect(chipLabel(tester, 'skylab_adv_selected_albumsAny_gone-1'), 'Summer camp (not available)');
      expect(chipLabel(tester, 'skylab_adv_selected_albumsNone_gone-2'), 'Drafts (not available)');
      expect(byName('skylab_adv_selected_gone_albumsAny_gone-1'), findsOneWidget);
      expect(byName('skylab_adv_selected_gone_albumsNone_gone-2'), findsOneWidget);
      expect(
        find.text(
          'An album marked “not available” was deleted or is no longer shared with this account. '
          'Nothing is searched in its place.',
        ),
        findsNWidgets(2),
        reason: 'under each picker that has one',
      );
      expect(countOf(tester, AdvancedSection.organisation), '2');

      // Nothing is dropped behind the user's back: applying as it is keeps all three.
      final untouched = await apply(tester);
      expect(untouched.criteria, stored);
      expect(untouched.criteria.toJson(), stored.toJson());
    });

    testWidgets('an album that is gone can be removed with its chip', (tester) async {
      await pumpSheet(tester, criteria: stored);

      await tapOn(tester, find.byTooltip('Remove Summer camp (not available)'));

      expect(byName('skylab_adv_selected_albumsAny_gone-1'), findsNothing);
      final organisation = (await apply(tester)).criteria.organisation;
      expect(organisation.albumsAny.map((album) => album.id), ['a1']);
      expect(organisation.albumsNone.map((album) => album.id), ['gone-2'], reason: 'the other picker is left alone');
    });

    testWidgets('an album that is gone is listed in the picker, marked, and can be unticked there', (tester) async {
      await pumpSheet(tester, criteria: stored);

      await tapOn(tester, byName('skylab_adv_select_albumsAny'));
      final gone = tester.widget<CheckboxListTile>(byName('skylab_adv_option_gone-1'));
      expect(gone.value, isTrue);
      expect((gone.title! as Text).data, 'Summer camp (not available)');
      expect(gone.secondary, isA<Icon>());
      expect(tester.widget<CheckboxListTile>(byName('skylab_adv_option_a2')).secondary, isNull);
      expect(byName('skylab_adv_option_gone-2'), findsNothing, reason: 'it belongs to the other picker');

      await tapOn(tester, byName('skylab_adv_option_gone-1'));
      await tapOn(tester, byName('skylab_adv_option_a2'));
      await tapOn(tester, byName('skylab_adv_picker_done'));

      final organisation = (await apply(tester)).criteria.organisation;
      expect(organisation.albumsAny.map((album) => album.toJson()), [
        {'id': 'a1', 'name': 'Family'},
        {'id': 'a2', 'name': 'Holiday 2024'},
      ], reason: 'what comes out of the list carries the names of today');
      expect(organisation.albumsNone.single.toJson(), {'id': 'gone-2', 'name': 'Drafts'});
    });

    testWidgets('nothing is called "not available" while the album list is still being read', (tester) async {
      final reading = StreamController<Map<String, String>>();
      addTearDown(reading.close);
      await pumpSheet(
        tester,
        criteria: stored,
        extra: overrides(albumsValue: reading.stream),
        settle: false,
      );

      expect(chipLabel(tester, 'skylab_adv_selected_albumsAny_a1'), 'Family (old name)');
      expect(chipLabel(tester, 'skylab_adv_selected_albumsAny_gone-1'), 'Summer camp');
      expect(chipLabel(tester, 'skylab_adv_selected_albumsNone_gone-2'), 'Drafts');
      expect(find.textContaining('not available'), findsNothing);
      expect(byName('skylab_adv_selected_gone_albumsAny_gone-1'), findsNothing);
      expect(tester.widget<ActionChip>(byName('skylab_adv_select_albumsAny')).onPressed, isNull, reason: 'not yet');

      reading.add(albums);
      await tester.pumpAndSettle();

      expect(chipLabel(tester, 'skylab_adv_selected_albumsAny_a1'), 'Family');
      expect(chipLabel(tester, 'skylab_adv_selected_albumsAny_gone-1'), 'Summer camp (not available)');
      expect(tester.widget<ActionChip>(byName('skylab_adv_select_albumsAny')).onPressed, isNotNull);
    });

    testWidgets('an album that is renamed or removed while the sheet is open shows at once', (tester) async {
      final changes = StreamController<Map<String, String>>();
      addTearDown(changes.close);
      changes.add(albums);
      await pumpSheet(
        tester,
        criteria: const AdvancedCriteria(
          organisation: OrganisationCriteria(
            albumsAny: [
              NamedRef(id: 'a1', name: 'Family'),
              NamedRef(id: 'a2', name: 'Holiday 2024'),
            ],
          ),
        ),
        extra: overrides(albumsValue: changes.stream),
      );
      expect(chipLabel(tester, 'skylab_adv_selected_albumsAny_a2'), 'Holiday 2024');

      changes.add(const {'a2': 'Holiday in Wales'});
      await tester.pumpAndSettle();

      expect(chipLabel(tester, 'skylab_adv_selected_albumsAny_a2'), 'Holiday in Wales');
      expect(chipLabel(tester, 'skylab_adv_selected_albumsAny_a1'), 'Family (not available)');
    });

    testWidgets('when the album list cannot be read the pickers say so and what is chosen can still be removed', (
      tester,
    ) async {
      await pumpSheet(
        tester,
        criteria: stored,
        extra: overrides(albumsValue: Stream.error(StateError('no database'))),
      );

      expect(tester.widget<ActionChip>(byName('skylab_adv_select_albumsAny')).onPressed, isNull);
      expect(byName('skylab_adv_select_error_albumsAny'), findsOneWidget);
      expect(byName('skylab_adv_select_error_albumsNone'), findsOneWidget);
      expect(find.textContaining('not available'), findsNothing, reason: 'unknown is not "gone"');

      await tapOn(tester, find.byTooltip('Remove Summer camp'));
      expect((await apply(tester)).criteria.organisation.albumsAny.map((album) => album.id), ['a1']);
    });
  });

  group('lists of values', () {
    testWidgets('a long list has a search field, a short one does not', (tester) async {
      await pumpSheet(tester);
      await open(tester, AdvancedSection.location);

      await tapOn(tester, byName('skylab_adv_select_countries'));
      expect(byName('skylab_adv_picker_search'), findsNothing);
      expect(find.byType(CheckboxListTile), findsNWidgets(2));
      await tapOn(tester, byName('skylab_adv_picker_cancel'));

      await tapOn(tester, byName('skylab_adv_select_cities'));
      expect(byName('skylab_adv_picker_search'), findsOneWidget);
      await tester.enterText(byName('skylab_adv_picker_search'), 'zur');
      await tester.pumpAndSettle();
      expect(find.byType(CheckboxListTile), findsOneWidget, reason: 'found without typing the umlaut');
      await tapOn(tester, byName('skylab_adv_option_Zürich'));

      await tester.enterText(byName('skylab_adv_picker_search'), 'nowhere');
      await tester.pumpAndSettle();
      expect(find.text('Nothing matches your search.'), findsOneWidget);

      await tester.enterText(byName('skylab_adv_picker_search'), 'PAR');
      await tester.pumpAndSettle();
      await tapOn(tester, byName('skylab_adv_option_Paris'));
      await tapOn(tester, byName('skylab_adv_picker_done'));

      expect((await apply(tester)).criteria.location, const LocationCriteria(cities: {'Paris', 'Zürich'}));
    });

    testWidgets('a value that is no longer offered stays listed so that it can be unticked', (tester) async {
      await pumpSheet(
        tester,
        criteria: const AdvancedCriteria(location: LocationCriteria(cities: {'Atlantis', 'Paris'})),
      );

      await tapOn(tester, byName('skylab_adv_select_cities'));
      expect(tester.widget<CheckboxListTile>(byName('skylab_adv_option_Atlantis')).value, isTrue);
      expect(tester.widget<CheckboxListTile>(byName('skylab_adv_option_Paris')).value, isTrue);
      expect(tester.widget<CheckboxListTile>(byName('skylab_adv_option_Lyon')).value, isFalse);
      await tapOn(tester, byName('skylab_adv_option_Atlantis'));
      await tapOn(tester, byName('skylab_adv_picker_done'));

      expect((await apply(tester)).criteria.location.cities, {'Paris'});
    });

    testWidgets('every list of the libraries\' values is offered', (tester) async {
      await pumpSheet(tester);
      const picks = {
        AdvancedFilterKey.countries: 'Italy',
        AdvancedFilterKey.states: 'Tyrol',
        AdvancedFilterKey.cities: 'Rome',
        AdvancedFilterKey.extensions: 'heic',
        AdvancedFilterKey.makes: 'Sony',
        AdvancedFilterKey.models: 'A7 IV',
        AdvancedFilterKey.lenses: 'FE 24-70mm F2.8',
      };

      for (final MapEntry(key: field, value: value) in picks.entries) {
        await open(tester, sectionOf(field));
        await choose(tester, field, [value]);
      }

      final criteria = (await apply(tester)).criteria;
      expect(criteria.location, const LocationCriteria(countries: {'Italy'}, states: {'Tyrol'}, cities: {'Rome'}));
      expect(criteria.media, const MediaCriteria(extensions: {'heic'}));
      expect(criteria.camera, const CameraCriteria(makes: {'Sony'}, models: {'A7 IV'}, lenses: {'FE 24-70mm F2.8'}));
    });

    testWidgets('when the lists cannot be loaded the sheet says so and still works', (tester) async {
      await pumpSheet(
        tester,
        criteria: const AdvancedCriteria(location: LocationCriteria(countries: {'France'})),
        extra: overrides(facetsError: StateError('no database')),
      );

      expect(tester.widget<ActionChip>(byName('skylab_adv_select_countries')).onPressed, isNull);
      expect(byName('skylab_adv_select_error_countries'), findsOneWidget);
      expect(find.text('The list could not be loaded.'), findsNWidgets(3));

      await tapOn(tester, find.byTooltip('Remove France'));
      await tapOn(tester, byName('skylab_adv_tri_hasGps_no'));

      expect((await apply(tester)).criteria, const AdvancedCriteria(location: LocationCriteria(hasGps: false)));
    });
  });

  group('date conditions', () {
    Future<void> addCondition(WidgetTester tester) async {
      await open(tester, AdvancedSection.dates);
      await tapOn(tester, byName('skylab_adv_date_add'));
    }

    bool canFinish(WidgetTester tester) =>
        tester.widget<ElevatedButton>(byName('skylab_adv_date_done')).onPressed != null;

    testWidgets('a new condition starts as "taken in the last 30 days" and offers every preset', (tester) async {
      await pumpSheet(tester);
      await open(tester, AdvancedSection.dates);
      expect(
        find.text('Relative dates, such as the last 30 days, are worked out again every time the search runs.'),
        findsOneWidget,
      );
      await tapOn(tester, byName('skylab_adv_date_add'));

      expect(find.text('Date condition'), findsOneWidget);
      for (final preset in RelativeDatePreset.values) {
        expect(byName('skylab_adv_date_preset_${preset.name}'), findsOneWidget, reason: preset.name);
      }
      expect(tester.widget<Text>(byName('skylab_adv_date_summary')).data, 'Taken: last 30 days');
      await tapOn(tester, byName('skylab_adv_date_done'));

      expect((await apply(tester)).criteria.dates, const [
        DateFilter(criterion: PresetDate(RelativeDatePreset.last30Days)),
      ]);
    });

    testWidgets('every preset and every kind of date can be chosen', (tester) async {
      await pumpSheet(tester);

      for (final preset in RelativeDatePreset.values) {
        await addCondition(tester);
        await tapOn(tester, byName('skylab_adv_date_field_modified'));
        await tapOn(tester, byName('skylab_adv_date_preset_${preset.name}'));
        await tapOn(tester, byName('skylab_adv_date_done'));
      }

      expect((await apply(tester)).criteria.dates, [
        for (final preset in RelativeDatePreset.values)
          DateFilter(field: DateField.modified, criterion: PresetDate(preset)),
      ]);
      expect(find.text('Every date condition must be met.'), findsOneWidget);
    });

    testWidgets('on this day in earlier years', (tester) async {
      await pumpSheet(tester);
      await addCondition(tester);

      await tapOn(tester, byName('skylab_adv_date_kind_onThisDay'));
      expect(tester.widget<Text>(byName('skylab_adv_date_summary')).data, 'Taken: on this day in earlier years');
      await tapOn(tester, byName('skylab_adv_date_done'));

      expect((await apply(tester)).criteria.dates, const [DateFilter(criterion: OnThisDay())]);
    });

    testWidgets('a rolling range takes a number and a unit', (tester) async {
      await pumpSheet(tester);
      await addCondition(tester);
      await tapOn(tester, byName('skylab_adv_date_kind_rolling'));

      for (final wrong in ['0', '10001', '1.5', 'x']) {
        await type(tester, 'skylab_adv_date_rolling_amount', wrong);
        expect(find.text('Enter a whole number from 1 to 10000'), findsOneWidget, reason: wrong);
        expect(canFinish(tester), isFalse, reason: wrong);
      }
      await type(tester, 'skylab_adv_date_rolling_amount', '');
      expect(canFinish(tester), isFalse, reason: 'a number is needed');

      await type(tester, 'skylab_adv_date_rolling_amount', '3');
      await tapOn(tester, byName('skylab_adv_date_unit_weeks'));
      expect(tester.widget<Text>(byName('skylab_adv_date_summary')).data, 'Taken: last 3 weeks');
      await tapOn(tester, byName('skylab_adv_date_done'));

      expect((await apply(tester)).criteria.dates, const [DateFilter(criterion: RollingDate(3, RollingUnit.weeks))]);
    });

    testWidgets('fixed dates come from the date picker, with either end open', (tester) async {
      await pumpSheet(tester);
      await addCondition(tester);
      await tapOn(tester, byName('skylab_adv_date_kind_fixed'));
      expect(canFinish(tester), isFalse, reason: 'no date chosen yet');
      expect(find.text('Choose a start date, an end date or both.'), findsOneWidget);

      await tapOn(tester, byName('skylab_adv_date_start'));
      await pickDate(tester, '06/30/2024');
      expect(find.text('Start date: 30 Jun 2024'), findsOneWidget);
      expect(tester.widget<Text>(byName('skylab_adv_date_summary')).data, 'Taken: from 30 Jun 2024');

      await tapOn(tester, byName('skylab_adv_date_end'));
      await pickDate(tester, '06/01/2024');
      expect(find.text('The end date is before the start date.'), findsOneWidget);
      expect(canFinish(tester), isFalse);

      await tapOn(tester, find.byTooltip('Clear start date'));
      expect(tester.widget<Text>(byName('skylab_adv_date_summary')).data, 'Taken: until 1 Jun 2024');
      await tapOn(tester, byName('skylab_adv_date_start'));
      await pickDate(tester, '05/01/2024');
      expect(tester.widget<Text>(byName('skylab_adv_date_summary')).data, 'Taken: 1 May 2024 – 1 Jun 2024');
      await tapOn(tester, byName('skylab_adv_date_done'));

      expect((await apply(tester)).criteria.dates, [
        DateFilter(
          criterion: FixedDates(start: DateTime.utc(2024, 5, 1), end: DateTime.utc(2024, 6, 1)),
        ),
      ]);
    });

    testWidgets('particular months and years', (tester) async {
      await pumpSheet(tester);
      await addCondition(tester);
      await tapOn(tester, byName('skylab_adv_date_kind_calendar'));
      expect(canFinish(tester), isFalse, reason: 'nothing chosen yet');

      await tapOn(tester, byName('skylab_adv_date_month_12'));
      expect(tester.widget<Text>(byName('skylab_adv_date_summary')).data, 'Taken: December, any year');

      await type(tester, 'skylab_adv_date_years', '2022, 23');
      expect(find.text('Enter years from 1800 to 9999, separated by commas'), findsOneWidget);
      expect(canFinish(tester), isFalse);

      await type(tester, 'skylab_adv_date_years', '2023, 2022');
      expect(tester.widget<Text>(byName('skylab_adv_date_summary')).data, 'Taken: December 2022, 2023');
      await tapOn(tester, byName('skylab_adv_date_done'));

      expect((await apply(tester)).criteria.dates, [
        DateFilter(
          criterion: CalendarDates(years: const [2022, 2023], months: const [12]),
        ),
      ]);
    });

    testWidgets('a condition can be changed, removed, and left alone by cancelling', (tester) async {
      await pumpSheet(tester, criteria: full);

      await tapOn(tester, byName('skylab_adv_date_edit_1'));
      expect(tester.widget<SegmentedButton<DateField>>(byName('skylab_adv_date_field')).selected, {DateField.uploaded});
      expect(find.text('Start date: 1 Jun 2024'), findsOneWidget);
      expect(find.text('End date: 30 Jun 2024'), findsOneWidget);
      await tapOn(tester, byName('skylab_adv_date_field_taken'));
      await tapOn(tester, byName('skylab_adv_date_cancel'));
      expect((await apply(tester)).criteria.dates, full.dates, reason: 'cancelled');

      await tapOn(tester, byName('skylab_adv_date_edit_1'));
      await tapOn(tester, byName('skylab_adv_date_field_taken'));
      await tapOn(tester, find.byTooltip('Clear end date'));
      await tapOn(tester, byName('skylab_adv_date_done'));
      expect(tester.widget<Text>(byName('skylab_adv_date_1')).data, 'Taken: from 1 Jun 2024');
      expect((await apply(tester)).criteria.dates, [
        full.dates.first,
        DateFilter(criterion: FixedDates(start: DateTime.utc(2024, 6, 1))),
      ]);

      await tapOn(tester, byName('skylab_adv_date_edit_0'));
      expect(isSelected(tester, 'skylab_adv_date_preset_last30Days'), isTrue);
      await tapOn(tester, byName('skylab_adv_date_cancel'));

      await tapOn(tester, find.byTooltip('Remove: Taken: last 30 days'));
      expect((await apply(tester)).criteria.dates, [
        DateFilter(criterion: FixedDates(start: DateTime.utc(2024, 6, 1))),
      ]);
      expect(countOf(tester, AdvancedSection.dates), '1');
    });
  });

  group('near a place', () {
    testWidgets('a place found by name fills the coordinates and a first radius', (tester) async {
      final asked = <String>[];
      await pumpSheet(
        tester,
        extra: overrides(
          lookup: (name) async {
            asked.add(name);
            return const [paris, parisTexas];
          },
        ),
      );
      await open(tester, AdvancedSection.location);

      await type(tester, 'skylab_adv_near_query', ' Paris ');
      await tapOn(tester, byName('skylab_adv_near_lookup'));

      expect(asked, ['Paris']);
      expect(find.text('Île-de-France'), findsOneWidget);
      expect(find.text('Lamar County, Texas'), findsOneWidget);
      await tapOn(tester, byName('skylab_adv_near_result_0'));

      expect(byName('skylab_adv_near_result_0'), findsNothing, reason: 'the list closes once a place is taken');
      expect(textIn(tester, 'skylab_adv_near_latitude'), '48.8566');
      expect(textIn(tester, 'skylab_adv_near_longitude'), '2.3522');
      expect(textIn(tester, 'skylab_adv_near_radius'), '25');
      expect(tester.widget<Text>(byName('skylab_adv_near_selected')).data, 'Place: Paris, Île-de-France');

      await type(tester, 'skylab_adv_near_radius', '40');
      var near = (await apply(tester)).criteria.location.near!;
      expect(near, const GeoRadius(latitude: 48.8566, longitude: 2.3522, kilometres: 40));
      expect(near.label, 'Paris, Île-de-France');

      // Coordinates changed by hand are no longer that place.
      await type(tester, 'skylab_adv_near_latitude', '48.9');
      expect(byName('skylab_adv_near_selected'), findsNothing);
      near = (await apply(tester)).criteria.location.near!;
      expect(near, const GeoRadius(latitude: 48.9, longitude: 2.3522, kilometres: 40));
      expect(near.label, '');
    });

    testWidgets('a failed lookup says so and leaves the coordinates usable', (tester) async {
      await pumpSheet(tester, extra: overrides(lookup: (name) async => throw Exception('offline')));
      await open(tester, AdvancedSection.location);

      await type(tester, 'skylab_adv_near_query', 'Paris');
      await tester.testTextInput.receiveAction(TextInputAction.search);
      await tester.pumpAndSettle();

      expect(
        tester.widget<Text>(byName('skylab_adv_near_lookup_failed')).data,
        'The place could not be looked up. Check your connection, or type the coordinates.',
      );
      expect(canApply(tester), isTrue, reason: 'a failed lookup is not an invalid filter');

      await type(tester, 'skylab_adv_near_latitude', '48.8566');
      await type(tester, 'skylab_adv_near_longitude', '2.3522');
      await type(tester, 'skylab_adv_near_radius', '10');

      expect(
        (await apply(tester)).criteria,
        const AdvancedCriteria(
          location: LocationCriteria(near: GeoRadius(latitude: 48.8566, longitude: 2.3522, kilometres: 10)),
        ),
      );
    });

    testWidgets('without a server connection the lookup fails gracefully', (tester) async {
      // No lookup override: the real one runs, and this test app has no API client.
      await pumpSheet(tester);
      await open(tester, AdvancedSection.location);

      await type(tester, 'skylab_adv_near_query', 'Paris');
      await tapOn(tester, byName('skylab_adv_near_lookup'));

      expect(byName('skylab_adv_near_lookup_failed'), findsOneWidget);
      expect(tester.takeException(), isNull);
      expect(textIn(tester, 'skylab_adv_near_latitude'), '');
    });

    testWidgets('an unknown name says that nothing was found, and an empty name asks nothing', (tester) async {
      final asked = <String>[];
      await pumpSheet(
        tester,
        extra: overrides(
          lookup: (name) async {
            asked.add(name);
            return const [];
          },
        ),
      );
      await open(tester, AdvancedSection.location);

      await tapOn(tester, byName('skylab_adv_near_lookup'));
      expect(asked, isEmpty);

      await type(tester, 'skylab_adv_near_query', 'Xyzzy');
      await tapOn(tester, byName('skylab_adv_near_lookup'));
      expect(asked, ['Xyzzy']);
      expect(
        tester.widget<Text>(byName('skylab_adv_near_no_results')).data,
        'No place with that name was found. Try another name, or type the coordinates.',
      );
    });
  });

  group('not available', () {
    testWidgets('things Immich cannot filter by are listed, disabled, with the reason', (tester) async {
      await pumpSheet(tester);
      for (final section in AdvancedSection.values) {
        await open(tester, section);
      }

      expect(find.byType(AdvancedUnavailableTile), findsNWidgets(unavailableRows.length));
      for (final MapEntry(key: id, value: reason) in unavailableRows.entries) {
        final row = byName('skylab_adv_unavailable_$id');
        final tile = tester.widget<ListTile>(row);
        expect(tile.enabled, isFalse, reason: id);
        expect(tile.onTap, isNull, reason: id);
        expect(tile.trailing, isNull, reason: id);
        expect((tile.subtitle! as Text).data, reason, reason: id);
        expect(
          find.descendant(
            of: row,
            matching: find.byWidgetPredicate(
              (widget) =>
                  widget is TextField ||
                  widget is Switch ||
                  widget is Checkbox ||
                  widget is Radio ||
                  widget is SegmentedButton ||
                  widget is RawChip ||
                  widget is ButtonStyleButton ||
                  widget is IconButton,
            ),
          ),
          findsNothing,
          reason: '$id has nothing that looks like a control',
        );
      }

      String titleOf(String id) => (tester.widget<ListTile>(byName('skylab_adv_unavailable_$id')).title! as Text).data!;
      expect(
        [for (final id in unavailableRows.keys) titleOf(id)],
        ['Frame rate', 'Codec', 'HDR', 'Flash', 'Exposure compensation', 'Has tags or no tags'],
      );

      // Tapping one does nothing.
      await tester.ensureVisible(byName('skylab_adv_unavailable_hdr'));
      await tester.pumpAndSettle();
      await tester.tap(byName('skylab_adv_unavailable_hdr'), warnIfMissed: false);
      await tester.pumpAndSettle();
      expect((await apply(tester)).criteria.isEmpty, isTrue);
    });

    testWidgets('the sections say what their filters cannot do', (tester) async {
      await pumpSheet(tester);
      for (final section in AdvancedSection.values) {
        await open(tester, section);
      }

      for (final note in [
        'An estimate: PNG pictures without camera details, or with "screenshot" in the file name.',
        'An item without the information never matches a range.',
        'Favourites are personal, so a partner\'s items are never favourites.',
        'An unrated item never matches a range.',
        'A duration limit finds videos only.',
      ]) {
        expect(find.text(note), findsOneWidget, reason: note);
      }
    });
  });

  group('showAdvancedFilterSheet', () {
    late List<AdvancedFilterResult?> closed;

    Future<void> pumpOpener(WidgetTester tester, {AdvancedCriteria criteria = AdvancedCriteria.none}) async {
      closed = [];
      await pumpApp(
        tester,
        Builder(
          builder: (context) => Center(
            child: ElevatedButton(
              key: const Key('open'),
              onPressed: () async => closed.add(
                await showAdvancedFilterSheet(
                  context,
                  criteria: criteria,
                  sort: SearchSort.automatic,
                  ranked: false,
                  leadingSections: const [AdvancedFilterSection(id: 'libraries', title: 'Libraries', children: [])],
                ),
              ),
              child: const Text('open'),
            ),
          ),
        ),
      );
      await tester.tap(byName('open'));
      await tester.pumpAndSettle();
    }

    testWidgets('opens a tall sheet over the page', (tester) async {
      await pumpOpener(tester);

      expect(find.text('Advanced filters'), findsOneWidget);
      expect(sectionHeader(AdvancedSection.words), findsOneWidget);
      expect(byName('skylab_adv_section_libraries'), findsOneWidget);
      // About nine tenths of the screen, the drag handle included.
      final top = tester.getTopLeft(find.byType(BottomSheet)).dy;
      expect((844 - top) / 844, inInclusiveRange(0.85, 0.95));
      expect(closed, isEmpty);
    });

    testWidgets('dismissing returns null and reports nothing, whatever was edited', (tester) async {
      await pumpOpener(tester, criteria: full);
      await tapOn(tester, byName('skylab_adv_tri_hasGps_no'));
      await tapOn(tester, byName('skylab_adv_reset_all'));

      // The strip of the page above the sheet.
      await tester.tapAt(const Offset(195, 30));
      await tester.pumpAndSettle();

      expect(find.byType(AdvancedFilterSheet), findsNothing);
      expect(closed, [null]);
    });

    testWidgets('Apply closes the sheet and returns the criteria and order', (tester) async {
      await pumpOpener(tester);
      await open(tester, AdvancedSection.mediaType);
      await tapOn(tester, byName('skylab_adv_kind_photo'));
      await open(tester, AdvancedSection.order);
      await chooseOrder(tester, SearchSort.fileName);

      await tapOn(tester, applyButton);

      expect(find.byType(AdvancedFilterSheet), findsNothing);
      expect(closed, const [
        AdvancedFilterResult(
          criteria: AdvancedCriteria(media: MediaCriteria(kinds: {MediaKind.photo})),
          sort: SearchSort.fileName,
        ),
      ]);
    });
  });

  group('appearance and accessibility', () {
    /// Opens the pickers and the date editor too, so that their layout is checked as well.
    Future<void> walkThrough(WidgetTester tester) async {
      expect(tester.takeException(), isNull);
      for (final section in conditionSections) {
        await tester.ensureVisible(sectionBody(section));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull, reason: section.name);
      }
      await tapOn(tester, byName('skylab_adv_select_peopleAny'));
      expect(tester.takeException(), isNull, reason: 'people list');
      await tapOn(tester, byName('skylab_adv_picker_cancel'));
      await tapOn(tester, byName('skylab_adv_select_cities'));
      expect(tester.takeException(), isNull, reason: 'city list with search');
      await tapOn(tester, byName('skylab_adv_picker_cancel'));

      await tapOn(tester, byName('skylab_adv_date_add'));
      for (final kind in ['preset', 'onThisDay', 'rolling', 'fixed', 'calendar']) {
        await tapOn(tester, byName('skylab_adv_date_kind_$kind'));
        expect(tester.takeException(), isNull, reason: 'date editor, $kind');
      }
      await tapOn(tester, byName('skylab_adv_date_cancel'));

      await type(tester, 'skylab_adv_width_min', 'not a number');
      await type(tester, 'skylab_adv_near_latitude', '900');
      expect(tester.takeException(), isNull, reason: 'with error texts');
      expect(canApply(tester), isFalse);
    }

    testWidgets('lays out at twice the text size without overflow', (tester) async {
      await pumpSheet(tester, criteria: full, sort: SearchSort.takenOldest, ranked: true, textScale: 2);

      await walkThrough(tester);
    });

    testWidgets('lays out in dark mode without overflow', (tester) async {
      await pumpSheet(
        tester,
        criteria: full,
        sort: SearchSort.takenOldest,
        ranked: true,
        theme: ThemeData.dark(useMaterial3: true),
      );

      await walkThrough(tester);
      final context = tester.element(find.byType(AdvancedFilterSheet));
      expect(Theme.of(context).brightness, Brightness.dark);
    });

    testWidgets('lays out on a small phone at the largest text size, in dark mode', (tester) async {
      await pumpSheet(
        tester,
        criteria: full,
        sort: SearchSort.takenOldest,
        theme: ThemeData.dark(useMaterial3: true),
        textScale: 2.5,
        size: const Size(320, 568),
      );

      await walkThrough(tester);
    });

    testWidgets('three-way switches announce what they are and their state', (tester) async {
      final handle = tester.ensureSemantics();
      await pumpSheet(tester);
      await open(tester, AdvancedSection.location);

      SemanticsNode gps() => tester.getSemantics(find.bySemanticsLabel('Has GPS position').first);
      expect(gps().value, 'Any');

      await tapOn(tester, byName('skylab_adv_tri_hasGps_yes'));
      expect(gps().value, 'Yes');

      await tapOn(tester, byName('skylab_adv_tri_hasGps_no'));
      expect(gps().value, 'No');
      handle.dispose();
    });

    testWidgets('sections announce their name, how much is active, and whether they are open', (tester) async {
      final handle = tester.ensureSemantics();
      await pumpSheet(tester, criteria: const AdvancedCriteria(location: LocationCriteria(hasGps: true)));

      expect(find.bySemanticsLabel('Location, 1 filter active'), findsOneWidget);
      expect(find.bySemanticsLabel('Words, no filters active'), findsOneWidget);
      expect(
        tester.getSemantics(find.bySemanticsLabel('Words, no filters active').first),
        isSemantics(isButton: true, hasTapAction: true, hasExpandedState: true, isExpanded: false),
      );
      expect(
        tester.getSemantics(find.bySemanticsLabel('Location, 1 filter active').first),
        isSemantics(isButton: true, hasExpandedState: true, isExpanded: true),
      );
      expect(find.bySemanticsLabel('Clear Location'), findsOneWidget);
      expect(find.bySemanticsLabel('Apply 1 advanced filter'), findsOneWidget);

      await open(tester, AdvancedSection.camera);
      await type(tester, 'skylab_adv_iso_min', 'x');
      expect(
        find.bySemanticsLabel('Camera and EXIF, no filters active. A value in this section needs correcting'),
        findsOneWidget,
      );
      handle.dispose();
    });

    testWidgets('buttons that are only an icon say what they do, and fields say what they are', (tester) async {
      final handle = tester.ensureSemantics();
      await pumpSheet(tester, criteria: full);

      for (final tooltip in [
        'Add word or phrase',
        'Remove beach',
        'Remove Anna',
        'Edit: Taken: last 30 days',
        'Remove: Taken: last 30 days',
        'Look up',
      ]) {
        expect(find.byTooltip(tooltip), findsWidgets, reason: tooltip);
      }
      for (final label in [
        'Width (px), minimum',
        'Width (px), maximum',
        'File size (MB), minimum',
        'Shutter speed (s), maximum',
        'Rating (1 to 5 stars), minimum',
        'Choose: Countries',
        'Must contain: Word or phrase',
      ]) {
        expect(find.bySemanticsLabel(RegExp(RegExp.escape(label))), findsWidgets, reason: label);
      }
      for (final label in ['Megapixels (MP)', 'Focal length (mm)', 'Radius (km)', 'Aperture (f-number)']) {
        expect(find.text(label), findsOneWidget, reason: 'the unit is part of the label');
      }
      handle.dispose();
    });
  });

  group('search relevance', () {
    const account = 'https://photos.skylab.test|user-1';
    Finder preset(RelevancePreset? value) => byName('skylab_rel_preset_${value?.name ?? 'asSaved'}');
    Finder limit(String name) => byName('skylab_rel_limit_$name');
    final makeDefault = byName('skylab_rel_default');

    testWidgets('for a ranked search the section comes first, is open, and shows the setting in force', (tester) async {
      await pumpSheet(tester, ranked: true);

      expect(sectionBody(AdvancedSection.relevance), findsOneWidget);
      expect(countOf(tester, AdvancedSection.relevance), '1');
      expect(
        tester.getTopLeft(sectionHeader(AdvancedSection.relevance)).dy,
        lessThan(tester.getTopLeft(sectionHeader(AdvancedSection.words)).dy),
      );
      expect(
        [for (final value in RelevancePreset.values) isSelected(tester, 'skylab_rel_preset_${value.name}')],
        [false, false, true, false, false, false, false],
        reason: 'Balanced is what a new search starts with',
      );
      expect(byName('skylab_rel_level'), findsNothing, reason: 'the scale is for a strictness of one\'s own');
      expect(byName('skylab_rel_best_50'), findsNothing);
      expect(byName('skylab_rel_diagnostics'), findsOneWidget);
      expect(isSelected(tester, 'skylab_rel_limit_auto'), isTrue);
      expect(preset(null), findsNothing, reason: 'only a search that was saved without a setting can have none');
      expect(find.text('Between precision and the number of results.'), findsOneWidget);
      // Counted as a condition of the section, not among the filters on the Apply button.
      expect(find.descendant(of: applyButton, matching: find.text('Apply')), findsOneWidget);
    });

    testWidgets('a preset and a limit are chosen independently, and Apply hands back exactly those', (tester) async {
      await pumpSheet(tester, ranked: true);

      await tapOn(tester, preset(RelevancePreset.veryStrict));
      expect(find.text('Only what clearly fits. Fewer results, and next to nothing unrelated.'), findsOneWidget);
      await tapOn(tester, limit('250'));
      expect(isSelected(tester, 'skylab_rel_preset_veryStrict'), isTrue, reason: 'the limit leaves the preset alone');

      expect(
        await apply(tester),
        const AdvancedFilterResult(
          criteria: AdvancedCriteria.none,
          sort: SearchSort.automatic,
          relevance: RelevanceSettings(preset: RelevancePreset.veryStrict, candidateLimit: 250),
        ),
      );

      await tapOn(tester, preset(RelevancePreset.broad));
      await tapOn(tester, limit('none'));
      expect(
        (await apply(tester)).relevance,
        const RelevanceSettings(preset: RelevancePreset.broad, candidateLimit: RelevanceSettings.unlimited),
      );
    });

    testWidgets('a strictness of one\'s own: a scale that starts where the search is, said in words', (tester) async {
      await pumpSheet(
        tester,
        ranked: true,
        relevance: const RelevanceSettings(preset: RelevancePreset.strict, candidateLimit: 250),
      );

      await tapOn(tester, preset(RelevancePreset.custom));

      final slider = tester.widget<Slider>(byName('skylab_rel_level'));
      expect(slider.value, 10, reason: 'where "Strict" is');
      expect((slider.min, slider.max, slider.divisions), (0, 20, 20));
      expect(find.text('As Strict'), findsOneWidget);
      expect(isSelected(tester, 'skylab_rel_limit_250'), isTrue, reason: 'the limit is its own choice and stays');

      // Two steps looser: between two named settings, and said as that.
      slider.onChanged!(8);
      await tester.pumpAndSettle();
      expect(find.text('Between Balanced and Strict'), findsOneWidget);
      expect(slider.semanticFormatterCallback!(8), 'Between Balanced and Strict');
      for (var level = 0.0; level <= 20; level++) {
        expect(slider.semanticFormatterCallback!(level), isNot(contains('%')), reason: 'never read out as a share');
      }
      expect((await apply(tester)).relevance, const RelevanceSettings.custom(8, candidateLimit: 250));

      // On a named position it is still the person's own setting, until a named one is chosen.
      tester.widget<Slider>(byName('skylab_rel_level')).onChanged!(7);
      await tester.pumpAndSettle();
      expect((await apply(tester)).relevance, const RelevanceSettings.custom(7, candidateLimit: 250));
      await tapOn(tester, preset(RelevancePreset.balanced));
      expect(byName('skylab_rel_level'), findsNothing);
      expect(
        (await apply(tester)).relevance,
        const RelevanceSettings(preset: RelevancePreset.balanced, candidateLimit: 250),
      );
    });

    testWidgets('best matches: a number, offered or typed, and no limit beside it', (tester) async {
      await pumpSheet(tester, ranked: true);

      await tapOn(tester, preset(RelevancePreset.bestMatches));

      expect(find.textContaining('with no judgement of how well they fit'), findsOneWidget);
      expect(isSelected(tester, 'skylab_rel_best_50'), isTrue, reason: 'what it starts with');
      expect(
        [
          for (final count in RelevanceSettings.bestCounts)
            tester.widget<ChoiceChip>(byName('skylab_rel_best_$count')).label,
        ].map((label) => (label as Text).data),
        ['The 10 best', 'The 25 best', 'The 50 best', 'The 100 best', 'The 250 best'],
      );
      expect(limit('auto'), findsNothing, reason: 'the number is the limit');

      await tapOn(tester, byName('skylab_rel_best_100'));
      expect((await apply(tester)).relevance, const RelevanceSettings.bestMatches(100));

      // Another number: taken when it is one, and said when it is not.
      final other = byName('skylab_rel_best_other');
      await tester.ensureVisible(other);
      await tester.enterText(other, '37');
      await tester.pumpAndSettle();
      expect((await apply(tester)).relevance, const RelevanceSettings.bestMatches(37));
      expect(isSelected(tester, 'skylab_rel_best_100'), isFalse);

      await tester.enterText(other, '5000');
      await tester.pumpAndSettle();
      expect(tester.widget<TextField>(other).decoration!.errorText, '1 to 2,000');
      expect((await apply(tester)).relevance, const RelevanceSettings.bestMatches(37), reason: 'not taken');

      await tapOn(tester, byName('skylab_rel_best_25'));
      expect(tester.widget<TextField>(byName('skylab_rel_best_other')).controller!.text, isEmpty);
      expect((await apply(tester)).relevance, const RelevanceSettings.bestMatches(25));
    });

    testWidgets('every limit there is can be chosen, and no other', (tester) async {
      await pumpSheet(tester, ranked: true);

      expect(
        [
          for (final name in ['auto', '25', '50', '100', '250', '500', '1000', '2000', 'none'])
            tester.widget<ChoiceChip>(limit(name)).label,
        ].map((label) => (label as Text).data),
        [
          'Automatic',
          'The 25 best matches',
          'The 50 best matches',
          'The 100 best matches',
          'The 250 best matches',
          'The 500 best matches',
          'The 1,000 best matches',
          'The 2,000 best matches',
          'No limit of my own',
        ],
      );
      expect(find.byType(TextField), findsNothing, reason: 'no limit of one\'s own making');
    });

    testWidgets('"Unrestricted" cuts nothing: the section does not count as in use, and is open all the same', (
      tester,
    ) async {
      await pumpSheet(tester, ranked: true, relevance: const RelevanceSettings(preset: RelevancePreset.unrestricted));

      expect(byName('skylab_adv_count_relevance'), findsNothing);
      // The way back from "Unrestricted" is not behind a closed section.
      expect(sectionBody(AdvancedSection.relevance), findsOneWidget);
      expect(isSelected(tester, 'skylab_rel_preset_unrestricted'), isTrue);
      expect(find.textContaining('Most of it will be unrelated.'), findsOneWidget);
    });

    testWidgets('a search that is not ranked: the section says so and offers nothing to choose', (tester) async {
      await pumpSheet(tester, relevance: const RelevanceSettings(preset: RelevancePreset.strict));
      await open(tester, AdvancedSection.relevance);

      expect(byName('skylab_rel_not_ranked'), findsOneWidget);
      expect(find.byType(ChoiceChip), findsNothing);
      expect(makeDefault, findsNothing);
      // What the search screen holds for the day the search gets a text is handed back untouched.
      expect((await apply(tester)).relevance, const RelevanceSettings(preset: RelevancePreset.strict));
    });

    testWidgets('a search saved before there were settings stays without one until one is chosen', (tester) async {
      await pumpSheet(tester, ranked: true, relevance: null);
      await open(tester, AdvancedSection.relevance);

      expect(isSelected(tester, 'skylab_rel_preset_asSaved'), isTrue);
      expect(find.textContaining('This search was saved before relevance settings existed.'), findsOneWidget);
      expect(limit('auto'), findsNothing, reason: 'no setting, so no limit of a setting');
      expect(makeDefault, findsNothing);
      expect(byName('skylab_adv_count_relevance'), findsNothing);
      expect((await apply(tester)).relevance, isNull, reason: 'opening and applying changes nothing');

      await tapOn(tester, preset(RelevancePreset.strict));
      expect(limit('auto'), findsOneWidget);
      expect((await apply(tester)).relevance, const RelevanceSettings(preset: RelevancePreset.strict));

      // And back, as long as the sheet is open.
      await tapOn(tester, preset(null));
      expect((await apply(tester)).relevance, isNull);
    });

    testWidgets('"Use for new searches" stores the setting for this account, and only when asked', (tester) async {
      final store = MemoryRelevanceDefaultStore();
      await pumpSheet(
        tester,
        ranked: true,
        extra: [
          ...overrides(),
          skylabAccountKeyProvider.overrideWithValue(account),
          skylabRelevanceDefaultStoreProvider.overrideWithValue(store),
        ],
      );

      expect(tester.widget<TextButton>(makeDefault).onPressed, isNull, reason: 'already what new searches start with');
      await tapOn(tester, preset(RelevancePreset.strict));
      await tapOn(tester, limit('500'));
      expect(await store.read(account), isNull, reason: 'choosing is not making it the default');

      await tapOn(tester, makeDefault);
      const chosen = RelevanceSettings(preset: RelevancePreset.strict, candidateLimit: 500);
      expect(await store.read(account), chosen);
      expect(tester.widget<TextButton>(makeDefault).onPressed, isNull);
      expect(
        ProviderScope.containerOf(
          tester.element(find.byType(AdvancedFilterSheet)),
        ).read(skylabRelevanceDefaultProvider),
        chosen,
      );
    });

    testWidgets('"Reset all" and "Clear" put the relevance back to what new searches start with', (tester) async {
      const own = RelevanceSettings(preset: RelevancePreset.veryStrict, candidateLimit: 100);
      final store = MemoryRelevanceDefaultStore();
      await store.write(account, own);
      await pumpSheet(
        tester,
        ranked: true,
        relevance: const RelevanceSettings(preset: RelevancePreset.broad),
        extra: [
          ...overrides(),
          skylabAccountKeyProvider.overrideWithValue(account),
          skylabRelevanceDefaultStoreProvider.overrideWithValue(store),
        ],
      );
      expect(isSelected(tester, 'skylab_rel_preset_broad'), isTrue);

      await tapOn(tester, byName('skylab_adv_reset_all'));
      expect((await apply(tester)).relevance, own);

      await tapOn(tester, preset(RelevancePreset.balanced));
      await tapOn(tester, byName('skylab_adv_clear_relevance'));
      expect((await apply(tester)).relevance, own);
    });

    testWidgets('lays out on a small phone at the largest text size', (tester) async {
      await pumpSheet(
        tester,
        ranked: true,
        sort: SearchSort.durationLongest,
        thenBy: SearchSort.fileName,
        textScale: 2.5,
        size: const Size(320, 568),
      );
      expect(tester.takeException(), isNull);
      for (final section in [AdvancedSection.relevance, AdvancedSection.order]) {
        await tester.ensureVisible(sectionBody(section));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull, reason: section.name);
      }
      await tapOn(tester, preset(RelevancePreset.unrestricted));
      await tapOn(tester, limit('2000'));
      expect(tester.takeException(), isNull);
    });
  });

  group('the second order', () {
    Finder thenField(SortField? field) => byName('skylab_adv_then_field_${field?.name ?? 'usual'}');
    String labelOf(WidgetTester tester, Finder chip) => (tester.widget<ChoiceChip>(chip).label as Text).data!;

    testWidgets('there is none to choose while the order is the default', (tester) async {
      await pumpSheet(tester, ranked: true);
      await open(tester, AdvancedSection.order);

      expect(thenField(null), findsNothing);
      expect(byName('skylab_adv_then'), findsNothing);
    });

    testWidgets('the usual one is the ranking for a ranked search and newest first otherwise', (tester) async {
      await pumpSheet(tester, ranked: true, sort: SearchSort.durationLongest);
      expect(labelOf(tester, thenField(null)), 'Best match');
      expect(isSelected(tester, 'skylab_adv_then_field_usual'), isTrue);
      expect(thenField(SortField.duration), findsNothing, reason: 'not the field of the first order again');
      expect(thenField(SortField.automatic), findsNothing);

      await pumpSheet(tester, sort: SearchSort.durationLongest);
      expect(labelOf(tester, thenField(null)), 'Newest first');
    });

    testWidgets('a field and its direction are chosen like the first order, and Apply hands them back', (tester) async {
      await pumpSheet(tester, ranked: true, sort: SearchSort.durationLongest);

      await tapOn(tester, thenField(SortField.fileName));
      expect(tester.widget<SegmentedButton<bool>>(byName('skylab_adv_then')).selected.single, isFalse);
      expect((await apply(tester)).thenBy, SearchSort.fileName);

      await tapOn(tester, byName('skylab_adv_then_desc'));
      final result = await apply(tester);
      expect(result.sort, SearchSort.durationLongest);
      expect(result.thenBy, SearchSort.fileNameDescending);

      await tapOn(tester, thenField(null));
      expect((await apply(tester)).thenBy, isNull);
    });

    testWidgets('a first order by the same thing, or none, takes the second away', (tester) async {
      await pumpSheet(tester, sort: SearchSort.durationLongest, thenBy: SearchSort.fileSizeLargest);
      expect(isSelected(tester, 'skylab_adv_then_field_fileSize'), isTrue);

      await chooseOrder(tester, SearchSort.fileSizeSmallest);
      expect((await apply(tester)).thenBy, isNull);

      await tapOn(tester, thenField(SortField.rating));
      await chooseOrder(tester, SearchSort.automatic);
      final result = await apply(tester);
      expect(result.sort, SearchSort.automatic);
      expect(result.thenBy, isNull);
    });
  });

  group('the form', () {
    test('every condition has a section, and every range belongs to the section of its condition', () {
      for (final key in AdvancedFilterKey.values) {
        expect(AdvancedSection.values, contains(sectionOf(key)));
      }
      expect({
        for (final key in AdvancedFilterKey.values) sectionOf(key),
      }, {...conditionSections}..remove(AdvancedSection.order));
      for (final input in RangeInput.values) {
        expect(input.section, sectionOf(input.filterKey));
      }
    });

    test('reads back what it was given, and counts per section', () {
      final form = AdvancedFilterForm(criteria: full, sort: SearchSort.takenOldest);
      addTearDown(form.dispose);

      final reading = form.read();

      expect(reading.isValid, isTrue);
      expect(reading.criteria, full);
      expect(reading.criteria.toJson(), full.toJson());
      expect(reading.sort, SearchSort.takenOldest);
      expect(
        [for (final section in AdvancedSection.values) reading.activeIn(section)],
        // "Search relevance" first: nothing, because this is not a ranked search.
        [0, 2, 4, 2, 5, 4, 5, 1, 3, 8, 7, 1],
      );
    });

    test('tells its listeners about every change', () {
      final form = AdvancedFilterForm(criteria: AdvancedCriteria.none, sort: SearchSort.automatic);
      addTearDown(form.dispose);
      var changes = 0;
      form.addListener(() => changes++);

      form.fields(RangeInput.iso).min.controller.text = '100';
      expect(changes, greaterThan(0));
      expect(form.read().criteria.camera.iso, const NumRange(min: 100));

      changes = 0;
      form.sort = SearchSort.fileName;
      form.change((criteria) => criteria.copyWith(location: const LocationCriteria(hasGps: true)));
      expect(changes, 2);
      expect(form.read().criteria.active, const [
        ActiveFilter(AdvancedFilterKey.hasGps),
        ActiveFilter(AdvancedFilterKey.iso),
      ]);
    });
  });
}
