import 'package:easy_localization/easy_localization.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/constants/locales.dart';
import 'package:immich_mobile/generated/codegen_loader.g.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/date_criterion.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/skylab/search/widgets/active_filter_chips.dart';

import '../../test_utils.dart';

/// Pumps [child] under the search field's width with the English translations.
Future<void> pumpChips(WidgetTester tester, Widget child, {ThemeData? theme, double textScale = 1}) async {
  tester.view.physicalSize = const Size(1170, 2532);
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
          home: Scaffold(body: Column(children: [child])),
        ),
      ),
    ),
  );
  await tester.pumpAndSettle();
}

/// Several conditions from different sections, two of them dates.
final criteria = AdvancedCriteria(
  keywords: const KeywordCriteria(exclude: ['draft']),
  dates: [
    const DateFilter(criterion: PresetDate(RelativeDatePreset.last30Days)),
    DateFilter(
      field: DateField.uploaded,
      criterion: FixedDates(start: DateTime.utc(2024, 6, 1)),
    ),
  ],
  location: const LocationCriteria(hasGps: true),
  media: const MediaCriteria(fileSize: NumRange(min: 500 * 1024 * 1024)),
  camera: const CameraCriteria(iso: NumRange(min: 100, max: 800)),
  organisation: const OrganisationCriteria(
    albumsNone: [NamedRef(id: 'a2', name: 'Holiday 2024')],
  ),
);

void main() {
  setUpAll(TestUtils.init);

  List<InputChip> chips(WidgetTester tester) => tester.widgetList<InputChip>(find.byType(InputChip)).toList();

  String labelOf(WidgetTester tester, InputChip chip) =>
      tester.widget<Text>(find.descendant(of: find.byWidget(chip), matching: find.byType(Text))).data!;

  /// Presses the remove button with [tooltip], scrolling the row to it first.
  Future<void> remove(WidgetTester tester, String tooltip) async {
    final button = find.byTooltip(tooltip);
    await tester.ensureVisible(button);
    await tester.pumpAndSettle();
    await tester.tap(button);
    await tester.pumpAndSettle();
  }

  testWidgets('shows one chip per active filter, in the order of the filter sheet', (tester) async {
    await pumpChips(tester, ActiveFilterChips(criteria: criteria, onChanged: (_) {}));

    expect(
      [for (final chip in chips(tester)) chip.key],
      [for (final filter in criteria.active) ActiveFilterChips.chipKey(filter)],
    );
    expect(
      [for (final chip in chips(tester)) chip.key],
      const [
        Key('skylab_adv_chip_excludeTerms'),
        Key('skylab_adv_chip_date_0'),
        Key('skylab_adv_chip_date_1'),
        Key('skylab_adv_chip_hasGps'),
        Key('skylab_adv_chip_fileSize'),
        Key('skylab_adv_chip_iso'),
        Key('skylab_adv_chip_albumsNone'),
      ],
    );
    expect(
      [for (final chip in chips(tester)) labelOf(tester, chip)],
      [
        'Does not contain: draft',
        'Taken: last 30 days',
        'Uploaded: from 1 Jun 2024',
        'Has GPS position',
        'Larger than 500 MB',
        'ISO 100–800',
        'Not in: Holiday 2024',
      ],
    );
  });

  testWidgets('album chips use the names of today and mark an album that is not available', (tester) async {
    const withAlbums = AdvancedCriteria(
      organisation: OrganisationCriteria(
        albumsAny: [
          NamedRef(id: 'a1', name: 'Holiday 2024'),
          NamedRef(id: 'gone', name: 'Summer camp'),
        ],
        albumsNone: [NamedRef(id: 'a2', name: 'Relatives')],
      ),
    );
    final reported = <AdvancedCriteria>[];
    await pumpChips(
      tester,
      ActiveFilterChips(
        criteria: withAlbums,
        onChanged: reported.add,
        albums: const {'a1': 'Holiday in Wales', 'a2': 'Family'},
      ),
    );

    expect(
      [for (final chip in chips(tester)) labelOf(tester, chip)],
      ['In: Summer camp (not available), Holiday in Wales', 'Not in: Family'],
    );

    // The chip still removes the whole condition, gone album and all.
    await remove(tester, 'Remove filter: In: Summer camp (not available), Holiday in Wales');
    expect(reported.single.organisation.albumsAny, isEmpty);
    expect(reported.single.organisation.albumsNone, withAlbums.organisation.albumsNone);
  });

  testWidgets('without the app\'s albums the chips show the saved names and mark nothing', (tester) async {
    await pumpChips(
      tester,
      ActiveFilterChips(
        criteria: const AdvancedCriteria(
          organisation: OrganisationCriteria(
            albumsAny: [NamedRef(id: 'gone', name: 'Summer camp')],
          ),
        ),
        onChanged: (_) {},
      ),
    );

    expect(labelOf(tester, chips(tester).single), 'In: Summer camp');
  });

  testWidgets('removing a chip reports the criteria without that filter', (tester) async {
    final reported = <AdvancedCriteria>[];
    await pumpChips(tester, ActiveFilterChips(criteria: criteria, onChanged: reported.add));

    await remove(tester, 'Remove filter: Has GPS position');

    expect(reported, [criteria.without(const ActiveFilter(AdvancedFilterKey.hasGps))]);
    expect(reported.single.location.hasGps, isNull);
    expect(reported.single.activeCount, criteria.activeCount - 1);
  });

  testWidgets('removing a date chip removes that date condition only', (tester) async {
    final reported = <AdvancedCriteria>[];
    await pumpChips(tester, ActiveFilterChips(criteria: criteria, onChanged: reported.add));

    await remove(tester, 'Remove filter: Uploaded: from 1 Jun 2024');

    expect(reported, [criteria.without(const ActiveFilter(AdvancedFilterKey.date, 1))]);
    expect(reported.single.dates, [const DateFilter(criterion: PresetDate(RelativeDatePreset.last30Days))]);
  });

  testWidgets('every filter can be removed with its own chip', (tester) async {
    final reported = <AdvancedCriteria>[];
    await pumpChips(tester, ActiveFilterChips(criteria: criteria, onChanged: reported.add));

    for (final chip in chips(tester)) {
      await remove(tester, 'Remove filter: ${labelOf(tester, chip)}');
    }

    expect(reported, [for (final filter in criteria.active) criteria.without(filter)]);
  });

  testWidgets('renders nothing when there is nothing active', (tester) async {
    await pumpChips(tester, ActiveFilterChips(criteria: AdvancedCriteria.none, onChanged: (_) {}));

    expect(find.byType(InputChip), findsNothing);
    expect(find.byKey(const Key('skylab_adv_chips')), findsNothing);
    expect(tester.getSize(find.byType(ActiveFilterChips)), Size.zero);
  });

  testWidgets('an order other than the default is one more chip, after the filters', (tester) async {
    var cleared = 0;
    final reported = <AdvancedCriteria>[];
    await pumpChips(
      tester,
      ActiveFilterChips(
        criteria: const AdvancedCriteria(location: LocationCriteria(hasGps: true)),
        onChanged: reported.add,
        sort: SearchSort.fileSizeLargest,
        onSortCleared: () => cleared++,
      ),
    );

    expect(
      [for (final chip in chips(tester)) chip.key],
      const [Key('skylab_adv_chip_hasGps'), ActiveFilterChips.sortChipKey],
    );
    expect(find.text('File size, largest first'), findsOneWidget);

    await remove(tester, 'Back to the default order');

    expect(cleared, 1);
    expect(reported, isEmpty, reason: 'clearing the order does not touch the filters');
  });

  testWidgets('the relevance of a ranked search is the first chip: it opens the filters and cannot be removed', (
    tester,
  ) async {
    var opened = 0;
    await pumpChips(
      tester,
      ActiveFilterChips(
        criteria: const AdvancedCriteria(location: LocationCriteria(hasGps: true)),
        onChanged: (_) {},
        sort: SearchSort.durationLongest,
        onSortCleared: () {},
        relevanceLabel: 'Relevance: Strict',
        onRelevanceTap: () => opened++,
      ),
    );

    final relevance = find.byKey(ActiveFilterChips.relevanceChipKey);
    expect(tester.widget(relevance), isA<ActionChip>(), reason: 'not a chip with a remove button');
    expect(find.descendant(of: relevance, matching: find.text('Relevance: Strict')), findsOneWidget);
    expect(
      tester.getTopLeft(relevance).dx,
      lessThan(tester.getTopLeft(find.byKey(const Key('skylab_adv_chip_hasGps'))).dx),
      reason: 'before the filters: it decides what the results are',
    );

    await tester.tap(relevance);
    expect(opened, 1);
  });

  testWidgets('the relevance chip is shown on its own, for a search with nothing else set', (tester) async {
    await pumpChips(
      tester,
      ActiveFilterChips(criteria: AdvancedCriteria.none, onChanged: (_) {}, relevanceLabel: 'Relevance: Balanced'),
    );

    expect(find.byKey(const Key('skylab_adv_chips')), findsOneWidget);
    expect(find.text('Relevance: Balanced'), findsOneWidget);
    expect(find.byType(InputChip), findsNothing);
  });

  testWidgets('assets taken out by hand are the last chip, and removing it puts them back', (tester) async {
    var restored = 0;
    await pumpChips(
      tester,
      ActiveFilterChips(
        criteria: AdvancedCriteria.none,
        onChanged: (_) {},
        sort: SearchSort.fileSizeLargest,
        onSortCleared: () {},
        excludedCount: 3,
        onExcludedRestored: () => restored++,
      ),
    );

    expect(
      [for (final chip in chips(tester)) chip.key],
      const [ActiveFilterChips.sortChipKey, ActiveFilterChips.excludedChipKey],
    );
    expect(find.text('3 assets taken out by hand'), findsOneWidget);

    await remove(tester, 'Put back what was taken out');
    expect(restored, 1);

    await pumpChips(tester, ActiveFilterChips(criteria: AdvancedCriteria.none, onChanged: (_) {}, excludedCount: 1));
    expect(find.text('1 asset taken out by hand'), findsOneWidget);
  });

  testWidgets('the order chip is shown on its own, and cannot be removed without a handler', (tester) async {
    await pumpChips(
      tester,
      ActiveFilterChips(criteria: AdvancedCriteria.none, onChanged: (_) {}, sort: SearchSort.takenOldest),
    );

    expect(find.text('Date taken, oldest first'), findsOneWidget);
    expect(chips(tester).single.onDeleted, isNull);
    expect(find.byTooltip('Back to the default order'), findsNothing);
  });

  testWidgets('scrolls sideways instead of overflowing, also in dark mode with large text', (tester) async {
    await pumpChips(
      tester,
      ActiveFilterChips(criteria: criteria, onChanged: (_) {}, sort: SearchSort.ratingHighest),
      theme: ThemeData.dark(useMaterial3: true),
      textScale: 2,
    );

    expect(tester.takeException(), isNull);
    final scroll = tester.widget<SingleChildScrollView>(find.byKey(const Key('skylab_adv_chips')));
    expect(scroll.scrollDirection, Axis.horizontal);

    final last = find.byKey(ActiveFilterChips.sortChipKey);
    expect(tester.getRect(last).left, greaterThan(390), reason: 'the row is wider than the screen');
    await tester.ensureVisible(last);
    await tester.pumpAndSettle();
    expect(tester.getRect(last).right, lessThanOrEqualTo(390));
    expect(tester.takeException(), isNull);
  });

  testWidgets('the row and its remove buttons are named for assistive technology', (tester) async {
    final handle = tester.ensureSemantics();
    await pumpChips(tester, ActiveFilterChips(criteria: criteria, onChanged: (_) {}));

    expect(find.bySemanticsLabel('Active filters'), findsOneWidget);
    expect(find.bySemanticsLabel(RegExp('ISO 100–800')), findsWidgets);
    expect(find.byTooltip('Remove filter: ISO 100–800'), findsOneWidget);
    handle.dispose();
  });
}
