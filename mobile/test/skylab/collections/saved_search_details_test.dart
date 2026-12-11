import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/skylab/collections/pages/smart_collection.page.dart';
import 'package:immich_mobile/skylab/collections/pages/smart_collections.page.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collections.provider.dart';
import 'package:immich_mobile/skylab/collections/widgets/saved_search_details.dart';
import 'package:immich_mobile/skylab/collections/widgets/saved_search_lines.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/date_criterion.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

import '../../unit/presentation/presentation_context.dart';
import 'helpers.dart';
import 'widget_helpers.dart';

/// A search that uses every part of a definition: smart text, a filter of the
/// search screen, albums to include and to exclude (one of them gone), other
/// advanced filters and an order.
final everything = SkylabQuery(
  base: emptySearchFilter().copyWith(context: 'a dog on a beach', mediaType: AssetType.video),
  advanced: const AdvancedCriteria(
    dates: [DateFilter(criterion: PresetDate(RelativeDatePreset.last30Days))],
    media: MediaCriteria(duration: NumRange(min: 60)),
    camera: CameraCriteria(iso: NumRange(min: 100, max: 800)),
    organisation: OrganisationCriteria(
      favourite: true,
      albumsAny: [
        NamedRef(id: 'a1', name: 'Holiday 2024'),
        NamedRef(id: 'gone', name: 'Summer camp'),
      ],
      albumsNone: [NamedRef(id: 'a2', name: 'Relatives')],
    ),
  ),
  sort: SearchSort.durationLongest,
);

void main() {
  late PresentationContext context;
  late CollectionsApp app;

  setUp(() async {
    context = await PresentationContext.create();
    app = CollectionsApp(context)..albums = const {'a1': 'Holiday in Wales', 'a2': 'Family'};
  });

  tearDown(() async => context.dispose());

  final sheet = find.byKey(const Key('skylab_collection_details'));
  final detailsEntry = find.byKey(const Key('skylab_collection_menu_details'));
  final editButton = find.byKey(const Key('skylab_collection_details_edit'));
  final closeButton = find.byKey(const Key('skylab_collection_details_close'));

  SmartCollection dogs({CollectionLibraries? libraries, SmartCollectionCache? cache}) => collection(
    id: 'c-1',
    name: 'Dogs at the seaside',
    query: everything,
    libraries: libraries ?? CollectionLibraries.fixed(LibraryScope.custom(const {alexId, blakeId, caseyId})),
    cache: cache ?? cacheOf(40, exact: false),
  );

  /// The body of the sheet on its own.
  Future<void> pumpDetails(WidgetTester tester, {ThemeData? theme, double textScale = 1}) => app.pump(
    tester,
    const SavedSearchDetails(collectionId: 'c-1'),
    theme: theme,
    textScale: textScale,
  );

  group('what it lists', () {
    testWidgets(
      'the search, the libraries, the albums, every advanced filter, the order, the limits, the last refresh',
      (tester) async {
        await app.seed([dogs()]);
        await pumpDetails(tester);

        expect(find.text('Details'), findsOneWidget);
        expect(
          tester.widget<Text>(find.byKey(const Key('skylab_collection_details_name'))).data,
          'Dogs at the seaside',
        );

        expect(tester.savedSearchHeading('search'), 'Search');
        expect(tester.savedSearchLines('search'), ['Smart search: “a dog on a beach”', 'Videos only']);

        expect(tester.savedSearchHeading('libraries'), 'Libraries');
        expect(tester.savedSearchLines('libraries'), ['Always: Alex Partner, Blake Partner, Casey Hidden']);

        expect(tester.savedSearchHeading('albums'), 'Albums');
        expect(tester.savedSearchLines('albums'), [
          'In any of these albums',
          'Summer camp (not available)',
          'Holiday in Wales',
          'In none of these albums',
          'Family',
        ]);

        expect(tester.savedSearchHeading('filters'), 'Advanced filters (6)');
        expect(tester.savedSearchLines('filters'), [
          'Taken: last 30 days',
          'Longer than 1 min',
          'ISO 100–800',
          'Favourites only',
          'In: Summer camp (not available), Holiday in Wales',
          'Not in: Family',
        ]);
        expect(tester.savedSearchLines('filters'), hasLength(everything.advanced.activeCount), reason: 'every one');

        expect(tester.savedSearchHeading('order'), 'Order');
        expect(tester.savedSearchLines('order'), ['Duration, longest first']);

        expect(tester.savedSearchHeading('limits'), 'Limits');
        expect(tester.savedSearchLines('limits'), [
          'Smart search ranks everything and has no cut-off. The results are the best matches, not a complete list.',
          // One sentence, written over two lines.
          // ignore: no_adjacent_strings_in_list
          'The order is applied to the 1,500 best matches, not to everything. They are all fetched before anything is '
              'shown; more can be included from the results.',
          // One sentence, written over two lines.
          // ignore: no_adjacent_strings_in_list
          'Within an album, smart search covers your own library and the partners shown in your timeline. '
              'What other members added is not searched, and the screen says how much that is.',
        ]);

        expect(tester.savedSearchHeading('extra_0'), 'Last refresh');
        expect(tester.savedSearchLines('extra_0').single, startsWith('at least 40 items · Updated '));

        expect(app.executor.calls, isEmpty, reason: 'looking at a saved search does not run it');
        expect(app.store.writes, 0, reason: 'nor change it');
      },
    );

    testWidgets('an album that is gone is marked, in words and with a sign', (tester) async {
      await app.seed([dogs()]);
      await pumpDetails(tester);

      Finder albumLine(int index) => find.byKey(Key('skylab_lines_albums_$index'));
      final scheme = Theme.of(tester.element(sheet)).colorScheme;
      expect(tester.widget<Text>(albumLine(1)).data, 'Summer camp (not available)');
      expect(tester.widget<Text>(albumLine(1)).style!.color, scheme.error);
      expect(tester.widget<Text>(albumLine(2)).style!.color, isNot(scheme.error));
      final section = find.byKey(const Key('skylab_lines_albums'));
      expect(find.descendant(of: section, matching: find.byIcon(Icons.error_outline)), findsOneWidget);
    });

    testWidgets('sections with nothing to say are left out, and the default order is named', (tester) async {
      await app.seed([collection(id: 'c-1', name: 'Receipts')]);
      await pumpDetails(tester);

      expect(tester.savedSearchLines('search'), ['File name contains “receipt”']);
      expect(tester.savedSearchLines('libraries'), ['Follows the app (now: All libraries)']);
      expect(tester.hasSavedSearchSection('albums'), isFalse);
      expect(tester.hasSavedSearchSection('filters'), isFalse);
      expect(tester.savedSearchLines('order'), ['Default: newest first']);
      expect(
        tester.savedSearchLines('limits').single,
        'With all libraries and no advanced filter or order, the server answers this search page by page, '
        'as in the official app. It needs a connection.',
      );
      expect(tester.savedSearchLines('extra_0'), ['Not opened yet']);
    });

    testWidgets('a smart search in its default order says "best match first"', (tester) async {
      await app.seed([
        collection(
          id: 'c-1',
          query: SkylabQuery(base: emptySearchFilter().copyWith(context: 'a dog on a beach')),
        ),
      ]);
      await pumpDetails(tester);

      expect(tester.savedSearchLines('order'), ['Default: best match first']);
      expect(tester.savedSearchLines('limits'), hasLength(1));
    });

    testWidgets('a search of advanced filters only has no search text, and is answered from this device', (
      tester,
    ) async {
      await app.seed([
        collection(
          id: 'c-1',
          query: SkylabQuery(
            base: emptySearchFilter(),
            advanced: const AdvancedCriteria(media: MediaCriteria(kinds: {MediaKind.video})),
          ),
          cache: cacheOf(12),
        ),
      ]);
      await pumpDetails(tester);

      expect(tester.savedSearchLines('search'), ['No search text']);
      expect(tester.savedSearchHeading('filters'), 'Advanced filters (1)');
      expect(tester.savedSearchLines('filters'), ['Media type: Videos']);
      expect(tester.savedSearchLines('limits'), [
        'Answered from this device: complete, with an exact count, and also offline.',
      ]);
      expect(tester.savedSearchLines('extra_0').single, startsWith('12 items · Updated '));
    });

    testWidgets('a search that follows the app says what the app shows now, and follows a change', (tester) async {
      await app.seed([collection(id: 'c-1', name: 'Receipts')]);
      await pumpDetails(tester);
      expect(tester.savedSearchLines('libraries'), ['Follows the app (now: All libraries)']);
      expect(tester.savedSearchLines('limits').single, startsWith('With all libraries'));

      await tester.container
          .read(skylabLibraryPrefsProvider.notifier)
          .setGlobal(LibraryScope.custom({app.ownUserId, alexId}));
      await tester.pumpAndSettle();

      expect(tester.savedSearchLines('libraries'), ['Follows the app (now: My library, Alex Partner)']);
      expect(tester.savedSearchLines('limits'), [
        'Answered from this device: complete, with an exact count, and also offline.',
      ], reason: 'with chosen libraries the same search is answered by the device');
    });

    testWidgets('an album that is renamed or removed while the sheet is open shows at once', (tester) async {
      await app.seed([dogs()]);
      await pumpDetails(tester);

      app.setAlbums(const {'a2': 'Family and friends'});
      await tester.pumpAndSettle();

      expect(tester.savedSearchLines('albums'), [
        'In any of these albums',
        'Holiday 2024 (not available)',
        'Summer camp (not available)',
        'In none of these albums',
        'Family and friends',
      ]);
      expect(tester.savedSearchLines('limits'), hasLength(2), reason: 'no album is left to search in');
    });

    testWidgets('while the albums are not known yet, the saved names are shown and nothing is marked', (tester) async {
      app.albums = null;
      await app.seed([dogs()]);
      await pumpDetails(tester);

      expect(tester.savedSearchLines('albums'), [
        'In any of these albums',
        'Holiday 2024',
        'Summer camp',
        'In none of these albums',
        'Relatives',
      ]);
      expect(find.textContaining('not available'), findsNothing);
    });

    testWidgets('a collection that was deleted meanwhile says so and offers nothing to edit', (tester) async {
      await app.seed([dogs()]);
      await pumpDetails(tester);

      await tester.container.read(smartCollectionsProvider.notifier).delete('c-1');
      await tester.pumpAndSettle();

      expect(find.text('This smart collection no longer exists.'), findsOneWidget);
      expect(find.byType(SavedSearchLines), findsNothing);
      expect(editButton, findsNothing);
      expect(closeButton, findsOneWidget);
    });

    testWidgets('lays out in dark mode at the largest text size without overflow', (tester) async {
      await app.seed([dogs()]);
      await pumpDetails(tester, theme: ThemeData.dark(useMaterial3: true), textScale: 2.5);

      expect(tester.takeException(), isNull);
      await tester.scrollUntilVisible(
        find.byKey(const Key('skylab_lines_extra_0')),
        300,
        scrollable: find
            .descendant(
              of: find.byKey(const Key('skylab_collection_details_scroll')),
              matching: find.byType(Scrollable),
            )
            .first,
      );
      expect(tester.takeException(), isNull);
      expect(editButton.hitTestable(), findsOneWidget, reason: 'the buttons stay in reach');
    });

    testWidgets('the sections are headings for a screen reader', (tester) async {
      final handle = tester.ensureSemantics();
      await app.seed([dogs()]);
      await pumpDetails(tester);

      for (final heading in ['Details', 'Search', 'Libraries', 'Albums', 'Advanced filters (6)', 'Order', 'Limits']) {
        expect(
          tester.getSemantics(find.text(heading).first),
          isSemantics(isHeader: true, label: heading),
          reason: heading,
        );
      }
      handle.dispose();
    });
  });

  group('from the page of a collection', () {
    Future<void> pumpPage(WidgetTester tester) async {
      await app.seed([dogs()]);
      app.executor.answer = (_) => completeBatch(remoteAssets(3));
      await app.pump(tester, const SmartCollectionPage(collectionId: 'c-1'), isPage: true);
    }

    Future<void> openDetails(WidgetTester tester) => tester.chooseFromMenu(
      find.byKey(const Key('skylab_collection_menu')),
      const Key('skylab_collection_menu_details'),
    );

    testWidgets('the menu has "Details", which opens the sheet over the page', (tester) async {
      await pumpPage(tester);
      await tester.tap(find.byKey(const Key('skylab_collection_menu')));
      await tester.pumpAndSettle();
      expect(find.descendant(of: detailsEntry, matching: find.text('Details')), findsOneWidget);

      await tester.tap(detailsEntry);
      await tester.pumpAndSettle();

      expect(sheet, findsOneWidget);
      expect(find.byType(BottomSheet), findsOneWidget);
      expect(tester.savedSearchLines('order'), ['Duration, longest first']);
      expect(
        tester.savedSearchLines('extra_0').single,
        startsWith('3 items · Updated '),
        reason: 'what this run found',
      );
      expect(app.executor.calls, hasLength(1), reason: 'only the page itself ran the search');
    });

    testWidgets('"Edit search" closes the sheet and hands the collection to the search screen', (tester) async {
      await pumpPage(tester);
      await openDetails(tester);

      await tester.tap(editButton);
      await tester.pumpAndSettle();

      expect(sheet, findsNothing);
      expect(app.edited.map((collection) => collection.id), ['c-1']);
      expect(app.edited.single.query, everything);
    });

    testWidgets('"Close" and a tap outside close the sheet and change nothing', (tester) async {
      await pumpPage(tester);
      final writes = app.store.writes;

      await openDetails(tester);
      await tester.tap(closeButton);
      await tester.pumpAndSettle();
      expect(sheet, findsNothing);

      await openDetails(tester);
      await tester.tapAt(const Offset(195, 40));
      await tester.pumpAndSettle();
      expect(sheet, findsNothing);

      expect(app.edited, isEmpty);
      expect(app.store.writes, writes);
      expect(find.byType(SmartCollectionPage), findsOneWidget);
    });
  });

  group('from the list', () {
    Future<void> pumpList(WidgetTester tester) async {
      await app.seed([dogs(), collection(id: 'c-2', name: 'Receipts')]);
      await app.pump(tester, const SmartCollectionsPage(), isPage: true);
    }

    Finder rowMenu(String id) => find.byKey(Key('skylab_collection_row_menu_$id'));

    testWidgets('the menu of each row opens the details of that collection, without running its search', (
      tester,
    ) async {
      await pumpList(tester);

      await tester.chooseFromMenu(rowMenu('c-1'), const Key('skylab_collection_menu_details'));

      expect(sheet, findsOneWidget);
      expect(tester.widget<Text>(find.byKey(const Key('skylab_collection_details_name'))).data, 'Dogs at the seaside');
      expect(tester.savedSearchHeading('filters'), 'Advanced filters (6)');
      expect(tester.savedSearchLines('extra_0').single, startsWith('at least 40 items · Updated '));

      await tester.tap(closeButton);
      await tester.pumpAndSettle();
      await tester.chooseFromMenu(rowMenu('c-2'), const Key('skylab_collection_menu_details'));

      expect(tester.widget<Text>(find.byKey(const Key('skylab_collection_details_name'))).data, 'Receipts');
      expect(tester.savedSearchLines('extra_0'), ['Not opened yet']);
      expect(app.executor.calls, isEmpty);
      expect(app.store.writes, 0);
    });

    testWidgets('"Edit search" works from there as well', (tester) async {
      await pumpList(tester);
      await tester.chooseFromMenu(rowMenu('c-2'), const Key('skylab_collection_menu_details'));

      await tester.tap(editButton);
      await tester.pumpAndSettle();

      expect(sheet, findsNothing);
      expect(app.edited.map((collection) => collection.id), ['c-2']);
    });
  });
}
