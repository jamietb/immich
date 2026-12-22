import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/person.model.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/widgets/save_search_dialog.dart';
import 'package:immich_mobile/skylab/collections/widgets/smart_collection_dialogs.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/date_criterion.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

import '../../unit/presentation/presentation_context.dart';
import 'helpers.dart';
import 'widget_helpers.dart';

/// A stand-in for the search screen's "Save search" button.
class _Host extends StatefulWidget {
  final SkylabQuery query;
  final LibraryScope searchScope;
  final bool searchScopeIsOwnChoice;
  final SmartCollection? editing;

  const _Host({required this.query, required this.searchScope, required this.searchScopeIsOwnChoice, this.editing});

  @override
  State<_Host> createState() => _HostState();
}

class _HostState extends State<_Host> {
  /// What the dialog returned, once it has.
  SmartCollection? saved;
  int returns = 0;

  @override
  Widget build(BuildContext context) => Center(
    child: TextButton(
      onPressed: () async {
        final result = await showSaveSearchDialog(
          context,
          query: widget.query,
          searchScope: widget.searchScope,
          searchScopeIsOwnChoice: widget.searchScopeIsOwnChoice,
          editing: widget.editing,
        );
        setState(() {
          saved = result;
          returns++;
        });
      },
      child: const Text('Save search…'),
    ),
  );
}

/// Four advanced filters, among them the two album conditions.
const fourFilters = AdvancedCriteria(
  dates: [DateFilter(criterion: PresetDate(RelativeDatePreset.last30Days))],
  media: MediaCriteria(kinds: {MediaKind.video}),
  organisation: OrganisationCriteria(
    favourite: true,
    albumsAny: [NamedRef(id: 'a1', name: 'Holiday 2024')],
  ),
);

/// Two advanced filters and nothing else.
const twoFilters = AdvancedCriteria(
  media: MediaCriteria(kinds: {MediaKind.video}),
  camera: CameraCriteria(iso: NumRange(min: 100, max: 800)),
);

void main() {
  late PresentationContext context;
  late CollectionsApp app;

  setUp(() async {
    context = await PresentationContext.create();
    app = CollectionsApp(context);
  });

  tearDown(() async => context.dispose());

  final query = fileNameQuery('receipt');
  final nameField = find.byKey(const Key('skylab_collection_name_field'));
  final keepLibraries = find.byKey(const Key('skylab_save_keep_libraries'));
  final keepFilters = find.byKey(const Key('skylab_save_keep_filters'));
  final keepOrder = find.byKey(const Key('skylab_save_keep_order'));
  final details = find.byKey(const Key('skylab_save_details'));
  final detailsBody = find.byKey(const Key('skylab_save_details_body'));
  final nothingToSave = find.byKey(const Key('skylab_save_nothing'));
  final cancel = find.byKey(const Key('skylab_collection_save_cancel'));
  final save = find.byKey(const Key('skylab_collection_save'));
  final saveAsNew = find.byKey(const Key('skylab_collection_save_as_new'));
  final dialog = find.byKey(const Key('skylab_collection_save_dialog'));

  Future<void> open(
    WidgetTester tester, {
    LibraryScope scope = const LibraryScope.all(),
    bool ownChoice = false,
    SmartCollection? editing,
    SkylabQuery? withQuery,
    ThemeData? theme,
    double textScale = 1,
  }) async {
    await app.pump(
      tester,
      _Host(query: withQuery ?? query, searchScope: scope, searchScopeIsOwnChoice: ownChoice, editing: editing),
      theme: theme,
      textScale: textScale,
    );
    await tester.tap(find.text('Save search…'));
    await tester.pumpAndSettle();
  }

  _HostState host(WidgetTester tester) => tester.state<_HostState>(find.byType(_Host));

  /// Scrolls the dialog to [finder] and taps it.
  Future<void> tapOn(WidgetTester tester, Finder finder) async {
    await tester.ensureVisible(finder);
    await tester.pumpAndSettle();
    await tester.tap(finder);
    await tester.pumpAndSettle();
  }

  Future<void> saveAs(WidgetTester tester, String name, {Finder? button}) async {
    await tester.enterText(nameField, name);
    await tester.tap(button ?? save);
    await tester.pumpAndSettle();
  }

  bool isTicked(WidgetTester tester, Finder tile) => tester.widget<CheckboxListTile>(tile).value ?? false;

  bool canTick(WidgetTester tester, Finder tile) => tester.widget<CheckboxListTile>(tile).onChanged != null;

  bool canPress(WidgetTester tester, Finder button) => tester.widget<TextButton>(button).onPressed != null;

  String titleOf(WidgetTester tester, Finder tile) => (tester.widget<CheckboxListTile>(tile).title! as Text).data!;

  /// What the dialog says about one part: `search`, `libraries`, `filters` or `order`.
  String summary(WidgetTester tester, String part) =>
      tester.widget<Text>(find.byKey(Key('skylab_save_summary_$part'))).data!;

  group('a new collection', () {
    testWidgets('needs a name: an empty one is refused and nothing is saved', (tester) async {
      await open(tester);
      expect(find.text('Save search'), findsOneWidget);

      await tester.tap(save);
      await tester.pumpAndSettle();
      expect(find.text('Enter a name.'), findsOneWidget);
      expect(dialog, findsOneWidget);

      await tester.enterText(nameField, '    ');
      await tester.tap(save);
      await tester.pumpAndSettle();
      expect(find.text('Enter a name.'), findsOneWidget);
      expect(await app.stored(), isEmpty);
      expect(app.store.writes, 0);
      expect(host(tester).returns, 0);
    });

    testWidgets('cannot be given a name longer than 80 characters', (tester) async {
      await open(tester);

      await saveAs(tester, 'x' * 120);

      expect((await app.stored()).single.name, 'x' * 80);
    });

    testWidgets('a simple search is saved as it always was: the search, the trimmed name, following the app', (
      tester,
    ) async {
      await open(tester);

      expect(summary(tester, 'search'), 'File name contains “receipt”');
      expect(isTicked(tester, keepLibraries), isFalse);
      expect(isTicked(tester, keepFilters), isFalse);
      expect(isTicked(tester, keepOrder), isFalse);
      expect(canTick(tester, keepFilters), isFalse, reason: 'there are no advanced filters to keep');
      expect(canTick(tester, keepOrder), isFalse, reason: 'there is no chosen order to keep');
      expect(titleOf(tester, keepFilters), 'Advanced filters');
      expect(summary(tester, 'filters'), 'No advanced filters');
      expect(summary(tester, 'order'), 'Default order');
      expect(saveAsNew, findsNothing, reason: 'nothing is being edited');
      expect(find.byKey(const Key('skylab_save_editing_note')), findsNothing);
      expect((tester.widget<TextButton>(save).child! as Text).data, 'Save');

      await saveAs(tester, '  Receipts ');

      expect(dialog, findsNothing);
      final saved = host(tester).saved!;
      expect(saved.name, 'Receipts');
      expect(saved.query, query);
      expect(saved.query.toJson(), query.toJson());
      expect(saved.libraries, const CollectionLibraries.followApp());
      expect(saved.pinned, isFalse);
      expect(saved.cache, isNull);
      expect(await app.stored(), [saved]);
      expect(app.executor.calls, isEmpty, reason: 'saving a search does not run it');
    });

    testWidgets('follows the app when the search used the app-wide choice of all libraries', (tester) async {
      await open(tester);

      expect(isTicked(tester, keepLibraries), isFalse);
      expect(titleOf(tester, keepLibraries), 'Libraries');
      expect(summary(tester, 'libraries'), 'Shows whichever libraries the app is set to show.');
    });

    testWidgets('keeps the libraries when the search had libraries of its own', (tester) async {
      await open(tester, scope: LibraryScope.custom(const {alexId}), ownChoice: true);

      expect(isTicked(tester, keepLibraries), isTrue);
      expect(summary(tester, 'libraries'), 'Always these libraries: Alex Partner');

      await saveAs(tester, 'From Alex');

      expect(host(tester).saved!.libraries, CollectionLibraries.fixed(LibraryScope.custom(const {alexId})));
    });

    testWidgets('keeps the libraries when the search chose all libraries for itself', (tester) async {
      await open(tester, ownChoice: true);

      expect(isTicked(tester, keepLibraries), isTrue);
      expect(summary(tester, 'libraries'), 'Always these libraries: All libraries');
    });

    testWidgets('keeps the libraries when the app-wide choice it used was narrowed', (tester) async {
      await open(tester, scope: const LibraryScope.allPartners());

      expect(isTicked(tester, keepLibraries), isTrue);
      expect(summary(tester, 'libraries'), 'Always these libraries: All partner libraries');
    });

    testWidgets('the suggestion can be changed either way before saving', (tester) async {
      await open(tester, scope: LibraryScope.custom(const {alexId, blakeId}), ownChoice: true);
      await tapOn(tester, keepLibraries);
      expect(isTicked(tester, keepLibraries), isFalse);
      expect(summary(tester, 'libraries'), 'Shows whichever libraries the app is set to show.');
      await saveAs(tester, 'Following');
      expect(host(tester).saved!.libraries, const CollectionLibraries.followApp());

      await tester.tap(find.text('Save search…'));
      await tester.pumpAndSettle();
      await tapOn(tester, keepLibraries);
      await tapOn(tester, keepLibraries);
      expect(isTicked(tester, keepLibraries), isTrue);
      await saveAs(tester, 'Fixed');
      expect(host(tester).saved!.libraries, CollectionLibraries.fixed(LibraryScope.custom(const {alexId, blakeId})));
      expect((await app.stored()).map((c) => c.name), ['Following', 'Fixed']);
    });

    testWidgets('cancelling saves nothing and returns nothing', (tester) async {
      await open(tester);
      await tester.enterText(nameField, 'Receipts');

      await tester.tap(cancel);
      await tester.pumpAndSettle();

      expect(dialog, findsNothing);
      expect(host(tester).returns, 1);
      expect(host(tester).saved, isNull);
      expect(await app.stored(), isEmpty);
    });

    testWidgets('a failure to save is shown in the dialog, which stays open', (tester) async {
      await open(tester);
      app.store.writeError = const FormatException('disk full');

      await saveAs(tester, 'Receipts');

      expect(find.byKey(const Key('skylab_collection_save_error')), findsOneWidget);
      expect(find.text('The change could not be saved. Try again.'), findsOneWidget);
      expect(dialog, findsOneWidget);
      expect(host(tester).returns, 0);

      app.store.writeError = null;
      await tester.tap(save);
      await tester.pumpAndSettle();
      expect(dialog, findsNothing);
      expect((await app.stored()).single.name, 'Receipts');
    });

    testWidgets('says that smart collections stay on this device', (tester) async {
      await open(tester);

      expect(find.text('Smart collections are kept on this device only.'), findsOneWidget);
    });

    testWidgets('lays out in dark mode at the largest text size without overflow, everything opened', (tester) async {
      app.albums = const {'a1': 'Holiday 2024'};
      await open(
        tester,
        withQuery: SkylabQuery(
          base: emptySearchFilter().copyWith(context: 'a dog on a beach'),
          advanced: fourFilters.copyWith(
            organisation: const OrganisationCriteria(
              albumsAny: [
                NamedRef(id: 'a1', name: 'Holiday 2024'),
                NamedRef(id: 'gone', name: 'Summer camp'),
              ],
            ),
          ),
          sort: SearchSort.durationLongest,
        ),
        scope: LibraryScope.custom(const {alexId, blakeId}),
        ownChoice: true,
        editing: collection(name: 'A collection with quite a long name to wrap'),
        theme: ThemeData.dark(useMaterial3: true),
        textScale: 2.5,
      );
      expect(tester.takeException(), isNull);

      await tapOn(tester, details);

      expect(tester.takeException(), isNull);
      expect(dialog, findsOneWidget);
      expect(detailsBody, findsOneWidget);
      for (final button in [cancel, saveAsNew, save]) {
        expect(button.hitTestable(), findsOneWidget, reason: 'the buttons stay in reach');
      }
    });

    testWidgets('is one dialog that scrolls, with the buttons always in reach', (tester) async {
      await open(
        tester,
        withQuery: SkylabQuery(
          base: emptySearchFilter().copyWith(context: 'a dog on a beach'),
          advanced: fourFilters,
          sort: SearchSort.durationLongest,
        ),
      );
      await tapOn(tester, details);

      expect(find.byType(AlertDialog), findsOneWidget, reason: 'nothing opens on top of it');
      expect(tester.widget<AlertDialog>(dialog).scrollable, isTrue);
      expect(save.hitTestable(), findsOneWidget);
      expect(cancel.hitTestable(), findsOneWidget);
    });
  });

  group('what is saved', () {
    testWidgets('the search line says the text, how it is matched, and the filters of the search screen', (
      tester,
    ) async {
      Future<String> searchLine(SearchFilter base) async {
        await open(
          tester,
          withQuery: SkylabQuery(base: base, advanced: twoFilters),
        );
        final line = summary(tester, 'search');
        await tester.tap(cancel);
        await tester.pumpAndSettle();
        return line;
      }

      final empty = emptySearchFilter();
      expect(await searchLine(empty.copyWith(context: 'a dog on a beach')), 'Smart search: “a dog on a beach”');
      expect(await searchLine(empty.copyWith(filename: 'IMG_')), 'File name contains “IMG_”');
      expect(await searchLine(empty.copyWith(description: 'hike')), 'Description contains “hike”');
      expect(await searchLine(empty.copyWith(ocr: 'invoice')), 'Text in the picture: “invoice”');
      expect(await searchLine(empty), 'No search text');
      expect(
        await searchLine(
          empty.copyWith(
            people: {const Person(id: 'p-1', name: 'Sample One')},
            location: const SearchLocationFilter(country: 'Sampleland'),
            mediaType: AssetType.video,
            display: const SearchDisplayFilters(isNotInAlbum: false, isArchive: false, isFavorite: true),
          ),
        ),
        'No search text · People: Sample One · Place: Sampleland · Videos only · Favourites',
      );
      expect(
        await searchLine(empty.copyWith(context: 'beach', mediaType: AssetType.image)),
        'Smart search: “beach” · Photos only',
      );
    });

    testWidgets('advanced filters without an order: ticked, counted and named; the order cannot be ticked', (
      tester,
    ) async {
      final withFilters = SkylabQuery(base: query.base, advanced: twoFilters);
      await open(tester, withQuery: withFilters);

      expect(isTicked(tester, keepFilters), isTrue);
      expect(canTick(tester, keepFilters), isTrue);
      expect(titleOf(tester, keepFilters), 'Advanced filters (2)');
      expect(summary(tester, 'filters'), 'Media type: Videos · ISO 100–800');
      expect(isTicked(tester, keepOrder), isFalse);
      expect(canTick(tester, keepOrder), isFalse);
      expect(summary(tester, 'order'), 'Default order');

      await saveAs(tester, 'Videos');

      final saved = host(tester).saved!;
      expect(saved.query, withFilters);
      expect(saved.query.toJson(), withFilters.toJson());
      expect(saved.query.sort, SearchSort.automatic);
      expect(saved.libraries, const CollectionLibraries.followApp());
    });

    testWidgets('an order without advanced filters: ticked and named; the filters cannot be ticked', (tester) async {
      final ordered = SkylabQuery(base: query.base, sort: SearchSort.durationLongest);
      await open(tester, withQuery: ordered);

      expect(isTicked(tester, keepOrder), isTrue);
      expect(canTick(tester, keepOrder), isTrue);
      expect(summary(tester, 'order'), 'Duration, longest first');
      expect(isTicked(tester, keepFilters), isFalse);
      expect(canTick(tester, keepFilters), isFalse);
      expect(summary(tester, 'filters'), 'No advanced filters');

      await saveAs(tester, 'Longest');

      final saved = host(tester).saved!;
      expect(saved.query, ordered);
      expect(saved.query.sort, SearchSort.durationLongest);
      expect(saved.query.advanced.isEmpty, isTrue);
    });

    testWidgets('every order is named as the filter sheet names it', (tester) async {
      for (final (sort, words) in [
        (SearchSort.takenOldest, 'Date taken, oldest first'),
        (SearchSort.fileNameDescending, 'File name, Z to A'),
        (SearchSort.fileSizeSmallest, 'File size, smallest first'),
        (SearchSort.ratingLowest, 'Rating, lowest first'),
      ]) {
        await open(
          tester,
          withQuery: SkylabQuery(base: query.base, sort: sort),
        );
        expect(summary(tester, 'order'), words);
        await tester.tap(cancel);
        await tester.pumpAndSettle();
      }
    });

    testWidgets('the summary names the first three filters and counts the rest', (tester) async {
      app.albums = const {'a1': 'Holiday in Wales'};
      await open(
        tester,
        withQuery: SkylabQuery(base: query.base, advanced: fourFilters),
      );

      expect(titleOf(tester, keepFilters), 'Advanced filters (4)');
      expect(summary(tester, 'filters'), 'Taken: last 30 days · Media type: Videos · Favourites only and 1 more');
    });

    testWidgets('exactly three filters are all named', (tester) async {
      await open(
        tester,
        withQuery: SkylabQuery(
          base: query.base,
          advanced: twoFilters.copyWith(location: const LocationCriteria(hasGps: true)),
        ),
      );

      expect(summary(tester, 'filters'), 'Has GPS position · Media type: Videos · ISO 100–800');
    });

    group('unticking a part leaves exactly that part out', () {
      final full = SkylabQuery(base: query.base, advanced: twoFilters, sort: SearchSort.fileSizeLargest);
      final scope = LibraryScope.custom(const {alexId});

      Future<SmartCollection> saveWithout(WidgetTester tester, Finder? part) async {
        await open(tester, withQuery: full, scope: scope, ownChoice: true);
        expect(isTicked(tester, keepLibraries), isTrue);
        expect(isTicked(tester, keepFilters), isTrue);
        expect(isTicked(tester, keepOrder), isTrue);
        if (part != null) {
          await tapOn(tester, part);
          expect(isTicked(tester, part), isFalse);
        }
        await saveAs(tester, 'Saved');
        return host(tester).saved!;
      }

      testWidgets('nothing unticked: everything is saved', (tester) async {
        final saved = await saveWithout(tester, null);

        expect(saved.query, full);
        expect(saved.query.toJson(), full.toJson());
        expect(saved.libraries, CollectionLibraries.fixed(scope));
      });

      testWidgets('the advanced filters', (tester) async {
        final saved = await saveWithout(tester, keepFilters);

        expect(saved.query.advanced, AdvancedCriteria.none);
        expect(saved.query.toJson().containsKey('advanced'), isFalse);
        expect(saved.query.base, full.base);
        expect(saved.query.sort, SearchSort.fileSizeLargest);
        expect(saved.libraries, CollectionLibraries.fixed(scope));
      });

      testWidgets('the order', (tester) async {
        final saved = await saveWithout(tester, keepOrder);

        expect(saved.query.sort, SearchSort.automatic);
        expect(saved.query.toJson().containsKey('sort'), isFalse);
        expect(saved.query.base, full.base);
        expect(saved.query.advanced, twoFilters);
        expect(saved.libraries, CollectionLibraries.fixed(scope));
      });

      testWidgets('the libraries', (tester) async {
        final saved = await saveWithout(tester, keepLibraries);

        expect(saved.libraries, const CollectionLibraries.followApp());
        expect(saved.query, full);
        expect(saved.query.toJson(), full.toJson());
      });

      testWidgets('a part can be ticked again', (tester) async {
        await open(tester, withQuery: full, scope: scope, ownChoice: true);
        for (final part in [keepFilters, keepOrder, keepLibraries]) {
          await tapOn(tester, part);
          await tapOn(tester, part);
          expect(isTicked(tester, part), isTrue);
        }
        await saveAs(tester, 'Saved');

        expect(host(tester).saved!.query, full);
        expect(host(tester).saved!.libraries, CollectionLibraries.fixed(scope));
      });
    });

    testWidgets('a search with nothing in it cannot be saved, and the dialog says why', (tester) async {
      final filtersOnly = SkylabQuery(base: emptySearchFilter(), advanced: twoFilters, sort: SearchSort.fileName);
      await open(tester, withQuery: filtersOnly);
      expect(summary(tester, 'search'), 'No search text');
      expect(nothingToSave, findsNothing);
      expect(canPress(tester, save), isTrue, reason: 'advanced filters alone are a search');

      await tapOn(tester, keepFilters);

      expect(nothingToSave, findsOneWidget);
      expect(find.text('There is nothing to save. Add search text or a filter first.'), findsOneWidget);
      expect(canPress(tester, save), isFalse, reason: 'an order alone finds nothing');
      await tester.enterText(nameField, 'Nothing');
      await tester.testTextInput.receiveAction(TextInputAction.done);
      await tester.pumpAndSettle();
      expect(await app.stored(), isEmpty, reason: 'the keyboard cannot save it either');
      expect(dialog, findsOneWidget);

      await tapOn(tester, keepFilters);

      expect(nothingToSave, findsNothing);
      expect(canPress(tester, save), isTrue);
      await tester.tap(save);
      await tester.pumpAndSettle();
      expect(host(tester).saved!.query, filtersOnly);
    });

    testWidgets('"Done" on the keyboard puts the keyboard away and leaves the choices to the dialog', (tester) async {
      await open(
        tester,
        withQuery: SkylabQuery(base: emptySearchFilter().copyWith(filename: 'receipt')),
      );
      expect(
        tester.widget<CollectionNameField>(nameField).autofocus,
        isTrue,
        reason: 'a new saved search needs a name first',
      );

      await tester.enterText(nameField, 'Receipts');
      await tester.testTextInput.receiveAction(TextInputAction.done);
      await tester.pumpAndSettle();

      expect(dialog, findsOneWidget);
      expect(await app.stored(), isEmpty);
      await tester.tap(save);
      await tester.pumpAndSettle();
      expect((await app.stored()).single.name, 'Receipts');
    });

    testWidgets('a search without text, filters or advanced filters cannot be saved at all', (tester) async {
      await open(tester, withQuery: SkylabQuery.empty());

      expect(nothingToSave, findsOneWidget);
      expect(canPress(tester, save), isFalse);
      expect(canPress(tester, cancel), isTrue);
    });

    testWidgets('"Everything that will be saved" lists the definition and follows the tick boxes', (tester) async {
      app.albums = const {'a1': 'Holiday 2024'};
      final full = SkylabQuery(
        base: emptySearchFilter().copyWith(context: 'a dog on a beach', mediaType: AssetType.video),
        advanced: fourFilters,
        sort: SearchSort.durationLongest,
      );
      await open(tester, withQuery: full, scope: LibraryScope.custom(const {alexId, blakeId}), ownChoice: true);
      expect(detailsBody, findsNothing, reason: 'closed until asked for');

      await tapOn(tester, details);

      expect(tester.savedSearchLines('search'), ['Smart search: “a dog on a beach”', 'Videos only']);
      expect(tester.savedSearchLines('libraries'), ['Always: Alex Partner, Blake Partner']);
      expect(tester.savedSearchLines('albums'), ['In any of these albums', 'Holiday 2024']);
      expect(tester.savedSearchLines('filters'), [
        'Taken: last 30 days',
        'Media type: Videos',
        'Favourites only',
        'In: Holiday 2024',
      ]);
      expect(find.text('Advanced filters (4)'), findsNWidgets(2), reason: 'the tick box and the heading');
      expect(tester.savedSearchLines('order'), ['Duration, longest first']);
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

      await tapOn(tester, keepOrder);
      expect(tester.savedSearchLines('order'), ['Default: best match first']);
      expect(tester.savedSearchLines('limits'), hasLength(2), reason: 'no order, so nothing to say about it');

      await tapOn(tester, keepFilters);
      expect(tester.hasSavedSearchSection('filters'), isFalse);
      expect(tester.hasSavedSearchSection('albums'), isFalse);
      expect(tester.savedSearchLines('limits'), hasLength(1));

      await tapOn(tester, keepLibraries);
      expect(tester.savedSearchLines('libraries'), ['Follows the app (now: All libraries)']);

      await tapOn(tester, keepFilters);
      expect(tester.savedSearchLines('filters'), hasLength(4));

      await tapOn(tester, details);
      expect(detailsBody, findsNothing);

      // What was shown at the end is what is saved.
      await saveAs(tester, 'Dogs');
      final saved = host(tester).saved!;
      expect(saved.query, SkylabQuery(base: full.base, advanced: fourFilters));
      expect(saved.libraries, const CollectionLibraries.followApp());
    });

    group('a smart search with a relevance setting (SL-005)', () {
      const strict = RelevanceSettings(preset: RelevancePreset.strict, candidateLimit: 250);
      final motorbikes = SkylabQuery(
        base: emptySearchFilter().copyWith(context: 'a motorbike', mediaType: AssetType.video),
        advanced: const AdvancedCriteria(
          organisation: OrganisationCriteria(
            albumsAny: [NamedRef(id: 'a1', name: 'Holiday 2024')],
          ),
        ),
        sort: SearchSort.durationLongest,
        thenBy: SearchSort.fileName,
        relevance: strict,
        excluded: const {'asset-1', 'asset-2'},
      );

      testWidgets('is saved with its setting, its second order and what was taken out by hand', (tester) async {
        app.albums = const {'a1': 'Holiday 2024'};
        await open(tester, withQuery: motorbikes, scope: const LibraryScope.allPartners(), ownChoice: true);
        await tapOn(tester, details);

        expect(tester.savedSearchLines('relevance'), ['Relevance: Strict, at most the 250 best matches']);
        expect(tester.savedSearchLines('order'), ['Duration, longest first', 'Then by: File name, A to Z']);
        expect(tester.savedSearchLines('excluded').first, '2 assets taken out by hand');
        expect(tester.savedSearchLines('limits'), hasLength(2));
        expect(
          tester.savedSearchLines('limits').last,
          'The order is applied to the results that qualify, and adds none.',
        );

        await saveAs(tester, 'Motorbike videos');
        final saved = host(tester).saved!;

        expect(saved.query, motorbikes);
        expect(saved.query.relevance, strict);
        expect(saved.query.thenBy, SearchSort.fileName);
        expect(saved.query.excluded, {'asset-1', 'asset-2'});
        expect(saved.libraries, const CollectionLibraries.fixed(LibraryScope.allPartners()));
        expect(saved.query.toJson().keys, ['base', 'advanced', 'sort', 'thenBy', 'relevance', 'excluded']);
      });

      testWidgets('without the order its second order goes too; the setting stays', (tester) async {
        await open(tester, withQuery: motorbikes);
        await tapOn(tester, keepOrder);
        await tapOn(tester, details);

        expect(tester.savedSearchLines('order'), ['Default: best match first']);
        expect(tester.savedSearchLines('relevance'), ['Relevance: Strict, at most the 250 best matches']);

        await saveAs(tester, 'Motorbike videos');
        final saved = host(tester).saved!;

        expect(saved.query.sort, SearchSort.automatic);
        expect(saved.query.thenBy, isNull);
        expect(saved.query.relevance, strict);
        expect(saved.query.excluded, {'asset-1', 'asset-2'});
      });

      testWidgets('a search edited from before there were settings is saved without one, as it was', (tester) async {
        final before = SkylabQuery(base: motorbikes.base, sort: SearchSort.durationLongest);
        await open(tester, withQuery: before);
        await tapOn(tester, details);

        expect(tester.savedSearchLines('relevance').first, 'Relevance: not limited (saved before relevance settings)');

        await saveAs(tester, 'As it was');
        expect(host(tester).saved!.query, before);
        expect(host(tester).saved!.query.toJson().containsKey('relevance'), isFalse);
      });
    });

    testWidgets('the default order is said for the kind of search', (tester) async {
      await open(tester);
      await tapOn(tester, details);

      expect(tester.savedSearchLines('order'), ['Default: newest first']);
      expect(tester.savedSearchLines('search'), ['File name contains “receipt”']);
      expect(tester.savedSearchLines('libraries'), ['Follows the app (now: All libraries)']);
    });

    testWidgets('albums are saved under the names they have today', (tester) async {
      app.albums = const {'a1': 'Holiday in Wales', 'a2': 'Family'};
      const criteria = AdvancedCriteria(
        organisation: OrganisationCriteria(
          albumsAny: [
            NamedRef(id: 'a1', name: 'Holiday 2024'),
            NamedRef(id: 'gone', name: 'Summer camp'),
          ],
          albumsNone: [NamedRef(id: 'a2', name: 'Relatives')],
        ),
      );
      await open(
        tester,
        withQuery: SkylabQuery(base: query.base, advanced: criteria),
      );

      expect(summary(tester, 'filters'), 'In: Summer camp (not available), Holiday in Wales · Not in: Family');
      await tapOn(tester, details);
      expect(tester.savedSearchLines('albums'), [
        'In any of these albums',
        'Summer camp (not available)',
        'Holiday in Wales',
        'In none of these albums',
        'Family',
      ]);

      await saveAs(tester, 'Albums');

      final organisation = host(tester).saved!.query.advanced.organisation;
      expect(organisation.albumsAny.map((album) => album.toJson()), [
        {'id': 'a1', 'name': 'Holiday in Wales'},
        {'id': 'gone', 'name': 'Summer camp'},
      ], reason: 'renamed to today\'s name; the one that is gone keeps the name it had, and is not dropped');
      expect(organisation.albumsNone.single.toJson(), {'id': 'a2', 'name': 'Family'});
      final stored = (await app.stored()).single.query.toJson();
      expect(stored.toString(), contains('Holiday in Wales'));
      expect(stored.toString(), isNot(contains('Holiday 2024')));
    });

    testWidgets('while the albums are not known yet, names are saved as they are and nothing is called gone', (
      tester,
    ) async {
      app.albums = null;
      const criteria = AdvancedCriteria(
        organisation: OrganisationCriteria(
          albumsAny: [NamedRef(id: 'a1', name: 'Holiday 2024')],
        ),
      );
      await open(
        tester,
        withQuery: SkylabQuery(base: query.base, advanced: criteria),
      );

      expect(summary(tester, 'filters'), 'In: Holiday 2024');
      expect(find.textContaining('not available'), findsNothing);

      await saveAs(tester, 'Albums');

      expect(host(tester).saved!.query.advanced.organisation.albumsAny.single.toJson(), {
        'id': 'a1',
        'name': 'Holiday 2024',
      });
    });
  });

  group('editing a collection', () {
    final existing = collection(
      id: 'c-1',
      name: 'Receipts',
      query: fileNameQuery('receipt'),
      cache: cacheOf(12),
      pinned: true,
      coverAssetId: 'asset-7',
    );
    final newQuery = fileNameQuery('invoice');

    testWidgets('the keyboard stays down, and "Done" on it never updates the collection', (tester) async {
      await app.seed([existing]);
      await open(tester, editing: existing, withQuery: newQuery);

      // The name is there already: the whole dialog is in view, not half of it behind a keyboard.
      expect(tester.widget<CollectionNameField>(nameField).autofocus, isFalse);
      expect(tester.testTextInput.isVisible, isFalse);

      await tester.enterText(nameField, 'Another name');
      await tester.testTextInput.receiveAction(TextInputAction.done);
      await tester.pumpAndSettle();

      expect(dialog, findsOneWidget, reason: 'Update and Save as new are two different things: neither is implied');
      expect((await app.stored()).single, existing);
    });

    testWidgets('says which collection is edited and what each button does', (tester) async {
      await app.seed([existing]);
      await open(tester, editing: existing, withQuery: newQuery);

      expect(find.text('Save changes'), findsOneWidget);
      expect(
        tester.widget<Text>(find.byKey(const Key('skylab_save_editing_note'))).data,
        'Editing “Receipts”. Update changes it. Save as new keeps it and adds another.',
      );
      expect(
        [
          for (final button in [cancel, saveAsNew, save]) (tester.widget<TextButton>(button).child! as Text).data,
        ],
        ['Cancel', 'Save as new', 'Update'],
      );
    });

    testWidgets('Update starts from its name and saves the changes to that collection', (tester) async {
      await app.seed([existing, collection(id: 'c-2', name: 'Holidays')]);
      await open(tester, editing: existing, withQuery: newQuery);

      expect(
        tester.widget<TextField>(find.descendant(of: nameField, matching: find.byType(TextField))).controller!.text,
        'Receipts',
      );

      await saveAs(tester, 'Invoices');

      final saved = host(tester).saved!;
      expect(saved.id, 'c-1');
      expect(saved.name, 'Invoices');
      expect(saved.query, newQuery);
      expect(saved.pinned, isTrue);
      expect(saved.coverAssetId, 'asset-7');
      expect(saved.createdAt, existing.createdAt);
      expect(saved.cache, isNull, reason: 'the old count belongs to the old search');
      final stored = await app.stored();
      expect(stored.map((c) => c.id), ['c-1', 'c-2'], reason: 'no second collection is made');
      expect(stored.first, saved);
    });

    testWidgets('Update without the advanced filters or the order takes them out of the collection', (tester) async {
      final rich = existing.copyWith(
        query: SkylabQuery(base: query.base, advanced: twoFilters, sort: SearchSort.fileName),
      );
      await app.seed([rich]);
      await open(tester, editing: rich, withQuery: rich.query);

      await tapOn(tester, keepFilters);
      await tapOn(tester, keepOrder);
      await tester.tap(save);
      await tester.pumpAndSettle();

      final saved = host(tester).saved!;
      expect(saved.id, 'c-1');
      expect(saved.query, query);
      expect((await app.stored()).single.query.toJson(), query.toJson());
    });

    testWidgets('Save as new leaves the edited collection untouched and makes another, under a name of its own', (
      tester,
    ) async {
      await app.seed([existing, collection(id: 'c-2', name: 'Receipts (2)')]);
      await open(tester, editing: existing, withQuery: newQuery);

      await tester.tap(saveAsNew);
      await tester.pumpAndSettle();

      expect(dialog, findsNothing);
      final saved = host(tester).saved!;
      expect(saved.id, isNot(anyOf('c-1', 'c-2')));
      expect(saved.name, 'Receipts (3)', reason: 'the name in the field was taken, and so was the first number');
      expect(saved.query, newQuery);
      expect(saved.pinned, isFalse);
      expect(saved.coverAssetId, isNull);
      expect(saved.cache, isNull);

      final stored = await app.stored();
      expect(stored.map((c) => c.id), ['c-1', 'c-2', saved.id]);
      expect(stored.first, existing, reason: 'name, search, cover, pin and last count are all as they were');
      expect(stored.last, saved);
    });

    testWidgets('Save as new keeps a name that is free', (tester) async {
      await app.seed([existing]);
      await open(tester, editing: existing, withQuery: newQuery);

      await saveAs(tester, 'Invoices', button: saveAsNew);

      final saved = host(tester).saved!;
      expect(saved.name, 'Invoices');
      expect((await app.stored()).map((c) => c.name), ['Receipts', 'Invoices']);
    });

    testWidgets('Save as new tells names apart without regard to case', (tester) async {
      await app.seed([existing]);
      await open(tester, editing: existing, withQuery: newQuery);

      await saveAs(tester, 'receipts', button: saveAsNew);

      expect(host(tester).saved!.name, 'receipts (2)');
    });

    testWidgets('Save as new saves what is ticked, like any new collection', (tester) async {
      final rich = SkylabQuery(base: newQuery.base, advanced: twoFilters, sort: SearchSort.fileName);
      await app.seed([existing]);
      await open(
        tester,
        editing: existing,
        withQuery: rich,
        scope: LibraryScope.custom(const {alexId}),
        ownChoice: true,
      );

      await tapOn(tester, keepOrder);
      await saveAs(tester, 'Invoices', button: saveAsNew);

      final saved = host(tester).saved!;
      expect(saved.query, SkylabQuery(base: newQuery.base, advanced: twoFilters));
      expect(saved.libraries, CollectionLibraries.fixed(LibraryScope.custom(const {alexId})));
      expect((await app.stored()).first, existing);
    });

    testWidgets('neither button saves a search with nothing in it', (tester) async {
      await app.seed([existing]);
      await open(tester, editing: existing, withQuery: SkylabQuery.empty());

      expect(nothingToSave, findsOneWidget);
      expect(canPress(tester, save), isFalse);
      expect(canPress(tester, saveAsNew), isFalse);
    });

    testWidgets('a collection that follows the app keeps following it, even when the app shows fewer libraries', (
      tester,
    ) async {
      await app.seed([existing]);
      await open(tester, editing: existing, withQuery: newQuery, scope: LibraryScope.custom(const {alexId}));

      expect(isTicked(tester, keepLibraries), isFalse);

      await tester.tap(save);
      await tester.pumpAndSettle();
      expect(host(tester).saved!.libraries, const CollectionLibraries.followApp());
    });

    testWidgets('a collection that follows the app becomes fixed when libraries were chosen for it', (tester) async {
      await app.seed([existing]);
      await open(
        tester,
        editing: existing,
        withQuery: newQuery,
        scope: LibraryScope.custom(const {blakeId}),
        ownChoice: true,
      );

      expect(isTicked(tester, keepLibraries), isTrue);

      await tester.tap(save);
      await tester.pumpAndSettle();
      expect(host(tester).saved!.libraries, CollectionLibraries.fixed(LibraryScope.custom(const {blakeId})));
    });

    testWidgets('a collection with fixed libraries stays fixed, with the libraries of the search', (tester) async {
      final fixedOne = existing.copyWith(libraries: CollectionLibraries.fixed(LibraryScope.custom(const {alexId})));
      await app.seed([fixedOne]);
      await open(
        tester,
        editing: fixedOne,
        withQuery: newQuery,
        scope: LibraryScope.custom(const {alexId, blakeId}),
        ownChoice: true,
      );

      expect(isTicked(tester, keepLibraries), isTrue);

      await tester.tap(save);
      await tester.pumpAndSettle();
      expect(host(tester).saved!.libraries, CollectionLibraries.fixed(LibraryScope.custom(const {alexId, blakeId})));
    });

    testWidgets('a collection that was deleted meanwhile is not brought back by Update', (tester) async {
      await open(tester, editing: existing, withQuery: newQuery);

      await tester.tap(save);
      await tester.pumpAndSettle();

      expect(find.text('This smart collection no longer exists.'), findsOneWidget);
      expect(dialog, findsOneWidget);
      expect(await app.stored(), isEmpty);

      // The search can still be kept, as a collection of its own.
      await tester.tap(saveAsNew);
      await tester.pumpAndSettle();
      expect(dialog, findsNothing);
      expect((await app.stored()).single.query, newQuery);
    });
  });

  group('the suggested handling of libraries', () {
    const all = LibraryScope.all();
    final narrowed = LibraryScope.custom(const {alexId});
    final following = collection();
    final fixedCollection = collection(libraries: const CollectionLibraries.fixed(LibraryScope.all()));

    bool startsFixed(LibraryScope scope, {required bool own, SmartCollection? editing}) =>
        saveSearchStartsFixed(searchScope: scope, searchScopeIsOwnChoice: own, editing: editing);

    test('for a new collection: fixed when the search chose its libraries or was narrowed', () {
      expect(startsFixed(all, own: false), isFalse);
      expect(startsFixed(all, own: true), isTrue);
      expect(startsFixed(narrowed, own: false), isTrue);
      expect(startsFixed(narrowed, own: true), isTrue);
    });

    test('for a collection that follows the app: fixed only when libraries were chosen for it', () {
      expect(startsFixed(all, own: false, editing: following), isFalse);
      expect(startsFixed(narrowed, own: false, editing: following), isFalse);
      expect(startsFixed(all, own: true, editing: following), isTrue);
      expect(startsFixed(narrowed, own: true, editing: following), isTrue);
    });

    test('for a collection with fixed libraries: as for a new one', () {
      expect(startsFixed(all, own: true, editing: fixedCollection), isTrue);
      expect(startsFixed(narrowed, own: true, editing: fixedCollection), isTrue);
      expect(startsFixed(narrowed, own: false, editing: fixedCollection), isTrue);
      expect(startsFixed(all, own: false, editing: fixedCollection), isFalse);
    });
  });
}
