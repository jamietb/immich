// What the fork puts under the filter chips of the search screen: the active
// filters, what there is to say about the results, and saving the search.

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/data/store.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/person.model.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/presentation/pages/search/paginated_search.provider.dart';
import 'package:immich_mobile/skylab/collections/pages/smart_collection.page.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/search.providers.dart';
import 'package:immich_mobile/skylab/search/search_executor.dart';
import 'package:immich_mobile/skylab/search/search_session.provider.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/skylab/search/widgets/advanced_filter_sheet.dart';
import 'package:immich_mobile/skylab/search/widgets/search_page_extras.dart';
import 'package:mocktail/mocktail.dart';

import '../../unit/presentation/presentation_context.dart';
import '../collections/helpers.dart';
import '../collections/widget_helpers.dart';

const holiday = NamedRef(id: 'a1', name: 'Holiday 2024');
const camp = NamedRef(id: 'gone-1', name: 'Summer camp');
const drafts = NamedRef(id: 'gone-2', name: 'Drafts');

AdvancedCriteria inAlbums(List<NamedRef> included, {List<NamedRef> excluded = const []}) => AdvancedCriteria(
  organisation: OrganisationCriteria(albumsAny: included, albumsNone: excluded),
);

void main() {
  late PresentationContext context;
  late CollectionsApp app;

  setUp(() async {
    context = await PresentationContext.create();
    app = CollectionsApp(context)..albums = const {'a1': 'Holiday in Wales'};
    registerFallbackValue(AssetVisibility.timeline);
    when(
      () => context.repository.remoteAsset.repo.watchDeletedAssetIds(any(), any()),
    ).thenAnswer((_) => Stream.value(const <String>{}));
  });

  tearDown(() async => context.dispose());

  final byName = emptySearchFilter().copyWith(filename: 'beach');
  final smart = emptySearchFilter().copyWith(context: 'a dog on a beach');

  Finder note(String id) => find.byKey(Key('skylab_search_note_$id'));
  String noteText(WidgetTester tester, String id) => tester.widget<Text>(note(id)).data!;
  final saveButton = find.byKey(const Key('skylab_search_save'));
  final dialog = find.byKey(const Key('skylab_collection_save_dialog'));
  final nameField = find.byKey(const Key('skylab_collection_name_field'));

  SearchScreenExtras extras(WidgetTester tester) => tester.container.read(skylabSearchExtrasProvider);

  /// The bar under the filter chips, for a search screen whose own filter is [filter].
  Future<void> pumpBar(WidgetTester tester, SearchFilter filter) => app.pump(
    tester,
    CustomScrollView(slivers: [SearchExtrasBar(filter: filter)]),
    extra: [
      // What the advanced filter sheet reads besides the albums.
      skylabSearchFacetsProvider.overrideWith((ref) => const SearchFacets()),
      Store.people.all().overrideWith((ref) => Stream.value(const <Person>[])),
    ],
  );

  /// Runs the search of the screen: [filter] with the advanced filters and the order that are set.
  Future<void> search(
    WidgetTester tester,
    SearchFilter filter, {
    AdvancedCriteria criteria = AdvancedCriteria.none,
    SearchSort sort = SearchSort.automatic,
  }) async {
    tester.container.read(skylabSearchExtrasProvider.notifier).set(criteria: criteria, sort: sort);
    await tester.container.read(paginatedSearchProvider.notifier).search(filter);
    await tester.pumpAndSettle();
  }

  /// What the search engine answers for a search that the server had a part in.
  SearchBatch serverBatch(
    List<RemoteAsset> assets, {
    ScopedSearchStop stop = ScopedSearchStop.exhausted,
    Set<String> unavailable = const {},
    int notCovered = 0,
    Set<String> uncovered = const {},
    bool whole = false,
  }) => SearchBatch(
    assets: assets,
    next: stop == ScopedSearchStop.exhausted ? null : const SearchCursor(SearchPlanKind.server, 5),
    kind: SearchPlanKind.server,
    stop: stop,
    scanned: 2000,
    restricted: true,
    uncoveredOwnerIds: uncovered,
    unavailableAlbumIds: unavailable,
    albumAssetsNotCovered: notCovered,
    whole: whole,
  );

  /// Lets a toast run its time, so that no timer is left behind.
  Future<void> letToastPass(WidgetTester tester) async {
    await tester.pump(const Duration(seconds: 6));
    await tester.pumpAndSettle();
  }

  group('what it says about the results', () {
    testWidgets('nothing while there is no search, and no Save button', (tester) async {
      await pumpBar(tester, emptySearchFilter());

      expect(saveButton, findsNothing);
      expect(find.byType(InputChip), findsNothing);
      expect(app.executor.calls, isEmpty);
    });

    testWidgets('the exact number of results, when the device counted them', (tester) async {
      app.executor.answer = (_) => completeBatch(remoteAssets(3));
      await pumpBar(tester, byName);
      await search(
        tester,
        byName,
        criteria: const AdvancedCriteria(media: MediaCriteria(kinds: {MediaKind.video})),
      );

      expect(noteText(tester, 'total'), '3 results');
      for (final other in ['sorted', 'sort_unavailable', 'uncovered', 'album_unavailable', 'album_members']) {
        expect(note(other), findsNothing, reason: other);
      }
      expect(saveButton, findsOneWidget);
    });

    testWidgets('a smart search in another order that stopped at its limit: sorted among what was found, until all '
        'of it was', (tester) async {
      app.executor.answer = (call) => call.cursor == null
          ? serverBatch(remoteAssets(2), stop: ScopedSearchStop.budget, whole: true)
          : serverBatch(remoteAssets(1, prefix: 'more'), whole: true);
      await pumpBar(tester, smart);
      await search(tester, smart, sort: SearchSort.takenOldest);

      expect(noteText(tester, 'sorted'), 'Sorted among what has been found so far, not among everything.');
      expect(note('total'), findsNothing, reason: 'the number of matches is not known');

      // The list reaching its end does not go on with a search that was put in order.
      await tester.container.read(paginatedSearchProvider.notifier).search(smart);
      await tester.pumpAndSettle();
      expect(app.executor.calls, hasLength(1));
      expect(note('sorted'), findsOneWidget);

      await tester.container.read(paginatedSearchProvider.notifier).search(smart, asked: true);
      await tester.pumpAndSettle();

      expect(app.executor.calls, hasLength(2));
      expect(note('sorted'), findsNothing, reason: 'everything was looked at: the order is that of everything');
    });

    testWidgets('a smart search in another order says how many best matches the order covers', (tester) async {
      app.executor.answer = (call) => call.cursor == null
          ? serverBatch(remoteAssets(3), stop: ScopedSearchStop.enough, whole: true)
          : serverBatch(remoteAssets(2, prefix: 'more'), whole: true);
      await pumpBar(tester, smart);
      await search(tester, smart, sort: SearchSort.durationLongest);

      expect(noteText(tester, 'sorted'), 'Sorted among the 3 best matches, not among everything.');
      expect(tester.container.read(paginatedSearchProvider).skylab.isBestMatchesOnly, isTrue);

      await tester.container.read(paginatedSearchProvider.notifier).search(smart, asked: true);
      await tester.pumpAndSettle();

      expect(note('sorted'), findsNothing, reason: 'the server had no more: these are all, in order');
      expect(tester.container.read(paginatedSearchProvider).assets, hasLength(5));
    });

    testWidgets('an order whose values could not be read is said, but only when there are results to be out of order', (
      tester,
    ) async {
      // A server answer without the values the database was to add.
      app.executor.answer = (_) => serverBatch(remoteAssets(2));
      await pumpBar(tester, smart);
      await search(tester, smart, sort: SearchSort.fileSizeLargest);
      expect(tester.container.read(paginatedSearchProvider).skylab.sortUnavailable, isTrue);
      expect(
        noteText(tester, 'sort_unavailable'),
        'The values to sort by could not be read, so results are shown best match first.',
      );

      app.executor.answer = (_) => serverBatch(const []);
      tester.container.read(paginatedSearchProvider.notifier).clear();
      await search(tester, smart, sort: SearchSort.fileSizeLargest);
      expect(note('sort_unavailable'), findsNothing);
    });

    testWidgets('libraries the server left out are named', (tester) async {
      app.executor.answer = (_) => serverBatch(remoteAssets(2), uncovered: const {caseyId});
      await pumpBar(tester, smart);
      await search(tester, smart);

      expect(noteText(tester, 'uncovered'), startsWith('Not included: Casey Hidden.'));
    });

    testWidgets('an album that is gone is named, and the note leads to the advanced filters', (tester) async {
      app.executor.answer = (_) => completeBatch(remoteAssets(2)).withAlbums(unavailable: const {'gone-1'});
      await pumpBar(tester, byName);
      await search(tester, byName, criteria: inAlbums(const [holiday, camp]));

      expect(
        noteText(tester, 'album_unavailable'),
        'Album not available: Summer camp. Deleted, or no longer shared with this account. '
        'Nothing is searched in its place.',
      );
      expect(noteText(tester, 'total'), '2 results', reason: 'the other album is still searched');

      await tester.tap(find.byKey(const Key('skylab_search_note_album_unavailable_action')));
      await tester.pumpAndSettle();

      // The sheet opens on the filters of the search, with the album marked and removable.
      expect(find.byType(AdvancedFilterSheet), findsOneWidget);
      expect(find.byKey(const Key('skylab_adv_selected_gone_albumsAny_gone-1')), findsOneWidget);
      final remove = find.byTooltip('Remove Summer camp (not available)');
      await tester.ensureVisible(remove);
      await tester.pumpAndSettle();
      await tester.tap(remove);
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('skylab_adv_apply')));
      await tester.pumpAndSettle();

      expect(find.byType(AdvancedFilterSheet), findsNothing);
      expect(extras(tester).criteria.organisation.albumsAny.map((album) => album.id), ['a1']);
    });

    testWidgets('several albums that are gone are all named, excluded ones too', (tester) async {
      app.executor.answer = (_) => completeBatch(remoteAssets(1)).withAlbums(unavailable: const {'gone-1', 'gone-2'});
      await pumpBar(tester, byName);
      await search(tester, byName, criteria: inAlbums(const [holiday, camp], excluded: const [drafts]));

      expect(
        noteText(tester, 'album_unavailable'),
        'Albums not available: Drafts, Summer camp. Deleted, or no longer shared with this account. '
        'Nothing is searched in their place.',
      );
    });

    testWidgets('items of album members who are not partners are counted', (tester) async {
      app.executor.answer = (_) => serverBatch(remoteAssets(2), notCovered: 12);
      await pumpBar(tester, smart);
      await search(tester, smart, criteria: inAlbums(const [holiday]));

      expect(
        noteText(tester, 'album_members'),
        '12 items in this album were not searched. Smart search only covers your library and the partners shown in your timeline.',
      );
    });

    testWidgets('one such item is worded as one, and several albums as "these albums"', (tester) async {
      app.executor.answer = (_) => serverBatch(remoteAssets(2), notCovered: 1);
      await pumpBar(tester, smart);
      await search(tester, smart, criteria: inAlbums(const [holiday]));
      expect(
        noteText(tester, 'album_members'),
        '1 item in this album was not searched. Smart search only covers your library and the partners shown in your timeline.',
      );

      tester.container.read(paginatedSearchProvider.notifier).clear();
      await search(
        tester,
        smart,
        criteria: inAlbums(const [holiday, NamedRef(id: 'a2', name: 'Family')]),
      );
      expect(
        noteText(tester, 'album_members'),
        '1 item in these albums was not searched. Smart search only covers your library and the partners shown in your timeline.',
      );
    });
  });

  group('the active filters', () {
    String chipLabel(WidgetTester tester, String chip) =>
        tester.widget<Text>(find.descendant(of: find.byKey(Key(chip)), matching: find.byType(Text))).data!;

    testWidgets('name albums as they are called today and mark one that is gone', (tester) async {
      await pumpBar(tester, byName);
      await search(tester, byName, criteria: inAlbums(const [holiday, camp], excluded: const [drafts]));

      expect(chipLabel(tester, 'skylab_adv_chip_albumsAny'), 'In: Summer camp (not available), Holiday in Wales');
      expect(chipLabel(tester, 'skylab_adv_chip_albumsNone'), 'Not in: Drafts (not available)');

      app.setAlbums(const {'a1': 'Holiday in Wales', 'gone-1': 'Summer camp 2025'});
      await tester.pumpAndSettle();

      expect(chipLabel(tester, 'skylab_adv_chip_albumsAny'), 'In: Holiday in Wales, Summer camp 2025');
    });

    testWidgets('show the saved names, unmarked, while the albums are not known yet', (tester) async {
      app.albums = null;
      await pumpBar(tester, byName);
      await search(tester, byName, criteria: inAlbums(const [holiday, camp]));

      expect(chipLabel(tester, 'skylab_adv_chip_albumsAny'), 'In: Holiday 2024, Summer camp');
    });

    testWidgets('the order is a chip in the words of the filter sheet, for every order', (tester) async {
      await pumpBar(tester, byName);
      for (final (sort, words) in [
        (SearchSort.durationLongest, 'Duration, longest first'),
        (SearchSort.uploadedOldest, 'Date uploaded, oldest first'),
        (SearchSort.fileNameDescending, 'File name, Z to A'),
      ]) {
        tester.container.read(skylabSearchExtrasProvider.notifier).setSort(sort);
        await tester.pumpAndSettle();
        expect(chipLabel(tester, 'skylab_adv_chip_sort'), words);
      }

      await tester.tap(find.byTooltip('Back to the default order'));
      await tester.pumpAndSettle();
      expect(extras(tester).sort, SearchSort.automatic);
    });
  });

  group('saving', () {
    const videos = AdvancedCriteria(media: MediaCriteria(kinds: {MediaKind.video}));

    Finder openPage(String id) =>
        find.byWidgetPredicate((widget) => widget is SmartCollectionPage && widget.collectionId == id);

    testWidgets('a new search is saved with everything it consists of, and the search screen stays', (tester) async {
      await pumpBar(tester, byName);
      await search(tester, byName, criteria: videos, sort: SearchSort.durationLongest);
      expect(find.descendant(of: saveButton, matching: find.text('Save search')), findsOneWidget);

      await tester.tap(saveButton);
      await tester.pumpAndSettle();
      expect(dialog, findsOneWidget);
      expect(find.byKey(const Key('skylab_collection_save_as_new')), findsNothing);
      await tester.enterText(nameField, 'Beach videos');
      await tester.tap(find.byKey(const Key('skylab_collection_save')));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 500));

      final saved = (await app.stored()).single;
      expect(saved.name, 'Beach videos');
      expect(saved.query, SkylabQuery(base: byName, advanced: videos, sort: SearchSort.durationLongest));
      expect(saved.libraries, const CollectionLibraries.followApp());
      expect(find.text('Saved as smart collection: Beach videos'), findsOneWidget);
      expect(find.byType(SmartCollectionPage), findsNothing);
      expect(extras(tester).criteria, videos, reason: 'the search stays on screen');
      await letToastPass(tester);
    });

    testWidgets('while a collection is edited, Update changes it, ends the editing and opens it', (tester) async {
      final existing = collection(id: 'c-1', name: 'Receipts');
      await app.seed([existing]);
      await pumpBar(tester, byName);
      tester.container
          .read(skylabSearchExtrasProvider.notifier)
          .edit(
            collectionId: 'c-1',
            query: SkylabQuery(base: emptySearchFilter(), advanced: videos, sort: SearchSort.automatic),
          );
      await tester.pumpAndSettle();
      expect(tester.widget<Text>(find.byKey(const Key('skylab_search_editing'))).data, 'Editing: Receipts');
      expect(find.descendant(of: saveButton, matching: find.text('Save changes')), findsOneWidget);

      await tester.tap(saveButton);
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('skylab_collection_save')));
      await tester.pumpAndSettle();

      final stored = await app.stored();
      expect(stored.map((collection) => collection.id), ['c-1']);
      expect(stored.single.query, SkylabQuery(base: byName, advanced: videos));
      expect(extras(tester).editingCollectionId, isNull);
      expect(openPage('c-1'), findsOneWidget);
    });

    testWidgets('while a collection is edited, Save as new leaves it alone, ends the editing and opens the new one', (
      tester,
    ) async {
      final existing = collection(id: 'c-1', name: 'Receipts', cache: cacheOf(12));
      await app.seed([existing]);
      await pumpBar(tester, byName);
      tester.container
          .read(skylabSearchExtrasProvider.notifier)
          .edit(
            collectionId: 'c-1',
            query: SkylabQuery(base: emptySearchFilter(), advanced: videos, sort: SearchSort.durationLongest),
          );
      await tester.pumpAndSettle();

      await tester.tap(saveButton);
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('skylab_collection_save_as_new')));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 500));
      await tester.pump(const Duration(milliseconds: 500));

      final stored = await app.stored();
      expect(stored, hasLength(2));
      expect(stored.first.definition, existing.definition, reason: 'the edited collection keeps its search');
      expect(stored.first.name, 'Receipts');
      final made = stored.last;
      expect(made.id, isNot('c-1'));
      expect(made.name, 'Receipts (2)');
      expect(made.query, SkylabQuery(base: byName, advanced: videos, sort: SearchSort.durationLongest));
      expect(extras(tester).editingCollectionId, isNull, reason: 'the editing is over');
      expect(find.byKey(const Key('skylab_search_editing')), findsNothing);
      expect(openPage(made.id), findsOneWidget, reason: 'the new collection is what the user sees next');
      expect(openPage('c-1'), findsNothing);
      expect(find.text('Saved as smart collection: Receipts (2)'), findsOneWidget);
      await letToastPass(tester);
    });

    testWidgets('cancelling the dialog keeps the editing going', (tester) async {
      await app.seed([collection(id: 'c-1', name: 'Receipts')]);
      await pumpBar(tester, byName);
      tester.container
          .read(skylabSearchExtrasProvider.notifier)
          .edit(
            collectionId: 'c-1',
            query: SkylabQuery(base: emptySearchFilter(), advanced: videos, sort: SearchSort.automatic),
          );
      await tester.pumpAndSettle();

      await tester.tap(saveButton);
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('skylab_collection_save_cancel')));
      await tester.pumpAndSettle();

      expect(extras(tester).editingCollectionId, 'c-1');
      expect(find.byType(SmartCollectionPage), findsNothing);
      expect(app.store.writes, 0);
    });
  });
}

extension on SearchBatch {
  /// This answer of the device, with what it found out about the albums of the search.
  SearchBatch withAlbums({Set<String> unavailable = const {}}) => SearchBatch(
    assets: assets,
    next: next,
    kind: kind,
    stop: stop,
    total: total,
    restricted: true,
    unavailableAlbumIds: unavailable,
  );
}
