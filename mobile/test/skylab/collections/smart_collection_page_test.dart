import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/presentation/widgets/images/thumbnail_tile.widget.dart';
import 'package:immich_mobile/presentation/widgets/timeline/timeline.widget.dart';
import 'package:immich_mobile/skylab/collections/pages/smart_collection.page.dart';
import 'package:immich_mobile/skylab/collections/pages/smart_collections.page.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collections.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/partner_search/widgets/library_scope_picker.dart';
import 'package:immich_mobile/skylab/relevance/ranked_search.service.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/search_executor.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:mocktail/mocktail.dart';

import '../../unit/presentation/presentation_context.dart';
import 'helpers.dart';
import 'widget_helpers.dart';

void main() {
  late PresentationContext context;
  late CollectionsApp app;

  setUp(() async {
    context = await PresentationContext.create();
    app = CollectionsApp(context);
  });

  tearDown(() async => context.dispose());

  final receipts = collection(id: 'c-1', name: 'Receipts', cache: cacheOf(128));

  final menu = find.byKey(const Key('skylab_collection_menu'));
  final grid = find.byKey(const Key('skylab_collection_grid'));
  final noResults = find.byKey(const Key('skylab_collection_no_results'));
  final busy = find.byKey(const Key('skylab_collection_busy'));
  final status = find.byKey(const Key('skylab_collection_status'));
  final emptyAction = find.byKey(const Key('skylab_collection_empty_action'));

  String textOf(WidgetTester tester, String key) => tester.widget<Text>(find.byKey(Key(key))).data!;

  /// Lets the search and what follows from it run their course: long enough for
  /// a page to slide in or out, and bounded, because a progress indicator never
  /// settles. Nothing may go wrong on the way.
  Future<void> settle(WidgetTester tester) async {
    for (var i = 0; i < 16; i++) {
      await tester.pump(const Duration(milliseconds: 50));
    }
    expect(tester.takeException(), isNull);
  }

  Future<void> pumpPage(WidgetTester tester, {String id = 'c-1', ThemeData? theme, double textScale = 1}) async {
    await app.pump(
      tester,
      SmartCollectionPage(collectionId: id),
      isPage: true,
      settle: false,
      theme: theme,
      textScale: textScale,
    );
    await settle(tester);
  }

  Future<void> choose(WidgetTester tester, String action) async {
    await tester.tap(menu);
    await settle(tester);
    await tester.tap(find.byKey(Key('skylab_collection_action_$action')));
    await settle(tester);
  }

  group('opening', () {
    testWidgets('shows what is already known at once, then the results', (tester) async {
      await app.seed([receipts]);
      app.executor
        ..gate = Completer<void>()
        ..answer = (_) => completeBatch(remoteAssets(3));

      await pumpPage(tester);

      // Known before any result: name, conditions, libraries, the count and time of the last refresh.
      expect(find.descendant(of: find.byType(AppBar), matching: find.text('Receipts')), findsOneWidget);
      expect(textOf(tester, 'skylab_collection_criteria'), 'File name contains “receipt”');
      expect(textOf(tester, 'skylab_collection_libraries'), 'Follows app setting (now: All libraries)');
      expect(textOf(tester, 'skylab_collection_count'), startsWith('128 items · Updated '));
      expect(busy, findsOneWidget);
      expect(grid, findsNothing);
      expect(app.executor.calls, hasLength(1), reason: 'opening runs the search');
      expect(app.executor.calls.single.query, receipts.query);

      app.executor.gate!.complete();
      await settle(tester);

      expect(grid, findsOneWidget);
      expect(find.byType(ThumbnailTile), findsNWidgets(3));
      expect(textOf(tester, 'skylab_collection_count'), startsWith('3 items · Updated '));
      expect(busy, findsNothing);
      expect(status, findsNothing);
      expect(find.text('End of results'), findsOneWidget);
      expect((await app.stored()).single.cache!.count, 3, reason: 'the list will show the new count');
      expect((await app.stored()).single.cache!.previewAssetIds, ['asset-1', 'asset-2', 'asset-3']);
    });

    testWidgets('lists every condition of the search, then the order', (tester) async {
      await app.seed([
        collection(
          id: 'c-1',
          name: 'Paper',
          query: SkylabQuery(
            base: emptySearchFilter().copyWith(
              context: 'paper on a desk',
              display: const SearchDisplayFilters(isNotInAlbum: true, isArchive: false, isFavorite: true),
            ),
            advanced: richQuery().advanced,
            sort: SearchSort.takenOldest,
          ),
        ),
      ]);
      await pumpPage(tester);

      final header = find.byKey(const Key('skylab_collection_header'));
      Finder line(String text) => find.descendant(of: header, matching: find.textContaining(text));
      expect(line('Smart search: “paper on a desk”'), findsOneWidget);
      expect(line('Favourites'), findsOneWidget);
      expect(line('Not in any album'), findsOneWidget);
      expect(line('Order: '), findsOneWidget);
      // The advanced conditions follow the filters of the search screen, in the words of the filter sheet.
      final lines = [
        for (final text in tester.widgetList<Text>(find.descendant(of: header, matching: find.byType(Text))))
          text.data!,
      ];
      expect(lines.indexWhere((l) => l.startsWith('Smart search')), 0);
      expect(lines.indexWhere((l) => l.startsWith('Order: ')), greaterThan(lines.indexOf('Not in any album') + 1));
    });

    testWidgets('a collection that no longer exists says so', (tester) async {
      await pumpPage(tester, id: 'gone');

      expect(find.byKey(const Key('skylab_collection_missing')), findsOneWidget);
      expect(find.text('This smart collection no longer exists.'), findsOneWidget);
      expect(app.executor.calls, isEmpty);
    });

    testWidgets('a collection without conditions asks for some instead of showing everything', (tester) async {
      await app.seed([collection(id: 'c-1', name: 'New one', query: SkylabQuery.empty())]);
      await pumpPage(tester);

      expect(app.executor.calls, isEmpty);
      expect(textOf(tester, 'skylab_collection_criteria'), 'No conditions yet');
      expect(textOf(tester, 'skylab_collection_empty_message'), contains('has no conditions yet'));

      await tester.tap(emptyAction);
      await settle(tester);
      expect(app.edited.single.id, 'c-1');
    });

    testWidgets('nothing found is said plainly', (tester) async {
      await app.seed([receipts]);
      await pumpPage(tester);

      expect(noResults, findsOneWidget);
      expect(textOf(tester, 'skylab_collection_empty_message'), 'Nothing matches this search at the moment.');
      expect(emptyAction, findsNothing);
      expect(textOf(tester, 'skylab_collection_count'), startsWith('0 items · Updated '));
      expect(status, findsNothing);
    });

    testWidgets('lays out in dark mode at the largest text size without overflow', (tester) async {
      await app.seed([
        collection(
          id: 'c-1',
          name: 'A rather long name for a smart collection of receipts and invoices',
          query: richQuery(),
          libraries: CollectionLibraries.fixed(LibraryScope.custom(const {alexId, blakeId})),
          cache: cacheOf(128),
        ),
      ]);
      app.executor.answer = (_) => partialBatch(const [], uncovered: {caseyId});

      await app.pump(
        tester,
        const SmartCollectionPage(collectionId: 'c-1'),
        isPage: true,
        settle: false,
        theme: ThemeData.dark(useMaterial3: true),
        textScale: 2.5,
      );
      for (var i = 0; i < 6; i++) {
        await tester.pump(const Duration(milliseconds: 50));
      }

      expect(tester.takeException(), isNull);
      expect(find.byKey(const Key('skylab_collection_header')), findsOneWidget);
    });
  });

  group('a run that needs explaining', () {
    testWidgets('partial: says so, counts "at least", and continues only when asked', (tester) async {
      await app.seed([receipts]);
      app.executor.answer = (call) => call.cursor == null
          ? partialBatch(remoteAssets(2), scanned: 2000)
          : lastServerBatch(remoteAssets(3, prefix: 'more'));

      await pumpPage(tester);

      expect(
        tester.widget<Text>(status).data,
        contains('Not everything has been checked yet: 2,000 results have been looked at so far'),
      );
      expect(textOf(tester, 'skylab_collection_count'), startsWith('at least 2 items · Updated '));
      expect(find.byType(ThumbnailTile), findsNWidgets(2));
      expect(find.byKey(const Key('skylab_search_incomplete')), findsOneWidget);
      expect((await app.stored()).single.cache!.countIsExact, isFalse);

      // Scrolling to the end does not go on by itself.
      await tester.drag(grid, const Offset(0, -300));
      await settle(tester);
      expect(app.executor.calls, hasLength(1));

      await tester.tap(find.byKey(const Key('skylab_search_status_action')));
      await settle(tester);

      expect(app.executor.calls, hasLength(2));
      expect(app.executor.calls.last.cursor, const SearchCursor(SearchPlanKind.server, 5));
      expect(find.byType(ThumbnailTile), findsNWidgets(5));
      expect(status, findsNothing);
      expect(textOf(tester, 'skylab_collection_count'), startsWith('5 items · Updated '));
      expect((await app.stored()).single.cache!.count, 5);
      expect((await app.stored()).single.cache!.countIsExact, isTrue);
    });

    testWidgets('partial with nothing found yet offers to keep searching', (tester) async {
      await app.seed([receipts]);
      app.executor.answer = (call) =>
          call.cursor == null ? partialBatch(const []) : lastServerBatch(remoteAssets(1, prefix: 'late'));

      await pumpPage(tester);

      expect(textOf(tester, 'skylab_collection_empty_message'), contains('not everything has been checked'));
      expect(textOf(tester, 'skylab_collection_count'), startsWith('Updated '), reason: 'no number is made up');
      expect(find.descendant(of: emptyAction, matching: find.text('Keep searching')), findsOneWidget);

      await tester.tap(emptyAction);
      await settle(tester);

      expect(app.executor.calls.last.cursor, isNotNull);
      expect(find.byType(ThumbnailTile), findsOneWidget);
    });

    testWidgets('failed: says so, keeps the last known count, and can be tried again', (tester) async {
      await app.seed([receipts]);
      app.executor.answer = (_) => failedBatch();

      await pumpPage(tester);

      expect(tester.widget<Text>(status).data, contains('could not be refreshed'));
      expect(textOf(tester, 'skylab_collection_empty_message'), contains('could not be refreshed'));
      expect(
        textOf(tester, 'skylab_collection_count'),
        startsWith('128 items · Updated '),
        reason: 'from the last success',
      );
      expect(find.descendant(of: emptyAction, matching: find.text('Retry')), findsOneWidget);
      expect((await app.stored()).single.cache, cacheOf(128), reason: 'a failure records nothing');

      app.executor.answer = (_) => completeBatch(remoteAssets(4));
      await tester.tap(emptyAction);
      await settle(tester);

      expect(app.executor.calls, hasLength(2));
      expect(app.executor.calls.last.cursor, isNull, reason: 'a run that never started is started afresh');
      expect(find.byType(ThumbnailTile), findsNWidgets(4));
      expect(status, findsNothing);
      expect((await app.stored()).single.cache!.count, 4);
    });

    testWidgets('a library that could not be covered is named', (tester) async {
      await app.seed([receipts]);
      app.executor.answer = (_) => SearchBatch(
        assets: remoteAssets(2),
        next: null,
        kind: SearchPlanKind.server,
        stop: ScopedSearchStop.exhausted,
        restricted: true,
        uncoveredOwnerIds: const {caseyId},
      );

      await pumpPage(tester);

      expect(tester.widget<Text>(status).data, startsWith('Not covered by this search: Casey Hidden.'));
      expect(find.byType(ThumbnailTile), findsNWidgets(2));
    });

    testWidgets('fixed libraries that are all gone: nothing is searched and libraries can be chosen', (tester) async {
      await app.seed([
        collection(
          id: 'c-1',
          name: 'From a former partner',
          libraries: CollectionLibraries.fixed(LibraryScope.custom(const {'00000000-0000-4000-8000-0000000000f1'})),
          cache: cacheOf(9),
        ),
      ]);

      await pumpPage(tester);

      expect(app.executor.calls, isEmpty, reason: 'no other library is searched instead');
      expect(tester.widget<Text>(status).data, contains('Nothing else was searched instead'));
      expect(textOf(tester, 'skylab_collection_libraries'), 'Always these libraries: 1 library');
      expect(find.descendant(of: emptyAction, matching: find.text('Libraries')), findsOneWidget);

      await tester.tap(emptyAction);
      await settle(tester);
      expect(app.libraryRequests.single.followsApp, isFalse);
    });

    testWidgets('following an app setting with no partner library says so', (tester) async {
      await app.scopeStore.write(app.accountKey, const LibraryPreferences(global: LibraryScope.allPartners()));
      app.partners = LibraryDirectory(ownUserId: app.ownUserId, partners: const []);
      await app.seed([receipts]);

      await pumpPage(tester);

      expect(app.executor.calls, isEmpty);
      expect(tester.widget<Text>(status).data, contains('No partner library is shown in your timeline'));
      expect(textOf(tester, 'skylab_collection_libraries'), 'Follows app setting (now: All partner libraries)');
    });
  });

  group('albums and order', () {
    const holiday = NamedRef(id: 'a1', name: 'Holiday 2024');
    const camp = NamedRef(id: 'gone-1', name: 'Summer camp');
    const drafts = NamedRef(id: 'gone-2', name: 'Drafts');

    SmartCollection inAlbums(
      List<NamedRef> included, {
      List<NamedRef> excluded = const [],
      String? smartText,
      SearchSort sort = SearchSort.automatic,
    }) => collection(
      id: 'c-1',
      name: 'From albums',
      query: SkylabQuery(
        base: smartText == null ? emptySearchFilter() : emptySearchFilter().copyWith(context: smartText),
        advanced: AdvancedCriteria(
          organisation: OrganisationCriteria(albumsAny: included, albumsNone: excluded),
        ),
        sort: sort,
      ),
    );

    /// What the search engine answers for a search limited to albums.
    SearchBatch albumBatch(
      List<RemoteAsset> assets, {
      Set<String> unavailable = const {},
      int notCovered = 0,
      SearchPlanKind kind = SearchPlanKind.local,
      ScopedSearchStop stop = ScopedSearchStop.exhausted,
      Map<String, num>? sortValues,
      bool whole = false,
    }) => SearchBatch(
      assets: assets,
      next: stop == ScopedSearchStop.exhausted ? null : const SearchCursor(SearchPlanKind.server, 5),
      kind: kind,
      stop: stop,
      total: kind == SearchPlanKind.local ? assets.length : null,
      scanned: kind == SearchPlanKind.server ? 2000 : 0,
      restricted: true,
      unavailableAlbumIds: unavailable,
      albumAssetsNotCovered: notCovered,
      sortValues: sortValues,
      whole: whole,
    );

    final albumNote = find.byKey(const Key('skylab_search_note_album_unavailable'));
    final albumNoteAction = find.byKey(const Key('skylab_search_note_album_unavailable_action'));
    final membersNote = find.byKey(const Key('skylab_search_note_album_members'));
    final sortedNote = find.byKey(const Key('skylab_search_note_sorted'));
    final albumGone = find.byKey(const Key('skylab_search_album_gone'));

    testWidgets('the header names albums as they are called today', (tester) async {
      app.albums = const {'a1': 'Holiday in Wales'};
      await app.seed([
        inAlbums(const [holiday]),
      ]);
      app.executor.answer = (_) => albumBatch(remoteAssets(2));

      await pumpPage(tester);

      expect(textOf(tester, 'skylab_collection_criteria'), 'In: Holiday in Wales');
      expect(albumNote, findsNothing);
      expect(membersNote, findsNothing);
      expect(sortedNote, findsNothing);
    });

    testWidgets('an album that is gone is named in a note, with the way to change the search', (tester) async {
      app.albums = const {'a1': 'Holiday in Wales'};
      final saved = inAlbums(const [holiday, camp]);
      await app.seed([saved]);
      app.executor.answer = (_) => albumBatch(remoteAssets(2), unavailable: const {'gone-1'});

      await pumpPage(tester);

      expect(
        tester.widget<Text>(albumNote).data,
        'Album not available: Summer camp. Deleted, or no longer shared with this account. '
        'Nothing is searched in its place.',
      );
      expect(textOf(tester, 'skylab_collection_criteria'), 'In: Summer camp (not available), Holiday in Wales');
      expect(find.byType(ThumbnailTile), findsNWidgets(2), reason: 'what the other album holds is still shown');
      expect(albumGone, findsNothing);
      expect(find.descendant(of: albumNoteAction, matching: find.text('Edit search')), findsOneWidget);

      await tester.tap(albumNoteAction);
      await settle(tester);

      expect(app.edited.map((edited) => edited.definition), [saved.definition]);
    });

    testWidgets('several albums that are gone are all named, excluded ones too', (tester) async {
      await app.seed([
        inAlbums(const [holiday, camp], excluded: const [drafts]),
      ]);
      app.executor.answer = (_) => albumBatch(remoteAssets(1), unavailable: const {'gone-1', 'gone-2'});

      await pumpPage(tester);

      expect(
        tester.widget<Text>(albumNote).data,
        'Albums not available: Drafts, Summer camp. Deleted, or no longer shared with this account. '
        'Nothing is searched in their place.',
      );
    });

    testWidgets('when every album the search is limited to is gone, the page says that, not "nothing matches"', (
      tester,
    ) async {
      app.albums = const {'a1': 'Holiday in Wales'};
      final saved = inAlbums(const [camp], excluded: const [holiday]);
      await app.seed([saved]);
      app.executor.answer = (_) => albumBatch(const [], unavailable: const {'gone-1'});

      await pumpPage(tester);

      expect(albumGone, findsOneWidget);
      expect(
        textOf(tester, 'skylab_collection_empty_message'),
        'The album this search is limited to is not available: Summer camp. '
        'Deleted, or no longer shared with this account. Nothing was searched in its place.',
      );
      expect(find.text('Nothing matches this search at the moment.'), findsNothing);
      expect(albumNote, findsOneWidget, reason: 'the note above the results says it as well');
      expect(find.descendant(of: emptyAction, matching: find.text('Edit search')), findsOneWidget);

      await tester.tap(emptyAction);
      await settle(tester);

      expect(app.edited.map((edited) => edited.definition), [saved.definition]);
    });

    testWidgets('several albums, all gone', (tester) async {
      await app.seed([
        inAlbums(const [camp, drafts]),
      ]);
      app.executor.answer = (_) => albumBatch(const [], unavailable: const {'gone-1', 'gone-2'});

      await pumpPage(tester);

      expect(
        textOf(tester, 'skylab_collection_empty_message'),
        'None of the albums this search is limited to is available: Drafts, Summer camp. '
        'Deleted, or no longer shared with this account. Nothing was searched in their place.',
      );
    });

    testWidgets('an album that is gone among others, or only excluded, leaves the usual "nothing matches"', (
      tester,
    ) async {
      await app.seed([
        inAlbums(const [holiday, camp]),
      ]);
      app.executor.answer = (_) => albumBatch(const [], unavailable: const {'gone-1'});
      await pumpPage(tester);

      expect(albumGone, findsNothing);
      expect(textOf(tester, 'skylab_collection_empty_message'), 'Nothing matches this search at the moment.');
      expect(albumNote, findsOneWidget);
    });

    testWidgets('a failure comes before the albums: it may be why nothing was found', (tester) async {
      await app.seed([
        inAlbums(const [camp]),
      ]);
      app.executor.answer = (_) => failedBatch();

      await pumpPage(tester);

      expect(albumGone, findsNothing);
      expect(textOf(tester, 'skylab_collection_empty_message'), contains('could not be refreshed'));
    });

    testWidgets('items of album members who are not partners are counted in a note', (tester) async {
      await app.seed([
        inAlbums(const [holiday], smartText: 'a dog on a beach'),
      ]);
      app.executor.answer = (_) => albumBatch(remoteAssets(2), kind: SearchPlanKind.server, notCovered: 12);

      await pumpPage(tester);

      expect(
        tester.widget<Text>(membersNote).data,
        '12 items in this album were not searched. Smart search only covers your library and the partners shown in your timeline.',
      );
      expect(status, findsNothing, reason: 'it is something to know, not a problem');
    });

    testWidgets('one such item is worded as one', (tester) async {
      await app.seed([
        inAlbums(const [holiday], smartText: 'a dog on a beach'),
      ]);
      app.executor.answer = (_) => albumBatch(remoteAssets(2), kind: SearchPlanKind.server, notCovered: 1);

      await pumpPage(tester);

      expect(
        tester.widget<Text>(membersNote).data,
        '1 item in this album was not searched. Smart search only covers your library and the partners shown in your timeline.',
      );
    });

    testWidgets('with several albums the note speaks of "these albums"', (tester) async {
      await app.seed([
        inAlbums(const [holiday, NamedRef(id: 'a2', name: 'Family')], smartText: 'a dog on a beach'),
      ]);
      app.executor.answer = (_) => albumBatch(remoteAssets(2), kind: SearchPlanKind.server, notCovered: 1200);

      await pumpPage(tester);

      expect(
        tester.widget<Text>(membersNote).data,
        '1,200 items in these albums were not searched. Smart search only covers your library and the partners shown in your timeline.',
      );
    });

    testWidgets('a smart search in another order that stopped at its limit says what is sorted', (tester) async {
      await app.seed([inAlbums(const [], smartText: 'a dog on a beach', sort: SearchSort.fileSizeLargest)]);
      app.executor.answer = (call) => call.cursor == null
          ? albumBatch(
              remoteAssets(2),
              kind: SearchPlanKind.server,
              stop: ScopedSearchStop.budget,
              sortValues: const {'asset-1': 10, 'asset-2': 20},
              whole: true,
            )
          : albumBatch(
              remoteAssets(1, prefix: 'more'),
              kind: SearchPlanKind.server,
              sortValues: const {'more-1': 5},
              whole: true,
            );

      await pumpPage(tester);

      expect(tester.widget<Text>(sortedNote).data, 'Sorted among what has been found so far, not among everything.');
      expect(textOf(tester, 'skylab_collection_criteria'), 'Smart search: “a dog on a beach”');

      // Once everything was looked at, the order is the order of everything.
      await tester.tap(find.byKey(const Key('skylab_search_status_action')));
      await settle(tester);
      expect(sortedNote, findsNothing);
    });

    testWidgets('a smart search in another order shows its best matches in that order, says how many they are, '
        'and brings more only when asked', (tester) async {
      await app.seed([inAlbums(const [], smartText: 'a dog on a beach', sort: SearchSort.fileSizeLargest)]);
      app.executor.answer = (call) => call.cursor == null
          ? albumBatch(
              remoteAssets(60),
              kind: SearchPlanKind.server,
              stop: ScopedSearchStop.enough,
              sortValues: {for (var i = 1; i <= 60; i++) 'asset-$i': i},
              whole: true,
            )
          : albumBatch(
              remoteAssets(10, prefix: 'more'),
              kind: SearchPlanKind.server,
              sortValues: {for (var i = 1; i <= 10; i++) 'more-$i': 100 + i},
              whole: true,
            );

      await pumpPage(tester);

      expect(tester.widget<Text>(sortedNote).data, 'Sorted among the 60 best matches, not among everything.');
      expect(textOf(tester, 'skylab_collection_count'), startsWith('at least 60 items'));

      // The end of the list is the end of what was put in order. Reaching it fetches nothing.
      await tester.drag(grid, const Offset(0, -400));
      await settle(tester);
      await tester.drag(grid, const Offset(0, -4000));
      await settle(tester);
      expect(app.executor.calls, hasLength(1), reason: 'more would be sorted in among what is on screen');

      final footer = find.byKey(const Key('skylab_search_best_matches'));
      expect(footer, findsOneWidget);
      expect(
        find.descendant(
          of: footer,
          matching: find.textContaining('These are the 60 best matches, in the order you chose.'),
        ),
        findsOneWidget,
      );
      expect(find.descendant(of: footer, matching: find.text('Include more matches')), findsOneWidget);

      await tester.tap(find.byKey(const Key('skylab_search_status_action')));
      await settle(tester);

      expect(app.executor.calls, hasLength(2));
      expect(app.executor.calls.last.cursor, const SearchCursor(SearchPlanKind.server, 5));
      expect(footer, findsNothing, reason: 'the server has no more');
      // Back at the top, where the header is.
      await tester.drag(grid, const Offset(0, 8000));
      await settle(tester);
      expect(sortedNote, findsNothing);
      expect(textOf(tester, 'skylab_collection_count'), startsWith('70 items'));
    });

    testWidgets('an order that could not be applied is said, too', (tester) async {
      await app.seed([
        collection(
          id: 'c-1',
          query: SkylabQuery(
            base: emptySearchFilter().copyWith(context: 'a dog on a beach'),
            sort: SearchSort.ratingHighest,
          ),
        ),
      ]);
      // No values to sort by came back with the results.
      app.executor.answer = (_) => albumBatch(remoteAssets(2), kind: SearchPlanKind.server);

      await pumpPage(tester);

      expect(
        textOf(tester, 'skylab_search_note_sort_unavailable'),
        'The values to sort by could not be read, so results are shown best match first.',
      );
    });

    testWidgets('with nothing found, nothing is said about an order that could not be applied', (tester) async {
      await app.seed([
        collection(
          id: 'c-1',
          query: SkylabQuery(
            base: emptySearchFilter().copyWith(context: 'a dog on a beach'),
            sort: SearchSort.ratingHighest,
          ),
        ),
      ]);
      app.executor.answer = (_) => albumBatch(const [], kind: SearchPlanKind.server);

      await pumpPage(tester);

      expect(find.byKey(const Key('skylab_search_note_sort_unavailable')), findsNothing);
      expect(textOf(tester, 'skylab_collection_empty_message'), 'Nothing matches this search at the moment.');
    });

    testWidgets('lays out with every note at the largest text size, in dark mode', (tester) async {
      await app.seed([
        inAlbums(const [holiday, camp], smartText: 'a dog on a beach', sort: SearchSort.takenOldest),
      ]);
      app.executor.answer = (_) => albumBatch(
        remoteAssets(2),
        kind: SearchPlanKind.server,
        stop: ScopedSearchStop.budget,
        unavailable: const {'gone-1'},
        notCovered: 12,
      );

      await pumpPage(tester, theme: ThemeData.dark(useMaterial3: true), textScale: 2.5);

      expect(tester.takeException(), isNull);
      expect(albumNote, findsOneWidget);
    });
  });

  group('a smart search with a relevance setting (SL-005)', () {
    const strict = RelevanceSettings(preset: RelevancePreset.strict, candidateLimit: 25);
    final motorbikes = collection(
      id: 'c-1',
      name: 'Motorbike videos',
      query: SkylabQuery(
        base: emptySearchFilter().copyWith(context: 'a motorbike'),
        sort: SearchSort.durationLongest,
        relevance: strict,
      ),
    );

    /// What the relevance engine answers: [assets], and how the search was cut.
    SearchBatch ranked(
      List<RemoteAsset> assets, {
      RankedStop stop = RankedStop.boundary,
      int? candidates,
      bool bestMatchTooWeak = false,
      SearchCursor? next,
      List<RemoteAsset> weaker = const [],
      int outsideLibraries = 0,
    }) => SearchBatch(
      assets: assets,
      next: next,
      kind: SearchPlanKind.server,
      stop: stop == RankedStop.limit ? ScopedSearchStop.budget : ScopedSearchStop.exhausted,
      scanned: candidates ?? assets.length,
      replaces: true,
      whole: true,
      ranks: {for (final (index, asset) in assets.indexed) asset.id: index + 1},
      weaker: weaker,
      relevance: RelevanceReport(
        settings: strict,
        evidence: RelevanceEvidence.distance,
        stop: stop,
        scanned: (candidates ?? assets.length) + outsideLibraries,
        candidates: candidates ?? assets.length,
        qualified: assets.length,
        limit: 25,
        bestMatchTooWeak: bestMatchTooWeak,
        outsideLibraries: outsideLibraries,
        weaker: weaker.length,
      ),
    );

    /// Assets that are not among the results: what follows them in the server's ranking.
    List<RemoteAsset> beyond(int count) => [
      for (final asset in remoteAssets(count)) asset.copyWith(id: 'weaker-${asset.id}'),
    ];

    testWidgets('says its setting, how many qualified, and that the order added none', (tester) async {
      await app.seed([motorbikes]);
      app.executor.answer = (_) => ranked(remoteAssets(3), weaker: beyond(2));

      await pumpPage(tester);

      expect(find.byType(ThumbnailTile), findsNWidgets(3), reason: 'the results, and not what follows them');
      expect(find.textContaining('Relevance: Strict, at most the 25 best matches'), findsOneWidget);
      expect(
        find.textContaining('Relevance: Strict · 3 results of 3 candidates looked at · Weaker matches follow'),
        findsOneWidget,
      );
      // What did not make it is under the results, apart, and having it is an edit of the search.
      final section = find.byKey(const Key('skylab_rel_weaker_section'), skipOffstage: false);
      expect(section, findsOneWidget);
      expect(
        find.descendant(of: section, matching: find.text('The 2 next closest matches', skipOffstage: false)),
        findsOneWidget,
      );
      expect(find.byKey(const Key('skylab_rel_action_broaden'), skipOffstage: false), findsNothing);
      expect(find.byKey(const Key('skylab_rel_action_adjust'), skipOffstage: false), findsOneWidget);
      expect(find.text('Sorted among these results only: the order added none.'), findsOneWidget);
      expect(find.byKey(const Key('skylab_search_incomplete')), findsNothing);
      expect(find.byKey(const Key('skylab_search_best_matches')), findsNothing, reason: 'not "the 1,500 best matches"');
    });

    testWidgets('stopped at its candidate limit: says so, and looks further only when asked', (tester) async {
      await app.seed([motorbikes]);
      app.executor.answer = (call) => call.cursor == null
          ? ranked(
              remoteAssets(25),
              stop: RankedStop.limit,
              next: const SearchCursor(SearchPlanKind.server, 1, limit: 50),
            )
          : ranked(remoteAssets(30));

      await pumpPage(tester);

      expect(tester.widget<Text>(status).data, contains('25 candidates were looked at, which is the limit'));
      await tester.drag(grid, const Offset(0, -300));
      await settle(tester);
      expect(app.executor.calls, hasLength(1), reason: 'the end of the list is not a request for more');

      final more = find.byKey(const Key('skylab_search_status_action'), skipOffstage: false);
      expect(find.descendant(of: more, matching: find.text('Look at more', skipOffstage: false)), findsOneWidget);
      tester.widget<FilledButton>(more).onPressed!();
      await settle(tester);

      expect(app.executor.calls.last.cursor, const SearchCursor(SearchPlanKind.server, 1, limit: 50));
      expect(tester.container.read(smartCollectionResultsProvider('c-1')).assets, hasLength(30));
      expect(status, findsNothing);
    });

    testWidgets('nothing fits closely enough: says so; changing the setting is an edit of the search', (tester) async {
      await app.seed([motorbikes]);
      app.executor.answer = (_) => ranked(const [], bestMatchTooWeak: true, weaker: beyond(4));

      await pumpPage(tester);

      expect(find.byKey(const Key('skylab_search_empty_notRelevantEnough')), findsOneWidget);
      expect(textOf(tester, 'skylab_collection_empty_message'), contains('Nothing stands out enough for "Strict"'));
      expect(find.descendant(of: emptyAction, matching: find.text('Edit search')), findsOneWidget);
      // The closest there are, to look at: not results, and not put among them.
      expect(find.text('The 4 closest matches'), findsOneWidget);
      expect(find.byKey(const Key('skylab_rel_weaker_strip')), findsOneWidget);
      expect(find.byType(ThumbnailTile), findsNothing);
      expect(tester.container.read(smartCollectionResultsProvider('c-1')).assets, isEmpty);
      expect(app.executor.calls, hasLength(1), reason: 'not broadened by the app');
      expect((await app.stored()).single.query.relevance, strict, reason: 'the saved setting is untouched');
    });

    testWidgets('matches that are not in the chosen libraries: said as that, not as "nothing fits"', (tester) async {
      await app.seed([motorbikes]);
      app.executor.answer = (_) => ranked(const [], outsideLibraries: 5);

      await pumpPage(tester);

      expect(find.byKey(const Key('skylab_search_empty_outsideLibraries')), findsOneWidget);
      expect(
        textOf(tester, 'skylab_collection_empty_message'),
        'The server\'s 5 matches are not in the libraries this search covers.',
      );
    });

    testWidgets('the server returned nothing at all: said as that', (tester) async {
      await app.seed([motorbikes]);
      app.executor.answer = (_) => ranked(const []);

      await pumpPage(tester);

      expect(find.byKey(const Key('skylab_search_empty_noCandidates')), findsOneWidget);
      expect(
        textOf(tester, 'skylab_collection_empty_message'),
        startsWith('The server returned nothing for this search.'),
      );
    });

    testWidgets('pulling down asks the server again; opening the page does not insist on it', (tester) async {
      await app.seed([motorbikes]);
      app.executor.answer = (_) => ranked(remoteAssets(3));
      await pumpPage(tester);
      expect(app.executor.calls.single.fresh, isFalse);

      await tester.fling(grid, const Offset(0, 400), 1000);
      await tester.pump();
      await tester.pump(const Duration(seconds: 1));
      await settle(tester);

      expect(app.executor.calls, hasLength(2));
      expect(app.executor.calls.last.fresh, isTrue);
    });

    testWidgets('a picture that is gone is said to be gone', (tester) async {
      await app.seed([
        collection(
          id: 'c-1',
          name: 'Like the harbour',
          query: SkylabQuery(
            base: emptySearchFilter().copyWith(assetId: 'gone'),
            relevance: strict,
          ),
        ),
      ]);
      app.executor.answer = (_) => const SearchBatch(
        assets: [],
        next: null,
        kind: SearchPlanKind.server,
        stop: ScopedSearchStop.exhausted,
        replaces: true,
        whole: true,
        referenceUnavailable: true,
      );

      await pumpPage(tester);

      expect(find.byKey(const Key('skylab_search_reference_gone')), findsOneWidget);
      expect(textOf(tester, 'skylab_collection_empty_message'), contains('is no longer available'));
    });
  });

  group('refreshing', () {
    testWidgets('pulling down runs the search again and keeps the results on screen meanwhile', (tester) async {
      await app.seed([receipts]);
      app.executor.answer = (_) => completeBatch(remoteAssets(3));
      await pumpPage(tester);
      expect(app.executor.calls, hasLength(1));

      app.executor
        ..gate = Completer<void>()
        ..answer = (_) => completeBatch(remoteAssets(5));
      await tester.fling(grid, const Offset(0, 400), 1000);
      await tester.pump();
      await tester.pump(const Duration(seconds: 1));
      await settle(tester);

      expect(app.executor.calls, hasLength(2));
      expect(find.byType(ThumbnailTile), findsNWidgets(3), reason: 'the old results stay until the new ones are in');
      expect(busy, findsOneWidget);

      app.executor.gate!.complete();
      await tester.pump(const Duration(seconds: 1));
      await settle(tester);

      expect(find.byType(ThumbnailTile), findsNWidgets(5));
      expect(textOf(tester, 'skylab_collection_count'), startsWith('5 items · Updated '));
      expect(busy, findsNothing);
    });

    testWidgets('a refresh that finds other photos shows them, even when there are as many as before', (tester) async {
      await app.seed([receipts]);
      app.executor.answer = (_) => completeBatch(remoteAssets(3, prefix: 'first'));
      await pumpPage(tester);
      List<String?> shown() => [
        for (final tile in tester.widgetList<ThumbnailTile>(find.byType(ThumbnailTile))) tile.asset?.id,
      ];
      expect(shown(), ['first-1', 'first-2', 'first-3']);

      // More than once: the grid must not depend on the number of results changing.
      for (final run in ['second', 'third']) {
        app.now = app.now.add(const Duration(minutes: 5));
        app.executor.answer = (_) => completeBatch(remoteAssets(3, prefix: run));
        await choose(tester, 'refresh');

        expect(shown(), ['$run-1', '$run-2', '$run-3']);
        expect((await app.stored()).single.cache!.previewAssetIds, ['$run-1', '$run-2', '$run-3']);
      }
    });

    testWidgets('pulling down works on an empty collection too', (tester) async {
      await app.seed([receipts]);
      await pumpPage(tester);
      expect(app.executor.calls, hasLength(1));

      app.executor.answer = (_) => completeBatch(remoteAssets(2));
      await tester.fling(noResults, const Offset(0, 400), 1000);
      await tester.pump();
      await tester.pump(const Duration(seconds: 1));
      await tester.pump(const Duration(seconds: 1));
      await settle(tester);

      expect(app.executor.calls, hasLength(2));
      expect(find.byType(ThumbnailTile), findsNWidgets(2));
    });

    testWidgets('the menu refreshes as well', (tester) async {
      await app.seed([receipts]);
      await pumpPage(tester);

      app.executor.answer = (_) => completeBatch(remoteAssets(2));
      await choose(tester, 'refresh');

      expect(app.executor.calls, hasLength(2));
      expect(app.executor.calls.last.query, receipts.query);
      expect(find.byType(ThumbnailTile), findsNWidgets(2));
    });

    testWidgets('more results are fetched when the end of the list comes near', (tester) async {
      await app.seed([receipts]);
      app.executor.answer = (call) => call.cursor == null
          ? firstOfMany(remoteAssets(60), total: 70)
          : completeBatch(remoteAssets(10, prefix: 'page2'), total: 70);

      await pumpPage(tester);
      expect(app.executor.calls, hasLength(1));
      expect(textOf(tester, 'skylab_collection_count'), startsWith('70 items · Updated '));

      await tester.drag(grid, const Offset(0, -400));
      await settle(tester);

      expect(app.executor.calls, hasLength(2));
      expect(app.executor.calls.last.cursor, const SearchCursor(SearchPlanKind.local, 60));
    });

    testWidgets('nothing is refreshed on a timer', (tester) async {
      await app.seed([receipts]);
      app.executor.answer = (_) => completeBatch(remoteAssets(2));
      await pumpPage(tester);

      await tester.pump(const Duration(hours: 2));
      await settle(tester);

      expect(app.executor.calls, hasLength(1));
    });
  });

  group('menu', () {
    testWidgets('edit search hands the collection to the search screen', (tester) async {
      await app.seed([receipts]);
      await pumpPage(tester);

      await choose(tester, 'edit');

      expect(app.edited.single, (await app.stored()).single);
    });

    testWidgets('rename changes the title and nothing about the results', (tester) async {
      await app.seed([receipts]);
      await pumpPage(tester);

      await choose(tester, 'rename');
      await tester.enterText(find.byKey(const Key('skylab_collection_rename_field')), 'Paperwork');
      await tester.tap(find.byKey(const Key('skylab_collection_rename_save')));
      await settle(tester);

      expect(find.descendant(of: find.byType(AppBar), matching: find.text('Paperwork')), findsOneWidget);
      expect((await app.stored()).single.name, 'Paperwork');
      expect(app.executor.calls, hasLength(1), reason: 'a new name does not run the search again');
    });

    testWidgets('pin and unpin', (tester) async {
      await app.seed([receipts]);
      await pumpPage(tester);

      await tester.tap(menu);
      await settle(tester);
      expect(find.text('Pin'), findsOneWidget);
      await tester.tap(find.byKey(const Key('skylab_collection_action_pin')));
      await settle(tester);
      expect((await app.stored()).single.pinned, isTrue);

      await tester.tap(menu);
      await settle(tester);
      expect(find.text('Unpin'), findsOneWidget);
      await tester.tap(find.byKey(const Key('skylab_collection_action_pin')));
      await settle(tester);
      expect((await app.stored()).single.pinned, isFalse);
    });

    testWidgets('libraries: fixing them searches those libraries from then on', (tester) async {
      await app.seed([receipts]);
      await pumpPage(tester);
      expect(app.executor.calls.single.scope.scope, const LibraryScope.all());

      app.libraryChoice = LibraryScopeChoice(LibraryScope.custom(const {alexId}));
      await choose(tester, 'libraries');

      expect(app.libraryRequests.single, (initial: const LibraryScope.all(), followsApp: true));
      expect((await app.stored()).single.libraries, CollectionLibraries.fixed(LibraryScope.custom(const {alexId})));
      expect(textOf(tester, 'skylab_collection_libraries'), 'Always these libraries: Alex Partner');
      expect(app.executor.calls, hasLength(2));
      expect(app.executor.calls.last.scope.ownerIds, {alexId});

      // The app-wide choice no longer matters to this collection.
      await tester.container.read(skylabLibraryPrefsProvider.notifier).setGlobal(LibraryScope.custom(const {blakeId}));
      await settle(tester);
      expect(app.executor.calls, hasLength(2));
      expect(textOf(tester, 'skylab_collection_libraries'), 'Always these libraries: Alex Partner');
    });

    testWidgets('libraries: following the app again uses the app-wide choice', (tester) async {
      await app.seed([
        receipts.copyWith(libraries: CollectionLibraries.fixed(LibraryScope.custom(const {alexId}))),
      ]);
      await pumpPage(tester);
      expect(app.executor.calls.single.scope.ownerIds, {alexId});

      app.libraryChoice = const LibraryScopeChoice(null);
      await choose(tester, 'libraries');

      expect(app.libraryRequests.single, (initial: LibraryScope.custom(const {alexId}), followsApp: false));
      expect((await app.stored()).single.libraries, const CollectionLibraries.followApp());
      expect(textOf(tester, 'skylab_collection_libraries'), 'Follows app setting (now: All libraries)');
      expect(app.executor.calls.last.scope.scope, const LibraryScope.all());

      await tester.container.read(skylabLibraryPrefsProvider.notifier).setGlobal(LibraryScope.custom(const {blakeId}));
      await settle(tester);
      expect(app.executor.calls.last.scope.ownerIds, {blakeId});
      expect(textOf(tester, 'skylab_collection_libraries'), 'Follows app setting (now: Blake Partner)');
    });

    testWidgets('libraries: the sheet is the app\'s own, opened for this collection', (tester) async {
      app.realLibrarySheet = true;
      await app.seed([
        receipts.copyWith(libraries: CollectionLibraries.fixed(LibraryScope.custom(const {alexId}))),
      ]);
      await pumpPage(tester);

      await choose(tester, 'libraries');

      final sheet = tester.widget<LibraryScopeSheet>(find.byType(LibraryScopeSheet));
      expect(sheet.title, 'Libraries for this collection');
      expect(sheet.initial, LibraryScope.custom(const {alexId}));
      expect(sheet.offerFollowGlobal, isTrue, reason: 'following the app is one of the two choices');
      expect(sheet.followsGlobal, isFalse);
      expect(find.text('Libraries for this collection'), findsOneWidget);
    });

    testWidgets('libraries: closing the sheet changes nothing', (tester) async {
      await app.seed([receipts]);
      await pumpPage(tester);

      app.libraryChoice = null;
      await choose(tester, 'libraries');

      expect(app.libraryRequests, hasLength(1));
      expect(app.store.writes, 1, reason: 'only the result of opening the collection was recorded');
      expect((await app.stored()).single.libraries, const CollectionLibraries.followApp());
      expect(app.executor.calls, hasLength(1));
    });

    testWidgets('a cover can be chosen among the results and returned to automatic', (tester) async {
      await app.seed([receipts]);
      app.executor.answer = (_) => completeBatch(remoteAssets(3));
      await pumpPage(tester);

      await tester.tap(menu);
      await settle(tester);
      expect(find.byKey(const Key('skylab_collection_action_automatic_cover')), findsNothing);
      await tester.tap(find.byKey(const Key('skylab_collection_action_choose_cover')));
      await settle(tester);

      expect(find.byKey(const Key('skylab_collection_cover_grid')), findsOneWidget);
      for (final id in ['asset-1', 'asset-2', 'asset-3']) {
        expect(thumbnailOf(id), findsOneWidget);
      }
      await tester.tap(find.byKey(const Key('skylab_collection_cover_option_asset-2')));
      await settle(tester);

      expect(find.byKey(const Key('skylab_collection_cover_grid')), findsNothing, reason: 'back on the collection');
      expect((await app.stored()).single.coverAssetId, 'asset-2');
      expect((await app.stored()).single.effectiveCoverAssetId, 'asset-2');
      expect(app.executor.calls, hasLength(1), reason: 'a cover does not change the results');

      await choose(tester, 'automatic_cover');
      expect((await app.stored()).single.coverAssetId, isNull);
      expect((await app.stored()).single.effectiveCoverAssetId, 'asset-1');
    });

    testWidgets('a cover cannot be chosen while there are no results', (tester) async {
      await app.seed([receipts]);
      await pumpPage(tester);

      await tester.tap(menu);
      await settle(tester);

      final item = tester.widget<PopupMenuItem<Object?>>(
        find.byKey(const Key('skylab_collection_action_choose_cover')),
      );
      expect(item.enabled, isFalse);
    });

    testWidgets('duplicate opens the copy', (tester) async {
      await app.seed([receipts]);
      await pumpPage(tester);

      await choose(tester, 'duplicate');

      final stored = await app.stored();
      expect(stored.map((c) => c.name), ['Receipts', 'Receipts copy']);
      expect(find.descendant(of: find.byType(AppBar), matching: find.text('Receipts copy')), findsOneWidget);
      expect(tester.widget<SmartCollectionPage>(find.byType(SmartCollectionPage)).collectionId, stored.last.id);
      expect(stored.last.definition, receipts.definition);
    });

    testWidgets('delete asks first, removes only the saved search and leaves the page', (tester) async {
      await app.seed([receipts, collection(id: 'c-2', name: 'Holidays')]);
      app.executor.answer = (_) => completeBatch(remoteAssets(3));
      // From the list, as the user gets here, so that there is a page to return to.
      await app.pump(tester, const SmartCollectionsPage(), isPage: true);
      await tester.tap(find.text('Receipts'));
      await settle(tester);
      expect(find.byType(ThumbnailTile), findsNWidgets(3));

      await choose(tester, 'delete');
      expect(
        find.text('Only the saved search “Receipts” is removed. No photo or video is deleted or changed.'),
        findsOneWidget,
      );
      await tester.tap(find.byKey(const Key('skylab_collection_delete_cancel')));
      await settle(tester);
      expect(find.byType(SmartCollectionPage), findsOneWidget);
      expect(await app.stored(), hasLength(2));

      await choose(tester, 'delete');
      await tester.tap(find.byKey(const Key('skylab_collection_delete_confirm')));
      await settle(tester);

      expect(find.byType(SmartCollectionPage), findsNothing);
      expect(find.byType(SmartCollectionsPage), findsOneWidget);
      expect((await app.stored()).map((c) => c.name), ['Holidays']);
      expect(find.text('Receipts'), findsNothing);

      // The photos the collection showed were not touched in any way.
      verifyZeroInteractions(context.service.asset.service);
      verifyZeroInteractions(context.service.album.service);
      verifyZeroInteractions(context.repository.assetMedia.api);
      verifyZeroInteractions(context.repository.assetApi.api);
    });
  });

  testWidgets('the grid is the app\'s own timeline', (tester) async {
    await app.seed([receipts]);
    app.executor.answer = (_) => completeBatch(remoteAssets(3));
    await pumpPage(tester);

    expect(find.descendant(of: grid, matching: find.byType(ThumbnailTile)), findsNWidgets(3));
    expect(tester.widget(grid), isA<Timeline>());
  });
}
