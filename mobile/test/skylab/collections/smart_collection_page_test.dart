import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/presentation/widgets/images/thumbnail_tile.widget.dart';
import 'package:immich_mobile/presentation/widgets/timeline/timeline.widget.dart';
import 'package:immich_mobile/skylab/collections/pages/smart_collection.page.dart';
import 'package:immich_mobile/skylab/collections/pages/smart_collections.page.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/partner_search/widgets/library_scope_picker.dart';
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
