import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/collections/pages/smart_collection.page.dart';
import 'package:immich_mobile/skylab/collections/pages/smart_collections.page.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_store.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_transfer.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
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

  Future<void> pumpPage(WidgetTester tester, {ThemeData? theme, double textScale = 1}) =>
      app.pump(tester, const SmartCollectionsPage(), isPage: true, theme: theme, textScale: textScale);

  Finder row(String id) => find.byKey(Key('skylab_collection_row_$id'));
  Finder rowMenu(String id) => find.byKey(Key('skylab_collection_row_menu_$id'));
  Finder inRow(String id, Finder matching) => find.descendant(of: row(id), matching: matching);
  final listMenu = find.byKey(const Key('skylab_collection_list_menu'));
  final notice = find.byKey(const Key('skylab_collection_notice'));
  Finder inNotice(String text) => find.descendant(of: notice, matching: find.textContaining(text));

  Future<void> closeNotice(WidgetTester tester) async {
    await tester.tap(find.byKey(const Key('skylab_collection_notice_close')));
    await tester.pumpAndSettle();
  }

  /// The IDs of the rows from top to bottom.
  List<String> rowOrder(WidgetTester tester, List<String> ids) =>
      [...ids]..sort((a, b) => tester.getTopLeft(row(a)).dy.compareTo(tester.getTopLeft(row(b)).dy));

  /// Nothing in the app that can change or delete an asset was touched.
  void expectAssetsUntouched() {
    verifyZeroInteractions(context.service.asset.service);
    verifyZeroInteractions(context.service.album.service);
    verifyZeroInteractions(context.repository.assetMedia.api);
    verifyZeroInteractions(context.repository.assetApi.api);
    verifyZeroInteractions(context.repository.remoteAsset.repo);
    verifyZeroInteractions(context.repository.localAsset.repo);
    expect(app.executor.calls, isEmpty);
  }

  final receipts = collection(id: 'c-1', name: 'Receipts', cache: cacheOf(128));
  final holidays = collection(
    id: 'c-2',
    name: 'Holidays',
    query: richQuery(),
    libraries: CollectionLibraries.fixed(LibraryScope.custom(const {alexId})),
    cache: cacheOf(40, exact: false),
  );
  final pets = collection(id: 'c-3', name: 'Pets');

  group('rows', () {
    testWidgets('show name, conditions, libraries, count and time of the last refresh', (tester) async {
      await app.seed([receipts, holidays, pets]);
      await pumpPage(tester);

      expect(find.text('Smart collections'), findsOneWidget);
      expect(inRow('c-1', find.text('Receipts')), findsOneWidget);
      expect(inRow('c-1', find.text('File name contains “receipt”')), findsOneWidget);
      expect(inRow('c-1', find.text('Follows app setting')), findsOneWidget);
      expect(inRow('c-1', find.textContaining('128 items · Updated ')), findsOneWidget);

      expect(inRow('c-2', find.text('Alex Partner')), findsOneWidget, reason: 'fixed libraries are named');
      expect(inRow('c-2', find.textContaining('at least 40 items · Updated ')), findsOneWidget);
      final summary = tester.widget<Text>(inRow('c-2', find.textContaining('File name contains')));
      expect(summary.data, contains(' · '));
      expect(summary.data, startsWith('Oldest first · File name contains “receipt” · '));
      expect(summary.maxLines, 1);
      expect(summary.overflow, TextOverflow.ellipsis);

      expect(inRow('c-3', find.text('Not opened yet')), findsOneWidget);
      expect(inRow('c-3', find.textContaining('items')), findsNothing, reason: 'no number is made up');
    });

    testWidgets('mention the albums and the order first, in the one line a row has', (tester) async {
      app.albums = const {'a1': 'Holiday in Wales'};
      await app.seed([
        collection(
          id: 'c-1',
          name: 'Long holiday videos',
          query: SkylabQuery(
            base: emptySearchFilter().copyWith(context: 'a dog on a beach'),
            advanced: const AdvancedCriteria(
              media: MediaCriteria(kinds: {MediaKind.video}),
              organisation: OrganisationCriteria(
                albumsAny: [
                  NamedRef(id: 'a1', name: 'Holiday 2024'),
                  NamedRef(id: 'gone', name: 'Summer camp'),
                ],
              ),
            ),
            sort: SearchSort.durationLongest,
          ),
        ),
        collection(
          id: 'c-2',
          name: 'Holiday',
          query: const SkylabQuery(
            base: SearchFilter(
              people: {},
              location: SearchLocationFilter(),
              camera: SearchCameraFilter(),
              date: SearchDateFilter(),
              rating: SearchRatingFilter(),
              display: SearchDisplayFilters(isNotInAlbum: false, isArchive: false, isFavorite: false),
              mediaType: AssetType.other,
            ),
            advanced: AdvancedCriteria(
              media: MediaCriteria(kinds: {MediaKind.video}),
              organisation: OrganisationCriteria(
                albumsAny: [NamedRef(id: 'a1', name: 'Holiday 2024')],
              ),
            ),
            sort: SearchSort.durationLongest,
          ),
        ),
      ]);
      await pumpPage(tester);

      final first = tester.widget<Text>(inRow('c-1', find.textContaining('Albums: ')));
      expect(
        first.data,
        'Albums: Summer camp (not available), Holiday in Wales · Longest first · '
        'Smart search: “a dog on a beach” · Media type: Videos',
        reason: 'today\'s album names, the one that is gone marked and first',
      );
      expect(first.maxLines, 1);
      expect(inRow('c-2', find.text('Album: Holiday in Wales · Longest first · Media type: Videos')), findsOneWidget);
      // Still four lines of text to a row, however much the search holds.
      expect(inRow('c-1', find.byType(Text)), findsNWidgets(4));
      expect(app.executor.calls, isEmpty, reason: 'naming albums is not a search');
    });

    testWidgets('while the albums are not known yet, a row shows the saved names and marks nothing', (tester) async {
      app.albums = null;
      await app.seed([
        collection(
          id: 'c-1',
          name: 'Camp',
          query: SkylabQuery(
            base: emptySearchFilter(),
            advanced: const AdvancedCriteria(
              organisation: OrganisationCriteria(
                albumsAny: [NamedRef(id: 'gone', name: 'Summer camp')],
              ),
            ),
          ),
        ),
      ]);
      await pumpPage(tester);

      expect(inRow('c-1', find.text('Album: Summer camp')), findsOneWidget);

      app.setAlbums(const {'a1': 'Holiday in Wales'});
      await tester.pumpAndSettle();

      expect(inRow('c-1', find.text('Album: Summer camp (not available)')), findsOneWidget);
    });

    testWidgets('say that smart collections exist in this app on this device only', (tester) async {
      await app.seed([receipts]);
      await pumpPage(tester);

      final about = tester.widget<Text>(find.byKey(const Key('skylab_collection_about'))).data!;
      expect(about, contains('only in SkyLab Photos on this device'));
      expect(about, contains('do not appear in the official Immich app or the web interface'));
    });

    testWidgets('the page never starts a search', (tester) async {
      await app.seed([receipts, holidays, pets]);
      await pumpPage(tester);
      await tester.pump(const Duration(minutes: 10));

      expectAssetsUntouched();
      expect(app.store.writes, 0);
    });

    testWidgets('a row opens its collection', (tester) async {
      await app.seed([receipts]);
      await pumpPage(tester);

      await tester.tap(inRow('c-1', find.text('Receipts')));
      await tester.pumpAndSettle();

      expect(find.byType(SmartCollectionPage), findsOneWidget);
      expect(app.executor.calls, hasLength(1));
    });

    testWidgets('an empty list says how to make a collection', (tester) async {
      await pumpPage(tester);

      expect(find.byKey(const Key('skylab_collection_list_empty')), findsOneWidget);
      expect(find.byKey(const Key('skylab_collection_about')), findsOneWidget);

      await tester.tap(find.byKey(const Key('skylab_collection_list_new')));
      await tester.pumpAndSettle();
      expect(app.newRequests, 1);
    });

    testWidgets('lay out in dark mode at the largest text size without overflow', (tester) async {
      await app.seed([
        collection(
          id: 'c-1',
          name: 'A rather long name for a smart collection of receipts and invoices',
          query: richQuery(),
          cache: cacheOf(128),
          pinned: true,
        ),
        holidays,
      ]);
      await pumpPage(tester, theme: ThemeData.dark(useMaterial3: true), textScale: 2.5);

      expect(tester.takeException(), isNull);
      // The explanation is tall at this size: the rows follow it further down.
      await tester.scrollUntilVisible(
        row('c-2'),
        200,
        scrollable: find
            .descendant(of: find.byKey(const Key('skylab_collection_list')), matching: find.byType(Scrollable))
            .first,
      );
      expect(tester.takeException(), isNull);
      expect(row('c-1'), findsOneWidget);
    });

    testWidgets('read as one item each, with the menu as a control of its own', (tester) async {
      final handle = tester.ensureSemantics();
      await app.seed([receipts.copyWith(pinned: true)]);
      await pumpPage(tester);

      // The collection reads as one item: pinned, its name, what is known about it, how to move it.
      final item = tester.getSemantics(find.byKey(const Key('skylab_collection_open_c-1')));
      expect(
        item.label,
        startsWith('Pinned\nReceipts\nFile name contains “receipt”\nFollows app setting\n128 items · Updated '),
      );
      expect(item.label, endsWith('Drag to reorder'));

      final menu = tester.getSemantics(find.descendant(of: rowMenu('c-1'), matching: find.byType(InkWell)));
      expect(menu.tooltip, 'Actions for Receipts');
      expect(menu.id, isNot(item.id));
      handle.dispose();
    });
  });

  group('changing the list', () {
    testWidgets('dragging a row by its handle reorders the list and saves the order', (tester) async {
      await app.seed([receipts, holidays, pets]);
      await pumpPage(tester);
      expect(rowOrder(tester, ['c-1', 'c-2', 'c-3']), ['c-1', 'c-2', 'c-3']);

      final handle = tester.getCenter(find.byKey(const Key('skylab_collection_drag_c-3')));
      final distance = tester.getTopLeft(row('c-1')).dy - handle.dy - 10;
      final drag = await tester.startGesture(handle);
      await tester.pump(const Duration(milliseconds: 50));
      // In steps, as a finger moves: the rows make room as the dragged one passes them.
      for (var step = 0; step < 10; step++) {
        await drag.moveBy(Offset(0, distance / 10));
        await tester.pump(const Duration(milliseconds: 50));
      }
      await drag.up();
      await tester.pumpAndSettle();

      expect(rowOrder(tester, ['c-1', 'c-2', 'c-3']), ['c-3', 'c-1', 'c-2']);
      expect((await app.stored()).map((c) => c.id), ['c-3', 'c-1', 'c-2']);
      expectAssetsUntouched();
    });

    testWidgets('pinning moves a collection to the top and marks it', (tester) async {
      await app.seed([receipts, holidays, pets]);
      await pumpPage(tester);
      expect(find.byKey(const Key('skylab_collection_pinned_c-3')), findsNothing);

      await tester.tap(rowMenu('c-3'));
      await tester.pumpAndSettle();
      expect(find.text('Pin'), findsOneWidget);
      await tester.tap(find.byKey(const Key('skylab_collection_action_pin')));
      await tester.pumpAndSettle();

      expect(rowOrder(tester, ['c-1', 'c-2', 'c-3']), ['c-3', 'c-1', 'c-2']);
      expect(find.byKey(const Key('skylab_collection_pinned_c-3')), findsOneWidget);
      expect((await app.stored()).firstWhere((c) => c.id == 'c-3').pinned, isTrue);

      await tester.tap(rowMenu('c-3'));
      await tester.pumpAndSettle();
      expect(find.text('Unpin'), findsOneWidget);
      await tester.tap(find.byKey(const Key('skylab_collection_action_pin')));
      await tester.pumpAndSettle();

      expect(rowOrder(tester, ['c-1', 'c-2', 'c-3']), ['c-1', 'c-2', 'c-3']);
      expect(find.byKey(const Key('skylab_collection_pinned_c-3')), findsNothing);
    });

    testWidgets('rename asks for a name, refuses an empty one and saves a good one', (tester) async {
      await app.seed([receipts, holidays]);
      await pumpPage(tester);

      await tester.chooseFromMenu(rowMenu('c-1'), const Key('skylab_collection_action_rename'));
      final field = find.byKey(const Key('skylab_collection_rename_field'));
      expect(
        tester.widget<TextField>(find.descendant(of: field, matching: find.byType(TextField))).controller!.text,
        'Receipts',
      );

      await tester.enterText(field, '   ');
      await tester.tap(find.byKey(const Key('skylab_collection_rename_save')));
      await tester.pumpAndSettle();
      expect(find.text('Enter a name.'), findsOneWidget);
      expect(field, findsOneWidget, reason: 'the dialog stays open');
      expect(app.store.writes, 0);

      await tester.enterText(field, '  Paperwork ');
      await tester.pump();
      expect(find.text('Enter a name.'), findsNothing);
      await tester.tap(find.byKey(const Key('skylab_collection_rename_save')));
      await tester.pumpAndSettle();

      expect(field, findsNothing);
      expect(inRow('c-1', find.text('Paperwork')), findsOneWidget);
      expect((await app.stored()).first.name, 'Paperwork');
      expect((await app.stored()).first.definition, receipts.definition);
    });

    testWidgets('rename can be cancelled', (tester) async {
      await app.seed([receipts]);
      await pumpPage(tester);

      await tester.chooseFromMenu(rowMenu('c-1'), const Key('skylab_collection_action_rename'));
      await tester.enterText(find.byKey(const Key('skylab_collection_rename_field')), 'Something else');
      await tester.tap(find.byKey(const Key('skylab_collection_rename_cancel')));
      await tester.pumpAndSettle();

      expect(inRow('c-1', find.text('Receipts')), findsOneWidget);
      expect(app.store.writes, 0);
    });

    testWidgets('duplicate adds a copy right below the original', (tester) async {
      await app.seed([receipts.copyWith(pinned: true), holidays]);
      await pumpPage(tester);

      await tester.chooseFromMenu(rowMenu('c-1'), const Key('skylab_collection_action_duplicate'));

      final stored = await app.stored();
      expect(stored.map((c) => c.name), ['Receipts', 'Receipts copy', 'Holidays']);
      final copy = stored[1];
      expect(copy.definition, receipts.definition);
      expect(copy.pinned, isFalse);
      expect(copy.cache, isNull);
      expect(find.text('Receipts copy'), findsOneWidget);
      expect(inRow(copy.id, find.text('Not opened yet')), findsOneWidget);
      expectAssetsUntouched();
    });

    testWidgets('delete asks first, says no photo is deleted, and removes only the saved search', (tester) async {
      await app.seed([receipts, holidays]);
      await pumpPage(tester);

      await tester.chooseFromMenu(rowMenu('c-1'), const Key('skylab_collection_action_delete'));

      final dialog = find.byKey(const Key('skylab_collection_delete_dialog'));
      expect(dialog, findsOneWidget);
      expect(find.text('Delete smart collection?'), findsOneWidget);
      expect(
        find.text('Only the saved search “Receipts” is removed. No photo or video is deleted or changed.'),
        findsOneWidget,
      );
      expect(app.store.writes, 0, reason: 'nothing happens before the answer');

      await tester.tap(find.byKey(const Key('skylab_collection_delete_cancel')));
      await tester.pumpAndSettle();
      expect(row('c-1'), findsOneWidget);
      expect(await app.stored(), [receipts, holidays]);

      await tester.chooseFromMenu(rowMenu('c-1'), const Key('skylab_collection_action_delete'));
      await tester.tap(find.byKey(const Key('skylab_collection_delete_confirm')));
      await tester.pumpAndSettle();

      expect(row('c-1'), findsNothing);
      expect(row('c-2'), findsOneWidget);
      expect(await app.stored(), [holidays]);
      expectAssetsUntouched();
    });

    testWidgets('a change that cannot be saved is reported and the list shows what is stored', (tester) async {
      await app.seed([receipts]);
      await pumpPage(tester);
      app.store.writeError = const FileSystemFailure();

      await tester.chooseFromMenu(rowMenu('c-1'), const Key('skylab_collection_action_delete'));
      await tester.tap(find.byKey(const Key('skylab_collection_delete_confirm')));
      await tester.pumpAndSettle();

      expect(inNotice('could not be saved'), findsOneWidget);
      await closeNotice(tester);
      expect(row('c-1'), findsOneWidget);
    });
  });

  group('import', () {
    String exportOf(List<SmartCollection> collections) =>
        exportSmartCollections(collections, now: DateTime.utc(2026, 11, 1));

    Future<void> import(WidgetTester tester) => tester.chooseFromMenu(listMenu, const Key('skylab_collection_import'));

    testWidgets('a file that is not an export shows the reason and stores nothing', (tester) async {
      await app.seed([receipts]);
      await pumpPage(tester);
      app.picked = jsonEncode({'format': 'some-other-export', 'version': 1, 'collections': <Object?>[]});

      await import(tester);

      expect(app.picks, 1);
      expect(find.text('Nothing was imported'), findsOneWidget);
      expect(inNotice('This file is not an export of smart collections.'), findsOneWidget);
      await closeNotice(tester);
      expect(app.store.writes, 0);
      expect(await app.stored(), [receipts]);
      expect(row('c-1'), findsOneWidget);
    });

    for (final (what, text, reason) in [
      ('damaged', '{"format": "skylab-smart-collections", "collections": [', 'damaged'),
      (
        'from a newer version',
        '{"format": "skylab-smart-collections", "version": 9, "collections": []}',
        'newer version',
      ),
      ('too large', '${' ' * smartCollectionsImportMaxBytes}{}', 'too large'),
    ]) {
      testWidgets('a file that is $what shows the reason and stores nothing', (tester) async {
        await pumpPage(tester);
        app.picked = text;

        await import(tester);

        expect(find.text('Nothing was imported'), findsOneWidget);
        expect(inNotice(reason), findsOneWidget);
        await closeNotice(tester);
        expect(app.store.writes, 0);
        expect(await app.stored(), isEmpty);
      });
    }

    testWidgets('a file the picker refuses shows the reason and stores nothing', (tester) async {
      await pumpPage(tester);

      app.picked = PlatformException(code: 'too_large');
      await import(tester);
      expect(inNotice('too large'), findsOneWidget);
      await closeNotice(tester);

      app.picked = PlatformException(code: 'unreadable');
      await import(tester);
      expect(inNotice('The file could not be read.'), findsOneWidget);
      await closeNotice(tester);

      // A second tap while the picker is open is not an error worth a message.
      app.picked = PlatformException(code: 'busy');
      await import(tester);
      expect(notice, findsNothing);

      expect(app.store.writes, 0);
    });

    testWidgets('cancelling the picker does nothing', (tester) async {
      await app.seed([receipts]);
      await pumpPage(tester);
      app.picked = null;

      await import(tester);

      expect(app.picks, 1);
      expect(notice, findsNothing);
      expect(app.store.writes, 0);
    });

    testWidgets('a good file adds its collections as copies and says what to expect of them', (tester) async {
      await app.seed([receipts]);
      await pumpPage(tester);
      app.picked = exportOf([receipts, holidays]);

      await import(tester);

      expect(find.text('Import smart collections'), findsOneWidget);
      expect(inNotice('2 smart collections were imported.'), findsOneWidget);
      expect(inNotice('may refer to libraries, people or albums that do not exist here'), findsOneWidget);
      await closeNotice(tester);

      final stored = await app.stored();
      expect(stored.map((c) => c.name), ['Receipts', 'Receipts (2)', 'Holidays']);
      expect(stored.first, receipts, reason: 'the existing collection is not overwritten');
      expect(stored[1].id, isNot(receipts.id));
      expect(stored[1].cache, isNull);
      expect(find.text('Receipts (2)'), findsOneWidget);
      expect(app.executor.calls, isEmpty, reason: 'importing runs no search');
    });

    testWidgets('collections that are not valid are left out and named', (tester) async {
      await pumpPage(tester);
      final document = jsonDecode(exportOf([receipts, holidays])) as Map<String, Object?>;
      (document['collections']! as List)
        ..add({'name': 'Broken', 'query': 'nonsense'})
        ..add('junk');
      app.picked = jsonEncode(document);

      await import(tester);

      expect(inNotice('2 smart collections were imported.'), findsOneWidget);
      expect(inNotice('2 collections were left out:'), findsOneWidget);
      expect(inNotice('Broken: its search conditions are not valid'), findsOneWidget);
      expect(inNotice('Collection 4: it is not a smart collection'), findsOneWidget);
      await closeNotice(tester);
      expect((await app.stored()).map((c) => c.name), ['Receipts', 'Holidays']);
    });
  });

  group('export', () {
    Future<void> export(WidgetTester tester) => tester.chooseFromMenu(listMenu, const Key('skylab_collection_export'));

    testWidgets('hands the definitions to the share sheet as a dated JSON file', (tester) async {
      await app.seed([receipts, holidays.copyWith(pinned: true, coverAssetId: () => 'asset-cover')]);
      await pumpPage(tester);

      await export(tester);

      final file = app.shared.single;
      expect(file.fileName, 'SkyLab-smart-collections-2026-12-04.json');
      final document = jsonDecode(file.text) as Map<String, Object?>;
      expect(document['format'], 'skylab-smart-collections');
      expect(document['version'], 1);
      final names = [for (final entry in document['collections']! as List) (entry as Map)['name']];
      expect(names, ['Holidays', 'Receipts'], reason: 'in the order the list shows');

      expect(file.text, isNot(contains(app.accountKey)));
      expect(file.text, isNot(contains(serverHost)));
      expect(file.text, isNot(contains(app.ownUserId)));
      expect(file.text, isNot(contains('c-1')));
      expect(file.text, isNot(contains('asset-1')), reason: 'cached previews stay on the device');
      expect(file.text, isNot(contains('refreshedAt')));
      expect(app.store.writes, 0, reason: 'exporting changes nothing');
      expect(app.executor.calls, isEmpty);
    });

    testWidgets('what was exported can be imported again', (tester) async {
      await app.seed([receipts, holidays]);
      await pumpPage(tester);
      await export(tester);

      app.picked = app.shared.single.text;
      await tester.chooseFromMenu(listMenu, const Key('skylab_collection_import'));
      await closeNotice(tester);

      final stored = await app.stored();
      expect(stored.map((c) => c.name), ['Receipts', 'Holidays', 'Receipts (2)', 'Holidays (2)']);
      expect(stored[2].definition, receipts.definition);
      expect(stored[3].definition, holidays.definition);
    });

    testWidgets('with nothing to export says so and shares nothing', (tester) async {
      await pumpPage(tester);

      await export(tester);

      expect(inNotice('There are no smart collections to export.'), findsOneWidget);
      expect(app.shared, isEmpty);
    });
  });

  group('stored collections that could not be read', () {
    testWidgets('from a newer version of the app: explained, and nothing can be changed', (tester) async {
      app.store.readAnswer = const StoredSmartCollections(problem: SmartCollectionStoreProblem.newerVersion);
      await pumpPage(tester);

      expect(find.textContaining('saved by a newer version of SkyLab Photos'), findsOneWidget);
      expect(find.byKey(const Key('skylab_collection_list_new')), findsNothing);
      expect(find.byKey(const Key('skylab_collection_list_empty')), findsNothing);

      await tester.tap(listMenu);
      await tester.pumpAndSettle();
      expect(tester.widget<PopupMenuItem<Object?>>(find.byKey(const Key('skylab_collection_import'))).enabled, isFalse);
    });

    testWidgets('a damaged file and skipped collections are both mentioned', (tester) async {
      app.store.readAnswer = StoredSmartCollections(
        collections: [receipts],
        skipped: 2,
        problem: SmartCollectionStoreProblem.damaged,
      );
      await pumpPage(tester);

      expect(find.textContaining('The damaged file was kept on this device'), findsOneWidget);
      expect(find.textContaining('2 saved smart collections could not be read'), findsOneWidget);
      expect(row('c-1'), findsOneWidget);
    });
  });
}

/// A write that fails the way a full disk would.
class FileSystemFailure implements Exception {
  const FileSystemFailure();
}
