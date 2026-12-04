import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/widgets/save_search_dialog.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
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
  final follow = find.byKey(const Key('skylab_collection_save_follow'));
  final fixed = find.byKey(const Key('skylab_collection_save_fixed'));
  final save = find.byKey(const Key('skylab_collection_save'));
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

  /// Which of the two library options is chosen.
  bool fixedIsChosen(WidgetTester tester) =>
      tester.widget<RadioGroup<bool>>(find.byType(RadioGroup<bool>)).groupValue ?? false;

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

      await tester.enterText(nameField, 'x' * 120);
      await tester.tap(save);
      await tester.pumpAndSettle();

      expect((await app.stored()).single.name, 'x' * 80);
    });

    testWidgets('is saved with the search, trimmed name, and returned', (tester) async {
      await open(tester);

      await tester.enterText(nameField, '  Receipts ');
      await tester.tap(save);
      await tester.pumpAndSettle();

      expect(dialog, findsNothing);
      final saved = host(tester).saved!;
      expect(saved.name, 'Receipts');
      expect(saved.query, query);
      expect(saved.libraries, const CollectionLibraries.followApp());
      expect(saved.pinned, isFalse);
      expect(saved.cache, isNull);
      expect(await app.stored(), [saved]);
      expect(app.executor.calls, isEmpty, reason: 'saving a search does not run it');
    });

    testWidgets('follows the app when the search used the app-wide choice of all libraries', (tester) async {
      await open(tester);

      expect(fixedIsChosen(tester), isFalse);
      expect(find.descendant(of: follow, matching: find.text('Follow the library setting of the app')), findsOneWidget);
      expect(find.descendant(of: fixed, matching: find.text('Always these libraries: All libraries')), findsOneWidget);
    });

    testWidgets('keeps the libraries when the search had libraries of its own', (tester) async {
      await open(tester, scope: LibraryScope.custom(const {alexId}), ownChoice: true);

      expect(fixedIsChosen(tester), isTrue);
      expect(find.descendant(of: fixed, matching: find.text('Always these libraries: Alex Partner')), findsOneWidget);

      await tester.enterText(nameField, 'From Alex');
      await tester.tap(save);
      await tester.pumpAndSettle();

      expect(host(tester).saved!.libraries, CollectionLibraries.fixed(LibraryScope.custom(const {alexId})));
    });

    testWidgets('keeps the libraries when the search chose all libraries for itself', (tester) async {
      await open(tester, ownChoice: true);

      expect(fixedIsChosen(tester), isTrue);
    });

    testWidgets('keeps the libraries when the app-wide choice it used was narrowed', (tester) async {
      await open(tester, scope: const LibraryScope.allPartners());

      expect(fixedIsChosen(tester), isTrue);
      expect(
        find.descendant(of: fixed, matching: find.text('Always these libraries: All partner libraries')),
        findsOneWidget,
      );
    });

    testWidgets('the suggestion can be changed either way before saving', (tester) async {
      await open(tester, scope: LibraryScope.custom(const {alexId, blakeId}), ownChoice: true);
      await tester.tap(follow);
      await tester.pumpAndSettle();
      expect(fixedIsChosen(tester), isFalse);
      await tester.enterText(nameField, 'Following');
      await tester.tap(save);
      await tester.pumpAndSettle();
      expect(host(tester).saved!.libraries, const CollectionLibraries.followApp());

      await tester.tap(find.text('Save search…'));
      await tester.pumpAndSettle();
      await tester.tap(follow);
      await tester.pumpAndSettle();
      await tester.tap(fixed);
      await tester.pumpAndSettle();
      await tester.enterText(nameField, 'Fixed');
      await tester.tap(save);
      await tester.pumpAndSettle();
      expect(host(tester).saved!.libraries, CollectionLibraries.fixed(LibraryScope.custom(const {alexId, blakeId})));
      expect((await app.stored()).map((c) => c.name), ['Following', 'Fixed']);
    });

    testWidgets('cancelling saves nothing and returns nothing', (tester) async {
      await open(tester);
      await tester.enterText(nameField, 'Receipts');

      await tester.tap(find.byKey(const Key('skylab_collection_save_cancel')));
      await tester.pumpAndSettle();

      expect(dialog, findsNothing);
      expect(host(tester).returns, 1);
      expect(host(tester).saved, isNull);
      expect(await app.stored(), isEmpty);
    });

    testWidgets('a failure to save is shown in the dialog, which stays open', (tester) async {
      await open(tester);
      app.store.writeError = const FormatException('disk full');

      await tester.enterText(nameField, 'Receipts');
      await tester.tap(save);
      await tester.pumpAndSettle();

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

    testWidgets('lays out in dark mode at the largest text size without overflow', (tester) async {
      await open(
        tester,
        scope: LibraryScope.custom(const {alexId, blakeId}),
        ownChoice: true,
        theme: ThemeData.dark(useMaterial3: true),
        textScale: 2.5,
      );

      expect(tester.takeException(), isNull);
      expect(dialog, findsOneWidget);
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

    testWidgets('starts from its name and saves the changes to that collection', (tester) async {
      await app.seed([existing, collection(id: 'c-2', name: 'Holidays')]);
      await open(tester, editing: existing, withQuery: newQuery);

      expect(find.text('Save changes'), findsOneWidget);
      expect(
        tester.widget<TextField>(find.descendant(of: nameField, matching: find.byType(TextField))).controller!.text,
        'Receipts',
      );

      await tester.enterText(nameField, 'Invoices');
      await tester.tap(save);
      await tester.pumpAndSettle();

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

    testWidgets('a collection that follows the app keeps following it, even when the app shows fewer libraries', (
      tester,
    ) async {
      await app.seed([existing]);
      await open(tester, editing: existing, withQuery: newQuery, scope: LibraryScope.custom(const {alexId}));

      expect(fixedIsChosen(tester), isFalse);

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

      expect(fixedIsChosen(tester), isTrue);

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

      expect(fixedIsChosen(tester), isTrue);

      await tester.tap(save);
      await tester.pumpAndSettle();
      expect(host(tester).saved!.libraries, CollectionLibraries.fixed(LibraryScope.custom(const {alexId, blakeId})));
    });

    testWidgets('a collection that was deleted meanwhile is not brought back', (tester) async {
      await open(tester, editing: existing, withQuery: newQuery);

      await tester.tap(save);
      await tester.pumpAndSettle();

      expect(find.text('This smart collection no longer exists.'), findsOneWidget);
      expect(dialog, findsOneWidget);
      expect(await app.stored(), isEmpty);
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
