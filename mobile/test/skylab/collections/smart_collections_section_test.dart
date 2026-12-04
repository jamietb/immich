import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/presentation/widgets/images/thumbnail.widget.dart';
import 'package:immich_mobile/skylab/collections/pages/smart_collection.page.dart';
import 'package:immich_mobile/skylab/collections/pages/smart_collections.page.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection_store.dart';
import 'package:immich_mobile/skylab/collections/widgets/smart_collection_cover.dart';
import 'package:immich_mobile/skylab/collections/widgets/smart_collections_section.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';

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

  const section = CustomScrollView(
    slivers: [
      SmartCollectionsSection(),
      SliverToBoxAdapter(child: Text('The albums follow here')),
    ],
  );

  Finder card(String id) => find.byKey(Key('skylab_collection_card_$id'));
  final newAction = find.byKey(const Key('skylab_collection_new'));
  final seeAll = find.byKey(const Key('skylab_collection_see_all'));

  testWidgets('without collections it is one compact line with the "New" action', (tester) async {
    await app.pump(tester, section);

    expect(find.byKey(const Key('skylab_collection_section_empty')), findsOneWidget);
    expect(find.text('Smart collections'), findsOneWidget);
    expect(find.descendant(of: newAction, matching: find.text('New')), findsOneWidget);
    expect(find.byKey(const Key('skylab_collection_section_row')), findsNothing);
    expect(
      tester.getSize(find.byKey(const Key('skylab_collection_section_empty'))).height,
      lessThan(64),
      reason: 'the albums stay at the top of their own tab',
    );
    expect(app.executor.calls, isEmpty);

    await tester.tap(newAction);
    await tester.pumpAndSettle();
    expect(app.newRequests, 1);
  });

  testWidgets('shows a card per collection with what is already known, pinned ones first', (tester) async {
    await app.seed([
      collection(id: 'c-1', name: 'Receipts', cache: cacheOf(12)),
      collection(id: 'c-2', name: 'Holidays', cache: cacheOf(40, exact: false), coverAssetId: 'asset-chosen'),
      collection(id: 'c-3', name: 'Never opened'),
      collection(
        id: 'c-4',
        name: 'Pinned pets',
        pinned: true,
        cache: cacheOf(1, previews: const ['asset-pet']),
      ),
    ]);

    await app.pump(tester, section);

    expect(find.text('Smart collections'), findsOneWidget);
    expect(seeAll, findsOneWidget);
    for (final id in ['c-1', 'c-2', 'c-3', 'c-4']) {
      expect(card(id), findsOneWidget);
    }
    expect(find.descendant(of: card('c-1'), matching: find.text('Receipts')), findsOneWidget);
    expect(find.descendant(of: card('c-1'), matching: find.text('12 items')), findsOneWidget);
    expect(find.descendant(of: card('c-2'), matching: find.text('at least 40 items')), findsOneWidget);
    expect(find.descendant(of: card('c-4'), matching: find.text('1 item')), findsOneWidget);
    expect(
      find.descendant(of: card('c-3'), matching: find.textContaining('item')),
      findsNothing,
      reason: 'an unknown count is not shown as a number',
    );

    // The "New" card leads, then the pinned collection, then the rest in the user's order.
    final lefts = [
      for (final finder in [newAction, card('c-4'), card('c-1'), card('c-2'), card('c-3')])
        tester.getTopLeft(finder).dx,
    ];
    expect(lefts, [...lefts]..sort());

    // Covers: the first result of the last refresh, the user's choice, or a neutral placeholder.
    expect(find.descendant(of: card('c-1'), matching: thumbnailOf('asset-1')), findsOneWidget);
    expect(find.descendant(of: card('c-2'), matching: thumbnailOf('asset-chosen')), findsOneWidget);
    expect(find.descendant(of: card('c-4'), matching: thumbnailOf('asset-pet')), findsOneWidget);
    expect(find.descendant(of: card('c-3'), matching: find.byType(Thumbnail)), findsNothing);

    // Every card carries the marker that tells a smart collection from an album.
    for (final id in ['c-1', 'c-2', 'c-3', 'c-4']) {
      expect(find.descendant(of: card(id), matching: find.byIcon(smartCollectionIcon)), findsOneWidget);
    }
  });

  testWidgets('never starts a search, however long it is on screen', (tester) async {
    await app.seed([
      collection(id: 'c-1', name: 'Receipts'),
      collection(id: 'c-2', name: 'Holidays', cache: cacheOf(3)),
    ]);

    await app.pump(tester, section);
    await tester.pump(const Duration(minutes: 10));
    await tester.drag(find.byKey(const Key('skylab_collection_section_row')), const Offset(-200, 0));
    await tester.pumpAndSettle();

    expect(app.executor.calls, isEmpty);
    expect(app.store.writes, 0, reason: 'showing the section changes nothing');
  });

  testWidgets('a card opens its collection, and only then is a search run', (tester) async {
    await app.seed([collection(id: 'c-1', name: 'Receipts', cache: cacheOf(12))]);
    await app.pump(tester, section);
    expect(app.executor.calls, isEmpty);

    await tester.tap(card('c-1'));
    await tester.pumpAndSettle();

    expect(find.byType(SmartCollectionPage), findsOneWidget);
    expect(app.executor.calls, hasLength(1));
    expect(app.executor.calls.single.query, fileNameQuery('receipt'));
  });

  testWidgets('"See all" opens the full list', (tester) async {
    await app.seed([collection(id: 'c-1', name: 'Receipts')]);
    await app.pump(tester, section);

    await tester.tap(seeAll);
    await tester.pumpAndSettle();

    expect(find.byType(SmartCollectionsPage), findsOneWidget);
    expect(app.executor.calls, isEmpty);
  });

  testWidgets('the "New" card starts a new collection', (tester) async {
    await app.seed([collection(id: 'c-1', name: 'Receipts')]);
    await app.pump(tester, section);

    await tester.tap(newAction);
    await tester.pumpAndSettle();

    expect(app.newRequests, 1);
  });

  testWidgets('without a search screen, "New" asks for a name, saves a collection without conditions and opens it', (
    tester,
  ) async {
    app.realNewFlow = true;
    await app.pump(tester, section);

    await tester.tap(newAction);
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('skylab_collection_save_dialog')), findsOneWidget);

    await tester.enterText(find.byKey(const Key('skylab_collection_name_field')), 'Receipts');
    await tester.tap(find.byKey(const Key('skylab_collection_save')));
    await tester.pumpAndSettle();

    final saved = (await app.stored()).single;
    expect(saved.name, 'Receipts');
    expect(saved.query.isEmpty, isTrue);
    expect(saved.libraries, const CollectionLibraries.followApp());
    expect(tester.widget<SmartCollectionPage>(find.byType(SmartCollectionPage)).collectionId, saved.id);
    expect(find.textContaining('has no conditions yet'), findsOneWidget);
    expect(app.executor.calls, isEmpty, reason: 'a collection without conditions finds nothing, not everything');
  });

  testWidgets('shows the first twelve and leads to the rest', (tester) async {
    await app.seed([for (var i = 1; i <= 15; i++) collection(id: 'c-$i', name: 'Collection $i')]);
    await app.pump(tester, section);

    expect(card('c-12'), findsOneWidget);
    expect(card('c-13'), findsNothing);
    final more = find.byKey(const Key('skylab_collection_more'));
    expect(find.descendant(of: more, matching: find.text('+3')), findsOneWidget);

    await tester.dragUntilVisible(more, find.byKey(const Key('skylab_collection_section_row')), const Offset(-300, 0));
    await tester.pumpAndSettle();
    await tester.tap(more);
    await tester.pumpAndSettle();
    expect(find.byType(SmartCollectionsPage), findsOneWidget);
  });

  testWidgets('shows nothing while signed out', (tester) async {
    await app.seed([collection(id: 'c-1', name: 'Receipts')]);
    await app.pump(tester, section, extra: [skylabAccountKeyProvider.overrideWithValue(null)]);

    expect(find.text('Smart collections'), findsNothing);
    expect(find.text('Receipts'), findsNothing);
    expect(find.text('The albums follow here'), findsOneWidget);
  });

  testWidgets('offers nothing to create when the stored collections cannot be changed', (tester) async {
    app.store.readAnswer = const StoredSmartCollections(problem: SmartCollectionStoreProblem.newerVersion);
    await app.pump(tester, section);

    expect(newAction, findsNothing);
    expect(seeAll, findsOneWidget, reason: 'the list explains what is wrong');
  });

  testWidgets('cards say what they are to a screen reader', (tester) async {
    final handle = tester.ensureSemantics();
    await app.seed([
      collection(id: 'c-1', name: 'Receipts', cache: cacheOf(12)),
      collection(id: 'c-2', name: 'Holidays'),
    ]);
    await app.pump(tester, section);

    expect(find.bySemanticsLabel('Smart collection Receipts, 12 items'), findsOneWidget);
    expect(find.bySemanticsLabel('Smart collection Holidays'), findsOneWidget);
    expect(find.bySemanticsLabel('New smart collection'), findsOneWidget);
    handle.dispose();
  });

  testWidgets('lays out in dark mode at the largest text size without overflow', (tester) async {
    await app.seed([
      collection(id: 'c-1', name: 'A rather long name for a smart collection of receipts', cache: cacheOf(1200)),
      collection(id: 'c-2', name: 'Holidays', cache: cacheOf(40, exact: false)),
    ]);
    await app.pump(tester, section, theme: ThemeData.dark(useMaterial3: true), textScale: 2.5);

    expect(tester.takeException(), isNull);
    expect(card('c-1'), findsOneWidget);
    expect(find.descendant(of: card('c-1'), matching: find.textContaining('200 items')), findsOneWidget);
  });
}
