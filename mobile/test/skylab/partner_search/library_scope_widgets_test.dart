import 'package:easy_localization/easy_localization.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/constants/locales.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/generated/codegen_loader.g.dart';
import 'package:immich_mobile/presentation/pages/search/search.page.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope_store.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/partner_search/widgets/library_scope_picker.dart';
import 'package:immich_mobile/skylab/partner_search/widgets/scoped_search_status.dart';
import 'package:mocktail/mocktail.dart';
import 'package:openapi/api.dart' as api;

import '../../unit/presentation/presentation_context.dart';
import 'helpers.dart';

const serverUrl = 'https://home.example';

/// A partner list the test controls directly, standing in for the synced database.
class FixedDirectory extends LibraryDirectoryNotifier {
  FixedDirectory(this._initial);

  final LibraryDirectory? _initial;

  @override
  LibraryDirectory? build() => _initial;

  @override
  Future<void> refresh() async {}

  void replace(LibraryDirectory directory) => state = directory;
}

/// A router with one page. The search result grid listens for the back button
/// through the app's router, so the page under test needs one above it.
class _SinglePageDelegate extends RouterDelegate<Object> with ChangeNotifier, PopNavigatorRouterDelegateMixin<Object> {
  _SinglePageDelegate(this.child);

  final Widget child;

  @override
  final GlobalKey<NavigatorState> navigatorKey = GlobalKey<NavigatorState>();

  @override
  Widget build(BuildContext context) => Navigator(
    key: navigatorKey,
    pages: [MaterialPage<void>(child: child)],
    onDidRemovePage: (_) {},
  );

  @override
  Future<void> setNewRoutePath(Object configuration) async {}
}

/// Pumps [widget] like `pumpTestWidget`, but with every override in one
/// [ProviderScope]. Riverpod only lets a nested scope override a provider when
/// all of its dependents declare that, which app providers do not.
Future<void> pumpInOneScope(
  WidgetTester tester,
  PresentationContext context,
  Widget widget,
  List<Override> overrides,
) async {
  // An iPhone-sized surface, so the whole sheet is laid out rather than a lazy part of it.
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
      child: ProviderScope(
        overrides: [...context.overrides, ...overrides],
        child: Builder(
          builder: (context) => MaterialApp.router(
            debugShowCheckedModeBanner: false,
            localizationsDelegates: context.localizationDelegates,
            supportedLocales: context.supportedLocales,
            locale: context.locale,
            routerDelegate: _SinglePageDelegate(Scaffold(body: widget)),
            backButtonDispatcher: RootBackButtonDispatcher(),
          ),
        ),
      ),
    ),
  );
  await tester.pumpAndSettle();
}

void main() {
  late PresentationContext context;
  late MemoryLibraryScopeStore store;
  late FixedDirectory directory;

  String me() => context.currentUser.id;
  String accountKey() => libraryScopeAccountKey(serverUrl: serverUrl, userId: me());

  LibraryDirectory directoryWith(Iterable<PartnerLibrary> partners) =>
      LibraryDirectory(ownUserId: me(), partners: partners);

  List<Override> overrides({FakeSearchServer? server}) => [
    skylabLibraryScopeStoreProvider.overrideWithValue(store),
    skylabServerUrlProvider.overrideWithValue(serverUrl),
    skylabLibraryDirectoryProvider.overrideWith(() => directory),
    if (server != null)
      skylabScopedSearchServiceProvider.overrideWithValue(
        ScopedSearchService(
          server.fetch,
          limits: const ScopedSearchLimits(minMatches: 5, maxMetadataPages: 2, maxSmartPages: 2),
        ),
      ),
  ];

  setUp(() async {
    context = await PresentationContext.create();
    registerFallbackValue(AssetVisibility.timeline);
    when(
      () => context.repository.remoteAsset.repo.watchDeletedAssetIds(any(), any()),
    ).thenAnswer((_) => Stream.value(const <String>{}));
    store = MemoryLibraryScopeStore();
    directory = FixedDirectory(
      directoryWith([
        partnerLibrary(alexId, 'Alex Partner'),
        partnerLibrary(blakeId, 'Blake Partner'),
        partnerLibrary(caseyId, 'Casey Hidden', searchable: false),
      ]),
    );
  });

  tearDown(() async => context.dispose());

  final chip = find.byKey(const Key('skylab_library_scope_chip'));
  final apply = find.byKey(const Key('skylab_scope_apply'));
  final banner = find.byKey(const Key('skylab_scope_banner'));
  Finder partnerTile(String id) => find.byKey(Key('skylab_scope_partner_$id'));
  final ownTile = find.byKey(const Key('skylab_scope_own_library'));

  Future<void> pumpControls(WidgetTester tester, {List<Override>? extra}) => pumpInOneScope(
    tester,
    context,
    const CustomScrollView(
      slivers: [
        SliverToBoxAdapter(child: Row(children: [LibraryScopeChip()])),
        LibraryScopeBanner(),
      ],
    ),
    extra ?? overrides(),
  );

  Future<void> openSheet(WidgetTester tester) async {
    await tester.tap(chip);
    await tester.pumpAndSettle();
  }

  /// Scrolls the sheet's list until [finder] is built and visible.
  Future<void> scrollSheetTo(WidgetTester tester, Finder finder) => tester.scrollUntilVisible(
    finder,
    120,
    scrollable: find.descendant(
      of: find.byKey(const Key('skylab_library_scope_list')),
      matching: find.byType(Scrollable),
    ),
  );

  bool isChecked(WidgetTester tester, Finder tile) => tester.widget<CheckboxListTile>(tile).value ?? false;

  group('library picker', () {
    testWidgets('starts on all libraries and lists own and partner libraries by name', (tester) async {
      await pumpControls(tester);
      expect(find.descendant(of: chip, matching: find.text('All libraries')), findsOneWidget);
      expect(banner, findsNothing);

      await openSheet(tester);

      expect(find.text('Search libraries'), findsOneWidget);
      expect(find.text('My library'), findsOneWidget);
      expect(find.text('Alex Partner'), findsOneWidget);
      expect(find.text('Blake Partner'), findsOneWidget);
      expect(find.text('Casey Hidden'), findsOneWidget);
      expect(isChecked(tester, ownTile), isTrue);
      expect(isChecked(tester, partnerTile(alexId)), isTrue);
      expect(isChecked(tester, partnerTile(blakeId)), isTrue);
    });

    testWidgets('a partner not shown in the timeline is listed, explained and cannot be selected', (tester) async {
      await pumpControls(tester);
      await openSheet(tester);

      final casey = tester.widget<CheckboxListTile>(partnerTile(caseyId));
      expect(casey.enabled, isFalse);
      expect(casey.onChanged, isNull);
      expect(casey.value, isFalse);
      expect(find.text('Not searchable: not shown in your timeline'), findsOneWidget);
      await scrollSheetTo(tester, find.textContaining('turn on "Show in timeline"'));
      expect(find.textContaining('turn on "Show in timeline"'), findsOneWidget);
    });

    testWidgets('choosing a single partner applies, shows on the chip and banner, and is remembered', (tester) async {
      await pumpControls(tester);
      await openSheet(tester);

      await tester.tap(ownTile);
      await tester.pumpAndSettle();
      await tester.tap(partnerTile(blakeId));
      await tester.pumpAndSettle();
      expect(isChecked(tester, partnerTile(alexId)), isTrue);
      expect(isChecked(tester, ownTile), isFalse);
      expect(isChecked(tester, partnerTile(blakeId)), isFalse);

      await tester.tap(apply);
      await tester.pumpAndSettle();

      expect(find.descendant(of: chip, matching: find.text('Alex Partner')), findsOneWidget);
      expect(tester.widget<Text>(banner).data, 'Searching in: Alex Partner');
      expect(await store.read(accountKey()), LibraryScope.custom(const {alexId}));
    });

    testWidgets('several partners and my library can be combined', (tester) async {
      await pumpControls(tester);
      await openSheet(tester);
      await tester.tap(partnerTile(blakeId));
      await tester.pumpAndSettle();
      await tester.tap(apply);
      await tester.pumpAndSettle();

      expect(await store.read(accountKey()), LibraryScope.custom({me(), alexId}));
      expect(tester.widget<Text>(banner).data, 'Searching in: My library, Alex Partner');
    });

    testWidgets('the all-partners shortcut excludes my library', (tester) async {
      await pumpControls(tester);
      await openSheet(tester);

      await tester.tap(find.byKey(const Key('skylab_scope_all_partners')));
      await tester.pumpAndSettle();
      expect(isChecked(tester, ownTile), isFalse);
      expect(isChecked(tester, partnerTile(alexId)), isTrue);
      expect(isChecked(tester, partnerTile(blakeId)), isTrue);

      await tester.tap(apply);
      await tester.pumpAndSettle();

      expect(await store.read(accountKey()), const LibraryScope.allPartners());
      expect(tester.widget<Text>(banner).data, 'Searching in: All partner libraries');
    });

    testWidgets('the all-libraries shortcut and the reset buttons return to the default', (tester) async {
      await store.write(accountKey(), LibraryScope.custom(const {alexId}));
      await pumpControls(tester);
      expect(banner, findsOneWidget);

      await openSheet(tester);
      await tester.tap(find.byKey(const Key('skylab_scope_all_libraries')));
      await tester.pumpAndSettle();
      expect(isChecked(tester, ownTile), isTrue);
      await tester.tap(apply);
      await tester.pumpAndSettle();
      expect(await store.read(accountKey()), const LibraryScope.all());
      expect(banner, findsNothing);

      await store.write(accountKey(), LibraryScope.custom(const {alexId}));
      await tester.runAsync(
        () async => tester
            .element(chip)
            .let(ProviderScope.containerOf)
            .read(skylabLibraryScopeProvider.notifier)
            .select(LibraryScope.custom(const {alexId})),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('skylab_scope_banner_reset')));
      await tester.pumpAndSettle();
      expect(await store.read(accountKey()), const LibraryScope.all());
      expect(banner, findsNothing);
    });

    testWidgets('an empty selection cannot be applied', (tester) async {
      await store.write(accountKey(), LibraryScope.custom(const {alexId}));
      await pumpControls(tester);
      await openSheet(tester);

      await tester.tap(partnerTile(alexId));
      await tester.pumpAndSettle();

      await scrollSheetTo(tester, find.byKey(const Key('skylab_scope_select_one')));
      expect(find.byKey(const Key('skylab_scope_select_one')), findsOneWidget);
      expect(tester.widget<ElevatedButton>(apply).onPressed, isNull);
      expect(
        await store.read(accountKey()),
        LibraryScope.custom(const {alexId}),
        reason: 'nothing changes until applied',
      );
    });

    testWidgets('an account with no partners offers only its own library', (tester) async {
      directory = FixedDirectory(directoryWith(const []));
      await pumpControls(tester);
      await openSheet(tester);

      expect(find.text('No searchable partner libraries are shared with you.'), findsOneWidget);
      expect(find.byType(CheckboxListTile), findsOneWidget);
      expect(tester.widget<ChoiceChip>(find.byKey(const Key('skylab_scope_all_partners'))).onSelected, isNull);
    });

    testWidgets('a renamed partner is shown under the new name', (tester) async {
      await store.write(accountKey(), LibraryScope.custom(const {alexId}));
      await pumpControls(tester);
      expect(tester.widget<Text>(banner).data, 'Searching in: Alex Partner');

      directory.replace(
        directoryWith([partnerLibrary(alexId, 'Alexandra Renamed'), partnerLibrary(blakeId, 'Blake Partner')]),
      );
      await tester.pumpAndSettle();

      expect(tester.widget<Text>(banner).data, 'Searching in: Alexandra Renamed');
      expect(await store.read(accountKey()), LibraryScope.custom(const {alexId}));
    });

    testWidgets('a revoked partner leaves the scope with a notice and without widening it', (tester) async {
      await store.write(accountKey(), LibraryScope.custom(const {alexId, blakeId}));
      await pumpControls(tester);
      expect(tester.widget<Text>(banner).data, 'Searching in: Alex Partner, Blake Partner');

      directory.replace(directoryWith([partnerLibrary(blakeId, 'Blake Partner')]));
      await tester.pumpAndSettle();

      expect(tester.widget<Text>(banner).data, 'Searching in: Blake Partner');
      expect(find.byKey(const Key('skylab_scope_removed_notice')), findsOneWidget);
      expect(find.textContaining('Alex Partner'), findsOneWidget);
      expect(await store.read(accountKey()), LibraryScope.custom(const {blakeId}));
    });

    testWidgets('lays out in dark mode at the largest text size without overflow', (tester) async {
      await store.write(accountKey(), LibraryScope.custom(const {alexId, blakeId}));
      await pumpInOneScope(
        tester,
        context,
        Theme(
          data: ThemeData.dark(useMaterial3: true),
          child: const MediaQuery(
            data: MediaQueryData(size: Size(320, 640), textScaler: TextScaler.linear(2.5)),
            child: CustomScrollView(
              slivers: [
                SliverToBoxAdapter(
                  child: SizedBox(
                    height: 120,
                    child: SingleChildScrollView(scrollDirection: Axis.horizontal, child: LibraryScopeChip()),
                  ),
                ),
                LibraryScopeBanner(),
              ],
            ),
          ),
        ),
        overrides(),
      );
      expect(tester.takeException(), isNull);

      await openSheet(tester);
      expect(tester.takeException(), isNull);
      expect(find.text('Search libraries'), findsOneWidget);
    });

    testWidgets('the chip announces the scope to assistive technology', (tester) async {
      final handle = tester.ensureSemantics();
      await store.write(accountKey(), LibraryScope.custom(const {alexId}));
      await pumpControls(tester);

      expect(find.bySemanticsLabel('Search libraries: Alex Partner'), findsOneWidget);
      handle.dispose();
    });
  });

  group('search page', () {
    final searchField = find.byKey(const Key('search_text_field'));

    Future<void> pumpSearchPage(WidgetTester tester, FakeSearchServer server) =>
        pumpInOneScope(tester, context, const SearchPage(), overrides(server: server));

    Future<void> submit(WidgetTester tester, String query) async {
      await tester.enterText(searchField, query);
      await tester.testTextInput.receiveAction(TextInputAction.search);
      await tester.pumpAndSettle();
    }

    List<api.AssetResponseDto> ownedBy(String owner, int count) => [for (var i = 0; i < count; i++) assetDto(owner)];

    testWidgets('the library chip leads the filter row', (tester) async {
      await pumpSearchPage(tester, FakeSearchServer([]));

      expect(find.descendant(of: find.byKey(const Key('search_filter_chip_list')), matching: chip), findsOneWidget);
    });

    testWidgets('changing the scope re-runs the search with the same query', (tester) async {
      final server = FakeSearchServer([]);
      await pumpSearchPage(tester, server);

      await submit(tester, 'beach');
      expect(server.requests, hasLength(1));
      expect(
        find.byKey(const Key('skylab_search_no_result_in_scope')),
        findsNothing,
        reason: 'default scope uses the upstream message',
      );

      await openSheet(tester);
      await tester.tap(ownTile);
      await tester.pumpAndSettle();
      await tester.tap(partnerTile(blakeId));
      await tester.pumpAndSettle();
      await tester.tap(apply);
      await tester.pumpAndSettle();

      expect(server.requests, hasLength(2), reason: 'the scope change triggers a new search');
      expect(server.requests.last.filter, server.requests.first.filter, reason: 'query and filters are kept');
      expect(find.byKey(const Key('skylab_search_no_result_in_scope')), findsOneWidget);
      expect(tester.widget<Text>(banner).data, 'Searching in: Alex Partner');
    });

    testWidgets('an unfinished scan says so and offers to keep searching', (tester) async {
      await store.write(accountKey(), LibraryScope.custom(const {alexId}));
      final server = FakeSearchServer([ownedBy(me(), 10), ownedBy(me(), 10), ownedBy(me(), 10), ownedBy(blakeId, 2)]);
      await pumpSearchPage(tester, server);

      await submit(tester, 'beach');

      expect(find.byKey(const Key('skylab_search_incomplete')), findsOneWidget);
      expect(find.textContaining('20 results'), findsOneWidget);
      expect(find.byKey(const Key('skylab_search_no_result_in_scope')), findsNothing);

      await tester.tap(find.byKey(const Key('skylab_search_status_action')));
      await tester.pumpAndSettle();

      expect(server.requests.map((request) => request.page), [1, 2, 3, 4]);
      expect(
        find.byKey(const Key('skylab_search_no_result_in_scope')),
        findsOneWidget,
        reason: 'now everything was checked',
      );
    });

    testWidgets('a network failure is reported with a retry instead of "no results"', (tester) async {
      final server = FakeSearchServer([ownedBy(me(), 0)], failingPages: {1});
      await pumpSearchPage(tester, server);

      await submit(tester, 'beach');
      expect(find.byKey(const Key('skylab_search_error')), findsOneWidget);

      server.failingPages.clear();
      await tester.tap(find.byKey(const Key('skylab_search_status_action')));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('skylab_search_error')), findsNothing);
      expect(server.requests, hasLength(2));
    });

    testWidgets('a selection that is no longer shared searches nothing and asks to choose again', (tester) async {
      await store.write(accountKey(), LibraryScope.custom(const {alexId}));
      directory = FixedDirectory(directoryWith([partnerLibrary(blakeId, 'Blake Partner')]));
      final server = FakeSearchServer([
        [...ownedBy(me(), 3), ...ownedBy(blakeId, 3)],
      ]);
      await pumpSearchPage(tester, server);

      await submit(tester, 'beach');

      expect(server.requests, isEmpty, reason: 'never falls back to my library or another partner');
      expect(find.byKey(const Key('skylab_search_scope_problem')), findsOneWidget);
      expect(find.text('Choose libraries'), findsOneWidget);
    });
  });
}

extension<T> on T {
  R let<R>(R Function(T) f) => f(this);
}
