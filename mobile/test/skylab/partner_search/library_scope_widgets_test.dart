import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/data/store.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/person.model.dart';
import 'package:immich_mobile/models/server_info/server_features.model.dart';
import 'package:immich_mobile/presentation/pages/search/paginated_search.provider.dart';
import 'package:immich_mobile/presentation/pages/search/search.page.dart';
import 'package:immich_mobile/providers/server_info.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/partner_search/widgets/library_scope_picker.dart';
import 'package:immich_mobile/skylab/partner_search/widgets/scoped_search_status.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/search_executor.dart';
import 'package:immich_mobile/skylab/search/search_session.provider.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/skylab/search/widgets/advanced_filter_sheet.dart';
import 'package:mocktail/mocktail.dart';

import '../library/library_harness.dart';
import 'helpers.dart';

/// A search notifier that starts in a given state, to show the empty states without running a search.
class PresetSearch extends PaginatedSearchNotifier {
  PresetSearch(ScopeWidgetFixture fixture, ScopedSearchStatus status)
    : super(
        SkylabSearchExecutor(server: ScopedSearchService(FakeSearchServer([]).fetch), local: fixture.local),
        fixture.context.repository.remoteAsset.repo,
        ({required bool refreshPartners}) async =>
            resolveLibraryScope(const LibraryScope.all(), ownUserId: fixture.me, directory: null),
        () => const SearchScreenExtras(),
      ) {
    state = SearchState(nextPage: null, skylab: status);
  }
}

/// What a sheet that was opened directly handed back.
class SheetResult {
  LibraryScopeChoice? choice;
  bool closed = false;
}

void main() {
  late ScopeWidgetFixture fixture;

  setUp(() async {
    fixture = await ScopeWidgetFixture.create();
    registerFallbackValue(AssetVisibility.timeline);
    when(
      () => fixture.context.repository.remoteAsset.repo.watchDeletedAssetIds(any(), any()),
    ).thenAnswer((_) => Stream.value(const <String>{}));
  });

  tearDown(() async => fixture.dispose());

  final chip = find.byKey(const Key('skylab_library_scope_chip'));
  final sheetList = find.byKey(const Key('skylab_library_scope_list'));
  final apply = find.byKey(const Key('skylab_scope_apply'));
  final reset = find.byKey(const Key('skylab_scope_reset'));
  final banner = find.byKey(const Key('skylab_scope_banner'));
  final bannerButton = find.byKey(const Key('skylab_scope_banner_reset'));
  final searchOnly = find.byKey(const Key('skylab_scope_search_only'));
  final removedNotice = find.byKey(const Key('skylab_scope_removed_notice'));
  // With the wide test font the sheet's list can be longer than its viewport, so what is in it
  // is looked up whether or not it is scrolled into view, and is brought into view before a tap.
  Finder inSheet(String key) => find.byKey(Key(key), skipOffstage: false);
  Finder sheetText(String text) => find.text(text, skipOffstage: false);
  Finder textIn(Finder parent, String text) =>
      find.descendant(of: parent, matching: sheetText(text), skipOffstage: false);
  final followSwitch = inSheet('skylab_scope_follow_app');
  final allLibrariesChip = inSheet('skylab_scope_all_libraries');
  final onlyOwnChip = inSheet('skylab_scope_only_own');
  final allPartnersChip = inSheet('skylab_scope_all_partners');
  final selectOne = inSheet('skylab_scope_select_one');
  final ownTile = inSheet('skylab_scope_own_library');
  Finder partnerTile(String id) => inSheet('skylab_scope_partner_$id');

  LibraryScope custom(Set<String> ids) => LibraryScope.custom(ids);

  Future<void> pumpControls(WidgetTester tester, {List<Override> more = const [], ThemeData? theme, Widget? wrap}) =>
      pumpInOneScope(
        tester,
        wrap ??
            const CustomScrollView(
              slivers: [
                SliverToBoxAdapter(child: Row(children: [LibraryScopeChip()])),
                LibraryScopeBanner(),
              ],
            ),
        fixture.overrides(more),
        theme: theme,
        surface: tallPhone,
      );

  Future<void> openSheet(WidgetTester tester) async {
    await tester.tap(chip);
    await tester.pumpAndSettle();
  }

  Future<void> tapAndSettle(WidgetTester tester, Finder finder) async {
    await tester.ensureVisible(finder);
    await tester.pumpAndSettle();
    await tester.tap(finder);
    await tester.pumpAndSettle();
  }

  bool isChecked(WidgetTester tester, Finder tile) => tester.widget<CheckboxListTile>(tile).value ?? false;
  bool isSelected(WidgetTester tester, Finder choiceChip) => tester.widget<ChoiceChip>(choiceChip).selected;
  bool isFollowing(WidgetTester tester) => tester.widget<SwitchListTile>(followSwitch).value;
  String chipLabel(WidgetTester tester) =>
      tester.widgetList<Text>(find.descendant(of: chip, matching: find.byType(Text))).first.data!;
  String bannerText(WidgetTester tester) => tester.widget<Text>(banner).data!;

  group('library picker for the search screen', () {
    testWidgets('starts on all libraries and lists own and partner libraries by name', (tester) async {
      await pumpControls(tester);
      expect(chipLabel(tester), tester.t.skylab_scope_all_libraries);
      expect(banner, findsNothing);

      await openSheet(tester);

      expect(find.text(tester.t.skylab_search_libraries_title), findsOneWidget);
      expect(textIn(ownTile, tester.t.skylab_scope_my_library), findsOneWidget);
      expect(textIn(partnerTile(alexId), 'Alex Partner'), findsOneWidget);
      expect(textIn(partnerTile(blakeId), 'Blake Partner'), findsOneWidget);
      expect(textIn(partnerTile(caseyId), 'Casey Hidden'), findsOneWidget);
      expect(isChecked(tester, ownTile), isTrue);
      expect(isChecked(tester, partnerTile(alexId)), isTrue);
      expect(isChecked(tester, partnerTile(blakeId)), isTrue);
      expect(isChecked(tester, partnerTile(caseyId)), isFalse, reason: '"all libraries" does not add a hidden partner');
      expect(fixture.directory.refreshes, 1, reason: 'the sheet asks the server for the current partner list');
      tester.expectEverythingTranslated();
    });

    testWidgets('a partner hidden from the timeline is explained and can be selected like any other', (tester) async {
      await pumpControls(tester);
      await openSheet(tester);

      final casey = tester.widget<CheckboxListTile>(partnerTile(caseyId));
      expect(casey.enabled ?? true, isTrue);
      expect(casey.onChanged, isNotNull);
      expect(textIn(partnerTile(caseyId), tester.t.skylab_scope_not_searchable), findsOneWidget);
      expect(sheetText(tester.t.skylab_scope_not_searchable_help), findsOneWidget);

      await tapAndSettle(tester, partnerTile(caseyId));
      expect(isChecked(tester, partnerTile(caseyId)), isTrue);
      expect(isChecked(tester, ownTile), isTrue, reason: 'the other libraries stay ticked');
      await tapAndSettle(tester, apply);

      expect((await fixture.remembered())!.searchOverride, custom({fixture.me, alexId, blakeId, caseyId}));
      expect(tester.container.read(skylabResolvedScopeProvider).notServerSearchable, {caseyId});
    });

    testWidgets('a hidden partner alone can be the whole choice', (tester) async {
      await pumpControls(tester);
      await openSheet(tester);

      for (final tile in [ownTile, partnerTile(alexId), partnerTile(blakeId), partnerTile(caseyId)]) {
        await tapAndSettle(tester, tile);
      }
      expect(tester.widget<ElevatedButton>(apply).onPressed, isNotNull);
      await tapAndSettle(tester, apply);

      expect((await fixture.remembered())!.searchOverride, custom(const {caseyId}));
      expect(bannerText(tester), tester.t.skylab_scope_banner(libraries: 'Casey Hidden'));
    });

    testWidgets('partners shown in the timeline keep their e-mail address as the second line', (tester) async {
      await pumpControls(tester);
      await openSheet(tester);

      expect(textIn(partnerTile(alexId), 'alex.partner@skylab.test'), findsOneWidget);
      expect(textIn(partnerTile(alexId), tester.t.skylab_scope_not_searchable), findsNothing);
    });

    testWidgets('without a hidden partner the explanation about hidden libraries is not shown', (tester) async {
      fixture.directory = FixedDirectory(fixture.directoryWith([partnerLibrary(alexId, 'Alex Partner')]));
      await pumpControls(tester);
      await openSheet(tester);

      expect(sheetText(tester.t.skylab_scope_not_searchable_help), findsNothing);
      expect(sheetText(tester.t.skylab_scope_not_searchable), findsNothing);
    });

    testWidgets('choosing a single partner applies to the search alone, shows on chip and banner, and is remembered', (
      tester,
    ) async {
      await pumpControls(tester);
      await openSheet(tester);

      await tapAndSettle(tester, ownTile);
      await tapAndSettle(tester, partnerTile(blakeId));
      expect(isChecked(tester, partnerTile(alexId)), isTrue);
      expect(isChecked(tester, ownTile), isFalse);
      expect(isChecked(tester, partnerTile(blakeId)), isFalse);

      await tapAndSettle(tester, apply);

      expect(sheetList, findsNothing);
      expect(chipLabel(tester), 'Alex Partner');
      expect(bannerText(tester), tester.t.skylab_scope_banner(libraries: 'Alex Partner'));
      expect(searchOnly, findsOneWidget);
      expect(await fixture.remembered(), LibraryPreferences(searchOverride: custom(const {alexId})));
      expect(tester.container.read(skylabGlobalScopeProvider).isRestricted, isFalse, reason: 'the app is untouched');
      tester.expectEverythingTranslated();
    });

    testWidgets('several partners and my library can be combined', (tester) async {
      await pumpControls(tester);
      await openSheet(tester);
      await tapAndSettle(tester, partnerTile(blakeId));
      await tapAndSettle(tester, apply);

      expect((await fixture.remembered())!.searchOverride, custom({fixture.me, alexId}));
      expect(
        bannerText(tester),
        tester.t.skylab_scope_banner(libraries: '${tester.t.skylab_scope_my_library}, Alex Partner'),
      );
    });

    testWidgets('the all-partners shortcut excludes my library and hidden partners', (tester) async {
      await pumpControls(tester);
      await openSheet(tester);

      await tapAndSettle(tester, allPartnersChip);
      expect(isSelected(tester, allPartnersChip), isTrue);
      expect(isChecked(tester, ownTile), isFalse);
      expect(isChecked(tester, partnerTile(alexId)), isTrue);
      expect(isChecked(tester, partnerTile(blakeId)), isTrue);
      expect(isChecked(tester, partnerTile(caseyId)), isFalse);

      await tapAndSettle(tester, apply);

      expect((await fixture.remembered())!.searchOverride, const LibraryScope.allPartners());
      expect(bannerText(tester), tester.t.skylab_scope_banner(libraries: tester.t.skylab_scope_all_partners));
    });

    testWidgets('the "My library" shortcut selects my library only', (tester) async {
      await pumpControls(tester);
      await openSheet(tester);
      expect(isSelected(tester, onlyOwnChip), isFalse);

      await tapAndSettle(tester, onlyOwnChip);
      expect(isSelected(tester, onlyOwnChip), isTrue);
      expect(isSelected(tester, allLibrariesChip), isFalse);
      expect(isChecked(tester, ownTile), isTrue);
      for (final id in [alexId, blakeId, caseyId]) {
        expect(isChecked(tester, partnerTile(id)), isFalse);
      }

      await tapAndSettle(tester, apply);

      expect((await fixture.remembered())!.searchOverride, custom({fixture.me}));
      expect(chipLabel(tester), tester.t.skylab_scope_my_library);
    });

    testWidgets('ticking a second library after "My library" leaves the shortcut', (tester) async {
      await pumpControls(tester);
      await openSheet(tester);
      await tapAndSettle(tester, onlyOwnChip);

      await tapAndSettle(tester, partnerTile(alexId));

      expect(isSelected(tester, onlyOwnChip), isFalse);
      expect(isChecked(tester, ownTile), isTrue);
      expect(isChecked(tester, partnerTile(alexId)), isTrue);
    });

    testWidgets('the all-libraries shortcut makes "all libraries" the search screen\'s own choice', (tester) async {
      await fixture.remember(LibraryPreferences(global: custom(const {alexId})));
      await pumpControls(tester);
      await openSheet(tester);

      await tapAndSettle(tester, allLibrariesChip);
      expect(isSelected(tester, allLibrariesChip), isTrue);
      expect(isFollowing(tester), isFalse);
      expect(isChecked(tester, ownTile), isTrue);
      await tapAndSettle(tester, apply);

      expect(
        await fixture.remembered(),
        LibraryPreferences(global: custom(const {alexId}), searchOverride: const LibraryScope.all()),
      );
      expect(chipLabel(tester), tester.t.skylab_scope_all_libraries);
    });

    testWidgets('Reset returns the search to the app-wide choice', (tester) async {
      await fixture.remember(
        LibraryPreferences(global: custom(const {blakeId}), searchOverride: custom(const {alexId})),
      );
      await pumpControls(tester);
      expect(chipLabel(tester), 'Alex Partner');

      await openSheet(tester);
      await tapAndSettle(tester, reset);

      expect(await fixture.remembered(), LibraryPreferences(global: custom(const {blakeId})));
      expect(chipLabel(tester), 'Blake Partner', reason: 'the search follows the app again');
      expect(searchOnly, findsNothing);
    });

    testWidgets('an empty selection cannot be applied', (tester) async {
      await fixture.remember(LibraryPreferences(searchOverride: custom(const {alexId})));
      await pumpControls(tester);
      await openSheet(tester);

      await tapAndSettle(tester, partnerTile(alexId));

      expect(tester.widget<Text>(selectOne).data, tester.t.skylab_scope_select_one);
      expect(tester.widget<ElevatedButton>(apply).onPressed, isNull);
      expect(
        (await fixture.remembered())!.searchOverride,
        custom(const {alexId}),
        reason: 'nothing changes until applied',
      );
    });

    testWidgets('a restricted choice explains how smart search treats it', (tester) async {
      await pumpControls(tester);
      await openSheet(tester);
      expect(sheetText(tester.t.skylab_scope_smart_note), findsNothing);

      await tapAndSettle(tester, ownTile);

      expect(sheetText(tester.t.skylab_scope_smart_note), findsOneWidget);
    });

    testWidgets('an account with no partners offers only its own library', (tester) async {
      fixture.directory = FixedDirectory(fixture.directoryWith(const []));
      await pumpControls(tester);
      await openSheet(tester);

      expect(sheetText(tester.t.skylab_scope_no_partner_shares), findsOneWidget);
      expect(find.byType(CheckboxListTile, skipOffstage: false), findsOneWidget);
      expect(tester.widget<ChoiceChip>(allPartnersChip).onSelected, isNull);
      expect(tester.widget<ChoiceChip>(onlyOwnChip).onSelected, isNotNull);
      tester.expectEverythingTranslated();
    });

    testWidgets('with only a hidden partner, "all partners" is not on offer but the partner is', (tester) async {
      fixture.directory = FixedDirectory(
        fixture.directoryWith([partnerLibrary(caseyId, 'Casey Hidden', inTimeline: false)]),
      );
      await pumpControls(tester);
      await openSheet(tester);

      expect(tester.widget<ChoiceChip>(allPartnersChip).onSelected, isNull);
      expect(tester.widget<CheckboxListTile>(partnerTile(caseyId)).onChanged, isNotNull);
      expect(sheetText(tester.t.skylab_scope_no_partner_shares), findsNothing);
    });

    testWidgets('a share that was added a moment ago is offered once the server has been asked', (tester) async {
      fixture.directory = FixedDirectory(fixture.directoryWith([partnerLibrary(alexId, 'Alex Partner')]))
        ..onRefresh = () =>
            fixture.directoryWith([partnerLibrary(alexId, 'Alex Partner'), partnerLibrary(blakeId, 'Blake Partner')]);
      await pumpControls(tester);

      await openSheet(tester);

      expect(partnerTile(blakeId), findsOneWidget);
    });

    /// Chip and banner on a narrow screen in dark mode at the largest text size.
    Future<void> pumpAtLargestTextSize(WidgetTester tester) => pumpControls(
      tester,
      theme: ThemeData.dark(useMaterial3: true),
      wrap: const MediaQuery(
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
    );

    testWidgets('lays out in dark mode at the largest text size without overflow', (tester) async {
      await fixture.remember(LibraryPreferences(global: custom(const {alexId, blakeId})));
      await pumpAtLargestTextSize(tester);
      expect(banner, findsOneWidget);
      expect(tester.takeException(), isNull);

      await openSheet(tester);
      expect(tester.takeException(), isNull);
      expect(find.text(tester.t.skylab_search_libraries_title), findsOneWidget);
    });

    testWidgets('the banner of a choice of the search\'s own lays out at the largest text size without overflow', (
      tester,
    ) async {
      await fixture.remember(LibraryPreferences(searchOverride: custom(const {alexId, blakeId})));
      await pumpAtLargestTextSize(tester);

      expect(searchOnly, findsOneWidget);
      expect(tester.takeException(), isNull);
    });

    testWidgets('dismissing the sheet changes nothing and raises no error', (tester) async {
      await fixture.remember(LibraryPreferences(searchOverride: custom(const {alexId})));
      await pumpControls(tester);
      await openSheet(tester);
      await tapAndSettle(tester, partnerTile(blakeId));

      await tester.dismissSheet();

      expect(tester.takeException(), isNull);
      expect(sheetList, findsNothing);
      expect(chipLabel(tester), 'Alex Partner');
      expect((await fixture.remembered())!.searchOverride, custom(const {alexId}));
    });
  });

  group('"Same as the rest of the app"', () {
    testWidgets('is on while the search has no choice of its own, and shows what the app covers', (tester) async {
      await fixture.remember(LibraryPreferences(global: custom(const {alexId})));
      await pumpControls(tester);
      await openSheet(tester);

      expect(isFollowing(tester), isTrue);
      expect(textIn(followSwitch, tester.t.skylab_scope_follow_app), findsOneWidget);
      expect(textIn(followSwitch, tester.t.skylab_scope_follow_app_now(libraries: 'Alex Partner')), findsOneWidget);
      expect(isChecked(tester, partnerTile(alexId)), isTrue, reason: 'the boxes show the app-wide choice');
      expect(isChecked(tester, ownTile), isFalse);
      expect(isSelected(tester, allLibrariesChip), isFalse);
      tester.expectEverythingTranslated();
    });

    testWidgets('applying while it is on stores no choice for the search', (tester) async {
      await fixture.remember(LibraryPreferences(global: custom(const {alexId})));
      await pumpControls(tester);
      await openSheet(tester);

      await tapAndSettle(tester, apply);

      expect(await fixture.remembered(), LibraryPreferences(global: custom(const {alexId})));
      expect(tester.container.read(skylabSearchOverridesGlobalProvider), isFalse);
      expect(searchOnly, findsNothing);
    });

    testWidgets('ticking a library switches it off and starts from what the app covers', (tester) async {
      await fixture.remember(LibraryPreferences(global: custom(const {alexId})));
      await pumpControls(tester);
      await openSheet(tester);

      await tapAndSettle(tester, partnerTile(blakeId));
      expect(isFollowing(tester), isFalse);
      expect(isChecked(tester, partnerTile(alexId)), isTrue);
      expect(isChecked(tester, partnerTile(blakeId)), isTrue);
      await tapAndSettle(tester, apply);

      expect(
        await fixture.remembered(),
        LibraryPreferences(global: custom(const {alexId}), searchOverride: custom(const {alexId, blakeId})),
      );
      expect(searchOnly, findsOneWidget);
    });

    testWidgets('switching it off by hand makes the current libraries the search\'s own choice', (tester) async {
      await fixture.remember(LibraryPreferences(global: custom(const {alexId})));
      await pumpControls(tester);
      await openSheet(tester);

      await tapAndSettle(tester, followSwitch);
      expect(isFollowing(tester), isFalse);
      await tapAndSettle(tester, apply);

      expect((await fixture.remembered())!.searchOverride, custom(const {alexId}));
      expect((await fixture.remembered())!.global, custom(const {alexId}));
    });

    testWidgets('is off while the search has its own choice; switching it on returns to the app', (tester) async {
      await fixture.remember(
        LibraryPreferences(global: custom(const {blakeId}), searchOverride: custom(const {alexId})),
      );
      await pumpControls(tester);
      await openSheet(tester);

      expect(isFollowing(tester), isFalse);
      expect(isChecked(tester, partnerTile(alexId)), isTrue);
      expect(isChecked(tester, partnerTile(blakeId)), isFalse);

      await tapAndSettle(tester, followSwitch);
      expect(isFollowing(tester), isTrue);
      expect(isChecked(tester, partnerTile(blakeId)), isTrue, reason: 'now showing the app-wide choice');
      expect(isChecked(tester, partnerTile(alexId)), isFalse);
      await tapAndSettle(tester, apply);

      expect(await fixture.remembered(), LibraryPreferences(global: custom(const {blakeId})));
      expect(chipLabel(tester), 'Blake Partner');
    });

    testWidgets('can be applied even when the app-wide choice itself cannot be used', (tester) async {
      await fixture.remember(const LibraryPreferences(global: LibraryScope.allPartners()));
      fixture.directory = FixedDirectory(fixture.directoryWith(const []));
      await pumpControls(tester);
      await openSheet(tester);

      expect(isFollowing(tester), isTrue);
      expect(selectOne, findsNothing, reason: 'the complaint is about a selection, and there is none here');
      expect(tester.widget<ElevatedButton>(apply).onPressed, isNotNull);
    });

    testWidgets('is not offered for the app-wide choice', (tester) async {
      await pumpInOneScope(
        tester,
        const CustomScrollView(
          slivers: [
            SliverAppBar(actions: [AppLibraryScopeButton()]),
          ],
        ),
        fixture.overrides(),
        surface: tallPhone,
      );

      await tapAndSettle(tester, find.byKey(const Key('skylab_app_scope_button')));

      expect(sheetList, findsOneWidget);
      expect(followSwitch, findsNothing);
    });
  });

  group('the sheet on its own', () {
    /// Opens the sheet through [showLibraryScopeSheet], as a caller other than the search screen would.
    Future<SheetResult> openStandaloneSheet(
      WidgetTester tester, {
      required LibraryScope initial,
      bool offerFollowGlobal = false,
      bool followsGlobal = false,
    }) async {
      final result = SheetResult();
      await pumpInOneScope(
        tester,
        Builder(
          builder: (context) => Center(
            child: TextButton(
              key: const Key('open'),
              onPressed: () async {
                result.choice = await showLibraryScopeSheet(
                  context,
                  title: 'Libraries of this collection',
                  initial: initial,
                  offerFollowGlobal: offerFollowGlobal,
                  followsGlobal: followsGlobal,
                );
                result.closed = true;
              },
              child: const Text('open'),
            ),
          ),
        ),
        fixture.overrides(),
        surface: tallPhone,
      );
      await tapAndSettle(tester, find.byKey(const Key('open')));
      return result;
    }

    testWidgets('shows the given title and the given libraries, and returns the choice without storing it', (
      tester,
    ) async {
      final result = await openStandaloneSheet(tester, initial: custom(const {blakeId}));

      expect(find.text('Libraries of this collection'), findsOneWidget);
      expect(isChecked(tester, partnerTile(blakeId)), isTrue);
      expect(isChecked(tester, ownTile), isFalse);
      expect(followSwitch, findsNothing);
      expect(result.closed, isFalse);

      await tapAndSettle(tester, partnerTile(caseyId));
      await tapAndSettle(tester, apply);

      expect(result.closed, isTrue);
      expect(result.choice!.scope, custom(const {blakeId, caseyId}));
      expect(result.choice!.followsGlobal, isFalse);
      expect(await fixture.remembered(), isNull, reason: 'the sheet itself stores nothing');
    });

    testWidgets('Reset returns "all libraries" where there is no app-wide choice to follow', (tester) async {
      final result = await openStandaloneSheet(tester, initial: custom(const {blakeId}));

      await tapAndSettle(tester, reset);

      expect(result.choice!.scope, const LibraryScope.all());
      expect(result.choice!.followsGlobal, isFalse);
    });

    testWidgets('Reset returns "same as the app" where that is offered', (tester) async {
      final result = await openStandaloneSheet(tester, initial: custom(const {blakeId}), offerFollowGlobal: true);
      expect(isFollowing(tester), isFalse);

      await tapAndSettle(tester, reset);

      expect(result.closed, isTrue);
      expect(result.choice!.scope, isNull);
      expect(result.choice!.followsGlobal, isTrue);
    });

    testWidgets('following the app is only possible where it is offered', (tester) async {
      final result = await openStandaloneSheet(tester, initial: custom(const {blakeId}), followsGlobal: true);

      expect(followSwitch, findsNothing);
      expect(isChecked(tester, partnerTile(blakeId)), isTrue, reason: 'the given libraries, not the app\'s');
      await tapAndSettle(tester, apply);

      expect(result.choice!.scope, custom(const {blakeId}));
    });

    testWidgets('a library that is no longer shared is dropped from what is returned', (tester) async {
      final result = await openStandaloneSheet(tester, initial: custom(const {blakeId, evanId}));

      await tapAndSettle(tester, apply);

      expect(result.choice!.scope, custom(const {blakeId}));
    });

    testWidgets('a selection of libraries that are all gone cannot be applied', (tester) async {
      await openStandaloneSheet(tester, initial: custom(const {evanId}));

      expect(tester.widget<ElevatedButton>(apply).onPressed, isNull);
      expect(selectOne, findsOneWidget);
    });

    testWidgets('"all libraries" is returned as such, not as a list of today\'s libraries', (tester) async {
      final result = await openStandaloneSheet(tester, initial: custom(const {blakeId}));

      await tapAndSettle(tester, allLibrariesChip);
      await tapAndSettle(tester, apply);

      expect(result.choice!.scope, const LibraryScope.all());
    });
  });

  group('library chip', () {
    testWidgets('shows the app-wide choice while the search follows it', (tester) async {
      await fixture.remember(LibraryPreferences(global: custom(const {alexId})));
      await pumpControls(tester);

      expect(chipLabel(tester), 'Alex Partner');
    });

    testWidgets('shows the search\'s own choice when it has one', (tester) async {
      await fixture.remember(
        LibraryPreferences(global: custom(const {alexId}), searchOverride: custom(const {blakeId})),
      );
      await pumpControls(tester);

      expect(chipLabel(tester), 'Blake Partner');
    });

    testWidgets('shortens a long list of libraries', (tester) async {
      await fixture.remember(LibraryPreferences(searchOverride: custom({fixture.me, alexId, blakeId, caseyId})));
      await pumpControls(tester);

      expect(
        chipLabel(tester),
        tester.t.skylab_scope_and_more(libraries: '${tester.t.skylab_scope_my_library}, Alex Partner', count: 2),
      );
    });

    testWidgets('counts libraries it cannot name yet, while the partner list is loading', (tester) async {
      await fixture.remember(LibraryPreferences(searchOverride: custom(const {alexId, blakeId})));
      fixture.directory = FixedDirectory(null);
      await pumpControls(tester);

      expect(chipLabel(tester), tester.t.skylab_scope_library_count(count: 2));
    });

    testWidgets('names a partner by e-mail address when the name is empty', (tester) async {
      await fixture.remember(LibraryPreferences(searchOverride: custom(const {alexId})));
      fixture.directory = FixedDirectory(
        fixture.directoryWith([PartnerLibrary(user: testUser(alexId, ' '), inTimeline: true)]),
      );
      await pumpControls(tester);

      expect(chipLabel(tester), testUser(alexId, ' ').email);
    });

    testWidgets('announces the libraries to assistive technology', (tester) async {
      final handle = tester.ensureSemantics();
      await fixture.remember(LibraryPreferences(searchOverride: custom(const {alexId})));
      await pumpControls(tester);
      final label = tester.t.skylab_scope_chip_semantics(libraries: 'Alex Partner');

      expect(label, isNot(contains('skylab_')));
      expect(find.bySemanticsLabel(label), findsOneWidget);
      handle.dispose();
    });

    testWidgets('names the libraries of a list', (tester) async {
      await pumpControls(tester);
      final context = tester.element(chip);
      final directory = tester.container.read(skylabLibraryDirectoryProvider);

      expect(libraryNames(context, const [alexId, caseyId], directory: directory), 'Alex Partner, Casey Hidden');
      expect(
        libraryNames(context, const [alexId, evanId, 'another-stranger'], directory: directory),
        'Alex Partner, ${tester.t.skylab_scope_library_count(count: 2)}',
      );
      expect(libraryNames(context, const [alexId], directory: null), tester.t.skylab_scope_library_count(count: 1));
      expect(libraryNames(context, const <String>[], directory: directory), '');
    });
  });

  group('banner on the search screen', () {
    testWidgets('is absent while the search covers everything', (tester) async {
      await pumpControls(tester);

      expect(banner, findsNothing);
      expect(bannerButton, findsNothing);
      expect(searchOnly, findsNothing);
    });

    testWidgets('an app-wide restriction is shown as such, and its button opens the choice for the search', (
      tester,
    ) async {
      await fixture.remember(LibraryPreferences(global: custom(const {alexId})));
      await pumpControls(tester);

      expect(bannerText(tester), tester.t.skylab_scope_banner(libraries: 'Alex Partner'));
      expect(searchOnly, findsNothing, reason: 'this restriction is the app\'s');
      expect(find.descendant(of: bannerButton, matching: find.text(tester.t.skylab_scope_change)), findsOneWidget);

      await tapAndSettle(tester, bannerButton);

      expect(sheetList, findsOneWidget);
      expect(find.text(tester.t.skylab_search_libraries_title), findsOneWidget);
      expect(isFollowing(tester), isTrue);
      expect(await fixture.remembered(), LibraryPreferences(global: custom(const {alexId})), reason: 'nothing yet');
      tester.expectEverythingTranslated();
    });

    testWidgets('a choice of the search\'s own says so, and its button returns to the app-wide choice', (tester) async {
      await fixture.remember(LibraryPreferences(searchOverride: custom(const {alexId})));
      await pumpControls(tester);

      expect(bannerText(tester), tester.t.skylab_scope_banner(libraries: 'Alex Partner'));
      expect(tester.widget<Text>(searchOnly).data, tester.t.skylab_scope_search_only);
      expect(
        find.descendant(of: bannerButton, matching: find.text(tester.t.skylab_scope_use_app_setting)),
        findsOneWidget,
      );

      await tapAndSettle(tester, bannerButton);

      expect(sheetList, findsNothing, reason: 'no sheet: one tap goes back');
      expect(banner, findsNothing);
      expect(await fixture.remembered(), const LibraryPreferences());
      expect(chipLabel(tester), tester.t.skylab_scope_all_libraries);
    });

    testWidgets('returning to a restricted app-wide choice keeps a banner, now the app\'s', (tester) async {
      await fixture.remember(
        LibraryPreferences(global: custom(const {blakeId}), searchOverride: custom(const {alexId})),
      );
      await pumpControls(tester);

      await tapAndSettle(tester, bannerButton);

      expect(bannerText(tester), tester.t.skylab_scope_banner(libraries: 'Blake Partner'));
      expect(searchOnly, findsNothing);
      expect(await fixture.remembered(), LibraryPreferences(global: custom(const {blakeId})));
    });

    testWidgets('searching everything while the app is narrower is announced too', (tester) async {
      await fixture.remember(
        LibraryPreferences(global: custom(const {alexId}), searchOverride: const LibraryScope.all()),
      );
      await pumpControls(tester);

      expect(bannerText(tester), tester.t.skylab_scope_banner(libraries: tester.t.skylab_scope_all_libraries));
      expect(searchOnly, findsOneWidget);

      await tapAndSettle(tester, bannerButton);

      expect(bannerText(tester), tester.t.skylab_scope_banner(libraries: 'Alex Partner'));
      expect(searchOnly, findsNothing);
    });

    testWidgets('searching everything while the app shows everything needs no banner', (tester) async {
      await fixture.remember(const LibraryPreferences(searchOverride: LibraryScope.all()));
      await pumpControls(tester);

      expect(banner, findsNothing);
    });

    testWidgets('a renamed partner is shown under the new name', (tester) async {
      await fixture.remember(LibraryPreferences(searchOverride: custom(const {alexId})));
      await pumpControls(tester);
      expect(bannerText(tester), tester.t.skylab_scope_banner(libraries: 'Alex Partner'));

      fixture.directory.replace(
        fixture.directoryWith([partnerLibrary(alexId, 'Alexandra Renamed'), partnerLibrary(blakeId, 'Blake Partner')]),
      );
      await tester.pumpAndSettle();

      expect(bannerText(tester), tester.t.skylab_scope_banner(libraries: 'Alexandra Renamed'));
      expect((await fixture.remembered())!.searchOverride, custom(const {alexId}));
      expect(removedNotice, findsNothing);
    });

    testWidgets('a revoked partner leaves the scope with a notice and without widening it', (tester) async {
      await fixture.remember(LibraryPreferences(searchOverride: custom(const {alexId, blakeId})));
      await pumpControls(tester);
      expect(bannerText(tester), tester.t.skylab_scope_banner(libraries: 'Alex Partner, Blake Partner'));

      fixture.directory.replace(fixture.directoryWith([partnerLibrary(blakeId, 'Blake Partner')]));
      await tester.pumpAndSettle();

      expect(bannerText(tester), tester.t.skylab_scope_banner(libraries: 'Blake Partner'));
      expect(tester.widget<Text>(removedNotice).data, tester.t.skylab_scope_removed_notice(libraries: 'Alex Partner'));
      expect((await fixture.remembered())!.searchOverride, custom(const {blakeId}));

      await tapAndSettle(tester, find.byTooltip(tester.t.close));
      expect(removedNotice, findsNothing);
      expect(banner, findsOneWidget);
    });

    testWidgets('when every chosen library is gone the banner says "no libraries", not something wider', (
      tester,
    ) async {
      await fixture.remember(LibraryPreferences(searchOverride: custom(const {alexId})));
      await pumpControls(tester);

      fixture.directory.replace(fixture.directoryWith([partnerLibrary(blakeId, 'Blake Partner')]));
      await tester.pumpAndSettle();

      expect(bannerText(tester), tester.t.skylab_scope_banner(libraries: tester.t.skylab_scope_none_selected));
      expect(chipLabel(tester), tester.t.skylab_scope_none_selected);
      expect(removedNotice, findsOneWidget);
      expect((await fixture.remembered())!.searchOverride, custom(const {}));
    });

    testWidgets('a removal from the app-wide choice is reported here even when the search covers everything', (
      tester,
    ) async {
      await fixture.remember(
        LibraryPreferences(global: custom(const {alexId, blakeId}), searchOverride: const LibraryScope.all()),
      );
      await pumpControls(tester);

      fixture.directory.replace(fixture.directoryWith([partnerLibrary(blakeId, 'Blake Partner')]));
      await tester.pumpAndSettle();

      expect(removedNotice, findsOneWidget);
    });
  });

  group('while a saved search is being edited', () {
    void edit(WidgetTester tester, LibraryScope? fixed) =>
        tester.container.read(skylabEditedSearchScopeProvider.notifier).state = EditedSearchScope(fixed);

    testWidgets('chip and banner show the saved search\'s libraries', (tester) async {
      await fixture.remember(LibraryPreferences(searchOverride: custom(const {alexId})));
      await pumpControls(tester);

      edit(tester, custom(const {blakeId}));
      await tester.pumpAndSettle();

      expect(chipLabel(tester), 'Blake Partner');
      expect(bannerText(tester), tester.t.skylab_scope_banner(libraries: 'Blake Partner'));
      expect(searchOnly, findsOneWidget);
    });

    testWidgets('a saved search that follows the app shows the app-wide choice, not the search screen\'s own', (
      tester,
    ) async {
      await fixture.remember(
        LibraryPreferences(global: custom(const {caseyId}), searchOverride: custom(const {alexId})),
      );
      await pumpControls(tester);

      edit(tester, null);
      await tester.pumpAndSettle();

      expect(chipLabel(tester), 'Casey Hidden');
      expect(searchOnly, findsNothing);
    });

    testWidgets('a choice in the sheet belongs to the saved search and nothing is stored', (tester) async {
      final stored = LibraryPreferences(searchOverride: custom(const {alexId}));
      await fixture.remember(stored);
      await pumpControls(tester);
      edit(tester, custom(const {blakeId}));
      await tester.pumpAndSettle();

      await openSheet(tester);
      expect(isFollowing(tester), isFalse);
      expect(isChecked(tester, partnerTile(blakeId)), isTrue);
      await tapAndSettle(tester, partnerTile(caseyId));
      await tapAndSettle(tester, apply);

      expect(
        tester.container.read(skylabEditedSearchScopeProvider),
        EditedSearchScope(custom(const {blakeId, caseyId})),
      );
      expect(await fixture.remembered(), stored);
      expect(tester.container.read(skylabLibraryPrefsProvider).prefs, stored);
    });

    testWidgets('the banner\'s button makes the saved search follow the app, and stores nothing', (tester) async {
      final stored = LibraryPreferences(searchOverride: custom(const {alexId}));
      await fixture.remember(stored);
      await pumpControls(tester);
      edit(tester, custom(const {blakeId}));
      await tester.pumpAndSettle();

      await tapAndSettle(tester, bannerButton);

      expect(tester.container.read(skylabEditedSearchScopeProvider), const EditedSearchScope(null));
      expect(await fixture.remembered(), stored);
      expect(banner, findsNothing, reason: 'the app shows everything');
    });
  });

  group('what the result area says', () {
    var continued = 0;

    Future<void> pumpEmptyState(WidgetTester tester, ScopedSearchStatus status) {
      continued = 0;
      return pumpControls(
        tester,
        more: [paginatedSearchProvider.overrideWith((ref) => PresetSearch(fixture, status))],
        wrap: CustomScrollView(
          slivers: [
            const SliverToBoxAdapter(child: Row(children: [LibraryScopeChip()])),
            const LibraryScopeBanner(),
            ScopedSearchEmptyState(
              fallback: const SliverToBoxAdapter(child: Text('upstream: no results', key: Key('upstream_no_results'))),
              onContinue: () => continued++,
            ),
          ],
        ),
      );
    }

    final scopeProblem = find.byKey(const Key('skylab_search_scope_problem'));
    final searchError = find.byKey(const Key('skylab_search_error'));
    final incomplete = find.byKey(const Key('skylab_search_incomplete'));
    final nothingInScope = find.byKey(const Key('skylab_search_no_result_in_scope'));
    final upstream = find.byKey(const Key('upstream_no_results'));
    final action = find.byKey(const Key('skylab_search_status_action'));

    testWidgets('with no fork feature in use: upstream\'s own "no results"', (tester) async {
      await pumpEmptyState(tester, const ScopedSearchStatus(lastStop: ScopedSearchStop.exhausted));

      expect(upstream, findsOneWidget);
      for (final finder in [scopeProblem, searchError, incomplete, nothingInScope, action]) {
        expect(finder, findsNothing);
      }
    });

    testWidgets('nothing in the chosen libraries: says so, with nothing to press', (tester) async {
      await pumpEmptyState(
        tester,
        const ScopedSearchStatus(lastStop: ScopedSearchStop.exhausted, restricted: true, local: true, total: 0),
      );

      expect(
        find.descendant(of: nothingInScope, matching: find.text(tester.t.skylab_search_no_result_in_scope)),
        findsOneWidget,
      );
      expect(upstream, findsNothing);
      expect(action, findsNothing);
      tester.expectEverythingTranslated();
    });

    testWidgets('a scan that stopped at its budget: how many were checked, and "keep searching"', (tester) async {
      await pumpEmptyState(
        tester,
        const ScopedSearchStatus(lastStop: ScopedSearchStop.budget, restricted: true, scanned: 2000),
      );

      expect(
        find.descendant(of: incomplete, matching: find.text(tester.t.skylab_search_incomplete(count: 2000))),
        findsOneWidget,
      );
      expect(find.descendant(of: action, matching: find.text(tester.t.skylab_search_keep_searching)), findsOneWidget);
      expect(nothingInScope, findsNothing, reason: 'more matches may exist');

      await tapAndSettle(tester, action);
      expect(continued, 1);
      tester.expectEverythingTranslated();
    });

    testWidgets('a smart scan that stopped at its budget explains the ranking', (tester) async {
      await pumpEmptyState(
        tester,
        const ScopedSearchStatus(lastStop: ScopedSearchStop.budget, restricted: true, smart: true, scanned: 1000),
      );

      expect(
        find.descendant(of: incomplete, matching: find.text(tester.t.skylab_search_incomplete_smart(count: 1000))),
        findsOneWidget,
      );
    });

    testWidgets('a failed search: an error with a retry, never "no results"', (tester) async {
      await pumpEmptyState(tester, const ScopedSearchStatus(lastStop: ScopedSearchStop.error));

      expect(find.descendant(of: searchError, matching: find.text(tester.t.skylab_search_error)), findsOneWidget);
      expect(find.descendant(of: action, matching: find.text(tester.t.retry)), findsOneWidget);
      expect(upstream, findsNothing);
      expect(nothingInScope, findsNothing);

      await tapAndSettle(tester, action);
      expect(continued, 1);
    });

    testWidgets('a failed search in chosen libraries is an error too, not "nothing in these libraries"', (
      tester,
    ) async {
      await pumpEmptyState(
        tester,
        const ScopedSearchStatus(lastStop: ScopedSearchStop.error, restricted: true, local: true),
      );

      expect(searchError, findsOneWidget);
      expect(nothingInScope, findsNothing);
    });

    testWidgets('libraries that are no longer shared: says the selection was not widened and offers two ways out', (
      tester,
    ) async {
      await fixture.remember(LibraryPreferences(searchOverride: custom(const {})));
      await pumpEmptyState(tester, const ScopedSearchStatus(restricted: true, problem: ScopeProblem.nothingSelected));

      expect(find.descendant(of: scopeProblem, matching: find.text(tester.t.skylab_scope_empty)), findsOneWidget);
      expect(find.descendant(of: action, matching: find.text(tester.t.skylab_scope_choose)), findsOneWidget);
      expect(
        find.descendant(
          of: scopeProblem,
          matching: find.widgetWithText(OutlinedButton, tester.t.skylab_scope_all_libraries),
        ),
        findsOneWidget,
      );
      expect(upstream, findsNothing);
      tester.expectEverythingTranslated();

      await tapAndSettle(tester, action);
      expect(sheetList, findsOneWidget, reason: '"Choose libraries" opens the sheet');
      expect(continued, 0);
    });

    testWidgets('"All libraries" in that state makes the search cover everything, as its own choice', (tester) async {
      await fixture.remember(LibraryPreferences(global: custom(const {blakeId}), searchOverride: custom(const {})));
      await pumpEmptyState(tester, const ScopedSearchStatus(restricted: true, problem: ScopeProblem.nothingSelected));

      await tapAndSettle(tester, find.widgetWithText(OutlinedButton, tester.t.skylab_scope_all_libraries));

      expect(
        await fixture.remembered(),
        LibraryPreferences(global: custom(const {blakeId}), searchOverride: const LibraryScope.all()),
      );
    });

    testWidgets('"all partners" without a partner in the timeline: says that', (tester) async {
      await pumpEmptyState(tester, const ScopedSearchStatus(restricted: true, problem: ScopeProblem.noPartners));

      expect(find.descendant(of: scopeProblem, matching: find.text(tester.t.skylab_scope_no_partners)), findsOneWidget);
      expect(action, findsOneWidget);
    });

    group('albums the search names that are gone', () {
      const holiday = NamedRef(id: 'a1', name: 'Holiday 2024');
      const camp = NamedRef(id: 'gone-1', name: 'Summer camp');
      const drafts = NamedRef(id: 'gone-2', name: 'Drafts');
      final albumGone = find.byKey(const Key('skylab_search_album_gone'));

      /// The empty state for a search limited to [included] of which [gone] no longer exist.
      Future<void> pumpFor(
        WidgetTester tester, {
        required List<NamedRef> included,
        List<NamedRef> excluded = const [],
        required Set<String> gone,
        ScopedSearchStop stop = ScopedSearchStop.exhausted,
        ScopeProblem problem = ScopeProblem.none,
      }) async {
        continued = 0;
        await pumpControls(
          tester,
          more: [
            paginatedSearchProvider.overrideWith(
              (ref) => PresetSearch(
                fixture,
                ScopedSearchStatus(
                  lastStop: stop,
                  restricted: true,
                  local: true,
                  total: 0,
                  problem: problem,
                  unavailableAlbumIds: gone,
                ),
              ),
            ),
            Store.people.all().overrideWith((ref) => Stream.value(const <Person>[])),
          ],
          wrap: CustomScrollView(
            slivers: [
              ScopedSearchEmptyState(
                fallback: const SliverToBoxAdapter(
                  child: Text('upstream: no results', key: Key('upstream_no_results')),
                ),
                onContinue: () => continued++,
              ),
            ],
          ),
        );
        tester.container
            .read(skylabSearchExtrasProvider.notifier)
            .setCriteria(
              AdvancedCriteria(
                organisation: OrganisationCriteria(albumsAny: included, albumsNone: excluded),
              ),
            );
        await tester.pumpAndSettle();
      }

      testWidgets('every album the search is limited to: says that, not "no results"', (tester) async {
        await pumpFor(tester, included: const [camp], excluded: const [holiday], gone: const {'gone-1'});

        expect(
          find.descendant(
            of: albumGone,
            matching: find.text(
              'The album this search is limited to is not available: Summer camp. '
              'Deleted, or no longer shared with this account. Nothing was searched in its place.',
            ),
          ),
          findsOneWidget,
        );
        expect(nothingInScope, findsNothing);
        expect(upstream, findsNothing);
        tester.expectEverythingTranslated();
      });

      testWidgets('several, all gone: all are named', (tester) async {
        await pumpFor(tester, included: const [camp, drafts], gone: const {'gone-1', 'gone-2'});

        expect(
          find.descendant(
            of: albumGone,
            matching: find.text(
              'None of the albums this search is limited to is available: Drafts, Summer camp. '
              'Deleted, or no longer shared with this account. Nothing was searched in their place.',
            ),
          ),
          findsOneWidget,
        );
      });

      testWidgets('its button opens the advanced filters, where the album can be removed', (tester) async {
        fixture.local.albumNames = {'a1': 'Holiday in Wales'};
        await pumpFor(tester, included: const [camp], gone: const {'gone-1'});
        expect(find.descendant(of: action, matching: find.text(tester.t.skylab_adv_title)), findsOneWidget);

        await tapAndSettle(tester, action);

        expect(find.byType(AdvancedFilterSheet), findsOneWidget);
        expect(find.byKey(const Key('skylab_adv_selected_gone_albumsAny_gone-1')), findsOneWidget);
        expect(continued, 0);

        await tapAndSettle(tester, find.byTooltip('Remove Summer camp (not available)'));
        await tapAndSettle(tester, find.byKey(const Key('skylab_adv_apply')));

        expect(find.byType(AdvancedFilterSheet), findsNothing);
        expect(tester.container.read(skylabSearchExtrasProvider).criteria.isEmpty, isTrue);
      });

      testWidgets('one of several: the usual "nothing for these filters"', (tester) async {
        await pumpFor(tester, included: const [holiday, camp], gone: const {'gone-1'});

        expect(albumGone, findsNothing);
        expect(nothingInScope, findsOneWidget);
      });

      testWidgets('only an excluded one: the usual "nothing for these filters"', (tester) async {
        await pumpFor(tester, included: const [holiday], excluded: const [drafts], gone: const {'gone-2'});

        expect(albumGone, findsNothing);
        expect(nothingInScope, findsOneWidget);
      });

      testWidgets('a problem with the libraries comes first', (tester) async {
        await pumpFor(tester, included: const [camp], gone: const {'gone-1'}, problem: ScopeProblem.noPartners);

        expect(albumGone, findsNothing);
        expect(scopeProblem, findsOneWidget);
      });

      testWidgets('so does a failure: it may be why nothing was found', (tester) async {
        await pumpFor(tester, included: const [camp], gone: const {'gone-1'}, stop: ScopedSearchStop.error);

        expect(albumGone, findsNothing);
        expect(searchError, findsOneWidget);
      });
    });

    testWidgets('a problem with the libraries comes before any other message', (tester) async {
      await pumpEmptyState(
        tester,
        const ScopedSearchStatus(lastStop: ScopedSearchStop.error, restricted: true, problem: ScopeProblem.noPartners),
      );

      expect(scopeProblem, findsOneWidget);
      expect(searchError, findsNothing);
    });

    testWidgets('under a result list: a retry after a failure, "keep searching" after a budget stop, else nothing', (
      tester,
    ) async {
      await pumpControls(tester);
      final context = tester.element(chip);
      var pressed = 0;

      expect(scopedSearchFooter(context, const ScopedSearchStatus(), onContinue: () {}), isNull);
      expect(
        scopedSearchFooter(
          context,
          const ScopedSearchStatus(lastStop: ScopedSearchStop.exhausted, restricted: true),
          onContinue: () {},
        ),
        isNull,
      );
      expect(
        scopedSearchFooter(context, const ScopedSearchStatus(lastStop: ScopedSearchStop.enough), onContinue: () {}),
        isNull,
      );

      for (final (status, key, label) in [
        (const ScopedSearchStatus(lastStop: ScopedSearchStop.error), 'skylab_search_error', tester.t.retry),
        (
          const ScopedSearchStatus(lastStop: ScopedSearchStop.budget, restricted: true, scanned: 500),
          'skylab_search_incomplete',
          tester.t.skylab_search_keep_searching,
        ),
      ]) {
        final footer = scopedSearchFooter(
          tester.element(find.byType(Scaffold).first),
          status,
          onContinue: () => pressed++,
        );
        expect(footer, isNotNull);
        await pumpInOneScope(tester, CustomScrollView(slivers: [footer!]), fixture.overrides());

        expect(find.byKey(Key(key)), findsOneWidget);
        expect(find.descendant(of: action, matching: find.text(label)), findsOneWidget);
        await tapAndSettle(tester, action);
      }
      expect(pressed, 2);
    });
  });

  group('search page', () {
    final searchField = find.byKey(const Key('search_text_field'));
    final nothingInScope = find.byKey(const Key('skylab_search_no_result_in_scope'));
    final incomplete = find.byKey(const Key('skylab_search_incomplete'));
    final searchError = find.byKey(const Key('skylab_search_error'));
    final scopeProblem = find.byKey(const Key('skylab_search_scope_problem'));
    final action = find.byKey(const Key('skylab_search_status_action'));

    /// The real search page over a fake server and the fake device database. With
    /// [smartSearch] the server offers smart search, which then is the default text mode.
    Future<void> pumpSearchPage(WidgetTester tester, FakeSearchServer server, {bool smartSearch = false}) async {
      await pumpInOneScope(
        tester,
        const SearchPage(),
        fixture.overrides([
          skylabScopedSearchServiceProvider.overrideWithValue(
            ScopedSearchService(
              server.fetch,
              limits: const ScopedSearchLimits(minMatches: 5, maxMetadataPages: 2, maxSmartPages: 2),
            ),
          ),
          // The search as it was before SL-005, which a search saved then still is. The search
          // screen with a relevance setting: test/skylab/relevance/relevance_search_page_test.dart.
          skylabRankedSearchServiceProvider.overrideWithValue(null),
        ]),
      );
      if (smartSearch) {
        when(() => fixture.context.service.serverInfo.getServerFeatures()).thenAnswer(
          (_) async =>
              const ServerFeatures(map: true, trash: true, oauthEnabled: false, passwordLogin: true, smartSearch: true),
        );
        await tester.container.read(serverInfoProvider.notifier).getServerFeatures();
        await tester.pumpAndSettle();
      }
    }

    /// Takes the page off the screen while the provider scope is still alive, as leaving the
    /// search screen does in the app. (At the end of a test the scope goes together with the
    /// page, and the clean-up the page schedules for itself would find its providers gone.)
    Future<void> leaveSearchPage(WidgetTester tester, FakeSearchServer server) async {
      await pumpInOneScope(
        tester,
        const SizedBox.shrink(),
        fixture.overrides([
          skylabScopedSearchServiceProvider.overrideWithValue(ScopedSearchService(server.fetch)),
          // The search as it was before SL-005, which a search saved then still is. The search
          // screen with a relevance setting: test/skylab/relevance/relevance_search_page_test.dart.
          skylabRankedSearchServiceProvider.overrideWithValue(null),
        ]),
      );
    }

    Future<void> submit(WidgetTester tester, String query) async {
      await tester.enterText(searchField, query);
      await tester.testTextInput.receiveAction(TextInputAction.search);
      await tester.pumpAndSettle();
    }

    testWidgets('the library chip leads the filter row', (tester) async {
      await pumpSearchPage(tester, FakeSearchServer([]));

      expect(find.descendant(of: find.byKey(const Key('search_filter_chip_list')), matching: chip), findsOneWidget);

      await leaveSearchPage(tester, FakeSearchServer([]));
    });

    testWidgets('changing the libraries re-runs the search with the same text, now on the device', (tester) async {
      final server = FakeSearchServer([]);
      await pumpSearchPage(tester, server);

      await submit(tester, 'beach');
      expect(server.requests, hasLength(1));
      expect(fixture.local.calls, isEmpty);
      expect(nothingInScope, findsNothing, reason: 'all libraries uses the upstream message');

      await openSheet(tester);
      await tapAndSettle(tester, ownTile);
      await tapAndSettle(tester, partnerTile(blakeId));
      await tapAndSettle(tester, apply);

      expect(server.requests, hasLength(1), reason: 'a file-name search in chosen libraries needs no server');
      final asked = fixture.local.callsOf(LocalCallKind.page);
      expect(asked, hasLength(1), reason: 'the change of libraries triggers a new search');
      expect(asked.single.request!.query.base.filename, 'beach', reason: 'the text is kept');
      expect(asked.single.request!.query.base, server.requests.single.filter, reason: 'and so are the filters');
      expect(asked.single.ownerIds, {alexId});
      expect(nothingInScope, findsOneWidget);
      expect(incomplete, findsNothing, reason: 'the device\'s answer is complete');
      expect(bannerText(tester), tester.t.skylab_scope_banner(libraries: 'Alex Partner'));
      final status = tester.container.read(paginatedSearchProvider).skylab;
      expect(status.local, isTrue);
      expect(status.total, 0);

      await leaveSearchPage(tester, server);
    });

    testWidgets('returning to the app-wide choice re-runs the search as upstream would', (tester) async {
      await fixture.remember(LibraryPreferences(searchOverride: custom(const {alexId})));
      final server = FakeSearchServer([]);
      await pumpSearchPage(tester, server);
      await submit(tester, 'beach');
      expect(server.requests, isEmpty);
      expect(nothingInScope, findsOneWidget);

      await tapAndSettle(tester, bannerButton);

      expect(server.requests, hasLength(1));
      expect(server.requests.single.filter.filename, 'beach');
      expect(nothingInScope, findsNothing);
      expect(banner, findsNothing);

      await leaveSearchPage(tester, server);
    });

    testWidgets('an advanced condition re-runs the search on the device, for all libraries too', (tester) async {
      final server = FakeSearchServer([]);
      await pumpSearchPage(tester, server);
      await submit(tester, 'beach');
      expect(server.requests, hasLength(1));

      tester.container
          .read(skylabSearchExtrasProvider.notifier)
          .setCriteria(const AdvancedCriteria(media: MediaCriteria(kinds: {MediaKind.video})));
      await tester.pumpAndSettle();

      expect(server.requests, hasLength(1));
      final asked = fixture.local.callsOf(LocalCallKind.page).single.request!;
      expect(asked.query.base.filename, 'beach');
      expect(asked.query.advanced.media.kinds, {MediaKind.video});
      expect(asked.ownerIds, {fixture.me, alexId, blakeId});
      expect(nothingInScope, findsOneWidget, reason: 'filtered on the device: "none for these libraries and filters"');

      await leaveSearchPage(tester, server);
    });

    testWidgets('a chosen order re-runs the search on the device', (tester) async {
      final server = FakeSearchServer([]);
      await pumpSearchPage(tester, server);
      await submit(tester, 'beach');

      tester.container.read(skylabSearchExtrasProvider.notifier).setSort(SearchSort.fileName);
      await tester.pumpAndSettle();

      expect(server.requests, hasLength(1));
      expect(fixture.local.callsOf(LocalCallKind.page).single.request!.query.sort, SearchSort.fileName);

      await leaveSearchPage(tester, server);
    });

    testWidgets('an unfinished smart scan says so and offers to keep searching', (tester) async {
      await fixture.remember(LibraryPreferences(searchOverride: custom(const {alexId})));
      final server = FakeSearchServer([
        ownedBy(fixture.me, 10),
        ownedBy(fixture.me, 10),
        ownedBy(fixture.me, 10),
        ownedBy(blakeId, 2),
      ]);
      await pumpSearchPage(tester, server, smartSearch: true);

      await submit(tester, 'beach');

      expect(server.requests.first.filter.context, 'beach', reason: 'smart search is the default text mode here');
      expect(incomplete, findsOneWidget);
      expect(
        find.descendant(of: incomplete, matching: find.text(tester.t.skylab_search_incomplete_smart(count: 20))),
        findsOneWidget,
      );
      expect(nothingInScope, findsNothing);
      expect(fixture.local.calls, isEmpty);

      await tapAndSettle(tester, action);

      expect(server.requestedPages, [1, 2, 3, 4]);
      expect(nothingInScope, findsOneWidget, reason: 'now everything was checked');
      expect(incomplete, findsNothing);

      await leaveSearchPage(tester, server);
    });

    testWidgets('a search limited to an album that is gone asks nobody, and says why it is empty', (tester) async {
      fixture.local.albumNames = {'a1': 'Holiday in Wales'};
      fixture.local.assets.addAll(storedFor(fixture.me, 3, name: 'beach.jpg'));
      final server = FakeSearchServer([ownedBy(fixture.me, 3)]);
      await pumpSearchPage(tester, server);
      await submit(tester, 'beach');
      final requestsBefore = server.requests.length;

      tester.container
          .read(skylabSearchExtrasProvider.notifier)
          .setCriteria(
            const AdvancedCriteria(
              organisation: OrganisationCriteria(
                albumsAny: [NamedRef(id: 'gone-1', name: 'Summer camp')],
              ),
            ),
          );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('skylab_search_album_gone')), findsOneWidget);
      expect(nothingInScope, findsNothing);
      expect(server.requests, hasLength(requestsBefore), reason: 'nothing is searched in the album\'s place');
      expect(fixture.local.callsOf(LocalCallKind.page), isEmpty);
      expect(fixture.local.callsOf(LocalCallKind.count), isEmpty);
      expect(tester.container.read(paginatedSearchProvider).assets, isEmpty);
      // The chip and the note say it too.
      expect(tester.textOf('skylab_search_note_album_unavailable'), startsWith('Album not available: Summer camp.'));
      expect(
        find.descendant(
          of: find.byKey(const Key('skylab_adv_chip_albumsAny')),
          matching: find.text('In: Summer camp (not available)'),
        ),
        findsOneWidget,
      );
      tester.expectEverythingTranslated();

      await leaveSearchPage(tester, server);
    });

    testWidgets('with one of its albums gone, a search still asks the device about the other', (tester) async {
      // Nothing in the album that is left matches, so the result area has only words to show.
      fixture.local.assets.addAll(storedFor(fixture.me, 3, name: 'beach.jpg'));
      fixture.local.albumNames = {'a1': 'Holiday in Wales'};
      fixture.local.albumAssets = {'a1': const {}};
      final server = FakeSearchServer([]);
      await pumpSearchPage(tester, server);
      await submit(tester, 'beach');

      tester.container
          .read(skylabSearchExtrasProvider.notifier)
          .setCriteria(
            const AdvancedCriteria(
              organisation: OrganisationCriteria(
                albumsAny: [
                  NamedRef(id: 'a1', name: 'Holiday 2024'),
                  NamedRef(id: 'gone-1', name: 'Summer camp'),
                ],
              ),
            ),
          );
      await tester.pumpAndSettle();

      final asked = fixture.local.callsOf(LocalCallKind.page).single.request!;
      expect(asked.query.advanced.organisation.albumIds, {'a1', 'gone-1'});
      expect(find.byKey(const Key('skylab_search_album_gone')), findsNothing, reason: 'one album is left to search');
      expect(nothingInScope, findsOneWidget);
      expect(tester.textOf('skylab_search_note_total'), tester.t.skylab_search_total(count: 0));
      expect(
        tester.textOf('skylab_search_note_album_unavailable'),
        tester.t.skylab_search_note_album_unavailable(count: 1, albums: 'Summer camp'),
      );
      expect(
        find.descendant(
          of: find.byKey(const Key('skylab_adv_chip_albumsAny')),
          matching: find.text('In: Summer camp (not available), Holiday in Wales'),
        ),
        findsOneWidget,
        reason: 'the album that is left goes by its name of today',
      );

      await leaveSearchPage(tester, server);
    });

    testWidgets('a smart search in albums counts what belongs to members who are not partners', (tester) async {
      // Evan is a member of the albums but nobody's partner: smart search does not cover his items.
      final evans = storedFor(evanId, 3);
      fixture.local.assets.addAll([remoteAsset(fixture.me, id: 'mine-1'), ...evans]);
      fixture.local.albumNames = {'a1': 'Holiday in Wales', 'a2': 'Family'};
      fixture.local.albumAssets = {
        'a1': {'mine-1', evans[0].id, evans[1].id},
        'a2': {evans[2].id},
      };
      // What the server ranks best is in neither album.
      final server = FakeSearchServer([ownedBy(fixture.me, 2)]);
      await pumpSearchPage(tester, server, smartSearch: true);
      tester.container
          .read(skylabSearchExtrasProvider.notifier)
          .setCriteria(
            const AdvancedCriteria(
              organisation: OrganisationCriteria(
                albumsAny: [
                  NamedRef(id: 'a1', name: 'Holiday 2024'),
                  NamedRef(id: 'a2', name: 'Family'),
                ],
              ),
            ),
          );
      await tester.pumpAndSettle();

      await submit(tester, 'beach');

      expect(server.requests.last.filter.context, 'beach');
      expect(tester.container.read(paginatedSearchProvider).assets, isEmpty);
      expect(
        tester.textOf('skylab_search_note_album_members'),
        tester.t.skylab_search_note_album_members_many(count: 3),
      );
      expect(
        tester.textOf('skylab_search_note_album_members'),
        '3 items in these albums were not searched. Smart search only covers your library and the partners shown in your timeline.',
      );

      await leaveSearchPage(tester, server);
    });

    testWidgets('a network failure is reported with a retry instead of "no results"', (tester) async {
      final server = FakeSearchServer([ownedBy(fixture.me, 0)], failingPages: {1});
      await pumpSearchPage(tester, server);

      await submit(tester, 'beach');
      expect(searchError, findsOneWidget);

      server.failingPages.clear();
      await tapAndSettle(tester, action);

      expect(searchError, findsNothing);
      expect(server.requests, hasLength(2));

      await leaveSearchPage(tester, server);
    });

    testWidgets('a database failure is reported with a retry too', (tester) async {
      await fixture.remember(LibraryPreferences(searchOverride: custom(const {alexId})));
      fixture.local.before = (_) async => throw StateError('database is locked');
      await pumpSearchPage(tester, FakeSearchServer([]));

      await submit(tester, 'beach');
      expect(searchError, findsOneWidget);
      expect(nothingInScope, findsNothing);

      fixture.local.before = null;
      await tapAndSettle(tester, action);

      expect(searchError, findsNothing);
      expect(nothingInScope, findsOneWidget);

      await leaveSearchPage(tester, FakeSearchServer([]));
    });

    testWidgets('a selection that is no longer shared searches nothing and asks to choose again', (tester) async {
      await fixture.remember(LibraryPreferences(searchOverride: custom(const {alexId})));
      fixture.directory = FixedDirectory(fixture.directoryWith([partnerLibrary(blakeId, 'Blake Partner')]));
      fixture.local.assets.addAll([
        ...storedFor(fixture.me, 3, name: 'beach.jpg'),
        ...storedFor(blakeId, 3, name: 'beach.jpg'),
      ]);
      final server = FakeSearchServer([
        [...ownedBy(fixture.me, 3), ...ownedBy(blakeId, 3)],
      ]);
      await pumpSearchPage(tester, server);

      await submit(tester, 'beach');

      expect(server.requests, isEmpty, reason: 'never falls back to my library or another partner');
      expect(fixture.local.calls, isEmpty, reason: 'nor on the device');
      expect(scopeProblem, findsOneWidget);
      expect(find.text(tester.t.skylab_scope_choose), findsOneWidget);
      expect(tester.container.read(paginatedSearchProvider).assets, isEmpty);

      await leaveSearchPage(tester, server);
    });

    testWidgets('a partner who stops sharing while results are shown: the search is re-run without them', (
      tester,
    ) async {
      await fixture.remember(LibraryPreferences(searchOverride: custom(const {alexId, blakeId})));
      await pumpSearchPage(tester, FakeSearchServer([]));
      await submit(tester, 'beach');
      expect(fixture.local.callsOf(LocalCallKind.page).single.ownerIds, {alexId, blakeId});
      fixture.local.calls.clear();

      fixture.directory.replace(fixture.directoryWith([partnerLibrary(blakeId, 'Blake Partner')]));
      await tester.pumpAndSettle();

      expect(fixture.local.callsOf(LocalCallKind.page), hasLength(1));
      expect(fixture.local.requestedOwnerIds, {blakeId}, reason: 'Alex is in no request any more');
      expect(removedNotice, findsOneWidget);

      await leaveSearchPage(tester, FakeSearchServer([]));
    });
  });
}
