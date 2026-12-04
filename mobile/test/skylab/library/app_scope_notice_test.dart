// SL-002: the line a screen shows while the app is limited to chosen libraries, and the
// app-bar button of the main timeline that opens the choice.

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/library/widgets/app_scope_notice.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/widgets/library_scope_picker.dart';

import '../partner_search/helpers.dart';
import 'library_harness.dart';

void main() {
  late ScopeWidgetFixture fixture;

  setUp(() async => fixture = await ScopeWidgetFixture.create());
  tearDown(() async => fixture.dispose());

  final notice = find.byKey(const Key('skylab_app_scope_notice'));
  final problem = find.byKey(const Key('skylab_app_scope_problem'));
  final removedNotice = find.byKey(const Key('skylab_app_scope_removed_notice'));
  final change = find.byKey(const Key('skylab_app_scope_change'));
  final button = find.byKey(const Key('skylab_app_scope_button'));
  final sheetList = find.byKey(const Key('skylab_library_scope_list'));
  final apply = find.byKey(const Key('skylab_scope_apply'));
  final reset = find.byKey(const Key('skylab_scope_reset'));
  final followSwitch = find.byKey(const Key('skylab_scope_follow_app'));
  final ownTile = find.byKey(const Key('skylab_scope_own_library'));
  Finder partnerTile(String id) => find.byKey(Key('skylab_scope_partner_$id'));

  Future<void> pumpNotice(WidgetTester tester, {bool ownLibraryOnly = false, ThemeData? theme, Widget? wrap}) =>
      pumpInOneScope(
        tester,
        wrap ?? CustomScrollView(slivers: [AppScopeNotice(ownLibraryOnly: ownLibraryOnly)]),
        fixture.overrides(),
        theme: theme,
      );

  Future<void> pumpButton(WidgetTester tester) => pumpInOneScope(
    tester,
    const CustomScrollView(
      slivers: [
        SliverAppBar(actions: [AppLibraryScopeButton()]),
        AppScopeNotice(),
      ],
    ),
    fixture.overrides(),
  );

  group('AppScopeNotice', () {
    testWidgets('says nothing while the app shows all libraries', (tester) async {
      await pumpNotice(tester);

      expect(notice, findsNothing);
      expect(problem, findsNothing);
      expect(removedNotice, findsNothing);
      expect(change, findsNothing);
      expect(find.byType(Text), findsNothing, reason: 'it stays out of the way');
    });

    testWidgets('says nothing when only the search screen has a choice of its own', (tester) async {
      await fixture.remember(LibraryPreferences(searchOverride: LibraryScope.custom(const {alexId})));
      await pumpNotice(tester);

      expect(notice, findsNothing);
      expect(change, findsNothing);
    });

    testWidgets('names the libraries shown and offers to change them', (tester) async {
      await fixture.remember(LibraryPreferences(global: LibraryScope.custom(const {alexId})));
      await pumpNotice(tester);

      expect(tester.textOf('skylab_app_scope_notice'), tester.t.skylab_scope_app_banner(libraries: 'Alex Partner'));
      expect(tester.textOf('skylab_app_scope_notice'), contains('Alex Partner'));
      expect(problem, findsNothing);
      expect(removedNotice, findsNothing);
      expect(find.descendant(of: change, matching: find.text(tester.t.skylab_scope_change)), findsOneWidget);
      tester.expectEverythingTranslated();
    });

    testWidgets('describes every kind of choice', (tester) async {
      await pumpNotice(tester);
      final t = tester.t;
      final cases = <LibraryScope, String>{
        LibraryScope.custom({fixture.me}): t.skylab_scope_my_library,
        LibraryScope.custom({fixture.me, alexId}): '${t.skylab_scope_my_library}, Alex Partner',
        LibraryScope.custom(const {alexId, blakeId}): 'Alex Partner, Blake Partner',
        LibraryScope.custom(const {caseyId}): 'Casey Hidden',
        LibraryScope.custom({fixture.me, alexId, blakeId, caseyId}): t.skylab_scope_and_more(
          libraries: '${t.skylab_scope_my_library}, Alex Partner',
          count: 2,
        ),
        const LibraryScope.allPartners(): t.skylab_scope_all_partners,
      };

      for (final MapEntry(key: scope, value: label) in cases.entries) {
        await tester.libraryPrefs.setGlobal(scope);
        await tester.pumpAndSettle();

        expect(tester.textOf('skylab_app_scope_notice'), t.skylab_scope_app_banner(libraries: label), reason: '$scope');
      }
      tester.expectEverythingTranslated();
    });

    testWidgets('shows nothing at all until the stored choice has been read', (tester) async {
      await fixture.remember(LibraryPreferences(global: LibraryScope.custom(const {alexId})));
      fixture.store.hold();
      await pumpNotice(tester);

      expect(notice, findsNothing);
      expect(change, findsNothing);

      fixture.store.release();
      await tester.pumpAndSettle();

      expect(notice, findsOneWidget);
    });

    testWidgets('a renamed partner is shown under the new name', (tester) async {
      await fixture.remember(LibraryPreferences(global: LibraryScope.custom(const {alexId})));
      await pumpNotice(tester);

      fixture.directory.replace(fixture.directoryWith([partnerLibrary(alexId, 'Alexandra Renamed')]));
      await tester.pumpAndSettle();

      expect(tester.textOf('skylab_app_scope_notice'), contains('Alexandra Renamed'));
      expect(removedNotice, findsNothing);
    });

    group('explains an empty screen', () {
      testWidgets('when none of the chosen libraries is shared any more', (tester) async {
        await fixture.remember(LibraryPreferences(global: LibraryScope.custom(const {alexId})));
        fixture.directory = FixedDirectory(fixture.directoryWith([partnerLibrary(blakeId, 'Blake Partner')]));
        await pumpNotice(tester);

        expect(tester.textOf('skylab_app_scope_problem'), tester.t.skylab_scope_app_empty);
        expect(
          tester.textOf('skylab_app_scope_notice'),
          tester.t.skylab_scope_app_banner(libraries: tester.t.skylab_scope_none_selected),
        );
        expect(change, findsOneWidget, reason: 'the way out');
        tester.expectEverythingTranslated();
      });

      testWidgets('when "all partner libraries" was chosen and no partner is shown in the timeline', (tester) async {
        await fixture.remember(const LibraryPreferences(global: LibraryScope.allPartners()));
        fixture.directory = FixedDirectory(
          fixture.directoryWith([partnerLibrary(caseyId, 'Casey Hidden', inTimeline: false)]),
        );
        await pumpNotice(tester);

        expect(tester.textOf('skylab_app_scope_problem'), tester.t.skylab_scope_no_partners);
        expect(change, findsOneWidget);
        tester.expectEverythingTranslated();
      });

      testWidgets('on the favourites screen when the own library is not shown', (tester) async {
        await fixture.remember(LibraryPreferences(global: LibraryScope.custom(const {alexId})));
        await pumpNotice(tester, ownLibraryOnly: true);

        expect(tester.textOf('skylab_app_scope_problem'), tester.t.skylab_scope_favourites_note);
        tester.expectEverythingTranslated();
      });

      testWidgets('but not on the favourites screen while the own library is shown', (tester) async {
        await fixture.remember(LibraryPreferences(global: LibraryScope.custom({fixture.me, alexId})));
        await pumpNotice(tester, ownLibraryOnly: true);

        expect(notice, findsOneWidget);
        expect(problem, findsNothing);
      });

      testWidgets('and not on other screens for a usable choice without the own library', (tester) async {
        await fixture.remember(LibraryPreferences(global: LibraryScope.custom(const {alexId})));
        await pumpNotice(tester);

        expect(problem, findsNothing);
      });

      testWidgets('a problem with the choice comes before the favourites note', (tester) async {
        await fixture.remember(const LibraryPreferences(global: LibraryScope.allPartners()));
        fixture.directory = FixedDirectory(fixture.directoryWith(const []));
        await pumpNotice(tester, ownLibraryOnly: true);

        expect(tester.textOf('skylab_app_scope_problem'), tester.t.skylab_scope_no_partners);
      });
    });

    group('a library that stopped sharing', () {
      testWidgets('is named once, the choice shrinks, and the notice can be closed', (tester) async {
        await fixture.remember(LibraryPreferences(global: LibraryScope.custom(const {alexId, blakeId})));
        await pumpNotice(tester);
        expect(removedNotice, findsNothing);

        fixture.directory.replace(fixture.directoryWith([partnerLibrary(blakeId, 'Blake Partner')]));
        await tester.pumpAndSettle();

        expect(
          tester.textOf('skylab_app_scope_removed_notice'),
          tester.t.skylab_scope_removed_notice(libraries: 'Alex Partner'),
        );
        expect(tester.textOf('skylab_app_scope_notice'), tester.t.skylab_scope_app_banner(libraries: 'Blake Partner'));
        expect((await fixture.remembered())!.global, LibraryScope.custom(const {blakeId}));
        tester.expectEverythingTranslated();

        await tester.tap(find.byTooltip(tester.t.close));
        await tester.pumpAndSettle();

        expect(removedNotice, findsNothing);
        expect(notice, findsOneWidget, reason: 'the restriction itself is still announced');
      });

      testWidgets('is announced to assistive technology when it happens', (tester) async {
        final handle = tester.ensureSemantics();
        await fixture.remember(LibraryPreferences(global: LibraryScope.custom(const {alexId, blakeId})));
        await pumpNotice(tester);

        fixture.directory.replace(fixture.directoryWith([partnerLibrary(blakeId, 'Blake Partner')]));
        await tester.pumpAndSettle();

        final liveRegion = find.ancestor(
          of: removedNotice,
          matching: find.byWidgetPredicate((widget) => widget is Semantics && widget.properties.liveRegion == true),
        );
        expect(liveRegion, findsOneWidget);
        handle.dispose();
      });

      testWidgets('is also reported here when it was removed from the search screen\'s choice only', (tester) async {
        await fixture.remember(LibraryPreferences(searchOverride: LibraryScope.custom(const {alexId, blakeId})));
        await pumpNotice(tester);

        fixture.directory.replace(fixture.directoryWith([partnerLibrary(blakeId, 'Blake Partner')]));
        await tester.pumpAndSettle();

        expect(removedNotice, findsOneWidget);
        expect(notice, findsNothing, reason: 'the app itself is not restricted');
        expect(change, findsNothing);
      });
    });

    group('the Change button', () {
      testWidgets('opens the sheet for the app-wide choice, with the current libraries ticked', (tester) async {
        await fixture.remember(LibraryPreferences(global: LibraryScope.custom(const {alexId})));
        await pumpNotice(tester);

        await tester.tap(change);
        await tester.pumpAndSettle();

        expect(sheetList, findsOneWidget);
        expect(find.text(tester.t.skylab_scope_app_title), findsOneWidget);
        expect(followSwitch, findsNothing, reason: 'the app-wide choice has nothing to follow');
        expect(tester.widget<CheckboxListTile>(partnerTile(alexId)).value, isTrue);
        expect(tester.widget<CheckboxListTile>(partnerTile(blakeId)).value, isFalse);
        expect(tester.widget<CheckboxListTile>(ownTile).value, isFalse);
        expect(fixture.directory.refreshes, 1, reason: 'the sheet asks the server for the current partner list');
        tester.expectEverythingTranslated();
      });

      testWidgets('a new choice is applied, announced and remembered; the search choice is left alone', (tester) async {
        await fixture.remember(
          LibraryPreferences(
            global: LibraryScope.custom(const {alexId}),
            searchOverride: LibraryScope.custom(const {caseyId}),
          ),
        );
        await pumpNotice(tester);

        await tester.tap(change);
        await tester.pumpAndSettle();
        await tester.tap(partnerTile(blakeId));
        await tester.pumpAndSettle();
        await tester.tap(apply);
        await tester.pumpAndSettle();

        expect(sheetList, findsNothing);
        expect(
          tester.textOf('skylab_app_scope_notice'),
          tester.t.skylab_scope_app_banner(libraries: 'Alex Partner, Blake Partner'),
        );
        expect(
          await fixture.remembered(),
          LibraryPreferences(
            global: LibraryScope.custom(const {alexId, blakeId}),
            searchOverride: LibraryScope.custom(const {caseyId}),
          ),
        );
      });

      testWidgets('Reset in the sheet returns the app to all libraries, and the notice goes away', (tester) async {
        await fixture.remember(LibraryPreferences(global: LibraryScope.custom(const {alexId})));
        await pumpNotice(tester);

        await tester.tap(change);
        await tester.pumpAndSettle();
        await tester.tap(reset);
        await tester.pumpAndSettle();

        expect(notice, findsNothing);
        expect((await fixture.remembered())!.global, const LibraryScope.all());
      });

      testWidgets('dismissing the sheet changes nothing and raises no error', (tester) async {
        await fixture.remember(LibraryPreferences(global: LibraryScope.custom(const {alexId})));
        await pumpNotice(tester);

        await tester.tap(change);
        await tester.pumpAndSettle();
        await tester.tap(partnerTile(blakeId));
        await tester.pumpAndSettle();
        await tester.dismissSheet();

        expect(tester.takeException(), isNull);
        expect(sheetList, findsNothing);
        expect(tester.textOf('skylab_app_scope_notice'), tester.t.skylab_scope_app_banner(libraries: 'Alex Partner'));
        expect((await fixture.remembered())!.global, LibraryScope.custom(const {alexId}));
      });

      testWidgets('from a choice that cannot be used, the user chooses again and content returns', (tester) async {
        await fixture.remember(LibraryPreferences(global: LibraryScope.custom(const {alexId})));
        fixture.directory = FixedDirectory(fixture.directoryWith([partnerLibrary(blakeId, 'Blake Partner')]));
        await pumpNotice(tester);
        expect(problem, findsOneWidget);

        await tester.tap(change);
        await tester.pumpAndSettle();
        expect(tester.widget<ElevatedButton>(apply).onPressed, isNull, reason: 'nothing is selected yet');
        await tester.tap(partnerTile(blakeId));
        await tester.pumpAndSettle();
        await tester.tap(apply);
        await tester.pumpAndSettle();

        expect(problem, findsNothing);
        expect(tester.textOf('skylab_app_scope_notice'), tester.t.skylab_scope_app_banner(libraries: 'Blake Partner'));
      });
    });

    testWidgets('lays out in dark mode at the largest text size on a small screen without overflow', (tester) async {
      await fixture.remember(LibraryPreferences(global: LibraryScope.custom({fixture.me, alexId, blakeId, caseyId})));
      await pumpNotice(
        tester,
        theme: ThemeData.dark(useMaterial3: true),
        wrap: const MediaQuery(
          data: MediaQueryData(size: Size(320, 640), textScaler: TextScaler.linear(2.5)),
          child: Center(
            child: SizedBox(
              width: 320,
              height: 640,
              child: CustomScrollView(slivers: [AppScopeNotice(ownLibraryOnly: true)]),
            ),
          ),
        ),
      );
      expect(tester.takeException(), isNull);

      fixture.directory.replace(fixture.directoryWith([partnerLibrary(blakeId, 'Blake Partner')]));
      await tester.pumpAndSettle();

      expect(removedNotice, findsOneWidget);
      expect(tester.takeException(), isNull);
    });
  });

  group('AppLibraryScopeButton', () {
    Badge badge(WidgetTester tester) => tester.widget<Badge>(find.descendant(of: button, matching: find.byType(Badge)));
    Icon icon(WidgetTester tester) => tester.widget<Icon>(find.descendant(of: button, matching: find.byType(Icon)));

    testWidgets('with all libraries: no badge, and it says what is shown', (tester) async {
      await pumpButton(tester);
      final label = tester.t.skylab_scope_app_button(libraries: tester.t.skylab_scope_all_libraries);

      expect(button, findsOneWidget);
      expect(badge(tester).isLabelVisible, isFalse);
      expect(icon(tester).icon, Icons.photo_library_outlined);
      expect(tester.widget<IconButton>(button).tooltip, label);
      expect(icon(tester).semanticLabel, label);
      expect(label, isNot(contains('skylab_')));
    });

    testWidgets('with a restricted choice: a badge and a filled icon, and the libraries are named', (tester) async {
      await fixture.remember(LibraryPreferences(global: LibraryScope.custom(const {alexId})));
      await pumpButton(tester);
      final label = tester.t.skylab_scope_app_button(libraries: 'Alex Partner');

      expect(badge(tester).isLabelVisible, isTrue);
      expect(icon(tester).icon, Icons.photo_library_rounded);
      expect(tester.widget<IconButton>(button).tooltip, label);
      expect(icon(tester).semanticLabel, label, reason: 'the state does not rely on the dot alone');
    });

    testWidgets('the badge is for the app-wide choice, not for the search screen\'s own', (tester) async {
      await fixture.remember(LibraryPreferences(searchOverride: LibraryScope.custom(const {alexId})));
      await pumpButton(tester);

      expect(badge(tester).isLabelVisible, isFalse);
    });

    testWidgets('a restricted choice that cannot be used still shows the badge', (tester) async {
      await fixture.remember(const LibraryPreferences(global: LibraryScope.allPartners()));
      fixture.directory = FixedDirectory(fixture.directoryWith(const []));
      await pumpButton(tester);

      expect(badge(tester).isLabelVisible, isTrue);
    });

    testWidgets('is announced with its libraries to assistive technology', (tester) async {
      final handle = tester.ensureSemantics();
      await fixture.remember(LibraryPreferences(global: LibraryScope.custom(const {alexId, blakeId})));
      await pumpButton(tester);

      expect(
        find.bySemanticsLabel(tester.t.skylab_scope_app_button(libraries: 'Alex Partner, Blake Partner')),
        findsWidgets,
      );
      handle.dispose();
    });

    testWidgets('opens the sheet for the app-wide choice; applying a choice turns the badge on', (tester) async {
      await pumpButton(tester);

      await tester.tap(button);
      await tester.pumpAndSettle();
      expect(find.text(tester.t.skylab_scope_app_title), findsOneWidget);
      expect(followSwitch, findsNothing);
      expect(tester.widget<CheckboxListTile>(ownTile).value, isTrue);

      await tester.tap(find.byKey(const Key('skylab_scope_only_own')));
      await tester.pumpAndSettle();
      await tester.tap(apply);
      await tester.pumpAndSettle();

      expect(badge(tester).isLabelVisible, isTrue);
      expect(await fixture.remembered(), LibraryPreferences(global: LibraryScope.custom({fixture.me})));
      expect(
        tester.textOf('skylab_app_scope_notice'),
        tester.t.skylab_scope_app_banner(libraries: tester.t.skylab_scope_my_library),
      );
    });

    testWidgets('Reset in the sheet turns the badge off again', (tester) async {
      await fixture.remember(LibraryPreferences(global: LibraryScope.custom(const {alexId})));
      await pumpButton(tester);

      await tester.tap(button);
      await tester.pumpAndSettle();
      await tester.tap(reset);
      await tester.pumpAndSettle();

      expect(badge(tester).isLabelVisible, isFalse);
      expect((await fixture.remembered())!.global, const LibraryScope.all());
    });

    testWidgets('dismissing the sheet stores nothing and raises no error', (tester) async {
      await pumpButton(tester);

      await tester.tap(button);
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('skylab_scope_all_partners')));
      await tester.pumpAndSettle();
      await tester.dismissSheet();

      expect(tester.takeException(), isNull);
      expect(sheetList, findsNothing);
      expect(badge(tester).isLabelVisible, isFalse);
      expect(await fixture.remembered(), isNull);
    });
  });
}
