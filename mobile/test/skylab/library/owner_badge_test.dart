// SL-002: the badge on thumbnails of other people's assets, and its switch in the settings.

import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/user.model.dart';
import 'package:immich_mobile/skylab/library/widgets/owner_badge.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:mocktail/mocktail.dart';

import '../../test_utils.dart';
import '../partner_search/helpers.dart';
import 'library_harness.dart';

void main() {
  late ScopeWidgetFixture fixture;

  setUp(() async => fixture = await ScopeWidgetFixture.create());
  tearDown(() async => fixture.dispose());

  final badge = find.byKey(const Key('skylab_owner_badge'));
  final setting = find.byKey(const Key('skylab_owner_badge_setting'));

  /// A thumbnail-sized tile with the badge on top, as `ThumbnailTile` stacks it.
  Future<void> pumpBadge(WidgetTester tester, BaseAsset asset, {bool hidden = false, Widget? below}) => pumpInOneScope(
    tester,
    Column(
      children: [
        SizedBox(
          key: const Key('tile'),
          width: 120,
          height: 120,
          child: Stack(
            children: [
              const ColoredBox(color: Colors.grey, child: SizedBox.expand()),
              OwnerBadge(asset: asset, hidden: hidden),
            ],
          ),
        ),
        ?below,
      ],
    ),
    fixture.overrides(),
  );

  String letter(WidgetTester tester) =>
      tester.widget<Text>(find.descendant(of: badge, matching: find.byType(Text))).data!;

  BoxDecoration decoration(WidgetTester tester) => tester.widget<Container>(badge).decoration! as BoxDecoration;

  group('OwnerBadge', () {
    testWidgets('a partner\'s asset carries the owner\'s initial on their avatar colour', (tester) async {
      fixture.directory = FixedDirectory(
        fixture.directoryWith([
          PartnerLibrary(user: testUser(alexId, 'alex Partner', avatarColor: AvatarColor.green), inTimeline: true),
        ]),
      );
      await pumpBadge(tester, remoteAsset(alexId));

      expect(badge, findsOneWidget);
      expect(letter(tester), 'A', reason: 'a letter as well as a colour');
      expect(decoration(tester).color, AvatarColor.green.toColor());
      expect(decoration(tester).shape, BoxShape.circle);
    });

    testWidgets('the user\'s own asset carries nothing', (tester) async {
      await pumpBadge(tester, remoteAsset(fixture.me));

      expect(badge, findsNothing);
      expect(find.byType(Text), findsNothing);
    });

    testWidgets('a photo that only exists on this device carries nothing', (tester) async {
      await pumpBadge(tester, TestUtils.createLocalAsset(id: 'local-1'));
      expect(badge, findsNothing);
    });

    testWidgets('a device photo that is linked to somebody\'s upload carries nothing either', (tester) async {
      await pumpBadge(tester, TestUtils.createLocalAsset(id: 'local-2', remoteId: 'remote-of-alex'));
      expect(badge, findsNothing);
    });

    testWidgets('without a signed-in user nothing is claimed about any asset', (tester) async {
      when(() => fixture.context.service.user.service.tryGetMyUser()).thenReturn(null);
      await pumpBadge(tester, remoteAsset(alexId));

      expect(badge, findsNothing);
      expect(tester.takeException(), isNull);
    });

    testWidgets('a partner hidden from the timeline is an owner like any other', (tester) async {
      await pumpBadge(tester, remoteAsset(caseyId));

      expect(letter(tester), 'C');
    });

    testWidgets('an owner who is not a partner is looked up among the users the app knows', (tester) async {
      final lookedUp = <String>[];
      when(() => fixture.context.service.user.service.watch(any())).thenAnswer((invocation) {
        lookedUp.add(invocation.positionalArguments.single as String);
        return Stream.value(testUser(evanId, 'Evan Album', avatarColor: AvatarColor.red));
      });
      await pumpBadge(tester, remoteAsset(evanId));

      expect(letter(tester), 'E');
      expect(decoration(tester).color, AvatarColor.red.toColor());
      expect(lookedUp, [evanId]);
    });

    testWidgets('a partner is taken from the partner list, without a database lookup', (tester) async {
      await pumpBadge(tester, remoteAsset(alexId));

      expect(badge, findsOneWidget);
      verifyNever(() => fixture.context.service.user.service.watch(any()));
    });

    testWidgets('an owner nothing is known about gets no badge rather than a wrong one', (tester) async {
      when(() => fixture.context.service.user.service.watch(any())).thenAnswer((_) => Stream.value(null));
      await pumpBadge(tester, remoteAsset(evanId));

      expect(badge, findsNothing);
    });

    testWidgets('no badge while the owner is still being looked up', (tester) async {
      final lookup = StreamController<User?>();
      addTearDown(lookup.close);
      when(() => fixture.context.service.user.service.watch(any())).thenAnswer((_) => lookup.stream);
      await pumpBadge(tester, remoteAsset(evanId));
      expect(badge, findsNothing);

      lookup.add(testUser(evanId, 'Evan Album'));
      await tester.pumpAndSettle();

      expect(letter(tester), 'E');
    });

    testWidgets('the owner comes from the asset\'s owner ID, never from its file name', (tester) async {
      await pumpBadge(tester, remoteAsset(blakeId, name: 'alex-holiday.jpg'));

      expect(letter(tester), 'B');
    });

    testWidgets('an owner without a name is shown by the first letter of the e-mail address', (tester) async {
      fixture.directory = FixedDirectory(
        fixture.directoryWith([
          PartnerLibrary(
            user: User(
              id: alexId,
              name: '   ',
              email: 'zoe@skylab.test',
              profileChangedAt: DateTime.utc(2026),
              hasProfileImage: false,
            ),
            inTimeline: true,
          ),
        ]),
      );
      await pumpBadge(tester, remoteAsset(alexId));

      expect(letter(tester), 'Z');
    });

    testWidgets('a name with spaces around it and a letter beyond ASCII are handled', (tester) async {
      fixture.directory = FixedDirectory(fixture.directoryWith([partnerLibrary(alexId, '  élodie Martin ')]));
      await pumpBadge(tester, remoteAsset(alexId));

      expect(letter(tester), 'É');
    });

    testWidgets('the letter is white on a dark avatar colour', (tester) async {
      fixture.directory = FixedDirectory(
        fixture.directoryWith([
          PartnerLibrary(user: testUser(alexId, 'Alex', avatarColor: AvatarColor.purple), inTimeline: true),
        ]),
      );
      await pumpBadge(tester, remoteAsset(alexId));

      final text = tester.widget<Text>(find.descendant(of: badge, matching: find.byType(Text)));
      expect(text.style!.color, Colors.white);
      expect(decoration(tester).color, AvatarColor.purple.toColor());
    });

    testWidgets('says whose library the asset is from to assistive technology', (tester) async {
      final handle = tester.ensureSemantics();
      await pumpBadge(tester, remoteAsset(alexId));
      final label = tester.t.skylab_owner_badge_semantics(user: 'Alex Partner');

      expect(label, contains('Alex Partner'));
      expect(label, isNot(contains('skylab_')));
      expect(find.bySemanticsLabel(label), findsOneWidget);
      expect(find.bySemanticsLabel('A'), findsNothing, reason: 'the bare letter is not read out');
      handle.dispose();
    });

    testWidgets('keeps its size when the system text size is large', (tester) async {
      await pumpInOneScope(
        tester,
        MediaQuery(
          data: const MediaQueryData(textScaler: TextScaler.linear(3)),
          child: SizedBox(
            width: 120,
            height: 120,
            child: Stack(children: [OwnerBadge(asset: remoteAsset(alexId))]),
          ),
        ),
        fixture.overrides(),
      );

      expect(tester.getSize(badge), const Size(18, 18));
      expect(
        tester.widget<Text>(find.descendant(of: badge, matching: find.byType(Text))).textScaler,
        TextScaler.noScaling,
      );
      expect(tester.takeException(), isNull);
    });

    testWidgets('sits in the bottom left corner of the tile', (tester) async {
      await pumpBadge(tester, remoteAsset(alexId));

      final tile = tester.getRect(find.byKey(const Key('tile')));
      final rect = tester.getRect(badge);
      expect(rect.left - tile.left, 6);
      expect(tile.bottom - rect.bottom, 6);
    });

    testWidgets('fades out with the tile\'s other indicators while a photo opens', (tester) async {
      await pumpBadge(tester, remoteAsset(alexId), hidden: true);

      final opacity = tester.widget<AnimatedOpacity>(find.ancestor(of: badge, matching: find.byType(AnimatedOpacity)));
      expect(opacity.opacity, 0);

      await pumpBadge(tester, remoteAsset(alexId));
      expect(
        tester.widget<AnimatedOpacity>(find.ancestor(of: badge, matching: find.byType(AnimatedOpacity))).opacity,
        1,
      );
    });

    testWidgets('follows a partner who changes name or colour', (tester) async {
      await pumpBadge(tester, remoteAsset(alexId));
      expect(letter(tester), 'A');

      fixture.directory.replace(
        fixture.directoryWith([
          PartnerLibrary(user: testUser(alexId, 'Sasha Renamed', avatarColor: AvatarColor.orange), inTimeline: true),
        ]),
      );
      await tester.pumpAndSettle();

      expect(letter(tester), 'S');
      expect(decoration(tester).color, AvatarColor.orange.toColor());
    });

    testWidgets('is not shown when the user switched badges off', (tester) async {
      await fixture.remember(const LibraryPreferences(ownerBadges: false));
      await pumpBadge(tester, remoteAsset(alexId));

      expect(badge, findsNothing);
    });

    testWidgets('does not depend on which libraries are shown', (tester) async {
      await fixture.remember(LibraryPreferences(global: LibraryScope.custom(const {alexId})));
      await pumpBadge(tester, remoteAsset(alexId));
      expect(badge, findsOneWidget);

      await tester.libraryPrefs.setGlobal(const LibraryScope.all());
      await tester.pumpAndSettle();
      expect(badge, findsOneWidget);
    });
  });

  group('OwnerBadgeSetting', () {
    Future<void> pumpSetting(WidgetTester tester) =>
        pumpBadge(tester, remoteAsset(alexId), below: const Material(child: OwnerBadgeSetting()));

    bool isOn(WidgetTester tester) => tester.widget<SwitchListTile>(setting).value;

    testWidgets('is on by default and explains itself', (tester) async {
      await pumpSetting(tester);

      expect(isOn(tester), isTrue);
      expect(find.text(tester.t.skylab_owner_badge_setting), findsOneWidget);
      expect(find.text(tester.t.skylab_owner_badge_setting_detail), findsOneWidget);
      tester.expectEverythingTranslated();
    });

    testWidgets('switching it off removes the badges and is remembered', (tester) async {
      await pumpSetting(tester);
      expect(badge, findsOneWidget);

      await tester.tap(setting);
      await tester.pumpAndSettle();

      expect(isOn(tester), isFalse);
      expect(badge, findsNothing);
      expect(await fixture.remembered(), const LibraryPreferences(ownerBadges: false));
      expect(tester.container.read(skylabOwnerBadgesProvider), isFalse);
    });

    testWidgets('switching it back on brings the badges back and is remembered', (tester) async {
      await fixture.remember(const LibraryPreferences(ownerBadges: false));
      await pumpSetting(tester);
      expect(isOn(tester), isFalse);
      expect(badge, findsNothing);

      await tester.tap(setting);
      await tester.pumpAndSettle();

      expect(isOn(tester), isTrue);
      expect(badge, findsOneWidget);
      expect((await fixture.remembered())!.ownerBadges, isTrue);
    });

    testWidgets('changes nothing about the libraries that are shown or searched', (tester) async {
      final chosen = LibraryPreferences(
        global: LibraryScope.custom(const {alexId}),
        searchOverride: LibraryScope.custom(const {blakeId}),
      );
      await fixture.remember(chosen);
      await pumpSetting(tester);

      await tester.tap(setting);
      await tester.pumpAndSettle();

      expect(await fixture.remembered(), chosen.copyWith(ownerBadges: false));
    });

    testWidgets('is a switch to assistive technology, labelled with its title', (tester) async {
      final handle = tester.ensureSemantics();
      await pumpSetting(tester);

      final semantics = tester.getSemantics(setting);
      expect(semantics.label, contains(tester.t.skylab_owner_badge_setting));
      expect(semantics, isSemantics(hasToggledState: true, isToggled: true), reason: 'announced as a switch');

      await tester.tap(setting);
      await tester.pumpAndSettle();
      expect(tester.getSemantics(setting), isSemantics(hasToggledState: true, isToggled: false));
      handle.dispose();
    });
  });
}
