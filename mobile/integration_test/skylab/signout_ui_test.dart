// A choice of libraries across sign-out and sign-in, on a simulator against the disposable
// Immich v3.4.2 server in `skylab/test-env`.
//
//   flutter test integration_test/skylab/signout_ui_test.dart -d <simulator> \
//     --dart-define-from-file=<file made by skylab/test-env/e2e-defines.py>
//
// Signing out empties the app's database, the partner list with it. That must not be taken for
// "nobody shares any more": the stored choice has to be the same afterwards, and after signing
// in again the timeline must hold the chosen library and at no moment anything else.
//
// The app is started once and stays the same app throughout, as on a phone. (Starting it a
// second time inside one test process opens a second database connection, and the sync then
// does not reach the screens.)

import 'dart:convert';
import 'dart:io';

import 'package:easy_localization/easy_localization.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/store.model.dart';
// ignore: library_prefixes
import 'package:immich_mobile/entities/store.entity.dart' as dbStore;
import 'package:immich_mobile/presentation/pages/dev/main_timeline.page.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope_store.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/search.providers.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/widgets/common/user_circle_avatar.dart';
import 'package:immich_ui/immich_ui.dart';
import 'package:path_provider/path_provider.dart';

import '../test_utils/general_helper.dart';
import 'skylab_app.dart';

const _timelineCount = int.fromEnvironment('SKYLAB_E2E_TIMELINE_COUNT');
const _expectationsPath = String.fromEnvironment('SKYLAB_E2E_EXPECTATIONS');

/// Removes what earlier runs stored, so the test starts from the defaults.
Future<void> _forgetStoredChoices() async {
  final folder = Directory('${(await getApplicationSupportDirectory()).path}/skylab');
  if (folder.existsSync()) {
    folder.deleteSync(recursive: true);
  }
}

void main() async {
  await ImmichTestHelper.initialize();

  testWidgets('a choice of libraries survives signing out and signing in again', semanticsEnabled: false, (
    tester,
  ) async {
    final expectations = (jsonDecode(File(_expectationsPath).readAsStringSync()) as Map).cast<String, dynamic>();
    final owners = (expectations['owners'] as Map).cast<String, String>();
    final alexId = owners['alex']!;
    final cases = (expectations['cases'] as List).cast<Map<String, dynamic>>();
    final alexTimeline = (cases.firstWhere((c) => c['name'] == 'all/alex')['expectedIds'] as List)
        .cast<String>()
        .toSet();
    final onlyAlex = LibraryScope.custom({alexId});

    await _forgetStoredChoices();
    await loadApp(tester);
    await signIn(tester);

    var root = ProviderScope.containerOf(tester.element(find.byType(MainTimelinePage)));
    int timelineTotal() => root.read(timelineServiceProvider).totalAssets;
    await waitFor(
      tester,
      () => timelineTotal() == _timelineCount,
      () => 'the first sync ($_timelineCount assets, has ${timelineTotal()})',
      seconds: 300,
    );
    final accountKey = libraryScopeAccountKey(
      serverUrl: dbStore.Store.tryGet(StoreKey.serverUrl),
      userId: owners['owner']!,
    );
    final file = FileLibraryScopeStore(getApplicationSupportDirectory);

    await root.read(skylabLibraryPrefsProvider.notifier).setGlobal(onlyAlex);
    await waitFor(tester, () => timelineTotal() == alexTimeline.length, 'the timeline of the one partner');
    await tester.pump(const Duration(seconds: 1));
    expect((await file.read(accountKey))?.global, onlyAlex);

    // --- Sign out through the profile dialog. The app empties its database while doing so. ---------
    final profile = find.ancestor(
      of: find.descendant(of: find.byType(MainTimelinePage), matching: find.byType(UserCircleAvatar)),
      matching: find.byType(IconButton),
    );
    await tapWhenReady(tester, profile.first);
    await waitForFinder(tester, find.byKey(const Key('app_bar_dialog')));
    await tapWhenReady(tester, find.text('sign_out'.tr()));
    await waitForFinder(tester, find.text('yes'.tr()));
    await tapWhenReady(tester, find.text('yes'.tr()));
    await waitForFinder(tester, find.byType(ImmichURLInput), seconds: 60);
    await tester.pump(const Duration(seconds: 3));
    await checkpoint(tester, '60-signed-out-with-a-choice');

    expect(
      (await file.read(accountKey))?.global,
      onlyAlex,
      reason: 'an emptied database says nothing about who shares: the stored choice must be untouched',
    );

    // --- Sign in again: the choice is in force from the first moment, and never anything wider. ----
    await signIn(tester);
    root = ProviderScope.containerOf(tester.element(find.byType(MainTimelinePage)));
    await waitFor(tester, () => root.read(skylabLibraryPrefsProvider).loaded, 'the stored choices');
    expect(root.read(skylabLibraryPrefsProvider).prefs.global, onlyAlex);

    // From here on the timeline may only ever hold assets of the chosen library. How many of
    // them are back depends on the sync, which in this test harness does not run again after a
    // second sign-in (upstream's sync isolate finds no server address; the same happens with
    // all libraries shown, so it is not the choice of libraries). The count is therefore
    // "the chosen library's assets that are in the database", which may be none.
    final scope = root.read(skylabGlobalScopeProvider);
    expect(scope.problem, ScopeProblem.none, reason: 'the server confirmed that the partner still shares');
    expect(scope.ownerIds, {alexId});
    expect(root.read(skylabLibraryPrefsProvider).removedLibraryNames, isEmpty);

    var most = 0;
    for (var i = 0; i < 60; i++) {
      await tester.pump(const Duration(milliseconds: 250));
      final total = timelineTotal();
      most = total > most ? total : most;
    }
    expect(most, lessThanOrEqualTo(alexTimeline.length), reason: 'never more than the chosen library');
    final request = LocalSearchRequest(
      query: SkylabQuery.empty(),
      ownerIds: {alexId},
      currentUserId: owners['owner']!,
      now: DateTime.now(),
    );
    final inDatabase = await root.read(skylabLocalSearchProvider).count(request);
    expect(timelineTotal(), inDatabase, reason: 'the timeline shows the chosen library and nothing else');
    if (timelineTotal() > 0) {
      final shown = await root.read(timelineServiceProvider).loadAssets(0, timelineTotal());
      expect(shown.map((asset) => (asset as RemoteAsset).ownerId).toSet(), {alexId});
      expect(alexTimeline.containsAll(shown.map((asset) => (asset as RemoteAsset).id)), isTrue);
    }
    // ignore: avoid_print
    print('SKYLAB_SIGNOUT after signing in again the timeline holds ${timelineTotal()} of ${alexTimeline.length}');
    expect(find.byKey(const Key('skylab_app_scope_notice')), findsOneWidget);
    expect((await file.read(accountKey))?.global, onlyAlex);
    await checkpoint(tester, '61-signed-in-again-still-limited');

    // Other test files expect the defaults.
    await root.read(skylabLibraryPrefsProvider.notifier).setGlobal(const LibraryScope.all());
    await tester.pump(const Duration(seconds: 1));
    await _forgetStoredChoices();
  });
}
