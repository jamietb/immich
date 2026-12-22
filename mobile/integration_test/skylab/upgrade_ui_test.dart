// A server upgrade under a signed-in app, on a simulator, in two runs of this file with the
// server replaced in between (skylab/test-env/rehearse-signed-in.sh does all of it):
//
//   1. SKYLAB_UPGRADE_PHASE=before, against the baseline server: the app signs in and syncs
//      the whole library. It is left signed in, and installed (`flutter test --no-uninstall`:
//      without that flag the app and its data are removed when a run ends).
//   2. The baseline server is stopped and a newer Immich is started on a copy of its data, at
//      the same address. To the app this is its server, upgraded.
//   3. SKYLAB_UPGRADE_PHASE=after: the same app starts again. It must still be signed in, hold
//      the same library, pick up a change made while it was closed, and search.
//
// The other simulator tests sign in afresh on the newer server. This one is what a phone that
// is already in use goes through: a session, a database and sync checkpoints made by the old
// server, continued on the new one.
//
// SKYLAB_UPGRADE_STATE is a file of the host that carries what the first run saw to the second.

import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/presentation/pages/dev/main_timeline.page.dart';
import 'package:immich_mobile/presentation/pages/search/paginated_search.provider.dart';
import 'package:immich_mobile/presentation/pages/search/search.page.dart';
import 'package:immich_mobile/providers/background_sync.provider.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/providers/server_info.provider.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/widgets/common/search_field.dart';
import 'package:immich_ui/immich_ui.dart';
import 'package:openapi/api.dart' as api;

import '../test_utils/general_helper.dart';
import 'skylab_app.dart';

const _phase = String.fromEnvironment('SKYLAB_UPGRADE_PHASE');
const _statePath = String.fromEnvironment('SKYLAB_UPGRADE_STATE');
const _timelineCount = int.fromEnvironment('SKYLAB_E2E_TIMELINE_COUNT');
const _ownerApiKey = String.fromEnvironment('SKYLAB_E2E_OWNER_API_KEY');

void main() async {
  await ImmichTestHelper.initialize();

  ProviderContainer rootOf(WidgetTester tester) =>
      ProviderScope.containerOf(tester.element(find.byType(MainTimelinePage)));

  Future<List<RemoteAsset>> timeline(ProviderContainer root) async {
    final service = root.read(timelineServiceProvider);
    return (await service.loadAssets(0, service.totalAssets)).whereType<RemoteAsset>().toList();
  }

  Future<void> wholeLibrary(WidgetTester tester, ProviderContainer root, String what) => waitFor(
    tester,
    () => root.read(timelineServiceProvider).totalAssets == _timelineCount,
    () => '$what ($_timelineCount assets, has ${root.read(timelineServiceProvider).totalAssets})',
    seconds: 300,
  );

  testWidgets('before the upgrade: the app signs in and syncs', semanticsEnabled: false, (tester) async {
    expect(_statePath, isNotEmpty, reason: 'run through skylab/test-env/rehearse-signed-in.sh');
    await loadApp(tester);
    await signIn(tester);

    final root = rootOf(tester);
    await wholeLibrary(tester, root, 'the first sync');
    await root.read(serverInfoProvider.notifier).getServerVersion();

    // An asset of the user's own that is no favourite: the second run marks it on the server.
    final marker = (await timeline(root)).firstWhere((asset) => asset.ownerId == e2eOwnerId && !asset.isFavorite);
    File(_statePath).writeAsStringSync(
      jsonEncode({
        'server': '${root.read(serverInfoProvider).serverVersion}',
        'userId': root.read(currentUserProvider)?.id,
        'timelineCount': _timelineCount,
        'markerAssetId': marker.id,
      }),
    );
    // ignore: avoid_print
    print('SKYLAB_UPGRADE before: server ${root.read(serverInfoProvider).serverVersion}, marker ${marker.id}');
    await checkpoint(tester, '90-before-the-upgrade');
    // No sign-out: the app is left as a phone in use would be.
  }, skip: _phase != 'before');

  testWidgets('after the upgrade: the same app carries on with the newer server', semanticsEnabled: false, (
    tester,
  ) async {
    final before = (jsonDecode(File(_statePath).readAsStringSync()) as Map).cast<String, dynamic>();
    final markerId = before['markerAssetId'] as String;

    // What the user did somewhere else while the app was closed, already on the newer server.
    // The app's client updates an asset with PUT, which v4 keeps beside PATCH.
    expect(_ownerApiKey, isNotEmpty);
    final server = api.AssetsApi(
      api.ApiClient(basePath: '$e2eServer/api')..addDefaultHeader('x-api-key', _ownerApiKey),
    );
    final changed = await server.updateAsset(
      markerId,
      api.UpdateAssetDto(isFavorite: const api.Optional.present(true)),
    );
    expect(changed?.isFavorite, isTrue);
    addTearDown(() => server.updateAsset(markerId, api.UpdateAssetDto(isFavorite: const api.Optional.present(false))));

    await loadApp(tester, keepSession: true);

    // Still signed in: the main screen comes without the login screen.
    await waitFor(
      tester,
      () => tester.any(find.byIcon(Icons.search_rounded)) || tester.any(find.byType(ImmichURLInput)),
      'the main screen or the login screen',
      seconds: 120,
    );
    expect(find.byType(ImmichURLInput), findsNothing, reason: 'the upgrade must not sign the app out');
    await tester.pump(const Duration(seconds: 2));
    if (tester.any(find.text('Skip'))) {
      await tapWhenReady(tester, find.text('Skip'));
      await waitForGone(tester, find.text('Skip'));
    }

    final root = rootOf(tester);
    expect(root.read(currentUserProvider)?.id, before['userId']);
    await root.read(serverInfoProvider.notifier).getServerVersion();
    final now = '${root.read(serverInfoProvider).serverVersion}';
    expect(now, isNot(before['server']), reason: 'the server was to be replaced by a newer one between the two runs');
    // ignore: avoid_print
    print('SKYLAB_UPGRADE after: server ${before['server']} -> $now');

    // The library the old server gave is still there, before anything is fetched again.
    expect(before['timelineCount'], _timelineCount, reason: 'the copy holds what the baseline server held');
    await wholeLibrary(tester, root, 'the library as it was before the upgrade');

    // The sync carries on: the change made on the newer server reaches the device.
    final synced = await root.read(backgroundSyncProvider).syncRemote();
    // ignore: avoid_print
    print('SKYLAB_UPGRADE syncRemote returned $synced');
    var favourite = false;
    for (var attempt = 0; attempt < 120 && !favourite; attempt++) {
      favourite = (await timeline(root)).any((asset) => asset.id == markerId && asset.isFavorite);
      if (!favourite) {
        if (attempt == 30) {
          await root.read(backgroundSyncProvider).syncRemote();
        }
        await tester.pump(const Duration(milliseconds: 500));
      }
    }
    expect(favourite, isTrue, reason: 'the favourite set on the newer server did not reach the device');
    expect(root.read(timelineServiceProvider).totalAssets, _timelineCount, reason: 'nothing lost, nothing doubled');
    await checkpoint(tester, '91-after-the-upgrade-timeline');

    // A search the server answers: the answer of the newer server is read and shown.
    await tester.tap(find.byIcon(Icons.search_rounded));
    await waitForFinder(tester, find.byKey(const Key('search_text_field')));
    final container = ProviderScope.containerOf(tester.element(find.byType(SearchPage)));
    final field = tester.widget<SearchField>(find.byKey(const Key('search_text_field')));
    field.controller!.text = 'red circle';
    field.onSubmitted!('red circle');
    await tester.pump(const Duration(milliseconds: 300));
    await waitFor(
      tester,
      () {
        final state = container.read(paginatedSearchProvider);
        return !state.isLoading && (state.assets.isNotEmpty || state.skylab.lastStop != null);
      },
      () {
        final state = container.read(paginatedSearchProvider);
        return 'the smart search (loading=${state.isLoading}, results=${state.assets.length}, '
            'lastStop=${state.skylab.lastStop}, problem=${state.skylab.problem})';
      },
    );
    final found = container.read(paginatedSearchProvider);
    expect(found.skylab.hasFailed, isFalse, reason: 'the request failed or its answer could not be read');
    expect(found.assets, isNotEmpty, reason: 'a smart search on the newer server shows results');
    await checkpoint(tester, '92-after-the-upgrade-search');
  }, skip: _phase != 'after');
}
