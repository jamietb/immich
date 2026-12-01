// SL-001 on a simulator or device: the real app, its real login and search screens,
// talking to the disposable Immich v3.4.2 server in `skylab/test-env`.
//
//   flutter test integration_test/skylab/partner_search_ui_test.dart -d <simulator> \
//     --dart-define-from-file=<file made by skylab/test-env/e2e-defines.py>
//
// Results are checked by asset owner ID read from the app's own state, not by how
// the screen looks. Lines starting with "SKYLAB_CHECKPOINT" mark moments worth a
// screenshot (`xcrun simctl io <device> screenshot`).

// The IDs below come from --dart-define and are all empty while the analyzer runs,
// which makes it see set literals of them as duplicates.
// ignore_for_file: equal_elements_in_set, prefer_const_literals_to_create_immutables

import 'dart:io';
import 'dart:ui' as ui;

import 'package:easy_localization/easy_localization.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/constants/enums.dart';
import 'package:immich_mobile/data/store.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/store.model.dart';
import 'package:immich_mobile/domain/utils/background_sync.dart';
// ignore: library_prefixes
import 'package:immich_mobile/entities/store.entity.dart' as dbStore;
import 'package:immich_mobile/infrastructure/repositories/settings.repository.dart';
import 'package:immich_mobile/main.dart' as app;
import 'package:immich_mobile/presentation/pages/search/paginated_search.provider.dart';
import 'package:immich_mobile/presentation/pages/search/search.page.dart';
import 'package:immich_mobile/providers/background_sync.provider.dart';
import 'package:immich_mobile/providers/gallery_permission.provider.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope_store.dart';
import 'package:immich_mobile/utils/bootstrap.dart';
import 'package:immich_mobile/widgets/common/search_field.dart';
import 'package:immich_ui/immich_ui.dart';

import '../test_utils/general_helper.dart';

const _server = String.fromEnvironment('SKYLAB_E2E_SERVER');
const _email = String.fromEnvironment('SKYLAB_E2E_EMAIL');
const _password = String.fromEnvironment('SKYLAB_E2E_PASSWORD');
const _ownerId = String.fromEnvironment('SKYLAB_E2E_OWNER_ID');
const _alexId = String.fromEnvironment('SKYLAB_E2E_ALEX_ID');
const _blakeId = String.fromEnvironment('SKYLAB_E2E_BLAKE_ID');
const _caseyId = String.fromEnvironment('SKYLAB_E2E_CASEY_ID');
const _shots = String.fromEnvironment('SKYLAB_E2E_SHOTS');

Future<void> waitFor(WidgetTester tester, bool Function() condition, String what, {int seconds = 90}) async {
  final deadline = DateTime.now().add(Duration(seconds: seconds));
  while (!condition()) {
    if (DateTime.now().isAfter(deadline)) {
      fail('Timed out after ${seconds}s waiting for $what');
    }
    await tester.pump(const Duration(milliseconds: 200));
  }
}

Future<void> waitForFinder(WidgetTester tester, Finder finder, {int seconds = 90}) =>
    waitFor(tester, () => tester.any(finder), '$finder', seconds: seconds);

/// Marks a moment worth looking at. With SKYLAB_E2E_SHOTS set to a folder, the app's own
/// rendering is saved there as a PNG (system alerts are not part of it).
Future<void> checkpoint(WidgetTester tester, String name) async {
  await tester.pump(const Duration(milliseconds: 800));
  // ignore: avoid_print
  print('SKYLAB_CHECKPOINT $name');
  if (_shots.isEmpty) {
    return;
  }
  final view = tester.binding.renderViews.first;
  final layer = view.debugLayer! as OffsetLayer;
  // The layer is in physical pixels; half size keeps the files small.
  final image = await layer.toImage(Offset.zero & (view.size * view.flutterView.devicePixelRatio), pixelRatio: 0.5);
  final bytes = await image.toByteData(format: ui.ImageByteFormat.png);
  image.dispose();
  File('$_shots/$name.png').writeAsBytesSync(bytes!.buffer.asUint8List());
}

/// Answers "photo access?" without the system prompt, which no test can tap. The feature
/// under test only needs the server, so the photo library is simply reported as not allowed.
class _NoPromptGalleryPermission extends GalleryPermissionNotifier {
  _NoPromptGalleryPermission(super.service);

  @override
  Future<DevicePermissionStatus> requestGalleryPermission() async => state = DevicePermissionStatus.denied;

  @override
  Future<DevicePermissionStatus> getGalleryPermissionStatus() async => state = DevicePermissionStatus.denied;
}

/// Syncs with the server as usual but leaves the device's photo library alone. The local
/// photo sync raises a full-screen system prompt on first run, which stops the app drawing.
class _ServerOnlySync extends BackgroundSyncManager {
  @override
  Future<void> syncLocal({bool full = false}) async {}

  @override
  Future<void> hashAssets() async {}

  @override
  Future<void> syncLinkedAlbum() async {}

  @override
  Future<void> syncCloudIds() async {}
}

/// Starts the real app, signed out, like `ImmichTestHelper.loadApp`.
Future<void> loadApp(WidgetTester tester) async {
  await EasyLocalization.ensureInitialized();
  final (dataController, apiService) = await Bootstrap.initDomain();
  await dbStore.Store.clear();
  await tester.pumpWidget(
    ProviderScope(
      overrides: [
        ...Store.overrideWith(dataController: dataController, apiService: apiService),
        galleryPermissionNotifier.overrideWith(
          (ref) => _NoPromptGalleryPermission(ref.watch(galleryPermissionServiceProvider)),
        ),
        backgroundSyncProvider.overrideWith((ref) {
          final manager = _ServerOnlySync();
          ref.onDispose(manager.cancel);
          return manager;
        }),
      ],
      child: const app.MainWidget(),
    ),
  );
  await EasyLocalization.ensureInitialized();
}

Finder fieldIn(Type inputType) => find.descendant(of: find.byType(inputType), matching: find.byType(EditableText));

void main() async {
  await ImmichTestHelper.initialize();

  testWidgets('search can be limited to chosen libraries on a real v3.4.2 server', semanticsEnabled: false, (
    tester,
  ) async {
    await loadApp(tester);
    expect(_server, isNotEmpty, reason: 'run with --dart-define-from-file (see the header of this file)');

    // --- Login through the normal login screen -------------------------------------------------
    await waitForFinder(tester, find.byType(ImmichURLInput));
    await checkpoint(tester, '01-login-server');
    await tester.enterText(fieldIn(ImmichURLInput), _server);
    await tester.pump();
    await tester.testTextInput.receiveAction(TextInputAction.next);

    await waitForFinder(tester, find.byType(ImmichPasswordInput));
    await tester.enterText(fieldIn(ImmichEmailInput), _email);
    await tester.enterText(fieldIn(ImmichPasswordInput), _password);
    await tester.pump();
    await checkpoint(tester, '02-login-credentials');
    await tester.testTextInput.receiveAction(TextInputAction.go);

    // --- The main screen appears and nothing was switched on behind the user's back ------------
    final searchTab = find.byIcon(Icons.search_rounded);
    await waitForFinder(tester, searchTab, seconds: 120);
    // A first launch shows the "What's new" sheet over the tabs.
    await tester.pump(const Duration(seconds: 2));
    if (tester.any(find.text('Skip'))) {
      await tester.tap(find.text('Skip'));
      await waitFor(tester, () => !tester.any(find.text('Skip')), 'the "What\'s new" sheet to close');
    }
    expect(SettingsRepository.instance.appConfig.backup.enabled, isFalse, reason: 'backup must stay off by default');
    await tester.pump(const Duration(seconds: 3));
    await checkpoint(tester, '03-timeline');

    await tester.tap(searchTab);
    final chip = find.byKey(const Key('skylab_library_scope_chip'));
    await waitForFinder(tester, chip);

    final container = ProviderScope.containerOf(tester.element(find.byType(SearchPage)));
    expect(container.read(currentUserProvider)?.id, _ownerId);

    List<String> owners() =>
        container.read(paginatedSearchProvider).assets.whereType<RemoteAsset>().map((asset) => asset.ownerId).toList();

    Future<void> searchSettled(String what) async {
      bool settled() {
        final state = container.read(paginatedSearchProvider);
        return !state.isLoading && (state.assets.isNotEmpty || state.skylab.lastStop != null);
      }

      try {
        await waitFor(tester, settled, what);
      } on TestFailure {
        final state = container.read(paginatedSearchProvider);
        fail(
          'Timed out waiting for $what: loading=${state.isLoading}, results=${state.assets.length}, '
          'nextPage=${state.nextPage}, lastStop=${state.skylab.lastStop}, scanned=${state.skylab.scanned}, '
          'problem=${state.skylab.problem}',
        );
      }
    }

    Future<void> chooseTextSearch(IconData icon) async {
      await tester.tap(find.byIcon(Icons.more_vert_rounded));
      await tester.pump(const Duration(milliseconds: 600));
      await tester.tap(find.byIcon(icon).last);
      await tester.pump(const Duration(milliseconds: 600));
    }

    // Submits through the field's own callback. The simulated keyboard's "search" key only
    // reaches the field the first time in a live run.
    Future<void> submit(String text) async {
      final field = tester.widget<SearchField>(find.byKey(const Key('search_text_field')));
      field.controller!.text = text;
      field.onSubmitted!(text);
      await tester.pump(const Duration(milliseconds: 300));
    }

    // The partner list comes from the synced database and from the server. Asking the server
    // here is what opening the library sheet does, and does not depend on the first sync.
    await container.read(skylabLibraryDirectoryProvider.notifier).refresh();
    await waitFor(
      tester,
      () => (container.read(skylabLibraryDirectoryProvider)?.partners.length ?? 0) >= 3,
      'the partner list (alex, blake, casey)',
      seconds: 120,
    );
    final directory = container.read(skylabLibraryDirectoryProvider)!;
    expect(directory.searchablePartnerIds, {_alexId, _blakeId});
    expect(directory.partner(_caseyId)?.searchable, isFalse);

    // --- Default scope: upstream behaviour ------------------------------------------------------
    expect(container.read(skylabLibraryScopeProvider).scope, const LibraryScope.all());
    await chooseTextSearch(Icons.abc_rounded);
    await submit('beach');
    await searchSettled('the unrestricted file name search');
    expect(owners().toSet(), {_ownerId, _alexId, _blakeId});
    expect(owners(), hasLength(12));
    await checkpoint(tester, '04-search-all-libraries');

    // --- Partner A only: the same query is re-run for the new scope ------------------------------
    await tester.tap(chip);
    await waitForFinder(tester, find.byKey(const Key('skylab_scope_apply')));
    await checkpoint(tester, '05-library-picker');
    await tester.tap(find.byKey(const Key('skylab_scope_own_library')));
    await tester.pump(const Duration(milliseconds: 300));
    await tester.tap(find.byKey(const Key('skylab_scope_partner_$_blakeId')));
    await tester.pump(const Duration(milliseconds: 300));
    await checkpoint(tester, '06-library-picker-partner-a');
    await tester.tap(find.byKey(const Key('skylab_scope_apply')));
    await waitFor(
      tester,
      () => container.read(skylabLibraryScopeProvider).scope == LibraryScope.custom({_alexId}),
      'the scope to be applied',
    );
    await waitFor(tester, () => owners().isNotEmpty && owners().every((id) => id == _alexId), 'partner A results');
    await searchSettled('the partner A search');
    expect(owners(), hasLength(4));
    expect(owners().toSet(), {_alexId});
    expect(find.byKey(const Key('skylab_scope_banner')), findsOneWidget);
    await checkpoint(tester, '07-search-partner-a');

    // --- Later server pages: 1,200 newer files of the user's come before the partner's five -------
    await submit('bulk');
    await searchSettled('the paged search');
    expect(owners().toSet(), {_alexId});
    expect(owners(), hasLength(5));
    expect(container.read(paginatedSearchProvider).skylab.scanned, 1210);
    await checkpoint(tester, '08-search-partner-a-paged');

    // --- Smart search within partner A ----------------------------------------------------------
    await chooseTextSearch(Icons.image_search_rounded);
    await submit('red circle');
    await searchSettled('the smart search');
    expect(owners(), isNotEmpty);
    expect(owners().toSet(), {_alexId});
    expect(container.read(paginatedSearchProvider).skylab.smart, isTrue);
    await checkpoint(tester, '09-smart-search-partner-a');

    // --- All partners, never my own -------------------------------------------------------------
    await container.read(skylabLibraryScopeProvider.notifier).select(const LibraryScope.allPartners());
    await waitFor(tester, () => owners().contains(_blakeId), 'all-partner results');
    await searchSettled('the all-partners search');
    expect(owners().toSet(), {_alexId, _blakeId});
    await checkpoint(tester, '10-smart-search-all-partners');

    // --- Reset from the banner returns to everything --------------------------------------------
    await tester.tap(find.byKey(const Key('skylab_scope_banner_reset')));
    await waitFor(tester, () => owners().contains(_ownerId), 'unrestricted results after reset');
    expect(container.read(skylabLibraryScopeProvider).scope, const LibraryScope.all());
    expect(find.byKey(const Key('skylab_scope_banner')), findsNothing);

    // Leave a restricted scope behind for the restart test below.
    await container.read(skylabLibraryScopeProvider.notifier).select(LibraryScope.custom({_alexId, _blakeId}));
    await tester.pump(const Duration(seconds: 1));
  });

  testWidgets('the chosen scope is still there after the app restarts', (tester) async {
    // A fresh provider scope over the same on-disk state is what a relaunch gives the app.
    final container = ProviderContainer();
    addTearDown(container.dispose);
    final store = container.read(skylabLibraryScopeStoreProvider);
    final accountKey = libraryScopeAccountKey(serverUrl: dbStore.Store.tryGet(StoreKey.serverUrl), userId: _ownerId);
    final stored = await store.read(accountKey);

    expect(stored, LibraryScope.custom({_alexId, _blakeId}));
  });
}
