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

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/store.model.dart';
// ignore: library_prefixes
import 'package:immich_mobile/entities/store.entity.dart' as dbStore;
import 'package:immich_mobile/presentation/pages/search/paginated_search.provider.dart';
import 'package:immich_mobile/presentation/pages/search/search.page.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope_store.dart';
import 'package:immich_mobile/widgets/common/search_field.dart';

import '../test_utils/general_helper.dart';
import 'skylab_app.dart';

const _timelineCount = int.fromEnvironment('SKYLAB_E2E_TIMELINE_COUNT');

void main() async {
  await ImmichTestHelper.initialize();

  testWidgets('search can be limited to chosen libraries on a real v3.4.2 server', semanticsEnabled: false, (
    tester,
  ) async {
    await loadApp(tester);
    await signIn(tester);

    final searchTab = find.byIcon(Icons.search_rounded);
    await tester.tap(searchTab);
    final chip = find.byKey(const Key('skylab_library_scope_chip'));
    await waitForFinder(tester, chip);

    final container = ProviderScope.containerOf(tester.element(find.byType(SearchPage)));
    expect(container.read(currentUserProvider)?.id, e2eOwnerId);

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
    expect(directory.searchablePartnerIds, {e2eAlexId, e2eBlakeId});
    expect(directory.partner(e2eCaseyId)?.searchable, isFalse);

    // --- Default scope: upstream behaviour ------------------------------------------------------
    expect(container.read(skylabLibraryPrefsProvider).prefs.search, const LibraryScope.all());
    await chooseTextSearch(Icons.abc_rounded);
    await submit('beach');
    await searchSettled('the unrestricted file name search');
    expect(owners().toSet(), {e2eOwnerId, e2eAlexId, e2eBlakeId});
    expect(owners(), hasLength(12));
    await checkpoint(tester, '04-search-all-libraries');

    // A search within chosen libraries is answered from the app's database, so the first sync
    // has to be complete before its results can be compared with the server's.
    await waitFor(
      tester,
      () => container.read(timelineServiceProvider).totalAssets == _timelineCount,
      () => 'the first sync ($_timelineCount assets, has ${container.read(timelineServiceProvider).totalAssets})',
      seconds: 300,
    );

    // --- Partner A only: the same query is re-run for the new scope ------------------------------
    await tester.tap(chip);
    await waitForFinder(tester, find.byKey(const Key('skylab_scope_apply')));
    await checkpoint(tester, '05-library-picker');
    await tester.tap(find.byKey(const Key('skylab_scope_own_library')));
    await tester.pump(const Duration(milliseconds: 300));
    await tester.tap(find.byKey(const Key('skylab_scope_partner_$e2eBlakeId')));
    await tester.pump(const Duration(milliseconds: 300));
    await checkpoint(tester, '06-library-picker-partner-a');
    await tester.tap(find.byKey(const Key('skylab_scope_apply')));
    await waitFor(
      tester,
      () => container.read(skylabLibraryPrefsProvider).prefs.searchOverride == LibraryScope.custom({e2eAlexId}),
      'the scope to be applied',
    );
    await waitFor(tester, () => owners().isNotEmpty && owners().every((id) => id == e2eAlexId), 'partner A results');
    await searchSettled('the partner A search');
    expect(owners(), hasLength(4));
    expect(owners().toSet(), {e2eAlexId});
    expect(find.byKey(const Key('skylab_scope_banner')), findsOneWidget);
    await checkpoint(tester, '07-search-partner-a');

    // --- Later server pages: 1,200 newer files of the user's come before the partner's five -------
    await submit('bulk');
    await searchSettled('the paged search');
    expect(owners().toSet(), {e2eAlexId});
    expect(owners(), hasLength(5));
    // Since SL-004 a file name search within chosen libraries is answered by the app's own
    // database: complete in one go, with an exact count, and no server page is scanned.
    expect(container.read(paginatedSearchProvider).skylab.local, isTrue);
    expect(container.read(paginatedSearchProvider).skylab.total, 5);
    expect(container.read(paginatedSearchProvider).skylab.scanned, 0);
    await checkpoint(tester, '08-search-partner-a-paged');

    // --- Smart search within partner A ----------------------------------------------------------
    await chooseTextSearch(Icons.image_search_rounded);
    await submit('red circle');
    await searchSettled('the smart search');
    expect(owners(), isNotEmpty);
    expect(owners().toSet(), {e2eAlexId});
    expect(container.read(paginatedSearchProvider).skylab.smart, isTrue);
    await checkpoint(tester, '09-smart-search-partner-a');

    // --- All partners, never my own -------------------------------------------------------------
    await container.read(skylabLibraryPrefsProvider.notifier).setSearchOverride(const LibraryScope.allPartners());
    await waitFor(tester, () => owners().contains(e2eBlakeId), 'all-partner results');
    await searchSettled('the all-partners search');
    expect(owners().toSet(), {e2eAlexId, e2eBlakeId});
    await checkpoint(tester, '10-smart-search-all-partners');

    // --- Reset from the banner returns to everything --------------------------------------------
    await tester.tap(find.byKey(const Key('skylab_scope_banner_reset')));
    await waitFor(tester, () => owners().contains(e2eOwnerId), 'unrestricted results after reset');
    expect(container.read(skylabLibraryPrefsProvider).prefs.searchOverride, isNull);
    expect(container.read(skylabLibraryPrefsProvider).prefs.search, const LibraryScope.all());
    expect(find.byKey(const Key('skylab_scope_banner')), findsNothing);

    // Leave a restricted scope behind for the restart test below.
    await container
        .read(skylabLibraryPrefsProvider.notifier)
        .setSearchOverride(LibraryScope.custom({e2eAlexId, e2eBlakeId}));
    await tester.pump(const Duration(seconds: 1));
  });

  testWidgets('the chosen scope is still there after the app restarts', (tester) async {
    // A fresh provider scope over the same on-disk state is what a relaunch gives the app.
    final container = ProviderContainer();
    addTearDown(container.dispose);
    final store = container.read(skylabLibraryScopeStoreProvider);
    final accountKey = libraryScopeAccountKey(serverUrl: dbStore.Store.tryGet(StoreKey.serverUrl), userId: e2eOwnerId);
    final stored = await store.read(accountKey);

    expect(stored?.searchOverride, LibraryScope.custom({e2eAlexId, e2eBlakeId}));
    expect(stored?.global, const LibraryScope.all(), reason: 'the search choice must not leak into the app-wide one');
  });
}
