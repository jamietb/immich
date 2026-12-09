// Regression pass over the parts of the app the fork did not change: the real app on a
// simulator or device, talking to the disposable Immich v3.4.2 server in `skylab/test-env`.
//
//   flutter test integration_test/skylab/regression_ui_test.dart -d <simulator> \
//     --dart-define-from-file=<file made by skylab/test-env/e2e-defines.py>
//
// Covered: sign-in, the main timeline (contents and scrolling), the photo viewer, creating an
// album, shared links (for a photo and for an album), the partner screens, the backup screens
// and sign-out. What the app shows is compared with what the server holds, by asset, owner,
// album and link ID. Everything the test creates on the server is deleted again at the end.
//
// Not covered here: the photo-library permission is stubbed out (see skylab_app.dart), so
// choosing device albums and switching backup on can only be checked on a real iPhone.

// The IDs below come from --dart-define and are all empty while the analyzer runs,
// which makes it see map literals keyed by them as having duplicate keys.
// ignore_for_file: equal_keys_in_map

import 'dart:async';
import 'package:easy_localization/easy_localization.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/infrastructure/repositories/settings.repository.dart';
import 'package:immich_mobile/pages/backup/backup.page.dart';
import 'package:immich_mobile/pages/backup/backup_album_selection.page.dart';
import 'package:immich_mobile/pages/backup/backup_options.page.dart';
import 'package:immich_mobile/pages/library/partner/partner.page.dart';
import 'package:immich_mobile/pages/library/shared_link/shared_link.page.dart';
import 'package:immich_mobile/pages/library/shared_link/shared_link_edit.page.dart';
import 'package:immich_mobile/presentation/pages/album.page.dart';
import 'package:immich_mobile/presentation/pages/asset_selection_timeline.page.dart';
import 'package:immich_mobile/presentation/pages/create_album.page.dart';
import 'package:immich_mobile/presentation/pages/dev/main_timeline.page.dart';
import 'package:immich_mobile/presentation/pages/library.page.dart';
import 'package:immich_mobile/presentation/pages/partner_detail.page.dart';
import 'package:immich_mobile/presentation/pages/remote_album.page.dart';
import 'package:immich_mobile/presentation/widgets/asset_viewer/asset_viewer.page.dart';
import 'package:immich_mobile/presentation/widgets/asset_viewer/viewer_top_app_bar.widget.dart';
import 'package:immich_mobile/presentation/widgets/backup/backup_toggle_button.widget.dart';
import 'package:immich_mobile/presentation/widgets/images/thumbnail_tile.widget.dart';
import 'package:immich_mobile/presentation/widgets/timeline/timeline.widget.dart';
import 'package:immich_mobile/providers/api.provider.dart';
import 'package:immich_mobile/providers/asset_viewer/asset_viewer.provider.dart';
import 'package:immich_mobile/providers/infrastructure/album.provider.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/services/api.service.dart';
import 'package:immich_mobile/widgets/common/user_circle_avatar.dart';
import 'package:immich_mobile/widgets/shared_link/shared_link_item.dart';
import 'package:immich_ui/immich_ui.dart';
import 'package:openapi/api.dart' as api;

import '../test_utils/general_helper.dart';
import 'skylab_app.dart';

const _timelineCount = int.fromEnvironment('SKYLAB_E2E_TIMELINE_COUNT');
const _ownerCount = int.fromEnvironment('SKYLAB_E2E_OWNER_COUNT');
const _alexCount = int.fromEnvironment('SKYLAB_E2E_ALEX_COUNT');
const _blakeCount = int.fromEnvironment('SKYLAB_E2E_BLAKE_COUNT');
const _alexName = String.fromEnvironment('SKYLAB_E2E_ALEX_NAME');
const _outgoingIds = String.fromEnvironment('SKYLAB_E2E_OUTGOING_IDS');
const _outgoingNames = String.fromEnvironment('SKYLAB_E2E_OUTGOING_NAMES');

/// Albums made by this test start with this, so a failed run's leftovers can be recognised.
const _albumPrefix = 'SkyLab regression';

Finder _within(Type page, Finder matching) => find.descendant(of: find.byType(page), matching: matching);

Finder _tab(IconData icon) => find.descendant(of: find.byType(NavigationBar), matching: find.byIcon(icon));

Iterable<RemoteAsset> _tiles(WidgetTester tester, Finder scope) => tester
    .widgetList<ThumbnailTile>(find.descendant(of: scope, matching: find.byType(ThumbnailTile)))
    .map((tile) => tile.asset)
    .whereType<RemoteAsset>();

/// Leaves [page] the way a user does: with the back or close control it shows.
Future<void> _leave(WidgetTester tester, Type page) async {
  final controls = [
    find.byType(BackButton),
    find.byType(CloseButton),
    find.byIcon(Icons.arrow_back_ios_new_rounded),
    find.byIcon(Icons.arrow_back_ios_rounded),
    find.byIcon(Icons.arrow_back_rounded),
  ];
  for (final control in controls) {
    final onPage = _within(page, control);
    if (tester.any(onPage)) {
      await tapWhenReady(tester, onPage.first);
      await waitForGone(tester, find.byType(page));
      return;
    }
  }
  fail('$page shows no back or close control');
}

/// Fills in nothing and presses "Create link" on the shared-link form, then "Done".
Future<void> _createSharedLink(WidgetTester tester) async {
  await waitForFinder(tester, find.byType(SharedLinkEditPage));
  final create = find.text('create_link'.tr());
  await waitForFinder(tester, create);
  await tester.ensureVisible(create);
  await tester.pump(const Duration(milliseconds: 400));
  await tapWhenReady(tester, create);
  // The form is replaced by the finished link and a "Done" button.
  final done = find.text('done'.tr());
  await waitForFinder(tester, done);
  await tester.pump(const Duration(milliseconds: 400));
}

void main() async {
  await ImmichTestHelper.initialize();

  testWidgets(
    'timeline, viewer, albums, sharing and backup screens work on a real v3.4.2 server',
    semanticsEnabled: false,
    (tester) async {
      await loadApp(tester);
      await signIn(tester);
      expect(_timelineCount, greaterThan(0), reason: 'regenerate the defines file with skylab/test-env/e2e-defines.py');

      final root = ProviderScope.containerOf(tester.element(find.byType(MainTimelinePage)));
      final ApiService server = root.read(apiServiceProvider);

      Future<List<api.SharedLinkResponseDto>> serverLinks() async =>
          await server.sharedLinksApi.getAllSharedLinks() ?? [];
      Future<List<api.AlbumResponseDto>> serverAlbums() async => await server.albumsApi.getAllAlbums() ?? [];

      // Leftovers of an earlier failed run would confuse the counts below.
      for (final album in await serverAlbums()) {
        if (album.albumName.startsWith(_albumPrefix)) {
          await server.albumsApi.deleteAlbum(album.id);
        }
      }
      final linksBefore = {for (final link in await serverLinks()) link.id};
      final createdLinks = <String>{};
      String? createdAlbum;

      try {
        // --- Timeline: everything the server has for this user, and nothing else ---------------------
        int timelineTotal() => root.read(timelineServiceProvider).totalAssets;
        await waitFor(
          tester,
          () => timelineTotal() == _timelineCount,
          () => 'the timeline to hold $_timelineCount assets (it holds ${timelineTotal()})',
          seconds: 300,
        );
        final everything = await root.read(timelineServiceProvider).loadAssets(0, _timelineCount);
        final perOwner = <String, int>{};
        for (final asset in everything.cast<RemoteAsset>()) {
          perOwner[asset.ownerId] = (perOwner[asset.ownerId] ?? 0) + 1;
        }
        // Own assets and the two partners shown in the timeline. The partner whose timeline display
        // is off, the outgoing share and strangers must not appear.
        expect(perOwner, {e2eOwnerId: _ownerCount, e2eAlexId: _alexCount, e2eBlakeId: _blakeCount});
        expect(everything.map((asset) => (asset as RemoteAsset).id).toSet(), hasLength(_timelineCount));

        final timeline = find.byType(MainTimelinePage);
        await waitFor(tester, () => _tiles(tester, timeline).isNotEmpty, 'timeline thumbnails');
        final topTile = _tiles(tester, timeline).first;
        await checkpoint(tester, '20-timeline');

        // Scrolling brings other assets on screen, and back.
        await tester.timedDrag(
          _within(MainTimelinePage, find.byType(ThumbnailTile)).first,
          const Offset(0, -1400),
          const Duration(milliseconds: 500),
        );
        await tester.pump(const Duration(seconds: 2));
        final scrolledIds = _tiles(tester, timeline).map((asset) => asset.id).toSet();
        expect(scrolledIds, isNotEmpty);
        expect(scrolledIds.contains(topTile.id), isFalse, reason: 'the first asset should have scrolled away');
        await checkpoint(tester, '21-timeline-scrolled');
        // Tapping the Photos tab again returns to the top, as it does for a user.
        await tapWhenReady(tester, _tab(Icons.photo_library));
        await waitFor(
          tester,
          () => _tiles(tester, timeline).isNotEmpty && _tiles(tester, timeline).first.id == topTile.id,
          'the timeline to return to its newest asset',
        );
        expect(_tiles(tester, timeline).first.id, topTile.id, reason: 'the Photos tab returns to the newest asset');

        // --- Viewer -----------------------------------------------------------------------------------
        RemoteAsset? shown() => root.read(assetViewerProvider).currentAsset as RemoteAsset?;
        await tapWhenReady(tester, _within(MainTimelinePage, find.byType(ThumbnailTile)).first);
        await waitForFinder(tester, find.byType(AssetViewerPage));
        await waitFor(
          tester,
          () => shown()?.id == topTile.id,
          () => 'the viewer to show ${topTile.id} (shows ${shown()?.id})',
        );
        await tester.pump(const Duration(seconds: 2));
        await checkpoint(tester, '22-viewer');

        // Swiping moves to the next asset in the timeline.
        await tester.timedDrag(find.byType(AssetViewerPage), const Offset(-320, 0), const Duration(milliseconds: 250));
        await waitFor(
          tester,
          () => shown() != null && shown()!.id != topTile.id,
          'the viewer to move to the next asset',
        );
        final second = shown()!;
        expect(second.id, (everything[1] as RemoteAsset).id);
        await tester.pump(const Duration(seconds: 1));

        // --- Sharing a single photo with a link -------------------------------------------------------
        await tapWhenReady(tester, _within(ViewerTopAppBar, find.byIcon(Icons.more_vert_rounded)));
        final shareLink = find.text('share_link'.tr());
        await waitForFinder(tester, shareLink);
        await checkpoint(tester, '23-viewer-menu');
        await tapWhenReady(tester, shareLink);
        await _createSharedLink(tester);
        await checkpoint(tester, '24-shared-link-created');
        final photoLinks = (await serverLinks()).where((link) => !linksBefore.contains(link.id)).toList();
        expect(photoLinks, hasLength(1));
        createdLinks.add(photoLinks.single.id);
        expect(photoLinks.single.type, api.SharedLinkType.INDIVIDUAL);
        expect(photoLinks.single.assets.map((asset) => asset.id), [second.id]);
        await tapWhenReady(tester, find.text('done'.tr()));
        await waitForGone(tester, find.byType(SharedLinkEditPage));

        await tester.pump(const Duration(milliseconds: 600));
        await _leave(tester, AssetViewerPage);

        // --- Albums -----------------------------------------------------------------------------------
        await tapWhenReady(tester, _tab(Icons.photo_album_outlined));
        await waitForFinder(tester, find.byType(AlbumsPage));
        final albumName = '$_albumPrefix ${DateTime.now().millisecondsSinceEpoch}';
        await tapWhenReady(tester, _within(AlbumsPage, find.byIcon(Icons.add_rounded)).first);
        await waitForFinder(tester, find.byType(CreateAlbumPage));
        await tester.enterText(_within(CreateAlbumPage, find.byType(TextField)).first, albumName);
        await tester.pump(const Duration(milliseconds: 300));

        await tapWhenReady(tester, find.text('create_shared_album_page_share_select_photos'.tr()));
        final picker = find.byType(AssetSelectionTimelinePage);
        await waitForFinder(tester, picker);
        await waitFor(tester, () => _tiles(tester, picker).length >= 3, 'photos to choose from');
        await tester.pump(const Duration(seconds: 1));
        final chosen = _tiles(tester, picker).take(3).map((asset) => asset.id).toSet();
        for (var i = 0; i < 3; i++) {
          await tapWhenReady(tester, _within(AssetSelectionTimelinePage, find.byType(ThumbnailTile)).at(i));
          await tester.pump(const Duration(milliseconds: 300));
        }
        await checkpoint(tester, '25-album-select-photos');
        await tapWhenReady(tester, _within(AssetSelectionTimelinePage, find.text('done'.tr())));
        await waitForGone(tester, picker);

        await tapWhenReady(tester, _within(CreateAlbumPage, find.widgetWithText(TextButton, 'create'.tr())));
        final albumPage = find.byType(RemoteAlbumPage);
        await waitForFinder(tester, albumPage);
        final album = root.read(remoteAlbumProvider).albums.singleWhere((candidate) => candidate.name == albumName);
        createdAlbum = album.id;
        // The album holds the three photos and shows them. Photos of different days are in
        // different rows, below the album's header, so not all of them need to be on screen.
        var inAlbum = <String>{};
        var asking = false;
        await waitFor(
          tester,
          () {
            if (!asking) {
              asking = true;
              unawaited(
                root.read(remoteAlbumProvider.notifier).getAssets(album.id).then((assets) {
                  inAlbum = assets.map((asset) => asset.id).toSet();
                  asking = false;
                }),
              );
            }
            return inAlbum.length == 3 && _tiles(tester, albumPage).isNotEmpty;
          },
          () =>
              'the album to hold and show its three photos '
              '(in the album: ${inAlbum.length}, on screen: ${_tiles(tester, albumPage).length})',
        );
        expect(inAlbum, chosen);
        expect(chosen.containsAll(_tiles(tester, albumPage).map((asset) => asset.id)), isTrue);
        final onServer = await server.albumsApi.getAlbumInfo(album.id);
        expect(onServer?.albumName, albumName);
        expect(onServer?.assetCount, 3);
        await checkpoint(tester, '26-album');

        // --- Sharing an album with a link -------------------------------------------------------------
        await tapWhenReady(tester, _within(RemoteAlbumPage, find.byIcon(Icons.more_vert_rounded)).first);
        final albumLinkItem = find.text('create_shared_link'.tr());
        await waitForFinder(tester, albumLinkItem);
        await tapWhenReady(tester, albumLinkItem);
        await _createSharedLink(tester);
        final albumLinks = (await serverLinks())
            .where((link) => !linksBefore.contains(link.id) && !createdLinks.contains(link.id))
            .toList();
        expect(albumLinks, hasLength(1));
        createdLinks.add(albumLinks.single.id);
        expect(albumLinks.single.type, api.SharedLinkType.ALBUM);
        expect(albumLinks.single.album.orElse(null)?.id, album.id);
        await tapWhenReady(tester, find.text('done'.tr()));
        await waitForGone(tester, find.byType(SharedLinkEditPage));

        await tester.pump(const Duration(milliseconds: 600));
        await _leave(tester, RemoteAlbumPage);
        // The list builds its rows as they come on screen, and the test server has more albums
        // than fit: scroll until the new one is there.
        await waitForFinder(tester, find.byType(AlbumsPage));
        final inList = _within(AlbumsPage, find.text(albumName));
        final albumsScroll = _within(AlbumsPage, find.byType(Scrollable)).first;
        for (var i = 0; i < 30 && !tester.any(inList); i++) {
          await tester.drag(albumsScroll, const Offset(0, -300));
          await tester.pump(const Duration(milliseconds: 250));
        }
        await waitForFinder(tester, inList, seconds: 30);
        await checkpoint(tester, '27-album-list');

        // --- Library: shared links and partners -------------------------------------------------------
        await tapWhenReady(tester, _tab(Icons.space_dashboard_outlined));
        await waitForFinder(tester, find.byType(LibraryPage));
        await tapWhenReady(tester, _within(LibraryPage, find.text('shared_links'.tr())));
        await waitForFinder(tester, find.byType(SharedLinkPage));
        await waitFor(
          tester,
          () => tester.widgetList(find.byType(SharedLinkItem)).length == linksBefore.length + 2,
          'the two new links in the shared-links list',
        );
        await checkpoint(tester, '28-shared-links');
        await _leave(tester, SharedLinkPage);

        // People this user shares with (outgoing), as the server lists them.
        final outgoing = await server.partnersApi.getPartners(api.PartnerDirection.sharedBy) ?? [];
        expect(outgoing.map((partner) => partner.id).toSet(), _outgoingIds.split(',').toSet());
        final partnersEntry = _within(LibraryPage, find.text('partners'.tr()));
        await tester.ensureVisible(partnersEntry);
        await tester.pump(const Duration(milliseconds: 400));
        await tapWhenReady(tester, partnersEntry);
        await waitForFinder(tester, find.byType(PartnerPage));
        for (final name in _outgoingNames.split(',')) {
          await waitForFinder(tester, _within(PartnerPage, find.text(name)));
        }
        expect(_within(PartnerPage, find.text(_alexName)), findsNothing, reason: 'incoming shares are not listed here');
        await checkpoint(tester, '29-partners');
        await _leave(tester, PartnerPage);

        // A partner's own library (incoming share): only that partner's assets.
        final partnerEntry = _within(LibraryPage, find.textContaining(_alexName));
        await waitForFinder(tester, partnerEntry);
        await tester.ensureVisible(partnerEntry);
        await tester.pump(const Duration(milliseconds: 400));
        await tapWhenReady(tester, partnerEntry);
        final partnerPage = find.byType(PartnerDetailPage);
        await waitForFinder(tester, partnerPage);
        final partnerScope = ProviderScope.containerOf(
          tester.element(_within(PartnerDetailPage, find.byType(Timeline))),
        );
        int partnerTotal() => partnerScope.read(timelineServiceProvider).totalAssets;
        await waitFor(
          tester,
          () => partnerTotal() == _alexCount,
          () => "the partner's library to hold $_alexCount assets (it holds ${partnerTotal()})",
        );
        final partnerAssets = await partnerScope.read(timelineServiceProvider).loadAssets(0, _alexCount);
        expect(partnerAssets.map((asset) => (asset as RemoteAsset).ownerId).toSet(), {e2eAlexId});
        await waitFor(tester, () => _tiles(tester, partnerPage).isNotEmpty, "the partner's thumbnails");
        expect(_tiles(tester, partnerPage).map((asset) => asset.ownerId).toSet(), {e2eAlexId});
        await checkpoint(tester, '30-partner-library');
        await _leave(tester, PartnerDetailPage);

        // --- Backup screens ---------------------------------------------------------------------------
        await tapWhenReady(tester, _tab(Icons.photo_library_outlined));
        final backupButton = _within(MainTimelinePage, find.byIcon(Icons.backup_rounded));
        await waitForFinder(tester, backupButton);
        await tapWhenReady(tester, backupButton);
        await waitForFinder(tester, find.byType(BackupPage));
        await waitForFinder(tester, _within(BackupPage, find.text('backup_controller_page_albums'.tr())));
        expect(_within(BackupPage, find.text('backup_controller_page_none_selected'.tr())), findsOneWidget);
        // Nothing is selected for backup, so the app offers no switch to turn it on.
        expect(find.byType(BackupToggleButton), findsNothing);
        await checkpoint(tester, '31-backup');

        await tapWhenReady(tester, _within(BackupPage, find.byIcon(Icons.settings_outlined)));
        await waitForFinder(tester, find.byType(BackupOptionsPage));
        await checkpoint(tester, '32-backup-options');
        await _leave(tester, BackupOptionsPage);

        await tapWhenReady(tester, _within(BackupPage, find.text('select'.tr())));
        await waitForFinder(tester, find.byType(BackupAlbumSelectionPage));
        await checkpoint(tester, '33-backup-albums');
        await _leave(tester, BackupAlbumSelectionPage);

        await _leave(tester, BackupPage);
        expect(
          SettingsRepository.instance.appConfig.backup.enabled,
          isFalse,
          reason: 'visiting the backup screens must not switch backup on',
        );
      } finally {
        // Put the test server back the way it was, whatever happened above.
        final leftovers = (await serverLinks()).where((link) => !linksBefore.contains(link.id)).map((link) => link.id);
        for (final id in {...createdLinks, ...leftovers}) {
          await server.sharedLinksApi.removeSharedLink(id);
        }
        for (final album in await serverAlbums()) {
          if (album.id == createdAlbum || album.albumName.startsWith(_albumPrefix)) {
            await server.albumsApi.deleteAlbum(album.id);
          }
        }
      }
      expect(
        {for (final link in await serverLinks()) link.id},
        linksBefore,
        reason: 'the test removes the links it made',
      );
      expect((await serverAlbums()).where((album) => album.albumName.startsWith(_albumPrefix)), isEmpty);

      // --- Sign out -----------------------------------------------------------------------------------
      final profile = find.ancestor(
        of: _within(MainTimelinePage, find.byType(UserCircleAvatar)),
        matching: find.byType(IconButton),
      );
      await waitForFinder(tester, profile);
      await tapWhenReady(tester, profile.first);
      await waitForFinder(tester, find.byKey(const Key('app_bar_dialog')));
      await checkpoint(tester, '34-profile');
      await tapWhenReady(tester, find.text('sign_out'.tr()));
      await waitForFinder(tester, find.text('yes'.tr()));
      await tapWhenReady(tester, find.text('yes'.tr()));
      await waitForFinder(tester, find.byType(ImmichURLInput), seconds: 60);
      await checkpoint(tester, '35-signed-out');
    },
  );
}
