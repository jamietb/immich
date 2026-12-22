// Every kind of answer the app reads from the server, read by the app's own client, on the
// real test server in `skylab/test-env` (or its copy running a newer Immich: see "Rehearsing a
// server upgrade" in docs/skylab/upstream-maintenance.md).
//
//   SKYLAB_E2E_MANIFEST=<skylab/test-env/.state/manifest.json> flutter test test/skylab/e2e
//
// The client is generated from the API of one Immich release and fails on a whole answer when
// one field it requires is missing ("Null check operator used on a null value"). That is how
// Immich v4.0.0 broke every server-side search of the v3.4.2-based app (it removed `albums` and
// `assets.total` from the answer; release 005 put them back for that client). This test asks
// for each answer once, so that the next such change is found here and not by a screen that
// stays empty.
//
// It only reads. The one thing it leaves behind is nothing: the session it opens for the sync
// stream is closed again.

import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:immich_mobile/domain/models/sync_event.model.dart';
import 'package:immich_mobile/infrastructure/repositories/sync_api.repository.dart';
import 'package:immich_mobile/models/server_info/server_version.model.dart';
import 'package:mocktail/mocktail.dart';
import 'package:openapi/api.dart';

import '../../service.mocks.dart';
import 'server_versions.dart';

final _manifestPath = Platform.environment['SKYLAB_E2E_MANIFEST'];

/// Adds the session token to the requests of upstream's sync client.
class _SessionClient extends http.BaseClient {
  final http.Client _inner = http.Client();
  final String _token;

  _SessionClient(this._token);

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) {
    request.headers['Authorization'] = 'Bearer $_token';
    return _inner.send(request);
  }

  @override
  void close() => _inner.close();
}

void main() {
  final manifestPath = _manifestPath;
  if (manifestPath == null) {
    test('server answers', () {}, skip: 'set SKYLAB_E2E_MANIFEST to run against the skylab/test-env server');
    return;
  }

  final manifest = jsonDecode(File(manifestPath).readAsStringSync()) as Map<String, dynamic>;
  final serverUrl = manifest['server']['url'] as String;
  if (!{'127.0.0.1', 'localhost', '::1'}.contains(Uri.parse(serverUrl).host)) {
    throw StateError('Refusing to run against $serverUrl: these tests are for the local test server only');
  }

  Map<String, dynamic> user(String key) => manifest['users'][key] as Map<String, dynamic>;
  final owner = user('owner');
  final ownerId = owner['id'] as String;
  final assets = (manifest['assets'] as List).cast<Map<String, dynamic>>();
  final ownAssetId = assets.firstWhere((asset) => asset['ownerId'] == ownerId)['id'] as String;
  final albumId = manifest['saved']?['albumIds']?['videos'] as String?;

  final client = ApiClient(basePath: '$serverUrl/api')..addDefaultHeader('x-api-key', owner['apiKey'] as String);
  late ServerVersion serverVersion;

  setUpAll(() async {
    final version = (await ServerApi(client).getServerVersion())!;
    serverVersion = ServerVersion.fromDto(version);
    expect(
      testedServerVersions(),
      contains('$serverVersion'),
      reason: 'the versions these tests are for are named in skylab/upstream/baseline.env',
    );
  });

  MetadataSearchDto metadata({int? page, bool withExif = false}) => MetadataSearchDto(
    size: const Optional.present(5),
    page: page == null ? const Optional.absent() : Optional.present(page),
    withExif: withExif ? const Optional.present(true) : const Optional.absent(),
  );

  SmartSearchDto smart({int? page}) => SmartSearchDto(
    query: const Optional.present('red circle'),
    size: const Optional.present(5),
    page: page == null ? const Optional.absent() : Optional.present(page),
  );

  // What the screens of the app ask the server for. An answer that cannot be read throws.
  final answers = <String, Future<Object?> Function()>{
    'GET /server/ping': () => ServerApi(client).pingServer(),
    'GET /server/version': () => ServerApi(client).getServerVersion(),
    'GET /server/features': () => ServerApi(client).getServerFeatures(),
    'GET /server/config': () => ServerApi(client).getServerConfig(),
    'GET /server/about': () => ServerApi(client).getAboutInfo(),
    'GET /server/storage': () => ServerApi(client).getStorage(),
    'GET /server/media-types': () => ServerApi(client).getSupportedMediaTypes(),
    'GET /server/version-history': () => ServerApi(client).getVersionHistory(),
    'GET /users/me': () => UsersApi(client).getMyUser(),
    'GET /users/me/preferences': () => UsersApi(client).getMyPreferences(),
    'GET /users': () => UsersApi(client).searchUsers(),
    'GET /users/{id}': () => UsersApi(client).getUser(user('alex')['id'] as String),
    'GET /partners (shared with me)': () => PartnersApi(client).getPartners(PartnerDirection.sharedWith),
    'GET /partners (shared by me)': () => PartnersApi(client).getPartners(PartnerDirection.sharedBy),
    'GET /albums': () => AlbumsApi(client).getAllAlbums(),
    'GET /albums (shared)': () => AlbumsApi(client).getAllAlbums(isShared: true),
    'GET /albums/statistics': () => AlbumsApi(client).getAlbumStatistics(),
    if (albumId != null) 'GET /albums/{id}': () => AlbumsApi(client).getAlbumInfo(albumId),
    if (albumId != null) 'GET /activities': () => ActivitiesApi(client).getActivities(albumId),
    if (albumId != null) 'GET /activities/statistics': () => ActivitiesApi(client).getActivityStatistics(albumId),
    'GET /assets/{id}': () => AssetsApi(client).getAssetInfo(ownAssetId),
    'GET /assets/{id}/metadata': () => AssetsApi(client).getAssetMetadata(ownAssetId),
    'GET /assets/{id}/ocr': () => AssetsApi(client).getAssetOcr(ownAssetId),
    'GET /assets/statistics': () => AssetsApi(client).getAssetStatistics(),
    'GET /people': () => PeopleApi(client).getAllPeople(),
    'POST /search/metadata': () => SearchApi(client).searchAssets(metadata(withExif: true)),
    'POST /search/metadata, second page': () => SearchApi(client).searchAssets(metadata(page: 2)),
    'POST /search/smart': () => SearchApi(client).searchSmart(smart()),
    'POST /search/smart, second page': () => SearchApi(client).searchSmart(smart(page: 2)),
    'POST /search/statistics': () => SearchApi(client).searchAssetStatistics(StatisticsSearchDto()),
    'POST /search/random': () => SearchApi(client).searchRandom(RandomSearchDto(size: const Optional.present(3))),
    'GET /search/explore': () => SearchApi(client).getExploreData(),
    'GET /search/cities': () => SearchApi(client).getAssetsByCity(),
    'GET /search/suggestions': () => SearchApi(client).getSearchSuggestions(SearchSuggestionType.country),
    'GET /search/places': () => SearchApi(client).searchPlaces('london'),
    'GET /search/person': () => SearchApi(client).searchPerson('a'),
    'GET /memories': () => MemoriesApi(client).searchMemories(),
    'GET /shared-links': () => SharedLinksApi(client).getAllSharedLinks(),
    'GET /sessions': () => SessionsApi(client).getSessions(),
    'GET /stacks': () => StacksApi(client).searchStacks(),
    'GET /tags': () => TagsApi(client).getAllTags(),
    'GET /map/markers': () => MapApi(client).getMapMarkers(),
    'GET /notifications': () => NotificationsApi(client).getNotifications(),
    'POST /auth/validateToken': () => AuthenticationApi(client).validateAccessToken(),
  };

  group('an answer of the server is read by the app', () {
    for (final entry in answers.entries) {
      test(entry.key, () async {
        expect(await entry.value(), isNotNull);
      });
    }

    test('the two search answers carry what the app pages with', () async {
      final ordinary = (await SearchApi(client).searchAssets(metadata()))!;
      expect(ordinary.assets.items, hasLength(5));
      expect(ordinary.assets.nextPage, '2');

      final first = (await SearchApi(client).searchSmart(smart()))!;
      expect(first.assets.items, hasLength(5));
      expect(first.assets.nextPage, '2', reason: 'the fork reads a smart search page by page (`page`)');

      final next = (await SearchApi(client).searchSmart(smart(page: 2)))!;
      expect(
        next.assets.items
            .map((asset) => asset.id)
            .toSet()
            .intersection(first.assets.items.map((asset) => asset.id).toSet()),
        isEmpty,
        reason: 'the second page continues after the first',
      );
    });
  });

  group('signing in and the sync stream', () {
    test('the whole stream of a new session is read by upstream\'s sync client', () async {
      final anonymous = ApiClient(basePath: '$serverUrl/api');
      final login = (await AuthenticationApi(
        anonymous,
      ).login(LoginCredentialDto(email: owner['email'] as String, password: owner['password'] as String)))!;
      expect(login.userId, ownerId);
      expect(login.name, owner['name']);

      final session = _SessionClient(login.accessToken);
      addTearDown(() async {
        await AuthenticationApi(
          ApiClient(basePath: '$serverUrl/api')..addDefaultHeader('Authorization', 'Bearer ${login.accessToken}'),
        ).logout();
        session.close();
      });

      final apiService = MockApiService();
      when(() => apiService.apiClient).thenReturn(ApiClient(basePath: '$serverUrl/api'));

      final events = <SyncEntityType, int>{};
      await SyncApiRepository(apiService).streamChanges(
        (List<SyncEvent> batch, _, _) async {
          for (final event in batch) {
            events.update(event.type, (count) => count + 1, ifAbsent: () => 1);
          }
        },
        serverVersion: serverVersion,
        httpClient: session,
      );

      int count(List<SyncEntityType> types) => types.fold(0, (sum, type) => sum + (events[type] ?? 0));
      final own = assets.where((asset) => asset['ownerId'] == ownerId).length;

      expect(events[SyncEntityType.syncCompleteV1], 1, reason: 'the stream ran to its end: $events');
      expect(count([SyncEntityType.authUserV1, SyncEntityType.authUserV2]), 1);
      expect(count([SyncEntityType.assetV1, SyncEntityType.assetV2]), greaterThanOrEqualTo(own));
      expect(events[SyncEntityType.assetExifV1], greaterThanOrEqualTo(own));
      expect(
        events[SyncEntityType.partnerV1],
        greaterThanOrEqualTo(3),
        reason: 'alex, blake and casey share with owner',
      );
      expect(count([SyncEntityType.partnerAssetV1, SyncEntityType.partnerAssetV2]), greaterThan(0));
      expect(count([SyncEntityType.albumV1, SyncEntityType.albumV2, SyncEntityType.albumV3]), greaterThan(0));
      expect(events[SyncEntityType.albumToAssetV1], greaterThan(0));
    });
  });
}
