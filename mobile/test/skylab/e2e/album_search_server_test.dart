// What Immich v3.4.2 does with a search that is limited to albums, asked of the real test
// server in `skylab/test-env` (the `sav_` data of seed_saved.py).
//
//   SKYLAB_E2E_MANIFEST=<skylab/test-env/.state/manifest.json> flutter test test/skylab/e2e
//
// The app relies on three things the API documentation does not spell out. They are pinned
// here, so that a server that behaves differently is noticed by a failing test and not by
// wrong search results:
//   1. an ordinary (metadata) search limited to an album returns the assets of EVERY member;
//   2. a smart search limited to an album still only covers the user's own library and the
//      partners shown in the timeline;
//   3. several albums mean "in all of them", not "in any of them".

import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/infrastructure/repositories/search_api.repository.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:openapi/api.dart' as api;

final _manifestPath = Platform.environment['SKYLAB_E2E_MANIFEST'];

void main() {
  final manifestPath = _manifestPath;
  if (manifestPath == null) {
    test(
      'album search on the server',
      () {},
      skip: 'set SKYLAB_E2E_MANIFEST to run against the skylab/test-env server',
    );
    return;
  }

  final manifest = jsonDecode(File(manifestPath).readAsStringSync()) as Map<String, dynamic>;
  final serverUrl = manifest['server']['url'] as String;
  if (!{'127.0.0.1', 'localhost', '::1'}.contains(Uri.parse(serverUrl).host)) {
    throw StateError('Refusing to run against $serverUrl: these tests are for the local test server only');
  }
  final saved = manifest['saved'] as Map<String, dynamic>?;
  if (saved == null) {
    test('album search on the server', () {}, skip: 'run skylab/test-env/seed_saved.py first');
    return;
  }

  String userId(String key) => manifest['users'][key]['id'] as String;
  final owner = userId('owner');
  final alex = userId('alex');
  final blake = userId('blake');
  final member = saved['nonPartnerMember']['userId'] as String;
  final videos = saved['albumIds']['videos'] as String;
  final mixed = saved['albumIds']['mixed'] as String;

  final repository = SearchApiRepository(
    api.SearchApi(
      api.ApiClient(basePath: '$serverUrl/api')
        ..addDefaultHeader('x-api-key', manifest['users']['owner']['apiKey'] as String),
    ),
  );
  final onlyVideos = emptySearchFilter().copyWith(mediaType: AssetType.video);
  final smart = emptySearchFilter().copyWith(context: saved['smartQuery'] as String);

  Future<List<api.AssetResponseDto>> ask(dynamic filter, List<String> albumIds) async =>
      (await repository.search(filter, 1, size: 500, albumIds: albumIds))!.assets.items;

  test('the member who is no partner is who the test data says', () {
    expect({owner, alex, blake}, isNot(contains(member)));
  });

  test('an ordinary search limited to an album returns every member\'s assets', () async {
    final items = await ask(onlyVideos, [videos]);

    expect(items, hasLength(9));
    expect(items.map((item) => item.ownerId).toSet(), {owner, alex, blake, member});
    expect(items.every((item) => item.type == api.AssetTypeEnum.VIDEO), isTrue);
  });

  test('a smart search limited to an album covers the user and the timeline partners only', () async {
    final items = await ask(smart, [videos]);

    expect(items, isNotEmpty);
    expect(items.map((item) => item.ownerId).toSet(), {owner, alex, blake});
    expect(items.map((item) => item.ownerId), isNot(contains(member)));
    // Limited to the album: nothing of the rest of the library, however well it matches.
    final everything = await ask(smart, const []);
    expect(everything.length, greaterThan(items.length));
  });

  test('several albums mean "in all of them"', () async {
    final both = await ask(onlyVideos, [videos, mixed]);
    final inVideos = {
      for (final item in await ask(onlyVideos, [videos])) item.id,
    };
    final inMixed = {
      for (final item in await ask(onlyVideos, [mixed])) item.id,
    };

    expect({for (final item in both) item.id}, inVideos.intersection(inMixed));
    expect(both, hasLength(3));
    expect(inVideos.union(inMixed).length, greaterThan(both.length), reason: 'so "any of these" is not this');
  });

  test('without an album the request is the one it always was', () async {
    final items = await ask(onlyVideos, const []);
    expect(items.map((item) => item.ownerId).toSet(), {owner, alex, blake});
  });
}
