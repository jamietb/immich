// Search answers as Immich v4 sends them, read by this app's client (generated from v3.4.2).
//
// The shapes below are answers of real servers (skylab/test-env at v3.4.2 and its copy
// upgraded to v4.0.1, 22 December 2026), shortened to one asset.

import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/compat/server_compat.dart';
import 'package:openapi/api.dart';

const _asset = {
  'id': '6f1d0c4e-0d0e-4b47-9a0b-3c1e1f6b7a10',
  'createdAt': '2026-12-09T14:50:02.000Z',
  'ownerId': '1126ac01-1148-4cac-998e-8e908af2d178',
  'libraryId': null,
  'type': 'IMAGE',
  'originalPath': '/data/upload/owner/a.jpg',
  'originalFileName': 'sav_ow_p1_red_circle.jpg',
  'originalMimeType': 'image/jpeg',
  'thumbhash': null,
  'fileCreatedAt': '2024-05-06T07:08:09.000Z',
  'fileModifiedAt': '2024-05-06T07:08:09.000Z',
  'localDateTime': '2024-05-06T07:08:09.000Z',
  'updatedAt': '2026-12-09T14:50:03.000Z',
  'isFavorite': false,
  'isArchived': false,
  'isTrashed': false,
  'isOffline': false,
  'isEdited': false,
  'visibility': 'timeline',
  'duration': null,
  'livePhotoVideoId': null,
  'people': <dynamic>[],
  'checksum': 'x7rJ0xkY0b9m0y6mT4q8m0J8m3s=',
  'hasMetadata': true,
  'duplicateId': null,
  'width': 640,
  'height': 480,
};

/// `POST /search/smart` with `size: 1` on v4.0.1: no `albums`, no `facets`, no `total`.
Map<String, dynamic> _v4Answer() =>
    jsonDecode(
          jsonEncode({
            'assets': {
              'count': 1,
              'items': [_asset],
              'nextPage': '2',
              'nextCursor': null,
            },
          }),
        )
        as Map<String, dynamic>;

/// The same search on v3.4.2.
Map<String, dynamic> _v3Answer() =>
    jsonDecode(
          jsonEncode({
            'albums': {'total': 0, 'count': 0, 'items': <dynamic>[], 'facets': <dynamic>[]},
            'assets': {
              'total': 1,
              'count': 1,
              'items': [_asset],
              'facets': <dynamic>[],
              'nextPage': '2',
              'nextCursor': null,
            },
          }),
        )
        as Map<String, dynamic>;

void main() {
  group('a search answer of Immich v4', () {
    test('is read by the client, with the same content as the answer of v3.4.2', () {
      final v4 = SearchResponseDto.fromJson(_v4Answer());
      final v3 = SearchResponseDto.fromJson(_v3Answer());

      expect(v4, isNotNull);
      expect(v4!.assets.items.single.id, _asset['id']);
      expect(v4.assets.items.single.originalFileName, 'sav_ow_p1_red_circle.jpg');
      expect(v4.assets.count, 1);
      expect(v4.assets.nextPage, '2', reason: 'the page the fork asks for next');
      expect(v4.assets.nextCursor, isNull);
      expect(v4.assets.total, 1, reason: 'v3.4.2 sent the size of the page here');
      expect(v4.assets.facets, isEmpty);
      expect(v4.albums.items, isEmpty);
      expect(v4.albums.total, 0);
      expect(jsonEncode(v4), jsonEncode(v3), reason: 'nothing else differs');
    });

    test('with nothing found is read too', () {
      final answer = SearchResponseDto.fromJson({
        'assets': {'count': 0, 'items': <dynamic>[], 'nextPage': null, 'nextCursor': null},
      });
      expect(answer!.assets.items, isEmpty);
      expect(answer.assets.total, 0);
      expect(answer.assets.nextPage, isNull, reason: 'the end of the results is still the end');
    });
  });

  group('skylabUpgradeDto', () {
    test('changes nothing in an answer of v3.4.2', () {
      final answer = _v3Answer();
      (answer['assets'] as Map)['total'] = 7;
      (answer['albums'] as Map)['total'] = 3;
      final before = jsonEncode(answer);

      skylabUpgradeDto(answer, 'SearchResponseDto');
      skylabUpgradeDto(answer['assets'] as Map, 'SearchAssetResponseDto');

      expect(jsonEncode(answer), before);
    });

    test('adds only what v4 left out', () {
      final answer = _v4Answer();
      skylabUpgradeDto(answer, 'SearchResponseDto');
      skylabUpgradeDto(answer['assets'] as Map, 'SearchAssetResponseDto');

      expect(answer.keys, unorderedEquals(['assets', 'albums']));
      expect(
        (answer['assets'] as Map).keys,
        unorderedEquals(['count', 'items', 'nextPage', 'nextCursor', 'total', 'facets']),
      );
      expect(answer['albums'], {'total': 0, 'count': 0, 'items': <dynamic>[], 'facets': <dynamic>[]});
    });

    test('takes the total from the items when the answer has no count either', () {
      final assets = <String, dynamic>{
        'items': [_asset, _asset],
      };
      skylabUpgradeDto(assets, 'SearchAssetResponseDto');
      expect(assets['total'], 2);
    });

    test('leaves every other answer alone', () {
      for (final type in ['AssetResponseDto', 'AlbumResponseDto', 'SearchStatisticsResponseDto', 'ServerFeaturesDto']) {
        final answer = <String, dynamic>{'count': 1, 'items': <dynamic>[]};
        skylabUpgradeDto(answer, type);
        expect(answer, {'count': 1, 'items': <dynamic>[]}, reason: type);
      }
    });
  });
}
