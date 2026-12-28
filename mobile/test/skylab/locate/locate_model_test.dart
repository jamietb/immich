// SL-007 – View in timeline: which timeline shows an asset, and why some have none.

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/skylab/locate/locate_model.dart';

const _me = 'me';
const _alex = 'alex';
const _blake = 'blake';
const _stranger = 'stranger';

final _taken = DateTime.utc(2024, 5, 17, 10, 30);

AssetPlacement _row(
  String id, {
  String owner = _me,
  AssetVisibility visibility = AssetVisibility.timeline,
  bool trashed = false,
  String? day = '2024-05-17',
  String? primary,
  DateTime? createdAt,
}) => AssetPlacement(
  assetId: id,
  ownerId: owner,
  visibility: visibility,
  trashed: trashed,
  day: day,
  createdAt: createdAt ?? _taken,
  stackPrimaryId: primary,
);

/// All libraries shown: the user and Alex (in the timeline). Blake shares too, outside it.
const _all = LocateSituation(
  ownUserId: _me,
  shownOwnerIds: {_me, _alex},
  shownIncludesDevice: true,
  sharingPartnerIds: {_alex, _blake},
  browseOnly: false,
);

/// The app limited to Alex's library.
const _alexOnly = LocateSituation(
  ownUserId: _me,
  shownOwnerIds: {_alex},
  shownIncludesDevice: false,
  sharingPartnerIds: {_alex, _blake},
  browseOnly: false,
);

RemoteAsset _asset(String id, String owner) => RemoteAsset(
  id: id,
  name: '$id.jpg',
  ownerId: owner,
  checksum: 'checksum-$id',
  type: AssetType.image,
  createdAt: _taken,
  updatedAt: _taken,
  isEdited: false,
);

void main() {
  group('an asset on the server', () {
    test('the user\'s own, with all libraries shown: the app\'s timeline as it is', () {
      final decision = decideForRemote(placement: _row('a'), primary: null, situation: _all);

      expect(decision, isA<LocateGo>());
      final go = decision as LocateGo;
      expect(go.key, const LocateKey.remote('a'));
      expect(go.day, '2024-05-17');
      expect(go.createdAt, _taken);
      expect(go.scope, const LocateScope.shown());
      expect(go.scope.temporary, isFalse);
      expect(go.throughStack, isFalse);
    });

    test('a partner who is in the timeline: the same timeline', () {
      final go =
          decideForRemote(
                placement: _row('a', owner: _alex),
                primary: null,
                situation: _all,
              )
              as LocateGo;
      expect(go.scope, const LocateScope.shown());
    });

    test('a partner who shares outside the timeline: that partner\'s library, for the occasion', () {
      final go =
          decideForRemote(
                placement: _row('a', owner: _blake),
                primary: null,
                situation: _all,
              )
              as LocateGo;
      expect(go.scope, const LocateScope.partner(_blake));
      expect(go.scope.temporary, isTrue);
    });

    test('the app limited to a partner: the partner\'s assets stay in the app\'s timeline', () {
      final go =
          decideForRemote(
                placement: _row('a', owner: _alex),
                primary: null,
                situation: _alexOnly,
              )
              as LocateGo;
      expect(go.scope, const LocateScope.shown());
    });

    test('the app limited to a partner: the user\'s own asset is shown in the user\'s own library', () {
      final go = decideForRemote(placement: _row('a'), primary: null, situation: _alexOnly) as LocateGo;
      expect(go.scope, const LocateScope.own());
      expect(go.scope.temporary, isTrue);
    });

    test('the app limited to a partner: another partner\'s asset is shown in that partner\'s library', () {
      final go =
          decideForRemote(
                placement: _row('a', owner: _blake),
                primary: null,
                situation: _alexOnly,
              )
              as LocateGo;
      expect(go.scope, const LocateScope.partner(_blake));
    });

    test('an asset the database does not hold', () {
      final no = decideForRemote(placement: null, primary: null, situation: _all) as LocateNo;
      expect(no.why, LocateRefusal.notSynchronised);
    });

    test('an asset of somebody who shares no library is never given a timeline', () {
      // Even if its row were handed over: the owner is checked again.
      final no =
          decideForRemote(
                placement: _row('a', owner: _stranger),
                primary: null,
                situation: _all,
              )
              as LocateNo;
      expect(no.why, LocateRefusal.albumOnly);
      expect(no.ownerId, _stranger);
      expect(ownerWithoutLibrary(_asset('a', _stranger), _all), _stranger);
      expect(ownerWithoutLibrary(_asset('a', _blake), _all), isNull);
      expect(ownerWithoutLibrary(_asset('a', _me), _all), isNull);
    });

    test('a partner who stopped sharing is a stranger from then on', () {
      const afterwards = LocateSituation(
        ownUserId: _me,
        shownOwnerIds: {_me},
        shownIncludesDevice: true,
        sharingPartnerIds: {},
        browseOnly: false,
      );
      expect(ownerWithoutLibrary(_asset('a', _alex), afterwards), _alex);
      final no =
          decideForRemote(
                placement: _row('a', owner: _alex),
                primary: null,
                situation: afterwards,
              )
              as LocateNo;
      expect(no.why, LocateRefusal.albumOnly);
    });

    test('what is not in a timeline says which it is, and nothing is changed to put it there', () {
      LocateRefusal why(AssetPlacement row) =>
          (decideForRemote(placement: row, primary: null, situation: _all) as LocateNo).why;

      expect(why(_row('a', trashed: true)), LocateRefusal.trashed);
      expect(why(_row('a', visibility: AssetVisibility.archive)), LocateRefusal.archived);
      expect(why(_row('a', visibility: AssetVisibility.locked)), LocateRefusal.locked);
      expect(why(_row('a', visibility: AssetVisibility.hidden)), LocateRefusal.hidden);
      expect(why(_row('a', day: null)), LocateRefusal.noDate);
      // In the trash and archived: the trash is said, as the more final of the two.
      expect(why(_row('a', trashed: true, visibility: AssetVisibility.archive)), LocateRefusal.trashed);
    });
  });

  group('a stack', () {
    test('the primary asset is its own tile', () {
      final go =
          decideForRemote(
                placement: _row('p', primary: 'p'),
                primary: null,
                situation: _all,
              )
              as LocateGo;
      expect(go.key, const LocateKey.remote('p'));
      expect(go.throughStack, isFalse);
    });

    test('an asset behind the primary is shown as the stack, at the primary\'s date', () {
      final earlier = DateTime.utc(2024, 5, 16, 23, 59);
      final go =
          decideForRemote(
                placement: _row('member', primary: 'p'),
                primary: _row('p', primary: 'p', day: '2024-05-16', createdAt: earlier),
                situation: _all,
              )
              as LocateGo;

      expect(go.key, const LocateKey.remote('p'));
      expect(go.day, '2024-05-16');
      expect(go.createdAt, earlier);
      expect(go.throughStack, isTrue);
    });

    test('a primary that is missing, somebody else\'s or out of the timeline gives no place', () {
      LocateRefusal why(AssetPlacement? primary) =>
          (decideForRemote(
                    placement: _row('member', primary: 'p'),
                    primary: primary,
                    situation: _all,
                  )
                  as LocateNo)
              .why;

      expect(why(null), LocateRefusal.notSynchronised);
      expect(why(_row('other', primary: 'other')), LocateRefusal.notSynchronised);
      expect(why(_row('p', owner: _alex, primary: 'p')), LocateRefusal.notSynchronised);
      // Half-way through a sync: the stack names a primary that is still behind another.
      expect(why(_row('p', primary: 'other')), LocateRefusal.notSynchronised);
      expect(why(_row('p')), LocateRefusal.notSynchronised);
      expect(why(_row('p', primary: 'p', visibility: AssetVisibility.archive)), LocateRefusal.archived);
      expect(why(_row('p', primary: 'p', trashed: true)), LocateRefusal.trashed);
    });
  });

  group('a photograph that is on the device only', () {
    final photo = DevicePlacement(localId: 'local-1', day: '2024-05-17', createdAt: _taken);

    test('is in the app\'s timeline when the user\'s library is shown', () {
      final go = decideForDevice(placement: photo, situation: _all) as LocateGo;
      expect(go.key, const LocateKey.device('local-1'));
      expect(go.scope, const LocateScope.shown());
    });

    test('is in the user\'s own library when the app is limited to a partner', () {
      final go = decideForDevice(placement: photo, situation: _alexOnly) as LocateGo;
      expect(go.scope, const LocateScope.own());
    });

    test('has no timeline in Browse-only mode, and none is made for it', () {
      const browsing = LocateSituation(
        ownUserId: _me,
        shownOwnerIds: {_me},
        shownIncludesDevice: false,
        sharingPartnerIds: {},
        browseOnly: true,
      );
      expect((decideForDevice(placement: photo, situation: browsing) as LocateNo).why, LocateRefusal.deviceNotShown);
    });

    test('that is gone, or has no date', () {
      expect((decideForDevice(placement: null, situation: _all) as LocateNo).why, LocateRefusal.notSynchronised);
      expect(
        (decideForDevice(
                  placement: DevicePlacement(localId: 'x', day: null, createdAt: _taken),
                  situation: _all,
                )
                as LocateNo)
            .why,
        LocateRefusal.noDate,
      );
    });
  });

  group('the key', () {
    test('an asset on the server is known by its server ID, whatever copy is on the device', () {
      final inSearch = _asset('a', _me);
      final inTimeline = RemoteAsset(
        id: 'a',
        localId: 'device-7',
        name: 'a.jpg',
        ownerId: _me,
        checksum: 'checksum-a',
        type: AssetType.image,
        createdAt: _taken,
        updatedAt: _taken,
        isEdited: false,
      );
      // The reason a hero tag will not do.
      expect(inSearch.heroTag, isNot(inTimeline.heroTag));

      final key = LocateKey.of(inSearch)!;
      expect(key, const LocateKey.remote('a'));
      expect(key.matches(inTimeline), isTrue);
      expect(key.matches(_asset('b', _me)), isFalse);
    });

    test('a photograph of the device is known by its device ID', () {
      final local = LocalAsset(
        id: 'device-7',
        name: 'IMG_7.jpg',
        checksum: null,
        type: AssetType.image,
        createdAt: _taken,
        updatedAt: _taken,
        playbackStyle: AssetPlaybackStyle.image,
        isEdited: false,
      );
      final key = LocateKey.of(local)!;
      expect(key, const LocateKey.device('device-7'));
      expect(key.matches(local), isTrue);
      // Uploaded since: the tile is the server's asset with the same copy on the device.
      expect(
        key.matches(
          RemoteAsset(
            id: 'a',
            localId: 'device-7',
            name: 'IMG_7.jpg',
            ownerId: _me,
            checksum: 'c',
            type: AssetType.image,
            createdAt: _taken,
            updatedAt: _taken,
            isEdited: false,
          ),
        ),
        isTrue,
      );
      expect(key.matches(_asset('a', _me)), isFalse);
    });
  });
}
