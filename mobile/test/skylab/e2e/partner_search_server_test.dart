// SL-001 end-to-end checks against a real, unmodified Immich server (v3.4.2, and the newer
// versions named in skylab/upstream/baseline.env).
//
// Runs the app's own search code (request building, paging, owner filtering,
// partner discovery) against the disposable server in `skylab/test-env`, and
// checks every result by asset ID and owner ID from that server's manifest.
//
// Skipped unless SKYLAB_E2E_MANIFEST points at `skylab/test-env/.state/manifest.json`:
//
//   SKYLAB_E2E_MANIFEST=../skylab/test-env/.state/manifest.json \
//     flutter test test/skylab/e2e/partner_search_server_test.dart
//
// The test only ever talks to the loopback address in the manifest.

import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/infrastructure/repositories/search_api.repository.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/utils/option.dart';
import 'package:openapi/api.dart' as api;

import 'server_versions.dart';

final _manifestPath = Platform.environment['SKYLAB_E2E_MANIFEST'];

class Manifest {
  final Map<String, dynamic> json;

  Manifest(this.json);

  String get serverUrl => json['server']['url'] as String;

  String userId(String key) => json['users'][key]['id'] as String;

  String apiKey(String key) => json['users'][key]['apiKey'] as String;

  List<Map<String, dynamic>> get assets => (json['assets'] as List).cast<Map<String, dynamic>>();

  /// IDs of the manifest assets owned by one of [owners] that satisfy [where].
  Set<String> assetIds(Iterable<String> owners, bool Function(Map<String, dynamic> asset) where) => {
    for (final asset in assets)
      if (owners.contains(asset['owner']) && where(asset)) asset['id'] as String,
  };

  String ownerKeyOf(String ownerId) =>
      (json['users'] as Map<String, dynamic>).entries.firstWhere((entry) => entry.value['id'] == ownerId).key;
}

void main() {
  final manifestPath = _manifestPath;
  if (manifestPath == null) {
    test('server end-to-end tests', () {}, skip: 'set SKYLAB_E2E_MANIFEST to run against the skylab/test-env server');
    return;
  }

  final manifest = Manifest(jsonDecode(File(manifestPath).readAsStringSync()) as Map<String, dynamic>);
  final serverUri = Uri.parse(manifest.serverUrl);
  if (!{'127.0.0.1', 'localhost', '::1'}.contains(serverUri.host)) {
    throw StateError('Refusing to run against ${serverUri.host}: these tests are for the local test server only');
  }

  api.ApiClient clientFor(String userKey) =>
      api.ApiClient(basePath: '${manifest.serverUrl}/api')..addDefaultHeader('x-api-key', manifest.apiKey(userKey));

  final owner = manifest.userId('owner');
  final alex = manifest.userId('alex');
  final blake = manifest.userId('blake');
  final casey = manifest.userId('casey');
  final neverVisible = {
    for (final key in ['casey', 'frankie', 'evan', 'dana']) manifest.userId(key),
  };

  final ownerClient = clientFor('owner');
  final searchRepository = SearchApiRepository(api.SearchApi(ownerClient));

  SearchFilter filter({
    String? filename,
    String? context,
    String? description,
    String? ocr,
    SearchLocationFilter location = const SearchLocationFilter(),
    SearchCameraFilter camera = const SearchCameraFilter(),
    SearchDateFilter date = const SearchDateFilter(),
    AssetType mediaType = AssetType.other,
    bool isFavorite = false,
  }) => SearchFilter(
    filename: filename,
    context: context,
    description: description,
    ocr: ocr,
    people: const {},
    tags: const {},
    location: location,
    camera: camera,
    date: date,
    display: SearchDisplayFilters(isNotInAlbum: false, isArchive: false, isFavorite: isFavorite),
    rating: const SearchRatingFilter(rating: Option.none()),
    mediaType: mediaType,
  );

  /// Runs a whole search the way the search screen does: load after load until the server is exhausted.
  Future<({List<RemoteAsset> assets, int scanned, int loads, List<ScopedSearchStop> stops})> searchAll(
    SearchFilter filter,
    OwnerFilter owners, {
    ScopedSearchLimits limits = const ScopedSearchLimits(),
    int maxLoads = 50,
  }) async {
    final service = ScopedSearchService(searchRepository.search, limits: limits);
    final assets = <RemoteAsset>[];
    final stops = <ScopedSearchStop>[];
    var scanned = 0;
    int? page = 1;
    var loads = 0;
    while (page != null && loads < maxLoads) {
      final result = await service.fetch(filter: filter, owners: owners, startPage: page);
      expect(result.stop, isNot(ScopedSearchStop.error), reason: 'request failed: ${result.error}');
      assets.addAll(result.assets);
      stops.add(result.stop);
      scanned += result.scanned;
      page = result.nextPage;
      loads++;
    }
    return (assets: assets, scanned: scanned, loads: loads, stops: stops);
  }

  OwnerFilter scopeOf(LibraryScope scope, LibraryDirectory directory) {
    final resolved = resolveLibraryScope(scope, ownUserId: owner, directory: directory);
    expect(resolved.canSearch, isTrue);
    return resolved.owners;
  }

  void expectNoOutOfScope(Iterable<RemoteAsset> assets, Set<String> allowedOwners, {bool onceEach = true}) {
    for (final asset in assets) {
      expect(
        allowedOwners,
        contains(asset.ownerId),
        reason: 'asset ${asset.id} (${asset.name}) is owned by ${manifest.ownerKeyOf(asset.ownerId)}',
      );
      expect(neverVisible, isNot(contains(asset.ownerId)));
    }
    if (onceEach) {
      expect(assets.map((asset) => asset.id).toSet(), hasLength(assets.length), reason: 'no asset is returned twice');
    }
  }

  bool named(Map<String, dynamic> asset, String term) =>
      (asset['originalFileName'] as String).toLowerCase().contains(term);

  late LibraryDirectory directory;

  /// Whether the pages of a smart search are cut from one ranking.
  ///
  /// v3.4.2 orders by distance and then by asset ID. v4.0.0 dropped the ID (and stores the
  /// vectors with less precision), so Postgres is free to answer one page from the vector index
  /// and the next from a full sort; the two orders differ by a few places. Read page by page, a
  /// ranking can then repeat a result and leave another out (seen on 22 December 2026 on
  /// v4.0.1: 5 of 1,333 in one reading, none in the next 72). The app drops the repeats
  /// (`SearchAccumulator`). Immich's own v4 clients page with a cursor instead of `page`.
  late bool pagesAgree;

  setUpAll(() async {
    final version = await api.ServerApi(ownerClient).getServerVersion();
    pagesAgree = version!.major < 4;
    expect(
      testedServerVersions(),
      contains('${version.major}.${version.minor}.${version.patch_}'),
      reason: 'the versions these tests are for are named in skylab/upstream/baseline.env',
    );
    directory = LibraryDirectory(
      ownUserId: owner,
      partners: await fetchIncomingPartnerLibraries(api.PartnersApi(ownerClient)),
    );
  });

  group('partner discovery on the real server', () {
    test('lists incoming partners with their names and whether they are searchable', () {
      expect(
        {for (final partner in directory.partners) partner.userId: partner.searchable},
        {alex: true, blake: true, casey: false},
      );
      expect(directory.partner(alex)!.user.name, 'Alex Partner');
      expect(directory.searchablePartnerIds, {alex, blake});
    });

    test('a partner the user only shares to is not offered', () {
      expect(directory.partner(manifest.userId('frankie')), isNull);
    });

    test('an account with no partners has none', () async {
      expect(await fetchIncomingPartnerLibraries(api.PartnersApi(clientFor('dana'))), isEmpty);
    });
  });

  group('file name search by scope', () {
    final cases = <String, (LibraryScope Function(), List<String>)>{
      'all libraries': (() => const LibraryScope.all(), ['owner', 'alex', 'blake']),
      'my library': (() => LibraryScope.custom({owner}), ['owner']),
      'partner A only': (() => LibraryScope.custom({alex}), ['alex']),
      'partner B only': (() => LibraryScope.custom({blake}), ['blake']),
      'partners A and B': (() => LibraryScope.custom({alex, blake}), ['alex', 'blake']),
      'all partners': (() => const LibraryScope.allPartners(), ['alex', 'blake']),
      'my library and partner A': (() => LibraryScope.custom({owner, alex}), ['owner', 'alex']),
    };

    for (final MapEntry(key: name, value: (scope, owners)) in cases.entries) {
      test('$name returns exactly the matching assets of ${owners.join(' + ')}', () async {
        final result = await searchAll(filter(filename: 'beach'), scopeOf(scope(), directory));

        expectNoOutOfScope(result.assets, {for (final key in owners) manifest.userId(key)});
        expect(
          result.assets.map((asset) => asset.id).toSet(),
          manifest.assetIds(owners, (asset) => named(asset, 'beach')),
        );
      });
    }
  });

  group('scope combined with other filters (partner A only)', () {
    Future<void> expectAlexOnly(SearchFilter f, bool Function(Map<String, dynamic>) expected) async {
      final result = await searchAll(f, scopeOf(LibraryScope.custom({alex}), directory));
      expectNoOutOfScope(result.assets, {alex});
      expect(result.assets.map((asset) => asset.id).toSet(), manifest.assetIds(['alex'], expected));
      expect(result.assets, isNotEmpty, reason: 'the dataset has matching partner assets for this filter');
    }

    test(
      'description',
      () => expectAlexOnly(filter(description: 'picnic'), (a) => (a['description'] as String).contains('picnic')),
    );

    test(
      'city',
      () => expectAlexOnly(
        filter(
          location: const SearchLocationFilter(country: 'France', city: 'Paris'),
        ),
        (a) => a['server']['city'] == 'Paris',
      ),
    );

    test(
      'camera make and model',
      () => expectAlexOnly(
        filter(
          camera: const SearchCameraFilter(make: 'Canon', model: 'EOS R5'),
        ),
        (a) => a['make'] == 'Canon' && a['model'] == 'EOS R5',
      ),
    );

    test(
      'videos only',
      () => expectAlexOnly(
        filter(filename: 'alex', mediaType: AssetType.video),
        (a) => a['type'] == 'VIDEO' && named(a, 'alex'),
      ),
    );

    test(
      'photos only with a file name',
      () => expectAlexOnly(
        filter(filename: 'beach', mediaType: AssetType.image),
        (a) => a['type'] == 'IMAGE' && named(a, 'beach'),
      ),
    );

    test('favourites', () => expectAlexOnly(filter(isFavorite: true), (a) => a['isFavorite'] == true));

    test('date range', () {
      final from = DateTime.utc(2019, 1, 1);
      final to = DateTime.utc(2019, 12, 31, 23, 59, 59);
      return expectAlexOnly(
        filter(
          date: SearchDateFilter(takenAfter: from, takenBefore: to),
        ),
        (a) {
          final taken = DateTime.parse(a['takenAt'] as String);
          return !taken.isBefore(from) && !taken.isAfter(to);
        },
      );
    });

    test('text in images (OCR)', () async {
      final result = await searchAll(filter(ocr: 'INVOICE'), scopeOf(LibraryScope.custom({alex}), directory));
      expectNoOutOfScope(result.assets, {alex});
      expect(result.assets, isNotEmpty);
    });
  });

  group('paging', () {
    test('partner matches that only appear on a later server page are found', () async {
      // 1,200 of the user's own "bulk" files are newer than the partner's five, so the
      // first server page (1,000 results, newest first) holds none of the partner's.
      final firstPage = await searchRepository.search(filter(filename: 'bulk'), 1);
      expect(firstPage!.assets.items, hasLength(1000));
      expect(firstPage.assets.items.where((item) => item.ownerId == alex), isEmpty);

      final service = ScopedSearchService(searchRepository.search);
      final result = await service.fetch(
        filter: filter(filename: 'bulk'),
        owners: scopeOf(LibraryScope.custom({alex}), directory),
        startPage: 1,
      );

      expectNoOutOfScope(result.assets, {alex});
      expect(result.assets.map((asset) => asset.id).toSet(), manifest.assetIds(['alex'], (a) => named(a, 'bulk')));
      expect(result.pagesFetched, 2);
      expect(result.scanned, 1210);
      expect(result.stop, ScopedSearchStop.exhausted);
    });

    test('no matching results ends as exhausted with nothing found', () async {
      final result = await searchAll(
        filter(filename: 'no-such-file-name'),
        scopeOf(LibraryScope.custom({alex}), directory),
      );
      expect(result.assets, isEmpty);
      expect(result.stops.last, ScopedSearchStop.exhausted);
    });

    test('identical photos owned by different people are separate results', () async {
      final result = await searchAll(
        filter(filename: 'shared-duplicate'),
        scopeOf(LibraryScope.custom({alex, blake}), directory),
      );
      expectNoOutOfScope(result.assets, {alex, blake});
      expect(result.assets, hasLength(6), reason: '3 identical files, each owned by alex and by blake');
      expect(result.assets.map((asset) => asset.checksum).toSet(), hasLength(3));
    });
  });

  group('smart search', () {
    test('partner results come from the global ranking, in order, and only from that partner', () async {
      final query = filter(context: 'red circle');
      final unrestricted = await searchAll(query, const UnrestrictedOwners(), maxLoads: 30);
      final restricted = await searchAll(query, scopeOf(LibraryScope.custom({alex}), directory));

      expectNoOutOfScope(restricted.assets, {alex}, onceEach: pagesAgree);
      expectNoOutOfScope(unrestricted.assets, {owner, alex, blake}, onceEach: pagesAgree);
      expect(restricted.assets, isNotEmpty);
      expect(restricted.stops.last, ScopedSearchStop.exhausted);

      final found = restricted.assets.map((asset) => asset.id).toList();
      final ofAlex = unrestricted.assets.where((asset) => asset.ownerId == alex).map((asset) => asset.id).toList();
      if (pagesAgree) {
        expect(found, ofAlex, reason: 'the server ranking is kept; nothing is re-ordered or dropped');
      } else {
        // Two readings of the ranking need not agree place for place (see `pagesAgree`). What
        // the app adds still holds: only alex's assets (checked above), and none of them lost
        // by the app. The few a reading can miss are the server's.
        final both = found.toSet().intersection(ofAlex.toSet());
        expect(both.length, greaterThanOrEqualTo((ofAlex.toSet().length * 0.95).floor()));
        expect(both.length, greaterThanOrEqualTo((found.toSet().length * 0.95).floor()));
      }
    });

    test('a limited scan of the global ranking is reported as incomplete, never as complete', () async {
      // A deliberately small budget: only the top 200 of the global ranking are checked.
      const limits = ScopedSearchLimits(minMatches: 40, maxSmartPages: 2, smartPageSize: 100);
      final service = ScopedSearchService(searchRepository.search, limits: limits);

      final result = await service.fetch(
        filter: filter(context: 'red circle'),
        owners: scopeOf(LibraryScope.custom({alex}), directory),
        startPage: 1,
      );

      expectNoOutOfScope(result.assets, {alex});
      expect(result.scanned, 200);
      expect(result.stop, ScopedSearchStop.budget);
      expect(result.nextPage, 3, reason: 'more of the ranking remains to be checked');
      final allOfAlex = manifest.assetIds(['alex'], (_) => true);
      expect(
        result.assets.length,
        lessThan(allOfAlex.length),
        reason: 'the top 200 do not contain every partner asset',
      );
    });
  });

  group('server visibility rules', () {
    test('the server never returns a partner with timeline display off, in any scope', () async {
      final everything = await searchAll(filter(filename: 'beach'), const UnrestrictedOwners());
      expect(everything.assets.where((asset) => asset.ownerId == casey), isEmpty);

      // Since release 002 such a partner can be chosen by name, because the app's own database
      // can search their library. The app knows the server cannot, and says so.
      final resolved = resolveLibraryScope(LibraryScope.custom({casey}), ownUserId: owner, directory: directory);
      expect(resolved.canSearch, isTrue);
      expect(resolved.ownerIds, {casey});
      expect(resolved.removedOwnerIds, isEmpty, reason: 'the partner still shares: the choice is kept');
      expect(resolved.serverOwnerIds, isEmpty, reason: 'the app does not pretend the server can search this library');
      expect(resolved.notServerSearchable, {casey});

      final chosen = await searchAll(filter(filename: 'beach'), resolved.owners);
      expect(chosen.assets, isEmpty, reason: 'nothing of anybody else is shown in their place');

      // "All libraries" and "all partner libraries" mean the libraries shown in the timeline.
      for (final scope in [const LibraryScope.all(), const LibraryScope.allPartners()]) {
        final wide = resolveLibraryScope(scope, ownUserId: owner, directory: directory);
        expect(wide.ownerIds, isNot(contains(casey)));
        expect(wide.notServerSearchable, isEmpty);
      }
    });

    test('an account with no partners only ever sees its own assets', () async {
      final danaRepository = SearchApiRepository(api.SearchApi(clientFor('dana')));
      final result = await ScopedSearchService(danaRepository.search).fetch(
        filter: filter(filename: 'beach'),
        owners: const UnrestrictedOwners(),
        startPage: 1,
      );
      expect(result.assets, isNotEmpty);
      expect(result.assets.map((asset) => asset.ownerId).toSet(), {manifest.userId('dana')});
    });
  });

  group('changes on the server', () {
    test('a renamed partner is listed under the new name with the same ID', () async {
      final alexUsers = api.UsersApi(clientFor('alex'));
      await alexUsers.updateMyUser(api.UserUpdateMeDto(name: const api.Optional.present('Alexandra Renamed')));
      addTearDown(() => alexUsers.updateMyUser(api.UserUpdateMeDto(name: const api.Optional.present('Alex Partner'))));

      final renamed = LibraryDirectory(
        ownUserId: owner,
        partners: await fetchIncomingPartnerLibraries(api.PartnersApi(ownerClient)),
      );

      expect(renamed.partner(alex)!.user.name, 'Alexandra Renamed');
      expect(resolveLibraryScope(LibraryScope.custom({alex}), ownUserId: owner, directory: renamed).canSearch, isTrue);
    });

    test('revoked access removes the partner, blocks the scoped search and returns none of their assets', () async {
      final alexPartners = api.PartnersApi(clientFor('alex'));
      final ownerPartners = api.PartnersApi(ownerClient);
      await alexPartners.removePartner(owner);
      addTearDown(() async {
        await alexPartners.createPartner(api.PartnerCreateDto(sharedWithId: owner));
        await ownerPartners.updatePartner(alex, api.PartnerUpdateDto(inTimeline: true));
      });

      final afterRevocation = LibraryDirectory(
        ownUserId: owner,
        partners: await fetchIncomingPartnerLibraries(ownerPartners),
      );
      expect(afterRevocation.partner(alex), isNull);

      // The stored choice was "partner A only": it resolves to nothing and no request is made.
      final onlyAlex = resolveLibraryScope(LibraryScope.custom({alex}), ownUserId: owner, directory: afterRevocation);
      expect(onlyAlex.canSearch, isFalse);
      expect(onlyAlex.owners.accepts(owner), isFalse);
      expect(onlyAlex.owners.accepts(blake), isFalse);

      // "Partners A and B" shrinks to B only.
      final both = resolveLibraryScope(
        LibraryScope.custom({alex, blake}),
        ownUserId: owner,
        directory: afterRevocation,
      );
      final result = await searchAll(filter(filename: 'beach'), both.owners);
      expectNoOutOfScope(result.assets, {blake});

      // And the server itself no longer returns the revoked partner's assets at all.
      final everything = await searchAll(filter(filename: 'beach'), const UnrestrictedOwners());
      expect(everything.assets.where((asset) => asset.ownerId == alex), isEmpty);
    });

    test('the share is back in place for the next run', () async {
      final restored = await fetchIncomingPartnerLibraries(api.PartnersApi(ownerClient));
      expect(
        {for (final partner in restored) partner.userId: partner.searchable},
        {alex: true, blake: true, casey: false},
      );
    });
  });

  group('network and server errors', () {
    test('an unreachable server is reported as an error, not as "no results"', () async {
      final deadClient = api.ApiClient(basePath: 'http://127.0.0.1:9/api');
      final service = ScopedSearchService(SearchApiRepository(api.SearchApi(deadClient)).search);

      final result = await service.fetch(
        filter: filter(filename: 'beach'),
        owners: OnlyOwners({alex}),
        startPage: 1,
      );

      expect(result.stop, ScopedSearchStop.error);
      expect(result.nextPage, 1);
    });

    test('a rejected request (bad credentials) is reported as an error', () async {
      final badClient = api.ApiClient(basePath: '${manifest.serverUrl}/api')..addDefaultHeader('x-api-key', 'invalid');
      final service = ScopedSearchService(SearchApiRepository(api.SearchApi(badClient)).search);

      final result = await service.fetch(
        filter: filter(filename: 'beach'),
        owners: const UnrestrictedOwners(),
        startPage: 1,
      );

      expect(result.stop, ScopedSearchStop.error);
      expect(result.error, isA<api.ApiException>());
    });
  });
}
