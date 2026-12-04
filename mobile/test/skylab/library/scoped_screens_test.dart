// SL-002: what the screens outside search show under the app-wide choice of libraries.
//
// The helpers of scoped_screens.dart take a Riverpod `Ref`, so each is called from a small
// provider here, in a container with the real preference and scope providers and with fakes
// for the three things they reach: the stored choices, the device database
// (`skylabLocalSearchProvider`) and upstream's timeline factory.

import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/person.model.dart';
import 'package:immich_mobile/domain/models/timeline.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/library/scoped_screens.dart';
import 'package:immich_mobile/skylab/library/widgets/app_scoped.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

import '../../test_utils.dart';
import '../partner_search/helpers.dart';
import 'library_harness.dart';

const ada = Person(id: 'person-ada', name: 'Ada');

final mainTimeline = Provider<TimelineService?>((ref) => skylabMainTimeline(ref));
final mapUsers = Provider<List<String>?>((ref) => skylabMapUsers(ref));
final categoryTimeline = Provider.family<TimelineService?, ScopedCategory>(
  (ref, category) => skylabCategoryTimeline(ref, category),
);
final placeTimeline = Provider.family<TimelineService, String>((ref, place) => skylabPlaceTimeline(ref, place));
final personTimeline = Provider.family<TimelineService?, Person>((ref, person) => skylabPersonTimeline(ref, person));
final places = Provider<Future<List<(String, String)>>?>((ref) => skylabPlaces(ref));

const categoryOrigins = {
  ScopedCategory.videos: TimelineOrigin.video,
  ScopedCategory.recentlyTaken: TimelineOrigin.remoteAssets,
  ScopedCategory.recentlyAdded: TimelineOrigin.recentlyAdded,
  ScopedCategory.favourites: TimelineOrigin.favorite,
};

void main() {
  late LibraryHarness harness;

  final onlyOwn = LibraryScope.custom(const {ownerId});
  final onlyAlex = LibraryScope.custom(const {alexId});
  final ownAndAlex = LibraryScope.custom(const {ownerId, alexId});
  final ownAndCasey = LibraryScope.custom(const {ownerId, caseyId});
  final alexAndCasey = LibraryScope.custom(const {alexId, caseyId});

  Future<void> start({
    LibraryScope? app,
    LibraryScope? search,
    bool holdStore = false,
    bool directoryKnown = true,
    LibraryDirectory? directory,
  }) async {
    harness = await LibraryHarness.create(
      stored: app == null && search == null
          ? null
          : LibraryPreferences(global: app ?? const LibraryScope.all(), searchOverride: search),
      holdStore: holdStore,
      directoryKnown: directoryKnown,
      directory: directory,
    );
    // The device holds assets of everybody it ever synced, strangers and former partners included.
    harness.local.assets.addAll([
      for (final owner in [ownerId, alexId, blakeId, caseyId, evanId]) ...storedFor(owner, 2),
    ]);
  }

  T read<T>(ProviderListenable<T> provider) => harness.container.read(provider);

  /// The single request for a timeline the device database received.
  LocalCall databaseTimeline() => harness.local.callsOf(LocalCallKind.timeline).single;

  void expectEmptyTimeline(TimelineService? service, TimelineOrigin origin) {
    expect(service, isNotNull, reason: 'null would hand the screen to upstream\'s unrestricted code');
    expect(service!.origin, origin);
    expect(harness.timelines.fixedLists.last.$1, isEmpty);
    expect(harness.timelines.fixedLists.last.$2, origin);
  }

  void expectNothingWasAsked() {
    expect(harness.local.calls, isEmpty, reason: 'no request to the device database');
    expect(harness.timelines.mainUsers, isEmpty, reason: 'upstream\'s main timeline was not built');
  }

  tearDown(() async => harness.dispose());

  group('the app shows all libraries', () {
    setUp(() => start());

    test('every screen is left to upstream\'s own code', () {
      expect(read(mainTimeline), isNull);
      expect(read(mapUsers), isNull);
      for (final category in ScopedCategory.values) {
        expect(read(categoryTimeline(category)), isNull, reason: category.name);
      }
      expect(read(personTimeline(ada)), isNull);
      expect(read(places), isNull);
      expect(harness.timelines.fixedLists, isEmpty);
      expectNothingWasAsked();
    });

    test('every person is listed', () async {
      expect(await read(skylabPeopleInScopeProvider.future), isNull);
      expect(harness.local.calls, isEmpty);
    });

    test('the own library counts as shown', () {
      expect(read(skylabOwnLibraryShownProvider), isTrue);
    });

    test('a choice made for the search screen alone changes nothing here', () async {
      await harness.notifier.setSearchOverride(onlyAlex);

      expect(read(mainTimeline), isNull);
      expect(read(mapUsers), isNull);
      expect(read(categoryTimeline(ScopedCategory.videos)), isNull);
      expect(read(personTimeline(ada)), isNull);
      expect(read(places), isNull);
      expect(read(skylabOwnLibraryShownProvider), isTrue);
      expectNothingWasAsked();
    });

    test('a place is still limited to the user and everybody who shares, hidden partners included', () {
      final service = read(placeTimeline('Paris'));

      expect(service.origin, TimelineOrigin.place);
      final call = databaseTimeline();
      expect(call.ownerIds, {ownerId, alexId, blakeId, caseyId});
      expect(call.ownerIds, isNot(contains(evanId)), reason: 'upstream\'s own query has no owner condition at all');
      expect(
        call.request!.query,
        SkylabQuery(
          base: emptySearchFilter().copyWith(location: const SearchLocationFilter(city: 'Paris')),
        ),
      );
      expect(call.request!.currentUserId, ownerId);
      expect(call.origin, TimelineOrigin.place);
      expect(call.groupBy, GroupAssetsBy.month, reason: 'grouped like every other timeline');
      expect(call.collapseStacks, isFalse);
    });
  });

  group('with all libraries shown the fork stays out of the timeline\'s way', () {
    // When the app signs out, its database is emptied while the timeline is still on screen,
    // and the partner list goes with it. A timeline that is rebuilt at that moment asks for
    // assets that are gone. Upstream rebuilds its timeline only for its own reasons; the fork
    // must not add one.
    Future<void> partnerListBecomes(LibraryDirectory directory) async {
      harness.directory.onRefresh = () => directory;
      await harness.directory.refresh();
      await pumpEventQueue();
    }

    test('a change of the partner list does not rebuild the main timeline', () async {
      await start();
      var builds = 0;
      final counted = Provider<TimelineService?>((ref) {
        builds++;
        return skylabMainTimeline(ref);
      });
      final watching = harness.container.listen(counted, (_, _) {});
      expect(watching.read(), isNull);
      expect(builds, 1);
      expect(read(skylabAppScopeIdentityProvider), 'all');

      await partnerListBecomes(LibraryDirectory(ownUserId: ownerId, partners: const [], confirmed: false));
      await partnerListBecomes(directoryOf([partnerLibrary(alexId, 'Alex Partner')]));

      expect(watching.read(), isNull);
      expect(builds, 1, reason: 'nothing the hook watches changed');
      expect(read(skylabAppScopeIdentityProvider), 'all', reason: 'so the timeline is not replaced either');
      expectNothingWasAsked();
    });

    test('a limited app does follow the partner list', () async {
      await start(app: onlyAlex);
      final before = read(skylabAppScopeIdentityProvider);
      expect(before, isNot('all'));

      // The database no longer lists the chosen partner: nothing of that library is shown.
      await partnerListBecomes(LibraryDirectory(ownUserId: ownerId, partners: const [], confirmed: false));

      expect(read(skylabAppScopeIdentityProvider), isNot(before));
      expectEmptyTimeline(read(mainTimeline), TimelineOrigin.main);
      expect(harness.container.read(skylabLibraryPrefsProvider).prefs.global, onlyAlex, reason: 'the choice is kept');
    });
  });

  group('until the stored choice has been read nothing is shown', () {
    test('every timeline is empty, every list is empty, and nothing was asked for', () async {
      await start(app: onlyAlex, holdStore: true);

      expectEmptyTimeline(read(mainTimeline), TimelineOrigin.main);
      for (final category in ScopedCategory.values) {
        expectEmptyTimeline(read(categoryTimeline(category)), categoryOrigins[category]!);
      }
      expectEmptyTimeline(read(placeTimeline('Paris')), TimelineOrigin.place);
      expectEmptyTimeline(read(personTimeline(ada)), TimelineOrigin.person);
      expect(read(mapUsers), isEmpty, reason: 'an empty list of owners, not "upstream\'s rule"');
      expect(read(mapUsers), isNotNull);
      expect(await read(places), isEmpty);
      expect(await read(skylabPeopleInScopeProvider.future), isEmpty, reason: 'nobody, not "everybody"');
      // The one exception: what only exists for the user's own library (memories) counts as shown
      // until the stored choice is known to exclude it. Nobody else's data depends on it.
      expect(read(skylabOwnLibraryShownProvider), isTrue);
      expectNothingWasAsked();

      await harness.finishLoading();
      expect(read(skylabOwnLibraryShownProvider), isFalse, reason: 'the stored choice excludes the own library');
    });

    test('this holds also when the stored choice turns out to be "all libraries"', () async {
      await start(holdStore: true);

      expectEmptyTimeline(read(mainTimeline), TimelineOrigin.main);
      expect(read(mapUsers), isEmpty);
      expect(read(skylabOwnLibraryShownProvider), isTrue, reason: 'own-library content is not held back');
      expectNothingWasAsked();

      await harness.finishLoading();

      expect(read(mainTimeline), isNull, reason: 'now upstream\'s own timeline runs');
      expect(read(mapUsers), isNull);
      expect(read(skylabOwnLibraryShownProvider), isTrue);
    });

    test('once read, a restricted choice is applied', () async {
      await start(app: onlyAlex, holdStore: true);
      expectEmptyTimeline(read(mainTimeline), TimelineOrigin.main);

      await harness.finishLoading();

      expect(read(mainTimeline)!.origin, TimelineOrigin.main);
      expect(databaseTimeline().ownerIds, {alexId});
      expect(read(mapUsers), [alexId]);
      expect(harness.timelines.mainUsers, isEmpty);
    });

    test(
      'a screen that listens moves from "nothing" to the restricted content without an unrestricted moment',
      () async {
        await start(app: onlyAlex, holdStore: true);
        final seen = <List<String>?>[];
        harness.container.listen(mapUsers, (_, next) => seen.add(next), fireImmediately: true);

        await harness.finishLoading();

        expect(seen, [
          <String>[],
          [alexId],
        ]);
        expect(seen, isNot(contains(null)), reason: 'null would have meant "all libraries"');
      },
    );
  });

  group('a restricted choice that cannot be used shows nothing', () {
    final problems = <String, Future<void> Function()>{
      'the only chosen partner stopped sharing': () =>
          start(app: onlyAlex, directory: directoryOf([partnerLibrary(blakeId, 'Blake Partner')])),
      '"all partners" and nobody shares': () =>
          start(app: const LibraryScope.allPartners(), directory: directoryOf(const [])),
      '"all partners" and the only partner is hidden from the timeline': () => start(
        app: const LibraryScope.allPartners(),
        directory: directoryOf([partnerLibrary(caseyId, 'Casey Hidden', inTimeline: false)]),
      ),
      'nothing is selected': () => start(app: LibraryScope.custom(const {})),
    };

    problems.forEach((what, arrange) {
      test(what, () async {
        await arrange();

        expectEmptyTimeline(read(mainTimeline), TimelineOrigin.main);
        for (final category in ScopedCategory.values) {
          expectEmptyTimeline(read(categoryTimeline(category)), categoryOrigins[category]!);
        }
        expectEmptyTimeline(read(placeTimeline('Paris')), TimelineOrigin.place);
        expectEmptyTimeline(read(personTimeline(ada)), TimelineOrigin.person);
        expect(read(mapUsers), isEmpty);
        expect(read(mapUsers), isNotNull, reason: 'not widened to upstream\'s rule');
        expect(await read(places), isEmpty);
        expect(await read(skylabPeopleInScopeProvider.future), isEmpty);
        expect(read(skylabOwnLibraryShownProvider), isFalse);
        expectNothingWasAsked();
      });
    });
  });

  group('the main timeline', () {
    test('my library with a partner: upstream\'s timeline for exactly the chosen owners', () async {
      await start(app: ownAndAlex);

      final service = read(mainTimeline);

      expect(service, same(harness.timelines.services.single));
      expect(harness.timelines.mainUsers, [
        [ownerId, alexId]..sort(),
      ]);
      expect(harness.local.calls, isEmpty, reason: 'upstream\'s query also brings photos that are not uploaded yet');
    });

    test('my library alone', () async {
      await start(app: onlyOwn);

      read(mainTimeline);

      expect(harness.timelines.mainUsers, [
        [ownerId],
      ]);
    });

    test('my library with a partner hidden from the timeline: that partner is shown', () async {
      await start(app: ownAndCasey);

      read(mainTimeline);

      expect(harness.timelines.mainUsers.single.toSet(), {ownerId, caseyId});
    });

    test(
      'partner libraries only: the database timeline, never upstream\'s (it always adds the device\'s photos)',
      () async {
        await start(app: onlyAlex);

        final service = read(mainTimeline)!;

        expect(harness.timelines.mainUsers, isEmpty);
        final call = databaseTimeline();
        expect(call.ownerIds, {alexId});
        expect(call.request!.query, SkylabQuery.empty());
        expect(call.request!.currentUserId, ownerId);
        expect(call.origin, TimelineOrigin.main);
        expect(call.groupBy, GroupAssetsBy.month);
        expect(call.collapseStacks, isTrue, reason: 'as the main timeline does');
        expect(service.origin, TimelineOrigin.main);

        // What the screen then loads belongs to Alex and to nobody else.
        await pumpEventQueue();
        expect(service.totalAssets, 2);
        expect((await service.loadAssets(0, 2)).owners, [alexId, alexId]);
      },
    );

    test('"all partners": the partners shown in the timeline, from the database', () async {
      await start(app: const LibraryScope.allPartners());

      read(mainTimeline);

      expect(databaseTimeline().ownerIds, {alexId, blakeId});
      expect(harness.timelines.mainUsers, isEmpty);
    });

    test('a hidden partner chosen by name is shown, from the database', () async {
      await start(app: alexAndCasey);

      read(mainTimeline);

      expect(databaseTimeline().ownerIds, {alexId, caseyId});
    });

    test('follows a change of the choice', () async {
      await start();
      expect(read(mainTimeline), isNull);

      await harness.notifier.setGlobal(onlyAlex);
      expect(read(mainTimeline), isNotNull);
      expect(databaseTimeline().ownerIds, {alexId});

      await harness.notifier.setGlobal(ownAndAlex);
      read(mainTimeline);
      expect(harness.timelines.mainUsers.single.toSet(), {ownerId, alexId});

      await harness.notifier.setGlobal(const LibraryScope.all());
      expect(read(mainTimeline), isNull);
    });

    test('after a partner stopped sharing, their ID is in no later request', () async {
      await start(app: LibraryScope.custom(const {alexId, blakeId}));
      read(mainTimeline);
      expect(databaseTimeline().ownerIds, {alexId, blakeId});
      harness.local.calls.clear();

      harness.directory.replace(directoryOf([partnerLibrary(blakeId, 'Blake Partner')]));
      await pumpEventQueue();
      final service = read(mainTimeline)!;
      read(placeTimeline('Paris'));
      read(categoryTimeline(ScopedCategory.videos));
      read(personTimeline(ada));
      await read(places);
      await read(skylabPeopleInScopeProvider.future);

      expect(harness.local.calls, isNotEmpty);
      expect(harness.local.requestedOwnerIds, {blakeId}, reason: 'the device still holds Alex\'s assets');
      expect(read(mapUsers), [blakeId]);
      await pumpEventQueue();
      expect((await service.loadAssets(0, service.totalAssets)).owners.toSet(), {blakeId});
    });

    test('with "all libraries", a partner who stopped sharing is not in a place\'s photos either', () async {
      await start();
      read(placeTimeline('Paris'));
      expect(databaseTimeline().ownerIds, contains(alexId));
      harness.local.calls.clear();

      harness.directory.replace(directoryOf([partnerLibrary(blakeId, 'Blake Partner')]));
      await pumpEventQueue();
      read(placeTimeline('Paris'));

      expect(databaseTimeline().ownerIds, {ownerId, blakeId});
    });
  });

  group('the map', () {
    test('shows exactly the chosen owners, whatever its own partner switch says', () async {
      await start(app: ownAndCasey);
      expect(read(mapUsers), [ownerId, caseyId]..sort());

      await harness.notifier.setGlobal(onlyAlex);
      expect(read(mapUsers), [alexId]);

      await harness.notifier.setGlobal(const LibraryScope.allPartners());
      expect(read(mapUsers), [alexId, blakeId]..sort());
    });
  });

  group('the category screens', () {
    test('videos: the chosen owners\' videos, from the database', () async {
      await start(app: ownAndAlex);

      final service = read(categoryTimeline(ScopedCategory.videos))!;

      final call = databaseTimeline();
      expect(call.ownerIds, {ownerId, alexId});
      expect(
        call.request!.query,
        SkylabQuery(
          base: emptySearchFilter(),
          advanced: const AdvancedCriteria(media: MediaCriteria(kinds: {MediaKind.video})),
        ),
      );
      expect(call.origin, TimelineOrigin.video);
      expect(service.origin, TimelineOrigin.video);
      expect(call.collapseStacks, isFalse);
      expect(harness.timelines.mainUsers, isEmpty);
    });

    test('recently taken: everything of the chosen owners', () async {
      await start(app: onlyAlex);

      final service = read(categoryTimeline(ScopedCategory.recentlyTaken))!;

      final call = databaseTimeline();
      expect(call.ownerIds, {alexId});
      expect(call.request!.query, SkylabQuery.empty());
      expect(call.origin, TimelineOrigin.remoteAssets);
      expect(service.origin, TimelineOrigin.remoteAssets);
    });

    test('recently added: the chosen owners\' assets by upload date', () async {
      await start(app: alexAndCasey);

      final service = read(categoryTimeline(ScopedCategory.recentlyAdded))!;

      final call = databaseTimeline();
      expect(call.ownerIds, {alexId, caseyId});
      expect(call.request!.query, SkylabQuery(base: emptySearchFilter(), sort: SearchSort.uploadedNewest));
      expect(call.origin, TimelineOrigin.recentlyAdded);
      expect(service.origin, TimelineOrigin.recentlyAdded);
    });

    test('favourites are the own library\'s: with it among the chosen, upstream\'s own screen', () async {
      await start(app: ownAndAlex);

      expect(read(categoryTimeline(ScopedCategory.favourites)), isNull);
      expect(harness.local.calls, isEmpty, reason: 'a partner\'s asset is never a favourite of this account');
    });

    test('favourites without the own library: nothing, and no partner is asked for favourites', () async {
      await start(app: alexAndCasey);

      expectEmptyTimeline(read(categoryTimeline(ScopedCategory.favourites)), TimelineOrigin.favorite);
      expect(harness.local.calls, isEmpty);
    });

    test('every category has its own kind of timeline', () {
      expect(categoryOrigins.keys.toSet(), ScopedCategory.values.toSet());
    });
  });

  group('places and people', () {
    test('a place under a restricted choice: only the chosen owners\' photos of that city', () async {
      await start(app: onlyAlex);

      final service = read(placeTimeline('Brest'));

      final call = databaseTimeline();
      expect(call.ownerIds, {alexId});
      expect(call.request!.query.base.location, const SearchLocationFilter(city: 'Brest'));
      expect(call.request!.query.advanced.isEmpty, isTrue);
      expect(call.origin, TimelineOrigin.place);
      expect(service.origin, TimelineOrigin.place);
    });

    test('a place with "all libraries" while the partner list is unknown: the own library only', () async {
      await start(directoryKnown: false);

      read(placeTimeline('Brest'));

      expect(databaseTimeline().ownerIds, {ownerId});
    });

    test('the list of places comes from the chosen owners', () async {
      await start(app: alexAndCasey);
      harness.local.placesByOwner = {
        alexId: [const ScopedPlace(city: 'Brest', assetId: 'asset-brest')],
        caseyId: [const ScopedPlace(city: 'Cork', assetId: 'asset-cork')],
        ownerId: [const ScopedPlace(city: 'Home', assetId: 'asset-home')],
        evanId: [const ScopedPlace(city: 'Elsewhere', assetId: 'asset-evan')],
      };

      final cities = await read(places);

      expect(cities, unorderedEquals([('Brest', 'asset-brest'), ('Cork', 'asset-cork')]));
      expect(harness.local.callsOf(LocalCallKind.places).single.ownerIds, {alexId, caseyId});
    });

    test('a person\'s photos under a restricted choice: the chosen owners only', () async {
      await start(app: ownAndAlex);

      final service = read(personTimeline(ada))!;

      final call = databaseTimeline();
      expect(call.ownerIds, {ownerId, alexId});
      expect(call.request!.query, SkylabQuery(base: emptySearchFilter().copyWith(people: {ada})));
      expect(call.origin, TimelineOrigin.person);
      expect(service.origin, TimelineOrigin.person);
    });

    test('only people who appear in the chosen libraries are listed', () async {
      await start(app: onlyOwn);
      harness.local.peopleByOwner = {
        ownerId: {'person-ada'},
        alexId: {'person-bob'},
      };

      final inScope = await read(skylabPeopleInScopeProvider.future);

      expect(inScope, {'person-ada'});
      expect(harness.local.callsOf(LocalCallKind.personIdsIn).single.ownerIds, {ownerId});
      final answer = AsyncData<Set<String>?>(inScope);
      expect(skylabPersonShown(answer, 'person-ada'), isTrue);
      expect(skylabPersonShown(answer, 'person-bob'), isFalse);
    });

    test('nobody is listed until the answer is known, and nobody when it failed', () {
      expect(skylabPersonShown(const AsyncLoading<Set<String>?>(), 'person-ada'), isFalse);
      expect(
        skylabPersonShown(AsyncError<Set<String>?>(StateError('database'), StackTrace.empty), 'person-ada'),
        isFalse,
      );
      expect(skylabPersonShown(const AsyncData<Set<String>?>(null), 'person-ada'), isTrue, reason: 'all libraries');
      expect(skylabPersonShown(const AsyncData<Set<String>?>({}), 'person-ada'), isFalse);
    });
  });

  group('whether the own library is shown (memories and favourites follow it)', () {
    final cases = <String, (LibraryScope, bool)>{
      'all libraries': (const LibraryScope.all(), true),
      'my library': (onlyOwn, true),
      'my library and a partner': (ownAndAlex, true),
      'my library and a hidden partner': (ownAndCasey, true),
      'one partner': (onlyAlex, false),
      'partners only, one of them hidden': (alexAndCasey, false),
      'all partners': (const LibraryScope.allPartners(), false),
      'nothing selected': (LibraryScope.custom(const {}), false),
    };

    cases.forEach((what, expected) {
      final (choice, shown) = expected;
      test('$what: ${shown ? 'yes' : 'no'}', () async {
        await start(app: choice);

        expect(read(skylabOwnLibraryShownProvider), shown);
      });
    });

    test('a choice for the search screen alone does not decide it', () async {
      await start(app: onlyAlex, search: onlyOwn);

      expect(read(skylabOwnLibraryShownProvider), isFalse);
    });
  });

  group('whose asset it is', () {
    setUp(() => start());

    test('an asset of another owner is foreign', () {
      expect(foreignOwnerId(remoteAsset(alexId), ownerId), alexId);
      expect(foreignOwnerId(remoteAsset(evanId), ownerId), evanId, reason: 'a member of a shared album, for example');
    });

    test('the user\'s own asset is not', () {
      expect(foreignOwnerId(remoteAsset(ownerId), ownerId), isNull);
    });

    test('a photo that only exists on this device has no known owner', () {
      expect(foreignOwnerId(TestUtils.createLocalAsset(id: 'local-1'), ownerId), isNull);
      expect(foreignOwnerId(TestUtils.createLocalAsset(id: 'local-2', remoteId: 'asset-of-alex'), ownerId), isNull);
    });

    test('an own photo that is on the device and on the server is not foreign', () {
      final merged = RemoteAsset(
        id: 'asset-merged',
        localId: 'local-3',
        name: 'IMG_0003.jpg',
        ownerId: ownerId,
        checksum: 'checksum-merged',
        type: AssetType.image,
        createdAt: DateTime.utc(2025),
        updatedAt: DateTime.utc(2025),
        isEdited: false,
      );
      expect(foreignOwnerId(merged, ownerId), isNull);
    });

    test('nothing is known without an asset or without a signed-in user', () {
      expect(foreignOwnerId(null, ownerId), isNull);
      expect(foreignOwnerId(remoteAsset(alexId), null), isNull);
    });
  });
}
