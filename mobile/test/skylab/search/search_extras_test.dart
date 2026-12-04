import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/user.model.dart';
import 'package:immich_mobile/providers/infrastructure/user.provider.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope_store.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/search.providers.dart';
import 'package:immich_mobile/skylab/search/search_executor.dart';
import 'package:immich_mobile/skylab/search/search_session.provider.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:mocktail/mocktail.dart';

import '../../service.mocks.dart';
import '../partner_search/helpers.dart';

const favourites = AdvancedCriteria(organisation: OrganisationCriteria(favourite: true));
const videos = AdvancedCriteria(media: MediaCriteria(kinds: {MediaKind.video}));

UserDto userDto(String id, String name) =>
    UserDto(id: id, email: '$name@skylab.test', name: name, profileChangedAt: DateTime.utc(2026, 1, 1));

void main() {
  late MockUserService userService;
  late StreamController<UserDto?> users;
  late FakeSearchServer server;
  late FakeLocalSearch local;
  late ProviderContainer container;

  SearchExtrasNotifier notifier() => container.read(skylabSearchExtrasProvider.notifier);
  SearchScreenExtras extras() => container.read(skylabSearchExtrasProvider);

  setUp(() {
    userService = MockUserService();
    users = StreamController<UserDto?>.broadcast();
    when(() => userService.tryGetMyUser()).thenReturn(userDto(ownerId, 'Olivia Owner'));
    when(() => userService.watchMyUser()).thenAnswer((_) => users.stream);
    server = FakeSearchServer([]);
    local = FakeLocalSearch();
    container = ProviderContainer(
      overrides: [
        userServiceProvider.overrideWithValue(userService),
        currentUserProvider.overrideWith((ref) => CurrentUserProvider(userService)),
        skylabScopedSearchServiceProvider.overrideWithValue(ScopedSearchService(server.fetch)),
        skylabLocalSearchProvider.overrideWithValue(local),
      ],
    );
    container.listen(skylabSearchExtrasProvider, (_, _) {});
  });

  tearDown(() async {
    container.dispose();
    await users.close();
  });

  group('what the search screen holds besides upstream\'s filter', () {
    test('starts with no advanced conditions, the automatic order, and not editing anything', () {
      expect(extras(), const SearchScreenExtras());
      expect(extras().criteria, AdvancedCriteria.none);
      expect(extras().sort, SearchSort.automatic);
      expect(extras().editingCollectionId, isNull);
      expect(extras().isEmpty, isTrue);
    });

    test('conditions and order are set independently of each other', () {
      notifier().setCriteria(favourites);
      expect(extras().criteria, favourites);
      expect(extras().sort, SearchSort.automatic);
      expect(extras().isEmpty, isFalse);

      notifier().setSort(SearchSort.fileName);
      expect(extras().criteria, favourites, reason: 'the order leaves the conditions alone');
      expect(extras().sort, SearchSort.fileName);

      notifier().setCriteria(AdvancedCriteria.none);
      expect(extras().sort, SearchSort.fileName, reason: 'the conditions leave the order alone');
      expect(extras().isEmpty, isFalse, reason: 'an order alone still counts');

      notifier().setSort(SearchSort.automatic);
      expect(extras().isEmpty, isTrue);
    });

    test('both can be set at once', () {
      notifier().set(criteria: videos, sort: SearchSort.durationLongest);

      expect(extras().criteria, videos);
      expect(extras().sort, SearchSort.durationLongest);
      expect(extras().editingCollectionId, isNull);
    });

    test('editing a smart collection loads its conditions and remembers which one it is', () {
      notifier().edit(collectionId: 'collection-1', criteria: videos, sort: SearchSort.takenOldest);

      expect(extras().editingCollectionId, 'collection-1');
      expect(extras().criteria, videos);
      expect(extras().sort, SearchSort.takenOldest);
    });

    test('changing conditions or order while editing stays in editing mode', () {
      notifier().edit(collectionId: 'collection-1', criteria: videos, sort: SearchSort.takenOldest);

      notifier().setCriteria(favourites);
      expect(extras().editingCollectionId, 'collection-1');
      notifier().setSort(SearchSort.fileName);
      expect(extras().editingCollectionId, 'collection-1');
      notifier().set(criteria: videos, sort: SearchSort.automatic);
      expect(extras().editingCollectionId, 'collection-1');
      expect(extras().criteria, videos);
    });

    test('leaving editing mode keeps the conditions on screen', () {
      notifier().edit(collectionId: 'collection-1', criteria: videos, sort: SearchSort.takenOldest);

      notifier().stopEditing();

      expect(extras().editingCollectionId, isNull);
      expect(extras().criteria, videos);
      expect(extras().sort, SearchSort.takenOldest);
    });

    test('clear returns to the beginning, editing mode included', () {
      notifier().edit(collectionId: 'collection-1', criteria: videos, sort: SearchSort.takenOldest);

      notifier().clear();

      expect(extras(), const SearchScreenExtras());
    });

    test('a different account starts with a clean search screen', () async {
      notifier().edit(collectionId: 'collection-1', criteria: videos, sort: SearchSort.takenOldest);

      users.add(userDto(blakeId, 'Blake Partner'));
      await pumpEventQueue();

      expect(extras(), const SearchScreenExtras());
    });

    test('the same account being refreshed keeps the search screen as it is', () async {
      notifier().setCriteria(videos);

      users.add(userDto(ownerId, 'Olivia Renamed'));
      await pumpEventQueue();

      expect(extras().criteria, videos);
    });

    test('compares by value', () {
      const one = SearchScreenExtras(criteria: videos, sort: SearchSort.fileName, editingCollectionId: 'c-1');
      const same = SearchScreenExtras(
        criteria: AdvancedCriteria(media: MediaCriteria(kinds: {MediaKind.video})),
        sort: SearchSort.fileName,
        editingCollectionId: 'c-1',
      );
      expect(one, same);
      expect(one.hashCode, same.hashCode);
      expect(one, isNot(const SearchScreenExtras(criteria: videos, sort: SearchSort.fileName)));
      expect(one, isNot(const SearchScreenExtras(criteria: videos, editingCollectionId: 'c-1')));
      expect(one, isNot(const SearchScreenExtras(sort: SearchSort.fileName, editingCollectionId: 'c-1')));
    });
  });

  group('the executor every search runs through', () {
    final onlyAlex = resolveLibraryScope(
      LibraryScope.custom(const {alexId}),
      ownUserId: ownerId,
      directory: standardDirectory(),
    );

    test('reads the device through the local search and the server through the scoped service', () async {
      local.assets.addAll([...storedFor(alexId, 2, name: 'beach.jpg'), ...storedFor(ownerId, 1, name: 'beach.jpg')]);
      server.pages.add([...ownedBy(ownerId, 2), ...ownedBy(alexId, 1)]);
      final executor = container.read(skylabSearchExecutorProvider);

      final fromDevice = await executor.fetch(
        query: SkylabQuery(base: textFilter(filename: 'beach')),
        scope: onlyAlex,
      );
      expect(fromDevice.kind, SearchPlanKind.local);
      expect(fromDevice.assets.owners, [alexId, alexId]);
      expect(server.requests, isEmpty);

      final fromServer = await executor.fetch(
        query: SkylabQuery(base: textFilter(context: 'beach')),
        scope: onlyAlex,
      );
      expect(fromServer.kind, SearchPlanKind.server);
      expect(fromServer.assets.owners, [alexId]);
      expect(server.requests, hasLength(1));
    });

    test('is the same object for the search screen and for smart collections', () {
      expect(
        identical(container.read(skylabSearchExecutorProvider), container.read(skylabSearchExecutorProvider)),
        isTrue,
      );
    });
  });

  group('the values the filter pickers offer', () {
    test('come from the libraries the search screen covers', () async {
      final directory = FixedDirectory(standardDirectory());
      final scoped = ProviderContainer(
        overrides: [
          userServiceProvider.overrideWithValue(userService),
          currentUserProvider.overrideWith((ref) => CurrentUserProvider(userService)),
          skylabLocalSearchProvider.overrideWithValue(local),
          skylabLibraryScopeStoreProvider.overrideWithValue(_PresetStore()),
          skylabServerUrlProvider.overrideWithValue('https://home.example'),
          fixedDirectoryOverride(directory),
        ],
      );
      addTearDown(scoped.dispose);
      local.facetsAnswer = const SearchFacets(makes: ['Apple'], extensions: ['heic']);
      final subscription = scoped.listen(skylabSearchFacetsProvider, (_, _) {});
      await scoped.read(skylabLibraryPrefsProvider.notifier).ready;

      final facets = await scoped.read(skylabSearchFacetsProvider.future);

      expect(facets.makes, ['Apple']);
      expect(facets.extensions, ['heic']);
      expect(local.callsOf(LocalCallKind.facets).last.ownerIds, {alexId, caseyId}, reason: 'the search\'s own choice');
      subscription.close();
    });
  });
}

/// A store that already holds a choice for the search screen.
class _PresetStore extends MemoryLibraryScopeStore {
  @override
  Future<LibraryPreferences?> read(String accountKey) async => LibraryPreferences(
    global: LibraryScope.custom(const {ownerId}),
    searchOverride: LibraryScope.custom(const {alexId, caseyId}),
  );
}
