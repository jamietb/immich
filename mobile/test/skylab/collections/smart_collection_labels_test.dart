import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/person.model.dart';
import 'package:immich_mobile/domain/models/tag.model.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/widgets/smart_collection_labels.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/search/advanced_filter_labels.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/utils/option.dart';

import '../../unit/presentation/presentation_context.dart';
import 'helpers.dart';
import 'widget_helpers.dart';

void main() {
  late PresentationContext presentation;
  late CollectionsApp app;

  setUp(() async {
    presentation = await PresentationContext.create();
    app = CollectionsApp(presentation);
  });

  tearDown(() async => presentation.dispose());

  /// A context with the app's translations, to make labels with.
  Future<BuildContext> pumpContext(WidgetTester tester) async {
    await app.pump(tester, const SizedBox(key: Key('labels_host')));
    return tester.element(find.byKey(const Key('labels_host')));
  }

  SearchFilter base() => emptySearchFilter();

  testWidgets('a search that asks for nothing has no lines and says so in a row', (tester) async {
    final context = await pumpContext(tester);

    expect(describeCollectionQuery(context, SkylabQuery.empty()), isEmpty);
    expect(collectionSummary(context, SkylabQuery.empty()), 'No conditions yet');
  });

  testWidgets('the search text is described with the way it is matched', (tester) async {
    final context = await pumpContext(tester);
    List<String> lines(SearchFilter filter) => describeCollectionQuery(context, SkylabQuery(base: filter));

    expect(lines(base().copyWith(context: 'a dog on a beach')), ['Smart search: “a dog on a beach”']);
    expect(lines(base().copyWith(filename: 'IMG_')), ['File name contains “IMG_”']);
    expect(lines(base().copyWith(description: 'hike')), ['Description contains “hike”']);
    expect(lines(base().copyWith(ocr: 'invoice')), ['Text in the picture: “invoice”']);
    expect(lines(base().copyWith(assetId: 'asset-1')), ['Similar to a chosen photo']);
  });

  testWidgets('every filter of the search screen that is set gets a line, in the screen\'s order', (tester) async {
    final context = await pumpContext(tester);
    final filter = base().copyWith(
      filename: 'scan',
      people: {
        const Person(id: 'p-2', name: 'Sample Two'),
        const Person(id: 'p-1', name: 'Sample One'),
        const Person(id: 'p-3', name: ''),
      },
      location: const SearchLocationFilter(country: 'Sampleland', state: 'North', city: 'Exampleton'),
      camera: const SearchCameraFilter(make: 'Acme', model: 'X100'),
      date: SearchDateFilter(takenAfter: DateTime(2024, 1, 5), takenBefore: DateTime(2024, 2, 20)),
      mediaType: AssetType.video,
      rating: const SearchRatingFilter(rating: Option.some(4)),
      display: const SearchDisplayFilters(isNotInAlbum: true, isArchive: true, isFavorite: true),
      tags: {
        const Tag(id: 't-2', value: 'paper'),
        const Tag(id: 't-1', value: 'home'),
      },
    );

    final lines = describeCollectionQuery(context, SkylabQuery(base: filter, sort: SearchSort.fileName));

    // The order comes last, in the words the search screen has for it.
    expect(lines.last, 'Order: ${describeSort(context, SearchSort.fileName)}');
    expect(lines.sublist(0, lines.length - 1), [
      'File name contains “scan”',
      'People: Sample One, Sample Two, 1 person without a name',
      'Place: Exampleton, North, Sampleland',
      'Camera: Acme X100',
      'Taken from Jan 5, 2024 to Feb 20, 2024',
      'Videos only',
      'Rated 4 stars',
      'Favourites',
      'Archived',
      'Not in any album',
      'Tags: home, paper',
    ]);
  });

  testWidgets('open-ended dates, unrated and photos are worded on their own', (tester) async {
    final context = await pumpContext(tester);
    List<String> lines(SearchFilter filter) => describeCollectionQuery(context, SkylabQuery(base: filter));

    expect(lines(base().copyWith(date: SearchDateFilter(takenAfter: DateTime(2024, 1, 5)))), [
      'Taken on or after Jan 5, 2024',
    ]);
    expect(lines(base().copyWith(date: SearchDateFilter(takenBefore: DateTime(2024, 2, 20)))), [
      'Taken on or before Feb 20, 2024',
    ]);
    expect(lines(base().copyWith(rating: const SearchRatingFilter(rating: Option.some(null)))), ['Not rated']);
    expect(lines(base().copyWith(rating: const SearchRatingFilter(rating: Option.some(1)))), ['Rated 1 star']);
    expect(lines(base().copyWith(mediaType: AssetType.image)), ['Photos only']);
  });

  testWidgets('advanced conditions follow the filters of the search screen, in the words of the filter sheet', (
    tester,
  ) async {
    final context = await pumpContext(tester);

    final lines = describeCollectionQuery(context, richQuery());

    expect(lines.first, 'File name contains “receipt”');
    expect(lines.last, startsWith('Order: '));
    expect(lines, hasLength(5), reason: 'the text, three advanced conditions, the order');
    expect(collectionSummary(context, richQuery()), lines.join(' · '));
  });

  testWidgets('counts are exact, "at least", or not given at all', (tester) async {
    final context = await pumpContext(tester);

    expect(collectionCountLabel(context, count: 128, exact: true), '128 items');
    expect(collectionCountLabel(context, count: 1, exact: true), '1 item');
    expect(collectionCountLabel(context, count: 0, exact: true), '0 items');
    expect(collectionCountLabel(context, count: 40, exact: false), 'at least 40 items');
    expect(collectionCountLabel(context, count: 1, exact: false), 'at least 1 item');
    expect(collectionCountLabel(context, count: 0, exact: false), isNull, reason: '"at least nothing" says nothing');
    expect(collectionCountLabel(context, count: null, exact: false), isNull);

    expect(collectionCachedCountLabel(context, collection()), isNull);
    expect(collectionCachedCountLabel(context, collection(cache: cacheOf(7))), '7 items');
    expect(collectionCachedCountLabel(context, collection(cache: cacheOf(7, exact: false))), 'at least 7 items');
    expect(collectionCachedCountLabel(context, collection(cache: cacheOf(null, exact: false))), isNull);
  });

  testWidgets('the refresh time is given in the device\'s time zone', (tester) async {
    final context = await pumpContext(tester);
    final local = DateTime(2026, 3, 2, 10, 30);

    expect(collectionRefreshedLabel(context, local.toUtc()), 'Updated Mar 2, 2026 10:30');
  });

  testWidgets('libraries are "Follows app setting" or the fixed libraries by name', (tester) async {
    final context = await pumpContext(tester);
    final directory = standardDirectory();
    String label(CollectionLibraries libraries) =>
        collectionLibrariesLabel(context, libraries, ownUserId: ownerId, directory: directory);

    expect(label(const CollectionLibraries.followApp()), 'Follows app setting');
    expect(label(const CollectionLibraries.fixed(LibraryScope.all())), 'All libraries');
    expect(label(const CollectionLibraries.fixed(LibraryScope.allPartners())), 'All partner libraries');
    expect(label(CollectionLibraries.fixed(LibraryScope.custom(const {ownerId, alexId}))), 'My library, Alex Partner');
  });
}
