import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/person.model.dart';
import 'package:immich_mobile/domain/models/tag.model.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/collections/widgets/smart_collection_labels.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/relevance/relevance_labels.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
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
  });

  testWidgets('the parts of a search can be asked for one by one', (tester) async {
    final context = await pumpContext(tester);
    final filter = base().copyWith(
      context: 'a dog on a beach',
      mediaType: AssetType.video,
      display: const SearchDisplayFilters(isNotInAlbum: false, isArchive: false, isFavorite: true),
    );

    expect(describeSearchText(context, filter), 'Smart search: “a dog on a beach”');
    expect(describeSearchText(context, base()), isNull);
    expect(describeBaseFilters(context, filter), ['Videos only', 'Favourites']);
    expect(
      describeBaseFilters(context, base().copyWith(filename: 'scan')),
      isEmpty,
      reason: 'the text is not a filter',
    );
    expect(describeCollectionQuery(context, SkylabQuery(base: filter)), [
      'Smart search: “a dog on a beach”',
      'Videos only',
      'Favourites',
    ]);
  });

  group('the one line a row has for the search', () {
    const holiday = NamedRef(id: 'a1', name: 'Holiday');
    const videos = MediaCriteria(kinds: {MediaKind.video});

    testWidgets('starts with the albums and the order, then the text and every other condition', (tester) async {
      final context = await pumpContext(tester);

      expect(
        collectionSummary(
          context,
          const SkylabQuery(
            base: SearchFilter(
              people: {},
              location: SearchLocationFilter(),
              camera: SearchCameraFilter(),
              date: SearchDateFilter(),
              rating: SearchRatingFilter(),
              display: SearchDisplayFilters(isNotInAlbum: false, isArchive: false, isFavorite: false),
              mediaType: AssetType.other,
            ),
            advanced: AdvancedCriteria(
              media: videos,
              organisation: OrganisationCriteria(albumsAny: [holiday]),
            ),
            sort: SearchSort.durationLongest,
          ),
        ),
        'Album: Holiday · Longest first · Media type: Videos',
      );
      expect(
        collectionSummary(
          context,
          SkylabQuery(
            base: base().copyWith(context: 'a dog on a beach', mediaType: AssetType.image),
            advanced: const AdvancedCriteria(
              media: MediaCriteria(livePhoto: false),
              organisation: OrganisationCriteria(
                favourite: true,
                albumsAny: [
                  holiday,
                  NamedRef(id: 'a2', name: 'Family'),
                ],
                albumsNone: [NamedRef(id: 'a3', name: 'Drafts')],
              ),
            ),
            sort: SearchSort.ratingHighest,
          ),
        ),
        'Albums: Family, Holiday · Not in album: Drafts · Rating, highest first · '
        'Smart search: “a dog on a beach” · Photos only · No Live Photos · Favourites only',
      );
    });

    testWidgets('a search without albums or order reads as before', (tester) async {
      final context = await pumpContext(tester);

      expect(collectionSummary(context, fileNameQuery('receipt')), 'File name contains “receipt”');
      expect(
        collectionSummary(
          context,
          SkylabQuery(
            base: base().copyWith(filename: 'scan'),
            advanced: const AdvancedCriteria(media: videos),
          ),
        ),
        'File name contains “scan” · Media type: Videos',
      );
    });

    testWidgets('names albums as they are called today and marks one that is gone', (tester) async {
      final context = await pumpContext(tester);
      const query = SkylabQuery(
        base: SearchFilter(
          people: {},
          location: SearchLocationFilter(),
          camera: SearchCameraFilter(),
          date: SearchDateFilter(),
          rating: SearchRatingFilter(),
          display: SearchDisplayFilters(isNotInAlbum: false, isArchive: false, isFavorite: false),
          mediaType: AssetType.other,
        ),
        advanced: AdvancedCriteria(
          organisation: OrganisationCriteria(
            albumsAny: [
              holiday,
              NamedRef(id: 'gone', name: 'Summer camp'),
            ],
          ),
        ),
      );

      expect(collectionSummary(context, query), 'Albums: Holiday, Summer camp', reason: 'not known: as saved');
      expect(
        collectionSummary(context, query, albums: const {'a1': 'Holiday in Wales'}),
        'Albums: Summer camp (not available), Holiday in Wales',
      );
    });

    testWidgets('the order is said in as few words as tell which one it is', (tester) async {
      final context = await pumpContext(tester);
      String brief(SearchSort sort) => describeSortBriefly(context, sort);

      expect(brief(SearchSort.durationLongest), 'Longest first');
      expect(brief(SearchSort.durationShortest), 'Shortest first');
      expect(brief(SearchSort.fileName), 'A to Z');
      expect(brief(SearchSort.fileNameDescending), 'Z to A');
      expect(brief(SearchSort.fileSizeLargest), 'Largest first');
      expect(brief(SearchSort.takenOldest), 'Oldest first');
      // "Newest first" and "Highest first" alone could be more than one field.
      expect(brief(SearchSort.uploadedNewest), 'Date uploaded, newest first');
      expect(brief(SearchSort.modifiedOldest), 'Date modified, oldest first');
      expect(brief(SearchSort.resolutionHighest), 'Resolution, highest first');
      expect(brief(SearchSort.ratingLowest), 'Rating, lowest first');
      final all = {for (final sort in SearchSort.values) brief(sort)};
      expect(all, hasLength(SearchSort.values.length), reason: 'no two orders read the same');
    });
  });

  testWidgets('the order is the chosen one, or the default for the kind of search', (tester) async {
    final context = await pumpContext(tester);

    expect(describeQueryOrder(context, fileNameQuery('receipt')), 'Default: newest first');
    expect(
      describeQueryOrder(context, SkylabQuery(base: base().copyWith(context: 'beach'))),
      'Default: best match first',
    );
    expect(
      describeQueryOrder(context, SkylabQuery(base: base().copyWith(assetId: 'asset-1'))),
      'Default: best match first',
    );
    expect(describeQueryOrder(context, SkylabQuery(base: base().copyWith(ocr: 'invoice'))), 'Default: newest first');
    expect(
      describeQueryOrder(
        context,
        SkylabQuery(
          base: base().copyWith(context: 'beach'),
          sort: SearchSort.fileSizeSmallest,
        ),
      ),
      'File size, smallest first',
    );
  });

  group('relevance, the second order and assets taken out (SL-005)', () {
    const strict = RelevanceSettings(preset: RelevancePreset.strict, candidateLimit: 250);
    SkylabQuery smart({
      SearchSort sort = SearchSort.automatic,
      SearchSort? thenBy,
      RelevanceSettings? relevance = strict,
      Set<String> excluded = const {},
    }) => SkylabQuery(
      base: emptySearchFilter().copyWith(context: 'a motorbike'),
      sort: sort,
      thenBy: thenBy,
      relevance: relevance,
      excluded: excluded,
    );

    testWidgets('a setting is said with its preset and, when one was chosen, its limit', (tester) async {
      final context = await pumpContext(tester);

      expect(describeRelevance(context, strict), 'Relevance: Strict, at most the 250 best matches');
      expect(describeRelevance(context, RelevanceSettings.standard), 'Relevance: Balanced');
      expect(
        describeRelevance(
          context,
          const RelevanceSettings(preset: RelevancePreset.veryStrict, candidateLimit: RelevanceSettings.unlimited),
        ),
        'Relevance: Very strict',
      );
      expect(
        describeRelevance(context, const RelevanceSettings(preset: RelevancePreset.broad, candidateLimit: 25)),
        'Relevance: Broad, at most the 25 best matches',
      );
      expect(describeRelevance(context, null), 'Relevance: not limited (saved before relevance settings)');
      expect(
        [for (final preset in RelevancePreset.values) describePreset(context, preset)],
        ['Very strict', 'Strict', 'Balanced', 'Broad', 'Unrestricted', 'Custom', 'Best matches'],
      );
      // A strictness of one's own is said by where it lies, never as a number of anything.
      expect(
        describeRelevance(context, const RelevanceSettings.custom(5)),
        'Relevance: Custom (Between Broad and Balanced)',
      );
      expect(
        describeRelevance(context, const RelevanceSettings.custom(7, candidateLimit: 100)),
        'Relevance: Custom (As Balanced), at most the 100 best matches',
      );
      expect(describeStrictness(context, 0), 'Broader than Broad');
      expect(describeStrictness(context, 20), 'Stricter than Very strict');
      expect(describeStrictness(context, 11), 'Between Strict and Very strict');
      for (var level = RelevanceSettings.minLevel; level <= RelevanceSettings.maxLevel; level++) {
        expect(describeStrictness(context, level), isNot(matches(RegExp(r'[0-9%]'))), reason: 'level $level');
      }
      expect(describeRelevance(context, const RelevanceSettings.bestMatches(50)), 'Relevance: The 50 best matches');
      expect(describeRelevance(context, const RelevanceSettings.bestMatches(1)), 'Relevance: The best match');
      final effects = {for (final preset in RelevancePreset.values) describePresetEffect(context, preset)};
      expect(effects, hasLength(RelevancePreset.values.length), reason: 'each says something of its own');
      expect(effects, everyElement(isNot(contains('%'))), reason: 'no percentage is claimed anywhere');
    });

    testWidgets('a search says its setting only where it has one to say', (tester) async {
      final context = await pumpContext(tester);

      expect(describeQueryRelevance(context, smart()), 'Relevance: Strict, at most the 250 best matches');
      expect(
        describeQueryRelevance(context, smart(relevance: null)),
        'Relevance: not limited (saved before relevance settings)',
      );
      expect(describeQueryRelevance(context, fileNameQuery('receipt')), isNull, reason: 'not a ranked search');

      expect(describeCollectionQuery(context, smart(sort: SearchSort.durationLongest, excluded: const {'a', 'b'})), [
        'Smart search: “a motorbike”',
        'Relevance: Strict, at most the 250 best matches',
        'Order: Duration, longest first',
        '2 assets taken out by hand',
      ]);
      expect(describeCollectionQuery(context, smart(relevance: null)), [
        'Smart search: “a motorbike”',
      ], reason: 'a search saved before reads as it always did');
    });

    testWidgets('the second order: the ranking for a search with a setting, one\'s own when chosen', (tester) async {
      final context = await pumpContext(tester);

      expect(describeQueryThenBy(context, smart()), isNull, reason: 'nothing to come second to');
      expect(describeQueryThenBy(context, smart(sort: SearchSort.durationLongest)), 'Then by: Best match');
      expect(
        describeQueryThenBy(context, smart(sort: SearchSort.durationLongest, thenBy: SearchSort.fileName)),
        'Then by: File name, A to Z',
      );
      expect(
        describeQueryThenBy(context, smart(sort: SearchSort.durationLongest, thenBy: SearchSort.durationShortest)),
        'Then by: Best match',
        reason: 'the same field again says nothing',
      );
      // Without a setting there is no ranking to go by, and "newest first" goes without saying.
      expect(describeQueryThenBy(context, smart(sort: SearchSort.durationLongest, relevance: null)), isNull);
      expect(describeQueryThenBy(context, fileNameQuery('receipt').copyWith(sort: SearchSort.fileSizeLargest)), isNull);
    });

    testWidgets('what such a search can and cannot promise', (tester) async {
      final context = await pumpContext(tester);
      List<SearchLimit> limits(SkylabQuery query) => searchLimitsOf(query, allLibraries: true);

      expect(limits(smart()), [SearchLimit.rankedRelevance]);
      expect(limits(smart(sort: SearchSort.durationLongest)), [
        SearchLimit.rankedRelevance,
        SearchLimit.rankedRelevanceOrder,
      ]);
      expect(limits(smart(relevance: const RelevanceSettings(preset: RelevancePreset.unrestricted))), [
        SearchLimit.rankedUnrestricted,
      ]);
      // A search saved before keeps the limits it always had.
      expect(limits(smart(relevance: null, sort: SearchSort.durationLongest)), [
        SearchLimit.ranked,
        SearchLimit.rankedOrder,
      ]);
      expect(
        limits(
          smart().copyWith(
            advanced: const AdvancedCriteria(
              organisation: OrganisationCriteria(
                albumsAny: [NamedRef(id: 'a1', name: 'Holiday')],
              ),
            ),
          ),
        ),
        [SearchLimit.rankedRelevance],
        reason: 'the server searches the albums itself: nothing is left out of them',
      );

      expect(
        describeSearchLimit(context, SearchLimit.rankedRelevance),
        'Smart search ranks the whole library and has no cut-off of its own. The results end where, by the '
        'relevance setting, they stop fitting the search. That is an estimate: something that fits can be left '
        'out, and something unrelated can get in.',
      );
      expect(
        describeSearchLimit(context, SearchLimit.rankedRelevanceOrder),
        'The order is applied to the results that qualify, and adds none.',
      );
    });
  });

  group('limits', () {
    const album = NamedRef(id: 'a1', name: 'Holiday');
    const second = NamedRef(id: 'a2', name: 'Family');
    SkylabQuery smart({List<NamedRef> albums = const [], SearchSort sort = SearchSort.automatic}) => SkylabQuery(
      base: emptySearchFilter().copyWith(context: 'a dog on a beach'),
      advanced: AdvancedCriteria(organisation: OrganisationCriteria(albumsAny: albums)),
      sort: sort,
    );
    List<SearchLimit> limits(SkylabQuery query, {bool allLibraries = true, Map<String, String>? albums}) =>
        searchLimitsOf(query, allLibraries: allLibraries, albums: albums);

    test('smart search: the results are the best matches, never a complete list', () {
      expect(limits(smart()), [SearchLimit.ranked]);
      expect(limits(smart(), allLibraries: false), [SearchLimit.ranked]);
      expect(limits(SkylabQuery(base: emptySearchFilter().copyWith(assetId: 'asset-1'))), [
        SearchLimit.ranked,
      ], reason: '"similar to" is ranked too');
    });

    test('smart search in another order: the order only sorts what was looked at', () {
      expect(limits(smart(sort: SearchSort.takenNewest)), [SearchLimit.ranked, SearchLimit.rankedOrder]);
      for (final sort in SearchSort.values.where((sort) => sort != SearchSort.automatic)) {
        expect(limits(smart(sort: sort)), contains(SearchLimit.rankedOrder), reason: sort.name);
      }
    });

    test('smart search in one album: the assets of the user and of partners only', () {
      expect(limits(smart(albums: const [album])), [SearchLimit.ranked, SearchLimit.rankedOneAlbum]);
      expect(limits(smart(albums: const [album], sort: SearchSort.ratingHighest)), [
        SearchLimit.ranked,
        SearchLimit.rankedOrder,
        SearchLimit.rankedOneAlbum,
      ]);
    });

    test('smart search in several albums: checked on the device, within a limit', () {
      expect(limits(smart(albums: const [album, second])), [SearchLimit.ranked, SearchLimit.rankedSeveralAlbums]);
    });

    test('an album that is gone is not an album searched; an excluded album is not one either', () {
      const known = {'a1': 'Holiday'};
      expect(limits(smart(albums: const [album, second]), albums: known), [
        SearchLimit.ranked,
        SearchLimit.rankedOneAlbum,
      ]);
      expect(limits(smart(albums: const [second]), albums: known), [SearchLimit.ranked]);
      expect(
        limits(
          SkylabQuery(
            base: emptySearchFilter().copyWith(context: 'beach'),
            advanced: const AdvancedCriteria(organisation: OrganisationCriteria(albumsNone: [album])),
          ),
        ),
        [SearchLimit.ranked],
      );
    });

    test('text in pictures or tags without smart text: the server, page by page', () {
      final ocr = SkylabQuery(base: emptySearchFilter().copyWith(ocr: 'invoice'));
      final tagged = SkylabQuery(
        base: emptySearchFilter().copyWith(
          tags: {const Tag(id: 't-1', value: 'paper')},
        ),
      );
      expect(limits(ocr), [SearchLimit.serverPaged]);
      expect(limits(tagged), [SearchLimit.serverPaged]);
      expect(limits(ocr, allLibraries: false), [SearchLimit.serverPaged]);
      expect(limits(ocr.copyWith(sort: SearchSort.fileName)), [SearchLimit.serverPaged, SearchLimit.serverPagedOrder]);
      expect(
        limits(
          SkylabQuery(
            base: emptySearchFilter().copyWith(
              context: 'beach',
              tags: {const Tag(id: 't-1', value: 'paper')},
            ),
          ),
        ),
        [SearchLimit.ranked],
        reason: 'with smart text the ranking is what matters',
      );
    });

    test('everything else is answered from this device', () {
      final byName = fileNameQuery('receipt');
      expect(limits(byName, allLibraries: false), [SearchLimit.onDevice]);
      expect(limits(byName.copyWith(sort: SearchSort.fileName)), [SearchLimit.onDevice]);
      expect(limits(richQuery()), [SearchLimit.onDevice]);
      expect(
        limits(
          SkylabQuery(
            base: emptySearchFilter(),
            advanced: const AdvancedCriteria(media: MediaCriteria(kinds: {MediaKind.video})),
          ),
        ),
        [SearchLimit.onDevice],
      );
    });

    test('with all libraries, no advanced filter and no order the server answers, as in the official app', () {
      final byName = fileNameQuery('receipt');
      expect(limits(byName), [SearchLimit.serverAsUpstream]);
      expect(limits(SkylabQuery(base: emptySearchFilter().copyWith(mediaType: AssetType.video))), [
        SearchLimit.serverAsUpstream,
      ]);
    });

    test('a search that asks for nothing has no limits to state', () {
      expect(limits(SkylabQuery.empty()), isEmpty);
      expect(limits(SkylabQuery.empty().copyWith(sort: SearchSort.fileName)), isEmpty);
    });

    testWidgets('every limit is a sentence of its own', (tester) async {
      final context = await pumpContext(tester);
      final sentences = {for (final limit in SearchLimit.values) limit: describeSearchLimit(context, limit)};

      expect(sentences.values.toSet(), hasLength(SearchLimit.values.length));
      for (final sentence in sentences.values) {
        expect(sentence, isNot(contains('skylab_')), reason: 'translated');
        expect(sentence, endsWith('.'));
      }
      expect(
        sentences[SearchLimit.ranked],
        'Smart search ranks everything and has no cut-off. The results are the best matches, not a complete list.',
      );
      expect(
        sentences[SearchLimit.rankedOrder],
        'The order is applied to the 1,500 best matches, not to everything. They are all fetched before anything is '
        'shown; more can be included from the results.',
      );
      expect(
        sentences[SearchLimit.rankedOneAlbum],
        'Within an album, smart search covers your own library and the partners shown in your timeline. '
        'What other members added is not searched, and the screen says how much that is.',
      );
      expect(
        sentences[SearchLimit.rankedSeveralAlbums],
        'With more than one album, the server is asked about everything and the albums are checked on this device, '
        'within a limit. Matches can be missed until Keep searching is used.',
      );
      expect(
        sentences[SearchLimit.serverPaged],
        'Text in pictures and tags are searched by the server, page by page, within a limit. '
        'Keep searching goes on from there.',
      );
      expect(
        sentences[SearchLimit.onDevice],
        'Answered from this device: complete, with an exact count, and also offline.',
      );
      expect(
        describeSearchLimits(context, smart(albums: const [album], sort: SearchSort.takenOldest), allLibraries: true),
        [sentences[SearchLimit.ranked], sentences[SearchLimit.rankedOrder], sentences[SearchLimit.rankedOneAlbum]],
      );
    });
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

  testWidgets('the last refresh is the count and the time, or "Not opened yet"', (tester) async {
    final context = await pumpContext(tester);
    final refreshed = collectionRefreshedLabel(context, cacheOf(7).refreshedAt);

    expect(collectionLastRefreshLabel(context, collection()), 'Not opened yet');
    expect(collectionLastRefreshLabel(context, collection(cache: cacheOf(7))), '7 items · $refreshed');
    expect(
      collectionLastRefreshLabel(context, collection(cache: cacheOf(7, exact: false))),
      'at least 7 items · $refreshed',
    );
    expect(collectionLastRefreshLabel(context, collection(cache: cacheOf(null, exact: false))), refreshed);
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

  testWidgets('where a search is shown in full, every library is named', (tester) async {
    final context = await pumpContext(tester);
    final directory = standardDirectory();
    String full(LibraryScope scope) => libraryScopeFullLabel(context, scope, ownUserId: ownerId, directory: directory);

    expect(full(const LibraryScope.all()), 'All libraries');
    expect(full(const LibraryScope.allPartners()), 'All partner libraries');
    expect(full(LibraryScope.custom(const {alexId})), 'Alex Partner');
    expect(
      full(LibraryScope.custom(const {ownerId, alexId, blakeId, caseyId})),
      'My library, Alex Partner, Blake Partner, Casey Hidden',
      reason: 'a row would say "+2"',
    );
    expect(full(LibraryScope.custom(const {alexId, 'somebody-else'})), 'Alex Partner, 1 library');
    expect(full(LibraryScope.custom(const {})), 'No libraries');
  });
}
