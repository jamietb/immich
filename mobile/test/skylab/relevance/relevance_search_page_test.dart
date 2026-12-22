// SL-005 – the search screen with a relevance setting, as a person meets it: the real search
// page over a server that ranks by distance (as Immich v4 does) and the fake device database.
//
// What is checked is what the screen shows and says: the results end where relevance does,
// an order re-sorts them and adds none, nothing is broadened or looked at further unless
// asked, and what was taken out by hand stays out.

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/extensions/asset_extensions.dart';
import 'package:immich_mobile/models/server_info/server_features.model.dart';
import 'package:immich_mobile/presentation/pages/search/paginated_search.provider.dart';
import 'package:immich_mobile/presentation/pages/search/search.page.dart';
import 'package:immich_mobile/providers/server_info.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/relevance/ranked_search.service.dart';
import 'package:immich_mobile/skylab/relevance/relevance_default.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/search/search_session.provider.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:mocktail/mocktail.dart';
import 'package:openapi/api.dart' as api;

import '../library/library_harness.dart';
import '../partner_search/helpers.dart';
import 'fake_ranking.dart';

void main() {
  late ScopeWidgetFixture fixture;
  late FakeRankingServer ranking;
  late FakeSearchServer pages;
  late MemoryRelevanceDefaultStore defaults;

  setUp(() async {
    fixture = await ScopeWidgetFixture.create();
    registerFallbackValue(AssetVisibility.timeline);
    when(
      () => fixture.context.repository.remoteAsset.repo.watchDeletedAssetIds(any(), any()),
    ).thenAnswer((_) => Stream.value(const <String>{}));
    pages = FakeSearchServer([]);
    defaults = MemoryRelevanceDefaultStore();
  });

  tearDown(() async => fixture.dispose());

  final searchField = find.byKey(const Key('search_text_field'));
  final relevanceNote = find.byKey(const Key('skylab_search_note_relevance'));
  final relevanceChip = find.byKey(const Key('skylab_adv_chip_relevance'));
  final noneQualify = find.byKey(const Key('skylab_search_none_qualify'));
  final action = find.byKey(const Key('skylab_search_status_action'));

  List<Override> overrides() => fixture.overrides([
    skylabScopedSearchServiceProvider.overrideWithValue(ScopedSearchService(pages.fetch)),
    skylabRankedSearchServiceProvider.overrideWithValue(RankedSearchService(ranking.fetch)),
    skylabRelevanceDefaultStoreProvider.overrideWithValue(defaults),
  ]);

  /// The real search page on a server that offers smart search, ranking as [server] does.
  Future<void> pumpSearchPage(WidgetTester tester, FakeRankingServer server) async {
    ranking = server;
    fixture.local.assets.addAll([for (final ranked in server.ranking) ranked.item.toDto()]);
    await pumpInOneScope(tester, const SearchPage(), overrides());
    when(() => fixture.context.service.serverInfo.getServerFeatures()).thenAnswer(
      (_) async =>
          const ServerFeatures(map: true, trash: true, oauthEnabled: false, passwordLogin: true, smartSearch: true),
    );
    await tester.container.read(serverInfoProvider.notifier).getServerFeatures();
    await tester.pumpAndSettle();
  }

  /// Takes the page off the screen while its providers are still there, as leaving it does.
  Future<void> leaveSearchPage(WidgetTester tester) => pumpInOneScope(tester, const SizedBox.shrink(), overrides());

  Future<void> tapAndSettle(WidgetTester tester, Finder finder) async {
    await tester.tap(finder);
    await tester.pumpAndSettle();
  }

  Future<void> submit(WidgetTester tester, String query) async {
    await tester.enterText(searchField, query);
    await tester.testTextInput.receiveAction(TextInputAction.search);
    await tester.pumpAndSettle();
  }

  SearchExtrasNotifier extras(WidgetTester tester) => tester.container.read(skylabSearchExtrasProvider.notifier);
  List<String> shown(WidgetTester tester) => [
    for (final asset in tester.container.read(paginatedSearchProvider).assets) (asset as RemoteAsset).id,
  ];
  String textOf(WidgetTester tester, Finder finder) => tester.widget<Text>(finder).data!;

  testWidgets('a smart search ends where relevance does, and the screen says of how many', (tester) async {
    await pumpSearchPage(tester, FakeRankingServer.typical());

    await submit(tester, 'a motorbike');

    expect(shown(tester).toSet(), ranking.idsLabelled('relevant').toSet());
    expect(shown(tester).first, 'relevant-0', reason: 'best match first');
    expect(ranking.asked.first.text, 'a motorbike', reason: 'the text is what the server ranks by');
    expect(pages.requests, isEmpty, reason: 'not the page-by-page search');
    expect(
      textOf(tester, relevanceNote),
      matches(RegExp(r'^Relevance: Balanced · 30 results of 30 candidates looked at · Weaker matches follow')),
    );
    expect(find.descendant(of: relevanceChip, matching: find.text('Relevance: Balanced')), findsOneWidget);
    expect(find.byKey(const Key('skylab_search_incomplete'), skipOffstage: false), findsNothing);
    expect(find.byKey(const Key('skylab_search_best_matches')), findsNothing);

    await leaveSearchPage(tester);
  });

  testWidgets('an order re-sorts the same results, asks the server nothing, and is one tap from undone', (
    tester,
  ) async {
    await pumpSearchPage(
      tester,
      FakeRankingServer.typical(
        durationOfRelevant: (index) => index < 3 ? [30000, 600000, 120000][index] : null,
        durationOfUnrelated: (index) => index % 50 == 0 ? 3600000 : null,
      ),
    );
    await submit(tester, 'a motorbike');
    final byRelevance = shown(tester);
    final asked = ranking.requests.length;

    extras(tester).setSort(SearchSort.durationLongest);
    await tester.pumpAndSettle();

    expect(shown(tester).toSet(), byRelevance.toSet(), reason: 'no hour-long video of something else');
    expect(shown(tester).take(3), ['relevant-1', 'relevant-2', 'relevant-0'], reason: '10 min, 2 min, 30 s');
    expect(shown(tester).skip(3), byRelevance.skip(3), reason: 'photographs have no length: best match first');
    expect(ranking.requests, hasLength(asked));
    expect(
      textOf(tester, find.byKey(const Key('skylab_search_note_sorted'))),
      'Sorted among these results only: the order added none.',
    );

    await tapAndSettle(tester, find.byKey(const Key('skylab_search_note_relevance_order')));
    expect(shown(tester), byRelevance);
    expect(tester.container.read(skylabSearchExtrasProvider).sort, SearchSort.automatic);

    await leaveSearchPage(tester);
  });

  testWidgets('nothing fits closely enough: the screen says so, and broadens only when asked', (tester) async {
    await pumpSearchPage(tester, FakeRankingServer.typical(relevant: 0));

    await submit(tester, 'a wedding cake');

    expect(shown(tester), isEmpty);
    expect(noneQualify, findsOneWidget);
    expect(find.textContaining('Nothing fits closely enough for "Balanced"'), findsOneWidget);
    expect(find.descendant(of: action, matching: find.text('Broaden to "Broad"')), findsOneWidget);
    expect(tester.container.read(skylabSearchExtrasProvider).relevance, RelevanceSettings.standard);

    await tapAndSettle(tester, action);
    expect(tester.container.read(skylabSearchExtrasProvider).relevance!.preset, RelevancePreset.broad);
    expect(shown(tester).length, lessThan(5), reason: 'next to nothing: "Broad" lets a stray one in');

    extras(tester).setRelevance(const RelevanceSettings(preset: RelevancePreset.unrestricted));
    await tester.pumpAndSettle();
    expect(shown(tester), hasLength(100), reason: 'the ranking as it is, because that was asked for');
    expect(noneQualify, findsNothing);
    expect(textOf(tester, relevanceNote), startsWith('The 100 best matches, not limited by relevance.'));
    expect(await defaults.read(fixture.accountKey), isNull, reason: 'broadening one search is not a new default');

    await leaveSearchPage(tester);
  });

  testWidgets('a candidate limit is where the search stops until "Look at more" is pressed', (tester) async {
    await pumpSearchPage(tester, FakeRankingServer.typical());
    extras(tester).setRelevance(const RelevanceSettings(preset: RelevancePreset.strict, candidateLimit: 25));

    await submit(tester, 'a motorbike');

    expect(shown(tester), hasLength(25));
    expect(textOf(tester, relevanceNote), startsWith('Relevance: Strict · 25 results of 25 candidates looked at'));
    expect(textOf(tester, relevanceNote), isNot(contains('Weaker matches follow')), reason: 'the end was not reached');
    // Under the results, wherever the list has got to (the test's list lays out no further).
    final footer = find.byKey(const Key('skylab_search_incomplete'), skipOffstage: false);
    Finder inFooter(Finder what) => find.descendant(of: footer, matching: what, skipOffstage: false);
    expect(footer, findsOneWidget);
    expect(
      inFooter(find.textContaining('25 candidates were looked at, which is the limit', skipOffstage: false)),
      findsOneWidget,
    );
    final more = inFooter(find.byKey(const Key('skylab_search_status_action'), skipOffstage: false));
    expect(inFooter(find.text('Look at more', skipOffstage: false)), findsOneWidget);

    // The end of the list is not a request for more: only the button is.
    await tester.container
        .read(paginatedSearchProvider.notifier)
        .search(emptySearchFilter().copyWith(context: 'a motorbike'));
    await tester.pumpAndSettle();
    expect(shown(tester), hasLength(25));

    tester.widget<FilledButton>(more).onPressed!();
    await tester.pumpAndSettle();

    expect(shown(tester), hasLength(30));
    expect(footer, findsNothing);

    await leaveSearchPage(tester);
  });

  testWidgets('results taken out by hand stay out, and one tap puts them back', (tester) async {
    await pumpSearchPage(tester, FakeRankingServer.typical());
    await submit(tester, 'a motorbike');
    final asked = ranking.requests.length;

    expect(extras(tester).exclude(['relevant-3', 'relevant-4']), isTrue);
    await tester.pumpAndSettle();

    expect(shown(tester), hasLength(28));
    expect(shown(tester), isNot(contains('relevant-3')));
    expect(ranking.requests, hasLength(asked), reason: 'nothing to ask the server for');
    final chip = find.byKey(const Key('skylab_adv_chip_excluded'));
    expect(find.descendant(of: chip, matching: find.text('2 assets taken out by hand')), findsOneWidget);

    await tester.ensureVisible(chip);
    await tapAndSettle(tester, find.descendant(of: chip, matching: find.byTooltip('Put back what was taken out')));
    expect(shown(tester), hasLength(30));
    expect(chip, findsNothing);

    await leaveSearchPage(tester);
  });

  testWidgets('a default of one\'s own is what a new search starts with', (tester) async {
    await defaults.write(fixture.accountKey, const RelevanceSettings(preset: RelevancePreset.veryStrict));
    // The weakest of the relevant lie between "Very strict" and "Balanced".
    await pumpSearchPage(tester, FakeRankingServer.typical(weakest: 0.722));

    await submit(tester, 'a motorbike');

    expect(find.descendant(of: relevanceChip, matching: find.text('Relevance: Very strict')), findsOneWidget);
    final strictly = shown(tester).length;
    expect(strictly, inInclusiveRange(1, 29));

    extras(tester).setRelevance(RelevanceSettings.standard);
    await tester.pumpAndSettle();
    expect(shown(tester).length, greaterThan(strictly));

    await leaveSearchPage(tester);
  });

  testWidgets('a server that gives no distances: a number of best matches, said as that', (tester) async {
    await pumpSearchPage(tester, FakeRankingServer.typical()..opaqueCursors = true);

    await submit(tester, 'a motorbike');

    expect(shown(tester), hasLength(const RelevanceRules().ranks[RelevancePreset.balanced]));
    expect(textOf(tester, relevanceNote), startsWith('These are the 50 best matches: this server gives the app no'));
    expect(textOf(tester, relevanceNote), contains('"Balanced" is a number of matches here'));

    await leaveSearchPage(tester);
  });

  testWidgets('a search by a picture that is gone says so, and searches nothing in its place', (tester) async {
    await pumpSearchPage(tester, FakeRankingServer.typical());
    ranking.failNext = api.ApiException(400, '{"message":"Not found or no asset.read access"}');

    tester.container.read(searchPreFilterProvider.notifier).setFilter(emptySearchFilter().copyWith(assetId: 'gone'));
    await tester.pumpAndSettle();

    expect(find.byKey(const Key('skylab_search_reference_gone')), findsOneWidget);
    expect(find.textContaining('is no longer available. Nothing else is searched in its place.'), findsOneWidget);
    expect(shown(tester), isEmpty);
    expect(ranking.requests, hasLength(1));
    expect(find.byKey(const Key('skylab_search_error')), findsNothing);

    await leaveSearchPage(tester);
  });
}
