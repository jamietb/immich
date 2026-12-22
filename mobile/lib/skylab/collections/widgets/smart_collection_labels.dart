// SL-003 – the words the screens use for a smart collection: what it looks
// for, which libraries it covers, how much it found and when, and what it
// cannot promise.
//
// Text only, so the list, the cards, the save dialog, the details sheet and
// the collection's own page say the same thing in the same way.

import 'package:easy_localization/easy_localization.dart';
import 'package:flutter/widgets.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/extensions/datetime_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/partner_search/widgets/library_scope_picker.dart';
import 'package:immich_mobile/skylab/relevance/relevance_labels.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/advanced_filter_labels.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/utils/option.dart';

/// "128 items", "at least 40 items", or null when the number is not known.
/// A number is never made up: an inexact count of nothing says nothing.
String? collectionCountLabel(BuildContext context, {required int? count, required bool exact}) {
  if (count == null || (!exact && count == 0)) {
    return null;
  }
  return exact
      ? context.t.skylab_collection_count(count: count)
      : context.t.skylab_collection_count_at_least(count: count);
}

/// The count the last successful refresh recorded, if any.
String? collectionCachedCountLabel(BuildContext context, SmartCollection collection) {
  final cache = collection.cache;
  return cache == null ? null : collectionCountLabel(context, count: cache.count, exact: cache.countIsExact);
}

/// "Updated 4 Dec 2026, 11:30", in the device's time zone.
String collectionRefreshedLabel(BuildContext context, DateTime refreshedAt) => context.t.skylab_collection_refreshed(
  date: DateFormat.yMMMd(resolvedDateTimeLocale()).add_Hm().format(refreshedAt.toLocal()),
);

/// What the last refresh found and when: "128 items · Updated 4 Dec 2026,
/// 11:30", or "Not opened yet".
String collectionLastRefreshLabel(BuildContext context, SmartCollection collection) {
  final cache = collection.cache;
  return cache == null
      ? context.t.skylab_collection_never_refreshed
      : [
          ?collectionCachedCountLabel(context, collection),
          collectionRefreshedLabel(context, cache.refreshedAt),
        ].join(' · ');
}

/// Which libraries a collection covers: "Follows app setting", or the fixed libraries by name.
String collectionLibrariesLabel(
  BuildContext context,
  CollectionLibraries libraries, {
  required String? ownUserId,
  required LibraryDirectory? directory,
}) => switch (libraries) {
  FollowAppLibraries() => context.t.skylab_collection_libraries_follow,
  FixedLibraries(:final scope) => libraryScopeLabel(context, scope, ownUserId: ownUserId, directory: directory),
};

/// Every library of [scope] by name, however many there are. For the places
/// that show a saved search in full; rows and chips use [libraryScopeLabel].
String libraryScopeFullLabel(
  BuildContext context,
  LibraryScope scope, {
  required String? ownUserId,
  required LibraryDirectory? directory,
}) {
  if (scope.mode != LibraryScopeMode.custom) {
    return libraryScopeLabel(context, scope, ownUserId: ownUserId, directory: directory);
  }
  final own = ownUserId != null && scope.ownerIds.contains(ownUserId);
  final others = scope.ownerIds.where((id) => id != ownUserId).toList();
  final names = [
    if (own) context.t.skylab_scope_my_library,
    if (others.isNotEmpty) libraryNames(context, others, directory: directory),
  ];
  return names.isEmpty ? context.t.skylab_scope_none_selected : names.join(', ');
}

String _day(DateTime instant) => DateFormat.yMMMd(resolvedDateTimeLocale()).format(instant.toLocal());

String _quoted(BuildContext context, String text) => context.t.skylab_collection_quoted(text: text);

/// The search text and how it is matched ("Smart search: “a dog on a beach”"),
/// or null when the search has no text.
String? describeSearchText(BuildContext context, SearchFilter base) {
  final t = context.t;
  final text = _quoted(context, base.searchText);
  return switch (base.textMode) {
    SearchTextMode.smart => t.skylab_collection_text_smart(text: text),
    SearchTextMode.fileName => t.skylab_collection_text_file_name(text: text),
    SearchTextMode.description => t.skylab_collection_text_description(text: text),
    SearchTextMode.ocr => t.skylab_collection_text_ocr(text: text),
    null => null,
  };
}

/// One line per filter of the search screen itself that is set (the ones the
/// official app has too): similar photos, people, place, camera, date, type,
/// rating, display options and tags, in the screen's order.
List<String> describeBaseFilters(BuildContext context, SearchFilter base) {
  final t = context.t;
  final place = [
    base.location.city,
    base.location.state,
    base.location.country,
  ].whereType<String>().where((part) => part.isNotEmpty).join(', ');
  final camera = [base.camera.make, base.camera.model].whereType<String>().where((part) => part.isNotEmpty).join(' ');
  final after = base.date.takenAfter;
  final before = base.date.takenBefore;
  final people = base.people.map((person) => person.name.trim()).where((name) => name.isNotEmpty).toList()..sort();
  final unnamedPeople = base.people.length - people.length;
  final tags = (base.tags ?? const {}).map((tag) => tag.value).toList()..sort();

  return [
    if (base.assetId?.isNotEmpty ?? false) t.skylab_collection_filter_similar,
    if (base.people.isNotEmpty)
      t.skylab_collection_filter_people(
        people: [
          ...people,
          if (unnamedPeople > 0) t.skylab_collection_filter_people_unnamed(count: unnamedPeople),
        ].join(', '),
      ),
    if (place.isNotEmpty) t.skylab_collection_filter_place(place: place),
    if (camera.isNotEmpty) t.skylab_collection_filter_camera(camera: camera),
    if (after != null && before != null)
      t.skylab_collection_filter_taken_between(start: _day(after), end: _day(before))
    else if (after != null)
      t.skylab_collection_filter_taken_from(start: _day(after))
    else if (before != null)
      t.skylab_collection_filter_taken_until(end: _day(before)),
    ...switch (base.mediaType) {
      AssetType.image => [t.skylab_collection_filter_photos],
      AssetType.video => [t.skylab_collection_filter_videos],
      AssetType.audio => [t.skylab_collection_filter_audio],
      AssetType.other => const <String>[],
    },
    if (base.rating.rating case Some(:final value)) t.skylab_collection_filter_rating(count: value ?? 0),
    if (base.display.isFavorite) t.skylab_collection_filter_favourites,
    if (base.display.isArchive) t.skylab_collection_filter_archived,
    if (base.display.isNotInAlbum) t.skylab_collection_filter_not_in_album,
    if (tags.isNotEmpty) t.skylab_collection_filter_tags(tags: tags.join(', ')),
  ];
}

/// One line per condition of [query], in the order the search screen has them:
/// the search text and how it is matched, the filters of the search screen, the
/// advanced filters, then the order when it is not the usual one. Empty when
/// the search asks for nothing.
///
/// With [albums] (the app's albums, ID to current name) albums are named as
/// they are called today and marked when they are not available any more.
List<String> describeCollectionQuery(BuildContext context, SkylabQuery query, {Map<String, String>? albums}) => [
  ?describeSearchText(context, query.base),
  ...describeBaseFilters(context, query.base),
  ...describeCriteria(context, query.advanced, albums: albums),
  // Only a setting that cuts is a condition; a search saved without one reads as it always did.
  if (query.effectiveRelevance case final relevance?) describeRelevance(context, relevance),
  if (query.sort != SearchSort.automatic) context.t.skylab_collection_order(order: describeSort(context, query.sort)),
  if (query.excluded.isNotEmpty) context.t.skylab_summary_excluded(count: query.excluded.length),
];

/// The order results come in, in words: the chosen one, or what the default is
/// for this kind of search (best match first for smart search, newest first otherwise).
String describeQueryOrder(BuildContext context, SkylabQuery query) {
  if (query.sort != SearchSort.automatic) {
    return describeSort(context, query.sort);
  }
  return query.base.isRanked
      ? context.t.skylab_lines_order_default_ranked
      : context.t.skylab_lines_order_default_newest;
}

/// The second order of [query] in words: what decides between results the first order leaves
/// equal. Null when there is no first order, and when the second is the long-standing usual
/// one (newest first), which goes without saying.
String? describeQueryThenBy(BuildContext context, SkylabQuery query) {
  if (query.sort == SearchSort.automatic) {
    return null;
  }
  final thenBy = query.thenBy;
  if (thenBy != null && thenBy.field != query.sort.field) {
    return context.t.skylab_summary_then_by(order: describeSort(context, thenBy));
  }
  // A search that is cut by relevance knows the place of every result in the ranking, and
  // goes by that.
  return query.effectiveRelevance != null
      ? context.t.skylab_summary_then_by(order: context.t.skylab_adv_then_by_default_ranked)
      : null;
}

/// The relevance setting of [query] on one line, or null for a search the server does not
/// rank, where there is nothing to cut.
String? describeQueryRelevance(BuildContext context, SkylabQuery query) =>
    query.base.isRanked ? describeRelevance(context, query.relevance) : null;

/// The conditions of [query] on one line, for a row in a list.
///
/// A row has room for some thirty characters and cuts the line there. The name
/// of a collection usually says what its search text is about, so the line
/// starts with what the name does not say: the albums it is limited to and the
/// order when one was chosen. The search text and every other condition follow.
String collectionSummary(BuildContext context, SkylabQuery query, {Map<String, String>? albums}) {
  final t = context.t;
  final organisation = query.advanced.organisation;
  // The albums are said in the row's own words ("Album: Holiday"), so their filter lines are left out below.
  final others = query.advanced
      .without(const ActiveFilter(AdvancedFilterKey.albumsAny))
      .without(const ActiveFilter(AdvancedFilterKey.albumsNone));
  final parts = [
    if (organisation.albumsAny.isNotEmpty)
      t.skylab_summary_albums(
        count: organisation.albumsAny.length,
        names: describeAlbumNames(context, organisation.albumsAny, albums: albums),
      ),
    if (organisation.albumsNone.isNotEmpty)
      t.skylab_summary_albums_none(
        count: organisation.albumsNone.length,
        names: describeAlbumNames(context, organisation.albumsNone, albums: albums),
      ),
    if (query.sort != SearchSort.automatic) describeSortBriefly(context, query.sort),
    ?describeSearchText(context, query.base),
    ...describeBaseFilters(context, query.base),
    ...describeCriteria(context, others, albums: albums),
  ];
  return parts.isEmpty ? t.skylab_collection_no_conditions : parts.join(' · ');
}

// ---------------------------------------------------------------------------------------------
// Limits
// ---------------------------------------------------------------------------------------------

/// What a search cannot promise, or what it can. Which of these apply follows
/// from how the search is carried out (see `SkylabSearchExecutor`).
enum SearchLimit {
  /// Smart search ranks everything: there is no line between a match and no match.
  ranked,

  /// A chosen order sorts the best matches looked at so far, not everything.
  rankedOrder,

  /// Smart search with a relevance setting (SL-005): the results end where they stop
  /// fitting the search. Matching is approximate.
  rankedRelevance,

  /// A chosen order puts what qualified in order, and adds nothing.
  rankedRelevanceOrder,

  /// Smart search with "Unrestricted": the server's ranking as far as the limit goes.
  rankedUnrestricted,

  /// Limited to one album: the server searches that album, but only the user's
  /// own assets and the partners' in it.
  rankedOneAlbum,

  /// Limited to several albums: the server ranks everything and the albums are
  /// checked on the device, within a budget.
  rankedSeveralAlbums,

  /// Text recognition or tags: the server answers page by page, within a budget.
  serverPaged,

  /// A chosen order sorts what the server has returned so far, not everything.
  serverPagedOrder,

  /// No fork feature in use (all libraries, no advanced filter, default order):
  /// the request is exactly the official app's, answered by the server.
  serverAsUpstream,

  /// Answered by the device's own database: complete, exact count, offline.
  onDevice,
}

/// The limits of [query], most general first. Empty for a search that asks for nothing.
///
/// [allLibraries] says whether the search covers all libraries (its own fixed
/// choice, or the app's choice of the moment for a search that follows the
/// app): only then can a search without advanced filter and order be left to
/// the server as it is. With [albums] (the app's albums, ID to current name)
/// albums that are not available any more do not count as albums searched.
List<SearchLimit> searchLimitsOf(SkylabQuery query, {required bool allLibraries, Map<String, String>? albums}) {
  if (query.isEmpty) {
    return const [];
  }
  final base = query.base;
  final ordered = query.sort != SearchSort.automatic;
  if (query.effectiveRelevance case final relevance?) {
    // The server limits such a search to the albums itself: nothing to say about them here.
    return [
      relevance.preset == RelevancePreset.unrestricted ? SearchLimit.rankedUnrestricted : SearchLimit.rankedRelevance,
      if (ordered) SearchLimit.rankedRelevanceOrder,
    ];
  }
  if (base.isRanked) {
    final included = query.advanced.organisation.albumsAny.where((album) => !isAlbumUnavailable(album, albums)).length;
    return [
      SearchLimit.ranked,
      if (ordered) SearchLimit.rankedOrder,
      if (included == 1) SearchLimit.rankedOneAlbum,
      if (included > 1) SearchLimit.rankedSeveralAlbums,
    ];
  }
  if (base.needsServer) {
    return [SearchLimit.serverPaged, if (ordered) SearchLimit.serverPagedOrder];
  }
  if (allLibraries && query.advanced.isEmpty && !ordered) {
    return const [SearchLimit.serverAsUpstream];
  }
  return const [SearchLimit.onDevice];
}

String describeSearchLimit(BuildContext context, SearchLimit limit) => switch (limit) {
  SearchLimit.ranked => context.t.skylab_limit_ranked,
  SearchLimit.rankedOrder => context.t.skylab_limit_ranked_order(count: const ScopedSearchLimits().wholeSmartMatches),
  SearchLimit.rankedRelevance => context.t.skylab_limit_ranked_relevance,
  SearchLimit.rankedRelevanceOrder => context.t.skylab_limit_ranked_relevance_order,
  SearchLimit.rankedUnrestricted => context.t.skylab_limit_ranked_unrestricted,
  SearchLimit.rankedOneAlbum => context.t.skylab_limit_ranked_one_album,
  SearchLimit.rankedSeveralAlbums => context.t.skylab_limit_ranked_albums,
  SearchLimit.serverPaged => context.t.skylab_limit_server_paged,
  SearchLimit.serverPagedOrder => context.t.skylab_limit_server_paged_order,
  SearchLimit.serverAsUpstream => context.t.skylab_limit_server_plain,
  SearchLimit.onDevice => context.t.skylab_limit_device,
};

/// The limits of [query] as sentences. See [searchLimitsOf].
List<String> describeSearchLimits(
  BuildContext context,
  SkylabQuery query, {
  required bool allLibraries,
  Map<String, String>? albums,
}) => [
  for (final limit in searchLimitsOf(query, allLibraries: allLibraries, albums: albums))
    describeSearchLimit(context, limit),
];
