// SL-003 – the words the screens use for a smart collection: what it looks
// for, which libraries it covers, how much it found and when.
//
// Text only, so the list, the cards and the collection's own page say the same
// thing in the same way.

import 'package:easy_localization/easy_localization.dart';
import 'package:flutter/widgets.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/extensions/datetime_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/widgets/library_scope_picker.dart';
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

String _day(DateTime instant) => DateFormat.yMMMd(resolvedDateTimeLocale()).format(instant.toLocal());

String _quoted(BuildContext context, String text) => context.t.skylab_collection_quoted(text: text);

/// One line per condition of [query], in the order the search screen has them:
/// the search text and how it is matched, the filters of the search screen, the
/// advanced filters, then the order when it is not the usual one. Empty when
/// the search asks for nothing.
List<String> describeCollectionQuery(BuildContext context, SkylabQuery query) {
  final t = context.t;
  final base = query.base;
  final text = _quoted(context, base.searchText);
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
    ...switch (base.textMode) {
      SearchTextMode.smart => [t.skylab_collection_text_smart(text: text)],
      SearchTextMode.fileName => [t.skylab_collection_text_file_name(text: text)],
      SearchTextMode.description => [t.skylab_collection_text_description(text: text)],
      SearchTextMode.ocr => [t.skylab_collection_text_ocr(text: text)],
      null => const <String>[],
    },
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
    ...describeCriteria(context, query.advanced),
    if (query.sort != SearchSort.automatic) t.skylab_collection_order(order: describeSort(context, query.sort)),
  ];
}

/// The conditions of [query] on one line, for a row in a list.
String collectionSummary(BuildContext context, SkylabQuery query) {
  final lines = describeCollectionQuery(context, query);
  return lines.isEmpty ? context.t.skylab_collection_no_conditions : lines.join(' · ');
}
