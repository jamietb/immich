// SL-003 / SL-004 – the complete, storable definition of a search.
//
// A search is three things: the filters the upstream search screen already
// has ([SearchFilter]: text, people, place, camera, date, type, rating, display),
// the extra conditions of SL-004 ([AdvancedCriteria]) and a sort order. Which
// libraries it covers is kept apart (see library_scope), because a saved search
// may either fix its libraries or follow the app-wide choice.
//
// Since SL-005 a ranked search also says where its results end
// ([RelevanceSettings]), has a second order for results the first one leaves
// equal, and can name assets that are taken out of it by hand.

import 'package:collection/collection.dart';
import 'package:flutter/foundation.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/person.model.dart';
import 'package:immich_mobile/domain/models/tag.model.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/utils/option.dart';

/// What results are ordered by.
enum SortField {
  /// Best match first for a smart search, newest first otherwise.
  automatic,
  taken,
  uploaded,

  /// The file's own modification time: the only "modified" date the app receives.
  modified,
  fileName,
  fileSize,

  /// Pixels: width times height. "Megapixels" is the same order.
  resolution,
  duration,
  rating,
}

/// How results are ordered: a field and a direction.
///
/// The names are what a stored search holds, so a name is never changed or
/// reused. An order that an older build does not know makes that build refuse
/// the saved search rather than show it in another order.
///
/// Whatever the field, an asset that has no value for it (no rating, no known
/// size, a photo when ordering by duration) comes after all assets that have
/// one, in both directions, and equal assets go newest first and then by ID,
/// so that the order is total and pages never overlap.
enum SearchSort {
  automatic(SortField.automatic, true),
  takenNewest(SortField.taken, true),
  takenOldest(SortField.taken, false),
  uploadedNewest(SortField.uploaded, true),
  uploadedOldest(SortField.uploaded, false),
  modifiedNewest(SortField.modified, true),
  modifiedOldest(SortField.modified, false),

  /// A to Z.
  fileName(SortField.fileName, false),

  /// Z to A.
  fileNameDescending(SortField.fileName, true),
  fileSizeLargest(SortField.fileSize, true),
  fileSizeSmallest(SortField.fileSize, false),
  resolutionHighest(SortField.resolution, true),
  resolutionLowest(SortField.resolution, false),
  durationLongest(SortField.duration, true),
  durationShortest(SortField.duration, false),
  ratingHighest(SortField.rating, true),
  ratingLowest(SortField.rating, false);

  const SearchSort(this.field, this.descending);

  final SortField field;

  /// Largest, latest or last in the alphabet first.
  final bool descending;

  /// The order by [field] in the given direction.
  static SearchSort of(SortField field, {required bool descending}) => values.firstWhere(
    (sort) => sort.field == field && (field == SortField.automatic || sort.descending == descending),
  );

  /// The direction a field starts with when it is chosen: newest, largest,
  /// longest and best first, names from A to Z.
  static SearchSort startingWith(SortField field) => of(field, descending: field != SortField.fileName);

  /// The same field the other way round. [automatic] has only one direction.
  SearchSort get reversed => of(field, descending: !descending);
}

/// How the search text is matched. Mirrors the choice in the search screen's menu.
enum SearchTextMode {
  /// Smart search: the server ranks every asset by how well it fits the text.
  smart,
  fileName,
  description,

  /// Text recognised inside the picture.
  ocr,
}

/// A [SearchFilter] with nothing set.
SearchFilter emptySearchFilter() => const SearchFilter(
  people: {},
  location: SearchLocationFilter(),
  camera: SearchCameraFilter(),
  date: SearchDateFilter(),
  rating: SearchRatingFilter(),
  display: SearchDisplayFilters(isNotInAlbum: false, isArchive: false, isFavorite: false),
  mediaType: AssetType.other,
);

bool _hasText(String? value) => value != null && value.isNotEmpty;

extension SkylabSearchFilter on SearchFilter {
  /// The text mode in use, or null when the search has no text.
  SearchTextMode? get textMode {
    if (_hasText(context)) {
      return SearchTextMode.smart;
    }
    if (_hasText(filename)) {
      return SearchTextMode.fileName;
    }
    if (_hasText(description)) {
      return SearchTextMode.description;
    }
    if (_hasText(ocr)) {
      return SearchTextMode.ocr;
    }
    return null;
  }

  String get searchText => switch (textMode) {
    SearchTextMode.smart => context!,
    SearchTextMode.fileName => filename!,
    SearchTextMode.description => description!,
    SearchTextMode.ocr => ocr!,
    null => '',
  };

  /// Whether the server ranks the results (smart text search, or "similar photos").
  bool get isRanked => _hasText(context) || _hasText(assetId);

  /// Whether only the server can answer this filter: ranking, text recognition and
  /// tags are not part of what the app keeps on the device.
  bool get needsServer => isRanked || _hasText(ocr) || (tags?.isNotEmpty ?? false);
}

/// The longest text a stored search keeps. Longer text is cut when it is written,
/// so that what is written can always be read back.
const _maxText = 2000;

String _clip(String text) => text.length > _maxText ? text.substring(0, _maxText) : text;

String? _optionalText(Object? value, {required void Function() invalid}) {
  if (value == null) {
    return null;
  }
  if (value is! String || value.length > _maxText) {
    invalid();
    return null;
  }
  return value.isEmpty ? null : value;
}

DateTime? _optionalInstant(Object? value, {required void Function() invalid}) {
  if (value == null) {
    return null;
  }
  final parsed = value is String ? DateTime.tryParse(value) : null;
  if (parsed == null) {
    invalid();
  }
  return parsed;
}

/// Writes the upstream filter as plain JSON. Nothing that identifies the account
/// or the server is included: only the conditions themselves.
Map<String, Object?> searchFilterToJson(SearchFilter filter) => {
  if (_hasText(filter.context)) 'context': _clip(filter.context!),
  if (_hasText(filter.filename)) 'filename': _clip(filter.filename!),
  if (_hasText(filter.description)) 'description': _clip(filter.description!),
  if (_hasText(filter.ocr)) 'ocr': _clip(filter.ocr!),
  if (_hasText(filter.language)) 'language': _clip(filter.language!),
  if (_hasText(filter.assetId)) 'assetId': _clip(filter.assetId!),
  if (filter.tags?.isNotEmpty ?? false)
    'tags': [
      for (final tag in filter.tags!.sortedBy((tag) => tag.id)) {'id': tag.id, 'value': tag.value},
    ],
  if (filter.people.isNotEmpty)
    'people': [
      for (final person in filter.people.sortedBy((person) => person.id)) {'id': person.id, 'name': person.name},
    ],
  if (filter.location.country != null) 'country': _clip(filter.location.country!),
  if (filter.location.state != null) 'state': _clip(filter.location.state!),
  if (filter.location.city != null) 'city': _clip(filter.location.city!),
  if (filter.camera.make != null) 'make': _clip(filter.camera.make!),
  if (filter.camera.model != null) 'model': _clip(filter.camera.model!),
  if (filter.date.takenAfter != null) 'takenAfter': filter.date.takenAfter!.toUtc().toIso8601String(),
  if (filter.date.takenBefore != null) 'takenBefore': filter.date.takenBefore!.toUtc().toIso8601String(),
  if (filter.rating.rating case Some(:final value)) 'rating': value ?? 'unrated',
  if (filter.display.isNotInAlbum) 'isNotInAlbum': true,
  if (filter.display.isArchive) 'isArchive': true,
  if (filter.display.isFavorite) 'isFavorite': true,
  if (filter.mediaType != AssetType.other) 'mediaType': filter.mediaType.name,
};

/// Reads a filter written by [searchFilterToJson]. Null when anything is invalid.
SearchFilter? searchFilterFromJson(Object? json) {
  if (json == null) {
    return emptySearchFilter();
  }
  const known = {
    'context', 'filename', 'description', 'ocr', 'language', 'assetId', 'tags', 'people', 'country', 'state', 'city',
    'make', 'model', 'takenAfter', 'takenBefore', 'rating', 'isNotInAlbum', 'isArchive', 'isFavorite', 'mediaType', //
  };
  // A condition this version does not know is refused, not dropped: the search would be wider.
  if (json is! Map || !json.keys.every(known.contains)) {
    return null;
  }
  var valid = true;
  void invalid() => valid = false;

  final people = <Person>{};
  final rawPeople = json['people'] ?? const <Object?>[];
  final tags = <Tag>{};
  final rawTags = json['tags'] ?? const <Object?>[];
  if (rawPeople is! List || rawTags is! List || rawPeople.length > 200 || rawTags.length > 200) {
    return null;
  }
  for (final raw in rawPeople) {
    if (raw is! Map ||
        !raw.keys.every(const {'id', 'name'}.contains) ||
        raw['id'] is! String ||
        (raw['id'] as String).isEmpty ||
        raw['name'] is! String) {
      return null;
    }
    people.add(Person(id: raw['id'] as String, name: raw['name'] as String));
  }
  for (final raw in rawTags) {
    if (raw is! Map ||
        !raw.keys.every(const {'id', 'value'}.contains) ||
        raw['id'] is! String ||
        (raw['id'] as String).isEmpty ||
        raw['value'] is! String) {
      return null;
    }
    tags.add(Tag(id: raw['id'] as String, value: raw['value'] as String));
  }

  final Option<int?> rating;
  switch (json['rating']) {
    case null:
      rating = const Option.none();
    case 'unrated':
      rating = const Option.some(null);
    case final int stars when stars >= 1 && stars <= 5:
      rating = Option.some(stars);
    default:
      return null;
  }

  final mediaType = json['mediaType'] == null
      ? AssetType.other
      : AssetType.values.firstWhereOrNull((type) => type.name == json['mediaType']);
  bool flag(String key) {
    final value = json[key];
    if (value != null && value is! bool) {
      invalid();
    }
    return value == true;
  }

  final filter = SearchFilter(
    context: _optionalText(json['context'], invalid: invalid),
    filename: _optionalText(json['filename'], invalid: invalid),
    description: _optionalText(json['description'], invalid: invalid),
    ocr: _optionalText(json['ocr'], invalid: invalid),
    language: _optionalText(json['language'], invalid: invalid),
    assetId: _optionalText(json['assetId'], invalid: invalid),
    tags: tags.isEmpty ? null : tags,
    people: people,
    location: SearchLocationFilter(
      country: _optionalText(json['country'], invalid: invalid),
      state: _optionalText(json['state'], invalid: invalid),
      city: _optionalText(json['city'], invalid: invalid),
    ),
    camera: SearchCameraFilter(
      make: _optionalText(json['make'], invalid: invalid),
      model: _optionalText(json['model'], invalid: invalid),
    ),
    date: SearchDateFilter(
      takenAfter: _optionalInstant(json['takenAfter'], invalid: invalid),
      takenBefore: _optionalInstant(json['takenBefore'], invalid: invalid),
    ),
    rating: SearchRatingFilter(rating: rating),
    display: SearchDisplayFilters(
      isNotInAlbum: flag('isNotInAlbum'),
      isArchive: flag('isArchive'),
      isFavorite: flag('isFavorite'),
    ),
    mediaType: mediaType ?? AssetType.other,
  );
  return valid && mediaType != null ? filter : null;
}

/// The most assets a search can name as taken out of it by hand.
const maxExcludedAssets = 500;

/// Everything that defines what a search finds and in which order.
@immutable
class SkylabQuery {
  final SearchFilter base;
  final AdvancedCriteria advanced;
  final SearchSort sort;

  /// The order among results that [sort] leaves equal. Null is the usual one: best match
  /// first for a ranked search, newest first otherwise. Never [SearchSort.automatic] with
  /// the same meaning written out, and never the field of [sort].
  final SearchSort? thenBy;

  /// Where the results of a ranked search end. Null: nowhere, which is how every search
  /// worked before SL-005 and how the ones saved then still do. It says nothing for a
  /// search the server does not rank.
  final RelevanceSettings? relevance;

  /// Assets taken out of the results by hand. They stay in the library.
  final Set<String> excluded;

  const SkylabQuery({
    required this.base,
    this.advanced = AdvancedCriteria.none,
    this.sort = SearchSort.automatic,
    this.thenBy,
    this.relevance,
    this.excluded = const {},
  });

  SkylabQuery.empty() : this(base: emptySearchFilter());

  /// True when nothing at all is asked for: such a search is not run.
  bool get isEmpty => base.isEmpty && advanced.isEmpty;

  /// The order results really come in.
  SearchSort get effectiveSort => sort != SearchSort.automatic
      ? sort
      : base.isRanked
      ? SearchSort.automatic
      : SearchSort.takenNewest;

  /// The relevance settings in force: none for a search the server does not rank.
  RelevanceSettings? get effectiveRelevance => base.isRanked ? relevance : null;

  /// [thenBy], [relevance] and [excluded] are replaced by what the given functions return,
  /// so that they can also be taken away.
  SkylabQuery copyWith({
    SearchFilter? base,
    AdvancedCriteria? advanced,
    SearchSort? sort,
    SearchSort? Function()? thenBy,
    RelevanceSettings? Function()? relevance,
    Set<String>? excluded,
  }) => SkylabQuery(
    base: base ?? this.base,
    advanced: advanced ?? this.advanced,
    sort: sort ?? this.sort,
    thenBy: thenBy == null ? this.thenBy : thenBy(),
    relevance: relevance == null ? this.relevance : relevance(),
    excluded: excluded ?? this.excluded,
  );

  /// The second order as it is stored: nothing when it says what would happen anyway.
  SearchSort? get _storedThenBy =>
      thenBy == null || thenBy!.field == sort.field || sort == SearchSort.automatic ? null : thenBy;

  Map<String, Object?> toJson() => {
    'base': searchFilterToJson(base),
    if (!advanced.isEmpty) 'advanced': advanced.toJson(),
    if (sort != SearchSort.automatic) 'sort': sort.name,
    if (_storedThenBy != null) 'thenBy': _storedThenBy!.name,
    if (effectiveRelevance != null) 'relevance': effectiveRelevance!.toJson(),
    if (excluded.isNotEmpty) 'excluded': excluded.toList()..sort(),
  };

  /// This search as it reads back from storage. Saving goes through this form,
  /// so that a stored search equals itself after a restart (empty texts, an
  /// empty tag set and a person's dates are not part of what is stored).
  SkylabQuery get canonical => fromJson(toJson()) ?? this;

  static SkylabQuery? fromJson(Object? json) {
    const known = {'base', 'advanced', 'sort', 'thenBy', 'relevance', 'excluded'};
    // A part this version does not know is refused, not dropped: the search would be another one.
    if (json is! Map || !json.keys.every(known.contains)) {
      return null;
    }
    final base = searchFilterFromJson(json['base']);
    final advanced = AdvancedCriteria.fromJson(json['advanced']);
    SearchSort? sortNamed(Object? name) => SearchSort.values.firstWhereOrNull((value) => value.name == name);
    final sort = json['sort'] == null ? SearchSort.automatic : sortNamed(json['sort']);
    final thenBy = json['thenBy'] == null ? null : sortNamed(json['thenBy']);
    final relevance = json['relevance'] == null ? null : RelevanceSettings.fromJson(json['relevance']);
    final rawExcluded = json['excluded'] ?? const <Object?>[];
    if (base == null ||
        advanced == null ||
        sort == null ||
        (json['thenBy'] != null && thenBy == null) ||
        (json['relevance'] != null && relevance == null) ||
        rawExcluded is! List ||
        rawExcluded.length > maxExcludedAssets ||
        !rawExcluded.every((id) => id is String && id.isNotEmpty && id.length <= 64)) {
      return null;
    }
    return SkylabQuery(
      base: base,
      advanced: advanced,
      sort: sort,
      thenBy: thenBy,
      relevance: relevance,
      excluded: rawExcluded.cast<String>().toSet(),
    );
  }

  @override
  bool operator ==(Object other) =>
      other is SkylabQuery &&
      other.base == base &&
      other.advanced == advanced &&
      other.sort == sort &&
      other.thenBy == thenBy &&
      other.relevance == relevance &&
      const SetEquality<String>().equals(other.excluded, excluded);

  @override
  int get hashCode => Object.hash(base, advanced, sort, thenBy, relevance, const SetEquality<String>().hash(excluded));
}
