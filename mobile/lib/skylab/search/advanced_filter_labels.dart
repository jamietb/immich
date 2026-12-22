// SL-004 – Advanced Search Filters: the words for a set of criteria.
//
// Text only. The filter sheet, the row of active-filter chips and the smart
// collections all describe a condition with the same sentence, so it is written
// once here. Nothing in this file knows about the sheet's widgets.

import 'package:collection/collection.dart';
import 'package:easy_localization/easy_localization.dart';
import 'package:flutter/widgets.dart';
import 'package:immich_mobile/extensions/datetime_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/date_criterion.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

/// The server version the "not available" notes were checked against. It is
/// named in those notes on purpose: they are findings about that version, so
/// they have to be checked again (not just renumbered) when the baseline in
/// `skylab/upstream/baseline.env` moves. Checked for v4.0.1 on 22 December 2026:
/// what the server syncs to the app and what its searches accept is field for
/// field what v3.4.2 had (a smart search gained a `cursor`, nothing else).
const advancedFiltersServerVersion = '4.0.1';

/// File sizes are typed and shown in the units the rest of the app uses (1 MB = 1024 × 1024 bytes).
const bytesPerMegabyte = 1024 * 1024;

/// How many names a description lists before it says "+2".
const _namesShown = 3;

// ---------------------------------------------------------------------------------------------
// Aspect ratio presets
// ---------------------------------------------------------------------------------------------

/// A named aspect ratio. Pictures are rarely cut to the exact ratio (4032 × 3024
/// is, 4000 × 2252 is not quite 16:9), so a preset stands for a narrow range
/// around it.
@immutable
class AspectRatioPreset {
  final int width;
  final int height;

  const AspectRatioPreset(this.width, this.height);

  /// How far either side of the exact ratio still counts. Narrow enough that no two presets overlap.
  static const tolerance = 0.02;

  /// Landscape first, then the portrait counterparts.
  static const all = [
    AspectRatioPreset(1, 1),
    AspectRatioPreset(4, 3),
    AspectRatioPreset(3, 2),
    AspectRatioPreset(16, 9),
    AspectRatioPreset(3, 4),
    AspectRatioPreset(2, 3),
    AspectRatioPreset(9, 16),
  ];

  double get ratio => width / height;

  /// Rounded to four decimals so that the stored criteria stay readable.
  NumRange get range => NumRange(min: _round4(ratio * (1 - tolerance)), max: _round4(ratio * (1 + tolerance)));

  String get label => '$width:$height';

  /// The preset [range] was made from, if any.
  static AspectRatioPreset? matching(NumRange range) => all.firstWhereOrNull((preset) => preset.range == range);

  @override
  bool operator ==(Object other) => other is AspectRatioPreset && other.width == width && other.height == height;

  @override
  int get hashCode => Object.hash(width, height);
}

double _round4(double value) => (value * 10000).round() / 10000;

// ---------------------------------------------------------------------------------------------
// Numbers
// ---------------------------------------------------------------------------------------------

/// A number as the sheet shows and accepts it: no exponent, no trailing zeros,
/// at most [decimals] decimals.
String formatFilterNumber(double value, {int decimals = 4}) {
  if (value == value.roundToDouble() && value.abs() < 1e15) {
    return value.round().toString();
  }
  final text = value.toStringAsFixed(decimals);
  if (!text.contains('.')) {
    return text;
  }
  final trimmed = text.replaceFirst(RegExp(r'0+$'), '');
  return trimmed.endsWith('.') ? trimmed.substring(0, trimmed.length - 1) : trimmed;
}

/// An exposure time the way cameras show it: "1/250" for that fraction of a second, otherwise seconds.
String formatExposureTime(double seconds) {
  if (seconds > 0 && seconds < 1) {
    final denominator = (1 / seconds).round();
    if (denominator > 1 && (1 / denominator - seconds).abs() <= seconds * 1e-6) {
      return '1/$denominator';
    }
  }
  return formatFilterNumber(seconds);
}

String _short(double value) => formatFilterNumber(value, decimals: 2);

String _fileSize(BuildContext context, double bytes) {
  final megabytes = bytes / bytesPerMegabyte;
  return megabytes >= 1024
      ? context.t.skylab_adv_value_gb(value: _short(megabytes / 1024))
      : context.t.skylab_adv_value_mb(value: _short(megabytes));
}

String _duration(BuildContext context, double seconds) {
  // Whole seconds read best as "1 min 30 s"; anything finer stays in seconds.
  if (seconds < 60 || seconds != seconds.roundToDouble()) {
    return context.t.skylab_adv_value_seconds(value: _short(seconds));
  }
  final whole = seconds.round();
  final hours = whole ~/ 3600;
  final minutes = (whole % 3600) ~/ 60;
  final rest = whole % 60;
  return [
    if (hours > 0) context.t.skylab_adv_value_hours(value: hours),
    if (minutes > 0) context.t.skylab_adv_value_minutes(value: minutes),
    if (rest > 0) context.t.skylab_adv_value_seconds(value: rest),
  ].join(' ');
}

/// "100–800", "at least 100" or "at most 800", with [unit] wrapped around the numbers.
String _range(
  BuildContext context,
  NumRange range, {
  String Function(String value)? unit,
  String Function(double value) number = _short,
}) {
  final withUnit = unit ?? (String value) => value;
  final min = range.min;
  final max = range.max;
  if (min != null && max != null) {
    return min == max
        ? withUnit(number(min))
        : withUnit(context.t.skylab_adv_range_between(from: number(min), to: number(max)));
  }
  if (min != null) {
    return context.t.skylab_adv_range_at_least(value: withUnit(number(min)));
  }
  return max == null ? '' : context.t.skylab_adv_range_at_most(value: withUnit(number(max)));
}

// ---------------------------------------------------------------------------------------------
// Names of single values
// ---------------------------------------------------------------------------------------------

String describeDateField(BuildContext context, DateField field) => switch (field) {
  DateField.taken => context.t.skylab_adv_date_field_taken,
  DateField.uploaded => context.t.skylab_adv_date_field_uploaded,
  DateField.modified => context.t.skylab_adv_date_field_modified,
};

String describeMediaKind(BuildContext context, MediaKind kind) => switch (kind) {
  MediaKind.photo => context.t.skylab_adv_kind_photo,
  MediaKind.video => context.t.skylab_adv_kind_video,
  MediaKind.other => context.t.skylab_adv_kind_other,
};

String describeFileFormat(BuildContext context, FileFormat format) => switch (format) {
  FileFormat.jpeg => context.t.skylab_adv_format_jpeg,
  FileFormat.heic => context.t.skylab_adv_format_heic,
  FileFormat.png => context.t.skylab_adv_format_png,
  FileFormat.gif => context.t.skylab_adv_format_gif,
  FileFormat.webp => context.t.skylab_adv_format_webp,
  FileFormat.avif => context.t.skylab_adv_format_avif,
  FileFormat.tiff => context.t.skylab_adv_format_tiff,
  FileFormat.raw => context.t.skylab_adv_format_raw,
  FileFormat.mov => context.t.skylab_adv_format_mov,
  FileFormat.mp4 => context.t.skylab_adv_format_mp4,
  FileFormat.otherVideo => context.t.skylab_adv_format_other_video,
};

String describeOrientation(BuildContext context, PictureOrientation orientation) => switch (orientation) {
  PictureOrientation.portrait => context.t.skylab_adv_orientation_portrait,
  PictureOrientation.landscape => context.t.skylab_adv_orientation_landscape,
  PictureOrientation.square => context.t.skylab_adv_orientation_square,
};

String describeFacePresence(BuildContext context, FacePresence faces) => switch (faces) {
  FacePresence.recognised => context.t.skylab_adv_faces_recognised,
  FacePresence.unnamed => context.t.skylab_adv_faces_unnamed,
  FacePresence.none => context.t.skylab_adv_faces_none,
};

/// The name of a person or album, or "No name": people the server found but nobody named have none.
String describeRef(BuildContext context, NamedRef ref) =>
    ref.name.trim().isEmpty ? context.t.skylab_adv_no_name : ref.name;

/// A file extension as people write it.
String describeExtension(String extension) => '.$extension';

String _names(BuildContext context, Iterable<String> names, {bool sorted = true}) {
  final list = names.toList();
  if (sorted) {
    // Sets and stored references have no order worth showing.
    list.sort((a, b) => a.toLowerCase().compareTo(b.toLowerCase()));
  }
  if (list.length <= _namesShown) {
    return list.join(', ');
  }
  return context.t.skylab_adv_list_more(names: list.take(_namesShown).join(', '), count: list.length - _namesShown);
}

String _refs(BuildContext context, List<NamedRef> refs) =>
    _names(context, refs.map((ref) => describeRef(context, ref)));

// ---------------------------------------------------------------------------------------------
// Albums
// ---------------------------------------------------------------------------------------------
//
// A condition stores an album's ID and the name it had when it was chosen. The
// app's own album list ([albums] below: album ID to current name) says what the
// album is called today, and whether it still exists for this account. While
// that list is not known (null: still loading) the stored name is shown as it
// is, without any mark: "not available" is only said when it is known.

/// Whether [album] is known to be gone: deleted, or no longer shared with this account.
bool isAlbumUnavailable(NamedRef album, Map<String, String>? albums) => albums != null && !albums.containsKey(album.id);

/// The name of [album] today, or the name it was saved with and "(not available)" when it is gone.
String describeAlbum(BuildContext context, NamedRef album, {Map<String, String>? albums}) {
  if (albums == null) {
    return describeRef(context, album);
  }
  final current = albums[album.id];
  if (current == null) {
    return context.t.skylab_adv_album_unavailable(name: describeRef(context, album));
  }
  return current.trim().isEmpty ? context.t.skylab_adv_no_name : current;
}

/// [refs] as the screens list them: the ones that are gone first, so that the
/// mark is never hidden behind "+2", then by name.
List<NamedRef> albumsInDisplayOrder(BuildContext context, List<NamedRef> refs, {Map<String, String>? albums}) {
  String name(NamedRef ref) => describeAlbum(context, ref, albums: albums).toLowerCase();
  return [...refs]..sort((a, b) {
    final aGone = isAlbumUnavailable(a, albums);
    final bGone = isAlbumUnavailable(b, albums);
    return aGone == bGone ? name(a).compareTo(name(b)) : (aGone ? -1 : 1);
  });
}

/// The names of [refs] on one line, cut short after a few: "Family, Holiday 2024, Zoo +2".
String describeAlbumNames(BuildContext context, List<NamedRef> refs, {Map<String, String>? albums}) => _names(
  context,
  albumsInDisplayOrder(context, refs, albums: albums).map((ref) => describeAlbum(context, ref, albums: albums)),
  sorted: false,
);

/// The albums [organisation] names, to include or to exclude, whose ID is in
/// [unavailableIds], under the names they were saved with.
List<NamedRef> unavailableAlbumsOf(OrganisationCriteria organisation, Set<String> unavailableIds) => [
  for (final album in {...organisation.albumsAny, ...organisation.albumsNone})
    if (unavailableIds.contains(album.id)) album,
];

/// Whether the search is limited to albums and every one of them is gone. Such
/// a search finds nothing, and nothing is searched in the albums' place.
bool everyIncludedAlbumIsUnavailable(OrganisationCriteria organisation, Set<String> unavailableIds) =>
    organisation.albumsAny.isNotEmpty && organisation.albumsAny.every((album) => unavailableIds.contains(album.id));

/// The stored names of [albums], for a message about them.
String albumNamesForMessage(BuildContext context, Iterable<NamedRef> albums) =>
    (albums.map((album) => describeRef(context, album)).toList()
          ..sort((a, b) => a.toLowerCase().compareTo(b.toLowerCase())))
        .join(', ');

// ---------------------------------------------------------------------------------------------
// Dates
// ---------------------------------------------------------------------------------------------

String _day(DateTime day) {
  final locale = resolvedDateTimeLocale();
  // The fork writes British English: "1 Jun 2024", where intl's English is "Jun 1, 2024".
  final format = locale.startsWith('en') ? DateFormat('d MMM y', locale) : DateFormat.yMMMd(locale);
  return format.format(day);
}

String _monthName(int month) => DateFormat('LLLL', resolvedDateTimeLocale()).format(DateTime.utc(2000, month));

String _presetPhrase(BuildContext context, RelativeDatePreset preset) => switch (preset) {
  RelativeDatePreset.today => context.t.skylab_adv_date_preset_today,
  RelativeDatePreset.yesterday => context.t.skylab_adv_date_preset_yesterday,
  RelativeDatePreset.last7Days => context.t.skylab_adv_date_preset_last_7_days,
  RelativeDatePreset.last30Days => context.t.skylab_adv_date_preset_last_30_days,
  RelativeDatePreset.last90Days => context.t.skylab_adv_date_preset_last_90_days,
  RelativeDatePreset.last12Months => context.t.skylab_adv_date_preset_last_12_months,
  RelativeDatePreset.thisMonth => context.t.skylab_adv_date_preset_this_month,
  RelativeDatePreset.lastMonth => context.t.skylab_adv_date_preset_last_month,
  RelativeDatePreset.thisYear => context.t.skylab_adv_date_preset_this_year,
  RelativeDatePreset.lastYear => context.t.skylab_adv_date_preset_last_year,
};

/// The criterion as it reads in the middle of a sentence ("last 30 days"). The
/// translations hold this form because a first letter can always be raised for
/// the start of a sentence, while lowering one is wrong for month names.
String _datePhrase(BuildContext context, DateCriterion criterion) {
  switch (criterion) {
    case PresetDate(:final preset):
      return _presetPhrase(context, preset);
    case RollingDate(:final amount, :final unit):
      return switch (unit) {
        RollingUnit.days => context.t.skylab_adv_date_rolling_days(count: amount),
        RollingUnit.weeks => context.t.skylab_adv_date_rolling_weeks(count: amount),
        RollingUnit.months => context.t.skylab_adv_date_rolling_months(count: amount),
        RollingUnit.years => context.t.skylab_adv_date_rolling_years(count: amount),
      };
    case FixedDates(:final start, :final end):
      if (start != null && end != null) {
        return start == end ? _day(start) : context.t.skylab_adv_date_between(from: _day(start), to: _day(end));
      }
      if (start != null) {
        return context.t.skylab_adv_date_from(date: _day(start));
      }
      return end == null ? '' : context.t.skylab_adv_date_until(date: _day(end));
    case OnThisDay():
      return context.t.skylab_adv_date_on_this_day;
    case CalendarDates(:final years, :final months):
      final monthNames = (months.toList()..sort()).map(_monthName).join(', ');
      final yearNumbers = (years.toList()..sort()).join(', ');
      if (months.isEmpty) {
        return yearNumbers;
      }
      return years.isEmpty
          ? context.t.skylab_adv_date_calendar_any_year(months: monthNames)
          : context.t.skylab_adv_date_calendar_months_years(months: monthNames, years: yearNumbers);
  }
}

String _sentenceStart(String text) => toBeginningOfSentenceCase(text, resolvedDateTimeLocale());

/// A named period as a label of its own: "Last 30 days".
String describeDatePreset(BuildContext context, RelativeDatePreset preset) =>
    _sentenceStart(_presetPhrase(context, preset));

/// "Last 30 days", "1 Jun 2024 – 30 Jun 2024", "On this day in earlier years", "December 2022, 2023".
String describeDateCriterion(BuildContext context, DateCriterion criterion) =>
    _sentenceStart(_datePhrase(context, criterion));

/// "Taken: last 30 days".
String describeDateFilter(BuildContext context, DateFilter filter) => context.t.skylab_adv_desc_date(
  field: describeDateField(context, filter.field),
  date: _datePhrase(context, filter.criterion),
);

// ---------------------------------------------------------------------------------------------
// Order
// ---------------------------------------------------------------------------------------------

String describeSort(BuildContext context, SearchSort sort) => switch (sort) {
  SearchSort.automatic => context.t.skylab_adv_sort_automatic,
  SearchSort.takenNewest => context.t.skylab_adv_sort_taken_newest,
  SearchSort.takenOldest => context.t.skylab_adv_sort_taken_oldest,
  SearchSort.uploadedNewest => context.t.skylab_adv_sort_uploaded_newest,
  SearchSort.uploadedOldest => context.t.skylab_adv_sort_uploaded_oldest,
  SearchSort.modifiedNewest => context.t.skylab_adv_sort_modified_newest,
  SearchSort.modifiedOldest => context.t.skylab_adv_sort_modified_oldest,
  SearchSort.fileName => context.t.skylab_adv_sort_file_name,
  SearchSort.fileNameDescending => context.t.skylab_adv_sort_file_name_desc,
  SearchSort.fileSizeLargest => context.t.skylab_adv_sort_file_size_largest,
  SearchSort.fileSizeSmallest => context.t.skylab_adv_sort_file_size_smallest,
  SearchSort.resolutionHighest => context.t.skylab_adv_sort_resolution_highest,
  SearchSort.resolutionLowest => context.t.skylab_adv_sort_resolution_lowest,
  SearchSort.durationLongest => context.t.skylab_adv_sort_duration_longest,
  SearchSort.durationShortest => context.t.skylab_adv_sort_duration_shortest,
  SearchSort.ratingHighest => context.t.skylab_adv_sort_rating_highest,
  SearchSort.ratingLowest => context.t.skylab_adv_sort_rating_lowest,
};

/// What results are ordered by, on its own: "Date taken", "File size".
String describeSortField(BuildContext context, SortField field) => switch (field) {
  SortField.automatic => context.t.skylab_adv_sort_field_automatic,
  SortField.taken => context.t.skylab_adv_sort_field_taken,
  SortField.uploaded => context.t.skylab_adv_sort_field_uploaded,
  SortField.modified => context.t.skylab_adv_sort_field_modified,
  SortField.fileName => context.t.skylab_adv_sort_field_file_name,
  SortField.fileSize => context.t.skylab_adv_sort_field_file_size,
  SortField.resolution => context.t.skylab_adv_sort_field_resolution,
  SortField.duration => context.t.skylab_adv_sort_field_duration,
  SortField.rating => context.t.skylab_adv_sort_field_rating,
};

/// What a direction of [field] is called: "Newest first" for a date, "A to Z"
/// for a name, "Largest first" for a size. Empty for the default order, which
/// has no direction to choose.
String describeSortDirection(BuildContext context, SortField field, {required bool descending}) => switch (field) {
  SortField.automatic => '',
  SortField.taken ||
  SortField.uploaded ||
  SortField.modified => descending ? context.t.skylab_adv_sort_dir_newest : context.t.skylab_adv_sort_dir_oldest,
  SortField.fileName => descending ? context.t.skylab_adv_sort_dir_z_to_a : context.t.skylab_adv_sort_dir_a_to_z,
  SortField.fileSize => descending ? context.t.skylab_adv_sort_dir_largest : context.t.skylab_adv_sort_dir_smallest,
  SortField.resolution ||
  SortField.rating => descending ? context.t.skylab_adv_sort_dir_highest : context.t.skylab_adv_sort_dir_lowest,
  SortField.duration => descending ? context.t.skylab_adv_sort_dir_longest : context.t.skylab_adv_sort_dir_shortest,
};

/// An order in as few words as say which one it is, for a line that has little
/// room: "Longest first", "A to Z", "Oldest first"; "Rating, highest first"
/// where the direction alone could be another field's.
String describeSortBriefly(BuildContext context, SearchSort sort) => switch (sort.field) {
  SortField.taken ||
  SortField.fileName ||
  SortField.fileSize ||
  SortField.duration => describeSortDirection(context, sort.field, descending: sort.descending),
  _ => describeSort(context, sort),
};

// ---------------------------------------------------------------------------------------------
// Whole conditions
// ---------------------------------------------------------------------------------------------

String _yesNo(bool? value, {required String yes, required String no}) => value == null
    ? ''
    : value
    ? yes
    : no;

String _fileSizeRange(BuildContext context, NumRange range) {
  final min = range.min;
  final max = range.max;
  if (min != null && max != null) {
    // One unit for both ends where that is possible: "100–500 MB" rather than "100 MB–500 MB".
    const gigabytes = bytesPerMegabyte * 1024;
    final String text;
    if (min == max) {
      text = _fileSize(context, min);
    } else if (max < gigabytes) {
      text = context.t.skylab_adv_value_mb(
        value: context.t.skylab_adv_range_between(
          from: _short(min / bytesPerMegabyte),
          to: _short(max / bytesPerMegabyte),
        ),
      );
    } else if (min >= gigabytes) {
      text = context.t.skylab_adv_value_gb(
        value: context.t.skylab_adv_range_between(from: _short(min / gigabytes), to: _short(max / gigabytes)),
      );
    } else {
      text = context.t.skylab_adv_range_between(from: _fileSize(context, min), to: _fileSize(context, max));
    }
    return context.t.skylab_adv_desc_size_between(range: text);
  }
  if (min != null) {
    return context.t.skylab_adv_desc_size_min(value: _fileSize(context, min));
  }
  return max == null ? '' : context.t.skylab_adv_desc_size_max(value: _fileSize(context, max));
}

String _durationRange(BuildContext context, NumRange range) {
  final min = range.min;
  final max = range.max;
  if (min != null && max != null) {
    return context.t.skylab_adv_desc_duration_between(
      range: min == max
          ? _duration(context, min)
          : context.t.skylab_adv_range_between(from: _duration(context, min), to: _duration(context, max)),
    );
  }
  if (min != null) {
    return context.t.skylab_adv_desc_duration_min(value: _duration(context, min));
  }
  return max == null ? '' : context.t.skylab_adv_desc_duration_max(value: _duration(context, max));
}

String _exposureRange(BuildContext context, NumRange range) {
  final min = range.min;
  final max = range.max;
  String seconds(String value) => context.t.skylab_adv_value_seconds(value: value);
  // "At least 1/250 s" could be read either way round, so an open range says which way it runs.
  final String text;
  if (min != null && max != null) {
    text = _range(context, range, unit: seconds, number: formatExposureTime);
  } else if (min != null) {
    text = context.t.skylab_adv_range_or_slower(value: seconds(formatExposureTime(min)));
  } else if (max != null) {
    text = context.t.skylab_adv_range_or_faster(value: seconds(formatExposureTime(max)));
  } else {
    text = '';
  }
  return context.t.skylab_adv_desc_exposure(range: text);
}

String _ratingRange(BuildContext context, NumRange range) {
  // Ratings are whole stars, so "at least 3.5" and "at least 4" find the same items.
  final min = range.min?.ceil();
  final max = range.max?.floor();
  if (min != null && max != null) {
    return min == max
        ? context.t.skylab_adv_desc_rating_exact(count: min)
        : context.t.skylab_adv_desc_rating_between(from: min, to: max);
  }
  if (min != null) {
    return context.t.skylab_adv_desc_rating_min(count: min);
  }
  return max == null ? '' : context.t.skylab_adv_desc_rating_max(count: max);
}

String _aspectRatioRange(BuildContext context, NumRange range) => context.t.skylab_adv_desc_aspect_ratio(
  range: AspectRatioPreset.matching(range)?.label ?? _range(context, range, number: formatFilterNumber),
);

String _near(BuildContext context, GeoRadius near) => context.t.skylab_adv_desc_near(
  distance: context.t.skylab_adv_value_km(value: _short(near.kilometres)),
  place: near.label.trim().isNotEmpty
      ? near.label
      : '${formatFilterNumber(near.latitude)}, ${formatFilterNumber(near.longitude)}',
);

/// One condition in a few words: "ISO 100–800", "Not in: Holiday 2024",
/// "Taken: last 30 days", "Larger than 500 MB".
///
/// Empty when [filter] is not switched on in [criteria].
///
/// With [albums] (the app's albums, ID to current name) an album is named as
/// it is called today, and one that is gone is marked "(not available)".
String describeActiveFilter(
  BuildContext context,
  AdvancedCriteria criteria,
  ActiveFilter filter, {
  Map<String, String>? albums,
}) {
  final t = context.t;
  final keywords = criteria.keywords;
  final people = criteria.people;
  final location = criteria.location;
  final media = criteria.media;
  final camera = criteria.camera;
  final organisation = criteria.organisation;

  switch (filter.key) {
    case AdvancedFilterKey.includeTerms:
      final terms = _names(context, keywords.include, sorted: false);
      if (keywords.include.length < 2) {
        return keywords.include.isEmpty ? '' : t.skylab_adv_desc_include(terms: terms);
      }
      return keywords.includeMatch == TermMatch.all
          ? t.skylab_adv_desc_include_all(terms: terms)
          : t.skylab_adv_desc_include_any(terms: terms);
    case AdvancedFilterKey.excludeTerms:
      return keywords.exclude.isEmpty
          ? ''
          : t.skylab_adv_desc_exclude(terms: _names(context, keywords.exclude, sorted: false));
    case AdvancedFilterKey.peopleAny:
      return people.any.isEmpty ? '' : t.skylab_adv_desc_people_any(names: _refs(context, people.any));
    case AdvancedFilterKey.peopleNone:
      return people.none.isEmpty ? '' : t.skylab_adv_desc_people_none(names: _refs(context, people.none));
    case AdvancedFilterKey.peopleOnlySelected:
      return people.onlySelected ? t.skylab_adv_people_only_selected : '';
    case AdvancedFilterKey.faces:
      final faces = people.faces;
      return faces == null ? '' : describeFacePresence(context, faces);
    case AdvancedFilterKey.date:
      final date = criteria.dates.elementAtOrNull(filter.index);
      return date == null ? '' : describeDateFilter(context, date);
    case AdvancedFilterKey.countries:
      return location.countries.isEmpty
          ? ''
          : t.skylab_adv_desc_countries(count: location.countries.length, names: _names(context, location.countries));
    case AdvancedFilterKey.states:
      return location.states.isEmpty
          ? ''
          : t.skylab_adv_desc_states(count: location.states.length, names: _names(context, location.states));
    case AdvancedFilterKey.cities:
      return location.cities.isEmpty
          ? ''
          : t.skylab_adv_desc_cities(count: location.cities.length, names: _names(context, location.cities));
    case AdvancedFilterKey.hasGps:
      return _yesNo(location.hasGps, yes: t.skylab_adv_desc_gps_yes, no: t.skylab_adv_desc_gps_no);
    case AdvancedFilterKey.near:
      final near = location.near;
      return near == null ? '' : _near(context, near);
    case AdvancedFilterKey.kinds:
      return media.kinds.isEmpty
          ? ''
          : t.skylab_adv_desc_kinds(
              names: _names(context, [
                for (final kind in MediaKind.values)
                  if (media.kinds.contains(kind)) describeMediaKind(context, kind),
              ], sorted: false),
            );
    case AdvancedFilterKey.livePhoto:
      return _yesNo(media.livePhoto, yes: t.skylab_adv_desc_live_photo_only, no: t.skylab_adv_desc_live_photo_exclude);
    case AdvancedFilterKey.screenshot:
      return _yesNo(media.screenshot, yes: t.skylab_adv_desc_screenshot_only, no: t.skylab_adv_desc_screenshot_exclude);
    case AdvancedFilterKey.edited:
      return _yesNo(media.edited, yes: t.skylab_adv_desc_edited_only, no: t.skylab_adv_desc_edited_exclude);
    case AdvancedFilterKey.formats:
      return media.formats.isEmpty
          ? ''
          : t.skylab_adv_desc_formats(
              names: _names(context, [
                for (final format in FileFormat.values)
                  if (media.formats.contains(format)) describeFileFormat(context, format),
              ], sorted: false),
            );
    case AdvancedFilterKey.extensions:
      return media.extensions.isEmpty
          ? ''
          : t.skylab_adv_desc_extensions(
              count: media.extensions.length,
              names: _names(context, media.extensions.map(describeExtension)),
            );
    case AdvancedFilterKey.fileSize:
      return _fileSizeRange(context, media.fileSize);
    case AdvancedFilterKey.width:
      return media.width.isEmpty
          ? ''
          : t.skylab_adv_desc_width(
              range: _range(context, media.width, unit: (value) => t.skylab_adv_value_px(value: value)),
            );
    case AdvancedFilterKey.height:
      return media.height.isEmpty
          ? ''
          : t.skylab_adv_desc_height(
              range: _range(context, media.height, unit: (value) => t.skylab_adv_value_px(value: value)),
            );
    case AdvancedFilterKey.megapixels:
      return media.megapixels.isEmpty
          ? ''
          : t.skylab_adv_desc_megapixels(
              range: _range(context, media.megapixels, unit: (value) => t.skylab_adv_value_mp(value: value)),
            );
    case AdvancedFilterKey.aspectRatio:
      return media.aspectRatio.isEmpty ? '' : _aspectRatioRange(context, media.aspectRatio);
    case AdvancedFilterKey.orientations:
      return media.orientations.isEmpty
          ? ''
          : t.skylab_adv_desc_orientations(
              names: _names(context, [
                for (final orientation in PictureOrientation.values)
                  if (media.orientations.contains(orientation)) describeOrientation(context, orientation),
              ], sorted: false),
            );
    case AdvancedFilterKey.duration:
      return _durationRange(context, media.duration);
    case AdvancedFilterKey.makes:
      return camera.makes.isEmpty
          ? ''
          : t.skylab_adv_desc_makes(count: camera.makes.length, names: _names(context, camera.makes));
    case AdvancedFilterKey.models:
      return camera.models.isEmpty
          ? ''
          : t.skylab_adv_desc_models(count: camera.models.length, names: _names(context, camera.models));
    case AdvancedFilterKey.lenses:
      return camera.lenses.isEmpty
          ? ''
          : t.skylab_adv_desc_lenses(count: camera.lenses.length, names: _names(context, camera.lenses));
    case AdvancedFilterKey.iso:
      return camera.iso.isEmpty ? '' : t.skylab_adv_desc_iso(range: _range(context, camera.iso));
    case AdvancedFilterKey.aperture:
      return camera.aperture.isEmpty
          ? ''
          : t.skylab_adv_desc_aperture(
              range: _range(context, camera.aperture, unit: (value) => t.skylab_adv_value_f_number(value: value)),
            );
    case AdvancedFilterKey.focalLength:
      return camera.focalLength.isEmpty
          ? ''
          : t.skylab_adv_desc_focal_length(
              range: _range(context, camera.focalLength, unit: (value) => t.skylab_adv_value_mm(value: value)),
            );
    case AdvancedFilterKey.exposure:
      return camera.exposure.isEmpty ? '' : _exposureRange(context, camera.exposure);
    case AdvancedFilterKey.hasCameraInfo:
      return _yesNo(camera.hasCameraInfo, yes: t.skylab_adv_desc_camera_yes, no: t.skylab_adv_desc_camera_no);
    case AdvancedFilterKey.favourite:
      return _yesNo(
        organisation.favourite,
        yes: t.skylab_adv_desc_favourite_only,
        no: t.skylab_adv_desc_favourite_exclude,
      );
    case AdvancedFilterKey.inAnyAlbum:
      return _yesNo(organisation.inAnyAlbum, yes: t.skylab_adv_desc_in_album_yes, no: t.skylab_adv_desc_in_album_no);
    case AdvancedFilterKey.albumsAny:
      return organisation.albumsAny.isEmpty
          ? ''
          : t.skylab_adv_desc_albums_any(names: describeAlbumNames(context, organisation.albumsAny, albums: albums));
    case AdvancedFilterKey.albumsNone:
      return organisation.albumsNone.isEmpty
          ? ''
          : t.skylab_adv_desc_albums_none(names: describeAlbumNames(context, organisation.albumsNone, albums: albums));
    case AdvancedFilterKey.stacked:
      return _yesNo(organisation.stacked, yes: t.skylab_adv_desc_stacked_yes, no: t.skylab_adv_desc_stacked_no);
    case AdvancedFilterKey.hasDescription:
      return _yesNo(
        organisation.hasDescription,
        yes: t.skylab_adv_desc_description_yes,
        no: t.skylab_adv_desc_description_no,
      );
    case AdvancedFilterKey.rating:
      return _ratingRange(context, organisation.rating);
  }
}

/// One line per active condition, in the order the filter sheet lists them.
List<String> describeCriteria(BuildContext context, AdvancedCriteria criteria, {Map<String, String>? albums}) => [
  for (final filter in criteria.active) describeActiveFilter(context, criteria, filter, albums: albums),
];
