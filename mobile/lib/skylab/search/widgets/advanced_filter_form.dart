// SL-004 – Advanced Search Filters: what the filter sheet is editing.
//
// The sheet works on a copy and reports nothing until "Apply". Choices (chips,
// switches, pickers, date conditions) are held as criteria. Everything that is
// typed is held as text, because half-typed text is not a number yet and must
// neither be thrown away nor be searched with. [AdvancedFilterForm.read] turns
// both into criteria and says which fields it cannot understand.
//
// No widgets and no translations here: an unreadable field is reported as an
// [InputError], which the sheet puts into words.

import 'package:flutter/widgets.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/advanced_filter_labels.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

/// The sections of the filter sheet, in the order they are shown.
enum AdvancedSection {
  relevance,
  words,
  people,
  dates,
  location,
  mediaType,
  image,
  video,
  file,
  camera,
  organisation,
  order,
}

/// The section a condition is edited in. Exhaustive on purpose: a new
/// [AdvancedFilterKey] does not compile until it has a home.
AdvancedSection sectionOf(AdvancedFilterKey key) => switch (key) {
  AdvancedFilterKey.includeTerms || AdvancedFilterKey.excludeTerms => AdvancedSection.words,
  AdvancedFilterKey.peopleAny ||
  AdvancedFilterKey.peopleNone ||
  AdvancedFilterKey.peopleOnlySelected ||
  AdvancedFilterKey.faces => AdvancedSection.people,
  AdvancedFilterKey.date => AdvancedSection.dates,
  AdvancedFilterKey.countries ||
  AdvancedFilterKey.states ||
  AdvancedFilterKey.cities ||
  AdvancedFilterKey.hasGps ||
  AdvancedFilterKey.near => AdvancedSection.location,
  AdvancedFilterKey.kinds ||
  AdvancedFilterKey.livePhoto ||
  AdvancedFilterKey.screenshot ||
  AdvancedFilterKey.edited => AdvancedSection.mediaType,
  AdvancedFilterKey.width ||
  AdvancedFilterKey.height ||
  AdvancedFilterKey.megapixels ||
  AdvancedFilterKey.aspectRatio ||
  AdvancedFilterKey.orientations => AdvancedSection.image,
  AdvancedFilterKey.duration => AdvancedSection.video,
  AdvancedFilterKey.formats || AdvancedFilterKey.extensions || AdvancedFilterKey.fileSize => AdvancedSection.file,
  AdvancedFilterKey.makes ||
  AdvancedFilterKey.models ||
  AdvancedFilterKey.lenses ||
  AdvancedFilterKey.iso ||
  AdvancedFilterKey.aperture ||
  AdvancedFilterKey.focalLength ||
  AdvancedFilterKey.exposure ||
  AdvancedFilterKey.hasCameraInfo => AdvancedSection.camera,
  AdvancedFilterKey.favourite ||
  AdvancedFilterKey.inAnyAlbum ||
  AdvancedFilterKey.albumsAny ||
  AdvancedFilterKey.albumsNone ||
  AdvancedFilterKey.stacked ||
  AdvancedFilterKey.hasDescription ||
  AdvancedFilterKey.rating => AdvancedSection.organisation,
};

/// Why a typed value cannot be used.
enum InputError {
  number,
  wholeNumber,
  positive,
  notNegative,
  tooLarge,
  outOfRange,
  minAboveMax,
  exposure,
  ratio,
  latitude,
  longitude,
  radius,
  coordinates,
}

/// What may be typed into a number field besides plain digits.
enum NumberSyntax {
  plain,

  /// Also "3:2" or "3/2".
  ratio,

  /// Also "1/250".
  fraction,
}

/// The min/max pairs of the sheet and what each accepts. Limits are in the unit
/// the field shows (MB for the file size) and stay inside what
/// [AdvancedCriteria.fromJson] accepts, so that applied criteria can always be
/// stored and read back.
enum RangeInput {
  width(AdvancedFilterKey.width, whole: true, highest: 1000000),
  height(AdvancedFilterKey.height, whole: true, highest: 1000000),
  megapixels(AdvancedFilterKey.megapixels, highest: 1000000),
  aspectRatio(AdvancedFilterKey.aspectRatio, highest: 1000, syntax: NumberSyntax.ratio),
  duration(AdvancedFilterKey.duration, zeroAllowed: true, highest: 100000),
  fileSize(AdvancedFilterKey.fileSize, zeroAllowed: true, highest: 1000000),
  iso(AdvancedFilterKey.iso, whole: true, highest: 100000000),
  aperture(AdvancedFilterKey.aperture, highest: 1000),
  focalLength(AdvancedFilterKey.focalLength, highest: 100000),
  exposure(AdvancedFilterKey.exposure, highest: 1000000, syntax: NumberSyntax.fraction),
  rating(AdvancedFilterKey.rating, whole: true, lowest: 1, highest: 5);

  const RangeInput(
    this.filterKey, {
    this.whole = false,
    this.zeroAllowed = false,
    this.lowest,
    required this.highest,
    this.syntax = NumberSyntax.plain,
  });

  final AdvancedFilterKey filterKey;
  final bool whole;

  /// Without a [lowest], a value must be above zero, or may be zero when this is set.
  final bool zeroAllowed;
  final double? lowest;
  final double highest;
  final NumberSyntax syntax;

  AdvancedSection get section => sectionOf(filterKey);
}

enum DurationUnit { seconds, minutes }

/// The radius offered when a place is picked and none has been typed yet.
const defaultNearRadiusKm = 25.0;

const _maxTerms = 200;
const _maxTermLength = 200;
const _maxRadiusKm = 20000.0;

/// One number field: its text, and the number that text was made from.
///
/// Showing a number rounds it (117.737… MB is shown as 117.7376). A field the
/// user has not touched must give back exactly the number it was given, or
/// opening the sheet and pressing "Apply" would quietly change a saved search.
class NumberField {
  NumberField(VoidCallback onChanged) {
    controller.addListener(onChanged);
  }

  final controller = TextEditingController();
  String _givenText = '';
  double? _givenValue;

  String get text => controller.text.trim();

  bool get isEmpty => text.isEmpty;

  /// True while the field still shows what [show] put there.
  bool get isAsGiven => text == _givenText;

  double? get givenValue => _givenValue;

  void show(double? value, String text) {
    _givenValue = value;
    _givenText = text;
    if (controller.text != text) {
      controller.text = text;
    }
  }

  void clear() => show(null, '');

  void dispose() => controller.dispose();
}

class RangeFields {
  RangeFields(VoidCallback onChanged) : min = NumberField(onChanged), max = NumberField(onChanged);

  final NumberField min;
  final NumberField max;

  void dispose() {
    min.dispose();
    max.dispose();
  }
}

/// A min/max pair as it reads right now.
@immutable
class RangeReading {
  /// Empty while either end cannot be used.
  final NumRange range;
  final InputError? minError;
  final InputError? maxError;

  const RangeReading({this.range = NumRange.none, this.minError, this.maxError});

  bool get isValid => minError == null && maxError == null;
}

/// The "near a place" fields as they read right now.
@immutable
class NearReading {
  final GeoRadius? near;
  final InputError? latitudeError;
  final InputError? longitudeError;
  final InputError? radiusError;

  const NearReading({this.near, this.latitudeError, this.longitudeError, this.radiusError});

  bool get isValid => latitudeError == null && longitudeError == null && radiusError == null;
}

/// Everything the form holds, read at one moment.
@immutable
class AdvancedFormReading {
  /// Every condition that can be used. Fields that cannot be read are left out.
  final AdvancedCriteria criteria;
  final SearchSort sort;

  /// The order among results [sort] leaves equal. Null: the usual one.
  final SearchSort? thenBy;

  /// Where the results of a ranked search end. Null: nowhere (a search saved before SL-005).
  final RelevanceSettings? relevance;
  final Map<RangeInput, RangeReading> ranges;
  final NearReading near;

  const AdvancedFormReading({
    required this.criteria,
    required this.sort,
    required this.ranges,
    required this.near,
    this.thenBy,
    this.relevance,
    this.ranked = false,
  });

  /// The server ranks the results of the search: only then does [relevance] say anything.
  final bool ranked;

  Set<AdvancedSection> get invalidSections => {
    for (final entry in ranges.entries)
      if (!entry.value.isValid) entry.key.section,
    if (!near.isValid) AdvancedSection.location,
  };

  bool get isValid => invalidSections.isEmpty;

  /// How many conditions of [section] are switched on. The order counts as one when it is not
  /// the default, and so does the relevance setting of a ranked search when it cuts anything.
  int activeIn(AdvancedSection section) => switch (section) {
    AdvancedSection.order => sort == SearchSort.automatic ? 0 : 1,
    AdvancedSection.relevance =>
      !ranked || relevance == null || relevance!.preset == RelevancePreset.unrestricted ? 0 : 1,
    _ => criteria.active.where((filter) => sectionOf(filter.key) == section).length,
  };
}

final _digits = RegExp(r'^(?:\d+[.,]?\d*|[.,]\d+)$');
final _wholeNumber = RegExp(r'^\d+$');

/// A plain non-negative number. A comma is accepted as the decimal sign, since
/// that is what the number pad offers in much of Europe. No exponents, no words.
double? _parsePlain(String text) => _digits.hasMatch(text) ? double.tryParse(text.replaceAll(',', '.')) : null;

double? _parseQuotient(String text, Pattern separator) {
  final parts = text.split(separator);
  if (parts.length != 2) {
    return null;
  }
  final top = _parsePlain(parts[0].trim());
  final bottom = _parsePlain(parts[1].trim());
  return top == null || bottom == null || bottom == 0 ? null : top / bottom;
}

/// The number [text] stands for, or null. A minus sign (the keyboard's hyphen
/// or a real minus) is understood everywhere, so that a negative value can be
/// refused for what it is rather than as "not a number".
double? _parse(String text, NumberSyntax syntax) {
  final negative = text.startsWith('-') || text.startsWith('−');
  final body = negative ? text.substring(1).trim() : text;
  final value = switch (syntax) {
    NumberSyntax.plain => _parsePlain(body),
    NumberSyntax.ratio => _parsePlain(body) ?? _parseQuotient(body, RegExp('[:/]')),
    NumberSyntax.fraction => _parsePlain(body) ?? _parseQuotient(body, '/'),
  };
  return value == null
      ? null
      : negative
      ? -value
      : value;
}

/// Multiplying by a unit (minutes to seconds) can leave dust in the last digits (0.7 × 60).
double _tidy(double value) => (value * 1e6).round() / 1e6;

class AdvancedFilterForm extends ChangeNotifier {
  AdvancedFilterForm({
    required AdvancedCriteria criteria,
    required this._sort,
    this._thenBy,
    this._relevance,
    this._relevanceWhenReset,
    this.ranked = false,
  }) : _choices = criteria {
    includeText.addListener(notifyListeners);
    excludeText.addListener(notifyListeners);
    _show(criteria);
  }

  /// The criteria as chosen. Its ranges and its "near" are the ones the form was
  /// opened with; the fields hold their current state.
  AdvancedCriteria _choices;
  SearchSort _sort;
  SearchSort? _thenBy;
  RelevanceSettings? _relevance;

  /// What "reset" puts the relevance back to: the person's default for new searches, as it is
  /// at that moment. Without it a reset leaves the relevance alone.
  final RelevanceSettings Function()? _relevanceWhenReset;

  /// The server ranks the results of the search the form is for.
  final bool ranked;
  DurationUnit _durationUnit = DurationUnit.seconds;

  /// A word that is typed but not yet added to the list. It counts: pressing
  /// "Apply" with a word still in the field must not lose it.
  final includeText = TextEditingController();
  final excludeText = TextEditingController();

  late final Map<RangeInput, RangeFields> _ranges = {
    for (final input in RangeInput.values) input: RangeFields(notifyListeners),
  };
  late final latitude = NumberField(notifyListeners);
  late final longitude = NumberField(notifyListeners);
  late final radius = NumberField(notifyListeners);

  /// The name of the place the coordinates came from, and the coordinates it belongs to.
  String _nearLabel = '';
  (String, String) _nearLabelFor = ('', '');

  AdvancedCriteria get choices => _choices;

  SearchSort get sort => _sort;

  set sort(SearchSort value) {
    _sort = value;
    // A second order by the same field, or after "automatic", says nothing.
    if (value == SearchSort.automatic || _thenBy?.field == value.field) {
      _thenBy = null;
    }
    notifyListeners();
  }

  SearchSort? get thenBy => _thenBy;

  set thenBy(SearchSort? value) {
    _thenBy = value == null || value.field == _sort.field || value == SearchSort.automatic ? null : value;
    notifyListeners();
  }

  RelevanceSettings? get relevance => _relevance;

  set relevance(RelevanceSettings? value) {
    _relevance = value;
    notifyListeners();
  }

  DurationUnit get durationUnit => _durationUnit;

  /// Changes the unit the duration is typed in. What is typed keeps its meaning: "120" seconds becomes "2" minutes.
  set durationUnit(DurationUnit unit) {
    if (unit == _durationUnit) {
      return;
    }
    final reading = _readRange(RangeInput.duration);
    _durationUnit = unit;
    if (reading.isValid) {
      _showRange(RangeInput.duration, reading.range);
    }
    notifyListeners();
  }

  RangeFields fields(RangeInput input) => _ranges[input]!;

  /// The place name that goes with the coordinates in the fields, or nothing once they were changed by hand.
  String get nearLabel => _nearLabelFor == (latitude.text, longitude.text) ? _nearLabel : '';

  /// Changes one of the choices (not a typed field).
  void change(AdvancedCriteria Function(AdvancedCriteria criteria) edit) {
    _choices = edit(_choices);
    notifyListeners();
  }

  /// Moves the typed word or phrase into the list.
  void addTerm({required bool exclude}) {
    final controller = exclude ? excludeText : includeText;
    final keywords = _choices.keywords;
    _choices = _choices.copyWith(
      keywords: exclude
          ? keywords.copyWith(exclude: _withTyped(keywords.exclude, controller.text))
          : keywords.copyWith(include: _withTyped(keywords.include, controller.text)),
    );
    controller.clear();
    notifyListeners();
  }

  void setRange(RangeInput input, NumRange range) => _showRange(input, range);

  /// Takes a looked-up place as the centre.
  void setNear({required double latitude, required double longitude, required String label}) {
    this.latitude.show(latitude, formatFilterNumber(latitude, decimals: 5));
    this.longitude.show(longitude, formatFilterNumber(longitude, decimals: 5));
    if (radius.isEmpty) {
      radius.show(defaultNearRadiusKm, formatFilterNumber(defaultNearRadiusKm));
    }
    _nearLabel = label;
    _nearLabelFor = (this.latitude.text, this.longitude.text);
    notifyListeners();
  }

  void clearNear() {
    latitude.clear();
    longitude.clear();
    radius.clear();
    _nearLabel = '';
    _nearLabelFor = ('', '');
    notifyListeners();
  }

  void clearSection(AdvancedSection section) {
    if (section == AdvancedSection.order) {
      _sort = SearchSort.automatic;
      _thenBy = null;
    }
    if (section == AdvancedSection.relevance) {
      _relevance = _relevanceWhenReset?.call() ?? _relevance;
    }
    var next = _choices;
    for (final key in AdvancedFilterKey.values.where((key) => sectionOf(key) == section)) {
      // `without` removes one date condition; clearing the section removes them all.
      next = key == AdvancedFilterKey.date ? next.copyWith(dates: const []) : next.without(ActiveFilter(key));
    }
    _choices = next;
    for (final input in RangeInput.values.where((input) => input.section == section)) {
      fields(input).min.clear();
      fields(input).max.clear();
    }
    if (section == AdvancedSection.words) {
      // Also puts "all of these / any of these" back, which is not a condition of its own.
      _choices = _choices.copyWith(keywords: const KeywordCriteria());
      includeText.clear();
      excludeText.clear();
    }
    if (section == AdvancedSection.location) {
      clearNear();
    }
    notifyListeners();
  }

  void resetAll() {
    _choices = AdvancedCriteria.none;
    _sort = SearchSort.automatic;
    _thenBy = null;
    _relevance = _relevanceWhenReset?.call() ?? _relevance;
    includeText.clear();
    excludeText.clear();
    _show(AdvancedCriteria.none);
    notifyListeners();
  }

  /// The criteria the form stands for right now.
  AdvancedFormReading read() {
    final keywords = _choices.keywords;
    var criteria = _choices.copyWith(
      keywords: keywords.copyWith(
        include: _withTyped(keywords.include, includeText.text),
        exclude: _withTyped(keywords.exclude, excludeText.text),
      ),
    );
    final ranges = <RangeInput, RangeReading>{};
    for (final input in RangeInput.values) {
      final reading = _readRange(input);
      ranges[input] = reading;
      criteria = _withRange(criteria, input, reading.range);
    }
    final near = _readNear();
    criteria = criteria.copyWith(location: criteria.location.copyWith(near: () => near.near));
    return AdvancedFormReading(
      criteria: criteria,
      sort: _sort,
      ranges: ranges,
      near: near,
      thenBy: _thenBy,
      relevance: _relevance,
      ranked: ranked,
    );
  }

  @override
  void dispose() {
    includeText.dispose();
    excludeText.dispose();
    for (final range in _ranges.values) {
      range.dispose();
    }
    latitude.dispose();
    longitude.dispose();
    radius.dispose();
    super.dispose();
  }

  void _show(AdvancedCriteria criteria) {
    // Minutes when that shows the stored seconds without a fraction ("2" rather than "120").
    final duration = criteria.media.duration;
    final bounds = [duration.min, duration.max].nonNulls;
    _durationUnit = bounds.isNotEmpty && bounds.every((seconds) => seconds >= 60 && seconds % 60 == 0)
        ? DurationUnit.minutes
        : DurationUnit.seconds;
    for (final input in RangeInput.values) {
      _showRange(input, _rangeOf(criteria, input));
    }
    final near = criteria.location.near;
    if (near == null) {
      latitude.clear();
      longitude.clear();
      radius.clear();
      _nearLabel = '';
    } else {
      latitude.show(near.latitude, formatFilterNumber(near.latitude, decimals: 5));
      longitude.show(near.longitude, formatFilterNumber(near.longitude, decimals: 5));
      radius.show(near.kilometres, formatFilterNumber(near.kilometres));
      _nearLabel = near.label;
    }
    _nearLabelFor = (latitude.text, longitude.text);
  }

  void _showRange(RangeInput input, NumRange range) {
    final min = range.min;
    final max = range.max;
    fields(input).min.show(min, min == null ? '' : _format(input, min));
    fields(input).max.show(max, max == null ? '' : _format(input, max));
  }

  /// How many stored units one typed unit is.
  double _scale(RangeInput input) => switch (input) {
    RangeInput.fileSize => bytesPerMegabyte.toDouble(),
    RangeInput.duration => _durationUnit == DurationUnit.minutes ? 60 : 1,
    _ => 1,
  };

  String _format(RangeInput input, double stored) =>
      input.syntax == NumberSyntax.fraction ? formatExposureTime(stored) : formatFilterNumber(stored / _scale(input));

  (double?, InputError?) _readBound(RangeInput input, NumberField field) {
    if (field.isEmpty) {
      return (null, null);
    }
    if (field.isAsGiven) {
      return (field.givenValue, null);
    }
    final typed = _parse(field.text, input.syntax);
    if (typed == null) {
      return (
        null,
        switch (input.syntax) {
          NumberSyntax.plain => InputError.number,
          NumberSyntax.ratio => InputError.ratio,
          NumberSyntax.fraction => InputError.exposure,
        },
      );
    }
    final lowest = input.lowest;
    if (lowest != null) {
      if (typed < lowest || typed > input.highest) {
        return (null, InputError.outOfRange);
      }
    } else if (typed < 0 || (typed == 0 && !input.zeroAllowed)) {
      return (null, input.zeroAllowed ? InputError.notNegative : InputError.positive);
    } else if (typed > input.highest) {
      return (null, InputError.tooLarge);
    }
    // Digits only: "1,000" would otherwise be read as one, with the comma as the decimal sign.
    if (input.whole && !_wholeNumber.hasMatch(field.text)) {
      return (null, InputError.wholeNumber);
    }
    final scale = _scale(input);
    // Bytes are whole; the other units only need the multiplication dust removed.
    final stored = input == RangeInput.fileSize ? (typed * scale).roundToDouble() : _tidy(typed * scale);
    return (scale == 1 ? typed : stored, null);
  }

  RangeReading _readRange(RangeInput input) {
    final (min, minError) = _readBound(input, fields(input).min);
    final (max, maxError) = _readBound(input, fields(input).max);
    if (minError != null || maxError != null) {
      return RangeReading(minError: minError, maxError: maxError);
    }
    if (min != null && max != null && min > max) {
      return const RangeReading(maxError: InputError.minAboveMax);
    }
    return RangeReading(
      range: NumRange(min: min, max: max),
    );
  }

  NearReading _readNear() {
    if (latitude.isEmpty && longitude.isEmpty && radius.isEmpty) {
      return const NearReading();
    }
    double? read(NumberField field) => field.isEmpty
        ? null
        : field.isAsGiven
        ? field.givenValue
        : _parse(field.text, NumberSyntax.plain);

    final lat = read(latitude);
    final lon = read(longitude);
    final km = read(radius);
    final InputError? latitudeError;
    final InputError? longitudeError;
    if (latitude.isEmpty && longitude.isEmpty) {
      // A radius on its own says nothing about where.
      latitudeError = InputError.coordinates;
      longitudeError = null;
    } else {
      latitudeError = lat == null || lat < -90 || lat > 90 ? InputError.latitude : null;
      longitudeError = lon == null || lon < -180 || lon > 180 ? InputError.longitude : null;
    }
    final radiusError = km == null || km <= 0 || km > _maxRadiusKm ? InputError.radius : null;
    if (latitudeError != null || longitudeError != null || radiusError != null) {
      return NearReading(latitudeError: latitudeError, longitudeError: longitudeError, radiusError: radiusError);
    }
    return NearReading(
      near: GeoRadius(latitude: lat!, longitude: lon!, kilometres: km!, label: nearLabel),
    );
  }
}

/// [terms] plus the typed [text], unless it is empty or already listed.
List<String> _withTyped(List<String> terms, String text) {
  final trimmed = text.trim();
  final term = trimmed.length > _maxTermLength ? trimmed.substring(0, _maxTermLength).trim() : trimmed;
  final known = terms.any((existing) => existing.toLowerCase() == term.toLowerCase());
  return term.isEmpty || known || terms.length >= _maxTerms ? terms : [...terms, term];
}

NumRange _rangeOf(AdvancedCriteria criteria, RangeInput input) => switch (input) {
  RangeInput.width => criteria.media.width,
  RangeInput.height => criteria.media.height,
  RangeInput.megapixels => criteria.media.megapixels,
  RangeInput.aspectRatio => criteria.media.aspectRatio,
  RangeInput.duration => criteria.media.duration,
  RangeInput.fileSize => criteria.media.fileSize,
  RangeInput.iso => criteria.camera.iso,
  RangeInput.aperture => criteria.camera.aperture,
  RangeInput.focalLength => criteria.camera.focalLength,
  RangeInput.exposure => criteria.camera.exposure,
  RangeInput.rating => criteria.organisation.rating,
};

AdvancedCriteria _withRange(AdvancedCriteria criteria, RangeInput input, NumRange range) => switch (input) {
  RangeInput.width => criteria.copyWith(media: criteria.media.copyWith(width: range)),
  RangeInput.height => criteria.copyWith(media: criteria.media.copyWith(height: range)),
  RangeInput.megapixels => criteria.copyWith(media: criteria.media.copyWith(megapixels: range)),
  RangeInput.aspectRatio => criteria.copyWith(media: criteria.media.copyWith(aspectRatio: range)),
  RangeInput.duration => criteria.copyWith(media: criteria.media.copyWith(duration: range)),
  RangeInput.fileSize => criteria.copyWith(media: criteria.media.copyWith(fileSize: range)),
  RangeInput.iso => criteria.copyWith(camera: criteria.camera.copyWith(iso: range)),
  RangeInput.aperture => criteria.copyWith(camera: criteria.camera.copyWith(aperture: range)),
  RangeInput.focalLength => criteria.copyWith(camera: criteria.camera.copyWith(focalLength: range)),
  RangeInput.exposure => criteria.copyWith(camera: criteria.camera.copyWith(exposure: range)),
  RangeInput.rating => criteria.copyWith(organisation: criteria.organisation.copyWith(rating: range)),
};
