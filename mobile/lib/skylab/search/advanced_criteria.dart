// SL-004 – Advanced Search Filters.
//
// The extra conditions a search or a smart collection can carry on top of the
// filters the upstream search screen already has. Pure data: nothing here talks
// to Flutter, the database or the network. See docs/skylab/advanced-search.md.
//
// Rules that hold everywhere:
//   * different conditions are combined with AND;
//   * several values of one condition are alternatives (ANY), unless the
//     condition says otherwise (for example "all of these words");
//   * a condition on a value an asset does not have (no ISO, no GPS …) is not
//     met. Missing is never treated as zero.

import 'package:collection/collection.dart';
import 'package:flutter/foundation.dart';
import 'package:immich_mobile/skylab/search/date_criterion.dart';

const _maxTextLength = 200;
const _maxListLength = 200;

/// Whether [json] has no key outside [known]. A condition this version does not
/// know (a later version's, or a misspelt one) must not be dropped quietly: the
/// search would then find more than was asked for.
bool _onlyKeys(Map json, Set<String> known) => json.keys.every(known.contains);

String? _text(Object? value) {
  if (value is! String) {
    return null;
  }
  final trimmed = value.trim();
  return trimmed.isEmpty || trimmed.length > _maxTextLength ? null : trimmed;
}

/// Parses a list of short texts. Null means "invalid", an absent value is empty.
List<String>? _texts(Object? value) {
  if (value == null) {
    return const [];
  }
  if (value is! List || value.length > _maxListLength) {
    return null;
  }
  final result = <String>[];
  for (final item in value) {
    final text = _text(item);
    if (text == null) {
      return null;
    }
    result.add(text);
  }
  return result;
}

bool? _flag(Object? value, {required void Function() invalid}) {
  if (value == null || value is bool) {
    return value as bool?;
  }
  invalid();
  return null;
}

T? _enumValue<T extends Enum>(List<T> values, Object? name) => values.firstWhereOrNull((value) => value.name == name);

Set<T>? _enumSet<T extends Enum>(List<T> values, Object? json) {
  if (json == null) {
    return const {};
  }
  if (json is! List) {
    return null;
  }
  final result = <T>{};
  for (final name in json) {
    final value = _enumValue(values, name);
    if (value == null) {
      return null;
    }
    result.add(value);
  }
  return result;
}

List<String> _sorted(Iterable<String> values) => values.toList()..sort();

/// An inclusive numeric range. Either end may be open.
@immutable
class NumRange {
  final double? min;
  final double? max;

  const NumRange({this.min, this.max});

  static const none = NumRange();

  bool get isEmpty => min == null && max == null;

  bool contains(num? value) => value != null && (min == null || value >= min!) && (max == null || value <= max!);

  Object? toJson() => isEmpty ? null : {if (min != null) 'min': min, if (max != null) 'max': max};

  /// Null for anything that is not a sensible range.
  static NumRange? fromJson(Object? json, {double lowest = 0, double highest = 1e15}) {
    if (json == null) {
      return none;
    }
    if (json is! Map || !_onlyKeys(json, const {'min', 'max'})) {
      return null;
    }
    final min = json['min'];
    final max = json['max'];
    if ((min != null && min is! num) || (max != null && max is! num)) {
      return null;
    }
    final range = NumRange(min: (min as num?)?.toDouble(), max: (max as num?)?.toDouble());
    for (final bound in [range.min, range.max]) {
      if (bound != null && (bound.isNaN || bound < lowest || bound > highest)) {
        return null;
      }
    }
    return range.min != null && range.max != null && range.max! < range.min! ? null : range;
  }

  @override
  bool operator ==(Object other) => other is NumRange && other.min == min && other.max == max;

  @override
  int get hashCode => Object.hash(min, max);

  @override
  String toString() => 'NumRange($min..$max)';
}

/// A person or an album, remembered with the name it had when it was chosen so
/// the criterion can still be described if the item has since gone.
@immutable
class NamedRef {
  final String id;
  final String name;

  const NamedRef({required this.id, required this.name});

  Map<String, Object?> toJson() => {'id': id, 'name': name};

  static NamedRef? fromJson(Object? json) {
    if (json is! Map || !_onlyKeys(json, const {'id', 'name'})) {
      return null;
    }
    final id = _text(json['id']);
    final name = json['name'];
    return id == null || name is! String || name.length > _maxTextLength ? null : NamedRef(id: id, name: name);
  }

  static List<NamedRef>? listFromJson(Object? json) {
    if (json == null) {
      return const [];
    }
    if (json is! List || json.length > _maxListLength) {
      return null;
    }
    final result = <String, NamedRef>{};
    for (final item in json) {
      final ref = fromJson(item);
      if (ref == null) {
        return null;
      }
      result[ref.id] = ref;
    }
    return result.values.toList();
  }

  /// Two references to the same item are equal whatever name they carry.
  @override
  bool operator ==(Object other) => other is NamedRef && other.id == id;

  @override
  int get hashCode => id.hashCode;

  @override
  String toString() => 'NamedRef($name)';
}

List<Object?> _refsJson(List<NamedRef> refs) => [for (final ref in refs.sortedBy((ref) => ref.id)) ref.toJson()];

bool _sameRefs(List<NamedRef> a, List<NamedRef> b) => const SetEquality<NamedRef>().equals(a.toSet(), b.toSet());

int _refsHash(List<NamedRef> refs) => const SetEquality<NamedRef>().hash(refs.toSet());

// ---------------------------------------------------------------------------------------------
// Words in the file name or description
// ---------------------------------------------------------------------------------------------

enum TermMatch { any, all }

/// Words or phrases looked for in the file name and the description. This is
/// plain text matching (does the text contain the phrase?), not smart search.
@immutable
class KeywordCriteria {
  final List<String> include;
  final TermMatch includeMatch;
  final List<String> exclude;

  const KeywordCriteria({this.include = const [], this.includeMatch = TermMatch.all, this.exclude = const []});

  bool get isEmpty => include.isEmpty && exclude.isEmpty;

  KeywordCriteria copyWith({List<String>? include, TermMatch? includeMatch, List<String>? exclude}) => KeywordCriteria(
    include: include ?? this.include,
    includeMatch: includeMatch ?? this.includeMatch,
    exclude: exclude ?? this.exclude,
  );

  Object? toJson() => isEmpty
      ? null
      : {
          if (include.isNotEmpty) 'include': include,
          if (include.isNotEmpty) 'includeMatch': includeMatch.name,
          if (exclude.isNotEmpty) 'exclude': exclude,
        };

  static KeywordCriteria? fromJson(Object? json) {
    if (json == null) {
      return const KeywordCriteria();
    }
    if (json is! Map || !_onlyKeys(json, const {'include', 'includeMatch', 'exclude'})) {
      return null;
    }
    final include = _texts(json['include']);
    final exclude = _texts(json['exclude']);
    final match = json['includeMatch'] == null ? TermMatch.all : _enumValue(TermMatch.values, json['includeMatch']);
    return include == null || exclude == null || match == null
        ? null
        : KeywordCriteria(include: include, includeMatch: match, exclude: exclude);
  }

  @override
  bool operator ==(Object other) =>
      other is KeywordCriteria &&
      const ListEquality<String>().equals(other.include, include) &&
      (include.isEmpty || other.includeMatch == includeMatch) &&
      const ListEquality<String>().equals(other.exclude, exclude);

  @override
  int get hashCode =>
      Object.hash(const ListEquality<String>().hash(include), const ListEquality<String>().hash(exclude));
}

// ---------------------------------------------------------------------------------------------
// People
// ---------------------------------------------------------------------------------------------

/// What is known about faces in a photo. Only faces the server shares with this
/// account are known, which in practice means the user's own library.
enum FacePresence {
  /// At least one face that belongs to a person (named or not).
  recognised,

  /// At least one detected face that has no name: unassigned, or a person without a name.
  unnamed,

  /// No detected face at all.
  none,
}

@immutable
class PeopleCriteria {
  /// At least one of these people is in the photo.
  final List<NamedRef> any;

  /// None of these people is in the photo.
  final List<NamedRef> none;

  /// No recognised person other than the ones asked for is in the photo. Other
  /// people may still be present if the server did not recognise them.
  final bool onlySelected;

  final FacePresence? faces;

  const PeopleCriteria({this.any = const [], this.none = const [], this.onlySelected = false, this.faces});

  bool get isEmpty => any.isEmpty && none.isEmpty && !onlySelected && faces == null;

  PeopleCriteria copyWith({
    List<NamedRef>? any,
    List<NamedRef>? none,
    bool? onlySelected,
    FacePresence? Function()? faces,
  }) => PeopleCriteria(
    any: any ?? this.any,
    none: none ?? this.none,
    onlySelected: onlySelected ?? this.onlySelected,
    faces: faces == null ? this.faces : faces(),
  );

  Object? toJson() => isEmpty
      ? null
      : {
          if (any.isNotEmpty) 'any': _refsJson(any),
          if (none.isNotEmpty) 'none': _refsJson(none),
          if (onlySelected) 'onlySelected': true,
          if (faces != null) 'faces': faces!.name,
        };

  static PeopleCriteria? fromJson(Object? json) {
    if (json == null) {
      return const PeopleCriteria();
    }
    if (json is! Map || !_onlyKeys(json, const {'any', 'none', 'onlySelected', 'faces'})) {
      return null;
    }
    final any = NamedRef.listFromJson(json['any']);
    final none = NamedRef.listFromJson(json['none']);
    final only = json['onlySelected'];
    final faces = json['faces'] == null ? null : _enumValue(FacePresence.values, json['faces']);
    if (any == null || none == null || (only != null && only is! bool) || (json['faces'] != null && faces == null)) {
      return null;
    }
    return PeopleCriteria(any: any, none: none, onlySelected: only == true, faces: faces);
  }

  @override
  bool operator ==(Object other) =>
      other is PeopleCriteria &&
      _sameRefs(other.any, any) &&
      _sameRefs(other.none, none) &&
      other.onlySelected == onlySelected &&
      other.faces == faces;

  @override
  int get hashCode => Object.hash(_refsHash(any), _refsHash(none), onlySelected, faces);
}

// ---------------------------------------------------------------------------------------------
// Dates
// ---------------------------------------------------------------------------------------------

@immutable
class DateFilter {
  final DateField field;
  final DateCriterion criterion;

  const DateFilter({this.field = DateField.taken, required this.criterion});

  Map<String, Object?> toJson() => {'field': field.name, 'when': criterion.toJson()};

  static DateFilter? fromJson(Object? json) {
    if (json is! Map || !_onlyKeys(json, const {'field', 'when'})) {
      return null;
    }
    final field = json['field'] == null ? DateField.taken : _enumValue(DateField.values, json['field']);
    final criterion = DateCriterion.fromJson(json['when']);
    return field == null || criterion == null ? null : DateFilter(field: field, criterion: criterion);
  }

  @override
  bool operator ==(Object other) => other is DateFilter && other.field == field && other.criterion == criterion;

  @override
  int get hashCode => Object.hash(field, criterion);
}

// ---------------------------------------------------------------------------------------------
// Location
// ---------------------------------------------------------------------------------------------

/// "Within [kilometres] of a point".
@immutable
class GeoRadius {
  final double latitude;
  final double longitude;
  final double kilometres;

  /// What the user picked the point from, for display ("Paris", "Current location").
  final String label;

  const GeoRadius({required this.latitude, required this.longitude, required this.kilometres, this.label = ''});

  Map<String, Object?> toJson() => {
    'lat': latitude,
    'lon': longitude,
    'km': kilometres,
    if (label.isNotEmpty) 'label': label,
  };

  static GeoRadius? fromJson(Object? json) {
    if (json is! Map || !_onlyKeys(json, const {'lat', 'lon', 'km', 'label'})) {
      return null;
    }
    final lat = json['lat'];
    final lon = json['lon'];
    final km = json['km'];
    final label = json['label'] ?? '';
    if (lat is! num || lon is! num || km is! num || label is! String || label.length > _maxTextLength) {
      return null;
    }
    if (!lat.isFinite || !lon.isFinite || !km.isFinite) {
      return null;
    }
    if (lat < -90 || lat > 90 || lon < -180 || lon > 180 || km <= 0 || km > 20000) {
      return null;
    }
    return GeoRadius(latitude: lat.toDouble(), longitude: lon.toDouble(), kilometres: km.toDouble(), label: label);
  }

  @override
  bool operator ==(Object other) =>
      other is GeoRadius &&
      other.latitude == latitude &&
      other.longitude == longitude &&
      other.kilometres == kilometres;

  @override
  int get hashCode => Object.hash(latitude, longitude, kilometres);
}

@immutable
class LocationCriteria {
  final Set<String> countries;
  final Set<String> states;
  final Set<String> cities;

  /// true: only assets with GPS coordinates; false: only assets without.
  final bool? hasGps;
  final GeoRadius? near;

  const LocationCriteria({
    this.countries = const {},
    this.states = const {},
    this.cities = const {},
    this.hasGps,
    this.near,
  });

  bool get isEmpty => countries.isEmpty && states.isEmpty && cities.isEmpty && hasGps == null && near == null;

  LocationCriteria copyWith({
    Set<String>? countries,
    Set<String>? states,
    Set<String>? cities,
    bool? Function()? hasGps,
    GeoRadius? Function()? near,
  }) => LocationCriteria(
    countries: countries ?? this.countries,
    states: states ?? this.states,
    cities: cities ?? this.cities,
    hasGps: hasGps == null ? this.hasGps : hasGps(),
    near: near == null ? this.near : near(),
  );

  Object? toJson() => isEmpty
      ? null
      : {
          if (countries.isNotEmpty) 'countries': _sorted(countries),
          if (states.isNotEmpty) 'states': _sorted(states),
          if (cities.isNotEmpty) 'cities': _sorted(cities),
          if (hasGps != null) 'hasGps': hasGps,
          if (near != null) 'near': near!.toJson(),
        };

  static LocationCriteria? fromJson(Object? json) {
    if (json == null) {
      return const LocationCriteria();
    }
    if (json is! Map || !_onlyKeys(json, const {'countries', 'states', 'cities', 'hasGps', 'near'})) {
      return null;
    }
    var valid = true;
    final countries = _texts(json['countries']);
    final states = _texts(json['states']);
    final cities = _texts(json['cities']);
    final hasGps = _flag(json['hasGps'], invalid: () => valid = false);
    final near = json['near'] == null ? null : GeoRadius.fromJson(json['near']);
    if (!valid || countries == null || states == null || cities == null || (json['near'] != null && near == null)) {
      return null;
    }
    return LocationCriteria(
      countries: countries.toSet(),
      states: states.toSet(),
      cities: cities.toSet(),
      hasGps: hasGps,
      near: near,
    );
  }

  @override
  bool operator ==(Object other) =>
      other is LocationCriteria &&
      const SetEquality<String>().equals(other.countries, countries) &&
      const SetEquality<String>().equals(other.states, states) &&
      const SetEquality<String>().equals(other.cities, cities) &&
      other.hasGps == hasGps &&
      other.near == near;

  @override
  int get hashCode => Object.hash(
    const SetEquality<String>().hash(countries),
    const SetEquality<String>().hash(states),
    const SetEquality<String>().hash(cities),
    hasGps,
    near,
  );
}

// ---------------------------------------------------------------------------------------------
// Media, file and picture properties
// ---------------------------------------------------------------------------------------------

enum MediaKind { photo, video, other }

/// Families of file types, recognised by file extension.
enum FileFormat {
  jpeg(['jpg', 'jpeg', 'jpe']),
  heic(['heic', 'heif']),
  png(['png']),
  gif(['gif']),
  webp(['webp']),
  avif(['avif']),
  tiff(['tif', 'tiff']),
  raw([
    'dng', 'cr2', 'cr3', 'crw', 'nef', 'nrw', 'arw', 'srf', 'sr2', 'raf', 'orf', 'rw2', 'rwl', 'pef', 'srw', 'x3f',
    '3fr', 'iiq', 'erf', 'kdc', 'dcr', 'mos', 'mrw', 'raw', //
  ]),
  mov(['mov', 'qt']),
  mp4(['mp4', 'm4v']),
  otherVideo(['avi', 'mkv', 'webm', '3gp', 'mts', 'm2ts', 'mpg', 'mpeg', 'wmv', 'flv', 'insv']);

  const FileFormat(this.extensions);

  final List<String> extensions;
}

enum PictureOrientation { portrait, landscape, square }

@immutable
class MediaCriteria {
  final Set<MediaKind> kinds;

  /// true: only Live Photos; false: no Live Photos.
  final bool? livePhoto;

  /// true: only likely screenshots; false: leave them out. An estimate, see the capability matrix.
  final bool? screenshot;

  /// true: only assets edited on the server; false: only unedited ones.
  final bool? edited;

  final Set<FileFormat> formats;

  /// Lower-case file extensions without the dot.
  final Set<String> extensions;

  /// Bytes.
  final NumRange fileSize;

  /// Pixels, as displayed (after rotation).
  final NumRange width;
  final NumRange height;
  final NumRange megapixels;

  /// Width divided by height.
  final NumRange aspectRatio;
  final Set<PictureOrientation> orientations;

  /// Seconds. Setting it limits the search to videos.
  final NumRange duration;

  const MediaCriteria({
    this.kinds = const {},
    this.livePhoto,
    this.screenshot,
    this.edited,
    this.formats = const {},
    this.extensions = const {},
    this.fileSize = NumRange.none,
    this.width = NumRange.none,
    this.height = NumRange.none,
    this.megapixels = NumRange.none,
    this.aspectRatio = NumRange.none,
    this.orientations = const {},
    this.duration = NumRange.none,
  });

  bool get isEmpty =>
      kinds.isEmpty &&
      livePhoto == null &&
      screenshot == null &&
      edited == null &&
      formats.isEmpty &&
      extensions.isEmpty &&
      fileSize.isEmpty &&
      width.isEmpty &&
      height.isEmpty &&
      megapixels.isEmpty &&
      aspectRatio.isEmpty &&
      orientations.isEmpty &&
      duration.isEmpty;

  MediaCriteria copyWith({
    Set<MediaKind>? kinds,
    bool? Function()? livePhoto,
    bool? Function()? screenshot,
    bool? Function()? edited,
    Set<FileFormat>? formats,
    Set<String>? extensions,
    NumRange? fileSize,
    NumRange? width,
    NumRange? height,
    NumRange? megapixels,
    NumRange? aspectRatio,
    Set<PictureOrientation>? orientations,
    NumRange? duration,
  }) => MediaCriteria(
    kinds: kinds ?? this.kinds,
    livePhoto: livePhoto == null ? this.livePhoto : livePhoto(),
    screenshot: screenshot == null ? this.screenshot : screenshot(),
    edited: edited == null ? this.edited : edited(),
    formats: formats ?? this.formats,
    extensions: extensions ?? this.extensions,
    fileSize: fileSize ?? this.fileSize,
    width: width ?? this.width,
    height: height ?? this.height,
    megapixels: megapixels ?? this.megapixels,
    aspectRatio: aspectRatio ?? this.aspectRatio,
    orientations: orientations ?? this.orientations,
    duration: duration ?? this.duration,
  );

  Object? toJson() => isEmpty
      ? null
      : {
          if (kinds.isNotEmpty) 'kinds': _sorted(kinds.map((kind) => kind.name)),
          if (livePhoto != null) 'livePhoto': livePhoto,
          if (screenshot != null) 'screenshot': screenshot,
          if (edited != null) 'edited': edited,
          if (formats.isNotEmpty) 'formats': _sorted(formats.map((format) => format.name)),
          if (extensions.isNotEmpty) 'extensions': _sorted(extensions),
          if (!fileSize.isEmpty) 'fileSize': fileSize.toJson(),
          if (!width.isEmpty) 'width': width.toJson(),
          if (!height.isEmpty) 'height': height.toJson(),
          if (!megapixels.isEmpty) 'megapixels': megapixels.toJson(),
          if (!aspectRatio.isEmpty) 'aspectRatio': aspectRatio.toJson(),
          if (orientations.isNotEmpty) 'orientations': _sorted(orientations.map((value) => value.name)),
          if (!duration.isEmpty) 'duration': duration.toJson(),
        };

  static MediaCriteria? fromJson(Object? json) {
    if (json == null) {
      return const MediaCriteria();
    }
    if (json is! Map ||
        !_onlyKeys(json, const {
          'kinds',
          'livePhoto',
          'screenshot',
          'edited',
          'formats',
          'extensions',
          'fileSize',
          'width',
          'height',
          'megapixels',
          'aspectRatio',
          'orientations',
          'duration',
        })) {
      return null;
    }
    var valid = true;
    void invalid() => valid = false;
    final kinds = _enumSet(MediaKind.values, json['kinds']);
    final formats = _enumSet(FileFormat.values, json['formats']);
    final orientations = _enumSet(PictureOrientation.values, json['orientations']);
    final extensions = _texts(json['extensions']);
    final fileSize = NumRange.fromJson(json['fileSize']);
    final width = NumRange.fromJson(json['width'], highest: 1e6);
    final height = NumRange.fromJson(json['height'], highest: 1e6);
    final megapixels = NumRange.fromJson(json['megapixels'], highest: 1e6);
    final aspectRatio = NumRange.fromJson(json['aspectRatio'], highest: 1000);
    final duration = NumRange.fromJson(json['duration'], highest: 1e9);
    final livePhoto = _flag(json['livePhoto'], invalid: invalid);
    final screenshot = _flag(json['screenshot'], invalid: invalid);
    final edited = _flag(json['edited'], invalid: invalid);
    if (!valid ||
        kinds == null ||
        formats == null ||
        orientations == null ||
        extensions == null ||
        fileSize == null ||
        width == null ||
        height == null ||
        megapixels == null ||
        aspectRatio == null ||
        duration == null ||
        extensions.any((extension) => !RegExp(r'^[a-z0-9]{1,10}$').hasMatch(extension))) {
      return null;
    }
    return MediaCriteria(
      kinds: kinds,
      livePhoto: livePhoto,
      screenshot: screenshot,
      edited: edited,
      formats: formats,
      extensions: extensions.toSet(),
      fileSize: fileSize,
      width: width,
      height: height,
      megapixels: megapixels,
      aspectRatio: aspectRatio,
      orientations: orientations,
      duration: duration,
    );
  }

  @override
  bool operator ==(Object other) =>
      other is MediaCriteria &&
      const SetEquality<MediaKind>().equals(other.kinds, kinds) &&
      other.livePhoto == livePhoto &&
      other.screenshot == screenshot &&
      other.edited == edited &&
      const SetEquality<FileFormat>().equals(other.formats, formats) &&
      const SetEquality<String>().equals(other.extensions, extensions) &&
      other.fileSize == fileSize &&
      other.width == width &&
      other.height == height &&
      other.megapixels == megapixels &&
      other.aspectRatio == aspectRatio &&
      const SetEquality<PictureOrientation>().equals(other.orientations, orientations) &&
      other.duration == duration;

  @override
  int get hashCode => Object.hash(
    const SetEquality<MediaKind>().hash(kinds),
    livePhoto,
    screenshot,
    edited,
    const SetEquality<FileFormat>().hash(formats),
    const SetEquality<String>().hash(extensions),
    fileSize,
    width,
    height,
    megapixels,
    aspectRatio,
    const SetEquality<PictureOrientation>().hash(orientations),
    duration,
  );
}

// ---------------------------------------------------------------------------------------------
// Camera and EXIF
// ---------------------------------------------------------------------------------------------

@immutable
class CameraCriteria {
  final Set<String> makes;
  final Set<String> models;
  final Set<String> lenses;
  final NumRange iso;

  /// f-number.
  final NumRange aperture;

  /// Millimetres.
  final NumRange focalLength;

  /// Exposure time in seconds (1/250 s is 0.004).
  final NumRange exposure;

  /// true: only assets that name a camera; false: only assets that do not.
  final bool? hasCameraInfo;

  const CameraCriteria({
    this.makes = const {},
    this.models = const {},
    this.lenses = const {},
    this.iso = NumRange.none,
    this.aperture = NumRange.none,
    this.focalLength = NumRange.none,
    this.exposure = NumRange.none,
    this.hasCameraInfo,
  });

  bool get isEmpty =>
      makes.isEmpty &&
      models.isEmpty &&
      lenses.isEmpty &&
      iso.isEmpty &&
      aperture.isEmpty &&
      focalLength.isEmpty &&
      exposure.isEmpty &&
      hasCameraInfo == null;

  CameraCriteria copyWith({
    Set<String>? makes,
    Set<String>? models,
    Set<String>? lenses,
    NumRange? iso,
    NumRange? aperture,
    NumRange? focalLength,
    NumRange? exposure,
    bool? Function()? hasCameraInfo,
  }) => CameraCriteria(
    makes: makes ?? this.makes,
    models: models ?? this.models,
    lenses: lenses ?? this.lenses,
    iso: iso ?? this.iso,
    aperture: aperture ?? this.aperture,
    focalLength: focalLength ?? this.focalLength,
    exposure: exposure ?? this.exposure,
    hasCameraInfo: hasCameraInfo == null ? this.hasCameraInfo : hasCameraInfo(),
  );

  Object? toJson() => isEmpty
      ? null
      : {
          if (makes.isNotEmpty) 'makes': _sorted(makes),
          if (models.isNotEmpty) 'models': _sorted(models),
          if (lenses.isNotEmpty) 'lenses': _sorted(lenses),
          if (!iso.isEmpty) 'iso': iso.toJson(),
          if (!aperture.isEmpty) 'aperture': aperture.toJson(),
          if (!focalLength.isEmpty) 'focalLength': focalLength.toJson(),
          if (!exposure.isEmpty) 'exposure': exposure.toJson(),
          if (hasCameraInfo != null) 'hasCameraInfo': hasCameraInfo,
        };

  static CameraCriteria? fromJson(Object? json) {
    if (json == null) {
      return const CameraCriteria();
    }
    if (json is! Map ||
        !_onlyKeys(json, const {
          'makes',
          'models',
          'lenses',
          'iso',
          'aperture',
          'focalLength',
          'exposure',
          'hasCameraInfo',
        })) {
      return null;
    }
    var valid = true;
    final makes = _texts(json['makes']);
    final models = _texts(json['models']);
    final lenses = _texts(json['lenses']);
    final iso = NumRange.fromJson(json['iso'], highest: 1e8);
    final aperture = NumRange.fromJson(json['aperture'], highest: 1000);
    final focalLength = NumRange.fromJson(json['focalLength'], highest: 1e5);
    final exposure = NumRange.fromJson(json['exposure'], highest: 1e6);
    final hasCameraInfo = _flag(json['hasCameraInfo'], invalid: () => valid = false);
    if (!valid ||
        makes == null ||
        models == null ||
        lenses == null ||
        iso == null ||
        aperture == null ||
        focalLength == null ||
        exposure == null) {
      return null;
    }
    return CameraCriteria(
      makes: makes.toSet(),
      models: models.toSet(),
      lenses: lenses.toSet(),
      iso: iso,
      aperture: aperture,
      focalLength: focalLength,
      exposure: exposure,
      hasCameraInfo: hasCameraInfo,
    );
  }

  @override
  bool operator ==(Object other) =>
      other is CameraCriteria &&
      const SetEquality<String>().equals(other.makes, makes) &&
      const SetEquality<String>().equals(other.models, models) &&
      const SetEquality<String>().equals(other.lenses, lenses) &&
      other.iso == iso &&
      other.aperture == aperture &&
      other.focalLength == focalLength &&
      other.exposure == exposure &&
      other.hasCameraInfo == hasCameraInfo;

  @override
  int get hashCode => Object.hash(
    const SetEquality<String>().hash(makes),
    const SetEquality<String>().hash(models),
    const SetEquality<String>().hash(lenses),
    iso,
    aperture,
    focalLength,
    exposure,
    hasCameraInfo,
  );
}

// ---------------------------------------------------------------------------------------------
// Albums and organisation
// ---------------------------------------------------------------------------------------------

@immutable
class OrganisationCriteria {
  /// true: only favourites; false: only assets that are not favourites. Favourites
  /// are personal: a partner's asset is never a favourite of this account.
  final bool? favourite;

  /// true: in at least one album this account can see; false: in none of them.
  final bool? inAnyAlbum;

  /// In at least one of these albums.
  final List<NamedRef> albumsAny;

  /// In none of these albums.
  final List<NamedRef> albumsNone;

  /// true: only assets that are part of a stack; false: only assets that are not.
  final bool? stacked;

  /// true: only assets with a description; false: only assets without one.
  final bool? hasDescription;

  /// Stars, 1 to 5. An unrated asset never matches a range.
  final NumRange rating;

  const OrganisationCriteria({
    this.favourite,
    this.inAnyAlbum,
    this.albumsAny = const [],
    this.albumsNone = const [],
    this.stacked,
    this.hasDescription,
    this.rating = NumRange.none,
  });

  bool get isEmpty =>
      favourite == null &&
      inAnyAlbum == null &&
      albumsAny.isEmpty &&
      albumsNone.isEmpty &&
      stacked == null &&
      hasDescription == null &&
      rating.isEmpty;

  /// The IDs of every album named here, to include or to exclude.
  Set<String> get albumIds => {for (final album in albumsAny) album.id, for (final album in albumsNone) album.id};

  /// The same conditions with each album under its name in [current] (album ID
  /// to name). An album that is not in [current] keeps the name it was saved with.
  OrganisationCriteria withAlbumNames(Map<String, String> current) {
    List<NamedRef> renamed(List<NamedRef> albums) => [
      for (final album in albums) NamedRef(id: album.id, name: current[album.id] ?? album.name),
    ];
    return copyWith(albumsAny: renamed(albumsAny), albumsNone: renamed(albumsNone));
  }

  OrganisationCriteria copyWith({
    bool? Function()? favourite,
    bool? Function()? inAnyAlbum,
    List<NamedRef>? albumsAny,
    List<NamedRef>? albumsNone,
    bool? Function()? stacked,
    bool? Function()? hasDescription,
    NumRange? rating,
  }) => OrganisationCriteria(
    favourite: favourite == null ? this.favourite : favourite(),
    inAnyAlbum: inAnyAlbum == null ? this.inAnyAlbum : inAnyAlbum(),
    albumsAny: albumsAny ?? this.albumsAny,
    albumsNone: albumsNone ?? this.albumsNone,
    stacked: stacked == null ? this.stacked : stacked(),
    hasDescription: hasDescription == null ? this.hasDescription : hasDescription(),
    rating: rating ?? this.rating,
  );

  Object? toJson() => isEmpty
      ? null
      : {
          if (favourite != null) 'favourite': favourite,
          if (inAnyAlbum != null) 'inAnyAlbum': inAnyAlbum,
          if (albumsAny.isNotEmpty) 'albumsAny': _refsJson(albumsAny),
          if (albumsNone.isNotEmpty) 'albumsNone': _refsJson(albumsNone),
          if (stacked != null) 'stacked': stacked,
          if (hasDescription != null) 'hasDescription': hasDescription,
          if (!rating.isEmpty) 'rating': rating.toJson(),
        };

  static OrganisationCriteria? fromJson(Object? json) {
    if (json == null) {
      return const OrganisationCriteria();
    }
    if (json is! Map ||
        !_onlyKeys(json, const {
          'favourite',
          'inAnyAlbum',
          'albumsAny',
          'albumsNone',
          'stacked',
          'hasDescription',
          'rating',
        })) {
      return null;
    }
    var valid = true;
    void invalid() => valid = false;
    final favourite = _flag(json['favourite'], invalid: invalid);
    final inAnyAlbum = _flag(json['inAnyAlbum'], invalid: invalid);
    final stacked = _flag(json['stacked'], invalid: invalid);
    final hasDescription = _flag(json['hasDescription'], invalid: invalid);
    final albumsAny = NamedRef.listFromJson(json['albumsAny']);
    final albumsNone = NamedRef.listFromJson(json['albumsNone']);
    final rating = NumRange.fromJson(json['rating'], lowest: 1, highest: 5);
    if (!valid || albumsAny == null || albumsNone == null || rating == null) {
      return null;
    }
    return OrganisationCriteria(
      favourite: favourite,
      inAnyAlbum: inAnyAlbum,
      albumsAny: albumsAny,
      albumsNone: albumsNone,
      stacked: stacked,
      hasDescription: hasDescription,
      rating: rating,
    );
  }

  @override
  bool operator ==(Object other) =>
      other is OrganisationCriteria &&
      other.favourite == favourite &&
      other.inAnyAlbum == inAnyAlbum &&
      _sameRefs(other.albumsAny, albumsAny) &&
      _sameRefs(other.albumsNone, albumsNone) &&
      other.stacked == stacked &&
      other.hasDescription == hasDescription &&
      other.rating == rating;

  @override
  int get hashCode =>
      Object.hash(favourite, inAnyAlbum, _refsHash(albumsAny), _refsHash(albumsNone), stacked, hasDescription, rating);
}

// ---------------------------------------------------------------------------------------------
// Everything together
// ---------------------------------------------------------------------------------------------

/// One condition that is switched on, for the "active filters" row. [index]
/// tells apart several conditions of the same kind (dates).
@immutable
class ActiveFilter {
  final AdvancedFilterKey key;
  final int index;

  const ActiveFilter(this.key, [this.index = 0]);

  @override
  bool operator ==(Object other) => other is ActiveFilter && other.key == key && other.index == index;

  @override
  int get hashCode => Object.hash(key, index);

  @override
  String toString() => 'ActiveFilter(${key.name}${index == 0 ? '' : ' #$index'})';
}

enum AdvancedFilterKey {
  includeTerms,
  excludeTerms,
  peopleAny,
  peopleNone,
  peopleOnlySelected,
  faces,
  date,
  countries,
  states,
  cities,
  hasGps,
  near,
  kinds,
  livePhoto,
  screenshot,
  edited,
  formats,
  extensions,
  fileSize,
  width,
  height,
  megapixels,
  aspectRatio,
  orientations,
  duration,
  makes,
  models,
  lenses,
  iso,
  aperture,
  focalLength,
  exposure,
  hasCameraInfo,
  favourite,
  inAnyAlbum,
  albumsAny,
  albumsNone,
  stacked,
  hasDescription,
  rating,
}

@immutable
class AdvancedCriteria {
  final KeywordCriteria keywords;
  final PeopleCriteria people;

  /// Every entry must hold.
  final List<DateFilter> dates;
  final LocationCriteria location;
  final MediaCriteria media;
  final CameraCriteria camera;
  final OrganisationCriteria organisation;

  const AdvancedCriteria({
    this.keywords = const KeywordCriteria(),
    this.people = const PeopleCriteria(),
    this.dates = const [],
    this.location = const LocationCriteria(),
    this.media = const MediaCriteria(),
    this.camera = const CameraCriteria(),
    this.organisation = const OrganisationCriteria(),
  });

  static const none = AdvancedCriteria();

  bool get isEmpty =>
      keywords.isEmpty &&
      people.isEmpty &&
      dates.isEmpty &&
      location.isEmpty &&
      media.isEmpty &&
      camera.isEmpty &&
      organisation.isEmpty;

  AdvancedCriteria copyWith({
    KeywordCriteria? keywords,
    PeopleCriteria? people,
    List<DateFilter>? dates,
    LocationCriteria? location,
    MediaCriteria? media,
    CameraCriteria? camera,
    OrganisationCriteria? organisation,
  }) => AdvancedCriteria(
    keywords: keywords ?? this.keywords,
    people: people ?? this.people,
    dates: dates ?? this.dates,
    location: location ?? this.location,
    media: media ?? this.media,
    camera: camera ?? this.camera,
    organisation: organisation ?? this.organisation,
  );

  /// Every condition that is switched on, in the order the filter sheet lists them.
  List<ActiveFilter> get active => [
    if (keywords.include.isNotEmpty) const ActiveFilter(AdvancedFilterKey.includeTerms),
    if (keywords.exclude.isNotEmpty) const ActiveFilter(AdvancedFilterKey.excludeTerms),
    if (people.any.isNotEmpty) const ActiveFilter(AdvancedFilterKey.peopleAny),
    if (people.none.isNotEmpty) const ActiveFilter(AdvancedFilterKey.peopleNone),
    if (people.onlySelected) const ActiveFilter(AdvancedFilterKey.peopleOnlySelected),
    if (people.faces != null) const ActiveFilter(AdvancedFilterKey.faces),
    for (var i = 0; i < dates.length; i++) ActiveFilter(AdvancedFilterKey.date, i),
    if (location.countries.isNotEmpty) const ActiveFilter(AdvancedFilterKey.countries),
    if (location.states.isNotEmpty) const ActiveFilter(AdvancedFilterKey.states),
    if (location.cities.isNotEmpty) const ActiveFilter(AdvancedFilterKey.cities),
    if (location.hasGps != null) const ActiveFilter(AdvancedFilterKey.hasGps),
    if (location.near != null) const ActiveFilter(AdvancedFilterKey.near),
    if (media.kinds.isNotEmpty) const ActiveFilter(AdvancedFilterKey.kinds),
    if (media.livePhoto != null) const ActiveFilter(AdvancedFilterKey.livePhoto),
    if (media.screenshot != null) const ActiveFilter(AdvancedFilterKey.screenshot),
    if (media.edited != null) const ActiveFilter(AdvancedFilterKey.edited),
    if (media.formats.isNotEmpty) const ActiveFilter(AdvancedFilterKey.formats),
    if (media.extensions.isNotEmpty) const ActiveFilter(AdvancedFilterKey.extensions),
    if (!media.fileSize.isEmpty) const ActiveFilter(AdvancedFilterKey.fileSize),
    if (!media.width.isEmpty) const ActiveFilter(AdvancedFilterKey.width),
    if (!media.height.isEmpty) const ActiveFilter(AdvancedFilterKey.height),
    if (!media.megapixels.isEmpty) const ActiveFilter(AdvancedFilterKey.megapixels),
    if (!media.aspectRatio.isEmpty) const ActiveFilter(AdvancedFilterKey.aspectRatio),
    if (media.orientations.isNotEmpty) const ActiveFilter(AdvancedFilterKey.orientations),
    if (!media.duration.isEmpty) const ActiveFilter(AdvancedFilterKey.duration),
    if (camera.makes.isNotEmpty) const ActiveFilter(AdvancedFilterKey.makes),
    if (camera.models.isNotEmpty) const ActiveFilter(AdvancedFilterKey.models),
    if (camera.lenses.isNotEmpty) const ActiveFilter(AdvancedFilterKey.lenses),
    if (!camera.iso.isEmpty) const ActiveFilter(AdvancedFilterKey.iso),
    if (!camera.aperture.isEmpty) const ActiveFilter(AdvancedFilterKey.aperture),
    if (!camera.focalLength.isEmpty) const ActiveFilter(AdvancedFilterKey.focalLength),
    if (!camera.exposure.isEmpty) const ActiveFilter(AdvancedFilterKey.exposure),
    if (camera.hasCameraInfo != null) const ActiveFilter(AdvancedFilterKey.hasCameraInfo),
    if (organisation.favourite != null) const ActiveFilter(AdvancedFilterKey.favourite),
    if (organisation.inAnyAlbum != null) const ActiveFilter(AdvancedFilterKey.inAnyAlbum),
    if (organisation.albumsAny.isNotEmpty) const ActiveFilter(AdvancedFilterKey.albumsAny),
    if (organisation.albumsNone.isNotEmpty) const ActiveFilter(AdvancedFilterKey.albumsNone),
    if (organisation.stacked != null) const ActiveFilter(AdvancedFilterKey.stacked),
    if (organisation.hasDescription != null) const ActiveFilter(AdvancedFilterKey.hasDescription),
    if (!organisation.rating.isEmpty) const ActiveFilter(AdvancedFilterKey.rating),
  ];

  int get activeCount => active.length;

  /// These criteria with one condition switched off.
  AdvancedCriteria without(ActiveFilter filter) {
    switch (filter.key) {
      case AdvancedFilterKey.includeTerms:
        return copyWith(keywords: keywords.copyWith(include: const []));
      case AdvancedFilterKey.excludeTerms:
        return copyWith(keywords: keywords.copyWith(exclude: const []));
      case AdvancedFilterKey.peopleAny:
        return copyWith(people: people.copyWith(any: const []));
      case AdvancedFilterKey.peopleNone:
        return copyWith(people: people.copyWith(none: const []));
      case AdvancedFilterKey.peopleOnlySelected:
        return copyWith(people: people.copyWith(onlySelected: false));
      case AdvancedFilterKey.faces:
        return copyWith(people: people.copyWith(faces: () => null));
      case AdvancedFilterKey.date:
        return copyWith(
          dates: [
            for (var i = 0; i < dates.length; i++)
              if (i != filter.index) dates[i],
          ],
        );
      case AdvancedFilterKey.countries:
        return copyWith(location: location.copyWith(countries: const {}));
      case AdvancedFilterKey.states:
        return copyWith(location: location.copyWith(states: const {}));
      case AdvancedFilterKey.cities:
        return copyWith(location: location.copyWith(cities: const {}));
      case AdvancedFilterKey.hasGps:
        return copyWith(location: location.copyWith(hasGps: () => null));
      case AdvancedFilterKey.near:
        return copyWith(location: location.copyWith(near: () => null));
      case AdvancedFilterKey.kinds:
        return copyWith(media: media.copyWith(kinds: const {}));
      case AdvancedFilterKey.livePhoto:
        return copyWith(media: media.copyWith(livePhoto: () => null));
      case AdvancedFilterKey.screenshot:
        return copyWith(media: media.copyWith(screenshot: () => null));
      case AdvancedFilterKey.edited:
        return copyWith(media: media.copyWith(edited: () => null));
      case AdvancedFilterKey.formats:
        return copyWith(media: media.copyWith(formats: const {}));
      case AdvancedFilterKey.extensions:
        return copyWith(media: media.copyWith(extensions: const {}));
      case AdvancedFilterKey.fileSize:
        return copyWith(media: media.copyWith(fileSize: NumRange.none));
      case AdvancedFilterKey.width:
        return copyWith(media: media.copyWith(width: NumRange.none));
      case AdvancedFilterKey.height:
        return copyWith(media: media.copyWith(height: NumRange.none));
      case AdvancedFilterKey.megapixels:
        return copyWith(media: media.copyWith(megapixels: NumRange.none));
      case AdvancedFilterKey.aspectRatio:
        return copyWith(media: media.copyWith(aspectRatio: NumRange.none));
      case AdvancedFilterKey.orientations:
        return copyWith(media: media.copyWith(orientations: const {}));
      case AdvancedFilterKey.duration:
        return copyWith(media: media.copyWith(duration: NumRange.none));
      case AdvancedFilterKey.makes:
        return copyWith(camera: camera.copyWith(makes: const {}));
      case AdvancedFilterKey.models:
        return copyWith(camera: camera.copyWith(models: const {}));
      case AdvancedFilterKey.lenses:
        return copyWith(camera: camera.copyWith(lenses: const {}));
      case AdvancedFilterKey.iso:
        return copyWith(camera: camera.copyWith(iso: NumRange.none));
      case AdvancedFilterKey.aperture:
        return copyWith(camera: camera.copyWith(aperture: NumRange.none));
      case AdvancedFilterKey.focalLength:
        return copyWith(camera: camera.copyWith(focalLength: NumRange.none));
      case AdvancedFilterKey.exposure:
        return copyWith(camera: camera.copyWith(exposure: NumRange.none));
      case AdvancedFilterKey.hasCameraInfo:
        return copyWith(camera: camera.copyWith(hasCameraInfo: () => null));
      case AdvancedFilterKey.favourite:
        return copyWith(organisation: organisation.copyWith(favourite: () => null));
      case AdvancedFilterKey.inAnyAlbum:
        return copyWith(organisation: organisation.copyWith(inAnyAlbum: () => null));
      case AdvancedFilterKey.albumsAny:
        return copyWith(organisation: organisation.copyWith(albumsAny: const []));
      case AdvancedFilterKey.albumsNone:
        return copyWith(organisation: organisation.copyWith(albumsNone: const []));
      case AdvancedFilterKey.stacked:
        return copyWith(organisation: organisation.copyWith(stacked: () => null));
      case AdvancedFilterKey.hasDescription:
        return copyWith(organisation: organisation.copyWith(hasDescription: () => null));
      case AdvancedFilterKey.rating:
        return copyWith(organisation: organisation.copyWith(rating: NumRange.none));
    }
  }

  Map<String, Object?> toJson() => {
    if (!keywords.isEmpty) 'keywords': keywords.toJson(),
    if (!people.isEmpty) 'people': people.toJson(),
    if (dates.isNotEmpty) 'dates': [for (final date in dates) date.toJson()],
    if (!location.isEmpty) 'location': location.toJson(),
    if (!media.isEmpty) 'media': media.toJson(),
    if (!camera.isEmpty) 'camera': camera.toJson(),
    if (!organisation.isEmpty) 'organisation': organisation.toJson(),
  };

  /// Parses stored or imported criteria. Returns null when any part is invalid:
  /// a search that silently ignored a damaged condition would show too much.
  static AdvancedCriteria? fromJson(Object? json) {
    if (json == null) {
      return none;
    }
    if (json is! Map ||
        !_onlyKeys(json, const {'keywords', 'people', 'dates', 'location', 'media', 'camera', 'organisation'})) {
      return null;
    }
    final keywords = KeywordCriteria.fromJson(json['keywords']);
    final people = PeopleCriteria.fromJson(json['people']);
    final location = LocationCriteria.fromJson(json['location']);
    final media = MediaCriteria.fromJson(json['media']);
    final camera = CameraCriteria.fromJson(json['camera']);
    final organisation = OrganisationCriteria.fromJson(json['organisation']);
    final rawDates = json['dates'] ?? const <Object?>[];
    if (keywords == null ||
        people == null ||
        location == null ||
        media == null ||
        camera == null ||
        organisation == null ||
        rawDates is! List ||
        rawDates.length > 20) {
      return null;
    }
    final dates = <DateFilter>[];
    for (final raw in rawDates) {
      final date = DateFilter.fromJson(raw);
      if (date == null) {
        return null;
      }
      dates.add(date);
    }
    return AdvancedCriteria(
      keywords: keywords,
      people: people,
      dates: dates,
      location: location,
      media: media,
      camera: camera,
      organisation: organisation,
    );
  }

  @override
  bool operator ==(Object other) =>
      other is AdvancedCriteria &&
      other.keywords == keywords &&
      other.people == people &&
      const ListEquality<DateFilter>().equals(other.dates, dates) &&
      other.location == location &&
      other.media == media &&
      other.camera == camera &&
      other.organisation == organisation;

  @override
  int get hashCode => Object.hash(
    keywords,
    people,
    const ListEquality<DateFilter>().hash(dates),
    location,
    media,
    camera,
    organisation,
  );
}
