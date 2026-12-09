// What the simulator tests share for comparing the app with `expectations.json`
// (written by `skylab/test-env/expectations.py` from the server's own data):
// turning a filter of that file into the app's own query.

import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/date_criterion.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';

NumRange _range(Object? json) {
  final range = json! as Map;
  if (range.containsKey('equals')) {
    final value = (range['equals'] as num).toDouble();
    return NumRange(min: value, max: value);
  }
  return NumRange(min: (range['min'] as num?)?.toDouble(), max: (range['max'] as num?)?.toDouble());
}

DateTime expectationDay(String text) => DateTime.parse('${text}T00:00:00Z');

/// Turns one filter of `expectations.json` into the app's own query, or returns
/// null for a condition the app does not offer in that form.
SkylabQuery? translateExpectation(Map<String, dynamic> filter, {required String scope, required DateTime today}) {
  if (scope == 'trash') {
    return null;
  }
  var base = emptySearchFilter();
  var advanced = AdvancedCriteria.none;
  if (scope == 'archive') {
    base = base.copyWith(display: const SearchDisplayFilters(isNotInAlbum: false, isArchive: true, isFavorite: false));
  }

  AdvancedCriteria media(MediaCriteria Function(MediaCriteria media) change) =>
      advanced.copyWith(media: change(advanced.media));
  AdvancedCriteria camera(CameraCriteria Function(CameraCriteria camera) change) =>
      advanced.copyWith(camera: change(advanced.camera));
  AdvancedCriteria location(LocationCriteria Function(LocationCriteria location) change) =>
      advanced.copyWith(location: change(advanced.location));
  AdvancedCriteria organisation(OrganisationCriteria Function(OrganisationCriteria organisation) change) =>
      advanced.copyWith(organisation: change(advanced.organisation));
  AdvancedCriteria taken(DateCriterion criterion) => advanced.copyWith(
    dates: [
      ...advanced.dates,
      DateFilter(criterion: criterion),
    ],
  );
  String text(Object? json) => (json! as Map)['equals'] as String;

  for (final MapEntry(:key, :value) in filter.entries) {
    switch (key) {
      case 'type':
        advanced = media((m) => m.copyWith(kinds: {value == 'VIDEO' ? MediaKind.video : MediaKind.photo}));
      case 'extensionIn':
        advanced = media((m) => m.copyWith(extensions: (value as List).cast<String>().toSet()));
      case 'megapixels':
        advanced = media((m) => m.copyWith(megapixels: _range(value)));
      case 'width':
        advanced = media((m) => m.copyWith(width: _range(value)));
      case 'height':
        advanced = media((m) => m.copyWith(height: _range(value)));
      case 'orientation':
        advanced = media((m) => m.copyWith(orientations: {PictureOrientation.values.byName(value as String)}));
      case 'aspectRatio':
        final ratio = (value['value'] as num).toDouble();
        final tolerance = (value['tolerance'] as num).toDouble();
        advanced = media(
          (m) => m.copyWith(
            aspectRatio: NumRange(min: ratio - tolerance, max: ratio + tolerance),
          ),
        );
      case 'fileSizeBytes':
        advanced = media((m) => m.copyWith(fileSize: _range(value)));
      case 'durationSeconds':
        advanced = media((m) => m.copyWith(duration: _range(value)));
      case 'make':
        advanced = camera((c) => c.copyWith(makes: {text(value)}));
      case 'model':
        advanced = camera((c) => c.copyWith(models: {text(value)}));
      case 'lensModel':
        advanced = camera((c) => c.copyWith(lenses: {text(value)}));
      case 'iso':
        advanced = camera((c) => c.copyWith(iso: _range(value)));
      case 'fNumber':
        advanced = camera((c) => c.copyWith(aperture: _range(value)));
      case 'focalLength':
        advanced = camera((c) => c.copyWith(focalLength: _range(value)));
      case 'exposureSeconds':
        advanced = camera((c) => c.copyWith(exposure: _range(value)));
      case 'hasCamera':
        advanced = camera((c) => c.copyWith(hasCameraInfo: () => value as bool));
      case 'city':
        advanced = location((l) => l.copyWith(cities: {text(value)}));
      case 'state':
        advanced = location((l) => l.copyWith(states: {text(value)}));
      case 'country':
        advanced = location((l) => l.copyWith(countries: {text(value)}));
      case 'hasGps':
        advanced = location((l) => l.copyWith(hasGps: () => value as bool));
      case 'withinKm':
        advanced = location(
          (l) => l.copyWith(
            near: () => GeoRadius(
              latitude: (value['latitude'] as num).toDouble(),
              longitude: (value['longitude'] as num).toDouble(),
              kilometres: (value['radiusKm'] as num).toDouble(),
            ),
          ),
        );
      case 'takenYear':
        advanced = taken(CalendarDates(years: [value as int]));
      case 'takenMonth':
        advanced = taken(CalendarDates(months: [value as int]));
      case 'takenBeforeYear':
        advanced = taken(FixedDates(end: DateTime.utc((value as int) - 1, 12, 31)));
      case 'takenWithinDays':
        // "today - N days <= taken date <= today": N + 1 calendar days, both ends included.
        advanced = taken(
          FixedDates(
            start: today.subtract(Duration(days: value as int)),
            end: today,
          ),
        );
      case 'onThisDay':
        advanced = taken(const OnThisDay());
      case 'uploadedOnOrAfter':
        advanced = advanced.copyWith(
          dates: [
            ...advanced.dates,
            DateFilter(
              field: DateField.uploaded,
              criterion: FixedDates(start: expectationDay(value as String)),
            ),
          ],
        );
      case 'isFavorite':
        advanced = organisation((o) => o.copyWith(favourite: () => value as bool));
      case 'inAnyAlbum':
        advanced = organisation((o) => o.copyWith(inAnyAlbum: () => value as bool));
      case 'inAlbum':
        advanced = organisation(
          (o) => o.copyWith(
            albumsAny: [NamedRef(id: value['id'] as String, name: value['name'] as String)],
          ),
        );
      case 'albumsAny':
        advanced = organisation(
          (o) => o.copyWith(
            albumsAny: [for (final id in value as List) NamedRef(id: id as String, name: '')],
          ),
        );
      case 'albumsNone':
        advanced = organisation(
          (o) => o.copyWith(
            albumsNone: [for (final id in value as List) NamedRef(id: id as String, name: '')],
          ),
        );
      case 'isStacked':
        advanced = organisation((o) => o.copyWith(stacked: () => value as bool));
      case 'hasDescription':
        advanced = organisation((o) => o.copyWith(hasDescription: () => value as bool));
      case 'rating':
        advanced = organisation((o) => o.copyWith(rating: _range(value)));
      case 'descriptionContains':
        base = base.copyWith(description: value as String);
      case 'fileNameContains':
        base = base.copyWith(filename: value as String);
      case 'likelyScreenshot':
        advanced = media((m) => m.copyWith(screenshot: () => value as bool));
      case 'isLivePhoto':
        advanced = media((m) => m.copyWith(livePhoto: () => value as bool));
      case 'isEdited':
        advanced = media((m) => m.copyWith(edited: () => value as bool));
      case 'not':
        final inner = (value as Map).cast<String, dynamic>();
        if (inner.length != 1) {
          return null;
        }
        final innerValue = inner.values.single;
        switch (inner.keys.single) {
          case 'likelyScreenshot':
            advanced = media((m) => m.copyWith(screenshot: () => !(innerValue as bool)));
          case 'inAlbum':
            advanced = organisation(
              (o) => o.copyWith(
                albumsNone: [NamedRef(id: innerValue['id'] as String, name: innerValue['name'] as String)],
              ),
            );
          case 'fileNameContains':
            // The app's exclusion looks at the file name and the description; the test data
            // has no description with this word, so the two mean the same here.
            advanced = advanced.copyWith(keywords: KeywordCriteria(exclude: [innerValue as String]));
          default:
            return null;
        }
      default:
        return null;
    }
  }
  return SkylabQuery(base: base, advanced: advanced);
}

Future<Set<String>> allMatchingIds(LocalAssetSearch search, LocalSearchRequest request) async {
  final ids = <String>{};
  for (var offset = 0; ; offset += 500) {
    final page = await search.page(request, offset: offset, limit: 500);
    ids.addAll(page.map((asset) => asset.id));
    if (page.length < 500) {
      return ids;
    }
  }
}
