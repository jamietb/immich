// The saved searches the compatibility tests are built around: one that uses
// every kind of condition a search can have, a plain one, and one without text.

import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/person.model.dart';
import 'package:immich_mobile/domain/models/tag.model.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/collections/smart_collection.model.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/date_criterion.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/utils/option.dart';

const goldenAccount = 'https://photos.example/api|user-owner';
const goldenOtherAccount = 'https://photos.example/api|user-other';

final goldenCreated = DateTime.utc(2026, 12, 4, 13, 2, 11);
final goldenUpdated = DateTime.utc(2026, 12, 5, 8, 30);

/// Every part of the upstream search filter that a search can hold together with smart text.
SearchFilter everyBaseFilter() => emptySearchFilter().copyWith(
  context: 'cats on a sofa',
  language: 'en',
  people: {const Person(id: 'person-ada', name: 'Ada')},
  tags: {const Tag(id: 'tag-pets', value: 'pets')},
  location: const SearchLocationFilter(country: 'France', state: 'Brittany', city: 'Brest'),
  camera: const SearchCameraFilter(make: 'Apple', model: 'iPhone 15 Pro'),
  date: SearchDateFilter(takenAfter: DateTime.utc(2020, 1, 1), takenBefore: DateTime.utc(2026, 1, 1)),
  rating: const SearchRatingFilter(rating: Option.some(4)),
  display: const SearchDisplayFilters(isNotInAlbum: false, isArchive: true, isFavorite: true),
  mediaType: AssetType.video,
);

/// Every advanced condition there is, each with a value.
AdvancedCriteria everyAdvancedCondition() => AdvancedCriteria(
  keywords: const KeywordCriteria(include: ['holiday', 'beach house'], includeMatch: TermMatch.all, exclude: ['draft']),
  people: const PeopleCriteria(
    any: [
      NamedRef(id: 'person-ada', name: 'Ada'),
      NamedRef(id: 'person-ben', name: 'Ben'),
    ],
    none: [NamedRef(id: 'person-cy', name: 'Cy')],
    onlySelected: true,
    faces: FacePresence.recognised,
  ),
  dates: [
    const DateFilter(field: DateField.taken, criterion: PresetDate(RelativeDatePreset.last30Days)),
    const DateFilter(field: DateField.uploaded, criterion: RollingDate(6, RollingUnit.weeks)),
    DateFilter(
      field: DateField.modified,
      criterion: FixedDates(start: DateTime(2024, 3, 1), end: DateTime(2024, 9, 30)),
    ),
    const DateFilter(field: DateField.taken, criterion: OnThisDay()),
    DateFilter(
      field: DateField.taken,
      criterion: CalendarDates(years: const [2019, 2021], months: const [7, 8]),
    ),
  ],
  location: const LocationCriteria(
    countries: {'France', 'Japan'},
    states: {'Brittany'},
    cities: {'Brest', 'Kyoto'},
    hasGps: true,
    near: GeoRadius(latitude: 48.39, longitude: -4.49, kilometres: 25, label: 'Brest'),
  ),
  media: const MediaCriteria(
    kinds: {MediaKind.video, MediaKind.photo},
    livePhoto: false,
    screenshot: false,
    edited: true,
    formats: {FileFormat.jpeg, FileFormat.heic},
    extensions: {'mov', 'mp4'},
    fileSize: NumRange(min: 1048576, max: 524288000),
    width: NumRange(min: 1920),
    height: NumRange(min: 1080),
    megapixels: NumRange(min: 2, max: 48),
    aspectRatio: NumRange(min: 1.7, max: 1.8),
    orientations: {PictureOrientation.landscape},
    duration: NumRange(min: 5, max: 600),
  ),
  camera: const CameraCriteria(
    makes: {'Apple', 'Sony'},
    models: {'iPhone 15 Pro'},
    lenses: {'FE 24-70mm F2.8 GM II'},
    iso: NumRange(min: 100, max: 3200),
    aperture: NumRange(min: 1.8, max: 8),
    focalLength: NumRange(min: 24, max: 70),
    exposure: NumRange(min: 0.001, max: 0.5),
    hasCameraInfo: true,
  ),
  organisation: const OrganisationCriteria(
    favourite: true,
    inAnyAlbum: true,
    albumsAny: [
      NamedRef(id: 'album-holiday', name: 'Holiday 2024'),
      NamedRef(id: 'album-family', name: 'Family'),
    ],
    albumsNone: [NamedRef(id: 'album-work', name: 'Work')],
    stacked: false,
    hasDescription: true,
    rating: NumRange(min: 3, max: 5),
  ),
);

/// The three saved searches of the fixture, as release 002 could hold them.
List<SmartCollection> goldenCollections() => [
  SmartCollection(
    id: '0f1e2d3c-4b5a-4978-8695-a4b3c2d1e0f1',
    name: 'Everything at once',
    query: SkylabQuery(
      base: everyBaseFilter(),
      advanced: everyAdvancedCondition(),
      sort: SearchSort.durationLongest,
    ).canonical,
    libraries: CollectionLibraries.fixed(LibraryScope.custom(const {'user-owner', 'user-partner'})),
    pinned: true,
    coverAssetId: 'asset-cover',
    createdAt: goldenCreated,
    updatedAt: goldenUpdated,
    cache: SmartCollectionCache(
      refreshedAt: goldenUpdated,
      count: 12,
      countIsExact: false,
      previewAssetIds: const ['asset-1', 'asset-2'],
    ),
  ),
  SmartCollection(
    id: '11111111-2222-4333-8444-555555555555',
    name: 'Receipts',
    query: SkylabQuery(base: emptySearchFilter().copyWith(filename: 'receipt')).canonical,
    libraries: const CollectionLibraries.followApp(),
    createdAt: goldenCreated,
    updatedAt: goldenCreated,
  ),
  SmartCollection(
    id: '66666666-7777-4888-8999-aaaaaaaaaaaa',
    name: 'Holiday videos, oldest first',
    query: SkylabQuery(
      base: emptySearchFilter(),
      advanced: const AdvancedCriteria(
        media: MediaCriteria(kinds: {MediaKind.video}),
        organisation: OrganisationCriteria(
          albumsAny: [NamedRef(id: 'album-holiday', name: 'Holiday 2024')],
        ),
      ),
      sort: SearchSort.takenOldest,
    ).canonical,
    libraries: const CollectionLibraries.fixed(LibraryScope.allPartners()),
    createdAt: goldenCreated,
    updatedAt: goldenCreated,
  ),
];

final goldenRelevanceSaved = DateTime.utc(2026, 12, 22, 16, 45);

/// A saved search as release 4.0.1-002 stores it, with everything that release added (SL-005):
/// a smart text in one album, in the libraries of the partners, videos only, strict, at most
/// the 250 best matches, longest first and then best match first, with two results taken out
/// by hand. And a search by picture, with an order of two parts.
List<SmartCollection> goldenRelevanceCollections() => [
  SmartCollection(
    id: '22222222-3333-4444-8555-666666666666',
    name: 'Motorbike videos, longest first',
    query: SkylabQuery(
      base: emptySearchFilter().copyWith(context: 'a motorbike', language: 'en', mediaType: AssetType.video),
      advanced: const AdvancedCriteria(
        organisation: OrganisationCriteria(
          albumsAny: [NamedRef(id: 'album-holiday', name: 'Holiday 2024')],
        ),
      ),
      sort: SearchSort.durationLongest,
      relevance: const RelevanceSettings(preset: RelevancePreset.strict, candidateLimit: 250),
      excluded: const {'asset-not-a-motorbike', 'asset-a-bicycle'},
    ).canonical,
    libraries: const CollectionLibraries.fixed(LibraryScope.allPartners()),
    pinned: true,
    createdAt: goldenRelevanceSaved,
    updatedAt: goldenRelevanceSaved,
  ),
  SmartCollection(
    id: '77777777-8888-4999-8aaa-bbbbbbbbbbbb',
    name: 'Like the picture of the harbour',
    query: SkylabQuery(
      base: emptySearchFilter().copyWith(assetId: 'asset-harbour'),
      sort: SearchSort.ratingHighest,
      thenBy: SearchSort.takenOldest,
      relevance: const RelevanceSettings(preset: RelevancePreset.broad, candidateLimit: RelevanceSettings.unlimited),
    ).canonical,
    libraries: const CollectionLibraries.followApp(),
    createdAt: goldenRelevanceSaved,
    updatedAt: goldenRelevanceSaved,
  ),
];

final goldenStrictnessSaved = DateTime.utc(2026, 12, 23, 18, 30);

/// Saved searches as release 4.0.1-003 stores them, with the two kinds of relevance setting
/// that release added: a strictness of one's own (a position on the scale, here between Broad
/// and Balanced, with a limit) and a number of best matches.
List<SmartCollection> goldenStrictnessCollections() => [
  SmartCollection(
    id: '33333333-4444-4555-8666-777777777777',
    name: 'Dogs, a little looser than balanced',
    query: SkylabQuery(
      base: emptySearchFilter().copyWith(context: 'a dog', language: 'en'),
      sort: SearchSort.takenNewest,
      relevance: const RelevanceSettings.custom(5, candidateLimit: 1000),
    ).canonical,
    libraries: const CollectionLibraries.followApp(),
    createdAt: goldenStrictnessSaved,
    updatedAt: goldenStrictnessSaved,
  ),
  SmartCollection(
    id: '88888888-9999-4aaa-8bbb-cccccccccccc',
    name: 'The fifty best sunsets',
    query: SkylabQuery(
      base: emptySearchFilter().copyWith(context: 'a sunset over the sea'),
      relevance: const RelevanceSettings.bestMatches(50),
      excluded: const {'asset-a-lamp'},
    ).canonical,
    libraries: const CollectionLibraries.followApp(),
    pinned: true,
    createdAt: goldenStrictnessSaved,
    updatedAt: goldenStrictnessSaved,
  ),
];
