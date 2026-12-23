// SL-002 / SL-003 / SL-004 – searching the app's own database, against a real
// (in-memory) database with one synthetic household in it.
//
// Every expectation is written out as asset IDs. Each one is checked three
// ways: against what the repository returns, against its count, and against a
// second, plain-Dart statement of the rules in this file (`model`), so that a
// wrong expectation and a wrong statement cannot quietly agree.

import 'dart:async';
import 'dart:math' as math;

import 'package:drift/drift.dart' hide isNotNull, isNull;
import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/data/db/main/table/people/asset_face.drift.dart';
import 'package:immich_mobile/data/db/main/table/people/person.drift.dart';
import 'package:immich_mobile/data/db/main/table/remote/asset.drift.dart';
import 'package:immich_mobile/data/db/main/table/remote/exif.drift.dart';
import 'package:immich_mobile/data/db/main/table/remote/stack.drift.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/person.model.dart';
import 'package:immich_mobile/domain/models/tag.model.dart';
import 'package:immich_mobile/domain/models/timeline.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/models/search/search_filter.model.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/date_criterion.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/local_search.repository.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/utils/option.dart';
import 'package:intl/date_symbol_data_local.dart';

import '../../medium/repository_context.dart';

// ---------------------------------------------------------------------------------------------
// The household
// ---------------------------------------------------------------------------------------------

/// The signed-in user.
const me = 'me';

/// Two partners who share their libraries with [me].
const pa = 'partner-a';
const pb = 'partner-b';

/// Someone who used to be a partner. The sharing has ended; the rows are still there.
const former = 'former-partner';

/// Someone whose only asset is in the database because it is in a shared album.
const stranger = 'stranger';

const everyone = {me, pa, pb, former, stranger};

/// The libraries most tests search.
const family = {me, pa, pb};

/// The device's clock when the searches run.
final now = DateTime(2026, 12, 4, 15, 30);

/// A wall-clock time: what the photo itself says, wherever it was taken.
DateTime wall(int year, int month, int day, [int hour = 0, int minute = 0]) =>
    DateTime.utc(year, month, day, hour, minute);

/// A moment on the device's clock.
DateTime device(
  int year, [
  int month = 1,
  int day = 1,
  int hour = 0,
  int minute = 0,
  int second = 0,
  int millisecond = 0,
]) => DateTime(year, month, day, hour, minute, second, millisecond);

class Place {
  final String city;
  final String state;
  final String country;
  final double latitude;
  final double longitude;

  const Place(this.city, this.state, this.country, this.latitude, this.longitude);
}

const lisbon = Place('Lisbon', 'Lisboa', 'Portugal', 38.7223, -9.1393);
const berlin = Place('Berlin', 'Berlin', 'Germany', 52.52, 13.405);
const taveuni = Place('Taveuni', 'Northern', 'Fiji', -16.9, 179.95);
const potsdam = Place('Potsdam', 'Brandenburg', 'Germany', 52.39, 13.06);
const oslo = Place('Oslo', 'Oslo', 'Norway', 59.91, 10.75);

/// An EXIF row.
class Ex {
  final String? make;
  final String? model;
  final String? lens;
  final int? iso;
  final double? f;
  final double? mm;
  final String? exposure;
  final int? bytes;
  final String? city;
  final String? state;
  final String? country;
  final double? latitude;
  final double? longitude;
  final String? description;
  final int? rating;

  Ex({
    this.make,
    this.model,
    this.lens,
    this.iso,
    this.f,
    this.mm,
    this.exposure,
    this.bytes,
    Place? place,
    String? city,
    double? latitude,
    double? longitude,
    this.description,
    this.rating,
  }) : city = city ?? place?.city,
       state = place?.state,
       country = place?.country,
       latitude = latitude ?? place?.latitude,
       longitude = longitude ?? place?.longitude;
}

const appleLens = 'iPhone 15 Pro back triple camera 6.86mm f/1.78';

Ex iphone15({
  int? iso,
  String? exposure,
  int? bytes,
  Place? place,
  double? latitude,
  double? longitude,
  String? description,
  int? rating,
}) => Ex(
  make: 'Apple',
  model: 'iPhone 15 Pro',
  lens: appleLens,
  f: 1.78,
  mm: 6.86,
  iso: iso,
  exposure: exposure,
  bytes: bytes,
  place: place,
  latitude: latitude,
  longitude: longitude,
  description: description,
  rating: rating,
);

Ex canon(
  String lens, {
  double? f,
  double? mm,
  int? iso,
  String? exposure,
  int? bytes,
  Place? place,
  double? latitude,
  double? longitude,
  String? description,
  int? rating,
}) => Ex(
  make: 'Canon',
  model: 'EOS R5',
  lens: lens,
  f: f,
  mm: mm,
  iso: iso,
  exposure: exposure,
  bytes: bytes,
  place: place,
  latitude: latitude,
  longitude: longitude,
  description: description,
  rating: rating,
);

Ex sony({int? bytes}) => Ex(
  make: 'Sony',
  model: 'ILCE-7M4',
  lens: 'FE 24-70mm F2.8 GM II',
  iso: 6400,
  f: 4.0,
  mm: 24,
  exposure: '2',
  bytes: bytes,
  place: berlin,
  latitude: 52.53,
  longitude: 13.38,
  rating: 3,
);

/// An asset row and, with [exif], its EXIF row.
class Fx {
  final String id;
  final String owner;
  final String name;

  /// The wall-clock time the asset was taken: its date in the timeline.
  final DateTime taken;

  /// The moment it was taken. Without it: [taken], as if the photo were taken in UTC.
  final DateTime? takenAt;
  final AssetType type;
  final (int, int)? size;
  final int? durationMs;

  /// On the device's clock. Without it: noon on the day the asset was taken.
  final DateTime? uploaded;
  final bool neverUploaded;

  /// On the device's clock. Without it: the upload.
  final DateTime? modified;
  final bool favourite;
  final bool edited;
  final String? live;
  final String? stack;
  final AssetVisibility visibility;
  final bool trashed;

  /// No timeline day (and no local date-time) is known.
  final bool undated;
  final Ex? exif;

  const Fx(
    this.id,
    this.owner,
    this.name,
    this.taken, {
    this.takenAt,
    this.type = AssetType.image,
    this.size,
    this.durationMs,
    this.uploaded,
    this.neverUploaded = false,
    this.modified,
    this.favourite = false,
    this.edited = false,
    this.live,
    this.stack,
    this.visibility = AssetVisibility.timeline,
    this.trashed = false,
    this.undated = false,
    this.exif,
  });

  DateTime get created => takenAt ?? taken;

  DateTime get _noon => DateTime(taken.year, taken.month, taken.day, 12);

  DateTime? get uploadedAt => neverUploaded ? null : (uploaded ?? _noon).toUtc();

  DateTime get modifiedAt => (modified ?? uploaded ?? _noon).toUtc();

  int? get width => size?.$1;

  int? get height => size?.$2;

  /// The day the timeline shows the asset under.
  String? get day => undated
      ? null
      : '${taken.year.toString().padLeft(4, '0')}-${taken.month.toString().padLeft(2, '0')}-${taken.day.toString().padLeft(2, '0')}';

  bool get listed => !trashed && visibility == AssetVisibility.timeline;

  @override
  String toString() => id;
}

final fixtures = <Fx>[
  // --- mine ---
  Fx(
    'me-beach',
    me,
    'IMG_0001.HEIC',
    wall(2026, 12, 4, 10),
    size: (4032, 3024),
    uploaded: device(2026, 12, 4, 11),
    favourite: true,
    exif: iphone15(
      iso: 80,
      exposure: '1/125',
      bytes: 2500000,
      place: lisbon,
      description: 'Beach day with Anna',
      rating: 5,
    ),
  ),
  Fx(
    'me-city',
    me,
    'IMG_0002.jpg',
    wall(2026, 12, 3, 18),
    size: (3024, 4032),
    // The first moment of today.
    uploaded: device(2026, 12, 4),
    exif: iphone15(
      iso: 400,
      exposure: '1/60',
      bytes: 3100000,
      place: berlin,
      description: 'Berlin at night',
      rating: 3,
    ),
  ),
  Fx(
    'me-square',
    me,
    'DSC_1000.JPG',
    wall(2026, 11, 30, 23, 30),
    // Taken two hours west of Greenwich: late on the 30th there, already the next day and month in UTC.
    takenAt: DateTime.utc(2026, 12, 1, 1, 30),
    size: (2000, 2000),
    // The last millisecond of yesterday.
    uploaded: device(2026, 12, 3, 23, 59, 59, 999),
    exif: canon(
      'RF24-70mm F2.8 L IS USM',
      f: 2.8,
      mm: 50,
      iso: 100,
      exposure: '0.5',
      bytes: 8000000,
      place: berlin,
      latitude: 52.5,
      longitude: 13.4,
    ),
  ),
  Fx(
    'me-raw',
    me,
    'DSC_1001.dng',
    wall(2025, 12, 4, 8),
    size: (8192, 5464),
    uploaded: device(2026, 11, 30, 23, 59),
    stack: 'st-me',
    exif: canon(
      'RF85mm F1.2 L USM',
      f: 1.2,
      mm: 85,
      iso: 3200,
      exposure: '1/8000',
      bytes: 45000000,
      description: 'RAW portrait of Ben',
      rating: 4,
    ),
  ),
  Fx(
    'me-raw-jpg',
    me,
    'DSC_1001.jpg',
    wall(2025, 12, 4, 8),
    size: (8192, 5464),
    stack: 'st-me',
    exif: canon('RF85mm F1.2 L USM', f: 1.2, mm: 85, iso: 3200, exposure: '1/8000', bytes: 12000000, rating: 4),
  ),
  Fx(
    'me-screenshot',
    me,
    'Screenshot 2026-11-15 at 10.00.00.png',
    wall(2026, 11, 15, 10),
    size: (1170, 2532),
    exif: Ex(bytes: 900000),
  ),
  // A PNG whose EXIF row names no camera (an empty make counts as none).
  Fx(
    'me-diagram',
    me,
    'diagram.PNG',
    wall(2026, 10, 1, 9),
    size: (800, 600),
    exif: Ex(make: '', bytes: 150000),
  ),
  Fx(
    'me-scan',
    me,
    'scan_100%_final.png',
    wall(2026, 9, 10, 9),
    size: (2480, 3508),
    exif: Ex(
      make: 'Epson',
      model: 'Perfection V600',
      exposure: 'auto',
      bytes: 5000000,
      description: r'Scanned at 100% scale_factor C:\scans',
    ),
  ),
  Fx(
    'me-video-long',
    me,
    'VID_0001.MOV',
    wall(2026, 12, 1, 0, 30),
    type: AssetType.video,
    size: (3840, 2160),
    durationMs: 125000,
    // The first moment of this month.
    uploaded: device(2026, 12),
    exif: Ex(
      make: 'Apple',
      model: 'iPhone 15 Pro',
      bytes: 600000000,
      place: lisbon,
      latitude: 38.72,
      longitude: -9.14,
      description: 'Surfing video',
    ),
  ),
  Fx(
    'me-video-short',
    me,
    'Screenshot clip.mp4',
    wall(2026, 8, 20, 14),
    type: AssetType.video,
    size: (1920, 1080),
    durationMs: 12345,
    exif: Ex(bytes: 20000000),
  ),
  Fx(
    'me-live',
    me,
    'IMG_0003.HEIC',
    wall(2024, 2, 29, 12),
    size: (3024, 4032),
    live: 'me-live-motion',
    exif: Ex(make: 'Apple', model: 'iPhone 12', bytes: 2000000, place: berlin, rating: 1),
  ),
  Fx(
    'me-live-motion',
    me,
    'IMG_0003.MOV',
    wall(2024, 2, 29, 12),
    type: AssetType.video,
    size: (1080, 1920),
    durationMs: 3000,
    visibility: AssetVisibility.hidden,
    exif: Ex(make: 'HiddenCam', city: 'Hiddenville'),
  ),
  Fx(
    'me-edited',
    me,
    'IMG_0004.jpg',
    wall(2023, 12, 4, 7),
    size: (3000, 2000),
    edited: true,
    modified: device(2026, 12, 3, 9),
    // A description of nothing but white space is no description.
    exif: Ex(make: 'Apple', model: 'iPhone 12', bytes: 1800000, description: ' \t\n ', rating: 2),
  ),
  // No EXIF row, no sizes, never uploaded as far as the database knows.
  Fx('me-noexif', me, 'old_scan.jpg', wall(2019, 6, 15, 12), neverUploaded: true, modified: device(2026, 12, 4, 8)),
  Fx('me-audio', me, 'voice.m4a', wall(2026, 7, 1, 8), type: AssetType.audio, durationMs: 30000),
  Fx('me-other', me, 'notes.pdf', wall(2026, 7, 2, 8), type: AssetType.other),
  Fx(
    'me-trashed',
    me,
    'IMG_0005.jpg',
    wall(2026, 12, 4, 9),
    size: (4032, 3024),
    favourite: true,
    trashed: true,
    exif: iphone15(bytes: 2400000, place: lisbon, description: 'Beach day in the bin', rating: 5),
  ),
  Fx(
    'me-archived',
    me,
    'IMG_0006.jpg',
    wall(2026, 12, 2, 9),
    size: (4032, 3024),
    favourite: true,
    visibility: AssetVisibility.archive,
    exif: iphone15(bytes: 2700000, place: berlin, description: 'Archived Berlin', rating: 4),
  ),
  Fx(
    'me-locked',
    me,
    'IMG_0007.jpg',
    wall(2026, 12, 2, 10),
    visibility: AssetVisibility.locked,
    exif: Ex(make: 'LockedCam', city: 'Lockedville'),
  ),
  // Either side of the date line, 10 km apart.
  Fx(
    'me-fiji',
    me,
    'IMG_0008.jpg',
    wall(2026, 5, 5, 10),
    size: (4000, 3000),
    favourite: true,
    exif: iphone15(bytes: 2200000, place: taveuni, description: 'Frühstück in Österreich'),
  ),
  Fx(
    'me-fiji-east',
    me,
    'IMG_0009.jpg',
    wall(2026, 5, 6, 10),
    size: (4000, 3000),
    exif: iphone15(bytes: 2300000, latitude: -16.9, longitude: -179.95),
  ),
  Fx('me-unnamed', me, 'face_unnamed.jpg', wall(2022, 3, 1, 10), size: (1000, 1500)),
  Fx('me-noperson', me, 'face_noperson.jpg', wall(2022, 3, 2, 10), size: (1000, 1500)),
  Fx('me-invisible', me, 'face_invisible.png', wall(2022, 3, 3, 10)),
  Fx('me-deletedface', me, 'face_deleted.jpg', wall(2022, 3, 4, 10)),
  // Half a position is no position. The name has no extension.
  Fx('me-halfgps', me, 'halfgps', wall(2022, 3, 5, 10), exif: Ex(latitude: 10, exposure: 'f/2')),
  // No timeline day. The name looks like an extension but has none.
  Fx('me-nogroup', me, 'jpg', wall(2021, 1, 1, 12), undated: true),

  // --- partner A ---
  Fx(
    'pa-beach',
    pa,
    'IMG_0001.HEIC',
    wall(2026, 12, 4, 10, 5),
    size: (4032, 3024),
    uploaded: device(2026, 12, 4, 23, 59),
    exif: Ex(
      make: 'Apple',
      model: 'iPhone 14',
      bytes: 2600000,
      place: lisbon,
      latitude: 38.70,
      longitude: -9.20,
      description: 'Beach day with Anna',
      rating: 5,
    ),
  ),
  Fx(
    'pa-video',
    pa,
    'VID_0001.MOV',
    wall(2026, 12, 2, 16),
    type: AssetType.video,
    size: (3840, 2160),
    durationMs: 90000,
    exif: Ex(make: 'Apple', model: 'iPhone 14', bytes: 700000000),
  ),
  Fx(
    'pa-sony',
    pa,
    'DSC00042.ARW',
    wall(2026, 11, 30, 12),
    size: (7008, 4672),
    stack: 'st-pa',
    exif: sony(bytes: 30000000),
  ),
  Fx(
    'pa-sony-jpg',
    pa,
    'DSC00042.JPG',
    wall(2026, 11, 30, 12),
    size: (7008, 4672),
    stack: 'st-pa',
    exif: sony(bytes: 9000000),
  ),
  Fx(
    'pa-archived',
    pa,
    'pa_archive.jpg',
    wall(2026, 11, 1, 10),
    visibility: AssetVisibility.archive,
    exif: Ex(make: 'ArchivedCam', city: 'Archiveville'),
  ),
  Fx(
    'pa-trashed',
    pa,
    'pa_trash.jpg',
    wall(2026, 11, 2, 10),
    trashed: true,
    exif: Ex(make: 'TrashedCam', city: 'Trashtown'),
  ),
  // Called a screenshot, although a phone signed it.
  Fx(
    'pa-screenshot',
    pa,
    'Screenshot_20261120-101010.png',
    wall(2026, 11, 20, 10, 10),
    size: (1080, 2400),
    exif: Ex(make: 'samsung', model: 'SM-S918B', bytes: 700000),
  ),

  // --- partner B ---
  Fx(
    'pb-berlin',
    pb,
    'berlin_trip.jpg',
    wall(2026, 6, 10, 15),
    size: (6240, 4160),
    exif: Ex(
      make: 'FUJIFILM',
      model: 'X-T5',
      lens: 'XF33mmF1.4 R LM WR',
      iso: 125,
      f: 1.4,
      mm: 33,
      exposure: '1/2000',
      bytes: 14000000,
      place: berlin,
      latitude: 52.51,
      longitude: 13.39,
      description: 'Trip to Berlin',
    ),
  ),
  // The first moment of this year.
  Fx('pb-noexif', pb, 'pb_old.jpeg', wall(2018, 1, 20, 11), size: (1600, 1200), uploaded: device(2026)),
  Fx(
    'pb-video',
    pb,
    'holiday.mp4',
    wall(2026, 6, 11, 15),
    type: AssetType.video,
    size: (1920, 1080),
    durationMs: 60000,
    exif: Ex(bytes: 500000000),
  ),
  // A PNG with a model but no make, no height and an exposure nobody can compute; uploaded in the last second of
  // last year.
  Fx(
    'pb-odd',
    pb,
    'weird.png',
    wall(2020, 5, 5, 10),
    size: (100, 0),
    uploaded: device(2025, 12, 31, 23, 59, 59),
    exif: Ex(model: 'Pinhole', exposure: '1/0'),
  ),

  // --- the former partner: the same pictures as mine, and must never show ---
  Fx(
    'former-beach',
    former,
    'IMG_0001.HEIC',
    wall(2026, 12, 4, 10, 10),
    size: (4032, 3024),
    uploaded: device(2026, 12, 4, 12),
    exif: iphone15(
      iso: 80,
      exposure: '1/125',
      bytes: 2500000,
      place: lisbon,
      description: 'Beach day with Anna',
      rating: 5,
    ),
  ),
  Fx(
    'former-video',
    former,
    'VID_0001.MOV',
    wall(2026, 12, 1, 1),
    type: AssetType.video,
    size: (3840, 2160),
    durationMs: 200000,
    exif: Ex(make: 'Apple', model: 'iPhone 15 Pro', bytes: 900000000),
  ),
  Fx(
    'former-potsdam',
    former,
    'potsdam.tiff',
    wall(2026, 6, 10, 16),
    size: (5000, 4000),
    exif: Ex(
      make: 'Leica',
      model: 'Q3',
      lens: 'Summilux 28 f/1.7 ASPH.',
      iso: 200,
      f: 1.7,
      mm: 28,
      exposure: '1/500',
      bytes: 60000000,
      place: potsdam,
      description: 'Trip to Potsdam',
      rating: 4,
    ),
  ),

  // --- the stranger ---
  Fx(
    'stranger-party',
    stranger,
    'party.jpg',
    wall(2026, 6, 10, 20),
    size: (3000, 4000),
    exif: Ex(
      make: 'Nokia',
      model: 'G42',
      iso: 800,
      f: 1.8,
      bytes: 4000000,
      place: oslo,
      description: 'Trip party',
      rating: 2,
    ),
  ),
];

final byId = {for (final fx in fixtures) fx.id: fx};

class Face {
  final String asset;
  final String? person;
  final bool visible;
  final bool deleted;

  const Face(this.asset, this.person, {this.visible = true, this.deleted = false});

  /// Whether the face counts: shown, and not removed.
  bool get seen => visible && !deleted;
}

const anna = NamedRef(id: 'p-anna', name: 'Anna');
const ben = NamedRef(id: 'p-ben', name: 'Ben');
const nameless = NamedRef(id: 'p-unnamed', name: '');
const ghost = NamedRef(id: 'p-ghost', name: 'Ghost');

/// Person, owner, name.
const people = [
  ('p-anna', me, 'Anna'),
  ('p-ben', me, 'Ben'),
  ('p-unnamed', me, ' '),
  // Only ever on faces and assets that do not count.
  ('p-ghost', me, 'Ghost'),
  ('p-carl', former, 'Carl'),
  ('p-dora', stranger, 'Dora'),
];

const faces = [
  Face('me-beach', 'p-anna'),
  Face('me-beach', 'p-ben', visible: false),
  Face('me-beach', 'p-ghost', visible: false),
  // The same person twice: metadata and face detection both found her.
  Face('me-city', 'p-anna'),
  Face('me-city', 'p-anna'),
  Face('me-city', 'p-ben'),
  Face('me-city', 'p-ghost', deleted: true),
  Face('me-raw', 'p-ben'),
  Face('me-raw', null),
  Face('me-live', 'p-anna'),
  Face('me-trashed', 'p-anna'),
  Face('me-trashed', 'p-ghost'),
  Face('me-archived', 'p-anna'),
  Face('me-archived', 'p-ghost'),
  Face('me-unnamed', 'p-unnamed'),
  Face('me-noperson', null),
  Face('me-invisible', 'p-anna', visible: false),
  Face('me-deletedface', 'p-anna', deleted: true),
  // Rows the server would not normally send for someone else's asset.
  Face('pa-beach', 'p-anna'),
  Face('former-beach', 'p-anna'),
  Face('former-potsdam', 'p-carl'),
  Face('stranger-party', 'p-dora'),
];

const holidays = NamedRef(id: 'al-holidays', name: 'Holidays');
const work = NamedRef(id: 'al-work', name: 'Work');
const shared = NamedRef(id: 'al-shared', name: 'Shared trip');

/// Album, owner, assets.
const albums = [
  ('al-holidays', me, ['me-beach', 'me-video-long']),
  ('al-work', me, ['me-square', 'me-raw']),
  ('al-shared', pb, ['pb-berlin', 'stranger-party', 'me-city', 'me-beach']),
];

/// Stack, owner, primary asset.
const stacks = [('st-me', me, 'me-raw'), ('st-pa', pa, 'pa-sony')];

Future<void> seed(MediumRepositoryContext ctx) async {
  final db = ctx.db;
  for (final user in everyone) {
    await ctx.newUser(id: user);
  }
  await ctx.newPartner(sharedById: pa, sharedWithId: me, inTimeline: true);
  await ctx.newPartner(sharedById: pb, sharedWithId: me, inTimeline: false);

  for (final fx in fixtures) {
    await ctx.newRemoteAsset(
      id: fx.id,
      ownerId: fx.owner,
      type: fx.type,
      createdAt: fx.created,
      localDateTime: fx.taken,
      updatedAt: fx.modifiedAt,
      deletedAt: fx.trashed ? DateTime.utc(2026, 12, 1) : null,
      visibility: fx.visibility,
      isFavorite: fx.favourite,
      isEdited: fx.edited,
      livePhotoVideoId: fx.live,
      stackId: fx.stack,
    );
    // What the helper invents or cannot set.
    await (db.update(db.remoteAssetEntity)..where((row) => row.id.equals(fx.id))).write(
      RemoteAssetEntityCompanion(
        name: Value(fx.name),
        width: Value(fx.width),
        height: Value(fx.height),
        durationMs: Value(fx.durationMs),
        uploadedAt: Value(fx.uploadedAt),
        localDateTime: fx.undated ? const Value(null) : const Value.absent(),
        groupDate: fx.undated ? const Value(null) : const Value.absent(),
      ),
    );
    final exif = fx.exif;
    if (exif != null) {
      await db
          .into(db.remoteExifEntity)
          .insert(
            RemoteExifEntityCompanion.insert(
              assetId: fx.id,
              make: Value(exif.make),
              model: Value(exif.model),
              lens: Value(exif.lens),
              iso: Value(exif.iso),
              fNumber: Value(exif.f),
              focalLength: Value(exif.mm),
              exposureTime: Value(exif.exposure),
              fileSize: Value(exif.bytes),
              city: Value(exif.city),
              state: Value(exif.state),
              country: Value(exif.country),
              latitude: Value(exif.latitude),
              longitude: Value(exif.longitude),
              description: Value(exif.description),
              rating: Value(exif.rating),
            ),
          );
    }
  }

  for (final (id, owner, name) in people) {
    await ctx.newPerson(id: id, ownerId: owner, name: name);
  }
  for (final (index, face) in faces.indexed) {
    if (face.person != null && face.seen) {
      await ctx.newFace(assetId: face.asset, personId: face.person);
      continue;
    }
    // The helper always gives a face a person and cannot hide or remove it.
    await db
        .into(db.assetFaceEntity)
        .insert(
          AssetFaceEntityCompanion.insert(
            id: 'face-$index',
            assetId: face.asset,
            personId: Value(face.person),
            imageWidth: 100,
            imageHeight: 100,
            boundingBoxX1: 10,
            boundingBoxY1: 10,
            boundingBoxX2: 20,
            boundingBoxY2: 20,
            sourceType: 'machine-learning',
            isVisible: Value(face.visible),
            deletedAt: Value(face.deleted ? DateTime.utc(2026, 12, 1) : null),
          ),
        );
  }

  for (final (id, owner, assets) in albums) {
    await ctx.newRemoteAlbum(id: id, ownerId: owner);
    for (final asset in assets) {
      await ctx.newRemoteAlbumAsset(albumId: id, assetId: asset);
    }
  }
  for (final (id, owner, primary) in stacks) {
    await db.into(db.stackEntity).insert(StackEntityCompanion.insert(id: id, ownerId: owner, primaryAssetId: primary));
  }
}

// ---------------------------------------------------------------------------------------------
// The rules once more, in plain Dart
// ---------------------------------------------------------------------------------------------

Iterable<Face> seenFaces(String asset) => faces.where((face) => face.asset == asset && face.seen);

Set<String> albumsOf(String asset) => {
  for (final (id, _, assets) in albums)
    if (assets.contains(asset)) id,
};

bool isLikelyScreenshot(Fx fx) {
  final name = fx.name.toLowerCase();
  final noCamera = (fx.exif?.make ?? '').isEmpty && (fx.exif?.model ?? '').isEmpty;
  return fx.type == AssetType.image && (name.contains('screenshot') || (name.endsWith('.png') && noCamera));
}

double? exposureSeconds(String? text) {
  if (text == null) {
    return null;
  }
  final parts = text.trim().split('/');
  final numbers = parts.map(double.tryParse).toList();
  if (numbers.contains(null) || parts.length > 2) {
    return null;
  }
  if (parts.length == 1) {
    return numbers.single;
  }
  return numbers[1] == 0 ? null : numbers[0]! / numbers[1]!;
}

/// Great-circle distance: not the formula the statement uses.
double kilometresBetween(double lat1, double lon1, double lat2, double lon2) {
  double rad(double degrees) => degrees * math.pi / 180;
  final a =
      math.pow(math.sin(rad(lat2 - lat1) / 2), 2) +
      math.cos(rad(lat1)) * math.cos(rad(lat2)) * math.pow(math.sin(rad(lon2 - lon1) / 2), 2);
  return 6371.0 * 2 * math.asin(math.sqrt(a));
}

/// The wall-clock reading of the device's clock at [moment].
DateTime onDeviceClock(DateTime moment) {
  final local = moment.toLocal();
  return DateTime.utc(local.year, local.month, local.day, local.hour, local.minute, local.second, local.millisecond);
}

bool matchesModel(Fx fx, LocalSearchRequest request) {
  final base = request.query.base;
  final advanced = request.query.advanced;
  final exif = fx.exif;
  final name = fx.name.toLowerCase();
  final seen = seenFaces(fx.id).toList();
  final inAlbums = albumsOf(fx.id);

  bool has(String? text, String part) => text != null && text.toLowerCase().contains(part.toLowerCase());
  bool mentions(String term) => has(fx.name, term) || has(exif?.description, term);
  bool shows(String person) => seen.any((face) => face.person == person);
  bool within(NumRange range, num? value) => range.isEmpty || range.contains(value);
  bool oneOf(Set<String> wanted, String? value) => wanted.isEmpty || (value != null && wanted.contains(value));
  bool flag(bool? wanted, bool actual) => wanted == null || wanted == actual;

  if (!request.ownerIds.contains(fx.owner) || fx.trashed) {
    return false;
  }
  if (fx.visibility != (base.display.isArchive ? AssetVisibility.archive : AssetVisibility.timeline)) {
    return false;
  }

  // The upstream filter.
  final checks = <bool>[
    (base.filename ?? '').isEmpty || has(fx.name, base.filename!),
    (base.description ?? '').isEmpty || has(exif?.description, base.description!),
    base.people.every((person) => shows(person.id)),
    base.location.country == null || exif?.country == base.location.country,
    base.location.state == null || exif?.state == base.location.state,
    base.location.city == null || exif?.city == base.location.city,
    base.camera.make == null || exif?.make == base.camera.make,
    base.camera.model == null || exif?.model == base.camera.model,
    base.date.takenAfter == null || !fx.created.isBefore(base.date.takenAfter!),
    base.date.takenBefore == null || !fx.created.isAfter(base.date.takenBefore!),
    switch (base.rating.rating) {
      None() => true,
      Some(:final value) => exif?.rating == value,
    },
    !base.display.isNotInAlbum || inAlbums.isEmpty,
    !base.display.isFavorite || fx.favourite,
    base.mediaType == AssetType.other || fx.type == base.mediaType,
  ];

  // Words.
  final keywords = advanced.keywords;
  if (keywords.include.isNotEmpty) {
    checks.add(
      keywords.includeMatch == TermMatch.all ? keywords.include.every(mentions) : keywords.include.any(mentions),
    );
  }
  checks.add(!keywords.exclude.any(mentions));

  // People.
  final who = advanced.people;
  final selected = {...base.people.map((person) => person.id), ...who.any.map((ref) => ref.id)};
  checks.addAll([
    who.any.isEmpty || who.any.any((ref) => shows(ref.id)),
    !who.none.any((ref) => shows(ref.id)),
    !who.onlySelected || seen.every((face) => face.person == null || selected.contains(face.person)),
    who.faces == null || fx.owner == request.currentUserId,
    switch (who.faces) {
      null => true,
      FacePresence.recognised => seen.any((face) => face.person != null),
      FacePresence.unnamed => seen.any(
        (face) =>
            face.person == null ||
            people.where((person) => person.$1 == face.person).every((person) => person.$3.trim().isEmpty),
      ),
      FacePresence.none => seen.isEmpty,
    },
  ]);

  // Dates.
  for (final filter in advanced.dates) {
    final when = filter.criterion.resolve(request.now);
    final DateTime? reading = switch (filter.field) {
      DateField.taken => fx.undated ? null : DateTime.utc(fx.taken.year, fx.taken.month, fx.taken.day),
      DateField.uploaded => fx.uploadedAt == null ? null : onDeviceClock(fx.uploadedAt!),
      DateField.modified => onDeviceClock(fx.modifiedAt),
    };
    checks.add(reading != null && when.matches(reading));
  }

  // Places.
  final where = advanced.location;
  final hasGps = exif?.latitude != null && exif?.longitude != null;
  final near = where.near;
  checks.addAll([
    oneOf(where.countries, exif?.country),
    oneOf(where.states, exif?.state),
    oneOf(where.cities, exif?.city),
    flag(where.hasGps, hasGps),
    near == null ||
        (hasGps &&
            kilometresBetween(near.latitude, near.longitude, exif!.latitude!, exif.longitude!) <= near.kilometres),
  ]);

  // Media.
  final media = advanced.media;
  final width = fx.width;
  final height = fx.height;
  final extensions = {
    for (final format in media.formats) ...format.extensions,
    // Written by hand they may come with a dot, in capitals or with spaces around them.
    for (final extension in media.extensions) extension.trim().toLowerCase().replaceFirst(RegExp(r'^\.+'), ''),
  }..remove('');
  checks.addAll([
    media.kinds.isEmpty ||
        media.kinds.contains(switch (fx.type) {
          AssetType.image => MediaKind.photo,
          AssetType.video => MediaKind.video,
          AssetType.audio || AssetType.other => MediaKind.other,
        }),
    flag(media.livePhoto, fx.live != null),
    flag(media.screenshot, isLikelyScreenshot(fx)),
    flag(media.edited, fx.edited),
    (media.formats.isEmpty && media.extensions.isEmpty) || extensions.any((extension) => name.endsWith('.$extension')),
    within(media.fileSize, exif?.bytes),
    within(media.width, width),
    within(media.height, height),
    within(media.megapixels, width == null || height == null ? null : width * height / 1e6),
    within(media.aspectRatio, width == null || height == null || height <= 0 ? null : width / height),
    media.orientations.isEmpty ||
        (width != null &&
            height != null &&
            media.orientations.contains(
              height > width
                  ? PictureOrientation.portrait
                  : width > height
                  ? PictureOrientation.landscape
                  : PictureOrientation.square,
            )),
    media.duration.isEmpty ||
        (fx.type == AssetType.video && fx.durationMs != null && media.duration.contains(fx.durationMs! / 1000)),
  ]);

  // Camera.
  final camera = advanced.camera;
  final namesCamera = (exif?.make ?? '').isNotEmpty || (exif?.model ?? '').isNotEmpty;
  checks.addAll([
    oneOf(camera.makes, exif?.make),
    oneOf(camera.models, exif?.model),
    oneOf(camera.lenses, exif?.lens),
    within(camera.iso, exif?.iso),
    within(camera.aperture, exif?.f),
    within(camera.focalLength, exif?.mm),
    within(camera.exposure, exposureSeconds(exif?.exposure)),
    flag(camera.hasCameraInfo, namesCamera),
  ]);

  // Organisation.
  final organisation = advanced.organisation;
  checks.addAll([
    flag(organisation.favourite, fx.favourite),
    flag(organisation.inAnyAlbum, inAlbums.isNotEmpty),
    organisation.albumsAny.isEmpty || organisation.albumsAny.any((ref) => inAlbums.contains(ref.id)),
    !organisation.albumsNone.any((ref) => inAlbums.contains(ref.id)),
    flag(organisation.stacked, fx.stack != null),
    flag(organisation.hasDescription, (exif?.description ?? '').trim().isNotEmpty),
    within(organisation.rating, exif?.rating),
  ]);

  return !checks.contains(false);
}

List<String> model(LocalSearchRequest request) => [
  for (final fx in fixtures)
    if (matchesModel(fx, request)) fx.id,
];

/// Larger first, unknown last.
int descending<T extends Comparable<Object>>(T? a, T? b) {
  if (a == null || b == null) {
    return a == null ? (b == null ? 0 : 1) : -1;
  }
  return b.compareTo(a);
}

/// Smaller first, unknown last.
int ascending<T extends Comparable<Object>>(T? a, T? b) => a == null || b == null ? descending(a, b) : a.compareTo(b);

/// The order every sort ends with: newest first, then the ID.
int newestThenId(Fx a, Fx b) {
  final newest = b.created.compareTo(a.created);
  return newest != 0 ? newest : a.id.compareTo(b.id);
}

/// What a sort field orders by, for one fixture. Null when the asset has no value for it.
Comparable<Object>? sortValue(Fx fx, SortField field) => switch (field) {
  SortField.automatic || SortField.taken => fx.day,
  SortField.uploaded => fx.uploadedAt,
  SortField.modified => fx.modifiedAt,
  SortField.fileName => fx.name.toLowerCase(),
  SortField.fileSize => fx.exif?.bytes,
  SortField.resolution => fx.size == null ? null : fx.width! * fx.height!,
  // A photo has no duration, whether that is stored as 0 or as nothing.
  SortField.duration => (fx.durationMs ?? 0) == 0 ? null : fx.durationMs,
  SortField.rating => fx.exif?.rating,
};

/// The order of a search, stated independently of the SQL: the field in its direction with
/// assets that have no value last either way, then newest first, then the ID. Dates taken are
/// the one exception: within a day the instants follow the direction too.
Comparator<Fx> orderOf(SearchSort sort) {
  int first(Fx a, Fx b) {
    final left = sortValue(a, sort.field);
    final right = sortValue(b, sort.field);
    final order = sort.descending ? descending(left, right) : ascending(left, right);
    if (order != 0 || sort != SearchSort.takenOldest) {
      return order;
    }
    return a.created.compareTo(b.created);
  }

  return (a, b) {
    final order = first(a, b);
    return order != 0 ? order : newestThenId(a, b);
  };
}

List<String> orderedModel(LocalSearchRequest request) {
  final matching = fixtures.where((fx) => matchesModel(fx, request)).toList()
    ..sort(orderOf(request.query.effectiveSort));
  return [for (final fx in matching) fx.id];
}

// ---------------------------------------------------------------------------------------------
// Writing searches
// ---------------------------------------------------------------------------------------------

LocalSearchRequest req(SkylabQuery query, {Set<String> owners = family}) =>
    LocalSearchRequest(query: query, ownerIds: owners, currentUserId: me, now: now);

SkylabQuery basic(SearchFilter Function(SearchFilter filter) change, {SearchSort sort = SearchSort.automatic}) =>
    SkylabQuery(base: change(emptySearchFilter()), sort: sort);

SkylabQuery where({
  SearchFilter? base,
  KeywordCriteria keywords = const KeywordCriteria(),
  PeopleCriteria people = const PeopleCriteria(),
  List<DateFilter> dates = const [],
  LocationCriteria location = const LocationCriteria(),
  MediaCriteria media = const MediaCriteria(),
  CameraCriteria camera = const CameraCriteria(),
  OrganisationCriteria organisation = const OrganisationCriteria(),
  SearchSort sort = SearchSort.automatic,
}) => SkylabQuery(
  base: base ?? emptySearchFilter(),
  advanced: AdvancedCriteria(
    keywords: keywords,
    people: people,
    dates: dates,
    location: location,
    media: media,
    camera: camera,
    organisation: organisation,
  ),
  sort: sort,
);

SkylabQuery taken(DateCriterion criterion) => where(dates: [DateFilter(criterion: criterion)]);

SkylabQuery uploaded(DateCriterion criterion) => where(
  dates: [DateFilter(field: DateField.uploaded, criterion: criterion)],
);

SkylabQuery modified(DateCriterion criterion) => where(
  dates: [DateFilter(field: DateField.modified, criterion: criterion)],
);

Person person(NamedRef ref) => Person(id: ref.id, name: ref.name);

/// Everything the timeline of [owners] lists.
Set<String> listed([Set<String> owners = family]) => {
  for (final fx in fixtures)
    if (fx.listed && owners.contains(fx.owner)) fx.id,
};

/// Everything the timeline of [owners] lists, except [ids] (which must be in it).
Set<String> allBut(Iterable<String> ids, [Set<String> owners = family]) {
  final all = listed(owners);
  expect(all.containsAll(ids), isTrue, reason: 'not all of $ids are listed at all');
  return all.difference(ids.toSet());
}

/// Searches that between them use every condition, for the tests that run "many different queries".
final variety = <String, SkylabQuery>{
  'nothing': SkylabQuery.empty(),
  'file name': basic((f) => f.copyWith(filename: 'img')),
  'file name with wildcard characters': basic((f) => f.copyWith(filename: '_')),
  'description': basic((f) => f.copyWith(description: 'day')),
  'person': basic((f) => f.copyWith(people: {person(anna)})),
  'two people': basic((f) => f.copyWith(people: {person(anna), person(ben)})),
  'country': basic((f) => f.copyWith(location: const SearchLocationFilter(country: 'Germany'))),
  'city': basic((f) => f.copyWith(location: const SearchLocationFilter(city: 'Lisbon'))),
  'make': basic((f) => f.copyWith(camera: const SearchCameraFilter(make: 'Apple'))),
  'model': basic((f) => f.copyWith(camera: const SearchCameraFilter(model: 'EOS R5'))),
  'taken after': basic((f) => f.copyWith(date: SearchDateFilter(takenAfter: DateTime.utc(2026, 6)))),
  'taken before': basic((f) => f.copyWith(date: SearchDateFilter(takenBefore: DateTime.utc(2026)))),
  'unrated': basic((f) => f.copyWith(rating: const SearchRatingFilter(rating: Option.some(null)))),
  'five stars': basic((f) => f.copyWith(rating: const SearchRatingFilter(rating: Option.some(5)))),
  'not in an album': basic(
    (f) => f.copyWith(display: const SearchDisplayFilters(isNotInAlbum: true, isArchive: false, isFavorite: false)),
  ),
  'favourites': basic(
    (f) => f.copyWith(display: const SearchDisplayFilters(isNotInAlbum: false, isArchive: false, isFavorite: true)),
  ),
  'archive': basic(
    (f) => f.copyWith(display: const SearchDisplayFilters(isNotInAlbum: false, isArchive: true, isFavorite: false)),
  ),
  'videos': basic((f) => f.copyWith(mediaType: AssetType.video)),
  'images': basic((f) => f.copyWith(mediaType: AssetType.image)),
  'any word': where(
    keywords: const KeywordCriteria(include: ['beach', 'berlin'], includeMatch: TermMatch.any),
  ),
  'all words': where(keywords: const KeywordCriteria(include: ['beach', 'anna'])),
  'without a word': where(keywords: const KeywordCriteria(exclude: ['img'])),
  'with and without': where(
    keywords: const KeywordCriteria(include: ['day'], exclude: ['anna']),
  ),
  'any of two people': where(people: const PeopleCriteria(any: [anna, ben])),
  'not a person': where(people: const PeopleCriteria(none: [anna])),
  'nobody else': where(people: const PeopleCriteria(any: [anna], onlySelected: true)),
  'nobody recognised': where(people: const PeopleCriteria(onlySelected: true)),
  'recognised faces': where(people: const PeopleCriteria(faces: FacePresence.recognised)),
  'unnamed faces': where(people: const PeopleCriteria(faces: FacePresence.unnamed)),
  'no faces': where(people: const PeopleCriteria(faces: FacePresence.none)),
  'taken this year': taken(const PresetDate(RelativeDatePreset.thisYear)),
  'taken last month': taken(const PresetDate(RelativeDatePreset.lastMonth)),
  'taken in a December': taken(CalendarDates(months: const {12})),
  'taken on this day': taken(const OnThisDay()),
  'taken up to 2022': taken(FixedDates(end: wall(2022, 12, 31))),
  'uploaded this month': uploaded(const PresetDate(RelativeDatePreset.thisMonth)),
  'uploaded today': uploaded(const PresetDate(RelativeDatePreset.today)),
  'uploaded in 2025': uploaded(CalendarDates(years: const {2025})),
  'modified today': modified(const PresetDate(RelativeDatePreset.today)),
  'countries': where(location: const LocationCriteria(countries: {'Germany', 'Fiji'})),
  'cities': where(location: const LocationCriteria(cities: {'Lisbon', 'Potsdam', 'Oslo'})),
  'with a position': where(location: const LocationCriteria(hasGps: true)),
  'without a position': where(location: const LocationCriteria(hasGps: false)),
  'near Berlin': where(
    location: const LocationCriteria(near: GeoRadius(latitude: 52.52, longitude: 13.405, kilometres: 30)),
  ),
  'near the date line': where(
    location: const LocationCriteria(near: GeoRadius(latitude: -16.9, longitude: 179.99, kilometres: 20)),
  ),
  'photos': where(media: const MediaCriteria(kinds: {MediaKind.photo})),
  'videos and other': where(media: const MediaCriteria(kinds: {MediaKind.video, MediaKind.other})),
  'live photos': where(media: const MediaCriteria(livePhoto: true)),
  'no live photos': where(media: const MediaCriteria(livePhoto: false)),
  'screenshots': where(media: const MediaCriteria(screenshot: true)),
  'no screenshots': where(media: const MediaCriteria(screenshot: false)),
  'edited': where(media: const MediaCriteria(edited: true)),
  'unedited': where(media: const MediaCriteria(edited: false)),
  'jpeg and raw': where(media: const MediaCriteria(formats: {FileFormat.jpeg, FileFormat.raw})),
  'extensions': where(media: const MediaCriteria(extensions: {'png', 'mov', 'tiff'})),
  'large files': where(media: const MediaCriteria(fileSize: NumRange(min: 10000000))),
  'small files': where(media: const MediaCriteria(fileSize: NumRange(max: 3000000))),
  'wide': where(media: const MediaCriteria(width: NumRange(min: 4000))),
  'low': where(media: const MediaCriteria(height: NumRange(max: 2000))),
  'megapixels': where(media: const MediaCriteria(megapixels: NumRange(min: 12, max: 33))),
  'aspect ratio': where(media: const MediaCriteria(aspectRatio: NumRange(min: 1.4))),
  'upright or square': where(
    media: const MediaCriteria(orientations: {PictureOrientation.portrait, PictureOrientation.square}),
  ),
  'landscape': where(media: const MediaCriteria(orientations: {PictureOrientation.landscape})),
  'long videos': where(media: const MediaCriteria(duration: NumRange(min: 60))),
  'makes': where(camera: const CameraCriteria(makes: {'Apple', 'Leica', 'Nokia'})),
  'models': where(camera: const CameraCriteria(models: {'EOS R5', 'Q3'})),
  'lenses': where(camera: const CameraCriteria(lenses: {appleLens})),
  'iso': where(camera: const CameraCriteria(iso: NumRange(min: 100, max: 800))),
  'aperture': where(camera: const CameraCriteria(aperture: NumRange(max: 1.8))),
  'focal length': where(camera: const CameraCriteria(focalLength: NumRange(min: 24))),
  'exposure': where(camera: const CameraCriteria(exposure: NumRange(max: 0.01))),
  'names a camera': where(camera: const CameraCriteria(hasCameraInfo: true)),
  'names no camera': where(camera: const CameraCriteria(hasCameraInfo: false)),
  'favourite': where(organisation: const OrganisationCriteria(favourite: true)),
  'not favourite': where(organisation: const OrganisationCriteria(favourite: false)),
  'in an album': where(organisation: const OrganisationCriteria(inAnyAlbum: true)),
  'in no album': where(organisation: const OrganisationCriteria(inAnyAlbum: false)),
  'in one of two albums': where(organisation: const OrganisationCriteria(albumsAny: [holidays, shared])),
  'not in an album of two': where(organisation: const OrganisationCriteria(albumsNone: [work, shared])),
  'stacked': where(organisation: const OrganisationCriteria(stacked: true)),
  'not stacked': where(organisation: const OrganisationCriteria(stacked: false)),
  'described': where(organisation: const OrganisationCriteria(hasDescription: true)),
  'not described': where(organisation: const OrganisationCriteria(hasDescription: false)),
  'rated': where(organisation: const OrganisationCriteria(rating: NumRange(min: 3))),
};

/// [a] and [b] together: every condition of both. Where both set the same part, [b] wins.
SkylabQuery both(SkylabQuery a, SkylabQuery b) {
  final empty = emptySearchFilter();
  final x = a.base;
  final y = b.base;
  final m = a.advanced;
  final n = b.advanced;
  return SkylabQuery(
    base: empty.copyWith(
      filename: y.filename ?? x.filename,
      description: y.description ?? x.description,
      people: {...x.people, ...y.people},
      location: y.location == empty.location ? x.location : y.location,
      camera: y.camera == empty.camera ? x.camera : y.camera,
      date: y.date == empty.date ? x.date : y.date,
      rating: y.rating == empty.rating ? x.rating : y.rating,
      display: y.display == empty.display ? x.display : y.display,
      mediaType: y.mediaType == empty.mediaType ? x.mediaType : y.mediaType,
    ),
    advanced: AdvancedCriteria(
      keywords: n.keywords.isEmpty ? m.keywords : n.keywords,
      people: n.people.isEmpty ? m.people : n.people,
      dates: [...m.dates, ...n.dates],
      location: n.location.isEmpty ? m.location : n.location,
      media: n.media.isEmpty ? m.media : n.media,
      camera: n.camera.isEmpty ? m.camera : n.camera,
      organisation: n.organisation.isEmpty ? m.organisation : n.organisation,
    ),
  );
}

void main() {
  late MediumRepositoryContext ctx;
  late DriftLocalAssetSearch sut;

  setUpAll(() async {
    await initializeDateFormatting();
  });

  setUp(() async {
    ctx = MediumRepositoryContext();
    sut = DriftLocalAssetSearch(ctx.db);
    await seed(ctx);
  });

  tearDown(() async {
    await ctx.dispose();
  });

  Future<List<RemoteAsset>> everything(LocalSearchRequest request) => sut.page(request, offset: 0, limit: 100000);

  Future<List<String>> idsOf(SkylabQuery query, {Set<String> owners = family}) async => [
    for (final asset in await everything(req(query, owners: owners))) asset.id,
  ];

  /// [query] finds exactly [expected] in the libraries of [owners].
  Future<void> expectFound(SkylabQuery query, Iterable<String> expected, {Set<String> owners = family}) async {
    final request = req(query, owners: owners);
    final found = await everything(request);
    final ids = [for (final asset in found) asset.id];
    expect(ids.toSet(), hasLength(ids.length), reason: 'an asset is listed twice: $ids');
    expect(ids, unorderedEquals(expected));
    expect({for (final asset in found) asset.ownerId}.difference(owners), isEmpty);
    expect(await sut.count(request), expected.length, reason: 'the count');
    expect(model(request), unorderedEquals(expected), reason: 'the rules as written in this file');
  }

  group('the household', () {
    test('is what the tests assume', () {
      expect(listed({me}), hasLength(23));
      expect(listed({pa}), {'pa-beach', 'pa-video', 'pa-sony', 'pa-sony-jpg', 'pa-screenshot'});
      expect(listed({pb}), {'pb-berlin', 'pb-noexif', 'pb-video', 'pb-odd'});
      expect(listed({former}), {'former-beach', 'former-video', 'former-potsdam'});
      expect(listed({stranger}), {'stranger-party'});
      expect(listed(), hasLength(32));
    });

    test('a row comes back as the asset it is', () async {
      final asset = (await everything(req(basic((f) => f.copyWith(filename: 'VID_0001')), owners: {me}))).single;
      final fx = byId['me-video-long']!;
      expect(asset.id, 'me-video-long');
      expect(asset.ownerId, me);
      expect(asset.name, 'VID_0001.MOV');
      expect(asset.type, AssetType.video);
      expect(asset.createdAt, fx.created);
      expect(asset.updatedAt, fx.modifiedAt);
      expect(asset.uploadedAt, fx.uploadedAt);
      expect(asset.width, 3840);
      expect(asset.height, 2160);
      expect(asset.durationMs, 125000);
      expect(asset.isFavorite, isFalse);
      expect(asset.visibility, AssetVisibility.timeline);
      expect(asset.deletedAt, isNull);
    });
  });

  group('owner isolation', () {
    test('an empty search lists the chosen libraries and nothing else', () async {
      await expectFound(SkylabQuery.empty(), listed());
      await expectFound(SkylabQuery.empty(), listed({me}), owners: {me});
      await expectFound(SkylabQuery.empty(), listed({pa, pb}), owners: {pa, pb});
    });

    test('without owners nothing is found', () async {
      for (final query in variety.values) {
        final request = req(query, owners: const {});
        expect(await sut.page(request, offset: 0, limit: 100), isEmpty);
        expect(await sut.count(request), 0);
        expect(await sut.filterIds(request, byId.keys), isEmpty);
        final timeline = sut.timeline(request, groupBy: GroupAssetsBy.day, origin: TimelineOrigin.search);
        expect(await timeline.bucketSource().first, isEmpty);
        expect(await timeline.assetSource(0, 100), isEmpty);
      }
      expect((await sut.facets(const {})).makes, isEmpty);
      expect((await sut.facets(const {})).extensions, isEmpty);
      expect(await sut.places(const {}), isEmpty);
      expect(await sut.personIdsIn(const {}), isEmpty);
    });

    test('an owner that does not exist finds nothing', () async {
      await expectFound(SkylabQuery.empty(), const [], owners: {'nobody'});
    });

    test('the former partner and the stranger appear only when asked for by ID', () async {
      await expectFound(SkylabQuery.empty(), ['former-beach', 'former-video', 'former-potsdam'], owners: {former});
      await expectFound(SkylabQuery.empty(), ['stranger-party'], owners: {stranger});
      await expectFound(SkylabQuery.empty(), listed(everyone), owners: everyone);
      expect(listed(everyone), hasLength(36));
    });

    test('pictures that are the same in every library are told apart by owner', () async {
      final sameEverywhere = where(
        base: emptySearchFilter().copyWith(
          filename: 'IMG_0001.HEIC',
          description: 'Beach day with Anna',
          people: {person(anna)},
          location: const SearchLocationFilter(city: 'Lisbon'),
          rating: const SearchRatingFilter(rating: Option.some(5)),
        ),
        camera: const CameraCriteria(makes: {'Apple'}),
      );
      await expectFound(sameEverywhere, ['me-beach'], owners: {me});
      await expectFound(sameEverywhere, ['pa-beach'], owners: {pa});
      await expectFound(sameEverywhere, ['me-beach', 'pa-beach']);
      await expectFound(sameEverywhere, const [], owners: {pb});
      await expectFound(sameEverywhere, ['former-beach'], owners: {former});
      await expectFound(sameEverywhere, ['me-beach', 'pa-beach', 'former-beach'], owners: {me, pa, former});
    });

    test('an asset of a stranger stays out although it is in a shared album', () async {
      final inSharedAlbum = where(organisation: const OrganisationCriteria(albumsAny: [shared]));
      await expectFound(inSharedAlbum, ['pb-berlin', 'me-city', 'me-beach']);
      await expectFound(inSharedAlbum, ['pb-berlin', 'me-city', 'me-beach', 'stranger-party'], owners: everyone);
    });

    test('every kind of search keeps to the owners it was given', () async {
      const ownerSets = [
        {me},
        {pa},
        {pb},
        {me, pa},
        family,
        {former},
        {stranger},
        {me, former},
        {pb, stranger},
        everyone,
      ];
      for (final MapEntry(key: name, value: query) in variety.entries) {
        for (final owners in ownerSets) {
          final request = req(query, owners: owners);
          final found = await everything(request);
          final reason = '"$name" for $owners';
          expect({for (final asset in found) asset.ownerId}.difference(owners), isEmpty, reason: reason);
          expect([for (final asset in found) asset.id], unorderedEquals(model(request)), reason: reason);
          expect(await sut.count(request), found.length, reason: reason);
          expect(await sut.filterIds(request, byId.keys), {for (final asset in found) asset.id}, reason: reason);
        }
      }
    });

    test('every kind of search finds something somewhere, so the test above is not vacuous', () async {
      for (final MapEntry(key: name, value: query) in variety.entries) {
        expect(await idsOf(query, owners: everyone), isNotEmpty, reason: name);
      }
    });

    test('combined searches keep to their owners and agree with the rules', () async {
      final random = math.Random(20261204);
      final queries = variety.values.toList();
      final users = everyone.toList();
      for (var i = 0; i < 600; i++) {
        var query = queries[random.nextInt(queries.length)];
        for (var extra = random.nextInt(3); extra > 0; extra--) {
          query = both(query, queries[random.nextInt(queries.length)]);
        }
        final owners = {
          for (final user in users)
            if (random.nextBool()) user,
        };
        final request = req(query, owners: owners);
        final found = await everything(request);
        final reason = '${query.toJson()} for $owners';
        expect({for (final asset in found) asset.ownerId}.difference(owners), isEmpty, reason: reason);
        expect([for (final asset in found) asset.id], unorderedEquals(model(request)), reason: reason);
        expect(await sut.count(request), found.length, reason: reason);
      }
    });
  });

  group('upstream filter', () {
    test('file name: contains, whatever the case', () async {
      const expected = ['me-beach', 'me-city', 'me-live', 'me-edited', 'me-fiji', 'me-fiji-east', 'pa-beach'];
      await expectFound(basic((f) => f.copyWith(filename: 'img_000')), expected);
      await expectFound(basic((f) => f.copyWith(filename: 'IMG_000')), expected);
      await expectFound(basic((f) => f.copyWith(filename: 'vid_0001.mov')), ['me-video-long', 'pa-video']);
      // The description is not searched.
      await expectFound(basic((f) => f.copyWith(filename: 'berlin')), ['pb-berlin']);
      await expectFound(basic((f) => f.copyWith(filename: 'no such file')), const []);
    });

    test('description: contains, whatever the case; no description or no EXIF row never matches', () async {
      await expectFound(basic((f) => f.copyWith(description: 'berlin')), ['me-city', 'pb-berlin']);
      await expectFound(basic((f) => f.copyWith(description: 'BEACH DAY')), ['me-beach', 'pa-beach']);
      // The file name is not searched.
      await expectFound(basic((f) => f.copyWith(description: 'img')), const []);
      await expectFound(basic((f) => f.copyWith(description: 'trip')), ['pb-berlin']);
    });

    test('an empty text is no condition', () async {
      await expectFound(basic((f) => f.copyWith(filename: '', description: '')), listed());
    });

    test('smart text, similar asset, text recognition, tags and language are left to the server', () async {
      final serverOnly = basic(
        (f) => f.copyWith(
          context: 'a dog on a beach',
          assetId: 'no-such-asset',
          ocr: 'receipt',
          language: 'de',
          tags: {const Tag(id: 'tag-1', value: 'nature')},
        ),
      );
      await expectFound(serverOnly, listed());
      await expectFound(basic((f) => f.copyWith(context: 'a dog on a beach', mediaType: AssetType.video)), [
        'me-video-long',
        'me-video-short',
        'pa-video',
        'pb-video',
      ]);
    });

    test('people: all of them, by a face that is shown and not removed', () async {
      await expectFound(basic((f) => f.copyWith(people: {person(anna)})), [
        'me-beach',
        'me-city',
        'me-live',
        'pa-beach',
      ]);
      await expectFound(basic((f) => f.copyWith(people: {person(ben)})), ['me-city', 'me-raw']);
      // On me-beach Ben's face is hidden.
      await expectFound(basic((f) => f.copyWith(people: {person(anna), person(ben)})), ['me-city']);
      // Only on hidden or removed faces, or on assets that are not listed.
      await expectFound(basic((f) => f.copyWith(people: {person(ghost)})), const []);
      await expectFound(
        basic(
          (f) => f.copyWith(
            people: {const Person(id: 'p-nobody', name: 'Nobody')},
          ),
        ),
        const [],
      );
    });

    test('country, state and city: exact', () async {
      const germany = ['me-city', 'me-square', 'me-live', 'pa-sony', 'pa-sony-jpg', 'pb-berlin'];
      await expectFound(basic((f) => f.copyWith(location: const SearchLocationFilter(country: 'Germany'))), germany);
      await expectFound(
        basic(
          (f) => f.copyWith(
            location: const SearchLocationFilter(country: 'Germany', city: 'Berlin'),
          ),
        ),
        germany,
      );
      await expectFound(basic((f) => f.copyWith(location: const SearchLocationFilter(state: 'Lisboa'))), [
        'me-beach',
        'me-video-long',
        'pa-beach',
      ]);
      await expectFound(basic((f) => f.copyWith(location: const SearchLocationFilter(city: 'Taveuni'))), ['me-fiji']);
      await expectFound(
        basic(
          (f) => f.copyWith(
            location: const SearchLocationFilter(country: 'Germany', city: 'Lisbon'),
          ),
        ),
        const [],
      );
      await expectFound(basic((f) => f.copyWith(location: const SearchLocationFilter(country: 'germany'))), const []);
      await expectFound(basic((f) => f.copyWith(location: const SearchLocationFilter(country: 'German'))), const []);
    });

    test('camera make and model: exact', () async {
      await expectFound(basic((f) => f.copyWith(camera: const SearchCameraFilter(make: 'Apple'))), [
        'me-beach',
        'me-city',
        'me-video-long',
        'me-live',
        'me-edited',
        'me-fiji',
        'me-fiji-east',
        'pa-beach',
        'pa-video',
      ]);
      await expectFound(basic((f) => f.copyWith(camera: const SearchCameraFilter(model: 'iPhone 14'))), [
        'pa-beach',
        'pa-video',
      ]);
      await expectFound(
        basic(
          (f) => f.copyWith(
            camera: const SearchCameraFilter(make: 'Canon', model: 'EOS R5'),
          ),
        ),
        ['me-square', 'me-raw', 'me-raw-jpg'],
      );
      await expectFound(
        basic(
          (f) => f.copyWith(
            camera: const SearchCameraFilter(make: 'Canon', model: 'iPhone 14'),
          ),
        ),
        const [],
      );
      await expectFound(basic((f) => f.copyWith(camera: const SearchCameraFilter(make: 'apple'))), const []);
    });

    test('taken after and before: moments, both included', () async {
      await expectFound(basic((f) => f.copyWith(date: SearchDateFilter(takenAfter: DateTime.utc(2026, 12, 4, 10)))), [
        'me-beach',
        'pa-beach',
      ]);
      await expectFound(
        basic((f) => f.copyWith(date: SearchDateFilter(takenAfter: DateTime.utc(2026, 12, 4, 10, 0, 0, 1)))),
        ['pa-beach'],
      );
      await expectFound(basic((f) => f.copyWith(date: SearchDateFilter(takenBefore: DateTime.utc(2018, 1, 20, 11)))), [
        'pb-noexif',
      ]);
      await expectFound(
        basic((f) => f.copyWith(date: SearchDateFilter(takenBefore: DateTime.utc(2018, 1, 20, 10, 59, 59, 999)))),
        const [],
      );
      await expectFound(
        basic(
          (f) => f.copyWith(
            date: SearchDateFilter(
              takenAfter: DateTime.utc(2026, 6, 10, 15),
              takenBefore: DateTime.utc(2026, 6, 11, 15),
            ),
          ),
        ),
        ['pb-berlin', 'pb-video'],
      );
    });

    test('taken after and before: a bound on the device clock means the same moment', () async {
      // Stored date-times are UTC text; a local date-time is written with its offset.
      final after = DateTime.utc(2026, 12, 4, 10).toLocal();
      final before = DateTime.utc(2026, 12, 4, 10, 5).toLocal();
      expect(after.isUtc, isFalse);
      await expectFound(
        basic(
          (f) => f.copyWith(
            date: SearchDateFilter(takenAfter: after, takenBefore: before),
          ),
        ),
        ['me-beach', 'pa-beach'],
      );
    });

    test('taken after and before: a stored time is a moment, however it was written', () async {
      // The sync writes UTC. Drift writes any other date-time with its offset ("… +01:00"),
      // which as text sorts differently from "…Z": moments are compared, not texts.
      final moment = DateTime.utc(2026, 12, 4, 10, 2);
      await ctx.newRemoteAsset(id: 'me-local-time', ownerId: me, createdAt: moment.toLocal(), localDateTime: moment);
      SkylabQuery between(DateTime after, DateTime before) => basic(
        (f) => f.copyWith(
          date: SearchDateFilter(takenAfter: after, takenBefore: before),
        ),
      );
      expect(await idsOf(between(moment, moment)), ['me-local-time']);
      // (Which of them comes first is not asked here: the order goes by the stored text, as in the main timeline.)
      expect(
        await idsOf(between(DateTime.utc(2026, 12, 4, 10), DateTime.utc(2026, 12, 4, 10, 5))),
        unorderedEquals(['pa-beach', 'me-local-time', 'me-beach']),
      );
      expect(await idsOf(between(DateTime.utc(2026, 12, 4, 10, 2, 0, 1), DateTime.utc(2026, 12, 4, 10, 5))), [
        'pa-beach',
      ]);
    });

    test('rating: no condition, unrated, or exactly so many stars', () async {
      const rated = [
        'me-beach',
        'me-city',
        'me-raw',
        'me-raw-jpg',
        'me-live',
        'me-edited',
        'pa-beach',
        'pa-sony',
        'pa-sony-jpg',
      ];
      await expectFound(basic((f) => f.copyWith(rating: const SearchRatingFilter())), listed());
      // Includes assets without an EXIF row.
      await expectFound(
        basic((f) => f.copyWith(rating: const SearchRatingFilter(rating: Option.some(null)))),
        allBut(rated),
      );
      await expectFound(basic((f) => f.copyWith(rating: const SearchRatingFilter(rating: Option.some(5)))), [
        'me-beach',
        'pa-beach',
      ]);
      await expectFound(basic((f) => f.copyWith(rating: const SearchRatingFilter(rating: Option.some(3)))), [
        'me-city',
        'pa-sony',
        'pa-sony-jpg',
      ]);
    });

    test('display: not in any album, favourites, archive', () async {
      SkylabQuery display({bool notInAlbum = false, bool archive = false, bool favourite = false}) => basic(
        (f) => f.copyWith(
          display: SearchDisplayFilters(isNotInAlbum: notInAlbum, isArchive: archive, isFavorite: favourite),
        ),
      );
      await expectFound(
        display(notInAlbum: true),
        allBut(['me-beach', 'me-video-long', 'me-square', 'me-raw', 'me-city', 'pb-berlin']),
      );
      // Favourites are personal: a partner's asset is never one. Trashed and archived ones are not listed.
      await expectFound(display(favourite: true), ['me-beach', 'me-fiji']);
      await expectFound(display(favourite: true, notInAlbum: true), ['me-fiji']);
      await expectFound(display(archive: true), ['me-archived', 'pa-archived']);
      await expectFound(display(archive: true, favourite: true), ['me-archived']);
      await expectFound(display(archive: true), ['me-archived'], owners: {me});
    });

    test('hidden, locked and trashed assets are never found', () async {
      for (final archive in [false, true]) {
        final ids = await idsOf(
          basic(
            (f) =>
                f.copyWith(display: SearchDisplayFilters(isNotInAlbum: false, isArchive: archive, isFavorite: false)),
          ),
          owners: everyone,
        );
        expect(ids, isNot(contains('me-live-motion')));
        expect(ids, isNot(contains('me-locked')));
        expect(ids, isNot(contains('me-trashed')));
        expect(ids, isNot(contains('pa-trashed')));
      }
    });

    test('media type: "other" means any', () async {
      const videos = ['me-video-long', 'me-video-short', 'pa-video', 'pb-video'];
      await expectFound(basic((f) => f.copyWith(mediaType: AssetType.video)), videos);
      await expectFound(
        basic((f) => f.copyWith(mediaType: AssetType.image)),
        allBut([...videos, 'me-audio', 'me-other']),
      );
      await expectFound(basic((f) => f.copyWith(mediaType: AssetType.audio)), ['me-audio']);
      await expectFound(basic((f) => f.copyWith(mediaType: AssetType.other)), listed());
    });
  });

  group('words', () {
    test('a word is looked for in the file name and in the description', () async {
      await expectFound(where(keywords: const KeywordCriteria(include: ['berlin'])), ['me-city', 'pb-berlin']);
      await expectFound(where(keywords: const KeywordCriteria(include: ['DSC'])), [
        'me-square',
        'me-raw',
        'me-raw-jpg',
        'pa-sony',
        'pa-sony-jpg',
      ]);
      // "old_scan.jpg" has no EXIF row at all.
      await expectFound(where(keywords: const KeywordCriteria(include: ['scan'])), ['me-scan', 'me-noexif']);
    });

    test('all of the words, or any of them', () async {
      await expectFound(where(keywords: const KeywordCriteria(include: ['beach', 'anna'])), ['me-beach', 'pa-beach']);
      await expectFound(where(keywords: const KeywordCriteria(include: ['beach', 'anna', 'IMG_0001'])), [
        'me-beach',
        'pa-beach',
      ]);
      await expectFound(where(keywords: const KeywordCriteria(include: ['surfing', 'scan'])), const []);
      await expectFound(
        where(
          keywords: const KeywordCriteria(include: ['surfing', 'scan'], includeMatch: TermMatch.any),
        ),
        ['me-video-long', 'me-scan', 'me-noexif'],
      );
    });

    test('none of the excluded words; an asset without a description is not excluded for that', () async {
      await expectFound(
        where(keywords: const KeywordCriteria(exclude: ['img', 'dsc'])),
        allBut([
          'me-beach',
          'me-city',
          'me-live',
          'me-edited',
          'me-fiji',
          'me-fiji-east',
          'pa-beach',
          'me-square',
          'me-raw',
          'me-raw-jpg',
          'pa-sony',
          'pa-sony-jpg',
        ]),
      );
      // Excluded by the description alone.
      await expectFound(where(keywords: const KeywordCriteria(exclude: ['surfing'])), allBut(['me-video-long']));
    });

    test('wanted and unwanted words together', () async {
      // "holiday.mp4" has the word in its name.
      await expectFound(where(keywords: const KeywordCriteria(include: ['day'])), ['me-beach', 'pa-beach', 'pb-video']);
      await expectFound(
        where(
          keywords: const KeywordCriteria(include: ['day'], exclude: ['anna']),
        ),
        ['pb-video'],
      );
    });
  });

  group('wildcard characters and letter case', () {
    test('% and _ in a file name are themselves', () async {
      await expectFound(basic((f) => f.copyWith(filename: '100%')), ['me-scan']);
      await expectFound(basic((f) => f.copyWith(filename: '%')), ['me-scan']);
      await expectFound(basic((f) => f.copyWith(filename: '%_final')), ['me-scan']);
      await expectFound(basic((f) => f.copyWith(filename: 'scan_1')), ['me-scan']);
      // As wildcards these would match "scan_100%_final.png" and more.
      await expectFound(basic((f) => f.copyWith(filename: 'scan%final')), const []);
      await expectFound(basic((f) => f.copyWith(filename: 'scan_100_')), const []);
      await expectFound(
        basic((f) => f.copyWith(filename: '_')),
        allBut([
          'me-screenshot',
          'me-diagram',
          'me-video-short',
          'me-audio',
          'me-other',
          'me-halfgps',
          'me-nogroup',
          'pa-sony',
          'pa-sony-jpg',
          'pb-video',
          'pb-odd',
        ]),
      );
    });

    test('%, _ and the backslash in a description are themselves', () async {
      await expectFound(basic((f) => f.copyWith(description: '100% scale_')), ['me-scan']);
      await expectFound(basic((f) => f.copyWith(description: r'C:\scans')), ['me-scan']);
      await expectFound(basic((f) => f.copyWith(description: r'\')), ['me-scan']);
      await expectFound(basic((f) => f.copyWith(description: '%')), ['me-scan']);
      await expectFound(basic((f) => f.copyWith(description: r'\%')), const []);
      await expectFound(basic((f) => f.copyWith(description: 'B_rlin')), const []);
      await expectFound(basic((f) => f.copyWith(description: 'B%n')), const []);
    });

    test('the same holds for words', () async {
      await expectFound(where(keywords: const KeywordCriteria(include: ['%'])), ['me-scan']);
      await expectFound(where(keywords: const KeywordCriteria(include: ['_final', r'c:\SCANS'])), ['me-scan']);
      await expectFound(where(keywords: const KeywordCriteria(exclude: ['%'])), allBut(['me-scan']));
      await expectFound(where(keywords: const KeywordCriteria(include: ['i_g'])), const []);
    });

    test('letters outside ASCII are found in the usual spellings', () async {
      for (final term in ['Österreich', 'österreich', 'ÖSTERREICH', 'frühstück', 'FRÜHSTÜCK', 'Frühstück In ö']) {
        await expectFound(where(keywords: KeywordCriteria(include: [term])), ['me-fiji']);
        await expectFound(basic((f) => f.copyWith(description: term)), ['me-fiji']);
      }
    });

    test('text that looks like SQL is only text', () async {
      for (final text in ["'; DROP TABLE remote_asset_entity; --", "' OR '1'='1", '") OR 1=1 --', '?1', r"\' OR 1=1"]) {
        await expectFound(basic((f) => f.copyWith(filename: text)), const []);
        await expectFound(basic((f) => f.copyWith(description: text)), const []);
        await expectFound(where(keywords: KeywordCriteria(include: [text])), const []);
        await expectFound(where(keywords: KeywordCriteria(exclude: [text])), listed());
        await expectFound(where(camera: CameraCriteria(makes: {text})), const []);
        await expectFound(where(media: MediaCriteria(extensions: {text})), const []);
        await expectFound(SkylabQuery.empty(), const [], owners: {text});
      }
      await expectFound(SkylabQuery.empty(), listed());
    });
  });

  group('people', () {
    test('any of them', () async {
      await expectFound(where(people: const PeopleCriteria(any: [anna, ben])), [
        'me-beach',
        'me-city',
        'me-raw',
        'me-live',
        'pa-beach',
      ]);
      await expectFound(where(people: const PeopleCriteria(any: [ben, ghost])), ['me-city', 'me-raw']);
      await expectFound(where(people: const PeopleCriteria(any: [ghost])), const []);
    });

    test('none of them; hidden and removed faces do not count', () async {
      await expectFound(
        where(people: const PeopleCriteria(none: [anna])),
        allBut(['me-beach', 'me-city', 'me-live', 'pa-beach']),
      );
      await expectFound(
        where(people: const PeopleCriteria(none: [anna, ben])),
        allBut(['me-beach', 'me-city', 'me-live', 'pa-beach', 'me-raw']),
      );
      await expectFound(where(people: const PeopleCriteria(none: [ghost])), listed());
    });

    test('nobody else: no recognised person other than those asked for', () async {
      // me-city also shows Ben. On me-beach his face is hidden.
      await expectFound(
        where(
          base: emptySearchFilter().copyWith(people: {person(anna)}),
          people: const PeopleCriteria(onlySelected: true),
        ),
        ['me-beach', 'me-live', 'pa-beach'],
      );
      // A face nobody has been assigned to (me-raw) is not "somebody else".
      await expectFound(where(people: const PeopleCriteria(any: [anna, ben], onlySelected: true)), [
        'me-beach',
        'me-city',
        'me-raw',
        'me-live',
        'pa-beach',
      ]);
      await expectFound(where(people: const PeopleCriteria(any: [ben], onlySelected: true)), ['me-raw']);
      // Nobody asked for: no recognised person at all.
      await expectFound(
        where(people: const PeopleCriteria(onlySelected: true)),
        allBut(['me-beach', 'me-city', 'me-raw', 'me-live', 'pa-beach', 'me-unnamed']),
      );
    });

    test('all, any, none and nobody else together', () async {
      await expectFound(
        where(
          base: emptySearchFilter().copyWith(people: {person(anna)}),
          people: const PeopleCriteria(any: [ben], none: [nameless], onlySelected: true),
        ),
        ['me-city'],
      );
      await expectFound(
        where(
          base: emptySearchFilter().copyWith(people: {person(anna)}),
          people: const PeopleCriteria(none: [ben], onlySelected: true),
        ),
        ['me-beach', 'me-live', 'pa-beach'],
      );
      await expectFound(
        where(
          base: emptySearchFilter().copyWith(people: {person(anna)}),
          people: const PeopleCriteria(any: [ben], none: [ben]),
        ),
        const [],
      );
    });

    test('faces: only known for the signed-in user\'s own assets', () async {
      // pa-beach has a face row, but it is not my asset.
      await expectFound(where(people: const PeopleCriteria(faces: FacePresence.recognised)), [
        'me-beach',
        'me-city',
        'me-raw',
        'me-live',
        'me-unnamed',
      ]);
      // A person without a name (white space only), or no person.
      await expectFound(where(people: const PeopleCriteria(faces: FacePresence.unnamed)), [
        'me-unnamed',
        'me-noperson',
        'me-raw',
      ]);
      await expectFound(
        where(people: const PeopleCriteria(faces: FacePresence.none)),
        allBut(['me-beach', 'me-city', 'me-raw', 'me-live', 'me-unnamed', 'me-noperson'], {me}),
      );
      for (final presence in FacePresence.values) {
        await expectFound(
          where(people: PeopleCriteria(faces: presence)),
          const [],
          owners: {pa, pb, former, stranger},
        );
      }
    });
  });

  group('date taken', () {
    test('today, yesterday, the last seven days', () async {
      await expectFound(taken(const PresetDate(RelativeDatePreset.today)), ['me-beach', 'pa-beach']);
      await expectFound(taken(const PresetDate(RelativeDatePreset.yesterday)), ['me-city']);
      await expectFound(taken(const PresetDate(RelativeDatePreset.last7Days)), [
        'me-beach',
        'pa-beach',
        'me-city',
        'me-square',
        'me-video-long',
        'pa-video',
        'pa-sony',
        'pa-sony-jpg',
      ]);
    });

    test('this and last month: the day in the timeline decides, across midnight', () async {
      // me-video-long was taken at 00:30 on the 1st, me-square at 23:30 on the 30th.
      await expectFound(taken(const PresetDate(RelativeDatePreset.thisMonth)), [
        'me-beach',
        'pa-beach',
        'me-city',
        'me-video-long',
        'pa-video',
      ]);
      await expectFound(taken(const PresetDate(RelativeDatePreset.lastMonth)), [
        'me-square',
        'me-screenshot',
        'pa-sony',
        'pa-sony-jpg',
        'pa-screenshot',
      ]);
    });

    test('this and last year', () async {
      await expectFound(taken(const PresetDate(RelativeDatePreset.thisYear)), [
        'me-beach',
        'me-city',
        'me-square',
        'me-screenshot',
        'me-diagram',
        'me-scan',
        'me-video-long',
        'me-video-short',
        'me-audio',
        'me-other',
        'me-fiji',
        'me-fiji-east',
        'pa-beach',
        'pa-video',
        'pa-sony',
        'pa-sony-jpg',
        'pa-screenshot',
        'pb-berlin',
        'pb-video',
      ]);
      await expectFound(taken(const PresetDate(RelativeDatePreset.lastYear)), ['me-raw', 'me-raw-jpg']);
    });

    test('rolling months', () async {
      // From 5 October: the diagram of 1 October is out.
      await expectFound(taken(const RollingDate(2, RollingUnit.months)), [
        'me-beach',
        'pa-beach',
        'me-city',
        'me-video-long',
        'pa-video',
        'me-square',
        'me-screenshot',
        'pa-sony',
        'pa-sony-jpg',
        'pa-screenshot',
      ]);
    });

    test('fixed dates: both ends included, either may be open; no day never matches', () async {
      await expectFound(taken(FixedDates(start: wall(2026, 6, 10), end: wall(2026, 6, 11))), ['pb-berlin', 'pb-video']);
      await expectFound(taken(FixedDates(start: wall(2026, 6, 11), end: wall(2026, 6, 11))), ['pb-video']);
      await expectFound(taken(FixedDates(start: wall(2026, 12, 3))), ['me-beach', 'pa-beach', 'me-city']);
      await expectFound(taken(FixedDates(end: wall(2019, 6, 15))), ['me-noexif', 'pb-noexif']);
      await expectFound(taken(FixedDates(end: wall(2019, 6, 14))), ['pb-noexif']);
      // me-nogroup has no day in the timeline: not even "any day" finds it.
      await expectFound(taken(FixedDates(end: wall(2100, 1, 1))), allBut(['me-nogroup']));
      await expectFound(taken(FixedDates(start: wall(1900, 1, 1))), allBut(['me-nogroup']));
      await expectFound(taken(FixedDates()), allBut(['me-nogroup']));
    });

    test('on this day in earlier years', () async {
      await expectFound(taken(const OnThisDay()), ['me-raw', 'me-raw-jpg', 'me-edited']);
    });

    test('months and years of the calendar', () async {
      await expectFound(taken(CalendarDates(months: const {2, 6})), ['me-live', 'me-noexif', 'pb-berlin', 'pb-video']);
      await expectFound(taken(CalendarDates(years: const {2022})), [
        'me-unnamed',
        'me-noperson',
        'me-invisible',
        'me-deletedface',
        'me-halfgps',
      ]);
      await expectFound(taken(CalendarDates(years: const {2024, 2019}, months: const {2})), ['me-live']);
      await expectFound(taken(CalendarDates(years: const {2021})), const []);
    });

    test('several date conditions must all hold', () async {
      await expectFound(
        where(
          dates: [
            const DateFilter(criterion: PresetDate(RelativeDatePreset.thisYear)),
            DateFilter(criterion: CalendarDates(months: const {12})),
          ],
        ),
        ['me-beach', 'pa-beach', 'me-city', 'me-video-long', 'pa-video'],
      );
      await expectFound(
        where(
          dates: [
            const DateFilter(criterion: PresetDate(RelativeDatePreset.thisMonth)),
            const DateFilter(criterion: PresetDate(RelativeDatePreset.lastMonth)),
          ],
        ),
        const [],
      );
    });
  });

  group('date uploaded and modified', () {
    test('today and yesterday are days of the device, to the millisecond', () async {
      // me-city was uploaded in the first moment of today, me-square in the last millisecond of yesterday.
      await expectFound(uploaded(const PresetDate(RelativeDatePreset.today)), ['me-beach', 'me-city', 'pa-beach']);
      await expectFound(uploaded(const PresetDate(RelativeDatePreset.yesterday)), ['me-square']);
    });

    test('this and last month', () async {
      await expectFound(uploaded(const PresetDate(RelativeDatePreset.thisMonth)), [
        'me-beach',
        'me-city',
        'me-square',
        'me-video-long',
        'pa-beach',
        'pa-video',
      ]);
      await expectFound(uploaded(const PresetDate(RelativeDatePreset.lastMonth)), [
        'me-raw',
        'me-screenshot',
        'pa-sony',
        'pa-sony-jpg',
        'pa-screenshot',
      ]);
    });

    test('this and last year', () async {
      // pb-noexif was uploaded in the first moment of this year, pb-odd in the last second of last year.
      await expectFound(
        uploaded(const PresetDate(RelativeDatePreset.thisYear)),
        allBut([
          'me-noexif',
          'me-raw-jpg',
          'pb-odd',
          'me-live',
          'me-edited',
          'me-unnamed',
          'me-noperson',
          'me-invisible',
          'me-deletedface',
          'me-halfgps',
          'me-nogroup',
        ]),
      );
      await expectFound(uploaded(const PresetDate(RelativeDatePreset.lastYear)), ['me-raw-jpg', 'pb-odd']);
    });

    test('months, years and "on this day" of the device calendar', () async {
      await expectFound(uploaded(CalendarDates(years: const {2025})), ['me-raw-jpg', 'pb-odd']);
      await expectFound(uploaded(CalendarDates(months: const {12})), [
        'me-beach',
        'me-city',
        'me-square',
        'me-video-long',
        'pa-beach',
        'pa-video',
        'me-raw-jpg',
        'me-edited',
        'pb-odd',
      ]);
      await expectFound(uploaded(CalendarDates(years: const {2026}, months: const {1})), ['pb-noexif']);
      await expectFound(uploaded(const OnThisDay()), ['me-raw-jpg', 'me-edited']);
    });

    test('an asset without an upload time never matches', () async {
      await expectFound(uploaded(FixedDates(end: wall(2100, 1, 1))), allBut(['me-noexif']));
      await expectFound(uploaded(FixedDates(start: wall(1900, 1, 1))), allBut(['me-noexif']));
      await expectFound(uploaded(FixedDates()), allBut(['me-noexif']));
      await expectFound(modified(FixedDates()), listed());
    });

    test('modified', () async {
      await expectFound(modified(const PresetDate(RelativeDatePreset.today)), [
        'me-beach',
        'me-city',
        'pa-beach',
        'me-noexif',
      ]);
      await expectFound(modified(const PresetDate(RelativeDatePreset.yesterday)), ['me-square', 'me-edited']);
      await expectFound(modified(const OnThisDay()), ['me-raw-jpg']);
    });

    test('taken, uploaded and modified conditions combine', () async {
      await expectFound(
        where(
          dates: const [
            DateFilter(criterion: PresetDate(RelativeDatePreset.lastMonth)),
            DateFilter(field: DateField.uploaded, criterion: PresetDate(RelativeDatePreset.thisMonth)),
            DateFilter(field: DateField.modified, criterion: PresetDate(RelativeDatePreset.yesterday)),
          ],
        ),
        ['me-square'],
      );
    });
  });

  group('places', () {
    test('countries, states and cities: any of each, all of them together', () async {
      await expectFound(where(location: const LocationCriteria(countries: {'Germany', 'Fiji'})), [
        'me-city',
        'me-square',
        'me-live',
        'pa-sony',
        'pa-sony-jpg',
        'pb-berlin',
        'me-fiji',
      ]);
      await expectFound(where(location: const LocationCriteria(states: {'Lisboa', 'Northern'})), [
        'me-beach',
        'me-video-long',
        'pa-beach',
        'me-fiji',
      ]);
      await expectFound(where(location: const LocationCriteria(cities: {'Taveuni', 'Lisbon', 'Potsdam'})), [
        'me-fiji',
        'me-beach',
        'me-video-long',
        'pa-beach',
      ]);
      await expectFound(
        where(
          location: const LocationCriteria(countries: {'Germany', 'Portugal'}, cities: {'Lisbon'}),
        ),
        ['me-beach', 'me-video-long', 'pa-beach'],
      );
      await expectFound(
        where(
          location: const LocationCriteria(countries: {'Germany'}, cities: {'Lisbon'}),
        ),
        const [],
      );
    });

    test('with or without a position', () async {
      const positioned = [
        'me-beach',
        'me-city',
        'me-square',
        'me-video-long',
        'me-live',
        'me-fiji',
        'me-fiji-east',
        'pa-beach',
        'pa-sony',
        'pa-sony-jpg',
        'pb-berlin',
      ];
      await expectFound(where(location: const LocationCriteria(hasGps: true)), positioned);
      // Includes half a position (me-halfgps) and assets without an EXIF row.
      await expectFound(where(location: const LocationCriteria(hasGps: false)), allBut(positioned));
    });

    test('near a point', () async {
      SkylabQuery near(double latitude, double longitude, double kilometres) => where(
        location: LocationCriteria(
          near: GeoRadius(latitude: latitude, longitude: longitude, kilometres: kilometres),
        ),
      );
      // From the centre of Berlin: pb-berlin 1.5 km, pa-sony 2.0 km, me-square 2.2 km.
      await expectFound(near(52.52, 13.405, 10), [
        'me-city',
        'me-live',
        'me-square',
        'pa-sony',
        'pa-sony-jpg',
        'pb-berlin',
      ]);
      await expectFound(near(52.52, 13.405, 2.1), ['me-city', 'me-live', 'pa-sony', 'pa-sony-jpg', 'pb-berlin']);
      await expectFound(near(52.52, 13.405, 1.6), ['me-city', 'me-live', 'pb-berlin']);
      await expectFound(near(52.52, 13.405, 0.001), ['me-city', 'me-live']);
      // From me-beach: me-video-long 0.3 km, pa-beach 5.8 km.
      await expectFound(near(38.7223, -9.1393, 1), ['me-beach', 'me-video-long']);
      await expectFound(near(38.7223, -9.1393, 10), ['me-beach', 'me-video-long', 'pa-beach']);
      // Half the world away still leaves out what has no position. (The flat map the
      // statement measures on overstates such distances; "near" is for kilometres.)
      await expectFound(near(0, 90, 20000), [
        'me-beach',
        'me-city',
        'me-square',
        'me-video-long',
        'me-live',
        'me-fiji',
        'me-fiji-east',
        'pa-beach',
        'pa-sony',
        'pa-sony-jpg',
        'pb-berlin',
      ]);
      await expectFound(near(0, 0, 100), const []);
    });

    test('near a point across the date line', () async {
      SkylabQuery near(double longitude, double kilometres) => where(
        location: LocationCriteria(
          near: GeoRadius(latitude: -16.9, longitude: longitude, kilometres: kilometres),
        ),
      );
      // me-fiji is at 179.95° east, me-fiji-east at 179.95° west: 0.1° or 10.6 km apart.
      await expectFound(near(179.99, 20), ['me-fiji', 'me-fiji-east']);
      await expectFound(near(179.99, 5), ['me-fiji']);
      await expectFound(near(-179.99, 5), ['me-fiji-east']);
      await expectFound(near(-179.99, 20), ['me-fiji', 'me-fiji-east']);
      await expectFound(near(180, 6), ['me-fiji', 'me-fiji-east']);
      await expectFound(near(-180, 6), ['me-fiji', 'me-fiji-east']);
    });
  });

  group('media', () {
    const videos = ['me-video-long', 'me-video-short', 'pa-video', 'pb-video'];

    test('kinds', () async {
      await expectFound(where(media: const MediaCriteria(kinds: {MediaKind.video})), videos);
      await expectFound(where(media: const MediaCriteria(kinds: {MediaKind.other})), ['me-audio', 'me-other']);
      await expectFound(
        where(media: const MediaCriteria(kinds: {MediaKind.photo})),
        allBut([...videos, 'me-audio', 'me-other']),
      );
      await expectFound(where(media: const MediaCriteria(kinds: {MediaKind.photo, MediaKind.other})), allBut(videos));
      await expectFound(where(media: MediaCriteria(kinds: MediaKind.values.toSet())), listed());
    });

    test('live photos, edited', () async {
      await expectFound(where(media: const MediaCriteria(livePhoto: true)), ['me-live']);
      await expectFound(where(media: const MediaCriteria(livePhoto: false)), allBut(['me-live']));
      await expectFound(where(media: const MediaCriteria(edited: true)), ['me-edited']);
      await expectFound(where(media: const MediaCriteria(edited: false)), allBut(['me-edited']));
    });

    test('likely screenshots: by name, or a PNG no camera signed', () async {
      // Not me-scan (a PNG from a scanner), not pb-odd (a PNG that names a model only) and not
      // "Screenshot clip.mp4" (a video). me-invisible is a PNG without an EXIF row, me-diagram one with an empty make.
      const screenshots = ['me-screenshot', 'pa-screenshot', 'me-diagram', 'me-invisible'];
      await expectFound(where(media: const MediaCriteria(screenshot: true)), screenshots);
      await expectFound(where(media: const MediaCriteria(screenshot: false)), allBut(screenshots));
    });

    test('formats and extensions: one set, matched against the end of the name', () async {
      await expectFound(where(media: const MediaCriteria(formats: {FileFormat.heic})), [
        'me-beach',
        'me-live',
        'pa-beach',
      ]);
      await expectFound(where(media: const MediaCriteria(formats: {FileFormat.jpeg})), [
        'me-city',
        'me-square',
        'me-raw-jpg',
        'me-edited',
        'me-noexif',
        'me-fiji',
        'me-fiji-east',
        'me-unnamed',
        'me-noperson',
        'me-deletedface',
        'pa-sony-jpg',
        'pb-berlin',
        'pb-noexif',
      ]);
      await expectFound(where(media: const MediaCriteria(formats: {FileFormat.raw})), ['me-raw', 'pa-sony']);
      await expectFound(where(media: const MediaCriteria(formats: {FileFormat.mov, FileFormat.mp4})), videos);
      // "Screenshot 2026-11-15 at 10.00.00.png" has several dots.
      await expectFound(where(media: const MediaCriteria(formats: {FileFormat.png})), [
        'me-screenshot',
        'me-diagram',
        'me-scan',
        'me-invisible',
        'pa-screenshot',
        'pb-odd',
      ]);
      await expectFound(where(media: const MediaCriteria(extensions: {'m4a', 'pdf'})), ['me-audio', 'me-other']);
      await expectFound(
        where(
          media: const MediaCriteria(formats: {FileFormat.heic}, extensions: {'dng'}),
        ),
        ['me-beach', 'me-live', 'pa-beach', 'me-raw'],
      );
      // A name that is "jpg", and one without any dot, have no extension.
      expect(await idsOf(where(media: const MediaCriteria(extensions: {'jpg'}))), isNot(contains('me-nogroup')));
      await expectFound(where(media: const MediaCriteria(extensions: {'halfgps', 'gps', 's'})), const []);
      await expectFound(where(media: const MediaCriteria(extensions: {'tiff'})), const []);
      await expectFound(where(media: const MediaCriteria(extensions: {'tiff'})), ['former-potsdam'], owners: everyone);
    });

    test('extensions are compared in lower case and without a leading dot', () async {
      await expectFound(where(media: const MediaCriteria(extensions: {'.DNG', ' arw '})), ['me-raw', 'pa-sony']);
      // Nothing usable asked for: nothing found, rather than everything.
      await expectFound(where(media: const MediaCriteria(extensions: {'', '.'})), const []);
      // Not what follows the last dot, but still the end of the name.
      await expectFound(where(media: const MediaCriteria(extensions: {'00.png'})), ['me-screenshot']);
      await expectFound(where(media: const MediaCriteria(extensions: {'0_.png', '%.png'})), const []);
    });

    test('file size: both ends included; unknown never matches', () async {
      await expectFound(where(media: const MediaCriteria(fileSize: NumRange(min: 500000000))), [
        'me-video-long',
        'pa-video',
        'pb-video',
      ]);
      await expectFound(where(media: const MediaCriteria(fileSize: NumRange(min: 500000001))), [
        'me-video-long',
        'pa-video',
      ]);
      await expectFound(where(media: const MediaCriteria(fileSize: NumRange(max: 900000))), [
        'me-screenshot',
        'me-diagram',
        'pa-screenshot',
      ]);
      await expectFound(where(media: const MediaCriteria(fileSize: NumRange(max: 899999))), [
        'me-diagram',
        'pa-screenshot',
      ]);
      await expectFound(where(media: const MediaCriteria(fileSize: NumRange(min: 2500000, max: 2600000))), [
        'me-beach',
        'pa-beach',
      ]);
      // 21 of the 32 have an EXIF row with a size.
      final known = await idsOf(where(media: const MediaCriteria(fileSize: NumRange(min: 0))));
      expect(known, hasLength(21));
      expect(known, isNot(contains('me-noexif')));
      expect(known, isNot(contains('pb-odd')));
    });

    test('width and height', () async {
      await expectFound(where(media: const MediaCriteria(width: NumRange(min: 8192))), ['me-raw', 'me-raw-jpg']);
      await expectFound(where(media: const MediaCriteria(width: NumRange(min: 8193))), const []);
      await expectFound(where(media: const MediaCriteria(width: NumRange(max: 100))), ['pb-odd']);
      await expectFound(where(media: const MediaCriteria(height: NumRange(min: 4032, max: 4032))), [
        'me-city',
        'me-live',
      ]);
      await expectFound(
        where(
          media: const MediaCriteria(width: NumRange(min: 3000, max: 3024), height: NumRange(min: 2000, max: 2000)),
        ),
        ['me-edited'],
      );
    });

    test('megapixels', () async {
      await expectFound(where(media: const MediaCriteria(megapixels: NumRange(min: 40))), ['me-raw', 'me-raw-jpg']);
      await expectFound(where(media: const MediaCriteria(megapixels: NumRange(min: 12, max: 12))), [
        'me-fiji',
        'me-fiji-east',
      ]);
      await expectFound(where(media: const MediaCriteria(megapixels: NumRange(min: 12.192768, max: 12.192768))), [
        'me-beach',
        'me-city',
        'me-live',
        'pa-beach',
      ]);
      // Everything with both sizes, and nothing without.
      await expectFound(
        where(media: const MediaCriteria(megapixels: NumRange(max: 1000))),
        allBut(['me-noexif', 'me-audio', 'me-other', 'me-invisible', 'me-deletedface', 'me-halfgps', 'me-nogroup']),
      );
      await expectFound(where(media: const MediaCriteria(megapixels: NumRange(max: 0))), ['pb-odd']);
    });

    test('aspect ratio: no height is no ratio', () async {
      await expectFound(where(media: const MediaCriteria(aspectRatio: NumRange(min: 1, max: 1))), ['me-square']);
      await expectFound(where(media: const MediaCriteria(aspectRatio: NumRange(min: 1.7))), videos);
      await expectFound(where(media: const MediaCriteria(aspectRatio: NumRange(max: 0.5))), [
        'me-screenshot',
        'pa-screenshot',
      ]);
      await expectFound(where(media: const MediaCriteria(aspectRatio: NumRange(min: 1.5, max: 1.5))), [
        'me-edited',
        'pa-sony',
        'pa-sony-jpg',
        'pb-berlin',
      ]);
      // pb-odd is 100 × 0: everything with both sizes but that one.
      await expectFound(
        where(media: const MediaCriteria(aspectRatio: NumRange(min: 0))),
        allBut([
          'pb-odd',
          'me-noexif',
          'me-audio',
          'me-other',
          'me-invisible',
          'me-deletedface',
          'me-halfgps',
          'me-nogroup',
        ]),
      );
    });

    test('orientation', () async {
      const upright = ['me-city', 'me-screenshot', 'me-scan', 'me-live', 'me-unnamed', 'me-noperson', 'pa-screenshot'];
      await expectFound(where(media: const MediaCriteria(orientations: {PictureOrientation.square})), ['me-square']);
      await expectFound(where(media: const MediaCriteria(orientations: {PictureOrientation.portrait})), upright);
      await expectFound(
        where(media: const MediaCriteria(orientations: {PictureOrientation.portrait, PictureOrientation.square})),
        [...upright, 'me-square'],
      );
      await expectFound(
        where(media: const MediaCriteria(orientations: {PictureOrientation.landscape})),
        allBut([
          ...upright,
          'me-square',
          'me-noexif',
          'me-audio',
          'me-other',
          'me-invisible',
          'me-deletedface',
          'me-halfgps',
          'me-nogroup',
        ]),
      );
    });

    test('duration: videos only, in seconds, both ends included', () async {
      await expectFound(where(media: const MediaCriteria(duration: NumRange(min: 60))), [
        'me-video-long',
        'pa-video',
        'pb-video',
      ]);
      await expectFound(where(media: const MediaCriteria(duration: NumRange(min: 60.001))), [
        'me-video-long',
        'pa-video',
      ]);
      await expectFound(where(media: const MediaCriteria(duration: NumRange(max: 60))), ['me-video-short', 'pb-video']);
      await expectFound(where(media: const MediaCriteria(duration: NumRange(min: 12.345, max: 12.345))), [
        'me-video-short',
      ]);
      await expectFound(where(media: const MediaCriteria(duration: NumRange(max: 12.344))), const []);
      // The voice memo lasts 30 s, but is no video.
      await expectFound(where(media: const MediaCriteria(duration: NumRange(min: 20, max: 40))), const []);
      await expectFound(where(media: const MediaCriteria(duration: NumRange(min: 0))), videos);
    });
  });

  group('camera', () {
    test('makes, models and lenses', () async {
      await expectFound(where(camera: const CameraCriteria(makes: {'Canon', 'Sony'})), [
        'me-square',
        'me-raw',
        'me-raw-jpg',
        'pa-sony',
        'pa-sony-jpg',
      ]);
      await expectFound(where(camera: const CameraCriteria(models: {'iPhone 14', 'X-T5'})), [
        'pa-beach',
        'pa-video',
        'pb-berlin',
      ]);
      await expectFound(where(camera: const CameraCriteria(lenses: {'RF85mm F1.2 L USM'})), ['me-raw', 'me-raw-jpg']);
      await expectFound(
        where(
          camera: const CameraCriteria(makes: {'Canon', 'Sony'}, lenses: {'RF85mm F1.2 L USM', appleLens}),
        ),
        ['me-raw', 'me-raw-jpg'],
      );
      await expectFound(where(camera: const CameraCriteria(makes: {'canon'})), const []);
      // An empty make is a value like any other, and no camera.
      await expectFound(where(camera: const CameraCriteria(makes: {''})), ['me-diagram']);
    });

    test('ISO, aperture and focal length', () async {
      await expectFound(where(camera: const CameraCriteria(iso: NumRange(min: 100, max: 400))), [
        'me-square',
        'me-city',
        'pb-berlin',
      ]);
      await expectFound(where(camera: const CameraCriteria(iso: NumRange(min: 3200))), [
        'me-raw',
        'me-raw-jpg',
        'pa-sony',
        'pa-sony-jpg',
      ]);
      await expectFound(where(camera: const CameraCriteria(iso: NumRange(max: 80))), ['me-beach']);
      await expectFound(where(camera: const CameraCriteria(aperture: NumRange(max: 1.4))), [
        'me-raw',
        'me-raw-jpg',
        'pb-berlin',
      ]);
      await expectFound(where(camera: const CameraCriteria(aperture: NumRange(min: 1.78, max: 2.8))), [
        'me-beach',
        'me-city',
        'me-fiji',
        'me-fiji-east',
        'me-square',
      ]);
      await expectFound(where(camera: const CameraCriteria(focalLength: NumRange(min: 24, max: 50))), [
        'pa-sony',
        'pa-sony-jpg',
        'pb-berlin',
        'me-square',
      ]);
      await expectFound(where(camera: const CameraCriteria(focalLength: NumRange(min: 85))), ['me-raw', 'me-raw-jpg']);
    });

    test('exposure time: fractions and decimals; what cannot be read never matches', () async {
      await expectFound(where(camera: const CameraCriteria(exposure: NumRange(max: 0.001))), [
        'me-raw',
        'me-raw-jpg',
        'pb-berlin',
      ]);
      await expectFound(where(camera: const CameraCriteria(exposure: NumRange(min: 0.5))), [
        'me-square',
        'pa-sony',
        'pa-sony-jpg',
      ]);
      await expectFound(where(camera: const CameraCriteria(exposure: NumRange(min: 0.008, max: 0.008))), ['me-beach']);
      await expectFound(where(camera: const CameraCriteria(exposure: NumRange(min: 2, max: 2))), [
        'pa-sony',
        'pa-sony-jpg',
      ]);
      // Not "auto" (me-scan), not "f/2" (me-halfgps), not "1/0" (pb-odd), not a missing value.
      await expectFound(where(camera: const CameraCriteria(exposure: NumRange(min: 0))), [
        'me-beach',
        'me-city',
        'me-square',
        'me-raw',
        'me-raw-jpg',
        'pa-sony',
        'pa-sony-jpg',
        'pb-berlin',
      ]);
      await expectFound(where(camera: const CameraCriteria(exposure: NumRange(max: 1000000))), [
        'me-beach',
        'me-city',
        'me-square',
        'me-raw',
        'me-raw-jpg',
        'pa-sony',
        'pa-sony-jpg',
        'pb-berlin',
      ]);
    });

    test('names a camera or not', () async {
      const named = [
        'me-beach',
        'me-city',
        'me-square',
        'me-raw',
        'me-raw-jpg',
        'me-scan',
        'me-video-long',
        'me-live',
        'me-edited',
        'me-fiji',
        'me-fiji-east',
        'pa-beach',
        'pa-video',
        'pa-sony',
        'pa-sony-jpg',
        'pa-screenshot',
        // A model without a make.
        'pb-odd',
        'pb-berlin',
      ];
      await expectFound(where(camera: const CameraCriteria(hasCameraInfo: true)), named);
      // Includes an empty make (me-diagram), an EXIF row without either, and no EXIF row.
      await expectFound(where(camera: const CameraCriteria(hasCameraInfo: false)), allBut(named));
    });
  });

  group('organisation', () {
    test('favourites', () async {
      await expectFound(where(organisation: const OrganisationCriteria(favourite: true)), ['me-beach', 'me-fiji']);
      await expectFound(
        where(organisation: const OrganisationCriteria(favourite: false)),
        allBut(['me-beach', 'me-fiji']),
      );
    });

    test('albums', () async {
      const inAlbums = ['me-beach', 'me-video-long', 'me-square', 'me-raw', 'me-city', 'pb-berlin'];
      await expectFound(where(organisation: const OrganisationCriteria(inAnyAlbum: true)), inAlbums);
      await expectFound(where(organisation: const OrganisationCriteria(inAnyAlbum: false)), allBut(inAlbums));
      // me-beach is in both albums and is listed once.
      await expectFound(where(organisation: const OrganisationCriteria(albumsAny: [holidays, shared])), [
        'me-beach',
        'me-video-long',
        'me-city',
        'pb-berlin',
      ]);
      await expectFound(
        where(organisation: const OrganisationCriteria(albumsNone: [holidays])),
        allBut(['me-beach', 'me-video-long']),
      );
      await expectFound(
        where(
          organisation: const OrganisationCriteria(albumsAny: [holidays], albumsNone: [shared]),
        ),
        ['me-video-long'],
      );
      await expectFound(
        where(
          organisation: const OrganisationCriteria(albumsAny: [work], albumsNone: [shared]),
        ),
        ['me-square', 'me-raw'],
      );
      await expectFound(
        where(
          organisation: const OrganisationCriteria(
            albumsAny: [NamedRef(id: 'al-gone', name: 'Gone')],
          ),
        ),
        const [],
      );
      await expectFound(
        where(
          organisation: const OrganisationCriteria(
            albumsNone: [NamedRef(id: 'al-gone', name: 'Gone')],
          ),
        ),
        listed(),
      );
    });

    test('stacks', () async {
      const stacked = ['me-raw', 'me-raw-jpg', 'pa-sony', 'pa-sony-jpg'];
      await expectFound(where(organisation: const OrganisationCriteria(stacked: true)), stacked);
      await expectFound(where(organisation: const OrganisationCriteria(stacked: false)), allBut(stacked));
    });

    test('with or without a description', () async {
      const described = [
        'me-beach',
        'me-city',
        'me-raw',
        'me-scan',
        'me-video-long',
        'me-fiji',
        'pa-beach',
        'pb-berlin',
      ];
      await expectFound(where(organisation: const OrganisationCriteria(hasDescription: true)), described);
      // Includes white space only (me-edited), no description, and no EXIF row.
      await expectFound(where(organisation: const OrganisationCriteria(hasDescription: false)), allBut(described));
    });

    test('rating: a range of stars; unrated never matches', () async {
      await expectFound(where(organisation: const OrganisationCriteria(rating: NumRange(min: 4, max: 5))), [
        'me-beach',
        'me-raw',
        'me-raw-jpg',
        'pa-beach',
      ]);
      await expectFound(where(organisation: const OrganisationCriteria(rating: NumRange(max: 2))), [
        'me-live',
        'me-edited',
      ]);
      await expectFound(where(organisation: const OrganisationCriteria(rating: NumRange(min: 3, max: 3))), [
        'me-city',
        'pa-sony',
        'pa-sony-jpg',
      ]);
      await expectFound(where(organisation: const OrganisationCriteria(rating: NumRange(min: 1))), [
        'me-beach',
        'me-city',
        'me-raw',
        'me-raw-jpg',
        'me-live',
        'me-edited',
        'pa-beach',
        'pa-sony',
        'pa-sony-jpg',
      ]);
    });
  });

  group('combinations', () {
    test('videos longer than 60 s and larger than 500 MB', () async {
      final bigVideos = where(
        media: const MediaCriteria(
          kinds: {MediaKind.video},
          duration: NumRange(min: 60),
          fileSize: NumRange(min: 500000000),
        ),
      );
      await expectFound(bigVideos, ['me-video-long', 'pa-video', 'pb-video']);
      await expectFound(bigVideos, ['me-video-long'], owners: {me});
      await expectFound(bigVideos, ['me-video-long', 'pa-video', 'pb-video', 'former-video'], owners: everyone);
    });

    test('photos of this year that are in no album', () async {
      await expectFound(
        where(
          base: emptySearchFilter().copyWith(
            display: const SearchDisplayFilters(isNotInAlbum: true, isArchive: false, isFavorite: false),
          ),
          media: const MediaCriteria(kinds: {MediaKind.photo}),
          dates: const [DateFilter(criterion: PresetDate(RelativeDatePreset.thisYear))],
        ),
        [
          'me-screenshot',
          'me-diagram',
          'me-scan',
          'me-fiji',
          'me-fiji-east',
          'pa-beach',
          'pa-sony',
          'pa-sony-jpg',
          'pa-screenshot',
        ],
      );
    });

    test('screenshots left out', () async {
      await expectFound(where(media: const MediaCriteria(formats: {FileFormat.png}, screenshot: false)), [
        'me-scan',
        'pb-odd',
      ]);
      await expectFound(
        where(
          media: const MediaCriteria(screenshot: false, orientations: {PictureOrientation.portrait}),
          dates: const [DateFilter(criterion: PresetDate(RelativeDatePreset.thisYear))],
        ),
        ['me-city', 'me-scan'],
      );
    });

    test('different conditions narrow, values of one condition widen', () async {
      await expectFound(
        where(
          camera: const CameraCriteria(makes: {'Apple'}),
          location: const LocationCriteria(countries: {'Portugal'}),
          organisation: const OrganisationCriteria(rating: NumRange(min: 5, max: 5)),
        ),
        ['me-beach', 'pa-beach'],
      );
      await expectFound(
        where(
          camera: const CameraCriteria(makes: {'Apple', 'Canon'}),
          media: const MediaCriteria(kinds: {MediaKind.video}),
        ),
        ['me-video-long', 'pa-video'],
      );
      await expectFound(
        where(
          base: emptySearchFilter().copyWith(people: {person(anna)}),
          location: const LocationCriteria(cities: {'Lisbon', 'Berlin'}),
          organisation: const OrganisationCriteria(favourite: true),
        ),
        ['me-beach'],
      );
    });

    test('the upstream filter and the advanced conditions both apply', () async {
      await expectFound(
        where(
          base: emptySearchFilter().copyWith(mediaType: AssetType.image),
          media: const MediaCriteria(kinds: {MediaKind.video}),
        ),
        const [],
      );
      await expectFound(
        where(
          base: emptySearchFilter().copyWith(
            filename: 'dsc',
            camera: const SearchCameraFilter(make: 'Canon'),
            display: const SearchDisplayFilters(isNotInAlbum: true, isArchive: false, isFavorite: false),
          ),
          organisation: const OrganisationCriteria(stacked: true),
        ),
        ['me-raw-jpg'],
      );
      await expectFound(
        where(
          base: emptySearchFilter().copyWith(
            display: const SearchDisplayFilters(isNotInAlbum: false, isArchive: true, isFavorite: false),
          ),
          people: const PeopleCriteria(any: [ghost]),
          location: const LocationCriteria(cities: {'Berlin'}),
        ),
        ['me-archived'],
      );
    });

    test('every condition at once', () async {
      await expectFound(
        where(
          base: emptySearchFilter().copyWith(
            filename: 'IMG',
            description: 'beach',
            people: {person(anna)},
            location: const SearchLocationFilter(country: 'Portugal', state: 'Lisboa', city: 'Lisbon'),
            camera: const SearchCameraFilter(make: 'Apple', model: 'iPhone 15 Pro'),
            date: SearchDateFilter(takenAfter: DateTime.utc(2026), takenBefore: DateTime.utc(2027)),
            rating: const SearchRatingFilter(rating: Option.some(5)),
            display: const SearchDisplayFilters(isNotInAlbum: false, isArchive: false, isFavorite: true),
            mediaType: AssetType.image,
          ),
          keywords: const KeywordCriteria(include: ['day', 'heic'], exclude: ['night']),
          people: const PeopleCriteria(
            any: [anna, ben],
            none: [nameless],
            onlySelected: true,
            faces: FacePresence.recognised,
          ),
          dates: const [
            DateFilter(criterion: PresetDate(RelativeDatePreset.today)),
            DateFilter(field: DateField.uploaded, criterion: PresetDate(RelativeDatePreset.today)),
            DateFilter(field: DateField.modified, criterion: PresetDate(RelativeDatePreset.thisMonth)),
          ],
          location: const LocationCriteria(
            countries: {'Portugal'},
            states: {'Lisboa'},
            cities: {'Lisbon'},
            hasGps: true,
            near: GeoRadius(latitude: 38.7, longitude: -9.1, kilometres: 10),
          ),
          media: const MediaCriteria(
            kinds: {MediaKind.photo},
            livePhoto: false,
            screenshot: false,
            edited: false,
            formats: {FileFormat.heic},
            extensions: {'heic'},
            fileSize: NumRange(min: 1000000, max: 3000000),
            width: NumRange(min: 4000),
            height: NumRange(max: 4000),
            megapixels: NumRange(min: 12, max: 13),
            aspectRatio: NumRange(min: 1.3, max: 1.4),
            orientations: {PictureOrientation.landscape},
          ),
          camera: const CameraCriteria(
            makes: {'Apple'},
            models: {'iPhone 15 Pro'},
            lenses: {appleLens},
            iso: NumRange(max: 100),
            aperture: NumRange(max: 2),
            focalLength: NumRange(min: 6, max: 7),
            exposure: NumRange(max: 0.01),
            hasCameraInfo: true,
          ),
          organisation: const OrganisationCriteria(
            favourite: true,
            inAnyAlbum: true,
            albumsAny: [holidays],
            albumsNone: [work],
            stacked: false,
            hasDescription: true,
            rating: NumRange(min: 5),
          ),
        ),
        ['me-beach'],
      );
    });

    test('long lists of values work like short ones', () async {
      final manyAlbums = [for (var i = 0; i < 150; i++) NamedRef(id: 'al-none-$i', name: ''), work];
      final manyPeople = [for (var i = 0; i < 150; i++) NamedRef(id: 'p-none-$i', name: ''), ben];
      final manyOwners = {for (var i = 0; i < 150; i++) 'nobody-$i', pb};
      final manyCities = {for (var i = 0; i < 150; i++) 'City $i', 'Lisbon'};
      await expectFound(where(organisation: OrganisationCriteria(albumsAny: manyAlbums)), ['me-square', 'me-raw']);
      await expectFound(
        where(organisation: OrganisationCriteria(albumsNone: manyAlbums)),
        allBut(['me-square', 'me-raw']),
      );
      await expectFound(where(people: PeopleCriteria(any: manyPeople)), ['me-city', 'me-raw']);
      await expectFound(where(people: PeopleCriteria(none: manyPeople)), allBut(['me-city', 'me-raw']));
      await expectFound(where(people: PeopleCriteria(any: manyPeople, onlySelected: true)), ['me-raw']);
      await expectFound(where(location: LocationCriteria(cities: manyCities)), [
        'me-beach',
        'me-video-long',
        'pa-beach',
      ]);
      await expectFound(SkylabQuery.empty(), listed({pb}), owners: manyOwners);
    });
  });

  group('taken out by hand, and the second order (SL-005)', () {
    final videos = basic((f) => f.copyWith(mediaType: AssetType.video));

    test('an asset taken out of a search is not found, not counted and not confirmed', () async {
      final without = videos.copyWith(excluded: {'me-video-long', 'pb-video'});
      final request = req(without);

      expect(await idsOf(videos), ['pa-video', 'me-video-long', 'me-video-short', 'pb-video']);
      expect(await idsOf(without), ['pa-video', 'me-video-short']);
      expect(await sut.count(request), 2);
      expect(await sut.filterIds(request, ['pa-video', 'me-video-long', 'pb-video', 'me-video-short']), {
        'pa-video',
        'me-video-short',
      });
    });

    test('taking out an asset of somebody else, or one that does not exist, changes nothing', () async {
      final without = videos.copyWith(
        excluded: {'former-video', 'no-such-asset', "x'); DROP TABLE remote_asset_entity; --"},
      );

      expect(await idsOf(without), await idsOf(videos));
      expect(await idsOf(SkylabQuery.empty()), isNotEmpty, reason: 'the table is still there');
    });

    test('a second order decides between results the first leaves equal, and only between those', () async {
      // Photographs have no length: longest first leaves them all equal, after the videos.
      final byLength = SkylabQuery.empty().copyWith(sort: SearchSort.durationLongest);
      Future<List<RemoteAsset>> found(SearchSort? thenBy) => everything(req(byLength.copyWith(thenBy: () => thenBy)));
      bool isVideo(RemoteAsset asset) => (asset.durationMs ?? 0) > 0;

      final usual = await found(null);
      final aToZ = await found(SearchSort.fileName);
      final zToA = await found(SearchSort.fileNameDescending);
      List<String> videosOf(List<RemoteAsset> assets) => [for (final asset in assets.where(isVideo)) asset.id];
      List<String> photoNames(List<RemoteAsset> assets) => [
        for (final asset in assets.where((asset) => !isVideo(asset))) asset.name.toLowerCase(),
      ];

      expect(videosOf(aToZ), videosOf(usual), reason: 'videos differ in length: the first order decides');
      expect(videosOf(zToA), videosOf(usual));
      expect(aToZ.takeWhile(isVideo), hasLength(videosOf(usual).length), reason: 'videos first, as before');
      expect(photoNames(aToZ), [...photoNames(aToZ)]..sort());
      expect(photoNames(zToA), photoNames(aToZ).reversed.toList());
      expect(photoNames(usual), isNot(photoNames(aToZ)), reason: 'the usual second order is newest first');
      expect(
        {for (final asset in aToZ) asset.id},
        {for (final asset in usual) asset.id},
        reason: 'an order adds nothing',
      );
    });

    test('a second order by the same thing, or after the default order, says nothing', () async {
      final byLength = SkylabQuery.empty().copyWith(sort: SearchSort.durationLongest);

      expect(await idsOf(byLength.copyWith(thenBy: () => SearchSort.durationShortest)), await idsOf(byLength));
      expect(
        await idsOf(SkylabQuery.empty().copyWith(thenBy: () => SearchSort.fileName)),
        await idsOf(SkylabQuery.empty()),
      );
    });
  });

  group('order and pages', () {
    Future<void> expectOrder(SkylabQuery query, List<String> expected, {Set<String> owners = family}) async {
      expect(await idsOf(query, owners: owners), expected);
      expect(orderedModel(req(query, owners: owners)), expected, reason: 'the order as written in this file');
    }

    final videos = basic((f) => f.copyWith(mediaType: AssetType.video));

    test('newest and oldest taken', () async {
      const newestFirst = ['pa-video', 'me-video-long', 'me-video-short', 'pb-video'];
      await expectOrder(videos, newestFirst);
      await expectOrder(videos.copyWith(sort: SearchSort.takenNewest), newestFirst);
      await expectOrder(videos.copyWith(sort: SearchSort.takenOldest), newestFirst.reversed.toList());
    });

    test('a search the server would rank is listed newest first', () async {
      final ranked = basic((f) => f.copyWith(context: 'anything', mediaType: AssetType.video));
      expect(ranked.effectiveSort, SearchSort.automatic);
      await expectOrder(ranked, ['pa-video', 'me-video-long', 'me-video-short', 'pb-video']);
    });

    test('the day in the timeline comes before the moment taken, and equal moments go by ID', () async {
      final db = ctx.db;
      // Taken later in the day than me-raw, but in a time zone where it was still the day before.
      await ctx.newRemoteAsset(
        id: 'me-abroad',
        ownerId: me,
        createdAt: DateTime.utc(2025, 12, 4, 9),
        localDateTime: wall(2025, 12, 3, 23),
      );
      await db
          .into(db.remoteExifEntity)
          .insert(RemoteExifEntityCompanion.insert(assetId: 'me-abroad', rating: const Value(4)));
      final fourStars = basic((f) => f.copyWith(rating: const SearchRatingFilter(rating: Option.some(4))));
      expect(await idsOf(fourStars), ['me-raw', 'me-raw-jpg', 'me-abroad']);
      expect(await idsOf(fourStars.copyWith(sort: SearchSort.takenOldest)), ['me-abroad', 'me-raw', 'me-raw-jpg']);
    });

    test('assets that are equal in everything else go by ID, across libraries', () async {
      final moment = wall(2017, 7, 7, 7);
      for (final (id, owner) in [('tie-b', me), ('tie-a', pa), ('tie-d', me), ('tie-c', pb)]) {
        await ctx.newRemoteAsset(
          id: id,
          ownerId: owner,
          createdAt: moment,
          localDateTime: moment,
          width: 10,
          height: 10,
        );
        await (ctx.db.update(ctx.db.remoteAssetEntity)..where((row) => row.id.equals(id))).write(
          RemoteAssetEntityCompanion(name: const Value('tie.jpg'), uploadedAt: Value(moment), updatedAt: Value(moment)),
        );
      }
      final ties = basic((f) => f.copyWith(filename: 'tie.jpg'));
      for (final sort in SearchSort.values) {
        expect(await idsOf(ties.copyWith(sort: sort)), ['tie-a', 'tie-b', 'tie-c', 'tie-d'], reason: '$sort');
        final request = req(ties.copyWith(sort: sort));
        expect(
          [for (var offset = 0; offset < 4; offset++) (await sut.page(request, offset: offset, limit: 1)).single.id],
          ['tie-a', 'tie-b', 'tie-c', 'tie-d'],
          reason: '$sort, one at a time',
        );
      }
      final timeline = sut.timeline(req(ties), groupBy: GroupAssetsBy.day, origin: TimelineOrigin.search);
      expect((await timeline.assetSource(0, 10)).map((asset) => (asset as RemoteAsset).id), [
        'tie-a',
        'tie-b',
        'tie-c',
        'tie-d',
      ]);
    });

    test('newest upload', () async {
      await expectOrder(
        uploaded(const PresetDate(RelativeDatePreset.thisMonth)).copyWith(sort: SearchSort.uploadedNewest),
        ['pa-beach', 'me-beach', 'me-city', 'me-square', 'pa-video', 'me-video-long'],
      );
    });

    test('file name, whatever the case', () async {
      // Two files are called VID_0001.MOV: the newer one first.
      await expectOrder(videos.copyWith(sort: SearchSort.fileName), [
        'pb-video',
        'me-video-short',
        'pa-video',
        'me-video-long',
      ]);
      await expectOrder(
        where(
          media: const MediaCriteria(formats: {FileFormat.raw, FileFormat.heic}),
          sort: SearchSort.fileName,
        ),
        ['pa-sony', 'me-raw', 'pa-beach', 'me-beach', 'me-live'],
      );
    });

    test('largest file, highest resolution, longest', () async {
      await expectOrder(videos.copyWith(sort: SearchSort.fileSizeLargest), [
        'pa-video',
        'me-video-long',
        'pb-video',
        'me-video-short',
      ]);
      await expectOrder(videos.copyWith(sort: SearchSort.resolutionHighest), [
        'pa-video',
        'me-video-long',
        'me-video-short',
        'pb-video',
      ]);
      await expectOrder(videos.copyWith(sort: SearchSort.durationLongest), [
        'me-video-long',
        'pa-video',
        'pb-video',
        'me-video-short',
      ]);
    });

    test('highest rating', () async {
      await expectOrder(
        where(
          organisation: const OrganisationCriteria(rating: NumRange(min: 1)),
          sort: SearchSort.ratingHighest,
        ),
        ['pa-beach', 'me-beach', 'me-raw', 'me-raw-jpg', 'me-city', 'pa-sony', 'pa-sony-jpg', 'me-edited', 'me-live'],
      );
    });

    test('what has no value comes last, in every order', () async {
      final all = SkylabQuery.empty();
      Future<List<String>> sorted(SearchSort sort) => idsOf(all.copyWith(sort: sort));

      expect((await sorted(SearchSort.takenNewest)).last, 'me-nogroup');
      expect((await sorted(SearchSort.takenOldest)).last, 'me-nogroup');
      expect((await sorted(SearchSort.takenOldest)).first, 'pb-noexif');
      expect((await sorted(SearchSort.uploadedNewest)).last, 'me-noexif');
      expect((await sorted(SearchSort.uploadedNewest)).first, 'pa-beach');

      final bySize = await sorted(SearchSort.fileSizeLargest);
      expect(bySize.take(3), ['pa-video', 'me-video-long', 'pb-video']);
      expect(bySize.take(21).map((id) => byId[id]!.exif?.bytes), everyElement(isNotNull));
      expect(bySize.skip(21).map((id) => byId[id]!.exif?.bytes), everyElement(isNull));

      final byResolution = await sorted(SearchSort.resolutionHighest);
      expect(byResolution.take(2), ['me-raw', 'me-raw-jpg']);
      expect(byResolution[24], 'pb-odd');
      expect(byResolution.skip(25).map((id) => byId[id]!.size), everyElement(isNull));

      final byDuration = await sorted(SearchSort.durationLongest);
      expect(byDuration.take(5), ['me-video-long', 'pa-video', 'pb-video', 'me-audio', 'me-video-short']);
      expect(byDuration.skip(5).map((id) => byId[id]!.durationMs), everyElement(isNull));

      final byRating = await sorted(SearchSort.ratingHighest);
      expect(byRating.take(2), ['pa-beach', 'me-beach']);
      expect(byRating.skip(9).map((id) => byId[id]!.exif?.rating), everyElement(isNull));
    });

    test('every order is total and agrees with the rules, for every library choice', () async {
      for (final sort in SearchSort.values) {
        for (final owners in [
          family,
          {me},
          everyone,
        ]) {
          final query = SkylabQuery.empty().copyWith(sort: sort);
          expect(
            await idsOf(query, owners: owners),
            orderedModel(req(query, owners: owners)),
            reason: '$sort $owners',
          );
        }
      }
    });

    test('pages join up to the whole result without gaps or repeats', () async {
      for (final sort in SearchSort.values) {
        for (final query in [SkylabQuery.empty(), variety['names a camera']!, variety['not in an album']!]) {
          final request = req(query.copyWith(sort: sort));
          final whole = [for (final asset in await everything(request)) asset.id];
          for (final size in [1, 7, 32, 100]) {
            final paged = <String>[];
            for (var offset = 0; ; offset += size) {
              final page = await sut.page(request, offset: offset, limit: size);
              paged.addAll(page.map((asset) => asset.id));
              if (page.length < size) {
                break;
              }
              expect(page, hasLength(size));
            }
            expect(paged, whole, reason: '$sort in pages of $size');
          }
          expect(whole.toSet(), hasLength(whole.length));
        }
      }
    });

    test('a page beyond the end, or of no size, is empty', () async {
      final request = req(SkylabQuery.empty());
      expect(await sut.page(request, offset: 32, limit: 10), isEmpty);
      expect(await sut.page(request, offset: 1000, limit: 10), isEmpty);
      expect(await sut.page(request, offset: 0, limit: 0), isEmpty);
      expect(await sut.page(request, offset: 0, limit: -1), isEmpty);
      expect(await sut.page(request, offset: 31, limit: 10), hasLength(1));
      // A negative offset is the start.
      expect(await sut.page(request, offset: -5, limit: 2), await sut.page(request, offset: 0, limit: 2));
    });
  });

  group('count', () {
    test('is the length of the fully paged result', () async {
      for (final MapEntry(key: name, value: query) in variety.entries) {
        for (final owners in [
          family,
          {me},
          everyone,
        ]) {
          final request = req(query, owners: owners);
          var paged = 0;
          for (var offset = 0; ; offset += 5) {
            final page = await sut.page(request, offset: offset, limit: 5);
            paged += page.length;
            if (page.length < 5) {
              break;
            }
          }
          expect(await sut.count(request), paged, reason: '"$name" for $owners');
        }
      }
    });

    test('does not depend on the order', () async {
      for (final sort in SearchSort.values) {
        expect(await sut.count(req(SkylabQuery.empty().copyWith(sort: sort))), 32);
        expect(await sut.count(req(variety['names a camera']!.copyWith(sort: sort))), 18);
      }
    });
  });

  group('an even sample of a library, for measuring what a search is unrelated to (SL-005)', () {
    Future<List<String>> everything(Set<String> owners) => sut.sampleIds(owners, 100000);

    test('all there is when that is no more than asked for, and only what can be searched', () async {
      final mine = await everything({me});
      expect(mine, isNotEmpty);
      expect(mine, containsAll(['me-beach', 'me-city', 'me-square']));
      // Not the trash, the archive, the locked folder, or the hidden half of a live photo.
      expect(mine.toSet().intersection({'me-trashed', 'me-archived', 'me-locked', 'me-live-motion'}), isEmpty);
      expect(mine, [...mine]..sort(), reason: 'in the order of the IDs');
      expect(mine.toSet(), hasLength(mine.length));

      expect(await sut.sampleIds({me}, 100000, archive: true), ['me-archived']);
    });

    test('only of the owners it is asked about', () async {
      final mine = (await everything({me})).toSet();
      final partner = (await everything({pa})).toSet();
      expect(partner, contains('pa-video'));
      expect(partner.intersection(mine), isEmpty);
      expect((await everything({me, pa})).toSet(), {...mine, ...partner});
      expect(await everything({former}), isNot(contains('me-beach')));
      expect(await sut.sampleIds(const {}, 10), isEmpty, reason: 'no owner, nothing');
      expect(await sut.sampleIds({me}, 0), isEmpty);
    });

    test('every k-th asset: as many as asked for, spread over the whole, the same every time', () async {
      for (var n = 0; n < 1000; n++) {
        await ctx.newRemoteAsset(id: 'bulk-${n.toString().padLeft(4, '0')}', ownerId: me);
      }
      final all = await everything({me});
      final sample = await sut.sampleIds({me}, 300);

      expect(sample, hasLength(300));
      expect(all, containsAll(sample));
      expect(sample, [...sample]..sort());
      expect(await sut.sampleIds({me}, 300), sample, reason: 'the library did not change, nor does the sample');
      // Even: no stretch of the library is left out or taken twice as often as another.
      final positions = [for (final id in sample) all.indexOf(id)];
      final gaps = [for (var i = 1; i < positions.length; i++) positions[i] - positions[i - 1]];
      expect(gaps.reduce((a, b) => a < b ? a : b), greaterThanOrEqualTo(all.length ~/ 300));
      expect(gaps.reduce((a, b) => a > b ? a : b), lessThanOrEqualTo(all.length ~/ 300 + 1));
      expect(positions.last, all.length - 1);

      // One more asset moves it a little, and only a little.
      await ctx.newRemoteAsset(id: 'bulk-0500a', ownerId: me);
      final after = await sut.sampleIds({me}, 300);
      expect(after, hasLength(300));
      expect(after.toSet().intersection(sample.toSet()).length, greaterThan(100));
    });
  });

  group('filterIds', () {
    final apple = basic((f) => f.copyWith(camera: const SearchCameraFilter(make: 'Apple')));

    test('keeps the candidates that match', () async {
      const candidates = [
        'me-beach',
        'me-city',
        'me-square',
        'pa-video',
        'pb-berlin',
        'former-beach',
        'stranger-party',
        'me-trashed',
        'me-archived',
        'me-locked',
        'me-live-motion',
        'no-such-asset',
      ];
      expect(await sut.filterIds(req(apple), candidates), {'me-beach', 'me-city', 'pa-video'});
      expect(await sut.filterIds(req(SkylabQuery.empty()), candidates), {
        'me-beach',
        'me-city',
        'me-square',
        'pa-video',
        'pb-berlin',
      });
      expect(await sut.filterIds(req(apple, owners: {pa}), candidates), {'pa-video'});
      expect(await sut.filterIds(req(apple, owners: everyone), candidates), {
        'me-beach',
        'me-city',
        'pa-video',
        'former-beach',
      });
    });

    test('never returns an ID that was not a candidate', () async {
      expect(await sut.filterIds(req(apple), ['pa-video']), {'pa-video'});
      expect(await sut.filterIds(req(apple), ['pb-berlin']), isEmpty);
    });

    test('unknown IDs, repeated IDs and no IDs', () async {
      expect(await sut.filterIds(req(SkylabQuery.empty()), ['nope', '', "'; --", 'ME-BEACH', '%']), isEmpty);
      expect(await sut.filterIds(req(SkylabQuery.empty()), ['me-beach', 'me-beach', 'nope', 'me-beach']), {'me-beach'});
      expect(await sut.filterIds(req(SkylabQuery.empty()), const []), isEmpty);
      expect(await sut.filterIds(req(SkylabQuery.empty(), owners: const {}), ['me-beach']), isEmpty);
    });

    test('is the matching part of the candidates for every kind of search', () async {
      final candidates = [for (final fx in fixtures.where((fx) => fx.id.length.isEven)) fx.id, 'no-such-asset'];
      for (final MapEntry(key: name, value: query) in variety.entries) {
        final request = req(query, owners: everyone);
        expect(
          await sut.filterIds(request, candidates),
          model(request).toSet().intersection(candidates.toSet()),
          reason: name,
        );
      }
    });

    test('keeps to the owners', () async {
      expect(await sut.filterIds(req(SkylabQuery.empty(), owners: {me}), byId.keys), listed({me}));
      expect(await sut.filterIds(req(SkylabQuery.empty()), byId.keys), listed());
      expect(await sut.filterIds(req(SkylabQuery.empty(), owners: {stranger}), byId.keys), {'stranger-party'});
    });

    test('copes with 2,000 candidates', () async {
      final db = ctx.db;
      // 2,000 more of mine (every other one a video) and 500 of the former partner.
      await db.batch((batch) {
        batch.insertAll(db.remoteAssetEntity, [
          for (var i = 0; i < 2500; i++)
            RemoteAssetEntityCompanion.insert(
              id: 'bulk-$i',
              name: 'bulk_$i.jpg',
              type: i.isEven ? AssetType.image : AssetType.video,
              checksum: 'bulk-checksum-$i',
              ownerId: i < 2000 ? me : former,
              visibility: AssetVisibility.timeline,
              createdAt: Value(DateTime.utc(2015, 1, 1).add(Duration(minutes: i))),
              groupDate: const Value('2015-01-01'),
            ),
        ]);
      });
      final candidates = [for (var i = 0; i < 2500; i++) 'bulk-$i', for (var i = 0; i < 500; i++) 'unknown-$i'];
      final mine = {for (var i = 0; i < 2000; i++) 'bulk-$i'};

      expect(await sut.filterIds(req(SkylabQuery.empty()), candidates), mine);
      expect(await sut.filterIds(req(basic((f) => f.copyWith(mediaType: AssetType.video))), candidates), {
        for (var i = 1; i < 2000; i += 2) 'bulk-$i',
      });
      expect(await sut.filterIds(req(SkylabQuery.empty()), [...candidates, 'me-beach', 'former-beach']), {
        ...mine,
        'me-beach',
      });
      expect(await sut.filterIds(req(SkylabQuery.empty(), owners: {pa}), candidates), isEmpty);
      expect(await sut.count(req(SkylabQuery.empty(), owners: {me})), 2023);
    });
  });

  group('timeline', () {
    /// The date parts of a bucket, as text.
    String dayOf(DateTime date) =>
        '${date.year.toString().padLeft(4, '0')}-${date.month.toString().padLeft(2, '0')}-${date.day.toString().padLeft(2, '0')}';

    /// The device day an asset was uploaded on.
    String? uploadDay(Fx fx) => fx.uploadedAt == null ? null : dayOf(fx.uploadedAt!.toLocal());

    Future<List<RemoteAsset>> assetsOf(TimelineQuery timeline, {int pageSize = 1000}) async {
      final assets = <RemoteAsset>[];
      for (var offset = 0; ; offset += pageSize) {
        final page = await timeline.assetSource(offset, pageSize);
        assets.addAll(page.cast<RemoteAsset>());
        if (page.length < pageSize) {
          return assets;
        }
      }
    }

    /// Buckets and assets of [timeline] describe the same list: every bucket's
    /// run of assets has that bucket's date (cut to [length] characters), and
    /// nothing is left over. Returns the asset IDs in order.
    Future<List<String>> expectConsistent(
      TimelineQuery timeline, {
      required String? Function(Fx fx) day,
      int length = 10,
    }) async {
      final buckets = await timeline.bucketSource().first;
      final assets = await assetsOf(timeline);
      expect(buckets.fold<int>(0, (sum, bucket) => sum + bucket.assetCount), assets.length);

      var offset = 0;
      DateTime? previous;
      for (final bucket in buckets.cast<TimeBucket>()) {
        expect(bucket.assetCount, greaterThan(0));
        expect(bucket.date.isUtc, isFalse);
        if (previous != null) {
          expect(bucket.date.isBefore(previous), isTrue, reason: 'buckets are newest first and distinct');
        }
        previous = bucket.date;
        final run = assets.skip(offset).take(bucket.assetCount);
        expect(run.first.id, isNotEmpty);
        for (final asset in run) {
          expect(
            day(byId[asset.id]!)!.substring(0, length),
            dayOf(bucket.date).substring(0, length),
            reason: '${asset.id} in the bucket of ${bucket.date}',
          );
        }
        offset += bucket.assetCount;
      }
      expect(offset, assets.length);
      // Paging in small steps gives the same list.
      expect(
        [for (final asset in await assetsOf(timeline, pageSize: 3)) asset.id],
        [for (final asset in assets) asset.id],
      );
      return [for (final asset in assets) asset.id];
    }

    TimelineQuery timelineOf(
      SkylabQuery query, {
      GroupAssetsBy groupBy = GroupAssetsBy.day,
      bool collapseStacks = false,
      Set<String> owners = family,
    }) => sut.timeline(
      req(query, owners: owners),
      groupBy: groupBy,
      origin: TimelineOrigin.search,
      collapseStacks: collapseStacks,
    );

    test('carries the origin it was given', () {
      expect(timelineOf(SkylabQuery.empty()).origin, TimelineOrigin.search);
      expect(
        sut.timeline(req(SkylabQuery.empty()), groupBy: GroupAssetsBy.day, origin: TimelineOrigin.person).origin,
        TimelineOrigin.person,
      );
    });

    test('by day: buckets and assets agree, newest first, without the undated asset', () async {
      final timeline = timelineOf(SkylabQuery.empty());
      final ids = await expectConsistent(timeline, day: (fx) => fx.day);
      expect(ids, orderedModel(req(SkylabQuery.empty()))..remove('me-nogroup'));
      expect(ids, hasLength(31));

      final buckets = (await timeline.bucketSource().first).cast<TimeBucket>();
      expect(buckets.first.date, DateTime(2026, 12, 4));
      expect(buckets.first.assetCount, 2);
      expect(buckets.last.date, DateTime(2018, 1, 20));
      // me-square (30 November, 23:30) and the two Sony files.
      expect(buckets.singleWhere((bucket) => bucket.date == DateTime(2026, 11, 30)).assetCount, 3);
      expect(buckets.singleWhere((bucket) => bucket.date == DateTime(2026, 12)).assetCount, 1);
      expect(buckets.singleWhere((bucket) => bucket.date == DateTime(2025, 12, 4)).assetCount, 2);
    });

    test('"auto" groups by day', () async {
      final byDay = await timelineOf(SkylabQuery.empty()).bucketSource().first;
      final auto = await timelineOf(SkylabQuery.empty(), groupBy: GroupAssetsBy.auto).bucketSource().first;
      expect(auto, byDay);
      expect(auto, hasLength(greaterThan(20)));
    });

    test('by month: buckets and assets agree', () async {
      final timeline = timelineOf(SkylabQuery.empty(), groupBy: GroupAssetsBy.month);
      final ids = await expectConsistent(timeline, day: (fx) => fx.day, length: 7);
      expect(ids, orderedModel(req(SkylabQuery.empty()))..remove('me-nogroup'));

      final buckets = (await timeline.bucketSource().first).cast<TimeBucket>();
      expect(buckets.first.date, DateTime(2026, 12));
      expect(buckets.first.assetCount, 5);
      expect(buckets[1].date, DateTime(2026, 11));
      expect(buckets[1].assetCount, 5);
      expect(buckets.singleWhere((bucket) => bucket.date == DateTime(2022, 3)).assetCount, 5);
    });

    test('without grouping: one bucket with everything, or none when nothing matches', () async {
      final timeline = timelineOf(SkylabQuery.empty(), groupBy: GroupAssetsBy.none);
      final buckets = await timeline.bucketSource().first;
      expect(buckets, hasLength(1));
      expect(buckets.single, isNot(isA<TimeBucket>()));
      expect(buckets.single.assetCount, 31);
      expect(
        (await assetsOf(timeline)).map((asset) => asset.id),
        orderedModel(req(SkylabQuery.empty()))..remove('me-nogroup'),
      );

      final nothing = timelineOf(basic((f) => f.copyWith(filename: 'no such file')), groupBy: GroupAssetsBy.none);
      expect(await nothing.bucketSource().first, isEmpty);
      expect(await nothing.assetSource(0, 10), isEmpty);
      expect(await timelineOf(basic((f) => f.copyWith(filename: 'no such file'))).bucketSource().first, isEmpty);
    });

    test('lists what the search finds, for every kind of search and grouping', () async {
      for (final MapEntry(key: name, value: query) in variety.entries) {
        for (final owners in [family, everyone]) {
          final request = req(query, owners: owners);
          final expected = orderedModel(req(query.copyWith(sort: SearchSort.takenNewest), owners: owners))
            ..remove('me-nogroup');
          final reason = '"$name" for $owners';
          expect(
            await expectConsistent(timelineOf(query, owners: owners), day: (fx) => fx.day),
            expected,
            reason: reason,
          );
          expect(
            await expectConsistent(
              timelineOf(query, owners: owners, groupBy: GroupAssetsBy.month),
              day: (fx) => fx.day,
              length: 7,
            ),
            expected,
            reason: reason,
          );
          final flat = sut.timeline(request, groupBy: GroupAssetsBy.none, origin: TimelineOrigin.search);
          final flatBuckets = await flat.bucketSource().first;
          expect(flatBuckets.fold<int>(0, (sum, bucket) => sum + bucket.assetCount), expected.length, reason: reason);
          expect((await assetsOf(flat)).map((asset) => asset.id), expected, reason: reason);
        }
      }
    });

    test('orders other than "newest upload" are listed by date taken, newest first', () async {
      final expected = orderedModel(req(SkylabQuery.empty()))..remove('me-nogroup');
      for (final sort in SearchSort.values.where((sort) => sort != SearchSort.uploadedNewest)) {
        expect(
          await expectConsistent(timelineOf(SkylabQuery.empty().copyWith(sort: sort)), day: (fx) => fx.day),
          expected,
          reason: '$sort',
        );
      }
    });

    test('collapsing stacks keeps the primary asset only', () async {
      final timeline = timelineOf(SkylabQuery.empty(), collapseStacks: true);
      final ids = await expectConsistent(timeline, day: (fx) => fx.day);
      expect(
        ids,
        orderedModel(req(SkylabQuery.empty()))..removeWhere({'me-nogroup', 'me-raw-jpg', 'pa-sony-jpg'}.contains),
      );
      expect(ids, containsAll(['me-raw', 'pa-sony']));

      final buckets = (await timeline.bucketSource().first).cast<TimeBucket>();
      expect(buckets.singleWhere((bucket) => bucket.date == DateTime(2025, 12, 4)).assetCount, 1);
      expect(buckets.singleWhere((bucket) => bucket.date == DateTime(2026, 11, 30)).assetCount, 2);

      for (final groupBy in [GroupAssetsBy.month, GroupAssetsBy.none]) {
        final other = timelineOf(SkylabQuery.empty(), collapseStacks: true, groupBy: groupBy);
        final counted = (await other.bucketSource().first).fold<int>(0, (sum, bucket) => sum + bucket.assetCount);
        expect(counted, 29);
        expect((await assetsOf(other)).map((asset) => asset.id), ids);
      }
    });

    test('collapsing stacks: a stack whose primary asset does not match is not listed', () async {
      // Of each stack only the JPEG matches, and that is not the primary asset.
      final jpegs = where(media: const MediaCriteria(formats: {FileFormat.jpeg}));
      final expanded = await expectConsistent(timelineOf(jpegs), day: (fx) => fx.day);
      final collapsed = await expectConsistent(timelineOf(jpegs, collapseStacks: true), day: (fx) => fx.day);
      expect(expanded, containsAll(['me-raw-jpg', 'pa-sony-jpg']));
      expect(collapsed, [...expanded]..removeWhere({'me-raw-jpg', 'pa-sony-jpg'}.contains));

      final raws = where(media: const MediaCriteria(formats: {FileFormat.raw}));
      expect(await expectConsistent(timelineOf(raws, collapseStacks: true), day: (fx) => fx.day), [
        'pa-sony',
        'me-raw',
      ]);
    });

    test('newest upload: grouped and ordered by the device day of the upload', () async {
      final query = SkylabQuery.empty().copyWith(sort: SearchSort.uploadedNewest);
      final timeline = timelineOf(query);
      final ids = await expectConsistent(timeline, day: uploadDay);
      // Without the asset that has no upload time; the undated one has one.
      expect(ids, orderedModel(req(query))..remove('me-noexif'));
      expect(ids, hasLength(31));
      expect(ids, contains('me-nogroup'));

      final buckets = (await timeline.bucketSource().first).cast<TimeBucket>();
      // Uploaded today: pa-beach, me-beach and, in the first moment of the day, me-city.
      expect(buckets.first.date, DateTime(2026, 12, 4));
      expect(buckets.first.assetCount, 3);
      expect(ids.take(3), ['pa-beach', 'me-beach', 'me-city']);
      // Uploaded in the last millisecond of yesterday.
      expect(buckets[1].date, DateTime(2026, 12, 3));
      expect(buckets[1].assetCount, 1);
      expect(ids[3], 'me-square');
      expect(buckets.singleWhere((bucket) => bucket.date == DateTime(2025, 12, 31)).assetCount, 1);
      expect(buckets.singleWhere((bucket) => bucket.date == DateTime(2026)).assetCount, 1);
    });

    test('newest upload by month and without grouping', () async {
      final query = SkylabQuery.empty().copyWith(sort: SearchSort.uploadedNewest);
      final expected = orderedModel(req(query))..remove('me-noexif');
      final byMonth = timelineOf(query, groupBy: GroupAssetsBy.month);
      expect(await expectConsistent(byMonth, day: uploadDay, length: 7), expected);
      final months = (await byMonth.bucketSource().first).cast<TimeBucket>();
      expect(months.first.date, DateTime(2026, 12));
      expect(months.first.assetCount, 6);
      expect(months.singleWhere((bucket) => bucket.date == DateTime(2025, 12)).assetCount, 2);

      final flat = timelineOf(query, groupBy: GroupAssetsBy.none);
      expect((await flat.bucketSource().first).single.assetCount, 31);
      expect((await assetsOf(flat)).map((asset) => asset.id), expected);
    });

    test('newest upload with collapsed stacks and a search', () async {
      final query = where(
        camera: const CameraCriteria(makes: {'Canon', 'Sony'}),
        sort: SearchSort.uploadedNewest,
      );
      // me-raw was uploaded on 30 November 2026 at 23:59, the Sony file at noon that day.
      expect(await expectConsistent(timelineOf(query, collapseStacks: true), day: uploadDay), [
        'me-square',
        'me-raw',
        'pa-sony',
      ]);
    });

    test('keeps to the owners', () async {
      for (final owners in [
        {me},
        {pa},
        {pb, former},
        everyone,
      ]) {
        for (final sort in [SearchSort.automatic, SearchSort.uploadedNewest]) {
          final timeline = timelineOf(SkylabQuery.empty().copyWith(sort: sort), owners: owners);
          final assets = await assetsOf(timeline);
          expect({for (final asset in assets) asset.ownerId}.difference(owners), isEmpty);
          expect({for (final asset in assets) asset.ownerId}, owners);
          final counted = (await timeline.bucketSource().first).fold<int>(0, (sum, bucket) => sum + bucket.assetCount);
          expect(counted, assets.length);
        }
      }
      final formerOnly = await assetsOf(timelineOf(SkylabQuery.empty(), owners: {former}));
      expect(formerOnly.map((asset) => asset.id), ['former-beach', 'former-video', 'former-potsdam']);
    });

    group('is live', () {
      /// The next emission of the bucket stream, or a failure when there is none.
      Future<List<Bucket>> next(StreamIterator<List<Bucket>> buckets) async {
        expect(await buckets.moveNext().timeout(const Duration(seconds: 5)), isTrue);
        return buckets.current;
      }

      int total(List<Bucket> buckets) => buckets.fold<int>(0, (sum, bucket) => sum + bucket.assetCount);

      test('the buckets are emitted again after an asset is added', () async {
        final timeline = timelineOf(SkylabQuery.empty());
        final buckets = StreamIterator(timeline.bucketSource());
        addTearDown(buckets.cancel);
        expect(total(await next(buckets)), 31);

        await ctx.newRemoteAsset(
          id: 'me-new',
          ownerId: me,
          createdAt: wall(2026, 12, 4, 14),
          localDateTime: wall(2026, 12, 4, 14),
        );
        final after = await next(buckets);
        expect(total(after), 32);
        expect((after.first as TimeBucket).date, DateTime(2026, 12, 4));
        expect(after.first.assetCount, 3);
        expect((await timeline.assetSource(0, 1)).single, isA<RemoteAsset>().having((a) => a.id, 'id', 'me-new'));

        // Someone else's new asset changes the table, but not the buckets.
        await ctx.newRemoteAsset(
          id: 'former-new',
          ownerId: former,
          createdAt: wall(2026, 12, 4, 14),
          localDateTime: wall(2026, 12, 4, 14),
        );
        expect(total(await next(buckets)), 32);
      });

      test('without grouping, too', () async {
        final buckets = StreamIterator(timelineOf(SkylabQuery.empty(), groupBy: GroupAssetsBy.none).bucketSource());
        addTearDown(buckets.cancel);
        expect((await next(buckets)).single.assetCount, 31);
        await ctx.newRemoteAsset(
          id: 'me-new',
          ownerId: me,
          createdAt: wall(2026, 12, 4, 14),
          localDateTime: wall(2026, 12, 4, 14),
        );
        expect((await next(buckets)).single.assetCount, 32);
        await (ctx.db.delete(ctx.db.remoteAssetEntity)..where((row) => row.ownerId.equals(me))).go();
        expect((await next(buckets)).single.assetCount, 9);
      });

      test('after a change to EXIF data the search looks at', () async {
        final db = ctx.db;
        final buckets = StreamIterator(
          timelineOf(basic((f) => f.copyWith(camera: const SearchCameraFilter(make: 'Leica')))).bucketSource(),
        );
        addTearDown(buckets.cancel);
        expect(await next(buckets), isEmpty);
        await (db.update(
          db.remoteExifEntity,
        )..where((row) => row.assetId.equals('me-beach'))).write(const RemoteExifEntityCompanion(make: Value('Leica')));
        expect(total(await next(buckets)), 1);
      });

      test('after a change to faces, people, albums or stacks the search looks at', () async {
        final db = ctx.db;

        final withCarl = StreamIterator(
          timelineOf(
            where(
              people: const PeopleCriteria(
                any: [NamedRef(id: 'p-carl', name: 'Carl')],
              ),
            ),
          ).bucketSource(),
        );
        addTearDown(withCarl.cancel);
        expect(await next(withCarl), isEmpty);
        await ctx.newFace(assetId: 'me-fiji', personId: 'p-carl');
        expect(total(await next(withCarl)), 1);

        final unnamed = StreamIterator(
          timelineOf(where(people: const PeopleCriteria(faces: FacePresence.unnamed))).bucketSource(),
        );
        addTearDown(unnamed.cancel);
        expect(total(await next(unnamed)), 3);
        await (db.update(
          db.personEntity,
        )..where((row) => row.id.equals('p-ben'))).write(const PersonEntityCompanion(name: Value('')));
        // me-city now shows an unnamed person as well.
        expect(total(await next(unnamed)), 4);

        final inWork = StreamIterator(
          timelineOf(where(organisation: const OrganisationCriteria(albumsAny: [work]))).bucketSource(),
        );
        addTearDown(inWork.cancel);
        expect(total(await next(inWork)), 2);
        await ctx.newRemoteAlbumAsset(albumId: 'al-work', assetId: 'me-fiji');
        expect(total(await next(inWork)), 3);

        final collapsed = StreamIterator(timelineOf(SkylabQuery.empty(), collapseStacks: true).bucketSource());
        addTearDown(collapsed.cancel);
        expect(total(await next(collapsed)), 29);
        await (db.update(
          db.stackEntity,
        )..where((row) => row.id.equals('st-me'))).write(const StackEntityCompanion(primaryAssetId: Value('nothing')));
        expect(total(await next(collapsed)), 28);
      });
    });
  });

  group('facets', () {
    test('distinct values of the chosen libraries, by name', () async {
      final facets = await sut.facets(family);
      // No empty make (me-diagram), nothing from hidden, locked, archived or trashed assets.
      expect(facets.makes, ['Apple', 'Canon', 'Epson', 'FUJIFILM', 'samsung', 'Sony']);
      expect(facets.models, [
        'EOS R5',
        'ILCE-7M4',
        'iPhone 12',
        'iPhone 14',
        'iPhone 15 Pro',
        'Perfection V600',
        'Pinhole',
        'SM-S918B',
        'X-T5',
      ]);
      expect(facets.lenses, [
        'FE 24-70mm F2.8 GM II',
        appleLens,
        'RF24-70mm F2.8 L IS USM',
        'RF85mm F1.2 L USM',
        'XF33mmF1.4 R LM WR',
      ]);
      expect(facets.countries, ['Fiji', 'Germany', 'Portugal']);
      expect(facets.states, ['Berlin', 'Lisboa', 'Northern']);
      expect(facets.cities, ['Berlin', 'Lisbon', 'Taveuni']);
    });

    test('file extensions in lower case, the most frequent first', () async {
      // 13 jpg, 5 png, 3 heic, 2 mov, 2 mp4, then one each by name. "halfgps" and "jpg" have none.
      expect((await sut.facets(family)).extensions, [
        'jpg',
        'png',
        'heic',
        'mov',
        'mp4',
        'arw',
        'dng',
        'jpeg',
        'm4a',
        'pdf',
      ]);
    });

    test('what is no extension is left out', () async {
      final db = ctx.db;
      Future<void> rename(String id, String name) => (db.update(
        db.remoteAssetEntity,
      )..where((row) => row.id.equals(id))).write(RemoteAssetEntityCompanion(name: Value(name)));
      await rename('pb-berlin', 'IMG_1234.jpg (1)');
      await rename('pb-noexif', 'trailing dot.');
      await rename('pb-video', 'a.verylongextension');
      await rename('pb-odd', '.HEIC');
      expect((await sut.facets({pb})).extensions, ['heic']);
    });

    test('keep to the owners', () async {
      final mine = await sut.facets({me});
      expect(mine.makes, ['Apple', 'Canon', 'Epson']);
      expect(mine.countries, ['Fiji', 'Germany', 'Portugal']);
      expect(mine.extensions, ['jpg', 'png', 'heic', 'dng', 'm4a', 'mov', 'mp4', 'pdf']);

      final partnerB = await sut.facets({pb});
      expect(partnerB.makes, ['FUJIFILM']);
      expect(partnerB.models, ['Pinhole', 'X-T5']);
      expect(partnerB.cities, ['Berlin']);
      expect(partnerB.extensions, ['jpeg', 'jpg', 'mp4', 'png']);

      final formerPartner = await sut.facets({former});
      expect(formerPartner.makes, ['Apple', 'Leica']);
      expect(formerPartner.models, ['iPhone 15 Pro', 'Q3']);
      expect(formerPartner.lenses, [appleLens, 'Summilux 28 f/1.7 ASPH.']);
      expect(formerPartner.cities, ['Lisbon', 'Potsdam']);
      expect(formerPartner.states, ['Brandenburg', 'Lisboa']);
      expect(formerPartner.extensions, ['heic', 'mov', 'tiff']);

      final all = await sut.facets(everyone);
      expect(all.makes, ['Apple', 'Canon', 'Epson', 'FUJIFILM', 'Leica', 'Nokia', 'samsung', 'Sony']);
      expect(all.countries, ['Fiji', 'Germany', 'Norway', 'Portugal']);
      expect(all.extensions, contains('tiff'));

      final nobody = await sut.facets({'nobody'});
      expect(nobody.makes, isEmpty);
      expect(nobody.extensions, isEmpty);
    });
  });

  group('places', () {
    test('one entry per city, by name, with the most recent asset there', () async {
      final places = await sut.places(family);
      expect(places.map((place) => place.city), ['Berlin', 'Lisbon', 'Taveuni']);
      expect(places.map((place) => place.assetId), ['me-city', 'pa-beach', 'me-fiji']);
    });

    test('keep to the owners; hidden, locked, archived and trashed assets make no place', () async {
      expect((await sut.places({me})).map((place) => (place.city, place.assetId)), [
        ('Berlin', 'me-city'),
        ('Lisbon', 'me-beach'),
        ('Taveuni', 'me-fiji'),
      ]);
      final partnerA = await sut.places({pa});
      expect(partnerA.map((place) => place.city), ['Berlin', 'Lisbon']);
      // The two Sony files were taken at the same moment: either will do.
      expect(partnerA.first.assetId, anyOf('pa-sony', 'pa-sony-jpg'));
      expect(partnerA.last.assetId, 'pa-beach');
      expect((await sut.places({former})).map((place) => (place.city, place.assetId)), [
        ('Lisbon', 'former-beach'),
        ('Potsdam', 'former-potsdam'),
      ]);
      expect((await sut.places(everyone)).map((place) => (place.city, place.assetId)), [
        ('Berlin', 'me-city'),
        ('Lisbon', 'former-beach'),
        ('Oslo', 'stranger-party'),
        ('Potsdam', 'former-potsdam'),
        ('Taveuni', 'me-fiji'),
      ]);
      expect(await sut.places({'nobody'}), isEmpty);
    });
  });

  group('personIdsIn', () {
    test('the people with a face that counts on a listed asset', () async {
      // Not the ghost: only hidden or removed faces, or faces on trashed and archived assets.
      expect(await sut.personIdsIn(family), {'p-anna', 'p-ben', 'p-unnamed'});
      expect(await sut.personIdsIn({me}), {'p-anna', 'p-ben', 'p-unnamed'});
    });

    test('keeps to the owners', () async {
      expect(await sut.personIdsIn({pa}), {'p-anna'});
      expect(await sut.personIdsIn({pb}), isEmpty);
      expect(await sut.personIdsIn({former}), {'p-anna', 'p-carl'});
      expect(await sut.personIdsIn({stranger}), {'p-dora'});
      expect(await sut.personIdsIn(everyone), {'p-anna', 'p-ben', 'p-unnamed', 'p-carl', 'p-dora'});
      expect(await sut.personIdsIn({'nobody'}), isEmpty);
    });
  });
}
