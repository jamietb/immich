// SL-007 – View in timeline: the position of one asset in a timeline.
//
// A timeline knows how many assets each of its days holds (its buckets), so the first
// position of the asset's day is a sum and costs nothing. Within the day the timeline's own
// pages are read (for the main timeline a page is the assets of that day, from the index:
// perf/timeline_window.dart) and the asset is picked out by its ID. Nothing before the day
// is read, nothing is scrolled through, and what was read is the part of the timeline that
// is about to be shown, so the grid needs no second read.
//
// The asset is found by ID, never by time alone: photographs of a burst and files without a
// date of their own share an instant, and the order among them is the database's.

import 'dart:math' as math;

import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/timeline.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/skylab/locate/locate_model.dart';

/// One bucket of a timeline and the position of its first asset.
typedef LocateBucket = ({Bucket bucket, int firstAssetIndex});

/// How a search in a timeline ended.
enum LocateEnd {
  found,

  /// The timeline has the asset's day, and the asset is not in it.
  notInItsDay,

  /// The timeline has no such day.
  noSuchDay,

  /// The timeline changed while it was read (a sync wrote to it): worth another try.
  changed,

  cancelled,
}

class LocateResult {
  final LocateEnd end;

  /// The asset's position in the timeline, when [end] is [LocateEnd.found].
  final int? index;

  /// The first position of the asset's day (or month), when the timeline has it.
  final int? dayIndex;

  /// How many pages of the timeline were read.
  final int reads;

  const LocateResult(this.end, {this.index, this.dayIndex, this.reads = 0});

  bool get found => end == LocateEnd.found;

  @override
  String toString() => '${end.name}(index: $index, day: $dayIndex, reads: $reads)';
}

/// A page of the timeline as the search reads it. The timeline's own page size.
const kLocatePage = 1024;

/// A day with more assets than this is not read from its start: the place is first narrowed
/// down by time.
const kLocateScanLimit = 4 * kLocatePage;

/// How many pages are read on each side of a place where time alone no longer says which
/// way the asset lies, before giving up.
const kLocateTiePages = 8;

/// Within a month the timeline is ordered by the day an asset is shown under and then by its
/// instant. The day is the local date where it was taken, so an asset can stand before one
/// with a later instant; never by more than the widest span of local times (UTC-12 to
/// UTC+14).
const kLocateMonthSlack = Duration(hours: 26);

/// "2024-05-17" for a bucket of a day.
String locateDayOf(DateTime date) =>
    '${date.year.toString().padLeft(4, '0')}-${date.month.toString().padLeft(2, '0')}-'
    '${date.day.toString().padLeft(2, '0')}';

/// The bucket that holds [day], if the timeline has one, and whether that bucket may hold
/// more than the one day.
///
/// A timeline grouped by day has a bucket for the day itself. One grouped by month has a
/// bucket dated the first of the month for all of its days. Which of the two a timeline is
/// can only be told from its buckets: when every one of them is dated a first, it is taken
/// to be grouped by month (for a timeline grouped by day that merely costs some care).
({LocateBucket entry, bool severalDays})? bucketOfDay(List<LocateBucket> buckets, String day) {
  if (day.length < 10) {
    return null;
  }
  LocateBucket? exact;
  var everyBucketOnAFirst = true;
  for (final entry in buckets) {
    final bucket = entry.bucket;
    if (bucket is! TimeBucket) {
      return null;
    }
    if (exact == null && locateDayOf(bucket.date) == day) {
      exact = entry;
    }
    everyBucketOnAFirst = everyBucketOnAFirst && bucket.date.day == 1;
  }
  if (exact != null) {
    return (entry: exact, severalDays: everyBucketOnAFirst);
  }
  if (!everyBucketOnAFirst) {
    return null;
  }
  final month = day.substring(0, 7);
  for (final entry in buckets) {
    if (locateDayOf((entry.bucket as TimeBucket).date).startsWith(month)) {
      return (entry: entry, severalDays: true);
    }
  }
  return null;
}

/// Finds [key], shown under [day] and ordered by [createdAt], in the timeline of [service]
/// whose buckets are [buckets].
///
/// Reads one page for a day of ordinary size. Never throws: a timeline that changes under
/// the search ends it with [LocateEnd.changed].
Future<LocateResult> findInTimeline({
  required TimelineService service,
  required List<LocateBucket> buckets,
  required LocateKey key,
  required String day,
  required DateTime createdAt,
  bool Function()? cancelled,
}) async {
  final place = bucketOfDay(buckets, day);
  if (place == null) {
    return const LocateResult(LocateEnd.noSuchDay);
  }
  final first = place.entry.firstAssetIndex;
  final end = first + place.entry.bucket.assetCount;
  // Newer than this is before the asset for certain, older than that is after it.
  final slack = place.severalDays ? kLocateMonthSlack : Duration.zero;
  final newer = createdAt.add(slack);
  final older = createdAt.subtract(slack);
  var reads = 0;

  LocateResult result(LocateEnd how, {int? index}) => LocateResult(how, index: index, dayIndex: first, reads: reads);

  bool stop() => cancelled?.call() ?? false;

  /// The position of the asset in [count] assets from [start], or null. Says through [page]
  /// what was read.
  Future<int?> look(int start, int count, void Function(List<BaseAsset> page) page) async {
    reads++;
    final assets = await service.loadAssets(start, count);
    page(assets);
    final at = assets.indexWhere(key.matches);
    return at < 0 ? null : start + at;
  }

  try {
    if (end <= first) {
      return result(LocateEnd.notInItsDay);
    }
    var low = first;
    var high = end;
    int? undecided;
    // A day of ordinary size is read from its start. In a very large one (a month of a
    // timeline grouped by month, an import of thousands under one date) the place is
    // narrowed down by halving first, one asset per step.
    if (end - first > kLocateScanLimit) {
      while (high - low > kLocatePage) {
        if (stop()) {
          return result(LocateEnd.cancelled);
        }
        final middle = low + ((high - low) >> 1);
        reads++;
        final probe = await service.loadAssets(middle, 1);
        if (probe.isEmpty) {
          return result(LocateEnd.changed);
        }
        if (key.matches(probe.first)) {
          return result(LocateEnd.found, index: middle);
        }
        final instant = probe.first.createdAt;
        if (instant.isAfter(newer)) {
          low = middle + 1;
        } else if (instant.isBefore(older)) {
          high = middle;
        } else {
          // Time no longer says which way: the asset is somewhere around here.
          undecided = middle;
          break;
        }
      }
    }

    if (undecided == null) {
      // From `low` on, until a page ends with something that is older for certain.
      for (var start = low; start < high; start += kLocatePage) {
        if (stop()) {
          return result(LocateEnd.cancelled);
        }
        var empty = false;
        var passed = false;
        final at = await look(start, math.min(kLocatePage, high - start), (page) {
          empty = page.isEmpty;
          passed = page.isNotEmpty && page.last.createdAt.isBefore(older);
        });
        if (at != null) {
          return result(LocateEnd.found, index: at);
        }
        if (empty) {
          return result(LocateEnd.changed);
        }
        if (passed) {
          break;
        }
      }
      return result(LocateEnd.notInItsDay);
    }

    // Outwards from the undecided place, a page at a time on each side, for as long as that
    // side has not reached what is newer (before) or older (after) for certain.
    var before = math.max(low, undecided - kLocatePage ~/ 2);
    var after = before;
    var beforeOpen = true;
    var afterOpen = true;
    for (var step = 0; step <= 2 * kLocateTiePages && (beforeOpen || afterOpen); step++) {
      if (stop()) {
        return result(LocateEnd.cancelled);
      }
      final forwards = afterOpen && (step.isEven || !beforeOpen);
      final int start;
      final int count;
      if (forwards) {
        start = after;
        count = math.min(kLocatePage, high - after);
      } else {
        start = math.max(low, before - kLocatePage);
        count = before - start;
      }
      if (count <= 0) {
        if (forwards) {
          afterOpen = false;
        } else {
          beforeOpen = false;
        }
        continue;
      }
      var empty = false;
      final at = await look(start, count, (page) {
        empty = page.isEmpty;
        if (page.isEmpty) {
          return;
        }
        if (forwards) {
          afterOpen = !page.last.createdAt.isBefore(older);
        } else {
          beforeOpen = !page.first.createdAt.isAfter(newer);
        }
      });
      if (at != null) {
        return result(LocateEnd.found, index: at);
      }
      if (empty) {
        return result(LocateEnd.changed);
      }
      if (forwards) {
        after = start + count;
      } else {
        before = start;
      }
    }
    return result(LocateEnd.notInItsDay);
  } on RangeError {
    // The timeline became shorter between the buckets and the read.
    return result(LocateEnd.changed);
  }
}
