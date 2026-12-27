// SL-006 – a page of the main timeline is read from the days it lies in.
//
// Upstream reads a page of 1,024 assets as "everything in the timeline, ordered by day and
// time, 1,024 from position n". With one owner the order comes from an index. With partners
// in the timeline it does not: SQLite reads every asset of every owner and sorts all of them
// for each page, wherever the page is (0.2 to 0.3 s on a Mac for 134,000 assets, against 2 ms
// for one owner). A jump over years, scrolling past the end of what is loaded, and every
// reload of the timeline during a sync wait for that.
//
// The timeline already knows how many assets each day holds (its buckets). So a page is
// asked for as "the assets of these days, from position m among them": the same statement
// with two more conditions on the day, which the index answers. What is sorted is one page
// and the rest of its first and last day.
//
// The statement is upstream's `mergedAsset` (data/db/main/query/merged_asset.drift) with the
// window added. `test/skylab/perf/timeline_window_test.dart` compares the two on every page
// of a library: when upstream changes its statement, that test says so.

import 'dart:async';

import 'package:drift/drift.dart';
import 'package:immich_mobile/data/db/main/database.dart';
import 'package:immich_mobile/data/db/main/table/remote/asset.drift.dart';
import 'package:immich_mobile/data/db/util/datetime_clamp_type.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/timeline.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/skylab/perf/bucket_date.dart';
import 'package:immich_mobile/skylab/perf/perf_log.dart';
import 'package:immich_mobile/skylab/perf/perf_switches.dart';
import 'package:immich_mobile/skylab/perf/performance_settings.dart';
import 'package:immich_mobile/skylab/perf/steady_watch.dart';
import 'package:immich_mobile/skylab/perf/timeline_index.dart';

/// The days a page lies in, as the database writes them ("2024-05-17"), and where the page
/// starts among the assets of those days.
class PageWindow {
  const PageWindow({required this.from, required this.to, required this.offset});

  /// The oldest day.
  final String from;

  /// The newest day.
  final String to;
  final int offset;

  @override
  String toString() => '$from..$to+$offset';
}

/// Remembers the buckets a timeline was last given and says which days a page lies in.
class TimelinePages {
  TimelinePages(this.groupBy);

  final GroupAssetsBy groupBy;
  List<TimeBucket> _buckets = const [];

  /// `_ends[i]`: the number of assets in buckets 0 to i.
  List<int> _ends = const [];

  List<Bucket> remember(List<Bucket> buckets) {
    PerfLog.instance.mark('timeline.buckets');
    if (buckets.every((bucket) => bucket is TimeBucket)) {
      _buckets = buckets.cast<TimeBucket>();
      var total = 0;
      _ends = [for (final bucket in buckets) total += bucket.assetCount];
    } else {
      _buckets = const [];
      _ends = const [];
    }
    return buckets;
  }

  /// Null when the buckets are not known (yet), or the page starts beyond them.
  PageWindow? of(int offset, int count) {
    if (_buckets.isEmpty || offset < 0 || count <= 0 || offset >= _ends.last) {
      return null;
    }
    final first = _firstEndingAfter(offset);
    final last = offset + count >= _ends.last ? _buckets.length - 1 : _firstEndingAfter(offset + count - 1);
    final newest = _buckets[first].date;
    final oldest = _buckets[last].date;
    return PageWindow(
      // The buckets come newest first. A month is all of its days.
      from: groupBy == GroupAssetsBy.month
          ? _day(oldest.year, oldest.month, 1)
          : _day(oldest.year, oldest.month, oldest.day),
      to: groupBy == GroupAssetsBy.month
          ? _day(newest.year, newest.month, 31)
          : _day(newest.year, newest.month, newest.day),
      offset: offset - (first == 0 ? 0 : _ends[first - 1]),
    );
  }

  /// The first bucket whose assets reach beyond position [position].
  int _firstEndingAfter(int position) {
    var low = 0;
    var high = _ends.length - 1;
    while (low < high) {
      final middle = (low + high) >> 1;
      if (_ends[middle] > position) {
        high = middle;
      } else {
        low = middle + 1;
      }
    }
    return low;
  }

  static String _day(int year, int month, int day) =>
      '${year.toString().padLeft(4, '0')}-${month.toString().padLeft(2, '0')}-${day.toString().padLeft(2, '0')}';
}

/// [upstream]'s main timeline, with pages read from the days they lie in. In Browse-only mode
/// it is the library on the server alone: the photographs of the device are not looked at.
TimelineQuery skylabWindowedTimeline(Drift db, List<String> userIds, GroupAssetsBy groupBy, TimelineQuery upstream) {
  // The first main timeline of a start also sees to the index its buckets are read with.
  unawaited(ensureTimelineIndex(db));
  final byDate = groupBy == GroupAssetsBy.day || groupBy == GroupAssetsBy.month;
  if (byDate && PerformanceSettingsHolder.instance.now.browseOnly) {
    return remoteOnlyTimeline(db, userIds, groupBy, upstream.origin);
  }
  if (!PerfSwitches.windowedPages || !byDate) {
    return upstream;
  }
  final pages = TimelinePages(groupBy);
  return (
    bucketSource: () => upstream.bucketSource().map(pages.remember),
    assetSource: (offset, count) {
      final window = pages.of(offset, count);
      return window == null ? upstream.assetSource(offset, count) : mainTimelinePage(db, userIds, window, count);
    },
    origin: upstream.origin,
  );
}

/// Every day there is: the window of a page before the buckets are known.
const _allDays = PageWindow(from: '0000-00-00', to: '9999-99-99', offset: 0);

/// The main timeline of [userIds] from what the server holds, without the photographs of the
/// device: the buckets and pages of upstream's statements with their second half left out.
/// Its queries read two tables, so hashing and the sync of the device's library (which
/// write to others) never make it read again.
TimelineQuery remoteOnlyTimeline(Drift db, List<String> userIds, GroupAssetsBy groupBy, TimelineOrigin origin) {
  final pages = TimelinePages(groupBy);
  return (
    bucketSource: () => steadyStream(
      changes: db.tableUpdates(TableUpdateQuery.onAllTables([db.remoteAssetEntity, db.stackEntity])),
      fetch: () => remoteOnlyBuckets(db, userIds, groupBy),
      name: 'timeline.buckets.remote',
    ).map(pages.remember),
    assetSource: (offset, count) {
      final window = pages.of(offset, count);
      return mainTimelinePage(
        db,
        userIds,
        window ?? PageWindow(from: _allDays.from, to: _allDays.to, offset: offset),
        count,
        withDevice: false,
      );
    },
    origin: origin,
  );
}

/// As upstream's `mergedBucket`, the server's assets only.
Future<List<Bucket>> remoteOnlyBuckets(Drift db, List<String> userIds, GroupAssetsBy groupBy) {
  if (userIds.isEmpty) {
    return Future.value(const []);
  }
  final owners = [for (var i = 0; i < userIds.length; i++) '?${i + 1}'].join(', ');
  final bucket = groupBy == GroupAssetsBy.month ? "STRFTIME('%Y-%m', rae.group_date)" : 'rae.group_date';
  return db
      .customSelect(
        '''
SELECT COUNT(*) AS asset_count, $bucket AS bucket_date
FROM remote_asset_entity rae
LEFT JOIN stack_entity se ON rae.stack_id = se.id
WHERE rae.deleted_at IS NULL
	AND rae.visibility = 0
	AND rae.owner_id IN ($owners)
	AND rae.group_date IS NOT NULL
	AND (rae.stack_id IS NULL OR rae.id = se.primary_asset_id)
GROUP BY bucket_date
ORDER BY bucket_date DESC
''',
        variables: [for (final id in userIds) Variable<String>(id)],
        readsFrom: {db.remoteAssetEntity, db.stackEntity},
      )
      .map<Bucket>(
        (row) => TimeBucket(date: _date(row.read<String>('bucket_date')), assetCount: row.read<int>('asset_count')),
      )
      .get();
}

/// "2024-05-17" or "2024-05" as the local day upstream's own parsing gives.
DateTime _date(String text) => skylabBucketDate(text, () {
  final parts = text.split('-');
  return DateTime(int.parse(parts[0]), int.parse(parts[1]), parts.length > 2 ? int.parse(parts[2]) : 1);
});

/// [count] assets of the main timeline of [userIds] from [window]. Without [withDevice] the
/// photographs of the device that are not on the server are left out.
Future<List<BaseAsset>> mainTimelinePage(
  Drift db,
  List<String> userIds,
  PageWindow window,
  int count, {
  bool withDevice = true,
}) {
  if (userIds.isEmpty) {
    return Future.value(const []);
  }
  // ?1 and ?2: the window; ?3 and ?4: the page; from ?5: the owners (used twice).
  final owners = [for (var i = 0; i < userIds.length; i++) '?${i + 5}'].join(', ');
  return db
      .customSelect(
        '''
SELECT
	rae.id AS remote_id,
	(SELECT lae.id FROM local_asset_entity lae WHERE lae.checksum = rae.checksum LIMIT 1) AS local_id,
	rae.name, rae."type", rae.created_at AS created_at, rae.updated_at, rae.width, rae.height, rae.duration_ms,
	rae.is_favorite, rae.thumb_hash, rae.checksum, rae.owner_id, rae.live_photo_video_id, 0 AS orientation,
	rae.stack_id, NULL AS i_cloud_id, NULL AS latitude, NULL AS longitude, NULL AS adjustmentTime, rae.is_edited,
	0 AS playback_style, rae.uploaded_at, rae.group_date
FROM remote_asset_entity rae
LEFT JOIN stack_entity se ON rae.stack_id = se.id
WHERE rae.deleted_at IS NULL
	AND rae.visibility = 0
	AND rae.owner_id IN ($owners)
	AND rae.group_date IS NOT NULL
	AND rae.group_date >= ?1 AND rae.group_date <= ?2
	AND (rae.stack_id IS NULL OR rae.id = se.primary_asset_id)
${withDevice ? '''

UNION ALL

SELECT
	NULL AS remote_id, lae.id AS local_id, lae.name, lae."type", lae.created_at AS created_at, lae.updated_at,
	lae.width, lae.height, lae.duration_ms, lae.is_favorite, NULL AS thumb_hash, lae.checksum, NULL AS owner_id,
	NULL AS live_photo_video_id, lae.orientation, NULL AS stack_id, lae.i_cloud_id, lae.latitude, lae.longitude,
	lae.adjustment_time, 0 AS is_edited, lae.playback_style, NULL AS uploaded_at, lae.group_date
FROM local_asset_entity lae
WHERE NOT EXISTS (
	SELECT 1 FROM remote_asset_entity rae WHERE rae.checksum = lae.checksum AND rae.owner_id IN ($owners)
)
AND EXISTS (
	SELECT 1 FROM local_album_asset_entity laa
	INNER JOIN local_album_entity la ON laa.album_id = la.id
	WHERE laa.asset_id = lae.id AND la.backup_selection = 0
)
AND NOT EXISTS (
	SELECT 1 FROM local_album_asset_entity laa
	INNER JOIN local_album_entity la ON laa.album_id = la.id
	WHERE laa.asset_id = lae.id AND la.backup_selection = 2
)
AND lae.group_date IS NOT NULL
AND lae.group_date >= ?1 AND lae.group_date <= ?2
''' : ''}
ORDER BY group_date DESC, created_at DESC
LIMIT ?3 OFFSET ?4
''',
        variables: [
          Variable<String>(window.from),
          Variable<String>(window.to),
          Variable<int>(count),
          Variable<int>(window.offset),
          for (final id in userIds) Variable<String>(id),
        ],
        readsFrom: {
          db.remoteAssetEntity,
          db.stackEntity,
          db.localAssetEntity,
          if (withDevice) ...[db.localAlbumAssetEntity, db.localAlbumEntity],
        },
      )
      .map(_asset)
      .get();
}

/// As `TimelineRepository._getMainBucketAssets` maps a row.
BaseAsset _asset(QueryRow row) {
  final remoteId = row.readNullable<String>('remote_id');
  final ownerId = row.readNullable<String>('owner_id');
  final type = $RemoteAssetEntityTable.$convertertype.fromSql(row.read<int>('type'));
  final createdAt = row.readWithType<DateTime>(clampedDateTime, 'created_at');
  final updatedAt = row.readWithType<DateTime>(clampedDateTime, 'updated_at');
  return remoteId != null && ownerId != null
      ? RemoteAsset(
          id: remoteId,
          localId: row.readNullable<String>('local_id'),
          name: row.read<String>('name'),
          ownerId: ownerId,
          checksum: row.readNullable<String>('checksum'),
          type: type,
          createdAt: createdAt,
          updatedAt: updatedAt,
          uploadedAt: row.readNullableWithType<DateTime>(clampedDateTime, 'uploaded_at'),
          thumbHash: row.readNullable<String>('thumb_hash'),
          width: row.readNullable<int>('width'),
          height: row.readNullable<int>('height'),
          isFavorite: row.read<bool>('is_favorite'),
          durationMs: row.readNullable<int>('duration_ms'),
          livePhotoVideoId: row.readNullable<String>('live_photo_video_id'),
          stackId: row.readNullable<String>('stack_id'),
          isEdited: row.read<bool>('is_edited'),
        )
      : LocalAsset(
          id: row.read<String>('local_id'),
          remoteId: remoteId,
          name: row.read<String>('name'),
          checksum: row.readNullable<String>('checksum'),
          type: type,
          createdAt: createdAt,
          updatedAt: updatedAt,
          width: row.readNullable<int>('width'),
          height: row.readNullable<int>('height'),
          isFavorite: row.read<bool>('is_favorite'),
          durationMs: row.readNullable<int>('duration_ms'),
          orientation: row.read<int>('orientation'),
          playbackStyle: AssetPlaybackStyle.values[row.read<int>('playback_style')],
          cloudId: row.readNullable<String>('i_cloud_id'),
          latitude: row.readNullable<double>('latitude'),
          longitude: row.readNullable<double>('longitude'),
          adjustmentTime: row.readNullableWithType<DateTime>(clampedDateTime, 'adjustmentTime'),
          isEdited: row.read<bool>('is_edited'),
        );
}
