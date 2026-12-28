// SL-007 – View in timeline: the position of one asset in a timeline, found by its ID in
// the timeline's own pages.

import 'dart:async';
import 'dart:math';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/models/timeline.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/skylab/locate/locate_model.dart';
import 'package:immich_mobile/skylab/locate/locate_search.dart';

/// One asset as a timeline orders it: under the day it is shown, then by its instant.
class _Entry {
  _Entry(this.id, this.day, this.createdAt);

  final String id;
  final String day;
  final DateTime createdAt;

  RemoteAsset get asset => RemoteAsset(
    id: id,
    name: '$id.jpg',
    ownerId: 'me',
    checksum: 'checksum-$id',
    type: AssetType.image,
    createdAt: createdAt,
    updatedAt: createdAt,
    isEdited: false,
  );
}

/// A timeline over a list held in memory, counting what is read from it.
class _Library {
  _Library(List<_Entry> entries, {this.byMonth = false}) : entries = [...entries] {
    // Newest day first, newest instant first within it. Assets sharing an instant stay in
    // the order they were given: the database's order among them is arbitrary too.
    mergeSort<_Entry>(this.entries, (a, b) {
      final days = b.day.compareTo(a.day);
      return days != 0 ? days : b.createdAt.compareTo(a.createdAt);
    });
    service = TimelineService((
      assetSource: (offset, count) async {
        pageReads++;
        assetsRead += count;
        return [for (final entry in this.entries.skip(offset).take(count)) entry.asset];
      },
      bucketSource: () => Stream.value(buckets.map((bucket) => bucket.bucket).toList()),
      origin: TimelineOrigin.main,
    ));
  }

  final List<_Entry> entries;
  final bool byMonth;
  late final TimelineService service;
  int pageReads = 0;
  int assetsRead = 0;

  List<LocateBucket> get buckets {
    final result = <LocateBucket>[];
    String? current;
    var count = 0;
    var first = 0;
    void close() {
      if (current == null) {
        return;
      }
      final parts = current.split('-').map(int.parse).toList();
      result.add((
        bucket: TimeBucket(date: DateTime(parts[0], parts[1], byMonth ? 1 : parts[2]), assetCount: count),
        firstAssetIndex: first,
      ));
    }

    for (var i = 0; i < entries.length; i++) {
      final group = byMonth ? '${entries[i].day.substring(0, 7)}-01' : entries[i].day;
      if (group != current) {
        close();
        current = group;
        first = i;
        count = 0;
      }
      count++;
    }
    close();
    return result;
  }

  Future<void> ready() async {
    await pumpEventQueue();
    pageReads = 0;
    assetsRead = 0;
  }

  Future<LocateResult> find(_Entry entry, {bool Function()? cancelled}) => findInTimeline(
    service: service,
    buckets: buckets,
    key: LocateKey.remote(entry.id),
    day: entry.day,
    createdAt: entry.createdAt,
    cancelled: cancelled,
  );

  int indexOf(_Entry entry) => entries.indexWhere((other) => other.id == entry.id);
}

void mergeSort<T>(List<T> list, int Function(T, T) compare) {
  // A stable sort (List.sort is not promised to be).
  final indexed = [for (var i = 0; i < list.length; i++) (i, list[i])]
    ..sort((a, b) {
      final order = compare(a.$2, b.$2);
      return order != 0 ? order : a.$1.compareTo(b.$1);
    });
  for (var i = 0; i < list.length; i++) {
    list[i] = indexed[i].$2;
  }
}

String _day(DateTime local) =>
    '${local.year.toString().padLeft(4, '0')}-${local.month.toString().padLeft(2, '0')}-'
    '${local.day.toString().padLeft(2, '0')}';

/// [count] assets a minute apart on each of [days] days, newest day 2026-06-30.
List<_Entry> _everyday({required int days, required int perDay}) => [
  for (var d = 0; d < days; d++)
    for (var i = 0; i < perDay; i++)
      _Entry(
        'd$d-$i',
        _day(DateTime.utc(2026, 6, 30).subtract(Duration(days: d))),
        DateTime.utc(2026, 6, 30, 8).subtract(Duration(days: d)).add(Duration(minutes: i)),
      ),
];

void main() {
  group('the bucket of a day', () {
    LocateBucket bucket(int year, int month, int day, int count, int first) =>
        (bucket: TimeBucket(date: DateTime(year, month, day), assetCount: count), firstAssetIndex: first);

    test('a timeline grouped by day has the day itself, or nothing', () {
      final buckets = [bucket(2026, 6, 30, 4, 0), bucket(2026, 6, 1, 2, 4), bucket(2025, 12, 24, 9, 6)];

      expect(bucketOfDay(buckets, '2026-06-01')!.entry.firstAssetIndex, 4);
      expect(bucketOfDay(buckets, '2026-06-01')!.severalDays, isFalse);
      expect(bucketOfDay(buckets, '2025-12-24')!.entry.firstAssetIndex, 6);
      // No bucket of 17 June: the first of June is another day, not its month.
      expect(bucketOfDay(buckets, '2026-06-17'), isNull);
      expect(bucketOfDay(buckets, '2024-01-01'), isNull);
    });

    test('a timeline grouped by month has the month of the day', () {
      final buckets = [bucket(2026, 6, 1, 40, 0), bucket(2026, 2, 1, 7, 40), bucket(2019, 7, 1, 3, 47)];

      final june = bucketOfDay(buckets, '2026-06-17')!;
      expect(june.entry.firstAssetIndex, 0);
      expect(june.severalDays, isTrue);
      expect(bucketOfDay(buckets, '2026-06-01')!.severalDays, isTrue, reason: 'the first is a day of its month too');
      expect(bucketOfDay(buckets, '2026-02-28')!.entry.firstAssetIndex, 40);
      expect(bucketOfDay(buckets, '2026-03-01'), isNull);
    });

    test('nothing to go by: no buckets, buckets without dates, a day that is none', () {
      expect(bucketOfDay(const [], '2026-06-17'), isNull);
      expect(bucketOfDay([(bucket: const Bucket(assetCount: 9), firstAssetIndex: 0)], '2026-06-17'), isNull);
      expect(bucketOfDay([bucket(2026, 6, 17, 1, 0)], '2026'), isNull);
    });
  });

  group('in a timeline', () {
    test('an asset of an ordinary day is found with one page, wherever the day is', () async {
      final library = _Library(_everyday(days: 400, perDay: 30));
      await library.ready();

      for (final entry in [library.entries.first, library.entries[6014], library.entries.last]) {
        library
          ..pageReads = 0
          ..assetsRead = 0;
        final result = await library.find(entry);

        expect(result.end, LocateEnd.found);
        expect(result.index, library.indexOf(entry));
        expect(result.reads, 1);
        expect(library.pageReads, lessThanOrEqualTo(1), reason: 'nothing before the day is read');
        expect(library.assetsRead, lessThanOrEqualTo(kLocatePage + 256));
      }
    });

    test('among assets that share an instant the one with the ID is found', () async {
      final instant = DateTime.utc(2026, 6, 30, 12);
      final library = _Library([
        ..._everyday(days: 3, perDay: 10),
        // A burst, and files without a date of their own: one instant for forty of them.
        for (var i = 0; i < 40; i++) _Entry('burst-$i', '2026-06-30', instant),
      ]);
      await library.ready();

      for (final id in ['burst-0', 'burst-17', 'burst-39']) {
        final entry = library.entries.firstWhere((entry) => entry.id == id);
        final result = await library.find(entry);
        expect(result.index, library.indexOf(entry), reason: id);
      }
    });

    test('a day the timeline does not have', () async {
      final library = _Library(_everyday(days: 5, perDay: 4));
      await library.ready();

      final result = await library.find(_Entry('elsewhere', '2020-01-01', DateTime.utc(2020, 1, 1, 9)));

      expect(result.end, LocateEnd.noSuchDay);
      expect(result.index, isNull);
      expect(result.dayIndex, isNull);
      expect(library.pageReads, 0);
    });

    test('a day the timeline has, without the asset: the day is known and nothing is claimed', () async {
      final library = _Library(_everyday(days: 5, perDay: 4));
      await library.ready();

      // Archived since, say: its row says 29 June, and the timeline of 29 June has four others.
      final result = await library.find(_Entry('gone', '2026-06-29', DateTime.utc(2026, 6, 29, 8, 2)));

      expect(result.end, LocateEnd.notInItsDay);
      expect(result.index, isNull);
      expect(result.dayIndex, 4);
    });

    test('a day of three thousand: read from its start, and no further than the asset', () async {
      final library = _Library([
        ..._everyday(days: 2, perDay: 20),
        for (var i = 0; i < 3000; i++)
          _Entry('wedding-$i', '2026-05-02', DateTime.utc(2026, 5, 2, 9).add(Duration(seconds: i * 9))),
      ]);
      await library.ready();

      final newest = library.entries.firstWhere((entry) => entry.id == 'wedding-2999');
      final early = await library.find(newest);
      expect(early.index, library.indexOf(newest));
      expect(early.reads, 1);

      final oldest = library.entries.firstWhere((entry) => entry.id == 'wedding-0');
      final late = await library.find(oldest);
      expect(late.index, library.indexOf(oldest));
      expect(late.reads, 3);
    });

    test('a day of twenty thousand is narrowed down by time, not read through', () async {
      final random = Random(7);
      final library = _Library([
        ..._everyday(days: 3, perDay: 50),
        for (var i = 0; i < 20000; i++)
          _Entry('scan-$i', '2026-03-09', DateTime.utc(2026, 3, 9).add(Duration(seconds: random.nextInt(86000)))),
      ]);
      await library.ready();

      for (final id in ['scan-0', 'scan-9999', 'scan-19999', 'scan-123']) {
        final entry = library.entries.firstWhere((entry) => entry.id == id);
        library.assetsRead = 0;
        final result = await library.find(entry);

        expect(result.end, LocateEnd.found, reason: id);
        expect(result.index, library.indexOf(entry), reason: id);
        expect(result.reads, lessThanOrEqualTo(12), reason: 'halving, then a page or two');
        expect(library.assetsRead, lessThan(20000), reason: 'a part of the day, not all of it');
      }
    });

    test('five thousand assets at one instant in a large day: found, or given up after a bounded search', () async {
      final instant = DateTime.utc(2026, 3, 9, 12);
      final library = _Library([
        for (var i = 0; i < 6000; i++) _Entry('before-$i', '2026-03-09', instant.add(Duration(seconds: 1 + i))),
        for (var i = 0; i < 5000; i++) _Entry('same-$i', '2026-03-09', instant),
        for (var i = 0; i < 6000; i++) _Entry('after-$i', '2026-03-09', instant.subtract(Duration(seconds: 1 + i))),
      ]);
      await library.ready();

      for (final id in ['same-0', 'same-2500', 'same-4999']) {
        final entry = library.entries.firstWhere((entry) => entry.id == id);
        final result = await library.find(entry);
        expect(result.end, LocateEnd.found, reason: id);
        expect(result.index, library.indexOf(entry), reason: id);
        expect(result.reads, lessThanOrEqualTo(6 + 2 * kLocateTiePages + 1));
      }
    });

    test('grouped by month, with photographs from both sides of the date line', () async {
      // The day an asset is shown under is the local date where it was taken. Within a month
      // the order is by that day and then by the instant, so an asset can stand before one
      // with a later instant.
      final random = Random(11);
      final entries = <_Entry>[];
      for (var i = 0; i < 30000; i++) {
        final instant = DateTime.utc(2026, 4, 1).add(Duration(seconds: random.nextInt(30 * 86400 - 1)));
        final offset = const [-10, -5, 0, 1, 9, 13][random.nextInt(6)];
        final local = instant.add(Duration(hours: offset));
        if (local.month != 4) {
          continue;
        }
        entries.add(_Entry('trip-$i', _day(local), instant));
      }
      final library = _Library([...entries, ..._everyday(days: 2, perDay: 5)], byMonth: true);
      await library.ready();
      expect(library.buckets.where((bucket) => bucket.bucket.assetCount > kLocateScanLimit), isNotEmpty);

      final probes = [for (var i = 0; i < 40; i++) entries[random.nextInt(entries.length)]];
      for (final entry in [entries.first, entries.last, ...probes]) {
        final result = await library.find(entry);
        expect(result.end, LocateEnd.found, reason: '${entry.id} of ${entry.day}');
        expect(result.index, library.indexOf(entry), reason: entry.id);
        expect(result.reads, lessThanOrEqualTo(30));
      }
    });

    test('given up between pages when it is no longer wanted', () async {
      final library = _Library([
        for (var i = 0; i < 4000; i++)
          _Entry('a-$i', '2026-05-02', DateTime.utc(2026, 5, 2, 9).add(Duration(seconds: i))),
      ]);
      await library.ready();
      var asked = 0;

      final result = await library.find(library.entries.last, cancelled: () => ++asked > 2);

      expect(result.end, LocateEnd.cancelled);
      expect(result.reads, 2);
    });

    test('a timeline that became shorter meanwhile ends the search, and nothing is thrown', () async {
      final library = _Library(_everyday(days: 4, perDay: 10));
      await library.ready();
      // The buckets of a moment ago speak of forty assets; a day of ten has gone since.
      final stale = library.buckets;
      final shorter = _Library(_everyday(days: 3, perDay: 10));
      await shorter.ready();
      final entry = library.entries.last;

      final result = await findInTimeline(
        service: shorter.service,
        buckets: stale,
        key: LocateKey.remote(entry.id),
        day: entry.day,
        createdAt: entry.createdAt,
      );

      expect(result.end, LocateEnd.changed);
    });
  });
}
