import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/search/date_criterion.dart';

DateTime wall(int year, [int month = 1, int day = 1, int hour = 0, int minute = 0]) =>
    DateTime.utc(year, month, day, hour, minute);

WallClockInterval only(ResolvedDate resolved) {
  expect(resolved.intervals, hasLength(1));
  return resolved.intervals.single;
}

void main() {
  // The device's local time. Only its calendar fields matter, so a local DateTime
  // and a UTC one for the same wall clock must give the same answer.
  final now = DateTime(2026, 12, 4, 15, 30);

  group('presets', () {
    test('today and yesterday are whole calendar days', () {
      expect(
        only(const PresetDate(RelativeDatePreset.today).resolve(now)),
        WallClockInterval(wall(2026, 12, 4), wall(2026, 12, 5)),
      );
      expect(
        only(const PresetDate(RelativeDatePreset.yesterday).resolve(now)),
        WallClockInterval(wall(2026, 12, 3), wall(2026, 12, 4)),
      );
    });

    test('"last N days" includes today and exactly N calendar days', () {
      expect(
        only(const PresetDate(RelativeDatePreset.last7Days).resolve(now)),
        WallClockInterval(wall(2026, 11, 28), wall(2026, 12, 5)),
      );
      expect(
        only(const PresetDate(RelativeDatePreset.last30Days).resolve(now)),
        WallClockInterval(wall(2026, 11, 5), wall(2026, 12, 5)),
      );
      expect(
        only(const PresetDate(RelativeDatePreset.last90Days).resolve(now)),
        WallClockInterval(wall(2026, 9, 6), wall(2026, 12, 5)),
      );
    });

    test('last 12 months ends today and starts the day after the same date last year', () {
      expect(
        only(const PresetDate(RelativeDatePreset.last12Months).resolve(now)),
        WallClockInterval(wall(2025, 12, 5), wall(2026, 12, 5)),
      );
    });

    test('this month and last month follow calendar boundaries, across a year change too', () {
      expect(
        only(const PresetDate(RelativeDatePreset.thisMonth).resolve(now)),
        WallClockInterval(wall(2026, 12), wall(2027)),
      );
      expect(
        only(const PresetDate(RelativeDatePreset.lastMonth).resolve(now)),
        WallClockInterval(wall(2026, 11), wall(2026, 12)),
      );
      expect(
        only(const PresetDate(RelativeDatePreset.lastMonth).resolve(DateTime(2026, 1, 10))),
        WallClockInterval(wall(2025, 12), wall(2026)),
      );
    });

    test('this year and last year', () {
      expect(
        only(const PresetDate(RelativeDatePreset.thisYear).resolve(now)),
        WallClockInterval(wall(2026), wall(2027)),
      );
      expect(
        only(const PresetDate(RelativeDatePreset.lastYear).resolve(now)),
        WallClockInterval(wall(2025), wall(2026)),
      );
    });

    test('a preset moves with the day it is resolved on', () {
      const criterion = PresetDate(RelativeDatePreset.last7Days);
      final first = only(criterion.resolve(DateTime(2026, 12, 4)));
      final later = only(criterion.resolve(DateTime(2026, 12, 20)));
      expect(later.start, wall(2026, 12, 14));
      expect(later.end, isNot(first.end));
      expect(criterion.isRelative, isTrue);
    });

    test('the last minute of a day and the first of the next resolve to different days', () {
      const today = PresetDate(RelativeDatePreset.today);
      expect(only(today.resolve(DateTime(2026, 12, 4, 23, 59))).start, wall(2026, 12, 4));
      expect(only(today.resolve(DateTime(2026, 12, 5, 0, 0))).start, wall(2026, 12, 5));
    });
  });

  group('daylight saving and time zones', () {
    test('a day on which the clocks change is still one calendar day wide', () {
      // 29 March 2026 has 23 hours in the UK, 25 October 2026 has 25. Bounds are calendar
      // dates, so neither loses nor gains an hour.
      for (final day in [DateTime(2026, 3, 29, 12), DateTime(2026, 10, 25, 12)]) {
        final interval = only(const PresetDate(RelativeDatePreset.today).resolve(day));
        expect(interval.end!.difference(interval.start!), const Duration(hours: 24));
        expect(interval.start, wall(day.year, day.month, day.day));
      }
    });

    test('a range across a clock change counts calendar days, not hours', () {
      final interval = only(const RollingDate(7, RollingUnit.days).resolve(DateTime(2026, 3, 31, 9)));
      expect(interval, WallClockInterval(wall(2026, 3, 25), wall(2026, 4, 1)));
    });

    test('local and UTC clocks with the same wall-clock fields agree', () {
      const criterion = PresetDate(RelativeDatePreset.thisMonth);
      expect(
        criterion.resolve(DateTime(2026, 12, 4, 23, 30)).intervals,
        criterion.resolve(wall(2026, 12, 4, 23, 30)).intervals,
      );
    });

    test('a photo is matched by the wall-clock time it shows, wherever it was taken', () {
      final today = const PresetDate(RelativeDatePreset.today).resolve(now);
      expect(today.matches(wall(2026, 12, 4, 0, 0)), isTrue);
      expect(today.matches(wall(2026, 12, 4, 23, 59)), isTrue);
      expect(today.matches(wall(2026, 12, 3, 23, 59)), isFalse);
      expect(today.matches(wall(2026, 12, 5, 0, 0)), isFalse);
    });
  });

  group('rolling ranges', () {
    test('weeks, months and years end today', () {
      expect(
        only(const RollingDate(2, RollingUnit.weeks).resolve(now)),
        WallClockInterval(wall(2026, 11, 21), wall(2026, 12, 5)),
      );
      expect(
        only(const RollingDate(3, RollingUnit.months).resolve(now)),
        WallClockInterval(wall(2026, 9, 5), wall(2026, 12, 5)),
      );
      expect(
        only(const RollingDate(2, RollingUnit.years).resolve(now)),
        WallClockInterval(wall(2024, 12, 5), wall(2026, 12, 5)),
      );
    });

    test('a month that is shorter than the current day is clamped', () {
      // One month back from 31 March is the end of February.
      expect(only(const RollingDate(1, RollingUnit.months).resolve(DateTime(2026, 3, 31))).start, wall(2026, 3, 1));
      expect(only(const RollingDate(1, RollingUnit.months).resolve(DateTime(2024, 3, 31))).start, wall(2024, 3, 1));
    });
  });

  group('fixed dates', () {
    test('both ends are inclusive', () {
      final resolved = FixedDates(start: wall(2024, 6, 1), end: wall(2024, 6, 30)).resolve(now);
      expect(only(resolved), WallClockInterval(wall(2024, 6, 1), wall(2024, 7, 1)));
      expect(resolved.matches(wall(2024, 6, 30, 23, 59)), isTrue);
      expect(resolved.matches(wall(2024, 7, 1)), isFalse);
    });

    test('an open end is allowed and the criterion never moves', () {
      final criterion = FixedDates(start: wall(2024, 6, 1));
      expect(only(criterion.resolve(now)), WallClockInterval(wall(2024, 6, 1), null));
      expect(criterion.resolve(DateTime(2030)).intervals, criterion.resolve(now).intervals);
      expect(criterion.isRelative, isFalse);
    });

    test('a time of day given by mistake is dropped', () {
      expect(FixedDates(start: wall(2024, 6, 1, 18, 45)).start, wall(2024, 6, 1));
    });
  });

  group('on this day', () {
    test('matches the same day and month in earlier years only', () {
      final resolved = const OnThisDay().resolve(now);
      expect(resolved.matches(wall(2025, 12, 4, 10)), isTrue);
      expect(resolved.matches(wall(2019, 12, 4, 23, 59)), isTrue);
      expect(resolved.matches(wall(2026, 12, 4, 10)), isFalse, reason: 'this year is not a previous year');
      expect(resolved.matches(wall(2025, 12, 5)), isFalse);
      expect(resolved.matches(wall(2025, 11, 4)), isFalse);
    });

    test('29 February matches leap years only', () {
      final resolved = const OnThisDay().resolve(DateTime(2028, 2, 29));
      expect(resolved.matches(wall(2024, 2, 29)), isTrue);
      expect(resolved.matches(wall(2025, 2, 28)), isFalse);
      expect(resolved.matches(wall(2025, 3, 1)), isFalse);
    });
  });

  group('particular years and months', () {
    test('years and months combine with AND, values within each with OR', () {
      final resolved = CalendarDates(years: const [2022, 2023], months: const [12]).resolve(now);
      expect(resolved.matches(wall(2022, 12, 25)), isTrue);
      expect(resolved.matches(wall(2023, 12, 1)), isTrue);
      expect(resolved.matches(wall(2023, 11, 30)), isFalse);
      expect(resolved.matches(wall(2024, 12, 25)), isFalse);
    });

    test('months alone match every year', () {
      final resolved = CalendarDates(months: const [7, 8]).resolve(now);
      expect(resolved.matches(wall(1999, 7, 1)), isTrue);
      expect(resolved.matches(wall(2030, 8, 31)), isTrue);
      expect(resolved.matches(wall(2030, 9, 1)), isFalse);
    });
  });

  group('storage', () {
    final all = <DateCriterion>[
      for (final preset in RelativeDatePreset.values) PresetDate(preset),
      const RollingDate(45, RollingUnit.days),
      const RollingDate(6, RollingUnit.months),
      FixedDates(start: wall(2020, 2, 29), end: wall(2021, 1, 1)),
      FixedDates(end: wall(2021, 1, 1)),
      const OnThisDay(),
      CalendarDates(years: const [2021], months: const [1, 2]),
    ];

    test('every criterion survives a round trip unchanged', () {
      for (final criterion in all) {
        expect(DateCriterion.fromJson(criterion.toJson()), criterion, reason: '${criterion.toJson()}');
      }
    });

    test('relative criteria are stored as rules, never as resolved dates', () {
      final json = const PresetDate(RelativeDatePreset.last30Days).toJson();
      expect(json, {'kind': 'preset', 'preset': 'last30Days'});
      expect(json.values.any((value) => value.toString().contains('2026')), isFalse);
    });

    test('damaged or hostile input is rejected, not guessed', () {
      for (final bad in <Object?>[
        null,
        'today',
        {'kind': 'preset', 'preset': 'sometime'},
        {'kind': 'rolling', 'amount': 0, 'unit': 'days'},
        {'kind': 'rolling', 'amount': -3, 'unit': 'days'},
        {'kind': 'rolling', 'amount': 3, 'unit': 'fortnights'},
        {'kind': 'rolling', 'amount': '3', 'unit': 'days'},
        {'kind': 'fixed'},
        {'kind': 'fixed', 'start': '2024-02-31'},
        {'kind': 'fixed', 'start': '04/12/2026'},
        {'kind': 'fixed', 'start': '2024-06-02', 'end': '2024-06-01'},
        {'kind': 'calendar'},
        {
          'kind': 'calendar',
          'months': [13],
        },
        {
          'kind': 'calendar',
          'years': ['2020'],
        },
        {'kind': 'unknown'},
      ]) {
        expect(DateCriterion.fromJson(bad), isNull, reason: '$bad');
      }
    });
  });
}
