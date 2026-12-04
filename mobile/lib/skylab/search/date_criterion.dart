// SL-003 / SL-004 – date criteria for searches and smart collections.
//
// A criterion is stored as the user wrote it ("last 30 days", "this month") and
// is turned into concrete bounds only at the moment a search runs, so a saved
// search keeps moving with the calendar.
//
// All bounds are *wall-clock* times: the date and time shown on the photo, as
// the timeline groups it. They are held in UTC-labelled [DateTime]s so that no
// time-zone or daylight-saving arithmetic can shift a calendar boundary. "Today"
// is the device's calendar day.

import 'package:collection/collection.dart';
import 'package:flutter/foundation.dart';

/// Which timestamp of an asset a date criterion looks at.
enum DateField {
  /// When the photo or video was taken (wall-clock time at capture).
  taken,

  /// When the server record was created (the upload).
  uploaded,

  /// When the server record last changed.
  modified,
}

enum RelativeDatePreset {
  today,
  yesterday,
  last7Days,
  last30Days,
  last90Days,
  last12Months,
  thisMonth,
  lastMonth,
  thisYear,
  lastYear,
}

enum RollingUnit { days, weeks, months, years }

/// A half-open span of wall-clock time: from [start] (inclusive) to [end]
/// (exclusive). A null bound is open.
@immutable
class WallClockInterval {
  final DateTime? start;
  final DateTime? end;

  const WallClockInterval(this.start, this.end);

  bool contains(DateTime wallClock) =>
      (start == null || !wallClock.isBefore(start!)) && (end == null || wallClock.isBefore(end!));

  @override
  bool operator ==(Object other) => other is WallClockInterval && other.start == start && other.end == end;

  @override
  int get hashCode => Object.hash(start, end);

  @override
  String toString() => '[${start?.toIso8601String() ?? '…'}, ${end?.toIso8601String() ?? '…'})';
}

/// What a [DateCriterion] means at one moment. Every part that is set must hold.
@immutable
class ResolvedDate {
  /// The time must fall into one of these. Empty means "no interval limit".
  final List<WallClockInterval> intervals;

  /// The calendar year must be one of these. Empty means any year.
  final Set<int> years;

  /// The calendar month (1–12) must be one of these. Empty means any month.
  final Set<int> months;

  /// The calendar day of the month must be this one.
  final int? day;

  /// The calendar year must be earlier than this one.
  final int? beforeYear;

  const ResolvedDate({
    this.intervals = const [],
    this.years = const {},
    this.months = const {},
    this.day,
    this.beforeYear,
  });

  bool get isUnlimited => intervals.isEmpty && years.isEmpty && months.isEmpty && day == null && beforeYear == null;

  /// Whether [wallClock] (a UTC-labelled wall-clock time) satisfies this.
  bool matches(DateTime wallClock) =>
      (intervals.isEmpty || intervals.any((interval) => interval.contains(wallClock))) &&
      (years.isEmpty || years.contains(wallClock.year)) &&
      (months.isEmpty || months.contains(wallClock.month)) &&
      (day == null || wallClock.day == day) &&
      (beforeYear == null || wallClock.year < beforeYear!);
}

/// Midnight at the start of the calendar day of [moment], as a wall-clock value.
DateTime _dayOf(DateTime moment) => DateTime.utc(moment.year, moment.month, moment.day);

/// [day] moved by whole calendar days. Field arithmetic, so no hour is ever lost or gained.
DateTime _addDays(DateTime day, int days) => DateTime.utc(day.year, day.month, day.day + days);

/// [day] moved by whole months, staying inside the target month (31 March − 1 month = 28/29 February).
DateTime _addMonths(DateTime day, int months) {
  final first = DateTime.utc(day.year, day.month + months);
  final lastDayOfTarget = DateTime.utc(first.year, first.month + 1, 0).day;
  return DateTime.utc(first.year, first.month, day.day > lastDayOfTarget ? lastDayOfTarget : day.day);
}

/// A date condition as the user defines it.
@immutable
sealed class DateCriterion {
  const DateCriterion();

  /// The concrete meaning at [now] (the device's local time; only its calendar
  /// fields are used).
  ResolvedDate resolve(DateTime now);

  /// True when the meaning depends on the day the search runs.
  bool get isRelative;

  Map<String, Object?> toJson();

  /// Parses a stored criterion. Returns null for anything unrecognised.
  static DateCriterion? fromJson(Object? json) {
    if (json is! Map) {
      return null;
    }
    // A field this version does not know is refused, not ignored: see AdvancedCriteria.fromJson.
    const fields = {
      'preset': {'kind', 'preset'},
      'rolling': {'kind', 'amount', 'unit'},
      'fixed': {'kind', 'start', 'end'},
      'onThisDay': {'kind'},
      'calendar': {'kind', 'years', 'months'},
    };
    final known = fields[json['kind']];
    if (known == null || !json.keys.every(known.contains)) {
      return null;
    }
    switch (json['kind']) {
      case 'preset':
        final preset = RelativeDatePreset.values.firstWhereOrNull((value) => value.name == json['preset']);
        return preset == null ? null : PresetDate(preset);
      case 'rolling':
        final unit = RollingUnit.values.firstWhereOrNull((value) => value.name == json['unit']);
        final amount = json['amount'];
        return unit == null || amount is! int || amount < 1 || amount > 10000 ? null : RollingDate(amount, unit);
      case 'fixed':
        final start = _parseDay(json['start']);
        final end = _parseDay(json['end']);
        if ((json['start'] != null && start == null) || (json['end'] != null && end == null)) {
          return null;
        }
        if (start == null && end == null) {
          return null;
        }
        if (start != null && end != null && end.isBefore(start)) {
          return null;
        }
        return FixedDates(start: start, end: end);
      case 'onThisDay':
        return const OnThisDay();
      case 'calendar':
        final years = _parseInts(json['years'], min: 1800, max: 9999);
        final months = _parseInts(json['months'], min: 1, max: 12);
        return years == null || months == null || (years.isEmpty && months.isEmpty)
            ? null
            : CalendarDates(years: years, months: months);
    }
    return null;
  }
}

String _formatDay(DateTime day) =>
    '${day.year.toString().padLeft(4, '0')}-${day.month.toString().padLeft(2, '0')}-${day.day.toString().padLeft(2, '0')}';

DateTime? _parseDay(Object? value) {
  if (value is! String) {
    return null;
  }
  final match = RegExp(r'^(\d{4})-(\d{2})-(\d{2})$').firstMatch(value);
  if (match == null) {
    return null;
  }
  final year = int.parse(match.group(1)!);
  final month = int.parse(match.group(2)!);
  final day = int.parse(match.group(3)!);
  final parsed = DateTime.utc(year, month, day);
  // Rejects dates such as 2024-02-31, which DateTime would roll over.
  return parsed.year == year && parsed.month == month && parsed.day == day ? parsed : null;
}

Set<int>? _parseInts(Object? value, {required int min, required int max}) {
  if (value == null) {
    return const {};
  }
  if (value is! List || value.any((item) => item is! int || item < min || item > max)) {
    return null;
  }
  return value.cast<int>().toSet();
}

/// One of the named ranges ("today", "last 30 days", "this month" …).
class PresetDate extends DateCriterion {
  final RelativeDatePreset preset;

  const PresetDate(this.preset);

  @override
  bool get isRelative => true;

  @override
  ResolvedDate resolve(DateTime now) {
    final today = _dayOf(now);
    final tomorrow = _addDays(today, 1);
    final interval = switch (preset) {
      RelativeDatePreset.today => WallClockInterval(today, tomorrow),
      RelativeDatePreset.yesterday => WallClockInterval(_addDays(today, -1), today),
      RelativeDatePreset.last7Days => WallClockInterval(_addDays(today, -6), tomorrow),
      RelativeDatePreset.last30Days => WallClockInterval(_addDays(today, -29), tomorrow),
      RelativeDatePreset.last90Days => WallClockInterval(_addDays(today, -89), tomorrow),
      RelativeDatePreset.last12Months => WallClockInterval(_addDays(_addMonths(today, -12), 1), tomorrow),
      RelativeDatePreset.thisMonth => WallClockInterval(
        DateTime.utc(today.year, today.month),
        DateTime.utc(today.year, today.month + 1),
      ),
      RelativeDatePreset.lastMonth => WallClockInterval(
        DateTime.utc(today.year, today.month - 1),
        DateTime.utc(today.year, today.month),
      ),
      RelativeDatePreset.thisYear => WallClockInterval(DateTime.utc(today.year), DateTime.utc(today.year + 1)),
      RelativeDatePreset.lastYear => WallClockInterval(DateTime.utc(today.year - 1), DateTime.utc(today.year)),
    };
    return ResolvedDate(intervals: [interval]);
  }

  @override
  Map<String, Object?> toJson() => {'kind': 'preset', 'preset': preset.name};

  @override
  bool operator ==(Object other) => other is PresetDate && other.preset == preset;

  @override
  int get hashCode => Object.hash(PresetDate, preset);
}

/// "The last N days / weeks / months / years", up to and including today.
class RollingDate extends DateCriterion {
  final int amount;
  final RollingUnit unit;

  const RollingDate(this.amount, this.unit) : assert(amount > 0);

  @override
  bool get isRelative => true;

  @override
  ResolvedDate resolve(DateTime now) {
    final today = _dayOf(now);
    final start = switch (unit) {
      RollingUnit.days => _addDays(today, -(amount - 1)),
      RollingUnit.weeks => _addDays(today, -(amount * 7 - 1)),
      RollingUnit.months => _addDays(_addMonths(today, -amount), 1),
      RollingUnit.years => _addDays(_addMonths(today, -amount * 12), 1),
    };
    return ResolvedDate(intervals: [WallClockInterval(start, _addDays(today, 1))]);
  }

  @override
  Map<String, Object?> toJson() => {'kind': 'rolling', 'amount': amount, 'unit': unit.name};

  @override
  bool operator ==(Object other) => other is RollingDate && other.amount == amount && other.unit == unit;

  @override
  int get hashCode => Object.hash(RollingDate, amount, unit);
}

/// Fixed calendar dates, both inclusive. Either end may be left open.
class FixedDates extends DateCriterion {
  final DateTime? start;
  final DateTime? end;

  FixedDates({DateTime? start, DateTime? end})
    : start = start == null ? null : _dayOf(start),
      end = end == null ? null : _dayOf(end);

  @override
  bool get isRelative => false;

  @override
  ResolvedDate resolve(DateTime now) =>
      ResolvedDate(intervals: [WallClockInterval(start, end == null ? null : _addDays(end!, 1))]);

  @override
  Map<String, Object?> toJson() => {
    'kind': 'fixed',
    if (start != null) 'start': _formatDay(start!),
    if (end != null) 'end': _formatDay(end!),
  };

  @override
  bool operator ==(Object other) => other is FixedDates && other.start == start && other.end == end;

  @override
  int get hashCode => Object.hash(FixedDates, start, end);
}

/// Today's day and month in earlier years. On 29 February only leap years match.
class OnThisDay extends DateCriterion {
  const OnThisDay();

  @override
  bool get isRelative => true;

  @override
  ResolvedDate resolve(DateTime now) => ResolvedDate(months: {now.month}, day: now.day, beforeYear: now.year);

  @override
  Map<String, Object?> toJson() => {'kind': 'onThisDay'};

  @override
  bool operator ==(Object other) => other is OnThisDay;

  @override
  int get hashCode => (OnThisDay).hashCode;
}

/// Particular years and/or months ("December of any year", "2022 and 2023").
class CalendarDates extends DateCriterion {
  final Set<int> years;
  final Set<int> months;

  CalendarDates({Iterable<int> years = const [], Iterable<int> months = const []})
    : years = Set.unmodifiable(years),
      months = Set.unmodifiable(months);

  @override
  bool get isRelative => false;

  @override
  ResolvedDate resolve(DateTime now) => ResolvedDate(years: years, months: months);

  @override
  Map<String, Object?> toJson() => {
    'kind': 'calendar',
    if (years.isNotEmpty) 'years': years.toList()..sort(),
    if (months.isNotEmpty) 'months': months.toList()..sort(),
  };

  @override
  bool operator ==(Object other) =>
      other is CalendarDates &&
      const SetEquality<int>().equals(other.years, years) &&
      const SetEquality<int>().equals(other.months, months);

  @override
  int get hashCode =>
      Object.hash(CalendarDates, const SetEquality<int>().hash(years), const SetEquality<int>().hash(months));
}
