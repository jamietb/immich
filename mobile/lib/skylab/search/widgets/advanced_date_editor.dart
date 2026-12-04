// SL-004 – Advanced Search Filters: the editor for one date condition.
//
// A date condition is "which date" (taken, uploaded, modified) plus "when". It
// is edited in its own small sheet and handed back whole, so the filter sheet
// only ever holds conditions that are complete: "Done" stays disabled until the
// condition can be used.

import 'package:easy_localization/easy_localization.dart';
import 'package:flutter/material.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/extensions/datetime_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/advanced_filter_labels.dart';
import 'package:immich_mobile/skylab/search/date_criterion.dart';
import 'package:immich_mobile/skylab/search/widgets/advanced_controls.dart';
import 'package:immich_mobile/widgets/search/search_filter/search_filter_utils.dart';

/// The ways of saying "when". One per subclass of [DateCriterion].
enum _When { preset, onThisDay, rolling, fixed, calendar }

/// The limits of the stored criteria (see `DateCriterion.fromJson`).
const _maxRollingAmount = 10000;
const _firstYear = 1800;
const _lastYear = 9999;

/// Opens the editor. Returns the condition, or null when it was closed without "Done".
Future<DateFilter?> showAdvancedDateEditor(BuildContext context, {DateFilter? initial}) =>
    showFilterBottomSheet<DateFilter?>(
      context: context,
      isScrollControlled: true,
      child: Builder(
        builder: (sheetContext) => Padding(
          // Keeps the number and year fields above the keyboard.
          padding: EdgeInsets.only(bottom: MediaQuery.viewInsetsOf(sheetContext).bottom),
          child: ConstrainedBox(
            constraints: BoxConstraints(maxHeight: MediaQuery.sizeOf(sheetContext).height * 0.9),
            child: AdvancedDateEditor(
              initial: initial,
              onDone: (filter) => Navigator.of(sheetContext).pop(filter),
              onCancel: () => Navigator.of(sheetContext).pop(),
            ),
          ),
        ),
      ),
    );

class AdvancedDateEditor extends StatefulWidget {
  const AdvancedDateEditor({super.key, this.initial, required this.onDone, required this.onCancel});

  /// The condition to change, or null for a new one.
  final DateFilter? initial;
  final ValueChanged<DateFilter> onDone;
  final VoidCallback onCancel;

  @override
  State<AdvancedDateEditor> createState() => _AdvancedDateEditorState();
}

class _AdvancedDateEditorState extends State<AdvancedDateEditor> {
  var _field = DateField.taken;
  var _when = _When.preset;

  // Every way of saying "when" keeps what was entered for it, so that looking
  // at another one and coming back loses nothing.
  var _preset = RelativeDatePreset.last30Days;
  final _amount = TextEditingController(text: '30');
  var _unit = RollingUnit.days;
  DateTime? _start;
  DateTime? _end;
  var _months = <int>{};
  final _years = TextEditingController();

  @override
  void initState() {
    super.initState();
    final initial = widget.initial;
    if (initial != null) {
      _field = initial.field;
      switch (initial.criterion) {
        case PresetDate(:final preset):
          _when = _When.preset;
          _preset = preset;
        case OnThisDay():
          _when = _When.onThisDay;
        case RollingDate(:final amount, :final unit):
          _when = _When.rolling;
          _amount.text = '$amount';
          _unit = unit;
        case FixedDates(:final start, :final end):
          _when = _When.fixed;
          _start = start;
          _end = end;
        case CalendarDates(:final years, :final months):
          _when = _When.calendar;
          _months = {...months};
          _years.text = (years.toList()..sort()).join(', ');
      }
    }
    _amount.addListener(_typed);
    _years.addListener(_typed);
  }

  @override
  void dispose() {
    _amount.dispose();
    _years.dispose();
    super.dispose();
  }

  void _typed() => setState(() {});

  int? get _rollingAmount {
    final amount = RegExp(r'^\d{1,5}$').hasMatch(_amount.text.trim()) ? int.parse(_amount.text.trim()) : null;
    return amount == null || amount < 1 || amount > _maxRollingAmount ? null : amount;
  }

  /// The years typed, or null when something in the field is not a year.
  Set<int>? get _typedYears {
    final years = <int>{};
    for (final part in _years.text.split(RegExp(r'[,;\s]+')).where((part) => part.isNotEmpty)) {
      final year = RegExp(r'^\d{4}$').hasMatch(part) ? int.parse(part) : null;
      if (year == null || year < _firstYear || year > _lastYear) {
        return null;
      }
      years.add(year);
    }
    return years;
  }

  bool get _datesInOrder => _start == null || _end == null || !_end!.isBefore(_start!);

  /// What the editor stands for, or null while it cannot be used.
  DateCriterion? get _criterion {
    switch (_when) {
      case _When.preset:
        return PresetDate(_preset);
      case _When.onThisDay:
        return const OnThisDay();
      case _When.rolling:
        final amount = _rollingAmount;
        return amount == null ? null : RollingDate(amount, _unit);
      case _When.fixed:
        return (_start == null && _end == null) || !_datesInOrder ? null : FixedDates(start: _start, end: _end);
      case _When.calendar:
        final years = _typedYears;
        return years == null || (years.isEmpty && _months.isEmpty)
            ? null
            : CalendarDates(years: years, months: _months);
    }
  }

  Future<void> _pick({required bool start}) async {
    final today = DateTime.now();
    final first = DateTime(_firstYear);
    final last = DateTime(today.year + 10, 12, 31);
    final current = (start ? _start : _end) ?? (start ? _end : _start) ?? today;
    // The picker refuses a date outside its range, and a stored date can be anything.
    final shown = DateTime(current.year, current.month, current.day);
    final picked = await showDatePicker(
      context: context,
      initialDate: shown.isBefore(first)
          ? first
          : shown.isAfter(last)
          ? last
          : shown,
      firstDate: first,
      lastDate: last,
      helpText: start ? context.t.skylab_adv_date_start : context.t.skylab_adv_date_end,
    );
    if (picked == null || !mounted) {
      return;
    }
    // Calendar days are compared and stored without a time zone (see date_criterion.dart).
    final day = DateTime.utc(picked.year, picked.month, picked.day);
    setState(() {
      if (start) {
        _start = day;
      } else {
        _end = day;
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    final criterion = _criterion;
    final scheme = context.colorScheme;
    final hintStyle = context.textTheme.bodySmall?.copyWith(color: scheme.onSurfaceVariant);
    final errorStyle = context.textTheme.bodySmall?.copyWith(color: scheme.error);
    final monthFormat = DateFormat('LLL', resolvedDateTimeLocale());

    // With large text only the buttons stay in place; the title and the summary scroll (see [AdvancedSheetTitle]).
    final scrollAll = advancedLargeText(context);
    final title = AdvancedSheetTitle(context.t.skylab_adv_date_editor_title);
    final summary = criterion == null
        ? null
        : Padding(
            padding: const EdgeInsets.fromLTRB(16, 4, 16, 0),
            child: Text(
              describeDateFilter(context, DateFilter(field: _field, criterion: criterion)),
              key: const Key('skylab_adv_date_summary'),
              style: context.textTheme.bodyLarge,
              textAlign: TextAlign.center,
            ),
          );

    final fields = Padding(
      padding: const EdgeInsets.symmetric(horizontal: 16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          AdvancedSegmented<DateField>(
            keyName: 'skylab_adv_date_field',
            label: context.t.skylab_adv_date_field,
            options: [for (final field in DateField.values) ChipOption(field, describeDateField(context, field))],
            selected: _field,
            onSelected: (field) => setState(() => _field = field),
            nameOf: (field) => field.name,
          ),
          AdvancedFieldLabel(context.t.skylab_adv_date_kind),
          AdvancedChipChoice<_When>(
            keyPrefix: 'skylab_adv_date_kind',
            options: [
              ChipOption(_When.preset, context.t.skylab_adv_date_kind_preset),
              ChipOption(_When.onThisDay, context.t.skylab_adv_date_kind_on_this_day),
              ChipOption(_When.rolling, context.t.skylab_adv_date_kind_rolling),
              ChipOption(_When.fixed, context.t.skylab_adv_date_kind_fixed),
              ChipOption(_When.calendar, context.t.skylab_adv_date_kind_calendar),
            ],
            selected: _when,
            onSelected: (when) => setState(() => _when = when),
            nameOf: (when) => when.name,
          ),
          const SizedBox(height: 8),
          Divider(height: 1, color: scheme.outlineVariant),
          const SizedBox(height: 12),
          ...switch (_when) {
            _When.preset => [
              AdvancedChipChoice<RelativeDatePreset>(
                keyPrefix: 'skylab_adv_date_preset',
                options: [
                  for (final preset in RelativeDatePreset.values)
                    ChipOption(preset, describeDatePreset(context, preset)),
                ],
                selected: _preset,
                onSelected: (preset) => setState(() => _preset = preset),
                nameOf: (preset) => preset.name,
              ),
            ],
            _When.onThisDay => [Text(context.t.skylab_adv_date_on_this_day_note, style: hintStyle)],
            _When.rolling => [
              AdvancedNumberField(
                key: const Key('skylab_adv_date_rolling_amount'),
                controller: _amount,
                label: context.t.skylab_adv_date_rolling_amount,
                keyboardType: advancedNumberKeyboard(whole: true),
                errorText: _rollingAmount == null && _amount.text.trim().isNotEmpty
                    ? context.t.skylab_adv_date_rolling_error
                    : null,
              ),
              const SizedBox(height: 8),
              AdvancedChipChoice<RollingUnit>(
                keyPrefix: 'skylab_adv_date_unit',
                options: [
                  ChipOption(RollingUnit.days, context.t.skylab_adv_date_unit_days),
                  ChipOption(RollingUnit.weeks, context.t.skylab_adv_date_unit_weeks),
                  ChipOption(RollingUnit.months, context.t.skylab_adv_date_unit_months),
                  ChipOption(RollingUnit.years, context.t.skylab_adv_date_unit_years),
                ],
                selected: _unit,
                onSelected: (unit) => setState(() => _unit = unit),
                nameOf: (unit) => unit.name,
              ),
              AdvancedNote(context.t.skylab_adv_date_rolling_note),
            ],
            _When.fixed => [
              _DayButton(
                id: 'start',
                label: context.t.skylab_adv_date_start,
                clearLabel: context.t.skylab_adv_date_clear_start,
                day: _start,
                onPick: () => _pick(start: true),
                onClear: () => setState(() => _start = null),
              ),
              const SizedBox(height: 8),
              _DayButton(
                id: 'end',
                label: context.t.skylab_adv_date_end,
                clearLabel: context.t.skylab_adv_date_clear_end,
                day: _end,
                onPick: () => _pick(start: false),
                onClear: () => setState(() => _end = null),
              ),
              const SizedBox(height: 8),
              if (!_datesInOrder)
                Text(
                  context.t.skylab_adv_date_fixed_error_order,
                  key: const Key('skylab_adv_date_fixed_error'),
                  style: errorStyle,
                )
              else if (_start == null && _end == null)
                Text(context.t.skylab_adv_date_fixed_error_empty, style: hintStyle),
            ],
            _When.calendar => [
              AdvancedFieldLabel(context.t.skylab_adv_date_months),
              AdvancedChipSet<int>(
                keyPrefix: 'skylab_adv_date_month',
                options: [
                  for (var month = 1; month <= 12; month++)
                    ChipOption(month, monthFormat.format(DateTime.utc(2000, month))),
                ],
                selected: _months,
                onChanged: (months) => setState(() => _months = months),
                nameOf: (month) => '$month',
              ),
              const SizedBox(height: 12),
              TextField(
                key: const Key('skylab_adv_date_years'),
                controller: _years,
                keyboardType: advancedNumberKeyboard(punctuation: true),
                onTapOutside: (_) => FocusManager.instance.primaryFocus?.unfocus(),
                decoration: advancedInputDecoration(
                  context,
                  label: context.t.skylab_adv_date_years,
                  hintText: context.t.skylab_adv_date_years_hint,
                  errorText: _typedYears == null ? context.t.skylab_adv_date_years_error : null,
                ),
              ),
              const SizedBox(height: 8),
              if (_typedYears != null && _typedYears!.isEmpty && _months.isEmpty)
                Text(context.t.skylab_adv_date_calendar_error_empty, style: hintStyle),
            ],
          },
          const SizedBox(height: 12),
        ],
      ),
    );

    return SafeArea(
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          if (!scrollAll) title,
          Flexible(
            child: SingleChildScrollView(
              key: const Key('skylab_adv_date_editor_scroll'),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [if (scrollAll) title, fields, if (scrollAll) ?summary],
              ),
            ),
          ),
          if (!scrollAll) ?summary,
          Padding(
            padding: const EdgeInsets.all(8),
            child: Align(
              alignment: AlignmentDirectional.centerEnd,
              child: Wrap(
                spacing: 8,
                runSpacing: 4,
                alignment: WrapAlignment.end,
                children: [
                  OutlinedButton(
                    key: const Key('skylab_adv_date_cancel'),
                    onPressed: widget.onCancel,
                    child: Text(context.t.cancel),
                  ),
                  ElevatedButton(
                    key: const Key('skylab_adv_date_done'),
                    onPressed: criterion == null
                        ? null
                        : () => widget.onDone(DateFilter(field: _field, criterion: criterion)),
                    child: Text(context.t.done),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}

/// A button that shows a day and opens the date picker, with a way to unset the day.
class _DayButton extends StatelessWidget {
  const _DayButton({
    required this.id,
    required this.label,
    required this.clearLabel,
    required this.day,
    required this.onPick,
    required this.onClear,
  });

  final String id;
  final String label;
  final String clearLabel;
  final DateTime? day;
  final VoidCallback onPick;
  final VoidCallback onClear;

  @override
  Widget build(BuildContext context) {
    final day = this.day;
    return Row(
      children: [
        Expanded(
          child: OutlinedButton.icon(
            key: Key('skylab_adv_date_$id'),
            onPressed: onPick,
            icon: const Icon(Icons.event),
            label: Text(
              context.t.skylab_adv_labelled_value(
                label: label,
                value: day == null
                    ? context.t.skylab_adv_date_not_set
                    : describeDateCriterion(context, FixedDates(start: day, end: day)),
              ),
            ),
          ),
        ),
        if (day != null)
          IconButton(
            key: Key('skylab_adv_date_${id}_clear'),
            onPressed: onClear,
            icon: const Icon(Icons.close),
            tooltip: clearLabel,
          ),
      ],
    );
  }
}
