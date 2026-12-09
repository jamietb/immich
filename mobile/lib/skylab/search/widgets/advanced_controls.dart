// SL-004 – Advanced Search Filters: the building blocks of the filter sheet.
//
// Sections, three-way switches, min/max fields, pick-from-a-list fields and the
// rows for things the server cannot do. They hold no criteria themselves: each
// shows a value and reports a change, and the sheet decides what that means.
//
// Everything here has to survive the largest text sizes, so nothing has a fixed
// height, rows of chips wrap, and pairs of controls stack when they would no
// longer fit side by side.

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/extensions/string_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/skylab/search/advanced_filter_labels.dart';
import 'package:immich_mobile/skylab/search/widgets/advanced_filter_form.dart';
import 'package:immich_mobile/widgets/common/search_field.dart';
import 'package:immich_mobile/widgets/search/search_filter/search_filter_utils.dart';

/// A list longer than this gets a search field in its picker.
const advancedPickerSearchThreshold = 8;

/// True when the text is so large that two controls no longer fit side by side.
bool advancedLargeText(BuildContext context) => MediaQuery.textScalerOf(context).scale(10) > 13;

/// The words for a field that cannot be read. [input] gives the limits to quote.
String inputErrorText(BuildContext context, InputError error, {RangeInput? input}) => switch (error) {
  InputError.number => context.t.skylab_adv_error_number,
  InputError.wholeNumber => context.t.skylab_adv_error_whole_number,
  InputError.positive => context.t.skylab_adv_error_positive,
  InputError.notNegative => context.t.skylab_adv_error_not_negative,
  InputError.tooLarge =>
    input == null
        ? context.t.skylab_adv_error_number
        : context.t.skylab_adv_error_too_large(value: formatFilterNumber(input.highest)),
  InputError.outOfRange =>
    input == null
        ? context.t.skylab_adv_error_number
        : context.t.skylab_adv_error_between(
            from: formatFilterNumber(input.lowest ?? 0),
            to: formatFilterNumber(input.highest),
          ),
  InputError.minAboveMax => context.t.skylab_adv_error_min_above_max,
  InputError.exposure => context.t.skylab_adv_error_exposure,
  InputError.ratio => context.t.skylab_adv_error_ratio,
  InputError.latitude => context.t.skylab_adv_error_latitude,
  InputError.longitude => context.t.skylab_adv_error_longitude,
  InputError.radius => context.t.skylab_adv_error_radius,
  InputError.coordinates => context.t.skylab_adv_error_coordinates,
};

// ---------------------------------------------------------------------------------------------
// Sections
// ---------------------------------------------------------------------------------------------

/// One collapsible section of the sheet. Collapsed unless something in it is
/// switched on (or needs correcting), so a sheet with a few filters set opens
/// on exactly those.
///
/// Callers of the sheet build their own leading sections ("Libraries") with it.
class AdvancedFilterSection extends StatefulWidget {
  const AdvancedFilterSection({
    super.key,
    required this.id,
    required this.title,
    this.icon,
    this.activeCount = 0,
    this.hasError = false,
    this.onClear,
    this.initiallyExpanded,
    required this.children,
  });

  /// Names the section in widget keys: `skylab_adv_section_<id>`.
  final String id;
  final String title;
  final IconData? icon;

  /// How many filters of this section are switched on.
  final int activeCount;

  /// A value in this section cannot be used. Shown on the header, because the
  /// section may be collapsed while "Apply" is refused because of it.
  final bool hasError;
  final VoidCallback? onClear;
  final bool? initiallyExpanded;
  final List<Widget> children;

  @override
  State<AdvancedFilterSection> createState() => _AdvancedFilterSectionState();
}

class _AdvancedFilterSectionState extends State<AdvancedFilterSection> {
  late bool _expanded = widget.initiallyExpanded ?? (widget.activeCount > 0 || widget.hasError);

  void _toggle() => setState(() => _expanded = !_expanded);

  @override
  Widget build(BuildContext context) {
    final scheme = context.colorScheme;
    final summary = context.t.skylab_adv_section_semantics(section: widget.title, count: widget.activeCount);
    final onClear = widget.onClear;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Semantics(
          button: true,
          expanded: _expanded,
          label: widget.hasError ? context.t.skylab_adv_section_error(summary: summary) : summary,
          onTap: _toggle,
          excludeSemantics: true,
          child: InkWell(
            key: Key('skylab_adv_section_${widget.id}'),
            onTap: _toggle,
            child: ConstrainedBox(
              constraints: const BoxConstraints(minHeight: 56),
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
                child: Row(
                  children: [
                    if (widget.icon != null) ...[
                      Icon(widget.icon, color: scheme.onSurfaceVariant),
                      const SizedBox(width: 16),
                    ],
                    Expanded(child: Text(widget.title, style: context.textTheme.titleMedium)),
                    if (widget.hasError)
                      Padding(
                        padding: const EdgeInsets.only(left: 8),
                        child: Icon(
                          Icons.error_outline,
                          key: Key('skylab_adv_section_error_${widget.id}'),
                          color: scheme.error,
                        ),
                      ),
                    if (widget.activeCount > 0)
                      Padding(
                        padding: const EdgeInsets.only(left: 8),
                        child: DecoratedBox(
                          decoration: ShapeDecoration(color: scheme.secondaryContainer, shape: const StadiumBorder()),
                          child: Padding(
                            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 2),
                            child: Text(
                              '${widget.activeCount}',
                              key: Key('skylab_adv_count_${widget.id}'),
                              style: context.textTheme.labelLarge?.copyWith(color: scheme.onSecondaryContainer),
                            ),
                          ),
                        ),
                      ),
                    const SizedBox(width: 8),
                    Icon(_expanded ? Icons.expand_less : Icons.expand_more, color: scheme.onSurfaceVariant),
                  ],
                ),
              ),
            ),
          ),
        ),
        if (_expanded)
          Padding(
            key: Key('skylab_adv_section_body_${widget.id}'),
            padding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                if (onClear != null && (widget.activeCount > 0 || widget.hasError))
                  Align(
                    alignment: AlignmentDirectional.centerEnd,
                    child: TextButton(
                      key: Key('skylab_adv_clear_${widget.id}'),
                      onPressed: onClear,
                      child: Text(
                        context.t.skylab_adv_section_clear,
                        semanticsLabel: context.t.skylab_adv_section_clear_semantics(section: widget.title),
                      ),
                    ),
                  ),
                ...widget.children,
              ],
            ),
          ),
        Divider(height: 1, color: scheme.outlineVariant),
      ],
    );
  }
}

/// The title of a sheet.
///
/// A sheet keeps its title and its buttons in place and scrolls what lies
/// between them. At the largest text sizes those two alone can fill most of a
/// small screen, so there the title is put into the scrolling part instead and
/// only the buttons stay put (see [advancedLargeText]).
class AdvancedSheetTitle extends StatelessWidget {
  const AdvancedSheetTitle(this.text, {super.key});

  final String text;

  @override
  Widget build(BuildContext context) => Padding(
    padding: const EdgeInsets.all(16),
    child: Semantics(
      header: true,
      child: Text(text, style: context.textTheme.headlineSmall, textAlign: TextAlign.center),
    ),
  );
}

/// An explanation in small print.
class AdvancedNote extends StatelessWidget {
  const AdvancedNote(this.text, {super.key});

  final String text;

  @override
  Widget build(BuildContext context) => Padding(
    padding: const EdgeInsets.symmetric(vertical: 4),
    child: Text(text, style: context.textTheme.bodySmall?.copyWith(color: context.colorScheme.onSurfaceVariant)),
  );
}

/// The name of one control inside a section.
class AdvancedFieldLabel extends StatelessWidget {
  const AdvancedFieldLabel(this.text, {super.key});

  final String text;

  @override
  Widget build(BuildContext context) => Padding(
    padding: const EdgeInsets.only(top: 12, bottom: 4),
    child: Semantics(header: true, child: Text(text, style: context.textTheme.titleSmall)),
  );
}

/// Something the server cannot filter by. Listed so that nobody goes looking
/// for it, and disabled so that it cannot be mistaken for a working filter.
class AdvancedUnavailableTile extends StatelessWidget {
  const AdvancedUnavailableTile({super.key, required this.id, required this.title, required this.reason});

  final String id;
  final String title;
  final String reason;

  @override
  Widget build(BuildContext context) => ListTile(
    key: Key('skylab_adv_unavailable_$id'),
    enabled: false,
    contentPadding: EdgeInsets.zero,
    leading: const Icon(Icons.block),
    title: Text(title),
    subtitle: Text(reason),
  );
}

// ---------------------------------------------------------------------------------------------
// Three-way switches and chips
// ---------------------------------------------------------------------------------------------

/// One choice of a segmented control or a chip group.
@immutable
class ChipOption<T> {
  const ChipOption(this.value, this.label);

  final T value;
  final String label;
}

/// A labelled control with a few segments, one of which is switched on.
class AdvancedSegmented<T> extends StatelessWidget {
  const AdvancedSegmented({
    super.key,
    required this.keyName,
    required this.label,
    required this.options,
    required this.selected,
    required this.onSelected,
    required this.nameOf,
    this.note,
  });

  /// The control is keyed `<keyName>`, the words on its segments `<keyName>_<nameOf(value)>`.
  final String keyName;
  final String label;
  final List<ChipOption<T>> options;
  final T selected;
  final ValueChanged<T> onSelected;
  final String Function(T value) nameOf;
  final String? note;

  @override
  Widget build(BuildContext context) {
    final current = options.where((option) => option.value == selected).firstOrNull;
    // A few words side by side do not fit at the largest text sizes, so there the segments are stacked.
    final stacked = advancedLargeText(context);

    // Announced as "<label>, <state>" before the segments, which then only need their own word.
    return Semantics(
      container: true,
      label: label,
      value: current?.label,
      child: Padding(
        padding: const EdgeInsets.only(top: 12),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            ExcludeSemantics(child: Text(label, style: context.textTheme.titleSmall)),
            if (note != null) AdvancedNote(note!),
            const SizedBox(height: 4),
            SegmentedButton<T>(
              key: Key(keyName),
              showSelectedIcon: false,
              direction: stacked ? Axis.vertical : Axis.horizontal,
              // The usual outline is a stadium. Around a stack that is a tall pill whose round ends cut into the words.
              style: stacked
                  ? SegmentedButton.styleFrom(
                      shape: const RoundedRectangleBorder(borderRadius: BorderRadius.all(Radius.circular(16))),
                    )
                  : null,
              segments: [
                for (final option in options)
                  ButtonSegment(
                    value: option.value,
                    label: Text(option.label, key: Key('${keyName}_${nameOf(option.value)}')),
                  ),
              ],
              selected: {selected},
              onSelectionChanged: (selection) => onSelected(selection.first),
            ),
          ],
        ),
      ),
    );
  }
}

enum TriState { any, yes, no }

/// How the two limiting states of a three-way switch are named.
enum TriWording {
  /// "Only" / "Exclude", for kinds of items (Live Photos, favourites).
  onlyExclude,

  /// "Yes" / "No", for questions (has a GPS position).
  yesNo,
}

/// Any / only / exclude for a condition stored as `bool?`.
class AdvancedTriState extends StatelessWidget {
  const AdvancedTriState({
    super.key,
    required this.id,
    required this.label,
    required this.value,
    required this.onChanged,
    this.wording = TriWording.onlyExclude,
    this.note,
  });

  /// Names the control in widget keys: `skylab_adv_tri_<id>`, and `…_any`, `…_yes`, `…_no` for its segments.
  final String id;
  final String label;
  final bool? value;
  final ValueChanged<bool?> onChanged;
  final TriWording wording;
  final String? note;

  @override
  Widget build(BuildContext context) => AdvancedSegmented<TriState>(
    keyName: 'skylab_adv_tri_$id',
    label: label,
    note: note,
    options: [
      ChipOption(TriState.any, context.t.skylab_adv_any),
      ChipOption(TriState.yes, wording == TriWording.yesNo ? context.t.skylab_adv_yes : context.t.skylab_adv_only),
      ChipOption(TriState.no, wording == TriWording.yesNo ? context.t.skylab_adv_no : context.t.skylab_adv_exclude),
    ],
    selected: switch (value) {
      null => TriState.any,
      true => TriState.yes,
      false => TriState.no,
    },
    onSelected: (state) => onChanged(switch (state) {
      TriState.any => null,
      TriState.yes => true,
      TriState.no => false,
    }),
    nameOf: (state) => state.name,
  );
}

/// Chips of which any number can be switched on.
class AdvancedChipSet<T> extends StatelessWidget {
  const AdvancedChipSet({
    super.key,
    required this.keyPrefix,
    required this.options,
    required this.selected,
    required this.onChanged,
    required this.nameOf,
  });

  /// Each chip is keyed `<keyPrefix>_<nameOf(value)>`.
  final String keyPrefix;
  final List<ChipOption<T>> options;
  final Set<T> selected;
  final ValueChanged<Set<T>> onChanged;
  final String Function(T value) nameOf;

  @override
  Widget build(BuildContext context) => Wrap(
    spacing: 8,
    runSpacing: 4,
    children: [
      for (final option in options)
        FilterChip(
          key: Key('${keyPrefix}_${nameOf(option.value)}'),
          label: Text(option.label),
          selected: selected.contains(option.value),
          onSelected: (on) => onChanged({
            for (final value in selected)
              if (value != option.value) value,
            if (on) option.value,
          }),
        ),
    ],
  );
}

/// Chips of which exactly one is switched on.
class AdvancedChipChoice<T> extends StatelessWidget {
  const AdvancedChipChoice({
    super.key,
    required this.keyPrefix,
    required this.options,
    required this.selected,
    required this.onSelected,
    required this.nameOf,
  });

  /// Each chip is keyed `<keyPrefix>_<nameOf(value)>`.
  final String keyPrefix;
  final List<ChipOption<T>> options;
  final T selected;
  final ValueChanged<T> onSelected;
  final String Function(T value) nameOf;

  @override
  Widget build(BuildContext context) => Wrap(
    spacing: 8,
    runSpacing: 4,
    children: [
      for (final option in options)
        ChoiceChip(
          key: Key('${keyPrefix}_${nameOf(option.value)}'),
          label: Text(option.label),
          selected: option.value == selected,
          onSelected: (_) => onSelected(option.value),
        ),
    ],
  );
}

// ---------------------------------------------------------------------------------------------
// Typed values
// ---------------------------------------------------------------------------------------------

/// The decoration of every text field in the sheet. The app's theme draws
/// fields as rounded outlines but says nothing about the error state, which
/// would otherwise fall back to an underline.
InputDecoration advancedInputDecoration(
  BuildContext context, {
  required String label,
  String? semanticsLabel,
  String? errorText,
  String? hintText,
  Widget? suffixIcon,
}) {
  final errorBorder = OutlineInputBorder(
    borderSide: BorderSide(color: context.colorScheme.error),
    borderRadius: const BorderRadius.all(Radius.circular(15)),
  );
  return InputDecoration(
    label: Text(label, semanticsLabel: semanticsLabel),
    hintText: hintText,
    errorText: errorText,
    // An error is a sentence, and it has to stay readable at large text sizes.
    errorMaxLines: 5,
    errorBorder: errorBorder,
    focusedErrorBorder: errorBorder,
    suffixIcon: suffixIcon,
  );
}

/// The keyboard for a number field. The plain number pads have no minus sign,
/// colon or slash, so anything that needs one gets the fuller keyboard.
TextInputType advancedNumberKeyboard({bool whole = false, bool punctuation = false}) => punctuation
    ? const TextInputType.numberWithOptions(signed: true, decimal: true)
    : whole
    ? TextInputType.number
    : const TextInputType.numberWithOptions(decimal: true);

/// Two controls next to each other, or one above the other when the text is large.
class AdvancedSideBySide extends StatelessWidget {
  const AdvancedSideBySide({super.key, required this.first, required this.second});

  final Widget first;
  final Widget second;

  @override
  Widget build(BuildContext context) => advancedLargeText(context)
      ? Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [first, const SizedBox(height: 12), second])
      : Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Expanded(child: first),
            const SizedBox(width: 12),
            Expanded(child: second),
          ],
        );
}

/// A single number field with its error underneath.
class AdvancedNumberField extends StatelessWidget {
  const AdvancedNumberField({
    super.key,
    required this.controller,
    required this.label,
    this.semanticsLabel,
    this.errorText,
    this.hintText,
    this.keyboardType,
  });

  final TextEditingController controller;
  final String label;
  final String? semanticsLabel;
  final String? errorText;
  final String? hintText;
  final TextInputType? keyboardType;

  @override
  Widget build(BuildContext context) => TextField(
    controller: controller,
    keyboardType: keyboardType ?? advancedNumberKeyboard(),
    inputFormatters: [LengthLimitingTextInputFormatter(24)],
    onTapOutside: (_) => FocusManager.instance.primaryFocus?.unfocus(),
    decoration: advancedInputDecoration(
      context,
      label: label,
      semanticsLabel: semanticsLabel,
      errorText: errorText,
      hintText: hintText,
    ),
  );
}

/// A minimum and a maximum. Either may stay empty, which means "no limit".
class AdvancedRangeFields extends StatelessWidget {
  const AdvancedRangeFields({
    super.key,
    required this.id,
    required this.label,
    required this.fields,
    required this.reading,
    this.input,
    this.note,
  });

  /// Names the fields in widget keys: `skylab_adv_<id>_min` and `skylab_adv_<id>_max`.
  final String id;

  /// What is measured, with its unit: "Width (px)".
  final String label;
  final RangeFields fields;
  final RangeReading reading;
  final RangeInput? input;
  final String? note;

  @override
  Widget build(BuildContext context) {
    final minError = reading.minError;
    final maxError = reading.maxError;
    final keyboard = advancedNumberKeyboard(
      whole: input?.whole ?? false,
      punctuation: (input?.syntax ?? NumberSyntax.plain) != NumberSyntax.plain,
    );

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        AdvancedFieldLabel(label),
        if (note != null) AdvancedNote(note!),
        const SizedBox(height: 4),
        AdvancedSideBySide(
          first: AdvancedNumberField(
            key: Key('skylab_adv_${id}_min'),
            controller: fields.min.controller,
            label: context.t.skylab_adv_min,
            semanticsLabel: context.t.skylab_adv_min_semantics(field: label),
            errorText: minError == null ? null : inputErrorText(context, minError, input: input),
            keyboardType: keyboard,
          ),
          second: AdvancedNumberField(
            key: Key('skylab_adv_${id}_max'),
            controller: fields.max.controller,
            label: context.t.skylab_adv_max,
            semanticsLabel: context.t.skylab_adv_max_semantics(field: label),
            errorText: maxError == null ? null : inputErrorText(context, maxError, input: input),
            keyboardType: keyboard,
          ),
        ),
      ],
    );
  }
}

/// A list of words or phrases: chips that can be removed, and a field to add one.
class AdvancedTermsInput extends StatelessWidget {
  const AdvancedTermsInput({
    super.key,
    required this.id,
    required this.label,
    required this.terms,
    required this.controller,
    required this.onAdd,
    required this.onRemove,
  });

  /// Names the parts in widget keys: `skylab_adv_<id>_field`, `…_add`, `…_term_<index>`.
  final String id;
  final String label;
  final List<String> terms;
  final TextEditingController controller;
  final VoidCallback onAdd;
  final ValueChanged<int> onRemove;

  @override
  Widget build(BuildContext context) => Column(
    crossAxisAlignment: CrossAxisAlignment.stretch,
    children: [
      AdvancedFieldLabel(label),
      if (terms.isNotEmpty)
        Padding(
          padding: const EdgeInsets.only(bottom: 8),
          child: Wrap(
            spacing: 8,
            runSpacing: 4,
            children: [
              for (final (index, term) in terms.indexed)
                InputChip(
                  key: Key('skylab_adv_${id}_term_$index'),
                  label: Text(term),
                  onDeleted: () => onRemove(index),
                  deleteButtonTooltipMessage: context.t.skylab_adv_remove_value(value: term),
                ),
            ],
          ),
        ),
      TextField(
        key: Key('skylab_adv_${id}_field'),
        controller: controller,
        textInputAction: TextInputAction.done,
        // The stored criteria refuse longer phrases.
        inputFormatters: [LengthLimitingTextInputFormatter(200)],
        onSubmitted: (_) => onAdd(),
        onTapOutside: (_) => FocusManager.instance.primaryFocus?.unfocus(),
        decoration: advancedInputDecoration(
          context,
          label: context.t.skylab_adv_words_hint,
          semanticsLabel: context.t.skylab_adv_labelled_value(label: label, value: context.t.skylab_adv_words_hint),
          suffixIcon: IconButton(
            key: Key('skylab_adv_${id}_add'),
            icon: const Icon(Icons.add),
            tooltip: context.t.skylab_adv_words_add,
            onPressed: onAdd,
          ),
        ),
      ),
    ],
  );
}

// ---------------------------------------------------------------------------------------------
// Picking from a list
// ---------------------------------------------------------------------------------------------

/// One entry of a pick-from-a-list field.
@immutable
class AdvancedOption<T> {
  const AdvancedOption({
    required this.value,
    required this.id,
    required this.label,
    this.leading,
    this.unavailable = false,
  });

  final T value;

  /// Tells entries apart and names them in widget keys. Two people can share a label.
  final String id;
  final String label;
  final Widget? leading;

  /// The entry is chosen but no longer exists (an album that was deleted or is
  /// no longer shared). It is shown with a warning mark, and its [label] says
  /// so in words; it stays listed so that it can be removed.
  final bool unavailable;
}

/// Several values chosen from a list: the chosen ones as removable chips, and a
/// button that opens the list.
class AdvancedMultiSelect<T> extends StatelessWidget {
  const AdvancedMultiSelect({
    super.key,
    required this.id,
    required this.label,
    required this.selected,
    required this.options,
    required this.onChanged,
    this.loading = false,
    this.failed = false,
    this.note,
  });

  /// Names the parts in widget keys: `skylab_adv_select_<id>` and `skylab_adv_selected_<id>_<option id>`.
  final String id;
  final String label;

  /// What is chosen. May hold entries that [options] no longer offers (a person
  /// who was merged away, a country outside the libraries now searched): they
  /// stay visible so that they can be removed.
  final List<AdvancedOption<T>> selected;
  final List<AdvancedOption<T>> options;
  final ValueChanged<List<T>> onChanged;

  /// The list is still being read.
  final bool loading;

  /// The list could not be read. What is chosen can still be removed.
  final bool failed;
  final String? note;

  Future<void> _choose(BuildContext context) async {
    final offered = {for (final option in options) option.id};
    final chosen = await showAdvancedPicker<T>(
      context,
      title: label,
      options: [...selected.where((option) => !offered.contains(option.id)), ...options],
      selectedIds: {for (final option in selected) option.id},
    );
    if (chosen != null) {
      onChanged(chosen);
    }
  }

  @override
  Widget build(BuildContext context) => Column(
    crossAxisAlignment: CrossAxisAlignment.stretch,
    children: [
      AdvancedFieldLabel(label),
      if (note != null) AdvancedNote(note!),
      Wrap(
        spacing: 8,
        runSpacing: 4,
        crossAxisAlignment: WrapCrossAlignment.center,
        children: [
          for (final option in selected)
            InputChip(
              key: Key('skylab_adv_selected_${id}_${option.id}'),
              avatar: option.unavailable
                  ? Icon(
                      Icons.error_outline,
                      key: Key('skylab_adv_selected_gone_${id}_${option.id}'),
                      size: 18,
                      color: context.colorScheme.error,
                    )
                  : null,
              label: Text(option.label),
              onDeleted: () => onChanged([
                for (final other in selected)
                  if (other.id != option.id) other.value,
              ]),
              deleteButtonTooltipMessage: context.t.skylab_adv_remove_value(value: option.label),
            ),
          ActionChip(
            key: Key('skylab_adv_select_$id'),
            avatar: loading
                ? const SizedBox.square(dimension: 16, child: CircularProgressIndicator(strokeWidth: 2))
                : const Icon(Icons.playlist_add_check, size: 18),
            label: Text(
              context.t.skylab_adv_choose,
              semanticsLabel: context.t.skylab_adv_choose_semantics(field: label),
            ),
            onPressed: loading || failed ? null : () => _choose(context),
          ),
        ],
      ),
      if (failed)
        Padding(
          padding: const EdgeInsets.only(top: 4),
          child: Text(
            context.t.skylab_adv_picker_error,
            key: Key('skylab_adv_select_error_$id'),
            style: context.textTheme.bodySmall?.copyWith(color: context.colorScheme.error),
          ),
        ),
    ],
  );
}

/// Opens the list for an [AdvancedMultiSelect]. Returns the chosen values, or
/// null when the list was closed without "Done".
Future<List<T>?> showAdvancedPicker<T>(
  BuildContext context, {
  required String title,
  required List<AdvancedOption<T>> options,
  required Set<String> selectedIds,
}) => showFilterBottomSheet<List<T>?>(
  context: context,
  isScrollControlled: true,
  child: Builder(
    builder: (sheetContext) => Padding(
      // Keeps the search field and the buttons above the keyboard.
      padding: EdgeInsets.only(bottom: MediaQuery.viewInsetsOf(sheetContext).bottom),
      child: FractionallySizedBox(
        heightFactor: 0.8,
        child: _AdvancedPicker<T>(title: title, options: options, selectedIds: selectedIds),
      ),
    ),
  ),
);

class _AdvancedPicker<T> extends StatefulWidget {
  const _AdvancedPicker({required this.title, required this.options, required this.selectedIds});

  final String title;
  final List<AdvancedOption<T>> options;
  final Set<String> selectedIds;

  @override
  State<_AdvancedPicker<T>> createState() => _AdvancedPickerState<T>();
}

class _AdvancedPickerState<T> extends State<_AdvancedPicker<T>> {
  late final Set<String> _selected = {...widget.selectedIds};
  final _searchFocus = FocusNode();
  String _query = '';

  @override
  void dispose() {
    _searchFocus.dispose();
    super.dispose();
  }

  static String _fold(String text) => text.toLowerCase().removeDiacritics();

  void _done() {
    Navigator.of(context).pop(<T>[
      for (final option in widget.options)
        if (_selected.contains(option.id)) option.value,
    ]);
  }

  @override
  Widget build(BuildContext context) {
    final query = _fold(_query.trim());
    final shown = query.isEmpty
        ? widget.options
        : widget.options.where((option) => _fold(option.label).contains(query)).toList();

    // With large text the title is the first thing in the list (see [AdvancedSheetTitle]).
    final scrollingTitle = advancedLargeText(context) ? AdvancedSheetTitle(widget.title) : null;
    final leading = scrollingTitle == null ? 0 : 1;

    return SafeArea(
      child: Column(
        children: [
          if (scrollingTitle == null) AdvancedSheetTitle(widget.title),
          if (widget.options.length > advancedPickerSearchThreshold)
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 0, 16, 8),
              child: SearchField(
                key: const Key('skylab_adv_picker_search'),
                focusNode: _searchFocus,
                hintText: context.t.skylab_adv_picker_search,
                filled: true,
                onChanged: (value) => setState(() => _query = value),
              ),
            ),
          Expanded(
            child: shown.isEmpty
                ? ListView(
                    children: [
                      ?scrollingTitle,
                      Padding(
                        padding: const EdgeInsets.all(24),
                        child: Text(
                          widget.options.isEmpty
                              ? context.t.skylab_adv_picker_empty
                              : context.t.skylab_adv_picker_no_match,
                          key: const Key('skylab_adv_picker_empty'),
                          textAlign: TextAlign.center,
                          style: context.textTheme.bodyMedium?.copyWith(color: context.colorScheme.onSurfaceVariant),
                        ),
                      ),
                    ],
                  )
                : ListView.builder(
                    key: const Key('skylab_adv_picker_list'),
                    itemCount: shown.length + leading,
                    itemBuilder: (context, index) {
                      if (index < leading) {
                        return scrollingTitle;
                      }
                      final option = shown[index - leading];
                      return CheckboxListTile(
                        key: Key('skylab_adv_option_${option.id}'),
                        value: _selected.contains(option.id),
                        onChanged: (on) => setState(() {
                          if (on ?? false) {
                            _selected.add(option.id);
                          } else {
                            _selected.remove(option.id);
                          }
                        }),
                        secondary:
                            option.leading ??
                            (option.unavailable ? Icon(Icons.error_outline, color: context.colorScheme.error) : null),
                        title: Text(option.label),
                      );
                    },
                  ),
          ),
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
                    key: const Key('skylab_adv_picker_cancel'),
                    onPressed: () => Navigator.of(context).pop(),
                    child: Text(context.t.cancel),
                  ),
                  ElevatedButton(
                    key: const Key('skylab_adv_picker_done'),
                    onPressed: _done,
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
