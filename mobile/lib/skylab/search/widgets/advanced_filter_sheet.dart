// SL-004 – Advanced Search Filters: the "Advanced filters" sheet of the search screen.
//
// A tall sheet with one collapsible section per kind of condition. It edits a
// copy: nothing reaches the search until "Apply", and closing the sheet any
// other way changes nothing.
//
// The sheet offers only what the app can really filter by. Things people may
// look for that Immich cannot answer are listed as disabled rows with the
// reason, rather than left out (which reads as "forgotten") or shown as
// controls that do nothing.

import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/data/store.dart';
import 'package:immich_mobile/domain/models/person.model.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/presentation/widgets/images/remote_image_provider.dart';
import 'package:immich_mobile/skylab/relevance/relevance_default.dart';
import 'package:immich_mobile/skylab/relevance/relevance_labels.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/relevance/widgets/search_diagnostics.page.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/advanced_filter_labels.dart';
import 'package:immich_mobile/skylab/search/local_search.dart';
import 'package:immich_mobile/skylab/search/search.providers.dart';
import 'package:immich_mobile/skylab/search/search_session.provider.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/skylab/search/widgets/advanced_controls.dart';
import 'package:immich_mobile/skylab/search/widgets/advanced_date_editor.dart';
import 'package:immich_mobile/skylab/search/widgets/advanced_filter_form.dart';
import 'package:immich_mobile/skylab/search/widgets/advanced_place_lookup.dart';
import 'package:immich_mobile/utils/image_url_builder.dart';
import 'package:immich_mobile/widgets/search/search_filter/search_filter_utils.dart';

/// The stored criteria refuse more date conditions than this.
const _maxDateConditions = 20;

/// What the sheet hands back on "Apply".
@immutable
class AdvancedFilterResult {
  final AdvancedCriteria criteria;
  final SearchSort sort;

  /// The order among results [sort] leaves equal. Null: the usual one.
  final SearchSort? thenBy;

  /// Where the results of a ranked search end. Null: nowhere, which only a search saved
  /// before there were relevance settings can still say.
  final RelevanceSettings? relevance;

  const AdvancedFilterResult({
    required this.criteria,
    required this.sort,
    this.thenBy,
    this.relevance = RelevanceSettings.standard,
  });

  @override
  bool operator ==(Object other) =>
      other is AdvancedFilterResult &&
      other.criteria == criteria &&
      other.sort == sort &&
      other.thenBy == thenBy &&
      other.relevance == relevance;

  @override
  int get hashCode => Object.hash(criteria, sort, thenBy, relevance);

  @override
  String toString() =>
      'AdvancedFilterResult(${criteria.activeCount} filters, ${sort.name}'
      '${thenBy == null ? '' : ' then ${thenBy!.name}'}, relevance: ${relevance ?? 'as saved'})';
}

/// Opens the sheet on [criteria], [sort], [thenBy] and [relevance]. Returns what was
/// applied, or null when the sheet was closed without "Apply".
///
/// [ranked] says that the search has smart-search text or a reference picture, so the server
/// ranks the results: the default order is the ranking, and [relevance] says where the results
/// end. [leadingSections] are put before the sheet's own sections (build them with
/// [AdvancedFilterSection] so that they look the same).
Future<AdvancedFilterResult?> showAdvancedFilterSheet(
  BuildContext context, {
  required AdvancedCriteria criteria,
  required SearchSort sort,
  required bool ranked,
  SearchSort? thenBy,
  RelevanceSettings? relevance = RelevanceSettings.standard,
  List<Widget> leadingSections = const [],
}) => showFilterBottomSheet<AdvancedFilterResult?>(
  context: context,
  isScrollControlled: true,
  child: Builder(
    builder: (sheetContext) => Padding(
      // Keeps the field being typed in, and the buttons, above the keyboard.
      padding: EdgeInsets.only(bottom: MediaQuery.viewInsetsOf(sheetContext).bottom),
      child: FractionallySizedBox(
        heightFactor: 0.9,
        child: AdvancedFilterSheet(
          criteria: criteria,
          sort: sort,
          thenBy: thenBy,
          relevance: relevance,
          ranked: ranked,
          leadingSections: leadingSections,
          onApply: (result) => Navigator.of(sheetContext).pop(result),
        ),
      ),
    ),
  ),
);

/// Opens the sheet on the advanced filters and the order of the search screen,
/// and applies what comes back. [ranked] as for [showAdvancedFilterSheet].
Future<void> editSearchScreenFilters(BuildContext context, {required bool ranked}) async {
  // The widget that asked may be gone by the time the sheet closes; the search screen's state is not.
  final container = ProviderScope.containerOf(context, listen: false);
  final extras = container.read(skylabSearchExtrasProvider);
  final result = await showAdvancedFilterSheet(
    context,
    criteria: extras.criteria,
    sort: extras.sort,
    thenBy: extras.thenBy,
    relevance: extras.relevance,
    ranked: ranked,
  );
  if (result != null) {
    container
        .read(skylabSearchExtrasProvider.notifier)
        .set(criteria: result.criteria, sort: result.sort, thenBy: result.thenBy, relevance: () => result.relevance);
  }
}

/// The body of the sheet.
class AdvancedFilterSheet extends ConsumerStatefulWidget {
  const AdvancedFilterSheet({
    super.key,
    required this.criteria,
    required this.sort,
    required this.ranked,
    this.thenBy,
    this.relevance = RelevanceSettings.standard,
    this.leadingSections = const [],
    required this.onApply,
  });

  final AdvancedCriteria criteria;
  final SearchSort sort;
  final SearchSort? thenBy;

  /// Where the results of a ranked search end. Null: a search that was saved without one.
  final RelevanceSettings? relevance;

  /// The search has smart-search text or a reference picture: results are ranked by the server.
  final bool ranked;
  final List<Widget> leadingSections;

  /// Called with the edited criteria and order when "Apply" is pressed. Never called otherwise.
  final ValueChanged<AdvancedFilterResult> onApply;

  @override
  ConsumerState<AdvancedFilterSheet> createState() => _AdvancedFilterSheetState();
}

class _AdvancedFilterSheetState extends ConsumerState<AdvancedFilterSheet> {
  late final AdvancedFilterForm _form;

  /// A number of best matches that is not one of the offered ones.
  late final TextEditingController _bestController;
  bool _bestError = false;

  @override
  void initState() {
    super.initState();
    _form = AdvancedFilterForm(
      criteria: widget.criteria,
      sort: widget.sort,
      thenBy: widget.thenBy,
      relevance: widget.relevance,
      // "Reset" is "as a new search": with the person's own default.
      relevanceWhenReset: () => ref.read(skylabRelevanceDefaultProvider),
      ranked: widget.ranked,
    )..addListener(_formChanged);
    final best = widget.relevance?.best;
    _bestController = TextEditingController(
      text: best == null || RelevanceSettings.bestCounts.contains(best) ? '' : '$best',
    );
  }

  @override
  void dispose() {
    _form
      ..removeListener(_formChanged)
      ..dispose();
    _bestController.dispose();
    super.dispose();
  }

  void _formChanged() {
    if (mounted) {
      setState(() {});
    }
  }

  Future<void> _editDate(int? index) async {
    final dates = _form.choices.dates;
    final edited = await showAdvancedDateEditor(context, initial: index == null ? null : dates[index]);
    if (edited == null || !mounted) {
      return;
    }
    _form.change(
      (criteria) => criteria.copyWith(
        dates: index == null
            ? [...criteria.dates, edited]
            : [
                for (final (i, date) in criteria.dates.indexed)
                  if (i == index) edited else date,
              ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final t = context.t;
    final form = _form;
    final reading = form.read();
    final choices = form.choices;

    final facetsValue = ref.watch(skylabSearchFacetsProvider);
    final facets = facetsValue.valueOrNull ?? const SearchFacets();
    final facetsLoading = facetsValue.isLoading && !facetsValue.hasValue;
    final facetsFailed = facetsValue.hasError && !facetsValue.hasValue;

    // The same list of people the upstream people filter offers.
    final peopleValue = ref.watch(Store.people.all());
    // The albums this account can open, under their names of today, straight from the app's own
    // database (so it works offline). Null until it has been read: nothing is called
    // "not available" before that is known.
    final albumsValue = ref.watch(skylabAlbumsProvider);
    final albumNames = albumsValue.valueOrNull;
    final albumsLoading = albumsValue.isLoading && !albumsValue.hasValue;
    final albumsFailed = albumsValue.hasError && !albumsValue.hasValue;

    Widget section(
      AdvancedSection section, {
      required String title,
      required IconData icon,
      required List<Widget> children,
      bool? open,
    }) => AdvancedFilterSection(
      // Open or closed belongs to the section, wherever the caller's own sections put it in the list.
      key: ValueKey(section),
      id: section.name,
      title: title,
      icon: icon,
      activeCount: reading.activeIn(section),
      hasError: reading.invalidSections.contains(section),
      onClear: () => form.clearSection(section),
      initiallyExpanded: open,
      children: children,
    );

    Widget range(RangeInput input, String label, {String? note}) => AdvancedRangeFields(
      id: input.name,
      label: label,
      fields: form.fields(input),
      reading: reading.ranges[input]!,
      input: input,
      note: note,
    );

    Widget unavailable(String id, String title, {String? reason}) => AdvancedUnavailableTile(
      id: id,
      title: title,
      reason: reason ?? t.skylab_adv_unavailable(version: advancedFiltersServerVersion),
    );

    /// A pick-from-a-list field over values found in the libraries being searched.
    Widget valuePicker(
      AdvancedFilterKey key,
      String label, {
      required Set<String> selected,
      required List<String> offered,
      required AdvancedCriteria Function(AdvancedCriteria criteria, Set<String> values) apply,
      String Function(String value) labelOf = _itself,
    }) {
      AdvancedOption<String> option(String value) => AdvancedOption(value: value, id: value, label: labelOf(value));
      return AdvancedMultiSelect<String>(
        id: key.name,
        label: label,
        selected: [for (final value in selected.toList()..sort(_byName)) option(value)],
        options: [for (final value in offered) option(value)],
        loading: facetsLoading,
        failed: facetsFailed,
        onChanged: (values) => form.change((criteria) => apply(criteria, values.toSet())),
      );
    }

    /// A pick-from-a-list field over people or albums. [others] is the opposite
    /// list ("none of these" for "any of these"): an entry cannot be in both,
    /// so choosing it here takes it out there.
    Widget refPicker(
      AdvancedFilterKey key,
      String label, {
      required List<NamedRef> selected,
      required List<AdvancedOption<NamedRef>> offered,
      required AdvancedCriteria Function(AdvancedCriteria criteria, List<NamedRef> refs) apply,
      bool loading = false,
      bool failed = false,
      bool Function(NamedRef ref)? isGone,
      String? goneNote,
    }) {
      final known = {for (final option in offered) option.id: option};
      // Shown under its current name when it still exists. Otherwise it keeps the name it was
      // chosen under and stays listed, marked when it is known to be gone, so that it can be removed.
      AdvancedOption<NamedRef> remembered(NamedRef ref) {
        final gone = isGone?.call(ref) ?? false;
        final name = describeRef(context, ref);
        return AdvancedOption(
          value: ref,
          id: ref.id,
          label: gone ? t.skylab_adv_album_unavailable(name: name) : name,
          unavailable: gone,
        );
      }

      final chosen = [for (final ref in selected) known[ref.id] ?? remembered(ref)];
      return AdvancedMultiSelect<NamedRef>(
        id: key.name,
        label: label,
        selected: chosen,
        options: offered,
        loading: loading,
        failed: failed,
        note: chosen.any((option) => option.unavailable) ? goneNote : null,
        onChanged: (refs) => form.change((criteria) => apply(criteria, refs)),
      );
    }

    final people = [...peopleValue.valueOrNull ?? const <Person>[]]..sort(_peopleByName);
    final personOptions = [
      for (final person in people)
        AdvancedOption(
          value: NamedRef(id: person.id, name: person.name),
          id: person.id,
          label: person.name.trim().isEmpty ? t.skylab_adv_no_name : person.name,
          leading: _PersonAvatar(person: person),
        ),
    ];
    final peopleLoading = peopleValue.isLoading && !peopleValue.hasValue;
    final peopleFailed = peopleValue.hasError && !peopleValue.hasValue;

    final albumOptions = [
      for (final MapEntry(key: id, value: name)
          in (albumNames ?? const <String, String>{}).entries.toList()..sort(_albumsByName))
        AdvancedOption(
          value: NamedRef(id: id, name: name),
          id: id,
          label: name.trim().isEmpty ? t.skylab_adv_no_name : name,
        ),
    ];
    bool albumIsGone(NamedRef album) => isAlbumUnavailable(album, albumNames);

    final sortField = form.sort.field;
    // The direction a field starts with comes first: "Newest first", but "A to Z".
    final startsDescending = SearchSort.startingWith(sortField).descending;
    final thenField = form.thenBy?.field;
    final thenStartsDescending = thenField == null ? true : SearchSort.startingWith(thenField).descending;

    final relevance = form.relevance;
    final relevanceDefault = ref.watch(skylabRelevanceDefaultProvider);

    final ratio = AspectRatioPreset.matching(reading.ranges[RangeInput.aspectRatio]!.range);
    final activeCount = reading.criteria.activeCount;

    final sections = [
      // ---- Search relevance ---------------------------------------------------------------------
      // First, because it decides what the results are before any other order is applied.
      section(
        AdvancedSection.relevance,
        title: t.skylab_rel_section,
        icon: Icons.track_changes_rounded,
        // Open for every ranked search, also for one that is "Unrestricted" and so has no
        // condition to count: that is the search whose setting a person comes here to change.
        open: widget.ranked ? true : null,
        children: [
          if (!widget.ranked)
            AdvancedNote(t.skylab_rel_not_ranked, key: const Key('skylab_rel_not_ranked'))
          else ...[
            AdvancedNote(t.skylab_rel_note),
            AdvancedChipChoice<RelevancePreset?>(
              keyPrefix: 'skylab_rel_preset',
              options: [
                // Only a search that was saved without a setting can be left without one.
                if (widget.relevance == null) ChipOption(null, t.skylab_rel_legacy),
                for (final preset in RelevancePreset.values) ChipOption(preset, describePreset(context, preset)),
              ],
              selected: relevance?.preset,
              onSelected: (preset) => form.relevance = switch (preset) {
                null => null,
                // A strictness of one's own starts where the search is now.
                RelevancePreset.custom => RelevanceSettings.custom(
                  relevance?.strictness ?? RelevanceSettings.levels[RelevancePreset.balanced]!,
                  candidateLimit: relevance?.candidateLimit,
                ),
                RelevancePreset.bestMatches => RelevanceSettings.bestMatches(relevance?.best ?? 50),
                _ => RelevanceSettings(preset: preset, candidateLimit: relevance?.candidateLimit),
              },
              nameOf: (preset) => preset?.name ?? 'asSaved',
            ),
            AdvancedNote(
              relevance == null ? t.skylab_rel_legacy_note : describePresetEffect(context, relevance.preset),
              key: const Key('skylab_rel_preset_note'),
            ),
            if (relevance != null && relevance.preset == RelevancePreset.custom) ...[
              AdvancedFieldLabel(t.skylab_rel_level_title),
              Row(
                children: [
                  Text(t.skylab_rel_level_looser, style: context.textTheme.bodySmall),
                  Expanded(
                    child: Slider(
                      key: const Key('skylab_rel_level'),
                      min: RelevanceSettings.minLevel.toDouble(),
                      max: RelevanceSettings.maxLevel.toDouble(),
                      divisions: RelevanceSettings.maxLevel - RelevanceSettings.minLevel,
                      value: relevance.level!.toDouble(),
                      // Where it is, in words. A step on this scale is not a share of anything,
                      // so no number is read out as if it were one.
                      label: describeStrictness(context, relevance.level!),
                      semanticFormatterCallback: (value) => describeStrictness(context, value.round()),
                      onChanged: (value) => form.relevance = RelevanceSettings.custom(
                        value.round(),
                        candidateLimit: relevance.candidateLimit,
                      ),
                    ),
                  ),
                  Text(t.skylab_rel_level_stricter, style: context.textTheme.bodySmall),
                ],
              ),
              AdvancedNote(describeStrictness(context, relevance.level!), key: const Key('skylab_rel_level_note')),
            ],
            if (relevance != null && relevance.preset == RelevancePreset.bestMatches) ...[
              AdvancedFieldLabel(t.skylab_rel_best_title),
              AdvancedChipChoice<int>(
                keyPrefix: 'skylab_rel_best',
                options: [
                  for (final count in RelevanceSettings.bestCounts)
                    ChipOption(count, t.skylab_rel_best_chip(count: count)),
                ],
                selected: relevance.best!,
                onSelected: (count) {
                  _bestController.clear();
                  _bestError = false;
                  form.relevance = RelevanceSettings.bestMatches(count);
                },
                nameOf: (count) => '$count',
              ),
              const SizedBox(height: 8),
              TextField(
                key: const Key('skylab_rel_best_other'),
                controller: _bestController,
                keyboardType: TextInputType.number,
                inputFormatters: [FilteringTextInputFormatter.digitsOnly, LengthLimitingTextInputFormatter(4)],
                onTapOutside: (_) => FocusManager.instance.primaryFocus?.unfocus(),
                decoration: advancedInputDecoration(
                  context,
                  label: t.skylab_rel_best_other,
                  hintText: t.skylab_rel_best_other_hint,
                  errorText: _bestError ? t.skylab_rel_best_other_hint : null,
                ),
                onChanged: (text) {
                  final count = int.tryParse(text.trim());
                  final valid = count != null && count >= 1 && count <= RelevanceSettings.maxBest;
                  setState(() => _bestError = text.trim().isNotEmpty && !valid);
                  if (valid) {
                    form.relevance = RelevanceSettings.bestMatches(count);
                  }
                },
              ),
            ],
            if (relevance != null && relevance.preset != RelevancePreset.bestMatches) ...[
              AdvancedFieldLabel(t.skylab_rel_limit_title),
              AdvancedChipChoice<int?>(
                keyPrefix: 'skylab_rel_limit',
                options: [
                  for (final limit in RelevanceSettings.candidateLimits)
                    ChipOption(limit, describeCandidateLimit(context, limit)),
                ],
                selected: relevance.candidateLimit,
                onSelected: (limit) => form.relevance = relevance.withLimit(limit),
                nameOf: (limit) => switch (limit) {
                  null => 'auto',
                  RelevanceSettings.unlimited => 'none',
                  _ => '$limit',
                },
              ),
              AdvancedNote(t.skylab_rel_limit_note),
            ],
            if (relevance != null) ...[
              Align(
                alignment: AlignmentDirectional.centerStart,
                child: TextButton.icon(
                  key: const Key('skylab_rel_default'),
                  // Nothing to do when new searches already start like this.
                  onPressed: relevance == relevanceDefault
                      ? null
                      : () => unawaited(ref.read(skylabRelevanceDefaultProvider.notifier).set(relevance)),
                  icon: Icon(relevance == relevanceDefault ? Icons.check_rounded : Icons.push_pin_outlined, size: 18),
                  label: Text(t.skylab_rel_default_toggle),
                ),
              ),
              AdvancedNote(t.skylab_rel_default_note),
            ],
            Align(
              alignment: AlignmentDirectional.centerStart,
              child: TextButton.icon(
                key: const Key('skylab_rel_diagnostics'),
                onPressed: () => unawaited(openSearchDiagnostics(context)),
                icon: const Icon(Icons.troubleshoot_rounded, size: 18),
                label: Text(t.skylab_diag_title),
              ),
            ),
          ],
        ],
      ),

      // ---- Words --------------------------------------------------------------------------------
      section(
        AdvancedSection.words,
        title: t.skylab_adv_words,
        icon: Icons.text_fields,
        children: [
          AdvancedNote(t.skylab_adv_words_note),
          AdvancedTermsInput(
            id: 'include',
            label: t.skylab_adv_words_include,
            terms: choices.keywords.include,
            controller: form.includeText,
            onAdd: () => form.addTerm(exclude: false),
            onRemove: (index) => form.change(
              (criteria) => criteria.copyWith(
                keywords: criteria.keywords.copyWith(include: _without(criteria.keywords.include, index)),
              ),
            ),
          ),
          AdvancedSegmented<TermMatch>(
            keyName: 'skylab_adv_match',
            label: t.skylab_adv_words_match,
            options: [
              ChipOption(TermMatch.all, t.skylab_adv_words_match_all),
              ChipOption(TermMatch.any, t.skylab_adv_words_match_any),
            ],
            selected: choices.keywords.includeMatch,
            onSelected: (match) =>
                form.change((criteria) => criteria.copyWith(keywords: criteria.keywords.copyWith(includeMatch: match))),
            nameOf: (match) => match.name,
          ),
          AdvancedTermsInput(
            id: 'exclude',
            label: t.skylab_adv_words_exclude,
            terms: choices.keywords.exclude,
            controller: form.excludeText,
            onAdd: () => form.addTerm(exclude: true),
            onRemove: (index) => form.change(
              (criteria) => criteria.copyWith(
                keywords: criteria.keywords.copyWith(exclude: _without(criteria.keywords.exclude, index)),
              ),
            ),
          ),
        ],
      ),

      // ---- People -------------------------------------------------------------------------------
      section(
        AdvancedSection.people,
        title: t.skylab_adv_people,
        icon: Icons.people_outline,
        children: [
          refPicker(
            AdvancedFilterKey.peopleAny,
            t.skylab_adv_people_any,
            selected: choices.people.any,
            offered: personOptions,
            loading: peopleLoading,
            failed: peopleFailed,
            apply: (criteria, refs) => criteria.copyWith(
              people: criteria.people.copyWith(any: refs, none: _except(criteria.people.none, refs)),
            ),
          ),
          refPicker(
            AdvancedFilterKey.peopleNone,
            t.skylab_adv_people_none,
            selected: choices.people.none,
            offered: personOptions,
            loading: peopleLoading,
            failed: peopleFailed,
            apply: (criteria, refs) => criteria.copyWith(
              people: criteria.people.copyWith(none: refs, any: _except(criteria.people.any, refs)),
            ),
          ),
          SwitchListTile(
            key: const Key('skylab_adv_only_selected'),
            contentPadding: EdgeInsets.zero,
            title: Text(t.skylab_adv_people_only_selected),
            subtitle: Text(t.skylab_adv_people_only_selected_note),
            value: choices.people.onlySelected,
            onChanged: (on) =>
                form.change((criteria) => criteria.copyWith(people: criteria.people.copyWith(onlySelected: on))),
          ),
          AdvancedFieldLabel(t.skylab_adv_faces),
          AdvancedNote(t.skylab_adv_faces_note),
          AdvancedChipChoice<FacePresence?>(
            keyPrefix: 'skylab_adv_faces',
            options: [
              ChipOption(null, t.skylab_adv_any),
              for (final faces in FacePresence.values) ChipOption(faces, describeFacePresence(context, faces)),
            ],
            selected: choices.people.faces,
            onSelected: (faces) =>
                form.change((criteria) => criteria.copyWith(people: criteria.people.copyWith(faces: () => faces))),
            nameOf: (faces) => faces?.name ?? 'any',
          ),
        ],
      ),

      // ---- Date and time ------------------------------------------------------------------------
      section(
        AdvancedSection.dates,
        title: t.skylab_adv_dates,
        icon: Icons.calendar_month_outlined,
        children: [
          AdvancedNote(t.skylab_adv_dates_note),
          if (choices.dates.length > 1) AdvancedNote(t.skylab_adv_dates_all_note),
          for (final (index, date) in choices.dates.indexed)
            _DateConditionRow(
              index: index,
              text: describeDateFilter(context, date),
              onEdit: () => unawaited(_editDate(index)),
              onRemove: () => form.change((criteria) => criteria.copyWith(dates: _without(criteria.dates, index))),
            ),
          Align(
            alignment: AlignmentDirectional.centerStart,
            child: OutlinedButton.icon(
              key: const Key('skylab_adv_date_add'),
              onPressed: choices.dates.length >= _maxDateConditions ? null : () => unawaited(_editDate(null)),
              icon: const Icon(Icons.add),
              label: Text(t.skylab_adv_dates_add),
            ),
          ),
        ],
      ),

      // ---- Location -----------------------------------------------------------------------------
      section(
        AdvancedSection.location,
        title: t.skylab_adv_location,
        icon: Icons.place_outlined,
        children: [
          valuePicker(
            AdvancedFilterKey.countries,
            t.skylab_adv_countries,
            selected: choices.location.countries,
            offered: facets.countries,
            apply: (criteria, values) => criteria.copyWith(location: criteria.location.copyWith(countries: values)),
          ),
          valuePicker(
            AdvancedFilterKey.states,
            t.skylab_adv_states,
            selected: choices.location.states,
            offered: facets.states,
            apply: (criteria, values) => criteria.copyWith(location: criteria.location.copyWith(states: values)),
          ),
          valuePicker(
            AdvancedFilterKey.cities,
            t.skylab_adv_cities,
            selected: choices.location.cities,
            offered: facets.cities,
            apply: (criteria, values) => criteria.copyWith(location: criteria.location.copyWith(cities: values)),
          ),
          AdvancedTriState(
            id: AdvancedFilterKey.hasGps.name,
            label: t.skylab_adv_has_gps,
            wording: TriWording.yesNo,
            value: choices.location.hasGps,
            onChanged: (value) =>
                form.change((criteria) => criteria.copyWith(location: criteria.location.copyWith(hasGps: () => value))),
          ),
          AdvancedNearPlace(form: form, reading: reading.near),
        ],
      ),

      // ---- Media type ---------------------------------------------------------------------------
      section(
        AdvancedSection.mediaType,
        title: t.skylab_adv_media,
        icon: Icons.perm_media_outlined,
        children: [
          const SizedBox(height: 4),
          AdvancedChipSet<MediaKind>(
            keyPrefix: 'skylab_adv_kind',
            options: [for (final kind in MediaKind.values) ChipOption(kind, describeMediaKind(context, kind))],
            selected: choices.media.kinds,
            onChanged: (kinds) =>
                form.change((criteria) => criteria.copyWith(media: criteria.media.copyWith(kinds: kinds))),
            nameOf: (kind) => kind.name,
          ),
          AdvancedTriState(
            id: AdvancedFilterKey.livePhoto.name,
            label: t.skylab_adv_live_photo,
            value: choices.media.livePhoto,
            onChanged: (value) =>
                form.change((criteria) => criteria.copyWith(media: criteria.media.copyWith(livePhoto: () => value))),
          ),
          AdvancedTriState(
            id: AdvancedFilterKey.screenshot.name,
            label: t.skylab_adv_screenshot,
            note: t.skylab_adv_screenshot_note,
            value: choices.media.screenshot,
            onChanged: (value) =>
                form.change((criteria) => criteria.copyWith(media: criteria.media.copyWith(screenshot: () => value))),
          ),
          AdvancedTriState(
            id: AdvancedFilterKey.edited.name,
            label: t.skylab_adv_edited,
            note: t.skylab_adv_edited_note,
            value: choices.media.edited,
            onChanged: (value) =>
                form.change((criteria) => criteria.copyWith(media: criteria.media.copyWith(edited: () => value))),
          ),
        ],
      ),

      // ---- Image properties ---------------------------------------------------------------------
      section(
        AdvancedSection.image,
        title: t.skylab_adv_image,
        icon: Icons.image_outlined,
        children: [
          AdvancedNote(t.skylab_adv_image_note),
          range(RangeInput.width, t.skylab_adv_width),
          range(RangeInput.height, t.skylab_adv_height),
          range(RangeInput.megapixels, t.skylab_adv_megapixels),
          AdvancedFieldLabel(t.skylab_adv_orientation),
          AdvancedChipSet<PictureOrientation>(
            keyPrefix: 'skylab_adv_orientation',
            options: [
              for (final orientation in PictureOrientation.values)
                ChipOption(orientation, describeOrientation(context, orientation)),
            ],
            selected: choices.media.orientations,
            onChanged: (orientations) => form.change(
              (criteria) => criteria.copyWith(media: criteria.media.copyWith(orientations: orientations)),
            ),
            nameOf: (orientation) => orientation.name,
          ),
          AdvancedFieldLabel(t.skylab_adv_aspect_ratio),
          AdvancedNote(t.skylab_adv_aspect_ratio_note),
          // A preset is a shortcut for the two numbers below it, which is also
          // where it shows: one state, so the two can never disagree.
          Wrap(
            spacing: 8,
            runSpacing: 4,
            children: [
              for (final preset in AspectRatioPreset.all)
                ChoiceChip(
                  key: Key('skylab_adv_ratio_${preset.width}_${preset.height}'),
                  label: Text(preset.label),
                  selected: preset == ratio,
                  onSelected: (on) => form.setRange(RangeInput.aspectRatio, on ? preset.range : NumRange.none),
                ),
            ],
          ),
          range(RangeInput.aspectRatio, t.skylab_adv_aspect_ratio_custom),
        ],
      ),

      // ---- Video properties ---------------------------------------------------------------------
      section(
        AdvancedSection.video,
        title: t.skylab_adv_video,
        icon: Icons.videocam_outlined,
        children: [
          AdvancedNote(t.skylab_adv_duration_note),
          AdvancedSegmented<DurationUnit>(
            keyName: 'skylab_adv_duration_unit',
            label: t.skylab_adv_duration_unit,
            options: [
              ChipOption(DurationUnit.seconds, t.skylab_adv_unit_seconds),
              ChipOption(DurationUnit.minutes, t.skylab_adv_unit_minutes),
            ],
            selected: form.durationUnit,
            onSelected: (unit) => form.durationUnit = unit,
            nameOf: (unit) => unit.name,
          ),
          range(
            RangeInput.duration,
            form.durationUnit == DurationUnit.minutes ? t.skylab_adv_duration_minutes : t.skylab_adv_duration_seconds,
          ),
          const SizedBox(height: 8),
          unavailable('frameRate', t.skylab_adv_frame_rate),
          unavailable('codec', t.skylab_adv_codec),
          unavailable('hdr', t.skylab_adv_hdr),
        ],
      ),

      // ---- File properties ----------------------------------------------------------------------
      section(
        AdvancedSection.file,
        title: t.skylab_adv_file,
        icon: Icons.insert_drive_file_outlined,
        children: [
          range(RangeInput.fileSize, t.skylab_adv_file_size),
          AdvancedFieldLabel(t.skylab_adv_formats),
          AdvancedChipSet<FileFormat>(
            keyPrefix: 'skylab_adv_format',
            options: [for (final format in FileFormat.values) ChipOption(format, describeFileFormat(context, format))],
            selected: choices.media.formats,
            onChanged: (formats) =>
                form.change((criteria) => criteria.copyWith(media: criteria.media.copyWith(formats: formats))),
            nameOf: (format) => format.name,
          ),
          valuePicker(
            AdvancedFilterKey.extensions,
            t.skylab_adv_extensions,
            selected: choices.media.extensions,
            offered: facets.extensions,
            labelOf: describeExtension,
            apply: (criteria, values) => criteria.copyWith(media: criteria.media.copyWith(extensions: values)),
          ),
        ],
      ),

      // ---- Camera and EXIF ----------------------------------------------------------------------
      section(
        AdvancedSection.camera,
        title: t.skylab_adv_camera,
        icon: Icons.photo_camera_outlined,
        children: [
          AdvancedNote(t.skylab_adv_camera_note),
          valuePicker(
            AdvancedFilterKey.makes,
            t.skylab_adv_makes,
            selected: choices.camera.makes,
            offered: facets.makes,
            apply: (criteria, values) => criteria.copyWith(camera: criteria.camera.copyWith(makes: values)),
          ),
          valuePicker(
            AdvancedFilterKey.models,
            t.skylab_adv_models,
            selected: choices.camera.models,
            offered: facets.models,
            apply: (criteria, values) => criteria.copyWith(camera: criteria.camera.copyWith(models: values)),
          ),
          valuePicker(
            AdvancedFilterKey.lenses,
            t.skylab_adv_lenses,
            selected: choices.camera.lenses,
            offered: facets.lenses,
            apply: (criteria, values) => criteria.copyWith(camera: criteria.camera.copyWith(lenses: values)),
          ),
          range(RangeInput.iso, t.skylab_adv_iso),
          range(RangeInput.aperture, t.skylab_adv_aperture),
          range(RangeInput.focalLength, t.skylab_adv_focal_length),
          range(RangeInput.exposure, t.skylab_adv_exposure, note: t.skylab_adv_exposure_note),
          AdvancedTriState(
            id: AdvancedFilterKey.hasCameraInfo.name,
            label: t.skylab_adv_has_camera_info,
            wording: TriWording.yesNo,
            value: choices.camera.hasCameraInfo,
            onChanged: (value) => form.change(
              (criteria) => criteria.copyWith(camera: criteria.camera.copyWith(hasCameraInfo: () => value)),
            ),
          ),
          const SizedBox(height: 8),
          unavailable('flash', t.skylab_adv_flash),
          unavailable('exposureCompensation', t.skylab_adv_exposure_compensation),
        ],
      ),

      // ---- Albums and organisation --------------------------------------------------------------
      section(
        AdvancedSection.organisation,
        title: t.skylab_adv_organisation,
        icon: Icons.photo_album_outlined,
        children: [
          AdvancedTriState(
            id: AdvancedFilterKey.favourite.name,
            label: t.skylab_adv_favourite,
            note: t.skylab_adv_favourite_note,
            value: choices.organisation.favourite,
            onChanged: (value) => form.change(
              (criteria) => criteria.copyWith(organisation: criteria.organisation.copyWith(favourite: () => value)),
            ),
          ),
          AdvancedTriState(
            id: AdvancedFilterKey.inAnyAlbum.name,
            label: t.skylab_adv_in_any_album,
            wording: TriWording.yesNo,
            value: choices.organisation.inAnyAlbum,
            onChanged: (value) => form.change(
              (criteria) => criteria.copyWith(organisation: criteria.organisation.copyWith(inAnyAlbum: () => value)),
            ),
          ),
          refPicker(
            AdvancedFilterKey.albumsAny,
            t.skylab_adv_albums_any,
            selected: choices.organisation.albumsAny,
            offered: albumOptions,
            loading: albumsLoading,
            failed: albumsFailed,
            isGone: albumIsGone,
            goneNote: t.skylab_adv_albums_unavailable_note,
            apply: (criteria, refs) => criteria.copyWith(
              organisation: criteria.organisation.copyWith(
                albumsAny: refs,
                albumsNone: _except(criteria.organisation.albumsNone, refs),
              ),
            ),
          ),
          refPicker(
            AdvancedFilterKey.albumsNone,
            t.skylab_adv_albums_none,
            selected: choices.organisation.albumsNone,
            offered: albumOptions,
            loading: albumsLoading,
            failed: albumsFailed,
            isGone: albumIsGone,
            goneNote: t.skylab_adv_albums_unavailable_note,
            apply: (criteria, refs) => criteria.copyWith(
              organisation: criteria.organisation.copyWith(
                albumsNone: refs,
                albumsAny: _except(criteria.organisation.albumsAny, refs),
              ),
            ),
          ),
          AdvancedTriState(
            id: AdvancedFilterKey.stacked.name,
            label: t.skylab_adv_stacked,
            value: choices.organisation.stacked,
            onChanged: (value) => form.change(
              (criteria) => criteria.copyWith(organisation: criteria.organisation.copyWith(stacked: () => value)),
            ),
          ),
          AdvancedTriState(
            id: AdvancedFilterKey.hasDescription.name,
            label: t.skylab_adv_has_description,
            wording: TriWording.yesNo,
            value: choices.organisation.hasDescription,
            onChanged: (value) => form.change(
              (criteria) =>
                  criteria.copyWith(organisation: criteria.organisation.copyWith(hasDescription: () => value)),
            ),
          ),
          range(RangeInput.rating, t.skylab_adv_rating, note: t.skylab_adv_rating_note),
          const SizedBox(height: 8),
          unavailable('tags', t.skylab_adv_tags, reason: t.skylab_adv_tags_reason),
        ],
      ),

      // ---- Order and relevance ------------------------------------------------------------------
      section(
        AdvancedSection.order,
        title: t.skylab_adv_order,
        icon: Icons.sort,
        children: [
          AdvancedNote(widget.ranked ? t.skylab_adv_order_note_ranked : t.skylab_adv_order_note_unranked),
          // First what to order by, then which way round. Every field has exactly two
          // directions, named for what the field is.
          AdvancedFieldLabel(t.skylab_adv_sort_by),
          AdvancedChipChoice<SortField>(
            keyPrefix: 'skylab_adv_sort_field',
            options: [for (final field in SortField.values) ChipOption(field, describeSortField(context, field))],
            selected: sortField,
            onSelected: (field) => form.sort = SearchSort.startingWith(field),
            nameOf: (field) => field.name,
          ),
          if (sortField != SortField.automatic)
            AdvancedSegmented<bool>(
              keyName: 'skylab_adv_sort',
              label: t.skylab_adv_sort_direction,
              options: [
                for (final descending in [startsDescending, !startsDescending])
                  ChipOption(descending, describeSortDirection(context, sortField, descending: descending)),
              ],
              selected: form.sort.descending,
              onSelected: (descending) => form.sort = SearchSort.of(sortField, descending: descending),
              nameOf: (descending) => descending ? 'desc' : 'asc',
            ),
          if (sortField == SortField.duration || sortField == SortField.rating)
            AdvancedNote(t.skylab_adv_order_note_missing),
          // The second order: what decides between results the first one leaves equal.
          if (sortField != SortField.automatic) ...[
            AdvancedFieldLabel(t.skylab_adv_then_by),
            AdvancedChipChoice<SortField?>(
              keyPrefix: 'skylab_adv_then_field',
              options: [
                ChipOption(null, widget.ranked ? t.skylab_adv_then_by_default_ranked : t.skylab_adv_then_by_default),
                for (final field in SortField.values)
                  if (field != SortField.automatic && field != sortField)
                    ChipOption(field, describeSortField(context, field)),
              ],
              selected: thenField,
              onSelected: (field) => form.thenBy = field == null ? null : SearchSort.startingWith(field),
              nameOf: (field) => field?.name ?? 'usual',
            ),
            if (thenField != null)
              AdvancedSegmented<bool>(
                keyName: 'skylab_adv_then',
                label: t.skylab_adv_sort_direction,
                options: [
                  for (final descending in [thenStartsDescending, !thenStartsDescending])
                    ChipOption(descending, describeSortDirection(context, thenField, descending: descending)),
                ],
                selected: form.thenBy!.descending,
                onSelected: (descending) => form.thenBy = SearchSort.of(thenField, descending: descending),
                nameOf: (descending) => descending ? 'desc' : 'asc',
              ),
            AdvancedNote(t.skylab_adv_then_by_note),
          ],
        ],
      ),
    ];

    // With large text the title scrolls with the sections (see [AdvancedSheetTitle]).
    final title = AdvancedSheetTitle(t.skylab_adv_title);
    final titleScrolls = advancedLargeText(context);

    return SafeArea(
      child: Column(
        children: [
          if (!titleScrolls) title,
          Expanded(
            // Not a lazy list: a field keeps its place and its focus while other sections open and close.
            child: SingleChildScrollView(
              key: const Key('skylab_adv_scroll'),
              keyboardDismissBehavior: ScrollViewKeyboardDismissBehavior.onDrag,
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [if (titleScrolls) title, ...widget.leadingSections, ...sections],
              ),
            ),
          ),
          if (!reading.isValid)
            Semantics(
              liveRegion: true,
              child: Padding(
                padding: const EdgeInsets.fromLTRB(16, 8, 16, 0),
                child: Text(
                  t.skylab_adv_fix_errors,
                  key: const Key('skylab_adv_fix_errors'),
                  style: context.textTheme.bodySmall?.copyWith(color: context.colorScheme.error),
                ),
              ),
            ),
          Padding(
            padding: const EdgeInsets.all(8),
            child: Align(
              alignment: AlignmentDirectional.centerEnd,
              // Wraps instead of overflowing when the text is large.
              child: Wrap(
                spacing: 8,
                runSpacing: 4,
                alignment: WrapAlignment.end,
                children: [
                  OutlinedButton(
                    key: const Key('skylab_adv_reset_all'),
                    onPressed: form.resetAll,
                    child: Text(t.skylab_adv_reset_all),
                  ),
                  ElevatedButton(
                    key: const Key('skylab_adv_apply'),
                    onPressed: reading.isValid
                        ? () => widget.onApply(
                            AdvancedFilterResult(
                              criteria: reading.criteria,
                              sort: reading.sort,
                              thenBy: reading.thenBy,
                              relevance: reading.relevance,
                            ),
                          )
                        : null,
                    child: Text(
                      t.skylab_adv_apply(count: activeCount),
                      semanticsLabel: t.skylab_adv_apply_semantics(count: activeCount),
                    ),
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

String _itself(String value) => value;

int _byName(String a, String b) => a.toLowerCase().compareTo(b.toLowerCase());

/// Named people first, by name; the unnamed ones after them.
int _peopleByName(Person a, Person b) {
  final aNamed = a.name.trim().isNotEmpty;
  final bNamed = b.name.trim().isNotEmpty;
  return aNamed == bNamed ? _byName(a.name, b.name) : (aNamed ? -1 : 1);
}

/// By name; albums can share a name, and then by ID so that the list never jumps about.
int _albumsByName(MapEntry<String, String> a, MapEntry<String, String> b) {
  final byName = _byName(a.value, b.value);
  return byName != 0 ? byName : a.key.compareTo(b.key);
}

List<T> _without<T>(List<T> items, int index) => [
  for (final (i, item) in items.indexed)
    if (i != index) item,
];

List<NamedRef> _except(List<NamedRef> refs, List<NamedRef> taken) => [
  for (final ref in refs)
    if (!taken.contains(ref)) ref,
];

/// One date condition in the list: what it says, and buttons to change or remove it.
class _DateConditionRow extends StatelessWidget {
  const _DateConditionRow({required this.index, required this.text, required this.onEdit, required this.onRemove});

  final int index;
  final String text;
  final VoidCallback onEdit;
  final VoidCallback onRemove;

  @override
  Widget build(BuildContext context) => Row(
    children: [
      Expanded(
        child: Padding(
          padding: const EdgeInsets.symmetric(vertical: 8),
          child: Text(text, key: Key('skylab_adv_date_$index'), style: context.textTheme.bodyLarge),
        ),
      ),
      IconButton(
        key: Key('skylab_adv_date_edit_$index'),
        onPressed: onEdit,
        icon: const Icon(Icons.edit_outlined),
        tooltip: context.t.skylab_adv_dates_edit(condition: text),
      ),
      IconButton(
        key: Key('skylab_adv_date_remove_$index'),
        onPressed: onRemove,
        icon: const Icon(Icons.delete_outline),
        tooltip: context.t.skylab_adv_dates_remove(condition: text),
      ),
    ],
  );
}

/// The face the server shows for a person. Many people have no name, and then the face is all there is to go by.
class _PersonAvatar extends StatelessWidget {
  const _PersonAvatar({required this.person});

  final Person person;

  @override
  Widget build(BuildContext context) => CircleAvatar(
    radius: 20,
    backgroundColor: context.colorScheme.surfaceContainerHighest,
    foregroundImage: RemoteImageProvider(url: getFaceThumbnailUrl(person.id, updatedAt: person.updatedAt)),
    // Offline, or the thumbnail is gone: the placeholder underneath stays.
    onForegroundImageError: (_, _) {},
    child: Icon(Icons.person, color: context.colorScheme.onSurfaceVariant),
  );
}
