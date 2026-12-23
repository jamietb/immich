// SL-005 – Search diagnostics: how the last smart search was carried out.
//
// For the owner of a library to look into a search that did not do what they expected, and
// to hand what they see to someone who cannot see the library. See search_diagnostics.dart
// for what is written down and what never is.

import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/presentation/pages/search/paginated_search.provider.dart';
import 'package:immich_mobile/skylab/relevance/ranked_search.service.dart';
import 'package:immich_mobile/skylab/relevance/relevance_labels.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/relevance/search_diagnostics.dart';
import 'package:immich_mobile/widgets/common/immich_toast.dart';

/// Opens the diagnostics of the search screen's last search. [text] is what was searched for,
/// when the caller knows it: it is shown and copied only if the person turns that on.
Future<void> openSearchDiagnostics(BuildContext context, {String? text, bool byPicture = false}) =>
    Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (_) => SearchDiagnosticsPage(text: text, byPicture: byPicture),
      ),
    );

class SearchDiagnosticsPage extends ConsumerStatefulWidget {
  final String? text;
  final bool byPicture;

  const SearchDiagnosticsPage({super.key, this.text, this.byPicture = false});

  @override
  ConsumerState<SearchDiagnosticsPage> createState() => _SearchDiagnosticsPageState();
}

class _SearchDiagnosticsPageState extends ConsumerState<SearchDiagnosticsPage> {
  bool _includeText = false;

  String _number(double? value, [int digits = 4]) => value == null ? '–' : value.toStringAsFixed(digits);

  @override
  Widget build(BuildContext context) {
    final t = context.t;
    final status = ref.watch(paginatedSearchProvider.select((state) => state.skylab));
    final report = status.relevance;
    final environment = ref.watch(skylabDiagnosticsEnvironmentProvider).valueOrNull ?? const DiagnosticsEnvironment();
    final text = widget.text?.trim();
    final hasText = !widget.byPicture && text != null && text.isNotEmpty;

    final Widget body;
    if (report == null) {
      body = Center(
        child: Padding(
          padding: const EdgeInsets.all(32),
          child: Text(
            status.lastStop == null ? t.skylab_diag_none : t.skylab_diag_not_ranked,
            key: const Key('skylab_diag_none'),
            textAlign: TextAlign.center,
            style: context.textTheme.bodyLarge?.copyWith(color: context.colorScheme.onSurfaceVariant),
          ),
        ),
      );
    } else {
      final bulk = report.bulk;
      final settings = report.settings;
      String yesNo(bool? value) =>
          value == null ? t.skylab_diag_unknown : (value ? t.skylab_diag_yes : t.skylab_diag_no);
      String count(int? value) => value == null ? t.skylab_diag_unknown : '$value';
      final adminOnly = environment.isAdmin ? t.skylab_diag_unknown : t.skylab_diag_admin_only;

      body = ListView(
        key: const Key('skylab_diag_list'),
        padding: EdgeInsets.fromLTRB(16, 8, 16, context.padding.bottom + 24),
        children: [
          Text(t.skylab_diag_note, style: context.textTheme.bodyMedium),
          const SizedBox(height: 12),
          FilledButton.icon(
            key: const Key('skylab_diag_copy'),
            onPressed: () => unawaited(_copy(report, environment, hasText && _includeText ? text : null)),
            icon: const Icon(Icons.copy_rounded, size: 18),
            label: Text(t.skylab_diag_copy),
          ),
          if (hasText)
            SwitchListTile(
              key: const Key('skylab_diag_include_text'),
              contentPadding: EdgeInsets.zero,
              title: Text(t.skylab_diag_include_text),
              subtitle: Text(t.skylab_diag_include_text_note),
              value: _includeText,
              onChanged: (value) => setState(() => _includeText = value),
            ),
          _Section(t.skylab_diag_section_app, [
            (t.skylab_diag_app_version, environment.appVersion ?? t.skylab_diag_unknown),
            (t.skylab_diag_server_version, environment.serverVersion ?? t.skylab_diag_unknown),
            (t.skylab_diag_algorithm, '$relevanceAlgorithmVersion'),
            (t.skylab_diag_model, environment.searchModel ?? adminOnly),
            (t.skylab_diag_server_assets, environment.serverAssets == null ? adminOnly : '${environment.serverAssets}'),
            (t.skylab_diag_library_assets, count(report.libraryAssets)),
            (t.skylab_diag_reach, yesNo(report.reachesFarSide)),
            if (report.reachShare != null) (t.skylab_diag_reach_share, _number(report.reachShare, 2)),
          ]),
          _Section(t.skylab_diag_section_setting, [
            if (hasText && _includeText) (t.skylab_diag_text, text),
            if (widget.byPicture) (t.skylab_diag_text, t.skylab_diag_text_picture),
            (t.skylab_diag_setting, describeSetting(context, settings)),
            if (settingHasLimit(settings)) (t.skylab_diag_limit, '${report.limit}'),
            (
              t.skylab_diag_evidence,
              report.evidence == RelevanceEvidence.distance
                  ? t.skylab_diag_evidence_distance
                  : t.skylab_diag_evidence_rank,
            ),
            if (report.rankReason != null && settings.preset != RelevancePreset.bestMatches)
              (t.skylab_diag_stand_in, describeRankReason(context, report.rankReason!)),
          ]),
          _Section(t.skylab_diag_section_measure, [
            (t.skylab_diag_best_distance, _number(report.bestDistance)),
            (t.skylab_diag_best_score, _number(report.bestScore, 2)),
            (t.skylab_diag_centre, _number(bulk?.centre)),
            (t.skylab_diag_spread, _number(bulk?.spread)),
            (t.skylab_diag_required_score, _number(report.requiredScore, 2)),
            (t.skylab_diag_threshold, _number(report.threshold)),
            if (report.rankCap != null) (t.skylab_diag_rank_cap, '${report.rankCap}'),
            (
              t.skylab_diag_sample,
              bulk == null ? t.skylab_diag_none_value : t.skylab_diag_sample_value(count: bulk.sampleSize),
            ),
            if (bulk != null)
              (
                t.skylab_diag_sample_points,
                [
                  for (final point in bulk.points) '${point.share.toStringAsFixed(2)} → ${_number(point.distance)}',
                ].join('\n'),
              ),
            (t.skylab_diag_lopsided, _number(bulk?.lopsidedness, 2)),
            (
              t.skylab_diag_set_aside,
              bulk == null || bulk.setAside == 0
                  ? t.skylab_diag_none_value
                  : t.skylab_diag_set_aside_value(share: bulk.setAside > 0.25 ? '1/3' : '1/5'),
            ),
          ]),
          _Section(t.skylab_diag_section_outcome, [
            (t.skylab_diag_early_exit, yesNo(report.bestMatchTooWeak && report.scanned == 0)),
            (t.skylab_diag_scanned, '${report.scanned}'),
            (t.skylab_diag_outside, '${report.outsideLibraries}'),
            (t.skylab_diag_taken_out, '${report.takenOut}'),
            (t.skylab_diag_conditions, '${report.failedConditions}'),
            (t.skylab_diag_candidates, '${report.candidates}'),
            (t.skylab_diag_qualified, '${report.qualified}'),
            (t.skylab_diag_weaker, '${report.weaker}'),
            (t.skylab_diag_stop, describeRankedStop(context, report.stop)),
          ]),
          _Section(t.skylab_diag_section_cost, [
            (t.skylab_diag_requests, '${report.requests}'),
            (t.skylab_diag_elapsed, t.skylab_diag_elapsed_value(ms: report.elapsed.inMilliseconds)),
          ]),
          if (report.warnings.isNotEmpty)
            _Section(t.skylab_diag_section_warnings, [
              for (final warning in report.warnings) ('', describeWarning(context, warning)),
            ]),
        ],
      );
    }

    return Scaffold(
      appBar: AppBar(title: Text(t.skylab_diag_title)),
      body: SafeArea(bottom: false, child: body),
    );
  }

  Future<void> _copy(RelevanceReport report, DiagnosticsEnvironment environment, String? text) async {
    await Clipboard.setData(
      ClipboardData(
        text: diagnosticsText(report, environment: environment, text: text, byPicture: widget.byPicture),
      ),
    );
    if (mounted) {
      ImmichToast.show(context: context, msg: context.t.skylab_diag_copied, toastType: ToastType.success);
    }
  }
}

/// A heading and its rows: what something is called, and what it is.
class _Section extends StatelessWidget {
  final String title;
  final List<(String, String)> rows;

  const _Section(this.title, this.rows);

  @override
  Widget build(BuildContext context) {
    final muted = context.textTheme.bodyMedium?.copyWith(color: context.colorScheme.onSurfaceVariant);
    return Padding(
      padding: const EdgeInsets.only(top: 20),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(title, style: context.textTheme.titleSmall?.copyWith(color: context.colorScheme.primary)),
          const SizedBox(height: 4),
          for (final (label, value) in rows)
            Padding(
              padding: const EdgeInsets.symmetric(vertical: 4),
              child: label.isEmpty
                  ? Text(value, style: context.textTheme.bodyMedium)
                  // A screen reader says the pair as one thing.
                  : MergeSemantics(
                      child: Row(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Expanded(flex: 5, child: Text(label, style: muted)),
                          const SizedBox(width: 12),
                          Expanded(
                            flex: 4,
                            child: Text(value, textAlign: TextAlign.end, style: context.textTheme.bodyMedium),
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
