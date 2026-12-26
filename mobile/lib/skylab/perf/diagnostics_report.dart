// SL-006 – the performance diagnostics: what is gathered, and how it is written out.
//
// For the owner of a library to see what the app does on their device, and to hand it to
// someone who can see neither the device nor the library. Everything here is a number, a
// duration, a device model or a word of the code: no server address, no account, no file,
// album or person name, no asset ID, no text of an error message. A row has a label of the
// app's own and a value made of numbers; nothing a library holds is ever a value.

import 'dart:io';

import 'package:drift/drift.dart';
import 'package:flutter/painting.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/providers/infrastructure/db.provider.dart';
import 'package:immich_mobile/providers/sync_status.provider.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/collections/smart_collections.provider.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.provider.dart';
import 'package:immich_mobile/skylab/perf/perf_log.dart';
import 'package:immich_mobile/skylab/perf/perf_monitor.dart';
import 'package:immich_mobile/skylab/perf/perf_switches.dart';
import 'package:immich_mobile/skylab/perf/performance.provider.dart';
import 'package:immich_mobile/skylab/perf/performance_settings.dart';
import 'package:immich_mobile/skylab/perf/sync_manager.dart';
import 'package:immich_mobile/skylab/perf/system_channel.dart';
import 'package:package_info_plus/package_info_plus.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

class DiagnosticsSection {
  const DiagnosticsSection(this.title, this.rows);

  final String title;

  /// Label and value. An empty label is a line of its own.
  final List<(String, String)> rows;
}

/// What the device's copy of the library holds, in numbers.
class LibraryCounts {
  const LibraryCounts({
    this.databaseMb,
    this.assets,
    this.own,
    this.partnerSizes = const [],
    this.others,
    this.local,
    this.albums,
    this.people,
    this.faces,
    this.textLines,
    this.days,
  });

  final int? databaseMb;
  final int? assets;
  final int? own;

  /// Assets of each partner library, largest first. No names.
  final List<int> partnerSizes;
  final int? others;
  final int? local;
  final int? albums;
  final int? people;
  final int? faces;
  final int? textLines;
  final int? days;
}

/// Counts what the database holds. Each number is read on its own: one that cannot be read
/// is left out and the rest still come.
Future<LibraryCounts> countLibrary(GeneratedDatabase db, {required String? userId}) async {
  Future<int?> one(String sql, [List<Variable> variables = const []]) async {
    try {
      return (await db.customSelect(sql, variables: variables).getSingle()).read<int>('n');
    } on Object {
      return null;
    }
  }

  int? megabytes;
  try {
    final folder = (await getApplicationDocumentsDirectory()).path;
    var bytes = 0;
    for (final suffix in const ['', '-wal']) {
      final file = File(p.join(folder, 'immich.sqlite$suffix'));
      if (file.existsSync()) {
        bytes += file.lengthSync();
      }
    }
    megabytes = bytes ~/ (1024 * 1024);
  } on Object {
    megabytes = null;
  }

  var partnerSizes = <int>[];
  int? others;
  if (userId != null) {
    try {
      final rows = await db
          .customSelect(
            'SELECT COUNT(*) AS n, EXISTS (SELECT 1 FROM partner_entity pe WHERE pe.shared_by_id = rae.owner_id '
            'AND pe.shared_with_id = ?1) AS partner FROM remote_asset_entity rae WHERE rae.owner_id <> ?1 '
            'GROUP BY rae.owner_id ORDER BY n DESC',
            variables: [Variable<String>(userId)],
          )
          .get();
      partnerSizes = [
        for (final row in rows)
          if (row.read<bool>('partner')) row.read<int>('n'),
      ];
      others = rows.where((row) => !row.read<bool>('partner')).fold<int>(0, (sum, row) => sum + row.read<int>('n'));
    } on Object {
      partnerSizes = [];
    }
  }

  return LibraryCounts(
    databaseMb: megabytes,
    assets: await one('SELECT COUNT(*) AS n FROM remote_asset_entity'),
    own: userId == null
        ? null
        : await one('SELECT COUNT(*) AS n FROM remote_asset_entity WHERE owner_id = ?1', [Variable<String>(userId)]),
    partnerSizes: partnerSizes,
    others: others,
    local: await one('SELECT COUNT(*) AS n FROM local_asset_entity'),
    albums: await one('SELECT COUNT(*) AS n FROM remote_album_entity'),
    people: await one('SELECT COUNT(*) AS n FROM person_entity'),
    faces: await one('SELECT COUNT(*) AS n FROM asset_face_entity'),
    textLines: await one('SELECT COUNT(*) AS n FROM asset_ocr_entity'),
    days: await one(
      'SELECT COUNT(*) AS n FROM (SELECT DISTINCT group_date FROM remote_asset_entity '
      'WHERE deleted_at IS NULL AND visibility = 0)',
    ),
  );
}

/// A duration the way a person says it: "42 s", "3 min", "5 h", "2 d".
String describeDuration(Translations t, Duration duration) {
  final seconds = duration.inSeconds.abs();
  if (seconds < 120) {
    return t.skylab_perf_seconds(count: seconds);
  }
  if (seconds < 2 * 3600) {
    return t.skylab_perf_minutes(count: seconds ~/ 60);
  }
  if (seconds < 2 * 86400) {
    return t.skylab_perf_hours(count: seconds ~/ 3600);
  }
  return t.skylab_perf_days(count: seconds ~/ 86400);
}

String _seconds(int milliseconds) => (milliseconds / 1000).toStringAsFixed(1);

/// The names of the code that have a wording of their own on the page.
String _timingLabel(Translations t, String name) => switch (name) {
  'timeline.buckets' => t.skylab_perf_q_timeline_buckets,
  'timeline.buckets.remote' => t.skylab_perf_q_timeline_buckets_remote,
  'timeline.page' => t.skylab_perf_q_timeline_page,
  'timeline.page.other' => t.skylab_perf_q_timeline_page_other,
  'sync.remote' => t.skylab_perf_q_sync_remote,
  'sync.local' => t.skylab_perf_q_sync_local,
  'sync.hashing' => t.skylab_perf_q_sync_hashing,
  'sync.cloud_ids' => t.skylab_perf_q_sync_cloud_ids,
  'db.timeline_index' => t.skylab_perf_q_timeline_index,
  _ => name,
};

/// Reads everything the diagnostics page shows. Nothing here asks the server for anything.
Future<List<DiagnosticsSection>> gatherDiagnostics(WidgetRef ref, Translations t, {DateTime? now}) async {
  final moment = now ?? DateTime.now();
  final log = PerfLog.instance;
  final monitor = PerfMonitor.instance;
  final system = SkylabSystemChannel.instance;
  final unknown = t.skylab_perf_diag_unknown;
  String yesNo(bool? value) => value == null ? unknown : (value ? t.skylab_perf_diag_yes : t.skylab_perf_diag_no);
  String onOff(bool value) => value ? t.skylab_perf_diag_on : t.skylab_perf_diag_off;
  String megabytes(num? value) => value == null ? unknown : t.skylab_perf_megabytes(count: value.round());
  String number(int? value) => value == null ? unknown : '$value';

  String? app;
  try {
    final info = await PackageInfo.fromPlatform();
    app = '${info.version} (${info.buildNumber})';
  } on Object {
    app = null;
  }
  final device = monitor.device ?? await system.device();
  final storage = await system.storage();
  final memory = await monitor.sampleMemory() ?? monitor.memory.value;
  final images = await system.images();
  final settings = ref.read(skylabPerformanceSettingsProvider);
  final budget = monitor.budget.value;
  final health = ref.read(skylabSyncHealthProvider);
  final upstream = ref.read(syncStatusProvider);
  final counts = await countLibrary(ref.read(driftProvider), userId: ref.read(currentUserProvider)?.id);
  final cache = PaintingBinding.instance.imageCache;

  final sections = <DiagnosticsSection>[];

  // --- Device and app ---------------------------------------------------------------------
  final thermal = device?['thermal'];
  sections.add(
    DiagnosticsSection(t.skylab_perf_sec_device, [
      (t.skylab_perf_d_model, '${device?['model'] ?? unknown}'),
      (t.skylab_perf_d_system, '${device?['system'] ?? unknown}'),
      (t.skylab_perf_d_app, app ?? unknown),
      (t.skylab_perf_d_uptime, describeDuration(t, Duration(milliseconds: log.uptimeMs))),
      (t.skylab_perf_d_installed, megabytes(device?['memoryMb'] as int?)),
      (t.skylab_perf_d_storage, megabytes(storage?['freeMb'] as int?)),
      (t.skylab_perf_d_power, yesNo(device?['lowPower'] as bool?)),
      (
        t.skylab_perf_d_thermal,
        switch (thermal) {
          0 => t.skylab_perf_d_thermal_0,
          1 => t.skylab_perf_d_thermal_1,
          2 => t.skylab_perf_d_thermal_2,
          3 => t.skylab_perf_d_thermal_3,
          _ => unknown,
        },
      ),
    ]),
  );

  // --- Memory -----------------------------------------------------------------------------
  final warnings = memory?.warnings ?? 0;
  final lastWarning = memory?.lastWarningSecondsAgo;
  sections.add(
    DiagnosticsSection(t.skylab_perf_sec_memory, [
      (t.skylab_perf_m_footprint, megabytes(memory?.footprintMb)),
      (t.skylab_perf_m_peak, megabytes(memory?.peakMb)),
      (t.skylab_perf_m_limit, megabytes(memory?.limitMb)),
      (t.skylab_perf_m_available, megabytes(memory == null || memory.availableMb == 0 ? null : memory.availableMb)),
      (
        t.skylab_perf_m_warnings,
        warnings > 0 && lastWarning != null
            ? t.skylab_perf_m_warnings_value(
                count: warnings,
                time: describeDuration(t, Duration(seconds: lastWarning)),
              )
            : '$warnings',
      ),
      (
        t.skylab_perf_m_images,
        t.skylab_perf_m_images_value(
          megabytes: cache.currentSizeBytes ~/ (1024 * 1024),
          limit: cache.maximumSizeBytes ~/ (1024 * 1024),
          live: cache.liveImageCount,
        ),
      ),
    ]),
  );

  // --- The session before ---------------------------------------------------------------------
  final previous = monitor.previous;
  if (previous != null) {
    sections.add(
      DiagnosticsSection(t.skylab_perf_sec_previous, [
        (t.skylab_perf_p_ended, previous.endedInFront ? t.skylab_perf_p_ended_front : t.skylab_perf_p_ended_back),
        (t.skylab_perf_p_ran, describeDuration(t, Duration(seconds: previous.uptimeSeconds))),
        (
          t.skylab_perf_p_memory,
          previous.footprintMb == null
              ? unknown
              : t.skylab_perf_p_memory_value(
                  footprint: previous.footprintMb!,
                  peak: previous.peakMb ?? previous.footprintMb!,
                  warnings: previous.memoryWarnings,
                ),
        ),
        (t.skylab_perf_p_sync, yesNo(previous.syncRunning)),
        (
          t.skylab_perf_p_stalls,
          t.skylab_perf_p_stalls_value(count: previous.stalls, seconds: previous.stalledSeconds),
        ),
      ]),
    );
  }

  // --- The start --------------------------------------------------------------------------
  String after(String mark) {
    final at = log.marks[mark];
    return at == null ? unknown : t.skylab_perf_b_after_start(time: '${_seconds(at)} s');
  }

  sections.add(
    DiagnosticsSection(t.skylab_perf_sec_start, [
      (t.skylab_perf_b_launch, monitor.launchToDartMs == null ? unknown : '${_seconds(monitor.launchToDartMs!)} s'),
      (t.skylab_perf_b_first_frame, after('app.first_frame')),
      (t.skylab_perf_b_timeline, after('timeline.buckets')),
      (t.skylab_perf_b_page, after('timeline.page')),
      (t.skylab_perf_b_thumbnail, after('thumbnail.first')),
    ]),
  );

  // --- The library on the device ------------------------------------------------------------
  sections.add(
    DiagnosticsSection(t.skylab_perf_sec_library, [
      (t.skylab_perf_l_database, megabytes(counts.databaseMb)),
      (t.skylab_perf_l_assets, number(counts.assets)),
      (t.skylab_perf_l_own, number(counts.own)),
      (t.skylab_perf_l_partners, '${counts.partnerSizes.length}'),
      if (counts.partnerSizes.isNotEmpty) (t.skylab_perf_l_partner_sizes, counts.partnerSizes.join(', ')),
      (t.skylab_perf_l_others, number(counts.others)),
      (t.skylab_perf_l_days, number(counts.days)),
      (t.skylab_perf_l_local, number(counts.local)),
      (t.skylab_perf_l_albums, number(counts.albums)),
      (t.skylab_perf_l_people, '${number(counts.people)}, ${number(counts.faces)}'),
      (t.skylab_perf_l_text, number(counts.textLines)),
    ]),
  );

  // --- Synchronisation ----------------------------------------------------------------------
  final skipped = log.counters.entries
      .where((entry) => entry.key.startsWith('browse_only.'))
      .fold<int>(0, (sum, entry) => sum + entry.value);
  sections.add(
    DiagnosticsSection(t.skylab_perf_sec_sync, [
      if (health != null) ...[
        (
          t.skylab_perf_s_state,
          switch (health.phase) {
            SyncPhase.unknown => t.skylab_perf_s_unknown,
            SyncPhase.running => t.skylab_perf_s_running(
              time: describeDuration(t, moment.difference(health.startedAt ?? moment)),
            ),
            SyncPhase.inSync => t.skylab_perf_s_in_sync,
            SyncPhase.failed => t.skylab_perf_s_failed(count: health.failures),
            SyncPhase.paused => t.skylab_perf_s_paused,
          },
        ),
        (
          t.skylab_perf_s_last,
          health.lastSuccess == null
              ? t.skylab_perf_s_never
              : t.skylab_perf_s_last_value(
                  time: describeDuration(t, moment.difference(health.lastSuccess!)),
                  duration: describeDuration(t, health.lastDuration ?? Duration.zero),
                ),
        ),
        if (health.nextRetry != null) (t.skylab_perf_s_next, describeDuration(t, health.nextRetry!.difference(moment))),
        // Since the app started, over every sync.
        (t.skylab_perf_s_changes, '${health.totalChanges}'),
        (t.skylab_perf_s_received, megabytes(health.totalReceivedBytes / (1024 * 1024))),
        (t.skylab_perf_s_cut, '${health.totalRequestsEndedEarly}'),
        (t.skylab_perf_s_waiting, megabytes(health.mostWaitingBytes / (1024 * 1024))),
        (t.skylab_perf_s_stalled, '${health.restartedStalled}'),
      ],
      (
        t.skylab_perf_s_device,
        settings.browseOnly
            ? t.skylab_perf_s_device_skipped(count: skipped)
            : '${upstream.localSyncStatus.name}, ${upstream.hashJobStatus.name}, ${upstream.cloudIdSyncStatus.name}',
      ),
    ]),
  );

  // --- Thumbnails -----------------------------------------------------------------------------
  final hits = images?['hits'] as int? ?? 0;
  final misses = images?['misses'] as int? ?? 0;
  sections.add(
    DiagnosticsSection(t.skylab_perf_sec_thumbnails, [
      (t.skylab_perf_t_cache, images == null ? unknown : '$hits'),
      (t.skylab_perf_t_downloaded, images == null ? unknown : '$misses'),
      (t.skylab_perf_t_rate, hits + misses == 0 ? unknown : '${(hits * 100 / (hits + misses)).round()} %'),
      (t.skylab_perf_t_now, images == null ? unknown : '${images['inFlight']}, ${images['waiting']}'),
      (t.skylab_perf_t_peak, images == null ? unknown : '${images['peakInFlight']}, ${images['peakWaiting']}'),
      (
        t.skylab_perf_t_limit,
        images == null
            ? unknown
            : (images['adaptive'] == true
                  ? t.skylab_perf_t_limit_adaptive(count: images['limit'] as int? ?? 0)
                  : '${images['limit']}'),
      ),
      (t.skylab_perf_t_withdrawn, images == null ? unknown : '${images['withdrawn']}'),
      (t.skylab_perf_t_last, images == null ? unknown : '${images['lastFetchMs']} ms'),
      (
        t.skylab_perf_t_disk,
        images?['diskUsageMb'] == null
            ? unknown
            : t.skylab_perf_t_disk_value(used: '${images!['diskUsageMb']}', capacity: '${images['diskCapacityMb']}'),
      ),
    ]),
  );

  // --- Database and timeline ------------------------------------------------------------------
  sections.add(
    DiagnosticsSection(t.skylab_perf_sec_timings, [
      if (log.timings.isEmpty) ('', t.skylab_perf_e_none),
      for (final entry in log.timings.entries)
        (
          _timingLabel(t, entry.key),
          entry.value.slow == 0
              ? t.skylab_perf_q_value(
                  count: entry.value.count,
                  average: entry.value.averageMs.round(),
                  worst: (entry.value.worstMicros / 1000).round(),
                )
              : t.skylab_perf_q_value_slow(
                  count: entry.value.count,
                  average: entry.value.averageMs.round(),
                  worst: (entry.value.worstMicros / 1000).round(),
                  slow: entry.value.slow,
                ),
        ),
    ]),
  );

  // --- The interface ----------------------------------------------------------------------------
  final frames = monitor.frames;
  sections.add(
    DiagnosticsSection(t.skylab_perf_sec_frames, [
      (t.skylab_perf_f_frames, '${frames.frames}'),
      (t.skylab_perf_f_busy, t.skylab_perf_f_busy_value(count: frames.busy, longest: frames.worstBusyMs)),
      (t.skylab_perf_f_timed, '${frames.timed}'),
      (t.skylab_perf_f_slow, '${frames.slow}'),
      (t.skylab_perf_f_very_slow, '${frames.verySlow}'),
      (t.skylab_perf_f_frozen, '${frames.frozen}'),
      (
        t.skylab_perf_f_worst,
        t.skylab_perf_f_worst_value(total: frames.worstMs, build: frames.worstBuildMs, raster: frames.worstRasterMs),
      ),
      (
        t.skylab_perf_f_stalls,
        t.skylab_perf_f_stalls_value(
          count: frames.stalls,
          seconds: _seconds(frames.stalledMs),
          longest: _seconds(frames.worstStallMs),
        ),
      ),
    ]),
  );

  // --- The fork's features ----------------------------------------------------------------------
  final scope = ref.read(skylabGlobalScopeProvider);
  sections.add(
    DiagnosticsSection(t.skylab_perf_sec_features, [
      (t.skylab_perf_x_browse, onOff(settings.browseOnly)),
      (
        t.skylab_perf_x_profile,
        switch (settings.profile) {
          PerformanceProfile.automatic => t.skylab_perf_profile_automatic,
          PerformanceProfile.memoryEfficient => t.skylab_perf_profile_efficient,
          PerformanceProfile.highPerformance => t.skylab_perf_profile_high,
        },
      ),
      (
        t.skylab_perf_x_budget,
        t.skylab_perf_x_budget_value(
          screens: budget.prefetchScreens?.toString() ?? t.skylab_perf_x_budget_by_tiles,
          percent: (budget.thumbnailScale * 100).round(),
        ),
      ),
      (
        t.skylab_perf_x_scope,
        scope.isRestricted ? t.skylab_perf_x_scope_chosen(count: scope.ownerIds.length) : t.skylab_perf_x_scope_all,
      ),
      (t.skylab_perf_x_badges, onOff(ref.read(skylabOwnerBadgesProvider))),
      (t.skylab_perf_x_collections, '${ref.read(smartCollectionsProvider).collections.length}'),
      (
        t.skylab_perf_x_changes,
        [
          PerfSwitches.steadyBuckets,
          PerfSwitches.windowedPages,
          PerfSwitches.bucketDateCache,
          PerfSwitches.imageScheduler,
          PerfSwitches.timelineIndex,
        ].map(onOff).join(', '),
      ),
    ]),
  );

  // --- Errors, by kind ----------------------------------------------------------------------------
  final errors = log.counters.entries.where((entry) => entry.key.startsWith('error.')).toList();
  sections.add(
    DiagnosticsSection(t.skylab_perf_sec_errors, [
      if (errors.isEmpty) ('', t.skylab_perf_e_none),
      for (final entry in errors) (entry.key.substring('error.'.length), '${entry.value}'),
    ]),
  );

  // --- Recent events ------------------------------------------------------------------------------
  final events = log.events;
  sections.add(
    DiagnosticsSection(t.skylab_perf_sec_events, [
      if (events.isEmpty) ('', t.skylab_perf_e_none),
      for (final event in events.reversed.take(80))
        (
          '',
          t.skylab_perf_e_event(
            time: '${_seconds(event.at).padLeft(8)} s',
            name: event.value == null ? event.name : '${event.name} ${event.value}',
          ),
        ),
    ]),
  );

  return sections;
}

/// The sections as text, for the clipboard and for sharing.
String diagnosticsAsText(String title, List<DiagnosticsSection> sections) {
  final out = StringBuffer(title)..writeln();
  for (final section in sections) {
    out
      ..writeln()
      ..writeln(section.title);
    for (final (label, value) in section.rows) {
      out.writeln(label.isEmpty ? '  $value' : '  $label: $value');
    }
  }
  return out.toString();
}
