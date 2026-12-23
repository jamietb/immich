// The relevance engine of release 4.0.1-002, as it was shipped (git tag skylab-v4.0.1-002,
// mobile/lib/skylab/relevance/ranked_search.service.dart), kept here unchanged but for its
// imports so that relevance_quality_test.dart can run it beside the engine of today on the
// same searches. It is not part of the app. Do not fix it: what it gets wrong is the point.
//
// ignore_for_file: type=lint

// SL-005 – relevance before order.
//
// A ranked (smart) search is read here in the server's own order, best match first, and cut
// where its results stop being relevant, before anything else is done with them. Whatever
// order the results are then shown in, it is an order of this set and of nothing more.
//
// Where the cut falls is decided by what the server lets the app know:
//
//   * [RelevanceEvidence.distance]: an Immich v4 server pages a smart search by distance, and
//     its cursors say so. The distances of the query as a whole are measured
//     (bulk_estimate.dart), and an asset qualifies when it lies far enough below their bulk,
//     in spreads of that bulk. How far is the preset. The measure adapts to the model and to
//     the query, and is not a probability of anything.
//   * [RelevanceEvidence.rank]: without distances all there is is the rank. A preset is then a
//     number of best matches, and the results say that this is what it is.
//
// A provider of real scores (a future server that returns them, or one that filters by
// relevance itself) replaces the first of these and nothing else: the rest of the app only
// sees [RankedResult].
//
// See docs/skylab/search-relevance.md.

import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/extensions/asset_extensions.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/relevance/ranked_request.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/relevance/smart_cursor.dart';
import 'package:logging/logging.dart';
import 'package:openapi/api.dart' as api;

import 'bulk_estimate_002.dart';

/// What the cut of a ranked search was decided by.
enum RelevanceEvidence {
  /// Distances, as far as the server's cursors reveal them.
  distance,

  /// The position in the ranking only.
  rank,
}

/// Why a ranked search ended where it did.
enum RankedStop {
  /// The results that follow are not relevant enough for the preset.
  boundary,

  /// As many candidates were looked at as the limit allows. Further ones might qualify.
  limit,

  /// As many results were collected as were asked for now; the ranking goes on.
  enough,

  /// The server's ranking ended.
  exhausted,

  /// So many server results were looked at without filling the limit that the search stopped.
  budget,

  cancelled,
  error,
}

/// How a preset is applied, one way for each kind of evidence. The numbers are in one place
/// on purpose: they are what was measured (docs/skylab/search-relevance.md), not constants of
/// nature.
@immutable
class RelevanceRules {
  /// For each preset, how many spreads below the centre of the bulk of the query's distances
  /// an asset must lie. [RelevancePreset.unrestricted] has none.
  final Map<RelevancePreset, double> scores;

  /// For each preset, how many of the best matches stand in for it when there are no distances.
  final Map<RelevancePreset, int> ranks;

  /// Candidates looked at when the limit is left to the app.
  final int automaticLimit;

  /// Candidates looked at when the person sets no limit of their own.
  final int safetyLimit;

  /// Server results looked at, whatever they belong to and whether or not they pass the
  /// conditions the device checks, before a search gives up filling its limit.
  final int scanBudget;

  const RelevanceRules({
    this.scores = const {
      RelevancePreset.veryStrict: 5.5,
      RelevancePreset.strict: 5.0,
      RelevancePreset.balanced: 4.5,
      RelevancePreset.broad: 3.5,
    },
    this.ranks = const {
      RelevancePreset.veryStrict: 10,
      RelevancePreset.strict: 25,
      RelevancePreset.balanced: 50,
      RelevancePreset.broad: 150,
    },
    this.automaticLimit = 500,
    this.safetyLimit = 5000,
    this.scanBudget = 10000,
  });

  int limitFor(RelevanceSettings settings) => switch (settings.candidateLimit) {
    null => automaticLimit,
    RelevanceSettings.unlimited => safetyLimit,
    final int limit => limit,
  };
}

/// What a screen says about how a ranked search was cut.
@immutable
class RelevanceReport {
  final RelevanceSettings settings;
  final RelevanceEvidence evidence;
  final RankedStop stop;

  /// Server results looked at.
  final int scanned;

  /// Candidates among them: in the chosen libraries and passing every other condition.
  final int candidates;

  /// The limit on candidates that was in force.
  final int limit;
  final bool approximateBoundary;
  final bool bestMatchTooWeak;

  const RelevanceReport({
    required this.settings,
    required this.evidence,
    required this.stop,
    required this.scanned,
    required this.candidates,
    required this.limit,
    this.approximateBoundary = false,
    this.bestMatchTooWeak = false,
  });

  /// The cut is a number of best matches, not a judgement of how well they fit.
  bool get isRankOnly => evidence == RelevanceEvidence.rank && settings.preset != RelevancePreset.unrestricted;

  /// Further candidates were not looked at; some of them might qualify.
  bool get stoppedAtLimit => stop == RankedStop.limit || stop == RankedStop.budget;

  @override
  bool operator ==(Object other) =>
      other is RelevanceReport &&
      other.settings == settings &&
      other.evidence == evidence &&
      other.stop == stop &&
      other.scanned == scanned &&
      other.candidates == candidates &&
      other.limit == limit &&
      other.approximateBoundary == approximateBoundary &&
      other.bestMatchTooWeak == bestMatchTooWeak;

  @override
  int get hashCode =>
      Object.hash(settings, evidence, stop, scanned, candidates, limit, approximateBoundary, bestMatchTooWeak);
}

/// The relevant results of a ranked search, and how they came about.
@immutable
class RankedResult {
  /// The results, best match first.
  final List<RemoteAsset> assets;

  /// The place of each result in the server's ranking (1 is the best match of all).
  final Map<String, int> ranks;

  /// Server results looked at.
  final int scanned;

  /// Of those, the candidates: in the chosen libraries, not taken out by hand, and passing the
  /// conditions only the device can check.
  final int candidates;
  final RankedStop stop;
  final RelevanceEvidence evidence;
  final RelevanceSettings settings;

  /// The limit on candidates that was in force.
  final int limit;

  /// The cut fell inside a page of results and its exact place could not be found; the whole
  /// page was kept rather than part of it dropped.
  final bool approximateBoundary;

  /// The best match itself is not relevant enough for the preset, so there are no results
  /// although the server has matches.
  final bool bestMatchTooWeak;
  final Object? error;

  const RankedResult({
    required this.assets,
    required this.ranks,
    required this.scanned,
    required this.candidates,
    required this.stop,
    required this.evidence,
    required this.settings,
    required this.limit,
    this.approximateBoundary = false,
    this.bestMatchTooWeak = false,
    this.error,
  });

  /// Whether reading further could add results under the same settings.
  bool get canContinue => stop == RankedStop.limit || stop == RankedStop.enough || stop == RankedStop.budget;

  RelevanceReport get report => RelevanceReport(
    settings: settings,
    evidence: evidence,
    stop: stop,
    scanned: scanned,
    candidates: candidates,
    limit: limit,
    approximateBoundary: approximateBoundary,
    bestMatchTooWeak: bestMatchTooWeak,
  );
}

/// Where the distances of one question lie over the whole library: measured once, whatever
/// conditions the searches that ask the question add.
class _Bulk {
  final DateTime measured;
  BulkEstimate? estimate;
  bool tried = false;

  /// The server did not take a cursor made here: it gives no distances to go by.
  bool refused = false;

  _Bulk(this.measured);
}

/// What one ranked search has learnt from the server so far. Asking again with another preset,
/// limit or order starts from this instead of from the server.
class _Session {
  final RankedRequest request;
  final DateTime started;

  /// The server's results in its order, as far as they were read.
  final List<api.AssetResponseDto> items = [];

  /// For every page read: how many results there were up to its end, and the distance there.
  final List<({int count, double? distance})> pageEnds = [];
  String? cursor;
  bool begun = false;
  bool exhausted = false;

  /// The distance of the best match, when the server's cursors give distances.
  double? best;

  /// For a threshold: the first results the server has beyond it.
  final Map<double, List<String>> beyond = {};

  /// The end of the search that is using this session now: one at a time.
  Future<void> busy = Future.value();

  _Session(this.request, this.started);

  /// The distance at the end of the page that holds the result at [index], if known.
  double? endDistanceAt(int index) {
    for (final end in pageEnds) {
      if (index < end.count) {
        return end.distance;
      }
    }
    return null;
  }

  /// Whether [index] is the last result of a page.
  bool endsPage(int index) => pageEnds.any((end) => end.count == index + 1);
}

class RankedSearchService {
  /// How long what was read for a search may answer the same search again.
  static const sessionLifetime = Duration(minutes: 3);

  final RankedPageFetcher _fetch;
  final RelevanceRules rules;
  final DateTime Function() _now;
  final _log = Logger('RankedSearchService');
  final Map<String, _Session> _sessions = {};
  final Map<String, _Bulk> _bulks = {};

  RankedSearchService(this._fetch, {this.rules = const RelevanceRules(), DateTime Function()? now})
    : _now = now ?? DateTime.now;

  /// Forgets what was read, for one account or for all: after a refresh, a sign-out, or when
  /// what a person may see has changed.
  void forget([String? account]) {
    _sessions.removeWhere((key, _) => account == null || key.startsWith('$account\n'));
    _bulks.removeWhere((key, _) => account == null || key.startsWith('$account\n'));
  }

  _Session _session(String account, RankedRequest request) {
    final now = _now();
    _sessions.removeWhere((_, session) => now.difference(session.started) > sessionLifetime);
    while (_sessions.length >= 6) {
      _sessions.remove(_sessions.keys.first);
    }
    return _sessions.putIfAbsent('$account\n${request.key}', () => _Session(request, now));
  }

  /// The relevant results of [request] for [account] (server and user: results are never
  /// shared between two).
  ///
  /// [owners] and [check] decide which of the server's results are candidates at all, as in
  /// [ScopedSearchService]; [excluded] are assets taken out by hand. With [take] the search
  /// returns once that many results are there and can be continued ([RankedStop.enough]):
  /// that is for showing an unrestricted ranking a screenful at a time. [limit] replaces the
  /// candidate limit of [settings] for this call. [fresh] starts from the server again.
  Future<RankedResult> run({
    required String account,
    required RankedRequest request,
    required RelevanceSettings settings,
    required OwnerFilter owners,
    CandidateCheck? check,
    Set<String> excluded = const {},
    int? take,
    int? limit,
    bool fresh = false,
    bool Function()? isCancelled,
    Future<void>? abort,
  }) {
    if (fresh) {
      _sessions.remove('$account\n${request.key}');
      _bulks.remove('$account\n${request.ofWholeLibrary.key}');
    }
    final session = _session(account, request);
    final now = _now();
    _bulks.removeWhere((_, bulk) => now.difference(bulk.measured) > sessionLifetime);
    final bulk = _bulks.putIfAbsent('$account\n${request.ofWholeLibrary.key}', () => _Bulk(now));
    // Two searches for the same thing take turns: the second finds what the first has read.
    final turn = Completer<void>();
    final before = session.busy;
    session.busy = turn.future;
    return before
        .then(
          (_) => _run(
            session,
            bulk,
            settings: settings,
            owners: owners,
            check: check,
            excluded: excluded,
            take: take,
            limit: limit,
            isCancelled: isCancelled,
            abort: abort,
          ),
        )
        .whenComplete(turn.complete);
  }

  Future<RankedResult> _run(
    _Session session,
    _Bulk library, {
    required RelevanceSettings settings,
    required OwnerFilter owners,
    CandidateCheck? check,
    Set<String> excluded = const {},
    int? take,
    int? limit,
    bool Function()? isCancelled,
    Future<void>? abort,
  }) async {
    // A limit given with the call is "look at more than the settings say", asked for by hand.
    final raisedLimit = limit;
    return _search(
      session,
      library,
      settings: settings,
      owners: owners,
      check: check,
      excluded: excluded,
      take: take,
      limit: (raisedLimit ?? rules.limitFor(settings)).clamp(1, rules.safetyLimit),
      isCancelled: isCancelled,
      abort: abort,
    );
  }

  Future<RankedResult> _search(
    _Session session,
    _Bulk library, {
    required RelevanceSettings settings,
    required OwnerFilter owners,
    required int limit,
    CandidateCheck? check,
    Set<String> excluded = const {},
    int? take,
    bool Function()? isCancelled,
    Future<void>? abort,
  }) async {
    final preset = settings.preset;

    final assets = <RemoteAsset>[];
    final ranks = <String, int>{};
    var scanned = 0;
    var candidates = 0;
    var evidence = RelevanceEvidence.rank;
    var approximate = false;

    RankedResult result(RankedStop stop, {Object? error, bool bestMatchTooWeak = false}) => RankedResult(
      assets: assets,
      ranks: ranks,
      scanned: scanned,
      candidates: candidates,
      stop: stop,
      evidence: evidence,
      settings: settings,
      limit: limit,
      approximateBoundary: approximate,
      bestMatchTooWeak: bestMatchTooWeak,
      error: error,
    );
    bool cancelled() => isCancelled?.call() ?? false;

    try {
      if (!session.begun) {
        // The best match alone: its cursor says how far away the best is, if cursors say that.
        await _readPage(session, 1, abort);
        session.begun = true;
        session.best = session.pageEnds.first.distance;
      }
      if (cancelled()) {
        return result(RankedStop.cancelled);
      }

      // Where the results end.
      double? threshold;
      int? rankCap;
      List<String> beyond = const [];
      if (preset != RelevancePreset.unrestricted) {
        final best = session.best;
        if (best != null && !library.refused) {
          if (!library.tried) {
            library.tried = true;
            library.estimate = await _bulkOf(session, library, abort);
          }
          final bulk = library.estimate;
          if (bulk != null) {
            evidence = RelevanceEvidence.distance;
            threshold = bulk.distanceAt(rules.scores[preset]!);
            if (best > threshold) {
              return result(RankedStop.boundary, bestMatchTooWeak: true);
            }
            beyond = session.beyond[threshold] ??= await _firstBeyond(session, threshold, abort);
          }
        }
        if (threshold == null) {
          rankCap = rules.ranks[preset];
        }
      } else if (session.best != null && !library.refused) {
        evidence = RelevanceEvidence.distance;
      }
      if (cancelled()) {
        return result(RankedStop.cancelled);
      }

      // Walk the ranking, reading pages as they are needed.
      var index = 0;
      while (true) {
        if (index >= session.items.length) {
          if (session.exhausted) {
            return result(RankedStop.exhausted);
          }
          if (scanned >= rules.scanBudget) {
            return result(RankedStop.budget);
          }
          await _readPage(session, _pageSize(session.items.length), abort);
          if (cancelled()) {
            return result(RankedStop.cancelled);
          }
          continue;
        }

        // One page at a time, so that the device checks a batch of candidates at once.
        var end = index + 1;
        while (end < session.items.length && !session.endsPage(end - 1)) {
          end++;
        }
        final page = session.items.sublist(index, end);
        final inScope = [
          for (final item in page)
            if (owners.accepts(item.ownerId) && !excluded.contains(item.id)) item.id,
        ];
        final confirmed = check == null || inScope.isEmpty ? inScope.toSet() : await check(inScope);
        if (cancelled()) {
          return result(RankedStop.cancelled);
        }
        final pageEnd = session.endDistanceAt(index);
        // A page that ends at or before the threshold qualifies as a whole. One that ends
        // beyond it holds the cut: the first result the server has beyond the threshold.
        final holdsCut = threshold != null && (pageEnd == null || pageEnd > threshold);

        for (var i = index; i < end; i++) {
          final item = session.items[i];
          if (holdsCut && beyond.contains(item.id)) {
            // With nothing before the cut, the best there is to find is weaker than the setting asks.
            return result(RankedStop.boundary, bestMatchTooWeak: candidates == 0);
          }
          scanned = i + 1;
          if (!confirmed.contains(item.id)) {
            continue;
          }
          if (rankCap != null && candidates >= rankCap) {
            return result(RankedStop.boundary);
          }
          if (candidates >= limit) {
            return result(RankedStop.limit);
          }
          candidates++;
          assets.add(item.toDto());
          ranks[item.id] = i + 1;
          if (take != null && assets.length >= take && (i + 1 < session.items.length || !session.exhausted)) {
            return result(RankedStop.enough);
          }
        }
        if (holdsCut && pageEnd != null) {
          // The page ended beyond the threshold and the cut was not found in it (a result at
          // exactly the distance of a page end is one the server's paging leaves out). The
          // page is kept whole rather than cut at a guess.
          approximate = beyond.isNotEmpty;
          return result(RankedStop.boundary, bestMatchTooWeak: candidates == 0);
        }
        index = end;
      }
    } on Object catch (error, stack) {
      if (cancelled()) {
        return result(RankedStop.cancelled);
      }
      _log.severe('A ranked search failed', error, stack);
      return result(RankedStop.error, error: error);
    }
  }

  /// Pages grow as a search goes deeper: the first results arrive quickly, a long ranking
  /// needs few requests.
  int _pageSize(int read) => read < 50
      ? 50 - read
      : read < 200
      ? 50
      : read < 1000
      ? 200
      : 500;

  Future<void> _readPage(_Session session, int size, Future<void>? abort) async {
    final page = await _fetch(session.request, size: size, cursor: session.cursor, abort: abort);
    session.items.addAll(page.items);
    session.cursor = page.nextCursor;
    session.exhausted = page.nextCursor == null || page.items.isEmpty;
    session.pageEnds.add((
      count: session.items.length,
      distance: session.exhausted ? null : smartCursorDistance(page.nextCursor),
    ));
  }

  /// Where the distances of the session's question lie over the whole library.
  Future<BulkEstimate?> _bulkOf(_Session session, _Bulk library, Future<void>? abort) async {
    final everything = session.request.ofWholeLibrary;
    try {
      // The best match of the whole library is where the measuring starts from.
      final double? best;
      if (everything.assetId != null) {
        // For a search by picture the nearest thing in the library is the picture itself, at no
        // distance at all. Its nearest neighbour is the best match.
        final first = await _fetch(everything, size: 2, abort: abort);
        best = smartCursorDistance(first.nextCursor);
      } else if (everything.key == session.request.key) {
        best = session.best;
      } else {
        final first = await _fetch(everything, size: 1, abort: abort);
        best = smartCursorDistance(first.nextCursor);
      }
      if (best == null) {
        return null;
      }
      return await estimateBulk((after, count) async {
        final page = await _fetch(everything, size: count, cursor: smartCursorAfter(after), abort: abort);
        return (after: after, end: smartCursorDistance(page.nextCursor), count: page.items.length);
      }, best: best);
    } on api.ApiException catch (error) {
      // A server that does not take a distance for a cursor: there are no distances to go by.
      _log.warning('The server refused a distance cursor (${error.code}); relevance falls back to rank');
      library.refused = true;
      return null;
    }
  }

  /// The first results the server has beyond [threshold], in its order.
  Future<List<String>> _firstBeyond(_Session session, double threshold, Future<void>? abort) async {
    final page = await _fetch(session.request, size: 5, cursor: smartCursorAfter(threshold), abort: abort);
    return [for (final item in page.items) item.id];
  }
}
