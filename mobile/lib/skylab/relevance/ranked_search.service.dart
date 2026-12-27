// SL-005 – relevance before order.
//
// A ranked (smart) search is read here in the server's own order, best match first, and cut
// where its results stop being relevant, before anything else is done with them. Whatever
// order the results are then shown in, it is an order of this set and of nothing more.
//
// Where the cut falls is decided by what there is to go by:
//
//   * [RelevanceEvidence.distance]: an Immich v4 server pages a smart search by distance, and
//     its cursors say so. Where the distances of the query lie is measured on an even sample
//     of the library (bulk_estimate.dart), and an asset qualifies when it lies far enough
//     below their bulk, in spreads of that bulk. How far is the strictness. The measure adapts
//     to the model and to the query, and is not a probability of anything.
//   * [RelevanceEvidence.rank]: a number of best matches. Either because that is what was
//     asked for ([RelevancePreset.bestMatches]), or because there are no distances to go by,
//     and then the results say that this is what they are, and why ([RankReason]).
//
// Nothing here ever puts a result into an empty answer to make it look less empty. What lies
// just beyond the cut is handed back apart ([RankedResult.weaker]), for a person to look at.
//
// A provider of real scores (a future server that returns them, or one that filters by
// relevance itself) replaces the first of these and nothing else: the rest of the app only
// sees [RankedResult].
//
// See docs/skylab/search-relevance.md.

import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/extensions/asset_extensions.dart';
import 'package:immich_mobile/skylab/partner_search/library_scope.model.dart';
import 'package:immich_mobile/skylab/partner_search/scoped_search.service.dart';
import 'package:immich_mobile/skylab/relevance/bulk_estimate.dart';
import 'package:immich_mobile/skylab/relevance/ranked_request.dart';
import 'package:immich_mobile/skylab/relevance/relevance_settings.dart';
import 'package:immich_mobile/skylab/relevance/smart_cursor.dart';
import 'package:logging/logging.dart';
import 'package:openapi/api.dart' as api;

/// Which way of deciding relevance a result was made with. Goes into the diagnostics, so that
/// numbers of different releases are not compared with each other.
///
/// 1: release 4.0.1-002 (the density of the whole ranking, a bell fitted to it).
/// 2: release 4.0.1-003 (an even sample of the library, its far side).
const relevanceAlgorithmVersion = 2;

/// What the cut of a ranked search was decided by.
enum RelevanceEvidence {
  /// Distances, as far as the server's cursors reveal them.
  distance,

  /// The position in the ranking only.
  rank,
}

/// Why a search was cut at a number of best matches.
enum RankReason {
  /// That is what was asked for.
  chosen,

  /// The server's cursors are not distances: another server than the one this was written for.
  noDistances,

  /// The app's database has not read the library yet, so there was nothing to sample.
  noSample,

  /// The library is too small to say what "unrelated" looks like in it.
  tooFewAssets,

  /// The server did not take the request that measures the library.
  refused,

  /// The server ranked only a part of the sample it was given.
  incomplete,

  /// The distances of the library showed no spread to measure in.
  noBulk,
}

/// Why a ranked search ended where it did.
enum RankedStop {
  /// The results that follow are not relevant enough for the setting, or the number of best
  /// matches that was asked for is reached.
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

/// Something about a search that a person looking into it should know.
enum RelevanceWarning {
  /// The cursor of the first page could not be read as a distance.
  cursorUnreadable,

  /// The server did not take the request that names the first results beyond the end; the
  /// end was found by reading in ever smaller pages instead.
  cutRefused,

  /// The library is lopsided for this search: a good part of it was taken to fit and left
  /// out before the bulk was measured.
  lopsidedLibrary,

  /// The far side of the library's distances was not believed; the near side was used.
  farSideIgnored,

  /// The server answered for fewer sampled assets than the app's database named.
  sampleShort,

  /// The server could not say how many of the sampled assets it has.
  countUnavailable,

  /// What lies beyond the results could not be read.
  weakerUnavailable,

  /// The server's ranking does not reach the far side of the library: its search index
  /// looks at the part nearest to a search only (Immich builds it that way from 128,000
  /// assets on). Results come from that part, and a match outside it is not found.
  partialRanking,
}

/// How a setting is applied, one way for each kind of evidence. The numbers are in one place
/// on purpose: they are what was measured (docs/skylab/search-relevance.md), not constants of
/// nature.
@immutable
class RelevanceRules {
  /// The score (spreads below the centre of the bulk) an asset needs at the loosest position
  /// of the strictness scale, and what each further position adds.
  ///
  /// Broad (4) is 2.75, Balanced (7) 3.5, Strict (10) 4.25, Very strict (13) 5.0. Chosen on
  /// everyday photographs with two models, between which one scale has to hold: the same
  /// score is a little stricter with one and a little looser with the other.
  final double loosestScore;
  final double scorePerLevel;

  /// For each named strictness, how many of the best matches stand in for it when there are
  /// no distances. Positions between and beyond are read off the line through these.
  final Map<int, int> ranks;

  /// Candidates looked at when the limit is left to the app.
  final int automaticLimit;

  /// Candidates looked at when the person sets no limit of their own.
  final int safetyLimit;

  /// Server results looked at, whatever they belong to and whether or not they pass the
  /// conditions the device checks, before a search gives up filling its limit.
  final int scanBudget;

  /// How many of the candidates just beyond the results are handed back apart, at most.
  final int weakerShown;

  final BulkRules bulk;

  const RelevanceRules({
    this.loosestScore = 1.75,
    this.scorePerLevel = 0.25,
    this.ranks = const {4: 150, 7: 50, 10: 25, 13: 10},
    this.automaticLimit = 500,
    this.safetyLimit = 5000,
    this.scanBudget = 10000,
    this.weakerShown = 24,
    this.bulk = const BulkRules(),
  });

  /// The score an asset needs at [level] of the strictness scale.
  double scoreAt(int level) => loosestScore + scorePerLevel * level;

  /// How many best matches stand in for [level] when there are no distances.
  int rankAt(int level) {
    final known = ranks.keys.toList()..sort();
    final below = known.lastWhere((k) => k <= level, orElse: () => known.first);
    final above = known.firstWhere((k) => k >= level, orElse: () => known.last);
    if (below == above) {
      // Beyond the ends: half as many for every three positions stricter, twice for looser.
      final steps = (level - below) / 3;
      return (ranks[below]! * math.pow(0.5, steps)).round().clamp(3, safetyLimit);
    }
    final t = (level - below) / (above - below);
    return (ranks[below]! * math.pow(ranks[above]! / ranks[below]!, t)).round();
  }

  int limitFor(RelevanceSettings settings) => switch (settings.preset) {
    RelevancePreset.bestMatches => settings.best!,
    _ => switch (settings.candidateLimit) {
      null => automaticLimit,
      RelevanceSettings.unlimited => safetyLimit,
      final int limit => limit,
    },
  };
}

/// Everything that is known about how one ranked search was carried out: for the screen that
/// says what happened, and for a person who wants to look into a search that went wrong.
///
/// Holds numbers and reasons only. Nothing in it says what was searched for, on which server,
/// or names an asset.
@immutable
class RelevanceReport {
  final RelevanceSettings settings;
  final RelevanceEvidence evidence;

  /// With [RelevanceEvidence.rank]: why a number of matches. Null with distances and for an
  /// unrestricted search.
  final RankReason? rankReason;
  final RankedStop stop;

  /// Server results looked at.
  final int scanned;

  /// Candidates among them: in the chosen libraries and passing every other condition.
  final int candidates;

  /// The results.
  final int qualified;

  /// The limit on candidates that was in force.
  final int limit;

  /// The best match itself is not relevant enough for the setting: there are no results
  /// although the server has matches.
  final bool bestMatchTooWeak;

  /// Of [scanned]: not in the chosen libraries.
  final int outsideLibraries;

  /// Of [scanned]: taken out of the search by hand.
  final int takenOut;

  /// Of [scanned]: failing a condition that only the device can check.
  final int failedConditions;

  /// Candidates beyond the end of the results that were handed back apart.
  final int weaker;

  /// The distance of the best match of the search as it was asked.
  final double? bestDistance;

  /// Where the distances of the query lie over the whole library.
  final BulkEstimate? bulk;

  /// The score the setting asks for, and the distance that is.
  final double? requiredScore;
  final double? threshold;

  /// How many best matches the search was cut at, when it was cut at a number.
  final int? rankCap;

  /// How many assets a search of the whole library covers on the server, when it could say.
  final int? libraryAssets;

  /// Whether the server's ranking reaches the far side of the library. False on a server
  /// whose search index looks at the nearest part only; null when it was not found out.
  final bool? reachesFarSide;

  /// How densely the server's ranking is filled at the middle of the library's distances,
  /// against what the size of the library says it should be: about 1 when the ranking covers
  /// the library, a small part of that when it covers the nearest part only.
  final double? reachShare;

  /// Requests sent for this answer, and how long it took. A setting changed on a search that
  /// was just read costs few or none.
  final int requests;
  final Duration elapsed;
  final List<RelevanceWarning> warnings;

  const RelevanceReport({
    required this.settings,
    required this.evidence,
    required this.stop,
    required this.scanned,
    required this.candidates,
    required this.limit,
    this.qualified = 0,
    this.rankReason,
    this.bestMatchTooWeak = false,
    this.outsideLibraries = 0,
    this.takenOut = 0,
    this.failedConditions = 0,
    this.weaker = 0,
    this.bestDistance,
    this.bulk,
    this.requiredScore,
    this.threshold,
    this.rankCap,
    this.libraryAssets,
    this.reachesFarSide,
    this.reachShare,
    this.requests = 0,
    this.elapsed = Duration.zero,
    this.warnings = const [],
  });

  /// The cut is a number of best matches although a judgement of fit was asked for.
  bool get isRankOnly => evidence == RelevanceEvidence.rank && settings.preset.judgesFit;

  /// Further candidates were not looked at; some of them might qualify.
  bool get stoppedAtLimit => stop == RankedStop.limit || stop == RankedStop.budget;

  /// The score of the best match, when there are distances.
  double? get bestScore => bulk == null || bestDistance == null ? null : bulk!.scoreOf(bestDistance!);

  @override
  bool operator ==(Object other) =>
      other is RelevanceReport &&
      other.settings == settings &&
      other.evidence == evidence &&
      other.rankReason == rankReason &&
      other.stop == stop &&
      other.scanned == scanned &&
      other.candidates == candidates &&
      other.qualified == qualified &&
      other.limit == limit &&
      other.bestMatchTooWeak == bestMatchTooWeak &&
      other.outsideLibraries == outsideLibraries &&
      other.takenOut == takenOut &&
      other.failedConditions == failedConditions &&
      other.weaker == weaker &&
      other.threshold == threshold &&
      other.rankCap == rankCap;

  @override
  int get hashCode => Object.hash(
    settings,
    evidence,
    rankReason,
    stop,
    scanned,
    candidates,
    qualified,
    limit,
    bestMatchTooWeak,
    outsideLibraries,
    takenOut,
    failedConditions,
    weaker,
    threshold,
    rankCap,
  );
}

/// The relevant results of a ranked search, and how they came about.
@immutable
class RankedResult {
  /// The results, best match first.
  final List<RemoteAsset> assets;

  /// The place of each result in the server's ranking (1 is the best match of all).
  final Map<String, int> ranks;

  /// The candidates that follow the results in the ranking, best first: what a looser
  /// setting would add next. Not results. Empty when the search did not end at a cut.
  final List<RemoteAsset> weaker;

  final RelevanceReport report;
  final Object? error;

  const RankedResult({
    required this.assets,
    required this.ranks,
    required this.report,
    this.weaker = const [],
    this.error,
  });

  RankedStop get stop => report.stop;
  int get scanned => report.scanned;
  int get candidates => report.candidates;
  RelevanceEvidence get evidence => report.evidence;
  RelevanceSettings get settings => report.settings;
  int get limit => report.limit;
  bool get bestMatchTooWeak => report.bestMatchTooWeak;

  /// Whether reading further could add results under the same settings.
  bool get canContinue => stop == RankedStop.limit || stop == RankedStop.enough || stop == RankedStop.budget;
}

/// Where the distances of one question lie over the whole library: measured once, whatever
/// conditions the searches that ask the question add.
class _Bulk {
  final DateTime measured;
  BulkMeasurement? measurement;
  final Set<RelevanceWarning> warnings = {};

  /// The measuring under way, so that two searches for the same thing share it.
  Future<void>? pending;

  _Bulk(this.measured);
}

/// What does not depend on what is searched for: the sample of the library, how much of it
/// the server has, and how the server's search behaves. Found out once for an account.
class _Library {
  final DateTime read;

  /// The sample, as the app's database gave it.
  List<String>? ids;

  /// How many of the sampled assets the server has. Null: not asked, or it could not say.
  int? counted;
  bool countTried = false;

  /// How many assets a search of the whole library covers.
  int? assets;

  /// Whether the server's ranking reaches the far side of the library, and how densely it
  /// is filled at the middle against what the library's size implies.
  bool? reachesFarSide;
  double? reachShare;
  bool reachTried = false;

  /// The server did not take a cursor made here.
  bool cutRefused = false;

  /// The server's cursors are not distances: nothing is to be learnt from a sample either.
  bool noDistances = false;

  _Library(this.read);
}

/// What one ranked search has learnt from the server so far. Asking again with another
/// setting, limit or order starts from this instead of from the server.
class _Session {
  final RankedRequest request;
  final DateTime started;

  /// The server's results in its order, as far as they were read. Each asset once: on Immich
  /// v4 the pages of a smart search are not cut from one ranking, and a result can come twice.
  final List<api.AssetResponseDto> items = [];
  final Set<String> _seen = {};

  void add(Iterable<api.AssetResponseDto> page) => items.addAll(page.where((item) => _seen.add(item.id)));

  /// Takes in the page that follows what was read.
  void take(RankedPage page) {
    add(page.items);
    cursor = page.nextCursor;
    exhausted = page.nextCursor == null || page.items.isEmpty;
    pageEnds.add((
      count: items.length,
      distance: exhausted ? null : smartCursorDistance(page.nextCursor),
      cursor: page.nextCursor,
    ));
  }

  /// Forgets everything from the result at [index] on, as if the pages that brought it had
  /// not been read. [index] must be where a page begins.
  void cutBackTo(int index) {
    for (final item in items.sublist(index)) {
      _seen.remove(item.id);
    }
    items.removeRange(index, items.length);
    pageEnds.removeWhere((end) => end.count > index);
    cursor = pageEnds.isEmpty ? null : pageEnds.last.cursor;
    exhausted = false;
    cuts.removeWhere((_, count) => count > index);
    beyond.clear();
  }

  /// For every page read: how many results there were up to its end, the distance there, and
  /// the server's cursor for what follows.
  final List<({int count, double? distance, String? cursor})> pageEnds = [];

  /// For a threshold whose cut was found by reading in ever smaller pages: how many results
  /// lie at or before it.
  final Map<double, int> cuts = {};
  String? cursor;
  bool begun = false;
  bool exhausted = false;

  /// The distance of the best match, when the server's cursors give distances.
  double? best;

  /// The first page had a cursor that was not a distance.
  bool cursorUnreadable = false;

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

/// What one call of [RankedSearchService.run] spends.
class _Run {
  final Stopwatch clock = Stopwatch()..start();
  final Future<void>? abort;
  final bool Function()? isCancelled;
  int requests = 0;

  _Run(this.abort, this.isCancelled);

  bool get cancelled => isCancelled?.call() ?? false;
}

class RankedSearchService {
  /// How long what was read for a search may answer the same search again.
  static const sessionLifetime = Duration(minutes: 3);

  /// How long what was found out about a library and its server is taken to hold.
  static const libraryLifetime = Duration(minutes: 30);

  /// How far the server's ranking reaches is only asked of a library of this many assets:
  /// in a smaller one a thin middle can be chance.
  static const _reachFromAssets = 1000;

  /// How many of the results beyond a threshold the server is asked to name. The first of
  /// them that the ranking as it was read holds is where the results end. One would do if
  /// two requests always saw the same assets; on a server that looks at a part of a large
  /// library they do not quite.
  static const _beyondNamed = 30;

  /// Results asked for at the middle of the library's distances to see how densely the
  /// server's ranking is filled there, and the share of the expected density below which
  /// the ranking is taken to cover a part of the library only.
  static const _reachProbe = 30;
  static const _reachAtLeast = 0.5;

  final RankedPageFetcher _fetch;
  final RankedCounter? _count;
  final RelevanceRules rules;
  final DateTime Function() _now;
  final _log = Logger('RankedSearchService');
  final Map<String, _Session> _sessions = {};
  final Map<String, _Bulk> _bulks = {};
  final Map<String, _Library> _libraries = {};

  RankedSearchService(this._fetch, {this._count, this.rules = const RelevanceRules(), DateTime Function()? now})
    : _now = now ?? DateTime.now;

  /// Forgets what was read, for one account or for all: after a refresh, a sign-out, or when
  /// what a person may see has changed.
  void forget([String? account]) {
    _sessions.removeWhere((key, _) => account == null || key.startsWith('$account\n'));
    _bulks.removeWhere((key, _) => account == null || key.startsWith('$account\n'));
    _libraries.removeWhere((key, _) => account == null || key.startsWith('$account\n'));
  }

  /// Lets go of the results that were read (the large part of what is kept). What was found
  /// out about a library stays. For a memory warning.
  void releaseResults() => _sessions.clear();

  /// Lets go of results older than [sessionLifetime]. They are kept that long in case the same
  /// search is asked again; they used to stay until the next search, however long that was:
  /// the last six searches' results for as long as the app ran. Whoever owns the service
  /// calls this now and then.
  void releaseExpired() {
    final now = _now();
    _sessions.removeWhere((_, session) => now.difference(session.started) > sessionLifetime);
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
  /// [ScopedSearchService]; [excluded] are assets taken out by hand. [sample] names the assets
  /// the library is measured on; without it a judgement of fit becomes a number of matches.
  /// With [take] the search returns once that many results are there and can be continued
  /// ([RankedStop.enough]): that is for showing an unrestricted ranking a screenful at a
  /// time. [limit] replaces the candidate limit of [settings] for this call. [fresh] starts
  /// from the server again.
  Future<RankedResult> run({
    required String account,
    required RankedRequest request,
    required RelevanceSettings settings,
    required OwnerFilter owners,
    CandidateCheck? check,
    LibrarySampler? sample,
    Set<String> excluded = const {},
    int? take,
    int? limit,
    bool fresh = false,
    bool Function()? isCancelled,
    Future<void>? abort,
  }) {
    final libraryKey = '$account\n${request.isOfArchive ? 'archive' : 'timeline'}';
    if (fresh) {
      _sessions.remove('$account\n${request.key}');
      _bulks.remove('$account\n${request.ofWholeLibrary.key}');
      _libraries.remove(libraryKey);
    }
    final session = _session(account, request);
    final now = _now();
    _bulks.removeWhere((_, bulk) => now.difference(bulk.measured) > sessionLifetime);
    _libraries.removeWhere((_, library) => now.difference(library.read) > libraryLifetime);
    final bulk = _bulks.putIfAbsent('$account\n${request.ofWholeLibrary.key}', () => _Bulk(now));
    final library = _libraries.putIfAbsent(libraryKey, () => _Library(now));
    // Two searches for the same thing take turns: the second finds what the first has read.
    final turn = Completer<void>();
    final before = session.busy;
    session.busy = turn.future;
    return before
        .then(
          (_) => _search(
            session,
            bulk,
            library,
            _Run(abort, isCancelled),
            settings: settings,
            owners: owners,
            check: check,
            sample: sample,
            excluded: excluded,
            take: take,
            // A limit given with the call is "look at more than the settings say", asked for by hand.
            limit: (limit ?? rules.limitFor(settings)).clamp(1, rules.safetyLimit),
          ),
        )
        .whenComplete(turn.complete);
  }

  Future<RankedResult> _search(
    _Session session,
    _Bulk text,
    _Library library,
    _Run run, {
    required RelevanceSettings settings,
    required OwnerFilter owners,
    required int limit,
    CandidateCheck? check,
    LibrarySampler? sample,
    Set<String> excluded = const {},
    int? take,
  }) async {
    final preset = settings.preset;

    final assets = <RemoteAsset>[];
    final ranks = <String, int>{};
    var weaker = const <RemoteAsset>[];
    var scanned = 0;
    var candidates = 0;
    var outsideLibraries = 0;
    var takenOut = 0;
    var failedConditions = 0;
    var evidence = RelevanceEvidence.rank;
    RankReason? rankReason;
    double? threshold;
    double? requiredScore;
    int? rankCap;
    final warnings = <RelevanceWarning>{};

    RankedResult result(RankedStop stop, {Object? error, bool bestMatchTooWeak = false}) => RankedResult(
      assets: assets,
      ranks: ranks,
      weaker: weaker,
      error: error,
      report: RelevanceReport(
        settings: settings,
        evidence: evidence,
        rankReason: rankReason,
        stop: stop,
        scanned: scanned,
        candidates: candidates,
        qualified: assets.length,
        limit: limit,
        bestMatchTooWeak: bestMatchTooWeak,
        outsideLibraries: outsideLibraries,
        takenOut: takenOut,
        failedConditions: failedConditions,
        weaker: weaker.length,
        bestDistance: session.best,
        bulk: text.measurement?.estimate,
        requiredScore: requiredScore,
        threshold: threshold,
        rankCap: rankCap,
        libraryAssets: library.assets,
        reachesFarSide: library.reachesFarSide,
        reachShare: library.reachShare,
        requests: run.requests,
        elapsed: run.clock.elapsed,
        warnings: [
          ...{...warnings, ...text.warnings, if (library.reachesFarSide == false) RelevanceWarning.partialRanking},
        ]..sort((a, b) => a.index.compareTo(b.index)),
      ),
    );

    /// Which of [ids] (already in the chosen libraries and not taken out) pass the conditions
    /// only the device can check.
    Future<Set<String>> confirm(List<String> ids) async =>
        check == null || ids.isEmpty ? ids.toSet() : await check(ids);

    /// The candidates that follow the results, from [start] in the ranking: what is already
    /// read, and one more page at most. They are for looking at, so a failure here costs the
    /// results nothing.
    Future<void> lookBeyond(int start) async {
      final found = <RemoteAsset>[];
      try {
        var index = start;
        var pagesRead = 0;
        while (found.length < rules.weakerShown && !run.cancelled) {
          if (index >= session.items.length) {
            if (session.exhausted || pagesRead >= 1) {
              break;
            }
            await _readPage(session, run, 50);
            pagesRead++;
            continue;
          }
          final end = math.min(session.items.length, index + 100);
          final inScope = [
            for (final item in session.items.sublist(index, end))
              if (owners.accepts(item.ownerId) && !excluded.contains(item.id)) item.id,
          ];
          final confirmed = await confirm(inScope);
          for (var i = index; i < end && found.length < rules.weakerShown; i++) {
            if (confirmed.contains(session.items[i].id)) {
              found.add(session.items[i].toDto());
            }
          }
          index = end;
        }
      } on Object catch (error) {
        _log.warning('What lies beyond the results could not be read: $error');
        warnings.add(RelevanceWarning.weakerUnavailable);
      }
      weaker = found;
    }

    try {
      final level = settings.strictness;
      // Where the distances of the search lie is asked at the same time as its first
      // results: neither waits for the other, and a person waits for one answer less.
      final measuring = level != null && preset != RelevancePreset.bestMatches && !library.noDistances
          ? _bulkOf(session, text, library, run, sample)
          : null;
      // (Awaited below. Should the first requests fail before that, its own failure is not
      // left for nobody to hear.)
      measuring?.ignore();
      if (!session.begun) {
        // The best match alone: its cursor says how far away the best is, if cursors say
        // that. It is asked for apart from the pages of the results, which start from the
        // top: the server's index returns assets a little out of order, and a page that
        // begins after a cursor never brings what should have come before it. A page
        // boundary right after the best match would lose some of the very best.
        final asked = await Future.wait([
          _get(run, session.request, size: 1),
          _get(run, session.request, size: _pageSize(0)),
        ]);
        final best = asked[0];
        final page = asked[1];
        session.begun = true;
        session.best = smartCursorDistance(best.nextCursor);
        session.cursorUnreadable = best.nextCursor != null && session.best == null;
        session.take(page);
      }
      if (session.cursorUnreadable) {
        // Not asked again for the next text: this server's cursors say nothing.
        library.noDistances = true;
        warnings.add(RelevanceWarning.cursorUnreadable);
      }
      final measurement = await measuring;
      if (run.cancelled) {
        return result(RankedStop.cancelled);
      }

      // Where the results end.
      List<String> beyond = const [];
      if (preset == RelevancePreset.bestMatches) {
        rankCap = settings.best;
        rankReason = RankReason.chosen;
      } else if (level != null) {
        if (session.cursorUnreadable || measurement == null) {
          rankReason = RankReason.noDistances;
        } else {
          final bulk = measurement.estimate;
          if (bulk != null) {
            evidence = RelevanceEvidence.distance;
            requiredScore = rules.scoreAt(level);
            threshold = bulk.distanceAt(requiredScore);
            final best = session.best;
            if (best != null && best > threshold) {
              await lookBeyond(0);
              return result(RankedStop.boundary, bestMatchTooWeak: true);
            }
            if (!library.cutRefused) {
              try {
                beyond = session.beyond[threshold] ??= await _firstBeyond(session, run, threshold);
              } on api.ApiException catch (error) {
                // The ranking can still be cut where a page ends beyond the threshold.
                _log.warning('The server refused a distance cursor (${error.code}); the cut is placed by page ends');
                library.cutRefused = true;
              }
            }
            if (library.cutRefused) {
              warnings.add(RelevanceWarning.cutRefused);
            }
          } else {
            rankReason = switch (measurement.problem!) {
              BulkProblem.noSample => RankReason.noSample,
              BulkProblem.tooFewAssets => RankReason.tooFewAssets,
              BulkProblem.refused => RankReason.refused,
              BulkProblem.incomplete => RankReason.incomplete,
              BulkProblem.flat => RankReason.noBulk,
            };
          }
        }
        if (threshold == null) {
          rankCap = rules.rankAt(level);
        }
      } else if (session.best != null) {
        evidence = RelevanceEvidence.distance;
      }
      if (run.cancelled) {
        return result(RankedStop.cancelled);
      }

      // Walk the ranking, reading pages as they are needed.
      var index = 0;
      while (true) {
        if (threshold != null && session.cuts[threshold] == index) {
          // Found before, by reading this stretch in ever smaller pages: the results end here.
          await lookBeyond(index);
          return result(RankedStop.boundary, bestMatchTooWeak: candidates == 0);
        }
        if (index >= session.items.length) {
          if (session.exhausted) {
            return result(RankedStop.exhausted);
          }
          if (scanned >= rules.scanBudget) {
            return result(RankedStop.budget);
          }
          await _readPage(session, run, _pageSize(session.items.length));
          if (run.cancelled) {
            return result(RankedStop.cancelled);
          }
          continue;
        }

        // One page at a time, so that the device checks a batch of candidates at once.
        var end = index + 1;
        while (end < session.items.length && !session.endsPage(end - 1)) {
          end++;
        }
        final pageEnd = session.endDistanceAt(index);
        // A page that ends at or before the threshold qualifies as a whole. One that ends
        // beyond it holds the cut. So does the last page of a ranking, which says no distance.
        var cut = end;
        var cutFound = false;
        if (threshold != null && (pageEnd == null || pageEnd > threshold)) {
          // The first result the server named beyond the threshold is where the results end.
          final at = beyond.isEmpty ? -1 : session.items.indexWhere((item) => beyond.contains(item.id), index);
          if (at >= index && at < end) {
            cut = at;
            cutFound = true;
          } else if (pageEnd != null || beyond.isNotEmpty) {
            // None of them is in this page (two requests for the same ranking do not always
            // see the same assets, and without the request for the cut there is nothing to
            // find). The stretch is read again in ever smaller pages, each of which says
            // where it ends: what ends at or before the threshold stays.
            await _split(session, run, index, threshold);
            if (run.cancelled) {
              return result(RankedStop.cancelled);
            }
            continue;
          }
          // Otherwise: the last page, and the server has nothing beyond the threshold.
        }

        final page = session.items.sublist(index, cut);
        final inScope = [
          for (final item in page)
            if (owners.accepts(item.ownerId) && !excluded.contains(item.id)) item.id,
        ];
        final confirmed = await confirm(inScope);
        if (run.cancelled) {
          return result(RankedStop.cancelled);
        }
        for (var i = index; i < cut; i++) {
          final item = session.items[i];
          scanned = i + 1;
          if (!confirmed.contains(item.id)) {
            if (!owners.accepts(item.ownerId)) {
              outsideLibraries++;
            } else if (excluded.contains(item.id)) {
              takenOut++;
            } else {
              failedConditions++;
            }
            continue;
          }
          if (rankCap != null && candidates >= rankCap) {
            scanned = i;
            await lookBeyond(i);
            return result(RankedStop.boundary);
          }
          if (candidates >= limit) {
            scanned = i;
            return result(RankedStop.limit);
          }
          candidates++;
          assets.add(item.toDto());
          ranks[item.id] = i + 1;
          if (take != null && assets.length >= take && (i + 1 < session.items.length || !session.exhausted)) {
            return result(RankedStop.enough);
          }
        }
        if (cutFound) {
          // With nothing before the cut, the best there is to find is weaker than the setting asks.
          await lookBeyond(cut);
          return result(RankedStop.boundary, bestMatchTooWeak: candidates == 0);
        }
        index = end;
      }
    } on Object catch (error, stack) {
      if (run.cancelled) {
        return result(RankedStop.cancelled);
      }
      _log.severe('A ranked search failed', error, stack);
      return result(RankedStop.error, error: error);
    }
  }

  /// Pages grow as a search goes deeper, and start at a hundred: every page boundary costs
  /// a few results (an asset the server's index returns after the boundary, but that lies
  /// before it, is never returned), so there are few of them and none among the very best.
  /// Measured on the test server over sixty searches: 1.5 % of what qualifies is lost this
  /// way, and 0.5 % of each search's best thirty; with pages of 1, 49 and 50 it was 2.0 %
  /// and 1.3 %.
  int _pageSize(int read) => read < 200
      ? 100
      : read < 400
      ? 200
      : read < 800
      ? 400
      : 500;

  Future<RankedPage> _get(_Run run, RankedRequest request, {required int size, String? cursor}) {
    run.requests++;
    return _fetch(request, size: size, cursor: cursor, abort: run.abort);
  }

  Future<void> _readPage(_Session session, _Run run, int size) async =>
      session.take(await _get(run, session.request, size: size, cursor: session.cursor));

  /// Finds where the results of [session] end for [threshold] inside the page that begins at
  /// [start] and ends beyond it, without anything but the server's own cursors.
  ///
  /// The page is read again from where it began, half of it: if that half ends at or before
  /// the threshold it is kept and the search goes on in what follows it, otherwise the end
  /// lies inside it and the search goes on there. Each step halves what is left, so a page
  /// of a hundred takes seven requests, and the end is found exactly. What was read beyond this
  /// stretch before is dropped: it is read again when a looser setting asks for it.
  Future<void> _split(_Session session, _Run run, int start, double threshold) async {
    var size = 1;
    for (final end in session.pageEnds) {
      if (end.count > start) {
        size = end.count - start;
        break;
      }
    }
    session.cutBackTo(start);
    // The page ended beyond the threshold, so its last result does not qualify.
    var undecided = size - 1;
    while (undecided > 0 && !run.cancelled) {
      final half = (undecided + 1) ~/ 2;
      final page = await _get(run, session.request, size: half, cursor: session.cursor);
      final end = smartCursorDistance(page.nextCursor);
      if (end != null && end <= threshold && page.items.length == half) {
        session.add(page.items);
        session.cursor = page.nextCursor;
        session.pageEnds.add((count: session.items.length, distance: end, cursor: page.nextCursor));
        undecided -= half;
      } else {
        undecided = half - 1;
      }
    }
    if (!run.cancelled) {
      session.cuts[threshold] = session.items.length;
    }
  }

  /// Where the distances of the session's question lie over the whole library: measured on
  /// an even sample of it, once for every search that asks the question.
  Future<BulkMeasurement> _bulkOf(
    _Session session,
    _Bulk text,
    _Library library,
    _Run run,
    LibrarySampler? sample,
  ) async {
    final known = text.measurement;
    if (known != null) {
      return known;
    }
    final pending = text.pending;
    if (pending != null) {
      await pending;
      return text.measurement ?? const BulkMeasurement.none(BulkProblem.incomplete);
    }
    final done = Completer<void>();
    text.pending = done.future;
    try {
      final measurement = await _measure(session.request.ofWholeLibrary, text, library, run, sample);
      // A search that was called off has measured nothing: the next one starts again.
      if (!run.cancelled) {
        text.measurement = measurement;
      }
      return measurement;
    } finally {
      text.pending = null;
      done.complete();
    }
  }

  Future<BulkMeasurement> _measure(
    RankedRequest everything,
    _Bulk text,
    _Library library,
    _Run run,
    LibrarySampler? sample,
  ) async {
    if (sample == null) {
      return const BulkMeasurement.none(BulkProblem.noSample);
    }
    try {
      library.ids ??= await sample(rules.bulk.sampleSize, archive: everything.isOfArchive);
    } on Object catch (error) {
      _log.warning('The library could not be sampled: $error');
      return const BulkMeasurement.none(BulkProblem.noSample);
    }
    final all = library.ids!;
    if (all.isEmpty) {
      // Not kept: the app's database may hold the library a moment from now.
      library.ids = null;
      return const BulkMeasurement.none(BulkProblem.noSample);
    }
    if (all.length < rules.bulk.minSample) {
      library.ids = null;
      return const BulkMeasurement.none(BulkProblem.tooFewAssets);
    }
    try {
      // How many of the sampled assets the server has: one that was deleted since the app
      // last looked, or that belongs to a library the server does not search, is not ranked.
      if (!library.countTried && _count != null) {
        library.countTried = true;
        run.requests++;
        try {
          library.counted = await _count(everything.limitedTo(all), abort: run.abort);
        } on Object catch (error) {
          _log.warning('The server could not count the sample: $error');
        }
      }
      // The picture a search by picture looks for is at no distance from itself: not a
      // sample of anything.
      final ids = [
        for (final id in all)
          if (id != everything.assetId) id,
      ];
      final counted = library.counted == null ? null : library.counted! - (all.length - ids.length);
      var size = ids.length;
      if (counted == null) {
        text.warnings.add(RelevanceWarning.countUnavailable);
      } else if (counted < size) {
        text.warnings.add(RelevanceWarning.sampleShort);
        size = counted;
      }
      final sampled = everything.limitedTo(ids);
      // Where the sample was read to before, and the server's cursor there: a later reading
      // goes on from the nearest earlier one instead of from the top.
      final read = <int, String>{};
      final measurement = await estimateBulk(
        (rank) async {
          final from = read.keys.where((known) => known < rank).fold<int>(0, math.max);
          final page = await _get(run, sampled, size: rank - from, cursor: read[from]);
          final cursor = page.nextCursor;
          if (cursor != null && page.items.length == rank - from) {
            read[rank] = cursor;
          }
          return page.items.length == rank - from ? smartCursorDistance(cursor) : null;
        },
        size: size,
        rules: rules.bulk,
      );
      final estimate = measurement.estimate;
      if (estimate != null) {
        if (estimate.setAside > 0) {
          text.warnings.add(RelevanceWarning.lopsidedLibrary);
        }
        if (estimate.nearSpreadUsed) {
          text.warnings.add(RelevanceWarning.farSideIgnored);
        }
        await _reachOf(everything, estimate, library, run);
      }
      return measurement;
    } on api.ApiException catch (error) {
      _log.warning('The server refused the request for the sample (${error.code}); relevance falls back to rank');
      return const BulkMeasurement.none(BulkProblem.refused);
    }
  }

  /// Whether the server's ranking of the whole library covers the library: asked once for an
  /// account, with the first search that has an estimate to ask with.
  ///
  /// A library of N assets whose distances have the spread s holds about N / (2.5 s) assets
  /// per unit of distance at its middle. The server is asked for a few results from the
  /// middle on; how far they stretch says how many it actually has there. On a server that
  /// looks at every asset the two agree. On one whose index looks at the part nearest to a
  /// search (Immich from 128,000 assets on, see the document) the ranking is far thinner
  /// there: the results are what that part holds, and the screen says so.
  Future<void> _reachOf(RankedRequest everything, BulkEstimate estimate, _Library library, _Run run) async {
    if (library.reachTried) {
      return;
    }
    library.reachTried = true;
    try {
      if (_count != null) {
        run.requests++;
        library.assets = await _count(everything, abort: run.abort);
      }
      final assets = library.assets ?? 0;
      if (assets < _reachFromAssets) {
        return;
      }
      final page = await _get(run, everything, size: _reachProbe, cursor: smartCursorAfter(estimate.centre));
      final end = smartCursorDistance(page.nextCursor);
      if (end == null || end <= estimate.centre) {
        // Fewer than a handful beyond the middle of a library of a thousand or more.
        library.reachShare = 0;
        library.reachesFarSide = false;
        return;
      }
      final found = page.items.length / (end - estimate.centre);
      final expected = assets / (estimate.spread * math.sqrt(2 * math.pi));
      library.reachShare = found / expected;
      library.reachesFarSide = library.reachShare! >= _reachAtLeast;
    } on api.ApiException catch (error) {
      if (library.assets != null) {
        // The count worked, so it was the cursor made here that the server did not take.
        library.cutRefused = true;
      }
      _log.warning('How far the server\'s ranking reaches could not be found out (${error.code})');
    } on Object catch (error) {
      _log.warning('How far the server\'s ranking reaches could not be found out: $error');
    }
  }

  /// The first results the server has beyond [threshold], in its order.
  Future<List<String>> _firstBeyond(_Session session, _Run run, double threshold) async {
    final page = await _get(run, session.request, size: _beyondNamed, cursor: smartCursorAfter(threshold));
    return [for (final item in page.items) item.id];
  }
}
