// SL-005 – where the distances of a query lie.
//
// A smart search orders assets by their distance to the query. Whether a distance is small is
// not something the number says by itself: it depends on the model the server uses and on the
// query. What can be said is how a distance compares with the distances of everything else
// for the same query: the bulk of a library has nothing to do with any one search, and an
// asset that fits lies well below that bulk, measured in the bulk's own spread.
//
// How the bulk is measured (algorithm 2, release 4.0.1-003):
//
// The app knows which assets the library holds. It takes an even sample of them (every k-th
// asset, a few hundred), and asks the server to rank just those for the query, with the
// ordinary structured filter (`or: [{id: {eq: …}}, …]`). The cursor at the end of a page of
// that ranking is the distance of the sample's asset at that rank: half-way down the sample
// it is the middle of the query's distances, further down their far side. The server has to
// look at exactly the assets it was given, so the answer does not depend on how its search
// index happens to be built (see "What went wrong" in the document).
//
// The far side is what is measured against, on purpose. Assets that fit a search lie on the
// near side, and in a library with many of them (a family's library and "children") they
// widen that side and pull the middle towards themselves. The far side holds only what the
// search is not about.
//
// Release 4.0.1-002 traced the density of the *whole ranking* with 27 small requests at
// distances of its own making. That measures something else wherever the server's ranking
// does not reach the whole library, which is every server with 128,000 assets or more.
//
// Measured on labelled photographs: docs/skylab/search-relevance.md.

import 'dart:math' as math;

import 'package:flutter/foundation.dart';

/// Why there is no bulk to measure against.
enum BulkProblem {
  /// The app's database gave no sample: it has not read the library yet.
  noSample,

  /// The library is too small for its distances to say what "unrelated" looks like.
  tooFewAssets,

  /// The server did not take the request for the sample.
  refused,

  /// The server ranked fewer of the sampled assets than it was given, or its cursors are not
  /// distances.
  incomplete,

  /// The distances of the sample do not rise from the middle outwards: there is no spread to
  /// measure in.
  flat,
}

/// One reading of the sample: the asset [share] of the way down it lies at [distance].
typedef SamplePoint = ({double share, double distance});

/// The centre and the spread of the unrelated bulk of a query's distances.
@immutable
class BulkEstimate {
  final double centre;
  final double spread;

  /// How many sampled assets the server ranked.
  final int sampleSize;

  /// The near half-spread of the sample over its far half-spread. Between 1.1 and 1.4 for a
  /// library that is mostly unrelated to the search, depending on the model; far more when a
  /// large part of it fits.
  final double lopsidedness;

  /// The nearest share of the sample that was taken to be "what fits" and left out before
  /// the bulk was measured: 0 as a rule, up to a third in a lopsided library.
  final double setAside;

  /// The far side was so much wider than the near one (something else far away, in numbers)
  /// that the near spread was used instead.
  final bool nearSpreadUsed;

  /// What was read from the sample.
  final List<SamplePoint> points;

  const BulkEstimate({
    required this.centre,
    required this.spread,
    this.sampleSize = 0,
    this.lopsidedness = 1,
    this.setAside = 0,
    this.nearSpreadUsed = false,
    this.points = const [],
  });

  /// How many spreads [distance] lies below the centre of the bulk.
  double scoreOf(double distance) => (centre - distance) / spread;

  /// The distance that lies [score] spreads below the centre.
  double distanceAt(double score) => centre - score * spread;

  /// Whether the sample looked like one bulk with a tail: nothing was set aside and neither
  /// side had to stand in for the other.
  bool get isPlain => setAside == 0 && !nearSpreadUsed;

  @override
  String toString() =>
      'BulkEstimate(centre: ${centre.toStringAsFixed(4)}, spread: ${spread.toStringAsFixed(4)}, '
      'sample: $sampleSize, lopsided: ${lopsidedness.toStringAsFixed(2)}, set aside: ${setAside.toStringAsFixed(2)})';
}

/// Either an estimate or the reason there is none.
@immutable
class BulkMeasurement {
  final BulkEstimate? estimate;
  final BulkProblem? problem;

  const BulkMeasurement.of(BulkEstimate this.estimate) : problem = null;
  const BulkMeasurement.none(BulkProblem this.problem) : estimate = null;
}

/// The distance of the sample's asset at [rank] (1 is the nearest), or null when the server's
/// ranking of the sample has no more than that many assets or says no distance.
typedef SampleRankReader = Future<double?> Function(int rank);

/// How the measuring is tuned. In one place because the numbers are what was measured
/// (docs/skylab/search-relevance.md), not constants of nature.
@immutable
class BulkRules {
  /// Assets asked for. More make a steadier estimate and bigger answers: with 300 the spread
  /// moves by about 7 % from one sample to another.
  final int sampleSize;

  /// Below this many ranked assets there is no estimate.
  final int minSample;

  /// From this lopsidedness on, part of the sample is set aside before the bulk is measured:
  /// [setAsidePerLopsidedness] of it for every 1 beyond, and never more than [mostSetAside].
  /// Gradual on purpose: the lopsidedness of a sample is itself an estimate, and a little
  /// more of it should change little. It starts well above what a library leans by nature
  /// (1.4 with the model that leans most): below that, leaning is not a sign of anything.
  final double lopsided;
  final double setAsidePerLopsidedness;
  final double mostSetAside;

  /// From this many times the near spread on, the far spread is not believed.
  final double farTooWide;

  const BulkRules({
    this.sampleSize = 300,
    this.minSample = 60,
    this.lopsided = 1.6,
    this.setAsidePerLopsidedness = 0.5,
    this.mostSetAside = 1 / 3,
    this.farTooWide = 2.0,
  });

  /// The share of the sample that is set aside at [lopsidedness].
  double setAsideAt(double lopsidedness) {
    final share = ((lopsidedness - lopsided) * setAsidePerLopsidedness).clamp(0.0, mostSetAside);
    // Below a fiftieth it changes nothing worth two more requests.
    return share < 0.02 ? 0 : share;
  }
}

/// Finds the bulk of the distances of one query from a ranked sample of [size] assets.
///
/// Three readings are taken together: where the nearest sixth of the sample ends, its
/// middle, and where the furthest sixth begins. In a lopsided library two more follow.
/// Readings are asked for in rising order of rank, so that a reader can go on from an
/// earlier one.
Future<BulkMeasurement> estimateBulk(
  SampleRankReader read, {
  required int size,
  BulkRules rules = const BulkRules(),
}) async {
  if (size < rules.minSample) {
    return const BulkMeasurement.none(BulkProblem.tooFewAssets);
  }
  int rankAt(double share) => (share * size).round().clamp(1, size - 1);
  // The asset at rank r of n stands for the share (r - ½) / n of the distribution.
  double shareOf(int rank) => (rank - 0.5) / size;

  final ranks = [rankAt(_lowerShare), rankAt(0.5), rankAt(_upperShare)];
  final found = await Future.wait(ranks.map(read));
  final low = found[0];
  final middle = found[1];
  final high = found[2];
  if (low == null || middle == null || high == null) {
    return const BulkMeasurement.none(BulkProblem.incomplete);
  }
  final near = middle - low;
  final far = high - middle;
  if (!(near > 0) || !(far > 0)) {
    return const BulkMeasurement.none(BulkProblem.flat);
  }
  final points = <SamplePoint>[for (var i = 0; i < 3; i++) (share: shareOf(ranks[i]), distance: found[i]!)];
  final lopsidedness = near / far;

  BulkEstimate through(
    ({int rank, double distance}) a,
    ({int rank, double distance}) b, {
    double setAside = 0,
    List<SamplePoint> more = const [],
  }) {
    // What is left of the sample when its nearest part is set aside is taken to be a bell.
    // Two of its points say which.
    double place(int rank) => inverseNormal(((shareOf(rank) - setAside) / (1 - setAside)).clamp(0.001, 0.999));
    final za = place(a.rank);
    final zb = place(b.rank);
    final spread = (b.distance - a.distance) / (zb - za);
    return BulkEstimate(
      centre: a.distance - za * spread,
      spread: spread,
      sampleSize: size,
      lopsidedness: lopsidedness,
      setAside: setAside,
      points: [...points, ...more],
    );
  }

  final setAside = rules.setAsideAt(lopsidedness);
  if (setAside > 0) {
    // More of the library is near the query than a bell allows: it is likely to be what the
    // search is about. The bulk is measured on what remains.
    final a = rankAt(setAside + (1 - setAside) * 0.5);
    final b = rankAt(setAside + (1 - setAside) * _upperShare);
    if (b > a) {
      final further = await Future.wait([read(a), read(b)]);
      final da = further[0];
      final db = further[1];
      if (da != null && db != null && db > da) {
        return BulkMeasurement.of(
          through(
            (rank: a, distance: da),
            (rank: b, distance: db),
            setAside: setAside,
            more: [(share: shareOf(a), distance: da), (share: shareOf(b), distance: db)],
          ),
        );
      }
    }
  }
  if (far > rules.farTooWide * near) {
    return BulkMeasurement.of(
      BulkEstimate(
        centre: middle,
        spread: near,
        sampleSize: size,
        lopsidedness: lopsidedness,
        nearSpreadUsed: true,
        points: points,
      ),
    );
  }
  final estimate = through((rank: ranks[1], distance: middle), (rank: ranks[2], distance: high));
  return estimate.spread > 0 && estimate.spread.isFinite && estimate.centre.isFinite
      ? BulkMeasurement.of(estimate)
      : const BulkMeasurement.none(BulkProblem.flat);
}

/// The shares of a bell that lie one spread below and above its centre.
const _lowerShare = 0.1587;
const _upperShare = 0.8413;

/// The number of spreads from the centre of a bell below which [share] of it lies (the
/// inverse of the normal distribution; Acklam's rational approximation, good to nine digits).
double inverseNormal(double share) {
  assert(share > 0 && share < 1);
  const a = [
    -39.69683028665376,
    220.9460984245205,
    -275.9285104469687,
    138.3577518672690,
    -30.66479806614716,
    2.506628277459239,
  ];
  const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572];
  const c = [
    -0.007784894002430293,
    -0.3223964580411365,
    -2.400758277161838,
    -2.549732539343734,
    4.374664141464968,
    2.938163982698783,
  ];
  const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
  const low = 0.02425;
  if (share < low) {
    final q = math.sqrt(-2 * math.log(share));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  if (share > 1 - low) {
    final q = math.sqrt(-2 * math.log(1 - share));
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  final q = share - 0.5;
  final r = q * q;
  return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) *
      q /
      (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}
