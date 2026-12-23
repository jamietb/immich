// The estimate of release 4.0.1-002, as it was shipped (git tag skylab-v4.0.1-002,
// mobile/lib/skylab/relevance/bulk_estimate.dart), kept unchanged for
// relevance_quality_test.dart to measure against. Not part of the app.
//
// ignore_for_file: type=lint

// SL-005 – where the distances of a query lie.
//
// A smart search orders assets by their distance to the query. Whether a distance is small is
// not something the number says by itself: it depends on the model the server uses and on the
// query. What can be said is how a distance compares with the distances of everything else
// for the same query. Nearly all of a library has nothing to do with any one search, so the
// bulk of the distances is what "unrelated" looks like for it; an asset that fits lies far
// below that bulk, measured in the bulk's own spread.
//
// The server gives no distances with its results. The bulk is found by asking, at a handful of
// distances, "which are the next few results beyond this one, and where do they end?": few
// results over a long stretch mean a thin part of the distribution, many over a short one its
// middle. Each such question is one small request ([DensityProbe]); the answers trace the
// density, and a parabola through the logarithm of a bell curve gives its centre and spread.
//
// Measured on labelled photographs with two CLIP models: docs/skylab/search-relevance.md.

import 'dart:math' as math;

import 'package:flutter/foundation.dart';

/// The centre and the spread of the bulk of a query's distances.
@immutable
class BulkEstimate {
  final double centre;
  final double spread;

  const BulkEstimate({required this.centre, required this.spread});

  /// How many spreads [distance] lies below the centre of the bulk.
  double scoreOf(double distance) => (centre - distance) / spread;

  /// The distance that lies [score] spreads below the centre.
  double distanceAt(double score) => centre - score * spread;

  @override
  String toString() => 'BulkEstimate(centre: ${centre.toStringAsFixed(4)}, spread: ${spread.toStringAsFixed(4)})';
}

/// The answer to "the [count] results after [after] end where?": at [end], or nowhere
/// ([end] is null) when fewer than that many results lie beyond [after].
typedef DensityProbe = Future<({double after, double? end, int count})> Function(double after, int count);

/// One measured point of the density: where, and the logarithm of results per unit of distance.
typedef _Point = ({double at, double logDensity});

/// Offsets from the best match at which the density is sampled first. They widen as they go:
/// the distances of every model and library tried lie within them, close together where a
/// narrow bulk would be and far apart where only a wide one can be.
const _grid = <double>[
  0.004, 0.008, 0.014, 0.022, 0.032, 0.045, 0.06, 0.08, 0.10, 0.125, 0.155, 0.19, 0.23, 0.28, 0.34, 0.42, //
];

/// Results asked for per probe in each of the three rounds. More make a steadier density and a
/// bigger answer; these are what the measurements in the document were made with.
const _perProbe = (first: 12, second: 30, third: 40);

/// Finds the bulk of the distances of one query, whose best match lies at [best], with at most
/// three rounds of probes; the probes of a round are sent together.
///
/// Null when the density has no recognisable middle: too few assets, or answers that do not
/// fit a single bell. The caller then has no distances to judge by and says so.
Future<BulkEstimate?> estimateBulk(DensityProbe probe, {required double best}) async {
  _Point? point(({double after, double? end, int count}) answer) {
    final end = answer.end;
    if (end == null || end <= answer.after) {
      return null;
    }
    return (at: (answer.after + end) / 2, logDensity: math.log(answer.count / (end - answer.after)));
  }

  // Round 1: bracket the densest part.
  final first = await Future.wait([for (final offset in _grid) probe(best + offset, _perProbe.first)]);
  final sampled = <({double from, _Point point})>[
    for (final answer in first)
      if (point(answer) case final measured?) (from: answer.after, point: measured),
  ];
  if (sampled.length < 2) {
    return null;
  }
  var top = 0;
  for (var i = 1; i < sampled.length; i++) {
    if (sampled[i].point.logDensity > sampled[top].point.logDensity) {
      top = i;
    }
  }
  final left = top > 0 ? sampled[top - 1].point.at : best;
  final double right;
  if (top + 1 < sampled.length) {
    right = sampled[top + 1].point.at;
  } else {
    // The densest sample is the last one that had enough results beyond it: the bulk ends
    // before the first probe that had not.
    final beyond = first.where((answer) => answer.end == null).map((answer) => answer.after);
    right = beyond.isEmpty ? sampled[top].from + (sampled[top].from - left) : beyond.reduce(math.min);
  }
  final width = right - left;
  if (width <= 0) {
    return null;
  }

  // Round 2: evenly across the bracket.
  final second = await Future.wait([for (var k = 0; k < 6; k++) probe(left + width * k / 6, _perProbe.second)]);
  final points = <_Point>[for (final answer in second) ?point(answer), sampled[top].point];
  final highest = points.map((p) => p.logDensity).reduce(math.max);
  var fit = _bell(points.where((p) => p.logDensity >= highest - 2.5).toList());
  if (fit == null || fit.centre < left - width || fit.centre > right + width || fit.spread > width) {
    final densest = points.reduce((a, b) => a.logDensity >= b.logDensity ? a : b);
    fit = BulkEstimate(centre: densest.at, spread: width / 4);
  }

  // Round 3: around the centre found, where the bell is best told from its neighbours.
  final third = await Future.wait([
    for (final spreads in const [-1.6, -0.8, 0.0, 0.8, 1.6]) probe(fit.centre + spreads * fit.spread, _perProbe.third),
  ]);
  final near = <_Point>[
    for (final answer in third) ?point(answer),
    ...points,
  ].where((p) => (p.at - fit!.centre).abs() <= 2.3 * fit.spread).toList();
  final refined = near.length >= 4 ? _bell(near) : null;
  if (refined != null &&
      (refined.centre - fit.centre).abs() <= 1.5 * fit.spread &&
      refined.spread >= 0.4 * fit.spread &&
      refined.spread <= 2.5 * fit.spread) {
    fit = refined;
  }
  return fit.spread > 0 && fit.spread.isFinite && fit.centre.isFinite ? fit : null;
}

/// The bell curve whose logarithm is the parabola that fits [points] best (least squares), or
/// null when the points do not bend downwards.
BulkEstimate? _bell(List<_Point> points) {
  if (points.length < 3) {
    return null;
  }
  final mean = points.map((p) => p.at).reduce((a, b) => a + b) / points.length;
  final xs = [for (final p in points) p.at - mean];
  final ys = [for (final p in points) p.logDensity];
  double power(int k) => xs.fold(0, (sum, x) => sum + math.pow(x, k));
  double moment(int k) {
    var sum = 0.0;
    for (var i = 0; i < xs.length; i++) {
      sum += math.pow(xs[i], k) * ys[i];
    }
    return sum;
  }

  // Normal equations of y = a + b x + c x², solved by elimination.
  final a = [
    [points.length.toDouble(), power(1), power(2)],
    [power(1), power(2), power(3)],
    [power(2), power(3), power(4)],
  ];
  final b = [moment(0), moment(1), moment(2)];
  for (var i = 0; i < 3; i++) {
    if (a[i][i].abs() < 1e-30) {
      return null;
    }
    for (var j = i + 1; j < 3; j++) {
      final factor = a[j][i] / a[i][i];
      for (var k = 0; k < 3; k++) {
        a[j][k] -= factor * a[i][k];
      }
      b[j] -= factor * b[i];
    }
  }
  final curvature = b[2] / a[2][2];
  if (!curvature.isFinite || curvature >= 0 || a[1][1].abs() < 1e-30) {
    return null;
  }
  final slope = (b[1] - a[1][2] * curvature) / a[1][1];
  return BulkEstimate(centre: mean - slope / (2 * curvature), spread: math.sqrt(-1 / (2 * curvature)));
}
