// SL-005 – where the distances of a query lie: the estimate, on distributions whose truth is
// known because they were drawn here.
//
// Real libraries are not bells. They lean towards what fits a search, have tails that reach
// further than a bell's, come in more than one lump, and are sometimes mostly about the very
// thing that is searched for. The estimate has to say something sensible about each, and has
// to say "nothing to go by" where there is nothing.

import 'dart:math';

import 'package:flutter_test/flutter_test.dart';
import 'package:immich_mobile/skylab/relevance/bulk_estimate.dart';

import 'fake_ranking.dart';

/// Every k-th of [distances], as the app samples a library, ranked as the server ranks it.
List<double> _sample(List<double> distances, [int count = 300]) {
  final total = distances.length;
  return [
    for (var n = 1; n <= total; n++)
      if (total <= count || (n * count) ~/ total > ((n - 1) * count) ~/ total) distances[n - 1],
  ]..sort();
}

Future<BulkMeasurement> _measure(List<double> distances, {List<int>? asked, int count = 300}) {
  final sample = _sample(distances, count);
  return estimateBulk((rank) async {
    asked?.add(rank);
    return rank < sample.length ? sample[rank - 1] : null;
  }, size: sample.length);
}

void main() {
  const centre = 0.81;
  const spread = 0.018;

  test('the inverse of the normal distribution is what the tables say', () {
    expect(inverseNormal(0.5), closeTo(0, 1e-9));
    expect(inverseNormal(0.8413447), closeTo(1, 1e-6));
    expect(inverseNormal(0.1586553), closeTo(-1, 1e-6));
    expect(inverseNormal(0.975), closeTo(1.959964, 1e-6));
    expect(inverseNormal(0.001), closeTo(-3.090232, 1e-6));
  });

  group('one bulk', () {
    test('a bell: its centre and its spread, from three readings', () async {
      for (final seed in [1, 2, 3, 4, 5, 6]) {
        final asked = <int>[];
        final measured = await _measure(Distances.bell(5000, seed: seed), asked: asked);
        final estimate = measured.estimate!;
        expect(estimate.centre, closeTo(centre, 0.2 * spread), reason: 'seed $seed');
        expect(estimate.spread, closeTo(spread, 0.2 * spread), reason: 'seed $seed');
        expect(estimate.isPlain, isTrue, reason: 'nothing set aside, the far side believed (seed $seed)');
        expect(estimate.sampleSize, 300);
        expect(asked, [48, 150, 252], reason: 'a sixth of the way down, the middle, a sixth from the end');
      }
    });

    test('narrow or wide, near or far: the estimate is in the units of the library it measures', () async {
      for (final (c, s) in const [(0.99, 0.004), (0.6, 0.05), (0.85, 0.012)]) {
        final estimate = (await _measure(Distances.bell(4000, centre: c, spread: s))).estimate!;
        expect(estimate.centre, closeTo(c, 0.2 * s));
        expect(estimate.spread, closeTo(s, 0.2 * s));
        expect(estimate.scoreOf(c - 4 * s), closeTo(4, 1));
        expect(estimate.distanceAt(estimate.scoreOf(0.5)), closeTo(0.5, 1e-9));
      }
    });

    test('a few assets that fit, near or far away, do not move it', () async {
      final bulk = Distances.bell(4900);
      final plain = (await _measure(bulk)).estimate!;
      for (final gap in const [3.0, 8.0]) {
        // 2 % of the library fits, clearly (8 spreads away) or barely (3).
        final fitting = Distances.bell(100, centre: centre - gap * spread, spread: 0.5 * spread, seed: 11);
        final estimate = (await _measure([...bulk, ...fitting])).estimate!;
        expect(estimate.centre, closeTo(plain.centre, 0.15 * spread), reason: 'gap $gap');
        expect(estimate.spread, closeTo(plain.spread, 0.15 * spread), reason: 'gap $gap');
      }
    });

    test('a library that leans towards the search is measured on its far side', () async {
      // Half as wide again on the near side: what a search for something common looks like.
      final estimate = (await _measure(Distances.skewed(5000, stretch: 1.5))).estimate!;
      expect(estimate.lopsidedness, closeTo(1.5, 0.3));
      expect(estimate.spread, closeTo(spread, 0.25 * spread), reason: 'the far spread, not the wider near one');
      expect(estimate.centre, closeTo(centre, 0.3 * spread));
      expect(estimate.setAside, lessThan(0.1), reason: 'leaning is not a second lump');
    });

    test('tails that reach further than a bell\'s leave the middle where it is', () async {
      final estimate = (await _measure(Distances.heavyTailed(5000))).estimate!;
      expect(estimate.centre, closeTo(centre, 0.2 * spread));
      expect(estimate.spread, inInclusiveRange(0.7 * spread, 1.3 * spread));
    });
  });

  group('more than one lump', () {
    test('a third of the library fits the search: the bulk is what remains', () async {
      // A library about trains, searched for trains.
      final unrelated = Distances.bell(3250);
      final fitting = Distances.bell(1750, centre: centre - 5 * spread, spread: 1.2 * spread, seed: 3);
      final asked = <int>[];
      final estimate = (await _measure([...unrelated, ...fitting], asked: asked)).estimate!;

      expect(estimate.lopsidedness, greaterThan(2));
      expect(estimate.setAside, closeTo(1 / 3, 0.01));
      expect(estimate.centre, closeTo(centre, 0.5 * spread), reason: 'the centre of what does not fit');
      expect(estimate.spread, closeTo(spread, 0.3 * spread));
      expect(estimate.scoreOf(centre - 5 * spread), greaterThan(4), reason: 'what fits stands out again');
      expect(asked, hasLength(5), reason: 'two more readings, further down');
      expect(asked.sublist(3), everyElement(greaterThan(150)));
    });

    test('a little lopsidedness sets a little aside: the correction has no step', () {
      const rules = BulkRules();
      expect(rules.setAsideAt(1.0), 0);
      expect(rules.setAsideAt(1.4), 0, reason: 'what a library leans by nature, with the model that leans most');
      expect(rules.setAsideAt(1.6), 0);
      expect(rules.setAsideAt(1.8), closeTo(0.1, 1e-9));
      expect(rules.setAsideAt(2.2), closeTo(0.3, 1e-9));
      expect(rules.setAsideAt(5), closeTo(1 / 3, 1e-9));
      var before = 0.0;
      for (var lopsidedness = 1.0; lopsidedness < 3; lopsidedness += 0.01) {
        final share = rules.setAsideAt(lopsidedness);
        expect(share, greaterThanOrEqualTo(before));
        expect(share - before, lessThan(0.03));
        before = share;
      }
    });

    test('a second lump far beyond the bulk does not pass for its far side', () async {
      // A third of the library is something else entirely, far from any photograph.
      final photographs = Distances.bell(3400);
      final elsewhere = Distances.bell(1600, centre: centre + 8 * spread, spread: 0.5 * spread, seed: 5);
      final estimate = (await _measure([...photographs, ...elsewhere])).estimate!;
      expect(estimate.nearSpreadUsed, isTrue);
      expect(estimate.spread, lessThan(2.5 * spread), reason: 'not the gap between the lumps');
    });
  });

  group('nothing to go by', () {
    test('too few assets', () async {
      final measured = await _measure(Distances.bell(40));
      expect(measured.estimate, isNull);
      expect(measured.problem, BulkProblem.tooFewAssets);
    });

    test('the server ranked only part of the sample', () async {
      final sample = _sample(Distances.bell(5000));
      // It was given 300 and has distances for 120 of them.
      final measured = await estimateBulk((rank) async => rank < 120 ? sample[rank - 1] : null, size: 300);
      expect(measured.problem, BulkProblem.incomplete);
    });

    test('cursors that say no distance', () async {
      final measured = await estimateBulk((rank) async => null, size: 300);
      expect(measured.problem, BulkProblem.incomplete);
    });

    test('every asset at the same distance', () async {
      final measured = await estimateBulk((rank) async => 0.8, size: 300);
      expect(measured.problem, BulkProblem.flat);
    });

    test('distances that do not rise', () async {
      final random = Random(1);
      final measured = await estimateBulk((rank) async => 0.9 - rank * 0.0001 * random.nextDouble(), size: 300);
      expect(measured.problem, BulkProblem.flat);
    });
  });
}
