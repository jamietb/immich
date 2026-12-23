// A smart search of Immich v4 as far as the app sees it: a ranking by distance, paged with a
// cursor that is the distance of the last result of a page (`distance > cursor`, no tie-break,
// so a result at exactly a page end is left out, as on the server), the structured filter's
// "any of these IDs", and a count of what a filter covers.
//
// It can also be the servers the engine has to cope with: one whose cursors say nothing, one
// that refuses cursors or filters it did not expect, and one whose ranking shows each request
// only a part of the library, and not quite the same part twice (Immich from 128,000 assets on).

import 'dart:convert';
import 'dart:math';

import 'package:immich_mobile/skylab/relevance/ranked_request.dart';
import 'package:openapi/api.dart' as api;

import '../partner_search/helpers.dart';

class Ranked {
  final api.AssetResponseDto item;
  final double distance;
  final String label;
  final bool isVideo;

  Ranked(this.item, this.distance, this.label, {this.isVideo = false});
}

/// Distances as libraries have them, for a bulk of [count] assets around [centre].
abstract final class Distances {
  static double _normal(Random random) {
    // Box-Muller.
    final u = max(random.nextDouble(), 1e-12);
    return sqrt(-2 * log(u)) * cos(2 * pi * random.nextDouble());
  }

  /// A bell.
  static List<double> bell(int count, {double centre = 0.81, double spread = 0.018, int seed = 7}) {
    final random = Random(seed);
    return [for (var i = 0; i < count; i++) centre + _normal(random) * spread];
  }

  /// A bell whose near side is [stretch] times as wide as its far side.
  static List<double> skewed(
    int count, {
    double centre = 0.81,
    double spread = 0.018,
    double stretch = 1.5,
    int seed = 7,
  }) {
    final random = Random(seed);
    return [
      for (var i = 0; i < count; i++)
        () {
          final z = _normal(random);
          return centre + (z < 0 ? z * stretch : z) * spread;
        }(),
    ];
  }

  /// A bell with tails that reach much further than a bell's (Student's t with three degrees
  /// of freedom, scaled to the same middle half).
  static List<double> heavyTailed(int count, {double centre = 0.81, double spread = 0.018, int seed = 7}) {
    final random = Random(seed);
    return [
      for (var i = 0; i < count; i++)
        () {
          final z = _normal(random);
          final chi = [for (var k = 0; k < 3; k++) _normal(random)].fold<double>(0, (sum, v) => sum + v * v);
          // Kept inside what a cosine distance can be.
          return (centre + z / sqrt(chi / 3) * spread * 0.88).clamp(0.3, 1.3);
        }(),
    ];
  }
}

class FakeRankingServer {
  final List<Ranked> ranking;

  /// Every request for a page: its cursor and size.
  final List<({String? cursor, int size})> requests = [];

  /// What each of those requests asked for.
  final List<RankedRequest> asked = [];

  /// How many times the server was asked to count.
  int counts = 0;

  /// A server whose cursors are tokens that say nothing (and that takes no other).
  bool opaqueCursors = false;

  /// A server that writes distance cursors but takes only the ones it gave out itself.
  bool refuseForeignCursors = false;

  /// A server that does not take a filter with "any of these".
  bool refuseSamples = false;

  /// A server that cannot count.
  bool refuseCounts = false;

  /// A server that has not embedded these assets: they are counted, and never ranked.
  Set<String> notEmbedded = const {};

  /// A server whose ranking shows a request only these assets, unless the request names the
  /// assets it wants (a search index that looks at the part of a large library nearest to the
  /// search). With [flickering] every other such request misses each tenth of them besides.
  Set<String>? reachable;
  bool flickering = false;
  int _unnamedRequests = 0;

  /// Thrown by the next request.
  Exception? failNext;

  /// Thrown by every request: a server that refuses the search itself (a picture to search by
  /// that is gone), whatever else is asked about it.
  Exception? failAlways;
  final Set<String> _issued = {};

  FakeRankingServer(List<Ranked> ranking) : ranking = [...ranking]..sort((a, b) => a.distance.compareTo(b.distance));

  /// A library from distances: those of what fits the search, and those of everything else.
  factory FakeRankingServer.of({
    required List<double> relevant,
    required List<double> unrelated,
    String Function(int index)? ownerOfRelevant,
    String Function(int index)? ownerOfUnrelated,
    int? Function(int index)? durationOfRelevant,
    int? Function(int index)? durationOfUnrelated,
  }) => FakeRankingServer([
    for (final (i, distance) in relevant.indexed)
      Ranked(
        assetDto(ownerOfRelevant?.call(i) ?? ownerId, id: 'relevant-$i', durationMs: durationOfRelevant?.call(i)),
        distance,
        'relevant',
        isVideo: durationOfRelevant?.call(i) != null,
      ),
    for (final (i, distance) in unrelated.indexed)
      Ranked(
        assetDto(ownerOfUnrelated?.call(i) ?? ownerId, id: 'unrelated-$i', durationMs: durationOfUnrelated?.call(i)),
        distance,
        'unrelated',
        isVideo: durationOfUnrelated?.call(i) != null,
      ),
  ]);

  /// [relevant] results well below a bulk of [unrelated] ones, as real distances lie: the bulk
  /// around [centre] with spread [spread], the relevant ones from [best] to [weakest].
  factory FakeRankingServer.typical({
    int relevant = 30,
    int unrelated = 1500,
    double centre = 0.81,
    double spread = 0.018,
    double best = 0.64,
    double weakest = 0.70,
    int seed = 7,
    String Function(int index)? ownerOfRelevant,
    String Function(int index)? ownerOfUnrelated,
    int? Function(int index)? durationOfRelevant,
    int? Function(int index)? durationOfUnrelated,
  }) => FakeRankingServer.of(
    relevant: [for (var i = 0; i < relevant; i++) best + (weakest - best) * (relevant == 1 ? 0 : i / (relevant - 1))],
    // Nothing unrelated closer than two spreads below the centre: the tail of a real library
    // is longer than that, but in these tests it does not reach what the loosest named
    // setting accepts, so that what a setting returns can be said exactly.
    // (No two at the very same distance: the server's paging leaves out a result at exactly
    // the distance a page ended at, which would make the numbers below depend on page sizes.)
    unrelated: [
      for (final (i, distance) in Distances.bell(unrelated, centre: centre, spread: spread, seed: seed).indexed)
        max(distance, centre - 2.0 * spread + i * 1e-7),
    ],
    ownerOfRelevant: ownerOfRelevant,
    ownerOfUnrelated: ownerOfUnrelated,
    durationOfRelevant: durationOfRelevant,
    durationOfUnrelated: durationOfUnrelated,
  );

  List<String> idsLabelled(String label) => [
    for (final ranked in ranking)
      if (ranked.label == label) ranked.item.id,
  ];

  /// What the app's database would give the engine to measure the library on: every k-th
  /// asset in the order of the IDs.
  Future<List<String>> sample(int count, {required bool archive}) async {
    final ids = [for (final ranked in ranking) ranked.item.id]..sort();
    return [
      for (var n = 1; n <= ids.length; n++)
        if (ids.length <= count || (n * count) ~/ ids.length > ((n - 1) * count) ~/ ids.length) ids[n - 1],
    ];
  }

  /// The IDs a request names with "any of these", or null when it names none.
  static Set<String>? _named(RankedRequest request) {
    final any = request.filter['or'];
    if (any is! List) {
      return null;
    }
    return {
      for (final branch in any)
        if (branch case {'id': {'eq': final String id}}) id,
    };
  }

  /// The pages for the whole library: those that name no assets.
  Iterable<({String? cursor, int size})> get unnamedRequests sync* {
    for (var i = 0; i < requests.length; i++) {
      if (_named(asked[i]) == null) {
        yield requests[i];
      }
    }
  }

  /// The ranking a request sees.
  List<Ranked> _rankingOf(RankedRequest request, {bool counting = false}) {
    final type = request.filter['type'];
    final videosOnly =
        type is Map && type['in'] is List && (type['in'] as List).length == 1 && (type['in'] as List).single == 'VIDEO';
    final named = _named(request);
    if (named != null && refuseSamples) {
      throw api.ApiException(400, 'Validation failed');
    }
    final reach = named == null && !counting ? reachable : null;
    final flicker = reach != null && flickering && (++_unnamedRequests).isEven;
    var position = 0;
    return [
      for (final ranked in ranking)
        if ((!videosOnly || ranked.isVideo) &&
            (named == null || named.contains(ranked.item.id)) &&
            (counting || !notEmbedded.contains(ranked.item.id)) &&
            (reach == null || reach.contains(ranked.item.id)) &&
            !(flicker && position++ % 10 == 3))
          ranked,
    ];
  }

  String _cursorAt(List<Ranked> ranking, int lastIndex) {
    if (opaqueCursors) {
      return 'page-after-$lastIndex';
    }
    final cursor = base64Url
        .encode(utf8.encode(jsonEncode({'distance': ranking[lastIndex].distance})))
        .replaceAll('=', '');
    _issued.add(cursor);
    return cursor;
  }

  int _startOf(List<Ranked> ranking, String? cursor) {
    if (cursor == null) {
      return 0;
    }
    if (opaqueCursors) {
      final match = RegExp(r'^page-after-(\d+)$').firstMatch(cursor);
      if (match == null) {
        throw api.ApiException(400, 'Invalid cursor');
      }
      return int.parse(match.group(1)!) + 1;
    }
    if (refuseForeignCursors && !_issued.contains(cursor)) {
      throw api.ApiException(400, 'Invalid cursor');
    }
    final Object? decoded;
    try {
      decoded = jsonDecode(
        utf8.decode(base64Url.decode(cursor.padRight(cursor.length + (4 - cursor.length % 4) % 4, '='))),
      );
    } on FormatException {
      throw api.ApiException(400, 'Invalid cursor');
    }
    if (decoded is! Map || decoded['distance'] is! num) {
      throw api.ApiException(400, 'Invalid cursor');
    }
    final distance = (decoded['distance'] as num).toDouble();
    final start = ranking.indexWhere((ranked) => ranked.distance > distance);
    return start < 0 ? ranking.length : start;
  }

  Future<RankedPage> fetch(RankedRequest request, {required int size, String? cursor, Future<void>? abort}) async {
    requests.add((cursor: cursor, size: size));
    asked.add(request);
    final failure = failAlways ?? failNext;
    if (failure != null) {
      failNext = null;
      throw failure;
    }
    final ranking = _rankingOf(request);
    final start = _startOf(ranking, cursor);
    final end = min(start + size, ranking.length);
    return RankedPage(
      items: [for (var i = start; i < end; i++) ranking[i].item],
      nextCursor: end < ranking.length && end > start ? _cursorAt(ranking, end - 1) : null,
    );
  }

  Future<int> count(RankedRequest request, {Future<void>? abort}) async {
    counts++;
    if (failAlways case final failure?) {
      throw failure;
    }
    if (refuseCounts) {
      throw api.ApiException(403, 'Missing permission');
    }
    return _rankingOf(request, counting: true).length;
  }
}
