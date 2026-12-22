// A smart search of Immich v4 as far as the app sees it: a ranking by distance, paged with a
// cursor that is the distance of the last result of a page (`distance > cursor`, no tie-break,
// so a result at exactly a page end is left out, as on the server).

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

class FakeRankingServer {
  final List<Ranked> ranking;

  /// Every request: its cursor and size.
  final List<({String? cursor, int size})> requests = [];

  /// What each of those requests asked for.
  final List<RankedRequest> asked = [];

  /// A server whose cursors are tokens that say nothing (and that takes no other).
  bool opaqueCursors = false;

  /// A server that writes distance cursors but takes only the ones it gave out itself.
  bool refuseForeignCursors = false;

  /// Thrown by the next request.
  Exception? failNext;
  final Set<String> _issued = {};

  FakeRankingServer(List<Ranked> ranking) : ranking = [...ranking]..sort((a, b) => a.distance.compareTo(b.distance));

  /// The ranking a request sees: all of it, or the videos when the request asks for videos.
  List<Ranked> _rankingOf(RankedRequest request) {
    final type = request.filter['type'];
    final videosOnly =
        type is Map && type['in'] is List && (type['in'] as List).length == 1 && (type['in'] as List).single == 'VIDEO';
    return videosOnly ? ranking.where((ranked) => ranked.isVideo).toList() : ranking;
  }

  /// [relevant] results well below a bulk of [unrelated] ones, as real distances lie: the bulk
  /// around [centre] with spread [spread], the relevant ones from [best] upwards.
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
  }) {
    final random = Random(seed);
    double normal() {
      // Box-Muller.
      final u = max(random.nextDouble(), 1e-12);
      return sqrt(-2 * log(u)) * cos(2 * pi * random.nextDouble());
    }

    return FakeRankingServer([
      for (var i = 0; i < relevant; i++)
        Ranked(
          assetDto(ownerOfRelevant?.call(i) ?? ownerId, id: 'relevant-$i', durationMs: durationOfRelevant?.call(i)),
          best + (weakest - best) * (relevant == 1 ? 0 : i / (relevant - 1)),
          'relevant',
          isVideo: durationOfRelevant?.call(i) != null,
        ),
      for (var i = 0; i < unrelated; i++)
        Ranked(
          assetDto(ownerOfUnrelated?.call(i) ?? ownerId, id: 'unrelated-$i', durationMs: durationOfUnrelated?.call(i)),
          // Nothing unrelated closer than 3.2 spreads below the centre: the tail of a real
          // library is longer than a bell's, but it does not reach the relevant ones here.
          max(centre + normal() * spread, centre - 3.2 * spread),
          'unrelated',
          isVideo: durationOfUnrelated?.call(i) != null,
        ),
    ]);
  }

  List<String> idsLabelled(String label) => [
    for (final ranked in ranking)
      if (ranked.label == label) ranked.item.id,
  ];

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
    final failure = failNext;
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
}
