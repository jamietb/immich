// SL-005 – a ranked (smart) search as Immich v4's structured request.
//
// The structured shape (`filter`, `cursor`; server/src/dtos/search.dto.ts) is what gives a
// smart search a continuation, and it lets the server apply more of a search before it ranks:
// "in any of these albums", "in none of those", several countries or cameras at once. What it
// cannot express (an owner, a duration, pixel sizes ...) is still checked on the device.
//
// The body is written out here field by field instead of through the generated classes: their
// defaults add empty lists for the deprecated flat fields, which the server refuses next to
// `filter`. It also keeps what goes over the wire in one readable place.

import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/skylab/search/advanced_criteria.dart';
import 'package:immich_mobile/skylab/search/skylab_query.dart';
import 'package:immich_mobile/utils/option.dart';
import 'package:openapi/api.dart' as api;

/// What the server is asked to rank, and among what.
@immutable
class RankedRequest {
  /// The search text, or null for a search by picture.
  final String? text;

  /// The asset whose likeness is searched for ("Find similar"), or null for a text search.
  final String? assetId;
  final String? language;

  /// The structured filter, as JSON.
  final Map<String, Object?> filter;

  const RankedRequest({this.text, this.assetId, this.language, this.filter = const {}});

  Map<String, Object?> body({required int size, String? cursor}) => {
    if (text != null) 'query': text,
    if (assetId != null) 'queryAssetId': assetId,
    if (language != null) 'language': language,
    'size': size,
    if (filter.isNotEmpty) 'filter': filter,
    'cursor': ?cursor,
  };

  /// Two requests with the same key ask the server the same thing.
  String get key => jsonEncode([text, assetId, language, filter]);

  /// The same question asked of the whole library: no album, type, place or other condition,
  /// only what every search leaves out (the trash, and the archive or the timeline).
  ///
  /// How well an asset fits a text does not depend on what else the search asks for. What
  /// "unrelated" looks like for the text is therefore measured on everything, also when the
  /// search itself is limited to a handful of videos, which are too few to say anything.
  RankedRequest get ofWholeLibrary => RankedRequest(
    text: text,
    assetId: assetId,
    language: language,
    filter: {
      for (final key in const ['visibility', 'trashedAt'])
        if (filter.containsKey(key)) key: filter[key],
    },
  );

  /// The same question asked of [assetIds] only, with everything else this request asks for.
  ///
  /// The structured filter has no "one of these IDs"; it has "this ID" and one level of
  /// "any of these conditions", which says the same. The server then ranks exactly these
  /// assets, however its search index is built.
  RankedRequest limitedTo(Iterable<String> assetIds) => RankedRequest(
    text: text,
    assetId: assetId,
    language: language,
    filter: {
      ...filter,
      'or': [
        for (final id in assetIds)
          {
            'id': {'eq': id},
          },
      ],
    },
  );

  /// Whether the search is of the archive instead of the timeline.
  bool get isOfArchive => switch (filter['visibility']) {
    {'eq': 'archive'} => true,
    _ => false,
  };
}

/// One page of the server's ranking.
@immutable
class RankedPage {
  final List<api.AssetResponseDto> items;

  /// To be sent back unchanged for the next page. Null: the ranking ends here.
  final String? nextCursor;

  const RankedPage({required this.items, this.nextCursor});
}

/// Fetches one page of [request] after [cursor]. [abort] cancels the request under way.
typedef RankedPageFetcher =
    Future<RankedPage> Function(RankedRequest request, {required int size, String? cursor, Future<void>? abort});

/// How many assets [request]'s filter covers, whatever their rank. [abort] cancels the request.
typedef RankedCounter = Future<int> Function(RankedRequest request, {Future<void>? abort});

/// An even sample of at most [count] of the asset IDs a search of the whole library covers
/// (of the archive when [archive] is set): the same ones every time, as long as the library
/// does not change. From the app's own database; empty when it has not read the library.
typedef LibrarySampler = Future<List<String>> Function(int count, {required bool archive});

/// The albums a search is limited to and kept out of, as the database knows them now.
typedef RankedAlbums = ({Set<String> included, Set<String> excluded});

/// [query] as a structured request. Everything in the request is something the server
/// applies exactly as the device would; the rest of [query] is for the device to check.
RankedRequest rankedRequestFor(SkylabQuery query, {RankedAlbums albums = (included: const {}, excluded: const {})}) {
  final base = query.base;
  final advanced = query.advanced;
  final filter = <String, Object?>{
    // What the flat request did by default: nothing from the trash, and either the timeline or
    // the archive. The structured request leaves both to the caller.
    'visibility': {'eq': base.display.isArchive ? 'archive' : 'timeline'},
    'trashedAt': {'eq': null},
  };

  final types = <String>{
    if (base.mediaType == AssetType.image) 'IMAGE',
    if (base.mediaType == AssetType.video) 'VIDEO',
  };
  final kinds = <String>{
    if (advanced.media.kinds.contains(MediaKind.photo)) 'IMAGE',
    if (advanced.media.kinds.contains(MediaKind.video)) 'VIDEO',
    if (advanced.media.kinds.contains(MediaKind.other)) ...['AUDIO', 'OTHER'],
  };
  // Both set: an asset has to be of a type both allow.
  final allowed = types.isEmpty ? kinds : (kinds.isEmpty ? types : types.intersection(kinds));
  if (types.isNotEmpty || kinds.isNotEmpty) {
    // Nothing is of a type that both allow: a type no asset has keeps the answer empty.
    filter['type'] = allowed.isEmpty
        ? {
            'in': ['IMAGE'],
            'notIn': ['IMAGE'],
          }
        : {'in': allowed.toList()..sort()};
  }

  if (base.display.isFavorite) {
    filter['isFavorite'] = {'eq': true};
  }
  if (base.display.isNotInAlbum) {
    filter['hasAlbums'] = {'eq': false};
  }
  if (base.people.isNotEmpty) {
    // The flat request wanted every one of the people in the picture.
    filter['personIds'] = {'all': base.people.map((person) => person.id).toList()..sort()};
  }
  if (base.tags?.isNotEmpty ?? false) {
    filter['tagIds'] = {'any': base.tags!.map((tag) => tag.id).toList()..sort()};
  }
  void text(String key, String? one, Set<String> several) {
    final values = {?one, ...several};
    if (one != null && several.isNotEmpty && !several.contains(one)) {
      // The upstream filter and the advanced one name different places or cameras: nothing fits both.
      filter[key] = {
        'in': [one],
        'notIn': [one],
      };
    } else if (one != null) {
      filter[key] = {'eq': one};
    } else if (values.isNotEmpty) {
      filter[key] = {'in': values.toList()..sort()};
    }
  }

  text('country', base.location.country, advanced.location.countries);
  text('state', base.location.state, advanced.location.states);
  text('city', base.location.city, advanced.location.cities);
  text('make', base.camera.make, advanced.camera.makes);
  text('model', base.camera.model, advanced.camera.models);
  text('lensModel', null, advanced.camera.lenses);

  final takenAt = <String, Object?>{
    if (base.date.takenAfter != null) 'gte': base.date.takenAfter!.toUtc().toIso8601String(),
    if (base.date.takenBefore != null) 'lte': base.date.takenBefore!.toUtc().toIso8601String(),
  };
  if (takenAt.isNotEmpty) {
    filter['takenAt'] = takenAt;
  }
  if (base.rating.rating case Some(:final value)) {
    filter['rating'] = {'eq': value};
  }

  final albumIds = <String, Object?>{
    if (albums.included.isNotEmpty) 'any': albums.included.toList()..sort(),
    if (albums.excluded.isNotEmpty) 'none': albums.excluded.toList()..sort(),
  };
  if (albumIds.isNotEmpty) {
    filter['albumIds'] = albumIds;
  }

  bool has(String? value) => value != null && value.isNotEmpty;
  return RankedRequest(
    text: has(base.context) ? base.context : null,
    // A text wins when both are set, as in the flat request the server made of them.
    assetId: !has(base.context) && has(base.assetId) ? base.assetId : null,
    language: has(base.context) && has(base.language) ? base.language : null,
    filter: filter,
  );
}

/// Sends ranked requests to an Immich v4 server.
class SmartSearchV4Api {
  final api.ApiClient _client;

  const SmartSearchV4Api(this._client);

  Future<RankedPage> fetch(RankedRequest request, {required int size, String? cursor, Future<void>? abort}) async {
    final response = await _client.invokeAPI(
      '/search/smart',
      'POST',
      const [],
      request.body(size: size, cursor: cursor),
      <String, String>{},
      <String, String>{},
      'application/json',
      abortTrigger: abort,
    );
    if (response.statusCode >= 400) {
      throw api.ApiException(response.statusCode, utf8.decode(response.bodyBytes, allowMalformed: true));
    }
    final decoded = api.SearchResponseDto.fromJson(jsonDecode(utf8.decode(response.bodyBytes)));
    if (decoded == null) {
      throw api.ApiException(response.statusCode, 'The answer of a smart search could not be read');
    }
    return RankedPage(items: decoded.assets.items, nextCursor: decoded.assets.nextCursor);
  }

  /// `POST /search/statistics` with the request's filter: how many assets it covers.
  Future<int> count(RankedRequest request, {Future<void>? abort}) async {
    final response = await _client.invokeAPI(
      '/search/statistics',
      'POST',
      const [],
      {if (request.filter.isNotEmpty) 'filter': request.filter},
      <String, String>{},
      <String, String>{},
      'application/json',
      abortTrigger: abort,
    );
    if (response.statusCode >= 400) {
      throw api.ApiException(response.statusCode, utf8.decode(response.bodyBytes, allowMalformed: true));
    }
    final decoded = jsonDecode(utf8.decode(response.bodyBytes));
    final total = decoded is Map ? decoded['total'] : null;
    if (total is! int) {
      throw api.ApiException(response.statusCode, 'The answer of a search count could not be read');
    }
    return total;
  }
}
