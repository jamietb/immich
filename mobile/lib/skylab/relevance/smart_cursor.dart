// SL-005 – what the cursor of a smart search says about relevance.
//
// Immich's smart search gives no score with its results. Since v3.2 its structured request is
// paged with a cursor, and in v4.0.1 that cursor is the cosine distance of the last result of
// the page (`server/src/utils/search-cursor.ts`: base64url of `{"distance": <number>}`; the
// next page is "everything further away than that").
//
// That is an implementation detail of the server, not an API: nothing promises it stays. So
// it is read in this one place, only when it has exactly the known form, and everything that
// uses it has a way to do without ([RelevanceEvidence.rankOnly]). The cursor itself is always
// sent back to the server untouched.

import 'dart:convert';

/// The distance a v4 smart-search cursor stands for, or null when [cursor] is not such a
/// cursor: no cursor at all, not base64url, not JSON, not an object with exactly the one
/// field, or a distance no cosine distance can be.
double? smartCursorDistance(String? cursor) {
  if (cursor == null || cursor.isEmpty || cursor.length > 512) {
    return null;
  }
  try {
    final padded = cursor.padRight(cursor.length + (4 - cursor.length % 4) % 4, '=');
    final decoded = jsonDecode(utf8.decode(base64Url.decode(padded)));
    if (decoded is! Map || decoded.length != 1) {
      return null;
    }
    final distance = decoded['distance'];
    // A cosine distance lies between 0 (the same direction) and 2 (the opposite one).
    if (distance is! num || !distance.isFinite || distance < 0 || distance > 2) {
      return null;
    }
    return distance.toDouble();
  } on FormatException {
    return null;
  }
}

/// A cursor that makes a v4 smart search start after [distance]: "everything further away
/// than this". It is the form the server writes itself, and it is only ever sent to a server
/// whose own cursors [smartCursorDistance] could read.
///
/// The ordinary continuation of a search never uses this: it sends back the cursor the server
/// gave. This one is for two questions the ranking alone does not answer, where the distances
/// of a query lie in general, and which result is the first beyond a given distance.
String smartCursorAfter(double distance) =>
    base64Url.encode(utf8.encode(jsonEncode({'distance': distance}))).replaceAll('=', '');
