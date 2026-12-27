// SL-006 – the date of a timeline bucket, parsed once.

import 'package:immich_mobile/skylab/perf/perf_switches.dart';

final _bucketDates = <String, DateTime>{};

/// The date of a bucket ("2024-05-17" or "2024-05"), parsed once. Upstream builds a date
/// format and parses with it for every bucket of every reload of every timeline: several
/// thousand times per reload in a large library, on the thread that draws.
DateTime skylabBucketDate(String text, DateTime Function() parse) {
  if (!PerfSwitches.bucketDateCache) {
    return parse();
  }
  final known = _bucketDates[text];
  if (known != null) {
    return known;
  }
  if (_bucketDates.length >= 50000) {
    _bucketDates.clear();
  }
  return _bucketDates[text] = parse();
}
