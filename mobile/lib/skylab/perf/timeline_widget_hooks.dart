// SL-006 – what the fork puts into upstream's timeline widgets (see `SKYLAB(SL-006)` there).

import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/skylab/perf/perf_monitor.dart';

export 'package:immich_mobile/skylab/perf/perf_monitor.dart' show skylabThumbnailScale;

/// How many screens beyond the visible one a timeline builds, above and below.
double skylabPrefetchScreens(WidgetRef ref, double screenHeight) {
  final args = ref.read(timelineArgsProvider);
  final tile = (args.maxWidth - args.spacing * (args.columnCount - 1)) / args.columnCount;
  return PerfMonitor.instance.prefetchScreens(screenHeight: screenHeight, tileExtent: tile, columns: args.columnCount);
}
