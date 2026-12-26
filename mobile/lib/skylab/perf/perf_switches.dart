// SL-006 – switches for telling one change of this release from another when measuring.
//
// Each is on unless the app is built with its `--dart-define` set to true. They are for the
// probe (`skylab/test-env/big-probe.sh` with SKYLAB_BIG_DEFINES), not for anybody using the
// app: a build without defines has everything on.

class PerfSwitches {
  const PerfSwitches._();

  /// Pages of the main timeline are read from the days they lie in.
  static const windowedPages = !bool.fromEnvironment('SKYLAB_OFF_WINDOWED_PAGES');

  /// The buckets of the main timeline come from a query that a sync cannot keep restarting.
  static const steadyBuckets = !bool.fromEnvironment('SKYLAB_OFF_STEADY_BUCKETS');

  /// A bucket's date is parsed once.
  static const bucketDateCache = !bool.fromEnvironment('SKYLAB_OFF_BUCKET_DATE_CACHE');

  /// The fork's index for the timeline's bucket query is made.
  static const timelineIndex = !bool.fromEnvironment('SKYLAB_OFF_TIMELINE_INDEX');

  /// Thumbnails of the grid are answered from the cache or wait their turn.
  static const imageScheduler = !bool.fromEnvironment('SKYLAB_OFF_IMAGE_SCHEDULER');
}
