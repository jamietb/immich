/// Constants for the SkyLab Photos fork.
///
/// Everything specific to the fork lives under `lib/skylab/` so that upstream
/// merges stay small. See `docs/skylab/architecture.md`.
abstract final class SkylabConfig {
  /// URL schemes the app answers to for deep links.
  ///
  /// The fork registers `skylabphotos` with iOS (see `ios/Skylab.xcconfig`) so it
  /// never competes with the official app for `immich://` links. `immich` stays
  /// accepted by the Dart handler for links created inside the app itself.
  static const deepLinkSchemes = {'skylabphotos', 'immich'};
}
