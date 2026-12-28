// SL-007 – View in timeline: the mark on the tile that was looked for.
//
// A ring around the thumbnail for a few seconds: nothing is selected, opened or changed, and
// the picture itself is not covered. With reduced motion the ring stands still.

import 'dart:async';

import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/domain/models/asset/base_asset.model.dart';
import 'package:immich_mobile/domain/services/timeline.service.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/skylab/locate/locate_model.dart';

/// How long the ring stays.
const kLocateHighlightFor = Duration(milliseconds: 3200);

/// One beat of the ring (out and back).
const kLocateHighlightBeat = Duration(milliseconds: 800);

@immutable
class LocateHighlight {
  final LocateKey key;

  /// The timeline it is shown in. The same asset on another screen is left alone.
  final TimelineService service;

  const LocateHighlight({required this.key, required this.service});
}

class LocateHighlightNotifier extends Notifier<LocateHighlight?> {
  Timer? _timer;

  @override
  LocateHighlight? build() {
    ref.onDispose(() => _timer?.cancel());
    return null;
  }

  /// Marks [key] in the timeline of [service] for [duration].
  void show(LocateKey key, TimelineService service, {Duration duration = kLocateHighlightFor}) {
    _timer?.cancel();
    final highlight = LocateHighlight(key: key, service: service);
    state = highlight;
    _timer = Timer(duration, () {
      if (identical(state, highlight)) {
        state = null;
      }
    });
  }

  /// Takes the mark away, if it is in the timeline of [service] (or anywhere, without one).
  void clear([TimelineService? service]) {
    if (service != null && !identical(state?.service, service)) {
      return;
    }
    _timer?.cancel();
    _timer = null;
    state = null;
  }
}

final skylabLocateHighlightProvider = NotifierProvider<LocateHighlightNotifier, LocateHighlight?>(
  LocateHighlightNotifier.new,
);

/// The ring, on the tile of the asset that was looked for. Nothing on every other tile: a
/// tile compares one ID when a mark is set or taken away, and is otherwise not built again.
class LocateHighlightOverlay extends ConsumerWidget {
  final BaseAsset asset;

  const LocateHighlightOverlay({super.key, required this.asset});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    // The mark itself, when it is on this asset: a second mark on the same asset in another
    // timeline (the way back from "View in timeline") is another mark, and builds this again.
    final mark = ref.watch(
      skylabLocateHighlightProvider.select((mark) => mark != null && mark.key.matches(asset) ? mark : null),
    );
    if (mark == null) {
      return const SizedBox.shrink();
    }
    final TimelineService here;
    try {
      here = ref.watch(timelineServiceProvider);
    } on Object {
      // A thumbnail outside any timeline.
      return const SizedBox.shrink();
    }
    if (!identical(mark.service, here)) {
      return const SizedBox.shrink();
    }
    return Positioned.fill(
      child: IgnorePointer(
        child: Semantics(
          label: context.t.skylab_locate_highlight_semantics,
          child: _Ring(still: MediaQuery.disableAnimationsOf(context), colour: Theme.of(context).colorScheme.primary),
        ),
      ),
    );
  }
}

class _Ring extends StatefulWidget {
  final bool still;
  final Color colour;

  const _Ring({required this.still, required this.colour});

  @override
  State<_Ring> createState() => _RingState();
}

class _RingState extends State<_Ring> with SingleTickerProviderStateMixin {
  late final AnimationController _beat = AnimationController(vsync: this, duration: kLocateHighlightBeat);

  @override
  void initState() {
    super.initState();
    if (!widget.still) {
      unawaited(_beat.repeat(reverse: true));
    }
  }

  @override
  void didUpdateWidget(covariant _Ring oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.still && _beat.isAnimating) {
      _beat.stop();
    } else if (!widget.still && !_beat.isAnimating) {
      unawaited(_beat.repeat(reverse: true));
    }
  }

  @override
  void dispose() {
    _beat.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: _beat,
      builder: (context, _) {
        // Between 3 and 5 points wide; standing still, 4.
        final width = widget.still ? 4.0 : 3.0 + 2.0 * Curves.easeInOut.transform(_beat.value);
        return DecoratedBox(
          key: const Key('skylab_locate_ring'),
          // A light line outside the coloured one, so that the ring shows on any picture.
          decoration: BoxDecoration(border: Border.all(color: Colors.white.withValues(alpha: 0.9), width: 1)),
          child: Padding(
            padding: const EdgeInsets.all(1),
            child: DecoratedBox(
              decoration: BoxDecoration(
                border: Border.all(color: widget.colour, width: width),
              ),
            ),
          ),
        );
      },
    );
  }
}
