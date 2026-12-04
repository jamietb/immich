import 'package:auto_route/auto_route.dart';
import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/presentation/widgets/timeline/timeline.widget.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/skylab/library/scoped_screens.dart';
import 'package:immich_mobile/skylab/library/widgets/app_scope_notice.dart';
import 'package:immich_mobile/skylab/library/widgets/app_scoped.dart';
import 'package:immich_mobile/widgets/common/mesmerizing_sliver_app_bar.dart';

@RoutePage()
class PlaceDetailPage extends StatelessWidget {
  final String place;

  const PlaceDetailPage({super.key, required this.place});

  @override
  Widget build(BuildContext context) {
    return ProviderScope(
      overrides: [
        // SKYLAB(SL-002): only libraries this account may see and the app is set to show.
        // Upstream's own query (timelineFactory.place) has no owner condition.
        timelineServiceProvider.overrideWith((ref) => skylabPlaceTimeline(ref, place)),
      ],
      child: AppScoped(
        child: Timeline(
          appBar: MesmerizingSliverAppBar(title: place),
          topSliverWidget: const AppScopeNotice(),
        ),
      ),
    );
  }
}
