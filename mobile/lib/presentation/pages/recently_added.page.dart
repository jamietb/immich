import 'package:auto_route/auto_route.dart';
import 'package:flutter/widgets.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/presentation/widgets/timeline/timeline.widget.dart';
import 'package:immich_mobile/providers/infrastructure/timeline.provider.dart';
import 'package:immich_mobile/providers/user.provider.dart';
import 'package:immich_mobile/skylab/library/scoped_screens.dart';
import 'package:immich_mobile/skylab/library/widgets/app_scope_notice.dart';
import 'package:immich_mobile/skylab/library/widgets/app_scoped.dart';
import 'package:immich_mobile/widgets/common/mesmerizing_sliver_app_bar.dart';

@RoutePage()
class RecentlyAddedPage extends StatelessWidget {
  const RecentlyAddedPage({super.key});

  @override
  Widget build(BuildContext context) {
    return ProviderScope(
      overrides: [
        timelineServiceProvider.overrideWith((ref) {
          final user = ref.watch(currentUserProvider);
          if (user == null) {
            throw Exception('User must be logged in to access recently taken');
          }

          // SKYLAB(SL-002): the libraries chosen for the app
          final scoped = skylabCategoryTimeline(ref, ScopedCategory.recentlyAdded);
          if (scoped != null) {
            return scoped;
          }

          final timelineService = ref.watch(timelineFactoryProvider).recentlyAdded(user.id);
          ref.onDispose(timelineService.dispose);
          return timelineService;
        }),
      ],
      child: AppScoped(
        child: Timeline(
          appBar: MesmerizingSliverAppBar(title: context.t.recently_added),
          topSliverWidget: const AppScopeNotice(),
        ),
      ),
    );
  }
}
