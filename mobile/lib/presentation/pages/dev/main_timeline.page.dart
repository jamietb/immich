import 'package:auto_route/auto_route.dart';
import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/presentation/widgets/feature_message/feature_message_dialog.widget.dart';
import 'package:immich_mobile/presentation/widgets/memory/memory_lane.widget.dart';
import 'package:immich_mobile/presentation/widgets/timeline/timeline.widget.dart';
import 'package:immich_mobile/providers/feature_message.provider.dart';
import 'package:immich_mobile/providers/infrastructure/memory.provider.dart';
import 'package:immich_mobile/skylab/library/widgets/app_scope_notice.dart';
import 'package:immich_mobile/skylab/library/widgets/app_scoped.dart';
import 'package:immich_mobile/skylab/partner_search/widgets/library_scope_picker.dart';
import 'package:immich_mobile/widgets/common/immich_sliver_app_bar.dart';
import 'package:sliver_tools/sliver_tools.dart';

@RoutePage()
class MainTimelinePage extends ConsumerStatefulWidget {
  const MainTimelinePage({super.key});

  @override
  ConsumerState<MainTimelinePage> createState() => _MainTimelinePageState();
}

class _MainTimelinePageState extends ConsumerState<MainTimelinePage> {
  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) async {
      if (!mounted) {
        return;
      }
      final service = ref.read(featureMessageServiceProvider);
      if (!service.shouldShow()) {
        return;
      }

      await service.markSeen();
      if (!mounted) {
        return;
      }

      await showFeatureMessageDialog(context);
    });
  }

  @override
  Widget build(BuildContext context) {
    final hasMemories = ref.watch(memoryLaneProvider.select((state) => state.value?.isNotEmpty ?? false));
    // SKYLAB(SL-002): a button for choosing the libraries the app shows, and a line saying which
    // ones are shown while that is not all of them. AppScoped replaces the timeline as a whole
    // when the choice changes.
    return AppScoped(
      child: Timeline(
        appBar: const ImmichSliverAppBar(
          floating: true,
          pinned: false,
          snap: false,
          actions: [AppLibraryScopeButton()],
        ),
        topSliverWidget: MultiSliver(
          children: const [
            AppScopeNotice(),
            SliverToBoxAdapter(child: MemoryLane()),
          ],
        ),
        topSliverWidgetHeight: hasMemories ? 200 : 0,
        showStorageIndicator: true,
      ),
    );
  }
}
