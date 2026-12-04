// SL-004 – Advanced Search Filters: "near a place".
//
// A centre and a radius. The centre is either looked up by name or typed as
// coordinates. The lookup asks the server (`GET /search/places`, the same list
// of places the server uses for reverse geocoding), so it needs a connection;
// typing coordinates never does. A failed lookup therefore only says so and
// leaves the coordinate fields usable.

import 'dart:async';

import 'package:flutter/material.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:immich_mobile/extensions/build_context_extensions.dart';
import 'package:immich_mobile/generated/translations.g.dart';
import 'package:immich_mobile/providers/api.provider.dart';
import 'package:immich_mobile/skylab/search/widgets/advanced_controls.dart';
import 'package:immich_mobile/skylab/search/widgets/advanced_filter_form.dart';
import 'package:openapi/api.dart' show PlacesResponseDto;

/// A place the server knows by name.
@immutable
class PlaceSuggestion {
  final String name;

  /// State or province, when the server names one.
  final String? region;

  /// County or district, when the server names one.
  final String? district;
  final double latitude;
  final double longitude;

  const PlaceSuggestion({
    required this.name,
    this.region,
    this.district,
    required this.latitude,
    required this.longitude,
  });

  /// Where the place lies, to tell apart places of the same name.
  String get detail => [district, region].nonNulls.where((part) => part.trim().isNotEmpty).join(', ');

  /// What the criteria remember the centre as: "Springfield, Illinois".
  String get label {
    final text = [name, region].nonNulls.where((part) => part.trim().isNotEmpty).join(', ');
    // The stored criteria refuse longer labels.
    return text.length > 200 ? text.substring(0, 200) : text;
  }
}

typedef PlaceLookup = Future<List<PlaceSuggestion>> Function(String name);

/// Looks a place up by name on the server. Throws when the server cannot be reached.
final skylabPlaceLookupProvider = Provider<PlaceLookup>(
  (ref) => (name) async {
    final places = await ref.read(apiServiceProvider).searchApi.searchPlaces(name);
    return [
      for (final place in places ?? const <PlacesResponseDto>[])
        PlaceSuggestion(
          name: place.name,
          region: place.admin1name.orElse(null),
          district: place.admin2name.orElse(null),
          latitude: place.latitude,
          longitude: place.longitude,
        ),
    ];
  },
);

/// A lookup that takes longer than this is treated as failed, so the sheet never waits on a dead connection.
const _lookupTimeout = Duration(seconds: 15);

/// More matches than this are not worth scrolling through inside the sheet: a more exact name is quicker.
const _resultsShown = 8;

enum _LookupStatus { idle, searching, found, nothingFound, failed }

/// The "near a place" part of the location section.
class AdvancedNearPlace extends ConsumerStatefulWidget {
  const AdvancedNearPlace({super.key, required this.form, required this.reading});

  final AdvancedFilterForm form;
  final NearReading reading;

  @override
  ConsumerState<AdvancedNearPlace> createState() => _AdvancedNearPlaceState();
}

class _AdvancedNearPlaceState extends ConsumerState<AdvancedNearPlace> {
  final _query = TextEditingController();
  var _status = _LookupStatus.idle;
  var _results = const <PlaceSuggestion>[];

  /// Counts lookups, so that a slow answer to an earlier name cannot replace the answer to a later one.
  var _lookups = 0;

  @override
  void dispose() {
    _query.dispose();
    super.dispose();
  }

  Future<void> _lookUp() async {
    final name = _query.text.trim();
    if (name.isEmpty) {
      return;
    }
    final lookup = ++_lookups;
    setState(() {
      _status = _LookupStatus.searching;
      _results = const [];
    });
    List<PlaceSuggestion>? found;
    try {
      found = await ref.read(skylabPlaceLookupProvider)(name).timeout(_lookupTimeout);
    } catch (_) {
      // Offline, signed out, server too old: whatever it was, coordinates can still be typed.
      found = null;
    }
    if (!mounted || lookup != _lookups) {
      return;
    }
    setState(() {
      _results = found ?? const [];
      _status = found == null
          ? _LookupStatus.failed
          : found.isEmpty
          ? _LookupStatus.nothingFound
          : _LookupStatus.found;
    });
  }

  void _pick(PlaceSuggestion place) {
    widget.form.setNear(latitude: place.latitude, longitude: place.longitude, label: place.label);
    setState(() {
      _status = _LookupStatus.idle;
      _results = const [];
    });
  }

  @override
  Widget build(BuildContext context) {
    final form = widget.form;
    final reading = widget.reading;
    final scheme = context.colorScheme;
    final label = form.nearLabel;
    final hasAny = !form.latitude.isEmpty || !form.longitude.isEmpty || !form.radius.isEmpty;
    final latitudeError = reading.latitudeError;
    final longitudeError = reading.longitudeError;
    final radiusError = reading.radiusError;
    final messageStyle = context.textTheme.bodySmall;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        AdvancedFieldLabel(context.t.skylab_adv_near),
        AdvancedNote(context.t.skylab_adv_near_note),
        const SizedBox(height: 4),
        TextField(
          key: const Key('skylab_adv_near_query'),
          controller: _query,
          textInputAction: TextInputAction.search,
          onSubmitted: (_) => unawaited(_lookUp()),
          onTapOutside: (_) => FocusManager.instance.primaryFocus?.unfocus(),
          decoration: advancedInputDecoration(
            context,
            label: context.t.skylab_adv_near_query,
            suffixIcon: IconButton(
              key: const Key('skylab_adv_near_lookup'),
              icon: const Icon(Icons.search),
              tooltip: context.t.skylab_adv_near_lookup,
              onPressed: () => unawaited(_lookUp()),
            ),
          ),
        ),
        if (_status == _LookupStatus.searching)
          const Padding(
            padding: EdgeInsets.only(top: 8),
            child: LinearProgressIndicator(key: Key('skylab_adv_near_searching')),
          ),
        if (_status == _LookupStatus.failed)
          Semantics(
            liveRegion: true,
            child: Padding(
              padding: const EdgeInsets.only(top: 8),
              child: Text(
                context.t.skylab_adv_near_lookup_failed,
                key: const Key('skylab_adv_near_lookup_failed'),
                style: messageStyle?.copyWith(color: scheme.error),
              ),
            ),
          ),
        if (_status == _LookupStatus.nothingFound)
          Semantics(
            liveRegion: true,
            child: Padding(
              padding: const EdgeInsets.only(top: 8),
              child: Text(
                context.t.skylab_adv_near_no_results,
                key: const Key('skylab_adv_near_no_results'),
                style: messageStyle?.copyWith(color: scheme.onSurfaceVariant),
              ),
            ),
          ),
        for (final (index, place) in _results.take(_resultsShown).indexed)
          ListTile(
            key: Key('skylab_adv_near_result_$index'),
            contentPadding: EdgeInsets.zero,
            leading: const Icon(Icons.place_outlined),
            title: Text(place.name),
            subtitle: place.detail.isEmpty ? null : Text(place.detail),
            onTap: () => _pick(place),
          ),
        if (label.isNotEmpty)
          Padding(
            padding: const EdgeInsets.only(top: 8),
            child: Text(
              context.t.skylab_adv_near_selected(place: label),
              key: const Key('skylab_adv_near_selected'),
              style: context.textTheme.bodyMedium,
            ),
          ),
        const SizedBox(height: 12),
        AdvancedSideBySide(
          first: AdvancedNumberField(
            key: const Key('skylab_adv_near_latitude'),
            controller: form.latitude.controller,
            label: context.t.skylab_adv_near_latitude,
            errorText: latitudeError == null ? null : inputErrorText(context, latitudeError),
            keyboardType: advancedNumberKeyboard(punctuation: true),
          ),
          second: AdvancedNumberField(
            key: const Key('skylab_adv_near_longitude'),
            controller: form.longitude.controller,
            label: context.t.skylab_adv_near_longitude,
            errorText: longitudeError == null ? null : inputErrorText(context, longitudeError),
            keyboardType: advancedNumberKeyboard(punctuation: true),
          ),
        ),
        const SizedBox(height: 12),
        AdvancedNumberField(
          key: const Key('skylab_adv_near_radius'),
          controller: form.radius.controller,
          label: context.t.skylab_adv_near_radius,
          errorText: radiusError == null ? null : inputErrorText(context, radiusError),
        ),
        if (hasAny)
          Align(
            alignment: AlignmentDirectional.centerStart,
            child: TextButton(
              key: const Key('skylab_adv_near_clear'),
              onPressed: form.clearNear,
              child: Text(context.t.skylab_adv_near_clear),
            ),
          ),
      ],
    );
  }
}
