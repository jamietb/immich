#!/usr/bin/env bash
# Runs "View in timeline" in the real app against a large library (SL-007):
# mobile/integration_test/skylab/locate_big_ui_test.dart.
#
#   ./big-locate.sh 150k <simulator id>
#
# Needs: ./up.sh, python3 big-library.py up <tier>, python3 count-proxy.py &
# The app is uninstalled first: the run starts with the first sync of that library. The lines
# starting "SKYLAB_LOCATE_BIG" are the result; the whole output is in .state/big-locate-last.log.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tier="${1:?tier, for example 150k}"
simulator="${2:?simulator id}"
settings="$here/.state/big-${tier}-defines.json"
[[ -f "$settings" ]] || { echo "!! no $settings: python3 big-library.py up $tier first" >&2; exit 1; }
xcrun simctl uninstall "$simulator" app.futo.immich.debug 2>/dev/null || true
cd "$here/../../mobile"
MISE_YES=1 mise exec -- flutter test integration_test/skylab/locate_big_ui_test.dart -d "$simulator" \
  --dart-define=SKYLAB_E2E_SERVER=http://127.0.0.1:2290 \
  --dart-define=SKYLAB_BIG_FILE="$settings" 2>&1 \
  | tee "$here/.state/big-locate-last.log" \
  | grep -E "SKYLAB_LOCATE_BIG|All tests passed|Some tests failed|Timed out|Error:|\[E\]" | cut -c1-2000
