#!/usr/bin/env bash
# Runs the large-library probe (mobile/integration_test/skylab/big_library_probe_test.dart).
#
#   ./big-probe.sh 150k <simulator id> [parts] [checkout]
#
#   parts      first,start,scroll,jump,change (default: all). Without "first" the app keeps
#              what the run before left on the simulator.
#   checkout   the mobile/ folder to test (default: this repository's). Give the one of an
#              upstream checkout to measure unmodified Immich with the same probe.
#
# Needs: ./up.sh, python3 big-library.py up <tier>, python3 count-proxy.py &, python3 big-control.py &
# SKYLAB_BIG_PROFILE=1 adds what the main isolate spent the first sync on. SKYLAB_BIG_SLOW=1
# gives the app the Mac's efficiency cores only (`taskpolicy -b`), to see what a slower device
# does to the order of things; it is not a measurement of any device. SKYLAB_BIG_DEFINES adds
# --dart-define arguments, for example "--dart-define=SKYLAB_SYNC_BACKLOG_MB=100000".
# SKYLAB_BIG_COPY_DB=/path/app.sqlite copies the app's database there after the first sync.
# The whole output of the last run is in .state/big-probe-last.log.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tier="${1:?tier, for example 150k}"
simulator="${2:?simulator id}"
parts="${3:-first,start,scroll,jump,change}"
mobile="${4:-$here/../../mobile}"

python3 - "$here" "$tier" "$parts" <<'PY'
import json, os, sys
here, tier, parts = sys.argv[1:4]
settings = json.load(open(f"{here}/.state/big-{tier}-defines.json"))
settings["SKYLAB_BIG_PARTS"] = parts
settings["SKYLAB_BIG_CONTROL"] = "http://127.0.0.1:2292"
settings["SKYLAB_BIG_PROFILE"] = os.environ.get("SKYLAB_BIG_PROFILE", "")
settings["SKYLAB_BIG_STARTS"] = os.environ.get("SKYLAB_BIG_STARTS", "3")
settings["SKYLAB_BIG_COPY_DB"] = os.environ.get("SKYLAB_BIG_COPY_DB", "")
json.dump(settings, open(f"{here}/.state/big-probe.json", "w"), indent=1)
PY

if [[ ",$parts," == *",first,"* ]]; then
  xcrun simctl uninstall "$simulator" app.futo.immich.debug 2>/dev/null || true
fi
if [[ -n "${SKYLAB_BIG_SLOW:-}" ]]; then
  ( until pid=$(pgrep -f "/Runner.app/Runner" | head -1) && [[ -n "$pid" ]]; do sleep 1; done; taskpolicy -b -p "$pid" && echo "SKYLAB_BIG slow: efficiency cores only (pid $pid)" ) &
fi
cd "$mobile"
MISE_YES=1 mise exec -- flutter test integration_test/skylab/big_library_probe_test.dart -d "$simulator" \
  --dart-define=SKYLAB_E2E_SERVER=http://127.0.0.1:2290 \
  --dart-define=SKYLAB_BIG_FILE="$here/.state/big-probe.json" ${SKYLAB_BIG_DEFINES:-} 2>&1 \
  | tee "$here/.state/big-probe-last.log" \
  | grep -E "SKYLAB_BIG|All tests passed|Some tests failed|Timed out|Error:|\[E\]" | cut -c1-4000
