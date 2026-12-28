#!/usr/bin/env bash
# Run the simulator tests of the real app, one at a time, against whichever server answers on
# the test address: the test server (./up.sh) or the rehearsal of an upgrade (./rehearse.sh).
#
#   ./ui-tests.sh                      the whole set a release needs (regression three times)
#   ./ui-tests.sh signout regression   only these, in this order
#   SKYLAB_UI_LOGS=/some/dir ./ui-tests.sh ...     where the logs go (default: .state/ui-logs)
#   SKYLAB_SIMULATOR="SkyLab Photos Test"          the simulator, by name (this is the default)
#
# Before each test the expected results are computed again from the server (regression changes
# what the server holds, and three cases depend on the day) and the app is removed from the
# simulator, so every test starts signed out and empty. Never run two of these at once, or one
# next to `flutter test`: they wait for the flutter tool's lock.
set -uo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

MOBILE_DIR="$(cd "${TEST_ENV_DIR}/../../mobile" && pwd)"
PYTHON="${TEST_ENV_DIR}/.venv/bin/python3"
[[ -x "${PYTHON}" ]] || PYTHON="python3"
LOGS="${SKYLAB_UI_LOGS:-${TEST_ENV_DIR}/.state/ui-logs}"
SIMULATOR="${SKYLAB_SIMULATOR:-SkyLab Photos Test}"

tests=("$@")
if [[ ${#tests[@]} -eq 0 ]]; then
  tests=(features saved_search relevance performance locate signout partner_search regression regression regression)
fi
for name in "${tests[@]}"; do
  if [[ ! -f "${MOBILE_DIR}/integration_test/skylab/${name}_ui_test.dart" ]]; then
    echo "!! no such test: integration_test/skylab/${name}_ui_test.dart" >&2
    exit 2
  fi
done

udid="$(xcrun simctl list devices -j | SIMULATOR="${SIMULATOR}" python3 -c '
import json, os, sys
for devices in json.load(sys.stdin)["devices"].values():
    for device in devices:
        if device["name"] == os.environ["SIMULATOR"] and device.get("isAvailable", True):
            print(device["udid"]); sys.exit(0)
')"
if [[ -z "${udid}" ]]; then
  echo "!! no simulator named '${SIMULATOR}'" >&2
  exit 1
fi
xcrun simctl bootstatus "${udid}" -b >/dev/null

version="$(curl -fsS -m 5 "${SERVER_URL}/api/server/version" | python3 -c 'import json,sys; v=json.load(sys.stdin); print("%d.%d.%d" % (v["major"], v["minor"], v["patch"]))')" || {
  echo "!! no server answers on ${SERVER_URL}: ./up.sh or ./rehearse.sh up vX.Y.Z first" >&2
  exit 1
}
mkdir -p "${LOGS}"
echo ">> server v${version}, simulator ${SIMULATOR} (${udid}), logs in ${LOGS}"

failed=0
run=0
for name in "${tests[@]}"; do
  run=$((run + 1))
  log="${LOGS}/v${version}-$(printf '%02d' "${run}")-${name}.log"
  if ! (cd "${TEST_ENV_DIR}" && "${PYTHON}" expectations.py --quiet >"${log}.expectations" 2>&1 \
    && "${PYTHON}" e2e-defines.py >"${TEST_ENV_DIR}/.state/e2e-defines.json"); then
    echo "FAIL ${name}: the expected results could not be computed, see ${log}.expectations"
    failed=$((failed + 1))
    continue
  fi
  # The performance test also takes the server away for a while: that needs count-proxy.py
  # between the app and the server (python3 count-proxy.py &). Without it that part is left out.
  # The locate test (View in timeline) reports the requests of each step when the proxy is there.
  if [[ "${name}" == performance || "${name}" == locate ]] && curl -fsS -m 2 "http://127.0.0.1:2290/__count?keep=1" >/dev/null 2>&1; then
    sed -i '' 's#"SKYLAB_E2E_SERVER": "http://127.0.0.1:[0-9]*"#"SKYLAB_E2E_SERVER": "http://127.0.0.1:2290"#' "${TEST_ENV_DIR}/.state/e2e-defines.json"
  fi
  xcrun simctl uninstall "${udid}" app.futo.immich.debug >/dev/null 2>&1 || true
  started=$(date +%s)
  if (cd "${MOBILE_DIR}" && MISE_YES=1 mise exec -- flutter test "integration_test/skylab/${name}_ui_test.dart" \
    -d "${udid}" --dart-define-from-file="${TEST_ENV_DIR}/.state/e2e-defines.json") >"${log}" 2>&1; then
    result="PASS"
  else
    result="FAIL"
    failed=$((failed + 1))
  fi
  echo "${result} ${name} ($(( $(date +%s) - started )) s): $(grep -E '^[0-9:]+ \+[0-9]+' "${log}" | tail -1 | cut -c1-120)"
done

echo ">> ${failed} of ${#tests[@]} failed (server v${version})"
[[ ${failed} -eq 0 ]]
