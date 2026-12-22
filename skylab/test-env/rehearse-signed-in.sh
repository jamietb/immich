#!/usr/bin/env bash
# The server is upgraded under an app that is signed in: what a phone in use goes through.
#
#   ./rehearse-signed-in.sh v4.0.1
#
#   1. On the test server (baseline; this script starts it): the app is installed afresh on
#      the simulator, signs in and syncs. It is left signed in.
#   2. The test server is stopped; a fresh copy of its data (with the app's session and its
#      sync checkpoints in it) is started as Immich v4.0.1 at the same address.
#   3. The same app starts again and must carry on: still signed in, the same library, a
#      change made on the newer server arrives, a search works.
#
# Both runs are mobile/integration_test/skylab/upgrade_ui_test.dart. Afterwards the rehearsal
# server is left running (./rehearse.sh down, then ./up.sh for the test server).
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

version="${1:-}"
if [[ ! "${version}" =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-rc\.[0-9]+)?$ ]]; then
  echo "usage: ./rehearse-signed-in.sh vX.Y.Z" >&2
  exit 2
fi

MOBILE_DIR="$(cd "${TEST_ENV_DIR}/../../mobile" && pwd)"
PYTHON="${TEST_ENV_DIR}/.venv/bin/python3"
[[ -x "${PYTHON}" ]] || PYTHON="python3"
LOGS="${SKYLAB_UI_LOGS:-${TEST_ENV_DIR}/.state/ui-logs}"
SIMULATOR="${SKYLAB_SIMULATOR:-SkyLab Photos Test}"
STATE="${TEST_ENV_DIR}/.state/upgrade.json"
mkdir -p "${LOGS}"

udid="$(xcrun simctl list devices -j | SIMULATOR="${SIMULATOR}" python3 -c '
import json, os, sys
for devices in json.load(sys.stdin)["devices"].values():
    for device in devices:
        if device["name"] == os.environ["SIMULATOR"] and device.get("isAvailable", True):
            print(device["udid"]); sys.exit(0)
')"
[[ -n "${udid}" ]] || { echo "!! no simulator named '${SIMULATOR}'" >&2; exit 1; }
xcrun simctl bootstatus "${udid}" -b >/dev/null

# `flutter test` removes the app from the simulator when a run ends, and its data with it. The
# first run keeps it (--no-uninstall): the second must find the app as a phone would have it.
phase() {
  local name="$1" log="${LOGS}/upgrade-${version}-$1.log" keep=()
  [[ "${name}" == "before" ]] && keep=(--no-uninstall)
  (cd "${TEST_ENV_DIR}" && "${PYTHON}" expectations.py --quiet >"${log}.expectations" 2>&1 \
    && "${PYTHON}" e2e-defines.py >"${TEST_ENV_DIR}/.state/e2e-defines.json")
  if (cd "${MOBILE_DIR}" && MISE_YES=1 mise exec -- flutter test integration_test/skylab/upgrade_ui_test.dart \
    -d "${udid}" ${keep[@]+"${keep[@]}"} --dart-define-from-file="${TEST_ENV_DIR}/.state/e2e-defines.json" \
    --dart-define=SKYLAB_UPGRADE_PHASE="${name}" --dart-define=SKYLAB_UPGRADE_STATE="${STATE}") >"${log}" 2>&1; then
    echo "PASS ${name}: $(grep -E '^SKYLAB_UPGRADE|flutter: SKYLAB_UPGRADE' "${log}" | tail -2 | tr '\n' ' ' | cut -c1-200)"
  else
    echo "FAIL ${name}: see ${log}"
    grep -E '^[0-9:]+ \+[0-9]+' "${log}" | tail -1 | cut -c1-200
    exit 1
  fi
}

echo ">> 1 of 3: the app signs in and syncs on the test server"
"${TEST_ENV_DIR}/rehearse.sh" down >/dev/null 2>&1 || true
"${TEST_ENV_DIR}/up.sh" >/dev/null
rm -f "${STATE}"
xcrun simctl uninstall "${udid}" app.futo.immich.debug >/dev/null 2>&1 || true
phase before

echo ">> 2 of 3: the server becomes Immich ${version}, on a fresh copy of the data"
"${TEST_ENV_DIR}/down.sh" >/dev/null
"${TEST_ENV_DIR}/rehearse.sh" drop >/dev/null
"${TEST_ENV_DIR}/rehearse.sh" up "${version}" >/dev/null
curl -fsS -m 5 "${SERVER_URL}/api/server/version"
echo

echo ">> 3 of 3: the same app starts again"
phase after
echo ">> the app carried on with Immich ${version}"
