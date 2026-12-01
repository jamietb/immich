#!/usr/bin/env bash
# Stop the test server. Data (volumes) is kept.
#   ./down.sh          stop + remove containers, keep volumes and the Colima VM
#   ./down.sh --vm     also stop the Colima profile `immich-test` (frees its 5 GB RAM)
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

if colima_safe status --profile "${COLIMA_PROFILE}" >/dev/null 2>&1; then
  dc down --remove-orphans
else
  echo ">> Colima profile '${COLIMA_PROFILE}' is not running; nothing to stop"
fi

if [[ "${1:-}" == "--vm" ]]; then
  echo ">> stopping Colima profile '${COLIMA_PROFILE}'"
  colima_safe stop --profile "${COLIMA_PROFILE}"
fi
