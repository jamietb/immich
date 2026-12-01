#!/usr/bin/env bash
# Start (or create) the disposable Immich test server.
#   ./up.sh            start Colima profile `immich-test` if needed, then the stack
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

ensure_colima
dc up -d --remove-orphans
wait_for_server
dc ps
echo
echo "Next: python3 ${TEST_ENV_DIR}/seed.py   (only needed on a fresh/reset server)"
