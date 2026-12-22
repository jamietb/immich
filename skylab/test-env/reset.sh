#!/usr/bin/env bash
# Wipe the test server's data and bring up a fresh, empty instance.
#   ./reset.sh         wipe uploads + database (keeps the ML model cache), start again
#   ./reset.sh --all   also wipe the ML model cache (models are re-downloaded)
# Afterwards run: python3 seed.py, then python3 seed_extras.py, python3 seed_saved.py and python3 expectations.py
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

ensure_colima

# -v here only removes the anonymous volumes attached to the containers (redis).
dc rm --force --stop -v
dc down --remove-orphans

volumes=("${COMPOSE_PROJECT}_upload-data" "${COMPOSE_PROJECT}_db-data" "${COMPOSE_PROJECT}_cache-data")
if [[ "${1:-}" == "--all" ]]; then
  volumes+=("${COMPOSE_PROJECT}_model-cache")
fi
for v in "${volumes[@]}"; do
  if dk volume inspect "$v" >/dev/null 2>&1; then
    dk volume rm "$v" >/dev/null
    echo ">> removed volume $v"
  fi
done

# The old manifest and expectations describe users/assets that no longer exist.
rm -f "${TEST_ENV_DIR}/.state/manifest.json" "${TEST_ENV_DIR}/.state/expectations.json"

dc up -d --remove-orphans
wait_for_server
echo
echo "Fresh server. Seed it with: python3 ${TEST_ENV_DIR}/seed.py   (then seed_extras.py, seed_saved.py and expectations.py)"
