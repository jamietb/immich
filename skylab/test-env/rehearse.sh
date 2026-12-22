#!/usr/bin/env bash
# Rehearse a server upgrade: run a newer Immich on a COPY of the test server's data, so that
# the app can be tested against it before the real server is upgraded. The test server's own
# data is only read. See "Rehearsing a server upgrade" in docs/skylab/upstream-maintenance.md.
#
#   ./rehearse.sh up v4.0.1   copy the data (first time only) and start Immich v4.0.1 on the copy
#   ./rehearse.sh down        stop the rehearsal server (its copy of the data is kept)
#   ./rehearse.sh drop        stop it and delete the copy (./rehearse.sh up copies afresh)
#   ./rehearse.sh ps | logs [service]
#
# The rehearsal server answers on the test server's address, so the manifest, the expectations
# and the simulator tests work unchanged. Only one of the two can run: stop the test server
# first (./down.sh), and stop the rehearsal (./rehearse.sh down) before ./up.sh.
#
# An upgrade is one-way: the newer server migrates the database of the copy. The copy is made
# from the test server's volumes as they are, so do what depends on the day (seed_extras.py,
# which refuses any server but the baseline) on the test server BEFORE copying.
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

REHEARSAL_PROJECT="skylab-immich-rehearsal"
COPIED_VOLUMES=(upload-data db-data model-cache)

# The compose file needs the version for `up` only; every other command gets a placeholder.
rdc() {
  REHEARSAL_VERSION="${REHEARSAL_VERSION:-unused}" dk compose --project-name "${REHEARSAL_PROJECT}" \
    --project-directory "${TEST_ENV_DIR}" -f "${TEST_ENV_DIR}/docker-compose.rehearsal.yml" "$@"
}

running() {
  dk ps --format '{{.Names}}' | grep -E "$1" || true
}

case "${1:-}" in
  up)
    version="${2:-}"
    if [[ ! "${version}" =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-rc\.[0-9]+)?$ ]]; then
      echo "usage: ./rehearse.sh up vX.Y.Z" >&2
      exit 2
    fi
    ensure_colima
    if [[ -n "$(running '^skylab-immich-(server|ml|postgres|redis)$')" ]]; then
      echo "!! the test server is running; stop it first: ./down.sh" >&2
      exit 1
    fi
    for v in "${COPIED_VOLUMES[@]}"; do
      if ! dk volume inspect "${REHEARSAL_PROJECT}_${v}" >/dev/null 2>&1; then
        if ! dk volume inspect "${COMPOSE_PROJECT}_${v}" >/dev/null 2>&1; then
          echo "!! the test server has no volume ${COMPOSE_PROJECT}_${v}; create and seed it first (./up.sh, seed.py ...)" >&2
          exit 1
        fi
        echo ">> copying ${COMPOSE_PROJECT}_${v} to ${REHEARSAL_PROJECT}_${v}"
        # The labels make the volume the compose project's own, as if compose had created it.
        dk volume create \
          --label "com.docker.compose.project=${REHEARSAL_PROJECT}" \
          --label "com.docker.compose.volume=${v}" \
          "${REHEARSAL_PROJECT}_${v}" >/dev/null
        dk run --rm -v "${COMPOSE_PROJECT}_${v}:/from:ro" -v "${REHEARSAL_PROJECT}_${v}:/to" alpine \
          sh -c 'cp -a /from/. /to/ && du -sh /to | cut -f1'
      fi
    done
    export REHEARSAL_VERSION="${version}"
    rdc up -d --remove-orphans
    wait_for_server
    rdc ps
    echo
    curl -fsS -m 5 "${SERVER_URL}/api/server/version"
    echo
    echo "Rehearsal server ${version} is up on a copy of the test data. Next: python3 ${TEST_ENV_DIR}/expectations.py"
    ;;
  down)
    if colima_safe status --profile "${COLIMA_PROFILE}" >/dev/null 2>&1; then
      rdc down --remove-orphans
    else
      echo ">> Colima profile '${COLIMA_PROFILE}' is not running; nothing to stop"
    fi
    ;;
  drop)
    ensure_colima
    rdc down --remove-orphans
    for v in "${COPIED_VOLUMES[@]}" cache-data; do
      if dk volume inspect "${REHEARSAL_PROJECT}_${v}" >/dev/null 2>&1; then
        dk volume rm "${REHEARSAL_PROJECT}_${v}" >/dev/null
        echo ">> removed volume ${REHEARSAL_PROJECT}_${v}"
      fi
    done
    ;;
  ps)
    rdc ps
    ;;
  logs)
    shift
    rdc logs "$@"
    ;;
  *)
    echo "usage: ./rehearse.sh up vX.Y.Z | down | drop | ps | logs [service]" >&2
    exit 2
    ;;
esac
