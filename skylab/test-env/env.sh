# shellcheck shell=bash
# Sourced by up.sh / down.sh / reset.sh. Not meant to be run directly.
#
# Every docker call is pinned to the dedicated Colima profile with an explicit
# `--context` flag, so the active docker context (which belongs to another
# project) is never used and never changed.
#
# DOCKER_CONTEXT is deliberately NOT exported, and is removed from the
# environment of every colima call: `colima stop` runs
# `docker context rm --force colima-immich-test`, and if DOCKER_CONTEXT names
# that context docker treats it as the current one and resets the configured
# active context to `default`.

TEST_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COLIMA_PROFILE="immich-test"
DOCKER_CTX="colima-${COLIMA_PROFILE}"
COMPOSE_PROJECT="skylab-immich-test"
unset DOCKER_CONTEXT DOCKER_HOST

# shellcheck disable=SC1091
set -a; . "${TEST_ENV_DIR}/.env"; set +a
SERVER_URL="http://127.0.0.1:${IMMICH_HOST_PORT:-2283}"

# Safety net: whatever happens in a script, the active docker context must be
# the same at exit as it was at start. Restores it (loudly) if it is not.
ACTIVE_CONTEXT_AT_START="$(docker context show 2>/dev/null || true)"
restore_active_context() {
  local now
  now="$(docker context show 2>/dev/null || true)"
  if [[ -n "${ACTIVE_CONTEXT_AT_START}" && "${now}" != "${ACTIVE_CONTEXT_AT_START}" ]]; then
    echo "!! active docker context changed from '${ACTIVE_CONTEXT_AT_START}' to '${now}'; restoring it" >&2
    docker context use "${ACTIVE_CONTEXT_AT_START}" >/dev/null
  fi
}
trap restore_active_context EXIT

dk() {
  docker --context "${DOCKER_CTX}" "$@"
}

dc() {
  dk compose --project-directory "${TEST_ENV_DIR}" -f "${TEST_ENV_DIR}/docker-compose.yml" "$@"
}

colima_safe() {
  env -u DOCKER_CONTEXT -u DOCKER_HOST colima "$@"
}

ensure_colima() {
  if ! colima_safe status --profile "${COLIMA_PROFILE}" >/dev/null 2>&1; then
    echo ">> starting Colima profile '${COLIMA_PROFILE}' (active docker context is left alone)"
    # --activate=false: do NOT switch the active docker context.
    colima_safe start --profile "${COLIMA_PROFILE}" --cpu 4 --memory 5 --disk 30 --activate=false
  fi
  if ! docker context inspect "${DOCKER_CTX}" >/dev/null 2>&1; then
    echo "!! docker context ${DOCKER_CTX} is missing" >&2
    exit 1
  fi
}

wait_for_server() {
  echo ">> waiting for ${SERVER_URL}/api/server/ping"
  for _ in $(seq 1 180); do
    if curl -fsS -m 3 "${SERVER_URL}/api/server/ping" 2>/dev/null | grep -q pong; then
      echo ">> server is up: ${SERVER_URL}"
      return 0
    fi
    sleep 2
  done
  echo "!! server did not answer within 6 minutes; check: docker --context ${DOCKER_CTX} logs skylab-immich-server" >&2
  return 1
}
