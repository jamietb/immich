# shellcheck shell=bash
# Sourced by release.sh. Makes the App Store Connect API key available to fastlane
# without it ever being printed, committed or left on disk.
#
# The key is read from one of:
#   1. ASC_KEY_ID, ASC_ISSUER_ID and ASC_KEY_PATH already in the environment (CI), or
#   2. a generic-password item in the login keychain whose account is the key ID,
#      whose comment is the issuer ID and whose password is the base64 of the .p8 file.
#      Its service name is SKYLAB_ASC_KEYCHAIN_SERVICE (set it in skylab/release/local.env).
#
# For case 2 the key is written to a new private folder for the duration of the
# script and removed on exit.

SKYLAB_ASC_TMP=""

skylab_asc_cleanup() {
  if [ -n "$SKYLAB_ASC_TMP" ] && [ -d "$SKYLAB_ASC_TMP" ]; then
    rm -f "$SKYLAB_ASC_TMP"/AuthKey_*.p8
    rmdir "$SKYLAB_ASC_TMP" 2> /dev/null || true
  fi
  SKYLAB_ASC_TMP=""
}

skylab_asc_load() {
  if [ -n "${ASC_KEY_ID:-}" ] && [ -n "${ASC_ISSUER_ID:-}" ] && [ -n "${ASC_KEY_PATH:-}" ]; then
    [ -r "$ASC_KEY_PATH" ] || { echo "asc-key: ASC_KEY_PATH is not readable" >&2; return 1; }
    export ASC_KEY_ID ASC_ISSUER_ID ASC_KEY_PATH
    return 0
  fi

  local service="${SKYLAB_ASC_KEYCHAIN_SERVICE:-uk.co.skylabcards.immich.asc-api-key}" attributes
  attributes="$(security find-generic-password -s "$service" 2> /dev/null)" || {
    echo "asc-key: no App Store Connect API key in the login keychain under service '$service'" >&2
    echo "asc-key: see docs/skylab/signing.md (\"App Store Connect API key\")" >&2
    return 1
  }
  ASC_KEY_ID="$(sed -n 's/^ *"acct"<blob>="\([A-Z0-9]*\)"$/\1/p' <<< "$attributes")"
  ASC_ISSUER_ID="$(sed -n 's/^ *"icmt"<blob>="\([0-9a-fA-F-]*\)"$/\1/p' <<< "$attributes")"
  if ! [[ "$ASC_KEY_ID" =~ ^[A-Z0-9]{10}$ ]] || ! [[ "$ASC_ISSUER_ID" =~ ^[0-9a-fA-F-]{36}$ ]]; then
    echo "asc-key: the keychain item has no key ID (account) or issuer ID (comment)" >&2
    return 1
  fi

  SKYLAB_ASC_TMP="$(mktemp -d "${TMPDIR:-/tmp}/skylab-asc.XXXXXX")"
  chmod 700 "$SKYLAB_ASC_TMP"
  ASC_KEY_PATH="$SKYLAB_ASC_TMP/AuthKey_$ASC_KEY_ID.p8"
  (
    umask 077
    # The time limit turns an unanswered Keychain prompt into a failure instead of a hang.
    perl -e 'alarm shift; exec @ARGV' 60 security find-generic-password -s "$service" -a "$ASC_KEY_ID" -w 2> /dev/null \
      | base64 -D > "$ASC_KEY_PATH"
  ) || { echo "asc-key: the key could not be read from the keychain (locked, or a prompt went unanswered)" >&2; return 1; }
  head -1 "$ASC_KEY_PATH" | grep -q -- '-----BEGIN PRIVATE KEY-----' || {
    echo "asc-key: the keychain item does not hold a .p8 private key" >&2
    return 1
  }
  export ASC_KEY_ID ASC_ISSUER_ID ASC_KEY_PATH
}
