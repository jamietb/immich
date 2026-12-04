#!/usr/bin/env bash
# Gives the "SkyLab Release" workflow on GitHub what it needs to sign and upload: an App Store
# Connect API key and the Apple Distribution identity. Run it on the Mac that holds that
# identity. Nothing is printed or written to the repository; the values go straight into the
# secrets of the `testflight` environment, which only skylab/main, skylab/release and
# skylab-v* tags can use.
#
#   skylab/release/install-ci-secrets.sh --key ~/Downloads/AuthKey_XXXXXXXXXX.p8 --issuer <issuer-id>
#   skylab/release/install-ci-secrets.sh --keychain-key
#
#   --key, --issuer  an App Store Connect API key file and the issuer ID shown above the keys in
#                    App Store Connect. Role App Manager: the workflow creates its own
#                    provisioning profiles the first time, which the Developer role may not do.
#   --keychain-key   use the key that release.sh uses (login keychain, see asc-key.sh) instead
#   --p12 FILE       use this exported .p12 (you are asked for its password) instead of taking
#                    the Apple Distribution identity from the login keychain
#
# Without --p12, macOS asks for the login keychain password before it releases the private key
# of the one Apple Distribution identity. Other identities are not touched.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(git -C "$here" rev-parse --show-toplevel)"
usage() { sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }
fail() { echo "install-ci-secrets: $*" >&2; exit 1; }

key="" issuer="" p12="" from_keychain=0
while [ $# -gt 0 ]; do
  case "$1" in
    --key) key="${2:-}"; shift 2 ;;
    --issuer) issuer="${2:-}"; shift 2 ;;
    --p12) p12="${2:-}"; shift 2 ;;
    --keychain-key) from_keychain=1; shift ;;
    *) usage ;;
  esac
done

if [ -f "$here/local.env" ]; then
  set -a; . "$here/local.env"; set +a
fi
. "$here/asc-key.sh"
work="$(mktemp -d "${TMPDIR:-/tmp}/skylab-ci-secrets.XXXXXX")"
chmod 700 "$work"
trap 'skylab_asc_cleanup; rm -rf "$work"' EXIT

# ---- API key ------------------------------------------------------------------------------------
if [ "$from_keychain" -eq 1 ]; then
  [ -z "$key$issuer" ] || fail "use either --keychain-key or --key with --issuer"
  skylab_asc_load || fail "no API key in the login keychain (docs/skylab/signing.md)"
  key="$ASC_KEY_PATH" key_id="$ASC_KEY_ID" issuer="$ASC_ISSUER_ID"
else
  { [ -r "$key" ] && [ -n "$issuer" ]; } || usage
  [[ "$(basename "$key")" =~ ^AuthKey_([A-Z0-9]{10})\.p8$ ]] || fail "the key file must be named AuthKey_<key ID>.p8"
  key_id="${BASH_REMATCH[1]}"
fi
head -1 "$key" | grep -q -- '-----BEGIN PRIVATE KEY-----' || fail "$key is not a private key"
[[ "$issuer" =~ ^[0-9a-fA-F-]{36}$ ]] || fail "the issuer ID is a UUID"

# ---- Signing identity ---------------------------------------------------------------------------
if [ -n "$p12" ]; then
  [ -r "$p12" ] || fail "cannot read $p12"
  read -r -s -p "Export password of $(basename "$p12"): " p12_password; echo
else
  team="$(sed -n 's/^IMMICH_TEAM_ID *= *//p' "$root/mobile/ios/Skylab.xcconfig")"
  sha1="$(security find-identity -v -p codesigning | sed -n "s/^ *[0-9]*) \([0-9A-F]\{40\}\) \"Apple Distribution: .*($team)\"\$/\1/p" | head -1)"
  [ -n "$sha1" ] || fail "no valid Apple Distribution identity for team $team in the keychain"
  p12="$work/distribution.p12"
  p12_password="$(openssl rand -base64 30 | tr -d '\n')"
  echo "install-ci-secrets: macOS now asks for your login keychain password to release the Apple Distribution private key."
  printf '%s\n' "$p12_password" | xcrun swift "$here/export-identity.swift" "$sha1" "$p12" \
    || fail "the Apple Distribution identity was not exported; nothing was changed on GitHub"
fi
openssl pkcs12 -in "$p12" -nokeys -passin "pass:$p12_password" -legacy > /dev/null 2>&1 \
  || openssl pkcs12 -in "$p12" -nokeys -passin "pass:$p12_password" > /dev/null 2>&1 \
  || fail "that password does not open the .p12"

# ---- GitHub -------------------------------------------------------------------------------------
repo="$(gh repo view --json nameWithOwner --jq .nameWithOwner)"
set_secret() { gh secret set "$1" --repo "$repo" --env testflight; }
printf '%s' "$key_id" | set_secret ASC_KEY_ID
printf '%s' "$issuer" | set_secret ASC_ISSUER_ID
base64 < "$key" | tr -d '\n' | set_secret ASC_KEY_P8_BASE64
base64 < "$p12" | tr -d '\n' | set_secret IOS_DIST_CERT_P12_BASE64
printf '%s' "$p12_password" | set_secret IOS_DIST_CERT_PASSWORD
p12_password=""

echo "install-ci-secrets: five secrets are set in the testflight environment of $repo."
echo "install-ci-secrets: if you passed a downloaded .p8 or an exported .p12, delete those files now."
