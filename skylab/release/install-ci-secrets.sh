#!/usr/bin/env bash
# One-time: gives the "SkyLab Release" workflow on GitHub what it needs to sign and upload.
# Run it yourself on the Mac that holds the Apple Distribution certificate. Nothing is printed
# or written to the repository; values go straight into the `testflight` environment's secrets.
#
#   skylab/release/install-ci-secrets.sh --key ~/Downloads/AuthKey_XXXXXXXXXX.p8 --issuer <issuer-id> --p12 <exported.p12>
#
#   --key     an App Store Connect API key with the App Manager role (it must be able to create
#             provisioning profiles; the Developer role is not enough)
#   --issuer  the issuer ID shown above the keys in App Store Connect
#   --p12     the Apple Distribution certificate and private key, exported from Keychain Access
#             (you are asked for its export password)
#
# The workflow can then release from GitHub. Releases from the Mac (release.sh) do not need this.
set -euo pipefail

key="" issuer="" p12=""
while [ $# -gt 0 ]; do
  case "$1" in
    --key) key="${2:-}"; shift 2 ;;
    --issuer) issuer="${2:-}"; shift 2 ;;
    --p12) p12="${2:-}"; shift 2 ;;
    *) echo "install-ci-secrets: unknown option $1" >&2; exit 2 ;;
  esac
done
[ -r "$key" ] && [ -n "$issuer" ] && [ -r "$p12" ] || { sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }

[[ "$(basename "$key")" =~ ^AuthKey_([A-Z0-9]{10})\.p8$ ]] || { echo "install-ci-secrets: the key file must be named AuthKey_<key ID>.p8" >&2; exit 1; }
key_id="${BASH_REMATCH[1]}"
head -1 "$key" | grep -q -- '-----BEGIN PRIVATE KEY-----' || { echo "install-ci-secrets: $key is not a private key" >&2; exit 1; }
[[ "$issuer" =~ ^[0-9a-fA-F-]{36}$ ]] || { echo "install-ci-secrets: the issuer ID is a UUID" >&2; exit 1; }

repo="$(gh repo view --json nameWithOwner --jq .nameWithOwner)"
read -r -s -p "Export password of $(basename "$p12"): " p12_password; echo
openssl pkcs12 -in "$p12" -nokeys -passin "pass:$p12_password" -legacy > /dev/null 2>&1 \
  || openssl pkcs12 -in "$p12" -nokeys -passin "pass:$p12_password" > /dev/null 2>&1 \
  || { echo "install-ci-secrets: that password does not open the .p12" >&2; exit 1; }

set_secret() { gh secret set "$1" --repo "$repo" --env testflight; }
printf '%s' "$key_id" | set_secret ASC_KEY_ID
printf '%s' "$issuer" | set_secret ASC_ISSUER_ID
base64 < "$key" | tr -d '\n' | set_secret ASC_KEY_P8_BASE64
base64 < "$p12" | tr -d '\n' | set_secret IOS_DIST_CERT_P12_BASE64
printf '%s' "$p12_password" | set_secret IOS_DIST_CERT_PASSWORD
p12_password=""

echo "install-ci-secrets: five secrets are set in the testflight environment of $repo."
echo "install-ci-secrets: delete the downloaded .p8 and the exported .p12 now; GitHub holds the only other copy."
