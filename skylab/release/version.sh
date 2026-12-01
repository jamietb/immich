#!/usr/bin/env bash
# Works out the version of a SkyLab Photos release. Prints shell assignments:
#
#   MARKETING_VERSION=3.4.2          the upstream Immich version in mobile/pubspec.yaml
#   SEQUENCE=001                     the fork's release counter for that upstream version
#   BUILD_NUMBER=30402001            major*10^7 + minor*10^5 + patch*10^3 + sequence
#   RELEASE_TAG=skylab-v3.4.2-001
#   PREVIOUS_TAG=...                 the release before it, or the upstream tag for the first one
#
# Usage: version.sh [--tag skylab-vX.Y.Z-NNN]
#   With --tag the values are taken from that tag (it must match pubspec.yaml).
#   Without it the next free sequence for the current upstream version is used.
#
# The build number only ever grows: a newer upstream version sorts above every
# sequence of an older one, so App Store Connect always accepts it.
set -euo pipefail

root="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
tag=""
while [ $# -gt 0 ]; do
  case "$1" in
    --tag) tag="${2:-}"; shift 2 ;;
    *) echo "version.sh: unknown option $1" >&2; exit 2 ;;
  esac
done

marketing="$(sed -n 's/^version: *\([0-9]*\.[0-9]*\.[0-9]*\).*/\1/p' "$root/mobile/pubspec.yaml")"
[[ "$marketing" =~ ^([0-9]+)\.([0-9]+)\.([0-9]+)$ ]] || { echo "version.sh: no x.y.z version in mobile/pubspec.yaml" >&2; exit 1; }
major="${BASH_REMATCH[1]}" minor="${BASH_REMATCH[2]}" patch="${BASH_REMATCH[3]}"
if [ "$minor" -gt 99 ] || [ "$patch" -gt 99 ]; then
  echo "version.sh: minor and patch must be below 100 for the build number scheme" >&2
  exit 1
fi

existing="$(git -C "$root" tag --list "skylab-v${marketing}-[0-9][0-9][0-9]" | sort)"
if [ -n "$tag" ]; then
  [[ "$tag" =~ ^skylab-v([0-9]+\.[0-9]+\.[0-9]+)-([0-9]{3})$ ]] || { echo "version.sh: $tag is not skylab-vX.Y.Z-NNN" >&2; exit 1; }
  if [ "${BASH_REMATCH[1]}" != "$marketing" ]; then
    echo "version.sh: $tag does not match the app version $marketing in mobile/pubspec.yaml" >&2
    exit 1
  fi
  sequence="${BASH_REMATCH[2]}"
  previous="$(grep -v -x -F "$tag" <<< "$existing" | awk -v t="$tag" '$0 < t' | tail -1 || true)"
else
  last="$(tail -1 <<< "$existing")"
  if [ -n "$last" ]; then
    sequence="$(printf '%03d' $((10#${last##*-} + 1)))"
  else
    sequence="001"
  fi
  [ "$((10#$sequence))" -le 999 ] || { echo "version.sh: more than 999 releases for $marketing" >&2; exit 1; }
  tag="skylab-v${marketing}-${sequence}"
  previous="$last"
fi

if [ -z "$previous" ]; then
  # First fork release for this upstream version: compare with the newest earlier fork release, else upstream's tag.
  previous="$(git -C "$root" tag --list 'skylab-v*' --sort=-creatordate | grep -v -x -F "$tag" | head -1 || true)"
  [ -n "$previous" ] || previous="v${marketing}"
fi

echo "MARKETING_VERSION=$marketing"
echo "SEQUENCE=$sequence"
echo "BUILD_NUMBER=$((major * 10000000 + minor * 100000 + patch * 1000 + 10#$sequence))"
echo "RELEASE_TAG=$tag"
echo "PREVIOUS_TAG=$previous"
