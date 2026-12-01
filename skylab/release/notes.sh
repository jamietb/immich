#!/usr/bin/env bash
# Writes release notes for a SkyLab Photos build: the fork's own changes since the previous release.
#
# Usage: notes.sh <previous-tag> <ref> [max-characters]
#
# Only first-parent history is listed, so an upstream merge shows as one line
# instead of hundreds of upstream commits. TestFlight's "What to Test" field
# takes at most 4000 characters, hence the limit.
set -euo pipefail

previous="${1:?previous tag}" ref="${2:?ref}" limit="${3:-3500}"
root="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"

if git -C "$root" rev-parse -q --verify "$previous^{commit}" > /dev/null; then
  range="$previous..$ref"
else
  range="$ref"
fi

body="$(git -C "$root" log --first-parent --format='- %s' "$range" | grep -v -E '^- (docs|ci|test|chore\(release\))' || true)"
[ -n "$body" ] || body="- Maintenance build (no app changes since $previous)"

{
  echo "Changes since $previous:"
  echo "$body"
} | head -c "$limit"
echo
