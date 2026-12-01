#!/usr/bin/env bash
# Describes what an upstream Immich release means for SkyLab Photos, as Markdown on stdout.
#
# Usage: report.sh <new-upstream-tag>      (the tag must already be fetched)
#
# Covers: the release notes, whether the release stays within the server compatibility
# baseline, what changed for the mobile app, whether upstream touched files the fork hooks
# into, whether the search and partner APIs used by SL-001 changed, and what a trial merge
# into the current branch would conflict on. It changes nothing.
set -euo pipefail

new="${1:?upstream tag, e.g. v3.4.3}"
root="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
cd "$root"
. skylab/upstream/baseline.env

current="v$(sed -n 's/^version: *\([0-9]*\.[0-9]*\.[0-9]*\).*/\1/p' mobile/pubspec.yaml)"
git rev-parse -q --verify "$new^{commit}" > /dev/null || { echo "report: $new is not fetched" >&2; exit 1; }
git rev-parse -q --verify "$current^{commit}" > /dev/null || { echo "report: $current is not fetched" >&2; exit 1; }

minor_of() { sed -E 's/^v?([0-9]+\.[0-9]+)\..*/\1/' <<< "$1"; }
if [ "$(minor_of "$new")" = "$(minor_of "$SKYLAB_SERVER_BASELINE")" ]; then
  verdict="**Within the compatibility baseline** (server $SKYLAB_SERVER_BASELINE): a patch release in the same line. It may be merged once validation passes."
else
  verdict="**Outside the compatibility baseline** (server $SKYLAB_SERVER_BASELINE). Do not merge until the server has been upgraded and \`skylab/upstream/baseline.env\` has been changed on purpose."
fi

echo "## Upstream Immich $new (the app is on $current)"
echo
echo "$verdict"
echo
echo "### Release notes"
echo
if command -v gh > /dev/null && notes="$(gh api "repos/immich-app/immich/releases/tags/$new" --jq '.body' 2> /dev/null)"; then
  printf '%s\n' "$notes" | head -c 6000
  echo
else
  echo "_Release notes could not be fetched. See https://github.com/immich-app/immich/releases/tag/${new}_"
fi
echo
echo "### Changes that matter to the mobile app"
echo
echo '```'
git diff --stat "$current" "$new" -- mobile i18n/en.json open-api/immich-openapi-specs.json native | tail -25
echo '```'
echo
echo "### Upstream changes to files the fork hooks into"
echo
touched="$(grep -v '^#' skylab/upstream/hooks.txt | grep -v '^$' | while read -r file; do
  git diff --quiet "$current" "$new" -- "$file" || echo "- \`$file\`"
done)"
if [ -n "$touched" ]; then
  echo "$touched"
  echo
  echo "Re-check the \`SKYLAB\` markers in these files after merging."
else
  echo "None."
fi
echo
echo "### Search and partner API (SL-001)"
echo
api_files=(server/src/dtos/search.dto.ts server/src/services/search.service.ts server/src/repositories/search.repository.ts server/src/dtos/partner.dto.ts server/src/services/partner.service.ts server/src/utils/asset.util.ts)
changed_api="$(for file in "${api_files[@]}"; do git diff --quiet "$current" "$new" -- "$file" || echo "- \`$file\`"; done)"
if [ -n "$changed_api" ]; then
  echo "$changed_api"
  echo
  if git diff "$current" "$new" -- server/src/dtos/search.dto.ts | grep -E '^\+' | grep -q -i -E 'ownerId|ownerIds|userIds'; then
    echo "**The search DTO gained an owner or user field.** A server-side owner filter may now exist: see \"Future server proposal\" in \`docs/skylab/partner-search.md\`."
  else
    echo "No owner or user filter was added to the search DTO, so SL-001 still filters on the device."
  fi
else
  echo "Unchanged."
fi
echo
echo "### Trial merge into $(git rev-parse --abbrev-ref HEAD)"
echo
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "_Skipped: the working tree has uncommitted changes._"
else
  if git merge --no-commit --no-ff "$new" > /dev/null 2>&1; then
    echo "Merges cleanly."
  else
    # Upstream workflows are deleted on the skylab branches: those conflicts resolve themselves.
    conflicts="$(git diff --name-only --diff-filter=U | grep -v '^\.github/workflows/' || true)"
    if [ -n "$conflicts" ]; then
      echo "Conflicts that need a person:"
      echo
      sed 's/^/- `/; s/$/`/' <<< "$conflicts"
    else
      echo "Merges cleanly apart from upstream workflow files, which \`integrate.sh\` removes."
    fi
  fi
  git merge --abort > /dev/null 2>&1 || git reset --quiet --merge
fi
