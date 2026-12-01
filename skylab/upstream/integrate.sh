#!/usr/bin/env bash
# Starts the integration of an upstream Immich release into SkyLab Photos.
#
# Usage: skylab/upstream/integrate.sh <upstream-tag> [--push] [--pr]
#
#   Creates the branch skylab/upstream/<tag> from the current skylab/main and merges the
#   upstream tag into it. Upstream's own workflows are removed again (the fork does not run
#   them). Real conflicts are left in the working tree for a person to resolve.
#   --push  pushes the branch when the merge is clean
#   --pr    also opens a pull request into skylab/main; SkyLab CI validates it
#
# Nothing is merged into skylab/main here: that happens through the pull request.
set -euo pipefail

tag="${1:?upstream tag, e.g. v3.4.3}"; shift
push=0 pr=0
for option in "$@"; do
  case "$option" in
    --push) push=1 ;;
    --pr) push=1; pr=1 ;;
    *) echo "integrate: unknown option $option" >&2; exit 2 ;;
  esac
done

root="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
cd "$root"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "integrate: commit or stash your changes first" >&2; exit 1; }

upstream_url="https://github.com/immich-app/immich.git"
git fetch --quiet --no-tags "$upstream_url" "refs/tags/$tag:refs/tags/$tag"
git fetch --quiet origin skylab/main

branch="skylab/upstream/$tag"
git checkout -B "$branch" origin/skylab/main

report="$(mktemp)"
skylab/upstream/report.sh "$tag" > "$report" || true

if ! git merge --no-ff --no-commit "$tag" > /dev/null 2>&1; then
  echo "integrate: resolving upstream workflow files"
fi
# The fork runs only its own skylab-* workflows.
upstream_workflows="$(git ls-files --cached --others .github/workflows | grep -v '/skylab-' | sort -u || true)"
if [ -n "$upstream_workflows" ]; then
  xargs git rm -q -f --ignore-unmatch -- <<< "$upstream_workflows" > /dev/null 2>&1 || true
  xargs rm -f -- <<< "$upstream_workflows"
fi

conflicts="$(git diff --name-only --diff-filter=U || true)"
if [ -n "$conflicts" ]; then
  echo "integrate: these files conflict and need resolving by hand on branch $branch:"
  sed 's/^/  /' <<< "$conflicts"
  echo "integrate: resolve them, run the checks in CLAUDE.md, commit, then push and open a pull request."
  echo "integrate: the report is in $report"
  exit 3
fi

git commit -q -m "chore(skylab): merge upstream Immich $tag" -m "Integration branch created by skylab/upstream/integrate.sh."
echo "integrate: merged $tag into $branch"

if [ "$push" -eq 1 ]; then
  git push -u origin "$branch"
fi
if [ "$pr" -eq 1 ]; then
  gh pr create --base skylab/main --head "$branch" --title "Upstream Immich $tag" --body-file "$report"
fi
echo "integrate: report: $report"
