#!/usr/bin/env bash
# Builds SkyLab Photos, uploads it to TestFlight and tags the release. Run it on the Mac that
# holds the team's Apple Distribution certificate.
#
#   skylab/release/release.sh               full release: checks, build, upload, wait, tag
#   skylab/release/release.sh --check       only check that a release can be made
#   skylab/release/release.sh --build-only  build and sign the IPA, upload nothing
#
# Options: --skip-tests   do not run analysis and unit tests first
#          --allow-dirty  build with uncommitted changes (never for a real release)
#          --notes FILE   use FILE as the TestFlight "What to Test" text
#
# What it needs is listed in docs/skylab/signing.md. In short:
#   * Xcode > Settings > Accounts signed in to the team (or SKYLAB_PROVISION_WITH_KEY=1 with an Admin API key)
#   * an App Store Connect API key (see skylab/release/asc-key.sh)
#   * the App Store Connect app record, created once on the website
set -euo pipefail

root="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
here="$root/skylab/release"
mode="release" run_tests=1 allow_dirty=0 notes_file=""
while [ $# -gt 0 ]; do
  case "$1" in
    --check) mode="check"; shift ;;
    --build-only) mode="build"; shift ;;
    --skip-tests) run_tests=0; shift ;;
    --allow-dirty) allow_dirty=1; shift ;;
    --notes) notes_file="${2:?--notes needs a file}"; shift 2 ;;
    -h|--help) sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "release: unknown option $1" >&2; exit 2 ;;
  esac
done

say() { printf '\n==> %s\n' "$*"; }
fail() { printf 'release: %s\n' "$*" >&2; exit 1; }

# The notes file is read again from mobile/ios (by the lane that sets "What to Test"), so it has
# to be an absolute path. Release 005 was started with a relative one: the tag and the GitHub
# release got the notes, TestFlight silently got none.
if [ -n "$notes_file" ]; then
  [ -f "$notes_file" ] || fail "--notes: $notes_file does not exist"
  notes_file="$(cd "$(dirname "$notes_file")" && pwd)/$(basename "$notes_file")"
fi

# Per-machine settings (keychain service name, tester group). Not committed.
if [ -f "$here/local.env" ]; then
  set -a; . "$here/local.env"; set +a
fi
. "$here/asc-key.sh"
work="$(mktemp -d "${TMPDIR:-/tmp}/skylab-release.XXXXXX")"
trap 'skylab_asc_cleanup; rm -rf "$work"' EXIT

export MISE_YES=1
# Pinned fastlane and CocoaPods (skylab/release/Gemfile.lock).
export BUNDLE_GEMFILE="$here/Gemfile"
export FASTLANE_SKIP_UPDATE_CHECK=1 FASTLANE_SKIP_DOCS=1
cd "$root"

# ---- What is being released -------------------------------------------------------------------
eval "$("$here/version.sh")"
say "SkyLab Photos $MARKETING_VERSION build $BUILD_NUMBER  ->  tag $RELEASE_TAG (previous: $PREVIOUS_TAG)"

# ---- Preflight ----------------------------------------------------------------------------------
[ "$(uname)" = "Darwin" ] || fail "releases are built on macOS"
command -v mise > /dev/null || fail "mise is not installed (brew install mise)"

branch="$(git rev-parse --abbrev-ref HEAD)"
case "$branch" in
  skylab/main|skylab/release) ;;
  *) [ "$mode" = "release" ] && fail "releases are cut from skylab/main or skylab/release, not $branch" ;;
esac
if [ "$allow_dirty" -eq 0 ] && [ -n "$(git status --porcelain)" ]; then
  fail "the working tree has uncommitted changes (commit them, or pass --allow-dirty for a trial build)"
fi
if [ "$mode" = "release" ]; then
  git fetch --quiet origin "$branch" || true
  if [ -n "$(git rev-list "HEAD..origin/$branch" 2> /dev/null)" ]; then fail "$branch is behind origin/$branch; pull first"; fi
  if [ -n "$(git rev-list "origin/$branch..HEAD" 2> /dev/null)" ]; then fail "$branch has commits that are not pushed; push first so the tag points at a public commit"; fi
fi

team="$(sed -n 's/^IMMICH_TEAM_ID *= *//p' "$root/mobile/ios/Skylab.xcconfig")"
if ! security find-identity -v -p codesigning | grep -q "Apple Distribution: .*($team)"; then
  fail "no Apple Distribution certificate for team $team in the keychain"
fi

if [ "${SKYLAB_PROVISION_WITH_KEY:-0}" != "1" ] && [ "${SKYLAB_SIGNING:-automatic}" = "automatic" ]; then
  # A locked screen locks the keychain that holds Xcode's account. xcodebuild then fails with
  # "No Accounts" and, worse, removes the account from Xcode's list. Never start in that state.
  if ioreg -n Root -d1 -a 2> /dev/null | grep -q CGSSessionScreenIsLocked; then
    fail "the Mac's screen is locked. Unlock it and keep it unlocked until the build is exported: Xcode's account cannot be read while it is locked. (docs/skylab/signing.md)"
  fi
  # Older Xcodes list the Apple ID itself; Xcode 27 lists an opaque account identifier.
  # Only a warning: the list is Xcode's private format, and xcodebuild is the real judge.
  if ! defaults read com.apple.dt.Xcode DVTDeveloperAccountManagerAppleIDLists 2> /dev/null | grep -q -E '@|identifier *='; then
    echo "release: warning: Xcode does not list a signed-in account. If signing fails with \"No Accounts\"," >&2
    echo "         open Xcode > Settings > Accounts and sign in to the team. (docs/skylab/signing.md)" >&2
  fi
fi

say "Installing release tools"
(cd mobile/ios && mise exec -- bundle install --quiet)

if [ "$mode" != "build" ]; then
  skylab_asc_load || fail "the App Store Connect API key is not available (docs/skylab/signing.md)"
  say "Checking App Store Connect"
  (cd mobile/ios && mise exec -- bundle exec fastlane ios skylab_preflight)
fi

if [ "$mode" = "check" ]; then
  say "Everything needed for a release is in place"
  exit 0
fi

# ---- Build inputs -------------------------------------------------------------------------------
say "Installing dependencies and generating code"
mise exec -- pnpm --filter immich-monorepo install --frozen-lockfile > /dev/null
mise run //mobile:install
mise run //mobile:codegen
# Tool updates may touch lock files; a release must not carry such drift.
git checkout -- mise.lock mobile/mise.lock 2> /dev/null || true

if [ "$run_tests" -eq 1 ]; then
  say "Analysing and testing"
  (cd mobile && mise exec -- dart analyze --fatal-infos && mise exec -- flutter test --reporter compact)
fi

if [ -z "$notes_file" ]; then
  notes_file="$work/notes.txt"
  "$here/notes.sh" "$PREVIOUS_TAG" HEAD > "$notes_file"
fi
say "Release notes"
cat "$notes_file"

say "Preparing the Xcode project"
(cd mobile && mise exec -- flutter build ios --config-only --release --no-codesign)

# ---- Build, sign, upload ------------------------------------------------------------------------
if [ "$mode" = "build" ]; then
  say "Building and signing (no upload)"
  (cd mobile/ios && mise exec -- bundle exec fastlane ios skylab_build "build_number:$BUILD_NUMBER")
  say "Signed IPA: mobile/build/skylab/SkyLabPhotos.ipa"
  exit 0
fi

say "Building, signing, validating and uploading to TestFlight"
(cd mobile/ios && mise exec -- bundle exec fastlane ios skylab_beta "build_number:$BUILD_NUMBER" "changelog_path:$notes_file")

# ---- Record the release -------------------------------------------------------------------------
say "Tagging $RELEASE_TAG"
git tag -a "$RELEASE_TAG" -m "SkyLab Photos $MARKETING_VERSION build $BUILD_NUMBER" -m "$(cat "$notes_file")"
git push origin "$RELEASE_TAG"
if command -v gh > /dev/null; then
  # Name the repository: in a fork gh otherwise picks the parent (upstream) repository.
  origin_repo="$(git remote get-url origin | sed -E 's#^(git@github\.com:|https://github\.com/)##; s#\.git$##')"
  gh release create "$RELEASE_TAG" --repo "$origin_repo" --title "SkyLab Photos $MARKETING_VERSION ($BUILD_NUMBER)" \
    --notes-file "$notes_file" --verify-tag \
    || echo "release: the GitHub release could not be created; the tag is pushed" >&2
fi

say "Released SkyLab Photos $MARKETING_VERSION build $BUILD_NUMBER to TestFlight as $RELEASE_TAG"
