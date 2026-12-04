# SkyLab Photos – signing and identity

No secret is stored in this repository. Identifiers below are public by nature (they are inside
every signed app).

## Identifiers

All defined in `mobile/ios/Skylab.xcconfig`, which `Signing.xcconfig` includes before the optional
per-developer `Signing.local.xcconfig`.

| What | Release | Debug / Profile |
|---|---|---|
| Team | `Q748253SQP` (SkyLab Industries Ltd) | same |
| App bundle ID | `uk.co.skylabcards.immich` | `uk.co.skylabcards.immichdev.debug` / `.profile` |
| Share extension | `uk.co.skylabcards.immich.ShareExtension` | `…immichdev.debug.ShareExtension` / `.profile.ShareExtension` |
| Widget extension | `uk.co.skylabcards.immich.Widget` | `…immichdev.debug.Widget` / `.profile.Widget` |
| App Group | `group.uk.co.skylabcards.immich` | `group.uk.co.skylabcards.immich.debug` / `.profile` |
| Display name | SkyLab Photos | SkyLab Debug / SkyLab Profile |
| URL scheme (deep links) | `skylabphotos://` | same |
| Share-sheet scheme | `ShareMedia-<bundle ID>` | same pattern |
| Background task IDs | `<bundle ID>.background.refreshUpload`, `.processingUpload` | same pattern |
| App icon set | `SkylabAppIcon` | same |

## How it stays apart from the official Immich app

| Shared between apps on one phone? | Official app | SkyLab Photos | Result |
|---|---|---|---|
| App container (database, settings, caches, backup state) | its own bundle ID | its own bundle ID | Separate |
| App Group container (share extension, widget) | `group.app.immich.share` | `group.uk.co.skylabcards.immich` | Separate |
| Keychain (login session, client certificate) | team `2W7AC6T8T5` | team `Q748253SQP` | Separate: keychain items are per team and app |
| `immich://` deep links | registered | **not** registered; uses `skylabphotos://` | The official app keeps its links |
| `my.immich.app` universal links | authorised for the official bundle ID | entitlement removed | Open the official app or Safari, as before |
| Background task identifiers | `app.alextran.immich.background.*` | derived from the fork's bundle ID | Separate |
| Notifications, photo permission, widgets | per app | per app | Separate |
| OAuth redirect `app.immich:///oauth-callback` | handled inside the login session | same | No clash: it is delivered to the session that started it, and must match the server's setting |

Nothing is read from the official app, so no login, database or backup setting is inherited.
Backup is off after a fresh install, as in upstream (`BackupConfig.enabled` defaults to false).

## Capabilities the App IDs need

| App ID | Capabilities |
|---|---|
| `uk.co.skylabcards.immich` | App Groups (`group.uk.co.skylabcards.immich`), Access Wi-Fi Information |
| `….ShareExtension`, `….Widget` | App Groups (same group) |

Push Notifications appears only in the Profile configuration's entitlements, which is not shipped.

## State on 1 December 2026: not yet registered

The identifiers above are **not registered with Apple yet**, and no signed build exists. What was
found on the build Mac:

- The team's **Apple Distribution certificate** is in the login keychain. Good.
- **Xcode has no Apple ID signed in**, so Xcode cannot register identifiers or create profiles.
- The **App Store Connect API key** in the login keychain has the Developer role. Apple accepts it
  for reading and for uploading builds, and refuses identifier registration with it (HTTP 403).
  That limit looks deliberate and was left alone.
- There is **no App Store Connect app** for the bundle ID. Apple has no API for creating one.

`uk.co.skylabcards.immich` is not used by any identifier or app in the team. Whether another team
holds it can only be learned by registering it; Apple rejects a taken ID at that moment.

### One-time setup (about 15 minutes, needs the account owner)

1. **Xcode → Settings → Accounts → +** : sign in with the SkyLab Apple ID.
2. On the Mac: `skylab/release/release.sh --build-only`
   Xcode registers the three App IDs and the App Group, turns on the capabilities, creates the
   profiles and produces a signed IPA in `mobile/build/skylab/`.
3. **App Store Connect → Apps → + → New App**: iOS, name `SkyLab Photos`, primary language
   English (U.K.), bundle ID `uk.co.skylabcards.immich`, SKU `skylab-photos-ios`, full access.
4. **App Store Connect → the app → TestFlight → Internal Testing → +**: group `SkyLab Internal`,
   tick **Enable automatic distribution**, add the testers.
5. On the Mac: `skylab/release/release.sh` builds, signs, validates, uploads, waits for Apple to
   process the build and tags `skylab-v3.4.2-001`.

`skylab/release/release.sh --check` says at any time which of these is still missing.

## App Store Connect API key

Used for uploads and TestFlight state. The release script reads it from the login keychain and
never prints it: a generic-password item whose *account* is the key ID, whose *comment* is the
issuer ID and whose *password* is the base64 of the `.p8` file. The item's service name is set in
`skylab/release/local.env` (not committed) as `SKYLAB_ASC_KEYCHAIN_SERVICE`; the default is
`uk.co.skylabcards.immich.asc-api-key`. For each use the key is written to a private temporary
folder and removed when the script exits.

Roles: **Developer** is enough to upload and to read processing state. Creating the tester group
or provisioning profiles through the API needs **App Manager**.

## Signing modes

| Where | Mode | Certificate | Profiles |
|---|---|---|---|
| Release from the Mac (`release.sh`) | Automatic | Apple Distribution, login keychain | Managed by Xcode through the signed-in account |
| Release on GitHub (`skylab-release.yml`) | Manual | The same certificate as a `.p12` in the `testflight` environment's secrets | Fetched, or created once, by fastlane with an App Manager API key |
| Simulator builds, CI validation | None | – | – |

GitHub releases need five secrets in the `testflight` environment.
`skylab/release/install-ci-secrets.sh --key AuthKey_<id>.p8 --issuer <issuer ID>` installs them. It
takes the one Apple Distribution identity from the login keychain itself (macOS asks for the login
password before releasing the private key) and protects it with a random password that only
GitHub receives. Until the secrets exist the workflow reports that credentials are missing and
builds nothing.

Every exported build sets `testFlightInternalTestingOnly`, so Apple refuses to offer it to
external testers or to the App Store.

Existing certificates, profiles and keys of other projects are not touched by any of this.

## Local gotchas

- **Signed builds need an unlocked screen.** Xcode keeps its account in a keychain that macOS
  locks with the screen. `xcodebuild -allowProvisioningUpdates` started against a locked screen
  fails with "No Accounts" and removes the account from Xcode's list; sign in to Xcode again if
  that happens. `release.sh` checks for this, and the lanes wait for an unlock before the archive
  and the export (set `SKYLAB_UNLOCK_WAIT_MINUTES`, default 60). Compiling in between does not
  need the account. Releases on GitHub do not depend on the Mac at all.

- Swift package downloads inside `xcodebuild` wait for a Keychain prompt about `github.com` that
  nobody answers when run from a script. The release lanes pass
  `-packageAuthorizationProvider netrc`. By hand, resolve once with:
  `xcodebuild -resolvePackageDependencies -workspace mobile/ios/Runner.xcworkspace -scheme Runner -clonedSourcePackagesDirPath mobile/build/ios/SourcePackages -packageAuthorizationProvider netrc`
- `mobile/ios/Podfile.lock` records CocoaPods 1.16.2. A newer CocoaPods rewrites that line; use the
  pinned `skylab/release/Gemfile`.
