# Developing Divergent

How the code is laid out and how to build, run and test it. The design lives in the spec ([AGENTS.md](AGENTS.md)).

## Layout

| Path | What it is |
| --- | --- |
| `App.tsx`, `src/` | The NSH UI (TSX): `src/ui/` is what the app adds to [nsh-ui](#the-component-library), `src/screens/` the places and Settings, `src/shell/` the Mac workspace, the phone stack and the menu bar, `src/agent.ts` the client of the space, `src/queue.ts` what waits to be sent |
| `test/` | The headless UI tests, one file per area of the app, since `nsh test` runs files side by side and a file's tests one after another; the scripted agent they share (`agent.ts`); and the screens some of them open in place of the app, such as `everything.tsx`, the app at a server that takes every change |
| `ext/divergent-native/tailcat/` | A Go module that pins tailcat (its `go.mod` and `go.sum`), from which `build.rs` builds libtailcat, the tunnel's C library, as a static library for each target, or a shared one for Android; and Tailscale's `derper`, for tests. The server builds the same module, so both ends of the tunnel are one version |
| `server/divergent-host/` | The host (Rust): runs the agent core on its own QuickJS VM and thread, with fetch and key substitution, SQLite, vault files, timers, artifact logic and codemode sandboxes. It depends on no UI and no app: who runs it gives it its files (`files::Files`), a key store (`secrets::use_store`) and what the device offers (`services::use_device`). The server runs it; the app only shares its runtime and photo code. With the `sealed` feature, which only the server turns on, it can encrypt a space at rest (`sealed.rs`): that takes SQLCipher in place of SQLite |
| `server/divergent-server/` | The server (Rust), one program in several roles: a space ([Run a space without the app](#run-a-space-without-the-app)), the manager in `src/manage/`, with the administrator's page in `src/manage/web/` (plain HTML, CSS and JavaScript, built into the program), and the commands that ask it ([Run a server](#run-a-server)) |
| `server/divergent-keeper/`, `server/divergent-key/` | The keeper (Rust), which starts a space and holds its key, and the few lines it shares with the space that keep a key in memory only. Both depend on nothing else here |
| `server/divergent-roster/` | The signed list of a space's devices, what a device signs, pairing codes, and sealing the space key to a device (Rust): what both ends have to do alike, with no network or storage in it |
| `server/divergent-tunnel/` | tailcat for the server (Rust): its `build.rs` builds the module above, and its source is the app's own wrapper, `ext/divergent-native/src/tunnel/tailcat.rs`, by path. A change to that file changes both |
| `server/systemd/` | The units of the manager and a space on Linux, the polkit rule that lets one start the other, `check.py`, which runs both under your own systemd, and `check-system.py`, which installs them for a moment ([The systemd unit](#the-systemd-unit)) |
| `server/bench/` | Measurements and longer tests of a space, with a scripted model ([its README](server/bench/README.md)) |
| `ext/divergent-native/` | The app's native module (Rust): this device's side of its space (`src/space/`: joining, the connection, the roster, unlocking, signing, with the keys in the Keychain or Keystore, and in `copy.rs` the sealed copy to read offline and the messages that wait), the code scanner, the secure key field (a native `NSSecureTextField`, secure `UITextField` or password `EditText`, so keys never reach JavaScript), device authentication |
| `core/` | The agent core (TypeScript on Pi Durable), bundled into `server/divergent-host/assets/agent.js`, which the host's `build.rs` compiles to the QuickJS bytecode it embeds; `core/catalog.json` is the [model catalog](docs/architecture/runtime.md#the-model-catalog), with its check and sync in `core/scripts/` |
| `relay/divergent-relay/` | The relay a household runs (Rust): a mailbox for sealed links and, beside Tailscale's `derper`, admission of tunnel keys, and the mailboxes of sealed notifications that devices collect (`src/push.rs`), which it hands to Apple for iPhones and iPads (`src/apple.rs`); handing on those of relays run by others waits on Open question 11 |
| `locales/` | The UI's text, one file per language (`en.json`, `zh.json`), shown with `t("key")` from `nsh/i18n`; the rules are in [docs/DESIGN.md](docs/DESIGN.md#language). `test/locales.test.ts` fails when a language lacks a text. Texts under `said` are the agent's: rebuild its bundle after changing their English. `reason` holds what device authentication says it is for, compiled into the native module; `host` holds the native module's errors, which the UI finds by their English, so word them the same in both places (`core/test/host_texts_test.ts` checks). Permission prompts are in `nsh.json` (`infoPlist`, and `infoPlistStrings` for Chinese) |
| `theme.json` | The design tokens of [docs/DESIGN.md](docs/DESIGN.md): nsh-ui's, then from `radius-xs` and `link` on the app's own, derived from them |
| `assets/fonts/` | Figtree, the app's typeface, with its license. The file names its family `Figtree Light` whatever the weight, so `font-sans` in `theme.json` does too |

## The component library

The UI is made of [nsh-ui](https://github.com/native-shell/nsh-ui). Screens import its components from `"nsh-ui"` and the
app's compositions from `src/ui/`; its [component index](https://github.com/native-shell/nsh-ui/blob/main/docs/components/README.md)
says what there is before anything new is written.

- **Its version follows NSH's.** NSH 0.11 takes nsh-ui 0.2.x, and each NSH line after it a line of its own
  ([NSH versions](https://github.com/native-shell/nsh-ui#nsh-versions)). Move both in one change.
- **`nsh.json` pins a commit of its main branch**, not `0.2.0`: the theme's `menu` colors and `menu-backdrop-blur` came after
  that release, which ignores them. Once a later 0.2.x is out, go back to releases with `nsh add nsh-ui@0.2`, which writes
  its requirement to `nsh.json` and its checksum to `nsh.lock`. To take another commit:
  `nsh add github:native-shell/nsh-ui --rev <commit>`. `nsh add` also reformats `nsh.json`: keep only the dependency's lines.
- **A new version of it is a new app.** It is Rust, compiled into the app, and every commit after a release calls itself by
  that release's version, so an app can't tell two apart (`nsh check` warns of it). `ota` therefore counts `nsh.lock` as native
  and refuses until the apps are released.

## Build and run

```sh
cd core && bun install && bun build.ts && cd ..   # bundle the agent core (rerun after changing core/)
nsh check && nsh build                            # type check and bundle the UI
nsh test                                          # the native module's cargo tests, then the headless UI tests
(cd server && cargo test)                         # the server's tests and the host's, sealed; with Go, and on Linux OpenSSL's headers
(cd server && cargo test -p divergent-host)       # the host as the app builds it, with plain files
nsh run                                           # the Mac app
nsh run --target ios                              # the iOS Simulator
nsh package --target android --abi arm64-v8a --run   # an APK, installed on the Android device connected by USB
nsh package --target macos --sign -               # Divergent.app, signed ad hoc (without --sign it is left unsigned)
```

The agent core's own checks, from `core/`:

```sh
bun run check                 # type check the core, its scripts and tests
bun test                      # the core's tests (core/test/*_test.ts, so nsh test leaves them to Bun)
bun run check:catalog         # the model catalog's rules; CATALOG_BASE=origin/main also checks "updated" moved forward
bun run sync:models           # refresh prices and limits from models.dev; --report and --new write the report files
```

The **Tests** workflow runs these on every pull request, unless it changes only docs or the shell helper: the UI's and the server's tests on Linux, and the native module's and the host's on a Mac, which the tunnel and the Keychain need. A pull request that changes nothing in `ext/`, `server/`, `relay/` or `locales/` runs the UI's only.

The **Catalog** workflow runs the check, the type check and the tests on every pull request that touches the catalog or its code. The **Models sync** workflow runs the sync every day at 00:00 UTC (or by hand). It opens or updates one pull request on the `models-sync` branch, and keeps one issue open listing recent upstream models the catalog lacks. Adding a model, renaming one or changing what a tier offers (a setup's model, thinking level or OpenRouter providers) is a hand edit to `core/catalog.json`: move `updated` forward, run the check, and rebuild the agent core. A model `pi-ai` doesn't know yet takes a `base`, a model it knows that it is called like. A System One model takes `"type": "classifier"` and no `maxTokens`; models.dev may not list it, and then its price is kept by hand.

The native module links tailcat, built with Go: install the Go toolchain (`go` fetches the version `tailcat/go.mod`
names). Without Go, build with `cargo build --no-default-features`, which leaves the tunnel out, or point
`DIVERGENT_TAILCAT_ARCHIVE` at a folder holding a prebuilt `libtailcat.a` for the target. The tunnel's tests start
`derper -dev` on loopback ports 3340 and 3478, as the server's do, so run the two one after the other. The tests of the app's client of a space (`src/space/`)
build the server's programs and run them, with a relay, on this machine.

Android needs the SDK with its `platform-tools`, `build-tools`, the platform of API 36 (`platforms;android-36`) and the NDK (`ANDROID_HOME`), JDK 17 (`JAVA_HOME`)
and `rustup target add aarch64-linux-android`. The APK goes to `.nsh/out/`, signed with the debug key unless `--keystore`
names another. `build.rs` builds the tunnel as a shared library with the NDK's compiler, for arm64 and x86-64, and puts it in
`ext/divergent-native/android/tailcat.aar`, which NSH packages and Git ignores. A 32-bit build has no tunnel and says so.
The few classes Rust can't define are Java, in `ext/divergent-native/android/src/`. After changing them run
`ext/divergent-native/android/build.sh`, which compiles them into the `alerts.jar` NSH packages, kept in the repository.
`--id dev.divergent.app.qa --name "Divergent QA"` packages a copy that installs beside the real app, with data of its own.
For iPhone and iPad also set `DIVERGENT_APP_ID=dev.divergent.app.qa`: the Notification Service extension, which `build.rs`
builds from `ext/divergent-native/ios/NotificationService/`, has to be named after the app. A build for a device takes two profiles, one for
each (`--profile`, twice). `simctl push` shows a notification without starting the extension; only one through Apple does.

### Run a space without the app

`divergent-server` opens one space in a folder of its own and speaks the [client protocol](docs/architecture/server.md#client-protocol) with devices through its tunnel, and on its input and output, one JSON message per line. It builds on Linux and macOS with a Rust toolchain, a C compiler and Go, and on Linux OpenSSL's headers; Bun and NSH aren't needed. `--no-default-features` leaves the tunnel out, and Go with it. It refuses a folder that holds anything else, and one another server has open.

The space is encrypted and starts locked. The first key it gets, 32 random bytes in base64, is the one it stays sealed under: without it nothing opens the folder again.

```sh
cd server
openssl rand -base64 32                                          # a key for "unlock"
cargo run -p divergent-server -- --data /tmp/divergent-space     # DEEPSEEK_API_KEY and the like: for that process only
{"type":"unlock","requestId":"0","key":"<the key>"}
{"type":"hello"}
{"type":"note-save","requestId":"1","botId":"jarvis","title":"Kyoto","body":"Book the ryokan"}
```

It goes on when its input ends. Stop it with Ctrl-C. `{"type":"lock","requestId":"2"}` locks it, and so does stopping it.

Under the keeper it stays unlocked when the space process crashes, and through an update (`kill -HUP <keeper>`):

```sh
cargo build && target/debug/divergent-keeper target/debug/divergent-server --data /tmp/divergent-space
```

`divergent-server backup --data <folder> --to <file>` and `restore --data <new folder> --from <file>` copy a space that isn't running, still encrypted.

### Its tunnel

`--tunnel <file>` opens the [tunnel](docs/architecture/devices.md#the-tunnel). The file holds its private key and the entry with which the first device signed itself in, so keep it private. Every other device is signed in by one that is on the [roster](docs/architecture/devices.md#the-roster). The example `device` stands in for an app:

```sh
cargo build --examples --bins && cd target/debug
./divergent-server tunnel new --region region.json --to tunnel    # says the public key, for the relay to admit
./divergent-server tunnel address --tunnel tunnel > address       # what a device dials
examples/device new phone Phone                                   # makes a device's keys in the folder "phone"
examples/device first phone > first
./divergent-server tunnel first --tunnel tunnel --entry first
./divergent-server --data /tmp/divergent-space --tunnel tunnel
examples/device dial phone address                                # in another terminal: messages as above
examples/device new tablet Tablet
examples/device join tablet                                       # then paste the link that "pair" shows
```

In `dial`, the line `pair` shows a link; once `join` has it, both say the same digits, and `yes` adds the new device, which keeps the address and the key in its folder. `code` makes a new recovery code, which `examples/device recover <folder>` takes after a new-device link (`divergent-server reset`). `remove <id>` removes one, and `sign <message>` signs a message with the approval key, as Allow needs. `key <the space key>` unlocks the space and keeps the key; `unlock` uses the kept one, which changes by itself when a device is removed. `region.json` is a DERP region in Tailscale's JSON, such as the one the relay gives at `/derp/region`. The server says on its output which keys the relay has to admit (`relay-keys`). What a device may send is the list in `devices.rs`.

### The systemd unit

`server/systemd/divergent-space@.service` runs one space as a system service with an account of its own, and `divergent-manager.service` the manager. `check.py` runs the same units under your own systemd, without administrator rights, and checks locking, a crash, an update, running out of memory, swap, the sandbox, and setting a server up:

```sh
cd server && cargo build --release --bins --example device
(cd ../ext/divergent-native/tailcat && go build -o /tmp/derper tailscale.com/cmd/derper)
python3 systemd/check.py target/release /tmp/derper
```

What needs the system's systemd is the accounts, their folders below `/var/lib/private`, the manager's key as a credential, its permission to start spaces, and that a space sees no other account's processes. `check-system.py` checks that, on a machine without a server: it installs one as [below](#run-a-server), sets it up with a relay and `derper` of its own on the same machine, and removes all of it again. It refuses to start when there is a server already. If it was killed halfway, `sudo python3 systemd/check-system.py --clean` removes the rest.

```sh
(cd ../relay/divergent-relay && cargo build --release)
sudo python3 systemd/check-system.py target/release ../relay/divergent-relay/target/release/divergent-relay /tmp/derper
```

### Run a server

The manager starts the spaces, keeps the relay's token and the spaces' tunnel keys, and has the relay admit the devices. For development it runs everything itself, under your account; the [relay](#run-the-relay) and `derper` have to run too:

```sh
cd server && cargo build --bins --example device && cd target/debug
./divergent-server manage --data /tmp/divergent-server --launcher direct --socket /tmp/divergent.sock
./divergent-server setup --relay http://127.0.0.1:8470 --name Home --socket /tmp/divergent.sock   # in another terminal: asks for the relay's token, then shows a code
examples/device new phone Phone && examples/device join phone                                     # then paste the link
examples/device dial phone phone/address
./divergent-server status --socket /tmp/divergent.sock
```

SSH hosts need OpenSSH's client on the machine (`openssh-client`, `openssh-clients` or `openssh`). As system services, from `server/` after `cargo build --release`:

```sh
sudo install -Dm755 -t /usr/lib/divergent target/release/divergent-server target/release/divergent-keeper
sudo install -Dm644 -t /etc/systemd/system systemd/divergent-manager.service systemd/divergent-space@.service
sudo install -Dm644 systemd/divergent.rules /etc/polkit-1/rules.d/50-divergent.rules
sudo mkdir -p /etc/credstore.encrypted                                                             # what the server's secrets are encrypted under
head -c 32 /dev/urandom | sudo systemd-creds encrypt --name=divergent.secrets - /etc/credstore.encrypted/divergent.secrets
sudo systemctl daemon-reload && sudo systemctl enable --now divergent-manager
sudo /usr/lib/divergent/divergent-server setup --relay https://relay.example.com --name Home
```

Backups go to a folder that is new or empty, every night after 03:00. The first time, this shows the server recovery code:

```sh
sudo /usr/lib/divergent/divergent-server backup --folder /mnt/disk/divergent                        # without --folder: one more now
sudo /usr/lib/divergent/divergent-server restore --folder /mnt/disk/divergent                       # on a new machine, in place of "setup"
sudo /usr/lib/divergent/divergent-server webhooks --port 8790                                       # signed webhooks at 127.0.0.1:8790; "--off" ends them
sudo /usr/lib/divergent/divergent-server web --port 8720                                           # the administrator's page at 127.0.0.1:8720: asks for a new password; "--off" ends it
sudo /usr/lib/divergent/divergent-server open nas.local:5230 --space <the space's ID>              # an address at home somebody's bots may use; "close" ends it
sudo /usr/lib/divergent/divergent-server reset <the space's ID>                                     # for somebody who lost every device
```

`backup --folder` gives the manager's unit that one folder, with a file in `/etc/systemd/system/divergent-manager.service.d`, and restarts the manager; the spaces go on. The folder then belongs to the manager's account.

### The host's example

The host's example runs the agent as the Mac app does, with the Mac's own tools (keys come from the environment into that process only):

```sh
cd server/divergent-host
DEEPSEEK_API_KEY=… cargo run --example agent -- '{"type":"hello"}' '{"type":"submit","text":"Hi","requestId":"1"}'
```

Messages go in order; `sleep:<seconds>` waits between them. The example also takes:

| Variable | Effect |
| --- | --- |
| `EXAMPLE_DIR` | Its data folder's name under the temporary folder (default `divergent-agent-example`) |
| `EXAMPLE_BUNDLE` | Runs that JavaScript file, such as `assets/agent.js`, from source instead of the embedded bytecode |
| `EXAMPLE_TENANT`, `EXAMPLE_VAULT` | Run on an app's own tenant and vault folders, while that app is stopped |
| `EXAMPLE_MCP_ID`, `EXAMPLE_MCP_URL`, `EXAMPLE_MCP_TOKEN` | An MCP server's token for this process only, bound to that address |
| `EXAMPLE_PROGRAM_ID`, `EXAMPLE_PROGRAM` | Approves a local MCP program (`{ command, args, env }`) for that server, as Settings does after authentication |
| `EXAMPLE_SSH` | Approves SSH hosts, `{ "<id>": { alias, user?, port? } }`, as Settings does after authentication |
| `EXAMPLE_SHELL_USER` | Sets up and enables the local shell for that account (its helper must be running) |
| `EXAMPLE_WEBHOOK_PORT`, `EXAMPLE_WEBHOOK_KEY_FILE` | Turns webhooks on at that port and writes the new signing key to that file |
| `EXAMPLE_BACKUP_FOLDER`, `EXAMPLE_BACKUP_CODE_FILE` | Turns backups on in that folder, writes the recovery code to that file and backs up at once |
| `EXAMPLE_RESTORE` | `<file>|<recovery code>|<vault folder>`: restores that backup, applied on the next run |

### Run the relay

The relay is its own crate. It serves plain HTTP; put it behind a server that terminates TLS for its host name:

```sh
cd relay/divergent-relay && cargo test && cargo run -- --listen 127.0.0.1:8470 --data ./data
cargo run -- --data ./data token                  # the relay token `divergent-server setup` asks for
```

To connect devices, run Tailscale's DERP server beside it with its own TLS and port, and tell the relay where it is.
`derper` asks the relay about every key that connects; only callers on the same machine get an answer:

```sh
cd ext/divergent-native/tailcat && go build -o derper tailscale.com/cmd/derper && cd -   # the pinned derper
./derper --hostname=relay.example.com -a :8443 \
  --verify-client-url=http://127.0.0.1:8470/derp/admit --verify-client-url-fail-open=false
cargo run -- --listen 127.0.0.1:8470 --data ./data --derp-host relay.example.com --derp-port 8443
```

On a hosted machine all of it can share one port, for TCP and UDP, with a certificate for the machine's bare address. `relay/systemd/`
has the units and the Caddyfile for that: Caddy answers with TLS and passes `/derp` to `derper` and the rest to the relay, which
both listen on that machine only, and a second `derper` does nothing but STUN. Caddy needs version 2.10 or later, and TCP port 80
open: Let's Encrypt gives a certificate for an address only for six days, and checks it there. Put your address and port in place
of `203.0.113.7` and `24443`:

```sh
(cd ext/divergent-native/tailcat && CGO_ENABLED=0 go build -o derper tailscale.com/cmd/derper)
sudo useradd --system --user-group --shell /usr/sbin/nologin divergent-relay                       # and divergent-relay-tls
sudo useradd --system -g divergent-relay --shell /usr/sbin/nologin divergent-derper
sudo install -Dm755 -t /usr/local/lib/divergent-relay derper divergent-relay caddy
sudo install -Dm644 -t /etc/divergent-relay Caddyfile
sudo install -Dm644 -t /etc/systemd/system *.service
sudo systemctl enable --now divergent-relay divergent-derper divergent-stun divergent-relay-tls
sudo cat /var/lib/divergent-relay/token                                                            # what `divergent-server setup` asks for
```

For notifications on iPhones and iPads while the app is closed, the relay needs a push key of the app's publisher (Apple's
developer site, **Keys**, with Apple Push Notifications service): start it with `--apns-key <file.p8> --apns-key-id <ID>
--apns-team <ID>`. As a service, keep the file in `/etc/divergent-relay`, readable by root only, and give it to the relay as a credential
(`sudo systemctl edit divergent-relay`):

```ini
[Service]
LoadCredential=apns.p8:/etc/divergent-relay/apns.p8
ExecStart=
ExecStart=/usr/local/lib/divergent-relay/divergent-relay <the unit's own arguments> --apns-key %d/apns.p8 --apns-key-id <ID> --apns-team <ID>
```

Without the key iPhones and iPads get their notifications once the app is open.

To connect devices without running `derper`, borrow one of Tailscale's public DERP regions. The server reaches a relay on
its own machine over plain HTTP:

```sh
curl -s https://login.tailscale.com/derpmap/default | jq '.Regions["20"]' > derp-region.json   # 20 is Hong Kong
cargo run --release -- --listen 127.0.0.1:8470 --data ./data --derp-region derp-region.json
```

The local shell's helper is its own crate. Build it and run it in the dedicated account:

```sh
cd helper/divergent-shell && cargo build
./target/debug/divergent-shell --app-uid <the app user's ID>
```

## Release

From `core/`, with everything to ship in the working tree:

```sh
bun run release               # iPhone and iPad to TestFlight, the Mac app into /Applications, the Mac and Android apps to installed ones
bun run release ios           # or one of them: ios, mac (the Android app goes with the Mac app)
bun run release ota           # only the UI's code changed: to installed apps, without a new app
bun run release site          # copies the newest release from GitHub to our own site again
bun run release --dry-run     # the version, build number and signing it would use
```

A Mac can release what reaches `main` by itself:

```sh
bun run daily on              # every app, soon after each push, with one version and build; off stops it
bun run daily now             # one run at once, and what failed again
bun run daily status          # whether it is on, and how the last runs ended
```

It works in its own copy of GitHub's `main`, `~/.local/share/divergent-release`, commits nothing and never closes the app you
have open. A run that fails says so in a notification, and `Divergent Release.log` in the Console says why.

- **When:** it looks at `main` every minute while the Mac is awake. Pushes that arrive during a release share the next
  one. A commit that failed isn't tried again until the next push or `bun run daily now`.
- **Tests:** when the app changed, it first runs the tests of the core, the UI, the native module and the host, side by
  side. GitHub often has no Mac free, so a pull request can be merged before its **Native tests** ran: nothing is released
  until they pass here. The server's own tests run on GitHub's Linux machines.
- **Order:** every app is built before any leaves the Mac. The iPhone and iPad app goes to Apple first, then the Mac
  and Android apps are published without waiting for Apple to process it. If Apple refuses it after that, the run fails, and
  the next one releases every app again under a new number.
- **This Mac:** the app in `/Applications` is replaced when it is closed. One that is open updates itself, at once with
  **Settings → Advanced → Updates**.

GitHub can release one or the other when that Mac can't, each under a number of its own: choose **Run workflow** on
**TestFlight** (`.github/workflows/testflight.yml`) or **Release** (`.github/workflows/release.yml`). Don't start one while
the Mac releases. When **Release** published to GitHub and not to our own site, run its failed job again. GitHub cancels a job it finds no Mac for within 15 minutes;
`retry.yml` starts it again, here and in the Tests workflow, up to 24 attempts.

How updates reach apps is in [Platforms](docs/architecture/platforms.md#updates). The version is `version` in `nsh.json`.
A release with the Mac app is one patch above the version Macs were last offered, unless you already set a higher one,
such as `0.1.0` for a milestone; `ios` and `ota` take the last release's when it is higher. The build number is
above the highest used so far, odd for TestFlight alone and even otherwise, so two workflows never use the same one; `build` in `nsh.json` is only for builds made without the script. `release.json` records
the last app released, here and with every published release, and the newer one counts: `ota` compares the native part
with it, and refuses when that changed. After a release by hand, commit it with the other files the release changed.

What it needs:

- **App Store Connect:** `NSH_APP_STORE_KEY_ID` and `NSH_APP_STORE_ISSUER_ID`, the key in
  `~/.appstoreconnect/private_keys`, an Apple Distribution certificate in the keychain, and the app's record, which only a
  person can create. It creates the App Store provisioning profile when there is none.
  The app's identifier needs **HealthKit**, **Push Notifications** and **App Groups** with `group.dev.divergent.app`
  (Capabilities), and **MusicKit** (App Services) turned on. `dev.divergent.app.NotificationService` has to be registered too,
  with the same App Group. A profile made before that doesn't grant them, and the build refuses it: delete it, and a new one is made.
- **A released Xcode**, beside any beta: App Store Connect rejects what a beta built. The script finds it by itself.
- **Update keys** in `~/.config/divergent/update-keys` (or the folder `DIVERGENT_UPDATE_KEYS` names): `update.secret`,
  `release.secret` and `release.cert`. Keep a copy of the folder: without these keys, apps already installed can never
  be updated again. `root.secret` isn't used to release; keep it offline. The certificate lasts a year, and is renewed
  with it: `nsh certify --root root.secret --key release.pub --apps dev.divergent.app -o release.cert`.
- **For the Android app:** `android.jks` (key alias `divergent`) and `android.password` in the same folder, and `ANDROID_HOME`
  and `JAVA_HOME`. Android takes an update only when the same key signed it, so losing the file or its password means
  everyone has to remove the app, and their data with it. `SITE` in `src/feeds.ts` has to be set. Without any of these a
  release leaves the Android app out, and is refused once installed Android apps have been offered one. Run
  `bun run daily on` again after setting the two variables, which it keeps for its runs.
- **Our own site:** the public address in `SITE`, served by a Cloudflare R2 bucket, and `r2.json` in the same folder:
  `{ "endpoint": "https://<account>.r2.cloudflarestorage.com", "bucket": "divergent-updates", "accessKeyId": "…", "secretAccessKey": "…" }`,
  with a token that reads and writes objects in that bucket only. Installed apps keep the address, so the domain must
  stay ours. Files of older releases are deleted after 30 days. The newest APK is at `<SITE>/Divergent.apk`.
- **The feed:** the public GitHub repository `updater.github` in `nsh.json` names. Until it exists, `mac` installs on this
  Mac only and `ota` refuses.

GitHub keeps what the workflow signs and uploads with in its `testflight` environment, which only `main` can use:
`APP_STORE_KEY_ID`, `APP_STORE_ISSUER_ID` and `APP_STORE_KEY` (the `.p8` file's text), and `DISTRIBUTION_P12` (the
certificate with its private key, in Base64) with `DISTRIBUTION_P12_PASSWORD`. Replace them when the key or the
certificate is renewed.

Its `release` environment, which only `main` can use, holds what the Release workflow
needs: the same three `APP_STORE_` secrets; `DEVELOPMENT_P12` with `DEVELOPMENT_P12_PASSWORD`, the Apple Development
certificate the Mac app is signed with, which has to stay the same for keys and permissions to carry over; and the files of
the update keys' folder: `UPDATE_SECRET`, `RELEASE_SECRET`, `RELEASE_CERT`, `ANDROID_JKS` (in Base64), `ANDROID_PASSWORD` and
`R2_JSON`. Whoever has them can send an update to every installed app. `root.secret` never goes there.

The Mac app isn't on TestFlight, which takes only sandboxed apps. Installing it quits a running Divergent, keeps the app
it replaces in `.nsh/previous`, and signs with the certificate of the installed one, so its keys and permissions carry
over.

## Development switches

Debug builds only; packaged builds ignore them.

| Variable | Effect |
| --- | --- |
| `DIVERGENT_DEV_SKIP_AUTH=1` | Device authentication passes without asking (unattended runs); a Mac's approval key is then made in software, as the Secure Enclave's always asks |
| `DIVERGENT_DEV_KEYFILE=1` | Keys go to a file in the app's data folder instead of the Keychain, so a rebuilt, ad hoc signed host doesn't prompt |
| `DIVERGENT_DEV_HOME=<address:port>,…` | A server without a manager connects to these addresses in the home network, which is closed otherwise (`127.0.0.1:8000` for a server of your own) |
| `DIVERGENT_DEV_SHELL_SAME_USER=1` | The local shell accepts the app's own account, and its helper runs in it (set it for both); for testing without a second account |

The iOS Simulator always keeps keys in that file: its ad hoc builds have no Keychain entitlement.
