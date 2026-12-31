# Platforms

How the Divergent app runs on **iOS, iPadOS, macOS and Android**, and the server on **Linux and macOS**: the layers, what each platform provides, and what stays platform-only.

## Decisions

1. **Apps are built with NSH** (Native Shell): one TSX UI, rendered with native views on each platform (UIKit, Android views, AppKit).
2. **The agent runs on the server only.** One Rust host, `divergent-host`, runs Pi Durable on QuickJS, one process per space, on Linux and macOS ([Server](server.md)). The apps contain no agent. The Node dev host runs the same core for development and tests only.
3. **Every app is a client** of its person's space, over the tunnel, with an encrypted cache and a queue ([Devices](devices.md)).
4. **The Mac app adds the Mac's own tools**: a menu bar item, Keep Running, Mac services, the local shell, SSH through that Mac, local MCP programs and the vault folder. They come from the app in the person's login session, also on the Mac that is the server.
5. **Tools are platform-neutral.** Each tool has one name, one schema, and one card. Each device offers the tools it has, so the agent never needs to know the operating system.
6. **Minimum OS for the app: iOS 26, iPadOS 26, macOS 26, Android 8; for the server: a Linux with systemd on x86-64 or arm64, or macOS 26.** Liquid Glass and the system APIs the app uses are there on every Apple target, so nothing needs a fallback.
7. **No Google services.** On Android the app uses only the system's own APIs: no Play services and no Firebase, and it is installed from an APK. Its data stays out of Android's cloud backup and device transfer.

## Layers

**On every device, the app:**

```text
┌ UI (TSX on NSH) ─────────────────────────────── one codebase ┐
│ Thread · cards · tasks · routines · settings · voice · status  │
│ NSH's own QuickJS VM on NSH's engine thread. No network.       │
└───────────── `divergent-native` module (Rust) ────────────────┘
│ the tunnel · protocol and catching up · cache and queue        │
│ approval signing · space key · native secure field             │
└───────────── device tools + platform glue ──── per platform ──┘
│ iOS, iPadOS: location, EventKit, MusicKit, HealthKit, maps,    │
│      alarms, photos; push, mirrored reminders;                 │
│      .appex extensions (widgets, Share, Save Question,         │
│      Notification Service)                                     │
│ macOS: EventKit, Shortcuts, Messages, Music, maps;             │
│      OpenSSH, local shell, local MCP programs, vault folder    │
│ Android: location, calendar, media, Health Connect, alarms;    │
│      services and receivers over JNI                           │
└───────────────────────────────────────────────────────────────┘
```

**On the server, one space:**

```text
┌ Agent core (TypeScript) ─────────────────────── one codebase ┐
│ Pi Durable + our extensions: orchestration, routines, memory,  │
│ the vault layer, approvals, codemode, MCP, web, artifacts      │
│ One QuickJS VM on the host's agent thread.                     │
└───────────── host contract: native bindings + `hostCall` ──────┘
┌ divergent-host (Rust) ───────────────────────────────────────┐
│ encrypted SQLite and vault files · fetch + secrets +           │
│ reservations · timers · crypto · codemode sandboxes · SSH ·    │
│ the tunnel and the client protocol                             │
└───────────────────────────────────────────────────────────────┘
```

- **`divergent-host` depends on no UI and no app**: it is a library of its own that `divergent-server` runs. The app and the server share the crates for the tunnel, the protocol, sealing and signatures.
- **The UI's VM gets no network and no secrets.** Everything it knows comes through the `divergent-native` module, which exposes view state and accepts what you do.

## The host contract

The native boundary is a small set of bindings: log, timers, clock, random, UTF-8, streaming fetch, SQLite (open/exec/run/get/all/close), vault files (read, write, list, stat, remove), network state, resources, `emit`, `hasSecret`, `zoneOffset` and `localTimeZone` (for the `Intl` polyfill), and `hostCall` for device tools. `divergent-host` implements them in Rust, once, for Linux and macOS. The agent core ships as one bundle with its polyfills.

| Binding | Rust implementation |
| --- | --- |
| SQLite | SQLCipher, bundled, each database under a random key that the space key wraps (WAL, `synchronous = NORMAL`), Pi's portable storage on top; **paths resolve inside the space's directory** (no absolute paths, no `..`) |
| Vault files | Read, write (sealed, to a temporary file, flushed, then renamed, and the folder flushed), list, stat and remove, by the vault's own paths; the binding maps a path to its [sealed file](vault.md#how-the-vault-is-stored), so the core only sees plain files. All **scoped to the vault and the dataset folder**: no absolute paths, no `..` and no links. Datasets open read-only for `vault_query`, whose SQL the host confines to that one file and stops after three seconds, and in write transactions only for the vault layer; database files in the vault's `Import/` open read-only ([Vault](vault.md#the-vault-layer)) |
| `fetch` | A native HTTP client (rustls, webpki roots) on the shared async runtime; streaming; **secret placeholders substituted per allow-listed host**, a shared key only with a [reservation](administration.md#budgets); a keyed request refuses redirects ([Trust](trust.md#secrets)); private addresses are refused unless opened ([Administration](administration.md#tools)) |
| Timers, clock | Native sleeps, posted back to the VM thread as jobs. A timer without a delay posts its job at once, behind those already waiting; one that repeats always sleeps in between |
| Crypto, UTF-8, URL, streams, `Intl` | Native random fill and UTF-8 encode/decode, plus polyfills for URL and web streams. QuickJS has no `Intl`: the polyfill covers `DateTimeFormat` (en-US/en-CA shapes, any IANA zone through `zoneOffset`, backed by the system time zone database) and word `Segmenter`, and throws on anything else |
| WebAssembly | None. Codemode doesn't need it: each script runs in a fresh native QuickJS runtime on its own thread (`sandboxStart`/`sandboxDeliver`/`sandboxStop`), with its memory limit and an interrupt flag, running Pi's own prelude and worker protocol. A script that reaches the memory limit ends, and the assistant is told that is why. A script that was running when the JavaScript engine changed is never replayed on the new one. Deterministic runs (which Pi Durable's codemode extension uses for replay) virtualize `Date` (UTC, a clock that moves only with results), `Math.random` (seeded) and drop `WeakRef`, before the prelude freezes the built-ins |
| `hostCall` | One handler interface: a device tool goes out as `tool-call` to the chosen device and settles with its result ([Device tools](server.md#device-tools)) |
| Unhandled rejections | QuickJS's rejection tracker; whatever is still unhandled when the job queue drains is logged and emitted as an `unhandled-rejection` event |

**One VM, one space.** The VM runs on its own thread in the space's process, bound at creation to that space. Paths, keys and devices come from the host, never from a JS argument. Two spaces never share a process.

### QuickJS

- **An interpreter is fast enough.** An agent run is almost all network wait. On bytecode, QuickJS starts faster and uses less memory than JavaScriptCore running the same core.
- **The agent ships as QuickJS bytecode**, so cold start skips parsing. The readable (unminified) build is compiled: minifying gains nothing once the bundle is bytecode, and the bytecode keeps function names and line numbers for stack traces while dropping the source text.
- **Bytecode only runs on the engine that wrote it.** The build compiles it with the exact QuickJS version the server links and fails when the two differ, when the bundle doesn't compile, or when the target's byte order isn't the build machine's; nothing else in the format depends on the platform. A test holds the embedded bytes to what the server's own engine compiles the bundle to. QuickJS trusts bytecode as it does its own memory, so the host runs only the bytecode built into it, never any from a file or the network; everything else runs from source.
- **No built-in WebAssembly.** Codemode runs scripts in native QuickJS runtimes, so there is no interpreter inside an interpreter. A script that computes runs on its own thread and never blocks the agent's VM.
- **Recovery after a kill.** Pi Durable keeps a stream cut off by a crash as an aborted partial, then reruns the generation; the Thread hides a partial that a later answer in the same run replaced.
- **Conformance is the gate.** Pi's storage suite, the SQLite facade, the polyfills, codemode on the native sandbox and a kill test (killed mid-answer, reopened, the turn finishes) pass on the host for every target.

## Packaging

**NSH builds the apps; Xcode and Gradle build only pieces.**

- **`nsh package`** builds the iOS, macOS and Android apps from one project. None embeds the agent.
- **The server** is built by Cargo with the agent's bytecode in it: a package for Linux, and a signed, notarized installer that the Mac app carries. Manager, space process, keeper and, on a Mac, launcher are one program in different roles.
- **Xcode builds the iOS extensions** as Swift `.appex` bundles, which NSH embeds: the Save Question intent goes in `Extensions` for ExtensionKit, Share, Widgets (including the Live Activity) and Notification Service in `PlugIns`, then the enclosing app is signed and verified. The extensions hold no keys but the one that opens sealed notifications.
- **Android packaging**: the same UI and native module, with the tunnel, in one signed APK. The tunnel is a shared library there, since Go builds no static one for Android, and comes in an `.aar` beside the module. The key field, the Keystore, the screen lock and time zones are Rust over JNI. Java is only for the classes Rust can't define: those the system starts itself, which are the receiver of [reminders' alarms](server.md#reminders) and the service that [stays connected](devices.md#notifications), and what answers through a class: the code scanner's camera (its frames are read in Rust) and the prompt of the [approval key](#secrets). They are compiled into one jar, kept beside the source, and their manifest entries come from the native module's NSH metadata. **Later**, Gradle builds one `.aar` with those that bring resources (widgets, the assistant service).

**If Android packaging fails, only that platform would move to a thin native shell** (a Gradle app) that embeds the NSH UI and the native module.

### Updates

An installed app looks for updates when it starts and every six hours while it is open, downloads one by itself, and
runs it from its next start, or at once when you choose **Restart** on the Mac. A new Android app waits until you choose
**Install**, which opens the system's installer. Nothing changes under someone who is working.

| Update | Carries | Reaches |
| --- | --- | --- |
| **Code** | The UI: TSX, its text in each language, icons, the theme | Every device, without a new app |
| **App** | Everything: the Rust module, the component library, NSH, what the system reads from the app | The Mac and Android through the same feed; iPhone and iPad through TestFlight or the App Store |
| **Server** | The server, with the agent core and the [model catalog](runtime.md#the-model-catalog) | The machine that is the server ([Updates](server.md#updates)) |

- **Two signatures.** The feed's manifest is signed with the update key, and a code update with a release key that a root key certifies for this app. The app carries the two public keys and refuses anything else, so whoever holds the host can withhold updates but not make one. The private keys never enter the repository; the root's stays offline.
- **Apps and the server update apart.** The [client protocol](server.md#client-protocol) is versioned, and a server speaks its own version and the one before. A release that raises it goes to the server first, and the feed offers the server before apps that need it. A code update names the version of the Rust module it needs: an app with an older one isn't offered it. The component library is compiled into the app like the Rust module, so another version of it is a new app and raises the module's version.
- **A bad update undoes itself.** NSH runs a code update on trial. One that fails to load, or whose first run ends abruptly, is deleted and the app goes back to what ran before. With Keep Running on, a copy that hands itself to launchd gives the trial back first, so the copy launchd starts is the one that tries it.
- **Build numbers never start over**, whatever the version: an app runs a code update only with a higher build than its own.
- **Every new Mac or Android app has a higher version**, since a device is offered a new app only for one.
- **One release is one number.** The iPhone, iPad, Mac and Android apps are released together from the same code, with one version and build, so the same number is the same app on every device. A code update keeps the version of the app it runs in.
- **Android installs only what one key signed.** Every APK is signed with the same key, or the system refuses it over the installed app, and only removing the app, with its cache and keys, would let another in. The first time, Android asks you to let Divergent install apps.
- **Two places have the feed**: a site of our own, for where GitHub is hard to reach, and the releases of this repository. An app asks the site first, and GitHub when the site can't be reached or its download fails. Each has its own signed manifest, whose files are in the same place. GitHub gets a release first and the site is a copy of it, so the site can be behind but never ahead. The site also has the newest APK at one address that stays, for installing the app the first time.
- **The feed is public**, since apps read it without signing in. A check sends nothing about you, but the site's host (Cloudflare) or GitHub sees the device's address.

### Bundle identifiers and entitlements

| Bundle | Identifier |
| --- | --- |
| The app (iOS, iPadOS, macOS) | `dev.divergent.app` |
| Save Question intent (ExtensionKit) | `dev.divergent.app.Intents` |
| Share extension | `dev.divergent.app.Share` |
| Widgets, with the Live Activity | `dev.divergent.app.Widgets` |
| Notification Service extension (opens sealed push) | `dev.divergent.app.NotificationService` |

- **App Group**: the app and its extensions share `group.dev.divergent.app`, which holds share and Save Question drafts, the widget and Live Activity view models, and, in the App Group's Keychain, the notification key that opens sealed push ([Devices](devices.md#notifications)). That key is kept under the app's identifier, so a copy of the app under another one, installed beside it, has its own. Simulator builds have no Keychain and keep it in the App Group's folder.
- **HealthKit** (`com.apple.developer.healthkit`) is on the main app only; no extension has it.
- **Time Sensitive Notifications** is enabled on the main app ID, so approvals and reminders can use time-sensitive delivery ([Notifications](app.md#notifications)).
- **WeatherKit** is enabled on the main app ID; a build without it uses Open-Meteo ([Device tools](capabilities.md#device-tools)).
- **Push Notifications** (`aps-environment`) is enabled on the main app ID for the space's sealed push.
- **URL scheme**: `divergent://` opens invitations and pairing codes (`divergent://join…`, `divergent://pair…`) in the app ([The link](invitations.md#the-link), [Adding a device](devices.md#adding-a-device)).
- **The server** is `dev.divergent.server`, signed by the same team. It asks for none of the system's privacy permissions.

## Device tools across platforms

Tool names are neutral (`calendar_list`, `reminders_create`, `music_play`, …). Each device serves the tools it has to its person's bots ([Device tools](server.md#device-tools)); Google Tasks, CalDAV and Open-Meteo need no device and run in the space. The result names its provider. A tool the device doesn't have is not offered.

| Tool family | Mac | iPhone, iPad | Android |
| --- | --- | --- | --- |
| `calendar_*` | EventKit | EventKit | `CalendarContract` (the accounts on the phone) |
| `reminders_*` | EventKit (Apple Reminders), or a Tasks provider (Google Tasks, CalDAV `VTODO`) | The same | A Tasks provider |
| `weather` | Open-Meteo by default, native WeatherKit on provisioned builds | The same | Open-Meteo |
| `location_current` | Core Location | Core Location | The system's `LocationManager` |
| `music_*` | Music app on the Mac (plays there) | MusicKit (Apple Music) | Media intents (`PLAY_FROM_SEARCH`) + media keys |
| `health_query` | — | HealthKit | Health Connect |
| `photos_search` | — | Photos and Vision: the text and things in a photo | MediaStore + on-device recognition (later) |
| `maps_open` (directions) | Apple Maps / Amap URL | Apple Maps / Amap URL | Google Maps / Amap intent |
| `alarms_*` | — | AlarmKit | `AlarmClock` intents (set and dismiss), while the app is on screen; the list is what the app had set |
| Dictation (in the app) | NSH `Speech` | NSH `Speech` | NSH `Speech` |
| `shortcuts_run` | **`shortcuts run`** | — | — |
| Messages | **Read `chat.db` (Full Disk Access); send via AppleScript, always ask** | — | **Later**: SMS |

Consequences:

- **A person's bots see all of that person's devices**, and nobody else's. Someone with only a phone has its calendar, reminders, location, Health, photos and alarms, and none of the Mac's tools. Calendar and Reminders reach the same iCloud data on a Mac and an iPhone, so either will do.
- **On Android**, location, calendar, music, maps and alarms come first; Health Connect follows, and photo search is **Later**.
- **The iPad serves the same tools as the iPhone**, Health, photos and alarms included.
- **Implementation:** device tools on Apple platforms are Rust over the Objective-C runtime or Swift behind a small C ABI; on Android, Kotlin behind JNI.

## Entry points and surfaces

The same concepts exist on every platform, implemented natively ([App](app.md#entry-points)). Each one sends its input to the space with a request ID, or puts it in the [queue](devices.md#the-queue):

| Concept | iPhone, iPad | Android (**Later**) | macOS |
| --- | --- | --- | --- |
| Quick ask | Save Question in Shortcuts (a draft, reviewed in the app) | **Default digital assistant** (long-press power/home), Quick Settings tile | Quick Ask: menu bar, global hotkey |
| Glanceable state | WidgetKit, Lock Screen accessories (read-only) | App widgets | Menu bar |
| Ongoing run / Talk | Live Activity, Dynamic Island (iPhone) | Promoted ongoing notification (Live Update) | Menu bar |
| Share into the bot | Share extension (a draft, reviewed in the app) | Share target activity | Later |
| Answer from a notification | Reply; approval links open the review in the app, where Allow needs Face ID or the passcode | Reply with `RemoteInput`; approval links open the app, where Allow needs device unlock | Reply; approval links open the review, where Allow needs Touch ID or the password |

## Background

The bots run on the server, so nothing depends on a device staying awake. What the app needs in the background is small:

| Need | Mac | iPhone, iPad | Android |
| --- | --- | --- | --- |
| Notifications | The app, over its tunnel | Sealed push ([Notifications](devices.md#notifications)) | A foreground service that stays connected ([Notifications](devices.md#notifications)) |
| Reminders on time | The space's | The space's, mirrored as local notifications ([Reminders](server.md#reminders)) | The space's, mirrored as exact alarms ([Reminders](server.md#reminders)) |
| Serving tools | Keep Running: a LaunchAgent keeps the app up | While the app is open and shortly after; what is [shared ahead of time](server.md#device-tools) goes out whenever the app runs, Background App Refresh included, which iOS grants when it sees fit, at most every 30 minutes | The same, and about once an hour while the service that stays connected runs, if the app was opened since that began |
| Sending what waits in the queue | At once | A background task when you leave (about 30 s), then the next time the app runs | The same service |
| Keep a Live Conversation going | — | Live Activity + audio background mode (iPhone) | — |

## Secrets

A device keeps six secrets of its own in its **Keychain**, or on Android the **Keystore**: its tunnel key, its approval key, its notification key, its sealing key, the space key and the key of its cache. No model or service key is on a device, except those a [local MCP program](capabilities.md#mcp-servers) on a Mac needs, which that Mac keeps for it. For all others the native secure field hands what is typed to the app's Rust, which sends it through the tunnel to the space's (or the manager's) and forgets it ([Trust](trust.md#secrets)). The Android field asks autofill services and the keyboard to keep nothing typed in it.

- The approval key never leaves the device's secure hardware, and needs authentication for each use. An iPhone or iPad keeps it in its Secure Enclave through the Keychain. A Mac's Secure Enclave makes it too, and the Keychain holds its handle: the key as that Enclave sealed it, useless anywhere else. On Android it is a key of its own in the Keystore, in a separate secure chip where the phone has one; before Android 11, which can't confirm a screen lock for one use of a key, it works for five seconds after one. A phone needs a screen lock to join a space, and turning the lock off ends its key: the device leaves the space and is added again. Only a Mac without a Secure Enclave has a software key, in its Keychain, and the app asks for the password before it signs. The space key and the sealing key can be read once the device was unlocked after a restart, so an open app can unlock the space.
- For the other five, the Keystore holds one encryption key, in the device's secure hardware where it has some, and never gives it out; each secret is a file in the app's private storage encrypted with it (AES-256-GCM) and bound to its name.
- **On the server**, the server's secret store holds shared keys and tunnel keys: on Linux, files encrypted by systemd's credentials, tied to the machine's TPM where it has one; on macOS, the System Keychain, readable only by the server's program. It opens without anyone, so the server starts by itself. A person's own keys are in their space's secret store, under the space key.

## The `local` model tier

`local` is a device's own on-device model where it has one: Apple Foundation Models on the Mac, and on an iPhone or iPad with Apple Intelligence. It does one job, and never sees tools: **note suggestions**, a short title and tag for a note, on request, made by the device the note is open on. That includes [device notes](devices.md#device-notes), which no other model may see. A suggestion can't change the note, start a turn or call tools; accepting it only fills the editor, and you can edit or dismiss it first.

Each request starts a fresh session with a bounded excerpt: up to 3,600 UTF-16 units, keeping the beginning and end of a longer input, for at most twelve seconds. Where the device has no on-device model, or it is unavailable before generation starts, a bot's note goes to the space's `cheap` tier instead, and counts toward the budgets; a device note gets no suggestion. A failed generation, a refusal, invalid output or a timeout never triggers a second model call.

## Platform-only features

Parity is for concepts. These are welcome where they exist and are never required:

- **iOS, iPadOS**: Save Question in Shortcuts, Spotlight for Board pages, Live Activities and Dynamic Island, Talk (iPhone), MusicKit, AlarmKit, HealthKit, Apple Intelligence for the `local` tier, HomeKit (later), Apple Watch (later).
- **Android** (all **Later**): assistant role, broadcasts and intents for automation, reading other apps' notifications (a `NotificationListenerService` whose content is untrusted), SMS.
- **Mac**: Keep Running, Shortcuts, Messages, Music, a local shell, local MCP programs, SSH, the vault folder, Apple Foundation Models, and being the server.

## Generated UI

A typed component vocabulary is the contract for what the agent may draw. [Artifacts](artifacts.md) extend it into views bound to a view model that `divergent-host` computes, so no renderer evaluates logic:

- **In-app cards and artifacts** render with NSH components on every device, from view models the space sends.
- **Home screen widgets and Live Activities** run in extensions that can't host NSH. They render the widget vocabulary (Stack, Row, List, Text, Badge, Metric, Progress) natively (SwiftUI in WidgetKit; `RemoteViews` on Android, later), from view models the app writes into the App Group; an artifact with no `widget` view shows a fixed projection of its title, summary, up to three detail lines and optional progress ([App](app.md#widgets)).
- **HTML** renders only an artifact's full page, in NSH's `WebView` with no network ([Artifacts](artifacts.md#html-pages)). The same container hosts MCP Apps.
- **Agent-written TSX** in an NSH sandbox VM (NSH runs JS source in an embedded VM with limits) waits until the declarative vocabulary proves too small.

## Many devices

A person can use up to eight devices, in any mix. They show the same bots, Threads, memory and routines, because all of it is in the person's space. A new phone is [added](devices.md#adding-a-device) from the old one, or with the recovery code, and has everything at once.
