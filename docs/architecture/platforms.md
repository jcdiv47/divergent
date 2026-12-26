# Platforms

How one Divergent app runs on **iOS, iPadOS, macOS and Android**: the agent in the app on every device, what each platform provides, and what stays platform-only.

## Decisions

1. **Apps are built with NSH** (Native Shell): one TSX UI, rendered with native views on each platform (UIKit, Android views, AppKit).
2. **The agent runs on every device.** One Rust host, `divergent-host`, runs Pi Durable on QuickJS inside the app on the Mac, iPhone, iPad, and Android ([Host](host.md)). The Node dev host runs the same core for development and tests only; the apps never connect to it.
3. **A phone runs its own agent, and can also be a client of a Mac.** An iPhone, iPad or Android device runs its own bots with its own runtime store, vault and keys, and serves its device tools to them in process. Paired to a Mac hub, it also opens the Mac's bots through the tunnel ([Devices](devices.md)). One person's assistant never connects to another's.
4. **The Mac app adds Mac-only connectors**: a menu bar item, Keep Running, Mac services, the local shell, stdio MCP, SSH, webhooks, and backups.
5. **Tools are platform-neutral.** Each tool has one name, one schema, and one card. Each device offers the tools it has, so the agent never needs to know the operating system.
6. **Minimum OS: iOS 26, iPadOS 26, macOS 26, Android 8.** Liquid Glass and the system APIs the app uses are there on every Apple target, so nothing needs a fallback.
7. **No Google services.** On Android the app uses only the system's own APIs: no Play services and no Firebase, and it is installed from an APK. Its data stays out of Android's cloud backup and device transfer, which would copy the vault and the Threads to a Google account.

## Layers

**On every device:**

```text
┌ UI (TSX on NSH) ─────────────────────────────── one codebase ┐
│ Thread · cards · tasks · routines · settings · voice · status  │
│ NSH's own QuickJS VM on NSH's engine thread. No network.       │
└───────────── `divergent-native` module: the client protocol in process ┘
┌ Agent core (TypeScript) ─────────────────────── one codebase ┐
│ Pi Durable + our extensions: orchestration, routines, memory,  │
│ the vault layer, approvals, codemode, MCP, web, SSH, artifacts │
│ One QuickJS VM on the host's agent thread.                     │
└───────────── host contract: native bindings + `hostCall` ──────┘
┌ divergent-host (Rust) ───────────────────────────────────────┐
│ SQLite · vault files · fetch + secrets (Keychain, Keystore) ·  │
│ timers · crypto · codemode sandboxes                           │
└───────────── native services: one provider per platform ───────┘
┌ Device tools + platform glue ────────────────── per platform ┐
│ iOS, iPadOS: location, EventKit, MusicKit, HealthKit, maps,    │
│      alarms, photos; local notifications, background refresh;  │
│      .appex extensions (widgets, Share, Save Question)         │
│ macOS: EventKit, Shortcuts, Messages, Music, maps;             │
│      OpenSSH, local shell, stdio MCP, webhooks, backups        │
│ Android (Later): location, media, Health Connect,              │
│      CalendarContract; services, receivers, widgets over JNI   │
└───────────────────────────────────────────────────────────────┘
```

**Why the agent gets its own VM** instead of running inside the UI's:

- The agent must run with **no window open**: timers, webhooks, and background refreshes arrive whether or not anyone is looking.
- Agent work (streaming, codemode, compaction) never competes with the UI's engine thread.
- The UI VM gets **no network capability and no secrets**. Everything it knows comes through the `divergent-native` module, which exposes view state and accepts submissions, steers, and answers. That is a smaller attack surface than one VM that holds both.

## The host contract

The native boundary is a small set of bindings: log, timers, clock, random, UTF-8, streaming fetch, SQLite (open/exec/run/get/all/close), vault files (read, write, atomic rename, watch, coordinate, move to the Trash), network state, resources, `emit`, `hasSecret`, `zoneOffset` and `localTimeZone` (for the `Intl` polyfill), and `hostCall` for platform tools. `divergent-host` implements them in Rust, once, and runs on every device. The agent core ships as one bundle with its polyfills.

| Binding | Rust implementation |
| --- | --- |
| SQLite | Bundled SQLite (WAL, `synchronous = NORMAL`), Pi's portable storage on top; **paths resolve inside the tenant's directory** (no absolute paths, no `..`) |
| Vault files | Read, write (to a temporary file in the same folder, flushed), atomic rename, a directory watch, the platform's file coordination, and moving a folder at the top of the vault (a removed bot's) to the system Trash, all **scoped to the vault folder and the private dataset folder**: paths are relative to one of them, with no absolute paths, no `..` and no links out. Datasets open read-only for `vault_query`, whose SQL the host confines to that one file and stops after three seconds, and in write transactions only for the vault layer; database files in the vault's `Import/` folder open read-only ([Vault](vault.md#the-vault-layer)) |
| `fetch` | A native HTTP client (rustls, webpki roots) on the shared async runtime; streaming; **secret placeholders substituted per allow-listed host**; a keyed request refuses redirects ([Trust](trust.md#secrets)) |
| Timers, clock | Native sleeps, posted back to the VM thread as jobs. A timer without a delay posts its job at once, behind those already waiting; one that repeats always sleeps in between |
| Crypto, UTF-8, URL, streams, `Intl` | Native random fill and UTF-8 encode/decode, plus polyfills for URL and web streams. QuickJS has no `Intl`: the polyfill covers `DateTimeFormat` (en-US/en-CA shapes, any IANA zone through `zoneOffset`, backed by the system time zone database) and word `Segmenter`, and throws on anything else |
| WebAssembly | None. Codemode doesn't need it: each script runs in a fresh native QuickJS runtime on its own thread (`sandboxStart`/`sandboxDeliver`/`sandboxStop`), with its memory limit and an interrupt flag, running Pi's own prelude and worker protocol. A script that reaches the memory limit ends, and the assistant is told that is why. A script the app was running when its JavaScript engine changed is never replayed on the new one. Deterministic runs (which Pi Durable's codemode extension uses for replay) virtualize `Date` (UTC, a clock that moves only with results), `Math.random` (seeded) and drop `WeakRef`, before the prelude freezes the built-ins |
| `hostCall` | One handler interface on the shared services; the app's native services answer device tools and Mac services in process |
| Unhandled rejections | QuickJS's rejection tracker; whatever is still unhandled when the job queue drains is logged and emitted as an `unhandled-rejection` event |

**One VM, one tenant.** The VM runs on its own thread, bound at creation to a tenant. Shared services take the tenant from the VM, never from a JS argument, and the app uses a single tenant, `"me"`.

### QuickJS on every device

- **An interpreter is fast enough.** An agent run is almost all network wait. On bytecode, QuickJS starts faster and uses less memory than JavaScriptCore running the same core.
- **The agent ships as QuickJS bytecode**, so cold start skips parsing. The readable (unminified) build is compiled: minifying gains nothing once the bundle is bytecode, and the bytecode keeps function names and line numbers for stack traces while dropping the source text.
- **Bytecode only runs on the engine that wrote it.** The build compiles it with the exact QuickJS version the app links and fails when the two differ, when the bundle doesn't compile, or when the target's byte order isn't the build machine's; nothing else in the format depends on the platform. A test holds the embedded bytes to what the app's own engine compiles the bundle to. QuickJS trusts bytecode as it does its own memory, so the host runs only the bytecode built into the app, never any from a file or the network; everything else runs from source.
- **No built-in WebAssembly.** Codemode runs scripts in native QuickJS runtimes, so there is no interpreter inside an interpreter. A script that computes runs on its own thread and never blocks the agent's VM.
- **Recovery after a kill.** Pi Durable keeps a stream cut off by a crash as an aborted partial, then reruns the generation; the Thread hides a partial that a later answer in the same run replaced.
- **Conformance is the gate.** Pi's storage suite, the SQLite facade, the polyfills, codemode on the native sandbox and a kill test (killed mid-answer, reopened, the turn finishes) pass on the host for every target.

## Packaging

**NSH builds the apps; Xcode and Gradle build only pieces.**

- **`nsh package`** builds the iOS, macOS and Android apps from one project. Each embeds the agent's bytecode, which the native module's build compiles from the agent's bundle, on the build machine, whatever the target.
- **Xcode builds the iOS extensions** as Swift `.appex` bundles, which NSH embeds: the Save Question intent goes in `Extensions` for ExtensionKit, Share and Widgets (including the Live Activity) in `PlugIns`, then the enclosing app is signed and verified. The extensions run no agent and hold no keys.
- **Android packaging**: the same UI, agent core and `divergent-host` in one signed APK. The key field, the Keystore, the screen lock and time zones are Rust over JNI. Java is only for the classes the system starts itself, which Rust can't define: the receiver of [reminders' alarms](host.md#reminders) and the service that [finishes a run](app.md#in-the-background). They are compiled into one jar, kept beside the source, and their manifest entries come from the native module's NSH metadata. **Later**, Gradle builds one `.aar` with those that bring resources (widgets, the assistant service).

**If Android packaging fails, only that platform would move to a thin native shell** (a Gradle app) that embeds the NSH UI and the agent.

### Updates

An installed app looks for updates when it starts and every six hours while it is open, downloads one by itself, and
runs it from its next start, or at once when you choose **Restart** on the Mac. A new Android app waits until you choose
**Install**, which opens the system's installer. Nothing changes under someone who is working.

| Update | Carries | Reaches |
| --- | --- | --- |
| **Code** | The UI: TSX, its text in each language, icons, the theme | Every device, without a new app |
| **App** | Everything: the agent core, the Rust module, NSH, what the system reads from the app | The Mac and Android through the same feed; iPhone and iPad through TestFlight or the App Store |

- **Two signatures.** The feed's manifest is signed with the update key, and a code update with a release key that a root key certifies for this app. The app carries the two public keys and refuses anything else, so whoever holds the host can withhold updates but not make one. The private keys never enter the repository; the root's stays offline.
- **The UI and the agent still match.** The client protocol has one version ([decision 9](../ARCHITECTURE.md#decisions)), so a code update is made only while nothing native changed since the last app. An app that changes the native part raises the Rust module's version, and a code update names the version it needs: an app with an older module isn't offered it.
- **A bad update undoes itself.** NSH runs a code update on trial. One that fails to load, or whose first run ends abruptly, is deleted and the app goes back to what ran before. With Keep Running on, a copy that hands itself to launchd gives the trial back first, so the copy launchd starts is the one that tries it.
- **Build numbers never start over**, whatever the version: an app runs a code update only with a higher build than its own.
- **Every new Mac or Android app has a higher version**, since a device is offered a new app only for one. Both are released together, with one version and build. A code update keeps the version of the app it runs in.
- **Android installs only what one key signed.** Every APK is signed with the same key, or the system refuses it over the installed app, and only removing the app, with its bots, keys and vault, would let another in. The first time, Android asks you to let Divergent install apps.
- **Two places have the feed**: a site of our own, for where GitHub is hard to reach, and the releases of this repository. An app asks the site first, and GitHub when the site can't be reached or its download fails. Each has its own signed manifest, whose files are in the same place. GitHub gets a release first and the site is a copy of it, so the site can be behind but never ahead. The site also has the newest APK at one address that stays, for installing the app the first time.
- **The feed is public**, since apps read it without signing in. A check sends nothing about you, but the site's host (Cloudflare) or GitHub sees the device's address.

### Bundle identifiers and entitlements

| Bundle | Identifier |
| --- | --- |
| The app (iOS, iPadOS, macOS) | `dev.divergent.app` |
| Save Question intent (ExtensionKit) | `dev.divergent.app.Intents` |
| Share extension | `dev.divergent.app.Share` |
| Widgets, with the Live Activity | `dev.divergent.app.Widgets` |
| Notification Service extension (opens a hub's sealed push) | `dev.divergent.app.NotificationService` |

- **App Group**: the app and all four extensions share `group.dev.divergent.app`, which holds share and Save Question drafts, the widget and Live Activity view models, and, in the App Group's Keychain, the notification key that opens a hub's sealed push ([Devices](devices.md#notifications)). Simulator builds use `group.dev.divergent.e2e`.
- **HealthKit** (`com.apple.developer.healthkit`) is on the main app only; no extension has it.
- **Time Sensitive Notifications** is enabled on the main app ID, so approvals and reminders can use time-sensitive delivery ([Notifications](app.md#notifications)).
- **WeatherKit** is enabled on the main app ID; a build without it uses Open-Meteo ([Device tools](capabilities.md#device-tools)).
- **Push Notifications** (`aps-environment`) is enabled on the main app ID for a hub's sealed push; nothing else uses remote notifications.
- **URL scheme**: `divergent://` opens pairing codes and setup links (`divergent://pair…`, `divergent://kit…`) in the app ([Pairing](devices.md#pairing), [Links](setup-kits.md#links)).

## Device tools across platforms

Tool names are neutral (`calendar_list`, `reminders_create`, `music_play`, …). Each device serves the tools it has to its own agent, in process ([Device tools](host.md#device-tools)). The result names its provider. A tool the device doesn't have is not offered.

| Tool family | Mac | iPhone, iPad | Android (**Later**) |
| --- | --- | --- | --- |
| `calendar_*` | EventKit | EventKit | `CalendarContract` (the accounts on the phone) |
| `reminders_*` | EventKit (Apple Reminders), or a Tasks provider (Google Tasks, CalDAV `VTODO`) | The same | A Tasks provider |
| `weather` | Open-Meteo by default, native WeatherKit on provisioned builds | The same | Open-Meteo |
| `location_current` | Core Location | Core Location | The system's `LocationManager` |
| `music_*` | Music app on the Mac (plays there) | MusicKit (Apple Music) | Media intents (`PLAY_FROM_SEARCH`) + `MediaController` |
| `health_query` | — | HealthKit | Health Connect |
| `photos_search` | — | MobileCLIP index | MediaStore + an on-device CLIP model (later) |
| `maps_open` (directions) | Apple Maps / Amap URL | Apple Maps / Amap URL | `geo:` / Amap intent |
| `alarms_*` | — | AlarmKit | `AlarmClock` intents (set and dismiss; no listing) |
| Dictation | NSH `Speech` | NSH `Speech` | NSH `Speech` |
| `shortcuts_run` | **`shortcuts run`** | — | — |
| Messages | **Read `chat.db` (Full Disk Access); send via AppleScript, always ask** | — | SMS (sideloaded builds) |

Consequences:

- **Each device's assistant sees only that device.** The Mac's assistant has the Mac's calendar and Messages; the iPhone's has the phone's location and Health. Calendar and Reminders reach the same iCloud data on both.
- **The iPad serves the same tools as the iPhone**, Health, photos and alarms included.
- **Implementation:** device tools on Apple platforms are Rust over the Objective-C runtime or Swift behind a small C ABI; on Android, Kotlin behind JNI.

## Entry points and surfaces

The same concepts exist on every platform, implemented natively ([App](app.md#entry-points)). Each one sends its input to the agent on the same device with a request ID:

| Concept | iPhone, iPad | Android (**Later**) | macOS |
| --- | --- | --- | --- |
| Quick ask | Save Question in Shortcuts (a draft, reviewed in the app) | **Default digital assistant** (long-press power/home), Quick Settings tile | Quick Ask: menu bar, global hotkey |
| Glanceable state | WidgetKit, Lock Screen accessories (read-only) | App widgets | Menu bar |
| Ongoing run / Talk | Live Activity, Dynamic Island (iPhone) | Promoted ongoing notification (Live Update) | Menu bar |
| Share into the bot | Share extension (a draft, reviewed in the app) | Share target activity | Later |
| Answer from a notification | Reply; approval links open the review in the app, where Allow needs Face ID or the passcode | Reply with `RemoteInput`; approval links open the app, where Allow needs device unlock | Reply; approval links open the review, where Allow needs Touch ID or the password |
| Events | — | Broadcast receivers (in Rust), geofences | Webhooks on loopback |

## Background

The agent runs in the app, so it runs only while the platform lets the app run:

| Need | Mac | iPhone, iPad | Android |
| --- | --- | --- | --- |
| Timers, routines, long jobs | Keep Running: a LaunchAgent keeps the app up | A background task while a run is busy (about 30 s); Background App Refresh to catch up | A short foreground service while a run is busy (about three minutes); routines while the app runs, catching up when it opens ([In the background](app.md#in-the-background)) |
| Reminders on time | The agent's timer | Mirrored as local notifications ([Reminders](host.md#reminders)) | Mirrored as exact alarms ([Reminders](host.md#reminders)) |
| Answers, approvals, routine results | Local notifications | Local notifications | Local notifications |
| Keep a Live Conversation going | — | Live Activity + audio background mode (iPhone) | — |

On iOS, routines fire late when the app is suspended: they catch up on the next refresh or launch. On Android they catch up when the app next runs; an alarm that starts the app for one is **Later**. A Mac that stays awake runs them on time.

## The vault on each device

Each device keeps its own [vault](vault.md), next to the runtime store but outside it:

| Device | Location | Coordination |
| --- | --- | --- |
| Mac | A folder you choose during setup, by default `Divergent Vault` in the app's data directory ([Vault](vault.md#where-the-vault-lives)); **Move Vault…** moves it with its index. The Mac warns when the folder is in iCloud Drive or another synced folder. | File coordination and file presenters for edits made through other apps, plus a file-system event stream for changes made by any process |
| iPhone, iPad | The app's Documents folder, shown in the Files app under **On My iPhone** (or iPad) **→ Divergent**, and kept out of iCloud Drive | File coordination and file presenters, so edits made in the Files app and other apps are seen |
| Android | The app's files directory, which other apps can't read; showing it to them through a documents provider is **Later** | — |

Datasets live apart from the vault folder, in storage other apps can't read: the app's App Group container on the Mac, and the app's private Application Support folder on iPhone and iPad, with Data Protection *complete until first unlock* ([Private datasets](vault.md#private-datasets)).

The app reads and writes vault files only under coordination, so another app never sees half a write and the app never reads half of one. While the app is not running, nothing watches; at launch the vault layer compares each file's size, modification time and hash against the index ([Vault](vault.md#changes-made-outside-the-app)). The Mac's local shell account cannot read the vault ([Capabilities](capabilities.md#local-shell)).

## Secrets

Each device's **Keychain**, or on Android the **Keystore**. Keys are typed into a native secure field on the welcome screen or in **Settings → AI Service** or **Settings → Advanced → Keys** on that device, which writes them straight there; they never leave it and backups hold none. On an iPhone or iPad a key can be read once the device was unlocked after a restart, also while it is locked, since routines call models on their own. The Keystore holds one encryption key, in the device's secure hardware where it has some, and never gives it out; each credential is a file in the app's private storage encrypted with it (AES-256-GCM) and bound to its service's name. It needs no unlock to use, since routines call models on their own. The Android field asks autofill services and the keyboard to keep nothing typed in it. Talk's **Live Conversation** mode gets only a short-lived Realtime session secret the agent mints. JS only ever sees placeholders, and the host's Rust fetch substitutes them for the service's allow-listed hosts ([Trust](trust.md#secrets)).

## The `local` model tier

`local` is the device's own on-device model where it has one: Apple Foundation Models on the Mac, and on an iPhone or iPad with Apple Intelligence. It does two jobs only, and never sees tools:

- **Long-answer notifications**: the alert text for an answer too long to show whole. Generated previews start with "Summary · "; the Thread keeps the full answer.
- **Note suggestions**: a short title and tag for a note, on request. A suggestion can't change the note, start a turn or call tools; accepting it only fills the editor, and you can edit or dismiss it first. Copying a shared or Shortcuts draft into a note calls no model.

Each request starts a fresh session with a bounded excerpt: up to 3,600 UTF-16 units, keeping the beginning and end of a longer input. A notification preview waits at most six seconds, a note suggestion twelve. Where the device has no on-device model, or it is unavailable before generation starts, the request goes to the `cheap` tier instead, and counts toward the budgets. A failed generation, a refusal, invalid output or a timeout never triggers a second model call: the alert shows an excerpt and the note stays as written.

## Platform-only features

Parity is for concepts. These are welcome where they exist and are never required:

- **iOS, iPadOS**: Save Question in Shortcuts, Spotlight for Board pages, Live Activities and Dynamic Island, Talk (iPhone), MusicKit, AlarmKit, HealthKit, Apple Intelligence for the `local` tier, HomeKit (later), Apple Watch (later).
- **Android** (all **Later**): assistant role, broadcasts and intents for automation, reading other apps' notifications (a `NotificationListenerService` whose content is untrusted, forwarded as device events), SMS.
- **Mac**: Keep Running, Shortcuts, Messages, Music, a local shell, stdio MCP servers, SSH, webhooks, backups, Apple Foundation Models.

## Generated UI

A typed component vocabulary is the contract for what the agent may draw. [Artifacts](artifacts.md) extend it into views bound to a view model that `divergent-host` computes, so no renderer evaluates logic:

- **In-app cards and artifacts** render with NSH components on every device, from view models the agent sends in process.
- **Home screen widgets and Live Activities** run in extensions that can't host NSH. They render the widget vocabulary (Stack, Row, List, Text, Badge, Metric, Progress) natively (SwiftUI in WidgetKit; `RemoteViews` on Android, later), from view models the app writes into the App Group; an artifact with no `widget` view shows a fixed projection of its title, summary, up to three detail lines and optional progress ([App](app.md#widgets)).
- **HTML** renders only an artifact's full page, in NSH's `WebView` with no network ([Artifacts](artifacts.md#html-pages)). The same container hosts MCP Apps.
- **Agent-written TSX** in an NSH sandbox VM (NSH runs JS source in an embedded VM with limits) waits until the declarative vocabulary proves too small.

## Many devices

A person can run Divergent on any number of devices: a Mac, an iPhone, an iPad, an Android device. Each runs its own bots with their own Threads, memory, routines, and keys. Nothing syncs between them, and switching phones starts a new assistant on it (the Mac can restore its own backups; a [setup kit](setup-kits.md) prefills the new one). Pairing a phone to a Mac hub lets it open the Mac's bots, which don't change when the phone does ([Devices](devices.md)).
