# Divergent Architecture

> [!NOTE]
> Divergent is one NSH (Native Shell) app for iPhone, iPad, Mac, and Android. **Every bot lives on one device, whose agent runs it in process**; a Mac can also be a hub whose bots your other devices open ([decision 1](#decisions)). This doc and the subject docs below describe the design; [Open questions](#open-questions) lists what is still undecided.

Divergent is a personal assistant in the spirit of Jarvis and Grok Bot. You talk to each of your bots in **one long conversation with one orchestrator**, on whichever device you use. A device starts with one bot, **Jarvis**; the ones you add are its equals, and all keep their answers short. The orchestrator answers quick things itself, delegates bigger things to **workers** that return **typed results**, and reports back concisely. It also wakes up on its own (schedules, events, watches) to remind, check, and offer help.

**The agent runs in the app, on every device**: the Mac, the iPhone, the iPad, the Android phone or tablet. Each device holds its own bots, each with its own Thread, and its own vault of knowledge files, runs every orchestrator turn, worker, and routine, and owns its keys and connectors. The UI talks to the agent in the same app, and the device serves its own device tools (your location, its music player, Health). A Mac can also be a **hub**: an iPhone, iPad or Android device paired to it opens the Mac's bots through an encrypted tunnel, while the bots stay on the Mac ([Devices](architecture/devices.md)). Nothing syncs, and one person's assistant never connects to another's.

## Why on every device

The model runs remotely either way, so the agent loop is cheap and can live anywhere. Running it on each device means each device works on its own with what it has, offline from the others. The costs: nothing syncs between devices, so each bot has one home and its own Thread and memory; and on iOS the agent runs only while iOS lets the app run, so routines there fire late unless the app is open ([Host › Offline](architecture/host.md#offline)). A Mac with Keep Running stays the reliable place for routines, so a Mac is the one device that can be a hub: your phone opens its bots from anywhere, through a relay you run that carries only ciphertext ([Devices](architecture/devices.md)).

## Constraints

1. **Each device owns its bots and its vault.** The app runs one Pi Durable `Harness` over one SQLite file, the **runtime store**: the Threads, the orchestrator, workers, routines, artifacts, parked approvals and each bot's persona live there. Knowledge (Facts, notes, skills, assets, tabular data) lives as plain files in the device's **vault** folder ([Vault](architecture/vault.md)).
2. **No sync; paired devices are clients.** Nothing outside the app submits input or reads the runtime store, except a device paired to a Mac hub, which speaks the same client protocol over an encrypted tunnel and keeps nothing said there ([Devices](architecture/devices.md)). Other apps may open and edit the vault's files; the app adopts those edits by rules ([decision 16](#decisions)). Extensions (Share, Save Question) write drafts you review in the app; widgets are read-only.
3. **One UI, one core, one host.** The UI is TSX on NSH on every device. The agent is one TypeScript core, run by `divergent-host` (Rust, QuickJS) inside the app. Device tools are platform code behind one neutral interface ([Platforms](architecture/platforms.md)).
4. **One writer.** The runtime store has exactly one writer: the device's Harness. The app writes the vault only through the vault layer, from outbox entries committed with the runs that made them. Every request from the UI, including approval and decision answers, carries a request ID, so a retry never doubles.
5. **Pi Durable is the source of truth for runtime state; the vault is the source of truth for knowledge.** Conversations, tasks, sleeps, signals, approvals, artifacts, and usage live in the runtime store, and our own runtime state is stored as Durable documents beside them, so every change is one atomic commit. A knowledge write commits as an outbox entry in that same commit and is then written to its file; the vault's index is derived and disposable ([Vault](architecture/vault.md#the-vault-layer)).
6. **Code owns facts and mechanics; agents own judgment.** Schedules, trust rules, consent, result validation, and delivery are code. The model decides what to do within them.
7. **The transcript is a lossy index, not the truth.** Open tasks, pending decisions, and routines are read from the runtime store, and memory from the vault, and re-injected, so compaction or a restart never loses them.
8. **Typed at every boundary.** Tool parameters, worker results (`result_schema`), cards and their actions, artifacts (schema, views, actions), the client protocol, and device tools are all schemas.
9. **Keys never enter JavaScript, and leave a device only sealed in a setup kit.** You type a key or token into a native secure field that writes it straight to the device's Keychain. The host's Rust fetch substitutes it only for that service's allow-listed hosts; JavaScript sees only a placeholder. Keys never reach a model or the UI, and a stored key is never read back. The one way a key travels is a key typed for a [setup kit](architecture/setup-kits.md#keys-in-a-kit), sealed in Rust and written straight to the recipient's Keychain. Talk uses a short-lived Realtime session secret, never a stored key ([Secrets](architecture/trust.md#secrets)).
10. **Safety lives in code, not prose.** Run origin decides trust. A `beforeTool` gate enforces consent on every call. Approvals are answered by you on the bot's device or a device paired to it, and Allow needs biometrics or the passcode; from a paired device the hub checks a signature only that authentication unlocks.
11. **Few primitives, generic capabilities.** New abilities come from configuring connectors in Settings (device tools, Mac services, MCP servers, SSH hosts, web, skills), not from new architecture. No tool can add a connector. Tools are platform-neutral, and each device offers the ones it has.
12. **Honest about the platform.** On the Mac, Keep Running keeps the app (and the agent) up. On iOS, a run gets a short background task, routines catch up on Background App Refresh, and reminders are mirrored as local notifications so they fire on time. On Android, a run goes on for about three minutes after you leave, reminders fire on time by the system's alarms, and other routines that came due while the app was closed catch up when it opens.
13. **No Google services.** On Android the app uses only what the system itself provides, so it runs the same on a phone without Google's apps ([Platforms](architecture/platforms.md#decisions)).

## Topology

```mermaid
flowchart TB
    subgraph Device["A device: the Divergent app (Mac, iPhone, iPad, or Android)"]
        UI["NSH UI (TSX): Thread · Cards · Board · Tasks · Routines · Settings · Voice"]
        subgraph Host["divergent-host (Rust)"]
            H["Pi Durable Harness on QuickJS<br/>Thread (orchestrator) · workers · routines<br/>vault layer · artifacts · approvals"]
            HB["SQLite · fetch + secrets (Keychain) · timers<br/>codemode sandboxes · vault files (scoped)"]
        end
        Tools["Device tools: location · calendar · reminders · music · maps<br/>iPhone and iPad: Health · photos · alarms<br/>Mac: Shortcuts · Messages · local shell · SSH · stdio MCP · webhooks"]
        Glue["Platform glue: notifications · reminder mirror · widgets<br/>Live Activities · Share and Save Question drafts<br/>Mac: menu bar · Quick Ask · Keep Running · backups"]
        Store[("runtime store (SQLite)")]
        Vault[("vault folder: Markdown · SQLite · assets<br/>.divergent/ index (derived)")]
        UI <-->|"divergent-native module"| H
        H <--> HB
        HB <--> Tools
        H --- Store
        HB <--> Vault
        UI <--> Glue
    end

    H --- Providers["OpenAI · OpenRouter · DeepSeek<br/>Apple Foundation Models (the local tier)"]
    HB <-->|"encrypted tunnel: the client protocol (a Mac hub)"| Relay["Relay you run: tunnel rendezvous and fallback<br/>sealed push · sealed setup kits"]
    Relay <--> Paired["Paired iPhone, iPad or Android device<br/>opens the hub's bots"]
    HB --- Remote["HTTP MCP servers (Amap built in) · Brave or DeepSeek search · SSH hosts"]
    UI -.->|"Talk's Realtime mode on iPhone (short-lived session secret from the agent)"| Realtime["OpenAI Realtime"]
```

## Domain model

```mermaid
erDiagram
    Device ||--o{ Bot : "is home to"
    Device |o--o{ Device : "hub of (paired devices)"
    Bot ||--|| Thread : "has one main conversation"
    Bot ||--o{ Routine : schedules
    Bot ||--o{ Artifact : keeps
    Thread }o--o{ Artifact : "references"
    Thread ||--o{ Item : contains
    Thread ||--o{ Run : records
    Run ||--o{ Task : delegates
    Task ||--o{ Report : "receives typed reports"
    Role ||--o{ Task : configures
    Connector }o--|| Device : "device tools are served by"
    Thread ||--o{ Card : displays
    Approval ||--|| Card : "is presented as"

    Device {
        kind kind "phone, tablet, mac"
        platform platform "ios, macos, android"
        tools deviceTools "enabled in Settings"
    }
    Routine {
        trigger trigger
        check check "optional"
        text instruction
        mode delivery
    }
    Run {
        Origin origin
    }
    Task {
        text brief
        schema result_schema
    }
    Report {
        status status
        typed result
    }
    Artifact {
        schema schema
        json data
        js logic "derive, actions"
        tree views "card, page, widget"
    }
```

| Noun | Is | Backed by |
| --- | --- | --- |
| **Device** | A Mac, iPhone, iPad, or Android device running the app: the home of its bots and the only place its agent runs. Holds one Thread per bot and its keys, and serves its device tools. A Mac can be a **hub** for paired devices. | `divergent-host` in the NSH app ([Host](architecture/host.md)) + one runtime store, single tenant `me`, + one vault folder; pairing in [Devices](architecture/devices.md) |
| **Bot** | A persona with its own Thread, memory, routines, and model policy, on one home device. Start with one; more are cheap. | `app.bot` doc + persona text |
| **Thread** | The one long conversation you have with a bot on a device. | Pi Durable conversation in the device's store |
| **Run** | Work from one input to its answer. Its **Origin** (`user`, `routine`, `event`, `bot`, `worker`) decides trust and delivery. | Pi Durable run + `app.input` origin and source |
| **Task** | A unit of delegated work, done by a worker in its own conversation, ending in a typed **Report**. | Task-owned conversation + `app.tasks` doc |
| **Role** | A preset for a conversation: tier, tools, instructions, step limit. | Role prompt files + the role table ([Orchestration](architecture/orchestration.md#roles)) |
| **Connector** | A source of tools: device tools, Mac services, web, an MCP server, an SSH host. Added only in Settings; each has a write policy. | Durable extension, one namespace each |
| **Routine** | Something the bot does on its own: trigger, check, instruction, delivery. | `app.routines` doc + one sleeping task |
| **Card** | A typed item in the Thread: an approval, a decision, a task, a routine result, a reminder, and so on. The card types are listed once, in [App](architecture/app.md). | `app.card` entries |
| **Artifact** | Durable state with a view that the bot makes and you touch: a tracker, a list, a dashboard. Referenced in chat as a link or a live embed; pinned on the Board. | `app.artifact` docs: schema, data, pure JS logic, declarative views |
| **Approval** | A risky tool call parked until you decide, on the bot's device or a device paired to it. | `beforeTool` gate sleeping on a signal |
| **Memory** | What the bot knows about you beyond the visible window. | Facts, notes as vault files ([Vault](architecture/vault.md)) + the transcript archive |

## How a request flows

**Attended request** (you type, talk, use Quick Ask, or send a reviewed share draft):

1. The UI sends the input to the agent in the same app with a request ID.
2. The agent admits it to the Thread with `origin: user` and its source. If a run is already working, it becomes a **steer**, unless that run began with input from another bot (a room reply or a handoff). Then your message waits and starts its own turn, so it stays out of the shared reply.
3. The orchestrator answers directly, does quick reads through `codemode` (weather, calendar, search), or calls `delegate(role, brief, result_schema)` and gets a task ID back at once. A task card appears.
4. A **device tool** (location, music, Health) runs in process on the same device, under its own OS permissions ([Device tools](architecture/host.md#device-tools)).
5. Workers finish with `report(...)`, validated against the schema. The orchestrator writes **one concise answer**; its thinking and narration fold into steps. The answer streams to the Thread.
6. If the Thread isn't on screen, the answer arrives as a local notification ([Notifications](architecture/host.md#notifications)).

**Unattended run** (a routine or event):

1. A routine wakes on the agent's timers: on time on a Mac that stays up, late on iOS when the app was suspended. Webhooks (on the Mac) and MCP notifications arrive as signals.
2. A zero-model **check** decides whether anything is new. An optional classifier screens it. Then a fresh worker in the `routine` role runs the instruction under `origin: routine` or `event`, with stricter trust. A device tool without OS permission returns `unavailable`, and the run carries on without it.
3. Delivery is `direct` (a card), `assistant` (the orchestrator decides what to say), or silent (`NO_REPLY`), with a notification.
4. **Reminders** need no run: the agent fires them, and on iOS upcoming ones are also mirrored as local notifications, so they fire while the app is suspended ([Host › Reminders](architecture/host.md#reminders)).

## Subjects

| Doc | Read it for |
| --- | --- |
| [Host](architecture/host.md) | The agent in the app on each device: what it holds, the Mac setup, the client protocol, device tools, reminders, notifications, backups, offline behaviour |
| [Platforms](architecture/platforms.md) | iOS, iPadOS, macOS, and Android: the layers, the host contract on QuickJS, packaging, device tools per platform, entry points, background, what stays platform-only |
| [Runtime](architecture/runtime.md) | The one host in every app, the shared TypeScript core, storage, layering rules, providers and keys, model tiers, budgets, failure policy |
| [App](architecture/app.md) | The app: Thread UI, cards, entry points, voice, notifications, offline; the Mac window and menu bar; iPad |
| [Orchestration](architecture/orchestration.md) | The orchestrator seat, roles, where tools run, `delegate` / `await` / `report`, typed results, narration vs answers |
| [Capabilities](architecture/capabilities.md) | Connectors per device; device tools; Mac connectors; codemode, web, MCP, SSH; capability classes; how tools reach each role |
| [Routines](architecture/routines.md) | Schedules, events, watches, checks, screening, delivery, reminders |
| [Artifacts](architecture/artifacts.md) | Trackers, lists, dashboards: schema + data + pure JS logic + declarative views; actions; views over connectors; references in chat; the Board; blueprints; HTML pages |
| [Vault](architecture/vault.md) | Files over app: the vault folder, knowledge vs runtime state, layout, datasets and their private storage, the vault layer (outbox, materializer, conflicts, index), edits made outside the app, `vault_*` tools |
| [Memory and context](architecture/memory.md) | Persona, Facts, notes, archive, recall, context assembly, compaction, prompt-cache discipline |
| [Trust and safety](architecture/trust.md) | Run origins, capability classes, connector policy, the always-ask list, Settings changes, approvals on the device and from a paired one, untrusted content, secrets, away mode |
| [Bots](architecture/bots.md) | Multiple bots, bot-to-bot messages, rooms |
| [Devices](architecture/devices.md) | Home devices, the Mac hub, the relay, the tunnel, pairing, a hub's bots on a paired device, signed approvals, sealed push, unpairing |
| [Setup kits](architecture/setup-kits.md) | Prefilled setups sent as a link or QR code: what a kit holds, making one, sealed links with a PIN, applying one, keys in a kit |

## Build phases

The phases order the work; each builds on the ones before it.

| Phase | Goal | Contents |
| --- | --- | --- |
| **F · Foundation** | The agent in the app on every device | The app runs the QuickJS core in process on the Mac, iPhone, iPad, and Android, with keys in the Keychain or Keystore; the Mac adds a menu bar and Keep Running. |
| **0 · Thread** | One conversation, one orchestrator | Jarvis's Thread, where a device with one bot opens; persona and orchestrator role contract; origin and source on every input; narration rules |
| **1 · Delegation** | It does work, not just chat | Roles, `delegate`/`await`/`report` with `result_schema`, task cards, tiers per role |
| **2 · Reach** | It reaches you when you're not looking | Local notifications; approvals from notifications; reminder mirroring; background time on iOS; widgets and Live Activities; backups on the Mac |
| **3 · Proactive** | It acts on its own | Routines with checks, screening, and delivery modes on the agent's timers; webhooks on the Mac; the Inactivity pause; away mode |
| **4 · Memory** | It knows you | The vault and its layer, standing rules in the persona, Facts with decay, notes, recall, compaction hooks, memory flush, `stow` routine |
| **5 · Social** | Bots talk | The list of bots as the home screen, private bot Threads, handoffs, and rooms of one person's bots |
| **D · Devices** | Your Mac's bots on every device, and a one-step start for others | After Phase 2: the relay, the tunnel, pairing, a hub's bots on a paired device, signed approvals, sealed push; then setup kits ([Devices](architecture/devices.md), [Setup kits](architecture/setup-kits.md)) |
| **A · Artifacts** | It makes things you keep | v1 after Phase 1: artifact docs, logic sandbox, view vocabulary in NSH, actions, references in chat, the Board, blueprints. v2 (widgets, `refresh`) after Phase 3; v3 (HTML pages, MCP Apps, artifacts shared in rooms) with Phase 5 ([Artifacts](architecture/artifacts.md#build-order)) |

Platform-only work (Mac Messages, the local shell; on Android, **Later**, the assistant role and Live Updates) lands in whichever phase needs it, not as its own phase.

## Decisions

Each decision links to where the design carries it.

| # | Decision | Detail |
| --- | --- | --- |
| 1 | **Every bot lives on one device; a Mac can be a hub.** | The Mac, iPhone, iPad, and Android device each run the agent in process with their own bots, workers, routines, memory, and keys; Jarvis on the iPhone and Jarvis on the Mac are two bots. An iPhone, iPad or Android device paired to a Mac opens the Mac's bots through an encrypted tunnel and keeps nothing said there; nothing syncs, and one person's assistant never connects to another's ([Host](architecture/host.md), [Devices](architecture/devices.md)). |
| 2 | **`nsh package` builds the apps; Xcode and Gradle build only pieces.** | Every app embeds the agent's bytecode. Xcode: the `.appex` extensions (Share, Widgets with the Live Activity, Save Question), which run no agent and only write drafts or read the App Group. Android: a small jar of the classes only the system can start; **Later**, Gradle: one `.aar` with those that need resources too, such as widgets ([Platforms](architecture/platforms.md#packaging)). |
| 3 | **The app runs the core on `divergent-host` (QuickJS), in process, on every device.** | macOS and iOS privacy grants attach to the one app, and secrets stay in Rust. A Node dev host runs the same core for development and tests only; the apps never connect to it ([Runtime](architecture/runtime.md#the-node-dev-host)). |
| 4 | **The Tasks provider is chosen per device.** | Apple Reminders through EventKit, Google Tasks, or CalDAV, all behind `reminders_*` ([Routines](architecture/routines.md#reminders-and-todos)). |
| 5 | **Each device starts empty, except for a setup kit: there is no data import.** | A new install begins with an empty Thread and vault; a Mac can restore a backup of a Mac's vault and runtime store ([Host](architecture/host.md#backups)). A [setup kit](architecture/setup-kits.md) can prefill settings, bots with their personas, skills and keys, never a Thread, Facts, notes or datasets. |
| 6 | **The Mac backs up its own vault and runtime store nightly, sealed.** | 7 daily + 4 weekly, to a folder you choose (another disk, a synced drive); restoring onto a new Mac moves everything. iPhone and iPad backups are **Later** ([Host](architecture/host.md#backups)). |
| 7 | **The orchestrator gets read-only codemode with every read tool.** | ~4 KiB cap on printed output. Delegation is for cost and size. Safety is on actions: runs that read the web are **web-tainted**, and their writes go through `review`, else `ask` ([Trust](architecture/trust.md#web-taint)). |
| 8 | **No supervision brain.** | A code report router; System One classifiers where a yes/no fits (`screen`, `review`). A classifier on the router is deferred until the Thread gets noisy ([Orchestration](architecture/orchestration.md#report-routing)). |
| 9 | **The client protocol is in process, and over the tunnel for paired devices.** | The UI and the agent ship together in the same app, so the protocol has one version: no negotiation and no fallbacks for an older agent or UI. A paired device on another version is told which app to update and exchanges nothing else ([Host](architecture/host.md#client-protocol), [Devices](architecture/devices.md#using-a-hubs-bots)). |
| 10 | **Bots are equal, and concise.** | All bots on a device have the same tools, connectors and skills; each has its own Thread, persona and memory. One is primary: at the top of the list, asked by Quick Ask, Talk and widgets, and only ever replaced, never removed ([Bots](architecture/bots.md#equal-bots)). A connector, not a bot, carries the exception when only some bots should use it ([Capabilities](architecture/capabilities.md#which-bots-may-use-a-connection)). |
| 11 | **Artifacts are structured: schema + data + logic + declarative views, rendered natively.** | HTML only replaces a page, never the Thread embed or the Board tile ([Artifacts](architecture/artifacts.md#decisions)). |
| 12 | **Artifact logic is pure JS with an injected `std`, run only in `divergent-host`.** | Renderers bind a plain JSON view model and evaluate nothing ([Artifacts](architecture/artifacts.md#logic-pure-js)). |
| 13 | **The Board is a place, like Tasks and Routines.** | You open it from the bot's page on iPhone and compact iPad windows, and from the sidebar on the Mac and wide iPad windows; it is not pushed from the Thread header. Widgets give the glance outside the app ([Artifacts](architecture/artifacts.md#where-artifacts-appear)). |
| 14 | **Chat references artifacts with markdown `artifact:` links and embeds, checked by code at commit.** | [Artifacts](architecture/artifacts.md#referencing-artifacts-in-chat) |
| 15 | **A device tool runs on the device the agent runs on.** | A device offers only the tools it has and you enabled; a call without OS permission returns `unavailable`, and the run must cope ([Host](architecture/host.md#device-tools)). |
| 16 | **Files over app.** | Knowledge (Facts, notes, skills, assets) lives as plain files in a per-device vault folder, and datasets (`data/*.sqlite`) as SQLite files in the app's private storage; SQLite in `.divergent/` is only a derived index. Runtime state stays in the runtime store. Writes go through an outbox committed with the run, then a materializer writes the files; conflicts never overwrite. Edits made outside the app are adopted. A persona, which holds your standing rules, is not a file: any process could write one. The vault replaces any read-only Markdown export ([Vault](architecture/vault.md)). |
| 17 | **A relay you run connects devices, and holds only ciphertext.** | Tunnel rendezvous and fallback, sealed push to paired devices, and sealed setup kits until they are claimed. It never holds a key that opens them ([Devices](architecture/devices.md#the-relay)). |
| 18 | **Setup kits travel as a sealed link, opened once.** | The secret rides in the link's fragment, a kit with a key also needs a PIN, the relay hands a kit out once, and applying one is an admin change with authentication ([Setup kits](architecture/setup-kits.md)). |
| 19 | **The tunnel is tailcat, pinned per app version.** | Tailcat's wire format carries no stability promise, so each app version embeds one tailcat build, and a hub and its paired devices run the same app version anyway ([decision 9](#decisions)). The tunnel is user space inside `divergent-host`: no VPN profile and no system routes ([Devices](architecture/devices.md#the-tunnel)). |
| 20 | **The app updates itself from a public, signed feed.** | UI code reaches installed apps without a new app; anything native needs one, from the feed on the Mac and Android and from TestFlight or the App Store on iPhone and iPad ([Platforms](architecture/platforms.md#updates)). |

## Dependencies

What the design builds on, and what each provides:

| Dependency | Provides |
| --- | --- |
| **Pi Durable** | The durable agent harness: conversations, tasks, sleeps and signals, parked approvals (`beforeTool`), compaction, and usage (`pi.usage`), all in one SQLite store that survives a crash or restart |
| **`pi-ai`** | Pi's model package: streaming model calls to OpenAI, OpenRouter and DeepSeek ([Providers and keys](architecture/runtime.md#providers-and-keys)) |
| **models.dev** | An open database of model prices and limits, which the daily sync reads to keep the [model catalog](architecture/runtime.md#the-model-catalog) current; the app never contacts it |
| **`pi-mcp`** | Pi's MCP client for Streamable HTTP and stdio servers ([MCP servers](architecture/capabilities.md#mcp-servers)) |
| **`pi-telemetry`** | Pi's telemetry package: IDs only, no content ([Runtime](architecture/runtime.md#the-app)) |
| **`PiUI`** | Pi's typed generated-UI vocabulary, which artifact views extend ([Artifacts](architecture/artifacts.md#views-a-declarative-vocabulary)) |
| **NSH** (Native Shell) | The UI runtime: TSX rendered with native views on each platform, its `nsh/base` elements, native modules, and `nsh package` for the apps ([Platforms](architecture/platforms.md)) |
| **QuickJS** | The JavaScript engine `divergent-host` runs the agent core and each codemode script in ([Platforms](architecture/platforms.md#quickjs-on-every-device)) |
| **tailcat** | Tailscale's WireGuard data plane without its control plane, linked into `divergent-host` through its C API: an encrypted point-to-point tunnel from a hub to each paired device, with NAT traversal and DERP relaying, in user space ([Devices](architecture/devices.md#the-tunnel)) |
| **`derper`** | Tailscale's DERP relay server, which the household relay runs beside `divergent-relay` for tunnel rendezvous and fallback ([Devices](architecture/devices.md#the-relay)) |
| **APNs** | Push to paired iPhones and iPads, carrying only sealed notifications ([Devices](architecture/devices.md#notifications)) |
| **OpenAI Realtime** | Streaming speech for Talk's opt-in **Live Conversation** mode on the iPhone, through a short-lived session secret ([Runtime](architecture/runtime.md#models-and-tiers)) |

## Glossary

One line each; the link goes to the defining section.

- **Thread**: the one long conversation you have with a bot on its home device ([Domain model](#domain-model)).
- **Home device**: the device whose agent runs a bot; every bot has exactly one ([Devices](architecture/devices.md)).
- **Hub**: a Mac whose bots its paired devices open through the tunnel ([Devices](architecture/devices.md#roles)).
- **Paired device**: an iPhone, iPad or Android device paired to a hub; a client of its bots that keeps nothing said there ([Devices](architecture/devices.md#pairing)).
- **Relay**: the server you run for tunnel rendezvous and fallback, sealed push and sealed setup kits; it holds only ciphertext ([Devices](architecture/devices.md#the-relay)).
- **Tunnel**: the encrypted point-to-point link between a hub and one paired device, carrying only the client protocol ([Devices](architecture/devices.md#the-tunnel)).
- **Approval key**: a paired device's hardware-held key that signs Allow after device authentication ([Devices](architecture/devices.md#approvals-from-a-paired-device)).
- **Setup kit**: a sealed, prefilled setup sent as a link or QR code and applied once ([Setup kits](architecture/setup-kits.md)).
- **Run**: the work from one input to its answer, under one origin ([Domain model](#domain-model)).
- **Origin**: who started a run (`user`, `worker`, `routine`, `event`, `bot`), set by code; it decides trust ([Trust](architecture/trust.md#run-origin)).
- **Source**: how a `user` input arrived (`typed`, `voice`, `quick-ask`, …) ([Client protocol](architecture/host.md#client-protocol)).
- **Steer**: a message added to a busy run; it joins after the current tool round ([Orchestration](architecture/orchestration.md#the-orchestrator-seat)).
- **Follow-up**: an input queued to start its own turn once the busy run ends ([Orchestration](architecture/orchestration.md#the-orchestrator-seat)).
- **Card**: a typed item in the Thread; the card types are listed in [App](architecture/app.md#cards).
- **Artifact**: durable state with declarative views that the bot makes and you touch ([Artifacts](architecture/artifacts.md)).
- **Place**: a screen beside the Thread (the Library, the Board, Tasks, Routines, Notes), opened from the bot's page on a phone or from the sidebar ([App](architecture/app.md#surfaces)).
- **Tier**: a model slot (`fast`, `smart`, `cheap`, `local`, `classifier`, `voice`) mapped to a model in Settings ([Runtime](architecture/runtime.md#models-and-tiers)).
- **Model catalog**: the curated file of the models Divergent offers, their prices and limits, and each tier's setups (a model with an optional thinking level and OpenRouter providers), the first being the tier's default; synced daily, changed by hand ([Runtime](architecture/runtime.md#the-model-catalog)).
- **Role**: a conversation preset: tier, tools, instructions, step limit ([Orchestration](architecture/orchestration.md#roles)).
- **Step limit**: the most model steps a run may take; reaching it ends the run with **Continue** ([Runtime](architecture/runtime.md#failure-policy)).
- **Connector**: a source of tools with one namespace and a write policy, added only in Settings ([Capabilities](architecture/capabilities.md)).
- **Device tool**: a tool the device itself serves in process, such as `location_current` ([Host](architecture/host.md#device-tools)).
- **Codemode**: model-written JS in a sandbox whose only capability is calling tools; only printed output returns ([Capabilities](architecture/capabilities.md#codemode)).
- **`api(...)`**: the call a codemode script uses to discover deferred (MCP) tools ([Capabilities](architecture/capabilities.md#how-tools-reach-each-role)).
- **Harness**: Pi Durable's runtime over one store; on each device, the runtime store's only writer ([Runtime](architecture/runtime.md#the-app)).
- **Vault**: the per-device folder of plain files (Markdown, SQLite, media) that holds knowledge and is its source of truth ([Vault](architecture/vault.md)).
- **Runtime store**: the device's Pi Durable SQLite store for transcripts, tasks, routines, approvals, artifacts and usage ([Vault](architecture/vault.md#knowledge-and-runtime-state)).
- **Vault layer**: the one layer that indexes, validates and writes the vault ([Vault](architecture/vault.md#the-vault-layer)).
- **Outbox**: a pending vault write (file ID, path, base hash, content) committed to the runtime store with the run that made it ([Vault](architecture/vault.md#the-vault-layer)).
- **Materializer**: writes outbox entries to their files safely and idempotently, replaying them after a crash ([Vault](architecture/vault.md#the-vault-layer)).
- **Conflict copy**: the app's version of a file saved beside it as `<name> (conflict <date>).md` when the file changed underneath an edit ([Vault](architecture/vault.md#the-vault-layer)).
- **Dataset**: a SQLite file in the vault's private `data/` folder (app storage other apps can't read) with a Markdown declaration of its tables beside it; written by collectors, imports and `vault_append` ([Vault](architecture/vault.md#datasets)).
- **Collector**: a built-in, model-free job that copies one device source (Health, Calendar, Activity) into a dataset on a schedule ([Vault](architecture/vault.md#collectors)).
- **Sidecar**: the `<asset>.md` file beside an asset holding its ID, caption, source, capture metadata and extracted text ([Vault](architecture/vault.md#layout)).
- **`configure()`**: the Pi Durable call that applies a role's preset to a conversation ([Roles](architecture/orchestration.md#roles)).
- **`modelTools` / `callers` / `deferred`**: Pi Durable's tool settings: what the model is offered, who may call a tool (the model or codemode), and what loads only through search ([Capabilities](architecture/capabilities.md#how-tools-reach-each-role)).
- **`whenBusy`**: the submit option for an input that arrives while a run is busy: steer it in, or queue it as a follow-up ([Orchestration](architecture/orchestration.md#the-orchestrator-seat)).
- **`sleepUntil`**: Pi Durable's durable sleep until a time; it holds no process ([Routines](architecture/routines.md#the-routine-record)).
- **`harness.signal`**: delivers a durable signal that wakes a sleeping call, such as a parked approval ([Approvals](architecture/trust.md#approvals)).
- **`Approval.key`**: the signal key a parked approval sleeps on, a digest of the tool and its exact arguments ([Approvals](architecture/trust.md#approvals)).
- **`beforeTool`**: the gate hook that applies trust policy to every tool call ([Policy matrix](architecture/trust.md#policy-matrix)).
- **`beforeCompact`**: the compaction hook that supplies the summary prompt ([Compaction](architecture/memory.md#compaction)).
- **`pi.usage`**: Pi Durable's usage and cost record, which budgets read ([Cost controls](architecture/runtime.md#cost-controls)).
- **`PiUI`**: see [Dependencies](#dependencies).
- **`nshm`**: an NSH native module; `divergent-native` is the app's ([Runtime](architecture/runtime.md#the-app)).
- **`divergent-native`**: the app's native module: embeds the agent, serves device tools, holds Keychain access and backups ([Platforms](architecture/platforms.md#layers)).
- **`divergent-host`**: the Rust host that runs the agent core on QuickJS on every device ([Platforms](architecture/platforms.md#the-host-contract)).
- **`bot-state`**: the agent → UI message carrying a bot's Thread state, beside `view` ([Client protocol](architecture/host.md#client-protocol)).
- **`FieldFilter`**: an event trigger's filter on payload fields, deciding which events fire the routine ([Routines](architecture/routines.md#event-sources)).
- **`musicApp`**: the Node dev host setting that turns on the Mac Music app tools ([Runtime](architecture/runtime.md#the-node-dev-host)).
- **Open at Login**: macOS's login item, which Keep Running replaces while it is on ([The Mac](architecture/host.md#the-mac)).
- **Keep Running**: the Mac setting that starts the app at login and again after a crash ([The Mac](architecture/host.md#the-mac)).
- **System One classifier**: one cheap yes/no or enum call on the `classifier` tier, with no conversation ([Report routing](architecture/orchestration.md#report-routing)).
- **Receipt**: a stored acknowledgement: a webhook delivery's ID committed with its signal for dedupe ([Routines](architecture/routines.md#event-sources)).
- **Web taint**: the mark on a run that has read content someone else could supply ([Trust](architecture/trust.md#web-taint)).
- **Grant**: a per-tool permission made with **Always Allow This for …** on an approval card ([Approvals](architecture/trust.md#approvals)).
- **Always ask**: calls that ask whatever the policy ([Trust](architecture/trust.md#always-ask)).
- **Away mode**: a mandate in your words that lets routine writes pass review while you're away ([Trust](architecture/trust.md#away-mode)).
- **Inactivity pause**: non-reminder routines pause after N days without a message ([Routines](architecture/routines.md#hygiene)).
- **Handoff**: one bot's request to another, through `message_bot` ([Bots](architecture/bots.md#bot-to-bot-yours)).
- **Room**: two to eight of your bots in one discussion ([Bots](architecture/bots.md#rooms-for-one-person)).
- **Turn note**: the volatile, uncached block with time, state and recall at the end of each request ([Memory](architecture/memory.md#context-assembly)).
- **Preamble**: the text a model writes before its first tool call in a run, shown at the top of the answer ([Orchestration](architecture/orchestration.md#narration-and-answers)).
- **Narration**: text a model writes between tool calls; it stays in the answer's steps and is never a message ([Orchestration](architecture/orchestration.md#narration-and-answers)).
- **`NO_REPLY`**: the exact reply that ends a run with nothing posted ([Orchestration](architecture/orchestration.md#narration-and-answers)).

## Open questions

1. How late do routines run on iOS? Background App Refresh is at the system's discretion; is that good enough for briefs and watches, or do iPhone routines need a different design?
2. Beyond opening a hub's bots, should devices ever share anything (memory, personas, the Board), and how, given that nothing syncs?
3. Does the NSH transcript feel like a native UIKit one (only the live row updates while streaming; keyboard-following scroll) on iOS?
4. iPhone and iPad backups: where do they go, and how are they restored?
5. With both a Brave and a DeepSeek key set, which does web search use?
6. Does `web_fetch` need a DeepSeek key (DeepSeek Fetch), and how does it fetch pages without one?
7. Are the role step limits fixed defaults, or can you change them in Settings?
8. Does a grant (**Always Allow This for …**) also pass that tool's calls in unattended runs, or only in attended ones?
9. Do handoffs and room turns (`origin: bot`) count as unattended runs that the daily cap skips?
10. A removed bot's Thread stays in the runtime store, where nothing reads it, because the store cannot delete a conversation. Should removal erase it, and how, given that Mac backups also hold it?
11. Who runs the default relay for people who don't run their own, and is setting one up part of first run?
12. How does a hub's sealed notification reach an Android device without Google services? The app could hold its own connection to the relay, which needs a foreground service and its standing notification, or take it from a push app the user chooses (UnifiedPush).
13. Should devices fetch a newer [model catalog](architecture/runtime.md#the-model-catalog) between releases? It would keep prices and new models current without an update, but it needs somewhere to serve the file, which goes against having no server to keep up. A file that changes what every device does must only be able to change data fields (never how a model is called), and a wrong price would move the daily cap.
14. Who sends push for a relay you run? APNs accepts a notification for the app only with credentials its publisher holds, which a household's relay doesn't have: the relay could forward the sealed bytes to a push gateway the publisher runs, or this could fold into Open question 11.
15. Which model provider does **Settings → AI Service** recommend to someone new?
