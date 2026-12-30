# Divergent Architecture

> [!NOTE]
> Divergent is a server that runs everyone's bots, and one NSH (Native Shell) app for iPhone, iPad, Mac, and Android that is its client. **Each person has a private space on the server, and opens the same bots from every device** ([decision 1](#decisions)). This doc and the subject docs below describe the design; [Open questions](#open-questions) lists what is still undecided.

Divergent is a personal assistant in the spirit of Jarvis and Grok Bot. You talk to each of your bots in **one long conversation with one orchestrator**, on whichever device you use. A person starts with one bot, **Jarvis**; the ones they add are its equals, and all keep their answers short. The orchestrator answers quick things itself, delegates bigger things to **workers** that return **typed results**, and reports back concisely. It also wakes up on its own (schedules, events, watches) to remind, check, and offer help.

**The agent runs on a server you own**: a Linux PC or a Mac at home that stays on. It serves a few people who know and trust each other. Each has a **space**: a process, a database, a vault and keys of their own, encrypted under a key that comes from their devices ([Server](architecture/server.md)). The apps show the space, keep an encrypted copy for reading offline, and lend it their device's tools: your location, your Mac's Messages, Health ([Devices](architecture/devices.md)). One person is the **administrator**, who invites others and sets models and budgets, and can't open anyone else's space in the app ([Administration](architecture/administration.md)).

## Why a server

An assistant that acts on its own has to be running, and phones don't let apps run. One place that is always on means one Jarvis with one memory on every device, routines that fire on time, and work that goes on when you put the phone away. The costs: the machine at home has to stay on, or everyone's bots stop; a phone without a connection only shows its copy and queues what you send; what only a device can do needs that device connected; and the server can read a space while it works for it ([What this protects](architecture/server.md#what-this-protects)). No device runs an agent of its own as a fallback: two places that both think and remember would have to be merged, and they would be two Jarvises again.

## Constraints

1. **A space belongs to one person.** It runs one Pi Durable `Harness` over one SQLite file, the **runtime store**: the Threads, the orchestrator, workers, routines, artifacts, parked approvals and each bot's persona live there. Knowledge (Facts, notes, skills, assets, tabular data) lives in the space's **vault** ([Vault](architecture/vault.md)). Spaces share nothing.
2. **Devices are clients.** They submit input, answer, show, and serve tools. Their copy is a cache and never merged back; what they do offline is a queue of requests the space decides on ([Devices](architecture/devices.md)). Extensions (Share, Save Question) write drafts you review in the app; widgets are read-only.
3. **One UI, one core, one host.** The UI is TSX on NSH on every device. The agent is one TypeScript core, run by `divergent-host` (Rust, QuickJS) on the server, the same on Linux and macOS. Device tools are platform code behind one neutral interface ([Platforms](architecture/platforms.md)).
4. **One writer.** Each runtime store has exactly one writer: its space's Harness. The vault is written only through the vault layer, from outbox entries committed with the runs that made them. Every request from a device, including approval and decision answers, carries a request ID, so a retry never doubles.
5. **Pi Durable is the source of truth for runtime state; the vault is the source of truth for knowledge.** Conversations, tasks, sleeps, signals, approvals, artifacts, and usage live in the runtime store, and our own runtime state is stored as Durable documents beside them, so every change is one atomic commit. A knowledge write commits as an outbox entry in that same commit and is then written to its file; the vault's index is derived and disposable ([Vault](architecture/vault.md#the-vault-layer)).
6. **Code owns facts and mechanics; agents own judgment.** Schedules, trust rules, consent, budgets, result validation, and delivery are code. The model decides what to do within them.
7. **The transcript is a lossy index, not the truth.** Open tasks, pending decisions, and routines are read from the runtime store, and memory from the vault, and re-injected, so compaction or a restart never loses them.
8. **Typed at every boundary.** Tool parameters, worker results (`result_schema`), cards and their actions, artifacts (schema, views, actions), the client protocol, and device tools are all schemas.
9. **Keys never enter JavaScript.** You type a key or token into a native secure field; the app's Rust sends it to the server's, which stores it. The host's Rust fetch substitutes it only for that service's allow-listed hosts; JavaScript sees only a placeholder. Keys never reach a model or the UI, a stored key is never shown again, and none is sent to a device; only a local MCP program's key is entered and kept on the Mac that runs it. Talk uses a short-lived Realtime session secret, never a stored key ([Secrets](architecture/trust.md#secrets)).
10. **Safety lives in code, not prose.** Run origin decides trust. A `beforeTool` gate enforces consent on every call. Approvals are answered by the person the space belongs to, on any device of theirs; Allow carries a signature only biometrics or the passcode release, which the space checks, and for the riskiest tools the device that runs them checks too.
11. **Everything at rest is encrypted, and we say who can read what.** A space's data is unreadable on disk, in backups and to the relay. The running server and the model provider do read it, and the app says so ([Who can see what](architecture/trust.md#who-can-see-what)).
12. **Administration is limits, not access.** The administrator decides what is available and what it may cost. Personal choices stay within that, and nothing in administration shows or opens content ([Administration](architecture/administration.md)).
13. **Few primitives, generic capabilities.** New abilities come from configuring connectors in Settings (device tools, Mac services, MCP servers, SSH hosts, web, skills), not from new architecture. No tool can add a connector. Tools are platform-neutral, and each device offers the ones it has.
14. **Honest about what is reachable.** A phone can be asked for something only while its app runs, and a Mac's tools need its app open. A call says `unavailable` rather than guessing, and a copy a device shared ahead of time says how old it is.
15. **No Google services.** On Android the app uses only what the system itself provides, so it runs the same on a phone without Google's apps ([Platforms](architecture/platforms.md#decisions)).

## Topology

```mermaid
flowchart TB
    subgraph Server["The server (a Linux PC or Mac that stays on)"]
        Manager["Manager: people · limits · shared keys<br/>usage ledger · backups · updates"]
        subgraph SpaceA["A person's space (one process, own account)"]
            H["divergent-host: Pi Durable Harness on QuickJS<br/>Threads (orchestrators) · workers · routines<br/>vault layer · artifacts · approvals"]
            Store[("runtime store (SQLite)<br/>vault · datasets · own keys<br/>encrypted under the space key")]
            H --- Store
        end
        SpaceB["Another person's space"]
        Manager <-->|"limits, reservations, health: never content"| H
        Manager <--> SpaceB
    end

    subgraph Devices["That person's devices: the Divergent app"]
        Phone["iPhone · iPad · Android<br/>UI · encrypted cache · queue · mirrored reminders<br/>location, calendar, Health, photos, alarms"]
        Mac["Mac<br/>the same, and Messages · Shortcuts · Music<br/>local shell · local MCP programs · vault folder"]
    end

    Phone <-->|"encrypted tunnel: client protocol, device tools"| H
    Mac <-->|"encrypted tunnel"| H
    Relay["Relay (small public server, ciphertext only)<br/>rendezvous and fallback · sealed push · sealed invitations"]
    H -.-> Relay
    Relay -.-> Phone
    H --- Providers["OpenAI · OpenRouter · DeepSeek"]
    H --- Remote["HTTP MCP servers (Amap built in) · Brave or DeepSeek search · SSH hosts"]
    Phone -.->|"Talk's Realtime mode on iPhone (short-lived session secret)"| Realtime["OpenAI Realtime"]
```

## Domain model

```mermaid
erDiagram
    Server ||--|{ Space : runs
    Person ||--|| Space : owns
    Person ||--|{ Device : uses
    Server ||--|| Person : "is administered by"
    Space ||--|{ Bot : "is home to"
    Bot ||--|| Thread : "has one main conversation"
    Bot ||--o{ Routine : schedules
    Bot ||--o{ Artifact : keeps
    Thread }o--o{ Artifact : "references"
    Thread ||--o{ Item : contains
    Thread ||--o{ Run : records
    Run ||--o{ Task : delegates
    Task ||--o{ Report : "receives typed reports"
    Role ||--o{ Task : configures
    Connector }o--|| Space : "is set up in"
    Device ||--o{ Connector : "serves device tools for"
    Thread ||--o{ Card : displays
    Approval ||--|| Card : "is presented as"

    Device {
        kind kind "phone, tablet, mac"
        platform platform "ios, macos, android"
        keys publicKeys "tunnel, approval, notification"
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
| **Server** | The machine that stays on and runs every space. | The manager + one set of processes per space ([Server](architecture/server.md)) |
| **Space** | One person's private part of the server: their bots, Threads, vault, settings and keys, encrypted under their space key. | `divergent-host`, one runtime store, one vault ([Server](architecture/server.md#what-it-holds)) |
| **Person** | Somebody with a space. One is the administrator. | The manager's database ([Administration](architecture/administration.md)) |
| **Device** | A Mac, iPhone, iPad, or Android device running the app: a client of one space that also serves its own tools. | The space's roster ([Devices](architecture/devices.md)) |
| **Bot** | A persona with its own Thread, memory, routines, and model policy, the same on every device of its person. Start with one; more are cheap. | `app.bot` doc + persona text |
| **Thread** | The one long conversation you have with a bot. | Pi Durable conversation in the space's store |
| **Run** | Work from one input to its answer. Its **Origin** (`user`, `routine`, `event`, `bot`, `worker`) decides trust and delivery. | Pi Durable run + `app.input` origin and source |
| **Task** | A unit of delegated work, done by a worker in its own conversation, ending in a typed **Report**. | Task-owned conversation + `app.tasks` doc |
| **Role** | A preset for a conversation: tier, tools, instructions, step limit. | Role prompt files + the role table ([Orchestration](architecture/orchestration.md#roles)) |
| **Connector** | A source of tools: device tools, Mac services, web, an MCP server, an SSH host. Added only in Settings; each has a write policy. | Durable extension, one namespace each |
| **Routine** | Something the bot does on its own: trigger, check, instruction, delivery. | `app.routines` doc + one sleeping task |
| **Card** | A typed item in the Thread: an approval, a decision, a task, a routine result, a reminder, and so on. The card types are listed once, in [App](architecture/app.md). | `app.card` entries |
| **Artifact** | Durable state with a view that the bot makes and you touch: a tracker, a list, a dashboard. Referenced in chat as a link or a live embed; pinned on the Board. | `app.artifact` docs: schema, data, pure JS logic, declarative views |
| **Approval** | A risky tool call parked until you decide, on any of your devices. | `beforeTool` gate sleeping on a signal |
| **Memory** | What the bot knows about you beyond the visible window. | Facts, notes as vault files ([Vault](architecture/vault.md)) + the transcript archive |

## How a request flows

**Attended request** (you type, talk, use Quick Ask, or send a reviewed share draft):

1. The app sends the input to your space through its tunnel, with a request ID. Without a connection it waits in the device's queue.
2. The space admits it to the Thread with `origin: user` and its source. If a run is already working, it becomes a **steer**, unless that run began with input from another bot (a room reply or a handoff). Then your message waits and starts its own turn, so it stays out of the shared reply.
3. The orchestrator answers directly, does quick reads through `codemode` (weather, calendar, search), or calls `delegate(role, brief, result_schema)` and gets a task ID back at once. A task card appears.
4. Each model call on a shared key first reserves its cost against your budget ([Budgets](architecture/administration.md#budgets)).
5. A **device tool** (location, music, Health) is sent to the device you are asking from, or another of yours that offers it, and runs there under its own OS permissions ([Device tools](architecture/server.md#device-tools)).
6. Workers finish with `report(...)`, validated against the schema. The orchestrator writes **one concise answer**; its thinking and narration fold into steps. The answer streams to every device that shows the Thread.
7. If none does, the answer arrives as a notification ([Notifications](architecture/server.md#notifications)). Putting the phone away doesn't stop anything.

**Unattended run** (a routine or event):

1. A routine wakes on the space's timers, on time. Webhooks and MCP notifications arrive as signals. A locked space waits, and catches up once it is unlocked.
2. A zero-model **check** decides whether anything is new. An optional classifier screens it. Then a fresh worker in the `routine` role runs the instruction under `origin: routine` or `event`, with stricter trust. A device tool nobody serves now returns `unavailable`, or the copy a device shared ahead of time, and the run carries on.
3. Delivery is `direct` (a card), `assistant` (the orchestrator decides what to say), or silent (`NO_REPLY`), with a notification.
4. **Reminders** need no run: the space fires them, and phones and tablets also mirror the ones to come, so they fire without a connection ([Reminders](architecture/server.md#reminders)).

## Subjects

| Doc | Read it for |
| --- | --- |
| [Server](architecture/server.md) | What runs on the server, spaces and how they lock, the Linux and Mac setups, the client protocol, device tools, reminders, notifications, backups, moving, offline behaviour |
| [Administration](architecture/administration.md) | The administrator's role, the three levels of settings, models, budgets and how they are enforced, tools, resources, people, what the administrator sees |
| [Invitations](architecture/invitations.md) | How a person joins: links, the PIN, what they agree to, starter setups |
| [Platforms](architecture/platforms.md) | The app on iOS, iPadOS, macOS, and Android and the server on Linux and macOS: the layers, the host contract on QuickJS, packaging, updates, device tools per platform, entry points, background, what stays platform-only |
| [Runtime](architecture/runtime.md) | The host, the shared TypeScript core, storage, layering rules, providers and keys, model tiers, personal cost controls, failure policy |
| [App](architecture/app.md) | The app: Thread UI, cards, entry points, voice, notifications, offline; the Mac window and menu bar; iPad |
| [Orchestration](architecture/orchestration.md) | The orchestrator seat, roles, where tools run, `delegate` / `await` / `report`, typed results, narration vs answers |
| [Capabilities](architecture/capabilities.md) | Connectors per device; device tools; Mac connectors; codemode, web, MCP, SSH; capability classes; how tools reach each role |
| [Routines](architecture/routines.md) | Schedules, events, watches, checks, screening, delivery, reminders |
| [Artifacts](architecture/artifacts.md) | Trackers, lists, dashboards: schema + data + pure JS logic + declarative views; actions; views over connectors; references in chat; the Board; blueprints; HTML pages |
| [Vault](architecture/vault.md) | Files over app: the vault, how it is stored on the server, the folder on a Mac, knowledge vs runtime state, layout, datasets, the vault layer (outbox, materializer, conflicts, index), edits made outside the app, `vault_*` tools |
| [Memory and context](architecture/memory.md) | Persona, Facts, notes, archive, recall, context assembly, compaction, prompt-cache discipline |
| [Trust and safety](architecture/trust.md) | Who can see what, run origins, capability classes, connector policy, the always-ask list, Settings changes, approvals, untrusted content, secrets, away mode |
| [Bots](architecture/bots.md) | Multiple bots, bot-to-bot messages, rooms |
| [Devices](architecture/devices.md) | The relay, the tunnel, the roster, adding and removing devices, the cache and the queue, device notes, signed approvals, sealed push |

## Build phases

The phases order the work; each builds on the ones before it.

| Phase | Goal | Contents |
| --- | --- | --- |
| **F · Foundation** | The agent on the server | `divergent-host` stands apart from the app and runs as a service on Linux; the manager, one space, encryption at rest, the space key and unlocking; the tunnel in every app, Android included; the client protocol with versions and catching up |
| **0 · Thread** | One conversation, one orchestrator | Jarvis's Thread, where a device with one bot opens; persona and orchestrator role contract; origin and source on every input; narration rules |
| **1 · Delegation** | It does work, not just chat | Roles, `delegate`/`await`/`report` with `result_schema`, task cards, tiers per role |
| **2 · Reach** | It reaches you when you're not looking | The relay's push for iPhone, iPad and Android; signed approvals; reminder mirroring; the cache and the queue; widgets and Live Activities; backups and moving the server |
| **3 · Proactive** | It acts on its own | Routines with checks, screening, and delivery modes on the space's timers; webhooks; the Inactivity pause; away mode |
| **4 · Memory** | It knows you | The vault and its layer, standing rules in the persona, Facts with decay, notes, recall, compaction hooks, memory flush, `stow` routine |
| **5 · Social** | Bots talk | The list of bots as the home screen, private bot Threads, handoffs, and rooms of one person's bots |
| **D · Devices** | Your devices lend their tools | After Phase 2: device tools over the protocol, first the Mac's, then the phone's; data shared ahead of time; the vault folder on a Mac; bringing in earlier bots, after which no app runs an agent |
| **P · People** | A server for more than one | After Phase 2: spaces under their own accounts, invitations and starter setups, administration, budgets with reservations, resource limits; the server on a Mac |
| **A · Artifacts** | It makes things you keep | v1 after Phase 1: artifact docs, logic sandbox, view vocabulary in NSH, actions, references in chat, the Board, blueprints. v2 (widgets, `refresh`) after Phase 3; v3 (HTML pages, MCP Apps, artifacts shared in rooms) with Phase 5 ([Artifacts](architecture/artifacts.md#build-order)) |

Platform-only work (Messages and the local shell on the Mac; on Android, **Later**, the assistant role and Live Updates) lands in whichever phase needs it, not as its own phase.

## Decisions

Each decision links to where the design carries it.

| # | Decision | Detail |
| --- | --- | --- |
| 1 | **Bots live on a server, one space per person; every app is a client.** | One machine that stays on runs each person's bots, workers, routines, memory, and keys in a space of its own. The same Jarvis is on all of a person's devices. No device runs an agent, as a fallback either: two writers would have to be merged. Spaces share nothing, and one person's bots never talk to another's ([Server](architecture/server.md), [Devices](architecture/devices.md)). |
| 2 | **`nsh package` builds the apps; Xcode and Gradle build only pieces.** | Every app embeds the agent's bytecode. Xcode: the `.appex` extensions (Share, Widgets with the Live Activity, Save Question), which run no agent and only write drafts or read the App Group. Android: a small jar of the classes only the system can start; **Later**, Gradle: one `.aar` with those that need resources too, such as widgets ([Platforms](architecture/platforms.md#packaging)). |
| 3 | **The core runs on `divergent-host` (QuickJS), on the server.** | The same Rust host and bytecode on Linux and macOS, with secrets, encryption and paths handled beneath JavaScript. A Node dev host runs the same core for development and tests only ([Runtime](architecture/runtime.md#the-node-dev-host)). |
| 4 | **The Tasks provider is chosen per person.** | Apple Reminders through a device's EventKit, or Google Tasks or CalDAV from the server, all behind `reminders_*` ([Routines](architecture/routines.md#reminders-and-todos)). |
| 5 | **A space starts empty, except for a starter setup and bots brought in from an earlier app.** | An [invitation](architecture/invitations.md) can bring personas, bots, skills and paused routines, never a Thread, Facts, notes, datasets or keys. Bots from an app that ran them itself arrive as bots of their own and are never merged ([Bringing in earlier bots](architecture/server.md#bringing-in-earlier-bots)). |
| 6 | **The server backs up every space nightly, still encrypted.** | 7 daily + 4 weekly, to a folder the administrator chooses. A space's archive opens only with its person's devices or recovery code; the server's part with the server recovery code. Restoring on another machine moves everything ([Server](architecture/server.md#backups)). |
| 7 | **The orchestrator gets read-only codemode with every read tool.** | ~4 KiB cap on printed output. Delegation is for cost and size. Safety is on actions: runs that read the web are **web-tainted**, and their writes go through `review`, else `ask` ([Trust](architecture/trust.md#web-taint)). |
| 8 | **No supervision brain.** | A code report router; System One classifiers where a yes/no fits (`screen`, `review`). A classifier on the router is deferred until the Thread gets noisy ([Orchestration](architecture/orchestration.md#report-routing)). |
| 9 | **The client protocol is versioned.** | Apps come from stores and update on their own time, so both sides say which versions they speak, and a server speaks its own and the one before. With none in common, the app says what to update and shows its cache ([Client protocol](architecture/server.md#client-protocol)). |
| 10 | **Bots are equal, and concise.** | All bots in a space have the same tools, connectors and skills; each has its own Thread, persona and memory. One is primary: at the top of the list, asked by Quick Ask, Talk and widgets, and only ever replaced, never removed ([Bots](architecture/bots.md#equal-bots)). A connector, not a bot, carries the exception when only some bots should use it ([Capabilities](architecture/capabilities.md#which-bots-may-use-a-connection)). |
| 11 | **Artifacts are structured: schema + data + logic + declarative views, rendered natively.** | HTML only replaces a page, never the Thread embed or the Board tile ([Artifacts](architecture/artifacts.md#decisions)). |
| 12 | **Artifact logic is pure JS with an injected `std`, run only in `divergent-host`.** | Renderers bind a plain JSON view model and evaluate nothing ([Artifacts](architecture/artifacts.md#logic-pure-js)). |
| 13 | **The Board is a place, like Tasks and Routines.** | You open it from the bot's page on iPhone and compact iPad windows, and from the sidebar on the Mac and wide iPad windows; it is not pushed from the Thread header. Widgets give the glance outside the app ([Artifacts](architecture/artifacts.md#where-artifacts-appear)). |
| 14 | **Chat references artifacts with markdown `artifact:` links and embeds, checked by code at commit.** | [Artifacts](architecture/artifacts.md#referencing-artifacts-in-chat) |
| 15 | **A device tool runs on a device of the person's, chosen by code.** | The one they ask from, else the one chosen for that group of tools. When none is reachable the call returns `unavailable`, and the run must cope ([Server](architecture/server.md#device-tools)). |
| 16 | **Files over app.** | Knowledge (Facts, notes, skills, assets) is plain files, and datasets are SQLite files. On the server they are encrypted at rest; a Mac can keep them as a normal folder that stays in step, and anyone can export theirs in open formats. SQLite in `.divergent/` is only a derived index. Runtime state stays in the runtime store. Writes go through an outbox committed with the run, then a materializer writes the files; conflicts never overwrite. Edits made outside the app are adopted. A persona, which holds your standing rules, is not a file: any process could write one ([Vault](architecture/vault.md)). |
| 17 | **A relay the administrator runs connects devices, and holds only ciphertext.** | Tunnel rendezvous and fallback, sealed push, and sealed invitations until they are claimed. It never holds a key that opens them ([Devices](architecture/devices.md#the-relay)). |
| 18 | **People join by a sealed invitation, opened once.** | The secret rides in the link's fragment, a PIN goes separately, the relay hands it out once, and it leads only to an empty space. It never carries a key ([Invitations](architecture/invitations.md)). |
| 19 | **The tunnel is tailcat, pinned.** | Tailcat's wire format carries no stability promise, so a server and its apps embed builds known to work together, and changing it is a new [protocol version](#decisions): a server listens with both builds while it speaks both. The tunnel is user space inside the app and the server: no VPN profile and no system routes ([Devices](architecture/devices.md#the-tunnel)). |
| 20 | **The apps and the server update themselves from a public, signed feed.** | UI code reaches installed apps without a new app; anything native needs one, from the feed on the Mac and Android and from TestFlight or the App Store on iPhone and iPad ([Platforms](architecture/platforms.md#updates)). |
| 21 | **One process, database and set of keys per person.** | Not one shared database with rows per person. It keeps the one-writer design, contains a crash or a bug, and lets one person move to another server ([Server](architecture/server.md#what-runs)). |
| 22 | **A space is encrypted under a key from its person's devices, held only in memory.** | After a restart it is locked until one of their devices opens it. Keeping the keys on the server would restart bots by themselves, and let its administrator open everything ([Locked and unlocked](architecture/server.md#locked-and-unlocked)). |
| 23 | **We don't claim that the server can't see your data.** | It has to read what it works on. Hiding it from the operator needs hardware-isolated servers, which are **Later** ([What this protects](architecture/server.md#what-this-protects)). |
| 24 | **Budgets are hard limits, reserved before each call.** | At the limit a person goes on with a cheaper model for a small allowance, then stops, unless the administrator chooses to stop at once ([Budgets](architecture/administration.md#budgets)). |
| 25 | **The administrator can restrict, never read or approve.** | Restrictions tighten a person's safety settings and never loosen them ([Administration](architecture/administration.md)). |
| 26 | **The device that runs a risky tool checks the approval itself.** | Someone who took over the server still couldn't read a Mac's Messages or use its shell ([Signed approvals](architecture/devices.md#signed-approvals)). |
| 27 | **The home network is closed to people's spaces and open to the administrator's.** | The server sits inside somebody's home. Whoever runs it reaches all of that anyway, and wants their bots to; somebody they invite gets the addresses the administrator opens and the connections they share, and nothing beside them ([Administration](architecture/administration.md#tools)). |
| 28 | **Linux is the server's first platform; Apple's tools come from a Mac beside it.** | systemd isolates and limits each space without a part of our own, and the same setup runs on a hosted machine. A Mac that is on and logged in lends Messages, Shortcuts and the like, wherever the server is ([On Linux](architecture/server.md#on-linux)). |
| 29 | **SSH goes out from the server, with a key per space.** | Checking a homelab host shouldn't depend on a Mac being on. A host only a Mac can reach goes through that Mac ([SSH hosts](architecture/capabilities.md#ssh-hosts)). |

## Dependencies

What the design builds on, and what each provides:

| Dependency | Provides |
| --- | --- |
| **Pi Durable** | The durable agent harness: conversations, tasks, sleeps and signals, parked approvals (`beforeTool`), compaction, and usage (`pi.usage`), all in one SQLite store that survives a crash or restart |
| **`pi-ai`** | Pi's model package: streaming model calls to OpenAI, OpenRouter and DeepSeek ([Providers and keys](architecture/runtime.md#providers-and-keys)) |
| **models.dev** | An open database of model prices and limits, which the daily sync reads to keep the [model catalog](architecture/runtime.md#the-model-catalog) current; the app never contacts it |
| **`pi-mcp`** | Pi's MCP client for Streamable HTTP and stdio servers ([MCP servers](architecture/capabilities.md#mcp-servers)) |
| **`pi-telemetry`** | Pi's telemetry package: IDs only, no content ([Runtime](architecture/runtime.md#the-host)) |
| **`PiUI`** | Pi's typed generated-UI vocabulary, which artifact views extend ([Artifacts](architecture/artifacts.md#views-a-declarative-vocabulary)) |
| **NSH** (Native Shell) | The UI runtime: TSX rendered with native views on each platform, its `nsh/base` elements, native modules, and `nsh package` for the apps ([Platforms](architecture/platforms.md)) |
| **nsh-ui** | NSH's component library, in Rust and compiled into the app: the controls the UI is made of, all drawn from the tokens of one theme file ([The `ui` layer](DESIGN.md#the-ui-layer)). Each NSH release line has a line of nsh-ui's, and the two move together ([Updates](architecture/platforms.md#updates)) |
| **Figtree** | The app's typeface, under the SIL Open Font License |
| **QuickJS** | The JavaScript engine `divergent-host` runs the agent core and each codemode script in ([Platforms](architecture/platforms.md#quickjs)) |
| **tailcat** | Tailscale's WireGuard data plane without its control plane, linked into the app and `divergent-host` through its C API: an encrypted point-to-point tunnel from a space to each device, with NAT traversal and DERP relaying, in user space ([Devices](architecture/devices.md#the-tunnel)) |
| **SQLCipher** | SQLite with every page encrypted, for the runtime store, datasets and index on the server and the cache on devices ([Vault](architecture/vault.md#how-the-vault-is-stored)) |
| **`derper`** | Tailscale's DERP relay server, which the relay runs beside `divergent-relay` for tunnel rendezvous and fallback ([Devices](architecture/devices.md#the-relay)) |
| **APNs** | Push to iPhones and iPads, carrying only sealed notifications, sent by the relay of the app's publisher ([Devices](architecture/devices.md#notifications)) |
| **OpenAI Realtime** | Streaming speech for Talk's opt-in **Live Conversation** mode on the iPhone, through a short-lived session secret ([Runtime](architecture/runtime.md#models-and-tiers)) |

## Glossary

One line each; the link goes to the defining section.

- **Server**: the machine that stays on and runs every space ([Server](architecture/server.md)).
- **Space**: one person's private part of the server ([Server](architecture/server.md#what-runs)).
- **Manager**: the server's part that starts spaces and holds people, limits and shared keys, never content ([Server](architecture/server.md#what-runs)).
- **Administrator**: the person who runs the server: people, models, budgets, tools ([Administration](architecture/administration.md)).
- **Space key**: the key a space is encrypted under, from its person's devices ([Server](architecture/server.md#locked-and-unlocked)).
- **Keeper**: the small process that holds an unlocked space's key in memory ([Server](architecture/server.md#what-runs)).
- **Locked**: a space whose key the server doesn't hold, so its bots wait ([Server](architecture/server.md#locked-and-unlocked)).
- **Recovery code**: opens a person's space when they have no device left ([Server](architecture/server.md#the-recovery-code)). The **server recovery code** opens the server's part of a backup ([Backups](architecture/server.md#backups)).
- **Generation**: a number each restore raises, so devices refuse an older copy of a server ([Moving the server](architecture/server.md#moving-the-server)).
- **Roster**: a space's signed list of devices ([Devices](architecture/devices.md#the-roster)).
- **Relay**: the public server for tunnel rendezvous and fallback, sealed push and sealed invitations; it holds only ciphertext ([Devices](architecture/devices.md#the-relay)).
- **Tunnel**: the encrypted point-to-point link between a space and one device, carrying only the client protocol ([Devices](architecture/devices.md#the-tunnel)).
- **Cache**: a device's encrypted copy of what it shows ([Devices](architecture/devices.md#the-cache)).
- **Queue**: what you sent without a connection, waiting on the device ([Devices](architecture/devices.md#the-queue)).
- **Device note**: a note that never leaves its device ([Devices](architecture/devices.md#device-notes)).
- **Approval key**: a device's hardware-held key that signs Allow after device authentication ([Devices](architecture/devices.md#signed-approvals)).
- **Invitation**: a sealed link that gives a person a new space ([Invitations](architecture/invitations.md)).
- **Starter setup**: what an invitation can bring: personas, bots, skills, routines ([Invitations](architecture/invitations.md#starter-setups)).
- **Reservation**: the cost set aside for a model call before it is made ([Budgets](architecture/administration.md#budgets)).
- **Economy model**, **allowance**: what a person goes on with after reaching their limit, and for how much ([Budgets](architecture/administration.md#budgets)).
- **Mirror**: a normal folder on a Mac kept in step with the vault ([Vault](architecture/vault.md#the-mac-mirror)); also the reminders a phone schedules itself ([Reminders](architecture/server.md#reminders)).
- **Thread**: the one long conversation you have with a bot ([Domain model](#domain-model)).
- **Run**: the work from one input to its answer, under one origin ([Domain model](#domain-model)).
- **Origin**: who started a run (`user`, `worker`, `routine`, `event`, `bot`), set by code; it decides trust ([Trust](architecture/trust.md#run-origin)).
- **Source**: how a `user` input arrived (`typed`, `voice`, `quick-ask`, …) ([Client protocol](architecture/server.md#client-protocol)).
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
- **Device tool**: a tool one of your devices serves to your bots, such as `location_current` ([Server](architecture/server.md#device-tools)).
- **Codemode**: model-written JS in a sandbox whose only capability is calling tools; only printed output returns ([Capabilities](architecture/capabilities.md#codemode)).
- **`api(...)`**: the call a codemode script uses to discover deferred (MCP) tools ([Capabilities](architecture/capabilities.md#how-tools-reach-each-role)).
- **Harness**: Pi Durable's runtime over one store; in each space, the runtime store's only writer ([Runtime](architecture/runtime.md#the-host)).
- **Vault**: a space's plain files (Markdown, SQLite, media), which hold knowledge and are its source of truth ([Vault](architecture/vault.md)).
- **Runtime store**: a space's Pi Durable SQLite store for transcripts, tasks, routines, approvals, artifacts and usage ([Vault](architecture/vault.md#knowledge-and-runtime-state)).
- **Vault layer**: the one layer that indexes, validates and writes the vault ([Vault](architecture/vault.md#the-vault-layer)).
- **Outbox**: a pending vault write (file ID, path, base hash, content) committed to the runtime store with the run that made it ([Vault](architecture/vault.md#the-vault-layer)).
- **Materializer**: writes outbox entries to their files safely and idempotently, replaying them after a crash ([Vault](architecture/vault.md#the-vault-layer)).
- **Conflict copy**: the app's version of a file saved beside it as `<name> (conflict <date>).md` when the file changed underneath an edit ([Vault](architecture/vault.md#the-vault-layer)).
- **Dataset**: a SQLite file in the vault's `data/` with a Markdown declaration of its tables beside it; written by collectors, imports and `vault_append` ([Vault](architecture/vault.md#datasets)).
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
- **`nshm`**: an NSH native module; `divergent-native` is the app's ([Platforms](architecture/platforms.md#layers)).
- **`divergent-native`**: the app's native module: the tunnel, the cache and queue, device tools, signing, and the device's keys ([Platforms](architecture/platforms.md#layers)).
- **`divergent-host`**: the Rust host that runs the agent core on QuickJS in each space ([Platforms](architecture/platforms.md#the-host-contract)).
- **`FieldFilter`**: an event trigger's filter on payload fields, deciding which events fire the routine ([Routines](architecture/routines.md#event-sources)).
- **`musicApp`**: the Node dev host setting that turns on the Mac Music app tools ([Runtime](architecture/runtime.md#the-node-dev-host)).
- **Open at Login**: macOS's login item, which Keep Running replaces while it is on ([The Mac app](architecture/server.md#the-mac-app)).
- **Keep Running**: the Mac setting that starts the app at login and again after a crash, so its tools stay available ([The Mac app](architecture/server.md#the-mac-app)).
- **System One classifier**: one cheap yes/no or enum call on the `classifier` tier, with no conversation ([Report routing](architecture/orchestration.md#report-routing)).
- **System One model**: a model that answers typed questions about a state with probabilities, and writes no text; what the `classifier` tier runs on where a key reaches one ([Runtime](architecture/runtime.md#system-one-models)).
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

1. How many spaces does a desktop computer run comfortably beside its everyday use? The defaults for [resources](architecture/administration.md#resources) are a starting point.
2. Could a phone unlock a space from its notification extension, without the app being opened? It would shorten the wait after a restart, but the space key would have to be readable while the phone is locked.
3. Does the NSH transcript feel like a native UIKit one (only the live row updates while streaming; keyboard-following scroll) on iOS?
4. Does tailcat hold a connection on Android at an acceptable cost in battery?
5. With both a Brave and a DeepSeek key set, which does web search use?
6. Does `web_fetch` need a DeepSeek key (DeepSeek Fetch), and how does it fetch pages without one?
7. Are the role step limits fixed defaults, or can you change them in Settings?
8. Does a grant (**Always Allow This for …**) also pass that tool's calls in unattended runs, or only in attended ones?
9. Do handoffs and room turns (`origin: bot`) count as unattended runs that the personal daily cap skips?
10. A removed bot's Thread stays in the runtime store, where nothing reads it, because the store cannot delete a conversation. Should removal erase it, and how, given that backups also hold it?
11. Should the publisher's push gateway serve relays run by others, and how does it tell them from abuse?
12. How does Android's standing connection behave on phones whose makers stop background apps, and is a push app the person chooses (UnifiedPush) needed from the start?
13. Should a server fetch a newer [model catalog](architecture/runtime.md#the-model-catalog) between releases? It would keep prices and new models current without an update. A file that changes what every space does must only be able to change data fields (never how a model is called), and a wrong price would move everyone's budgets.
14. Can the space's daily work with a shared location, calendar or reminders copy be bounded so that a phone's battery doesn't notice?
15. Which model provider does **Administration → Models and Keys** recommend to someone new?
16. Should people on one server be able to share anything (a room, a page of the Board, a dataset), given that spaces share nothing?
17. [Recall](architecture/memory.md#context-assembly) ranks every message of a Thread that shares a word with yours, so each turn takes a little longer as the Thread grows. Should words get an index of their own, with three-character runs only for text without spaces? It is much quicker, but no longer finds a word inside a longer one.
18. When someone hibernates a computer that is also the server, the system writes its memory to disk, unlocked spaces included. Should the server refuse hibernation, or lock every space before it?
