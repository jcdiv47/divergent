# Host

The Divergent app runs the agent in process on every device: a Mac, an iPhone, an iPad, an Android device. Each device is its own host:
its own bots and their Threads, runtime store, vault, keys, routines, and memory. Nothing syncs between devices. A Mac
can also be a hub whose bots paired devices open through an encrypted tunnel; pairing and the relay
are in [Devices](devices.md). This doc covers what a host holds, the Mac setup, the protocol between the UI and the agent, device tools,
reminders, notifications, backups, and what happens when something is offline ([decision 1](../ARCHITECTURE.md#decisions)).

## What it holds

Everything, on the device:

| | Mac | iPhone, iPad | Android |
| --- | --- | --- | --- |
| Thread, orchestrator runs, worker conversations, tasks, routines, approvals, artifacts (the runtime store) | ✓ | ✓ | ✓ |
| The vault: Facts, notes, skills, assets ([Vault](vault.md)) | A folder you choose | The app's Documents folder | The app's private storage |
| Datasets, the vault's private `data/` ([Private datasets](vault.md#private-datasets)) | The app's App Group container | The app's private Application Support folder | The app's private storage |
| Provider and service keys | Keychain | Keychain | Keystore ([Secrets](platforms.md#secrets)) |
| Connectors: web, HTTP MCP, Tasks provider | ✓ | ✓ | ✓ |
| Connectors: SSH (system OpenSSH), local shell, stdio MCP, webhooks, Mac services | ✓ | — | — |
| Device tools (location, calendar, reminders, music, Health, photos, alarms, maps) | What the Mac has ([Device tools](#device-tools)) | What the iPhone or iPad has | **Later** |
| Usage, budgets | ✓ | ✓ | ✓ |
| Nightly sealed backups | ✓ ([Backups](#backups)) | **Later** | **Later** |
| Reminders due soon | The agent's timer | The agent's timer, and a mirror as local notifications ([Reminders](#reminders)) | The agent's timer, and a mirror as alarms ([Reminders](#reminders)) |

The runtime store is one SQLite file in the app's data directory, written by one Harness in one VM. The vault is a folder of plain files the app writes through its vault layer ([Vault](vault.md#the-vault-layer)). `divergent-host` keeps its
tenancy model and runs a single tenant, `"me"` ([Platforms](platforms.md#the-host-contract)).

## The Mac

- **One app**, packaged with `nsh package --target macos`: a menu bar item plus a window that shows the Thread. The agent
  runs in it on `divergent-host` ([Runtime](runtime.md#the-app)). The app never uses or connects to the Node dev host,
  which exists for development and tests only ([Runtime](runtime.md#the-node-dev-host)).
- **A real signed app**, so macOS privacy prompts (Calendar, Reminders, Full Disk Access, Automation, Music) attach to it.
  A bare daemon couldn't hold them.
- **Closing the window never quits.** The app stays in the menu bar, so routines and tasks keep working; **Open Divergent**
  in the menu or the Dock brings the window back. Only a deliberate Quit stops it.
- **Keep Running** (in the packaged app): a LaunchAgent starts the app at login and starts it again after a crash (at
  most once every ten seconds, so a crash at launch doesn't loop), while a deliberate Quit stays quit. launchd watches
  only a process it started, so turning Keep Running on quits the app and a small helper hands it to launchd, which
  starts it again once the old process is gone (or restarts the job if it is still loaded from earlier in the login).
  A copy opened from the Dock or Finder while it is on hands itself over the same way before it opens the store. Two
  copies never share the store. While it is on,
  it replaces Open at Login, since a login item too would start a second copy. Turning it off removes the LaunchAgent
  and leaves the running app running: unloading the job would stop the app with it, so launchd forgets the job at
  logout, and nothing starts the app at the next login. Both live in **Settings → Running and Keys** under **On This
  Mac**; in a development host, which isn't the packaged app, they are unavailable.
- A Mac that stays awake (a Mac mini, "Prevent automatic sleeping", "Start up automatically after a power failure") runs
  routines on time. A MacBook runs them while it's awake.
- **Status** is visible: the menu bar and the **Mac Status and Activity** window show running tasks, pending approvals, enabled routines, today's
  spend, and recent status changes.

## Client protocol

The UI talks to the agent through the `divergent-native` module, in process: the UI sends client messages and receives
server messages. The UI and the agent ship together in one app, so there is one protocol version, with no negotiation
and no fallbacks for an older agent or UI ([decision 9](../ARCHITECTURE.md#decisions)).

- **One client per device.** All of the app's windows (the main window, Settings, and Quick Ask on the Mac) share one
  protocol client, `app`. The native side delivers replies addressed to `app` and drops any other address. On a hub,
  each paired device is one more client, reached over the tunnel, with its own address, view state and `attend`;
  a reply goes only to the client that asked ([Devices](devices.md#using-a-hubs-bots)).
- **One version.** A paired device speaks exactly the hub's protocol version; on a mismatch it exchanges nothing but
  the notice of which app to update.
- **Per-window view state.** Each window keeps its own UI state: which bot's Thread it shows, the selection, drafts.
- **One attendance per client.** The app sends a single `attend` for whether any window shows a Thread or the list of
  bots, and whose Thread it is. What came to you in that Thread is then seen, from any client. The agent notifies a client
  only while its `attend` is off: locally on the device itself, through sealed push for a
  paired device ([Devices](devices.md#notifications)).
- **Bot routing.** `bot-request` is resolved against the bot directory before the command runs. A request for an
  unknown `botId` is refused; it never falls back to another Thread. A message about the device needs no bot.

Grouped:

**UI → agent**

| Message | Effect |
| --- | --- |
| `hello { streamUpdates }`, `bye` | The UI connects or goes; the agent sends the Thread view and the artifact views, or forgets what the client had on screen. A hub's native side sends `bye` for a paired device whose tunnel closes |
| `submit { text, source, requestId, citations?, attachments? }` | Typed or app input to the Thread (the composer, Talk's on-device transcript, Quick Ask, a reviewed share draft, a notification reply). Admits it as `origin: user`, with the paired device's ID when it came over the tunnel. A retry with the same request ID finds the same input. `citations` are passages of earlier answers, each `{ entry, text, comment? }`; `[^1]` in the text marks where the first one sits. One that names no answer of this Thread is refused ([Citing an answer](app.md#citing-an-answer)). `attachments` are the IDs of files sent before it with `attach`; with one, `text` may be empty. |
| `attach { id, name, part, parts, data, original? }` | One part of a photo or a document for the next `submit`, or with `original` of the PDF its text is from, at most 256 KiB of base64, in order. The agent holds the latest eight files until a message names them; one that didn't come whole is refused with its message ([Attachments](app.md#attachments)) |
| `asset { id, part, thumb? }` | A photo from the vault in parts of the same size, a document's text, or with `thumb` a photo's small picture |
| `voice-ask { text, requestId }` | A spoken Talk request from the Realtime model's `ask_pi` (Talk's **Use OpenAI Realtime** mode). Admits it as `origin: user`, `source: voice`; the answer goes back to the voice session. |
| `attend { on, botId? }` | Whether a Thread or the list of bots is on screen now, and the bot whose Thread it is. The agent notifies only while `on` is false |
| `stop`, `retry`, `approval`, `decision`, `proposal` | Stop the run (the app's Stop button); try the last run again after it ended without an answer; answer an approval, a decision card, or a rule suggested for the persona. From a paired device, an Allow or a confirmation carries its approval-key signature ([Devices](devices.md#approvals-from-a-paired-device)) |
| `act`, `artifact-ask`, `artifact`, `artifact-reorder`, … | Artifact taps and Board operations, with request IDs ([Artifacts](artifacts.md)) |
| `routine`, `routine-edit`, `forget`, `away`, `away-end` | Routine, memory, and away-mode controls |
| `memory-edit { revision, … }` | Adds, edits or forgets a fact from Settings, checked against the revision seen when editing began ([Memory](memory.md#layers)) |
| `thread-history` | Searches visible text in the selected bot's Thread. Each find scans up to 192 records for up to 20 excerpts. A context read returns the selected message and its neighbors. |
| `earlier`, `transcript`, `memory`, `artifact-page`, `notes`, `note` | Reads for the screens |
| `library`, `library-star { item, on }` | The links said in the bot's Thread, the photos and files in its vault folder, and what is starred; stars `file:<id>` or `link:<address>`, or removes the star ([Library](app.md#library)) |
| `note-save`, `note-delete` | Saves a note, checked against the version that was read, or deletes it |
| `connections`, `grants`, `grant-revoke`, `preferences`, `skills`, `bot-save`, `room` | Settings, bots, and rooms |
| `vault` | **Settings → Vault** (location, size, unreadable files, unlinked assets, **Rebuild Index**, **Move Vault…** on the Mac) ([Vault](vault.md)) |
| `voice-session` | Mints a short-lived OpenAI Realtime session secret for Talk on the iPhone; the stored key never leaves the Keychain |
| `speak { text }` | Synthesizes an OpenAI TTS clip for Read aloud; without an OpenAI key or network the app uses the system voice |
| `kit-preview { kit }`, `kit-apply` | What a [setup kit](setup-kits.md#applying-a-kit) would do on this device, row by row, from the kit with its keys replaced by provider names; and applying it in one commit. `kit-apply` comes only from the native side, after device authentication and its digest check: the UI can't send it |
| `bot-request { botId, command }` | One of the above for another bot; an unknown `botId` is refused |

**Agent → UI**

| Message | Effect |
| --- | --- |
| `view`, `bot-state` (each bot with the last thing said in its Thread, when, and whether it is unread; and the primary bot), `stream { text, botId? }` | Thread snapshots with upcoming reminder times, and live answer replacements |
| `artifacts` | Artifact view models on every change and on a new day |
| `memory-changed` | A content-free notice that a bot's memory changed; open Settings pages ask for a fresh snapshot |
| `answer`, `acted`, `submitted`, replies to reads | Request-scoped replies, sent only to the client that asked |

Input `source` values: `typed`, `voice`, `quick-ask`, `share`, `notification-reply`, `artifact`, `mcp-app`, `handoff`, `room`. `handoff` and `room` mark input another bot or a room delivers, with `origin: bot`.

Keys never travel in this protocol, in process or over the tunnel: you type them into a native secure field that
writes them to the Keychain, and the host's Rust fetch substitutes them ([Trust](trust.md#secrets)).
A paired device may send only the messages [Devices](devices.md#using-a-hubs-bots) lists; `connections` and every other
Settings message are refused from it, and it shows a hub's Settings read-only.

### Live answers

The UI opts in with `streamUpdates: true` on `hello`. The first partial, every change outside the live text, and the
final answer use a snapshot. In between, `stream` carries the entire current partial answer. A correction can replace
earlier words or shorten the answer. The temporary text has its own UI subscription and never triggers a write.

## Device tools

Some tools come from the device itself: `location_current`, `calendar_*` and `reminders_*` (EventKit), `music_*`,
`health_query`, `maps_open`, `photos_search`, `alarms_*` ([Platforms](platforms.md#device-tools-across-platforms)).
The agent calls them like any tool. The core sends them to the app's native services as a `hostCall`; the device runs
them under its own OS permissions and returns a typed result.

- A device offers a tool only while its group is on under **Settings → This Mac's Tools** (**This iPhone's Tools**,
  **This iPad's Tools**) and the app declares the usage text the system asks with. A tool this device doesn't have is
  not offered. The iPad has the same device tools as the iPhone; `maps_open` is on every device, the Mac included.
- Turning a group off removes its tools from the next call on, and the native side refuses any call to them that still
  arrives. OS privacy permissions apply separately.
- Approval happens before the call, on the agent's `beforeTool` gate, so the native code never decides policy.
- `location_current` has no group: the system's permission is its switch ([Capabilities](capabilities.md#device-tools)).
- Unattended runs (routines, events) get the same tools. A tool whose OS permission is missing or still unanswered
  returns `unavailable`, and the routine carries on without it.

## Reminders

A reminder (`action: notify`, [Routines](routines.md#reminders-and-todos)) needs no model.

- **The agent fires it**: a sleeping task that posts the reminder card and a notification at the due time, while the app
  runs.
- **On iOS the app is suspended** most of the time, so it mirrors reminders as local notifications. Repeating reminders
  expand into their occurrences, computed in the routine's time zone. The first 48 alerts due within seven days are
  scheduled with iOS, and the app checks the system's pending list. A
  request accepted by iOS but missing from that list before its due time keeps the agent's own delivery available.
- If iOS accepts only part of the schedule, the app retries after 1, 4 and 15 seconds, with the same IDs. A change of bot
  or schedule cancels the old retry. **Retry Offline Reminders** retries the current schedule.
- **On Android the system freezes or ends the app** soon after you leave it, so it mirrors the same alerts as exact
  alarms, whose receiver shows the notification whether or not the app runs. The permission for exact alarms comes with
  installing the app. The alerts to come are kept in the app's private storage and set again after the phone restarts or
  the app is updated, when Android drops its alarms; one that came due meanwhile is shown then. After a **Force stop**,
  alarms wait until the app is opened.
- Each view replaces the whole mirror, so a changed reminder is rescheduled and a deleted one cancelled. The agent's own
  notification for a firing that was mirrored is not shown again. The card in the Thread is the record.

## Notifications

The agent decides what is worth a notification: answers you didn't wait for, or that there is none because the run failed
(not one you stopped), approvals, decision cards, routine results, reminders. The app posts it as a local notification while the Thread isn't on screen (`attend`). A press opens the
Thread. An approval notification opens the review in the app; it never allows or denies by itself. There, Deny needs no
authentication and Allow needs Face ID, Touch ID, or the passcode ([App](app.md#notifications)). Long answers can use
the [`local` tier](platforms.md#the-local-model-tier) for the alert, where the device has an on-device model.

On iOS the agent runs only while iOS lets the app run: in the foreground, for a short background task while a run or a
task is busy (about 30 s), and on Background App Refresh, when routines that came due catch up. The background task ends a
moment after the work does, so that its notification is posted. The app asks for a refresh when the next routine is due, no
sooner than 30 minutes later, and for none while no routine is on; iOS decides whether and when it runs, and gives it about
30 s. When iOS had ended the app, a refresh starts the agent without a window: the app's native side then posts the
notifications, and opening the app joins the agent that runs. A run that takes longer than iOS gives stops where it is and
goes on when the app runs again.

A timer stands still while the device sleeps, so the agent looks at the clock every 30 seconds while it waits: what came due
in the meantime runs once the device is awake and the app runs.

On Android the agent runs while the app is on screen and, when you leave during a run or with a task running, in a short
foreground service for as long as that lasts, up to the three minutes the system gives one. Its notification says which bot
is working. A run that takes longer stops where it is and goes on when the app opens.

## Backups

The Mac backs up its own vault and runtime store nightly (**Settings → Backups**, Mac only).

- **When**: the Mac checks every ten minutes and backs up once a night, after 03:00 local time. A missed night runs at
  the first check after the Mac wakes.
- **What**: the vault folder without `.divergent/` (the index is derived and rebuilt), plus a consistent snapshot of
  the runtime store (SQLite `VACUUM INTO`) that passes an integrity check, sealed together into one archive
  ([Vault](vault.md#backups-and-restore)). Every secret, including provider keys and MCP server tokens, lives in the
  Keychain rather than the store or the vault, so no backup contains one.
- **Sealed** with AES-256-GCM, under a key derived from a backup key held in the Mac's Keychain and shown once as a
  recovery code. Copies elsewhere (Time Machine, an external disk, a synced folder) are unreadable on their own, so they
  can go anywhere.
- **Kept**: 7 daily + 4 weekly, in a folder you choose.
- **Restore** needs authentication and the recovery code, on the same or a new Mac. You choose a folder for the
  restored vault; the app checks the snapshot and stages it for the next launch, writes the vault there and rebuilds
  its index; the previous store and its SQLite side files move to a private recovery folder. When the
  restored store opens, the agent resets what should not carry over unreviewed: it clears tool grants and away mode,
  sets every SSH host to Ask, disables MCP servers (local programs need review again), clears the saved MCP tool index,
  and disables webhooks and deletes their key (turning webhooks on again makes a new key). Keys stay in the Keychain, so add them
  again on a new Mac.

iPhone and iPad backups are **Later**.

## Offline

| Situation | Behaviour |
| --- | --- |
| No network | The Thread, Board, history, and vault stay readable, and search works on the local store and index. A run waits for the model and says so. Notifications already scheduled and mirrored reminders still fire. |
| You quit the app | It stays quit, and nothing runs until you open it again or log in (Keep Running starts it at login). Routines due meanwhile run on start (`coalesce`) or are dropped (`skip`). |
| The app crashes | On the Mac, Keep Running starts it again. Pi Durable resumes every run, worker, and parked call on start. Routines due meanwhile run on start (`coalesce`) or are dropped (`skip`). |
| The Mac sleeps | Same as quit until it wakes. |
| iOS suspends the app, or Android freezes it | The agent stops with it. Mirrored reminders still fire; routines catch up on the next foreground or background refresh. A hub's notifications still arrive through push. |
| A paired device can't reach its hub | The hub's bots stay listed, marked unreachable with when the hub was last seen, and their composer is off; the device's own bots work as usual ([Devices](devices.md#using-a-hubs-bots)). |

## Later

- A Linux box or VPS could run the same host headless (`divergent-host` without the NSH UI). It would lack the Mac
  connectors.
- Backups on iPhone and iPad.
