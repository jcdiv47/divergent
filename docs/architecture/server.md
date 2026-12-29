# Server

One always-on machine runs everyone's bots: the **server**. It is a Linux PC or a Mac, and it can be somebody's ordinary desktop as well. Every app is a client of it. Each person has a **space** of their own on it, and nobody, the administrator included, can open another person's space in the app. This doc covers what the server runs, spaces and how they lock, the protocol the apps speak, device tools, reminders, notifications, backups, and what happens when something is offline ([decision 1](../ARCHITECTURE.md#decisions)). How devices reach it is in [Devices](devices.md); who may change what is in [Administration](administration.md).

## What runs

| Part | One per | Does |
| --- | --- | --- |
| **Manager** | Server | Starts and stops spaces, holds people, limits, shared keys and the usage ledger, makes backups, installs updates, registers keys with the relay. It never handles what people say: a space's content doesn't pass through it |
| **Space process** | Person | `divergent-host` with one QuickJS VM and one Harness: the person's bots, Threads, workers, routines, artifacts, approvals and vault. It ends its own [tunnel](devices.md#the-tunnel), so what a device sends is first readable there |
| **Keeper** | Person | A few lines of code that hold the [space key](#locked-and-unlocked) in memory and do nothing else, so a crash or an update of the space process doesn't lock the space |
| **Launcher** | Server | The only part with administrator rights: it starts a space's processes under that space's account, and does nothing else |

- **A person's space is one process, one database and one writer.** A crash, a runaway script or a bug in one space leaves the others running, and one space can move to another server by itself.
- **Accounts of their own.** The manager has its own system account, and so has each space. None is a login account, none is an administrator, and other programs running as the desktop's user can't read their files.
- **Limits per space** on memory, processor time, storage and simultaneous tasks, set by the administrator ([Resources](administration.md#resources)), so the machine stays usable as a desktop. Models run at their providers, so a space is light: it mostly waits for the network.
- **The manager and a space** talk over a local socket with a fixed set of messages: limits, budget reservations ([Budgets](administration.md#budgets)), shared keys, the tunnel keys the relay has to admit, health, the pairing code of a first device or after a reset, and orders to stop, back up, restore, erase or update. None carries what a person or their bots say. An archive goes over as it is, encrypted, and a space refuses any other. A [webhook](routines.md#event-sources) goes over as it came to the server's listener, and the space alone can tell whether it is good. The manager gives a space its tunnel's key when it connects, and tells spaces apart by their system accounts. Without the manager a space goes on, open to its devices; it can't start another call on a shared key until the manager is back.

## What it holds

| | Where | Who can read it |
| --- | --- | --- |
| Threads, tasks, routines, approvals, artifacts, personas, personal settings (the runtime store) | The space | The person |
| The [vault](vault.md) and its datasets | The space | The person |
| The person's own keys and connector tokens | The space's secret store | Nobody: used by the space, never shown again |
| People, their limits, their devices' public keys and push addresses | The manager's database | The administrator |
| Usage: cost, model and time of each call, by person | The manager's ledger, and in the space by bot | The administrator without bots or content; the person in full |
| Shared model and service keys | The server's secret store ([Secrets](trust.md#secrets)) | Nobody: used by spaces, never shown again |

The runtime store is one SQLite file per space, written by that space's Harness only.

## Locked and unlocked

Everything in a space is encrypted on disk under the person's **space key**, 32 random bytes made on their first device. The server can work with a space only while it holds that key in memory.

- **What is encrypted**: the runtime store, the vault, the datasets, the index and the space's secret store. `divergent-host` does it beneath the agent core: databases page by page, files one by one under names that say nothing ([How the vault is stored](vault.md#how-the-vault-is-stored)). The administrator's tools and a stolen disk show sizes and times, and the names and public keys of the person's devices, which a locked space has to know ([The roster](devices.md#the-roster)). Nothing else.
- **Where the key is**: in the Keychain (or Keystore) of each of the person's devices, and in the keeper's memory while the space is unlocked. It is never written to the server's disk, never swapped out, and never in a log, a crash report or a backup.
- **Unlocking.** A device sends the key to the space through its tunnel. Opening the app is enough; an app that is open does it by itself when it reconnects, so a Mac at home usually unlocks its owner's space before they notice.
- **Lock Now holds.** A device whose open space says `locked` knows that somebody locked it, and doesn't unlock it by itself as it does after a restart. It shows **Locked** with **Unlock**; opening the app anew unlocks it too.
- **When a space locks**: when the machine restarts or loses power, when the person chooses **Lock Now**, and when the administrator suspends them. A crash or an update doesn't lock it: the keeper stays, and hands the key to the new process, or to a new keeper through an inherited pipe. Locking tells the connected devices `locked`, ends the space process and starts a new one with nothing open, so nothing of the space stays in memory. When the keeper itself dies, the space ends with it and is locked.
- **While locked** the space process runs with nothing open. It knows its devices' public keys and push addresses, accepts their tunnels, answers `hello` with `locked`, and sends each device one notification, **Tap to unlock your bots**, five minutes after a restart if no device has come by itself. Routines, webhooks and runs wait. Reminders already [mirrored](#reminders) on a phone or tablet still fire there.
- **After unlocking** the Harness resumes what was running, and routines that came due run by their `missed` rule ([Routines](routines.md#where-routines-run)).

### The recovery code

On a person's first device the app shows a **recovery code** once and asks them to save it, checking two of its groups. It opens the space key and signs for a new device when no other device is left ([Adding a device](devices.md#adding-a-device)). **Settings → Devices → New Recovery Code…** makes another and ends the old one.

- **What it is**: 128 random bits and a check of 32, written as 32 letters and digits in groups of four, without I, L, O and U. The check finds a typing mistake, and tells a person's code from the [server's](#backups).
- **Two key pairs follow from it**, each by a SHA-256 of its purpose and the code's bits: one signs, and the space key is sealed to the other. Their public halves are on the [roster](devices.md#the-roster), signed by a device, so nobody can put others in their place.
- **The server never has the code.** Beside the encrypted files it keeps the space key sealed to the code's public key, as to a device's ([Removing a device](devices.md#removing-a-device)). The space makes this copy again each time it is unlocked, when the code changes and before the space key does, so the same code goes on opening the space after its key was replaced. A code made while the space is locked opens it from the next unlocking on.

Without a device and without the code, a space can't be opened by anyone. The app says so where the code is shown.

### What this protects

- **Protected**: a stolen machine or disk, copied backups, other people on the server, other programs on the desktop, and an administrator who only looks.
- **Not protected**: whoever controls the running machine could change the server's software or read its memory while a space is unlocked. The agent has to read a conversation to continue it, and the model provider receives each request. So the app never says that the server can't see your data; **Settings → Privacy** says who can see what, in these words ([Trust](trust.md#who-can-see-what)).
- **Confidential servers** are **Later**: the same server in a machine whose memory the hardware isolates from its operator, where a device checks proof of which software runs before it sends the space key.

## On Linux

The first platform for the server. It needs systemd and no desktop session.

- **System services.** The manager is one unit and each space another, started with the machine whether or not anyone is logged in. A space's main process is its keeper, and the space process is the keeper's child. The manager starts and stops the spaces; when it is stopped itself, they go on. systemd gives each its own account, which exists only while the unit runs, a private view of the file system, no way to gain rights, and its limits on memory, processor and tasks. It takes the launcher's place: the manager may start and stop these units and nothing else.
- **Keys at rest.** Shared keys and tunnel keys are encrypted with systemd's credentials, tied to the machine's TPM where it has one ([Platforms](platforms.md#secrets)).
- **A space's memory**, with the key and everything it opened, is kept out of swap and core dumps, and other processes can't read it. When a space reaches its memory limit, the space process is ended and never the keeper, so it comes back unlocked.
- **Sleep.** While the server runs it holds off automatic sleep. The screen may turn off. Setup warns when the machine is set to sleep, or starts another system by default.
- **What is logged** goes to the system's journal, which others can read: the space's own state, and that the agent reported a problem, never its text.
- **Its command**, `divergent-server`, covers what has to work without an app: `setup`, `status`, `pair` for the administrator's first device, `reset` for a person who lost every device, `webhooks`, `web` for [the administrator's page](administration.md#the-administrators-page), `backup`, `restore` and `update`. Everything else is in the administrator's app.
- **Apple's tools stay on a Mac.** Messages, Shortcuts and the rest come from the app on a Mac of the person's, logged in and connected ([The Mac app](#the-mac-app)). Without one, everything but those tools works, and an iPhone still offers its calendar and reminders.

## On a Mac

The same server, with the same accounts, limits and locking.

- **A background service.** The server is a LaunchDaemon that starts with the machine and doesn't depend on anyone being logged in, or on the app. Quitting the app stops nobody's bots.
- **The Mac app is a client**, like the app on a phone. It is also where the Mac's own tools come from: Calendar, Reminders, Messages, Music, Shortcuts, the local shell and local MCP programs belong to the person logged in, and macOS grants them to a signed app in that person's session. They are offered to that person's bots only, while the app runs ([Device tools](#device-tools)).
- **Setting it up** is **Set Up a Server on This Mac** in the Mac app ([Setting up a server](#setting-up-a-server)); the app installs the service with the Mac's administrator password.
- **Sleep.** The display can sleep; the machine must not. Setup offers to turn on **Prevent automatic sleeping** and **Start up automatically after a power failure**, and the administrator's status shows when either is off.
- **FileVault** stays on. After a restart the disk waits until someone unlocks it at the Mac, and the server starts after that.

### The Mac app

The same wherever the server is.

- **A menu bar item** and a window. Closing the window leaves the app in the menu bar, so its tools stay available; **Open Divergent** or the Dock brings the window back.
- **Keep Running** starts the app at login and again after a crash, at most once every ten seconds, while a deliberate Quit stays quit. It is a LaunchAgent; turning it on hands the running app to launchd, which starts it again, and turning it off leaves the running app running. It replaces **Open at Login** while it is on. Both are in **Settings → Advanced → Running**. It keeps the Mac's tools available, not the bots, which don't need it.
- **Mac Status and Activity** shows running tasks, pending approvals, today's spend, whether this Mac's tools are offered, and its permissions.

## Setting up a server

1. **Install it**: the package on Linux, then `divergent-server setup`; or from the Mac app.
2. **Name it and give it a relay** ([The relay](devices.md#the-relay)): the relay's address and token. Devices can't reach the server without one.
3. **Connect the first device.** The server shows a pairing code, good for ten minutes and one device. The device that scans it becomes the first device of the first person, who is the **administrator**. It makes the space key and signs itself in, as when somebody [joins](invitations.md#joining). A space that ever had a device gets no such code again, or whoever runs the server could let themselves in.
4. **Save two codes**: the person's recovery code, and the **server recovery code** that opens the server's own part of a backup ([Backups](#backups)).
5. **Add a model key and choose limits** in **Settings → Administration** ([Administration](administration.md)), then invite others ([Invitations](invitations.md)).

Only one machine is the server at a time. [Moving it](#moving-the-server) is a backup and a restore.

## Client protocol

Every app speaks to its person's space over its [tunnel](devices.md#the-tunnel), one JSON message per line, at most 1 MiB each. The contract is a set of schemas both sides are built from.

- **Requests carry an ID**, kept by the client until it is answered, so a retry never doubles.
- **Versions.** Apps and the server update separately, so both name the range of protocol versions they speak in `hello`, and use the highest they share. A server speaks its own version and the one before it. A field may be added within a version and is ignored by whoever doesn't know it; anything else is a new version. With none in common, nothing else is exchanged, and the app says whether the app or the server needs the update. An app that is behind still shows its cache.
- **One client per device.** All windows of an app share one connection and one `attend`; each window keeps its own view state. A reply goes only to the client that asked.
- **Bot routing.** `bot-request` is resolved against the space's bots before the command runs. An unknown `botId` is refused and never falls back to another Thread.
- **Catching up.** Everything a client shows comes as ordered **changes**, each with a number that only grows. `hello` names the last number the client has; the space sends what came after it, or one fresh snapshot when the client is too far behind, or when the space was restored since. Changes keep coming while connected, so nothing polls.
- **The person's time zone** is that of the device they used last: the one that last showed them a Thread or the list of bots, or sent a message. Each device names its own in `hello`. Bots tell the time and read "at 6 pm" in it, and new routines keep it; the server's own zone counts only until a device has named one. A zone the server doesn't know is ignored.
- **Live answers** aren't changes. `stream` carries the whole partial answer each time, can be dropped or replaced, and is never written down. The committed answer arrives as a change.

**Device → space**

| Message | Effect |
| --- | --- |
| `hello { versions, resume, serves, zone }`, `bye`, `ping` | Connects with the last change it has, the device tools it offers and its time zone; leaves; asks whether the space is there |
| `unlock { key }`, `lock` | Gives the space key, as base64; locks the space. Sent by the native side: the UI never holds the key |
| `submit { text, source, requestId, citations?, attachments? }` | Input to a Thread, as `origin: user` with the device's ID. A retry finds the same input. `citations` are passages of earlier answers, or of earlier messages of yours, each `{ entry, text, comment? }`; `[^1]` in the text marks where the first one sits. One that names neither in this Thread is refused ([Citing an answer](app.md#citing-an-answer)). `attachments` are IDs sent before with `attach`; with one, `text` may be empty |
| `attach { id, name, part, parts, data, original? }` | One part of a photo or document for the next `submit`, or with `original` of the PDF its text is from, at most 256 KiB of base64, in order. The space holds the latest eight files until a message names them ([Attachments](app.md#attachments)) |
| `asset { id, part, thumb? }` | A photo from the vault in parts of the same size, a document's text, or with `thumb` a photo's small picture |
| `voice-ask`, `voice-session`, `speak` | A spoken request from Talk's Realtime model; a short-lived Realtime session secret; a clip for Read Aloud ([Voice](app.md#voice)) |
| `attend { on, botId? }` | Whether a Thread or the list of bots is on screen now, and whose. What came to you there is then seen, on every device |
| `stop`, `retry`, `approval`, `decision`, `proposal` | Stop the run; run it again after it ended without an answer; answer an approval, a decision card, or a rule suggested for the persona |
| `act`, `artifact-ask`, `artifact`, `artifact-reorder`, … | Artifact taps, with the time (`at`) of one that waited, and Board operations ([Artifacts](artifacts.md)) |
| `routine`, `routine-edit`, `forget`, `limits-save`, `away`, `away-end`, `memory-edit { revision, … }` | Routine, away-mode and memory controls; an edit names the revision it began from |
| `webhooks-set { on }` | Turns webhooks on, answered with the new signing key this once, or off, which deletes it. Needs a signature |
| `earlier`, `transcript`, `thread-history`, `search`, `task-transcript`, `memory`, `artifact-page`, `notes`, `note`, `library` | Reads for the screens |
| `note-save { …, version, waited? }`, `note-delete`, `library-star` | Changes a note, checked against the version that was read: when that changed, it is refused, or with `waited` kept beside it as a conflict copy; stars a link or a file |
| `connections`, `grants`, `grant-revoke`, `preferences`, `skills`, `bot-save`, `room`, `vault` | Settings, bots, rooms and the vault |
| `mcp-save { op, server }`, `mcp-reconnect` | Creates, edits or removes an [MCP server](capabilities.md#mcp-servers), signed; looks again for those that weren't there |
| `ssh-save { op, host }`, `ssh-look { host }`, `ssh-test { id }` | Creates, edits or removes an [SSH host](capabilities.md#ssh-hosts), signed, with the host key that is trusted; reads the space's public key and what a host shows; checks the login |
| `tools-save { group, on?, policy? }` | Turns a group of [device tools](#device-tools) on or off, or sets its write policy, signed |
| `pair`, `pair-answer { entry?, sealed? }` | Opens the one-time tunnel of a [pairing code](devices.md#adding-a-device); answers for the device that came with the signed entry and the sealed space key, or with neither to refuse it or close the code |
| `devices`, `device-change { entry }`, `roster { entries }` | Asks for the [roster](devices.md#the-roster); adds one signed entry to it; gives a space that was restored the entries it lacks. All work while the space is locked |
| `secret { service, origin?, value? }` | A key or token typed in the native secure field, from Rust to Rust: JavaScript never has it on either side ([Secrets](trust.md#secrets)). An MCP server's token comes with the `origin` it is for. Without `value` the one there is is removed. Signed either way, and answered once a model key was [tried](runtime.md#providers-and-keys) |
| `mirror { … }` | File changes from a Mac that [mirrors the vault](vault.md#the-mac-mirror) |
| `tool-result { callId, … }`, `tool-data { group, result }`, `share-save { group, on }` | The answer to a device tool; data a device shares ahead of time, and its switch for that, which needs a signature ([Device tools](#device-tools)) |
| `push { address }`, `noticed { id }` | Where this device collects sealed notifications, or with null that it doesn't; that it has seen to a `notice` |
| `limit-request { amount, note? }` | Asks the administrator for more budget ([Budgets](administration.md#budgets)) |
| `bot-request { botId, command }` | One of the above for a named bot |

**Space → device**

| Message | Effect |
| --- | --- |
| `welcome { version, relay? }`, `outdated { versions }`, `locked`, `suspended`, `removed` | How `hello` was answered; `outdated` names what the server speaks when no version is shared |
| `unlocked` | The space was opened, by whichever device: one that heard `locked` says `hello` again |
| `pair-ready { address, clientKey, seconds }`, `pair-request { device, proof }`, `pair-ended` | What the pairing code is made of; the device that came with it; the code is no longer good |
| `space-key { sealed }` | The [new space key](devices.md#removing-a-device), for this device only |
| `roster { generation, entries }` | The server's [generation](#moving-the-server) and the whole roster, after `hello` and each time it changes, for the device to check |
| `snapshot`, `change` | What the screens show: bots with the last thing said and what is unread, Threads, artifacts, tasks, routines, reminders to come, limits and usage |
| `stream { text, botId }` | The live answer |
| `tool-call { callId, tool, args, here, approval? }`, `tool-cancel` | Asks this device to run one of its tools, and says with `here` whether the person asked from it and waits: only then may the device ask them something. `approval` is the signed Allow, for a tool that always asks |
| `notice { id, kind, botId, title, body }` | What a notification says, while the device is connected; with the kind `seen`, that those of a bot can go |
| Replies | Answers to requests, to the client that asked |

Input `source` values: `typed`, `voice`, `quick-ask`, `share`, `notification-reply`, `artifact`, `mcp-app`, `handoff`, `room`. `handoff` and `room` mark input another bot or a room delivers, with `origin: bot`.

**Through a pairing code's tunnel** a new device sends `join { device, proof }` and nothing else, and hears `joined { address, entries, sealed }` or `refused`. With a new-device link it first sends `recover { device, proof }`, hears `recovering { entries, sealed }`, and joins with the entry its recovery code signed.

**Signed messages.** Allow, every admin confirmation and every Settings change that needs device authentication carry a signature that only the authentication releases ([Signed approvals](devices.md#signed-approvals)). The space, not the app, decides which messages need one.

**The administrator's app** also speaks to the manager, over a tunnel of its own that admits only the administrator's devices, with only the messages [Administration](administration.md) describes.

## Device tools

Some tools come from a device: `location_current`, `calendar_*` and `reminders_*`, `music_*`, `health_query`, `maps_open`, `photos_search`, `alarms_*`, and on a Mac Shortcuts, Messages, the local shell, local MCP programs and [SSH through that Mac](capabilities.md#ssh-hosts) ([Platforms](platforms.md#device-tools-across-platforms)). A connected device names in `hello` the ones it offers, and the space calls them with `tool-call`; the device runs them under its own system permissions and returns a typed result.

- **Which device.** For a request from a device that offers the tool, that device. Otherwise the device chosen for the tool's group in **Settings → What Bots Can Do**, else the one of the person's devices that offers it and connected last. A result names the device it came from. The model never picks: a tool's name and arguments are the same whichever device serves it.
- **A person's devices serve that person only.** A space can call only devices on its own [roster](devices.md#the-roster).
- **When no device answers**, because none is connected, the group is off, or the system's permission is missing, the call returns `unavailable` with the reason and when the device was last there. The run copes: it says so or uses what it knows. A phone is reachable while its app is open and for the short time after; the space never counts on waking it.
- **Shared ahead of time.** For routines, a device can share **Calendar**, **Reminders** and **Location** with the space whenever its app runs: the events of the next 14 days, the open to-dos, the last position. Each is a switch on the tool's page, off at first, for the device it is set on, and says what it stores. The device sends them when that is turned on, when its app connects or comes back, and every 15 minutes while it stays connected. With the app closed, a phone connects for a moment to send them now and then ([Background](platforms.md#background)), without the position, which no system gives an app that isn't on screen. When the device isn't there, the matching read tool answers from this copy and says how old it is; the copy is replaced each time and deleted when the switch goes off, the tool's group is turned off, the person takes the system's permission back, or the device is removed. A copy answers only for the time it covers, never with an empty list beyond it, and a request that changes something never uses one. Health isn't shared this way: its [collector](vault.md#collectors) writes a dataset.
- **Approval comes first**, on the space's `beforeTool` gate. For tools that [always ask](trust.md#always-ask) the device checks for itself: the space passes on the signed Allow, and the device runs the call only if one of the person's own approval keys signed it over these exact arguments, within ten minutes and once ([Signed approvals](devices.md#signed-approvals)), so a server someone took over can't read their Messages or use their shell. Other calls run on the space's word.
- Turning a group off removes its tools from the next call on, and the device refuses any call to them that still arrives.
- `location_current` has no group: the system's permission is its switch ([Capabilities](capabilities.md#device-tools)).

## Reminders

A reminder (`action: notify`, [Routines](routines.md#reminders-and-todos)) needs no model.

- **The space fires it** on time: a sleeping task posts the reminder card and a notification.
- **Phones and tablets mirror it**, so it fires with no connection, or while the space is locked. iPhone and iPad schedule the first 48 alerts due within seven days as local notifications; repeating reminders expand into their occurrences, in the routine's time zone. Android sets the same alerts as exact alarms, keeps them in the app's private storage, and sets them again after a restart or an update of the app. After a **Force stop**, alarms wait until the app is opened.
- **You get it once.** A mirrored alert has the reminder's ID, and the pushed one replaces it or is dropped. A device that has an occurrence scheduled tells the space, which doesn't push that one to it.
- Each change replaces the whole mirror. If iOS accepts only part of the schedule, the app retries after 1, 4 and 15 seconds with the same IDs; **Retry Offline Reminders** does it again. A reminder set while a device was away reaches its mirror when it next connects, and until then comes by push.

## Notifications

The space decides what is worth a notification: answers you didn't wait for (or that there is none because the run failed, not one you stopped), approvals, decision cards, routine results, reminders, and that it is locked. It sends it to each of the person's devices, unless one of them has that Thread on screen. A connected device gets it over the tunnel, and once it has shown it, or found that it needn't, says so. One that isn't connected, or stays silent for ten seconds, as a phone that went to sleep does, gets it as sealed push through the relay ([Notifications to a device](devices.md#notifications)). That the space is locked is told once a minute has passed after a restart and no device opened it, and not when somebody chose **Lock Now**. Reading it on one device withdraws it on the others when they next hear from the space.

A press opens the Thread. An approval notification opens the review; it never allows or denies by itself ([App](app.md#notifications)). An answer too long to show whole comes with a summary from the `cheap` tier, starting "Summary · ", or its beginning when that fails.

## Backups

The server backs up nightly, after 03:00 its time, to a folder the administrator chooses (**Settings → Administration → Backups**, or `divergent-server backup --folder`): another disk, a share, a synced folder. A missed night runs at the next check, and one that failed is tried again every hour. The folder is new or empty when it is chosen and holds one server's backups. The server marks it, and writes nothing where the mark is missing: when its disk isn't connected, that is a failed night and not a new folder.

- **A space's archive** is a consistent copy of its encrypted files. It stays encrypted under the space key, so a locked space is backed up as it is, and nobody can open the copy without one of the person's devices or their recovery code. It holds everything in the space, the person's own keys included, sealed like the rest, and what is beside it: the roster, and the space key as it is sealed to the recovery code. The space makes it and sends it to the manager over a connection of its own, so it has no access to the folder, and the manager none to the space.
- **The server's archive** holds people, limits, tunnel keys, the relay's address and token, and the usage ledger. It is sealed (HPKE, as in [Removing a device](devices.md#removing-a-device)) to a public key that follows from the **server recovery code**, which is made like a person's. The server keeps only that public half, so it can seal every night and open nothing. The code is shown once, when the folder is first chosen; a new one opens the backups made from then on. Shared keys are not in it.
- **Kept**: 7 daily and 4 weekly, checked for integrity after writing. The administrator sees when each space was last backed up, and is told when a night fails.
- **Restoring one space** puts it back as it was that night, after the person confirms on a device. **Restoring a server** (`divergent-server restore`) needs the server recovery code and a server that isn't set up yet; shared keys are entered again. Each space then gets the newest archive from its folder, or the newest up to a chosen date, before any device reaches it.
- **What a restore resets**, since it shouldn't carry over unreviewed: tool grants and away mode are cleared, SSH hosts go back to `ask` (a `read` host too), MCP servers are disabled, the saved MCP tool index is cleared, and webhooks are off with their keys deleted. The person reviews their device list after any restore. A device removed since the backup stays removed when the server still knows it, or as soon as one of the others connects: a device that knows a longer [roster](devices.md#the-roster) than the space sends it with `roster`, and the space takes the signed changes it lacks and replaces its key.
- **Export My Data…** (**Settings → Vault**) gives a person their own copy at any time, unencrypted and in open formats: the vault as files, datasets, and each Thread as Markdown. The administrator can't make one of someone else's space.

### Moving the server

**Move Server…** stops every space, makes a last backup and retires the old installation, which then refuses to start. The new machine restores it, and devices find it at the same tunnel address without pairing again. Each restore raises the server's **generation** to the time it was made or more. A space names it with the roster, before it says whether it is locked, and devices remember it: they refuse a server of a lower one and send it nothing more, the space key least of all, so an old copy that comes back to life can't split anyone's bots in two. When the old machine is lost, the restore starts from the last backup.

### Bringing in earlier bots

A device can hold bots from an app that ran them itself. The app offers **Move Your Bots to the Server** once a space is unlocked: it lists them, and each arrives as a bot of its own with its Thread, persona, Facts, notes, attachments, datasets and pages. Two bots named Jarvis stay two; the second is asked for a new name. Routines arrive paused, and grants, connectors and keys don't come along. Nothing is deleted on the device until the space has confirmed every item and the person chooses **Remove from This Device**. A space keeps up to nine bots, so the sheet asks which when there are more.

## Updates

The server updates from the same signed feed as the apps ([Updates](platforms.md#updates)). It downloads a new version by itself and installs it at night, when no run is working, or when the administrator chooses **Install Now**. Spaces restart one at a time and stay unlocked. A version whose spaces don't start is undone. Stores are copied before a version that changes their format, and an older version never opens a newer store.

## Offline

| Situation | Behaviour |
| --- | --- |
| **A device has no connection** | It shows its [cache](devices.md#the-cache) and says when it was last up to date. Messages you send wait in the [queue](devices.md#the-queue). Mirrored reminders fire. Your bots go on working |
| **The server has no internet** | Devices see it as unreachable. Runs wait for the model and go on by themselves |
| **The server restarts** | Spaces are locked until a device of each person unlocks them ([Locked and unlocked](#locked-and-unlocked)) |
| **A space crashes** | The manager starts it again, still unlocked; Pi Durable resumes every run, worker and parked call |
| **The server is off or lost** | Everyone's bots stop. Caches stay readable. Restore the last backup on another machine ([Moving the server](#moving-the-server)) |
| **The relay is down** | Open connections go on. A device that needs it to find the server can't connect, and push to phones waits |
| **A Mac or phone that serves tools is away** | Its tools return `unavailable`; everything else works |

## Later

- Confidential servers, and hosting for people who don't know the administrator ([What this protects](#what-this-protects)).
- Reaching the server over an ordinary TLS address instead of the tunnel.
- Several machines behind one server.
