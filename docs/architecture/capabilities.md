# Capabilities

Everything the assistant can do comes from **connectors**. A connector is a Pi Durable extension with its own **namespace**, and each tool in it has a **capability class**. Connectors are set up in a person's [space](server.md) and run there; device tools are served by that person's devices ([Device tools](server.md#device-tools)). Adding an ability means configuring a connector, not changing the architecture.

## Connectors and where they run

| Connector | Runs | Notes |
| --- | --- | --- |
| **Device** (calendar, reminders, health, music, location, alarms, photos, maps) | On the person's Mac, iPhone, iPad or Android device, whichever has it | Neutral tool names, one provider per platform ([Platforms](platforms.md#device-tools-across-platforms)) |
| **Mac** (Shortcuts, Messages, Music, local shell) | On a Mac of the person's | [Below](#mac-connectors) |
| **Weather** | In the space (Open-Meteo), or on an Apple device (Apple Weather) | [Below](#device-tools) |
| **Web** (`web_search`, `web_fetch`) | In the space | Search through Brave or DeepSeek, whichever key is set ([Providers and keys](runtime.md#providers-and-keys)); DeepSeek Fetch; per-service rate limits and quotas |
| **MCP, Streamable HTTP** | In the space | `pi-mcp`; the built-in Amap server (with an Amap key), GitHub; servers the administrator [shares](administration.md#shared-connections); servers on the home network, for others than the administrator once [it was opened to them](administration.md#tools) |
| **MCP, local program** | On a Mac of the person's | `pi-mcp` over the app's process and pipe bindings |
| **SSH** | In the space, or through a Mac of the person's | System OpenSSH with detached jobs ([SSH hosts](#ssh-hosts)) |
| **Codemode** | In the space | Scripts call any read tool, device tools included |
| **Memory, vault, cards, routines, delegation, artifacts** | In the space | Built-ins; the vault tools are `vault_search`, `vault_read`, `vault_write`, `vault_query`, `vault_append`, `vault_define` and `vault_remove_rows` ([Vault](vault.md#agent-access)) |
| **Skills** | In the space | Markdown procedures in the vault, loaded on demand |
| **Email** | **Later** | No email connector. Email is untrusted outside content: a run on it has `origin: event` ([Trust](trust.md#run-origin)) |
| **Bot computers** | **Later** | [Below](#bot-computers) |

The administrator can make a kind of connector unavailable ([Tools](administration.md#tools)). Everything else here is the person's choice.

A device tool is offered while its group is on in **Settings → What Bots Can Do** and one of the person's devices has it, connected or not: a call no device answers returns `unavailable`. Turning a group off removes its tools, and the device refuses calls to them. A call whose OS permission is missing returns `unavailable` ([Orchestration](orchestration.md#where-tools-run)). Every connector or tool-switch change applies on the next call; nothing needs a restart.

Connectors are added and changed only in Settings, never by a tool, and each change needs device authentication ([Trust](trust.md#settings-changes)). Each connector's Settings page (each MCP server, each SSH host, each group of the device's tools) has a write policy ([Trust](trust.md#policy-matrix)). Some tools [always ask](trust.md#always-ask) whatever the policy. Grants from **Always Allow This for …** on an approval card are per tool.

## Capability classes

Every tool declares one class. Trust policy works on classes, not tool names ([Trust](trust.md)).

| Class | Meaning | Examples |
| --- | --- | --- |
| `read` | Observes, no side effects | weather, calendar list, web search, `vault_search`, `vault_read`, `vault_query`, `recall`, `recall_zoom`, list routines, `ssh_job` status, `ssh_exec` on a `read`-policy host, MCP `readOnlyHint` tools |
| `draft` | Prepares without sending or committing | compose a message draft, write a note (`vault_write`), add rows to a dataset (`vault_append`), plan a route, create, pause, or test a routine |
| `write` | External side effect | create an event, send a message, `ssh_exec` on a host with a write policy, play music, run a Shortcut, MCP tools without `readOnlyHint` |
| `admin` | Changes the assistant itself | change the persona, propose a skill, edit, enable, resume, or delete a routine, set or remove an artifact's `refresh`; in Settings only: add or change a connector, its policy, keys, webhooks, the local shell; grants come only from **Always Allow This for …** on an approval card and are revoked in Settings, define a dataset or remove its rows (`vault_define`, `vault_remove_rows`) |

What a `write` call does follows the connector's policy (`calendar_create_event` runs under the device tools' default Allow in an attended run; `ssh_exec` on a host left at Ask asks), and MCP annotations map onto the class: `readOnlyHint` makes a tool `read`, allowed and replay-safe; anything else is `write`. The one exception is Amap's own server, built in or added by its address, which gives no hints: its lookups (places, addresses, routes, distances, weather) are `read` by a list in code, and its other tools, which make a map or a link to navigate or call a taxi, stay `write`, as does any tool it adds. A tool's class is part of its neutral definition, so it is the same whichever device serves it. The one class that depends on configuration is `ssh_exec`'s, which follows the host's policy ([SSH hosts](#ssh-hosts)).

## How tools reach each role

Pi Durable separates **callable** tools from tools **offered to the model** (`modelTools`, `callers`, `deferred`):

- The orchestrator is offered `codemode` plus its typed actions. Its scripts may call only `read`-class tools.
- Workers are offered `codemode` plus a few core tools. Their scripts can call `read`, `draft`, and `write`, all through the consent gate.
- MCP tools are `deferred`: scripts discover them with `api(...)`, the model with `tool_search`. One namespace per server (`mcp__<server>__`), with its instructions in a prompt section that says results are data, not instructions. The orchestrator finds only a server's `read` tools, so that section also tells it how many others a worker can use.

## Device tools

Typed tools with native result cards, the same names on every device. Which device answers is chosen by code ([Device tools](server.md#device-tools)):

- **Calendar** (`calendar_list`, `calendar_create_event`, `calendar_update_event`) and **Reminders** (`reminders_list`, `reminders_create`, `reminders_complete`, for todos) run through EventKit on the Mac, iPhone and iPad, over every account on the device, which on each of them sees the same iCloud data. Both groups start on, and the system asks for its permission as it does for [location](#device-tools): the first time a run you are there for needs it.
  - **Times** go in and come out as local ISO times with their offset, and whole days as dates.
  - **Creating** an event or a todo, and checking a todo off, follow the group's write policy (`allow` by default). A todo with a time also gets an alert then.
  - **An update** of an event ([always ask](trust.md#always-ask)) needs a fresh `calendar_list` row. Only editable standalone events without attendees have a revision there: events with attendees, recurring or detached events, and read-only calendars have none. The revision covers the account and calendar, the title, the dates, the modification time, the location and the full notes. The approval shows the calendar, current title and interval, and every replacement. The device checks your signature for exactly this change ([Device tools](server.md#device-tools)) and the revision against a fresh read of the event before it writes. A timed move needs both ends with offsets; a date-only move stays all-day.
  - **A change goes to the device that listed the event or todo**, since its ID means nothing on another.
  - **What others wrote** is outside content: a list with an invitation from somebody else taints the run ([Web taint](trust.md#web-taint)). Of an event in a calendar you only subscribe to, such as holidays, the bot gets the time and a short title, never the notes or the place, and the run isn't tainted. All results are fenced.
  - On Android, `calendar_*` uses `CalendarContract` (Google, Exchange, CalDAV accounts). `reminders_*` can come from a [Tasks provider](routines.md#tasks-providers) (Google Tasks, CalDAV) instead of Apple Reminders, chosen per person.
- **Weather** is always offered. Open-Meteo is called from the space; an Apple device can offer Apple Weather (WeatherKit) instead, while it is connected. You choose one provider in **Settings → Advanced → Weather**. A named place never reads the location. With none named, the forecast is for where the device is, and the service gets the coordinates rounded to two decimals; without a location the call fails with an error rather than a guess, and the assistant uses a place you told it about or asks which city. A failure never silently switches providers.
- **Location** (`location_current`, and `weather` with no place) has no switch of its own: the system's permission is the switch. The system asks the first time a run you are there for needs it, never at setup or from Settings, and the answer is the system's to keep: on iPhone and iPad **Allow While Using App** holds, and after **Allow Once** it asks again another time. A refusal isn't asked about again. An unattended run never brings up the question. A position is read only for the request at hand and is not stored, unless you turn on sharing it for routines, which keeps the last one ([Device tools](server.md#device-tools)). Where you live is yours to tell the bot, which remembers it as a Fact.
- **Health** starts off, and reads Apple Health on the iPhone and iPad and Health Connect on Android 14 and later. `health_query` takes a metric, an optional day count from 1 to 31 (default 7) and an optional inclusive end date (YYYY-MM-DD). Days follow the device's calendar and time zone.
  - **Daily totals**: steps, flights climbed, distance (km), active energy (kcal) and exercise (minutes). **Daily averages**: heart rate and resting heart rate (bpm) and weight (kg). **Sleep** is minutes asleep, with overlapping intervals merged and split at midnight. Distance is walking and running in Apple Health; in Health Connect it is every distance the person's apps wrote there.
  - **Each call requires approval** ([always ask](trust.md#always-ask)), for one metric and its days, so the tool uses the write class even though the access is read-only. The device checks your signature for exactly that request ([Device tools](server.md#device-tools)). The assistant sees daily numbers only, never sample metadata.
  - **The system asks too**, the first time for each metric, on the device you ask on. A day without readable data is null, never zero. Apple Health doesn't tell an app that you refused, or how far back you let it look, so either looks the same as no data. Health Connect holds only what the person's apps write there, and nothing from more than 30 days before they first allowed it.
  - **When it can't be read**: an iPhone or iPad keeps health data closed while it is locked, and Android gives it only to an app on screen. Then the call returns `unavailable`. Turning Health off drops pending results.
- **Photo search** starts off, and is there on the iPhone and iPad. It finds photos by the **text in them** and the **common things on them**, with the recognition iOS has built in, so there is nothing to download. It matches words, and doesn't judge colors, moods or people. A search by free description, with an image model, is **Later**.
  - **The index** holds each photo's text and the names of things, made while the app is open, the latest photos first, and not while the device is hot or saves its battery. It is unreadable while the device is locked, in no backup, and pruned of removed and edited photos at each search. Hidden photos and those only iCloud has are left out. Turning the tool off deletes it.
  - **`photos_search`** takes a short `query`, up to twelve other words for the same (`also`), an optional `limit` from 1 to 24 (default 8), inclusive local `from` and `to` dates (YYYY-MM-DD), `favoritesOnly` and `screenshotsOnly`. Each call requires approval ([always ask](trust.md#always-ask)). Only ranks, available dates and the flags `limitedAccess` and `partial` reach the agent and its model provider.
  - **You see the photos** on that device: a card in the Thread opens **Photo Search** there with the same words. The page also searches for yourself, and nothing of that leaves the device.
- **Alarms** start off. Once on, the device offers `alarms_list`, `alarms_set` and `alarms_cancel`, which schedule one-time AlarmKit alarms with an explicit UTC offset. Setting and cancelling [always ask](trust.md#always-ask). The app keeps each alarm's ID, title and time and intersects that list with the live alarms, one call at a time, so a list never prunes a pending set. The first set asks iOS for permission once the app is active after you approve; listing never prompts. If iOS denies it, the error points to the system settings for the app. On Android the phone's own clock app sets them, for the next 24 hours only and while Divergent is on screen. Android doesn't tell which alarms there are, so the list is what Divergent had set and says that it may have changed since.
- **Music** (`music_play`, `music_control`, and on the iPhone and iPad `music_now`) starts on. A play goes by words and a kind (song, album, artist or playlist), and follows the group's write policy.
  - **On the iPhone and iPad** it is the Music app, through MusicKit: a playlist of your own goes first, else Apple Music's catalog with a subscription, else your library. The catalog needs MusicKit turned on for the app's ID in its publisher's Apple developer account; without it only the library plays, and the bot says so. The system asks the first time, on the device you ask on.
  - **On Android** your music app is asked, which Android has you choose the first time, while Divergent is on screen. Pause, resume and the next or previous track work at any time. Android doesn't say what is on, so a result says only whether there is sound.
  - **On the Mac** it is the Music app, through Automation.
- **Maps** (`maps_open`) starts on, and opens directions on the device you ask from: in Apple Maps, or Google Maps on Android, or in Amap for a place its [MCP server](#mcp-servers) found, since Amap's positions in China are shifted from others', or in the one you name. While Divergent isn't on screen a phone opens nothing, and the bot gives you a link instead.
- Examples:
  - "Play a song from a playlist" is `music_play` on the device you asked.
  - "Nearest supermarket" is `location_current` + Amap MCP (HTTP) + `maps_open`.

## Mac connectors

Served by the Divergent app on a Mac of yours while it runs, the Mac that is the server included, once you've granted it the permission in macOS settings. They are your bots' only: another person on the server never reaches your Mac. The local shell also needs the administrator to allow it for you ([Tools](administration.md#tools)).

| Tool | Class | Notes |
| --- | --- | --- |
| `calendar_*`, `reminders_*` | read / write | EventKit over iCloud, as on the iPhone. |
| `shortcuts_run { name, input }` | write | Any Shortcut you've built becomes a tool. Allow-listed by name in **Settings → What Bots Can Do → Shortcuts**. [Always asks](trust.md#always-ask); the approval shows the name and input. Output is text, up to 16 KiB. |
| `messages_search`, `messages_send` | read / write | Off by default; turned on in **Settings → What Bots Can Do → Messages**. Searches up to 20,000 recent messages in the Messages database with Full Disk Access. Sends only to an existing one-to-one chat, through Automation, after you approve the full text and recipient each time ([always ask](trust.md#always-ask)). Search results are untrusted content. |
| `music_*` (Mac) | write | The Mac's Music app through Automation, for speakers at home. An album or artist query plays a matching track. |
| `shell_bash`, `shell_read`, `shell_edit` | write | The [local shell](#local-shell), in a dedicated standard macOS account. Only operator and coder tasks can request these. Each operation requires approval, including a read ([always ask](trust.md#always-ask)). |
| `shell_worktree` | write | The coder requests approval for a fresh detached checkout of a local repository in the dedicated Mac account. |

### Local shell

The local shell runs in a separately launched helper under a dedicated standard macOS account, never your own ([Trust](trust.md#shell-and-hosts)). Only operator and coder workers in a run you started can ask for it; from any other origin it is blocked. Every command and file access counts as a write, including a read, [always asks](trust.md#always-ask), and never replays automatically. Setting it up is a Settings change that needs device authentication ([Trust](trust.md#settings-changes)). Results are untrusted and taint the run. The dedicated account cannot read your [vault](vault.md#agent-access); raw vault access for shell tools is **Later**.

- `shell_bash` runs one foreground command with a 60-second timeout and a combined 16 KiB output limit. Stopping the task ends the app's wait; detached descendants can outlive the command.
- `shell_read` and `shell_edit` take relative paths to regular UTF-8 files of at most 16 KiB, with no links. An edit replaces one exact, unique match and saves the file atomically, keeping ordinary permission bits (not extended attributes).
- `shell_worktree` (coder only) names a repository folder. The helper runs system Git with a fresh environment, hooks disabled and transports blocked, and refuses repositories with checkout filters, linked source folders or a `.git` pointer file. It creates a detached worktree at HEAD in a unique workspace folder and returns the relative folder, which the coder uses for its later approved operations and leaves for you to inspect. The worktree shares Git metadata with the original, so use only trusted repositories and don't approve commands that change shared branches or configuration.

## Web

`web_search(query, count?, freshness?)` and `web_fetch(url)`. Search uses Brave or DeepSeek search, whichever key is set ([Providers and keys](runtime.md#providers-and-keys)). `web_fetch` is `read` class only for URLs that appeared in a search result or in your own message; any other URL is treated like a `write` call and asks in every origin, since a page could use it to exfiltrate data.

## Which bots may use a connection

Every bot may use every MCP server and SSH host, the bots and connections added later too. A connection's page in Settings can
limit it to **Chosen Bots** instead: for two accounts of one service (a work and a personal mailbox) that must not be mixed
up, or a host only one bot should touch. The limit belongs to the connection, so what a bot can reach is never spread over
two places.

- A bot outside the limit isn't told of the connection, isn't offered its tools, and is refused by the gate if it calls one,
  its workers included. A change applies on the next call; it can't recall one already sent.
- A bot made later isn't in a limit until you choose it.
- A limit is saved with the rest of the connection's settings, with device authentication.

It says who may use a connection, not what a call may do: that is the write policy, approvals and web taint
([Trust](trust.md)), the same for every bot.

## MCP servers

- Added only by you, in **Settings → Advanced → MCP Servers**, with device authentication, or [shared by the administrator](administration.md#shared-connections). No tool can add a server. Adding one is its first-use approval. Its write policy defaults to `ask`.
- Removing a server or changing its address (scheme, host or port) deletes its [Authorization token](trust.md#secrets).
- Streamable HTTP servers connect from the space. A Mac's app also runs local stdio programs and passes their messages on, each shown with its program and arguments and approved on that Mac before it runs. Its tools are there while that app runs.
- An MCP Apps page can list app-visible tools on its original server and submit up to eight simultaneous requests. Native reviews appear one at a time in request order. A separate text capability lets an app propose a message for the Thread even if it exposes no app-visible tools. Each tool call or message requires native review and device authentication. Offline, the saved result shows. The limits are in [Artifacts](artifacts.md#mcp-apps).
- Discovery runs on startup, after settings edits and when you select **Reconnect Unavailable Servers**. It saves a per-assistant index of each server's visible tool names, titles, descriptions and input schemas, at most 256 tools and 256 KiB per list, bound to the server's settings by a SHA-256 fingerprint. A list that is too large or contains a recognized HTTP credential is skipped. At a restart, saved names and schemas are available for discovery while the host checks the server, but the index grants no read or replay permission: calls require a current connection, and offline tools cannot request approval or execute. Changing the server configuration, disabling it, removing it or restoring a backup invalidates its index, and existing registrations refuse calls after the server changes.
- A server may end a session that was idle. The next call then starts a new one and is sent again, once: the server refused it unread, so nothing happens twice. When no new session can be had, the server shows as offline and the call fails.

## SSH hosts

Hosts are added in **Settings → Advanced → SSH Hosts**, with device authentication, or [shared by the administrator](administration.md#shared-connections), each with a key of its own; no tool can add one. The administrator has to allow SSH for the person ([Tools](administration.md#tools)). Each host is reached one of two ways, chosen when it is added:

- **From the server** (the default), so routines can check a host whatever devices are on. The space has an SSH key of its own, made when the page for its first host opens and kept in its secret store. Settings shows the public half to put on the host. The space runs system OpenSSH with a configuration of its own, never the machine's, and answers as its key agent, so the private key is never written to disk or handed to a program. It looks the name up itself and gives OpenSSH the address, so the rules for the [home network](administration.md#tools) hold: a host there needs its address and port opened by the administrator, except for the administrator's own bots.
- **Through a Mac**, for hosts only that Mac knows how to reach. Its app uses the login's existing SSH keys, agent, configuration and trusted hosts, and works while the app runs there. It is added on that Mac; other devices show it and can't change it.

What follows holds for both:

- **Host keys are pinned.** From the server, adding a host shows its key's fingerprint for you to compare, and saving trusts exactly that key, which is part of what you sign; a host whose key changed is refused until you look at it again and save. Another address or port has to be looked at anew. Through a Mac, the key must already be trusted there. Interactive prompts, passwords, port and agent forwarding and automatic host-key updates are off.
- **Test Connection** checks a saved host as it was saved. The check runs a fixed `printf` through `sh -s`. It requires the exact reply and a successful exit within 15 seconds. The app discards stale results.
- Saving a replacement for a host while a call to it is waiting prevents that call from being dispatched.
- `ssh_exec` runs each command as a **detached job** on the host (`~/.cache/pi-durable/ssh/<job>/`), with an ID derived from the task, alias and command, and a persistent random prefix per store and per bot, so each bot's jobs have their own namespace. A rerun after a restart reattaches instead of running twice, and a job longer than the connection keeps going. `ssh_job` waits for a job again.
- The `operator` and `coder` roles can use `ssh_read`, `ssh_edit` and `ssh_bash` in an existing `~/Divergent` on the configured host. The coder can also request `ssh_worktree` for a fresh checkout at HEAD. These workspace operations [always ask](trust.md#always-ask), including reads, whatever the host's policy, and need a run you started: from any other origin they are blocked. Read-policy hosts permit only `ssh_read` among these four tools. The worker treats output as untrusted. A reviewed workspace call uses the detached job transport and does not automatically replay.
- The remote file helper uses isolated Python 3.8+ on POSIX. It traverses directories without following symlinks and replaces one unique passage atomically. The file must belong to the login, have a single link and contain UTF-8 text of at most 16 KiB. Git worktrees share repository metadata. Bash can access everything the login can access. Choose a dedicated account, and remember that each remote job saves its input and output on that host.

Each host has a policy: `read` (a read-only account), or a write policy (`ask` by default), as on every connector. Adding a host counts as its first use; after that the policy applies to raw `ssh_exec` and `ssh_job`:

| Policy | `ssh_exec` class | Behaviour |
| --- | --- | --- |
| `read` | `read` | You promise the account can only read. Runs without asking from every origin, and routine checks may call it. |
| Ask | `write` | Asks each time. |
| Review | `write` | In attended runs the classifier review passes a call that matches your request; anything else asks. Unattended runs follow the [policy matrix](trust.md#policy-matrix). |
| Allow | `write` | Runs without asking in attended runs; unattended runs follow the [policy matrix](trust.md#policy-matrix). |

Use a dedicated low-privilege account per host, and a read-only account for a `read` host; the policy gates our tools but is not an OS sandbox.

## Codemode

Model-written JS in QuickJS where the only capability is `await tools.<name>(args)`:

- One turn, many calls ("weather + next 3 events + is the NAS backup done"), and only the printed output reaches the model.
- Durable: the script replays its journal after a restart without redoing finished calls.
- `store` / `load` persist small JSON per conversation. Routine checks use this.
- `artifacts.list()`, `.get(id)`, `.find(text)` read artifacts on every role. An artifact's `refresh` script is codemode too: it reads and returns, and code writes ([Artifacts](artifacts.md#owned-data-and-views-over-connectors)).
- Runs in a fresh native QuickJS runtime per script, on its own thread ([Platforms](platforms.md#the-host-contract)). The Node dev host uses Pi's own sandbox.
- `models.*` is off; it would spend keys outside the visible tools. A routine check gets direct `read`-class tools only (artifacts through `artifacts_list` and `artifacts_get`). A routine's optional `screen` is a separate classifier call after the check ([Routines](routines.md#checks)).

## Skills

The skills are the space's, and every bot has all of them, whichever Thread they were made in. Each is one Markdown file in the vault's `skills/` [folder](vault.md#layout): frontmatter with its ID, name and description, and the procedure as the body. The vault index lists them, and a skill edited outside the app is adopted like a note. The model sees names and descriptions in the prompt. It calls `skill_read` for the Markdown procedure. A user can save directly in **Settings → Advanced → Skills**. The assistant can propose a new entry with `skill_propose` from the Thread. This is an administrative operation with a review card. A skill cannot grant tool access.

A space can hold 32 entries. Names start with a letter and use up to 40 lowercase letters, digits and single hyphens. Descriptions and instructions are limited to 160 and 8,000 characters respectively; a skill file edited outside the app that breaks these limits is reported in **Settings → Vault** and left out. Saving or deleting goes through the vault layer and checks the version again inside the transaction; a file changed on disk meanwhile gets a conflict copy, never an overwrite ([Vault](vault.md#the-vault-layer)). The Apple editor keeps unsaved changes in memory and offers to copy conflicting edits. **Copy SKILL.md** includes the name, description and procedure. The optional [Board template](artifacts.md#blueprints) is saved beside its skill as `<name>.template.json`.

## Bot computers

**Later.** A bot's own Linux machine with a shell, files and a browser, which you can watch and take over to sign in. It is a connector like any other, behind one neutral interface: start and stop, run a command, read and write files, see and use the screen.

- **Providers** are containers on a Linux computer, the server or another one, and hosted sandboxes. The administrator configures them, and sets who may use them and how much processor, memory and disk each gets. None is on until then.
- **It is the boundary.** What runs inside can't reach the server, a space, the home network or any key. A computer belongs to one space, and its files are not the vault.
- **It counts as outside content**: a run that used one is web-tainted, and what leaves it goes through the gate as usual.
