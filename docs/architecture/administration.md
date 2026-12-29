# Administration

The server has one **administrator**, the person whose device was connected first ([Setting up a server](server.md#setting-up-a-server)). They decide who is on it, what it may cost, and which models and tools there are. Being administrator is a role beside their own space, not a way into anyone else's: **Settings → Administration** shows only on their devices, and [a page of the server](#the-administrators-page) opens with their password. A second administrator is **Later**.

## Three levels

Every setting an administrator controls resolves the same way:

1. **Server default**, for everyone.
2. **Person's override**, set by the administrator for one person, in either direction.
3. **Personal choice**, made by the person, only within what 1 and 2 allow.

A setting that was decided for a person shows in their Settings with its value and **Set by your administrator**, not hidden and not as a switch that does nothing. A change applies from the next model call or tool call. If it takes away something in use (a model chosen for a tier, a connected service), the person's choice is kept but not used, a line in Settings says so, and it comes back when allowed again.

| Area | The administrator sets | The person chooses |
| --- | --- | --- |
| **Models** | Providers and shared keys, allowed models, the default for each tier, whether people may add their own key | A preset or model for each tier among the allowed ones; their own key |
| **Budget** | Monthly and daily limits, the warning, what happens at the limit | Lower limits, for themselves or a routine |
| **Tools** | Which kinds are available: web, HTTP MCP servers, services on the home network, webhooks, Live Conversation, local shell and SSH | Which of those their bots use, their write policy, every approval |
| **Resources** | Storage, attachment size, simultaneous tasks, memory and processor share | What to keep or delete |
| **People** | Invite, suspend, reset devices, remove | Their devices, recovery code, export, leaving |
| **Server** | Name, relay, backups, updates, health | — |

## Models

- **Shared keys** are entered in **Administration → Models and Keys** in the native secure field and go to the server's secret store ([Secrets](trust.md#secrets)). A saved one is tried with a small request and is never shown again. Spaces use them; no device receives one.
- **Allowed models** are chosen from the [model catalog](runtime.md#the-model-catalog), all of them at first. Only a model with a complete price can be allowed on a shared key, since its budget depends on it.
- **Defaults** per tier apply to everyone who hasn't chosen.
- **People's own keys** are allowed or not. A person with their own key uses it for that provider instead of the shared one; what it costs is theirs, counts toward their personal limits, and not toward the administrator's.

## Budgets

A person's budget covers every call on a shared key: their messages, workers, routines, summaries, voice and paid services with a price.

- **A monthly limit**, in US dollars, for each calendar month in the server's time zone; and an optional **daily limit**. Both have a server default. An invitation can't be created before the monthly one is set or **No Limit** is chosen on purpose.
- **A warning at 80%**: a notice in the person's app, once a month.
- **At the limit**, one of:
  - **Switch to a Cheaper Model** (the default): every tier runs on the **economy model** the administrator chose, up to an **allowance** (10% of the limit unless changed). Routines stop, except reminders, which cost nothing. The Thread says so. When the allowance is used up, it stops.
  - **Stop**: nothing new runs.

  Stopped means that no model is called. Threads, the Board, notes and reminders work, and a message you send says what was reached and when it starts again.
- **Ask for More…**, in the notice and in **Settings → Spending**, sends the administrator an amount and an optional note. They get a notification and answer with one tap: raise this month, raise every month, or not now. The person is told.

**How it is enforced.** Before each call the space asks the manager for a **reservation**: the most the call can cost, from the request's size, the model's output cap and the catalog's price. The manager holds the ledger for the whole server and grants reservations one at a time, so tasks running side by side can't pass the limit together. When the call ends, the reservation is replaced by its real cost; one whose space died is counted in full until the provider's usage is known, or for good when it never is. A call that doesn't fit is first tried with a smaller output cap, down to 1,000 tokens, and otherwise treated as over the limit. Without a reservation, the space's fetch doesn't add the shared key, so nothing above it, the agent or a changed app, can spend past the limit.

What the provider bills can still differ from the catalog's price, and a provider's own cap on the shared key is the last line; **Models and Keys** recommends setting one. Personal limits and each routine's monthly cap are in [Cost controls](runtime.md#cost-controls).

## Tools

The administrator can make a kind of tool unavailable, for everyone or a person. It then isn't offered to bots, and the space's gate refuses it.

- **The home network is closed.** The server sits inside somebody's home, so a space's connections (`web_fetch`, MCP servers, the CalDAV address, SSH) can't reach private, loopback or link-local addresses, whatever name leads to them. The administrator can open single addresses with their port (**Services at Home**, such as Home Assistant or a NAS) to chosen people, in the app or with `divergent-server open nas.local:5230`. What is opened is that address as it was written and that port, nothing beside it. An address is checked when the connection is made, not only when it is saved, and so is each redirect. A connection doesn't go through a proxy, which would look names up by itself.
- **Webhooks** arrive at one port of this machine, which the administrator chooses in the app or with `divergent-server webhooks --port 8790`. Until then nobody can turn them on; `--off` ends them for everyone, and keeps each person's key ([Event sources](routines.md#event-sources)).
- **The machine itself** is nobody's tool. A space has no shell and no files on the server. The local shell runs on a Mac of the person's own, through its app ([Capabilities](capabilities.md#mac-connectors)). SSH goes out from the space to hosts the person added ([SSH hosts](capabilities.md#ssh-hosts)), and to the server itself only if the administrator opens its address, which setup advises against. The administrator allows both per person, off for others at first.
- **Stricter, never looser.** For any tool the administrator can require **Always Ask Me**. They can't lower anyone's write policy, turn off the [always-ask list](trust.md#always-ask), or answer an approval.

## Resources

Per space, with server defaults: storage (10 GB), simultaneous tasks (4), memory (1 GB) and a share of the processor that leaves the desktop responsive. At 90% of its storage a person is told; when it is full, new attachments and imports are refused with the reason, and conversations go on. A space over its memory restarts, unlocked, and the administrator sees that it did.

## People

**Administration → People** lists everyone: name, this month's cost against the limit, storage, devices and when one was last seen, whether the space is locked, its last backup, and errors by kind.

| Action | Effect |
| --- | --- |
| **Invite…** | [Invitations](invitations.md) |
| **Change Limits…** | The person's overrides. They are told what changed |
| **Suspend** | Stops the person's runs and routines and locks the space. Their devices show the cache and that they are suspended. Nothing is deleted; **Resume** ends it |
| **Reset Devices…** | For someone who lost every device: removes them all from the roster and makes a new-device link. It opens nothing without the person's recovery code ([Adding a device](devices.md#adding-a-device)); without the code, the only way on is a new, empty space |
| **Rename…** | Changes how the administrator lists them |
| **Remove…** | Ends their use as **Suspend** does. For 30 days the administrator can **Restore** them; then the space is erased, and its backups 35 days after that. **Erase Now** skips the 30 days and asks twice. Someone who never joined is erased at once |

A space erases itself: the manager can't read or delete another account's files. It locks first, deletes everything it has, and then tells the manager, which forgets its tunnel key. One that was interrupted goes on with it when it starts again.

A person can leave by themselves with **Settings → Devices → Leave This Server…**, after an offer to export. The administrator can't be removed, and can hand the role to another person, who has to accept it.

## The administrator's page

A page in a browser for looking after people without the app. The manager serves it once it is turned on with `divergent-server web --port 8720`, which asks for a password; `--off` ends it.

- **What it does**: lists people, adds, renames, suspends, resumes, removes, restores and erases them, resets devices, and shows the server's health and the administration log. Models, budgets, tools and the server itself are changed in the app or the terminal. It shows nothing that the app wouldn't ([What the administrator sees](#what-the-administrator-sees)).
- **Add Person…** makes an empty space and shows a link for its first device, with a QR code: the pairing code of [Adding a device](devices.md#adding-a-device), good for ten minutes and one device. It has no PIN, so whoever has the link can use it. Someone who didn't come in time gets another with **Show Link**. A space that ever had a device gets none. One link is good at a time on the whole server.
- **Who gets in.** The page listens on `127.0.0.1` only. To open it on other devices, the administrator puts something that serves HTTPS in front, such as `tailscale serve`; without HTTPS the password could be read on its way. The password has at least 12 characters and is kept as an Argon2id hash among the server's secrets. After five wrong ones in a row each try has to wait, up to a minute.
- **Sessions** last twelve hours at most, and end with **Sign Out**, a new password or a restart of the manager. The browser keeps the session's token for that tab only, and never as a cookie, which would go to every service on the same host.
- **Removing, erasing and resetting** ask for the password again, so a page left open isn't enough. The manager decides what may be done, and the page only asks.

## What the administrator sees

- **Sees**: the People list above; cost by person, day and model; the server's health: version, uptime, disk, processor and memory, relay, backups, sleep settings, and errors by kind without their text.
- **Doesn't see**: conversations, memory, notes, files, bots' names and personas, routines and what they do, which tools or sites were used, or what an approval asked. The app has no screen for these and the manager is never sent them; the spaces' files are encrypted ([Locked and unlocked](server.md#locked-and-unlocked)).
- **Can't do in the app**: approve for someone, read or export their space, unlock it, add a device to it, or loosen their safety settings.

These are the limits of the app. Someone in full control of the machine could change its software, which the person is told when they join ([What this protects](server.md#what-this-protects)).

Every administrative change is recorded in the **administration log**: what, for whom and when. The administrator sees all of it; each person sees the entries about themselves in **Settings → Privacy**.

## How changes are made

What [the administrator's page](#the-administrators-page) changes is allowed by its password. Everything below is about the app.

The administrator's app sends changes to the manager over its own tunnel, which admits only the administrator's devices ([Client protocol](server.md#client-protocol)). Changing a key, a limit upward, people, tools, the relay, backups or the role needs device authentication and is signed with the device's approval key; the manager checks the signature. Lowering a limit and suspending need none, so stopping something is quick. No tool, bot or routine can make any of these changes, the administrator's own included.
