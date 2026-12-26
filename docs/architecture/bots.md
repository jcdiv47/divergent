# Bots

More than one bot, and bots asking each other. Each bot lives in the agent on its home device: Jarvis on the iPhone and Jarvis on the Mac are two bots. A device paired to a Mac hub also lists the hub's bots and opens them through the tunnel; they still live on the Mac ([Devices](devices.md)).

## Equal bots

The bots on a device have the same capabilities: the same built-in tools, connectors, device tools, skills, models and
datasets. What each has of its own is its **Thread**, its **persona**, and its **memory** (Facts and notes), with
the tasks, routines and Board that come out of its Thread. So a bot is someone to talk to about something, not a set of
permissions. The one exception is made on a connector, not on a bot: a server or a host can be limited to some bots
([Which bots may use a connection](capabilities.md#which-bots-may-use-a-connection)).

Every bot has the persona in `agent/persona.md` under its own name, which is about **brevity**:

- Answer first, in one to three sentences. No preamble, no restating the question, no closing offers.
- Give details, lists, and reasoning only when asked, or when the answer *is* a list.
- Voice answers are shorter still: one spoken sentence where possible.
- Name the result, not the process ("Booked for 7 pm"), in line with the [narration rules](orchestration.md#narration-and-answers).

What you write in its **Persona** is added to that: how it speaks, and standing rules, which can adjust it ("explain your reasoning for money
questions").

## The primary bot

A device always has exactly one primary bot. A new device starts with one bot, **Jarvis**, which is primary until you make
another one primary in its place. The primary bot:

- is at the top of [the list](../DESIGN.md#the-list-of-bots), and the one a window opens on the first time (after that, on the bot it last showed);
- answers what comes from outside the window: Quick Ask, Talk (voice mode), the widgets and Spotlight, and the menu bar's
  and the Dock's Board, Tasks and Routines are its own;
- gets the card that says what a [setup kit](setup-kits.md) did;
- can be renamed and changed like any bot, but not removed: make another bot primary first.

Being primary gives it no capability and no trust the others lack.

## Many bots, one Harness

A **Bot** is a persona with its own Thread, memory, routines, and model policy. All of the bots on a device live in its one Harness:

- each Thread is an ownerless conversation (`createConversation`), and the bot a device starts with uses `root()`, which stays when it is removed;
- each bot has its own folder in the device's [vault](vault.md#layout), found by the stable ID in its `Bot.md`, holding its Facts, notes and assets; it reads and writes only that folder. The vault's `skills/` and `data/` folders are shared by the device's bots, and every bot may query every file there by default;
- each bot has a name, a one-line purpose that its other bots read, and a look (a color, and a symbol or its initial) that identifies it in the app. Its record holds only the look's names; the app draws them ([Bot avatars](../DESIGN.md#bot-avatars));
- each bot has its own persona and role overrides, and its own runtime-store documents for routines, tool grants, tasks, approvals, and the Board; its SSH jobs run in their own namespace;
- connectors and [skills](capabilities.md#skills) belong to the device and are every bot's. The trust gate enforces a connector's limit to some bots for the bot and its workers;
- provider keys and the daily budget belong to the device and are shared by all its bots ([Cost controls](runtime.md#cost-controls));
- the app lists bots like chats: the agent keeps, for each, the last thing said in its Thread and the last entry you have seen, which a client marks by having the Thread on screen ([Client protocol](host.md#client-protocol)). Each window chooses its own bot;
- handoffs and rooms stay on one device: a bot asks and meets only bots with the same home device.

**Making and changing a bot** happens in the list of bots and on the bot's page ([Managing bots](../DESIGN.md#managing-bots)). A new bot starts with handoffs off. A device keeps up to nine bots. A name has up to 32 characters and is unique on the device. Renaming changes the name in `Bot.md` and leaves the folder where it is; what the user wrote in `Bot.md` stays.

**Removing a bot** (from its page, any bot but the primary one, with device authentication) ends it:

- its routines stop, its current run and its tasks are stopped, and its workers' durable tasks end;
- it leaves its rooms; a room left with fewer than two members closes, and a discussion it was in stops;
- it leaves the bot list, so it is not loaded again, the app shows the primary bot in a window that showed it, connectors limited to it are no longer (one limited to it alone is then nobody's, never everybody's), and its mirrored reminders are cancelled;
- its vault folder moves to the system **Trash** (the Finder's on the Mac, **Recently Deleted** in Files on iPhone and iPad), where you can put it back or let the system empty it. Nothing in the vault is erased outright. On a device without a Trash the app can use, the folder stays in the vault and the app says so.

Datasets are shared by every bot and stay. Its Thread stays in the runtime store, out of reach (Open questions in [ARCHITECTURE](../ARCHITECTURE.md#open-questions)). A new bot is a new identity: it never takes over a removed bot's folder, even with the same name.

Start with one bot. Add a bot for what you'd want to talk to on its own, with its own voice and memory: a language tutor, a household you run, a long project. Work that needs neither is a [worker](orchestration.md#roles)'s, whichever bot you ask.

## Bot-to-bot (yours)

- `message_bot({ bot, request, expected_output, acceptance })` creates a **handoff**. The other bot gets it as an `origin: bot` input in its own Thread, fenced as untrusted text, works on it, and replies. The asker's run sleeps until that exact submission settles and reads only its answer, like an awaited task result. After a restart the same wait reattaches.
- A handoff needs **Ask and Answer Other Bots** on for both bots, the one asking and the one asked.
- Each bot's one-line purpose (**What it's for**) is what the others see of it, used to choose whom to ask.
- **Busy bots refuse.** A bot whose Thread is busy declines a new handoff, so two bots can never wait on each other; the asker can try again later.
- **Hop cap**: at most 8 handoffs without a user message, branches included.
- `bot` origin is unattended: `write` calls always ask, even on an SSH host set to `allow`, and `admin` (changing the persona, for one) is never allowed ([Trust](trust.md#policy-matrix)).
- In the app, the exchange shows on both sides as a collapsed "Asked Homelab / Reply from Homelab" item you can open read-only.

## Rooms for one person

A room has two to eight members. Each one must have handoffs enabled. An explicit `@mention` takes precedence over a direct reply, followed by the author of a question at the end of the conversation. Otherwise everyone is invited. The routing order selects the first speakers. Each room message is visible to the other members. An answer can invite someone by name for the next round.

Members run sequentially in their own Threads with `origin: bot`. The coordinator fences the room context, waits for the exact submission and copies only its final text. `PASS` stays out of the room. A silent round, four rounds or eight requested turns ends the discussion. A private message received while answering for the room starts a separate turn. Disabling handoffs or stopping a discussion prevents an outstanding reply from being published.

The room directory lives on the store's root conversation and shows each room's members and active turns. The room transcript has its own document keyed by room ID. A durable task commits admission and the wait for a reply together. The same task resumes after a restart. See [Rooms](../../README.md#rooms) for the controls.

Limits:

- The app reads room history in pages of 24 messages.
- A post you write holds up to 4,000 characters; a member's reply is capped at 8,000.
- A member's model sees the question that started the discussion, any quoted message, and up to 12 recent lines.
- A retry with the same request ID reuses the earlier operation if it is within the last 200 room changes.
- A member that is busy elsewhere ends the current discussion with a notice.
- Room drafts stay in memory until the app closes or you switch bots.

## Other people's bots

None. A bot talks only to the other bots on its home device, and a hub pairs only with your own devices ([Devices](devices.md#roles)).
