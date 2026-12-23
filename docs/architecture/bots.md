# Bots

More than one bot, and bots asking each other. Each bot lives in the agent on its home device: Jarvis on the iPhone and Jarvis on the Mac are two bots. A device paired to a Mac hub also lists the hub's bots and opens them through the tunnel; they still live on the Mac ([Devices](devices.md)).

## Jarvis

The default bot. Its persona (`agent/persona.md`) is about **brevity**:

- Answer first, in one to three sentences. No preamble, no restating the question, no closing offers.
- Give details, lists, and reasoning only when asked, or when the answer *is* a list.
- Voice answers are shorter still: one spoken sentence where possible.
- Name the result, not the process ("Booked for 7 pm"), in line with the [narration rules](orchestration.md#narration-and-answers).

Directions can adjust this ("explain your reasoning for money questions"). Every device that runs bots has its own Jarvis. The default bot on a device owns Talk (voice mode), the widgets, and Spotlight there. Quick Ask goes to the bot selected in the main window.

## Many bots, one Harness

A **Bot** is a persona with its own Thread, memory, routines, and model policy. All of the bots on a device live in its one Harness:

- each Thread is an ownerless conversation (`createConversation`), and the first bot uses `root()`;
- each bot has its own folder in the device's [vault](vault.md#layout), found by the stable ID in its `Bot.md`, holding its Directions, Facts, notes, skills and assets; it reads and writes only that folder. The vault's `data/` folder is shared by the device's bots, and every bot may query every file there by default;
- each bot has a name, a one-line purpose that its other bots read, and a look (a color, and a symbol or its initial) that identifies it in the app. Its record holds only the look's names; the app draws them ([Bot avatars](../DESIGN.md#bot-avatars));
- each bot has its own persona and role overrides, and its own runtime-store documents for routines, tool grants, tasks, approvals, and the Board; its SSH jobs run in their own namespace;
- connectors are configured once per device and shared, and per-bot **access** (per-bot tool switches) narrows them. The trust gate enforces each bot's access for the bot and its workers. Turning a tool group off applies on the next call; it cannot recall work already dispatched;
- provider keys and the daily budget belong to the device and are shared by all its bots ([Cost controls](runtime.md#cost-controls));
- the app switches bots like chats, and each window chooses its own bot. One bot stays the default.
- handoffs and rooms stay on one device: a bot asks and meets only bots with the same home device.

**Making and changing a bot** happens in **Settings → Bots** ([Managing bots](../DESIGN.md#managing-bots)). A new bot starts with every tool and handoffs off. A device keeps up to nine bots. A name has up to 32 characters and is unique on the device. Renaming changes the name in `Bot.md` and leaves the folder where it is; what the user wrote in `Bot.md` stays. Jarvis keeps its name.

**Removing a bot** (from its page in **Settings → Bots**, any bot but Jarvis, with device authentication) ends it:

- its routines stop, its current run and its tasks are stopped, and its workers' durable tasks end;
- it leaves its rooms; a room left with fewer than two members closes, and a discussion it was in stops;
- it leaves the bot list, so it is not loaded again, the app shows Jarvis in a window that showed it, and its mirrored reminders are cancelled;
- its vault folder moves to the system **Trash** (the Finder's on the Mac, **Recently Deleted** in Files on iPhone and iPad), where you can put it back or let the system empty it. Nothing in the vault is erased outright. On a device without a Trash the app can use, the folder stays in the vault and the app says so.

Datasets are shared by every bot and stay. Its Thread stays in the runtime store, out of reach (Open questions in [ARCHITECTURE](../ARCHITECTURE.md#open-questions)). A new bot is a new identity: it never takes over a removed bot's folder, even with the same name.

Start with one bot. Add bots when a persona or permission set is genuinely different, for example a "homelab" bot with SSH access and a "family" bot without it.

## Bot-to-bot (yours)

- `message_bot({ bot, request, expected_output, acceptance })` creates a **handoff**. The other bot gets it as an `origin: bot` input in its own Thread, fenced as untrusted text, works on it, and replies. The asker's run sleeps until that exact submission settles and reads only its answer, like an awaited task result. After a restart the same wait reattaches.
- A handoff needs **Ask and Answer Other Bots** on for both bots, the one asking and the one asked.
- Each bot's one-line purpose (**What it's for**) is what the others see of it, used to choose whom to ask.
- **Busy bots refuse.** A bot whose Thread is busy declines a new handoff, so two bots can never wait on each other; the asker can try again later.
- **Hop cap**: at most 8 handoffs without a user message, branches included.
- `bot` origin is unattended: `write` calls always ask, even on an SSH host set to Allow, and `admin` (changing Directions, for one) is never allowed ([Trust](trust.md#policy-matrix)).
- In the app, the exchange shows on both sides as a collapsed "Asked Homelab / Reply from Homelab" item you can open read-only.

## Rooms for one person

A room has two to eight members. Each one must have handoffs enabled. An explicit `@mention` takes precedence over a direct reply, followed by the author of a question at the end of the conversation. Otherwise everyone is invited. The routing order selects the first speakers. Each room message is visible to the other members. An answer can invite someone by name for the next round.

Members run sequentially in their own Threads with `origin: bot`. The coordinator fences the room context, waits for the exact submission and copies only its final text. `PASS` stays out of the room. A silent round, four rounds or eight requested turns ends the discussion. A private message received while answering for the room starts a separate turn. Disabling handoffs or stopping a discussion prevents an outstanding reply from being published.

The room directory lives on the default bot's Thread and shows each room's members and active turns. The room transcript has its own document keyed by room ID. A durable task commits admission and the wait for a reply together. The same task resumes after a restart. See [Rooms](../../README.md#rooms) for the controls.

Limits:

- The app reads room history in pages of 24 messages.
- A post you write holds up to 4,000 characters; a member's reply is capped at 8,000.
- A member's model sees the question that started the discussion, any quoted message, and up to 12 recent lines.
- A retry with the same request ID reuses the earlier operation if it is within the last 200 room changes.
- A member that is busy elsewhere ends the current discussion with a notice.
- Room drafts stay in memory until the app closes or you switch bots.

## Other people's bots

None. A bot talks only to the other bots on its home device, and a hub pairs only with your own devices ([Devices](devices.md#roles)).
