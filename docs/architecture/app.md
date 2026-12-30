# App

One NSH app, packaged for iPhone, iPad, Mac, and Android. On every device it is a client of its person's [space](server.md): it renders the Thread, sends what you say, keeps an encrypted copy for reading offline, serves the device's tools, and is where you answer approvals ([Devices](devices.md)). It runs no agent. Platform specifics are in [Platforms](platforms.md); visual and motion rules are in [DESIGN](../DESIGN.md).

## Surfaces

The same screens on every device, written once in TSX:

| Surface | Shows |
| --- | --- |
| **Thread** | The single long conversation with the selected bot: your messages, answers (a short preamble, collapsible steps, then the answer text), [cards](#cards), voice lines, and artifact link chips and live embeds inside answers ([Artifacts](artifacts.md#referencing-artifacts-in-chat)). **Load Earlier** pages back. Live progress sits at the bottom while a run is going ([Live progress](#live-progress)). |
| **Step results** | The Thread counts declined requests separately from failed calls. Expand the steps to see which request you declined. |
| **Bots** | The [list of bots](../DESIGN.md#the-list-of-bots) and rooms, with what each last said: the first page on phones, the sidebar on the Mac and a wide iPad |
| **Search** | What the words match in [everything of every bot](#search), in one list. It belongs to no bot: it opens from the list of bots |
| **Library** | A place, like Board, Tasks, Routines and Notes (on [the bot's page](../DESIGN.md#managing-bots) on phones, in the sidebar on the Mac and a wide iPad): the photos and files you attached and the links said in the bot's Thread, in one list with stars ([Library](#library)) |
| **Board** | A place, like Library: pinned artifacts as a grid of live tiles, then the pages that aren't pinned ([The Board](../DESIGN.md#the-board)). Each opens its page: the full view and its More menu ([Artifacts](artifacts.md#where-artifacts-appear)). |
| **Tasks** | In-flight and recent tasks in four groups ([Tasks screen](#tasks-screen)). Opens a worker transcript read-only. |
| **Routines** | Next run, last outcome, cost, a switch that pauses and resumes, and **Test Now** / **Edit** / **Delete…** in each one's menu |
| **Notes** | A place, like Board, Tasks and Routines: the bot's [notes](memory.md#notes), searchable by title, text or tag, with **New Note**. A note opens as it reads, its Markdown drawn as an answer's is; **Edit Note** shows its source, with [tools and keys that write the Markdown](../DESIGN.md#writing-a-note), and **Read Note** draws the edit before it is saved. A new note, and one with unsaved edits, opens in the editor. **New Device Note** makes one that [stays on this device](devices.md#device-notes). |
| **Settings** | What belongs to the person and all their bots, and what belongs to this device. What each category holds and where it appears is in [DESIGN](../DESIGN.md#navigation-and-settings); how changes are made is in [Changes in Settings](#changes-in-settings). |

**The transcript is the demanding screen.** Rows are keyed by row ID and updated in place, so a streamed token touches only the live row and finished rows never re-render. The composer sits on the keyboard, with the transcript rising and falling on the keyboard's curve, following the end while it grows (unless you scroll or open a row), starting at the top while short, and centring a found message. In NSH that means keyed list rows, fine-grained signals per row, and NSH's keyboard APIs.

The UI holds no state of its own beyond view state. It talks to the `divergent-native` module, which keeps the connection, the cache and the queue ([Client protocol](server.md#client-protocol), [Platforms](platforms.md#layers)). A screen draws from the cache at once and changes as the space's changes arrive.

### Answer steps

Short conversations start at the top. A long Thread opens at the latest message. Expanding an answer's steps holds the reading position while new text arrives. **Jump to Latest** (a row below the list) or sending a message closes the steps and resumes following. While typing during a run, **Stop** remains next to **Send**. Stopping keeps the draft. A stopped request stays cancelled: the assistant is told it was stopped, so a later turn never picks it up again.

Finished answers with tool steps show a count and any failures. Tap to review the actions, the model's thinking (as **Thought process** rows) and its narration notes in order, each with an icon for its kind (web, search, files, calendar…); identical steps in a row with nothing of their own to say merge into one, as **Using docs ×3**. The disclosure can stay open while new rows arrive, and clears when switching bots. Every answer has **Read Aloud** and **Copy**, any part of one can be [cited](#citing-an-answer), and the whole [replied to](#replying-to-a-message).

### Citing an answer

Selecting text in an answer offers **Cite** and **Copy as Markdown** beside the system's own **Copy**, which copies plain text: hold a finger on the text on phones, right-click a selection on the Mac. There is no button for it on the answer. **Copy as Markdown** keeps the passage's formatting, links and tables; part of one line comes without its bullet or heading mark.

**Cite** puts the passage in the composer as a chip where the caret is, and you go on typing around it. A message holds up to ten citations, each a passage of up to 4,000 characters. The caret steps over a chip as over one character, and Backspace deletes it whole. Only answers can be cited, preamble or final text, and only once they have landed; steps, cards and passages of your own messages can't.

Pressing a chip, in the draft or in a sent message, opens the citation: the passage among the words around it, **Go to Message** and **Copy Passage**; in the draft also a comment of yours and **Remove from Message**. **Go to Message** scrolls the Thread to the passage and marks it for a moment. When the Thread no longer holds the answer, it opens read-only on a page of its own with the messages around it.

A citation names its message's entry, so it stays valid however far back that is. The passage goes to the model beside your message, fenced as the assistant's words and never as yours ([Trust](trust.md#citations)). Search and recall find a message by what you wrote, not by what it cites.

### Replying to a message

A reply points at a whole message: an answer, or one of your own. **Reply** under an answer starts it, and a swipe on a message of yours, or its **Reply** where there is no swipe ([Design](../DESIGN.md#replying-to-a-message)). The composer then shows whom you reply to and the start of the text above its field, and the field takes the focus. A message replies to one other: choosing another takes its place.

A reply travels as a citation, the message's first, on a line of its own before your text, and counts among its ten. So the sent message shows what it replied to, and a press on that opens it like any citation. It holds the message's words without formatting. A message longer than a citation holds is cut after a paragraph or a sentence, else after a word, and ends with "…"; the assistant can open the whole one. In a reply to a message of yours that cites others, "…" stands for what it cites.

What the draft replies to belongs to that bot's draft: it stays when you leave the Thread, comes back when sending fails, waits with the message in [the queue](devices.md#the-queue), and is there again when you edit one that waits. A reply needs words or an attachment to be sent.

### Live progress

While a run is going the view carries `progress`: the steps its entries hold so far, those whose tool call still works marked `running` (labelled with the nested call a script is making, such as **Searching the web** inside **Looking things up**), when the run started as the host saw it, and the tail of the model's thinking, or its narration while it calls tools: at least the last 600 characters, cut at the start of a line so what is shown never wraps anew as more arrives (a line over 4,000 characters is cut inside, in large steps). While the model isn't thinking, the tail is of what it last thought. The Thread shows it above the composer: a breathing dot, what it is doing and how long it has been going, then the newest three rows and a box of fixed height with the thinking ([Motion](../DESIGN.md#motion-inventory)). A **Thought process** row shows only its name here until **Show All**, since the box has the words. Older rows fold into **N more steps · Show All**. The header closes and opens the rest. A preamble the model wrote before its first tool call stays where it was written, under your message, above any card the run makes and the trace ([Narration and answers](orchestration.md#narration-and-answers)). When the answer starts streaming, only **N steps** stays above it; when it lands, the trace goes and the answer's folded steps keep the record. Entries carry no times, so a finished answer shows no duration, and a run already going when the space started counts from then.

While a run works the composer reads **Add or redirect…**: a message sent then steers the run (it joins after the current tool round) instead of waiting for a new one. The exception is a run that began with `origin: bot` input: your message waits and starts its own turn.

### When a run fails

A message whose tier has no usable key is not admitted: the Thread explains the setup it needs. Provider outages (5xx, 429, network errors) don't end a run: it backs off silently and the Thread shows **Waiting for model**, with no time limit ([Failure policy](runtime.md#failure-policy)).

A run that ended without an answer comes with `failure: { reason, detail }`. The Thread says what happened in plain words, with the provider's message under it: a refused key, a billing or quota refusal, the same 4xx error three times, no model (the run's provider stopped answering), a long run that reached its **step limit**, an interruption, or a fault in the host. **Try Again** (**Continue** after the step limit) sends `retry`, which admits a `continue`: the run goes again on the context as it is, so the unanswered message gets its answer without being said twice. It works only while idle. A refused key or a quota also offers **Settings → AI Service**, and a missing model **Settings → Advanced → Models**. Successful answers have no retry: answers here act (book, pay, message), and running one again could act twice.

### Search

Search is read-only and calls no model. It is literal, ignores case, goes over every bot at once and follows the typing: each letter looks through the names of bots and rooms and keeps, of what was found before, what still matches; a short pause (150 ms) then asks the bots. How the results look and where each opens is in [Design](../DESIGN.md#search).

| Found | Where the words are looked for |
| --- | --- |
| Bots, rooms | The name |
| Routines | The name, the instructions or the reminder's text, the schedule |
| Tasks | The title, the last report's summary, the brief |
| Pages (artifacts), archived ones too | The title and the summary |
| Notes | The title, the tags, the start of the text that the space sends with the list of notes |
| Messages | What you wrote and what the bot answered, in the whole Thread |

The app holds the state of every bot and looks through bots, rooms, routines, tasks and pages itself. For the rest it asks each bot at the same time, with `notes` and with `search { query, before? }`, and merges the answers by time.

- **A Thread's matches** come at most 30 at a time, the latest first, each with its entry, its author, the text around the match and when it was said. The space reads them from its recall index, which holds every message and answer. As many as 30 mean that there may be more: `before` names the last one's entry and asks for those before it.
- **Further back.** The list goes only as far back as every Thread was looked through. What is older waits, whatever its kind, until **Show Older Results** asks the Threads that hold more. So older results only ever follow the ones that show.
- **Late answers.** Each search has a number, and an answer to an earlier one is dropped. An answer that comes after the list showed never moves its rows.
- **A space that leaves out the time** of a match keeps the order within each Thread. Such a match shows no time, and nothing further back can be asked for.

Choosing a message centers its text in a separate view. This leaves the live list and composer alone. Messages from either side of the match can be loaded without triggering cards.

### Offline

Without a connection the app stays useful but honest: the Thread, Board, tasks, routines, notes and search show this device's copy, with when it was last up to date. A message you send waits as **Waiting to Send** and goes by itself ([The cache](devices.md#the-cache), [The queue](devices.md#the-queue)). Your bots go on working on the server. Mirrored reminders still fire ([Offline](server.md#offline)).

### When the space is locked

After the server restarted, the app unlocks the space as soon as it connects, and says **Unlocking…** in the meantime. Nobody has to press anything; opening the app from the **Tap to unlock your bots** notification is enough ([Locked and unlocked](server.md#locked-and-unlocked)).

### When a limit is reached

At 80% of the month's budget a notice shows once. At the limit the Thread says which: that answers come from a cheaper model for now, or that nothing more runs until a date, with **Ask for More…** ([Budgets](administration.md#budgets)). Everything stays readable, and a message sent then waits in the composer, not in the Thread.

### Changes in Settings

Connectors are added only in Settings, never by a tool, and adding one is its first-use approval ([Trust](trust.md#settings-changes)). Every admin change made in Settings (adding or changing a connector or its policy, keys, webhooks, the local shell, a persona) needs device authentication first: Face ID, Touch ID, the passcode or the account password.

Every connector's page (each MCP server, each SSH host, and each group of the device's tools) has a write policy; the policies, what Settings calls them and their defaults are in [Trust](trust.md#policy-matrix). Grants made from an approval card are per tool and listed in **Settings → Advanced → Always Allowed**.

A model key is added step by step in **Settings → AI Service**; every key is listed in **Settings → Advanced → Keys**. What each unlocks is in [Providers and keys](runtime.md#providers-and-keys). Keys go to your space on the server, never stay on the device and are never readable back. Where your administrator provides the AI service, no key is needed, and AI Service says so.

### Vault settings

**Settings → Vault** has the [vault](vault.md)'s size, **Export My Data…**, **Rebuild Index**, files the vault layer couldn't read, assets nothing links to (the app never deletes them on its own), Recently Deleted and **Datasets**; on a Mac also the [folder kept in step](vault.md#the-mac-mirror). What each does is in [Vault](vault.md#settings).

## Cards

The one list of card types. Each has one component, the same on every device; other docs refer here.

| Card | Shows |
| --- | --- |
| **Answer** | The bot's answer: its preamble, its folded steps and its final text, with **Read Aloud** and **Copy** ([Answer steps](#answer-steps)). |
| **Decision** | A question with 2–3 options, one default. Only choosing an option in the app answers it; the task records the chosen option's ID in its tool result, and the answered card shows the accepted choice. It expires like an approval (24 h attended, 30 min unattended), and the run is told the question expired and must not act on it ([Orchestration](orchestration.md)). |
| **Approval** | The exact action, where, and why, with **Allow**, **Deny** (the default) and, in attended runs, **Always Allow This for <connector/tool>** (never for an always-ask call, [Trust](trust.md#always-ask)). Grants are per tool, listed and revocable in **Settings → Advanced → Always Allowed** ([Trust](trust.md#approvals)). |
| **Admin confirm** | An `admin` call a tool makes in an attended run asks here: adding to the persona, editing, enabling, resuming or deleting a routine, a skill proposal, setting or removing an artifact's `refresh`. Other origins are blocked ([Trust](trust.md)). Connectors are never added here, only in Settings ([Changes in Settings](#changes-in-settings)). |
| **Task** | Status, elapsed time, cost, the latest step, and when done the summary and typed result. Opens the worker transcript ([Task lifecycle](orchestration.md#task-lifecycle-on-the-card)). |
| **Routine result** | What a routine found or did, delivered `direct` ([Routines](routines.md#delivery)). |
| **Routine draft / Undo** | A routine you asked for in an attended run is enabled at once, with **Undo**; one created by an unattended run is a draft awaiting your **Enable** ([Routines](routines.md#who-can-create-routines)). |
| **Reminder** | A reminder firing, from a routine that needs no model. |
| **Photos** | How many photos a search found and its words, with **Show Photos** on the device that has them ([Device tools](capabilities.md#device-tools)). |
| **Weather** | The place and its local time, current conditions, then each day's date, temperature range and conditions, with the provider's source link. Only attended weather reads add a card. |
| **Music** | A past playback action and the track details there are (an anonymous result still shows the action). Playback runs in a worker and the card lands in the bot that asked. Only attended Threads get one: denied requests, device errors, mismatched acknowledgements, Board taps and routines show none. The text is plain and searchable. |
| **Suggested for Persona** | A standing rule the bot proposes, with **Add** and **Dismiss** ([Memory](memory.md)). |
| **Budget / stuck notices** | A budget nearly or fully used, with **Ask for More…**, a personal limit reached, a routine paused by its monthly cap, or a task that became `blocked` with its reason, with the options to go on ([Runtime](runtime.md#cost-controls)). |
| **Handoff items** | A request from or an answer to another of your bots, collapsed to its label; expanding shows plain text with no links or action buttons. An item from a room also opens that room ([Bots](bots.md)). |
| **Vault conflict** | A file changed on disk underneath an app write or a Settings edit: names the file and its conflict copy, which you compare and merge in any editor; **Show in Finder** on the Mac reveals both. Nothing was overwritten ([Vault](vault.md#the-vault-layer)). |
| **Welcome** | What came with the [invitation](invitations.md#joining), and what is waiting (paused routines to resume, MCP servers to review). |
| **Vault secret** | A file adopted from outside the app matches a credential pattern: it is indexed by name only and withheld from the model until you remove the secret ([Trust](trust.md#secrets)). |

## Library

The Library keeps nothing of its own but the stars: its photos and files are the bot's [assets](vault.md#layout) in the vault, and its links are read from the Thread each time ([DESIGN](../DESIGN.md#the-library)).

- **Links** are the `http` and `https` addresses in your messages and the bot's answers, written alone or as Markdown links, found in the full-text index of the Thread's originals ([Memory](memory.md#context-assembly)), so ones from before a compaction are there too. Each address is there once, by its last mention, with the latest words it was linked with that say more than the address or a footnote's number. What another bot asked is left out, and so are addresses in code, ones that carry a password, and ones that hold something that looks like a key. The latest 500 show.
- **Media** are the photos in the bot's `assets/` folder and **Files** everything else there, by the name and date in each one's sidecar, else the file's own. The latest 500 show. A photo's small picture is made in the space when a device first draws its row, away from the agent's thread, and kept in that device's [cache](devices.md#the-cache).
- **Stars** are kept in the runtime store, per bot, by what they are on: a photo's or a file's ID, or a link's address. Removing the bot removes them.
- Reading the Library calls no model and loads nothing from the web.

## Tasks screen

Tasks are grouped by who can move them forward:

- **Waiting on You**: tasks in `needs_decision`, and approvals asked by workers.
- **Blocked**: a worker waiting on a dependency, or a stuck task with its reason.
- **Running**.
- **Done**: `done`, `failed` and `stopped`.

The list holds running work and open decisions alongside the 50 most recently updated tasks; an older Thread card loads its task by ID. **Details** shows the full result; **Review in Thread** goes back to the conversation; the Tasks screen never answers an approval itself. A worker transcript loads its newest 30 records first and pages back. System messages are left out, and an entry longer than 8,192 UTF-16 code units is shortened and marked so. The newest pages of the last five opened transcripts stay in memory until the bot changes or the app closes.

## Entry points

Every entry point sends to the space with a **request ID**, or waits in the queue. The space admits the input with an **origin** (`app.input` entries), and the transcript shows its **source** (the values are listed with the [client protocol](server.md#client-protocol)):

| Entry | iPhone, iPad | Mac |
| --- | --- | --- |
| Composer | Text, [attachments](#attachments), paste; `@` to reference an artifact; [citations](#citing-an-answer); steer a run | same, plus files dropped on the window |
| Quick Ask | — | From the menu bar or ⌥⌘J; goes to the bot selected in the main window |
| Shortcuts | **Save a Question in Divergent**: a draft in the inbox, reviewed in the app | — |
| Widgets | Status and Board widgets, Live Activity (iPhone): read-only; a single pending approval opens its review ([Widgets](#widgets)) | — |
| Share | Share extension (text, links, documents, photos): a draft in the inbox, reviewed in the app ([Inbox and Share](#inbox-and-share)) | — |
| Notifications | Reply and review links ([Notifications](#notifications)) | same |
| Artifacts | A tap on an artifact's `ask` action ([Artifacts](artifacts.md#actions)); `divergent://artifact/<id>` deep links open its page | same |
| Voice | Dictation; Talk on iPhone ([Voice](#voice)) | Dictation |

Voice mode, widgets and Spotlight (iPhone and iPad) belong to the [primary bot](bots.md#the-primary-bot). **Later**: Android adds the assistant role, Quick Settings, and its share target.

### Inbox and Share

The extensions reach neither the space nor a key to it: they write a local draft, and nothing is sent until you review it in the app. Saving a draft needs no key and calls no model.

- A private App Group holds at most 20 pending drafts. The Thread offers them oldest first. The app shows the attachment before sending and gives the message a stable request ID.
- Shared links and third-party text always travel inside an untrusted attachment ([Trust](trust.md#untrusted-content)). Only a note you type goes into the message field.
- A shared photo with a caption, or a web link, offers a choice of what to attach. The extension opens with the keyboard hidden so the preview stays visible. A long web description is shortened to leave room for the full URL. Several URLs, an address over 32 KiB and an empty text file are refused before saving; several photos need separate shares.
- A shared PDF has its text extracted on the device. **Review Pages** expands long text and toggles each page; the draft keeps the chosen pages in document order with their original numbers. Save is unavailable for an empty selection or more than 32 KiB of text. Pages with no text layer need the composer, which can recognise them.
- A shared text or Shortcuts draft can also be copied into a new note without sending it; the draft and any unsaved note both stay. The note can ask for a title and tag suggestion ([`local` tier](platforms.md#the-local-model-tier)).

### Attachments

A message carries up to four photos and documents, with or without words of its own. They travel to the space ahead of it, in parts ([Client protocol](server.md#client-protocol)).

Every attachment is reviewed per message, the same on iPhone, iPad and Mac, and its contents are untrusted: the agent fences text and filenames and the run counts as using untrusted data ([Trust](trust.md#untrusted-content)). Only the filename shows in the Thread; the contents are model input.

- **Text**: one UTF-8 text file up to 32 KiB.
- **Images**: when the conversation model takes image input, JPEG and PNG photos (picked, pasted or dropped; other formats become JPEG) up to 1 MiB after resizing, the longest side at most 1,536 pixels. Resizing drops the photo's metadata, such as where it was taken. The composer previews the photo, and the agent sends it as a separate vision block.
- **PDF**: read on the device, up to 8 MiB, 100 pages and 512 KiB of extracted text; on-device text recognition tries the first ten pages that have no text layer. You can deselect pages and preview the exact attachment before sending. The first pages that fit are chosen to begin with. The agent receives the filename and the chosen pages' text, never a file path. On Apple's devices, whose system reads the PDF; Android's app offers no PDFs (**Later**).
- **Office documents** (DOCX, XLSX, PPTX), in the composer and the Share extension: DOCX body text, XLSX cell addresses and stored values, PPTX slide text, read in memory on the device. Embedded files, external relationships, comments, speaker notes and explicitly hidden sheets, rows, columns and slides are skipped; formulas are never evaluated and number formats never applied, so a stored result can be stale or missing. Limits: 8 MiB per file, 2,048 ZIP entries, 4 MiB per XML part, 12 MiB of XML read, 512 KiB of extracted text. The review offers up to 100 parts; sections over 24 KiB split at a line or UTF-8 boundary.
- Every attachment ends at the 32 KiB untrusted-text limit, counted after labels and separators. Original binaries, form fields and page layout are never sent; legacy DOC, XLS and PPT, encrypted and macro-enabled files are refused.
- **On the Mac**, a file dropped on the window is checked for type and size; symbolic links are refused and only regular files open. Clipboard and deep-link URLs cannot trigger it.
- **Saved as assets.** When the message is sent, each attachment is saved in the bot's vault folder under `assets/<year>/<month>/` in its original format, with a sidecar beside it (`<file>.md`: its ID, caption, source, capture metadata and extracted text), so search reads the sidecar and never the media ([Vault](vault.md#layout)). A photo is saved as it was sent, after resizing. A document that holds something that looks like a key is refused. A PDF is saved whole, its sidecar holding the text of the chosen pages. Its content stays untrusted: a later `vault_read` fences it again.

## Voice

| Mode | How |
| --- | --- |
| **Dictation** | NSH `Speech` (on-device recognition where available) into the composer, on every device. |
| **Read Aloud** | On every answer, on every device: spoken with OpenAI TTS, synthesized through the space and played as a short-lived clip, or in the system voice when there is no OpenAI key or network. Auto-play when the input was spoken. |
| **Talk** (voice mode) | Hands-free conversation with the primary bot, on iPhone only, in one of the two modes below. |

Talk has two modes:

- **Take Turns** (the default): on-device Apple speech recognition listens, and the finalized transcript is submitted to the primary bot's **Thread** like a typed message (`submit`) as `origin: user`, `source: voice`. The answer is spoken with Read Aloud. It needs no OpenAI key, and it stops listening when the app leaves the foreground.
- **Live Conversation** (opt-in in **Settings → Voice**; it needs an OpenAI key): streaming voice through OpenAI Realtime. The space mints a short-lived Realtime session secret in reply to a `voice-session` request on the [client protocol](server.md#client-protocol), so the provider key never enters JavaScript, and the phone streams mono PCM audio **directly** to OpenAI for low latency. The voice model has one tool, `ask_pi`; the app sends the finalized input transcript to the primary bot as a `voice-ask` into its Thread as `origin: user`, `source: voice`, and ignores model-generated arguments to `ask_pi`. The orchestrator does the work, and the voice model speaks the answer. Each spoken line is written into the Thread as it is said; the Thread stores the answer and, if playback completes with different wording, a separate display-only transcript. With **Keep Going When Locked** on (**Settings → Voice**, off at first), it keeps running in the background behind a Live Activity of its own, whether or not [Live Activities](#live-activities) are on for runs and approvals; with it off, the phone ends the conversation when the app goes into the background. The session closes after two minutes of inactivity. On a shared key it needs the administrator to allow it, since the audio doesn't pass through the server: the space reserves the cost of 15 minutes before it mints a secret, mints another as the conversation goes on, and counts the reserved amount unless the provider reports less ([Budgets](administration.md#budgets)). The runtime's `voice` tier applies only to this mode ([Models and tiers](runtime.md#models-and-tiers)).

In both modes the assistant applies its usual approvals. Interrupting an answer cuts off playback and leaves work already submitted in the Thread. Ending Talk stops listening or closes the stream.

## In the background

The bots run on the server, so leaving the app stops nothing: a long answer, a worker and every routine go on, and you are notified. What the app itself does in the background is in [Platforms](platforms.md#background).

## Notifications

- **Permission on iOS** comes from a deliberate tap. Sending a message, or a reminder due within seven days, offers setup in the Thread; only **Turn On** asks iOS. Notifications also tell you after a restart that your bots wait to be unlocked, which the offer says. Dismissing the offer leaves setup available in **Settings → Notifications**. The app checks access when it returns to the foreground and reschedules reminders after a grant. Settings and Routines show how many upcoming alerts iOS has scheduled. If scheduling fails, they offer **Retry Offline Reminders**.
- **Permission on Android** (13 and later) comes the same way: a reminder set while notifications are off says in its card that it shows only in the Thread, with **Turn On**. The system asks once; after a no, **Turn On** and **Settings → Notifications** open the system's settings for the app.
- **From the space**: answers you didn't wait for (or, when a run fails, what happened in plain words, without the provider's message), approvals, decision cards, and routine results, on every device, while none shows the Thread ([Notifications](server.md#notifications)). A long answer comes as a summary that starts with "Summary · ". The complete text remains in the Thread.
- **Mirrored reminders** on iOS and Android, keyed by reminder ID so a reschedule replaces rather than doubles.
- **Opening** a notification opens its bot's Thread, from the cache at once.
- **Reply** on an answer sends your text to that answer's Thread only, after the device owner authenticates.
- **Approvals** open the review in the app. A notification, Lock Screen or widget link never Allows or Denies by itself. The app shows the exact action, checks the bot and the pending call again, and then: **Allow** re-authenticates (Face ID, Touch ID or the passcode; a fingerprint, face or the screen lock on Android); **Deny** needs no authentication; cancelling authentication leaves the request pending.
- **Decisions** alert with the question. Tapping opens the Thread to review the options; only choosing an option in the app answers it.
- **Priority**: approvals and reminders use time-sensitive delivery on iOS and high-importance channels on Android. Answers and decision questions use normal priority. On Android each kind has a channel of its own in the system's settings: Answers and Questions, Approvals, Reminders, Routine Results and Connected. Informational routine results arrive quietly (passive on iOS, a silent channel on Android). A preamble, narration and thinking are never sent.
- **Read**: no notification while the Thread is on screen. An answer, decision, reminder or routine result in the Thread is marked read once it has been in the foreground viewport for 650 ms; leaving the Thread or scrolling it away cancels the timer. A read on any device retires that item's notification on all of them (on a phone or tablet, opening a bot's Thread retires all of that bot's) and nothing else: it never answers an approval or a decision. Answering or expiring a decision also retires its alert. Each Thread keeps up to 96 outstanding and 96 recently read notification IDs.

### Live Activities

Opt-in, on iPhone. Two settings start one: **Settings → Home Screen and Search → Live Activities** for a run or an approval, and **Keep Going When Locked** in **Settings → Voice** for a Live Conversation. Neither changes the other. The phone starts it while in the foreground and updates it while the app runs; updating it by push is **Later**. It carries a phase, counts, a start time for its timer and, for exactly one pending request, a review link bound to the bot and that approval. No action text, titles or messages go to ActivityKit. It ends on idle or opt-out, and may show as stale after five minutes without an update. Talk keeps background audio only in a Live Conversation with Keep Going When Locked on.

### Widgets

On iPhone and iPad, for the primary bot. Widgets are read-only: a tap opens the app, and a single pending approval opens its review.

- **Status**: counts of running tasks and pending approvals, with an opaque link to the approval when there is exactly one.
- **Board**: one artifact chosen in **Settings → Home Screen and Search**. It shows the artifact's `widget` view when it has one (from the widget vocabulary: Stack, Row, List, Text, Badge, Metric, Progress; [Artifacts](artifacts.md#where-artifacts-appear)); otherwise a fixed projection of the title, summary, up to three detail lines and optional progress. The space also derives the next local day's projection, so the widget turns over at midnight while the app is suspended. Only the chosen artifact reaches the App Group; clearing the choice removes it.
- The widget gallery shows sample content; the Board widget stays empty until an artifact is chosen.
- Widgets draw from the last the app received; notifications that arrive refresh the counts. A clock warns when task counts are older than 15 minutes or Board data older than six hours.

## Native touches

- **Generated native UI** (the typed view vocabulary that [artifact](artifacts.md) views extend): in-app cards and artifacts render with NSH on every device. iOS widgets, Lock Screen accessories, and Live Activities render it in SwiftUI from view models the app writes to the App Group. Android widgets render it with `RemoteViews` (Later) ([Platforms](platforms.md#generated-ui)).
- On iPhone and iPad, Spotlight indexes the titles of pages you add, for the primary bot; the iPhone shows the Live Activity in the Dynamic Island. Later, Android adds the assistant role and Quick Settings.

## On the Mac

The Mac app is a client like every other, also on the Mac that is the server, and adds:

- **A window** with a sidebar (the [list of bots](../DESIGN.md#the-list-of-bots), then the shown bot's Search, Board, Tasks, Routines, Notes, Library and up to eight pinned pages, and Settings) and a separate Settings window. Approvals there need Touch ID or the account password. Closing the window leaves the app running, so the Mac's tools stay available to your bots; **Open Divergent** or the Dock brings it back. All windows share one connection to the space and one attendance flag, and each keeps its own view state.
- **The message rail**: ticks beside the Thread, one per message of yours, that preview it and jump to it, with ⌥⌘↑ and ⌥⌘↓ for the keyboard ([DESIGN](../DESIGN.md#message-rail)).
- **The menu bar item**: the app's [mark](../DESIGN.md#visual-language) with the number of running tasks beside it. Its menu shows whether the space is connected, running tasks, pending approvals and today's cost, and opens the [primary bot's](bots.md#the-primary-bot) Board, Tasks and Routines, Settings and Quick Ask. The Dock icon's menu has Quick Ask, the Board, Tasks and Routines, and any approvals waiting on you.
- **Quick Ask**: its own window, which asks the [primary bot](bots.md#the-primary-bot) whichever bot the main window shows, with a draft of its own. Its global shortcut, ⌥⌘J, is optional and registers only when you turn it on.
- **Mac Status and Activity**: a local activity log (status changes and counts only, no message text or error details; it clears when the bot changes), then this Mac's connector permissions: Calendar, Reminders, Full Disk Access, Automation.
- **Keep Running**, the local shell, SSH, local MCP programs, the Mac services and the vault folder ([The Mac app](server.md#the-mac-app)).
- **Set Up a Server on This Mac**, and the server's state in the menu for its administrator ([On a Mac](server.md#on-a-mac)).

## iPad

The iPad serves the same device tools as the iPhone (Health, photos and alarms included). A compact window uses the iPhone layout. A window of at least 760 × 540 points in the regular horizontal size class uses the sidebar, with the places and pinned Board pages. The device is called This iPad whatever the window size. The navigation stack keeps the conversation and draft mounted as the window changes size. The keyboard reduces the available height so the top of a short Thread remains visible. Settings and connection editors keep the controls in a centered column.

## Later

- Talk on the Mac and iPad.
- A wider layout for Android tablets.
- Apple Watch and Wear OS: complications/tiles and voice for reminders and approvals.
