# Artifacts

Things the bot makes for you to look at and touch: a habit tracker, a grocery list, a workout log, a homelab dashboard, a trip timeline, a comparison table. One primitive covers them all, so a new use case is a new artifact, not a new feature.

## What an artifact is

An artifact is **durable state with a view**. It outlives the turn that made it, and both you (tapping) and the bot (talking, routines) change it over weeks. That gives it five needs:

1. The bot reads and changes it cheaply, without regenerating it.
2. Code can see it: a zero-model routine check ("any habit not done at 21:00?") queries it.
3. It shows up in many places: inline in the Thread, on the Board, full screen, in a widget, a notification, read aloud.
4. Most taps are mechanics, not judgment. Ticking a box costs no model call, and without a connection it [waits in the queue](devices.md#the-queue).
5. The bot can point at it in chat at any time ([References](#referencing-artifacts-in-chat)).

An HTML page fails most of these: state, logic, and presentation are one opaque blob, every update rewrites it, widgets can't render it, and a Thread full of web views is a memory problem. So the source of truth is **structured**, and HTML is an escape hatch ([HTML pages](#html-pages)). The conversion only goes one way: a structured artifact compiles to NSH, SwiftUI, text for voice, or static HTML for sharing; HTML compiles to nothing.

## The shape: model, update, view

An artifact is a tiny Elm app. The bot writes the **model** (a schema and data), the **update** (pure JS actions), and the **view** (a declarative tree). Code stores, validates, runs, and renders it.

```ts
type Artifact = {
  id: string;                 // "a_7"
  botId: string;
  title: string; icon?: string;
  status: "active" | "archived";
  pin?: { order: number; size: "small" | "medium" | "large" };   // on the Board
  schema: JSONSchema;         // the shape of `data`; every write is validated, whoever writes
  data: JsonValue;            // owned state
  logic?: string;             // pure JS module: derive, actions, migrate
  views: {
    card: ViewNode;           // required: the Thread embed and the Board tile
    page?: ViewNode;          // full screen; defaults to `card`
    widget?: ViewNode;        // Home and Lock Screen (a subset of the vocabulary)
    components?: Record<string, ViewNode>;  // named pieces the views draw with { "Use": "Name" }
  };
  html?: string;              // escape hatch: replaces `page` only
  refresh?: Refresh;          // keeps a view over a connector current
  tainted?: boolean;          // written by a web-tainted run (trust.md#web-taint)
  rev: number;
  createdBy: { origin: Origin; runId: string };
};
```

Each artifact is a Durable document (`app.artifact:<id>`) in the space's runtime store, not a [vault](vault.md#knowledge-and-runtime-state) file, so every change is one atomic commit with the run or tap that made it, and backups include it. Only the artifact as it is now is kept: there are no earlier versions and no undo ([decision 5](#decisions)). `rev` counts its changes, so the app knows when to draw it again.

Limits: data 1 MiB, logic 64 KiB, each view 32 KiB, `html` 128,000 UTF-8 bytes.

### Logic: pure JS

```js
// a habit tracker's logic
export function derive(d, { today }) {
  const habits = d.habits.map((h) => ({
    ...h,
    doneToday: d.log.some((l) => l.habit === h.id && l.date === today),
    streak: std.streak(d.log.filter((l) => l.habit === h.id).map((l) => l.date), today),
    last7: std.dates.lastDays(7, today).map((day) => d.log.some((l) => l.habit === h.id && l.date === day)),
  }));
  const done = habits.filter((h) => h.doneToday).length;
  return { habits, summary: `${done}/${habits.length} habits done today` };
}

export const actions = {
  toggle: (d, { habit }, { today }) => ({
    ...d,
    log: std.toggle(d.log, (l) => l.habit === habit && l.date === today, { habit, date: today }),
  }),
  add: (d, { name }) => ({ ...d, habits: [...d.habits, { id: std.id(), name }] }),
};

export function migrate(d, fromRev) { return d; }   // optional: when the schema changes
```

- **`derive(data, ctx)`** returns the **view model**: everything views bind to, already computed and formatted (`std.fmt` for dates and numbers in your locale, with English for a locale it doesn't know). It must include a one-line `summary`, which feeds context, link chips, and read aloud.
- **`actions`** are reducers: `(data, args, ctx) → data`. Every writer goes through them: your tap, the bot (`artifact_act`), a routine. There is one code path for each change.
- **`migrate`** runs when `artifact_update` changes the schema.
- **`ctx`** is `{ now, today, tz, locale }`. `Date.now()` and `new Date()` return `ctx.now` and `Math.random` is seeded per call, so a derive is deterministic, testable, and can be run for a future time (widget timelines).
- **`std`** is a small injected library: `dates` (`today`, `addDays`, `lastDays`, `week`), `streak`, `groupBy`, `sum`, `upsert`, `remove`, `toggle`, `id`, `fmt`. Blueprints lean on it so the logic stays a few lines.

Logic runs **only in `divergent-host`**, in the codemode sandbox (a fresh native QuickJS runtime per call, with no `tools`, no network, 50 ms, and 16 MiB). Renderers never evaluate anything: NSH, SwiftUI widgets, and Android `RemoteViews` bind paths in a plain JSON view model. An artifact without logic is fine (a static table or a document): its view model is its data, and `artifact_update({ data })` replaces it whole.

### Views: a declarative vocabulary

Views extend `PiUI`'s typed vocabulary ([Platforms](platforms.md#generated-ui)). There are 36 nodes:

| Group | Nodes |
| --- | --- |
| Layout | `Stack`, `Row`, `Grid`, `Section`, `Divider`, `Card` (a panel with title, detail, icon), `Columns` (side by side where each gets its `min` width, else stacked), `Tabs` (2–6 views, one at a time), `Disclosure` (opens and closes in place) |
| Content | `Text` (title, body, caption, mono), `Markdown`, `Image` (an attachment of the artifact; never a remote image), `Icon`, `Badge`, `Avatar` (a picture carried in the artifact, else initials), `KeyValue` (a label with its value trailing) |
| Data | `List` (`each`, `row`, `empty`, `columns` for tiles), `Table` (columns; a title sorts on screen), `Metric` (value, label, delta), `Progress` (bar, ring, gauge), `Chart` (line, bar, area, dots, heatmap, calendar, pie; line, area and bar take up to four `series`), `Timeline`, `Map` (pins), `Lanes` (a kanban) |
| Input | `Check`, `Toggle`, `Button`, `Stepper`, `TextField`, `Picker`, `Slider`, `Menu` (the system menu behind a button), `Form` (fields sent together) |
| Screen state | `Search` and `Choice` (a segmented control): what they hold is `$ui.<name>`, on screen only |
| Composition | `Use` (a component of `views.components`) |

```json
{ "List": { "each": "$.habits", "empty": "No habits yet", "row": { "Row": [
  { "Check": { "value": "$.doneToday", "action": { "run": "toggle", "args": { "habit": "$.id" } } } },
  { "Text": "$.name" },
  { "Chart": { "kind": "dots", "values": "$.last7" } },
  { "Badge": { "text": "{$.streak}🔥", "when": "$.streak" } } ] } } }
```

- **Bindings are paths, not expressions.** `$.x` reads the current scope (the view model, or the row inside a `List`), `$root.x` reads the top, and `{$.x}` interpolates into text. `when` / `unless` take a path's truthiness. Anything smarter belongs in `derive`.
- **A hidden node takes no space.** A row or grid cell hidden by `when` / `unless` reserves none, a list shows its `empty` text once its last visible row is hidden, and a static export skips hidden rows.
- Styling comes from the app's theme ([DESIGN](../DESIGN.md)): nodes take semantic variants (`tone: "success"`, `size: "lg"`), never colors or pixels. Artifacts look like the rest of the app in light, dark, and every Dynamic Type size.
- Views are validated against the vocabulary's schema on every `artifact_create` and `artifact_update`, together with a dry run of `derive` against the data. The first error goes back to the model by path, as with `result_schema`.
- **Each node is drawn by the app's `ui` layer, over NSH's Elements** (`nsh/base`): `Tabs` over `Tabs` and `Tab`, `Disclosure` over `Collapsible`, inputs over `Checkbox`, `Select`, `Slider` and `Switch`, charts over `Plot`. A node is a thin binding; the keyboard, screen reader roles and motion come from the element.
- **What a `Tabs` or `Disclosure` shows is the screen's.** The chosen tab and whether a disclosure is open live in the app's memory, by artifact and control, like a TextField's draft: a new revision keeps them, nothing sends or saves them, and logic never sees them. Anything that should change data is an action.

#### Screen state: search, filters, views

A page can narrow and switch what it shows without touching data:

```json
{ "Stack": [
  { "Search": { "name": "q", "placeholder": "Find a task" } },
  { "Choice": { "name": "status", "options": [{ "label": "All", "value": "" }, { "label": "Open", "value": "open" }] } },
  { "List": { "each": "$.items", "row": { "Use": "Task" },
              "filter": { "text": "$ui.q", "fields": ["$.title", "$.note"], "field": "$.status", "equals": "$ui.status" } } },
  { "Text": { "text": "Nothing is open", "when": { "$ui.status": "open" } } } ] }
```

- `Search` and `Choice` set `$ui.<name>`; any binding can read it. Every `$ui.x` a view reads must be set by one of them (checked when saved), and widgets have none.
- `filter` on `List`, `Table`, `Timeline` and `Lanes` (its cards; every lane stays, to drop a card in): `text` in any of `fields` (any case), and `field` equal to `equals`. An empty value matches everything, so a Choice's "All" is `""`.
- `when` and `unless` take a path or one equality, `{"$ui.view": "board"}`, so a Choice can switch between a list and a board.
- **Screen state never leaves the screen.** It is kept by artifact and view, as a chosen tab is, so a new revision keeps it; it is never sent, saved or seen by logic, and `derive` stays deterministic. The host evaluates it at its defaults (each Search empty, each Choice at its `value` or first option) for a shared snapshot and a static copy, and treats a condition on `$ui` as met when it resolves a tap, so a control on screen is never refused.

#### Tables and charts

- **`Table`** is the app's `DataGrid` over `nsh/base`'s `DataTable`: as tall as its rows up to ten, then it scrolls in place, and sideways when its columns need it. Each title is a button ("Sort by Cost") that sorts the rows on screen, numbers by size, ascending then descending; the order stays by artifact and control like a chosen tab, and the data keeps its own.
- **Several series** (`"series": [{"label": "Web", "values": "$.web"}, …]`, up to four) share one axis, lines and areas over each other and bars side by side in each band, with a legend naming each and its latest value. There is never a second axis: two measures of different scale are two charts.
- **A pie** (`kind: "pie"`, `values` and `labels`) is a donut of at most five slices; the rest fold into one Other. Its legend gives each slice's value and share.
- **Colors follow order, never meaning.** Series and slices take the theme's `chart-1` … `chart-5` in order (validated for color vision on the light and dark cards); Other is the muted text color; status tones stay for status. Legends, values and labels keep the text colors, and every chart's accessibility label reads its numbers.
- **`Progress`** draws a bar, a ring with the percentage inside, or a gauge (half a ring), in its `tone`.
- **`Map`** places numbered pins on the device, with no map tiles from the network; each pin links to Maps. A `heatmap` or `calendar` chart is a grid of squares.

#### Kanban, menus and forms

```json
{ "Lanes": { "each": "$.columns", "title": "$.title", "detail": "{$.count}", "cards": "$.cards", "card": { "Use": "Task" },
  "move": { "run": "move", "args": { "id": "$.id" } },
  "menu": [{ "label": "Delete", "action": { "run": "remove", "args": { "id": "$.id" } }, "destructive": true }] } }
```

- **`Lanes`** draws lanes side by side in a sideways scroll. `title`, `detail`, `cards` and `empty` read the lane; `card`, `move` and `menu` read the card. Every lane and card has an `id`, checked against the view model.
- A card moves by its handle (dragged, or its arrow keys and screen reader actions) or from its menu (Move To each other lane, Move Up, Move Down, then the view's `menu` items). Each runs `move` with the card's args plus `to` (the lane's `id`) and `index` (its place in that lane), and the app draws the card where it lands at once, until the new revision arrives, and scrolls its lane into view when it is out of sight. `move` is a `run` action.
- **`Menu`** puts 1–12 items behind a button (`run`, `ask` or `open`; `destructive` and `when` per item). Lane menus take the same items.
- **`Form`** sends 1–8 fields (`text`, `longtext`, `number`, `choice`, `toggle`, `date`) with its `run` or `ask` action, each under its `name`, after the action's own bound args. Typed values are sent as typed: text that looks like a path is never read from the view model. What is typed stays on screen by artifact and control until it is sent. A `date` field opens the calendar (`DatePicker`: a popover on the desktops, a sheet on phones) and sends an ISO date, `"2026-12-20"`.
- Tool actions stay on `Button`, `Timeline` and a reminder's `Check`: menus, forms and moves can't call tools. Buttons on a kanban card can, at the path `page.Lanes:<lane>.card:<card>…`.

#### Components

A view that repeats a piece (a dashboard tile, a kanban card) names it once in `views.components` and draws it with `{ "Use": "Tile" }`:

```json
{
  "components": { "Tile": { "Card": { "title": "$.label", "children": [{ "Metric": { "value": "$.value", "delta": "$.change" } }] } } },
  "card": { "List": { "each": "$.preview", "columns": 2, "row": { "Use": "Tile" } } },
  "page": { "List": { "each": "$.metrics", "columns": 3, "row": { "Use": "Tile" } } }
}
```

- A component draws in the scope where it is used: the row inside a `List`, else the view model. It takes no parameters; a `Use` may carry `when` and `unless`.
- Names start with a capital letter and never shadow a node. At most 32 components; they may `Use` each other up to six deep, never in a cycle.
- **The host expands every `Use` before anything renders.** The app, tap resolution, widgets, sharing and static export see plain trees, so a component adds nothing to any renderer. Validation checks each component as written, then the expanded views against the view model; an expanded view may reach 128 KiB.
- Widgets take no `Use`: their vocabulary is the small set in [Where artifacts appear](#where-artifacts-appear).

### Actions

| Kind | Example | What happens |
| --- | --- | --- |
| `{ run, args }` | Tick a habit, check off an item | The logic's action, locally and at once, with no model |
| `{ ask, args }` | "Suggest a substitute", "Reschedule" | A message to the Thread: `origin: user` (you tapped), `source: artifact`, with the label you saw as its text and the args as fenced data |
| `{ tool, args }` | `maps_open`, `music_play`, `reminders_complete`, a configured MCP tool | A tool call through the `beforeTool` gate, as an attended `user` call |
| `{ open }` | Open the page, or another artifact | Navigation, no state change |

A tap goes UI → `divergent` protocol `act { artifactId, action, args, requestId }` → the agent: run the action, validate the result against the schema, commit, run `derive`, and send the new view model to the UI, which updates the page and widgets. The request ID makes a double tap or a retry a no-op. A failing action commits nothing, and the control springs back with a short message. A failing `derive` keeps showing the last good view model with a **Fix** button (an `ask` that carries the error).

## Owned data and views over connectors

**An artifact owns data only when no connector does.** Habits, logs, scores, packing lists, and research tables have no home elsewhere, so the artifact is their home. Todos, events, health samples, and homelab status already live somewhere ([Routines](routines.md#reminders-and-todos): we don't build a todo database). An artifact over them is a **view**: its data is a cache that `refresh` fills, and its actions are `tool` actions against the source, which stays the truth. Tables you keep yourself can also live in a vault [dataset](vault.md#datasets); a page that is a view over a dataset is **Later**.

```ts
type Refresh = {
  script: string;                  // codemode JS: read-class tools only, returns the new data
  on: ("open" | "every")[];        // "open": when you open it, at most once a minute
  every?: string;                  // "30m": a routine keeps it current
};
```

Saving or removing a refresh definition is an `admin` call (a confirm card in an attended run, blocked otherwise). Only the host runs the saved read-only script. When you open the current page in the app, it can check once per minute, including after a restart. Opening a deep link never triggers a read. Reopening after a failed check during that minute still shows the saved-data warning.

The script returns arguments for the logic’s `refresh` action. If there is no such action, it returns the entire new data object. A null result leaves the page unchanged. Successful updates must match the schema and starting revision. Their contents are treated as untrusted. An unreachable device or a failed check leaves the previous data intact.

An `every` interval creates one managed routine with `action: { kind: "artifact", id, managed: true }` ([Routines](routines.md#the-routine-record)). Each run executes the artifact's `refresh.script`, then its `refresh` action (or replaces the data), without a model call. You can test or pause it in Routines. Archiving pauses it, and unarchiving leaves it paused until you resume it. Removing the interval or deleting the artifact removes its managed routine.

## Referencing artifacts in chat

The bot can point at any artifact in any answer, at any time, and you can point at one in a message. A reference is **markdown with an `artifact:` URL**, so it costs no tool call and sits wherever the sentence needs it:

| Written | Shows | Use |
| --- | --- | --- |
| `[Habits](artifact:a_7)` | A **link chip**: icon, title, and the live summary. Tap opens the artifact's page. | Mentioning it: "Logged. [Habits](artifact:a_7)" |
| `![Habits](artifact:a_7)` on its own line | The live, interactive **`card` view**, embedded in the answer; for an [HTML page](#html-pages), its picture | Showing it: "Here's your week:" + the tracker |

How code backs this up:

- **Every reference is checked when the answer is committed.** An unknown ID (a hallucination) is rewritten to its plain label, so a broken link never ships. An archived artifact renders as a greyed chip that opens a read-only page with Restore.
- **The bot always knows what exists.** The stable prompt prefix has an `ARTIFACTS` index, one line per active artifact (`a_7 · Habits · tracker`). It changes only on create, rename, or archive, so it costs one cache miss then. The turn note carries the summaries of pinned artifacts that changed since the last request (after a restart, the comparison starts again from their current state), and of any artifact your message references ([Memory](memory.md#context-assembly)). The full data is a codemode read away: `artifacts.get(id)`, `artifacts.find(text)`.
- **A run that creates an artifact always links it.** If the final answer references none of the artifacts the run created, code appends a link chip. An artifact a worker makes for a task your request delegated waits in the index until the Thread's next final answer links it, whether that answer awaited the task or came with its report. Updates are linked or embedded at the bot's judgment, so routine-fed changes don't fill the Thread.
- **Embeds are live.** An embed shows the artifact as it is now, wherever it is in the Thread, and can be tapped. The view layer splits an answer into text blocks and embed blocks, and caches the view model per artifact revision and day (logic that reads the time or a random number runs again for each view), so ten embeds of one tracker cost one `derive`. Only on-screen rows render.
- **Everywhere text goes.** References work in answers (preamble and text alike) and routine-result cards (their text is markdown too). Read aloud speaks the label and summary ("Habits: one of three done today"). A notification shows the label, and tapping it opens the first referenced artifact.
- **You reference them too.** Typing `@` in the composer opens a picker (pinned first, then recent) and inserts a chip. An artifact page's **Ask About This** opens the Thread with that chip in the composer. Your message reaches the bot with the reference intact and its summary in the turn note, so "add oat milk to this" needs no guessing.
- **Deep links** `divergent://artifact/<id>` open the page from widgets, notifications and the share sheet. For Spotlight the packaged iPhone and iPad app uses `divergent://spotlight/<digest>` so a stale search result can be refused after the title or assistant changes.

## Where artifacts appear

| Surface | Shows |
| --- | --- |
| **Thread** | Link chips and live embeds inside answers ([above](#referencing-artifacts-in-chat)) |
| **Board** | A place, like Tasks and Routines (on the bot's page on phones, in the sidebar on the Mac and a wide iPad): pinned artifacts as a grid of tiles at their size, in your order, then the pages that aren't pinned and the archived ones ([The Board](../DESIGN.md#the-board)). Small and medium tiles show the `card` view; a large tile shows the `page` view when there is one, else the card (an `html` page never shows on the Board). A tile's menu (a held finger, a right click) and **Edit** resize, move and unpin it. The sidebar of the Mac and a wide iPad lists up to eight pinned pages by name. The Board tells loading, a confirmed empty Board, and a space that can't be reached apart. |
| **Page** | The `page` view (or `html`) full screen, with the [More menu](#the-more-menu). |
| **Widgets** | The artifact you choose in **Settings → Home Screen and Search** on the iPhone or iPad, from the primary bot's artifacts. Its `widget` view if it has one, in a small vocabulary: `Stack`, `Row`, `List`, `Text`, `Badge`, `Metric`, `Progress`. Otherwise a fixed projection: the title, the summary, up to three detail lines, and optional progress. Rendered natively: SwiftUI in WidgetKit and on the Lock Screen (`RemoteViews` on Android, **Later**). The space computes a timeline (`derive` at now and at the next local midnight, and again after every commit); only the chosen artifact's current and next projections go into the App Group, with the time of the last update, so WidgetKit can show the next day's at midnight while the app is suspended. After one rollover without the app running, the widget waits for another update, and it warns when its data is more than six hours old. Widgets are read-only: a tap opens the page. |
| **Voice** | Voice mode and Read aloud speak the summary |

The Board is a place beside the Thread, not a peer of it: home-screen widgets give the glance outside the app, and inside it you reach artifacts mostly through the conversation ([Decisions](#decisions)).

### The More menu

This is the one list of what an artifact page's **More** menu offers; other docs refer here. **Pin** / **Unpin**, which puts it on the Board or takes it off, is a button of its own beside it; an archived page has none.

| Item | Does |
| --- | --- |
| **Ask About This** | Opens the Thread with the artifact's chip in the composer |
| **Show Card** / **Show Page** | Switches between an [HTML page](#html-pages) and the artifact's native card (shown only on an artifact with one) |
| **Trust Content** | Clears the [taint](#trust) mark (shown only on a tainted artifact) |
| **Save as Template** | Saves a native page as a skill template ([Blueprints](#blueprints)) |
| **Share with Bots…** | Publishes a read-only projection to a room of your bots ([Shared Board](#shared-board)) |
| **Share HTML Copy…** (iPhone, iPad) / **Save HTML Copy…** (Mac) | A static HTML copy of the current page. It draws the bound fields of the native view with size limits and escapes all text; scripts, remote content, hidden fields, action arguments and raw state are left out, and an `html` page is copied as its native card. iOS hands a protected temporary file to the share sheet and deletes it when the sheet closes; the Mac uses a Save panel. |
| **Add to Spotlight** / **Remove from Spotlight** (iPhone, iPad) | Offers only the title and an opaque link to system Search |
| **Archive** / **Restore** | Archiving is reversible; it also pauses a managed refresh routine |
| **Delete…** | After you confirm, deletes the artifact for good. Only you can delete. |

## Tools

| Tool | Class | Offered to | Does |
| --- | --- | --- | --- |
| `artifact_create({ title, blueprint?, schema?, data?, logic?, views, html?, refresh?, pin? })` | `draft`, or `admin` / `write` (see below) | Orchestrator, workers | Validates, dry-runs `derive`, commits, and returns `{ id }` |
| `artifact_update({ id, title?, schema?, data?, logic?, views?, html?, edits?, refresh? })` | `draft`, or `admin` / `write` (see below) | Orchestrator, workers | Changes the definition, or replaces the data of a logic-less artifact; runs `migrate` on a schema change. `edits` changes parts of an HTML page in place ([HTML pages](#html-pages)) |
| `artifacts_get({ id, html? })` | `read` | Workers; the orchestrator in codemode | Data, summary and action names, or with `html` the source of the HTML page. A tainted artifact arrives fenced and taints the run. |
| `artifact_act({ id, action, args })` | `draft` | Orchestrator, workers | Runs a named action, exactly as a tap does |
| `artifact_pin` / `artifact_archive` | `draft` | Orchestrator | Board placement; archiving is reversible. Only you delete for good, from the page. |
| `artifacts.list()`, `.get(id)`, `.find(text)` | `read` | Codemode on every role | Data, view model, and summary. Printed output caps apply. |

Artifact tools are `draft` class: their effects stay inside the artifact, so they are allowed from every origin ([Trust](trust.md#policy-matrix)). Two exceptions: a call that sets or removes `refresh` is `admin` (a confirm card in attended runs, blocked otherwise), and a call whose views add `write`-class `tool` actions is `write` and [always asks](trust.md#always-ask).

**Who builds them.** The orchestrator creates artifacts from a blueprint and runs actions itself: both are cheap and local. A bespoke artifact (new logic, a tricky view, or HTML) is delegated to a `worker`, so the validate-and-fix loop stays out of the Thread. Workers get the view vocabulary in their `ARTIFACTS` prompt section. Artifacts live in the runtime store with the Thread. Routines change artifacts only through actions, never definitions.

## Blueprints

The six built-in blueprints and a bot’s saved templates are available to `artifact_create` through the `blueprint` argument.

| Blueprint | For |
| --- | --- |
| `checklist` | Groceries, packing, any list with done items |
| `tracker` | Habits, streaks, daily yes/no |
| `log` | Entries with a number and a chart: weight, spending, workouts, sleep |
| `board` | A kanban: lanes of cards dragged between them, projects, job applications |
| `dashboard` | Metric tiles over connectors with `refresh`: homelab, finances, home |
| `timeline` | Itineraries, plans, schedules |

Choose **More → Save as Template** on a native Board page, or ask the bot to propose a [skill](capabilities.md#skills) and review the proposal. Saving checks the page ID, title, revision and active status again. The snapshot includes the definition and current data, up to 256 KiB, and is saved in the vault beside its skill as `<name>.template.json` ([Skills](capabilities.md#skills)). It excludes automatic refresh. HTML pages, embedded MCP apps, pages marked as untrusted and snapshots with detected secrets are refused.

**Create Board Page** makes an independent copy. The commit checks the skill version and deduplicates retries. Editing or deleting the skill has no effect on copies already created.

Notes are not artifacts. A note is text the bot remembers and recalls ([Memory](memory.md#layers)). An artifact is state you look at and touch. A long research result stays a note; the comparison table beside it can be an artifact.

## Trust

- **Logic is pure.** It runs with no tools and no network under time and memory budgets. The worst a buggy or injected module can do is corrupt that artifact's data, and the schema bounds that.
- **`tool` actions.** Saving a view that adds or changes a `tool` action whose tool is `write` class is itself a `write` call that [always asks](trust.md#always-ask), once, showing the tool and its argument template ("Complete will mark the reminder done"). After that, a tap is an attended `user` call under the connector's normal policy, so `ask` connectors still ask.
- **External actions on the Board.** Buttons and timeline rows can target the supported device operations (opening Maps, Music playback and controls, creating or completing a reminder, creating a calendar event, setting or cancelling an alarm), opt-in Mac Messages and Shortcuts, and discovered MCP tools. A tap runs as an attended tool task through the ordinary approval gate, with no model turn. A `Check` can complete a reminder only when the bound value is false. The host derives the tool and all inputs from the visible control at the exact revision. The app correlates the approval using the tap request ID. MCP controls always require explicit review, including tools with a read hint ([always ask](trust.md#always-ask)). The live session must match at execution. A successful tap reports completion without importing the server response into the Thread. Use a read-only refresh to retrieve current data.
- **`ask` actions** are tagged `source: artifact`. The label you saw is the message, and values taken from data arrive fenced, so text written into an artifact can't pass as your own instruction.
- **Taint flows through artifacts** as through tool results. A revision written by a web-tainted run marks the artifact `tainted`, and a run that reads a tainted artifact, its data as much as its page, becomes web-tainted. The turn note, which isn't fenced, names a tainted artifact without its summary. The mark clears when an untainted writer replaces the data, or when you tap **Trust Content** on the page.
- **HTML pages** get no network and no secrets ([below](#html-pages)).

## HTML pages

For the rare bespoke page, or when you ask for a canvas: an interactive explainer, an unusual visualization, a small game. You open it from its card in the Thread or on the Board; it fills the window under the header, and the bot changes it in place as you talk about it.

- `html` (up to 128,000 UTF-8 bytes) replaces the `page` view only. The `card` view stays required, declarative and native, so the Board never shows a page and the Thread never hosts a web view. An empty `html` on `artifact_update` removes the page. A web view on screen loads only when you open the page. The page's source is read when it is opened or pictured: the artifact view sent to the UI only names the revision that last changed it.
- **The picture.** An embed of an artifact with an HTML page shows a picture of the page's top over its title, and a press anywhere opens the page. The device showing the embed draws the page once, off screen, in the same document and sandbox, in a web view that keeps nothing and doesn't pass on what the page asks for. It draws one page at a time, again after each revision and when the app turns light or dark, and keeps the last 24 pictures in memory only. Without a picture (on Android, or when drawing fails) the embed shows the native `card`.
- **Edits.** `edits` is a list of `{ find, replace }`, applied in order. Each `find` must be in the page exactly once, or the whole update is refused with the count, so a small change neither resends the page nor lands in the wrong place.
- **What is refused.** Saving a page that loads a script, style, image or frame from a URL is refused with that URL, since the sandbox would block it.
- **The sandbox.** The page runs in an incognito NSH `WebView` with no `webview` hosts granted. An outer document loads the HTML in a sandboxed frame with an opaque origin, and its content security policy blocks every external resource and form submission, so the page has no network. It has no storage either, and opens no windows or links.
- **The look.** The page gets the app's font and its theme tokens as CSS variables (`--background`, `--foreground`, `--muted`, `--primary`, `--chart-1` …), and they follow light and dark while it is open.
- **Model in, actions out.** `window.nsh.model` holds the JSON view model, and `window.nsh.subscribe(render)` calls `render` with it at once and after every change, so new data reaches an open page without reloading it. A page that doesn't subscribe is loaded again instead. A new definition always loads the page again. The page saves with `window.nsh.postMessage({ action: "add", args: { value: "Tea" } })`; the app checks the action against the artifact's declared actions and runs it at once, without asking, as it does a tap on a native view ([decision 6](#decisions)). Saves run one after another, at most 60 a minute, and an archived page can't save. That is all a page can do: it can't call a tool, message the Thread or reach another artifact, and anything of that kind added later asks. State still lives in `data`.
- **One library** (**Later**). `<script src="divergent-lib://charts.js"></script>` inlines the app's chart helper. No other library or URL scheme request is available.

### MCP Apps

An [MCP App](https://github.com/modelcontextprotocol/ext-apps) page is an HTML page a tool's server supplies, kept as an artifact.

- **Saving.** For a tool call you started whose tool has a UI resource, the host reads the matching `ui://` resource over the configured MCP client: a self-contained `text/html;profile=mcp-app` page, as text or as base64 of UTF-8 HTML, at most 128,000 bytes of HTML either way. Before saving or sharing, it checks the decoded page for configured HTTP credentials, leaves out private metadata, redacts common credential fields, and caps the serialized snapshot data at 256 KiB. The saved artifact is tainted. App-only tools stay out of model discovery. If the UI resource fails, the ordinary tool result still stands.
- **Showing.** The frame receives the tool input and result after the initialization handshake. Edited pages, copies without a verified origin, reopened pages and offline use show the saved result.
- **Live tool calls.** Only on the original, active page at revision one does the host advertise `serverTools` and answer `tools/list` and `tools/call` for that server; saving the connection again ends the binding. It accepts up to 256 app-visible tools and checks arguments (at most 4 KiB) against the input schema, with no coercion or defaults. A page may have eight requests outstanding across tools and messages. Native reviews come one at a time in arrival order, each authenticated on its own, and each unanswered review expires after two minutes on its own; an answered request can finish while you review the next. Duplicate outstanding IDs are ignored, and string and numeric IDs stay distinct. The page receives each reply under its original request ID as filtered text and structured content, at most 256,000 bytes; denials and errors carry no raw server details. A live reply updates only the open page.
- **Messages to the Thread.** After the host advertises `message.text`, a page can propose a text-only `ui/message`, even with no tools: the user role and one text block or up to 32, joined by blank lines, at most 4 KiB together within an 8,192-character envelope. The app shows the complete text and its source and authenticates **Send to Thread**; the host uses the review ticket once and checks the session again, and the page receives only an acknowledgement. The Thread labels the message, treats artifact links in it as plain text, and keeps it out of your own words and the transcript search index ([Trust](trust.md#on-the-server-and-on-devices)).
- **Not supported:** external subresources, arbitrary binary attachments, live server notifications, and non-text messages to the Thread.

Agent-written TSX in a sandboxed NSH VM would be native and expressive (NSH runs JS source in an embedded VM with limits). It waits until the declarative vocabulary proves too small: models write HTML far more fluently than NSH TSX.

## Shared Board

Rooms of your own bots can share Board pages. The selected bot supplies the source page. The host projects visible scalar bindings into a title, summary and up to 64 plain rows with at most 4,500 UTF-16 units of row text. The user reviews the exact projection. The publish request must match the active source revision and a fresh projection. Objects, action arguments, internal identifiers and embedded code never become view nodes on the recipient. A page has a separate random key inside the destination.

A room keeps its copies in the room log. Only the user can publish. Members receive a fenced, untrusted projection with later discussion turns. Publishing starts no turn. The directory carries a revision signal and the full contents travel in a room read.

## Build order

| Step | Contents |
| --- | --- |
| **v1** | `app.artifact` docs; logic in the codemode sandbox with `std`; the vocabulary in NSH; `run` and `ask` actions; the tools; references (chips, embeds, the commit check, the index and turn note, `@` in the composer); the Board and pages; four blueprints (`checklist`, `tracker`, `log`, `timeline`) |
| **v2** | `widget` views and timelines (uses the App Group in [Platforms](platforms.md#generated-ui)); `refresh` with routines; `tool` actions; `dashboard` and `board` blueprints; deep links |
| **v3** | HTML pages and MCP Apps; Share as static HTML; artifacts shared in a room of your bots ([Bots](bots.md)) |

## Decisions

| # | Decision | Considered instead |
| --- | --- | --- |
| 1 | **The source of truth is structured: schema + data + logic + declarative views.** HTML is an escape hatch for pages only. | HTML or React artifacts as the default (Claude Artifacts, ChatGPT Canvas): expressive and fluent, but opaque to code, expensive to update, impossible in widgets |
| 2 | **Logic is pure JS with an injected `std`, run only in `divergent-host`.** One module exports `derive`, `actions`, and `migrate`. | An expression language (JSONata, CEL): awkward for dates and streaks, and every renderer (TS, Swift, Kotlin) would need its own evaluator. JS `derive` with built-in patch ops: two ways to change state. |
| 3 | **The Board is a place, like Tasks and Routines** (on the bot's page on phones, in the sidebar on the Mac and a wide iPad). | A page pushed from the Thread header, a pinned strip on the Thread (costly on the keyboard-following screen), Thread and Board as peers (restructures the root for little gain while widgets give the glance), Thread only (cards scroll away) |
| 4 | **References are markdown `artifact:` links and embeds, checked by code at commit.** | An `artifact_show` tool posting cards: a tool round per mention, and it can't place the artifact inside a sentence |
| 5 | **Only the current version of an artifact is kept.** You ask the bot to change it back, or restore a Mac backup. | A revision log with History and Undo: storage and screens for something rarely used |
| 6 | **An HTML page saves without asking.** The sandbox and the artifact's own actions and schema bound what a save can do: change that artifact's data. | A native review of each save: an interruption for every small change, which people accept unread |
