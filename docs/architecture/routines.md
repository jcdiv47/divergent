# Routines

How the bot acts without being asked: schedules, events, and watches; zero-model checks; delivery; and reminders. Every routine runs in the person's [space](server.md), whichever devices are on.

## The routine record

One primitive covers reminders, daily briefs, monitors, event handlers, and the refresh of an artifact over a connector.

```ts
type Routine = {
  id: string; botId: string; title: string;
  status: "draft" | "enabled" | "paused" | "completed";
  triggers: Trigger[];                       // due triggers coalesce into one run
  check?: { script: string };                // optional: codemode JS, read-class tools only, no model
  screen?: { question: string };             // optional classifier gate ("only if …")
  action:
    | { kind: "notify"; text: string }       // no model at all
    | { kind: "run"; instruction: string; tier?: Tier }  // always the routine role
    | { kind: "artifact"; id: string; managed: true }  // an artifact's refresh, no model
    | { kind: "collector"; id: string; managed: true };  // a vault collector, no model (vault.md#collectors)
  delivery: "direct" | "assistant";
  missed: "coalesce" | "skip";
  createdBy: { origin: Origin; runId: string };
  history: RunSummary[];                     // last N: when, outcome, cost
};

type Trigger =
  | { kind: "at"; at: string }                               // one-shot, ISO + tz
  | { kind: "every"; interval: string; from?: string }       // "30m", "1d"
  | { kind: "cron"; expr: string; tz: string }
  | { kind: "event"; source: string; filter?: FieldFilter }  // webhooks, MCP notifications
  | { kind: "watch"; every: string };                        // the check runs periodically and fires on change
```

Each enabled routine has **one durable task** that `sleepUntil`s its next due time or sleeps on its event signal keys.

An `artifact` action belongs to a **managed routine**: the one an artifact's `refresh.every` creates ([Artifacts](artifacts.md#owned-data-and-views-over-connectors)). It runs the artifact's `refresh.script`, then its `refresh` action (or replaces the data when there is none), with no model. It has no check, screen or delivery of its own, and only the artifact's definition creates, changes or removes it.

## Where routines run

In the space, always; there is no runner to choose. Its timers are on time, so "every 30m" and "9:00 sharp" need no special handling.

- **Device data** (calendar, location, music) comes from the person's devices ([Device tools](server.md#device-tools)). When none is connected, a read tool answers from what a device shared ahead of time, with its age, where the person turned that on; otherwise the call returns `unavailable`, and the routine uses what it knows, such as the city you told the bot. Creating a routine that needs a device tool says so in its card, with the switch for sharing.
- **Reminders** fire from the space's timer and are also mirrored on phones and tablets ([Reminders](server.md#reminders)).
- **Missed runs**: a routine that came due while the server was off or the space locked runs when it is back. `coalesce` runs it once with its scheduled time and lateness, and `skip` drops it. Routines default to `coalesce`.
- **Budget**: when a person's limit is reached, their routines stop, except those that call no model ([Budgets](administration.md#budgets)).

## The pipeline

```text
due / signal
  → check (JS, read-only, no model)  ── null ──► stop (zero tokens)        (optional)
  → screen (classifier bool)          ── false ─► stop (one classifier call) (optional)
  → action: notify(text)              ──────────► notification + card (no model)
          | run(instruction)          ──────────► fresh routine-role worker, origin: routine | event
          | artifact (managed)        ──────────► refresh script + refresh action (no model)
  → delivery: direct | assistant      (either may end NO_REPLY → nothing posted)
```

The check and the screen are each optional: a routine can have either, both, or neither.

### Checks

A short codemode script, run at each due time without a model. It is read-only: it may only call `read`-class tools (artifacts through the direct `artifacts_list` and `artifacts_get` tools), uses `store` / `load` to remember what it has seen, and returns `null` or a small JSON payload that becomes the run's input.

```js
// "Tell me when the NAS has a failed backup"
const run = await tools.ssh_exec({ host: "nas", command: "cat /var/log/backup/last.json" }); // a read-policy host, so `read` class
const last = JSON.parse(run.output);
if (last.status !== "failed" || last.id === load("lastFailed")) return null;
store("lastFailed", last.id);
return { failed: last };
```

- **What it gets and gives.** It is the body of an async function. For a routine on an event, `event` is the payload. What it returns, at most 16 KiB, reaches the run fenced as data; `null`, `false` or nothing means there is nothing to do. When the check read something that taints a run, the run it starts is [tainted](trust.md#web-taint) too.
- **A check that fails** starts nothing. The Routines screen shows it, and a card in the Thread says so once, until the check has worked again.
- **Test Now** runs the check too, and forgets what it stored, so the next due time finds the same.
- **With `notify`** the text is posted only when the check found something. Such a routine is not a reminder: devices don't [mirror](server.md#reminders) it, and it pauses with the others when you are [away for long](#hygiene).

`ssh_exec` is `read` class only on a host whose policy is `read`; on any other host it is `write`, and a check can't call it ([SSH hosts](capabilities.md#ssh-hosts)).

### Screening

For fuzzy conditions ("only if the alert looks serious"), `screen` asks the `classifier` tier one `bool` question over the payload. The likelier answer counts: with a [System One model](runtime.md#system-one-models), 50% or more is a yes. A non-match costs one classifier call. When the classifier can't be asked, the routine acts: a missed alarm is worse than a needless run. A screen needs a check or an event, since it has nothing to look at otherwise.

### Event sources

| Source | Path |
| --- | --- |
| Webhook (homelab alerts, scripts on the server) | `127.0.0.1:<port>/hooks/<space>/<source>` with HMAC → field filter → signal, deduped by delivery ID |
| MCP notifications | Connector listener → filter → signal |
| Email | **Later**: there is no email connector. A run on email content has `origin: event`. |

Event payloads are **untrusted** ([Trust](trust.md#untrusted-content)).

**Webhooks** are turned on in **Settings → Advanced → Webhooks**, after you authenticate, where the administrator made them available. The server has one listener, on `127.0.0.1` only (there is no public endpoint), on the port the administrator chose. It hands a request, as it came, to the space its address names, which checks the signature with a key of its own. The key is shown once, on the device that turned webhooks on. It limits a request to 64 KiB, and the HMAC covers the event source, the delivery ID and the raw bytes. The agent commits each routine signal together with its receipt, and the 512 most recent delivery IDs survive a restart, so a redelivery never fires a routine twice. An event that arrives while its routine is busy is queued once: further events coalesce into that one queued run. Turning webhooks on, changing them, or changing their key is a Settings change that needs device authentication ([Trust](trust.md#settings-changes)). While the space is locked or not running the listener answers 503, so the sender can retry. A routine on an event can be made only while webhooks are on. Restoring a backup disables webhooks and deletes the key; turning them on again makes a new key ([Backups](server.md#backups)).

## Delivery

| Mode | Behaviour |
| --- | --- |
| `direct` | The output is posted to the Thread as a card without waking the orchestrator, which later sees it as context marked "already delivered" |
| `assistant` | The output goes to the orchestrator as an `origin: routine` input, or `origin: event` when an event fired the routine. Only `routine` writes can pass away-mode review; event-origin writes ask. It decides what to say ("your flight moved; want me to rebook the taxi?"). |

Either may end with `NO_REPLY`: nothing is posted and nothing is notified. The routine role prompt covers both: with `direct` its output is shown as written; with `assistant` the orchestrator relays it. Deliveries reach you as a notification when the Thread isn't on screen ([Notifications](server.md#notifications)). Unattended runs never stream narration.

## Reminders and todos

- "Remind me at 5 pm to call mum" → `at` + `action: notify`. The space fires it at 5 pm with no model; phones and tablets also schedule it themselves right away, so it fires even without a connection. You get it once ([Reminders](server.md#reminders)).
- Todos live in the person's **Tasks provider**: Apple Reminders through one of their devices, Google Tasks, or CalDAV ([below](#tasks-providers)). All of them sit behind the same `reminders_*` tools. A morning brief routine can summarize them. We don't build a todo database: a todo [artifact](artifacts.md#owned-data-and-views-over-connectors) is a view over the Tasks provider, which stays the truth.

### Tasks providers

**Settings → Advanced → Where To-Dos Live** chooses Apple Reminders, Google Tasks or CalDAV for the person's bots. Apple Reminders needs a Mac, iPhone or iPad that is connected or shares its to-dos ahead of time; the other two work from the space at any time. It changes what the `reminders_*` tools reach; the Tasks screen, which tracks delegated work, is unrelated.

- **Google Tasks**: you supply your own client ID, client secret if required, and an OAuth refresh token with the `https://www.googleapis.com/auth/tasks` scope. A blank list ID means the default list. Google Tasks keeps only a due date, never a time, so an alert at a time is a timed reminder routine. A built-in Google sign-in is **Later**.
- **CalDAV**: the full HTTPS collection URL, account name, app password and a display name. The collection holds individual VTODO resources. Redirects and complex recurring series are not supported. CalDAV uses the server's trust settings, including private certificate authorities trusted there; a collection on the home network needs its address opened, except for the administrator ([Administration](administration.md#tools)).
- **Saving** verifies the account first: the previous entry is replaced only when verification succeeds. The password, secret and token go into the space's secret store through the native secure field. Choosing Apple Reminders removes the external account.
- **Preview** checks the saved account only when you ask and shows up to three titles. Neither provider sends a preview to the assistant.
- **IDs and ETags**: a task ID binds the private account and the item's revision. Completing rechecks that the item is still in the list and sends a conditional write with the same strong ETag; an item with a missing or weak tag is read-only. An ID from before a change needs a fresh listing.
- **Limits**: a list shows up to 100 open tasks, and a provider response is at most 4 MiB.

## Who can create routines

| Operation | Class | Who |
| --- | --- | --- |
| List routines | `read` | Any run |
| Create | `draft` | An attended run creates it `enabled`, with a card showing the schedule and Undo. An unattended run creates it as a `draft`, with a card asking you to enable it. |
| Pause, **Test Now** | `draft` | Any run. Pausing only stops work, and a test runs under the routine's own origin, so its writes still ask. |
| Edit (title, triggers, action, check, screen, or delivery), enable a draft, resume, delete | `admin` | Only an attended run, with your confirmation; blocked from every other origin |

**Editing in the Routines screen** starts from the version you opened, so a stale editor can't overwrite a newer change. An edit keeps the routine's enabled or paused state, days, time zone, check, delivery and history. The editor changes a fixed clock time, a one-time date or a repeat interval of a routine with a single trigger; for a more complex schedule, ask the assistant to change the triggers.

## Hygiene

- **Inactivity pause**: if you haven't written to the bot for N days, its non-reminder routines pause. N defaults to 7 and is set in **Settings → Advanced → Pause Quiet Routines**. (Away mode is a different thing: the mandate you hand over, [Trust](trust.md#away-mode).)
- Each routine has a monthly cost cap; crossing it pauses the routine with a card, until you resume it. The person's daily cap skips new routine runs once it is reached ([Cost controls](runtime.md#cost-controls)).
- The Routines screen shows each routine's next run, last outcome, and cost, with **Pause** and **Test Now**.
