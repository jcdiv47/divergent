# Orchestration

How the orchestrator in a bot's Thread answers, delegates, collects typed results, and keeps the conversation calm.

## The orchestrator seat

The orchestrator is the agent of a bot's **Thread**, the bot itself as you know it: one long-lived Pi Durable conversation on the `fast` tier. Its job is to understand you, decide, and report. It does not grind through work itself.

**Offered tools** (`modelTools`): a short, typed list.

| Tool | Does |
| --- | --- |
| `codemode` | Quick lookups in one turn: weather, calendar, location, web search or a page, the vault (`vault_search`, `vault_read`, `vault_query`), the Thread's archive (`recall`, `recall_zoom`, [Memory](memory.md#context-assembly)), an MCP read. Scripts can call every **read-class** tool and nothing else. Only printed output enters context, capped at ~4 KiB; a bigger result errors with "delegate this". Web results taint the run ([Trust](trust.md#web-taint)). |
| `delegate` | Start a Task with a role and brief, and return the task ID at once |
| `await` | Join one or more tasks; parks without holding a process |
| `steer_task` / `stop_task` | Message a task or stop it. A running task gets the message after its current tool round; a task in `needs_decision` or `blocked` resumes with it (your answer, say). |
| `ask` | Post a decision card (2–3 options, one default) and park until you answer (your answer carries a request ID, so a repeat is a no-op). The card expires like an approval (24 h in attended runs, 30 min in unattended ones); the run is then told the question expired and must not act on it. |
| `remember` | Save a fact, or add a standing rule to the persona ([Memory](memory.md)) |
| `vault_append` / `vault_define` / `vault_remove_rows` | Add rows to a dataset; create or extend a dataset's declaration, or declare an imported file; delete rows ([Datasets](vault.md#datasets)) |
| `routine` | List, create, edit, pause, resume, enable, delete, or test a routine, each under its class ([Routines](routines.md#who-can-create-routines)) |
| `message_bot` | Hand a request to another of your bots and wait for its reply ([Bots](bots.md)) |
| `skill_read` / `skill_propose` | Read a skill's procedure; propose a new skill for your review ([Skills](capabilities.md#skills)) |
| `artifact_create` / `artifact_update` / `artifact_act` / `artifact_pin` / `artifact_archive` | Make an artifact from a blueprint, change one, or run one of its actions. Bespoke artifacts (new logic, HTML) are delegated ([Artifacts](artifacts.md#tools)). |
| `tool_search` | Load a deferred tool when codemode isn't the right fit |

The orchestrator's prompt (`agent/roles/orchestrator.md`) names each of these tools. **Rule of thumb**, written into that prompt and enforced by tool availability:

- Answer directly when it's knowledge or conversation.
- Use `codemode` for lookups, even ones that combine several sources ("do I have time for the gym before dinner?"). Filter in the script; print only what the answer needs.
- `delegate` anything that explores, takes many steps, reads a lot, writes or changes things (including playing music or creating events), touches SSH hosts, or likely takes longer than about 30 s.

Writes and shell are simply not callable from the orchestrator's codemode. A worker has to do them. Delegation exists for **cost and context size**, and so that every side effect passes through a task with a visible card. It is not a safety boundary; [web taint](trust.md#web-taint) is.

**Steer-only input:** a message sent while a run is working is submitted with `whenBusy: "steer"` and joins after the current tool round. The exception is a run that began with `origin: bot` input (a room reply or a handoff): your message is queued as a follow-up and starts its own turn, so private input never enters a shared reply. Your message is never an abort. The app's Stop button is a separate control: the `stop` message ([Client protocol](host.md#client-protocol)).

## Roles

A role is a preset applied to a conversation through `configure()`: tier, extensions and tools, instructions file (`agent/roles/<role>.md`), **step limit**, and compaction settings. A run that reaches its step limit ends with an inline failure offering **Continue** ([Runtime](runtime.md#failure-policy)).

| Role | Tier | Tools | Default step limit | Typical work |
| --- | --- | --- | --- | --- |
| `orchestrator` | fast | The [offered tools](#the-orchestrator-seat) above: typed actions + read codemode, which includes `vault_search`, `vault_read`, `vault_query`, `recall` and `recall_zoom` | 30 | The Thread |
| `worker` | fast→smart | `codemode` (read + draft + write per policy), `tool_search`, device tools, web, MCP, `vault_search`, `vault_read`, `vault_query`, `vault_write`, `vault_append`, `artifact_create`, `artifact_update`, `artifact_act` ([Artifacts](artifacts.md#tools)) | 30 | Errands: "find the nearest supermarket and open directions", "play my running playlist" |
| `researcher` | smart | `codemode`, `tool_search`, web, fetch, MCP reads, `vault_search`, `vault_read`, `vault_query`, `vault_write`, `vault_append` | 30 | Multi-source research with citations |
| `operator` | smart | `codemode`, `tool_search`, the local shell (`shell_bash`, `shell_read`, `shell_edit`), `ssh_exec`, `ssh_job`, `ssh_bash`, `ssh_read`, `ssh_edit`, `vault_search`, `vault_read`, `vault_query` | 40 | Homelab and terminal work |
| `coder` | smart | Workspace tools only: `shell_worktree`, `shell_read`, `shell_edit`, `shell_bash` on the Mac, or `ssh_worktree`, `ssh_read`, `ssh_edit`, `ssh_bash` on the requested SSH host; no `codemode` or `tool_search` | 40 | Code changes |
| `reader` | cheap | `codemode` (read only), `web_fetch`, `report`; untrusted text fenced; no vault tools | 10 | Digesting pages, documents, webhook payloads ([Trust](trust.md#untrusted-content)) |
| `routine` | The routine's `tier`, else fast | `codemode` (read + draft + write per policy), device tools, web, MCP, `vault_search`, `vault_read`, `vault_query`, `vault_write`, `vault_append` | 20 | Every routine `run` action, under `origin: routine` or `event` ([Routines](routines.md#the-routine-record)) |

MCP tools are found with `api(...)` in a script or with `tool_search` ([Capabilities](capabilities.md#how-tools-reach-each-role)); device tools need no search. Vault tools reach only the bot's own vault folder and the `data/` files its access allows; the coder and reader never get them ([Vault](vault.md#agent-access)).

A `coder` without a host works in the local Mac shell, so where that shell is off, and always on a phone or tablet, `delegate` refuses it before there is a task card and says who does the work instead. Artifacts, HTML pages included, always go to a `worker`.

Workers cannot delegate further: there is one level of delegation. Fan-out inside a worker uses codemode scripts, which call tools in parallel and survive restarts.

## Where tools run

Every task runs in the agent on the device, in its own worker conversation next to the Thread. There is no runner to choose, so the orchestrator never reasons about infrastructure.

**Device tools** (location, calendar, reminders, music, Health, `maps_open`, photos, alarms) are served in process by the same device ([Device tools](host.md#device-tools)). A device offers only the tools it has; a call whose OS permission is missing returns `unavailable`, and the run carries on without it ([decision 15](../ARCHITECTURE.md#decisions)).

Long work on the Mac needs no special handling: with Keep Running the app stays up, so a worker that takes an hour just takes an hour. On iOS a run continues for about 30 s after you leave the app, then pauses until iOS runs the app again.

## Tasks

`delegate` creates a Task in one commit:

1. An `app.tasks` record: `{ id, role, title, brief, result_schema, origin, status, conversationId, reports[] }`.
2. A worker conversation owned by a background anchor task, so it survives the orchestrator's turns and Stop (a persistent subagent: the worker belongs to that task, not to the orchestrator's run). The brief is submitted with `requestId: task:<id>`.
3. A **task card** in the Thread.

```ts
delegate({
  role: "researcher",
  title: "Compare 3 standing desks under ¥3000",
  brief: "…your words, then the orchestrator's spec…",
  result_schema: { type: "object", properties: { picks: { type: "array", items: { … } } }, required: ["picks"] },
  tier: "smart",          // optional, within the role's range
}) // → { taskId: "t42" }
// An operator or coder also takes host: "nas", the SSH destination it works on.
```

The brief has two parts: **Intent**, which is your words verbatim and serves as acceptance criteria, and **Spec**, which is what the orchestrator wants done and returned.

### Reports and typed results

A worker ends by calling `report`:

```ts
report({
  status: "done" | "blocked" | "needs_decision" | "failed",
  summary: "≤ 3 sentences for the orchestrator",
  result: { … },             // must match the task's result_schema when status is "done"
  artifacts?: ["file:…"],    // references: artifact:<id>, note:<id>, files, links, images
})
```

- Code validates `result` against `result_schema`. A mismatch is refused with **the first failing field named**, and the worker must report again. Prose is never parsed for facts.
- Each report is stored. The latest one is the task's result. `needs_decision` and `blocked` end the worker's turn; the orchestrator gets them and usually turns them into an `ask` card.
- A worker that stops without reporting gets a hidden "report your result" continuation (up to 3×), then the task is marked `failed`.

### Getting results back

- `await({ taskIds })` parks the orchestrator's tool call until every listed task has settled. It holds no process. Results come back in list order, **once per recipient**, even if waits overlap.
- A result nobody awaits is delivered to the Thread as an `origin: worker` follow-up when the orchestrator is idle, or as a steer when it's busy. The orchestrator then decides what to tell you.
- To run tasks in parallel, start several with `delegate`, then `await` them all.

### Task lifecycle on the card

`queued → running → (needs_decision | blocked) → done | failed | stopped`. A task that stops making progress is caught by the runtime watchdog and becomes `blocked` with the reason. `steer_task` on a task in `needs_decision` or `blocked` resumes it with the message; `stop_task` ends it `stopped`. The card shows title, elapsed time, cost, the latest step, and, when done, the summary plus an expandable typed result. Tapping it opens the worker transcript read-only.

The Tasks screen groups tasks by who can move them forward: **Waiting on You** (`needs_decision`, and approvals asked by workers), **Blocked**, **Running**, and **Done** (`done`, `failed`, `stopped`) ([App](app.md)).

## Narration and answers

The Thread shows **one answer per run**, not a transcript. Code places what the model wrote by where it wrote it in the run, so every model is shown the same way: none has to call a tool to be heard, and no timer or length limit promotes text to a message.

| What the model wrote | Where it shows |
| --- | --- |
| Text before its first tool call (the **preamble**) | In full, under your message and above the run's cards and steps: "I'll check your calendar first." An unattended run's preamble lands with its answer, at its top. |
| Its thinking, and text between tool calls (**narration**) | In the steps only: the live thinking box while it is the newest, then a **Thought process** row (thinking) or a note on its step (narration) ([Live progress](app.md#live-progress)) |
| Text after its last tool call | The answer's text, streamed below the steps. An answer without tools is only this. |
| Text in the same step as an `ask` | Posted in full, then the decision card |

| Situation | What you see |
| --- | --- |
| You message mid-run | Your steer joins after the current tool round. There is no separate acknowledgement; the run's later text answers it under the same rules. |
| Unattended run | Nothing streams and no preamble is posted: the answer lands whole, with its steps folded. The run may end silently (`NO_REPLY`). |

Notifications carry an answer's final text, decisions, and approvals; a preamble, narration and thinking never notify.

**Translation rule**: user-facing text uses no internal jargon (no task IDs, role names, or tool names). The final message must stand alone.

**Artifacts in answers.** An answer links an artifact with `[Title](artifact:<id>)` or embeds its live card with `![Title](artifact:<id>)` on its own line. Code checks every reference when the answer is committed, and appends a link when a run created an artifact its answer doesn't mention ([Artifacts](artifacts.md#referencing-artifacts-in-chat)).

## Report routing

Every worker report and routine result passes a deterministic **report router** in code:

| Input | Goes to |
| --- | --- |
| A report the orchestrator is `await`ing | The orchestrator, as the awaited result |
| `needs_decision` or `blocked` | The orchestrator, which usually turns it into an `ask` card |
| Other task reports | The orchestrator, as an `origin: worker` follow-up when idle (steer when busy) |
| Routine result, `delivery: direct` | A card, without waking the orchestrator |
| Routine result, `delivery: assistant` | The orchestrator, as an `origin: routine` input (`origin: event` when an event fired it) |
| `NO_REPLY`, `task.status` | The activity log only |

**System One classifiers** (the `classifier` tier: one cheap yes/no or enum decision, no conversation) are used where a question fits that shape: a routine's `screen`, and the `review` gate. They are not on the router's path.

**Deferred: a classifier on the router.** The router counts deliveries the orchestrator received and ended with `NO_REPLY`. Only if that is routinely more than a few a day does a classifier go in front of the `assistant` path ("does the user need to see this?").

**Deferred: a supervision brain.** A dual-brain pattern would put a cheaper supervision conversation in front of the Thread to absorb high wake volume. Add it only if a classifier on the router isn't enough.
