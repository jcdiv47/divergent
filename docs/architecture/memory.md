# Memory and context

What the bot knows about you, how each request's context is assembled, and how a conversation that lasts years stays affordable.

## Layers

| Layer | Stored on the device as | Loaded | Written by | Notes |
| --- | --- | --- | --- | --- |
| **Directions** | `Directions.md` in the bot's [vault](vault.md) folder (Markdown prose, edited in **Settings → Directions** or any editor) | Always, whole | Only from your own words in attended runs (`remember`, with a confirm card), or by you: in Settings (with device authentication, [Trust](trust.md#settings-changes)), or in another editor and accepted on a review card ([Vault](vault.md#changes-made-outside-the-app)) | Standing rules and preferences: "metric units", "never email my boss without asking", "call me JC". Revisioned, with provenance. |
| **Facts** | `Facts.md` in the bot's vault folder (one dated line per fact, with its tag and a stable block ID, [Layout](vault.md#layout)) | Prompt prefix (budget ~8 KiB) | Settings, `remember` tool, memory flush, `stow` routine, you in any editor | One fact per line, dated, with a decay tier: **pinned / aging / perishable**. Rewrite and merge, never just append. |
| **Notes** | One Markdown file per note in the bot's `notes/` vault folder | On demand (`vault_search`, `vault_read`) | Workers (`vault_write`), you ([Notes](#notes)) | Longer material: trip plans, homelab inventory, research results |
| **Archive** | Durable transcript originals in the runtime store, and a full-text index of them beside it | On demand (`recall`, `recall_zoom`) + automatic recall | Automatic | Every entry, kept forever. Compaction never deletes. The index is derived: it holds your messages and the bot's answers, and rebuilds from the transcripts when it is missing or after a restore. |
| **State index** | Durable docs in the runtime store (`app.tasks`, `app.routines`, approvals, open threads) | Per request, as a turn note | Code; open threads by the memory flush | Open tasks, pending decisions, upcoming routines, and threads the conversation left open. Truth lives in docs, not in the transcript. |
| **Artifacts** | `app.artifact` docs in the runtime store ([Artifacts](artifacts.md)) | Index always; summaries in the turn note; data on demand (`artifacts.get`) | Artifact actions and tools, you tapping | State you look at and touch. Not memory: never a Direction, and not recalled as text. |

**Provenance rule**: anything derived from a page, an email, a tool result, or another bot is *derived data*. It may become a Fact or a Note, but **never a Direction**. Only your own words become Directions.

**Editing from Settings.** In **Settings → Memory**, **Add Fact** creates an entry for the current bot. Open a row to edit or forget it. Pinned gives a fact priority in the prompt. Standard (`aging`) orders it by date after pinned facts. Temporary (`perishable`) requires a calendar date through which it applies, inclusive in the assistant’s time zone. Expired facts leave the prompt immediately on the next request and stay editable until the daily cleanup removes them. Forget removes the fact from active memory. It leaves the Thread and existing backups intact.

The agent sends a `memory-changed` notice without any content. Open Settings pages for that bot request a fresh snapshot. Settings edits write through the [vault layer](vault.md#the-vault-layer) like a tool call. A `memory-edit` request carries the revision seen when editing began (the file's content hash). The vault layer checks it inside the write transaction, including for deletion. A conflict returns the current snapshot and keeps the unsaved text in the editor. If the file changes on disk after the edit committed but before it is written, the edit is saved as a conflict copy instead ([Where it lives](#where-it-lives)). A user correction updates the date and source. Facts edited through Settings never become standing directions.

**Scrubbing.** The memory writer filters common credential formats, including during transcript cleanup, manual edits and files adopted from outside the app ([Vault](vault.md#changes-made-outside-the-app)). Avoid saving secrets. The filter cannot recognize every format.

### Where it lives

Directions, Facts and notes are plain files in the device's [vault](vault.md), one folder per bot; the files are the truth, and the search index in `.divergent/` is derived from them. A memory write (a tool call, a Settings edit) commits an **outbox** entry to the runtime store in the same transaction as the run that made it; a **materializer** then writes the file safely and marks the entry done, replaying pending entries after a crash. Until then, reads see the pending content. Workers read the same vault through the same layer.

- **Conflict copies.** If a file changed since the version an edit started from, nothing is overwritten: the app's version is saved beside it as `<name> (conflict <date>).md`, and a vault conflict card in the Thread points to both ([Cards](app.md#cards)).
- **Edits made outside the app.** Notes and Facts you change in another editor are adopted when the app notices. A Directions change made outside the app is never loaded directly: the bot keeps the last accepted Directions and posts a review card, and **Accept** needs device authentication. The last accepted Directions, with their revisions and provenance, stay in the runtime store for this check ([Vault](vault.md#changes-made-outside-the-app)).
- **Backups** seal the vault together with the runtime store ([Host](host.md#backups)).

### Notes

Workers find notes with `vault_search`, open one with `vault_read`, and save one with `vault_write` ([Agent access](vault.md#agent-access)). In **Notes**, a place beside the Thread (the Places drawer on phones, the sidebar on the Mac and a wide iPad), you can create, edit, and delete notes on every device, and any editor can change the files in `notes/`; a Markdown file added there becomes a note.

- **Search** covers titles, bodies, and tags, and returns 50 summaries at a time, with more on request. The full Markdown source loads only when a note is opened.
- **Versioned writes.** Every write carries the version that was opened, and the vault layer refuses a write against a newer version. A file changed on disk after the write committed gets a conflict copy instead of being overwritten. A new note carries a stable draft ID, so a retry after a lost response never makes a duplicate.
- **Unsaved edits.** Going back keeps an unsaved edit in memory for the current bot; switching bots or quitting the app drops it.

## Context assembly

Each orchestrator request is built in this order. Volatile parts go last so the prefix stays cacheable.

```text
┌ stable prefix (cached) ─────────────────────────────────────────────┐
│ persona.md + roles/orchestrator.md                                  │
│ DIRECTIONS                                                          │
│ FACTS                                                               │
│ tool index: codemode namespaces (one line each), skills index        │
│ DATASETS: each dataset's name, tables and columns                    │
│ ARTIFACTS: one line per active artifact (id · title · kind)          │
├ compacted history ──────────────────────────────────────────────────┤
│ pi.compaction summary (structured checkpoint)                       │
├ recent tail (verbatim) ─────────────────────────────────────────────┤
│ user messages (with cited passages), answers, task results, cards   │
├ turn note (volatile, not cached) ───────────────────────────────────┤
│ now: 2026-12-08 21:40 Asia/Shanghai · location: home (last report)  │
│ state: tasks t_41 running; 1 approval pending; open threads          │
│ artifacts: pinned ones that changed, and any your input references  │
│ recall: ≤6 excerpts from the archive matching this input            │
└ user input ─────────────────────────────────────────────────────────┘
```

- **Location** is the last fix this device reported, with its age, or your home place when there is none.
- The **state** is the state index as it is now: open tasks, approvals waiting on you, upcoming routines and open threads. The turn note is never kept in the transcript, so every request carries it whole. Once the context holds a compaction summary, it adds a `FOLD_RECOVERY` line: "trust the state index over the summary prose".
- **Recall** is lexical (FTS/BM25) over archived originals, done per user input with no model call. It searches only what compaction moved out of the context, since the rest is in front of the model already, and matches the input's longer words, and three-character runs of text written without spaces (Chinese, Japanese, Korean). Each excerpt carries an ID the model can expand with `recall_zoom`, which returns the original with the message before and after it. The orchestrator can also search the archive itself with `recall`, from codemode; workers have no Thread history to recall.

## Prompt-cache discipline

- System prompt sections are stable. Pi Durable resends only sections that changed, and a section that changes every request (clock, state) defeats caching. So time, state, and recall go in the **turn note**.
- Directions and Facts change rarely. A change costs one cache miss and is batched (the `stow` routine rewrites Facts at most daily).
- Each conversation keeps its stable provider `sessionId` across compactions and model changes.
- Workers inherit no Thread history. Their prefix is role contract + Directions + brief, and a short "relevant facts" block chosen by the orchestrator.

## Compaction

Start with Pi Durable's native compaction (background before the threshold, blocking at it, retry on overflow), configured per model through `modelOverrides`. We shape it with hooks:

1. **Memory flush first**: before compacting the Thread, a silent `cheap`-tier pass extracts durable facts into Facts (new ones, and corrections of saved ones) and open threads into the state index, replacing the list it had. It runs once for each range, even when the compaction runs again after a crash.
2. **`beforeCompact`** supplies our summary prompt, a structured checkpoint ranked by value:
   1. your own words, nearly verbatim (requests, preferences, decisions);
   2. lasting effects and failures (what changed in the world);
   3. findings and answers;
   4. tool steps, in a few words.

   Never drop an item entirely; keep a stub that recall can expand.
3. **Re-seed** the state index on the next request.

Both passes run on the `cheap` tier, and their spend counts in the Thread's usage. A Thread with no `cheap` model, a range too long for that model's context window, or a failed request falls back to Pi Durable's own summary on the Thread's model; a failed flush saves nothing and the compaction goes ahead.

Suggested Thread settings: `keepRecentTokens` ~20k, `backgroundTokens` ~32k below the threshold, on the `cheap` tier.

**Later upgrade:** a summary tree, with one-line leaves merged pairwise and `zoom` down to originals, if flat summaries lose too much over months.

## Curation (`stow`)

A daily built-in routine, `stow`, runs at 04:00 in the device's time zone with `delivery: direct`, for each bot in turn, and is usually silent:

- drops `perishable` facts past their expiry in code, with no model call;
- only when facts changed since its last pass, runs a `cheap`-tier pass that merges duplicate facts, resolves contradictions (newest from you wins), re-checks or demotes `aging` facts, and keeps Facts under budget. Its spend counts in the bot's Thread. If `Facts.md` changed while the pass ran, the pass leaves it alone and the next one sees the change;
- proposes Direction changes as suggested-direction cards, never writes them. A suggestion the Directions already hold, or one still waiting on a card, isn't posted again. **Add** saves it with device authentication, like a Directions edit in Settings; from a paired device it carries the approval-key signature ([Devices](devices.md#approvals-from-a-paired-device)). **Dismiss** drops it.

## Workers' context

A worker sees: role contract, Directions, the brief (Intent + Spec), the relevant facts the orchestrator passed, its tools index, and its own transcript. Workers use native compaction. Long research tasks save their findings as a note and return it in their report's `artifacts`, so the Thread only carries the summary and a link.
