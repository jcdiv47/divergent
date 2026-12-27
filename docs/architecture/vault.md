# Vault

Your knowledge lives in plain files you own: Markdown for text, SQLite files for tables, and ordinary image, audio and video files for assets. Together they are the **vault**, one per [space](server.md). It lives on the server, encrypted, and on a Mac it can also be a normal folder you see and edit. Divergent manages both through one layer that indexes, validates and writes them, but the files are the truth: they stay in open formats any tool can read.

## Files over app

- **The vault is the source of truth for knowledge.** Facts, notes, skills and assets are files. The app keeps no second copy that could disagree with them.
- **Everything the app derives is disposable.** The search index, link graph and asset metadata live in `.divergent/` inside the vault and are rebuilt by scanning the files.
- **Open formats only.** Markdown with YAML frontmatter, SQLite files with their schema documented next to them, and standard media formats. No format that only Divergent can read.
- **Encrypted where it is kept, plain where you use it.** On the server every file is sealed under your space key ([How the vault is stored](#how-the-vault-is-stored)). The [folder on your Mac](#the-mac-mirror) and an [export](server.md#backups) are the plain files.
- **Private where it matters.** Datasets hold bulk personal data (Health, Calendar, activity), so the folder on a Mac leaves them out ([Private datasets](#private-datasets)).
- **The rebuild test.** Delete `.divergent/` and the [runtime store](#knowledge-and-runtime-state), keep only the vault with its datasets and the space key, start the space: every fact, note, skill, asset and dataset is back. A design change that fails this test is wrong.

## Knowledge and runtime state

The vault holds what you would want to keep if the app disappeared. Machinery stays in the runtime store, the space's Pi Durable SQLite store ([Runtime](runtime.md#state)).

| In the vault (files) | In the runtime store (Durable) |
| --- | --- |
| Facts, notes, skills | The Thread transcript and its archive |
| Assets: attachments you send, files the assistant saves | Tasks, routines, approvals, grants, away mode |
| Tabular personal data: datasets, in the vault's private `data/` | Artifacts ([Artifacts](artifacts.md)) |
| | Usage, budgets, connector settings |
| | Each bot's record, with its persona ([Memory](memory.md#layers)) |

Artifacts stay in the runtime store because each one is app state with its own schema and logic. A vault-backed artifact is **Later**. A daily Markdown journal of each Thread, written into the vault as a read-only mirror, is also **Later**.

## Layout

```text
Divergent Vault/
  Jarvis/                          ← one folder per bot
    Bot.md                         ← frontmatter: the bot's stable id and name
    Facts.md
    notes/2026-12 Trip plan.md     ← frontmatter: id, title, tags, created, source
    assets/2026/12/IMG_0412.heic
    assets/2026/12/IMG_0412.heic.md   ← sidecar: id, caption, source, EXIF, extracted text
  skills/morning-brief.md          ← every bot's; frontmatter: id, name, description; body: the procedure
  Import/                          ← drop CSV, JSON or SQLite files here to import them
  .divergent/
    index.sqlite                   ← derived; safe to delete
    journal/                       ← pending multi-file changes

Private (never in the folder on a Mac):
  data/
    spending.sqlite                ← a dataset, shared by the space's bots
    spending.md                    ← its declaration: tables and columns, then what it means
```

- **Stable IDs live in the files** (frontmatter, or the sidecar for an asset), never in the path. Renaming or moving a file keeps its links.
- **One folder per bot**, found by the `id` in its `Bot.md`, so renaming a bot's folder is harmless. Each bot reads and writes only its own folder and the shared `skills/`. The private `data/` is shared too: every bot can query every dataset by default ([Bots](bots.md#many-bots-one-harness)). Removing a bot moves its folder to **Recently Deleted** for 30 days ([Bots](bots.md#many-bots-one-harness)).
- **Hidden items at the top of the vault are not part of it**: the layer's own `.divergent/`, `.deleted/` (removed bots' folders, for 30 days) and, in the folder on a Mac, the Finder's `.DS_Store` and `.Trash/`. They are never indexed, counted or listed.
- **Facts.md** is a list with one fact per line: `- [pinned] 2026-12-01 Prefers metric units ^f8k2`, where the tag is `pinned`, `aging` or `perishable until <date>` and the trailing block ID is the fact's stable ID ([Memory](memory.md#layers)).
- **Notes** are one Markdown file each. Their `tags` are a YAML list, `[travel, big ideas]`; one with an item a line, and plain text with commas or spaces between tags, are read too. A file added to `notes/` from outside becomes a note; the vault layer adds an `id` to its frontmatter on first import.
- **Skills** are one Markdown file each, in one folder for all bots. A skill file in a bot's own `skills/` folder is moved there at the next start; when its name is taken by another skill, the bot's name is added to it, and nothing is replaced. A Board template saved with a skill sits beside it as `<name>.template.json` ([Capabilities](capabilities.md#skills)).
- **Assets** keep their original format. The sidecar holds what the app learned about the file (caption, source, capture metadata, recognized text) so search never has to open the media itself.
- **Tabular data** goes in [datasets](#datasets): SQLite files in the vault's private `data/`, each declared by the Markdown file beside it. Don't force tables into Markdown, and don't hide them in the runtime store.

## Where the vault lives

On the server, in the space. Bots, and every device's screens, use that one. It is the truth; any folder elsewhere is a mirror of it.

### How the vault is stored

- **Each file is sealed on its own**, with XChaCha20-Poly1305 under a key for that file, which is wrapped by the space key. Its path, times and content are inside the seal. On disk it has a random name in one flat folder, so names, titles and dates show nowhere.
- **Datasets and the index** are SQLite databases encrypted page by page under keys wrapped the same way. So are the runtime store and, as sealed files, the person's own keys and the host's settings: a space is one folder in which nothing says what is what.
- **The host does it, beneath the vault layer**, which works with the paths and plain contents described here. A sealed file that was changed or swapped on disk doesn't open and is reported as unreadable.
- **It rebuilds from itself.** Opening every sealed file gives back the whole tree, so a lost index costs time and nothing else.

### The Mac mirror

**Settings → Vault → Keep a Folder on This Mac…** keeps the vault as a normal folder in step with the server, for editing in any app. It is off at first, and needs device authentication, since the files in it are not encrypted by Divergent.

- **The folder** is one you choose, by default `~/Library/Application Support/dev.divergent.app/Divergent Vault`; macOS asks before the app may use Documents, Desktop or Downloads. **Show in Finder** opens it, **Move Folder…** moves it. The app warns when it is in iCloud Drive or another synced folder, which would add a second writer.
- **Both ways, while the app runs.** What bots write appears in the folder; what you change there goes to the space with the version it was made from. The app watches the folder with file coordination, and compares every file's size, time and hash when it starts, so it finds what changed while it was closed or offline.
- **The space decides.** An edit goes through the [vault layer](#the-vault-layer) like any other. When both sides changed a file, nothing is overwritten: the folder's version becomes the conflict copy.
- **Many files gone at once ask first.** When more than twenty files, or a bot's whole folder, disappear from the folder, the app asks before it removes them from the vault, and puts them back if you say no.
- **What it leaves out**: datasets, `.divergent/`, sidecars of files still being written, and files withheld for holding a secret.
- **Turning it off**, or removing the Mac, asks whether to move the folder to the Trash or leave it as a copy that no longer changes.

iPhone, iPad and Android have no such folder: notes and files show in the app, and **Export My Data…** gives a copy. Showing the vault in the Files app is **Later**.

## The vault layer

Everything the app and agents write goes through one layer. It is also where the management lives that a plain folder lacks.

- **Writes are intents first.** A tool call or Settings edit commits an outbox entry to the runtime store in the same transaction as the run that made it: the file's ID, path, the base hash it was edited from, and the new content. A materializer then writes the file and marks the entry done. Writing is idempotent, so after a crash or restart the pending entries replay without duplicates. Until an entry is written, reads see its content.
- **Safe file writes.** Each file is written to a temporary file in the same folder, flushed, then renamed over the original, so a reader never sees half a file. A change that spans files (renaming a note and rewriting its links) is recorded in `.divergent/journal/` first and completes as a whole after a crash.
- **Conflicts never overwrite.** If a file's hash no longer matches the base an edit started from, that edit's version is saved beside it as `<name> (conflict <date>).md` and a card in the Thread points to both. A second copy on the same day gets a number, and so does a new note whose title another note of that month already has. An edit of a note that [waited on a device](devices.md#the-queue) becomes a note of its own, `<title> (conflict <date>)`, since a phone has no editor for the vault's files. The same rule applies to edits in Settings ([Memory](memory.md#notes)).
- **The index** (`.divergent/index.sqlite`) covers the files, never dataset rows. It records each file's ID, path, size, modification time and content hash, plus titles, tags, links and backlinks, a full-text index over Markdown and sidecars, and asset metadata. It is rebuilt from scratch when missing or when its format changes, and updated incrementally otherwise. Embeddings are **Later**.
- **Housekeeping.** Identical assets are found by content hash. Assets nothing links to are listed in Settings; the app never deletes them on its own. A dataset is checked against its declaration whenever its file changes ([Datasets](#datasets)).

## Changes made outside the app

You may edit the [folder on your Mac](#the-mac-mirror) with any tool. Divergent notices and adopts the change, with rules that keep the trust model intact.

- **Detection** is the mirror's: while the app runs, and by comparing when it starts.
- **Notes, Facts, skills and assets** edited outside the app are adopted on detection. The index records the source as `edited outside the app`, which the assistant sees as provenance. A deleted file is removed from the index; a renamed one keeps its ID.
- **Skills** edited outside the app are adopted, but a skill cannot grant tool access, so nothing about trust changes.
- **Secrets.** Every adopted file passes the same credential filter as the app's own writes ([Memory](memory.md#layers)). A file that matches is indexed by name only and withheld from model context, with a card asking you to remove the secret.
- **Malformed files** (unreadable frontmatter, a Facts line that doesn't parse) are left untouched and reported in **Settings → Vault**; the assistant sees the rest.

## Datasets

A **dataset** is a SQLite file in the vault's private `data/` with a Markdown file of the same name beside it. The Markdown file's frontmatter **declares** the dataset; its body says what the data means, for you and for the model.

```yaml
---
id: ds-spending
title: Spending
tables:
  expenses:
    columns:
      date: date
      amount: real
      currency: text
      category: text?
      note: text?
---
What I spend, one row per purchase. Amounts are in the purchase currency.
```

- **Every table** also has three columns the vault layer manages: `id` (text primary key), `source` (`assistant`, `import:<file>`, `collector:<name>`, or `outside`) and `updated_at`. Column types are `text`, `integer`, `real`, `date`, `datetime` and `boolean`; `?` marks a nullable column.
- **Writes keep to the declaration.** The vault layer validates every row against its table's columns and refuses the write, naming the first bad field, when it doesn't fit. Nothing the assistant does can change a dataset's structure without your confirmation.
- **Writes go through the outbox** like file writes. The entry holds the rows (an import's names its file and the hash of what you confirmed); the materializer applies them in one SQLite transaction on the dataset file, inserting or updating by `id`, so a replay after a crash changes nothing. A tool call that runs again after a crash finds its change already queued or written, and never makes it twice. A change that can no longer be made (the file doesn't match its declaration) is dropped with a card that says so; one the disk is too full or busy for waits.
- **A dataset survives the rebuild test.** It is a file like any other, kept in private storage rather than the runtime store; only collectors' progress lives in the runtime store, and a collector that lost it re-reads its recent window and updates rows by `id`.

### Who writes datasets

| Writer | How | Approval |
| --- | --- | --- |
| **Collectors** | Built-in, model-free jobs that copy your own data from a device source into a dataset on a schedule. Each runs as a managed routine with `action: { kind: "collector", id }` ([Routines](routines.md#the-routine-record)) and writes only its own dataset. A row's `id` comes from the source, so running twice never duplicates. | Turning one on is a Settings change and needs device authentication ([Trust](trust.md#settings-changes)) |
| **Imports** | You share a CSV, JSON or SQLite file to Divergent, or drop it into `Import/` in the folder on your Mac. The assistant reads its header and a few rows and proposes a declaration and column mapping with `vault_define`; once you confirm, code copies every row into the private dataset, without a model reading them. Your original file stays where it was. A row that doesn't fit the declaration refuses the whole import, naming the row and the field, before you are asked. Rows are named after the file's content, or by a column you map to `id`, so importing the same file twice changes nothing. A file is at most 10 MB and 50,000 rows. | The `vault_define` confirm card shows the tables, columns and sample rows, and how many rows already there it replaces; the approval covers that change as shown, so if the file, the declaration or the rows it replaces change before it is written, nothing is |
| **The assistant** | `vault_append` inserts or updates rows that fit the declaration ("log ¥80 for lunch"). It never runs SQL that writes. | `draft`, like writing a note |
| **You, outside the app** | **Export Copy…** writes a snapshot of the dataset (SQLite file and declaration) wherever you choose on that device; edit it in any SQLite tool, then **Replace from File…** brings it back. Rows without a `source` get `outside`, and a table or column that no longer matches the declaration is reported in **Settings → Vault → Datasets**; the app stops writing that table until you fix it or confirm a new declaration. | Replacing needs device authentication |

**Changing a declaration.** `vault_define` creates a dataset or changes its declaration, and is `admin`: a confirm card in an attended run, blocked otherwise. A change can add tables and nullable columns. Renaming or removing a column, or changing its type, is done in an exported copy and then confirmed as a new declaration when you replace the dataset, so no tool can discard your data. Deleting rows is `vault_remove_rows`, also `admin`: its card shows the rows, and rows that change before they are deleted stay.

### Collectors

| Collector | Dataset | Rows | Needs |
| --- | --- | --- | --- |
| **Health** | `health.sqlite` | One row per day and metric, for the metrics `health_query` reads | An iPhone or iPad with Health access, or Android with Health Connect |
| **Calendar** | `calendar.sqlite` | Past events: title, start, end, calendar, location | A device with Calendar access |
| **Activity** | `activity.sqlite` | Each finished task and routine run: when, what, outcome, cost | Nothing; it reads the runtime store |

A collector over a device source is served by the device chosen for it: the space asks after the day ends, and the device sends the finished days it hasn't sent when its app next runs. So rows can be late and are never lost. Collectors start off. Messages has no collector. Turning a collector on copies data that the system otherwise keeps behind a permission into a dataset; Settings says what it will collect before you confirm. The rows are encrypted in the space, and bots and their model provider see what a query returns. Turning it off stops collecting and leaves the dataset in place.

### Private datasets

Datasets are the part of the vault most worth protecting: years of Health values, calendar history and activity, collected in bulk. So they are encrypted in the space like everything else, and never written to a folder on a device by themselves.

- **Your way in is Settings.** **Settings → Vault → Datasets** offers **Export Copy…** and **Replace from File…** for each dataset, and imports come in through the share sheet or `Import/`.
- **The assistant's access is unchanged**: `vault_query`, `vault_append` and collectors work on them through the vault layer.

### Datasets and the Board

A `log` artifact (weight, spending) and a dataset hold the same kind of data. A Board page that is a view over a dataset, with the dataset as the truth, is **Later** ([Artifacts](artifacts.md#owned-data-and-views-over-connectors)).

## Agent access

Agents reach the vault only through typed tools, which pass the trust gate like any other call ([Capabilities](capabilities.md#capability-classes)).

| Tool | Class | Does |
| --- | --- | --- |
| `vault_search({ query, kind?, tags? })` | `read` | Full-text and tag search over the bot's notes, Facts and asset sidecars, and the skills, and the names of files waiting in `Import/`. Returns 50 summaries at a time. |
| `vault_read({ id })` | `read` | A note, skill or sidecar in full, or an asset as an attachment the model can see when it accepts that type. `Import/<file>` returns that file's columns and first rows, fenced as untrusted content, and taints the run ([Trust](trust.md#web-taint)) |
| `vault_write({ id?, title, body, tags? })` | `draft` | Creates or updates a note, through the outbox, against the version that was read |
| `vault_query({ dataset, sql })` | `read` | One read-only SQL query against a dataset; every bot may query them by default. It can read only that dataset's file, and stops after three seconds, 500 rows or 24 KB, saying when it was cut. |
| `vault_append({ dataset, table, rows })` | `draft` | Inserts or updates up to 500 rows that fit the [declaration](#datasets), by `id`, through the outbox |
| `vault_define({ dataset, title?, tables?, description?, import? })` | `admin` | Creates a dataset, adds tables or nullable columns, or declares an imported or undeclared file; `import` is `{ file, from?, table, columns }`, mapping the file's columns to the table's ([Datasets](#datasets)). What a call leaves out stays as it is |
| `vault_remove_rows({ dataset, table, ids })` | `admin` | Deletes rows by `id` |
| `remember` | `draft` for a fact, `admin` for a standing rule | Writes Facts.md through the outbox, or adds the rule to the persona ([Memory](memory.md#layers)) |

Which roles are offered each tool is in [Orchestration](orchestration.md#roles). Raw access to the vault for shell tools is **Later**: a Mac's local shell runs in a separate macOS account that cannot read your vault folder, by design ([Capabilities](capabilities.md#local-shell)).

## Backups and restore

A space's nightly archive is a consistent copy of its sealed files, datasets and runtime store ([Backups](server.md#backups)). Restoring puts them back, and the index is rebuilt.

## Settings

**Settings → Vault** (every device) shows the vault's size, **Export My Data…**, **Rebuild Index**, files the layer couldn't read, unlinked assets and **Recently Deleted**. On a Mac it also has **Keep a Folder on This Mac…** with **Show in Finder** and **Move Folder…**. **Datasets** lists each dataset with its size and row counts, any mismatch with its declaration, **Export Copy…** and **Replace from File…**, and the collectors with their switches.
