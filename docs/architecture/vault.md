# Vault

Your knowledge lives in plain files you own: Markdown for text, SQLite files for tables, and ordinary image, audio and video files for assets. Together they are the **vault**: a folder you can see and edit, plus a private folder for [datasets](#datasets). Divergent manages both through one layer that indexes, validates and writes them, but the files are the truth: they stay in open formats any tool can read.

## Files over app

- **The vault is the source of truth for knowledge.** Directions, Facts, notes, skills and assets are files. The app keeps no second copy that could disagree with them, except the last accepted Directions while a change made outside the app awaits your review ([below](#changes-made-outside-the-app)).
- **Everything the app derives is disposable.** The search index, link graph and asset metadata live in `.divergent/` inside the vault and are rebuilt by scanning the files.
- **Open formats only.** Markdown with YAML frontmatter, SQLite files with their schema documented next to them, and standard media formats. No format that only Divergent can read.
- **Private where it matters.** Datasets hold bulk personal data (Health, Calendar, activity), so they live in the app's private storage, where the system keeps other apps out ([Private datasets](#private-datasets)). Everything else stays in the folder you edit.
- **The rebuild test.** Delete `.divergent/` and the [runtime store](#knowledge-and-runtime-state), keep only the vault and its private datasets, relaunch: every Direction, fact, note, skill, asset and dataset is back. A design change that fails this test is wrong.

## Knowledge and runtime state

The vault holds what you would want to keep if the app disappeared. Machinery stays in the runtime store, the device's Pi Durable SQLite store ([Runtime](runtime.md#state)).

| In the vault (files) | In the runtime store (Durable) |
| --- | --- |
| Directions, Facts, notes, skills | The Thread transcript and its archive |
| Assets: attachments you send, files the assistant saves | Tasks, routines, approvals, grants, away mode |
| Tabular personal data: datasets, in the vault's private `data/` | Artifacts and their revisions ([Artifacts](artifacts.md)) |
| | Usage, budgets, connector settings |

Artifacts stay in the runtime store because each one is revisioned, undoable app state with its own schema and logic. A vault-backed artifact is **Later**. A daily Markdown journal of each Thread, written into the vault as a read-only mirror, is also **Later**.

## Layout

```text
Divergent Vault/
  Jarvis/                          ← one folder per bot
    Bot.md                         ← frontmatter: the bot's stable id and name
    Directions.md
    Facts.md
    notes/2026-12 Trip plan.md     ← frontmatter: id, title, tags, created, source
    assets/2026/12/IMG_0412.heic
    assets/2026/12/IMG_0412.heic.md   ← sidecar: id, caption, source, EXIF, extracted text
  skills/morning-brief.md          ← every bot's; frontmatter: id, name, description; body: the procedure
  Import/                          ← drop CSV, JSON or SQLite files here to import them
  .divergent/
    index.sqlite                   ← derived; safe to delete
    journal/                       ← pending multi-file changes

Private (app storage, not in the folder above):
  data/
    spending.sqlite                ← a dataset, shared by the device's bots
    spending.md                    ← its declaration: tables and columns, then what it means
```

- **Stable IDs live in the files** (frontmatter, or the sidecar for an asset), never in the path. Renaming or moving a file keeps its links.
- **One folder per bot**, found by the `id` in its `Bot.md`, so renaming a bot's folder is harmless. Each bot reads and writes only its own folder and the shared `skills/`. The private `data/` is shared too: every bot can query every dataset by default ([Bots](bots.md#many-bots-one-harness)). Removing a bot moves its folder to the system Trash ([Bots](bots.md#many-bots-one-harness)).
- **Hidden items at the top of the vault are not part of it**: the layer's own `.divergent/`, the system's `.Trash/` (on iPhone and iPad a removed bot's folder waits there, shown in Files as Recently Deleted) and the Finder's `.DS_Store` are never indexed, counted or listed.
- **Directions.md** is Markdown prose. **Facts.md** is a list with one fact per line: `- [pinned] 2026-12-01 Prefers metric units ^f8k2`, where the tag is `pinned`, `aging` or `perishable until <date>` and the trailing block ID is the fact's stable ID ([Memory](memory.md#layers)).
- **Notes** are one Markdown file each. Their `tags` are a YAML list, `[travel, big ideas]`; one with an item a line, and plain text with commas or spaces between tags, are read too. A file added to `notes/` from outside becomes a note; the vault layer adds an `id` to its frontmatter on first import.
- **Skills** are one Markdown file each, in one folder for all bots. A skill file in a bot's own `skills/` folder is moved there at the next start; when its name is taken by another skill, the bot's name is added to it, and nothing is replaced. A Board template saved with a skill sits beside it as `<name>.template.json` ([Capabilities](capabilities.md#skills)).
- **Assets** keep their original format. The sidecar holds what the app learned about the file (caption, source, capture metadata, recognized text) so search never has to open the media itself.
- **Tabular data** goes in [datasets](#datasets): SQLite files in the private `data/` folder, each declared by the Markdown file beside it. Don't force tables into Markdown, and don't hide them in the runtime store.

## Where the vault lives

| Device | Location |
| --- | --- |
| Mac | A folder you choose during setup, by default `~/Library/Application Support/dev.divergent.app/Divergent Vault`. **Show in Finder** opens it. |
| iPhone, iPad | The app's Documents folder, visible in the Files app under **On My iPhone** (or iPad) **→ Divergent**. |
| Android | The app's private storage, which other apps can't read. |

The Mac's default is the app's own directory because macOS guards Documents, Desktop and Downloads: a vault there is unreadable until you allow it, on each Mac. A vault in `~/Documents/Divergent Vault` stays in use until you move its folder. Backups go to `~/Divergent Backups` by default, apart from the app's directory, so removing the app with its files leaves them.

Datasets are not in this folder; they live in the app's private storage ([Private datasets](#private-datasets)).

Each device has its own vault, as each has its own assistant. Divergent never syncs vaults. A vault in iCloud Drive or another synced folder would let two devices' assistants write the same files, so the Mac warns when the chosen folder is synced, and the iPhone and iPad keep the vault out of iCloud Drive. Syncing a vault between devices is **Later**.

## The vault layer

Everything the app and agents write goes through one layer. It is also where the management lives that a plain folder lacks.

- **Writes are intents first.** A tool call or Settings edit commits an outbox entry to the runtime store in the same transaction as the run that made it: the file's ID, path, the base hash it was edited from, and the new content. A materializer then writes the file and marks the entry done. Writing is idempotent, so after a crash or restart the pending entries replay without duplicates. Until an entry is written, reads see its content.
- **Safe file writes.** Each file is written to a temporary file in the same folder, flushed, then renamed over the original, so a reader never sees half a file. A change that spans files (renaming a note and rewriting its links) is recorded in `.divergent/journal/` first and completes as a whole after a crash.
- **Conflicts never overwrite.** If a file's hash no longer matches the base its edit started from, the app's version is saved beside it as `<name> (conflict <date>).md` and a card in the Thread points to both. A second copy on the same day gets a number, and so does a new note whose title another note of that month already has. The same rule applies to edits in Settings ([Memory](memory.md#notes)).
- **The index** (`.divergent/index.sqlite`) covers the visible folder only, never dataset rows. It records each file's ID, path, size, modification time and content hash, plus titles, tags, links and backlinks, a full-text index over Markdown and sidecars, and asset metadata. It is rebuilt from scratch when missing or when its format changes, and updated incrementally otherwise. Embeddings are **Later**.
- **Housekeeping.** Identical assets are found by content hash. Assets nothing links to are listed in Settings; the app never deletes them on its own. A dataset is checked against its declaration whenever its file changes ([Datasets](#datasets)).

## Changes made outside the app

You may edit the vault with any tool. Divergent notices and adopts the change, with rules that keep the trust model intact.

- **Detection.** A file watcher (with the platform's file coordination, so the app sees edits made through other apps and the Files app) reports changes while the app runs. Directions are also compared with the last accepted version when a window comes forward and before each request of a Thread. At launch the layer compares every file's size, modification time and hash against the index to catch changes made while it was closed.
- **Notes, Facts, skills and assets** edited outside the app are adopted on detection. The index records the source as `edited outside the app`, which the assistant sees as provenance. A deleted file is removed from the index; a renamed one keeps its ID.
- **Directions need your review.** A Directions change made outside the app is never loaded directly: any process on the device can write a file, and Directions are your standing rules ([Trust](trust.md#untrusted-content)). The bot keeps using the last accepted Directions and posts a review card showing the difference. **Accept** needs device authentication; **Keep Current** leaves the file as you wrote it and the card closed until the file changes again. Accept takes exactly the text the card showed: if the file changed since, a new card replaces it. A deleted `Directions.md` is a change like any other. The app's own edits (a Settings edit, `remember`, a suggested Direction) start from the last accepted Directions, never from the unreviewed file; while a change waits or was kept out, such an edit takes effect and is saved as a conflict copy. When there is no last accepted version (a fresh install on an existing vault, or the [rebuild test](#files-over-app)), `Directions.md` is loaded as written: the file you brought is your own.
- **Skills** edited outside the app are adopted, but a skill cannot grant tool access, so nothing about trust changes.
- **Secrets.** Every adopted file passes the same credential filter as the app's own writes ([Memory](memory.md#layers)). A file that matches is indexed by name only and withheld from model context, with a card asking you to remove the secret.
- **Malformed files** (unreadable frontmatter, a Facts line that doesn't parse) are left untouched and reported in **Settings → Vault**; the assistant sees the rest.

## Datasets

A **dataset** is a SQLite file in the vault's private `data/` folder with a Markdown file of the same name beside it. The Markdown file's frontmatter **declares** the dataset; its body says what the data means, for you and for the model.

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
| **Imports** | You drop a CSV, JSON or SQLite file into the vault's `Import/` folder, or share it to Divergent. The assistant reads its header and a few rows and proposes a declaration and column mapping with `vault_define`; once you confirm, code copies every row into the private dataset, without a model reading them. Your original file stays where it was. A row that doesn't fit the declaration refuses the whole import, naming the row and the field, before you are asked. Rows are named after the file's content, or by a column you map to `id`, so importing the same file twice changes nothing. A file is at most 10 MB and 50,000 rows. | The `vault_define` confirm card shows the tables, columns and sample rows, and how many rows already there it replaces; the approval covers that change as shown, so if the file, the declaration or the rows it replaces change before it is written, nothing is |
| **The assistant** | `vault_append` inserts or updates rows that fit the declaration ("log ¥80 for lunch"). It never runs SQL that writes. | `draft`, like writing a note |
| **You, outside the app** | **Export Copy…** writes a snapshot of the dataset (SQLite file and declaration) wherever you choose; edit it in any SQLite tool, then **Replace from File…** brings it back. Rows without a `source` get `outside`, and a table or column that no longer matches the declaration is reported in **Settings → Vault → Datasets**; the app stops writing that table until you fix it or confirm a new declaration. | Replacing needs device authentication |

**Changing a declaration.** `vault_define` creates a dataset or changes its declaration, and is `admin`: a confirm card in an attended run, blocked otherwise. A change can add tables and nullable columns. Renaming or removing a column, or changing its type, is done in an exported copy and then confirmed as a new declaration when you replace the dataset, so no tool can discard your data. Deleting rows is `vault_remove_rows`, also `admin`: its card shows the rows, and rows that change before they are deleted stay.

### Collectors

| Collector | Dataset | Rows | Needs |
| --- | --- | --- | --- |
| **Health** | `health.sqlite` | One row per day and metric, for the metrics `health_query` reads | iPhone or iPad, Health access |
| **Calendar** | `calendar.sqlite` | Past events: title, start, end, calendar, location | Calendar access |
| **Activity** | `activity.sqlite` | Each finished task and routine run: when, what, outcome, cost | Nothing; it reads the runtime store |

Each collector runs on the device whose source it reads, after the day ends, and starts off. Messages has no collector. Turning a collector on copies data that the system otherwise keeps behind a permission into a dataset; Settings says what it will collect before you confirm. Datasets stay in private storage, so this does not hand the data to other apps. Turning it off stops collecting and leaves the dataset in place.

### Private datasets

Datasets are the part of the vault most worth protecting: years of Health values, calendar history and activity, collected in bulk. So they stay ordinary SQLite files, but in storage the operating system keeps other apps out of.

| Device | Where | Who else can read it |
| --- | --- | --- |
| iPhone, iPad | The app's private Application Support folder, not shown in the Files app, with Data Protection *complete until first unlock* (encrypted until the device is first unlocked after a restart, readable to the app in the background after that) | No other app. |
| Android | The app's private storage, encrypted by the system | No other app. |
| Mac | The app's App Group container (`group.dev.divergent.app`), not the folder you chose | Another app must pass the system prompt for access to other apps' data. Apps you have given Full Disk Access, and anything running with administrator rights, can still read it. |

- **Your way in is Settings.** **Settings → Vault → Datasets** offers **Export Copy…** and **Replace from File…** for each dataset, and imports come in through `Import/` or the share sheet. There is no Show in Finder for private data.
- **Device backups.** On iPhone and iPad, the private folder is included in the device's own backup (encrypted backups keep it encrypted). On Android nothing of the app's is ([Platforms](platforms.md#decisions)). Deleting the app deletes its datasets: export them first. On the Mac, Divergent's sealed backups include datasets ([Backups and restore](#backups-and-restore)).
- **The assistant's access is unchanged**: `vault_query`, `vault_append` and collectors work on private datasets through the vault layer.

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
| `remember` | `draft` for a fact, `admin` for a Direction | Writes Facts.md or Directions.md through the outbox ([Memory](memory.md#layers)) |

Which roles are offered each tool is in [Orchestration](orchestration.md#roles). Raw access to the vault folder for shell tools is **Later**: the Mac's local shell runs in a separate macOS account that cannot read your vault, by design ([Capabilities](capabilities.md#local-shell)).

## Backups and restore

A backup seals the vault folder (without `.divergent/`), the private datasets and a snapshot of the runtime store into one archive ([Host](host.md#backups)). Restore writes the vault to a folder you choose, puts the datasets back in private storage, and rebuilds the index.

## Settings

**Settings → Vault** (in the This Mac / This iPhone / This iPad / This Android Device group) shows the vault's location and size, **Show in Finder** on the Mac, **Rebuild Index**, files the layer couldn't read, and unlinked assets. **Datasets** lists each dataset with its size and row counts, any mismatch with its declaration, **Export Copy…** and **Replace from File…**, and the collectors with their switches. On the Mac, **Move Vault…** moves the folder and its index together.
