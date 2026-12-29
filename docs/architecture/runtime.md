# Runtime

The host that runs Pi Durable in each space, the TypeScript core it runs, where state lives, which models run what, and how failures are handled. Platform specifics are in [Platforms](platforms.md); what else runs on the server is in [Server](server.md).

## One core, one host

The agent code is one TypeScript core: the extensions for orchestration, routines, memory and the vault layer, approvals, codemode, MCP, web, SSH, and artifacts. It is built into **one platform-neutral bundle**, precompiled to QuickJS bytecode. It runs inside **`divergent-host`**, a Rust crate that owns a QuickJS VM on its own thread and implements the host contract ([Platforms](platforms.md#the-host-contract)). The server runs one such process per space, the same on Linux and macOS.

| | On the server, per space |
| --- | --- |
| Storage | The runtime store, vault and datasets, encrypted under the space key ([Vault](vault.md#how-the-vault-is-stored)) |
| Secrets | The person's own keys in the space's secret store; shared keys from the server's ([Secrets](trust.md#secrets)) |
| Tools | Web, HTTP MCP, SSH, a Tasks provider, the vault; and what the person's devices serve ([Device tools](server.md#device-tools)) |
| Wake-ups | Its own timers, webhooks and MCP notifications |
| Codemode | A native QuickJS runtime per script, on its own thread ([Platforms](platforms.md#the-host-contract)) |

The core is one build, embedded as bytecode in the server, so the core and Pi always ship at matching versions. The apps update apart from it, over a versioned protocol ([Client protocol](server.md#client-protocol)).

## The host

- **One VM and one Harness per space**, the only writer of its runtime store; vault files are written only through the vault layer ([Vault](vault.md#the-vault-layer)). The Harness opens when the space is unlocked and `resume()`s whatever was due or running, so a crash, an update, or a power cut is a pause, not a loss.
- **Devices are its clients**, each over its own tunnel, all with the same standing. Every entry point goes to the space: the composer, notification actions, Quick Ask on the Mac, share drafts, and Talk (a finished transcript, or the Realtime model's `ask_pi` as `voice-ask`). Each carries a request ID, so a retry never doubles.
- **Device tools** run on a device under its own OS permissions. They decide no policy: approval happened on the space's gate, and for always-ask tools the device checks it ([Device tools](server.md#device-tools)).
- **Webhooks** arrive at one loopback listener of the server, which hands each to its space ([Event sources](routines.md#event-sources)).
- Telemetry goes through `pi-telemetry` (IDs only, no content), and stays on the server.

### The Node dev host

A Node dev host runs the same core for **development and tests only**. It implements the same host contract (SQLite storage, keys from a local file substituted only on allow-listed hosts, a codemode sandbox) and serves the client protocol over a local WebSocket to its CLI and test suites, along with webhooks for event routines. It has no encryption at rest and no tunnel, so it never holds anyone's real data, and released apps never connect to it. Everything the app needs, including minting a Talk session secret, is an agent operation in the client protocol, not a dev-host endpoint.

## State

| State | Where |
| --- | --- |
| Thread, orchestrator runs, worker conversations | Durable conversations |
| `app.tasks` (every task: role, brief, schema, status, reports) | Document on the Thread |
| Routines | `app.routines` doc + one sleeping task each |
| Reminders due soon | Sleeping tasks; also mirrored on phones and tablets ([Reminders](server.md#reminders)) |
| Facts, notes, skills, assets | The vault; a derived index in its `.divergent/` ([Vault](vault.md)) |
| Datasets (`data/*.sqlite`) | The vault's private `data/` ([Private datasets](vault.md#private-datasets)) |
| Pending vault writes | Outbox entries, committed with the run that made them, until the materializer writes the files ([Vault](vault.md#the-vault-layer)) |
| Artifacts | `app.artifact` docs |
| Approvals | Parked `beforeTool` gates + signals; cards and actionable notifications |
| Usage and cost | `pi.usage`; the cost of each call also in the manager's ledger ([Budgets](administration.md#budgets)) |
| Provider and service keys | The space's secret store (own), the server's (shared) |

Everything but the vault and the keys lives in the runtime store, the one SQLite file the Harness writes. Devices hold a [cache](devices.md#the-cache) of what they show, and nothing in it is ever merged back.

## Layering rules

The core imports no platform module; all platform access goes through the host contract. The UI imports only the
app's native module and NSH. `divergent-host` imports nothing of the app, and nothing that exists only on one operating system outside the module for it.

## Models and tiers

Model providers: **OpenAI, OpenRouter and DeepSeek** through `pi-ai`, called by the space; plus a device's own **on-device model** for the `local` tier ([Platforms](platforms.md#the-local-model-tier)).

Roles pick a **tier**; **Settings → Answer Quality** sets every chat tier at once ([Presets](#presets)), and **Settings → Advanced → Models** maps each to a model, among those [the administrator allows](administration.md#models). Routing is a fixed table over the shape of the work, never a judgment from the task text. No tier is hard-wired to a provider.

| Tier | Used by | Example mapping |
| --- | --- | --- |
| `fast` | Orchestrator, quick lookups, simple routine runs | DeepSeek flash-class, or a fast OpenAI model |
| `smart` | Research, planning, coding, homelab work | A frontier model via OpenRouter or OpenAI |
| `cheap` | Compaction summaries, memory flush, `stow`, summaries of long answers in notifications, `local` work where there is no on-device model | A small model |
| `local` | Note title and tag suggestions, nothing else | The on-device model of the device the note is open on, where there is one (the Mac, and an iPhone or iPad with Apple Intelligence); otherwise the `cheap` tier |
| `classifier` | Routine screening and auto-approval review. A "worth telling the user?" screen on the report path is deferred ([Report routing](orchestration.md#report-routing)). | A [System One model](#system-one-models) such as Jev, through OpenRouter; otherwise a small chat model |
| `voice` | Talk's opt-in **Live Conversation** mode on the iPhone only (audio goes from the device to OpenAI with a short-lived session secret the space mints). Talk's default mode uses on-device speech recognition and the tier of an ordinary message. | `gpt-realtime-2.1` (OpenAI Realtime) |

**Thinking follows the tier.** The `fast` tier thinks at a low level and `smart` at a medium one; `cheap`, `classifier` and `local` don't think. A setup in the [model catalog](#the-model-catalog) can set its own level instead. The provider clamps the level to what its model offers, and a model that cannot think answers without it. The Thread shows the thinking as **Thought process** steps ([Narration and answers](orchestration.md#narration-and-answers)).

**Defaults follow the keys there are.** A chat tier (`fast`, `smart`, `cheap`, `classifier`) with no choice of the person's runs on the administrator's default for it, when there is one; else on the first allowed setup the [model catalog](#the-model-catalog) offers it from the preferred provider, or from the next one with a key. The `classifier` tier first looks for a provider with a key whose default for it is a [System One model](#system-one-models), and only then follows that order. The person's own key for a provider is used before the shared one. A tier choice you save wins while it is allowed, until you choose a [preset](#presets). A message whose tier has no usable key is not admitted: the Thread explains who can add one instead of starting a run that cannot answer.

### System One models

A **System One model** is not a chat model. It takes a state (named pieces of data) and typed questions about it, and returns typed answers, each with how probable it is. It writes no text, never thinks and has no output cap, so a yes-or-no check costs a fraction of a chat call.

- **Only the `classifier` tier runs on one.** The other tiers' requests are chats, which it can't answer: a System One model saved for one of them counts as no choice.
- **It is asked one yes-or-no question.** The question and what each answer means go into the question's instructions. What is judged goes into the state under names that say what it is, with untrusted text fenced as untrusted, and never into the instructions. The state stays within about 32,000 bytes, beyond which these models get slower and less accurate; longer texts are cut, and say so.
- **How sure it must be is the caller's rule**, in code: [review](trust.md#policy-matrix) and [screening](routines.md#screening) each have their own. Probabilities differ between versions of a model, so the catalog names a fixed version, never a moving alias.
- **A chat model stands in** where a provider has no System One model, or where you choose one. It answers the same question with YES or NO, and is told to say NO when unsure; anything but a bare YES is a no.
- Its calls count in usage and the [budgets](#cost-controls) like any other.

### Presets

**Answer Quality** is one choice over the four chat tiers:

- **Balanced**, with nothing saved: every tier follows its default, as above.
- **Best Answers** and **Lowest Cost**: every tier runs on the setup the [model catalog](#the-model-catalog) names for that preset, from the
  provider its default would use. A tier the catalog names none for keeps its default.
- **Custom**: shown once you save a model for a tier yourself. Choosing a preset again clears those choices.

### The model catalog

The **model catalog** is a curated file the server carries. It has two parts, headed by a version number and an `updated` time (UTC, to the second):

- **Models**, per provider: each model's name as Settings shows it, its maker when the provider is a gateway (OpenRouter), its context window, its output cap and its price per million tokens (input, output, cache read and cache write). A [System One model](#system-one-models) is marked as a classifier and has no output cap.
- **Tiers**: for each chat tier and provider, the **setups** the tier offers, in order, the first being its default, and which of them **Best Answers** and **Lowest Cost** use ([Presets](#presets)). A setup is one of the provider's models, optionally with its own thinking level and, on OpenRouter, the upstream **providers** that may serve it. One model can appear in several tiers with different setups, for example thinking low on two fast providers in `fast` and thinking high on another in `smart`.

The rules:

- **`pi-ai` calls the models; the catalog chooses them.** `pi-ai` knows how to reach every model it lists: its API, endpoint, thinking levels and compatibility rules. The catalog never describes any of that. A model `pi-ai` doesn't know yet names a **base**, a model `pi-ai` knows that it is called like, so a model a provider has just released can be offered before `pi-ai` lists it. The catalog's prices, limits and names take the place of `pi-ai`'s. A long-context price step stays `pi-ai`'s. Prices feed usage and the [budgets](#cost-controls), so a price fixed in the catalog is fixed in the daily cap too.
- **A setup's providers are a strict route.** OpenRouter tries them in the order given and no others; if none can serve the request, the request fails rather than moving to a provider with another price or quality. A setup without providers leaves the choice to OpenRouter. A provider name can carry OpenRouter's variant suffix (for example a quantization or a spot pool).
- **System One models are for the `classifier` tier.** No other tier offers one, and its setup is the model alone, with no thinking level and no providers. After it, the tier offers the `cheap` tier's chat models.
- **A tier with nothing from a provider falls back.** `classifier` falls back to `cheap`, then `fast`; `cheap` and `smart` fall back to `fast`, all within the same provider. Every provider the catalog lists models for offers `fast` something, so every tier reaches a model. A provider the catalog lists no models for offers nothing.
- **Settings offers only the tier's setups.** A tier's page in **Settings → Advanced → Models** shows **Default**, then what the tier offers from one keyed provider at a time, each with its thinking level and providers, with a search over names, ids, makers and providers ([Design](../DESIGN.md#navigation-and-settings)). A saved choice is a model, and it runs with the tier's setup for that model. A saved choice the tier stops offering keeps working with the tier's own thinking level and no route, because `pi-ai` still knows it. Its page shows it, checked, until you choose something else.
- **OpenRouter is curated like the others.** It serves several hundred models. The catalog offers a few, chosen by hand, and leaves out free and confidential-compute copies, routers whose price is unknown in advance, and image or audio models. A moving alias (an id that OpenRouter points at a maker's latest model) can be offered; its price is the current target's and changes when the target does.
- **A daily sync keeps the data current; people keep the choices.** A scheduled job reads [models.dev](https://models.dev) and updates each listed model's prices, context window and output cap. A short list of fields stays as written where the provider's own documentation disagrees (DeepSeek documents its output cap as 384K), and so does a System One model that models.dev doesn't list. Which models are listed, their names and makers, and what each tier offers change only by hand. When anything changes, the job moves `updated` forward and opens one pull request whose description lists every change. Recent upstream models the catalog lacks, and listed models upstream no longer has, go into the report. The new ones also go into one open issue that the job keeps current and closes once nothing is missing. It reports OpenRouter models only from makers the catalog already lists there, and marks a model `pi-ai` doesn't know yet as needing a base.
- **A check guards every change.** Every pull request that touches the catalog runs a check: the file reads, no model is listed twice, every model has a name, limits and a complete price, the pinned `pi-ai` knows every model or its base as the kind the catalog says it is, only the `classifier` tier offers System One models, every setup names one of its provider's models at most once per tier with a known thinking level, every preset names a setup its tier offers, only OpenRouter setups name providers, every listed model is offered by some tier, and every provider with models offers `fast` something. If anything else in the file changed, `updated` must be later than before.
- **Later**: a server fetches a newer catalog without an update ([Open questions](../ARCHITECTURE.md#open-questions)).

### Providers and keys

Keys are of two kinds. **Shared keys** are the administrator's, entered in **Administration → Models and Keys** and used by every space within its [budget](administration.md#budgets). **Own keys** are a person's, where the administrator allows them, entered in **Settings → AI Service** or **Settings → Advanced → Keys**, kept in their space and used by it alone. Either is typed on a device and goes straight to where it is stored ([Secrets](trust.md#secrets)). A model key is tried at once with a small request to its provider, from the server and at no cost. Only one the provider knows is kept: when it is refused, or the provider can't be asked, Settings says why and the key before it stays. A key whose account has no money left, or reached a limit, counts as known.

| Provider | Group | Unlocks |
| --- | --- | --- |
| OpenAI | Model Keys | Chat tiers; the `voice` tier (Talk's **Live Conversation** mode); OpenAI TTS for Read aloud |
| OpenRouter | Model Keys | Chat tiers |
| DeepSeek | Model Keys | Chat tiers; DeepSeek search for `web_search` and DeepSeek Fetch for `web_fetch` |
| Brave | Service Keys | Brave search for `web_search` |
| Amap | Service Keys | The built-in Amap MCP server (places and routes) |

Brave and Amap are the built-in services. Web search uses Brave or DeepSeek search, whichever key exists. Without an OpenAI key, Read aloud uses the system voice and Talk has only its default on-device mode.

## Cost controls

- Routines can have a **zero-model check** and a **classifier screen** before any chat model runs. Both are optional. A screen costs one classifier call each time it runs: after a check returns data, or at every firing when there is no check.
- **Small orchestrator context**: few offered tools (codemode + typed actions); MCP tools deferred behind `tool_search`; workers start fresh per task.
- **Prompt-cache discipline**: stable prefixes, volatile data in turn notes ([Memory](memory.md#prompt-cache-discipline)).
- **On-device jobs**: note title and tag suggestions cost nothing where the device has a model.
- **Budgets** (**Settings → Spending**), from `pi.usage`, which also gives cost by day, month, bot and model:
  - A **step limit** per role ([Roles](orchestration.md#roles)).
  - A **daily cap for routines**, off by default and counting every bot. These are a person's own limits, below the administrator's, which are hard ([Budgets](administration.md#budgets)). The daily meter counts usage since the first recorded cumulative usage of the local day; turning the cap on starts that baseline then. At the cap, new unattended model runs (routines and events) are skipped, while a check that finds something and posts a text still does, since it costs nothing; attended runs still run, and the Thread shows a budget notice card.
  - A **monthly cap per routine**, $5 until you choose another. It counts the routine's own runs. Crossing it pauses that routine with a card. It stays paused until you resume it, also when a new month starts; resuming it in the same month takes a higher cap.
  - Away mode's optional **spend cap** ends away mode when it is reached, and unattended work then asks again ([Away mode](trust.md#away-mode)).
  - These caps stop new work only; they cannot stop costs a run has already started. The administrator's budget is checked before every model call.
- Per-service rate limits and monthly quotas are enforced in the host's fetch, next to secret substitution.

## Failure policy

Pi Durable handles crash recovery. We add the policy:

| Failure | Behaviour |
| --- | --- |
| The space crashes, or the server updates | It starts again, still unlocked ([Locked and unlocked](server.md#locked-and-unlocked)), and the Harness `resume()`s. Replay-safe tools rerun, unsafe ones report "interrupted". Routines due meanwhile `coalesce` or `skip`. |
| The machine restarts or loses power | The same, once a device of the person unlocks the space |
| A device disconnects mid-run | Nothing changes for the run. A device tool it was running returns `unavailable`, or its result when the device comes back within a minute; one that changes something is never sent twice |
| A device tool is unavailable (no device, off, no OS permission) | The call returns `unavailable`; the run carries on without it ([Device tools](server.md#device-tools)) |
| Provider outage (5xx, 429, network) | Silent: no attempt spent and no failure shown. Back off 90 s → 3 m → 5 m → 10 m → every 15 m, with no time limit. The Thread shows "Waiting for model". |
| Billing or quota refusal, or the same 4xx three times | The run ends with a visible failure in the Thread and **Try Again** ([App](app.md#when-a-run-fails)); a task ends `failed` with the reason |
| The budget is used up | The run goes on with the economy model or ends with what was reached, by the administrator's choice ([Budgets](administration.md#budgets)) |
| A tier has no usable key | The message is not admitted; the Thread explains the setup |
| Model ends after tool results without answering | Hidden "continue" up to 3×, then fail visibly. Never save an empty answer. |
| Step limit reached | The run ends with an inline failure offering **Continue**, which runs again on the context as it is with a fresh step budget |
| A task stops making progress | The runtime watchdog marks it `blocked` with the reason; it shows under **Blocked** on the Tasks screen |
| Storage error | The Harness closes and reopens; if it keeps failing, the manager restarts the space and tells the administrator |
| Unhandled promise rejection | Caught by the host's rejection tracker, logged and reported to telemetry, never silent |
