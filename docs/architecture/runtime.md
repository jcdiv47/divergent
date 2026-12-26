# Runtime

The host that runs Pi Durable on each device, the TypeScript core it runs, where state lives, which models run what, and how failures are handled. Platform specifics are in [Platforms](platforms.md).

## One core, one host, every device

The agent code is one TypeScript core: the extensions for orchestration, routines, memory and the vault layer, approvals, codemode, MCP, web, SSH, and artifacts. It is built into **one platform-neutral bundle**, precompiled to QuickJS bytecode. It runs inside **`divergent-host`**, a Rust crate that owns a QuickJS VM on its own thread and implements the host contract ([Platforms](platforms.md#the-host-contract)). The app embeds it on every device, Mac, iPhone, iPad, and Android, and each device runs its own agent with its own bots ([Host](host.md)); a Mac hub also serves paired devices ([Devices](devices.md)).

| | Mac | iPhone, iPad | Android |
| --- | --- | --- | --- |
| UI | NSH window + menu bar | NSH app | NSH app |
| Storage | The runtime store (SQLite) in the app's data directory; the vault in a folder you choose ([Vault](vault.md#where-the-vault-lives)) | The runtime store in the app's container; the vault in the app's Documents folder | The same, in the app files dir |
| Secrets | Keychain | Keychain | Keystore |
| Tools | Device tools, Mac services (EventKit, Shortcuts, Messages, Music), process + files (local shell, stdio MCP), web, MCP, SSH | Device tools (location, calendar, reminders, music, Health, photos, maps, alarms), web, HTTP MCP | Web, HTTP MCP; device tools are **Later** |
| Wake-ups | The app stays running (Keep Running) | Foreground, a short background task while a run is busy, Background App Refresh | Foreground, a short foreground service while a run is busy |
| Codemode | A native QuickJS runtime per script, on its own thread ([Platforms](platforms.md#the-host-contract)) | The same | The same |

The core is one build, embedded as bytecode in every app, so the core, Pi, and the UI always ship at matching versions.

## The app

The NSH app runs the agent in process (the `divergent-native` module embeds `divergent-host`):

- **One VM and one Harness**, the only writer of the runtime store; the app writes vault files only through the vault layer ([Vault](vault.md#the-vault-layer)). The Harness opens at launch and `resume()`s whatever was due or running, so a crash, update, or power cut is a pause, not a loss.
- **The UI is a client of the agent in the same app.** The app's windows share one client and speak the client protocol through the native module ([Client protocol](host.md#client-protocol)). Every entry point goes to the agent: the composer, notification actions, Quick Ask on the Mac, share drafts, and Talk (a finished transcript, or the Realtime model's `ask_pi` as `voice-ask`). Each carries a request ID, so a retry never doubles.
- **Device tools** run in process under the device's own OS permissions. They decide no policy: approval happened on the agent's gate ([Device tools](host.md#device-tools)).
- On the Mac: the **webhook endpoint** (loopback only), Mac connectors, and two extra bindings, process spawning with pipes and scoped file access, for the local shell and stdio MCP servers. A LaunchAgent keeps the app running ([The Mac](host.md#the-mac)).
- Telemetry goes through `pi-telemetry` (IDs only, no content).

### The Node dev host

A Node dev host runs the same core for **development and tests only**. It implements the same host contract (SQLite storage, keys from a local file substituted only on allow-listed hosts, a codemode sandbox, system `ssh`, notifications) and serves the client protocol over a local WebSocket to its CLI and test suites, along with webhooks for event routines. `divergent-host` replaces it in the apps, and the apps never connect to it. Everything the app needs, including minting a Talk session secret, is an agent operation in the client protocol, not a dev-host endpoint.

## State

| State | Where |
| --- | --- |
| Thread, orchestrator runs, worker conversations | Durable conversations |
| `app.tasks` (every task: role, brief, schema, status, reports) | Document on the Thread |
| Routines | `app.routines` doc + one sleeping task each |
| Reminders due soon | Sleeping tasks; on iOS also mirrored as local notifications |
| Facts, notes, skills, assets | Files in the device's vault folder; a derived index in its `.divergent/` ([Vault](vault.md)) |
| Datasets (`data/*.sqlite`) | Files in the app's private storage ([Private datasets](vault.md#private-datasets)) |
| Pending vault writes | Outbox entries, committed with the run that made them, until the materializer writes the files ([Vault](vault.md#the-vault-layer)) |
| Artifacts | `app.artifact` docs |
| Approvals | Parked `beforeTool` gates + signals; cards and actionable notifications |
| Usage and cost | `pi.usage` |
| Provider and service keys | The device's Keychain |

Everything but the vault and the keys lives in the runtime store, the one SQLite file the Harness writes. All of it is on the device the agent runs on. Nothing syncs between devices.

## Layering rules

The core imports no platform module; all platform access goes through the host contract. The UI imports only the
app's native module and NSH.

## Models and tiers

Model providers: **OpenAI, OpenRouter and DeepSeek** through `pi-ai`, plus the device's **on-device model** (Apple Foundation Models on the Mac, and on an iPhone or iPad with Apple Intelligence) for the `local` tier ([Platforms](platforms.md#the-local-model-tier)). Every call is made by the agent on the device.

Roles pick a **tier**; **Settings → Answer Quality** sets every chat tier at once ([Presets](#presets)), and **Settings → Advanced → Models** maps each to a model. Routing is a fixed table over the shape of the work, never a judgment from the task text. No tier is hard-wired to a provider.

| Tier | Used by | Example mapping |
| --- | --- | --- |
| `fast` | Orchestrator, quick lookups, simple routine runs | DeepSeek flash-class, or a fast OpenAI model |
| `smart` | Research, planning, coding, homelab work | A frontier model via OpenRouter or OpenAI |
| `cheap` | Compaction summaries, memory flush, `stow`, `local` work where there is no on-device model | A small model |
| `local` | Long-answer notification summaries and note title and tag suggestions, nothing else | The device's on-device model where there is one (the Mac, and an iPhone or iPad with Apple Intelligence); otherwise the `cheap` tier |
| `classifier` | Routine screening and auto-approval review. A "worth telling the user?" screen on the report path is deferred ([Report routing](orchestration.md#report-routing)). | A small, fast model from any configured provider, mapped like the others |
| `voice` | Talk's opt-in **Live Conversation** mode on the iPhone only (audio goes from the device to OpenAI with a short-lived session secret the agent mints). Talk's default mode uses on-device speech recognition and the tier of an ordinary message. | `gpt-realtime-2.1` (OpenAI Realtime) |

**Thinking follows the tier.** The `fast` tier thinks at a low level and `smart` at a medium one; `cheap`, `classifier` and `local` don't think. A setup in the [model catalog](#the-model-catalog) can set its own level instead. The provider clamps the level to what its model offers, and a model that cannot think answers without it. The Thread shows the thinking as **Thought process** steps ([Narration and answers](orchestration.md#narration-and-answers)).

**Defaults follow the keys you have.** A chat tier (`fast`, `smart`, `cheap`, `classifier`) with no saved choice runs on the first setup the [model catalog](#the-model-catalog) offers it from the provider chosen on the welcome screen, or, when that provider has no key or offers the tier nothing, from the next keyed provider that does. A tier choice you save always wins, until you choose a [preset](#presets). A message whose tier has no usable key is not admitted: the Thread explains which key to add instead of starting a run that cannot answer.

### Presets

**Answer Quality** is one choice over the four chat tiers:

- **Balanced**, with nothing saved: every tier follows its default, as above.
- **Best Answers** and **Lowest Cost**: every tier runs on the setup the [model catalog](#the-model-catalog) names for that preset, from the
  provider its default would use. A tier the catalog names none for keeps its default.
- **Custom**: shown once you save a model for a tier yourself. Choosing a preset again clears those choices.

### The model catalog

The **model catalog** is a curated file the app carries. It has two parts, headed by a version number and an `updated` time (UTC, to the second):

- **Models**, per provider: each model's name as Settings shows it, its maker when the provider is a gateway (OpenRouter), its context window, its output cap and its price per million tokens (input, output, cache read and cache write).
- **Tiers**: for each chat tier and provider, the **setups** the tier offers, in order, the first being its default, and which of them **Best Answers** and **Lowest Cost** use ([Presets](#presets)). A setup is one of the provider's models, optionally with its own thinking level and, on OpenRouter, the upstream **providers** that may serve it. One model can appear in several tiers with different setups, for example thinking low on two fast providers in `fast` and thinking high on another in `smart`.

The rules:

- **`pi-ai` calls the models; the catalog chooses them.** `pi-ai` knows how to reach every model it lists: its API, endpoint, thinking levels and compatibility rules. The catalog never describes any of that. A model `pi-ai` doesn't know yet names a **base**, a model `pi-ai` knows that it is called like, so a model a provider has just released can be offered before `pi-ai` lists it. The catalog's prices, limits and names take the place of `pi-ai`'s. A long-context price step stays `pi-ai`'s. Prices feed usage and the [budgets](#cost-controls), so a price fixed in the catalog is fixed in the daily cap too.
- **A setup's providers are a strict route.** OpenRouter tries them in the order given and no others; if none can serve the request, the request fails rather than moving to a provider with another price or quality. A setup without providers leaves the choice to OpenRouter. A provider name can carry OpenRouter's variant suffix (for example a quantization or a spot pool).
- **A tier with nothing from a provider falls back.** `classifier` falls back to `cheap`, then `fast`; `cheap` and `smart` fall back to `fast`, all within the same provider. Every provider the catalog lists models for offers `fast` something, so every tier reaches a model. A provider the catalog lists no models for offers nothing.
- **Settings offers only the tier's setups.** A tier's page in **Settings → Advanced → Models** shows **Default**, then what the tier offers from one keyed provider at a time, each with its thinking level and providers, with a search over names, ids, makers and providers ([Design](../DESIGN.md#navigation-and-settings)). A saved choice is a model, and it runs with the tier's setup for that model. A saved choice the tier stops offering keeps working with the tier's own thinking level and no route, because `pi-ai` still knows it. Its page shows it, checked, until you choose something else.
- **OpenRouter is curated like the others.** It serves several hundred models. The catalog offers a few, chosen by hand, and leaves out free and confidential-compute copies, routers whose price is unknown in advance, and image or audio models. A moving alias (an id that OpenRouter points at a maker's latest model) can be offered; its price is the current target's and changes when the target does.
- **A daily sync keeps the data current; people keep the choices.** A scheduled job reads [models.dev](https://models.dev) and updates each listed model's prices, context window and output cap. A short list of fields stays as written where the provider's own documentation disagrees (DeepSeek documents its output cap as 384K). Which models are listed, their names and makers, and what each tier offers change only by hand. When anything changes, the job moves `updated` forward and opens one pull request whose description lists every change. Recent upstream models the catalog lacks, and listed models upstream no longer has, go into the report. The new ones also go into one open issue that the job keeps current and closes once nothing is missing. It reports OpenRouter models only from makers the catalog already lists there, and marks a model `pi-ai` doesn't know yet as needing a base.
- **A check guards every change.** Every pull request that touches the catalog runs a check: the file reads, no model is listed twice, every model has a name, limits and a complete price, the pinned `pi-ai` knows every model or its base, every setup names one of its provider's models at most once per tier with a known thinking level, every preset names a setup its tier offers, only OpenRouter setups name providers, every listed model is offered by some tier, and every provider with models offers `fast` something. If anything else in the file changed, `updated` must be later than before.
- **Later**: devices fetch a newer catalog without an app release ([Open questions](../ARCHITECTURE.md#open-questions)).

### Providers and keys

Every key is entered on the device and goes straight to the Keychain ([Secrets](trust.md#secrets)). The welcome screen and **Settings → AI Service** offer the three model providers; **Settings → Advanced → Keys** has every key, in two groups, **Model Keys** and **Service Keys**. A model key saved in AI Service is tried at once with a small request to its provider, and Settings says why one is refused.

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
- **On-device jobs**: notification summaries and note title and tag suggestions cost nothing where the `local` tier has an on-device model.
- **Budgets** (**Settings → Spending**), from `pi.usage`, which also gives cost by day, month, bot and model:
  - A **step limit** per role ([Roles](orchestration.md#roles)).
  - A **daily cap per device**, off by default and counting every bot. The daily meter counts usage since the first recorded cumulative usage of the local day; turning the cap on starts that baseline then. At the cap, new unattended model runs (routines and events) are skipped; attended runs still run, and the Thread shows a budget notice card.
  - A **monthly cap per routine**. Crossing it pauses that routine with a card. It stays paused until you resume it, also when a new month starts; resuming it in the same month takes a higher cap.
  - Away mode's optional **spend cap** ends away mode when it is reached, and unattended work then asks again ([Away mode](trust.md#away-mode)).
  - The caps stop new work only; they cannot stop costs a run has already started.
- Per-service rate limits and monthly quotas are enforced in the host's fetch, next to secret substitution.

## Failure policy

Pi Durable handles crash recovery. We add the policy:

| Failure | Behaviour |
| --- | --- |
| The app crashes, updates, or loses power | On the Mac, Keep Running starts it again; on iOS, the next launch. The Harness `resume()`s. Replay-safe tools rerun, unsafe ones report "interrupted". Routines due meanwhile `coalesce` or `skip`. |
| iOS suspends the app mid-run | A background task gives the run about 30 s; then it pauses and resumes on the next launch or refresh ([Notifications](host.md#notifications)) |
| A device tool is unavailable (off, no OS permission) | The call returns `unavailable`; the run carries on without it ([Device tools](host.md#device-tools)) |
| Provider outage (5xx, 429, network) | Silent: no attempt spent and no failure shown. Back off 90 s → 3 m → 5 m → 10 m → every 15 m, with no time limit. The Thread shows "Waiting for model". |
| Billing or quota refusal, or the same 4xx three times | The run ends with a visible failure in the Thread and **Try Again** ([App](app.md#when-a-run-fails)); a task ends `failed` with the reason |
| A tier has no usable key | The message is not admitted; the Thread explains the setup |
| Model ends after tool results without answering | Hidden "continue" up to 3×, then fail visibly. Never save an empty answer. |
| Step limit reached | The run ends with an inline failure offering **Continue**, which runs again on the context as it is with a fresh step budget |
| A task stops making progress | The runtime watchdog marks it `blocked` with the reason; it shows under **Blocked** on the Tasks screen |
| Storage error | The Harness closes and reopens; if it keeps failing, the app restarts it |
| Unhandled promise rejection | Caught by the host's rejection tracker, logged and reported to telemetry, never silent |
