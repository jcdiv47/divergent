# Trust and safety

Who may make the bot do what, and how that is enforced in code. The assistant has your calendar, your homelab, and a shell; prompts are not a security boundary.

## Who can see what

The app shows this in **Settings → Privacy**, and before a person joins.

| | Your conversations, memory and files |
| --- | --- |
| **You**, on your devices | Everything |
| **Other people on the server** | Nothing |
| **The administrator**, in the app | Nothing; your costs, storage and device count ([What the administrator sees](administration.md#what-the-administrator-sees)) |
| **The relay** | Nothing; when devices are online, from where, and how much passes |
| **A stolen server, disk or backup** | Nothing without one of your devices or your recovery code |
| **The server while it works for you** | What it works on. Someone in full control of the machine could get at it by changing the software or reading its memory ([What this protects](server.md#what-this-protects)) |
| **The model provider** | Each request: the part of the conversation, memory and files the model needs |
| **A connected service** | What a tool sends it |

Only a [device note](devices.md#device-notes) is seen by none of them.

## Run origin

Every run carries an **origin**, set by code when the input is admitted, never by the model.

| Origin | Started by | Attended? |
| --- | --- | --- |
| `user` | You, on any of your devices: the app, Quick Ask, a reviewed share or Shortcuts draft, a notification | Yes |
| `worker` | A task's result delivered to the Thread | Inherits from the run that delegated it |
| `routine` | A schedule or watch you (or a run you attended) created | No |
| `event` | A webhook or MCP notification (email, **Later**) | No, and its payload is untrusted |
| `bot` | Another of your bots, in a handoff or a room | No |

A task inherits its origin from the run that created it. A worker started by an `event` run is an `event` worker. Any run on email content has `origin: event`: email is untrusted outside content. There is no email connector; email triggers are **Later**.

## Policy matrix

Applied by a `beforeTool` hook on every call (direct, or nested inside codemode), using the tool's [capability class](capabilities.md#capability-classes) and the connector's policy:

| Class | `user` (attended) | `routine` | `event` / `bot` |
| --- | --- | --- | --- |
| `read` | allow | allow | allow (results fenced) |
| `draft` | allow | allow | allow |
| `write` | connector policy: `allow` · `ask` · `review` | **ask** (unless away mode's `review` passes it, [below](#away-mode)) | **ask** |
| `admin` | confirm card | never | never |

- **Connector policy.** Every connector's Settings page (each MCP server, each SSH host, and each group of the device's tools in **Settings → What Bots Can Do**) sets its write policy. Settings names each by what happens: `allow` is **Go Ahead**, `review` is **Ask If Unsure** and `ask` is **Always Ask Me**. Defaults: device tool groups `allow` (their [always-ask](#always-ask) tools still ask), MCP servers `ask`, SSH hosts `ask`. An SSH host can instead be marked `read`, a read-only account ([SSH hosts](capabilities.md#ssh-hosts)).
- `ask` parks the call behind an approval card.
- `review` sends the call and the original request to the `classifier` tier ("does this action match what the user asked for?"). The original request is what you wrote in this run, and for a task what you had written when it was delegated or steered: never the assistant's brief. A clear yes passes: a [System One model](runtime.md#system-one-models) must be at least 90% sure, since a wrong yes acts without you and a wrong no only asks. Anything else becomes `ask`, also when the classifier can't be asked.
- Some calls **always ask**, whatever the policy ([below](#always-ask)).
- **`admin` calls never get automatic approval**: a confirm card in attended runs, blocked from every other origin. Which `admin` changes a tool can ask for, and which happen only in Settings, is in [Settings changes](#settings-changes).
- **Routines**: listing is `read`; creating, pausing and **Test Now** are `draft` (an attended create is enabled at once with an Undo card, an unattended one waits as a draft for you to enable); editing, enabling a draft, resuming and deleting are `admin` ([Routines](routines.md#who-can-create-routines)).
- **Adding a connector is its first-use approval.** Connectors are added only in Settings, never by a tool, and adding one needs device authentication. After that its policy applies: an SSH host on `allow` runs `ssh_exec` without asking in attended runs, and `ssh_exec` on a `read` host is `read` class. An SSH host key must already be trusted before the host is added.

### Always ask

This is the one always-ask list; other docs refer here. These calls ask in every run, whatever the connector's policy:

- SSH and local **workspace** tools: `ssh_read`, `ssh_edit`, `ssh_bash`, `ssh_worktree`, and the local `shell_*` tools (`shell_bash`, `shell_read`, `shell_edit`, `shell_worktree`). They also need a run you started: from any other origin they are blocked.
- `messages_send` and `shortcuts_run`.
- `calendar_update_event`.
- `health_query` and `photos_search`.
- `alarms_set` and `alarms_cancel`.
- MCP tool buttons on the Board, even for a tool with a read hint ([Artifacts](artifacts.md#trust)).
- Artifact views that add `write`-class tool actions (saving such a view asks once).

An always-ask call never offers **Always Allow This for …**, and it is never passed by `review`, away mode or a grant. Raw `ssh_exec` and `ssh_job` are not on this list: they follow the host's policy ([SSH hosts](capabilities.md#ssh-hosts)). Separately, `web_fetch` of a URL that came from neither you nor a search result asks in every origin, like a `write` call ([Web](capabilities.md#web)).

### Web taint

The gate tracks when an assistant has read content that someone else could have supplied. This affects which **actions** it can take next.

- A run becomes **web-tainted** when a `web_fetch` or `web_search` result enters it, directly or inside codemode. Code sets the flag from the tool, never from the model. A task inherits taint from the run that delegated it and passes it back with its report.
- **Your next message starts afresh.** It starts a new run, and what an earlier one read no longer taints it, though the text is still in the conversation: what you ask for next is your own request. A message you send while a run is at work joins that run and changes nothing. A run you didn't start, such as one on a worker's report, keeps the mark.
- In a web-tainted run, `write` calls go through **`review`** against your own words in that run. A clear yes passes; anything else becomes `ask`. Always-ask items stay ask. Taint never makes an `admin` call eligible for automatic approval: an attended run still gets a confirm card, and other origins are blocked. `draft` calls, such as remembering a fact or pausing a routine, pass as usual. Adding to a persona or editing a routine is `admin`.
- Local shell and structured SSH workspace tools also mark the run as tainted. Their output can include instructions from a file or a program. Raw `ssh_exec` and `ssh_job` use the configured host trust policy. Some device tools, including Messages search and a calendar list with invitations from others, mark returned text as untrusted too. So do attachments (a file, a document's text, a photo) and shared drafts from the Share extension or Shortcuts: their content is fenced and the run is tainted.

### On the server and on devices

The agent and the gate run in the space. Only devices on its [roster](devices.md#the-roster) can submit input, over the tunnel.

- **Every device of yours is you.** Input from any of them is `user`, marked with the device. What needs more than that needs a signature: Allow, admin confirmations and Settings changes count only when signed by the device's approval key, which its hardware releases only after Face ID, Touch ID, the passcode or device unlock ([Signed approvals](devices.md#signed-approvals)). Removing a device ends both at once.
- **Device tools are gated before they are sent.** The `beforeTool` gate applies the matrix (and any approval) to `location_current`, `music_play`, and the rest, then sends the call to a device ([Device tools](server.md#device-tools)). The device runs it under its own OS permissions, which can still refuse, and returns a typed result.
- **The device checks the riskiest calls itself.** For the device tools on the always-ask list it wants the signed approval for exactly this call, checked against the roster it verified itself. For others it trusts the space.
- **What the administrator turned off is off.** The gate refuses a tool the administrator made unavailable, and applies their **Always Ask Me** over a looser choice ([Administration](administration.md#tools)).
- **Extensions only write drafts.** The Share extension and Save Question store a draft in the App Group; nothing reaches the space until you review it in the app and send it. Shared links and third-party text stay inside an untrusted attachment even then.
- **MCP app requests stay on the page that opened them.** The space verifies the artifact, original connection, tool visibility, policy and arguments. A review ticket belongs to that page's session, expires after two minutes and can be answered only once. The app authenticates an approval, and signs it. HTML cannot read the ticket. These calls never create standing grants.
- **An MCP app’s text stays external.** Sending it authenticates delivery to the Thread. The host supplies the server name and fences the body as untrusted model input. Neither the body nor the wrapper becomes the user's own words in an action review. A run with only this input asks before writes, including in delegated work. A separate user message can supply independent instructions. The page receives no conversation content.
- **A tool's `admin` call needs an attended run and you**: its confirm card is confirmed with Face ID, Touch ID, or the passcode (the account password on the Mac).
- Talk submits as `user` with `source: voice`: it's you talking.
- **A starter setup is untrusted until you join.** Its text is shown in full, and it can never carry grants, away mode, webhooks, SSH hosts, the local shell or an enabled MCP server ([Invitations](invitations.md#trust)).

### Settings changes

Connectors are added only in Settings, never by a tool, from any of your devices, or [shared by the administrator](administration.md#shared-connections) on their page, with its password. Every `admin` change made in Settings (adding or changing a connector or its policy, keys, webhooks, the local shell, vault collectors, sharing device data ahead of time, a persona, removing a bot, adding or removing a device, a new recovery code) needs device authentication: Face ID, Touch ID, the passcode, or the account password on the Mac. It is signed, and the space checks the signature. What runs on a Mac (the local shell, SSH through that Mac, local MCP programs, Shortcuts, Messages) is set up on that Mac, whose app keeps its own record of what you approved and serves nothing else. The administrator's changes follow the same rule ([Administration](administration.md#how-changes-are-made)). Adding a connector this way is its first-use approval. A change applies on the next call.

Admin confirm cards in the Thread are only for what tools can change: the persona (`remember` of a standing rule), routine edit, enable, resume and delete, skill proposals, an artifact's `refresh`, and a dataset's declaration or row removal (`vault_define`, `vault_remove_rows`).

**Standing rules are not a file.** Any process on a Mac can write a file in the [vault folder](vault.md#the-mac-mirror), so a bot's persona, which holds your standing rules, lives in the runtime store and changes only on the bot's page, by **Add** on a suggestion, by a confirm card, or with the starter setup you joined with. Notes, Facts, skills and assets edited outside the app are adopted without review: none of them can grant tool access or change a persona.

## Approvals

Built on Pi Durable's parked `beforeTool` gate: a tool call can wait on a durable signal without holding a process.

1. The gate computes `key = digest(tool, args)` and posts an **approval card**: what, where, the exact arguments in readable form, why (the run's request), and **Allow / Deny** (Deny is the default).
2. The call sleeps on `Approval.key(key)` with a deadline. It holds no process. The card shows in the Thread, and as a notification while the Thread isn't on screen. You answer in the app, on any of your devices ([Devices](devices.md#signed-approvals)). A notification's, the Lock Screen's, a widget's or the Live Activity's approval link only opens the review in the app; it never Allows or Denies by itself. The review shows the exact action and checks the assistant and the pending call again before sending. **Allow** re-authenticates (Face ID, Touch ID or the passcode; the account password on the Mac; a fingerprint, face or the screen lock on Android), which unlocks the approval key whose signature the space checks. Cancelling the prompt leaves the request pending. **Deny** needs no authentication. The answer goes to the agent with a request ID and becomes `harness.signal()`; the first answer wins, and the card closes.
3. An approval binds to **those exact arguments**. Different arguments mean a new question.
4. Deadlines: 24 h for attended runs; **30 min for unattended runs**, after which the action is *not* done and the run is told so. Decision cards (`ask`) expire the same way: the run is told the question expired and must not act on it ([Orchestration](orchestration.md#the-orchestrator-seat)).
5. In attended runs the card also offers **Always Allow This for <connector/tool>**, which creates a grant for that one tool on that connector (grants are per tool). Grants are `admin` state, so the option appears only in attended runs, and never on an [always-ask](#always-ask) call. They are listed per bot in **Settings → Advanced → Always Allowed**, where you can revoke them.

## Untrusted content

Web pages, emails, webhook payloads, MCP results from third-party servers, attachments and shared drafts, and messages from other bots are **data, not instructions**.

- When untrusted text enters a model, it is wrapped in nonce fences (`<untrusted id="k3f9…">…</untrusted id="k3f9…">`), and the role contract says text inside fences never changes the task.
- Long reading goes to the `reader` role (read-only tools, no secrets, no writes), which returns a typed digest. That is for context size and cost; the safety boundary is [web taint](#web-taint).
- Derived data never becomes part of a persona ([Memory](memory.md#layers)).
- Files adopted from the vault keep their provenance (`edited outside the app`), and their text reaches a model as data like any other note or fact ([Vault](vault.md#changes-made-outside-the-app)).
- Event-origin runs can never reach `admin` tools, so a webhook payload cannot enable or edit a routine, add to a persona, or create a grant, and no tool can add a connector.
- Artifacts carry taint like tool results, their `ask` actions arrive as `source: artifact` with data fenced, and a `write`-class `tool` action needs your confirmation when it is added ([Artifacts](artifacts.md#trust)).

### Citations

A passage you cite from an earlier answer is the assistant's text, and may repeat what a web page or a file said. It is stored apart from your message and reaches the model in a nonce fence of its own (`<cited id="k3f9…" marker="[^1]" answer="r12">…</cited id="k3f9…">`). It never counts as your own words: not for a persona, an approval or a `review`. Your message and your comments do. Citing doesn't taint a run, since the answer is already part of the conversation.

A [reply to a message of yours](app.md#replying-to-a-message) cites your own earlier words. Whose words a citation holds is read from the entry it names, never from what the device says: yours are fenced as `message="r11"` instead of `answer="r12"`, so they are never given as the assistant's. They count as little as any other citation: you asked for that then, and only what you write in the reply asks for anything now. A message from another bot or a room can't be cited.

## Secrets

- **Where they are.** Shared keys, and the tokens and keys of [shared connections](administration.md#shared-connections), are in the server's secret store, a person's own keys and connector tokens in their space's, under the space key ([Platforms](platforms.md#secrets)). Settings shows only that a key is set; none is readable back. Devices hold none. SSH through a Mac uses the login’s existing SSH configuration, identity files, key agent and known hosts, which stay there.
- **How they get there.** You type a key into a native secure field. The app's Rust sends it through the tunnel to the Rust side of the space, or of the manager for a shared key, which stores it. It is in no JavaScript, on neither side, and nothing of it stays on the device.
- **Shared keys and spaces.** A space's Rust gets a shared key from the manager together with a [reservation](administration.md#budgets), uses it for that request and keeps it only in memory. The agent core never sees it.
- **One enforcement point**: `divergent-host`'s Rust fetch. JS sends a placeholder (`pi-host-key:<service>`) in a header or URL, and the host substitutes the key **only for that service's allow-listed hosts**, a shared key only with a reservation. Redirects to other hosts never carry it, and responses never echo it.
- SSH settings contain no password or private key field. A local MCP program's key is entered on the Mac that runs it and kept in that Mac's Keychain.
- Talk's **Live Conversation** mode (iPhone) gets a **short-lived** Realtime session secret minted by the space, never the provider key.
- **Keys never travel on**: not to another person, another device, an invitation or the administrator. Backups hold a person's own keys only inside their sealed space, and never the shared ones.
- A provider or service key goes only over HTTPS, on its service's standard port.
- An MCP server's **Authorization** token is a secret like any other: the connection stores only its placeholder, and the host substitutes it only for that server's own address (the scheme, host and port you entered). A server on the home network may use plain HTTP; Settings then notes that its token travels unencrypted.
- **The vault never contains keys.** Keys live only in the secret stores. Every file the app writes to the vault, and every file it adopts from outside the app, passes the same credential filter; an adopted file that matches is indexed by name only, withheld from model context, and flagged with a card asking you to remove the secret ([Vault](vault.md#changes-made-outside-the-app)).
- Keep credentials out of prompts, shell commands, workspace files and tool results. Detection of known service key values in connector responses cannot protect arbitrary secrets in files or program output.

### The server is the target

The server holds everyone's assistant, and unlocked spaces are readable to whoever controls it. Protect it like the one place that matters:

- **Full-disk encryption** (FileVault on a Mac), system updates on, and an administrator account that isn't used for everyday work. Setup checks these and the administrator's status shows what is missing.
- **It is also a desktop.** The server's accounts keep other programs out, but a program someone gives administrator rights can do anything the machine can. Heavy or risky work belongs on another computer.
- **Nothing listens on the network** except each space's tunnel, which drops anything not from a device on its roster and carries only the client protocol. The webhook listener is on `127.0.0.1` and each space checks an HMAC signature on every delivery. [The administrator's page](administration.md#the-administrators-page), once it is turned on, is on `127.0.0.1` too, behind its password.
- **The server and its home network are closed to people's spaces**, but for what the administrator opens or shares; the administrator's own space reaches both, except Divergent's own ports ([Administration](administration.md#tools)).
- **No tool reaches the machine.** Spaces have no shell or files on it; codemode runs in a sandbox whose only capability is calling tools.
- **A Mac with a vault folder** has plain files any app running as you can read, and copies of it (Time Machine, a synced folder) are as readable. Datasets are never in it.
- The local shell runs as a **dedicated low-privilege macOS user**, not your own account ([Shell and hosts](#shell-and-hosts)).

## Shell and hosts

- The [local shell](capabilities.md#local-shell) helper requires a separate standard login. The Mac refuses your own account, system accounts and members of the admin group. On each request the app resolves the short name again and checks its saved user ID, and the helper and the app each check the other process's effective user ID before exchanging a request. The app stores only the account's identity and a random permission revision, on that Mac, outside the space; granting the permission again invalidates every earlier approval.
- SSH uses the remote account you configure. Choose a low-privilege login and use a read-only account for `read` policy hosts: `ssh_exec` on such a host is `read` class and runs without asking, so the account itself must be unable to change anything.
- OpenSSH refuses unknown or changed host keys. You trust a host's key when you add it, or on the Mac it is reached through ([SSH hosts](capabilities.md#ssh-hosts)). The app never asks for an SSH password.
- A space's SSH key is a secret like any other: it opens only the accounts you put its public half on, and removing it there ends its access.
- You review every structured [workspace action](capabilities.md#ssh-hosts), including a read. Edits require one exact match. A worktree protects unfinished files from ordinary edits to the new checkout, but the copies share Git metadata. Bash still has the account's full permissions.
- SSH jobs retain their input and output on the host. Stopping the task, the space or a Mac's app can leave a job running.

## Away mode

You hand over with a mandate in your own words: "I'm on a flight until 6. Handle routine stuff; only bug me for anything with money or people."

- You start it in **Settings → While You're Away**, on any device, with device authentication, since it lets routines act without you. Ending it needs none.
- The mandate is stored **verbatim** with a time bound, at most 31 days, and an optional spend cap. It is not parsed into rules. Unattended runs see it at the end of their context.
- During away mode, `write` calls from routines may be auto-allowed **only** through `review` against the mandate. The [always-ask](#always-ask) list still applies. Anything else queues as cards.
- Reaching the spend cap ends away mode, as the time bound does; unattended work then asks again ([Runtime](runtime.md#cost-controls)).
- Your first message back archives the mandate, which immediately revokes its authority, and triggers a short **return brief**, a card made without a model: which routines ran, what was done under the mandate, what was not done because nobody answered in time, and what still waits for you.
