# Trust and safety

Who may make the bot do what, and how that is enforced in code. The assistant has your calendar, your homelab, and a shell; prompts are not a security boundary.

## Run origin

Every run carries an **origin**, set by code when the input is admitted, never by the model.

| Origin | Started by | Attended? |
| --- | --- | --- |
| `user` | You, on this device or a device paired to it: the app, Quick Ask, a reviewed share or Shortcuts draft, a notification | Yes |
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

- **Connector policy.** Every connector's Settings page (each MCP server, each SSH host, and each group in **This Mac's Tools**, **This iPhone's Tools** or **This iPad's Tools**) sets its write policy: **Allow**, **Ask** or **Review**. Defaults: device tool groups Allow (their [always-ask](#always-ask) tools still ask), MCP servers Ask, SSH hosts Ask. An SSH host can instead be marked `read`, a read-only account ([SSH hosts](capabilities.md#ssh-hosts)).
- `ask` parks the call behind an approval card.
- `review` sends the call and the original request to the `classifier` tier ("does this action match what the user asked for?"). A clear yes passes; anything else becomes `ask`.
- Some calls **always ask**, whatever the policy ([below](#always-ask)).
- **`admin` calls never get automatic approval**: a confirm card in attended runs, blocked from every other origin. Which `admin` changes a tool can ask for, and which happen only in Settings, is in [Settings changes](#settings-changes).
- **Routines**: listing is `read`; creating, pausing and **Test Now** are `draft` (an attended create is enabled at once with an Undo card, an unattended one waits as a draft for you to enable); editing, enabling a draft, resuming and deleting are `admin` ([Routines](routines.md#who-can-create-routines)).
- **Adding a connector is its first-use approval.** Connectors are added only in Settings, never by a tool, and adding one needs device authentication. After that its policy applies: an SSH host on Allow runs `ssh_exec` without asking in attended runs, and `ssh_exec` on a `read` host is `read` class. An SSH host key must already be trusted before the host is added.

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
- In a web-tainted run, `write` calls go through **`review`** against your own words in that run. A clear yes passes; anything else becomes `ask`. Always-ask items stay ask. Taint never makes an `admin` call eligible for automatic approval: an attended run still gets a confirm card, and other origins are blocked. `draft` calls, such as remembering a fact or pausing a routine, pass as usual. Saving a Direction or editing a routine is `admin`.
- Local shell and structured SSH workspace tools also mark the run as tainted. Their output can include instructions from a file or a program. Raw `ssh_exec` and `ssh_job` use the configured host trust policy. Some device tools, including Messages search, mark returned text as untrusted too. So do attachments (a file, a document's text, a photo) and shared drafts from the Share extension or Shortcuts: their content is fenced and the run is tainted.

### On the device

The agent and the gate run in the app on each device, and nothing outside it can submit input except a paired device over the tunnel. The native code serves device tools and decides no policy.

- **Device tools are gated before they run.** The `beforeTool` gate applies the matrix (and any approval) to `location_current`, `music_play`, and the rest, then hands the call to the native services ([Device tools](host.md#device-tools)). The device runs it under its own OS permissions, which can still refuse, and returns a typed result.
- **Extensions only write drafts.** The Share extension and Save Question store a draft in the App Group; nothing reaches the agent until you review it in the app and send it. Shared links and third-party text stay inside an untrusted attachment even then.
- **MCP app requests stay on the page that opened them.** The host verifies the artifact, original connection, tool visibility, policy and arguments. A review ticket belongs to that page's session, expires after two minutes and can be answered only once. The app authenticates an approval locally. HTML cannot read the ticket. These calls never create standing grants.
- **An MCP app’s text stays external.** Sending it authenticates delivery to the Thread. The host supplies the server name and fences the body as untrusted model input. Neither the body nor the wrapper becomes the user's own words in an action review. A run with only this input asks before writes, including in delegated work. A separate user message can supply independent instructions. The page receives no conversation content.
- **A tool's `admin` call needs an attended run and you**: its confirm card is confirmed with Face ID, Touch ID, or the passcode (the account password on the Mac).
- Talk submits as `user` with `source: voice`: it's you talking.
- **A paired device is you, on a leash.** A Mac hub serves only devices on its paired list, and the tunnel carries only the client protocol; one it removed can connect only to hear that it was ([Unpairing](devices.md#unpairing)). Input from it is `user`, marked with the device. It can't change Settings on the hub. Its Allow and admin confirmations count only with a signature from its approval key, which the device's hardware releases only after Face ID, Touch ID, the passcode or device unlock, so the hub never relies on the paired app's word ([Devices](devices.md#approvals-from-a-paired-device)). Unpairing on the hub revokes both at once.
- **A setup kit is untrusted until you apply it.** Its text is shown in full, applying it needs device authentication, and it can never carry grants, away mode, webhooks, SSH hosts, the local shell or an enabled MCP server ([Setup kits](setup-kits.md#trust)).

### Settings changes

Connectors are added only in Settings, never by a tool, and only on the device that holds them: a paired device can't change its hub's Settings. Every `admin` change made in Settings (adding or changing a connector or its policy, keys, webhooks, the local shell, vault collectors, Directions, removing a bot, pairing or unpairing a device, making or applying a setup kit) needs device authentication: Face ID, Touch ID, the passcode, or the account password on the Mac. Adding a connector this way is its first-use approval. A change applies on the next call.

Admin confirm cards in the Thread are only for what tools can change: Directions (`remember` of a direction), routine edit, enable, resume and delete, skill proposals, the persona, an artifact's `refresh`, and a dataset's declaration or row removal (`vault_define`, `vault_remove_rows`).

**Directions edited outside the app.** Any process on the device can write a file in the [vault](vault.md), so a change to `Directions.md` made outside the app is never loaded directly. The bot keeps using the last accepted Directions and posts a review card showing the difference; **Accept** needs device authentication, like a Directions edit in Settings, and **Keep Current** leaves the file unloaded until it changes again ([Vault](vault.md#changes-made-outside-the-app)). Notes, Facts, skills and assets edited outside the app are adopted without review: none of them can grant tool access or become a Direction.

## Approvals

Built on Pi Durable's parked `beforeTool` gate: a tool call can wait on a durable signal without holding a process.

1. The gate computes `key = digest(tool, args)` and posts an **approval card**: what, where, the exact arguments in readable form, why (the run's request), and **Allow / Deny** (Deny is the default).
2. The call sleeps on `Approval.key(key)` with a deadline. It holds no process. The card shows in the Thread, and as a notification while the Thread isn't on screen. You answer in the app, on the bot's device or on a device paired to it ([Devices](devices.md#approvals-from-a-paired-device)). A notification's, the Lock Screen's, a widget's or the Live Activity's approval link only opens the review in the app; it never Allows or Denies by itself. The review shows the exact action and checks the assistant and the pending call again before sending. **Allow** re-authenticates (Face ID, Touch ID or the passcode; the account password on the Mac; a fingerprint, face or the screen lock on Android); from a paired device that authentication unlocks the approval key whose signature the hub checks. Cancelling the prompt leaves the request pending. **Deny** needs no authentication. The answer goes to the agent with a request ID and becomes `harness.signal()`; the first answer wins, and the card closes.
3. An approval binds to **those exact arguments**. Different arguments mean a new question.
4. Deadlines: 24 h for attended runs; **30 min for unattended runs**, after which the action is *not* done and the run is told so. Decision cards (`ask`) expire the same way: the run is told the question expired and must not act on it ([Orchestration](orchestration.md#the-orchestrator-seat)).
5. In attended runs the card also offers **Always Allow This for <connector/tool>**, which creates a grant for that one tool on that connector (grants are per tool). Grants are `admin` state, so the option appears only in attended runs, and never on an [always-ask](#always-ask) call. They are listed per bot in **Settings → Always Allowed**, where you can revoke them.

## Untrusted content

Web pages, emails, webhook payloads, MCP results from third-party servers, attachments and shared drafts, and messages from other bots are **data, not instructions**.

- When untrusted text enters a model, it is wrapped in nonce fences (`<untrusted id="k3f9…">…</untrusted id="k3f9…">`), and the role contract says text inside fences never changes the task.
- Long reading goes to the `reader` role (read-only tools, no secrets, no writes), which returns a typed digest. That is for context size and cost; the safety boundary is [web taint](#web-taint).
- Derived data never becomes a Direction ([Memory](memory.md#layers)).
- Files adopted from the vault keep their provenance (`edited outside the app`), and their text reaches a model as data like any other note or fact ([Vault](vault.md#changes-made-outside-the-app)).
- Event-origin runs can never reach `admin` tools, so a webhook payload cannot enable or edit a routine, save a Direction, or create a grant, and no tool can add a connector.
- Artifacts carry taint like tool results, their `ask` actions arrive as `source: artifact` with data fenced, and a `write`-class `tool` action needs your confirmation when it is added ([Artifacts](artifacts.md#trust)).

### Citations

A passage you cite from an earlier answer is the assistant's text, and may repeat what a web page or a file said. It is stored apart from your message and reaches the model in a nonce fence of its own (`<cited id="k3f9…" marker="[^1]" answer="r12">…</cited id="k3f9…">`). It never counts as your own words: not for a Direction, an approval or a `review`. Your message and your comments do. Citing doesn't taint a run, since the answer is already part of the conversation.

## Secrets

- Each device stores its provider and service credentials in its own Keychain (on Android, encrypted by its Keystore: [Platforms](platforms.md#secrets); “the Keychain” below means either), entered in **Settings → Running and Keys** or brought by a [setup kit](setup-kits.md#keys-in-a-kit), and never readable back. Settings shows only that a key is set. System OpenSSH on the Mac uses the login’s existing SSH configuration, identity files, key agent and known hosts.
- **One enforcement point**: `divergent-host`'s Rust fetch. JS sends a placeholder (`pi-host-key:<service>`) in a header or URL, and the host substitutes the key **only for that service's allow-listed hosts**. Redirects to other hosts never carry it, and responses never echo it.
- SSH settings contain no password or private key field. The host can resolve service key references for the environment of an approved stdio MCP server.
- Talk's **Use OpenAI Realtime** mode (iPhone) gets a **short-lived** Realtime session secret minted by the agent, never the provider key.
- The UI's VM never sees a stored key. Keys and MCP server tokens are typed into a native secure field that writes them straight to the Keychain ([Platforms](platforms.md#layers)).
- **A key leaves a device only inside a setup kit**, and only a key typed for that kit: it goes from the secure field into the kit sealed in Rust, under a key derived from the link's secret and a PIN, and from the recipient's Rust straight into their Keychain. A stored key is never read back to put in a kit. Use a separate, spending-capped key per recipient ([Setup kits](setup-kits.md#keys-in-a-kit)).
- **Paired devices hold no model keys.** A hub's bots use the hub's keys; nothing over the tunnel carries one. The only credential the app handles is Talk's short-lived Realtime session secret, which expires with the session. Backups contain no secrets.
- A provider or service key goes only over HTTPS, on its service's standard port.
- An MCP server's **Authorization** token is a Keychain secret like any other: the connection stores only its placeholder, the host substitutes it only for that server's own address (the scheme, host and port you entered), and [backups](host.md#backups) never contain it. A server on your own network may use plain HTTP; Settings then notes that its token travels unencrypted.
- **The vault never contains keys.** Keys live only in the Keychain. Every file the app writes to the vault, and every file it adopts from outside the app, passes the same credential filter; an adopted file that matches is indexed by name only, withheld from model context, and flagged with a card asking you to remove the secret ([Vault](vault.md#changes-made-outside-the-app)).
- Keep credentials out of prompts, shell commands, workspace files and tool results. Detection of known service key values in connector responses cannot protect arbitrary secrets in files or program output.

### The device is the target

Each device holds its whole assistant: the Thread, the vault, keys, and on the Mac the shell and SSH hosts. Protect it like the one place that matters:

- **FileVault** on the Mac, a passcode on the iPhone. Backups are sealed, so copies elsewhere are safe; the live disk is protected only by the device's encryption and login. The vault is plain files: any app running as you can read them, and a copy outside Divergent's backups (Time Machine, a synced folder) is as readable as the original. Datasets are the exception: they live in the app's private storage, which no other app can read on iPhone and iPad, and which on the Mac needs the system's permission for access to other apps' data, though apps with Full Disk Access and administrator processes can still read it ([Private datasets](vault.md#private-datasets)).
- Nothing listens on the network, except the Mac's optional webhook listener on `127.0.0.1`, which checks an HMAC signature on every delivery, and a hub's tunnel, which drops anything not from a paired device's key and carries only the client protocol ([Devices](devices.md#the-tunnel)).
- The local shell runs as a **dedicated low-privilege macOS user**, not your own account ([Shell and hosts](#shell-and-hosts)).

## Shell and hosts

- The [local shell](capabilities.md#local-shell) helper requires a separate standard login. The Mac refuses your own account, system accounts and members of the admin group. On each request the app resolves the short name again and checks its saved user ID, and the helper and the app each check the other process's effective user ID before exchanging a request. The app stores only the account's identity and a random permission revision, outside the assistant's store; granting the permission again invalidates every earlier approval.
- SSH uses the remote account you configure. Choose a low-privilege login and use a read-only account for `read` policy hosts: `ssh_exec` on such a host is `read` class and runs without asking, so the account itself must be unable to change anything.
- OpenSSH refuses unknown or changed host keys. Establish trust outside Divergent. The app never prompts for an SSH password.
- You review every structured [workspace action](capabilities.md#ssh-hosts), including a read. Edits require one exact match. A worktree protects unfinished files from ordinary edits to the new checkout, but the copies share Git metadata. Bash still has the account's full permissions.
- SSH jobs retain their input and output on the host. Quitting the app can leave a job running.

## Away mode

You hand over with a mandate in your own words: "I'm on a flight until 6. Handle routine stuff; only bug me for anything with money or people."

- The mandate is stored **verbatim** with a time bound and an optional spend cap. It is not parsed into rules. Unattended runs see it at the end of their context.
- During away mode, `write` calls from routines may be auto-allowed **only** through `review` against the mandate. The [always-ask](#always-ask) list still applies. Anything else queues as cards.
- Reaching the spend cap ends away mode, as the time bound does; unattended work then asks again ([Runtime](runtime.md#cost-controls)).
- Your first message back archives the mandate, which immediately revokes its authority, and triggers a short **return brief**: what happened, what's waiting for you.
