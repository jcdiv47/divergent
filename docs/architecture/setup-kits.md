# Setup kits

A **setup kit** prefills a new assistant: the model provider and tiers, optionally a key, Jarvis's persona and Directions, more bots, skills and routines. You make one on your device and send it as a link or a QR code; the person who opens it starts with that setup in one step, then changes anything they like. A kit sets up the recipient's own assistant on their own device; it never connects it to yours ([Devices](devices.md)). It is also how you set up your own iPhone from your Mac.

## What a kit holds

A kit is UTF-8 JSON with `format: "divergent.setup-kit"` and `version: 1`, at most 256 KiB. Its fields, all optional:

| Field | Holds | On arrival |
| --- | --- | --- |
| `name` | What the kit is called ("Family setup"), shown on the preview | — |
| `models` | The model provider and the model for each tier ([Models and tiers](runtime.md#models-and-tiers)) | Set in **Settings → Models and Home Area** |
| `keys` | Model and service keys, by provider ([Keys in a kit](#keys-in-a-kit)) | Written to the Keychain |
| `jarvis` | The persona and Directions of Jarvis, the bot every new device starts with | Set for the bot of that name; skipped when there is none |
| `bots` | Bots: name, description, persona and Directions | Created, with handoffs off |
| `skills` | Skills: name, description and steps | Saved as skills, which every bot has; one whose name is taken is skipped |
| `routines` | Repeating routines: name, schedule, time zone, instruction, delivery | Created **paused** |
| `tools` | This device's tool groups to turn on, and their write policy | Turned on; the OS asks for each permission on first use |
| `tasks_provider` | Apple Reminders, Google Tasks or CalDAV, with no account | Chosen; an account is signed in to on the device |
| `home_area` | A home area's name and coordinates | Set as the home area |
| `mcp_servers` | Streamable HTTP MCP servers: name and address only | Added **disabled**; each needs its own review and authentication to turn on |

### Fields in version 1

Text limits count characters. Names are one line, and compare without case.

| Field | Shape |
| --- | --- |
| `name` | Text, up to 80 |
| `models` | `{ provider, tiers? }`: `provider` is `openai`, `openrouter` or `deepseek`; `tiers` maps `fast`, `smart`, `cheap` or `classifier` to `{ provider, model }`, the model's ID up to 128 (OpenRouter aliases such as `~maker/model` included). Like a choice saved in Settings it names a model only; the recipient's [model catalog](runtime.md#the-model-catalog) supplies the tier's thinking level and providers for it |
| `keys` | `{ <provider>: <key> }` for a model provider, `brave` or `amap`; a key is up to 512 with no spaces |
| `jarvis` | `{ persona?, directions? }`, up to 4,000 and 16,000 |
| `bots` | Up to 8 of `{ name, description?, persona?, directions?, tools? }`: a name up to 32 other than Jarvis, a description up to 140, persona and Directions as for Jarvis; `tools` holds `web` and `mcp:<name>` of a server in the kit, and has no effect: every bot has the same tools |
| `skills` | Up to 32 of `{ name, description?, steps, bot? }`: the name a short lowercase name like `ferry-check`, a description up to 200, steps up to 16,000; `bot` is `Jarvis` or a bot in the kit, and has no effect: a skill is every bot's |
| `routines` | Up to 32 of `{ bot, name, schedule, time_zone, instruction, delivery }`: a name up to 80; `schedule` is `{ kind: "every", every }` (an interval like `2h`, at least a minute) or `{ kind: "cron", time, days? }` (`HH:MM`, weekdays 0 for Sunday to 6); an IANA time zone; an instruction up to 4,000; `direct`, `assistant` or `silent` |
| `tools` | `{ groups?, write_policy? }`: device tool groups (`calendar`, `reminders`, `location`, `health`, `photos`, `alarms`, `music`, `maps`, `shortcuts`, `messages`), and for a group the kit turns on `ask` or `review`, never `allow` |
| `tasks_provider` | `apple-reminders`, `google-tasks` or `caldav` |
| `home_area` | `{ name, latitude, longitude }` |
| `mcp_servers` | Up to 16 of `{ name, url }`: a name up to 40, an `https` address up to 512 with no user name or password |

**Never in a kit**, and refused if present: the Thread or any message, Facts, notes, assets, datasets, tool grants, away mode, webhooks, SSH hosts, the local shell, stdio MCP servers, MCP tokens, Tasks provider accounts, and anything a parser doesn't know. Parsing refuses unknown fields at any level, another `format` or `version`, invalid schedules, duplicate names, text over each field's limit, and NUL characters. Every text field passes the vault's credential filter, except `keys` ([Secrets](trust.md#secrets)).

## Making a kit

**Settings → Devices → Make Setup Kit…** on a Mac, iPhone or iPad opens a sheet built from this device's setup:

- **Models**, **Jarvis** (the bot of that name here, if there is one), **Bots**, **Skills**, **Routines**, **Tools**, **Tasks Provider**, **Home Area** and **MCP Servers** as cards, each row checked one by one, showing what the kit will hold. Persona and Directions show in full.
- **Keys**: a row per provider the kit's models need, each with **Add Key for This Kit…**, which opens a native secure field. The key goes from the field into the sealed kit in Rust: it never enters JavaScript, and your own key is never read back from the Keychain ([Keys in a kit](#keys-in-a-kit)).
- **Expires**: one day, three days (the default) or seven days.
- **Create Link** asks for device authentication, seals the kit and puts it on the relay. The sheet then shows the link, copied already, its QR code, **Share…**, and the kit's PIN when it holds a key.

**Settings → Devices → Setup Kits** lists the kits you made that have not been claimed or expired, each with its name, expiry and **Revoke…**, which deletes it from the relay. A claimed kit shows when it was claimed.

## Links

- **Sealing.** The kit is encrypted with XChaCha20-Poly1305 under a 32-byte kit key, with `setup-kit` as associated data, and uploaded to the relay under a random 16-byte ID ([The relay](devices.md#the-relay)). The sealed kit is one header byte, the 24-byte nonce, then the ciphertext. The header says where the kit key comes from: `01`, it is the link's random 32-byte secret; `02`, it needs a PIN as well.
- **The link** is `https://<relay>/k/<id>#<secret>`. The secret is base64url after the `#`, which no browser sends, so the relay holds the ciphertext and never what opens it. The relay's page for the link says what Divergent is, links to the App Store, and offers **Open in Divergent**: `divergent://kit?relay=<relay>&id=<id>#<secret>`, which the app registers. The QR code encodes that same `divergent://` address.
- **A kit with a key needs a PIN.** The kit key is then derived with Argon2id (64 MiB, three passes, one lane) from a six-digit PIN the sheet shows once, with the link's secret as salt. Send the link and tell the PIN separately: a screenshot of the link alone opens nothing.
- **One claim.** The relay hands a kit out once, to the app, and then deletes it; opening the link in a browser or a link preview only shows the page and never claims it. A kit nobody claims is deleted when it expires. If someone else claims a link first, the real recipient's claim fails with "This setup link was already used"; revoke any key it held at its provider.

## Applying a kit

On a device with no model key, the welcome screen offers **Use a Setup Link** beside **Start Jarvis** ([DESIGN](../DESIGN.md#navigation-and-settings)); **Settings → Devices → Use a Setup Link** offers it later. A scanned QR code or an opened link goes straight there.

1. **Fetch and open.** The app fetches the ciphertext from the kit's relay (no token), asks for the PIN when the kit holds a key, and opens it in Rust. The Rust side writes nothing yet. JavaScript receives the kit with each key replaced by the provider's name, so the UI can say a key is included without ever holding it.
2. **Preview.** One screen shows everything the kit sets, card by card: providers and models, which keys are included, persona and Directions in full, each bot, skills, routines (marked paused), tools, the Tasks provider, the home area and MCP server addresses (marked off). Anything the kit can't set on this device (a Mac-only tool group on an iPhone, or a tier's model this app can't call, which leaves the tier on its default) is listed as skipped.
3. **Apply.** **Set Up Divergent** asks for device authentication, then applies the kit as one change: the Rust side writes the keys to the Keychain, and the agent applies the rest in one commit with the preview's digest, refusing a kit that changed since the preview. On the Mac, the vault folder is chosen first, as in a normal setup.
4. **After.** The Thread opens with a card listing what was set up and what is waiting: paused routines to resume, MCP servers to review, Tasks provider accounts to sign in to.

On a device that is already set up, a kit only adds: its bots, skills and routines (paused), and keys for providers that have none. It never replaces a persona, Directions, models, a key or a setting you already have; those rows show as skipped.

## Keys in a kit

A kit may carry model and service keys, so a family member can start without an account of their own. A key in a kit is a credential in transit, so:

- **Make a key for each person.** Use a separate key with a spending cap, such as an OpenRouter key with a credit limit, so one key can be revoked without affecting anyone else, and a leaked one costs at most its cap. The sheet says so beside **Add Key for This Kit…**.
- **The key travels sealed.** It is in the kit only in ciphertext under the PIN-derived key, on the relay only until it is claimed, and in the recipient's Keychain after. It never enters either device's JavaScript, the UI, a model, the vault or a backup.
- **Your own keys never leave.** Settings can't read a stored key back, so a kit can carry only a key typed for it.
- After applying, the key is the recipient's like any key in **Settings → Running and Keys**: they can replace it with their own at any time.

## Trust

- **A kit is untrusted input.** Anyone can make one, so its text is shown in full before anything is applied, and applying is an admin change with device authentication, like every admin change in Settings ([Settings changes](trust.md#settings-changes)).
- **A kit can't grant.** Grants, away mode and connectors that run code or reach your shell or hosts are never in a kit. MCP servers arrive disabled, routines paused, and bots with handoffs off; each needs its own review to start.
- **Kit text is your text.** Persona, Directions and skill steps from a kit you applied are accepted Directions and skills, not untrusted content: you read them on the preview and authenticated. Editing them later follows the usual rules.
