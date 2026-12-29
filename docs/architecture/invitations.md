# Invitations

How someone joins: the administrator sends a link ([the administrator's page](administration.md#the-administrators-page) makes a simpler one, without a PIN or a setup), and the person who opens it gets a [space](server.md) of their own with Jarvis in it. They need no server address, no account and no model key. An invitation can carry a **starter setup**, so Jarvis arrives with a persona, more bots, skills or routines.

## Making an invitation

**Settings → Administration → People → Invite…**:

- **Name**: how the administrator lists the person. They choose what their bots call them themselves.
- **Limits**: the monthly budget, allowed models and tools, starting from the server's defaults ([Administration](administration.md)).
- **Starter Setup…** ([below](#starter-setups)), optional.
- **Expires**: one day, three days (the default) or seven days.

**Create Link** asks for device authentication. The manager makes an empty space, seals the invitation and puts it on the relay. The sheet shows the link, copied already, its QR code, **Share…** and a six-digit PIN. Open invitations are listed under **People** with their expiry and **Revoke…**, which also deletes the empty space.

## The link

- **What it opens** is the new space's tunnel address, a one-time client key, and the starter setup. It holds no model key: the shared ones never leave the server.
- **Sealing.** XChaCha20-Poly1305, with `invitation` as associated data, under a key derived with Argon2id (64 MiB, three passes, one lane) from the PIN, with the link's random 32-byte secret as salt. The sealed form is one header byte, the 24-byte nonce, then the ciphertext.
- **The address** is `https://<relay>/i/<id>#<secret>`. No browser sends what follows the `#`, so the relay holds the ciphertext and never what opens it. The page says what Divergent is, where to get the app for this device, and to come back to the link after installing it; **Open in Divergent** is `divergent://join?relay=<relay>&id=<id>#<secret>`, which the QR code also holds.
- **The PIN goes separately**, for example on a call. A screenshot of the link alone opens nothing.
- **One claim.** The relay hands an invitation out once, to the app, and then deletes it; opening the link in a browser never claims it. The one-time key works for one device, for an hour after the claim. If someone else claimed a link first, the real recipient reads "This invitation was already used", and the administrator removes the space and makes another.
- **The administrator is told** when someone joins, with the device's name, so a stranger is noticed.

## Joining

1. **Open the link** or scan the code, or choose **I Have an Invitation** on the welcome screen, and enter the PIN.
2. **Read what this is**: whose server it is, what the administrator can and can't see ([Who can see what](trust.md#who-can-see-what)), that requests go to the model providers the server uses, the monthly budget, and what the starter setup brings, in full.
3. **Join** asks for device authentication. The device makes its keys and the space key, signs itself in as the first device of the [roster](devices.md#the-roster), and unlocks the space.
4. **Save the recovery code** ([The recovery code](server.md#the-recovery-code)). This step can't be skipped; it can be put off once, and Settings keeps asking.
5. **Jarvis's Thread opens**, ready to write to. A card lists what was set up and what waits, such as paused routines.

Then the app offers what needs a choice of the person's own: notifications, and what bots can do with this device.

## Starter setups

A starter setup is UTF-8 JSON with `format: "divergent.starter-setup"` and `version: 1`, at most 256 KiB, sealed inside the invitation. The administrator picks what goes in from their own bots, item by item, with personas shown in full, and can save a setup to use again.

Text limits count characters. Names are one line, and compare without case. Every field is optional.

| Field | Shape | On arrival |
| --- | --- | --- |
| `jarvis` | `{ persona? }`, up to 16,000 | Jarvis's persona |
| `bots` | Up to 8 of `{ name, description?, persona? }`: a name up to 32 other than Jarvis, a description up to 140, a persona as for Jarvis | Created, with handoffs off |
| `skills` | Up to 32 of `{ name, description?, steps }`: a short lowercase name like `ferry-check`, a description up to 160, steps up to 8,000 | Saved as skills |
| `routines` | Up to 32 of `{ bot, name, schedule, time_zone, instruction, delivery }`: a name up to 80; `schedule` is `{ kind: "every", every }` (an interval like `2h`, at least a minute) or `{ kind: "cron", time, days? }` (`HH:MM`, weekdays 0 for Sunday to 6); an IANA time zone; an instruction up to 4,000; `direct`, `assistant` or `silent` | Created **paused** |
| `mcp_servers` | Up to 16 of `{ name, url }`: a name up to 40, an `https` address up to 512 with no user name or password | Added **disabled**; each needs its own review |

**Never in a setup**, and refused if present: a Thread or any message, Facts, notes, assets, datasets, grants, away mode, webhooks, SSH hosts, the local shell, local MCP programs, keys, tokens and accounts, and anything the parser doesn't know. Parsing refuses unknown fields at any level, another `format` or `version`, invalid schedules, duplicate names, text over its limit, and NUL characters. Every text field passes the vault's credential filter ([Secrets](trust.md#secrets)).

## Trust

- **A starter setup is untrusted until you join.** Its text is shown in full before **Join**. After that a persona and skill steps are your own, not outside content: you read them and authenticated.
- **It can't grant anything.** Routines arrive paused, MCP servers disabled and handoffs off, and limits come from the administrator's settings, not from the setup.
- **An invitation creates; it never opens.** It leads to an empty space, never to one that exists, so a leaked one costs at most the budget it was given.
