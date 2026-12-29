# Devices

Every device is a client of one person's [space](server.md): it shows the same bots, Threads, Board and notes as their other devices, keeps an encrypted copy to open at once and read offline, and lends its own tools to their bots. No device runs an agent. This doc covers the relay, the tunnel, adding and removing devices, the cache and the queue, signed approvals and push.

## Roles

| Device | Uses the space | Serves tools | Mirrors reminders | Can be the server |
| --- | --- | --- | --- | --- |
| Mac | ✓ | ✓, and the Mac's own | — | ✓, as a separate service ([On a Mac](server.md#on-a-mac)) |
| iPhone, iPad | ✓ | ✓ | ✓ | — |
| Android phone, tablet | ✓ | ✓ | ✓ | — |

A person has up to eight devices, all equal: there is no main one. A device belongs to one space at a time.

## The relay

A small public server the administrator runs, one per Divergent server. It lets phones find a server at home without opening ports on the router, and it never holds a key that opens what passes through it. It is two programs on one host: `divergent-relay`, and Tailscale's DERP server, `derper`.

| Job | What the relay does | What it sees |
| --- | --- | --- |
| **Tunnel rendezvous and fallback** | `derper` introduces a device to its space so they can open a direct encrypted path, and forwards the encrypted packets when the networks allow none | Public tunnel keys, IP addresses, timing and sizes |
| **Push** | Hands a sealed notification to Apple for an iPhone or iPad, or holds it for an Android device to collect ([Notifications](#notifications)) | The push address, the time and the size |
| **Invitations** | Holds a sealed [invitation](invitations.md) until it is claimed or expires, and shows the page its link opens | The invitation's ID, size and expiry |

- **Registration.** The server registers with the relay's token, and with it the public tunnel keys of its spaces and their devices. `derper` asks `divergent-relay` about every key that connects and admits only registered ones, refusing all when it can't ask. Only the server uploads invitations and sends push.
- **A borrowed DERP server.** Instead of running `derper`, a relay can name a DERP region it doesn't run, such as one of Tailscale's public ones. Its operator then sees what the relay's `derper` would, never content, and decides which keys it admits; a space's own allowlist still decides who reaches it.
- **It must be public.** Invitations and push need an address other people's phones can reach, so the relay runs on a small hosted machine, not on the server at home.
- **A relay that misbehaves** can delay or drop traffic, and learns when devices are online and from where. It can't read or change a Thread, an approval, a notification or an invitation.

## The tunnel

An encrypted point-to-point tunnel between one device and one space, directly over UDP when the networks allow it and through the relay otherwise. It is [tailcat](../ARCHITECTURE.md#dependencies): WireGuard with Tailscale's NAT traversal and DERP relaying, and no control plane ([decision 19](../ARCHITECTURE.md#decisions)).

- **Each space runs its own tailcat server**, with its own key and address, inside its own process. So one person's traffic never passes through another's process or the manager. Its key is in the server's secret store, so the address stays the same across restarts and works while the space is locked.
- **Each device has a tunnel key** made on it and kept in its Keychain (the Keystore on Android). A space with no device yet opens no tunnel. It accepts only keys on its roster, and the relay only registered ones. Each connection is matched to its device by that key.
- **It carries one service**, the [client protocol](server.md#client-protocol), on one TCP port. It exposes no shell, no files and no other port of the server or the network it is in.
- **In user space**, inside the app and the server: no VPN profile, no Network Extension, no system routes. It is part of every app, Android's included.
- **A lost tunnel is noticed.** A device that heard nothing for five seconds sends `ping`; after twelve seconds without a word it closes the tunnel and dials again, waiting longer each time up to a minute. Only time in which the app runs counts, and an app that comes back to the foreground asks at once. The space ends a connection that was silent both ways for a minute, and an older one when its device connects again, so what a lost device had on screen doesn't count as seen.
- **When it is open**: on a phone or tablet while the app is in the foreground and for the short time the system allows after; on a Mac while the app runs. Otherwise the device is reached by [push](#notifications).

## The roster

Each space has a **roster**: its devices, each with its name, platform, public tunnel key, public approval key, public notification key and public sealing key. The server stores it but can't extend it:

- **The first device signs itself**, when the person joins ([Invitations](invitations.md#joining)), and adds the two public keys that follow from the [recovery code](server.md#the-recovery-code).
- **Every later device is signed by one already on it**, with its approval key, or by the recovery code. Removals are signed the same way, except the administrator's reset ([People](administration.md#people)).
- **It is a chain of entries**: the first device, a device added or removed, a new recovery code, or the administrator's reset. Each names the SHA-256 of the one before, so an entry counts in one place of one roster only. A signature (ECDSA P-256 with SHA-256) covers two lines, `divergent-roster/1` and the SHA-256 of the entry's canonical JSON without its signature. The reset is the one entry nobody signs: it removes every device, and only the recovery code can add the next. A key is never used twice, so a removed device comes back only with new ones.
- **The space's ID** is the SHA-256 of the first entry, so a server can't choose it.
- **The space keeps two copies**: one beside its encrypted files, since a locked space has to know its devices, and one inside. Each time it is unlocked it compares them. When the outer one doesn't go on from the inner one, somebody changed it, and the inner one takes its place.
- **Devices check the whole chain** each time it changes, and refuse a roster that doesn't follow from the one they know, unless theirs goes on from it: then the space was [restored](server.md#backups) from an earlier day, and the device sends it the rest. So neither the server nor the administrator can slip in a device of their own: every device would say **Someone tried to add a device**, and tools that check signatures wouldn't accept its approvals.

## Adding a device

For someone who already has a device in the space:

1. On that device, **Settings → Devices → Add a Device…** asks for device authentication and shows a QR code, and the same as a link to copy. The space opens a second, one-time tunnel for it, which lets in one one-time key. The code holds that tunnel's address and key, the space's ID, and 32 random bytes made on the device that shows it: the **pairing secret**, which the space never has. It is good for ten minutes, one new device, or until the sheet closes.
2. On the new device, **I Have Divergent on Another Device** (on the welcome screen) scans the code or opens the link. It makes its tunnel, approval, notification and sealing keys and sends its name, its platform and the public halves, with a proof: a SHA-256 over the secret and all of these. The space passes them on. The first device refuses keys whose proof is wrong, so nothing in between, the space included, can put in others.
3. Both screens show the same six digits, taken from another SHA-256 of the same, so the person sees that the device in their hand is the one that came, and not somebody else's who saw the code. **Add "<name>"** on the first device asks for authentication and signs the roster entry.
4. The first device seals the space key to the new one's sealing key, and the space sends both with its address and the roster. The new device accepts only a roster that begins with the space's ID from the code and lists its own keys. Then it connects and gets a first snapshot. If its connection breaks before that, it can ask again with the same keys until the code ends.

**With the recovery code.** With no other device at hand, the welcome screen takes a **new-device link** from the administrator (**People → Reset Devices…**) and then the recovery code. The administrator's link alone opens nothing.

- The reset takes every device off the roster at once, so a stolen phone is out before the code is at hand. The link is good for ten minutes and one device; another reset makes a new one. A space whose key isn't sealed to its latest code yet refuses the reset, which would lock out everyone for good.
- The link holds what a pairing code holds. The server made its secret, so it proves nothing about the server: the new device relies on the recovery code. It is sent the roster and the sealed space key, accepts only the roster with the space's ID from the link and the public keys of the code that was typed, opens the key on itself, and signs its own entry. The code isn't sent anywhere.
- The devices before knew the space key, so the space gets a [new one](#removing-a-device) as soon as it is open.

The administrator adds their own devices the same way; a device of theirs also gets the administration tunnel once another of their devices confirms it.

## The cache

A device keeps a copy of what it shows, so the app opens at once and stays readable offline.

- **What it holds**: the list of bots; the latest 500 items of each Thread and any older page you opened; the Board and each page's last view; tasks, routines, notes and the Library's list; small pictures; attachments you opened, up to 200 MB with the oldest dropped first.
- **Encrypted** under a key of its own in the Keychain, apart from the system's protection, and left out of the system's backups. Deleting the app, removing the device or **Clear This Device's Copy** (**Settings → Devices**) deletes it.
- **It is a copy and never the truth.** The app changes it only from what the space sends, and drops it whole when a snapshot arrives. Nothing in it can be merged back. What a page asked for itself (notes, the Library's list, an older page of a Thread, a file) stays until it is read again.
- **Staleness shows.** While not connected, the app says **Offline · Updated 14:05**, with the reason in plain words. A page whose own content is older says that time. Search looks through the copy and says that older messages need a connection. An approval shows but can't be answered.

## The queue

What you do without a connection waits on the device, encrypted, and goes in order once the space is there.

- **Messages with their attachments** show in the Thread as **Waiting to Send**. Until one is taken you can edit it, copy it or take it out. Its request ID is made when you send it, so it arrives once however often the connection drops.
- **Taps on a page**, such as ticking a box, wait too, drawn as done with a small clock. A choice made again replaces the one that waits, and ticking a box again takes it back. Each counts for the time it was made. If the page changed meanwhile the space decides, and what it sends replaces what the device drew. A tap that asks the bot something needs a connection.
- **Edits of notes** wait with the version they began from, so a note changed elsewhere gets a [conflict copy](vault.md#the-vault-layer), never an overwrite. A note has one waiting edit, the latest.
- **Nothing else waits**: approvals, decisions, Settings, new routines and stopping a run need a connection and say so. A queued message older than a day asks before it is sent, since what it asked for may be past.

## Device notes

A **device note** stays on the device it was written on. **New Device Note** in Notes makes one; it is encrypted like the cache, but is not a copy of anything: the space never gets it, no bot can read it, search on other devices doesn't find it, and a server backup doesn't have it. The note says so at its top, and that it goes when the app is deleted or the device is lost. **Move to Bot's Notes** gives it to a bot, after saying that the server and the model provider can then see it.

## Signed approvals

An approval shows on every device of the person, and any of them can answer it.

- **Allow is signed.** Each device has an **approval key**, made in the Secure Enclave (iPhone, iPad, Mac) or the hardware-backed Keystore (Android) ([Secrets](platforms.md#secrets)), usable only after Face ID, Touch ID, the passcode or password, or device unlock. The space checks the signature against the roster before it wakes the parked call. An app that skipped authentication can't produce one, so the space never relies on an app's word that you authenticated.
- **What is signed**: ECDSA P-256 with SHA-256 over four lines: `divergent-sign/1`, the space's ID, the request ID, and the SHA-256 of the command's canonical JSON (keys sorted, no whitespace) without its signature. An approval's command holds the approval's ID, its key, `allow` and `always`. The key is the digest of the tool and its exact arguments, which name what only one device has, such as an event. So a signed Allow can't answer another call or become a grant. The ID of a signed request begins with the time it was made, in milliseconds, and a dash. It counts once, and for ten minutes from then.
- **The device that runs an always-ask tool checks again**, against the roster it verified itself ([Device tools](server.md#device-tools)).
- **Also signed**: admin confirm cards, **Add** on a suggested rule, grants, and every change in Settings that needs authentication ([Settings changes](trust.md#settings-changes)); in the administrator's app, sensitive administration ([Administration](administration.md#how-changes-are-made)).
- **Deny** needs no authentication and no signature.
- The first answer wins, from whichever device, and the card closes everywhere.

## Notifications

A device that isn't connected gets its notifications through the relay.

- **Sealed.** The space seals the title, the text, and the bot and item it opens to the device's notification key, whose private half stays on the device. The relay and Apple learn the address, the time and the size. While a space is locked, its one notification is sealed the same way: the keys it needs are public.
- **Only the device collects.** It makes a secret for the relay and tells the space the address that follows from it, its SHA-256. The space sends to the address and the relay hands out what is there to whoever has the secret, so neither the server nor a copy of the relay's files could collect in its place. Both are kept beside the encrypted space, since a locked one has a notification of its own.
- **iPhone and iPad**: through Apple's push service. The device tells the relay, with its secret, where Apple reaches it, so the server never learns that, and the relay hands each notification on as it comes. Apple accepts push for the app only with its publisher's credentials, so the relay the publisher runs is the **push gateway**, and any other relay hands it the sealed bytes. Apple gets those, a text that says only that something is new, and a digest in place of the item, by which a newer one replaces the one before. A Notification Service extension opens them on the device and does nothing else: the app gives it the notification key and the app's language, and not the secret. If it can't open one, or one is too large for Apple (4 KB), the alert says only that something is new in Divergent.
- **What was seen elsewhere** makes no alert: the server marks it as nothing to show, so the relay only holds it. An iPhone or iPad collects what is held each time its app reaches the space, and takes away the alerts of each bot that were seen, except those that came after.
- **Android**: the app keeps a connection to the relay in a foreground service, which collects sealed notifications as they come. Android shows a standing notification for it, **Connected to your bots**, and it uses some battery. It uses no Google service. The app's own tunnel rests while the app is out of sight, once a [device tool](server.md#device-tools) it is running has answered, or at once when the app is swiped away, and this one connection is all that stays. Android lets such a service keep its connection while the phone lies still, but some makers end it to save battery unless you allow it, which **Settings → Notifications** offers; what comes meanwhile is collected at the next chance. The service starts once the phone was unlocked after a restart and needs no app open: it holds the notification key and the secret, and no other. Sending what the phone [shares ahead of time](server.md#device-tools) is left to the app's part of the process, which has the others. With it off (**Settings → Notifications → Stay Connected**), notifications come when the app is open, and reminders still fire on time. Receiving through a push app the person chooses (UnifiedPush) is **Later**.
- The relay holds a notification for a device it can't reach for up to a day, then drops it. A newer one about the same item replaces it.
- A press opens that bot's Thread. An approval's opens the review, and never allows or denies by itself.

## Removing a device

**Settings → Devices**, choose the device, **Remove…**, with authentication, on any device of the person.

- **At once** it leaves the roster: it hears `removed` and its tunnel closes, its signatures no longer count and no push goes to it. The space still answers the eight devices removed last, with `removed` and nothing else, and the relay admits their keys for that.
- **The space key is replaced.** A removed device knew the old one, so the space makes a new one and re-encrypts what the old one protected. Only the keys of files and databases are wrapped again, so it takes moments. A locked space does it when it is next unlocked. The recovery code stays good, since the new key is sealed to it too. The app offers a new one, for when the removed device showed the code or may hold a picture of it. Backups made before stay under the old key, so a device keeps a replaced key for as long as there are backups under it.
- **How the others get the new key.** Before the space begins, it stores the new key sealed to each remaining device and to the recovery code, beside its encrypted files: from then on only that key opens the space, and a device may be away. Each gets its own as `space-key`, at once or after its next `hello`, also from a locked space, and answers with `unlock`. The space deletes the sealed key once the device has used it. A device keeps the key it had until the space accepted this very one, since a crash can come before the space changed.
- **Sealed** means HPKE (RFC 9180, base mode, with X25519, HKDF-SHA256 and ChaCha20-Poly1305) to the device's **sealing key**, whose purpose names the space and the device. It isn't the notification key, because that one can be read while a phone is locked.
- **With no device left**, after the administrator's reset, the key stays until the recovery code has brought a new device in.
- **On the removed device**, the app deletes its keys, cache and queue when it next hears that it was removed, and shows the welcome screen. A device that never connects again keeps its encrypted cache, behind its own lock: the app asks for the passcode or biometrics before showing a cache that hasn't reached the space for 30 days.
- **The last device** can't be removed this way; leave the server instead ([People](administration.md#people)).
- **A lost phone**: remove it from another device, or ask the administrator to reset your devices and use your recovery code.

## Later

- Waking a phone by push for a tool a routine needs.
- One app with more than one server.
