# Devices

Every bot lives on one device, its **home device**, whose agent runs it: Jarvis on your iPhone and Jarvis on your Mac are two bots, each with its own Thread, memory, routines and keys. A Mac can also be a **hub**: you pair an iPhone, an iPad or an Android device to it, and that device opens the Mac's bots through an encrypted tunnel while the bots and everything they hold stay on the Mac. This doc covers the relay, pairing, using a hub's bots from a paired device, approvals and notifications across the tunnel, and unpairing ([decision 1](../ARCHITECTURE.md#decisions)).

Nothing syncs. A paired device shows the hub's Threads while it is connected and keeps none of them; it never merges them with its own bots. One person's devices never pair with another person's.

## Roles

| Device | Runs its own bots | Hub | Pairs to a hub |
| --- | --- | --- | --- |
| Mac | ✓ | ✓ | — |
| iPhone, iPad | ✓ | — | ✓ |
| Android phone, tablet | ✓ | — | ✓ |

- **Only a Mac is a hub.** It is the device that stays up (Keep Running, [The Mac](host.md#the-mac)), so its routines run on time and its bots answer while the phone is in a pocket.
- **A paired device keeps its own bots.** The list of bots has them first, then each hub's bots under the hub's name ([Using a hub's bots](#using-a-hubs-bots)).
- A device pairs to at most one hub, and a hub accepts up to eight paired devices.

## The relay

A server you run, one per household, whose address is set in **Settings → Devices**. It is two programs on one host: `divergent-relay`, which keeps sealed setup kits and decides which tunnel keys may use the relay, and Tailscale's DERP server, `derper`, which carries the tunnel. It never holds a key that opens what passes through it.

| Job | What the relay does | What it sees |
| --- | --- | --- |
| **Tunnel rendezvous and fallback** | `derper` introduces a paired device to its hub so they can open a direct encrypted path between them, and forwards the encrypted packets when the networks allow no direct path | Both devices' public tunnel keys, their IP addresses, timing and sizes |
| **Push** | Forwards a sealed notification from a hub to a paired iPhone's or iPad's APNs token ([Notifications](#notifications)) | The token, the time and the size |
| **Setup kits** | Holds a sealed [setup kit](setup-kits.md) until it is claimed or expires | The kit's ID, size and expiry |

- **Registration.** You add the relay in **Settings → Devices** on each device that uses it, with its address and a relay token you copy from the relay. A hub registers with that token, and with it the tunnel keys of its own server and of each paired device; `derper` asks `divergent-relay` about every key that connects and admits only registered ones, refusing all when it can't ask. The hub learns where `derper` listens from `divergent-relay` too, and names it in its tunnel address. The relay accepts tunnel traffic and push requests only from registered hubs and the devices paired to them, and kit uploads, kit status and revocation only with the token, so any device of yours can make a kit, paired or not. Claiming a kit needs no token: it is opened by the link.
- **A borrowed DERP server.** Instead of running `derper`, a relay can name a DERP region it doesn't run, such as one of Tailscale's public ones, and hubs use that. Its operator then decides which keys it admits (Tailscale's admit any; a hub's own allowlist still decides who reaches it) and sees what the relay's `derper` would: tunnel keys, IP addresses, timing and sizes, never content.
- **A relay on the Mac itself.** A relay that only connects devices can run on the hub Mac, at `localhost`; the app reaches it there over plain HTTP, since nothing leaves the Mac. Paired devices never call the relay, so they need none of their own. It can't carry setup links, which other devices must reach, so **Create Link** refuses with it.
- **Without a relay**, every device still runs its own bots. Pairing, push to paired devices and setup links need one.
- **A relay that misbehaves** can delay or drop traffic, and it learns when your devices are online and from where. It cannot read or change a Thread, an approval or a kit: the tunnel is encrypted and authenticated end to end, and notifications and kits are sealed to keys the relay never has.

## The tunnel

An encrypted point-to-point tunnel between a hub and one paired device, carried directly over UDP when the networks allow it and through the relay otherwise. It is [tailcat](../ARCHITECTURE.md#dependencies): WireGuard with Tailscale's NAT traversal and DERP relaying, and no control plane ([decision 19](../ARCHITECTURE.md#decisions)).

- Each side has a **tunnel key pair** generated on the device and kept in its Keychain (the Keystore on Android). The private key never leaves it.
- **The hub runs one tailcat server.** Its key and pre-shared key stay in the Mac's Keychain, so its **tunnel address** stays the same across restarts. The address names the household relay, so a device needs nothing else to reach it; it is a secret, kept only by paired devices.
- The hub accepts a tunnel only from a device key on its paired list: the server's allowlist holds those keys, and beside them only the keys of devices it removed that haven't heard it yet ([Unpairing](#unpairing)), and the relay admits only registered ones. Anything else is dropped before it reaches the app. Each connection is matched to its paired device by its tunnel key, and the device's `hello` must name the same device.
- The tunnel carries exactly one service, on one TCP port: the [client protocol](host.md#client-protocol), one JSON message per line, at most 1 MiB each. It exposes no port, no shell, no file access and no webhook. The hub's webhook listener stays on loopback.
- The tunnel runs inside `divergent-host`, in user space: no VPN profile, no Network Extension and no system routes.
- **A lost tunnel is noticed.** A hub that quits, sleeps or loses its network says no goodbye. A device that heard nothing from it for five seconds asks with `ping`, which the hub answers itself with `pong`, however busy its agent is; after twelve seconds without a word the device closes the tunnel and dials again. Only time in which the app runs counts, and one that iOS suspended asks as soon as it is back.
- On iOS the tunnel lives while the app is in the foreground and for its short background time; after that a paired iPhone is reachable only through [push](#notifications). On the Mac it lives while the app runs.

## Pairing

1. On the Mac, **Settings → Devices → Pair a Device** asks for device authentication, then starts a one-off **pairing server**, a second tailcat server with a fresh key, and shows a QR code and the same code as a link to copy (`divergent://pair…`). The code holds the pairing server's address, which is the one-time pairing secret, a one-time client key for the device's first connection, which the hub has registered with the relay and allowed on the pairing server, and the relay's address. It is good for ten minutes, one attempt, or until the sheet closes; then the pairing server closes and its keys are dropped.
2. On the other device, **Connect to a Mac** (on the welcome screen or in **Settings → Devices**) shows the camera and scans the code, or opens the link from the system camera or a paste. The system asks for the camera the first time; the picture is read on the device and never kept, and a code that isn't a pairing code is only said to be one. The device generates its tunnel key and its approval key ([Approvals](#approvals-from-a-paired-device)), opens a tunnel to the pairing server with the one-time client key, and sends its name, platform, both public keys and its **installation ID**, random bytes it made once, which say that two pairings are the same device's and prove nothing. The hub's real tunnel address never crosses the pairing tunnel until the hub accepts.
3. Both screens show the same six-digit code, taken from the SHA-256 of the pairing secret and the device's two public keys, so a device that swapped in other keys shows another code. On the Mac, **Pair "<name>"** asks for device authentication and adds the device to the paired list; anything else cancels. The pairing secret is spent either way, so a photographed code can't pair a second device. A device whose installation ID is on the paired list already takes its old entry's place, and the Mac says so before you confirm; a ninth device is refused before you are asked.
4. The hub adds the device's tunnel key to its server's allowlist and to the relay, and sends the device its name, its tunnel address and its ID. The device stores them, registers its push token with the hub, and lists the hub's bots.

A paired device can pair again without unpairing first, with the same Mac or another: **Pair Again…** shows in **Settings → Devices** while the Mac can't be reached, and a pairing link opens at any time. The old pairing stays until the new one is made, then the device leaves the old one as if you had unpaired it. A device paired before it had an installation ID says it with its next `hello`.

## Using a hub's bots

- **The list of bots** has this device's bots, then a section per hub, **On <Mac name>**, with its bots. Choosing one makes the window a client of that hub ([DESIGN](../DESIGN.md#the-list-of-bots)).
- **The client protocol runs over the tunnel** unchanged: the same messages, request IDs and `bot-request` routing as the app's own windows. The hub treats a paired device as one more client, with its own per-window view state and its own `attend`; the hub notifies a paired device only while none of that device's windows attend the Thread.
- **One version.** A paired device must speak the hub's protocol version. On a mismatch the tunnel stays up, nothing else is exchanged, and the device says which app to update ([decision 9](../ARCHITECTURE.md#decisions)).
- **Input is attended.** A message from a paired device is admitted on the hub as `origin: user` with its usual `source` and the paired device's ID, so the Thread shows where it came from ([Trust](trust.md#run-origin)).
- **The hub's keys, tools and budget apply.** The paired device sends no key and needs none. A hub bot calls the hub's tools; the paired device's own device tools stay with its own bots (serving them to the hub is **Later**).
- **Nothing said is kept.** The paired device holds the hub's view only in memory while it shows it. Leaving the hub's bot, closing the app or unpairing drops it. Drafts stay on the device, per bot, like any draft.
- **The app opens where it was left.** A device keeps which bot its window last showed: its ID, name and look, and for a hub's the hub's ID and name. A hub's bot shows by its name at once and fills in when the tunnel opens. Unpairing, or pairing with another hub, turns to the device's own bots.
- **What waits on you crosses devices.** A hub's bot that waits on an approval or an answer is named on the device's own Threads while the hub is connected, and the device's own on the hub's ([DESIGN](../DESIGN.md#the-list-of-bots)). Bots of the two devices are told apart by device and ID together, for a first bot has the same ID on every device.
- **What a paired device may send.** The hub passes only `hello`, `bye`, `attend`, `submit`, `stop`, `retry`, `approval`, `decision`, `act`, `artifact-ask`, `artifact`, `artifact-reorder`, `artifact-undo`, `routine`, `earlier`, `transcript`, `thread-history`, `search`, `task-transcript`, `artifact-history`, `artifact-revision`, `notes`, `note`, `library` and `library-star`, also inside `bot-request` ([Client protocol](host.md#client-protocol)), and for itself `ping` ([The tunnel](#the-tunnel)), `unpair` and `unpaired-ok` ([Unpairing](#unpairing)). Anything else, including every Settings message, keys, connectors, the vault, saving or deleting a note, Talk's voice session, Read Aloud, away mode and setup kits, is refused before it reaches the agent; a message added to the protocol later is refused until it is added here. A claimed `authenticated` is dropped.
- **A hub bot's Library** is read from the hub, and its stars are the hub's: starring something on the phone stars it on the Mac. The pins of [the list](../DESIGN.md#the-list-of-bots) are the paired device's own, and the hub isn't told.
- **A hub bot's notes are read, not changed.** **Notes** lists them and opens each one, read from the hub each time; New Note, Edit and Delete are offered only on the hub, where the files are. A list or a note that can't be read says why and offers **Try Again**.
- **What waits on the hub never waits for good.** A page that was waiting when the tunnel closed says that the hub can't be reached. When the hub is back, its notes and Library are read again by themselves.
- **Without a model key of its own**, a paired iPhone or iPad skips the welcome screen. Its list has the hub's bots, and the window opens on the first of them until it has shown another; its own bots say they need a model key and wait until there is one.
- **A hub bot is changed on the hub.** On a paired device its page has its places, and says where it runs and that it is changed there, and it can't be made primary, edited or removed; **Settings** is this device's own; changing a connector, a key, a bot's access or its Directions in Settings happens on the Mac, with the Mac's authentication.
- **Unreachable hub.** When the tunnel can't open, the hub's bots stay in the list, marked unreachable with when the hub was last seen, and the composer is off. A page the hub hasn't sent says so and offers the device's own primary bot ([DESIGN](../DESIGN.md#whose-page-it-is)). The device's own bots are unaffected.

## Approvals from a paired device

An approval card for a hub bot shows on the paired device like any card, and you can answer it there.

- **Allow is signed.** Each paired device holds an **approval key**, created at pairing in the Secure Enclave (iPhone, iPad) or the hardware-backed Keystore (Android) and usable only after Face ID, Touch ID, the passcode or device unlock. **Allow** signs the approval's key, the request ID and the hub's ID with it, and the hub checks the signature against the paired device's public approval key before it signals the parked call ([Approvals](trust.md#approvals)). The signature is ECDSA P-256 with SHA-256, the one kind both the Secure Enclave and the Keystore make, over four lines: `divergent-sign/1`, the hub's ID (16 random bytes the hub makes once and the pairing code carries), the request ID, and the SHA-256 of the command's canonical JSON (keys sorted, no whitespace) without its signature. An approval's command holds the approval's ID, its key, `allow` and `always`, so a signed Allow can't answer another call or become a grant. The hub accepts each signed request ID once. A paired device that skipped authentication can't produce the signature, so the hub never trusts the paired device's word that you authenticated.
- **Deny** needs no authentication and no signature, as on the hub.
- **Admin confirm cards** (a Direction, a routine edit, a skill proposal) and **Add** on a suggested Direction are confirmed the same way, signed with the approval key.
- **A Directions review** (a change made to the hub's `Directions.md` outside the app) shows on the paired device with its difference, without buttons: you answer it on the Mac, where the file is.
- **Grants**: **Always Allow This for …** is offered on a paired device as on the hub, and signed the same way.
- The first answer wins, from whichever client. The card closes everywhere.

## Notifications

A hub notifies a paired device through the relay when none of its windows attend that bot's Thread.

APNs accepts a notification for the app only with credentials its publisher holds, so how the relay hands sealed bytes to it is Open question 14; how they reach an Android device, where the app uses no Google services, is Open question 12 ([Open questions](../ARCHITECTURE.md#open-questions)).

- The hub **seals** the notification (its title, its text, and the bot and item it opens) to the device's notification key, a key pair made at pairing whose private half the device keeps where its notification extension can read it (the App Group's Keychain on iPhone and iPad). The relay forwards the sealed bytes and learns nothing but the token, the time and the size.
- The device opens the sealed bytes and shows the notification: on iPhone and iPad in a Notification Service extension, which opens them and nothing else; on Android in the app itself.
- Tapping it opens the app on that hub bot's Thread, which opens the tunnel. An approval notification opens the review; it never Allows or Denies by itself ([Approvals from a paired device](#approvals-from-a-paired-device)).
- Priority and read rules follow the hub's own notifications ([App](app.md#notifications)). A notification the hub posts locally on the Mac is not also pushed to a device whose window shows the Thread.
- **Settings → Notifications** on the paired device turns a hub's notifications on or off; off, the hub stops pushing to it.

## Unpairing

You unpair once, on either device, and the other follows: at once when the tunnel is open, else the next time the two reach each other.

- **From the hub**: **Settings → Devices**, choose the device, **Unpair…**, with device authentication. The device leaves the paired list at once: its session ends, its signatures no longer count, and nothing it sends reaches the agent; open approvals it had not answered stay open for other clients. The hub tells it with `unpaired`. The device answers `unpaired-ok`, deletes its keys and the hub's address, goes back to its own bots and says that the Mac unpaired it. Other paired devices stay connected.
- **A device that is away when the hub unpairs it** hears it when it next dials. Until then the hub keeps its public tunnel key on a list of removed devices, the last eight for up to 90 days. Such a key opens a tunnel that carries only `unpaired` and the answer: no session, no view, no message. Once the device answered, the hub forgets the key and withdraws it from the relay. Tailcat can't take a key off a running server's allowlist, so a forgotten key can still connect until the server next starts, and is dropped unanswered.
- **From the paired device**: **Settings → Devices → Unpair from <Mac name>…**, with device authentication on the device. The device forgets the hub at once. Over an open tunnel it sends `unpair`; the hub removes it exactly as **Unpair…** on the hub does, without asking on the Mac, and answers `unpaired`. `unpair` removes only the device whose tunnel it came through, whatever it names, and never reaches the agent.
- **A hub that is away when the device unpairs** is told when it can be reached: the device keeps the old tunnel key and address in its Keychain for that alone, tries again in the background while the app runs, for up to 90 days, and then deletes them.
- **A lost device**: unpair it on the hub. Its approval key stops working and its tunnel opens nothing from then on; it held none of the hub's data to begin with.

## Later

- Serving a paired device's own device tools (location, Health, photos, alarms) to its hub's bots while it is connected.
- Changing a hub bot's Settings from a paired device.
- More than one hub per device.
