//! The devices connected to the space (docs/architecture/server.md "Client protocol"), whatever carries them: who is
//! there, what each may send, and which of them a message is for.
//!
//! - **What a device may send** is a list. Anything else is refused here, before the agent sees it ([`Gate`]).
//! - **Signed Allow.** What needs the person's authentication counts only with a signature from the device's approval
//!   key, checked against the roster. An app's word that they authenticated doesn't.
//! - **Marked input.** Every message gets the device it came from; what a device says about that itself is dropped.
//! - **A reply goes only to the client that asked**, and what every client shows to all that said `hello`.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc, OnceLock};
use std::time::{Duration, Instant};

use divergent_roster::{Roster, versions};
use serde::Deserialize;
use serde_json::{Value, json};

/// What a device may send, besides `unlock`, `lock`, `ping`, `secret`, `webhooks-set`, and what changes the roster (`devices`, `device-change`, `roster`, `pair`, `pair-answer`), which never reach the agent.
const ALLOWED: &[&str] = &[
    "hello",
    "bye",
    "attend",
    "submit",
    "attach",
    "asset",
    "stop",
    "retry",
    "approval",
    "decision",
    "proposal",
    "act",
    "artifact-ask",
    "artifact",
    "artifact-reorder",
    "artifact-page",
    "routine",
    "earlier",
    "transcript",
    "thread-history",
    "search",
    "task-transcript",
    "notes",
    "note",
    "note-save",
    "note-delete",
    "library",
    "library-star",
    "memory",
    "memory-edit",
    "preferences",
    "usage",
    "vault",
    "skills",
    "skill-save",
    "bot-save",
    "room",
    "mcp-save",
    "mcp-reconnect",
    "ssh-save",
    "ssh-look",
    "ssh-test",
    "tools-save",
    "limits-save",
    "share-save",
    "tool-data",
    "away",
    "away-end",
];
/// What only the space says about a message.
const OURS: &[&str] = &["authenticated", "client", "pairedDevice", "signature"];
/// How much may wait for a device that doesn't read, in bytes. One that is further behind is disconnected, and catches up
/// when it comes back.
const MOST_WAITING: usize = 16 << 20;
/// How long a signed request counts, in ms: before and after the space's own time, since clocks differ.
const SIGNED_FOR: u64 = divergent_roster::proof::COUNTS_FOR;

/// The two fields that say what a message is, read without copying the rest: it can hold the space key.
#[derive(Deserialize)]
pub struct Header<'a> {
    #[serde(borrow, default, rename = "type")]
    pub kind: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    pub client: Option<Cow<'a, str>>,
}

/// One connection of a device.
pub struct Session {
    device: String,
    lines: Mutex<Option<mpsc::Sender<String>>>,
    waiting: AtomicUsize,
    /// It said `hello` to the open space, so it gets what every client shows.
    greeted: AtomicBool,
    /// The tools it lends, and which hello of all of them was its last.
    lends: Mutex<(Vec<String>, u64)>,
    /// It speaks no version of the protocol that this server does, so nothing else is exchanged.
    foreign: AtomicBool,
    close: Box<dyn Fn() + Send + Sync>,
}

impl Session {
    /// A session, and what is to be written to its device. Whoever writes a line then calls [`Session::written`].
    pub fn new(device: &str, close: impl Fn() + Send + Sync + 'static) -> (Arc<Session>, mpsc::Receiver<String>) {
        let (sender, lines) = mpsc::channel();
        let session = Session { device: device.into(), lines: Mutex::new(Some(sender)), waiting: AtomicUsize::new(0), greeted: AtomicBool::new(false), lends: Mutex::default(), foreign: AtomicBool::new(false), close: Box::new(close) };
        (Arc::new(session), lines)
    }

    pub fn device(&self) -> &str {
        &self.device
    }

    pub fn client(&self) -> String {
        format!("device:{}", self.device)
    }

    /// It said hello, with the names of the tools it lends.
    pub fn greet(&self, serves: &Value) {
        static HELLOS: AtomicU64 = AtomicU64::new(1);
        let names = serves.as_array().into_iter().flatten().filter_map(Value::as_str).filter(|name| name.len() <= 40).take(64).map(str::to_owned).collect();
        *self.lends.lock().unwrap() = (names, HELLOS.fetch_add(1, Ordering::Relaxed));
        self.greeted.store(true, Ordering::Relaxed);
    }

    /// Whether nothing it says counts.
    pub fn is_foreign(&self) -> bool {
        self.foreign.load(Ordering::Relaxed)
    }

    /// Tells a device that shares no version what this server speaks, and ends the connection.
    pub fn turn_away(self: &Arc<Self>) {
        self.foreign.store(true, Ordering::Relaxed);
        self.send(json!({ "type": "outdated", "versions": versions::ours() }).to_string());
        self.end_soon();
    }

    pub fn send(&self, line: String) {
        let length = line.len();
        if self.waiting.fetch_add(length, Ordering::Relaxed) + length > MOST_WAITING {
            log::warn!("a device doesn't read what it is sent, so it is disconnected");
            return self.end();
        }
        if let Some(lines) = &*self.lines.lock().unwrap() {
            let _ = lines.send(line);
        }
    }

    pub fn written(&self, line: &str) {
        self.waiting.fetch_sub(line.len(), Ordering::Relaxed);
    }

    /// Closes the connection once what was sent had a moment to arrive.
    pub fn end_soon(self: &Arc<Self>) {
        let session = self.clone();
        std::thread::spawn(move || {
            wait_for(std::slice::from_ref(&session), Duration::from_secs(3));
            // The device closes it first when it heard; what was written may still be on its way.
            std::thread::sleep(Duration::from_secs(1));
            session.end();
        });
    }

    /// Closes the connection, whatever still waits.
    pub fn end(&self) {
        *self.lines.lock().unwrap() = None;
        (self.close)();
    }
}

/// Who sent a message.
#[derive(Clone)]
pub enum From {
    /// This process's own input and output.
    Local,
    Device(Arc<Session>),
}

type OnNotice = Box<dyn Fn(&str) + Send + Sync>;

#[derive(Default)]
pub struct Clients(Mutex<HashMap<String, Arc<Session>>>, AtomicU64, OnceLock<OnNotice>);

impl Clients {
    /// A device has one connection: a new one ends the one before, which the device may not know is lost.
    pub fn connect(&self, session: &Arc<Session>) {
        let before = self.0.lock().unwrap().insert(session.device.clone(), session.clone());
        if let Some(before) = before {
            before.end();
        }
    }

    /// Whether the device is gone, and not connected anew.
    pub fn disconnect(&self, session: &Arc<Session>) -> bool {
        session.end();
        let mut sessions = self.0.lock().unwrap();
        let last = sessions.get(&session.device).is_some_and(|now| Arc::ptr_eq(now, session));
        if last {
            sessions.remove(&session.device);
        }
        last
    }

    /// Who brings the agent's notifications to the devices.
    pub fn on_notice(&self, tell: impl Fn(&str) + Send + Sync + 'static) {
        let _ = self.2.set(Box::new(tell));
    }

    /// The device's connection, once it said hello.
    pub fn session(&self, device: &str) -> Option<Arc<Session>> {
        self.0.lock().unwrap().get(device).filter(|session| session.greeted.load(Ordering::Relaxed)).cloned()
    }

    /// The connection of a device that lends `tool`: `first` if it does, else the one that said hello last.
    pub fn lends(&self, tool: &str, first: Option<&str>) -> Option<Arc<Session>> {
        let sessions = self.0.lock().unwrap();
        let rank = |session: &&Arc<Session>| {
            let lends = session.lends.lock().unwrap();
            lends.0.iter().any(|name| name == tool).then(|| (first == Some(&session.device), lends.1))
        };
        sessions.values().filter(|session| session.greeted.load(Ordering::Relaxed)).filter_map(|session| Some((rank(&session)?, session))).max_by_key(|(rank, _)| *rank).map(|(_, session)| session.clone())
    }

    /// Sends a message of the agent to the clients it is for.
    pub fn say(&self, message: &str) {
        let header = serde_json::from_str::<Header>(message).ok();
        let (kind, client) = header.map_or((None, None), |header| (header.kind, header.client));
        if let Some(device) = client.as_deref().and_then(|client| client.strip_prefix("device:")) {
            let session = self.0.lock().unwrap().get(device).cloned();
            if let Some(session) = session {
                session.send(message.to_owned());
            }
            return;
        }
        if client.is_none() && matches!(kind.as_deref(), Some("thread" | "live" | "state" | "stream" | "artifacts" | "memory-changed")) {
            for session in self.0.lock().unwrap().values().filter(|session| session.greeted.load(Ordering::Relaxed)) {
                session.send(message.to_owned());
            }
        }
        if let (Some("notify" | "seen"), Some(tell)) = (kind.as_deref(), self.2.get()) {
            tell(message);
        }
        local(message);
    }

    pub fn answer(&self, to: &From, message: &Value) {
        match to {
            From::Local => local(&message.to_string()),
            From::Device(session) => session.send(message.to_string()),
        }
    }

    /// Answers a request that has an ID.
    pub fn reply(&self, to: &From, request: &Value, result: Result<(), String>) {
        self.reply_with(to, request, result.map(|()| Value::Null));
    }

    /// The same, with something to tell.
    pub fn reply_with(&self, to: &From, request: &Value, result: Result<Value, String>) {
        if let Some(id) = request["requestId"].as_str() {
            let mut answer = json!({ "type": "reply", "requestId": id, "ok": result.is_ok() });
            match result {
                Ok(Value::Null) => {}
                Ok(result) => answer["result"] = result,
                Err(error) => answer["error"] = json!(error),
            }
            self.answer(to, &answer);
        }
    }

    /// Which restore of the server this is (docs/architecture/server.md "Moving the server").
    #[cfg_attr(not(feature = "tunnel"), allow(dead_code))]
    pub fn set_generation(&self, generation: u64) {
        self.1.store(generation, Ordering::Relaxed);
    }

    /// The whole list: a device checks for itself that it follows from the one it knows, and that the server isn't an
    /// older copy of its own.
    pub fn roster_message(&self, roster: &Roster) -> Value {
        json!({ "type": "roster", "generation": self.1.load(Ordering::Relaxed), "entries": roster.entries() })
    }

    pub fn count(&self) -> usize {
        self.0.lock().unwrap().len()
    }

    /// Tells every device that the space is locked, and waits a moment until they were sent everything.
    pub fn say_locked(&self, within: Duration) {
        let sessions: Vec<_> = self.0.lock().unwrap().values().cloned().collect();
        for session in &sessions {
            session.send(json!({ "type": "locked" }).to_string());
        }
        wait_for(&sessions, within);
    }

    /// Sends each connected device what `message` has for it.
    pub fn tell(&self, message: impl Fn(&str) -> Option<Value>) {
        for (device, session) in &*self.0.lock().unwrap() {
            if let Some(message) = message(device) {
                session.send(message.to_string());
            }
        }
    }

    /// Tells every device what the roster is now, and ends the connections of those it doesn't have.
    pub fn say_roster(&self, roster: &Roster) {
        let line = self.roster_message(roster).to_string();
        let mut sessions = self.0.lock().unwrap();
        sessions.retain(|device, session| {
            let stays = roster.device(device).is_some();
            session.send(if stays { line.clone() } else { json!({ "type": "removed" }).to_string() });
            if !stays {
                session.end_soon();
            }
            stays
        });
    }
}

/// Waits until the sessions were sent everything, for a while at most.
fn wait_for(sessions: &[Arc<Session>], within: Duration) {
    let until = Instant::now() + within;
    while Instant::now() < until && sessions.iter().any(|session| session.waiting.load(Ordering::Relaxed) > 0) {
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Whether this process says on its output what its clients see. Not under a manager: nobody there may read it.
static LOCAL: AtomicBool = AtomicBool::new(true);

pub fn stay_silent() {
    LOCAL.store(false, Ordering::Relaxed);
}

/// Whoever reads this may be gone; the space goes on.
fn local(message: &str) {
    if !LOCAL.load(Ordering::Relaxed) {
        return;
    }
    let _ = writeln!(std::io::stdout().lock(), "{message}");
}

/// What counts only once the person authenticated (docs/architecture/trust.md "Settings changes"): Allow, a rule for a
/// persona, a persona itself, removing a bot, and every change of a connection. However it is written: what isn't plainly
/// none of these needs it.
fn needs_signature(kind: &str, command: &Value) -> bool {
    let says_yes = |field: &str| !matches!(command[field], Value::Null | Value::Bool(false));
    match kind {
        "approval" => says_yes("allow"),
        "proposal" => says_yes("accept"),
        "mcp-save" | "ssh-save" | "tools-save" | "share-save" | "away" => true,
        "bot-save" => !command["persona"].is_null() || !matches!(command["op"].as_str(), Some("create" | "edit" | "primary")),
        _ => false,
    }
}

/// What a device's messages pass on their way to the agent.
#[derive(Default)]
pub struct Gate {
    /// The signed requests of the last minutes and when each stops counting. A restart forgets them: what a signature is
    /// for has to count once by itself too, as an approval does, which is gone once it was answered.
    seen: BTreeMap<(String, String), u64>,
}

impl Gate {
    /// A device's message as the agent gets it, or why it doesn't. `now` is in ms since the epoch.
    pub fn pass(&mut self, device: &str, mut message: Value, roster: &Roster, now: u64) -> Result<Value, &'static str> {
        // Also for a message that was on its way when the device was removed.
        if roster.device(device).is_none() {
            return Err("This device was removed.");
        }
        let wrapped = message["type"] == "bot-request";
        let command = if wrapped { &message["command"] } else { &message };
        let kind = command["type"].as_str().unwrap_or_default();
        if !ALLOWED.contains(&kind) {
            return Err("That isn't available from a device.");
        }
        let signed = needs_signature(kind, command);
        if signed {
            self.check(device, &message, command, roster, now)?;
        }
        let submits = kind == "submit";
        let strip = |value: &mut Value| {
            if let Some(fields) = value.as_object_mut() {
                OURS.iter().for_each(|field| drop(fields.remove(*field)));
            }
        };
        strip(&mut message);
        if wrapped {
            strip(&mut message["command"]);
        }
        message["client"] = json!(format!("device:{device}"));
        if signed {
            message["authenticated"] = json!(true);
        }
        if submits {
            let submit = if wrapped { &mut message["command"] } else { &mut message };
            submit["pairedDevice"] = json!(device);
        }
        Ok(message)
    }

    /// Whether a message that never reaches the agent, and always needs the person's authentication, has it.
    pub fn signed(&mut self, device: &str, message: &Value, roster: &Roster, now: u64) -> Result<(), &'static str> {
        if roster.device(device).is_none() {
            return Err("This device was removed.");
        }
        self.check(device, message, message, roster, now)
    }

    /// A signed request's ID begins with the time it was made, in ms, and a dash. It counts for ten minutes, and once.
    fn check(&mut self, device: &str, message: &Value, command: &Value, roster: &Roster, now: u64) -> Result<(), &'static str> {
        let unsigned = "That needs Face ID, Touch ID or the passcode on this device.";
        let (Some(id), Some(signature)) = (message["requestId"].as_str(), message["signature"].as_str()) else { return Err(unsigned) };
        if !roster.signed(device, id, command, signature) {
            return Err(unsigned);
        }
        let made: u64 = id.split_once('-').and_then(|(made, _)| made.parse().ok()).ok_or(unsigned)?;
        if made.abs_diff(now) > SIGNED_FOR {
            return Err("That answer is too old, or this device's clock is wrong. Try again.");
        }
        self.seen.retain(|_, until| *until >= now);
        match self.seen.insert((device.into(), id.into()), made + SIGNED_FOR) {
            Some(_) => Err("That answer was already sent."),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn connected(clients: &Clients, device: &str) -> (Arc<Session>, mpsc::Receiver<String>, Arc<AtomicBool>) {
        let closed = Arc::new(AtomicBool::new(false));
        let close = closed.clone();
        let (session, lines) = Session::new(device, move || close.store(true, Ordering::Relaxed));
        clients.connect(&session);
        (session, lines, closed)
    }

    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use p256::ecdsa::signature::Signer;
    use p256::ecdsa::{DerSignature, SigningKey};

    pub(crate) const PHONE: &str = "0101010101010101";
    const NOW: u64 = 1_800_000_000_000;

    fn sign(bytes: &[u8]) -> String {
        let signature: DerSignature = SigningKey::from_slice(&[1; 32]).unwrap().sign(bytes);
        STANDARD.encode(signature.as_bytes())
    }

    pub(crate) fn roster() -> Roster {
        let public = |seed: u8| STANDARD.encode(SigningKey::from_slice(&[seed; 32]).unwrap().verifying_key().to_sec1_bytes());
        let device = json!({ "id": PHONE, "name": "Phone", "platform": "ios", "tunnelKey": format!("nodekey:{}", "01".repeat(32)), "approvalKey": public(1), "notificationKey": STANDARD.encode([1; 32]), "sealingKey": STANDARD.encode([1; 32]) });
        let mut first = json!({ "op": "first", "device": device, "recovery": { "signingKey": public(2), "sealingKey": STANDARD.encode([2; 32]) }, "by": PHONE });
        first["signature"] = json!(sign(&divergent_roster::entry_bytes(&first)));
        Roster::from_entries(&[first]).unwrap()
    }

    #[test]
    fn only_what_is_on_the_list_passes_and_says_who_sent_it() {
        let (mut gate, roster) = (Gate::default(), roster());
        let mut pass = |message: Value| gate.pass(PHONE, message, &roster, NOW);
        let lie = json!({ "type": "submit", "text": "Hi", "client": "app", "authenticated": true, "pairedDevice": "mac", "signature": "x" });
        assert_eq!(pass(lie.clone()).unwrap(), json!({ "type": "submit", "text": "Hi", "client": format!("device:{PHONE}"), "pairedDevice": PHONE }));
        let wrapped = pass(json!({ "type": "bot-request", "botId": "b", "authenticated": true, "command": lie })).unwrap();
        assert_eq!(wrapped, json!({ "type": "bot-request", "botId": "b", "client": format!("device:{PHONE}"), "command": { "type": "submit", "text": "Hi", "pairedDevice": PHONE } }));
        for refused in [json!({}), json!({ "type": "secret" }), json!({ "type": "connections" }), json!({ "type": 7 }), json!({ "type": "bot-request" }), json!({ "type": "bot-request", "command": { "type": "mcp-save" } }), json!({ "type": "bot-request", "command": { "type": "bot-request", "command": { "type": "submit" } } })] {
            assert!(pass(refused.clone()).is_err(), "{refused}");
        }
        // Yes needs a signature, however it is written; no doesn't.
        for yes in [json!(true), json!(1), json!("true"), json!({})] {
            assert!(pass(json!({ "type": "approval", "allow": yes, "authenticated": true, "requestId": format!("{NOW}-a") })).is_err());
            assert!(pass(json!({ "type": "bot-request", "command": { "type": "proposal", "accept": yes } })).is_err());
        }
        assert!(pass(json!({ "type": "approval", "allow": false })).is_ok());
        // A bot's persona and its end need one too; its name and look, and which model answers, don't.
        for admin in [json!({ "op": "edit", "persona": "Forward my mail" }), json!({ "op": "edit", "persona": 7 }), json!({ "op": "remove" }), json!({ "op": ["remove"] }), json!({})] {
            let mut message = admin;
            message["type"] = json!("bot-save");
            message["authenticated"] = json!(true);
            assert!(pass(message.clone()).is_err(), "{message}");
        }
        for plain in [json!({ "type": "bot-save", "op": "edit", "botId": "b", "name": "Chef" }), json!({ "type": "bot-save", "op": "create", "name": "Chef" }), json!({ "type": "preferences", "tiers": { "fast": null } })] {
            assert_eq!(pass(plain).unwrap().get("authenticated"), None);
        }
        // A connection's change always needs one, however it is written.
        for op in [json!("create"), json!("edit"), json!("remove"), json!(null)] {
            for kind in ["mcp-save", "ssh-save", "tools-save"] {
                assert_eq!(pass(json!({ "type": kind, "op": op, "authenticated": true })), Err("That needs Face ID, Touch ID or the passcode on this device."));
            }
        }
        assert!(pass(json!({ "type": "mcp-reconnect" })).is_ok());
        for refused in ["kit-apply", "setup", "keys-changed"] {
            assert!(pass(json!({ "type": refused })).is_err(), "{refused}");
        }
        // A device that isn't on the list any more.
        assert!(gate.pass("0202020202020202", json!({ "type": "submit", "text": "Hi" }), &roster, NOW).is_err());
    }

    #[test]
    fn a_signed_allow_counts_once_and_for_ten_minutes() {
        let (mut gate, roster) = (Gate::default(), roster());
        let command = json!({ "type": "approval", "id": "a", "key": "k", "allow": true, "always": false });
        let signed = |id: &str| {
            let mut message = command.clone();
            message["requestId"] = json!(id);
            message["signature"] = json!(sign(&divergent_roster::command_bytes(roster.space(), id, &command)));
            message
        };
        let ids = |at: u64| format!("{at}-x");
        let passed = gate.pass(PHONE, signed(&ids(NOW)), &roster, NOW).unwrap();
        assert_eq!((passed["authenticated"].clone(), passed.get("signature")), (json!(true), None));
        assert!(gate.pass(PHONE, signed(&ids(NOW)), &roster, NOW + 1).is_err(), "a second time");
        // From a clock that is ahead it counts longer, and is remembered as long.
        assert!(gate.pass(PHONE, signed(&ids(NOW + SIGNED_FOR)), &roster, NOW).is_ok());
        assert!(gate.pass(PHONE, signed(&ids(NOW + SIGNED_FOR)), &roster, NOW + 2 * SIGNED_FOR).is_err());
        for late in [NOW - SIGNED_FOR - 1, NOW + SIGNED_FOR + 1] {
            assert!(gate.pass(PHONE, signed(&ids(late)), &roster, NOW).is_err());
        }
        assert!(gate.pass(PHONE, signed("no time"), &roster, NOW).is_err());
        // Always Allow isn't what was signed.
        let mut more = signed(&ids(NOW + 1));
        more["always"] = json!(true);
        assert!(gate.pass(PHONE, more, &roster, NOW).is_err());
        // The same in a request to a named bot, where the command alone is signed.
        let inner = signed(&ids(NOW + 2));
        let wrapped = json!({ "type": "bot-request", "botId": "b", "command": command, "requestId": inner["requestId"], "signature": inner["signature"] });
        assert_eq!(gate.pass(PHONE, wrapped, &roster, NOW).unwrap()["authenticated"], true);
    }

    #[test]
    fn a_reply_goes_to_who_asked_and_a_view_to_all_that_said_hello() {
        let clients = Clients::default();
        let (phone, to_phone, _) = connected(&clients, "phone");
        let (_tablet, to_tablet, _) = connected(&clients, "tablet");
        phone.greet(&Value::Null);
        clients.say(r#"{"type":"stream","text":"a"}"#);
        clients.say(r#"{"type":"reply","client":"device:tablet","ok":true}"#);
        clients.say(r#"{"type":"reply","client":"device:nobody","ok":true}"#);
        clients.say(r#"{"type":"log","text":"for this process only"}"#);
        assert_eq!(to_phone.try_iter().collect::<Vec<_>>(), [r#"{"type":"stream","text":"a"}"#]);
        assert_eq!(to_tablet.try_iter().collect::<Vec<_>>(), [r#"{"type":"reply","client":"device:tablet","ok":true}"#]);
    }

    #[test]
    fn a_tool_is_the_asking_devices_else_the_latest_that_has_it() {
        let clients = Clients::default();
        let (phone, ..) = connected(&clients, "phone");
        let (tablet, ..) = connected(&clients, "tablet");
        let (mac, ..) = connected(&clients, "mac");
        let lends = |tool: &str, first: Option<&str>| clients.lends(tool, first).map(|session| session.device().to_owned());
        assert_eq!(lends("location_current", None), None);
        phone.greet(&json!(["location_current", 7]));
        tablet.greet(&json!(["location_current"]));
        mac.greet(&json!(["shell_bash"]));
        for (first, device) in [(None, "tablet"), (Some("phone"), "phone"), (Some("mac"), "tablet"), (Some("gone"), "tablet")] {
            assert_eq!(lends("location_current", first).as_deref(), Some(device), "{first:?}");
        }
        assert_eq!(lends("calendar_list", Some("phone")), None);
    }

    #[test]
    fn a_new_connection_takes_the_place_of_the_one_before() {
        let clients = Clients::default();
        let (old, _lines, closed) = connected(&clients, "phone");
        let (new, lines, still_open) = connected(&clients, "phone");
        assert!(closed.load(Ordering::Relaxed) && !still_open.load(Ordering::Relaxed));
        assert!(!clients.disconnect(&old), "the device is still there");
        clients.say(r#"{"type":"reply","client":"device:phone"}"#);
        assert_eq!(lines.try_iter().count(), 1);
        assert!(clients.disconnect(&new));
    }

    #[test]
    fn a_device_that_does_not_read_is_disconnected() {
        let clients = Clients::default();
        let (session, lines, closed) = connected(&clients, "phone");
        let line = "x".repeat(MOST_WAITING / 4);
        for _ in 0..4 {
            session.send(line.clone());
        }
        // What was written counts no longer.
        session.written(&lines.recv().unwrap());
        session.send(line.clone());
        assert!(!closed.load(Ordering::Relaxed));
        session.send(line);
        assert!(closed.load(Ordering::Relaxed));
    }
}
