//! The devices connected to the space (docs/architecture/server.md "Client protocol"), whatever carries them: who is
//! there, what each may send, and which of them a message is for.
//!
//! - **What a device may send** is a list. Anything else is refused here, before the agent sees it, and so is what needs
//!   a signature from the device's approval key ([`gate`]).
//! - **Marked input.** Every message gets the device it came from; what a device says about that itself is dropped.
//! - **A reply goes only to the client that asked**, and what every client shows to all that said `hello`.

use std::borrow::Cow;
use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{Value, json};

/// What a device may send, besides `unlock`, `lock` and `ping`, which never reach the agent.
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
];
/// What only the space says about a message.
const OURS: &[&str] = &["authenticated", "client", "pairedDevice", "signature"];
/// How much may wait for a device that doesn't read, in bytes. One that is further behind is disconnected, and catches up
/// when it comes back.
const MOST_WAITING: usize = 16 << 20;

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
    close: Box<dyn Fn() + Send + Sync>,
}

impl Session {
    /// A session, and what is to be written to its device. Whoever writes a line then calls [`Session::written`].
    pub fn new(device: &str, close: impl Fn() + Send + Sync + 'static) -> (Arc<Session>, mpsc::Receiver<String>) {
        let (sender, lines) = mpsc::channel();
        let session = Session { device: device.into(), lines: Mutex::new(Some(sender)), waiting: AtomicUsize::new(0), greeted: AtomicBool::new(false), close: Box::new(close) };
        (Arc::new(session), lines)
    }

    pub fn client(&self) -> String {
        format!("device:{}", self.device)
    }

    pub fn greet(&self) {
        self.greeted.store(true, Ordering::Relaxed);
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

#[derive(Default)]
pub struct Clients(Mutex<HashMap<String, Arc<Session>>>);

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
        if let Some(id) = request["requestId"].as_str() {
            let mut answer = json!({ "type": "reply", "requestId": id, "ok": result.is_ok() });
            if let Err(error) = result {
                answer["error"] = json!(error);
            }
            self.answer(to, &answer);
        }
    }

    /// Tells every device that the space is locked, and waits a moment until they were sent everything.
    pub fn say_locked(&self, within: Duration) {
        let sessions: Vec<_> = self.0.lock().unwrap().values().cloned().collect();
        for session in &sessions {
            session.send(json!({ "type": "locked" }).to_string());
        }
        let until = Instant::now() + within;
        while Instant::now() < until && sessions.iter().any(|session| session.waiting.load(Ordering::Relaxed) > 0) {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

/// Whoever reads this may be gone; the space goes on.
fn local(message: &str) {
    let _ = writeln!(std::io::stdout().lock(), "{message}");
}

/// A device's message as the agent gets it, or why it doesn't.
pub fn gate(session: &Session, mut message: Value) -> Result<Value, String> {
    let wrapped = message["type"] == "bot-request";
    let command = if wrapped { &message["command"] } else { &message };
    let kind = command["type"].as_str().unwrap_or_default();
    if !ALLOWED.contains(&kind) {
        return Err(format!("{} isn't available from a device.", if kind.is_empty() { "That" } else { kind }));
    }
    // What the agent does with these depends on the device's owner having authenticated. Without a signature that shows
    // it, an app's word doesn't count.
    let says_yes = |field: &str| !matches!(command[field], Value::Null | Value::Bool(false));
    if (kind == "approval" && says_yes("allow")) || (kind == "proposal" && says_yes("accept")) {
        return Err("Allow needs a signature from this device, which this server can't check yet.".into());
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
    message["client"] = json!(session.client());
    if submits {
        let submit = if wrapped { &mut message["command"] } else { &mut message };
        submit["pairedDevice"] = json!(session.device);
    }
    Ok(message)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn connected(clients: &Clients, device: &str) -> (Arc<Session>, mpsc::Receiver<String>, Arc<AtomicBool>) {
        let closed = Arc::new(AtomicBool::new(false));
        let close = closed.clone();
        let (session, lines) = Session::new(device, move || close.store(true, Ordering::Relaxed));
        clients.connect(&session);
        (session, lines, closed)
    }

    #[test]
    fn only_what_is_on_the_list_passes_and_says_who_sent_it() {
        let (session, _lines) = Session::new("phone", || {});
        let pass = |message: Value| gate(&session, message);
        let lie = json!({ "type": "submit", "text": "Hi", "client": "app", "authenticated": true, "pairedDevice": "mac", "signature": "x" });
        assert_eq!(pass(lie.clone()).unwrap(), json!({ "type": "submit", "text": "Hi", "client": "device:phone", "pairedDevice": "phone" }));
        let wrapped = pass(json!({ "type": "bot-request", "botId": "b", "authenticated": true, "command": lie })).unwrap();
        assert_eq!(wrapped, json!({ "type": "bot-request", "botId": "b", "client": "device:phone", "command": { "type": "submit", "text": "Hi", "pairedDevice": "phone" } }));
        for refused in [json!({}), json!({ "type": "secret" }), json!({ "type": "connections" }), json!({ "type": 7 }), json!({ "type": "bot-request" }), json!({ "type": "bot-request", "command": { "type": "vault" } }), json!({ "type": "bot-request", "command": { "type": "bot-request", "command": { "type": "submit" } } })] {
            assert!(pass(refused.clone()).is_err(), "{refused}");
        }
        // Yes needs a signature, however it is written; no doesn't.
        for yes in [json!(true), json!(1), json!("true"), json!({})] {
            assert!(pass(json!({ "type": "approval", "allow": yes, "authenticated": true })).is_err());
            assert!(pass(json!({ "type": "bot-request", "command": { "type": "proposal", "accept": yes } })).is_err());
        }
        assert!(pass(json!({ "type": "approval", "allow": false })).is_ok());
    }

    #[test]
    fn a_reply_goes_to_who_asked_and_a_view_to_all_that_said_hello() {
        let clients = Clients::default();
        let (phone, to_phone, _) = connected(&clients, "phone");
        let (_tablet, to_tablet, _) = connected(&clients, "tablet");
        phone.greet();
        clients.say(r#"{"type":"stream","text":"a"}"#);
        clients.say(r#"{"type":"reply","client":"device:tablet","ok":true}"#);
        clients.say(r#"{"type":"reply","client":"device:nobody","ok":true}"#);
        clients.say(r#"{"type":"log","text":"for this process only"}"#);
        assert_eq!(to_phone.try_iter().collect::<Vec<_>>(), [r#"{"type":"stream","text":"a"}"#]);
        assert_eq!(to_tablet.try_iter().collect::<Vec<_>>(), [r#"{"type":"reply","client":"device:tablet","ok":true}"#]);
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
