//! A device's side of its space (docs/architecture/devices.md, docs/architecture/server.md "Client protocol"): joining with
//! a code or the recovery code, the connection, checking the roster, unlocking, a replaced space key, signed changes and
//! adding a device. What a device signs, seals and accepts is `divergent-roster`'s, which the server uses too.
//!
//! - **Keys stay here.** The UI gets names, digits and links to show, and sends messages; the space key, the device's
//!   private keys and the space's address never go to it. Messages that carry a key or change the roster are refused when
//!   they come from the UI ([`NATIVE`]).
//! - **Nothing is said to a server before its roster was checked**: one that is an older copy, or whose roster doesn't go
//!   on from the one known, hears no more, the space key least of all.
//! - **What is kept**: secrets in the device's key store ([`Home`]); the roster, the generation and names in a file.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant, SystemTime};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use divergent_roster::pair::{Code, FIRST};
use divergent_roster::proof;
use divergent_roster::recovery::{RecoveryCode, Whose};
use divergent_roster::versions::{self, Behind};
use divergent_roster::{RECOVERY, Roster, command_bytes, entry_bytes, seal};
use p256::ecdsa::DerSignature;
use p256::ecdsa::signature::Signer;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use zeroize::{Zeroize, Zeroizing};

use super::approver::Approver;
use super::collect::{self, Place};
use super::copy::{self, Copy, Queue};
use crate::tunnel::tailcat::{self, Conn};

/// How often what is shared ahead of time is sent again while connected, and how soon after a connection or the app came
/// back.
const SHARE_EVERY: Duration = Duration::from_secs(15 * 60);
const SHARE_SOON: Duration = Duration::from_secs(60);
/// The client protocol's port inside the tunnel, and the one-time tunnel's.
const PORT: u16 = 7331;
const PAIR_PORT: u16 = 7332;
const DIAL: Duration = Duration::from_secs(30);
const WRITE: Duration = Duration::from_secs(10);
/// How long the space may take to answer a request of this side.
const ANSWER: Duration = Duration::from_secs(20);
/// A quiet space is asked whether it is there, and counts as gone when it doesn't answer (devices.md "The tunnel").
const TICK: Duration = Duration::from_secs(1);
const ASK_AFTER: u32 = 5;
const GONE_AFTER: u32 = 12;
const LONGEST_WAIT: Duration = Duration::from_secs(60);
/// No message of a space is longer.
const LONGEST: usize = 32 << 20;
/// What the IDs of this side's own requests begin with.
const OWN: &str = "native-";
/// What only this side sends: the messages that carry a key, or change who is on the roster.
const NATIVE: [&str; 14] = ["tool-result", "tool-data", "push", "noticed", "hello", "ping", "unlock", "lock", "secret", "roster", "devices", "device-change", "pair", "pair-answer"];

const AWAY: &str = "Your server can't be reached.";
/// A copy that hasn't reached its space for so long shows only once the owner authenticated.
const SHUT_AFTER: Duration = Duration::from_secs(30 * 24 * 60 * 60);
/// How far behind what is kept of when the space was last heard may be.
const SEEN_EVERY: u64 = 60;

const NOT_KEPT: &str = "This device can't keep the message.";
const NO_SPACE: &str = "This device isn't connected to a server.";
const DAMAGED: &str = "This device's keys for the server can't be read.";

/// What the client needs of the device it runs on.
pub trait Home: Send + Sync {
    /// The secrets; an error when they can't be read now, as on a locked phone.
    fn read(&self) -> Result<Option<Zeroizing<String>>, ()>;
    fn write(&self, secrets: &str) -> Result<(), String>;
    fn erase(&self);
    /// The approval key of this device, or with `new` one that was never used.
    fn approver(&self, new: bool) -> Result<Arc<dyn Approver>, String>;
    fn forget_approver(&self);
    /// The key of this device's copy, made when there is none; `None` when it can't be read now.
    fn copy_key(&self) -> Option<copy::Key>;
    fn forget_copy_key(&self);
    /// Keeps where this device collects notifications and begins to, or with `None` ends that. Whether it could.
    fn keep_place(&self, place: Option<&Place>) -> bool;
    /// The names of the tools this device lends to its person's bots.
    fn serves(&self) -> Vec<&'static str>;
    /// What it shares ahead of time of one kind: the next events, the open to-dos, where it is. `ask`: the person just
    /// turned that on here, so the system may ask them.
    fn ahead(&self, kind: &str, ask: bool) -> Result<Value, String>;
    /// Whether bots may search this device's photos: what is kept for that goes when they may not.
    fn search_photos(&self, on: bool);
    /// Whether this device shares something that can be read while the app isn't on screen, so that the system should let
    /// it run now and then (iPhone and iPad).
    fn keep_fresh(&self, on: bool);
    /// The IANA name of its time zone now.
    fn zone(&self) -> Option<String>;
    /// Runs one of them, which can take a while. `here`: the person asked on this device, so it may ask them something.
    fn run_tool(&self, tool: &str, args: &Value, here: bool) -> Result<Value, String>;
    fn name(&self) -> String;
    fn platform(&self) -> &'static str;
}

#[derive(Serialize, Deserialize, Clone, Default)]
struct Secrets {
    tunnel: String,
    sealing: String,
    notification: String,
    address: String,
    /// The space key, in base64.
    key: String,
    /// The keys it had before, the latest first: a backup made under one opens only with it.
    #[serde(default)]
    before: Vec<String>,
    /// One that was sent and hasn't opened the space yet.
    #[serde(default)]
    next: Option<String>,
    /// The recovery code, until the person saved it.
    #[serde(default)]
    recovery: Option<String>,
    /// What this device collects its notifications with, from the relay.
    #[serde(default)]
    push: Option<String>,
}

impl Drop for Secrets {
    fn drop(&mut self) {
        for secret in [&mut self.tunnel, &mut self.sealing, &mut self.notification, &mut self.address, &mut self.key].into_iter().chain(&mut self.before).chain(&mut self.next).chain(&mut self.recovery).chain(&mut self.push) {
            secret.zeroize();
        }
    }
}

/// What is kept of the space beside the secrets. Nothing in it is one, and the roster is checked as it is read.
#[derive(Clone)]
struct Member {
    device: Value,
    roster: Roster,
    generation: u64,
    /// When the space was last heard, in seconds.
    seen: Option<u64>,
}

impl Member {
    fn id(&self) -> &str {
        self.device["id"].as_str().unwrap_or_default()
    }

    fn json(&self) -> Value {
        json!({ "device": self.device, "entries": self.roster.entries(), "generation": self.generation, "seen": self.seen })
    }

    fn read(text: &[u8]) -> Option<Member> {
        let value: Value = serde_json::from_slice(text).ok()?;
        let roster = Roster::from_entries(value["entries"].as_array()?).ok()?;
        value["device"]["id"].as_str()?;
        Some(Member { device: value["device"].clone(), roster, generation: value["generation"].as_u64()?, seen: value["seen"].as_u64() })
    }
}

/// How the space can be reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reach {
    Connecting,
    Connected,
    /// It was locked, and gets the key now.
    Unlocking,
    /// Somebody locked it, so it stays locked until the person unlocks it.
    Locked,
    /// None of this device's keys opens it.
    NoKey,
    Unreachable,
    /// An older copy of the server.
    Replaced,
    /// Its roster doesn't follow from the one this device knows.
    Tampered,
    /// It speaks no version of the protocol that this app does: which of the two is older.
    AppOld,
    ServerOld,
}

impl Reach {
    fn name(self) -> &'static str {
        match self {
            Reach::Connecting => "connecting",
            Reach::Connected => "connected",
            Reach::Unlocking => "unlocking",
            Reach::Locked => "locked",
            Reach::NoKey => "no-key",
            Reach::Unreachable => "unreachable",
            Reach::Replaced => "replaced",
            Reach::Tampered => "tampered",
            Reach::AppOld => "app-old",
            Reach::ServerOld => "server-old",
        }
    }
}

/// This device on its way into a space.
#[derive(Clone)]
enum Joining {
    None,
    Dialing,
    Confirm(String),
    /// It needs the recovery code; with what was wrong with the last one.
    Code(Option<String>),
    Joined,
    Failed(String),
}

/// Another device on its way in, with the code this one shows.
enum Pairing {
    None,
    Starting,
    Waiting(Code, Instant),
    Confirm(Code, Value),
    Added(String),
    Ended,
    Failed(String),
}

struct Inner {
    member: Option<Member>,
    /// Which membership this is: what runs for an earlier one stops.
    epoch: u64,
    reach: Reach,
    /// Why nothing opens it.
    problem: Option<String>,
    conn: Option<Arc<Conn>>,
    joining: Joining,
    attempt: u64,
    join_conn: Option<Arc<Conn>>,
    typed: Option<mpsc::Sender<Zeroizing<String>>>,
    pairing: Pairing,
    waiting: HashMap<String, mpsc::Sender<Result<(), String>>>,
    stay_locked: bool,
    unsaved: bool,
    woken: bool,
    /// Once its key was read.
    copy: Option<Arc<Copy>>,
    /// The copy is older than [`SHUT_AFTER`], so the person has to authenticate before it shows.
    shut: bool,
    /// This device collects its notifications from the relay while it isn't connected (Android).
    /// `None` until the UI said whether it is wanted.
    collects: Option<bool>,
    /// Where the relay is, as the space said when it was reached.
    relay: Option<String>,
    /// The app is out of sight and what comes is collected: no connection until it is back.
    resting: bool,
    /// The calls of this device's tools that are running, by ID. The system may be asking the person something for one, over
    /// the app, which then isn't on screen: the connection stays until they are answered.
    lending: HashSet<String>,
    /// It rests as soon as they are.
    rest_due: bool,
    /// Reads that are being answered, by request: what was asked.
    reads: HashMap<String, String>,
    /// The groups of tools the person turned off.
    off: Vec<String>,
    /// The kinds of data this device shares ahead of time, as the space says, and when it last did.
    sharing: Vec<String>,
    shared: Option<Instant>,
    /// Something looks from time to time whether to share again.
    share_watched: bool,
    /// How many are reading what to share now.
    reading: usize,
    /// It connected by itself to share, with the app off the screen.
    background: bool,
    /// What was last said to [`Home::keep_fresh`].
    fresh: Option<bool>,
    /// What was last said to [`Home::search_photos`].
    photos: Option<bool>,
    /// The approvals that were used, and until when each is remembered.
    allowed: HashMap<String, u64>,
}

pub struct SpaceClient {
    dir: PathBuf,
    home: Box<dyn Home>,
    emit: Box<dyn Fn(Value) + Send + Sync>,
    inner: Mutex<Inner>,
    wake: Condvar,
    /// One change of the secrets at a time.
    secrets: Mutex<()>,
    count: AtomicU64,
}

/// What one connection found out so far.
#[derive(Default)]
struct Session {
    /// The roster was checked, so this is the space.
    checked: bool,
    open: bool,
    greeted: bool,
    /// Space keys that were sent, by request.
    tried: HashMap<String, Zeroizing<String>>,
    /// Those still to try, the next one last.
    left: Option<Vec<Zeroizing<String>>>,
}

fn now() -> Duration {
    SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default()
}

fn random_key() -> Result<Zeroizing<String>, String> {
    let mut bytes = Zeroizing::new([0u8; 32]);
    getrandom::fill(&mut *bytes).map_err(|e| e.to_string())?;
    Ok(Zeroizing::new(STANDARD.encode(*bytes)))
}

/// Puts a file in place whole, or not at all.
fn replace(path: &std::path::Path, bytes: &[u8]) -> Result<(), String> {
    let new = path.with_extension("new");
    std::fs::write(&new, bytes).and_then(|()| std::fs::rename(&new, path)).map_err(|e| e.to_string())
}

fn line(message: &Value) -> Zeroizing<Vec<u8>> {
    Zeroizing::new(format!("{message}\n").into_bytes())
}

/// Reads the one line a pairing's tunnel answers with.
fn answer(conn: &Conn) -> Option<Value> {
    let (mut said, mut buffer) = (Zeroizing::new(Vec::new()), vec![0; 1 << 16]);
    while !said.ends_with(b"\n") {
        match conn.read(&mut buffer) {
            Ok(count @ 1..) if said.len() < LONGEST => said.extend_from_slice(&buffer[..count]),
            _ => return None,
        }
    }
    serde_json::from_slice(&said).ok()
}

impl SpaceClient {
    pub fn open(dir: PathBuf, home: Box<dyn Home>, emit: Box<dyn Fn(Value) + Send + Sync>) -> Arc<SpaceClient> {
        let member = std::fs::read(dir.join("space.json")).ok().and_then(|text| Member::read(&text));
        let inner = Inner { member, epoch: 0, reach: Reach::Connecting, problem: None, conn: None, joining: Joining::None, attempt: 0, join_conn: None, typed: None, pairing: Pairing::None, waiting: HashMap::new(), stay_locked: false, unsaved: false, woken: false, copy: None, shut: false, collects: None, relay: None, resting: false, lending: HashSet::new(), rest_due: false, reads: HashMap::new(), allowed: HashMap::new(), off: Vec::new(), sharing: Vec::new(), shared: None, share_watched: false, reading: 0, background: false, fresh: None, photos: None };
        let client = Arc::new(SpaceClient { dir, home, emit, inner: Mutex::new(inner), wake: Condvar::new(), secrets: Mutex::new(()), count: AtomicU64::new(0) });
        let seen = client.inner.lock().unwrap().member.as_ref().map(|member| member.seen);
        if let Some(seen) = seen {
            // Before the UI asks, so that what it shows starts from the copy.
            let shut = seen.is_some_and(|seen| now().saturating_sub(Duration::from_secs(seen)) > SHUT_AFTER);
            client.inner.lock().unwrap().shut = shut;
            client.changed();
            if !shut {
                client.show_copy();
            }
            client.start();
        }
        client
    }

    // ---- what the UI sees ------------------------------------------------------------------------------------------

    /// `{ member, reach?, problem?, lastSeen?, copyShut?, spaceId?, deviceId?, devices, unsaved, joining, pairing }`.
    pub fn status(&self) -> Value {
        let inner = self.inner.lock().unwrap();
        let joining = match &inner.joining {
            Joining::None => Value::Null,
            Joining::Dialing => json!({ "state": "dialing" }),
            Joining::Confirm(digits) => json!({ "state": "confirm", "digits": digits }),
            Joining::Code(error) => json!({ "state": "code", "error": error }),
            Joining::Joined => json!({ "state": "joined" }),
            Joining::Failed(error) => json!({ "state": "failed", "error": error }),
        };
        let pairing = match &inner.pairing {
            Pairing::None => Value::Null,
            Pairing::Starting => json!({ "state": "starting" }),
            Pairing::Waiting(code, _) => json!({ "state": "waiting", "link": code.link().as_str() }),
            Pairing::Confirm(code, device) => json!({ "state": "confirm", "digits": code.digits(device), "name": device["name"], "platform": device["platform"] }),
            Pairing::Added(name) => json!({ "state": "added", "name": name }),
            Pairing::Ended => json!({ "state": "ended" }),
            Pairing::Failed(error) => json!({ "state": "failed", "error": error }),
        };
        let Some(member) = &inner.member else { return json!({ "member": false, "devices": [], "unsaved": false, "joining": joining, "pairing": pairing }) };
        // This device first.
        let mut devices: Vec<_> = member.roster.devices().iter().map(|device| json!({ "id": device.id, "name": device.name, "platform": device.platform, "own": device.id == member.id() })).collect();
        devices.sort_by_key(|device| device["own"] != true);
        json!({
            "member": true, "reach": inner.reach.name(), "problem": inner.problem, "lastSeen": member.seen, "copyShut": inner.shut, "spaceId": member.roster.space(),
            "deviceId": member.id(), "devices": devices, "unsaved": inner.unsaved, "joining": joining, "pairing": pairing,
        })
    }

    fn changed(&self) {
        (self.emit)(json!({ "type": "space-status", "status": self.status() }));
    }

    fn set_reach(&self, reach: Reach) {
        let mut inner = self.inner.lock().unwrap();
        if inner.member.is_none() || inner.reach == reach {
            return;
        }
        inner.reach = reach;
        drop(inner);
        self.changed();
    }

    // ---- what is kept ----------------------------------------------------------------------------------------------

    fn load(&self) -> Option<Secrets> {
        let text = self.home.read().ok()??;
        serde_json::from_str(&text).ok()
    }

    fn save(&self, secrets: &Secrets) -> Result<(), String> {
        let text = Zeroizing::new(serde_json::to_string(secrets).map_err(|e| e.to_string())?);
        self.home.write(&text)
    }

    /// Changes the secrets, all or nothing.
    fn change_secrets(&self, change: impl FnOnce(&mut Secrets)) -> Result<(), String> {
        let _one = self.secrets.lock().unwrap();
        let mut secrets = self.load().ok_or(DAMAGED)?;
        change(&mut secrets);
        self.save(&secrets)
    }

    fn keep(&self, member: &Member) {
        if let Err(error) = replace(&self.dir.join("space.json"), member.json().to_string().as_bytes()) {
            log::warn!("what this device knows of its space couldn't be kept: {error}");
        }
    }

    /// Changes what is known of the space, and keeps it.
    fn change_member(&self, change: impl FnOnce(&mut Member)) {
        let mut inner = self.inner.lock().unwrap();
        if let Some(member) = &mut inner.member {
            change(member);
            self.keep(member);
        }
    }

    // ---- notifications ---------------------------------------------------------------------------------------------

    /// Collects this device's notifications from the relay while it isn't connected, or no longer.
    pub fn collect(&self, on: bool) {
        {
            let mut inner = self.inner.lock().unwrap();
            if inner.collects.replace(on) == Some(on) {
                return;
            }
        }
        self.settle();
    }

    /// Tells the space where this device collects, as it is wanted now, and keeps what that takes.
    fn settle(&self) {
        let (member, on, relay) = {
            let inner = self.inner.lock().unwrap();
            let Some(member) = inner.member.clone() else { return };
            let Some(on) = inner.collects else { return };
            (member, on, inner.relay.clone())
        };
        let there = self.conn().ok();
        if !on {
            self.home.keep_place(None);
            if let Some(conn) = there {
                let _ = self.put(&conn, &json!({ "type": "push", "requestId": self.own_id(), "address": null }));
            }
            return;
        }
        // Until it is there: a server without a relay has none to name.
        let Some((conn, relay)) = there.zip(relay) else { return };
        let Some(secrets) = self.load() else { return };
        let secret = match &secrets.push {
            Some(secret) => secret.clone(),
            None => {
                let Ok(new) = random_key() else { return };
                if self.change_secrets(|secrets| secrets.push = Some(new.to_string())).is_err() {
                    return;
                }
                new.to_string()
            }
        };
        let place = Place { relay, secret, private: secrets.notification.clone(), space: member.roster.space().to_owned(), device: member.id().to_owned() };
        let said = self.put(&conn, &json!({ "type": "push", "requestId": self.own_id(), "address": collect::address_of(&place.secret) }));
        if said.is_ok() {
            self.home.keep_place(Some(&place));
        }
    }

    /// The app left the screen: what is said to this device from now on is collected, and the tunnel can rest.
    pub fn rest(&self) {
        let mut inner = self.inner.lock().unwrap();
        // Only once somebody else listens.
        if inner.collects != Some(true) || inner.relay.is_none() {
            return;
        }
        if !inner.lending.is_empty() {
            inner.rest_due = true;
            return;
        }
        inner.resting = true;
        if let Some(conn) = inner.conn.take() {
            conn.close();
        }
    }

    /// The UI saw to a notice of the space's. Until then the space takes it for lost, and sends it through the relay: the
    /// UI may be gone while the connection isn't.
    pub fn noticed(&self, id: &str) {
        if let Ok(conn) = self.conn() {
            let _ = self.put(&conn, &json!({ "type": "noticed", "id": id }));
        }
    }

    /// A call of this device's tools was answered, or nobody waits for it any more.
    fn lent(&self, call: &str) {
        let mut inner = self.inner.lock().unwrap();
        inner.lending.remove(call);
        if inner.lending.is_empty() && std::mem::take(&mut inner.rest_due) {
            drop(inner);
            self.rest();
        }
    }

    // ---- this device's copy ----------------------------------------------------------------------------------------

    fn copy(&self) -> Option<Arc<Copy>> {
        {
            let inner = self.inner.lock().unwrap();
            inner.member.as_ref()?;
            if let Some(copy) = &inner.copy {
                return Some(copy.clone());
            }
        }
        // Off the lock: the key store can take a while.
        let key = self.home.copy_key()?;
        let mut inner = self.inner.lock().unwrap();
        inner.member.as_ref()?;
        Some(inner.copy.get_or_insert_with(|| Copy::open(self.dir.join("copy"), key)).clone())
    }

    /// Tells the UI what the space last showed, as if it said it again.
    fn show_copy(&self) {
        for message in self.copy().map(|copy| copy.shown()).unwrap_or_default() {
            (self.emit)(json!({ "type": "space-message", "message": message }));
        }
    }

    /// Shows a copy that was shut, once the owner authenticated. `false` when that was cancelled.
    pub fn open_copy(&self, authenticate: impl FnOnce() -> bool) -> bool {
        if !self.inner.lock().unwrap().shut {
            return true;
        }
        if !authenticate() {
            return false;
        }
        // The space may have been reached meanwhile, and what it sent is newer.
        if std::mem::take(&mut self.inner.lock().unwrap().shut) {
            self.show_copy();
            self.changed();
        }
        true
    }

    fn queue(&self) -> Option<Queue> {
        self.inner.lock().unwrap().member.as_ref()?;
        Some(Queue::at(self.dir.join("queue"), self.home.copy_key()?))
    }

    /// Keeps a message that waits to be sent.
    pub fn queue_put(&self, id: &str, message: &str) -> Result<(), String> {
        self.queue().ok_or(NOT_KEPT)?.put(id, message).map_err(|error| {
            log::warn!("a waiting message couldn't be kept: {error}");
            NOT_KEPT.into()
        })
    }

    pub fn queue_remove(&self, id: &str) -> Result<(), String> {
        self.queue().ok_or(NOT_KEPT)?.remove(id).map_err(|error| error.to_string())
    }

    /// What waits to be sent; nothing while the copy is shut.
    pub fn queue_all(&self) -> Vec<String> {
        let shut = self.inner.lock().unwrap().shut;
        if shut { Vec::new() } else { self.queue().map(|queue| queue.all()).unwrap_or_default() }
    }

    /// How many bytes this device's copy takes.
    pub fn copy_size(&self) -> u64 {
        self.copy().map_or(0, |copy| copy.size())
    }

    /// Clear This Device's Copy. What is on screen stays until the app closes.
    pub fn clear_copy(&self) {
        if let Some(copy) = self.copy() {
            copy.clear();
        }
    }

    /// The answer this device has to a read, when the space can't be asked.
    fn answer_from_copy(&self, message: &Value) -> bool {
        let inner = self.inner.lock().unwrap();
        if inner.shut || inner.member.is_none() {
            return false;
        }
        drop(inner);
        let kept = copy::question(message).and_then(|question| self.copy()?.answer(&question));
        let Some((result, at)) = kept else { return false };
        (self.emit)(json!({ "type": "space-message", "message": { "type": "reply", "requestId": message["requestId"], "ok": true, "result": result, "copiedAt": at } }));
        true
    }

    /// Keeps what the space showed or answered.
    fn keep_copy(&self, kind: &str, message: &Value) {
        if !matches!(kind, "state" | "thread" | "reply") {
            return;
        }
        let at = now().as_secs();
        let question = {
            let mut inner = self.inner.lock().unwrap();
            if let Some(member) = inner.member.as_mut().filter(|member| member.seen.is_none_or(|seen| seen + SEEN_EVERY <= at)) {
                member.seen = Some(at);
                self.keep(member);
            }
            if kind == "reply" { inner.reads.remove(message["requestId"].as_str().unwrap_or_default()) } else { None }
        };
        match question {
            Some(question) if message["ok"] == true => {
                if let Some(copy) = self.copy() {
                    copy.answered(&question, &message["result"], at);
                }
            }
            None if kind != "reply" => {
                if let Some(copy) = self.copy() {
                    copy.heard(message);
                }
            }
            _ => {}
        }
    }

    // ---- the connection --------------------------------------------------------------------------------------------

    fn start(self: &Arc<Self>) {
        let epoch = {
            let mut inner = self.inner.lock().unwrap();
            inner.epoch += 1;
            inner.reach = Reach::Connecting;
            (inner.stay_locked, inner.problem) = (false, None);
            inner.unsaved = self.load().is_some_and(|secrets| secrets.recovery.is_some());
            inner.epoch
        };
        let client = self.clone();
        std::thread::spawn(move || client.run(epoch));
    }

    fn is_now(&self, epoch: u64) -> bool {
        self.inner.lock().unwrap().epoch == epoch
    }

    /// Stays connected while this membership lasts, waiting longer after each try that failed.
    fn run(self: Arc<Self>, epoch: u64) {
        let mut wait = Duration::from_secs(1);
        while self.is_now(epoch) {
            {
                let resting = self.wake.wait_while(self.inner.lock().unwrap(), |inner| inner.resting && inner.epoch == epoch).unwrap();
                if resting.epoch != epoch {
                    return;
                }
            }
            let reached = self.connect(epoch);
            let mut inner = self.inner.lock().unwrap();
            if inner.epoch != epoch {
                return;
            }
            wait = if reached { Duration::from_secs(1) } else { (wait * 2).min(LONGEST_WAIT) };
            let until = Instant::now() + wait;
            while !inner.woken && inner.epoch == epoch {
                let Some(left) = until.checked_duration_since(Instant::now()).filter(|left| !left.is_zero()) else { break };
                inner = self.wake.wait_timeout(inner, left).unwrap().0;
            }
            if std::mem::take(&mut inner.woken) {
                wait = Duration::from_secs(1);
            }
        }
    }

    /// Ends the connection for good, and keeps everything.
    #[cfg(test)]
    pub fn close(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.epoch += 1;
        if let Some(conn) = inner.conn.take() {
            conn.close();
        }
        self.wake.notify_all();
    }

    /// The app is on screen again: dials at once instead of waiting.
    pub fn wake(self: &Arc<Self>) {
        let mut inner = self.inner.lock().unwrap();
        (inner.resting, inner.rest_due) = (false, false);
        if std::mem::take(&mut inner.background) {
            // What can be read only now was left out.
            inner.shared = None;
        }
        if inner.conn.is_none() && inner.member.is_some() {
            inner.woken = true;
            self.wake.notify_all();
        }
        drop(inner);
        self.share_after(SHARE_SOON);
    }

    // ---- what this device shares ahead of time (server.md "Device tools") --------------------------------------------

    /// Shares again when the last time is longer ago than this.
    fn share_after(self: &Arc<Self>, after: Duration) {
        let due = self.inner.lock().unwrap().shared.is_none_or(|at| at.elapsed() >= after);
        if due {
            self.share(false);
        }
    }

    /// Reads what the person has this device share, and sends it. `ask`: they just turned it on here.
    pub fn share(self: &Arc<Self>, ask: bool) {
        // Without a connection it is tried again with the next one.
        if self.conn().is_err() {
            return;
        }
        let kinds: Vec<String> = {
            let mut inner = self.inner.lock().unwrap();
            // The system gives no position while the app isn't on screen.
            let kinds: Vec<String> = inner.sharing.iter().filter(|kind| !inner.off.contains(kind) && !(inner.background && *kind == "location")).cloned().collect();
            if kinds.is_empty() {
                return;
            }
            inner.shared = Some(Instant::now());
            inner.reading += 1;
            kinds
        };
        let client = self.clone();
        // The person may take a while to answer, and a position to be found.
        std::thread::spawn(move || {
            for kind in kinds {
                match client.home.ahead(&kind, ask) {
                    Ok(result) => {
                        if let Ok(conn) = client.conn() {
                            let _ = client.put(&conn, &json!({ "type": "tool-data", "group": kind, "result": result }));
                        }
                    }
                    Err(error) => log::info!("nothing to share of {kind}: {error}"),
                }
            }
            client.inner.lock().unwrap().reading -= 1;
        });
    }

    /// Whether something that can be read in the background was shared longer ago than `after`, and the app isn't
    /// connected, which would see to it.
    pub fn is_stale(&self, after: Duration) -> bool {
        let inner = self.inner.lock().unwrap();
        inner.conn.is_none() && inner.sharing.iter().any(|kind| kind != "location" && !inner.off.contains(kind)) && inner.shared.is_none_or(|at| at.elapsed() >= after)
    }

    /// Connects for a moment to share anew, with the app off the screen, and rests again if it did before. Resolves
    /// whether it shared.
    pub fn freshen(self: &Arc<Self>, within: Duration) -> bool {
        let rested = {
            let mut inner = self.inner.lock().unwrap();
            if inner.member.is_none() || inner.background {
                return false;
            }
            inner.background = true;
            inner.shared = None;
            let rested = std::mem::take(&mut inner.resting);
            if inner.conn.is_none() {
                inner.woken = true;
                self.wake.notify_all();
            }
            rested
        };
        // Connected already: no word of the space's will start it.
        self.share(false);
        let until = Instant::now() + within;
        let done = loop {
            let inner = self.inner.lock().unwrap();
            if !inner.background {
                // The app is back, and goes on by itself.
                return true;
            }
            if inner.shared.is_some() && inner.reading == 0 {
                break true;
            }
            drop(inner);
            if Instant::now() > until {
                break false;
            }
            std::thread::sleep(Duration::from_millis(100));
        };
        if std::mem::take(&mut self.inner.lock().unwrap().background) && rested {
            self.rest();
        }
        done
    }

    /// Takes in what the space says this device shares. `first`: it is the first word of a connection.
    fn hear_sharing(self: &Arc<Self>, state: &Value, first: bool) {
        let (more, watch) = {
            let mut inner = self.inner.lock().unwrap();
            let Some(id) = inner.member.as_ref().map(|member| member.id().to_owned()) else { return };
            let now: Vec<String> = state["sharing"][&id].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_owned).collect();
            let more = now.iter().any(|kind| !inner.sharing.contains(kind));
            inner.sharing = now;
            let watch = !inner.sharing.is_empty() && !inner.share_watched;
            inner.share_watched |= watch;
            let fresh = inner.sharing.iter().any(|kind| kind != "location" && !inner.off.contains(kind));
            let said = inner.fresh.replace(fresh) != Some(fresh);
            drop(inner);
            if said {
                self.home.keep_fresh(fresh);
            }
            (more, watch)
        };
        if more {
            self.share(false);
        } else {
            self.share_after(if first { SHARE_SOON } else { SHARE_EVERY });
        }
        if watch {
            let client = Arc::downgrade(self);
            std::thread::spawn(move || {
                loop {
                    std::thread::sleep(SHARE_SOON);
                    let Some(client) = client.upgrade() else { return };
                    client.share_after(SHARE_EVERY);
                }
            });
        }
    }

    /// One connection, from dialing to its end. Resolves whether the space was reached: a server that isn't it, or that
    /// this app can't speak with, is tried less and less often.
    fn connect(self: &Arc<Self>, epoch: u64) -> bool {
        // A phone that is locked can't read them: the next try may.
        let Some(secrets) = self.load() else {
            self.set_reach(Reach::Unreachable);
            return false;
        };
        let dialed = tailcat::Client::new(&secrets.address, &secrets.tunnel).and_then(|client| client.dial_tcp(PORT, DIAL).map(|conn| (client, Arc::new(conn))));
        drop(secrets);
        let Ok((client, conn)) = dialed else {
            // What the last connection found out about the server says more than that this one failed.
            if !matches!(self.inner.lock().unwrap().reach, Reach::Replaced | Reach::Tampered | Reach::AppOld | Reach::ServerOld) {
                self.set_reach(Reach::Unreachable);
            }
            return false;
        };
        {
            let mut inner = self.inner.lock().unwrap();
            if inner.epoch != epoch || inner.resting {
                return false;
            }
            inner.conn = Some(conn.clone());
        }
        let quiet = Arc::new(AtomicU32::new(0));
        watch(&conn, quiet.clone());
        let mut session = Session::default();
        if self.hello(&conn).is_ok() {
            let (mut pending, mut buffer) = (Zeroizing::new(Vec::new()), vec![0; 1 << 16]);
            'read: while let Ok(count @ 1..) = conn.read(&mut buffer) {
                quiet.store(0, Ordering::SeqCst);
                pending.extend_from_slice(&buffer[..count]);
                while let Some(end) = pending.iter().position(|byte| *byte == b'\n') {
                    let rest = pending.split_off(end + 1);
                    let said = std::mem::replace(&mut *pending, rest);
                    if !self.is_now(epoch) {
                        break 'read;
                    }
                    if let Ok(message) = serde_json::from_slice::<Value>(&said)
                        && !self.hear(&conn, &mut session, message)
                    {
                        break 'read;
                    }
                }
                if pending.len() > LONGEST {
                    break;
                }
            }
        }
        conn.close();
        drop(client);
        self.ended(epoch, session.checked);
        session.checked
    }

    /// The connection is over: nobody will be answered any more, and a code shown for it is spent.
    fn ended(&self, epoch: u64, heard: bool) {
        let mut inner = self.inner.lock().unwrap();
        if inner.epoch != epoch {
            return;
        }
        inner.conn = None;
        inner.waiting.clear();
        inner.reads.clear();
        if matches!(inner.pairing, Pairing::Starting | Pairing::Waiting(..) | Pairing::Confirm(..)) {
            inner.pairing = Pairing::Ended;
        }
        if matches!(inner.reach, Reach::Connecting | Reach::Connected | Reach::Unlocking) {
            // At rest nothing is wrong: it is dialed as the app comes back.
            inner.reach = if inner.resting { Reach::Connecting } else { Reach::Unreachable };
        }
        if let Some(member) = inner.member.as_mut().filter(|_| heard) {
            member.seen = Some(now().as_secs());
            self.keep(member);
        }
        drop(inner);
        (self.emit)(json!({ "type": "space-gone" }));
        self.changed();
    }

    fn hello(&self, conn: &Conn) -> Result<(), String> {
        self.put(conn, &json!({ "type": "hello", "versions": versions::ours(), "serves": self.home.serves(), "zone": self.home.zone(), "streamUpdates": true }))
    }

    fn put(&self, conn: &Conn, message: &Value) -> Result<(), String> {
        conn.write_within(&line(message), WRITE).map_err(|_| {
            // Part of it may have gone, so nothing can follow it.
            conn.close();
            AWAY.to_owned()
        })
    }

    fn own_id(&self) -> String {
        format!("{OWN}{}", self.count.fetch_add(1, Ordering::Relaxed))
    }

    /// Handles one message of the space. False when the connection has to end.
    fn hear(self: &Arc<Self>, conn: &Conn, session: &mut Session, message: Value) -> bool {
        let kind = message["type"].as_str().unwrap_or_default();
        match kind {
            "pong" => {}
            "removed" => {
                self.forget();
                (self.emit)(json!({ "type": "space-removed" }));
                self.changed();
                return false;
            }
            "roster" => return self.check(conn, session, &message),
            "outdated" => {
                // Its roster isn't read: that may be written another way.
                if let Err(behind) = versions::shared(&message["versions"]) {
                    self.set_reach(if behind == Behind::Us { Reach::AppOld } else { Reach::ServerOld });
                }
                return false;
            }
            // Nothing else counts from a server that hasn't shown which it is.
            _ if !session.checked => {}
            "locked" => {
                if std::mem::take(&mut session.open) {
                    // It was open and is locked now, which somebody did on purpose.
                    self.inner.lock().unwrap().stay_locked = true;
                }
                session.greeted = false;
                if self.inner.lock().unwrap().stay_locked {
                    self.set_reach(Reach::Locked);
                } else if session.tried.is_empty() {
                    self.set_reach(Reach::Unlocking);
                    self.try_next(conn, session);
                } else {
                    self.set_reach(Reach::Unlocking);
                }
            }
            // Another device opened it, which this one's hello came too early for.
            "unlocked" => {
                self.inner.lock().unwrap().stay_locked = false;
                if !session.open && !std::mem::replace(&mut session.greeted, true) {
                    return self.hello(conn).is_ok();
                }
            }
            "welcome" => {
                self.inner.lock().unwrap().relay = message["relay"].as_str().map(str::to_owned);
            }
            "space-key" => self.new_key(conn, session, message["sealed"].as_str().unwrap_or_default()),
            "reply" if message["requestId"].as_str().is_some_and(|id| id.starts_with(OWN) || self.inner.lock().unwrap().waiting.contains_key(id)) => {
                let id = message["requestId"].as_str().unwrap_or_default();
                let result = if message["ok"] == true { Ok(()) } else { Err(message["error"].as_str().unwrap_or("The server refused that.").to_owned()) };
                if let Some(key) = session.tried.remove(id) {
                    self.tried(conn, session, &key, result);
                } else if let Some(waiter) = self.inner.lock().unwrap().waiting.remove(id) {
                    let _ = waiter.send(result);
                }
            }
            "tool-call" => self.lend(message),
            // Whatever it finds by then is dropped there.
            "tool-cancel" => self.lent(message["callId"].as_str().unwrap_or_default()),
            "pair-ready" | "pair-request" | "pair-ended" => self.pairing_step(conn, kind, &message),
            _ => {
                if kind == "state" {
                    let first = !std::mem::replace(&mut session.open, true);
                    {
                        let mut inner = self.inner.lock().unwrap();
                        (inner.stay_locked, inner.problem, inner.shut) = (false, None, false);
                        inner.off = message["toolGroups"].as_object().into_iter().flatten().filter(|(_, on)| **on == false).map(|(group, _)| group.clone()).collect();
                    }
                    self.set_reach(Reach::Connected);
                    if first {
                        self.settle();
                    }
                    self.hear_sharing(&message, first);
                    // Off until the space says it is on.
                    let photos = message["toolGroups"]["photos"] == true;
                    if self.inner.lock().unwrap().photos.replace(photos) != Some(photos) {
                        self.home.search_photos(photos);
                    }
                }
                self.keep_copy(kind, &message);
                (self.emit)(json!({ "type": "space-message", "message": message }));
            }
        }
        true
    }

    /// Runs a tool of this device for its person's bots (server.md "Device tools"), beside whatever else comes. One it
    /// doesn't lend is refused, whoever asks.
    pub(super) fn lend(self: &Arc<Self>, call: Value) {
        let client = self.clone();
        let id = call["callId"].as_str().unwrap_or_default().to_owned();
        self.inner.lock().unwrap().lending.insert(id.clone());
        std::thread::spawn(move || {
            let tool = call["tool"].as_str().unwrap_or_default();
            let lent = client.home.serves().contains(&tool);
            let done = match client.may(tool, &call) {
                _ if !lent => Err(format!("unavailable: this device has no {tool}")),
                Err(refused) => Err(refused.to_owned()),
                Ok(()) => client.home.run_tool(tool, &call["args"], call["here"] == true),
            };
            let mut answer = json!({ "type": "tool-result", "callId": call["callId"] });
            match done {
                Ok(result) => answer["result"] = result,
                Err(error) => answer["error"] = json!(error),
            }
            // On the connection there is now: the space knows whom it asked.
            if let Ok(conn) = client.conn() {
                let _ = client.put(&conn, &answer);
            }
            client.lent(&id);
        });
    }

    /// Whether a call may run: one that always asks needs the person's own Allow for exactly that, which counts once.
    fn may(&self, tool: &str, call: &Value) -> Result<(), &'static str> {
        let mut inner = self.inner.lock().unwrap();
        if inner.off.iter().any(|group| tool.split('_').next() == Some(group)) {
            return Err("The user turned that off.");
        }
        if !proof::PROVEN.contains(&tool) {
            return Ok(());
        }
        let now = now().as_millis() as u64;
        let roster = &inner.member.as_ref().ok_or(NO_SPACE)?.roster;
        let id = proof::check(roster, &call["approval"], tool, &call["args"], now)?;
        inner.allowed.retain(|_, until| *until >= now);
        match inner.allowed.insert(id, now + 2 * proof::COUNTS_FOR) {
            Some(_) => Err("The user allowed that once, and it was done."),
            None => Ok(()),
        }
    }

    /// The space names the server's generation and its roster (devices.md "The roster", server.md "Moving the server").
    fn check(&self, conn: &Conn, session: &mut Session, message: &Value) -> bool {
        let generation = message["generation"].as_u64().unwrap_or(0);
        let Some(entries) = message["entries"].as_array() else { return true };
        let Some(member) = self.inner.lock().unwrap().member.clone() else { return false };
        if generation < member.generation {
            self.set_reach(Reach::Replaced);
            return false;
        }
        match member.roster.follow(entries) {
            Ok(next) => self.change_member(|member| (member.roster, member.generation) = (next, generation)),
            Err(_) if Roster::from_entries(entries).is_ok_and(|theirs| !theirs.entries().is_empty() && member.roster.begins_with(&theirs)) => {
                // Restored from before the latest changes, which this device still has.
                self.change_member(|member| member.generation = generation);
                if self.put(conn, &json!({ "type": "roster", "requestId": self.own_id(), "entries": member.roster.entries() })).is_err() {
                    return false;
                }
            }
            Err(_) => {
                self.set_reach(Reach::Tampered);
                return false;
            }
        }
        session.checked = true;
        self.changed();
        true
    }

    // ---- the space key ---------------------------------------------------------------------------------------------

    fn send_key(&self, conn: &Conn, session: &mut Session, key: Zeroizing<String>) {
        let id = self.own_id();
        // Written by hand, so that no copy of the key stays in a JSON value.
        let text = Zeroizing::new(format!("{{\"type\":\"unlock\",\"requestId\":\"{id}\",\"key\":\"{}\"}}\n", key.as_str()));
        session.tried.insert(id, key);
        if conn.write_within(text.as_bytes(), WRITE).is_err() {
            conn.close();
        }
    }

    /// Tries this device's keys one after the other: the one it uses, one that was on its way, and those before, since a
    /// space that was restored is under the key of its backup.
    fn try_next(&self, conn: &Conn, session: &mut Session) {
        if session.left.is_none() {
            let Some(secrets) = self.load() else {
                self.no_key(DAMAGED.into());
                return;
            };
            let all = std::iter::once(&secrets.key).chain(&secrets.next).chain(&secrets.before);
            let mut keys: Vec<_> = all.map(|key| Zeroizing::new(key.clone())).collect();
            keys.reverse();
            session.left = Some(keys);
        }
        if let Some(key) = session.left.as_mut().and_then(Vec::pop) {
            self.send_key(conn, session, key);
        }
    }

    fn no_key(&self, problem: String) {
        self.inner.lock().unwrap().problem = Some(problem);
        self.set_reach(Reach::NoKey);
    }

    /// The space answered a key. The one it took is the one to keep, whatever came since.
    fn tried(&self, conn: &Conn, session: &mut Session, key: &str, result: Result<(), String>) {
        match result {
            Ok(()) => {
                let kept = self.change_secrets(|secrets| {
                    if secrets.key != key {
                        secrets.before.retain(|before| before != key);
                        let old = std::mem::replace(&mut secrets.key, key.to_owned());
                        secrets.before.insert(0, old);
                    }
                    if secrets.next.as_deref() == Some(key) {
                        secrets.next = None;
                    }
                });
                if let Err(error) = kept {
                    log::error!("the space key couldn't be kept: {error}");
                }
                session.left = None;
                // It said `locked` to the first hello.
                if !session.open && !std::mem::replace(&mut session.greeted, true) && self.hello(conn).is_err() {
                    log::warn!("the space was lost as it opened");
                }
            }
            // An open space goes on: this was a new key that isn't its own.
            Err(_) if session.open => {}
            Err(error) => {
                self.try_next(conn, session);
                if session.tried.is_empty() {
                    session.left = None;
                    self.no_key(error);
                }
            }
        }
    }

    /// A new space key, sealed to this device. It is kept beside the one in use until the space took it.
    fn new_key(&self, conn: &Conn, session: &mut Session, sealed: &str) {
        let Some(member) = self.inner.lock().unwrap().member.clone() else { return };
        let opened = self.load().and_then(|secrets| STANDARD.decode(&secrets.sealing).ok().map(Zeroizing::new)).and_then(|private| seal::open(sealed, member.roster.space(), member.id(), &private));
        let Some(key) = opened.map(|key| Zeroizing::new(STANDARD.encode(&*key))) else {
            return log::warn!("a space key that isn't for this device");
        };
        if let Err(error) = self.change_secrets(|secrets| secrets.next = Some(key.to_string())) {
            // Without it here, nothing would open the space once it changed.
            return log::error!("the new space key couldn't be kept: {error}");
        }
        self.send_key(conn, session, key);
    }

    // ---- requests --------------------------------------------------------------------------------------------------

    fn conn(&self) -> Result<Arc<Conn>, String> {
        let inner = self.inner.lock().unwrap();
        if inner.member.is_none() {
            return Err(NO_SPACE.into());
        }
        // One that isn't checked yet gets nothing.
        if matches!(inner.reach, Reach::Connecting | Reach::Unreachable | Reach::Replaced | Reach::Tampered | Reach::AppOld | Reach::ServerOld) {
            return Err(AWAY.into());
        }
        inner.conn.clone().ok_or_else(|| AWAY.into())
    }

    /// Sends a request of this side and waits for the answer.
    fn ask(&self, mut message: Value) -> Result<(), String> {
        let id = self.own_id();
        message["requestId"] = json!(id);
        self.ask_as(&id, &message)
    }

    fn ask_as(&self, id: &str, message: &Value) -> Result<(), String> {
        let conn = self.conn()?;
        let (sender, answer) = mpsc::channel();
        self.inner.lock().unwrap().waiting.insert(id.to_owned(), sender);
        let sent = self.put(&conn, message);
        let result = sent.and_then(|()| answer.recv_timeout(ANSWER).map_err(|_| AWAY.to_owned())?);
        self.inner.lock().unwrap().waiting.remove(id);
        result
    }

    /// Gives the space a key for a service, which it tries first, or with none removes the one it has (trust.md
    /// "Secrets"). An MCP server's token is for `origin` alone. Nothing of it is kept here. `false` when authentication was cancelled.
    pub fn set_key(&self, service: &str, origin: Option<&str>, key: Option<&str>, reason: &str) -> Result<bool, String> {
        self.conn()?;
        let space = self.inner.lock().unwrap().member.as_ref().map(|member| member.roster.space().to_owned()).ok_or(NO_SPACE)?;
        let approver = self.home.approver(false)?;
        // Its ID begins with the time it was made (devices.md "Signed approvals").
        let id = format!("{}-{}", now().as_millis(), self.own_id());
        let mut message = json!({ "type": "secret", "service": service });
        if let Some(origin) = origin {
            message["origin"] = json!(origin);
        }
        if let Some(key) = key {
            message["value"] = json!(key);
        }
        let signature = approver.sign(&command_bytes(&space, &id, &message), reason);
        message["requestId"] = json!(id);
        let asked = signature.map(|signature| signature.map(|signature| {
            message["signature"] = json!(STANDARD.encode(signature));
            self.ask_as(&id, &message)
        }));
        if let Value::String(mut key) = message["value"].take() {
            key.zeroize();
        }
        asked?.map_or(Ok(false), |answer| answer.map(|()| true))
    }

    /// Sends a message of the UI. What it claims about authentication is dropped: only a signature counts.
    pub fn send(&self, mut message: Value) -> Result<(), String> {
        clean(&mut message)?;
        let there = self.inner.lock().unwrap().reach == Reach::Connected;
        if !there && self.answer_from_copy(&message) {
            return Ok(());
        }
        let conn = self.conn()?;
        if let (Some(question), Some(id)) = (copy::question(&message), message["requestId"].as_str()) {
            self.inner.lock().unwrap().reads.insert(id.to_owned(), question);
        }
        self.put(&conn, &message)
    }

    /// Allow, or another message that needs a signature, once the owner authenticated. Resolves whether it was sent. Its
    /// ID begins with the time it was made (devices.md "Signed approvals").
    pub fn send_signed(&self, mut message: Value, reason: &str) -> Result<bool, String> {
        clean(&mut message)?;
        let conn = self.conn()?;
        let space = self.inner.lock().unwrap().member.as_ref().map(|member| member.roster.space().to_owned()).ok_or(NO_SPACE)?;
        let id = message["requestId"].as_str().filter(|id| id.split_once('-').is_some_and(|(at, _)| at.parse::<u64>().is_ok())).ok_or("A signed message needs the time in its ID.")?.to_owned();
        let command = if message["type"] == "bot-request" { &message["command"] } else { &message };
        let Some(signature) = self.home.approver(false)?.sign(&command_bytes(&space, &id, command), reason)? else { return Ok(false) };
        message["signature"] = json!(STANDARD.encode(signature));
        self.put(&conn, &message)?;
        Ok(true)
    }

    /// Signs one change of the roster, which asks for authentication. `None` when that was cancelled.
    fn signed(&self, mut entry: Value, reason: &str) -> Result<Option<Value>, String> {
        {
            let inner = self.inner.lock().unwrap();
            let member = inner.member.as_ref().ok_or(NO_SPACE)?;
            entry["after"] = json!(member.roster.last());
            entry["by"] = json!(member.id());
        }
        let Some(signature) = self.home.approver(false)?.sign(&entry_bytes(&entry), reason)? else { return Ok(None) };
        entry["signature"] = json!(STANDARD.encode(signature));
        Ok(Some(entry))
    }

    /// Lock Now. It stays locked until somebody unlocks it on a device.
    pub fn lock(&self) -> Result<(), String> {
        self.inner.lock().unwrap().stay_locked = true;
        let locked = self.ask(json!({ "type": "lock" }));
        if locked.is_err() {
            self.inner.lock().unwrap().stay_locked = false;
        }
        locked
    }

    /// Unlocks a space that somebody locked, now or as soon as it is reached.
    pub fn unlock(&self) {
        let conn = {
            let mut inner = self.inner.lock().unwrap();
            inner.stay_locked = false;
            inner.woken = inner.conn.is_none();
            self.wake.notify_all();
            inner.conn.clone().filter(|_| matches!(inner.reach, Reach::Locked | Reach::NoKey))
        };
        // The answer, `locked`, has the key sent.
        if let Some(conn) = conn {
            let _ = self.hello(&conn);
        }
    }

    /// Remove…, for another device. Resolves whether it was: `false` when authentication was cancelled.
    pub fn remove(&self, id: &str, reason: &str) -> Result<bool, String> {
        self.conn()?;
        let Some(entry) = self.signed(json!({ "op": "remove", "id": id }), reason)? else { return Ok(false) };
        self.ask(json!({ "type": "device-change", "entry": entry }))?;
        Ok(true)
    }

    /// Another device's name, for what authentication says it is for.
    pub fn name_of(&self, id: &str) -> Option<String> {
        self.inner.lock().unwrap().member.as_ref()?.roster.device(id).map(|device| device.name.clone())
    }

    /// Whether a change of the roster can be made now.
    pub fn is_reached(&self) -> bool {
        self.conn().is_ok()
    }

    /// Leave This Server…: takes this device off the roster when the space can be reached, and forgets the space.
    pub fn leave(&self, reason: &str) -> Result<bool, String> {
        let id = self.inner.lock().unwrap().member.as_ref().map(|member| member.id().to_owned()).ok_or(NO_SPACE)?;
        if self.conn().is_ok() {
            let Some(entry) = self.signed(json!({ "op": "remove", "id": id }), reason)? else { return Ok(false) };
            let asked = self.ask(json!({ "type": "device-change", "entry": entry }));
            // The space may have said `removed` before it answered.
            if asked.is_err() && self.inner.lock().unwrap().member.is_some() {
                return asked.map(|()| true);
            }
        }
        self.forget();
        self.changed();
        Ok(true)
    }

    /// Deletes everything this device has of the space.
    fn forget(&self) {
        let _one = self.secrets.lock().unwrap();
        let mut inner = self.inner.lock().unwrap();
        // The file first: without it the app starts without a space, whatever became of the rest.
        let _ = std::fs::remove_file(self.dir.join("space.json"));
        self.home.erase();
        self.home.forget_approver();
        // The key too: what of it a disk may still hold opens with nothing.
        self.home.forget_copy_key();
        self.home.keep_place(None);
        self.home.keep_fresh(false);
        self.home.search_photos(false);
        (inner.sharing, inner.shared, inner.fresh, inner.photos) = (Vec::new(), None, None, None);
        (inner.relay, inner.resting, inner.rest_due) = (None, false, false);
        match inner.copy.take() {
            Some(copy) => copy.clear(),
            None => copy::delete(&self.dir.join("copy")),
        }
        copy::delete(&self.dir.join("queue"));
        inner.shut = false;
        inner.reads.clear();
        inner.epoch += 1;
        (inner.member, inner.pairing, inner.unsaved, inner.problem) = (None, Pairing::None, false, None);
        inner.waiting.clear();
        if let Some(conn) = inner.conn.take() {
            conn.close();
        }
        self.wake.notify_all();
    }

    // ---- the recovery code -----------------------------------------------------------------------------------------

    /// The code that waits to be saved.
    pub fn recovery(&self) -> Option<Zeroizing<String>> {
        self.load()?.recovery.clone().map(Zeroizing::new)
    }

    /// The person saved it, so this device forgets it.
    pub fn recovery_saved(&self) -> Result<(), String> {
        self.change_secrets(|secrets| {
            if let Some(mut code) = secrets.recovery.take() {
                code.zeroize();
            }
        })?;
        self.inner.lock().unwrap().unsaved = false;
        self.changed();
        Ok(())
    }

    /// New Recovery Code…: ends the one before. It is kept here before the space hears of it, so it can't get lost on
    /// the way. Resolves whether there is one: `false` when authentication was cancelled.
    pub fn new_recovery(&self, reason: &str) -> Result<bool, String> {
        self.conn()?;
        let code = RecoveryCode::new(Whose::Person).ok_or("A code can't be made.")?;
        let Some(entry) = self.signed(json!({ "op": "recovery", "recovery": code.public() }), reason)? else { return Ok(false) };
        let mut before = None;
        self.change_secrets(|secrets| before = secrets.recovery.replace(code.text().to_string()))?;
        if let Err(error) = self.ask(json!({ "type": "device-change", "entry": entry })) {
            // Without an answer it may count after all; the roster says so once it is here.
            let counts = self.inner.lock().unwrap().member.as_ref().and_then(|member| member.roster.recovery().map(|known| known.sealing_key == code.sealed_to())).unwrap_or(false);
            if !counts {
                self.change_secrets(|secrets| secrets.recovery = before)?;
                return Err(error);
            }
        }
        self.inner.lock().unwrap().unsaved = true;
        self.changed();
        Ok(true)
    }

    // ---- adding a device (devices.md "Adding a device") ------------------------------------------------------------

    /// Asks the space for the one-time tunnel; the code follows in [`SpaceClient::status`].
    pub fn pair_start(&self) -> Result<(), String> {
        self.conn()?;
        self.inner.lock().unwrap().pairing = Pairing::Starting;
        self.changed();
        self.ask(json!({ "type": "pair" })).inspect_err(|error| self.set_pairing(Pairing::Failed(error.clone())))
    }

    fn set_pairing(&self, pairing: Pairing) {
        self.inner.lock().unwrap().pairing = pairing;
        self.changed();
    }

    fn pairing_step(&self, conn: &Conn, kind: &str, message: &Value) {
        let mut inner = self.inner.lock().unwrap();
        let Some(space) = inner.member.as_ref().map(|member| member.roster.space().to_owned()) else { return };
        let mut refuse = false;
        match (kind, std::mem::replace(&mut inner.pairing, Pairing::None)) {
            ("pair-ready", Pairing::Starting) => {
                let code = message["address"].as_str().zip(message["clientKey"].as_str()).and_then(|(address, key)| Code::new(address, key, &space));
                let until = Instant::now() + Duration::from_secs(message["seconds"].as_u64().unwrap_or(600));
                inner.pairing = code.map_or_else(|| Pairing::Failed("A code can't be made.".into()), |code| Pairing::Waiting(code, until));
            }
            ("pair-request", Pairing::Waiting(code, until)) if until > Instant::now() => {
                let device = &message["device"];
                if message["proof"] == code.proof(device).as_str() {
                    inner.pairing = Pairing::Confirm(code, device.clone());
                } else {
                    // Keys that whoever has the code didn't send.
                    refuse = true;
                    inner.pairing = Pairing::Failed("The device that came didn't have this code, so it wasn't added.".into());
                }
            }
            ("pair-ended", Pairing::Starting | Pairing::Waiting(..) | Pairing::Confirm(..)) => inner.pairing = Pairing::Ended,
            // One that was cancelled here before the space had its tunnel.
            ("pair-ready", other) => (refuse, inner.pairing) = (true, other),
            (_, other) => inner.pairing = other,
        }
        drop(inner);
        if refuse {
            let _ = self.put(conn, &json!({ "type": "pair-answer", "requestId": self.own_id() }));
        }
        self.changed();
    }

    /// The name of the device that came with the code.
    pub fn pair_name(&self) -> Option<String> {
        match &self.inner.lock().unwrap().pairing {
            Pairing::Confirm(_, device) => device["name"].as_str().map(str::to_owned),
            _ => None,
        }
    }

    /// Add "<name>": signs the device in and seals the space key to it. `false` when authentication was cancelled.
    pub fn pair_accept(&self, reason: &str) -> Result<bool, String> {
        let device = match &self.inner.lock().unwrap().pairing {
            Pairing::Confirm(_, device) => device.clone(),
            _ => return Err("That code is no longer good. Show a new one.".into()),
        };
        let Some(entry) = self.signed(json!({ "op": "add", "device": device }), reason)? else { return Ok(false) };
        let space = self.inner.lock().unwrap().member.as_ref().map(|member| member.roster.space().to_owned()).ok_or(NO_SPACE)?;
        let secrets = self.load().ok_or(DAMAGED)?;
        let key = STANDARD.decode(&secrets.key).ok().map(Zeroizing::new).and_then(|key| <[u8; 32]>::try_from(key.as_slice()).ok()).map(Zeroizing::new).ok_or(DAMAGED)?;
        let sealed = seal::seal(&key, &space, device["id"].as_str().unwrap_or_default(), device["sealingKey"].as_str().unwrap_or_default()).ok_or("That device's keys can't be used.")?;
        match self.ask(json!({ "type": "pair-answer", "entry": entry, "sealed": sealed })) {
            Ok(()) => self.set_pairing(Pairing::Added(device["name"].as_str().unwrap_or_default().to_owned())),
            Err(error) => {
                self.set_pairing(Pairing::Failed(error.clone()));
                return Err(error);
            }
        }
        Ok(true)
    }

    /// The sheet closed: the code is good for nothing any more.
    pub fn pair_cancel(&self) {
        let open = matches!(std::mem::replace(&mut self.inner.lock().unwrap().pairing, Pairing::None), Pairing::Waiting(..) | Pairing::Confirm(..));
        if let (true, Ok(conn)) = (open, self.conn()) {
            let _ = self.put(&conn, &json!({ "type": "pair-answer", "requestId": self.own_id() }));
        }
        self.changed();
    }

    // ---- joining ---------------------------------------------------------------------------------------------------

    /// Joins with the link of a pairing code, or with a new-device link and then the recovery code. It goes on in the
    /// background; [`SpaceClient::status`] says how.
    pub fn join(self: &Arc<Self>, link: &str) -> Result<(), String> {
        let code = Code::parse(link).ok_or("That isn't a code from Divergent.")?;
        let attempt = {
            let mut inner = self.inner.lock().unwrap();
            if inner.member.is_some() {
                return Err("This device is connected to a server already. Leave that one first.".into());
            }
            if matches!(inner.joining, Joining::Dialing | Joining::Confirm(_) | Joining::Code(_)) {
                return Err("This device is connecting already.".into());
            }
            inner.joining = Joining::Dialing;
            inner.attempt += 1;
            inner.attempt
        };
        self.changed();
        let client = self.clone();
        std::thread::spawn(move || {
            let done = if code.recover { client.join_with_recovery(&code, attempt) } else { client.join_with_code(&code, attempt) };
            if client.inner.lock().unwrap().attempt != attempt {
                // The sheet closed meanwhile.
                return;
            }
            let joining = match done {
                Ok(()) => Joining::Joined,
                Err(error) => {
                    client.home.forget_approver();
                    Joining::Failed(error)
                }
            };
            {
                let mut inner = client.inner.lock().unwrap();
                (inner.joining, inner.join_conn, inner.typed) = (joining, None, None);
            }
            client.changed();
        });
        Ok(())
    }

    /// The recovery code as it was typed.
    pub fn join_code(&self, text: Zeroizing<String>) -> Result<(), String> {
        let inner = self.inner.lock().unwrap();
        inner.typed.as_ref().and_then(|typed| typed.send(text).ok()).ok_or_else(|| "That link is no longer good. Ask for a new one.".into())
    }

    /// The sheet closed: what still runs ends without joining anything.
    pub fn join_done(&self) {
        {
            let mut inner = self.inner.lock().unwrap();
            inner.attempt += 1;
            (inner.joining, inner.typed) = (Joining::None, None);
            if let Some(conn) = inner.join_conn.take() {
                conn.close();
            }
        }
        self.changed();
    }

    /// Says how far joining is, unless the sheet closed.
    fn joining(&self, attempt: u64, joining: Joining) -> Result<(), String> {
        let mut inner = self.inner.lock().unwrap();
        if inner.attempt != attempt {
            return Err("Cancelled".into());
        }
        inner.joining = joining;
        drop(inner);
        self.changed();
        Ok(())
    }

    /// This device's keys for one space, made now: none is used twice.
    fn new_device(&self) -> Result<(Value, Secrets, Arc<dyn Approver>), String> {
        let tunnel = tailcat::generate_keys().map_err(|e| e.to_string())?;
        let approver = self.home.approver(true)?;
        let ((sealing, sealing_public), (notification, notification_public)) = (seal::new_key(), seal::new_key());
        let id = tunnel.public_key.strip_prefix("nodekey:").and_then(|key| key.get(..16)).ok_or("This device's keys can't be made.")?.to_owned();
        let name: String = self.home.name().chars().filter(|c| !c.is_control()).take(64).collect();
        let device = json!({ "id": id, "name": name, "platform": self.home.platform(), "tunnelKey": tunnel.public_key, "approvalKey": approver.public_key(), "notificationKey": notification_public, "sealingKey": sealing_public });
        let mut secrets = Secrets::default();
        (secrets.tunnel, secrets.sealing, secrets.notification) = (tunnel.private_key.to_string(), STANDARD.encode(&*sealing), STANDARD.encode(&*notification));
        Ok((device, secrets, approver))
    }

    /// Says one line through a pairing's tunnel and waits for the answer, dialing again when the connection breaks: the
    /// space knows the device by its keys. `None` when the tunnel is gone, as when the code is spent.
    fn say(&self, client: &tailcat::Client, attempt: u64, message: &Value) -> Result<Option<Value>, String> {
        for _ in 0..3 {
            let Ok(conn) = client.dial_tcp(PAIR_PORT, DIAL).map(Arc::new) else { continue };
            {
                let mut inner = self.inner.lock().unwrap();
                if inner.attempt != attempt {
                    return Err("Cancelled".into());
                }
                inner.join_conn = Some(conn.clone());
            }
            if conn.write_within(&line(message), WRITE).is_ok()
                && let Some(answer) = answer(&conn)
            {
                return Ok(Some(answer));
            }
        }
        Ok(None)
    }

    fn join_with_code(self: &Arc<Self>, code: &Code, attempt: u64) -> Result<(), String> {
        const UNREACHABLE: &str = "The server can't be reached, or the code is no longer good.";
        let (device, mut secrets, approver) = self.new_device()?;
        let client = tailcat::Client::new(&code.address, &code.client_key).map_err(|_| "That code is damaged. Show a new one.")?;
        let mut request = json!({ "type": "join", "device": device, "proof": code.proof(&device) });
        let first = code.space == FIRST;
        if first {
            // The first device signs itself in, and names the recovery code's keys.
            let recovery = RecoveryCode::new(Whose::Person).ok_or("A code can't be made.")?;
            let mut entry = json!({ "op": "first", "by": device["id"], "device": device, "recovery": recovery.public() });
            let signature = approver.sign(&entry_bytes(&entry), &crate::reason::reason("joinServer", &[]))?.ok_or("Authentication was cancelled")?;
            entry["signature"] = json!(STANDARD.encode(signature));
            request["entry"] = entry;
            secrets.recovery = Some(recovery.text().to_string());
            secrets.key = random_key()?.to_string();
        } else {
            self.joining(attempt, Joining::Confirm(code.digits(&device)))?;
        }
        let answer = self.say(&client, attempt, &request)?.ok_or(UNREACHABLE)?;
        let (Some(address), Some(entries)) = (answer["address"].as_str(), answer["entries"].as_array()) else {
            return Err("This device wasn't added. Show a new code and try again.".into());
        };
        // Whatever the space says, it has to be the one from the code, with this device on its list as it is.
        let roster = code.joined(&device, entries).ok_or("That server isn't the one the code is from.")?;
        if !first {
            let private = Zeroizing::new(STANDARD.decode(&secrets.sealing).map_err(|e| e.to_string())?);
            let key = answer["sealed"].as_str().and_then(|sealed| seal::open(sealed, roster.space(), device["id"].as_str().unwrap_or_default(), &private)).ok_or("The server's answer can't be opened on this device.")?;
            secrets.key = STANDARD.encode(&*key);
        }
        secrets.address = address.to_owned();
        self.joined(attempt, device, roster, secrets)
    }

    /// For somebody whose other devices are gone: a new-device link, then the recovery code, which isn't sent anywhere.
    fn join_with_recovery(self: &Arc<Self>, link: &Code, attempt: u64) -> Result<(), String> {
        const UNREACHABLE: &str = "The server can't be reached, or the link is no longer good.";
        let (device, mut secrets, _approver) = self.new_device()?;
        let client = tailcat::Client::new(&link.address, &link.client_key).map_err(|_| "That link is damaged. Ask for a new one.")?;
        let proof = link.proof(&device);
        let there = self.say(&client, attempt, &json!({ "type": "recover", "device": device, "proof": proof }))?.ok_or(UNREACHABLE)?;
        let roster = there["entries"].as_array().and_then(|entries| Roster::from_entries(entries).ok()).filter(|roster| roster.space() == link.space).ok_or("That server isn't the one the link is from.")?;
        let (sender, typed) = mpsc::channel();
        self.inner.lock().unwrap().typed = Some(sender);
        self.joining(attempt, Joining::Code(None))?;
        // Whether it is the right one shows here, before anything is sent.
        let code = loop {
            let text = typed.recv().map_err(|_| "Cancelled")?;
            let wrong = match RecoveryCode::parse(&text, Whose::Person) {
                Ok(code) if roster.recovery().is_some_and(|known| known.sealing_key == code.sealed_to()) => break code,
                Ok(_) => "That isn't this space's recovery code, or not its latest one.",
                Err(error) => error,
            };
            self.joining(attempt, Joining::Code(Some(wrong.to_owned())))?;
        };
        self.joining(attempt, Joining::Dialing)?;
        let sealed = there["sealed"].as_array().cloned().unwrap_or_default();
        let mut keys: Vec<_> = sealed.iter().filter_map(|sealed| seal::open(sealed.as_str()?, roster.space(), RECOVERY, &*code.sealing_key())).map(|key| STANDARD.encode(&*key)).collect();
        if keys.len() != sealed.len() {
            return Err("The space's key is damaged, so the code can't open it.".into());
        }
        let mut entry = json!({ "op": "add", "after": roster.last(), "by": RECOVERY, "device": device });
        let signature: DerSignature = code.signing_key().sign(&entry_bytes(&entry));
        entry["signature"] = json!(STANDARD.encode(signature.as_bytes()));
        let answer = self.say(&client, attempt, &json!({ "type": "join", "device": device, "proof": proof, "entry": entry }))?.ok_or(UNREACHABLE)?;
        let next = answer["entries"].as_array().and_then(|entries| roster.follow(entries).ok()).filter(|next| next.entries().last() == Some(&entry));
        let (Some(address), Some(next)) = (answer["address"].as_str(), next) else { return Err("This device wasn't added. Ask for a new link.".into()) };
        // None when the space never had anything in it. Two when it was interrupted while it got a new one: either may be it.
        if keys.is_empty() {
            keys.push(random_key()?.to_string());
        }
        secrets.key = keys.remove(0);
        secrets.before = keys;
        secrets.address = address.to_owned();
        self.joined(attempt, device, next, secrets)
    }

    /// Keeps what it takes to come back, and connects.
    fn joined(self: &Arc<Self>, attempt: u64, device: Value, roster: Roster, secrets: Secrets) -> Result<(), String> {
        let member = Member { device, roster, generation: 0, seen: None };
        {
            // The space has this device on its list now, so it is kept even when the sheet just closed.
            let _one = self.secrets.lock().unwrap();
            self.save(&secrets)?;
            replace(&self.dir.join("space.json"), member.json().to_string().as_bytes())?;
            let mut inner = self.inner.lock().unwrap();
            inner.member = Some(member);
            if inner.attempt != attempt {
                inner.joining = Joining::None;
            }
        }
        self.start();
        Ok(())
    }
}

/// Drops what only the space says about a message, and refuses what only this side sends.
fn clean(message: &mut Value) -> Result<(), String> {
    let refused = |value: &Value| value["type"].as_str().is_none_or(|kind| NATIVE.contains(&kind));
    if refused(message) || message["type"] == "bot-request" && refused(&message["command"]) || message["requestId"].as_str().is_some_and(|id| id.starts_with(OWN)) {
        return Err("The app can't send that.".into());
    }
    if let Some(fields) = message.as_object_mut() {
        fields.remove("authenticated");
        fields.remove("signature");
    }
    Ok(())
}

/// Closes `conn` once the space is gone: nothing came for a while, not even the answer to a `ping`. Only time in which the
/// app runs counts, so one that was suspended asks first.
fn watch(conn: &Arc<Conn>, quiet: Arc<AtomicU32>) {
    let watched = Arc::downgrade(conn);
    std::thread::spawn(move || {
        let mut before = SystemTime::now();
        loop {
            std::thread::sleep(TICK);
            let Some(conn) = watched.upgrade() else { return };
            let slept = before.elapsed().unwrap_or_default() > TICK * ASK_AFTER;
            before = SystemTime::now();
            if slept {
                quiet.store(ASK_AFTER, Ordering::SeqCst);
            }
            let ticks = if slept { ASK_AFTER } else { quiet.fetch_add(1, Ordering::SeqCst) + 1 };
            if ticks >= GONE_AFTER || ticks == ASK_AFTER && conn.write_within(b"{\"type\":\"ping\"}\n", Duration::from_secs(2)).is_err() {
                return conn.close();
            }
        }
    });
}
