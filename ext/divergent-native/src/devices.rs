//! A Mac hub's side of its paired devices (docs/architecture/devices.md), independent of the tunnel that carries
//! them (tailcat, `tunnel`): the paired list, the hub's ID, and the gate every message from a paired device passes
//! before it reaches the agent.
//!
//! The gate is where the hub stops trusting the paired app's word:
//! - **Only paired keys.** A session opens only for a tunnel key on the paired list; unpairing ends it, and its
//!   approval key stops counting at once.
//! - **One version.** The first message is `hello` with the protocol version; on a mismatch the session answers
//!   which app to update and passes nothing else.
//! - **Only the client protocol, and no Settings.** An explicit list of messages passes, also inside `bot-request`;
//!   anything else (Settings, keys, connectors, vault, voice, kits, and whatever is added later) is refused here.
//! - **Signed Allow.** Allow on an approval counts only with an ECDSA P-256 signature from the device's approval key
//!   over [`signed_bytes`]; the hub never accepts a claimed `authenticated`. A request ID is accepted once.
//! - **A removed device only hears that it was.** Its tunnel key stays on a short list ([`Paired::removed`]) that opens
//!   no session: the hub answers such a key with [`farewell`] and nothing else.
//! - **Marked input.** Every message carries the session's client address, and `submit` the paired device's ID.

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use base64::Engine;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use serde::de::{self, Deserialize, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Value, json};

/// The client protocol's one version: a paired device must speak exactly this (decision 9).
pub const PROTOCOL_VERSION: u64 = 1;
/// A hub accepts up to eight paired devices.
pub const MAX_PAIRED: usize = 8;
/// The most removed keys a hub keeps to tell their devices so, and for how long, in seconds (90 days).
pub const MAX_REMOVED: usize = 8;
pub const REMOVED_FOR: u64 = 90 * 24 * 60 * 60;
/// What a signature covers starts with this, so it can't be taken for anything else the key signs.
pub const SIGN_DOMAIN: &str = "divergent-sign/1";

/// What a paired device may send. Everything else is refused before it reaches the agent.
pub const ALLOWED: &[&str] = &[
    "hello",
    "bye",
    "attend",
    "submit",
    "stop",
    "retry",
    "approval",
    "decision",
    "proposal",
    "act",
    "artifact-ask",
    "artifact",
    "artifact-reorder",
    "routine",
    "earlier",
    "transcript",
    "thread-history",
    "search",
    "task-transcript",
    "artifact-page",
    // Notes are read from a paired device, and written and deleted on the hub.
    "notes",
    "note",
    "library",
    "library-star",
    // What a message carries, sent in parts before it, and the files of earlier ones.
    "attach",
    "asset",
];

/// Fields only the hub sets: a paired device's copy is dropped.
const HUB_FIELDS: &[&str] = &["authenticated", "client", "pairedDevice", "signature"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairedDevice {
    /// The hub's name for it, 16 random bytes in base64url.
    pub id: String,
    pub name: String,
    pub platform: String,
    /// The device's public tunnel key, in tailcat's text encoding (`nodekey:…`).
    pub tunnel_key: String,
    /// The approval key's public point, SEC1 bytes in base64.
    pub approval_key: String,
    pub paired_at: u64,
    /// The installation's own ID, the same each time it pairs, so pairing again takes its old entry's place. None for a
    /// device whose app hasn't said it yet.
    pub install: Option<String>,
}

impl PairedDevice {
    fn to_json(&self) -> Value {
        json!({ "id": self.id, "name": self.name, "platform": self.platform, "tunnelKey": self.tunnel_key, "approvalKey": self.approval_key, "pairedAt": self.paired_at, "install": self.install })
    }

    fn from_json(value: &Value) -> Option<PairedDevice> {
        Some(PairedDevice {
            id: value["id"].as_str()?.to_owned(),
            name: value["name"].as_str()?.to_owned(),
            platform: value["platform"].as_str()?.to_owned(),
            tunnel_key: value["tunnelKey"].as_str()?.to_owned(),
            approval_key: value["approvalKey"].as_str()?.to_owned(),
            paired_at: value["pairedAt"].as_u64().unwrap_or(0),
            install: value["install"].as_str().and_then(install_id),
        })
    }

    /// The client address replies to it carry.
    pub fn client(&self) -> String {
        format!("device:{}", self.id)
    }
}

pub(crate) fn random_id() -> String {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).expect("the system's random source");
    URL_SAFE_NO_PAD.encode(bytes)
}

/// An installation's ID as a device sends it, or None for anything else.
pub fn install_id(text: &str) -> Option<String> {
    let ok = (16..=64).contains(&text.len()) && text.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    ok.then(|| text.to_owned())
}

/// What a device that isn't paired any more is told: `unpaired`, on which it forgets the hub, and the same as a refusal
/// for an app that doesn't know that message unasked.
pub fn farewell() -> [String; 2] {
    [json!({ "type": "unpaired" }).to_string(), json!({ "type": "refused", "error": Refused::Unpaired.message() }).to_string()]
}

pub(crate) fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// The hub's paired devices and its ID, kept in its tenant folder (public keys only; nothing here is secret).
pub struct Paired {
    dir: Option<PathBuf>,
    hub_id: String,
    devices: Vec<PairedDevice>,
    /// The tunnel keys of devices removed here that haven't heard it yet, and when they were, oldest first.
    removed: Vec<(String, u64)>,
}

impl Paired {
    pub fn in_memory() -> Paired {
        Paired { dir: None, hub_id: random_id(), devices: Vec::new(), removed: Vec::new() }
    }

    pub fn open(dir: PathBuf) -> Paired {
        let read = |name: &str| std::fs::read_to_string(dir.join(name)).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok());
        let hub_id = read("hub.json").and_then(|v| v["id"].as_str().map(str::to_owned)).unwrap_or_else(|| {
            let id = random_id();
            let _ = std::fs::write(dir.join("hub.json"), json!({ "id": id }).to_string());
            id
        });
        let devices = read("paired.json").and_then(|v| v.as_array().map(|a| a.iter().filter_map(PairedDevice::from_json).collect())).unwrap_or_default();
        let removed = read("unpaired.json")
            .and_then(|v| v.as_array().map(|a| a.iter().filter_map(|r| Some((r["tunnelKey"].as_str()?.to_owned(), r["at"].as_u64()?))).collect()))
            .unwrap_or_default();
        let mut paired = Paired { dir: Some(dir), hub_id, devices, removed };
        paired.prune(now());
        paired
    }

    /// Drops the removed keys that are too old or too many.
    fn prune(&mut self, now: u64) {
        self.removed.retain(|(_, at)| now.saturating_sub(*at) < REMOVED_FOR);
        let over = self.removed.len().saturating_sub(MAX_REMOVED);
        self.removed.drain(..over);
    }

    fn save(&self) -> Result<(), String> {
        let Some(dir) = &self.dir else { return Ok(()) };
        let list = Value::Array(self.devices.iter().map(PairedDevice::to_json).collect());
        std::fs::write(dir.join("paired.json"), list.to_string()).map_err(|e| e.to_string())
    }

    /// Written after the paired list: a crash in between only leaves a device untold, never one paired that was removed.
    fn save_removed(&self) {
        let Some(dir) = &self.dir else { return };
        let list = Value::Array(self.removed.iter().map(|(key, at)| json!({ "tunnelKey": key, "at": at })).collect());
        if let Err(error) = std::fs::write(dir.join("unpaired.json"), list.to_string()) {
            log::warn!("the list of removed devices couldn't be saved: {error}");
        }
    }

    /// The tunnel keys of devices that were removed and haven't heard it.
    pub fn removed(&self) -> impl Iterator<Item = &str> {
        self.removed.iter().map(|(key, _)| key.as_str())
    }

    /// The removed device with this key heard that it was. Resolves whether it was waiting to.
    pub fn heard(&mut self, tunnel_key: &str) -> bool {
        let before = self.removed.len();
        self.removed.retain(|(key, _)| key != tunnel_key);
        let was = self.removed.len() != before;
        if was {
            self.save_removed();
        }
        was
    }

    /// The device that pairing `install` would take the place of.
    pub fn replaced_by(&self, install: Option<&str>) -> Option<&PairedDevice> {
        self.devices.iter().find(|d| install.is_some() && d.install.as_deref() == install)
    }

    /// Whether there is room to pair `install`: always, when it takes its old entry's place.
    pub fn room_for(&self, install: Option<&str>) -> Result<(), String> {
        if self.devices.len() >= MAX_PAIRED && self.replaced_by(install).is_none() {
            return Err("This Mac has eight paired devices, the most it keeps. Unpair one first.".into());
        }
        Ok(())
    }

    /// Notes the installation of a device paired before its app said it.
    fn note_install(&mut self, id: &str, install: String) {
        // One entry per installation: a later one already has it.
        if self.replaced_by(Some(&install)).is_some() {
            return;
        }
        if let Some(device) = self.devices.iter_mut().find(|d| d.id == id && d.install.is_none()) {
            device.install = Some(install);
            if let Err(error) = self.save() {
                log::warn!("a paired device's installation couldn't be saved: {error}");
            }
        }
    }

    /// The hub's ID, which a paired device's signatures name, so one hub's signature never counts on another.
    pub fn hub_id(&self) -> &str {
        &self.hub_id
    }

    pub fn list(&self) -> &[PairedDevice] {
        &self.devices
    }

    pub fn by_tunnel_key(&self, key: &str) -> Option<&PairedDevice> {
        self.devices.iter().find(|d| d.tunnel_key == key)
    }

    pub fn by_id(&self, id: &str) -> Option<&PairedDevice> {
        self.devices.iter().find(|d| d.id == id)
    }

    /// Adds a device once pairing finished on both screens with the hub's authentication. One that paired before from the
    /// same installation leaves the list, and its old key with it.
    pub fn add(&mut self, name: &str, platform: &str, tunnel_key: &str, approval_key: &str, install: Option<&str>, at: u64) -> Result<PairedDevice, String> {
        self.room_for(install)?;
        if self.by_tunnel_key(tunnel_key).is_some() {
            return Err("That device is already paired.".into());
        }
        let key = STANDARD.decode(approval_key).map_err(|_| "The device's approval key isn't valid.")?;
        p256::ecdsa::VerifyingKey::from_sec1_bytes(&key).map_err(|_| "The device's approval key isn't valid.")?;
        let device = PairedDevice {
            id: random_id(),
            name: name.trim().chars().filter(|c| !c.is_control()).take(64).collect(),
            platform: platform.to_owned(),
            tunnel_key: tunnel_key.to_owned(),
            approval_key: approval_key.to_owned(),
            paired_at: at,
            install: install.and_then(install_id),
        };
        let before = self.devices.clone();
        let old = self.replaced_by(install).cloned();
        self.devices.retain(|d| old.as_ref().is_none_or(|o| o.id != d.id));
        self.devices.push(device.clone());
        if let Err(error) = self.save() {
            self.devices = before;
            return Err(error);
        }
        if let Some(old) = old {
            self.remember_removed(old.tunnel_key);
        }
        Ok(device)
    }

    fn remember_removed(&mut self, tunnel_key: String) {
        let now = now();
        self.removed.push((tunnel_key, now));
        self.prune(now);
        self.save_removed();
    }

    /// Unpairs a device: its key opens no session, its signatures no longer count, and it is told when it next comes.
    pub fn remove(&mut self, id: &str) -> Result<bool, String> {
        let Some(at) = self.devices.iter().position(|d| d.id == id) else { return Ok(false) };
        let device = self.devices.remove(at);
        if let Err(error) = self.save() {
            self.devices.insert(at, device);
            return Err(error);
        }
        self.remember_removed(device.tunnel_key);
        Ok(true)
    }
}

/// The bytes an approval key signs: the domain, the hub's ID, the request ID and the SHA-256 of the command's canonical
/// JSON without its signature, each on its own line. An approval's command holds its ID, its `Approval.key`, `allow`
/// and `always`, so a signed Allow can't be replayed for another call or turned into a grant.
pub fn signed_bytes(hub_id: &str, request_id: &str, command: &Value) -> Vec<u8> {
    let mut unsigned = command.clone();
    if let Some(object) = unsigned.as_object_mut() {
        for field in HUB_FIELDS {
            object.remove(*field);
        }
        object.remove("requestId");
    }
    format!("{SIGN_DOMAIN}\n{hub_id}\n{request_id}\n{}", crate::kit::format::digest(&unsigned)).into_bytes()
}

/// Whether a command needs the approval key's signature: Allow on an approval, with or without Always Allow, and Add
/// on a rule suggested for the Persona.
fn needs_signature(command: &Value) -> bool {
    (command["type"] == "approval" && command["allow"] == true) || (command["type"] == "proposal" && command["accept"] == true)
}

#[derive(Debug, PartialEq, Eq)]
pub enum Refused {
    /// Before a matching `hello`, nothing passes.
    NoHello,
    VersionMismatch,
    NotJson,
    NotAllowed(String),
    Unsigned,
    BadSignature,
    Replayed,
    Unpaired,
}

impl Refused {
    pub fn message(&self) -> String {
        match self {
            Refused::NoHello => "Say hello with the protocol version first.".into(),
            Refused::VersionMismatch => "Update Divergent so both devices run the same version.".into(),
            Refused::NotJson => "That isn't a client message.".into(),
            Refused::NotAllowed(kind) => format!("{kind} isn't available from a paired device. Open it on the Mac."),
            Refused::Unsigned | Refused::BadSignature => "Allow needs Face ID, Touch ID or the passcode on this device.".into(),
            Refused::Replayed => "That answer was already sent.".into(),
            Refused::Unpaired => "This device isn't paired with the Mac any more.".into(),
        }
    }
}

/// One paired device's connection, whatever carries it.
pub struct Session {
    device_id: String,
    greeted: bool,
    mismatched: bool,
    seen: BTreeSet<String>,
}

impl Session {
    /// Answers a device's first message. Resolves the notice for the device: `hello-ok`, or `version-mismatch` saying
    /// which app to update, after which the session passes nothing.
    pub fn hello(&mut self, message: &Value) -> Value {
        // The connection came from this device's tunnel key; a hello naming another device is refused.
        if message["type"] == "hello" && message["device"].as_str() != Some(self.device_id.as_str()) {
            self.mismatched = true;
            return json!({ "type": "refused", "error": Refused::Unpaired.message() });
        }
        let theirs = message["protocol"].as_u64().unwrap_or(0);
        if message["type"] != "hello" || theirs != PROTOCOL_VERSION {
            self.mismatched = true;
            let update = if theirs < PROTOCOL_VERSION { "this device" } else { "the Mac" };
            return json!({ "type": "version-mismatch", "hub": PROTOCOL_VERSION, "device": theirs, "update": update });
        }
        self.greeted = true;
        json!({ "type": "hello-ok", "protocol": PROTOCOL_VERSION })
    }

    /// Checks one message from the device and returns it as the agent receives it.
    pub fn inbound(&mut self, paired: &Paired, text: &str) -> Result<Value, Refused> {
        let device = paired.by_id(&self.device_id).ok_or(Refused::Unpaired)?.clone();
        if self.mismatched {
            return Err(Refused::VersionMismatch);
        }
        let mut message: Value = serde_json::from_str(text).map_err(|_| Refused::NotJson)?;
        if !message.is_object() {
            return Err(Refused::NotJson);
        }
        if !self.greeted {
            return Err(Refused::NoHello);
        }
        let kind = message["type"].as_str().unwrap_or_default().to_owned();
        let signature = message.get("signature").and_then(Value::as_str).map(str::to_owned);
        // `bot-request` is checked by the command it carries, which is what the signature covers.
        let command_kind = if kind == "bot-request" { message["command"]["type"].as_str().unwrap_or_default().to_owned() } else { kind.clone() };
        if !ALLOWED.contains(&command_kind.as_str()) || command_kind == "bot-request" {
            return Err(Refused::NotAllowed(if command_kind.is_empty() { "That".into() } else { command_kind }));
        }
        let object = message.as_object_mut().expect("checked above");
        for field in HUB_FIELDS {
            object.remove(*field);
        }
        if let Some(Value::Object(command)) = object.get_mut("command") {
            for field in HUB_FIELDS {
                command.remove(*field);
            }
        }
        let command = if kind == "bot-request" { message["command"].clone() } else { message.clone() };
        if needs_signature(&command) {
            let request_id = message["requestId"].as_str().filter(|r| !r.is_empty()).ok_or(Refused::Unsigned)?.to_owned();
            let signature = signature.ok_or(Refused::Unsigned)?;
            verify(&device, paired.hub_id(), &request_id, &command, &signature)?;
            if !self.seen.insert(request_id) {
                return Err(Refused::Replayed);
            }
            message["authenticated"] = Value::Bool(true);
        }
        message["client"] = Value::String(device.client());
        if command_kind == "submit" {
            let target = if kind == "bot-request" { &mut message["command"] } else { &mut message };
            target["pairedDevice"] = Value::String(device.id.clone());
        }
        Ok(message)
    }
}

fn verify(device: &PairedDevice, hub_id: &str, request_id: &str, command: &Value, signature: &str) -> Result<(), Refused> {
    use p256::ecdsa::signature::Verifier;
    let key = STANDARD.decode(&device.approval_key).map_err(|_| Refused::BadSignature)?;
    let key = p256::ecdsa::VerifyingKey::from_sec1_bytes(&key).map_err(|_| Refused::BadSignature)?;
    let der = STANDARD.decode(signature).map_err(|_| Refused::BadSignature)?;
    let signature = p256::ecdsa::DerSignature::from_bytes(&der).map_err(|_| Refused::BadSignature)?;
    key.verify(&signed_bytes(hub_id, request_id, command), &signature).map_err(|_| Refused::BadSignature)
}

/// Where a message from the agent goes.
#[derive(Debug, PartialEq, Eq)]
pub enum Route {
    /// The app's own windows.
    App,
    /// One paired device, by its ID.
    Device(String),
    /// Every client: the app and each connected device.
    Everyone,
}

/// A reply goes only to the client that asked; a message addressed to the app or to nobody in particular goes to the
/// app, and the views and state every client shows go to all of them.
pub fn route(message: &str) -> Route {
    match serde_json::from_str::<Header>(message) {
        Ok(header) => route_for(header.kind.as_deref(), header.client.as_deref()),
        // Not a message, or one whose header can't be told without building all of it.
        Err(_) => route_whole(message),
    }
}

/// [`route`] from the whole message, which it always agrees with.
fn route_whole(message: &str) -> Route {
    let Ok(value) = serde_json::from_str::<Value>(message) else { return Route::App };
    route_for(value["type"].as_str(), value.get("client").and_then(Value::as_str))
}

fn route_for(kind: Option<&str>, client: Option<&str>) -> Route {
    match (kind.unwrap_or_default(), client) {
        (_, Some(c)) if c.starts_with("device:") => Route::Device(c["device:".len()..].to_owned()),
        ("thread" | "live" | "state" | "stream" | "artifacts" | "memory-changed", None) => Route::Everyone,
        _ => Route::App,
    }
}

/// The fields of an agent message that say where it goes, when they are text.
#[derive(Default)]
struct Header {
    kind: Option<String>,
    client: Option<String>,
}

impl<'de> Deserialize<'de> for Header {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Header, D::Error> {
        struct Fields;
        impl<'de> Visitor<'de> for Fields {
            type Value = Header;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a message")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Header, A::Error> {
                let mut header = Header::default();
                // Of a field that comes twice the last counts, whatever it holds.
                while let Some(name) = map.next_key::<Name>()? {
                    match name {
                        Name::Type => header.kind = map.next_value_seed(Field { keep: true })?,
                        Name::Client => header.client = map.next_value_seed(Field { keep: true })?,
                        Name::Other => drop(map.next_value_seed(Field { keep: false })?),
                    }
                }
                Ok(header)
            }
        }
        deserializer.deserialize_map(Fields)
    }
}

enum Name {
    Type,
    Client,
    Other,
}

impl<'de> Deserialize<'de> for Name {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Name, D::Error> {
        struct Text;
        impl Visitor<'_> for Text {
            type Value = Name;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a field's name")
            }

            fn visit_str<E: de::Error>(self, name: &str) -> Result<Name, E> {
                match name {
                    "type" => Ok(Name::Type),
                    "client" => Ok(Name::Client),
                    // serde_json gives such a name a meaning of its own when it builds a `Value`.
                    _ if name.starts_with("$serde_json::") => Err(E::custom("a reserved name")),
                    _ => Ok(Name::Other),
                }
            }
        }
        deserializer.deserialize_str(Text)
    }
}

/// Any value: its text if it is one and is to be kept. It is read the way `Value` reads it, only without building it, so
/// both refuse the same messages: `IgnoredAny` lets half a surrogate pair, a number out of range and any depth pass.
#[derive(Clone, Copy)]
struct Field {
    keep: bool,
}

impl<'de> DeserializeSeed<'de> for Field {
    type Value = Option<String>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Option<String>, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Field {
    type Value = Option<String>;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_str<E>(self, text: &str) -> Result<Option<String>, E> {
        Ok(self.keep.then(|| text.to_owned()))
    }

    fn visit_bool<E>(self, _: bool) -> Result<Option<String>, E> {
        Ok(None)
    }

    fn visit_i64<E>(self, _: i64) -> Result<Option<String>, E> {
        Ok(None)
    }

    fn visit_u64<E>(self, _: u64) -> Result<Option<String>, E> {
        Ok(None)
    }

    fn visit_f64<E>(self, _: f64) -> Result<Option<String>, E> {
        Ok(None)
    }

    fn visit_unit<E>(self) -> Result<Option<String>, E> {
        Ok(None)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> Result<Option<String>, A::Error> {
        while items.next_element_seed(Field { keep: false })?.is_some() {}
        Ok(None)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Option<String>, A::Error> {
        while map.next_key::<Name>()?.is_some() {
            map.next_value_seed(Field { keep: false })?;
        }
        Ok(None)
    }
}

/// What carries messages to one paired device: the tailcat tunnel; a channel in tests.
pub trait Transport: Send + Sync {
    fn send(&self, text: String);
    /// Nothing more comes: closes once what was sent is delivered and the device had a moment to answer.
    fn end(&self) {}
}

/// The hub's connected devices.
/// What a hub does when a paired device unpairs itself (restart its server without the device, withdraw its key from
/// the relay); without one, the device just leaves the paired list.
pub type OnUnpair = Arc<dyn Fn(String) + Send + Sync>;

pub struct Hub {
    pub paired: Mutex<Paired>,
    sessions: Mutex<HashMap<String, (Session, Arc<dyn Transport>)>>,
    on_unpair: Mutex<Option<OnUnpair>>,
    on_heard: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
}

impl Hub {
    pub fn new(paired: Paired) -> Hub {
        Hub { paired: Mutex::new(paired), sessions: Mutex::new(HashMap::new()), on_unpair: Mutex::new(None), on_heard: Mutex::new(None) }
    }

    pub fn set_on_unpair(&self, on_unpair: OnUnpair) {
        *self.on_unpair.lock().unwrap() = Some(on_unpair);
    }

    /// What to do once a removed device heard it was: the relay need not admit its key any more.
    pub fn set_on_heard(&self, on_heard: Arc<dyn Fn() + Send + Sync>) {
        *self.on_heard.lock().unwrap() = Some(on_heard);
    }

    pub(crate) fn removed_heard(&self) {
        let hook = self.on_heard.lock().unwrap().clone();
        if let Some(hook) = hook {
            hook();
        }
    }

    /// A tunnel opened from `tunnel_key`: refused unless the key is on the paired list.
    pub fn connect(&self, tunnel_key: &str, transport: Arc<dyn Transport>) -> Result<String, Refused> {
        let paired = self.paired.lock().unwrap();
        let device = paired.by_tunnel_key(tunnel_key).ok_or(Refused::Unpaired)?;
        let id = device.id.clone();
        self.sessions.lock().unwrap().insert(id.clone(), (Session { device_id: id.clone(), greeted: false, mismatched: false, seen: BTreeSet::new() }, transport));
        Ok(id)
    }

    /// A message from a connected device: the hello, or one for the agent (handed to `deliver`). A refused one is
    /// answered on the tunnel.
    pub fn receive(&self, device_id: &str, text: &str, deliver: impl FnOnce(String)) {
        let mut paired = self.paired.lock().unwrap();
        let mut sessions = self.sessions.lock().unwrap();
        let Some((session, transport)) = sessions.get_mut(device_id) else { return };
        if paired.by_id(device_id).is_none() {
            transport.send(json!({ "type": "refused", "error": Refused::Unpaired.message() }).to_string());
            sessions.remove(device_id);
            return;
        }
        if !session.greeted && !session.mismatched {
            let hello: Value = serde_json::from_str(text).unwrap_or(Value::Null);
            let notice = session.hello(&hello);
            transport.send(notice.to_string());
            if session.greeted {
                let mut hello = hello;
                // For the hub alone: the agent has no use for it.
                let install = hello.as_object_mut().and_then(|h| h.remove("install")).and_then(|i| i.as_str().and_then(install_id));
                if let Some(install) = install {
                    paired.note_install(device_id, install);
                }
                hello["client"] = Value::String(format!("device:{device_id}"));
                deliver(hello.to_string());
            }
            return;
        }
        let kind = serde_json::from_str::<Value>(text).ok().and_then(|m| m["type"].as_str().map(str::to_owned));
        // The device asks whether the hub is still there: the hub answers, so a busy agent never looks like a lost tunnel.
        if session.greeted && kind.as_deref() == Some("ping") {
            transport.send(json!({ "type": "pong" }).to_string());
            return;
        }
        // Unpair from <Mac name> on the device: it unpairs only itself, the device whose tunnel this is, whatever the
        // message says. It authenticated on the device; the hub removes it as Unpair… on the hub does, which answers it.
        if session.greeted && kind.as_deref() == Some("unpair") {
            drop(sessions);
            drop(paired);
            let hook = self.on_unpair.lock().unwrap().clone();
            let id = device_id.to_owned();
            match hook {
                Some(hook) => {
                    std::thread::spawn(move || hook(id));
                }
                None => {
                    let _ = self.unpair(&id);
                }
            }
            return;
        }
        match session.inbound(&paired, text) {
            Ok(message) => deliver(message.to_string()),
            Err(refused) => {
                let request_id = serde_json::from_str::<Value>(text).ok().and_then(|v| v.get("requestId").cloned()).unwrap_or(Value::Null);
                transport.send(json!({ "type": "reply", "requestId": request_id, "ok": false, "error": refused.message() }).to_string());
            }
        }
    }

    /// Sends an agent message to the devices it is for. Resolves whether the app gets it too.
    pub fn dispatch(&self, message: &str) -> bool {
        // Before the lock: a long message must not hold up what a device sends meanwhile.
        let route = route(message);
        let sessions = self.sessions.lock().unwrap();
        match route {
            Route::App => true,
            Route::Device(id) => {
                if let Some((_, transport)) = sessions.get(&id).filter(|(s, _)| s.greeted) {
                    transport.send(message.to_owned());
                }
                false
            }
            Route::Everyone => {
                for (session, transport) in sessions.values() {
                    if session.greeted {
                        transport.send(message.to_owned());
                    }
                }
                true
            }
        }
    }

    /// A device's tunnel closed: its session ends, unless a newer connection from it already took its place. Resolves
    /// whether the device is gone.
    pub fn disconnect(&self, device_id: &str, transport: &Arc<dyn Transport>) -> bool {
        let mut sessions = self.sessions.lock().unwrap();
        if sessions.get(device_id).is_some_and(|(_, t)| !Arc::ptr_eq(t, transport)) {
            return false;
        }
        sessions.remove(device_id);
        true
    }

    /// Whether a device has a session now (Settings → Devices shows it connected).
    pub fn connected(&self, device_id: &str) -> bool {
        self.sessions.lock().unwrap().get(device_id).is_some_and(|(s, _)| s.greeted)
    }

    /// The tunnel keys the hub's server allows: the paired devices', and the removed ones' until they heard it.
    pub fn allowlist(&self) -> Vec<String> {
        let paired = self.paired.lock().unwrap();
        paired.list().iter().map(|d| d.tunnel_key.clone()).chain(paired.removed().map(str::to_owned)).collect()
    }

    /// Pairs a device its owner accepted. The same installation's old entry goes, and a session of it ends.
    pub fn pair(&self, name: &str, platform: &str, tunnel_key: &str, approval_key: &str, install: Option<&str>, at: u64) -> Result<PairedDevice, String> {
        let mut paired = self.paired.lock().unwrap();
        let old = paired.replaced_by(install).map(|d| d.id.clone());
        let device = paired.add(name, platform, tunnel_key, approval_key, install, at)?;
        drop(paired);
        if let Some(old) = old {
            self.end(&old);
        }
        Ok(device)
    }

    /// Unpairs a device, tells it if it is connected, and ends its session at once.
    pub fn unpair(&self, device_id: &str) -> Result<bool, String> {
        let removed = self.paired.lock().unwrap().remove(device_id)?;
        self.end(device_id);
        Ok(removed)
    }

    fn end(&self, device_id: &str) {
        let session = self.sessions.lock().unwrap().remove(device_id);
        if let Some((_, transport)) = session {
            for line in farewell() {
                transport.send(line);
            }
            transport.end();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use p256::ecdsa::SigningKey;
    use p256::ecdsa::signature::Signer;

    #[derive(Default)]
    struct Wire(Mutex<Vec<String>>);

    impl Transport for Wire {
        fn send(&self, text: String) {
            self.0.lock().unwrap().push(text);
        }
    }

    impl Wire {
        fn last(&self) -> Value {
            serde_json::from_str(self.0.lock().unwrap().last().unwrap()).unwrap()
        }
    }

    fn key(seed: u8) -> SigningKey {
        SigningKey::from_slice(&[seed; 32]).unwrap()
    }

    fn public(key: &SigningKey) -> String {
        STANDARD.encode(key.verifying_key().to_sec1_bytes())
    }

    fn sign(key: &SigningKey, hub: &str, request_id: &str, command: &Value) -> String {
        let signature: p256::ecdsa::Signature = key.sign(&signed_bytes(hub, request_id, command));
        STANDARD.encode(signature.to_der().as_bytes())
    }

    /// A hub with one paired iPhone, connected and greeted.
    fn hub() -> (Hub, String, Arc<Wire>, SigningKey) {
        let phone = key(7);
        let mut paired = Paired::in_memory();
        paired.add("Ana's iPhone", "ios", "tunnel-key-1", &public(&phone), None, 0).unwrap();
        let hub = Hub::new(paired);
        let wire = Arc::new(Wire::default());
        let id = hub.connect("tunnel-key-1", wire.clone()).unwrap();
        let mut delivered = Vec::new();
        hub.receive(&id, &json!({ "type": "hello", "protocol": PROTOCOL_VERSION, "device": id, "streamUpdates": true }).to_string(), |m| delivered.push(m));
        assert_eq!(wire.last()["type"], "hello-ok");
        assert!(delivered[0].contains(&format!("device:{id}")));
        (hub, id, wire, phone)
    }

    /// Sends one message from the device: `Ok` with what the agent got, or `Err` with what the device was told.
    fn pass(hub: &Hub, id: &str, wire: &Wire, message: Value) -> Result<Value, Value> {
        let mut out = None;
        hub.receive(id, &message.to_string(), |m| out = Some(m));
        match out {
            Some(m) => Ok(serde_json::from_str(&m).unwrap()),
            None => Err(wire.last()),
        }
    }

    #[test]
    fn only_paired_tunnel_keys_connect() {
        let (hub, _, _, _) = hub();
        assert_eq!(hub.connect("someone-else", Arc::new(Wire::default())).unwrap_err(), Refused::Unpaired);
    }

    #[test]
    fn the_hub_itself_says_it_is_there() {
        let (hub, id, wire, _) = hub();
        assert_eq!(pass(&hub, &id, &wire, json!({ "type": "ping" })), Err(json!({ "type": "pong" })));
        // Only for itself, never for a bot.
        assert!(pass(&hub, &id, &wire, json!({ "type": "bot-request", "botId": "jarvis", "command": { "type": "ping" }, "requestId": "r1" })).is_err());
        assert_eq!(wire.last()["ok"], false);
    }

    #[test]
    fn a_device_on_another_version_gets_only_the_notice() {
        let phone = key(7);
        let mut paired = Paired::in_memory();
        paired.add("Old iPhone", "ios", "k", &public(&phone), None, 0).unwrap();
        let hub = Hub::new(paired);
        let wire = Arc::new(Wire::default());
        let id = hub.connect("k", wire.clone()).unwrap();
        let mut delivered = 0;
        hub.receive(&id, &json!({ "type": "hello", "protocol": 0, "device": id }).to_string(), |_| delivered += 1);
        assert_eq!(wire.last()["type"], "version-mismatch");
        assert_eq!(wire.last()["update"], "this device");
        hub.receive(&id, &json!({ "type": "submit", "text": "hi", "requestId": "r1" }).to_string(), |_| delivered += 1);
        assert_eq!(delivered, 0);
        // Nothing reaches a device that never matched, not even the Thread's views.
        let before = wire.0.lock().unwrap().len();
        hub.dispatch(&json!({ "type": "thread", "items": [] }).to_string());
        assert_eq!(wire.0.lock().unwrap().len(), before);
    }

    #[test]
    fn a_hello_must_name_the_device_whose_key_connected() {
        let phone = key(7);
        let mut paired = Paired::in_memory();
        paired.add("Ana's iPhone", "ios", "k1", &public(&phone), None, 0).unwrap();
        let other = paired.add("Ben's iPad", "ios", "k2", &public(&key(8)), None, 0).unwrap();
        let hub = Hub::new(paired);
        let wire = Arc::new(Wire::default());
        let id = hub.connect("k1", wire.clone()).unwrap();
        let mut delivered = 0;
        hub.receive(&id, &json!({ "type": "hello", "protocol": PROTOCOL_VERSION, "device": other.id }).to_string(), |_| delivered += 1);
        assert_eq!(wire.last()["type"], "refused");
        hub.receive(&id, &json!({ "type": "submit", "text": "hi" }).to_string(), |_| delivered += 1);
        assert_eq!(delivered, 0);
    }

    #[test]
    fn a_device_unpairs_only_itself() {
        let phone = key(7);
        let mut paired = Paired::in_memory();
        let ana = paired.add("Ana's iPhone", "ios", "k1", &public(&phone), None, 0).unwrap();
        let ben = paired.add("Ben's iPad", "ios", "k2", &public(&key(8)), None, 0).unwrap();
        let hub = Hub::new(paired);
        let wire = Arc::new(Wire::default());
        let id = hub.connect("k1", wire.clone()).unwrap();
        hub.receive(&id, &json!({ "type": "hello", "protocol": PROTOCOL_VERSION, "device": ana.id }).to_string(), |_| {});
        let mut delivered = false;
        // Naming another device changes nothing: the tunnel's own device is the one unpaired.
        hub.receive(&id, &json!({ "type": "unpair", "device": ben.id, "requestId": "u1" }).to_string(), |_| delivered = true);
        assert!(!delivered, "unpair never reaches the agent");
        assert!(wire.0.lock().unwrap().contains(&farewell()[0]));
        let left: Vec<String> = hub.paired.lock().unwrap().list().iter().map(|d| d.id.clone()).collect();
        assert_eq!(left, vec![ben.id]);
        assert_eq!(hub.connect("k1", Arc::new(Wire::default())).unwrap_err(), Refused::Unpaired);
        // Before its hello, a device can't unpair anything.
        let stranger_wire = Arc::new(Wire::default());
        let ben_id = hub.connect("k2", stranger_wire.clone()).unwrap();
        hub.receive(&ben_id, &json!({ "type": "unpair" }).to_string(), |_| {});
        assert_eq!(hub.paired.lock().unwrap().list().len(), 1);
    }

    #[test]
    fn a_closed_connection_doesnt_end_a_newer_one() {
        let (hub, id, old, _) = hub();
        let newer: Arc<dyn Transport> = Arc::new(Wire::default());
        let tunnel_key = hub.paired.lock().unwrap().by_id(&id).unwrap().tunnel_key.clone();
        hub.connect(&tunnel_key, newer.clone()).unwrap();
        let old: Arc<dyn Transport> = old;
        hub.disconnect(&id, &old);
        assert!(hub.sessions.lock().unwrap().contains_key(&id));
        hub.disconnect(&id, &newer);
        assert!(!hub.sessions.lock().unwrap().contains_key(&id));
    }

    #[test]
    fn settings_and_everything_unlisted_are_refused_over_the_tunnel() {
        let (hub, id, wire, _) = hub();
        for kind in ["connections", "grants", "grant-revoke", "preferences", "skills", "note-save", "note-delete", "bot-save", "room", "memory", "memory-edit", "forget", "away", "away-end", "vault", "vault-review", "voice-session", "voice-ask", "speak", "keys-changed", "programs-changed", "shell-changed", "mcp-save", "mcp-reconnect", "ssh-save", "ssh-test", "setup", "kit-preview", "kit-apply", "usage", "something-new", ""] {
            let refused = pass(&hub, &id, &wire, json!({ "type": kind, "requestId": format!("r-{kind}") })).unwrap_err();
            assert_eq!(refused["ok"], false, "{kind}");
            assert_eq!(refused["requestId"], format!("r-{kind}"));
            // Wrapped for another bot, it is refused the same way.
            assert!(pass(&hub, &id, &wire, json!({ "type": "bot-request", "botId": "b1", "requestId": "x", "command": { "type": kind } })).is_err(), "bot-request {kind}");
        }
        assert!(pass(&hub, &id, &wire, json!({ "type": "bot-request", "botId": "b1", "command": { "type": "bot-request", "command": { "type": "submit" } } })).is_err());
    }

    #[test]
    fn a_paired_device_reads_the_hubs_notes() {
        let (hub, id, wire, _) = hub();
        for command in [json!({ "type": "notes" }), json!({ "type": "note", "id": "n1" })] {
            let got = pass(&hub, &id, &wire, json!({ "type": "bot-request", "botId": "b1", "requestId": "r1", "command": command })).unwrap();
            assert_eq!(got["command"], command);
            assert_eq!(got["client"], format!("device:{id}"));
        }
    }

    #[test]
    fn a_paired_device_reads_and_stars_the_hubs_library() {
        let (hub, id, wire, _) = hub();
        for command in [json!({ "type": "library" }), json!({ "type": "library-star", "item": "file:f1", "on": true }), json!({ "type": "asset", "id": "f1", "part": 0 }), json!({ "type": "attach", "id": "u1", "part": 0, "parts": 1, "data": "aGk=" })] {
            let got = pass(&hub, &id, &wire, json!({ "type": "bot-request", "botId": "b1", "requestId": "r1", "command": command })).unwrap();
            assert_eq!(got["command"], command);
        }
    }

    #[test]
    fn input_is_marked_with_the_device_and_claims_are_dropped() {
        let (hub, id, wire, _) = hub();
        let got = pass(&hub, &id, &wire, json!({ "type": "submit", "text": "Hi", "source": "typed", "requestId": "r1", "authenticated": true, "pairedDevice": "someone", "client": "app" })).unwrap();
        assert_eq!(got["pairedDevice"], id);
        assert_eq!(got["client"], format!("device:{id}"));
        assert!(got.get("authenticated").is_none());
        let wrapped = pass(&hub, &id, &wire, json!({ "type": "bot-request", "botId": "b1", "requestId": "r2", "command": { "type": "submit", "text": "Hi", "authenticated": true } })).unwrap();
        assert_eq!(wrapped["command"]["pairedDevice"], id);
        assert!(wrapped["command"].get("authenticated").is_none());
        // Deny needs no signature, and stays unauthenticated.
        let deny = pass(&hub, &id, &wire, json!({ "type": "approval", "id": "p1", "allow": false, "requestId": "r3" })).unwrap();
        assert!(deny.get("authenticated").is_none());
    }

    #[test]
    fn allow_counts_only_with_the_devices_approval_signature() {
        let (hub, id, wire, phone) = hub();
        let hub_id = hub.paired.lock().unwrap().hub_id().to_owned();
        let allow = json!({ "type": "approval", "id": "p1", "key": "k-digest", "allow": true, "always": false });
        let with = |command: &Value, request_id: &str, signature: Option<String>| {
            let mut m = command.clone();
            m["requestId"] = request_id.into();
            if let Some(s) = signature {
                m["signature"] = s.into();
            }
            m
        };
        // A claim of authentication is not a signature.
        let mut claimed = with(&allow, "r1", None);
        claimed["authenticated"] = true.into();
        assert!(pass(&hub, &id, &wire, claimed).is_err());
        // Another key, another hub's ID, another request ID, or a changed command don't count.
        assert!(pass(&hub, &id, &wire, with(&allow, "r1", Some(sign(&key(9), &hub_id, "r1", &allow)))).is_err());
        assert!(pass(&hub, &id, &wire, with(&allow, "r1", Some(sign(&phone, "another-hub", "r1", &allow)))).is_err());
        assert!(pass(&hub, &id, &wire, with(&allow, "r2", Some(sign(&phone, &hub_id, "r1", &allow)))).is_err());
        let grant = json!({ "type": "approval", "id": "p1", "key": "k-digest", "allow": true, "always": true });
        assert!(pass(&hub, &id, &wire, with(&grant, "r1", Some(sign(&phone, &hub_id, "r1", &allow)))).is_err(), "an Allow can't become a grant");
        assert!(pass(&hub, &id, &wire, with(&allow, "r1", Some("not base64!".into()))).is_err());
        // The right signature passes, marked authenticated, once.
        let good = with(&allow, "r1", Some(sign(&phone, &hub_id, "r1", &allow)));
        let got = pass(&hub, &id, &wire, good.clone()).unwrap();
        assert_eq!(got["authenticated"], true);
        assert!(got.get("signature").is_none());
        assert_eq!(pass(&hub, &id, &wire, good).unwrap_err()["error"], Refused::Replayed.message());
        // Inside bot-request, the signature covers the command.
        let mut wrapped = json!({ "type": "bot-request", "botId": "b1", "requestId": "r5", "command": allow });
        wrapped["signature"] = sign(&phone, &hub_id, "r5", &allow).into();
        assert_eq!(pass(&hub, &id, &wire, wrapped).unwrap()["authenticated"], true);
    }

    #[test]
    fn adding_a_suggested_rule_needs_the_signature_and_dismissing_doesnt() {
        let (hub, id, wire, phone) = hub();
        let hub_id = hub.paired.lock().unwrap().hub_id().to_owned();
        let dismiss = pass(&hub, &id, &wire, json!({ "type": "proposal", "id": "d1", "accept": false, "requestId": "r1" })).unwrap();
        assert!(dismiss.get("authenticated").is_none());
        let add = json!({ "type": "proposal", "id": "d1", "accept": true });
        let mut claimed = add.clone();
        claimed["requestId"] = "r2".into();
        claimed["authenticated"] = true.into();
        assert!(pass(&hub, &id, &wire, claimed).is_err());
        let mut signed = add.clone();
        signed["requestId"] = "r3".into();
        signed["signature"] = sign(&phone, &hub_id, "r3", &add).into();
        assert_eq!(pass(&hub, &id, &wire, signed).unwrap()["authenticated"], true);
    }

    #[test]
    fn unpairing_ends_the_session_and_its_signatures() {
        let (hub, id, wire, phone) = hub();
        let hub_id = hub.paired.lock().unwrap().hub_id().to_owned();
        assert!(hub.unpair(&id).unwrap());
        let allow = json!({ "type": "approval", "id": "p1", "key": "k", "allow": true, "always": false });
        let mut m = allow.clone();
        m["requestId"] = "r1".into();
        m["signature"] = sign(&phone, &hub_id, "r1", &allow).into();
        let mut delivered = false;
        hub.receive(&id, &m.to_string(), |_| delivered = true);
        assert!(!delivered);
        assert_eq!(hub.connect("tunnel-key-1", wire).unwrap_err(), Refused::Unpaired);
    }

    #[test]
    fn replies_go_only_to_the_client_that_asked() {
        let (hub, id, wire, _) = hub();
        let before = wire.0.lock().unwrap().len();
        assert!(hub.dispatch(&json!({ "type": "reply", "requestId": "a1", "ok": true }).to_string()), "the app's reply stays with the app");
        assert_eq!(wire.0.lock().unwrap().len(), before);
        assert!(!hub.dispatch(&json!({ "type": "reply", "client": format!("device:{id}"), "requestId": "d1", "ok": true }).to_string()));
        assert_eq!(wire.last()["requestId"], "d1");
        assert!(hub.dispatch(&json!({ "type": "thread", "botId": "jarvis", "items": [] }).to_string()));
        assert_eq!(wire.last()["type"], "thread");
        // A local notification is the app's; push to a device is decided by the agent per client.
        assert_eq!(route(&json!({ "type": "notify", "title": "x" }).to_string()), Route::App);
        assert_eq!(route("not json"), Route::App);
    }

    #[test]
    fn a_message_goes_where_its_whole_text_says() {
        let everyone = |m: &str| assert_eq!(route(m), Route::Everyone, "{m}");
        let app = |m: &str| assert_eq!(route(m), Route::App, "{m}");
        let device = |m: &str| assert_eq!(route(m), Route::Device("d1".into()), "{m}");
        for kind in ["thread", "live", "state", "stream", "artifacts", "memory-changed"] {
            everyone(&json!({ "type": kind }).to_string());
            app(&json!({ "type": kind, "client": "app" }).to_string());
            device(&json!({ "type": kind, "client": "device:d1" }).to_string());
        }
        // The client counts wherever it stands, however it is written, and without a type.
        device(r#" { "items": [{ "a": [1, null] }], "client": "device:d1", "type": "reply" } "#);
        device(r#"{"\u0063lient":"\u0064evice:d1"}"#);
        assert_eq!(route(r#"{"client":"device:"}"#), Route::Device(String::new()));
        // Text that looks like a header, and a client that isn't the message's own.
        everyone(r#"{"type":"thread","text":"\"client\":\"device:d1\""}"#);
        everyone(r#"{"type":"thread","item":{"client":"device:d1","type":"reply"},"items":[{"client":"device:d1"}]}"#);
        // Fields that aren't text don't count, and of two the last one does.
        everyone(r#"{"type":"thread","client":null}"#);
        everyone(r#"{"type":"thread","client":{"client":"device:d1"}}"#);
        app(r#"{"type":["thread"]}"#);
        everyone(r#"{"type":"reply","client":"device:d1","type":"thread","client":7}"#);
        device(r#"{"client":7,"client":"device:d1"}"#);
        app(r#"["type","thread"]"#);
        app(r#""thread""#);
    }

    #[test]
    fn a_header_routes_as_the_whole_message_does() {
        let deep = |n: usize| format!("{}{}", "[".repeat(n), "]".repeat(n));
        let nested = |n: usize| format!("{}1{}", r#"{"a":"#.repeat(n), "}".repeat(n));
        let raw = "$serde_json::private::RawValue";
        let mut values: Vec<String> = [
            "1", "-0", "1.5e3", "1e999", "-1e999", "01", "1.", "18446744073709551616", "true", "tru", "null", "nul", "\"\"", "\"a", "\"\\ud800\"", "\"\\ud83d\\ude00\"",
            "\"\\udc00\"", "\"\\ud800x\"", "\"\\x\"", "\"\\u12\"", "\"\n\"", "\"\u{0}\"", "\"thread\"", "\"device:d1\"", "[1,]", "[1 2]", "[,]", "{\"a\":1,}", "{\"a\"}", "{a:1}", "{1:1}",
            "{\"\\ud800\":1}", "{\"type\":\"thread\"}", "[]", "{}", "", "/**/1", "NaN",
        ]
        .map(str::to_owned)
        .to_vec();
        values.extend([deep(126), deep(127), deep(128), deep(5000), nested(126), nested(127), nested(128)]);
        values.extend([format!(r#"{{"{raw}":5}}"#), format!(r#"{{"{raw}":"[1]"}}"#), format!(r#"{{"{raw}":"["}}"#), format!(r#"{{"a":1,"{raw}":5}}"#)]);
        let mut messages = values.clone();
        messages.push(format!(r#"{{"{raw}":"{{\"type\":\"thread\"}}"}}"#));
        for value in &values {
            for head in [r#""type":"thread""#, r#""client":"device:d1""#, r#""type":"thread","client":"device:d1""#, r#""type":"reply""#] {
                for name in ["x", "type", "client"] {
                    messages.push(format!(r#"{{{head},"{name}":{value}}}"#));
                    messages.push(format!(r#"{{"{name}":{value},{head}}}"#));
                }
                messages.push(format!(r#"{{{head},"items":[{value}]}}"#));
                messages.push(format!("{{{head}}}{value}"));
            }
        }
        // Every message cut short.
        let whole = r#"{"type":"thread","n":-1.5e2,"client":"device:d1","t":"\u00e9\n"}"#;
        messages.extend((0..=whole.len()).map(|end| whole[..end].to_owned()));
        for message in &messages {
            let expected = route_whole(message);
            assert_eq!(route(message), expected, "{message}");
        }
        for routed in [Route::App, Route::Everyone, Route::Device("d1".into())] {
            assert!(messages.iter().any(|m| route(m) == routed), "{routed:?} is among them");
        }
    }

    #[test]
    fn a_message_for_a_device_that_isnt_connected_never_reaches_the_app() {
        let hub = Hub::new(Paired::in_memory());
        assert!(!hub.dispatch(r#"{"type":"reply","ok":true,"client":"device:gone"}"#));
        assert!(!hub.dispatch(r#"{"type":"thread","client":"device:gone"}"#));
        for message in [r#"{"type":"thread"}"#, r#"{"type":"reply","client":"app"}"#, "not json", "", r#"{"client":"device:gone""#] {
            assert!(hub.dispatch(message), "{message}");
        }
    }

    #[test]
    fn a_hub_keeps_at_most_eight_devices_with_valid_keys() {
        let mut paired = Paired::in_memory();
        assert!(paired.add("x", "ios", "t0", "AAAA", None, 0).is_err());
        for i in 0..MAX_PAIRED {
            paired.add(&format!("d{i}"), "android", &format!("t{i}"), &public(&key(i as u8 + 1)), None, 0).unwrap();
        }
        assert!(paired.add("one more", "ios", "t99", &public(&key(50)), None, 0).unwrap_err().contains("eight"));
        assert!(paired.add("dup", "ios", "t0", &public(&key(51)), None, 0).is_err());
    }

    #[test]
    fn the_paired_list_and_hub_id_survive_a_restart() {
        let dir = std::env::temp_dir().join(format!("divergent-paired-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (hub_id, device) = {
            let mut paired = Paired::open(dir.clone());
            let device = paired.add("iPad", "ios", "t", &public(&key(3)), None, 5).unwrap();
            (paired.hub_id().to_owned(), device)
        };
        let paired = Paired::open(dir.clone());
        assert_eq!(paired.hub_id(), hub_id);
        assert_eq!(paired.list(), &[device]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pairing_the_same_installation_again_takes_its_old_entrys_place() {
        let phone = key(7);
        const ID: &str = "installation-0001";
        let mut paired = Paired::in_memory();
        let old = paired.add("Ana's iPhone", "ios", "k1", &public(&phone), Some(ID), 0).unwrap();
        for i in 1..MAX_PAIRED {
            paired.add("iPad", "ios", &format!("other-{i}"), &public(&phone), None, 0).unwrap();
        }
        // The list is full: another device has no room, this one does.
        assert!(paired.room_for(Some("installation-0002")).is_err() && paired.room_for(None).is_err());
        assert_eq!(paired.replaced_by(Some(ID)).unwrap().id, old.id);
        let hub = Hub::new(paired);
        let wire = Arc::new(Wire::default());
        hub.connect("k1", wire.clone()).unwrap();
        let new = hub.pair("Ana's iPhone", "ios", "k2", &public(&phone), Some(ID), 0).unwrap();
        let paired = hub.paired.lock().unwrap();
        assert_eq!(paired.list().len(), MAX_PAIRED);
        assert!(paired.by_id(&old.id).is_none() && paired.by_id(&new.id).is_some());
        assert_eq!(paired.removed().collect::<Vec<_>>(), ["k1"]);
        drop(paired);
        assert_eq!(wire.0.lock().unwrap().iter().map(|l| serde_json::from_str::<Value>(l).unwrap()["type"].clone()).collect::<Vec<_>>(), ["unpaired", "refused"]);
        assert!(hub.connect("k1", wire).is_err(), "a removed key opens no session");
    }

    #[test]
    fn removed_keys_are_kept_until_heard_for_a_while_and_not_too_many() {
        let dir = std::env::temp_dir().join(format!("divergent-removed-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let phone = key(7);
        let mut paired = Paired::open(dir.clone());
        for i in 0..MAX_REMOVED + 2 {
            let device = paired.add("Phone", "ios", &format!("k{i}"), &public(&phone), None, 0).unwrap();
            assert!(paired.remove(&device.id).unwrap());
        }
        let mut again = Paired::open(dir.clone());
        assert_eq!(again.removed().count(), MAX_REMOVED);
        assert_eq!(again.removed().next(), Some("k2"), "the oldest go first");
        assert!(again.heard("k2") && !again.heard("k2"));
        assert_eq!(Paired::open(dir.clone()).removed().count(), MAX_REMOVED - 1);
        again.prune(now() + REMOVED_FOR + 1);
        assert_eq!(again.removed().count(), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_device_paired_before_says_its_installation_with_hello() {
        let phone = key(7);
        let mut paired = Paired::in_memory();
        let id = paired.add("Ana's iPhone", "ios", "k", &public(&phone), None, 0).unwrap().id;
        let hub = Hub::new(paired);
        hub.connect("k", Arc::new(Wire::default())).unwrap();
        let mut got = None;
        hub.receive(&id, &json!({ "type": "hello", "protocol": PROTOCOL_VERSION, "device": id, "install": "installation-0001" }).to_string(), |m| got = Some(m));
        assert!(!got.unwrap().contains("installation"), "the agent has no use for it");
        assert_eq!(hub.paired.lock().unwrap().replaced_by(Some("installation-0001")).unwrap().id, id);
    }
}
