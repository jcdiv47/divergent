//! The manager (docs/architecture/server.md "What runs"): it starts the spaces, holds the server's relay and the spaces'
//! tunnel keys, and has the relay admit the devices. What people say never comes by here: a space tells it only what
//! `link.rs` lists, and it refuses the rest.
//!
//! It has one local socket. A space connects to it and is told apart by its system account; `divergent-server setup`,
//! `status`, `pair` and `reset` do, as the system's administrator or the manager's own account.

mod launcher;
mod relay;
mod store;

use std::collections::HashMap;
use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use qrcode::render::unicode::Dense1x2;
use serde_json::{Value, json};
use zeroize::Zeroizing;

use crate::lines::Lines;
use crate::tunnel::Config;
use launcher::{Launcher, own_account};
use relay::Relay;
use store::Store;

pub const SOCKET: &str = "/run/divergent/manager.sock";
/// More than a space's devices, the last ones it removed, its own and a code's.
const MOST_KEYS: usize = 32;

pub enum Event {
    Space(String, Arc<Connection>),
    Said(String, Arc<Connection>, Value),
    Left(Arc<Connection>),
    Asked(Arc<Connection>, Value),
    /// Setting up: the relay's address and token were tried, and this is its region.
    SetUp(Arc<Connection>, SetUp),
    /// The keys of this version were registered, or not.
    Relay(u64, Result<(), String>),
}

pub struct SetUp {
    name: String,
    url: String,
    token: Zeroizing<String>,
    region: Value,
}

pub struct Connection(Mutex<UnixStream>);

impl Connection {
    fn say(&self, message: &Value) {
        let _ = self.0.lock().unwrap().write_all(format!("{message}\n").as_bytes());
    }

    fn fail(&self, error: &str) {
        self.say(&json!({ "type": "failed", "error": error }));
    }

    fn end(&self) {
        let _ = self.0.lock().unwrap().shutdown(std::net::Shutdown::Both);
    }
}

/// The account of the process at the other end.
fn peer(stream: &UnixStream) -> Option<u32> {
    #[cfg(target_os = "linux")]
    // SAFETY: `peer` has the size that is given with it.
    unsafe {
        let mut peer: libc::ucred = std::mem::zeroed();
        let mut size = size_of::<libc::ucred>() as libc::socklen_t;
        let done = libc::getsockopt(stream.as_raw_fd(), libc::SOL_SOCKET, libc::SO_PEERCRED, (&raw mut peer).cast(), &mut size);
        (done == 0).then_some(peer.uid)
    }
    #[cfg(not(target_os = "linux"))]
    // SAFETY: both numbers are valid pointers for the call.
    unsafe {
        let (mut uid, mut gid) = (0, 0);
        (libc::getpeereid(stream.as_raw_fd(), &mut uid, &mut gid) == 0).then_some(uid)
    }
}

/// Somebody at the terminal who waits until a device came with the code they are shown.
struct Waiting {
    asked: Arc<Connection>,
    /// Which space the device is for.
    space: String,
    /// Whether all its devices are removed first ("reset"), and whether the space was told.
    reset: bool,
    told: bool,
    /// The code, and the version of the keys the relay has to have before it is any use.
    code: Option<(String, u64)>,
}

#[derive(Default)]
struct Space {
    connection: Option<Arc<Connection>>,
    health: Value,
}

struct Manager {
    store: Store,
    launcher: Arc<Mutex<Launcher>>,
    spaces: HashMap<String, Space>,
    relay: Relay,
    /// How the last registration went; none so far.
    relayed: Option<Result<(), String>>,
    /// The version the relay has.
    admitted: u64,
    pairing: Option<Waiting>,
    events: Sender<Event>,
}

pub struct Options<'a> {
    pub data: &'a Path,
    pub key: Option<&'a Path>,
    pub socket: &'a Path,
    pub launcher: &'a str,
    pub unit: &'a str,
}

pub fn run(options: &Options) -> Result<(), String> {
    let store = Store::open(options.data, options.key)?;
    let launcher = match options.launcher {
        "systemd" => Launcher::Systemd { user: false, unit: options.unit.into() },
        "systemd-user" => Launcher::Systemd { user: true, unit: options.unit.into() },
        "direct" => Launcher::Direct { spaces: options.data.join("spaces"), socket: std::path::absolute(options.socket).map_err(|e| e.to_string())?, running: HashMap::new() },
        other => return Err(format!("{other} starts no spaces.")),
    };
    let others = matches!(launcher, Launcher::Systemd { user: false, .. });
    let launcher = Arc::new(Mutex::new(launcher));
    let (events, next) = channel();
    listen(options.socket, others, launcher.clone(), events.clone())?;
    let mut manager = Manager { store, launcher, spaces: HashMap::new(), relay: Relay::default(), relayed: None, admitted: 0, pairing: None, events };
    manager.use_relay();
    for id in manager.store.spaces() {
        manager.start(&id);
    }
    log::info!("the manager runs {} spaces", manager.spaces.len());
    loop {
        match next.recv_timeout(Duration::from_secs(1)) {
            Ok(event) => manager.on(event),
            Err(RecvTimeoutError::Timeout) => manager.launcher.lock().unwrap().tend(),
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
        }
    }
}

fn listen(socket: &Path, others: bool, launcher: Arc<Mutex<Launcher>>, events: Sender<Event>) -> Result<(), String> {
    let failed = |e: std::io::Error| format!("{} can't be listened on: {e}", socket.display());
    // The store's lock says that no other manager uses it.
    match std::fs::remove_file(socket) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => return Err(failed(error)),
        _ => {}
    }
    let listener = UnixListener::bind(socket).map_err(failed)?;
    // Spaces have accounts of their own, so everybody may knock; who is let in is decided below.
    std::fs::set_permissions(socket, PermissionsExt::from_mode(if others { 0o666 } else { 0o600 })).map_err(failed)?;
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let (launcher, events) = (launcher.clone(), events.clone());
            std::thread::spawn(move || serve(stream, &launcher, &events));
        }
    });
    Ok(())
}

fn serve(stream: UnixStream, launcher: &Mutex<Launcher>, events: &Sender<Event>) {
    let (Some(uid), Ok(input)) = (peer(&stream), stream.try_clone()) else { return };
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    // Whoever says nothing doesn't stay.
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let connection = Arc::new(Connection(Mutex::new(stream)));
    let mut lines = Lines::new(input);
    let Some(first) = lines.next().and_then(|line| serde_json::from_slice::<Value>(&line).ok()) else { return };
    let _ = connection.0.lock().unwrap().set_read_timeout(None);
    if first["type"] == "space" {
        let id = first["id"].as_str().unwrap_or_default().to_owned();
        if !launcher.lock().unwrap().expects(uid, &id) {
            log::warn!("account {uid} isn't the one of space {id}");
            return;
        }
        let _ = events.send(Event::Space(id.clone(), connection.clone()));
        while let Some(line) = lines.next() {
            if let Ok(message) = serde_json::from_slice(&line) {
                let _ = events.send(Event::Said(id.clone(), connection.clone(), message));
            }
        }
    } else if uid == 0 || uid == own_account() {
        match first["type"].as_str() {
            Some("setup") => match set_up(&first) {
                Ok(done) => drop(events.send(Event::SetUp(connection.clone(), done))),
                Err(error) => connection.fail(&error),
            },
            _ => drop(events.send(Event::Asked(connection.clone(), first))),
        }
        // It waits for answers until one side ends it.
        while lines.next().is_some() {}
    } else {
        connection.fail("Only this machine's administrator can do that. Use sudo.");
    }
    let _ = events.send(Event::Left(connection));
}

fn set_up(message: &Value) -> Result<SetUp, String> {
    let text = |name: &str| message[name].as_str().map(str::trim).unwrap_or_default().to_owned();
    let (name, url, token) = (text("name"), relay::address(&text("relay"))?, Zeroizing::new(text("token")));
    if !(1..=64).contains(&name.chars().count()) || name.chars().any(char::is_control) {
        return Err("A server's name has 1 to 64 characters.".into());
    }
    let region = relay::region(&url, &token)?;
    Ok(SetUp { name, url, token, region })
}

impl Manager {
    fn on(&mut self, event: Event) {
        match event {
            Event::Space(id, connection) => self.space(id, connection),
            Event::Said(id, connection, message) => {
                // A space that connected anew is heard on its new connection only.
                if self.spaces.get(&id).and_then(|space| space.connection.as_ref()).is_some_and(|now| Arc::ptr_eq(now, &connection)) {
                    self.said(&id, message);
                }
            }
            Event::Left(connection) => {
                for space in self.spaces.values_mut().filter(|space| space.connection.as_ref().is_some_and(|now| Arc::ptr_eq(now, &connection))) {
                    (space.connection, space.health) = (None, Value::Null);
                }
                if let Some(waiting) = self.pairing.take_if(|waiting| Arc::ptr_eq(&waiting.asked, &connection)) {
                    self.tell(&waiting.space, &json!({ "type": "pair-cancel" }));
                }
            }
            Event::SetUp(connection, done) => match self.set_up(done) {
                Ok(()) => connection.say(&json!({ "type": "set-up" })),
                Err(error) => connection.fail(&error),
            },
            Event::Asked(connection, message) => match message["type"].as_str() {
                Some("status") => connection.say(&self.status()),
                Some("pair") => match self.store.administrator() {
                    Some(id) => self.pair(connection, id, false),
                    None => connection.fail("Set the server up first: divergent-server setup."),
                },
                Some("reset") => match message["id"].as_str().filter(|id| self.store.spaces().iter().any(|space| space == id)) {
                    Some(id) => self.pair(connection, id.into(), true),
                    None => connection.fail("There is no such space. divergent-server status lists them."),
                },
                _ => connection.fail("The manager doesn't know that."),
            },
            Event::Relay(version, result) => self.relayed(version, result),
        }
    }

    fn start(&mut self, id: &str) {
        self.spaces.entry(id.into()).or_default();
        if let Err(error) = self.launcher.lock().unwrap().start(id) {
            log::error!("space {id} didn't start: {error}");
        }
    }

    fn use_relay(&self) {
        if let (Some(url), Some(token)) = (self.store.server["relay"]["url"].as_str(), self.store.secrets["relayToken"].as_str()) {
            self.relay.start(url.into(), Zeroizing::new(token.into()), self.events.clone());
        }
    }

    /// The first time only: changing the relay changes every space's address.
    fn set_up(&mut self, new: SetUp) -> Result<(), String> {
        if self.store.administrator().is_some() {
            return Err("This server is set up already.".into());
        }
        let mut random = [0; 5];
        getrandom::fill(&mut random).map_err(|e| e.to_string())?;
        let id: String = std::iter::once("s".to_owned()).chain(random.iter().map(|byte| format!("{byte:02x}"))).collect();
        let before = (self.store.server.clone(), self.store.secrets.clone());
        self.store.secrets["tunnels"][&id] = Config::new(new.region.clone())?.into_value();
        self.store.secrets["relayToken"] = json!(new.token.as_str());
        self.store.server["name"] = json!(new.name);
        self.store.server["relay"] = json!({ "url": new.url, "region": new.region });
        self.store.server["people"] = json!([{ "id": id, "name": "Administrator", "administrator": true }]);
        if let Err(error) = self.store.save() {
            (self.store.server, self.store.secrets) = before;
            return Err(error);
        }
        self.use_relay();
        self.start(&id);
        Ok(())
    }

    fn space(&mut self, id: String, connection: Arc<Connection>) {
        let tunnel = &self.store.secrets["tunnels"][&id];
        if !self.store.spaces().contains(&id) || tunnel.is_null() {
            log::warn!("nobody has the space {id}");
            return connection.end();
        }
        connection.say(&json!({ "type": "tunnel", "config": tunnel }));
        self.spaces.entry(id.clone()).or_default().connection = Some(connection);
        if self.pairing.as_ref().is_some_and(|waiting| waiting.space == id) {
            self.ask_for_code();
        }
    }

    /// Resolves whether the space is there to hear it.
    fn tell(&self, id: &str, message: &Value) -> bool {
        let space = self.spaces.get(id).and_then(|space| space.connection.clone());
        if let Some(space) = &space {
            space.say(message);
        }
        space.is_some()
    }

    /// Asks the space for its code. One that isn't there yet is asked when it comes.
    fn ask_for_code(&mut self) {
        let Some(waiting) = &self.pairing else { return };
        // It may have done all of it before it went: a second reset would remove the device that just came.
        if waiting.reset && waiting.told {
            return self.end_pairing(&json!({ "type": "failed", "error": "The space started again meanwhile. Look at divergent-server status, and reset it once more if no device came." }));
        }
        let told = self.tell(&waiting.space, &json!({ "type": if waiting.reset { "reset" } else { "pair-first" } }));
        if let Some(waiting) = &mut self.pairing {
            waiting.told = told;
        }
    }

    fn said(&mut self, id: &str, message: Value) {
        let waited_for = self.pairing.as_ref().is_some_and(|waiting| waiting.space == id);
        match message["type"].as_str() {
            Some("health") => {
                let known = |field: &str| message[field].as_u64();
                self.spaces.entry(id.into()).or_default().health = json!({ "unlocked": message["unlocked"] == true, "devices": known("devices"), "connected": known("connected") });
            }
            Some("relay-keys") => {
                let keys: Option<Vec<String>> = message["keys"].as_array().map(|keys| keys.iter().filter_map(|key| key.as_str().map(str::to_owned)).collect());
                let Some(keys) = keys.filter(|keys| keys.len() <= MOST_KEYS) else { return log::warn!("space {id} wants too many keys admitted") };
                // Kept, so that the devices of a space that isn't there stay admitted.
                let person = self.store.server["people"].as_array_mut().and_then(|people| people.iter_mut().find(|person| person["id"] == id));
                if let Some(person) = person.filter(|person| person["keys"] != json!(keys)) {
                    person["keys"] = json!(keys);
                    let _ = self.store.save().inspect_err(|error| log::error!("{error}"));
                }
                self.admit();
            }
            Some("pair-code") if waited_for => {
                let version = self.admit();
                if let (Some(waiting), Some(link)) = (&mut self.pairing, message["link"].as_str()) {
                    waiting.code = Some((link.into(), version));
                }
                self.show_code();
            }
            Some("pair-joined") if waited_for => self.end_pairing(&json!({ "type": "joined", "name": message["name"] })),
            Some("pair-ended") if waited_for => {
                let why = message["error"].as_str().unwrap_or("The code is no longer good. Ask for a new one.");
                self.end_pairing(&json!({ "type": "failed", "error": why }));
            }
            // For somebody who left meanwhile.
            Some("pair-code" | "pair-joined" | "pair-ended") => {}
            other => log::warn!("space {id} said something that isn't for the manager: {}", other.map_or(0, str::len)),
        }
    }

    /// Has the relay admit what the spaces named last. Resolves the version these keys have.
    fn admit(&self) -> u64 {
        let named = self.store.server["people"].as_array().into_iter().flatten().filter_map(|person| person["keys"].as_array());
        let mut keys: Vec<String> = named.flatten().filter_map(|key| key.as_str().map(str::to_owned)).collect();
        keys.sort();
        keys.dedup();
        self.relay.admit(keys)
    }

    fn relayed(&mut self, version: u64, result: Result<(), String>) {
        match &result {
            Ok(()) => self.admitted = version,
            Err(error) => {
                log::warn!("the relay doesn't have the devices' keys: {error}");
                // It is tried again, but nobody should stare at a code that can't work.
                if let Some(waiting) = self.pairing.take_if(|waiting| waiting.code.is_some()) {
                    waiting.asked.say(&json!({ "type": "failed", "error": error }));
                    self.tell(&waiting.space, &json!({ "type": "pair-cancel" }));
                }
            }
        }
        self.relayed = Some(result);
        self.show_code();
    }

    /// Shows the code once the relay admits its keys: before that the new device couldn't get through.
    fn show_code(&mut self) {
        if let Some(waiting) = &mut self.pairing
            && let Some((link, _)) = waiting.code.take_if(|(_, version)| *version <= self.admitted)
        {
            waiting.asked.say(&json!({ "type": "code", "link": link }));
        }
    }

    fn pair(&mut self, asked: Arc<Connection>, space: String, reset: bool) {
        if let Some(waiting) = self.pairing.take() {
            waiting.asked.fail("Another code was asked for.");
            self.tell(&waiting.space, &json!({ "type": "pair-cancel" }));
        }
        self.pairing = Some(Waiting { asked, space, reset, told: false, code: None });
        self.ask_for_code();
    }

    fn end_pairing(&mut self, say: &Value) {
        if let Some(waiting) = self.pairing.take() {
            waiting.asked.say(say);
        }
    }

    fn status(&self) -> Value {
        let people = self.store.server["people"].as_array().into_iter().flatten();
        let spaces: Vec<Value> = people
            .map(|person| {
                let space = person["id"].as_str().and_then(|id| self.spaces.get(id));
                json!({ "name": person["name"], "id": person["id"], "running": space.is_some_and(|space| space.connection.is_some()), "health": space.map(|space| &space.health) })
            })
            .collect();
        let relay = match &self.relayed {
            None => json!(null),
            Some(Ok(())) => json!("ok"),
            Some(Err(error)) => json!(error),
        };
        json!({ "type": "status", "version": env!("CARGO_PKG_VERSION"), "name": self.store.server["name"], "relay": { "url": self.store.server["relay"]["url"], "state": relay }, "spaces": spaces })
    }
}

// ---- the command ----------------------------------------------------------------------------------------------------

/// `setup`, `status`, `pair` and `reset`: asks the running manager.
pub fn command(what: &[&str]) -> Result<(), String> {
    let (what, socket) = match what {
        [rest @ .., "--socket", socket] => (rest, PathBuf::from(socket)),
        _ => (what, PathBuf::from(SOCKET)),
    };
    let ask = |message: Value| -> Result<Lines<UnixStream>, String> {
        let mut stream = UnixStream::connect(&socket).map_err(|e| format!("The manager isn't running ({}: {e}).", socket.display()))?;
        stream.write_all(format!("{message}\n").as_bytes()).map_err(|e| e.to_string())?;
        Ok(Lines::new(stream))
    };
    let next = |lines: &mut Lines<UnixStream>| -> Result<Value, String> {
        let said: Value = lines.next().and_then(|line| serde_json::from_slice(&line).ok()).ok_or("The manager ended the connection.")?;
        if said["type"] == "failed" { Err(said["error"].as_str().unwrap_or("That didn't work.").into()) } else { Ok(said) }
    };
    match what {
        ["status"] => {
            let status = next(&mut ask(json!({ "type": "status" }))?)?;
            print_status(&status);
            Ok(())
        }
        ["setup", "--relay", relay, "--name", name] => {
            eprintln!("The relay's token:");
            let mut token = Zeroizing::new(String::new());
            std::io::stdin().read_line(&mut token).map_err(|e| e.to_string())?;
            next(&mut ask(json!({ "type": "setup", "relay": relay, "name": name, "token": token.trim() }))?)?;
            println!("{name} is set up. Connect your first device:");
            pair(&mut ask(json!({ "type": "pair" }))?, next)
        }
        ["pair"] => pair(&mut ask(json!({ "type": "pair" }))?, next),
        ["reset", id] => {
            let status = next(&mut ask(json!({ "type": "status" }))?)?;
            let space = status["spaces"].as_array().into_iter().flatten().find(|space| space["id"] == *id);
            let name = space.and_then(|space| space["name"].as_str()).ok_or("There is no such space. divergent-server status lists them.")?;
            eprintln!("This removes every device of {name}, at once. Without their recovery code nobody opens the space again.\nType {id} to go on:");
            let mut typed = String::new();
            std::io::stdin().read_line(&mut typed).map_err(|e| e.to_string())?;
            if typed.trim() != *id {
                return Err("Nothing was changed.".into());
            }
            pair(&mut ask(json!({ "type": "reset", "id": id }))?, next)
        }
        _ => Err(crate::USAGE.into()),
    }
}

fn pair(lines: &mut Lines<UnixStream>, next: impl Fn(&mut Lines<UnixStream>) -> Result<Value, String>) -> Result<(), String> {
    loop {
        let said = next(lines)?;
        match said["type"].as_str() {
            Some("code") => {
                let link = said["link"].as_str().unwrap_or_default();
                if let Ok(code) = qrcode::QrCode::with_error_correction_level(link, qrcode::EcLevel::L) {
                    println!("{}", code.render::<Dense1x2>().quiet_zone(true).build());
                }
                let then = if link.starts_with("divergent://recover") { " It asks for the recovery code." } else { "" };
                println!("{link}\n\nScan it in Divergent, or open the link there.{then} It is good for ten minutes and one device.");
            }
            Some("joined") => {
                println!("Connected: {}", said["name"].as_str().unwrap_or("a device"));
                return Ok(());
            }
            _ => {}
        }
    }
}

fn print_status(status: &Value) {
    let text = |value: &Value| value.as_str().unwrap_or("–").to_owned();
    println!("{}, divergent-server {}", text(&status["name"]), text(&status["version"]));
    println!("Relay: {}, {}", text(&status["relay"]["url"]), text(&status["relay"]["state"]));
    for space in status["spaces"].as_array().into_iter().flatten() {
        let health = &space["health"];
        let state = match (space["running"] == true, &health["unlocked"]) {
            (false, _) => "not running",
            (true, Value::Bool(true)) => "unlocked",
            _ => "locked",
        };
        println!("{} ({}): {state}, {} devices, {} connected", text(&space["name"]), text(&space["id"]), health["devices"].as_u64().unwrap_or(0), health["connected"].as_u64().unwrap_or(0));
    }
}
