//! The manager (docs/architecture/server.md "What runs"): it starts the spaces, holds the server's relay and the spaces'
//! tunnel keys, and has the relay admit the devices. What people say never comes by here: a space tells it only what
//! `link.rs` lists, and it refuses the rest.
//!
//! It has one local socket. A space connects to it and is told apart by its system account; `divergent-server setup`,
//! `status`, `pair`, `reset`, `open`, `close`, `webhooks`, `web`, `backup` and `restore` do, as the system's administrator or the manager's own account. So does the administrator's page (`web.rs`), which this process serves.

pub mod backup;
mod connections;
mod launcher;
mod people;
mod relay;
mod store;
mod web;

use std::collections::HashMap;
use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use backup::{Transfer, Transfers};
use divergent_host::webhook;
use divergent_roster::recovery::{RecoveryCode, Whose};
use qrcode::render::unicode::Dense1x2;
use serde_json::{Value, json};
use tokio::sync::oneshot;
use zeroize::Zeroizing;

use crate::lines::Lines;
use crate::tunnel::Config;
use launcher::{Launcher, own_account};
use relay::Relay;
use store::Store;

pub const SOCKET: &str = "/run/divergent/manager.sock";
/// More than a space's devices, the last ones it removed, its own and a code's.
const MOST_KEYS: usize = 32;
/// How many addresses at home can be open to one space.
const MOST_OPENED: usize = 32;
/// How often it is looked whether a backup is due.
const LOOK: Duration = Duration::from_secs(10);
/// How long spaces have to connect after the manager started, before a backup goes on without them.
const GATHER: Duration = Duration::from_secs(15);
/// What gives the manager's unit the backup folder, which it wouldn't see otherwise.
const DROP_IN: &str = "/etc/systemd/system/divergent-manager.service.d/backups.conf";
/// Where it is then. The unit names the same.
const BOUND: &str = "/run/divergent/backups";

pub enum Event {
    Space(String, Arc<Connection>),
    Said(String, Arc<Connection>, Value),
    Left(Arc<Connection>),
    Asked(Arc<Connection>, Value),
    /// Setting up: the relay's address and token were tried, and this is its region.
    SetUp(Arc<Connection>, SetUp),
    /// The administrator's page: its port and what is kept of its password, or neither to end it.
    Web(Arc<Connection>, Option<(u16, Value)>),
    /// The keys of this version were registered, or not.
    Relay(u64, Result<(), String>),
    /// A space was copied, or without one the server's part.
    BackedUp(Option<String>, Result<(), String>),
    /// All that was due, and the people of long ago who have no backup left.
    BackupDone(Vec<String>),
    /// A webhook, and who waits to tell its sender how it went.
    Hook(webhook::Request, oneshot::Sender<webhook::Answer>),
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

    /// Whether the other end is still there.
    fn is_open(&self) -> bool {
        let mut look = libc::pollfd { fd: self.0.lock().unwrap().as_raw_fd(), events: 0, revents: 0 };
        // SAFETY: one valid entry, and it doesn't wait.
        unsafe { libc::poll(&mut look, 1, 0) >= 0 && look.revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL) == 0 }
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
    /// Where backups are written, when that isn't the folder's own path.
    backups: Option<PathBuf>,
    transfers: Transfers,
    /// Backups are being made, and for whom.
    backing_up: Option<Vec<Arc<Connection>>>,
    /// Who asked for a backup that hasn't begun: the manager has just started, and its spaces aren't all there yet.
    asked_early: Vec<Arc<Connection>>,
    started: Instant,
    /// When a backup was last begun by itself.
    tried: Option<Instant>,
    /// What went wrong with the spaces that are to get their backup.
    not_restored: HashMap<String, String>,
    /// The spaces that couldn't delete all they have.
    not_erased: HashMap<String, String>,
    /// Where this manager listens, for the page it serves.
    socket: PathBuf,
    /// The administrator's page, or why it isn't there.
    web: Option<Result<web::Listener, String>>,
    /// Whether systemd runs it as a service of the system.
    service: bool,
    /// Where webhooks arrive, or why they don't.
    hooks: Option<Result<webhook::Listener, String>>,
    /// Those that a space has and hasn't answered, by the number it answers with.
    hooked: HashMap<u64, (String, oneshot::Sender<webhook::Answer>)>,
    hook_count: u64,
    events: Sender<Event>,
}

pub struct Options<'a> {
    pub data: &'a Path,
    pub key: Option<&'a Path>,
    pub socket: &'a Path,
    pub launcher: &'a str,
    pub unit: &'a str,
    /// Where the backup folder is for this process, which may not see it at its own path.
    pub backups: Option<&'a Path>,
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
    let transfers = Transfers::default();
    listen(options.socket, others, launcher.clone(), transfers.clone(), events.clone())?;
    let mut manager = Manager {
        store,
        launcher,
        spaces: HashMap::new(),
        relay: Relay::default(),
        relayed: None,
        admitted: 0,
        pairing: None,
        backups: options.backups.map(Path::to_owned),
        transfers,
        backing_up: None,
        asked_early: Vec::new(),
        started: Instant::now(),
        tried: None,
        not_restored: HashMap::new(),
        not_erased: HashMap::new(),
        socket: std::path::absolute(options.socket).map_err(|e| e.to_string())?,
        web: None,
        service: others,
        hooks: None,
        hooked: HashMap::new(),
        hook_count: 0,
        events,
    };
    manager.use_relay();
    manager.listen_for_hooks();
    manager.serve_page();
    for id in manager.store.running() {
        manager.start(&id);
    }
    log::info!("the manager runs {} spaces", manager.spaces.len());
    let mut looked = Instant::now();
    loop {
        if !manager.asked_early.is_empty() && manager.is_gathered() {
            for asked in std::mem::take(&mut manager.asked_early) {
                if let Err(error) = manager.back_up_for(&asked) {
                    asked.fail(&error);
                }
            }
        }
        // Not at once: the spaces have just been started.
        if looked.elapsed() > LOOK {
            looked = Instant::now();
            manager.back_up_if_due();
            manager.erase_if_due();
        }
        match next.recv_timeout(Duration::from_secs(1)) {
            Ok(event) => manager.on(event),
            Err(RecvTimeoutError::Timeout) => manager.launcher.lock().unwrap().tend(),
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
        }
    }
}

fn listen(socket: &Path, others: bool, launcher: Arc<Mutex<Launcher>>, transfers: Transfers, events: Sender<Event>) -> Result<(), String> {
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
            let (launcher, transfers, events) = (launcher.clone(), transfers.clone(), events.clone());
            std::thread::spawn(move || serve(stream, &launcher, &transfers, &events));
        }
    });
    Ok(())
}

fn serve(stream: UnixStream, launcher: &Mutex<Launcher>, transfers: &Transfers, events: &Sender<Event>) {
    let (Some(uid), Ok(input)) = (peer(&stream), stream.try_clone()) else { return };
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    // Whoever says nothing doesn't stay.
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let connection = Arc::new(Connection(Mutex::new(stream)));
    let mut lines = Lines::new(input);
    let Some(first) = lines.next().and_then(|line| serde_json::from_slice::<Value>(&line).ok()) else { return };
    let _ = connection.0.lock().unwrap().set_read_timeout(None);
    if let Some(what @ ("space" | "archive" | "fetch-archive")) = first["type"].as_str() {
        let id = first["id"].as_str().unwrap_or_default().to_owned();
        if !launcher.lock().unwrap().expects(uid, &id) {
            log::warn!("account {uid} isn't the one of space {id}");
            return;
        }
        if what != "space" {
            let stream = connection.0.lock().unwrap().try_clone();
            let Ok(stream) = stream else { return };
            backup::transfer(transfers, &id, what == "archive", lines.rest(), stream);
            return connection.end();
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
            Some("connection-look") => match connections::look(&first) {
                Ok(found) => connection.say(&found),
                Err(error) => connection.fail(&error),
            },
            Some("web") => match page_of(&first) {
                Ok(page) => drop(events.send(Event::Web(connection.clone(), page))),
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

/// The port and the password of the administrator's page. Here, since working the password out takes a moment.
fn page_of(message: &Value) -> Result<Option<(u16, Value)>, String> {
    if message["port"].is_null() {
        return Ok(None);
    }
    let port = message["port"].as_u64().and_then(|port| port.try_into().ok()).filter(|port| *port >= 1024).ok_or("Choose a port from 1024 to 65535.")?;
    Ok(Some((port, web::seal(message["password"].as_str().unwrap_or_default())?)))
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
                // Whoever waits for one that went is told to try again.
                let spaces = &self.spaces;
                self.hooked.retain(|_, (id, _)| spaces.get(id).is_some_and(|space| space.connection.is_some()));
                if let Some(waiting) = self.pairing.take_if(|waiting| Arc::ptr_eq(&waiting.asked, &connection)) {
                    self.tell(&waiting.space, &json!({ "type": "pair-cancel" }));
                }
            }
            Event::SetUp(connection, done) => match self.set_up(done) {
                Ok(()) => connection.say(&json!({ "type": "set-up" })),
                Err(error) => connection.fail(&error),
            },
            Event::Web(connection, page) => match self.choose_page(page) {
                Ok(()) => connection.say(&self.status()),
                Err(error) => connection.fail(&error),
            },
            Event::Asked(connection, message) => match message["type"].as_str() {
                Some("status") => connection.say(&self.status()),
                Some("person-add") => match self.add_person(&message) {
                    Ok(id) => connection.say(&json!({ "type": "added", "id": id })),
                    Err(error) => connection.fail(&error),
                },
                Some("person") => match self.change_person(&message) {
                    Ok(()) => connection.say(&json!({ "type": "changed" })),
                    Err(error) => connection.fail(&error),
                },
                Some("connection") => match self.change_connection(&message) {
                    Ok(()) => connection.say(&json!({ "type": "changed" })),
                    Err(error) => connection.fail(&error),
                },
                Some("pair" | "reset") if message["id"].as_str().and_then(|id| self.store.person(id)).is_some_and(|person| !people::is_active(person)) => {
                    connection.fail("This person is suspended or removed. Let them back in first.");
                }
                Some("pair") => match message["id"].as_str().map(str::to_owned).or_else(|| self.store.administrator()) {
                    Some(id) if self.store.person(&id).is_some() => self.pair(connection, id, false),
                    Some(_) => connection.fail("There is no such space. divergent-server status lists them."),
                    None => connection.fail("Set the server up first: divergent-server setup."),
                },
                Some("reset") => match message["id"].as_str().filter(|id| self.store.spaces().iter().any(|space| space == id)) {
                    Some(id) => self.pair(connection, id.into(), true),
                    None => connection.fail("There is no such space. divergent-server status lists them."),
                },
                Some("open" | "close") => match self.open(&message) {
                    Ok(()) => connection.say(&self.status()),
                    Err(error) => connection.fail(&error),
                },
                Some("webhooks") => match self.choose_hooks(&message["port"]) {
                    Ok(()) => connection.say(&self.status()),
                    Err(error) => connection.fail(&error),
                },
                Some("backup") => {
                    if let Err(error) = self.choose_backups(&message).and_then(|()| self.back_up_for(&connection)) {
                        connection.fail(&error);
                    }
                }
                Some("restore") => match self.restore(message) {
                    Ok(()) => connection.say(&json!({ "type": "set-up" })),
                    Err(error) => connection.fail(&error),
                },
                _ => connection.fail("The manager doesn't know that."),
            },
            Event::Relay(version, result) => self.relayed(version, result),
            Event::BackedUp(space, result) => self.backed_up(space.as_deref(), result),
            Event::Hook(request, answer) => self.hook(request, answer),
            Event::BackupDone(forgotten) => {
                if let Some(gone) = self.store.server["gone"].as_array_mut() {
                    gone.retain(|gone| !forgotten.iter().any(|id| gone["id"] == *id));
                }
                let _ = self.store.save().inspect_err(|error| log::error!("{error}"));
                let status = self.status();
                for asked in self.backing_up.take().into_iter().flatten() {
                    asked.say(&json!({ "type": "backed-up", "backup": status["backup"], "spaces": status["spaces"] }));
                }
            }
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
        let id = people::new_id()?;
        let before = (self.store.server.clone(), self.store.secrets.clone());
        self.store.secrets["tunnels"][&id] = Config::new(new.region.clone())?.into_value();
        self.store.secrets["relayToken"] = json!(new.token.as_str());
        let mut server_id = [0; 16];
        getrandom::fill(&mut server_id).map_err(|e| e.to_string())?;
        self.store.server["id"] = json!(server_id.iter().map(|byte| format!("{byte:02x}")).collect::<String>());
        self.store.server["generation"] = json!(0);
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
        let person = self.store.person(&id).cloned().unwrap_or_default();
        if !people::runs(&person) {
            // It was on its way when it was told to stop.
            let _ = self.launcher.lock().unwrap().stop(&id).inspect_err(|error| log::error!("space {id} didn't stop: {error}"));
            return connection.end();
        }
        let restore = &person["restore"];
        if person["erase"] == true {
            connection.say(&json!({ "type": "erase" }));
        } else if restore.is_null() {
            connection.say(&self.tunnel_of(&id));
        } else {
            // First what was in it. Its devices come when that is there.
            match self.backup_folder().and_then(|folder| backup::newest_of_space(&folder, &id, restore["until"].as_str())) {
                Some(file) => {
                    self.transfers.lock().unwrap().insert(id.clone(), Transfer::Fetch(file));
                    connection.say(&json!({ "type": "restore" }));
                }
                None => drop(self.not_restored.insert(id.clone(), "there is no backup of it in the folder".into())),
            }
        }
        self.spaces.entry(id.clone()).or_default().connection = Some(connection);
        if self.pairing.as_ref().is_some_and(|waiting| waiting.space == id) {
            self.ask_for_code();
        }
    }

    /// What a space needs to be reached, and what it may reach.
    fn tunnel_of(&self, id: &str) -> Value {
        let mut message = json!({ "type": "tunnel", "config": self.store.secrets["tunnels"][id], "generation": self.store.server["generation"], "relay": self.store.server["relay"]["url"], "webhooks": self.hook_port() });
        if let (Some(message), Value::Object(reach)) = (message.as_object_mut(), self.reach_of(id)) {
            message.extend(reach);
        }
        message
    }

    /// The addresses at home that the administrator opened to a space.
    fn home_of(&self, id: &str) -> Vec<Value> {
        let person = self.store.server["people"].as_array().into_iter().flatten().find(|person| person["id"] == id);
        person.and_then(|person| person["home"].as_array().cloned()).unwrap_or_default()
    }

    /// Opens an address at home to one space, or closes it again.
    fn open(&mut self, message: &Value) -> Result<(), String> {
        let id = match message["space"].as_str() {
            Some(id) => id.to_owned(),
            None => self.store.administrator().ok_or("Set the server up first: divergent-server setup.")?,
        };
        let address = divergent_host::home::address(message["address"].as_str().unwrap_or_default())?;
        let before = self.home_of(&id);
        let mut home = before.clone();
        home.retain(|one| *one != address);
        if message["type"] == "open" {
            if home.len() >= MOST_OPENED {
                return Err(format!("{MOST_OPENED} addresses are open to this space. Close one first."));
            }
            home.push(json!(address));
        } else if home.len() == before.len() {
            return Err(format!("{address} isn't open."));
        }
        self.store.person(&id).ok_or("There is no such space. divergent-server status lists them.")?["home"] = json!(home);
        if let Err(error) = self.store.save() {
            if let Some(person) = self.store.person(&id) {
                person["home"] = json!(before);
            }
            return Err(error);
        }
        self.tell_reach_of(&id);
        Ok(())
    }

    /// The port webhooks arrive at, once the administrator chose one.
    fn hook_port(&self) -> Option<u16> {
        self.store.server["webhooks"]["port"].as_u64().and_then(|port| port.try_into().ok())
    }

    fn listen_for_hooks(&mut self) {
        // The old one first: it may be the same port.
        self.hooks = None;
        let Some(port) = self.hook_port() else { return };
        let events = self.events.clone();
        let listener = webhook::listen(port, move |request| {
            let (sender, answer) = oneshot::channel();
            let _ = events.send(Event::Hook(request, sender));
            answer
        });
        if let Err(error) = &listener {
            log::error!("webhooks: {error}");
        }
        self.hooks = Some(listener);
    }

    /// Makes webhooks available to everybody's spaces at a port of this machine, or with null to nobody.
    fn choose_hooks(&mut self, port: &Value) -> Result<(), String> {
        if self.store.administrator().is_none() {
            return Err("Set the server up first: divergent-server setup.".into());
        }
        if !port.is_null() && !port.as_u64().is_some_and(|port| (1024..=65535).contains(&port)) {
            return Err("Choose a port from 1024 to 65535.".into());
        }
        if *port == json!(self.hook_port()) && !matches!(self.hooks, Some(Err(_))) {
            return Ok(());
        }
        let before = self.store.server["webhooks"].clone();
        self.store.server["webhooks"] = json!({ "port": port });
        self.listen_for_hooks();
        let refused = match &self.hooks {
            Some(Err(error)) => Err(error.clone()),
            _ => self.store.save(),
        };
        if refused.is_err() {
            self.store.server["webhooks"] = before;
            self.listen_for_hooks();
            return refused;
        }
        for id in self.store.spaces() {
            self.tell(&id, &json!({ "type": "webhooks", "webhooks": self.hook_port() }));
        }
        self.tell_reach();
        Ok(())
    }

    /// Serves the administrator's page, if there is to be one.
    fn serve_page(&mut self) {
        // First, or its port is still taken.
        self.web = None;
        let port = self.store.server["web"]["port"].as_u64().and_then(|port| port.try_into().ok());
        self.web = port.map(|port| web::listen(port, self.store.secrets["web"].clone(), &self.socket).inspect_err(|error| log::error!("the administrator's page isn't there: {error}")));
    }

    /// Turns the page on with a new password, which ends every session, or off.
    fn choose_page(&mut self, page: Option<(u16, Value)>) -> Result<(), String> {
        if self.store.administrator().is_none() {
            return Err("Set the server up first: divergent-server setup.".into());
        }
        let before = (self.store.server.clone(), self.store.secrets.clone());
        let (port, password) = page.map_or((Value::Null, Value::Null), |(port, password)| (json!({ "port": port }), password));
        (self.store.server["web"], self.store.secrets["web"]) = (port, password);
        self.serve_page();
        let done = match &self.web {
            Some(Err(error)) => Err(error.clone()),
            _ => self.store.save(),
        };
        if done.is_err() {
            (self.store.server, self.store.secrets) = before;
            self.serve_page();
        }
        self.tell_reach();
        done
    }

    /// Hands a webhook to the space its address names. Whether it is good, only that space can say.
    fn hook(&mut self, request: webhook::Request, answer: oneshot::Sender<webhook::Answer>) {
        let id = request.space.clone();
        if !self.store.spaces().contains(&id) {
            return drop(answer.send(webhook::refusal(404, "no such address")));
        }
        self.hooked.retain(|_, (_, waiting)| !waiting.is_closed());
        self.hook_count += 1;
        if self.tell(&id, &json!({ "type": "webhook", "number": self.hook_count, "request": request })) {
            self.hooked.insert(self.hook_count, (id, answer));
        } else {
            let _ = answer.send(webhook::refusal(503, "that space isn't running; send it again later"));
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
                // One that waits for its backup is empty, and somebody's all the same.
                let joined = message["joined"] != false || self.store.person(id).is_some_and(|person| !person["restore"].is_null());
                self.spaces.entry(id.into()).or_default().health = json!({ "unlocked": message["unlocked"] == true, "joined": joined, "devices": known("devices"), "connected": known("connected") });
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
            Some("webhook-answer") => {
                // Only the space that was asked.
                let number = message["number"].as_u64().unwrap_or_default();
                if self.hooked.get(&number).is_some_and(|(asked, _)| asked == id)
                    && let Some((_, answer)) = self.hooked.remove(&number)
                {
                    let status = message["status"].as_u64().and_then(|status| status.try_into().ok()).unwrap_or(503);
                    let _ = answer.send((status, message["body"].clone()));
                }
            }
            // Sealed for one of its devices: only the relay's token is the manager's part.
            Some("push" | "push-end") => self.relay.push(&message),
            // Whatever becomes of the code for a new one.
            Some("devices-removed") => self.record("reset", id),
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
            Some("restored") => {
                self.not_restored.remove(id);
                if let Some(person) = self.store.person(id).and_then(Value::as_object_mut) {
                    person.remove("restore");
                }
                let _ = self.store.save().inspect_err(|error| log::error!("{error}"));
                log::info!("space {id} has its backup");
                // Whether it had it before, or starts over now and asks again.
                self.tell(id, &self.tunnel_of(id));
            }
            Some("erased") => self.erased(id),
            Some("erase-failed") => drop(self.not_erased.insert(id.into(), "Some of its files couldn't be deleted.".into())),
            Some("restore-failed") => drop(self.not_restored.insert(id.into(), "its backup is damaged".into())),
            // For somebody who left meanwhile.
            Some("pair-code" | "pair-joined" | "pair-ended") => {}
            other => log::warn!("space {id} said something that isn't for the manager: {}", other.map_or(0, str::len)),
        }
    }

    /// Has the relay admit what the spaces named last. Resolves the version these keys have.
    fn admit(&self) -> u64 {
        let named = self.store.server["people"].as_array().into_iter().flatten().filter(|person| people::is_active(person)).filter_map(|person| person["keys"].as_array());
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

    // ---- backups ----------------------------------------------------------------------------------------------------

    /// Where the backups are for this process.
    fn backup_folder(&self) -> Option<PathBuf> {
        let folder = self.store.server["backup"]["folder"].as_str()?;
        Some(self.backups.clone().unwrap_or_else(|| folder.into()))
    }

    /// The folder for backups, and the public half of the server recovery code, if the administrator named one now.
    fn choose_backups(&mut self, message: &Value) -> Result<(), String> {
        if self.store.administrator().is_none() {
            return Err("Set the server up first: divergent-server setup.".into());
        }
        let mut chosen = self.store.server["backup"].clone();
        if let Some(code) = message["code"].as_str() {
            backup::seal_server(&Value::Null, &Value::Null, code)?;
            chosen["code"] = json!(code);
        }
        if let Some(folder) = message["folder"].as_str() {
            if !Path::new(folder).is_absolute() {
                return Err("Name the backup folder by its full path.".into());
            }
            backup::claim(self.backups.as_deref().unwrap_or(Path::new(folder)), self.store.server["id"].as_str().unwrap_or_default())?;
            chosen["folder"] = json!(folder);
        }
        if chosen["folder"].is_null() {
            return Err("Choose a folder first: divergent-server backup --folder <folder>.".into());
        }
        if chosen["code"].is_null() {
            return Err("The server has no recovery code yet.".into());
        }
        if chosen != self.store.server["backup"] {
            let before = std::mem::replace(&mut self.store.server["backup"], chosen);
            if let Err(error) = self.store.save() {
                self.store.server["backup"] = before;
                return Err(error);
            }
        }
        Ok(())
    }

    /// Whether every space is there, or had its time to come.
    fn is_gathered(&self) -> bool {
        self.started.elapsed() > GATHER || self.store.running().iter().all(|id| self.spaces.get(id).is_some_and(|space| space.connection.is_some()))
    }

    fn back_up_for(&mut self, asked: &Arc<Connection>) -> Result<(), String> {
        if !self.is_gathered() {
            self.asked_early.push(asked.clone());
            return Ok(());
        }
        if self.backing_up.is_none() {
            self.back_up(|_| true)?;
        }
        // Those that began a moment ago do for somebody who asks now.
        self.backing_up.get_or_insert_default().push(asked.clone());
        Ok(())
    }

    fn back_up_if_due(&mut self) {
        let chosen = &self.store.server["backup"];
        if self.backing_up.is_some() || chosen["folder"].is_null() || chosen["code"].is_null() || self.tried.is_some_and(|tried| tried.elapsed() < backup::AGAIN) {
            return;
        }
        let night = backup::night(crate::now());
        // After a clock that was wrong, too.
        let due = |last: &Value| last["night"] != night;
        let people = self.store.server["people"].as_array().into_iter().flatten();
        if due(chosen) || people.filter(|person| person["restore"].is_null() && people::is_active(person)).any(|person| due(&person["backup"])) {
            self.tried = Some(Instant::now());
            let _ = self.back_up(due).inspect_err(|error| log::error!("nothing is backed up: {error}"));
        }
    }

    fn back_up(&mut self, due: impl Fn(&Value) -> bool) -> Result<(), String> {
        let folder = self.backup_folder().ok_or("No folder is chosen.")?;
        let chosen = &self.store.server["backup"];
        let server = due(chosen).then(|| backup::seal_server(&self.store.server, &self.store.secrets, chosen["code"].as_str().unwrap_or_default()));
        let server = server.transpose()?;
        // One that waits for its own backup has nothing to copy, and would replace what it waits for. One that doesn't run
        // changes nothing, and keeps the backups it has.
        let people = self.store.server["people"].as_array().into_iter().flatten().filter(|person| person["restore"].is_null() && people::is_active(person) && due(&person["backup"]));
        let spaces = people.filter_map(|person| person["id"].as_str()).map(|id| (id.to_owned(), self.spaces.get(id).and_then(|space| space.connection.clone()))).collect();
        self.backing_up = Some(Vec::new());
        let server_id = self.store.server["id"].as_str().unwrap_or_default().to_owned();
        backup::Job { folder, server_id, server, spaces, aged: self.aged(), transfers: self.transfers.clone() }.start(crate::now(), self.events.clone());
        Ok(())
    }

    fn backed_up(&mut self, space: Option<&str>, result: Result<(), String>) {
        let what = space.map_or("the server's part".to_owned(), |id| format!("space {id}"));
        let at = match space {
            Some(id) => self.store.person(id).map(|person| &mut person["backup"]),
            None => Some(&mut self.store.server["backup"]),
        };
        let Some(at) = at else { return };
        match result {
            Ok(()) => {
                log::info!("{what} is backed up");
                at["night"] = json!(backup::night(crate::now()));
                at["at"] = json!(crate::now());
                at["error"] = Value::Null;
            }
            Err(error) => {
                log::warn!("{what} isn't backed up: {error}");
                at["error"] = json!(error);
            }
        }
    }

    /// Becomes the server of a backup, whose own part the administrator opened. The spaces get theirs as they come.
    fn restore(&mut self, mut message: Value) -> Result<(), String> {
        if self.store.administrator().is_some() {
            return Err("This server is set up already. A backup is restored on a new one.".into());
        }
        let (mut server, secrets) = (message["opened"]["server"].take(), message["opened"]["secrets"].take());
        let id = server["id"].as_str().filter(|_| server["layout"] == self.store.server["layout"] && secrets["tunnels"].is_object()).ok_or("This backup is from another version of divergent-server.")?;
        let folder = message["folder"].as_str().ok_or("Name the folder with the backups.")?;
        backup::claim(self.backups.as_deref().unwrap_or(Path::new(folder)), id)?;
        // Always more than any before, also when the same backup is restored twice.
        server["generation"] = json!((crate::now() / 1000).max(server["generation"].as_u64().unwrap_or(0) + 1));
        server["backup"] = json!({ "folder": folder, "code": server["backup"]["code"] });
        for person in server["people"].as_array_mut().into_iter().flatten() {
            person["restore"] = json!({ "until": message["until"] });
            person["backup"] = Value::Null;
        }
        let before = (std::mem::replace(&mut self.store.server, server), std::mem::replace(&mut self.store.secrets, secrets));
        if let Err(error) = self.store.save() {
            (self.store.server, self.store.secrets) = before;
            return Err(error);
        }
        self.use_relay();
        self.serve_page();
        // The relay may be new too.
        self.admit();
        for id in self.store.running() {
            self.start(&id);
        }
        Ok(())
    }

    fn status(&self) -> Value {
        let people = self.store.server["people"].as_array().into_iter().flatten();
        let spaces: Vec<Value> = people
            .map(|person| {
                let space = person["id"].as_str().and_then(|id| self.spaces.get(id));
                let mut said = json!({ "name": person["name"], "id": person["id"], "running": space.is_some_and(|space| space.connection.is_some()), "health": space.map(|space| &space.health), "home": person["home"], "backup": person["backup"], "restoring": people::is_active(person) && !person["restore"].is_null(), "notRestored": person["id"].as_str().and_then(|id| self.not_restored.get(id)), "notErased": person["id"].as_str().and_then(|id| self.not_erased.get(id)) });
                if let (Some(said), Value::Object(more)) = (said.as_object_mut(), people::describe(person)) {
                    said.extend(more);
                }
                said
            })
            .collect();
        let relay = match &self.relayed {
            None => json!(null),
            Some(Ok(())) => json!("ok"),
            Some(Err(error)) => json!(error),
        };
        json!({ "type": "status", "version": env!("CARGO_PKG_VERSION"), "name": self.store.server["name"], "relay": { "url": self.store.server["relay"]["url"], "state": relay }, "service": self.service, "backup": self.store.server["backup"], "webhooks": { "port": self.hook_port(), "error": self.hooks.as_ref().and_then(|hooks| hooks.as_ref().err()) }, "web": { "port": self.store.server["web"]["port"], "error": self.web.as_ref().and_then(|web| web.as_ref().err()) }, "log": self.store.server["log"], "connections": self.store.server["connections"], "spaces": spaces })
    }
}

// ---- the command ----------------------------------------------------------------------------------------------------

/// `setup`, `status`, `pair`, `reset`, `open`, `close`, `webhooks`, `web`, `backup` and `restore`: asks the running manager.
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
        [what @ ("open" | "close"), address, rest @ ..] => {
            let space = match rest {
                [] => None,
                ["--space", space] => Some(*space),
                _ => return Err(crate::USAGE.into()),
            };
            print_status(&next(&mut ask(json!({ "type": what, "address": address, "space": space }))?)?);
            Ok(())
        }
        ["webhooks", rest @ ..] => {
            let port = match rest {
                ["--port", port] => Some(port.parse::<u16>().map_err(|_| "Choose a port from 1024 to 65535.")?),
                ["--off"] => None,
                _ => return Err(crate::USAGE.into()),
            };
            print_status(&next(&mut ask(json!({ "type": "webhooks", "port": port }))?)?);
            Ok(())
        }
        ["web", "--off"] => {
            next(&mut ask(json!({ "type": "web", "port": null }))?)?;
            println!("The administrator's page is off.");
            Ok(())
        }
        ["web", "--port", port] => {
            let port = port.parse::<u16>().ok().filter(|port| *port >= 1024).ok_or("Choose a port from 1024 to 65535.")?;
            let password = new_password()?;
            next(&mut ask(json!({ "type": "web", "port": port, "password": password.as_str() }))?)?;
            println!("The administrator's page is at http://127.0.0.1:{port}, for this machine only.\nTo open it on other devices, put something that serves HTTPS in front, such as: tailscale serve --bg --https={port} http://127.0.0.1:{port}");
            Ok(())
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
        ["backup", rest @ ..] => {
            let (folder, new_code) = match rest {
                [] => (None, false),
                ["--folder", folder] => (Some(*folder), false),
                ["--new-code"] => (None, true),
                _ => return Err(crate::USAGE.into()),
            };
            let status = next(&mut ask(json!({ "type": "status" }))?)?;
            if status["name"].is_null() {
                return Err("Set the server up first: divergent-server setup.".into());
            }
            let folder = folder.map(|folder| use_folder(folder, true)).transpose()?;
            let code = if new_code || folder.is_some() && status["backup"]["code"].is_null() { Some(show_new_code()?) } else { None };
            if let (Some(folder), true) = (&folder, status["service"] == true) {
                give_to_service(folder, &|| ask(json!({ "type": "status" })).is_ok())?;
            }
            println!("Backing up…");
            let done = next(&mut ask(json!({ "type": "backup", "folder": folder, "code": code }))?)?;
            print_backups(&done);
            let failed = |of: &Value| !of["error"].is_null();
            if failed(&done["backup"]) || done["spaces"].as_array().into_iter().flatten().any(|space| failed(&space["backup"])) { Err("Not everything is backed up. It is tried again within the hour.".into()) } else { Ok(()) }
        }
        ["restore", "--folder", folder, rest @ ..] => {
            let until = match rest {
                [] => None,
                ["--until", date] => Some(*date),
                _ => return Err(crate::USAGE.into()),
            };
            let status = next(&mut ask(json!({ "type": "status" }))?)?;
            if !status["name"].is_null() {
                return Err("This server is set up already. A backup is restored on a new one.".into());
            }
            let folder = use_folder(folder, false)?;
            eprintln!("The old server must never run again: turn it off for good first.\nThe server recovery code:");
            let mut typed = Zeroizing::new(String::new());
            std::io::stdin().read_line(&mut typed).map_err(|e| e.to_string())?;
            let opened = backup::open_server(Path::new(&folder), &RecoveryCode::parse(&typed, Whose::Server)?, until)?;
            if status["service"] == true {
                give_to_service(&folder, &|| ask(json!({ "type": "status" })).is_ok())?;
            }
            next(&mut ask(json!({ "type": "restore", "opened": opened, "folder": folder, "until": until }))?)?;
            println!("The server is back. Restoring its spaces…");
            let mut there = Instant::now();
            loop {
                let status = next(&mut ask(json!({ "type": "status" }))?)?;
                let spaces = || status["spaces"].as_array().into_iter().flatten();
                if spaces().all(|space| space["restoring"] == false || !space["notRestored"].is_null()) {
                    print_status(&status);
                    let missing = spaces().filter(|space| !space["notRestored"].is_null()).count();
                    return if missing == 0 { Ok(()) } else { Err(format!("{missing} of the spaces aren't restored.")) };
                }
                // A large one takes its time. One that isn't even running won't come.
                if spaces().all(|space| space["restoring"] == false || space["running"] == true) {
                    there = Instant::now();
                } else if there.elapsed() > Duration::from_secs(60) {
                    print_status(&status);
                    return Err("Some spaces don't start. They get their backup once they do.".into());
                }
                std::thread::sleep(Duration::from_millis(500));
            }
        }
        _ => Err(crate::USAGE.into()),
    }
}

/// A password as it is typed, twice, without showing it.
fn new_password() -> Result<Zeroizing<String>, String> {
    let read = |what: &str| -> Result<Zeroizing<String>, String> {
        eprintln!("{what}");
        let mut typed = Zeroizing::new(String::with_capacity(512));
        // SAFETY: `now` is filled in by `tcgetattr` before it is used, and the descriptor is this process's input.
        let shown = unsafe {
            let mut now: libc::termios = std::mem::zeroed();
            (libc::tcgetattr(0, &mut now) == 0).then(|| {
                let mut hidden = now;
                hidden.c_lflag &= !libc::ECHO;
                libc::tcsetattr(0, libc::TCSAFLUSH, &hidden);
                now
            })
        };
        let done = std::io::stdin().read_line(&mut typed);
        if let Some(shown) = shown {
            // SAFETY: what `tcgetattr` gave.
            unsafe { libc::tcsetattr(0, libc::TCSAFLUSH, &shown) };
        }
        done.map_err(|e| e.to_string())?;
        Ok(Zeroizing::new(typed.trim_end_matches(['\r', '\n']).to_owned()))
    };
    let password = read("A password for the administrator's page, at least 12 characters:")?;
    if *read("Again:")? != *password {
        return Err("Those aren't the same. Nothing was changed.".into());
    }
    Ok(password)
}

/// The backup folder by its full path. A new one is made; one with anything else in it is refused.
fn use_folder(folder: &str, make: bool) -> Result<String, String> {
    let folder = Path::new(folder);
    let failed = |e: std::io::Error| format!("{} can't be used: {e}", folder.display());
    if make && !folder.exists() {
        // Only the last part: a missing disk shouldn't become a folder.
        std::fs::create_dir(folder).map_err(failed)?;
    }
    let folder = folder.canonicalize().map_err(failed)?;
    backup::owner(&folder)?;
    folder.into_os_string().into_string().map_err(|_| "That folder's name can't be used.".into())
}

/// Shows a new server recovery code and makes sure that it was written down. Resolves its public half: nobody but the
/// administrator has the code.
fn show_new_code() -> Result<String, String> {
    let code = RecoveryCode::new(Whose::Server).ok_or("A code can't be made.")?;
    let text = code.text();
    println!("The server recovery code:\n\n    {}\n\nWrite it down and keep it away from this machine. With it and a backup, the server can be restored elsewhere. It isn't kept anywhere and never shown again. Backups made under an earlier code open with that one.", text.as_str());
    let last = text.rsplit('-').next().unwrap_or_default();
    eprintln!("Type its last four characters to go on:");
    let mut typed = String::new();
    std::io::stdin().read_line(&mut typed).map_err(|e| e.to_string())?;
    if typed.trim().eq_ignore_ascii_case(last) { Ok(code.sealed_to()) } else { Err("That isn't its end. Nothing was changed, and this code is worth nothing: begin again.".into()) }
}

/// The unit's settings for the folder.
fn drop_in(folder: &str) -> Result<String, String> {
    // What is left out means something in a unit's file.
    if folder == "/" || !folder.chars().all(|c| c.is_alphanumeric() || " /._-".contains(c)) {
        return Err("The backup folder's path can only have letters, digits, spaces, dots, dashes and underscores.".into());
    }
    Ok(format!(
        "# Written by \"divergent-server backup --folder\".\n[Unit]\nWantsMountsFor=\"{folder}\"\n\n[Service]\n# The manager's account can be another number after a restart.\nExecStartPre=-+/usr/bin/chown -R -h -P divergent-manager \"{folder}\"\nBindPaths=-\"{folder}\":{BOUND}\n"
    ))
}

/// Lets the manager's unit into the folder, and into no other, and starts it again. The spaces go on.
fn give_to_service(folder: &str, answers: &dyn Fn() -> bool) -> Result<(), String> {
    let text = drop_in(folder)?;
    let file = Path::new(DROP_IN);
    std::fs::create_dir_all(file.parent().expect("a folder")).and_then(|()| std::fs::write(file, text)).map_err(|e| format!("{DROP_IN} can't be written: {e}. Use sudo."))?;
    for arguments in [["daemon-reload"].as_slice(), &["restart", "divergent-manager"]] {
        let done = std::process::Command::new("systemctl").args(arguments).output().map_err(|e| format!("systemctl didn't run: {e}"))?;
        if !done.status.success() {
            return Err(String::from_utf8_lossy(&done.stderr).trim().to_owned());
        }
    }
    for _ in 0..100 {
        if answers() {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    Err("The manager didn't start again. See journalctl -u divergent-manager.".into())
}

fn print_backups(status: &Value) {
    let line = |what: &str, of: &Value| {
        let last = of["at"].as_u64().map_or("never".to_owned(), |at| {
            let (date, hour, _) = divergent_host::backup::local_at(at);
            format!("{date} at {hour:02}:{:02}", at / 60_000 % 60)
        });
        println!("  {what}: {last}{}", of["error"].as_str().map_or(String::new(), |error| format!(". The latest failed: {error}")));
    };
    let Some(folder) = status["backup"]["folder"].as_str() else { return println!("Backups: off. Choose a folder: divergent-server backup --folder <folder>") };
    println!("Backups in {folder}, every night after 03:00:");
    line("Server", &status["backup"]);
    for space in status["spaces"].as_array().into_iter().flatten() {
        line(space["name"].as_str().unwrap_or("–"), &space["backup"]);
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
            _ if space["state"] != "active" => space["state"].as_str().unwrap_or("–"),
            (false, _) => "not running",
            (true, Value::Bool(true)) => "unlocked",
            _ => "locked",
        };
        println!("{} ({}): {state}, {} devices, {} connected", text(&space["name"]), text(&space["id"]), health["devices"].as_u64().unwrap_or(0), health["connected"].as_u64().unwrap_or(0));
        let home: Vec<&str> = space["home"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
        if !home.is_empty() {
            println!("  Open at home: {}", home.join(", "));
        }
        if space["restoring"] == true {
            println!("  {}", space["notRestored"].as_str().map_or("Its backup is being restored.".to_owned(), |why| format!("It isn't restored: {why}.")));
        }
    }
    match (status["web"]["port"].as_u64(), status["web"]["error"].as_str()) {
        (_, Some(error)) => println!("Administrator's page: {error}"),
        (Some(port), None) => println!("Administrator's page: http://127.0.0.1:{port}"),
        (None, None) => {}
    }
    match (&status["webhooks"]["port"], status["webhooks"]["error"].as_str()) {
        (Value::Null, _) => {}
        (port, None) => println!("Webhooks: http://127.0.0.1:{port}/hooks/<space>/<source>"),
        (_, Some(error)) => println!("Webhooks: {error}"),
    }
    print_backups(status);
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_folders_name_adds_nothing_to_the_unit() {
        let text = super::drop_in("/mnt/Große Platte/divergent-1").unwrap();
        assert!(text.contains("BindPaths=-\"/mnt/Große Platte/divergent-1\":/run/divergent/backups\n"));
        for bad in ["/", "/a\nExecStartPre=+/bin/sh", "/a:b", "/a\"b", "/a%h", "/a$b", "/a\\b", "/a;b"] {
            assert!(super::drop_in(bad).is_err(), "{bad}");
        }
    }
}
