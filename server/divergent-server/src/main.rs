//! `divergent-server`: one space without an app (docs/architecture/server.md "What runs"). It opens the space in the
//! folder it is given and speaks the client protocol, one JSON message per line, with the devices that come through its
//! tunnel and on its own input and output.
//!
//! - `divergent-server --data <folder> [--tunnel <file>]` runs until it is stopped. Nothing has to be closed first: the store survives
//!   being killed. The space is locked until `unlock` brings its key, unless a keeper (`divergent-keeper`) started this
//!   process and still has it. The first key a new space gets is the one it is sealed under.
//! - `divergent-server --data <folder> --manager <socket> --id <id>` is a space of a server: the manager gives it its
//!   tunnel, and it says nothing of what is in it, neither on its output nor in what it logs.
//! - `divergent-server manage` is the manager ([`manage`]); `setup`, `status`, `pair`, `reset`, `open`, `close`,
//!   `backup` and `restore` ask it.
//! - `divergent-server backup --data <folder> --to <file>` and `restore --data <folder> --from <file>` copy a space that
//!   isn't running. Neither needs the key.
//! - `divergent-server tunnel new --region <file> --to <file>` makes what `--tunnel` takes, `tunnel first` names the device
//!   to begin the list of devices, with the entry it signed, and `tunnel address` says what a device dials.

#[cfg_attr(not(feature = "tunnel"), allow(dead_code))]
mod devices;
mod handover;
mod keeper;
mod lend;
#[cfg(feature = "tunnel")]
mod link;
mod lines;
mod notices;
#[cfg(feature = "tunnel")]
mod manage;
#[cfg(feature = "tunnel")]
mod pairing;
mod roster;
mod secret;
#[cfg(feature = "tunnel")]
mod tunnel;

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::sync_channel;
use std::time::{Duration, Instant};

use base64::Engine;
use devices::{Clients, From, Gate, Session};
use divergent_roster::versions;
use divergent_host::sealed::{self, SealedKeys, Space};
use divergent_host::{Bundle, Host, HostConfig, secrets, webhook};
use divergent_key::Key;
use handover::Handover;
use keeper::Keeper;
use roster::Members;
use serde_json::{Value, json};
use zeroize::Zeroizing;

/// Marks a folder as this program's.
const MARK: &str = "divergent-server.json";
/// 1 was a space without encryption, which only development had.
const LAYOUT: u64 = 2;
/// There while a restored space wasn't opened yet.
const RESTORED: &str = "restored";
pub const USAGE: &str = "Usage: divergent-server setup --relay <address> --name <the server's name> [--socket <file>]
       divergent-server status|pair [--socket <file>]
       divergent-server reset <space> [--socket <file>]
       divergent-server open|close <address:port> [--space <space>] [--socket <file>]
       divergent-server webhooks --port <port>|--off [--socket <file>]
       divergent-server web --port <port>|--off [--socket <file>]
       divergent-server backup [--folder <folder> | --new-code] [--socket <file>]
       divergent-server restore --folder <folder> [--until <date>] [--socket <file>]
       divergent-server manage --data <folder> --launcher systemd|systemd-user|direct [--key <file>] [--socket <file>] [--unit <name>] [--backups <folder>]
       divergent-server --data <folder> --manager <socket> --id <id>
       divergent-server --data <folder> [--tunnel <file>]
       divergent-server backup --data <folder> --to <file>
       divergent-server restore --data <folder> --from <file>
       divergent-server tunnel new --region <file> --to <file>
       divergent-server tunnel first --tunnel <file> --entry <file>
       divergent-server tunnel address --tunnel <file>";

struct Stderr;

/// Whether what the agent logs is withheld: it can name what a person has, and the journal belongs to others.
static WITHHOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl log::Log for Stderr {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Info
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            let agents = ["divergent_host", "divergent_host::codemode", "divergent_host::webhook"].contains(&record.target());
            if agents && WITHHOLD.load(std::sync::atomic::Ordering::Relaxed) {
                if record.level() <= log::Level::Warn {
                    eprintln!("{} the agent reported a problem", record.level());
                }
                return;
            }
            eprintln!("{} {}", record.level(), record.args());
        }
    }

    fn flush(&self) {}
}

fn main() {
    // Before anything else: nothing of what this process will hold may be read from outside it.
    if let Err(error) = divergent_key::harden() {
        stop(&format!("This process can't be protected: {error}"));
    }
    let _ = log::set_logger(&Stderr).map(|()| log::set_max_level(log::LevelFilter::Info));
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    match arguments.as_slice() {
        ["--data", data] => run(Path::new(data), Reach::Local),
        #[cfg(feature = "tunnel")]
        ["--data", data, "--tunnel", file] => run(Path::new(data), Reach::Tunnel(Path::new(file))),
        #[cfg(feature = "tunnel")]
        ["--data", data, "--manager", socket, "--id", id] => run(Path::new(data), Reach::Manager(Path::new(socket), id)),
        #[cfg(feature = "tunnel")]
        ["manage", rest @ ..] => {
            let given = |name: &str| rest.chunks(2).find(|pair| pair.len() == 2 && pair[0] == name).map(|pair| pair[1]);
            let known = rest.len() % 2 == 0 && rest.chunks(2).all(|pair| ["--data", "--launcher", "--key", "--socket", "--unit", "--backups"].contains(&pair[0]));
            let (true, Some(data), Some(launcher)) = (known, given("--data"), given("--launcher")) else { stop(USAGE) };
            let options = manage::Options { data: Path::new(data), key: given("--key").map(Path::new), socket: Path::new(given("--socket").unwrap_or(manage::SOCKET)), launcher, unit: given("--unit").unwrap_or("divergent-space"), backups: given("--backups").map(Path::new) };
            if let Err(error) = manage::run(&options) {
                stop(&error);
            }
        }
        #[cfg(feature = "tunnel")]
        ["tunnel", rest @ ..] => tunnel_command(rest),
        ["backup", "--data", data, "--to", file] => {
            let _mark = claim(Path::new(data)).unwrap_or_else(|error| stop(&error));
            match sealed::archive_locked(&folder(data), Path::new(file)) {
                Ok(size) => println!("{size} bytes, still encrypted, in {file}"),
                Err(error) => stop(&error),
            }
        }
        ["restore", "--data", data, "--from", file] => {
            let _mark = claim(Path::new(data)).unwrap_or_else(|error| stop(&error));
            if sealed::exists(&folder(data)) {
                stop(&format!("{data} has a space already. Name a new folder."));
            }
            if let Err(error) = put_back(Path::new(data), |dir| sealed::restore_archive(Path::new(file), dir)) {
                stop(&error);
            }
            println!("Restored. The space opens with its own key.");
        }
        // After those of a single space, two of which have the same names.
        #[cfg(feature = "tunnel")]
        ["setup" | "status" | "pair" | "reset" | "open" | "close" | "webhooks" | "web" | "backup" | "restore", ..] => {
            if let Err(error) = manage::command(&arguments) {
                stop(&error);
            }
        }
        _ => stop(USAGE),
    }
}

/// Restores a space into a data folder that has none.
fn put_back(data: &Path, restore: impl FnOnce(&Path) -> Result<(), String>) -> Result<(), String> {
    // First, so that a restored space never opens as if it had always been here.
    let mark = data.join(RESTORED);
    let marked = File::create(&mark).and_then(|mark| mark.sync_all()).map_err(|e| e.to_string());
    marked.and_then(|()| restore(&folder(data))).inspect_err(|_| drop(std::fs::remove_file(&mark)))
}

/// Deletes all a data folder has. The mark goes last: until then the folder is known as this program's, and a deletion that
/// was cut off can be done again.
#[cfg(feature = "tunnel")]
fn erase(data: &Path) -> std::io::Result<()> {
    for entry in std::fs::read_dir(data)? {
        let entry = entry?;
        if entry.file_name() == MARK {
            continue;
        }
        // Never through a link.
        if entry.file_type()?.is_dir() { std::fs::remove_dir_all(entry.path())? } else { std::fs::remove_file(entry.path())? }
    }
    std::fs::remove_file(data.join(MARK))
}

/// Where a data folder has its space.
fn folder(data: impl AsRef<Path>) -> PathBuf {
    data.as_ref().join("space")
}

fn stop(why: &str) -> ! {
    eprintln!("{why}");
    std::process::exit(2)
}

/// Takes the folder for this process. One that holds anything else, such as the app's own data, is refused, and so is
/// one another server has open: a space has one writer.
fn claim(data: &Path) -> Result<File, String> {
    std::fs::DirBuilder::new().recursive(true).mode(0o700).create(data).map_err(|e| format!("{} can't be used: {e}", data.display()))?;
    let mark = data.join(MARK);
    let empty = std::fs::read_dir(data).map_err(|e| format!("{} can't be read: {e}", data.display()))?.next().is_none();
    if !empty && !mark.is_file() {
        return Err(format!("{} holds something else. Name a new or empty folder.", data.display()));
    }
    let mut file = OpenOptions::new().read(true).append(true).create(true).open(&mark).map_err(|e| format!("{} can't be written: {e}", mark.display()))?;
    // A process that started over has the lock of the one it was for a moment more: macOS frees it after the new program
    // began.
    let until = Instant::now() + Duration::from_secs(1);
    while file.try_lock().is_err() {
        if Instant::now() > until {
            return Err(format!("Another divergent-server has {} open.", data.display()));
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    if file.metadata().is_ok_and(|meta| meta.len() == 0) {
        writeln!(file, "{}", json!({ "layout": LAYOUT })).map_err(|e| format!("{} can't be written: {e}", mark.display()))?;
    }
    let layout = std::fs::read(&mark).ok().and_then(|text| serde_json::from_slice::<Value>(&text).ok()).and_then(|mark| mark["layout"].as_u64());
    match layout {
        Some(LAYOUT) => Ok(file),
        Some(1) => Err(format!("{} holds a space from before spaces were encrypted. Name a new folder.", data.display())),
        _ => Err(format!("{} is from another version of divergent-server.", data.display())),
    }
}

#[cfg(feature = "tunnel")]
fn tunnel_command(arguments: &[&str]) {
    use tunnel::Config;
    let done = match arguments {
        ["new", "--region", region, "--to", file] => std::fs::read(region)
            .map_err(|e| format!("{region} can't be read: {e}"))
            .and_then(|text| serde_json::from_slice(&text).map_err(|_| format!("{region} isn't a DERP region.")))
            .and_then(Config::new)
            .and_then(|config| if Path::new(file).exists() { Err(format!("{file} is there already.")) } else { config.write(Path::new(file)) }.map(|()| println!("{}", config.public_key()))),
        ["first", "--tunnel", file, "--entry", entry] => Config::read(Path::new(file)).and_then(|mut config| {
            let text = std::fs::read(entry).map_err(|e| format!("{entry} can't be read: {e}"))?;
            config.begin(serde_json::from_slice(&text).map_err(|_| format!("{entry} isn't a device's entry."))?)?;
            config.write(Path::new(file))
        }),
        ["address", "--tunnel", file] => Config::read(Path::new(file)).map(|config| println!("{}", config.address())),
        _ => stop(USAGE),
    };
    if let Err(error) = done {
        stop(&error);
    }
}

/// What the space reacts to, one at a time.
pub enum Event {
    Line(From, Zeroizing<Vec<u8>>),
    /// A device's connection ended.
    #[cfg_attr(not(feature = "tunnel"), allow(dead_code))]
    Gone(Arc<Session>),
    /// It has been locked for a while since it started.
    StillLocked,
    /// A key was tried with its provider: who sent it, their request, the service, the key, and what the provider said.
    Tried(From, Value, String, Zeroizing<String>, Result<(), String>),
    #[cfg(feature = "tunnel")]
    Pairing(u64, pairing::Step),
    #[cfg(feature = "tunnel")]
    Manager(link::FromManager),
}

/// How clients reach the space, besides this process's own input and output.
enum Reach<'a> {
    Local,
    #[cfg(feature = "tunnel")]
    Tunnel(&'a Path),
    /// Its socket, and the space's ID.
    #[cfg(feature = "tunnel")]
    Manager(&'a Path, &'a str),
    #[cfg(not(feature = "tunnel"))]
    #[allow(dead_code)]
    None(std::marker::PhantomData<&'a ()>),
}

/// Lets the next line of this process's own input be read.
struct Handled<'a>(&'a std::sync::mpsc::SyncSender<()>);

impl Drop for Handled<'_> {
    fn drop(&mut self) {
        let _ = self.0.send(());
    }
}

/// The space's devices and the tunnel they come through, if this server has one. Without it the space runs all the same:
/// it has bots to run.
struct Devices {
    /// Where the space is.
    #[cfg(feature = "tunnel")]
    data: PathBuf,
    members: Arc<Members>,
    clients: Arc<Clients>,
    notices: Arc<notices::Notices>,
    gate: Gate,
    handover: Handover,
    #[cfg(feature = "tunnel")]
    tunnel: Option<tunnel::Tunnel>,
    #[cfg(feature = "tunnel")]
    pairing: Option<pairing::Pairing>,
    /// How many pairings there were.
    #[cfg(feature = "tunnel")]
    pairings: u64,
    #[cfg(feature = "tunnel")]
    manager: Option<Arc<link::Link>>,
    /// The port webhooks arrive at on this machine, where the administrator made them available.
    #[cfg(feature = "tunnel")]
    hooks: Option<u16>,
    /// What the agent hears of the connections that are shared with this space, and how often the manager said something
    /// about what it may reach.
    #[cfg(feature = "tunnel")]
    shared: Value,
    #[cfg(feature = "tunnel")]
    told: u64,
    /// Whether they are on, once that was looked up.
    hooks_on: Option<bool>,
    /// What the manager heard last of how the space is.
    #[cfg(feature = "tunnel")]
    health: Value,
    #[cfg(feature = "tunnel")]
    backing_up: Option<BackingUp>,
}

/// A copy of the space on its way to the manager.
#[cfg(feature = "tunnel")]
struct BackingUp {
    stop: Arc<std::sync::atomic::AtomicBool>,
    thread: std::thread::JoinHandle<()>,
}

impl Devices {
    #[cfg(feature = "tunnel")]
    fn new(data: &Path, reach: &Reach, clients: &Arc<Clients>, events: &std::sync::mpsc::SyncSender<Event>) -> Devices {
        let config = match reach {
            Reach::Tunnel(file) => tunnel::Config::read(file).inspect_err(|error| log::error!("no device can connect, because the tunnel didn't open: {error}")).ok(),
            _ => None,
        };
        let manager = match reach {
            Reach::Manager(socket, id) => Some(link::Link::start(socket.to_path_buf(), (*id).into(), events.clone())),
            _ => None,
        };
        let members = Arc::new(Members::open(data, config.as_ref().and_then(tunnel::Config::first)));
        let tunnel = config.map(|config| tunnel::Tunnel::new(config, members.clone(), clients.clone(), events.clone()));
        let (to_manager, to_local) = (manager.clone(), clients.clone());
        let notices = notices::Notices::open(data, members.clone(), clients.clone(), move |message| match &to_manager {
            Some(manager) => manager.say(message),
            None => to_local.answer(&From::Local, message),
        });
        let devices = Devices { data: data.into(), members, clients: clients.clone(), notices, gate: Gate::default(), handover: Handover::open(data), tunnel, pairing: None, pairings: 0, manager, hooks: None, shared: Value::Null, told: 0, hooks_on: None, health: Value::Null, backing_up: None };
        devices.let_in();
        devices
    }

    #[cfg(not(feature = "tunnel"))]
    fn new(data: &Path, _: &Reach, clients: &Arc<Clients>, _: &std::sync::mpsc::SyncSender<Event>) -> Devices {
        let (members, to_local) = (Arc::new(Members::open(data, None)), clients.clone());
        let notices = notices::Notices::open(data, members.clone(), clients.clone(), move |message| to_local.answer(&From::Local, message));
        Devices { members, clients: clients.clone(), notices, gate: Gate::default(), handover: Handover::open(data), hooks_on: None }
    }

    fn let_in(&self) {
        #[cfg(feature = "tunnel")]
        if let Some(Err(error)) = self.tunnel.as_ref().map(tunnel::Tunnel::update) {
            log::error!("the tunnel doesn't let in every device: {error}");
        }
        self.say_relay_keys();
    }

    /// Tells whoever runs this process which keys the relay has to admit now.
    fn say_relay_keys(&self) {
        self.notices.sync();
        #[cfg(feature = "tunnel")]
        if let Some(tunnel) = &self.tunnel {
            let mut keys = tunnel.relay_keys();
            keys.extend(self.pairing.iter().flat_map(|pairing| pairing.keys().iter().cloned()));
            let message = json!({ "type": "relay-keys", "keys": keys });
            match &self.manager {
                Some(manager) => manager.say(&message),
                None => self.clients.answer(&From::Local, &message),
            }
        }
    }

    /// Tells the manager how the space is, if that changed.
    fn say_health(&mut self, unlocked: bool) {
        #[cfg(feature = "tunnel")]
        if let Some(manager) = &self.manager {
            // Whether anybody ever used it, which the number of devices doesn't say: a reset removes them all.
            let joined = !self.members.now().entries().is_empty() || sealed::exists(&folder(&self.data));
            let health = json!({ "type": "health", "unlocked": unlocked, "joined": joined, "devices": self.members.now().devices().len(), "connected": self.clients.count() });
            if health != self.health {
                manager.say(&health);
                self.health = health;
            }
        }
        #[cfg(not(feature = "tunnel"))]
        let _ = unlocked;
    }

    /// Sends the manager a copy of the space (docs/architecture/server.md "Backups"), still encrypted, while the space goes
    /// on. A locked one is copied as it is.
    #[cfg(feature = "tunnel")]
    fn back_up(&mut self, space: Option<&Arc<Space>>) {
        self.stop_backup();
        let Some(manager) = self.manager.clone() else { return };
        let (space, dir, stop) = (space.cloned(), folder(&self.data), Arc::new(std::sync::atomic::AtomicBool::new(false)));
        let stopped = stop.clone();
        let thread = std::thread::spawn(move || {
            let sent = manage::backup::connect(&manager.socket, &manager.id, "archive").map_err(|e| e.to_string()).and_then(|mut to| match &space {
                Some(space) => space.archive_to(&mut to, &stopped),
                None => sealed::archive_locked_to(&dir, &mut to, &stopped),
            });
            // Why, it may not say: a path names what somebody has. Cut off, the copy isn't kept.
            match sent {
                Ok(size) => log::info!("a copy of the space went to the backups, {size} bytes"),
                Err(_) if stopped.load(std::sync::atomic::Ordering::Relaxed) => log::info!("the copy for the backups was interrupted"),
                Err(_) => log::error!("the space couldn't be copied for the backups"),
            }
        });
        self.backing_up = Some(BackingUp { stop, thread });
    }

    /// Before the space is opened, or gets another key: neither may happen under a copy.
    fn stop_backup(&mut self) {
        #[cfg(feature = "tunnel")]
        if let Some(running) = self.backing_up.take() {
            running.stop.store(true, std::sync::atomic::Ordering::Relaxed);
            let _ = running.thread.join();
        }
    }

    /// An empty space gets what a backup had of it. Resolves whether this process has to start over with that.
    #[cfg(feature = "tunnel")]
    fn restore(&self) -> bool {
        let Some(manager) = &self.manager else { return false };
        // The space's folder comes last: a list of devices alone is a restore that was cut off, and is done again.
        if sealed::exists(&folder(&self.data)) {
            // It has it, and the manager didn't hear so.
            manager.say(&json!({ "type": "restored" }));
            return false;
        }
        let fetched = manage::backup::connect(&manager.socket, &manager.id, "fetch-archive").map_err(|e| e.to_string());
        match fetched.and_then(|mut from| put_back(&self.data, |dir| sealed::restore_from(&mut from, dir))) {
            Ok(()) => {
                manager.say(&json!({ "type": "restored" }));
                true
            }
            Err(error) => {
                log::error!("{error}");
                manager.say(&json!({ "type": "restore-failed" }));
                false
            }
        }
    }

    /// The manager came, or said something. Resolves whether this process has to start over.
    #[cfg(feature = "tunnel")]
    fn on_manager(&mut self, from: link::FromManager, space: Option<&Arc<Space>>, events: &std::sync::mpsc::SyncSender<Event>) -> bool {
        let message = match from {
            link::FromManager::Said(message) => message,
            link::FromManager::Connected => {
                // It knows nothing of what was before.
                self.health = Value::Null;
                self.end_servers_pairing();
                self.say_relay_keys();
                return false;
            }
        };
        if let Some(relay) = message["relay"].as_str() {
            self.notices.set_relay(relay);
        }
        if let Some(opened) = message["home"].as_array() {
            let opened: Vec<String> = opened.iter().filter_map(|address| address.as_str().map(str::to_owned)).collect();
            let ports = message["closedPorts"].as_array().map(|ports| ports.iter().filter_map(|port| port.as_u64()?.try_into().ok()).collect());
            divergent_host::home::close(&opened, ports);
            self.share(&message["shared"]);
        }
        if let Some(generation) = message["generation"].as_u64() {
            self.clients.set_generation(generation);
        }
        if let Some(port) = message.get("webhooks") {
            self.hooks = port.as_u64().and_then(|port| port.try_into().ok());
        }
        match message["type"].as_str() {
            Some("back-up") => self.back_up(space),
            Some("restore") => return self.restore(),
            Some("tunnel") if self.tunnel.is_none() => match tunnel::Config::from_value(message["config"].clone()) {
                Some(config) => {
                    self.tunnel = Some(tunnel::Tunnel::new(config, self.members.clone(), self.clients.clone(), events.clone()));
                    self.let_in();
                }
                None => log::error!("the manager's tunnel can't be used"),
            },
            // It has that one already.
            Some("tunnel") => {}
            // Read above.
            Some("home" | "webhooks") => {}
            Some("pair-first") => {
                if let Err(error) = self.pair_first(events) {
                    self.tell_manager(&json!({ "type": "pair-ended", "error": error }));
                }
            }
            Some("reset") => {
                if let Err(error) = self.reset(space.map(|space| &**space), events) {
                    self.tell_manager(&json!({ "type": "pair-ended", "error": error }));
                }
            }
            Some("pair-cancel") => self.end_servers_pairing(),
            other => log::warn!("the manager said something a space doesn't do: {}", other.unwrap_or_default()),
        }
        false
    }

    /// Takes the connections the administrator shares with this space. What is secret of them stays on this side: the agent
    /// hears of the rest.
    #[cfg(feature = "tunnel")]
    fn share(&mut self, shared: &Value) {
        let mut shared: Vec<Value> = shared.as_array().cloned().unwrap_or_default();
        let (mut tokens, mut hosts) = (std::collections::BTreeMap::new(), Vec::new());
        for one in &mut shared {
            let secret = one["secret"].take();
            one.as_object_mut().into_iter().for_each(|one| drop(one.remove("secret")));
            let (Some(id), Some(secret)) = (one["id"].as_str(), secret.as_str()) else { continue };
            if one["kind"] == "ssh" {
                let mut host = one.clone();
                host["key"] = json!(secret);
                hosts.push(host);
            } else {
                tokens.insert(format!("{}{id}", secrets::MCP_PREFIX), secret.to_owned());
            }
        }
        secrets::lend(tokens);
        divergent_host::ssh::share(&hosts);
        self.told += 1;
        // Also when only an address was opened, or nothing is shared: what couldn't be reached is tried again.
        self.shared = json!({ "type": "shared", "connections": shared, "told": self.told });
    }

    /// A webhook for this space, whose sender waits for an answer.
    #[cfg(feature = "tunnel")]
    fn hook(&self, mut message: Value, host: Option<&Host>) {
        let (Some(manager), number) = (self.manager.clone(), message["number"].clone()) else { return };
        let answer = move |(status, body): webhook::Answer| manager.say(&json!({ "type": "webhook-answer", "number": number, "status": status, "body": body }));
        match (host, serde_json::from_value(message["request"].take())) {
            (None, _) => answer(webhook::refusal(503, "the space is locked; send it again later")),
            (Some(host), Ok(request)) => webhook::take(host, request, answer),
            (_, Err(_)) => answer(webhook::refusal(400, "that can't be read")),
        }
    }

    /// Where webhooks go and whether they are on; null when they aren't available. Only for an open space.
    fn hooks(&mut self) -> Value {
        #[cfg(feature = "tunnel")]
        if let (Some(port), Some(manager)) = (self.hooks, &self.manager) {
            let on = *self.hooks_on.get_or_insert_with(webhook::is_on);
            return json!({ "port": port, "space": manager.id, "on": on });
        }
        Value::Null
    }

    #[cfg(feature = "tunnel")]
    fn tell_manager(&self, message: &Value) {
        if let Some(manager) = &self.manager {
            manager.say(message);
        }
    }

    #[cfg(feature = "tunnel")]
    fn end_servers_pairing(&mut self) {
        if self.pairing.as_ref().is_some_and(pairing::Pairing::is_servers) {
            self.end_pairing(false);
        }
    }

    /// The server shows a code for the space's first device. A space that had one never gets another this way: whoever
    /// runs the server would have a way in.
    #[cfg(feature = "tunnel")]
    fn pair_first(&mut self, events: &std::sync::mpsc::SyncSender<Event>) -> Result<(), String> {
        if !self.members.now().entries().is_empty() {
            return Err("This space has its first device already. Add others on a device: Settings → Devices.".into());
        }
        self.show_code(None, events)
    }

    /// The administrator's reset, for somebody who has none of their devices any more: it removes them all and shows a
    /// code for a new one, which gets in with their recovery code and not without.
    #[cfg(feature = "tunnel")]
    fn reset(&mut self, space: Option<&Space>, events: &std::sync::mpsc::SyncSender<Event>) -> Result<(), String> {
        let roster = self.members.now();
        if roster.entries().is_empty() {
            return Err("This space never had a device. Connect the first one: divergent-server pair.".into());
        }
        let sealed = self.handover.for_code(&roster).to_vec();
        // Then nobody would ever get in again.
        if sealed.is_empty() && sealed::exists(&folder(&self.data)) {
            return Err("The recovery code doesn't open this space yet: it wasn't unlocked since the code was made. Nothing was changed.".into());
        }
        if self.tunnel.is_none() {
            return Err("The space has no tunnel yet. Try again.".into());
        }
        let roster = if roster.devices().is_empty() {
            roster
        } else {
            log::info!("the administrator removed all of the space's devices");
            let roster = self.members.append(json!({ "op": "reset", "after": roster.last() }), space)?;
            self.tell_manager(&json!({ "type": "devices-removed" }));
            self.let_in();
            self.clients.say_roster(&roster);
            roster
        };
        self.show_code(Some(pairing::Recover { space: roster.space().into(), entries: roster.entries().to_vec(), sealed }), events)
    }

    #[cfg(feature = "tunnel")]
    fn show_code(&mut self, recover: Option<pairing::Recover>, events: &std::sync::mpsc::SyncSender<Event>) -> Result<(), String> {
        let Some(tunnel) = &self.tunnel else { return Err("The space has no tunnel yet. Try again.".into()) };
        self.pairings += 1;
        let (pairing, code) = pairing::Pairing::start(self.pairings, pairing::Shows::Server(None, recover), tunnel.config.region(), events)?;
        self.end_pairing(true);
        self.pairing = Some(pairing);
        self.say_relay_keys();
        self.tell_manager(&code);
        Ok(())
    }

    /// The first device signed itself in, or one did with the recovery code.
    #[cfg(feature = "tunnel")]
    fn begin(&mut self, first: pairing::First, space: Option<&Space>) {
        if let Err(error) = self.members.append(first.entry, space) {
            if let Some(pairing) = self.pairing.as_mut().filter(|pairing| pairing.recovers()) {
                return pairing.refused();
            }
            self.end_pairing(false);
            return self.tell_manager(&json!({ "type": "pair-ended", "error": error }));
        }
        self.let_in();
        if let (Some(pairing), Some(tunnel)) = (&mut self.pairing, &self.tunnel) {
            pairing.accepted(tunnel.config.address(), self.members.now().entries(), &Value::Null);
        }
        self.tell_manager(&json!({ "type": "pair-joined", "name": first.name }));
    }

    /// A device shows a code to add another. One it showed before is spent.
    #[cfg(feature = "tunnel")]
    fn pair(&mut self, from: &From, events: &std::sync::mpsc::SyncSender<Event>) -> Result<(), String> {
        let (From::Device(session), Some(tunnel)) = (from, &self.tunnel) else { return Err("Only a device can add another.".into()) };
        self.pairings += 1;
        let (pairing, ready) = pairing::Pairing::start(self.pairings, pairing::Shows::Device(session.clone()), tunnel.config.region(), events)?;
        self.end_pairing(true);
        self.pairing = Some(pairing);
        // Before the code is shown, so that the relay knows its keys when the new device comes.
        self.say_relay_keys();
        self.clients.answer(from, &ready);
        Ok(())
    }

    /// The device that showed the code answers for the new one: with its signed entry and the sealed space key, or without
    /// to refuse it or to end the pairing.
    #[cfg(feature = "tunnel")]
    fn answer_pairing(&mut self, from: &From, message: &mut Value, space: Option<&Space>) -> Result<(), String> {
        let Some(pairing) = self.pairing.as_ref().filter(|pairing| pairing.is_by(from)) else { return Err("That code is used up. Show a new one.".into()) };
        if message["entry"].is_null() {
            self.end_pairing(false);
            return Ok(());
        }
        if !pairing.is_for(&message["entry"]) || !message["sealed"].is_string() {
            return Err("That isn't the device that came with the code.".into());
        }
        self.change(from, message, space)?;
        if let (Some(pairing), Some(tunnel)) = (&mut self.pairing, &self.tunnel) {
            pairing.accepted(tunnel.config.address(), self.members.now().entries(), &message["sealed"]);
        }
        Ok(())
    }

    #[cfg(feature = "tunnel")]
    fn end_pairing(&mut self, say: bool) {
        if let Some(pairing) = self.pairing.take() {
            pairing.end(say);
            self.say_relay_keys();
        }
    }

    #[cfg(feature = "tunnel")]
    fn pairing_step(&mut self, number: u64, step: pairing::Step, space: Option<&Space>) {
        let Some(pairing) = self.pairing.as_mut().filter(|pairing| pairing.number == number) else { return };
        match step {
            pairing::Step::Join(line, conn) => {
                if let Some(first) = pairing.join(&line, conn) {
                    self.begin(first, space);
                }
            }
            pairing::Step::Expired => {
                if pairing.is_servers() {
                    self.tell_manager(&json!({ "type": "pair-ended" }));
                }
                self.end_pairing(true);
            }
        }
    }

    #[cfg(not(feature = "tunnel"))]
    fn pair(&mut self, _: &From, _: &std::sync::mpsc::SyncSender<Event>) -> Result<(), String> {
        Err("This divergent-server was built without the tunnel.".into())
    }

    #[cfg(not(feature = "tunnel"))]
    fn answer_pairing(&mut self, _: &From, _: &mut Value, _: Option<&Space>) -> Result<(), String> {
        Err("This divergent-server was built without the tunnel.".into())
    }

    /// Makes one signed change to the roster (docs/architecture/devices.md "The roster").
    fn change(&mut self, from: &From, message: &mut Value, space: Option<&Space>) -> Result<(), String> {
        let entry = message["entry"].take();
        // The one change that needs no signature is the administrator's, who has no device here.
        if entry["op"] == "reset" && matches!(from, From::Device(_)) {
            return Err("Only the administrator can reset your devices.".into());
        }
        let roster = self.members.append(entry, space)?;
        if let Some(space) = space {
            self.keep_for_code(space);
        }
        self.let_in();
        self.clients.say_roster(&roster);
        Ok(())
    }

    /// A device knows a longer list than the space, which was restored from before those changes: the space takes them.
    fn catch_up(&mut self, message: &mut Value, space: Option<&Space>) -> Result<(), String> {
        let Value::Array(entries) = message["entries"].take() else { return Err("That isn't a list of devices.".into()) };
        if let Some(roster) = self.members.follow(&entries, space)? {
            if let Some(space) = space {
                self.keep_for_code(space);
            }
            self.let_in();
            self.clients.say_roster(&roster);
        }
        Ok(())
    }

    fn keep_for_code(&mut self, space: &Space) {
        if let Err(error) = self.handover.keep_for_code(space, &self.members.now()) {
            log::error!("the recovery code may not open the space: {error}");
        }
    }

    /// The space was just opened: its own copy of the roster says whether somebody changed the one outside, and with
    /// its key at hand the recovery code gets it.
    fn check(&mut self, space: &Space) {
        let checked = self.members.check(space);
        self.keep_for_code(space);
        match checked {
            Ok(false) => {}
            Ok(true) => {
                self.let_in();
                self.clients.say_roster(&self.members.now());
            }
            Err(error) => log::error!("{error}"),
        }
    }

    /// What a device that said hello gets besides the answer.
    fn greet(&mut self, from: &From, version: u64) {
        if let From::Device(session) = from {
            #[cfg(feature = "tunnel")]
            if self.pairing.as_ref().is_some_and(|pairing| pairing.brought(session.device())) {
                self.end_pairing(false);
            }
            let mut welcome = json!({ "type": "welcome", "version": version });
            // Where it can collect notifications while it isn't connected.
            if let Some(relay) = self.notices.relay() {
                welcome["relay"] = json!(relay);
            }
            // The list first: until it was checked, nothing else counts.
            self.clients.answer(from, &self.clients.roster_message(&self.members.now()));
            self.clients.answer(from, &welcome);
            if let Some(message) = self.handover.message(session.device()) {
                self.clients.answer(from, &message);
            }
        }
    }

    /// Gives the space a new key if a removed device knows the one it has, and hands it on.
    fn renew_key(&mut self, space: &Space, keeper: Option<&mut Keeper>) {
        if !self.handover.is_due(space, &self.members.now()) {
            return;
        }
        self.stop_backup();
        match self.handover.renew(space, &self.members.now()) {
            Ok(None) => {}
            Ok(Some(key)) => {
                log::info!("the space has a new key, because a device was removed");
                if let Some(Err(error)) = keeper.map(|keeper| keeper.hold(&key)) {
                    log::error!("the keeper didn't take the new key, so a crash will lock the space: {error}");
                }
                self.clients.tell(|device| self.handover.message(device));
            }
            Err(error) => log::error!("the space keeps the key a removed device knows, until it is unlocked again: {error}"),
        }
    }

    fn close(&self) {
        self.clients.say_locked(Duration::from_secs(1));
        #[cfg(feature = "tunnel")]
        if let Some(tunnel) = &self.tunnel {
            tunnel.stop(Duration::from_secs(1));
        }
    }
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |now| now.as_millis() as u64)
}

/// What is there only while the space is unlocked.
struct Unlocked {
    space: Arc<Space>,
    host: Host,
}

impl Unlocked {
    /// Once the key of a service was changed, has the agent look again at which services have one.
    fn keep(&self, service: &str, changed: Result<(), String>) -> Result<(), String> {
        changed.inspect(|()| self.host.client(json!({ "type": "keys-changed", "service": service }).to_string()))
    }
}

/// Tells the process a locked space becomes that somebody locked it.
const LOCKED_ON_PURPOSE: &str = "DIVERGENT_LOCKED_ON_PURPOSE";

/// How long a space that started locked waits for a device to open it by itself before it tells them all. A debug build
/// takes the seconds from `DIVERGENT_DEV_LOCKED_AFTER`.
fn told_after() -> Duration {
    let said = if cfg!(debug_assertions) { std::env::var("DIVERGENT_DEV_LOCKED_AFTER").ok() } else { None };
    Duration::from_secs(said.and_then(|text| text.parse().ok()).unwrap_or(60))
}

/// The addresses at home that are open without a manager to say so: none but in a debug build, which takes them from
/// `DIVERGENT_DEV_HOME`, separated by commas.
fn opened_for_development() -> Vec<String> {
    let said = if cfg!(debug_assertions) { std::env::var("DIVERGENT_DEV_HOME").ok() } else { None };
    said.iter().flat_map(|text| text.split(',')).map(str::to_owned).collect()
}

fn run(data: &Path, reach: Reach) {
    #[cfg(feature = "tunnel")]
    if matches!(reach, Reach::Manager(..)) {
        devices::stay_silent();
        WITHHOLD.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    let mut keeper = Keeper::inherited();
    if keeper.is_some() {
        // Without its keeper it would go on with a key nobody can take back.
        divergent_key::end_with_parent(libc::SIGKILL).unwrap_or_else(|error| stop(&format!("The keeper can't be watched: {error}")));
    }
    // Before the agent does anything. What the administrator opened comes from the manager.
    divergent_host::home::close(&opened_for_development(), None);
    // Held until the process ends.
    let _mark = claim(data).unwrap_or_else(|error| stop(&error));
    // Of a copy that was cut off by a crash or by locking.
    let _ = std::fs::remove_dir_all(folder(data).with_extension("copying"));
    if can_be_swapped() {
        log::warn!("this process's memory can be swapped to disk; run it as the systemd unit does, with MemorySwapMax=0");
    }
    let clients = Arc::new(Clients::default());
    let mut unlocked = None;
    match keeper.as_mut().map(Keeper::key) {
        Some(Ok(Some(key))) => match unlock(data, key, &clients) {
            Ok(open) => unlocked = Some(open),
            // It crashed between getting a new key and handing it to the keeper. The devices have it.
            Err(sealed::Refused::WrongKey) => {
                log::warn!("the keeper's key is an old one, so the space is locked");
                if let Some(Err(error)) = keeper.as_mut().map(Keeper::forget) {
                    stop(&format!("The keeper doesn't answer: {error}"));
                }
            }
            // The keeper starts this again, a little later each time.
            Err(error) => {
                log::error!("the space didn't open: {error}");
                std::process::exit(1);
            }
        },
        Some(Err(error)) => stop(&format!("The keeper doesn't answer: {error}")),
        _ => {}
    }
    log::info!("the space is {}", if unlocked.is_some() { "unlocked" } else { "locked" });
    // Few, so that a client which sends more than the space can take waits.
    let (events, next) = sync_channel(16);
    let mut devices = Devices::new(data, &reach, &clients, &events);
    let lent = lend::Lent::new(clients.clone(), devices.members.clone());
    divergent_host::services::use_device(lend::Lending(lent.clone()));
    if let Some(open) = &unlocked {
        devices.check(&open.space);
        devices.renew_key(&open.space, keeper.as_mut());
    }
    if unlocked.is_none() && !std::env::var(LOCKED_ON_PURPOSE).is_ok_and(|set| set == "1") {
        let events = events.clone();
        std::thread::spawn(move || {
            std::thread::sleep(told_after());
            events.send(Event::StillLocked)
        });
    }
    let local = events.clone();
    let (handled, go_on) = sync_channel(1);
    std::thread::spawn(move || {
        let mut input = lines::Lines::new(std::io::stdin());
        while let Some(line) = input.next() {
            // One line at a time: what comes after a `lock` is for the process this one becomes.
            if local.send(Event::Line(From::Local, line)).is_err() || go_on.recv().is_err() {
                return;
            }
        }
        // Its input ended, as under a service manager, which gives it none: the bots go on.
    });
    // The devices the agent knows of: it forgets what one that is gone lent.
    let mut known: Vec<String> = Vec::new();
    // Where webhooks arrive, as the agent was told: a routine that waits for one needs that, and Settings shows it.
    let mut hooked = Value::Null;
    #[cfg(feature = "tunnel")]
    let mut told = 0;
    // `events` stays here, so this never ends.
    loop {
        devices.say_health(unlocked.is_some());
        if let Some(open) = &unlocked {
            let now: Vec<String> = devices.members.now().devices().iter().map(|device| device.id.clone()).collect();
            if now != known {
                open.host.client(json!({ "type": "devices", "ids": now }).to_string());
                known = now;
            }
            let now = devices.hooks();
            if now != hooked {
                open.host.client(json!({ "type": "webhooks", "webhooks": now }).to_string());
                hooked = now;
            }
            #[cfg(feature = "tunnel")]
            if devices.told != told {
                open.host.client(devices.shared.to_string());
                told = devices.told;
            }
        }
        let Ok(event) = next.recv() else { return };
        let (from, line) = match event {
            Event::Line(from, line) => (from, line),
            Event::StillLocked => {
                if unlocked.is_none() {
                    devices.notices.locked();
                }
                continue;
            }
            Event::Gone(session) => {
                // What it had on screen counts as seen no longer.
                if let Some(open) = &unlocked {
                    open.host.client(json!({ "type": "bye", "client": session.client() }).to_string());
                }
                devices.notices.gone(session.device());
                lent.gone(session.device());
                #[cfg(feature = "tunnel")]
                if devices.pairing.as_ref().is_some_and(|pairing| pairing.is_left_by(&session)) {
                    devices.end_pairing(false);
                }
                continue;
            }
            Event::Tried(from, message, service, key, result) => {
                // Not from a device that was removed meanwhile.
                let counts = !matches!(&from, From::Device(session) if !devices.members.has(session.device()));
                if let (true, Some(open)) = (counts, &unlocked) {
                    clients.reply(&from, &message, open.keep(&service, result.and_then(|()| secrets::set(&service, &key))));
                }
                continue;
            }
            #[cfg(feature = "tunnel")]
            Event::Pairing(number, step) => {
                devices.pairing_step(number, step, unlocked.as_ref().map(|open| &*open.space));
                // Whoever came with the recovery code: the devices before knew the key.
                if let Some(open) = &unlocked {
                    devices.renew_key(&open.space, keeper.as_mut());
                }
                continue;
            }
            #[cfg(feature = "tunnel")]
            Event::Manager(from) => {
                let from = match from {
                    link::FromManager::Said(message) if message["type"] == "webhook" => {
                        devices.hook(message, unlocked.as_ref().map(|open| &open.host));
                        continue;
                    }
                    link::FromManager::Said(message) if message["type"] == "erase" => {
                        // First as after `lock`, so that nothing of it is open. The manager says it again then.
                        if unlocked.is_some() {
                            match keeper.as_mut().map_or(Ok(()), Keeper::forget) {
                                Ok(()) => {
                                    devices.close();
                                    start_over(keeper, true);
                                }
                                Err(error) => log::error!("the space couldn't be locked to be erased: {error}"),
                            }
                            devices.tell_manager(&json!({ "type": "erase-failed" }));
                            continue;
                        }
                        devices.stop_backup();
                        devices.close();
                        if let Err(error) = erase(data) {
                            log::error!("the space isn't erased: {error}");
                            devices.tell_manager(&json!({ "type": "erase-failed" }));
                            continue;
                        }
                        if !devices.manager.as_ref().is_some_and(|manager| manager.reaches(&json!({ "type": "erased" }))) {
                            // The keeper starts this again, which says so once the manager is back.
                            log::warn!("the space is erased, and the manager isn't there to hear it");
                            std::process::exit(1);
                        }
                        // The keeper doesn't start this again.
                        stop("The space is erased.");
                    }
                    other => other,
                };
                if devices.on_manager(from, unlocked.as_ref().map(|open| &open.space), &events) {
                    devices.close();
                    start_over(keeper, false);
                }
                continue;
            }
        };
        // Also one that was on its way when its device was removed.
        if matches!(&from, From::Device(session) if !devices.members.has(session.device())) {
            continue;
        }
        // Dropped when the line was handled, which `lock` never gets to.
        let _handled = matches!(from, From::Local).then(|| Handled(&handled));
        let Some(mut message) = serde_json::from_slice::<Value>(&line).ok().filter(Value::is_object) else {
            log::warn!("not a message, so it was ignored: one JSON object per line");
            continue;
        };
        let version = versions::shared(&message["versions"]).unwrap_or_default();
        if let From::Device(session) = &from {
            if !session.is_foreign() && message["type"] == "hello" && versions::shared(&message["versions"]).is_err() {
                session.turn_away();
            }
            if session.is_foreign() {
                continue;
            }
        }
        match (message["type"].as_str().unwrap_or_default(), &unlocked) {
            ("unlock", _) => {
                let opens = unlocked.is_none();
                let result = key_of(&mut message).and_then(|key| match &unlocked {
                    // An app sends it whenever it connects.
                    Some(open) if open.space.has_key(&key) => Ok(()),
                    Some(_) => Err(sealed::Refused::WrongKey.to_string()),
                    None => {
                        let kept = Key::of(key.bytes()).map_err(|e| e.to_string())?;
                        devices.stop_backup();
                        let open = unlocked.insert(unlock(data, key, &clients).map_err(|e| e.to_string())?);
                        devices.check(&open.space);
                        log::info!("the space is unlocked");
                        if let Some(Err(error)) = keeper.as_mut().map(|keeper| keeper.hold(&kept)) {
                            log::error!("the keeper didn't take the key, so a crash will lock the space: {error}");
                        }
                        Ok(())
                    }
                });
                let opened = result.is_ok();
                clients.reply(&from, &message, result);
                if let (true, Some(open)) = (opened, &unlocked) {
                    if let From::Device(session) = &from {
                        devices.handover.used(session.device());
                    }
                    if opens {
                        devices.notices.unlocked();
                        clients.tell(|_| Some(json!({ "type": "unlocked" })));
                    }
                    devices.renew_key(&open.space, keeper.as_mut());
                }
            }
            ("lock", _) => {
                // Until the keeper forgot the key, a new process would open the space again.
                let forgotten = keeper.as_mut().map_or(Ok(()), Keeper::forget).map_err(|error| format!("The space couldn't be locked: {error}"));
                let locks = forgotten.is_ok() && unlocked.is_some();
                clients.reply(&from, &message, forgotten);
                if locks {
                    devices.close();
                    start_over(keeper, true);
                }
            }
            // Where a device collects notifications, and that it has one it was sent.
            ("push", _) => {
                let result = match &from {
                    From::Device(session) => devices.notices.register(session.device(), message["address"].as_str()),
                    From::Local => Err("Only a device has notifications.".into()),
                };
                clients.reply(&from, &message, result);
            }
            ("noticed", _) => {
                if let From::Device(session) = &from {
                    devices.notices.noticed(session.device(), message["id"].as_str().unwrap_or_default());
                }
            }
            // What a tool of the device found.
            ("tool-result", _) => {
                if let From::Device(session) = &from {
                    lent.answered(session.device(), &mut message);
                }
            }
            ("devices", _) => {
                clients.answer(&from, &clients.roster_message(&devices.members.now()));
                clients.reply(&from, &message, Ok(()));
            }
            ("pair", _) => {
                let result = devices.pair(&from, &events);
                clients.reply(&from, &message, result);
            }
            ("pair-answer", _) => {
                let result = devices.answer_pairing(&from, &mut message, unlocked.as_ref().map(|open| &*open.space));
                clients.reply(&from, &message, result);
            }
            ("device-change", _) => {
                let result = devices.change(&from, &mut message, unlocked.as_ref().map(|open| &*open.space));
                clients.reply(&from, &message, result);
                if let Some(open) = &unlocked {
                    devices.renew_key(&open.space, keeper.as_mut());
                }
            }
            ("roster", _) => {
                let result = devices.catch_up(&mut message, unlocked.as_ref().map(|open| &*open.space));
                clients.reply(&from, &message, result);
                if let Some(open) = &unlocked {
                    devices.renew_key(&open.space, keeper.as_mut());
                }
            }
            ("hello", None) => {
                // The list first: what a device does next depends on it.
                devices.greet(&from, version);
                clients.answer(&from, &json!({ "type": "locked" }));
            }
            (_, None) => clients.reply(&from, &message, Err("The space is locked.".into())),
            // The signing key goes to the device that asked, this once, and never to the agent.
            ("webhooks-set", Some(_)) => {
                let signed = match &from {
                    From::Local => Ok(()),
                    From::Device(session) => devices.gate.signed(session.device(), &message, &devices.members.now(), now()),
                };
                let done = signed.map_err(str::to_owned).and_then(|()| match (message["on"] == true, devices.hooks().is_null()) {
                    (true, true) => Err("Webhooks aren't available on this server.".into()),
                    (true, false) => webhook::enable().map(|key| json!({ "key": key })),
                    (false, _) => webhook::disable().map(|()| json!({})),
                });
                devices.hooks_on = None;
                clients.reply_with(&from, &message, done);
            }
            // Stays on this side: the agent never has a key.
            ("secret", Some(open)) => {
                let signed = match &from {
                    From::Local => Ok(()),
                    From::Device(session) => devices.gate.signed(session.device(), &message, &devices.members.now(), now()),
                };
                match signed.map_err(str::to_owned).and_then(|()| secret::read(&mut message)) {
                    Ok((service, Some(key))) => {
                        // The provider may take its time, and the bots go on meanwhile.
                        let events = events.clone();
                        std::thread::spawn(move || {
                            let result = secret::try_key(&service, &key);
                            let _ = events.send(Event::Tried(from, message, service, key, result));
                        });
                    }
                    Ok((service, None)) => {
                        clients.reply(&from, &message, open.keep(&service, secrets::delete(&service)));
                    }
                    Err(refused) => clients.reply(&from, &message, Err(refused)),
                }
            }
            (kind, Some(open)) => match &from {
                From::Local => open.host.client(String::from_utf8_lossy(&line).into_owned()),
                From::Device(session) => {
                    if kind == "hello" {
                        // One this machine doesn't know says nothing about the time there.
                        if !message["zone"].as_str().is_some_and(divergent_host::services::zone_known) {
                            message["zone"] = Value::Null;
                        }
                        session.greet(&message["serves"]);
                        devices.greet(&from, version);
                    }
                    let roster = devices.members.now();
                    match devices.gate.pass(session.device(), message.clone(), &roster, now()) {
                        Ok(passed) => {
                            // Kept as it was signed, before the agent acts on it.
                            lent.allowed(session.device(), &message);
                            open.host.client(passed.to_string());
                        }
                        Err(refused) => clients.reply(&from, &message, Err(refused.into())),
                    }
                }
            },
        }
    }
}

/// Takes the key out of an `unlock` message: 32 bytes in base64. No other copy of it stays behind.
fn key_of(message: &mut Value) -> Result<Key, String> {
    let bad = || "A space key is 32 bytes in base64.".to_owned();
    let Value::String(text) = message["key"].take() else { return Err(bad()) };
    let text = Zeroizing::new(text);
    let bytes = Zeroizing::new(base64::engine::general_purpose::STANDARD.decode(text.as_bytes()).map_err(|_| bad())?);
    Key::of(bytes.as_slice().try_into().map_err(|_| bad())?).map_err(|e| format!("The key can't be kept in memory: {e}"))
}

/// Opens the space and starts its agent, which goes on with what it was doing.
fn unlock(data: &Path, key: Key, clients: &Arc<Clients>) -> Result<Unlocked, sealed::Refused> {
    let space = Arc::new(Space::open(&folder(data), key)?);
    let restored = data.join(RESTORED);
    let was_restored = restored.exists();
    if was_restored {
        sealed::reset_after_restore(&space).map_err(sealed::Refused::Failed)?;
    }
    secrets::use_store(SealedKeys(space.clone()));
    // A model key for this process only, such as DEEPSEEK_API_KEY.
    for service in secrets::SERVICES {
        if let Some(key) = std::env::var(format!("{}_API_KEY", service.to_uppercase())).ok().filter(|key| !key.is_empty()) {
            secrets::set_process_key(service, &key);
        }
    }
    let config = HostConfig {
        files: space.clone(),
        bundle: Bundle::Embedded,
        // Neither a Mac nor a phone: the agent offers none of their tools.
        boot: json!({ "device": { "kind": "server", "platform": "server" }, "options": {}, "restored": was_restored }),
        mac_tools: false,
    };
    let clients = clients.clone();
    let host = divergent_host::start(config, move |message| {
        // The agent has reset what a restore shouldn't bring back. Until then a crash does it once more.
        if was_restored && serde_json::from_str::<Value>(&message).is_ok_and(|message| message["type"] == "ready") {
            let _ = std::fs::remove_file(&restored);
        }
        clients.say(&message);
    });
    let kept = space.clone();
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(Duration::from_secs(6 * 60 * 60));
            let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |now| now.as_millis() as f64);
            if let Err(error) = kept.erase_deleted(now) {
                log::warn!("what was deleted 30 days ago couldn't be erased: {error}");
            }
        }
    });
    Ok(Unlocked { space, host })
}

/// Locks the space: this process becomes a new one, which has nothing open and nothing of the space in its memory.
/// `asked`: somebody locked it, so nobody has to be told.
fn start_over(keeper: Option<Keeper>, asked: bool) -> ! {
    let _ = std::io::stdout().flush();
    let mut arguments = std::env::args_os();
    let program = arguments.next().unwrap_or_default();
    if let Some(keeper) = keeper {
        keeper.hand_on();
    }
    let error = std::process::Command::new(program).args(arguments).env(LOCKED_ON_PURPOSE, if asked { "1" } else { "" }).exec();
    log::error!("starting over failed, so the space ends: {error}");
    std::process::exit(1)
}

/// Whether the system may write this process's memory to disk. With no swap, or in a control group that may use none, it
/// can't.
fn can_be_swapped() -> bool {
    if !cfg!(target_os = "linux") {
        // macOS encrypts its swap with a key that is gone when the Mac is off.
        return false;
    }
    let read = |path: &str| std::fs::read_to_string(path).unwrap_or_default();
    let swap = read("/proc/swaps").lines().count() > 1;
    let group = read("/proc/self/cgroup").lines().find_map(|line| line.strip_prefix("0::").map(str::to_owned)).unwrap_or_default();
    // A limit on any group above holds for this one too.
    let limited = Path::new(&group).ancestors().any(|group| read(&format!("/sys/fs/cgroup{}/memory.swap.max", group.display())).trim() == "0");
    swap && !limited
}
