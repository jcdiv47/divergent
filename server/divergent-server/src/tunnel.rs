//! The space's end of the tunnel (docs/architecture/devices.md "The tunnel"): a tailcat server of its own, whose
//! allowlist is the space's roster. It carries one service, the client protocol, on one port.
//!
//! What it needs is in a file outside the space ([`Config`]), so it works while the space is locked. The file holds the
//! tunnel's private key: under systemd it is a credential, encrypted at rest.

use std::io::{Error, Read};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use divergent_roster::Roster;
use divergent_tunnel::{Conn, Server, generate_keys, tunnel_ip};
use serde_json::{Value, json};
use zeroize::Zeroizing;

use crate::Event;
use crate::devices::{Clients, From, Header, Session};
use crate::lines::Lines;
use crate::roster::{Members, replace};

/// The one port inside the tunnel.
pub const PORT: u16 = 7331;
/// How many removed devices still get through, only to hear that they were removed.
const MOST_REMOVED: usize = 8;
/// How long one has to hear it.
const FAREWELL: Duration = Duration::from_secs(3);
/// A device that is there asks for a sign of life after five quiet seconds. One that was quiet this long is gone.
const GONE_AFTER: Duration = Duration::from_secs(60);
/// How long one message may take to a device.
const WRITE_WITHIN: Duration = Duration::from_secs(30);

pub struct Config(Value);

impl Config {
    /// A new tunnel through the relay `region` names (a DERP region in tailcat's JSON), without a first device yet.
    pub fn new(region: Value) -> Result<Config, String> {
        let keys = generate_keys().map_err(|e| e.to_string())?;
        let mut config = Config(json!({ "private_key": keys.private_key.as_str(), "preshared_key": keys.preshared_key.as_str(), "public_key": keys.public_key, "region": region }));
        // The address follows from the keys and the region. Any key does for the allowlist: nothing listens.
        let server = config.server(&[keys.public_key])?;
        config.0["address"] = json!(server.address().map_err(|e| e.to_string())?.0.as_str());
        Ok(config)
    }

    pub fn read(file: &Path) -> Result<Config, String> {
        let text = Zeroizing::new(std::fs::read(file).map_err(|e| format!("{} can't be read: {e}", file.display()))?);
        serde_json::from_slice(&text).ok().and_then(Config::from_value).ok_or_else(|| format!("{} isn't a tunnel's file.", file.display()))
    }

    pub fn from_value(value: Value) -> Option<Config> {
        let known = ["private_key", "preshared_key", "public_key", "address"].iter().all(|field| value[*field].is_string()) && value["region"].is_object();
        known.then_some(Config(value))
    }

    pub fn into_value(self) -> Value {
        self.0
    }

    pub fn write(&self, file: &Path) -> Result<(), String> {
        replace(file, Zeroizing::new(serde_json::to_string_pretty(&self.0).unwrap_or_default()).as_bytes())
    }

    /// Names the space's first device, by the entry it signed itself in with (docs/architecture/devices.md "The roster").
    pub fn begin(&mut self, first: Value) -> Result<(), String> {
        if self.first().is_some() {
            return Err("This tunnel has a first device already.".into());
        }
        Roster::from_entries(std::slice::from_ref(&first)).map_err(|e| e.to_string())?;
        self.0["first"] = first;
        Ok(())
    }

    pub fn first(&self) -> Option<&Value> {
        self.0.get("first")
    }

    /// The key the relay has to admit.
    pub fn public_key(&self) -> &str {
        self.0["public_key"].as_str().unwrap_or_default()
    }

    /// What a device dials. Secret, though only its devices' keys get through.
    pub fn address(&self) -> &str {
        self.0["address"].as_str().unwrap_or_default()
    }

    pub fn region(&self) -> &Value {
        &self.0["region"]
    }

    fn server(&self, allowed: &[String]) -> Result<Server, String> {
        let config = json!({ "key": self.0["private_key"], "preshared_key": self.0["preshared_key"], "region": self.0["region"], "allowed_clients": allowed });
        let server = Server::new(&config).map_err(|e| e.to_string())?;
        server.start(Duration::from_secs(30)).map_err(|e| e.to_string())?;
        Ok(server)
    }
}

/// The tunnel. It needs no network to start: devices come once there is one.
pub struct Tunnel {
    pub config: Config,
    members: Arc<Members>,
    clients: Arc<Clients>,
    events: SyncSender<Event>,
    server: Arc<Mutex<Option<Server>>>,
}

impl Tunnel {
    pub fn new(config: Config, members: Arc<Members>, clients: Arc<Clients>, events: SyncSender<Event>) -> Tunnel {
        Tunnel { config, members, clients, events, server: Arc::default() }
    }

    fn allowed(&self) -> Vec<String> {
        let roster = self.members.now();
        let removed = roster.removed().iter().rev().take(MOST_REMOVED);
        roster.devices().iter().chain(removed).map(|device| device.tunnel_key.clone()).collect()
    }

    /// The keys the relay has to admit: the space's own and those it lets in.
    pub fn relay_keys(&self) -> Vec<String> {
        let mut keys = self.allowed();
        keys.push(self.config.public_key().into());
        keys
    }

    /// Lets in the devices on the roster as it is now. Tailcat can't take a key off a running server, so one that was
    /// removed still gets through, as it does on purpose for a while: what it is told is decided when it comes.
    pub fn update(&self) -> Result<(), String> {
        let (roster, allowed) = (self.members.now(), self.allowed());
        let mut running = self.server.lock().unwrap();
        if let Some(server) = &*running {
            return allowed.iter().try_for_each(|key| server.allow(key)).map_err(|e| e.to_string());
        }
        // With an empty allowlist tailcat admits whoever has the address.
        if allowed.is_empty() {
            log::warn!("the tunnel stays closed until the space has a first device");
            return Ok(());
        }
        let server = self.config.server(&allowed)?;
        let listener = server.listen_tcp(PORT, Duration::from_secs(10)).map_err(|e| e.to_string())?;
        let (members, clients, events) = (self.members.clone(), self.clients.clone(), self.events.clone());
        std::thread::spawn(move || {
            while let Ok(conn) = listener.accept() {
                let (members, clients, events) = (members.clone(), clients.clone(), events.clone());
                std::thread::spawn(move || {
                    let Some(ip) = conn.remote_ip() else { return };
                    let roster = members.now();
                    if let Some(device) = roster.devices().iter().find(|device| tunnel_ip(&device.tunnel_key) == Some(ip)) {
                        serve(&device.id, conn, &members, &clients, &events);
                    } else if roster.removed().iter().any(|device| tunnel_ip(&device.tunnel_key) == Some(ip)) {
                        let _ = conn.write_within(b"{\"type\":\"removed\"}\n", FAREWELL);
                        std::thread::sleep(FAREWELL);
                    }
                });
            }
            log::error!("the tunnel ended, so no device can connect");
        });
        log::info!("the tunnel is open for {} of the space's devices", roster.devices().len());
        *running = Some(server);
        Ok(())
    }

    /// Closes it, so that devices notice at once. It may not hold up locking, so it gets a moment only.
    pub fn stop(&self, within: Duration) {
        let (server, (done, stopped)) = (self.server.clone(), std::sync::mpsc::channel());
        std::thread::spawn(move || {
            drop(server.lock().unwrap().take());
            let _ = done.send(());
        });
        let _ = stopped.recv_timeout(within);
    }
}

/// Reads a connection, and notes when something came.
struct Input {
    conn: Arc<Conn>,
    began: Instant,
    heard: Arc<AtomicU64>,
}

impl Read for Input {
    fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
        let count = self.conn.read(to).map_err(|e| Error::other(e.to_string()))?;
        self.heard.store(self.began.elapsed().as_millis() as u64, Ordering::Relaxed);
        Ok(count)
    }
}

fn serve(device: &str, conn: Conn, members: &Members, clients: &Clients, events: &SyncSender<Event>) {
    let conn = Arc::new(conn);
    let (began, heard) = (Instant::now(), Arc::new(AtomicU64::new(0)));
    let (session, lines) = Session::new(device, {
        let conn = Arc::downgrade(&conn);
        move || {
            if let Some(conn) = conn.upgrade() {
                conn.close();
            }
        }
    });
    clients.connect(&session);
    // Removed in the moment since it was looked up.
    if members.now().device(device).is_none() {
        clients.disconnect(&session);
        return;
    }
    {
        let (session, conn, heard) = (session.clone(), conn.clone(), heard.clone());
        std::thread::spawn(move || {
            let mut wrote = Instant::now();
            loop {
                match lines.recv_timeout(GONE_AFTER / 4) {
                    Ok(mut line) => {
                        let length = line.len();
                        line.push('\n');
                        if conn.write_within(line.as_bytes(), WRITE_WITHIN).is_err() {
                            break;
                        }
                        session.written(&line[..length]);
                        wrote = Instant::now();
                    }
                    Err(RecvTimeoutError::Timeout) => {
                        let quiet = began.elapsed().saturating_sub(Duration::from_millis(heard.load(Ordering::Relaxed)));
                        if quiet > GONE_AFTER && wrote.elapsed() > GONE_AFTER {
                            break;
                        }
                    }
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
            session.end();
        });
    }
    let mut input = Lines::new(Input { conn, began, heard });
    while let Some(line) = input.next() {
        // Answered here, so that a busy space never looks like a lost tunnel.
        if serde_json::from_slice::<Header>(&line).is_ok_and(|header| header.kind.as_deref() == Some("ping")) {
            session.send(json!({ "type": "pong" }).to_string());
        } else if events.send(Event::Line(From::Device(session.clone()), line)).is_err() {
            break;
        }
    }
    if clients.disconnect(&session) {
        let _ = events.send(Event::Gone(session));
    }
}
