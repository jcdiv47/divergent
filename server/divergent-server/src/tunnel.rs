//! The space's end of the tunnel (docs/architecture/devices.md "The tunnel"): a tailcat server of its own, whose
//! allowlist is the space's devices. It carries one service, the client protocol, on one port.
//!
//! What it needs is in a file outside the space ([`Config`]), so it works while the space is locked. The file holds the
//! tunnel's private key: under systemd it is a credential, encrypted at rest.

use std::io::{Error, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use divergent_tunnel::{Conn, Server, generate_keys, tunnel_ip};
use serde_json::{Value, json};
use zeroize::Zeroizing;

use crate::Event;
use crate::devices::{Clients, From, Header, Session};
use crate::lines::Lines;

/// The one port inside the tunnel.
pub const PORT: u16 = 7331;
/// A person's devices (docs/architecture/devices.md "Roles").
const MOST_DEVICES: usize = 8;
/// A device that is there asks for a sign of life after five quiet seconds. One that was quiet this long is gone.
const GONE_AFTER: Duration = Duration::from_secs(60);
/// How long one message may take to a device.
const WRITE_WITHIN: Duration = Duration::from_secs(30);

pub struct Config(Value);

impl Config {
    /// A new tunnel through the relay `region` names (a DERP region in tailcat's JSON), with no devices yet.
    pub fn new(region: Value) -> Result<Config, String> {
        let keys = generate_keys().map_err(|e| e.to_string())?;
        let mut config = Config(json!({ "private_key": keys.private_key.as_str(), "preshared_key": keys.preshared_key.as_str(), "public_key": keys.public_key, "region": region, "devices": [] }));
        // The address follows from the keys and the region. Any key does for the allowlist: nothing listens.
        let server = config.server(&[keys.public_key])?;
        config.0["address"] = json!(server.address().map_err(|e| e.to_string())?.0.as_str());
        Ok(config)
    }

    pub fn read(file: &Path) -> Result<Config, String> {
        let text = Zeroizing::new(std::fs::read(file).map_err(|e| format!("{} can't be read: {e}", file.display()))?);
        let config = Config(serde_json::from_slice(&text).map_err(|_| format!("{} isn't a tunnel's file.", file.display()))?);
        let known = ["private_key", "preshared_key"].iter().all(|field| config.0[*field].is_string()) && config.0["region"].is_object();
        let devices = config.0["devices"].as_array().is_some_and(|devices| devices.iter().all(|device| device["id"].as_str().is_some_and(|id| !id.is_empty()) && device["key"].as_str().and_then(tunnel_ip).is_some()));
        if known && devices { Ok(config) } else { Err(format!("{} isn't a tunnel's file.", file.display())) }
    }

    /// Writes it for its owner alone, whole or not at all.
    pub fn write(&self, file: &Path, new: bool) -> Result<(), String> {
        let failed = |e: Error| format!("{} can't be written: {e}", file.display());
        if new && file.exists() {
            return Err(format!("{} is there already.", file.display()));
        }
        let beside = file.with_extension("new");
        let _ = std::fs::remove_file(&beside);
        let mut to = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&beside).map_err(failed)?;
        let text = Zeroizing::new(serde_json::to_string_pretty(&self.0).unwrap_or_default());
        to.write_all(text.as_bytes()).and_then(|()| to.sync_all()).and_then(|()| std::fs::rename(&beside, file)).map_err(failed)
    }

    /// Adds a device by its public tunnel key.
    pub fn add(&mut self, name: &str, key: &str) -> Result<(), String> {
        if tunnel_ip(key).is_none() {
            return Err("A device's tunnel key is nodekey: and 64 hex digits.".into());
        }
        let devices = self.devices();
        if devices.iter().any(|(_, known)| known == key) {
            return Err("That device is there already.".into());
        }
        if devices.len() >= MOST_DEVICES {
            return Err("A space has up to eight devices.".into());
        }
        // Its key says who it is and never changes, so it names the device too.
        let id = &key["nodekey:".len()..][..16];
        if let Some(devices) = self.0["devices"].as_array_mut() {
            devices.push(json!({ "id": id, "name": name, "key": key }));
        }
        Ok(())
    }

    /// The key the relay has to admit.
    pub fn public_key(&self) -> &str {
        self.0["public_key"].as_str().unwrap_or_default()
    }

    /// What a device dials. Secret, though only its devices' keys get through.
    pub fn address(&self) -> &str {
        self.0["address"].as_str().unwrap_or_default()
    }

    /// The ID and the key of each device.
    fn devices(&self) -> Vec<(String, String)> {
        let text = |value: &Value| value.as_str().unwrap_or_default().to_owned();
        self.0["devices"].as_array().into_iter().flatten().map(|device| (text(&device["id"]), text(&device["key"]))).collect()
    }

    fn server(&self, allowed: &[String]) -> Result<Server, String> {
        let config = json!({ "key": self.0["private_key"], "preshared_key": self.0["preshared_key"], "region": self.0["region"], "allowed_clients": allowed });
        let server = Server::new(&config).map_err(|e| e.to_string())?;
        server.start(Duration::from_secs(30)).map_err(|e| e.to_string())?;
        Ok(server)
    }
}

/// The running tunnel. It needs no network to start: devices come once there is one.
pub struct Tunnel(Arc<Mutex<Option<Server>>>);

impl Tunnel {
    pub fn start(config: Config, clients: Arc<Clients>, events: SyncSender<Event>) -> Result<Tunnel, String> {
        let devices = config.devices();
        // With an empty allowlist tailcat admits whoever has the address.
        if devices.is_empty() {
            return Err("it has no devices yet".into());
        }
        let allowed: Vec<_> = devices.iter().map(|(_, key)| key.clone()).collect();
        let server = config.server(&allowed)?;
        let listener = server.listen_tcp(PORT, Duration::from_secs(10)).map_err(|e| e.to_string())?;
        let count = devices.len();
        std::thread::spawn(move || {
            while let Ok(conn) = listener.accept() {
                let device = conn.remote_ip().and_then(|ip| devices.iter().find(|(_, key)| tunnel_ip(key) == Some(ip)));
                let Some((id, _)) = device else { continue };
                let (id, clients, events) = (id.clone(), clients.clone(), events.clone());
                std::thread::spawn(move || serve(&id, conn, &clients, &events));
            }
            log::error!("the tunnel ended, so no device can connect");
        });
        log::info!("the tunnel is open for {count} device{}", if count == 1 { "" } else { "s" });
        Ok(Tunnel(Arc::new(Mutex::new(Some(server)))))
    }

    /// Closes it, so that devices notice at once. It may not hold up locking, so it gets a moment only.
    pub fn stop(&self, within: Duration) {
        let (server, (done, stopped)) = (self.0.clone(), std::sync::mpsc::channel());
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

fn serve(device: &str, conn: Conn, clients: &Clients, events: &SyncSender<Event>) {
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
