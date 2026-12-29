//! Adding a device (docs/architecture/devices.md "Adding a device"). For ten minutes the space has a second tunnel with
//! keys of its own, which lets in one key: the one in the code that a device of the space shows. The new device sends its
//! public keys through it, and the space passes them to the device that shows the code. That one has the roster entry
//! signed and the space key sealed; the space checks the entry like any other and tells the new device where it is.
//!
//! The space decides nothing here. It doesn't have the code's secret, with which the two devices check each other.
//!
//! A space without a device shows the code itself, on the server's terminal ([`Shows::Server`]): whoever has it is the
//! first device, and signs itself in. So does a space whose devices were reset ([`Recover`]): whoever has that code learns
//! the list of devices and the space key as it is sealed to the recovery code, and gets in only by signing with that.

use std::sync::Arc;
use std::sync::mpsc::SyncSender;
use std::time::Duration;

use divergent_roster::RECOVERY;
use divergent_roster::pair::{Code, FIRST};
use divergent_tunnel::{Conn, Server, generate_keys};
use serde_json::{Value, json};
use zeroize::Zeroizing;

use crate::Event;
use crate::devices::{From, Session};
use crate::lines::Lines;

/// The one port of the one-time tunnel.
const PORT: u16 = 7332;
const LIFETIME: Duration = Duration::from_secs(10 * 60);
const WRITE_WITHIN: Duration = Duration::from_secs(10);
/// More than a device's public keys take.
const LONGEST: usize = 8 << 10;

/// What happens while a pairing runs, with its number: what comes for an earlier one is dropped.
pub enum Step {
    /// A connection through the one-time tunnel, and the one line it says.
    Join(Zeroizing<Vec<u8>>, Arc<Conn>),
    Expired,
}

struct Joining {
    device: Value,
    proof: String,
    conn: Arc<Conn>,
    /// What it was told, once it was accepted: it may ask again when its connection broke.
    told: Option<String>,
}

/// Who shows the code.
pub enum Shows {
    Device(Arc<Session>),
    /// The code, once the tunnel for it is there, and what a device that has a recovery code is told.
    Server(Option<Code>, Option<Recover>),
}

/// What a device needs to sign itself in with the recovery code.
pub struct Recover {
    /// The space's ID.
    pub space: String,
    pub entries: Vec<Value>,
    pub sealed: Vec<String>,
}

/// What came with a code that a server shows: the entry with which the device signed itself in.
pub struct First {
    pub entry: Value,
    pub name: Value,
}

pub struct Pairing {
    pub number: u64,
    by: Shows,
    server: Server,
    keys: [String; 2],
    joining: Option<Joining>,
}

impl Pairing {
    /// Starts one. Resolves what the device that asked makes the code from, or the server's code as a link.
    pub fn start(number: u64, mut by: Shows, region: &Value, events: &SyncSender<Event>) -> Result<(Pairing, Value), String> {
        let (own, client) = (generate_keys().map_err(|e| e.to_string())?, generate_keys().map_err(|e| e.to_string())?);
        let config = json!({ "key": own.private_key.as_str(), "preshared_key": own.preshared_key.as_str(), "region": region, "allowed_clients": [client.public_key] });
        let server = Server::new(&config).map_err(|e| e.to_string())?;
        server.start(Duration::from_secs(30)).map_err(|e| e.to_string())?;
        let listener = server.listen_tcp(PORT, Duration::from_secs(10)).map_err(|e| e.to_string())?;
        let (address, _) = server.address().map_err(|e| e.to_string())?;
        let accepted = events.clone();
        std::thread::spawn(move || {
            while let Ok(conn) = listener.accept() {
                let (conn, events) = (Arc::new(conn), accepted.clone());
                std::thread::spawn(move || {
                    if let Some(line) = Lines::new(Reader(conn.clone())).next() {
                        let _ = events.send(Event::Pairing(number, Step::Join(line, conn)));
                    }
                });
            }
        });
        let events = events.clone();
        std::thread::spawn(move || {
            std::thread::sleep(LIFETIME);
            let _ = events.send(Event::Pairing(number, Step::Expired));
        });
        if let Shows::Server(code, recover) = &mut by {
            let made = match recover {
                Some(recover) => Code::new(&address, &client.private_key, &recover.space).map(Code::recovering),
                None => Code::new(&address, &client.private_key, FIRST),
            };
            let made = made.ok_or("A code can't be made.")?;
            let link = json!({ "type": "pair-code", "link": made.link().as_str() });
            *code = Some(made);
            return Ok((Pairing { number, by, server, keys: [own.public_key, client.public_key], joining: None }, link));
        }
        let ready = json!({ "type": "pair-ready", "address": address.as_str(), "clientKey": client.private_key.as_str(), "seconds": LIFETIME.as_secs() });
        Ok((Pairing { number, by, server, keys: [own.public_key, client.public_key], joining: None }, ready))
    }

    /// The keys the relay has to admit while this runs.
    pub fn keys(&self) -> &[String] {
        &self.keys
    }

    pub fn is_by(&self, from: &From) -> bool {
        matches!((from, &self.by), (From::Device(session), Shows::Device(by)) if session.device() == by.device())
    }

    /// Whether the connection that ended leaves nobody to answer the new device.
    pub fn is_left_by(&self, gone: &Arc<Session>) -> bool {
        matches!(&self.by, Shows::Device(by) if Arc::ptr_eq(by, gone)) && self.joining.as_ref().is_none_or(|joining| joining.told.is_none())
    }

    /// Whether this device came with it, and has all it needs.
    pub fn brought(&self, device: &str) -> bool {
        self.joining.as_ref().is_some_and(|joining| joining.told.is_some() && joining.device["id"] == device)
    }

    pub fn is_servers(&self) -> bool {
        matches!(self.by, Shows::Server(..))
    }

    pub fn recovers(&self) -> bool {
        matches!(self.by, Shows::Server(_, Some(_)))
    }

    /// The entry a device signed itself in with didn't count, so the next may try.
    pub fn refused(&mut self) {
        if let Some(joining) = self.joining.take() {
            refuse(joining.conn);
        }
    }

    /// A device came with the code. The first one is the only one, but it may come back. Resolves what a space without a
    /// device has to do for it.
    pub fn join(&mut self, line: &[u8], conn: Arc<Conn>) -> Option<First> {
        let message: Value = if line.len() > LONGEST { Value::Null } else { serde_json::from_slice(line).unwrap_or_default() };
        let (device, Some(proof)) = (&message["device"], message["proof"].as_str()) else { return refuse(conn) };
        if let (Shows::Server(Some(code), recover), None) = (&self.by, &self.joining) {
            // Here the space has the secret, and checks for itself.
            if proof != code.proof(device) {
                return refuse(conn);
            }
            if let (Some(recover), true) = (recover, message["type"] == "recover") {
                tell(conn, json!({ "type": "recovering", "entries": recover.entries, "sealed": recover.sealed }).to_string());
                return None;
            }
            let entry = &message["entry"];
            let its_own = if recover.is_some() { entry["op"] == "add" && entry["by"] == RECOVERY } else { entry["op"] == "first" };
            if entry["device"] != *device || !its_own {
                return refuse(conn);
            }
            self.joining = Some(Joining { device: device.clone(), proof: proof.into(), conn, told: None });
            return Some(First { entry: message["entry"].clone(), name: device["name"].clone() });
        }
        if message["type"] != "join" || !device.is_object() {
            return refuse(conn);
        }
        match &mut self.joining {
            None => {
                if let Shows::Device(by) = &self.by {
                    by.send(json!({ "type": "pair-request", "device": device, "proof": proof }).to_string());
                }
                self.joining = Some(Joining { device: device.clone(), proof: proof.into(), conn, told: None });
            }
            Some(joining) if joining.device == *device && joining.proof == proof => {
                joining.conn = conn;
                if let Some(told) = &joining.told {
                    tell(joining.conn.clone(), told.clone());
                }
            }
            Some(_) => return refuse(conn),
        }
        None
    }

    /// Whether this entry adds the device that came, and nothing else.
    pub fn is_for(&self, entry: &Value) -> bool {
        self.joining.as_ref().is_some_and(|joining| entry["op"] == "add" && entry["device"] == joining.device)
    }

    /// The device is on the roster: it hears where the space is, who else is on the list, and gets the space key as the
    /// other device sealed it.
    pub fn accepted(&mut self, address: &str, entries: &[Value], sealed: &Value) {
        if let Some(joining) = &mut self.joining {
            let told = json!({ "type": "joined", "address": address, "entries": entries, "sealed": sealed }).to_string();
            joining.told = Some(told.clone());
            tell(joining.conn.clone(), told);
        }
    }

    /// Ends it. A device that waits hears that it wasn't added, and the one with the code, if it doesn't know, that the
    /// code is spent.
    pub fn end(self, say: bool) {
        if let (true, Shows::Device(by)) = (say, &self.by) {
            by.send(json!({ "type": "pair-ended" }).to_string());
        }
        std::thread::spawn(move || {
            if let Some(joining) = self.joining.filter(|joining| joining.told.is_none()) {
                let _ = joining.conn.write_within(REFUSED, WRITE_WITHIN);
            }
            // What was written needs a moment before the tunnel goes.
            std::thread::sleep(Duration::from_secs(1));
            drop(self.server);
        });
    }
}

const REFUSED: &[u8] = b"{\"type\":\"refused\"}\n";

fn refuse(conn: Arc<Conn>) -> Option<First> {
    std::thread::spawn(move || {
        let _ = conn.write_within(REFUSED, WRITE_WITHIN);
        std::thread::sleep(Duration::from_secs(1));
    });
    None
}

fn tell(conn: Arc<Conn>, line: String) {
    std::thread::spawn(move || conn.write_within(format!("{line}\n").as_bytes(), WRITE_WITHIN));
}

struct Reader(Arc<Conn>);

impl std::io::Read for Reader {
    fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
        self.0.read(to).map_err(|e| std::io::Error::other(e.to_string()))
    }
}
