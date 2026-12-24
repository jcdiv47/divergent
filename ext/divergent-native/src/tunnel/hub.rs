//! The hub's tailcat server (docs/architecture/devices.md "The tunnel"): one server whose allowlist is the paired
//! devices' tunnel keys and those of removed devices that haven't heard it, and whose address names the household
//! relay. It carries one service on [`CLIENT_PORT`]: the client protocol, one JSON message per line, each through the hub's gate
//! ([`crate::devices::Hub`]).
//!
//! - **Who connected.** A connection's remote address inside the tunnel is derived from the client's key
//!   ([`tailcat::tunnel_ip`]), so it names one paired device; a connection that names none is dropped.
//! - **Nothing paired, no server.** An empty allowlist would admit anyone holding the address, which an unpaired
//!   device still knows, so the hub runs no server while nothing is paired.
//! - **A removed device only hears that it was.** Its connection is answered with [`crate::devices::farewell`] and closed;
//!   once it says it heard, its key is forgotten. Tailcat can't take a key off a running server, so until the server next
//!   starts such a key still connects, and names no device: it is dropped unanswered.

use std::io::Write;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use zeroize::Zeroizing;

use super::tailcat;
use crate::devices::{Hub, Transport, farewell};

/// The one port the hub serves inside the tunnel: the client protocol.
pub const CLIENT_PORT: u16 = 7331;
/// The longest client message, in bytes.
pub const MAX_LINE: usize = 1 << 20;
/// How long a removed device has to say it heard.
const FAREWELL: Duration = Duration::from_secs(3);
/// What it says.
pub const HEARD: &str = "unpaired-ok";

/// The hub server's identity: kept in the Keychain so its address survives restarts.
#[derive(Clone)]
pub struct HubKeys {
    pub private_key: Zeroizing<String>,
    pub preshared_key: Zeroizing<String>,
    pub public_key: String,
}

impl HubKeys {
    pub fn generate() -> Result<HubKeys, String> {
        let keys = tailcat::generate_keys().map_err(|e| e.to_string())?;
        Ok(HubKeys { private_key: keys.private_key, preshared_key: keys.preshared_key, public_key: keys.public_key })
    }

    pub fn to_json(&self) -> Zeroizing<String> {
        Zeroizing::new(json!({ "private_key": self.private_key.as_str(), "preshared_key": self.preshared_key.as_str(), "public_key": self.public_key }).to_string())
    }

    pub fn from_json(text: &str) -> Option<HubKeys> {
        let value: Value = serde_json::from_str(text).ok()?;
        Some(HubKeys {
            private_key: Zeroizing::new(value["private_key"].as_str()?.to_owned()),
            preshared_key: Zeroizing::new(value["preshared_key"].as_str()?.to_owned()),
            public_key: value["public_key"].as_str()?.to_owned(),
        })
    }
}

/// What reaches the agent: a client message the gate let through.
pub type Deliver = Arc<dyn Fn(String) + Send + Sync>;

struct Running {
    server: Arc<tailcat::Server>,
    address: Zeroizing<String>,
}

/// The hub's tunnel: the server while something is paired, and the connections it accepted.
pub struct HubTunnel {
    hub: &'static Hub,
    keys: HubKeys,
    region: Value,
    deliver: Deliver,
    running: Mutex<Option<Running>>,
}

/// Writes one client's messages on its own thread, so a slow tunnel never holds up the agent.
struct LineWriter {
    lines: Mutex<mpsc::Sender<String>>,
    conn: std::sync::Weak<tailcat::Conn>,
}

impl Transport for LineWriter {
    fn send(&self, text: String) {
        let _ = self.lines.lock().unwrap().send(text);
    }

    fn end(&self) {
        close_soon(self.conn.clone());
    }
}

/// Closes a connection after [`FAREWELL`], unless its device closed it first.
fn close_soon(conn: std::sync::Weak<tailcat::Conn>) {
    std::thread::spawn(move || {
        std::thread::sleep(FAREWELL);
        if let Some(conn) = conn.upgrade() {
            conn.close();
        }
    });
}

fn is_heard(line: &str) -> bool {
    serde_json::from_str::<Value>(line).is_ok_and(|m| m["type"] == HEARD)
}

impl HubTunnel {
    /// The hub's tunnel with `keys`, relaying through `region` (a DERP region in tailcat's JSON). Starts the server
    /// when something is paired.
    pub fn start(hub: &'static Hub, keys: HubKeys, region: Value, deliver: Deliver) -> Result<Arc<HubTunnel>, String> {
        let tunnel = Arc::new(HubTunnel { hub, keys, region, deliver, running: Mutex::new(None) });
        tunnel.restart()?;
        Ok(tunnel)
    }

    /// (Re)starts the server with the paired list as its allowlist. Closing the old server ends its connections.
    pub fn restart(self: &Arc<Self>) -> Result<(), String> {
        let mut running = self.running.lock().unwrap();
        // The old server goes first: tailcat waits for its connections' calls to end as it closes.
        *running = None;
        let allowed = self.hub.allowlist();
        if allowed.is_empty() {
            return Ok(());
        }
        let server = tailcat::Server::new(&json!({
            "key": self.keys.private_key.as_str(),
            "preshared_key": self.keys.preshared_key.as_str(),
            "region": self.region,
            "allowed_clients": allowed,
        }))
        .map_err(|e| e.to_string())?;
        server.start(Duration::from_secs(30)).map_err(|e| e.to_string())?;
        let listener = server.listen_tcp(CLIENT_PORT, Duration::from_secs(10)).map_err(|e| e.to_string())?;
        let (address, _) = server.address().map_err(|e| e.to_string())?;
        let server = Arc::new(server);
        let tunnel = Arc::downgrade(self);
        std::thread::Builder::new()
            .name("divergent-tunnel-accept".into())
            .spawn(move || {
                while let Ok(conn) = listener.accept() {
                    let Some(tunnel) = tunnel.upgrade() else { break };
                    std::thread::spawn(move || tunnel.serve(conn));
                }
            })
            .map_err(|e| e.to_string())?;
        *running = Some(Running { server, address });
        Ok(())
    }

    /// The tunnel address paired devices dial (secret), while the server runs.
    pub fn address(&self) -> Option<Zeroizing<String>> {
        self.running.lock().unwrap().as_ref().map(|r| r.address.clone())
    }

    /// The server's public key, which the relay admits.
    pub fn public_key(&self) -> &str {
        &self.keys.public_key
    }

    /// A device was just paired: allow its key on the running server, or start the server for the first device.
    pub fn allow(self: &Arc<Self>, tunnel_key: &str) -> Result<(), String> {
        let server = self.running.lock().unwrap().as_ref().map(|r| r.server.clone());
        match server {
            Some(server) => server.allow(tunnel_key).map_err(|e| e.to_string()),
            None => self.restart(),
        }
    }

    /// A removed device said it heard: its key is forgotten, and with nothing left to serve the server goes.
    fn heard(self: &Arc<Self>, tunnel_key: &str) {
        if !self.hub.paired.lock().unwrap().heard(tunnel_key) {
            return;
        }
        let tunnel = self.clone();
        // The server waits for its connections as it closes, and this runs on one's thread.
        std::thread::spawn(move || {
            if tunnel.hub.allowlist().is_empty()
                && let Err(error) = tunnel.restart()
            {
                log::warn!("the hub's server couldn't stop: {error}");
            }
            tunnel.hub.removed_heard();
        });
    }

    /// Tells a removed device that it was, and waits a moment for it to say it heard.
    fn say_farewell(self: &Arc<Self>, conn: tailcat::Conn, tunnel_key: &str) {
        let conn = Arc::new(conn);
        close_soon(Arc::downgrade(&conn));
        for line in farewell() {
            if conn.write_within(format!("{line}\n").as_bytes(), FAREWELL).is_err() {
                return;
            }
        }
        // Its hello comes first, unread by anything but this.
        let mut pending = Vec::new();
        let mut buffer = [0u8; 4096];
        while pending.len() <= MAX_LINE {
            match conn.read(&mut buffer) {
                Ok(0) | Err(_) => return,
                Ok(n) => pending.extend_from_slice(&buffer[..n]),
            }
            while let Some(end) = pending.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = pending.drain(..=end).collect();
                if is_heard(&String::from_utf8_lossy(&line)) {
                    return self.heard(tunnel_key);
                }
            }
        }
    }

    /// One connection: matched to its paired device, then read line by line through the gate.
    fn serve(self: &Arc<Self>, conn: tailcat::Conn) {
        let Some(ip) = conn.remote_ip() else { return };
        let (device, removed) = {
            let paired = self.hub.paired.lock().unwrap();
            let device = paired.list().iter().find(|d| tailcat::tunnel_ip(&d.tunnel_key) == Some(ip)).cloned();
            (device, paired.removed().find(|key| tailcat::tunnel_ip(key) == Some(ip)).map(str::to_owned))
        };
        let Some(device) = device else {
            if let Some(key) = removed {
                self.say_farewell(conn, &key);
            }
            return;
        };
        let conn = Arc::new(conn);
        let (sender, receiver) = mpsc::channel::<String>();
        let transport: Arc<dyn Transport> = Arc::new(LineWriter { lines: Mutex::new(sender), conn: Arc::downgrade(&conn) });
        let Ok(id) = self.hub.connect(&device.tunnel_key, transport.clone()) else { return };
        {
            let conn = conn.clone();
            std::thread::spawn(move || {
                for text in receiver {
                    let mut line = Vec::with_capacity(text.len() + 1);
                    let _ = line.write_all(text.as_bytes());
                    line.push(b'\n');
                    if conn.write_all(&line).is_err() {
                        break;
                    }
                }
            });
        }
        let mut pending: Vec<u8> = Vec::new();
        let mut buffer = vec![0u8; 16 * 1024];
        'read: loop {
            let n = match conn.read(&mut buffer) {
                Ok(0) | Err(_) => break,
                Ok(n) => n,
            };
            pending.extend_from_slice(&buffer[..n]);
            while let Some(end) = pending.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = pending.drain(..=end).collect();
                let Ok(text) = std::str::from_utf8(&line[..line.len() - 1]) else { break 'read };
                if is_heard(text) {
                    self.heard(&device.tunnel_key);
                } else if !text.trim().is_empty() {
                    let deliver = self.deliver.clone();
                    self.hub.receive(&id, text, |message| deliver(message));
                }
            }
            if pending.len() > MAX_LINE {
                break;
            }
        }
        // The agent forgets what the device had on screen: a phone that dropped off reads nothing.
        if self.hub.disconnect(&id, &transport) {
            (self.deliver)(json!({ "type": "bye", "client": format!("device:{id}") }).to_string());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tailcat::tests::{derper, in_child, region};
    use super::*;
    use crate::devices::{PROTOCOL_VERSION, Paired};
    use base64::Engine;

    fn approval_key(seed: u8) -> String {
        let key = p256::ecdsa::SigningKey::from_slice(&[seed; 32]).unwrap();
        base64::engine::general_purpose::STANDARD.encode(key.verifying_key().to_sec1_bytes())
    }

    /// A device's side of the client protocol: lines in, lines out.
    struct Device {
        conn: tailcat::Conn,
        pending: Vec<u8>,
        _client: tailcat::Client,
    }

    impl Device {
        fn dial(address: &str, key: &str) -> Result<Device, tailcat::Error> {
            let client = tailcat::Client::new(address, key)?;
            let conn = client.dial_tcp(CLIENT_PORT, Duration::from_secs(30))?;
            Ok(Device { conn, pending: Vec::new(), _client: client })
        }

        fn send(&self, message: Value) {
            self.conn.write_all(format!("{message}\n").as_bytes()).unwrap();
        }

        /// The next line, or None when the hub closed the tunnel.
        fn next(&mut self) -> Option<Value> {
            loop {
                if let Some(end) = self.pending.iter().position(|&b| b == b'\n') {
                    let line: Vec<u8> = self.pending.drain(..=end).collect();
                    return serde_json::from_slice(&line).ok();
                }
                let mut buffer = [0u8; 4096];
                match self.conn.read(&mut buffer) {
                    Ok(0) | Err(_) => return None,
                    Ok(n) => self.pending.extend_from_slice(&buffer[..n]),
                }
            }
        }
    }

    #[test]
    fn a_paired_device_speaks_the_client_protocol_through_the_hub() {
        in_child("tunnel::hub::tests::hub_loopback");
    }

    #[test]
    #[ignore = "runs in a child process (a_paired_device_speaks_the_client_protocol_through_the_hub)"]
    fn hub_loopback() {
        let _derper = derper();
        let phone = tailcat::generate_keys().unwrap();
        let tablet = tailcat::generate_keys().unwrap();
        let hub: &'static Hub = Box::leak(Box::new(Hub::new(Paired::in_memory())));
        let delivered: Arc<Mutex<Vec<Value>>> = Arc::default();
        let deliver: Deliver = {
            let delivered = delivered.clone();
            Arc::new(move |m: String| delivered.lock().unwrap().push(serde_json::from_str(&m).unwrap()))
        };
        let tunnel = HubTunnel::start(hub, HubKeys::generate().unwrap(), region(), deliver).unwrap();
        // Nothing paired: no server, so an address someone kept opens nothing.
        assert!(tunnel.address().is_none());

        let phone_id = hub.paired.lock().unwrap().add("Ana's iPhone", "ios", &phone.public_key, &approval_key(1), None, 0).unwrap().id;
        tunnel.allow(&phone.public_key).unwrap();
        let address = tunnel.address().unwrap();
        let mut device = Device::dial(&address, &phone.private_key).unwrap();
        device.send(json!({ "type": "hello", "protocol": PROTOCOL_VERSION, "device": phone_id, "streamUpdates": true }));
        assert_eq!(device.next().unwrap()["type"], "hello-ok");
        device.send(json!({ "type": "submit", "text": "Hello from the phone", "source": "typed", "requestId": "r1" }));
        device.send(json!({ "type": "connections", "requestId": "r2" }));
        assert_eq!(device.next().unwrap()["requestId"], "r2", "Settings are refused on the tunnel");
        let submitted = delivered.lock().unwrap().iter().find(|m| m["type"] == "submit").cloned().unwrap();
        assert_eq!(submitted["pairedDevice"], phone_id);
        // The agent's reply to the device goes back down its tunnel, and only there.
        assert!(!hub.dispatch(&json!({ "type": "reply", "client": format!("device:{phone_id}"), "requestId": "r1", "ok": true }).to_string()));
        assert_eq!(device.next().unwrap()["requestId"], "r1");

        // A second device is paired while the first stays connected.
        let tablet_id = hub.paired.lock().unwrap().add("iPad", "ios", &tablet.public_key, &approval_key(2), None, 0).unwrap().id;
        tunnel.allow(&tablet.public_key).unwrap();
        let mut second = Device::dial(&address, &tablet.private_key).unwrap();
        second.send(json!({ "type": "hello", "protocol": PROTOCOL_VERSION, "device": tablet_id }));
        assert_eq!(second.next().unwrap()["type"], "hello-ok");

        // Unpairing the phone tells it and ends its tunnel; the tablet's stays open.
        assert!(hub.unpair(&phone_id).unwrap());
        assert_eq!(device.next().unwrap()["type"], "unpaired");
        assert_eq!(device.next().unwrap()["type"], "refused");
        let started = std::time::Instant::now();
        assert!(device.next().is_none(), "the hub closes a tunnel whose device says nothing");
        assert!(started.elapsed() < Duration::from_secs(6));
        let gone = || delivered.lock().unwrap().iter().any(|m| m["type"] == "bye" && m["client"] == format!("device:{phone_id}"));
        assert!((0..100).any(|_| gone() || { std::thread::sleep(Duration::from_millis(20)); false }), "the agent hears that the phone went");
        second.send(json!({ "type": "ping" }));
        assert_eq!(second.next().unwrap()["type"], "pong");

        // It didn't say it heard, so it is told again when it comes back, also once the Mac's app started anew. What it
        // sends reaches nobody.
        tunnel.restart().unwrap();
        assert_eq!(tunnel.address().unwrap().as_str(), address.as_str(), "the address survives the restart");
        let before = delivered.lock().unwrap().len();
        let mut back = Device::dial(&address, &phone.private_key).unwrap();
        back.send(json!({ "type": "hello", "protocol": PROTOCOL_VERSION, "device": phone_id }));
        back.send(json!({ "type": "submit", "text": "Still here?", "source": "typed", "requestId": "r9" }));
        assert_eq!(back.next().unwrap()["type"], "unpaired");
        back.send(json!({ "type": HEARD }));
        assert!((0..100).any(|_| hub.allowlist() == [tablet.public_key.clone()] || { std::thread::sleep(Duration::from_millis(20)); false }), "a key whose device heard is forgotten");
        assert_eq!(delivered.lock().unwrap().len(), before);
        drop(back);
        // From then on the key opens nothing.
        let mut again = Device::dial(&address, &phone.private_key).unwrap();
        assert!(again.next().is_none());
        tunnel.restart().unwrap();
        assert!(Device::dial(&address, &phone.private_key).is_err());
        // The tablet reconnects to the same address.
        let mut again = Device::dial(&address, &tablet.private_key).unwrap();
        again.send(json!({ "type": "hello", "protocol": PROTOCOL_VERSION, "device": tablet_id }));
        assert_eq!(again.next().unwrap()["type"], "hello-ok");
        drop(tunnel);
    }
}
