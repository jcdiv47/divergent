//! A paired device's side (docs/architecture/devices.md "Pairing", "Using a hub's bots", "Approvals from a paired
//! device"): its tunnel key and the hub's address in the Keychain, its approval key, the tunnel to the hub, and Allow
//! signed with the approval key.
//!
//! - **The approval key** lives in the Secure Enclave on an iPhone or iPad, and only Face ID, Touch ID or the
//!   passcode releases a signature. The Simulator has no Secure Enclave: there, and in the Mac's tests, a software key
//!   stands in and asks for device authentication before it signs.
//! - **A lost tunnel is noticed.** A hub that quits, sleeps or loses its network says no goodbye, and the tunnel reports
//!   nothing: a hub that has been quiet is asked whether it is there, and one that doesn't answer is gone.
//! - **Nothing is kept.** Messages from the hub go to the UI as they come; the device stores only how to reach the hub.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};
use zeroize::Zeroizing;

use super::hub::CLIENT_PORT;
use super::tailcat;
use crate::devices::{PROTOCOL_VERSION, signed_bytes};

/// How many ticks a hub may be quiet before it is asked whether it is there, and before it counts as gone. They are
/// counted while the app runs: one that iOS suspended asks again before it gives up.
const TICK: Duration = Duration::from_millis(if cfg!(test) { 300 } else { 1000 });
const ASK_AFTER: u32 = 5;
const GONE_AFTER: u32 = 12;

/// What signs Allow on this device.
pub trait Approver: Send + Sync {
    /// The public key, SEC1 bytes in base64, as the hub stores it.
    fn public_key(&self) -> String;
    /// Signs `bytes` (ECDSA P-256, SHA-256, DER), after the owner authenticated; an error when they didn't.
    fn sign(&self, bytes: &[u8], reason: &str) -> Result<Vec<u8>, String>;
}

/// A software approval key, for the Simulator and tests: `authenticate` must pass before each signature.
pub struct SoftwareApprover {
    key: p256::ecdsa::SigningKey,
    authenticate: Box<dyn Fn(&str) -> bool + Send + Sync>,
}

impl SoftwareApprover {
    pub fn new(secret: &[u8; 32], authenticate: Box<dyn Fn(&str) -> bool + Send + Sync>) -> Result<SoftwareApprover, String> {
        let key = p256::ecdsa::SigningKey::from_slice(secret).map_err(|e| e.to_string())?;
        Ok(SoftwareApprover { key, authenticate })
    }
}

impl Approver for SoftwareApprover {
    fn public_key(&self) -> String {
        STANDARD.encode(self.key.verifying_key().to_sec1_bytes())
    }

    fn sign(&self, bytes: &[u8], reason: &str) -> Result<Vec<u8>, String> {
        use p256::ecdsa::signature::Signer;
        if !(self.authenticate)(reason) {
            return Err("Authentication was cancelled".into());
        }
        let signature: p256::ecdsa::Signature = self.key.sign(bytes);
        Ok(signature.to_der().as_bytes().to_vec())
    }
}

/// The approval key in the Secure Enclave: made at pairing, usable only with the owner present.
#[cfg(all(target_os = "ios", not(target_abi = "sim")))]
pub mod enclave {
    use security_framework::access_control::{ProtectionMode, SecAccessControl};
    use security_framework::item::{ItemClass, ItemSearchOptions, Reference, SearchResult};
    use security_framework::key::{Algorithm, GenerateKeyOptions, KeyType, SecKey, Token};
    use security_framework::passwords_options::AccessControlOptions;

    use super::{Approver, STANDARD};
    use base64::Engine;

    pub struct EnclaveApprover(SecKey);

    // SAFETY: SecKey references may be used from any thread.
    unsafe impl Send for EnclaveApprover {}
    unsafe impl Sync for EnclaveApprover {}

    impl EnclaveApprover {
        /// The key a Mac hub knows, and the one a space does: each goes when this device leaves what it is for.
        pub const HUB: &str = "dev.divergent.app.approval-key";
        pub const SPACE: &str = "dev.divergent.app.space-approval-key";

        /// The key made at pairing, or a new one.
        pub fn load_or_create(label: &str) -> Result<EnclaveApprover, String> {
            if let Ok(found) = ItemSearchOptions::new().class(ItemClass::key()).label(label).load_refs(true).search() {
                for result in found {
                    if let SearchResult::Ref(Reference::Key(key)) = result {
                        return Ok(EnclaveApprover(key));
                    }
                }
            }
            // Only on this device, only while a passcode is set, and only with the owner present.
            let flags = (AccessControlOptions::PRIVATE_KEY_USAGE | AccessControlOptions::USER_PRESENCE).bits();
            let access = SecAccessControl::create_with_protection(Some(ProtectionMode::AccessibleWhenPasscodeSetThisDeviceOnly), flags).map_err(|e| e.to_string())?;
            let mut options = GenerateKeyOptions::default();
            options.set_key_type(KeyType::ec_sec_prime_random()).set_size_in_bits(256).set_token(Token::SecureEnclave).set_label(label).set_access_control(access);
            SecKey::new(&options).map(EnclaveApprover).map_err(|e| e.to_string())
        }

        /// Unpairing deletes it.
        pub fn delete(self) {
            let _ = self.0.delete();
        }

        pub fn delete_all(label: &str) {
            for result in ItemSearchOptions::new().class(ItemClass::key()).label(label).load_refs(true).search().into_iter().flatten() {
                if let SearchResult::Ref(Reference::Key(key)) = result {
                    let _ = key.delete();
                }
            }
        }
    }

    impl Approver for EnclaveApprover {
        fn public_key(&self) -> String {
            let point = self.0.public_key().and_then(|k| k.external_representation()).map(|d| d.to_vec()).unwrap_or_default();
            STANDARD.encode(point)
        }

        fn sign(&self, bytes: &[u8], _reason: &str) -> Result<Vec<u8>, String> {
            // The Secure Enclave asks for Face ID, Touch ID or the passcode itself before it signs.
            self.0.create_signature(Algorithm::ECDSASignatureMessageX962SHA256, bytes).map_err(|_| "Authentication was cancelled".to_owned())
        }
    }
}

/// What stands in where nothing is ever allowed: telling a hub this device left it.
struct NoApprover;

impl Approver for NoApprover {
    fn public_key(&self) -> String {
        String::new()
    }

    fn sign(&self, _bytes: &[u8], _reason: &str) -> Result<Vec<u8>, String> {
        Err("Not paired.".into())
    }
}

/// How this device reaches its hub: kept as plain data (names and IDs) beside the Keychain's secrets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubLink {
    pub hub_id: String,
    pub hub_name: String,
    pub device_id: String,
    pub relay: String,
}

impl HubLink {
    pub fn to_json(&self) -> Value {
        json!({ "hubId": self.hub_id, "hubName": self.hub_name, "deviceId": self.device_id, "relay": self.relay })
    }

    pub fn from_json(value: &Value) -> Option<HubLink> {
        Some(HubLink {
            hub_id: value["hubId"].as_str()?.to_owned(),
            hub_name: value["hubName"].as_str()?.to_owned(),
            device_id: value["deviceId"].as_str()?.to_owned(),
            relay: value["relay"].as_str()?.to_owned(),
        })
    }
}

/// The secrets a paired device keeps in its Keychain: its tunnel key, and the hub's address.
pub struct LinkSecrets {
    pub tunnel_private_key: Zeroizing<String>,
    pub address: Zeroizing<String>,
}

/// The connection's state, for the bot menu and the composer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reach {
    Connecting,
    Connected,
    /// The hub couldn't be reached, or it refused this device, with why, and when it was last seen (seconds).
    Unreachable(String, Option<u64>),
    /// The hub runs another protocol version: which app to update.
    Mismatch(String),
}

/// How the hub can be reached, and by which connection: one that ended says nothing about the one after it.
struct Status {
    reach: Reach,
    connection: u64,
}

impl Status {
    /// What connection `mine` found out, unless another took its place.
    fn set(&mut self, mine: u64, reach: Reach) {
        if self.connection == mine {
            self.reach = reach;
        }
    }
}

type Open = Option<(Arc<tailcat::Conn>, Arc<tailcat::Client>)>;

/// What was written last is on its way before the tunnel goes.
pub const LAST_WORD: Duration = Duration::from_millis(300);

/// The tunnel to the hub: one connection at a time, its messages handed to `on_message`.
pub struct DeviceClient {
    link: HubLink,
    approver: Arc<dyn Approver>,
    conn: Arc<Mutex<Open>>,
    status: Arc<Mutex<Status>>,
    last_seen: Arc<Mutex<Option<u64>>>,
    /// The hub said this device isn't paired any more, asked or not.
    unpaired: Arc<AtomicBool>,
    /// This device is the one unpairing: the hub saying so is the answer, not news.
    leaving: Arc<AtomicBool>,
    /// Closed for good: a dial still under way opens nothing.
    closed: AtomicBool,
    on_unpaired: Arc<Mutex<Option<Arc<dyn Fn() + Send + Sync>>>>,
    /// This installation's ID, which the hub notes for the next time it pairs.
    install: Option<String>,
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

impl DeviceClient {
    pub fn new(link: HubLink, approver: Arc<dyn Approver>) -> DeviceClient {
        DeviceClient {
            link,
            approver,
            conn: Arc::default(),
            status: Arc::new(Mutex::new(Status { reach: Reach::Connecting, connection: 0 })),
            last_seen: Arc::new(Mutex::new(None)),
            unpaired: Arc::default(),
            leaving: Arc::default(),
            closed: AtomicBool::new(false),
            on_unpaired: Arc::default(),
            install: None,
        }
    }

    /// Says `install` to the hub, and calls `on_unpaired` when the hub removed this device. That runs on the thread that
    /// reads the tunnel, so it must not close this client itself.
    pub fn for_app(mut self, install: String, on_unpaired: Arc<dyn Fn() + Send + Sync>) -> DeviceClient {
        self.install = Some(install);
        self.on_unpaired = Arc::new(Mutex::new(Some(on_unpaired)));
        self
    }

    /// Tells the hub behind `link` that this device left it, over a tunnel of its own. Resolves whether the hub knows,
    /// from this or because it had removed the device itself. Blocks.
    pub fn say_goodbye(link: HubLink, secrets: &LinkSecrets, dial: Duration) -> bool {
        let client = DeviceClient::new(link, Arc::new(NoApprover));
        client.leaving.store(true, Ordering::SeqCst);
        if client.connect(secrets, dial, Arc::new(|_| {}), Arc::new(|| {})).is_err() {
            return false;
        }
        let until = std::time::Instant::now() + Duration::from_secs(8);
        while client.reach() == Reach::Connecting && !client.unpaired.load(Ordering::SeqCst) && std::time::Instant::now() < until {
            std::thread::sleep(Duration::from_millis(50));
        }
        let told = client.unpaired.load(Ordering::SeqCst) || (client.reach() == Reach::Connected && client.tell_hub_unpaired(Duration::from_secs(4)));
        if told {
            std::thread::sleep(LAST_WORD);
        }
        client.close();
        told
    }

    pub fn link(&self) -> &HubLink {
        &self.link
    }

    pub fn reach(&self) -> Reach {
        self.status.lock().unwrap().reach.clone()
    }

    /// Opens the tunnel, says hello, and reads the hub's messages on a thread until the tunnel ends, which `on_gone`
    /// hears after the last of them. Blocks while dialing.
    pub fn connect(&self, secrets: &LinkSecrets, dial: Duration, on_message: Arc<dyn Fn(Value) + Send + Sync>, on_gone: Arc<dyn Fn() + Send + Sync>) -> Result<(), String> {
        let mine = {
            let mut status = self.status.lock().unwrap();
            *status = Status { reach: Reach::Connecting, connection: status.connection + 1 };
            status.connection
        };
        let fail = |why: &str| {
            let seen = *self.last_seen.lock().unwrap();
            self.status.lock().unwrap().set(mine, Reach::Unreachable(why.to_owned(), seen));
            why.to_owned()
        };
        let client = Arc::new(tailcat::Client::new(&secrets.address, &secrets.tunnel_private_key).map_err(|_| fail("This device's link to the Mac is damaged. Unpair and pair again."))?);
        let conn = Arc::new(client.dial_tcp(CLIENT_PORT, dial).map_err(|_| fail(&format!("{} can't be reached.", self.link.hub_name)))?);
        let mut hello = json!({ "type": "hello", "protocol": PROTOCOL_VERSION, "device": self.link.device_id, "streamUpdates": true });
        if let Some(install) = &self.install {
            hello["install"] = Value::String(install.clone());
        }
        conn.write_all(format!("{hello}\n").as_bytes()).map_err(|_| fail(&format!("{} can't be reached.", self.link.hub_name)))?;
        // The connection before it closes only once the lock is free: closing waits for its reader.
        let before = {
            let mut open = self.conn.lock().unwrap();
            if self.closed.load(Ordering::SeqCst) {
                return Err("Not paired.".into());
            }
            open.replace((conn.clone(), client))
        };
        drop(before);
        let quiet = Arc::new(AtomicU32::new(0));
        self.watch(&conn, quiet.clone())?;
        let status = self.status.clone();
        let last_seen = self.last_seen.clone();
        let unpaired = self.unpaired.clone();
        let leaving = self.leaving.clone();
        let on_unpaired = self.on_unpaired.clone();
        let hub_name = self.link.hub_name.clone();
        std::thread::Builder::new()
            .name("divergent-hub-link".into())
            .spawn(move || {
                let mut pending = Vec::new();
                let mut buffer = vec![0u8; 64 * 1024];
                loop {
                    let n = match conn.read(&mut buffer) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => n,
                    };
                    quiet.store(0, Ordering::SeqCst);
                    *last_seen.lock().unwrap() = Some(now());
                    pending.extend_from_slice(&buffer[..n]);
                    while let Some(end) = pending.iter().position(|&b| b == b'\n') {
                        let line: Vec<u8> = pending.drain(..=end).collect();
                        let Ok(message) = serde_json::from_slice::<Value>(&line) else { continue };
                        match message["type"].as_str() {
                            Some("hello-ok") => status.lock().unwrap().set(mine, Reach::Connected),
                            Some("pong") => {}
                            Some("version-mismatch") => {
                                let update = message["update"].as_str().unwrap_or("Divergent").to_owned();
                                status.lock().unwrap().set(mine, Reach::Mismatch(format!("Update Divergent on {update} so both run the same version.")));
                            }
                            Some("unpaired") => {
                                // Said before anyone acts on it, for that closes the tunnel.
                                let _ = conn.write_within(format!("{{\"type\":\"{}\"}}\n", super::hub::HEARD).as_bytes(), Duration::from_secs(2));
                                let news = !unpaired.swap(true, Ordering::SeqCst) && !leaving.load(Ordering::SeqCst);
                                let on_unpaired = on_unpaired.lock().unwrap().clone().filter(|_| news);
                                if let Some(on_unpaired) = on_unpaired {
                                    on_unpaired();
                                }
                            }
                            Some("refused") => {
                                status.lock().unwrap().set(mine, Reach::Unreachable(message["error"].as_str().unwrap_or("The Mac refused this device.").to_owned(), Some(now())));
                            }
                            _ => on_message(message),
                        }
                    }
                    if pending.len() > super::hub::MAX_LINE {
                        break;
                    }
                }
                {
                    let mut status = status.lock().unwrap();
                    if status.connection != mine {
                        return;
                    }
                    if matches!(status.reach, Reach::Connected | Reach::Connecting) {
                        status.reach = Reach::Unreachable(format!("{hub_name} can't be reached."), *last_seen.lock().unwrap());
                    }
                }
                on_gone();
            })
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Closes `conn` once the hub is gone: nothing came from it for a while, not even the answer to a `ping`. `quiet`
    /// counts the ticks since something did.
    fn watch(&self, conn: &Arc<tailcat::Conn>, quiet: Arc<AtomicU32>) -> Result<(), String> {
        let watched = Arc::downgrade(conn);
        let open = Arc::downgrade(&self.conn);
        std::thread::Builder::new()
            .name("divergent-hub-watch".into())
            .spawn(move || {
                let mut before = SystemTime::now();
                loop {
                    std::thread::sleep(TICK);
                    let Some(conn) = watched.upgrade() else { return };
                    let slept = before.elapsed().unwrap_or_default() > TICK * ASK_AFTER;
                    before = SystemTime::now();
                    // Back from being suspended: ask now, and give the network time to come back.
                    if slept {
                        quiet.store(ASK_AFTER, Ordering::SeqCst);
                    }
                    let ticks = if slept { ASK_AFTER } else { quiet.fetch_add(1, Ordering::SeqCst) + 1 };
                    let gone = ticks >= GONE_AFTER || (ticks == ASK_AFTER && conn.write_within(b"{\"type\":\"ping\"}\n", Duration::from_secs(2)).is_err());
                    if !gone {
                        continue;
                    }
                    // Its reader hears the end as the client closes. A connection that took its place stays.
                    let Some(open) = open.upgrade() else { return };
                    let closing = {
                        let mut open = open.lock().unwrap();
                        if open.as_ref().is_some_and(|(c, _)| Arc::ptr_eq(c, &conn)) { open.take() } else { None }
                    };
                    drop(closing);
                    return;
                }
            })
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    fn write(&self, message: &Value) -> Result<(), String> {
        let conn = self.conn.lock().unwrap().as_ref().map(|(c, _)| c.clone()).ok_or_else(|| format!("{} can't be reached.", self.link.hub_name))?;
        conn.write_all(format!("{message}\n").as_bytes()).map_err(|_| format!("{} can't be reached.", self.link.hub_name))
    }

    /// Sends a client message to the hub. A claim of authentication is dropped: only a signature counts there.
    pub fn send(&self, mut message: Value) -> Result<(), String> {
        if let Some(object) = message.as_object_mut() {
            object.remove("authenticated");
            object.remove("signature");
        }
        self.write(&message)
    }

    /// Allow on an approval, or a confirmation: signed with the approval key after the owner authenticated. The
    /// signature covers the command (inside `bot-request`, the command it carries), the request ID and the hub's ID.
    pub fn send_signed(&self, mut message: Value, reason: &str) -> Result<bool, String> {
        let request_id = message["requestId"].as_str().filter(|r| !r.is_empty()).ok_or("A signed message needs a request ID.")?.to_owned();
        if let Some(object) = message.as_object_mut() {
            object.remove("authenticated");
            object.remove("signature");
        }
        let command = if message["type"] == "bot-request" { message["command"].clone() } else { message.clone() };
        let signature = match self.approver.sign(&signed_bytes(&self.link.hub_id, &request_id, &command), reason) {
            Ok(signature) => signature,
            Err(_) => return Ok(false),
        };
        message["signature"] = Value::String(STANDARD.encode(signature));
        self.write(&message)?;
        Ok(true)
    }

    /// Unpair from <Mac name>: asks the hub to unpair this device and waits up to `wait` for its answer. Resolves
    /// whether the hub was told; the tunnel must be open.
    pub fn tell_hub_unpaired(&self, wait: Duration) -> bool {
        self.leaving.store(true, Ordering::SeqCst);
        if self.write(&json!({ "type": "unpair" })).is_err() {
            return false;
        }
        let until = std::time::Instant::now() + wait;
        while std::time::Instant::now() < until {
            if self.unpaired.load(Ordering::SeqCst) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        false
    }

    /// Closes the tunnel: this device no longer reaches the hub.
    pub fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        let open = self.conn.lock().unwrap().take();
        drop(open);
        self.status.lock().unwrap().reach = Reach::Unreachable("Not paired.".into(), None);
    }
}

/// Where a device keeps its link to its hub (plain data; the secrets are in the Keychain).
pub fn link_file(tenant: &std::path::Path) -> PathBuf {
    tenant.join("hub-link.json")
}

#[cfg(test)]
mod tests {
    use super::super::hub::{Deliver, HubKeys, HubTunnel};
    use super::super::pairing::{self, Pairing, State, Welcome};
    use super::super::tailcat::tests::{derper, in_child, region};
    use super::*;
    use crate::devices::{Hub, Paired};

    #[test]
    fn a_paired_device_opens_the_hub_and_signs_allow() {
        in_child("tunnel::device::tests::device_loopback");
    }

    #[test]
    #[ignore = "runs in a child process (a_paired_device_opens_the_hub_and_signs_allow)"]
    fn device_loopback() {
        let _derper = derper();
        let hub: &'static Hub = Box::leak(Box::new(Hub::new(Paired::in_memory())));
        let delivered: Arc<Mutex<Vec<Value>>> = Arc::default();
        let deliver: Deliver = {
            let delivered = delivered.clone();
            Arc::new(move |m: String| delivered.lock().unwrap().push(serde_json::from_str(&m).unwrap()))
        };
        let tunnel = HubTunnel::start(hub, HubKeys::generate().unwrap(), region(), deliver).unwrap();
        let (pairing, code) = {
            let tunnel = tunnel.clone();
            Pairing::start("relay.example.com", &region(), |_| Ok(()), |_| Ok(None), move |request| {
                let device = hub.paired.lock().unwrap().add(&request.name, &request.platform, &request.tunnel_key, &request.approval_key, None, 0)?;
                tunnel.allow(&request.tunnel_key)?;
                Ok(Welcome { hub_id: hub.paired.lock().unwrap().hub_id().to_owned(), hub_name: "Studio".into(), device_id: device.id, address: tunnel.address().unwrap() })
            })
            .unwrap()
        };
        // The device makes its keys and pairs; the owner authenticates once per Allow.
        let allowed = Arc::new(Mutex::new(true));
        let approver: Arc<dyn Approver> = {
            let allowed = allowed.clone();
            Arc::new(SoftwareApprover::new(&[5; 32], Box::new(move |_| *allowed.lock().unwrap())).unwrap())
        };
        let tunnel_keys = tailcat::generate_keys().unwrap();
        let joining = {
            let link = code.link();
            let tunnel_key = tunnel_keys.public_key.clone();
            let approval_key = approver.public_key();
            std::thread::spawn(move || pairing::join(&pairing::Code::parse(&link).unwrap(), "Ana's iPhone", "ios", &tunnel_key, &approval_key, "installation-0001", |_| {}))
        };
        assert!(matches!(pairing.wait_change(Duration::from_secs(40)), State::Confirm(_)));
        pairing.accept();
        let joined = joining.join().unwrap().unwrap();
        let link = HubLink { hub_id: joined.hub_id, hub_name: joined.hub_name, device_id: joined.device_id, relay: "relay.example.com".into() };
        let secrets = LinkSecrets { tunnel_private_key: tunnel_keys.private_key, address: joined.address };

        let news = Arc::new(AtomicU32::new(0));
        let client = DeviceClient::new(link.clone(), approver).for_app("installation-0001".into(), {
            let news = news.clone();
            Arc::new(move || {
                news.fetch_add(1, Ordering::SeqCst);
            })
        });
        let received: Arc<Mutex<Vec<Value>>> = Arc::default();
        let on_message: Arc<dyn Fn(Value) + Send + Sync> = {
            let received = received.clone();
            Arc::new(move |m| received.lock().unwrap().push(m))
        };
        client.connect(&secrets, Duration::from_secs(30), on_message, Arc::new(|| {})).unwrap();
        let wait = |what: &dyn Fn() -> bool| {
            for _ in 0..200 {
                if what() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            panic!("timed out");
        };
        wait(&|| client.reach() == Reach::Connected);

        // A claimed authentication is dropped on the way; a signed Allow arrives authenticated.
        client.send(json!({ "type": "approval", "id": "p1", "key": "k1", "allow": true, "always": false, "requestId": "r1", "authenticated": true })).unwrap();
        let ok = client.send_signed(json!({ "type": "approval", "id": "p1", "key": "k1", "allow": true, "always": false, "requestId": "r2" }), "Allow").unwrap();
        assert!(ok);
        wait(&|| delivered.lock().unwrap().iter().any(|m| m["requestId"] == "r2"));
        let got = delivered.lock().unwrap().iter().find(|m| m["requestId"] == "r2").cloned().unwrap();
        assert_eq!(got["authenticated"], true);
        assert!(!delivered.lock().unwrap().iter().any(|m| m["requestId"] == "r1"), "the unsigned Allow never reached the agent");
        // Cancelling authentication sends nothing.
        *allowed.lock().unwrap() = false;
        assert!(!client.send_signed(json!({ "type": "approval", "id": "p2", "key": "k2", "allow": true, "always": false, "requestId": "r3" }), "Allow").unwrap());

        // The hub's replies come back to this device.
        hub.dispatch(&json!({ "type": "reply", "client": format!("device:{}", link.device_id), "requestId": "r2", "ok": true }).to_string());
        wait(&|| received.lock().unwrap().iter().any(|m| m["requestId"] == "r2"));

        // Unpaired on the hub: the device hears it, once, and the hub knows that it did and stops its server.
        hub.unpair(&link.device_id).unwrap();
        wait(&|| news.load(Ordering::SeqCst) == 1);
        wait(&|| tunnel.address().is_none());
        assert!(matches!(client.reach(), Reach::Unreachable(..)));
        assert_eq!(news.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_device_that_was_away_hears_that_it_was_unpaired_and_a_hub_that_was_away_is_told() {
        in_child("tunnel::device::tests::told_later");
    }

    #[test]
    #[ignore = "runs in a child process (a_device_that_was_away_hears_that_it_was_unpaired_and_a_hub_that_was_away_is_told)"]
    fn told_later() {
        let _derper = derper();
        let hub: &'static Hub = Box::leak(Box::new(Hub::new(Paired::in_memory())));
        let tunnel = HubTunnel::start(hub, HubKeys::generate().unwrap(), region(), Arc::new(|_| {})).unwrap();
        hub.set_on_unpair(Arc::new(move |id| {
            hub.unpair(&id).unwrap();
        }));
        let approval = SoftwareApprover::new(&[8; 32], Box::new(|_| true)).unwrap().public_key();
        let pair = || {
            let keys = tailcat::generate_keys().unwrap();
            let device = hub.pair("Ana's iPhone", "ios", &keys.public_key, &approval, Some("installation-0001"), 0).unwrap();
            tunnel.allow(&keys.public_key).unwrap();
            let link = HubLink { hub_id: hub.paired.lock().unwrap().hub_id().to_owned(), hub_name: "Studio".into(), device_id: device.id, relay: "relay.example.com".into() };
            (link, LinkSecrets { tunnel_private_key: keys.private_key, address: tunnel.address().unwrap() })
        };
        let wait = |what: &dyn Fn() -> bool| assert!((0..200).any(|_| what() || { std::thread::sleep(Duration::from_millis(50)); false }), "timed out");

        // Removed while it was away: it hears so as it dials.
        let (link, secrets) = pair();
        hub.unpair(&link.device_id).unwrap();
        let news = Arc::new(AtomicU32::new(0));
        let approver: Arc<dyn Approver> = Arc::new(SoftwareApprover::new(&[8; 32], Box::new(|_| true)).unwrap());
        let client = DeviceClient::new(link, approver).for_app("installation-0001".into(), {
            let news = news.clone();
            Arc::new(move || {
                news.fetch_add(1, Ordering::SeqCst);
            })
        });
        client.connect(&secrets, Duration::from_secs(30), Arc::new(|_| {}), Arc::new(|| {})).unwrap();
        wait(&|| news.load(Ordering::SeqCst) == 1);
        wait(&|| tunnel.address().is_none());
        client.close();
        assert!(client.connect(&secrets, Duration::from_secs(5), Arc::new(|_| {}), Arc::new(|| {})).is_err(), "a closed client opens nothing");

        // It left while the hub was away: the hub is told later, and knows the device no more.
        let (link, secrets) = pair();
        assert!(DeviceClient::say_goodbye(link, &secrets, Duration::from_secs(30)));
        assert!(hub.paired.lock().unwrap().list().is_empty());
        wait(&|| tunnel.address().is_none());

        // Paired again before its old key said goodbye: the old entry is gone already, and the new one stays.
        let (old, old_secrets) = pair();
        let (new, _) = pair();
        assert!(DeviceClient::say_goodbye(old, &old_secrets, Duration::from_secs(30)));
        let left: Vec<String> = hub.paired.lock().unwrap().list().iter().map(|d| d.id.clone()).collect();
        assert_eq!(left, [new.device_id]);
    }

    #[test]
    fn unpairing_on_the_device_tells_the_hub() {
        in_child("tunnel::device::tests::device_unpairs_itself");
    }

    #[test]
    #[ignore = "runs in a child process (unpairing_on_the_device_tells_the_hub)"]
    fn device_unpairs_itself() {
        let _derper = derper();
        let hub: &'static Hub = Box::leak(Box::new(Hub::new(Paired::in_memory())));
        let tunnel = HubTunnel::start(hub, HubKeys::generate().unwrap(), region(), Arc::new(|_| {})).unwrap();
        // The hub does what Unpair… on the Mac does.
        hub.set_on_unpair(Arc::new(move |id| {
            hub.unpair(&id).unwrap();
        }));
        let approver: Arc<dyn Approver> = Arc::new(SoftwareApprover::new(&[6; 32], Box::new(|_| true)).unwrap());
        let keys = tailcat::generate_keys().unwrap();
        let device = hub.paired.lock().unwrap().add("Ana's iPhone", "ios", &keys.public_key, &approver.public_key(), None, 0).unwrap();
        tunnel.allow(&keys.public_key).unwrap();
        let link = HubLink { hub_id: hub.paired.lock().unwrap().hub_id().to_owned(), hub_name: "Studio".into(), device_id: device.id.clone(), relay: "relay.example.com".into() };
        let secrets = LinkSecrets { tunnel_private_key: keys.private_key.clone(), address: tunnel.address().unwrap() };
        let client = DeviceClient::new(link, approver);
        client.connect(&secrets, Duration::from_secs(30), Arc::new(|_| {}), Arc::new(|| {})).unwrap();
        for _ in 0..200 {
            if client.reach() == Reach::Connected {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(client.tell_hub_unpaired(Duration::from_secs(5)), "the hub answered");
        for _ in 0..100 {
            if hub.paired.lock().unwrap().list().is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(hub.paired.lock().unwrap().list().is_empty(), "the hub no longer lists the device");
        // The device's key no longer opens a tunnel, and with nothing paired the hub runs no server.
        assert!((0..100).any(|_| tunnel.address().is_none() || { std::thread::sleep(Duration::from_millis(50)); false }));
        let again = tailcat::Client::new(&secrets.address, &secrets.tunnel_private_key).unwrap();
        assert!(again.dial_tcp(CLIENT_PORT, Duration::from_secs(6)).is_err());
    }

    /// A Mac in a process of its own, so that it can go without a word, as when the app quits or the Mac sleeps.
    struct Mac(std::process::Child);

    impl Mac {
        fn start(dir: &std::path::Path) -> Mac {
            let _ = std::fs::remove_file(dir.join("address"));
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "tunnel::device::tests::mac_process", "--nocapture", "--test-threads=1", "--include-ignored"])
                .env("DIVERGENT_TEST_MAC", dir)
                .spawn()
                .unwrap();
            Mac(child)
        }

        fn address(dir: &std::path::Path) -> String {
            for _ in 0..600 {
                if let Ok(address) = std::fs::read_to_string(dir.join("address")) {
                    return address;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            panic!("the Mac's process didn't start");
        }
    }

    impl Drop for Mac {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    #[test]
    #[ignore = "the Mac's process in a_mac_that_went_without_a_word_is_noticed"]
    fn mac_process() {
        let Some(dir) = std::env::var_os("DIVERGENT_TEST_MAC").map(PathBuf::from) else { return };
        let hub: &'static Hub = Box::leak(Box::new(Hub::new(Paired::open(dir.clone()))));
        let keys = HubKeys::from_json(&std::fs::read_to_string(dir.join("keys")).unwrap()).unwrap();
        let deliver: Deliver = Arc::new(move |m: String| {
            let m: Value = serde_json::from_str(&m).unwrap();
            if m["type"] == "library" {
                // From a thread of its own, as the agent answers: the hub hands a message over under its lock.
                std::thread::spawn(move || hub.dispatch(&json!({ "type": "reply", "client": m["client"], "requestId": m["requestId"], "ok": true }).to_string()));
            }
        });
        let tunnel = HubTunnel::start(hub, keys, region(), deliver).unwrap();
        std::fs::write(dir.join("address.new"), tunnel.address().unwrap().as_str()).unwrap();
        std::fs::rename(dir.join("address.new"), dir.join("address")).unwrap();
        std::thread::sleep(Duration::from_secs(300));
    }

    #[test]
    fn a_mac_that_went_without_a_word_is_noticed() {
        in_child("tunnel::device::tests::silent_mac");
    }

    #[test]
    #[ignore = "runs in a child process (a_mac_that_went_without_a_word_is_noticed)"]
    fn silent_mac() {
        let _derper = derper();
        let dir = std::env::temp_dir().join(format!("divergent-silent-mac-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let approver: Arc<dyn Approver> = Arc::new(SoftwareApprover::new(&[7; 32], Box::new(|_| true)).unwrap());
        let keys = tailcat::generate_keys().unwrap();
        let mut paired = Paired::open(dir.clone());
        let device = paired.add("Ana's iPhone", "ios", &keys.public_key, &approver.public_key(), None, 0).unwrap();
        std::fs::write(dir.join("keys"), HubKeys::generate().unwrap().to_json().as_str()).unwrap();
        let mac = Mac::start(&dir);
        let link = HubLink { hub_id: paired.hub_id().to_owned(), hub_name: "Studio".into(), device_id: device.id, relay: "relay.example.com".into() };
        let secrets = LinkSecrets { tunnel_private_key: keys.private_key, address: Zeroizing::new(Mac::address(&dir)) };
        let client = DeviceClient::new(link, approver);
        let received: Arc<Mutex<Vec<Value>>> = Arc::default();
        let on_message: Arc<dyn Fn(Value) + Send + Sync> = {
            let received = received.clone();
            Arc::new(move |m| received.lock().unwrap().push(m))
        };
        let answered = |id: &str| received.lock().unwrap().iter().any(|m| m["requestId"] == id);
        let within = |seconds: u64, what: &dyn Fn() -> bool| {
            let started = std::time::Instant::now();
            while started.elapsed() < Duration::from_secs(seconds) {
                if what() {
                    return Some(started.elapsed());
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            None
        };
        let gone = Arc::new(AtomicU32::new(0));
        let on_gone: Arc<dyn Fn() + Send + Sync> = {
            let gone = gone.clone();
            Arc::new(move || {
                gone.fetch_add(1, Ordering::SeqCst);
            })
        };
        client.connect(&secrets, Duration::from_secs(30), on_message.clone(), on_gone.clone()).unwrap();
        assert!(within(10, &|| client.reach() == Reach::Connected).is_some());
        client.send(json!({ "type": "library", "requestId": "r1" })).unwrap();
        assert!(within(5, &|| answered("r1")).is_some());
        // Nothing to say is not gone: the Mac answers when it is asked.
        std::thread::sleep(TICK * (GONE_AFTER + 3));
        assert_eq!((client.reach(), gone.load(Ordering::SeqCst)), (Reach::Connected, 0));

        // The app on the Mac is killed and starts again, as an update does. The tunnel's other end is gone, unsaid.
        drop(mac);
        let _mac = Mac::start(&dir);
        Mac::address(&dir);
        let _ = client.send(json!({ "type": "library", "requestId": "r2" }));
        let noticed = within(20, &|| gone.load(Ordering::SeqCst) == 1);
        eprintln!("noticed after {noticed:?}");
        assert!(noticed.is_some(), "the phone still waits for the Mac that went");
        assert!(matches!(client.reach(), Reach::Unreachable(..)) && !answered("r2"));
        assert!(client.send(json!({ "type": "library", "requestId": "r3" })).is_err(), "nothing is sent to nobody");
        // The next connection works, and the one that ended has no say in it.
        client.connect(&secrets, Duration::from_secs(30), on_message, on_gone).unwrap();
        assert!(within(10, &|| client.reach() == Reach::Connected).is_some());
        client.send(json!({ "type": "library", "requestId": "r4" })).unwrap();
        assert!(within(5, &|| answered("r4")).is_some());
        assert_eq!(gone.load(Ordering::SeqCst), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
