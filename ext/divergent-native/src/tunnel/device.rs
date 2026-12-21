//! A paired device's side (docs/architecture/devices.md "Pairing", "Using a hub's bots", "Approvals from a paired
//! device"): its tunnel key and the hub's address in the Keychain, its approval key, the tunnel to the hub, and Allow
//! signed with the approval key.
//!
//! - **The approval key** lives in the Secure Enclave on an iPhone or iPad, and only Face ID, Touch ID or the
//!   passcode releases a signature. The Simulator has no Secure Enclave: there, and in the Mac's tests, a software key
//!   stands in and asks for device authentication before it signs.
//! - **Nothing is kept.** Messages from the hub go to the UI as they come; the device stores only how to reach the hub.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};
use zeroize::Zeroizing;

use super::hub::CLIENT_PORT;
use super::tailcat;
use crate::devices::{PROTOCOL_VERSION, signed_bytes};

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

    const LABEL: &str = "dev.divergent.app.approval-key";

    pub struct EnclaveApprover(SecKey);

    // SAFETY: SecKey references may be used from any thread.
    unsafe impl Send for EnclaveApprover {}
    unsafe impl Sync for EnclaveApprover {}

    impl EnclaveApprover {
        /// The key made at pairing, or a new one.
        pub fn load_or_create() -> Result<EnclaveApprover, String> {
            if let Ok(found) = ItemSearchOptions::new().class(ItemClass::key()).label(LABEL).load_refs(true).search() {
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
            options.set_key_type(KeyType::ec_sec_prime_random()).set_size_in_bits(256).set_token(Token::SecureEnclave).set_label(LABEL).set_access_control(access);
            SecKey::new(&options).map(EnclaveApprover).map_err(|e| e.to_string())
        }

        /// Unpairing deletes it.
        pub fn delete(self) {
            let _ = self.0.delete();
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

/// The tunnel to the hub: one connection at a time, its messages handed to `on_message`.
pub struct DeviceClient {
    link: HubLink,
    approver: Arc<dyn Approver>,
    conn: Mutex<Option<(Arc<tailcat::Conn>, Arc<tailcat::Client>)>>,
    reach: Arc<Mutex<Reach>>,
    last_seen: Arc<Mutex<Option<u64>>>,
    /// The hub answered this device's `unpair`.
    unpaired: Arc<std::sync::atomic::AtomicBool>,
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

impl DeviceClient {
    pub fn new(link: HubLink, approver: Arc<dyn Approver>) -> DeviceClient {
        DeviceClient {
            link,
            approver,
            conn: Mutex::new(None),
            reach: Arc::new(Mutex::new(Reach::Connecting)),
            last_seen: Arc::new(Mutex::new(None)),
            unpaired: Arc::default(),
        }
    }

    pub fn link(&self) -> &HubLink {
        &self.link
    }

    pub fn reach(&self) -> Reach {
        self.reach.lock().unwrap().clone()
    }

    /// Opens the tunnel, says hello, and reads the hub's messages on a thread until the tunnel ends. Blocks while
    /// dialing.
    pub fn connect(&self, secrets: &LinkSecrets, dial: Duration, on_message: Arc<dyn Fn(Value) + Send + Sync>) -> Result<(), String> {
        *self.reach.lock().unwrap() = Reach::Connecting;
        let fail = |why: &str| {
            *self.reach.lock().unwrap() = Reach::Unreachable(why.to_owned(), *self.last_seen.lock().unwrap());
            why.to_owned()
        };
        let client = Arc::new(tailcat::Client::new(&secrets.address, &secrets.tunnel_private_key).map_err(|_| fail("This device's link to the Mac is damaged. Unpair and pair again."))?);
        let conn = Arc::new(client.dial_tcp(CLIENT_PORT, dial).map_err(|_| fail(&format!("{} can't be reached.", self.link.hub_name)))?);
        let hello = json!({ "type": "hello", "protocol": PROTOCOL_VERSION, "device": self.link.device_id, "streamUpdates": true });
        conn.write_all(format!("{hello}\n").as_bytes()).map_err(|_| fail(&format!("{} can't be reached.", self.link.hub_name)))?;
        *self.conn.lock().unwrap() = Some((conn.clone(), client));
        let reach = self.reach.clone();
        let last_seen = self.last_seen.clone();
        let unpaired = self.unpaired.clone();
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
                    *last_seen.lock().unwrap() = Some(now());
                    pending.extend_from_slice(&buffer[..n]);
                    while let Some(end) = pending.iter().position(|&b| b == b'\n') {
                        let line: Vec<u8> = pending.drain(..=end).collect();
                        let Ok(message) = serde_json::from_slice::<Value>(&line) else { continue };
                        match message["type"].as_str() {
                            Some("hello-ok") => *reach.lock().unwrap() = Reach::Connected,
                            Some("version-mismatch") => {
                                let update = message["update"].as_str().unwrap_or("Divergent").to_owned();
                                *reach.lock().unwrap() = Reach::Mismatch(format!("Update Divergent on {update} so both run the same version."));
                            }
                            Some("unpaired") => unpaired.store(true, std::sync::atomic::Ordering::SeqCst),
                            Some("refused") => {
                                *reach.lock().unwrap() = Reach::Unreachable(message["error"].as_str().unwrap_or("The Mac refused this device.").to_owned(), Some(now()));
                            }
                            _ => on_message(message),
                        }
                    }
                    if pending.len() > super::hub::MAX_LINE {
                        break;
                    }
                }
                let mut reach = reach.lock().unwrap();
                if matches!(*reach, Reach::Connected | Reach::Connecting) {
                    *reach = Reach::Unreachable(format!("{hub_name} can't be reached."), *last_seen.lock().unwrap());
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(())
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
        self.unpaired.store(false, std::sync::atomic::Ordering::SeqCst);
        if self.write(&json!({ "type": "unpair" })).is_err() {
            return false;
        }
        let until = std::time::Instant::now() + wait;
        while std::time::Instant::now() < until {
            if self.unpaired.load(std::sync::atomic::Ordering::SeqCst) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        false
    }

    /// Closes the tunnel: this device no longer reaches the hub.
    pub fn close(&self) {
        *self.conn.lock().unwrap() = None;
        *self.reach.lock().unwrap() = Reach::Unreachable("Not paired.".into(), None);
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
            Pairing::start("relay.example.com", &region(), |_| Ok(()), move |request| {
                let device = hub.paired.lock().unwrap().add(&request.name, &request.platform, &request.tunnel_key, &request.approval_key, 0)?;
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
            std::thread::spawn(move || pairing::join(&pairing::Code::parse(&link).unwrap(), "Ana's iPhone", "ios", &tunnel_key, &approval_key, |_| {}))
        };
        assert!(matches!(pairing.wait_change(Duration::from_secs(40)), State::Confirm(_)));
        pairing.accept();
        let joined = joining.join().unwrap().unwrap();
        let link = HubLink { hub_id: joined.hub_id, hub_name: joined.hub_name, device_id: joined.device_id, relay: "relay.example.com".into() };
        let secrets = LinkSecrets { tunnel_private_key: tunnel_keys.private_key, address: joined.address };

        let client = DeviceClient::new(link.clone(), approver);
        let received: Arc<Mutex<Vec<Value>>> = Arc::default();
        let on_message: Arc<dyn Fn(Value) + Send + Sync> = {
            let received = received.clone();
            Arc::new(move |m| received.lock().unwrap().push(m))
        };
        client.connect(&secrets, Duration::from_secs(30), on_message).unwrap();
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

        // Unpaired on the hub: the tunnel ends and the device says the Mac can't be reached.
        tunnel.unpair(&link.device_id).unwrap();
        wait(&|| matches!(client.reach(), Reach::Unreachable(..)));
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
        // The hub does what Unpair… on the Mac does: its server restarts without the device.
        {
            let tunnel = Arc::downgrade(&tunnel);
            hub.set_on_unpair(Arc::new(move |id| {
                if let Some(tunnel) = tunnel.upgrade() {
                    tunnel.unpair(&id).unwrap();
                }
            }));
        }
        let approver: Arc<dyn Approver> = Arc::new(SoftwareApprover::new(&[6; 32], Box::new(|_| true)).unwrap());
        let keys = tailcat::generate_keys().unwrap();
        let device = hub.paired.lock().unwrap().add("Ana's iPhone", "ios", &keys.public_key, &approver.public_key(), 0).unwrap();
        tunnel.allow(&keys.public_key).unwrap();
        let link = HubLink { hub_id: hub.paired.lock().unwrap().hub_id().to_owned(), hub_name: "Studio".into(), device_id: device.id.clone(), relay: "relay.example.com".into() };
        let secrets = LinkSecrets { tunnel_private_key: keys.private_key.clone(), address: tunnel.address().unwrap() };
        let client = DeviceClient::new(link, approver);
        client.connect(&secrets, Duration::from_secs(30), Arc::new(|_| {})).unwrap();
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
        assert!(tunnel.address().is_none());
        let again = tailcat::Client::new(&secrets.address, &secrets.tunnel_private_key).unwrap();
        assert!(again.dial_tcp(CLIENT_PORT, Duration::from_secs(6)).is_err());
    }
}
