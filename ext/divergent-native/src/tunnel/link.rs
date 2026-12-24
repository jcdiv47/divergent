//! An iPhone or iPad's link to its hub in the running app (docs/architecture/devices.md "Pairing", "Using a hub's
//! bots"): Connect to a Mac, the stored link, the tunnel, and Unpair. How to reach the hub is kept as names and IDs
//! in the tenant folder, and its secrets (the tunnel key and the hub's address) in the Keychain. Messages from the
//! hub go to the UI as `hub-message`, the end of its tunnel as `hub-gone`, and nothing is kept.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use serde_json::{Value, json};
use zeroize::Zeroizing;

use super::device::{Approver, DeviceClient, HubLink, LinkSecrets, Reach};
use super::{pairing, tailcat};

/// The link's secrets among the app's own.
const SECRETS: &str = "private-hub-link";
/// The Simulator's stand-in approval key.
#[cfg(not(all(target_os = "ios", not(target_abi = "sim"))))]
const SOFTWARE_APPROVER: &str = "private-approval-software";

#[derive(Clone)]
enum Joining {
    None,
    Dialing,
    Confirm(String),
    Paired(String),
    Failed(String),
}

pub struct Link {
    dir: PathBuf,
    emit: Arc<dyn Fn(String) + Send + Sync>,
    client: Mutex<Option<Arc<DeviceClient>>>,
    joining: Arc<Mutex<Joining>>,
    // One dial at a time: the UI asks again while the Mac can't be reached.
    dialing: Arc<std::sync::atomic::AtomicBool>,
}

static LINK: OnceLock<Link> = OnceLock::new();

pub fn init(dir: PathBuf, emit: Arc<dyn Fn(String) + Send + Sync>) -> &'static Link {
    LINK.get_or_init(|| {
        let link = Link { dir, emit, client: Mutex::new(None), joining: Arc::new(Mutex::new(Joining::None)), dialing: Arc::default() };
        if let Some(stored) = link.stored() {
            if let Ok(approver) = approver() {
                *link.client.lock().unwrap() = Some(Arc::new(DeviceClient::new(stored, approver)));
            }
        }
        link
    })
}

pub fn get() -> Option<&'static Link> {
    LINK.get()
}

/// This device's approval key: in the Secure Enclave on an iPhone or iPad.
#[cfg(all(target_os = "ios", not(target_abi = "sim")))]
fn approver() -> Result<Arc<dyn Approver>, String> {
    Ok(Arc::new(super::device::enclave::EnclaveApprover::load_or_create()?))
}

/// The Simulator has no Secure Enclave: a software key, which asks for device authentication before it signs.
#[cfg(not(all(target_os = "ios", not(target_abi = "sim"))))]
fn approver() -> Result<Arc<dyn Approver>, String> {
    use base64::Engine;
    let secret = match crate::secrets::private_get(SOFTWARE_APPROVER) {
        Some(text) => base64::engine::general_purpose::STANDARD.decode(text).map_err(|e| e.to_string())?,
        None => {
            let mut bytes = vec![0u8; 32];
            getrandom::fill(&mut bytes).map_err(|e| e.to_string())?;
            crate::secrets::private_set(SOFTWARE_APPROVER, &base64::engine::general_purpose::STANDARD.encode(&bytes))?;
            bytes
        }
    };
    let secret: [u8; 32] = secret.try_into().map_err(|_| "The approval key is damaged.")?;
    let authenticate = Box::new(|reason: &str| {
        let reason = reason.to_owned();
        crate::host::runtime().block_on(crate::auth::authenticate(reason))
    });
    Ok(Arc::new(super::device::SoftwareApprover::new(&secret, authenticate)?))
}

fn device_name() -> String {
    let mut buffer = [0u8; 256];
    // SAFETY: gethostname writes at most the buffer's length.
    let ok = unsafe { libc::gethostname(buffer.as_mut_ptr().cast(), buffer.len()) } == 0;
    let name = if ok { String::from_utf8_lossy(&buffer[..buffer.iter().position(|&b| b == 0).unwrap_or(0)]).into_owned() } else { String::new() };
    let name = name.trim_end_matches(".local").replace('-', " ");
    if name.trim().is_empty() { "iPhone".into() } else { name }
}

impl Link {
    fn stored(&self) -> Option<HubLink> {
        let text = std::fs::read_to_string(super::device::link_file(&self.dir)).ok()?;
        HubLink::from_json(&serde_json::from_str(&text).ok()?)
    }

    fn secrets() -> Option<LinkSecrets> {
        let text = Zeroizing::new(crate::secrets::private_get(SECRETS)?);
        let value: Value = serde_json::from_str(&text).ok()?;
        Some(LinkSecrets {
            tunnel_private_key: Zeroizing::new(value["tunnelKey"].as_str()?.to_owned()),
            address: Zeroizing::new(value["address"].as_str()?.to_owned()),
        })
    }

    /// Opens the tunnel in the background (at launch, back in the foreground, choosing a hub bot).
    pub fn connect(&'static self) {
        let Some(client) = self.client.lock().unwrap().clone() else { return };
        if matches!(client.reach(), Reach::Connected) {
            return;
        }
        let Some(secrets) = Self::secrets() else { return };
        if self.dialing.swap(true, std::sync::atomic::Ordering::SeqCst) {
            return;
        }
        let emit = self.emit.clone();
        let hub_id = client.link().hub_id.clone();
        let dialing = self.dialing.clone();
        std::thread::spawn(move || {
            let on_gone: Arc<dyn Fn() + Send + Sync> = {
                let emit = emit.clone();
                Arc::new(move || emit(json!({ "type": "hub-gone" }).to_string()))
            };
            let on_message: Arc<dyn Fn(Value) + Send + Sync> = Arc::new(move |message| emit(json!({ "type": "hub-message", "hubId": hub_id, "message": message }).to_string()));
            let _ = client.connect(&secrets, Duration::from_secs(30), on_message, on_gone);
            dialing.store(false, std::sync::atomic::Ordering::SeqCst);
        });
    }

    /// Settings → Devices and the bot menu: `{ paired, hubName?, hubId?, reach, message?, lastSeen?, joining }`.
    pub fn status(&self) -> Value {
        let joining = match self.joining.lock().unwrap().clone() {
            Joining::None => json!(null),
            Joining::Dialing => json!({ "state": "dialing" }),
            Joining::Confirm(code) => json!({ "state": "confirm", "code": code }),
            Joining::Paired(name) => json!({ "state": "paired", "hubName": name }),
            Joining::Failed(error) => json!({ "state": "failed", "error": error }),
        };
        let Some(client) = self.client.lock().unwrap().clone() else { return json!({ "paired": false, "joining": joining }) };
        let (reach, message, last_seen) = match client.reach() {
            Reach::Connecting => ("connecting", None, None),
            Reach::Connected => ("connected", None, None),
            Reach::Unreachable(why, seen) => ("unreachable", Some(why), seen),
            Reach::Mismatch(why) => ("mismatch", Some(why), None),
        };
        json!({ "paired": true, "hubName": client.link().hub_name, "hubId": client.link().hub_id, "reach": reach, "message": message, "lastSeen": last_seen, "joining": joining })
    }

    /// Connect to a Mac with a scanned or pasted code. Runs in the background; `status().joining` follows it.
    pub fn join(&'static self, code_text: &str) -> Result<(), String> {
        if self.client.lock().unwrap().is_some() {
            return Err("This device is already paired with a Mac. Unpair it first.".into());
        }
        let code = pairing::Code::parse(code_text)?;
        let approver = approver()?;
        let keys = tailcat::generate_keys().map_err(|e| e.to_string())?;
        *self.joining.lock().unwrap() = Joining::Dialing;
        let joining = self.joining.clone();
        std::thread::spawn(move || {
            let shown = joining.clone();
            let result = pairing::join(&code, &device_name(), "ios", &keys.public_key, &approver.public_key(), move |c| *shown.lock().unwrap() = Joining::Confirm(c.to_owned()));
            match result.and_then(|joined| {
                let link = HubLink { hub_id: joined.hub_id, hub_name: joined.hub_name.clone(), device_id: joined.device_id, relay: code.relay.clone() };
                let secrets = Zeroizing::new(json!({ "tunnelKey": keys.private_key.as_str(), "address": joined.address.as_str() }).to_string());
                crate::secrets::private_set(SECRETS, &secrets)?;
                std::fs::write(super::device::link_file(&self.dir), link.to_json().to_string()).map_err(|e| e.to_string())?;
                *self.client.lock().unwrap() = Some(Arc::new(DeviceClient::new(link, approver)));
                Ok(joined.hub_name)
            }) {
                Ok(name) => {
                    *joining.lock().unwrap() = Joining::Paired(name);
                    self.connect();
                }
                Err(error) => *joining.lock().unwrap() = Joining::Failed(error),
            }
        });
        Ok(())
    }

    /// The Connect to a Mac sheet closed: forget how the last attempt went.
    pub fn join_done(&self) {
        *self.joining.lock().unwrap() = Joining::None;
    }

    pub fn send(&self, message: Value) -> Result<(), String> {
        let client = self.client.lock().unwrap().clone().ok_or("This device isn't paired with a Mac.")?;
        client.send(message)
    }

    /// Allow, signed with the approval key once the owner authenticated. Resolves whether it was sent.
    pub fn send_signed(&self, message: Value, reason: &str) -> Result<bool, String> {
        let client = self.client.lock().unwrap().clone().ok_or("This device isn't paired with a Mac.")?;
        client.send_signed(message, reason)
    }

    /// Unpair from <Mac name>: tells the hub, opening the tunnel first when it isn't, then forgets the link and its
    /// secrets either way. Resolves whether the hub was told; one that wasn't keeps listing the device, offline, until
    /// it is unpaired there.
    pub fn unpair(&self) -> Result<bool, String> {
        let client = self.client.lock().unwrap().take();
        let mut told = false;
        if let Some(client) = client {
            if client.reach() != Reach::Connected
                && let Some(secrets) = Self::secrets()
            {
                let _ = client.connect(&secrets, Duration::from_secs(8), Arc::new(|_| {}), Arc::new(|| {}));
                for _ in 0..60 {
                    if client.reach() != Reach::Connecting {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
            if client.reach() == Reach::Connected {
                told = client.tell_hub_unpaired(Duration::from_secs(4));
            }
            client.close();
        }
        crate::secrets::private_delete(SECRETS)?;
        let _ = std::fs::remove_file(super::device::link_file(&self.dir));
        #[cfg(all(target_os = "ios", not(target_abi = "sim")))]
        if let Ok(key) = super::device::enclave::EnclaveApprover::load_or_create() {
            key.delete();
        }
        Ok(told)
    }
}
