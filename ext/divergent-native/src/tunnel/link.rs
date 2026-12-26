//! An iPhone or iPad's link to its hub in the running app (docs/architecture/devices.md "Pairing", "Using a hub's
//! bots"): Connect to a Mac, the stored link, the tunnel, and Unpair. How to reach the hub is kept as names and IDs
//! in the tenant folder, and its secrets (the tunnel key and the hub's address) in the Keychain. Messages from the
//! hub go to the UI as `hub-message`, the end of its tunnel as `hub-gone`, the hub having removed this device as
//! `hub-unpaired`, and nothing is kept.
//!
//! **Goodbyes.** Unpairing here takes effect at once. A hub that couldn't be told stays on a list, with the key that
//! opens its tunnel, until it was: the key serves nothing else from then on.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use serde_json::{Value, json};
use zeroize::Zeroizing;

use super::device::{Approver, DeviceClient, HubLink, LAST_WORD, LinkSecrets, Reach};
use super::{pairing, tailcat};

/// The link's secrets among the app's own.
const SECRETS: &str = "private-hub-link";
/// The hubs this device left that don't know it yet: a JSON list of their links and secrets.
const GOODBYES: &str = "private-hub-goodbyes";
/// The most of them kept, and for how long, in seconds: as long as a hub remembers a device it removed.
const MAX_GOODBYES: usize = 4;
const GOODBYE_FOR: u64 = crate::devices::REMOVED_FOR;
/// This installation's ID.
const INSTALL: &str = "private-install-id";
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
                *link.client.lock().unwrap() = Some(client(stored, approver));
            }
        }
        say_goodbyes();
        link
    })
}

/// The client of the hub behind `link`, which forgets it when the hub says it removed this device.
fn client(link: HubLink, approver: Arc<dyn Approver>) -> Arc<DeviceClient> {
    Arc::new_cyclic(|this: &std::sync::Weak<DeviceClient>| {
        let this = this.clone();
        let removed = Arc::new(move || {
            let this = this.clone();
            // Off the thread that reads the tunnel, which closing it waits for.
            std::thread::spawn(move || {
                std::thread::sleep(LAST_WORD);
                if let (Some(link), Some(client)) = (get(), this.upgrade()) {
                    link.removed(&client);
                }
            });
        });
        DeviceClient::new(link, approver).for_app(install(), removed)
    })
}

/// This installation's ID, made once. It says only that two pairings are the same device's, and proves nothing.
fn install() -> String {
    static ONE: Mutex<()> = Mutex::new(());
    let _one = ONE.lock().unwrap();
    if let Some(id) = crate::secrets::private_get(INSTALL).as_deref().and_then(crate::devices::install_id) {
        return id;
    }
    let id = crate::devices::random_id();
    if let Err(error) = crate::secrets::private_set(INSTALL, &id) {
        log::warn!("this installation's ID couldn't be kept: {error}");
    }
    id
}

/// One change to the list of goodbyes at a time.
static GOODBYES_LOCK: Mutex<()> = Mutex::new(());

fn goodbyes() -> Vec<Value> {
    crate::secrets::private_get(GOODBYES).and_then(|text| serde_json::from_str(&Zeroizing::new(text)).ok()).unwrap_or_default()
}

fn change_goodbyes(change: impl FnOnce(&mut Vec<Value>)) {
    let _one = GOODBYES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut list = goodbyes();
    change(&mut list);
    let saved = if list.is_empty() { crate::secrets::private_delete(GOODBYES) } else { crate::secrets::private_set(GOODBYES, &Zeroizing::new(Value::Array(list).to_string())) };
    if let Err(error) = saved {
        log::warn!("the hubs still to be told couldn't be saved: {error}");
    }
}

/// Adds a hub to tell, newest last. Resolves what names it on the list.
fn remember(link: &HubLink, secrets: &LinkSecrets) -> Value {
    let mut goodbye = link.to_json();
    goodbye["tunnelKey"] = json!(secrets.tunnel_private_key.as_str());
    goodbye["address"] = json!(secrets.address.as_str());
    goodbye["at"] = json!(crate::devices::now());
    let key = goodbye["tunnelKey"].clone();
    change_goodbyes(|list| {
        list.push(goodbye);
        let over = list.len().saturating_sub(MAX_GOODBYES);
        list.drain(..over);
    });
    key
}

/// A hub on the list was told.
fn said(key: &Value) {
    change_goodbyes(|list| list.retain(|g| g["tunnelKey"] != *key));
}

/// Whether a goodbye is still worth saying at `now`.
fn fresh(goodbye: &Value, now: u64) -> bool {
    goodbye["at"].as_u64().is_some_and(|at| now.saturating_sub(at) < GOODBYE_FOR)
}

/// Tells each hub on the list, in the background, again and again with longer waits, until it was told or the time is up.
fn say_goodbyes() {
    static RUNNING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static AGAIN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    use std::sync::atomic::Ordering::SeqCst;
    AGAIN.store(true, SeqCst);
    if goodbyes().is_empty() || RUNNING.swap(true, SeqCst) {
        return;
    }
    std::thread::spawn(|| {
        let mut wait = 10;
        loop {
            AGAIN.store(false, SeqCst);
            for goodbye in goodbyes() {
                let link = HubLink::from_json(&goodbye);
                let secrets = Link::secrets_of(&goodbye);
                let done = match (link, secrets) {
                    (Some(link), Some(secrets)) if fresh(&goodbye, crate::devices::now()) => DeviceClient::say_goodbye(link, &secrets, Duration::from_secs(20)),
                    _ => true,
                };
                if done {
                    said(&goodbye["tunnelKey"]);
                }
            }
            {
                // Under the lock, so one added now either is seen here or starts a thread of its own.
                let _one = GOODBYES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                if goodbyes().is_empty() {
                    RUNNING.store(false, SeqCst);
                    return;
                }
            }
            // A new one doesn't wait for the old ones' turn.
            for _ in 0..wait {
                if AGAIN.load(SeqCst) {
                    wait = 5;
                    break;
                }
                std::thread::sleep(Duration::from_secs(1));
            }
            wait = (wait * 2).min(300);
        }
    });
}

pub fn get() -> Option<&'static Link> {
    LINK.get()
}

/// This device's approval key: in the Secure Enclave on an iPhone or iPad.
#[cfg(all(target_os = "ios", not(target_abi = "sim")))]
fn approver() -> Result<Arc<dyn Approver>, String> {
    Ok(Arc::new(super::device::enclave::EnclaveApprover::load_or_create(super::device::enclave::EnclaveApprover::HUB)?))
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

pub(crate) fn device_name() -> String {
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
        Self::secrets_of(&serde_json::from_str(&text).ok()?)
    }

    fn secrets_of(value: &Value) -> Option<LinkSecrets> {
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

    /// Connect to a Mac with a scanned or pasted code. Runs in the background; `status().joining` follows it. A device
    /// already paired keeps that pairing until the new one is made, which takes its place.
    pub fn join(&'static self, code_text: &str) -> Result<(), String> {
        let code = pairing::Code::parse(code_text)?;
        // Before the approval key is taken: from here on nothing deletes it ([`Link::forget`]).
        *self.joining.lock().unwrap() = Joining::Dialing;
        let made = approver().and_then(|approver| Ok((approver, tailcat::generate_keys().map_err(|e| e.to_string())?)));
        let (approver, keys) = made.inspect_err(|_| *self.joining.lock().unwrap() = Joining::None)?;
        let joining = self.joining.clone();
        std::thread::spawn(move || {
            let shown = joining.clone();
            let result = pairing::join(&code, &device_name(), "ios", &keys.public_key, &approver.public_key(), &install(), move |c| *shown.lock().unwrap() = Joining::Confirm(c.to_owned()));
            match result.and_then(|joined| {
                let link = HubLink { hub_id: joined.hub_id, hub_name: joined.hub_name.clone(), device_id: joined.device_id, relay: code.relay.clone() };
                let secrets = Zeroizing::new(json!({ "tunnelKey": keys.private_key.as_str(), "address": joined.address.as_str() }).to_string());
                let mut current = self.client.lock().unwrap();
                let old = Self::secrets();
                crate::secrets::private_set(SECRETS, &secrets)?;
                std::fs::write(super::device::link_file(&self.dir), link.to_json().to_string()).map_err(|e| e.to_string())?;
                let before = current.replace(client(link, approver));
                drop(current);
                if let Some(before) = before {
                    before.close();
                    // Another Mac, or this one when it couldn't tell that it is the same device.
                    if let Some(old) = old {
                        remember(before.link(), &old);
                        say_goodbyes();
                    }
                }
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

    /// Unpair from <Mac name>: forgets the link and its secrets, and tells the hub: now over an open tunnel, else as soon
    /// as it can be reached ([`say_goodbyes`]). Resolves whether the hub was told now.
    pub fn unpair(&self) -> Result<bool, String> {
        let (client, secrets) = {
            let mut current = self.client.lock().unwrap();
            let secrets = Self::secrets();
            self.forget()?;
            (current.take(), secrets)
        };
        let Some(client) = client else { return Ok(false) };
        // On the list first: an app that ends before the hub answered still tells it.
        let goodbye = secrets.map(|secrets| remember(client.link(), &secrets));
        let told = client.reach() == Reach::Connected && client.tell_hub_unpaired(Duration::from_secs(4));
        if told {
            std::thread::sleep(LAST_WORD);
            if let Some(key) = goodbye {
                said(&key);
            }
        }
        client.close();
        say_goodbyes();
        Ok(told)
    }

    /// The hub removed this device: it forgets the hub, unless it was paired anew meanwhile, and the UI says so.
    fn removed(&self, client: &Arc<DeviceClient>) {
        let mut current = self.client.lock().unwrap();
        if !current.as_ref().is_some_and(|c| Arc::ptr_eq(c, client)) {
            return;
        }
        *current = None;
        if let Err(error) = self.forget() {
            log::warn!("the link to a hub that removed this device couldn't be deleted: {error}");
        }
        drop(current);
        client.close();
        (self.emit)(json!({ "type": "hub-unpaired", "hubName": client.link().hub_name }).to_string());
    }

    /// Deletes the link, its secrets and the approval key, unless a new pairing under way is about to use that key.
    fn forget(&self) -> Result<(), String> {
        // The file first: without it the app starts unpaired, whatever became of the rest.
        let _ = std::fs::remove_file(super::device::link_file(&self.dir));
        #[cfg(all(target_os = "ios", not(target_abi = "sim")))]
        if !matches!(*self.joining.lock().unwrap(), Joining::Dialing | Joining::Confirm(_))
            && let Ok(key) = super::device::enclave::EnclaveApprover::load_or_create(super::device::enclave::EnclaveApprover::HUB)
        {
            key.delete();
        }
        crate::secrets::private_delete(SECRETS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_goodbye_is_given_up_when_a_hub_would_have_forgotten() {
        let goodbye = json!({ "at": 1000 });
        assert!(fresh(&goodbye, 1000 + GOODBYE_FOR - 1));
        assert!(!fresh(&goodbye, 1000 + GOODBYE_FOR));
        assert!(!fresh(&json!({}), 1000));
    }
}
