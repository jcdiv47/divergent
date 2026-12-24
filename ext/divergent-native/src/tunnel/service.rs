//! The Mac's hub in the running app (docs/architecture/devices.md): it starts the hub's tailcat server once the relay
//! is set up, keeps the relay's list of admitted keys equal to the hub's own, and runs Pair a Device. Its identity (the
//! server's key and pre-shared key) stays in the Keychain, so the address paired devices hold survives restarts.
//!
//! Every tailcat and relay call blocks, so they run on threads of their own, never on the UI's or the agent's.

use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use serde_json::{Value, json};

use super::hub::{Deliver, HubKeys, HubTunnel};
use super::pairing::{Pairing, Request, State, Welcome};
use crate::devices::Hub;
use crate::kit::relay;

/// The hub server's identity among the app's own secrets.
const KEYS: &str = "private-tunnel-hub";

pub struct Service {
    hub: &'static Hub,
    deliver: Deliver,
    tunnel: Mutex<Option<Arc<HubTunnel>>>,
    region: Mutex<Option<Value>>,
    starting: Mutex<bool>,
    error: Mutex<Option<String>>,
    pairing: Mutex<Option<Pairing>>,
    /// A live pairing's server and one-time client keys, which the relay admits until the pairing ends.
    pairing_keys: Mutex<Vec<String>>,
}

static SERVICE: OnceLock<Service> = OnceLock::new();

/// Sets the service up once, with where client messages from paired devices go (the agent).
pub fn init(hub: &'static Hub, deliver: Deliver) -> &'static Service {
    // A device that unpairs itself is removed as Unpair… on the Mac removes one.
    hub.set_on_unpair(Arc::new(|id| {
        if let Some(service) = get()
            && let Err(error) = service.unpair(&id)
        {
            log::warn!("a device unpaired itself, but the hub couldn't finish: {error}");
        }
    }));
    hub.set_on_heard(Arc::new(|| {
        if let Some(service) = get()
            && let Err(error) = service.register()
        {
            log::warn!("the relay keeps admitting a removed key until it can be reached: {error}");
        }
    }));
    SERVICE.get_or_init(|| Service {
        hub,
        deliver,
        tunnel: Mutex::new(None),
        region: Mutex::new(None),
        starting: Mutex::new(false),
        error: Mutex::new(None),
        pairing: Mutex::new(None),
        pairing_keys: Mutex::new(Vec::new()),
    })
}

pub fn get() -> Option<&'static Service> {
    SERVICE.get()
}

/// The Mac's name, as a paired device lists the hub ("On Studio").
pub fn mac_name() -> String {
    let mut buffer = [0u8; 256];
    // SAFETY: gethostname writes at most the buffer's length.
    let ok = unsafe { libc::gethostname(buffer.as_mut_ptr().cast(), buffer.len()) } == 0;
    let name = if ok { String::from_utf8_lossy(&buffer[..buffer.iter().position(|&b| b == 0).unwrap_or(0)]).into_owned() } else { String::new() };
    let name = name.trim_end_matches(".local").replace('-', " ");
    if name.trim().is_empty() { "Mac".into() } else { name }
}

fn keys() -> Result<HubKeys, String> {
    if let Some(keys) = crate::secrets::private_get(KEYS).and_then(|t| HubKeys::from_json(&t)) {
        return Ok(keys);
    }
    let keys = HubKeys::generate()?;
    crate::secrets::private_set(KEYS, &keys.to_json())?;
    Ok(keys)
}

fn block_on<T>(future: impl std::future::Future<Output = T>) -> T {
    crate::host::runtime().block_on(future)
}

impl Service {
    /// (Re)starts the hub's server in the background: after launch, and when the relay's address or token changes.
    pub fn start(&'static self) {
        {
            let mut starting = self.starting.lock().unwrap();
            if *starting {
                return;
            }
            *starting = true;
        }
        std::thread::Builder::new()
            .name("divergent-hub-start".into())
            .spawn(move || {
                let result = self.start_now();
                *self.error.lock().unwrap() = result.err();
                *self.starting.lock().unwrap() = false;
            })
            .expect("a thread");
    }

    fn start_now(&'static self) -> Result<(), String> {
        // The old server goes first, so the new one can take the port.
        *self.tunnel.lock().unwrap() = None;
        let client = relay::Client::configured()?;
        let region = block_on(client.region())?;
        // Registered before the server starts: a relay's derper refuses a key it doesn't know yet.
        self.register()?;
        let tunnel = HubTunnel::start(self.hub, keys()?, region.clone(), self.deliver.clone())?;
        *self.region.lock().unwrap() = Some(region);
        *self.tunnel.lock().unwrap() = Some(tunnel);
        Ok(())
    }

    /// Tells the relay exactly which keys to admit: the hub's server, its paired devices, the removed ones that haven't heard
    /// it, and a live pairing's.
    fn register(&self) -> Result<(), String> {
        let mut keys = vec![keys()?.public_key];
        keys.extend(self.hub.allowlist());
        keys.extend(self.pairing_keys.lock().unwrap().iter().cloned());
        block_on(relay::Client::configured()?.register_keys(&keys))
    }

    /// Settings → Devices on the Mac: the relay and server, and the paired devices.
    pub fn status(&self) -> Value {
        let running = self.tunnel.lock().unwrap().is_some();
        let state = if *self.starting.lock().unwrap() {
            "starting"
        } else if running {
            "running"
        } else if self.error.lock().unwrap().is_some() {
            "error"
        } else {
            "off"
        };
        let paired: Vec<Value> = self
            .hub
            .paired
            .lock()
            .unwrap()
            .list()
            .iter()
            .map(|d| json!({ "id": d.id, "name": d.name, "platform": d.platform, "pairedAt": d.paired_at }))
            .collect();
        let paired: Vec<Value> = paired.into_iter().map(|mut d| {
            d["connected"] = Value::Bool(self.hub.connected(d["id"].as_str().unwrap_or_default()));
            d
        }).collect();
        json!({ "role": "hub", "name": mac_name(), "tunnel": state, "error": *self.error.lock().unwrap(), "paired": paired })
    }

    /// Pair a Device (after the owner authenticated): a pairing server and its code, registered with the relay.
    pub fn pair_start(&'static self) -> Result<Value, String> {
        let region = self.region.lock().unwrap().clone().ok_or("Divergent can't reach your relay yet. Check Settings → Devices → Relay.")?;
        let relay_address = relay::address().ok_or("Add your relay first.")?;
        let admit_keys = |keys: &[String]| {
            *self.pairing_keys.lock().unwrap() = keys.to_vec();
            self.register()
        };
        // A ninth device is refused as it comes, unless it was paired before.
        let look = move |request: &Request| {
            let paired = self.hub.paired.lock().unwrap();
            paired.room_for(request.install.as_deref())?;
            Ok(paired.replaced_by(request.install.as_deref()).map(|d| d.name.clone()))
        };
        let started = Pairing::start(&relay_address, &region, admit_keys, look, move |request: &Request| self.admit(request));
        let (pairing, code) = match started {
            Ok(started) => started,
            Err(error) => {
                self.pairing_keys.lock().unwrap().clear();
                let _ = self.register();
                return Err(error);
            }
        };
        let link = code.link();
        let expires_in = pairing.expires_in().as_secs();
        *self.pairing.lock().unwrap() = Some(pairing);
        Ok(json!({ "link": link.as_str(), "qr": crate::kit::qr::data_uri(&link)?, "expiresIn": expires_in }))
    }

    /// Pair "<name>" was accepted: the device joins the paired list, the server and the relay.
    fn admit(&self, request: &Request) -> Result<Welcome, String> {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let tunnel = self.tunnel.lock().unwrap().clone().ok_or("The tunnel stopped. Try again.")?;
        let device = self.hub.pair(&request.name, &request.platform, &request.tunnel_key, &request.approval_key, request.install.as_deref(), now)?;
        tunnel.allow(&request.tunnel_key)?;
        self.register()?;
        let address = tunnel.address().ok_or("The tunnel stopped. Try again.")?;
        let hub_id = self.hub.paired.lock().unwrap().hub_id().to_owned();
        Ok(Welcome { hub_id, hub_name: mac_name(), device_id: device.id, address })
    }

    /// What the pairing sheet shows: `{ state, name?, platform?, code?, replaces?, error? }`.
    pub fn pair_status(&self) -> Value {
        let pairing = self.pairing.lock().unwrap();
        let Some(pairing) = pairing.as_ref() else { return json!({ "state": "none" }) };
        match pairing.state() {
            State::Waiting => json!({ "state": "waiting", "expiresIn": pairing.expires_in().as_secs() }),
            State::Confirm(r) => json!({ "state": "confirm", "name": r.name, "platform": r.platform, "code": r.code, "replaces": r.replaces }),
            State::Paired(name) => json!({ "state": "paired", "name": name }),
            State::Cancelled => json!({ "state": "cancelled" }),
            State::Expired => json!({ "state": "expired" }),
            State::Failed(error) => json!({ "state": "failed", "error": error }),
        }
    }

    /// The name the confirmation asks to pair, while one waits.
    pub fn pair_waiting_name(&self) -> Option<String> {
        match self.pairing.lock().unwrap().as_ref()?.state() {
            State::Confirm(r) => Some(r.name),
            _ => None,
        }
    }

    /// **Pair "<name>"**, after the owner authenticated.
    pub fn pair_accept(&self) {
        if let Some(pairing) = self.pairing.lock().unwrap().as_ref() {
            pairing.accept();
        }
    }

    /// Cancel, or the sheet closed: the pairing server closes, and the relay stops admitting its one-time key.
    pub fn pair_cancel(&'static self) {
        let pairing = self.pairing.lock().unwrap().take();
        if let Some(pairing) = pairing {
            pairing.cancel();
            let ended = self.pairing_keys.lock().unwrap().clone();
            // Let an accepted pairing finish its answer before the one-time key is withdrawn.
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_secs(2));
                drop(pairing);
                {
                    // A pairing started meanwhile has its own keys: leave them admitted.
                    let mut keys = self.pairing_keys.lock().unwrap();
                    if *keys != ended {
                        return;
                    }
                    keys.clear();
                }
                let _ = self.register();
            });
        }
    }

    /// Unpair…, after the owner authenticated: the device's keys stop working at once.
    pub fn unpair(&self, device_id: &str) -> Result<bool, String> {
        let removed = self.hub.unpair(device_id)?;
        // The hub serves the device nothing from here on; the relay admits its key until it heard. One pushed off the list
        // of removed ones by this goes now.
        if removed && let Err(error) = self.register() {
            log::warn!("the relay keeps its earlier list until it can be reached: {error}");
        }
        Ok(removed)
    }
}
