//! This device's place in a space on a server (docs/architecture/devices.md): the one [`client::SpaceClient`] of the app,
//! with its secrets in the Keychain and its approval key in the Secure Enclave where the app can use one.
//!
//! The UI hears `space-status` whenever something about it changes, `space-message` with each message of the space,
//! `space-gone` at the end of a connection, and `space-removed` when another device removed this one.

pub mod client;

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use serde_json::Value;
use zeroize::Zeroizing;

use crate::secrets::space as keys;
use crate::tunnel::device::Approver;
use client::{Home, SpaceClient};

const SECRETS: &str = "space";
/// The approval key where there is no Secure Enclave to make it in.
#[cfg(not(all(target_os = "ios", not(target_abi = "sim"))))]
const APPROVAL: &str = "space-approval";

static SPACE: OnceLock<Arc<SpaceClient>> = OnceLock::new();

pub fn init(dir: PathBuf, emit: impl Fn(String) + Send + Sync + 'static) {
    SPACE.get_or_init(|| SpaceClient::open(dir, Box::new(App), Box::new(move |message: Value| emit(message.to_string()))));
}

pub fn get() -> Result<&'static Arc<SpaceClient>, String> {
    SPACE.get().ok_or_else(|| "The agent is not running".into())
}

/// Runs what blocks (the network, authentication) away from the UI's thread.
pub async fn away<T: Send + 'static>(work: impl FnOnce(&Arc<SpaceClient>) -> Result<T, String> + Send + 'static) -> Result<T, String> {
    let space = get()?;
    let (sender, receiver) = tokio::sync::oneshot::channel();
    std::thread::spawn(move || sender.send(work(space)));
    receiver.await.map_err(|e| e.to_string())?
}

struct App;

impl Home for App {
    fn read(&self) -> Result<Option<Zeroizing<String>>, ()> {
        keys::read(SECRETS).map(|text| text.map(Zeroizing::new)).map_err(drop)
    }

    fn write(&self, secrets: &str) -> Result<(), String> {
        keys::set(SECRETS, secrets)
    }

    fn erase(&self) {
        if let Err(error) = keys::delete(SECRETS) {
            log::warn!("the keys of a space this device left couldn't be deleted: {error}");
        }
    }

    #[cfg(all(target_os = "ios", not(target_abi = "sim")))]
    fn approver(&self, new: bool) -> Result<Arc<dyn Approver>, String> {
        use crate::tunnel::device::enclave::EnclaveApprover;
        if new {
            EnclaveApprover::delete_all(EnclaveApprover::SPACE);
        }
        Ok(Arc::new(EnclaveApprover::load_or_create(EnclaveApprover::SPACE)?))
    }

    #[cfg(not(all(target_os = "ios", not(target_abi = "sim"))))]
    fn approver(&self, new: bool) -> Result<Arc<dyn Approver>, String> {
        use base64::Engine;
        use base64::engine::general_purpose::STANDARD;
        const DAMAGED: &str = "The approval key is damaged.";
        let kept = if new { None } else { keys::read(APPROVAL).map_err(|_| DAMAGED)?.map(Zeroizing::new) };
        let secret = match kept {
            Some(text) => Zeroizing::new(STANDARD.decode(text.as_bytes()).map_err(|_| DAMAGED)?),
            None if !new => return Err(DAMAGED.into()),
            None => {
                let mut bytes = Zeroizing::new(vec![0u8; 32]);
                getrandom::fill(&mut bytes).map_err(|e| e.to_string())?;
                keys::set(APPROVAL, &Zeroizing::new(STANDARD.encode(&*bytes)))?;
                bytes
            }
        };
        let secret = Zeroizing::new(<[u8; 32]>::try_from(secret.as_slice()).map_err(|_| DAMAGED)?);
        let authenticate = Box::new(|reason: &str| crate::host::runtime().block_on(crate::auth::authenticate(reason.to_owned())));
        Ok(Arc::new(crate::tunnel::device::SoftwareApprover::new(&secret, authenticate)?))
    }

    fn forget_approver(&self) {
        #[cfg(all(target_os = "ios", not(target_abi = "sim")))]
        crate::tunnel::device::enclave::EnclaveApprover::delete_all(crate::tunnel::device::enclave::EnclaveApprover::SPACE);
        #[cfg(not(all(target_os = "ios", not(target_abi = "sim"))))]
        let _ = keys::delete(APPROVAL);
    }

    fn name(&self) -> String {
        let name = crate::tunnel::link::device_name();
        match name.as_str() {
            // What a device says that doesn't tell its name.
            "localhost" | "iPhone" if cfg!(target_os = "macos") => "Mac".into(),
            "localhost" => "iPhone".into(),
            _ => name,
        }
    }

    fn platform(&self) -> &'static str {
        if cfg!(target_os = "macos") { "macos" } else { "ios" }
    }
}

#[cfg(test)]
mod tests;
