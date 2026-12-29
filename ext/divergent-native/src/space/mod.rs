//! This device's place in a space on a server (docs/architecture/devices.md): the one [`client::SpaceClient`] of the app,
//! with its secrets in the Keychain or Keystore and its approval key in the device's secure hardware.
//!
//! The UI hears `space-status` whenever something about it changes, `space-message` with each message of the space,
//! `space-gone` at the end of a connection, and `space-removed` when another device removed this one.

pub mod approver;
pub mod client;
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
pub mod collect;
pub mod copy;

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

#[cfg(not(any(target_os = "android", all(target_os = "ios", not(target_abi = "sim")))))]
use base64::Engine;
#[cfg(not(any(target_os = "android", all(target_os = "ios", not(target_abi = "sim")))))]
use base64::engine::general_purpose::STANDARD;
use serde_json::Value;
use zeroize::Zeroizing;

use crate::secrets as keys;
use approver::Approver;
use client::{Home, SpaceClient};

const SECRETS: &str = "space";
/// The key of this device's copy.
const COPY: &str = "space-copy";
/// Where this device collects its notifications, and what opens them ([`collect::Place`]).
pub const PLACE: &str = "space-push";
/// The approval key's handle on a Mac, or a software key.
#[cfg(not(any(target_os = "android", all(target_os = "ios", not(target_abi = "sim")))))]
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

/// A service as people know it, for what authentication says it is for.
pub fn service_name(service: &str) -> &str {
    match service {
        "openai" => "OpenAI",
        "openrouter" => "OpenRouter",
        "deepseek" => "DeepSeek",
        other => other,
    }
}

/// The name its owner gave the device in the system's settings, else its model.
#[cfg(target_os = "android")]
fn device_name() -> String {
    use nsh::jni::objects::{JObject, JString, JValue};
    let named = nsh::with_env(|env| {
        // SAFETY: the application context NSH keeps for the life of the process.
        let app = unsafe { JObject::from_raw(ndk_context::android_context().context().cast()) };
        let resolver = env.call_method(&app, "getContentResolver", "()Landroid/content/ContentResolver;", &[])?.l()?;
        let key = env.new_string("device_name")?;
        let mut name = env.call_static_method("android/provider/Settings$Global", "getString", "(Landroid/content/ContentResolver;Ljava/lang/String;)Ljava/lang/String;", &[JValue::Object(&resolver), JValue::Object(&key)])?.l()?;
        if name.is_null() {
            name = env.get_static_field("android/os/Build", "MODEL", "Ljava/lang/String;")?.l()?;
        }
        Ok(String::from(env.get_string(&JString::from(name))?))
    });
    named.ok().filter(|name| !name.trim().is_empty()).unwrap_or_else(|| "Android".into())
}

#[cfg(not(target_os = "android"))]
fn device_name() -> String {
    let mut buffer = [0u8; 256];
    // SAFETY: gethostname writes at most the buffer's length.
    let ok = unsafe { libc::gethostname(buffer.as_mut_ptr().cast(), buffer.len()) } == 0;
    let name = if ok { String::from_utf8_lossy(&buffer[..buffer.iter().position(|&b| b == 0).unwrap_or(0)]).into_owned() } else { String::new() };
    let name = name.trim_end_matches(".local").replace('-', " ");
    if name.trim().is_empty() { "iPhone".into() } else { name }
}

#[cfg(not(any(target_os = "android", all(target_os = "ios", not(target_abi = "sim")))))]
const DAMAGED: &str = "The approval key is damaged.";

/// A debug build that asks nobody (`DIVERGENT_DEV_SKIP_AUTH`), which the Secure Enclave would.
#[cfg(target_os = "macos")]
fn unattended() -> bool {
    cfg!(debug_assertions) && std::env::var_os("DIVERGENT_DEV_SKIP_AUTH").is_some()
}

/// The approval key where there is no secure hardware to make it in, or a new one.
#[cfg(not(any(target_os = "android", all(target_os = "ios", not(target_abi = "sim")))))]
fn software(new: bool) -> Result<Arc<dyn Approver>, String> {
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
    Ok(Arc::new(approver::SoftwareApprover::new(&secret, authenticate)?))
}

struct App;

impl Home for App {
    fn serves(&self) -> Vec<&'static str> {
        // Where the app can't read a position at all, another device is asked.
        let location = crate::location::available().then_some(crate::location::TOOL);
        location.into_iter().chain(crate::calendar::serves()).chain(crate::alarms::serves()).chain(cfg!(target_os = "ios").then_some(crate::photos::TOOL)).chain(crate::music::serves()).chain(crate::maps::HERE.then_some(crate::maps::TOOL)).chain(crate::health::here().then_some(crate::health::TOOL)).collect()
    }

    fn search_photos(&self, on: bool) {
        #[cfg(target_os = "ios")]
        crate::photos::device::turn(on);
        #[cfg(not(target_os = "ios"))]
        let _ = on;
    }

    fn keep_fresh(&self, on: bool) {
        #[cfg(target_os = "ios")]
        crate::refresh::ask(on);
        #[cfg(not(target_os = "ios"))]
        let _ = on;
    }

    fn ahead(&self, kind: &str, ask: bool) -> Result<serde_json::Value, String> {
        match kind {
            "location" => Ok(crate::host::runtime().block_on(crate::location::current(ask))),
            _ => crate::calendar::ahead(kind, ask),
        }
    }

    fn zone(&self) -> Option<String> {
        #[cfg(target_os = "android")]
        return crate::java::time_zone();
        #[cfg(not(target_os = "android"))]
        Some(crate::host::services::local_time_zone())
    }

    fn run_tool(&self, tool: &str, args: &serde_json::Value, here: bool) -> Result<serde_json::Value, String> {
        match tool {
            crate::location::TOOL => Ok(crate::host::runtime().block_on(crate::location::current(here))),
            #[cfg(target_os = "ios")]
            crate::photos::TOOL => crate::photos::device::run(args, here),
            crate::maps::TOOL => crate::maps::run(args),
            crate::health::TOOL => crate::health::run(args, here),
            _ if crate::music::TOOLS.contains(&tool) => crate::music::run(tool, args, here),
            _ if crate::alarms::TOOLS.contains(&tool) => crate::alarms::run(crate::secrets::folder().cloned(), tool, args, here),
            _ => crate::calendar::run(tool, args, here),
        }
    }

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
        use approver::enclave::EnclaveApprover;
        Ok(Arc::new(if new { EnclaveApprover::make()? } else { EnclaveApprover::load()? }))
    }

    #[cfg(target_os = "android")]
    fn approver(&self, new: bool) -> Result<Arc<dyn Approver>, String> {
        use approver::keystore::KeystoreApprover;
        Ok(Arc::new(if new { KeystoreApprover::make()? } else { KeystoreApprover::load()? }))
    }

    /// In the Secure Enclave, with its handle in the Keychain; else a software key there.
    #[cfg(target_os = "macos")]
    fn approver(&self, new: bool) -> Result<Arc<dyn Approver>, String> {
        use approver::enclave::EnclaveApprover;
        const HANDLE: &str = "enclave:";
        if new && !unattended() {
            match EnclaveApprover::make() {
                Ok(made) => {
                    keys::set(APPROVAL, &format!("{HANDLE}{}", STANDARD.encode(made.handle())))?;
                    return Ok(Arc::new(made));
                }
                // Every Mac with Apple silicon has one, and some before.
                Err(error) if cfg!(target_arch = "aarch64") => return Err(format!("This device couldn't sign: {error}")),
                Err(error) => log::warn!("no approval key in a Secure Enclave: {error}"),
            }
        }
        if !new && let Some(kept) = keys::read(APPROVAL).map_err(|_| DAMAGED)?.as_deref().and_then(|text| text.strip_prefix(HANDLE)) {
            let handle = STANDARD.decode(kept).map_err(|_| DAMAGED)?;
            return Ok(Arc::new(EnclaveApprover::with(handle).map_err(|_| approver::GONE)?));
        }
        software(new)
    }

    #[cfg(not(any(target_os = "macos", target_os = "android", all(target_os = "ios", not(target_abi = "sim")))))]
    fn approver(&self, new: bool) -> Result<Arc<dyn Approver>, String> {
        software(new)
    }

    fn forget_approver(&self) {
        #[cfg(all(target_os = "ios", not(target_abi = "sim")))]
        approver::enclave::EnclaveApprover::delete_all();
        #[cfg(target_os = "android")]
        approver::keystore::KeystoreApprover::delete();
        #[cfg(not(any(target_os = "android", all(target_os = "ios", not(target_abi = "sim")))))]
        let _ = keys::delete(APPROVAL);
    }

    fn copy_key(&self) -> Option<copy::Key> {
        use base64::Engine;
        use base64::engine::general_purpose::STANDARD;
        // One that can't be read now isn't replaced: the copy opens with no other.
        if let Some(text) = keys::read(COPY).ok()?.map(Zeroizing::new)
            && let Some(key) = STANDARD.decode(text.as_bytes()).ok().map(Zeroizing::new).and_then(|bytes| <[u8; 32]>::try_from(bytes.as_slice()).ok())
        {
            return Some(Zeroizing::new(key));
        }
        let mut key = Zeroizing::new([0u8; 32]);
        getrandom::fill(&mut *key).ok()?;
        keys::set(COPY, &Zeroizing::new(STANDARD.encode(*key))).inspect_err(|error| log::warn!("no key for this device's copy: {error}")).ok()?;
        Some(key)
    }

    fn keep_place(&self, place: Option<&collect::Place>) -> bool {
        let kept = keys::read(PLACE).ok().flatten().map(Zeroizing::new);
        let next = place.and_then(|place| serde_json::to_string(place).ok()).map(Zeroizing::new);
        if kept != next {
            let done = next.as_ref().map_or_else(|| keys::delete(PLACE), |next| keys::set(PLACE, next));
            if let Err(error) = done {
                log::warn!("where this device collects notifications couldn't be kept: {error}");
                return false;
            }
        }
        #[cfg(target_os = "android")]
        crate::connected::run(place.is_some());
        #[cfg(target_os = "ios")]
        crate::apple_push::follow(place);
        true
    }

    fn forget_copy_key(&self) {
        let _ = keys::delete(COPY);
    }

    fn name(&self) -> String {
        let name = device_name();
        match name.as_str() {
            // What a device says that doesn't tell its name.
            "localhost" | "iPhone" if cfg!(target_os = "macos") => "Mac".into(),
            "localhost" => "iPhone".into(),
            _ => name,
        }
    }

    fn platform(&self) -> &'static str {
        if cfg!(target_os = "macos") { "macos" } else if cfg!(target_os = "android") { "android" } else { "ios" }
    }
}

#[cfg(test)]
mod tests;
