//! Provider and service keys, kept in the device's Keychain; on Android in the
//! app's private storage, each encrypted by a key the Keystore holds.
//!
//! JavaScript never sees a key: the agent only learns which services have one
//! (`hasSecret`), and puts the placeholder `pi-host-key:<service>` where a key
//! goes. The host's fetch substitutes it, and only for that service's
//! allow-listed hosts ([`allowed_hosts`]).

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The Keychain service name every key is stored under; the account is the
/// key's service (`openai`, `deepseek`, …).
#[cfg(any(target_os = "macos", target_os = "ios"))]
const KEYCHAIN_SERVICE: &str = "dev.divergent.app.keys";

/// Services a key can be saved for.
pub const SERVICES: &[&str] = &["openai", "openrouter", "deepseek", "brave", "amap"];

/// The hosts a service's key may be sent to. A keyed request to any other
/// host is refused before it leaves the device.
pub fn allowed_hosts(service: &str) -> &'static [&'static str] {
    match service {
        "openai" => &["api.openai.com"],
        "openrouter" => &["openrouter.ai"],
        "deepseek" => &["api.deepseek.com"],
        "brave" => &["api.search.brave.com"],
        "amap" => &["mcp.amap.com", "restapi.amap.com"],
        _ => &[],
    }
}

pub fn is_service(service: &str) -> bool {
    SERVICES.contains(&service) || is_mcp(service)
}

/// An MCP server's Authorization token is saved as `mcp-<server id>`, bound to
/// the address (scheme, host and port) it was entered for.
pub const MCP_PREFIX: &str = "mcp-";

pub fn is_mcp(service: &str) -> bool {
    service
        .strip_prefix(MCP_PREFIX)
        .is_some_and(|id| (4..=24).contains(&id.len()) && id.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit()))
}

/// The origin a token is bound to: scheme, host and port, with the scheme's
/// default port written out.
pub fn origin_of(url: &reqwest::Url) -> String {
    format!(
        "{}://{}:{}",
        url.scheme(),
        url.host_str().unwrap_or_default().to_ascii_lowercase(),
        url.port_or_known_default().unwrap_or(0)
    )
}

/// Saves an MCP server's Authorization header value for `origin`.
pub fn set_mcp_token(service: &str, origin: &str, header: &str) -> Result<(), String> {
    if !is_mcp(service) {
        return Err(format!("Unknown server token {service}"));
    }
    if header.chars().any(|c| c.is_control()) {
        return Err("The token has invalid characters".into());
    }
    let stored = serde_json::json!({ "origin": origin, "value": header }).to_string();
    write(service, &stored)
}

/// The saved header value of an MCP token, when `url` has its origin.
fn mcp_token(service: &str, url: &reqwest::Url) -> Result<String, String> {
    let stored = get(service).ok_or("This server's token isn't on this device")?;
    let parsed: serde_json::Value = serde_json::from_str(&stored).map_err(|_| "This server's token is damaged; save it again")?;
    let origin = parsed.get("origin").and_then(|v| v.as_str()).unwrap_or_default();
    if origin != origin_of(url) {
        return Err(format!("This server's token may not be sent to {}", url.host_str().unwrap_or_default()));
    }
    Ok(parsed.get("value").and_then(|v| v.as_str()).unwrap_or_default().to_owned())
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod store {
    use super::KEYCHAIN_SERVICE;
    use security_framework::passwords;

    /// `errSecItemNotFound`.
    const NOT_FOUND: i32 = -25300;

    pub fn read(service: &str) -> Result<Option<String>, super::Unreadable> {
        if super::fallback::enabled() {
            let kept = super::fallback::read(service);
            if !cfg!(target_os = "ios") || matches!(kept, Ok(Some(_))) {
                return kept;
            }
        }
        match passwords::get_generic_password(KEYCHAIN_SERVICE, service) {
            Ok(bytes) => Ok(String::from_utf8(bytes).ok()),
            Err(error) if error.code() == NOT_FOUND => Ok(None),
            Err(_) => Err(super::Unreadable),
        }
    }

    pub fn set(service: &str, value: &str) -> Result<(), String> {
        if super::fallback::enabled() && !cfg!(target_os = "ios") {
            return super::fallback::set(service, value);
        }
        match passwords::set_generic_password(KEYCHAIN_SERVICE, service, value.as_bytes()) {
            Ok(()) => {
                #[cfg(target_os = "ios")]
                keep_readable();
                Ok(())
            }
            Err(error) if super::fallback::enabled() => {
                log::warn!("Keychain unavailable ({error}); using the simulator's key file");
                super::fallback::set(service, value)
            }
            Err(error) => Err(format!("The Keychain refused the key: {error}")),
        }
    }

    pub fn delete(service: &str) -> Result<(), String> {
        let _ = super::fallback::delete(service);
        if super::fallback::enabled() && !cfg!(target_os = "ios") {
            return Ok(());
        }
        match passwords::delete_generic_password(KEYCHAIN_SERVICE, service) {
            Ok(()) => Ok(()),
            Err(error) if error.code() == NOT_FOUND => Ok(()),
            Err(error) => Err(format!("The Keychain refused to remove the key: {error}")),
        }
    }

    /// Lets every key be read while the iPhone or iPad is locked, once it was unlocked after a restart, those an earlier
    /// version stored too: routines call models on their own, and most background refreshes find the device locked.
    #[cfg(target_os = "ios")]
    pub fn keep_readable() {
        use objc2::runtime::AnyObject;
        use objc2_foundation::{NSDictionary, NSString};

        #[link(name = "Security", kind = "framework")]
        unsafe extern "C" {
            static kSecClass: &'static NSString;
            static kSecClassGenericPassword: &'static NSString;
            static kSecAttrService: &'static NSString;
            static kSecAttrAccessible: &'static NSString;
            static kSecAttrAccessibleAfterFirstUnlock: &'static NSString;
            fn SecItemUpdate(query: &NSDictionary<NSString, AnyObject>, attributes: &NSDictionary<NSString, AnyObject>) -> i32;
        }
        let service = NSString::from_str(KEYCHAIN_SERVICE);
        // SAFETY: constants of the Security framework, and its call with dictionaries of the values it documents.
        let status = unsafe {
            let query = NSDictionary::from_slices(&[kSecClass, kSecAttrService], &[kSecClassGenericPassword.as_ref(), service.as_ref()]);
            let change = NSDictionary::from_slices(&[kSecAttrAccessible], &[kSecAttrAccessibleAfterFirstUnlock.as_ref()]);
            SecItemUpdate(&query, &change)
        };
        // Not found: there is no key yet.
        if status != 0 && status != NOT_FOUND {
            log::warn!("Keychain: the keys can't be read while the device is locked ({status})");
        }
    }
}

/// Lets the keys stored be read while the device is locked (`store::keep_readable`).
#[cfg(target_os = "ios")]
pub fn keep_readable() {
    store::keep_readable();
}

/// Each key is a file in the app's private storage, encrypted (AES-256-GCM) by a key the Android Keystore made and
/// never gives out: in the device's secure hardware where it has some. The file's name is authenticated with it, so
/// one service's key can't stand in for another's. The key needs no unlock, since routines call models on their own.
#[cfg(target_os = "android")]
mod store {
    use std::path::PathBuf;

    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use nsh::jni::JNIEnv;
    use nsh::jni::errors::Result as JniResult;
    use nsh::jni::objects::{JByteArray, JObject, JValue};

    const ALIAS: &str = "dev.divergent.app.keys";
    const ENCRYPT: i32 = 1;
    const DECRYPT: i32 = 2;
    /// `KeyProperties.PURPOSE_ENCRYPT | PURPOSE_DECRYPT`.
    const PURPOSES: i32 = 3;

    fn path(service: &str) -> Option<PathBuf> {
        let safe = !service.is_empty() && service.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
        if safe { Some(super::fallback::dir()?.join("keys").join(service)) } else { None }
    }

    fn strings<'a>(env: &mut JNIEnv<'a>, value: &str) -> JniResult<JObject<'a>> {
        let array = env.new_object_array(1, "java/lang/String", JObject::null())?;
        let value = env.new_string(value)?;
        env.set_object_array_element(&array, 0, value)?;
        Ok(array.into())
    }

    /// The Keystore's key for this app, made the first time.
    fn master<'a>(env: &mut JNIEnv<'a>) -> JniResult<JObject<'a>> {
        // Two threads must not each make one: the later would replace the key the earlier encrypted with.
        static MAKING: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = MAKING.lock().unwrap_or_else(|e| e.into_inner());
        let provider = env.new_string("AndroidKeyStore")?;
        let alias = env.new_string(ALIAS)?;
        let store = env
            .call_static_method("java/security/KeyStore", "getInstance", "(Ljava/lang/String;)Ljava/security/KeyStore;", &[JValue::Object(&provider)])?
            .l()?;
        let none = JObject::null();
        env.call_method(&store, "load", "(Ljava/security/KeyStore$LoadStoreParameter;)V", &[JValue::Object(&none)])?;
        let key = env
            .call_method(&store, "getKey", "(Ljava/lang/String;[C)Ljava/security/Key;", &[JValue::Object(&alias), JValue::Object(&none)])?
            .l()?;
        if !key.is_null() {
            return Ok(key);
        }
        let builder = env.new_object(
            "android/security/keystore/KeyGenParameterSpec$Builder",
            "(Ljava/lang/String;I)V",
            &[JValue::Object(&alias), JValue::Int(PURPOSES)],
        )?;
        const BUILDER: &str = "Landroid/security/keystore/KeyGenParameterSpec$Builder;";
        let modes = strings(env, "GCM")?;
        env.call_method(&builder, "setBlockModes", format!("([Ljava/lang/String;){BUILDER}"), &[JValue::Object(&modes)])?;
        let paddings = strings(env, "NoPadding")?;
        env.call_method(&builder, "setEncryptionPaddings", format!("([Ljava/lang/String;){BUILDER}"), &[JValue::Object(&paddings)])?;
        env.call_method(&builder, "setKeySize", format!("(I){BUILDER}"), &[JValue::Int(256)])?;
        let spec = env.call_method(&builder, "build", "()Landroid/security/keystore/KeyGenParameterSpec;", &[])?.l()?;
        let aes = env.new_string("AES")?;
        let generator = env
            .call_static_method(
                "javax/crypto/KeyGenerator",
                "getInstance",
                "(Ljava/lang/String;Ljava/lang/String;)Ljavax/crypto/KeyGenerator;",
                &[JValue::Object(&aes), JValue::Object(&provider)],
            )?
            .l()?;
        env.call_method(&generator, "init", "(Ljava/security/spec/AlgorithmParameterSpec;)V", &[JValue::Object(&spec)])?;
        env.call_method(&generator, "generateKey", "()Ljavax/crypto/SecretKey;", &[])?.l()
    }

    fn cipher<'a>(env: &mut JNIEnv<'a>) -> JniResult<JObject<'a>> {
        let name = env.new_string("AES/GCM/NoPadding")?;
        env.call_static_method("javax/crypto/Cipher", "getInstance", "(Ljava/lang/String;)Ljavax/crypto/Cipher;", &[JValue::Object(&name)])?.l()
    }

    /// Runs the initialized `cipher` over `data`, with `service` authenticated beside it.
    fn finish(env: &mut JNIEnv<'_>, cipher: &JObject<'_>, service: &str, data: &[u8]) -> JniResult<Vec<u8>> {
        let bound = env.byte_array_from_slice(service.as_bytes())?;
        env.call_method(cipher, "updateAAD", "([B)V", &[JValue::Object(&bound)])?;
        let data = env.byte_array_from_slice(data)?;
        let out = JByteArray::from(env.call_method(cipher, "doFinal", "([B)[B", &[JValue::Object(&data)])?.l()?);
        env.convert_byte_array(&out)
    }

    /// The nonce the Keystore chose, and the sealed value.
    fn seal(service: &str, value: &str) -> JniResult<(Vec<u8>, Vec<u8>)> {
        nsh::with_env(|env| {
            let key = master(env)?;
            let cipher = cipher(env)?;
            env.call_method(&cipher, "init", "(ILjava/security/Key;)V", &[JValue::Int(ENCRYPT), JValue::Object(&key)])?;
            let nonce = JByteArray::from(env.call_method(&cipher, "getIV", "()[B", &[])?.l()?);
            let nonce = env.convert_byte_array(&nonce)?;
            Ok((nonce, finish(env, &cipher, service, value.as_bytes())?))
        })
    }

    fn open(service: &str, nonce: &[u8], sealed: &[u8]) -> JniResult<Vec<u8>> {
        nsh::with_env(|env| {
            let key = master(env)?;
            let cipher = cipher(env)?;
            let nonce = env.byte_array_from_slice(nonce)?;
            let spec = env.new_object("javax/crypto/spec/GCMParameterSpec", "(I[B)V", &[JValue::Int(128), JValue::Object(&nonce)])?;
            env.call_method(
                &cipher,
                "init",
                "(ILjava/security/Key;Ljava/security/spec/AlgorithmParameterSpec;)V",
                &[JValue::Int(DECRYPT), JValue::Object(&key), JValue::Object(&spec)],
            )?;
            finish(env, &cipher, service, sealed)
        })
    }

    pub fn read(service: &str) -> Result<Option<String>, super::Unreadable> {
        let text = match std::fs::read_to_string(path(service).ok_or(super::Unreadable)?) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(_) => return Err(super::Unreadable),
        };
        let parts = text.trim().split_once('.').and_then(|(nonce, sealed)| Some((STANDARD.decode(nonce).ok()?, STANDARD.decode(sealed).ok()?)));
        // A damaged file holds no key.
        let Some((nonce, sealed)) = parts else { return Ok(None) };
        match open(service, &nonce, &sealed) {
            Ok(value) => Ok(String::from_utf8(value).ok()),
            Err(error) => {
                log::warn!("the Keystore couldn't open the {service} key: {error}");
                Err(super::Unreadable)
            }
        }
    }

    pub fn set(service: &str, value: &str) -> Result<(), String> {
        let path = path(service).ok_or("No key storage")?;
        let refused = |error: String| format!("The Keystore refused the key: {error}");
        let (nonce, sealed) = seal(service, value).map_err(|e| refused(e.to_string()))?;
        let folder = path.parent().ok_or("No key storage")?;
        std::fs::create_dir_all(folder).map_err(|e| refused(e.to_string()))?;
        // Whole or not at all: a crash halfway leaves the key that was there.
        let partial = path.with_extension("new");
        std::fs::write(&partial, format!("{}.{}", STANDARD.encode(nonce), STANDARD.encode(sealed))).map_err(|e| refused(e.to_string()))?;
        std::fs::rename(&partial, &path).map_err(|e| refused(e.to_string()))
    }

    pub fn delete(service: &str) -> Result<(), String> {
        match path(service).map(std::fs::remove_file) {
            Some(Err(error)) if error.kind() != std::io::ErrorKind::NotFound => Err(format!("The key couldn't be removed: {error}")),
            _ => Ok(()),
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "android")))]
mod store {
    pub fn read(service: &str) -> Result<Option<String>, super::Unreadable> {
        super::fallback::read(service)
    }
    pub fn set(service: &str, value: &str) -> Result<(), String> {
        super::fallback::set(service, value)
    }
    pub fn delete(service: &str) -> Result<(), String> {
        super::fallback::delete(service)
    }
}

/// A key file for the iOS Simulator only, whose ad hoc builds have no
/// Keychain entitlement. Device and Mac builds never use it, and Android keeps
/// its encrypted keys in the same folder's `keys`.
#[cfg_attr(target_os = "android", allow(dead_code))]
mod fallback {
    use std::path::PathBuf;
    use std::sync::OnceLock;

    static DIR: OnceLock<PathBuf> = OnceLock::new();

    pub fn set_dir(dir: PathBuf) {
        let _ = DIR.set(dir);
    }

    pub fn dir() -> Option<&'static PathBuf> {
        DIR.get()
    }

    /// The iOS Simulator; platforms the app isn't made for; and a debug build run with
    /// `DIVERGENT_DEV_KEYFILE=1` (unattended development runs, where a Keychain
    /// prompt for a rebuilt binary would block). Packaged builds never use it.
    pub fn enabled() -> bool {
        cfg!(all(target_os = "ios", target_abi = "sim"))
            || cfg!(not(any(target_os = "macos", target_os = "ios")))
            || (cfg!(debug_assertions) && std::env::var_os("DIVERGENT_DEV_KEYFILE").is_some())
    }

    fn path(service: &str) -> Option<PathBuf> {
        if !enabled() {
            return None;
        }
        Some(dir()?.join("sim-keys").join(service))
    }

    pub fn read(service: &str) -> Result<Option<String>, super::Unreadable> {
        match std::fs::read_to_string(path(service).ok_or(super::Unreadable)?) {
            Ok(value) => Ok(Some(value)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(_) => Err(super::Unreadable),
        }
    }

    pub fn set(service: &str, value: &str) -> Result<(), String> {
        let path = path(service).ok_or("No key storage")?;
        std::fs::create_dir_all(path.parent().unwrap()).map_err(|e| e.to_string())?;
        std::fs::write(path, value).map_err(|e| e.to_string())
    }

    pub fn delete(service: &str) -> Result<(), String> {
        if let Some(path) = path(service) {
            let _ = std::fs::remove_file(path);
        }
        Ok(())
    }
}

pub fn set_fallback_dir(dir: std::path::PathBuf) {
    fallback::set_dir(dir);
}

static OVERRIDES: std::sync::Mutex<Option<std::collections::HashMap<String, String>>> = std::sync::Mutex::new(None);

/// Keys held in memory for this process only, for the host's own tests and
/// tools in Rust. Never reachable from JavaScript or the UI.
pub fn set_process_key(service: &str, value: &str) {
    let mut overrides = OVERRIDES.lock().unwrap();
    overrides.get_or_insert_with(Default::default).insert(service.to_owned(), value.to_owned());
}

pub fn get(service: &str) -> Option<String> {
    if !is_service(service) {
        return None;
    }
    if let Some(value) = OVERRIDES.lock().unwrap().as_ref().and_then(|map| map.get(service).cloned()) {
        return Some(value);
    }
    stored(service).ok().flatten()
}

/// The store couldn't tell whether it holds a key, as on a locked device. Nobody is shown why.
struct Unreadable;

/// The value in the store: `Ok(None)` when it holds none, an error when it couldn't tell (a locked device).
fn stored(name: &str) -> Result<Option<String>, Unreadable> {
    Ok(store::read(name)?.filter(|value| !value.is_empty()))
}

/// Every write to the store goes through here or [`remove`], so what [`has_recent`] remembers never outlives one.
fn write(name: &str, value: &str) -> Result<(), String> {
    let written = store::set(name, value);
    PRESENCE.changed(name);
    written
}

fn remove(name: &str) -> Result<(), String> {
    let removed = store::delete(name);
    PRESENCE.changed(name);
    removed
}

/// Whether the service has a key, read from the store: for what decides on it, such as whether saving a key needs
/// authentication.
pub fn has(service: &str) -> bool {
    get(service).is_some()
}

/// Whether the service has a key, for the agent and the UI, which ask again for every view: read from the store at most
/// once in [`Presence::KEPT`], and again after any write of this process.
pub fn has_recent(service: &str) -> bool {
    if !is_service(service) {
        return false;
    }
    if OVERRIDES.lock().unwrap().as_ref().is_some_and(|map| map.contains_key(service)) {
        return true;
    }
    PRESENCE.has(service, Instant::now(), || stored(service).map(|value| value.is_some()))
}

static PRESENCE: Presence = Presence::new();

/// Which services had a key a moment ago: only whether, never the key.
struct Presence(Mutex<Known>);

struct Known {
    /// Whether the service had a key, and when that was asked.
    services: BTreeMap<String, (bool, Instant)>,
    /// How many writes there were: a read that one of them overtook isn't kept.
    writes: u64,
}

impl Presence {
    /// Nothing tells when another process changes the store (a second copy of the app, Keychain Access), so an answer
    /// counts only this long.
    const KEPT: Duration = Duration::from_secs(1);

    const fn new() -> Presence {
        Presence(Mutex::new(Known { services: BTreeMap::new(), writes: 0 }))
    }

    /// `read` is asked without the lock: it may take long, and a write must not wait for it.
    fn has(&self, service: &str, now: Instant, read: impl FnOnce() -> Result<bool, Unreadable>) -> bool {
        let writes = {
            let known = self.0.lock().unwrap();
            if let Some((has, at)) = known.services.get(service) {
                if now.saturating_duration_since(*at) < Self::KEPT {
                    return *has;
                }
            }
            known.writes
        };
        // A store that can't be read now may hold the key: it is asked again the next time.
        let Ok(has) = read() else { return false };
        let mut known = self.0.lock().unwrap();
        if known.writes == writes {
            known.services.insert(service.to_owned(), (has, now));
        }
        has
    }

    /// Called after a write, also one that failed: it may have changed something.
    fn changed(&self, service: &str) {
        let mut known = self.0.lock().unwrap();
        known.writes += 1;
        known.services.remove(service);
    }
}

pub fn set(service: &str, value: &str) -> Result<(), String> {
    if !is_service(service) {
        return Err(format!("Unknown service {service}"));
    }
    let value = value.trim();
    if value.is_empty() {
        return Err("The key is empty".into());
    }
    if value.chars().any(|c| c.is_control()) {
        return Err("The key has invalid characters".into());
    }
    write(service, value)
}

pub fn delete(service: &str) -> Result<(), String> {
    remove(service)
}

/// The app's own secrets (`private-…`: the webhook signing key, the backup key), kept in the Keychain beside the keys.
/// They are never services: no placeholder reaches them and `hasSecret` never reports them.
pub fn private_get(name: &str) -> Option<String> {
    name.starts_with("private-").then(|| stored(name).ok().flatten()).flatten()
}

pub fn private_set(name: &str, value: &str) -> Result<(), String> {
    if !name.starts_with("private-") {
        return Err("Not a private secret".into());
    }
    write(name, value)
}

pub fn private_delete(name: &str) -> Result<(), String> {
    remove(name)
}

/// The placeholder prefix the agent writes where a key goes.
pub const PLACEHOLDER: &str = "pi-host-key:";

/// Replaces every `pi-host-key:<service>` in `text` with the service's key,
/// when `url`'s host is on that service's allow list, or, for an MCP server's
/// token, when `url` has the origin the token was saved for. A token may itself
/// reference a built-in service's key (`Bearer pi-host-key:amap`), which goes
/// through the same check. Returns the new text and whether anything was
/// substituted, or an error naming why it refused.
pub fn substitute(text: &str, url: &reqwest::Url) -> Result<(String, bool), String> {
    let (once, keyed) = substitute_pass(text, url, true)?;
    if !keyed || !once.contains(PLACEHOLDER) {
        return Ok((once, keyed));
    }
    let (twice, _) = substitute_pass(&once, url, false)?;
    Ok((twice, true))
}

fn substitute_pass(text: &str, url: &reqwest::Url, tokens: bool) -> Result<(String, bool), String> {
    if !text.contains(PLACEHOLDER) {
        return Ok((text.to_owned(), false));
    }
    let host = url.host_str().unwrap_or_default();
    let mut out = String::with_capacity(text.len() + 64);
    let mut rest = text;
    let mut keyed = false;
    while let Some(index) = rest.find(PLACEHOLDER) {
        out.push_str(&rest[..index]);
        let after = &rest[index + PLACEHOLDER.len()..];
        let end = after
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
            .unwrap_or(after.len());
        let service = &after[..end];
        if is_mcp(service) {
            if !tokens {
                return Err("A server token can't refer to another server's token".into());
            }
            out.push_str(&mcp_token(service, url)?);
            keyed = true;
            rest = &after[end..];
            continue;
        }
        if !allowed_hosts(service).iter().any(|allowed| host.eq_ignore_ascii_case(allowed)) {
            return Err(format!("The {service} key may not be sent to {host}"));
        }
        let key = get(service).ok_or_else(|| format!("No {service} key on this device"))?;
        out.push_str(&key);
        keyed = true;
        rest = &after[end..];
    }
    out.push_str(rest);
    Ok((out, keyed))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn url(text: &str) -> reqwest::Url {
        reqwest::Url::parse(text).unwrap()
    }

    #[test]
    fn refuses_other_hosts() {
        let error = substitute("Bearer pi-host-key:openai", &url("https://evil.example.com/")).unwrap_err();
        assert!(error.contains("may not be sent"));
    }

    #[test]
    fn leaves_plain_text() {
        assert_eq!(substitute("Bearer abc", &url("https://api.openai.com/")).unwrap(), ("Bearer abc".into(), false));
    }

    #[test]
    fn server_tokens_stay_on_their_origin() {
        assert!(is_mcp("mcp-abcd12"));
        assert!(!is_mcp("mcp-AB"));
        assert_eq!(origin_of(&url("https://Example.com/mcp")), "https://example.com:443");
        // SAFETY: set before any other thread in this test reads the environment for keys.
        unsafe { std::env::set_var("DIVERGENT_DEV_KEYFILE", "1") };
        set_fallback_dir(std::env::temp_dir().join(format!("divergent-secrets-{}", std::process::id())));
        set_mcp_token("mcp-test01", "http://10.0.0.2:5230", "Bearer t0k").unwrap();
        let (text, keyed) = substitute("pi-host-key:mcp-test01", &url("http://10.0.0.2:5230/mcp")).unwrap();
        assert!(keyed && text == "Bearer t0k");
        assert!(substitute("pi-host-key:mcp-test01", &url("https://10.0.0.2:5230/mcp")).is_err());
        assert!(substitute("pi-host-key:mcp-test01", &url("http://10.0.0.2:5231/mcp")).is_err());
        set_mcp_token("mcp-test02", "https://mcp.amap.com:443", "Bearer pi-host-key:mcp-test01").unwrap();
        assert!(substitute("pi-host-key:mcp-test02", &url("https://mcp.amap.com/mcp")).is_err());
    }

    #[test]
    fn presence_is_read_once_and_again_after_a_while() {
        let (presence, start) = (Presence::new(), Instant::now());
        assert!(!presence.has("openai", start, || Ok(false)));
        assert!(!presence.has("openai", start + Presence::KEPT / 2, || panic!("still known")));
        // Another process saved a key, which nothing here tells.
        assert!(presence.has("openai", start + Presence::KEPT, || Ok(true)));
        assert!(presence.has("openai", start + Presence::KEPT, || panic!("still known")));
        // One service says nothing about another.
        assert!(!presence.has("brave", start + Presence::KEPT, || Ok(false)));
    }

    #[test]
    fn a_store_that_cant_be_read_is_asked_again() {
        let (presence, now) = (Presence::new(), Instant::now());
        assert!(!presence.has("openai", now, || Err(Unreadable)));
        assert!(presence.has("openai", now, || Ok(true)));
    }

    #[test]
    fn a_read_that_a_write_overtook_isnt_kept() {
        let (presence, now) = (Presence::new(), Instant::now());
        // The read found no key; one is saved before it returns.
        assert!(!presence.has("openai", now, || {
            presence.changed("openai");
            Ok(false)
        }));
        assert!(presence.has("openai", now, || Ok(true)));
        // The other way round: the key is removed under a read that still found it.
        presence.changed("openai");
        assert!(presence.has("openai", now, || {
            presence.changed("openai");
            Ok(true)
        }));
        assert!(!presence.has("openai", now, || Ok(false)));
    }

    /// Debug builds only: others have no key file, and would write to the Keychain.
    #[cfg(debug_assertions)]
    #[test]
    fn every_write_shows_at_once() {
        // SAFETY: as in `server_tokens_stay_on_their_origin`: the same value, set before this test reads a key.
        unsafe { std::env::set_var("DIVERGENT_DEV_KEYFILE", "1") };
        set_fallback_dir(std::env::temp_dir().join(format!("divergent-secrets-{}", std::process::id())));
        assert!(fallback::enabled());
        for _ in 0..2 {
            assert!(!has_recent("brave"));
            set("brave", "k").unwrap();
            assert!(has_recent("brave") && has("brave"));
            delete("brave").unwrap();
        }
        assert!(!has_recent("mcp-test03"));
        set_mcp_token("mcp-test03", "https://example.com:443", "Bearer t").unwrap();
        assert!(has_recent("mcp-test03"));
        delete("mcp-test03").unwrap();
        assert!(!has_recent("mcp-test03"));
        // A process key counts whatever is remembered; the app's own secrets and unknown names never do.
        assert!(!has_recent("mcp-test04"));
        set_process_key("mcp-test04", "t");
        assert!(has_recent("mcp-test04"));
        private_set("private-presence", "x").unwrap();
        assert!(!has_recent("private-presence") && !has_recent("unknown"));
        private_delete("private-presence").unwrap();
    }
}
