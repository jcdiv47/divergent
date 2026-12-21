//! Provider and service keys, kept in the device's Keychain.
//!
//! JavaScript never sees a key: the agent only learns which services have one
//! (`hasSecret`), and puts the placeholder `pi-host-key:<service>` where a key
//! goes. The host's fetch substitutes it, and only for that service's
//! allow-listed hosts ([`allowed_hosts`]).

/// The Keychain service name every key is stored under; the account is the
/// key's service (`openai`, `deepseek`, …).
#[cfg(any(target_os = "macos", target_os = "ios"))]
const KEYCHAIN_SERVICE: &str = "dev.divergent.app.keys";

/// Services a key can be saved for.
pub const SERVICES: &[&str] = &["openai", "anthropic", "openrouter", "deepseek", "brave", "amap"];

/// The hosts a service's key may be sent to. A keyed request to any other
/// host is refused before it leaves the device.
pub fn allowed_hosts(service: &str) -> &'static [&'static str] {
    match service {
        "openai" => &["api.openai.com"],
        "anthropic" => &["api.anthropic.com"],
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
    store::set(service, &stored)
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

    pub fn get(service: &str) -> Option<String> {
        if super::fallback::enabled() {
            if let Some(value) = super::fallback::get(service) {
                return Some(value);
            }
        }
        if super::fallback::enabled() && !cfg!(target_os = "ios") {
            return None;
        }
        passwords::get_generic_password(KEYCHAIN_SERVICE, service)
            .ok()
            .and_then(|bytes| String::from_utf8(bytes).ok())
    }

    pub fn set(service: &str, value: &str) -> Result<(), String> {
        if super::fallback::enabled() && !cfg!(target_os = "ios") {
            return super::fallback::set(service, value);
        }
        match passwords::set_generic_password(KEYCHAIN_SERVICE, service, value.as_bytes()) {
            Ok(()) => Ok(()),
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
            Err(error) if error.code() == -25300 => Ok(()), // errSecItemNotFound
            Err(error) => Err(format!("The Keychain refused to remove the key: {error}")),
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
mod store {
    pub fn get(service: &str) -> Option<String> {
        super::fallback::get(service)
    }
    pub fn set(service: &str, value: &str) -> Result<(), String> {
        super::fallback::set(service, value)
    }
    pub fn delete(service: &str) -> Result<(), String> {
        super::fallback::delete(service)
    }
}

/// A key file for the iOS Simulator only, whose ad hoc builds have no
/// Keychain entitlement. Device and Mac builds never use it.
mod fallback {
    use std::path::PathBuf;
    use std::sync::OnceLock;

    static DIR: OnceLock<PathBuf> = OnceLock::new();

    pub fn set_dir(dir: PathBuf) {
        let _ = DIR.set(dir);
    }

    /// The iOS Simulator; other non-Apple platforms; and a debug build run with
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
        Some(DIR.get()?.join("sim-keys").join(service))
    }

    pub fn get(service: &str) -> Option<String> {
        std::fs::read_to_string(path(service)?).ok()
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
    store::get(service).filter(|value| !value.is_empty())
}

pub fn has(service: &str) -> bool {
    get(service).is_some()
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
    store::set(service, value)
}

pub fn delete(service: &str) -> Result<(), String> {
    store::delete(service)
}

/// The app's own secrets (`private-…`: the webhook signing key, the backup key), kept in the Keychain beside the keys.
/// They are never services: no placeholder reaches them and `hasSecret` never reports them.
pub fn private_get(name: &str) -> Option<String> {
    name.starts_with("private-").then(|| store::get(name)).flatten().filter(|v| !v.is_empty())
}

pub fn private_set(name: &str, value: &str) -> Result<(), String> {
    if !name.starts_with("private-") {
        return Err("Not a private secret".into());
    }
    store::set(name, value)
}

pub fn private_delete(name: &str) -> Result<(), String> {
    store::delete(name)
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
}
