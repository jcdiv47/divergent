//! Provider and service keys. Where they are kept is up to whoever runs the host, which gives it a [`KeyStore`]: the
//! app's is the device's Keychain or Keystore.
//!
//! JavaScript never sees a key: the agent only learns which services have one
//! (`hasSecret`), and puts the placeholder `pi-host-key:<service>` where a key
//! goes. The host's fetch substitutes it, and only for that service's
//! allow-listed hosts ([`allowed_hosts`]).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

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
    write(service, &bound(origin, header)?)
}

/// What is stored of a token: its header value, bound to `origin`.
fn bound(origin: &str, header: &str) -> Result<String, String> {
    if header.chars().any(|c| c.is_control()) {
        return Err("The token has invalid characters".into());
    }
    Ok(serde_json::json!({ "origin": origin, "value": header }).to_string())
}

/// A token as somebody typed it for the server at `address`, to be saved with [`set`]. One without a scheme of its own is
/// a bearer token.
pub fn typed_token(address: &str, token: &str) -> Result<String, String> {
    let url = reqwest::Url::parse(address).ok().filter(|url| matches!(url.scheme(), "https" | "http") && url.host_str().is_some());
    let url = url.ok_or("Enter the server's full address, starting with https://.")?;
    let token = token.trim();
    if token.contains(' ') { bound(&origin_of(&url), token) } else { bound(&origin_of(&url), &format!("Bearer {token}")) }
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

/// Where this process keeps its keys: one name, one text.
pub trait KeyStore: Send + Sync {
    /// The value under `name`: `Ok(None)` when it holds none, an error when it couldn't tell.
    fn read(&self, name: &str) -> Result<Option<String>, Unreadable>;
    fn set(&self, name: &str, value: &str) -> Result<(), String>;
    /// Removing what isn't there succeeds.
    fn delete(&self, name: &str) -> Result<(), String>;
}

/// The store couldn't tell whether it holds a key, as on a locked device. Nobody is shown why.
#[derive(Debug, PartialEq)]
pub struct Unreadable;

static STORE: OnceLock<Box<dyn KeyStore>> = OnceLock::new();

/// Gives this process its key store, once: a later one is ignored. Without one no key can be read or saved.
pub fn use_store(store: impl KeyStore + 'static) {
    let _ = STORE.set(Box::new(store));
}

fn store() -> Option<&'static dyn KeyStore> {
    STORE.get().map(|store| &**store)
}

/// Keys as plain files in a folder, readable by this account only: for tests and development, never for anyone's real
/// keys.
pub struct FileStore(PathBuf);

impl FileStore {
    pub fn new(dir: PathBuf) -> Self {
        Self(dir)
    }

    fn path(&self, name: &str) -> Option<PathBuf> {
        let safe = !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
        safe.then(|| self.0.join(name))
    }
}

impl KeyStore for FileStore {
    fn read(&self, name: &str) -> Result<Option<String>, Unreadable> {
        match std::fs::read_to_string(self.path(name).ok_or(Unreadable)?) {
            Ok(value) => Ok(Some(value)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(_) => Err(Unreadable),
        }
    }

    fn set(&self, name: &str, value: &str) -> Result<(), String> {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let path = self.path(name).ok_or("No key storage")?;
        std::fs::create_dir_all(&self.0).map_err(|e| e.to_string())?;
        let file = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(path);
        file.and_then(|mut file| file.write_all(value.as_bytes())).map_err(|e| e.to_string())
    }

    fn delete(&self, name: &str) -> Result<(), String> {
        if let Some(path) = self.path(name) {
            let _ = std::fs::remove_file(path);
        }
        Ok(())
    }
}

static OVERRIDES: std::sync::Mutex<Option<std::collections::HashMap<String, String>>> = std::sync::Mutex::new(None);

/// Keys held in memory for this process only, for the host's own tests and
/// tools in Rust. Never reachable from JavaScript or the UI.
pub fn set_process_key(service: &str, value: &str) {
    let mut overrides = OVERRIDES.lock().unwrap();
    overrides.get_or_insert_with(Default::default).insert(service.to_owned(), value.to_owned());
}

/// The tokens of the connections the administrator shares with this space, as [`typed_token`] makes them. In memory
/// only, and before any the space has under the same name.
static LENT: Mutex<BTreeMap<String, String>> = Mutex::new(BTreeMap::new());

/// Takes the tokens there are now, in place of those before.
pub fn lend(tokens: BTreeMap<String, String>) {
    *LENT.lock().unwrap() = tokens;
}

pub fn get(service: &str) -> Option<String> {
    if !is_service(service) {
        return None;
    }
    if let Some(value) = LENT.lock().unwrap().get(service) {
        return Some(value.clone());
    }
    if let Some(value) = OVERRIDES.lock().unwrap().as_ref().and_then(|map| map.get(service).cloned()) {
        return Some(value);
    }
    stored(service).ok().flatten()
}

/// The value in the store: `Ok(None)` when it holds none, an error when it couldn't tell (a locked device).
fn stored(name: &str) -> Result<Option<String>, Unreadable> {
    Ok(store().ok_or(Unreadable)?.read(name)?.filter(|value| !value.is_empty()))
}

/// Every write to the store goes through here or [`remove`], so what [`has_recent`] remembers never outlives one.
fn write(name: &str, value: &str) -> Result<(), String> {
    let written = store().ok_or("No key storage")?.set(name, value);
    PRESENCE.changed(name);
    written
}

fn remove(name: &str) -> Result<(), String> {
    let removed = store().ok_or("No key storage")?.delete(name);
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
    if LENT.lock().unwrap().contains_key(service) {
        return true;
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

/// The app's own secrets (`private-…`: the webhook signing key, the backup key, the SSH key), kept in the store beside the keys.
/// They are never services: no placeholder reaches them and `hasSecret` never reports them.
pub fn private_get(name: &str) -> Option<String> {
    name.starts_with("private-").then(|| stored(name).ok().flatten()).flatten()
}

/// The same, telling none from one that can't be read now.
pub fn private_read(name: &str) -> Result<Option<String>, Unreadable> {
    if name.starts_with("private-") { stored(name) } else { Err(Unreadable) }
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

    /// Keys in files of the tests' own.
    fn files() {
        use_store(FileStore::new(std::env::temp_dir().join(format!("divergent-secrets-{}", std::process::id()))));
    }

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
        files();
        set_mcp_token("mcp-test01", "http://10.0.0.2:5230", "Bearer t0k").unwrap();
        let (text, keyed) = substitute("pi-host-key:mcp-test01", &url("http://10.0.0.2:5230/mcp")).unwrap();
        assert!(keyed && text == "Bearer t0k");
        assert!(substitute("pi-host-key:mcp-test01", &url("https://10.0.0.2:5230/mcp")).is_err());
        set("mcp-test05", &typed_token("https://example.com/", " t0k ").unwrap()).unwrap();
        assert_eq!(substitute("pi-host-key:mcp-test05", &url("https://example.com:443/mcp")).unwrap().0, "Bearer t0k");
        assert!(typed_token("https://example.com", "Token t0k").unwrap().contains("\"Token t0k\""));
        assert!(typed_token("file:///etc", "t").is_err() && typed_token("example.com", "t").is_err());
        assert!(substitute("pi-host-key:mcp-test01", &url("http://10.0.0.2:5231/mcp")).is_err());
        set_mcp_token("mcp-test02", "https://mcp.amap.com:443", "Bearer pi-host-key:mcp-test01").unwrap();
        assert!(substitute("pi-host-key:mcp-test02", &url("https://mcp.amap.com/mcp")).is_err());
    }

    #[test]
    fn a_lent_token_counts_while_it_is_lent_and_only_at_its_own_address() {
        files();
        lend([("mcp-shared01".into(), typed_token("http://10.0.0.3:80", "lent").unwrap())].into());
        assert!(has_recent("mcp-shared01"));
        assert_eq!(substitute("pi-host-key:mcp-shared01", &url("http://10.0.0.3/mcp")).unwrap().0, "Bearer lent");
        assert!(substitute("pi-host-key:mcp-shared01", &url("http://10.0.0.4/mcp")).is_err());
        lend(BTreeMap::new());
        assert!(!has_recent("mcp-shared01") && substitute("pi-host-key:mcp-shared01", &url("http://10.0.0.3/mcp")).is_err());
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

    #[test]
    fn a_file_store_keeps_each_key_to_this_account() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("divergent-filestore-{}", std::process::id()));
        let store = FileStore::new(dir.clone());
        assert_eq!(store.read("openai"), Ok(None));
        store.set("openai", "k").unwrap();
        assert_eq!(store.read("openai"), Ok(Some("k".into())));
        assert_eq!(std::fs::metadata(dir.join("openai")).unwrap().permissions().mode() & 0o777, 0o600);
        for name in ["", "../openai", "a/b"] {
            assert!(store.set(name, "k").is_err() && store.read(name).is_err(), "{name}");
        }
        store.delete("openai").unwrap();
        store.delete("openai").unwrap();
        assert_eq!(store.read("openai"), Ok(None));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn every_write_shows_at_once() {
        files();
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
