//! This device's relay (docs/architecture/devices.md "The relay"): its address and token from **Settings → Devices**,
//! the kit mailbox's HTTP calls, and the list of kits this device made, which holds no secret (only IDs, names and
//! expiries; the link that opens a kit is shown once and never kept).

use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Duration;

use serde_json::{Value, json};

/// The relay token's name among the app's own secrets.
pub const TOKEN: &str = "private-relay-token";

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Sets where the relay's address and the made-kit list live (the tenant's folder).
pub fn set_dir(dir: PathBuf) {
    let _ = DIR.set(dir);
}

fn path(name: &str) -> Result<PathBuf, String> {
    Ok(DIR.get().ok_or("The agent is not running")?.join(name))
}

/// The relay's address, a host with an optional port.
pub fn address() -> Option<String> {
    let text = std::fs::read_to_string(path("relay.json").ok()?).ok()?;
    serde_json::from_str::<Value>(&text).ok()?.get("address")?.as_str().map(str::to_owned)
}

/// Saves the relay's address (already checked by [`check_address`]).
pub fn set_address(address: Option<&str>) -> Result<(), String> {
    let file = path("relay.json")?;
    match address {
        Some(a) => std::fs::write(file, json!({ "address": a }).to_string()).map_err(|e| e.to_string()),
        None => {
            let _ = std::fs::remove_file(file);
            Ok(())
        }
    }
}

/// A relay address as Settings takes it: `relay.example.com` or `relay.example.com:8443`, lowercased.
pub fn check_address(text: &str) -> Result<String, String> {
    let text = text.trim().trim_start_matches("https://").trim_end_matches('/').to_ascii_lowercase();
    // A link built with it must read back: the same rules as a setup link's relay.
    super::seal::Link::new(&text, "AAAAAAAAAAAAAAAAAAAAAA", &[0; 32]).map(|link| link.relay)
}

/// A relay on this device itself (`localhost`, `127.0.0.1` or `[::1]`, any port). The app reaches it over plain HTTP,
/// since nothing leaves the device; it can connect devices but can't carry setup links, which others must reach.
pub fn on_this_device(relay: &str) -> bool {
    let Some(host) = reqwest::Url::parse(&format!("http://{relay}/")).ok().and_then(|u| u.host_str().map(str::to_owned)) else {
        return false;
    };
    host.eq_ignore_ascii_case("localhost") || host.trim_start_matches('[').trim_end_matches(']').parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

pub fn status() -> Value {
    json!({ "address": address(), "token": crate::secrets::private_get(TOKEN).is_some() })
}

async fn json_of(response: reqwest::Response) -> Result<Value, String> {
    let bytes = response.bytes().await.map_err(|e| e.to_string())?;
    serde_json::from_slice(&bytes).map_err(|e| e.to_string())
}

/// The kit mailbox on one relay.
pub struct Client {
    base: String,
    token: Option<String>,
    http: reqwest::Client,
}

impl Client {
    /// The relay at `relay`, over HTTPS. A debug build run with `DIVERGENT_DEV_RELAY_HTTP=1` uses plain HTTP, for a
    /// relay on this machine without TLS.
    pub fn for_relay(relay: &str, token: Option<String>) -> Client {
        let plain = cfg!(debug_assertions) && std::env::var_os("DIVERGENT_DEV_RELAY_HTTP").is_some();
        Client::with_base(format!("{}://{relay}", if plain { "http" } else { "https" }), token)
    }

    pub fn with_base(base: String, token: Option<String>) -> Client {
        let http = reqwest::Client::builder().timeout(Duration::from_secs(20)).build().expect("an HTTP client");
        Client { base, token, http }
    }

    /// This device's relay, with its token.
    pub fn configured() -> Result<Client, String> {
        let address = address().ok_or("Add your relay in Settings → Devices first.")?;
        let token = crate::secrets::private_get(TOKEN).ok_or("Add the relay's token in Settings → Devices first.")?;
        if on_this_device(&address) {
            return Ok(Client::with_base(format!("http://{address}"), Some(token)));
        }
        Ok(Client::for_relay(&address, Some(token)))
    }

    fn authorized(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.token {
            Some(token) => request.bearer_auth(token),
            None => request,
        }
    }

    async fn failed(response: reqwest::Response) -> String {
        let status = response.status();
        let body = json_of(response).await.unwrap_or(Value::Null);
        body.get("error").and_then(Value::as_str).map(str::to_owned).unwrap_or_else(|| format!("The relay answered {status}."))
    }

    fn unreachable(error: reqwest::Error) -> String {
        log::info!("relay: {error}");
        "Can't reach the relay. Check your connection and the relay's address.".into()
    }

    pub async fn upload(&self, id: &str, blob: Vec<u8>, expires_in: u64) -> Result<u64, String> {
        let request = self.http.put(format!("{}/k/{id}", self.base)).header("divergent-expires-in", expires_in.to_string()).body(blob);
        let response = self.authorized(request).send().await.map_err(Self::unreachable)?;
        if !response.status().is_success() {
            return Err(Self::failed(response).await);
        }
        let body = json_of(response).await?;
        Ok(body["expiresAt"].as_u64().unwrap_or(0))
    }

    /// Claims a kit, once. Needs no token.
    pub async fn claim(&self, id: &str) -> Result<Vec<u8>, String> {
        let response = self.http.post(format!("{}/k/{id}/claim", self.base)).send().await.map_err(Self::unreachable)?;
        if !response.status().is_success() {
            return Err(Self::failed(response).await);
        }
        let blob = response.bytes().await.map_err(Self::unreachable)?;
        if blob.len() > super::seal::MAX_SEALED {
            return Err("This setup kit is larger than 256 KiB.".into());
        }
        Ok(blob.to_vec())
    }

    /// `{ state: "waiting" | "claimed", claimedAt? }`, or `None` once the kit expired or was revoked.
    pub async fn status(&self, id: &str) -> Result<Option<Value>, String> {
        let response = self.authorized(self.http.get(format!("{}/k/{id}/status", self.base))).send().await.map_err(Self::unreachable)?;
        if response.status() == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }
        if !response.status().is_success() {
            return Err(Self::failed(response).await);
        }
        json_of(response).await.map(Some)
    }

    /// Where the relay's `derper` listens, as the DERP region a hub names in its tunnel address.
    pub async fn region(&self) -> Result<Value, String> {
        let response = self.authorized(self.http.get(format!("{}/derp/region", self.base))).send().await.map_err(Self::unreachable)?;
        if !response.status().is_success() {
            return Err(Self::failed(response).await);
        }
        json_of(response).await
    }

    /// Replaces the tunnel keys the relay's `derper` admits.
    pub async fn register_keys(&self, keys: &[String]) -> Result<(), String> {
        let body = json!({ "keys": keys }).to_string();
        let request = self.http.put(format!("{}/tunnel/keys", self.base)).header("content-type", "application/json").body(body);
        let response = self.authorized(request).send().await.map_err(Self::unreachable)?;
        if !response.status().is_success() {
            return Err(Self::failed(response).await);
        }
        Ok(())
    }

    pub async fn revoke(&self, id: &str) -> Result<(), String> {
        let response = self.authorized(self.http.delete(format!("{}/k/{id}", self.base))).send().await.map_err(Self::unreachable)?;
        if !response.status().is_success() {
            return Err(Self::failed(response).await);
        }
        Ok(())
    }
}

// ---- kits this device made ------------------------------------------------------------------------------------

/// `[{ id, relay, name, expiresAt }]`: no link, secret or PIN.
pub fn made() -> Vec<Value> {
    path("kits-made.json")
        .ok()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|t| serde_json::from_str::<Vec<Value>>(&t).ok())
        .unwrap_or_default()
}

pub fn save_made(list: &[Value]) -> Result<(), String> {
    std::fs::write(path("kits-made.json")?, Value::Array(list.to_vec()).to_string()).map_err(|e| e.to_string())
}

pub fn remember(id: &str, relay: &str, name: &str, expires_at: u64) -> Result<(), String> {
    let mut list = made();
    list.retain(|k| k["id"] != id);
    list.push(json!({ "id": id, "relay": relay, "name": name, "expiresAt": expires_at }));
    save_made(&list)
}

#[cfg(test)]
mod tests {
    use super::on_this_device;

    #[test]
    fn only_loopback_relays_are_on_this_device() {
        for local in ["localhost", "localhost:8470", "127.0.0.1:8470", "[::1]:8470", "LOCALHOST"] {
            assert!(on_this_device(local), "{local}");
        }
        for remote in ["relay.example.com", "localhost.example.com", "10.0.0.2:8470", "127.0.0.1.example.com", "[fd7a::1]"] {
            assert!(!on_this_device(remote), "{remote}");
        }
    }
}
