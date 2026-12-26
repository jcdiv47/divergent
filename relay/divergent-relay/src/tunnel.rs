//! The relay's side of the tunnel (docs/architecture/devices.md "The relay"): Tailscale's `derper` carries the
//! WireGuard packets, and this decides which tunnel keys it admits. A hub registers, with the relay token, every key
//! that may use the relay: its own server's, its paired devices', and a pairing code's one-time key. `derper` runs
//! with `--verify-client-url` pointing at [`ADMIT_PATH`] and `--verify-client-url-fail-open=false`, and is asked about
//! every key that connects; only callers on this machine get an answer.
//!
//! The hub also learns from here where `derper` listens, as the DERP region it embeds in its tunnel address.

use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use axum::Json;
use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use crate::Relay;

/// Where `derper` asks whether to admit a key.
pub const ADMIT_PATH: &str = "/derp/admit";
/// The most keys a server registers: for each space its own, its eight devices', those of the last eight it removed, and
/// a pairing code's two. That is room for fifty spaces.
pub const MAX_KEYS: usize = 1000;

/// The DERP server the hub's tunnel goes through.
#[derive(Debug, Clone)]
pub enum Derp {
    /// This relay's own `derper`, which admits only registered keys.
    Own {
        host: String,
        port: u16,
        /// STUN's port, or `None` for none.
        stun_port: Option<u16>,
    },
    /// A DERP region the relay doesn't run (one of Tailscale's public ones), in tailcat's JSON. Its operator decides
    /// which keys it admits; Tailscale's admit any.
    Borrowed(Value),
}

impl Derp {
    /// A borrowed region as Tailscale's DERP map writes one: a `RegionID` and at least one node with a `HostName`.
    pub fn borrowed(region: Value) -> Result<Derp, &'static str> {
        let id_ok = region.get("RegionID").and_then(Value::as_i64).is_some_and(|id| id > 0);
        let nodes = region.get("Nodes").and_then(Value::as_array);
        let nodes_ok = nodes.is_some_and(|n| !n.is_empty() && n.iter().all(|node| node.get("HostName").and_then(Value::as_str).is_some_and(|h| !h.is_empty())));
        if id_ok && nodes_ok { Ok(Derp::Borrowed(region)) } else { Err("A DERP region needs a RegionID and Nodes, each with a HostName.") }
    }

    /// The DERP region, in tailcat's JSON (Tailscale's DERPRegion with Go field names).
    pub fn region(&self) -> Value {
        match self {
            Derp::Own { host, port, stun_port } => json!({
                "RegionID": 900,
                "RegionCode": "home",
                "RegionName": "Household relay",
                "Nodes": [{
                    "Name": "900a",
                    "RegionID": 900,
                    "HostName": host,
                    "DERPPort": port,
                    "STUNPort": stun_port.map_or(-1, i32::from),
                }]
            }),
            Derp::Borrowed(region) => region.clone(),
        }
    }
}

/// The tunnel keys the relay admits, kept on disk so a restart keeps them.
#[derive(Default)]
pub struct Tunnel {
    pub derp: Option<Derp>,
    keys: Mutex<BTreeSet<String>>,
    file: Option<PathBuf>,
}

/// A tailcat node key in its text form: `nodekey:` and 64 hex digits.
pub fn key_ok(key: &str) -> bool {
    key.strip_prefix("nodekey:").is_some_and(|hex| hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
}

impl Tunnel {
    pub fn new(derp: Option<Derp>, file: Option<PathBuf>) -> Tunnel {
        let keys = file
            .as_ref()
            .and_then(|f| std::fs::read_to_string(f).ok())
            .and_then(|t| serde_json::from_str::<Vec<String>>(&t).ok())
            .map(|list| list.into_iter().filter(|k| key_ok(k)).collect())
            .unwrap_or_default();
        Tunnel { derp, keys: Mutex::new(keys), file }
    }

    /// Replaces the registered keys.
    pub fn register(&self, keys: &[String]) -> Result<(), &'static str> {
        if keys.len() > MAX_KEYS {
            return Err("Too many tunnel keys.");
        }
        if !keys.iter().all(|k| key_ok(k)) {
            return Err("That isn't a tunnel key.");
        }
        let set: BTreeSet<String> = keys.iter().map(|k| k.to_ascii_lowercase()).collect();
        if let Some(file) = &self.file {
            let list: Vec<&String> = set.iter().collect();
            let temporary = file.with_extension("tmp");
            if std::fs::write(&temporary, serde_json::to_string(&list).unwrap()).and_then(|_| std::fs::rename(&temporary, file)).is_err() {
                return Err("The relay couldn't save the keys.");
            }
        }
        *self.keys.lock().unwrap() = set;
        Ok(())
    }

    pub fn admits(&self, key: &str) -> bool {
        self.keys.lock().unwrap().contains(&key.to_ascii_lowercase())
    }
}

fn error(status: StatusCode, message: &str) -> Response {
    (status, Json(json!({ "error": message }))).into_response()
}

pub async fn region(State(relay): State<Arc<Relay>>, headers: HeaderMap) -> Response {
    if !crate::authorized(&relay, &headers) {
        return error(StatusCode::UNAUTHORIZED, crate::UNAUTHORIZED);
    }
    match &relay.tunnel.derp {
        Some(derp) => Json(derp.region()).into_response(),
        None => error(StatusCode::NOT_FOUND, "This relay names no DERP server, so it can't connect devices. Start it with --derp-host or --derp-region."),
    }
}

pub async fn register(State(relay): State<Arc<Relay>>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !crate::authorized(&relay, &headers) {
        return error(StatusCode::UNAUTHORIZED, crate::UNAUTHORIZED);
    }
    let keys: Option<Vec<String>> = body["keys"].as_array().map(|a| a.iter().filter_map(|k| k.as_str().map(str::to_owned)).collect());
    match keys.ok_or("Send the keys as a list.").and_then(|keys| relay.tunnel.register(&keys)) {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(message) => error(StatusCode::BAD_REQUEST, message),
    }
}

/// `derper`'s admission check: `{ NodePublic, Source }` in, `{ Allow }` out. Only `derper` on this machine asks. Its
/// request carries no content type, so the body is read as JSON whatever its headers say.
pub async fn admit(State(relay): State<Arc<Relay>>, ConnectInfo(peer): ConnectInfo<SocketAddr>, body: axum::body::Bytes) -> Response {
    if !peer.ip().is_loopback() {
        return StatusCode::FORBIDDEN.into_response();
    }
    let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let key = body["NodePublic"].as_str().unwrap_or_default();
    Json(json!({ "Allow": key_ok(key) && relay.tunnel.admits(key) })).into_response()
}
