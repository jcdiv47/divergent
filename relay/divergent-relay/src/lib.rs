//! `divergent-relay`: the small server a household runs for its devices (docs/architecture/devices.md "The relay").
//! It never holds a key that opens what passes through it.
//!
//! This is its setup-kit mailbox (docs/architecture/setup-kits.md "Links"): it holds a sealed kit until it is claimed
//! or expires. Uploads, status and revocation need the relay token; claiming needs none, since the link opens the
//! kit. A kit is handed out once: claiming deletes it and leaves a tombstone until the kit's expiry, so a second claim
//! says the link was already used. Opening the link in a browser shows a page and never claims, so a link preview
//! can't use the claim up.
//!
//! Tunnel rendezvous and fallback are Tailscale's `derper`, which this relay admits keys for. Notifications for devices
//! that aren't connected are in [`push`].

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use serde_json::json;

pub mod apple;
pub mod push;
pub mod tunnel;

/// The largest sealed kit: a 256 KiB kit, its header byte, nonce and tag.
pub const MAX_SEALED: usize = 256 * 1024 + 1 + 24 + 16;
/// The longest a kit waits to be claimed: seven days.
pub const MAX_LIFETIME: u64 = 7 * 86_400;
/// The most kits waiting at once.
pub const MAX_WAITING: usize = 64;

/// Seconds since the Unix epoch.
pub fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// A kit ID: 16 random bytes in base64url, 22 characters.
pub fn id_ok(id: &str) -> bool {
    id.len() == 22 && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Kit {
    Waiting { blob: Vec<u8>, expires_at: u64 },
    /// Claimed: the blob is gone; the tombstone stays until the kit would have expired.
    Claimed { claimed_at: u64, expires_at: u64 },
}

impl Kit {
    fn expires_at(&self) -> u64 {
        match self {
            Kit::Waiting { expires_at, .. } | Kit::Claimed { expires_at, .. } => *expires_at,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Claim {
    Blob(Vec<u8>),
    AlreadyUsed,
    Gone,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Upload {
    Stored,
    Exists,
    TooLarge,
    BadExpiry,
    Full,
}

/// The kits on this relay, kept in memory and, with a folder, on disk so a restart keeps them.
pub struct Mailbox {
    kits: HashMap<String, Kit>,
    dir: Option<PathBuf>,
}

impl Mailbox {
    pub fn in_memory() -> Mailbox {
        Mailbox { kits: HashMap::new(), dir: None }
    }

    /// Opens the mailbox in `dir`, reading the kits a previous run left.
    pub fn open(dir: PathBuf) -> std::io::Result<Mailbox> {
        std::fs::create_dir_all(&dir)?;
        let mut kits = HashMap::new();
        for entry in std::fs::read_dir(&dir)? {
            let path = entry?.path();
            let Some(id) = path.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_suffix(".json")).map(str::to_owned) else { continue };
            if !id_ok(&id) {
                continue;
            }
            let Ok(Ok(meta)) = std::fs::read_to_string(&path).map(|t| serde_json::from_str::<serde_json::Value>(&t)) else { continue };
            let expires_at = meta["expiresAt"].as_u64().unwrap_or(0);
            let kit = match meta["claimedAt"].as_u64() {
                Some(claimed_at) => Kit::Claimed { claimed_at, expires_at },
                None => match std::fs::read(dir.join(format!("{id}.kit"))) {
                    Ok(blob) => Kit::Waiting { blob, expires_at },
                    Err(_) => continue,
                },
            };
            kits.insert(id, kit);
        }
        Ok(Mailbox { kits, dir: Some(dir) })
    }

    fn save(&self, id: &str) {
        let Some(dir) = &self.dir else { return };
        let meta = dir.join(format!("{id}.json"));
        let blob = dir.join(format!("{id}.kit"));
        let write = |path: &PathBuf, bytes: &[u8]| {
            let temporary = path.with_extension("tmp");
            std::fs::write(&temporary, bytes).and_then(|_| std::fs::rename(&temporary, path))
        };
        let missing_ok = |result: std::io::Result<()>| match result {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            other => other,
        };
        let result = match self.kits.get(id) {
            None => missing_ok(std::fs::remove_file(&blob)).and_then(|_| missing_ok(std::fs::remove_file(&meta))),
            Some(Kit::Waiting { blob: bytes, expires_at }) => {
                write(&blob, bytes).and_then(|_| write(&meta, json!({ "expiresAt": expires_at }).to_string().as_bytes()))
            }
            Some(Kit::Claimed { claimed_at, expires_at }) => {
                // The tombstone first, so a crash between the two never brings the blob back.
                write(&meta, json!({ "expiresAt": expires_at, "claimedAt": claimed_at }).to_string().as_bytes())
                    .and_then(|_| missing_ok(std::fs::remove_file(&blob)))
            }
        };
        if let Err(error) = result {
            log::error!("saving kit {id}: {error}");
        }
    }

    /// Drops every kit and tombstone whose expiry passed.
    pub fn sweep(&mut self, now: u64) {
        let gone: Vec<String> = self.kits.iter().filter(|(_, k)| k.expires_at() <= now).map(|(id, _)| id.clone()).collect();
        for id in gone {
            self.kits.remove(&id);
            self.save(&id);
        }
    }

    pub fn upload(&mut self, id: &str, blob: Vec<u8>, expires_in: u64, now: u64) -> Upload {
        self.sweep(now);
        if blob.len() > MAX_SEALED {
            return Upload::TooLarge;
        }
        if !(60..=MAX_LIFETIME).contains(&expires_in) {
            return Upload::BadExpiry;
        }
        if self.kits.contains_key(id) {
            return Upload::Exists;
        }
        if self.kits.values().filter(|k| matches!(k, Kit::Waiting { .. })).count() >= MAX_WAITING {
            return Upload::Full;
        }
        self.kits.insert(id.to_owned(), Kit::Waiting { blob, expires_at: now + expires_in });
        self.save(id);
        Upload::Stored
    }

    /// Hands a kit out once.
    pub fn claim(&mut self, id: &str, now: u64) -> Claim {
        self.sweep(now);
        let expires_at = match self.kits.get(id) {
            None => return Claim::Gone,
            Some(Kit::Claimed { .. }) => return Claim::AlreadyUsed,
            Some(Kit::Waiting { expires_at, .. }) => *expires_at,
        };
        let Some(Kit::Waiting { blob, .. }) = self.kits.insert(id.to_owned(), Kit::Claimed { claimed_at: now, expires_at }) else {
            unreachable!("checked above")
        };
        self.save(id);
        Claim::Blob(blob)
    }

    pub fn status(&mut self, id: &str, now: u64) -> Option<serde_json::Value> {
        self.sweep(now);
        self.kits.get(id).map(|kit| match kit {
            Kit::Waiting { expires_at, .. } => json!({ "state": "waiting", "expiresAt": expires_at }),
            Kit::Claimed { claimed_at, expires_at } => json!({ "state": "claimed", "claimedAt": claimed_at, "expiresAt": expires_at }),
        })
    }

    /// Revoke: deletes a kit, or a claimed kit's tombstone.
    pub fn revoke(&mut self, id: &str) -> bool {
        let removed = self.kits.remove(id).is_some();
        self.save(id);
        removed
    }
}

// ---- HTTP ------------------------------------------------------------------------------------------------------

pub struct Relay {
    pub mailbox: Mutex<Mailbox>,
    /// The relay token devices present as `Bearer <token>`.
    pub token: String,
    /// The clock, replaceable in tests.
    pub clock: Box<dyn Fn() -> u64 + Send + Sync>,
    /// `derper`'s place and the tunnel keys it admits.
    pub tunnel: tunnel::Tunnel,
    /// Sealed notifications until their devices collect them.
    pub push: Arc<push::Push>,
}

impl Relay {
    /// A relay with no DERP server (setup kits only).
    pub fn new(mailbox: Mailbox, token: String, clock: Box<dyn Fn() -> u64 + Send + Sync>) -> Relay {
        Relay { mailbox: Mutex::new(mailbox), token, clock, tunnel: tunnel::Tunnel::default(), push: Arc::default() }
    }
}

/// Compares in constant time, so the relay token can't be guessed byte by byte.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

pub(crate) fn authorized(relay: &Relay, headers: &HeaderMap) -> bool {
    let presented = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer ")).unwrap_or_default();
    !relay.token.is_empty() && same(presented.as_bytes(), relay.token.as_bytes())
}

fn error(status: StatusCode, message: &str) -> Response {
    (status, [(header::CACHE_CONTROL, "no-store")], axum::Json(json!({ "error": message }))).into_response()
}

pub(crate) const UNAUTHORIZED: &str = "This relay token isn't right. Copy it from the relay again.";
const GONE: &str = "This setup link expired or was revoked. Ask for a new one.";
const USED: &str = "This setup link was already used.";

pub fn router(relay: Arc<Relay>) -> Router {
    Router::new()
        .route("/", get(home))
        .route("/k/{id}", get(page).put(upload).delete(revoke))
        .route("/k/{id}/claim", post(claim))
        .route("/k/{id}/status", get(status))
        .route("/derp/region", get(tunnel::region))
        .route("/tunnel/keys", axum::routing::put(tunnel::register))
        .route("/push", get(push::collect))
        .route("/push/taken", post(push::taken))
        .route("/push/apple", axum::routing::put(push::reach))
        .route("/push/{address}", axum::routing::put(push::put).delete(push::end))
        .route(tunnel::ADMIT_PATH, post(tunnel::admit))
        .layer(DefaultBodyLimit::max(MAX_SEALED))
        .with_state(relay)
}

async fn home() -> Html<&'static str> {
    Html("<!doctype html><meta charset=utf-8><title>Divergent relay</title><p>This is a Divergent relay.</p>")
}

async fn upload(State(relay): State<Arc<Relay>>, Path(id): Path<String>, headers: HeaderMap, body: Bytes) -> Response {
    if !authorized(&relay, &headers) {
        return error(StatusCode::UNAUTHORIZED, UNAUTHORIZED);
    }
    if !id_ok(&id) {
        return error(StatusCode::NOT_FOUND, GONE);
    }
    let expires_in = headers.get("divergent-expires-in").and_then(|v| v.to_str().ok()).and_then(|v| v.parse().ok()).unwrap_or(0);
    let now = (relay.clock)();
    match relay.mailbox.lock().unwrap().upload(&id, body.to_vec(), expires_in, now) {
        Upload::Stored => (StatusCode::CREATED, axum::Json(json!({ "expiresAt": now + expires_in }))).into_response(),
        Upload::Exists => error(StatusCode::CONFLICT, "A kit with this ID is already on the relay."),
        Upload::TooLarge => error(StatusCode::PAYLOAD_TOO_LARGE, "This setup kit is larger than 256 KiB."),
        Upload::BadExpiry => error(StatusCode::BAD_REQUEST, "A setup kit expires within seven days."),
        Upload::Full => error(StatusCode::TOO_MANY_REQUESTS, "The relay holds as many waiting kits as it can. Revoke one first."),
    }
}

async fn claim(State(relay): State<Arc<Relay>>, Path(id): Path<String>) -> Response {
    if !id_ok(&id) {
        return error(StatusCode::NOT_FOUND, GONE);
    }
    let now = (relay.clock)();
    match relay.mailbox.lock().unwrap().claim(&id, now) {
        Claim::Blob(blob) => (StatusCode::OK, [(header::CONTENT_TYPE, "application/octet-stream"), (header::CACHE_CONTROL, "no-store")], blob).into_response(),
        Claim::AlreadyUsed => error(StatusCode::GONE, USED),
        Claim::Gone => error(StatusCode::NOT_FOUND, GONE),
    }
}

async fn status(State(relay): State<Arc<Relay>>, Path(id): Path<String>, headers: HeaderMap) -> Response {
    if !authorized(&relay, &headers) {
        return error(StatusCode::UNAUTHORIZED, UNAUTHORIZED);
    }
    let now = (relay.clock)();
    match id_ok(&id).then(|| relay.mailbox.lock().unwrap().status(&id, now)).flatten() {
        Some(state) => axum::Json(state).into_response(),
        None => error(StatusCode::NOT_FOUND, GONE),
    }
}

async fn revoke(State(relay): State<Arc<Relay>>, Path(id): Path<String>, headers: HeaderMap) -> Response {
    if !authorized(&relay, &headers) {
        return error(StatusCode::UNAUTHORIZED, UNAUTHORIZED);
    }
    if id_ok(&id) {
        relay.mailbox.lock().unwrap().revoke(&id);
    }
    StatusCode::NO_CONTENT.into_response()
}

/// The link's page: what Divergent is, and Open in Divergent with the link's fragment, which never reaches the relay.
async fn page(Path(id): Path<String>, headers: HeaderMap) -> Response {
    let host = headers.get(header::HOST).and_then(|v| v.to_str().ok()).unwrap_or_default().to_ascii_lowercase();
    if !id_ok(&id) || host.is_empty() || !host.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-' || b == b':') {
        return error(StatusCode::NOT_FOUND, GONE);
    }
    let open = format!("divergent://kit?relay={host}&id={id}");
    let html = format!(
        "<!doctype html><meta charset=utf-8><meta name=viewport content=\"width=device-width\"><meta name=robots content=noindex>\
<title>A Divergent setup link</title><h1>A setup link for Divergent</h1>\
<p>Divergent is a personal assistant that runs on your own iPhone, iPad or Mac. Someone sent you a setup that starts it for you in one step.</p>\
<p><a href=\"https://apps.apple.com/app/divergent\">Get Divergent on the App Store</a></p>\
<p><a id=open href=\"{open}\">Open in Divergent</a></p>\
<script>document.getElementById('open').href='{open}'+location.hash</script>"
    );
    (StatusCode::OK, [(header::CACHE_CONTROL, "no-store"), (header::REFERRER_POLICY, "no-referrer")], Html(html)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use std::net::SocketAddr;
    use std::sync::atomic::{AtomicU64, Ordering};
    use tower::ServiceExt;

    const ID: &str = "AAAAAAAAAAAAAAAAAAAAAA";
    const DAY: u64 = 86_400;

    #[test]
    fn a_kit_is_handed_out_once() {
        let mut mailbox = Mailbox::in_memory();
        assert_eq!(mailbox.upload(ID, vec![1, 2, 3], 3 * DAY, 1000), Upload::Stored);
        assert_eq!(mailbox.claim(ID, 1001), Claim::Blob(vec![1, 2, 3]));
        assert_eq!(mailbox.claim(ID, 1002), Claim::AlreadyUsed);
        assert_eq!(mailbox.status(ID, 1003).unwrap()["state"], "claimed");
        // The tombstone stays until the kit would have expired; the ID can't be reused meanwhile.
        assert_eq!(mailbox.upload(ID, vec![9], DAY, 1004), Upload::Exists);
        assert_eq!(mailbox.claim(ID, 1000 + 3 * DAY), Claim::Gone);
    }

    #[test]
    fn an_unclaimed_kit_is_deleted_when_it_expires() {
        let mut mailbox = Mailbox::in_memory();
        mailbox.upload(ID, vec![1], DAY, 0);
        assert_eq!(mailbox.status(ID, DAY - 1).unwrap()["state"], "waiting");
        assert_eq!(mailbox.claim(ID, DAY), Claim::Gone);
        assert!(mailbox.kits.is_empty());
    }

    #[test]
    fn uploads_have_limits() {
        let mut mailbox = Mailbox::in_memory();
        assert_eq!(mailbox.upload(ID, vec![0; MAX_SEALED + 1], DAY, 0), Upload::TooLarge);
        assert_eq!(mailbox.upload(ID, vec![0], 8 * DAY, 0), Upload::BadExpiry);
        assert_eq!(mailbox.upload(ID, vec![0], 0, 0), Upload::BadExpiry);
        for i in 0..MAX_WAITING {
            assert_eq!(mailbox.upload(&format!("{i:0>22}"), vec![0], DAY, 0), Upload::Stored);
        }
        assert_eq!(mailbox.upload(ID, vec![0], DAY, 0), Upload::Full);
    }

    #[test]
    fn revoking_deletes_a_kit() {
        let mut mailbox = Mailbox::in_memory();
        mailbox.upload(ID, vec![1], DAY, 0);
        assert!(mailbox.revoke(ID));
        assert_eq!(mailbox.claim(ID, 1), Claim::Gone);
    }

    #[test]
    fn a_restart_keeps_kits_and_tombstones() {
        let dir = std::env::temp_dir().join(format!("divergent-relay-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let other = "BBBBBBBBBBBBBBBBBBBBBB";
        {
            let mut mailbox = Mailbox::open(dir.clone()).unwrap();
            mailbox.upload(ID, vec![7, 7], DAY, 0);
            mailbox.upload(other, vec![8], DAY, 0);
            assert_eq!(mailbox.claim(other, 5), Claim::Blob(vec![8]));
        }
        assert!(!dir.join(format!("{other}.kit")).exists(), "a claimed blob is deleted from disk");
        let mut mailbox = Mailbox::open(dir.clone()).unwrap();
        assert_eq!(mailbox.claim(other, 6), Claim::AlreadyUsed);
        assert_eq!(mailbox.claim(ID, 6), Claim::Blob(vec![7, 7]));
        mailbox.sweep(DAY);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn relay(clock: Arc<AtomicU64>) -> Router {
        router(Arc::new(Relay::new(Mailbox::in_memory(), "household-token".into(), Box::new(move || clock.load(Ordering::SeqCst)))))
    }

    async fn send(app: &Router, method: &str, uri: &str, token: Option<&str>, expires: Option<u64>, body: Vec<u8>) -> (StatusCode, Vec<u8>) {
        let mut request = Request::builder().method(method).uri(uri).header(header::HOST, "relay.example.com");
        if let Some(token) = token {
            request = request.header(header::AUTHORIZATION, format!("Bearer {token}"));
        }
        if let Some(expires) = expires {
            request = request.header("divergent-expires-in", expires.to_string());
        }
        let response = app.clone().oneshot(request.body(Body::from(body)).unwrap()).await.unwrap();
        let status = response.status();
        (status, response.into_body().collect().await.unwrap().to_bytes().to_vec())
    }

    #[tokio::test]
    async fn over_http_uploads_need_the_token_and_claims_dont() {
        let clock = Arc::new(AtomicU64::new(1000));
        let app = relay(clock.clone());
        let path = format!("/k/{ID}");
        assert_eq!(send(&app, "PUT", &path, None, Some(DAY), vec![1]).await.0, StatusCode::UNAUTHORIZED);
        assert_eq!(send(&app, "PUT", &path, Some("household-tokeN"), Some(DAY), vec![1]).await.0, StatusCode::UNAUTHORIZED);
        assert_eq!(send(&app, "PUT", &path, Some("household-token"), Some(DAY), vec![4, 2]).await.0, StatusCode::CREATED);
        // A browser or a link preview opening the link sees the page and claims nothing.
        let (status, page) = send(&app, "GET", &path, None, None, vec![]).await;
        assert_eq!(status, StatusCode::OK);
        let page = String::from_utf8(page).unwrap();
        assert!(page.contains(&format!("divergent://kit?relay=relay.example.com&id={ID}")) && page.contains("location.hash"));
        assert_eq!(send(&app, "GET", &format!("{path}/status"), None, None, vec![]).await.0, StatusCode::UNAUTHORIZED);
        let (_, state) = send(&app, "GET", &format!("{path}/status"), Some("household-token"), None, vec![]).await;
        assert!(String::from_utf8(state).unwrap().contains("waiting"));
        // The app claims without a token, once.
        assert_eq!(send(&app, "POST", &format!("{path}/claim"), None, None, vec![]).await, (StatusCode::OK, vec![4, 2]));
        let (status, body) = send(&app, "POST", &format!("{path}/claim"), None, None, vec![]).await;
        assert_eq!(status, StatusCode::GONE);
        assert!(String::from_utf8(body).unwrap().contains("already used"));
        let (_, state) = send(&app, "GET", &format!("{path}/status"), Some("household-token"), None, vec![]).await;
        assert!(String::from_utf8(state).unwrap().contains("claimed"));
    }

    #[test]
    fn a_borrowed_derp_region_is_handed_out_as_written() {
        let region = serde_json::json!({ "RegionID": 7, "RegionCode": "tok", "Nodes": [{ "Name": "7e", "RegionID": 7, "HostName": "derp7e.tailscale.com" }] });
        assert_eq!(tunnel::Derp::borrowed(region.clone()).unwrap().region(), region);
        assert!(tunnel::Derp::borrowed(serde_json::json!({ "RegionID": 7, "Nodes": [] })).is_err());
        assert!(tunnel::Derp::borrowed(serde_json::json!({ "Nodes": [{ "HostName": "derp.example.com" }] })).is_err());
        assert!(tunnel::Derp::borrowed(serde_json::json!({ "RegionID": 7, "Nodes": [{ "Name": "7e" }] })).is_err());
    }

    #[tokio::test]
    async fn derper_admits_only_registered_keys_and_only_asks_from_this_machine() {
        use axum::extract::connect_info::MockConnectInfo;
        let derp = tunnel::Derp::Own { host: "relay.example.com".into(), port: 8443, stun_port: Some(3478) };
        let state = Arc::new(Relay { tunnel: tunnel::Tunnel::new(Some(derp), None), ..Relay::new(Mailbox::in_memory(), "household-token".into(), Box::new(|| 0)) });
        let local = router(state.clone()).layer(MockConnectInfo(SocketAddr::from(([127, 0, 0, 1], 5000))));
        let remote = router(state.clone()).layer(MockConnectInfo(SocketAddr::from(([203, 0, 113, 9], 5000))));
        let hub = format!("nodekey:{}", "a1".repeat(32));
        let stranger = format!("nodekey:{}", "b2".repeat(32));
        let json = |app: &Router, method: &str, uri: &str, token: Option<&str>, body: serde_json::Value| {
            let app = app.clone();
            let mut request = Request::builder().method(method).uri(uri);
            // derper's admission request carries no content type.
            if uri != tunnel::ADMIT_PATH {
                request = request.header(header::CONTENT_TYPE, "application/json");
            }
            if let Some(token) = token {
                request = request.header(header::AUTHORIZATION, format!("Bearer {token}"));
            }
            let request = request.body(Body::from(body.to_string())).unwrap();
            async move {
                let response = app.oneshot(request).await.unwrap();
                let status = response.status();
                let bytes = response.into_body().collect().await.unwrap().to_bytes();
                (status, serde_json::from_slice::<serde_json::Value>(&bytes).unwrap_or(serde_json::Value::Null))
            }
        };
        // The region names derper; it needs the token.
        assert_eq!(json(&local, "GET", "/derp/region", None, serde_json::Value::Null).await.0, StatusCode::UNAUTHORIZED);
        let (_, region) = json(&local, "GET", "/derp/region", Some("household-token"), serde_json::Value::Null).await;
        assert_eq!(region["Nodes"][0]["HostName"], "relay.example.com");
        assert_eq!(region["Nodes"][0]["DERPPort"], 8443);
        // Registering keys needs the token and real keys.
        assert_eq!(json(&local, "PUT", "/tunnel/keys", None, serde_json::json!({ "keys": [hub] })).await.0, StatusCode::UNAUTHORIZED);
        assert_eq!(json(&local, "PUT", "/tunnel/keys", Some("household-token"), serde_json::json!({ "keys": ["nodekey:zz"] })).await.0, StatusCode::BAD_REQUEST);
        assert_eq!(json(&local, "PUT", "/tunnel/keys", Some("household-token"), serde_json::json!({ "keys": [hub] })).await.0, StatusCode::NO_CONTENT);
        let admit = |key: &str| serde_json::json!({ "NodePublic": key, "Source": "198.51.100.7" });
        assert_eq!(json(&local, "POST", tunnel::ADMIT_PATH, None, admit(&hub)).await.1["Allow"], true);
        assert_eq!(json(&local, "POST", tunnel::ADMIT_PATH, None, admit(&stranger)).await.1["Allow"], false);
        assert_eq!(json(&remote, "POST", tunnel::ADMIT_PATH, None, admit(&hub)).await.0, StatusCode::FORBIDDEN);
        // A new registration replaces the old one: an unpaired device's key stops being admitted.
        json(&local, "PUT", "/tunnel/keys", Some("household-token"), serde_json::json!({ "keys": [stranger] })).await;
        assert_eq!(json(&local, "POST", tunnel::ADMIT_PATH, None, admit(&hub)).await.1["Allow"], false);
    }

    #[test]
    fn registered_keys_survive_a_restart() {
        let file = std::env::temp_dir().join(format!("divergent-relay-keys-{}.json", std::process::id()));
        let key = format!("nodekey:{}", "c3".repeat(32));
        tunnel::Tunnel::new(None, Some(file.clone())).register(&[key.clone()]).unwrap();
        assert!(tunnel::Tunnel::new(None, Some(file.clone())).admits(&key));
        let _ = std::fs::remove_file(file);
    }

    #[tokio::test]
    async fn over_http_expiry_and_revocation() {
        let clock = Arc::new(AtomicU64::new(0));
        let app = relay(clock.clone());
        let path = format!("/k/{ID}");
        send(&app, "PUT", &path, Some("household-token"), Some(DAY), vec![1]).await;
        clock.store(DAY, Ordering::SeqCst);
        assert_eq!(send(&app, "POST", &format!("{path}/claim"), None, None, vec![]).await.0, StatusCode::NOT_FOUND);
        send(&app, "PUT", &path, Some("household-token"), Some(DAY), vec![1]).await;
        assert_eq!(send(&app, "DELETE", &path, None, None, vec![]).await.0, StatusCode::UNAUTHORIZED);
        assert_eq!(send(&app, "DELETE", &path, Some("household-token"), None, vec![]).await.0, StatusCode::NO_CONTENT);
        assert_eq!(send(&app, "POST", &format!("{path}/claim"), None, None, vec![]).await.0, StatusCode::NOT_FOUND);
        assert_eq!(send(&app, "PUT", &path, Some("household-token"), Some(DAY), vec![0; MAX_SEALED + 1]).await.0, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(send(&app, "POST", "/k/not-an-id/claim", None, None, vec![]).await.0, StatusCode::NOT_FOUND);
    }
}
