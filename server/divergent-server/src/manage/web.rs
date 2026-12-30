//! The administrator's page (docs/architecture/administration.md "The administrator's page"): a listener on `127.0.0.1`
//! that serves one page and asks the manager over its socket, as the terminal does. It decides who may ask, and the
//! manager what may be done.
//!
//! Whoever signs in gets a token that the page keeps for its tab and sends in a header. A cookie would go to every other
//! service on the same host, whatever its port, and to requests that other sites make.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use argon2::{Algorithm, Argon2, Params, Version};
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::middleware::{Next, from_fn, from_fn_with_state};
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde_json::{Value, json};
use zeroize::Zeroizing;

const SHORTEST: usize = 12;
const LONGEST: usize = 256;
const SESSION: Duration = Duration::from_secs(12 * 60 * 60);
const MOST_SESSIONS: usize = 32;
/// How many wrong passwords in a row go without waiting, and the longest wait after more.
const FREE: u32 = 5;
const LONGEST_WAIT: u64 = 60;
/// How long the manager may take to answer.
const PATIENCE: Duration = Duration::from_secs(20);
/// The same for looking at a host, which may not answer at any of its addresses.
const LOOKING: Duration = Duration::from_secs(45);

// ---- the password ---------------------------------------------------------------------------------------------------

fn stretch(password: &str, salt: &[u8]) -> Result<Zeroizing<[u8; 32]>, String> {
    // 19 MiB and two passes: the manager's unit has little memory, and one is worked out at a time.
    let params = Params::new(19 << 10, 2, 1, Some(32)).map_err(|e| e.to_string())?;
    let mut hash = Zeroizing::new([0; 32]);
    Argon2::new(Algorithm::Argon2id, Version::V0x13, params).hash_password_into(password.as_bytes(), salt, &mut *hash).map_err(|e| e.to_string())?;
    Ok(hash)
}

/// What is kept of a password: `{ salt, hash }`.
pub fn seal(password: &str) -> Result<Value, String> {
    if !(SHORTEST..=LONGEST).contains(&password.chars().count()) {
        return Err(format!("Choose a password of {SHORTEST} to {LONGEST} characters."));
    }
    let mut salt = [0; 16];
    getrandom::fill(&mut salt).map_err(|e| e.to_string())?;
    let hash = stretch(password, &salt)?;
    Ok(json!({ "salt": URL_SAFE_NO_PAD.encode(salt), "hash": URL_SAFE_NO_PAD.encode(*hash) }))
}

fn is_right(password: &str, kept: &Value) -> bool {
    let bytes = |name: &str| URL_SAFE_NO_PAD.decode(kept[name].as_str().unwrap_or_default()).unwrap_or_default();
    let (salt, hash) = (bytes("salt"), Zeroizing::new(bytes("hash")));
    let Ok(typed) = stretch(password, &salt) else { return false };
    hash.len() == typed.len() && hash.iter().zip(typed.iter()).fold(0, |all, (a, b)| all | (a ^ b)) == 0
}

#[derive(Default)]
struct Tries {
    wrong: u32,
    until: Option<Instant>,
}

// ---- the listener ---------------------------------------------------------------------------------------------------

/// Listens until it is dropped, which also ends every session.
pub struct Listener {
    task: tokio::task::AbortHandle,
    page: Arc<Page>,
}

impl Drop for Listener {
    fn drop(&mut self) {
        self.task.abort();
        // Connections that are open outlive the task, and what they may do ends here.
        self.page.closed.store(true, Ordering::SeqCst);
        self.page.sessions.lock().unwrap().clear();
        *self.page.link.lock().unwrap() = None;
    }
}

struct Page {
    closed: AtomicBool,
    socket: PathBuf,
    password: Value,
    /// Held while a password is worked out, so that many at once don't get around the wait.
    tries: Mutex<Tries>,
    sessions: Mutex<HashMap<String, Instant>>,
    link: Mutex<Option<Link>>,
}

/// A code for a device, which is good while this connection to the manager is.
struct Link {
    stream: UnixStream,
    says: Arc<Mutex<Value>>,
}

impl Drop for Link {
    fn drop(&mut self) {
        let _ = self.stream.shutdown(std::net::Shutdown::Both);
    }
}

type Refusal = (StatusCode, Json<Value>);
type Answer = Result<Json<Value>, Refusal>;

fn refuse(status: StatusCode, why: impl Into<String>) -> Refusal {
    (status, Json(json!({ "error": why.into() })))
}

pub fn listen(port: u16, password: Value, socket: &Path) -> Result<Listener, String> {
    let until = Instant::now() + Duration::from_secs(1);
    let listener = loop {
        match std::net::TcpListener::bind(("127.0.0.1", port)) {
            Ok(listener) => break listener,
            // The page before this one may have the port for a moment more.
            Err(error) if error.kind() == std::io::ErrorKind::AddrInUse && Instant::now() < until => std::thread::sleep(Duration::from_millis(20)),
            Err(error) => return Err(format!("Port {port} is in use or not allowed: {error}")),
        }
    };
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    let page = Arc::new(Page { closed: AtomicBool::new(false), socket: socket.into(), password, tries: Mutex::default(), sessions: Mutex::default(), link: Mutex::default() });
    let app = Router::new()
        .route("/api/status", get(status))
        .route("/api/logout", post(logout))
        .route("/api/people", post(add))
        .route("/api/people/change", post(change))
        .route("/api/connections", post(connection))
        .route("/api/connections/look", post(look))
        .route("/api/link", post(link))
        .route("/api/link/end", post(end_link))
        .route_layer(from_fn_with_state(page.clone(), signed_in))
        .route("/api/login", post(login))
        .route("/", get(|| async { asset("text/html; charset=utf-8", include_str!("web/index.html")) }))
        .route("/page.js", get(|| async { asset("text/javascript; charset=utf-8", include_str!("web/page.js")) }))
        .route("/page.css", get(|| async { asset("text/css; charset=utf-8", include_str!("web/page.css")) }))
        .layer(DefaultBodyLimit::max(16 << 10))
        .layer(from_fn(guard))
        .with_state(page.clone());
    let task = divergent_host::runtime().spawn(async move {
        let Ok(listener) = tokio::net::TcpListener::from_std(listener) else { return };
        let _ = axum::serve(listener, app).await;
    });
    Ok(Listener { task: task.abort_handle(), page })
}

fn asset(kind: &'static str, text: &'static str) -> ([(header::HeaderName, &'static str); 1], &'static str) {
    ([(header::CONTENT_TYPE, kind)], text)
}

/// Nothing from elsewhere runs in the page, no other page shows it, and nothing of it is kept.
async fn guard(request: Request, next: Next) -> Response {
    let mut response = next.run(request).await;
    for (name, value) in [
        ("content-security-policy", "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
        ("x-content-type-options", "nosniff"),
        ("referrer-policy", "no-referrer"),
        ("cache-control", "no-store"),
    ] {
        response.headers_mut().insert(name, HeaderValue::from_static(value));
    }
    response
}

fn token(headers: &HeaderMap) -> Option<&str> {
    headers.get(header::AUTHORIZATION)?.to_str().ok()?.strip_prefix("Bearer ")
}

async fn signed_in(State(page): State<Arc<Page>>, request: Request, next: Next) -> Result<Response, Refusal> {
    let good = token(request.headers()).is_some_and(|token| page.sessions.lock().unwrap().get(token).is_some_and(|until| Instant::now() < *until));
    if good { Ok(next.run(request).await) } else { Err(refuse(StatusCode::UNAUTHORIZED, "Sign in again.")) }
}

/// Off the runtime's own threads: it waits for the manager, or works out a password.
async fn away(page: &Arc<Page>, work: impl FnOnce(&Page) -> Answer + Send + 'static) -> Answer {
    let page = page.clone();
    tokio::task::spawn_blocking(move || work(&page)).await.unwrap_or_else(|_| Err(refuse(StatusCode::INTERNAL_SERVER_ERROR, "That didn't work.")))
}

impl Page {
    fn check(&self, password: &Value) -> Result<(), Refusal> {
        let password = password.as_str().unwrap_or_default();
        let mut tries = self.tries.lock().unwrap();
        if let Some(left) = tries.until.and_then(|until| until.checked_duration_since(Instant::now())) {
            return Err(refuse(StatusCode::TOO_MANY_REQUESTS, format!("Too many wrong passwords. Try again in {} seconds.", left.as_secs() + 1)));
        }
        if is_right(password, &self.password) {
            *tries = Tries::default();
            return Ok(());
        }
        tries.wrong = tries.wrong.saturating_add(1);
        if tries.wrong >= FREE {
            tries.until = Some(Instant::now() + Duration::from_secs((1 << (tries.wrong - FREE).min(6)).min(LONGEST_WAIT)));
            log::warn!("{} wrong passwords in a row for the administrator's page", tries.wrong);
        }
        // Not 401, which says that the session is over.
        Err(refuse(StatusCode::FORBIDDEN, "That isn't the password."))
    }

    fn send(&self, message: &Value) -> Result<UnixStream, Refusal> {
        let gone = |_| refuse(StatusCode::SERVICE_UNAVAILABLE, "The manager doesn't answer.");
        let mut stream = UnixStream::connect(&self.socket).map_err(gone)?;
        stream.write_all(format!("{message}\n").as_bytes()).map_err(gone)?;
        Ok(stream)
    }

    fn ask(&self, message: &Value) -> Result<Value, Refusal> {
        self.ask_for(message, PATIENCE)
    }

    fn ask_for(&self, message: &Value, patience: Duration) -> Result<Value, Refusal> {
        let stream = self.send(message)?;
        let _ = stream.set_read_timeout(Some(patience));
        let mut line = String::new();
        let said = BufReader::new(stream).read_line(&mut line).ok().and_then(|_| serde_json::from_str::<Value>(&line).ok());
        let said = said.ok_or_else(|| refuse(StatusCode::SERVICE_UNAVAILABLE, "The manager doesn't answer."))?;
        if said["type"] == "failed" { Err(refuse(StatusCode::CONFLICT, said["error"].as_str().unwrap_or("That didn't work."))) } else { Ok(said) }
    }

    /// Asks for a code, in place of one that is shown.
    fn show_link(&self, id: &str, reset: bool) -> Result<(), Refusal> {
        let mut shown = self.link.lock().unwrap();
        if self.closed.load(Ordering::SeqCst) {
            return Err(refuse(StatusCode::SERVICE_UNAVAILABLE, "The page was turned off or has a new password."));
        }
        *shown = None;
        let stream = self.send(&json!({ "type": if reset { "reset" } else { "pair" }, "id": id }))?;
        let input = stream.try_clone().map_err(|e| refuse(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let says = Arc::new(Mutex::new(json!({ "id": id, "reset": reset, "state": "waiting" })));
        let heard = says.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(&input).lines().map_while(Result::ok) {
                let Ok(said) = serde_json::from_str::<Value>(&line) else { continue };
                let mut says = heard.lock().unwrap();
                match said["type"].as_str() {
                    Some("code") => (says["state"], says["link"], says["qr"]) = (json!("ready"), said["link"].clone(), qr(said["link"].as_str().unwrap_or_default())),
                    Some("joined") => *says = json!({ "id": says["id"], "reset": reset, "state": "joined", "name": said["name"] }),
                    Some("failed") => *says = json!({ "id": says["id"], "reset": reset, "state": "failed", "error": said["error"] }),
                    _ => continue,
                }
                if says["state"] != "ready" {
                    // Nothing more comes, and the page may be gone without a word.
                    let _ = input.shutdown(std::net::Shutdown::Both);
                    return;
                }
            }
            let mut says = heard.lock().unwrap();
            *says = json!({ "id": says["id"], "reset": reset, "state": "failed", "error": "The manager ended the connection. Ask for a new link." });
        });
        *shown = Some(Link { stream, says });
        Ok(())
    }

    fn status(&self) -> Answer {
        let said = self.ask(&json!({ "type": "status" }))?;
        let people: Vec<Value> = said["spaces"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|space| json!({ "id": space["id"], "name": space["name"], "administrator": space["administrator"], "state": space["state"], "erasedAt": space["erasedAt"], "notErased": space["notErased"], "running": space["running"], "health": space["health"], "backup": { "at": space["backup"]["at"], "error": space["backup"]["error"] } }))
            .collect();
        let link = self.link.lock().unwrap().as_ref().map(|link| link.says.lock().unwrap().clone());
        let backup = &said["backup"];
        Ok(Json(json!({ "name": said["name"], "version": said["version"], "relay": said["relay"], "backup": { "on": !backup["folder"].is_null(), "at": backup["at"], "error": backup["error"] }, "people": people, "log": said["log"], "connections": said["connections"], "link": link })))
    }
}

/// The code's squares, a string of 0 and 1 for each row.
fn qr(link: &str) -> Value {
    let Ok(code) = qrcode::QrCode::with_error_correction_level(link, qrcode::EcLevel::L) else { return Value::Null };
    let rows = code.to_colors().chunks(code.width()).map(|row| row.iter().map(|square| if *square == qrcode::Color::Dark { '1' } else { '0' }).collect::<String>()).collect::<Vec<_>>();
    json!(rows)
}

async fn login(State(page): State<Arc<Page>>, Json(asked): Json<Value>) -> Answer {
    away(&page, move |page| {
        page.check(&asked["password"])?;
        let mut random = [0; 32];
        getrandom::fill(&mut random).map_err(|e| refuse(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let token = URL_SAFE_NO_PAD.encode(random);
        let mut sessions = page.sessions.lock().unwrap();
        if page.closed.load(Ordering::SeqCst) {
            return Err(refuse(StatusCode::SERVICE_UNAVAILABLE, "The page was turned off or has a new password."));
        }
        let now = Instant::now();
        sessions.retain(|_, until| now < *until);
        while sessions.len() >= MOST_SESSIONS {
            let Some(oldest) = sessions.iter().min_by_key(|(_, until)| **until).map(|(token, _)| token.clone()) else { break };
            sessions.remove(&oldest);
        }
        sessions.insert(token.clone(), now + SESSION);
        Ok(Json(json!({ "token": token })))
    })
    .await
}

async fn logout(State(page): State<Arc<Page>>, headers: HeaderMap) -> Answer {
    page.sessions.lock().unwrap().remove(token(&headers).unwrap_or_default());
    Ok(Json(json!({})))
}

async fn status(State(page): State<Arc<Page>>) -> Answer {
    away(&page, Page::status).await
}

async fn add(State(page): State<Arc<Page>>, Json(asked): Json<Value>) -> Answer {
    away(&page, move |page| {
        let added = page.ask(&json!({ "type": "person-add", "name": asked["name"] }))?;
        page.show_link(added["id"].as_str().unwrap_or_default(), false)?;
        page.status()
    })
    .await
}

/// What takes something from a person asks for the password again: a page left open isn't enough.
async fn change(State(page): State<Arc<Page>>, Json(asked): Json<Value>) -> Answer {
    away(&page, move |page| {
        if !matches!(asked["do"].as_str(), Some("rename" | "suspend" | "resume" | "restore")) {
            page.check(&asked["password"])?;
        }
        page.ask(&json!({ "type": "person", "id": asked["id"], "do": asked["do"], "name": asked["name"] }))?;
        page.status()
    })
    .await
}

/// A connection is for others too, and so is what it leads to: every change asks for the password again.
async fn connection(State(page): State<Arc<Page>>, Json(mut asked): Json<Value>) -> Answer {
    away(&page, move |page| {
        page.check(&asked["password"])?;
        asked.as_object_mut().into_iter().for_each(|asked| drop(asked.remove("password")));
        asked["type"] = json!("connection");
        page.ask(&asked)?;
        page.status()
    })
    .await
}

/// The key a host shows, for the administrator to compare.
async fn look(State(page): State<Arc<Page>>, Json(asked): Json<Value>) -> Answer {
    away(&page, move |page| {
        let found = page.ask_for(&json!({ "type": "connection-look", "alias": asked["alias"], "port": asked["port"] }), LOOKING)?;
        Ok(Json(json!({ "hostKey": found["hostKey"], "fingerprint": found["fingerprint"] })))
    })
    .await
}

async fn link(State(page): State<Arc<Page>>, Json(asked): Json<Value>) -> Answer {
    away(&page, move |page| {
        let reset = asked["reset"] == true;
        if reset {
            page.check(&asked["password"])?;
        }
        page.show_link(asked["id"].as_str().unwrap_or_default(), reset)?;
        page.status()
    })
    .await
}

async fn end_link(State(page): State<Arc<Page>>) -> Answer {
    away(&page, |page| {
        *page.link.lock().unwrap() = None;
        page.status()
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_password_is_kept_as_what_only_it_leads_to() {
        assert!(seal("too short").is_err() && seal("密码密码").is_err() && seal(&"密码".repeat(100)).is_ok());
        let kept = seal("correct horse battery").unwrap();
        assert!(!kept.to_string().contains("horse") && kept != seal("correct horse battery").unwrap());
        assert!(is_right("correct horse battery", &kept));
        assert!(!is_right("correct horse batterz", &kept) && !is_right("", &kept) && !is_right("", &Value::Null));
    }

    #[test]
    fn guessing_gets_slow() {
        let page = Page { closed: AtomicBool::new(false), socket: PathBuf::new(), password: seal("correct horse battery").unwrap(), tries: Mutex::default(), sessions: Mutex::default(), link: Mutex::default() };
        for _ in 0..FREE {
            assert_eq!(page.check(&json!("a wrong password")).unwrap_err().0, StatusCode::FORBIDDEN);
        }
        // Not even the right one, or the wait would say which it is.
        assert_eq!(page.check(&json!("correct horse battery")).unwrap_err().0, StatusCode::TOO_MANY_REQUESTS);
        page.tries.lock().unwrap().until = None;
        assert!(page.check(&json!("correct horse battery")).is_ok() && page.tries.lock().unwrap().wrong == 0);
    }
}
