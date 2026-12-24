//! Pairing a device to a hub (docs/architecture/devices.md "Pairing").
//!
//! The hub starts a one-off **pairing server**: a second tailcat server with a fresh key, whose allowlist is a
//! one-time client key. Its code, `divergent://pair?relay=<relay>#<secret>`, carries in the fragment that server's
//! address, which is the pairing secret, and the one-time client key. The device dials it with that key and sends its
//! name, platform, tunnel key and approval key. Both sides take the six-digit code from the SHA-256 of the pairing
//! secret and the device's two keys, so a device that swapped in other keys shows another code. The hub answers only
//! once its owner accepted (with device authentication) or cancelled; then, or after one attempt, ten minutes or a
//! closed sheet, the pairing server closes and its keys are gone.

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde_json::{Value, json};
use sha2::Digest;
use zeroize::Zeroizing;

use super::tailcat;

/// The pairing server's one port.
pub const PAIR_PORT: u16 = 7332;
/// How long a pairing code works.
pub const LIFETIME: Duration = Duration::from_secs(10 * 60);
/// The longest message either side sends while pairing.
const MAX_MESSAGE: usize = 16 * 1024;

/// The six-digit code both screens show.
pub fn confirmation_code(secret: &str, tunnel_key: &str, approval_key: &str) -> String {
    let digest = sha2::Sha256::digest(format!("divergent-pair/1\n{secret}\n{tunnel_key}\n{approval_key}").as_bytes());
    format!("{:06}", u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]) % 1_000_000)
}

/// What a pairing code carries.
pub struct Code {
    pub relay: String,
    /// The pairing server's address: the pairing secret.
    pub address: Zeroizing<String>,
    /// The one-time client key for the first connection.
    pub client_key: Zeroizing<String>,
}

impl Code {
    pub fn link(&self) -> Zeroizing<String> {
        let secret = Zeroizing::new(json!({ "a": self.address.as_str(), "k": self.client_key.as_str() }).to_string());
        Zeroizing::new(format!("divergent://pair?relay={}#{}", self.relay, URL_SAFE_NO_PAD.encode(secret.as_bytes())))
    }

    pub fn parse(text: &str) -> Result<Code, String> {
        const NOT_A_CODE: &str = "That isn't a pairing code from a Mac.";
        let (head, fragment) = text.trim().split_once('#').ok_or(NOT_A_CODE)?;
        let relay = head.strip_prefix("divergent://pair?relay=").ok_or(NOT_A_CODE)?;
        if relay.is_empty() || relay.contains(['/', '?', '&', '@']) {
            return Err(NOT_A_CODE.into());
        }
        let bytes = Zeroizing::new(URL_SAFE_NO_PAD.decode(fragment).map_err(|_| NOT_A_CODE)?);
        let value: Value = serde_json::from_slice(&bytes).map_err(|_| NOT_A_CODE)?;
        let field = |name: &str| value[name].as_str().filter(|s| !s.is_empty() && s.len() < 4096).map(|s| Zeroizing::new(s.to_owned()));
        Ok(Code { relay: relay.to_ascii_lowercase(), address: field("a").ok_or(NOT_A_CODE)?, client_key: field("k").ok_or(NOT_A_CODE)? })
    }
}

/// A device asking to pair, as the hub's sheet shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    pub name: String,
    pub platform: String,
    pub tunnel_key: String,
    pub approval_key: String,
    pub code: String,
    /// The installation's ID, when its app sends one.
    pub install: Option<String>,
    /// The name of the paired device this one takes the place of: the same one, paired before.
    pub replaces: Option<String>,
}

/// What the hub's sheet shows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum State {
    Waiting,
    Confirm(Request),
    Paired(String),
    Cancelled,
    Expired,
    Failed(String),
}

/// What the hub sends a device it accepted: everything it needs to reach the hub from now on.
pub struct Welcome {
    pub hub_id: String,
    pub hub_name: String,
    pub device_id: String,
    pub address: Zeroizing<String>,
}

enum Answer {
    Accept,
    Cancel,
}

struct Shared {
    state: Mutex<(State, Option<Answer>)>,
    changed: Condvar,
}

/// The hub's side of one pairing: the pairing server, alive until it is spent.
pub struct Pairing {
    shared: Arc<Shared>,
    expires: Instant,
}

impl Pairing {
    /// Starts a pairing server relaying through `region`, and returns it with its code. `admit` registers the pairing
    /// server's and the one-time client's public keys with the relay before the server starts; `look` says
    /// which paired device the request takes the place of, or refuses it before the owner is asked; `accept` adds the
    /// device and returns what it is sent.
    pub fn start(
        relay: &str,
        region: &Value,
        admit: impl FnOnce(&[String]) -> Result<(), String>,
        look: impl FnOnce(&Request) -> Result<Option<String>, String> + Send + 'static,
        accept: impl FnOnce(&Request) -> Result<Welcome, String> + Send + 'static,
    ) -> Result<(Pairing, Code), String> {
        let server_keys = tailcat::generate_keys().map_err(|e| e.to_string())?;
        let client_keys = tailcat::generate_keys().map_err(|e| e.to_string())?;
        admit(&[server_keys.public_key.clone(), client_keys.public_key.clone()])?;
        let server = tailcat::Server::new(&json!({
            "key": server_keys.private_key.as_str(),
            "preshared_key": server_keys.preshared_key.as_str(),
            "region": region,
            "allowed_clients": [client_keys.public_key],
        }))
        .map_err(|e| e.to_string())?;
        server.start(Duration::from_secs(30)).map_err(|e| e.to_string())?;
        let listener = server.listen_tcp(PAIR_PORT, Duration::from_secs(10)).map_err(|e| e.to_string())?;
        let (address, _) = server.address().map_err(|e| e.to_string())?;
        let shared = Arc::new(Shared { state: Mutex::new((State::Waiting, None)), changed: Condvar::new() });
        let expires = Instant::now() + LIFETIME;
        let code = Code { relay: relay.to_owned(), address: address.clone(), client_key: client_keys.private_key };
        {
            let shared = shared.clone();
            let server = Arc::new(server);
            // The deadline: closing the server ends a wait for a device that never came.
            {
                let shared = shared.clone();
                let server = server.clone();
                std::thread::spawn(move || {
                    let guard = shared.state.lock().unwrap();
                    let (guard, timed_out) = shared.changed.wait_timeout_while(guard, LIFETIME, |(state, _)| matches!(state, State::Waiting | State::Confirm(_))).unwrap();
                    drop(guard);
                    // An answer was just written: give the device a moment to read it before the tunnel goes.
                    if !timed_out.timed_out() {
                        std::thread::sleep(Duration::from_secs(1));
                    }
                    drop(server);
                });
            }
            std::thread::spawn(move || {
                let finish = |state: State| {
                    let mut guard = shared.state.lock().unwrap();
                    if matches!(guard.0, State::Waiting | State::Confirm(_)) {
                        guard.0 = state;
                    }
                    shared.changed.notify_all();
                };
                // One attempt: the first connection is the only one.
                let conn = match listener.accept() {
                    Ok(conn) => conn,
                    Err(_) => {
                        let expired = Instant::now() >= expires;
                        return finish(if expired { State::Expired } else { State::Cancelled });
                    }
                };
                let request = match read_message(&conn).and_then(|m| request_of(&m, &address)) {
                    Ok(request) => request,
                    Err(e) => return finish(State::Failed(e)),
                };
                let request = match look(&request) {
                    Ok(replaces) => Request { replaces, ..request },
                    Err(e) => {
                        let _ = conn.write_all(format!("{}\n", json!({ "type": "pair-refused", "error": e })).as_bytes());
                        return finish(State::Failed(e));
                    }
                };
                // Wait for the owner, or the deadline.
                let answer = {
                    let mut guard = shared.state.lock().unwrap();
                    if !matches!(guard.0, State::Waiting) {
                        return;
                    }
                    guard.0 = State::Confirm(request.clone());
                    shared.changed.notify_all();
                    let remaining = expires.saturating_duration_since(Instant::now());
                    let (mut guard, _) = shared.changed.wait_timeout_while(guard, remaining, |(_, answer)| answer.is_none()).unwrap();
                    guard.1.take()
                };
                match answer {
                    Some(Answer::Accept) => match accept(&request) {
                        Ok(welcome) => {
                            let message = Zeroizing::new(
                                json!({ "type": "paired", "hubId": welcome.hub_id, "hubName": welcome.hub_name, "deviceId": welcome.device_id, "address": welcome.address.as_str() }).to_string(),
                            );
                            let _ = conn.write_all(format!("{}\n", message.as_str()).as_bytes());
                            finish(State::Paired(request.name.clone()));
                        }
                        Err(e) => {
                            let _ = conn.write_all(format!("{}\n", json!({ "type": "pair-refused", "error": e })).as_bytes());
                            finish(State::Failed(e));
                        }
                    },
                    Some(Answer::Cancel) => {
                        let _ = conn.write_all(format!("{}\n", json!({ "type": "pair-refused" })).as_bytes());
                        finish(State::Cancelled);
                    }
                    None => {
                        let _ = conn.write_all(format!("{}\n", json!({ "type": "pair-refused" })).as_bytes());
                        finish(State::Expired);
                    }
                }
                drop(conn);
            });
        }
        Ok((Pairing { shared, expires }, code))
    }

    /// When the code stops working.
    pub fn expires_in(&self) -> Duration {
        self.expires.saturating_duration_since(Instant::now())
    }

    pub fn state(&self) -> State {
        let state = self.shared.state.lock().unwrap().0.clone();
        if matches!(state, State::Waiting) && Instant::now() >= self.expires { State::Expired } else { state }
    }

    /// Waits until the state is no longer `Waiting` (for tests and the sheet's polling), at most `timeout`.
    pub fn wait_change(&self, timeout: Duration) -> State {
        let guard = self.shared.state.lock().unwrap();
        let (guard, _) = self.shared.changed.wait_timeout_while(guard, timeout, |(state, _)| matches!(state, State::Waiting)).unwrap();
        guard.0.clone()
    }

    /// **Pair "<name>"**, after the hub's device authentication.
    pub fn accept(&self) {
        self.answer(Answer::Accept);
    }

    /// Cancel, or the sheet closed.
    pub fn cancel(&self) {
        self.answer(Answer::Cancel);
        // Before a device came, nothing waits for an answer: the sheet's close ends the pairing now.
        let mut guard = self.shared.state.lock().unwrap();
        if matches!(guard.0, State::Waiting) {
            guard.0 = State::Cancelled;
        }
        self.shared.changed.notify_all();
    }

    fn answer(&self, answer: Answer) {
        let mut guard = self.shared.state.lock().unwrap();
        if matches!(guard.0, State::Confirm(_)) && guard.1.is_none() {
            guard.1 = Some(answer);
        }
        self.shared.changed.notify_all();
    }
}

impl Drop for Pairing {
    fn drop(&mut self) {
        self.cancel();
    }
}

fn read_message(conn: &tailcat::Conn) -> Result<Value, String> {
    let mut pending = Vec::new();
    let mut buffer = [0u8; 4096];
    loop {
        if let Some(end) = pending.iter().position(|&b| b == b'\n') {
            return serde_json::from_slice(&pending[..end]).map_err(|_| "The device sent something that isn't a pairing request.".into());
        }
        if pending.len() > MAX_MESSAGE {
            return Err("The device sent too much.".into());
        }
        match conn.read(&mut buffer) {
            Ok(0) | Err(_) => return Err("The device went away before it finished.".into()),
            Ok(n) => pending.extend_from_slice(&buffer[..n]),
        }
    }
}

fn request_of(message: &Value, secret: &str) -> Result<Request, String> {
    let text = |name: &str, max: usize| message[name].as_str().filter(|s| !s.is_empty() && s.len() <= max).map(str::to_owned);
    if message["type"] != "pair" {
        return Err("The device sent something that isn't a pairing request.".into());
    }
    let tunnel_key = text("tunnelKey", 256).filter(|k| tailcat::tunnel_ip(k).is_some()).ok_or("The device's tunnel key isn't valid.")?;
    let approval_key = text("approvalKey", 256).ok_or("The device's approval key isn't valid.")?;
    let platform = text("platform", 16).filter(|p| ["ios", "android"].contains(&p.as_str())).ok_or("Only an iPhone, iPad or Android device can pair.")?;
    let name = text("name", 256).unwrap_or_else(|| "A device".into()).chars().filter(|c| !c.is_control()).take(64).collect();
    let code = confirmation_code(secret, &tunnel_key, &approval_key);
    let install = message["install"].as_str().and_then(crate::devices::install_id);
    Ok(Request { name, platform, tunnel_key, approval_key, code, install, replaces: None })
}

// ---- the device's side -------------------------------------------------------------------------------------------

/// What a device keeps once paired: it reaches the hub at `address` with its own tunnel key from now on.
pub struct Joined {
    pub hub_id: String,
    pub hub_name: String,
    pub device_id: String,
    pub address: Zeroizing<String>,
}

/// The device's side: dials the pairing server with the code's one-time key and sends its keys. `on_code` gets the
/// six-digit code to show while the hub's owner decides. Resolves once the hub answered.
pub fn join(code: &Code, name: &str, platform: &str, tunnel_key: &str, approval_key: &str, install: &str, on_code: impl FnOnce(&str)) -> Result<Joined, String> {
    join_within(Duration::from_secs(45), code, name, platform, tunnel_key, approval_key, install, on_code)
}

fn join_within(dial: Duration, code: &Code, name: &str, platform: &str, tunnel_key: &str, approval_key: &str, install: &str, on_code: impl FnOnce(&str)) -> Result<Joined, String> {
    let client = tailcat::Client::new(&code.address, &code.client_key).map_err(|_| "Can't reach the Mac. Check that it is on and has the relay, then scan a new code.".to_owned())?;
    let conn = client.dial_tcp(PAIR_PORT, dial).map_err(|_| "Can't reach the Mac. The code may have expired or been used: scan a new one.".to_owned())?;
    let request = json!({ "type": "pair", "name": name, "platform": platform, "tunnelKey": tunnel_key, "approvalKey": approval_key, "install": install });
    conn.write_all(format!("{request}\n").as_bytes()).map_err(|e| e.to_string())?;
    on_code(&confirmation_code(&code.address, tunnel_key, approval_key));
    let answer = read_message(&conn)?;
    match answer["type"].as_str() {
        Some("paired") => Ok(Joined {
            hub_id: answer["hubId"].as_str().unwrap_or_default().to_owned(),
            hub_name: answer["hubName"].as_str().unwrap_or("Mac").to_owned(),
            device_id: answer["deviceId"].as_str().unwrap_or_default().to_owned(),
            address: Zeroizing::new(answer["address"].as_str().unwrap_or_default().to_owned()),
        }),
        _ => Err(answer["error"].as_str().map(str::to_owned).unwrap_or_else(|| "The Mac didn't pair this device.".into())),
    }
}

#[cfg(test)]
mod tests {
    use super::super::hub::{CLIENT_PORT, Deliver, HubKeys, HubTunnel};
    use super::super::tailcat::tests::{derper, in_child, region};
    use super::*;
    use crate::devices::{Hub, PROTOCOL_VERSION, Paired};

    const INSTALL: &str = "installation-0001";

    fn approval_key(seed: u8) -> String {
        let key = p256::ecdsa::SigningKey::from_slice(&[seed; 32]).unwrap();
        base64::engine::general_purpose::STANDARD.encode(key.verifying_key().to_sec1_bytes())
    }

    #[test]
    fn codes_round_trip_and_the_confirmation_code_depends_on_every_key() {
        let code = Code { relay: "relay.example.com".into(), address: Zeroizing::new("tc1secret".into()), client_key: Zeroizing::new("privkey:00".into()) };
        let link = code.link();
        assert!(link.starts_with("divergent://pair?relay=relay.example.com#"));
        assert!(!link.contains("tc1secret"), "the secret is encoded in the fragment");
        let back = Code::parse(&link).unwrap();
        assert_eq!(back.address.as_str(), "tc1secret");
        assert_eq!(back.client_key.as_str(), "privkey:00");
        assert!(Code::parse("divergent://kit?relay=x#abc").is_err());
        assert!(Code::parse("divergent://pair?relay=evil/x#e30").is_err());
        let a = confirmation_code("s", "nodekey:1", "ak");
        assert_eq!(a.len(), 6);
        assert_ne!(a, confirmation_code("s", "nodekey:2", "ak"));
        assert_ne!(a, confirmation_code("s", "nodekey:1", "ak2"));
        assert_ne!(a, confirmation_code("t", "nodekey:1", "ak"));
    }

    #[test]
    fn a_relay_that_admits_only_registered_keys_lets_pairing_through() {
        in_child("tunnel::pairing::tests::pairing_admitted");
    }

    #[test]
    #[ignore = "runs in a child process (a_relay_that_admits_only_registered_keys_lets_pairing_through)"]
    fn pairing_admitted() {
        // divergent-relay answers derper's admission checks; the pairing server's and the code's keys are registered
        // through `admit` before the pairing server starts.
        let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
        let relay = Arc::new(divergent_relay::Relay::new(divergent_relay::Mailbox::in_memory(), "t0ken".into(), Box::new(divergent_relay::now)));
        let port = runtime.block_on(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let app = divergent_relay::router(relay.clone()).into_make_service_with_connect_info::<std::net::SocketAddr>();
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            port
        });
        let url = format!("--verify-client-url=http://127.0.0.1:{port}/derp/admit");
        let _derper = super::super::tailcat::tests::derper_with(&[&url, "--verify-client-url-fail-open=false"]);
        let registered = relay.clone();
        let (pairing, code) = Pairing::start("relay.example.com", &region(), move |keys| registered.tunnel.register(keys).map_err(str::to_owned), |_| Ok(None), |_| {
            Ok(Welcome { hub_id: "h".into(), hub_name: "Studio".into(), device_id: "d".into(), address: Zeroizing::new("tc1hub".into()) })
        })
        .unwrap();
        let phone = tailcat::generate_keys().unwrap();
        let joining = std::thread::spawn(move || join(&code, "Ana's iPhone", "ios", &phone.public_key, &approval_key(1), INSTALL, |_| {}));
        assert!(matches!(pairing.wait_change(Duration::from_secs(40)), State::Confirm(_)));
        pairing.accept();
        assert_eq!(joining.join().unwrap().unwrap().hub_name, "Studio");
        drop(runtime);
    }

    #[test]
    fn a_device_pairs_once_and_then_reaches_the_hub() {
        in_child("tunnel::pairing::tests::pairing_loopback");
    }

    #[test]
    #[ignore = "runs in a child process (a_device_pairs_once_and_then_reaches_the_hub)"]
    fn pairing_loopback() {
        let _derper = derper();
        let hub: &'static Hub = Box::leak(Box::new(Hub::new(Paired::in_memory())));
        let deliver: Deliver = Arc::new(|_| {});
        let tunnel = HubTunnel::start(hub, HubKeys::generate().unwrap(), region(), deliver).unwrap();
        let start = || {
            let tunnel = tunnel.clone();
            Pairing::start("relay.example.com", &region(), |_| Ok(()), |_| Ok(None), move |request| {
                let device = hub.paired.lock().unwrap().add(&request.name, &request.platform, &request.tunnel_key, &request.approval_key, None, 0)?;
                tunnel.allow(&request.tunnel_key)?;
                Ok(Welcome { hub_id: hub.paired.lock().unwrap().hub_id().to_owned(), hub_name: "Studio".into(), device_id: device.id, address: tunnel.address().unwrap() })
            })
            .unwrap()
        };

        // The owner cancels: nothing is paired.
        let (pairing, code) = start();
        let phone = tailcat::generate_keys().unwrap();
        let joining = {
            let link = code.link();
            let key = phone.public_key.clone();
            std::thread::spawn(move || join(&Code::parse(&link).unwrap(), "Ana's iPhone", "ios", &key, &approval_key(1), INSTALL, |_| {}))
        };
        assert!(matches!(pairing.wait_change(Duration::from_secs(40)), State::Confirm(_)));
        pairing.cancel();
        assert!(joining.join().unwrap().is_err());
        assert!(hub.paired.lock().unwrap().list().is_empty());
        // The code is spent: a second try with it can't reach the pairing server.
        std::thread::sleep(Duration::from_millis(1500));
        assert!(join_within(Duration::from_secs(8), &code, "Ana's iPhone", "ios", &phone.public_key, &approval_key(1), INSTALL, |_| {}).is_err());

        // A new code, accepted: both screens show the same six digits, and the device is paired.
        let (pairing, code) = start();
        let shown = Arc::new(Mutex::new(String::new()));
        let joining = {
            let link = code.link();
            let key = phone.public_key.clone();
            let shown = shown.clone();
            std::thread::spawn(move || join(&Code::parse(&link).unwrap(), "Ana's iPhone", "ios", &key, &approval_key(1), INSTALL, |c| *shown.lock().unwrap() = c.to_owned()))
        };
        let State::Confirm(request) = pairing.wait_change(Duration::from_secs(40)) else { panic!("no request") };
        assert_eq!(request.name, "Ana's iPhone");
        pairing.accept();
        let joined = joining.join().unwrap().unwrap();
        assert_eq!(*shown.lock().unwrap(), request.code);
        assert_eq!(joined.hub_name, "Studio");
        assert!(matches!(pairing.state(), State::Paired(_)));
        assert_eq!(hub.paired.lock().unwrap().list().len(), 1);
        drop(pairing);

        // From now on the device reaches the hub's own server with its own key.
        let client = tailcat::Client::new(&joined.address, &phone.private_key).unwrap();
        let conn = client.dial_tcp(CLIENT_PORT, Duration::from_secs(30)).unwrap();
        conn.write_all(format!("{}\n", json!({ "type": "hello", "protocol": PROTOCOL_VERSION, "device": joined.device_id })).as_bytes()).unwrap();
        let mut buffer = [0u8; 256];
        let n = conn.read(&mut buffer).unwrap();
        assert!(std::str::from_utf8(&buffer[..n]).unwrap().contains("hello-ok"));
    }
}
