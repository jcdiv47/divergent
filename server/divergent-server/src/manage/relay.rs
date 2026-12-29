//! The server's side of its relay (docs/architecture/devices.md "The relay"): where its DERP server is, and which tunnel
//! keys that admits. The relay forgets nothing by itself, but may be replaced or restored, so it is told now and then.

use std::collections::VecDeque;
use std::sync::mpsc::Sender;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use base64::Engine;
use serde_json::{Value, json};
use zeroize::Zeroizing;

use super::Event;
use crate::notices::address_ok;

const AGAIN: Duration = Duration::from_secs(10 * 60);
const PATIENCE: Duration = Duration::from_secs(10);

/// The address as it is used: `https://`, or plain on this machine alone, since the token goes with each request.
pub fn address(text: &str) -> Result<String, String> {
    let text = text.trim().trim_end_matches('/');
    let url = reqwest::Url::parse(text).map_err(|_| "That isn't a relay's address.")?;
    let here = matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
    let bare = url.username().is_empty() && url.password().is_none() && url.query().is_none() && url.fragment().is_none();
    if bare && (url.scheme() == "https" || (url.scheme() == "http" && here)) { Ok(text.into()) } else { Err("A relay's address begins with https://.".into()) }
}

/// What goes with a request besides the token.
#[derive(Default)]
struct Sent {
    headers: Vec<(&'static str, String)>,
    body: Vec<u8>,
}

fn json_of(body: &Value) -> Sent {
    Sent { headers: vec![("content-type", "application/json".into())], body: body.to_string().into_bytes() }
}

fn ask(method: reqwest::Method, url: String, token: &str, sent: Sent) -> Result<Value, String> {
    divergent_host::runtime().block_on(async {
        // Never to another address: the token would go there too.
        let client = reqwest::Client::builder().redirect(reqwest::redirect::Policy::none()).timeout(PATIENCE).build().map_err(|e| e.to_string())?;
        let mut request = client.request(method, url).bearer_auth(token).body(sent.body);
        for (name, value) in sent.headers {
            request = request.header(name, value);
        }
        let answer = request.send().await.map_err(|e| format!("The relay can't be reached: {}", e.without_url()))?;
        let (status, text) = (answer.status(), answer.text().await.unwrap_or_default());
        let said: Value = serde_json::from_str(&text).unwrap_or_default();
        if status.is_success() { Ok(said) } else { Err(said["error"].as_str().map_or_else(|| format!("The relay answered {status}."), str::to_owned)) }
    })
}

/// Where the relay's DERP server is, which also shows that the token is right.
pub fn region(url: &str, token: &str) -> Result<Value, String> {
    let region = ask(reqwest::Method::GET, format!("{url}/derp/region"), token, Sent::default())?;
    if region["RegionID"].is_i64() { Ok(region) } else { Err("The relay doesn't say where its DERP server is.".into()) }
}

#[derive(Default)]
struct Wanted {
    version: u64,
    keys: Vec<String>,
}

/// A notification for a device, or with nothing sealed only its place at the relay, or the end of that.
struct Push {
    address: String,
    item: String,
    replaces: String,
    sealed: Vec<u8>,
    /// There is nothing to show, so it only waits for the device.
    quiet: bool,
    ends: bool,
}

/// The most that waits for a relay that can't be reached.
const MOST_PUSHES: usize = 500;
/// After so many tries one is given up: it says something that was new.
const TRIES: u32 = 6;

#[derive(Default)]
struct Pushes(Mutex<VecDeque<Push>>, Condvar);

/// Registers the keys, off the manager's own thread, and hands on what is for devices that aren't connected.
#[derive(Default)]
pub struct Relay(Arc<(Mutex<Wanted>, Condvar)>, Arc<Pushes>);

impl Relay {
    pub fn start(&self, url: String, token: Zeroizing<String>, events: Sender<Event>) {
        let (pushes, to, with) = (self.1.clone(), url.clone(), token.clone());
        std::thread::spawn(move || {
            loop {
                let push = {
                    let mut waiting = pushes.1.wait_while(pushes.0.lock().unwrap(), |waiting| waiting.is_empty()).unwrap();
                    waiting.pop_front().expect("not empty")
                };
                let url = format!("{to}/push/{}", push.address);
                let mut wait = Duration::from_secs(1);
                for _ in 0..TRIES {
                    let mut sent = Sent { headers: vec![("divergent-item", push.item.clone()), ("divergent-replaces", push.replaces.clone())], body: push.sealed.clone() };
                    if push.quiet {
                        sent.headers.push(("divergent-quiet", "1".into()));
                    }
                    let Err(error) = ask(if push.ends { reqwest::Method::DELETE } else { reqwest::Method::PUT }, url.clone(), &with, sent) else { break };
                    log::warn!("a notification didn't get to the relay: {error}");
                    std::thread::sleep(wait);
                    wait *= 2;
                }
            }
        });
        let shared = self.0.clone();
        std::thread::spawn(move || {
            let (mut done, mut wait) = (0, Duration::ZERO);
            loop {
                let (version, keys) = {
                    let wanted = shared.0.lock().unwrap();
                    // Right away when there is something new, and otherwise when it is time to try or to say it again.
                    let time = if wait.is_zero() { AGAIN } else { wait };
                    let seen = wanted.version;
                    let (wanted, _) = shared.1.wait_timeout_while(wanted, time, |wanted| if wait.is_zero() { wanted.version == done } else { wanted.version == seen }).unwrap();
                    (wanted.version, wanted.keys.clone())
                };
                if version == 0 {
                    continue;
                }
                let result = ask(reqwest::Method::PUT, format!("{url}/tunnel/keys"), &token, json_of(&json!({ "keys": keys })));
                wait = if result.is_ok() { Duration::ZERO } else { (wait * 2).clamp(Duration::from_secs(1), Duration::from_secs(60)) };
                if result.is_ok() {
                    done = version;
                }
                if events.send(Event::Relay(version, result.map(drop))).is_err() {
                    return;
                }
            }
        });
    }

    /// Takes a space's `push` or `push-end`.
    pub fn push(&self, message: &Value) {
        let text = |field: &str| message[field].as_str().unwrap_or_default().to_owned();
        let address = text("address");
        let named = |item: &str| item.len() <= 64 && item.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_:.@".contains(&b));
        let replaces: Vec<_> = message["replaces"].as_array().into_iter().flatten().filter_map(Value::as_str).filter(|item| named(item)).take(50).collect();
        let sealed = base64::engine::general_purpose::STANDARD.decode(text("sealed"));
        let (Ok(sealed), true, true) = (sealed, address_ok(&address), named(&text("item"))) else { return log::warn!("a space's notification isn't one") };
        let mut waiting = self.1.0.lock().unwrap();
        if waiting.len() >= MOST_PUSHES {
            waiting.pop_front();
        }
        waiting.push_back(Push { address, item: text("item"), replaces: replaces.join(","), sealed, quiet: message["quiet"] == true, ends: message["type"] == "push-end" });
        self.1.1.notify_all();
    }

    /// Resolves the version these keys have in [`Event::Relay`].
    pub fn admit(&self, keys: Vec<String>) -> u64 {
        let mut wanted = self.0.0.lock().unwrap();
        if wanted.keys != keys || wanted.version == 0 {
            *wanted = Wanted { version: wanted.version + 1, keys };
            self.0.1.notify_all();
        }
        wanted.version
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_token_goes_nowhere_unencrypted() {
        for good in ["https://relay.example.com", "https://relay.example.com:8443/", "http://127.0.0.1:8470", "http://localhost:1"] {
            assert!(super::address(good).is_ok(), "{good}");
        }
        for bad in ["", "relay.example.com", "http://relay.example.com", "http://127.0.0.1.example.com", "https://user:word@relay.example.com", "https://relay.example.com/?a", "ftp://localhost"] {
            assert!(super::address(bad).is_err(), "{bad}");
        }
    }
}
