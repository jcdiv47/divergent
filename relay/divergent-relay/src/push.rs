//! Notifications for devices that aren't connected to their space (docs/architecture/devices.md "Notifications"). The
//! server puts one here sealed to the device, and the device collects it over a connection it keeps open. What is in it,
//! and which bot or person it is about, the relay can't tell.
//!
//! - **The address** is the SHA-256 of a secret the device made, in hex. The server has the address and the device the
//!   secret, so only the device collects, and nobody who reads the relay's files could.
//! - **Held for a day at most**, until the device says it has it. A newer one about the same item takes its place.
//! - **An iPhone or iPad** says where Apple reaches it, and gets each through Apple as well ([`crate::apple`]). It still
//!   collects what is held when its app opens, which tells it what was seen elsewhere meanwhile.
//! - **One connection per device**: a new one ends the one before, which may be lost without either side knowing.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Json;
use axum::body::{Body, Bytes};
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::watch;

use crate::apple::{Apple, Sent, Target};
use crate::{Relay, UNAUTHORIZED, authorized, error};

/// The most a sealed notification takes, about what Apple's service does.
pub const MAX_SEALED: usize = 4096;
/// How long one is held, in seconds.
pub const HELD_FOR: u64 = 86_400;
/// The most held for one device; past it the oldest go.
pub const MOST_HELD: usize = 50;
/// The most devices.
const MOST_ADDRESSES: usize = 4096;
/// A device that hasn't collected for so long is forgotten, in seconds.
const FORGOTTEN_AFTER: u64 = 30 * 86_400;
/// How often a quiet connection carries a line, so that nothing between the two takes it for dead.
pub const QUIET: Duration = Duration::from_secs(45);

const NO_ADDRESS: &str = "Nothing is held here.";

#[derive(Debug, Clone, PartialEq, Eq)]
struct Held {
    item: String,
    sealed: Vec<u8>,
    at: u64,
    /// Tells it from an earlier one of the same item.
    number: u64,
}

struct Mailbox {
    held: Vec<Held>,
    /// When its device was last there, or it was made.
    seen: u64,
    /// Which connection is the device's now.
    connection: u64,
    changed: watch::Sender<u64>,
    /// Where Apple reaches it, if it does.
    apple: Option<Target>,
}

#[derive(Default)]
struct Boxes {
    by_address: HashMap<String, Mailbox>,
    numbers: u64,
}

/// The mailboxes, on disk too so that a restart keeps them.
#[derive(Default)]
pub struct Push {
    boxes: Mutex<Boxes>,
    file: Option<PathBuf>,
    /// With the publisher's key only.
    pub apple: Option<Arc<Apple>>,
}

/// Where the holder of `secret` collects.
pub fn address_of(secret: &str) -> String {
    Sha256::digest(secret.as_bytes()).iter().map(|byte| format!("{byte:02x}")).collect()
}

fn address_ok(address: &str) -> bool {
    address.len() == 64 && address.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn item_ok(item: &str) -> bool {
    (1..=64).contains(&item.len()) && item.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_:.@".contains(&b))
}

impl Mailbox {
    fn new(seen: u64) -> Mailbox {
        Mailbox { held: Vec::new(), seen, connection: 0, changed: watch::Sender::new(0), apple: None }
    }

    fn tell(&self) {
        self.changed.send_modify(|count| *count += 1);
    }
}

impl Push {
    pub fn open(file: PathBuf) -> Push {
        let kept = std::fs::read(&file).ok().and_then(|text| serde_json::from_slice::<Value>(&text).ok()).unwrap_or_default();
        let mut boxes = Boxes::default();
        for (address, mailbox) in kept.as_object().into_iter().flatten().filter(|(address, _)| address_ok(address)) {
            let mut read = Mailbox::new(mailbox["seen"].as_u64().unwrap_or(0));
            read.apple = Target::read(&mailbox["apple"]);
            for held in mailbox["held"].as_array().into_iter().flatten() {
                if let (Some(item), Some(at), Some(sealed)) = (held["item"].as_str(), held["at"].as_u64(), held["sealed"].as_str().and_then(|text| STANDARD.decode(text).ok())) {
                    boxes.numbers += 1;
                    read.held.push(Held { item: item.into(), sealed, at, number: boxes.numbers });
                }
            }
            boxes.by_address.insert(address.clone(), read);
        }
        Push { boxes: Mutex::new(boxes), file: Some(file), apple: None }
    }

    fn save(&self, boxes: &Boxes) {
        let Some(file) = &self.file else { return };
        let all: serde_json::Map<String, Value> = boxes
            .by_address
            .iter()
            .map(|(address, mailbox)| {
                let held: Vec<_> = mailbox.held.iter().map(|held| json!({ "item": held.item, "at": held.at, "sealed": STANDARD.encode(&held.sealed) })).collect();
                (address.clone(), json!({ "seen": mailbox.seen, "held": held, "apple": mailbox.apple.as_ref().map(Target::kept) }))
            })
            .collect();
        let temporary = file.with_extension("tmp");
        if let Err(error) = std::fs::write(&temporary, Value::from(all).to_string()).and_then(|()| std::fs::rename(&temporary, file)) {
            log::error!("the notifications held couldn't be saved: {error}");
        }
    }

    /// Drops what was held for a day, and devices that haven't been there for a month.
    pub fn sweep(&self, now: u64) {
        let mut boxes = self.boxes.lock().unwrap();
        let count = |boxes: &Boxes| boxes.by_address.values().map(|mailbox| 1 + mailbox.held.len()).sum::<usize>();
        let before = count(&boxes);
        for mailbox in boxes.by_address.values_mut() {
            mailbox.held.retain(|held| held.at + HELD_FOR > now);
        }
        boxes.by_address.retain(|_, mailbox| mailbox.changed.receiver_count() > 0 || mailbox.seen + FORGOTTEN_AFTER > now);
        if count(&boxes) != before {
            self.save(&boxes);
        }
    }

    /// Makes the mailbox if there is none, and holds `sealed` in it unless it is empty. `replaces` are items it takes the
    /// place of. `false` when the relay has as many devices as it can.
    pub fn put(&self, address: &str, item: &str, replaces: &[&str], sealed: Vec<u8>, now: u64) -> bool {
        let mut boxes = self.boxes.lock().unwrap();
        if !boxes.by_address.contains_key(address) {
            if boxes.by_address.len() >= MOST_ADDRESSES {
                return false;
            }
            boxes.by_address.insert(address.into(), Mailbox::new(now));
        }
        boxes.numbers += 1;
        let number = boxes.numbers;
        let mailbox = boxes.by_address.get_mut(address).expect("made above");
        if !sealed.is_empty() {
            mailbox.held.retain(|held| held.item != item && !replaces.contains(&held.item.as_str()) && held.at + HELD_FOR > now);
            mailbox.held.push(Held { item: item.into(), sealed, at: now, number });
            let over = mailbox.held.len().saturating_sub(MOST_HELD);
            mailbox.held.drain(..over);
            mailbox.tell();
        }
        self.save(&boxes);
        true
    }

    /// The device was removed: nothing is held for it any more, and its connection ends.
    pub fn end(&self, address: &str) {
        let mut boxes = self.boxes.lock().unwrap();
        if boxes.by_address.remove(address).is_some() {
            self.save(&boxes);
        }
    }

    /// The device has these.
    pub fn taken(&self, address: &str, items: &[&str]) -> bool {
        let mut boxes = self.boxes.lock().unwrap();
        let Some(mailbox) = boxes.by_address.get_mut(address) else { return false };
        mailbox.held.retain(|held| !items.contains(&held.item.as_str()));
        self.save(&boxes);
        true
    }

    /// Where Apple reaches the device from here on, or with `None` that it doesn't. `false` when it has no mailbox.
    pub fn reach(&self, address: &str, target: Option<Target>, now: u64) -> bool {
        let mut boxes = self.boxes.lock().unwrap();
        // An app that joined another space keeps its token, which belongs to one mailbox only.
        if let Some(target) = &target {
            for (_, other) in boxes.by_address.iter_mut().filter(|(other, _)| *other != address) {
                other.apple.take_if(|apple| apple.token == target.token);
            }
        }
        let Some(mailbox) = boxes.by_address.get_mut(address) else { return false };
        (mailbox.apple, mailbox.seen) = (target, now);
        self.save(&boxes);
        true
    }

    /// Hands one to Apple, off the request that brought it.
    fn forward(self: &Arc<Self>, address: String, item: String, sealed: Vec<u8>, now: u64) {
        let target = self.boxes.lock().unwrap().by_address.get(&address).and_then(|mailbox| mailbox.apple.clone());
        let Some((apple, target)) = self.apple.clone().zip(target) else { return };
        let push = self.clone();
        tokio::spawn(async move {
            let sent = apple.send(&target, &item, &sealed, now, now + HELD_FOR).await;
            let mut boxes = push.boxes.lock().unwrap();
            // Another may have come in its place meanwhile.
            let Some(mailbox) = boxes.by_address.get_mut(&address).filter(|mailbox| mailbox.apple.as_ref() == Some(&target)) else { return };
            match sent {
                // A phone whose app wasn't opened for a month still gets its notifications.
                Sent::Taken => mailbox.seen = now,
                Sent::Gone => mailbox.apple = None,
                Sent::Failed => return,
            }
            push.save(&boxes);
        });
    }

    /// The device's connection from here on, in place of the one it had.
    fn connect(self: &Arc<Self>, address: &str, now: u64) -> Option<Collecting> {
        let mut boxes = self.boxes.lock().unwrap();
        let mailbox = boxes.by_address.get_mut(address)?;
        mailbox.connection += 1;
        mailbox.seen = now;
        let collecting = Collecting { push: self.clone(), address: address.into(), connection: mailbox.connection, changed: mailbox.changed.subscribe(), sent: 0 };
        mailbox.tell();
        self.save(&boxes);
        Some(collecting)
    }
}

/// One device's open connection.
struct Collecting {
    push: Arc<Push>,
    address: String,
    connection: u64,
    changed: watch::Receiver<u64>,
    /// The number of the last one it was sent.
    sent: u64,
}

impl Collecting {
    /// The next line: a notification, an empty one when it was quiet, or the end.
    async fn next(&mut self) -> Option<String> {
        loop {
            {
                let boxes = self.push.boxes.lock().unwrap();
                let mailbox = boxes.by_address.get(&self.address).filter(|mailbox| mailbox.connection == self.connection)?;
                // Seen before it is looked at, so nothing that comes meanwhile is missed.
                self.changed.mark_unchanged();
                if let Some(held) = mailbox.held.iter().find(|held| held.number > self.sent) {
                    self.sent = held.number;
                    return Some(format!("{}\n", json!({ "item": held.item, "sealed": STANDARD.encode(&held.sealed) })));
                }
            }
            match tokio::time::timeout(QUIET, self.changed.changed()).await {
                Ok(Ok(())) => {}
                // The mailbox is gone.
                Ok(Err(_)) => return None,
                Err(_) => return Some("\n".into()),
            }
        }
    }
}

// ---- HTTP ------------------------------------------------------------------------------------------------------

fn named<'a>(headers: &'a HeaderMap, name: &str) -> &'a str {
    headers.get(name).and_then(|value| value.to_str().ok()).unwrap_or_default()
}

/// From the server: `divergent-item` names what it is about, `divergent-replaces` others it takes the place of, and
/// `divergent-quiet` says that there is nothing to show, so it only waits. With an empty body it only makes the mailbox.
pub async fn put(State(relay): State<Arc<Relay>>, Path(address): Path<String>, headers: HeaderMap, body: Bytes) -> Response {
    if !authorized(&relay, &headers) {
        return error(StatusCode::UNAUTHORIZED, UNAUTHORIZED);
    }
    let item = named(&headers, "divergent-item");
    if !address_ok(&address) || (!body.is_empty() && !item_ok(item)) {
        return error(StatusCode::BAD_REQUEST, "That isn't an address or an item.");
    }
    if body.len() > MAX_SEALED {
        return error(StatusCode::PAYLOAD_TOO_LARGE, "This notification is too large.");
    }
    let replaces: Vec<_> = named(&headers, "divergent-replaces").split(',').map(str::trim).filter(|item| !item.is_empty()).collect();
    let now = (relay.clock)();
    if relay.push.put(&address, item, &replaces, body.to_vec(), now) {
        if !body.is_empty() && !headers.contains_key("divergent-quiet") {
            relay.push.forward(address, item.to_owned(), body.to_vec(), now);
        }
        StatusCode::NO_CONTENT.into_response()
    } else {
        error(StatusCode::TOO_MANY_REQUESTS, "The relay has as many devices as it can.")
    }
}

pub async fn end(State(relay): State<Arc<Relay>>, Path(address): Path<String>, headers: HeaderMap) -> Response {
    if !authorized(&relay, &headers) {
        return error(StatusCode::UNAUTHORIZED, UNAUTHORIZED);
    }
    relay.push.end(&address);
    StatusCode::NO_CONTENT.into_response()
}

/// Whose mailbox a device's request is about.
fn collector(headers: &HeaderMap) -> String {
    address_of(named(headers, "authorization").strip_prefix("Bearer ").unwrap_or_default())
}

/// From a device, with its secret: a line for each notification as it comes, `{ item, sealed }`, and an empty one now and
/// then. It goes on until either side ends it.
pub async fn collect(State(relay): State<Arc<Relay>>, headers: HeaderMap) -> Response {
    let Some(collecting) = relay.push.connect(&collector(&headers), (relay.clock)()) else {
        return error(StatusCode::NOT_FOUND, NO_ADDRESS);
    };
    // An empty line first, so that the device knows at once that it is through.
    let lines = futures_util::stream::unfold((collecting, true), |(mut collecting, first)| async move {
        let line = if first { "\n".into() } else { collecting.next().await? };
        Some((Ok::<_, std::convert::Infallible>(line), (collecting, false)))
    });
    let headers = [(header::CONTENT_TYPE.as_str(), "application/x-ndjson"), (header::CACHE_CONTROL.as_str(), "no-store"), ("x-accel-buffering", "no")];
    (headers, Body::from_stream(lines)).into_response()
}

/// From a device: `{ items }` it has, which aren't sent again.
pub async fn taken(State(relay): State<Arc<Relay>>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    let items: Vec<_> = body["items"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    if relay.push.taken(&collector(&headers), &items) { StatusCode::NO_CONTENT.into_response() } else { error(StatusCode::NOT_FOUND, NO_ADDRESS) }
}

/// From an iPhone or iPad: `{ token, topic, sandbox }`, where Apple reaches it, or null when it no longer does. Refused by
/// a relay that has no key of the app's publisher.
pub async fn reach(State(relay): State<Arc<Relay>>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    let target = Target::read(&body);
    if target.is_none() && !body.is_null() {
        return error(StatusCode::BAD_REQUEST, "That isn't where Apple reaches a device.");
    }
    if target.is_some() && relay.push.apple.is_none() {
        return error(StatusCode::NOT_IMPLEMENTED, "This relay has no key for Apple's push service.");
    }
    if relay.push.reach(&collector(&headers), target, (relay.clock)()) { StatusCode::NO_CONTENT.into_response() } else { error(StatusCode::NOT_FOUND, NO_ADDRESS) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    const SECRET: &str = "a device's secret";

    fn relay() -> (Arc<Relay>, axum::Router) {
        let relay = Arc::new(Relay::new(crate::Mailbox::in_memory(), "token".into(), Box::new(|| 1000)));
        (relay.clone(), crate::router(relay))
    }

    async fn send(app: &axum::Router, method: &str, uri: &str, bearer: &str, headers: &[(&str, &str)], body: &str) -> Response {
        let mut request = Request::builder().method(method).uri(uri).header(header::AUTHORIZATION, format!("Bearer {bearer}"));
        for (name, value) in headers {
            request = request.header(*name, *value);
        }
        app.clone().oneshot(request.body(Body::from(body.to_owned())).unwrap()).await.unwrap()
    }

    /// The next line that isn't empty.
    async fn line(body: &mut Body) -> Value {
        loop {
            let frame = tokio::time::timeout(Duration::from_secs(5), body.frame()).await.expect("nothing came").unwrap().unwrap();
            let text = String::from_utf8(frame.into_data().unwrap().to_vec()).unwrap();
            if !text.trim().is_empty() {
                return serde_json::from_str(&text).unwrap();
            }
        }
    }

    #[tokio::test]
    async fn a_device_collects_what_is_held_and_what_comes_until_it_has_it() {
        let (_, app) = relay();
        let to = format!("/push/{}", address_of(SECRET));
        assert_eq!(send(&app, "GET", "/push", SECRET, &[], "").await.status(), 404);
        assert_eq!(send(&app, "PUT", &to, "wrong", &[("divergent-item", "a")], "one").await.status(), 401);
        assert_eq!(send(&app, "PUT", &to, "token", &[("divergent-item", "a")], "one").await.status(), 204);
        assert_eq!(send(&app, "GET", "/push", "another secret", &[], "").await.status(), 404);

        let mut first = send(&app, "GET", "/push", SECRET, &[], "").await.into_body();
        assert_eq!(line(&mut first).await, json!({ "item": "a", "sealed": STANDARD.encode("one") }));
        send(&app, "PUT", &to, "token", &[("divergent-item", "b")], "two").await;
        assert_eq!(line(&mut first).await["item"], "b");

        // It didn't say it has them, so a new connection gets both, and the old one ends.
        let mut second = send(&app, "GET", "/push", SECRET, &[], "").await.into_body();
        assert_eq!((line(&mut second).await["item"].clone(), line(&mut second).await["item"].clone()), (json!("a"), json!("b")));
        assert!(tokio::time::timeout(Duration::from_secs(5), async { while first.frame().await.is_some() {} }).await.is_ok());
        let had = [("content-type", "application/json")];
        assert_eq!(send(&app, "POST", "/push/taken", SECRET, &had, r#"{"items":["a"]}"#).await.status(), 204);
        assert_eq!(send(&app, "POST", "/push/taken", "another secret", &had, r#"{"items":["b"]}"#).await.status(), 404);
        // One about the same item takes its place, as does one that names it.
        send(&app, "PUT", &to, "token", &[("divergent-item", "b")], "newer").await;
        assert_eq!(line(&mut second).await["sealed"], STANDARD.encode("newer"));
        send(&app, "PUT", &to, "token", &[("divergent-item", "c"), ("divergent-replaces", "b, x")], "three").await;
        let mut third = send(&app, "GET", "/push", SECRET, &[], "").await.into_body();
        assert_eq!(line(&mut third).await["item"], "c");

        // Removed.
        assert_eq!(send(&app, "DELETE", &to, "token", &[], "").await.status(), 204);
        assert!(tokio::time::timeout(Duration::from_secs(5), async { while third.frame().await.is_some() {} }).await.is_ok());
        assert_eq!(send(&app, "GET", "/push", SECRET, &[], "").await.status(), 404);
    }

    #[tokio::test]
    async fn what_is_too_large_or_misnamed_is_refused() {
        let (_, app) = relay();
        let to = format!("/push/{}", address_of(SECRET));
        assert_eq!(send(&app, "PUT", &to, "token", &[("divergent-item", "a")], &"x".repeat(MAX_SEALED + 1)).await.status(), 413);
        assert_eq!(send(&app, "PUT", &to, "token", &[("divergent-item", "a b")], "x").await.status(), 400);
        assert_eq!(send(&app, "PUT", "/push/short", "token", &[("divergent-item", "a")], "x").await.status(), 400);
        // A mailbox can be made before there is anything for it.
        assert_eq!(send(&app, "PUT", &to, "token", &[], "").await.status(), 204);
        assert_eq!(send(&app, "GET", "/push", SECRET, &[], "").await.status(), 200);
    }

    #[tokio::test]
    async fn an_iphone_gets_each_through_apple_until_apple_no_longer_knows_it() {
        use crate::apple::tests::{TOKEN, service, target};
        let to = format!("/push/{}", address_of(SECRET));
        let json_type = [("content-type", "application/json")];
        let place = target().kept().to_string();
        // A relay without a key says so, and one with a key knows only devices the server named.
        let (_, app) = relay();
        send(&app, "PUT", &to, "token", &[], "").await;
        assert_eq!(send(&app, "PUT", "/push/apple", SECRET, &json_type, &place).await.status(), 501);

        let (apple, mut hears) = service(vec![]).await;
        let mut relay = Relay::new(crate::Mailbox::in_memory(), "token".into(), Box::new(|| 1000));
        relay.push = Arc::new(Push { apple: Some(Arc::new(apple)), ..Push::default() });
        let relay = Arc::new(relay);
        let app = crate::router(relay.clone());
        assert_eq!(send(&app, "PUT", "/push/apple", SECRET, &json_type, &place).await.status(), 404);
        send(&app, "PUT", &to, "token", &[], "").await;
        assert_eq!(send(&app, "PUT", "/push/apple", SECRET, &json_type, "{}").await.status(), 400);
        assert_eq!(send(&app, "PUT", "/push/apple", SECRET, &json_type, &place).await.status(), 204);
        // What was seen elsewhere is nothing to show, but waits for the app.
        send(&app, "PUT", &to, "token", &[("divergent-item", "seen-a"), ("divergent-quiet", "1")], "seen").await;
        send(&app, "PUT", &to, "token", &[("divergent-item", "a")], "one").await;
        let heard = tokio::time::timeout(Duration::from_secs(5), hears.recv()).await.unwrap().unwrap();
        assert_eq!((heard.token.as_str(), &heard.body["sealed"]), (TOKEN, &json!(STANDARD.encode("one"))));
        assert!(hears.try_recv().is_err());
        let mut held = send(&app, "GET", "/push", SECRET, &[], "").await.into_body();
        assert_eq!((line(&mut held).await["item"].clone(), line(&mut held).await["item"].clone()), (json!("seen-a"), json!("a")));

        // The same app in another space: its token leaves the first.
        let known = |address: &str| relay.push.boxes.lock().unwrap().by_address[address].apple.is_some();
        send(&app, "PUT", &format!("/push/{}", address_of("other")), "token", &[], "").await;
        assert_eq!(send(&app, "PUT", "/push/apple", "other", &json_type, &place).await.status(), 204);
        assert!(!known(&address_of(SECRET)) && known(&address_of("other")));
        // Turned off.
        assert_eq!(send(&app, "PUT", "/push/apple", "other", &json_type, "null").await.status(), 204);
        assert!(!known(&address_of("other")));
    }

    #[tokio::test]
    async fn a_device_apple_no_longer_knows_is_forgotten_by_that_name_and_the_rest_is_kept_over_a_restart() {
        use crate::apple::tests::{service, target};
        let file = std::env::temp_dir().join(format!("divergent-push-apple-{}.json", std::process::id()));
        let address = address_of(SECRET);
        let first = Push::open(file.clone());
        first.put(&address, "", &[], vec![], 1000);
        assert!(first.reach(&address, Some(target()), 1000));
        let mut push = Push::open(file.clone());
        push.apple = Some(Arc::new(service(vec![(410, "Unregistered")]).await.0));
        let push = Arc::new(push);
        assert_eq!(push.boxes.lock().unwrap().by_address[&address].apple, Some(target()));
        push.put(&address, "a", &[], vec![1], 1000);
        push.forward(address.clone(), "a".into(), vec![1], 1000);
        tokio::time::timeout(Duration::from_secs(5), async {
            while push.boxes.lock().unwrap().by_address[&address].apple.is_some() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(push.boxes.lock().unwrap().by_address[&address].held.len(), 1);
        std::fs::remove_file(file).unwrap();
    }

    #[test]
    fn it_is_held_for_a_day_and_over_a_restart_and_the_oldest_go_first() {
        let file = std::env::temp_dir().join(format!("divergent-push-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&file);
        let (address, idle) = (address_of("a"), address_of("b"));
        let items = |push: &Push| push.boxes.lock().unwrap().by_address.get(&address).map(|mailbox| mailbox.held.iter().map(|held| held.item.clone()).collect::<Vec<_>>());
        {
            let push = Push::open(file.clone());
            for i in 0..MOST_HELD + 2 {
                assert!(push.put(&address, &format!("i{i}"), &[], vec![1], 1000 + i as u64));
            }
            push.put(&idle, "", &[], vec![], 1000);
        }
        let push = Push::open(file.clone());
        assert_eq!(items(&push).unwrap().len(), MOST_HELD);
        assert_eq!(items(&push).unwrap()[0], "i2");
        push.sweep(1002 + HELD_FOR);
        assert_eq!(items(&push).unwrap()[0], "i3");
        push.sweep(1000 + FORGOTTEN_AFTER);
        assert!(push.boxes.lock().unwrap().by_address.is_empty());
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "{}");
        std::fs::remove_file(file).unwrap();
    }
}
