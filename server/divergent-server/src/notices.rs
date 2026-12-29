//! What the person's devices are told while they don't look (docs/architecture/server.md "Notifications"). The agent says
//! what is worth it, and this brings it to each device: over its tunnel, and when the device doesn't say within a few
//! seconds that it has it, sealed through the relay ([`divergent_roster::seal`]). A connection can look alive long after a
//! phone went to sleep, so only the device's own word counts.
//!
//! Which device collects where is kept beside the space, since a locked space has to say that it is locked.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use divergent_roster::{Device, seal};
use serde_json::{Value, json};

use crate::devices::Clients;
use crate::roster::{Members, replace};

/// How long a connected device has to say that it has one.
const WITHIN: Duration = Duration::from_secs(10);
/// The most of a text that goes through the relay, in bytes: its limit is that of Apple's service.
const MOST_TEXT: usize = 1200;
/// The most the whole of it takes before it is sealed: Apple's limit is 4 KB, for the base64 of it and what goes around.
const MOST: usize = 2800;
const FILE: &str = "push.json";
/// The item that says the space is locked.
const LOCKED: &str = "locked";

struct Waiting {
    device: String,
    message: Value,
    until: Instant,
}

#[derive(Default)]
struct Inner {
    /// Where each device collects.
    addresses: BTreeMap<String, String>,
    waiting: Vec<Waiting>,
    /// What each device was told and hasn't been told is seen, by bot: the items, and whether one went through the relay.
    told: HashMap<(String, String), HashSet<String>>,
}

pub struct Notices {
    members: Arc<Members>,
    clients: Arc<Clients>,
    file: PathBuf,
    inner: Mutex<Inner>,
    more: Condvar,
    /// Hands something to whoever speaks with the relay.
    out: Box<dyn Fn(&Value) + Send + Sync>,
    relay: OnceLock<String>,
}

fn id_of(message: &Value) -> &str {
    message["id"].as_str().unwrap_or_default()
}

/// Cuts a text at a character near `most` bytes.
fn cut(text: &mut Value, most: usize) {
    if let Value::String(text) = text
        && text.len() > most
    {
        let end = (0..=most).rev().find(|at| text.is_char_boundary(*at)).unwrap_or(0);
        text.truncate(end);
        text.push('…');
    }
}

/// Makes a notice what is sealed: without what only the tunnel needs, and short enough for the relay. Resolves the items
/// it takes the place of. A text is itself, or `{ key, values }` for the device to word.
fn shorten(notice: &mut Value) -> Value {
    let Some(fields) = notice.as_object_mut() else { return Value::Null };
    fields.remove("type");
    let replaces = fields.remove("items").unwrap_or_default();
    // Shorter again where that wasn't enough: a line break or a quote takes two bytes, and there may be many values.
    for most in [MOST_TEXT, MOST_TEXT / 2, MOST_TEXT / 4, MOST_TEXT / 16] {
        let fields = notice.as_object_mut().expect("seen above");
        for (name, most) in [("title", most / 4), ("body", most)] {
            let Some(text) = fields.get_mut(name) else { continue };
            cut(text, most);
            for value in text.get_mut("values").and_then(Value::as_object_mut).into_iter().flat_map(|values| values.values_mut()) {
                cut(value, most / 4);
            }
        }
        if notice.to_string().len() <= MOST {
            break;
        }
    }
    replaces
}

pub fn address_ok(address: &str) -> bool {
    address.len() == 64 && address.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

impl Notices {
    pub fn open(data: &Path, members: Arc<Members>, clients: Arc<Clients>, out: impl Fn(&Value) + Send + Sync + 'static) -> Arc<Notices> {
        let file = data.join(FILE);
        let addresses = std::fs::read(&file).ok().and_then(|text| serde_json::from_slice(&text).ok()).unwrap_or_default();
        let notices = Arc::new(Notices { members, clients, file, inner: Mutex::new(Inner { addresses, ..Inner::default() }), more: Condvar::new(), out: Box::new(out), relay: OnceLock::new() });
        let weak = Arc::downgrade(&notices);
        std::thread::spawn(move || watch(&weak));
        let weak = Arc::downgrade(&notices);
        notices.clients.on_notice(move |message| {
            if let (Some(notices), Ok(message)) = (weak.upgrade(), serde_json::from_str::<Value>(message)) {
                notices.tell(message);
            }
        });
        notices
    }

    /// Where the devices find the relay.
    pub fn set_relay(&self, url: &str) {
        let _ = self.relay.set(url.to_owned());
    }

    pub fn relay(&self) -> Option<&str> {
        self.relay.get().map(String::as_str)
    }

    fn save(&self, inner: &Inner) {
        if let Err(error) = replace(&self.file, json!(inner.addresses).to_string().as_bytes()) {
            log::error!("where the devices collect notifications couldn't be kept: {error}");
        }
    }

    /// A device says where it collects, or with `None` that it doesn't any more.
    pub fn register(&self, device: &str, address: Option<&str>) -> Result<(), String> {
        if address.is_some_and(|address| !address_ok(address)) {
            return Err("That isn't an address for notifications.".into());
        }
        let mut inner = self.inner.lock().unwrap();
        let before = match address {
            Some(address) => inner.addresses.insert(device.into(), address.into()),
            None => inner.addresses.remove(device),
        };
        if before.as_deref() != address {
            self.save(&inner);
        }
        drop(inner);
        if let Some(before) = before.filter(|before| Some(before.as_str()) != address) {
            (self.out)(&json!({ "type": "push-end", "address": before }));
        }
        if let Some(address) = address {
            // Makes its place there, so that the device can wait at it.
            (self.out)(&json!({ "type": "push", "address": address }));
        }
        Ok(())
    }

    /// Has the relay know every device's place, and no removed one's.
    pub fn sync(&self) {
        let mut inner = self.inner.lock().unwrap();
        let gone: Vec<_> = inner.addresses.keys().filter(|device| !self.members.has(device)).cloned().collect();
        let ended: Vec<_> = gone.iter().filter_map(|device| inner.addresses.remove(device)).collect();
        if !ended.is_empty() {
            self.save(&inner);
        }
        inner.told.retain(|(device, _), _| !gone.contains(device));
        inner.waiting.retain(|waiting| !gone.contains(&waiting.device));
        let addresses: Vec<_> = inner.addresses.values().cloned().collect();
        drop(inner);
        for address in ended {
            (self.out)(&json!({ "type": "push-end", "address": address }));
        }
        for address in addresses {
            (self.out)(&json!({ "type": "push", "address": address }));
        }
    }

    /// Brings `{ type: "notify", id, botId, title, body, kind }` to every device, or `{ type: "seen", botId }` to those
    /// that were told of that bot.
    pub fn tell(&self, message: Value) {
        let bot = message["botId"].as_str().unwrap_or_default().to_owned();
        for device in self.members.now().devices() {
            let place = (device.id.clone(), bot.clone());
            let mut inner = self.inner.lock().unwrap();
            let notice = if message["type"] == "seen" {
                let Some(items) = inner.told.remove(&place) else { continue };
                // What it hasn't heard of yet it needn't any more.
                inner.waiting.retain(|waiting| waiting.device != device.id || !items.contains(id_of(&waiting.message)));
                json!({ "type": "notice", "id": format!("seen-{bot}"), "kind": "seen", "botId": bot, "items": items })
            } else {
                inner.told.entry(place).or_default().insert(id_of(&message).to_owned());
                let mut notice = message.clone();
                notice["type"] = json!("notice");
                notice
            };
            let sent = self.clients.session(&device.id).inspect(|session| session.send(notice.to_string()));
            if sent.is_some() {
                inner.waiting.push(Waiting { device: device.id.clone(), message: notice, until: Instant::now() + WITHIN });
                self.more.notify_all();
            } else {
                drop(inner);
                self.push(device, notice);
            }
        }
    }

    /// The device has it.
    pub fn noticed(&self, device: &str, id: &str) {
        self.inner.lock().unwrap().waiting.retain(|waiting| waiting.device != device || id_of(&waiting.message) != id);
    }

    /// Its connection ended, so nothing it was sent will be confirmed.
    pub fn gone(&self, device: &str) {
        for waiting in self.inner.lock().unwrap().waiting.iter_mut().filter(|waiting| waiting.device == device) {
            waiting.until = Instant::now();
        }
        self.more.notify_all();
    }

    /// The space waits to be unlocked, which any device does as its app opens. Each says it in its own words.
    pub fn locked(&self) {
        self.tell(json!({ "type": "notify", "id": LOCKED, "botId": "", "kind": "locked" }));
    }

    pub fn unlocked(&self) {
        self.tell(json!({ "type": "seen", "botId": "" }));
    }

    /// Hands it to the relay, sealed for the device. Nothing for one that doesn't collect there.
    fn push(&self, device: &Device, mut notice: Value) {
        let Some(address) = self.inner.lock().unwrap().addresses.get(&device.id).cloned() else { return };
        let id = id_of(&notice).to_owned();
        // The relay can't see that there is nothing to show.
        let quiet = notice["kind"] == "seen";
        let replaces = shorten(&mut notice);
        match seal::seal_notice(notice.to_string().as_bytes(), self.members.now().space(), &device.id, &device.notification_key) {
            Some(sealed) => (self.out)(&json!({ "type": "push", "address": address, "item": id, "replaces": replaces, "quiet": quiet, "sealed": sealed })),
            None => log::warn!("a device's key for notifications can't be used"),
        }
    }
}

/// Hands on what wasn't confirmed in time.
fn watch(notices: &Weak<Notices>) {
    while let Some(notices) = notices.upgrade() {
        let mut inner = notices.inner.lock().unwrap();
        let now = Instant::now();
        let late: Vec<Waiting> = inner.waiting.extract_if(.., |waiting| waiting.until <= now).collect();
        if late.is_empty() {
            let wait = inner.waiting.iter().map(|waiting| waiting.until - now).min().unwrap_or(Duration::from_secs(5));
            drop(notices.more.wait_timeout(inner, wait).unwrap());
            continue;
        }
        drop(inner);
        let roster = notices.members.now();
        for waiting in late {
            if let Some(device) = roster.device(&waiting.device) {
                notices.push(device, waiting.message);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_notice_of_any_shape_becomes_one_that_fits() {
        let long = "ä".repeat(3000);
        for text in [json!("Jarvis"), json!(long), json!({ "key": "approval.skill", "values": { "name": long } }), json!("\n\"".repeat(3000)), json!({ "key": "a", "values": { "a": long, "b": long, "c": long, "d": long, "e": long } }), json!({ "key": "approval.needed" }), json!({ "lines": ["a", "b"] }), json!(["a"]), json!(7), Value::Null] {
            let mut notice = json!({ "type": "notice", "id": "a", "kind": "answer", "botId": "jarvis", "title": text, "body": text });
            assert_eq!(shorten(&mut notice), Value::Null);
            assert!(notice.get("type").is_none() && notice["title"].is_null() == text.is_null());
            assert!(notice.to_string().len() <= MOST, "{}", notice.to_string().len());
        }
        let mut seen = json!({ "type": "notice", "id": "seen-jarvis", "kind": "seen", "botId": "jarvis", "items": ["a", "b"] });
        assert_eq!(shorten(&mut seen), json!(["a", "b"]));
        assert_eq!(seen, json!({ "id": "seen-jarvis", "kind": "seen", "botId": "jarvis" }));
        let mut locked = json!({ "type": "notice", "id": "locked", "kind": "locked", "botId": "" });
        shorten(&mut locked);
        assert_eq!(locked, json!({ "id": "locked", "kind": "locked", "botId": "" }));
    }
}
