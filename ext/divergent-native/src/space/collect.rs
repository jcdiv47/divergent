//! Collecting this device's notifications while the app isn't connected (docs/architecture/devices.md "Notifications"): one
//! connection to the relay that stays open, over which they come sealed. On Android a foreground service holds it
//! (`android/src/dev/divergent/Connected.java`) and shows what [`Collector::next`] gives it, also when no UI runs.
//!
//! What it needs is kept apart from the device's other secrets ([`Place`]): it opens notifications and nothing else.

use std::sync::Mutex;
use std::time::{Duration, SystemTime};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use divergent_roster::seal;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::Notify;
use zeroize::Zeroizing;

use crate::reason;

/// The relay says something every 45 seconds. A connection quiet for so long is dead.
const QUIET: Duration = Duration::from_secs(100);
const PATIENCE: Duration = Duration::from_secs(20);
const LONGEST_WAIT: Duration = Duration::from_secs(60);
/// No line of the relay's is longer.
const LONGEST: usize = 64 << 10;

/// Where this device collects, and what opens what it finds there.
#[derive(Serialize, Deserialize, Clone, PartialEq)]
pub struct Place {
    pub relay: String,
    /// Known to this device alone: the server has only the address that follows from it.
    pub secret: String,
    /// The private half of the notification key, in base64.
    pub private: String,
    pub space: String,
    pub device: String,
}

/// The address the holder of `secret` collects at, as the relay works it out.
pub fn address_of(secret: &str) -> String {
    Sha256::digest(secret.as_bytes()).iter().map(|byte| format!("{byte:02x}")).collect()
}

impl Place {
    fn open(&self, sealed: &str) -> Option<Value> {
        let private = Zeroizing::new(STANDARD.decode(&self.private).ok()?);
        serde_json::from_slice(&seal::open_notice(sealed, &self.space, &self.device, &private)?).ok()
    }
}

/// How a notification shows on Android, or what it takes away: `{ show: … }` or `{ clear: <bot> }`.
pub fn worded(notice: &Value) -> Option<Value> {
    let bot = notice["botId"].as_str()?;
    let kind = notice["kind"].as_str()?;
    if kind == "seen" {
        return Some(json!({ "clear": bot }));
    }
    let (channel, priority) = match kind {
        "approval" => ("approvals", "high"),
        "reminder" => ("reminders", "high"),
        "routine" => ("routines", "quiet"),
        // Its bots can do nothing until then.
        "locked" => ("approvals", "normal"),
        _ => ("answers", "normal"),
    };
    let (title, body) = if kind == "locked" { (reason::text("notifications.locked.title"), reason::text("notifications.locked.detail")) } else { (reason::said(&notice["title"]), reason::said(&notice["body"])) };
    let name = reason::text(&format!("notifications.channel.{channel}"));
    Some(json!({ "show": { "id": notice["id"], "title": title, "body": body, "bot": bot, "channel": channel, "name": name, "priority": priority } }))
}

#[derive(Default)]
struct State {
    place: Option<Place>,
    open: Option<reqwest::Response>,
    pending: Vec<u8>,
    /// What came and wasn't given out yet.
    waiting: Vec<(String, Option<Value>)>,
    /// What was given out, which the relay is told once it was shown.
    shown: Vec<String>,
    connected: Option<bool>,
    failed: u32,
    /// In the system's time, which goes on while the phone sleeps.
    heard: Option<SystemTime>,
}

pub struct Collector {
    state: tokio::sync::Mutex<State>,
    nudged: Notify,
    /// Whether what is open now has to be opened anew.
    again: Mutex<bool>,
    stopped: std::sync::atomic::AtomicBool,
}

impl Collector {
    pub const fn new() -> Collector {
        Collector { state: tokio::sync::Mutex::const_new(State { place: None, open: None, pending: Vec::new(), waiting: Vec::new(), shown: Vec::new(), connected: None, failed: 0, heard: None }), nudged: Notify::const_new(), again: Mutex::new(false), stopped: std::sync::atomic::AtomicBool::new(false) }
    }

    /// Something changed: the network (`anew`), or time passed while the phone slept. A connection that is quiet for too
    /// long is opened again.
    pub fn nudge(&self, anew: bool) {
        if anew {
            *self.again.lock().unwrap() = true;
        }
        self.nudged.notify_one();
    }

    pub fn stop(&self) {
        self.stopped.store(true, std::sync::atomic::Ordering::SeqCst);
        self.nudged.notify_one();
    }

    /// Waits for the next thing to do: `{ show }`, `{ clear }`, or `{ connected: <whether> }` when that changed. `None`
    /// once it was stopped, or when this device collects nowhere. The one before is taken for shown.
    pub async fn next(&self, place: impl Fn() -> Option<Place>) -> Option<Value> {
        let mut state = self.state.lock().await;
        let state = &mut *state;
        loop {
            if self.stopped.swap(false, std::sync::atomic::Ordering::SeqCst) {
                *state = State::default();
                return None;
            }
            let now = place()?;
            if state.place.as_ref() != Some(&now) {
                *state = State { place: Some(now.clone()), ..State::default() };
            }
            if !state.shown.is_empty() && tell(&now, &state.shown).await {
                state.shown.clear();
            }
            if !state.waiting.is_empty() {
                let (item, notice) = state.waiting.remove(0);
                state.shown.push(item);
                match notice.as_ref().and_then(worded) {
                    Some(what) => return Some(what),
                    None => continue,
                }
            }
            let quiet = state.heard.is_some_and(|heard| heard.elapsed().is_ok_and(|elapsed| elapsed > QUIET));
            if std::mem::take(&mut *self.again.lock().unwrap()) || quiet {
                (state.open, state.heard) = (None, None);
            }
            let Some(open) = &mut state.open else {
                match connect(&now).await {
                    Ok(open) => {
                        (state.open, state.failed, state.heard) = (Some(open), 0, Some(SystemTime::now()));
                        state.pending.clear();
                        if state.connected.replace(true) != Some(true) {
                            return Some(json!({ "connected": true }));
                        }
                    }
                    Err(error) => {
                        log::info!("notifications: the relay can't be reached: {error}");
                        state.failed += 1;
                        // A moment without a network is nothing to show.
                        if state.failed == 3 && state.connected.replace(false) != Some(false) {
                            return Some(json!({ "connected": false }));
                        }
                        let wait = Duration::from_secs(1 << state.failed.min(6)).min(LONGEST_WAIT);
                        let _ = tokio::time::timeout(wait, self.nudged.notified()).await;
                    }
                }
                continue;
            };
            let read = tokio::select! {
                read = tokio::time::timeout(QUIET, open.chunk()) => read,
                () = self.nudged.notified() => continue,
            };
            let Ok(Ok(Some(chunk))) = read else {
                state.open = None;
                continue;
            };
            state.heard = Some(SystemTime::now());
            state.pending.extend_from_slice(&chunk);
            while let Some(end) = state.pending.iter().position(|byte| *byte == b'\n') {
                let line: Vec<u8> = state.pending.drain(..=end).collect();
                let Ok(line) = serde_json::from_slice::<Value>(&line) else { continue };
                if let (Some(item), Some(sealed)) = (line["item"].as_str(), line["sealed"].as_str()) {
                    // One that doesn't open is for keys this device no longer has.
                    state.waiting.push((item.into(), now.open(sealed)));
                }
            }
            if state.pending.len() > LONGEST {
                state.open = None;
            }
        }
    }
}

fn client() -> Result<reqwest::Client, String> {
    // Never to another address: the secret would go there too.
    reqwest::Client::builder().redirect(reqwest::redirect::Policy::none()).connect_timeout(PATIENCE).build().map_err(|e| e.to_string())
}

async fn connect(place: &Place) -> Result<reqwest::Response, String> {
    let asked = client()?.get(format!("{}/push", place.relay)).bearer_auth(&place.secret).send();
    let answer = tokio::time::timeout(PATIENCE, asked).await.map_err(|_| "it doesn't answer")?.map_err(|e| e.without_url().to_string())?;
    if answer.status().is_success() { Ok(answer) } else { Err(format!("it answered {}", answer.status())) }
}

/// What the relay holds for this device now, opened, which it then no longer does.
#[cfg_attr(not(target_os = "ios"), allow(dead_code))]
pub async fn held(place: &Place) -> Result<Vec<Value>, String> {
    /// The relay sends all it holds at once.
    const NO_MORE: Duration = Duration::from_secs(2);
    let mut open = connect(place).await?;
    let mut came = Vec::new();
    while let Ok(Ok(Some(chunk))) = tokio::time::timeout(NO_MORE, open.chunk()).await {
        came.extend_from_slice(&chunk);
    }
    // One cut short is left for the next time.
    let lines: Vec<Value> = came.split_inclusive(|byte| *byte == b'\n').filter_map(|line| serde_json::from_slice(line).ok()).collect();
    let items: Vec<_> = lines.iter().filter_map(|line| line["item"].as_str().map(str::to_owned)).collect();
    if !items.is_empty() {
        tell(place, &items).await;
    }
    Ok(lines.iter().filter_map(|line| place.open(line["sealed"].as_str()?)).collect())
}

/// Tells the relay where Apple reaches this device.
#[cfg_attr(not(target_os = "ios"), allow(dead_code))]
pub async fn reach(place: &Place, target: &Value) -> Result<(), String> {
    let asked = client()?.put(format!("{}/push/apple", place.relay)).bearer_auth(&place.secret).header("content-type", "application/json").body(target.to_string()).timeout(PATIENCE).send();
    let answer = asked.await.map_err(|e| e.without_url().to_string())?;
    if answer.status().is_success() { Ok(()) } else { Err(format!("it answered {}", answer.status())) }
}

async fn tell(place: &Place, items: &[String]) -> bool {
    let Ok(client) = client() else { return false };
    let told = client.post(format!("{}/push/taken", place.relay)).bearer_auth(&place.secret).header("content-type", "application/json").body(json!({ "items": items }).to_string()).timeout(PATIENCE).send();
    told.await.is_ok_and(|answer| answer.status().is_success())
}

/// The service's side: Java calls these by name.
#[cfg(target_os = "android")]
mod service {
    use nsh::jni::JNIEnv;
    use nsh::jni::objects::{JClass, JString};
    use nsh::jni::sys::{jboolean, jstring};

    use super::{Collector, Place};

    static COLLECTOR: Collector = Collector::new();

    /// `folder` is where the app keeps its keys: no UI may have said so in this process.
    #[unsafe(no_mangle)]
    extern "system" fn Java_dev_divergent_Connected_next<'a>(mut env: JNIEnv<'a>, _: JClass<'a>, folder: JString<'a>) -> jstring {
        let Ok(folder) = env.get_string(&folder).map(String::from) else { return std::ptr::null_mut() };
        let done = std::panic::catch_unwind(|| {
            let folder = std::path::PathBuf::from(folder);
            crate::secrets::set_fallback_dir(folder.clone());
            crate::reason::recall_language(&folder);
            crate::host::runtime().block_on(COLLECTOR.next(|| {
                let kept = crate::secrets::read(crate::space::PLACE).ok()??;
                serde_json::from_str::<Place>(&kept).ok()
            }))
        });
        match done.ok().flatten().map(|what| env.new_string(what.to_string())) {
            Some(Ok(text)) => text.into_raw(),
            _ => std::ptr::null_mut(),
        }
    }

    #[unsafe(no_mangle)]
    extern "system" fn Java_dev_divergent_Connected_nudge(_: JNIEnv<'_>, _: JClass<'_>, anew: jboolean) {
        COLLECTOR.nudge(anew != 0);
    }

    /// The app was swiped away, and its UI with it, which would have let the tunnel rest.
    #[unsafe(no_mangle)]
    extern "system" fn Java_dev_divergent_Connected_swiped(_: JNIEnv<'_>, _: JClass<'_>) {
        if let Ok(space) = crate::space::get() {
            space.rest();
        }
    }

    /// How old what this phone shares ahead of time may get while the app is closed.
    const FRESH: std::time::Duration = std::time::Duration::from_secs(60 * 60);
    /// Android keeps the phone awake for no longer.
    const WITHIN: std::time::Duration = std::time::Duration::from_secs(25);

    /// Shares it anew if that is due. Whether it began to, for which the phone has to stay awake. Only while the app was
    /// opened since its process began: this service by itself has no key that reaches the space.
    #[unsafe(no_mangle)]
    extern "system" fn Java_dev_divergent_Connected_freshen(_: JNIEnv<'_>, _: JClass<'_>) -> jboolean {
        let Some(space) = crate::space::get().ok().filter(|space| space.is_stale(FRESH)) else { return 0 };
        std::thread::spawn(move || {
            if !space.freshen(WITHIN) {
                log::info!("nothing was shared in the background");
            }
        });
        1
    }

    #[unsafe(no_mangle)]
    extern "system" fn Java_dev_divergent_Connected_end(_: JNIEnv<'_>, _: JClass<'_>) {
        COLLECTOR.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn relay_at(listener: tokio::net::TcpListener, relay: Arc<divergent_relay::Relay>) -> tokio::task::JoinHandle<()> {
        let app = divergent_relay::router(relay).into_make_service_with_connect_info::<std::net::SocketAddr>();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() })
    }

    /// The iPhone's extension is Swift: it opens what the server seals, and words it as this module does.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_extension_of_the_iphone_opens_what_is_sealed_and_says_the_same() {
        let (private, public) = seal::new_key();
        let dir = std::env::temp_dir().join(format!("divergent-extension-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let main = r#"
import Foundation
let lines = try! String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8).split(separator: "\n").map(String.init)
let opener = try! JSONDecoder().decode(Opener.self, from: Data(lines[0].utf8))
let texts = Texts(folder: URL(fileURLWithPath: CommandLine.arguments[2]), language: opener.language)
for line in lines.dropFirst() {
    guard let notice = open(line, with: opener, texts: texts) else { print("null"); continue }
    print(String(data: try! JSONSerialization.data(withJSONObject: [notice.id, notice.kind, notice.bot, notice.title, notice.body]), encoding: .utf8)!)
}
"#;
        std::fs::write(dir.join("main.swift"), main).unwrap();
        let program = dir.join("open");
        let built = std::process::Command::new("xcrun").args(["swiftc", "-Onone", "-target", if cfg!(target_arch = "aarch64") { "arm64-apple-macos14.0" } else { "x86_64-apple-macos14.0" }, "-o"]).arg(&program).arg(root.join("ios/NotificationService/Notice.swift")).arg(dir.join("main.swift")).output().unwrap();
        assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
        let notices = [
            json!({ "id": "a", "kind": "answer", "botId": "jarvis", "title": "Jarvis", "body": "Hello, 世界" }),
            json!({ "id": "b", "kind": "approval", "botId": "jarvis", "title": { "key": "approval.needed" }, "body": { "key": "step.askBot", "values": { "bot": "My %{bot}" } } }),
            json!({ "id": "c", "kind": "routine", "botId": "jarvis", "title": { "parts": ["Two", { "time": "08:00" }, 3] }, "body": { "lines": ["a", "b"] } }),
            json!({ "id": "locked", "kind": "locked", "botId": "" }),
        ];
        for language in ["en", "zh"] {
            let mut lines = vec![json!({ "private": STANDARD.encode(&*private), "space": "s", "device": "d", "language": language }).to_string()];
            lines.extend(notices.iter().map(|notice| seal::seal_notice(notice.to_string().as_bytes(), "s", "d", &public).unwrap()));
            // For another device, and no notification at all.
            lines.push(seal::seal_notice(b"{}", "s", "other", &public).unwrap());
            lines.push("AAAA".into());
            std::fs::write(dir.join("sealed"), lines.join("\n")).unwrap();
            let said = std::process::Command::new(&program).arg(dir.join("sealed")).arg(root.join("../../locales")).output().unwrap();
            assert!(said.status.success(), "{}", String::from_utf8_lossy(&said.stderr));
            let said: Vec<Value> = String::from_utf8(said.stdout).unwrap().lines().map(|line| serde_json::from_str(line).unwrap()).collect();
            let word = |text: &Value| reason::said_in(language == "zh", text);
            let mut expected: Vec<Value> = notices[..3].iter().map(|n| json!([n["id"], n["kind"], n["botId"], word(&n["title"]), word(&n["body"])])).collect();
            let locked = |part: &str| reason::write(language == "zh", &format!("notifications.locked.{part}"), &[]);
            expected.push(json!(["locked", "locked", "", locked("title"), locked("detail")]));
            expected.extend([Value::Null, Value::Null]);
            assert_eq!(said, expected);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn what_is_held_and_what_comes_is_shown_once_also_after_the_connection_was_lost() {
        let (private, public) = seal::new_key();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let place = Place { relay: format!("http://{}", listener.local_addr().unwrap()), secret: "secret".into(), private: STANDARD.encode(&*private), space: "s".into(), device: "d".into() };
        let relay = Arc::new(divergent_relay::Relay::new(divergent_relay::Mailbox::in_memory(), "token".into(), Box::new(divergent_relay::now)));
        let address = address_of("secret");
        assert_eq!(address, divergent_relay::push::address_of("secret"));
        let put = |item: &str, notice: Value| {
            let sealed = STANDARD.decode(seal::seal_notice(notice.to_string().as_bytes(), "s", "d", &public).unwrap()).unwrap();
            assert!(relay.push.put(&address, item, &[], sealed, divergent_relay::now()));
        };
        put("a", json!({ "id": "a", "kind": "answer", "botId": "jarvis", "title": "Jarvis", "body": "Hello" }));
        relay.push.put(&address, "bad", &[], vec![1, 2, 3], divergent_relay::now());
        let _server = relay_at(listener, relay.clone());

        let collector = Collector::new();
        let next = || async { tokio::time::timeout(Duration::from_secs(10), collector.next(|| Some(place.clone()))).await.expect("nothing came") };
        assert_eq!(next().await, Some(json!({ "connected": true })));
        let shown = next().await.unwrap()["show"].clone();
        assert_eq!((&shown["title"], &shown["body"], &shown["channel"], &shown["priority"]), (&json!("Jarvis"), &json!("Hello"), &json!("answers"), &json!("normal")));
        put("b", json!({ "id": "b", "kind": "approval", "botId": "jarvis", "title": { "key": "approval.needed", "values": {} }, "body": "Buy milk" }));
        let shown = next().await.unwrap()["show"].clone();
        assert_eq!((&shown["title"], &shown["priority"]), (&json!("Approval needed"), &json!("high")));

        // The network changed: it connects again, and what it had already isn't there any more.
        put("c", json!({ "id": "seen-jarvis", "kind": "seen", "botId": "jarvis" }));
        collector.nudge(true);
        assert_eq!(next().await, Some(json!({ "clear": "jarvis" })));
        put("d", json!({ "id": "locked", "kind": "locked", "botId": "" }));
        assert_eq!(next().await.unwrap()["show"]["title"], "Tap to unlock your bots");
        collector.stop();
        assert_eq!(next().await, None);
        // An iPhone reads what is there when its app opens, once.
        put("e", json!({ "id": "e", "kind": "answer", "botId": "jarvis" }));
        put("f", json!({ "id": "seen-jarvis", "kind": "seen", "botId": "jarvis" }));
        let kinds = |held: Vec<Value>| held.iter().map(|notice| notice["kind"].as_str().unwrap().to_owned()).collect::<Vec<_>>();
        assert!(kinds(held(&place).await.unwrap()).ends_with(&["answer".into(), "seen".into()]));
        assert!(held(&place).await.unwrap().is_empty());
        assert!(reach(&place, &json!({ "token": "a".repeat(64), "topic": "dev.divergent.app" })).await.unwrap_err().contains("501"));
        assert_eq!(collector.next(|| None).await, None);
    }
}
