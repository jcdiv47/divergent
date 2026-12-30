//! `divergent-native`: the app's native module. It is this device's side of its space on a server (docs/architecture/devices.md)
//! and holds its keys; the UI reaches the space only through it. It also does what the UI can't by itself: scanning,
//! authentication, photos and PDFs, reminders the system shows.

#[cfg(tailcat)]
#[cfg_attr(not(target_os = "ios"), allow(dead_code))]
mod apple_push;
mod auth;
#[cfg(target_os = "ios")]
mod background;
#[cfg(target_os = "android")]
mod connected;
// Only a device of a space lends it.
#[cfg_attr(not(tailcat), allow(dead_code))]
#[cfg_attr(not(any(target_os = "ios", target_os = "android")), allow(dead_code))]
mod alarms;
mod calendar;
mod clip;
#[cfg(target_os = "android")]
mod java;
mod keyfield;
mod location;
mod login;
mod page_picture;
pub mod pdf;
mod qr;
mod reason;
#[cfg(all(tailcat, target_os = "ios"))]
mod refresh;
#[cfg_attr(not(target_os = "ios"), allow(dead_code))]
mod photos;
#[cfg_attr(not(any(target_os = "ios", target_os = "android")), allow(dead_code))]
mod health;
#[cfg_attr(not(tailcat), allow(dead_code))]
mod maps;
mod music;
mod reminders;
#[cfg(target_os = "ios")]
mod swift;
#[cfg(target_os = "ios")]
mod scanner;
#[cfg(target_os = "android")]
#[path = "scanner_android.rs"]
mod scanner;
pub mod secrets;
#[cfg(target_os = "ios")]
mod selection_menu;
#[cfg(tailcat)]
pub mod space;
pub mod tunnel;

pub use divergent_host as host;
use divergent_host::photo;

use std::path::PathBuf;
use std::sync::OnceLock;

use nsh_core::JsonValue;
use nsh_core::prelude::*;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

/// What the nshm exports to TSX, imported from `divergent-native`.
#[native_module("divergent-native")]
fn native(registry: &mut Registry) {
    registry.module::<Agent>();
    #[cfg(all(tailcat, target_os = "ios"))]
    {
        refresh::install();
        apple_push::install();
    }
}

/// The secure key field on the Mac (`nativeComponent("divergent.key-field")` in TSX).
#[native_components(macos)]
fn components(components: &nsh_platform_macos::Components) {
    components.register(keyfield::NAME, std::rc::Rc::new(keyfield::make));
}

/// The secure key field and the pairing code scanner on iPhone and iPad, and what a pressed reminder opens.
#[native_components(ios)]
fn components(components: &nsh_platform_ios::Components) {
    components.register(keyfield::NAME, std::rc::Rc::new(keyfield::make));
    components.register(scanner::NAME, std::rc::Rc::new(scanner::make));
    reminders::on_open(open_thread);
}

/// The secure key field and the pairing code scanner on Android, and what a pressed notification opens.
#[native_components(android)]
fn components(components: &nsh::Components) {
    components.register(keyfield::NAME, std::rc::Rc::new(keyfield::make));
    components.register(scanner::NAME, std::rc::Rc::new(scanner::make));
    reminders::on_open(open_thread);
}

/// Has the UI open the Thread of `bot`, whose notification was pressed.
#[cfg(any(target_os = "ios", target_os = "android"))]
fn open_thread(bot: &str) {
    let _ = events().0.send(serde_json::json!({ "type": "open-thread", "botId": bot }).to_string());
}

fn events() -> &'static (UnboundedSender<String>, tokio::sync::Mutex<UnboundedReceiver<String>>) {
    static EVENTS: OnceLock<(UnboundedSender<String>, tokio::sync::Mutex<UnboundedReceiver<String>>)> = OnceLock::new();
    EVENTS.get_or_init(|| {
        let (sender, receiver) = unbounded_channel();
        (sender, tokio::sync::Mutex::new(receiver))
    })
}

/// Starts the client of the space on its folder, once: the UI does, or on iPhone and iPad a refresh that has none.
#[cfg(tailcat)]
fn open_space(dir: PathBuf) {
    secrets::set_fallback_dir(dir.clone());
    let sender = events().0.clone();
    space::init(dir, move |message| {
        let _ = sender.send(message);
    });
}

/// Runs what blocks on a thread of its own.
#[cfg(target_os = "ios")]
async fn off_the_ui<T: Send + 'static>(work: impl FnOnce() -> Result<T, String> + Send + 'static) -> Result<T, String> {
    let (sender, receiver) = tokio::sync::oneshot::channel();
    std::thread::spawn(move || sender.send(work()));
    receiver.await.map_err(|e| e.to_string())?
}

fn home() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."))
}

/// The name and bytes, in base64, of a dropped file a message can take.
fn dropped(uri: &str) -> Result<(String, String), String> {
    use base64::Engine;
    use std::io::Read;
    const GONE: &str = "That file can't be opened.";
    const LARGE: &str = "That file is too large to attach.";
    let path = reqwest::Url::parse(uri).ok().filter(|u| u.scheme() == "file").and_then(|u| u.to_file_path().ok()).ok_or(GONE)?;
    let name = path.file_name().and_then(|n| n.to_str()).ok_or(GONE)?.to_owned();
    let most: u64 = match path.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase().as_str() {
        "jpg" | "jpeg" | "png" | "gif" | "webp" => 40 << 20,
        "txt" | "md" | "markdown" | "csv" | "tsv" | "json" | "xml" | "yaml" | "yml" | "log" => 32 << 10,
        "pdf" => pdf::BYTES as u64,
        _ => return Err("Only photos (JPEG, PNG, GIF, WebP), PDFs and text documents can be attached.".into()),
    };
    let found = std::fs::symlink_metadata(&path).map_err(|_| GONE)?;
    if !found.is_file() {
        return Err(GONE.into());
    }
    let mut bytes = Vec::new();
    // Read to one byte past the most, whatever its size was said to be.
    std::fs::File::open(&path).map_err(|_| GONE)?.take(most + 1).read_to_end(&mut bytes).map_err(|_| GONE)?;
    if bytes.len() as u64 > most {
        return Err(LARGE.into());
    }
    Ok((name, base64::engine::general_purpose::STANDARD.encode(bytes)))
}

/// Why a build that carries no tunnel can't join a space.
#[cfg(not(tailcat))]
const NO_TUNNEL: &str = "This app can't connect to a server.";

/// This device, and through it the agent in its space.
#[module]
pub struct Agent;

#[module]
impl Agent {
    /// Opens this device's place in its space, once. `options`: `{ kind: "phone" | "tablet" | "mac" }`. Resolves what the
    /// device is: `{ kind, platform, simulator, joins }`; `joins` is whether this build carries the tunnel.
    pub fn start(options: JsonValue) -> Result<JsonValue, String> {
        // With Keep Running on, a copy opened from the Dock or Finder hands itself to launchd first.
        if cfg!(target_os = "macos") && login::adopt() {
            std::process::exit(0);
        }
        let dir = nsh_core::data_dir().unwrap_or_else(|| home().join(".divergent")).join("space");
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        #[cfg(all(tailcat, target_os = "ios"))]
        refresh::started(&dir);
        #[cfg(tailcat)]
        open_space(dir);
        let platform = if cfg!(target_os = "macos") { "macos" } else if cfg!(target_os = "android") { "android" } else { "ios" };
        Ok(serde_json::json!({
            "kind": options.get("kind").and_then(|kind| kind.as_str()).unwrap_or(if platform == "macos" { "mac" } else { "phone" }),
            "platform": platform,
            "simulator": cfg!(all(target_os = "ios", target_abi = "sim")),
            "joins": cfg!(tailcat),
        }))
    }

    /// Replaces the reminder mirror: schedules the upcoming reminders (`{ id, at, title, body, botId }[]`, at most 48) as
    /// local notifications on iPhone and iPad and as alarms on Android, so they fire while the app is suspended.
    /// `channel` is what Android's settings call them. Resolves how many it scheduled; 0 on the Mac, whose agent fires
    /// reminders itself.
    pub fn mirror_reminders(reminders: JsonValue, channel: String) -> u32 {
        let alerts = reminders
            .as_array()
            .map(|list| {
                list.iter()
                    .filter_map(|r| {
                        Some(reminders::Alert {
                            id: r.get("id")?.as_str()?.to_owned(),
                            at: r.get("at")?.as_f64()?,
                            title: r.get("title").and_then(|v| v.as_str()).unwrap_or("Reminder").to_owned(),
                            body: r.get("body").and_then(|v| v.as_str()).unwrap_or("").to_owned(),
                            bot: r.get("botId").and_then(|v| v.as_str()).unwrap_or("").to_owned(),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        reminders::mirror(alerts, &channel) as u32
    }

    /// Shows a notification on Android: `{ id, title, body, botId, channel, channelName, priority }` (`high`, `normal`
    /// or `quiet`). Pressing it sends
    /// `open-thread` with its bot. Resolves whether it shows; elsewhere the UI shows its own.
    pub fn show_alert(alert: JsonValue) -> bool {
        #[cfg(target_os = "android")]
        {
            reminders::show(["id", "title", "body", "botId", "channel", "channelName", "priority"].map(|key| alert.get(key).and_then(|v| v.as_str()).unwrap_or("")))
        }
        #[cfg(not(target_os = "android"))]
        {
            let _ = alert;
            false
        }
    }

    /// Keeps the app running after it left the screen, while a bot works: about three minutes at most on Android, about
    /// 30 s on iPhone and iPad. `{ title, text, botId, channelName }` of the notification that says so on Android, or null
    /// once nothing works or the app is back. Resolves whether it was asked to run on, and on Android whether it does.
    pub fn keep_working(notice: JsonValue) -> bool {
        #[cfg(target_os = "android")]
        {
            let text = |key: &str| notice.get(key).and_then(|v| v.as_str()).unwrap_or("");
            reminders::keep_working((!notice.is_null()).then(|| [text("title"), text("text"), text("botId"), text("channelName")]))
        }
        #[cfg(target_os = "ios")]
        {
            background::keep_working(!notice.is_null());
            !notice.is_null()
        }
        #[cfg(not(any(target_os = "ios", target_os = "android")))]
        {
            let _ = notice;
            false
        }
    }

    /// Takes away the notifications `bot_id` has showing on a phone or tablet, once its Thread is on screen.
    pub fn clear_alerts(bot_id: String) {
        #[cfg(target_os = "android")]
        reminders::clear(&bot_id);
        #[cfg(all(tailcat, target_os = "ios"))]
        apple_push::clear(&bot_id, Default::default());
        #[cfg(not(any(target_os = "android", all(tailcat, target_os = "ios"))))]
        let _ = bot_id;
    }

    /// Whether the user lets the app read this device's location, without asking: `default` (not asked yet, or an Allow
    /// Once is over), `granted`, `denied` or `unavailable`. A request about where the user is asks, never Settings.
    pub async fn location_access() -> String {
        location::access().await.to_owned()
    }

    /// The language the app shows (`en`, `zh`), for what device authentication says it is for.
    pub fn set_language(language: String) {
        reason::set_language(&language);
        #[cfg(all(tailcat, target_os = "ios"))]
        apple_push::language_changed();
    }

    /// Puts the selection menu of answers in the app's order on iPhone and iPad, once there is text to select.
    pub fn order_selection_menu() {
        #[cfg(target_os = "ios")]
        selection_menu::order();
    }

    /// Waits for the agent's next server messages (JSON text each); resolves
    /// with every message queued at that moment.
    pub async fn next() -> Vec<String> {
        let mut receiver = events().1.lock().await;
        let mut out = Vec::new();
        if let Some(first) = receiver.recv().await {
            out.push(first);
        }
        while let Ok(more) = receiver.try_recv() {
            out.push(more);
            if out.len() >= 256 {
                break;
            }
        }
        out
    }

    /// Keep Running (Mac): `{ available, keepRunning, managed }`. `available` is false in a development host.
    pub fn login_status() -> JsonValue {
        login::status()
    }

    /// Turns Keep Running on. Resolves `true` when the app must quit now so launchd starts it again.
    pub fn keep_running_enable() -> Result<bool, String> {
        login::enable()
    }

    /// Turns Keep Running off; the app keeps running.
    pub fn keep_running_disable() -> Result<(), String> {
        login::disable()
    }

    /// Makes Divergent the active app (Quick Ask from its global shortcut, while another app has the keyboard).
    pub fn bring_to_front() {
        login::bring_to_front();
    }

    /// This device's place in a space on a server, for Settings → Devices and the list of bots (`space/client.rs`).
    pub fn space_status() -> JsonValue {
        #[cfg(tailcat)]
        {
            space::get().map(|space| space.status()).unwrap_or_else(|_| serde_json::json!({ "member": false, "devices": [] }))
        }
        #[cfg(not(tailcat))]
        serde_json::json!({ "member": false, "devices": [] })
    }

    /// The app is on screen again: a lost connection is tried at once.
    pub fn space_wake() {
        #[cfg(tailcat)]
        {
            if let Ok(space) = space::get() {
                space.wake();
                #[cfg(target_os = "ios")]
                photos::device::back();
            }
        }
        #[cfg(not(tailcat))]
        {}
    }

    /// Shows this device's copy after a month without its space, once the owner authenticated. `false` when that was
    /// cancelled.
    pub async fn space_open_copy() -> Result<bool, String> {
        #[cfg(tailcat)]
        {
            let reason = reason::reason("openCopy", &[]);
            space::away(move |space| Ok(space.open_copy(|| host::runtime().block_on(auth::authenticate(reason))))).await
        }
        #[cfg(not(tailcat))]
        Err(NO_TUNNEL.into())
    }

    /// The messages that wait to be sent, as the UI wrote them.
    pub async fn space_queue() -> Result<Vec<String>, String> {
        #[cfg(tailcat)]
        {
            space::away(|space| Ok(space.queue_all())).await
        }
        #[cfg(not(tailcat))]
        Err(NO_TUNNEL.into())
    }

    /// Keeps one, in place of the one with its ID. It is on the disk once this resolves.
    pub async fn space_queue_put(id: String, message: String) -> Result<(), String> {
        #[cfg(tailcat)]
        {
            space::away(move |space| space.queue_put(&id, &message)).await
        }
        #[cfg(not(tailcat))]
        {
            let _ = (id, message);
            Err(NO_TUNNEL.into())
        }
    }

    /// Forgets one that was sent or taken out.
    pub async fn space_queue_remove(id: String) -> Result<(), String> {
        #[cfg(tailcat)]
        {
            space::away(move |space| space.queue_remove(&id)).await
        }
        #[cfg(not(tailcat))]
        {
            let _ = id;
            Err(NO_TUNNEL.into())
        }
    }

    /// How many bytes this device's copy of the space takes.
    pub async fn space_copy_size() -> Result<f64, String> {
        #[cfg(tailcat)]
        {
            space::away(|space| Ok(space.copy_size() as f64)).await
        }
        #[cfg(not(tailcat))]
        Err(NO_TUNNEL.into())
    }

    /// Clear This Device's Copy.
    pub async fn space_clear_copy() -> Result<(), String> {
        #[cfg(tailcat)]
        {
            space::away(|space| Ok(space.clear_copy())).await
        }
        #[cfg(not(tailcat))]
        Err(NO_TUNNEL.into())
    }

    /// Collects this device's notifications from the relay while the app isn't connected, on Android with a service that
    /// shows itself and on iPhone and iPad through Apple, or no longer.
    pub async fn stay_connected(on: bool) -> Result<(), String> {
        #[cfg(tailcat)]
        {
            space::away(move |space| Ok(space.collect(on && cfg!(any(target_os = "android", target_os = "ios"))))).await
        }
        #[cfg(not(tailcat))]
        {
            let _ = on;
            Err(NO_TUNNEL.into())
        }
    }

    /// The app left the screen: where notifications are collected, the tunnel rests until `space_wake`.
    pub fn space_rest() {
        #[cfg(tailcat)]
        if let Ok(space) = space::get() {
            space.rest();
        }
    }

    /// Whether the app is free of Android's limits for saving battery, which some makers make stricter; true elsewhere.
    pub fn battery_unrestricted() -> bool {
        #[cfg(target_os = "android")]
        {
            connected::unrestricted()
        }
        #[cfg(not(target_os = "android"))]
        true
    }

    /// Asks for that on the system's own prompt.
    pub fn ask_battery() {
        #[cfg(target_os = "android")]
        connected::ask();
    }

    /// Sends one client message to the space. None that carries a key, changes the roster or claims authentication goes
    /// this way.
    pub fn space_send(message: String) -> Result<(), String> {
        #[cfg(tailcat)]
        {
            space::get()?.send(serde_json::from_str(&message).map_err(|e| e.to_string())?)
        }
        #[cfg(not(tailcat))]
        {
            let _ = message;
            Err(NO_TUNNEL.into())
        }
    }

    /// Tells the space that a `notice` was shown, or needn't be: otherwise it comes through the relay as well.
    pub fn space_noticed(id: String) {
        #[cfg(tailcat)]
        if let Ok(space) = space::get() {
            space.noticed(&id);
        }
        #[cfg(not(tailcat))]
        let _ = id;
    }

    /// Allow, or another message that needs it, signed with the approval key once the owner authenticated. Resolves
    /// whether it was sent.
    pub async fn space_confirm(message: String, reason: String) -> Result<bool, String> {
        #[cfg(tailcat)]
        {
            let message = serde_json::from_str(&message).map_err(|e| e.to_string())?;
            space::away(move |space| space.send_signed(message, &reason)).await
        }
        #[cfg(not(tailcat))]
        {
            let _ = (message, reason);
            Err(NO_TUNNEL.into())
        }
    }

    /// Joins a space with a scanned or pasted link; `space_status().joining` follows it.
    pub fn space_join(link: String) -> Result<(), String> {
        #[cfg(tailcat)]
        {
            space::get()?.join(&link)
        }
        #[cfg(not(tailcat))]
        {
            let _ = link;
            Err(NO_TUNNEL.into())
        }
    }

    /// The recovery code as it was typed, for a new-device link.
    pub fn space_join_code(code: String) -> Result<(), String> {
        #[cfg(tailcat)]
        {
            space::get()?.join_code(code.into())
        }
        #[cfg(not(tailcat))]
        {
            let _ = code;
            Err(NO_TUNNEL.into())
        }
    }

    /// The sheet for joining closed.
    pub fn space_join_done() {
        #[cfg(tailcat)]
        {
            if let Ok(space) = space::get() {
                space.join_done();
            }
        }
        #[cfg(not(tailcat))]
        {}
    }

    /// Add a Device…, after device authentication; the code follows in `space_status().pairing`. `false` when that was
    /// cancelled.
    pub async fn space_pair_start() -> Result<bool, String> {
        #[cfg(tailcat)]
        {
            if !auth::authenticate(reason::reason("addDeviceAny", &[])).await {
                return Ok(false);
            }
            space::away(|space| space.pair_start()).await.map(|()| true)
        }
        #[cfg(not(tailcat))]
        Err(NO_TUNNEL.into())
    }

    /// Add "<name>": signs the device that came into the space. `false` when authentication was cancelled.
    pub async fn space_pair_accept() -> Result<bool, String> {
        #[cfg(tailcat)]
        {
            let name = space::get()?.pair_name().unwrap_or_default();
            space::away(move |space| space.pair_accept(&reason::reason("addDevice", &[("name", &name)]))).await
        }
        #[cfg(not(tailcat))]
        Err(NO_TUNNEL.into())
    }

    /// The sheet with the code closed.
    pub fn space_pair_cancel() {
        #[cfg(tailcat)]
        {
            if let Ok(space) = space::get() {
                space.pair_cancel();
            }
        }
        #[cfg(not(tailcat))]
        {}
    }

    /// Remove…, for another device of the space.
    pub async fn space_remove(id: String) -> Result<bool, String> {
        #[cfg(tailcat)]
        {
            let name = space::get()?.name_of(&id).ok_or("That device isn't on the list any more.")?;
            space::away(move |space| space.remove(&id, &reason::reason("removeDevice", &[("name", &name)]))).await
        }
        #[cfg(not(tailcat))]
        {
            let _ = id;
            Err(NO_TUNNEL.into())
        }
    }

    /// The recovery code that waits to be saved, after device authentication; null when there is none or that was
    /// cancelled. It is shown and never kept by the UI.
    pub async fn space_recovery() -> Result<JsonValue, String> {
        #[cfg(tailcat)]
        {
            if !auth::authenticate_recent(reason::reason("showRecovery", &[]), std::time::Duration::from_secs(60)).await {
                return Ok(JsonValue::Null);
            }
            space::away(|space| Ok(space.recovery().map_or(JsonValue::Null, |code| code.as_str().into()))).await
        }
        #[cfg(not(tailcat))]
        Err(NO_TUNNEL.into())
    }

    /// Save to a File… on the Mac: writes the recovery code that waits to be saved to `path`, which the person chose.
    pub async fn space_save_recovery(path: String) -> Result<(), String> {
        #[cfg(tailcat)]
        {
            space::away(move |space| {
                let code = space.recovery().ok_or("There is no code to save.")?;
                let text = zeroize::Zeroizing::new(format!("Divergent\n{}\n", code.as_str()));
                std::fs::write(&path, text.as_bytes()).map_err(|error| format!("Couldn't use {path}: {error}"))
            })
            .await
        }
        #[cfg(not(tailcat))]
        {
            let _ = path;
            Err(NO_TUNNEL.into())
        }
    }

    /// Shares what this device shares ahead of time now, as the person turned that on: the system may ask them.
    pub fn space_share() {
        #[cfg(tailcat)]
        if let Ok(space) = space::get() {
            space.share(true);
        }
    }

    /// Photo Search on iPhone and iPad: `{ status, looked, total, photos: { id, date }[] }` for `{ query, also?, from?, to?,
    /// favoritesOnly?, screenshotsOnly? }`, or only how far the index is without words. `ask`: the system may ask the person.
    pub async fn photos_page(ask: JsonValue) -> Result<JsonValue, String> {
        #[cfg(target_os = "ios")]
        return off_the_ui(move || photos::device::page(&ask)).await;
        #[cfg(not(target_os = "ios"))]
        {
            let _ = ask;
            Err("Photos are searched on an iPhone or iPad only.".into())
        }
    }

    /// One of its photos as JPEG in base64, at most `side` pixels; null while only iCloud has it.
    pub async fn photos_picture(id: String, side: u32) -> Result<JsonValue, String> {
        #[cfg(target_os = "ios")]
        return off_the_ui(move || photos::device::picture(&id, side)).await;
        #[cfg(not(target_os = "ios"))]
        {
            let _ = (id, side);
            Err("Photos are searched on an iPhone or iPad only.".into())
        }
    }

    /// Copies a text marked as a secret.
    pub fn copy_secret(text: String) -> Result<(), String> {
        clip::copy(&text)
    }

    /// Copies the recovery code that waits to be saved, marked as a secret.
    pub async fn space_copy_recovery() -> Result<(), String> {
        #[cfg(tailcat)]
        {
            space::away(|space| clip::copy(space.recovery().ok_or("There is no code to copy.")?.as_str())).await
        }
        #[cfg(not(tailcat))]
        Err(NO_TUNNEL.into())
    }

    /// The person saved the recovery code, so this device forgets it.
    pub fn space_recovery_saved() -> Result<(), String> {
        #[cfg(tailcat)]
        {
            space::get()?.recovery_saved()
        }
        #[cfg(not(tailcat))]
        Err(NO_TUNNEL.into())
    }

    /// New Recovery Code…, which ends the one before. `false` when authentication was cancelled.
    pub async fn space_new_recovery() -> Result<bool, String> {
        #[cfg(tailcat)]
        {
            space::away(|space| space.new_recovery(&reason::reason("newRecovery", &[]))).await
        }
        #[cfg(not(tailcat))]
        Err(NO_TUNNEL.into())
    }

    /// Removes the space's key for a service. `false` when authentication was cancelled. One is saved by the key field
    /// alone, which JavaScript can't look into.
    pub async fn space_remove_key(service: String) -> Result<bool, String> {
        #[cfg(tailcat)]
        {
            space::away(move |space| space.set_key(&service, None, None, &reason::reason("removeKey", &[("service", space::service_name(&service))]))).await
        }
        #[cfg(not(tailcat))]
        {
            let _ = service;
            Err(NO_TUNNEL.into())
        }
    }

    /// Lock Now.
    pub async fn space_lock() -> Result<(), String> {
        #[cfg(tailcat)]
        {
            space::away(|space| space.lock()).await
        }
        #[cfg(not(tailcat))]
        Err(NO_TUNNEL.into())
    }

    /// Unlocks a space that somebody locked.
    pub fn space_unlock() -> Result<(), String> {
        #[cfg(tailcat)]
        {
            space::get()?.unlock();
            Ok(())
        }
        #[cfg(not(tailcat))]
        Err(NO_TUNNEL.into())
    }

    /// Leave This Server…: takes this device off the space's list when that can be reached, and deletes what it has of it.
    pub async fn space_leave() -> Result<bool, String> {
        #[cfg(tailcat)]
        {
            // Where the space can be reached, the signature that takes this device off its list asks.
            if !space::get()?.is_reached() && !auth::authenticate(reason::reason("leaveServer", &[])).await {
                return Ok(false);
            }
            space::away(|space| space.leave(&reason::reason("leaveServer", &[]))).await
        }
        #[cfg(not(tailcat))]
        Err(NO_TUNNEL.into())
    }

    /// A QR code of `text` (a pairing code's link) as a PNG `data:` URI for an `Image`.
    pub fn qr(text: String) -> Result<String, String> {
        qr::data_uri(&text)
    }

    /// A photo as a message carries it: `data` is any picture's bytes in base64. Resolves `{ data, type }`, at most 1,536
    /// pixels on its longest side and 1 MiB, the way up it shows and without what the camera wrote into it.
    pub async fn fit_photo(data: String) -> Result<JsonValue, String> {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        host::runtime().spawn_blocking(move || {
            let _ = sender.send(photo::fit_base64(&data));
        });
        let (data, kind) = receiver.await.map_err(|e| e.to_string())??;
        Ok(serde_json::json!({ "data": data, "type": kind }).into())
    }

    /// The text of a PDF, `data` its bytes in base64: `{ pages: [{ number, text, recognised? }], skipped: [numbers] }`. Read on
    /// the device; the pages without text are recognised, the first ten of them.
    pub async fn read_pdf(data: String) -> Result<JsonValue, String> {
        use base64::Engine;
        let (sender, receiver) = tokio::sync::oneshot::channel();
        host::runtime().spawn_blocking(move || {
            let bytes = base64::engine::general_purpose::STANDARD.decode(&data).unwrap_or_default();
            let _ = sender.send(pdf::read(&bytes));
        });
        Ok(receiver.await.map_err(|e| e.to_string())??.into())
    }

    /// A file dropped on the Thread, by its `file:` URL. Resolves `{ name, data }`, its bytes in base64. Only a regular file
    /// that isn't a link opens, and only a picture, a PDF or a text document of a size a message can take.
    pub async fn read_dropped(uri: String) -> Result<JsonValue, String> {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        host::runtime().spawn_blocking(move || {
            let _ = sender.send(dropped(&uri));
        });
        let (name, data) = receiver.await.map_err(|e| e.to_string())??;
        Ok(serde_json::json!({ "name": name, "data": data }).into())
    }

    /// Draws an HTML page's document (`src/page-document.ts`) off screen, in a viewport of `width` by `height` points.
    /// Resolves its picture as a PNG `data:` URI for an `Image`; only on the Mac, iPhone and iPad.
    pub async fn draw_page(html: String, width: f64, height: f64) -> Result<String, String> {
        page_picture::take(html, width, height).await
    }

    /// Asks the device owner to authenticate (Face ID, Touch ID, passcode or
    /// account password); resolves whether they did.
    pub async fn authenticate(reason: String) -> bool {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        host::runtime().spawn(async move {
            let _ = sender.send(auth::authenticate(reason).await);
        });
        receiver.await.unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::dropped;

    #[test]
    fn only_a_regular_photo_or_text_document_is_read_when_dropped() {
        let dir = std::env::temp_dir().join(format!("divergent-drop-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let at = |name: &str| reqwest::Url::from_file_path(dir.join(name)).unwrap().to_string();
        std::fs::write(dir.join("a list.md"), "hi").unwrap();
        std::fs::write(dir.join("big.txt"), vec![b'a'; (32 << 10) + 1]).unwrap();
        std::fs::write(dir.join("id_rsa"), "secret").unwrap();
        std::os::unix::fs::symlink(dir.join("id_rsa"), dir.join("link.txt")).unwrap();
        std::fs::create_dir_all(dir.join("folder.txt")).unwrap();
        assert_eq!(dropped(&at("a list.md")).unwrap(), ("a list.md".to_owned(), "aGk=".to_owned()));
        for refused in ["big.txt", "id_rsa", "link.txt", "folder.txt", "gone.txt"] {
            assert!(dropped(&at(refused)).is_err(), "{refused}");
        }
        assert!(dropped("https://example.com/a.txt").is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }



}
