//! `divergent-native`: the app's native module. It runs the agent
//! (`divergent-host`, its own QuickJS VM on its own thread), gives it the
//! Keychain and this device's services, and is the UI's only door to it: the
//! client protocol, in process (docs/architecture/host.md "Client protocol").

mod auth;
#[cfg(target_os = "ios")]
mod background;
mod device;
pub mod devices;
mod keyfield;
pub mod kit;
mod location;
mod login;
mod page_picture;
pub mod pdf;
mod reason;
#[cfg(any(target_os = "ios", test))]
mod refresh;
mod reminders;
#[cfg(target_os = "ios")]
mod scanner;
pub mod secrets;
#[cfg(tailcat)]
pub mod space;
pub mod tunnel;

pub use divergent_host as host;
use divergent_host::photo;

use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use nsh_core::JsonValue;
use nsh_core::prelude::*;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

/// What the nshm exports to TSX, imported from `divergent-native`.
#[native_module("divergent-native")]
fn native(registry: &mut Registry) {
    secrets::install();
    device::install();
    registry.module::<Agent>();
    #[cfg(target_os = "ios")]
    refresh::install();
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

/// The secure key field on Android, and what a pressed notification opens.
#[native_components(android)]
fn components(components: &nsh::Components) {
    components.register(keyfield::NAME, std::rc::Rc::new(keyfield::make));
    reminders::on_open(open_thread);
}

/// Has the UI open the Thread of `bot`, whose notification was pressed.
#[cfg(any(target_os = "ios", target_os = "android"))]
fn open_thread(bot: &str) {
    let _ = events().0.send(serde_json::json!({ "type": "open-thread", "botId": bot }).to_string());
}

struct Running {
    host: host::Host,
    device: JsonValue,
}

static RUNNING: OnceLock<Running> = OnceLock::new();

fn events() -> &'static (UnboundedSender<String>, tokio::sync::Mutex<UnboundedReceiver<String>>) {
    static EVENTS: OnceLock<(UnboundedSender<String>, tokio::sync::Mutex<UnboundedReceiver<String>>)> = OnceLock::new();
    EVENTS.get_or_init(|| {
        let (sender, receiver) = unbounded_channel();
        (sender, tokio::sync::Mutex::new(receiver))
    })
}

static START_LOCK: Mutex<()> = Mutex::new(());

/// Whether the agent was started.
#[cfg(target_os = "ios")]
fn running() -> bool {
    RUNNING.get().is_some()
}

/// Now, in ms since the epoch.
#[cfg(target_os = "ios")]
fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// Starts the agent on its data in `data_dir`, once: the UI does, or on iPhone and iPad a refresh that has no UI. Resolves
/// what the device is.
fn start_agent(data_dir: &std::path::Path, options: JsonValue) -> Result<JsonValue, String> {
    let _guard = START_LOCK.lock().map_err(|e| e.to_string())?;
    if let Some(running) = RUNNING.get() {
        return Ok(running.device.clone());
    }
    // With Keep Running on, a copy opened from the Dock or Finder hands itself to launchd before it opens the store.
    if cfg!(target_os = "macos") && login::adopt() {
        std::process::exit(0);
    }
    let tenant = data_dir.join("tenants").join("me");
    std::fs::create_dir_all(&tenant).map_err(|e| e.to_string())?;
    secrets::set_fallback_dir(tenant.clone());
    kit::relay::set_dir(tenant.clone());
    let datasets_dir = tenant.join("datasets");
    // A restore staged for this launch replaces the store and datasets before the agent opens them.
    let restored_vault = if cfg!(target_os = "macos") { host::backup::apply_staged(&tenant, &datasets_dir) } else { None };
    let restored = std::fs::remove_file(tenant.join("restored")).is_ok();
    let saved_vault = std::fs::read_to_string(tenant.join("vault-location")).ok().map(|s| PathBuf::from(s.trim())).filter(|p| p.is_absolute());
    let vault_dir = options
        .get("vaultDir")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or(restored_vault)
        .or(saved_vault)
        .or_else(|| {
            // Development runs can point the vault elsewhere; packaged builds always use the user's.
            if cfg!(debug_assertions) { std::env::var_os("DIVERGENT_DEV_VAULT").map(PathBuf::from) } else { None }
        })
        .unwrap_or_else(|| default_vault(data_dir));
    let platform = if cfg!(target_os = "ios") {
        "ios"
    } else if cfg!(target_os = "android") {
        "android"
    } else {
        "macos"
    };
    let kind = options.get("kind").and_then(|v| v.as_str()).unwrap_or(if platform == "macos" { "mac" } else { "phone" });
    let device = serde_json::json!({
        "kind": kind,
        "platform": platform,
        "simulator": cfg!(all(target_os = "ios", target_abi = "sim")),
        // Whether this build can pair with a Mac: it carries the tunnel.
        "pairs": cfg!(all(tailcat, target_os = "ios")),
        // Whether it can join a space on a server.
        "joins": cfg!(tailcat),
        "dataDir": tenant.display().to_string(),
        "vaultDir": vault_dir.display().to_string(),
        "datasetsDir": datasets_dir.display().to_string(),
        "defaultVault": default_vault(data_dir).display().to_string(),
    });
    let tenant_dir = tenant.clone();
    // On a device the vault, the datasets and the store are ordinary files; sealing them is the server's.
    let files: std::sync::Arc<dyn host::files::Files> = std::sync::Arc::new(host::files::PlainFiles::new(tenant, vault_dir, datasets_dir));
    let config = host::HostConfig {
        files: files.clone(),
        bundle: host::Bundle::Embedded,
        boot: serde_json::json!({ "device": device.clone(), "options": options, "restored": restored }),
        mac_tools: true,
    };
    let sender = events().0.clone();
    // A Mac is a hub: a message the agent addresses to a paired device goes only to it, and the views every
    // client shows go to each connected device as well (devices.md "Using a hub's bots").
    let hub = cfg!(target_os = "macos").then(|| hub_for(&tenant_dir));
    let host = host::start(config, move |message| {
        #[cfg(target_os = "ios")]
        if refresh::takes(&message) {
            return;
        }
        if hub.is_none_or(|hub| hub.dispatch(&message)) {
            let _ = sender.send(message);
        }
    });
    if cfg!(target_os = "macos") {
        host::webhook::start(files, host.clone());
        host::backup::start(host::backup::Paths { tenant: tenant_dir.clone(), vault: PathBuf::from(device["vaultDir"].as_str().unwrap_or_default()), datasets: PathBuf::from(device["datasetsDir"].as_str().unwrap_or_default()) });
    }
    #[cfg(all(tailcat, target_os = "macos"))]
    {
        // The Mac is a hub: paired devices' messages reach the agent as any client's do, once the gate let them.
        let to_agent = host.clone();
        tunnel::service::init(hub.expect("the Mac's hub"), std::sync::Arc::new(move |message| to_agent.client(message))).start();
    }
    #[cfg(all(tailcat, target_os = "ios"))]
    {
        // An iPhone or iPad paired to a Mac opens the Mac's bots: the hub's messages go to the UI as they come.
        let sender = events().0.clone();
        tunnel::link::init(tenant_dir.clone(), std::sync::Arc::new(move |message| {
            let _ = sender.send(message);
        }))
        .connect();
    }
    #[cfg(tailcat)]
    {
        let sender = events().0.clone();
        space::init(tenant_dir.clone(), move |message| {
            let _ = sender.send(message);
        });
    }
    let _ = RUNNING.set(Running { host, device: device.clone() });
    Ok(device)
}

fn home() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."))
}

/// The default vault folder: `Divergent Vault` in the app's own directory on the Mac, which macOS lets the app read
/// without asking; the app's Documents folder on iPhone and iPad; the app's files directory on Android.
fn default_vault(data_dir: &std::path::Path) -> PathBuf {
    if cfg!(target_os = "ios") {
        home().join("Documents")
    } else if cfg!(target_os = "android") {
        data_dir.join("Divergent Vault")
    } else {
        mac_vault(data_dir, &home())
    }
}

/// A vault still in Documents, the default of earlier versions, stays the vault until its folder is moved: the app
/// never starts on an empty one while the user's files are there.
fn mac_vault(data_dir: &std::path::Path, home: &std::path::Path) -> PathBuf {
    let own = data_dir.join("Divergent Vault");
    let earlier = home.join("Documents").join("Divergent Vault");
    if earlier.is_dir() && !own.exists() { earlier } else { own }
}

/// Saves a provider or service key, typed into the secure key field, to this device's Keychain. The key goes
/// nowhere else: the agent only learns that the service has one. There is deliberately no way to call this from
/// JavaScript (docs/architecture/trust.md "Secrets").
///
/// The first key (setup) needs no authentication; adding or replacing one later asks for it, as every key change in
/// Settings does. An MCP server's token (`mcp-<id>`) is bound to `origin`, the address the field was shown for.
pub(crate) async fn store_key(service: &str, value: &str, origin: Option<&str>) -> Result<(), String> {
    if secrets::is_mcp(service) {
        return store_token(service, value, origin).await;
    }
    if !secrets::is_service(service) {
        return Err(format!("Unknown service {service}"));
    }
    let value = value.trim();
    if value.is_empty() {
        return Err("Paste the key first.".into());
    }
    if value.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err("That doesn't look like a key: it has spaces or line breaks in it.".into());
    }
    let first = secrets::SERVICES.iter().all(|s| !secrets::has(s));
    if !first && !auth::authenticate(reason::reason("saveKey", &[("service", service)])).await {
        return Err("Authentication was cancelled".into());
    }
    secrets::set(service, value)?;
    keys_changed();
    Ok(())
}

/// Saves the relay's token, typed into the secure key field in Settings → Devices, after device authentication.
pub(crate) async fn store_relay_token(value: &str) -> Result<(), String> {
    let value = value.trim();
    if value.is_empty() || value.len() > 256 || value.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err("Paste the token the relay shows (divergent-relay token).".into());
    }
    if !auth::authenticate_recent(reason::reason("saveRelayToken", &[]), std::time::Duration::from_secs(60)).await {
        return Err("Authentication was cancelled".into());
    }
    secrets::private_set(kit::relay::TOKEN, value)?;
    relay_changed();
    Ok(())
}

/// The relay's address or token changed: a hub starts its server again through it.
fn relay_changed() {
    #[cfg(all(tailcat, target_os = "macos"))]
    if let Some(service) = tunnel::service::get() {
        service.start();
    }
}

/// The hub service, or why there is none on this device.
#[cfg(all(tailcat, target_os = "macos"))]
fn hub_service() -> Result<&'static tunnel::service::Service, String> {
    tunnel::service::get().ok_or_else(|| "The agent is not running".into())
}

/// An MCP server's Authorization token: a bare token is sent as `Bearer <token>`; one with a scheme (`Token …`)
/// as typed.
async fn store_token(service: &str, value: &str, origin: Option<&str>) -> Result<(), String> {
    let url = origin
        .and_then(|o| reqwest::Url::parse(o).ok())
        .filter(|u| (u.scheme() == "https" || u.scheme() == "http") && u.host_str().is_some())
        .ok_or("Enter the server's address first.")?;
    let value = value.trim();
    if value.is_empty() {
        return Err("Paste the token first.".into());
    }
    if value.chars().any(|c| c.is_control()) {
        return Err("That doesn't look like a token: it has line breaks in it.".into());
    }
    let parts: Vec<&str> = value.split_whitespace().collect();
    let header = match parts.as_slice() {
        [token] => format!("Bearer {token}"),
        [scheme, token] => format!("{scheme} {token}"),
        _ => return Err("That doesn't look like a token: enter it alone, or a scheme and the token.".into()),
    };
    let host = url.host_str().unwrap_or_default().to_owned();
    if !auth::authenticate_recent(reason::reason("saveToken", &[("host", &host)]), std::time::Duration::from_secs(60)).await {
        return Err("Authentication was cancelled".into());
    }
    secrets::set_mcp_token(service, &secrets::origin_of(&url), &header)?;
    keys_changed();
    Ok(())
}

fn keys_changed_like(kind: &str) {
    if let Some(running) = RUNNING.get() {
        running.host.client(serde_json::json!({ "type": kind }).to_string());
    }
}

fn keys_changed() {
    if let Some(running) = RUNNING.get() {
        running.host.client(serde_json::json!({ "type": "keys-changed" }).to_string());
    }
}

/// This Mac's hub: its paired devices and the sessions of those connected, which its tailcat server feeds.
fn hub_for(tenant: &std::path::Path) -> &'static devices::Hub {
    static HUB: OnceLock<devices::Hub> = OnceLock::new();
    HUB.get_or_init(|| devices::Hub::new(devices::Paired::open(tenant.to_path_buf())))
}

/// The existing item at `path` in the vault, links resolved; the vault itself for an empty `path`.
fn in_vault(vault: &std::path::Path, path: &str) -> Result<PathBuf, String> {
    let vault = vault.canonicalize().map_err(|_| "The vault folder can't be found.")?;
    let item = vault.join(path).canonicalize().map_err(|_| "The file is no longer in the vault.")?;
    if item.starts_with(&vault) { Ok(item) } else { Err("That isn't in the vault.".into()) }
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

/// The agent that runs in this app, on this device.
#[module]
pub struct Agent;

#[module]
impl Agent {
    /// Starts the agent on this device (once; later calls return the same
    /// device). `options`: `{ kind: "phone" | "tablet" | "mac", vaultDir?,
    /// deviceName? }`. Resolves the device: kind, platform, data and vault
    /// folders.
    pub fn start(options: JsonValue) -> Result<JsonValue, String> {
        let data_dir = nsh_core::data_dir().unwrap_or_else(|| home().join(".divergent"));
        #[cfg(target_os = "ios")]
        secrets::keep_readable();
        #[cfg(target_os = "ios")]
        refresh::started(&data_dir, options.get("kind").and_then(|v| v.as_str()).unwrap_or("phone"));
        start_agent(&data_dir, options)
    }

    /// Sends one client message (JSON text) to the agent. A message can't
    /// claim device authentication: use `confirm` for that.
    pub fn send(message: String) -> Result<(), String> {
        let running = RUNNING.get().ok_or("The agent is not running")?;
        let mut value: JsonValue = serde_json::from_str(&message).map_err(|e| e.to_string())?;
        if kit::custody::reserved(&value) {
            return Err("Apply a setup kit from its preview.".into());
        }
        if let Some(object) = value.as_object_mut() {
            object.remove("authenticated");
        }
        running.host.client(value.to_string());
        Ok(())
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

    /// Says when something is due next that needs the agent (ms since the epoch), or null when nothing is: iPhone and iPad
    /// ask iOS for a background refresh then, at the soonest 30 minutes from now.
    pub fn refresh_at(next: JsonValue) {
        #[cfg(target_os = "ios")]
        refresh::ask(next.as_f64());
        #[cfg(not(target_os = "ios"))]
        let _ = next;
    }

    /// Takes away the notifications `bot_id` has showing on Android, once its Thread is on screen.
    pub fn clear_alerts(bot_id: String) {
        #[cfg(target_os = "android")]
        reminders::clear(&bot_id);
        #[cfg(not(target_os = "android"))]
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
        #[cfg(target_os = "ios")]
        refresh::language(&language);
    }

    /// Asks the device owner to authenticate, then sends `message` marked as
    /// authenticated (Allow on an approval, a Persona change). Resolves
    /// whether it was sent; cancelling leaves the request pending.
    pub async fn confirm(message: String, reason: String) -> Result<bool, String> {
        let running = RUNNING.get().ok_or("The agent is not running")?;
        let mut value: JsonValue = serde_json::from_str(&message).map_err(|e| e.to_string())?;
        if kit::custody::reserved(&value) {
            return Err("Apply a setup kit from its preview.".into());
        }
        if !Self::authenticate(reason).await {
            return Ok(false);
        }
        if let Some(object) = value.as_object_mut() {
            object.insert("authenticated".into(), JsonValue::Bool(true));
        }
        running.host.client(value.to_string());
        Ok(true)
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

    /// Removes a service's key from this device's Keychain.
    pub async fn remove_key(service: String) -> Result<(), String> {
        if !Self::authenticate(reason::reason("removeKey", &[("service", &service)])).await {
            return Err("Authentication was cancelled".into());
        }
        secrets::delete(&service)?;
        if let Some(running) = RUNNING.get() {
            running.host.client(serde_json::json!({ "type": "keys-changed" }).to_string());
        }
        Ok(())
    }

    /// Approves a local MCP program for server `id` on the Mac (`{ command, args, env }`), after device
    /// authentication; the agent can start only programs approved here, exactly as approved.
    pub async fn approve_program(id: String, program: JsonValue) -> Result<(), String> {
        if !cfg!(target_os = "macos") {
            return Err("Local programs run only on the Mac.".into());
        }
        let shown = program.get("command").and_then(|v| v.as_str()).unwrap_or_default().to_owned();
        let (sender, receiver) = tokio::sync::oneshot::channel();
        host::runtime().spawn(async move {
            let _ = sender.send(auth::authenticate_recent(reason::reason("runProgram", &[("program", &shown)]), std::time::Duration::from_secs(60)).await);
        });
        if !receiver.await.unwrap_or(false) {
            return Err("Authentication was cancelled".into());
        }
        host::program::approve(&id, &program)?;
        if let Some(running) = RUNNING.get() {
            running.host.client(serde_json::json!({ "type": "programs-changed" }).to_string());
        }
        Ok(())
    }

    /// Approves an SSH host on the Mac (`{ alias, user?, port? }`) after device authentication; the agent can reach
    /// only hosts approved here, exactly as approved.
    pub async fn approve_ssh_host(id: String, host: JsonValue) -> Result<(), String> {
        if !cfg!(target_os = "macos") {
            return Err("SSH runs only on the Mac.".into());
        }
        let shown = host.get("alias").and_then(|v| v.as_str()).unwrap_or_default().to_owned();
        let (sender, receiver) = tokio::sync::oneshot::channel();
        host::runtime().spawn(async move {
            let _ = sender.send(auth::authenticate_recent(reason::reason("useSsh", &[("host", &shown)]), std::time::Duration::from_secs(60)).await);
        });
        if !receiver.await.unwrap_or(false) {
            return Err("Authentication was cancelled".into());
        }
        host::ssh::approve(&id, &host)
    }

    /// Backups for Settings: `{ enabled, folder, lastAt, lastFile, lastError, running, restoreStaged }`.
    pub fn backups_status() -> JsonValue {
        host::backup::status()
    }

    /// Turn On Backups, after device authentication: a new backup key, returned once as `{ code, folder }`.
    pub async fn backups_enable(folder: String) -> Result<JsonValue, String> {
        if !cfg!(target_os = "macos") {
            return Err("Backups run only on the Mac.".into());
        }
        if !Self::authenticate(reason::reason("backupsOn", &[])).await {
            return Err("Authentication was cancelled".into());
        }
        host::backup::enable(&folder)
    }

    /// Turn Off Backups (existing backups and their key stay).
    pub fn backups_disable() -> Result<(), String> {
        host::backup::disable()
    }

    /// Back Up Now. Resolves the new file's path.
    pub async fn backups_run() -> Result<String, String> {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        host::runtime().spawn_blocking(move || {
            let _ = sender.send(host::backup::back_up_now());
        });
        receiver.await.map_err(|e| e.to_string())?
    }

    /// Restore, after device authentication: checks the backup with the recovery code, writes the vault into a new or
    /// empty folder, and stages the store and datasets for the next launch.
    pub async fn backups_restore(file: String, code: String, vault_dir: String) -> Result<JsonValue, String> {
        if !Self::authenticate(reason::reason("restore", &[])).await {
            return Err("Authentication was cancelled".into());
        }
        let (sender, receiver) = tokio::sync::oneshot::channel();
        host::runtime().spawn_blocking(move || {
            let _ = sender.send(host::backup::restore(&file, &code, &vault_dir));
        });
        receiver.await.map_err(|e| e.to_string())?
    }

    /// Webhooks for Settings: `{ enabled, port, listening, error }`.
    pub fn webhooks_status() -> JsonValue {
        host::webhook::status()
    }

    /// Enable Webhooks, after device authentication: a new signing key, shown once (`{ key, port }`), and the listener
    /// on `127.0.0.1:<port>`.
    pub async fn webhooks_enable(port: u32) -> Result<JsonValue, String> {
        if !cfg!(target_os = "macos") {
            return Err("Webhooks run only on the Mac.".into());
        }
        if !(1024..=65535).contains(&port) {
            return Err("Choose a port from 1024 to 65535.".into());
        }
        if !Self::authenticate(reason::reason("webhooksOn", &[])).await {
            return Err("Authentication was cancelled".into());
        }
        let result = host::webhook::enable(port as u16)?;
        keys_changed_like("webhooks-changed");
        Ok(result)
    }

    /// Disable Webhooks and Delete Key.
    pub fn webhooks_disable() -> Result<(), String> {
        host::webhook::disable()?;
        keys_changed_like("webhooks-changed");
        Ok(())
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

    /// Show in Finder on the Mac: the vault folder for an empty `path`, else the file at `path` in it, selected. The UI
    /// has no file access of its own, so it can show nothing outside the vault.
    pub fn show_in_finder(path: String) -> Result<(), String> {
        if !cfg!(target_os = "macos") {
            return Err("Finder is only on the Mac.".into());
        }
        let running = RUNNING.get().ok_or("The agent is not running")?;
        let vault = PathBuf::from(running.device["vaultDir"].as_str().unwrap_or_default());
        let item = in_vault(&vault, &path)?;
        let mut open = std::process::Command::new("/usr/bin/open");
        if !path.is_empty() {
            open.arg("-R");
        }
        let status = open.arg(item).status().map_err(|e| e.to_string())?;
        if status.success() { Ok(()) } else { Err("Finder didn't open it.".into()) }
    }

    /// Makes Divergent the active app (Quick Ask from its global shortcut, while another app has the keyboard).
    pub fn bring_to_front() {
        login::bring_to_front();
    }

    /// The local shell's state for Settings: `{ enabled, user, uid, revision }`.
    pub fn shell_status() -> JsonValue {
        host::shell::status()
    }

    /// Set Up Local Shell: checks the dedicated account (not this one, not a system or admin account) and saves it,
    /// off. Resolves `{ user, uid, appUid }` for the command Settings shows.
    pub fn shell_setup(user: String) -> Result<JsonValue, String> {
        host::shell::setup(&user)
    }

    /// Verify and Enable, after device authentication: the helper must answer as the dedicated account.
    pub async fn shell_enable() -> Result<JsonValue, String> {
        if !Self::authenticate(reason::reason("shellOn", &[])).await {
            return Err("Authentication was cancelled".into());
        }
        let (sender, receiver) = tokio::sync::oneshot::channel();
        host::runtime().spawn_blocking(move || {
            let _ = sender.send(host::shell::enable());
        });
        let result = receiver.await.map_err(|e| e.to_string())??;
        keys_changed_like("shell-changed");
        Ok(result)
    }

    /// Disable Local Shell: blocks the next requests at once.
    pub fn shell_disable() -> Result<(), String> {
        host::shell::disable()?;
        keys_changed_like("shell-changed");
        Ok(())
    }

    /// This device's relay for Settings → Devices: `{ address, token }` (whether a token is saved, never the token).
    pub fn relay_status() -> JsonValue {
        kit::relay::status()
    }

    /// Saves the relay's address, after device authentication. An empty address removes the relay and its token.
    pub async fn relay_set_address(address: String) -> Result<JsonValue, String> {
        let checked = if address.trim().is_empty() { None } else { Some(kit::relay::check_address(&address)?) };
        let reason = if checked.is_some() { reason::reason("useRelay", &[]) } else { reason::reason("removeRelay", &[]) };
        let (sender, receiver) = tokio::sync::oneshot::channel();
        host::runtime().spawn(async move {
            let _ = sender.send(auth::authenticate_recent(reason, std::time::Duration::from_secs(60)).await);
        });
        if !receiver.await.unwrap_or(false) {
            return Err("Authentication was cancelled".into());
        }
        kit::relay::set_address(checked.as_deref())?;
        if checked.is_none() {
            secrets::private_delete(kit::relay::TOKEN)?;
        }
        relay_changed();
        Ok(kit::relay::status())
    }

    /// Create Link, after device authentication: seals the kit the UI built (`kit`, JSON without keys) with the keys
    /// typed for it, and puts it on the relay for `days` (1, 3 or 7). Resolves `{ id, link, appLink, pin, expiresAt,
    /// name }`, which the sheet shows once.
    pub async fn kit_create(kit: String, days: u32) -> Result<JsonValue, String> {
        let client = kit::relay::Client::configured()?;
        let address = kit::relay::address().unwrap_or_default();
        if !Self::authenticate(reason::reason("createKit", &[])).await {
            return Err("Authentication was cancelled".into());
        }
        let (sender, receiver) = tokio::sync::oneshot::channel();
        host::runtime().spawn(async move {
            let _ = sender.send(kit::create(&client, &address, &kit, days).await);
        });
        receiver.await.map_err(|e| e.to_string())?
    }

    /// Setup Kits: the kits this device made that are still on the relay, `[{ id, name, expiresAt, state, claimedAt }]`.
    /// One that expired or was revoked drops off the list.
    pub async fn kits_made() -> Result<JsonValue, String> {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        host::runtime().spawn(async move {
            let token = secrets::private_get(kit::relay::TOKEN);
            let mut kept = Vec::new();
            let mut shown = Vec::new();
            for made in kit::relay::made() {
                let relay = made["relay"].as_str().unwrap_or_default().to_owned();
                let id = made["id"].as_str().unwrap_or_default().to_owned();
                let client = kit::relay::Client::for_relay(&relay, token.clone());
                match client.status(&id).await {
                    Ok(None) => continue,
                    Ok(Some(state)) => {
                        let mut row = made.clone();
                        row["state"] = state["state"].clone();
                        row["claimedAt"] = state.get("claimedAt").cloned().unwrap_or(JsonValue::Null);
                        shown.push(row);
                    }
                    // The relay can't be reached: the kit still shows, its state unknown.
                    Err(_) => {
                        let mut row = made.clone();
                        row["state"] = "unknown".into();
                        shown.push(row);
                    }
                }
                kept.push(made);
            }
            let _ = kit::relay::save_made(&kept);
            let _ = sender.send(JsonValue::Array(shown));
        });
        receiver.await.map_err(|e| e.to_string())
    }

    /// Revoke…: deletes a kit this device made from the relay.
    pub async fn kit_revoke(id: String) -> Result<(), String> {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        host::runtime().spawn(async move {
            let result = async {
                let mut list = kit::relay::made();
                let made = list.iter().find(|k| k["id"] == id.as_str()).cloned().ok_or("That kit is no longer on the relay.")?;
                let client = kit::relay::Client::for_relay(made["relay"].as_str().unwrap_or_default(), secrets::private_get(kit::relay::TOKEN));
                client.revoke(&id).await?;
                list.retain(|k| k["id"] != id.as_str());
                kit::relay::save_made(&list)
            }
            .await;
            let _ = sender.send(result);
        });
        receiver.await.map_err(|e| e.to_string())?
    }

    /// Use a Setup Link: fetches the kit `link` names from its relay, once, and keeps it here. Resolves
    /// `{ needsPin }`.
    pub async fn kit_claim(link: String) -> Result<JsonValue, String> {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        host::runtime().spawn(async move {
            let _ = sender.send(kit::claim(&link, None).await);
        });
        receiver.await.map_err(|e| e.to_string())?
    }

    /// Opens the claimed kit with its PIN (empty when it needs none). Resolves the preview, `{ kit, digest, keys }`:
    /// the kit with each key replaced by its provider's name. Nothing is written.
    pub async fn kit_open(pin: String) -> Result<JsonValue, String> {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        host::runtime().spawn_blocking(move || {
            let pin = zeroize::Zeroizing::new(pin);
            let _ = sender.send(kit::custody().open(Some(pin.as_str()).filter(|p| !p.is_empty())));
        });
        receiver.await.map_err(|e| e.to_string())?
    }

    /// Set Up Divergent, after device authentication: applies the previewed kit (`digest` from its preview). Rust
    /// writes the keys for providers that have none to the Keychain; the agent applies the rest in one commit.
    /// Resolves `{ written, skipped }`; the agent replies to `request_id` once the rest is applied.
    pub async fn kit_apply(digest: String, request_id: String) -> Result<JsonValue, String> {
        let running = RUNNING.get().ok_or("The agent is not running")?;
        if !Self::authenticate(reason::reason("applyKit", &[])).await {
            return Err("Authentication was cancelled".into());
        }
        let mut applied = kit::custody().apply(&digest, secrets::has, |provider, key| secrets::set(provider, key))?;
        if !request_id.is_empty() {
            applied.message["requestId"] = JsonValue::String(request_id);
        }
        running.host.client(applied.message.to_string());
        Ok(serde_json::json!({ "written": applied.written, "skipped": applied.skipped }))
    }

    /// Settings → Devices: on a Mac hub, `{ role: "hub", name, tunnel, error, paired: [{ id, name, platform,
    /// pairedAt, connected }] }`; elsewhere `{ role: "device" }` (this device's own hub comes with the client).
    pub fn devices_status() -> JsonValue {
        #[cfg(all(tailcat, target_os = "macos"))]
        if let Ok(service) = hub_service() {
            return service.status();
        }
        serde_json::json!({ "role": if cfg!(target_os = "macos") { "hub" } else { "device" }, "tunnel": "unavailable", "paired": [] })
    }

    /// Pair a Device, after device authentication: a one-off pairing server and its code, `{ link, qr, expiresIn }`.
    pub async fn pair_start() -> Result<JsonValue, String> {
        #[cfg(all(tailcat, target_os = "macos"))]
        {
            let service = hub_service()?;
            if !Self::authenticate(reason::reason("pairAny", &[])).await {
                return Err("Authentication was cancelled".into());
            }
            let (sender, receiver) = tokio::sync::oneshot::channel();
            std::thread::spawn(move || {
                let _ = sender.send(service.pair_start());
            });
            return receiver.await.map_err(|e| e.to_string())?;
        }
        #[allow(unreachable_code)]
        Err("Only a Mac can be a hub.".into())
    }

    /// The pairing sheet's state: `{ state: "waiting" | "confirm" | "paired" | "cancelled" | "expired" | "failed",
    /// name?, platform?, code?, error? }`.
    pub fn pair_status() -> JsonValue {
        #[cfg(all(tailcat, target_os = "macos"))]
        if let Ok(service) = hub_service() {
            return service.pair_status();
        }
        serde_json::json!({ "state": "none" })
    }

    /// Pair "<name>", after device authentication; anything else cancels.
    pub async fn pair_accept() -> Result<bool, String> {
        #[cfg(all(tailcat, target_os = "macos"))]
        {
            let service = hub_service()?;
            let name = service.pair_waiting_name().ok_or("No device is waiting to pair.")?;
            if !Self::authenticate(reason::reason("pair", &[("name", &name)])).await {
                return Ok(false);
            }
            service.pair_accept();
            return Ok(true);
        }
        #[allow(unreachable_code)]
        Err("Only a Mac can be a hub.".into())
    }

    /// Cancel, or the pairing sheet closed.
    pub fn pair_cancel() {
        #[cfg(all(tailcat, target_os = "macos"))]
        if let Ok(service) = hub_service() {
            service.pair_cancel();
        }
    }

    /// Unpair…, after device authentication: the device's tunnel and approval keys stop working at once.
    pub async fn devices_unpair(id: String) -> Result<bool, String> {
        #[cfg(all(tailcat, target_os = "macos"))]
        {
            let service = hub_service()?;
            if !Self::authenticate(reason::reason("unpairAny", &[])).await {
                return Err("Authentication was cancelled".into());
            }
            let (sender, receiver) = tokio::sync::oneshot::channel();
            std::thread::spawn(move || {
                let _ = sender.send(service.unpair(&id));
            });
            return receiver.await.map_err(|e| e.to_string())?;
        }
        #[allow(unreachable_code)]
        {
            let _ = id;
            Err("Only a Mac can be a hub.".into())
        }
    }

    /// This device's link to its Mac hub, for Settings → Devices and the bot menu: `{ paired, hubName?, hubId?, reach:
    /// "connecting" | "connected" | "unreachable" | "mismatch", message?, lastSeen?, joining }`.
    pub fn hub_link_status() -> JsonValue {
        #[cfg(all(tailcat, target_os = "ios"))]
        if let Some(link) = tunnel::link::get() {
            return link.status();
        }
        serde_json::json!({ "paired": false, "joining": null })
    }

    /// Connect to a Mac with a scanned or pasted pairing code; `hub_link_status().joining` follows it (the six digits
    /// to compare, then paired or failed).
    pub fn connect_start(code: String) -> Result<(), String> {
        #[cfg(all(tailcat, target_os = "ios"))]
        {
            return tunnel::link::get().ok_or("The agent is not running")?.join(&code);
        }
        #[allow(unreachable_code)]
        {
            let _ = code;
            Err("Only an iPhone or iPad connects to a Mac.".into())
        }
    }

    /// The Connect to a Mac sheet closed.
    pub fn connect_done() {
        #[cfg(all(tailcat, target_os = "ios"))]
        if let Some(link) = tunnel::link::get() {
            link.join_done();
        }
    }

    /// Opens the tunnel to the hub again (back in the foreground, or choosing a hub bot).
    pub fn hub_connect() {
        #[cfg(all(tailcat, target_os = "ios"))]
        if let Some(link) = tunnel::link::get() {
            link.connect();
        }
    }

    /// Sends one client message to the hub. A claimed authentication is dropped: use `hub_confirm`.
    pub fn hub_send(message: String) -> Result<(), String> {
        let value: JsonValue = serde_json::from_str(&message).map_err(|e| e.to_string())?;
        #[cfg(all(tailcat, target_os = "ios"))]
        {
            return tunnel::link::get().ok_or("The agent is not running")?.send(value);
        }
        #[allow(unreachable_code)]
        {
            let _ = value;
            Err("This device isn't paired with a Mac.".into())
        }
    }

    /// Allow on a hub bot's approval: the approval key signs it once the owner authenticated. Resolves whether it was
    /// sent; cancelling leaves the request pending.
    pub async fn hub_confirm(message: String, reason: String) -> Result<bool, String> {
        let value: JsonValue = serde_json::from_str(&message).map_err(|e| e.to_string())?;
        #[cfg(all(tailcat, target_os = "ios"))]
        {
            let link = tunnel::link::get().ok_or("The agent is not running")?;
            let (sender, receiver) = tokio::sync::oneshot::channel();
            std::thread::spawn(move || {
                let _ = sender.send(link.send_signed(value, &reason));
            });
            return receiver.await.map_err(|e| e.to_string())?;
        }
        #[allow(unreachable_code)]
        {
            let _ = (value, reason);
            Err("This device isn't paired with a Mac.".into())
        }
    }

    /// Unpair from <Mac name>…, after device authentication: forgets the hub, and tells the Mac: now
    /// when it is connected, else once it can be reached. Resolves `{ told }`: whether the Mac was told now.
    pub async fn hub_unpair() -> Result<JsonValue, String> {
        #[cfg(all(tailcat, target_os = "ios"))]
        {
            let link = tunnel::link::get().ok_or("The agent is not running")?;
            if !Self::authenticate(reason::reason("unpairMac", &[])).await {
                return Err("Authentication was cancelled".into());
            }
            let (sender, receiver) = tokio::sync::oneshot::channel();
            std::thread::spawn(move || {
                let _ = sender.send(link.unpair());
            });
            let told = receiver.await.map_err(|e| e.to_string())??;
            return Ok(serde_json::json!({ "told": told }));
        }
        #[allow(unreachable_code)]
        Err("This device isn't paired with a Mac.".into())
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
            }
        }
        #[cfg(not(tailcat))]
        {}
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

    /// A QR code of `text` (a setup link's `divergent://kit` address) as a PNG `data:` URI for an `Image`.
    pub fn kit_qr(text: String) -> Result<String, String> {
        kit::qr::data_uri(&text)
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

    /// Drops the claimed kit (the preview closed without applying).
    pub fn kit_discard() {
        kit::custody().discard();
    }

    /// The providers that have a key typed for the setup kit being made (never the keys).
    pub fn kit_drafted_keys() -> Vec<String> {
        kit::custody().drafted()
    }

    /// Drops a key typed for the kit being made (`provider`), or all of them (an empty string: the sheet closed).
    pub fn kit_forget_draft(provider: String) {
        kit::custody().forget_draft(Some(provider.as_str()).filter(|p| !p.is_empty()));
    }

    /// Which services have a key on this device: `{ openai: true, … }`.
    /// The UI asks with every state, on its own thread, so this is what was true a moment ago.
    pub fn keys() -> JsonValue {
        let mut map = serde_json::Map::new();
        for service in secrets::SERVICES {
            map.insert((*service).to_owned(), JsonValue::Bool(secrets::has_recent(service)));
        }
        JsonValue::Object(map)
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
    use super::{dropped, in_vault, mac_vault};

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


    #[test]
    fn a_vault_in_documents_stays_until_its_folder_moves() {
        let dir = std::env::temp_dir().join(format!("divergent-vault-{}", std::process::id()));
        let (data, home) = (dir.join("data"), dir.join("home"));
        std::fs::create_dir_all(&data).unwrap();
        let (own, earlier) = (data.join("Divergent Vault"), home.join("Documents/Divergent Vault"));
        assert_eq!(mac_vault(&data, &home), own);
        std::fs::create_dir_all(&earlier).unwrap();
        assert_eq!(mac_vault(&data, &home), earlier);
        std::fs::rename(&earlier, &own).unwrap();
        assert_eq!(mac_vault(&data, &home), own);
        std::fs::create_dir_all(&earlier).unwrap();
        assert_eq!(mac_vault(&data, &home), own);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn finder_shows_only_what_is_in_the_vault() {
        let dir = std::env::temp_dir().join(format!("divergent-finder-{}", std::process::id()));
        let vault = dir.join("vault");
        std::fs::create_dir_all(vault.join("Jarvis")).unwrap();
        std::fs::write(vault.join("Jarvis/Trip.md"), "").unwrap();
        std::fs::write(dir.join("secret"), "").unwrap();
        std::os::unix::fs::symlink(dir.join("secret"), vault.join("link")).unwrap();
        let real = vault.canonicalize().unwrap();
        assert_eq!(in_vault(&vault, "").unwrap(), real);
        assert_eq!(in_vault(&vault, "Jarvis/Trip.md").unwrap(), real.join("Jarvis/Trip.md"));
        for path in ["../secret", "/etc/hosts", "link", "Jarvis/Gone.md"] {
            assert!(in_vault(&vault, path).is_err(), "{path}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
