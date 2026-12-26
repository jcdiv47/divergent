//! The local shell on the Mac (docs/architecture/capabilities.md "Local shell", trust.md "Shell and hosts"): a helper,
//! `divergent-shell`, runs in a dedicated standard macOS account and serves requests over a Unix socket. The app keeps
//! only the account's short name and user ID and a random permission revision, in the tenant folder outside the
//! assistant's store. It refuses the app's own account, system accounts and members of the admin group; on each request
//! it resolves the short name again, checks the saved user ID, and checks that the helper at the socket runs as it.
//!
//! Bindings for the agent: `shellStatus()` (`{ enabled, user, revision }` as JSON) and `shellRequest(handle, json)`,
//! answered through `__piHost.shellResult(handle, json)`. Setting up and enabling happen in the app (`setup`,
//! `enable`, `disable`).

use std::path::PathBuf;
use std::sync::{Mutex, OnceLock, mpsc};

use rquickjs::{Ctx, Function, Object};
use serde_json::{Value as JsonValue, json};

use super::{Job, call_js};

static DIR: OnceLock<PathBuf> = OnceLock::new();
static LOCK: Mutex<()> = Mutex::new(());

/// Where helpers listen: `<dir>/<short name>.sock`.
pub const SOCKET_DIR: &str = "/Users/Shared/divergent-shell";

pub fn set_dir(dir: PathBuf) {
    let _ = DIR.set(dir);
}

fn file() -> Option<PathBuf> {
    Some(DIR.get()?.join("local-shell.json"))
}

pub fn load() -> JsonValue {
    file().and_then(|p| std::fs::read_to_string(p).ok()).and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(JsonValue::Null)
}

fn store(value: &JsonValue) -> Result<(), String> {
    let path = file().ok_or("The agent is not running")?;
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, value.to_string()).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &path).map_err(|e| e.to_string())
}

/// What the agent and Settings may know: the account, whether it is on, and the revision approvals are bound to.
pub fn status() -> JsonValue {
    let saved = load();
    json!({
        "enabled": saved.get("enabled").and_then(|v| v.as_bool()).unwrap_or(false),
        "user": saved.get("user").cloned().unwrap_or(JsonValue::Null),
        "uid": saved.get("uid").cloned().unwrap_or(JsonValue::Null),
        "revision": saved.get("revision").cloned().unwrap_or(JsonValue::Null),
    })
}

#[cfg(target_os = "macos")]
mod imp {
    use super::*;
    use std::ffi::{CStr, CString};
    use std::io::{BufRead, BufReader, Write};
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    const ADMIN_GID: libc::gid_t = 80;

    fn same_user_allowed() -> bool {
        cfg!(debug_assertions) && std::env::var_os("DIVERGENT_DEV_SHELL_SAME_USER").is_some()
    }

    /// The account's user ID and primary group, when it exists.
    fn lookup(user: &str) -> Option<(u32, u32)> {
        let name = CString::new(user).ok()?;
        // SAFETY: getpwnam returns static storage, read at once.
        unsafe {
            let pw = libc::getpwnam(name.as_ptr());
            (!pw.is_null()).then(|| ((*pw).pw_uid, (*pw).pw_gid))
        }
    }

    fn is_admin(user: &str, gid: u32) -> bool {
        let Ok(name) = CString::new(user) else { return true };
        let mut groups = vec![0 as libc::c_int; 64];
        let mut count = groups.len() as libc::c_int;
        // SAFETY: getgrouplist fills at most `count` entries and reports how many.
        let ok = unsafe { libc::getgrouplist(name.as_ptr(), gid as libc::c_int, groups.as_mut_ptr(), &mut count) } >= 0;
        if !ok {
            return true;
        }
        groups.truncate(count.max(0) as usize);
        groups.iter().any(|g| *g as libc::gid_t == ADMIN_GID)
    }

    /// Checks the account: it exists, isn't the app's own, isn't a system account, isn't an administrator.
    pub fn check_account(user: &str) -> Result<u32, String> {
        let valid = !user.is_empty() && user.len() <= 64 && !user.starts_with('_') && user.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'));
        if !valid {
            return Err("Enter the dedicated account's short name, as in its home folder's name.".into());
        }
        let (uid, gid) = lookup(user).ok_or_else(|| format!("This Mac has no account named {user}."))?;
        // SAFETY: getuid has no preconditions.
        let me = unsafe { libc::getuid() };
        if uid == me && !same_user_allowed() {
            return Err("That's your own account. Use a separate standard account reserved for this.".into());
        }
        if uid < 501 {
            return Err("That's a system account. Use a separate standard account.".into());
        }
        if uid != me && is_admin(user, gid) {
            return Err("That account is an administrator. Use a standard account without admin rights.".into());
        }
        Ok(uid)
    }

    fn peer_uid(stream: &UnixStream) -> Option<u32> {
        let mut uid: libc::uid_t = 0;
        let mut gid: libc::gid_t = 0;
        // SAFETY: getpeereid writes the two out parameters for a connected local socket.
        (unsafe { libc::getpeereid(stream.as_raw_fd(), &mut uid, &mut gid) } == 0).then_some(uid)
    }

    /// Sends one request to the helper of `user`, which must run as `uid`.
    pub fn exchange(user: &str, uid: u32, request: &JsonValue, timeout: Duration) -> Result<JsonValue, String> {
        if lookup(user).map(|(u, _)| u) != Some(uid) {
            return Err(format!("The account {user} changed since the local shell was set up. Set it up again in Settings → This Mac's Tools."));
        }
        let path = format!("{SOCKET_DIR}/{user}.sock");
        let mut stream = UnixStream::connect(&path).map_err(|_| format!("The local shell helper isn't running in the {user} account. Start divergent-shell there, as Settings shows."))?;
        if peer_uid(&stream) != Some(uid) {
            return Err("Something other than the dedicated account's helper answered at the local shell's socket, so nothing was sent.".into());
        }
        stream.set_read_timeout(Some(timeout)).map_err(|e| e.to_string())?;
        writeln!(stream, "{request}").map_err(|e| format!("The helper stopped listening: {e}"))?;
        let mut line = String::new();
        BufReader::new(stream).read_line(&mut line).map_err(|_| "The helper didn't answer in time.".to_owned())?;
        if line.is_empty() {
            return Err("The helper refused the connection. Start it with the --app-uid Settings shows.".into());
        }
        serde_json::from_str(&line).map_err(|_| "The helper's answer wasn't JSON.".to_owned())
    }

    pub fn me() -> (u32, String) {
        // SAFETY: getuid/getpwuid; static storage read at once.
        unsafe {
            let uid = libc::getuid();
            let pw = libc::getpwuid(uid);
            let name = if pw.is_null() { String::new() } else { CStr::from_ptr((*pw).pw_name).to_string_lossy().into_owned() };
            (uid, name)
        }
    }
}

/// Settings' first step: checks the account and saves it, off. Returns `{ user, uid, appUid }`.
#[cfg(target_os = "macos")]
pub fn setup(user: &str) -> Result<JsonValue, String> {
    let uid = imp::check_account(user.trim())?;
    let _guard = LOCK.lock().unwrap();
    store(&json!({ "user": user.trim(), "uid": uid, "enabled": false }))?;
    Ok(json!({ "user": user.trim(), "uid": uid, "appUid": imp::me().0 }))
}

/// Verify and Enable (after device authentication): asks the helper who it is, then turns the shell on with a new
/// permission revision, which invalidates every earlier approval.
#[cfg(target_os = "macos")]
pub fn enable() -> Result<JsonValue, String> {
    let saved = load();
    let user = saved.get("user").and_then(|v| v.as_str()).ok_or("Set up the local shell first.")?.to_owned();
    let uid = saved.get("uid").and_then(|v| v.as_u64()).ok_or("Set up the local shell first.")? as u32;
    imp::check_account(&user)?;
    let hello = imp::exchange(&user, uid, &json!({ "op": "hello" }), std::time::Duration::from_secs(5))?;
    if hello.get("uid").and_then(|v| v.as_u64()) != Some(uid as u64) {
        return Err("The helper reported another account.".into());
    }
    let mut bytes = [0u8; 12];
    getrandom::fill(&mut bytes).map_err(|e| e.to_string())?;
    let revision: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    let _guard = LOCK.lock().unwrap();
    store(&json!({ "user": user, "uid": uid, "enabled": true, "revision": revision }))?;
    Ok(json!({ "user": user, "workspace": hello.get("workspace").cloned().unwrap_or(JsonValue::Null) }))
}

/// Disable Local Shell: blocks the app's next requests at once (a command already sent may continue).
pub fn disable() -> Result<(), String> {
    let _guard = LOCK.lock().unwrap();
    let mut saved = load();
    if let Some(object) = saved.as_object_mut() {
        object.insert("enabled".into(), JsonValue::Bool(false));
        object.remove("revision");
        store(&saved)?;
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
pub fn setup(_user: &str) -> Result<JsonValue, String> {
    Err("The local shell runs only on the Mac.".into())
}

#[cfg(not(target_os = "macos"))]
pub fn enable() -> Result<JsonValue, String> {
    Err("The local shell runs only on the Mac.".into())
}

fn request(json_text: String) -> JsonValue {
    #[cfg(target_os = "macos")]
    {
        let saved = load();
        if saved.get("enabled").and_then(|v| v.as_bool()) != Some(true) {
            return json!({ "error": "The local shell is off. The user can set it up in Settings → This Mac's Tools." });
        }
        let user = saved.get("user").and_then(|v| v.as_str()).unwrap_or_default().to_owned();
        let uid = saved.get("uid").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let Ok(request) = serde_json::from_str::<JsonValue>(&json_text) else { return json!({ "error": "Bad request" }) };
        if request.get("op").and_then(|v| v.as_str()) == Some("hello") {
            return json!({ "error": "Bad request" });
        }
        match imp::exchange(&user, uid, &request, std::time::Duration::from_secs(75)) {
            Ok(reply) => reply,
            Err(error) => json!({ "error": error }),
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = json_text;
        json!({ "error": "The local shell runs only on the Mac." })
    }
}

pub fn install<'js>(ctx: &Ctx<'js>, native: &Object<'js>, sender: mpsc::Sender<Job>) -> rquickjs::Result<()> {
    native.set("shellStatus", Function::new(ctx.clone(), || status().to_string())?)?;
    native.set(
        "shellRequest",
        Function::new(ctx.clone(), move |handle: u32, json_text: String| {
            let sender = sender.clone();
            // The exchange blocks on the socket, so it runs on a blocking thread.
            super::runtime().spawn_blocking(move || {
                let reply = request(json_text).to_string();
                let _ = sender.send(Box::new(move |ctx| call_js(&ctx, "__piHost", "shellResult", (handle, reply))));
            });
        })?,
    )?;
    Ok(())
}
