//! SSH hosts on the Mac (docs/architecture/capabilities.md "SSH hosts"): the system `ssh`, with the login's own keys,
//! agent, configuration and known hosts. Hosts are approved in Settings after device authentication ([`approve`]);
//! the agent names a host by its ID and sends a script for `sh -s`, never the destination or ssh's options. Interactive
//! prompts, forwarding, local commands and host-key updates are off, and an unknown or changed host key is refused.
//!
//! Bindings: `sshRun(handle, id, script, timeoutMs)`, `sshForget(id)`. The outcome goes to
//! `__piHost.sshResult(handle, json)`: `{ code, stdout, stderr, timedOut }` (each stream's last 64 KiB), or
//! `{ error }`.

use std::path::PathBuf;
use std::sync::{Mutex, OnceLock, mpsc};
use std::time::Duration;

use rquickjs::{Ctx, Function, Object};
use serde_json::Value as JsonValue;

use super::{Job, call_js, throw};

static DIR: OnceLock<PathBuf> = OnceLock::new();
static LOCK: Mutex<()> = Mutex::new(());
const KEEP: usize = 64 * 1024;

pub fn set_dir(dir: PathBuf) {
    let _ = DIR.set(dir);
}

fn file() -> Option<PathBuf> {
    Some(DIR.get()?.join("approved-ssh-hosts.json"))
}

fn load() -> serde_json::Map<String, JsonValue> {
    file()
        .and_then(|path| std::fs::read_to_string(path).ok())
        .and_then(|text| serde_json::from_str::<JsonValue>(&text).ok())
        .and_then(|value| value.as_object().cloned())
        .unwrap_or_default()
}

fn store(map: &serde_json::Map<String, JsonValue>) -> Result<(), String> {
    let path = file().ok_or("The agent is not running")?;
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, JsonValue::Object(map.clone()).to_string()).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &path).map_err(|e| e.to_string())
}

/// A host as approved: the alias or address, and the optional user and port.
#[derive(Clone, Debug, PartialEq)]
pub struct Host {
    pub alias: String,
    pub user: Option<String>,
    pub port: Option<u16>,
}

/// Checks a host's fields: nothing ssh could read as an option, a command or a second destination.
pub fn parse(spec: &JsonValue) -> Result<Host, String> {
    let alias = spec.get("alias").and_then(|v| v.as_str()).unwrap_or_default().trim().to_owned();
    let alias_ok = !alias.is_empty()
        && alias.len() <= 253
        && !alias.starts_with('-')
        && alias.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | ':' | '%'));
    if !alias_ok {
        return Err("Enter a host alias or address: letters, digits, dots, dashes and colons only.".into());
    }
    let user = match spec.get("user").and_then(|v| v.as_str()).map(str::trim).filter(|u| !u.is_empty()) {
        Some(user) if !user.starts_with('-') && user.len() <= 64 && user.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_')) => Some(user.to_owned()),
        Some(_) => return Err("Enter a user name: letters, digits, dots, dashes and underscores only.".into()),
        None => None,
    };
    let port = match spec.get("port") {
        None | Some(JsonValue::Null) => None,
        Some(value) => {
            let n = value.as_u64().or_else(|| value.as_str().and_then(|s| s.trim().parse().ok())).filter(|n| (1..=65535).contains(n));
            Some(n.ok_or("Enter a port from 1 to 65535.")? as u16)
        }
    };
    Ok(Host { alias, user, port })
}

fn check_id(id: &str) -> Result<(), String> {
    if (6..=16).contains(&id.len()) && id.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit()) {
        Ok(())
    } else {
        Err("That host ID can't be used.".into())
    }
}

/// Approves `spec` (`{ alias, user?, port? }`) for host `id`. Called by the app after device authentication.
pub fn approve(id: &str, spec: &JsonValue) -> Result<(), String> {
    check_id(id)?;
    let host = parse(spec)?;
    let _guard = LOCK.lock().unwrap();
    let mut map = load();
    map.insert(id.to_owned(), serde_json::json!({ "alias": host.alias, "user": host.user, "port": host.port }));
    store(&map)
}

pub fn forget(id: &str) -> Result<(), String> {
    let _guard = LOCK.lock().unwrap();
    let mut map = load();
    if map.remove(id).is_some() {
        store(&map)?;
    }
    Ok(())
}

fn approved(id: &str) -> Result<Host, String> {
    let _guard = LOCK.lock().unwrap();
    let spec = load().get(id).cloned().ok_or("This host isn't approved on this Mac. Open it in Settings → SSH Hosts and save it again.")?;
    parse(&spec)
}

/// The fixed arguments: no prompts, no forwarding, no local commands, known host keys only.
pub fn arguments(host: &Host) -> Vec<String> {
    let mut args: Vec<String> = vec!["-T".into()];
    for option in [
        "BatchMode=yes",
        "StrictHostKeyChecking=yes",
        "UpdateHostKeys=no",
        "ClearAllForwardings=yes",
        "ForwardAgent=no",
        "ForwardX11=no",
        "PermitLocalCommand=no",
        "RequestTTY=no",
        "ConnectTimeout=15",
        "ServerAliveInterval=15",
        "ServerAliveCountMax=3",
    ] {
        args.push("-o".into());
        args.push(option.into());
    }
    // Development runs can use their own configuration and known hosts instead of the login's.
    if cfg!(debug_assertions) {
        if let Some(config) = std::env::var_os("DIVERGENT_DEV_SSH_CONFIG") {
            args.push("-F".into());
            args.push(config.to_string_lossy().into_owned());
        }
    }
    if let Some(user) = &host.user {
        args.push("-l".into());
        args.push(user.clone());
    }
    if let Some(port) = host.port {
        args.push("-p".into());
        args.push(port.to_string());
    }
    args.push("--".into());
    args.push(host.alias.clone());
    args.push("sh -s".into());
    args
}

fn tail(bytes: &[u8]) -> String {
    let start = bytes.len().saturating_sub(KEEP);
    String::from_utf8_lossy(&bytes[start..]).into_owned()
}

#[cfg(target_os = "macos")]
fn run(sender: mpsc::Sender<Job>, handle: u32, id: String, script: String, timeout_ms: u64) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let reply = move |value: JsonValue| {
        let text = value.to_string();
        let _ = sender.send(Box::new(move |ctx| call_js(&ctx, "__piHost", "sshResult", (handle, text))));
    };
    super::runtime().spawn(async move {
        let host = match approved(&id) {
            Ok(host) => host,
            Err(error) => return reply(serde_json::json!({ "error": error })),
        };
        let mut command = tokio::process::Command::new("/usr/bin/ssh");
        command
            .args(arguments(&host))
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        let mut child = match command.spawn() {
            Ok(child) => child,
            Err(error) => return reply(serde_json::json!({ "error": format!("ssh didn't start: {error}") })),
        };
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(script.as_bytes()).await;
            drop(stdin);
        }
        let mut stdout = child.stdout.take();
        let mut stderr = child.stderr.take();
        let out = async {
            let mut buffer = Vec::new();
            if let Some(pipe) = stdout.as_mut() {
                let _ = pipe.read_to_end(&mut buffer).await;
            }
            buffer
        };
        let err = async {
            let mut buffer = Vec::new();
            if let Some(pipe) = stderr.as_mut() {
                let _ = pipe.read_to_end(&mut buffer).await;
            }
            buffer
        };
        let waited = tokio::time::timeout(Duration::from_millis(timeout_ms.max(1000)), async {
            let (out, err, status) = tokio::join!(out, err, child.wait());
            (out, err, status)
        })
        .await;
        match waited {
            Ok((out, err, status)) => reply(serde_json::json!({
                "code": status.ok().and_then(|s| s.code()),
                "stdout": tail(&out),
                "stderr": tail(&err),
                "timedOut": false,
            })),
            Err(_) => {
                let _ = child.start_kill();
                reply(serde_json::json!({ "code": null, "stdout": "", "stderr": "", "timedOut": true }))
            }
        }
    });
}

#[cfg(not(target_os = "macos"))]
fn run(sender: mpsc::Sender<Job>, handle: u32, _id: String, _script: String, _timeout_ms: u64) {
    let text = serde_json::json!({ "error": "SSH runs only on the Mac." }).to_string();
    let _ = sender.send(Box::new(move |ctx| call_js(&ctx, "__piHost", "sshResult", (handle, text))));
}

pub fn install<'js>(ctx: &Ctx<'js>, native: &Object<'js>, sender: mpsc::Sender<Job>) -> rquickjs::Result<()> {
    native.set(
        "sshRun",
        Function::new(ctx.clone(), move |handle: u32, id: String, script: String, timeout_ms: f64| {
            run(sender.clone(), handle, id, script, timeout_ms.max(0.0) as u64);
        })?,
    )?;
    native.set(
        "sshForget",
        Function::new(ctx.clone(), |ctx: Ctx<'js>, id: String| -> rquickjs::Result<()> { forget(&id).map_err(|e| throw(&ctx, e)) })?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_options_and_commands_in_fields() {
        assert!(parse(&serde_json::json!({ "alias": "-oProxyCommand=sh" })).is_err());
        assert!(parse(&serde_json::json!({ "alias": "nas; rm -rf ~" })).is_err());
        assert!(parse(&serde_json::json!({ "alias": "nas", "user": "-oX" })).is_err());
        assert!(parse(&serde_json::json!({ "alias": "nas", "port": 70000 })).is_err());
        let host = parse(&serde_json::json!({ "alias": "studio.local", "user": "sam", "port": "2222" })).unwrap();
        let args = arguments(&host);
        assert_eq!(&args[args.len() - 3..], &["--".to_owned(), "studio.local".to_owned(), "sh -s".to_owned()]);
        assert!(args.contains(&"BatchMode=yes".to_owned()) && args.contains(&"StrictHostKeyChecking=yes".to_owned()));
    }
}
