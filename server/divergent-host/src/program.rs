//! Local MCP programs on the Mac (docs/architecture/capabilities.md "MCP servers"): stdio servers you approve in
//! Settings → MCP Servers. The approval list lives in the tenant's folder, written only by the app after device
//! authentication ([`approve`]); the agent can start an approved program by its server ID and remove an approval,
//! never add one or choose what runs. A program runs with the Mac account's permissions, with a small environment
//! and the key references you set (`NAME=pi-host-key:service`) resolved here.
//!
//! Bindings: `programOpen(handle, id)`, `programWrite(handle, bytes)`, `programCloseStdin(handle)`,
//! `programKill(handle)`, `programForget(id)`. Events go to `__piHost.programEvent(handle, type, payload)`:
//! `stdout` and `stderr` with bytes, `exit` with the exit code (or null), `error` with a message.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, mpsc};

use rquickjs::{Ctx, Function, Object, TypedArray};
use serde_json::Value as JsonValue;

use super::{Job, call_js, throw};

static DIR: OnceLock<PathBuf> = OnceLock::new();
static LOCK: Mutex<()> = Mutex::new(());

pub fn set_dir(dir: PathBuf) {
    let _ = DIR.set(dir);
}

fn file() -> Option<PathBuf> {
    Some(DIR.get()?.join("approved-programs.json"))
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

/// A program as approved: its absolute path, literal arguments and key references.
#[derive(Clone)]
struct Program {
    command: PathBuf,
    args: Vec<String>,
    env: Vec<(String, String)>,
}

fn parse(spec: &JsonValue) -> Result<Program, String> {
    let command = spec.get("command").and_then(|v| v.as_str()).unwrap_or_default();
    let command = PathBuf::from(command);
    if !command.is_absolute() {
        return Err("Enter the absolute path to the program, starting with /.".into());
    }
    let args = spec
        .get("args")
        .and_then(|v| v.as_array())
        .map(|list| list.iter().map(|a| a.as_str().unwrap_or_default().to_owned()).collect())
        .unwrap_or_default();
    let mut env = Vec::new();
    if let Some(map) = spec.get("env").and_then(|v| v.as_object()) {
        for (name, value) in map {
            let reference = value.as_str().unwrap_or_default();
            let service = reference.strip_prefix(crate::secrets::PLACEHOLDER).unwrap_or_default();
            if !name.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_') || !crate::secrets::SERVICES.contains(&service) {
                return Err(format!("Set {name} to a key reference, such as pi-host-key:amap."));
            }
            env.push((name.clone(), service.to_owned()));
        }
    }
    Ok(Program { command, args, env })
}

/// Approves `spec` (`{ command, args, env }`) for server `id`. Called by the app after device authentication.
pub fn approve(id: &str, spec: &JsonValue) -> Result<(), String> {
    if !(6..=16).contains(&id.len()) || !id.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit()) {
        return Err("That server ID can't be used.".into());
    }
    let program = parse(spec)?;
    let meta = std::fs::metadata(&program.command).map_err(|_| format!("There's no program at {}.", program.command.display()))?;
    if !meta.is_file() {
        return Err(format!("{} isn't a program.", program.command.display()));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o111 == 0 {
            return Err(format!("{} isn't executable.", program.command.display()));
        }
    }
    let _guard = LOCK.lock().unwrap();
    let mut map = load();
    map.insert(id.to_owned(), spec.clone());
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

fn approved(id: &str) -> Result<Program, String> {
    let _guard = LOCK.lock().unwrap();
    let spec = load().get(id).cloned().ok_or("This program isn't approved on this Mac. Open it in Settings → MCP Servers and save it again.")?;
    parse(&spec)
}

#[cfg(target_os = "macos")]
mod imp {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::sync::mpsc::UnboundedSender;

    struct Running {
        stdin: Option<UnboundedSender<Vec<u8>>>,
        pid: Option<u32>,
    }

    thread_local! {
        static RUNNING: RefCell<HashMap<u32, Running>> = RefCell::new(HashMap::new());
    }

    fn event(sender: &mpsc::Sender<Job>, handle: u32, kind: &'static str, payload: Payload) {
        let _ = sender.send(Box::new(move |ctx| match payload {
            Payload::Bytes(bytes) => {
                if let Ok(array) = TypedArray::<u8>::new(ctx.clone(), bytes) {
                    call_js(&ctx, "__piHost", "programEvent", (handle, kind, array));
                }
            }
            Payload::Code(code) => {
                RUNNING.with(|running| running.borrow_mut().remove(&handle));
                call_js(&ctx, "__piHost", "programEvent", (handle, kind, code));
            }
            Payload::Text(text) => {
                RUNNING.with(|running| running.borrow_mut().remove(&handle));
                call_js(&ctx, "__piHost", "programEvent", (handle, kind, text));
            }
        }));
    }

    enum Payload {
        Bytes(Vec<u8>),
        Code(Option<i32>),
        Text(String),
    }

    pub fn open(sender: mpsc::Sender<Job>, handle: u32, id: &str) -> Result<(), String> {
        let program = approved(id)?;
        let mut command = tokio::process::Command::new(&program.command);
        command.args(&program.args).env_clear();
        for name in ["HOME", "USER", "LOGNAME", "LANG", "TMPDIR", "SHELL"] {
            if let Some(value) = std::env::var_os(name) {
                command.env(name, value);
            }
        }
        command.env("PATH", "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin");
        for (name, service) in &program.env {
            let key = crate::secrets::get(service).ok_or_else(|| format!("No {service} key on this Mac for {name}."))?;
            command.env(name, key);
        }
        if let Some(dir) = program.command.parent().filter(|d| Path::new(d).is_dir()) {
            command.current_dir(dir);
        }
        command
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .process_group(0)
            .kill_on_drop(true);
        let _enter = super::super::runtime().enter();
        let mut child = command.spawn().map_err(|e| format!("{} didn't start: {e}", program.command.display()))?;
        let pid = child.id();
        let mut stdin = child.stdin.take();
        let mut stdout = child.stdout.take();
        let mut stderr = child.stderr.take();
        let (writes, mut queue) = tokio::sync::mpsc::unbounded_channel::<Vec<u8>>();
        super::super::runtime().spawn(async move {
            while let Some(bytes) = queue.recv().await {
                let Some(pipe) = stdin.as_mut() else { break };
                if pipe.write_all(&bytes).await.is_err() || pipe.flush().await.is_err() {
                    break;
                }
            }
            drop(stdin.take());
        });
        {
            let sender = sender.clone();
            super::super::runtime().spawn(async move {
                let Some(mut pipe) = stdout.take() else { return };
                let mut buffer = vec![0u8; 16 * 1024];
                while let Ok(n) = pipe.read(&mut buffer).await {
                    if n == 0 {
                        break;
                    }
                    event(&sender, handle, "stdout", Payload::Bytes(buffer[..n].to_vec()));
                }
            });
        }
        {
            let sender = sender.clone();
            super::super::runtime().spawn(async move {
                let Some(mut pipe) = stderr.take() else { return };
                let mut buffer = vec![0u8; 8 * 1024];
                while let Ok(n) = pipe.read(&mut buffer).await {
                    if n == 0 {
                        break;
                    }
                    event(&sender, handle, "stderr", Payload::Bytes(buffer[..n].to_vec()));
                }
            });
        }
        super::super::runtime().spawn(async move {
            match child.wait().await {
                Ok(status) => event(&sender, handle, "exit", Payload::Code(status.code())),
                Err(error) => event(&sender, handle, "error", Payload::Text(error.to_string())),
            }
        });
        RUNNING.with(|running| running.borrow_mut().insert(handle, Running { stdin: Some(writes), pid }));
        Ok(())
    }

    pub fn write(handle: u32, bytes: Vec<u8>) {
        RUNNING.with(|running| {
            if let Some(stdin) = running.borrow().get(&handle).and_then(|r| r.stdin.as_ref()) {
                let _ = stdin.send(bytes);
            }
        });
    }

    pub fn close_stdin(handle: u32) {
        RUNNING.with(|running| {
            if let Some(r) = running.borrow_mut().get_mut(&handle) {
                r.stdin = None;
            }
        });
    }

    /// Ends the program and everything it started (its process group).
    pub fn kill(handle: u32) {
        RUNNING.with(|running| {
            if let Some(pid) = running.borrow().get(&handle).and_then(|r| r.pid) {
                // SAFETY: signals the process group the program leads; it was started with its own group.
                unsafe {
                    libc::killpg(pid as libc::pid_t, libc::SIGTERM);
                }
                super::super::runtime().spawn(async move {
                    tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                    // SAFETY: as above; a group that already ended makes this a no-op error.
                    unsafe {
                        libc::killpg(pid as libc::pid_t, libc::SIGKILL);
                    }
                });
            }
        });
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use super::*;
    pub fn open(_sender: mpsc::Sender<Job>, _handle: u32, _id: &str) -> Result<(), String> {
        Err("Local programs run only on the Mac.".into())
    }
    pub fn write(_handle: u32, _bytes: Vec<u8>) {}
    pub fn close_stdin(_handle: u32) {}
    pub fn kill(_handle: u32) {}
}

pub fn install<'js>(ctx: &Ctx<'js>, native: &Object<'js>, sender: mpsc::Sender<Job>) -> rquickjs::Result<()> {
    native.set(
        "programOpen",
        Function::new(ctx.clone(), move |ctx: Ctx<'js>, handle: u32, id: String| -> rquickjs::Result<()> {
            imp::open(sender.clone(), handle, &id).map_err(|e| throw(&ctx, e))
        })?,
    )?;
    native.set(
        "programWrite",
        Function::new(ctx.clone(), |handle: u32, bytes: TypedArray<'js, u8>| imp::write(handle, super::bytes_of(&bytes)))?,
    )?;
    native.set("programCloseStdin", Function::new(ctx.clone(), imp::close_stdin)?)?;
    native.set("programKill", Function::new(ctx.clone(), imp::kill)?)?;
    native.set(
        "programForget",
        Function::new(ctx.clone(), |ctx: Ctx<'js>, id: String| -> rquickjs::Result<()> { forget(&id).map_err(|e| throw(&ctx, e)) })?,
    )?;
    Ok(())
}
