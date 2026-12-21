//! `divergent-shell`: the local shell helper (docs/architecture/capabilities.md "Local shell"). It runs in a dedicated
//! standard macOS account, never the user's own, and serves the Divergent app over a local Unix socket. It accepts a
//! connection only from the app's user ID (`--app-uid`), and the app checks that the helper runs as the account it was
//! set up with. Work happens in that account's `~/Divergent`: one Bash command at a time (60 s, 16 KiB of output),
//! reading and editing small UTF-8 files without following links, and detached Git worktrees.
//!
//! Protocol: one JSON request line per connection, one JSON reply line. `{ "op": "hello" }`,
//! `{ "op": "bash", "command" }`, `{ "op": "read", "path" }`, `{ "op": "edit", "path", "old", "new" }`,
//! `{ "op": "worktree", "repository" }`.

use std::ffi::{CStr, CString};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

const OUTPUT_LIMIT: usize = 16 * 1024;
const FILE_LIMIT: u64 = 16 * 1024;
const BASH_TIMEOUT: Duration = Duration::from_secs(60);
pub const SOCKET_DIR: &str = "/Users/Shared/divergent-shell";

struct Account {
    uid: u32,
    name: String,
    home: PathBuf,
}

fn me() -> Account {
    // SAFETY: getpwuid returns a pointer into static storage, read at once on this thread.
    unsafe {
        let uid = libc::getuid();
        let pw = libc::getpwuid(uid);
        if pw.is_null() {
            fail("This account has no user record.");
        }
        Account {
            uid,
            name: CStr::from_ptr((*pw).pw_name).to_string_lossy().into_owned(),
            home: PathBuf::from(CStr::from_ptr((*pw).pw_dir).to_string_lossy().into_owned()),
        }
    }
}

fn fail(message: &str) -> ! {
    eprintln!("divergent-shell: {message}");
    std::process::exit(1);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let app_uid: u32 = args
        .iter()
        .position(|a| a == "--app-uid")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| fail("Run it with --app-uid <id>, as Settings → This Mac's Tools → Local Shell shows."));
    let account = me();
    if account.uid == 0 {
        fail("Don't run this as root.");
    }
    let same_user_ok = cfg!(debug_assertions) && std::env::var_os("DIVERGENT_DEV_SHELL_SAME_USER").is_some();
    if account.uid == app_uid && !same_user_ok {
        fail("Run this in the dedicated account, not the one the Divergent app runs in.");
    }
    let workspace = account.home.join("Divergent");
    if let Err(error) = std::fs::create_dir_all(&workspace) {
        fail(&format!("Couldn't create {}: {error}", workspace.display()));
    }
    let _ = std::fs::set_permissions(&workspace, std::fs::Permissions::from_mode(0o700));
    let dir = Path::new(SOCKET_DIR);
    if !dir.exists() {
        if let Err(error) = std::fs::create_dir_all(dir) {
            fail(&format!("Couldn't create {SOCKET_DIR}: {error}"));
        }
        let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o1777));
    }
    let socket = dir.join(format!("{}.sock", account.name));
    let _ = std::fs::remove_file(&socket);
    let listener = UnixListener::bind(&socket).unwrap_or_else(|e| fail(&format!("Couldn't listen at {}: {e}", socket.display())));
    // Anyone may connect; only the app's user ID is answered.
    let _ = std::fs::set_permissions(&socket, std::fs::Permissions::from_mode(0o666));
    println!("Divergent's local shell is ready in {} for user ID {app_uid}.", workspace.display());
    println!("Leave this window open. Press Control-C to stop it.");
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let workspace = workspace.clone();
        let uid = account.uid;
        std::thread::spawn(move || serve(stream, app_uid, uid, &workspace));
    }
}

/// The effective user ID of the process at the other end of a local socket.
pub fn peer_uid(fd: RawFd) -> Option<u32> {
    let mut uid: libc::uid_t = 0;
    let mut gid: libc::gid_t = 0;
    // SAFETY: getpeereid writes the two out parameters for a connected local socket.
    (unsafe { libc::getpeereid(fd, &mut uid, &mut gid) } == 0).then_some(uid)
}

fn serve(mut stream: UnixStream, app_uid: u32, uid: u32, workspace: &Path) {
    if peer_uid(stream.as_raw_fd()) != Some(app_uid) {
        return;
    }
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let mut line = String::new();
    if BufReader::new(stream.try_clone().unwrap()).take(256 * 1024).read_line(&mut line).is_err() {
        return;
    }
    let reply = match serde_json::from_str::<Value>(&line) {
        Ok(request) => handle(&request, uid, workspace),
        Err(_) => json!({ "error": "That request isn't JSON." }),
    };
    let _ = writeln!(stream, "{reply}");
}

fn handle(request: &Value, uid: u32, workspace: &Path) -> Value {
    let field = |name: &str| request.get(name).and_then(|v| v.as_str()).unwrap_or_default().to_owned();
    match request.get("op").and_then(|v| v.as_str()) {
        Some("hello") => json!({ "ok": true, "uid": uid, "workspace": workspace.display().to_string(), "version": env!("CARGO_PKG_VERSION") }),
        Some("bash") => bash(&field("command"), workspace),
        Some("read") => read(&field("path"), uid, workspace).map(|text| json!({ "ok": true, "text": text })).unwrap_or_else(|e| json!({ "error": e })),
        Some("edit") => edit(&field("path"), &field("old"), &field("new"), uid, workspace).unwrap_or_else(|e| json!({ "error": e })),
        Some("worktree") => worktree(&field("repository"), workspace).unwrap_or_else(|e| json!({ "error": e })),
        _ => json!({ "error": "Unknown request." }),
    }
}

fn clean_env(command: &mut Command, workspace: &Path) {
    let home = workspace.parent().unwrap_or(workspace);
    command
        .env_clear()
        .env("HOME", home)
        .env("PATH", "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin")
        .env("LANG", "en_US.UTF-8")
        .env("TMPDIR", std::env::temp_dir());
    if let Ok(user) = std::env::var("USER") {
        command.env("USER", &user).env("LOGNAME", &user);
    }
}

/// One foreground Bash command in the workspace: 60 seconds, the first 16 KiB of its combined output.
fn bash(command: &str, workspace: &Path) -> Value {
    if command.trim().is_empty() {
        return json!({ "error": "There's no command." });
    }
    let (reader, writer) = match std::io::pipe() {
        Ok(pair) => pair,
        Err(e) => return json!({ "error": format!("Couldn't run it: {e}") }),
    };
    let mut cmd = Command::new("/bin/bash");
    cmd.arg("-c").arg(command).current_dir(workspace).stdin(Stdio::null());
    clean_env(&mut cmd, workspace);
    cmd.stdout(writer.try_clone().unwrap()).stderr(writer).process_group(0);
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(e) => return json!({ "error": format!("Couldn't run it: {e}") }),
    };
    drop(cmd);
    let collector = std::thread::spawn(move || {
        let mut out = Vec::new();
        let mut truncated = false;
        let mut buffer = [0u8; 8192];
        let mut reader = reader;
        while let Ok(n) = reader.read(&mut buffer) {
            if n == 0 {
                break;
            }
            let room = OUTPUT_LIMIT.saturating_sub(out.len());
            out.extend_from_slice(&buffer[..n.min(room)]);
            truncated |= n > room;
        }
        (out, truncated)
    });
    let started = Instant::now();
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if started.elapsed() >= BASH_TIMEOUT => {
                timed_out = true;
                // SAFETY: signals the process group the command leads.
                unsafe { libc::killpg(child.id() as libc::pid_t, libc::SIGKILL) };
                break child.wait().ok();
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(_) => break None,
        }
    };
    // Descendants that keep the pipe open don't hold the reply past a moment.
    let deadline = Instant::now() + Duration::from_secs(2);
    while !collector.is_finished() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    let (out, truncated) = if collector.is_finished() { collector.join().unwrap_or_default() } else { (Vec::new(), false) };
    json!({
        "ok": true,
        "exitCode": status.and_then(|s| s.code()),
        "output": String::from_utf8_lossy(&out),
        "truncated": truncated,
        "timedOut": timed_out,
    })
}

fn relative(path: &str) -> Result<Vec<CString>, String> {
    let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    if path.starts_with('/') || parts.is_empty() || parts.contains(&"..") {
        return Err("Use a path inside the workspace, without .. or a leading /.".into());
    }
    parts.iter().map(|p| CString::new(*p).map_err(|_| "That path has a NUL in it.".to_owned())).collect()
}

fn open_dir(workspace: &Path) -> Result<OwnedFd, String> {
    let path = CString::new(workspace.as_os_str().as_encoded_bytes()).map_err(|_| "Bad workspace path".to_owned())?;
    // SAFETY: opens the workspace folder; the descriptor is owned at once.
    let fd = unsafe { libc::open(path.as_ptr(), libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC) };
    if fd < 0 {
        return Err("The workspace folder is missing.".into());
    }
    // SAFETY: a fresh descriptor this function owns.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// Walks to the folder holding the last component, one folder at a time, never following a link.
fn walk(workspace: &Path, parts: &[CString]) -> Result<OwnedFd, String> {
    let mut dir = open_dir(workspace)?;
    for part in &parts[..parts.len() - 1] {
        // SAFETY: openat relative to a descriptor we own; the result is owned at once.
        let fd = unsafe { libc::openat(dir.as_raw_fd(), part.as_ptr(), libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC) };
        if fd < 0 {
            return Err(format!("There's no folder {} there, or it is a link.", part.to_string_lossy()));
        }
        // SAFETY: a fresh descriptor.
        dir = unsafe { OwnedFd::from_raw_fd(fd) };
    }
    Ok(dir)
}

struct Opened {
    dir: OwnedFd,
    name: CString,
    text: String,
    mode: u32,
}

fn open_file(path: &str, uid: u32, workspace: &Path) -> Result<Opened, String> {
    let parts = relative(path)?;
    let dir = walk(workspace, &parts)?;
    let name = parts.last().unwrap().clone();
    // SAFETY: openat relative to a descriptor we own; the result is owned at once.
    let fd = unsafe { libc::openat(dir.as_raw_fd(), name.as_ptr(), libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK) };
    if fd < 0 {
        return Err("Not found, or it is a link.".into());
    }
    // SAFETY: a fresh descriptor.
    let file = std::fs::File::from(unsafe { OwnedFd::from_raw_fd(fd) });
    let meta = file.metadata().map_err(|e| e.to_string())?;
    use std::os::unix::fs::MetadataExt;
    if !meta.is_file() {
        return Err("That isn't a regular file.".into());
    }
    if meta.nlink() != 1 {
        return Err("That file has more than one link.".into());
    }
    if meta.uid() != uid {
        return Err("That file belongs to another account.".into());
    }
    if meta.len() > FILE_LIMIT {
        return Err("That file is larger than 16 KiB.".into());
    }
    let mut bytes = Vec::new();
    file.take(FILE_LIMIT + 1).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    let text = String::from_utf8(bytes).map_err(|_| "That file isn't UTF-8 text.".to_owned())?;
    Ok(Opened { dir, name, text, mode: meta.mode() & 0o7777 })
}

fn read(path: &str, uid: u32, workspace: &Path) -> Result<String, String> {
    open_file(path, uid, workspace).map(|f| f.text)
}

/// Replaces one exact, unique passage and saves atomically, keeping ordinary permission bits.
fn edit(path: &str, old: &str, new: &str, uid: u32, workspace: &Path) -> Result<Value, String> {
    let file = open_file(path, uid, workspace)?;
    let count = if old.is_empty() { 0 } else { file.text.matches(old).count() };
    if count != 1 {
        return Err(format!("The passage to replace must occur exactly once; it occurs {count} times."));
    }
    let result = file.text.replacen(old, new, 1);
    if result.len() as u64 > FILE_LIMIT {
        return Err("The edited file would be larger than 16 KiB.".into());
    }
    let tmp = CString::new(format!(".{}.divergent-{}", file.name.to_string_lossy(), std::process::id())).unwrap();
    // SAFETY: creates a new file next to the original, refusing an existing name or link; owned at once.
    let fd = unsafe { libc::openat(file.dir.as_raw_fd(), tmp.as_ptr(), libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC, (file.mode & 0o777) as libc::c_uint) };
    if fd < 0 {
        return Err("Couldn't write next to the file.".into());
    }
    // SAFETY: a fresh descriptor.
    let mut out = std::fs::File::from(unsafe { OwnedFd::from_raw_fd(fd) });
    let written = out.write_all(result.as_bytes()).and_then(|()| out.sync_all());
    drop(out);
    // SAFETY: renames within the folder we hold, replacing the original in one step.
    let renamed = written.is_ok() && unsafe { libc::renameat(file.dir.as_raw_fd(), tmp.as_ptr(), file.dir.as_raw_fd(), file.name.as_ptr()) } == 0;
    if !renamed {
        // SAFETY: removes the temporary file we created.
        unsafe { libc::unlinkat(file.dir.as_raw_fd(), tmp.as_ptr(), 0) };
        return Err("Couldn't save the file.".into());
    }
    Ok(json!({ "ok": true, "bytes": result.len() }))
}

/// A detached worktree at HEAD in a fresh workspace folder: system Git with a clean environment, hooks off, transports
/// blocked; repositories with checkout filters, linked object stores or a `.git` pointer file are refused.
fn worktree(repository: &str, workspace: &Path) -> Result<Value, String> {
    let parts = relative(repository)?;
    let repo = parts.iter().fold(workspace.to_path_buf(), |p, part| p.join(part.to_string_lossy().as_ref()));
    for ancestor in repo.ancestors().take_while(|a| a.starts_with(workspace) && *a != workspace) {
        if std::fs::symlink_metadata(ancestor).map(|m| m.file_type().is_symlink()).unwrap_or(false) {
            return Err("That repository folder is reached through a link; use the folder itself.".into());
        }
    }
    let git_dir = repo.join(".git");
    let meta = std::fs::symlink_metadata(&git_dir).map_err(|_| "That folder isn't a Git repository.".to_owned())?;
    if meta.is_file() {
        return Err("That repository's .git is a pointer file; use the original repository.".into());
    }
    if !meta.is_dir() {
        return Err("That folder isn't a Git repository.".into());
    }
    if git_dir.join("objects/info/alternates").exists() {
        return Err("That repository borrows objects from another folder, which isn't allowed.".into());
    }
    let git = |args: &[&str]| {
        let mut cmd = Command::new("/usr/bin/git");
        clean_env(&mut cmd, workspace);
        cmd.env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_TERMINAL_PROMPT", "0")
            .args(["-c", "core.hooksPath=/dev/null", "-c", "protocol.allow=never", "-C"])
            .arg(&repo)
            .args(args)
            .stdin(Stdio::null())
            .output()
    };
    let filters = git(&["config", "--local", "--get-regexp", "^filter\\."]).map_err(|e| format!("Couldn't run git: {e}"))?;
    if filters.status.success() && !filters.stdout.is_empty() {
        return Err("That repository uses checkout filters, which aren't allowed.".into());
    }
    let mut random = [0u8; 4];
    // SAFETY: fills the buffer with random bytes.
    unsafe { libc::arc4random_buf(random.as_mut_ptr().cast(), random.len()) };
    let folder = format!("worktree-{}", random.iter().map(|b| format!("{b:02x}")).collect::<String>());
    let target = workspace.join(&folder);
    let added = git(&["worktree", "add", "--detach", &target.to_string_lossy(), "HEAD"]).map_err(|e| format!("Couldn't run git: {e}"))?;
    if !added.status.success() {
        return Err(format!("git couldn't create the worktree: {}", String::from_utf8_lossy(&added.stderr).trim()));
    }
    Ok(json!({ "ok": true, "folder": folder }))
}
