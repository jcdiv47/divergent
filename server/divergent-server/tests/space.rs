//! The server as it runs: a process of its own on a folder, alone or under its keeper, spoken to over its input and output.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::OnceLock;
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use base64::Engine;
use serde_json::{Value, json};

const KEY: [u8; 32] = *b"a key that is easy to look for!!";
const OTHER: [u8; 32] = [9; 32];

struct Server {
    child: Child,
    said: Receiver<Value>,
    asked: usize,
}

impl Server {
    fn start(mut command: Command, log: &Path) -> Server {
        let log = std::fs::File::options().create(true).append(true).open(log).unwrap();
        let mut child = command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(log).spawn().unwrap();
        let (sender, said) = channel();
        let out = BufReader::new(child.stdout.take().unwrap());
        std::thread::spawn(move || out.lines().map_while(Result::ok).for_each(|line| drop(sender.send(serde_json::from_str(&line).unwrap()))));
        Server { child, said, asked: 0 }
    }

    /// Alone, and locked.
    fn alone(data: &Path) -> Server {
        Server::start(command(data), &data.with_extension("log"))
    }

    /// Under a keeper, whose process this is.
    fn kept(data: &Path) -> Server {
        let space = command(data);
        let mut kept = Command::new(keeper());
        kept.arg(space.get_program()).args(space.get_args());
        without_keys(&mut kept);
        Server::start(kept, &data.with_extension("log"))
    }

    fn send(&mut self, message: Value) {
        writeln!(self.child.stdin.as_mut().unwrap(), "{message}").unwrap();
    }

    fn next(&self, wanted: impl Fn(&Value) -> bool) -> Value {
        loop {
            let message = self.said.recv_timeout(Duration::from_secs(20)).expect("the server went silent");
            assert!(message["type"] != "fatal" && message["type"] != "unhandled-rejection", "{message}");
            if wanted(&message) {
                return message;
            }
        }
    }

    fn ask(&mut self, mut message: Value) -> Value {
        self.asked += 1;
        let id = format!("r{}", self.asked);
        message["requestId"] = json!(id);
        self.send(message);
        self.next(|message| message["type"] == "reply" && message["requestId"] == *id)
    }

    fn unlock(&mut self, key: [u8; 32]) -> Value {
        self.ask(json!({ "type": "unlock", "key": base64::engine::general_purpose::STANDARD.encode(key) }))
    }

    /// Whether `hello` is answered with the bots; otherwise it was with `locked`.
    fn is_open(&mut self) -> bool {
        self.send(json!({ "type": "hello" }));
        self.next(|message| message["type"] == "state" || message["type"] == "locked")["type"] == "state"
    }

    fn save_note(&mut self) {
        let saved = self.ask(json!({ "type": "note-save", "botId": "jarvis", "title": "Kyoto", "body": "Book the ryokan" }));
        assert_eq!(saved["ok"], true, "{saved}");
    }

    fn has_note(&mut self) -> bool {
        self.ask(json!({ "type": "notes", "botId": "jarvis" })).to_string().contains("Book the ryokan")
    }

    fn pid(&self) -> i32 {
        self.child.id() as i32
    }

    /// The space of this keeper, once it isn't `before`.
    fn space(&self, before: i32) -> i32 {
        wait_for(|| {
            let found = Command::new("pgrep").args(["-P", &self.pid().to_string()]).output().unwrap();
            String::from_utf8_lossy(&found.stdout).trim().parse().ok().filter(|pid| *pid != before)
        })
    }
}

impl Drop for Server {
    /// SIGKILL, as a crash: every test that opens the folder again also checks what that leaves.
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn wait_for<T>(mut look: impl FnMut() -> Option<T>) -> T {
    let until = Instant::now() + Duration::from_secs(20);
    loop {
        if let Some(found) = look() {
            return found;
        }
        assert!(Instant::now() < until, "waited too long");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Whatever keys the machine's own environment has stay out of the tests.
fn without_keys(command: &mut Command) {
    for service in ["OPENAI", "OPENROUTER", "DEEPSEEK", "BRAVE", "AMAP"] {
        command.env_remove(format!("{service}_API_KEY"));
    }
}

fn command(data: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_divergent-server"));
    command.arg("--data").arg(data);
    without_keys(&mut command);
    command
}

/// The keeper's program. It is another package's, which Cargo builds only when asked.
fn keeper() -> &'static Path {
    static KEEPER: OnceLock<PathBuf> = OnceLock::new();
    KEEPER.get_or_init(|| {
        let build = Command::new(env!("CARGO")).args(["build", "--locked", "-p", "divergent-keeper", "--message-format=json"]).current_dir(env!("CARGO_MANIFEST_DIR")).output().unwrap();
        let said = String::from_utf8(build.stdout).unwrap();
        let built = said.lines().filter_map(|line| serde_json::from_str::<Value>(line).ok()).find_map(|line| line["executable"].as_str().map(PathBuf::from));
        built.unwrap_or_else(|| panic!("{}", String::from_utf8_lossy(&build.stderr)))
    })
}

fn signal(pid: i32, name: &str) {
    assert!(Command::new("kill").args([&format!("-{name}"), &pid.to_string()]).status().unwrap().success());
}

fn runs(pid: i32) -> bool {
    // A process that ended and wasn't waited for yet counts as gone.
    let state = Command::new("ps").args(["-o", "stat=", "-p", &pid.to_string()]).output().unwrap();
    let state = String::from_utf8_lossy(&state.stdout).trim().to_owned();
    !state.is_empty() && !state.starts_with('Z')
}

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("divergent-server-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_file(dir.with_extension("log"));
    dir
}

fn clean(data: &Path) {
    std::fs::remove_dir_all(data).unwrap();
    let _ = std::fs::remove_file(data.with_extension("log"));
}

/// Every file below a folder.
fn files(dir: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir).unwrap().flatten().flat_map(|entry| if entry.path().is_dir() { files(&entry.path()) } else { vec![entry.path()] }).collect()
}

#[test]
fn a_space_starts_locked_and_opens_with_its_key_only() {
    let data = folder("space");
    let mut server = Server::alone(&data);
    assert!(!server.is_open());
    let refused = server.ask(json!({ "type": "notes", "botId": "jarvis" }));
    assert_eq!((refused["ok"].clone(), refused["error"].clone()), (json!(false), json!("The space is locked.")));
    for key in [json!("c2hvcnQ="), json!("not base64"), json!(7), json!(null)] {
        assert_eq!(server.ask(json!({ "type": "unlock", "key": key }))["ok"], false);
    }
    // The first key is the one it is sealed under.
    assert_eq!(server.unlock(KEY)["ok"], true);
    assert!(server.is_open());
    server.save_note();
    // Killed, it is locked again.
    drop(server);
    let mut server = Server::alone(&data);
    assert!(!server.is_open());
    assert_eq!(server.unlock(OTHER)["error"], "This key doesn't open the space.");
    assert!(!server.is_open());
    assert_eq!(server.unlock(KEY)["ok"], true);
    assert!(server.has_note());
    // An app sends the key each time it connects.
    assert_eq!((server.unlock(KEY)["ok"].clone(), server.unlock(OTHER)["ok"].clone()), (json!(true), json!(false)));
    assert!(server.has_note());
    drop(server);
    clean(&data);
}

#[test]
fn locking_starts_the_process_over() {
    let data = folder("lock");
    let mut server = Server::alone(&data);
    server.unlock(KEY);
    server.save_note();
    assert_eq!(server.ask(json!({ "type": "lock" }))["ok"], true);
    assert!(!server.is_open());
    // Locking what is locked is fine.
    assert_eq!(server.ask(json!({ "type": "lock" }))["ok"], true);
    assert_eq!(server.unlock(KEY)["ok"], true);
    assert!(server.has_note());
    drop(server);
    clean(&data);
}

#[test]
fn a_kept_space_stays_unlocked_through_a_crash_and_an_update() {
    let data = folder("kept");
    let mut server = Server::kept(&data);
    let mut space = server.space(0);
    assert!(!server.is_open());
    // Without a key a crash changes nothing.
    signal(space, "KILL");
    space = server.space(space);
    assert!(!server.is_open());
    server.unlock(KEY);
    server.save_note();
    for _ in 0..3 {
        signal(space, "KILL");
        space = server.space(space);
        assert!(server.has_note());
    }
    // An update: the keeper stays the same process and the space is a new one. Two at once are one or two.
    for signals in [1, 2] {
        for _ in 0..signals {
            signal(server.pid(), "HUP");
        }
        server.space(space);
        assert!(server.has_note());
        space = server.space(0);
    }
    // Locked on purpose, it stays locked through both.
    assert_eq!(server.ask(json!({ "type": "lock" }))["ok"], true);
    assert!(!server.is_open());
    signal(space, "KILL");
    space = server.space(space);
    assert!(!server.is_open());
    signal(server.pid(), "HUP");
    space = server.space(space);
    assert!(!server.is_open());
    server.unlock(KEY);
    assert!(server.has_note());
    // Told to stop, both end, and the key is gone.
    signal(server.pid(), "TERM");
    assert!(server.child.wait().unwrap().success());
    assert!(!runs(space));
    let mut server = Server::kept(&data);
    assert!(!server.is_open());
    server.unlock(KEY);
    assert!(server.has_note());
    // A space doesn't outlive its keeper.
    let space = server.space(0);
    drop(server);
    if cfg!(target_os = "linux") {
        wait_for(|| (!runs(space)).then_some(()));
    }
    signal_if_there(space);
    clean(&data);
}

fn signal_if_there(pid: i32) {
    let _ = Command::new("kill").args(["-KILL", &pid.to_string()]).stderr(Stdio::null()).status();
}

#[test]
fn a_keeper_gives_up_on_a_space_that_refuses() {
    let data = folder("refuses");
    std::fs::create_dir_all(data.join("tenants/me")).unwrap();
    let mut server = Server::kept(&data);
    assert_eq!(server.child.wait().unwrap().code(), Some(2));
    drop(server);
    clean(&data);
}

#[test]
fn the_key_is_nowhere_but_in_memory() {
    let data = folder("key");
    let mut server = Server::kept(&data);
    server.unlock(OTHER);
    server.ask(json!({ "type": "lock" }));
    // Another folder's first key, so that this one is only ever refused.
    server.unlock(KEY);
    drop(server);
    let _ = std::fs::remove_dir_all(&data);
    let mut server = Server::kept(&data);
    server.unlock(KEY);
    server.save_note();
    let space = server.space(0);
    signal(space, "KILL");
    let space = server.space(space);
    assert!(server.has_note());
    #[cfg(target_os = "linux")]
    for pid in [server.pid(), space] {
        // Not even another process of this account can look.
        assert!(std::fs::read(format!("/proc/{pid}/environ")).is_err() && std::fs::File::open(format!("/proc/{pid}/mem")).is_err());
        let limits = std::fs::read_to_string(format!("/proc/{pid}/limits"));
        assert!(limits.is_err() || limits.unwrap().lines().any(|line| line.starts_with("Max core file size") && line.contains(" 0 ")));
        let status = std::fs::read_to_string(format!("/proc/{pid}/status")).unwrap();
        let locked = status.lines().find_map(|line| line.strip_prefix("VmLck:")).unwrap().trim().to_owned();
        assert!(locked != "0 kB", "{pid}: {locked}");
    }
    let _ = space;
    drop(server);
    let hex: String = KEY.iter().map(|byte| format!("{byte:02x}")).collect();
    let forms = [KEY.to_vec(), hex.into_bytes(), base64::engine::general_purpose::STANDARD.encode(KEY).into_bytes()];
    for file in files(&data).into_iter().chain([data.with_extension("log")]) {
        let bytes = std::fs::read(&file).unwrap();
        for form in &forms {
            assert!(!bytes.windows(form.len()).any(|part| part == form), "{}", file.display());
        }
        assert!(!bytes.windows(6).any(|part| part == b"ryokan"), "{}", file.display());
    }
    clean(&data);
}

#[test]
fn a_backup_needs_no_key_and_opens_with_it() {
    let (data, other) = (folder("backup"), folder("restored"));
    let file = data.with_extension("divergentspace");
    let run = |arguments: [&str; 5]| Command::new(env!("CARGO_BIN_EXE_divergent-server")).args(arguments).output().unwrap();
    let mut server = Server::alone(&data);
    server.unlock(KEY);
    server.save_note();
    let back_up = ["backup", "--data", data.to_str().unwrap(), "--to", file.to_str().unwrap()];
    // Not while it runs: its databases change under the copy.
    assert_eq!(run(back_up).status.code(), Some(2));
    drop(server);
    assert!(run(back_up).status.success());
    let restore = ["restore", "--data", other.to_str().unwrap(), "--from", file.to_str().unwrap()];
    assert!(run(restore).status.success());
    // Never over a space that is there.
    assert_eq!(run(restore).status.code(), Some(2));
    assert!(other.join("restored").exists());
    let mut server = Server::alone(&other);
    assert_eq!(server.unlock(OTHER)["ok"], false);
    assert_eq!(server.unlock(KEY)["ok"], true);
    assert!(server.has_note());
    assert!(!other.join("restored").exists());
    drop(server);
    std::fs::remove_file(&file).unwrap();
    clean(&data);
    clean(&other);
}

#[test]
fn a_space_has_one_writer() {
    let data = folder("writer");
    let mut first = Server::alone(&data);
    assert!(!first.is_open());
    let second = command(&data).stdin(Stdio::null()).output().unwrap();
    assert_eq!(second.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&second.stderr).contains("Another divergent-server"));
    drop(first);
    assert!(!Server::alone(&data).is_open());
    clean(&data);
}

#[test]
fn a_folder_with_something_else_in_it_is_left_alone() {
    let data = folder("other");
    std::fs::create_dir_all(data.join("tenants/me")).unwrap();
    let refused = command(&data).stdin(Stdio::null()).output().unwrap();
    assert_eq!(refused.status.code(), Some(2));
    assert_eq!(std::fs::read_dir(&data).unwrap().count(), 1);
    // As is a space from before there was encryption.
    std::fs::remove_dir_all(&data).unwrap();
    std::fs::create_dir_all(&data).unwrap();
    std::fs::write(data.join("divergent-server.json"), r#"{"layout":1}"#).unwrap();
    let refused = command(&data).stdin(Stdio::null()).output().unwrap();
    assert!(String::from_utf8_lossy(&refused.stderr).contains("before spaces were encrypted"));
    clean(&data);
}
