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

    /// A line the example device makes a message of.
    #[cfg(feature = "tunnel")]
    fn line(&mut self, line: &str) -> Value {
        writeln!(self.child.stdin.as_mut().unwrap(), "{line}").unwrap();
        // Not the answer to what the example sends by itself.
        self.next(|message| message["type"] == "reply" && !is_for_next_key(message))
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

#[cfg(feature = "tunnel")]
/// The example answers a new space key by itself.
fn is_for_next_key(message: &Value) -> bool {
    message["requestId"].as_str().is_some_and(|id| id.starts_with("next-key-"))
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
    KEEPER.get_or_init(|| built(&["-p", "divergent-keeper"]))
}

fn built(what: &[&str]) -> PathBuf {
    let build = Command::new(env!("CARGO")).args(["build", "--locked", "--message-format=json"]).args(what).current_dir(env!("CARGO_MANIFEST_DIR")).output().unwrap();
    let said = String::from_utf8(build.stdout).unwrap();
    let built = said.lines().filter_map(|line| serde_json::from_str::<Value>(line).ok()).filter_map(|line| line["executable"].as_str().map(PathBuf::from)).last();
    built.unwrap_or_else(|| panic!("{}", String::from_utf8_lossy(&build.stderr)))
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

#[cfg(feature = "tunnel")]
mod tunnel {
    use std::sync::{Arc, Mutex, Weak};

    use super::*;

    /// Tailscale's DERP server on this machine (`derper -dev`: plain HTTP on 3340, STUN on 3478), from the pinned module.
    /// Its ports are fixed, so the tests that run at the same time share one.
    struct Derper(Child);

    impl Derper {
        fn shared() -> Arc<Derper> {
            static SHARED: Mutex<Weak<Derper>> = Mutex::new(Weak::new());
            let mut shared = SHARED.lock().unwrap_or_else(|failed| failed.into_inner());
            if let Some(derper) = shared.upgrade() {
                return derper;
            }
            let module = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ext/divergent-native/tailcat");
            let program = Path::new(env!("CARGO_TARGET_TMPDIR")).join("derper");
            assert!(Command::new("go").current_dir(module).args(["build", "-o"]).arg(&program).arg("tailscale.com/cmd/derper").status().unwrap().success());
            let derper = Arc::new(Derper(Command::new(program).arg("-dev").stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap()));
            *shared = Arc::downgrade(&derper);
            wait_for(|| std::net::TcpStream::connect("127.0.0.1:3340").ok());
            derper
        }
    }

    impl Drop for Derper {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    fn said(command: &mut Command) -> String {
        let done = command.output().unwrap();
        assert!(done.status.success(), "{}", String::from_utf8_lossy(&done.stderr));
        String::from_utf8(done.stdout).unwrap().trim().to_owned()
    }

    /// A space with a tunnel through the relay here, and its first device, the phone.
    struct Site {
        _derper: Arc<Derper>,
        data: PathBuf,
        /// What isn't the space's: the devices, the tunnel's file, its address and the logs.
        beside: PathBuf,
        device: PathBuf,
    }

    impl Site {
        fn new(name: &str) -> Site {
            let derper = Derper::shared();
            let data = folder(name);
            let beside = data.with_extension("tunnel");
            let _ = std::fs::remove_dir_all(&beside);
            std::fs::create_dir_all(&beside).unwrap();
            let site = Site { _derper: derper, data, beside, device: built(&["-p", "divergent-server", "--example", "device"]) };
            let region = json!({ "RegionID": 900, "RegionCode": "loop", "RegionName": "Loopback", "Nodes": [{ "Name": "900a", "RegionID": 900, "HostName": "127.0.0.1", "IPv4": "127.0.0.1", "IPv6": "none", "DERPPort": 3340, "STUNPort": 3478 }] });
            std::fs::write(site.beside.join("region"), region.to_string()).unwrap();
            assert_eq!(site.make_tunnel(), Some(0));
            site.make("phone");
            std::fs::write(site.beside.join("first"), site.first("phone")).unwrap();
            assert_eq!(site.begin(), Some(0));
            std::fs::write(site.beside.join("address"), said(site.ours().arg("address").arg("--tunnel").arg(site.beside.join("tunnel")))).unwrap();
            site
        }

        fn ours(&self) -> Command {
            let mut command = Command::new(env!("CARGO_BIN_EXE_divergent-server"));
            command.arg("tunnel");
            command
        }

        fn make_tunnel(&self) -> Option<i32> {
            self.ours().args(["new", "--region"]).arg(self.beside.join("region")).arg("--to").arg(self.beside.join("tunnel")).output().unwrap().status.code()
        }

        fn begin(&self) -> Option<i32> {
            self.ours().args(["first", "--tunnel"]).arg(self.beside.join("tunnel")).arg("--entry").arg(self.beside.join("first")).output().unwrap().status.code()
        }

        /// Makes a device's keys. Resolves its public half and its ID.
        fn make(&self, name: &str) -> (String, String) {
            let public = said(Command::new(&self.device).arg("new").arg(self.beside.join(name)).arg(name));
            let id = serde_json::from_str::<Value>(&public).unwrap()["id"].as_str().unwrap().to_owned();
            (public, id)
        }

        fn first(&self, name: &str) -> String {
            said(Command::new(&self.device).arg("first").arg(self.beside.join(name)))
        }

        // Tailcat reads the variable as it starts: the relay here has no certificate.
        fn dial(&self, name: &str) -> Server {
            let mut command = Command::new(&self.device);
            command.arg("dial").arg(self.beside.join(name)).arg(self.beside.join("address")).env("TS_DEBUG_USE_DERP_HTTP", "1");
            Server::start(command, &self.beside.join(format!("{name}.log")))
        }

        /// A new device that was given a link.
        fn join(&self, name: &str, link: &str) -> Server {
            let mut command = Command::new(&self.device);
            command.arg("join").arg(self.beside.join(name)).env("TS_DEBUG_USE_DERP_HTTP", "1");
            let mut new = Server::start(command, &self.beside.join(format!("{name}.log")));
            writeln!(new.child.stdin.as_mut().unwrap(), "{link}").unwrap();
            new
        }

        fn start(&self) -> Server {
            let space = command(&self.data);
            let mut kept = Command::new(keeper());
            kept.arg(space.get_program()).args(space.get_args()).arg("--tunnel").arg(self.beside.join("tunnel")).env("TS_DEBUG_USE_DERP_HTTP", "1");
            without_keys(&mut kept);
            Server::start(kept, &self.data.with_extension("log"))
        }

        fn clean(self) {
            std::fs::remove_dir_all(&self.beside).unwrap();
            clean(&self.data);
        }
    }

    fn gone(device: &mut Server) {
        wait_for(|| device.child.try_wait().unwrap());
    }

    #[test]
    fn devices_unlock_and_use_a_space_through_its_tunnel() {
        let site = Site::new("tunnel");
        let (data, beside, file) = (site.data.clone(), site.beside.clone(), site.beside.join("tunnel"));
        let dial = |name: &str| site.dial(name);
        // Never over one that is there: the devices know its address, and it has its first device.
        assert_eq!((site.make_tunnel(), site.begin()), (Some(2), Some(2)));
        let ((tablet_keys, tablet_id), _) = (site.make("tablet"), site.make("stranger"));
        let phone_id = serde_json::from_slice::<Value>(&std::fs::read(beside.join("phone/public")).unwrap()).unwrap()["id"].as_str().unwrap().to_owned();
        let server = site.start();

        // Locked, the space is there and says so, to its own devices only.
        let mut stranger = dial("stranger");
        let mut phone = dial("phone");
        assert!(!phone.is_open());
        phone.send(json!({ "type": "ping" }));
        phone.next(|message| message["type"] == "pong");
        assert_eq!(phone.ask(json!({ "type": "notes", "botId": "jarvis" }))["error"], "The space is locked.");
        assert_eq!(phone.unlock(KEY)["ok"], true);
        assert!(phone.is_open());
        phone.save_note();
        for refused in [json!({ "type": "connections" }), json!({ "type": "approval", "id": "x", "allow": true, "authenticated": true })] {
            assert_eq!(phone.ask(refused)["ok"], false);
        }
        // Allow gets as far as the agent only when it is signed, and once.
        let now = std::time::UNIX_EPOCH.elapsed().unwrap().as_millis();
        let allow = format!(r#"sign {{"type":"approval","id":"x","key":"k","allow":true,"always":false,"requestId":"{now}-1"}}"#);
        let answers: Vec<String> = (0..2).map(|_| phone.line(&allow).to_string()).collect();
        assert!(answers[0].contains("notWaiting") && answers[1].contains("already sent"), "{answers:?}");

        // The phone signs the tablet in, and from then on it gets through.
        assert_eq!(phone.line(&format!("add {tablet_keys}"))["ok"], true);
        assert_eq!(phone.line(&format!("add {tablet_keys}"))["ok"], false);
        let mut tablet = dial("tablet");
        assert!(tablet.is_open() && tablet.has_note());
        assert_eq!(tablet.unlock(OTHER)["error"], "This key doesn't open the space.");

        // A crash ends the connections and nothing else: the address is the same and the space still open.
        let space = server.space(0);
        signal(space, "KILL");
        server.space(space);
        drop((phone, tablet));
        let (mut phone, mut tablet) = (dial("phone"), dial("tablet"));
        assert!(phone.is_open() && phone.has_note() && tablet.is_open());

        // Locked from one device, both hear it, and their connections end at once.
        assert_eq!(phone.ask(json!({ "type": "lock" }))["ok"], true);
        for device in [&mut phone, &mut tablet] {
            device.next(|message| message["type"] == "locked");
            gone(device);
        }
        let mut phone = dial("phone");
        assert!(!phone.is_open());
        assert_eq!(phone.unlock(OTHER)["ok"], false);
        assert_eq!(phone.unlock(KEY)["ok"], true);
        assert!(phone.is_open() && phone.has_note());

        // Removed, the tablet hears it, its connection ends, and all it ever hears again is that.
        assert_eq!(phone.line("remove 0000000000000000")["ok"], false);
        let mut tablet = dial("tablet");
        assert!(tablet.is_open());
        assert_eq!(phone.line(&format!("remove {tablet_id}"))["ok"], true);
        for _ in 0..2 {
            tablet.next(|message| message["type"] == "removed");
            gone(&mut tablet);
            // One after the other: with the same key, the relay would send what is for the first to the second.
            tablet = dial("tablet");
        }
        assert_eq!(phone.line(&format!("remove {phone_id}"))["ok"], false, "the last device stays");

        gone(&mut stranger);
        assert!(!std::fs::read_to_string(beside.join("stranger.log")).unwrap().contains("connected"));

        // Somebody with the machine puts a list of their own in place of the space's. The space, once open, takes its own
        // back, and the stranger is out.
        drop((phone, server));
        let list = data.join("roster.json");
        let ours_before = std::fs::read(&list).unwrap();
        let theirs = site.first("stranger");
        std::fs::write(&list, format!("[{theirs}]")).unwrap();
        let mut server = site.start();
        let mut stranger = dial("stranger");
        assert!(!stranger.is_open());
        let key: [u8; 32] = base64::engine::general_purpose::STANDARD.decode(std::fs::read(beside.join("phone/space-key")).unwrap()).unwrap().try_into().unwrap();
        assert_ne!(key, KEY, "the tablet knew the first one");
        assert_eq!(server.unlock(key)["ok"], true);
        gone(&mut stranger);
        assert_eq!(std::fs::read(&list).unwrap(), ours_before);
        let mut phone = dial("phone");
        assert!(phone.is_open() && phone.has_note());
        // The tunnel's own secrets are in its file and nowhere else.
        let config: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
        drop((phone, server));
        let key = base64::engine::general_purpose::STANDARD.encode(KEY);
        for file in files(&data).into_iter().chain([data.with_extension("log")]) {
            let bytes = std::fs::read(&file).unwrap();
            for secret in [config["private_key"].as_str().unwrap(), config["address"].as_str().unwrap(), &key, "ryokan"] {
                assert!(!bytes.windows(secret.len()).any(|part| part == secret.as_bytes()), "{}", file.display());
            }
        }
        site.clean();
    }

    /// Opens the space with what the device has: the key it is sent, or the one it kept.
    fn get_in(device: &mut Server) {
        wait_for(|| {
            if device.is_open() {
                return Some(());
            }
            device.line("unlock");
            None
        });
    }

    #[test]
    fn a_removed_device_leaves_a_key_that_opens_nothing() {
        let site = Site::new("renewed");
        let mut server = site.start();
        let key = base64::engine::general_purpose::STANDARD.encode(KEY);
        let mut phone = site.dial("phone");
        assert_eq!(phone.line(&format!("key {key}"))["ok"], true);
        assert!(phone.is_open());
        phone.save_note();
        let (tablet_keys, tablet_id) = site.make("tablet");
        let (watch_keys, _) = site.make("watch");
        for new in [&tablet_keys, &watch_keys] {
            assert_eq!(phone.line(&format!("add {new}"))["ok"], true);
        }
        // The watch has the key, and is away when the tablet is removed.
        let mut watch = site.dial("watch");
        assert_eq!(watch.line(&format!("key {key}"))["ok"], true);
        drop(watch);
        assert_eq!(phone.line(&format!("remove {tablet_id}"))["ok"], true);
        let used = |device: &mut Server| device.next(|message| is_for_next_key(message))["ok"] == true;
        assert!(used(&mut phone));
        assert!(phone.has_note());
        assert_eq!(server.unlock(KEY)["ok"], false);
        // The keeper has the new one.
        let space = server.space(0);
        signal(space, "KILL");
        server.space(space);
        assert!(server.has_note());
        // Locked, the space still has the watch's key for it, and forgets it once it was used.
        assert_eq!(server.ask(json!({ "type": "lock" }))["ok"], true);
        assert_eq!(server.unlock(KEY)["ok"], false);
        let kept = || std::fs::read_to_string(site.data.join("space-keys.json")).unwrap();
        assert!(kept().len() > 2);
        let mut watch = site.dial("watch");
        assert!(!watch.is_open());
        assert!(used(&mut watch));
        assert!(watch.is_open() && watch.has_note());
        assert_eq!(kept(), "{}");

        // Removed while the space is locked, a device's key goes at the next unlocking.
        drop(phone);
        assert_eq!(watch.ask(json!({ "type": "lock" }))["ok"], true);
        gone(&mut watch);
        let before = std::fs::read_to_string(site.beside.join("watch/space-key")).unwrap();
        let mut phone = site.dial("phone");
        assert!(!phone.is_open());
        let watch_id = serde_json::from_str::<Value>(&watch_keys).unwrap()["id"].as_str().unwrap().to_owned();
        assert_eq!(phone.line(&format!("remove {watch_id}"))["ok"], true);
        assert_eq!(phone.line("unlock")["ok"], true);
        assert!(used(&mut phone));
        assert!(phone.is_open() && phone.has_note());
        wait_for(|| (std::fs::read_to_string(site.beside.join("phone/space-key")).ok()? != before).then_some(()));
        drop((phone, server));
        site.clean();
    }

    #[test]
    fn a_crash_while_the_key_is_replaced_locks_nobody_out() {
        let site = Site::new("crashed");
        let mut server = site.start();
        let mut phone = site.dial("phone");
        phone.line(&format!("key {}", base64::engine::general_purpose::STANDARD.encode(KEY)));
        assert!(phone.is_open());
        phone.save_note();
        let mut keys = std::collections::BTreeSet::new();
        for (round, wait) in [0, 4, 8, 12, 16, 30].into_iter().enumerate() {
            let (public, id) = site.make(&format!("old{round}"));
            assert_eq!(phone.line(&format!("add {public}"))["ok"], true);
            let space = server.space(0);
            writeln!(phone.child.stdin.as_mut().unwrap(), "remove {id}").unwrap();
            std::thread::sleep(Duration::from_millis(wait));
            signal(space, "KILL");
            server.space(space);
            drop(phone);
            phone = site.dial("phone");
            get_in(&mut phone);
            assert!(phone.has_note());
            // Whether or not the removal arrived before the crash, it goes through now.
            phone.line(&format!("remove {id}"));
            wait_for(|| {
                let key = std::fs::read_to_string(site.beside.join("phone/space-key")).ok()?;
                (!site.beside.join("phone/space-key.next").exists() && keys.insert(key)).then_some(())
            });
        }
        // What it ended with opens the space from nothing.
        assert_eq!(server.ask(json!({ "type": "lock" }))["ok"], true);
        drop(phone);
        let mut phone = site.dial("phone");
        assert!(!phone.is_open());
        get_in(&mut phone);
        assert!(phone.has_note());
        drop((phone, server));
        site.clean();
    }

    #[test]
    fn a_code_brings_in_the_device_it_was_shown_to_and_no_other() {
        let site = Site::new("paired");
        let mut server = site.start();
        let mut phone = site.dial("phone");
        phone.line(&format!("key {}", base64::engine::general_purpose::STANDARD.encode(KEY)));
        assert!(phone.is_open());
        phone.save_note();
        for name in ["tablet", "thief", "watch"] {
            site.make(name);
        }
        let kind = |kind: &'static str| move |message: &Value| message["type"] == kind;
        let show = |phone: &mut Server| {
            writeln!(phone.child.stdin.as_mut().unwrap(), "pair").unwrap();
            phone.next(kind("link"))["link"].as_str().unwrap().to_owned()
        };
        // Its connection breaks before anybody answered, so it comes again. Both show the same digits.
        let link = show(&mut phone);
        let digits = site.join("tablet", &link).next(kind("digits"))["digits"].clone();
        let asked = phone.next(kind("digits"));
        assert_eq!((&asked["digits"], &asked["name"]), (&digits, &json!("tablet")));
        // Somebody else with the same code is too late, and the phone doesn't hear of them.
        let thief = site.join("thief", &link);
        thief.next(kind("refused"));
        let tablet = site.join("tablet", &link);
        tablet.next(kind("digits"));
        assert_eq!(phone.line("yes")["ok"], true);
        tablet.next(kind("joined"));
        // It has everything: where the space is, who is on the list, and the key.
        assert_eq!(std::fs::read(site.beside.join("tablet/address")).unwrap(), std::fs::read(site.beside.join("address")).unwrap());
        assert_eq!(server.ask(json!({ "type": "lock" }))["ok"], true);
        drop(phone);
        let mut tablet = site.dial("tablet");
        assert!(!tablet.is_open());
        assert_eq!(tablet.line("unlock")["ok"], true);
        assert!(tablet.is_open() && tablet.has_note());

        // Keys that somebody between the two put there, who doesn't know the secret.
        let mut phone = site.dial("phone");
        assert!(phone.is_open());
        let link = show(&mut phone);
        let mut parts: Vec<&str> = link.split('.').collect();
        let other = "A".repeat(43);
        parts[3] = &other;
        let thief = site.join("thief", &parts.join("."));
        phone.next(kind("not from the code"));
        thief.next(kind("refused"));
        // Refused by the person.
        let link = show(&mut phone);
        let watch = site.join("watch", &link);
        phone.next(kind("digits"));
        assert_eq!(phone.line("no")["ok"], true);
        watch.next(kind("refused"));
        // A second code ends the first, and the relay is told which keys count.
        let keys = |server: &Server, count: usize| server.next(|message| message["type"] == "relay-keys" && message["keys"].as_array().unwrap().len() == count);
        show(&mut phone);
        writeln!(phone.child.stdin.as_mut().unwrap(), "pair").unwrap();
        phone.next(kind("pair-ended"));
        phone.next(kind("link"));
        // The space's own, two devices, and two for the code while it runs.
        keys(&server, 5);
        assert_eq!(phone.line("no")["ok"], true);
        keys(&server, 3);
        let listed = std::fs::read_to_string(site.data.join("roster.json")).unwrap();
        assert!(listed.contains("tablet") && !listed.contains("thief") && !listed.contains("watch"));
        drop((phone, tablet, server));
        site.clean();
    }

    #[test]
    fn a_space_runs_without_its_tunnel() {
        let data = folder("tunnelless");
        let mut without = command(&data);
        without.arg("--tunnel").arg(data.join("nothing"));
        let mut server = Server::start(without, &data.with_extension("log"));
        assert!(!server.is_open());
        assert_eq!(server.unlock(KEY)["ok"], true);
        assert!(server.is_open());
        assert!(std::fs::read_to_string(data.with_extension("log")).unwrap().contains("the tunnel didn't open"));
        drop(server);
        clean(&data);
    }
}
