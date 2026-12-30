//! What the tests of the running programs share.
#![allow(dead_code)]

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use base64::Engine;
use serde_json::{Value, json};

pub const KEY: [u8; 32] = *b"a key that is easy to look for!!";
pub const OTHER: [u8; 32] = [9; 32];

pub struct Server {
    pub child: Child,
    said: Receiver<Value>,
    asked: usize,
    log: PathBuf,
}

impl Server {
    pub fn start(mut command: Command, log: &Path) -> Server {
        let to = std::fs::File::options().create(true).append(true).open(log).unwrap();
        let mut child = command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(to).spawn().unwrap();
        let (sender, said) = channel();
        let out = BufReader::new(child.stdout.take().unwrap());
        std::thread::spawn(move || out.lines().map_while(Result::ok).for_each(|line| drop(sender.send(serde_json::from_str(&line).unwrap()))));
        Server { child, said, asked: 0, log: log.to_owned() }
    }

    /// Alone, and locked.
    pub fn alone(data: &Path) -> Server {
        Server::start(command(data), &data.with_extension("log"))
    }

    /// Under a keeper, whose process this is.
    pub fn kept(data: &Path) -> Server {
        let space = command(data);
        let mut kept = Command::new(keeper());
        kept.arg(space.get_program()).args(space.get_args());
        without_keys(&mut kept);
        Server::start(kept, &data.with_extension("log"))
    }

    pub fn send(&mut self, message: Value) {
        writeln!(self.child.stdin.as_mut().unwrap(), "{message}").unwrap();
    }

    /// A line the example device makes a message of.
    #[cfg(feature = "tunnel")]
    pub fn line(&mut self, line: &str) -> Value {
        writeln!(self.child.stdin.as_mut().unwrap(), "{line}").unwrap();
        // Not the answer to what the example sends by itself.
        self.next(|message| message["type"] == "reply" && !is_for_next_key(message))
    }

    pub fn next(&self, wanted: impl Fn(&Value) -> bool) -> Value {
        loop {
            let message = self.said.recv_timeout(Duration::from_secs(20)).unwrap_or_else(|_| {
                // What it logged says why, and is gone with the folder.
                panic!("{} went silent:\n{}", self.log.display(), std::fs::read_to_string(&self.log).unwrap_or_default())
            });
            assert!(message["type"] != "fatal" && message["type"] != "unhandled-rejection", "{message}");
            if wanted(&message) {
                return message;
            }
        }
    }

    pub fn ask(&mut self, mut message: Value) -> Value {
        self.asked += 1;
        let id = format!("r{}", self.asked);
        message["requestId"] = json!(id);
        self.send(message);
        self.next(|message| message["type"] == "reply" && message["requestId"] == *id)
    }

    pub fn unlock(&mut self, key: [u8; 32]) -> Value {
        self.ask(json!({ "type": "unlock", "key": base64::engine::general_purpose::STANDARD.encode(key) }))
    }

    /// Whether `hello` is answered with the bots; otherwise it was with `locked`.
    pub fn is_open(&mut self) -> bool {
        self.send(json!({ "type": "hello" }));
        self.next(|message| message["type"] == "state" || message["type"] == "locked")["type"] == "state"
    }

    pub fn save_note(&mut self) {
        let saved = self.ask(json!({ "type": "note-save", "botId": "jarvis", "title": "Kyoto", "body": "Book the ryokan" }));
        assert_eq!(saved["ok"], true, "{saved}");
    }

    pub fn has_note(&mut self) -> bool {
        self.ask(json!({ "type": "notes", "botId": "jarvis" })).to_string().contains("Book the ryokan")
    }

    pub fn pid(&self) -> i32 {
        self.child.id() as i32
    }

    /// The space of this keeper, once it isn't `before`.
    pub fn space(&self, before: i32) -> i32 {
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
pub fn is_for_next_key(message: &Value) -> bool {
    message["requestId"].as_str().is_some_and(|id| id.starts_with("next-key-") || id == "catch-up")
}

pub fn wait_for<T>(mut look: impl FnMut() -> Option<T>) -> T {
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
pub fn without_keys(command: &mut Command) {
    for service in ["OPENAI", "OPENROUTER", "DEEPSEEK", "BRAVE", "AMAP"] {
        command.env_remove(format!("{service}_API_KEY"));
    }
}

pub fn command(data: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_divergent-server"));
    command.arg("--data").arg(data);
    without_keys(&mut command);
    command
}

/// The keeper's program. It is another package's, which Cargo builds only when asked.
pub fn keeper() -> &'static Path {
    static KEEPER: OnceLock<PathBuf> = OnceLock::new();
    KEEPER.get_or_init(|| built(&["-p", "divergent-keeper"]))
}

pub fn built(what: &[&str]) -> PathBuf {
    let build = Command::new(env!("CARGO")).args(["build", "--locked", "--message-format=json"]).args(what).current_dir(env!("CARGO_MANIFEST_DIR")).output().unwrap();
    let said = String::from_utf8(build.stdout).unwrap();
    let built = said.lines().filter_map(|line| serde_json::from_str::<Value>(line).ok()).filter_map(|line| line["executable"].as_str().map(PathBuf::from)).last();
    built.unwrap_or_else(|| panic!("{}", String::from_utf8_lossy(&build.stderr)))
}

pub fn signal(pid: i32, name: &str) {
    assert!(Command::new("kill").args([&format!("-{name}"), &pid.to_string()]).status().unwrap().success());
}

pub fn runs(pid: i32) -> bool {
    // A process that ended and wasn't waited for yet counts as gone.
    let state = Command::new("ps").args(["-o", "stat=", "-p", &pid.to_string()]).output().unwrap();
    let state = String::from_utf8_lossy(&state.stdout).trim().to_owned();
    !state.is_empty() && !state.starts_with('Z')
}

pub fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("divergent-server-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_file(dir.with_extension("log"));
    dir
}

pub fn clean(data: &Path) {
    std::fs::remove_dir_all(data).unwrap();
    let _ = std::fs::remove_file(data.with_extension("log"));
}

/// Every file below a folder.
pub fn files(dir: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir).unwrap().flatten().flat_map(|entry| if entry.path().is_dir() { files(&entry.path()) } else { vec![entry.path()] }).collect()
}

/// Its ports are fixed, so the tests that run at the same time share one.
pub struct Derper(Child, #[allow(dead_code)] std::fs::File);

impl Derper {
    pub fn shared(flags: &[&str]) -> Arc<Derper> {
        static SHARED: Mutex<Weak<Derper>> = Mutex::new(Weak::new());
        let mut shared = SHARED.lock().unwrap_or_else(|failed| failed.into_inner());
        if let Some(derper) = shared.upgrade() {
            return derper;
        }
        let module = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ext/divergent-native/tailcat");
        let program = Path::new(env!("CARGO_TARGET_TMPDIR")).join("derper");
        assert!(Command::new("go").current_dir(module).args(["build", "-o"]).arg(&program).arg("tailscale.com/cmd/derper").status().unwrap().success());
        // Its ports are fixed, and the app's own tests use them too.
        let lock = std::fs::File::create(std::env::temp_dir().join("divergent-test-derper.lock")).unwrap();
        lock.lock().unwrap();
        let derper = Arc::new(Derper(Command::new(program).arg("-dev").args(flags).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap(), lock));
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

pub fn said(command: &mut Command) -> String {
    let done = command.output().unwrap();
    assert!(done.status.success(), "{}", String::from_utf8_lossy(&done.stderr));
    String::from_utf8(done.stdout).unwrap().trim().to_owned()
}

pub fn region() -> Value {
    json!({ "RegionID": 900, "RegionCode": "loop", "RegionName": "Loopback", "Nodes": [{ "Name": "900a", "RegionID": 900, "HostName": "127.0.0.1", "IPv4": "127.0.0.1", "IPv6": "none", "DERPPort": 3340, "STUNPort": 3478 }] })
}

/// An MCP server with one tool, for whoever has `Bearer t0k-good`. Resolves its port.
pub fn mcp_server() -> u16 {
    use std::io::{BufRead, BufReader, Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let mut from = BufReader::new(stream.try_clone().unwrap());
            let head: Vec<String> = from.by_ref().lines().map_while(Result::ok).take_while(|line| !line.is_empty()).map(|line| line.to_lowercase()).collect();
            let length = head.iter().find_map(|line| line.strip_prefix("content-length: ")).map_or(0, |length| length.parse().unwrap());
            let mut body = vec![0; length];
            from.read_exact(&mut body).unwrap();
            let asked: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
            let result = match asked["method"].as_str() {
                Some("initialize") => json!({ "protocolVersion": asked["params"]["protocolVersion"], "capabilities": { "tools": {} }, "serverInfo": { "name": "Lights", "version": "1" } }),
                Some("tools/list") => json!({ "tools": [{ "name": "lights_on", "description": "Turns the lights on", "inputSchema": { "type": "object", "properties": {} } }] }),
                _ => json!({}),
            };
            let (status, answer) = match () {
                () if !head.iter().any(|line| line == "authorization: bearer t0k-good") => ("401 Unauthorized", String::new()),
                () if asked["id"].is_null() => ("202 Accepted", String::new()),
                () => ("200 OK", json!({ "jsonrpc": "2.0", "id": asked["id"], "result": result }).to_string()),
            };
            let _ = write!(stream, "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{answer}", answer.len());
        }
    });
    port
}

/// An SSH server for this account alone, on a port of its own, that takes one key and runs nothing but `sh -s`.
pub struct Sshd {
    child: std::process::Child,
    pub dir: std::path::PathBuf,
}

impl Sshd {
    pub fn start(name: &str, port: u16, trusts: &str) -> Sshd {
        let dir = folder(name);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(Command::new("ssh-keygen").args(["-q", "-t", "ed25519", "-N", "", "-f"]).arg(dir.join("key")).status().unwrap().success());
        std::fs::write(dir.join("authorized"), trusts).unwrap();
        let at = |name: &str| dir.join(name).display().to_string();
        std::fs::write(dir.join("config"), format!("ListenAddress 127.0.0.1\nPort {port}\nHostKey {}\nAuthorizedKeysFile {}\nPidFile none\nStrictModes no\nUsePAM no\nPasswordAuthentication no\nKbdInteractiveAuthentication no\nPermitUserRC no\nForceCommand /bin/sh -s\n", at("key"), at("authorized"))).unwrap();
        // It starts itself again, so it takes its full path.
        let child = Command::new("/usr/sbin/sshd").args(["-D", "-f"]).arg(dir.join("config")).arg("-E").arg(dir.join("log")).spawn().expect("this test needs OpenSSH's server");
        wait_for(|| std::net::TcpStream::connect(("127.0.0.1", port)).ok());
        Sshd { child, dir }
    }

    pub fn fingerprint(&self) -> String {
        let shown = Command::new("ssh-keygen").arg("-lf").arg(self.dir.join("key.pub")).output().unwrap();
        String::from_utf8(shown.stdout).unwrap().split(' ').nth(1).unwrap().to_owned()
    }
}

impl Drop for Sshd {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}
