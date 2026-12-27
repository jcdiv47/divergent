//! The server as it runs: a process of its own on a folder, alone or under its keeper, spoken to over its input and output.

mod common;

use std::process::{Command, Stdio};

use base64::Engine;
use common::*;
use serde_json::{Value, json};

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
fn a_space_ends_with_its_keeper() {
    let data = folder("orphan");
    let server = Server::kept(&data);
    let space = server.space(0);
    signal(server.pid(), "KILL");
    wait_for(|| (!runs(space)).then_some(()));
    drop(server);
    // Nothing has the folder any more.
    let mut again = Server::alone(&data);
    assert!(!again.is_open());
    drop(again);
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

/// A model provider that takes only `sk-good`.
fn provider() -> String {
    use std::io::{BufRead, BufReader, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}/key", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let asked: Vec<String> = BufReader::new(stream.try_clone().unwrap()).lines().map_while(Result::ok).take_while(|line| !line.is_empty()).collect();
            let status = if asked.iter().any(|line| line.to_lowercase() == "authorization: bearer sk-good") { "200 OK" } else { "401 Unauthorized" };
            let _ = write!(stream, "HTTP/1.1 {status}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n");
        }
    });
    address
}

#[test]
fn a_model_key_is_tried_kept_sealed_and_removed() {
    let data = folder("model-key");
    let start = |provider: &str| {
        let mut command = command(&data);
        command.env("DIVERGENT_TEST_PROVIDER", provider);
        Server::start(command, &data.with_extension("log"))
    };
    let keyed = |server: &Server, keyed: serde_json::Value| drop(server.next(|message| message["type"] == "state" && message["keyed"] == keyed));
    let secret = |value: &str| json!({ "type": "secret", "service": "deepseek", "value": value });
    let there = provider();
    let mut server = start(&there);
    assert_eq!(server.ask(secret("sk-good"))["error"], "The space is locked.");
    assert_eq!(server.unlock(KEY)["ok"], true);
    assert!(server.is_open());
    assert!(server.ask(secret("sk-wrong"))["error"].as_str().unwrap().starts_with("DeepSeek didn't accept this key."));
    assert_eq!(server.ask(secret("sk-good"))["ok"], true);
    keyed(&server, json!(["deepseek"]));
    // A wrong one doesn't take its place.
    assert_eq!(server.ask(secret("sk-wrong"))["ok"], false);
    for file in files(&data).into_iter().chain([data.with_extension("log")]) {
        let bytes = std::fs::read(&file).unwrap();
        assert!(!bytes.windows(7).any(|part| part == b"sk-good" || part == b"sk-wron"), "{}", file.display());
    }
    drop(server);

    // It is there after a restart, also with no provider to be reached, and until it is removed.
    let mut server = start("http://127.0.0.1:1/key");
    assert_eq!(server.unlock(KEY)["ok"], true);
    server.send(json!({ "type": "hello" }));
    keyed(&server, json!(["deepseek"]));
    assert!(server.ask(secret("sk-good"))["error"].as_str().unwrap().starts_with("Your server can't reach DeepSeek"));
    assert_eq!(server.ask(json!({ "type": "secret", "service": "deepseek" }))["ok"], true);
    keyed(&server, json!([]));
    drop(server);
    clean(&data);
}

/// An MCP server with one tool, for whoever has `Bearer t0k-good`. Resolves its port.
fn mcp_server() -> u16 {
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

#[test]
fn an_mcp_server_at_home_is_used_once_it_is_open_and_has_its_token() {
    let data = folder("mcp");
    let port = mcp_server();
    let start = |open: &str| {
        let mut command = command(&data);
        command.env("DIVERGENT_DEV_HOME", open);
        let mut server = Server::start(command, &data.with_extension("log"));
        assert_eq!(server.unlock(KEY)["ok"], true);
        server
    };
    let becomes = |server: &mut Server, status: &str, token: bool| {
        wait_for(|| {
            server.send(json!({ "type": "hello" }));
            let mcp = server.next(|message| message["type"] == "state")["mcp"][0].clone();
            (mcp["status"] == status && mcp["hasToken"] == token).then_some(mcp)
        })
    };
    let address = format!("http://127.0.0.1:{port}/mcp");
    let save = |op: &str, address: &str| json!({ "type": "mcp-save", "op": op, "authenticated": true, "server": { "id": "lights01", "kind": "http", "name": "Lights", "url": address } });
    let token = |origin: &str, value: &str| json!({ "type": "secret", "service": "mcp-lights01", "origin": origin, "value": value });

    let mut server = start("");
    assert!(server.is_open());
    assert_eq!(server.ask(save("create", &address))["ok"], true);
    let closed = becomes(&mut server, "offline", false)["error"].to_string();
    assert!(closed.starts_with("\"127.0.0.1 is in your") && closed.contains(&format!("divergent-server open 127.0.0.1:{port}")), "{closed}");
    drop(server);

    let mut server = start(&format!("127.0.0.1:{port}"));
    assert!(server.is_open());
    becomes(&mut server, "refused", false);
    // Another token for the same address is tried by itself.
    for (value, status) in [("t0k-wrong", "refused"), ("t0k-good", "online")] {
        assert_eq!(server.ask(token(&address, value))["ok"], true);
        becomes(&mut server, status, true);
    }
    assert_eq!(becomes(&mut server, "online", true)["tools"], json!([{ "name": "lights_on", "title": null, "readOnly": false }]));
    // It is for that address: with another the token is gone.
    assert_eq!(server.ask(save("edit", &format!("http://localhost:{port}/mcp")))["ok"], true);
    becomes(&mut server, "offline", false);
    assert_eq!(server.ask(json!({ "type": "mcp-save", "op": "remove", "authenticated": true, "server": { "id": "lights01" } }))["ok"], true);
    server.next(|message| message["type"] == "state" && message["mcp"] == json!([]));
    drop(server);
    for file in files(&data).into_iter().chain([data.with_extension("log")]) {
        assert!(!std::fs::read(&file).unwrap().windows(4).any(|part| part == b"t0k-"), "{}", file.display());
    }
    clean(&data);
}

/// An SSH server for this account alone, on a port of its own, that takes one key and runs nothing but `sh -s`.
struct Sshd {
    child: std::process::Child,
    dir: std::path::PathBuf,
}

impl Sshd {
    fn start(name: &str, port: u16, trusts: &str) -> Sshd {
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

    fn fingerprint(&self) -> String {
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

#[test]
fn a_host_is_reached_with_the_spaces_key_and_only_while_it_shows_its_own() {
    let data = folder("ssh");
    // Below those the system gives out: nothing else may answer there while the host is away.
    let port = (0..).map(|n| 20_000 + ((std::process::id() + n) % 10_000) as u16).find(|port| std::net::TcpListener::bind(("127.0.0.1", *port)).is_ok()).unwrap();
    let start = |open: &str| {
        let mut command = command(&data);
        command.env("DIVERGENT_DEV_HOME", open);
        let mut server = Server::start(command, &data.with_extension("log"));
        assert_eq!(server.unlock(KEY)["ok"], true);
        assert!(server.is_open());
        server
    };
    let host = json!({ "id": "nas00001", "alias": "127.0.0.1", "user": std::env::var("USER").unwrap(), "port": port.to_string() });
    let look = json!({ "type": "ssh-look", "host": host });
    let test = json!({ "type": "ssh-test", "id": "nas00001" });

    // The space's key is there before any host is, and stays the same.
    let mut server = start("");
    let ours = |server: &mut Server| server.ask(json!({ "type": "ssh-look", "host": {} }))["result"]["publicKey"].as_str().unwrap().to_owned();
    let key = ours(&mut server);
    assert!(key.starts_with("ssh-ed25519 AAAA") && key.ends_with(" divergent"));
    assert!(server.ask(look.clone())["error"].as_str().unwrap().contains("is in your server's home network"));
    drop(server);

    let mut server = start(&format!("127.0.0.1:{port}"));
    assert_eq!(ours(&mut server), key);
    assert!(server.ask(look.clone())["error"].as_str().unwrap().contains("can't reach 127.0.0.1"));
    let sshd = Sshd::start("sshd", port, &key);
    let answer = server.ask(look.clone());
    assert_eq!(answer["ok"], true, "{answer}");
    let shown = answer["result"].clone();
    assert_eq!(shown["fingerprint"], sshd.fingerprint());

    // Nothing is saved without the key somebody saw.
    let save = |op: &str, host_key: &Value| {
        let mut host = host.clone();
        if !host_key.is_null() {
            host["hostKey"] = host_key.clone();
        }
        json!({ "type": "ssh-save", "op": op, "authenticated": true, "host": host })
    };
    assert_eq!(server.ask(save("create", &Value::Null))["ok"], false);
    assert_eq!(server.ask(save("create", &json!("ssh-ed25519 AAAA")))["ok"], false);
    assert_eq!(server.ask(save("create", &shown["hostKey"]))["ok"], true);
    let tested = server.ask(test.clone())["result"].clone();
    assert_eq!(tested["ok"], true, "{tested}");

    // Somebody else at that address, who would take any key: refused, until their key is trusted.
    drop(sshd);
    let other = Sshd::start("sshd-other", port, &key);
    let refused = server.ask(test.clone())["result"].to_string();
    assert!(refused.contains("ssh.hostKey"), "{refused}");
    assert!(!std::fs::read_to_string(other.dir.join("log")).unwrap().contains("Accepted"));
    let shown = server.ask(look)["result"].clone();
    assert_eq!(server.ask(save("edit", &shown["hostKey"]))["ok"], true);
    assert_eq!(server.ask(test.clone())["result"]["ok"], true);
    // Its account no longer has the space's key.
    std::fs::write(other.dir.join("authorized"), "").unwrap();
    assert!(server.ask(test)["result"].to_string().contains("ssh.refused"));
    drop((server, other));

    for file in files(&data).into_iter().chain([data.with_extension("log")]) {
        let bytes = std::fs::read(&file).unwrap();
        assert!(!bytes.windows(11).any(|part| part == b"ssh-ed25519"), "{}", file.display());
    }
    clean(&data);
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
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Duration;



    use super::*;
    use divergent_roster::versions;

    /// Tailscale's DERP server on this machine (`derper -dev`: plain HTTP on 3340, STUN on 3478), from the pinned module.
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
            let derper = Derper::shared(&[]);
            let data = folder(name);
            let beside = data.with_extension("tunnel");
            let _ = std::fs::remove_dir_all(&beside);
            std::fs::create_dir_all(&beside).unwrap();
            let site = Site { _derper: derper, data, beside, device: built(&["-p", "divergent-server", "--example", "device"]) };
            std::fs::write(site.beside.join("region"), region().to_string()).unwrap();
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

        fn command(&self) -> Command {
            let space = command(&self.data);
            let mut kept = Command::new(keeper());
            kept.arg(space.get_program()).args(space.get_args()).arg("--tunnel").arg(self.beside.join("tunnel")).env("TS_DEBUG_USE_DERP_HTTP", "1");
            without_keys(&mut kept);
            kept
        }

        fn start(&self) -> Server {
            Server::start(self.command(), &self.data.with_extension("log"))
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
        // One that speaks only versions to come hears which there are, and nothing else.
        phone.send(json!({ "type": "hello", "versions": [8, 9] }));
        phone.send(json!({ "type": "notes", "botId": "jarvis", "requestId": "late" }));
        let told = phone.next(|message| message["type"] == "outdated" || message["requestId"] == "late");
        assert_eq!(told, json!({ "type": "outdated", "versions": versions::ours() }));
        gone(&mut phone);
        let mut phone = dial("phone");
        phone.send(json!({ "type": "hello", "versions": [1, 9] }));
        assert_eq!(phone.next(|message| message["type"] == "welcome")["version"], versions::NEWEST);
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

        // A persona too, while a bot's name, what the space used and its other settings need no signature.
        let persona = json!({ "type": "bot-save", "op": "edit", "botId": "jarvis", "persona": "Use metric units" });
        assert!(phone.ask(persona.clone())["error"].as_str().unwrap().contains("needs Face ID"));
        assert_eq!(phone.line(&format!("sign {persona}"))["ok"], true);
        for plain in [json!({ "type": "bot-save", "op": "edit", "botId": "jarvis", "name": "Friday" }), json!({ "type": "preferences", "tiers": { "fast": null } }), json!({ "type": "usage" }), json!({ "type": "skills" }), json!({ "type": "vault" })] {
            assert_eq!(phone.ask(plain.clone())["ok"], true, "{plain}");
        }
        let unknown = json!({ "type": "preferences", "tiers": { "fast": { "provider": "openai", "modelId": "nothing" } } });
        assert!(phone.ask(unknown).to_string().contains("noModel"));

        // As does a key, which the agent never sees, and only by itself.
        let key = json!({ "type": "secret", "service": "brave", "value": "BSA-to-look-for" });
        assert!(phone.ask(key.clone())["error"].as_str().unwrap().contains("needs Face ID"));
        assert_eq!(phone.ask(json!({ "type": "bot-request", "botId": "jarvis", "command": key }))["error"], "That isn't available from a device.");
        assert_eq!(phone.line(&format!("sign {key}"))["ok"], true);

        // So does an MCP server, and its token.
        let docs = json!({ "type": "mcp-save", "op": "create", "server": { "id": "docs0001", "kind": "http", "name": "Docs", "url": "https://docs.invalid/mcp" } });
        let token = json!({ "type": "secret", "service": "mcp-docs0001", "origin": "https://docs.invalid", "value": "Token to-look-for" });
        for change in [docs, token] {
            assert!(phone.ask(change.clone())["error"].as_str().unwrap().contains("needs Face ID"));
            assert_eq!(phone.line(&format!("sign {change}"))["ok"], true);
        }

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
        assert!(!kept().contains(r#""devices":{}"#));
        let mut watch = site.dial("watch");
        assert!(!watch.is_open());
        assert!(used(&mut watch));
        assert!(watch.is_open() && watch.has_note());
        assert!(kept().contains(r#""devices":{}"#), "{}", kept());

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
    fn a_device_that_does_not_hear_is_told_sealed_through_the_relay() {
        let site = Site::new("notices");
        let file = |name: &str| std::fs::read_to_string(site.beside.join("phone").join(name)).unwrap();
        let id = serde_json::from_str::<Value>(&file("public")).unwrap()["id"].as_str().unwrap().to_owned();
        let private = base64::engine::general_purpose::STANDARD.decode(file("notification")).unwrap();
        let start = || {
            let mut command = site.command();
            command.env("DIVERGENT_DEV_LOCKED_AFTER", "1");
            Server::start(command, &site.data.with_extension("log"))
        };
        let pushed = |server: &Server| server.next(|message| message["type"] == "push" && message["sealed"].is_string());
        let open = |push: &Value| {
            let roster: Vec<Value> = serde_json::from_slice(&std::fs::read(site.data.join("roster.json")).unwrap()).unwrap();
            let roster = divergent_roster::Roster::from_entries(&roster).unwrap();
            let text = divergent_roster::seal::open_notice(push["sealed"].as_str().unwrap(), roster.space(), &id, &private).expect("it is for the phone");
            serde_json::from_slice::<Value>(&text).unwrap()
        };
        let address = "ab".repeat(32);

        // It hears that the space waits over its tunnel, says so, and nothing goes to the relay until it is seen to.
        let server = start();
        let mut phone = site.dial("phone");
        assert!(!phone.is_open());
        assert_eq!(phone.ask(json!({ "type": "push", "address": "no address" }))["ok"], false);
        assert_eq!(phone.ask(json!({ "type": "push", "address": address }))["ok"], true);
        assert_eq!(server.next(|message| message["type"] == "push"), json!({ "type": "push", "address": address }));
        assert_eq!(phone.unlock(KEY)["ok"], true);
        assert!(phone.is_open());
        drop((phone, server));

        // Not connected: at once, and only the phone can read it.
        let server = start();
        let push = pushed(&server);
        assert_eq!((&push["address"], &push["item"]), (&json!(address), &json!("locked")));
        let told = open(&push);
        assert_eq!(told["kind"], "locked");
        // Unlocked: what told of it goes again, there and at the relay.
        let mut phone = site.dial("phone");
        assert!(!phone.is_open());
        assert_eq!(phone.unlock(KEY)["ok"], true);
        let seen = pushed(&server);
        assert_eq!((&seen["replaces"], &open(&seen)["kind"]), (&json!(["locked"]), &json!("seen")));
        drop((phone, server));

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
