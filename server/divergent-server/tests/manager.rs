//! A server as somebody sets one up: the manager, its relay with a DERP server that admits registered keys only, and the
//! devices that come through it.
#![cfg(feature = "tunnel")]

mod common;

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;

use common::*;
use serde_json::{Value, json};

const TOKEN: &str = "a-relay-token-to-look-for";

/// The relay, and derper beside it, which asks it about every key.
fn relay() -> (Arc<divergent_relay::Relay>, String, tokio::runtime::Runtime, Arc<Derper>) {
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let mut relay = divergent_relay::Relay::new(divergent_relay::Mailbox::in_memory(), TOKEN.into(), Box::new(divergent_relay::now));
    relay.tunnel = divergent_relay::tunnel::Tunnel::new(Some(divergent_relay::tunnel::Derp::borrowed(region()).unwrap()), None);
    let relay = Arc::new(relay);
    let app = divergent_relay::router(relay.clone()).into_make_service_with_connect_info::<std::net::SocketAddr>();
    let listener = runtime.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    runtime.spawn(async move { axum::serve(listener, app).await.unwrap() });
    let derper = Derper::shared(&[&format!("--verify-client-url={url}/derp/admit"), "--verify-client-url-fail-open=false"]);
    (relay, url, runtime, derper)
}

struct Installed {
    data: PathBuf,
    beside: PathBuf,
    device: PathBuf,
    manager: Option<Child>,
}

impl Installed {
    fn new(name: &str) -> Installed {
        keeper();
        let data = folder(name);
        let beside = data.with_extension("beside");
        let _ = std::fs::remove_dir_all(&beside);
        std::fs::create_dir_all(&beside).unwrap();
        std::fs::write(beside.join("key"), [5; 32]).unwrap();
        let mut installed = Installed { data, beside, device: built(&["-p", "divergent-server", "--example", "device"]), manager: None };
        installed.start();
        installed
    }

    fn socket(&self) -> PathBuf {
        self.beside.join("socket")
    }

    fn start(&mut self) {
        let mut command = Command::new(env!("CARGO_BIN_EXE_divergent-server"));
        command.args(["manage", "--launcher", "direct", "--data"]).arg(&self.data).arg("--key").arg(self.beside.join("key")).arg("--socket").arg(self.socket());
        without_keys(&mut command);
        let log = std::fs::File::options().create(true).append(true).open(self.beside.join("log")).unwrap();
        // Its output has to stay empty.
        let out = std::fs::File::options().create(true).append(true).open(self.beside.join("out")).unwrap();
        let _ = std::fs::remove_file(self.socket());
        self.manager = Some(command.env("TS_DEBUG_USE_DERP_HTTP", "1").stdin(Stdio::null()).stdout(out).stderr(log).spawn().unwrap());
        wait_for(|| self.socket().exists().then_some(()));
    }

    fn kill(&mut self) {
        if let Some(mut manager) = self.manager.take() {
            let _ = manager.kill();
            let _ = manager.wait();
        }
    }

    /// Runs one of the commands an administrator types. Resolves its lines as they come, and its status.
    fn ask(&self, arguments: &[&str], typed: &str) -> (Receiver<String>, Child) {
        let mut child = Command::new(env!("CARGO_BIN_EXE_divergent-server")).args(arguments).arg("--socket").arg(self.socket()).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        writeln!(child.stdin.take().unwrap(), "{typed}").unwrap();
        let (sender, lines) = channel();
        let out = BufReader::new(child.stdout.take().unwrap());
        std::thread::spawn(move || out.lines().map_while(Result::ok).for_each(|line| drop(sender.send(line))));
        (lines, child)
    }

    fn refused(&self, arguments: &[&str], typed: &str) -> String {
        let done = self.ask(arguments, typed).1.wait_with_output().unwrap();
        assert_eq!(done.status.code(), Some(2));
        String::from_utf8(done.stderr).unwrap()
    }

    fn status(&self) -> String {
        self.ask(&["status"], "").0.iter().collect::<Vec<_>>().join("\n")
    }

    fn device(&self, what: &str, name: &str) -> Command {
        let mut command = Command::new(&self.device);
        command.arg(what).arg(self.beside.join(name)).env("TS_DEBUG_USE_DERP_HTTP", "1");
        command
    }

    fn join(&self, name: &str, link: &str) -> Server {
        said(self.device("new", name).arg(name));
        let mut new = Server::start(self.device("join", name), &self.beside.join(format!("{name}.log")));
        writeln!(new.child.stdin.as_mut().unwrap(), "{link}").unwrap();
        new
    }

    fn dial(&self, name: &str) -> Server {
        let mut command = self.device("dial", name);
        command.arg(self.beside.join(name).join("address"));
        Server::start(command, &self.beside.join(format!("{name}.log")))
    }
}

impl Drop for Installed {
    fn drop(&mut self) {
        self.kill();
    }
}

fn next(lines: &Receiver<String>, begins: &str) -> String {
    loop {
        let line = lines.recv_timeout(Duration::from_secs(20)).expect("the command went silent");
        if line.starts_with(begins) {
            return line;
        }
    }
}

#[test]
fn a_server_is_set_up_and_its_first_device_and_the_next_come_through_the_relay() {
    let (relay, url, _runtime, _derper) = relay();
    let mut server = Installed::new("installed");
    assert!(server.refused(&["pair"], "").contains("Set the server up first"));
    let setup = ["setup", "--relay", &url, "--name", "Home"];
    assert!(server.refused(&setup, "wrong").contains("token"));
    assert!(server.refused(&["setup", "--relay", "http://relay.example.com", "--name", "Home"], TOKEN).contains("https://"));

    let (lines, mut asked) = server.ask(&setup, TOKEN);
    let link = next(&lines, "divergent://pair");
    let phone = server.join("phone", &link);
    phone.next(|message| message["type"] == "joined");
    next(&lines, "Connected: phone");
    assert!(asked.wait().unwrap().success());
    // Once, and only for a space without a device.
    assert!(server.refused(&setup, TOKEN).contains("already"));
    assert!(server.refused(&["pair"], "").contains("already"));

    let mut phone = server.dial("phone");
    assert!(!phone.is_open());
    assert_eq!(phone.line("unlock")["ok"], true);
    assert!(phone.is_open());
    phone.save_note();
    wait_for(|| server.status().contains("unlocked, 1 devices, 1 connected").then_some(()));
    assert!(server.status().contains("Relay: http://127.0.0.1") && server.status().contains(", ok"));

    // The phone adds another, whose one-time keys the relay has to learn too.
    writeln!(phone.child.stdin.as_mut().unwrap(), "pair").unwrap();
    let link = phone.next(|message| message["type"] == "link")["link"].as_str().unwrap().to_owned();
    let tablet = server.join("tablet", &link);
    phone.next(|message| message["type"] == "digits");
    assert_eq!(phone.line("yes")["ok"], true);
    tablet.next(|message| message["type"] == "joined");
    let mut tablet = server.dial("tablet");
    assert!(tablet.is_open() && tablet.has_note());
    // Those of the code go again: what stays is the space's and its devices'.
    let (beside, data) = (server.beside.clone(), server.data.clone());
    let public = |name: &str| serde_json::from_slice::<Value>(&std::fs::read(beside.join(name).join("public")).unwrap()).unwrap()["tunnelKey"].as_str().unwrap().to_owned();
    let kept = || serde_json::from_slice::<Value>(&std::fs::read(data.join("server.json")).unwrap()).unwrap()["people"][0]["keys"].as_array().unwrap().clone();
    wait_for(|| (kept().len() == 3).then_some(()));
    for name in ["phone", "tablet"] {
        assert!(relay.tunnel.admits(&public(name)) && kept().contains(&json!(public(name))));
    }

    // The relay lost what it knew, as one that was set up again: a manager that starts tells it.
    drop((phone, tablet));
    server.kill();
    relay.tunnel.register(&[]).unwrap();
    server.start();
    wait_for(|| relay.tunnel.admits(&public("phone")).then_some(()));
    let mut phone = server.dial("phone");
    assert!(!phone.is_open(), "in development the spaces end with the manager");
    assert_eq!(phone.line("unlock")["ok"], true);
    assert!(phone.is_open() && phone.has_note());

    // Nothing of what is in the space, nor the relay's token, is anywhere the machine's owner could read by looking.
    drop(phone);
    server.kill();
    let key = std::fs::read_to_string(server.beside.join("phone/space-key")).unwrap();
    for file in files(&server.data).into_iter().chain(["log", "out"].map(|name| server.beside.join(name))) {
        let bytes = std::fs::read(&file).unwrap();
        for secret in [TOKEN, &key, "ryokan", "Kyoto", "privkey:"] {
            assert!(!bytes.windows(secret.len()).any(|part| part == secret.as_bytes()), "{secret} in {}", file.display());
        }
    }
    assert_eq!(std::fs::read(server.beside.join("out")).unwrap(), b"");
    drop(server);
    std::fs::remove_dir_all(data).unwrap();
    std::fs::remove_dir_all(beside).unwrap();
}
