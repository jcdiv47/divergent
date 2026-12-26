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

/// One test at a time: derper's ports are fixed, and it asks one relay.
static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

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

    /// Set up, with the phone as its first device.
    fn set_up(name: &str, url: &str) -> Installed {
        let server = Installed::new(name);
        let (lines, mut asked) = server.ask(&["setup", "--relay", url, "--name", "Home"], TOKEN);
        server.join("phone", &next(&lines, "divergent://pair")).next(|message| message["type"] == "joined");
        assert!(asked.wait().unwrap().success());
        server
    }

    /// The one space's ID.
    fn space(&self) -> String {
        self.status().split_once("Administrator (").unwrap().1.split_once(')').unwrap().0.to_owned()
    }

    /// Resets the devices. Resolves the link for a new one, once the relay admits its keys.
    fn reset(&self) -> (String, Receiver<String>, Child) {
        let id = self.space();
        let (lines, asked) = self.ask(&["reset", &id], &id);
        (next(&lines, "divergent://recover"), lines, asked)
    }

    /// A new device with a new-device link, which waits for the recovery code.
    fn recover(&self, name: &str, link: &str) -> Server {
        said(self.device("new", name).arg(name));
        let mut new = Server::start(self.device("recover", name), &self.beside.join(format!("{name}.log")));
        writeln!(new.child.stdin.as_mut().unwrap(), "{link}").unwrap();
        new.next(|message| message["type"] == "code?");
        new
    }

    fn read(&self, device: &str, what: &str) -> String {
        std::fs::read_to_string(self.beside.join(device).join(what)).unwrap()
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
    let _one = ONE.lock().unwrap_or_else(|failed| failed.into_inner());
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

/// Types a line into a device, which answers with a message of this kind.
fn types(device: &mut Server, line: &str, kind: &str) -> Value {
    writeln!(device.child.stdin.as_mut().unwrap(), "{line}").unwrap();
    device.next(|message| message["type"] == kind)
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
fn a_recovery_code_brings_somebody_back_who_lost_every_device() {
    let _one = ONE.lock().unwrap_or_else(|failed| failed.into_inner());
    let (_relay, url, _runtime, _derper) = relay();
    let mut server = Installed::set_up("recovered", &url);
    let id = server.space();
    let mut phone = server.dial("phone");
    assert_eq!(phone.line("unlock")["ok"], true);
    assert!(phone.is_open());
    phone.save_note();
    let written_down = server.read("phone", "recovery");

    // Typed wrong, or for nobody, a reset changes nothing.
    assert!(server.refused(&["reset", &id], "yes").contains("Nothing was changed"));
    assert!(server.refused(&["reset", "nobody"], "nobody").contains("no such space"));
    assert!(phone.is_open());

    // The phone is stolen: it is out at once, before anybody has the code at hand.
    let (link, lines, mut asked) = server.reset();
    phone.next(|message| message["type"] == "removed");
    drop(phone);
    server.dial("phone").next(|message| message["type"] == "removed");
    let mut laptop = server.recover("laptop", &link);
    let mistyped = if written_down.starts_with('A') { written_down.replacen('A', "B", 1) } else { format!("A{}", &written_down[1..]) };
    assert!(types(&mut laptop, &mistyped, "wrong code")["error"].as_str().unwrap().contains("typing mistake"));
    let someone_elses = divergent_roster::recovery::RecoveryCode::new(divergent_roster::recovery::Whose::Person).unwrap().text();
    assert!(types(&mut laptop, &someone_elses, "wrong code")["error"].as_str().unwrap().contains("isn't the recovery code"));
    types(&mut laptop, &written_down.to_lowercase(), "joined");
    next(&lines, "Connected: laptop");
    assert!(asked.wait().unwrap().success());
    let mut laptop = server.dial("laptop");
    get_in(&mut laptop);
    assert!(laptop.has_note());
    // The phone knew the key, so the space has another, which the laptop was given.
    wait_for(|| (server.read("laptop", "space-key") != server.read("phone", "space-key")).then_some(()));

    // The laptop goes too, while the space is locked. The code still opens it, though it is older than the key.
    drop(laptop);
    server.kill();
    server.start();
    wait_for(|| server.status().contains(": locked").then_some(()));
    let (link, _lines, mut asked) = server.reset();
    let mut tablet = server.recover("tablet", &link);
    types(&mut tablet, &written_down, "joined");
    assert!(asked.wait().unwrap().success());
    let mut tablet = server.dial("tablet");
    assert!(!tablet.is_open());
    get_in(&mut tablet);
    assert!(tablet.has_note());

    // A new code ends the one before. Made while the space is locked, it opens nothing yet, so a reset would lose it all.
    assert_eq!(tablet.ask(json!({ "type": "lock" }))["ok"], true);
    drop(tablet);
    let mut tablet = server.dial("tablet");
    assert!(!tablet.is_open());
    // Only once it said hello does it know the list its change follows.
    assert_eq!(tablet.line("code")["ok"], true);
    let id = server.space();
    assert!(server.refused(&["reset", &id], &id).contains("Nothing was changed"));
    get_in(&mut tablet);
    let (link, _lines, mut asked) = server.reset();
    let mut watch = server.recover("watch", &link);
    types(&mut watch, &written_down, "wrong code");
    let newer = server.read("tablet", "recovery");
    types(&mut watch, &newer, "joined");
    assert!(asked.wait().unwrap().success());
    let mut watch = server.dial("watch");
    get_in(&mut watch);
    assert!(watch.has_note());

    // The code is nowhere on the server.
    drop((tablet, watch));
    server.kill();
    for file in files(&server.data).into_iter().chain(["log", "out"].map(|name| server.beside.join(name))) {
        let bytes = std::fs::read(&file).unwrap();
        for secret in [&written_down, &newer] {
            assert!(!bytes.windows(secret.len()).any(|part| part == secret.as_bytes()), "{}", file.display());
        }
    }
    let (data, beside) = (server.data.clone(), server.beside.clone());
    drop(server);
    std::fs::remove_dir_all(data).unwrap();
    std::fs::remove_dir_all(beside).unwrap();
}
