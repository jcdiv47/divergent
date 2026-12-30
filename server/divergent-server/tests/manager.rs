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

    // An address at home is open once the administrator says so, and to which space.
    assert!(server.refused(&["open", "nas.local"], "").contains("with its port") && server.refused(&["close", "nas.local:80"], "").contains("isn't open"));
    assert!(server.refused(&["open", "nas.local:80", "--space", "s0"], "").contains("no such space"));
    let done = |arguments: &[&str]| server.ask(arguments, "").0.iter().collect::<Vec<_>>().join("\n");
    assert!(done(&["open", "NAS.local:80", "--space", &server.space()]).contains("Open at home: nas.local:80"));
    assert!(done(&["open", "192.168.1.9:8123"]).contains("nas.local:80, 192.168.1.9:8123"));
    assert!(!done(&["close", "nas.local:80"]).contains("nas.local"));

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

/// Turns backups on. Resolves the server recovery code.
fn back_up(server: &Installed, folder: &std::path::Path) -> String {
    let mut child = Command::new(env!("CARGO_BIN_EXE_divergent-server")).args(["backup", "--folder"]).arg(folder).arg("--socket").arg(server.socket()).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let mut out = BufReader::new(child.stdout.take().unwrap()).lines().map_while(Result::ok);
    let code = out.find(|line| line.starts_with("    ")).unwrap().trim().to_owned();
    writeln!(child.stdin.as_mut().unwrap(), "{}", &code[code.len() - 4..].to_lowercase()).unwrap();
    let rest: Vec<String> = out.collect();
    assert!(child.wait().unwrap().success() && rest.iter().any(|line| line.contains("Backups in")), "{rest:?}");
    code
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
    let resets = || {
        let kept: Value = serde_json::from_slice(&std::fs::read(server.data.join("server.json")).unwrap()).unwrap();
        kept["log"].as_array().unwrap().iter().filter(|entry| entry["what"] == "reset").count()
    };
    assert_eq!(resets(), 2);
    assert!(server.refused(&["reset", &id], &id).contains("Nothing was changed"));
    assert_eq!(resets(), 2, "one that was refused isn't in the log");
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

#[test]
fn a_server_is_backed_up_every_night_and_comes_back_on_another_machine() {
    let _one = ONE.lock().unwrap_or_else(|failed| failed.into_inner());
    let (relay, url, _runtime, _derper) = relay();
    let mut server = Installed::set_up("backed-up", &url);
    let id = server.space();
    let mut phone = server.dial("phone");
    assert_eq!(phone.line("unlock")["ok"], true);
    assert!(phone.is_open());
    phone.save_note();
    let folder = server.beside.join("backups");

    // Never among somebody's files, and a code that wasn't written down doesn't count.
    let ask = |server: &Installed, what: &[&str], typed: &str| server.refused(what, typed);
    assert!(ask(&server, &["backup"], "").contains("Choose a folder"));
    assert!(ask(&server, &["backup", "--folder", server.beside.to_str().unwrap()], "").contains("something else"));
    assert!(ask(&server, &["backup", "--folder", folder.to_str().unwrap()], "no").contains("begin again"));
    assert!(server.status().contains("Backups: off"));
    // The administrator's page comes back too.
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    assert!(server.ask(&["web", "--port", &port.to_string()], "a long password\na long password").1.wait().unwrap().success());
    let code = back_up(&server, &folder);
    let copies = |what: &str| std::fs::read_dir(folder.join(what)).into_iter().flatten().flatten().map(|entry| entry.path()).collect::<Vec<_>>();
    assert_eq!((copies("server").len(), copies(&id).len()), (1, 1));
    assert!(phone.has_note());

    // A tablet joins and leaves again, so the key in that backup is one the phone had before.
    let link = types(&mut phone, "pair", "link")["link"].as_str().unwrap().to_owned();
    let tablet = server.join("tablet", &link);
    phone.next(|message| message["type"] == "digits");
    assert_eq!(phone.line("yes")["ok"], true);
    tablet.next(|message| message["type"] == "joined");
    let tablet_id = serde_json::from_str::<Value>(&server.read("tablet", "public")).unwrap()["id"].as_str().unwrap().to_owned();
    let before = server.read("phone", "space-key");
    assert_eq!(phone.line(&format!("remove {tablet_id}"))["ok"], true);
    wait_for(|| (server.read("phone", "space-key") != before).then_some(()));

    // The next night comes, with the space locked. What was there is replaced only by a whole copy.
    let old = std::fs::read(&copies(&id)[0]).unwrap();
    drop(phone);
    server.kill();
    let list = server.data.join("server.json");
    let mut kept: Value = serde_json::from_slice(&std::fs::read(&list).unwrap()).unwrap();
    kept["people"][0]["backup"]["night"] = json!("2026-01-01");
    kept["backup"]["night"] = json!("2026-01-01");
    std::fs::write(&list, kept.to_string()).unwrap();
    server.start();
    wait_for(|| (std::fs::read(&copies(&id)[0]).unwrap() != old).then_some(()));
    // By hand too; and without the folder it says so and makes no other.
    assert!(server.ask(&["backup"], "").1.wait().unwrap().success());
    // Also when the manager has just started and the space isn't there yet, as after choosing a folder.
    server.kill();
    server.start();
    let (lines, mut asked) = server.ask(&["backup"], "");
    assert!(asked.wait().unwrap().success(), "{:?}", lines.iter().collect::<Vec<_>>());
    let away = server.beside.join("away");
    std::fs::rename(&folder, &away).unwrap();
    std::fs::create_dir(&folder).unwrap();
    assert!(server.refused(&["backup"], "").contains("Not everything"));
    assert!(server.status().contains("The latest failed: The backup folder isn't there"));
    assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 0);
    std::fs::remove_dir(&folder).unwrap();
    std::fs::rename(&away, &folder).unwrap();
    // The one from before the tablet left is what the other machine gets.
    std::fs::write(&copies(&id)[0], &old).unwrap();

    // Nothing in the folder can be read, by whoever has it.
    let secrets = [TOKEN.to_owned(), code.clone(), before.clone(), server.read("phone", "space-key"), server.read("phone", "recovery"), "ryokan".into(), "privkey:".into()];
    for file in files(&folder) {
        let bytes = std::fs::read(&file).unwrap();
        for secret in &secrets {
            assert!(!bytes.windows(secret.len()).any(|part| part == secret.as_bytes()), "{secret} in {}", file.display());
        }
    }

    // The machine is lost. Another one becomes the server, with the relay's help and the code.
    server.kill();
    relay.tunnel.register(&[]).unwrap();
    let mut other = Installed::new("came-back");
    let restore = ["restore", "--folder", folder.to_str().unwrap()];
    assert!(other.refused(&restore, &server.read("phone", "recovery")).contains("a person's recovery code"));
    let wrong = divergent_roster::recovery::RecoveryCode::new(divergent_roster::recovery::Whose::Server).unwrap().text();
    assert!(other.refused(&restore, &wrong).contains("doesn't open"));
    let (_lines, mut done) = other.ask(&restore, &code);
    assert!(done.wait().unwrap().success());
    assert!(std::net::TcpStream::connect(("127.0.0.1", port)).is_ok());
    assert!(other.refused(&restore, &code).contains("set up already"));
    wait_for(|| other.status().contains(": locked").then_some(()));

    let latest = server.read("phone", "space-key");
    // The phone finds it where it was, tells it that the tablet left, and opens it with the key it had then.
    let mut phone = server.dial("phone");
    assert!(!phone.is_open());
    phone.next(|message| message["requestId"] == "catch-up" && message["ok"] == true);
    assert_eq!(phone.line("unlock")["ok"], false);
    assert_eq!(phone.line("before")["ok"], true);
    assert!(phone.is_open() && phone.has_note());
    // That key is one the tablet knows, so the space got another.
    wait_for(|| {
        let now = server.read("phone", "space-key");
        (now != before && now != latest).then_some(())
    });
    server.dial("tablet").next(|message| message["type"] == "removed");
    assert!(!files(&other.data).iter().any(|file| file.ends_with("restored")));

    // The old machine comes back to life. The phone doesn't speak to it.
    drop(phone);
    other.kill();
    server.start();
    wait_for(|| server.status().contains(": locked").then_some(()));
    let mut phone = server.dial("phone");
    phone.send(json!({ "type": "hello" }));
    assert_eq!(wait_for(|| phone.child.try_wait().unwrap()).code(), Some(4));

    drop(phone);
    for mut gone in [server, other] {
        gone.kill();
        std::fs::remove_dir_all(&gone.data).unwrap();
        std::fs::remove_dir_all(&gone.beside).unwrap();
    }
}

/// Sends a webhook to a port of this machine. Resolves the status, and what was said with it.
fn hook(port: u16, path: &str, key: &str, id: &str, body: &str) -> (u16, Value) {
    let source = path.rsplit('/').next().unwrap();
    let mac = divergent_host::webhook::hmac_sha256(key.as_bytes(), format!("{source}\n{id}\n{body}").as_bytes());
    let mac: String = mac.iter().map(|byte| format!("{byte:02x}")).collect();
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(stream, "POST {path} HTTP/1.1\r\nX-Delivery-ID: {id}\r\nX-Signature: sha256={mac}\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    let said = std::io::read_to_string(stream).unwrap();
    let (head, body) = said.split_once("\r\n\r\n").unwrap();
    (head.split(' ').nth(1).unwrap().parse().unwrap(), serde_json::from_str(body).unwrap())
}

#[test]
fn a_webhook_reaches_the_space_whose_key_signed_it() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let (_relay, url, _runtime, _derper) = relay();
    let mut server = Installed::set_up("hooks", &url);
    let mut phone = server.dial("phone");
    get_in(&mut phone);
    let set = |phone: &mut Server, on: bool, id: &str| types(phone, &format!("sign {}", json!({ "type": "webhooks-set", "on": on, "requestId": format!("{}-{id}", std::time::UNIX_EPOCH.elapsed().unwrap().as_millis()) })), "reply");

    // Only once the administrator chose a port, and only for somebody who authenticated.
    let shown = |phone: &mut Server| {
        phone.send(json!({ "type": "hello" }));
        phone.next(|message| message["type"] == "state")["webhooks"].clone()
    };
    assert_eq!(shown(&mut phone), Value::Null);
    assert_eq!(set(&mut phone, true, "early")["ok"], false);
    assert!(server.refused(&["webhooks", "--port", "80"], "").contains("1024"));
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let said: Vec<String> = server.ask(&["webhooks", "--port", &port.to_string()], "").0.iter().collect();
    assert!(said.iter().any(|line| line.contains(&format!("127.0.0.1:{port}/hooks/"))), "{said:?}");
    let status = wait_for(|| Some(shown(&mut phone)).filter(|status| status["port"] == port));
    assert_eq!(status, json!({ "port": port, "space": server.space(), "on": false }));
    let path = format!("/hooks/{}/ci", server.space());
    assert_eq!(hook(port, &path, "", "a", "{}").0, 503);
    assert_eq!(phone.ask(json!({ "type": "webhooks-set", "on": true }))["ok"], false);
    let key = set(&mut phone, true, "on")["result"]["key"].as_str().unwrap().to_owned();
    assert_eq!(key.len(), 64);
    assert_eq!(wait_for(|| Some(shown(&mut phone)["on"].clone()).filter(|on| *on == true)), json!(true));

    // Nothing waits for it, which the sender is told.
    assert_eq!(hook(port, &path, &key, "a", "{\"status\":\"failed\"}"), (200, json!({ "routines": [] })));
    assert_eq!(hook(port, &path, &key, "a", "{\"status\":\"passed\"}").0, 409);
    assert_eq!(hook(port, &path, "another", "b", "{}").0, 401);
    assert_eq!(hook(port, &path, &key, "b", "[]").0, 400);
    assert_eq!(hook(port, "/hooks/s0000000000/ci", &key, "b", "{}").0, 404);

    // It holds after a restart. A locked space can't say whether it is good.
    server.kill();
    server.start();
    wait_for(|| server.status().contains(": locked").then_some(()));
    assert_eq!(hook(port, &path, &key, "c", "{}").0, 503);
    let mut phone = server.dial("phone");
    get_in(&mut phone);
    assert_eq!(wait_for(|| Some(hook(port, &path, &key, "c", "{}")).filter(|(status, _)| *status != 503)).0, 200);

    // Off ends the key, and a new one is another.
    assert_eq!(set(&mut phone, false, "off")["ok"], true);
    assert_eq!(hook(port, &path, &key, "d", "{}").0, 503);
    assert_ne!(set(&mut phone, true, "again")["result"]["key"], json!(key));
    assert_eq!(hook(port, &path, &key, "d", "{}").0, 401);
    assert!(!server.ask(&["webhooks", "--off"], "").0.iter().any(|line| line.starts_with("Webhooks")));
    wait_for(|| std::net::TcpStream::connect(("127.0.0.1", port)).is_err().then_some(()));

    drop(phone);
    server.kill();
    std::fs::remove_dir_all(&server.data).unwrap();
    std::fs::remove_dir_all(&server.beside).unwrap();
}

/// The administrator's page, as the script in it asks.
struct Page<'a> {
    runtime: &'a tokio::runtime::Runtime,
    port: u16,
    token: String,
}

impl Page<'_> {
    fn call(&self, path: &str, body: Option<Value>) -> (u16, Value) {
        let url = format!("http://127.0.0.1:{}/api/{path}", self.port);
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let request = match &body {
            Some(body) => client.post(url).header("content-type", "application/json").body(body.to_string()),
            None => client.get(url),
        };
        self.runtime.block_on(async {
            let answer = request.header("authorization", format!("Bearer {}", self.token)).send().await.unwrap();
            (answer.status().as_u16(), serde_json::from_str(&answer.text().await.unwrap()).unwrap_or_default())
        })
    }

    fn done(&self, path: &str, body: Value) -> Value {
        let (status, said) = self.call(path, Some(body));
        assert_eq!(status, 200, "{path}: {said}");
        said
    }

    fn status(&self) -> Value {
        let (status, said) = self.call("status", None);
        assert_eq!(status, 200, "{said}");
        said
    }

    fn person(&self, name: &str) -> Value {
        self.status()["people"].as_array().unwrap().iter().find(|person| person["name"] == name).cloned().unwrap_or_default()
    }

    /// Once the relay admits its keys.
    fn link(&self) -> String {
        wait_for(|| {
            let link = self.status()["link"].take();
            assert_ne!(link["state"], "failed", "{link}");
            link["link"].as_str().map(str::to_owned)
        })
    }
}

#[test]
fn the_administrator_adds_and_removes_people_on_a_page() {
    let _one = ONE.lock().unwrap_or_else(|failed| failed.into_inner());
    const PASSWORD: &str = "a password to look for";
    let (relay, url, runtime, _derper) = relay();
    let mut server = Installed::set_up("page", &url);
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let given = port.to_string();
    let twice = |password: &str| format!("{password}\n{password}");
    let refused = server.refused(&["web", "--port", "80"], "");
    assert!(refused.contains("from 1024") && !refused.contains("password"), "{refused}");
    assert!(server.refused(&["web", "--port", &given], &twice("short")).contains("12 to"));
    assert!(server.refused(&["web", "--port", &given], &format!("{PASSWORD}\nanother password")).contains("aren't the same"));
    assert!(server.ask(&["web", "--port", &given], &twice(PASSWORD)).1.wait().unwrap().success());
    assert!(server.status().contains(&format!("page: http://127.0.0.1:{port}")));

    // Nothing without the password, and it isn't said twice what was wrong.
    let mut page = Page { runtime: &runtime, port, token: String::new() };
    for (path, body) in [("status", None), ("people", Some(json!({ "name": "Eve" }))), ("people/change", Some(json!({}))), ("link", Some(json!({}))), ("link/end", Some(json!({}))), ("logout", Some(json!({})))] {
        assert_eq!(page.call(path, body).0, 401, "{path}");
    }
    assert_eq!(page.call("login", Some(json!({ "password": "a wrong password" }))).0, 403);
    page.token = page.done("login", json!({ "password": PASSWORD }))["token"].as_str().unwrap().to_owned();

    // The administrator stays.
    let own = page.status()["people"][0].clone();
    assert_eq!(own["administrator"], true);
    for what in ["suspend", "remove", "erase"] {
        assert_eq!(page.call("people/change", Some(json!({ "id": own["id"], "do": what, "password": PASSWORD }))).0, 409);
    }
    assert_eq!(page.call("people/change", Some(json!({ "id": "s0", "do": "suspend" }))).0, 409);

    // Somebody new joins with the link, and has a space of their own.
    assert_eq!(page.call("people", Some(json!({ "name": " " }))).0, 409);
    page.done("people", json!({ "name": "Ada" }));
    let ada = page.person("Ada")["id"].as_str().unwrap().to_owned();
    server.join("ada", &page.link()).next(|message| message["type"] == "joined");
    wait_for(|| (page.status()["link"]["state"] == "joined").then_some(()));
    assert!(page.done("link/end", json!({}))["link"].is_null());
    let mut device = server.dial("ada");
    assert_eq!(device.line("unlock")["ok"], true);
    assert!(device.is_open() && !device.has_note());
    device.save_note();
    let key = serde_json::from_str::<Value>(&server.read("ada", "public")).unwrap()["tunnelKey"].as_str().unwrap().to_owned();
    assert!(relay.tunnel.admits(&key));
    // Who has a device adds others on it, and nobody else does.
    page.done("link", json!({ "id": ada }));
    wait_for(|| (page.status()["link"]["state"] == "failed").then_some(()));
    page.done("link/end", json!({}));

    // Suspended, the space ends and the relay turns its device away, also after the manager started again.
    page.done("people/change", json!({ "id": ada, "do": "suspend" }));
    drop(device);
    wait_for(|| (!relay.tunnel.admits(&key)).then_some(()));
    assert_eq!((page.person("Ada")["state"].as_str(), page.person("Ada")["running"].as_bool()), (Some("suspended"), Some(false)));
    assert_eq!(page.call("link", Some(json!({ "id": ada, "reset": true, "password": "no" }))).0, 403);
    server.kill();
    server.start();
    wait_for(|| std::net::TcpStream::connect(("127.0.0.1", port)).ok());
    assert_eq!(page.call("status", None).0, 401, "sessions end with the manager");
    page.token = page.done("login", json!({ "password": PASSWORD }))["token"].as_str().unwrap().to_owned();
    wait_for(|| (page.status()["people"][0]["running"] == true).then_some(()));
    assert_eq!(page.person("Ada")["running"], false);
    page.done("people/change", json!({ "id": ada, "do": "resume" }));
    wait_for(|| relay.tunnel.admits(&key).then_some(()));
    let mut device = server.dial("ada");
    assert_eq!(device.line("unlock")["ok"], true);
    assert!(device.is_open() && device.has_note());

    // Removed, which takes the password, everything is still there and comes back.
    let space = server.data.join("spaces").join(&ada);
    assert_eq!(page.call("people/change", Some(json!({ "id": ada, "do": "remove" }))).0, 403);
    assert_eq!(page.call("people/change", Some(json!({ "id": ada, "do": "erase", "password": PASSWORD }))).0, 409, "not before it was removed");
    page.done("people/change", json!({ "id": ada, "do": "remove", "password": PASSWORD }));
    drop(device);
    assert!(page.person("Ada")["erasedAt"].as_u64().is_some() && !files(&space).is_empty());
    page.done("people/change", json!({ "id": ada, "do": "restore" }));
    wait_for(|| (page.person("Ada")["health"]["devices"] == 1).then_some(()));
    let mut device = server.dial("ada");
    assert_eq!(device.line("unlock")["ok"], true);
    assert!(device.is_open() && device.has_note());

    // Erased, nothing of it is left, and the administrator's own space goes on.
    page.done("people/change", json!({ "id": ada, "do": "remove", "password": PASSWORD }));
    drop(device);
    page.done("people/change", json!({ "id": ada, "do": "erase", "password": PASSWORD }));
    wait_for(|| page.person("Ada").is_null().then_some(()));
    assert!(files(&space).is_empty(), "{:?}", files(&space));
    assert!(!relay.tunnel.admits(&key));

    // Thirty days after a removal the same happens by itself, also to a space that runs unlocked until then.
    page.done("people", json!({ "name": "Grace" }));
    let grace = page.person("Grace")["id"].as_str().unwrap().to_owned();
    server.join("grace", &page.link()).next(|message| message["type"] == "joined");
    wait_for(|| (page.person("Grace")["health"]["devices"] == 1).then_some(()));
    // Reset meanwhile, she has no device, and is still somebody who can be brought back.
    page.done("link", json!({ "id": grace, "reset": true, "password": PASSWORD }));
    page.link();
    wait_for(|| (page.person("Grace")["health"]["devices"] == 0).then_some(()));
    page.done("people/change", json!({ "id": grace, "do": "remove", "password": PASSWORD }));
    assert_eq!(page.person("Grace")["state"], "removed");
    server.kill();
    let list = server.data.join("server.json");
    let mut kept: Value = serde_json::from_slice(&std::fs::read(&list).unwrap()).unwrap();
    kept["people"][1]["removed"] = json!(1);
    std::fs::write(&list, kept.to_string()).unwrap();
    server.start();
    wait_for(|| (!server.status().contains("Grace")).then_some(()));
    assert!(files(&server.data.join("spaces").join(&grace)).is_empty());

    // Somebody who never joined goes at once. And a new password ends the sessions there are.
    page.token = page.done("login", json!({ "password": PASSWORD }))["token"].as_str().unwrap().to_owned();
    page.done("people", json!({ "name": "Nobody" }));
    page.link();
    page.done("people/change", json!({ "id": page.person("Nobody")["id"], "do": "remove", "password": PASSWORD }));
    wait_for(|| page.person("Nobody").is_null().then_some(()));
    let log = page.status()["log"].as_array().unwrap().iter().map(|entry| entry["what"].as_str().unwrap().to_owned()).collect::<Vec<_>>();
    assert_eq!(log, ["added", "suspended", "resumed", "removed", "restored", "removed", "erase", "erased", "added", "reset", "removed", "erase", "erased", "added", "erase", "erased"]);
    assert!(server.ask(&["web", "--port", &given], &twice("another long password")).1.wait().unwrap().success());
    assert_eq!(page.call("status", None).0, 401);
    assert!(server.ask(&["web", "--off"], "").1.wait().unwrap().success());
    assert!(std::net::TcpStream::connect(("127.0.0.1", port)).is_err());

    server.kill();
    for file in files(&server.data).into_iter().chain(["log", "out"].map(|name| server.beside.join(name))) {
        let bytes = std::fs::read(&file).unwrap();
        assert!(!bytes.windows(PASSWORD.len()).any(|part| part == PASSWORD.as_bytes()), "{}", file.display());
    }
    let (data, beside) = (server.data.clone(), server.beside.clone());
    drop(server);
    std::fs::remove_dir_all(data).unwrap();
    std::fs::remove_dir_all(beside).unwrap();
}

#[test]
fn what_the_administrator_shares_works_for_those_it_is_for_and_nobody_sees_its_secrets() {
    let _one = ONE.lock().unwrap_or_else(|failed| failed.into_inner());
    const PASSWORD: &str = "a password to look for";
    let (_relay, url, runtime, _derper) = relay();
    let mut server = Installed::set_up("shared", &url);
    let port = free_port();
    assert!(server.ask(&["web", "--port", &port.to_string()], &format!("{PASSWORD}\n{PASSWORD}")).1.wait().unwrap().success());
    let mut page = Page { runtime: &runtime, port, token: String::new() };
    for path in ["connections", "connections/look"] {
        assert_eq!(page.call(path, Some(json!({}))).0, 401, "{path}");
    }
    page.token = page.done("login", json!({ "password": PASSWORD }))["token"].as_str().unwrap().to_owned();
    page.done("people", json!({ "name": "Ada" }));
    let ada = page.person("Ada")["id"].as_str().unwrap().to_owned();
    server.join("ada", &page.link()).next(|message| message["type"] == "joined");
    page.done("link/end", json!({}));
    let open = |name: &str| {
        let mut device = server.dial(name);
        get_in(&mut device);
        device
    };
    let (mut phone, mut ada_device) = (open("phone"), open("ada"));
    let seen = |device: &mut Server, kind: &str| {
        device.send(json!({ "type": "hello" }));
        device.next(|message| message["type"] == "state")[kind].clone()
    };
    let (mcp_port, ssh_port) = (mcp_server(), free_port());
    let sshd = Sshd::start("sshd-shared", ssh_port, "");

    // The administrator's bots reach this machine, but not Divergent's own ports on it. Ada's don't.
    let look = |port: u16| json!({ "type": "ssh-look", "host": { "alias": "127.0.0.1", "port": port.to_string() } });
    wait_for(|| (phone.ask(look(ssh_port))["ok"] == true).then_some(()));
    assert!(phone.ask(look(port))["error"].to_string().contains("is your server itself"));
    assert!(ada_device.ask(look(ssh_port))["error"].to_string().contains("is your server itself"));

    // A server for Ada alone. It takes the password, an address and somebody to be for.
    let lights = json!({ "kind": "mcp", "name": "Lights", "url": format!("http://127.0.0.1:{mcp_port}/mcp"), "people": [ada], "token": "t0k-good", "password": PASSWORD });
    let with = |of: &Value, field: &str, value: Value| {
        let mut of = of.clone();
        of[field] = value;
        of
    };
    assert_eq!(page.call("connections", Some(with(&lights, "password", json!("no")))).0, 403);
    for (field, value) in [("url", json!("nas.local")), ("people", json!([])), ("people", json!(["s0"])), ("name", json!(""))] {
        assert_eq!(page.call("connections", Some(with(&lights, field, value))).0, 409, "{field}");
    }
    let said = page.done("connections", lights.clone());
    assert!(said["connections"][0]["hasToken"] == true && !said.to_string().contains("t0k-good"));
    let id = said["connections"][0]["id"].as_str().unwrap().to_owned();
    assert_eq!(page.call("connections", Some(lights.clone())).0, 409, "a name is taken once");
    let online = |device: &mut Server| {
        wait_for(|| {
            let mcp = seen(device, "mcp");
            (mcp[0]["status"] == "online").then(|| mcp[0].clone())
        })
    };
    let shown = online(&mut ada_device);
    assert!(shown["shared"] == true && shown["hasToken"] == true && shown["tools"][0]["name"] == "lights_on" && !shown.to_string().contains("t0k"));
    assert_eq!(seen(&mut phone, "mcp"), json!([]));

    // A host, with a key of its own that somebody puts on it.
    let found = page.done("connections/look", json!({ "alias": "127.0.0.1", "port": ssh_port }));
    assert_eq!(found["fingerprint"], sshd.fingerprint());
    let host = json!({ "kind": "ssh", "alias": "127.0.0.1", "user": std::env::var("USER").unwrap(), "port": ssh_port, "hostKey": found["hostKey"], "readOnly": true, "people": null, "password": PASSWORD });
    assert_eq!(page.call("connections", Some(with(&host, "hostKey", json!("")))).0, 409);
    let said = page.done("connections", host.clone());
    let kept = said["connections"][1].clone();
    let test = json!({ "type": "ssh-test", "id": kept["id"] });
    for device in [&mut ada_device, &mut phone] {
        let shown = wait_for(|| Some(seen(device, "ssh")[0].clone()).filter(|host| !host.is_null()));
        assert_eq!((shown["policy"].as_str(), shown["shared"]["readOnly"].as_bool()), (Some("read"), Some(true)));
    }
    // Before anybody tries: sshd turns an address away for a while after a few that were refused.
    std::fs::write(sshd.dir.join("authorized"), kept["publicKey"].as_str().unwrap()).unwrap();
    for device in [&mut ada_device, &mut phone] {
        let tested = device.ask(test.clone())["result"].clone();
        assert_eq!(tested["ok"], true, "{tested} {}", std::fs::read_to_string(sshd.dir.join("log")).unwrap());
    }

    // It is all there after the server started again, and an edit keeps the token and the key.
    drop((phone, ada_device));
    server.kill();
    server.start();
    wait_for(|| std::net::TcpStream::connect(("127.0.0.1", port)).ok());
    page.token = page.done("login", json!({ "password": PASSWORD }))["token"].as_str().unwrap().to_owned();
    let mut ada_device = server.dial("ada");
    get_in(&mut ada_device);
    online(&mut ada_device);
    let mut edited = with(&with(&lights, "id", json!(id)), "people", Value::Null);
    edited["token"] = json!("");
    assert_eq!(page.done("connections", edited.clone())["connections"][0]["hasToken"], true);
    let mut phone = server.dial("phone");
    get_in(&mut phone);
    online(&mut phone);
    let said = page.done("connections", with(&host, "id", kept["id"].clone()));
    assert_eq!(said["connections"][1]["publicKey"], kept["publicKey"]);
    // At another address the token is gone.
    edited["url"] = json!(format!("http://localhost:{mcp_port}/mcp"));
    assert_eq!(page.done("connections", edited)["connections"][0]["hasToken"], false);

    // Removed, it is gone at once, and so is the way to its address.
    for id in [&json!(id), &kept["id"]] {
        assert_eq!(page.call("connections", Some(json!({ "do": "remove", "id": id }))).0, 403);
        page.done("connections", json!({ "do": "remove", "id": id, "password": PASSWORD }));
    }
    wait_for(|| (seen(&mut ada_device, "mcp") == json!([]) && seen(&mut ada_device, "ssh") == json!([])).then_some(()));
    assert_eq!(ada_device.ask(test)["ok"], false);
    assert!(ada_device.ask(look(ssh_port))["error"].to_string().contains("is your server itself"));
    let log: Vec<String> = page.status()["log"].as_array().unwrap().iter().map(|entry| entry["what"].as_str().unwrap().to_owned()).collect();
    assert_eq!(log, ["added", "shared", "shared", "reshared", "reshared", "reshared", "unshared", "unshared"]);

    drop((phone, ada_device, sshd));
    server.kill();
    for file in files(&server.data).into_iter().chain(["log", "out"].map(|name| server.beside.join(name))) {
        let bytes = std::fs::read(&file).unwrap();
        assert!(!bytes.windows(8).any(|part| part == b"t0k-good"), "{}", file.display());
    }
    let (data, beside) = (server.data.clone(), server.beside.clone());
    drop(server);
    std::fs::remove_dir_all(data).unwrap();
    std::fs::remove_dir_all(beside).unwrap();
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

#[test]
fn an_erased_space_says_so_also_to_a_manager_that_was_away() {
    let beside = folder("erased");
    std::fs::create_dir_all(&beside).unwrap();
    let (data, socket) = (beside.join("space"), beside.join("socket"));
    let manager = std::os::unix::net::UnixListener::bind(&socket).unwrap();
    manager.set_nonblocking(true).unwrap();
    let comes = || {
        let stream = wait_for(|| manager.accept().ok()).0;
        stream.set_nonblocking(false).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        let mut lines = BufReader::new(stream.try_clone().unwrap()).lines().map(|line| serde_json::from_str::<Value>(&line.unwrap()).unwrap());
        assert_eq!(lines.next().unwrap(), json!({ "type": "space", "id": "s1" }));
        (stream, lines)
    };
    let mut command = Command::new(keeper());
    command.arg(env!("CARGO_BIN_EXE_divergent-server")).arg("--data").arg(&data).arg("--manager").arg(&socket).args(["--id", "s1"]);
    without_keys(&mut command);
    let mut space = Server::start(command, &beside.join("log"));

    // It asks, and hears nothing any more.
    let (mut stream, lines) = comes();
    stream.shutdown(std::net::Shutdown::Read).unwrap();
    writeln!(stream, "{}", json!({ "type": "erase" })).unwrap();
    drop((stream, lines));
    // Back, it asks again, and hears that it is done.
    let (mut stream, mut lines) = comes();
    writeln!(stream, "{}", json!({ "type": "erase" })).unwrap();
    assert!(lines.any(|said| said["type"] == "erased"));
    assert_eq!(space.child.wait().unwrap().code(), Some(2));
    assert!(files(&data).is_empty());
    std::fs::remove_dir_all(&beside).unwrap();
}
