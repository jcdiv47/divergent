//! The app's client against the server's own programs: the manager, its relay and derper, all on this machine. Each test
//! runs in a child process, as the tunnel's do.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use zeroize::Zeroizing;

use super::client::{Home, SpaceClient};
use super::approver::{Approver, SoftwareApprover};
use crate::tunnel::tailcat::tests::{Derper, derper_with, in_child, region};

const TOKEN: &str = "a-relay-token";

fn wait_for<T>(what: &str, mut look: impl FnMut() -> Option<T>) -> T {
    let until = Instant::now() + Duration::from_secs(40);
    loop {
        if let Some(found) = look() {
            return found;
        }
        assert!(Instant::now() < until, "waited too long: {what}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Where the server's programs are, built once.
fn programs() -> &'static Path {
    static BUILT: OnceLock<PathBuf> = OnceLock::new();
    BUILT.get_or_init(|| {
        let server = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../server");
        let packages = ["-p", "divergent-server", "-p", "divergent-keeper", "--bins"];
        let done = Command::new(env!("CARGO")).current_dir(server).args(["build", "--locked", "--message-format=json"]).args(packages).stderr(Stdio::inherit()).output().unwrap();
        assert!(done.status.success(), "building the server");
        let said = String::from_utf8(done.stdout).unwrap();
        let mut built = said.lines().filter_map(|line| serde_json::from_str::<Value>(line).ok()).filter_map(|line| line["executable"].as_str().map(PathBuf::from));
        built.find(|path| path.ends_with("divergent-server")).unwrap().parent().unwrap().to_owned()
    })
}

struct Server {
    dir: PathBuf,
    manager: Option<Child>,
    url: String,
    _runtime: tokio::runtime::Runtime,
    _derper: Derper,
}

impl Server {
    fn new(name: &str) -> Server {
        programs();
        let dir = std::env::temp_dir().join(format!("divergent-app-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("key"), [5; 32]).unwrap();
        let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
        let mut relay = divergent_relay::Relay::new(divergent_relay::Mailbox::in_memory(), TOKEN.into(), Box::new(divergent_relay::now));
        relay.tunnel = divergent_relay::tunnel::Tunnel::new(Some(divergent_relay::tunnel::Derp::borrowed(region()).unwrap()), None);
        let app = divergent_relay::router(Arc::new(relay)).into_make_service_with_connect_info::<std::net::SocketAddr>();
        let listener = runtime.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        runtime.spawn(async move { axum::serve(listener, app).await.unwrap() });
        let derper = derper_with(&[&format!("--verify-client-url={url}/derp/admit"), "--verify-client-url-fail-open=false"]);
        let mut server = Server { dir, manager: None, url, _runtime: runtime, _derper: derper };
        server.start();
        server
    }

    fn start(&mut self) {
        self.start_speaking(None);
    }

    /// Starts it as one that speaks other versions of the protocol.
    fn start_speaking(&mut self, versions: Option<&str>) {
        let socket = self.dir.join("socket");
        let _ = std::fs::remove_file(&socket);
        let log = std::fs::File::options().create(true).append(true).open(self.dir.join("log")).unwrap();
        let mut command = Command::new(programs().join("divergent-server"));
        command.args(["manage", "--launcher", "direct", "--data"]).arg(self.dir.join("server")).arg("--key").arg(self.dir.join("key")).arg("--socket").arg(&socket);
        for service in ["OPENAI", "OPENROUTER", "DEEPSEEK", "BRAVE", "AMAP"] {
            command.env_remove(format!("{service}_API_KEY"));
        }
        command.env("DIVERGENT_DEV_LOCKED_AFTER", "1");
        if let Some(versions) = versions {
            command.env("DIVERGENT_DEV_VERSIONS", versions);
        }
        self.manager = Some(command.stdin(Stdio::null()).stdout(Stdio::null()).stderr(log).spawn().unwrap());
        wait_for("the manager", || socket.exists().then_some(()));
    }

    /// Ends it with its spaces, as when the machine restarts.
    fn stop(&mut self) {
        if let Some(mut manager) = self.manager.take() {
            let _ = manager.kill();
            let _ = manager.wait();
        }
    }

    fn ask(&self, arguments: &[&str], typed: &str) -> Receiver<String> {
        let mut child = Command::new(programs().join("divergent-server")).args(arguments).arg("--socket").arg(self.dir.join("socket")).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::inherit()).spawn().unwrap();
        writeln!(child.stdin.take().unwrap(), "{typed}").unwrap();
        let out = BufReader::new(child.stdout.take().unwrap());
        let (sender, lines) = mpsc::channel();
        std::thread::spawn(move || {
            out.lines().map_while(Result::ok).for_each(|line| drop(sender.send(line)));
            child.wait()
        });
        lines
    }

    /// Runs a command that shows a link. What else it says stays with the receiver.
    fn link(&self, arguments: &[&str], typed: &str) -> (String, Receiver<String>) {
        let lines = self.ask(arguments, typed);
        loop {
            let line = lines.recv_timeout(Duration::from_secs(40)).expect("the command went silent");
            if line.starts_with("divergent://") {
                return (line, lines);
            }
        }
    }

    fn set_up(&self) -> (String, Receiver<String>) {
        self.link(&["setup", "--relay", &self.url, "--name", "Home"], TOKEN)
    }

    fn device(&self, name: &'static str) -> Device {
        Device::open(self.dir.join(name), name, Arc::default())
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop();
        if std::thread::panicking() {
            eprintln!("{}", std::fs::read_to_string(self.dir.join("log")).unwrap_or_default());
        }
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// A key store that a test can look into, and that outlives the client as a Keychain does.
#[derive(Default)]
struct Keys {
    secrets: Mutex<Option<String>>,
    approval: Mutex<Option<[u8; 32]>>,
    copy: Mutex<Option<[u8; 32]>>,
    place: Mutex<Option<super::collect::Place>>,
    /// Its tools wait, as while the system asks the person something.
    held: Mutex<bool>,
    /// What it was asked to share, and whether the system should let it run for that.
    shared: Mutex<Vec<String>>,
}

struct Own(Arc<Keys>, &'static str);

impl Home for Own {
    fn read(&self) -> Result<Option<Zeroizing<String>>, ()> {
        Ok(self.0.secrets.lock().unwrap().clone().map(Zeroizing::new))
    }
    fn write(&self, secrets: &str) -> Result<(), String> {
        *self.0.secrets.lock().unwrap() = Some(secrets.to_owned());
        Ok(())
    }
    fn erase(&self) {
        *self.0.secrets.lock().unwrap() = None;
    }
    fn approver(&self, new: bool) -> Result<Arc<dyn Approver>, String> {
        let mut approval = self.0.approval.lock().unwrap();
        if new {
            let mut bytes = [0; 32];
            getrandom::fill(&mut bytes).unwrap();
            *approval = Some(bytes);
        }
        Ok(Arc::new(SoftwareApprover::new(&approval.ok_or("none")?, Box::new(|_| true))?))
    }
    fn forget_approver(&self) {
        *self.0.approval.lock().unwrap() = None;
    }
    fn copy_key(&self) -> Option<super::copy::Key> {
        Some(Zeroizing::new(*self.0.copy.lock().unwrap().get_or_insert_with(|| {
            let mut key = [0; 32];
            getrandom::fill(&mut key).unwrap();
            key
        })))
    }
    fn keep_place(&self, place: Option<&super::collect::Place>) -> bool {
        *self.0.place.lock().unwrap() = place.cloned();
        true
    }
    fn forget_copy_key(&self) {
        *self.0.copy.lock().unwrap() = None;
    }
    fn serves(&self) -> Vec<&'static str> {
        vec!["location_current"]
    }
    fn search_photos(&self, on: bool) {
        self.0.shared.lock().unwrap().push(format!("photos {on}"));
    }
    fn keep_fresh(&self, on: bool) {
        self.0.shared.lock().unwrap().push(format!("fresh {on}"));
    }
    fn ahead(&self, kind: &str, ask: bool) -> Result<Value, String> {
        self.0.shared.lock().unwrap().push(kind.into());
        Ok(json!({ "status": "granted", "latitude": 31.2, "longitude": 121.5, "accuracy": 40.0, "kind": kind, "asked": ask }))
    }
    fn zone(&self) -> Option<String> {
        Some("Asia/Singapore".into())
    }
    fn run_tool(&self, _: &str, args: &Value, here: bool) -> Result<Value, String> {
        wait_for("the person", || (!*self.0.held.lock().unwrap()).then_some(()));
        Ok(json!({ "args": args, "here": here }))
    }
    fn name(&self) -> String {
        self.1.into()
    }
    fn platform(&self) -> &'static str {
        "ios"
    }
}

struct Device {
    client: Arc<SpaceClient>,
    keys: Arc<Keys>,
    heard: Arc<Mutex<Vec<Value>>>,
    dir: PathBuf,
}

impl Drop for Device {
    fn drop(&mut self) {
        self.client.close();
    }
}

impl Device {
    fn open(dir: PathBuf, name: &'static str, keys: Arc<Keys>) -> Device {
        std::fs::create_dir_all(&dir).unwrap();
        let heard: Arc<Mutex<Vec<Value>>> = Arc::default();
        let to = heard.clone();
        let client = SpaceClient::open(dir.clone(), Box::new(Own(keys.clone(), name)), Box::new(move |message| to.lock().unwrap().push(message)));
        Device { client, keys, heard, dir }
    }

    fn reaches(&self, reach: &str) {
        wait_for(&format!("{reach}, now {}", self.client.status()), || (self.client.status()["reach"] == reach).then_some(()));
    }

    fn part(&self, part: &str, state: &str) -> Value {
        wait_for(&format!("{part} {state}, now {}", self.client.status()), || Some(self.client.status()[part].clone()).filter(|found| found["state"] == state))
    }

    fn secret(&self, name: &str) -> Value {
        serde_json::from_str::<Value>(self.keys.secrets.lock().unwrap().as_deref().unwrap()).unwrap()[name].clone()
    }

    fn sends(&self, id: &str, command: Value) -> Value {
        self.client.send(json!({ "type": "bot-request", "botId": "jarvis", "requestId": id, "command": command })).unwrap();
        self.answer(id)
    }

    /// The space's answer to a message of the UI.
    fn answer(&self, id: &str) -> Value {
        wait_for(id, || self.heard.lock().unwrap().iter().find(|m| m["message"]["type"] == "reply" && m["message"]["requestId"] == id).map(|m| m["message"].clone()))
    }

    fn heard(&self, kind: &str) -> bool {
        self.heard.lock().unwrap().iter().any(|message| message["type"] == kind)
    }

    /// Another device comes in with a code this one shows.
    fn adds(&self, other: &Device) {
        self.client.pair_start().unwrap();
        let link = self.part("pairing", "waiting")["link"].as_str().unwrap().to_owned();
        other.client.join(&link).unwrap();
        let (here, there) = (self.part("pairing", "confirm"), other.part("joining", "confirm"));
        assert_eq!(here["digits"], there["digits"]);
        assert!(self.client.pair_accept("Add").unwrap());
        other.part("joining", "joined");
        other.reaches("connected");
    }
}

fn note() -> Value {
    json!({ "type": "note-save", "title": "Kyoto", "body": "Book the ryokan" })
}

#[test]
fn a_device_joins_unlocks_and_adds_and_removes_another() {
    in_child("space::tests::two_devices");
}

#[test]
#[ignore = "runs in a child process (a_device_joins_unlocks_and_adds_and_removes_another)"]
fn two_devices() {
    let mut server = Server::new("two");
    let (phone, tablet) = (server.device("Phone"), server.device("Tablet"));
    assert_eq!(phone.client.status()["member"], false);
    assert!(phone.client.join("divergent://pair?relay=relay.example.com#abc").is_err());
    let (link, _lines) = server.set_up();
    phone.client.join(&link).unwrap();
    phone.part("joining", "joined");
    phone.reaches("connected");
    assert_eq!(phone.client.status()["unsaved"], true);
    assert!(phone.client.join(&link).is_err(), "a device has one space");

    // The UI's messages go through; the ones only this side may send don't, nor does a claim.
    assert_eq!(phone.sends("n1", note())["ok"], true);
    for refused in [json!({ "type": "unlock", "key": "x" }), json!({ "type": "device-change" }), json!({ "type": "bot-request", "command": { "type": "lock" } }), json!({ "type": "submit", "requestId": "native-0" }), json!({})] {
        assert!(phone.client.send(refused.clone()).is_err(), "{refused}");
    }
    let allow = json!({ "type": "approval", "id": "gone", "key": "k", "allow": true, "always": false, "authenticated": true });
    assert!(phone.sends("a1", allow.clone())["error"].to_string().contains("That needs Face ID"));
    let id = format!("{}-a2", std::time::UNIX_EPOCH.elapsed().unwrap().as_millis());
    assert!(phone.client.send_signed(json!({ "type": "bot-request", "botId": "jarvis", "requestId": id, "command": allow }), "Allow").unwrap());
    let signed = phone.answer(&id).to_string();
    assert!(!signed.contains("That needs Face ID") && !signed.contains("too old"), "{signed}");

    // A key goes to the space from this side only, signed, and is removed the same way.
    assert!(phone.client.send(json!({ "type": "secret", "service": "brave", "value": "x" })).is_err());
    assert_eq!(phone.client.set_key("brave", None, Some("BSA-to-look-for"), "Save"), Ok(true));
    assert_eq!(phone.client.set_key("brave", None, None, "Remove"), Ok(true));
    assert_eq!(phone.client.set_key("nobody", None, Some("k"), "Save"), Err("Unknown service nobody".into()));

    // A code that is cancelled is spent, and says so to who comes with it.
    phone.client.pair_start().unwrap();
    let link = phone.part("pairing", "waiting")["link"].as_str().unwrap().to_owned();
    tablet.client.join(&link).unwrap();
    phone.part("pairing", "confirm");
    phone.client.pair_cancel();
    tablet.part("joining", "failed");
    assert_eq!(tablet.client.status()["member"], false);
    tablet.client.join_done();

    phone.adds(&tablet);
    assert_eq!((tablet.secret("key"), tablet.client.status()["unsaved"].clone()), (phone.secret("key"), json!(false)));
    wait_for("both on the list", || (phone.client.status()["devices"].as_array().unwrap().len() == 2).then_some(()));

    // Lock Now holds on every device that was there, until somebody unlocks it.
    phone.client.lock().unwrap();
    phone.reaches("locked");
    tablet.reaches("locked");
    std::thread::sleep(Duration::from_secs(3));
    tablet.reaches("locked");
    tablet.client.unlock();
    tablet.reaches("connected");
    phone.reaches("connected");

    // After a restart a device unlocks it by itself.
    server.stop();
    phone.reaches("unreachable");
    server.start();
    phone.client.wake();
    phone.reaches("connected");
    tablet.client.wake();
    tablet.reaches("connected");

    // A removed device forgets everything, and the others get a new key.
    let before = phone.secret("key");
    let id = tablet.client.status()["deviceId"].as_str().unwrap().to_owned();
    assert!(phone.client.remove(&id, "Remove").unwrap());
    wait_for("the tablet hears it", || tablet.heard("space-removed").then_some(()));
    assert!(tablet.keys.secrets.lock().unwrap().is_none() && tablet.keys.approval.lock().unwrap().is_none());
    assert!(tablet.client.status()["member"] == false && !tablet.dir.join("space.json").exists());
    wait_for("a new key", || (phone.secret("key") != before).then_some(()));
    assert_eq!((phone.secret("before"), phone.secret("next")), (json!([before]), Value::Null));

    // The key it uses isn't the space's any more, as after a restore: it finds the one that is.
    let mut kept: Value = serde_json::from_str(phone.keys.secrets.lock().unwrap().as_deref().unwrap()).unwrap();
    let right = kept["key"].take();
    (kept["key"], kept["before"]) = (before.clone(), json!([right]));
    phone.client.lock().unwrap();
    phone.reaches("locked");
    *phone.keys.secrets.lock().unwrap() = Some(kept.to_string());
    phone.client.unlock();
    phone.reaches("connected");
    assert_eq!((phone.secret("key"), phone.secret("before")), (right, json!([before])));

    // Nothing the UI was told holds a key, the address or the recovery code.
    let heard = json!(*phone.heard.lock().unwrap()).to_string() + &phone.client.status().to_string();
    for secret in ["key", "tunnel", "sealing", "notification", "address", "recovery"] {
        assert!(!heard.contains(phone.secret(secret).as_str().unwrap()), "{secret}");
    }
    assert!(!heard.contains("BSA-to-look-for"));
    // The last device can't leave a space it reaches.
    assert!(phone.client.leave("Leave").is_err() && phone.client.status()["member"] == true);
}

#[test]
fn a_recovery_code_brings_a_device_in_and_an_old_server_hears_nothing() {
    in_child("space::tests::recovered");
}

#[test]
#[ignore = "runs in a child process (a_recovery_code_brings_a_device_in_and_an_old_server_hears_nothing)"]
fn recovered() {
    let mut server = Server::new("recovered");
    let (phone, new) = (server.device("Phone"), server.device("New"));
    phone.client.join(&server.set_up().0).unwrap();
    phone.reaches("connected");
    assert_eq!(phone.sends("n1", note())["ok"], true);
    let first = phone.client.recovery().unwrap();
    phone.client.recovery_saved().unwrap();
    assert!(phone.client.recovery().is_none() && phone.client.status()["unsaved"] == false);
    assert!(phone.client.new_recovery("New").unwrap());
    let code = phone.client.recovery().unwrap();
    assert!(*code != *first && phone.client.status()["unsaved"] == true);

    // Its person lost it; the administrator resets their devices.
    let status = server.ask(&["status"], "").iter().collect::<Vec<_>>().join("\n");
    let id = status.split_once("Administrator (").unwrap().1.split_once(')').unwrap().0;
    let (link, _lines) = server.link(&["reset", id], id);
    wait_for("the phone hears it", || phone.heard("space-removed").then_some(()));
    new.client.join(&link).unwrap();
    assert_eq!(new.part("joining", "code")["error"], Value::Null);
    for (typed, why) in [("ABCD", "32 letters"), (first.as_str(), "not its latest")] {
        new.client.join_code(typed.to_owned().into()).unwrap();
        wait_for(why, || new.client.status()["joining"]["error"].as_str().is_some_and(|error| error.contains(why)).then_some(()));
    }
    new.client.join_code(code.to_lowercase().into()).unwrap();
    new.part("joining", "joined");
    new.reaches("connected");
    assert!(new.sends("n2", json!({ "type": "notes" })).to_string().contains("Kyoto"));
    // The devices before knew the key.
    wait_for("a new key", || (new.secret("before").as_array().unwrap().len() == 1).then_some(()));

    // A device that knows a later server, or another list, than the one that answers gives it nothing, least of all the
    // key: the space stays locked.
    new.client.close();
    let known: Value = serde_json::from_slice(&std::fs::read(new.dir.join("space.json")).unwrap()).unwrap();
    server.stop();
    server.start();
    for (field, value, reach) in [("generation", json!(u64::MAX), "replaced"), ("entries", other_roster(), "tampered")] {
        let mut other = known.clone();
        other[field] = value;
        let dir = server.dir.join(reach);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("space.json"), other.to_string()).unwrap();
        let keys = Keys { secrets: Mutex::new(new.keys.secrets.lock().unwrap().clone()), approval: Mutex::new(*new.keys.approval.lock().unwrap()), copy: Mutex::default(), place: Mutex::default(), held: Mutex::default(), shared: Mutex::default() };
        let doubting = Device::open(dir, "New", Arc::new(keys));
        doubting.reaches(reach);
        assert!(doubting.client.send(json!({ "type": "submit", "requestId": "x", "text": "Hi" })).is_err());
        assert!(!doubting.heard("space-message"));
    }
    let status = server.ask(&["status"], "").iter().collect::<Vec<_>>().join("\n");
    assert!(!status.contains("unlocked"), "{status}");
}

/// The list of a space that isn't this one.
fn other_roster() -> Value {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use divergent_roster::recovery::{RecoveryCode, Whose};
    let approver = SoftwareApprover::new(&[7; 32], Box::new(|_| true)).unwrap();
    let digits = "07".repeat(32);
    let device = json!({ "id": digits[..16], "name": "Other", "platform": "ios", "tunnelKey": format!("nodekey:{digits}"), "approvalKey": approver.public_key(), "notificationKey": divergent_roster::seal::new_key().1, "sealingKey": divergent_roster::seal::new_key().1 });
    let mut entry = json!({ "op": "first", "by": device["id"], "device": device, "recovery": RecoveryCode::new(Whose::Person).unwrap().public() });
    entry["signature"] = json!(STANDARD.encode(approver.sign(&divergent_roster::entry_bytes(&entry), "").unwrap().unwrap()));
    json!([entry])
}

#[test]
fn a_device_shows_its_copy_without_its_space() {
    in_child("space::tests::a_copy");
}

#[test]
#[ignore = "runs in a child process (a_device_shows_its_copy_without_its_space)"]
fn a_copy() {
    let mut server = Server::new("copy");
    let phone = server.device("Phone");
    let (link, _lines) = server.set_up();
    phone.client.join(&link).unwrap();
    phone.reaches("connected");
    assert_eq!(phone.sends("n1", note())["ok"], true);
    let notes = phone.sends("n2", json!({ "type": "notes" }));
    assert!(notes["result"].to_string().contains("Kyoto") && notes["copiedAt"].is_null(), "{notes}");
    wait_for("the Thread", || phone.heard.lock().unwrap().iter().any(|m| m["message"]["type"] == "thread").then_some(()));
    let (dir, keys) = (phone.dir.clone(), phone.keys.clone());
    // What came last is written a moment later.
    wait_for("the copy", || (phone.client.copy_size() > 0).then_some(()));
    std::thread::sleep(Duration::from_secs(2));
    server.stop();
    drop(phone);

    // It opens with what it had, before anything answers.
    let phone = Device::open(dir.clone(), "Phone", keys.clone());
    let kinds: Vec<_> = phone.heard.lock().unwrap().iter().map(|m| [&m["type"], &m["message"]["type"]].map(|kind| kind.as_str().unwrap_or_default().to_owned())).collect();
    assert_eq!(kinds[..3], [["space-status", ""], ["space-message", "state"], ["space-message", "thread"]].map(|kinds| kinds.map(str::to_owned)));
    let again = phone.sends("n3", json!({ "type": "notes" }));
    assert_eq!(again["result"], notes["result"]);
    assert!(again["copiedAt"].as_u64().is_some());
    // What was never read, and what changes something, need the space.
    for refused in [json!({ "type": "notes", "other": 1 }), note()] {
        assert!(phone.client.send(json!({ "type": "bot-request", "botId": "jarvis", "requestId": "n4", "command": refused })).is_err());
    }
    drop(phone);

    // After a month it asks who it is first.
    let kept = dir.join("space.json");
    let mut member: Value = serde_json::from_slice(&std::fs::read(&kept).unwrap()).unwrap();
    member["seen"] = json!(member["seen"].as_u64().unwrap() - 31 * 24 * 60 * 60);
    std::fs::write(&kept, member.to_string()).unwrap();
    let phone = Device::open(dir.clone(), "Phone", keys.clone());
    assert_eq!(phone.client.status()["copyShut"], true);
    assert!(!phone.heard("space-message"));
    assert!(phone.client.send(json!({ "type": "bot-request", "botId": "jarvis", "requestId": "n5", "command": { "type": "notes" } })).is_err());
    assert!(!phone.client.open_copy(|| false) && !phone.heard("space-message"));
    assert!(phone.client.open_copy(|| true) && phone.heard("space-message"));

    // What waits to be sent outlasts the copy, and neither outlasts leaving.
    phone.client.queue_put("q1", "waits").unwrap();
    phone.client.clear_copy();
    assert!(!dir.join("copy").exists());
    assert_eq!(phone.client.queue_all(), ["waits"]);
    assert!(phone.client.leave("Leave").unwrap());
    assert!(keys.copy.lock().unwrap().is_none() && !dir.join("queue").exists());
    assert!(phone.client.queue_put("q2", "late").is_err());
}

#[test]
fn an_app_and_a_server_of_other_versions_say_which_is_older() {
    in_child("space::tests::other_versions");
}

#[test]
#[ignore = "runs in a child process (an_app_and_a_server_of_other_versions_say_which_is_older)"]
fn other_versions() {
    let mut server = Server::new("versions");
    let phone = server.device("Phone");
    let (link, _lines) = server.set_up();
    phone.client.join(&link).unwrap();
    phone.reaches("connected");
    for (versions, reach) in [("8,9", "app-old"), ("0,0", "server-old")] {
        server.stop();
        server.start_speaking(Some(versions));
        phone.client.wake();
        phone.reaches(reach);
        assert!(phone.client.send(json!({ "type": "bot-request", "botId": "jarvis", "requestId": "v", "command": note() })).is_err());
    }
    // Once the older one was updated all is as before.
    server.stop();
    server.start();
    phone.client.wake();
    phone.reaches("connected");
    assert_eq!(phone.sends("n1", note())["ok"], true);
}

#[test]
fn a_device_at_rest_collects_what_it_is_told_from_the_relay() {
    in_child("space::tests::at_rest");
}

#[test]
#[ignore = "runs in a child process (a_device_at_rest_collects_what_it_is_told_from_the_relay)"]
fn at_rest() {
    let mut server = Server::new("rest");
    let phone = server.device("Phone");
    let (link, _lines) = server.set_up();
    phone.client.collect(true);
    phone.client.join(&link).unwrap();
    phone.reaches("connected");
    let place = wait_for("the place", || phone.keys.place.lock().unwrap().clone());
    assert_eq!(place.relay, server.url);
    // Its secret stays here: the server knows only the address.
    let kept = || std::fs::read_dir(server.dir.join("server/spaces")).unwrap().filter_map(|space| std::fs::read_to_string(space.unwrap().path().join("push.json")).ok()).collect::<String>();
    // The device knows its place before the server wrote the address down.
    let kept = wait_for("the address", || Some(kept()).filter(|kept| kept.contains(&super::collect::address_of(&place.secret))));
    assert!(!kept.contains(&place.secret), "{kept}");

    // What it shares ahead of time goes to the space as soon as that is turned on, and is gone when it is turned off.
    let shared = || phone.heard.lock().unwrap().iter().rev().find(|m| m["message"]["type"] == "state").map(|m| (m["message"]["sharing"].clone(), m["message"]["shared"].clone())).unwrap_or_default();
    let id = phone.client.status()["deviceId"].as_str().unwrap().to_owned();
    let share_kind = |kind: &str, on: bool, request: &str| {
        let request = format!("{}-{request}", std::time::UNIX_EPOCH.elapsed().unwrap().as_millis());
        assert!(phone.client.send_signed(json!({ "type": "share-save", "group": kind, "on": on, "name": "Phone", "requestId": request }), "Share").unwrap());
        assert_eq!(phone.answer(&request)["ok"], true);
    };
    wait_for("nothing shared", || (shared().1 == json!({})).then_some(()));
    let share = |on: bool, request: &str| share_kind("location", on, request);
    share(true, "on");
    wait_for("its location", || shared().1[&id]["location"].is_u64().then_some(()));
    share(false, "off");
    wait_for("no copy", || (shared() == (json!({ &id: [] }), json!({}))).then_some(()));

    // The system asks something over the app for one of its tools: it rests once that is answered,
    // unless the app is back by then.
    let call = |id: &str| phone.client.lend(json!({ "callId": id, "tool": "location_current", "args": {} }));
    *phone.keys.held.lock().unwrap() = true;
    call("one");
    phone.client.rest();
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(phone.client.status()["reach"], "connected");
    phone.client.wake();
    *phone.keys.held.lock().unwrap() = false;
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(phone.client.status()["reach"], "connected");
    *phone.keys.held.lock().unwrap() = true;
    call("two");
    phone.client.rest();
    assert_eq!(phone.client.status()["reach"], "connected");
    *phone.keys.held.lock().unwrap() = false;

    // At rest it isn't connected, and nothing is wrong.
    phone.reaches("connecting");
    // Now and then it connects for a moment to share anew: not where it is, which no system tells an app out of sight.
    phone.client.wake();
    phone.reaches("connected");
    share(true, "on again");
    share_kind("calendar", true, "calendar");
    wait_for("both", || (shared().1[&id].as_object()?.len() == 2).then_some(()));
    assert!(!phone.client.is_stale(Duration::ZERO));
    let before = shared().1[&id].clone();
    phone.client.rest();
    phone.reaches("connecting");
    assert!(phone.client.is_stale(Duration::ZERO) && !phone.client.is_stale(Duration::from_secs(60)));
    phone.keys.shared.lock().unwrap().clear();
    assert!(phone.client.freshen(Duration::from_secs(30)));
    assert_eq!(*phone.keys.shared.lock().unwrap(), ["calendar"]);
    phone.reaches("connecting");
    phone.client.wake();
    wait_for("a newer calendar", || (shared().1[&id]["calendar"].as_u64()? > before["calendar"].as_u64()?).then_some(()));
    phone.reaches("connected");
    share_kind("calendar", false, "no calendar");
    share(false, "off again");
    wait_for("nothing to stay fresh for", || phone.keys.shared.lock().unwrap().iter().any(|one| one == "fresh false").then_some(()));
    phone.client.rest();
    phone.reaches("connecting");
    // The server restarts and waits to be unlocked.
    server.stop();
    server.start();
    let collector = super::collect::Collector::new();
    let next = || server._runtime.block_on(async { tokio::time::timeout(Duration::from_secs(40), collector.next(|| Some(place.clone()))).await.expect("nothing came") }).unwrap();
    assert_eq!(next(), json!({ "connected": true }));
    assert_eq!(next()["show"]["id"], "locked");
    // The app opens, which unlocks the space: that takes the notification away.
    phone.client.wake();
    phone.reaches("connected");
    assert_eq!(next(), json!({ "clear": "" }));

    // Turned off, or gone from the space, nothing is kept for it.
    phone.client.collect(false);
    wait_for("no place", || phone.keys.place.lock().unwrap().is_none().then_some(()));
    phone.client.rest();
    assert_eq!(phone.client.status()["reach"], "connected");
}
