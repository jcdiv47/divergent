//! A device without an app, for tests and for trying a server out. It keeps its keys in a folder, dials a space and
//! carries the client protocol between it and this process's input and output, checking the roster as an app has to.
//!
//! - `device new <folder> <name>` makes its keys and says its public half, which another device adds to the roster.
//! - `device first <folder>` says the entry with which the first device signs itself in; `divergent-server tunnel first`
//!   takes it. The key a recovery code would give goes to `recovery` in the folder.
//! - `device join <folder>` joins a space with the link of a pairing code, which it reads from its input, and keeps the
//!   space's address in the folder.
//! - `device dial <folder> <file with the space's address>` sends each line it reads. A line `sign <message>` is signed
//!   with the approval key, `add <public half>` and `remove <id>` change the roster, `key <base64>` unlocks and keeps the
//!   key, and `unlock` uses the one it kept. A new space key it is sent is kept once it opened the space.
//!   `pair` shows a link that adds a device; when one came, `yes` adds it and `no` doesn't.

use std::io::{BufRead, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use divergent_roster::pair::{Code, FIRST};
use divergent_roster::{Roster, command_bytes, entry_bytes, seal};
use divergent_tunnel::{Client, generate_keys};
use p256::ecdsa::signature::Signer;
use p256::ecdsa::{DerSignature, SigningKey};
use serde_json::{Value, json};

/// The client protocol's port inside the tunnel.
const PORT: u16 = 7331;
/// The one-time tunnel's, for pairing.
const PAIR_PORT: u16 = 7332;
/// What the requests that try a new space key begin with.
const NEXT: &str = "next-key-";

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["new", folder, name] => {
            let folder = Path::new(folder);
            std::fs::DirBuilder::new().mode(0o700).create(folder).unwrap();
            let (keys, approval, (sealing, sealing_public)) = (generate_keys().unwrap(), new_key(), seal::new_key());
            write(folder, "sealing", &STANDARD.encode(&*sealing));
            write(folder, "tunnel", &keys.private_key);
            write(folder, "approval", &STANDARD.encode(approval.to_bytes()));
            let device = json!({ "id": keys.public_key["nodekey:".len()..][..16], "name": name, "platform": "test", "tunnelKey": keys.public_key, "approvalKey": public(&approval), "notificationKey": STANDARD.encode(new_key().to_bytes()), "sealingKey": sealing_public });
            write(folder, "public", &device.to_string());
            println!("{device}");
        }
        ["first", folder] => {
            println!("{}", first(Path::new(folder)));
        }
        ["join", folder] => join(Path::new(folder)),
        ["dial", folder, address] => dial(Path::new(folder), Path::new(address)),
        _ => eprintln!("device new <folder> <name> | device first <folder> | device join <folder> | device dial <folder> <address file>"),
    }
}

fn new_key() -> SigningKey {
    // A tunnel key is 32 random bytes too, and few such bytes aren't a P-256 key.
    loop {
        let random = generate_keys().unwrap().preshared_key;
        let bytes: Vec<u8> = random.rsplit(':').next().unwrap().as_bytes().chunks(2).filter_map(|pair| u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok()).collect();
        if let Ok(key) = SigningKey::from_slice(&bytes) {
            return key;
        }
    }
}

fn public(key: &SigningKey) -> String {
    STANDARD.encode(key.verifying_key().to_sec1_bytes())
}

fn write(folder: &Path, name: &str, text: &str) {
    let mut to = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(folder.join(name)).unwrap();
    to.write_all(text.as_bytes()).unwrap();
}

fn read(file: &Path) -> String {
    std::fs::read_to_string(file).unwrap().trim().to_owned()
}

fn device(folder: &Path) -> Value {
    serde_json::from_str(&read(&folder.join("public"))).unwrap()
}

fn sign(folder: &Path, bytes: &[u8]) -> String {
    let key = SigningKey::from_slice(&STANDARD.decode(read(&folder.join("approval"))).unwrap()).unwrap();
    let signature: DerSignature = key.sign(bytes);
    STANDARD.encode(signature.as_bytes())
}

fn signed(folder: &Path, mut entry: Value) -> Value {
    entry["signature"] = json!(sign(folder, &entry_bytes(&entry)));
    entry
}

fn say(message: &Value) {
    let mut to = std::io::stdout().lock();
    let _ = writeln!(to, "{message}").and_then(|()| to.flush());
}

fn open_key(folder: &Path, sealed: &str, space: &str) -> Option<String> {
    let private = STANDARD.decode(read(&folder.join("sealing"))).unwrap();
    seal::open(sealed, space, device(folder)["id"].as_str().unwrap(), &private).map(|key| STANDARD.encode(&*key))
}

/// The entry with which a space's first device signs itself in.
fn first(folder: &Path) -> Value {
    let (device, recovery) = (device(folder), new_key());
    write(folder, "recovery", &STANDARD.encode(recovery.to_bytes()));
    signed(folder, json!({ "op": "first", "by": device["id"], "device": device, "recovery": public(&recovery) }))
}

/// The new device's side of a pairing.
fn join(folder: &Path) {
    let mut link = String::new();
    std::io::stdin().lock().read_line(&mut link).unwrap();
    let code = Code::parse(&link).expect("a pairing code's link");
    let device = device(folder);
    let client = Client::new(&code.address, &code.client_key).unwrap();
    let Ok(conn) = client.dial_tcp(PAIR_PORT, Duration::from_secs(20)) else { return say(&json!({ "type": "unreachable" })) };
    let mut request = json!({ "type": "join", "device": device, "proof": code.proof(&device) });
    if code.space == FIRST {
        request["entry"] = first(folder);
    }
    let sent = conn.write_all(format!("{request}\n").as_bytes());
    say(&json!({ "type": "digits", "digits": code.digits(&device), "sent": sent.is_ok() }));
    let (mut answer, mut buffer) = (Vec::new(), vec![0; 1 << 16]);
    while !answer.ends_with(b"\n") {
        match conn.read(&mut buffer) {
            Ok(count @ 1..) => answer.extend_from_slice(&buffer[..count]),
            _ => return say(&json!({ "type": "unreachable" })),
        }
    }
    let answer: Value = serde_json::from_slice(&answer).unwrap_or_default();
    let (Some(address), Some(entries)) = (answer["address"].as_str(), answer["entries"].as_array()) else {
        return say(&json!({ "type": "refused" }));
    };
    // Whatever the space says, it has to be the one from the code, with this device on its list as it is.
    let known = code.joined(&device, entries).and_then(|roster| match answer["sealed"].as_str() {
        Some(sealed) => open_key(folder, sealed, roster.space()),
        // A new space gets its key from its first device.
        None => (code.space == FIRST).then(|| STANDARD.encode(new_key().to_bytes())),
    });
    let Some(key) = known else { return say(&json!({ "type": "not the space from the code" })) };
    write(folder, "address", address);
    write(folder, "roster", &json!(entries).to_string());
    write(folder, "space-key", &key);
    say(&json!({ "type": "joined" }));
}

/// The side of the device that shows the code: the code, and the new device once it came.
#[derive(Default)]
struct Showing {
    code: Option<Code>,
    new: Option<Value>,
}

impl Showing {
    /// Resolves what to answer at once.
    fn hear(&mut self, message: &Value, roster: &Roster) -> Option<Value> {
        let no = json!({ "type": "pair-answer" });
        match message["type"].as_str()? {
            "pair-ready" => {
                let code = Code::new(message["address"].as_str()?, message["clientKey"].as_str()?, roster.space())?;
                say(&json!({ "type": "link", "link": code.link().as_str() }));
                *self = Showing { code: Some(code), new: None };
                None
            }
            "pair-request" => {
                let (Some(code), device) = (&self.code, &message["device"]) else { return Some(no) };
                if message["proof"] != code.proof(device) {
                    say(&json!({ "type": "not from the code" }));
                    return Some(no);
                }
                say(&json!({ "type": "digits", "digits": code.digits(device), "name": device["name"] }));
                self.new = Some(device.clone());
                None
            }
            _ => None,
        }
    }

    fn accept(&mut self, folder: &Path, roster: &Roster) -> Option<Value> {
        let new = self.new.take()?;
        let entry = signed(folder, json!({ "op": "add", "after": roster.last(), "by": device(folder)["id"], "device": new }));
        let key: [u8; 32] = STANDARD.decode(read(&folder.join("space-key"))).ok()?.try_into().ok()?;
        let sealed = seal::seal(&key, roster.space(), new["id"].as_str()?, new["sealingKey"].as_str()?)?;
        Some(json!({ "type": "pair-answer", "requestId": "pair-answer", "entry": entry, "sealed": sealed }))
    }
}

/// What a line of input sends.
fn message(folder: &Path, roster: &Roster, showing: &mut Showing, line: &str) -> Result<String, serde_json::Error> {
    let id = format!("{}-{}", std::time::UNIX_EPOCH.elapsed().unwrap().as_millis(), std::process::id());
    let by = &device(folder)["id"];
    let change = |entry: Value| json!({ "type": "device-change", "requestId": id, "entry": signed(folder, entry) }).to_string();
    Ok(match line.split_once(' ') {
        Some(("sign", command)) => {
            let mut command: Value = serde_json::from_str(command)?;
            let id = command["requestId"].as_str().unwrap_or(&id).to_owned();
            command["signature"] = json!(sign(folder, &command_bytes(roster.space(), &id, &command)));
            command["requestId"] = json!(id);
            command.to_string()
        }
        Some(("add", device)) => change(json!({ "op": "add", "after": roster.last(), "by": by, "device": serde_json::from_str::<Value>(device)? })),
        Some(("remove", device)) => change(json!({ "op": "remove", "after": roster.last(), "by": by, "id": device })),
        Some(("key", key)) => {
            std::fs::write(folder.join("space-key"), key).unwrap();
            json!({ "type": "unlock", "requestId": id, "key": key }).to_string()
        }
        None if line == "pair" => json!({ "type": "pair", "requestId": id }).to_string(),
        None if line == "yes" => showing.accept(folder, roster).unwrap_or_default().to_string(),
        None if line == "no" => json!({ "type": "pair-answer", "requestId": id }).to_string(),
        None if line == "unlock" => json!({ "type": "unlock", "requestId": id, "key": read(&folder.join("space-key")) }).to_string(),
        _ => line.to_owned(),
    })
}

fn dial(folder: &Path, address: &Path) {
    let client = Client::new(&read(address), &read(&folder.join("tunnel"))).unwrap();
    let conn = match client.dial_tcp(PORT, Duration::from_secs(20)) {
        Ok(conn) => Arc::new(conn),
        Err(error) => {
            eprintln!("the space can't be reached: {error}");
            std::process::exit(1);
        }
    };
    eprintln!("connected");
    // What it last knew the list of devices to be, kept from one time to the next.
    let kept = folder.join("roster");
    let known = std::fs::read(&kept).ok().and_then(|text| serde_json::from_slice::<Vec<Value>>(&text).ok()).and_then(|entries| Roster::from_entries(&entries).ok());
    let roster = Arc::new(Mutex::new(known.unwrap_or_default()));
    let showing = Arc::new(Mutex::new(Showing::default()));
    {
        let (conn, roster, showing, folder) = (conn.clone(), roster.clone(), showing.clone(), folder.to_owned());
        std::thread::spawn(move || {
            for line in std::io::stdin().lock().lines().map_while(Result::ok) {
                let now = roster.lock().unwrap().clone();
                let sent = message(&folder, &now, &mut showing.lock().unwrap(), &line);
                match sent {
                    Ok(message) if conn.write_all(format!("{message}\n").as_bytes()).is_err() => break,
                    Ok(_) => {}
                    Err(error) => eprintln!("not sent: {error}"),
                }
            }
        });
    }
    // The new space keys that were tried and not answered, by request: an answer is about one key, whatever came since.
    let mut tried = std::collections::HashMap::new();
    let (mut pending, mut buffer) = (Vec::new(), vec![0; 1 << 16]);
    while let Ok(count @ 1..) = conn.read(&mut buffer) {
        pending.extend_from_slice(&buffer[..count]);
        while let Some(end) = pending.iter().position(|byte| *byte == b'\n') {
            let line: Vec<u8> = pending.drain(..=end).collect();
            let message: Value = serde_json::from_slice(&line).unwrap_or_default();
            if let (Some("roster"), Some(entries)) = (message["type"].as_str(), message["entries"].as_array()) {
                let mut roster = roster.lock().unwrap();
                match roster.follow(entries) {
                    Ok(next) => {
                        std::fs::write(&kept, message["entries"].to_string()).unwrap();
                        *roster = next;
                    }
                    Err(_) => {
                        eprintln!("Someone tried to add a device");
                        std::process::exit(3);
                    }
                }
            }
            if let (Some("space-key"), Some(sealed)) = (message["type"].as_str(), message["sealed"].as_str()) {
                match open_key(folder, sealed, roster.lock().unwrap().space()) {
                    // Tried at once, and kept beside the one it has until it opened the space.
                    Some(key) => {
                        std::fs::write(folder.join("space-key.next"), &key).unwrap();
                        let unlock = json!({ "type": "unlock", "requestId": format!("{NEXT}{}", tried.len()), "key": key });
                        tried.insert(unlock["requestId"].to_string(), key);
                        let _ = conn.write_all(format!("{unlock}\n").as_bytes());
                    }
                    None => eprintln!("a key that isn't for this device"),
                }
            }
            if let Some(key) = tried.get(&message["requestId"].to_string()).filter(|_| message["ok"] == true) {
                let (kept, next) = (folder.join("space-key"), folder.join("space-key.next"));
                if std::fs::read_to_string(&kept).ok().as_ref() != Some(key) {
                    let _ = std::fs::rename(&kept, folder.join("space-key.before"));
                    std::fs::write(&kept, key).unwrap();
                }
                if std::fs::read_to_string(&next).ok().as_ref() == Some(key) {
                    std::fs::remove_file(&next).unwrap();
                }
            }
            let now = roster.lock().unwrap().clone();
            if let Some(answer) = showing.lock().unwrap().hear(&message, &now) {
                let _ = conn.write_all(format!("{answer}\n").as_bytes());
            }
            let mut to = std::io::stdout().lock();
            if to.write_all(&line).and_then(|()| to.flush()).is_err() {
                return;
            }
        }
    }
    eprintln!("the space closed the tunnel");
}
