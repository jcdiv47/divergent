//! A device without an app, for tests and for trying a server out. It keeps its keys in a folder, dials a space and
//! carries the client protocol between it and this process's input and output, checking the roster as an app has to.
//!
//! - `device new <folder> <name>` makes its keys and says its public half, which another device adds to the roster.
//! - `device first <folder>` says the entry with which the first device signs itself in; `divergent-server tunnel first`
//!   takes it. The key a recovery code would give goes to `recovery` in the folder.
//! - `device dial <folder> <file with the space's address>` sends each line it reads. A line `sign <message>` is signed
//!   with the approval key, `add <public half>` and `remove <id>` change the roster, `key <base64>` unlocks and keeps the
//!   key, and `unlock` uses the one it kept. A new space key it is sent is kept once it opened the space.

use std::io::{BufRead, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use divergent_roster::{Roster, command_bytes, entry_bytes, seal};
use divergent_tunnel::{Client, generate_keys};
use p256::ecdsa::signature::Signer;
use p256::ecdsa::{DerSignature, SigningKey};
use serde_json::{Value, json};

/// The client protocol's port inside the tunnel.
const PORT: u16 = 7331;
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
            let folder = Path::new(folder);
            let (device, recovery) = (device(folder), new_key());
            write(folder, "recovery", &STANDARD.encode(recovery.to_bytes()));
            println!("{}", signed(folder, json!({ "op": "first", "by": device["id"], "device": device, "recovery": public(&recovery) })));
        }
        ["dial", folder, address] => dial(Path::new(folder), Path::new(address)),
        _ => eprintln!("device new <folder> <name> | device first <folder> | device dial <folder> <address file>"),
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

/// What a line of input sends.
fn message(folder: &Path, roster: &Roster, line: &str) -> Result<String, serde_json::Error> {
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
    {
        let (conn, roster, folder) = (conn.clone(), roster.clone(), folder.to_owned());
        std::thread::spawn(move || {
            for line in std::io::stdin().lock().lines().map_while(Result::ok) {
                let sent = message(&folder, &roster.lock().unwrap(), &line);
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
                let private = STANDARD.decode(read(&folder.join("sealing"))).unwrap();
                match seal::open(sealed, roster.lock().unwrap().space(), device(folder)["id"].as_str().unwrap(), &private) {
                    // Tried at once, and kept beside the one it has until it opened the space.
                    Some(key) => {
                        let key = STANDARD.encode(&*key);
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
            let mut to = std::io::stdout().lock();
            if to.write_all(&line).and_then(|()| to.flush()).is_err() {
                return;
            }
        }
    }
    eprintln!("the space closed the tunnel");
}
