//! The agent boots on the host as in the app: from the bytecode this build embeds, on an empty tenant. A process of its
//! own, since the host keeps its folders and keys per process.

use std::path::Path;
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use divergent_native::host::{Bundle, Host, HostConfig, start};
use serde_json::{Value, json};

fn boot(dir: &Path, bundle: Bundle) -> (Host, Receiver<Value>) {
    let (sender, messages) = std::sync::mpsc::channel();
    let tenant = dir.join("tenant");
    std::fs::create_dir_all(&tenant).unwrap();
    let config = HostConfig {
        datasets_dir: tenant.join("datasets"),
        vault_dir: dir.join("vault"),
        data_dir: tenant,
        bundle,
        boot: json!({ "device": { "kind": "mac", "platform": "macos" }, "options": {}, "restored": false }),
    };
    let host = start(config, move |message| drop(sender.send(serde_json::from_str(&message).unwrap())));
    (host, messages)
}

/// The next message of type `kind`; one that reports a failure fails the test.
fn next(messages: &Receiver<Value>, kind: &str) -> Value {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let message = messages.recv_timeout(deadline.saturating_duration_since(Instant::now())).unwrap_or_else(|_| panic!("no {kind} message"));
        let found = message["type"].as_str().unwrap_or_default().to_owned();
        assert!(found != "fatal" && found != "unhandled-rejection", "{message}");
        if found == kind {
            return message;
        }
    }
}

#[test]
fn the_agent_boots_from_the_embedded_bytecode_and_from_source() {
    let dir = std::env::temp_dir().join(format!("divergent-boot-{}", std::process::id()));
    // Keys come from a file in the folder, never this Mac's Keychain.
    // SAFETY: this test is alone in its process, and no thread runs yet.
    unsafe { std::env::set_var("DIVERGENT_DEV_KEYFILE", "1") };
    divergent_native::secrets::set_fallback_dir(dir.clone());
    let source = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/agent.js")).unwrap();
    for (name, bundle) in [("embedded", Bundle::Embedded), ("source", Bundle::Source(source))] {
        let (host, messages) = boot(&dir.join(name), bundle);
        next(&messages, "ready");
        host.client(json!({ "type": "hello" }).to_string());
        let state = next(&messages, "state");
        assert!(state["bots"][0]["name"] == "Jarvis", "{name}: {state}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
