//! Runs the bundled agent on divergent-host without the UI, for development:
//! `DEEPSEEK_API_KEY=… cargo run --example agent -- '{"type":"submit","text":"Hi"}'`.
//! Keys come from the environment into this process only.

use std::time::Duration;

struct Stderr;
impl log::Log for Stderr {
    fn enabled(&self, m: &log::Metadata) -> bool { m.level() <= log::Level::Info }
    fn log(&self, r: &log::Record) { if self.enabled(r.metadata()) { eprintln!("LOG {} {}", r.level(), r.args()); } }
    fn flush(&self) {}
}

fn main() {
    let _ = log::set_logger(&Stderr).map(|()| log::set_max_level(log::LevelFilter::Info));
    let dir = std::env::temp_dir().join(std::env::var("EXAMPLE_DIR").unwrap_or_else(|_| "divergent-agent-example".into()));
    std::fs::create_dir_all(&dir).unwrap();
    for (var, service) in [("DEEPSEEK_API_KEY", "deepseek"), ("OPENAI_API_KEY", "openai")] {
        if let Ok(value) = std::env::var(var) {
            if !value.is_empty() {
                divergent_native::secrets::set_process_key(service, &value);
            }
        }
    }
    // An MCP server's token for this run only: EXAMPLE_MCP_ID, EXAMPLE_MCP_URL and EXAMPLE_MCP_TOKEN.
    if let (Ok(id), Ok(url), Ok(token)) = (std::env::var("EXAMPLE_MCP_ID"), std::env::var("EXAMPLE_MCP_URL"), std::env::var("EXAMPLE_MCP_TOKEN")) {
        let origin = divergent_native::secrets::origin_of(&reqwest::Url::parse(&url).unwrap());
        let stored = serde_json::json!({ "origin": origin, "value": format!("Bearer {token}") }).to_string();
        divergent_native::secrets::set_process_key(&format!("mcp-{id}"), &stored);
    }
    // EXAMPLE_TENANT runs on an app's own tenant folder (while that app is stopped); EXAMPLE_VAULT names its vault.
    let tenant = std::env::var("EXAMPLE_TENANT").map(std::path::PathBuf::from).unwrap_or_else(|_| dir.join("tenant"));
    let vault = std::env::var("EXAMPLE_VAULT").map(std::path::PathBuf::from).unwrap_or_else(|_| dir.join("vault"));
    let program_dir = tenant.clone();
    // As the app's launch: a staged restore applies first, and the store learns it was restored.
    std::fs::create_dir_all(&tenant).unwrap();
    divergent_native::secrets::set_fallback_dir(tenant.clone());
    let restored_vault = divergent_native::host::backup::apply_staged(&tenant, &tenant.join("datasets"));
    let restored = std::fs::remove_file(tenant.join("restored")).is_ok();
    let vault = restored_vault.or_else(|| std::fs::read_to_string(tenant.join("vault-location")).ok().map(|s| std::path::PathBuf::from(s.trim()))).unwrap_or(vault);
    // The bundle this was built with, or EXAMPLE_BUNDLE's JavaScript file.
    let bundle = match std::env::var("EXAMPLE_BUNDLE") {
        Ok(path) => divergent_native::host::Bundle::Source(std::fs::read_to_string(path).unwrap()),
        Err(_) => divergent_native::host::Bundle::Embedded,
    };
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    let host = divergent_native::host::start(
        divergent_native::host::HostConfig {
            datasets_dir: tenant.join("datasets"),
            data_dir: tenant.clone(),
            vault_dir: vault.clone(),
            bundle,
            boot: serde_json::json!({ "device": { "kind": "mac", "platform": "macos" }, "options": {}, "restored": restored }),
        },
        move |message| {
            let _ = tx.send(message);
        },
    );
    // A local program approved for this run (as Settings does after authentication): EXAMPLE_PROGRAM_ID and
    // EXAMPLE_PROGRAM (`{ command, args, env }`).
    if let (Ok(id), Ok(program)) = (std::env::var("EXAMPLE_PROGRAM_ID"), std::env::var("EXAMPLE_PROGRAM")) {
        std::fs::create_dir_all(&program_dir).unwrap();
        divergent_native::host::program::set_dir(program_dir.clone());
        divergent_native::host::program::approve(&id, &serde_json::from_str(&program).unwrap()).unwrap();
    }
    // SSH hosts approved for this run: EXAMPLE_SSH as `{ "<id>": { alias, user?, port? }, … }`.
    if let Ok(hosts) = std::env::var("EXAMPLE_SSH") {
        std::fs::create_dir_all(&program_dir).unwrap();
        divergent_native::host::ssh::set_dir(program_dir.clone());
        let hosts: serde_json::Value = serde_json::from_str(&hosts).unwrap();
        for (id, host) in hosts.as_object().unwrap() {
            divergent_native::host::ssh::approve(id, host).unwrap();
        }
    }
    // The local shell for this run (its helper must be running): EXAMPLE_SHELL_USER.
    if let Ok(user) = std::env::var("EXAMPLE_SHELL_USER") {
        std::fs::create_dir_all(&program_dir).unwrap();
        divergent_native::host::shell::set_dir(program_dir.clone());
        let status = divergent_native::host::shell::status();
        // Enabling again makes a new permission revision, which would void approvals still waiting.
        if status["enabled"] != serde_json::Value::Bool(true) || status["user"].as_str() != Some(user.as_str()) {
            divergent_native::host::shell::setup(&user).unwrap();
            divergent_native::host::shell::enable().unwrap();
        }
    }
    // Webhooks for this run: EXAMPLE_WEBHOOK_PORT listens there; the new signing key goes to EXAMPLE_WEBHOOK_KEY_FILE.
    if let Ok(port) = std::env::var("EXAMPLE_WEBHOOK_PORT") {
        divergent_native::secrets::set_fallback_dir(program_dir.clone());
        divergent_native::host::webhook::start(program_dir.clone(), host.clone());
        let enabled = divergent_native::host::webhook::enable(port.parse().unwrap()).unwrap();
        if let Ok(path) = std::env::var("EXAMPLE_WEBHOOK_KEY_FILE") {
            std::fs::write(path, enabled["key"].as_str().unwrap()).unwrap();
        }
    }
    // Backups for this run: EXAMPLE_BACKUP_FOLDER turns them on (the recovery code goes to EXAMPLE_BACKUP_CODE_FILE)
    // and backs up now; EXAMPLE_RESTORE (`file|code|vault folder`) restores for the next launch.
    divergent_native::host::backup::start(divergent_native::host::backup::Paths { tenant: tenant.clone(), vault: vault.clone(), datasets: tenant.join("datasets") });
    if let Ok(folder) = std::env::var("EXAMPLE_BACKUP_FOLDER") {
        let enabled = divergent_native::host::backup::enable(&folder).unwrap();
        if let Ok(path) = std::env::var("EXAMPLE_BACKUP_CODE_FILE") {
            std::fs::write(path, enabled["code"].as_str().unwrap()).unwrap();
        }
        eprintln!("BACKUP {:?}", divergent_native::host::backup::back_up_now());
    }
    if let Ok(spec) = std::env::var("EXAMPLE_RESTORE") {
        let parts: Vec<&str> = spec.splitn(3, '|').collect();
        eprintln!("RESTORE {:?}", divergent_native::host::backup::restore(parts[0], parts[1], parts[2]));
    }
    // Messages in order; `sleep:<seconds>` waits between them.
    let messages: Vec<String> = std::env::args().skip(1).collect();
    let feeder = host.clone();
    std::thread::spawn(move || {
        for message in messages {
            if let Some(secs) = message.strip_prefix("sleep:") {
                std::thread::sleep(Duration::from_secs_f64(secs.parse().unwrap_or(1.0)));
            } else {
                feeder.client(message);
            }
        }
    });
    let quiet: u64 = std::env::var("QUIET_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(60);
    while let Ok(message) = rx.recv_timeout(Duration::from_secs(quiet)) {
        println!("{message}");
        if message.contains("\"type\":\"answer\"") && std::env::var("UNTIL_ANSWER").is_ok() {
            break;
        }
    }
}
