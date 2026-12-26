//! `divergent-server`: one space without an app (docs/architecture/server.md "What runs"), for development. It opens the
//! space in the folder it is given and speaks the client protocol on its own input and output, one JSON message per
//! line: there is no tunnel, no manager and no encryption at rest yet, so it must never hold anyone's real data.
//!
//! `divergent-server --data <folder>` runs until it is stopped. Nothing has to be closed first: the store survives being
//! killed.

use std::fs::{File, OpenOptions};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use divergent_host::secrets::{self, FileStore};
use divergent_host::{Bundle, HostConfig};
use serde_json::json;

/// Marks a folder as this program's.
const MARK: &str = "divergent-server.json";

struct Stderr;

impl log::Log for Stderr {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Info
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            eprintln!("{} {}", record.level(), record.args());
        }
    }

    fn flush(&self) {}
}

fn main() {
    let _ = log::set_logger(&Stderr).map(|()| log::set_max_level(log::LevelFilter::Info));
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [flag, data] = arguments.as_slice() else { stop("Usage: divergent-server --data <folder>") };
    if flag != "--data" {
        stop("Usage: divergent-server --data <folder>");
    }
    // Held until the process ends.
    let _mark = claim(Path::new(data)).unwrap_or_else(|error| stop(&error));
    run(&PathBuf::from(data));
}

fn stop(why: &str) -> ! {
    eprintln!("{why}");
    std::process::exit(2)
}

/// Takes the folder for this process. One that holds anything else, such as the app's own data, is refused, and so is
/// one another server has open: a space has one writer.
fn claim(data: &Path) -> Result<File, String> {
    std::fs::create_dir_all(data).map_err(|e| format!("{} can't be used: {e}", data.display()))?;
    let mark = data.join(MARK);
    let empty = std::fs::read_dir(data).map_err(|e| format!("{} can't be read: {e}", data.display()))?.next().is_none();
    if !empty && !mark.is_file() {
        return Err(format!("{} holds something else. Name a new or empty folder.", data.display()));
    }
    let mut file = OpenOptions::new().read(true).append(true).create(true).open(&mark).map_err(|e| format!("{} can't be written: {e}", mark.display()))?;
    file.try_lock().map_err(|_| format!("Another divergent-server has {} open.", data.display()))?;
    if file.metadata().is_ok_and(|meta| meta.len() == 0) {
        writeln!(file, "{}", json!({ "layout": 1 })).map_err(|e| format!("{} can't be written: {e}", mark.display()))?;
    }
    Ok(file)
}

fn run(data: &Path) {
    let space = data.join("space");
    if let Err(error) = std::fs::create_dir_all(&space) {
        stop(&format!("{} can't be written: {error}", space.display()));
    }
    secrets::use_store(FileStore::new(space.join("keys")));
    // A model key for this process only, such as DEEPSEEK_API_KEY.
    for service in secrets::SERVICES {
        if let Some(key) = std::env::var(format!("{}_API_KEY", service.to_uppercase())).ok().filter(|key| !key.is_empty()) {
            secrets::set_process_key(service, &key);
        }
    }
    let config = HostConfig {
        datasets_dir: space.join("datasets"),
        vault_dir: space.join("vault"),
        data_dir: space,
        bundle: Bundle::Embedded,
        // Neither a Mac nor a phone: the agent offers none of their tools.
        boot: json!({ "device": { "kind": "server", "platform": "server" }, "options": {}, "restored": false }),
        mac_tools: false,
    };
    let host = divergent_host::start(config, |message| {
        // Whoever read this may be gone; the space goes on.
        let _ = writeln!(std::io::stdout().lock(), "{message}");
    });
    for line in std::io::stdin().lock().lines().map_while(Result::ok).filter(|line| !line.trim().is_empty()) {
        match serde_json::from_str::<serde_json::Value>(&line) {
            Ok(message) if message.is_object() => host.client(line),
            _ => log::warn!("not a message, so it was ignored: one JSON object per line"),
        }
    }
    // Its input ended, as under launchd, which gives it none: the bots go on.
    loop {
        std::thread::park();
    }
}
