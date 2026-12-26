//! probe <folder> <plain|sealed> <bundle> <options json> <op json>…: runs a test bundle of the agent core
//! (server/bench/README.md) on the host, on plain files or in a sealed space, and prints what each op resolves.
//! `kill:<n>` ends this process with SIGKILL after n partial answers.

use std::sync::Arc;
use std::time::{Duration, Instant};

use base64::Engine;
use divergent_host::files::{Files, PlainFiles};
use divergent_host::sealed::Space;
use divergent_host::{Bundle, HostConfig, secrets, start};
use serde_json::{Value, json};

struct Stderr;

impl log::Log for Stderr {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Warn
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            eprintln!("LOG {} {}", record.level(), record.args());
        }
    }

    fn flush(&self) {}
}

fn main() {
    let _ = log::set_logger(&Stderr).map(|()| log::set_max_level(log::LevelFilter::Warn));
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [dir, kind, bundle, options, ops @ ..] = arguments.as_slice() else {
        eprintln!("Usage: probe <folder> <plain|sealed> <bundle> <options json> <op json>…");
        std::process::exit(2)
    };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(dir.join("tenant")).unwrap();
    let began = Instant::now();
    let files: Arc<dyn Files> = match kind.as_str() {
        "plain" => Arc::new(PlainFiles::new(dir.join("tenant"), dir.join("vault"), dir.join("datasets"))),
        "sealed" => Arc::new(Space::open(&dir.join("space"), divergent_key::Key::of(&[7; 32]).unwrap()).unwrap()),
        other => panic!("neither plain nor sealed: {other}"),
    };
    let opened = began.elapsed();
    secrets::set_process_key("deepseek", "none");
    let (sender, said) = std::sync::mpsc::channel::<String>();
    let config = HostConfig {
        files,
        bundle: Bundle::Source(std::fs::read_to_string(bundle).unwrap()),
        boot: json!({ "device": { "kind": "server", "platform": "server" }, "options": serde_json::from_str::<Value>(options).unwrap(), "restored": false }),
        mac_tools: false,
    };
    let host = start(config, move |message| drop(sender.send(message)));
    let (mut left, mut kill) = (0, None);
    for op in ops {
        if let Some(n) = op.strip_prefix("kill:") {
            kill = Some(n.parse::<usize>().unwrap());
            continue;
        }
        let mut op: Value = serde_json::from_str(op).unwrap();
        if op["op"] == "files" {
            (op["png"], op["sqlite"]) = (json!(picture()), json!(database(&dir)));
        }
        host.client(op.to_string());
        left += 1;
    }
    let silent = std::env::var("SILENT").ok().and_then(|seconds| seconds.parse().ok()).unwrap_or(100);
    let mut partial = 0;
    while left > 0 || kill.is_some() {
        let message = said.recv_timeout(Duration::from_secs(silent)).expect("silent");
        let message: Value = serde_json::from_str(&message).unwrap();
        match message["type"].as_str().unwrap_or_default() {
            "ready" => eprintln!("{}", json!({ "files_open_ms": opened.as_secs_f64() * 1e3, "ready_ms": began.elapsed().as_secs_f64() * 1e3 })),
            "probe" => {
                println!("{message}");
                left -= 1;
            }
            "fatal" => {
                println!("{message}");
                std::process::exit(1);
            }
            "unhandled-rejection" => println!("{message}"),
            kind if kind.contains("live") || kind.contains("stream") => {
                partial += 1;
                if kill.is_some_and(|kill| partial >= kill) {
                    eprintln!("killed after {partial} partials");
                    std::process::Command::new("kill").args(["-9", &std::process::id().to_string()]).status().unwrap();
                }
            }
            _ => {}
        }
    }
    // As a server that stops: nothing closes the store.
    std::process::exit(0);
}

fn picture() -> String {
    let mut png = std::io::Cursor::new(Vec::new());
    image::RgbImage::from_fn(300, 200, |x, y| image::Rgb([x as u8, y as u8, 9])).write_to(&mut png, image::ImageFormat::Png).unwrap();
    base64::engine::general_purpose::STANDARD.encode(png.get_ref())
}

/// A database to import, made outside the space.
fn database(dir: &std::path::Path) -> String {
    let file = dir.join("import.sqlite");
    let _ = std::fs::remove_file(&file);
    let made = rusqlite::Connection::open(&file).unwrap();
    made.execute_batch("CREATE TABLE t (Date TEXT, Amount REAL); INSERT INTO t VALUES ('2025-01-01', 5), ('2025-01-02', 6);").unwrap();
    drop(made);
    let bytes = std::fs::read(&file).unwrap();
    std::fs::remove_file(&file).unwrap();
    base64::engine::general_purpose::STANDARD.encode(bytes)
}
