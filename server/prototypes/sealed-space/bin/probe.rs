//! probe <dir> <plain|sealed> <bundle> <options json> <op json>...   `kill:<n>` ends this process with SIGKILL after n
//! partial answers.
use std::time::{Duration, Instant};
use divergent_host::{Bundle, HostConfig, secrets, start};
use serde_json::{Value, json};
struct Err2; impl log::Log for Err2 { fn enabled(&self, m: &log::Metadata) -> bool { m.level() <= log::Level::Warn } fn log(&self, r: &log::Record) { if self.enabled(r.metadata()) { eprintln!("LOG {} {}", r.level(), r.args()) } } fn flush(&self) {} }
fn main() {
    let _ = log::set_logger(&Err2).map(|()| log::set_max_level(log::LevelFilter::Warn));
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&a[1]);
    std::fs::create_dir_all(&dir).unwrap();
    let began = Instant::now();
    if a[2] == "sealed" || a[2] == "kept" {
        let key = if a[2] == "kept" { kept() } else { [7; 32] };
        let n = divergent_host::seal_with(dir.join("sealed"), key);
        eprintln!("{}", json!({ "sealed_files": n, "index_ms": began.elapsed().as_secs_f64() * 1e3 }));
    }
    secrets::set_process_key("deepseek", "none");
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    let host = start(HostConfig { data_dir: dir.join("tenant"), vault_dir: dir.join("vault"), datasets_dir: dir.join("datasets"), bundle: Bundle::Source(std::fs::read_to_string(&a[3]).unwrap()),
        boot: json!({ "device": { "kind": "server", "platform": "server" }, "options": serde_json::from_str::<Value>(&a[4]).unwrap(), "restored": false }), mac_tools: false }, move |m| { let _ = tx.send(m); });
    let mut kill = usize::MAX;
    let mut left = 0;
    let mut png = std::io::Cursor::new(Vec::new());
    image::RgbImage::from_fn(300, 200, |x, y| image::Rgb([x as u8, y as u8, 9])).write_to(&mut png, image::ImageFormat::Png).unwrap();
    let old = dir.join("old-plain.sqlite");
    if a.iter().any(|a| a.contains("\"files\"")) { let _ = std::fs::remove_file(&old); rusqlite::Connection::open(&old).unwrap().execute_batch("CREATE TABLE t (Date TEXT, Amount REAL); INSERT INTO t VALUES ('2025-01-01', 5), ('2025-01-02', 6);").unwrap(); }
    use base64::Engine; let b64 = base64::engine::general_purpose::STANDARD;
    for op in &a[5..] {
        if let Some(n) = op.strip_prefix("kill:") { kill = n.parse().unwrap(); continue; }
        let mut op: Value = serde_json::from_str(op).unwrap();
        if op["op"] == "files" { op["png"] = json!(b64.encode(png.get_ref())); op["sqlite"] = json!(b64.encode(std::fs::read(&old).unwrap())); }
        host.client(op.to_string()); left += 1;
    }
    let mut partial = 0;
    while left > 0 || kill != usize::MAX {
        let m = rx.recv_timeout(Duration::from_secs(std::env::var("SILENT").ok().and_then(|s| s.parse().ok()).unwrap_or(100))).expect("silent");
        let v: Value = serde_json::from_str(&m).unwrap();
        match v["type"].as_str().unwrap_or("") {
            "ready" => eprintln!("{}", json!({ "ready_ms": began.elapsed().as_secs_f64() * 1e3 })),
            "probe" => { println!("{v}"); left -= 1; }
            "fatal" | "unhandled-rejection" => { println!("{v}"); if v["type"] == "fatal" { std::process::exit(1) } }
            t if t.contains("live") || t.contains("stream") => { partial += 1; if partial >= kill { eprintln!("killed after {partial} partials"); std::process::Command::new("kill").args(["-9", &std::process::id().to_string()]).status().unwrap(); } }
            _ => {}
        }
    }
    let _ = left;
    // As a server that stops: nothing closes the store.
    std::process::exit(0);
}

/// The space key from the keeper at the other end of fd 3; the first time, from a device (played here), for the keeper.
fn kept() -> [u8; 32] {
    use std::io::{Read, Write}; use std::os::fd::FromRawFd;
    let mut keeper = unsafe { std::os::unix::net::UnixStream::from_raw_fd(3) };
    keeper.write_all(b"G").unwrap();
    let mut there = [0]; keeper.read_exact(&mut there).unwrap();
    let mut key = [7u8; 32];
    if there == *b"K" { keeper.read_exact(&mut key).unwrap(); eprintln!("space {}: unlocked by the keeper", std::process::id()); }
    else { eprintln!("space {}: locked; a device sends the key", std::process::id()); keeper.write_all(b"S").unwrap(); keeper.write_all(&key).unwrap(); }
    std::mem::forget(keeper);
    key
}
