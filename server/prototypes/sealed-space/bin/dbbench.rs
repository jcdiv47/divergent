//! dbbench <store> <hex key or ->: what encryption costs on a real store, outside the agent.
use rusqlite::{Connection, OpenFlags};
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let key = (a[2] != "-").then(|| {
        let mac = divergent_host::webhook::hmac_sha256(&[7; 32], b"runtime.sqlite");
        mac.iter().map(|b| format!("{b:02x}")).collect::<String>()
    });
    let open = |p: &str, k: &Option<String>| { let c = Connection::open_with_flags(p, OpenFlags::SQLITE_OPEN_READ_WRITE).unwrap(); if let Some(k) = k { c.execute_batch(&format!("PRAGMA key = \"x'{k}'\";")).unwrap(); } c };
    let ms = |f: &mut dyn FnMut()| { let mut t: Vec<f64> = (0..7).map(|_| { let s = Instant::now(); f(); s.elapsed().as_secs_f64() * 1e3 }).collect(); t.sort_by(f64::total_cmp); t[3] };
    let c = open(&a[1], &key);
    c.execute_batch("PRAGMA wal_checkpoint(TRUNCATE)").ok();
    let size = std::fs::metadata(&a[1]).unwrap().len() as f64 / 1e6;
    let n: i64 = c.query_row("SELECT max(id) FROM pi_entries", [], |r| r.get(0)).unwrap();
    println!("store {size:.1} MB, last entry {n}, SQLite {}", rusqlite::version());
    println!("open + first query        {:8.3} ms", ms(&mut || { let c = open(&a[1], &key); c.query_row("SELECT count(*) FROM sqlite_master", [], |r| r.get::<_, i64>(0)).unwrap(); }));
    println!("200 random entries, cold  {:8.3} ms", ms(&mut || { let c = open(&a[1], &key); let mut s = c.prepare("SELECT * FROM pi_entries WHERE id >= ?1 LIMIT 1").unwrap(); for i in 0..200i64 { let mut r = s.query([(i * 7919) % n]).unwrap(); r.next().unwrap(); } }));
    println!("scan every page           {:8.3} ms", ms(&mut || { let c = open(&a[1], &key); let ok: String = c.query_row("PRAGMA quick_check", [], |r| r.get(0)).unwrap(); assert_eq!(ok, "ok"); }));
    let copy = format!("{}.copy", a[1]);
    println!("VACUUM INTO (backup)      {:8.3} ms", ms(&mut || { let _ = std::fs::remove_file(&copy); c.execute("VACUUM INTO ?1", [&copy]).unwrap(); }));
    let head = std::fs::read(&copy).unwrap();
    println!("the copy: plain header {}, opens with the key {}", head.starts_with(b"SQLite format"), open(&copy, &key).query_row("PRAGMA integrity_check", [], |r| r.get::<_, String>(0)).unwrap());
    if key.is_some() {
        println!("cipher {}", c.query_row("PRAGMA cipher_version", [], |r| r.get::<_, String>(0)).unwrap());
        println!("cipher_integrity_check rows (0 = good) {}", c.prepare("PRAGMA cipher_integrity_check").unwrap().query_map([], |r| r.get::<_, String>(0)).unwrap().count());
        println!("wrong key: {:?}", open(&a[1], &Some("00".repeat(32))).query_row("SELECT count(*) FROM sqlite_master", [], |r| r.get::<_, i64>(0)).unwrap_err().to_string());
        let mut bytes = head; let at = bytes.len() / 2; bytes[at] ^= 1; std::fs::write(&copy, bytes).unwrap();
        println!("one changed bit: {:?}", open(&copy, &key).query_row("PRAGMA quick_check", [], |r| r.get::<_, String>(0)));
    }
    let _ = std::fs::remove_file(&copy);
}
