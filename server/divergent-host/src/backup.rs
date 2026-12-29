//! Backups on the Mac (docs/architecture/host.md "Backups", vault.md "Backups and restore"). Once a night, after 03:00
//! local time, the Mac seals the vault folder (without `.divergent/`, whose index is rebuilt), the private datasets and
//! a consistent snapshot of the runtime store (SQLite `VACUUM INTO`, integrity-checked) into one archive, encrypted
//! with AES-256-GCM under a key derived from the backup key. The backup key lives in the Keychain and is shown once as
//! a recovery code; without it a backup file is unreadable, so copies can go anywhere. Keys and tokens live in the
//! Keychain, never in the store or the vault, so no backup holds one. It keeps 7 daily and 4 weekly backups.
//!
//! Restore (with authentication and the recovery code) checks the archive, writes the vault to a folder you choose and
//! stages the store and datasets for the next launch; then the previous store moves to a private recovery folder.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use aes_gcm::aead::{Aead, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce};
use serde_json::{Value as JsonValue, json};

use super::webhook::hmac_sha256;

const KEY: &str = "private-backup-key";
const MAGIC: &[u8; 8] = b"DIVBAK01";
const EXTENSION: &str = "divergentbackup";

#[derive(Clone)]
pub struct Paths {
    pub tenant: PathBuf,
    pub vault: PathBuf,
    pub datasets: PathBuf,
}

static PATHS: OnceLock<Paths> = OnceLock::new();
static RUNNING: Mutex<bool> = Mutex::new(false);

fn file() -> Option<PathBuf> {
    Some(PATHS.get()?.tenant.join("backups.json"))
}

fn config() -> JsonValue {
    file().and_then(|p| std::fs::read_to_string(p).ok()).and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_else(|| json!({}))
}

fn save_config(value: &JsonValue) -> Result<(), String> {
    std::fs::write(file().ok_or("The agent is not running")?, value.to_string()).map_err(|e| e.to_string())
}

fn update(change: impl FnOnce(&mut serde_json::Map<String, JsonValue>)) -> Result<(), String> {
    let mut value = config();
    if !value.is_object() {
        value = json!({});
    }
    change(value.as_object_mut().unwrap());
    save_config(&value)
}

// ---- the recovery code ----------------------------------------------------------------------------------------------

const ALPHABET: &[u8; 32] = b"ABCDEFGHJKMNPQRSTVWXYZ0123456789";

/// The backup key as a recovery code: Crockford-style base32 (no I, L, O, U) in groups of four.
pub fn recovery_code(key: &[u8; 32]) -> String {
    let mut bits = 0u32;
    let mut count = 0;
    let mut out = String::new();
    for byte in key {
        bits = (bits << 8) | *byte as u32;
        count += 8;
        while count >= 5 {
            count -= 5;
            out.push(ALPHABET[((bits >> count) & 31) as usize] as char);
        }
    }
    if count > 0 {
        out.push(ALPHABET[((bits << (5 - count)) & 31) as usize] as char);
    }
    out.as_bytes().chunks(4).map(|c| std::str::from_utf8(c).unwrap()).collect::<Vec<_>>().join("-")
}

/// Reads a recovery code back, forgiving case, spaces, dashes and the letters people confuse with digits.
pub fn parse_code(code: &str) -> Result<[u8; 32], String> {
    let mut bits = 0u64;
    let mut count = 0;
    let mut out = Vec::with_capacity(32);
    for c in code.chars().filter(|c| !c.is_whitespace() && *c != '-') {
        let c = match c.to_ascii_uppercase() {
            'O' => '0',
            'I' | 'L' => '1',
            c => c,
        };
        let value = ALPHABET.iter().position(|a| *a as char == c).ok_or("That recovery code has a character that isn't in any code.")? as u64;
        bits = (bits << 5) | value;
        count += 5;
        if count >= 8 {
            count -= 8;
            out.push(((bits >> count) & 0xff) as u8);
        }
    }
    out.try_into().map_err(|_| "That recovery code is the wrong length.".to_owned())
}

fn cipher(key: &[u8; 32]) -> Aes256Gcm {
    let derived = hmac_sha256(key, b"divergent backup v1");
    Aes256Gcm::new_from_slice(&derived).expect("a 32-byte key")
}

fn backup_key() -> Option<[u8; 32]> {
    let hex = crate::secrets::private_get(KEY)?;
    let bytes: Vec<u8> = (0..hex.len()).step_by(2).filter_map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok()).collect();
    bytes.try_into().ok()
}

// ---- the archive ----------------------------------------------------------------------------------------------------

fn push(out: &mut Vec<u8>, root: &str, path: &str, bytes: &[u8]) {
    let header = json!({ "root": root, "path": path }).to_string();
    out.extend_from_slice(&(header.len() as u32).to_be_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&(bytes.len() as u64).to_be_bytes());
    out.extend_from_slice(bytes);
}

/// Regular files below `dir`, relative, skipping links and `.divergent/`; none when there is no `dir`. A folder that
/// can't be read is an error: a backup without it would look complete.
fn files(dir: &Path) -> Result<Vec<String>, String> {
    fn walk(base: &Path, dir: &Path, out: &mut Vec<String>) -> Result<(), String> {
        let unreadable = |e: std::io::Error| format!("{} can't be read: {e}", dir.display());
        for entry in std::fs::read_dir(dir).map_err(unreadable)? {
            let entry = entry.map_err(unreadable)?;
            let kind = entry.file_type().map_err(unreadable)?;
            let path = entry.path();
            let relative = path.strip_prefix(base).unwrap_or(&path).to_string_lossy().into_owned();
            if kind.is_symlink() || relative == ".divergent" {
                continue;
            }
            if kind.is_dir() {
                walk(base, &path, out)?;
            } else if kind.is_file() {
                out.push(relative);
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    if dir.exists() {
        walk(dir, dir, &mut out)?;
    }
    out.sort();
    Ok(out)
}

/// A consistent copy of a SQLite database that passes an integrity check.
fn snapshot(database: &Path, scratch: &Path) -> Result<Vec<u8>, String> {
    let _ = std::fs::remove_file(scratch);
    let source = rusqlite::Connection::open_with_flags(database, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).map_err(|e| e.to_string())?;
    source.busy_timeout(Duration::from_secs(10)).map_err(|e| e.to_string())?;
    source.execute("VACUUM INTO ?1", [scratch.to_string_lossy()]).map_err(|e| format!("Couldn't snapshot {}: {e}", database.display()))?;
    check(scratch)?;
    let bytes = std::fs::read(scratch).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(scratch);
    Ok(bytes)
}

fn check(database: &Path) -> Result<(), String> {
    let copy = rusqlite::Connection::open_with_flags(database, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).map_err(|e| e.to_string())?;
    let verdict: String = copy.query_row("PRAGMA integrity_check", [], |row| row.get(0)).map_err(|e| e.to_string())?;
    if verdict != "ok" {
        return Err(format!("The store snapshot failed its integrity check: {verdict}"));
    }
    Ok(())
}

fn seal(paths: &Paths) -> Result<Vec<u8>, String> {
    let mut plain = Vec::new();
    push(&mut plain, "meta", "manifest.json", json!({ "version": 1, "createdAt": now_ms() }).to_string().as_bytes());
    let scratch = paths.tenant.join("backup-snapshot.sqlite");
    let store = paths.tenant.join("store/runtime.sqlite");
    push(&mut plain, "store", "runtime.sqlite", &snapshot(&store, &scratch)?);
    for relative in files(&paths.datasets)? {
        // SQLite's own side files belong to the live database: beside a snapshot they would damage it.
        if ["-wal", "-shm", "-journal"].iter().any(|side| relative.ends_with(side)) {
            continue;
        }
        let path = paths.datasets.join(&relative);
        let bytes = if relative.ends_with(".sqlite") { snapshot(&path, &scratch)? } else { std::fs::read(&path).map_err(|e| e.to_string())? };
        push(&mut plain, "data", &relative, &bytes);
    }
    for relative in files(&paths.vault)? {
        let bytes = std::fs::read(paths.vault.join(&relative)).map_err(|e| e.to_string())?;
        push(&mut plain, "vault", &relative, &bytes);
    }
    let key = backup_key().ok_or("Backups are off.")?;
    let mut nonce = [0u8; 12];
    getrandom::fill(&mut nonce).map_err(|e| e.to_string())?;
    let sealed = cipher(&key).encrypt(Nonce::from_slice(&nonce), plain.as_slice()).map_err(|_| "Encryption failed.".to_owned())?;
    let mut out = Vec::with_capacity(sealed.len() + 20);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&nonce);
    out.extend_from_slice(&sealed);
    Ok(out)
}

struct Entry {
    root: String,
    path: String,
    bytes: Vec<u8>,
}

fn open(sealed: &[u8], key: &[u8; 32]) -> Result<Vec<Entry>, String> {
    if sealed.len() < 20 || &sealed[..8] != MAGIC {
        return Err("That isn't a Divergent backup.".into());
    }
    let plain = cipher(key)
        .decrypt(Nonce::from_slice(&sealed[8..20]), &sealed[20..])
        .map_err(|_| "The recovery code doesn't open this backup, or the file is damaged.".to_owned())?;
    let mut entries = Vec::new();
    let mut at = 0usize;
    let take = |at: &mut usize, n: usize| -> Result<&[u8], String> {
        let slice = plain.get(*at..*at + n).ok_or("The backup is truncated.")?;
        *at += n;
        Ok(slice)
    };
    while at < plain.len() {
        let header_len = u32::from_be_bytes(take(&mut at, 4)?.try_into().unwrap()) as usize;
        let header: JsonValue = serde_json::from_slice(take(&mut at, header_len)?).map_err(|_| "The backup is damaged.")?;
        let len = u64::from_be_bytes(take(&mut at, 8)?.try_into().unwrap()) as usize;
        let bytes = take(&mut at, len)?.to_vec();
        let root = header["root"].as_str().unwrap_or_default().to_owned();
        let path = header["path"].as_str().unwrap_or_default().to_owned();
        // Paths come from the archive: only plain relative ones are written anywhere.
        if path.is_empty() || path.starts_with('/') || path.split('/').any(|p| p == ".." || p.is_empty()) {
            return Err("The backup holds a path that isn't allowed.".into());
        }
        entries.push(Entry { root, path, bytes });
    }
    Ok(entries)
}

// ---- making backups -------------------------------------------------------------------------------------------------

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// Local wall time as (date "YYYY-MM-DD", hour, ISO week key "YYYY-Www").
fn local_now() -> (String, u32, String) {
    local_at(now_ms())
}

/// The same for another moment, in ms since the epoch.
pub fn local_at(ms: u64) -> (String, u32, String) {
    let ms = ms as f64;
    let offset = super::services::zone_offset_minutes(String::new(), ms);
    let local_secs = (ms / 1000.0 + offset * 60.0) as i64;
    let days = local_secs.div_euclid(86_400);
    let hour = (local_secs.rem_euclid(86_400) / 3600) as u32;
    let (y, m, d) = civil(days);
    let weekday = (days + 3).rem_euclid(7); // 0 = Monday
    let thursday = days - weekday + 3;
    let (wy, _, _) = civil(thursday);
    let jan1 = days_from_civil(wy, 1, 1);
    let week = (thursday - jan1) / 7 + 1;
    (format!("{y:04}-{m:02}-{d:02}"), hour, format!("{wy:04}-W{week:02}"))
}

fn civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m as i64 + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Which of these dates, the newest first, keep their backup: the newest of each of the 7 newest days and of the 4 newest
/// weeks before those.
pub fn kept(dates: &[&str]) -> Vec<bool> {
    let (mut days, mut weeks) = (Vec::new(), Vec::new());
    let mut keep = |date: &str| {
        if days.iter().any(|day| day == date) {
            return false;
        }
        if days.len() < 7 {
            days.push(date.to_owned());
            return true;
        }
        let week = week_of(date);
        let new = weeks.len() < 4 && !weeks.contains(&week);
        if new {
            weeks.push(week);
        }
        new
    };
    dates.iter().map(|date| keep(date)).collect()
}

fn prune(folder: &Path) {
    let Ok(entries) = std::fs::read_dir(folder) else { return };
    let mut names: Vec<String> = entries
        .flatten()
        .filter_map(|e| e.file_name().to_str().map(str::to_owned))
        .filter(|n| n.starts_with("Divergent ") && n.ends_with(&format!(".{EXTENSION}")))
        .collect();
    names.sort_by(|a, b| b.cmp(a));
    let dates: Vec<&str> = names.iter().map(|name| name.get(10..20).unwrap_or_default()).collect();
    for (name, keep) in names.iter().zip(kept(&dates)) {
        if !keep {
            let _ = std::fs::remove_file(folder.join(name));
        }
    }
}

fn week_of(date: &str) -> String {
    let parts: Vec<i64> = date.split('-').filter_map(|p| p.parse().ok()).collect();
    if parts.len() != 3 {
        return String::new();
    }
    let days = days_from_civil(parts[0], parts[1] as u32, parts[2] as u32);
    let weekday = (days + 3).rem_euclid(7);
    let thursday = days - weekday + 3;
    let (wy, _, _) = civil(thursday);
    format!("{wy}-W{:02}", (thursday - days_from_civil(wy, 1, 1)) / 7 + 1)
}

/// Makes a backup now. Returns the file's path.
pub fn back_up_now() -> Result<String, String> {
    let paths = PATHS.get().ok_or("The agent is not running")?.clone();
    let saved = config();
    let folder = PathBuf::from(saved.get("folder").and_then(|v| v.as_str()).ok_or("Backups are off.")?);
    {
        let mut running = RUNNING.lock().unwrap();
        if *running {
            return Err("A backup is already running.".into());
        }
        *running = true;
    }
    let result = (|| {
        std::fs::create_dir_all(&folder).map_err(|e| format!("Couldn't use {}: {e}", folder.display()))?;
        let sealed = seal(&paths)?;
        let (date, _, _) = local_now();
        let stamp = {
            let ms = now_ms() as f64;
            let offset = super::services::zone_offset_minutes(String::new(), ms);
            let local = (ms / 1000.0 + offset * 60.0) as i64;
            format!("{:02}{:02}", local.rem_euclid(86_400) / 3600, local.rem_euclid(3600) / 60)
        };
        let target = folder.join(format!("Divergent {date} {stamp}.{EXTENSION}"));
        let tmp = target.with_extension("partial");
        std::fs::File::create(&tmp).and_then(|mut f| f.write_all(&sealed).and_then(|()| f.sync_all())).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, &target).map_err(|e| e.to_string())?;
        prune(&folder);
        Ok(target.display().to_string())
    })();
    *RUNNING.lock().unwrap() = false;
    let _ = update(|c| {
        c.insert("lastAt".into(), json!(now_ms()));
        match &result {
            Ok(path) => {
                c.insert("lastFile".into(), json!(path));
                c.insert("lastError".into(), JsonValue::Null);
                c.insert("lastDate".into(), json!(local_now().0));
            }
            Err(error) => {
                c.insert("lastError".into(), json!(error));
            }
        }
    });
    result
}

/// Starts the nightly schedule: a look every ten minutes; once a day after 03:00 local time.
pub fn start(paths: Paths) {
    let _ = PATHS.set(paths);
    super::runtime().spawn(async {
        loop {
            tokio::time::sleep(Duration::from_secs(60)).await;
            let saved = config();
            let (date, hour, _) = local_now();
            let due = saved.get("enabled").and_then(|v| v.as_bool()) == Some(true) && hour >= 3 && saved.get("lastDate").and_then(|v| v.as_str()) != Some(date.as_str());
            if due {
                let _ = tokio::task::spawn_blocking(back_up_now).await;
            }
            tokio::time::sleep(Duration::from_secs(9 * 60)).await;
        }
    });
}

pub fn status() -> JsonValue {
    let saved = config();
    json!({
        "enabled": saved.get("enabled").and_then(|v| v.as_bool()).unwrap_or(false),
        "folder": saved.get("folder").cloned().unwrap_or(JsonValue::Null),
        "lastAt": saved.get("lastAt").cloned().unwrap_or(JsonValue::Null),
        "lastFile": saved.get("lastFile").cloned().unwrap_or(JsonValue::Null),
        "lastError": saved.get("lastError").cloned().unwrap_or(JsonValue::Null),
        "running": *RUNNING.lock().unwrap(),
        "restoreStaged": staged_file().map(|p| p.exists()).unwrap_or(false),
    })
}

/// Turn On Backups (after device authentication): a new backup key, returned once as the recovery code.
pub fn enable(folder: &str) -> Result<JsonValue, String> {
    let folder = PathBuf::from(folder.trim());
    if !folder.is_absolute() {
        return Err("Choose a folder by its full path.".into());
    }
    std::fs::create_dir_all(&folder).map_err(|e| format!("Couldn't use {}: {e}", folder.display()))?;
    let mut key = [0u8; 32];
    getrandom::fill(&mut key).map_err(|e| e.to_string())?;
    crate::secrets::private_set(KEY, &key.iter().map(|b| format!("{b:02x}")).collect::<String>())?;
    update(|c| {
        c.insert("enabled".into(), json!(true));
        c.insert("folder".into(), json!(folder.display().to_string()));
        c.remove("lastDate");
    })?;
    Ok(json!({ "code": recovery_code(&key), "folder": folder.display().to_string() }))
}

/// Turn Off Backups: no more nightly backups; the key stays so existing files can be restored.
pub fn disable() -> Result<(), String> {
    update(|c| {
        c.insert("enabled".into(), json!(false));
    })
}

// ---- restore --------------------------------------------------------------------------------------------------------

fn staged_file() -> Option<PathBuf> {
    Some(PATHS.get()?.tenant.join("restore/staged.json"))
}

/// Restore (after device authentication): opens the backup with the recovery code, checks the store snapshot, writes
/// the vault into `vault_dir` (a new or empty folder), and stages the store and datasets for the next launch.
pub fn restore(file: &str, code: &str, vault_dir: &str) -> Result<JsonValue, String> {
    let paths = PATHS.get().ok_or("The agent is not running")?.clone();
    let key = parse_code(code)?;
    let mut sealed = Vec::new();
    std::fs::File::open(file.trim()).and_then(|mut f| f.read_to_end(&mut sealed)).map_err(|e| format!("Couldn't read that backup: {e}"))?;
    let entries = open(&sealed, &key)?;
    let vault = PathBuf::from(vault_dir.trim());
    if !vault.is_absolute() {
        return Err("Choose the restored vault's folder by its full path.".into());
    }
    if vault.exists() && std::fs::read_dir(&vault).map(|mut d| d.next().is_some()).unwrap_or(true) {
        return Err("Choose a new or empty folder for the restored vault.".into());
    }
    let stage = paths.tenant.join("restore");
    let _ = std::fs::remove_dir_all(&stage);
    std::fs::create_dir_all(stage.join("datasets")).map_err(|e| e.to_string())?;
    let mut store = false;
    let mut counts = (0usize, 0usize);
    for entry in &entries {
        let target = match entry.root.as_str() {
            "store" if entry.path == "runtime.sqlite" => {
                store = true;
                stage.join("runtime.sqlite")
            }
            "data" => {
                counts.1 += 1;
                stage.join("datasets").join(&entry.path)
            }
            "vault" => {
                counts.0 += 1;
                vault.join(&entry.path)
            }
            _ => continue,
        };
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(&target, &entry.bytes).map_err(|e| e.to_string())?;
    }
    if !store {
        return Err("That backup has no store snapshot.".into());
    }
    check(&stage.join("runtime.sqlite"))?;
    std::fs::write(stage.join("staged.json"), json!({ "vaultDir": vault.display().to_string(), "at": now_ms() }).to_string()).map_err(|e| e.to_string())?;
    // The recovery code is this backup's key: later backups on this Mac use it too.
    crate::secrets::private_set(KEY, &key.iter().map(|b| format!("{b:02x}")).collect::<String>())?;
    Ok(json!({ "vaultFiles": counts.0, "datasets": counts.1 }))
}

/// At launch, before the agent opens its store: a staged restore replaces the store and datasets (the previous ones
/// move to a private recovery folder) and sets the vault folder. Returns the vault folder when it applied one.
pub fn apply_staged(tenant: &Path, datasets: &Path) -> Option<PathBuf> {
    let stage = tenant.join("restore");
    let staged: JsonValue = serde_json::from_str(&std::fs::read_to_string(stage.join("staged.json")).ok()?).ok()?;
    let vault = PathBuf::from(staged["vaultDir"].as_str()?);
    let recovery = tenant.join("recovery").join(now_ms().to_string());
    std::fs::create_dir_all(&recovery).ok()?;
    for name in ["runtime.sqlite", "runtime.sqlite-wal", "runtime.sqlite-shm"] {
        let _ = std::fs::rename(tenant.join("store").join(name), recovery.join(name));
    }
    let _ = std::fs::rename(datasets, recovery.join("datasets"));
    let _ = std::fs::create_dir_all(tenant.join("store"));
    if std::fs::rename(stage.join("runtime.sqlite"), tenant.join("store/runtime.sqlite")).is_err() {
        log::error!("restore: the staged store couldn't be moved into place");
        return None;
    }
    let _ = std::fs::rename(stage.join("datasets"), datasets);
    let _ = std::fs::write(tenant.join("vault-location"), vault.display().to_string());
    // What shouldn't carry over unreviewed: webhooks (and their key) and approved local programs; the agent resets the
    // rest when the restored store opens.
    let _ = std::fs::remove_file(tenant.join("webhooks.json"));
    let _ = crate::secrets::private_delete("private-webhook-key");
    let _ = std::fs::remove_file(tenant.join("approved-programs.json"));
    let _ = std::fs::write(tenant.join("restored"), "1");
    let _ = std::fs::remove_dir_all(&stage);
    Some(vault)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovery_codes_round_trip() {
        let mut key = [0u8; 32];
        for (i, b) in key.iter_mut().enumerate() {
            *b = (i * 37 + 11) as u8;
        }
        let code = recovery_code(&key);
        assert_eq!(parse_code(&code).unwrap(), key);
        assert_eq!(parse_code(&code.to_lowercase().replace('-', " ")).unwrap(), key);
        assert!(parse_code("ABCD").is_err());
    }

    #[test]
    fn sealed_archives_open_only_with_their_key() {
        let key = [7u8; 32];
        let mut plain = Vec::new();
        push(&mut plain, "vault", "Jarvis/Notes/a.md", b"hello");
        let nonce = [1u8; 12];
        let mut sealed = MAGIC.to_vec();
        sealed.extend_from_slice(&nonce);
        sealed.extend_from_slice(&cipher(&key).encrypt(Nonce::from_slice(&nonce), plain.as_slice()).unwrap());
        let entries = open(&sealed, &key).unwrap();
        assert_eq!((entries[0].root.as_str(), entries[0].path.as_str(), entries[0].bytes.as_slice()), ("vault", "Jarvis/Notes/a.md", &b"hello"[..]));
        assert!(open(&sealed, &[8u8; 32]).is_err());
        let mut evil = Vec::new();
        push(&mut evil, "vault", "../escape", b"x");
        let mut sealed = MAGIC.to_vec();
        sealed.extend_from_slice(&nonce);
        sealed.extend_from_slice(&cipher(&key).encrypt(Nonce::from_slice(&nonce), evil.as_slice()).unwrap());
        assert!(open(&sealed, &key).is_err());
    }

    #[test]
    fn a_folder_that_cant_be_read_fails_the_backup() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("divergent-files-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("Jarvis")).unwrap();
        std::fs::write(dir.join("Jarvis/Facts.md"), "").unwrap();
        assert_eq!(files(&dir).unwrap(), ["Jarvis/Facts.md"]);
        assert!(files(&dir.join("missing")).unwrap().is_empty());
        let mode = |m| std::fs::set_permissions(dir.join("Jarvis"), std::fs::Permissions::from_mode(m)).unwrap();
        mode(0o000);
        let refused = files(&dir);
        mode(0o755);
        assert!(refused.unwrap_err().contains("can't be read"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn seven_days_and_four_weeks_are_kept() {
        // Every night from 1 November to 20 December, and twice on the last.
        let first = days_from_civil(2026, 11, 1);
        let mut dates: Vec<String> = (0..50).map(|n| civil(first + n)).map(|(y, m, d)| format!("{y:04}-{m:02}-{d:02}")).collect();
        dates.push(dates[49].clone());
        dates.reverse();
        let dates: Vec<&str> = dates.iter().map(String::as_str).collect();
        let left: Vec<&str> = dates.iter().zip(kept(&dates)).filter(|(_, keep)| *keep).map(|(date, _)| *date).collect();
        assert_eq!(left, ["2026-12-20", "2026-12-19", "2026-12-18", "2026-12-17", "2026-12-16", "2026-12-15", "2026-12-14", "2026-12-13", "2026-12-06", "2026-11-29", "2026-11-22"]);
        // Once more the next night, with what is left.
        let next: Vec<&str> = std::iter::once("2026-12-21").chain(left).collect();
        assert_eq!(kept(&next).iter().filter(|keep| **keep).count(), 11);
        assert!(kept(&[]).is_empty());
    }

    #[test]
    fn weeks_and_dates() {
        assert_eq!(civil(days_from_civil(2026, 12, 20)), (2026, 12, 20));
        assert_eq!(week_of("2026-12-20"), "2026-W51");
        assert_eq!(week_of("2027-01-01"), "2026-W53");
    }
}
