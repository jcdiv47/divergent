//! PROTOTYPE. A space sealed under one key, beneath the bindings: each file by itself under a random name in one flat
//! folder, each database page by page.
use std::collections::BTreeMap;
use std::io::{Error, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use rusqlite::Connection;
use serde_json::{Value, json};

static SPACE: OnceLock<Space> = OnceLock::new();
pub(crate) fn space() -> Option<&'static Space> { SPACE.get() }

struct Entry { file: String, size: u64, mtime: f64, db: Option<String> }
pub struct Space { dir: PathBuf, key: [u8; 32], index: Mutex<BTreeMap<String, Entry>> }

fn hex(b: &[u8]) -> String { b.iter().map(|b| format!("{b:02x}")).collect() }
fn random<const N: usize>() -> [u8; N] { let mut b = [0; N]; getrandom::fill(&mut b).unwrap(); b }
fn seal(key: &[u8; 32], bytes: &[u8], aad: &[u8]) -> Vec<u8> {
    let nonce: [u8; 24] = random();
    let mut out = nonce.to_vec();
    out.extend(XChaCha20Poly1305::new(key.into()).encrypt(&XNonce::from(nonce), Payload { msg: bytes, aad }).unwrap());
    out
}
fn open(key: &[u8; 32], sealed: &[u8], aad: &[u8]) -> Result<Vec<u8>, Error> {
    let bad = || Error::new(ErrorKind::InvalidData, "This file was changed or damaged and can't be opened");
    let (nonce, body) = sealed.split_at_checked(24).ok_or_else(bad)?;
    XChaCha20Poly1305::new(key.into()).decrypt(&XNonce::from(<[u8; 24]>::try_from(nonce).unwrap()), Payload { msg: body, aad }).map_err(|_| bad())
}
const WRAPPED: usize = 24 + 32 + 16;

/// Seals this process's space under `key`; opens every file's header to know the tree. Returns how many there are.
pub fn seal_with(dir: PathBuf, key: [u8; 32]) -> usize {
    std::fs::create_dir_all(&dir).unwrap();
    let mut index = BTreeMap::new();
    for e in std::fs::read_dir(&dir).unwrap().flatten() {
        let name = e.file_name().into_string().unwrap();
        if name.contains('.') { continue; }
        match head(&dir, &key, &name) {
            Ok((path, entry, _, _)) => { index.insert(path, entry); }
            Err(error) => log::error!("sealed file {name}: {error}"),
        }
    }
    let n = index.len();
    let _ = SPACE.set(Space { dir, key, index: Mutex::new(index) });
    n
}
/// Reads the wrapped key and the header only.
fn head(dir: &Path, key: &[u8; 32], name: &str) -> Result<(String, Entry, [u8; 32], usize), Error> {
    use std::io::Read;
    let mut f = std::fs::File::open(dir.join(name))?;
    let mut fixed = [0; WRAPPED + 4];
    f.read_exact(&mut fixed)?;
    let own: [u8; 32] = open(key, &fixed[..WRAPPED], name.as_bytes())?.try_into().unwrap();
    let n = u32::from_be_bytes(fixed[WRAPPED..].try_into().unwrap()) as usize;
    let mut h = vec![0; n.min(65536)];
    f.read_exact(&mut h)?;
    let h: Value = serde_json::from_slice(&open(&own, &h, b"head")?).unwrap();
    let entry = Entry { file: name.into(), size: h["size"].as_u64().unwrap(), mtime: h["mtime"].as_f64().unwrap(), db: h["db"].as_str().map(str::to_owned) };
    Ok((h["path"].as_str().unwrap().into(), entry, own, WRAPPED + 4 + n))
}
/// The tree, decrypted, to compare it with a plain one.
pub fn unseal_tree() -> BTreeMap<String, Vec<u8>> {
    let s = space().unwrap();
    let names: Vec<String> = s.index.lock().unwrap().iter().filter(|(_, e)| e.db.is_none()).map(|(p, _)| p.clone()).collect();
    names.into_iter().map(|p| { let (r, q) = p.split_once('/').unwrap(); let b = s.read(r, q).unwrap(); (p.clone(), b) }).collect()
}
/// One name per path: no `..`, no absolute path, no `.` or doubled slash.
fn at(root: &str, relative: &str) -> Result<String, String> {
    super::sqlite::resolve(Path::new(""), relative)?;
    let parts: Vec<&str> = relative.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    Ok(format!("{root}/{}", parts.join("/")))
}
fn bad(e: String) -> Error { Error::new(ErrorKind::PermissionDenied, e) }

impl Space {
    pub fn read(&self, root: &str, relative: &str) -> Result<Vec<u8>, Error> {
        let path = at(root, relative).map_err(bad)?;
        let name = self.index.lock().unwrap().get(&path).map(|e| e.file.clone()).ok_or(ErrorKind::NotFound)?;
        let (is, _, own, from) = head(&self.dir, &self.key, &name)?;
        if is != path { return Err(bad("swapped".into())); }
        open(&own, &std::fs::read(self.dir.join(&name))?[from..], b"body")
    }
    fn put(&self, path: &str, bytes: &[u8], db: Option<String>) -> Result<(), Error> {
        let mut index = self.index.lock().unwrap();
        let name = index.get(path).map_or_else(|| hex(&random::<16>()), |e| e.file.clone());
        let mtime = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_micros() as f64 / 1000.0;
        let own: [u8; 32] = random();
        let header = seal(&own, json!({ "path": path, "size": bytes.len(), "mtime": mtime, "db": db }).to_string().as_bytes(), b"head");
        let mut out = seal(&self.key, &own, name.as_bytes());
        out.extend((header.len() as u32).to_be_bytes());
        out.extend(header);
        out.extend(seal(&own, bytes, b"body"));
        let temp = self.dir.join(format!("{name}.tmp"));
        let mut f = std::fs::File::create(&temp)?;
        f.write_all(&out)?;
        f.sync_all()?;
        std::fs::rename(&temp, self.dir.join(&name))?;
        index.insert(path.into(), Entry { file: name, size: bytes.len() as u64, mtime, db });
        Ok(())
    }
    pub fn write(&self, root: &str, relative: &str, bytes: &[u8]) -> Result<String, String> {
        self.put(&at(root, relative)?, bytes, None).map_err(|e| e.to_string())?;
        Ok(self.stat(root, relative))
    }
    pub fn stat(&self, root: &str, relative: &str) -> String {
        let Ok(path) = at(root, relative) else { return String::new() };
        let index = self.index.lock().unwrap();
        if let Some(e) = index.get(&path) { return self.row(relative, e).to_string(); }
        let under = format!("{}/", path.trim_end_matches('/'));
        if index.keys().any(|p| p.starts_with(&under)) { json!({ "path": relative, "dir": true, "size": 0, "mtime": 0, "link": false }).to_string() } else { String::new() }
    }
    fn row(&self, relative: &str, e: &Entry) -> Value {
        let size = e.db.as_ref().and_then(|n| std::fs::metadata(self.dir.join(format!("{n}.db"))).ok()).map_or(e.size, |m| m.len());
        json!({ "path": relative, "dir": false, "size": size, "mtime": e.mtime, "link": false })
    }
    pub fn list(&self, root: &str, relative: &str, recursive: bool) -> String {
        let Ok(path) = at(root, if relative.is_empty() { "." } else { relative }) else { return "[]".into() };
        let base = format!("{}/", path.trim_end_matches('/'));
        let index = self.index.lock().unwrap();
        let (mut out, mut dirs) = (Vec::new(), std::collections::BTreeSet::new());
        for (p, e) in index.range(base.clone()..).take_while(|(p, _)| p.starts_with(&base)) {
            let rest = &p[base.len()..];
            for (i, _) in rest.match_indices('/') {
                if recursive || i == rest.find('/').unwrap() { dirs.insert(p[root.len() + 1..base.len() + i].to_owned()); }
            }
            // As the plain listing: what is inside a hidden folder isn't listed.
            let hidden = rest.rsplit_once('/').is_some_and(|(d, _)| d.split('/').any(|d| d.starts_with('.')));
            if (recursive || !rest.contains('/')) && !hidden { out.push(self.row(&p[root.len() + 1..], e)); }
        }
        out.extend(dirs.into_iter().map(|d| json!({ "path": d, "dir": true, "size": 0, "mtime": 0, "link": false })));
        Value::Array(out).to_string()
    }
    pub fn remove(&self, root: &str, relative: &str) -> Result<(), Error> {
        let path = at(root, relative).map_err(bad)?;
        let e = self.index.lock().unwrap().remove(&path).ok_or(ErrorKind::NotFound)?;
        if let Some(db) = &e.db { let _ = std::fs::remove_file(self.dir.join(format!("{db}.db"))); }
        std::fs::remove_file(self.dir.join(e.file))
    }
    /// The file of a dataset: a sealed entry names it, and holds its key.
    pub fn database(&self, relative: &str, create: bool) -> Result<PathBuf, String> {
        let path = at("data", relative)?;
        let known = self.index.lock().unwrap().get(&path).and_then(|e| e.db.clone());
        let name = match known {
            Some(name) => name,
            None if create => {
                let name = hex(&random::<16>());
                self.put(&path, &random::<32>(), Some(name.clone())).map_err(|e| e.to_string())?;
                name
            }
            None => return Err("unable to open database file".into()),
        };
        Ok(self.dir.join(format!("{name}.db")))
    }
    fn database_key(&self, file: &Path) -> Option<[u8; 32]> {
        let stem = file.file_stem()?.to_str()?;
        let path = self.index.lock().unwrap().iter().find(|(_, e)| e.db.as_deref() == Some(stem)).map(|(p, _)| p.clone())?;
        self.read("data", &path["data/".len()..]).ok()?.try_into().ok()
    }
    /// A database somebody dropped into Import, opened from memory: its plain bytes never touch the disk.
    pub fn import(&self, relative: &str) -> Result<Connection, String> {
        let bytes = self.read("vault", relative).map_err(|e| e.to_string())?;
        let mut c = Connection::open_in_memory().map_err(|e| e.to_string())?;
        let n = bytes.len();
        c.deserialize_read_exact(rusqlite::MAIN_DB, bytes.as_slice(), n, true).map_err(|e| e.to_string())?;
        Ok(c)
    }
}
/// Gives a database its key: the dataset's own, or one made from the space key and the store's name.
pub fn key_file(connection: &Connection, file: &Path) -> Result<(), String> {
    let Some(space) = space() else { return Ok(()) };
    let key = space.database_key(file).unwrap_or_else(|| super::webhook::hmac_sha256(&space.key, file.file_name().unwrap().as_encoded_bytes()));
    connection.execute_batch(&format!("PRAGMA key = \"x'{}'\";", hex(&key))).map_err(|e| e.to_string())
}
