//! A space sealed at rest (docs/architecture/vault.md "How the vault is stored", server.md "Locked and unlocked"). It
//! keeps the [`Files`] of one person in one flat folder:
//!
//! - `space` says which key opens the folder, without holding it.
//! - `<32 hex digits>` is one sealed file. Its name is random and says nothing. It begins with the file's own random key,
//!   wrapped under the space key, twice; then come a header (path, size, time) and the content, both sealed under the
//!   file's own key. A file that is written again gets a new key.
//! - `<32 hex digits>.db` is a database, encrypted by SQLCipher page by page. Its random key and its name are in a sealed
//!   file, so a database is a file like any other here.
//!
//! So the space key encrypts nothing but keys, and replacing it ([`Space::rekey`]) wraps those again and touches no
//! content. All paths live in one tree: `vault/…`, `data/…` (datasets), `store/…` (the runtime store), `keys/…` (the
//! person's own keys) and `host/…` (what the host keeps for itself).
//!
//! Everything is XChaCha20-Poly1305 with random nonces. What a ciphertext is for is in its associated data, so one can't
//! stand in for another: a wrapped key names its file, and a header names its path.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Error, ErrorKind, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{DirBuilderExt, FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, UNIX_EPOCH};

use chacha20poly1305::aead::{Aead, AeadInOut, KeyInit, Payload};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use divergent_key::Key;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

use super::files::{Files, Open, Root, Version, flags, resolve};
use super::secrets::{KeyStore, Unreadable};

const LAYOUT: u64 = 1;
const MARK: &str = "space";
const NONCE: usize = 24;
/// A wrapped key: the nonce, the key and its tag.
const WRAPPED: usize = NONCE + 32 + 16;
/// Sealed headers are a multiple of this, so their length doesn't tell the length of a path.
const HEADER_STEP: usize = 512;
/// How long a removed folder of the vault is kept (vault.md "Layout").
const DELETED_FOR: Duration = Duration::from_secs(30 * 24 * 60 * 60);
const DELETED: &str = "vault/.deleted";
/// The record of a folder on its way to [`DELETED`], so that a crash doesn't leave half of it behind.
const MOVING: &str = "host/moving.json";
const ARCHIVE: &[u8; 8] = b"DIVSPC01";
/// What is beside a space's folder and goes into its archive: its devices, and its key as it is sealed to them and to
/// the recovery code. Without them nobody could open a restored space that has no device left.
const BESIDE: [&str; 2] = ["roster.json", "space-keys.json"];

type Io<T> = Result<T, Error>;
/// A key of one file or database, wiped when it is dropped.
type OwnKey = Zeroizing<[u8; 32]>;

/// Why a space didn't open.
#[derive(Debug, PartialEq)]
pub enum Refused {
    /// The space was sealed under another key.
    WrongKey,
    Failed(String),
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refused::WrongKey => f.write_str("This key doesn't open the space."),
            Refused::Failed(why) => f.write_str(why),
        }
    }
}

impl From<Error> for Refused {
    fn from(error: Error) -> Self {
        Refused::Failed(error.to_string())
    }
}

/// An unlocked space.
pub struct Space {
    dir: PathBuf,
    id: String,
    /// Written to while a file or a key is replaced, so that a reader finds both as they belong together.
    state: RwLock<State>,
    /// Held while the sealed files are copied: a backup shares them with the space, and [`Space::rekey`] writes in them.
    copying: Mutex<()>,
}

struct State {
    key: Key,
    /// The key before this one, until every file is wrapped under the new one.
    old: Option<Key>,
    index: BTreeMap<String, Entry>,
}

/// What the header of a sealed file says, except its path.
#[derive(Clone)]
struct Entry {
    /// The sealed file's name.
    file: String,
    size: u64,
    /// In ms since the epoch.
    mtime: f64,
    /// The database this file has the key of: `<db>.db`.
    db: Option<String>,
    /// The header's nonce, which is another after each write.
    version: [u8; NONCE],
}

// ---- sealing --------------------------------------------------------------------------------------------------------

fn random<const N: usize>() -> Io<[u8; N]> {
    let mut bytes = [0; N];
    getrandom::fill(&mut bytes).map_err(|e| Error::other(e.to_string()))?;
    Ok(bytes)
}

fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = Vec::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize]);
        out.push(HEX[(b & 15) as usize]);
    }
    // SAFETY: `HEX` contains only ASCII bytes.
    unsafe { String::from_utf8_unchecked(out) }
}

fn unhex(text: &str) -> Option<Vec<u8>> {
    let digits: Option<Vec<u8>> = text.chars().map(|c| c.to_digit(16).map(|d| d as u8)).collect();
    digits.filter(|d| d.len() % 2 == 0).map(|d| d.chunks(2).map(|pair| pair[0] << 4 | pair[1]).collect())
}

fn damaged() -> Error {
    Error::new(ErrorKind::InvalidData, "This file was changed or damaged and can't be opened")
}

/// The nonce, then `bytes` encrypted. `purpose` has to be the same to open it.
fn seal(key: &[u8; 32], bytes: &[u8], purpose: &str) -> Io<Vec<u8>> {
    let nonce: [u8; NONCE] = random()?;
    let mut out = Vec::with_capacity(NONCE + bytes.len() + 16);
    out.extend_from_slice(&nonce);
    out.extend_from_slice(bytes);
    let tag = XChaCha20Poly1305::new(key.into())
        .encrypt_inout_detached(&XNonce::from(nonce), purpose.as_bytes(), (&mut out[NONCE..]).into())
        .map_err(|_| Error::other("Encryption failed"))?;
    out.extend_from_slice(&tag);
    Ok(out)
}

fn unseal(key: &[u8; 32], sealed: &[u8], purpose: &str) -> Io<Vec<u8>> {
    let (nonce, body) = sealed.split_at_checked(NONCE).ok_or_else(damaged)?;
    let nonce = XNonce::from(<[u8; NONCE]>::try_from(nonce).map_err(|_| damaged())?);
    XChaCha20Poly1305::new(key.into()).decrypt(&nonce, Payload { msg: body, aad: purpose.as_bytes() }).map_err(|_| damaged())
}

fn wrap(space: &Key, own: &[u8; 32], file: &str) -> Io<Vec<u8>> {
    seal(space.bytes(), own, &format!("divergent/1 key {file}"))
}

fn unwrap(space: &Key, wrapped: &[u8], file: &str) -> Option<OwnKey> {
    let own = Zeroizing::new(unseal(space.bytes(), wrapped, &format!("divergent/1 key {file}")).ok()?);
    Some(Zeroizing::new(own.as_slice().try_into().ok()?))
}

/// The key in the two copies at a sealed file's start: the first that one of `keys` opens. While the space key is
/// replaced the copies can be under different ones, and one being written when the power went can be damaged.
fn own_key(keys: &[&Key], copies: &[u8], file: &str) -> Option<OwnKey> {
    copies.chunks_exact(WRAPPED).find_map(|copy| keys.iter().find_map(|key| unwrap(key, copy, file)))
}

/// Flushes a folder, so that a file made, renamed or removed in it stays so when the power goes.
fn flush(dir: &Path) -> Io<()> {
    File::open(dir)?.sync_all()
}

/// Writes `parts` one after the other to `dir/name`: whole or not at all, also when the power goes.
fn replace(dir: &Path, name: &str, write: impl FnOnce(&mut File) -> Io<()>) -> Io<()> {
    let temp = dir.join(format!("{name}.tmp"));
    let mut file = OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&temp)?;
    write(&mut file)?;
    file.sync_all()?;
    std::fs::rename(&temp, dir.join(name))
}

fn is_sealed_name(name: &str) -> bool {
    name.len() == 32 && name.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// What a space's folder can hold besides files being written and SQLite's shared memory: all a backup needs.
fn belongs(name: &str) -> bool {
    let sealed = name.split_once('.').map_or((name, ""), |(name, rest)| (name, rest));
    name == MARK || is_sealed_name(sealed.0) && ["", "db", "db-wal", "db-journal"].contains(&sealed.1) && !name.ends_with('.')
}

fn names(dir: &Path) -> Io<Vec<String>> {
    let mut names = std::fs::read_dir(dir)?.map(|entry| Ok(entry?.file_name().to_string_lossy().into_owned())).collect::<Io<Vec<_>>>()?;
    names.sort();
    Ok(names)
}

fn now_ms() -> f64 {
    std::time::SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_micros() as f64 / 1000.0).unwrap_or(0.0)
}

/// The one name of a path in the tree: no `..`, no absolute path, no `.` and no doubled slash.
fn at(tree: &str, relative: &str) -> Result<String, String> {
    if !(relative.is_empty() || relative == ".") {
        resolve(Path::new(""), relative)?;
    }
    let parts = relative.split('/').filter(|part| !part.is_empty() && *part != ".");
    Ok(std::iter::once(tree).chain(parts).collect::<Vec<_>>().join("/"))
}

fn tree(root: Root) -> &'static str {
    match root {
        Root::Vault => "vault",
        Root::Data => "data",
    }
}

// ---- opening --------------------------------------------------------------------------------------------------------

/// The `space` file: which key the folder is sealed under. While the key is replaced it also has the old one, under the new.
struct Mark {
    id: String,
    check: String,
    old: Option<String>,
}

impl Mark {
    fn new(id: &str, key: &Key, old: Option<&Key>) -> Io<Mark> {
        let check = hex(&seal(key.bytes(), id.as_bytes(), "divergent/1 space")?);
        let old = old.map(|old| seal(key.bytes(), old.bytes(), &format!("divergent/1 old {id}"))).transpose()?;
        Ok(Mark { id: id.to_owned(), check, old: old.map(|old| hex(&old)) })
    }

    /// The mark of the space in `dir`; `None` when there is no space yet.
    fn read(dir: &Path) -> Result<Option<Mark>, Refused> {
        let text = match std::fs::read_to_string(dir.join(MARK)) {
            Ok(text) => text,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                if names(dir)?.iter().any(|name| belongs(name)) {
                    return Err(Refused::Failed(format!("{} holds a space without its `{MARK}` file.", dir.display())));
                }
                return Ok(None);
            }
            Err(error) => return Err(error.into()),
        };
        let value: Json = serde_json::from_str(&text).map_err(|_| damaged())?;
        if value["layout"].as_u64().is_some_and(|layout| layout > LAYOUT) {
            return Err(Refused::Failed("A newer version of the server wrote this space.".into()));
        }
        let part = |name: &str| value[name].as_str().map(str::to_owned);
        Ok(Some(Mark { id: part("id").ok_or_else(damaged)?, check: part("check").ok_or_else(damaged)?, old: part("old") }))
    }

    fn write(&self, dir: &Path) -> Io<()> {
        let text = json!({ "layout": LAYOUT, "id": self.id, "check": self.check, "old": self.old }).to_string();
        replace(dir, MARK, |file| file.write_all(text.as_bytes()))?;
        flush(dir)
    }

    fn opens_with(&self, key: &Key) -> bool {
        unhex(&self.check).and_then(|check| unseal(key.bytes(), &check, "divergent/1 space").ok()).is_some_and(|id| id == self.id.as_bytes())
    }

    fn old_key(&self, key: &Key) -> Io<Option<Key>> {
        let Some(old) = &self.old else { return Ok(None) };
        let old = unhex(old).ok_or_else(damaged)?;
        let old = Zeroizing::new(unseal(key.bytes(), &old, &format!("divergent/1 old {}", self.id))?);
        Ok(Some(Key::of(old.as_slice().try_into().map_err(|_| damaged())?)?))
    }
}

/// Whether there is a space in `dir`, so that the next key either opens it or is refused.
pub fn exists(dir: &Path) -> bool {
    dir.join(MARK).exists()
}

#[derive(Deserialize)]
struct Head<'a> {
    #[serde(borrow)]
    path: Cow<'a, str>,
    size: u64,
    mtime: f64,
    #[serde(borrow, default)]
    db: Option<Cow<'a, str>>,
}

#[derive(Serialize)]
struct HeadRef<'a> {
    path: &'a str,
    size: u64,
    mtime: f64,
    db: &'a Option<String>,
}

/// Parses a sealed file's header from `bytes`, returning `(path, entry, own_key, body_offset)`.
fn parse_head_slice(bytes: &[u8], name: &str, keys: &[&Key]) -> Io<(String, Entry, OwnKey, usize)> {
    const FIXED: usize = 2 * WRAPPED + 4;
    if bytes.len() < FIXED {
        return Err(damaged());
    }
    let own = own_key(keys, &bytes[..2 * WRAPPED], name).ok_or_else(damaged)?;
    let length = u32::from_be_bytes([bytes[2 * WRAPPED], bytes[2 * WRAPPED + 1], bytes[2 * WRAPPED + 2], bytes[2 * WRAPPED + 3]]) as usize;
    if length > 1 << 20 || bytes.len() < FIXED + length {
        return Err(damaged());
    }
    let sealed = &bytes[FIXED..FIXED + length];
    let plain = unseal(&own, sealed, "divergent/1 head")?;
    let head: Head<'_> = serde_json::from_slice(&plain).map_err(|_| damaged())?;
    let entry = Entry {
        file: name.to_owned(),
        size: head.size,
        mtime: head.mtime,
        db: head.db.map(Cow::into_owned),
        version: sealed[..NONCE].try_into().map_err(|_| damaged())?,
    };
    Ok((head.path.into_owned(), entry, own, FIXED + length))
}

/// Reads what is before a sealed file's content. Leaves `file` where the content begins.
fn read_head(file: &mut File, name: &str, keys: &[&Key]) -> Io<(String, Entry, OwnKey)> {
    const FIXED: usize = 2 * WRAPPED + 4;
    let mut buf = [0u8; FIXED + HEADER_STEP];
    let mut filled = 0;
    while filled < FIXED {
        match file.read(&mut buf[filled..])? {
            0 => return Err(damaged()),
            n => filled += n,
        }
    }
    let length = u32::from_be_bytes([buf[2 * WRAPPED], buf[2 * WRAPPED + 1], buf[2 * WRAPPED + 2], buf[2 * WRAPPED + 3]]) as usize;
    if length > 1 << 20 {
        return Err(damaged());
    }
    let total = FIXED + length;
    if total <= buf.len() {
        while filled < total {
            match file.read(&mut buf[filled..total])? {
                0 => return Err(damaged()),
                n => filled += n,
            }
        }
        let (path, entry, own, _) = parse_head_slice(&buf[..total], name, keys)?;
        if filled > total {
            file.seek(SeekFrom::Start(total as u64))?;
        }
        return Ok((path, entry, own));
    }
    let mut full = Vec::with_capacity(total);
    full.extend_from_slice(&buf[..filled]);
    full.resize(total, 0);
    file.read_exact(&mut full[filled..]).map_err(|_| damaged())?;
    let (path, entry, own, _) = parse_head_slice(&full, name, keys)?;
    Ok((path, entry, own))
}

/// The header, sealed, with its length before it.
fn make_head(own: &[u8; 32], path: &str, entry: &Entry) -> Io<Vec<u8>> {
    let mut text = serde_json::to_string(&HeadRef { path, size: entry.size, mtime: entry.mtime, db: &entry.db }).map_err(|e| Error::other(e.to_string()))?;
    let sealed_len = text.len() + NONCE + 16;
    let padded = sealed_len.next_multiple_of(HEADER_STEP);
    text.reserve(padded - sealed_len);
    for _ in 0..(padded - sealed_len) {
        text.push(' ');
    }
    let nonce: [u8; NONCE] = random()?;
    let mut out = Vec::with_capacity(4 + padded);
    out.extend_from_slice(&(padded as u32).to_be_bytes());
    out.extend_from_slice(&nonce);
    out.extend_from_slice(text.as_bytes());
    let tag = XChaCha20Poly1305::new(own.into())
        .encrypt_inout_detached(&XNonce::from(nonce), b"divergent/1 head", (&mut out[4 + NONCE..]).into())
        .map_err(|_| Error::other("Encryption failed"))?;
    out.extend_from_slice(&tag);
    Ok(out)
}

impl State {
    fn keys(&self) -> Vec<&Key> {
        std::iter::once(&self.key).chain(&self.old).collect()
    }

    /// The file at `path` with its content; `None` when there is none.
    fn read(&self, dir: &Path, path: &str) -> Io<Option<Zeroizing<Vec<u8>>>> {
        let Some(entry) = self.index.get(path) else { return Ok(None) };
        let bytes = std::fs::read(dir.join(&entry.file))?;
        let (is, _, own, body_at) = parse_head_slice(&bytes, &entry.file, &self.keys())?;
        if is != path {
            return Err(damaged());
        }
        unseal(&own, &bytes[body_at..], "divergent/1 body").map(|bytes| Some(Zeroizing::new(bytes)))
    }

    fn has_below(&self, path: &str) -> bool {
        let base = format!("{path}/");
        self.index.range(base.clone()..).next().is_some_and(|(p, _)| p.starts_with(&base))
    }

    fn below(&self, path: &str) -> Vec<String> {
        let base = format!("{path}/");
        self.index.range(base.clone()..).map(|(p, _)| p).take_while(|p| p.starts_with(&base)).cloned().collect()
    }

    fn write(&mut self, dir: &Path, path: &str, bytes: &[u8], db: Option<String>) -> Io<()> {
        // A name is a file or a folder, as on any disk: an export has to be able to write the tree out.
        let above = path.match_indices('/').any(|(i, _)| self.index.contains_key(&path[..i]));
        if above || self.has_below(path) {
            return Err(Error::new(ErrorKind::NotADirectory, "A file and a folder can't have the same path"));
        }
        let before = self.index.get(path);
        if before.is_some_and(|entry| entry.db.is_some()) {
            return Err(Error::new(ErrorKind::PermissionDenied, "A database can't be written as a file"));
        }
        let name = before.map_or_else(|| random::<16>().map(|name| hex(&name)), |entry| Ok(entry.file.clone()))?;
        let own: OwnKey = Zeroizing::new(random()?);
        let mut entry = Entry { file: name.clone(), size: bytes.len() as u64, mtime: now_ms(), db, version: [0; NONCE] };
        let head = make_head(&own, path, &entry)?;
        entry.version = head[4..4 + NONCE].try_into().map_err(|_| damaged())?;
        let w0 = wrap(&self.key, &own, &name)?;
        let w1 = wrap(&self.key, &own, &name)?;
        let body = seal(&own, bytes, "divergent/1 body")?;
        let mut out = Vec::with_capacity(w0.len() + w1.len() + head.len() + body.len());
        out.extend_from_slice(&w0);
        out.extend_from_slice(&w1);
        out.extend_from_slice(&head);
        out.extend_from_slice(&body);
        replace(dir, &name, |file| file.write_all(&out))?;
        self.index.insert(path.to_owned(), entry);
        flush(dir)
    }

    /// Gives the file at `from` another path. Its content is copied as it is, sealed. The folder isn't flushed.
    fn rename(&mut self, dir: &Path, from: &str, to: &str) -> Io<()> {
        let Some(mut entry) = self.index.get(from).cloned() else { return Ok(()) };
        let mut file = File::open(dir.join(&entry.file))?;
        let (_, _, own) = read_head(&mut file, &entry.file, &self.keys())?;
        let body = file.stream_position()?;
        let mut copies = [0; 2 * WRAPPED];
        file.read_exact_at(&mut copies, 0)?;
        file.seek(SeekFrom::Start(body))?;
        let head = make_head(&own, to, &entry)?;
        entry.version = head[4..4 + NONCE].try_into().map_err(|_| damaged())?;
        replace(dir, &entry.file, |out| {
            out.write_all(&copies)?;
            out.write_all(&head)?;
            std::io::copy(&mut file, out).map(drop)
        })?;
        self.index.remove(from);
        self.index.insert(to.to_owned(), entry);
        Ok(())
    }

    /// Removes the file at `path`, and the database it has the key of. The folder isn't flushed.
    fn remove(&mut self, dir: &Path, path: &str) -> Io<()> {
        let Some(entry) = self.index.remove(path) else { return Ok(()) };
        let gone = |name: String| match std::fs::remove_file(dir.join(name)) {
            Err(error) if error.kind() != ErrorKind::NotFound => Err(error),
            _ => Ok(()),
        };
        // The key goes last: until then the database can be removed again.
        if let Some(db) = &entry.db {
            for end in ["", "-wal", "-shm", "-journal"] {
                gone(format!("{db}.db{end}"))?;
            }
        }
        gone(entry.file)
    }

    /// Moves everything below `from`, or the file `from` itself. A crash in between is made good at the next opening.
    fn move_tree(&mut self, dir: &Path, from: &str, to: &str) -> Io<()> {
        self.write(dir, MOVING, json!({ "from": from, "to": to }).to_string().as_bytes(), None)?;
        for path in self.below(from).into_iter().chain([from.to_owned()]) {
            self.rename(dir, &path, &format!("{to}{}", &path[from.len()..]))?;
        }
        flush(dir)?;
        self.remove(dir, MOVING)?;
        flush(dir)
    }

    fn finish_move(&mut self, dir: &Path) -> Io<()> {
        let Some(record) = self.read(dir, MOVING)? else { return Ok(()) };
        let record: Json = serde_json::from_slice(&record).map_err(|_| damaged())?;
        let part = |name: &str| record[name].as_str().map(str::to_owned).ok_or_else(damaged);
        self.move_tree(dir, &part("from")?, &part("to")?)
    }
}

/// One pass over a space whose key is replaced: wraps copy `copy` of each file's key under `new`, in place, and flushes.
/// Copy 0 is done for every file before copy 1 of any, so one of the two always opens, wherever a crash falls.
fn rewrap(dir: &Path, files: &[String], new: &Key, old: &Key, copy: usize) -> Io<()> {
    let one = |name: &String| -> Io<()> {
        let file = OpenOptions::new().read(true).write(true).open(dir.join(name))?;
        let mut copies = [0; 2 * WRAPPED];
        let place = copy * WRAPPED..(copy + 1) * WRAPPED;
        let own = file.read_exact_at(&mut copies, 0).ok().and_then(|()| own_key(&[new, old], &copies, name));
        // One that no key opens was damaged before, and says so when it is read.
        let Some(own) = own else { return Ok(()) };
        if unwrap(new, &copies[place.clone()], name).is_some() {
            return Ok(());
        }
        file.write_all_at(&wrap(new, &own, name)?, place.start as u64)?;
        file.sync_data()
    };
    // Flushing is what takes the time, and a disk does many at once.
    let threads = 16.min(files.len()).max(1);
    std::thread::scope(|scope| {
        let parts: Vec<_> = files.chunks(files.len().div_ceil(threads).max(1)).map(|part| scope.spawn(move || part.iter().try_for_each(one))).collect();
        parts.into_iter().try_for_each(|part| part.join().unwrap_or_else(|_| Err(Error::other("Wrapping the keys failed"))))
    })
}

/// Hands a new connection its key. As the raw key it needs no derivation, and as bytes it is in no SQL text or log.
fn give_key(connection: &Connection, key: &[u8; 32]) -> Result<(), String> {
    let mut text = Zeroizing::new([0u8; 67]);
    text[..2].copy_from_slice(b"x'");
    for (i, byte) in key.iter().enumerate() {
        text[2 + 2 * i] = b"0123456789abcdef"[(byte >> 4) as usize];
        text[3 + 2 * i] = b"0123456789abcdef"[(byte & 15) as usize];
    }
    text[66] = b'\'';
    // SAFETY: the connection is open, and SQLCipher copies the text before it returns.
    let code = unsafe { rusqlite::ffi::sqlite3_key(connection.handle(), text.as_ptr().cast(), text.len() as i32) };
    if code == rusqlite::ffi::SQLITE_OK { Ok(()) } else { Err(format!("The database's key was refused ({code})")) }
}

impl Space {
    /// Opens the space in `dir` with `key`, or makes one sealed under it when there is none. Finishes what a crash
    /// interrupted, and erases what was deleted long enough ago.
    pub fn open(dir: &Path, key: Key) -> Result<Space, Refused> {
        // Plain SQLite ignores a key, and would write everything readable.
        let cipher = Connection::open_in_memory().and_then(|c| c.query_row("PRAGMA cipher_version", [], |row| row.get::<_, String>(0)));
        cipher.map_err(|_| Refused::Failed("This build has no SQLCipher, so it can't open a space.".into()))?;
        std::fs::DirBuilder::new().recursive(true).mode(0o700).create(dir)?;
        let mark = match Mark::read(dir)? {
            Some(mark) if !mark.opens_with(&key) => return Err(Refused::WrongKey),
            Some(mark) => mark,
            None => {
                let mark = Mark::new(&hex(&random::<16>()?), &key, None)?;
                mark.write(dir)?;
                mark
            }
        };
        let old = mark.old_key(&key)?;
        let mut state = State { key, old, index: BTreeMap::new() };
        let mut sealed_files = Vec::new();
        for name in names(dir)? {
            // Half-written when the power went or the process died.
            if name.ends_with(".tmp") {
                std::fs::remove_file(dir.join(&name))?;
            }
            if is_sealed_name(&name) {
                sealed_files.push(name);
            }
        }
        if sealed_files.len() > 16 {
            let keys = state.keys();
            let threads = 8.min(sealed_files.len() / 8).max(2);
            let chunks: Vec<Vec<(String, Entry)>> = std::thread::scope(|scope| {
                let parts: Vec<_> = sealed_files
                    .chunks(sealed_files.len().div_ceil(threads))
                    .map(|part| {
                        let keys = &keys;
                        scope.spawn(move || {
                            let mut found = Vec::with_capacity(part.len());
                            for name in part {
                                match File::open(dir.join(name)).and_then(|mut file| read_head(&mut file, name, keys)) {
                                    Ok((path, entry, _)) => found.push((path, entry)),
                                    Err(error) => log::error!("sealed file {name}: {error}"),
                                }
                            }
                            found
                        })
                    })
                    .collect();
                parts.into_iter().map(|part| part.join().unwrap_or_default()).collect()
            });
            for chunk in chunks {
                for (path, entry) in chunk {
                    state.index.insert(path, entry);
                }
            }
        } else {
            for name in &sealed_files {
                match File::open(dir.join(name)).and_then(|mut file| read_head(&mut file, name, &state.keys())) {
                    Ok((path, entry, _)) => drop(state.index.insert(path, entry)),
                    Err(error) => log::error!("sealed file {name}: {error}"),
                }
            }
        }
        state.finish_move(dir)?;
        let space = Space { dir: dir.to_owned(), id: mark.id, state: RwLock::new(state), copying: Mutex::new(()) };
        space.finish_rekey()?;
        space.erase_deleted(now_ms())?;
        Ok(space)
    }

    /// Whether the space is open under this key.
    pub fn has_key(&self, key: &Key) -> bool {
        self.state.read().unwrap().key.same(key)
    }

    /// Lends the key the space is open under, to seal it for a device or a recovery code.
    pub fn with_key<T>(&self, use_it: impl FnOnce(&[u8; 32]) -> T) -> T {
        use_it(self.state.read().unwrap().key.bytes())
    }

    /// Replaces the space key, after a device was removed (devices.md "Removing a device"). Once this began, only `new`
    /// opens the space, so whoever needs it must have it before. The keys of files and databases are wrapped again; no
    /// content is. Interrupted, it goes on at the next opening.
    pub fn rekey(&self, new: Key) -> Result<(), String> {
        self.finish_rekey().map_err(|e| e.to_string())?;
        {
            let _copying = self.copying.lock().unwrap();
            let mut state = self.state.write().unwrap();
            Mark::new(&self.id, &new, Some(&state.key)).and_then(|mark| mark.write(&self.dir)).map_err(|e| e.to_string())?;
            let old = std::mem::replace(&mut state.key, new);
            state.old = Some(old);
        }
        self.finish_rekey().map_err(|e| e.to_string())
    }

    fn finish_rekey(&self) -> Io<()> {
        let _copying = self.copying.lock().unwrap();
        let mut state = self.state.write().unwrap();
        let Some(old) = &state.old else { return Ok(()) };
        let files: Vec<String> = names(&self.dir)?.into_iter().filter(|name| is_sealed_name(name)).collect();
        rewrap(&self.dir, &files, &state.key, old, 0)?;
        rewrap(&self.dir, &files, &state.key, old, 1)?;
        Mark::new(&self.id, &state.key, None)?.write(&self.dir)?;
        state.old = None;
        Ok(())
    }

    /// Erases the folders that were deleted more than 30 days before `now` (ms since the epoch). For a space that stays
    /// open, call it once a day.
    pub fn erase_deleted(&self, now: f64) -> Io<()> {
        let mut state = self.state.write().unwrap();
        let due = |path: &String| path[DELETED.len() + 1..].split('/').next().and_then(|at| at.parse::<f64>().ok()).is_some_and(|at| now - at > DELETED_FOR.as_millis() as f64);
        let paths: Vec<String> = state.below(DELETED).into_iter().filter(due).collect();
        for path in &paths {
            state.remove(&self.dir, path)?;
        }
        if paths.is_empty() { Ok(()) } else { flush(&self.dir) }
    }

    fn get(&self, path: &str) -> Result<Option<Zeroizing<Vec<u8>>>, String> {
        self.state.read().unwrap().read(&self.dir, path).map_err(|e| e.to_string())
    }

    fn put(&self, path: &str, bytes: &[u8]) -> Result<(), String> {
        self.state.write().unwrap().write(&self.dir, path, bytes, None).map_err(|e| e.to_string())
    }

    fn delete(&self, path: &str) -> Result<(), String> {
        let mut state = self.state.write().unwrap();
        if !state.index.contains_key(path) {
            return Ok(());
        }
        state.remove(&self.dir, path).and_then(|()| flush(&self.dir)).map_err(|e| e.to_string())
    }

    /// The row of a file; `None` for a database that was never written, of which only the key is there.
    fn row(&self, relative: &str, entry: &Entry) -> Option<Json> {
        let size = match &entry.db {
            Some(db) => std::fs::metadata(self.dir.join(format!("{db}.db"))).ok()?.len(),
            None => entry.size,
        };
        Some(json!({ "path": relative, "dir": false, "size": size, "mtime": entry.mtime.floor(), "link": false }))
    }

    /// Opens the database at `path` with its key. One that isn't there is made with a new key, unless it is only read.
    fn open_db(&self, path: &str, how: Open) -> Result<Connection, String> {
        let known = |state: &State| state.index.get(path).map(|entry| entry.db.clone().ok_or("Not a database"));
        let mut name = known(&self.state.read().unwrap()).transpose()?;
        if name.is_none() && how == Open::Write {
            let mut state = self.state.write().unwrap();
            name = known(&state).transpose()?;
            if name.is_none() {
                let (db, key) = (random::<16>().map(|name| hex(&name)), random::<32>().map(Zeroizing::new));
                let (db, key) = (db.map_err(|e| e.to_string())?, key.map_err(|e| e.to_string())?);
                state.write(&self.dir, path, &*key, Some(db.clone())).map_err(|e| e.to_string())?;
                name = Some(db);
            }
        }
        let name = name.ok_or("There is no such database")?;
        let key = self.get(path)?.ok_or("There is no such database")?;
        open_with(&self.dir.join(format!("{name}.db")), how, key.as_slice().try_into().map_err(|_| "This database's key is damaged")?)
    }

    // ---- copies -----------------------------------------------------------------------------------------------------

    /// Writes the space's archive to a file while it is open. Resolves its size.
    pub fn archive(&self, to: &Path) -> Result<u64, String> {
        write_file(to, |out| self.archive_to(out, &AtomicBool::new(false)))
    }

    /// Writes the space's archive to `out` while it is open (server.md "Backups"): databases as one consistent copy each,
    /// under their own keys, and the sealed files as they are. The space goes on meanwhile, except that its key can't be
    /// replaced: set `stop` first, which ends this with an error.
    pub fn archive_to(&self, out: &mut dyn Write, stop: &AtomicBool) -> Result<u64, String> {
        let _copying = self.copying.lock().unwrap();
        let stage = self.dir.with_extension("copying");
        let _ = std::fs::remove_dir_all(&stage);
        std::fs::DirBuilder::new().mode(0o700).create(&stage).map_err(|e| e.to_string())?;
        let result = self.stage(&stage).and_then(|()| {
            let files = names(&stage).map_err(|e| e.to_string())?.into_iter().map(|name| (stage.join(&name), name)).collect();
            write_archive(files, out, stop).map_err(not_written)
        });
        let _ = std::fs::remove_dir_all(&stage);
        result
    }

    /// Databases come first: a file written after the runtime store's copy is one the vault layer writes again and finds
    /// in place, as after a crash. The other way round, a write the store counts as done would be missing.
    fn stage(&self, stage: &Path) -> Result<(), String> {
        let databases = |state: &State| -> Vec<(String, String)> {
            state.index.iter().filter_map(|(path, entry)| Some((path.clone(), entry.db.clone()?))).collect()
        };
        let copy = |path: &str, db: &str, key: &[u8]| -> Result<(), String> {
            let from = self.dir.join(format!("{db}.db"));
            if !from.exists() {
                return Ok(());
            }
            let key = key.try_into().map_err(|_| "This database's key is damaged")?;
            let source = open_with(&from, Open::Read, key)?;
            source.busy_timeout(Duration::from_secs(10)).map_err(|e| e.to_string())?;
            let to = stage.join(format!("{db}.db"));
            source.execute("VACUUM INTO ?1", [to.to_string_lossy()]).map_err(|e| format!("Couldn't copy {path}: {e}"))?;
            let verdict: String = open_with(&to, Open::Read, key)?.query_row("PRAGMA integrity_check", [], |row| row.get(0)).map_err(|e| e.to_string())?;
            if verdict == "ok" { Ok(()) } else { Err(format!("The copy of {path} failed its integrity check: {verdict}")) }
        };
        let mut copied = HashSet::new();
        // The index and other derived databases go too: they are small beside the rest, and save building them again.
        let first = databases(&self.state.read().unwrap());
        for (path, db) in first {
            // One that was removed since is left out.
            if let Some(key) = self.get(&path)? {
                copy(&path, &db, &key)?;
                copied.insert(db);
            }
        }
        // Nothing is written while the files are linked, which takes a moment. A write replaces a file and never changes
        // one, so the links stay as they are.
        let state = self.state.read().unwrap();
        let mut current = HashSet::new();
        for (path, db) in databases(&state) {
            if !copied.contains(&db) {
                let key = state.read(&self.dir, &path).map_err(|e| e.to_string())?.ok_or("There is no such database")?;
                copy(&path, &db, &key)?;
            }
            current.insert(db);
        }
        for db in copied.difference(&current) {
            let _ = std::fs::remove_file(stage.join(format!("{db}.db")));
        }
        for name in names(&self.dir).map_err(|e| e.to_string())?.iter().filter(|name| *name == MARK || is_sealed_name(name)) {
            std::fs::hard_link(self.dir.join(name), stage.join(name)).map_err(|e| format!("Couldn't copy a sealed file: {e}"))?;
        }
        for (path, name) in beside(&self.dir) {
            std::fs::copy(path, stage.join(name)).map_err(|e| format!("Couldn't copy {name}: {e}"))?;
        }
        Ok(())
    }

    /// The person's own copy, unencrypted and in open formats (server.md "Backups"): the vault's files below `to/Vault`,
    /// the datasets below `to/Datasets`. `to` is a new or empty folder.
    pub fn export(&self, to: &Path) -> Result<(), String> {
        if to.exists() && std::fs::read_dir(to).map(|mut entries| entries.next().is_some()).unwrap_or(true) {
            return Err("Choose a new or empty folder.".into());
        }
        let entries: Vec<(String, Entry)> = self.state.read().unwrap().index.iter().map(|(path, entry)| (path.clone(), entry.clone())).collect();
        for (path, entry) in entries {
            let Some((tree, relative)) = path.split_once('/').filter(|(tree, _)| ["vault", "data"].contains(tree)) else { continue };
            // Hidden items at the top aren't part of the vault.
            if relative.starts_with('.') {
                continue;
            }
            let file = to.join(if tree == "vault" { "Vault" } else { "Datasets" }).join(relative);
            std::fs::create_dir_all(file.parent().unwrap_or(to)).map_err(|e| e.to_string())?;
            if entry.db.is_some() {
                if self.row(relative, &entry).is_some() {
                    self.export_db(&path, &file).map_err(|e| format!("Couldn't export {relative}: {e}"))?;
                }
                continue;
            }
            // One removed meanwhile is left out.
            let Some(bytes) = self.get(&path)? else { continue };
            let written = File::create(&file).and_then(|mut out| {
                out.write_all(&bytes)?;
                out.set_modified(UNIX_EPOCH + Duration::from_millis(entry.mtime as u64))
            });
            written.map_err(|e| format!("Couldn't export {relative}: {e}"))?;
        }
        Ok(())
    }

    fn export_db(&self, path: &str, to: &Path) -> Result<(), String> {
        // To write, since what is attached to a connection that only reads can't be made. The dataset isn't changed.
        let source = self.open_db(path, Open::Write)?;
        let copy = || -> rusqlite::Result<()> {
            source.busy_timeout(Duration::from_secs(10))?;
            source.execute("ATTACH DATABASE ?1 AS plain KEY ''", [to.to_string_lossy()])?;
            source.query_row("SELECT sqlcipher_export('plain')", [], |_| Ok(()))?;
            // The copy leaves this out.
            let version: i64 = source.query_row("PRAGMA main.user_version", [], |row| row.get(0))?;
            source.execute_batch(&format!("PRAGMA plain.user_version = {version}; DETACH DATABASE plain;"))
        };
        copy().map_err(|e| e.to_string())
    }
}

/// Opens an encrypted database and checks at once that the key fits.
fn open_with(file: &Path, how: Open, key: &[u8; 32]) -> Result<Connection, String> {
    let connection = Connection::open_with_flags(file, flags(how)).map_err(|e| e.to_string())?;
    give_key(&connection, key)?;
    connection.query_row("SELECT count(*) FROM sqlite_master", [], |_| Ok(())).map_err(|e| format!("This database can't be opened: {e}"))?;
    Ok(connection)
}

impl Files for Space {
    fn read(&self, root: Root, path: &str) -> Result<Option<Vec<u8>>, String> {
        Ok(self.get(&at(tree(root), path)?)?.map(|mut bytes| std::mem::take(&mut *bytes)))
    }

    fn write(&self, root: Root, path: &str, bytes: &[u8]) -> Result<(), String> {
        let path = at(tree(root), path)?;
        if !path.contains('/') {
            return Err("A file needs a name".into());
        }
        self.put(&path, bytes)
    }

    fn stat(&self, root: Root, relative: &str) -> Result<Option<Json>, String> {
        let path = at(tree(root), relative)?;
        let state = self.state.read().unwrap();
        if let Some(entry) = state.index.get(&path) {
            return Ok(self.row(relative, entry));
        }
        let base = format!("{path}/");
        let dir = !path.contains('/') || state.index.range(base.clone()..).next().is_some_and(|(p, _)| p.starts_with(&base));
        Ok(dir.then(|| json!({ "path": relative, "dir": true, "size": 0, "mtime": 0, "link": false })))
    }

    fn list(&self, root: Root, relative: &str, recursive: bool) -> Result<Vec<Json>, String> {
        let tree = tree(root);
        let base = format!("{}/", at(tree, relative)?);
        let state = self.state.read().unwrap();
        let (mut out, mut dirs) = (Vec::new(), BTreeSet::new());
        for (path, entry) in state.index.range(base.clone()..).take_while(|(path, _)| path.starts_with(&base)) {
            let rest = &path[base.len()..];
            // The folders on the way, down to the first hidden one: what is inside that isn't listed.
            let mut inside = true;
            for (i, _) in rest.match_indices('/') {
                dirs.insert(&path[tree.len() + 1..base.len() + i]);
                let name = rest[..i].rsplit('/').next().unwrap_or_default();
                if !recursive || name.starts_with('.') {
                    inside = false;
                    break;
                }
            }
            if inside {
                out.extend(self.row(&path[tree.len() + 1..], entry));
            }
        }
        out.extend(dirs.into_iter().map(|dir| json!({ "path": dir, "dir": true, "size": 0, "mtime": 0, "link": false })));
        Ok(out)
    }

    fn remove(&self, root: Root, path: &str) -> Result<(), String> {
        self.delete(&at(tree(root), path)?)
    }

    /// The server has no Trash: the folder goes to Recently Deleted, where [`Space::erase_deleted`] finds it.
    fn trash(&self, path: &str) -> Result<&'static str, String> {
        let from = at("vault", path)?;
        let mut state = self.state.write().unwrap();
        if from == "vault" || from.starts_with(DELETED) {
            return Err("Refusing to delete this folder".into());
        }
        if !state.index.contains_key(&from) && state.below(&from).is_empty() {
            return Ok("gone");
        }
        let to = format!("{DELETED}/{:.0}/{}", now_ms().floor(), &from["vault/".len()..]);
        state.move_tree(&self.dir, &from, &to).map(|()| "trash").map_err(|e| e.to_string())
    }

    fn version(&self, path: &str) -> Result<Option<Version>, String> {
        let path = at("vault", path)?;
        Ok(self.state.read().unwrap().index.get(&path).map(|entry| entry.version.to_vec()))
    }

    /// Nowhere a person could look.
    fn location(&self, _root: Root) -> String {
        String::new()
    }

    fn open_store(&self, path: &str, how: Open) -> Result<Connection, String> {
        let path = at("store", path.strip_prefix("store/").ok_or("There is no such database")?)?;
        self.open_db(&path, how)
    }

    fn open_dataset(&self, path: &str, how: Open) -> Result<Connection, String> {
        self.open_db(&at("data", path)?, how)
    }

    /// From memory: its plain bytes never touch the disk.
    fn open_import(&self, path: &str) -> Result<Connection, String> {
        let mut bytes = self.get(&at("vault/Import", path)?)?.ok_or("There is no such file")?;
        // A database in write-ahead mode says so here, and has no log in memory. Everything in this one file is
        // complete without it.
        if let Some(modes) = bytes.get_mut(18..20).filter(|modes| *modes == [2, 2]) {
            modes.fill(1);
        }
        let mut connection = Connection::open_in_memory().map_err(|e| e.to_string())?;
        connection.deserialize_read_exact("main", bytes.as_slice(), bytes.len(), true).map_err(|e| e.to_string())?;
        Ok(connection)
    }

    fn record(&self, name: &str) -> Option<String> {
        let bytes = self.get(&at("host", name).ok()?).ok()??;
        String::from_utf8(bytes.to_vec()).ok()
    }

    fn set_record(&self, name: &str, text: &str) -> Result<(), String> {
        self.put(&at("host", name)?, text.as_bytes())
    }
}

/// The person's own keys and connector tokens, sealed like the rest of the space.
pub struct SealedKeys(pub Arc<Space>);

impl SealedKeys {
    fn path(name: &str) -> Result<String, String> {
        let safe = !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
        if safe { Ok(format!("keys/{name}")) } else { Err("No key storage".into()) }
    }
}

impl KeyStore for SealedKeys {
    fn read(&self, name: &str) -> Result<Option<String>, Unreadable> {
        let bytes = Self::path(name).and_then(|path| self.0.get(&path)).map_err(|_| Unreadable)?;
        bytes.map(|bytes| String::from_utf8(bytes.to_vec()).map_err(|_| Unreadable)).transpose()
    }

    fn set(&self, name: &str, value: &str) -> Result<(), String> {
        self.0.put(&Self::path(name)?, value.as_bytes())
    }

    fn delete(&self, name: &str) -> Result<(), String> {
        self.0.delete(&Self::path(name)?)
    }
}

/// After a restore: forgets what shouldn't carry over unreviewed and is the host's to forget (server.md "Backups"). The
/// agent resets the rest when it is told that its store was restored.
pub fn reset_after_restore(space: &Space) -> Result<(), String> {
    for path in ["host/webhooks.json", "keys/private-webhook-key", "host/approved-programs.json", "host/approved-ssh-hosts.json", "host/local-shell.json"] {
        space.delete(path)?;
    }
    Ok(())
}

// ---- the archive ----------------------------------------------------------------------------------------------------

/// Writes the archive of a space that nothing has open, as it is on disk: this needs no key. Resolves its size.
pub fn archive_locked(dir: &Path, to: &Path) -> Result<u64, String> {
    write_file(to, |out| archive_locked_to(dir, out, &AtomicBool::new(false)))
}

/// The same to `out`. Before the space is opened, set `stop` and wait until this ended.
pub fn archive_locked_to(dir: &Path, out: &mut dyn Write, stop: &AtomicBool) -> Result<u64, String> {
    if !exists(dir) {
        return Err("There is no space here.".into());
    }
    let mut files: Vec<_> = names(dir).map_err(|e| e.to_string())?.into_iter().filter(|name| belongs(name)).map(|name| (dir.join(&name), name)).collect();
    files.extend(beside(dir).map(|(path, name)| (path, name.to_owned())));
    write_archive(files, out, stop).map_err(not_written)
}

fn beside(dir: &Path) -> impl Iterator<Item = (PathBuf, &'static str)> {
    BESIDE.iter().map(|name| (dir.with_file_name(name), *name)).filter(|(path, _)| path.exists())
}

fn not_written(error: Error) -> String {
    format!("The backup couldn't be written: {error}")
}

/// An archive somebody sends becomes the file `to`: whole and undamaged, or not at all. Resolves its size.
pub fn keep_archive(from: &mut dyn Read, to: &Path) -> Io<u64> {
    let partial = to.with_extension("partial");
    let mut write = || {
        let mut file = OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&partial)?;
        let size = std::io::copy(from, &mut file)?;
        file.sync_all()?;
        read_archive(&mut File::open(&partial)?, |_, _, _| Ok(()))?;
        std::fs::rename(&partial, to)?;
        flush(folder_of(to))?;
        Ok(size)
    };
    write().inspect_err(|_| drop(std::fs::remove_file(&partial)))
}

fn write_file(to: &Path, write: impl FnOnce(&mut dyn Write) -> Result<u64, String>) -> Result<u64, String> {
    let partial = to.with_extension("partial");
    let done = || -> Result<u64, String> {
        let mut out = std::io::BufWriter::new(OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&partial).map_err(not_written)?);
        let size = write(&mut out)?;
        out.flush().and_then(|()| out.get_ref().sync_all()).map_err(not_written)?;
        File::open(&partial).and_then(|mut file| read_archive(&mut file, |_, _, _| Ok(()))).map_err(not_written)?;
        std::fs::rename(&partial, to).and_then(|()| flush(folder_of(to))).map_err(not_written)?;
        Ok(size)
    };
    done().inspect_err(|_| drop(std::fs::remove_file(&partial)))
}

fn folder_of(file: &Path) -> &Path {
    file.parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or(Path::new("."))
}

struct Hashing<T> {
    inner: T,
    hash: Sha256,
    bytes: u64,
}

impl<T: Write> Write for Hashing<T> {
    fn write(&mut self, bytes: &[u8]) -> Io<usize> {
        let n = self.inner.write(bytes)?;
        self.hash.update(&bytes[..n]);
        self.bytes += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> Io<()> {
        self.inner.flush()
    }
}

impl<T: Read> Read for Hashing<T> {
    fn read(&mut self, bytes: &mut [u8]) -> Io<usize> {
        let n = self.inner.read(bytes)?;
        self.hash.update(&bytes[..n]);
        self.bytes += n as u64;
        Ok(n)
    }
}

/// `DIVSPC01`; for each file the length of its name, the name, the length of its content and the content; a length of 0;
/// and the SHA-256 of all that, which finds a damaged copy. Who changed one on purpose is found by the seals inside.
fn write_archive(files: Vec<(PathBuf, String)>, to: &mut dyn Write, stop: &AtomicBool) -> Io<u64> {
    let mut out = Hashing { inner: std::io::BufWriter::new(to), hash: Sha256::new(), bytes: 0 };
    out.write_all(ARCHIVE)?;
    let mut buffer = vec![0; 1 << 18];
    for (path, name) in &files {
        let mut file = File::open(path)?;
        let mut left = file.metadata()?.len();
        out.write_all(&[name.len() as u8])?;
        out.write_all(name.as_bytes())?;
        out.write_all(&left.to_be_bytes())?;
        while left > 0 {
            if stop.load(Ordering::Relaxed) {
                return Err(Error::other("it was interrupted"));
            }
            let most = buffer.len().min(usize::try_from(left).unwrap_or(usize::MAX));
            match file.read(&mut buffer[..most])? {
                0 => return Err(Error::other("a file changed while it was copied")),
                n => {
                    out.write_all(&buffer[..n])?;
                    left -= n as u64;
                }
            }
        }
    }
    out.write_all(&[0])?;
    let hash = out.hash.finalize_reset();
    out.inner.write_all(&hash)?;
    out.inner.flush()?;
    Ok(out.bytes + hash.len() as u64)
}

/// Reads an archive through, handing each file to `each`, which may leave its content. Fails when any of it is damaged.
fn read_archive(from: &mut dyn Read, mut each: impl FnMut(&str, u64, &mut dyn Read) -> Io<()>) -> Io<()> {
    let bad = || Error::new(ErrorKind::InvalidData, "this backup is damaged");
    let mut archive = Hashing { inner: std::io::BufReader::new(from), hash: Sha256::new(), bytes: 0 };
    let mut magic = [0; 8];
    archive.read_exact(&mut magic).map_err(|_| bad())?;
    if &magic != ARCHIVE {
        return Err(Error::new(ErrorKind::InvalidData, "this isn't a backup of a space"));
    }
    loop {
        let mut length = [0];
        archive.read_exact(&mut length).map_err(|_| bad())?;
        if length[0] == 0 {
            break;
        }
        let mut name = vec![0; length[0] as usize];
        archive.read_exact(&mut name).map_err(|_| bad())?;
        // Only a space's own files are ever written anywhere.
        let name = String::from_utf8(name).ok().filter(|name| belongs(name) || BESIDE.contains(&name.as_str())).ok_or_else(bad)?;
        let mut size = [0; 8];
        archive.read_exact(&mut size).map_err(|_| bad())?;
        let mut content = Read::by_ref(&mut archive).take(u64::from_be_bytes(size));
        each(&name, u64::from_be_bytes(size), &mut content)?;
        std::io::copy(&mut content, &mut std::io::sink())?;
        if content.limit() != 0 {
            return Err(bad());
        }
    }
    let hash = archive.hash.finalize_reset();
    let mut said = Vec::new();
    archive.inner.read_to_end(&mut said)?;
    if said == hash.as_slice() { Ok(()) } else { Err(bad()) }
}

/// Puts the space of an archive into `dir`, which must not exist yet. It stays locked: whoever has its key opens it.
pub fn restore_archive(from: &Path, dir: &Path) -> Result<(), String> {
    restore_from(&mut File::open(from).map_err(|e| format!("The backup can't be read: {e}"))?, dir)
}

/// The same from an archive somebody sends. What was beside the space comes beside `dir`, before the space is there.
pub fn restore_from(from: &mut dyn Read, dir: &Path) -> Result<(), String> {
    if dir.exists() {
        return Err(format!("{} is there already.", dir.display()));
    }
    let partial = dir.with_extension("restoring");
    let _ = std::fs::remove_dir_all(&partial);
    let mut restore = || -> Io<()> {
        std::fs::DirBuilder::new().recursive(true).mode(0o700).create(&partial)?;
        read_archive(from, |name, size, content| {
            let mut file = OpenOptions::new().write(true).create_new(true).mode(0o600).open(partial.join(name))?;
            if std::io::copy(content, &mut file)? != size {
                return Err(Error::new(ErrorKind::InvalidData, "this backup is damaged"));
            }
            file.sync_all()
        })?;
        if !exists(&partial) {
            return Err(Error::new(ErrorKind::InvalidData, "this backup holds no space"));
        }
        for name in BESIDE {
            match std::fs::rename(partial.join(name), dir.with_file_name(name)) {
                Err(error) if error.kind() != ErrorKind::NotFound => return Err(error),
                _ => {}
            }
        }
        flush(&partial)?;
        flush(folder_of(dir))?;
        std::fs::rename(&partial, dir)?;
        flush(folder_of(dir))
    };
    restore().map_err(|error| {
        let _ = std::fs::remove_dir_all(&partial);
        format!("The backup couldn't be restored: {error}")
    })
}

#[cfg(test)]
#[path = "sealed_tests.rs"]
mod tests;
