//! This device's copy of what its space showed (docs/architecture/devices.md "The cache"), so the app opens at once and can
//! be read without a connection. It is changed only by what the space sends, and nothing in it goes back there.
//!
//! - **What is kept**: the latest `state`, the latest `thread` of each bot, and the answers to the reads in [`READS`].
//! - **Sealed**: every file is XChaCha20-Poly1305 under a key of the copy's own, which [`super::client::Home`] keeps in the
//!   device's key store. Its name is a hash made with that key, and is sealed in with it, so no file says which bot or note
//!   it is about, or can stand in for another.
//! - **Left out of the system's backups**, as is the key.
//!
//! What the space sends is written a moment later on a thread of its own: a Thread changes many times while a bot works.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, SystemTime};

use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

const NONCE: usize = 24;
const LATER: Duration = Duration::from_millis(500);
/// The attachments and small pictures that were opened, and the other answers: past this the oldest go.
const FILES: u64 = 200 << 20;
const ANSWERS: u64 = 50 << 20;

/// The reads whose answers are kept: what a screen shows, and nothing about Settings.
pub const READS: [&str; 8] = ["notes", "note", "library", "memory", "artifact-page", "asset", "thread-history", "task-transcript"];

/// The parts of the copy, each a folder: what the space sends by itself, answers, and files.
const SHOWN: &str = "shown";
const ANSWER: &str = "answers";
const FILE: &str = "files";

pub type Key = Zeroizing<[u8; 32]>;

/// What is to be written, by folder and name; `None` deletes it.
type Waiting = HashMap<(&'static str, String), Option<Vec<u8>>>;

pub struct Copy {
    dir: PathBuf,
    key: Key,
    waiting: Mutex<Waiting>,
    more: Condvar,
    /// One writer at a time, so an older version never lands on a newer one.
    writing: Mutex<()>,
    /// The bot IDs last seen in a `state`, so `heard` doesn't decrypt `"bots"` from disk on every update.
    bots: Mutex<Option<Vec<String>>>,
}

/// Which copy a read's answer goes to: the message without the ID it was asked with. `None` for what isn't kept.
pub fn question(message: &Value) -> Option<String> {
    let command = if message["type"] == "bot-request" { &message["command"] } else { message };
    let kind = command["type"].as_str().filter(|kind| READS.contains(kind))?;
    let mut asked = message.clone();
    asked.as_object_mut()?.remove("requestId");
    Some(format!("{kind} {asked}"))
}

impl Copy {
    pub fn open(dir: PathBuf, key: Key) -> Arc<Copy> {
        let copy = Arc::new(Copy { dir, key, waiting: Mutex::default(), more: Condvar::new(), writing: Mutex::new(()), bots: Mutex::new(None) });
        let weak = Arc::downgrade(&copy);
        std::thread::spawn(move || write_on(&weak));
        copy
    }

    // ---- what the space sends by itself ----------------------------------------------------------------------------

    /// Keeps a `state` or a `thread`. The Threads of bots a new state no longer has are deleted.
    pub fn heard(&self, message: &Value) {
        match message["type"].as_str() {
            Some("state") => {
                let bots: Vec<_> = message["bots"].as_array().into_iter().flatten().filter_map(|bot| bot["id"].as_str().map(str::to_owned)).collect();
                let previous = {
                    let cached = self.bots.lock().unwrap().clone();
                    cached.unwrap_or_else(|| self.threads())
                };
                for gone in previous.iter().filter(|bot| !bots.contains(bot)) {
                    self.put(SHOWN, thread(gone), None);
                }
                let changed = previous != bots;
                *self.bots.lock().unwrap() = Some(bots.clone());
                if changed {
                    self.put(SHOWN, "bots".into(), Some(json!(bots).to_string().into_bytes()));
                }
                self.put(SHOWN, "state".into(), Some(message.to_string().into_bytes()));
            }
            Some("thread") => {
                if let Some(bot) = message["botId"].as_str() {
                    self.put(SHOWN, thread(bot), Some(message.to_string().into_bytes()));
                }
            }
            _ => {}
        }
    }

    fn threads(&self) -> Vec<String> {
        self.get(SHOWN, "bots").and_then(|bytes| serde_json::from_slice(&bytes).ok()).unwrap_or_default()
    }

    /// The state and the Threads as they were last sent, the state first; nothing without a state.
    pub fn shown(&self) -> Vec<Value> {
        let read = |name: &str| serde_json::from_slice::<Value>(&self.get(SHOWN, name)?).ok();
        let Some(state) = read("state") else { return Vec::new() };
        std::iter::once(state).chain(self.threads().iter().filter_map(|bot| read(&thread(bot)))).collect()
    }

    // ---- the answers to reads --------------------------------------------------------------------------------------

    /// Keeps the answer to a [`question`], with when it came, in seconds.
    pub fn answered(&self, question: &str, result: &Value, at: u64) {
        self.put(folder(question), question.to_owned(), Some(json!({ "at": at, "result": result }).to_string().into_bytes()));
    }

    /// The last answer to a question and when it came.
    pub fn answer(&self, question: &str) -> Option<(Value, u64)> {
        let mut kept: Value = serde_json::from_slice(&self.get(folder(question), question)?).ok()?;
        let path = self.path(folder(question), question);
        // The oldest by use go first.
        let _ = std::fs::File::options().append(true).open(path).and_then(|file| file.set_modified(SystemTime::now()));
        Some((kept["result"].take(), kept["at"].as_u64()?))
    }

    // ---- the files -------------------------------------------------------------------------------------------------

    fn put(&self, folder: &'static str, name: String, bytes: Option<Vec<u8>>) {
        self.waiting.lock().unwrap().insert((folder, name), bytes);
        self.more.notify_all();
    }

    fn get(&self, folder: &'static str, name: &str) -> Option<Vec<u8>> {
        // Not between the two places: what is being written is in neither once it is taken from the first.
        let _one = self.writing.lock().unwrap();
        if let Some(bytes) = self.waiting.lock().unwrap().get(&(folder, name.to_owned())) {
            return bytes.clone();
        }
        let sealed = std::fs::read(self.path(folder, name)).ok()?;
        open(&self.key, &format!("{folder}/{name}"), &sealed)
    }

    fn path(&self, folder: &str, name: &str) -> PathBuf {
        let hash = Sha256::new().chain_update(*self.key).chain_update(folder).chain_update("/").chain_update(name).finalize();
        self.dir.join(folder).join(hex_bytes(&hash))
    }

    /// Writes what waits.
    pub fn flush(&self) {
        let _one = self.writing.lock().unwrap();
        let waiting = std::mem::take(&mut *self.waiting.lock().unwrap());
        let (mut wrote_files, mut wrote_answers) = (false, false);
        for ((folder, name), bytes) in waiting {
            if bytes.is_some() {
                if folder == FILE {
                    wrote_files = true;
                } else if folder == ANSWER {
                    wrote_answers = true;
                }
            }
            let path = self.path(folder, &name);
            let done = match bytes {
                None => std::fs::remove_file(&path).or_else(|error| if error.kind() == std::io::ErrorKind::NotFound { Ok(()) } else { Err(error) }),
                Some(bytes) => self.folder(folder).and_then(|()| seal(&self.key, &format!("{folder}/{name}"), &bytes)).and_then(|sealed| {
                    let new = path.with_extension("new");
                    std::fs::write(&new, sealed)?;
                    std::fs::rename(&new, &path)
                }),
            };
            if let Err(error) = done {
                log::warn!("this device's copy couldn't be kept: {error}");
            }
        }
        if wrote_files {
            trim(&self.dir.join(FILE), FILES);
        }
        if wrote_answers {
            trim(&self.dir.join(ANSWER), ANSWERS);
        }
    }

    fn folder(&self, folder: &str) -> std::io::Result<()> {
        let fresh = !self.dir.exists();
        std::fs::create_dir_all(self.dir.join(folder))?;
        if fresh {
            keep_out_of_backups(&self.dir);
        }
        Ok(())
    }

    /// Clear This Device's Copy: deletes all of it. It fills again from what the space sends next.
    pub fn clear(&self) {
        let _one = self.writing.lock().unwrap();
        self.waiting.lock().unwrap().clear();
        *self.bots.lock().unwrap() = None;
        delete(&self.dir);
    }

    /// How much of the disk it takes.
    pub fn size(&self) -> u64 {
        [SHOWN, ANSWER, FILE].iter().flat_map(|folder| files(&self.dir.join(folder))).map(|(_, _, size)| size).sum()
    }
}

/// What was written without a connection and waits to be sent (devices.md "The queue"). The UI says what is in it and sends
/// it; here it is only kept, each message in a sealed file of its own, under the copy's key.
pub struct Queue {
    dir: PathBuf,
    key: Key,
}

impl Queue {
    pub fn at(dir: PathBuf, key: Key) -> Queue {
        Queue { dir, key }
    }

    fn name(&self, id: &str) -> String {
        let hash = Sha256::new().chain_update(*self.key).chain_update("queue/").chain_update(id).finalize();
        hex_bytes(&hash)
    }

    /// Keeps a message, in place of the one with its ID. It is on the disk when this returns.
    pub fn put(&self, id: &str, message: &str) -> std::io::Result<()> {
        if !self.dir.exists() {
            std::fs::create_dir_all(&self.dir)?;
            keep_out_of_backups(&self.dir);
        }
        let name = self.name(id);
        let new = self.dir.join(format!("{name}.new"));
        std::fs::write(&new, seal(&self.key, &format!("queue/{name}"), message.as_bytes())?)?;
        std::fs::File::open(&new)?.sync_all()?;
        std::fs::rename(new, self.dir.join(name))
    }

    pub fn remove(&self, id: &str) -> std::io::Result<()> {
        match std::fs::remove_file(self.dir.join(self.name(id))) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error),
            _ => Ok(()),
        }
    }

    /// All of them, in no order.
    pub fn all(&self) -> Vec<String> {
        let read = |path: &Path| {
            let name = path.file_name()?.to_str().filter(|name| !name.ends_with(".new"))?;
            String::from_utf8(open(&self.key, &format!("queue/{name}"), &std::fs::read(path).ok()?)?).ok()
        };
        files(&self.dir).iter().filter_map(|(_, path, _)| read(path)).collect()
    }
}

/// Deletes a copy whose key may be gone already.
pub fn delete(dir: &Path) {
    if let Err(error) = std::fs::remove_dir_all(dir)
        && error.kind() != std::io::ErrorKind::NotFound
    {
        log::warn!("this device's copy couldn't be deleted: {error}");
    }
}

fn thread(bot: &str) -> String {
    format!("thread {bot}")
}

fn folder(question: &str) -> &'static str {
    if question.starts_with("asset ") { FILE } else { ANSWER }
}

fn write_on(copy: &Weak<Copy>) {
    while let Some(copy) = copy.upgrade() {
        let waiting = copy.waiting.lock().unwrap();
        // Now and then it looks whether anybody still has the copy.
        let (waiting, _) = copy.more.wait_timeout_while(waiting, Duration::from_secs(5), |waiting| waiting.is_empty()).unwrap();
        let some = !waiting.is_empty();
        drop(waiting);
        if some {
            std::thread::sleep(LATER);
            copy.flush();
        }
    }
}

fn hex_bytes(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = Vec::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize]);
        out.push(HEX[(b & 15) as usize]);
    }
    // SAFETY: `HEX` contains only ASCII bytes.
    unsafe { String::from_utf8_unchecked(out) }
}

fn seal(key: &Key, purpose: &str, bytes: &[u8]) -> std::io::Result<Vec<u8>> {
    let mut nonce = [0u8; NONCE];
    getrandom::fill(&mut nonce).map_err(|error| std::io::Error::other(error.to_string()))?;
    let sealed = XChaCha20Poly1305::new((&**key).into())
        .encrypt(&XNonce::from(nonce), Payload { msg: bytes, aad: purpose.as_bytes() })
        .map_err(|_| std::io::Error::other("it can't be sealed"))?;
    let mut out = Vec::with_capacity(NONCE + sealed.len());
    out.extend_from_slice(&nonce);
    out.extend_from_slice(&sealed);
    Ok(out)
}

fn open(key: &Key, purpose: &str, sealed: &[u8]) -> Option<Vec<u8>> {
    let (nonce, body) = sealed.split_first_chunk::<NONCE>()?;
    XChaCha20Poly1305::new((&**key).into()).decrypt(&XNonce::from(*nonce), Payload { msg: body, aad: purpose.as_bytes() }).ok()
}

/// The files of a folder: when each was last used, where it is, and its size.
fn files(folder: &Path) -> Vec<(SystemTime, PathBuf, u64)> {
    let entries = std::fs::read_dir(folder).into_iter().flatten().flatten();
    entries.filter_map(|entry| entry.metadata().ok().and_then(|is| Some((is.modified().ok()?, entry.path(), is.len())))).collect()
}

/// Deletes the oldest files past `most` bytes.
fn trim(folder: &Path, most: u64) {
    let mut all = files(folder);
    let mut size: u64 = all.iter().map(|(_, _, size)| size).sum();
    if size <= most {
        return;
    }
    all.sort();
    for (_, path, bytes) in all {
        if size <= most {
            break;
        }
        if std::fs::remove_file(path).is_ok() {
            size -= bytes;
        }
    }
}

/// Android's manifest leaves the whole app out.
#[cfg(any(target_os = "ios", target_os = "macos"))]
fn keep_out_of_backups(dir: &Path) {
    use objc2_foundation::{NSNumber, NSString, NSURL, NSURLIsExcludedFromBackupKey};
    let url = NSURL::fileURLWithPath(&NSString::from_str(&dir.to_string_lossy()));
    // SAFETY: the key's value is a Boolean number.
    if let Err(error) = unsafe { url.setResourceValue_forKey_error(Some(&NSNumber::new_bool(true)), NSURLIsExcludedFromBackupKey) } {
        log::warn!("this device's copy stays in its backups: {error}");
    }
}

#[cfg(not(any(target_os = "ios", target_os = "macos")))]
fn keep_out_of_backups(_: &Path) {}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(name: &str, key: u8) -> (PathBuf, Arc<Copy>) {
        let dir = std::env::temp_dir().join(format!("divergent-copy-{name}-{}", std::process::id()));
        (dir.clone(), Copy::open(dir, Zeroizing::new([key; 32])))
    }

    fn thread_of(bot: &str, text: &str) -> Value {
        json!({ "type": "thread", "botId": bot, "items": [{ "kind": "user", "id": "u1", "text": text }] })
    }

    #[test]
    fn what_the_space_showed_is_there_again_sealed_and_only_under_its_key() {
        let (dir, copy) = at("shown", 1);
        assert!(copy.shown().is_empty());
        let state = json!({ "type": "state", "bots": [{ "id": "a" }, { "id": "b" }] });
        copy.heard(&state);
        copy.heard(&thread_of("a", "to look for"));
        copy.heard(&thread_of("b", "later"));
        let all = vec![state, thread_of("a", "to look for"), thread_of("b", "later")];
        assert_eq!(copy.shown(), all, "before it is written");
        copy.flush();
        assert_eq!(copy.shown(), all);
        assert_eq!(Copy::open(dir.clone(), Zeroizing::new([1; 32])).shown(), all);
        assert!(Copy::open(dir.clone(), Zeroizing::new([2; 32])).shown().is_empty());
        for (_, path, _) in files(&dir.join(SHOWN)) {
            let bytes = std::fs::read(path).unwrap();
            assert!(!bytes.windows(11).any(|part| part == b"to look for"));
        }

        // A bot that is gone takes its Thread with it.
        copy.heard(&json!({ "type": "state", "bots": [{ "id": "b" }] }));
        copy.flush();
        assert_eq!(copy.shown().len(), 2);
        assert_eq!(files(&dir.join(SHOWN)).len(), 3);
        assert!(copy.size() > 0);
        copy.clear();
        assert!(copy.shown().is_empty() && !dir.exists());
    }

    #[test]
    fn a_file_put_in_place_of_another_is_not_taken_for_it() {
        let (dir, copy) = at("swapped", 1);
        copy.heard(&json!({ "type": "state", "bots": [{ "id": "a" }, { "id": "b" }] }));
        copy.heard(&thread_of("a", "one"));
        copy.heard(&thread_of("b", "two"));
        copy.flush();
        std::fs::copy(copy.path(SHOWN, "thread a"), copy.path(SHOWN, "thread b")).unwrap();
        assert_eq!(copy.shown().len(), 2);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn an_answer_is_found_by_what_was_asked() {
        let (dir, copy) = at("answers", 1);
        let ask = |id: &str, bot: &str, command: Value| question(&json!({ "type": "bot-request", "botId": bot, "requestId": id, "command": command }));
        let note = |id: &str, bot: &str| ask(id, bot, json!({ "type": "note", "id": "n1" })).unwrap();
        copy.answered(&note("r1", "a"), &json!({ "body": "Kyoto" }), 7);
        copy.flush();
        assert_eq!(copy.answer(&note("r2", "a")), Some((json!({ "body": "Kyoto" }), 7)));
        assert_eq!(copy.answer(&note("r2", "b")), None);
        assert_eq!(ask("r", "a", json!({ "type": "submit", "text": "x" })), None);
        assert_eq!(question(&json!({ "type": "vault", "requestId": "r" })), None);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_waiting_message_is_kept_sealed_until_it_is_taken_out() {
        let dir = std::env::temp_dir().join(format!("divergent-queue-{}", std::process::id()));
        let queue = |key: u8| Queue::at(dir.clone(), Zeroizing::new([key; 32]));
        assert!(queue(1).all().is_empty());
        queue(1).put("a", "to look for").unwrap();
        queue(1).put("b", "two").unwrap();
        queue(1).put("b", "three").unwrap();
        let mut all = queue(1).all();
        all.sort();
        assert_eq!(all, ["three", "to look for"]);
        assert!(queue(2).all().is_empty());
        assert!(files(&dir).iter().all(|(_, path, _)| !std::fs::read(path).unwrap().windows(11).any(|part| part == b"to look for")));
        queue(1).remove("a").unwrap();
        queue(1).remove("a").unwrap();
        assert_eq!(queue(1).all(), ["three"]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_files_used_longest_ago_go_first() {
        let dir = std::env::temp_dir().join(format!("divergent-copy-trim-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, age) in [("old", 300), ("older", 400), ("new", 0)] {
            std::fs::write(dir.join(name), [0; 100]).unwrap();
            std::fs::File::options().append(true).open(dir.join(name)).unwrap().set_modified(SystemTime::now() - Duration::from_secs(age)).unwrap();
        }
        trim(&dir, 250);
        assert!(!dir.join("older").exists() && dir.join("old").exists());
        trim(&dir, 100);
        assert!(!dir.join("old").exists() && dir.join("new").exists());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
