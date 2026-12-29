//! Where the space keeps its roster (docs/architecture/devices.md "The roster"): in a file beside the space, because a
//! locked space has to know its devices, and as a copy inside it. The signatures keep anyone from adding to the list;
//! the copy keeps them from putting another list, or an older one, in its place.

use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use divergent_host::files::Files;
use divergent_host::sealed::Space;
use divergent_roster::Roster;
use serde_json::{Value, json};

const FILE: &str = "roster.json";

pub struct Members {
    file: PathBuf,
    roster: Mutex<Roster>,
}

impl Members {
    /// The list as it was left. A new space begins it with `first`, the entry its first device signed.
    pub fn open(data: &Path, first: Option<&Value>) -> Members {
        let file = data.join(FILE);
        let kept = match std::fs::read(&file) {
            Ok(text) => parse(&text).inspect_err(|error| log::error!("the list of devices can't be used, so none can connect: {error}")).ok(),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                first.map(|first| Roster::from_entries(std::slice::from_ref(first))).and_then(|roster| roster.inspect_err(|error| log::error!("the first device can't be used: {error}")).ok())
            }
            Err(error) => {
                log::error!("the list of devices can't be read: {error}");
                None
            }
        };
        Members { file, roster: Mutex::new(kept.unwrap_or_default()) }
    }

    pub fn now(&self) -> Roster {
        self.roster.lock().unwrap().clone()
    }

    pub fn has(&self, device: &str) -> bool {
        self.roster.lock().unwrap().device(device).is_some()
    }

    /// Adds an entry, on disk before it counts.
    pub fn append(&self, entry: Value, space: Option<&Space>) -> Result<Roster, String> {
        let mut next = self.now();
        next.append(entry).map_err(|e| e.to_string())?;
        self.set(next, space)
    }

    /// Goes on to a longer list that a device has. `None` when the space knows as much.
    pub fn follow(&self, entries: &[Value], space: Option<&Space>) -> Result<Option<Roster>, String> {
        let now = self.now();
        let next = now.follow(entries).map_err(|e| e.to_string())?;
        // The one entry nobody signs: a device could have made it up.
        if entries[now.entries().len()..].iter().any(|entry| entry["op"] == "reset") {
            return Err("Only the administrator can reset your devices.".into());
        }
        if next.entries().len() == now.entries().len() { Ok(None) } else { self.set(next, space).map(Some) }
    }

    fn set(&self, next: Roster, space: Option<&Space>) -> Result<Roster, String> {
        let mut roster = self.roster.lock().unwrap();
        replace(&self.file, text(&next).as_bytes())?;
        *roster = next.clone();
        if let Some(space) = space {
            // The file is ahead of the copy then, which the next unlocking makes good.
            let _ = seal(space, &next).inspect_err(|error| log::warn!("{error}"));
        }
        Ok(next)
    }

    /// Compares the list with the copy in the space that was just opened, and makes both the same. Resolves whether the
    /// list became another one. The longer of the two counts when it goes on from the other; otherwise the copy does.
    pub fn check(&self, space: &Space) -> Result<bool, String> {
        let mut roster = self.roster.lock().unwrap();
        let sealed = match space.record(FILE) {
            Some(text) => parse(text.as_bytes()).map_err(|error| format!("The space's own list of devices is damaged: {error}"))?,
            None => Roster::default(),
        };
        if roster.begins_with(&sealed) {
            if !roster.entries().is_empty() {
                replace(&self.file, text(&roster).as_bytes())?;
                seal(space, &roster)?;
            }
            return Ok(false);
        }
        if !sealed.begins_with(&roster) {
            log::error!("the list of devices was changed from outside, so the space's own takes its place");
        }
        replace(&self.file, text(&sealed).as_bytes())?;
        *roster = sealed;
        Ok(true)
    }
}

fn parse(text: &[u8]) -> Result<Roster, String> {
    let entries: Vec<Value> = serde_json::from_slice(text).map_err(|e| e.to_string())?;
    Roster::from_entries(&entries).map_err(|e| e.to_string())
}

fn text(roster: &Roster) -> String {
    json!(roster.entries()).to_string()
}

fn seal(space: &Space, roster: &Roster) -> Result<(), String> {
    let text = text(roster);
    // Written only when it changed: every unlocking comes by here.
    if space.record(FILE).as_ref() == Some(&text) {
        return Ok(());
    }
    space.set_record(FILE, &text).map_err(|e| format!("the list of devices couldn't be copied into the space: {e}"))
}

/// Writes a file for its owner alone, whole or not at all, also when the power goes.
pub fn replace(file: &Path, bytes: &[u8]) -> Result<(), String> {
    if std::fs::read(file).is_ok_and(|now| now == bytes) {
        return Ok(());
    }
    let write = || {
        let beside = file.with_extension("new");
        match std::fs::remove_file(&beside) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => return Err(error),
            _ => {}
        }
        let mut to = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&beside)?;
        to.write_all(bytes)?;
        to.sync_all()?;
        std::fs::rename(&beside, file)?;
        let folder = file.parent().filter(|folder| !folder.as_os_str().is_empty()).unwrap_or(Path::new("."));
        std::fs::File::open(folder)?.sync_all()
    };
    write().map_err(|e| format!("{} can't be written: {e}", file.display()))
}
