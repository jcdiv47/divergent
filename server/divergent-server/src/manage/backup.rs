//! Nightly backups (docs/architecture/server.md "Backups"): the folder with them, when one is due, and the copies as they
//! come from the spaces. A space sends its archive over the manager's socket, still encrypted, and gets it back the same
//! way after a restore, so it needs no access to the folder, and the manager none to a space.
//!
//! In the folder are `divergent-backups.json`, which says whose they are, `server/<date>.divergentserver` and
//! `<space>/<date>.divergentspace`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Error, ErrorKind, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use divergent_host::backup::{kept, local_at};
use divergent_host::sealed;
use divergent_roster::recovery::RecoveryCode;
use divergent_roster::seal;
use serde_json::{Value, json};
use zeroize::Zeroizing;

use super::{Connection, Event};
use crate::roster::replace;

/// Marks a folder as one server's backups. Without it nothing is written: the disk may not be there.
const MARK: &str = "divergent-backups.json";
const SERVER: &str = "server";
const SERVERS: &str = "divergentserver";
const SPACES: &str = "divergentspace";
const MAGIC: &[u8; 8] = b"DIVSRV01";
/// Backups are made from this hour on.
const HOUR: u64 = 3;
/// A failed one is tried again after this long.
pub const AGAIN: Duration = Duration::from_secs(60 * 60);
/// How long a space may take, which copies its databases before it sends anything.
const PATIENCE: Duration = Duration::from_secs(60 * 60);

/// The night a moment belongs to: a day begins at three.
pub fn night(now: u64) -> String {
    local_at(now.saturating_sub(HOUR * 60 * 60 * 1000)).0
}

// ---- the folder -----------------------------------------------------------------------------------------------------

/// The server whose backups are in the folder, if any are.
pub fn owner(folder: &Path) -> Result<Option<String>, String> {
    let here = |e: Error| format!("The backup folder {} can't be used: {e}", folder.display());
    match std::fs::read(folder.join(MARK)) {
        Ok(text) => {
            let mark: Value = serde_json::from_slice(&text).unwrap_or_default();
            mark["server"].as_str().map(|id| Some(id.to_owned())).ok_or_else(|| format!("{MARK} in {} is damaged.", folder.display()))
        }
        Err(error) if error.kind() == ErrorKind::NotFound => {
            if std::fs::read_dir(folder).map_err(here)?.next().is_some() {
                return Err(format!("{} holds something else. Name a new or empty folder.", folder.display()));
            }
            Ok(None)
        }
        Err(error) => Err(here(error)),
    }
}

/// Takes the folder for this server's backups.
pub fn claim(folder: &Path, server: &str) -> Result<(), String> {
    match owner(folder)? {
        Some(id) if id == server => Ok(()),
        Some(_) => Err("That folder has another server's backups.".into()),
        None => write(&folder.join(MARK), json!({ "server": server }).to_string().as_bytes()),
    }
}

/// Everything here is encrypted or public, and has to be readable for whatever copies the folder on.
fn write(file: &Path, bytes: &[u8]) -> Result<(), String> {
    replace(file, bytes)?;
    readable(file, 0o644).map_err(|e| e.to_string())
}

fn readable(path: &Path, mode: u32) -> std::io::Result<()> {
    std::fs::set_permissions(path, PermissionsExt::from_mode(mode))
}

fn subfolder(folder: &Path, name: &str) -> Result<PathBuf, String> {
    let to = folder.join(name);
    std::fs::create_dir_all(&to).and_then(|()| readable(&to, 0o755)).map_err(|e| why(&e))?;
    Ok(to)
}

/// The dates there is a backup of, the newest first.
fn dates(folder: &Path, extension: &str) -> Vec<String> {
    let names = std::fs::read_dir(folder).into_iter().flatten().flatten().filter_map(|entry| entry.file_name().into_string().ok());
    let is_date = |date: &str| date.len() == 10 && date.bytes().enumerate().all(|(at, b)| if at == 4 || at == 7 { b == b'-' } else { b.is_ascii_digit() });
    let mut dates: Vec<String> = names.filter_map(|name| name.strip_suffix(extension)?.strip_suffix('.').filter(|date| is_date(date)).map(str::to_owned)).collect();
    dates.sort_by(|a, b| b.cmp(a));
    dates
}

fn prune(folder: &Path, extension: &str) {
    let dates = dates(folder, extension);
    let named: Vec<&str> = dates.iter().map(String::as_str).collect();
    for (date, _) in dates.iter().zip(kept(&named)).filter(|(_, keep)| !keep) {
        let _ = std::fs::remove_file(folder.join(format!("{date}.{extension}")));
    }
}

/// Deletes a space's backups. Anything else in its folder stays, and the folder with it. Resolves whether none is left.
fn forget(folder: &Path) -> bool {
    for date in dates(folder, SPACES) {
        let _ = std::fs::remove_file(folder.join(format!("{date}.{SPACES}")));
    }
    let _ = std::fs::remove_dir(folder);
    // One that can't be read may still have some.
    match std::fs::read_dir(folder) {
        Ok(_) => dates(folder, SPACES).is_empty(),
        Err(error) => error.kind() == std::io::ErrorKind::NotFound,
    }
}

/// The newest backup, or the newest that isn't after `until`.
fn newest(folder: &Path, extension: &str, until: Option<&str>) -> Option<PathBuf> {
    let date = dates(folder, extension).into_iter().find(|date| until.is_none_or(|until| date.as_str() <= until))?;
    Some(folder.join(format!("{date}.{extension}")))
}

pub fn newest_of_space(folder: &Path, space: &str, until: Option<&str>) -> Option<PathBuf> {
    newest(&folder.join(space), SPACES, until)
}

fn why(error: &Error) -> String {
    match error.kind() {
        ErrorKind::StorageFull | ErrorKind::QuotaExceeded => "The backup folder is full.".into(),
        ErrorKind::PermissionDenied | ErrorKind::ReadOnlyFilesystem => "The backup folder can't be written to.".into(),
        ErrorKind::InvalidData => "The copy didn't arrive whole.".into(),
        ErrorKind::TimedOut | ErrorKind::WouldBlock => "The space took too long.".into(),
        _ => format!("The copy couldn't be kept: {error}"),
    }
}

// ---- the server's part ----------------------------------------------------------------------------------------------

/// Seals the server's part to its recovery code. The server has the code's public half only, so it can't open it itself.
pub fn seal_server(server: &Value, secrets: &Value, to: &str) -> Result<Vec<u8>, String> {
    let text = Zeroizing::new(json!({ "server": server, "secrets": secrets }).to_string());
    let sealed = seal::seal_backup(text.as_bytes(), to).ok_or("The server's part can't be sealed to its recovery code.")?;
    Ok([MAGIC.as_slice(), &sealed].concat())
}

/// Opens the newest backup of the server's part. Resolves what [`seal_server`] was given.
pub fn open_server(folder: &Path, code: &RecoveryCode, until: Option<&str>) -> Result<Value, String> {
    let file = newest(&folder.join(SERVER), SERVERS, until).ok_or("There is no backup of a server in that folder.")?;
    let bytes = std::fs::read(&file).map_err(|e| format!("{} can't be read: {e}", file.display()))?;
    let sealed = bytes.strip_prefix(MAGIC.as_slice()).ok_or("That isn't a server's backup, or it is damaged.")?;
    let text = seal::open_backup(sealed, &*code.sealing_key()).ok_or("The code doesn't open this backup, or it is damaged. A backup opens with the code the server had then.")?;
    serde_json::from_slice(&text).map_err(|_| "This backup is damaged.".into())
}

// ---- making them ----------------------------------------------------------------------------------------------------

/// What a space may do on a connection of its own: send its archive, or fetch it.
pub enum Transfer {
    Keep(PathBuf, Sender<Result<u64, String>>),
    Fetch(PathBuf),
}

/// By space. Each is good once.
pub type Transfers = Arc<Mutex<HashMap<String, Transfer>>>;

/// Serves a space's transfer. `rest` is what was read already.
pub fn transfer(transfers: &Transfers, space: &str, sends: bool, rest: Vec<u8>, mut stream: UnixStream) {
    let _ = stream.set_read_timeout(Some(PATIENCE));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5 * 60)));
    let expected = {
        let mut transfers = transfers.lock().unwrap();
        if transfers.get(space).is_some_and(|transfer| matches!(transfer, Transfer::Keep(..)) == sends) { transfers.remove(space) } else { None }
    };
    match expected {
        Some(Transfer::Keep(to, done)) => {
            let kept = sealed::keep_archive(&mut std::io::Cursor::new(rest).chain(stream), &to).and_then(|size| readable(&to, 0o644).map(|()| size));
            let _ = done.send(kept.map_err(|e| why(&e)));
        }
        Some(Transfer::Fetch(from)) => {
            // Damaged or cut off, the space finds out for itself.
            let sent = File::open(from).and_then(|mut file| std::io::copy(&mut file, &mut stream));
            if let Err(error) = sent {
                log::warn!("a space didn't get its backup: {error}");
            }
        }
        None => log::warn!("space {space} has nothing to send or fetch"),
    }
}

/// One night's work, or what the administrator asked for.
pub struct Job {
    pub folder: PathBuf,
    pub server_id: String,
    /// The server's part, sealed, if it is due.
    pub server: Option<Vec<u8>>,
    /// The spaces that are due, and how to reach them.
    pub spaces: Vec<(String, Option<Arc<Connection>>)>,
    /// People who were erased long ago, whose backups go.
    pub aged: Vec<String>,
    pub transfers: Transfers,
}

impl Job {
    /// Works through it, one after the other, off the manager's own thread.
    pub fn start(self, now: u64, events: Sender<Event>) {
        std::thread::spawn(move || {
            let date = local_at(now).0;
            // A disk that isn't there leaves an empty folder in its place, which isn't filled.
            let look = || match owner(&self.folder) {
                Ok(Some(id)) if id == self.server_id => Ok(()),
                Ok(Some(_)) => Err("The backup folder has another server's backups.".to_owned()),
                Ok(None) | Err(_) => Err("The backup folder isn't there. Is its disk connected? Connect it, then restart divergent-manager.".to_owned()),
            };
            let there = look();
            if let Some(sealed) = &self.server {
                let result = there.clone().and_then(|()| self.keep_server(sealed, &date));
                let _ = events.send(Event::BackedUp(None, result));
            }
            for (space, connection) in &self.spaces {
                let result = there.clone().and_then(|()| self.keep_space(space, connection.as_deref(), &date));
                let _ = events.send(Event::BackedUp(Some(space.clone()), result));
            }
            let mut forgotten: Vec<String> = self.aged.iter().filter(|space| there.is_ok() && forget(&self.folder.join(space))).cloned().collect();
            // The disk may have gone meanwhile, and their backups with it.
            if look().is_err() {
                forgotten.clear();
            }
            let _ = events.send(Event::BackupDone(forgotten));
        });
    }

    fn keep_server(&self, sealed: &[u8], date: &str) -> Result<(), String> {
        let folder = subfolder(&self.folder, SERVER)?;
        let file = folder.join(format!("{date}.{SERVERS}"));
        write(&file, sealed)?;
        if std::fs::read(&file).map_err(|e| why(&e))? != sealed {
            return Err("The server's part didn't read back as it was written.".into());
        }
        prune(&folder, SERVERS);
        Ok(())
    }

    fn keep_space(&self, space: &str, connection: Option<&Connection>, date: &str) -> Result<(), String> {
        let connection = connection.ok_or("The space isn't running.")?;
        let folder = subfolder(&self.folder, space)?;
        let (done, kept) = channel();
        self.transfers.lock().unwrap().insert(space.into(), Transfer::Keep(folder.join(format!("{date}.{SPACES}")), done));
        connection.say(&json!({ "type": "back-up" }));
        let until = std::time::Instant::now() + PATIENCE;
        let result = loop {
            match kept.recv_timeout(Duration::from_secs(1)) {
                Ok(result) => break result,
                Err(RecvTimeoutError::Timeout) if connection.is_open() && std::time::Instant::now() < until => {}
                // It locked, crashed or was updated meanwhile. A transfer that began still says how it went.
                Err(_) => break Err("The space didn't finish its copy.".into()),
            }
        };
        self.transfers.lock().unwrap().remove(space);
        result?;
        prune(&folder, SPACES);
        Ok(())
    }
}

// ---- the space's end ------------------------------------------------------------------------------------------------

/// Connects as a space to send or fetch its archive.
pub fn connect(socket: &Path, id: &str, what: &str) -> std::io::Result<UnixStream> {
    let mut stream = UnixStream::connect(socket)?;
    stream.set_write_timeout(Some(Duration::from_secs(5 * 60)))?;
    stream.set_read_timeout(Some(Duration::from_secs(5 * 60)))?;
    stream.write_all(format!("{}\n", json!({ "type": what, "id": id })).as_bytes())?;
    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;
    use divergent_roster::recovery::Whose;

    fn folder(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!("divergent-backups-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        folder
    }

    #[test]
    fn a_folder_is_one_servers_and_never_somebody_elses() {
        let folder = folder("claimed");
        assert_eq!(owner(&folder), Ok(None));
        claim(&folder, "one").unwrap();
        claim(&folder, "one").unwrap();
        assert!(claim(&folder, "two").is_err());
        std::fs::remove_file(folder.join(MARK)).unwrap();
        std::fs::write(folder.join("photo.jpg"), "").unwrap();
        assert!(claim(&folder, "one").unwrap_err().contains("something else"));
        assert!(owner(&folder.join("missing")).is_err());
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn the_servers_part_opens_with_its_code_only() {
        let folder = folder("sealed");
        let (code, other) = (RecoveryCode::new(Whose::Server).unwrap(), RecoveryCode::new(Whose::Server).unwrap());
        let sealed = seal_server(&json!({ "name": "Home" }), &json!({ "relayToken": "secret" }), &code.sealed_to()).unwrap();
        assert!(!sealed.windows(6).any(|part| part == b"secret"));
        let server = subfolder(&folder, SERVER).unwrap();
        for (date, bytes) in [("2026-12-01", sealed.as_slice()), ("2026-12-02", b"damaged")] {
            std::fs::write(server.join(format!("{date}.{SERVERS}")), bytes).unwrap();
        }
        assert!(open_server(&folder, &code, None).is_err());
        assert_eq!(open_server(&folder, &code, Some("2026-12-01")).unwrap()["secrets"]["relayToken"], "secret");
        assert!(open_server(&folder, &other, Some("2026-12-01")).unwrap_err().contains("doesn't open"));
        assert!(open_server(&folder, &code, Some("2026-11-30")).unwrap_err().contains("no backup"));
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn old_backups_go_and_other_files_stay() {
        let folder = folder("pruned");
        for day in 1..=31 {
            std::fs::write(folder.join(format!("2026-12-{day:02}.{SPACES}")), "").unwrap();
        }
        for other in ["note.txt", "2026-12-1.divergentspace", "2026-12-01.partial"] {
            std::fs::write(folder.join(other), "").unwrap();
        }
        prune(&folder, SPACES);
        assert_eq!(dates(&folder, SPACES).len(), 7 + 4);
        assert_eq!(dates(&folder, SPACES)[0], "2026-12-31");
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 7 + 4 + 3);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_space_is_forgotten_once_none_of_its_backups_is_left() {
        let folder = folder("forgotten");
        let (space, kept) = (folder.join("s1"), folder.join("s2"));
        for one in [&space, &kept] {
            std::fs::create_dir_all(one).unwrap();
            std::fs::write(one.join(format!("2026-12-01.{SPACES}")), "").unwrap();
        }
        std::fs::write(kept.join("note.txt"), "").unwrap();
        assert!(forget(&space) && !space.exists() && forget(&space));
        assert!(forget(&kept) && kept.join("note.txt").exists());
        // What can't be deleted is tried again another night.
        std::fs::create_dir(kept.join(format!("2026-12-02.{SPACES}"))).unwrap();
        assert!(!forget(&kept));
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_night_begins_at_three() {
        let hour = 60 * 60 * 1000;
        // Whatever zone this machine is in.
        let midnight = (0..24).map(|n| 1_800_000_000_000 + n * hour).find(|at| local_at(*at).1 == 0).unwrap();
        assert_eq!(night(midnight + 2 * hour), night(midnight - hour));
        assert_ne!(night(midnight + 3 * hour), night(midnight + 2 * hour));
    }
}
