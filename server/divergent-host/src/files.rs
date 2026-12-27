//! Where a space's data is kept. The bindings ([`super::vault`], [`super::sqlite`]) and the host's own small records work
//! with paths and plain contents, and whoever runs the host gives it [`Files`] that keep them: as ordinary files and
//! databases ([`PlainFiles`], what the app does), or sealed (`sealed::Space`, what the server does).

use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use rusqlite::{Connection, OpenFlags};
use serde_json::{Value as Json, json};

/// The two trees the vault bindings name.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Root {
    /// The vault: knowledge as files.
    Vault,
    /// The private dataset folder.
    Data,
}

impl Root {
    pub fn named(name: &str) -> Result<Root, String> {
        match name {
            "vault" => Ok(Root::Vault),
            "data" => Ok(Root::Data),
            _ => Err(format!("Unknown vault root {name}")),
        }
    }
}

/// How a database is opened.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Open {
    /// Made when it isn't there.
    Write,
    Read,
}

/// Tells one state of a file from any other, also when its size and time are the same.
pub type Version = Vec<u8>;

/// Every path is relative. One that is absolute, has `..`, or leaves its tree through a link is refused.
pub trait Files: Send + Sync {
    /// The file's bytes; `None` when there is none.
    fn read(&self, root: Root, path: &str) -> Result<Option<Vec<u8>>, String>;
    /// Replaces the file whole: a reader never sees half of it, and neither does the next start after a crash.
    fn write(&self, root: Root, path: &str, bytes: &[u8]) -> Result<(), String>;
    /// `{ path, dir, size, mtime, link }`, with `path` as asked.
    fn stat(&self, root: Root, path: &str) -> Result<Option<Json>, String>;
    /// The stats below a folder, without what is inside hidden folders.
    fn list(&self, root: Root, path: &str, recursive: bool) -> Result<Vec<Json>, String>;
    /// Removing what isn't there succeeds.
    fn remove(&self, root: Root, path: &str) -> Result<(), String>;
    /// Takes a folder of the vault away for good, but not at once: `trash`, `kept` when it stays where it is, or `gone`
    /// when there is none.
    fn trash(&self, path: &str) -> Result<&'static str, String>;
    /// The version of a file in the vault; `None` when there is no such file.
    fn version(&self, path: &str) -> Result<Option<Version>, String>;
    /// Where a tree is, for Settings.
    fn location(&self, root: Root) -> String;
    /// Opens one of the host's own databases, such as `store/runtime.sqlite`.
    fn open_store(&self, path: &str, how: Open) -> Result<Connection, String>;
    fn open_dataset(&self, path: &str, how: Open) -> Result<Connection, String>;
    /// Opens a database somebody put into the vault's `Import` folder, to read it only.
    fn open_import(&self, path: &str) -> Result<Connection, String>;
    /// A small text the host keeps for itself, such as `webhooks.json`.
    fn record(&self, name: &str) -> Option<String>;
    fn set_record(&self, name: &str, text: &str) -> Result<(), String>;
}

/// [`Files::record`] as JSON.
pub fn json_record(files: Option<&Arc<dyn Files>>, name: &str) -> Option<Json> {
    serde_json::from_str(&files?.record(name)?).ok()
}

pub fn set_json_record(files: Option<&Arc<dyn Files>>, name: &str, value: &Json) -> Result<(), String> {
    files.ok_or("The agent is not running")?.set_record(name, &value.to_string())
}

/// Ordinary files and databases in folders of their own.
pub struct PlainFiles {
    data: PathBuf,
    vault: PathBuf,
    datasets: PathBuf,
}

impl PlainFiles {
    /// `data` is the tenant's private folder, which holds the runtime store.
    pub fn new(data: PathBuf, vault: PathBuf, datasets: PathBuf) -> Self {
        let _ = std::fs::create_dir_all(&vault);
        let _ = std::fs::create_dir_all(&datasets);
        Self { data, vault, datasets }
    }

    fn at(&self, root: Root, path: &str) -> Result<PathBuf, String> {
        checked(
            match root {
                Root::Vault => &self.vault,
                Root::Data => &self.datasets,
            },
            path,
        )
    }
}

impl Files for PlainFiles {
    fn read(&self, root: Root, path: &str) -> Result<Option<Vec<u8>>, String> {
        match std::fs::read(self.at(root, path)?) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.to_string()),
        }
    }

    fn write(&self, root: Root, path: &str, bytes: &[u8]) -> Result<(), String> {
        write_atomic(&self.at(root, path)?, bytes)
    }

    fn stat(&self, root: Root, path: &str) -> Result<Option<Json>, String> {
        Ok(stat_json(&self.at(root, path)?, path))
    }

    fn list(&self, root: Root, path: &str, recursive: bool) -> Result<Vec<Json>, String> {
        let mut out = Vec::new();
        list(&self.at(root, path)?, if path == "." { "" } else { path }, recursive, &mut out);
        Ok(out)
    }

    fn remove(&self, root: Root, path: &str) -> Result<(), String> {
        match std::fs::remove_file(self.at(root, path)?) {
            Err(error) if error.kind() != ErrorKind::NotFound => Err(error.to_string()),
            _ => Ok(()),
        }
    }

    fn trash(&self, path: &str) -> Result<&'static str, String> {
        let at = self.at(Root::Vault, path)?;
        if !at.exists() {
            return Ok("gone");
        }
        // `"kept"`: the device has no Trash the app can use, and the folder stays put.
        Ok(if super::services::device().trash(&at) { "trash" } else { "kept" })
    }

    /// One replaced or changed is another version, also when its size and modification time were kept: its inode or its
    /// change time isn't.
    fn version(&self, path: &str) -> Result<Option<Version>, String> {
        use std::os::unix::fs::MetadataExt;
        let at = self.at(Root::Vault, path)?;
        // A pipe would never end.
        let Some(meta) = std::fs::metadata(at).ok().filter(|meta| meta.is_file()) else { return Ok(None) };
        let parts = [meta.size() as i64, meta.mtime(), meta.mtime_nsec(), meta.ctime(), meta.ctime_nsec(), meta.dev() as i64, meta.ino() as i64];
        Ok(Some(parts.iter().flat_map(|part| part.to_le_bytes()).collect()))
    }

    fn location(&self, root: Root) -> String {
        match root {
            Root::Vault => self.vault.display().to_string(),
            Root::Data => self.datasets.display().to_string(),
        }
    }

    fn open_store(&self, path: &str, how: Open) -> Result<Connection, String> {
        open_plain(&resolve(&self.data, path)?, how)
    }

    fn open_dataset(&self, path: &str, how: Open) -> Result<Connection, String> {
        open_plain(&self.at(Root::Data, path)?, how)
    }

    fn open_import(&self, path: &str) -> Result<Connection, String> {
        open_plain(&checked(&self.vault.join("Import"), path)?, Open::Read)
    }

    fn record(&self, name: &str) -> Option<String> {
        std::fs::read_to_string(self.data.join(name)).ok()
    }

    fn set_record(&self, name: &str, text: &str) -> Result<(), String> {
        let path = self.data.join(name);
        let temp = path.with_extension("tmp");
        std::fs::write(&temp, text).map_err(|e| e.to_string())?;
        std::fs::rename(&temp, &path).map_err(|e| e.to_string())
    }
}

/// Opens a database file that isn't encrypted.
fn open_plain(file: &Path, how: Open) -> Result<Connection, String> {
    if let Some(parent) = file.parent().filter(|_| how == Open::Write) {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    Connection::open_with_flags(file, flags(how)).map_err(|e| e.to_string())
}

pub(crate) fn flags(how: Open) -> OpenFlags {
    OpenFlags::SQLITE_OPEN_NO_MUTEX
        | match how {
            Open::Read => OpenFlags::SQLITE_OPEN_READ_ONLY,
            Open::Write => OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE,
        }
}

/// `relative` below `root`: no absolute path and no `..`.
pub fn resolve(root: &Path, relative: &str) -> Result<PathBuf, String> {
    use std::path::Component;
    let path = Path::new(relative);
    if relative.is_empty() || path.is_absolute() {
        return Err(format!("Path must be relative: {relative}"));
    }
    if path.components().any(|part| !matches!(part, Component::Normal(_) | Component::CurDir)) {
        return Err(format!("Path leaves its folder: {relative}"));
    }
    Ok(root.join(path))
}

/// Resolves `relative` and refuses a path whose existing part leaves the root
/// through a symbolic link.
pub fn checked(root: &Path, relative: &str) -> Result<PathBuf, String> {
    if relative.is_empty() || relative == "." {
        return Ok(root.to_path_buf());
    }
    let path = resolve(root, relative)?;
    let canonical_root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let mut probe = path.clone();
    while probe != root {
        if let Ok(real) = probe.canonicalize() {
            if !real.starts_with(&canonical_root) {
                return Err(format!("Path leaves the vault: {relative}"));
            }
            break;
        }
        if !probe.pop() {
            break;
        }
    }
    Ok(path)
}

fn stat_json(path: &Path, relative: &str) -> Option<Json> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    let modified = meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_millis() as f64).unwrap_or(0.0);
    Some(json!({
        "path": relative,
        "dir": meta.is_dir(),
        "size": meta.len(),
        "mtime": modified,
        "link": meta.file_type().is_symlink(),
    }))
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = path.parent().ok_or("No parent folder")?;
    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let temp = parent.join(format!(".{name}.divergent-tmp"));
    {
        let mut file = std::fs::File::create(&temp).map_err(|e| e.to_string())?;
        file.write_all(bytes).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
    }
    std::fs::rename(&temp, path).map_err(|e| e.to_string())
}

fn list(dir: &Path, prefix: &str, recursive: bool, out: &mut Vec<Json>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.ends_with(".divergent-tmp") {
            continue;
        }
        let relative = if prefix.is_empty() { name.clone() } else { format!("{prefix}/{name}") };
        let path = entry.path();
        if let Some(stat) = stat_json(&path, &relative) {
            let is_dir = stat["dir"].as_bool().unwrap_or(false) && !stat["link"].as_bool().unwrap_or(false);
            out.push(stat);
            if recursive && is_dir && !name.starts_with('.') && out.len() < 20_000 {
                list(&path, &relative, true, out);
            }
        }
    }
}
