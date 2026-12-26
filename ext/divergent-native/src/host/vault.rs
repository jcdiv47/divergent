//! Vault files for the vault layer: read, atomic write (a temporary file in
//! the same folder, flushed, then renamed), list, stat, remove, and moving a
//! top-level folder to the Trash. Every path is relative to the vault folder
//! (`vault`) or the private dataset folder (`data`): no absolute paths, no
//! `..`, and no symbolic links out.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::time::UNIX_EPOCH;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use rquickjs::{Ctx, Function, Object};

use super::sqlite::resolve;
use super::{Job, call_js, runtime, throw};

fn root<'a>(name: &str, vault: &'a Path, data: &'a Path) -> Result<&'a Path, String> {
    match name {
        "vault" => Ok(vault),
        "data" => Ok(data),
        _ => Err(format!("Unknown vault root {name}")),
    }
}

/// Resolves `relative` and refuses a path whose existing part leaves the root
/// through a symbolic link.
pub fn checked(root: &Path, relative: &str) -> Result<PathBuf, String> {
    let path = if relative.is_empty() || relative == "." { root.to_path_buf() } else { resolve(root, relative)? };
    let canonical_root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let mut probe = path.clone();
    loop {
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

fn stat_json(path: &Path, relative: &str) -> Option<serde_json::Value> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    let modified = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as f64)
        .unwrap_or(0.0);
    Some(serde_json::json!({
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

fn list(root: &Path, dir: &Path, prefix: &str, recursive: bool, out: &mut Vec<serde_json::Value>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with(".divergent-tmp") || name.ends_with(".divergent-tmp") {
            continue;
        }
        let relative = if prefix.is_empty() { name.clone() } else { format!("{prefix}/{name}") };
        let path = entry.path();
        if let Some(stat) = stat_json(&path, &relative) {
            let is_dir = stat["dir"].as_bool().unwrap_or(false) && !stat["link"].as_bool().unwrap_or(false);
            out.push(stat);
            if recursive && is_dir && !name.starts_with('.') && out.len() < 20_000 {
                list(root, &path, &relative, true, out);
            }
        }
    }
}

/// How many small pictures are made at once: a large photo takes a lot of memory while it is decoded.
const THUMBS_AT_ONCE: usize = 2;
/// The most small pictures kept, and the most bytes of them.
const THUMBS_KEPT: usize = 512;
const THUMB_BYTES_KEPT: usize = 4 << 20;

/// The file a small picture was made from. One replaced or changed is another, also when its size and modification time
/// were kept: its inode or its change time isn't.
#[derive(Clone, PartialEq, Eq, Hash)]
struct ThumbKey {
    path: PathBuf,
    side: u32,
    size: u64,
    modified: (i64, i64),
    changed: (i64, i64),
    inode: (u64, u64),
}

impl ThumbKey {
    fn of(path: &Path, side: u32, meta: &std::fs::Metadata) -> Self {
        use std::os::unix::fs::MetadataExt;
        Self {
            path: path.to_path_buf(),
            side,
            size: meta.len(),
            modified: (meta.mtime(), meta.mtime_nsec()),
            changed: (meta.ctime(), meta.ctime_nsec()),
            inode: (meta.dev(), meta.ino()),
        }
    }
}

/// The small pictures made since the app started, those used last. In memory only: they are derived, and the vault,
/// its backups and the disk never see them. `None` is a file that is no picture.
#[derive(Default)]
struct ThumbCache {
    made: HashMap<ThumbKey, (u64, Option<String>)>,
    uses: u64,
    bytes: usize,
}

impl ThumbCache {
    fn get(&mut self, key: &ThumbKey) -> Option<Option<String>> {
        self.uses += 1;
        let (used, thumb) = self.made.get_mut(key)?;
        *used = self.uses;
        Some(thumb.clone())
    }

    fn insert(&mut self, key: ThumbKey, thumb: Option<String>) {
        let size = |thumb: &Option<String>| thumb.as_ref().map_or(0, String::len);
        if size(&thumb) > THUMB_BYTES_KEPT {
            return;
        }
        self.uses += 1;
        self.bytes += size(&thumb);
        if let Some((_, old)) = self.made.insert(key, (self.uses, thumb)) {
            self.bytes -= size(&old);
        }
        while self.made.len() > THUMBS_KEPT || self.bytes > THUMB_BYTES_KEPT {
            let Some(oldest) = self.made.iter().min_by_key(|(_, (used, _))| *used).map(|(key, _)| key.clone()) else { break };
            if let Some((_, old)) = self.made.remove(&oldest) {
                self.bytes -= size(&old);
            }
        }
    }
}

/// Makes small pictures on blocking workers, so the agent's thread never decodes one.
struct Thumbs {
    turns: tokio::sync::Semaphore,
    cache: Mutex<ThumbCache>,
}

impl Thumbs {
    fn new() -> Self {
        Self { turns: tokio::sync::Semaphore::new(THUMBS_AT_ONCE), cache: Mutex::default() }
    }

    async fn thumb(self: Arc<Self>, root: PathBuf, relative: String, side: u32) -> Result<Option<String>, String> {
        let _turn = self.turns.acquire().await.map_err(|e| e.to_string())?;
        let thumbs = self.clone();
        // A picture its decoder fails on is one that can't be read.
        runtime().spawn_blocking(move || thumbs.make(&root, &relative, side)).await.unwrap_or(Ok(None))
    }

    /// The path is checked here, right before the file is read, and not when the picture was asked for.
    fn make(&self, root: &Path, relative: &str, side: u32) -> Result<Option<String>, String> {
        let path = checked(root, relative)?;
        // A pipe would never end.
        if !std::fs::metadata(&path).is_ok_and(|meta| meta.is_file()) {
            return Ok(None);
        }
        let Ok(mut file) = std::fs::File::open(&path) else { return Ok(None) };
        let Ok(meta) = file.metadata() else { return Ok(None) };
        let key = ThumbKey::of(&path, side, &meta);
        if let Some(thumb) = self.cache.lock().unwrap().get(&key) {
            return Ok(thumb);
        }
        let mut bytes = Vec::new();
        if file.read_to_end(&mut bytes).is_err() {
            return Ok(None);
        }
        let thumb = crate::photo::thumb(&bytes, side);
        // Not kept when the file was written while it was read.
        if file.metadata().is_ok_and(|meta| ThumbKey::of(&path, side, &meta) == key) {
            self.cache.lock().unwrap().insert(key, thumb.clone());
        }
        Ok(thumb)
    }
}

pub fn install<'js>(ctx: &Ctx<'js>, native: &Object<'js>, vault: PathBuf, data: PathBuf, sender: mpsc::Sender<Job>) -> rquickjs::Result<()> {
    let _ = std::fs::create_dir_all(&vault);
    let _ = std::fs::create_dir_all(&data);
    let roots = std::rc::Rc::new((vault, data));

    {
        let roots = roots.clone();
        native.set(
            "vaultRead",
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, base: String, relative: String| -> rquickjs::Result<Option<String>> {
                let root = root(&base, &roots.0, &roots.1).map_err(|e| throw(&ctx, e))?;
                let path = checked(root, &relative).map_err(|e| throw(&ctx, e))?;
                match std::fs::read(&path) {
                    Ok(bytes) => Ok(Some(String::from_utf8_lossy(&bytes).into_owned())),
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
                    Err(error) => Err(throw(&ctx, error)),
                }
            })?,
        )?;
    }
    {
        let roots = roots.clone();
        native.set(
            "vaultWrite",
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, base: String, relative: String, text: String| -> rquickjs::Result<String> {
                let root = root(&base, &roots.0, &roots.1).map_err(|e| throw(&ctx, e))?;
                let path = checked(root, &relative).map_err(|e| throw(&ctx, e))?;
                write_atomic(&path, text.as_bytes()).map_err(|e| throw(&ctx, e))?;
                Ok(stat_json(&path, &relative).map(|s| s.to_string()).unwrap_or_default())
            })?,
        )?;
    }
    // Files that aren't text (a photo you attached), in the vault folder only, as base64: the agent passes them on and never
    // looks inside.
    {
        let roots = roots.clone();
        native.set(
            "vaultReadBase64",
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, relative: String| -> rquickjs::Result<Option<String>> {
                let path = checked(&roots.0, &relative).map_err(|e| throw(&ctx, e))?;
                match std::fs::read(&path) {
                    Ok(bytes) => Ok(Some(STANDARD.encode(bytes))),
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
                    Err(error) => Err(throw(&ctx, error)),
                }
            })?,
        )?;
    }
    {
        let roots = roots.clone();
        native.set(
            "vaultWriteBase64",
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, relative: String, data: String| -> rquickjs::Result<()> {
                let path = checked(&roots.0, &relative).map_err(|e| throw(&ctx, e))?;
                let bytes = STANDARD.decode(data).map_err(|e| throw(&ctx, e))?;
                write_atomic(&path, &bytes).map_err(|e| throw(&ctx, e))
            })?,
        )?;
    }
    {
        let roots = roots.clone();
        let thumbs = Arc::new(Thumbs::new());
        native.set(
            "vaultThumb",
            Function::new(ctx.clone(), move |id: u32, relative: String, side: u32| {
                let (sender, thumbs, root) = (sender.clone(), thumbs.clone(), roots.0.clone());
                runtime().spawn(async move {
                    let result = thumbs.thumb(root, relative, side).await;
                    let _ = sender.send(Box::new(move |ctx| match result {
                        Ok(thumb) => call_js(&ctx, "__piHost", "hostResult", (id, true, serde_json::json!(thumb).to_string())),
                        Err(message) => call_js(&ctx, "__piHost", "hostResult", (id, false, message)),
                    }));
                });
            })?,
        )?;
    }
    {
        let roots = roots.clone();
        native.set(
            "vaultStat",
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, base: String, relative: String| -> rquickjs::Result<String> {
                let root = root(&base, &roots.0, &roots.1).map_err(|e| throw(&ctx, e))?;
                let path = checked(root, &relative).map_err(|e| throw(&ctx, e))?;
                Ok(stat_json(&path, &relative).map(|s| s.to_string()).unwrap_or_default())
            })?,
        )?;
    }
    {
        let roots = roots.clone();
        native.set(
            "vaultList",
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, base: String, relative: String, recursive: bool| -> rquickjs::Result<String> {
                let root = root(&base, &roots.0, &roots.1).map_err(|e| throw(&ctx, e))?;
                let path = checked(root, &relative).map_err(|e| throw(&ctx, e))?;
                let mut out = Vec::new();
                let prefix = if relative == "." { "" } else { relative.as_str() };
                list(root, &path, prefix, recursive, &mut out);
                Ok(serde_json::Value::Array(out).to_string())
            })?,
        )?;
    }
    {
        let roots = roots.clone();
        native.set(
            "vaultRemove",
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, base: String, relative: String| -> rquickjs::Result<()> {
                let root = root(&base, &roots.0, &roots.1).map_err(|e| throw(&ctx, e))?;
                let path = checked(root, &relative).map_err(|e| throw(&ctx, e))?;
                match std::fs::remove_file(&path) {
                    Ok(()) => Ok(()),
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
                    Err(error) => Err(throw(&ctx, error)),
                }
            })?,
        )?;
    }
    {
        let roots = roots.clone();
        native.set(
            "vaultTrash",
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, relative: String| -> rquickjs::Result<String> {
                let path = checked(&roots.0, &relative).map_err(|e| throw(&ctx, e))?;
                if relative.trim_matches('/').is_empty() {
                    return Err(throw(&ctx, "Refusing to trash the whole vault"));
                }
                if !path.exists() {
                    return Ok("gone".into());
                }
                Ok(trash(&path).into())
            })?,
        )?;
    }
    {
        let roots = roots.clone();
        native.set(
            "vaultLocation",
            Function::new(ctx.clone(), move |base: String| -> String {
                match base.as_str() {
                    "data" => roots.1.display().to_string(),
                    _ => roots.0.display().to_string(),
                }
            })?,
        )?;
    }
    Ok(())
}

/// Moves `path` to the system Trash (the Finder's on the Mac, Recently Deleted in Files on iPhone and iPad):
/// `"trash"` once it is there, `"kept"` when the device has no Trash the app can use and the folder stays put.
#[cfg(any(target_os = "macos", target_os = "ios"))]
fn trash(path: &Path) -> &'static str {
    use objc2_foundation::{NSFileManager, NSString, NSURL};
    let url = NSURL::fileURLWithPath(&NSString::from_str(&path.display().to_string()));
    match NSFileManager::defaultManager().trashItemAtURL_resultingItemURL_error(&url, None) {
        Ok(()) => "trash",
        Err(error) => {
            log::warn!("vault: couldn't move {} to the Trash: {}", path.display(), error.localizedDescription());
            "kept"
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
fn trash(_path: &Path) -> &'static str {
    "kept"
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use std::time::Duration;

    /// An empty folder of the test's own, with a `vault` in it.
    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("divergent-vault-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("vault")).unwrap();
        dir
    }

    /// A PNG of one colour.
    fn picture(width: u32, colour: [u8; 3]) -> Vec<u8> {
        let mut out = std::io::Cursor::new(Vec::new());
        image::RgbImage::from_pixel(width, 40, image::Rgb(colour)).write_to(&mut out, image::ImageFormat::Png).unwrap();
        out.into_inner()
    }

    /// The colour in the middle of a small picture.
    fn colour(thumb: &str) -> [u8; 3] {
        let image = image::load_from_memory(&STANDARD.decode(thumb).unwrap()).unwrap().to_rgb8();
        image.get_pixel(image.width() / 2, image.height() / 2).0
    }

    #[test]
    fn a_path_that_leaves_through_a_link_is_refused() {
        let dir = folder("links");
        let vault = dir.join("vault");
        std::fs::create_dir_all(dir.join("outside")).unwrap();
        std::fs::write(dir.join("outside/secret.png"), picture(40, [255, 0, 0])).unwrap();
        symlink(dir.join("outside"), vault.join("folder")).unwrap();
        symlink(dir.join("outside/secret.png"), vault.join("file.png")).unwrap();
        for path in ["folder/secret.png", "file.png", "folder/new.md", "../outside/secret.png", "/etc/passwd"] {
            assert!(checked(&vault, path).is_err(), "{path}");
            assert!(Thumbs::new().make(&vault, path, 32).is_err(), "{path}");
        }
        assert!(checked(&vault, "notes/new.md").is_ok());
    }

    #[test]
    fn a_picture_kept_is_no_way_past_the_check() {
        let dir = folder("swapped");
        let vault = dir.join("vault");
        std::fs::create_dir_all(vault.join("assets")).unwrap();
        std::fs::write(vault.join("assets/a.png"), picture(40, [255, 0, 0])).unwrap();
        let thumbs = Thumbs::new();
        assert!(thumbs.make(&vault, "assets/a.png", 32).unwrap().is_some());
        // The same file, now outside.
        std::fs::rename(vault.join("assets"), dir.join("moved")).unwrap();
        symlink(dir.join("moved"), vault.join("assets")).unwrap();
        assert!(thumbs.make(&vault, "assets/a.png", 32).is_err());
    }

    /// Why the root is resolved every time: a link to the vault that points elsewhere now is another vault, and the one
    /// before is outside it.
    #[test]
    fn a_vault_that_was_replaced_is_checked_against_where_it_is_now() {
        let dir = folder("replaced");
        std::fs::create_dir_all(dir.join("next")).unwrap();
        std::fs::write(dir.join("vault/old.md"), "old").unwrap();
        std::fs::write(dir.join("next/new.md"), "new").unwrap();
        symlink(dir.join("vault/old.md"), dir.join("next/link.md")).unwrap();
        let root = dir.join("root");
        symlink(dir.join("vault"), &root).unwrap();
        assert!(checked(&root, "old.md").is_ok());
        std::fs::remove_file(&root).unwrap();
        symlink(dir.join("next"), &root).unwrap();
        assert!(checked(&root, "new.md").is_ok());
        assert!(checked(&root, "link.md").is_err());
    }

    #[test]
    fn a_replaced_picture_gives_a_new_small_one() {
        let dir = folder("stale");
        let (vault, file) = (dir.join("vault"), dir.join("vault/a.png"));
        let (mut red, mut blue) = (picture(200, [255, 0, 0]), picture(200, [0, 0, 255]));
        // The same size on disk: what follows a PNG's end is ignored.
        let size = red.len().max(blue.len());
        red.resize(size, 0);
        blue.resize(size, 0);
        std::fs::write(&file, &red).unwrap();
        let modified = std::fs::metadata(&file).unwrap().modified().unwrap();
        let thumbs = Thumbs::new();
        let first = thumbs.make(&vault, "a.png", 32).unwrap().unwrap();
        assert!(colour(&first)[0] > 200);
        assert_eq!(thumbs.make(&vault, "a.png", 32).unwrap().unwrap(), first);
        assert_eq!(thumbs.cache.lock().unwrap().made.len(), 1);
        // Another side is another picture.
        assert_ne!(thumbs.make(&vault, "a.png", 16).unwrap().unwrap(), first);
        // As a copy that keeps the date leaves it: the same size and modification time.
        std::fs::write(dir.join("b.png"), &blue).unwrap();
        std::fs::File::options().write(true).open(dir.join("b.png")).unwrap().set_modified(modified).unwrap();
        std::fs::rename(dir.join("b.png"), &file).unwrap();
        assert!(colour(&thumbs.make(&vault, "a.png", 32).unwrap().unwrap())[2] > 200);
        // Written in place.
        std::fs::write(&file, picture(100, [0, 255, 0])).unwrap();
        assert!(colour(&thumbs.make(&vault, "a.png", 32).unwrap().unwrap())[1] > 200);
        std::fs::remove_file(&file).unwrap();
        assert_eq!(thumbs.make(&vault, "a.png", 32).unwrap(), None);
    }

    #[test]
    fn a_corrupt_picture_has_no_small_one_until_it_is_whole() {
        let dir = folder("corrupt");
        let vault = dir.join("vault");
        let whole = picture(200, [255, 0, 0]);
        std::fs::write(vault.join("a.png"), &whole[..whole.len() / 2]).unwrap();
        std::fs::write(vault.join("b.jpg"), "words").unwrap();
        std::fs::write(vault.join("c.jpg"), "").unwrap();
        std::fs::create_dir(vault.join("d.jpg")).unwrap();
        let thumbs = Thumbs::new();
        for path in ["a.png", "b.jpg", "c.jpg", "d.jpg", "none.jpg", "a.png"] {
            assert_eq!(thumbs.make(&vault, path, 32), Ok(None), "{path}");
        }
        std::fs::write(vault.join("a.png"), &whole).unwrap();
        assert!(thumbs.make(&vault, "a.png", 32).unwrap().is_some());
    }

    #[test]
    fn what_is_kept_is_bounded_and_the_oldest_goes_first() {
        let dir = folder("bounded");
        std::fs::write(dir.join("a"), "x").unwrap();
        let meta = std::fs::metadata(dir.join("a")).unwrap();
        let key = |side: u32| ThumbKey::of(Path::new("a"), side, &meta);
        let mut cache = ThumbCache::default();
        for side in 0..THUMBS_KEPT as u32 {
            cache.insert(key(side), Some("x".into()));
        }
        assert!(cache.get(&key(0)).is_some());
        cache.insert(key(9999), None);
        assert_eq!((cache.made.len(), cache.bytes), (THUMBS_KEPT, THUMBS_KEPT - 1));
        assert!(cache.get(&key(0)).is_some() && cache.get(&key(1)).is_none());
        cache.insert(key(10_000), Some("x".repeat(THUMB_BYTES_KEPT)));
        assert!(cache.bytes <= THUMB_BYTES_KEPT && cache.get(&key(10_000)).is_some());
        cache.insert(key(10_001), Some("x".repeat(THUMB_BYTES_KEPT + 1)));
        assert!(cache.get(&key(10_001)).is_none());
    }

    #[test]
    fn many_at_once_wait_their_turn_and_each_gets_its_own() {
        let dir = folder("many");
        let vault = dir.join("vault");
        for n in 0..12u8 {
            std::fs::write(vault.join(format!("{n}.png")), picture(200, [n * 20, 0, 0])).unwrap();
        }
        let thumbs = Arc::new(Thumbs::new());
        runtime().block_on(async {
            let held = thumbs.turns.acquire_many(THUMBS_AT_ONCE as u32).await.unwrap();
            // Each picture twice.
            let asked: Vec<_> = (0..24u8)
                .map(|n| runtime().spawn(thumbs.clone().thumb(vault.clone(), format!("{}.png", n % 12), 32)))
                .collect();
            tokio::time::sleep(Duration::from_millis(50)).await;
            assert!(asked.iter().all(|one| !one.is_finished()));
            drop(held);
            for (n, one) in asked.into_iter().enumerate() {
                let red = colour(&one.await.unwrap().unwrap().unwrap())[0];
                assert!(red.abs_diff((n as u8 % 12) * 20) < 6, "{n}: {red}");
            }
        });
        assert_eq!(thumbs.turns.available_permits(), THUMBS_AT_ONCE);
        assert_eq!(thumbs.cache.lock().unwrap().made.len(), 12);
    }

    #[test]
    fn the_agent_goes_on_while_a_small_picture_is_made() {
        let dir = folder("host");
        std::fs::write(dir.join("vault/a.png"), picture(200, [255, 0, 0])).unwrap();
        std::fs::write(dir.join("vault/b.png"), "words").unwrap();
        std::fs::write(dir.join("c.png"), picture(200, [255, 0, 0])).unwrap();
        symlink(dir.join("c.png"), dir.join("vault/c.png")).unwrap();
        let (sender, said) = mpsc::channel();
        let config = super::super::HostConfig {
            data_dir: dir.join("tenant"),
            vault_dir: dir.join("vault"),
            datasets_dir: dir.join("data"),
            bundle: super::super::Bundle::Source(r#"
                const emit = (value) => __native.emit(JSON.stringify(value));
                globalThis.__piHost = { hostResult: (id, ok, json) => emit([id, ok, ok ? JSON.parse(json) : json]) };
                __native.vaultThumb(1, "a.png", 32);
                __native.vaultThumb(2, "b.png", 32);
                __native.vaultThumb(3, "c.png", 32);
                emit("went on");
            "#.into()),
            boot: serde_json::json!({}),
        };
        let _host = super::super::start(config, move |message| {
            let _ = sender.send(serde_json::from_str::<serde_json::Value>(&message).unwrap());
        });
        let next = || said.recv_timeout(Duration::from_secs(20)).unwrap();
        assert_eq!(next(), "went on");
        let mut answers = [next(), next(), next()];
        answers.sort_by_key(|answer| answer[0].as_u64());
        assert!(answers[0][1] == true && colour(answers[0][2].as_str().unwrap())[0] > 200);
        assert_eq!(answers[1], serde_json::json!([2, true, null]));
        assert_eq!(answers[2], serde_json::json!([3, false, "Path leaves the vault: c.png"]));
    }
}
