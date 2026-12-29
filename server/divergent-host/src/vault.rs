//! The bindings for vault files: read, write, list, stat, remove, and taking a top-level folder away. Every path is
//! relative to the vault (`vault`) or the private dataset folder (`data`). Where and how the files are kept is up to the
//! space's [`Files`].

use std::collections::HashMap;
use std::sync::{Arc, Mutex, mpsc};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use rquickjs::{Ctx, Function, Object};

use super::files::{Files, Root, Version};
use super::{Job, call_js, runtime, throw};

/// How many small pictures are made at once: a large photo takes a lot of memory while it is decoded.
const THUMBS_AT_ONCE: usize = 2;
/// The most small pictures kept, and the most bytes of them.
const THUMBS_KEPT: usize = 512;
const THUMB_BYTES_KEPT: usize = 4 << 20;

/// The file a small picture was made from, and the version of it.
#[derive(Clone, PartialEq, Eq, Hash)]
struct ThumbKey {
    path: String,
    side: u32,
    version: Version,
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

    async fn thumb(self: Arc<Self>, files: Arc<dyn Files>, path: String, side: u32) -> Result<Option<String>, String> {
        let _turn = self.turns.acquire().await.map_err(|e| e.to_string())?;
        let thumbs = self.clone();
        // A picture its decoder fails on is one that can't be read.
        runtime().spawn_blocking(move || thumbs.make(&*files, &path, side)).await.unwrap_or(Ok(None))
    }

    /// The path is checked here, right before the file is read, and not when the picture was asked for.
    fn make(&self, files: &dyn Files, path: &str, side: u32) -> Result<Option<String>, String> {
        let Some(version) = files.version(path)? else { return Ok(None) };
        let key = ThumbKey { path: path.to_owned(), side, version };
        if let Some(thumb) = self.cache.lock().unwrap().get(&key) {
            return Ok(thumb);
        }
        let Ok(Some(bytes)) = files.read(Root::Vault, path) else { return Ok(None) };
        let thumb = crate::photo::thumb(&bytes, side);
        // Not kept when the file was written while it was read.
        if files.version(path)?.is_some_and(|version| version == key.version) {
            self.cache.lock().unwrap().insert(key, thumb.clone());
        }
        Ok(thumb)
    }
}

pub fn install<'js>(ctx: &Ctx<'js>, native: &Object<'js>, files: Arc<dyn Files>, sender: mpsc::Sender<Job>) -> rquickjs::Result<()> {
    {
        let files = files.clone();
        native.set(
            "vaultRead",
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, base: String, path: String| -> rquickjs::Result<Option<String>> {
                let bytes = Root::named(&base).and_then(|root| files.read(root, &path)).map_err(|e| throw(&ctx, e))?;
                Ok(bytes.map(|bytes| String::from_utf8_lossy(&bytes).into_owned()))
            })?,
        )?;
    }
    {
        let files = files.clone();
        native.set(
            "vaultWrite",
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, base: String, path: String, text: String| -> rquickjs::Result<String> {
                let stat = Root::named(&base).and_then(|root| {
                    files.write(root, &path, text.as_bytes())?;
                    files.stat(root, &path)
                });
                Ok(stat.map_err(|e| throw(&ctx, e))?.map(|s| s.to_string()).unwrap_or_default())
            })?,
        )?;
    }
    // Files that aren't text (a photo you attached), in the vault folder only, as base64: the agent passes them on and never
    // looks inside.
    {
        let files = files.clone();
        native.set(
            "vaultReadBase64",
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, path: String| -> rquickjs::Result<Option<String>> {
                Ok(files.read(Root::Vault, &path).map_err(|e| throw(&ctx, e))?.map(|bytes| STANDARD.encode(bytes)))
            })?,
        )?;
    }
    {
        let files = files.clone();
        native.set(
            "vaultWriteBase64",
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, path: String, data: String| -> rquickjs::Result<()> {
                let bytes = STANDARD.decode(data).map_err(|e| throw(&ctx, e))?;
                files.write(Root::Vault, &path, &bytes).map_err(|e| throw(&ctx, e))
            })?,
        )?;
    }
    {
        let files = files.clone();
        let thumbs = Arc::new(Thumbs::new());
        native.set(
            "vaultThumb",
            Function::new(ctx.clone(), move |id: u32, path: String, side: u32| {
                let (sender, thumbs, files) = (sender.clone(), thumbs.clone(), files.clone());
                runtime().spawn(async move {
                    let result = thumbs.thumb(files, path, side).await;
                    let _ = sender.send(Box::new(move |ctx| match result {
                        Ok(thumb) => call_js(&ctx, "__piHost", "hostResult", (id, true, serde_json::json!(thumb).to_string())),
                        Err(message) => call_js(&ctx, "__piHost", "hostResult", (id, false, message)),
                    }));
                });
            })?,
        )?;
    }
    {
        let files = files.clone();
        native.set(
            "vaultStat",
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, base: String, path: String| -> rquickjs::Result<String> {
                let stat = Root::named(&base).and_then(|root| files.stat(root, &path)).map_err(|e| throw(&ctx, e))?;
                Ok(stat.map(|s| s.to_string()).unwrap_or_default())
            })?,
        )?;
    }
    {
        let files = files.clone();
        native.set(
            "vaultList",
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, base: String, path: String, recursive: bool| -> rquickjs::Result<String> {
                let entries = Root::named(&base).and_then(|root| files.list(root, &path, recursive)).map_err(|e| throw(&ctx, e))?;
                Ok(serde_json::Value::Array(entries).to_string())
            })?,
        )?;
    }
    {
        let files = files.clone();
        native.set(
            "vaultRemove",
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, base: String, path: String| -> rquickjs::Result<()> {
                Root::named(&base).and_then(|root| files.remove(root, &path)).map_err(|e| throw(&ctx, e))
            })?,
        )?;
    }
    {
        let files = files.clone();
        native.set(
            "vaultTrash",
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, path: String| -> rquickjs::Result<String> {
                if path.split('/').all(|part| part.is_empty() || part == ".") {
                    return Err(throw(&ctx, "Refusing to trash the whole vault"));
                }
                Ok(files.trash(&path).map_err(|e| throw(&ctx, e))?.into())
            })?,
        )?;
    }
    native.set(
        "vaultLocation",
        Function::new(ctx.clone(), move |base: String| files.location(Root::named(&base).unwrap_or(Root::Vault)))?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::files::{PlainFiles, checked};
    use super::*;
    use std::os::unix::fs::symlink;
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    /// An empty folder of the test's own, with a `vault` in it.
    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("divergent-vault-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("vault")).unwrap();
        dir
    }

    fn plain(vault: &Path) -> PlainFiles {
        PlainFiles::new(vault.with_file_name("tenant"), vault.to_path_buf(), vault.with_file_name("data"))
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
            assert!(Thumbs::new().make(&plain(&vault), path, 32).is_err(), "{path}");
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
        assert!(thumbs.make(&plain(&vault), "assets/a.png", 32).unwrap().is_some());
        // The same file, now outside.
        std::fs::rename(vault.join("assets"), dir.join("moved")).unwrap();
        symlink(dir.join("moved"), vault.join("assets")).unwrap();
        assert!(thumbs.make(&plain(&vault), "assets/a.png", 32).is_err());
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
        let first = thumbs.make(&plain(&vault), "a.png", 32).unwrap().unwrap();
        assert!(colour(&first)[0] > 200);
        assert_eq!(thumbs.make(&plain(&vault), "a.png", 32).unwrap().unwrap(), first);
        assert_eq!(thumbs.cache.lock().unwrap().made.len(), 1);
        // Another side is another picture.
        assert_ne!(thumbs.make(&plain(&vault), "a.png", 16).unwrap().unwrap(), first);
        // As a copy that keeps the date leaves it: the same size and modification time.
        std::fs::write(dir.join("b.png"), &blue).unwrap();
        std::fs::File::options().write(true).open(dir.join("b.png")).unwrap().set_modified(modified).unwrap();
        std::fs::rename(dir.join("b.png"), &file).unwrap();
        assert!(colour(&thumbs.make(&plain(&vault), "a.png", 32).unwrap().unwrap())[2] > 200);
        // Written in place.
        std::fs::write(&file, picture(100, [0, 255, 0])).unwrap();
        assert!(colour(&thumbs.make(&plain(&vault), "a.png", 32).unwrap().unwrap())[1] > 200);
        std::fs::remove_file(&file).unwrap();
        assert_eq!(thumbs.make(&plain(&vault), "a.png", 32).unwrap(), None);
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
            assert_eq!(thumbs.make(&plain(&vault), path, 32), Ok(None), "{path}");
        }
        std::fs::write(vault.join("a.png"), &whole).unwrap();
        assert!(thumbs.make(&plain(&vault), "a.png", 32).unwrap().is_some());
    }

    #[test]
    fn what_is_kept_is_bounded_and_the_oldest_goes_first() {
        let key = |side: u32| ThumbKey { path: "a".into(), side, version: Version::new() };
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
        let files: Arc<dyn Files> = Arc::new(plain(&vault));
        runtime().block_on(async {
            let held = thumbs.turns.acquire_many(THUMBS_AT_ONCE as u32).await.unwrap();
            // Each picture twice.
            let asked: Vec<_> = (0..24u8)
                .map(|n| runtime().spawn(thumbs.clone().thumb(files.clone(), format!("{}.png", n % 12), 32)))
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
            files: Arc::new(plain(&dir.join("vault"))),
            bundle: super::super::Bundle::Source(r#"
                const emit = (value) => __native.emit(JSON.stringify(value));
                globalThis.__piHost = { hostResult: (id, ok, json) => emit([id, ok, ok ? JSON.parse(json) : json]) };
                __native.vaultThumb(1, "a.png", 32);
                __native.vaultThumb(2, "b.png", 32);
                __native.vaultThumb(3, "c.png", 32);
                emit("went on");
            "#.into()),
            boot: serde_json::json!({}),
            mac_tools: false,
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
