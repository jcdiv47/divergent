//! Vault files for the vault layer: read, atomic write (a temporary file in
//! the same folder, flushed, then renamed), list, stat, remove, and moving a
//! top-level folder to the Trash. Every path is relative to the vault folder
//! (`vault`) or the private dataset folder (`data`): no absolute paths, no
//! `..`, and no symbolic links out.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use rquickjs::{Ctx, Function, Object};

use super::sqlite::resolve;
use super::throw;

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

pub fn install<'js>(ctx: &Ctx<'js>, native: &Object<'js>, vault: PathBuf, data: PathBuf) -> rquickjs::Result<()> {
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
        native.set(
            "vaultThumb",
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, relative: String, side: u32| -> rquickjs::Result<Option<String>> {
                let path = checked(&roots.0, &relative).map_err(|e| throw(&ctx, e))?;
                Ok(std::fs::read(&path).ok().and_then(|bytes| crate::photo::thumb(&bytes, side)))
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
