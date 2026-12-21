//! SQLite for the agent: bundled SQLite in WAL mode with
//! `synchronous = NORMAL`. Statements run synchronously on the VM thread, as
//! node:sqlite does; the core's facade adds the async contract.
//!
//! Paths resolve inside the tenant's directory (`store/…`) or the private
//! dataset folder (`data/…`): no absolute paths and no `..`.
//!
//! Values cross as JSON: a blob is `{"$b": base64}`, an integer past 2^53 is
//! `{"$i": "digits"}`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};

use base64::Engine;
use rquickjs::{Ctx, Function, Object};
use rusqlite::types::{Value as SqlValue, ValueRef};
use rusqlite::{Connection, OpenFlags};
use serde_json::{Map, Value as Json};

use super::throw;

thread_local! {
    static CONNECTIONS: RefCell<HashMap<u32, Connection>> = RefCell::new(HashMap::new());
    static NEXT: RefCell<u32> = const { RefCell::new(1) };
}

const B64: base64::engine::GeneralPurpose = base64::engine::general_purpose::STANDARD;

pub fn resolve(root: &Path, relative: &str) -> Result<PathBuf, String> {
    let path = Path::new(relative);
    if relative.is_empty() || path.is_absolute() {
        return Err(format!("Path must be relative: {relative}"));
    }
    for component in path.components() {
        match component {
            Component::Normal(_) => {}
            Component::CurDir => {}
            _ => return Err(format!("Path leaves its folder: {relative}")),
        }
    }
    Ok(root.join(path))
}

fn to_sql(value: &Json) -> Result<SqlValue, String> {
    Ok(match value {
        Json::Null => SqlValue::Null,
        Json::Bool(b) => SqlValue::Integer(*b as i64),
        Json::Number(n) => {
            if let Some(i) = n.as_i64() {
                SqlValue::Integer(i)
            } else {
                SqlValue::Real(n.as_f64().unwrap_or(0.0))
            }
        }
        Json::String(s) => SqlValue::Text(s.clone()),
        Json::Object(map) => {
            if let Some(Json::String(b)) = map.get("$b") {
                SqlValue::Blob(B64.decode(b).map_err(|e| e.to_string())?)
            } else if let Some(Json::String(i)) = map.get("$i") {
                SqlValue::Integer(i.parse().map_err(|_| format!("Invalid integer {i}"))?)
            } else {
                return Err("Unsupported SQLite parameter".into());
            }
        }
        Json::Array(_) => return Err("Unsupported SQLite parameter".into()),
    })
}

fn from_sql(value: ValueRef<'_>) -> Json {
    match value {
        ValueRef::Null => Json::Null,
        ValueRef::Integer(i) => {
            if i.unsigned_abs() <= (1u64 << 53) {
                Json::from(i)
            } else {
                serde_json::json!({ "$i": i.to_string() })
            }
        }
        ValueRef::Real(f) => Json::from(f),
        ValueRef::Text(t) => Json::String(String::from_utf8_lossy(t).into_owned()),
        ValueRef::Blob(b) => serde_json::json!({ "$b": B64.encode(b) }),
    }
}

fn params(json: &str) -> Result<Vec<SqlValue>, String> {
    if json.is_empty() {
        return Ok(Vec::new());
    }
    let values: Vec<Json> = serde_json::from_str(json).map_err(|e| e.to_string())?;
    values.iter().map(to_sql).collect()
}

fn with<R>(handle: u32, f: impl FnOnce(&Connection) -> Result<R, String>) -> Result<R, String> {
    CONNECTIONS.with(|connections| {
        let connections = connections.borrow();
        let connection = connections.get(&handle).ok_or("SQLite database is closed")?;
        f(connection)
    })
}

fn query(connection: &Connection, sql: &str, args: &[SqlValue], limit: Option<usize>) -> Result<Vec<Json>, String> {
    let mut statement = connection.prepare_cached(sql).map_err(|e| e.to_string())?;
    let names: Vec<String> = statement.column_names().iter().map(|s| s.to_string()).collect();
    let mut rows = statement.query(rusqlite::params_from_iter(args.iter())).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().map_err(|e| e.to_string())? {
        let mut object = Map::new();
        for (index, name) in names.iter().enumerate() {
            object.insert(name.clone(), from_sql(row.get_ref(index).map_err(|e| e.to_string())?));
        }
        out.push(Json::Object(object));
        if limit.is_some_and(|limit| out.len() >= limit) {
            break;
        }
    }
    Ok(out)
}

pub fn install<'js>(ctx: &Ctx<'js>, native: &Object<'js>, data_dir: PathBuf, datasets_dir: PathBuf) -> rquickjs::Result<()> {
    native.set(
        "sqliteOpen",
        Function::new(ctx.clone(), move |ctx: Ctx<'js>, path: String, read_only: rquickjs::prelude::Opt<bool>| -> rquickjs::Result<u32> {
            let (root, relative) = match path.strip_prefix("data/") {
                Some(rest) => (&datasets_dir, rest),
                None => (&data_dir, path.as_str()),
            };
            let file = resolve(root, relative).map_err(|e| throw(&ctx, e))?;
            if let Some(parent) = file.parent() {
                std::fs::create_dir_all(parent).map_err(|e| throw(&ctx, e))?;
            }
            let read_only = read_only.0.unwrap_or(false);
            let flags = if read_only {
                OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX
            } else {
                OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE | OpenFlags::SQLITE_OPEN_NO_MUTEX
            };
            let connection = Connection::open_with_flags(&file, flags).map_err(|e| throw(&ctx, e))?;
            if !read_only {
                connection
                    .execute_batch("PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL; PRAGMA foreign_keys = ON;")
                    .map_err(|e| throw(&ctx, e))?;
            }
            connection.set_prepared_statement_cache_capacity(256);
            let handle = NEXT.with(|next| {
                let mut next = next.borrow_mut();
                let handle = *next;
                *next += 1;
                handle
            });
            CONNECTIONS.with(|connections| connections.borrow_mut().insert(handle, connection));
            Ok(handle)
        })?,
    )?;
    native.set(
        "sqliteExec",
        Function::new(ctx.clone(), |ctx: Ctx<'js>, handle: u32, sql: String| -> rquickjs::Result<()> {
            with(handle, |c| c.execute_batch(&sql).map_err(|e| e.to_string())).map_err(|e| throw(&ctx, e))
        })?,
    )?;
    native.set(
        "sqliteRun",
        Function::new(ctx.clone(), |ctx: Ctx<'js>, handle: u32, sql: String, args: String| -> rquickjs::Result<f64> {
            with(handle, |c| {
                let args = params(&args)?;
                let mut statement = c.prepare_cached(&sql).map_err(|e| e.to_string())?;
                let changed = statement.execute(rusqlite::params_from_iter(args.iter())).map_err(|e| e.to_string())?;
                Ok(changed as f64)
            })
            .map_err(|e| throw(&ctx, e))
        })?,
    )?;
    native.set(
        "sqliteAll",
        Function::new(ctx.clone(), |ctx: Ctx<'js>, handle: u32, sql: String, args: String| -> rquickjs::Result<String> {
            with(handle, |c| {
                let args = params(&args)?;
                Ok(Json::Array(query(c, &sql, &args, None)?).to_string())
            })
            .map_err(|e| throw(&ctx, e))
        })?,
    )?;
    native.set(
        "sqliteGet",
        Function::new(ctx.clone(), |ctx: Ctx<'js>, handle: u32, sql: String, args: String| -> rquickjs::Result<String> {
            with(handle, |c| {
                let args = params(&args)?;
                let mut rows = query(c, &sql, &args, Some(1))?;
                Ok(rows.pop().map(|row| row.to_string()).unwrap_or_default())
            })
            .map_err(|e| throw(&ctx, e))
        })?,
    )?;
    native.set(
        "sqliteClose",
        Function::new(ctx.clone(), |handle: u32| {
            CONNECTIONS.with(|connections| connections.borrow_mut().remove(&handle));
        })?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::resolve;
    use std::path::Path;

    #[test]
    fn paths_stay_inside_their_folder() {
        let root = Path::new("/tmp/root");
        assert!(resolve(root, "store/runtime.sqlite").is_ok());
        assert!(resolve(root, "../escape").is_err());
        assert!(resolve(root, "a/../../escape").is_err());
        assert!(resolve(root, "/etc/passwd").is_err());
        assert!(resolve(root, "").is_err());
    }
}
