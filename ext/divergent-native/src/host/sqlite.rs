//! SQLite for the agent: bundled SQLite in WAL mode with
//! `synchronous = NORMAL`. Statements run synchronously on the VM thread, as
//! node:sqlite does; the core's facade adds the async contract.
//!
//! Paths resolve inside the tenant's directory (`store/…`), the private
//! dataset folder (`data/…`) or, read-only, the vault's `Import` folder
//! (`import/…`): no absolute paths and no `..`.
//!
//! Values cross as JSON: a blob is `{"$b": base64}`, an integer past 2^53 is
//! `{"$i": "digits"}`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

use base64::Engine;
use rquickjs::{Ctx, Function, Object};
use rusqlite::types::{Value as SqlValue, ValueRef};
use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
use rusqlite::limits::Limit;
use rusqlite::{Connection, OpenFlags};
use serde_json::{Map, Value as Json};

use super::throw;
use super::vault::checked;

/// How long a query a model wrote may run: it holds the agent's thread.
const QUERY_TIME: Duration = Duration::from_secs(3);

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

/// Runs one query a model wrote against one database file (`vault_query`). Opening it read-only isn't enough: SQL can
/// attach other files, change settings and run without end. So an authorizer lets it only read this file's tables and
/// call SQLite's functions, and it stops after `time`, `max_rows` rows or `max_bytes` of JSON.
/// Resolves `{ rows, truncated }`.
fn guarded_query(file: &Path, sql: &str, max_rows: usize, max_bytes: usize, time: Duration) -> Result<Json, String> {
    let connection = Connection::open_with_flags(file, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX).map_err(|e| e.to_string())?;
    connection.busy_timeout(Duration::from_secs(1)).map_err(|e| e.to_string())?;
    connection.execute_batch("PRAGMA query_only = ON; PRAGMA trusted_schema = OFF;").map_err(|e| e.to_string())?;
    // No single value, such as `zeroblob(1e9)`, outgrows memory.
    connection.set_limit(Limit::SQLITE_LIMIT_LENGTH, 4 * 1024 * 1024).map_err(|e| e.to_string())?;
    connection.authorizer(Some(|context: AuthContext<'_>| match context.action {
        AuthAction::Select | AuthAction::Recursive | AuthAction::Read { .. } => Authorization::Allow,
        AuthAction::Function { function_name } if !function_name.eq_ignore_ascii_case("load_extension") => Authorization::Allow,
        _ => Authorization::Deny,
    }));
    let started = Instant::now();
    connection.progress_handler(1000, Some(move || started.elapsed() > time));
    let explain = |e: rusqlite::Error| match e.sqlite_error_code() {
        Some(rusqlite::ErrorCode::OperationInterrupted) => "The query took too long; narrow it".to_owned(),
        Some(rusqlite::ErrorCode::AuthorizationForStatementDenied) => "Only a SELECT over this dataset's own tables is allowed".to_owned(),
        _ => e.to_string(),
    };
    let mut statement = connection.prepare(sql).map_err(explain)?;
    let names: Vec<String> = statement.column_names().iter().map(|s| s.to_string()).collect();
    let mut rows = statement.query([]).map_err(explain)?;
    let mut out = Vec::new();
    let mut bytes = 0;
    let mut truncated = false;
    while let Some(row) = rows.next().map_err(explain)? {
        let mut object = Map::new();
        for (index, name) in names.iter().enumerate() {
            object.insert(name.clone(), from_sql(row.get_ref(index).map_err(explain)?));
        }
        let row = Json::Object(object);
        bytes += row.to_string().len() + 1;
        if out.len() >= max_rows || bytes > max_bytes {
            truncated = true;
            break;
        }
        out.push(row);
    }
    Ok(serde_json::json!({ "rows": out, "truncated": truncated }))
}

pub fn install<'js>(ctx: &Ctx<'js>, native: &Object<'js>, data_dir: PathBuf, datasets_dir: PathBuf, vault_dir: PathBuf) -> rquickjs::Result<()> {
    {
        let datasets_dir = datasets_dir.clone();
        native.set(
            "datasetQuery",
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, path: String, sql: String, max_rows: u32, max_bytes: u32| -> rquickjs::Result<String> {
                let file = checked(&datasets_dir, &path).map_err(|e| throw(&ctx, e))?;
                guarded_query(&file, &sql, max_rows as usize, max_bytes as usize, QUERY_TIME).map(|v| v.to_string()).map_err(|e| throw(&ctx, e))
            })?,
        )?;
    }
    native.set(
        "sqliteOpen",
        Function::new(ctx.clone(), move |ctx: Ctx<'js>, path: String, read_only: rquickjs::prelude::Opt<bool>| -> rquickjs::Result<u32> {
            let dataset = path.starts_with("data/");
            let import = path.starts_with("import/");
            let file = if dataset {
                checked(&datasets_dir, &path["data/".len()..])
            } else if import {
                checked(&vault_dir.join("Import"), &path["import/".len()..])
            } else {
                resolve(&data_dir, &path)
            }
            .map_err(|e| throw(&ctx, e))?;
            // A file you dropped into `Import` is only ever read.
            let read_only = import || read_only.0.unwrap_or(false);
            if let Some(parent) = file.parent().filter(|_| !read_only) {
                std::fs::create_dir_all(parent).map_err(|e| throw(&ctx, e))?;
            }
            let flags = if read_only {
                OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX
            } else {
                OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE | OpenFlags::SQLITE_OPEN_NO_MUTEX
            };
            let connection = Connection::open_with_flags(&file, flags).map_err(|e| throw(&ctx, e))?;
            if import {
                // Its schema is somebody else's: views and triggers in it get no say.
                connection.execute_batch("PRAGMA query_only = ON; PRAGMA trusted_schema = OFF;").map_err(|e| throw(&ctx, e))?;
            } else if dataset && !read_only {
                // A dataset stays one ordinary file: no write-ahead log beside it.
                connection
                    .execute_batch("PRAGMA journal_mode = DELETE; PRAGMA synchronous = FULL;")
                    .map_err(|e| throw(&ctx, e))?;
            } else if !read_only {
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
    use super::{guarded_query, resolve};
    use std::path::Path;
    use std::time::{Duration, Instant};

    fn dataset(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("divergent-query-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("spending.sqlite");
        rusqlite::Connection::open(&file)
            .unwrap()
            .execute_batch("CREATE TABLE expenses (id TEXT PRIMARY KEY, amount REAL); INSERT INTO expenses VALUES ('a', 80), ('b', 20.5), ('c', 1);")
            .unwrap();
        file
    }

    #[test]
    fn a_dataset_query_reads_and_stops_at_its_caps() {
        let file = dataset("reads");
        let run = |sql: &str, rows, bytes| guarded_query(&file, sql, rows, bytes, Duration::from_secs(3));
        assert_eq!(run("SELECT round(sum(amount), 1) AS total FROM expenses", 10, 1000).unwrap().to_string(), r#"{"rows":[{"total":101.5}],"truncated":false}"#);
        assert!(run("WITH t AS (SELECT amount, row_number() OVER (ORDER BY amount) n FROM expenses) SELECT * FROM t WHERE n = 1", 10, 1000).is_ok());
        let capped = run("SELECT id FROM expenses ORDER BY id", 2, 1000).unwrap();
        assert_eq!((capped["rows"].as_array().unwrap().len(), capped["truncated"].as_bool()), (2, Some(true)));
        let exact = run("SELECT id FROM expenses ORDER BY id", 3, 1000).unwrap();
        assert_eq!(exact["truncated"], false);
        assert_eq!(run("SELECT id FROM expenses", 10, 5).unwrap()["truncated"], true);
    }

    #[test]
    fn a_dataset_query_cannot_write_reach_other_files_or_run_forever() {
        let file = dataset("guards");
        let other = file.with_file_name("other.sqlite");
        rusqlite::Connection::open(&other).unwrap().execute_batch("CREATE TABLE secret (x); INSERT INTO secret VALUES (1);").unwrap();
        let before = std::fs::read(&file).unwrap();
        for sql in [
            "DELETE FROM expenses".to_owned(),
            "INSERT INTO expenses VALUES ('d', 1)".to_owned(),
            "DROP TABLE expenses".to_owned(),
            "CREATE TEMP TABLE t (x)".to_owned(),
            format!("ATTACH DATABASE '{}' AS other", other.display()),
            format!("VACUUM INTO '{}'", file.with_file_name("copy.sqlite").display()),
            "PRAGMA query_only = OFF".to_owned(),
            "SELECT * FROM pragma_database_list".to_owned(),
            "SELECT load_extension('x')".to_owned(),
            "SELECT zeroblob(1000000000)".to_owned(),
        ] {
            assert!(guarded_query(&file, &sql, 10, 1000, Duration::from_secs(3)).is_err(), "{sql}");
        }
        // Only the first statement could run, and a second one is never reached.
        let _ = guarded_query(&file, "SELECT 1; DELETE FROM expenses", 10, 1000, Duration::from_secs(3));
        assert_eq!(std::fs::read(&file).unwrap(), before);
        assert!(!file.with_file_name("copy.sqlite").exists());
        let started = Instant::now();
        let endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n";
        assert_eq!(guarded_query(&file, endless, 10, 1000, Duration::from_millis(200)).unwrap_err(), "The query took too long; narrow it");
        assert!(started.elapsed() < Duration::from_secs(5));
    }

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
