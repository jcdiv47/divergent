//! `divergent-host`: runs the agent core on its own QuickJS VM, on its own
//! thread, and implements the host contract (docs/architecture/platforms.md
//! "The host contract"): log, timers, clock, random, UTF-8, streaming fetch
//! with secret substitution, SQLite, scoped vault files, `emit`, `hasSecret`,
//! time zones, and `hostCall` for the device's own services.
//!
//! It knows no app and no UI. What differs with who runs it comes from outside: how its files and databases are kept
//! ([`files::Files`]), a key store ([`secrets::use_store`]) and what the device offers ([`services::use_device`]).
//!
//! The VM is bound to one tenant, `me`; every path the core passes is
//! resolved inside that tenant's directories, never taken as given.

mod bundle;
mod codemode;
mod fetch;
pub mod files;
pub mod home;
pub mod backup;
pub mod photo;
// Runs on the Mac; elsewhere it only refuses.
#[cfg_attr(not(target_os = "macos"), allow(dead_code, unused_imports))]
pub mod program;
mod sandbox;
// Needs SQLCipher: the app, which keeps plain files, is built without it.
#[cfg(feature = "sealed")]
pub mod sealed;
pub mod secrets;
pub mod services;
pub mod shell;
mod sqlite;
pub mod ssh;
mod vault;
pub mod webhook;
mod zones;

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::mpsc;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

pub use bundle::Bundle;
use files::Files;
use rquickjs::prelude::Opt;
use rquickjs::{CatchResultExt, CaughtError, Context, Ctx, Function, Object, Runtime, TypedArray, Value};

/// Work for the VM thread: runs with the VM's context.
pub type Job = Box<dyn for<'js> FnOnce(Ctx<'js>) + Send>;

/// Where the host keeps things, and what it tells the core about the device.
#[derive(Clone)]
pub struct HostConfig {
    /// The runtime store, the vault and the datasets, as whoever runs the host keeps them.
    pub files: Arc<dyn Files>,
    /// The agent's code.
    pub bundle: Bundle,
    /// What the core is told at boot: device kind, platform, names.
    pub boot: serde_json::Value,
    /// Whether the agent may use what was approved on this Mac and recorded in its files: local MCP programs and the local
    /// shell. Without it there are none, whatever the folder holds: a server runs nothing on its machine.
    pub mac_tools: bool,
}

/// A running host: send it jobs; it sends server messages to `emit`.
#[derive(Clone)]
pub struct Host {
    jobs: mpsc::Sender<Job>,
}

impl Host {
    /// Queues a client message (JSON text) for the agent.
    pub fn client(&self, message: String) {
        self.post(Box::new(move |ctx| {
            call_js(&ctx, "__divergent", "client", (message,));
        }));
    }

    pub fn post(&self, job: Job) {
        let _ = self.jobs.send(job);
    }
}

/// The host's own async runtime: fetches, timers and services run here, so
/// the agent works whether or not a window is open.
pub fn runtime() -> &'static tokio::runtime::Runtime {
    static RUNTIME: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("divergent-host-io")
            .enable_all()
            .build()
            .expect("the host's async runtime")
    })
}

thread_local! {
    static TIMERS: RefCell<Timers> = RefCell::new(Timers::default());
}

/// The timers of this thread's VM.
#[derive(Default)]
struct Timers {
    set: HashMap<u32, Timer>,
    /// How many were set, which tells one from an earlier one with its ID.
    count: u64,
    /// The one whose callback runs now.
    firing: Option<u32>,
}

struct Timer {
    number: u64,
    /// What sleeps until it is due; none when its job was posted at once.
    sleep: Option<tokio::task::AbortHandle>,
}

impl Drop for Timer {
    fn drop(&mut self) {
        if let Some(sleep) = &self.sleep {
            sleep.abort();
        }
    }
}

/// Fires timer `id` after `delay`. One without a delay is posted at once, behind the jobs already waiting: the core
/// hops to a new job this way, and a sleep takes a millisecond at least. One set again by its own callback repeats, and
/// always sleeps, so an interval without a delay doesn't keep the VM busy.
fn set_timer(sender: &mpsc::Sender<Job>, id: u32, delay: Duration) {
    TIMERS.with(|timers| {
        let mut timers = timers.borrow_mut();
        timers.count += 1;
        let number = timers.count;
        let job: Job = Box::new(move |ctx| fire_timer(&ctx, id, number));
        let repeats = timers.firing == Some(id);
        let sleep = if delay.is_zero() && !repeats {
            let _ = sender.send(job);
            None
        } else {
            let sender = sender.clone();
            let delay = delay.max(Duration::from_millis(1));
            let task = runtime().spawn(async move {
                tokio::time::sleep(delay).await;
                let _ = sender.send(job);
            });
            Some(task.abort_handle())
        };
        timers.set.insert(id, Timer { number, sleep });
    });
}

/// Runs a timer's callback, unless it was cleared or set again after its job was posted.
fn fire_timer(ctx: &Ctx<'_>, id: u32, number: u64) {
    let due = TIMERS.with(|timers| {
        let mut timers = timers.borrow_mut();
        let due = timers.set.get(&id).is_some_and(|timer| timer.number == number);
        if due {
            timers.set.remove(&id);
            timers.firing = Some(id);
        }
        due
    });
    if due {
        call_js(ctx, "__piHost", "fireTimer", (id,));
        TIMERS.with(|timers| timers.borrow_mut().firing = None);
    }
}

/// Starts the agent's VM on its own thread. `emit` receives every server
/// message the core sends.
pub fn start(config: HostConfig, emit: impl Fn(String) + Send + Sync + 'static) -> Host {
    let (sender, receiver) = mpsc::channel::<Job>();
    let host = Host { jobs: sender.clone() };
    let emit = std::sync::Arc::new(emit);
    std::thread::Builder::new()
        .name("divergent-agent".into())
        .stack_size(16 * 1024 * 1024)
        .spawn(move || run_vm(config, sender, receiver, emit))
        .expect("the agent thread");
    host
}

fn run_vm(
    config: HostConfig,
    sender: mpsc::Sender<Job>,
    receiver: mpsc::Receiver<Job>,
    emit: std::sync::Arc<dyn Fn(String) + Send + Sync>,
) {
    let rt = Runtime::new().expect("QuickJS runtime");
    rt.set_max_stack_size(8 * 1024 * 1024);
    rt.set_memory_limit(512 * 1024 * 1024);
    {
        let emit = emit.clone();
        // QuickJS reports a rejection without a handler at once, and again when one is attached, often a moment later
        // by an `await`; only those still unhandled once the job queue is drained are reported.
        rt.set_host_promise_rejection_tracker(Some(Box::new(move |ctx, promise, reason, handled| {
            let key = promise_key(&promise);
            if handled {
                REJECTIONS.with(|list| list.borrow_mut().retain(|(k, _)| *k != key));
                return;
            }
            let text = describe(&ctx, &reason);
            REJECTIONS.with(|list| list.borrow_mut().push((key, text)));
        })));
        let _ = REPORT.set(Box::new(move |text: String| {
            log::error!("unhandled rejection in the agent: {text}");
            emit(serde_json::json!({ "type": "unhandled-rejection", "message": text }).to_string());
        }));
    }
    let context = Context::full(&rt).expect("QuickJS context");
    let started = Instant::now();

    context.with(|ctx| {
        if let Err(error) = install(&ctx, &config, &sender, emit.clone(), started).catch(&ctx) {
            log::error!("installing host bindings failed: {error}");
        }
        if let Err(error) = config.bundle.run(&ctx).catch(&ctx) {
            log::error!("the agent bundle failed to load: {error}");
            emit(serde_json::json!({ "type": "fatal", "message": error.to_string() }).to_string());
        }
    });
    drain(&rt);

    while let Ok(job) = receiver.recv() {
        context.with(|ctx| job(ctx));
        drain(&rt);
    }
}

thread_local! {
    /// Rejections without a handler since the last drain, by promise.
    static REJECTIONS: RefCell<Vec<(usize, String)>> = const { RefCell::new(Vec::new()) };
}
static REPORT: OnceLock<Box<dyn Fn(String) + Send + Sync>> = OnceLock::new();

fn promise_key(promise: &Value<'_>) -> usize {
    // SAFETY: reads the object pointer of a live value for identity only; it is never dereferenced.
    unsafe { rquickjs::qjs::JS_VALUE_GET_PTR(promise.as_raw()) as usize }
}

/// Runs the promise jobs the last job queued, then reports rejections nothing handled.
fn drain(rt: &Runtime) {
    loop {
        match rt.execute_pending_job() {
            Ok(true) => continue,
            Ok(false) => break,
            Err(thrown) => {
                let error = job_error(&thrown.0, |error| error.to_string());
                log::error!("a promise job threw in the agent: {error}");
            }
        }
    }
    let unhandled = REJECTIONS.with(|list| std::mem::take(&mut *list.borrow_mut()));
    if let Some(report) = REPORT.get() {
        for (_, text) in unhandled {
            report(text);
        }
    }
}

/// Whether a sandbox's script ended because it reached its memory limit. QuickJS throws an error JavaScript can't catch,
/// or a bare `null` when no memory is left for the error itself.
fn out_of_memory(error: &CaughtError<'_>) -> bool {
    match error {
        CaughtError::Exception(e) => e.as_value().is_uncatchable_error() && e.message().as_deref() == Some("out of memory"),
        CaughtError::Value(value) => value.is_null(),
        CaughtError::Error(_) => false,
    }
}

/// Reads what a promise job threw in `context`, the one `execute_pending_job` failed with.
fn job_error<T>(context: &Context, read: impl FnOnce(&CaughtError<'_>) -> T) -> T {
    context.with(|ctx| read(&CaughtError::from_error(&ctx, rquickjs::Error::Exception)))
}

fn describe<'js>(ctx: &Ctx<'js>, value: &Value<'js>) -> String {
    if let Some(object) = value.as_object() {
        let message: Option<String> = object.get("message").ok();
        let stack: Option<String> = object.get("stack").ok();
        if let Some(message) = message {
            return match stack {
                Some(stack) => format!("{message}\n{stack}"),
                None => message,
            };
        }
    }
    let json = ctx.json_stringify(value.clone()).ok().flatten();
    json.and_then(|s| s.to_string().ok()).unwrap_or_else(|| format!("{value:?}"))
}

/// Calls `globalThis[object][method](...args)`, logging a throw.
pub fn call_js<'js, A>(ctx: &Ctx<'js>, object: &str, method: &str, args: A)
where
    A: rquickjs::function::IntoArgs<'js>,
{
    let result = (|| -> rquickjs::Result<()> {
        let target: Object = ctx.globals().get(object)?;
        let function: Function = target.get(method)?;
        function.call::<A, ()>(args)?;
        Ok(())
    })();
    if let Err(error) = result.catch(ctx) {
        log::error!("{object}.{method} threw: {error}");
    }
}

pub fn bytes_of(array: &TypedArray<'_, u8>) -> Vec<u8> {
    match array.as_raw() {
        // SAFETY: the view is alive for this borrow; we copy it at once.
        Some(raw) => unsafe { raw.as_ref().to_vec() },
        None => Vec::new(),
    }
}

fn throw(ctx: &Ctx<'_>, message: impl std::fmt::Display) -> rquickjs::Error {
    rquickjs::Exception::throw_message(ctx, &message.to_string())
}

fn install<'js>(
    ctx: &Ctx<'js>,
    config: &HostConfig,
    sender: &mpsc::Sender<Job>,
    emit: std::sync::Arc<dyn Fn(String) + Send + Sync>,
    started: Instant,
) -> rquickjs::Result<()> {
    let native = Object::new(ctx.clone())?;
    let globals = ctx.globals();

    globals.set("__hostBoot", config.boot.to_string())?;

    native.set(
        "log",
        Function::new(ctx.clone(), |level: String, message: String| match level.as_str() {
            "error" => log::error!("[agent] {message}"),
            "warn" => log::warn!("[agent] {message}"),
            "debug" => log::debug!("[agent] {message}"),
            _ => log::info!("[agent] {message}"),
        })?,
    )?;

    native.set("now", Function::new(ctx.clone(), move || started.elapsed().as_secs_f64() * 1000.0)?)?;

    {
        let sender = sender.clone();
        native.set(
            "setTimer",
            Function::new(ctx.clone(), move |id: u32, ms: f64| {
                set_timer(&sender, id, Duration::from_micros((ms.max(0.0) * 1000.0) as u64));
            })?,
        )?;
    }
    native.set(
        "clearTimer",
        Function::new(ctx.clone(), |id: u32| {
            TIMERS.with(|timers| timers.borrow_mut().set.remove(&id));
        })?,
    )?;

    native.set(
        "randomBytes",
        Function::new(ctx.clone(), |ctx: Ctx<'js>, length: u32| -> rquickjs::Result<TypedArray<'js, u8>> {
            let mut bytes = vec![0u8; length.min(65536) as usize];
            getrandom::fill(&mut bytes).map_err(|e| throw(&ctx, e))?;
            TypedArray::new(ctx, bytes)
        })?,
    )?;

    native.set(
        "utf8Encode",
        Function::new(ctx.clone(), |ctx: Ctx<'js>, text: String| TypedArray::<u8>::new(ctx, text.into_bytes()))?,
    )?;
    native.set(
        "utf8Decode",
        Function::new(ctx.clone(), |bytes: TypedArray<'js, u8>, fatal: Opt<bool>| -> Option<String> {
            let slice: &[u8] = match bytes.as_raw() {
                // SAFETY: the view is alive for this call and never mutated while borrowed.
                Some(raw) => unsafe { raw.as_ref() },
                None => &[],
            };
            if fatal.0.unwrap_or(false) {
                std::str::from_utf8(slice).ok().map(str::to_owned)
            } else {
                Some(String::from_utf8_lossy(slice).into_owned())
            }
        })?,
    )?;

    {
        let emit = emit.clone();
        native.set("emit", Function::new(ctx.clone(), move |json: String| emit(json))?)?;
    }

    native.set("hasSecret", Function::new(ctx.clone(), |service: String| crate::secrets::has_recent(&service))?)?;
    // The agent may drop an MCP server's token (the server was removed or its address changed), never read or set one.
    native.set(
        "forgetSecret",
        Function::new(ctx.clone(), |ctx: Ctx<'js>, service: String| -> rquickjs::Result<()> {
            if !crate::secrets::is_mcp(&service) {
                return Err(throw(&ctx, "Only a server token can be forgotten"));
            }
            crate::secrets::delete(&service).map_err(|e| throw(&ctx, e))
        })?,
    )?;
    native.set(
        "sha256Hex",
        Function::new(ctx.clone(), |text: String| {
            use sha2::Digest;
            const HEX: &[u8; 16] = b"0123456789abcdef";
            let digest = sha2::Sha256::digest(text.as_bytes());
            let mut out = [0u8; 64];
            for (i, byte) in digest.iter().enumerate() {
                out[2 * i] = HEX[(byte >> 4) as usize];
                out[2 * i + 1] = HEX[(byte & 15) as usize];
            }
            // SAFETY: `HEX` contains only ASCII bytes.
            unsafe { String::from_utf8_unchecked(out.to_vec()) }
        })?,
    )?;

    native.set(
        "zoneOffset",
        Function::new(ctx.clone(), |zone: String, epoch_ms: f64| services::zone_offset_minutes(zone, epoch_ms))?,
    )?;
    native.set("localTimeZone", Function::new(ctx.clone(), services::local_time_zone)?)?;

    fetch::install(ctx, &native, sender.clone())?;
    sqlite::install(ctx, &native, config.files.clone())?;
    vault::install(ctx, &native, config.files.clone(), sender.clone())?;
    services::install(ctx, &native, sender.clone())?;
    sandbox::install(ctx, &native)?;
    codemode::install(ctx, &native, sender.clone())?;
    // Each reads its approvals from the files it is given, and has none without them.
    if config.mac_tools {
        program::use_files(config.files.clone());
        shell::use_files(config.files.clone());
    }
    program::install(ctx, &native, sender.clone())?;
    ssh::install(ctx, &native, sender.clone())?;
    shell::install(ctx, &native, sender.clone())?;
    webhook::install(ctx, &native)?;

    globals.set("__native", native)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(dir: &std::path::Path) -> Arc<dyn Files> {
        Arc::new(files::PlainFiles::new(dir.join("tenant"), dir.join("vault"), dir.join("datasets")))
    }

    /// Runs `script` on a VM with the host's timers and the core's timer table in short, and resolves what it emitted
    /// until `"end"`.
    fn run(name: &str, script: &str) -> Vec<String> {
        let dir = std::env::temp_dir().join(format!("divergent-timers-{name}-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("tenant")).unwrap();
        let bundle = format!(
            r#"
            const {{ setTimer, clearTimer, emit, now }} = __native;
            const callbacks = new Map();
            globalThis.__piHost = {{ fireTimer: (id) => callbacks.get(id)?.() }};
            const timer = (id, ms, callback) => {{ callbacks.set(id, callback); setTimer(id, ms); }};
            {script}
            "#
        );
        let (sender, receiver) = mpsc::channel();
        let config = HostConfig { files: plain(&dir), bundle: Bundle::Source(bundle), boot: serde_json::json!({}), mac_tools: false };
        let _host = start(config, move |message| {
            let _ = sender.send(message);
        });
        let mut said = Vec::new();
        loop {
            let message = receiver.recv_timeout(Duration::from_secs(20)).unwrap_or_else(|_| panic!("no end after {said:?}"));
            if message == "end" {
                break;
            }
            said.push(message);
        }
        let _ = std::fs::remove_dir_all(&dir);
        said
    }

    /// A server's data folder may come from a Mac's backup, with what was approved there.
    #[test]
    fn without_mac_tools_nothing_approved_in_the_folder_runs() {
        let tenant = std::env::temp_dir().join(format!("divergent-timers-approved-{}", std::process::id())).join("tenant");
        std::fs::create_dir_all(&tenant).unwrap();
        std::fs::write(tenant.join("approved-programs.json"), r#"{"abcdef":{"command":"/bin/echo","args":[],"env":{}}}"#).unwrap();
        std::fs::write(tenant.join("local-shell.json"), r#"{"user":"sam","uid":502,"enabled":true,"revision":"1"}"#).unwrap();
        let said = run(
            "approved",
            r#"
            Object.assign(__piHost, {
                shellResult: (_, json) => { emit(String("error" in JSON.parse(json))); emit("end"); },
            });
            emit(String(JSON.parse(__native.shellStatus()).enabled));
            try { __native.programOpen(1, "abcdef"); emit("started"); } catch { emit("refused"); }
            __native.shellRequest(1, "{}");
            "#,
        );
        assert_eq!(said, ["false", "refused", "true"]);
    }

    #[test]
    fn timers_without_a_delay_fire_in_order_and_never_inside_the_call_that_set_them() {
        let said = run(
            "order",
            r#"
            timer(1, 0, () => { emit("1"); timer(4, 0, () => { emit("4"); emit("end"); }); });
            timer(2, -5, () => emit("2"));
            timer(3, NaN, () => emit("3"));
            Promise.resolve().then(() => emit("microtask"));
            emit("set");
            "#,
        );
        assert_eq!(said, ["set", "microtask", "1", "2", "3", "4"]);
    }

    #[test]
    fn a_timer_cleared_or_set_again_after_its_job_was_posted_doesnt_fire_for_it() {
        let said = run(
            "clear",
            r#"
            timer(1, 0, () => emit("cleared"));
            clearTimer(1);
            timer(2, 0, () => emit("cleared by an earlier one"));
            timer(3, 0, () => emit("once, in the second place"));
            timer(4, 0, () => emit("4"));
            timer(3, 0, () => emit("3"));
            // Set again with a delay: the job posted before must not fire it early.
            const start = now();
            timer(5, 0, () => {});
            timer(5, 60, () => { emit(now() - start >= 59 ? "5 on time" : "5 early"); emit("end"); });
            // The other way round: its sleep ends with the timer it was for.
            timer(6, 20, () => emit("6"));
            timer(6, 0, () => emit("6"));
            clearTimer(2);
            clearTimer(99);
            "#,
        );
        assert_eq!(said, ["4", "3", "6", "5 on time"]);
    }

    #[test]
    fn a_repeating_timer_without_a_delay_sleeps_in_between() {
        // As the core's `fireTimer` does for an interval: it sets the same timer again before the callback runs.
        let said = run(
            "interval",
            r#"
            const start = now();
            let ticks = 0;
            let others = 0;
            timer(1, 0, () => {
                if (ticks === 20) return;
                setTimer(1, 0);
                ticks++;
                timer(100 + ticks, 0, () => others++);
                if (ticks === 20) { clearTimer(1); emit(String(now() - start >= 18)); timer(2, 5, () => { emit(`${ticks} ${others}`); emit("end"); }); }
            });
            "#,
        );
        assert_eq!(said, ["true", "20 20"]);
    }

    #[test]
    fn a_chain_of_hops_lets_other_jobs_in() {
        let dir = std::env::temp_dir().join(format!("divergent-timers-fair-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("tenant")).unwrap();
        // Hops for as long as nothing else gets a turn.
        let bundle = r#"
            let asked = false;
            let id = 0;
            globalThis.__piHost = { fireTimer: () => (asked ? __native.emit("end") : __native.setTimer(++id, 0)) };
            globalThis.__divergent = { client: () => { asked = true; } };
            __native.setTimer(++id, 0);
            __native.emit("ready");
        "#;
        let (sender, receiver) = mpsc::channel();
        let config = HostConfig { files: plain(&dir), bundle: Bundle::Source(bundle.into()), boot: serde_json::json!({}), mac_tools: false };
        let host = start(config, move |message| {
            let _ = sender.send(message);
        });
        assert_eq!(receiver.recv_timeout(Duration::from_secs(20)).unwrap(), "ready");
        host.client("{}".into());
        assert_eq!(receiver.recv_timeout(Duration::from_secs(20)).unwrap(), "end");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
