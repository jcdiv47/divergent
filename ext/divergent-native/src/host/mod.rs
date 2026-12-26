//! `divergent-host`: runs the agent core on its own QuickJS VM, on its own
//! thread, and implements the host contract (docs/architecture/platforms.md
//! "The host contract"): log, timers, clock, random, UTF-8, streaming fetch
//! with secret substitution, SQLite, scoped vault files, `emit`, `hasSecret`,
//! time zones, and `hostCall` for the device's own services.
//!
//! The VM is bound to one tenant, `me`; every path the core passes is
//! resolved inside that tenant's directories, never taken as given.

mod codemode;
mod fetch;
pub mod program;
pub mod shell;
pub mod backup;
pub mod ssh;
pub mod webhook;
mod sandbox;
pub mod services;
mod sqlite;
mod vault;

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use rquickjs::prelude::Opt;
use rquickjs::{CatchResultExt, CaughtError, Context, Ctx, Function, Object, Runtime, TypedArray, Value};

/// Work for the VM thread: runs with the VM's context.
pub type Job = Box<dyn for<'js> FnOnce(Ctx<'js>) + Send>;

/// Where the host keeps things, and what it tells the core about the device.
#[derive(Clone)]
pub struct HostConfig {
    /// The tenant's private directory: the runtime store lives here.
    pub data_dir: PathBuf,
    /// The vault folder (knowledge as plain files).
    pub vault_dir: PathBuf,
    /// The private dataset folder (`data/*.sqlite`), apart from the vault.
    pub datasets_dir: PathBuf,
    /// The agent bundle's JavaScript source.
    pub bundle: String,
    /// What the core is told at boot: device kind, platform, names.
    pub boot: serde_json::Value,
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
    static TIMERS: RefCell<HashMap<u32, tokio::task::AbortHandle>> = RefCell::new(HashMap::new());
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
        let options = {
            let mut options = rquickjs::context::EvalOptions::default();
            options.strict = false;
            options.filename = Some("agent.js".into());
            options
        };
        if let Err(error) = ctx.eval_with_options::<(), _>(config.bundle.as_str(), options).catch(&ctx) {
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
                let sender = sender.clone();
                let delay = Duration::from_micros((ms.max(0.0) * 1000.0) as u64);
                let task = runtime().spawn(async move {
                    tokio::time::sleep(delay).await;
                    let _ = sender.send(Box::new(move |ctx| {
                        TIMERS.with(|timers| timers.borrow_mut().remove(&id));
                        call_js(&ctx, "__piHost", "fireTimer", (id,));
                    }));
                });
                TIMERS.with(|timers| {
                    if let Some(old) = timers.borrow_mut().insert(id, task.abort_handle()) {
                        old.abort();
                    }
                });
            })?,
        )?;
    }
    native.set(
        "clearTimer",
        Function::new(ctx.clone(), |id: u32| {
            TIMERS.with(|timers| {
                if let Some(handle) = timers.borrow_mut().remove(&id) {
                    handle.abort();
                }
            });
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
            let bytes = bytes_of(&bytes);
            if fatal.0.unwrap_or(false) {
                String::from_utf8(bytes).ok()
            } else {
                Some(String::from_utf8_lossy(&bytes).into_owned())
            }
        })?,
    )?;

    {
        let emit = emit.clone();
        native.set("emit", Function::new(ctx.clone(), move |json: String| emit(json))?)?;
    }

    native.set("hasSecret", Function::new(ctx.clone(), |service: String| crate::secrets::has(&service))?)?;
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
            sha2::Sha256::digest(text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect::<String>()
        })?,
    )?;

    native.set(
        "zoneOffset",
        Function::new(ctx.clone(), |zone: String, epoch_ms: f64| services::zone_offset_minutes(zone, epoch_ms))?,
    )?;
    native.set("localTimeZone", Function::new(ctx.clone(), services::local_time_zone)?)?;

    fetch::install(ctx, &native, sender.clone())?;
    sqlite::install(ctx, &native, config.data_dir.clone(), config.datasets_dir.clone(), config.vault_dir.clone())?;
    vault::install(ctx, &native, config.vault_dir.clone(), config.datasets_dir.clone(), sender.clone())?;
    services::install(ctx, &native, sender.clone())?;
    sandbox::install(ctx, &native)?;
    codemode::install(ctx, &native, sender.clone())?;
    program::set_dir(config.data_dir.clone());
    program::install(ctx, &native, sender.clone())?;
    ssh::set_dir(config.data_dir.clone());
    ssh::install(ctx, &native, sender.clone())?;
    shell::set_dir(config.data_dir.clone());
    shell::install(ctx, &native, sender.clone())?;
    webhook::install(ctx, &native)?;

    globals.set("__native", native)?;
    Ok(())
}
