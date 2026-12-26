//! Codemode sandboxes (docs/architecture/platforms.md "The host contract": `sandboxStart` / `sandboxDeliver` /
//! `sandboxStop`). Each script runs in a fresh native QuickJS runtime on its own thread, with a memory limit and an
//! interrupt deadline, running Pi's own prelude and message protocol. Its only capability is the bridge: tool calls
//! go to the agent as messages, and results come back as deliveries. Deterministic runs (which Pi Durable's codemode
//! uses to replay a script after a restart) get a virtual clock that moves only with results, seeded randomness, and
//! no `WeakRef`, before the prelude freezes the built-ins.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use rquickjs::prelude::Opt;
use rquickjs::{CatchResultExt, Context, Ctx, Function, Object, Runtime, Value};
use serde_json::{Value as Json, json};

use super::{Job, call_js, job_error, out_of_memory};

/// Script compute between two waits, before it is interrupted.
const COMPUTE_BUDGET: Duration = Duration::from_secs(10);
const DEFAULT_MEMORY: usize = 128 * 1024 * 1024;

enum Command {
    Deliver(Json),
    Stop,
}

thread_local! {
    static SESSIONS: RefCell<HashMap<u32, (mpsc::Sender<Command>, Arc<AtomicBool>)>> = RefCell::new(HashMap::new());
}

fn post(agent: &mpsc::Sender<Job>, id: u32, message: Json) {
    let text = message.to_string();
    let _ = agent.send(Box::new(move |ctx| call_js(&ctx, "__piHost", "sandboxEvent", (id, text))));
}

fn deterministic_shim(started_at: f64, seed: u32) -> String {
    format!(
        r#"(() => {{
  const clock = {{ now: {started_at} }};
  Object.defineProperty(globalThis, "__clock", {{ value: clock }});
  const RealDate = Date;
  function VirtualDate(...args) {{
    if (!new.target) return new RealDate(clock.now).toString();
    return args.length === 0 ? new RealDate(clock.now) : new RealDate(...args);
  }}
  VirtualDate.prototype = RealDate.prototype;
  VirtualDate.now = () => clock.now;
  VirtualDate.UTC = RealDate.UTC;
  VirtualDate.parse = RealDate.parse;
  globalThis.Date = VirtualDate;
  let state = {seed} >>> 0;
  Math.random = () => {{
    state = (state + 0x6d2b79f5) >>> 0;
    let v = Math.imul(state ^ (state >>> 15), 1 | state);
    v = (v + Math.imul(v ^ (v >>> 7), 61 | v)) ^ v;
    return ((v ^ (v >>> 14)) >>> 0) / 4294967296;
  }};
  delete globalThis.WeakRef;
  delete globalThis.FinalizationRegistry;
}})();"#
    )
}

/// Why a script crashed, as the assistant reads it.
fn crash(error: &rquickjs::CaughtError<'_>) -> String {
    if out_of_memory(error) { "The script used too much memory".into() } else { error.to_string() }
}

fn describe(error: &rquickjs::CaughtError<'_>) -> String {
    match error {
        rquickjs::CaughtError::Exception(e) => {
            let name: String = e.as_object().get("name").unwrap_or_else(|_| "Error".into());
            let message = e.message().unwrap_or_default();
            let stack = e.stack().unwrap_or_default();
            let head = if message.is_empty() { name.clone() } else { format!("{name}: {message}") };
            json!({ "name": name, "message": message, "stack": format!("{head}\n{}", stack.trim_end()) }).to_string()
        }
        other => json!({ "name": "Error", "message": other.to_string(), "stack": other.to_string() }).to_string(),
    }
}

fn run_session(id: u32, data: Json, prelude: String, commands: mpsc::Receiver<Command>, agent: mpsc::Sender<Job>, stop: Arc<AtomicBool>) {
    let fail = |message: String| post(&agent, id, json!({ "type": "crash", "message": message }));
    let rt = match Runtime::new() {
        Ok(rt) => rt,
        Err(e) => return fail(e.to_string()),
    };
    let memory = data.get("memoryLimitBytes").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(DEFAULT_MEMORY);
    rt.set_memory_limit(memory);
    rt.set_max_stack_size(2 * 1024 * 1024);
    let deadline = Arc::new(Mutex::new(Instant::now() + COMPUTE_BUDGET));
    {
        let deadline = deadline.clone();
        let stop = stop.clone();
        rt.set_interrupt_handler(Some(Box::new(move || stop.load(Ordering::Relaxed) || Instant::now() > *deadline.lock().unwrap())));
    }
    let context = match Context::full(&rt) {
        Ok(c) => c,
        Err(e) => return fail(e.to_string()),
    };
    let deterministic = data.get("deterministic").cloned().filter(|v| v.is_object());
    let issued = Rc::new(Cell::new(0u32));
    let current = Rc::new(Cell::new(0u32));

    let reset = |deadline: &Arc<Mutex<Instant>>| *deadline.lock().unwrap() = Instant::now() + COMPUTE_BUDGET;

    // Runs queued promise jobs, then tells the prelude to fail a script that waits on nothing. Jobs run outside
    // `context.with`, which holds the runtime.
    let drain = || -> Result<(), String> {
        loop {
            match rt.execute_pending_job() {
                Ok(true) => continue,
                Ok(false) => break,
                Err(thrown) => {
                    return Err(job_error(&thrown.0, |error| if out_of_memory(error) { crash(error) } else { "Execution interrupted".into() }));
                }
            }
        }
        context.with(|ctx| -> Result<(), String> {
            let api: Object = ctx.globals().get("__api").map_err(|e| e.to_string())?;
            let stalled: Function = api.get("stalled").map_err(|e| e.to_string())?;
            stalled.call::<_, ()>(()).catch(&ctx).map_err(|e| crash(&e))
        })?;
        while let Ok(true) = rt.execute_pending_job() {}
        Ok(())
    };

    let started = context.with(|ctx| -> Result<bool, String> {
        if let Some(d) = &deterministic {
            let started_at = d.get("startedAt").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let seed = d.get("seed").and_then(|v| v.as_u64()).unwrap_or(1) as u32;
            ctx.eval::<(), _>(deterministic_shim(started_at, seed)).catch(&ctx).map_err(|e| e.to_string())?;
        }
        let agent_bridge = agent.clone();
        let issued_bridge = issued.clone();
        let current_bridge = current.clone();
        let is_deterministic = deterministic.is_some();
        let bridge = Function::new(ctx.clone(), move |kind: String, a: Value<'_>, b: Opt<Value<'_>>, c: Opt<Value<'_>>| {
            let text = |v: &Option<Value<'_>>| v.as_ref().and_then(|v| if v.is_undefined() { None } else { v.as_string().and_then(|s| s.to_string().ok()) });
            let b = b.0;
            let c = c.0;
            let message = match kind.as_str() {
                "call" | "global" => {
                    issued_bridge.set(issued_bridge.get() + 1);
                    json!({
                        "type": "call",
                        "id": a.as_number().unwrap_or(0.0),
                        "target": if kind == "call" { "tool" } else { "global" },
                        "name": text(&b).unwrap_or_default(),
                        "args": text(&c),
                    })
                }
                "output" => {
                    let what = a.as_string().and_then(|s| s.to_string().ok()).unwrap_or_default();
                    if what == "image" {
                        json!({ "type": "output", "item": { "type": "image", "data": text(&b).unwrap_or_default(), "mimeType": text(&c).unwrap_or_default() } })
                    } else if what == "console" {
                        json!({ "type": "output", "item": { "type": "text", "text": text(&b).unwrap_or_default(), "console": true } })
                    } else {
                        json!({ "type": "output", "item": { "type": "text", "text": text(&b).unwrap_or_default() } })
                    }
                }
                "done" => {
                    let during = if is_deterministic { json!({ "seq": current_bridge.get(), "issued": issued_bridge.get() }) } else { Json::Null };
                    let mut m = if a.as_bool().unwrap_or(false) {
                        json!({ "type": "done", "ok": true, "value": text(&b), "writes": text(&c).unwrap_or_else(|| "{}".into()) })
                    } else {
                        json!({ "type": "done", "ok": false, "error": text(&b).unwrap_or_default() })
                    };
                    if !during.is_null() {
                        m["during"] = during;
                    }
                    m
                }
                _ => return,
            };
            post(&agent_bridge, id, message);
        })
        .map_err(|e| e.to_string())?;
        ctx.globals().set("__bridge", bridge).map_err(|e| e.to_string())?;
        let s = |key: &str| data.get(key).map(|v| v.to_string()).unwrap_or_else(|| "null".into());
        let bootstrap = format!(
            "globalThis.__api = ({prelude})(__bridge, {}, {}, {}, {});",
            serde_json::to_string(&s("tools")).unwrap(),
            serde_json::to_string(&s("globals")).unwrap(),
            serde_json::to_string(&s("store")).unwrap(),
            serde_json::to_string(&s("pendingNamespaces")).unwrap(),
        );
        ctx.eval::<(), _>(bootstrap).catch(&ctx).map_err(|e| format!("prelude: {e}"))?;
        if is_deterministic {
            let fingerprint = data.get("fingerprint").and_then(|v| v.as_str()).unwrap_or("native-quickjs").to_owned();
            post(&agent, id, json!({ "type": "started", "fingerprint": fingerprint }));
        }
        let code = data.get("code").and_then(|v| v.as_str()).unwrap_or_default();
        let mut options = rquickjs::context::EvalOptions::default();
        options.strict = false;
        options.filename = Some("codemode.js".into());
        let compiled = ctx.eval_with_options::<Function, _>(format!("(async () => {{{code}\n}})"), options).catch(&ctx);
        let script = match compiled {
            Ok(f) => f,
            Err(error) => {
                post(&agent, id, json!({ "type": "done", "ok": false, "error": describe(&error) }));
                return Ok(false);
            }
        };
        let api: Object = ctx.globals().get("__api").map_err(|e| e.to_string())?;
        let run: Function = api.get("run").map_err(|e| e.to_string())?;
        reset(&deadline);
        run.call::<_, ()>((script,)).catch(&ctx).map_err(|e| crash(&e))?;
        Ok(true)
    });
    let started = started.and_then(|ran| {
        if ran {
            drain()?;
            if deterministic.is_some() {
                post(&agent, id, json!({ "type": "idle", "seq": 0, "issued": issued.get() }));
            }
        }
        Ok(ran)
    });
    match started {
        Ok(true) => {}
        Ok(false) => {
            // The script didn't compile: wait for the host to stop us.
            let _ = commands.recv();
            return;
        }
        Err(message) => {
            fail(message);
            let _ = commands.recv();
            return;
        }
    }

    let mut next_seq: u64 = 1;
    let mut early: BTreeMap<u64, Json> = BTreeMap::new();
    while let Ok(command) = commands.recv() {
        let message = match command {
            Command::Stop => break,
            Command::Deliver(message) => message,
        };
        let apply = |message: &Json| -> Result<(), String> {
            context.with(|ctx| {
                if let Some(now) = message.get("now").and_then(|v| v.as_f64()) {
                    let _ = ctx.eval::<(), _>(format!("globalThis.__clock && (__clock.now = Math.max(__clock.now, {now}));"));
                }
                let api: Object = ctx.globals().get("__api").map_err(|e| e.to_string())?;
                let settle: Function = api.get("settle").map_err(|e| e.to_string())?;
                let id = message.get("id").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let ok = message.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
                let payload = message.get("payload").and_then(|v| v.as_str()).map(str::to_owned);
                let properties = message.get("properties").and_then(|v| v.as_str()).map(str::to_owned);
                reset(&deadline);
                settle.call::<_, ()>((id, ok, payload, properties)).catch(&ctx).map_err(|e| crash(&e))
            })?;
            drain()
        };
        let outcome = if deterministic.is_none() {
            apply(&message)
        } else {
            let seq = message.get("seq").and_then(|v| v.as_u64()).unwrap_or(0);
            if seq < next_seq || early.contains_key(&seq) {
                Err(format!("Result has sequence number {seq}, expected {next_seq} or later, once"))
            } else {
                early.insert(seq, message);
                let mut result = Ok(());
                while let Some(next) = early.remove(&next_seq) {
                    current.set(next_seq as u32);
                    if let Err(e) = apply(&next) {
                        result = Err(e);
                        break;
                    }
                    post(&agent, id, json!({ "type": "idle", "seq": next_seq, "issued": issued.get() }));
                    next_seq += 1;
                }
                result
            }
        };
        if let Err(message) = outcome {
            fail(message);
        }
    }
}

pub fn install<'js>(ctx: &Ctx<'js>, native: &Object<'js>, agent: mpsc::Sender<Job>) -> rquickjs::Result<()> {
    native.set(
        "sandboxStart",
        Function::new(ctx.clone(), move |id: u32, data_json: String, prelude: String| {
            let data: Json = serde_json::from_str(&data_json).unwrap_or(Json::Null);
            let (sender, receiver) = mpsc::channel();
            let stop = Arc::new(AtomicBool::new(false));
            SESSIONS.with(|s| s.borrow_mut().insert(id, (sender, stop.clone())));
            let agent = agent.clone();
            let spawned = std::thread::Builder::new()
                .name(format!("codemode-{id}"))
                .stack_size(8 * 1024 * 1024)
                .spawn(move || run_session(id, data, prelude, receiver, agent, stop));
            if let Err(e) = spawned {
                log::error!("codemode thread: {e}");
            }
        })?,
    )?;
    native.set(
        "sandboxDeliver",
        Function::new(ctx.clone(), |id: u32, json: String| {
            let message: Json = serde_json::from_str(&json).unwrap_or(Json::Null);
            SESSIONS.with(|s| {
                if let Some((sender, _)) = s.borrow().get(&id) {
                    let _ = sender.send(Command::Deliver(message));
                }
            });
        })?,
    )?;
    native.set(
        "sandboxStop",
        Function::new(ctx.clone(), |id: u32| {
            SESSIONS.with(|s| {
                if let Some((sender, stop)) = s.borrow_mut().remove(&id) {
                    stop.store(true, Ordering::Relaxed);
                    let _ = sender.send(Command::Stop);
                }
            });
        })?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs `code` with a small stand-in for Pi's prelude and returns the messages the session posts until it ends.
    fn messages(code: &str, memory: usize) -> Vec<Json> {
        let prelude = r#"(bridge) => ({
            run(script) { script().then((v) => bridge("done", true, JSON.stringify(v ?? null), "{}"), (e) => bridge("done", false, String(e))); },
            stalled() {},
            settle() {},
        })"#;
        let (agent, jobs) = mpsc::channel::<Job>();
        let (commands, receiver) = mpsc::channel();
        let data = json!({ "code": code, "memoryLimitBytes": memory });
        let session = std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(move || run_session(1, data, prelude.into(), receiver, agent, Arc::new(AtomicBool::new(false))))
            .unwrap();
        let rt = Runtime::new().unwrap();
        let context = Context::full(&rt).unwrap();
        context.with(|ctx| ctx.eval::<(), _>("globalThis.got = []; globalThis.__piHost = { sandboxEvent: (id, text) => got.push(text) };").unwrap());
        // One message ends each of these scripts.
        if let Ok(job) = jobs.recv_timeout(Duration::from_secs(20)) {
            context.with(|ctx| job(ctx));
        }
        let _ = commands.send(Command::Stop);
        session.join().unwrap();
        while let Ok(job) = jobs.try_recv() {
            context.with(|ctx| job(ctx));
        }
        let got: Vec<String> = context.with(|ctx| ctx.eval("got").unwrap());
        got.iter().map(|text| serde_json::from_str(text).unwrap()).collect()
    }

    #[test]
    fn a_script_answers() {
        assert_eq!(messages("return 1 + 1;", DEFAULT_MEMORY), [json!({ "type": "done", "ok": true, "value": "2", "writes": "{}" })]);
    }

    #[test]
    fn running_out_of_memory_ends_the_script_and_says_so() {
        let hoard = "const kept = []; for (;;) kept.push(new Array(4096).fill(kept.length));";
        for code in [hoard.to_owned(), format!("try {{ {hoard} }} catch {{ return 'swallowed'; }}"), format!("await null; {hoard}")] {
            assert_eq!(messages(&code, 16 * 1024 * 1024), [json!({ "type": "crash", "message": "The script used too much memory" })], "{code}");
        }
    }
}
