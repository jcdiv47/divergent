//! Artifact logic runs here: a fresh native QuickJS runtime per call, with no
//! tools and no network, a memory limit and an interrupt deadline
//! (docs/architecture/artifacts.md "Logic: pure JS"). The agent passes the
//! whole program (its `std` prelude, the logic, and the call) and gets back
//! the JSON the program returns.

use std::time::{Duration, Instant};

use rquickjs::{CatchResultExt, Context, Ctx, Function, Object, Runtime};

const MEMORY_LIMIT: usize = 16 * 1024 * 1024;
const DEADLINE: Duration = Duration::from_millis(250);

/// Runs `program` (a script whose completion value is a JSON string) and
/// returns that string, or an error message.
pub fn run(program: &str) -> Result<String, String> {
    let rt = Runtime::new().map_err(|e| e.to_string())?;
    rt.set_memory_limit(MEMORY_LIMIT);
    rt.set_max_stack_size(1024 * 1024);
    let started = Instant::now();
    rt.set_interrupt_handler(Some(Box::new(move || started.elapsed() > DEADLINE)));
    let context = Context::full(&rt).map_err(|e| e.to_string())?;
    context.with(|ctx| {
        let mut options = rquickjs::context::EvalOptions::default();
        options.strict = true;
        options.filename = Some("logic.js".into());
        match ctx.eval_with_options::<String, _>(program, options).catch(&ctx) {
            Ok(json) => Ok(json),
            Err(error) => {
                if started.elapsed() > DEADLINE {
                    Err("The logic took too long".into())
                } else if super::out_of_memory(&error) {
                    Err("The logic used too much memory".into())
                } else {
                    Err(error.to_string())
                }
            }
        }
    })
}

pub fn install<'js>(ctx: &Ctx<'js>, native: &Object<'js>) -> rquickjs::Result<()> {
    native.set(
        "logicRun",
        Function::new(ctx.clone(), |ctx: Ctx<'js>, program: String| -> rquickjs::Result<String> {
            run(&program).map_err(|message| super::throw(&ctx, message))
        })?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::run;

    #[test]
    fn runs_pure_logic() {
        assert_eq!(run("JSON.stringify({ n: [1, 2, 3].map((x) => x * 2) })").unwrap(), r#"{"n":[2,4,6]}"#);
    }

    #[test]
    fn stops_a_runaway_loop() {
        let error = run("for (;;) {}").unwrap_err();
        assert!(error.contains("too long"), "{error}");
    }

    #[test]
    fn running_out_of_memory_says_so() {
        let error = run("const kept = []; for (;;) kept.push(new Array(4096).fill(kept.length));").unwrap_err();
        assert_eq!(error, "The logic used too much memory");
        // The limit is the call's own: the next one starts fresh.
        assert_eq!(run("JSON.stringify(1)").unwrap(), "1");
    }

    #[test]
    fn has_no_host_bindings() {
        assert_eq!(run("JSON.stringify(typeof __native + ',' + typeof fetch)").unwrap(), r#""undefined,undefined""#);
    }
}
