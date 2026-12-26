//! The agent's bundle as the VM loads it (docs/architecture/platforms.md "QuickJS on every device"): the bytecode
//! `build.rs` compiled from `assets/agent.js` with this same QuickJS.

use rquickjs::{Ctx, Error, Result, Value, qjs};

/// The bundle's name in stacks. `bytecode.rs` compiles it under the same one.
const NAME: &str = "agent.js";

/// Read where it lies in the app: QuickJS copies out what it keeps.
static BYTECODE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/agent.bytecode"));

/// What the agent's VM runs. QuickJS trusts bytecode as it does its own memory, so this names the build's and takes no
/// bytes from a caller; anything else runs from source.
#[derive(Clone)]
pub enum Bundle {
    /// The one this build embeds.
    Embedded,
    /// JavaScript, for development and tests.
    Source(String),
}

impl Bundle {
    /// Runs the bundle as a global script that isn't strict.
    pub(super) fn run(&self, ctx: &Ctx<'_>) -> Result<()> {
        match self {
            Bundle::Embedded => run_bytecode(ctx, BYTECODE),
            Bundle::Source(source) => {
                let mut options = rquickjs::context::EvalOptions::default();
                options.strict = false;
                options.filename = Some(NAME.into());
                ctx.eval_with_options::<(), _>(source.as_str(), options)
            }
        }
    }
}

/// Runs what `bytecode.rs` compiled. QuickJS refuses another version's bytecode and a damaged copy with a SyntaxError.
fn run_bytecode(ctx: &Ctx<'_>, bytecode: &'static [u8]) -> Result<()> {
    let raw = ctx.as_raw().as_ptr();
    // SAFETY: the bytes are the build's own; both calls take this live context, and evaluating consumes the script.
    let result = unsafe {
        let script = qjs::JS_ReadObject(raw, bytecode.as_ptr(), bytecode.len() as _, qjs::JS_READ_OBJ_BYTECODE as _);
        if qjs::JS_IsException(script) {
            return Err(Error::Exception);
        }
        qjs::JS_EvalFunction(raw, script)
    };
    // SAFETY: looks at the tag, then hands the value, owned here, to one that frees it.
    unsafe {
        if qjs::JS_IsException(result) {
            return Err(Error::Exception);
        }
        drop(Value::from_raw(ctx.clone(), result));
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../bytecode.rs"]
mod bytecode;

#[cfg(test)]
mod tests {
    use super::*;
    use rquickjs::{CatchResultExt, Context, Runtime};

    fn context() -> (Runtime, Context) {
        let rt = Runtime::new().unwrap();
        let context = Context::full(&rt).unwrap();
        (rt, context)
    }

    fn compiled(source: &str) -> &'static [u8] {
        bytecode::compile(source).unwrap().leak()
    }

    /// The engine the app links writes the very bytes the build embedded: the bytecode is of today's bundle, and the
    /// build's compiler is the app's QuickJS, its opcodes and atoms included.
    #[test]
    fn the_embedded_bytecode_is_the_bundle_compiled_by_this_engine() {
        let source = include_str!("../../assets/agent.js");
        assert!(bytecode::compile(source).unwrap() == BYTECODE, "the embedded bytecode isn't what this QuickJS compiles assets/agent.js to");
    }

    #[test]
    fn bytecode_runs_as_the_source_does() {
        // A global script that isn't strict: `this` is the global object, `var` makes a global, and an undeclared name
        // can be assigned.
        let source = "var a = this === globalThis; b = 2; (function () { globalThis.c = this === globalThis; })();\nfunction named() {\n  return new Error('x').stack;\n}\nvar d = named(), e = named.name;";
        let read = |run: &dyn Fn(&Ctx<'_>) -> Result<()>| {
            let (_rt, context) = context();
            context.with(|ctx| {
                run(&ctx).catch(&ctx).unwrap();
                ctx.eval::<String, _>("JSON.stringify([a, b, c, d, e])").unwrap()
            })
        };
        let from_source = read(&|ctx| Bundle::Source(source.into()).run(ctx));
        assert_eq!(read(&|ctx| run_bytecode(ctx, compiled(source))), from_source);
        assert!(from_source.contains("named (agent.js:3:") && from_source.starts_with("[true,2,true,"), "{from_source}");
    }

    #[test]
    fn a_throw_keeps_its_message_and_stack() {
        let (_rt, context) = context();
        context.with(|ctx| {
            let error = run_bytecode(&ctx, compiled("function boot() {\n  throw new TypeError('no');\n}\nboot();")).catch(&ctx).unwrap_err().to_string();
            assert!(error.contains("no") && error.contains("boot (agent.js:2:"), "{error}");
        });
    }

    #[test]
    fn other_bytecode_is_refused() {
        let good = compiled("globalThis.ran = true;");
        let mut version = good.to_vec();
        version[0] ^= 1;
        let mut damaged = good.to_vec();
        damaged[good.len() / 2] ^= 1;
        for (bytes, reason) in [(version, "invalid version"), (damaged, "checksum error")] {
            let (_rt, context) = context();
            context.with(|ctx| {
                let error = run_bytecode(&ctx, bytes.leak()).catch(&ctx).unwrap_err().to_string();
                assert!(error.contains(reason), "{error}");
                assert!(!ctx.globals().contains_key("ran").unwrap());
            });
        }
    }

    #[test]
    fn a_bundle_that_does_not_parse_fails_the_build() {
        let error = bytecode::compile("let a = 1;\nlet = = 2;").unwrap_err();
        assert!(error.contains("agent.js:2"), "{error}");
    }
}
