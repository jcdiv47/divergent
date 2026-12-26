//! Compiles the agent's bundle to QuickJS bytecode. `build.rs` runs this on the build host; the tests run it again on
//! the engine the app links, whose output must be the same bytes.
//!
//! One build serves every target: the format has no pointers and no sizes that follow the platform, and only its byte
//! order follows the machine that wrote it, which `build.rs` checks.

use rquickjs::{CatchResultExt, Context, Error, Runtime, Value, qjs};

/// The bytecode of `source`, a global script that isn't strict, named `agent.js` in stacks. It leaves out the source
/// text, four fifths of the size, and keeps function names and line numbers.
pub fn compile(source: &str) -> Result<Vec<u8>, String> {
    // The parser recurses, and deeper in the unoptimized engine of a build script.
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(64 * 1024 * 1024)
            .spawn_scoped(scope, || on_this_thread(source))
            .map_err(|e| e.to_string())?
            .join()
            .map_err(|_| "the compiler panicked".to_owned())?
    })
}

fn on_this_thread(source: &str) -> Result<Vec<u8>, String> {
    let rt = Runtime::new().map_err(|e| e.to_string())?;
    rt.set_max_stack_size(32 * 1024 * 1024);
    let context = Context::full(&rt).map_err(|e| e.to_string())?;
    let text = std::ffi::CString::new(source).map_err(|e| e.to_string())?;
    context.with(|ctx| {
        let raw = ctx.as_raw().as_ptr();
        let flags = qjs::JS_EVAL_TYPE_GLOBAL | qjs::JS_EVAL_FLAG_COMPILE_ONLY;
        // SAFETY: `text` ends in the NUL that QuickJS reads after `source.len()` bytes, and outlives the call.
        let script = unsafe { qjs::JS_Eval(raw, text.as_ptr(), source.len() as _, c"agent.js".as_ptr(), flags as _) };
        // SAFETY: only looks at the value's tag.
        if unsafe { qjs::JS_IsException(script) } {
            return Err(Err::<(), _>(Error::Exception).catch(&ctx).unwrap_err().to_string());
        }
        // SAFETY: `script` is this context's and owned here; the value frees it.
        let script = unsafe { Value::from_raw(ctx.clone(), script) };
        let mut length = 0;
        // SAFETY: a live value of this context; `length` is written before the call returns.
        let bytes = unsafe { qjs::JS_WriteObject(raw, &mut length, script.as_raw(), (qjs::JS_WRITE_OBJ_BYTECODE | qjs::JS_WRITE_OBJ_STRIP_SOURCE) as _) };
        if bytes.is_null() {
            return Err(Err::<(), _>(Error::Exception).catch(&ctx).unwrap_err().to_string());
        }
        // SAFETY: QuickJS allocated `length` bytes there, copied before they are freed with its own allocator.
        unsafe {
            let copy = std::slice::from_raw_parts(bytes, length as usize).to_vec();
            qjs::js_free(raw, bytes.cast());
            Ok(copy)
        }
    })
}
