//! Asking the Swift files in `ios/`: a request as JSON to a C function, which answers once, from any thread.

use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::mpsc::{Sender, channel};
use std::time::Duration;

use serde_json::Value;

pub type Function = unsafe extern "C" fn(request: *const c_char, context: *mut c_void, done: extern "C" fn(*mut c_void, *const c_char));

extern "C" fn done(context: *mut c_void, said: *const c_char) {
    // SAFETY: the sender `ask` gave away, given back once, and a text that is there during the call.
    let (sender, said) = unsafe { (Box::from_raw(context.cast::<Sender<String>>()), CStr::from_ptr(said)) };
    let _ = sender.send(said.to_string_lossy().into_owned());
}

/// The answer, or its `error`.
pub fn ask(function: Function, request: &Value, within: Duration) -> Result<Value, String> {
    let request = CString::new(request.to_string()).map_err(|e| e.to_string())?;
    let (sender, said) = channel::<String>();
    // SAFETY: Swift copies the request before it returns, and calls `done` once with the sender.
    unsafe { function(request.as_ptr(), Box::into_raw(Box::new(sender)).cast(), done) };
    let said: Value = said.recv_timeout(within).ok().and_then(|said| serde_json::from_str(&said).ok()).ok_or("iOS didn't answer.")?;
    match said["error"].as_str() {
        Some(error) => Err(format!("iOS refused: {}", error.chars().take(200).collect::<String>())),
        None => Ok(said),
    }
}
