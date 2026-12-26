//! The pairing code scanner on Android (docs/architecture/devices.md "Pairing"), as `scanner.rs` is on iPhone: the back
//! camera's picture, which reads QR codes as they come into view. `Scanner.java` shows the picture and hands over its
//! frames; they are read here. Nothing of the picture is kept or leaves this file, and only a pairing code's text does.
//!
//! Props: `label` (for screen readers). Events: `state` `{ state: "scanning" | "denied" | "unavailable" }`, `code`
//! `{ text }`, `other`, for a code of something else.

/// The name TSX declares it under (`nativeComponent`).
pub const NAME: &str = "divergent.code-scanner";

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use nsh::jni::JNIEnv;
use nsh::jni::errors::Result;
use nsh::jni::objects::{GlobalRef, JByteArray, JClass, JObject, JString, JValue};
use nsh::permissions::{self, Permission};
use nsh::proxy::{self, Proxy};
use nsh::{ComponentContext, NativeComponent};
use nsh_core::JsonValue;

const CAMERA: &str = "android.permission.CAMERA";

pub struct CodeScanner {
    view: GlobalRef,
    /// What the view tells, for as long as it is held.
    _listener: Proxy,
    gone: Arc<AtomicBool>,
}

/// Makes a scanner (the factory registered as [`NAME`]).
pub fn make(context: ComponentContext) -> Box<dyn NativeComponent> {
    let (view, listener) = context.with_env(|env| build(env, &context)).expect("the app carries its scanner's class");
    let gone = Arc::new(AtomicBool::new(false));
    ask(context, view.clone(), gone.clone());
    Box::new(CodeScanner { view, _listener: listener, gone })
}

fn build(env: &mut JNIEnv<'_>, context: &ComponentContext) -> Result<(GlobalRef, Proxy)> {
    let (to, last) = (context.clone(), Mutex::new(String::new()));
    let listener = proxy::implement(env, &["dev.divergent.Scanner$Listener"], move |env, method, args| {
        let first = env.get_object_array_element(args, 0)?;
        if method == "state" {
            let now: String = env.get_string(&JString::from(first))?.into();
            state(&to, &now);
        } else if method == "frame" {
            let luma = env.convert_byte_array(JByteArray::from(first))?;
            let side = env.get_object_array_element(args, 1)?;
            let side = env.call_method(&side, "intValue", "()I", &[])?.i()? as usize;
            if let Some(text) = crate::qr::read(luma, side) {
                saw(&to, &last, text);
            }
        }
        Ok(None)
    })?;
    // The app's own classes are found by its loader, whichever thread this is.
    let android = context.android_context();
    let loader = env.call_method(android, "getClassLoader", "()Ljava/lang/ClassLoader;", &[])?.l()?;
    let name = env.new_string("dev.divergent.Scanner")?;
    let class = JClass::from(env.call_method(&loader, "loadClass", "(Ljava/lang/String;)Ljava/lang/Class;", &[JValue::Object(&name)])?.l()?);
    let view = env.new_object(
        &class,
        "(Landroid/content/Context;Ldev/divergent/Scanner$Listener;)V",
        &[JValue::Object(android.as_obj()), JValue::Object(listener.as_obj())],
    )?;
    Ok((env.new_global_ref(view)?, listener))
}

/// Starts the camera once it may be used, asking for it the first time.
fn ask(context: ComponentContext, view: GlobalRef, gone: Arc<AtomicBool>) {
    crate::host::runtime().spawn(async move {
        let answer = permissions::request(&[CAMERA]).await;
        if gone.load(Ordering::SeqCst) {
            return;
        }
        match answer.as_deref() {
            Ok([Permission::Granted]) => {
                if let Err(error) = context.with_env(|env| env.call_method(&view, "allow", "()V", &[]).map(drop)) {
                    log::warn!("scanner: the camera didn't start: {error}");
                    state(&context, "unavailable");
                }
            }
            Ok(_) => state(&context, "denied"),
            Err(error) => {
                log::warn!("scanner: couldn't ask for the camera: {error}");
                state(&context, "unavailable");
            }
        }
    });
}

fn state(context: &ComponentContext, state: &str) {
    context.emit("state", serde_json::json!({ "state": state }));
}

/// A code held in view is reported once.
fn saw(context: &ComponentContext, last: &Mutex<String>, text: String) {
    let mut last = last.lock().unwrap_or_else(|e| e.into_inner());
    if *last == text {
        return;
    }
    if crate::qr::pairs(&text) {
        context.emit("code", serde_json::json!({ "text": text }));
    } else {
        context.emit("other", JsonValue::Null);
    }
    *last = text;
}

impl NativeComponent for CodeScanner {
    fn view(&self) -> &GlobalRef {
        &self.view
    }

    fn set_prop(&mut self, env: &mut JNIEnv<'_>, name: &str, value: Option<&JsonValue>) {
        if name != "label" {
            return;
        }
        let set = match value.and_then(|v| v.as_str()) {
            Some(text) => env.new_string(text).map(JObject::from),
            None => Ok(JObject::null()),
        }
        .and_then(|text| env.call_method(&self.view, "setContentDescription", "(Ljava/lang/CharSequence;)V", &[JValue::Object(&text)]));
        if let Err(error) = set {
            log::warn!("scanner: its label wasn't set: {error}");
        }
    }

    fn destroy(&mut self, env: &mut JNIEnv<'_>) {
        self.gone.store(true, Ordering::SeqCst);
        if let Err(error) = env.call_method(&self.view, "release", "()V", &[]) {
            log::warn!("scanner: the camera wasn't let go of: {error}");
        }
    }
}
