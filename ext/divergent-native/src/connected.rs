//! Staying connected on Android, for notifications while the app is closed (`android/src/dev/divergent/Connected.java`):
//! starting and ending the service, and whether the system lets it go on while the phone lies still.

use nsh::jni::errors::Result;
use nsh::jni::objects::{JString, JValue};

use crate::java::with_class;
use crate::reason::text;

const CLASS: &str = "dev.divergent.Connected";

fn or_warn<T: Default>(done: Result<T>) -> T {
    done.unwrap_or_else(|error| {
        log::warn!("staying connected: Android refused: {error}");
        T::default()
    })
}

/// Starts it with the app's texts, or ends it.
pub fn run(on: bool) {
    let Some(folder) = crate::secrets::folder().filter(|_| on) else {
        return or_warn(with_class(CLASS, |env, app, class| env.call_static_method(class, "stop", "(Landroid/content/Context;)V", &[JValue::Object(app)]).map(drop)));
    };
    crate::reason::keep_language(folder);
    let texts = [folder.to_string_lossy().into_owned(), text("notifications.channel.connected"), text("notifications.connected.title"), text("notifications.connected.away"), text("notifications.connected.detail")];
    or_warn(with_class(CLASS, |env, app, class| {
        let mut given: Vec<JString<'_>> = Vec::new();
        for text in &texts {
            given.push(env.new_string(text)?);
        }
        let mut arguments = vec![JValue::Object(app)];
        arguments.extend(given.iter().map(|text| JValue::Object(text)));
        let signature = format!("(Landroid/content/Context;{})Z", "Ljava/lang/String;".repeat(5));
        env.call_static_method(class, "start", signature, &arguments)?.z().map(drop)
    }));
}

pub fn unrestricted() -> bool {
    or_warn(with_class(CLASS, |env, app, class| env.call_static_method(class, "unrestricted", "(Landroid/content/Context;)Z", &[JValue::Object(app)])?.z()))
}

pub fn ask() {
    or_warn(with_class(CLASS, |env, app, class| env.call_static_method(class, "ask", "(Landroid/content/Context;)V", &[JValue::Object(app)]).map(drop)));
}
