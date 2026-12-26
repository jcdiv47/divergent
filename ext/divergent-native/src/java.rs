//! The app's own Java classes (`android/src`), called from Rust.

use nsh::jni::JNIEnv;
use nsh::jni::errors::Result;
use nsh::jni::objects::{JClass, JObject, JValue};

/// Runs `f` with the app's context and one of its own classes.
pub fn with_class<R>(name: &str, f: impl FnOnce(&mut JNIEnv<'_>, &JObject<'_>, &JClass<'_>) -> Result<R>) -> Result<R> {
    nsh::with_env(|env| {
        // SAFETY: the application context NSH keeps for the life of the process.
        let app = unsafe { JObject::from_raw(ndk_context::android_context().context().cast()) };
        // A thread Rust started finds only the system's classes by name.
        let loader = env.call_method(&app, "getClassLoader", "()Ljava/lang/ClassLoader;", &[])?.l()?;
        let name = env.new_string(name)?;
        let class = JClass::from(env.call_method(&loader, "loadClass", "(Ljava/lang/String;)Ljava/lang/Class;", &[JValue::Object(&name)])?.l()?);
        f(env, &app, &class)
    })
}
