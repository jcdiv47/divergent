//! What this device does for the agent the app runs ([`divergent_host::services::Device`]): its position, the system's
//! Trash, and on Android the time zones, which only the app can ask Java for.

use divergent_host::services::{Answer, Device};
use serde_json::Value as Json;

/// Gives the host this device, before anything asks it for a time zone.
pub fn install() {
    divergent_host::services::use_device(ThisDevice);
}

struct ThisDevice;

impl Device for ThisDevice {
    fn call(&self, name: &str, args: Json) -> Option<Answer> {
        match name {
            "location.current" => Some(Box::pin(async move { Ok(crate::location::current(args["ask"] == true).await) })),
            _ => None,
        }
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn trash(&self, path: &std::path::Path) -> bool {
        trash(path)
    }

    #[cfg(target_os = "android")]
    fn zone_offset_seconds(&self, zone: &str, epoch_ms: f64) -> Option<i64> {
        zones::zone_offset_seconds(zone, epoch_ms).map(|seconds| seconds as i64)
    }

    #[cfg(target_os = "android")]
    fn local_zone(&self) -> Option<String> {
        zones::local_zone()
    }
}

/// Moves `path` to the system Trash (the Finder's on the Mac, Recently Deleted in Files on iPhone and iPad).
#[cfg(any(target_os = "macos", target_os = "ios"))]
fn trash(path: &std::path::Path) -> bool {
    use objc2_foundation::{NSFileManager, NSString, NSURL};
    let url = NSURL::fileURLWithPath(&NSString::from_str(&path.display().to_string()));
    match NSFileManager::defaultManager().trashItemAtURL_resultingItemURL_error(&url, None) {
        Ok(()) => true,
        Err(error) => {
            log::warn!("vault: couldn't move {} to the Trash: {}", path.display(), error.localizedDescription());
            false
        }
    }
}

/// The system's time zone database through `java.time`.
#[cfg(target_os = "android")]
mod zones {
    use nsh::jni::JNIEnv;
    use nsh::jni::errors::Result;
    use nsh::jni::objects::{JObject, JString, JValue};

    fn zone_id<'a>(env: &mut JNIEnv<'a>, zone: &str) -> Result<JObject<'a>> {
        if zone.is_empty() {
            return env.call_static_method("java/time/ZoneId", "systemDefault", "()Ljava/time/ZoneId;", &[])?.l();
        }
        let name = env.new_string(zone)?;
        env.call_static_method("java/time/ZoneId", "of", "(Ljava/lang/String;)Ljava/time/ZoneId;", &[JValue::Object(&name)])?.l()
    }

    /// `None` for a zone the system doesn't know, for which `ZoneId.of` throws.
    pub fn zone_offset_seconds(zone: &str, epoch_ms: f64) -> Option<isize> {
        nsh::with_env(|env| {
            let zone = zone_id(env, zone)?;
            let rules = env.call_method(&zone, "getRules", "()Ljava/time/zone/ZoneRules;", &[])?.l()?;
            let instant = env
                .call_static_method("java/time/Instant", "ofEpochMilli", "(J)Ljava/time/Instant;", &[JValue::Long(epoch_ms as i64)])?
                .l()?;
            let offset = env
                .call_method(&rules, "getOffset", "(Ljava/time/Instant;)Ljava/time/ZoneOffset;", &[JValue::Object(&instant)])?
                .l()?;
            env.call_method(&offset, "getTotalSeconds", "()I", &[])?.i()
        })
        .ok()
        .map(|seconds| seconds as isize)
    }

    pub fn local_zone() -> Option<String> {
        nsh::with_env(|env| {
            let zone = zone_id(env, "")?;
            let id = JString::from(env.call_method(&zone, "getId", "()Ljava/lang/String;", &[])?.l()?);
            Ok(String::from(env.get_string(&id)?))
        })
        .ok()
    }
}
