//! The device's own services for the agent: time zones for the `Intl`
//! polyfill, and `hostCall`, which answers device tools in process. Device
//! tools decide no policy: the agent's gate already approved the call.

use std::sync::mpsc;

use rquickjs::{Ctx, Function, Object};
use serde_json::{Value as Json, json};

use super::{Job, call_js, runtime};

/// Minutes east of UTC for `zone` at `epoch_ms` (an IANA name, or `""` for
/// the device's zone).
pub fn zone_offset_minutes(zone: String, epoch_ms: f64) -> f64 {
    zones::zone_offset_seconds(&zone, epoch_ms).map(|s| s as f64 / 60.0).unwrap_or(0.0)
}

/// Whether this device knows the IANA time zone `zone`.
pub fn zone_known(zone: &str) -> bool {
    !zone.is_empty() && zones::zone_offset_seconds(zone, 0.0).is_some()
}

/// The device's IANA time zone name.
pub fn local_time_zone() -> String {
    zones::local_zone().unwrap_or_else(|| "UTC".into())
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod zones {
    use objc2_foundation::{NSDate, NSString, NSTimeZone};

    pub fn zone_offset_seconds(zone: &str, epoch_ms: f64) -> Option<isize> {
        let tz = if zone.is_empty() {
            NSTimeZone::localTimeZone()
        } else {
            NSTimeZone::timeZoneWithName(&NSString::from_str(zone))?
        };
        let date = NSDate::dateWithTimeIntervalSince1970(epoch_ms / 1000.0);
        Some(tz.secondsFromGMTForDate(&date))
    }

    pub fn local_zone() -> Option<String> {
        Some(NSTimeZone::localTimeZone().name().to_string())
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

#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "android")))]
mod zones {
    pub fn zone_offset_seconds(_zone: &str, _epoch_ms: f64) -> Option<isize> {
        None
    }
    pub fn local_zone() -> Option<String> {
        None
    }
}

async fn dispatch(name: String, args: Json) -> Result<Json, String> {
    match name.as_str() {
        "device.info" => Ok(json!({
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
        })),
        "network.online" => Ok(json!(true)),
        "location.current" => Ok(crate::location::current(args["ask"] == true).await),
        _ => Err(format!("unavailable: this device has no {name}")),
    }
}

pub fn install<'js>(ctx: &Ctx<'js>, native: &Object<'js>, sender: mpsc::Sender<Job>) -> rquickjs::Result<()> {
    native.set(
        "hostCall",
        Function::new(ctx.clone(), move |id: u32, name: String, json: String| {
            let sender = sender.clone();
            let args: Json = serde_json::from_str(&json).unwrap_or(Json::Null);
            runtime().spawn(async move {
                let result = dispatch(name, args).await;
                let _ = sender.send(Box::new(move |ctx| match result {
                    Ok(value) => call_js(&ctx, "__piHost", "hostResult", (id, true, value.to_string())),
                    Err(message) => call_js(&ctx, "__piHost", "hostResult", (id, false, message)),
                }));
            });
        })?,
    )?;
    native.set("networkOnline", Function::new(ctx.clone(), || true)?)?;
    Ok(())
}
