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
    apple::zone_offset_seconds(&zone, epoch_ms).map(|s| s as f64 / 60.0).unwrap_or(0.0)
}

/// Whether this device knows the IANA time zone `zone`.
pub fn zone_known(zone: &str) -> bool {
    !zone.is_empty() && apple::zone_offset_seconds(zone, 0.0).is_some()
}

/// The device's IANA time zone name.
pub fn local_time_zone() -> String {
    apple::local_zone().unwrap_or_else(|| "UTC".into())
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod apple {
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

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
mod apple {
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
        _ => {
            let _ = args;
            Err(format!("unavailable: this device has no {name}"))
        }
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
