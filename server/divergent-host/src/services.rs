//! What the machine or device the host runs on does for the agent: time zones for the `Intl` polyfill, and `hostCall`,
//! which answers device tools. The host knows no device itself: whoever runs it may give it a [`Device`]. Device tools
//! decide no policy: the agent's gate already approved the call.

use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::{OnceLock, mpsc};

use rquickjs::{Ctx, Function, Object};
use serde_json::{Value as Json, json};

use super::{Job, call_js, runtime, zones};

/// What a device tool answers, in its own time.
pub type Answer = Pin<Box<dyn Future<Output = Result<Json, String>> + Send>>;

/// What the device around the host offers. Everything has an answer for a machine that offers nothing, as a server.
pub trait Device: Send + Sync {
    /// Runs the device tool `name` (`location.current`), or `None` when this device has no such tool.
    fn call(&self, _name: &str, _args: Json) -> Option<Answer> {
        None
    }

    /// Moves a file or folder to the system's Trash. False leaves it where it is: there is no Trash, or it failed.
    fn trash(&self, _path: &Path) -> bool {
        false
    }

    /// Seconds east of UTC in `zone` (an IANA name, or `""` for the device's) at `epoch_ms`; `None` for one the system
    /// doesn't know.
    fn zone_offset_seconds(&self, zone: &str, epoch_ms: f64) -> Option<i64> {
        zones::offset_seconds(zone, epoch_ms)
    }

    /// The IANA name of the device's time zone.
    fn local_zone(&self) -> Option<String> {
        zones::local()
    }
}

struct Nothing;
impl Device for Nothing {}

static DEVICE: OnceLock<Box<dyn Device>> = OnceLock::new();

/// Gives this process its device, once: a later one is ignored.
pub fn use_device(device: impl Device + 'static) {
    let _ = DEVICE.set(Box::new(device));
}

pub(crate) fn device() -> &'static dyn Device {
    DEVICE.get().map_or(&Nothing, |device| &**device)
}

/// Minutes east of UTC for `zone` at `epoch_ms` (an IANA name, or `""` for
/// the device's zone).
pub fn zone_offset_minutes(zone: String, epoch_ms: f64) -> f64 {
    device().zone_offset_seconds(&zone, epoch_ms).map(|s| s as f64 / 60.0).unwrap_or(0.0)
}

/// Whether this device knows the IANA time zone `zone`.
pub fn zone_known(zone: &str) -> bool {
    !zone.is_empty() && device().zone_offset_seconds(zone, 0.0).is_some()
}

/// The device's IANA time zone name.
pub fn local_time_zone() -> String {
    device().local_zone().unwrap_or_else(|| "UTC".into())
}

async fn dispatch(name: String, args: Json) -> Result<Json, String> {
    match name.as_str() {
        "device.info" => Ok(json!({
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
        })),
        "network.online" => Ok(json!(true)),
        _ => match device().call(&name, args) {
            Some(answer) => answer.await,
            None => Err(format!("unavailable: this device has no {name}")),
        },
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
