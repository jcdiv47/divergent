//! Where this device is (docs/architecture/capabilities.md "Location"), through NSH's location module. The system asks the
//! user the first time, and keeps their answer; nothing here stores a position.

use std::time::Duration;

use nsh_extra::location::{self, Authorization, LocationError, LocationRequest};
use serde_json::{Value as Json, json};

/// What the bots call it.
#[cfg_attr(not(tailcat), allow(dead_code))]
pub const TOOL: &str = "location_current";

/// Whether this build on this device can read a position, whatever the user allows.
#[cfg_attr(not(tailcat), allow(dead_code))]
pub fn available() -> bool {
    location::available()
}

/// How long the user has to answer the system's question, and how long a fix may take after that.
#[cfg_attr(not(tailcat), allow(dead_code))]
const ANSWER: Duration = Duration::from_secs(60);
#[cfg_attr(not(tailcat), allow(dead_code))]
const FIX: Duration = Duration::from_secs(15);

fn word(authorization: Authorization) -> &'static str {
    match authorization {
        Authorization::NotDetermined => "default",
        allowed if allowed.allows_reading() => "granted",
        _ => "denied",
    }
}

/// What the user allows now, without asking: `default` until they were asked (and again once an Allow Once is over),
/// `granted`, `denied`, or `unavailable` where the app can't read a position.
pub async fn access() -> &'static str {
    if location::available() { word(location::authorization().await) } else { "unavailable" }
}

/// `{ status: "granted", latitude, longitude, accuracy }`, or only the `status` that says why not. Without `ask`, the
/// system's question never comes up. What `location_current` answers with (docs/architecture/server.md "Device tools").
#[cfg_attr(not(tailcat), allow(dead_code))]
pub async fn current(ask: bool) -> Json {
    let mut status = access().await;
    if status == "default" && ask {
        status = match tokio::time::timeout(ANSWER, location::request_authorization()).await {
            Ok(Ok(answer)) => word(answer),
            Ok(Err(_)) => "unavailable",
            Err(_) => "default",
        };
    }
    if status != "granted" {
        return json!({ "status": status });
    }
    let mut request = LocationRequest::default();
    request.timeout = Some(FIX);
    match location::current(request).await {
        Ok(at) => json!({ "status": status, "latitude": at.latitude, "longitude": at.longitude, "accuracy": at.accuracy }),
        Err(error) => {
            log::info!("no location: {}", error.code);
            json!({ "status": if error.code == LocationError::DENIED { "denied" } else { "unavailable" } })
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use nsh_extra::location::{AuthorizationFuture, LocationBackend, LocationControl, LocationSink, Position, set_backend};

    use super::*;

    /// A device whose user answers `answer` when asked.
    struct Device {
        answer: Authorization,
        asked: AtomicBool,
    }
    struct Stopped;
    impl LocationControl for Stopped {
        fn stop(&mut self) {}
    }
    impl LocationBackend for Device {
        fn available(&self) -> bool {
            true
        }
        fn authorization(&self) -> AuthorizationFuture {
            let now = if self.asked.load(Ordering::SeqCst) { self.answer } else { Authorization::NotDetermined };
            Box::pin(async move { now })
        }
        fn request_authorization(&self) -> AuthorizationFuture {
            self.asked.store(true, Ordering::SeqCst);
            self.authorization()
        }
        fn start(&self, _request: LocationRequest, sink: LocationSink) -> Box<dyn LocationControl> {
            sink.position(Position::new(31.2, 121.5, 40.0, 0.0));
            Box::new(Stopped)
        }
    }

    // One test: the backend is the process's.
    #[tokio::test]
    async fn the_user_is_asked_only_when_a_run_may_and_their_answer_is_kept() {
        for (answer, status) in [(Authorization::WhenInUse, "granted"), (Authorization::Denied, "denied"), (Authorization::Restricted, "denied")] {
            let device = Arc::new(Device { answer, asked: AtomicBool::new(false) });
            set_backend(Some(device.clone()));
            assert_eq!(access().await, "default");
            assert_eq!(current(false).await, json!({ "status": "default" }));
            assert!(!device.asked.load(Ordering::SeqCst));
            let found = current(true).await;
            assert_eq!(found["status"], status);
            assert_eq!(found.get("latitude").is_some(), status == "granted");
            assert_eq!(access().await, status);
            // Answered once, a run that can't ask has it too.
            assert_eq!(current(false).await["status"], status);
        }
        set_backend(None);
        // A test runs in no packaged app, so there is nothing to ask for.
        assert_eq!(current(true).await, json!({ "status": "unavailable" }));
    }
}
