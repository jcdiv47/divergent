//! A run that goes on after you leave the app on iPhone and iPad (docs/architecture/app.md "In the background"): iOS
//! suspends an app about a second after it left the screen, unless a background task of UIKit's asks for longer, which
//! gives it about 30 s. Android's is a service (reminders.rs).

use std::cell::Cell;
use std::time::Duration;

use block2::RcBlock;
use dispatch2::{DispatchQueue, DispatchTime};
use objc2::MainThreadMarker;
use objc2_foundation::NSString;
use objc2_ui_kit::{UIApplication, UIBackgroundTaskIdentifier, UIBackgroundTaskInvalid};

/// How long the app is kept once nothing works any more: the notification of what was done is yet to be posted, and a
/// bot takes up its worker's report a moment after the worker is done.
const LINGER: Duration = Duration::from_secs(2);

thread_local! {
    /// The background task held now. Main thread.
    static HELD: Cell<Option<UIBackgroundTaskIdentifier>> = const { Cell::new(None) };
    /// Counts what was asked, so an end that waits is off once the app is to be kept again. Main thread.
    static ASKED: Cell<u64> = const { Cell::new(0) };
}

/// Keeps the app running while it is off the screen, or no longer.
pub fn keep_working(on: bool) {
    DispatchQueue::main().exec_async(move || {
        let asked = ASKED.get() + 1;
        ASKED.set(asked);
        if on {
            begin();
        } else if HELD.get().is_some() {
            let when = DispatchTime::try_from(LINGER).unwrap_or(DispatchTime::NOW);
            let _ = DispatchQueue::main().after(when, move || {
                if ASKED.get() == asked {
                    end();
                }
            });
        }
    });
}

fn begin() {
    let Some(main) = MainThreadMarker::new() else { return };
    if HELD.get().is_some() {
        return;
    }
    // iOS ends an app that still holds its task when the time is up. The run stops where it is and goes on when the app
    // next runs.
    let expired = RcBlock::new(|| {
        log::info!("background: iOS's time is up");
        end();
    });
    let task = UIApplication::sharedApplication(main).beginBackgroundTaskWithName_expirationHandler(Some(&NSString::from_str("divergent.working")), Some(&expired));
    // SAFETY: a constant of UIKit's.
    if task == unsafe { UIBackgroundTaskInvalid } {
        log::warn!("background: iOS gives no time");
    } else {
        HELD.set(Some(task));
    }
}

fn end() {
    if let (Some(main), Some(task)) = (MainThreadMarker::new(), HELD.take()) {
        UIApplication::sharedApplication(main).endBackgroundTask(task);
    }
}
