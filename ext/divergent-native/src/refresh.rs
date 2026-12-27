//! Background App Refresh on iPhone and iPad (docs/architecture/platforms.md "Background"): iOS wakes the app now and then,
//! or starts it when it was ended, and what this device shares ahead of time goes to the space anew. Started this way the
//! app has no window and its UI doesn't run, so the client of the space is started here.

use std::cell::RefCell;
use std::path::PathBuf;
use std::ptr::NonNull;
use std::time::Duration;

use block2::RcBlock;
use dispatch2::DispatchQueue;
use nsh_platform_ios::{ApplicationEvent, on_application_event};
use objc2::rc::Retained;
use objc2::{AnyThread, MainThreadMarker};
use objc2_background_tasks::{BGAppRefreshTaskRequest, BGTask, BGTaskScheduler};
use objc2_foundation::{NSDate, NSString, NSUserDefaults};

/// The task's name with iOS, which the app's Info.plist permits (Cargo.toml).
const TASK: &str = "dev.divergent.refresh";
/// The soonest the next refresh is asked for.
const SOONEST: Duration = Duration::from_secs(30 * 60);
/// iOS gives a refresh about 30 seconds.
const WITHIN: Duration = Duration::from_secs(20);
/// Where a start of the app notes its folder, for a refresh that has no UI to ask.
const FOLDER: &str = "dev.divergent.refresh";

thread_local! {
    /// The refresh iOS granted, until it is told it is over. Main thread.
    static GRANTED: RefCell<Option<Retained<BGTask>>> = const { RefCell::new(None) };
}

/// Takes the refreshes iOS grants, which has to be said before the app has launched. From the module's entry.
pub fn install() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if MainThreadMarker::new().is_none() {
        return;
    }
    ONCE.call_once(|| {
        on_application_event(|event| {
            if matches!(event, ApplicationEvent::Launched { .. }) {
                register();
            }
        })
    });
}

fn register() {
    let granted = RcBlock::new(|task: NonNull<BGTask>| {
        // SAFETY: the task iOS hands its handler, retained while it runs.
        let Some(task) = (unsafe { Retained::retain(task.as_ptr()) }) else { return };
        let expired = RcBlock::new(|| over(false));
        // SAFETY: a documented property; the handler runs on the main queue, as this one.
        unsafe { task.setExpirationHandler(Some(&expired)) };
        GRANTED.with(|granted| granted.replace(Some(task)));
        // Should iOS end the app meanwhile, the next one is asked for already.
        ask(true);
        std::thread::spawn(|| {
            let done = freshen();
            DispatchQueue::main().exec_async(move || over(done));
        });
    });
    // SAFETY: called while the app launches, with a handler for the main queue.
    let known = unsafe { BGTaskScheduler::sharedScheduler().registerForTaskWithIdentifier_usingQueue_launchHandler(&NSString::from_str(TASK), Some(DispatchQueue::main()), &granted) };
    if !known {
        log::warn!("refresh: iOS doesn't know {TASK}");
    }
}

/// Tells iOS the refresh is over, once.
fn over(done: bool) {
    if let Some(task) = GRANTED.with(RefCell::take) {
        // SAFETY: called once for a task, which `take` sees to.
        unsafe { task.setTaskCompletedWithSuccess(done) };
    }
}

fn freshen() -> bool {
    if crate::space::get().is_err() {
        let Some(folder) = noted() else { return false };
        crate::open_space(folder);
    }
    crate::space::get().is_ok_and(|space| space.freshen(WITHIN))
}

/// Asks iOS for a refresh from time to time, or takes that back. iOS decides whether and when one comes.
pub fn ask(on: bool) {
    let name = NSString::from_str(TASK);
    // SAFETY: documented methods, which any thread may call.
    unsafe {
        let scheduler = BGTaskScheduler::sharedScheduler();
        if !on {
            return scheduler.cancelTaskRequestWithIdentifier(&name);
        }
        let request = BGAppRefreshTaskRequest::initWithIdentifier(BGAppRefreshTaskRequest::alloc(), &name);
        request.setEarliestBeginDate(Some(&NSDate::dateWithTimeIntervalSinceNow(SOONEST.as_secs_f64())));
        // Turned off in iOS's settings, or on the Simulator, which has none.
        if let Err(error) = scheduler.submitTaskRequest_error(&request) {
            log::info!("refresh: not asked for: {error}");
        }
    }
}

/// The UI started the client on `folder`: a refresh without a UI finds it there.
pub fn started(folder: &std::path::Path) {
    // The app's own folder has another name after an update: only what is inside it stays.
    if let Ok(inside) = folder.strip_prefix(crate::home()) {
        // SAFETY: a string, which defaults may hold.
        unsafe { NSUserDefaults::standardUserDefaults().setObject_forKey(Some(&NSString::from_str(&inside.to_string_lossy())), &NSString::from_str(FOLDER)) };
    }
}

fn noted() -> Option<PathBuf> {
    let inside = NSUserDefaults::standardUserDefaults().stringForKey(&NSString::from_str(FOLDER))?.to_string();
    Some(crate::home().join(inside))
}
