//! Background App Refresh on iPhone and iPad (docs/architecture/host.md "In the background"): iOS wakes the app now and
//! then, or starts it when it was ended, and the routines that came due catch up. Started this way the app has no window
//! and its UI doesn't run, so the agent is started here, and what it notifies of is shown here, until the app is opened.

/// A Markdown text in plain words on one line, as a notification shows it.
#[cfg_attr(not(target_os = "ios"), allow(dead_code))]
fn plain(markdown: &str) -> String {
    let lines = markdown.lines().map(|line| {
        let line = line.trim_start_matches([' ', '\t', '>', '#']);
        let line = line.strip_prefix(['-', '*', '+']).filter(|rest| rest.starts_with(' ')).unwrap_or(line);
        line.replace("**", "").replace("__", "").replace('`', "")
    });
    lines.flat_map(|line| line.split_whitespace().map(str::to_owned).collect::<Vec<_>>()).collect::<Vec<_>>().join(" ")
}

#[cfg(target_os = "ios")]
pub use ios::{ask, install, language, started, takes};

#[cfg(target_os = "ios")]
mod ios {
    use std::cell::RefCell;
    use std::path::{Path, PathBuf};
    use std::ptr::NonNull;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use block2::RcBlock;
    use dispatch2::DispatchQueue;
    use nsh_platform_ios::{ApplicationEvent, on_application_event};
    use objc2::rc::Retained;
    use objc2::{AnyThread, MainThreadMarker};
    use objc2_background_tasks::{BGAppRefreshTaskRequest, BGTask, BGTaskScheduler};
    use objc2_foundation::{NSDate, NSString, NSUserDefaults};
    use serde_json::{Value, json};
    use tokio::sync::oneshot;

    use crate::{host, reason, reminders};

    /// The task's name with iOS, which the app's Info.plist permits (Cargo.toml).
    const TASK: &str = "dev.divergent.refresh";
    /// The soonest the next refresh is asked for.
    const SOONEST: Duration = Duration::from_secs(30 * 60);
    /// How long the app is kept once nothing is due any more, for the last notification to be posted.
    const LINGER: Duration = Duration::from_secs(1);
    /// Where a start of the app notes, for a refresh that has no UI to ask, the agent's folder and kind and the language.
    const NOTE: &str = "dev.divergent.refresh";

    /// The UI runs, and shows what the agent notifies of.
    static UI: AtomicBool = AtomicBool::new(false);
    /// Who waits for the agent to have caught up: the request's id and where its answer goes.
    static WAITING: Mutex<Option<(String, oneshot::Sender<Value>)>> = Mutex::new(None);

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
            begin();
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

    /// Lets the agent catch up: what came due runs, and the next refresh is asked for.
    fn begin() {
        // Should iOS end the app meanwhile, another refresh is asked for already.
        request(Some(0.0));
        host::runtime().spawn(async {
            let caught_up = catch_up().await;
            if let Some(next) = &caught_up {
                request(next["next"].as_f64());
            }
            tokio::time::sleep(LINGER).await;
            DispatchQueue::main().exec_async(move || over(caught_up.is_some()));
        });
    }

    /// Resolves once nothing is due or running, with when something will be next. None without an agent to ask.
    async fn catch_up() -> Option<Value> {
        if !crate::running() {
            let note = noted();
            let data = note["data"].as_str()?;
            let started = crate::start_agent(&home().join(data), json!({ "kind": note["kind"] }));
            if let Err(error) = started {
                log::warn!("refresh: the agent didn't start: {error}");
                return None;
            }
            reason::set_language(note["language"].as_str().unwrap_or_default());
            // Without it the agent keeps what it shows, and what it notifies of, to itself.
            crate::Agent::send(json!({ "type": "hello" }).to_string()).ok()?;
        }
        let id = format!("refresh-{}", crate::now_ms());
        let (sender, answer) = oneshot::channel();
        *WAITING.lock().unwrap() = Some((id.clone(), sender));
        crate::Agent::send(json!({ "type": "catch-up", "requestId": id }).to_string()).ok()?;
        answer.await.ok()
    }

    /// Whether `message` of the agent's goes no further: the answer to a refresh, and everything while no UI runs. What
    /// it notifies of is shown then; the rest the UI hears when it says hello.
    pub fn takes(message: &str) -> bool {
        let ui = UI.load(Ordering::SeqCst);
        let answer = message.contains("\"refresh-");
        if ui && !answer {
            return false;
        }
        if !answer && !message.contains("\"notify\"") {
            return true;
        }
        let Ok(message) = serde_json::from_str::<Value>(message) else { return !ui };
        if message["type"] == "reply" {
            let mut waiting = WAITING.lock().unwrap();
            if waiting.as_ref().is_some_and(|(id, _)| message["requestId"] == id.as_str()) {
                if let Some((_, sender)) = waiting.take() {
                    let _ = sender.send(message["result"].clone());
                }
                return true;
            }
        } else if message["type"] == "notify" && !ui {
            notify(&message);
        }
        !ui
    }

    fn notify(message: &Value) {
        let kind = message["kind"].as_str().unwrap_or("answer");
        // iOS shows a reminder itself, from the mirror.
        if kind == "reminder" {
            return;
        }
        let bot = message["botId"].as_str().unwrap_or_default();
        let body = reason::said(&message["body"]);
        let alert = reminders::Alert {
            id: format!("{kind}:{bot}:{}", crate::now_ms()),
            at: 0.0,
            title: reason::said(&message["title"]),
            body: if matches!(kind, "answer" | "routine") { super::plain(&body) } else { body },
            bot: bot.to_owned(),
        };
        reminders::show(&alert, kind == "routine");
    }

    /// Asks iOS for a refresh once something is due at `next` (ms since the epoch), or takes back what was asked for when
    /// nothing will be. iOS decides whether and when it comes.
    pub fn ask(next: Option<f64>) {
        request(next);
    }

    fn request(next: Option<f64>) {
        let name = NSString::from_str(TASK);
        // SAFETY: documented methods, which any thread may call.
        unsafe {
            let scheduler = BGTaskScheduler::sharedScheduler();
            let Some(next) = next else { return scheduler.cancelTaskRequestWithIdentifier(&name) };
            let wait = ((next - crate::now_ms() as f64) / 1000.0).max(SOONEST.as_secs_f64());
            let request = BGAppRefreshTaskRequest::initWithIdentifier(BGAppRefreshTaskRequest::alloc(), &name);
            request.setEarliestBeginDate(Some(&NSDate::dateWithTimeIntervalSinceNow(wait)));
            // Turned off in iOS's settings, or on the Simulator, which has none.
            if let Err(error) = scheduler.submitTaskRequest_error(&request) {
                log::info!("refresh: not asked for: {error}");
            }
        }
    }

    /// The UI started the agent, whose data is in `data`: a refresh without a UI finds it there.
    pub fn started(data: &Path, kind: &str) {
        UI.store(true, Ordering::SeqCst);
        // The app's folder has another name after an update: only what is inside it stays.
        if let Ok(data) = data.strip_prefix(home()) {
            note(&[("data", &data.to_string_lossy()), ("kind", kind)]);
        }
    }

    /// The language the app shows.
    pub fn language(language: &str) {
        note(&[("language", language)]);
    }

    fn home() -> PathBuf {
        crate::home()
    }

    fn noted() -> Value {
        let text = NSUserDefaults::standardUserDefaults().stringForKey(&NSString::from_str(NOTE));
        text.and_then(|text| serde_json::from_str(&text.to_string()).ok()).unwrap_or_else(|| json!({}))
    }

    fn note(values: &[(&str, &str)]) {
        let mut noted = noted();
        for (key, value) in values {
            noted[*key] = json!(value);
        }
        // SAFETY: a string, which defaults may hold.
        unsafe { NSUserDefaults::standardUserDefaults().setObject_forKey(Some(&NSString::from_str(&noted.to_string())), &NSString::from_str(NOTE)) };
    }
}

#[cfg(test)]
mod tests {
    use super::plain;

    #[test]
    fn a_notification_shows_markdown_as_plain_words() {
        assert_eq!(plain("## Today\n\n- **Rain** until `noon`\n- 5 * 3 stays"), "Today Rain until noon 5 * 3 stays");
        assert_eq!(plain("> snake_case and *one* star"), "snake_case and *one* star");
    }
}
