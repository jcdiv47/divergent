//! The reminder mirror on phones and tablets (docs/architecture/server.md "Reminders"): upcoming reminders are scheduled
//! with the system, as local notifications on iPhone and iPad and as alarms on Android, so they fire while the app is
//! suspended. Each call replaces the whole mirror, so a changed reminder is rescheduled and a deleted one cancelled. The
//! Mac's agent fires reminders itself.

/// One reminder alert to schedule: its stable id, when (ms since the epoch), title and text, and the bot it is from.
#[cfg_attr(not(any(target_os = "ios", target_os = "android")), allow(dead_code))]
pub struct Alert {
    pub id: String,
    pub at: f64,
    pub title: String,
    pub body: String,
    /// Whose Thread it opens.
    pub bot: String,
}

/// The most reminders mirrored at once.
#[cfg_attr(not(any(target_os = "ios", target_os = "android")), allow(dead_code))]
const MOST: usize = 48;

/// What a reminder's notification says its bot under, for the press that opens it.
#[cfg(any(target_os = "ios", target_os = "android"))]
const BOT: &str = "dev.divergent.bot";

#[cfg(target_os = "ios")]
pub fn mirror(alerts: Vec<Alert>, _channel: &str) -> usize {
    use objc2_foundation::NSString;
    use objc2_user_notifications::{UNNotificationRequest, UNTimeIntervalNotificationTrigger, UNUserNotificationCenter};
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as f64).unwrap_or(0.0);
    let center = UNUserNotificationCenter::currentNotificationCenter();
    center.removeAllPendingNotificationRequests();
    let mut scheduled = 0;
    for alert in alerts.into_iter().take(MOST) {
        let seconds = (alert.at - now) / 1000.0;
        if seconds < 1.0 {
            continue;
        }
        let content = content(&alert, false);
        let trigger = UNTimeIntervalNotificationTrigger::triggerWithTimeInterval_repeats(seconds, false);
        let request = UNNotificationRequest::requestWithIdentifier_content_trigger(
            &NSString::from_str(&format!("divergent-reminder:{}", alert.id)),
            &content,
            Some(&trigger),
        );
        center.addNotificationRequest_withCompletionHandler(&request, None);
        scheduled += 1;
    }
    scheduled
}

/// What a notification says, and the bot whose Thread pressing it opens.
#[cfg(target_os = "ios")]
fn content(alert: &Alert, quiet: bool) -> objc2::rc::Retained<objc2_user_notifications::UNMutableNotificationContent> {
    use objc2_foundation::{NSDictionary, NSString};
    use objc2_user_notifications::{UNMutableNotificationContent, UNNotificationSound};
    let content = UNMutableNotificationContent::new();
    content.setTitle(&NSString::from_str(&alert.title));
    content.setBody(&NSString::from_str(&alert.body));
    if !quiet {
        content.setSound(Some(&UNNotificationSound::defaultSound()));
    }
    let from = NSDictionary::from_slices(&[&*NSString::from_str(BOT)], &[&*NSString::from_str(&alert.bot)]);
    // SAFETY: strings only, which a property list may hold.
    unsafe { content.setUserInfo(from.cast_unchecked()) };
    content
}

/// Shows a notification now, where no UI runs to do it. iOS shows none while notifications are off.
#[cfg(target_os = "ios")]
pub fn show(alert: &Alert, quiet: bool) {
    use objc2_foundation::NSString;
    use objc2_user_notifications::{UNNotificationRequest, UNUserNotificationCenter};
    let request = UNNotificationRequest::requestWithIdentifier_content_trigger(&NSString::from_str(&alert.id), &content(alert, quiet), None);
    UNUserNotificationCenter::currentNotificationCenter().addNotificationRequest_withCompletionHandler(&request, None);
}

/// Calls `opened` with the bot a pressed notification of the native module's is from, the one that started the app
/// included: iOS tells NSH's own `press` listeners only of what NSH showed. On the main thread.
#[cfg(target_os = "ios")]
pub fn on_open(opened: impl Fn(&str) + 'static) {
    use nsh_platform_apple::notifications::{ForeignNotification, ForeignNotificationHandler, set_foreign_handler};

    struct Opened<F>(F);

    impl<F: Fn(&str)> ForeignNotificationHandler for Opened<F> {
        fn pressed(&self, notification: &ForeignNotification) {
            if let Some(bot) = notification.user_info[BOT].as_str() {
                (self.0)(bot);
            }
        }
    }

    set_foreign_handler(Opened(opened));
}

#[cfg(target_os = "android")]
pub use android::{clear, keep_working, mirror, on_open, show};

/// Android's half is Java (`android/src`), since only a class of the app's own can be started by an alarm.
#[cfg(target_os = "android")]
mod android {
    use nsh::jni::JNIEnv;
    use nsh::jni::errors::Result;
    use nsh::jni::objects::{JClass, JObject, JString, JValue};
    use nsh::notifications::{ForeignNotification, ForeignNotificationHandler, set_foreign_handler};

    use super::{Alert, BOT, MOST};

    fn alerts<R>(f: impl FnOnce(&mut JNIEnv<'_>, &JObject<'_>, &JClass<'_>) -> Result<R>) -> Result<R> {
        with_class("dev.divergent.Alerts", f)
    }

    /// Runs `f` with the app's context and one of its own classes.
    fn with_class<R>(name: &str, f: impl FnOnce(&mut JNIEnv<'_>, &JObject<'_>, &JClass<'_>) -> Result<R>) -> Result<R> {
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

    /// Sets an alarm for each reminder, which shows it in the channel named `channel` whether or not the app runs.
    pub fn mirror(alerts_to_come: Vec<Alert>, channel: &str) -> usize {
        let list: Vec<_> = alerts_to_come
            .into_iter()
            .take(MOST)
            .map(|a| serde_json::json!({ "id": a.id, "at": a.at as i64, "title": a.title, "body": a.body, "bot": a.bot }))
            .collect();
        let set = alerts(|env, app, class| {
            let list = env.new_string(serde_json::Value::from(list).to_string())?;
            let channel = env.new_string(channel)?;
            let arguments = [JValue::Object(app), JValue::Object(&list), JValue::Object(&channel)];
            env.call_static_method(class, "mirror", "(Landroid/content/Context;Ljava/lang/String;Ljava/lang/String;)I", &arguments)?.i()
        });
        match set {
            Ok(count) => count.max(0) as usize,
            Err(error) => {
                log::warn!("reminders: Android didn't take them: {error}");
                0
            }
        }
    }

    /// Shows the notification of `[id, title, body, bot, channel, what the system's settings call the channel, priority]`
    /// and says whether it shows.
    pub fn show(alert: [&str; 7]) -> bool {
        let shown = alerts(|env, app, class| {
            let mut texts: Vec<JString<'_>> = Vec::new();
            for text in alert {
                texts.push(env.new_string(text)?);
            }
            let mut arguments = vec![JValue::Object(app)];
            arguments.extend(texts.iter().map(|text| JValue::Object(text)));
            let signature = format!("(Landroid/content/Context;{})Z", "Ljava/lang/String;".repeat(7));
            env.call_static_method(class, "show", signature, &arguments)?.z()
        });
        shown.unwrap_or_else(|error| {
            log::warn!("notifications: Android didn't take one: {error}");
            false
        })
    }

    /// Keeps the app running after it left the screen, for `(title, text, bot, channel name)` of the notification that says
    /// so, or with `None` no longer.
    pub fn keep_working(notice: Option<[&str; 4]>) -> bool {
        let done = with_class("dev.divergent.Working", |env, app, class| {
            let Some(notice) = notice else {
                env.call_static_method(class, "stop", "()V", &[])?;
                return Ok(false);
            };
            let mut texts: Vec<JString<'_>> = Vec::new();
            for text in notice {
                texts.push(env.new_string(text)?);
            }
            let mut arguments = vec![JValue::Object(app)];
            arguments.extend(texts.iter().map(|text| JValue::Object(text)));
            let signature = format!("(Landroid/content/Context;{})Z", "Ljava/lang/String;".repeat(4));
            env.call_static_method(class, "start", signature, &arguments)?.z()
        });
        done.unwrap_or_else(|error| {
            log::warn!("background: Android refused: {error}");
            false
        })
    }

    /// Takes away the notifications `bot` has showing.
    pub fn clear(bot: &str) {
        let cleared = alerts(|env, app, class| {
            let bot = env.new_string(bot)?;
            env.call_static_method(class, "clear", "(Landroid/content/Context;Ljava/lang/String;)V", &[JValue::Object(app), JValue::Object(&bot)]).map(drop)
        });
        if let Err(error) = cleared {
            log::warn!("notifications: Android kept the bot's: {error}");
        }
    }

    struct Opened<F>(F);

    impl<F: Fn(&str)> ForeignNotificationHandler for Opened<F> {
        fn pressed(&self, notification: &ForeignNotification) {
            if let Some(bot) = notification.extras[BOT].as_str() {
                (self.0)(bot);
            }
        }
    }

    /// Calls `opened` with the bot a pressed notification is from, the one that started the app included. On the UI
    /// thread.
    pub fn on_open(opened: impl Fn(&str) + 'static) {
        set_foreign_handler(Opened(opened));
    }
}

#[cfg(not(any(target_os = "ios", target_os = "android")))]
pub fn mirror(_alerts: Vec<Alert>, _channel: &str) -> usize {
    0
}
