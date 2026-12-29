//! Notifications through Apple while the app isn't open (docs/architecture/devices.md "Notifications"). The relay is told
//! where Apple reaches this device, and the Notification Service extension (`ios/NotificationService`) is given what opens
//! them: the notification key, and not the secret this device collects with. When the app opens it collects what the relay
//! held meanwhile, which says what was seen on another device.

use std::collections::{HashMap, HashSet};

use serde_json::Value;

/// Which notifications can go: those of each bot whose latest word is that it was seen, but for the items that came
/// after that.
#[cfg_attr(not(target_os = "ios"), allow(dead_code))]
fn seen(held: &[Value]) -> HashMap<String, HashSet<String>> {
    let mut seen: HashMap<String, HashSet<String>> = HashMap::new();
    for notice in held {
        let text = |key: &str| notice[key].as_str().unwrap_or_default().to_owned();
        if notice["kind"] == "seen" {
            seen.insert(text("botId"), HashSet::new());
        } else if let Some(since) = seen.get_mut(&text("botId")) {
            since.insert(text("id"));
        }
    }
    seen
}

/// Whether Apple's service for development builds reaches this app, as its provisioning profile says. One from the App
/// Store carries none.
#[cfg_attr(not(target_os = "ios"), allow(dead_code))]
fn is_sandbox(profile: &[u8]) -> bool {
    // The profile is a signed message with the property list in it as it is.
    let text = String::from_utf8_lossy(profile);
    let Some((_, after)) = text.split_once("<key>aps-environment</key>") else { return false };
    after.trim_start().starts_with("<string>development</string>")
}

#[cfg(target_os = "ios")]
pub use ios::{clear, follow, install, language_changed};

#[cfg(target_os = "ios")]
mod ios {
    use std::collections::HashSet;
    use std::ptr::NonNull;
    use std::sync::{Condvar, Mutex};
    use std::time::Duration;

    use block2::RcBlock;
    use dispatch2::DispatchQueue;
    use nsh_platform_ios::{ApplicationEvent, on_application_event};
    use objc2::MainThreadMarker;
    use objc2_foundation::{NSArray, NSBundle, NSString};
    use objc2_ui_kit::UIApplication;
    use objc2_user_notifications::{UNNotification, UNUserNotificationCenter};
    use serde_json::json;

    use crate::space::collect::{self, Place};

    const GROUP: &str = "group.dev.divergent.app";
    const TRIES: u32 = 7;

    #[derive(Default)]
    struct State {
        /// Where Apple reaches this app, once it said so.
        token: Option<String>,
        place: Option<Place>,
        /// Counts what was wanted, so that an earlier try ends.
        wanted: u64,
    }

    static STATE: Mutex<State> = Mutex::new(State { token: None, place: None, wanted: 0 });
    static CHANGED: Condvar = Condvar::new();

    /// Hears what Apple answers. From the module's entry, before the app has launched.
    pub fn install() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        if MainThreadMarker::new().is_none() {
            return;
        }
        ONCE.call_once(|| {
            on_application_event(|event| match event {
                ApplicationEvent::RegisteredForRemoteNotifications { device_token, .. } => {
                    STATE.lock().unwrap().token = Some(device_token.iter().map(|byte| format!("{byte:02x}")).collect());
                    CHANGED.notify_all();
                }
                ApplicationEvent::FailedToRegisterForRemoteNotifications { error, .. } => log::warn!("notifications: Apple refused this app: {}", error),
                _ => {}
            })
        });
    }

    /// Has notifications come through Apple to `place`, or no longer. Each time the space was reached: Apple may have
    /// given the app another token, and the relay may have been set up anew.
    pub fn follow(place: Option<&Place>) {
        let wanted = {
            let mut state = STATE.lock().unwrap();
            state.place = place.cloned();
            state.wanted += 1;
            state.wanted
        };
        CHANGED.notify_all();
        share(place);
        let Some(place) = place.cloned() else { return };
        DispatchQueue::main().exec_async(|| {
            if let Some(main) = MainThreadMarker::new() {
                UIApplication::sharedApplication(main).registerForRemoteNotifications();
            }
        });
        std::thread::spawn(move || {
            catch_up(&place);
            let Some(token) = token(wanted) else { return };
            let target = json!({ "token": token, "topic": app(), "sandbox": sandbox() });
            for tried in 0..TRIES {
                match crate::host::runtime().block_on(collect::reach(&place, &target)) {
                    Ok(()) => return,
                    Err(error) => log::info!("notifications: the relay wasn't told where Apple reaches this device: {error}"),
                }
                // The space may not have named this device there yet.
                std::thread::sleep(Duration::from_secs(1 << tried));
                if STATE.lock().unwrap().wanted != wanted {
                    return;
                }
            }
        });
    }

    /// Waits for the token, which comes once Apple can be reached. None when something else is wanted by then.
    fn token(wanted: u64) -> Option<String> {
        let state = STATE.lock().unwrap();
        let state = CHANGED.wait_while(state, |state| state.wanted == wanted && state.token.is_none()).unwrap();
        if state.wanted == wanted { state.token.clone() } else { None }
    }

    fn catch_up(place: &Place) {
        match crate::host::runtime().block_on(collect::held(place)) {
            Ok(held) => super::seen(&held).into_iter().for_each(|(bot, since)| clear(&bot, since)),
            Err(error) => log::info!("notifications: what the relay holds couldn't be read: {error}"),
        }
    }

    fn app() -> String {
        NSBundle::mainBundle().bundleIdentifier().map(|id| id.to_string()).unwrap_or_default()
    }

    fn sandbox() -> bool {
        let profile = || std::fs::read(std::env::current_exe().ok()?.with_file_name("embedded.mobileprovision")).ok();
        cfg!(target_abi = "sim") || profile().is_some_and(|profile| super::is_sandbox(&profile))
    }

    /// The app shows another language: so do its notifications.
    pub fn language_changed() {
        let place = STATE.lock().unwrap().place.clone();
        if place.is_some() {
            share(place.as_ref());
        }
    }

    /// Gives the extension what opens this device's notifications, or takes it away.
    fn share(place: Option<&Place>) {
        let opener = place.map(|place| zeroize::Zeroizing::new(json!({ "private": place.private, "space": place.space, "device": place.device, "language": crate::reason::language() }).to_string()));
        if let Err(error) = keep(opener.as_ref().map(|opener| opener.as_bytes())) {
            log::warn!("notifications: they will say only that something is new: {error}");
        }
    }

    /// In the App Group's Keychain, readable while the device is locked, once it was unlocked after a restart.
    #[cfg(not(target_abi = "sim"))]
    fn keep(opener: Option<&[u8]>) -> Result<(), String> {
        use security_framework::access_control::{ProtectionMode, SecAccessControl};
        use security_framework::passwords::{PasswordOptions, delete_generic_password_options, set_generic_password_options};
        const NOT_FOUND: i32 = -25300;
        let options = || {
            let mut options = PasswordOptions::new_generic_password("dev.divergent.app.notices", &app());
            options.set_access_group(GROUP);
            options
        };
        match delete_generic_password_options(options()) {
            Err(error) if error.code() != NOT_FOUND => return Err(error.to_string()),
            _ => {}
        }
        let Some(opener) = opener else { return Ok(()) };
        let mut options = options();
        options.set_access_control(SecAccessControl::create_with_protection(Some(ProtectionMode::AccessibleAfterFirstUnlockThisDeviceOnly), 0).map_err(|e| e.to_string())?);
        set_generic_password_options(opener, options).map_err(|e| e.to_string())
    }

    /// The Simulator's builds have no Keychain.
    #[cfg(target_abi = "sim")]
    fn keep(opener: Option<&[u8]>) -> Result<(), String> {
        let folder = objc2_foundation::NSFileManager::defaultManager().containerURLForSecurityApplicationGroupIdentifier(&NSString::from_str(GROUP)).and_then(|url| url.path()).ok_or("no App Group")?;
        let file = std::path::PathBuf::from(folder.to_string()).join(format!("{}.notices", app()));
        match opener {
            Some(opener) => std::fs::write(file, opener).map_err(|e| e.to_string()),
            None => {
                let _ = std::fs::remove_file(file);
                Ok(())
            }
        }
    }

    /// Takes away the notifications `bot` has showing, but for the items in `since`.
    pub fn clear(bot: &str, since: HashSet<String>) {
        let bot = bot.to_owned();
        let showing = RcBlock::new(move |all: NonNull<NSArray<UNNotification>>| {
            // SAFETY: the array iOS hands the block, there during the call.
            let all = unsafe { all.as_ref() };
            let gone: Vec<_> = all
                .iter()
                .filter_map(|one| {
                    let request = one.request();
                    let id = request.identifier();
                    let info = request.content().userInfo();
                    let said = |key: &str| info.objectForKey(&NSString::from_str(key)).and_then(|value| value.downcast::<NSString>().ok()).map(|value| value.to_string());
                    // The UI's own say it in their name (src/notifications.ts).
                    let from = said("dev.divergent.bot").or_else(|| id.to_string().split(':').nth(1).map(str::to_owned))?;
                    (from == bot && !said("dev.divergent.item").is_some_and(|item| since.contains(&item))).then_some(id)
                })
                .collect();
            if !gone.is_empty() {
                UNUserNotificationCenter::currentNotificationCenter().removeDeliveredNotificationsWithIdentifiers(&NSArray::from_retained_slice(&gone));
            }
        });
        UNUserNotificationCenter::currentNotificationCenter().getDeliveredNotificationsWithCompletionHandler(&showing);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn what_was_seen_elsewhere_goes_and_what_came_after_stays() {
        let held = [
            json!({ "id": "a", "kind": "answer", "botId": "jarvis" }),
            json!({ "id": "seen-jarvis", "kind": "seen", "botId": "jarvis" }),
            json!({ "id": "b", "kind": "answer", "botId": "jarvis" }),
            json!({ "id": "c", "kind": "answer", "botId": "homelab" }),
        ];
        assert_eq!(seen(&held), HashMap::from([("jarvis".to_owned(), HashSet::from(["b".to_owned()]))]));
    }

    #[test]
    fn a_development_profile_means_apples_other_service() {
        let profile = |kind: &str| format!("\u{1}junk<dict><key>aps-environment</key>\n\t\t<string>{kind}</string></dict>");
        assert!(is_sandbox(profile("development").as_bytes()));
        assert!(!is_sandbox(profile("production").as_bytes()) && !is_sandbox(b"") && !is_sandbox(b"<key>get-task-allow</key>"));
    }
}
