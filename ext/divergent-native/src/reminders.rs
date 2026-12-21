//! The reminder mirror on iPhone and iPad (docs/architecture/host.md "Reminders"): upcoming reminders are scheduled
//! with iOS as local notifications, so they fire while the app is suspended. Each call replaces the whole mirror, so
//! a changed reminder is rescheduled and a deleted one cancelled. The Mac's agent fires reminders itself.

/// One reminder alert to schedule: its stable id, when (ms since the epoch), title and text.
#[cfg_attr(not(target_os = "ios"), allow(dead_code))]
pub struct Alert {
    pub id: String,
    pub at: f64,
    pub title: String,
    pub body: String,
}

#[cfg(target_os = "ios")]
pub fn mirror(alerts: Vec<Alert>) -> usize {
    use objc2_foundation::NSString;
    use objc2_user_notifications::{
        UNMutableNotificationContent, UNNotificationRequest, UNNotificationSound, UNTimeIntervalNotificationTrigger, UNUserNotificationCenter,
    };
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as f64).unwrap_or(0.0);
    let center = UNUserNotificationCenter::currentNotificationCenter();
    center.removeAllPendingNotificationRequests();
    let mut scheduled = 0;
    for alert in alerts.into_iter().take(48) {
        let seconds = (alert.at - now) / 1000.0;
        if seconds < 1.0 {
            continue;
        }
        let content = UNMutableNotificationContent::new();
        content.setTitle(&NSString::from_str(&alert.title));
        content.setBody(&NSString::from_str(&alert.body));
        content.setSound(Some(&UNNotificationSound::defaultSound()));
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

#[cfg(not(target_os = "ios"))]
pub fn mirror(_alerts: Vec<Alert>) -> usize {
    0
}
