//! What device authentication says it is for, in the app's language (docs/DESIGN.md "Language"). The text is made here,
//! never taken from the UI, where it names what is about to be saved, run or added. The texts are the app's own
//! (`locales/`, under `reason`); the UI says which language it shows.

use std::sync::{Mutex, OnceLock};

use serde_json::Value;

const EN: &str = include_str!("../../../locales/en.json");
const ZH: &str = include_str!("../../../locales/zh.json");

const LANGUAGE: &str = "language";

static CHINESE: Mutex<bool> = Mutex::new(false);

/// The language the app shows, as its locale files name it; English for one there is no file of.
pub fn set_language(language: &str) {
    *CHINESE.lock().unwrap() = language == "zh";
}

/// As its locale file is named.
#[cfg_attr(not(target_os = "ios"), allow(dead_code))]
pub fn language() -> &'static str {
    if *CHINESE.lock().unwrap() { "zh" } else { "en" }
}

/// Keeps the language for a process no UI runs in, which shows notifications.
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
pub fn keep_language(folder: &std::path::Path) {
    let now = if *CHINESE.lock().unwrap() { "zh" } else { "en" };
    let file = folder.join(LANGUAGE);
    if std::fs::read_to_string(&file).ok().as_deref() != Some(now)
        && let Err(error) = std::fs::write(&file, now)
    {
        log::warn!("the language couldn't be kept: {error}");
    }
}

/// Shows the language kept last.
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
pub fn recall_language(folder: &std::path::Path) {
    if let Ok(kept) = std::fs::read_to_string(folder.join(LANGUAGE)) {
        set_language(&kept);
    }
}

/// The texts under `reason`, `said` and `notifications`.
fn texts(chinese: bool) -> &'static Value {
    static TEXTS: OnceLock<[Value; 2]> = OnceLock::new();
    let both = TEXTS.get_or_init(|| {
        [EN, ZH].map(|text| serde_json::from_str::<Value>(text).map(|mut v| serde_json::json!({ "reason": v["reason"].take(), "said": v["said"].take(), "notifications": v["notifications"].take() })).unwrap_or_default())
    });
    &both[usize::from(chinese)]
}

/// The text `key` (`section.name`, dots between), with its values filled in.
pub(crate) fn write(chinese: bool, key: &str, values: &[(&str, &str)]) -> String {
    let path = format!("/{}", key.replace('.', "/"));
    let text = texts(chinese).pointer(&path).or_else(|| texts(false).pointer(&path)).and_then(Value::as_str).unwrap_or(key);
    // One pass over the text, so a value that looks like a pattern stays as it is.
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find("%{") {
        let Some(end) = rest[at..].find('}').map(|n| at + n) else { break };
        out.push_str(&rest[..at]);
        let name = &rest[at + 2..end];
        out.push_str(values.iter().find(|(n, _)| *n == name).map_or(&rest[at..=end], |(_, v)| v));
        rest = &rest[end + 1..];
    }
    out + rest
}

/// The reason `key`, with its values filled in.
pub fn reason(key: &str, values: &[(&str, &str)]) -> String {
    let chinese = *CHINESE.lock().unwrap();
    write(chinese, &format!("reason.{key}"), values)
}

/// The text `key`, in the app's language.
pub fn text(key: &str) -> String {
    write(*CHINESE.lock().unwrap(), key, &[])
}

/// What the agent says (`{ key, values }`, or text as it is), for a notification no UI is there to word. A value with a
/// form of its own, such as a time, is left out.
#[cfg_attr(not(target_os = "ios"), allow(dead_code))]
pub fn said(text: &Value) -> String {
    said_in(*CHINESE.lock().unwrap(), text)
}

pub(crate) fn said_in(chinese: bool, text: &Value) -> String {
    let all = |list: &Value, between: &str| list.as_array().into_iter().flatten().map(|t| said_in(chinese, t)).collect::<Vec<_>>().join(between);
    match text {
        Value::String(text) => text.clone(),
        Value::Number(number) => number.to_string(),
        Value::Object(said) if said.contains_key("lines") => all(&text["lines"], "\n"),
        Value::Object(said) if said.contains_key("parts") => all(&text["parts"], " · "),
        Value::Object(said) if said.contains_key("key") => {
            let values: Vec<_> = text["values"].as_object().into_iter().flatten().map(|(name, value)| (name.as_str(), said_in(chinese, value))).collect();
            let values: Vec<_> = values.iter().map(|(name, value)| (*name, value.as_str())).collect();
            write(chinese, &format!("said.{}", text["key"].as_str().unwrap_or_default()), &values)
        }
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reason_is_in_the_apps_language_with_its_values() {
        assert_eq!(write(false, "reason.addDevice", &[("name", "iPad")]), "Add “iPad” to your devices");
        assert_eq!(write(true, "reason.addDevice", &[("name", "iPad")]), "将“iPad”添加到你的设备");
    }

    #[test]
    fn what_the_agent_says_is_worded_without_the_ui() {
        use serde_json::json;
        let title = json!({ "key": "approval.needed" });
        assert_eq!((said_in(false, &title), said_in(true, &title)), ("Approval needed".to_owned(), "需要审批".to_owned()));
        assert_eq!(said_in(false, &json!({ "key": "step.askBot", "values": { "bot": "Homelab" } })).matches("Homelab").count(), 1);
        assert_eq!(said_in(false, &json!({ "parts": ["Two", { "time": "08:00" }, 3] })), "Two ·  · 3");
        assert_eq!(said_in(false, &json!("Morning brief")), "Morning brief");
    }

    #[test]
    fn a_value_never_becomes_a_pattern() {
        assert_eq!(write(false, "reason.addDevice", &[("name", "My %{name}")]), "Add “My %{name}” to your devices");
    }

    /// Each `reason("key", …)` in the module has its text in both languages.
    #[test]
    fn every_reason_has_a_text() {
        for source in [include_str!("lib.rs"), include_str!("keyfield.rs")] {
            for call in source.split("reason::reason(\"").skip(1) {
                let key = call.split('"').next().unwrap();
                for chinese in [false, true] {
                    assert!(texts(chinese)["reason"][key].is_string(), "{key}");
                }
            }
        }
    }
}
