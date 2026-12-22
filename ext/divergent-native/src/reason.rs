//! What device authentication says it is for, in the app's language (docs/DESIGN.md "Language"). The text is made here,
//! never taken from the UI, where it names what is about to be saved, run or paired. The texts are the app's own
//! (`locales/`, under `reason`); the UI says which language it shows.

use std::sync::{Mutex, OnceLock};

use serde_json::Value;

const EN: &str = include_str!("../../../locales/en.json");
const ZH: &str = include_str!("../../../locales/zh.json");

static CHINESE: Mutex<bool> = Mutex::new(false);

/// The language the app shows, as its locale files name it; English for one there is no file of.
pub fn set_language(language: &str) {
    *CHINESE.lock().unwrap() = language == "zh";
}

fn texts(chinese: bool) -> &'static Value {
    static TEXTS: OnceLock<[Value; 2]> = OnceLock::new();
    let both = TEXTS.get_or_init(|| [EN, ZH].map(|text| serde_json::from_str::<Value>(text).map(|mut v| v["reason"].take()).unwrap_or_default()));
    &both[usize::from(chinese)]
}

fn write(chinese: bool, key: &str, values: &[(&str, &str)]) -> String {
    let text = texts(chinese)[key].as_str().or_else(|| texts(false)[key].as_str()).unwrap_or(key);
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
    write(chinese, key, values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reason_is_in_the_apps_language_with_its_values() {
        assert_eq!(write(false, "saveToken", &[("host", "ha.local")]), "Save the token for ha.local");
        assert_eq!(write(true, "saveToken", &[("host", "ha.local")]), "保存 ha.local 的令牌");
    }

    #[test]
    fn a_value_never_becomes_a_pattern() {
        assert_eq!(write(false, "runProgram", &[("program", "/bin/%{program}")]), "Run /bin/%{program} as an MCP server");
    }

    /// Each `reason("key", …)` in the module has its text in both languages.
    #[test]
    fn every_reason_has_a_text() {
        for source in [include_str!("lib.rs")] {
            for call in source.split("reason::reason(\"").skip(1) {
                let key = call.split('"').next().unwrap();
                for chinese in [false, true] {
                    assert!(texts(chinese)[key].is_string(), "{key}");
                }
            }
        }
    }
}
