//! Music on this device, for its person's bots (docs/architecture/capabilities.md "Device tools"): the Music app through MusicKit
//! on iPhone and iPad; on Android whichever app the person listens with, which Android lets another ask but not look into.

use serde_json::Value;
#[cfg(any(target_os = "ios", target_os = "android", test))]
use serde_json::json;

pub const TOOLS: [&str; 3] = ["music_play", "music_control", "music_now"];
const KINDS: [&str; 4] = ["song", "album", "artist", "playlist"];
const ACTIONS: [&str; 4] = ["pause", "resume", "next", "previous"];

/// The names of the tools this device has.
pub fn serves() -> Vec<&'static str> {
    if cfg!(target_os = "ios") {
        TOOLS.into()
    } else if cfg!(target_os = "android") {
        // Android tells only an app that reads all notifications what is on.
        TOOLS[..2].into()
    } else {
        Vec::new()
    }
}

#[derive(Debug, PartialEq)]
enum Asked {
    Play { query: String, kind: &'static str, shuffle: bool },
    Control(&'static str),
    Now,
}

fn read(tool: &str, args: &Value) -> Result<Asked, String> {
    match tool {
        "music_play" => {
            let query = args["query"].as_str().unwrap_or_default().trim().to_owned();
            if query.is_empty() || query.chars().count() > 200 {
                return Err("Say in a few words what to play.".into());
            }
            let asked = args["kind"].as_str().unwrap_or("song");
            let kind = KINDS.into_iter().find(|kind| *kind == asked).ok_or("kind is song, album, artist or playlist.")?;
            Ok(Asked::Play { query, kind, shuffle: args["shuffle"] == true })
        }
        "music_control" => Ok(Asked::Control(ACTIONS.into_iter().find(|action| args["action"] == *action).ok_or("action is pause, resume, next or previous.")?)),
        "music_now" => Ok(Asked::Now),
        _ => Err(format!("unavailable: this device has no {tool}")),
    }
}

/// `{ status: "granted", … }`, or only why not. `here`: the person asked on this device, so the system may ask them something.
pub fn run(tool: &str, args: &Value, here: bool) -> Result<Value, String> {
    let asked = read(tool, args)?;
    #[cfg(target_os = "ios")]
    return apple::run(asked, here);
    #[cfg(target_os = "android")]
    {
        let _ = here;
        android::run(asked)
    }
    #[cfg(not(any(target_os = "ios", target_os = "android")))]
    {
        let _ = (asked, here);
        Err(format!("unavailable: this device has no {tool}"))
    }
}

/// What a search that found nothing means, in words for the model. `catalog`: why Apple Music couldn't be searched.
#[cfg_attr(not(target_os = "ios"), allow(dead_code))]
fn nothing(query: &str, catalog: Option<&str>) -> String {
    match catalog {
        None => format!("Nothing was found for \"{query}\". Try other words, or another kind."),
        Some(why) if why.contains("no subscription") => format!("\"{query}\" isn't in the user's own library, and without an Apple Music subscription nothing else can be played there. Tell them."),
        Some(why) if why.to_lowercase().contains("developertoken") => format!("\"{query}\" isn't in the user's own library, and Apple Music's catalog isn't set up for this app: whoever publishes it turns on MusicKit for its ID in their Apple developer account. Tell them."),
        Some(_) => format!("\"{query}\" isn't in the user's own library, and Apple Music couldn't be searched now. Try again later."),
    }
}

#[cfg(target_os = "ios")]
mod apple {
    use std::time::Duration;

    use super::*;

    unsafe extern "C" {
        fn divergent_music_ask(request: *const std::ffi::c_char, context: *mut std::ffi::c_void, done: extern "C" fn(*mut std::ffi::c_void, *const std::ffi::c_char));
    }

    fn ask(request: Value) -> Result<Value, String> {
        crate::swift::ask(divergent_music_ask, &request, Duration::from_secs(75))
    }

    pub fn run(asked: Asked, here: bool) -> Result<Value, String> {
        let mut status = ask(json!({ "op": "access" }))?["status"].take();
        if status == "default" && here {
            status = ask(json!({ "op": "permit" }))?["status"].take();
        }
        if status != "granted" {
            return Ok(json!({ "status": status }));
        }
        let (mut said, action) = match &asked {
            Asked::Play { query, kind, shuffle } => {
                let said = ask(json!({ "op": "play", "query": query, "kind": kind, "shuffle": shuffle }))?;
                if said["none"] == true {
                    return Err(nothing(query, said["catalog"].as_str()));
                }
                (said, "play")
            }
            Asked::Control(action) => (ask(json!({ "op": "control", "action": action }))?, *action),
            Asked::Now => (ask(json!({ "op": "now" }))?, "now"),
        };
        (said["status"], said["action"]) = (json!("granted"), json!(action));
        Ok(said)
    }
}

#[cfg(target_os = "android")]
pub mod android {
    use std::time::Duration;

    use nsh::jni::objects::JValue;

    use super::*;
    use crate::java::with_class;

    const CLASS: &str = "dev.divergent.Media";

    pub fn open(url: &str, package: &str) -> bool {
        with_class(CLASS, |env, app, class| {
            let (url, package) = (env.new_string(url)?, env.new_string(package)?);
            env.call_static_method(class, "open", "(Landroid/content/Context;Ljava/lang/String;Ljava/lang/String;)Z", &[JValue::Object(app), JValue::Object(&url), JValue::Object(&package)])?.z()
        })
        .unwrap_or(false)
    }

    fn sounds() -> bool {
        with_class(CLASS, |env, app, class| env.call_static_method(class, "sounds", "(Landroid/content/Context;)Z", &[JValue::Object(app)])?.z()).unwrap_or(false)
    }

    /// Whether there is sound, or none, before long: all that Android says of what another app does.
    fn becomes(sound: bool, within: u32) -> bool {
        (0..within * 4).any(|_| {
            std::thread::sleep(Duration::from_millis(250));
            sounds() == sound
        })
    }

    fn press(key: i32) -> Result<(), String> {
        with_class(CLASS, |env, app, class| env.call_static_method(class, "press", "(Landroid/content/Context;I)V", &[JValue::Object(app), JValue::Int(key)]).map(drop)).map_err(|error| format!("The phone didn't take it: {error}"))
    }

    pub fn run(asked: Asked) -> Result<Value, String> {
        // `KeyEvent.KEYCODE_MEDIA_*`.
        let (play, pause, next, previous) = (126, 127, 87, 88);
        match asked {
            Asked::Play { query, kind, .. } => {
                if !crate::alarms::on_screen() {
                    return Err("unavailable: Android lets an app start another only while it is on screen, and Divergent isn't on this phone's".into());
                }
                let started = with_class(CLASS, |env, app, class| {
                    let (query, kind) = (env.new_string(&query)?, env.new_string(kind)?);
                    env.call_static_method(class, "play", "(Landroid/content/Context;Ljava/lang/String;Ljava/lang/String;)Z", &[JValue::Object(app), JValue::Object(&query), JValue::Object(&kind)])?.z()
                });
                if !started.unwrap_or(false) {
                    return Err("This phone has no music app that can be asked to play something.".into());
                }
                let playing = becomes(true, 8);
                let note = if playing { "The phone's music app was asked for it and music plays. Android doesn't say what." } else { "The phone's music app was opened with it, but nothing plays yet: the user may have to choose the app or press play there." };
                Ok(json!({ "status": "granted", "action": "play", "playing": playing, "asked": query, "note": note }))
            }
            Asked::Control(action) => {
                press(match action {
                    "pause" => pause,
                    "resume" => play,
                    "next" => next,
                    _ => previous,
                })?;
                let playing = if action == "pause" { !becomes(false, 2) } else { becomes(true, 3) };
                Ok(json!({ "status": "granted", "action": action, "playing": playing }))
            }
            Asked::Now => Err("unavailable: Android doesn't say what is on".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_is_one_this_device_knows() {
        assert_eq!(read("music_play", &json!({ "query": " jazz ", "kind": "playlist", "shuffle": true })), Ok(Asked::Play { query: "jazz".into(), kind: "playlist", shuffle: true }));
        assert_eq!(read("music_play", &json!({ "query": "x" })), Ok(Asked::Play { query: "x".into(), kind: "song", shuffle: false }));
        assert_eq!(read("music_control", &json!({ "action": "next" })), Ok(Asked::Control("next")));
        for (tool, args) in [("music_play", json!({ "query": "" })), ("music_play", json!({ "query": "x", "kind": "film" })), ("music_control", json!({})), ("music_stop", json!({}))] {
            assert!(read(tool, &args).is_err());
        }
        assert!(nothing("x", Some("developerTokenRequestFailed")).contains("developer account"));
        assert!(nothing("x", Some("no subscription")).contains("subscription"));
        assert!(!nothing("x", None).contains("Apple"));
    }
}
