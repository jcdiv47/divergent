//! One-time alarms on this device, for its person's bots (docs/architecture/capabilities.md "Device tools"): AlarmKit on
//! iPhone and iPad, the phone's own clock on Android. What a call may do is decided here, over either ([`Clock`]).
//!
//! What was set is kept in a file, by ID: AlarmKit doesn't tell an alarm's title, and Android tells nothing at all.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::calendar::times::{self, Moment, Zone};

pub const TOOLS: [&str; 3] = ["alarms_list", "alarms_set", "alarms_cancel"];

const DAY: i64 = 86_400_000;
const LONGEST: usize = 80;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Access {
    Granted,
    Denied,
    /// The person was never asked.
    Unasked,
}

/// What rings.
pub trait Clock {
    /// Asks the person with `ask`, if they never were, and waits for their answer.
    fn access(&self, ask: bool) -> Result<Access, String>;
    /// The alarms it still has, by ID; `None` where the system doesn't say.
    fn live(&self) -> Result<Option<Vec<String>>, String>;
    fn set(&self, alarm: &Kept, zone: Zone) -> Result<(), String>;
    fn cancel(&self, alarm: &Kept) -> Result<(), String>;
    /// How far ahead it takes one, in ms.
    fn reach(&self) -> i64;
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Kept {
    id: String,
    title: String,
    at: i64,
}

/// One call at a time, so that a list never drops an alarm that is just being set.
static ONE: Mutex<()> = Mutex::new(());

fn read(file: &Path) -> Vec<Kept> {
    std::fs::read(file).ok().and_then(|text| serde_json::from_slice(&text).ok()).unwrap_or_default()
}

fn write(file: &Path, kept: &[Kept]) -> Result<(), String> {
    let new = file.with_extension("new");
    std::fs::write(&new, json!(kept).to_string()).and_then(|()| std::fs::rename(&new, file)).map_err(|e| format!("What was set can't be kept: {e}"))
}

fn row(alarm: &Kept, zone: Zone) -> Value {
    json!({ "id": alarm.id, "title": alarm.title, "at": times::write(alarm.at, zone) })
}

/// `{ status: "granted", … }`, or only why not: `denied`, or `default` when nobody was asked yet.
fn answer(clock: &dyn Clock, file: &Path, tool: &str, args: &Value, here: bool, now: i64, zone: Zone) -> Result<Value, String> {
    let _one = ONE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    // Only setting one may bring up the system's question.
    match clock.access(here && tool == "alarms_set")? {
        Access::Granted => {}
        Access::Denied => return Ok(json!({ "status": "denied" })),
        Access::Unasked if tool != "alarms_set" => return Ok(json!({ "status": "granted", "alarms": [] })),
        Access::Unasked => return Ok(json!({ "status": "default" })),
    }
    let live = clock.live()?;
    let mut kept = read(file);
    kept.retain(|alarm| match &live {
        Some(live) => live.contains(&alarm.id),
        // It rang, or was turned off in the clock, which nobody is told.
        None => alarm.at > now,
    });
    kept.sort_by_key(|alarm| alarm.at);
    match tool {
        "alarms_list" => {
            write(file, &kept)?;
            let mut found = json!({ "status": "granted", "alarms": kept.iter().map(|alarm| row(alarm, zone)).collect::<Vec<_>>() });
            if live.is_none() {
                found["note"] = json!("These were set through this app. The user may have changed or deleted them in the clock app since, and alarms they set themselves aren't here.");
            }
            Ok(found)
        }
        "alarms_set" => {
            let title: String = args["title"].as_str().unwrap_or_default().split_whitespace().collect::<Vec<_>>().join(" ");
            if title.is_empty() || title.chars().count() > LONGEST {
                return Err(format!("An alarm needs a title of at most {LONGEST} characters."));
            }
            // The person approved this very time, so it says which it is wherever it is read.
            let Some(Moment::At(at, true)) = times::parse(args["at"].as_str().unwrap_or_default(), zone) else {
                return Err("at isn't a time with its offset: write 2026-12-28T07:00+01:00.".into());
            };
            if at % 60_000 != 0 {
                return Err("An alarm rings at a whole minute.".into());
            }
            if at <= now {
                return Err("That time has passed.".into());
            }
            if at - now > clock.reach() {
                return Err(if clock.reach() <= DAY { "This phone's clock takes alarms for the next 24 hours only. Use a routine that reminds the user instead, or tell them to ask again that day.".into() } else { "An alarm can be at most a year ahead.".into() });
            }
            // Android finds one by its title alone.
            if live.is_none() && kept.iter().any(|alarm| alarm.title == title) {
                return Err("There is an alarm with that title already. Give this one another.".into());
            }
            let alarm = Kept { id: new_id()?, title, at };
            // Kept first: one that rings and isn't here could never be cancelled.
            kept.push(alarm.clone());
            write(file, &kept)?;
            if let Err(error) = clock.set(&alarm, zone) {
                kept.pop();
                write(file, &kept)?;
                return Err(error);
            }
            Ok(json!({ "status": "granted", "alarm": row(&alarm, zone) }))
        }
        "alarms_cancel" => {
            let id = args["id"].as_str().unwrap_or_default();
            let Some(at) = kept.iter().position(|alarm| alarm.id == id) else { return Err("There is no such alarm any more. Call alarms_list.".into()) };
            clock.cancel(&kept[at])?;
            let gone = kept.remove(at);
            write(file, &kept)?;
            Ok(json!({ "status": "granted", "alarm": row(&gone, zone) }))
        }
        _ => Err(format!("unavailable: this device has no {tool}")),
    }
}

/// A random UUID, as AlarmKit names alarms.
fn new_id() -> Result<String, String> {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).map_err(|e| e.to_string())?;
    (bytes[6], bytes[8]) = (bytes[6] & 0x0f | 0x40, bytes[8] & 0x3f | 0x80);
    let hex: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
    Ok([&hex[..8], &hex[8..12], &hex[12..16], &hex[16..20], &hex[20..]].join("-"))
}

/// The names of the tools this device has.
pub fn serves() -> Vec<&'static str> {
    #[cfg(target_os = "ios")]
    return if apple::available() { TOOLS.into() } else { Vec::new() };
    #[cfg(target_os = "android")]
    return TOOLS.into();
    #[cfg(not(any(target_os = "ios", target_os = "android")))]
    Vec::new()
}

/// Runs one of them. `here`: the person asked on this device, so the system may ask them something.
pub fn run(folder: Option<PathBuf>, tool: &str, args: &Value, here: bool) -> Result<Value, String> {
    let file = folder.ok_or("The app isn't ready.")?.join("alarms.json");
    let now = std::time::UNIX_EPOCH.elapsed().map_or(0, |now| now.as_millis() as i64);
    #[cfg(target_os = "ios")]
    return answer(&apple::Kit, &file, tool, args, here, now, &crate::calendar::zone);
    #[cfg(target_os = "android")]
    return answer(&android::Phone, &file, tool, args, here, now, &crate::calendar::zone);
    #[cfg(not(any(target_os = "ios", target_os = "android")))]
    {
        let _ = (file, now, args, here);
        Err(format!("unavailable: this device has no {tool}"))
    }
}

/// AlarmKit, through `ios/Alarms.swift`.
#[cfg(target_os = "ios")]
mod apple {
    use std::ffi::{CStr, CString, c_char, c_void};
    use std::sync::mpsc::{Sender, channel};
    use std::time::Duration;

    use super::*;

    unsafe extern "C" {
        fn divergent_alarms_available() -> bool;
        fn divergent_alarms_ask(request: *const c_char, context: *mut c_void, done: extern "C" fn(*mut c_void, *const c_char));
    }

    /// The person may take their time over the system's question.
    const WITHIN: Duration = Duration::from_secs(75);

    pub fn available() -> bool {
        // SAFETY: it takes nothing.
        unsafe { divergent_alarms_available() }
    }

    extern "C" fn done(context: *mut c_void, said: *const c_char) {
        // SAFETY: the sender `ask` gave away, given back once, and a text that is there during the call.
        let (sender, said) = unsafe { (Box::from_raw(context.cast::<Sender<String>>()), CStr::from_ptr(said)) };
        let _ = sender.send(said.to_string_lossy().into_owned());
    }

    fn ask(request: Value) -> Result<Value, String> {
        let request = CString::new(request.to_string()).map_err(|e| e.to_string())?;
        let (sender, said) = channel::<String>();
        // SAFETY: Swift copies the request before it returns, and calls `done` once with the sender.
        unsafe { divergent_alarms_ask(request.as_ptr(), Box::into_raw(Box::new(sender)).cast(), done) };
        let said: Value = said.recv_timeout(WITHIN).ok().and_then(|said| serde_json::from_str(&said).ok()).ok_or("iOS didn't answer.")?;
        match said["error"].as_str() {
            Some(error) if error.contains("maximumLimitReached") => Err("iOS takes no more alarms from this app. Cancel one first.".into()),
            Some(error) => Err(format!("iOS refused: {}", error.chars().take(200).collect::<String>())),
            None => Ok(said),
        }
    }

    pub struct Kit;

    impl Clock for Kit {
        fn access(&self, asks: bool) -> Result<Access, String> {
            let mut said = ask(json!({ "op": "access" }))?;
            if asks && said["status"] == "default" {
                said = ask(json!({ "op": "permit" }))?;
            }
            Ok(match said["status"].as_str() {
                Some("granted") => Access::Granted,
                Some("default") => Access::Unasked,
                _ => Access::Denied,
            })
        }
        fn live(&self) -> Result<Option<Vec<String>>, String> {
            Ok(Some(ask(json!({ "op": "list" }))?["ids"].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_owned).collect()))
        }
        fn set(&self, alarm: &Kept, _: Zone) -> Result<(), String> {
            ask(json!({ "op": "set", "id": alarm.id, "title": alarm.title, "at": alarm.at })).map(drop)
        }
        fn cancel(&self, alarm: &Kept) -> Result<(), String> {
            ask(json!({ "op": "cancel", "id": alarm.id })).map(drop)
        }
        fn reach(&self) -> i64 {
            366 * DAY
        }
    }
}

/// The phone's clock, through `android/src/dev/divergent/Clock.java`.
#[cfg(target_os = "android")]
mod android {
    use nsh::jni::objects::JValue;

    use super::*;

    const CLASS: &str = "dev.divergent.Clock";

    pub struct Phone;

    fn told(done: nsh::jni::errors::Result<bool>) -> Result<(), String> {
        match done {
            Ok(true) => Ok(()),
            Ok(false) => Err("This phone has no clock app that takes that.".into()),
            Err(error) => Err(format!("The clock didn't answer: {error}")),
        }
    }

    fn on_screen() -> Result<(), String> {
        let there = crate::java::with_class(CLASS, |env, _, class| env.call_static_method(class, "onScreen", "()Z", &[])?.z());
        if there.unwrap_or(false) { Ok(()) } else { Err("unavailable: Android lets an app reach the clock only while it is on screen, and Divergent isn't on this phone's".into()) }
    }

    impl Clock for Phone {
        fn access(&self, _: bool) -> Result<Access, String> {
            Ok(Access::Granted)
        }
        fn live(&self) -> Result<Option<Vec<String>>, String> {
            Ok(None)
        }
        fn set(&self, alarm: &Kept, zone: Zone) -> Result<(), String> {
            on_screen()?;
            let minute = (alarm.at + zone(alarm.at) * 1000).rem_euclid(DAY) / 60_000;
            told(crate::java::with_class(CLASS, |env, app, class| {
                let title = env.new_string(&alarm.title)?;
                env.call_static_method(class, "set", "(Landroid/content/Context;Ljava/lang/String;II)Z", &[JValue::Object(app), JValue::Object(&title), JValue::Int((minute / 60) as i32), JValue::Int((minute % 60) as i32)])?.z()
            }))
        }
        fn cancel(&self, alarm: &Kept) -> Result<(), String> {
            on_screen()?;
            told(crate::java::with_class(CLASS, |env, app, class| {
                let title = env.new_string(&alarm.title)?;
                env.call_static_method(class, "dismiss", "(Landroid/content/Context;Ljava/lang/String;)Z", &[JValue::Object(app), JValue::Object(&title)])?.z()
            }))
        }
        /// It takes a time of day, which is the next one.
        fn reach(&self) -> i64 {
            DAY
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;

    const NOW: i64 = 1_798_441_200_000; // 2026-12-28T07:00Z

    struct Fake {
        access: Access,
        rings: RefCell<Option<Vec<String>>>,
        asked: RefCell<Vec<String>>,
        refuses: bool,
    }

    impl Clock for Fake {
        fn access(&self, ask: bool) -> Result<Access, String> {
            if ask {
                self.asked.borrow_mut().push("permission".into());
            }
            Ok(if self.access == Access::Unasked && ask { Access::Granted } else { self.access })
        }
        fn live(&self) -> Result<Option<Vec<String>>, String> {
            Ok(self.rings.borrow().clone())
        }
        fn set(&self, alarm: &Kept, _: Zone) -> Result<(), String> {
            if self.refuses {
                return Err("no".into());
            }
            if let Some(rings) = &mut *self.rings.borrow_mut() {
                rings.push(alarm.id.clone());
            }
            Ok(())
        }
        fn cancel(&self, alarm: &Kept) -> Result<(), String> {
            self.asked.borrow_mut().push(format!("cancel {}", alarm.title));
            if let Some(rings) = &mut *self.rings.borrow_mut() {
                rings.retain(|id| *id != alarm.id);
            }
            Ok(())
        }
        fn reach(&self) -> i64 {
            if self.rings.borrow().is_some() { 366 * DAY } else { DAY }
        }
    }

    fn clock(rings: Option<Vec<String>>) -> Fake {
        Fake { access: Access::Granted, rings: RefCell::new(rings), asked: RefCell::default(), refuses: false }
    }

    fn file(name: &str) -> PathBuf {
        let file = std::env::temp_dir().join(format!("divergent-alarms-{name}-{}", std::process::id()));
        let _ = std::fs::remove_file(&file);
        file
    }

    fn call(clock: &Fake, file: &Path, tool: &str, args: Value) -> Result<Value, String> {
        answer(clock, file, tool, &args, true, NOW, &|_| 3600)
    }

    #[test]
    fn an_alarm_is_set_listed_and_cancelled_by_its_id() {
        let (kit, file) = (clock(Some(Vec::new())), file("kit"));
        let set = call(&kit, &file, "alarms_set", json!({ "title": " Wake  up ", "at": "2026-12-29T07:00+01:00" })).unwrap();
        assert_eq!((&set["alarm"]["title"], &set["alarm"]["at"]), (&json!("Wake up"), &json!("2026-12-29T07:00+01:00")));
        assert_eq!(set["alarm"]["id"].as_str().unwrap().len(), 36);
        call(&kit, &file, "alarms_set", json!({ "title": "Earlier", "at": "2026-12-28T10:00+01:00" })).unwrap();
        // One that rang or that the person deleted is gone; one of somebody else's never shows.
        kit.rings.borrow_mut().as_mut().unwrap().push("another".into());
        let list = |kit: &Fake| call(kit, &file, "alarms_list", json!({})).unwrap()["alarms"].as_array().unwrap().iter().map(|a| a["title"].as_str().unwrap().to_owned()).collect::<Vec<_>>();
        assert_eq!(list(&kit), ["Earlier", "Wake up"]);
        let id = set["alarm"]["id"].clone();
        assert_eq!(call(&kit, &file, "alarms_cancel", json!({ "id": id })).unwrap()["alarm"]["title"], "Wake up");
        assert!(call(&kit, &file, "alarms_cancel", json!({ "id": id })).unwrap_err().contains("no such alarm"));
        assert_eq!(list(&kit), ["Earlier"]);
        *kit.rings.borrow_mut() = Some(Vec::new());
        assert!(list(&kit).is_empty());
        let _ = std::fs::remove_file(file);
    }

    #[test]
    fn a_time_is_exact_ahead_and_within_reach() {
        let (kit, phone, file) = (clock(Some(Vec::new())), clock(None), file("times"));
        for (at, why) in [("2026-12-29T07:00", "offset"), ("2026-12-29", "offset"), ("2026-12-29T07:00:30+01:00", "whole minute"), ("2026-12-28T07:59+01:00", "passed"), ("2028-01-01T07:00+01:00", "a year"), ("soon", "offset")] {
            assert!(call(&kit, &file, "alarms_set", json!({ "title": "x", "at": at })).unwrap_err().contains(why), "{at}");
        }
        assert!(call(&kit, &file, "alarms_set", json!({ "title": "x".repeat(81), "at": "2026-12-29T07:00+01:00" })).is_err());
        assert!(call(&phone, &file, "alarms_set", json!({ "title": "x", "at": "2026-12-29T08:01+01:00" })).unwrap_err().contains("24 hours"));
        call(&phone, &file, "alarms_set", json!({ "title": "x", "at": "2026-12-29T08:00+01:00" })).unwrap();
        assert!(call(&phone, &file, "alarms_set", json!({ "title": "x", "at": "2026-12-28T09:00+01:00" })).unwrap_err().contains("title"));
        // Android doesn't say what became of it.
        let list = call(&phone, &file, "alarms_list", json!({})).unwrap();
        assert!(list["alarms"].as_array().unwrap().len() == 1 && list["note"].is_string());
        // Nothing is kept of one the system refused.
        let refusing = Fake { refuses: true, ..clock(None) };
        assert!(call(&refusing, &file, "alarms_set", json!({ "title": "y", "at": "2026-12-28T09:00+01:00" })).is_err());
        assert_eq!(read(&file).len(), 1);
        let _ = std::fs::remove_file(file);
    }

    #[test]
    fn only_setting_one_asks_the_person_and_only_where_they_are() {
        let (kit, file) = (Fake { access: Access::Unasked, ..clock(Some(Vec::new())) }, file("asks"));
        let args = json!({ "title": "x", "at": "2026-12-29T07:00+01:00" });
        assert_eq!(call(&kit, &file, "alarms_list", json!({})).unwrap(), json!({ "status": "granted", "alarms": [] }));
        assert_eq!(answer(&kit, &file, "alarms_set", &args, false, NOW, &|_| 0).unwrap(), json!({ "status": "default" }));
        assert!(kit.asked.borrow().is_empty());
        assert_eq!(call(&kit, &file, "alarms_set", args.clone()).unwrap()["status"], "granted");
        let denied = Fake { access: Access::Denied, ..clock(Some(Vec::new())) };
        assert_eq!(call(&denied, &file, "alarms_set", args).unwrap(), json!({ "status": "denied" }));
        let _ = std::fs::remove_file(file);
    }
}
