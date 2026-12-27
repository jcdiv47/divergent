//! The calendars of an Android device, through `CalendarContract` (`android/src/dev/divergent/Events.java`), over every
//! account that syncs one to it. It has no to-dos of the system's.

use nsh::jni::JNIEnv;
use nsh::jni::errors::Result as Jni;
use nsh::jni::objects::{JClass, JObject, JString, JValue};
use nsh::permissions::{self, Permission};
use serde_json::{Value, json};

use super::times;
use super::{Access, Change, Event, Kind, Store, Todo};

const DAY: i64 = 86_400_000;
const NEEDED: [&str; 2] = ["android.permission.READ_CALENDAR", "android.permission.WRITE_CALENDAR"];

pub struct Kit;

fn java<R>(f: impl FnOnce(&mut JNIEnv<'_>, &JObject<'_>, &JClass<'_>) -> Jni<R>) -> Result<R, String> {
    crate::java::with_class("dev.divergent.Events", f).map_err(|error| {
        log::warn!("the calendar didn't answer: {error}");
        "The calendar didn't answer.".into()
    })
}

fn string(env: &mut JNIEnv<'_>, from: JObject<'_>) -> Jni<String> {
    Ok(env.get_string(&JString::from(from))?.into())
}

/// Seconds east of UTC here.
pub fn zone(at: i64) -> i64 {
    java(|env, _, class| env.call_static_method(class, "offset", "(J)J", &[JValue::Long(at)])?.j()).unwrap_or(0)
}

/// Whether this build may ask for the calendar at all.
pub fn available() -> bool {
    permissions::states(&NEEDED).is_ok_and(|states| states.iter().all(|state| *state != Permission::Undeclared))
}

fn event(from: &Value) -> Event {
    let text = |name: &str| from[name].as_str().unwrap_or_default().to_owned();
    let is = |name: &str| from[name] == true;
    let (mut start, mut end) = (from["start"].as_i64().unwrap_or(0), from["end"].as_i64().unwrap_or(0));
    if is("allDay") {
        // Midnights in UTC there, days here.
        let (first, after) = (start.div_euclid(DAY), end.div_euclid(DAY));
        (start, end) = (times::midnight(first, &zone), times::midnight(after.max(first + 1), &zone) - 1000);
    }
    Event { id: text("id"), title: text("title"), start, end, all_day: is("allDay"), calendar: text("calendar"), account: text("account"), location: text("location"), notes: text("notes"), modified: 0, recurring: is("recurring"), attendees: is("attendees"), writable: is("writable"), others: is("others"), followed: is("followed") }
}

fn fields(change: &Change) -> String {
    let mut fields = json!({});
    for (name, text) in [("title", &change.title), ("location", &change.location), ("notes", &change.notes)] {
        if let Some(text) = text {
            fields[name] = json!(text);
        }
    }
    if let Some((start, end, all_day)) = change.time {
        let (start, end) = if all_day { (times::day_of(start, &zone) * DAY, (times::day_of(end, &zone) + 1) * DAY) } else { (start, end) };
        (fields["start"], fields["end"], fields["allDay"]) = (json!(start), json!(end), json!(all_day));
    }
    fields.to_string()
}

fn number(id: &str) -> i64 {
    id.parse().unwrap_or(-1)
}

impl Store for Kit {
    fn access(&self, kind: Kind, ask: bool) -> Access {
        if kind == Kind::Todos {
            return Access::Denied;
        }
        let of = |states: &[Permission]| match () {
            () if states.iter().all(|state| *state == Permission::Granted) => Access::Granted,
            () if states.contains(&Permission::Denied) => Access::Denied,
            () => Access::Unasked,
        };
        let now = permissions::states(&NEEDED).map_or(Access::Unasked, |states| of(&states));
        if now != Access::Unasked || !ask {
            return now;
        }
        let asked = crate::host::runtime().block_on(async { tokio::time::timeout(std::time::Duration::from_secs(60), permissions::request(&NEEDED)).await });
        match asked {
            // They said no, though the system may let the app ask once more.
            Ok(Ok(states)) if of(&states) != Access::Granted => Access::Denied,
            Ok(Ok(_)) => Access::Granted,
            _ => Access::Unasked,
        }
    }

    fn events(&self, from: i64, to: i64) -> Result<Vec<Event>, String> {
        let found = java(|env, app, class| {
            let found = env.call_static_method(class, "list", "(Landroid/content/Context;JJ)Ljava/lang/String;", &[JValue::Object(app), JValue::Long(from), JValue::Long(to)])?.l()?;
            string(env, found)
        })?;
        let found: Vec<Value> = serde_json::from_str(&found).map_err(|_| "The calendar can't be read.")?;
        // The system looks for days by UTC, so some may begin just outside.
        Ok(found.iter().map(event).filter(|event| event.start < to && (event.end > from || event.start >= from)).collect())
    }

    fn event(&self, id: &str) -> Result<Option<Event>, String> {
        let found = java(|env, app, class| {
            let found = env.call_static_method(class, "get", "(Landroid/content/Context;J)Ljava/lang/String;", &[JValue::Object(app), JValue::Long(number(id))])?.l()?;
            string(env, found)
        })?;
        Ok(serde_json::from_str(&found).ok().as_ref().map(event))
    }

    fn create(&self, new: &Change) -> Result<Event, String> {
        let all = java(|env, app, class| {
            let all = env.call_static_method(class, "calendars", "(Landroid/content/Context;)Ljava/lang/String;", &[JValue::Object(app)])?.l()?;
            string(env, all)
        })?;
        let all: Vec<Value> = serde_json::from_str(&all).unwrap_or_default();
        let name = |one: &Value| one["name"].as_str().unwrap_or_default().to_owned();
        let calendar = match &new.calendar {
            None => all.first().ok_or("This device has no calendar for new events.")?,
            Some(wanted) => all.iter().find(|one| name(one).to_lowercase() == wanted.to_lowercase()).ok_or_else(|| format!("There is no calendar called {wanted} that takes changes. There are: {}.", all.iter().map(name).collect::<Vec<_>>().join(", ")))?,
        };
        let (calendar, fields) = (calendar["id"].as_i64().unwrap_or(-1), fields(new));
        let id = java(|env, app, class| {
            let fields = env.new_string(&fields)?;
            env.call_static_method(class, "add", "(Landroid/content/Context;JLjava/lang/String;)J", &[JValue::Object(app), JValue::Long(calendar), JValue::Object(&fields)])?.j()
        })?;
        self.event(&id.to_string())?.ok_or_else(|| "The calendar didn't save it.".into())
    }

    fn change(&self, id: &str, change: &Change) -> Result<Event, String> {
        let fields = fields(change);
        let done = java(|env, app, class| {
            let fields = env.new_string(&fields)?;
            env.call_static_method(class, "change", "(Landroid/content/Context;JLjava/lang/String;)Z", &[JValue::Object(app), JValue::Long(number(id)), JValue::Object(&fields)])?.z()
        })?;
        if !done {
            return Err("The calendar didn't save it.".into());
        }
        self.event(id)?.ok_or_else(|| "That event is gone.".into())
    }

    fn todos(&self, _: Option<i64>) -> Result<Vec<Todo>, String> {
        Err("unavailable: this device has no to-dos".into())
    }

    fn create_todo(&self, _: &Todo) -> Result<Todo, String> {
        Err("unavailable: this device has no to-dos".into())
    }

    fn complete_todo(&self, _: &str) -> Result<Option<Todo>, String> {
        Err("unavailable: this device has no to-dos".into())
    }
}
