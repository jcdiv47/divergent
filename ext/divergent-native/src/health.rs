//! Health data by the day, for this device's person's bots (docs/architecture/capabilities.md "Device tools"): Apple Health on
//! iPhone and iPad, Health Connect on Android. Nothing is written there, and only a day's number leaves the device.

use serde_json::{Value, json};

use crate::calendar::times::{self, Moment, Zone};

pub const TOOL: &str = "health_query";

const DAY: i64 = 86_400_000;
const MOST: i64 = 31;

#[derive(Debug, PartialEq)]
struct Metric {
    name: &'static str,
    unit: &'static str,
    /// Digits after the point.
    digits: i32,
    /// What Health Connect calls it, after `android.permission.health.READ_`.
    #[cfg_attr(not(target_os = "android"), allow(dead_code))]
    android: &'static str,
}

const fn metric(name: &'static str, unit: &'static str, digits: i32, android: &'static str) -> Metric {
    Metric { name, unit, digits, android }
}

const SLEEP: &str = "sleep";
const METRICS: [Metric; 9] = [
    metric("steps", "steps", 0, "STEPS"),
    metric("flights", "flights of stairs", 0, "FLOORS_CLIMBED"),
    metric("distance", "km", 2, "DISTANCE"),
    metric("active_energy", "kcal", 0, "ACTIVE_CALORIES_BURNED"),
    metric("exercise", "minutes", 0, "EXERCISE"),
    metric(SLEEP, "minutes asleep", 0, "SLEEP"),
    metric("heart_rate", "bpm, the day's average", 0, "HEART_RATE"),
    metric("resting_heart_rate", "bpm", 0, "RESTING_HEART_RATE"),
    metric("weight", "kg", 1, "WEIGHT"),
];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Access {
    Granted,
    #[cfg_attr(not(target_os = "android"), allow(dead_code))]
    Denied,
    /// The person was never asked.
    Unasked,
}

/// Where a system keeps it.
trait Source {
    /// Asks the person with `ask`, if they never were asked for this metric, and waits for their answer.
    fn access(&self, metric: &Metric, ask: bool) -> Result<Access, String>;
    /// The value of each day that has one, from `first` up to `after`.
    fn days(&self, metric: &Metric, first: i64, after: i64) -> Result<Vec<(i64, f64)>, String>;
    /// When the person slept, by any device that noticed, in ms. At least what began between the two.
    fn slept(&self, from: i64, to: i64) -> Result<Vec<(i64, i64)>, String>;
    /// What the numbers of a metric are here, where that needs saying.
    fn note(&self, metric: &Metric) -> Option<&'static str>;
}

#[derive(Debug, PartialEq)]
struct Asked {
    metric: &'static Metric,
    first: i64,
    after: i64,
}

fn read(args: &Value, today: i64, zone: Zone) -> Result<Asked, String> {
    let name = args["metric"].as_str().unwrap_or_default();
    let metric = METRICS.iter().find(|metric| metric.name == name).ok_or_else(|| format!("metric is one of {}.", METRICS.each_ref().map(|metric| metric.name).join(", ")))?;
    let days = match &args["days"] {
        Value::Null => 7,
        days => days.as_i64().filter(|days| (1..=MOST).contains(days)).ok_or("days is a whole number from 1 to 31.")?,
    };
    let last = match args["end"].as_str().unwrap_or_default() {
        "" => today,
        text => match times::parse(text, zone) {
            Some(Moment::Day(day)) if day <= today => day,
            Some(Moment::Day(_)) => return Err("end is in the future.".into()),
            _ => return Err("end isn't a date: write 2026-12-28.".into()),
        },
    };
    Ok(Asked { metric, first: last + 1 - days, after: last + 1 })
}

/// Minutes asleep on each day: a phone and a watch notice the same night, and a night is on two days.
fn asleep(mut slept: Vec<(i64, i64)>, first: i64, after: i64, zone: Zone) -> Vec<(i64, f64)> {
    slept.retain(|(from, to)| to > from);
    slept.sort_unstable();
    let mut merged: Vec<(i64, i64)> = Vec::new();
    for (from, to) in slept {
        match merged.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => merged.push((from, to)),
        }
    }
    let on = |day: i64| {
        let (start, end) = (times::midnight(day, zone), times::midnight(day + 1, zone));
        merged.iter().map(|(from, to)| (*to.min(&end) - *from.max(&start)).max(0)).sum::<i64>()
    };
    (first..after).map(|day| (day, on(day) as f64 / 60_000.0)).filter(|(_, minutes)| *minutes > 0.0).collect()
}

/// `{ status: "granted", metric, unit, days: { date, value }[], notes }`, or only why not. A day without a number has null.
fn answer(source: &dyn Source, args: &Value, here: bool, now: i64, zone: Zone) -> Result<Value, String> {
    let today = times::day_of(now, zone);
    let Asked { metric, first, after } = read(args, today, zone)?;
    match source.access(metric, here)? {
        Access::Granted => {}
        Access::Denied => return Ok(json!({ "status": "denied" })),
        Access::Unasked => return Ok(json!({ "status": "default" })),
    }
    let found = if metric.name == SLEEP {
        // The night before the first day began the day before.
        asleep(source.slept(times::midnight(first, zone) - DAY, times::midnight(after, zone))?, first, after, zone)
    } else {
        source.days(metric, first, after)?
    };
    let round = 10f64.powi(metric.digits);
    let days: Vec<Value> = (first..after)
        .map(|day| {
            let value = found.iter().find(|(on, _)| *on == day).map(|(_, value)| (value * round).round() / round);
            // A count is written as one.
            let value = value.map(|value| if metric.digits == 0 { json!(value as i64) } else { json!(value) });
            json!({ "date": times::write_day(day), "value": value })
        })
        .collect();
    let mut notes = Vec::new();
    if after > today {
        notes.push("Today isn't over.");
    }
    if metric.name == SLEEP {
        notes.push("Each day has the minutes asleep between its midnights, so a night counts partly for the day before.");
    }
    if found.len() < days.len() {
        notes.push("null: there is nothing for that day, or nothing this app may read. It isn't zero.");
    }
    notes.extend(source.note(metric));
    Ok(json!({ "status": "granted", "metric": metric.name, "unit": metric.unit, "days": days, "notes": notes }))
}

/// Whether this device has it.
pub fn here() -> bool {
    #[cfg(target_os = "android")]
    return android::available();
    #[cfg(not(target_os = "android"))]
    cfg!(target_os = "ios")
}

/// Runs the tool. `here`: the person asked on this device, so the system may ask them something.
pub fn run(args: &Value, here: bool) -> Result<Value, String> {
    let now = std::time::UNIX_EPOCH.elapsed().map_or(0, |now| now.as_millis() as i64);
    #[cfg(target_os = "ios")]
    return answer(&apple::Kit, args, here, now, &crate::calendar::zone);
    #[cfg(target_os = "android")]
    return answer(&android::Connect, args, here, now, &crate::calendar::zone);
    #[cfg(not(any(target_os = "ios", target_os = "android")))]
    {
        let _ = (args, here, now);
        Err(format!("unavailable: this device has no {TOOL}"))
    }
}

/// HealthKit, through `ios/Health.swift`.
#[cfg(target_os = "ios")]
mod apple {
    use std::time::Duration;

    use super::*;

    unsafe extern "C" {
        fn divergent_health_ask(request: *const std::ffi::c_char, context: *mut std::ffi::c_void, done: extern "C" fn(*mut std::ffi::c_void, *const std::ffi::c_char));
    }

    fn ask(request: Value) -> Result<Value, String> {
        // The person may take their time over the system's question.
        let said = crate::swift::ask(divergent_health_ask, &request, Duration::from_secs(75)).map_err(|error| if error.contains("entitlement") { "This build of the app isn't set up for Apple Health: whoever publishes it turns on HealthKit for its ID in their Apple developer account. Tell the user.".into() } else { error })?;
        if said["locked"] == true {
            return Err("unavailable: iOS keeps health data closed while the device is locked. The user has to unlock it.".into());
        }
        if said["none"] == true {
            return Err("unavailable: this device has no Apple Health".into());
        }
        Ok(said)
    }

    fn pairs(list: &Value) -> impl Iterator<Item = (f64, f64)> + '_ {
        list.as_array().into_iter().flatten().filter_map(|pair| Some((pair[0].as_f64()?, pair[1].as_f64()?)))
    }

    pub struct Kit;

    impl Source for Kit {
        fn access(&self, metric: &Metric, asks: bool) -> Result<Access, String> {
            if ask(json!({ "op": "access", "metric": metric.name }))?["asks"] != true {
                return Ok(Access::Granted);
            }
            if !asks {
                return Ok(Access::Unasked);
            }
            ask(json!({ "op": "permit", "metric": metric.name })).map(|_| Access::Granted)
        }
        fn days(&self, metric: &Metric, first: i64, after: i64) -> Result<Vec<(i64, f64)>, String> {
            let zone = &crate::calendar::zone;
            let said = ask(json!({ "op": "read", "metric": metric.name, "from": times::midnight(first, zone), "to": times::midnight(after, zone) }))?;
            Ok(pairs(&said["days"]).map(|(at, value)| (times::day_of(at as i64, zone), value)).collect())
        }
        fn slept(&self, from: i64, to: i64) -> Result<Vec<(i64, i64)>, String> {
            let said = ask(json!({ "op": "read", "metric": SLEEP, "from": from, "to": to }))?;
            Ok(pairs(&said["slept"]).map(|(from, to)| (from as i64, to as i64)).collect())
        }
        fn note(&self, metric: &Metric) -> Option<&'static str> {
            (metric.name == "distance").then_some("Walking and running.")
        }
    }
}

/// Health Connect, through `android/src/dev/divergent/Health.java`.
#[cfg(target_os = "android")]
mod android {
    use nsh::jni::JNIEnv;
    use nsh::jni::errors::Result as Jni;
    use nsh::jni::objects::{JClass, JObject, JString, JValue};
    use nsh::permissions::{self, Permission};

    use super::*;

    /// Android 14, from which on it is a part of the system.
    const SINCE: i32 = 34;

    pub fn available() -> bool {
        nsh::with_env(|env| env.get_static_field("android/os/Build$VERSION", "SDK_INT", "I")?.i()).is_ok_and(|version| version >= SINCE)
    }

    fn ask(f: impl FnOnce(&mut JNIEnv<'_>, &JObject<'_>, &JClass<'_>) -> Jni<String>) -> Result<Value, String> {
        if !crate::alarms::on_screen() {
            return Err("unavailable: Android gives health data to an app only while it is on screen, and Divergent isn't on this phone's".into());
        }
        let said = crate::java::with_class("dev.divergent.Health", f).map_err(|error| {
            log::warn!("Health Connect didn't answer: {error}");
            "Health Connect didn't answer. Try again later."
        })?;
        serde_json::from_str(&said).map_err(|e| e.to_string())
    }

    fn string(env: &mut JNIEnv<'_>, from: JObject<'_>) -> Jni<String> {
        Ok(env.get_string(&JString::from(from))?.into())
    }

    pub struct Connect;

    impl Source for Connect {
        fn access(&self, metric: &Metric, asks: bool) -> Result<Access, String> {
            let needed = format!("android.permission.health.READ_{}", metric.android);
            let of = |states: &[Permission]| match states.first() {
                Some(Permission::Granted) => Access::Granted,
                Some(Permission::Denied) => Access::Denied,
                _ => Access::Unasked,
            };
            let now = permissions::states(&[needed.as_str()]).map_or(Access::Unasked, |states| of(&states));
            if now != Access::Unasked || !asks {
                return Ok(now);
            }
            let asked = crate::host::runtime().block_on(async { tokio::time::timeout(std::time::Duration::from_secs(75), permissions::request(&[needed.as_str()])).await });
            Ok(match asked {
                Ok(Ok(states)) if of(&states) != Access::Granted => Access::Denied,
                Ok(Ok(_)) => Access::Granted,
                _ => Access::Unasked,
            })
        }
        fn days(&self, metric: &Metric, first: i64, after: i64) -> Result<Vec<(i64, f64)>, String> {
            let said = ask(|env, app, class| {
                let (name, first, after) = (env.new_string(metric.name)?, env.new_string(times::write_day(first))?, env.new_string(times::write_day(after))?);
                let said = env.call_static_method(class, "days", "(Landroid/content/Context;Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;)Ljava/lang/String;", &[JValue::Object(app), JValue::Object(&name), JValue::Object(&first), JValue::Object(&after)])?.l()?;
                string(env, said)
            })?;
            let day = |text: &Value| match times::parse(text.as_str()?, &crate::calendar::zone)? {
                Moment::Day(day) => Some(day),
                Moment::At(..) => None,
            };
            // It tells how long in ms.
            let per = if metric.name == "exercise" { 60_000.0 } else { 1.0 };
            Ok(said.as_array().into_iter().flatten().filter_map(|pair| Some((day(&pair[0])?, pair[1].as_f64()? / per))).collect())
        }
        fn slept(&self, from: i64, to: i64) -> Result<Vec<(i64, i64)>, String> {
            let said = ask(|env, app, class| {
                let said = env.call_static_method(class, "slept", "(Landroid/content/Context;JJ)Ljava/lang/String;", &[JValue::Object(app), JValue::Long(from), JValue::Long(to)])?.l()?;
                string(env, said)
            })?;
            Ok(said.as_array().into_iter().flatten().filter_map(|pair| Some((pair[0].as_i64()?, pair[1].as_i64()?))).collect())
        }
        fn note(&self, metric: &Metric) -> Option<&'static str> {
            Some(if metric.name == "distance" { "Every distance the user's apps wrote to Health Connect, cycling included. It has only what they write there, and shows this app nothing from more than 30 days before the user first allowed it." } else { "Health Connect has only what the user's fitness apps write there, and shows this app nothing from more than 30 days before the user first allowed it." })
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;

    const HOUR: i64 = 3_600_000;
    /// 2026-12-28T10:00+01:00.
    const NOW: i64 = 20_815 * DAY + 9 * HOUR;

    struct Fake {
        access: Access,
        days: Vec<(i64, f64)>,
        slept: Vec<(i64, i64)>,
        asked: RefCell<Vec<String>>,
    }

    impl Source for Fake {
        fn access(&self, metric: &Metric, ask: bool) -> Result<Access, String> {
            self.asked.borrow_mut().push(format!("{} {ask}", metric.name));
            Ok(self.access)
        }
        fn days(&self, _: &Metric, first: i64, after: i64) -> Result<Vec<(i64, f64)>, String> {
            Ok(self.days.iter().copied().filter(|(day, _)| (first..after).contains(day)).collect())
        }
        fn slept(&self, from: i64, to: i64) -> Result<Vec<(i64, i64)>, String> {
            Ok(self.slept.iter().copied().filter(|(began, _)| (from..to).contains(began)).collect())
        }
        fn note(&self, _: &Metric) -> Option<&'static str> {
            None
        }
    }

    fn fake() -> Fake {
        Fake { access: Access::Granted, days: vec![(20_813, 8_123.4), (20_815, 1_200.0)], slept: Vec::new(), asked: RefCell::default() }
    }

    fn ask(source: &Fake, args: Value) -> Result<Value, String> {
        answer(source, &args, true, NOW, &|_| 3600)
    }

    #[test]
    fn a_day_has_its_number_or_none() {
        let said = ask(&fake(), json!({ "metric": "steps", "days": 3 })).unwrap();
        assert_eq!(said["days"], json!([{ "date": "2026-12-26", "value": 8123 }, { "date": "2026-12-27", "value": null }, { "date": "2026-12-28", "value": 1200 }]));
        assert_eq!(said["notes"].as_array().unwrap().len(), 2);
        // Up to a day that is over.
        let said = ask(&fake(), json!({ "metric": "weight", "days": 1, "end": "2026-12-26" })).unwrap();
        assert_eq!((&said["days"], &said["notes"]), (&json!([{ "date": "2026-12-26", "value": 8123.4 }]), &json!([])));
        assert_eq!(ask(&fake(), json!({ "metric": "steps" })).unwrap()["days"].as_array().unwrap().len(), 7);
        for wrong in [json!({}), json!({ "metric": "mood" }), json!({ "metric": "steps", "days": 0 }), json!({ "metric": "steps", "days": 32 }), json!({ "metric": "steps", "days": 1.5 }), json!({ "metric": "steps", "end": "2026-12-29" }), json!({ "metric": "steps", "end": "2026-12-28T10:00" })] {
            assert!(ask(&fake(), wrong.clone()).is_err(), "{wrong}");
        }
    }

    #[test]
    fn a_night_noticed_twice_counts_once_and_on_both_its_days() {
        let midnight = 20_815 * DAY - HOUR;
        let slept = vec![(midnight - HOUR, midnight + 2 * HOUR), (midnight - 30 * 60_000, midnight + 3 * HOUR), (midnight + 4 * HOUR, midnight + 5 * HOUR), (midnight + 5 * HOUR, midnight + 5 * HOUR)];
        let said = ask(&Fake { slept, ..fake() }, json!({ "metric": "sleep", "days": 3 })).unwrap();
        assert_eq!(said["days"], json!([{ "date": "2026-12-26", "value": null }, { "date": "2026-12-27", "value": 60 }, { "date": "2026-12-28", "value": 240 }]));
        // The part of a night that began before the first day.
        let said = ask(&Fake { slept: vec![(midnight - HOUR, midnight + HOUR)], ..fake() }, json!({ "metric": "sleep", "days": 1 })).unwrap();
        assert_eq!(said["days"][0]["value"], 60);
    }

    #[test]
    fn a_day_is_as_long_as_the_clocks_make_it() {
        // Berlin on 2026-03-29, which has 23 hours.
        let zone: Zone = &|at| if at >= 1_774_746_000_000 { 7200 } else { 3600 };
        let day = times::day_of(1_774_746_000_000, zone);
        let all = vec![(times::midnight(day, zone) - DAY, times::midnight(day + 1, zone) + DAY)];
        assert_eq!(asleep(all, day, day + 1, zone), [(day, 23.0 * 60.0)]);
    }

    #[test]
    fn the_system_asks_only_where_the_person_is() {
        let unasked = Fake { access: Access::Unasked, ..fake() };
        assert_eq!(answer(&unasked, &json!({ "metric": "steps" }), false, NOW, &|_| 0).unwrap(), json!({ "status": "default" }));
        assert_eq!(ask(&Fake { access: Access::Denied, ..fake() }, json!({ "metric": "steps" })).unwrap(), json!({ "status": "denied" }));
        assert_eq!(*unasked.asked.borrow(), ["steps false"]);
    }
}
