//! Opening directions in a map app of this device (docs/architecture/capabilities.md "Device tools"): Apple Maps, Google Maps
//! or Amap. Which address says that to which app is decided here.

use serde_json::{Value, json};

pub const TOOL: &str = "maps_open";

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum App {
    Apple,
    Google,
    Amap,
}

impl App {
    fn name(self) -> &'static str {
        match self {
            App::Apple => "Apple Maps",
            App::Google => "Google Maps",
            App::Amap => "Amap",
        }
    }
}

#[derive(Debug, PartialEq)]
struct Way {
    to: String,
    /// Latitude and longitude as Amap has them, which are shifted from the world's in China.
    at: Option<(f64, f64)>,
    by: String,
}

fn escape(text: &str) -> String {
    text.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

impl Way {
    fn of(args: &Value) -> Result<Way, String> {
        let to = args["to"].as_str().unwrap_or_default().trim().to_owned();
        if to.is_empty() || to.chars().count() > 200 {
            return Err("Say where to: a place's name with its street or city.".into());
        }
        let at = match (args["amap_latitude"].as_f64(), args["amap_longitude"].as_f64()) {
            (Some(lat), Some(lon)) if lat.abs() <= 90.0 && lon.abs() <= 180.0 => Some((lat, lon)),
            (None, None) => None,
            _ => return Err("A position has a latitude and a longitude.".into()),
        };
        Ok(Way { to, at, by: args["by"].as_str().unwrap_or("car").into() })
    }

    fn pick(&self, words: [&'static str; 4]) -> &'static str {
        match self.by.as_str() {
            "foot" => words[1],
            "transit" => words[2],
            "bike" => words[3],
            _ => words[0],
        }
    }

    /// The address that opens it. `android`: Amap goes by another name there.
    fn url(&self, app: App, android: bool) -> String {
        let to = escape(&self.to);
        match app {
            App::Apple => format!("https://maps.apple.com/?daddr={to}&dirflg={}", self.pick(["d", "w", "r", "c"])),
            App::Google => format!("https://www.google.com/maps/dir/?api=1&destination={to}&travelmode={}", self.pick(["driving", "walking", "transit", "bicycling"])),
            App::Amap => match self.at {
                Some((lat, lon)) => format!("{}?sourceApplication=Divergent&dname={to}&dlat={lat}&dlon={lon}&dev=0&t={}", if android { "amapuri://route/plan/" } else { "iosamap://path" }, self.pick(["0", "2", "1", "3"])),
                // Without a position it looks the place up, and the person starts from there.
                None if android => format!("androidamap://poi?sourceApplication=Divergent&keywords={to}&dev=0"),
                None => format!("iosamap://poi?sourceApplication=Divergent&name={to}&dev=0"),
            },
        }
    }

    /// One that any browser takes, for the Thread.
    fn link(&self, app: App) -> String {
        match (app, self.at) {
            (App::Amap, Some((lat, lon))) => format!("https://uri.amap.com/navigation?to={lon},{lat},{}&mode={}&callnative=1", escape(&self.to), self.pick(["car", "walk", "bus", "ride"])),
            (App::Amap, None) => format!("https://uri.amap.com/search?keyword={}&callnative=1", escape(&self.to)),
            _ => self.url(app, false),
        }
    }
}

/// What to try, first to last: the app that was named, else Amap for a place it found, else the system's usual one.
fn apps(args: &Value, way: &Way, usual: App) -> Vec<App> {
    let first = match args["app"].as_str() {
        Some("apple") => App::Apple,
        Some("google") => App::Google,
        Some("amap") => App::Amap,
        _ if way.at.is_some() => App::Amap,
        _ => usual,
    };
    if first == usual { vec![first] } else { vec![first, usual] }
}

/// What became of an address: opened, no app for it, or this app isn't on screen.
pub enum Opened {
    Yes,
    No,
    #[cfg_attr(not(any(target_os = "ios", target_os = "android")), allow(dead_code))]
    Away,
}

fn answer(args: &Value, usual: App, android: bool, open: impl Fn(App, &str) -> Result<Opened, String>) -> Result<Value, String> {
    let way = Way::of(args)?;
    let apps = apps(args, &way, usual);
    for app in &apps {
        match open(*app, &way.url(*app, android))? {
            Opened::Yes => return Ok(json!({ "status": "granted", "opened": app.name(), "to": way.to })),
            Opened::No => {}
            Opened::Away => return Err(format!("unavailable: Divergent isn't on that device's screen, so it can't open a map. Give the user this link instead: {}", way.link(*app))),
        }
    }
    Err(format!("No map app took it. Give the user this link instead: {}", way.link(apps[0])))
}

/// Whether this device can open one.
pub const HERE: bool = cfg!(any(target_os = "ios", target_os = "android", target_os = "macos"));

pub fn run(args: &Value) -> Result<Value, String> {
    #[cfg(target_os = "ios")]
    {
        unsafe extern "C" {
            fn divergent_open_ask(request: *const std::ffi::c_char, context: *mut std::ffi::c_void, done: extern "C" fn(*mut std::ffi::c_void, *const std::ffi::c_char));
        }
        answer(args, App::Apple, false, |_, url| {
            let said = crate::swift::ask(divergent_open_ask, &json!({ "url": url }), std::time::Duration::from_secs(20))?;
            Ok(if said["away"] == true { Opened::Away } else if said["opened"] == true { Opened::Yes } else { Opened::No })
        })
    }
    #[cfg(target_os = "android")]
    {
        answer(args, App::Google, true, |app, url| {
            if !crate::alarms::on_screen() {
                return Ok(Opened::Away);
            }
            // Google's address opens in a browser on a phone without the app.
            let package = if app == App::Amap { "com.autonavi.minimap" } else { "" };
            Ok(if crate::music::android::open(url, package) { Opened::Yes } else { Opened::No })
        })
    }
    #[cfg(target_os = "macos")]
    {
        // Amap has no app there that takes an address.
        answer(args, App::Apple, false, |app, url| {
            let done = app != App::Amap && std::process::Command::new("/usr/bin/open").arg(url).status().is_ok_and(|status| status.success());
            Ok(if done { Opened::Yes } else { Opened::No })
        })
    }
    #[cfg(not(any(target_os = "ios", target_os = "android", target_os = "macos")))]
    {
        let _ = args;
        Err("unavailable: this device has no maps".into())
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;

    #[test]
    fn directions_open_in_the_app_that_was_named_or_that_knows_the_place() {
        let tried = RefCell::new(Vec::new());
        let ask = |args: Value, usual: App, android: bool, has: &[App]| {
            tried.borrow_mut().clear();
            answer(&args, usual, android, |app, url| {
                tried.borrow_mut().push(url.to_owned());
                Ok(if has.contains(&app) { Opened::Yes } else { Opened::No })
            })
        };
        let all = [App::Apple, App::Google, App::Amap];
        let said = ask(json!({ "to": "Tiergarten, Berlin", "by": "foot" }), App::Apple, false, &all).unwrap();
        assert_eq!(said["opened"], "Apple Maps");
        assert_eq!(*tried.borrow(), ["https://maps.apple.com/?daddr=Tiergarten%2C%20Berlin&dirflg=w"]);
        ask(json!({ "to": "a&b" }), App::Google, true, &all).unwrap();
        assert_eq!(*tried.borrow(), ["https://www.google.com/maps/dir/?api=1&destination=a%26b&travelmode=driving"]);
        // A place Amap found is one only Amap has right; without the app the usual one goes by the name.
        let found = json!({ "to": "永辉超市", "amap_latitude": 31.2, "amap_longitude": 121.5, "by": "transit" });
        ask(found.clone(), App::Google, true, &all).unwrap();
        assert_eq!(*tried.borrow(), ["amapuri://route/plan/?sourceApplication=Divergent&dname=%E6%B0%B8%E8%BE%89%E8%B6%85%E5%B8%82&dlat=31.2&dlon=121.5&dev=0&t=1"]);
        let said = ask(found, App::Apple, false, &[App::Apple]).unwrap();
        assert_eq!((said["opened"].as_str(), tried.borrow().len()), (Some("Apple Maps"), 2));
        assert!(tried.borrow()[0].starts_with("iosamap://path?") && !tried.borrow()[1].contains("31.2"));
        assert!(ask(json!({ "to": "x", "app": "amap" }), App::Google, true, &[]).unwrap_err().contains("https://uri.amap.com/search?keyword=x"));
        for wrong in [json!({}), json!({ "to": " " }), json!({ "to": "x", "amap_latitude": 1.0 }), json!({ "to": "x", "amap_latitude": 91.0, "amap_longitude": 1.0 })] {
            assert!(ask(wrong, App::Apple, false, &all).is_err());
        }
        assert!(answer(&json!({ "to": "x" }), App::Apple, false, |_, _| Ok(Opened::Away)).unwrap_err().contains("this link instead: https://maps.apple.com/?daddr=x"));
    }
}
