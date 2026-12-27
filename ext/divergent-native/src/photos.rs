//! Finding photos on an iPhone or iPad (docs/architecture/capabilities.md "Device tools"): what the system reads and sees in
//! each is kept in an index on the device, and a search goes over that. A bot hears how many match, and when they were taken;
//! the photos, what is in them and their names in the library stay here.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::calendar::times::{self, Moment, Zone};

pub const TOOL: &str = "photos_search";

const MOST: usize = 24;
/// The most that is kept of a photo's text, in characters.
const TEXT: usize = 4_000;
/// Words that say nothing of what is on a photo.
const EMPTY: &[&str] = &["a", "an", "the", "of", "my", "me", "in", "on", "at", "with", "and", "or", "for", "from", "to", "photo", "photos", "picture", "pictures", "image", "images", "find", "show"];

/// A photo as the library lists it.
#[derive(Deserialize, Clone, Debug, PartialEq)]
pub struct Photo {
    pub id: String,
    /// When it was taken, in ms.
    pub made: Option<i64>,
    pub changed: i64,
    pub favorite: bool,
    pub screenshot: bool,
}

/// What was seen in one, as a line of the index.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
struct Seen {
    id: String,
    /// When the photo was last changed as it was looked at: one changed since is looked at again.
    changed: i64,
    text: String,
    labels: BTreeMap<String, f32>,
}

/// Where the photos are.
pub trait Library: Send + Sync {
    /// The latest first, without hidden ones.
    fn list(&self) -> Result<Vec<Photo>, String>;
    /// The text in one and the things on it; `None` while only iCloud has it.
    fn look(&self, id: &str) -> Result<Option<(String, BTreeMap<String, f32>)>, String>;
    /// Whether this is a time for work.
    fn calm(&self) -> bool;
    /// Keeps a folder from backups, and unreadable while the device is locked.
    fn protect(&self, folder: &Path) -> Result<(), String>;
}

#[derive(Clone, Default, Debug, PartialEq)]
pub struct Search {
    pub query: String,
    /// Other words for the same, any of which will do.
    pub also: Vec<String>,
    pub from: Option<i64>,
    /// The end of the last day.
    pub to: Option<i64>,
    pub favorites: bool,
    pub screenshots: bool,
}

impl Search {
    pub fn of(args: &Value, zone: Zone) -> Result<Search, String> {
        let query = args["query"].as_str().unwrap_or_default().trim().to_owned();
        if query.is_empty() || query.chars().count() > 200 {
            return Err("Say in a few words what is on the photo.".into());
        }
        let day = |name: &str, after: i64| match args[name].as_str().unwrap_or_default() {
            "" => Ok(None),
            text => match times::parse(text, zone) {
                Some(Moment::Day(day)) => Ok(Some(times::midnight(day + after, zone))),
                _ => Err(format!("{name} isn't a date: write 2026-12-28.")),
            },
        };
        let also = args["also"].as_array().into_iter().flatten().filter_map(Value::as_str).map(|word| word.chars().take(60).collect()).take(12).collect();
        Ok(Search { query, also, from: day("from", 0)?, to: day("to", 1)?, favorites: args["favoritesOnly"] == true, screenshots: args["screenshotsOnly"] == true })
    }
}

/// Whether a letter is of a script that is written without spaces.
fn dense(c: char) -> bool {
    matches!(c, '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{9fff}' | '\u{f900}'..='\u{faff}')
}

/// The words of a text, in lower case. What is written without spaces stays together, and so does a price.
fn words(text: &str) -> Vec<String> {
    let mut words: Vec<String> = Vec::new();
    let mut last: Option<bool> = None;
    let mut letters = text.chars().flat_map(char::to_lowercase).peekable();
    while let Some(c) = letters.next() {
        let within = c == '.' && letters.peek().is_some_and(char::is_ascii_digit) && words.last().is_some_and(|word| last.is_some() && word.ends_with(|c: char| c.is_ascii_digit()));
        if within {
            words.last_mut().expect("a number was begun").push(c);
        } else if !c.is_alphanumeric() {
            last = None;
        } else if last == Some(dense(c)) {
            words.last_mut().expect("a word was begun").push(c);
        } else {
            words.push(c.into());
            last = Some(dense(c));
        }
    }
    words
}

/// How well one word fits a photo, from 0 to 1.
fn fits(word: &str, seen: &Seen, text: &str, spoken: &HashSet<&str>) -> f32 {
    let read = if word.chars().all(dense) {
        if text.contains(word) {
            1.0
        } else {
            // 星巴克收据 finds a photo with 星巴克 on it: by the pairs of letters they share.
            let letters: Vec<char> = word.chars().collect();
            let pairs = letters.windows(2).filter(|pair| text.contains(&pair.iter().collect::<String>())).count();
            if letters.len() < 3 { 0.0 } else { 0.8 * pairs as f32 / (letters.len() - 1) as f32 }
        }
    } else if spoken.contains(word) {
        1.0
    } else if word.len() >= 4 && text.contains(word) {
        0.6
    } else {
        0.0
    };
    // Things have names such as "sports_car", and people ask for cars.
    let one = word.strip_suffix('s').filter(|one| one.len() >= 3).unwrap_or(word);
    let thing = seen.labels.iter().filter(|(name, _)| name.split('_').any(|part| part == word || part == one)).map(|(_, sure)| 0.5 + sure / 2.0).fold(0.0, f32::max);
    f32::max(read, thing)
}

/// How well a photo fits, or `None` when nothing of it does.
fn score(search: &Search, seen: &Seen) -> Option<f32> {
    let text = seen.text.to_lowercase();
    let read = words(&text);
    let spoken: HashSet<&str> = read.iter().map(String::as_str).collect();
    let mean = |asked: &str| {
        let list: Vec<String> = words(asked).into_iter().filter(|word| !EMPTY.contains(&word.as_str())).collect();
        if list.is_empty() { 0.0 } else { list.iter().map(|word| fits(word, seen, &text, &spoken)).sum::<f32>() / list.len() as f32 }
    };
    // Another word for it counts a little less than what was asked for.
    let score = search.also.iter().map(|other| 0.8 * mean(other)).fold(mean(&search.query), f32::max);
    (score >= 0.3).then_some(score)
}

/// What was found, best first.
#[derive(Default, Debug)]
pub struct Found {
    pub photos: Vec<Photo>,
    /// Not every photo was looked at yet.
    pub partial: bool,
    pub looked: usize,
    pub total: usize,
}

pub struct Index {
    library: Box<dyn Library>,
    folder: PathBuf,
    seen: Mutex<Option<HashMap<String, Seen>>>,
    /// Counts what ends a pass over the library: another one, or that searching was turned off.
    pass: AtomicU64,
    running: Mutex<()>,
}

impl Index {
    pub fn new(library: Box<dyn Library>, folder: PathBuf) -> Arc<Index> {
        Arc::new(Index { library, folder, seen: Mutex::new(None), pass: AtomicU64::new(0), running: Mutex::new(()) })
    }

    fn file(&self) -> PathBuf {
        self.folder.join("index.jsonl")
    }

    /// Goes over what is kept, reading it the first time. A line cut off by a crash is as if it never was.
    fn with<T>(&self, work: impl FnOnce(&mut HashMap<String, Seen>) -> T) -> T {
        let mut seen = self.seen.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        work(seen.get_or_insert_with(|| {
            let text = std::fs::read_to_string(self.file()).unwrap_or_default();
            text.lines().filter_map(|line| serde_json::from_str::<Seen>(line).ok()).map(|seen| (seen.id.clone(), seen)).collect()
        }))
    }

    /// Drops what is no longer in the library. Resolves how many of the photos there are were looked at as they are now.
    fn prune(&self, photos: &[Photo]) -> usize {
        let there: HashMap<&str, i64> = photos.iter().map(|photo| (photo.id.as_str(), photo.changed)).collect();
        self.with(|seen| {
            let before = seen.len();
            seen.retain(|id, seen| there.get(id.as_str()) == Some(&seen.changed));
            if seen.len() < before {
                let lines: String = seen.values().map(|seen| format!("{}\n", json!(seen))).collect();
                let new = self.folder.join("index.new");
                let _ = std::fs::write(&new, lines).and_then(|()| std::fs::rename(&new, self.file()));
            }
            seen.len()
        })
    }

    /// Looks at every photo that wasn't yet, the latest first. Ends early when another pass begins or searching is turned
    /// off. Resolves how many it looked at.
    pub fn look(&self) -> Result<usize, String> {
        let pass = self.pass.fetch_add(1, Ordering::SeqCst) + 1;
        let _one = self.running.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let photos = self.library.list()?;
        if self.pass.load(Ordering::SeqCst) != pass {
            return Ok(0);
        }
        std::fs::create_dir_all(&self.folder).map_err(|e| e.to_string())?;
        self.library.protect(&self.folder)?;
        self.prune(&photos);
        let mut looked = 0;
        for photo in photos {
            if self.with(|seen| seen.contains_key(&photo.id)) {
                continue;
            }
            if !self.library.calm() {
                break;
            }
            let Some((text, labels)) = self.library.look(&photo.id)? else { continue };
            let seen = Seen { id: photo.id, changed: photo.changed, text: text.chars().take(TEXT).collect(), labels };
            // The person may have turned it off meanwhile, which deleted everything.
            let kept = self.with(|all| {
                if self.pass.load(Ordering::SeqCst) != pass {
                    return Ok(false);
                }
                let mut file = std::fs::File::options().create(true).append(true).open(self.file()).map_err(|e| e.to_string())?;
                writeln!(file, "{}", json!(seen)).map_err(|e| e.to_string())?;
                all.insert(seen.id.clone(), seen);
                Ok::<_, String>(true)
            })?;
            if !kept {
                break;
            }
            looked += 1;
        }
        Ok(looked)
    }

    /// Deletes all that is kept.
    pub fn forget(&self) {
        self.pass.fetch_add(1, Ordering::SeqCst);
        self.with(|seen| {
            seen.clear();
            let _ = std::fs::remove_dir_all(&self.folder);
        });
    }

    pub fn search(&self, search: &Search, limit: usize) -> Result<Found, String> {
        let photos = self.library.list()?;
        let looked = self.prune(&photos);
        let total = photos.len();
        let mut found: Vec<(f32, Photo)> = self.with(|seen| {
            photos
                .into_iter()
                .filter(|photo| (!search.favorites || photo.favorite) && (!search.screenshots || photo.screenshot))
                .filter(|photo| search.from.is_none_or(|from| photo.made.is_some_and(|made| made >= from)) && search.to.is_none_or(|to| photo.made.is_some_and(|made| made < to)))
                .filter_map(|photo| Some((score(search, seen.get(&photo.id)?)?, photo)))
                .collect()
        });
        // The latest of those that fit as well.
        found.sort_by(|(a, one), (b, other)| b.total_cmp(a).then(other.made.cmp(&one.made)));
        found.truncate(limit);
        Ok(Found { photos: found.into_iter().map(|(_, photo)| photo).collect(), partial: looked < total, looked, total })
    }
}

/// What a bot hears of it: the order, and when each was taken. `limited`: the person let the app see some photos only.
pub fn told(found: &Found, limited: bool, zone: Zone) -> Value {
    let results: Vec<Value> = found.photos.iter().enumerate().map(|(i, photo)| json!({ "rank": i + 1, "date": photo.made.map(|made| times::write_day(times::day_of(made, zone))) })).collect();
    json!({ "status": "granted", "results": results, "limitedAccess": limited, "partial": found.partial })
}

pub fn limit_of(args: &Value) -> usize {
    args["limit"].as_u64().map_or(8, |limit| (limit as usize).clamp(1, MOST))
}

/// The library of this device, through `ios/Photos.swift`.
#[cfg(target_os = "ios")]
pub mod device {
    use std::sync::OnceLock;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::swift;

    unsafe extern "C" {
        fn divergent_photos_ask(request: *const std::ffi::c_char, context: *mut std::ffi::c_void, done: extern "C" fn(*mut std::ffi::c_void, *const std::ffi::c_char));
    }

    const WITHIN: Duration = Duration::from_secs(60);
    /// The person may take their time over the system's question.
    const ANSWER: Duration = Duration::from_secs(75);
    /// How long after a pass the app coming back begins another.
    const AGAIN: Duration = Duration::from_secs(5 * 60);
    /// The most pictures the app's own page shows.
    const SHOWN: usize = 60;

    static ON: AtomicBool = AtomicBool::new(false);
    static WORKING: AtomicBool = AtomicBool::new(false);
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);

    fn ask(request: Value, within: Duration) -> Result<Value, String> {
        swift::ask(divergent_photos_ask, &request, within)
    }

    struct System;
    impl Library for System {
        fn list(&self) -> Result<Vec<Photo>, String> {
            serde_json::from_value(ask(json!({ "op": "list" }), WITHIN)?["photos"].take()).map_err(|e| e.to_string())
        }
        fn look(&self, id: &str) -> Result<Option<(String, BTreeMap<String, f32>)>, String> {
            let mut said = ask(json!({ "op": "look", "id": id }), WITHIN)?;
            if said["away"] == true {
                return Ok(None);
            }
            Ok(Some((said["text"].as_str().unwrap_or_default().to_owned(), serde_json::from_value(said["labels"].take()).unwrap_or_default())))
        }
        fn calm(&self) -> bool {
            ask(json!({ "op": "calm" }), WITHIN).is_ok_and(|said| said["calm"] == true)
        }
        fn protect(&self, folder: &Path) -> Result<(), String> {
            ask(json!({ "op": "protect", "path": folder.to_string_lossy() }), WITHIN).map(drop)
        }
    }

    fn index() -> Option<&'static Arc<Index>> {
        static INDEX: OnceLock<Arc<Index>> = OnceLock::new();
        if INDEX.get().is_none() {
            let folder = crate::secrets::folder()?.join("photos");
            let _ = INDEX.set(Index::new(Box::new(System), folder));
        }
        INDEX.get()
    }

    /// `granted`, `limited`, `default` or `denied`.
    fn access(asks: bool) -> String {
        let status = |op: &str, within| ask(json!({ "op": op }), within).ok().and_then(|said| said["status"].as_str().map(str::to_owned)).unwrap_or_else(|| "denied".into());
        let now = status("access", WITHIN);
        if now == "default" && asks { status("permit", ANSWER) } else { now }
    }

    fn may(status: &str) -> bool {
        matches!(status, "granted" | "limited")
    }

    /// Bots may search photos, or no longer: then nothing is kept.
    pub fn turn(on: bool) {
        ON.store(on, Ordering::SeqCst);
        if on {
            work();
        } else if let Some(index) = index() {
            std::thread::spawn(|| index.forget());
        }
    }

    /// The app is on screen again: photos may have come.
    pub fn back() {
        if LAST.lock().unwrap().is_none_or(|at| at.elapsed() > AGAIN) {
            work();
        }
    }

    fn work() {
        if !ON.load(Ordering::SeqCst) || WORKING.swap(true, Ordering::SeqCst) {
            return;
        }
        std::thread::spawn(|| {
            if may(&access(false))
                && let Some(index) = index()
            {
                match index.look() {
                    Ok(count) => log::info!("looked at {count} photos"),
                    Err(error) => log::info!("photos can't be looked at now: {error}"),
                }
                *LAST.lock().unwrap() = Some(Instant::now());
            }
            WORKING.store(false, Ordering::SeqCst);
        });
    }

    /// What the bots' tool answers.
    pub fn run(args: &Value, here: bool) -> Result<Value, String> {
        let search = Search::of(args, &crate::calendar::zone)?;
        let status = access(here);
        if !may(&status) {
            return Ok(json!({ "status": status }));
        }
        work();
        let found = index().ok_or("The app isn't ready.")?.search(&search, limit_of(args))?;
        Ok(told(&found, status == "limited", &crate::calendar::zone))
    }

    /// For the app's own page: `{ status, looked, total, photos: { id, date }[] }`. Without words, only how far it is.
    pub fn page(args: &Value) -> Result<Value, String> {
        let status = access(args["ask"] == true);
        if !may(&status) {
            return Ok(json!({ "status": status, "looked": 0, "total": 0, "photos": [] }));
        }
        work();
        let words = args["query"].as_str().is_some_and(|query| !query.trim().is_empty());
        let (search, limit) = if words { (Search::of(args, &crate::calendar::zone)?, SHOWN) } else { (Search::default(), 0) };
        let found = index().ok_or("The app isn't ready.")?.search(&search, limit)?;
        Ok(json!({ "status": status, "looked": found.looked, "total": found.total, "photos": found.photos.iter().map(|photo| json!({ "id": photo.id, "date": photo.made })).collect::<Vec<_>>() }))
    }

    /// A photo as JPEG in base64, at most `side` pixels; null while only iCloud has it.
    pub fn picture(id: &str, side: u32) -> Result<Value, String> {
        Ok(ask(json!({ "op": "picture", "id": id, "side": side.min(2_000) }), WITHIN)?["data"].take())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DAY: i64 = 86_400_000;

    #[derive(Default)]
    struct Fake {
        photos: Mutex<Vec<(Photo, &'static str, &'static [(&'static str, f32)])>>,
        looked: Mutex<Vec<String>>,
        away: Mutex<Vec<String>>,
        hot: std::sync::atomic::AtomicBool,
    }

    impl Library for Arc<Fake> {
        fn list(&self) -> Result<Vec<Photo>, String> {
            Ok(self.photos.lock().unwrap().iter().map(|(photo, _, _)| photo.clone()).collect())
        }
        fn look(&self, id: &str) -> Result<Option<(String, BTreeMap<String, f32>)>, String> {
            if self.away.lock().unwrap().iter().any(|away| away == id) {
                return Ok(None);
            }
            self.looked.lock().unwrap().push(id.to_owned());
            let photos = self.photos.lock().unwrap();
            let (_, text, labels) = photos.iter().find(|(photo, _, _)| photo.id == id).ok_or("gone")?;
            Ok(Some(((*text).to_owned(), labels.iter().map(|(name, sure)| ((*name).to_owned(), *sure)).collect())))
        }
        fn calm(&self) -> bool {
            !self.hot.load(Ordering::SeqCst)
        }
        fn protect(&self, _: &Path) -> Result<(), String> {
            Ok(())
        }
    }

    fn photo(id: &str, day: i64) -> Photo {
        Photo { id: id.into(), made: Some(day * DAY + 1), changed: 1, favorite: false, screenshot: false }
    }

    fn library(name: &str) -> (Arc<Fake>, Arc<Index>, PathBuf) {
        let fake = Arc::new(Fake::default());
        *fake.photos.lock().unwrap() = vec![
            (photo("coffee", 20_004), "STARBUCKS COFFEE\nTOTAL $4.50", &[("document", 0.6), ("receipt", 0.4)]),
            (Photo { favorite: true, ..photo("car", 20_003) }, "", &[("sports_car", 0.9), ("outdoor", 0.9)]),
            (Photo { screenshot: true, ..photo("chat", 20_002) }, "发票 小票\n合计：¥58.00", &[("screenshot", 0.9)]),
            (photo("groceries", 20_001), "Milk 2.00\nTotal 12.00\nReceipt No. 7", &[("document", 0.7)]),
            (Photo { made: None, ..photo("old", 0) }, "receipts of 1998", &[]),
        ];
        let folder = std::env::temp_dir().join(format!("divergent-photos-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        (fake.clone(), Index::new(Box::new(fake), folder.clone()), folder)
    }

    fn ids(index: &Index, args: Value) -> Vec<String> {
        index.search(&Search::of(&args, &|_| 0).unwrap(), 24).unwrap().photos.into_iter().map(|photo| photo.id).collect()
    }

    #[test]
    fn photos_are_found_by_what_is_written_and_what_is_on_them() {
        let (_, index, folder) = library("found");
        assert_eq!(index.look(), Ok(5));
        assert_eq!(ids(&index, json!({ "query": "my receipt" })), ["groceries", "coffee", "old"]);
        // All of what was asked for goes before a part of it.
        assert_eq!(ids(&index, json!({ "query": "Starbucks receipt" }))[0], "coffee");
        assert_eq!(ids(&index, json!({ "query": "cars" })), ["car"]);
        assert_eq!(ids(&index, json!({ "query": "a blue car" })), ["car"]);
        assert_eq!(ids(&index, json!({ "query": "vehicle" })), Vec::<String>::new());
        assert_eq!(ids(&index, json!({ "query": "vehicle", "also": ["car", "truck"] })), ["car"]);
        assert_eq!(ids(&index, json!({ "query": "小票" })), ["chat"]);
        assert_eq!(ids(&index, json!({ "query": "超市小票" })), Vec::<String>::new());
        assert_eq!(ids(&index, json!({ "query": "12.00" })), ["groceries"]);
        // By when, and what kind.
        assert_eq!(ids(&index, json!({ "query": "receipt", "from": "2024-10-04", "to": "2024-10-05" })), ["groceries"]);
        assert_eq!(ids(&index, json!({ "query": "receipt", "to": "2024-10-04" })), Vec::<String>::new());
        assert_eq!(ids(&index, json!({ "query": "合计", "screenshotsOnly": true })), ["chat"]);
        assert_eq!(ids(&index, json!({ "query": "receipt", "favoritesOnly": true })), Vec::<String>::new());
        for wrong in [json!({ "query": " " }), json!({ "query": "x", "from": "soon" }), json!({ "query": "x", "to": "2024-10-05T10:00" })] {
            assert!(Search::of(&wrong, &|_| 0).is_err());
        }
        let _ = std::fs::remove_dir_all(folder);
    }

    #[test]
    fn a_bot_hears_ranks_and_dates_and_nothing_of_the_photos() {
        let (_, index, folder) = library("told");
        index.look().unwrap();
        let found = index.search(&Search::of(&json!({ "query": "receipt" }), &|_| 0).unwrap(), limit_of(&json!({ "limit": 2 }))).unwrap();
        let told = told(&found, true, &|_| 0);
        assert_eq!(told, json!({ "status": "granted", "results": [{ "rank": 1, "date": "2024-10-05" }, { "rank": 2, "date": "2024-10-08" }], "limitedAccess": true, "partial": false }));
        assert_eq!((limit_of(&json!({})), limit_of(&json!({ "limit": 0 })), limit_of(&json!({ "limit": 99 }))), (8, 1, 24));
        let _ = std::fs::remove_dir_all(folder);
    }

    #[test]
    fn the_index_follows_the_library_and_goes_when_it_is_turned_off() {
        let (fake, index, folder) = library("follows");
        *fake.away.lock().unwrap() = vec!["car".into()];
        assert_eq!(index.look(), Ok(4));
        assert!(index.search(&Search::default(), 0).unwrap().partial);
        fake.away.lock().unwrap().clear();
        // Another start of the app reads what was kept, but for a line a crash cut off.
        let mut file = std::fs::File::options().append(true).open(folder.join("index.jsonl")).unwrap();
        file.write_all(b"{\"id\":\"ca").unwrap();
        let again = Index::new(Box::new(fake.clone()), folder.clone());
        fake.looked.lock().unwrap().clear();
        assert_eq!(again.look(), Ok(1));
        assert_eq!(*fake.looked.lock().unwrap(), ["car"]);
        // One that was edited is looked at again; one that is gone isn't found.
        {
            let mut photos = fake.photos.lock().unwrap();
            photos.retain(|(photo, _, _)| photo.id != "groceries");
            (photos[0].0.changed, photos[0].1) = (2, "Tea");
        }
        assert_eq!(ids(&again, json!({ "query": "receipt" })), ["old"]);
        assert!(!std::fs::read_to_string(folder.join("index.jsonl")).unwrap().contains("Milk"));
        // Not while the phone is hot.
        fake.hot.store(true, Ordering::SeqCst);
        assert_eq!(again.look(), Ok(0));
        fake.hot.store(false, Ordering::SeqCst);
        assert_eq!(again.look(), Ok(1));
        assert_eq!(ids(&again, json!({ "query": "tea" })), ["coffee"]);
        again.forget();
        assert!(!folder.exists() && ids(&again, json!({ "query": "tea" })).is_empty());
    }
}
