//! The setup kit format, `divergent.setup-kit` version 1 (docs/architecture/setup-kits.md "What a kit holds").
//!
//! Parsing is strict: a kit is untrusted input, so anything this parser doesn't know is refused rather than ignored.
//! It refuses unknown fields at any level, fields a kit must never carry, another format or version, duplicate object
//! keys, duplicate names, text over each field's limit, NUL characters, invalid schedules and unknown time zones. The
//! agent then checks every text field against the vault's credential filter, and which rows this device can set.
//!
//! The kit's keys are taken out here and never put back: [`Parsed::redacted`] is the kit with each key replaced by
//! its provider's name, the only form JavaScript ever receives.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};
use zeroize::Zeroizing;

pub const FORMAT: &str = "divergent.setup-kit";
pub const VERSION: u64 = 1;
/// A kit's largest size as UTF-8 JSON.
pub const MAX_BYTES: usize = 256 * 1024;

/// Providers whose key a kit may carry: the model providers and the service keys Settings takes.
pub const KEY_PROVIDERS: &[&str] = &["openai", "openrouter", "deepseek", "brave", "amap"];
pub const MODEL_PROVIDERS: &[&str] = &["openai", "openrouter", "deepseek"];
pub const TIERS: &[&str] = &["fast", "smart", "cheap", "classifier"];
/// Device tool groups a kit may turn on. Weather is always on; the local shell and SSH are never in a kit.
pub const TOOL_GROUPS: &[&str] = &["calendar", "reminders", "location", "health", "photos", "alarms", "music", "maps", "shortcuts", "messages"];
/// Write policies a kit may set. `allow` is never one: a kit can't grant.
pub const POLICIES: &[&str] = &["ask", "review"];
pub const DELIVERIES: &[&str] = &["direct", "assistant", "silent"];
pub const TASKS_PROVIDERS: &[&str] = &["apple-reminders", "google-tasks", "caldav"];
/// The access groups a kit's bot may be given, besides `mcp:<name>` of a server in the same kit.
pub const BOT_GROUPS: &[&str] = &["web"];

/// The default bot's name, which `skills[].bot` and `routines[].bot` use for Jarvis.
pub const JARVIS: &str = "Jarvis";

pub const MAX_BOTS: usize = 8;
pub const MAX_SKILLS: usize = 32;
pub const MAX_ROUTINES: usize = 32;
pub const MAX_MCP_SERVERS: usize = 16;

/// What a kit must never carry, by field name, with what to tell the person ([`What a kit holds`]).
const NEVER: &[(&str, &str)] = &[
    ("thread", "a Thread"),
    ("messages", "messages"),
    ("items", "messages"),
    ("facts", "Facts"),
    ("notes", "notes"),
    ("assets", "assets"),
    ("datasets", "datasets"),
    ("grants", "tool grants"),
    ("away", "away mode"),
    ("away_mode", "away mode"),
    ("webhooks", "webhooks"),
    ("ssh", "SSH hosts"),
    ("ssh_hosts", "SSH hosts"),
    ("shell", "the local shell"),
    ("local_shell", "the local shell"),
    ("command", "a stdio MCP server"),
    ("args", "a stdio MCP server"),
    ("env", "a stdio MCP server"),
    ("token", "an MCP token"),
    ("tokens", "MCP tokens"),
    ("headers", "an MCP token"),
    ("authorization", "an MCP token"),
    ("account", "a Tasks provider account"),
    ("accounts", "Tasks provider accounts"),
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KitError(pub String);

impl fmt::Display for KitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<KitError> for String {
    fn from(error: KitError) -> String {
        error.0
    }
}

fn fail<T>(message: impl Into<String>) -> Result<T, KitError> {
    Err(KitError(message.into()))
}

/// A kit that passed parsing.
pub struct Parsed {
    /// The kit with each key replaced by its provider's name.
    pub redacted: Value,
    /// The kit's keys by provider, kept only in Rust.
    pub keys: BTreeMap<String, Zeroizing<String>>,
}

impl fmt::Debug for Parsed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Parsed").field("redacted", &self.redacted).field("keys", &self.keys.keys().collect::<Vec<_>>()).finish()
    }
}

impl Parsed {
    /// The digest of the redacted kit, which the preview and the apply must agree on.
    pub fn digest(&self) -> String {
        digest(&self.redacted)
    }
}

/// SHA-256 of a value's canonical JSON, in hex.
pub fn digest(value: &Value) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(canonical(value).as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

/// A value as JSON with object keys sorted by their UTF-8 bytes and no whitespace, whatever order the map keeps.
pub fn canonical(value: &Value) -> String {
    let mut out = String::new();
    write_canonical(value, &mut out);
    out
}

fn write_canonical(value: &Value, out: &mut String) {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (i, key) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&Value::String(key.clone()).to_string());
                out.push(':');
                write_canonical(&map[key], out);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        other => out.push_str(&other.to_string()),
    }
}

/// Parses a kit's bytes.
pub fn parse(bytes: &[u8]) -> Result<Parsed, KitError> {
    if bytes.len() > MAX_BYTES {
        return fail("This setup kit is larger than 256 KiB.");
    }
    let text = std::str::from_utf8(bytes).map_err(|_| KitError("This setup kit isn't UTF-8 text.".into()))?;
    let Strict(value) = serde_json::from_str::<Strict>(text).map_err(|e| KitError(format!("This setup kit isn't valid: {e}")))?;
    let mut value = value;
    let root = value.as_object_mut().ok_or_else(|| KitError("A setup kit is a JSON object.".into()))?;
    match root.get("format") {
        Some(Value::String(f)) if f == FORMAT => {}
        _ => return fail("This isn't a Divergent setup kit."),
    }
    match root.get("version") {
        Some(Value::Number(n)) if n.as_u64() == Some(VERSION) => {}
        _ => return fail("This setup kit was made by another version of Divergent. Update the app and try again."),
    }
    check_root(root)?;
    let keys = take_keys(root)?;
    Ok(Parsed { redacted: value, keys })
}

// ---- strict JSON ----------------------------------------------------------------------------------------------

/// A JSON value whose objects have no duplicate keys and whose text has no NUL.
struct Strict(Value);

impl<'de> Deserialize<'de> for Strict {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(StrictVisitor).map(Strict)
    }
}

struct StrictVisitor;

fn no_nul<E: de::Error>(text: &str) -> Result<(), E> {
    if text.contains('\0') { Err(E::custom("a NUL character")) } else { Ok(()) }
}

impl<'de> Visitor<'de> for StrictVisitor {
    type Value = Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("JSON")
    }
    fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
        Ok(Value::Bool(v))
    }
    fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
        Ok(Value::from(v))
    }
    fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
        Ok(Value::from(v))
    }
    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Value, E> {
        serde_json::Number::from_f64(v).map(Value::Number).ok_or_else(|| E::custom("a number JSON can't hold"))
    }
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Value, E> {
        no_nul(v)?;
        Ok(Value::String(v.to_owned()))
    }
    fn visit_string<E: de::Error>(self, v: String) -> Result<Value, E> {
        no_nul(&v)?;
        Ok(Value::String(v))
    }
    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_none<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut items = Vec::new();
        while let Some(Strict(item)) = seq.next_element()? {
            items.push(item);
        }
        Ok(Value::Array(items))
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut out = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            no_nul(&key)?;
            let Strict(value) = map.next_value()?;
            if out.insert(key.clone(), value).is_some() {
                return Err(de::Error::custom(format!("the field {key} appears twice")));
            }
        }
        Ok(Value::Object(out))
    }
}

// ---- fields -----------------------------------------------------------------------------------------------------

/// Refuses any field not in `allowed`, naming what a kit must never carry when it is one of those.
fn only(object: &Map<String, Value>, allowed: &[&str], at: &str) -> Result<(), KitError> {
    for key in object.keys() {
        if allowed.contains(&key.as_str()) {
            continue;
        }
        if let Some((_, what)) = NEVER.iter().find(|(name, _)| name == key) {
            return fail(format!("A setup kit can't carry {what}."));
        }
        return fail(format!("This setup kit has a field Divergent doesn't know: {at}{key}."));
    }
    Ok(())
}

fn object<'a>(value: &'a Value, at: &str) -> Result<&'a Map<String, Value>, KitError> {
    value.as_object().ok_or_else(|| KitError(format!("{at} must be an object.")))
}

fn array<'a>(value: &'a Value, at: &str, max: usize) -> Result<&'a Vec<Value>, KitError> {
    let items = value.as_array().ok_or_else(|| KitError(format!("{at} must be a list.")))?;
    if items.len() > max {
        return fail(format!("{at} holds at most {max}."));
    }
    Ok(items)
}

/// A text field: a string of at most `max` characters, and at least one when `required`.
fn text<'a>(object: &'a Map<String, Value>, key: &str, max: usize, required: bool, at: &str) -> Result<Option<&'a str>, KitError> {
    match object.get(key) {
        None if required => fail(format!("{at}{key} is missing.")),
        None => Ok(None),
        Some(Value::String(s)) => {
            let count = s.chars().count();
            if required && s.trim().is_empty() {
                return fail(format!("{at}{key} is empty."));
            }
            if count > max {
                return fail(format!("{at}{key} is longer than {max} characters."));
            }
            Ok(Some(s.as_str()))
        }
        Some(_) => fail(format!("{at}{key} must be text.")),
    }
}

fn one_of(object: &Map<String, Value>, key: &str, options: &[&str], required: bool, at: &str) -> Result<Option<String>, KitError> {
    match text(object, key, 64, required, at)? {
        None => Ok(None),
        Some(v) if options.contains(&v) => Ok(Some(v.to_owned())),
        Some(v) => fail(format!("{at}{key} can't be {v}.")),
    }
}

/// A one-line name: no line breaks or other control characters.
fn name<'a>(object: &'a Map<String, Value>, key: &str, max: usize, at: &str) -> Result<&'a str, KitError> {
    let value = text(object, key, max, true, at)?.unwrap_or_default();
    if value.chars().any(char::is_control) {
        return fail(format!("{at}{key} must be one line."));
    }
    Ok(value)
}

fn check_root(root: &Map<String, Value>) -> Result<(), KitError> {
    only(root, &["format", "version", "name", "models", "keys", "jarvis", "bots", "skills", "routines", "tools", "tasks_provider", "home_area", "mcp_servers"], "")?;
    if root.contains_key("name") {
        name(root, "name", 80, "")?;
    }
    if let Some(models) = root.get("models") {
        check_models(object(models, "models")?)?;
    }
    if let Some(keys) = root.get("keys") {
        for (provider, key) in object(keys, "keys")? {
            if !KEY_PROVIDERS.contains(&provider.as_str()) {
                return fail(format!("A setup kit can't carry a key for {provider}."));
            }
            let key = key.as_str().ok_or_else(|| KitError(format!("keys.{provider} must be text.")))?;
            if key.is_empty() || key.chars().count() > 512 || key.chars().any(|c| c.is_whitespace() || c.is_control()) {
                return fail(format!("The {provider} key in this setup kit doesn't look like a key."));
            }
        }
    }
    if let Some(jarvis) = root.get("jarvis") {
        let jarvis = object(jarvis, "jarvis")?;
        only(jarvis, &["persona", "directions"], "jarvis.")?;
        text(jarvis, "persona", 4000, false, "jarvis.")?;
        text(jarvis, "directions", 16000, false, "jarvis.")?;
    }
    let servers = match root.get("mcp_servers") {
        Some(list) => check_servers(array(list, "mcp_servers", MAX_MCP_SERVERS)?)?,
        None => BTreeSet::new(),
    };
    let bots = match root.get("bots") {
        Some(list) => check_bots(array(list, "bots", MAX_BOTS)?, &servers)?,
        None => BTreeSet::from([JARVIS.to_lowercase()]),
    };
    if let Some(list) = root.get("skills") {
        check_skills(array(list, "skills", MAX_SKILLS)?, &bots)?;
    }
    if let Some(list) = root.get("routines") {
        check_routines(array(list, "routines", MAX_ROUTINES)?, &bots)?;
    }
    if let Some(tools) = root.get("tools") {
        check_tools(object(tools, "tools")?)?;
    }
    match root.get("tasks_provider") {
        None => {}
        Some(Value::String(p)) if TASKS_PROVIDERS.contains(&p.as_str()) => {}
        Some(Value::Object(o)) if o.contains_key("account") || o.contains_key("accounts") => {
            return fail("A setup kit can't carry a Tasks provider account.");
        }
        Some(_) => return fail("tasks_provider must be apple-reminders, google-tasks or caldav."),
    }
    if let Some(area) = root.get("home_area") {
        let area = object(area, "home_area")?;
        only(area, &["name", "latitude", "longitude"], "home_area.")?;
        name(area, "name", 80, "home_area.")?;
        let coordinate = |key: &str, limit: f64| match area.get(key).and_then(Value::as_f64) {
            Some(v) if v.is_finite() && v.abs() <= limit => Ok(()),
            _ => fail(format!("home_area.{key} must be a number from -{limit} to {limit}.")),
        };
        coordinate("latitude", 90.0)?;
        coordinate("longitude", 180.0)?;
    }
    Ok(())
}

/// A model as Settings saves a tier's choice: a provider's model id, which may be an OpenRouter alias (`~maker/model`)
/// or carry a variant (`:free`). `@` marks a catalog setup's own id, which a saved choice never names.
fn model_id_ok(id: &str) -> bool {
    !id.is_empty() && id.len() <= 128 && id.chars().all(|c| c.is_ascii_alphanumeric() || "._:/-~".contains(c))
}

fn check_models(models: &Map<String, Value>) -> Result<(), KitError> {
    only(models, &["provider", "tiers"], "models.")?;
    one_of(models, "provider", MODEL_PROVIDERS, true, "models.")?;
    if let Some(tiers) = models.get("tiers") {
        let tiers = object(tiers, "models.tiers")?;
        for (tier, model) in tiers {
            if !TIERS.contains(&tier.as_str()) {
                return fail(format!("This setup kit has a tier Divergent doesn't know: {tier}."));
            }
            let at = format!("models.tiers.{tier}.");
            let model = object(model, &at[..at.len() - 1])?;
            only(model, &["provider", "model"], &at)?;
            one_of(model, "provider", MODEL_PROVIDERS, true, &at)?;
            if !model_id_ok(text(model, "model", 128, true, &at)?.unwrap_or_default()) {
                return fail(format!("{at}model isn't a model name."));
            }
        }
    }
    Ok(())
}

/// Names compare without case, as the bot menu and Settings show them.
fn unique(seen: &mut BTreeSet<String>, value: &str, what: &str) -> Result<(), KitError> {
    if !seen.insert(value.trim().to_lowercase()) {
        return fail(format!("This setup kit has two {what} named {value}."));
    }
    Ok(())
}

fn check_servers(list: &[Value]) -> Result<BTreeSet<String>, KitError> {
    let mut names = BTreeSet::new();
    for (i, server) in list.iter().enumerate() {
        let at = format!("mcp_servers[{i}].");
        let server = object(server, &at[..at.len() - 1])?;
        only(server, &["name", "url"], &at)?;
        let n = name(server, "name", 40, &at)?;
        unique(&mut names, n, "MCP servers")?;
        let url = text(server, "url", 512, true, &at)?.unwrap_or_default();
        let parsed = reqwest::Url::parse(url).map_err(|_| KitError(format!("{at}url isn't an address.")))?;
        if parsed.scheme() != "https" || parsed.host_str().is_none() {
            return fail(format!("{at}url must be an https address."));
        }
        if !parsed.username().is_empty() || parsed.password().is_some() {
            return fail("A setup kit can't carry an MCP token.");
        }
    }
    Ok(names)
}

fn check_bots(list: &[Value], servers: &BTreeSet<String>) -> Result<BTreeSet<String>, KitError> {
    let mut names = BTreeSet::new();
    names.insert(JARVIS.to_lowercase());
    for (i, bot) in list.iter().enumerate() {
        let at = format!("bots[{i}].");
        let bot = object(bot, &at[..at.len() - 1])?;
        only(bot, &["name", "description", "persona", "directions", "tools"], &at)?;
        let n = name(bot, "name", 32, &at)?;
        unique(&mut names, n, "bots")?;
        text(bot, "description", 140, false, &at)?;
        text(bot, "persona", 4000, false, &at)?;
        text(bot, "directions", 16000, false, &at)?;
        if let Some(tools) = bot.get("tools") {
            let mut seen = BTreeSet::new();
            for group in array(tools, &format!("{at}tools"), 32)? {
                let group = group.as_str().ok_or_else(|| KitError(format!("{at}tools holds text.")))?;
                let known = BOT_GROUPS.contains(&group) || group.strip_prefix("mcp:").is_some_and(|s| servers.contains(&s.trim().to_lowercase()));
                if !known {
                    return fail(format!("{at}tools can't hold {group}."));
                }
                unique(&mut seen, group, "tool groups")?;
            }
        }
    }
    Ok(names)
}

/// Which bot a skill or routine belongs to: Jarvis or a bot in the same kit.
fn bot_ref(object: &Map<String, Value>, bots: &BTreeSet<String>, at: &str) -> Result<String, KitError> {
    let bot = name(object, "bot", 32, at)?;
    if !bots.contains(&bot.trim().to_lowercase()) {
        return fail(format!("{at}bot names a bot that isn't in this setup kit: {bot}."));
    }
    Ok(bot.trim().to_lowercase())
}

fn check_skills(list: &[Value], bots: &BTreeSet<String>) -> Result<(), KitError> {
    let mut names = BTreeSet::new();
    for (i, skill) in list.iter().enumerate() {
        let at = format!("skills[{i}].");
        let skill = object(skill, &at[..at.len() - 1])?;
        only(skill, &["bot", "name", "description", "steps"], &at)?;
        // Every bot has the device's skills; one named here has to be in the kit, and changes nothing.
        let bot = if skill.contains_key("bot") { bot_ref(skill, bots, &at)? } else { String::new() };
        let n = name(skill, "name", 64, &at)?;
        // The skill's file name, as the vault writes it.
        if !n.chars().next().is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
            || !n.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
            || n.len() > 48
        {
            return fail(format!("{at}name must be a short name like ferry-check: lowercase letters, digits and hyphens."));
        }
        unique(&mut names, &format!("{bot}/{n}"), "skills")?;
        text(skill, "description", 200, false, &at)?;
        text(skill, "steps", 16000, true, &at)?;
    }
    Ok(())
}

/// An interval like `30m`, `2h`, `1d` or `1w`, at least a minute (the routines' own grammar).
fn interval_ok(text: &str) -> bool {
    let t = text.trim();
    let split = t.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(t.len());
    let (number, unit) = t.split_at(split);
    let Ok(amount) = number.parse::<f64>() else { return false };
    if number.starts_with('.') || number.ends_with('.') {
        return false;
    }
    let unit = unit.trim().to_lowercase();
    let unit = unit.strip_suffix('s').unwrap_or(&unit);
    let minutes = match unit {
        "m" | "min" => 1.0,
        "h" | "hr" => 60.0,
        "d" | "day" => 1440.0,
        "w" | "wk" => 10080.0,
        _ => return false,
    };
    amount * minutes >= 1.0
}

fn clock_ok(text: &str) -> bool {
    let Some((h, m)) = text.split_once(':') else { return false };
    (1..=2).contains(&h.len())
        && m.len() == 2
        && h.chars().chain(m.chars()).all(|c| c.is_ascii_digit())
        && h.parse::<u8>().is_ok_and(|h| h < 24)
        && m.parse::<u8>().is_ok_and(|m| m < 60)
}

fn check_schedule(schedule: &Value, at: &str) -> Result<(), KitError> {
    let at = format!("{at}schedule.");
    let schedule = object(schedule, &at[..at.len() - 1])?;
    match schedule.get("kind").and_then(Value::as_str) {
        Some("every") => {
            only(schedule, &["kind", "every"], &at)?;
            if !interval_ok(text(schedule, "every", 16, true, &at)?.unwrap_or_default()) {
                return fail(format!("{at}every must be an interval like 30m, 2h, 1d or 1w (at least a minute)."));
            }
        }
        Some("cron") => {
            only(schedule, &["kind", "time", "days"], &at)?;
            if !clock_ok(text(schedule, "time", 5, true, &at)?.unwrap_or_default()) {
                return fail(format!("{at}time must be a time like 08:30."));
            }
            if let Some(days) = schedule.get("days") {
                let days = array(days, &format!("{at}days"), 7)?;
                let mut seen = BTreeSet::new();
                for day in days {
                    match day.as_u64() {
                        Some(d) if d <= 6 && seen.insert(d) => {}
                        _ => return fail(format!("{at}days holds each weekday once, 0 (Sunday) to 6.")),
                    }
                }
                if days.is_empty() {
                    return fail(format!("{at}days is empty."));
                }
            }
        }
        Some("at") | Some("event") => return fail("A setup kit holds only repeating routines."),
        _ => return fail(format!("{at}kind must be every or cron.")),
    }
    Ok(())
}

fn check_routines(list: &[Value], bots: &BTreeSet<String>) -> Result<(), KitError> {
    let mut names = BTreeSet::new();
    for (i, routine) in list.iter().enumerate() {
        let at = format!("routines[{i}].");
        let routine = object(routine, &at[..at.len() - 1])?;
        only(routine, &["bot", "name", "schedule", "time_zone", "instruction", "delivery"], &at)?;
        let bot = bot_ref(routine, bots, &at)?;
        let n = name(routine, "name", 80, &at)?;
        unique(&mut names, &format!("{bot}/{n}"), "routines")?;
        check_schedule(routine.get("schedule").ok_or_else(|| KitError(format!("{at}schedule is missing.")))?, &at)?;
        let zone = name(routine, "time_zone", 64, &at)?;
        if !crate::host::services::zone_known(zone) {
            return fail(format!("{at}time_zone isn't a time zone this device knows: {zone}."));
        }
        text(routine, "instruction", 4000, true, &at)?;
        one_of(routine, "delivery", DELIVERIES, true, &at)?;
    }
    Ok(())
}

fn check_tools(tools: &Map<String, Value>) -> Result<(), KitError> {
    only(tools, &["groups", "write_policy"], "tools.")?;
    let mut groups = BTreeSet::new();
    if let Some(list) = tools.get("groups") {
        for group in array(list, "tools.groups", TOOL_GROUPS.len())? {
            let group = group.as_str().ok_or_else(|| KitError("tools.groups holds text.".into()))?;
            if !TOOL_GROUPS.contains(&group) {
                return fail(format!("tools.groups can't hold {group}."));
            }
            unique(&mut groups, group, "tool groups")?;
        }
    }
    if let Some(policies) = tools.get("write_policy") {
        for (group, policy) in object(policies, "tools.write_policy")? {
            if !groups.contains(group) {
                return fail(format!("tools.write_policy names a group the kit doesn't turn on: {group}."));
            }
            match policy.as_str() {
                Some(p) if POLICIES.contains(&p) => {}
                Some("allow") => return fail("A setup kit can't set a tool group to Allow."),
                _ => return fail(format!("tools.write_policy.{group} must be ask or review.")),
            }
        }
    }
    Ok(())
}

/// Moves the keys out of the kit, leaving each provider's name where its key was.
fn take_keys(root: &mut Map<String, Value>) -> Result<BTreeMap<String, Zeroizing<String>>, KitError> {
    let mut keys = BTreeMap::new();
    if let Some(Value::Object(map)) = root.get_mut("keys") {
        for (provider, value) in map.iter_mut() {
            let Value::String(key) = std::mem::replace(value, Value::String(provider.clone())) else {
                return fail(format!("keys.{provider} must be text."));
            };
            keys.insert(provider.clone(), Zeroizing::new(key));
        }
    }
    Ok(keys)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn kit(extra: Value) -> Vec<u8> {
        let mut base = json!({ "format": FORMAT, "version": 1 });
        base.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        base.to_string().into_bytes()
    }

    fn refused(extra: Value) -> String {
        parse(&kit(extra)).unwrap_err().0
    }

    fn full() -> Value {
        json!({
            "name": "Family setup",
            "models": { "provider": "openrouter", "tiers": { "fast": { "provider": "openrouter", "model": "deepseek/deepseek-chat" } } },
            "keys": { "openrouter": "sk-or-v1-0123456789abcdef" },
            "jarvis": { "persona": "Short answers.", "directions": "Call me Sam." },
            "bots": [{ "name": "Chef", "description": "Cooks", "persona": "Warm.", "tools": ["web", "mcp:Recipes"] }],
            "skills": [{ "bot": "Chef", "name": "weekly-menu", "description": "Plans meals", "steps": "1. Ask what's in the fridge." }],
            "routines": [{ "bot": "Jarvis", "name": "Morning brief", "schedule": { "kind": "cron", "time": "07:30", "days": [1, 2, 3, 4, 5] }, "time_zone": "Asia/Shanghai", "instruction": "Brief me.", "delivery": "assistant" }],
            "tools": { "groups": ["calendar", "location"], "write_policy": { "calendar": "ask" } },
            "tasks_provider": "apple-reminders",
            "home_area": { "name": "Home", "latitude": 31.2, "longitude": 121.5 },
            "mcp_servers": [{ "name": "Recipes", "url": "https://recipes.example.com/mcp" }]
        })
    }

    #[test]
    fn a_full_kit_parses_and_its_keys_leave_the_json() {
        let parsed = parse(&kit(full())).unwrap();
        assert_eq!(parsed.keys["openrouter"].as_str(), "sk-or-v1-0123456789abcdef");
        let shown = parsed.redacted.to_string();
        assert!(!shown.contains("sk-or-v1"), "{shown}");
        assert_eq!(parsed.redacted["keys"], json!({ "openrouter": "openrouter" }));
        assert!(!format!("{parsed:?}").contains("sk-or-v1"));
        // The digest doesn't depend on the order fields arrived in.
        let reordered = r#"{"version":1,"name":"N","format":"divergent.setup-kit"}"#;
        let ordered = r#"{"format":"divergent.setup-kit","name":"N","version":1}"#;
        assert_eq!(parse(reordered.as_bytes()).unwrap().digest(), parse(ordered.as_bytes()).unwrap().digest());
    }

    #[test]
    fn refuses_another_format_or_version() {
        assert!(parse(br#"{"format":"other","version":1}"#).is_err());
        assert!(parse(br#"{"format":"divergent.setup-kit","version":2}"#).unwrap_err().0.contains("another version"));
        assert!(parse(br#"{"format":"divergent.setup-kit"}"#).is_err());
        assert!(parse(br#"[]"#).is_err());
    }

    #[test]
    fn refuses_unknown_fields_at_any_level() {
        assert!(refused(json!({ "theme": "dark" })).contains("doesn't know: theme"));
        assert!(refused(json!({ "jarvis": { "persona": "x", "voice": "y" } })).contains("jarvis.voice"));
        assert!(refused(json!({ "bots": [{ "name": "A", "handoffs": true }] })).contains("bots[0].handoffs"));
        assert!(refused(json!({ "routines": [{ "bot": "Jarvis", "name": "R", "schedule": { "kind": "every", "every": "1d", "at": "08:00" }, "time_zone": "UTC", "instruction": "x", "delivery": "direct", "status": "enabled" }] })).contains("doesn't know"));
        assert!(refused(json!({ "models": { "provider": "openai", "tiers": { "voice": { "provider": "openai", "model": "x" } } } })).contains("tier"));
    }

    #[test]
    fn models_are_named_as_the_catalog_names_them() {
        // Every model id the catalog offers, including OpenRouter's moving alias.
        for (provider, model) in [("openai", "gpt-6.2-sol"), ("openrouter", "~deepseek/deepseek-flash-latest"), ("openrouter", "deepseek/deepseek-v4.1-flash-1214"), ("openrouter", "qwen/qwen3.5-9b"), ("deepseek", "deepseek-flash")] {
            let models = json!({ "provider": provider, "tiers": { "smart": { "provider": provider, "model": model } } });
            assert!(parse(&kit(json!({ "models": models }))).is_ok(), "{model}");
        }
        // A catalog setup's own id is not a choice.
        assert!(refused(json!({ "models": { "provider": "openrouter", "tiers": { "fast": { "provider": "openrouter", "model": "deepseek/deepseek-v4.1-flash-1214@fast" } } } })).contains("model name"));
        assert!(refused(json!({ "models": { "provider": "openrouter", "tiers": { "fast": { "provider": "openrouter", "model": "a b" } } } })).contains("model name"));
        // Anthropic is not a model provider.
        assert!(refused(json!({ "models": { "provider": "anthropic" } })).contains("models.provider"));
        assert!(refused(json!({ "models": { "provider": "openai", "tiers": { "fast": { "provider": "anthropic", "model": "claude" } } } })).contains("provider"));
        assert!(refused(json!({ "keys": { "anthropic": "sk-ant-0123456789abcdef" } })).contains("key for anthropic"));
    }

    #[test]
    fn refuses_what_a_kit_must_never_carry() {
        for (field, value, words) in [
            ("thread", json!([]), "a Thread"),
            ("facts", json!([]), "Facts"),
            ("notes", json!([]), "notes"),
            ("datasets", json!([]), "datasets"),
            ("grants", json!([]), "tool grants"),
            ("away", json!({}), "away mode"),
            ("webhooks", json!({}), "webhooks"),
            ("ssh_hosts", json!([]), "SSH hosts"),
            ("shell", json!({}), "the local shell"),
        ] {
            assert!(refused(json!({ field: value })).contains(words), "{field}");
        }
        assert!(refused(json!({ "mcp_servers": [{ "name": "X", "url": "https://x.example/mcp", "command": "npx" }] })).contains("stdio"));
        assert!(refused(json!({ "mcp_servers": [{ "name": "X", "url": "https://x.example/mcp", "token": "t" }] })).contains("MCP token"));
        assert!(refused(json!({ "mcp_servers": [{ "name": "X", "url": "https://u:p@x.example/mcp" }] })).contains("MCP token"));
        assert!(refused(json!({ "mcp_servers": [{ "name": "X", "url": "http://x.example/mcp" }] })).contains("https"));
        assert!(refused(json!({ "tasks_provider": { "kind": "caldav", "account": "me@example.com" } })).contains("account"));
        assert!(refused(json!({ "tools": { "groups": ["shell"] } })).contains("can't hold shell"));
        assert!(refused(json!({ "tools": { "groups": ["calendar"], "write_policy": { "calendar": "allow" } } })).contains("Allow"));
        assert!(refused(json!({ "keys": { "mcp-abcd12": "t0k" } })).contains("key for"));
        assert!(refused(json!({ "routines": [{ "bot": "Jarvis", "name": "R", "schedule": { "kind": "event", "source": "x" }, "time_zone": "UTC", "instruction": "x", "delivery": "direct" }] })).contains("repeating"));
    }

    #[test]
    fn refuses_oversize_text_and_nul() {
        assert!(refused(json!({ "jarvis": { "persona": "a".repeat(4001) } })).contains("longer than 4000"));
        assert!(parse(&kit(json!({ "jarvis": { "persona": "é".repeat(4000) } }))).is_ok(), "limits count characters, not bytes");
        assert!(refused(json!({ "bots": [{ "name": "b".repeat(33) }] })).contains("longer than 32"));
        assert!(refused(json!({ "name": "Kit\u{0}" })).contains("NUL"));
        assert!(refused(json!({ "jarvis": { "directions": "x\u{0}y" } })).contains("NUL"));
        let mut huge = kit(json!({ "jarvis": { "directions": "x" } }));
        huge.resize(MAX_BYTES + 1, b' ');
        assert!(parse(&huge).unwrap_err().0.contains("256 KiB"));
        assert!(parse(b"\xff\xfe").unwrap_err().0.contains("UTF-8"));
    }

    #[test]
    fn refuses_duplicates() {
        let twice = br#"{"format":"divergent.setup-kit","version":1,"name":"A","name":"B"}"#;
        assert!(parse(twice).unwrap_err().0.contains("twice"));
        assert!(refused(json!({ "bots": [{ "name": "Chef" }, { "name": "chef" }] })).contains("two bots"));
        assert!(refused(json!({ "bots": [{ "name": "jarvis" }] })).contains("two bots"));
        assert!(parse(&kit(json!({ "skills": [{ "name": "ferry-check", "steps": "Check." }] }))).is_ok(), "a skill is every bot's");
        assert!(refused(json!({ "skills": [{ "bot": "Nobody", "name": "ferry-check", "steps": "Check." }] })).contains("isn't in this setup kit"));
        assert!(refused(json!({ "mcp_servers": [{ "name": "A", "url": "https://a.example" }, { "name": "A", "url": "https://b.example" }] })).contains("two MCP servers"));
        let skill = json!({ "bot": "Jarvis", "name": "x", "steps": "y" });
        assert!(refused(json!({ "skills": [skill.clone(), skill] })).contains("two skills"));
    }

    #[test]
    fn refuses_invalid_schedules_and_zones() {
        let routine = |schedule: Value, zone: &str| json!({ "routines": [{ "bot": "Jarvis", "name": "R", "schedule": schedule, "time_zone": zone, "instruction": "x", "delivery": "direct" }] });
        assert!(parse(&kit(routine(json!({ "kind": "every", "every": "2h" }), "UTC"))).is_ok());
        assert!(parse(&kit(routine(json!({ "kind": "every", "every": "30 mins" }), "Europe/Paris"))).is_ok());
        assert!(refused(routine(json!({ "kind": "every", "every": "30s" }), "UTC")).contains("interval"));
        assert!(refused(routine(json!({ "kind": "every", "every": "0.5m" }), "UTC")).contains("interval"));
        assert!(refused(routine(json!({ "kind": "cron", "time": "24:00" }), "UTC")).contains("time"));
        assert!(refused(routine(json!({ "kind": "cron", "time": "08:00", "days": [1, 1] }), "UTC")).contains("days"));
        assert!(refused(routine(json!({ "kind": "cron", "time": "08:00", "days": [7] }), "UTC")).contains("days"));
        assert!(refused(routine(json!({ "kind": "cron", "time": "08:00" }), "Mars/Olympus")).contains("time zone"));
        assert!(refused(json!({ "routines": [{ "bot": "Nobody", "name": "R", "schedule": { "kind": "every", "every": "1d" }, "time_zone": "UTC", "instruction": "x", "delivery": "direct" }] })).contains("isn't in this setup kit"));
    }

    #[test]
    fn canonical_json_sorts_keys_and_escapes() {
        assert_eq!(canonical(&json!({ "b": [1, { "d": "\"", "c": null }], "a": true })), r#"{"a":true,"b":[1,{"c":null,"d":"\""}]}"#);
    }
}
