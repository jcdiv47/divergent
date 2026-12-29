//! The roster (docs/architecture/devices.md "The roster"): a space's list of devices as a chain of entries, each naming
//! the one before it and signed by a device already on the list or with the recovery code's key. Whoever stores it can't
//! add to it, and a device that knows one state of it accepts only what follows from there.
//!
//! Also what a device signs when it sends a command ([`command_bytes`]). Both sides use this crate, so they agree on
//! every byte. Signatures are ECDSA P-256 with SHA-256, DER in base64; public keys are 65 bytes of SEC1 in base64.

pub mod pair;
pub mod proof;
pub mod recovery;
pub mod seal;
pub mod versions;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use p256::ecdsa::signature::Verifier;
use p256::ecdsa::{DerSignature, SigningKey, VerifyingKey};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

/// A person's devices (devices.md "Roles").
pub const MOST_DEVICES: usize = 8;
/// More changes than a person makes, so that nobody can grow the list without end.
const MOST_ENTRIES: usize = 1000;
/// Who signs with the key of the recovery code.
pub const RECOVERY: &str = "recovery";
/// The fields of a command its signature doesn't cover: what only the space sets, and what is signed beside it.
const UNSIGNED: [&str; 5] = ["authenticated", "client", "pairedDevice", "requestId", "signature"];

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Device {
    /// The first 16 digits of its tunnel key.
    pub id: String,
    pub name: String,
    pub platform: String,
    /// `nodekey:` and 64 lowercase hex digits.
    #[serde(rename = "tunnelKey")]
    pub tunnel_key: String,
    #[serde(rename = "approvalKey")]
    pub approval_key: String,
    #[serde(rename = "notificationKey")]
    pub notification_key: String,
    /// What the space key is sealed to ([`seal`]): not the notification key, which can be read while a phone is locked.
    #[serde(rename = "sealingKey")]
    pub sealing_key: String,
}

/// The public halves of what follows from the recovery code ([`recovery`]).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recovery {
    #[serde(rename = "signingKey")]
    pub signing_key: String,
    /// The space key is sealed to it as to a device's.
    #[serde(rename = "sealingKey")]
    pub sealing_key: String,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "lowercase", deny_unknown_fields)]
enum Entry {
    /// The first device signs itself in, and names the recovery code's keys.
    First { device: Device, recovery: Recovery, by: String, signature: String },
    Add { after: String, device: Device, by: String, signature: String },
    Remove { after: String, id: String, by: String, signature: String },
    /// A new recovery code, which ends the one before.
    Recovery { after: String, recovery: Recovery, by: String, signature: String },
    /// The administrator's reset. It isn't signed: it only takes away, and what comes next needs the recovery code.
    Reset { after: String },
}

/// Why an entry doesn't follow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refused {
    /// Not an entry, or one from a newer version.
    Unknown,
    /// It follows another entry than the last one: the list changed meanwhile.
    Behind,
    /// By nobody on the list, or not signed by who it says.
    Unsigned,
    /// A key that isn't one, or was on the list before.
    Key,
    /// More than eight devices.
    Full,
    /// The last device, or one that isn't there.
    Remove,
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Refused::Unknown => "That isn't a change to the list of devices.",
            Refused::Behind => "The list of devices changed meanwhile. Try again.",
            Refused::Unsigned => "Only one of your devices or your recovery code can change the list of devices.",
            Refused::Key => "This device's keys can't be used.",
            Refused::Full => "You have eight devices, the most there can be. Remove one first.",
            Refused::Remove => "This device can't be removed.",
        })
    }
}

/// The list as its entries make it. Only checked entries get in.
#[derive(Debug, Clone, Default)]
pub struct Roster {
    entries: Vec<Value>,
    devices: Vec<Device>,
    removed: Vec<Device>,
    recovery: Option<Recovery>,
    /// The digests of the first entry and of the last.
    first: String,
    last: String,
}

impl Roster {
    pub fn from_entries(entries: &[Value]) -> Result<Roster, Refused> {
        let mut roster = Roster::default();
        entries.iter().try_for_each(|entry| roster.append(entry.clone()))?;
        Ok(roster)
    }

    /// The list with `entries`, if they begin with all of this one's: what a device checks when it is sent the list.
    pub fn follow(&self, entries: &[Value]) -> Result<Roster, Refused> {
        let next = Roster::from_entries(entries)?;
        if next.begins_with(self) { Ok(next) } else { Err(Refused::Behind) }
    }

    pub fn begins_with(&self, other: &Roster) -> bool {
        self.entries.starts_with(&other.entries)
    }

    /// Adds one entry, or changes nothing.
    pub fn append(&mut self, entry: Value) -> Result<(), Refused> {
        if self.entries.len() >= MOST_ENTRIES {
            return Err(Refused::Full);
        }
        let parsed: Entry = serde_json::from_value(entry.clone()).map_err(|_| Refused::Unknown)?;
        let after = match &parsed {
            Entry::First { .. } => "",
            Entry::Add { after, .. } | Entry::Remove { after, .. } | Entry::Recovery { after, .. } | Entry::Reset { after } if !after.is_empty() => after,
            _ => return Err(Refused::Behind),
        };
        if after != self.last {
            return Err(Refused::Behind);
        }
        let signed = |by: &str, signature: &str| {
            let key = if by == RECOVERY { self.recovery.as_ref().map(|code| &code.signing_key) } else { self.device(by).map(|device| &device.approval_key) };
            let key = key.ok_or(Refused::Unsigned)?;
            verify(key, &entry_bytes(&entry), signature)
        };
        match parsed {
            Entry::First { device, recovery, by, signature } => {
                self.new_device(&device)?;
                if by != device.id || recovery.signing_key == device.approval_key || recovery.sealing_key == device.sealing_key {
                    return Err(Refused::Unsigned);
                }
                self.new_code(&recovery)?;
                verify(&device.approval_key, &entry_bytes(&entry), &signature)?;
                self.devices.push(device);
                self.recovery = Some(recovery);
            }
            Entry::Add { device, by, signature, .. } => {
                signed(&by, &signature)?;
                self.new_device(&device)?;
                if self.devices.len() >= MOST_DEVICES {
                    return Err(Refused::Full);
                }
                self.devices.push(device);
            }
            Entry::Remove { id, by, signature, .. } => {
                signed(&by, &signature)?;
                let at = self.devices.iter().position(|device| device.id == id).filter(|_| self.devices.len() > 1).ok_or(Refused::Remove)?;
                let device = self.devices.remove(at);
                self.removed.push(device);
            }
            Entry::Recovery { recovery, by, signature, .. } => {
                signed(&by, &signature)?;
                self.new_code(&recovery)?;
                self.recovery = Some(recovery);
            }
            Entry::Reset { .. } => self.removed.append(&mut self.devices),
        }
        self.last = entry_digest(&entry);
        if self.entries.is_empty() {
            self.first = self.last.clone();
        }
        self.entries.push(entry);
        Ok(())
    }

    pub fn entries(&self) -> &[Value] {
        &self.entries
    }

    pub fn devices(&self) -> &[Device] {
        &self.devices
    }

    /// Devices that were on the list, the latest last.
    pub fn removed(&self) -> &[Device] {
        &self.removed
    }

    pub fn device(&self, id: &str) -> Option<&Device> {
        self.devices.iter().find(|device| device.id == id)
    }

    pub fn recovery(&self) -> Option<&Recovery> {
        self.recovery.as_ref()
    }

    /// The space's ID, which every signed command names: the digest of the first entry, so no server can choose it.
    pub fn space(&self) -> &str {
        &self.first
    }

    /// What the next entry has as `after`.
    pub fn last(&self) -> &str {
        &self.last
    }

    /// Whether `device` signed this command for this space.
    pub fn signed(&self, device: &str, request_id: &str, command: &Value, signature: &str) -> bool {
        self.device(device).is_some_and(|device| verify(&device.approval_key, &command_bytes(self.space(), request_id, command), signature).is_ok())
    }

    /// Keys are used once: a removed device doesn't come back with the ones it had.
    fn new_device(&self, device: &Device) -> Result<(), Refused> {
        let digits = device.tunnel_key.strip_prefix("nodekey:").ok_or(Refused::Key)?;
        let hex = digits.len() == 64 && digits.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
        let named = (1..=64).contains(&device.name.chars().count()) && !device.name.chars().any(char::is_control) && (1..=16).contains(&device.platform.len());
        let notified = STANDARD.decode(&device.notification_key).is_ok_and(|key| (32..=128).contains(&key.len()));
        if !hex || device.id != digits[..16] || !named || !notified || !self.seals_anew(&device.sealing_key) || self.known().any(|known| known.id == device.id) {
            return Err(Refused::Key);
        }
        self.unused(&device.approval_key)
    }

    fn new_code(&self, code: &Recovery) -> Result<(), Refused> {
        if self.seals_anew(&code.sealing_key) { self.unused(&code.signing_key) } else { Err(Refused::Key) }
    }

    /// Whether something can be sealed to this key, and nothing was so far.
    fn seals_anew(&self, key: &str) -> bool {
        seal::seal(&[0; 32], "", "", key).is_some() && self.known().all(|known| known.sealing_key != key) && self.recovery.as_ref().is_none_or(|code| code.sealing_key != key)
    }

    fn unused(&self, text: &str) -> Result<(), Refused> {
        key(text)?;
        if self.recovery.as_ref().is_some_and(|code| code.signing_key == text) || self.known().any(|known| known.approval_key == text) { Err(Refused::Key) } else { Ok(()) }
    }

    fn known(&self) -> impl Iterator<Item = &Device> {
        self.devices.iter().chain(&self.removed)
    }
}

/// The public half of a signing key as the roster has it.
pub fn public(key: &SigningKey) -> String {
    STANDARD.encode(key.verifying_key().to_sec1_bytes())
}

fn key(text: &str) -> Result<VerifyingKey, Refused> {
    // One way to write each key, so that comparing the text compares the keys.
    let bytes = STANDARD.decode(text).ok().filter(|bytes| bytes.len() == 65).ok_or(Refused::Key)?;
    VerifyingKey::from_sec1_bytes(&bytes).map_err(|_| Refused::Key)
}

fn verify(public: &str, bytes: &[u8], signature: &str) -> Result<(), Refused> {
    let signature = STANDARD.decode(signature).ok().and_then(|der| DerSignature::from_bytes(&der).ok()).ok_or(Refused::Unsigned)?;
    key(public)?.verify(bytes, &signature).map_err(|_| Refused::Unsigned)
}

/// What signs an entry. Its first line keeps it from being taken for a command, which the same keys sign.
pub fn entry_bytes(entry: &Value) -> Vec<u8> {
    format!("divergent-roster/1\n{}", entry_digest(entry)).into_bytes()
}

fn entry_digest(entry: &Value) -> String {
    digest_without(entry, &["signature"])
}

/// What signs a command (devices.md "Signed approvals").
pub fn command_bytes(space: &str, request_id: &str, command: &Value) -> Vec<u8> {
    format!("divergent-sign/1\n{space}\n{request_id}\n{}", digest_without(command, &UNSIGNED)).into_bytes()
}

fn digest_without(value: &Value, fields: &[&str]) -> String {
    let mut value = value.clone();
    if let Some(object) = value.as_object_mut() {
        fields.iter().for_each(|field| drop(object.remove(*field)));
    }
    let mut text = String::new();
    canonical(&value, &mut text);
    Sha256::digest(text.as_bytes()).iter().map(|byte| format!("{byte:02x}")).collect()
}

/// JSON with object keys sorted by their UTF-8 bytes and no whitespace, whatever order the map keeps.
fn canonical(value: &Value, out: &mut String) {
    let list = |out: &mut String, ends: [char; 2], parts: &mut dyn Iterator<Item = (Option<&String>, &Value)>| {
        out.push(ends[0]);
        for (at, (name, part)) in parts.enumerate() {
            if at > 0 {
                out.push(',');
            }
            if let Some(name) = name {
                out.push_str(&Value::String(name.clone()).to_string());
                out.push(':');
            }
            canonical(part, out);
        }
        out.push(ends[1]);
    };
    match value {
        Value::Object(map) => {
            let mut fields: Vec<_> = map.iter().map(|(name, value)| (Some(name), value)).collect();
            fields.sort_by_key(|(name, _)| *name);
            list(out, ['{', '}'], &mut fields.into_iter());
        }
        Value::Array(items) => list(out, ['[', ']'], &mut items.iter().map(|item| (None, item))),
        other => out.push_str(&other.to_string()),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use p256::ecdsa::signature::Signer;
    use serde_json::json;

    fn key_of(seed: u8) -> SigningKey {
        SigningKey::from_slice(&[seed; 32]).unwrap()
    }

    fn public(seed: u8) -> String {
        super::public(&key_of(seed))
    }

    fn code(seed: u8) -> Value {
        json!({ "signingKey": public(seed), "sealingKey": STANDARD.encode([seed; 32]) })
    }

    pub(crate) fn sign(seed: u8, bytes: &[u8]) -> String {
        let signature: DerSignature = key_of(seed).sign(bytes);
        STANDARD.encode(signature.as_bytes())
    }

    pub(crate) fn id(seed: u8) -> String {
        format!("{seed:02x}").repeat(8)
    }

    fn device(seed: u8) -> Value {
        json!({ "id": id(seed), "name": format!("Device {seed}"), "platform": "ios", "tunnelKey": format!("nodekey:{}", format!("{seed:02x}").repeat(32)), "approvalKey": public(seed), "notificationKey": STANDARD.encode([seed; 32]), "sealingKey": STANDARD.encode([seed; 32]) })
    }

    fn signed(mut entry: Value, seed: u8) -> Value {
        entry["signature"] = json!(sign(seed, &entry_bytes(&entry)));
        entry
    }

    const CODE: u8 = 200;

    pub(crate) fn begun() -> Roster {
        let first = signed(json!({ "op": "first", "device": device(1), "recovery": code(CODE), "by": id(1) }), 1);
        Roster::from_entries(&[first]).unwrap()
    }

    fn add(roster: &Roster, new: u8, by: u8) -> Value {
        let who = if by == CODE { RECOVERY.to_owned() } else { id(by) };
        signed(json!({ "op": "add", "after": roster.last(), "device": device(new), "by": who }), by)
    }

    fn remove(roster: &Roster, old: u8, by: u8) -> Value {
        signed(json!({ "op": "remove", "after": roster.last(), "id": id(old), "by": id(by) }), by)
    }

    #[test]
    fn only_a_device_on_the_list_or_the_recovery_code_adds_one() {
        let mut roster = begun();
        let space = roster.space().to_owned();
        roster.append(add(&roster, 2, 1)).unwrap();
        roster.append(add(&roster, 3, 2)).unwrap();
        roster.append(add(&roster, 4, CODE)).unwrap();
        assert_eq!(roster.devices().len(), 4);
        assert_eq!(roster.space(), space);
        // A stranger, also when it says it is somebody else, and a device that signs itself in.
        for (by, seed) in [(id(9), 9), (id(1), 9), (RECOVERY.to_owned(), 9), (id(5), 5)] {
            let entry = signed(json!({ "op": "add", "after": roster.last(), "device": device(5), "by": by }), seed);
            assert_eq!(roster.append(entry), Err(Refused::Unsigned));
        }
        // Changed after it was signed.
        let mut entry = add(&roster, 5, 1);
        entry["device"]["name"] = json!("Another");
        assert_eq!(roster.append(entry), Err(Refused::Unsigned));
        let mut entry = add(&roster, 5, 1);
        entry["note"] = json!("what this version doesn't know");
        assert_eq!(roster.append(entry), Err(Refused::Unknown));
        // A command's signature is no entry's.
        let mut entry = add(&roster, 5, 1);
        entry["signature"] = json!(sign(1, &command_bytes(roster.space(), "1", &entry)));
        assert_eq!(roster.append(entry), Err(Refused::Unsigned));
        assert_eq!(roster.entries().len(), 4);
    }

    #[test]
    fn a_removed_device_signs_nothing_and_does_not_come_back() {
        let mut roster = begun();
        assert_eq!(roster.append(remove(&roster, 1, 1)), Err(Refused::Remove), "the last one");
        roster.append(add(&roster, 2, 1)).unwrap();
        roster.append(remove(&roster, 1, 2)).unwrap();
        assert_eq!((roster.devices().len(), roster.removed().len()), (1, 1));
        assert_eq!(roster.append(add(&roster, 3, 1)), Err(Refused::Unsigned));
        assert_eq!(roster.append(add(&roster, 1, 2)), Err(Refused::Key));
        // With another tunnel key but the approval key it had.
        let mut again = device(7);
        again["approvalKey"] = json!(public(1));
        assert_eq!(roster.append(signed(json!({ "op": "add", "after": roster.last(), "device": again, "by": id(2) }), 2)), Err(Refused::Key));
        assert_eq!(roster.append(remove(&roster, 9, 2)), Err(Refused::Remove));
    }

    #[test]
    fn an_entry_counts_only_where_it_was_signed_for() {
        let mut roster = begun();
        let (two, three) = (add(&roster, 2, 1), add(&roster, 3, 1));
        roster.append(two.clone()).unwrap();
        assert_eq!(roster.append(three), Err(Refused::Behind));
        assert_eq!(roster.append(two), Err(Refused::Behind));
        let first = roster.entries()[0].clone();
        assert_eq!(roster.append(first), Err(Refused::Behind));
        assert_eq!(roster.append(signed(json!({ "op": "add", "after": "", "device": device(4), "by": id(1) }), 1)), Err(Refused::Behind));
        assert!(Roster::from_entries(&[add(&roster, 4, 1)]).is_err(), "a list begins with its first device");
        assert_eq!(Roster::default().append(json!({ "op": "reset", "after": "" })), Err(Refused::Behind));
    }

    #[test]
    fn a_device_accepts_only_what_follows_from_the_list_it_knows() {
        let mut roster = begun();
        roster.append(add(&roster, 2, 1)).unwrap();
        let known = roster.clone();
        roster.append(add(&roster, 3, 2)).unwrap();
        assert_eq!(known.follow(roster.entries()).unwrap().devices().len(), 3);
        // Older, another history, and a list made anew.
        assert!(roster.follow(known.entries()).is_err());
        let mut other = begun();
        other.append(add(&other, 4, 1)).unwrap();
        assert!(known.follow(other.entries()).is_err());
        assert!(known.follow(&[]).is_err());
        // The first entry signed again is the same list.
        assert_eq!(begun().space(), known.space());
    }

    #[test]
    fn after_a_reset_only_the_recovery_code_goes_on() {
        let mut roster = begun();
        let code = signed(json!({ "op": "recovery", "after": roster.last(), "recovery": code(201), "by": id(1) }), 1);
        roster.append(code).unwrap();
        assert_eq!(roster.append(add(&roster, 2, CODE)), Err(Refused::Unsigned), "the code before the new one");
        roster.append(json!({ "op": "reset", "after": roster.last() })).unwrap();
        assert!(roster.devices().is_empty());
        assert_eq!(roster.append(add(&roster, 2, 1)), Err(Refused::Unsigned));
        let entry = signed(json!({ "op": "add", "after": roster.last(), "device": device(2), "by": RECOVERY }), 201);
        roster.append(entry).unwrap();
        assert_eq!(roster.devices()[0].id, id(2));
    }

    #[test]
    fn eight_devices_and_keys_in_one_form_only() {
        let mut roster = begun();
        for seed in 2..=8 {
            roster.append(add(&roster, seed, 1)).unwrap();
        }
        assert_eq!(roster.append(add(&roster, 9, 1)), Err(Refused::Full));
        let roster = begun();
        let try_with = |field: &str, value: Value| {
            let mut new = device(2);
            new[field] = value;
            roster.clone().append(signed(json!({ "op": "add", "after": roster.last(), "device": new, "by": id(1) }), 1))
        };
        assert!(try_with("name", json!("iPad")).is_ok());
        let compressed = STANDARD.encode(key_of(2).verifying_key().to_sec1_point(true).as_bytes());
        for (field, value) in [("id", json!(id(3))), ("name", json!("")), ("name", json!("a\nb")), ("platform", json!("")), ("tunnelKey", json!("nodekey:02")), ("tunnelKey", json!(format!("nodekey:{}", "0A".repeat(32)))), ("approvalKey", json!(compressed)), ("approvalKey", json!(public(CODE))), ("notificationKey", json!("no")), ("sealingKey", json!("no")), ("sealingKey", json!(STANDARD.encode([1; 32])))] {
            assert_eq!(try_with(field, value.clone()), Err(Refused::Key), "{field} {value}");
        }
    }

    #[test]
    fn a_command_is_signed_for_one_space_one_request_and_its_content() {
        let roster = begun();
        let command = json!({ "type": "approval", "id": "a", "key": "k", "allow": true, "always": false });
        let signature = sign(1, &command_bytes(roster.space(), "r1", &command));
        assert!(roster.signed(&id(1), "r1", &command, &signature));
        // What the space sets doesn't count, nor the order of the fields.
        let sent = json!({ "allow": true, "always": false, "signature": signature, "requestId": "r1", "key": "k", "id": "a", "type": "approval" });
        assert!(roster.signed(&id(1), "r1", &sent, &signature));
        assert!(!roster.signed(&id(1), "r2", &command, &signature));
        assert!(!roster.signed(&id(2), "r1", &command, &signature));
        let mut always = command.clone();
        always["always"] = json!(true);
        assert!(!roster.signed(&id(1), "r1", &always, &signature));
        let elsewhere = sign(1, &command_bytes("another space", "r1", &command));
        assert!(!roster.signed(&id(1), "r1", &command, &elsewhere));
        assert!(!roster.signed(&id(1), "r1", &command, "bm8="));
        // Fixed, since an app of another build has to make the same bytes.
        let bytes = String::from_utf8(command_bytes("s", "r", &json!({ "b": [1, { "d": null, "c": "é\n" }], "a": true }))).unwrap();
        let digest: String = Sha256::digest("{\"a\":true,\"b\":[1,{\"c\":\"é\\n\",\"d\":null}]}".as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(bytes, format!("divergent-sign/1\ns\nr\n{digest}"));
    }
}
