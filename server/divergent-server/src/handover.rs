//! A new space key after a device was removed (docs/architecture/devices.md "Removing a device"), and how the devices that
//! stay get it. From the moment the space has its new key nothing else opens it, so before that the key is on disk,
//! sealed to each of them: one that is away collects it when it comes back, also from a locked space.
//!
//! The recovery code gets it the same way (docs/architecture/server.md "The recovery code"): the space key is always there
//! sealed to the code's public key, so a new one doesn't end the code, and the server never has it.
//!
//! Which key the space has when a crash falls in between, a device finds out by trying: it keeps the one it had until
//! the new one opened the space.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use divergent_host::files::Files;
use divergent_host::sealed::Space;
use divergent_key::Key;
use divergent_roster::{RECOVERY, Roster, seal};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::roster::replace;

/// The sealed keys by device, and the one for the recovery code, beside the space.
const FILE: &str = "space-keys.json";
/// Inside the space: how many devices had been removed when it got the key it has.
const RECORD: &str = "space-key.json";

pub struct Handover {
    file: PathBuf,
    sealed: BTreeMap<String, String>,
    recovery: ForCode,
}

/// The space key as the recovery code opens it.
#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct ForCode {
    /// The code's public sealing key: a new code ends the one before.
    to: String,
    /// The latest first. Two while the key is replaced, when either can be the space's.
    keys: Vec<String>,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Kept {
    devices: BTreeMap<String, String>,
    recovery: ForCode,
}

impl Handover {
    pub fn open(data: &Path) -> Handover {
        let file = data.join(FILE);
        let kept = match std::fs::read(&file) {
            Ok(text) => serde_json::from_slice(&text).unwrap_or_else(|error| {
                log::error!("the sealed space keys can't be read: {error}");
                Kept::default()
            }),
            Err(_) => Kept::default(),
        };
        Handover { file, sealed: kept.devices, recovery: kept.recovery }
    }

    /// What a device that says hello is told, if there is a key it hasn't used yet.
    pub fn message(&self, device: &str) -> Option<Value> {
        self.sealed.get(device).map(|sealed| json!({ "type": "space-key", "sealed": sealed }))
    }

    /// The device opened the space with the key it has, so its sealed one is needed no longer.
    pub fn used(&mut self, device: &str) {
        if self.sealed.remove(device).is_some() {
            let _ = self.write().inspect_err(|error| log::warn!("{error}"));
        }
    }

    fn write(&self) -> Result<(), String> {
        replace(&self.file, json!({ "devices": self.sealed, "recovery": self.recovery }).to_string().as_bytes())
    }

    /// The space key, sealed to the recovery code the roster has now. None when the space wasn't open since the code was
    /// made.
    pub fn for_code(&self, roster: &Roster) -> &[String] {
        if roster.recovery().is_some_and(|code| code.sealing_key == self.recovery.to) { &self.recovery.keys } else { &[] }
    }

    /// Seals the key of the open space to the recovery code. Done each time the space is opened, whatever is there:
    /// nobody but the code could tell a copy that somebody spoiled.
    pub fn keep_for_code(&mut self, space: &Space, roster: &Roster) -> Result<(), String> {
        let Some(code) = roster.recovery() else { return Ok(()) };
        let sealed = space.with_key(|key| seal::seal(key, roster.space(), RECOVERY, &code.sealing_key)).ok_or("the space key can't be sealed to the recovery code")?;
        self.recovery = ForCode { to: code.sealing_key.clone(), keys: vec![sealed] };
        self.write()
    }

    /// Whether a removed device knows the key the space has, and there is one left to give another to.
    pub fn is_due(&self, space: &Space, roster: &Roster) -> bool {
        let known = space.record(RECORD).and_then(|text| serde_json::from_str::<Value>(&text).ok()).and_then(|record| record["removed"].as_u64()).unwrap_or(0);
        roster.removed().len() as u64 > known && !roster.devices().is_empty()
    }

    /// Replaces the key if a device was removed since the space got it. Resolves the new one. With no device left there
    /// is nobody to give one to, and the space would be lost: then it waits for the next device.
    pub fn renew(&mut self, space: &Space, roster: &Roster) -> Result<Option<Key>, String> {
        if !self.is_due(space, roster) {
            return Ok(None);
        }
        let failed = |e: std::io::Error| format!("a new key can't be made: {e}");
        let mut key = Key::empty().map_err(failed)?;
        getrandom::fill(key.bytes_mut()).map_err(|e| format!("a new key can't be made: {e}"))?;
        let seal = |device: &divergent_roster::Device| {
            let sealed = seal::seal(key.bytes(), roster.space(), &device.id, &device.sealing_key);
            sealed.map(|sealed| (device.id.clone(), sealed)).ok_or_else(|| format!("the new key can't be sealed to {}", device.id))
        };
        self.sealed = roster.devices().iter().map(seal).collect::<Result<_, _>>()?;
        if let Some(code) = roster.recovery() {
            let sealed = seal::seal(key.bytes(), roster.space(), RECOVERY, &code.sealing_key).ok_or("the new key can't be sealed to the recovery code")?;
            // The one it had stays beside it until the space has the new one.
            let before = self.for_code(roster).first().cloned();
            self.recovery = ForCode { to: code.sealing_key.clone(), keys: std::iter::once(sealed).chain(before).collect() };
        }
        self.write()?;
        let new = Key::of(key.bytes()).map_err(failed)?;
        if let Err(error) = space.rekey(new) {
            // Failed after it began, the space has the new key all the same, and finishes when it is opened next.
            if !space.has_key(&key) {
                return Err(error);
            }
            log::error!("the old key isn't gone from every file yet: {error}");
        }
        self.recovery.keys.truncate(1);
        let _ = self.write().inspect_err(|error| log::warn!("{error}"));
        // Last: without it the key is replaced once more, which does no harm.
        space.set_record(RECORD, &json!({ "removed": roster.removed().len() }).to_string())?;
        Ok(Some(key))
    }
}
