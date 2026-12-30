//! What the manager keeps: the server's name, its relay and who has a space, and apart from these its secrets (the relay's
//! token and the spaces' tunnel keys), sealed under a key that systemd gives this unit alone.

use std::fs::{File, OpenOptions};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use serde_json::{Value, json};
use zeroize::Zeroizing;

use crate::roster::replace;

const LAYOUT: u64 = 1;
const NONCE: usize = 24;
const PURPOSE: &[u8] = b"divergent/1 server secrets";

pub struct Store {
    data: PathBuf,
    /// Held while the manager runs: there is one.
    _lock: File,
    key: Option<Zeroizing<[u8; 32]>>,
    /// `{ layout, id, generation, name, relay: { url, region }, backup: { folder, code, night, at, error }, people: [{ id,
    /// name, administrator, keys, home, backup: { night, at, error }, restore, suspended, removed, erase }], web: { port }, log:
    /// [{ at, what, id, name }], gone: [{ id, at }], connections: [{ id, kind, name, people, rev, … }] }`. `backup.code` is the public half of the
    /// server recovery code, and `restore` is there until the space got its backup.
    pub server: Value,
    /// `{ relayToken, tunnels: { <space>: … }, web: { salt, hash }, connections: { <connection>: token or SSH key } }`
    pub secrets: Value,
}

impl Store {
    pub fn open(data: &Path, key: Option<&Path>) -> Result<Store, String> {
        let at = |error: std::io::Error| format!("{} can't be used: {error}", data.display());
        std::fs::DirBuilder::new().recursive(true).mode(0o700).create(data).map_err(at)?;
        let lock = OpenOptions::new().write(true).create(true).truncate(false).mode(0o600).open(data.join("lock")).map_err(at)?;
        lock.try_lock().map_err(|_| format!("Another manager has {} open.", data.display()))?;
        let key = match key {
            Some(file) => {
                let bytes = Zeroizing::new(std::fs::read(file).map_err(|e| format!("The key of the server's secrets, {}, can't be read: {e}", file.display()))?);
                Some(Zeroizing::new(<[u8; 32]>::try_from(bytes.as_slice()).map_err(|_| format!("{} isn't a key of 32 bytes.", file.display()))?))
            }
            None => {
                log::warn!("the server's secrets are kept unencrypted, readable for this account: name a --key");
                None
            }
        };
        let read = |name: &str| match std::fs::read(data.join(name)) {
            Ok(bytes) => Ok(Some(Zeroizing::new(bytes))),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(format!("{name} can't be read: {error}")),
        };
        let server = match read("server.json")? {
            Some(text) => serde_json::from_slice(&text).map_err(|_| "server.json is damaged.")?,
            None => json!({ "layout": LAYOUT, "people": [] }),
        };
        if server["layout"] != LAYOUT {
            return Err("This folder is from another version of divergent-server.".into());
        }
        let secrets = match (read("secrets")?, &key) {
            (Some(text), None) if text.first() == Some(&b'{') => serde_json::from_slice(&text).map_err(|_| "The server's secrets are damaged.")?,
            (Some(sealed), Some(key)) => {
                let (nonce, body) = sealed.split_at_checked(NONCE).ok_or("The server's secrets are damaged.")?;
                let nonce = XNonce::try_from(nonce).map_err(|_| "The server's secrets are damaged.")?;
                let text = XChaCha20Poly1305::new((&**key).into()).decrypt(&nonce, Payload { msg: body, aad: PURPOSE });
                let text = Zeroizing::new(text.map_err(|_| "The server's secrets don't open with this key.")?);
                serde_json::from_slice(&text).map_err(|_| "The server's secrets are damaged.")?
            }
            (Some(_), None) => return Err("The server's secrets are encrypted: name their --key.".into()),
            (None, _) => json!({ "tunnels": {} }),
        };
        Ok(Store { data: data.into(), _lock: lock, key, server, secrets })
    }

    /// Writes both. The secrets first: a space nobody is listed for does no harm, and one without its tunnel would.
    pub fn save(&self) -> Result<(), String> {
        let text = Zeroizing::new(self.secrets.to_string());
        let bytes = match &self.key {
            Some(key) => {
                let mut nonce = [0; NONCE];
                getrandom::fill(&mut nonce).map_err(|e| e.to_string())?;
                let body = XChaCha20Poly1305::new((&**key).into()).encrypt(&XNonce::from(nonce), Payload { msg: text.as_bytes(), aad: PURPOSE });
                Zeroizing::new([nonce.as_slice(), &body.map_err(|_| "The server's secrets can't be encrypted.")?].concat())
            }
            None => Zeroizing::new(text.as_bytes().to_vec()),
        };
        replace(&self.data.join("secrets"), &bytes)?;
        replace(&self.data.join("server.json"), self.server.to_string().as_bytes())
    }

    pub fn person(&mut self, id: &str) -> Option<&mut Value> {
        self.server["people"].as_array_mut()?.iter_mut().find(|person| person["id"] == id)
    }

    /// The IDs of the spaces.
    pub fn spaces(&self) -> Vec<String> {
        self.server["people"].as_array().into_iter().flatten().filter_map(|person| person["id"].as_str().map(str::to_owned)).collect()
    }

    /// The IDs of the spaces that have to run.
    pub fn running(&self) -> Vec<String> {
        self.server["people"].as_array().into_iter().flatten().filter(|person| super::people::runs(person)).filter_map(|person| person["id"].as_str().map(str::to_owned)).collect()
    }

    pub fn administrator(&self) -> Option<String> {
        self.server["people"].as_array()?.iter().find(|person| person["administrator"] == true)?["id"].as_str().map(str::to_owned)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secrets_are_sealed_and_open_with_their_key_only() {
        let data = std::env::temp_dir().join(format!("divergent-manager-store-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&data);
        let (key, other) = (data.with_extension("key"), data.with_extension("other"));
        std::fs::write(&key, [1; 32]).unwrap();
        std::fs::write(&other, [2; 32]).unwrap();
        let mut store = Store::open(&data, Some(&key)).unwrap();
        store.secrets["relayToken"] = json!("a token to look for");
        store.server["name"] = json!("Home");
        store.save().unwrap();
        assert!(Store::open(&data, Some(&key)).is_err(), "one manager at a time");
        drop(store);
        for file in std::fs::read_dir(&data).unwrap().flatten() {
            assert!(!String::from_utf8_lossy(&std::fs::read(file.path()).unwrap()).contains("to look for"));
        }
        assert!(Store::open(&data, Some(&other)).is_err() && Store::open(&data, None).is_err());
        let store = Store::open(&data, Some(&key)).unwrap();
        assert_eq!((store.secrets["relayToken"].as_str(), store.server["name"].as_str()), (Some("a token to look for"), Some("Home")));
        drop(store);
        std::fs::remove_dir_all(&data).unwrap();
        std::fs::remove_file(&key).unwrap();
        std::fs::remove_file(&other).unwrap();
    }
}
