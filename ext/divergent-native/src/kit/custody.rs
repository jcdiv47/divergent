//! Where a kit's keys live while a kit is made or applied: here, in Rust, and nowhere else
//! (docs/architecture/setup-kits.md "Keys in a kit").
//!
//! - **Making a kit.** A key typed into the key field for a kit goes into [`Custody::draft_key`]. The UI builds the
//!   rest of the kit and never holds a key: a kit from JavaScript that carries `keys` is refused. Sealing puts the
//!   drafted keys in, and the draft is dropped.
//! - **Applying a kit.** The claimed blob and the opened kit stay here. JavaScript gets the redacted kit and its
//!   digest for the preview. Apply checks that digest, writes the keys for providers that have none, and hands the
//!   agent the redacted kit as the only `kit-apply` message: one the UI sends is refused before it reaches the agent.

use std::collections::BTreeMap;

use serde_json::{Value, json};
use zeroize::Zeroizing;

use super::format::{self, Parsed};
use super::seal::{self, Link, OpenError, Sealed};

/// The agent message that applies a kit. Only [`Custody::apply`] makes one.
pub const APPLY: &str = "kit-apply";

/// The claimed kit waiting for its PIN, preview and apply.
struct Claimed {
    link: Link,
    blob: Vec<u8>,
    opened: Option<Parsed>,
}

#[derive(Default)]
pub struct Custody {
    draft: BTreeMap<String, Zeroizing<String>>,
    claimed: Option<Claimed>,
}

/// What applying wrote, and the message for the agent.
pub struct Applied {
    /// Providers whose key went to the Keychain.
    pub written: Vec<String>,
    /// Providers that already had a key here, so the kit's was dropped.
    pub skipped: Vec<String>,
    /// The `kit-apply` message: the redacted kit, its digest and the key outcome. It holds no key.
    pub message: Value,
}

impl Custody {
    // ---- making a kit ----------------------------------------------------------------------------------------

    /// Holds a key typed for the kit being made.
    pub fn draft_key(&mut self, provider: &str, value: &str) -> Result<(), String> {
        if !format::KEY_PROVIDERS.contains(&provider) {
            return Err(format!("A setup kit can't carry a key for {provider}."));
        }
        let value = value.trim();
        if value.is_empty() {
            return Err("Paste the key first.".into());
        }
        if value.chars().count() > 512 || value.chars().any(|c| c.is_whitespace() || c.is_control()) {
            return Err("That doesn't look like a key: it has spaces or line breaks in it.".into());
        }
        self.draft.insert(provider.to_owned(), Zeroizing::new(value.to_owned()));
        Ok(())
    }

    /// Which providers have a key drafted for the kit.
    pub fn drafted(&self) -> Vec<String> {
        self.draft.keys().cloned().collect()
    }

    pub fn forget_draft(&mut self, provider: Option<&str>) {
        match provider {
            Some(p) => {
                self.draft.remove(p);
            }
            None => self.draft.clear(),
        }
    }

    /// Seals the kit the UI built, with the drafted keys put in, after parsing it as a recipient would. Resolves the
    /// sealed kit and the redacted kit (for the kit list). The draft stays until the kit is on the relay
    /// ([`Custody::forget_draft`]), so a failed upload doesn't make you type the keys again.
    pub fn seal(&mut self, kit_from_ui: &str) -> Result<(Sealed, Value), String> {
        let mut kit: Value = serde_json::from_str(kit_from_ui).map_err(|e| format!("The kit isn't valid: {e}"))?;
        let root = kit.as_object_mut().ok_or("A setup kit is a JSON object.")?;
        if root.contains_key("keys") {
            return Err("Keys go into a kit only through the key field.".into());
        }
        if !self.draft.is_empty() {
            let keys: serde_json::Map<String, Value> = self.draft.iter().map(|(p, k)| (p.clone(), Value::String(k.to_string()))).collect();
            root.insert("keys".into(), Value::Object(keys));
        }
        let bytes = Zeroizing::new(kit.to_string().into_bytes());
        // `kit` holds the keys now; clear its strings once the bytes are taken.
        if let Some(Value::Object(keys)) = kit.get_mut("keys") {
            for value in keys.values_mut() {
                if let Value::String(s) = value {
                    zeroize::Zeroize::zeroize(s);
                }
            }
        }
        let parsed = format::parse(&bytes)?;
        let sealed = seal::seal(&bytes, !parsed.keys.is_empty());
        Ok((sealed, parsed.redacted))
    }

    // ---- applying a kit --------------------------------------------------------------------------------------

    /// Keeps a blob just claimed from the relay. Resolves whether it needs a PIN.
    pub fn claimed(&mut self, link: Link, blob: Vec<u8>) -> Result<bool, String> {
        if blob.len() > seal::MAX_SEALED {
            return Err("This setup kit is larger than 256 KiB.".into());
        }
        let needs_pin = seal::needs_pin(&blob);
        self.claimed = Some(Claimed { link, blob, opened: None });
        Ok(needs_pin)
    }

    /// Opens the claimed kit. Resolves `{ kit, digest, keys }` for the preview: the redacted kit, the digest apply
    /// must quote, and which providers it holds a key for. Nothing is written.
    pub fn open(&mut self, pin: Option<&str>) -> Result<Value, String> {
        let claimed = self.claimed.as_mut().ok_or("Open the setup link again.")?;
        let json = seal::open(&claimed.blob, &claimed.link.secret, pin).map_err(|e: OpenError| e.message().to_owned())?;
        let parsed = format::parse(&json)?;
        let preview = json!({ "kit": parsed.redacted, "digest": parsed.digest(), "keys": parsed.keys.keys().collect::<Vec<_>>() });
        claimed.opened = Some(parsed);
        Ok(preview)
    }

    /// Applies the opened kit, once the owner authenticated: checks the preview's digest, writes each key whose
    /// provider has none with `write`, and drops the claimed kit. `has` says whether a provider has a key here.
    pub fn apply(
        &mut self,
        digest: &str,
        has: impl Fn(&str) -> bool,
        mut write: impl FnMut(&str, &str) -> Result<(), String>,
    ) -> Result<Applied, String> {
        let opened = self.claimed.as_ref().and_then(|c| c.opened.as_ref()).ok_or("Open the setup link again.")?;
        if opened.digest() != digest {
            return Err("This setup kit changed since you previewed it. Open the link again.".into());
        }
        let claimed = self.claimed.take().expect("checked above");
        let opened = claimed.opened.expect("checked above");
        let mut written = Vec::new();
        let mut skipped = Vec::new();
        for (provider, key) in &opened.keys {
            if has(provider) {
                skipped.push(provider.clone());
                continue;
            }
            write(provider, key)?;
            written.push(provider.clone());
        }
        let message = json!({
            "type": APPLY,
            "kit": opened.redacted,
            "digest": digest,
            "keys": { "written": written, "skipped": skipped },
            "authenticated": true,
        });
        Ok(Applied { written, skipped, message })
    }

    /// Drops the claimed kit (the preview was closed).
    pub fn discard(&mut self) {
        self.claimed = None;
    }
}

/// Whether a client message is one only Rust may send to the agent. The UI's `send` and `confirm` refuse these.
pub fn reserved(message: &Value) -> bool {
    let kind = |v: &Value| v.get("type").and_then(Value::as_str) == Some(APPLY);
    kind(message) || message.get("command").is_some_and(kind)
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: &str = "sk-or-v1-feedfacecafebeef0123";

    fn ui_kit() -> String {
        json!({ "format": "divergent.setup-kit", "version": 1, "name": "Family", "models": { "provider": "openrouter" } }).to_string()
    }

    /// Makes a kit with a drafted key and claims it as a recipient.
    fn made_and_claimed() -> (Custody, Option<String>) {
        let mut maker = Custody::default();
        maker.draft_key("openrouter", &format!("  {KEY}\n")).unwrap();
        assert_eq!(maker.drafted(), vec!["openrouter"]);
        let (sealed, redacted) = maker.seal(&ui_kit()).unwrap();
        maker.forget_draft(None);
        assert!(maker.drafted().is_empty());
        assert!(!redacted.to_string().contains(KEY));
        let pin = sealed.pin.as_ref().map(|p| p.to_string());
        assert!(pin.is_some(), "a kit with a key gets a PIN");
        let link = Link::new("relay.example.com", &sealed.id, &sealed.secret).unwrap();
        let mut recipient = Custody::default();
        assert!(recipient.claimed(link, sealed.blob).unwrap());
        (recipient, pin)
    }

    #[test]
    fn a_kit_from_the_ui_cant_carry_keys() {
        let mut maker = Custody::default();
        let with_keys = json!({ "format": "divergent.setup-kit", "version": 1, "keys": { "openai": "sk-abc" } }).to_string();
        assert!(maker.seal(&with_keys).err().unwrap().contains("only through the key field"));
        assert!(maker.draft_key("mcp-abcd12", "t").is_err());
        assert!(maker.draft_key("openai", "two words").is_err());
    }

    #[test]
    fn a_kit_key_never_reaches_javascript() {
        let (mut recipient, pin) = made_and_claimed();
        assert!(recipient.open(None).unwrap_err().contains("PIN"));
        // The preview, what JavaScript receives, holds the provider's name and never the key.
        let preview = recipient.open(pin.as_deref()).unwrap();
        let shown = preview.to_string();
        assert!(!shown.contains(KEY) && !shown.contains("feedface"), "{shown}");
        assert_eq!(preview["kit"]["keys"], json!({ "openrouter": "openrouter" }));
        assert_eq!(preview["keys"], json!(["openrouter"]));
        // Applying writes the key through Rust only, and the agent's message holds none.
        let digest = preview["digest"].as_str().unwrap().to_owned();
        let mut keychain = BTreeMap::new();
        let applied = recipient
            .apply(&digest, |_| false, |p, k| {
                keychain.insert(p.to_owned(), k.to_owned());
                Ok(())
            })
            .unwrap();
        assert_eq!(keychain.get("openrouter").map(String::as_str), Some(KEY));
        assert_eq!(applied.written, vec!["openrouter"]);
        assert!(!applied.message.to_string().contains(KEY));
        assert_eq!(applied.message["type"], APPLY);
        // The kit is gone once applied.
        assert!(recipient.apply(&digest, |_| false, |_, _| Ok(())).is_err());
    }

    #[test]
    fn apply_refuses_a_kit_that_changed_since_the_preview() {
        let (mut recipient, pin) = made_and_claimed();
        recipient.open(pin.as_deref()).unwrap();
        let mut wrote = false;
        let error = recipient.apply(&"0".repeat(64), |_| false, |_, _| {
            wrote = true;
            Ok(())
        });
        assert!(error.err().unwrap().contains("changed since you previewed"));
        assert!(!wrote);
    }

    #[test]
    fn apply_never_replaces_a_key() {
        let (mut recipient, pin) = made_and_claimed();
        let digest = recipient.open(pin.as_deref()).unwrap()["digest"].as_str().unwrap().to_owned();
        let applied = recipient.apply(&digest, |p| p == "openrouter", |_, _| panic!("must not write")).unwrap();
        assert_eq!(applied.skipped, vec!["openrouter"]);
        assert_eq!(applied.message["keys"]["skipped"], json!(["openrouter"]));
    }

    #[test]
    fn only_rust_sends_kit_apply() {
        assert!(reserved(&json!({ "type": "kit-apply", "kit": {} })));
        assert!(reserved(&json!({ "type": "bot-request", "botId": "x", "command": { "type": "kit-apply" } })));
        assert!(!reserved(&json!({ "type": "kit-preview" })));
    }
}
