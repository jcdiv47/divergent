//! What a pairing code holds and what both devices make of it (docs/architecture/devices.md "Adding a device"). The
//! space carries the messages between the two but never has the code's secret, so it can't put other keys in the new
//! device's place.

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde_json::Value;
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

use crate::{Roster, digest_without};

const LINK: &str = "divergent://pair#1.";
/// A new-device link: the device needs the recovery code besides (devices.md "Adding a device").
const RECOVER: &str = "divergent://recover#1.";
/// In place of a space's ID: the space has no device yet, and the one that joins is its first.
pub const FIRST: &str = "first";

/// What the QR code and the link hold.
#[derive(Clone)]
pub struct Code {
    /// The space's one-time address, and the one key it lets in.
    pub address: Zeroizing<String>,
    pub client_key: Zeroizing<String>,
    pub secret: Zeroizing<[u8; 32]>,
    /// The space's ID, so that the new device can tell the roster it is sent from any other.
    pub space: String,
    /// Whether the new device signs itself in with the recovery code, since no other can.
    pub recover: bool,
}

impl Code {
    pub fn new(address: &str, client_key: &str, space: &str) -> Option<Code> {
        let mut secret = Zeroizing::new([0; 32]);
        getrandom::fill(&mut *secret).ok()?;
        Some(Code { address: address.to_owned().into(), client_key: client_key.to_owned().into(), secret, space: space.into(), recover: false })
    }

    pub fn recovering(self) -> Code {
        Code { recover: true, ..self }
    }

    pub fn link(&self) -> Zeroizing<String> {
        // What follows the # is in no request a browser sends.
        let kind = if self.recover { RECOVER } else { LINK };
        Zeroizing::new(format!("{kind}{}.{}.{}.{}", self.address.as_str(), self.client_key.as_str(), URL_SAFE_NO_PAD.encode(*self.secret), self.space))
    }

    pub fn parse(link: &str) -> Option<Code> {
        let (link, recover) = (link.trim(), link.trim().starts_with(RECOVER));
        let parts: Vec<&str> = link.strip_prefix(if recover { RECOVER } else { LINK })?.split('.').collect();
        let [address, client_key, secret, space] = parts[..] else { return None };
        let secret = Zeroizing::new(URL_SAFE_NO_PAD.decode(secret).ok()?);
        let hex = space.len() == 64 && space.bytes().all(|b| b.is_ascii_hexdigit());
        if address.is_empty() || client_key.is_empty() || !(hex || space == FIRST && !recover) {
            return None;
        }
        Some(Code { address: address.to_owned().into(), client_key: client_key.to_owned().into(), secret: Zeroizing::new(secret.as_slice().try_into().ok()?), space: space.into(), recover })
    }

    /// The six digits both screens show for the new device's name, platform and public keys.
    pub fn digits(&self, device: &Value) -> String {
        let digest = self.digest("digits", device);
        let number = digest[..8].iter().fold(0u64, |number, byte| number << 8 | u64::from(*byte));
        format!("{:06}", number % 1_000_000)
    }

    /// Shows whoever has the code that the new device's keys are from somebody who has it too. The space sees it, and
    /// learns neither the secret nor the digits.
    pub fn proof(&self, device: &Value) -> String {
        URL_SAFE_NO_PAD.encode(self.digest("proof", device))
    }

    fn digest(&self, what: &str, device: &Value) -> [u8; 32] {
        // Every part but the first has a fixed length, and nothing follows, so no two inputs are the same bytes.
        let mut hash = Sha256::new();
        hash.update(format!("divergent-pair/1 {what}\n"));
        hash.update(*self.secret);
        hash.update(digest_without(device, &[]));
        hash.finalize().into()
    }

    /// The roster the new device was sent, if it is this space's and has the device as it is. The first device's is what
    /// it signed itself, and nothing else.
    pub fn joined(&self, device: &Value, entries: &[Value]) -> Option<Roster> {
        let roster = Roster::from_entries(entries).ok()?;
        if self.space == FIRST {
            return (entries.len() == 1 && entries[0]["device"] == *device).then_some(roster);
        }
        let listed = entries.iter().any(|entry| entry["device"] == *device) && roster.device(device["id"].as_str()?).is_some();
        (roster.space() == self.space && listed).then_some(roster)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_code_survives_its_link() {
        let code = Code::new("tc-address_1", "privkey:ab", &"0a".repeat(32)).unwrap();
        let read = Code::parse(&format!(" {}\n", code.link().as_str())).unwrap();
        assert_eq!((read.address.as_str(), read.client_key.as_str(), &read.space), ("tc-address_1", "privkey:ab", &code.space));
        assert_eq!((*read.secret, read.recover), (*code.secret, false));
        let link = code.clone().recovering().link();
        assert!(Code::parse(&link).unwrap().recover && !link.starts_with(LINK));
        assert!(Code::parse(&Code::new("a", "k", FIRST).unwrap().recovering().link()).is_none(), "a space without a device has no code");
        assert_eq!(Code::parse(&Code::new("a", "k", FIRST).unwrap().link()).unwrap().space, FIRST);
        for bad in ["", "divergent://pair#1.a.b.c", "https://example.com", &code.link().replace("#1.", "#2."), &format!("{}.more", code.link().as_str())] {
            assert!(Code::parse(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn digits_and_proof_follow_from_the_secret_and_every_part_of_the_device() {
        let code = Code::new("a", "k", "s").unwrap();
        let device = json!({ "id": "1", "name": "Phone", "tunnelKey": "t", "approvalKey": "p" });
        assert_eq!(code.digits(&device).len(), 6);
        assert_eq!(code.proof(&device), code.proof(&json!({ "approvalKey": "p", "tunnelKey": "t", "name": "Phone", "id": "1" })));
        for field in ["id", "name", "tunnelKey", "approvalKey"] {
            let mut other = device.clone();
            other[field] = json!("x");
            assert_ne!(code.proof(&device), code.proof(&other));
        }
        assert_ne!(code.proof(&device), Code::new("a", "k", "s").unwrap().proof(&device));
        // Fixed, since apps of other builds have to show the same.
        let known = Code { secret: Zeroizing::new([7; 32]), ..code };
        let expected = Sha256::digest([b"divergent-pair/1 proof\n".as_slice(), &[7; 32], Sha256::digest(b"{\"a\":1}").iter().map(|b| format!("{b:02x}")).collect::<String>().as_bytes()].concat());
        assert_eq!(known.proof(&json!({ "a": 1 })), URL_SAFE_NO_PAD.encode(expected));
    }
}
