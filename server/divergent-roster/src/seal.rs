//! Sealing the space key to one device (docs/architecture/devices.md "Removing a device"): HPKE (RFC 9180) in base mode,
//! with X25519, HKDF-SHA256 and ChaCha20-Poly1305. What is sealed says for which space and device it is, so it opens
//! nowhere else. It doesn't say who sealed it, so a device keeps the key it has until the new one opened the space.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use hpke::aead::ChaCha20Poly1305;
use hpke::kdf::HkdfSha256;
use hpke::kem::X25519HkdfSha256;
use hpke::{Deserializable, Kem, OpModeR, OpModeS, Serializable, single_shot_open, single_shot_seal};
use zeroize::Zeroizing;

type Public = <X25519HkdfSha256 as Kem>::PublicKey;
type Private = <X25519HkdfSha256 as Kem>::PrivateKey;
type Encapped = <X25519HkdfSha256 as Kem>::EncappedKey;

const ENCAPPED: usize = 32;

fn public(text: &str) -> Option<Public> {
    Public::from_bytes(&STANDARD.decode(text).ok()?).ok()
}

/// A device's new sealing key: the private half, and the public one as the roster has it.
pub fn new_key() -> (Zeroizing<Vec<u8>>, String) {
    let (private, public) = X25519HkdfSha256::gen_keypair();
    (Zeroizing::new(private.to_bytes().to_vec()), STANDARD.encode(public.to_bytes()))
}

fn purpose(space: &str, device: &str) -> Vec<u8> {
    format!("divergent-space-key/1\n{space}\n{device}").into_bytes()
}

/// Seals a space key for the device with this public sealing key.
pub fn seal(key: &[u8; 32], space: &str, device: &str, to: &str) -> Option<String> {
    let (encapped, sealed) = single_shot_seal::<ChaCha20Poly1305, HkdfSha256, X25519HkdfSha256>(&OpModeS::Base, &public(to)?, &purpose(space, device), key, b"").ok()?;
    Some(STANDARD.encode([encapped.to_bytes().as_slice(), &sealed].concat()))
}

/// Opens it with the device's private sealing key; `None` when it is for somebody else or was changed.
pub fn open(sealed: &str, space: &str, device: &str, private: &[u8]) -> Option<Zeroizing<Vec<u8>>> {
    let sealed = STANDARD.decode(sealed).ok()?;
    let (encapped, sealed) = sealed.split_at_checked(ENCAPPED)?;
    let (encapped, private) = (Encapped::from_bytes(encapped).ok()?, Private::from_bytes(private).ok()?);
    let key = single_shot_open::<ChaCha20Poly1305, HkdfSha256, X25519HkdfSha256>(&OpModeR::Base, &private, &encapped, &purpose(space, device), sealed, b"").ok()?;
    Some(Zeroizing::new(key)).filter(|key| key.len() == 32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_space_key_opens_only_for_the_device_and_space_it_was_sealed_for() {
        let ((private, public), (other, _)) = (new_key(), new_key());
        let sealed = seal(&[7; 32], "space", "phone", &public).unwrap();
        assert_eq!(open(&sealed, "space", "phone", &private).unwrap().as_slice(), [7; 32]);
        assert!(open(&sealed, "space", "phone", &other).is_none());
        assert!(open(&sealed, "space", "tablet", &private).is_none());
        assert!(open(&sealed, "another", "phone", &private).is_none());
        let mut changed = STANDARD.decode(&sealed).unwrap();
        *changed.last_mut().unwrap() ^= 1;
        assert!(open(&STANDARD.encode(changed), "space", "phone", &private).is_none());
        assert!(open("", "space", "phone", &private).is_none());
        // Never the same twice, and nothing of the key shows.
        assert_ne!(sealed, seal(&[7; 32], "space", "phone", &public).unwrap());
        assert!(seal(&[7; 32], "space", "phone", "no key").is_none());
    }
}
