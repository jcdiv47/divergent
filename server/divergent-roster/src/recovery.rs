//! Recovery codes (docs/architecture/server.md "The recovery code"): 128 random bits that a person writes down. Two key
//! pairs follow from a code: one signs for a new device, and what opens the space is sealed to the other. Whoever keeps
//! the public halves can seal for the code, also something new, and never has it.
//!
//! A code has 32 characters in groups of four, without I, L, O and U. The last 32 of its 160 bits check the others and say
//! whose code it is, so a mistyped one is found at once, and the server's isn't taken for a person's.

use p256::ecdsa::SigningKey;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

use crate::seal;

const ALPHABET: &[u8; 32] = b"ABCDEFGHJKMNPQRSTVWXYZ0123456789";
const SECRET: usize = 16;
const CHECK: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Whose {
    /// Opens their space.
    Person,
    /// Opens the server's part of a backup.
    Server,
}

pub struct RecoveryCode {
    secret: Zeroizing<[u8; SECRET]>,
    whose: Whose,
}

impl RecoveryCode {
    pub fn new(whose: Whose) -> Option<RecoveryCode> {
        let mut secret = Zeroizing::new([0; SECRET]);
        getrandom::fill(&mut *secret).ok()?;
        Some(RecoveryCode { secret, whose })
    }

    pub fn text(&self) -> Zeroizing<String> {
        let check = self.derive("check");
        let bytes = Zeroizing::new([self.secret.as_slice(), &check[..CHECK]].concat());
        // Five bytes are eight characters.
        let mut text = Zeroizing::new(String::with_capacity(39));
        for (at, five) in bytes.chunks_exact(5).enumerate() {
            let bits = five.iter().fold(0u64, |bits, byte| bits << 8 | u64::from(*byte));
            for place in (0..8).rev() {
                if place % 4 == 3 && (at, place) != (0, 7) {
                    text.push('-');
                }
                text.push(ALPHABET[(bits >> (5 * place) & 31) as usize] as char);
            }
        }
        text
    }

    /// Reads a code as somebody typed it: any case, spaces or dashes, and the letters taken for digits.
    pub fn parse(text: &str, whose: Whose) -> Result<RecoveryCode, &'static str> {
        let mut digits = Zeroizing::new(Vec::with_capacity(32));
        for c in text.chars().filter(|c| !c.is_whitespace() && *c != '-') {
            let c = match c.to_ascii_uppercase() {
                'O' => '0',
                'I' | 'L' => '1',
                c => c,
            };
            digits.push(ALPHABET.iter().position(|a| *a as char == c).ok_or("That code has a character that isn't in any code.")? as u64);
            if digits.len() > 32 {
                break;
            }
        }
        if digits.len() != 32 {
            return Err("A recovery code has 32 letters and digits.");
        }
        let mut bytes = Zeroizing::new(Vec::with_capacity(SECRET + CHECK));
        for eight in digits.chunks_exact(8) {
            let bits = eight.iter().fold(0, |bits, digit| bits << 5 | digit);
            bytes.extend((0..5).rev().map(|place| (bits >> (8 * place)) as u8));
        }
        let (secret, check) = bytes.split_at(SECRET);
        let of = |whose| RecoveryCode { secret: Zeroizing::new(secret.try_into().expect("16 bytes")), whose };
        let fits = |code: &RecoveryCode| code.derive("check")[..CHECK] == *check;
        let other = if whose == Whose::Person { Whose::Server } else { Whose::Person };
        if fits(&of(whose)) {
            Ok(of(whose))
        } else if fits(&of(other)) {
            Err(if whose == Whose::Person { "That is the server's recovery code, not a person's." } else { "That is a person's recovery code, not the server's." })
        } else {
            Err("That code has a typing mistake.")
        }
    }

    /// Signs as [`crate::RECOVERY`].
    pub fn signing_key(&self) -> SigningKey {
        // Nearly every 32 bytes are a P-256 key; both sides take the first that are.
        (0u32..).find_map(|n| SigningKey::from_slice(&*self.derive(&format!("signing {n}"))).ok()).expect("a key")
    }

    /// The private half of what is sealed to the code.
    pub fn sealing_key(&self) -> Zeroizing<[u8; 32]> {
        self.derive("sealing")
    }

    /// The public half of [`RecoveryCode::sealing_key`].
    pub fn sealed_to(&self) -> String {
        seal::public_of(&*self.sealing_key()).expect("any 32 bytes are a key")
    }

    /// What the roster has of the code.
    pub fn public(&self) -> Value {
        json!({ "signingKey": crate::public(&self.signing_key()), "sealingKey": self.sealed_to() })
    }

    fn derive(&self, what: &str) -> Zeroizing<[u8; 32]> {
        let whose = if self.whose == Whose::Person { "person" } else { "server" };
        let mut hash = Sha256::new();
        // The secret has a fixed length and comes last, so no two inputs are the same bytes.
        hash.update(format!("divergent-recovery/1 {whose} {what}\n"));
        hash.update(*self.secret);
        Zeroizing::new(hash.finalize().into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_code_survives_being_written_down() {
        let code = RecoveryCode::new(Whose::Person).unwrap();
        let text = code.text();
        assert!(text.len() == 39 && text.split('-').count() == 8 && text.split('-').all(|group| group.len() == 4), "{}", text.as_str());
        let typed = text.to_lowercase().replace('-', " ").replace('0', "o").replace('1', "l");
        for typed in [text.as_str(), &typed, &text.replace('-', "")] {
            assert_eq!(RecoveryCode::parse(typed, Whose::Person).ok().unwrap().public(), code.public());
        }
        assert_ne!(RecoveryCode::new(Whose::Person).unwrap().public(), code.public());
        assert!(RecoveryCode::parse(&text, Whose::Server).err().unwrap().contains("a person's"));
        for bad in ["", "ABCD", &text[..38], &format!("{}A", text.as_str()), "????-????"] {
            assert!(RecoveryCode::parse(bad, Whose::Person).is_err(), "{bad}");
        }
        // One wrong character, or two that changed places.
        for at in (0..39).filter(|at| at % 5 != 4) {
            let mut wrong = text.as_bytes().to_vec();
            wrong[at] = if wrong[at] == b'A' { b'B' } else { b'A' };
            assert!(RecoveryCode::parse(std::str::from_utf8(&wrong).unwrap(), Whose::Person).is_err());
        }
    }

    #[test]
    fn what_follows_from_a_code_stays_the_same() {
        // Fixed, since a code is written down for years and other builds have to read it.
        let code = RecoveryCode { secret: Zeroizing::new([7; SECRET]), whose: Whose::Person };
        assert_eq!(code.text().as_str(), "A6DT-RB2H-A6DT-RB2H-A6DT-RB2H-A90N-M3YC");
        assert_eq!(code.sealed_to(), "S1Bojg2o2z47+Lg2er142fYyWJeLt8+aSaNqb6xJf1M=");
        assert_eq!(code.public()["signingKey"], "BAh4r27JxbQppGDwgNRnxvt77G+XpVDbiTyaFR+xtbVi4CG4TAF5lu/fNeglgNVdQzi/53nSpc0kueCgrodSN8Y=");
        let server = RecoveryCode { secret: Zeroizing::new([7; SECRET]), whose: Whose::Server };
        assert_ne!(server.sealed_to(), code.sealed_to());
    }
}
