//! Sealing a kit, and its links (docs/architecture/setup-kits.md "Links").
//!
//! A sealed kit is one header byte, a 24-byte nonce, and the XChaCha20-Poly1305 ciphertext of the kit's JSON with
//! `setup-kit` as associated data. The header says how the kit key comes from the link's 32-byte secret: `01`, the
//! secret is the key; `02` (a kit that holds a key), Argon2id of a six-digit PIN with the secret as salt. The relay
//! holds this blob under a random ID; the secret rides only in the link's fragment.

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use chacha20poly1305::XChaCha20Poly1305;
use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use zeroize::Zeroizing;

pub const AAD: &[u8] = b"setup-kit";
pub const HEADER_SECRET: u8 = 0x01;
pub const HEADER_PIN: u8 = 0x02;
const NONCE: usize = 24;
const TAG: usize = 16;
/// The largest blob the relay or a recipient accepts: a 256 KiB kit, sealed.
pub const MAX_SEALED: usize = super::format::MAX_BYTES + 1 + NONCE + TAG;

/// Argon2id's cost for a PIN-protected kit: 64 MiB, three passes, one lane.
pub const ARGON2_MEMORY_KIB: u32 = 64 * 1024;
pub const ARGON2_PASSES: u32 = 3;
pub const ARGON2_LANES: u32 = 1;

/// A sealed kit and what opens it. The secret and PIN are shown once, on the sheet that made the kit.
pub struct Sealed {
    pub id: String,
    pub secret: Zeroizing<[u8; 32]>,
    pub pin: Option<Zeroizing<String>>,
    pub blob: Vec<u8>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum OpenError {
    /// The kit holds a key and needs its PIN.
    NeedsPin,
    /// The secret or PIN is wrong, or the blob was changed.
    WontOpen,
    /// Not a sealed kit at all.
    Damaged,
}

impl OpenError {
    pub fn message(&self) -> &'static str {
        match self {
            OpenError::NeedsPin => "Enter the PIN that came with this setup link.",
            OpenError::WontOpen => "This setup link and PIN don't open the kit. Check the PIN, or ask for a new link.",
            OpenError::Damaged => "This setup link doesn't hold a setup kit.",
        }
    }
}

fn random<const N: usize>() -> Zeroizing<[u8; N]> {
    let mut bytes = Zeroizing::new([0u8; N]);
    getrandom::fill(bytes.as_mut()).expect("the system's random source");
    bytes
}

/// A six-digit PIN, uniform over 000000–999999.
fn new_pin() -> Zeroizing<String> {
    loop {
        let bytes = random::<4>();
        let n = u32::from_le_bytes(*bytes);
        // Rejection sampling: the largest multiple of a million below 2^32.
        if n < 4_294_000_000 {
            return Zeroizing::new(format!("{:06}", n % 1_000_000));
        }
    }
}

fn pin_ok(pin: &str) -> bool {
    pin.len() == 6 && pin.bytes().all(|b| b.is_ascii_digit())
}

/// The kit key for a header: the secret itself, or Argon2id of the PIN salted with the secret.
fn kit_key(header: u8, secret: &[u8; 32], pin: Option<&str>) -> Result<Zeroizing<[u8; 32]>, OpenError> {
    match header {
        HEADER_SECRET => Ok(Zeroizing::new(*secret)),
        HEADER_PIN => {
            let pin = pin.map(str::trim).filter(|p| !p.is_empty()).ok_or(OpenError::NeedsPin)?;
            if !pin_ok(pin) {
                return Err(OpenError::WontOpen);
            }
            let params = argon2::Params::new(ARGON2_MEMORY_KIB, ARGON2_PASSES, ARGON2_LANES, Some(32)).expect("valid Argon2 parameters");
            let argon = argon2::Argon2::new(argon2::Algorithm::Argon2id, argon2::Version::V0x13, params);
            let mut key = Zeroizing::new([0u8; 32]);
            argon.hash_password_into(pin.as_bytes(), secret, key.as_mut()).map_err(|_| OpenError::WontOpen)?;
            Ok(key)
        }
        _ => Err(OpenError::Damaged),
    }
}

/// Seals a kit's JSON. `with_pin`: the kit holds a key, so it gets a new PIN.
pub fn seal(json: &[u8], with_pin: bool) -> Sealed {
    let secret = random::<32>();
    let id = URL_SAFE_NO_PAD.encode(*random::<16>());
    let pin = with_pin.then(new_pin);
    let header = if with_pin { HEADER_PIN } else { HEADER_SECRET };
    let key = kit_key(header, &secret, pin.as_deref().map(String::as_str)).expect("a fresh PIN derives");
    let nonce = random::<NONCE>();
    let cipher = XChaCha20Poly1305::new(&(*key).into());
    let ciphertext = cipher.encrypt(&(*nonce).into(), Payload { msg: json, aad: AAD }).expect("sealing a kit");
    let mut blob = Vec::with_capacity(1 + NONCE + ciphertext.len());
    blob.push(header);
    blob.extend_from_slice(nonce.as_ref());
    blob.extend_from_slice(&ciphertext);
    Sealed { id, secret, pin, blob }
}

/// Whether a sealed kit asks for a PIN.
pub fn needs_pin(blob: &[u8]) -> bool {
    blob.first() == Some(&HEADER_PIN)
}

/// Opens a sealed kit, returning its JSON.
pub fn open(blob: &[u8], secret: &[u8; 32], pin: Option<&str>) -> Result<Zeroizing<Vec<u8>>, OpenError> {
    if blob.len() < 1 + NONCE + TAG || blob.len() > MAX_SEALED {
        return Err(OpenError::Damaged);
    }
    let key = kit_key(blob[0], secret, pin)?;
    let nonce: [u8; NONCE] = blob[1..1 + NONCE].try_into().expect("24 bytes");
    let cipher = XChaCha20Poly1305::new(&(*key).into());
    cipher
        .decrypt(&nonce.into(), Payload { msg: &blob[1 + NONCE..], aad: AAD })
        .map(Zeroizing::new)
        .map_err(|_| OpenError::WontOpen)
}

// ---- links -------------------------------------------------------------------------------------------------------

/// Where a kit is and what opens it, as a link carries it.
#[derive(Debug, PartialEq, Eq)]
pub struct Link {
    /// The relay's host, with a port when it isn't 443.
    pub relay: String,
    pub id: String,
    pub secret: Zeroizing<[u8; 32]>,
}

fn relay_ok(relay: &str) -> bool {
    reqwest::Url::parse(&format!("https://{relay}/"))
        .ok()
        .is_some_and(|u| u.host_str().is_some() && u.path() == "/" && u.username().is_empty() && u.password().is_none() && u.query().is_none())
        && !relay.contains(['/', '?', '#', '@'])
}

fn id_ok(id: &str) -> bool {
    id.len() == 22 && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

impl Link {
    pub fn new(relay: &str, id: &str, secret: &[u8; 32]) -> Result<Link, String> {
        let relay = relay.trim().to_ascii_lowercase();
        if !relay_ok(&relay) {
            return Err("The relay's address should be a host name, like relay.example.com.".into());
        }
        if !id_ok(id) {
            return Err("That isn't a setup kit's ID.".into());
        }
        Ok(Link { relay, id: id.to_owned(), secret: Zeroizing::new(*secret) })
    }

    fn fragment(&self) -> Zeroizing<String> {
        Zeroizing::new(URL_SAFE_NO_PAD.encode(*self.secret))
    }

    /// `https://<relay>/k/<id>#<secret>`: the link you send.
    pub fn web(&self) -> Zeroizing<String> {
        Zeroizing::new(format!("https://{}/k/{}#{}", self.relay, self.id, *self.fragment()))
    }

    /// `divergent://kit?relay=<relay>&id=<id>#<secret>`: what the relay's page opens and the QR code holds.
    pub fn app(&self) -> Zeroizing<String> {
        Zeroizing::new(format!("divergent://kit?relay={}&id={}#{}", self.relay, self.id, *self.fragment()))
    }

    /// Where the kit's blob is claimed.
    pub fn claim_url(&self) -> String {
        format!("https://{}/k/{}", self.relay, self.id)
    }

    /// Reads either form of the link (surrounding spaces are ignored).
    pub fn parse(text: &str) -> Result<Link, String> {
        const NOT_A_LINK: &str = "That isn't a setup link.";
        let text = text.trim();
        let (address, fragment) = text.split_once('#').ok_or(NOT_A_LINK)?;
        let mut secret = Zeroizing::new([0u8; 32]);
        let decoded = Zeroizing::new(URL_SAFE_NO_PAD.decode(fragment).map_err(|_| NOT_A_LINK)?);
        if decoded.len() != 32 {
            return Err(NOT_A_LINK.into());
        }
        secret.copy_from_slice(&decoded);
        let (relay, id) = if let Some(rest) = address.strip_prefix("https://") {
            let (relay, path) = rest.split_once('/').ok_or(NOT_A_LINK)?;
            (relay.to_owned(), path.strip_prefix("k/").ok_or(NOT_A_LINK)?.to_owned())
        } else if let Some(query) = address.strip_prefix("divergent://kit?") {
            let mut relay = None;
            let mut id = None;
            for pair in query.split('&') {
                match pair.split_once('=') {
                    Some(("relay", v)) if relay.is_none() => relay = Some(v.to_owned()),
                    Some(("id", v)) if id.is_none() => id = Some(v.to_owned()),
                    _ => return Err(NOT_A_LINK.into()),
                }
            }
            (relay.ok_or(NOT_A_LINK)?, id.ok_or(NOT_A_LINK)?)
        } else {
            return Err(NOT_A_LINK.into());
        };
        Link::new(&relay, &id, &secret).map_err(|_| NOT_A_LINK.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kit_without_a_key_opens_with_the_link_alone() {
        let sealed = seal(b"{\"a\":1}", false);
        assert!(sealed.pin.is_none());
        assert!(!needs_pin(&sealed.blob));
        assert_eq!(&*open(&sealed.blob, &sealed.secret, None).unwrap(), b"{\"a\":1}");
        let mut other = *sealed.secret;
        other[0] ^= 1;
        assert_eq!(open(&sealed.blob, &other, None), Err(OpenError::WontOpen));
    }

    #[test]
    fn a_kit_with_a_key_needs_its_pin() {
        let sealed = seal(b"{\"keys\":{}}", true);
        let pin = sealed.pin.as_deref().unwrap().clone();
        assert!(pin_ok(&pin));
        assert!(needs_pin(&sealed.blob));
        assert_eq!(open(&sealed.blob, &sealed.secret, None), Err(OpenError::NeedsPin));
        let wrong = format!("{:06}", (pin.parse::<u32>().unwrap() + 1) % 1_000_000);
        assert_eq!(open(&sealed.blob, &sealed.secret, Some(&wrong)), Err(OpenError::WontOpen));
        assert_eq!(open(&sealed.blob, &sealed.secret, Some("12a456")), Err(OpenError::WontOpen));
        assert_eq!(&*open(&sealed.blob, &sealed.secret, Some(&pin)).unwrap(), b"{\"keys\":{}}");
        // The secret alone, without the PIN's derivation, doesn't open it: a changed header byte fails.
        let mut downgraded = sealed.blob.clone();
        downgraded[0] = HEADER_SECRET;
        assert_eq!(open(&downgraded, &sealed.secret, None), Err(OpenError::WontOpen));
    }

    #[test]
    fn a_changed_blob_doesnt_open() {
        let sealed = seal(b"{\"name\":\"Family\"}", false);
        for at in [1, 1 + NONCE, sealed.blob.len() - 1] {
            let mut changed = sealed.blob.clone();
            changed[at] ^= 0x80;
            assert_eq!(open(&changed, &sealed.secret, None), Err(OpenError::WontOpen), "byte {at}");
        }
        assert_eq!(open(&sealed.blob[..10], &sealed.secret, None), Err(OpenError::Damaged));
        let mut unknown = sealed.blob.clone();
        unknown[0] = 9;
        assert_eq!(open(&unknown, &sealed.secret, None), Err(OpenError::Damaged));
    }

    #[test]
    fn ids_secrets_and_pins_are_fresh() {
        let a = seal(b"{}", true);
        let b = seal(b"{}", true);
        assert_ne!(a.id, b.id);
        assert_ne!(*a.secret, *b.secret);
        assert_ne!(a.blob, b.blob);
        assert_eq!(a.id.len(), 22);
    }

    #[test]
    fn links_round_trip_and_keep_the_secret_in_the_fragment() {
        let sealed = seal(b"{}", false);
        let link = Link::new("Relay.Example.com", &sealed.id, &sealed.secret).unwrap();
        let web = link.web();
        assert!(web.starts_with(&format!("https://relay.example.com/k/{}#", sealed.id)));
        assert_eq!(Link::parse(&web).unwrap(), link);
        assert_eq!(Link::parse(&format!("  {}\n", *link.app())).unwrap(), link);
        assert!(!link.claim_url().contains('#'));
        let secret = URL_SAFE_NO_PAD.encode(*sealed.secret);
        assert!(!link.claim_url().contains(&secret));
        assert_eq!(Link::new("relay.example.com:8443", &sealed.id, &sealed.secret).unwrap().claim_url(), format!("https://relay.example.com:8443/k/{}", sealed.id));
    }

    #[test]
    fn refuses_links_that_arent_setup_links() {
        let sealed = seal(b"{}", false);
        let secret = URL_SAFE_NO_PAD.encode(*sealed.secret);
        let id = &sealed.id;
        for bad in [
            format!("http://relay.example.com/k/{id}#{secret}"),
            format!("https://relay.example.com/k/{id}"),
            format!("https://relay.example.com/x/{id}#{secret}"),
            format!("https://relay.example.com/k/{id}#{}", &secret[..20]),
            format!("https://user@relay.example.com/k/{id}#{secret}"),
            format!("https://relay.example.com/k/short#{secret}"),
            format!("divergent://kit?relay=relay.example.com&id={id}&id={id}#{secret}"),
            format!("divergent://kit?relay=evil.example/x&id={id}#{secret}"),
            format!("divergent://pair?relay=relay.example.com&id={id}#{secret}"),
        ] {
            assert!(Link::parse(&bad).is_err(), "{bad}");
        }
    }
}
