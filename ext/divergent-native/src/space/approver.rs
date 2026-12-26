//! This device's approval key (docs/architecture/devices.md "Signed approvals"). On an iPhone or iPad it is made in the
//! Secure Enclave, and only Face ID, Touch ID or the passcode releases a signature. Where the app can't use one (the
//! Simulator, a Mac, tests) a software key stands in and asks for device authentication before it signs.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;

/// What signs Allow on this device.
pub trait Approver: Send + Sync {
    /// The public key, SEC1 bytes in base64, as the roster has it.
    fn public_key(&self) -> String;
    /// Signs `bytes` (ECDSA P-256, SHA-256, DER), after the owner authenticated; an error when they didn't.
    fn sign(&self, bytes: &[u8], reason: &str) -> Result<Vec<u8>, String>;
}

/// A software approval key, for the Simulator and tests: `authenticate` must pass before each signature.
pub struct SoftwareApprover {
    key: p256::ecdsa::SigningKey,
    authenticate: Box<dyn Fn(&str) -> bool + Send + Sync>,
}

impl SoftwareApprover {
    pub fn new(secret: &[u8; 32], authenticate: Box<dyn Fn(&str) -> bool + Send + Sync>) -> Result<SoftwareApprover, String> {
        let key = p256::ecdsa::SigningKey::from_slice(secret).map_err(|e| e.to_string())?;
        Ok(SoftwareApprover { key, authenticate })
    }
}

impl Approver for SoftwareApprover {
    fn public_key(&self) -> String {
        STANDARD.encode(self.key.verifying_key().to_sec1_bytes())
    }

    fn sign(&self, bytes: &[u8], reason: &str) -> Result<Vec<u8>, String> {
        use p256::ecdsa::signature::Signer;
        if !(self.authenticate)(reason) {
            return Err("Authentication was cancelled".into());
        }
        let signature: p256::ecdsa::Signature = self.key.sign(bytes);
        Ok(signature.to_der().as_bytes().to_vec())
    }
}

/// The approval key in the Secure Enclave: made at pairing, usable only with the owner present.
#[cfg(all(target_os = "ios", not(target_abi = "sim")))]
pub mod enclave {
    use security_framework::access_control::{ProtectionMode, SecAccessControl};
    use security_framework::item::{ItemClass, ItemSearchOptions, Reference, SearchResult};
    use security_framework::key::{Algorithm, GenerateKeyOptions, KeyType, SecKey, Token};
    use security_framework::passwords_options::AccessControlOptions;

    use super::{Approver, STANDARD};
    use base64::Engine;

    const LABEL: &str = "dev.divergent.app.space-approval-key";

    pub struct EnclaveApprover(SecKey);

    // SAFETY: SecKey references may be used from any thread.
    unsafe impl Send for EnclaveApprover {}
    unsafe impl Sync for EnclaveApprover {}

    impl EnclaveApprover {
        /// The key made when this device joined its space, or a new one.
        pub fn load_or_create() -> Result<EnclaveApprover, String> {
            if let Ok(found) = ItemSearchOptions::new().class(ItemClass::key()).label(LABEL).load_refs(true).search() {
                for result in found {
                    if let SearchResult::Ref(Reference::Key(key)) = result {
                        return Ok(EnclaveApprover(key));
                    }
                }
            }
            // Only on this device, only while a passcode is set, and only with the owner present.
            let flags = (AccessControlOptions::PRIVATE_KEY_USAGE | AccessControlOptions::USER_PRESENCE).bits();
            let access = SecAccessControl::create_with_protection(Some(ProtectionMode::AccessibleWhenPasscodeSetThisDeviceOnly), flags).map_err(|e| e.to_string())?;
            let mut options = GenerateKeyOptions::default();
            options.set_key_type(KeyType::ec_sec_prime_random()).set_size_in_bits(256).set_token(Token::SecureEnclave).set_label(LABEL).set_access_control(access);
            SecKey::new(&options).map(EnclaveApprover).map_err(|e| e.to_string())
        }

        /// Leaving the space deletes it.
        pub fn delete_all() {
            for result in ItemSearchOptions::new().class(ItemClass::key()).label(LABEL).load_refs(true).search().into_iter().flatten() {
                if let SearchResult::Ref(Reference::Key(key)) = result {
                    let _ = key.delete();
                }
            }
        }
    }

    impl Approver for EnclaveApprover {
        fn public_key(&self) -> String {
            let point = self.0.public_key().and_then(|k| k.external_representation()).map(|d| d.to_vec()).unwrap_or_default();
            STANDARD.encode(point)
        }

        fn sign(&self, bytes: &[u8], _reason: &str) -> Result<Vec<u8>, String> {
            // The Secure Enclave asks for Face ID, Touch ID or the passcode itself before it signs.
            self.0.create_signature(Algorithm::ECDSASignatureMessageX962SHA256, bytes).map_err(|_| "Authentication was cancelled".to_owned())
        }
    }
}
