//! This device's approval key (docs/architecture/devices.md "Signed approvals"), which signs only with the owner present:
//! Face ID, Touch ID, the passcode or password, or the screen lock releases each signature. On an iPhone, iPad or Mac it is
//! made in the Secure Enclave, on Android in the Keystore, and never leaves either. Where there is neither (the Simulator, a
//! Mac without a Secure Enclave, tests) a software key stands in and asks for device authentication before it signs.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;

/// The key the roster has for this device isn't here any more, as when its screen lock was turned off.
#[cfg_attr(not(any(target_os = "macos", target_os = "ios", target_os = "android")), allow(dead_code))]
pub const GONE: &str = "This device's approval key is gone. Leave the server on this device, then add it again.";

/// What signs Allow on this device.
pub trait Approver: Send + Sync {
    /// The public key, SEC1 bytes in base64, as the roster has it.
    fn public_key(&self) -> String;
    /// Signs `bytes` (ECDSA P-256, SHA-256, DER), after the owner authenticated; `None` when they cancelled that.
    fn sign(&self, bytes: &[u8], reason: &str) -> Result<Option<Vec<u8>>, String>;
}

/// What a signature the Secure Enclave didn't make comes to: `None` when the owner didn't authenticate.
#[cfg(any(target_os = "macos", all(target_os = "ios", not(target_abi = "sim"))))]
fn refused(error: &core_foundation::error::CFError) -> Result<Option<Vec<u8>>, String> {
    /// `errSecUserCanceled`, `errSecAuthFailed`.
    const DECLINED: [isize; 2] = [-128, -25293];
    log::info!("the approval key didn't sign: {error}");
    let domain = error.domain().to_string();
    if domain == "com.apple.LocalAuthentication" || (domain == "NSOSStatusErrorDomain" && DECLINED.contains(&error.code())) { Ok(None) } else { Err(format!("This device couldn't sign: {}", error.description())) }
}

/// A software approval key, where there is no secure hardware for one: `authenticate` must pass before each signature.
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

    fn sign(&self, bytes: &[u8], reason: &str) -> Result<Option<Vec<u8>>, String> {
        use p256::ecdsa::signature::Signer;
        if !(self.authenticate)(reason) {
            return Ok(None);
        }
        let signature: p256::ecdsa::Signature = self.key.sign(bytes);
        Ok(Some(signature.to_der().as_bytes().to_vec()))
    }
}

/// The approval key in the Secure Enclave: made at pairing, usable only with the owner present.
#[cfg(all(target_os = "ios", not(target_abi = "sim")))]
pub mod enclave {
    use security_framework::access_control::{ProtectionMode, SecAccessControl};
    use security_framework::item::{ItemClass, ItemSearchOptions, Reference, SearchResult};
    use security_framework::key::{Algorithm, GenerateKeyOptions, KeyType, SecKey, Token};
    use security_framework::passwords_options::AccessControlOptions;

    use super::{Approver, GONE, STANDARD, refused};
    use base64::Engine;

    const LABEL: &str = "dev.divergent.app.space-approval-key";

    pub struct EnclaveApprover(SecKey);

    // SAFETY: SecKey references may be used from any thread.
    unsafe impl Send for EnclaveApprover {}
    unsafe impl Sync for EnclaveApprover {}

    impl EnclaveApprover {
        /// The key made when this device joined its space.
        pub fn load() -> Result<EnclaveApprover, String> {
            if let Ok(found) = ItemSearchOptions::new().class(ItemClass::key()).label(LABEL).load_refs(true).search() {
                for result in found {
                    if let SearchResult::Ref(Reference::Key(key)) = result {
                        return Ok(EnclaveApprover(key));
                    }
                }
            }
            Err(GONE.into())
        }

        /// A new key, in place of the one there was.
        pub fn make() -> Result<EnclaveApprover, String> {
            EnclaveApprover::delete_all();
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

        fn sign(&self, bytes: &[u8], _reason: &str) -> Result<Option<Vec<u8>>, String> {
            // The Secure Enclave asks for Face ID, Touch ID or the passcode itself before it signs.
            let signed = self.0.create_signature(Algorithm::ECDSASignatureMessageX962SHA256, bytes);
            if signed.is_ok() {
                crate::auth::passed();
            }
            signed.map_or_else(|error| refused(&error), |signature| Ok(Some(signature)))
        }
    }
}

/// The approval key in a Mac's Secure Enclave. The app has no Keychain group of its own, which a key kept there by the system
/// needs, so it keeps the key's handle itself: the key as the Enclave sealed it, which only this Mac's can use, and only with
/// the owner present.
#[cfg(target_os = "macos")]
pub mod enclave {
    use core_foundation::base::{CFType, TCFType};
    use core_foundation::data::CFData;
    use core_foundation::dictionary::CFDictionary;
    use core_foundation::error::CFError;
    use core_foundation::string::CFString;
    use objc2::rc::Retained;
    use objc2_foundation::NSString;
    use objc2_local_authentication::LAContext;
    use security_framework::access_control::{ProtectionMode, SecAccessControl};
    use security_framework::key::{Algorithm, GenerateKeyOptions, KeyType, SecKey, Token};
    use security_framework::passwords_options::AccessControlOptions;
    use security_framework_sys::item::{
        kSecAttrKeyClass, kSecAttrKeyClassPrivate, kSecAttrKeyType, kSecAttrKeyTypeECSECPrimeRandom, kSecAttrTokenID, kSecAttrTokenIDSecureEnclave,
        kSecUseAuthenticationContext,
    };
    use security_framework_sys::key::SecKeyCreateWithData;

    use super::{Approver, STANDARD, refused};
    use base64::Engine;

    /// The attribute that holds a key's handle (`kSecAttrTokenOID`), which CryptoKit's `dataRepresentation` is too.
    const HANDLE: &str = "toid";

    pub struct EnclaveApprover {
        handle: Vec<u8>,
        public: String,
    }

    impl EnclaveApprover {
        /// A new key. Its handle is the caller's to keep.
        pub fn make() -> Result<EnclaveApprover, String> {
            EnclaveApprover::make_with(AccessControlOptions::PRIVATE_KEY_USAGE | AccessControlOptions::USER_PRESENCE)
        }

        pub(super) fn make_with(flags: AccessControlOptions) -> Result<EnclaveApprover, String> {
            let access = SecAccessControl::create_with_protection(Some(ProtectionMode::AccessibleWhenUnlockedThisDeviceOnly), flags.bits()).map_err(|e| e.to_string())?;
            let mut options = GenerateKeyOptions::default();
            options.set_key_type(KeyType::ec_sec_prime_random()).set_size_in_bits(256).set_token(Token::SecureEnclave).set_access_control(access);
            let key = SecKey::new(&options).map_err(|e| e.to_string())?;
            // SAFETY: the dictionary's keys are strings and its values objects, as every attribute dictionary's.
            let attributes: CFDictionary<CFString, CFType> = unsafe { CFDictionary::wrap_under_get_rule(key.attributes().as_concrete_TypeRef()) };
            let handle = attributes.find(CFString::new(HANDLE)).and_then(|value| value.downcast::<CFData>()).ok_or("This device's keys can't be made.")?;
            EnclaveApprover::with(handle.to_vec())
        }

        /// The key whose handle was kept.
        pub fn with(handle: Vec<u8>) -> Result<EnclaveApprover, String> {
            let point = open(&handle, None).map_err(|e| e.to_string())?.public_key().and_then(|k| k.external_representation()).ok_or("This device's keys can't be made.")?;
            Ok(EnclaveApprover { handle, public: STANDARD.encode(point.bytes()) })
        }

        pub fn handle(&self) -> &[u8] {
            &self.handle
        }
    }

    /// The key itself, which says `reason` where it asks for the owner.
    fn open(handle: &[u8], reason: Option<&str>) -> Result<SecKey, CFError> {
        // SAFETY: the system's own constants; the context is an object, which a dictionary retains as it does its others;
        // a key or an error comes back, owned.
        unsafe {
            let constant = |name| CFString::wrap_under_get_rule(name);
            let mut attributes = vec![
                (constant(kSecAttrKeyType), constant(kSecAttrKeyTypeECSECPrimeRandom).as_CFType()),
                (constant(kSecAttrKeyClass), constant(kSecAttrKeyClassPrivate).as_CFType()),
                (constant(kSecAttrTokenID), constant(kSecAttrTokenIDSecureEnclave).as_CFType()),
                (CFString::new(HANDLE), CFData::from_buffer(handle).as_CFType()),
            ];
            if let Some(reason) = reason {
                let context = LAContext::new();
                context.setLocalizedReason(&NSString::from_str(reason));
                attributes.push((constant(kSecUseAuthenticationContext), CFType::wrap_under_get_rule(Retained::as_ptr(&context).cast())));
            }
            let attributes = CFDictionary::from_CFType_pairs(&attributes);
            let mut error = std::ptr::null_mut();
            let key = SecKeyCreateWithData(CFData::from_buffer(&[]).as_concrete_TypeRef(), attributes.as_concrete_TypeRef(), &mut error);
            if key.is_null() { Err(CFError::wrap_under_create_rule(error)) } else { Ok(SecKey::wrap_under_create_rule(key)) }
        }
    }

    impl Approver for EnclaveApprover {
        fn public_key(&self) -> String {
            self.public.clone()
        }

        fn sign(&self, bytes: &[u8], reason: &str) -> Result<Option<Vec<u8>>, String> {
            // The Secure Enclave asks for Touch ID or the password itself before it signs.
            let signed = open(&self.handle, Some(reason)).and_then(|key| key.create_signature(Algorithm::ECDSASignatureMessageX962SHA256, bytes));
            if signed.is_ok() {
                crate::auth::passed();
            }
            signed.map_or_else(|error| refused(&error), |signature| Ok(Some(signature)))
        }
    }
}

/// The approval key in the Android Keystore (`ApprovalKey.java`): made at pairing, usable only with the owner present.
#[cfg(target_os = "android")]
pub mod keystore {
    use std::sync::Mutex;
    use std::sync::mpsc;

    use nsh::jni::JNIEnv;
    use nsh::jni::errors::Result as JniResult;
    use nsh::jni::objects::{JByteArray, JClass, JObject, JString, JValue};

    use super::{Approver, GONE, STANDARD};
    use base64::Engine;

    const NO_LOCK: &str = "Set a screen lock on this phone first. It confirms that it is you.";
    type Signed = Result<Option<Vec<u8>>, String>;

    pub struct KeystoreApprover {
        public: String,
    }

    fn with_class<R>(f: impl FnOnce(&mut JNIEnv<'_>, &JObject<'_>, &JClass<'_>) -> JniResult<R>) -> Result<R, String> {
        crate::java::with_class("dev.divergent.ApprovalKey", f).map_err(|error| failed(&error.to_string()))
    }

    /// Why there is no key or signature, as the user reads it.
    fn failed(error: &str) -> String {
        match error {
            "no-lock" => NO_LOCK.into(),
            "gone" => GONE.into(),
            other => format!("This device couldn't sign: {other}"),
        }
    }

    fn text(env: &mut JNIEnv<'_>, value: JObject<'_>) -> JniResult<Option<String>> {
        if value.is_null() { Ok(None) } else { Ok(Some(env.get_string(&JString::from(value))?.into())) }
    }

    impl KeystoreApprover {
        /// A new key, in place of the one there was.
        pub fn make() -> Result<KeystoreApprover, String> {
            let error = with_class(|env, app, class| {
                let error = env.call_static_method(class, "make", "(Landroid/content/Context;)Ljava/lang/String;", &[JValue::Object(app)])?.l()?;
                text(env, error)
            })?;
            error.map_or_else(KeystoreApprover::load, |error| Err(failed(&error)))
        }

        /// The key made when this device joined its space.
        pub fn load() -> Result<KeystoreApprover, String> {
            let point = with_class(|env, _, class| {
                let point = env.call_static_method(class, "publicKey", "()[B", &[])?.l()?;
                if point.is_null() { Ok(None) } else { env.convert_byte_array(JByteArray::from(point)).map(Some) }
            })?;
            Ok(KeystoreApprover { public: STANDARD.encode(point.ok_or(GONE)?) })
        }

        /// Leaving the space deletes it.
        pub fn delete() {
            if let Err(error) = with_class(|env, _, class| env.call_static_method(class, "delete", "()V", &[]).map(drop)) {
                log::warn!("the approval key wasn't deleted: {error}");
            }
        }
    }

    impl Approver for KeystoreApprover {
        fn public_key(&self) -> String {
            self.public.clone()
        }

        fn sign(&self, bytes: &[u8], reason: &str) -> Signed {
            // Before Android 11 a key takes no screen lock for one use, but only one confirmed just before.
            let per_use = with_class(|env, _, class| env.call_static_method(class, "perUse", "()Z", &[])?.z())?;
            if !per_use && !crate::host::runtime().block_on(crate::auth::authenticate(reason.to_owned())) {
                return Ok(None);
            }
            let (sender, answer) = mpsc::channel::<Signed>();
            let sender = Mutex::new(sender);
            // Held until the answer is here.
            let _listener = with_class(|env, app, class| {
                let listener = nsh::proxy::implement(env, &["dev.divergent.ApprovalKey$Listener"], move |env, _, args| {
                    let signature = env.get_object_array_element(args, 0)?;
                    let error = env.get_object_array_element(args, 1)?;
                    let signed = if signature.is_null() { text(env, error)?.map_or(Ok(None), |error| Err(failed(&error))) } else { Ok(Some(env.convert_byte_array(JByteArray::from(signature))?)) };
                    let _ = sender.lock().unwrap_or_else(|e| e.into_inner()).send(signed);
                    Ok(None)
                })?;
                let bytes = env.byte_array_from_slice(bytes)?;
                let title = env.new_string("Divergent")?;
                let reason = env.new_string(reason)?;
                env.call_static_method(
                    class,
                    "sign",
                    "(Landroid/content/Context;[BLjava/lang/String;Ljava/lang/String;Ldev/divergent/ApprovalKey$Listener;)V",
                    &[JValue::Object(app), JValue::Object(&bytes), JValue::Object(&title), JValue::Object(&reason), JValue::Object(listener.as_obj())],
                )?;
                Ok(listener)
            })?;
            let signed = answer.recv().map_err(|_| failed("no answer"))?;
            if matches!(signed, Ok(Some(_))) {
                crate::auth::passed();
            }
            signed
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use p256::ecdsa::signature::Verifier;
    use security_framework::passwords_options::AccessControlOptions;

    use super::*;

    /// A key that asks for nobody, which nothing keeps: it signs from its handle alone, as after a restart of the app.
    #[test]
    fn a_key_in_the_secure_enclave_is_used_again_from_its_handle() {
        let Ok(made) = enclave::EnclaveApprover::make_with(AccessControlOptions::PRIVATE_KEY_USAGE) else {
            assert!(cfg!(not(target_arch = "aarch64")) || std::env::var_os("CI").is_some(), "this Mac has a Secure Enclave");
            return;
        };
        let again = enclave::EnclaveApprover::with(made.handle().to_vec()).unwrap();
        assert_eq!(again.public_key(), made.public_key());
        let signature = again.sign(b"allow", "").unwrap().unwrap();
        let public = p256::ecdsa::VerifyingKey::from_sec1_bytes(&STANDARD.decode(made.public_key()).unwrap()).unwrap();
        public.verify(b"allow", &p256::ecdsa::Signature::from_der(&signature).unwrap()).unwrap();
        // What isn't a handle, or was one of another Mac, is no key.
        assert!(enclave::EnclaveApprover::with(b"not a handle".to_vec()).is_err());
    }

    /// Asks whoever is at this Mac for Touch ID or the password: `cargo test --lib the_owner_is_asked -- --ignored`.
    #[test]
    #[ignore = "needs a person"]
    fn the_owner_is_asked_before_a_key_in_the_secure_enclave_signs() {
        let made = enclave::EnclaveApprover::make().unwrap();
        let signature = made.sign(b"allow", "test its approval key").unwrap().expect("the owner authenticated");
        let public = p256::ecdsa::VerifyingKey::from_sec1_bytes(&STANDARD.decode(made.public_key()).unwrap()).unwrap();
        public.verify(b"allow", &p256::ecdsa::Signature::from_der(&signature).unwrap()).unwrap();
    }
}
