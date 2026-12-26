//! Where this device keeps its keys: the Keychain; on Android the app's private storage, each encrypted by a key the
//! Keystore holds. What a key may be used for is the host's ([`divergent_host::secrets`]), which reads and writes them
//! through [`install`]'s store.

pub use divergent_host::secrets::*;

/// The Keychain service name every key is stored under; the account is the
/// key's service (`openai`, `deepseek`, …).
#[cfg(any(target_os = "macos", target_os = "ios"))]
const KEYCHAIN_SERVICE: &str = "dev.divergent.app.keys";

/// Gives the host this device's store. Everything that reads or writes a key needs it, so it is the first thing the
/// module does.
pub fn install() {
    use_store(DeviceStore);
}

struct DeviceStore;

impl KeyStore for DeviceStore {
    fn read(&self, name: &str) -> Result<Option<String>, Unreadable> {
        store::read(name)
    }

    fn set(&self, name: &str, value: &str) -> Result<(), String> {
        store::set(name, value)
    }

    fn delete(&self, name: &str) -> Result<(), String> {
        store::delete(name)
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod store {
    use super::KEYCHAIN_SERVICE;
    use security_framework::passwords;

    /// `errSecItemNotFound`.
    const NOT_FOUND: i32 = -25300;

    pub fn read(service: &str) -> Result<Option<String>, super::Unreadable> {
        if super::fallback::enabled() {
            let kept = super::fallback::read(service);
            if !cfg!(target_os = "ios") || matches!(kept, Ok(Some(_))) {
                return kept;
            }
        }
        match passwords::get_generic_password(KEYCHAIN_SERVICE, service) {
            Ok(bytes) => Ok(String::from_utf8(bytes).ok()),
            Err(error) if error.code() == NOT_FOUND => Ok(None),
            Err(_) => Err(super::Unreadable),
        }
    }

    pub fn set(service: &str, value: &str) -> Result<(), String> {
        if super::fallback::enabled() && !cfg!(target_os = "ios") {
            return super::fallback::set(service, value);
        }
        match passwords::set_generic_password(KEYCHAIN_SERVICE, service, value.as_bytes()) {
            Ok(()) => {
                #[cfg(target_os = "ios")]
                keep_readable();
                Ok(())
            }
            Err(error) if super::fallback::enabled() => {
                log::warn!("Keychain unavailable ({error}); using the simulator's key file");
                super::fallback::set(service, value)
            }
            Err(error) => Err(format!("The Keychain refused the key: {error}")),
        }
    }

    pub fn delete(service: &str) -> Result<(), String> {
        let _ = super::fallback::delete(service);
        if super::fallback::enabled() && !cfg!(target_os = "ios") {
            return Ok(());
        }
        match passwords::delete_generic_password(KEYCHAIN_SERVICE, service) {
            Ok(()) => Ok(()),
            Err(error) if error.code() == NOT_FOUND => Ok(()),
            Err(error) => Err(format!("The Keychain refused to remove the key: {error}")),
        }
    }

    /// Lets every key be read while the iPhone or iPad is locked, once it was unlocked after a restart, those an earlier
    /// version stored too: routines call models on their own, and most background refreshes find the device locked.
    #[cfg(target_os = "ios")]
    pub fn keep_readable() {
        use objc2::runtime::AnyObject;
        use objc2_foundation::{NSDictionary, NSString};

        #[link(name = "Security", kind = "framework")]
        unsafe extern "C" {
            static kSecClass: &'static NSString;
            static kSecClassGenericPassword: &'static NSString;
            static kSecAttrService: &'static NSString;
            static kSecAttrAccessible: &'static NSString;
            static kSecAttrAccessibleAfterFirstUnlock: &'static NSString;
            fn SecItemUpdate(query: &NSDictionary<NSString, AnyObject>, attributes: &NSDictionary<NSString, AnyObject>) -> i32;
        }
        let service = NSString::from_str(KEYCHAIN_SERVICE);
        // SAFETY: constants of the Security framework, and its call with dictionaries of the values it documents.
        let status = unsafe {
            let query = NSDictionary::from_slices(&[kSecClass, kSecAttrService], &[kSecClassGenericPassword.as_ref(), service.as_ref()]);
            let change = NSDictionary::from_slices(&[kSecAttrAccessible], &[kSecAttrAccessibleAfterFirstUnlock.as_ref()]);
            SecItemUpdate(&query, &change)
        };
        // Not found: there is no key yet.
        if status != 0 && status != NOT_FOUND {
            log::warn!("Keychain: the keys can't be read while the device is locked ({status})");
        }
    }
}

/// Lets the keys stored be read while the device is locked (`store::keep_readable`).
#[cfg(target_os = "ios")]
pub fn keep_readable() {
    store::keep_readable();
}

/// The keys of this device's place in a space (docs/architecture/devices.md). They are no service's and have a Keychain
/// service of their own: unlike the other keys they can't be read while the device is locked, and stay on this device
/// when its backup goes to another, since two devices with the same keys would be one to the space.
pub mod space {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    mod place {
        use security_framework::passwords;

        const SERVICE: &str = "dev.divergent.app.space";
        const NOT_FOUND: i32 = -25300;

        pub fn read(name: &str) -> Result<Option<String>, super::super::Unreadable> {
            match passwords::get_generic_password(SERVICE, name) {
                Ok(bytes) => Ok(String::from_utf8(bytes).ok()),
                Err(error) if error.code() == NOT_FOUND => Ok(None),
                Err(_) => Err(super::super::Unreadable),
            }
        }

        pub fn set(name: &str, value: &str) -> Result<(), String> {
            #[cfg(target_os = "ios")]
            if matches!(read(name), Ok(None)) {
                use security_framework::access_control::{ProtectionMode, SecAccessControl};
                let access = SecAccessControl::create_with_protection(Some(ProtectionMode::AccessibleWhenUnlockedThisDeviceOnly), 0).map_err(|e| e.to_string())?;
                let mut options = passwords::PasswordOptions::new_generic_password(SERVICE, name);
                options.set_access_control(access);
                return passwords::set_generic_password_options(value.as_bytes(), options).map_err(|error| format!("The Keychain refused the key: {error}"));
            }
            // What is there keeps the protection it was made with.
            passwords::set_generic_password(SERVICE, name, value.as_bytes()).map_err(|error| format!("The Keychain refused the key: {error}"))
        }

        pub fn delete(name: &str) -> Result<(), String> {
            match passwords::delete_generic_password(SERVICE, name) {
                Err(error) if error.code() != NOT_FOUND => Err(format!("The Keychain refused to remove the key: {error}")),
                _ => Ok(()),
            }
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    use super::store as place;
    use super::fallback;

    /// Development builds that keep keys in a file keep these there too.
    pub fn read(name: &str) -> Result<Option<String>, super::Unreadable> {
        if fallback::enabled() { fallback::read(name) } else { place::read(name) }
    }

    pub fn set(name: &str, value: &str) -> Result<(), String> {
        if fallback::enabled() { fallback::set(name, value) } else { place::set(name, value) }
    }

    pub fn delete(name: &str) -> Result<(), String> {
        if fallback::enabled() { fallback::delete(name) } else { place::delete(name) }
    }
}

/// Each key is a file in the app's private storage, encrypted (AES-256-GCM) by a key the Android Keystore made and
/// never gives out: in the device's secure hardware where it has some. The file's name is authenticated with it, so
/// one service's key can't stand in for another's. The key needs no unlock, since routines call models on their own.
#[cfg(target_os = "android")]
mod store {
    use std::path::PathBuf;

    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use nsh::jni::JNIEnv;
    use nsh::jni::errors::Result as JniResult;
    use nsh::jni::objects::{JByteArray, JObject, JValue};

    const ALIAS: &str = "dev.divergent.app.keys";
    const ENCRYPT: i32 = 1;
    const DECRYPT: i32 = 2;
    /// `KeyProperties.PURPOSE_ENCRYPT | PURPOSE_DECRYPT`.
    const PURPOSES: i32 = 3;

    fn path(service: &str) -> Option<PathBuf> {
        let safe = !service.is_empty() && service.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
        if safe { Some(super::fallback::dir()?.join("keys").join(service)) } else { None }
    }

    fn strings<'a>(env: &mut JNIEnv<'a>, value: &str) -> JniResult<JObject<'a>> {
        let array = env.new_object_array(1, "java/lang/String", JObject::null())?;
        let value = env.new_string(value)?;
        env.set_object_array_element(&array, 0, value)?;
        Ok(array.into())
    }

    /// The Keystore's key for this app, made the first time.
    fn master<'a>(env: &mut JNIEnv<'a>) -> JniResult<JObject<'a>> {
        // Two threads must not each make one: the later would replace the key the earlier encrypted with.
        static MAKING: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = MAKING.lock().unwrap_or_else(|e| e.into_inner());
        let provider = env.new_string("AndroidKeyStore")?;
        let alias = env.new_string(ALIAS)?;
        let store = env
            .call_static_method("java/security/KeyStore", "getInstance", "(Ljava/lang/String;)Ljava/security/KeyStore;", &[JValue::Object(&provider)])?
            .l()?;
        let none = JObject::null();
        env.call_method(&store, "load", "(Ljava/security/KeyStore$LoadStoreParameter;)V", &[JValue::Object(&none)])?;
        let key = env
            .call_method(&store, "getKey", "(Ljava/lang/String;[C)Ljava/security/Key;", &[JValue::Object(&alias), JValue::Object(&none)])?
            .l()?;
        if !key.is_null() {
            return Ok(key);
        }
        let builder = env.new_object(
            "android/security/keystore/KeyGenParameterSpec$Builder",
            "(Ljava/lang/String;I)V",
            &[JValue::Object(&alias), JValue::Int(PURPOSES)],
        )?;
        const BUILDER: &str = "Landroid/security/keystore/KeyGenParameterSpec$Builder;";
        let modes = strings(env, "GCM")?;
        env.call_method(&builder, "setBlockModes", format!("([Ljava/lang/String;){BUILDER}"), &[JValue::Object(&modes)])?;
        let paddings = strings(env, "NoPadding")?;
        env.call_method(&builder, "setEncryptionPaddings", format!("([Ljava/lang/String;){BUILDER}"), &[JValue::Object(&paddings)])?;
        env.call_method(&builder, "setKeySize", format!("(I){BUILDER}"), &[JValue::Int(256)])?;
        let spec = env.call_method(&builder, "build", "()Landroid/security/keystore/KeyGenParameterSpec;", &[])?.l()?;
        let aes = env.new_string("AES")?;
        let generator = env
            .call_static_method(
                "javax/crypto/KeyGenerator",
                "getInstance",
                "(Ljava/lang/String;Ljava/lang/String;)Ljavax/crypto/KeyGenerator;",
                &[JValue::Object(&aes), JValue::Object(&provider)],
            )?
            .l()?;
        env.call_method(&generator, "init", "(Ljava/security/spec/AlgorithmParameterSpec;)V", &[JValue::Object(&spec)])?;
        env.call_method(&generator, "generateKey", "()Ljavax/crypto/SecretKey;", &[])?.l()
    }

    fn cipher<'a>(env: &mut JNIEnv<'a>) -> JniResult<JObject<'a>> {
        let name = env.new_string("AES/GCM/NoPadding")?;
        env.call_static_method("javax/crypto/Cipher", "getInstance", "(Ljava/lang/String;)Ljavax/crypto/Cipher;", &[JValue::Object(&name)])?.l()
    }

    /// Runs the initialized `cipher` over `data`, with `service` authenticated beside it.
    fn finish(env: &mut JNIEnv<'_>, cipher: &JObject<'_>, service: &str, data: &[u8]) -> JniResult<Vec<u8>> {
        let bound = env.byte_array_from_slice(service.as_bytes())?;
        env.call_method(cipher, "updateAAD", "([B)V", &[JValue::Object(&bound)])?;
        let data = env.byte_array_from_slice(data)?;
        let out = JByteArray::from(env.call_method(cipher, "doFinal", "([B)[B", &[JValue::Object(&data)])?.l()?);
        env.convert_byte_array(&out)
    }

    /// The nonce the Keystore chose, and the sealed value.
    fn seal(service: &str, value: &str) -> JniResult<(Vec<u8>, Vec<u8>)> {
        nsh::with_env(|env| {
            let key = master(env)?;
            let cipher = cipher(env)?;
            env.call_method(&cipher, "init", "(ILjava/security/Key;)V", &[JValue::Int(ENCRYPT), JValue::Object(&key)])?;
            let nonce = JByteArray::from(env.call_method(&cipher, "getIV", "()[B", &[])?.l()?);
            let nonce = env.convert_byte_array(&nonce)?;
            Ok((nonce, finish(env, &cipher, service, value.as_bytes())?))
        })
    }

    fn open(service: &str, nonce: &[u8], sealed: &[u8]) -> JniResult<Vec<u8>> {
        nsh::with_env(|env| {
            let key = master(env)?;
            let cipher = cipher(env)?;
            let nonce = env.byte_array_from_slice(nonce)?;
            let spec = env.new_object("javax/crypto/spec/GCMParameterSpec", "(I[B)V", &[JValue::Int(128), JValue::Object(&nonce)])?;
            env.call_method(
                &cipher,
                "init",
                "(ILjava/security/Key;Ljava/security/spec/AlgorithmParameterSpec;)V",
                &[JValue::Int(DECRYPT), JValue::Object(&key), JValue::Object(&spec)],
            )?;
            finish(env, &cipher, service, sealed)
        })
    }

    pub fn read(service: &str) -> Result<Option<String>, super::Unreadable> {
        let text = match std::fs::read_to_string(path(service).ok_or(super::Unreadable)?) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(_) => return Err(super::Unreadable),
        };
        let parts = text.trim().split_once('.').and_then(|(nonce, sealed)| Some((STANDARD.decode(nonce).ok()?, STANDARD.decode(sealed).ok()?)));
        // A damaged file holds no key.
        let Some((nonce, sealed)) = parts else { return Ok(None) };
        match open(service, &nonce, &sealed) {
            Ok(value) => Ok(String::from_utf8(value).ok()),
            Err(error) => {
                log::warn!("the Keystore couldn't open the {service} key: {error}");
                Err(super::Unreadable)
            }
        }
    }

    pub fn set(service: &str, value: &str) -> Result<(), String> {
        let path = path(service).ok_or("No key storage")?;
        let refused = |error: String| format!("The Keystore refused the key: {error}");
        let (nonce, sealed) = seal(service, value).map_err(|e| refused(e.to_string()))?;
        let folder = path.parent().ok_or("No key storage")?;
        std::fs::create_dir_all(folder).map_err(|e| refused(e.to_string()))?;
        // Whole or not at all: a crash halfway leaves the key that was there.
        let partial = path.with_extension("new");
        std::fs::write(&partial, format!("{}.{}", STANDARD.encode(nonce), STANDARD.encode(sealed))).map_err(|e| refused(e.to_string()))?;
        std::fs::rename(&partial, &path).map_err(|e| refused(e.to_string()))
    }

    pub fn delete(service: &str) -> Result<(), String> {
        match path(service).map(std::fs::remove_file) {
            Some(Err(error)) if error.kind() != std::io::ErrorKind::NotFound => Err(format!("The key couldn't be removed: {error}")),
            _ => Ok(()),
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "android")))]
mod store {
    pub fn read(service: &str) -> Result<Option<String>, super::Unreadable> {
        super::fallback::read(service)
    }
    pub fn set(service: &str, value: &str) -> Result<(), String> {
        super::fallback::set(service, value)
    }
    pub fn delete(service: &str) -> Result<(), String> {
        super::fallback::delete(service)
    }
}

/// A key file for the iOS Simulator only, whose ad hoc builds have no
/// Keychain entitlement. Device and Mac builds never use it, and Android keeps
/// its encrypted keys in the same folder's `keys`.
#[cfg_attr(target_os = "android", allow(dead_code))]
mod fallback {
    use std::path::PathBuf;
    use std::sync::OnceLock;

    use super::{FileStore, KeyStore, Unreadable};

    static DIR: OnceLock<PathBuf> = OnceLock::new();

    pub fn set_dir(dir: PathBuf) {
        let _ = DIR.set(dir);
    }

    pub fn dir() -> Option<&'static PathBuf> {
        DIR.get()
    }

    /// The iOS Simulator; platforms the app isn't made for; and a debug build run with
    /// `DIVERGENT_DEV_KEYFILE=1` (unattended development runs, where a Keychain
    /// prompt for a rebuilt binary would block). Packaged builds never use it.
    pub fn enabled() -> bool {
        cfg!(all(target_os = "ios", target_abi = "sim"))
            || cfg!(not(any(target_os = "macos", target_os = "ios")))
            || (cfg!(debug_assertions) && std::env::var_os("DIVERGENT_DEV_KEYFILE").is_some())
    }

    fn files() -> Option<FileStore> {
        enabled().then(|| Some(FileStore::new(dir()?.join("sim-keys")))).flatten()
    }

    pub fn read(service: &str) -> Result<Option<String>, Unreadable> {
        files().ok_or(Unreadable)?.read(service)
    }

    pub fn set(service: &str, value: &str) -> Result<(), String> {
        files().ok_or("No key storage")?.set(service, value)
    }

    pub fn delete(service: &str) -> Result<(), String> {
        files().map_or(Ok(()), |files| files.delete(service))
    }
}

/// Where the key file, and Android's encrypted keys, are.
pub fn set_fallback_dir(dir: std::path::PathBuf) {
    fallback::set_dir(dir);
}

/// Debug builds only: others have no key file, and would write to the Keychain.
#[cfg(all(test, debug_assertions))]
mod tests {
    use super::*;

    #[test]
    fn the_host_keeps_keys_in_this_devices_store() {
        let dir = std::env::temp_dir().join(format!("divergent-app-secrets-{}", std::process::id()));
        // SAFETY: no other test reads this variable, and each that keeps a key would want it.
        unsafe { std::env::set_var("DIVERGENT_DEV_KEYFILE", "1") };
        set_fallback_dir(dir.clone());
        install();
        set("brave", "k").unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("sim-keys/brave")).unwrap(), "k");
        assert!(has("brave") && has_recent("brave"));
        delete("brave").unwrap();
        assert!(!has("brave") && !dir.join("sim-keys/brave").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
