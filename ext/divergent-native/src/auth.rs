//! Device authentication for Allow and for admin changes in Settings: Face ID,
//! Touch ID, the passcode or the Mac account password (LocalAuthentication's
//! device-owner policy); on Android the screen lock: a fingerprint, a face, the
//! PIN, pattern or password.

/// Resolves `true` once the device owner authenticated, `false` when they
/// cancelled or failed.
pub async fn authenticate(reason: String) -> bool {
    #[cfg(debug_assertions)]
    if std::env::var_os("DIVERGENT_DEV_SKIP_AUTH").is_some() {
        log::warn!("device authentication skipped (DIVERGENT_DEV_SKIP_AUTH, debug build)");
        return true;
    }
    let ok = imp::authenticate(reason).await;
    if ok {
        passed();
    }
    ok
}

/// The owner authenticated just now, also where the approval key had it asked for ([`authenticate_recent`]).
pub fn passed() {
    *LAST.lock().unwrap() = Some(std::time::Instant::now());
}

static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);

/// Like [`authenticate`], but passes at once when the owner authenticated within `within`: one Save in Settings
/// that both changes the assistant and stores a secret asks once.
pub async fn authenticate_recent(reason: String, within: std::time::Duration) -> bool {
    if LAST.lock().unwrap().is_some_and(|at| at.elapsed() <= within) {
        return true;
    }
    authenticate(reason).await
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod imp {
    use block2::RcBlock;
    use objc2::runtime::Bool;
    use objc2_foundation::{NSError, NSString};
    use objc2_local_authentication::{LAContext, LAPolicy};

    pub async fn authenticate(reason: String) -> bool {
        let (sender, receiver) = tokio::sync::oneshot::channel::<Result<bool, isize>>();
        let sender = std::sync::Mutex::new(Some(sender));
        // SAFETY: LAContext is created and used per request; the reply block
        // may run on any queue and only sends the result.
        unsafe {
            let context = LAContext::new();
            let policy = LAPolicy::DeviceOwnerAuthentication;
            let reply = RcBlock::new(move |success: Bool, error: *mut NSError| {
                let code = if error.is_null() { 0 } else { (*error).code() };
                if let Some(sender) = sender.lock().unwrap().take() {
                    let _ = sender.send(if success.as_bool() { Ok(true) } else { Err(code) });
                }
            });
            context.evaluatePolicy_localizedReason_reply(policy, &NSString::from_str(&reason), &reply);
        }
        match receiver.await {
            Ok(Ok(ok)) => ok,
            // LAErrorPasscodeNotSet: the Simulator has no passcode to ask for.
            Ok(Err(-5)) if cfg!(all(target_os = "ios", target_abi = "sim")) => {
                log::warn!("the Simulator has no passcode; allowing (simulator build)");
                true
            }
            Ok(Err(code)) => {
                log::info!("device authentication declined ({code})");
                false
            }
            Err(_) => false,
        }
    }
}

/// The system's own confirmation screen (`KeyguardManager.createConfirmDeviceCredentialIntent`), which offers the
/// fingerprint or face where one is set up and the screen lock otherwise. Without a screen lock there is nothing to
/// confirm with, so it declines.
#[cfg(target_os = "android")]
mod imp {
    use std::pin::Pin;

    use nsh::activity::{self, ActivityError, ActivityResult};
    use nsh::jni::objects::{JObject, JValue};

    type Answer = Pin<Box<dyn Future<Output = Result<ActivityResult, ActivityError>> + Send>>;

    pub async fn authenticate(reason: String) -> bool {
        let started = nsh::with_env(|env| {
            // SAFETY: the application context NSH keeps for the life of the process.
            let app = unsafe { JObject::from_raw(ndk_context::android_context().context().cast()) };
            let name = env.new_string("keyguard")?;
            let keyguard = env
                .call_method(&app, "getSystemService", "(Ljava/lang/String;)Ljava/lang/Object;", &[JValue::Object(&name)])?
                .l()?;
            let title = env.new_string("Divergent")?;
            let reason = env.new_string(&reason)?;
            let intent = env
                .call_method(
                    &keyguard,
                    "createConfirmDeviceCredentialIntent",
                    "(Ljava/lang/CharSequence;Ljava/lang/CharSequence;)Landroid/content/Intent;",
                    &[JValue::Object(&title), JValue::Object(&reason)],
                )?
                .l()?;
            if intent.is_null() {
                return Ok(None);
            }
            let answer: Answer = Box::pin(activity::start_for_result(env, &intent));
            Ok(Some(answer))
        });
        match started {
            Ok(Some(answer)) => match answer.await {
                Ok(result) => result.code == activity::RESULT_OK,
                Err(error) => {
                    log::warn!("device authentication failed: {error}");
                    false
                }
            },
            Ok(None) => {
                log::warn!("device authentication declined: this device has no screen lock");
                false
            }
            Err(error) => {
                log::warn!("device authentication failed: {error}");
                false
            }
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "android")))]
mod imp {
    pub async fn authenticate(_reason: String) -> bool {
        false
    }
}
