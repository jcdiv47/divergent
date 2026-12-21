//! Device authentication for Allow and for admin changes in Settings: Face ID,
//! Touch ID, the passcode or the Mac account password (LocalAuthentication's
//! device-owner policy).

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
        *LAST.lock().unwrap() = Some(std::time::Instant::now());
    }
    ok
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

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
mod imp {
    pub async fn authenticate(_reason: String) -> bool {
        false
    }
}
