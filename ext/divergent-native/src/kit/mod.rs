//! Setup kits: a sealed, prefilled setup sent as a link or QR code (docs/architecture/setup-kits.md).

pub mod format;
pub mod seal;
pub mod custody;

/// The kit being made and the kit being applied on this device.
pub fn custody() -> std::sync::MutexGuard<'static, custody::Custody> {
    static CUSTODY: std::sync::OnceLock<std::sync::Mutex<custody::Custody>> = std::sync::OnceLock::new();
    CUSTODY.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}
