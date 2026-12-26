//! The tunnel between a device and its space: tailcat (docs/architecture/devices.md "The tunnel"). Built only where
//! `build.rs` linked libtailcat (the `tailcat` cfg).

#[cfg(tailcat)]
pub mod tailcat;
