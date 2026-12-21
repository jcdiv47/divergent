//! The tunnel between a hub and its paired devices: tailcat (docs/architecture/devices.md "The tunnel"). Built only
//! where `build.rs` linked libtailcat (the `tailcat` cfg).

#[cfg(tailcat)]
pub mod tailcat;
#[cfg(tailcat)]
pub mod hub;
#[cfg(tailcat)]
pub mod pairing;
#[cfg(all(tailcat, target_os = "macos"))]
pub mod service;
#[cfg(tailcat)]
pub mod device;
#[cfg(tailcat)]
pub mod link;
