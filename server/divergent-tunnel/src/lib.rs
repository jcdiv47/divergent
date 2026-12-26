//! The tunnel (docs/architecture/devices.md "The tunnel") for the server. A server and its apps must embed builds of
//! tailcat known to work together, so there is one pin and one wrapper, both the app's: `build.rs` builds the module in
//! `ext/divergent-native/tailcat`, and this is the wrapper's source file itself.

#[path = "../../../ext/divergent-native/src/tunnel/tailcat.rs"]
mod tailcat;

pub use tailcat::*;
