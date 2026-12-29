//! Compiles the agent's bundle (`assets/agent.js`) to QuickJS bytecode, which `src/bundle.rs` embeds
//! (docs/architecture/platforms.md "QuickJS").

use std::path::PathBuf;

mod bytecode;

/// Writes `agent.bytecode` with the QuickJS the host links, built once more for the build host.
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=bytecode.rs");
    println!("cargo::rerun-if-changed=Cargo.toml");
    println!("cargo::rerun-if-changed=assets/agent.js");
    // Bytecode is only good for the exact engine that wrote it. Cargo would take two versions side by side.
    let manifest = std::fs::read_to_string("Cargo.toml").expect("Cargo.toml");
    let engines: Vec<&str> = manifest.lines().filter(|line| line.starts_with("rquickjs = ")).collect();
    assert!(
        engines.len() == 2 && engines[0] == engines[1] && engines[0].contains("version = \"="),
        "Cargo.toml must name one exact QuickJS, the same in [dependencies] and [build-dependencies]: {engines:?}"
    );
    // QuickJS writes numbers in the byte order of the machine it runs on.
    let endian = std::env::var("CARGO_CFG_TARGET_ENDIAN").expect("CARGO_CFG_TARGET_ENDIAN");
    let host = if cfg!(target_endian = "little") { "little" } else { "big" };
    assert!(endian == host, "the agent's bytecode can't be compiled on a {host}-endian machine for a {endian}-endian one");
    let source = std::fs::read_to_string("assets/agent.js").expect("assets/agent.js, which `bun core/build.ts` makes");
    let compiled = bytecode::compile(&source).unwrap_or_else(|error| panic!("assets/agent.js doesn't compile: {error}"));
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    std::fs::write(out.join("agent.bytecode"), compiled).expect("writing the agent's bytecode");
}
