//! Compiles the agent's bundle (`assets/agent.js`) to QuickJS bytecode, which `src/host/bundle.rs` embeds
//! (docs/architecture/platforms.md "QuickJS on every device").
//!
//! Builds libtailcat, tailcat's C API (Go), as a static library for the target and links it into divergent-native
//! (docs/ARCHITECTURE.md decision 19). The commit is pinned by `tailcat/go.mod` and its hashes by `tailcat/go.sum`;
//! the build tags are tailcat's own `build-tags.txt`. Needs the Go toolchain `tailcat/go.mod` names (Go fetches it).
//!
//! With the `tunnel` feature off, or on a target tailcat isn't built for here yet, nothing is linked and the
//! `tailcat` cfg stays unset, so the hub runs without a tunnel.

use std::path::{Path, PathBuf};
use std::process::Command;

mod bytecode;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    compile_agent();
    println!("cargo::rerun-if-changed=tailcat/go.mod");
    println!("cargo::rerun-if-changed=tailcat/go.sum");
    println!("cargo::rerun-if-env-changed=DIVERGENT_TAILCAT_ARCHIVE");
    println!("cargo::rustc-check-cfg=cfg(tailcat)");
    if std::env::var_os("CARGO_FEATURE_TUNNEL").is_none() {
        return;
    }
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let abi = std::env::var("CARGO_CFG_TARGET_ABI").unwrap_or_default();
    let goarch = match arch.as_str() {
        "aarch64" => "arm64",
        "x86_64" => "amd64",
        other => return skip(&format!("no tailcat build for {other}")),
    };
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    // A prebuilt archive for this target (CI caches, or a machine without Go): its folder holds libtailcat.a.
    let archive_dir = match std::env::var_os("DIVERGENT_TAILCAT_ARCHIVE") {
        Some(dir) => PathBuf::from(dir),
        None => {
            let (goos, cc, cflags) = match (os.as_str(), abi.as_str()) {
                ("macos", _) => ("darwin", "clang".to_owned(), "-mmacosx-version-min=14.0".to_owned()),
                ("ios", "sim") => ("ios", xcrun("iphonesimulator", "clang"), format!("-isysroot {} -mios-simulator-version-min=17.0", xcrun_sdk("iphonesimulator"))),
                ("ios", _) => ("ios", xcrun("iphoneos", "clang"), format!("-isysroot {} -miphoneos-version-min=17.0", xcrun_sdk("iphoneos"))),
                (other, _) => return skip(&format!("tailcat isn't built for {other} yet")),
            };
            build(&out, goos, goarch, &cc, &cflags);
            out.clone()
        }
    };
    println!("cargo::rustc-link-search=native={}", archive_dir.display());
    println!("cargo::rustc-link-lib=static=tailcat");
    // What the Go runtime and its crypto/x509 and DNS use on Apple platforms.
    println!("cargo::rustc-link-lib=framework=CoreFoundation");
    println!("cargo::rustc-link-lib=framework=Security");
    println!("cargo::rustc-link-lib=resolv");
    println!("cargo::rustc-cfg=tailcat");
}

/// Writes `agent.bytecode` with the QuickJS the app links, built once more for the build host.
fn compile_agent() {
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

fn skip(reason: &str) {
    println!("cargo::warning=building without the tunnel: {reason}");
}

fn xcrun(sdk: &str, tool: &str) -> String {
    let out = Command::new("xcrun").args(["--sdk", sdk, "-f", tool]).output().expect("xcrun");
    String::from_utf8(out.stdout).expect("utf-8").trim().to_owned()
}

fn xcrun_sdk(sdk: &str) -> String {
    let out = Command::new("xcrun").args(["--sdk", sdk, "--show-sdk-path"]).output().expect("xcrun");
    String::from_utf8(out.stdout).expect("utf-8").trim().to_owned()
}

fn build(out: &Path, goos: &str, goarch: &str, cc: &str, cflags: &str) {
    let module = Path::new(env!("CARGO_MANIFEST_DIR")).join("tailcat");
    // `go list` names no folder for a module this machine hasn't downloaded yet.
    let download = Command::new("go")
        .current_dir(&module)
        .args(["mod", "download", "github.com/tailscale/tailcat"])
        .status()
        .expect("the Go toolchain (`go`) builds the tunnel; install it, or build with --no-default-features");
    assert!(download.success(), "downloading tailcat failed");
    let dir = Command::new("go")
        .current_dir(&module)
        .args(["list", "-m", "-f", "{{.Dir}}", "github.com/tailscale/tailcat"])
        .output()
        .expect("go list");
    assert!(dir.status.success(), "go list failed: {}", String::from_utf8_lossy(&dir.stderr));
    let tags = std::fs::read_to_string(Path::new(String::from_utf8_lossy(&dir.stdout).trim()).join("build-tags.txt")).expect("tailcat's build-tags.txt");
    let status = Command::new("go")
        .current_dir(&module)
        .env("CGO_ENABLED", "1")
        .env("GOOS", goos)
        .env("GOARCH", goarch)
        .env("CC", cc)
        .env("CGO_CFLAGS", cflags)
        .env("CGO_LDFLAGS", cflags)
        .args(["build", "-trimpath", "-buildmode=c-archive", "-tags", tags.trim(), "-o"])
        .arg(out.join("libtailcat.a"))
        .arg("github.com/tailscale/tailcat/cmd/libtailcat")
        .status()
        .expect("go build");
    assert!(status.success(), "building libtailcat failed");
}
