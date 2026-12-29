//! Builds libtailcat, tailcat's C API (Go), as a static library for the server's own system and links it. The commit and
//! its hashes are the app's (`ext/divergent-native/tailcat`), and so are the build tags, tailcat's `build-tags.txt`.
//!
//! `DIVERGENT_TAILCAT_ARCHIVE` names a folder with a prebuilt `libtailcat.a` instead, for a machine without Go.

use std::path::{Path, PathBuf};
use std::process::Command;

const TAILCAT: &str = "github.com/tailscale/tailcat";

fn main() {
    let module = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ext/divergent-native/tailcat");
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed={}", module.join("go.mod").display());
    println!("cargo::rerun-if-changed={}", module.join("go.sum").display());
    println!("cargo::rerun-if-env-changed=DIVERGENT_TAILCAT_ARCHIVE");
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let folder = match std::env::var_os("DIVERGENT_TAILCAT_ARCHIVE") {
        Some(folder) => PathBuf::from(folder),
        None => build(&module, &os),
    };
    println!("cargo::rustc-link-search=native={}", folder.display());
    println!("cargo::rustc-link-lib=static=tailcat");
    if os == "macos" {
        println!("cargo::rustc-link-lib=framework=CoreFoundation");
        println!("cargo::rustc-link-lib=framework=Security");
    }
    println!("cargo::rustc-link-lib=resolv");
}

fn build(module: &Path, os: &str) -> PathBuf {
    let goos = match os {
        "linux" => "linux",
        "macos" => "darwin",
        other => panic!("the server's tunnel isn't built for {other}"),
    };
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let goarch = match arch.as_str() {
        "aarch64" => "arm64",
        "x86_64" => "amd64",
        other => panic!("the server's tunnel isn't built for {other}"),
    };
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    // `go list` names no folder for a module this machine hasn't downloaded yet.
    go(module, &["mod", "download", TAILCAT]);
    let source = go(module, &["list", "-m", "-f", "{{.Dir}}", TAILCAT]);
    let tags = std::fs::read_to_string(Path::new(source.trim()).join("build-tags.txt")).expect("tailcat's build-tags.txt");
    let mut command = Command::new("go");
    command.env("CGO_ENABLED", "1").env("GOOS", goos).env("GOARCH", goarch);
    if os == "macos" {
        command.env("CGO_CFLAGS", "-mmacosx-version-min=14.0").env("CGO_LDFLAGS", "-mmacosx-version-min=14.0");
    }
    let archive = out.join("libtailcat.a");
    let program = format!("{TAILCAT}/cmd/libtailcat");
    run(command.current_dir(module).args(["build", "-trimpath", "-buildmode=c-archive", "-tags", tags.trim(), "-o"]).arg(archive).arg(program));
    out
}

fn go(module: &Path, arguments: &[&str]) -> String {
    run(Command::new("go").current_dir(module).args(arguments))
}

fn run(command: &mut Command) -> String {
    let done = command.output().expect("the Go toolchain (`go`) builds the tunnel; install it, or build divergent-server with --no-default-features");
    assert!(done.status.success(), "{command:?} failed: {}", String::from_utf8_lossy(&done.stderr));
    String::from_utf8_lossy(&done.stdout).into_owned()
}
