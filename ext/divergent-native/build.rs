//! Builds libtailcat, tailcat's C API (Go), as a static library for the target and links it into divergent-native
//! (docs/ARCHITECTURE.md decision 19). Go builds no static library for Android, so there it is a shared one, which NSH
//! packages from `android/tailcat.aar`, made here too. The commit is pinned by `tailcat/go.mod` and its hashes by `tailcat/go.sum`;
//! the build tags are tailcat's own `build-tags.txt`. Needs the Go toolchain `tailcat/go.mod` names (Go fetches it).
//!
//! With the `tunnel` feature off, or on a target tailcat isn't built for here yet, nothing is linked and the
//! `tailcat` cfg stays unset, so the hub runs without a tunnel.

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    swift();
    println!("cargo::rerun-if-changed=build.rs");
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
    if os == "android" {
        return android(&out, goarch);
    }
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
            build(&out.join("libtailcat.a"), goos, goarch, &cc, &cflags, &["-buildmode=c-archive"]);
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

/// What only Swift reaches on iPhone and iPad (`ios/`), as a static library behind C functions.
fn swift() {
    println!("cargo::rerun-if-changed=ios");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("ios") {
        return;
    }
    let simulator = std::env::var("CARGO_CFG_TARGET_ABI").is_ok_and(|abi| abi == "sim") || std::env::var("CARGO_CFG_TARGET_ARCH").is_ok_and(|arch| arch == "x86_64");
    let arch = if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64") { "arm64" } else { "x86_64" };
    let (sdk, suffix) = if simulator { ("iphonesimulator", "-simulator") } else { ("iphoneos", "") };
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let sources = std::fs::read_dir("ios").expect("ios").flatten().map(|entry| entry.path()).filter(|path| path.extension().is_some_and(|e| e == "swift"));
    let compiler = PathBuf::from(xcrun(sdk, "swiftc"));
    // The oldest iOS the app runs on. What is newer is linked weakly, since the code asks for it with #available.
    let status = Command::new(&compiler)
        .args(["-emit-library", "-static", "-parse-as-library", "-O", "-module-name", "DivergentSwift", "-swift-version", "5", "-target"])
        .arg(format!("{arch}-apple-ios15.0{suffix}"))
        .args(["-sdk", &xcrun_sdk(sdk), "-o"])
        .arg(out.join("libdivergentswift.a"))
        .args(sources)
        .status()
        .expect("swiftc");
    assert!(status.success(), "building ios/ failed");
    println!("cargo::rustc-link-search=native={}", out.display());
    println!("cargo::rustc-link-lib=static=divergentswift");
    // Where the libraries are that the compiler has it linked with.
    let toolchain = compiler.ancestors().nth(2).expect("the toolchain").join("lib/swift").join(sdk);
    println!("cargo::rustc-link-search=native={}", toolchain.display());
    println!("cargo::rustc-link-search=native={}/usr/lib/swift", xcrun_sdk(sdk));
    // What #available asks is in the compiler's own library, which Rust leaves out.
    let runtime = Command::new(xcrun(sdk, "clang")).arg("--print-runtime-dir").output().expect("clang");
    println!("cargo::rustc-link-search=native={}", String::from_utf8_lossy(&runtime.stdout).trim());
    println!("cargo::rustc-link-lib=dylib={}", if simulator { "clang_rt.iossim" } else { "clang_rt.ios" });
    extension(&compiler, sdk, &format!("{arch}-apple-ios17.0{suffix}"));
}

/// The Notification Service extension (`ios/NotificationService`), which NSH packages from `extensions/`, in Git's ignored
/// files. Its identifier begins with the app's, which `DIVERGENT_APP_ID` names for a copy packaged with `--id`.
fn extension(compiler: &Path, sdk: &str, target: &str) {
    println!("cargo::rerun-if-env-changed=DIVERGENT_APP_ID");
    println!("cargo::rerun-if-env-changed=DEVELOPER_DIR");
    let id = std::env::var("DIVERGENT_APP_ID").unwrap_or_else(|_| "dev.divergent.app".into());
    let source = Path::new("ios/NotificationService");
    let bundle = Path::new("extensions").join(sdk).join("NotificationService.appex");
    println!("cargo::rerun-if-changed={}", bundle.join("Info.plist").display());
    let _ = std::fs::remove_dir_all(&bundle);
    std::fs::create_dir_all(&bundle).expect("extensions/");
    let platform = if sdk == "iphoneos" { "iPhoneOS" } else { "iPhoneSimulator" };
    // The App Store takes no extension that doesn't say what it was built with, which Xcode would fill in.
    let sdk_says = |what: &str| said("xcrun", &["--sdk", sdk, what]);
    let xcode = said("xcrun", &["xcodebuild", "-version"]);
    let mut xcode = xcode.lines().filter_map(|line| line.split_whitespace().last());
    let (version, build) = (xcode.next().expect("Xcode's version"), xcode.next().expect("Xcode's build"));
    let mut parts = version.split('.').map(|part| part.parse::<u32>().expect("Xcode's version")).chain([0, 0]);
    let mut part = || parts.next().unwrap_or(0);
    let xcode_version = format!("{:02}{}{}", part(), part(), part());
    let mut info = std::fs::read_to_string(source.join("Info.plist")).expect("Info.plist");
    for (name, value) in [
        ("APP_ID", id.as_str()),
        ("PLATFORM", platform),
        ("SDK_NAME", sdk),
        ("SDK_VERSION", &sdk_says("--show-sdk-version")),
        ("SDK_BUILD", &sdk_says("--show-sdk-build-version")),
        ("XCODE_VERSION", &xcode_version),
        ("XCODE_BUILD", build),
    ] {
        info = info.replace(name, value);
    }
    // The app's texts, for what the agent says by their keys.
    for language in ["en.json", "zh.json"] {
        let texts = Path::new("../../locales").join(language);
        println!("cargo::rerun-if-changed={}", texts.display());
        std::fs::copy(&texts, bundle.join(language)).expect("locales/");
    }
    // An extension begins in the system's code, which makes its class.
    let status = Command::new(compiler)
        .args(["-parse-as-library", "-O", "-module-name", "NotificationService", "-swift-version", "5", "-application-extension", "-target", target])
        .args(["-sdk", &xcrun_sdk(sdk), "-Xlinker", "-e", "-Xlinker", "_NSExtensionMain", "-o"])
        .arg(bundle.join("NotificationService"))
        .args([source.join("Notice.swift"), source.join("NotificationService.swift")])
        .status()
        .expect("swiftc");
    assert!(status.success(), "building the Notification Service extension failed");
    // Last, so that one cut short is built again.
    std::fs::write(bundle.join("Info.plist"), info).expect("extensions/");
}

/// What a command answers.
fn said(program: &str, args: &[&str]) -> String {
    let output = Command::new(program).args(args).output().unwrap_or_else(|error| panic!("{program}: {error}"));
    assert!(output.status.success(), "{program} {args:?} failed");
    String::from_utf8(output.stdout).expect("text").trim().to_owned()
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

fn build(out: &Path, goos: &str, goarch: &str, cc: &str, cflags: &str, mode: &[&str]) {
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
        .args(["build", "-trimpath"])
        .args(mode)
        .args(["-tags", tags.trim(), "-o"])
        .arg(out)
        .arg("github.com/tailscale/tailcat/cmd/libtailcat")
        .status()
        .expect("go build");
    assert!(status.success(), "building libtailcat failed");
}

/// The shared library for Android 8 and later, and the `.aar` that carries it beside the module's own.
fn android(out: &Path, goarch: &str) {
    println!("cargo::rerun-if-env-changed=ANDROID_HOME");
    let (abi, target) = if goarch == "arm64" { ("arm64-v8a", "aarch64") } else { ("x86_64", "x86_64") };
    let folder = |path: PathBuf| std::fs::read_dir(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())).flatten().map(|entry| entry.path()).max().expect("a folder in it");
    let home = PathBuf::from(std::env::var_os("ANDROID_HOME").expect("ANDROID_HOME, the Android SDK with the NDK, builds the tunnel; or build with --no-default-features"));
    let clang = folder(folder(home.join("ndk")).join("toolchains/llvm/prebuilt")).join(format!("bin/{target}-linux-android26-clang"));
    // Newer phones load only what is laid out for pages of 16 KB.
    let link = "-s -w -extldflags '-Wl,-soname,libtailcat.so -Wl,-z,max-page-size=16384'";
    let library = out.join("libtailcat.so");
    build(&library, "android", goarch, &clang.display().to_string(), "", &["-buildmode=c-shared", "-ldflags", link]);

    // One package for every processor the app was built for: each build adds its own.
    let kept = Path::new(env!("CARGO_MANIFEST_DIR")).join("android");
    let (package, contents) = (kept.join("tailcat.aar"), kept.join("tailcat"));
    println!("cargo::rerun-if-changed={}", package.display());
    std::fs::create_dir_all(contents.join("jni").join(abi)).expect("the package's folder");
    std::fs::copy(&library, contents.join("jni").join(abi).join("libtailcat.so")).expect("copying libtailcat");
    std::fs::write(contents.join("AndroidManifest.xml"), "<manifest xmlns:android=\"http://schemas.android.com/apk/res/android\" package=\"dev.divergent.tailcat\"><uses-sdk android:minSdkVersion=\"26\"/></manifest>\n").expect("its manifest");
    std::fs::write(contents.join("R.txt"), "").expect("its resources");
    let java = std::env::var_os("JAVA_HOME").map_or_else(|| "jar".into(), |home| PathBuf::from(home).join("bin/jar"));
    let jar = |arguments: &[&str], to: &Path, from: &Path, what: &[&str]| {
        let made = Command::new(&java).current_dir(from).args(["--create", "--date=2026-01-01T00:00:00Z"]).args(arguments).arg("--file").arg(to).args(what).status().expect("JDK 17's `jar` (JAVA_HOME)");
        assert!(made.success(), "packaging libtailcat failed");
    };
    // It has no classes, but the package needs the file.
    std::fs::write(out.join("MANIFEST.MF"), "Manifest-Version: 1.0\n").expect("a manifest");
    jar(&["--manifest", &out.join("MANIFEST.MF").display().to_string()], &contents.join("classes.jar"), out, &[]);
    let new = out.join("tailcat.aar");
    jar(&["--no-manifest"], &new, &contents, &["AndroidManifest.xml", "classes.jar", "R.txt", "jni"]);
    // Touched only when it changed, or Cargo would build the module anew each time.
    if std::fs::read(&new).ok() != std::fs::read(&package).ok() {
        std::fs::copy(&new, &package).expect("keeping the package");
    }
    println!("cargo::rustc-link-search=native={}", out.display());
    println!("cargo::rustc-link-lib=dylib=tailcat");
    println!("cargo::rustc-cfg=tailcat");
}
