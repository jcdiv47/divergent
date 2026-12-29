//! Keep Running and Open at Login on the Mac (docs/architecture/server.md "The Mac app").
//!
//! Keep Running is a LaunchAgent that starts the packaged app at login and again about ten seconds after a crash,
//! while a deliberate Quit (a successful exit) stays quit. launchd watches only a process it started, so turning it on
//! writes the LaunchAgent, starts a small detached helper and lets the app quit: the helper waits for the process to
//! end, then loads the job (which starts the app), or starts the job again if it is still loaded from earlier in this
//! login. Two copies never share the store. Turning it off removes the LaunchAgent and leaves the running app running.
//!
//! Open at Login is macOS's login item, which the UI sets through NSH; it turns it off before Keep Running goes on,
//! since both would start a copy at login.

use std::path::PathBuf;

use serde_json::{json, Value as JsonValue};

pub const LABEL: &str = "dev.divergent.app.keep-running";

fn home() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/".into()))
}

fn plist_path() -> PathBuf {
    home().join("Library/LaunchAgents").join(format!("{LABEL}.plist"))
}

/// The packaged app's executable, `…/Divergent.app/Contents/MacOS/Divergent`; `None` in a development host.
fn packaged_executable() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?.canonicalize().ok()?;
    let macos = exe.parent()?;
    let contents = macos.parent()?;
    let bundle = contents.parent()?;
    let packaged = macos.file_name()? == "MacOS"
        && contents.file_name()? == "Contents"
        && bundle.extension().is_some_and(|e| e == "app")
        && std::fs::read_to_string(contents.join("Info.plist")).is_ok_and(|p| p.contains("dev.divergent.app"));
    packaged.then_some(exe)
}

fn xml_escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

fn agent_plist(executable: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>{LABEL}</string>
	<key>ProgramArguments</key>
	<array>
		<string>{}</string>
	</array>
	<key>RunAtLoad</key>
	<true/>
	<key>KeepAlive</key>
	<dict>
		<key>SuccessfulExit</key>
		<false/>
	</dict>
	<key>ThrottleInterval</key>
	<integer>10</integer>
	<key>ProcessType</key>
	<string>Interactive</string>
	<key>LimitLoadToSessionType</key>
	<string>Aqua</string>
</dict>
</plist>
"#,
        xml_escape(executable)
    )
}

/// Whether launchd started this process as the Keep Running job.
fn launched_by_job() -> bool {
    std::env::var("XPC_SERVICE_NAME").is_ok_and(|name| name == LABEL)
}

/// `{ available, keepRunning, managed }`: `available` is false off the Mac and in a development host, which isn't the
/// packaged app; `managed` is whether launchd started this copy as the job.
pub fn status() -> JsonValue {
    json!({
        "available": cfg!(target_os = "macos") && packaged_executable().is_some(),
        "keepRunning": plist_path().is_file(),
        "managed": launched_by_job(),
    })
}

/// Turns Keep Running on. Resolves whether the app must quit now so launchd can start it (`true`), or already runs
/// under the job (`false`).
pub fn enable() -> Result<bool, String> {
    if !cfg!(target_os = "macos") {
        return Err("Keep Running is only on the Mac.".into());
    }
    let executable = packaged_executable().ok_or("Keep Running works in the installed app.")?;
    let executable = executable.to_str().ok_or("The app's path isn't valid UTF-8.")?.to_string();
    let path = plist_path();
    std::fs::create_dir_all(path.parent().unwrap()).map_err(|e| e.to_string())?;
    let partial = path.with_extension("plist.partial");
    std::fs::write(&partial, agent_plist(&executable)).map_err(|e| e.to_string())?;
    std::fs::rename(&partial, &path).map_err(|e| e.to_string())?;
    if launched_by_job() {
        return Ok(false);
    }
    hand_over(&path)?;
    Ok(true)
}

/// At launch: with Keep Running on, a copy launchd didn't start (opened from the Dock or Finder after a Quit) starts
/// the helper and resolves `true`, and the caller exits before it opens the store; launchd then starts the app as the
/// job, which it watches.
pub fn adopt() -> bool {
    let path = plist_path();
    if launched_by_job() || !path.is_file() || packaged_executable().is_none() {
        return false;
    }
    if let Some(data) = nsh_core::data_dir() {
        keep_update_trial(&data.join("updates"));
    }
    hand_over(&path).is_ok()
}

/// Gives a new package of the app's code its first run back. NSH runs a downloaded package on trial (`trying.nshpkg`)
/// and deletes one whose run ended abruptly, as this copy's is about to; as `next.nshpkg` the copy launchd starts tries
/// it instead. Only this copy's own trial is here: NSH clears an earlier one before the app's code runs.
fn keep_update_trial(updates: &std::path::Path) {
    let (trying, next) = (updates.join("trying.nshpkg"), updates.join("next.nshpkg"));
    if trying.is_file() && !next.exists() {
        let _ = std::fs::rename(trying, next);
    }
}

/// Starts the detached helper that waits for this process to end, then loads the job or starts it again.
#[cfg(unix)]
fn hand_over(path: &std::path::Path) -> Result<(), String> {
    use std::os::unix::process::CommandExt;
    let pid = std::process::id();
    let uid = unsafe { libc_getuid() };
    let script = r#"while /bin/kill -0 "$1" 2>/dev/null; do /bin/sleep 0.2; done
/bin/launchctl bootstrap "gui/$2" "$3" 2>/dev/null || /bin/launchctl kickstart "gui/$2/$4""#;
    std::process::Command::new("/bin/sh")
        .args(["-c", script, "divergent-keep-running"])
        .arg(pid.to_string())
        .arg(uid.to_string())
        .arg(path)
        .arg(LABEL)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .process_group(0)
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("Couldn't start the helper: {e}"))
}

#[cfg(not(unix))]
fn hand_over(_path: &std::path::Path) -> Result<(), String> {
    Err("Keep Running is only on the Mac.".into())
}

#[cfg(unix)]
unsafe fn libc_getuid() -> u32 {
    unsafe extern "C" {
        fn getuid() -> u32;
    }
    unsafe { getuid() }
}

/// Turns Keep Running off: the LaunchAgent goes, the running app keeps running, and nothing starts it at the next
/// login. (Unloading the job now would stop this app with it; launchd forgets it at logout.)
pub fn disable() -> Result<(), String> {
    match std::fs::remove_file(plist_path()) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.to_string()),
    }
}

/// Activates the app over the one that has the keyboard, on the main thread.
#[cfg(target_os = "macos")]
pub fn bring_to_front() {
    use objc2::msg_send;
    use objc2::runtime::{AnyClass, AnyObject, Bool};
    use std::ffi::c_void;

    #[repr(C)]
    struct DispatchQueue {
        _private: [u8; 0],
    }
    unsafe extern "C" {
        static _dispatch_main_q: DispatchQueue;
        fn dispatch_async_f(queue: *const DispatchQueue, context: *mut c_void, work: extern "C" fn(*mut c_void));
    }
    extern "C" fn activate(_: *mut c_void) {
        let Some(class) = AnyClass::get(c"NSApplication") else { return };
        let app: *mut AnyObject = unsafe { msg_send![class, sharedApplication] };
        if let Some(app) = unsafe { app.as_ref() } {
            // `activate` (macOS 14) is cooperative and yields to the frontmost app; a global shortcut is the user's
            // explicit request to come forward.
            let _: () = unsafe { msg_send![app, activateIgnoringOtherApps: Bool::YES] };
        }
    }
    unsafe { dispatch_async_f(&raw const _dispatch_main_q, std::ptr::null_mut(), activate) };
}

#[cfg(not(target_os = "macos"))]
pub fn bring_to_front() {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_update_on_trial_gets_its_run_in_the_copy_launchd_starts() {
        let dir = std::env::temp_dir().join(format!("divergent-trial-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (trying, next) = (dir.join("trying.nshpkg"), dir.join("next.nshpkg"));
        keep_update_trial(&dir);
        assert!(!next.exists());
        std::fs::write(&trying, "5").unwrap();
        keep_update_trial(&dir);
        assert_eq!((trying.exists(), std::fs::read_to_string(&next).unwrap().as_str()), (false, "5"));
        // A newer one already waits: it goes first, and NSH deletes the old trial.
        std::fs::write(&trying, "4").unwrap();
        keep_update_trial(&dir);
        assert_eq!(std::fs::read_to_string(&next).unwrap(), "5");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_agent_restarts_only_after_a_failed_exit() {
        let plist = agent_plist("/Applications/A & B.app/Contents/MacOS/Divergent");
        assert!(plist.contains("<string>/Applications/A &amp; B.app/Contents/MacOS/Divergent</string>"));
        assert!(plist.contains("<key>SuccessfulExit</key>\n\t\t<false/>"));
        assert!(plist.contains("<integer>10</integer>"));
        assert!(plist.contains(&format!("<string>{LABEL}</string>")));
    }
}
