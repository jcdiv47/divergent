//! Starting and stopping spaces. On a server systemd does it, under an account of each space's own: the manager may start
//! and stop these units and nothing else (`systemd/divergent.rules`). For development the manager starts the keepers
//! itself, as its own children and under its own account.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

pub enum Launcher {
    Systemd { user: bool, unit: String },
    Direct { spaces: PathBuf, socket: PathBuf, running: HashMap<String, Running> },
}

pub struct Running {
    child: Option<Child>,
    started: Instant,
    wait: Duration,
}

/// The account of the process at the other end is checked against the space it says it is.
pub fn account(name: &str) -> Option<u32> {
    let name = std::ffi::CString::new(name).ok()?;
    let mut buffer = vec![0; 16 << 10];
    let mut found = std::ptr::null_mut();
    // SAFETY: every pointer is valid for the call, and only the number is taken from what it points to.
    unsafe {
        let mut entry: libc::passwd = std::mem::zeroed();
        libc::getpwnam_r(name.as_ptr(), &mut entry, buffer.as_mut_ptr(), buffer.len(), &mut found);
        (!found.is_null()).then_some(entry.pw_uid)
    }
}

pub fn own_account() -> u32 {
    // SAFETY: a plain query.
    unsafe { libc::getuid() }
}

impl Launcher {
    /// Whether a process of this account can be this space. In development every space has the same one.
    pub fn expects(&self, uid: u32, id: &str) -> bool {
        match self {
            Launcher::Systemd { user: false, .. } => account(&format!("divergent-{id}")) == Some(uid),
            _ => uid == own_account(),
        }
    }

    pub fn start(&mut self, id: &str) -> Result<(), String> {
        match self {
            Launcher::Systemd { user, unit } => {
                let mut command = Command::new("systemctl");
                if *user {
                    command.arg("--user");
                }
                // Without waiting: the space connects when it is there.
                let done = command.args(["--no-ask-password", "--no-block", "start", &format!("{unit}@{id}.service")]).output().map_err(|e| format!("systemctl didn't run: {e}"))?;
                if done.status.success() { Ok(()) } else { Err(String::from_utf8_lossy(&done.stderr).trim().to_owned()) }
            }
            Launcher::Direct { spaces, socket, running } => {
                let own = std::env::current_exe().map_err(|e| e.to_string())?;
                let mut command = Command::new(own.with_file_name("divergent-keeper"));
                command.arg(own).arg("--data").arg(spaces.join(id)).arg("--manager").arg(socket).args(["--id", id]).stdin(Stdio::null()).stdout(Stdio::null());
                end_with_us(&mut command);
                let child = command.spawn().map_err(|e| format!("divergent-keeper didn't start: {e}"))?;
                let wait = running.get(id).map_or(Duration::ZERO, |before| before.wait);
                running.insert(id.into(), Running { child: Some(child), started: Instant::now(), wait });
                Ok(())
            }
        }
    }

    /// Ends a space's keeper, and with it the space, which is locked then.
    pub fn stop(&mut self, id: &str) -> Result<(), String> {
        match self {
            Launcher::Systemd { user, unit } => {
                let mut command = Command::new("systemctl");
                if *user {
                    command.arg("--user");
                }
                let done = command.args(["--no-ask-password", "--no-block", "stop", &format!("{unit}@{id}.service")]).output().map_err(|e| format!("systemctl didn't run: {e}"))?;
                if done.status.success() { Ok(()) } else { Err(String::from_utf8_lossy(&done.stderr).trim().to_owned()) }
            }
            Launcher::Direct { running, .. } => {
                if let Some(mut child) = running.remove(id).and_then(|space| space.child) {
                    // SAFETY: it is this process's child and not reaped yet, so the number is still its own.
                    unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGTERM) };
                    child.wait().map_err(|e| e.to_string())?;
                }
                Ok(())
            }
        }
    }

    /// Starts keepers that ended again, waiting longer each time. systemd does that by itself.
    pub fn tend(&mut self) {
        let Launcher::Direct { running, .. } = self else { return };
        let mut due = Vec::new();
        for (id, space) in running.iter_mut() {
            if let Some(Ok(Some(status))) = space.child.as_mut().map(Child::try_wait) {
                log::warn!("the keeper of {id} ended: {status}");
                space.wait = if space.started.elapsed() > Duration::from_secs(60) { Duration::from_secs(1) } else { (space.wait * 2).clamp(Duration::from_secs(1), Duration::from_secs(60)) };
                (space.child, space.started) = (None, Instant::now());
            }
            if space.child.is_none() && space.started.elapsed() >= space.wait {
                due.push(id.clone());
            }
        }
        for id in due {
            if let Err(error) = self.start(&id) {
                log::error!("{error}");
            }
        }
    }
}

/// A keeper that outlived its manager would hold a space the next one can't start.
fn end_with_us(command: &mut Command) {
    #[cfg(target_os = "linux")]
    // SAFETY: one system call that is allowed between fork and exec.
    unsafe {
        use std::os::unix::process::CommandExt;
        command.pre_exec(|| if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) == 0 { Ok(()) } else { Err(std::io::Error::last_os_error()) });
    }
    #[cfg(not(target_os = "linux"))]
    command.env("DIVERGENT_KEEPER_WITH_PARENT", "1");
}
