//! The keeper (docs/architecture/server.md "What runs"): `divergent-keeper <program> <arguments>…` starts a space and
//! holds its key, so that a crash or an update of the space doesn't lock it. It does nothing else and never writes the key
//! anywhere.
//!
//! The space inherits one end of a socket pair as descriptor 3, named in `DIVERGENT_KEEPER`. There is no path or port that
//! anyone else could connect to. The space asks for the key (`G`, answered with `K` and the key, or `N`), hands it over
//! (`S` and the key, answered with `O`) or has it forgotten (`L`, answered with `O`).
//!
//! A space that ends is started again, with the key: at once, then waiting longer up to half a minute while it keeps
//! ending. One that ends with status 2 refused its arguments or its folder: without a key to lose, the keeper ends too.
//!
//! - `SIGHUP` is an update: the keeper becomes the program now on disk, which gets the key through a pipe only it has, and
//!   starts the space again.
//! - `SIGTERM` and `SIGINT` end the space and then the keeper, and with them the key: the space is locked.

use std::io::{Error, ErrorKind, Read, Result, Write};
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::{Duration, Instant};

use divergent_key::Key;

/// The space's descriptor, and the variable that tells it.
const SPACE_FD: RawFd = 3;
const TO_SPACE: &str = "DIVERGENT_KEEPER";
/// What a keeper leaves the one that takes its place: `<pipe with the key>,<the space's process>,<its socket>`.
const HANDOVER: &str = "DIVERGENT_KEEPER_HANDOVER";
/// Set by a manager that starts keepers itself, which end with it.
const WITH_PARENT: &str = "DIVERGENT_KEEPER_WITH_PARENT";
/// How a program says that starting it again won't help.
const REFUSED: i32 = 2;
/// How long a space may take to end when it is told to.
const PATIENCE: Duration = Duration::from_secs(10);
const LONGEST_WAIT: Duration = Duration::from_secs(30);

/// Where the signal handler writes the signal's number.
static SIGNALS: AtomicI32 = AtomicI32::new(-1);

extern "C" fn on_signal(signal: libc::c_int) {
    let byte = signal as u8;
    // SAFETY: `write` may be called in a signal handler, and the buffer is on its stack.
    unsafe {
        libc::write(SIGNALS.load(Ordering::Relaxed), (&raw const byte).cast(), 1);
    }
}

struct Space {
    pid: libc::pid_t,
    /// None once the space closed its end.
    socket: Option<UnixStream>,
    started: Instant,
}

struct Keeper {
    /// The program and its arguments.
    command: Vec<std::ffi::OsString>,
    key: Key,
    unlocked: bool,
    signals: UnixStream,
    /// An update was asked for while no space ran.
    renew: bool,
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(error) => {
            eprintln!("divergent-keeper: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<ExitCode> {
    divergent_key::harden()?;
    let command: Vec<_> = std::env::args_os().skip(1).collect();
    if command.is_empty() {
        eprintln!("Usage: divergent-keeper <program> <arguments>…");
        return Ok(ExitCode::from(REFUSED as u8));
    }
    // The signals come first and so take the lowest descriptors: the space's one is free in the child to be replaced.
    let mut keeper = Keeper { command, key: Key::empty()?, unlocked: false, signals: signals()?, renew: false };
    if std::env::var_os(WITH_PARENT).is_some() {
        divergent_key::end_with_parent(libc::SIGTERM)?;
    }
    let mut space = match std::env::var(HANDOVER) {
        Ok(handed) => {
            let space = keeper.take_over(&handed)?;
            eprintln!("divergent-keeper: took over {}; starting the space again", if keeper.unlocked { "with the key" } else { "without a key" });
            signal(space.pid, libc::SIGTERM);
            space
        }
        Err(_) => keeper.start()?,
    };
    let mut wait = Duration::ZERO;
    loop {
        let status = match keeper.watch(&mut space)? {
            Event::Ended(status) => status,
            Event::Stop => {
                keeper.stop(&space);
                return Ok(ExitCode::SUCCESS);
            }
        };
        let how = if libc::WIFSIGNALED(status) { format!("signal {}", libc::WTERMSIG(status)) } else { format!("status {}", libc::WEXITSTATUS(status)) };
        eprintln!("divergent-keeper: the space ended with {how}");
        if libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == REFUSED && !keeper.unlocked {
            return Ok(ExitCode::from(REFUSED as u8));
        }
        // One that ran for a while starts again at once.
        if space.started.elapsed() > LONGEST_WAIT {
            wait = Duration::ZERO;
        }
        space = loop {
            wait = (wait * 2).clamp(Duration::from_millis(10), LONGEST_WAIT);
            if keeper.pause(wait)? {
                return Ok(ExitCode::SUCCESS);
            }
            match keeper.start() {
                Ok(space) => break space,
                // Its program may be on its way to the disk.
                Err(error) => eprintln!("divergent-keeper: {error}"),
            }
        };
    }
}

enum Event {
    /// The space ended, with this status of `waitpid`.
    Ended(libc::c_int),
    Stop,
}

/// Signals as bytes to read, so that none is missed between looking and waiting.
fn signals() -> Result<UnixStream> {
    let (theirs, mine) = UnixStream::pair()?;
    theirs.set_nonblocking(true)?;
    mine.set_nonblocking(true)?;
    SIGNALS.store(theirs.into_raw_fd(), Ordering::Relaxed);
    for signal in [libc::SIGHUP, libc::SIGTERM, libc::SIGINT, libc::SIGCHLD] {
        // SAFETY: installs a handler that only calls `write`.
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = on_signal as *const () as usize;
            action.sa_flags = libc::SA_RESTART;
            if libc::sigaction(signal, &action, std::ptr::null_mut()) != 0 {
                return Err(Error::last_os_error());
            }
        }
    }
    hold_signals(false)?;
    Ok(mine)
}

/// Holds signals back while one keeper becomes the next: between the two nobody handles them, and an unhandled one would
/// end the process and lose the key. What a process blocks stays blocked in the program it becomes.
fn hold_signals(hold: bool) -> Result<()> {
    // SAFETY: `set` is initialized by `sigemptyset` before it is used.
    let error = unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        for signal in [libc::SIGHUP, libc::SIGTERM, libc::SIGINT] {
            libc::sigaddset(&mut set, signal);
        }
        libc::pthread_sigmask(if hold { libc::SIG_BLOCK } else { libc::SIG_UNBLOCK }, &set, std::ptr::null_mut())
    };
    if error == 0 { Ok(()) } else { Err(Error::from_raw_os_error(error)) }
}

fn signal(pid: libc::pid_t, signal: libc::c_int) {
    // SAFETY: the space is this process's child and not reaped yet, so the number is still its own.
    unsafe {
        libc::kill(pid, signal);
    }
}

/// Lets a program this process becomes, or starts, keep the descriptor.
fn inherit(fd: RawFd, keep: bool) -> Result<()> {
    // SAFETY: changes a flag of a descriptor this process owns.
    let done = unsafe { libc::fcntl(fd, libc::F_SETFD, if keep { 0 } else { libc::FD_CLOEXEC }) };
    if done < 0 { Err(Error::last_os_error()) } else { Ok(()) }
}

/// What a space writes about itself, so that out of memory the system ends the space and not the keeper: a space comes
/// back, and a keeper's key doesn't. Without this it takes the larger one, and a space that just started is small.
#[cfg(target_os = "linux")]
fn expendable() -> String {
    let own = std::fs::read_to_string("/proc/self/oom_score_adj").ok().and_then(|own| own.trim().parse::<i32>().ok()).unwrap_or(0);
    (own.max(0) + 100).min(1000).to_string()
}

/// The status of a child that ended; `None` while it runs.
fn ended(pid: libc::pid_t) -> Option<libc::c_int> {
    let mut status = 0;
    // SAFETY: `status` outlives the call.
    (unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) } == pid).then_some(status)
}

impl Keeper {
    fn start(&self) -> Result<Space> {
        let (mine, theirs) = UnixStream::pair()?;
        let fd = theirs.as_raw_fd();
        let mut command = Command::new(&self.command[0]);
        command.args(&self.command[1..]).env(TO_SPACE, SPACE_FD.to_string()).env_remove(HANDOVER).env_remove(WITH_PARENT);
        #[cfg(target_os = "linux")]
        let expendable = expendable();
        // SAFETY: only system calls that are allowed between fork and exec.
        unsafe {
            command.pre_exec(move || {
                // Without its keeper a space would go on with a key nobody can take back.
                #[cfg(target_os = "linux")]
                {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                        return Err(Error::last_os_error());
                    }
                    // What it takes to write below; the program that follows starts without the protection anyway, and
                    // the key's page isn't in this process.
                    libc::prctl(libc::PR_SET_DUMPABLE, 1, 0, 0, 0);
                    let file = libc::open(c"/proc/self/oom_score_adj".as_ptr(), libc::O_WRONLY);
                    if file >= 0 {
                        libc::write(file, expendable.as_ptr().cast(), expendable.len());
                        libc::close(file);
                    }
                }
                if fd == SPACE_FD {
                    return inherit(fd, true);
                }
                if libc::dup2(fd, SPACE_FD) < 0 { Err(Error::last_os_error()) } else { Ok(()) }
            });
        }
        let child = command.spawn().map_err(|e| Error::new(e.kind(), format!("{} didn't start: {e}", self.command[0].display())))?;
        Ok(Space { pid: child.id() as libc::pid_t, socket: Some(mine), started: Instant::now() })
    }

    /// Serves the space until it ends or the keeper is told to.
    fn watch(&mut self, space: &mut Space) -> Result<Event> {
        loop {
            if std::mem::take(&mut self.renew) {
                self.become_new(space);
            }
            // It may have ended before its signal was looked for.
            if let Some(status) = ended(space.pid) {
                return Ok(Event::Ended(status));
            }
            let [signalled, asked] = ready(&self.signals, space.socket.as_ref(), None)?;
            if asked && !self.answer(space) {
                space.socket = None;
            }
            while let Some(signal) = signalled.then(|| self.next_signal()).flatten() {
                match signal {
                    libc::SIGHUP => self.become_new(space),
                    libc::SIGCHLD => {}
                    _ => return Ok(Event::Stop),
                }
            }
        }
    }

    fn next_signal(&mut self) -> Option<libc::c_int> {
        let mut byte = [0];
        matches!(self.signals.read(&mut byte), Ok(1)).then(|| byte[0].into())
    }

    /// Waits before the space is started again. True when the keeper was told to end meanwhile.
    fn pause(&mut self, wait: Duration) -> Result<bool> {
        let until = Instant::now() + wait;
        while let Some(left) = until.checked_duration_since(Instant::now()).filter(|left| !left.is_zero()) {
            let [signalled, _] = ready(&self.signals, None, Some(left))?;
            while let Some(signal) = signalled.then(|| self.next_signal()).flatten() {
                match signal {
                    libc::SIGHUP => self.renew = true,
                    libc::SIGCHLD => {}
                    _ => return Ok(true),
                }
            }
        }
        Ok(false)
    }

    /// One request of the space. False when it closed its end, or said something else.
    fn answer(&mut self, space: &mut Space) -> bool {
        let Some(socket) = space.socket.as_mut() else { return false };
        let mut request = [0];
        let answered = socket.read_exact(&mut request).and_then(|()| match request[0] {
            b'G' if self.unlocked => {
                socket.write_all(b"K")?;
                socket.write_all(self.key.bytes())
            }
            b'G' => socket.write_all(b"N"),
            b'S' => {
                // Into a page of its own first, so that half a key never replaces a whole one.
                let mut key = Key::empty()?;
                socket.read_exact(key.bytes_mut())?;
                self.key = key;
                self.unlocked = true;
                socket.write_all(b"O")
            }
            b'L' => {
                self.key = Key::empty()?;
                self.unlocked = false;
                socket.write_all(b"O")
            }
            _ => Err(ErrorKind::InvalidData.into()),
        });
        answered.is_ok()
    }

    fn stop(&mut self, space: &Space) {
        signal(space.pid, libc::SIGTERM);
        let until = Instant::now() + PATIENCE;
        while ended(space.pid).is_none() {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                signal(space.pid, libc::SIGKILL);
                break;
            }
            let _ = ready(&self.signals, None, Some(left.min(Duration::from_millis(100))));
            while self.next_signal().is_some() {}
        }
    }

    /// Becomes the program now on disk. Returns only when that failed; then this keeper goes on as before.
    fn become_new(&mut self, space: &mut Space) {
        let failed = (|| -> Result<Error> {
            let program = std::env::args_os().next().ok_or(ErrorKind::NotFound)?;
            let mut ends = [0; 2];
            // SAFETY: `ends` has room for the two descriptors, which are owned from here on.
            let (read, mut write) = unsafe {
                if libc::pipe(ends.as_mut_ptr()) != 0 {
                    return Err(Error::last_os_error());
                }
                (std::fs::File::from_raw_fd(ends[0]), std::fs::File::from_raw_fd(ends[1]))
            };
            inherit(write.as_raw_fd(), false)?;
            write.write_all(&[self.unlocked.into()])?;
            write.write_all(self.key.bytes())?;
            let socket = space.socket.as_ref().map_or(-1, |socket| socket.as_raw_fd());
            if socket >= 0 {
                inherit(socket, true)?;
            }
            let handed = format!("{},{},{socket}", read.as_raw_fd(), space.pid);
            hold_signals(true)?;
            let failed = Command::new(program).args(&self.command).env(HANDOVER, handed).exec();
            hold_signals(false)?;
            if socket >= 0 {
                inherit(socket, false)?;
            }
            Ok(failed)
        })();
        let (Ok(error) | Err(error)) = failed;
        eprintln!("divergent-keeper: the new program didn't start, so this one goes on: {error}");
    }

    fn take_over(&mut self, handed: &str) -> Result<Space> {
        let numbers: Vec<i32> = handed.split(',').filter_map(|number| number.parse().ok()).collect();
        let &[pipe, pid, socket] = numbers.as_slice() else { return Err(ErrorKind::InvalidInput.into()) };
        // SAFETY: the keeper before this one left these two descriptors open for it, and nothing else here has them.
        let (mut pipe, socket) = unsafe { (std::fs::File::from_raw_fd(pipe), (socket >= 0).then(|| UnixStream::from_raw_fd(socket))) };
        let mut unlocked = [0];
        pipe.read_exact(&mut unlocked)?;
        pipe.read_exact(self.key.bytes_mut())?;
        self.unlocked = unlocked[0] == 1;
        if let Some(socket) = &socket {
            inherit(socket.as_raw_fd(), false)?;
        }
        Ok(Space { pid, socket, started: Instant::now() })
    }
}

/// Waits until there is a signal, or something to read from the space, or the time is over.
fn ready(signals: &UnixStream, socket: Option<&UnixStream>, wait: Option<Duration>) -> Result<[bool; 2]> {
    let look = |fd| libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
    // A negative descriptor is left out.
    let mut fds = [look(signals.as_raw_fd()), look(socket.map_or(-1, |socket| socket.as_raw_fd()))];
    let wait = wait.map_or(-1, |wait| wait.as_millis().clamp(1, i32::MAX as u128) as libc::c_int);
    // SAFETY: `fds` outlives the call and its length is given.
    if unsafe { libc::poll(fds.as_mut_ptr(), 2, wait) } < 0 && Error::last_os_error().kind() != ErrorKind::Interrupted {
        return Err(Error::last_os_error());
    }
    Ok(fds.map(|fd| fd.revents != 0))
}

