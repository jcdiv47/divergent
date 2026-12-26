//! PROTOTYPE. keeper <program> <args>...: starts the space, holds its key, and starts it again when it dies. The two
//! speak over a socket pair the space inherits as fd 3, so there is no path or port for anyone else to connect to.
//! SIGHUP replaces the keeper by the program now on disk; the key goes to it through a pipe.
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd};
use std::os::unix::{net::UnixStream, process::CommandExt};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

static REPLACE: AtomicBool = AtomicBool::new(false);
extern "C" fn hup(_: libc::c_int) { REPLACE.store(true, Ordering::SeqCst); }

/// 0 or 1, then the key: one page that is never swapped out.
struct Page(*mut u8);
impl Page {
    fn new() -> Self { unsafe {
        let p = libc::mmap(std::ptr::null_mut(), 16384, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0);
        assert!(p != libc::MAP_FAILED && libc::mlock(p, 16384) == 0, "mlock"); Self(p.cast()) } }
    fn all(&mut self) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(self.0, 33) } }
}
fn main() {
    unsafe {
        // No core file, and no process of the same account may trace this one or read its memory.
        libc::setrlimit(libc::RLIMIT_CORE, &libc::rlimit { rlim_cur: 0, rlim_max: 0 });
        #[cfg(target_os = "linux")] assert!(libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) == 0);
        #[cfg(target_os = "macos")] libc::ptrace(libc::PT_DENY_ATTACH, 0, std::ptr::null_mut(), 0);
        let mut action: libc::sigaction = std::mem::zeroed(); action.sa_sigaction = hup as *const () as usize; libc::sigaction(libc::SIGHUP, &action, std::ptr::null_mut());
    }
    let mut key = Page::new();
    let args: Vec<String> = std::env::args().collect();
    let mut child: Option<(i32, UnixStream)> = None;
    if let Ok(fds) = std::env::var("KEEPER_FROM") {
        let n: Vec<i32> = fds.split(',').map(|n| n.parse().unwrap()).collect();
        unsafe { std::fs::File::from_raw_fd(n[0]) }.read_exact(key.all()).unwrap();
        child = Some((n[1], unsafe { UnixStream::from_raw_fd(n[2]) }));
        eprintln!("keeper {}: replaced, key {}, space {} still running", std::process::id(), if key.all()[0] == 1 { "kept" } else { "none" }, n[1]);
    }
    let mut died = None::<Instant>;
    loop {
        let (pid, mut socket) = child.take().unwrap_or_else(|| {
            let (mine, theirs) = UnixStream::pair().unwrap();
            let fd = theirs.as_raw_fd();
            let mut command = Command::new(&args[1]);
            command.args(&args[2..]).env_remove("KEEPER_FROM");
            unsafe { command.pre_exec(move || { if fd == 3 { let f = libc::fcntl(3, libc::F_GETFD); libc::fcntl(3, libc::F_SETFD, f & !libc::FD_CLOEXEC); } else if libc::dup2(fd, 3) < 0 { return Err(std::io::Error::last_os_error()); } Ok(()) }); }
            let pid = command.spawn().unwrap().id() as i32;
            (pid, mine)
        });
        // Until the space goes away.
        loop {
            let mut op = [0];
            match socket.read(&mut op) {
                Ok(0) => break,
                Err(_) if REPLACE.swap(false, Ordering::SeqCst) => {
                    let mut pipe = [0; 2]; unsafe { libc::pipe(pipe.as_mut_ptr()); }
                    unsafe { std::fs::File::from_raw_fd(pipe[1]) }.write_all(key.all()).unwrap();
                    let fd = socket.into_raw_fd(); unsafe { let f = libc::fcntl(fd, libc::F_GETFD); libc::fcntl(fd, libc::F_SETFD, f & !libc::FD_CLOEXEC); }
                    key.all().fill(0);
                    panic!("{}", Command::new(&args[0]).args(&args[1..]).env("KEEPER_FROM", format!("{},{pid},{fd}", pipe[0])).exec());
                }
                Err(_) => continue,
                Ok(_) => match op[0] {
                    b'G' => { if key.all()[0] == 1 { socket.write_all(b"K").unwrap(); socket.write_all(&key.all()[1..]).unwrap(); } else { socket.write_all(b"N").unwrap(); } if let Some(at) = died.take() { eprintln!("keeper: the new space had its key {} ms after the crash", at.elapsed().as_millis()); } }
                    b'S' => { socket.read_exact(&mut key.all()[1..]).unwrap(); key.all()[0] = 1; }
                    b'L' => key.all().fill(0),
                    _ => {}
                },
            }
        }
        let mut status = 0; unsafe { libc::waitpid(pid, &mut status, 0) };
        eprintln!("keeper {}: space {pid} ended, signal {}", std::process::id(), status & 0x7f);
        if status == 0 { key.all().fill(0); return; }
        died = Some(Instant::now());
        std::thread::sleep(Duration::from_millis(10));
    }
}
