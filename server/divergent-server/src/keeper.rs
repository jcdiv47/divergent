//! The space's end of the keeper's socket (`divergent-keeper`), which is descriptor 3 when there is a keeper.

use std::io::{Error, ErrorKind, Read, Result, Write};
use std::os::fd::{FromRawFd, IntoRawFd, RawFd};
use std::os::unix::net::UnixStream;

use divergent_key::Key;

const TOLD: &str = "DIVERGENT_KEEPER";

pub struct Keeper(UnixStream);

/// Whether a program this process starts gets the descriptor: whoever has it can ask for the key.
fn inherit(fd: RawFd, keep: bool) {
    // SAFETY: changes a flag of one descriptor.
    unsafe {
        libc::fcntl(fd, libc::F_SETFD, if keep { 0 } else { libc::FD_CLOEXEC });
    }
}

impl Keeper {
    /// The keeper that started this process; `None` when none did. Called once, before anything opens a file.
    pub fn inherited() -> Option<Keeper> {
        let fd: i32 = std::env::var(TOLD).ok()?.parse().ok()?;
        inherit(fd, false);
        // SAFETY: the keeper put its socket there for this process, and nothing else here has it.
        Some(Keeper(unsafe { UnixStream::from_raw_fd(fd) }))
    }

    /// Leaves the socket open for the program this process is about to become, on the same descriptor.
    pub fn hand_on(self) {
        inherit(self.0.into_raw_fd(), true);
    }

    /// The key it holds, if any.
    pub fn key(&mut self) -> Result<Option<Key>> {
        self.0.write_all(b"G")?;
        let mut answer = [0];
        self.0.read_exact(&mut answer)?;
        match answer[0] {
            b'K' => {
                let mut key = Key::empty()?;
                self.0.read_exact(key.bytes_mut())?;
                Ok(Some(key))
            }
            b'N' => Ok(None),
            _ => Err(ErrorKind::InvalidData.into()),
        }
    }

    pub fn hold(&mut self, key: &Key) -> Result<()> {
        self.0.write_all(b"S")?;
        self.0.write_all(key.bytes())?;
        self.done()
    }

    pub fn forget(&mut self) -> Result<()> {
        self.0.write_all(b"L")?;
        self.done()
    }

    fn done(&mut self) -> Result<()> {
        let mut answer = [0];
        self.0.read_exact(&mut answer)?;
        if answer == *b"O" { Ok(()) } else { Err(Error::from(ErrorKind::InvalidData)) }
    }
}
