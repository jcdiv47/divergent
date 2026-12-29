//! A space key in memory (docs/architecture/server.md "Locked and unlocked"), for the two programs that hold one: the
//! keeper and the space. Each key has pages of its own that are never swapped out, are left out of core dumps, aren't
//! copied into a child process and are wiped when the key is dropped. [`harden`] keeps other processes out.

use std::io::{Error, Result};
use std::ptr::NonNull;

use zeroize::Zeroize;

pub const LEN: usize = 32;

/// 32 bytes on a page of their own. It has no `Debug` and no `Clone`: a key is never printed, and copied only on purpose.
pub struct Key(NonNull<[u8; LEN]>);

// SAFETY: the page belongs to this value alone, and is only written through `&mut`.
unsafe impl Send for Key {}
unsafe impl Sync for Key {}

fn page() -> usize {
    // SAFETY: asks for a constant of the system.
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
}

impl Key {
    /// Room for a key, all zeros. Fails when the system won't keep it out of swap.
    pub fn empty() -> Result<Key> {
        // SAFETY: a fresh private mapping, checked before it is used and unmapped only in `drop`.
        unsafe {
            let at = libc::mmap(std::ptr::null_mut(), page(), libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0);
            if at == libc::MAP_FAILED {
                return Err(Error::last_os_error());
            }
            let key = Key(NonNull::new_unchecked(at.cast()));
            if libc::mlock(at, page()) != 0 {
                return Err(Error::last_os_error());
            }
            #[cfg(target_os = "linux")]
            for advice in [libc::MADV_DONTDUMP, libc::MADV_DONTFORK] {
                if libc::madvise(at, page(), advice) != 0 {
                    return Err(Error::last_os_error());
                }
            }
            Ok(key)
        }
    }

    /// A copy of `bytes`, which stay the caller's to wipe.
    pub fn of(bytes: &[u8; LEN]) -> Result<Key> {
        let mut key = Key::empty()?;
        key.bytes_mut().copy_from_slice(bytes);
        Ok(key)
    }

    pub fn bytes(&self) -> &[u8; LEN] {
        // SAFETY: the page lives as long as this value.
        unsafe { self.0.as_ref() }
    }

    pub fn bytes_mut(&mut self) -> &mut [u8; LEN] {
        // SAFETY: as above, and `&mut self` is the only access.
        unsafe { self.0.as_mut() }
    }

    /// Whether both are the same key, in a time that doesn't tell where they differ.
    pub fn same(&self, other: &Key) -> bool {
        self.bytes().iter().zip(other.bytes()).fold(0, |all, (a, b)| all | (a ^ b)) == 0
    }
}

impl Drop for Key {
    fn drop(&mut self) {
        self.bytes_mut().zeroize();
        // SAFETY: mapped in `empty` with this length, and not used after.
        unsafe {
            libc::munmap(self.0.as_ptr().cast(), page());
        }
    }
}

/// For the start of a process that will hold a key: it leaves no core dump, and no other process of its account may trace
/// it or read its memory. A program it starts begins without this.
pub fn harden() -> Result<()> {
    // SAFETY: plain system calls about this process.
    unsafe {
        if libc::setrlimit(libc::RLIMIT_CORE, &libc::rlimit { rlim_cur: 0, rlim_max: 0 }) != 0 {
            return Err(Error::last_os_error());
        }
        #[cfg(target_os = "linux")]
        if libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) != 0 {
            return Err(Error::last_os_error());
        }
        #[cfg(target_os = "macos")]
        if libc::ptrace(libc::PT_DENY_ATTACH, 0, std::ptr::null_mut(), 0) != 0 {
            return Err(Error::last_os_error());
        }
    }
    Ok(())
}

/// Sends this process `signal` once the one that started it ends, however that ends: called at the start of a process
/// that may not outlive its parent. On Linux the parent asks the kernel for this before the program begins
/// (`PR_SET_PDEATHSIG`), which macOS doesn't have.
#[cfg(target_os = "linux")]
pub fn end_with_parent(_signal: libc::c_int) -> Result<()> {
    Ok(())
}

#[cfg(not(target_os = "linux"))]
pub fn end_with_parent(signal: libc::c_int) -> Result<()> {
    // SAFETY: plain system calls about this process and its parent, with structures that outlive them.
    unsafe {
        let parent = libc::getppid();
        let queue = libc::kqueue();
        if queue < 0 || libc::fcntl(queue, libc::F_SETFD, libc::FD_CLOEXEC) < 0 {
            return Err(Error::last_os_error());
        }
        let mut exits: libc::kevent = std::mem::zeroed();
        (exits.ident, exits.filter, exits.flags, exits.fflags) = (parent as usize, libc::EVFILT_PROC, libc::EV_ADD, libc::NOTE_EXIT);
        let watched = libc::kevent(queue, &exits, 1, std::ptr::null_mut(), 0, std::ptr::null()) == 0;
        // It ended before it was watched: then another process is the parent now.
        if !watched || libc::getppid() != parent {
            libc::raise(signal);
            return Ok(());
        }
        std::thread::Builder::new().name("parent".into()).stack_size(64 << 10).spawn(move || {
            // Signals are for the thread that waits for them.
            let mut all: libc::sigset_t = std::mem::zeroed();
            libc::sigfillset(&mut all);
            libc::pthread_sigmask(libc::SIG_SETMASK, &all, std::ptr::null_mut());
            let mut ended: libc::kevent = std::mem::zeroed();
            while libc::kevent(queue, std::ptr::null(), 0, &mut ended, 1, std::ptr::null()) != 1 {}
            libc::kill(libc::getpid(), signal);
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_compares_and_is_locked_in_memory() {
        let key = Key::of(&[7; LEN]).unwrap();
        assert!(key.same(&Key::of(&[7; LEN]).unwrap()));
        let mut other = [7; LEN];
        other[31] = 8;
        assert!(!key.same(&Key::of(&other).unwrap()) && !key.same(&Key::empty().unwrap()));
        #[cfg(target_os = "linux")]
        {
            // What the kernel says about the page: locked (lo), not dumped (dd), not copied into a child (dc).
            let at = format!("{:x}-", key.bytes().as_ptr() as usize);
            let maps = std::fs::read_to_string("/proc/self/smaps").unwrap();
            let flags = maps.split(&at).nth(1).and_then(|rest| rest.lines().find(|line| line.starts_with("VmFlags"))).unwrap();
            assert!([" lo", " dd", " dc"].iter().all(|flag| flags.contains(flag)), "{flags}");
        }
    }
}
