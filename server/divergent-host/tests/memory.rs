//! The space key is in this process's memory once, on its own page, whatever was done with it. A process of its own, so
//! that no other test has the key too.
#![cfg(target_os = "linux")]

use std::os::unix::fs::FileExt;

use divergent_host::files::{Files, Open, Root};
use divergent_host::sealed::Space;
use divergent_key::Key;

/// Where in this process's memory `key` stands.
fn places(key: &Key) -> Vec<String> {
    let memory = std::fs::File::open("/proc/self/mem").unwrap();
    let mut found = Vec::new();
    // Read through one buffer, which is wiped after each use: a copy the search made would be found too.
    let mut buffer = vec![0u8; 1 << 20];
    let own = buffer.as_ptr() as u64..buffer.as_ptr() as u64 + buffer.len() as u64;
    for line in std::fs::read_to_string("/proc/self/maps").unwrap().lines() {
        let mut parts = line.split_whitespace();
        let (range, mode) = (parts.next().unwrap(), parts.next().unwrap());
        if !mode.starts_with("rw") {
            continue;
        }
        let (start, end) = range.split_once('-').map(|(a, b)| (u64::from_str_radix(a, 16).unwrap(), u64::from_str_radix(b, 16).unwrap())).unwrap();
        let mut at = start;
        while at < end {
            let length = buffer.len().min((end - at) as usize);
            let Ok(read) = memory.read_at(&mut buffer[..length], at) else { break };
            for i in 0..read.saturating_sub(31) {
                if buffer[i] == key.bytes()[0] && buffer[i..i + 32] == key.bytes()[..] && !own.contains(&(at + i as u64)) {
                    found.push(format!("{:x} in {}", at + i as u64, parts.clone().last().unwrap_or("memory of its own")));
                }
            }
            buffer.fill(0);
            // Overlapping, for a key across two pieces.
            at += if read < 64 { read.max(1) as u64 } else { read as u64 - 31 };
            if read < length || at + 31 >= end {
                break;
            }
        }
    }
    found
}

#[test]
fn the_space_key_is_in_memory_once() {
    let dir = std::env::temp_dir().join(format!("divergent-memory-{}", std::process::id()));
    let fresh = || {
        let mut key = Key::empty().unwrap();
        getrandom::fill(key.bytes_mut()).unwrap();
        key
    };
    let first = fresh();
    assert_eq!(places(&first).len(), 1);
    let space = Space::open(&dir, Key::of(first.bytes()).unwrap()).unwrap();
    for n in 0..50 {
        space.write(Root::Vault, &format!("notes/{n}.md"), &vec![b'x'; n * 1000]).unwrap();
        space.read(Root::Vault, &format!("notes/{}.md", n / 2)).unwrap().unwrap();
    }
    space.open_store("store/runtime.sqlite", Open::Write).unwrap().execute_batch("CREATE TABLE t (x)").unwrap();
    let found = places(&first);
    assert_eq!(found.len(), 2, "{found:?}");
    let second = fresh();
    space.rekey(Key::of(second.bytes()).unwrap()).unwrap();
    let found = places(&second);
    assert_eq!(found.len(), 2, "{found:?}");
    // The one that was replaced is gone but for the test's own.
    let found = places(&first);
    assert_eq!(found.len(), 1, "{found:?}");
    drop(space);
    assert_eq!(places(&second).len(), 1);
    std::fs::remove_dir_all(&dir).unwrap();
}
