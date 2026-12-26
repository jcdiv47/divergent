//! Reading messages, one per line. A line can hold the space key, so what was read is wiped when it was used.

use std::io::{ErrorKind, Read};

use zeroize::{Zeroize, Zeroizing};

/// The most a message may have (docs/architecture/server.md "Client protocol").
const LONGEST: usize = 1 << 20;

pub struct Lines<R> {
    input: R,
    /// What was read and not returned yet. It never grows, which would leave a copy behind.
    buffer: Zeroizing<Vec<u8>>,
    filled: usize,
    /// Inside a line that is too long, which is dropped to its end.
    dropping: bool,
}

impl<R: Read> Lines<R> {
    pub fn new(input: R) -> Self {
        Self { input, buffer: Zeroizing::new(vec![0; LONGEST + 1]), filled: 0, dropping: false }
    }

    /// What was read after the last line, for an input that goes on with something else than lines.
    #[cfg(feature = "tunnel")]
    pub fn rest(self) -> Vec<u8> {
        self.buffer[..self.filled].to_vec()
    }

    /// The next line that isn't empty; `None` at the end.
    pub fn next(&mut self) -> Option<Zeroizing<Vec<u8>>> {
        let mut looked = 0;
        loop {
            if let Some(end) = self.buffer[looked..self.filled].iter().position(|byte| *byte == b'\n').map(|at| looked + at) {
                let line = Zeroizing::new(self.buffer[..end].to_vec());
                self.buffer.copy_within(end + 1..self.filled, 0);
                let left = self.filled - end - 1;
                self.buffer[left..self.filled].zeroize();
                (self.filled, looked) = (left, 0);
                if !std::mem::take(&mut self.dropping) && !line.trim_ascii().is_empty() {
                    return Some(line);
                }
                continue;
            }
            looked = self.filled;
            if self.filled == self.buffer.len() {
                log::warn!("a message longer than 1 MiB was ignored");
                self.buffer.as_mut_slice().zeroize();
                (self.filled, looked, self.dropping) = (0, 0, true);
            }
            match self.input.read(&mut self.buffer[self.filled..]) {
                Ok(0) => return None,
                Ok(n) => self.filled += n,
                Err(error) if error.kind() == ErrorKind::Interrupted => {}
                Err(_) => return None,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gives its bytes a few at a time.
    struct Slowly<'a>(&'a [u8], usize);

    impl Read for Slowly<'_> {
        fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
            let n = self.1.min(self.0.len()).min(to.len());
            to[..n].copy_from_slice(&self.0[..n]);
            self.0 = &self.0[n..];
            Ok(n)
        }
    }

    #[test]
    fn lines_come_whole_and_nothing_of_them_stays() {
        let long = [vec![b'x'; LONGEST + 5], b"\nafter\n".to_vec()].concat();
        let text = [b"one\n\n  \ntwo and more\n".as_slice(), &long, b"no end"].concat();
        for step in [1, 7, 1 << 16] {
            let mut lines = Lines::new(Slowly(&text, step));
            let mut said = Vec::new();
            while let Some(line) = lines.next() {
                said.push(String::from_utf8(line.to_vec()).unwrap());
            }
            assert_eq!(said, ["one", "two and more", "after"]);
        }
        let mut lines = Lines::new(Slowly(b"secret\n", 100));
        lines.next();
        assert!(lines.buffer.iter().all(|byte| *byte == 0));
    }
}
