//! The space's end of the manager's socket (docs/architecture/server.md "What runs"). A fixed set of messages goes over
//! it, one JSON object per line, and none carries what the person or their bots say. A webhook goes over as it came.
//!
//! From the space: `space` (which it is), `health`, `relay-keys`, and how the first device's pairing goes (`pair-code`,
//! `pair-joined`, `pair-ended`), `devices-removed` after a reset, `restored` or `restore-failed`, `erased` or `erase-failed`, and `webhook-answer`. From the manager: `tunnel`, `pair-first`, `reset`,
//! `pair-cancel`, `back-up`, `restore`, `erase`, `home` (what the space may reach, and the connections shared with it, with their
//! secrets), `webhooks` and `webhook`. An archive goes over a connection of its own, encrypted as it is. The manager may be away: the
//! space goes on without it, and says again where things are when it is back.

use std::io::Write;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};

use crate::Event;
use crate::lines::Lines;

pub enum FromManager {
    Connected,
    Said(Value),
}

pub struct Link {
    stream: Mutex<Option<UnixStream>>,
    pub socket: PathBuf,
    pub id: String,
}

impl Link {
    pub fn start(socket: PathBuf, id: String, events: SyncSender<Event>) -> Arc<Link> {
        let link = Arc::new(Link { stream: Mutex::new(None), socket: socket.clone(), id: id.clone() });
        let kept = link.clone();
        std::thread::spawn(move || {
            loop {
                if let Ok(mut stream) = UnixStream::connect(&socket)
                    && stream.set_write_timeout(Some(Duration::from_secs(5))).is_ok()
                    && let Ok(input) = stream.try_clone()
                    // Before anybody else can say something here: the manager takes whoever begins otherwise for a stranger.
                    && stream.write_all(format!("{}\n", json!({ "type": "space", "id": id })).as_bytes()).is_ok()
                {
                    *kept.stream.lock().unwrap() = Some(stream);
                    if events.send(Event::Manager(FromManager::Connected)).is_err() {
                        return;
                    }
                    let mut lines = Lines::new(input);
                    while let Some(line) = lines.next() {
                        if let Ok(message) = serde_json::from_slice(&line)
                            && events.send(Event::Manager(FromManager::Said(message))).is_err()
                        {
                            return;
                        }
                    }
                    *kept.stream.lock().unwrap() = None;
                }
                std::thread::sleep(Duration::from_secs(1));
            }
        });
        link
    }

    /// Lost when the manager isn't there: it asks for nothing twice, and hears where things are when it comes.
    pub fn say(&self, message: &Value) {
        self.reaches(message);
    }

    /// Says it, and resolves whether the manager was there for it.
    pub fn reaches(&self, message: &Value) -> bool {
        let mut stream = self.stream.lock().unwrap();
        if let Some(to) = stream.as_mut()
            && to.write_all(format!("{message}\n").as_bytes()).is_err()
        {
            *stream = None;
        }
        stream.is_some()
    }
}
