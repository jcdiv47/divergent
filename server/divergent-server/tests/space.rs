//! The server as it runs: a process of its own on a folder, spoken to over its input and output.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;

use serde_json::{Value, json};

struct Server {
    child: Child,
    said: Receiver<Value>,
}

impl Server {
    fn open(data: &Path) -> Server {
        let mut child = command(data).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
        let (sender, said) = channel();
        let out = BufReader::new(child.stdout.take().unwrap());
        std::thread::spawn(move || out.lines().map_while(Result::ok).for_each(|line| drop(sender.send(serde_json::from_str(&line).unwrap()))));
        let server = Server { child, said };
        server.next(|message| message["type"] == "ready");
        server
    }

    fn next(&self, wanted: impl Fn(&Value) -> bool) -> Value {
        loop {
            let message = self.said.recv_timeout(Duration::from_secs(20)).expect("the server went silent");
            assert!(message["type"] != "fatal" && message["type"] != "unhandled-rejection", "{message}");
            if wanted(&message) {
                return message;
            }
        }
    }

    fn ask(&mut self, id: &str, mut message: Value) -> Value {
        message["requestId"] = json!(id);
        writeln!(self.child.stdin.as_mut().unwrap(), "{message}").unwrap();
        let reply = self.next(|message| message["type"] == "reply" && message["requestId"] == id);
        assert_eq!(reply["ok"], true, "{reply}");
        reply
    }
}

impl Drop for Server {
    /// SIGKILL, as a crash: every test that opens the folder again also checks what that leaves.
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn command(data: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_divergent-server"));
    command.arg("--data").arg(data);
    // Whatever keys the machine's own environment has stay out of the tests.
    for service in ["OPENAI", "OPENROUTER", "DEEPSEEK", "BRAVE", "AMAP"] {
        command.env_remove(format!("{service}_API_KEY"));
    }
    command
}

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("divergent-server-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn a_space_opens_without_an_app_and_keeps_what_it_was_told_when_killed() {
    let data = folder("space");
    let mut server = Server::open(&data);
    writeln!(server.child.stdin.as_mut().unwrap(), "{}", json!({ "type": "hello" })).unwrap();
    let state = server.next(|message| message["type"] == "state");
    assert_eq!(state["bots"][0]["name"], "Jarvis");
    server.ask("save", json!({ "type": "note-save", "botId": "jarvis", "title": "Kyoto", "body": "Book the ryokan" }));
    drop(server);
    let mut again = Server::open(&data);
    let notes = again.ask("read", json!({ "type": "notes", "botId": "jarvis" }));
    assert!(notes.to_string().contains("Book the ryokan"), "{notes}");
    drop(again);
    std::fs::remove_dir_all(&data).unwrap();
}

#[test]
fn a_space_has_one_writer() {
    let data = folder("writer");
    let first = Server::open(&data);
    let second = command(&data).stdin(Stdio::null()).output().unwrap();
    assert_eq!(second.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&second.stderr).contains("Another divergent-server"));
    drop(first);
    drop(Server::open(&data));
    std::fs::remove_dir_all(&data).unwrap();
}

#[test]
fn a_folder_with_something_else_in_it_is_left_alone() {
    let data = folder("other");
    std::fs::create_dir_all(data.join("tenants/me")).unwrap();
    let refused = command(&data).stdin(Stdio::null()).output().unwrap();
    assert_eq!(refused.status.code(), Some(2));
    assert_eq!(std::fs::read_dir(&data).unwrap().count(), 1);
    std::fs::remove_dir_all(&data).unwrap();
}
