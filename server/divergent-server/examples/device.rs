//! A device without an app, for tests and for trying a server out: it makes a tunnel key, or dials a space and carries
//! the client protocol between it and this process's input and output.
//!
//! - `device new <file>` writes a new private key there and says its public half, which `divergent-server tunnel add` takes.
//! - `device dial <file with the private key> <file with the space's address>`

use std::io::{BufRead, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::sync::Arc;
use std::time::Duration;

use divergent_tunnel::{Client, generate_keys};

/// The client protocol's port inside the tunnel.
const PORT: u16 = 7331;

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["new", file] => {
            let keys = generate_keys().unwrap();
            let mut to = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(file).unwrap();
            to.write_all(keys.private_key.as_bytes()).unwrap();
            println!("{}", keys.public_key);
        }
        ["dial", key, address] => {
            let read = |file: &str| std::fs::read_to_string(file).unwrap().trim().to_owned();
            let client = Client::new(&read(address), &read(key)).unwrap();
            let conn = match client.dial_tcp(PORT, Duration::from_secs(20)) {
                Ok(conn) => Arc::new(conn),
                Err(error) => {
                    eprintln!("the space can't be reached: {error}");
                    std::process::exit(1);
                }
            };
            eprintln!("connected");
            let out = conn.clone();
            std::thread::spawn(move || {
                for line in std::io::stdin().lock().lines().map_while(Result::ok) {
                    if out.write_all(format!("{line}\n").as_bytes()).is_err() {
                        break;
                    }
                }
            });
            let mut buffer = vec![0; 1 << 16];
            while let Ok(count @ 1..) = conn.read(&mut buffer) {
                let mut to = std::io::stdout().lock();
                if to.write_all(&buffer[..count]).and_then(|()| to.flush()).is_err() {
                    break;
                }
            }
            eprintln!("the space closed the tunnel");
        }
        _ => eprintln!("device new <file> | device dial <private key file> <address file>"),
    }
}
