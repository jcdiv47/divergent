//! Runs the relay: `divergent-relay [--listen <address>] [--data <folder>]`, and `divergent-relay token` to show the
//! relay token you copy into **Settings → Devices** on each device. It serves plain HTTP; put it behind a server that
//! terminates TLS for its host name, since links are `https://<relay>/k/<id>`.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use base64::Engine;
use divergent_relay::{Mailbox, Relay, now, router};

fn usage() -> ! {
    eprintln!("usage: divergent-relay [--listen 127.0.0.1:8470] [--data <folder>] [token]");
    std::process::exit(2)
}

/// The relay token, made on first run and kept in the data folder, readable only by its owner.
fn token(data: &std::path::Path) -> std::io::Result<String> {
    let path = data.join("token");
    if let Ok(token) = std::fs::read_to_string(&path) {
        return Ok(token.trim().to_owned());
    }
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|e| std::io::Error::other(e.to_string()))?;
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(bytes);
    std::fs::create_dir_all(data)?;
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&path)?.write_all(token.as_bytes())?;
    }
    #[cfg(not(unix))]
    std::fs::write(&path, &token)?;
    Ok(token)
}

#[tokio::main]
async fn main() -> std::io::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let mut listen = "127.0.0.1:8470".to_owned();
    let mut data = PathBuf::from("divergent-relay-data");
    let mut show_token = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--listen" => listen = args.next().unwrap_or_else(|| usage()),
            "--data" => data = PathBuf::from(args.next().unwrap_or_else(|| usage())),
            "token" => show_token = true,
            _ => usage(),
        }
    }
    let token = token(&data)?;
    if show_token {
        println!("{token}");
        return Ok(());
    }
    let mailbox = Mailbox::open(data.join("kits"))?;
    let relay = Arc::new(Relay { mailbox: Mutex::new(mailbox), token, clock: Box::new(now) });
    {
        let relay = relay.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_secs(60)).await;
                relay.mailbox.lock().unwrap().sweep(now());
            }
        });
    }
    let listener = tokio::net::TcpListener::bind(&listen).await?;
    log::info!("divergent-relay listening on {listen}; `divergent-relay --data {} token` shows the relay token", data.display());
    axum::serve(listener, router(relay)).with_graceful_shutdown(async {
        let _ = tokio::signal::ctrl_c().await;
    })
    .await
}
