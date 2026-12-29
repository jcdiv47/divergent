//! Runs the relay: `divergent-relay [--listen <address>] [--data <folder>] [--derp-host <host> [--derp-port <port>]
//! [--stun-port <port>] | --derp-region <file>]`, and `divergent-relay token` to show the relay token you copy into **Settings → Devices** on
//! each device. It serves plain HTTP; put it behind a server that terminates TLS for its host name, since links are
//! `https://<relay>/k/<id>`. `--derp-host` names where Tailscale's `derper` runs beside it, which this relay admits
//! keys for: start `derper` with `--verify-client-url=http://127.0.0.1:<port>/derp/admit
//! --verify-client-url-fail-open=false`. `--derp-region` instead names a DERP region this relay doesn't run, one region
//! of Tailscale's DERP map in its JSON form; that server's operator decides which keys it admits.
//!
//! `--apns-key <file.p8> --apns-key-id <ID> --apns-team <ID>` has it hand notifications for iPhones and iPads to Apple,
//! which takes them only with a key of the app's publisher.

use std::path::PathBuf;
use std::sync::Arc;

use base64::Engine;
use divergent_relay::{Mailbox, Relay, now, router};

fn usage() -> ! {
    eprintln!("usage: divergent-relay [--listen 127.0.0.1:8470] [--data <folder>] [--derp-host <host>] [--derp-port 443] [--stun-port 3478|0] [--derp-region <file>] [--apns-key <file.p8> --apns-key-id <ID> --apns-team <ID>] [token]");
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
    let mut derp_host: Option<String> = None;
    let mut derp_port: u16 = 443;
    let mut stun_port: Option<u16> = Some(3478);
    let mut derp_region: Option<PathBuf> = None;
    let (mut apns_key, mut apns_key_id, mut apns_team) = (None::<PathBuf>, None::<String>, None::<String>);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--listen" => listen = args.next().unwrap_or_else(|| usage()),
            "--data" => data = PathBuf::from(args.next().unwrap_or_else(|| usage())),
            "--derp-host" => derp_host = Some(args.next().unwrap_or_else(|| usage())),
            "--derp-port" => derp_port = args.next().and_then(|p| p.parse().ok()).unwrap_or_else(|| usage()),
            "--stun-port" => stun_port = args.next().and_then(|p| p.parse::<u16>().ok()).map(|p| Some(p).filter(|p| *p != 0)).unwrap_or_else(|| usage()),
            "--derp-region" => derp_region = Some(PathBuf::from(args.next().unwrap_or_else(|| usage()))),
            "--apns-key" => apns_key = Some(PathBuf::from(args.next().unwrap_or_else(|| usage()))),
            "--apns-key-id" => apns_key_id = Some(args.next().unwrap_or_else(|| usage())),
            "--apns-team" => apns_team = Some(args.next().unwrap_or_else(|| usage())),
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
    let derp = match (derp_host, derp_region) {
        (Some(_), Some(_)) => usage(),
        (Some(host), None) => Some(divergent_relay::tunnel::Derp::Own { host, port: derp_port, stun_port }),
        (None, Some(file)) => {
            let region = std::fs::read_to_string(&file).and_then(|text| serde_json::from_str(&text).map_err(std::io::Error::other))?;
            let derp = divergent_relay::tunnel::Derp::borrowed(region).map_err(std::io::Error::other)?;
            log::warn!("devices connect through a DERP region this relay doesn't run; its operator decides which keys it admits");
            Some(derp)
        }
        (None, None) => None,
    };
    let tunnel = divergent_relay::tunnel::Tunnel::new(derp, Some(data.join("tunnel-keys.json")));
    let mut push = divergent_relay::push::Push::open(data.join("push.json"));
    push.apple = match (apns_key, apns_key_id, apns_team) {
        (Some(file), Some(id), Some(team)) => {
            let apple = std::fs::read_to_string(&file).and_then(|pem| divergent_relay::apple::Apple::new(&pem, &id, &team).map_err(std::io::Error::other));
            Some(Arc::new(apple.map_err(|error| std::io::Error::other(format!("{}: {error}", file.display())))?))
        }
        (None, None, None) => None,
        _ => usage(),
    };
    let relay = Arc::new(Relay { tunnel, push: Arc::new(push), ..Relay::new(mailbox, token, Box::new(now)) });
    {
        let relay = relay.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_secs(60)).await;
                relay.mailbox.lock().unwrap().sweep(now());
                relay.push.sweep(now());
            }
        });
    }
    let listener = tokio::net::TcpListener::bind(&listen).await?;
    log::info!("divergent-relay listening on {listen}; `divergent-relay --data {} token` shows the relay token", data.display());
    axum::serve(listener, router(relay).into_make_service_with_connect_info::<std::net::SocketAddr>()).with_graceful_shutdown(async {
        let _ = tokio::signal::ctrl_c().await;
    })
    .await
}
