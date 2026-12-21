//! Setup kits: a sealed, prefilled setup sent as a link or QR code (docs/architecture/setup-kits.md).

pub mod format;
pub mod seal;
pub mod custody;

/// The kit being made and the kit being applied on this device.
pub fn custody() -> std::sync::MutexGuard<'static, custody::Custody> {
    static CUSTODY: std::sync::OnceLock<std::sync::Mutex<custody::Custody>> = std::sync::OnceLock::new();
    CUSTODY.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}
pub mod qr;
pub mod relay;

use serde_json::{Value, json};

/// How long a kit may wait to be claimed: one, three (the default) or seven days.
pub const EXPIRIES: &[u32] = &[1, 3, 7];

/// Create Link (after device authentication): seals the kit the UI built with the keys typed for it, puts it on the
/// relay, and remembers it in the kit list. Resolves `{ id, link, appLink, pin, expiresAt, name }`, shown once.
pub async fn create(client: &relay::Client, relay_address: &str, kit_json: &str, days: u32) -> Result<Value, String> {
    if !EXPIRIES.contains(&days) {
        return Err("A setup link expires after one, three or seven days.".into());
    }
    if relay::on_this_device(relay_address) {
        return Err("Your relay runs on this Mac, so other devices can't open a setup link from it. Use a relay they can reach.".into());
    }
    let (sealed, redacted) = custody().seal(kit_json)?;
    let link = seal::Link::new(relay_address, &sealed.id, &sealed.secret)?;
    let expires_at = client.upload(&sealed.id, sealed.blob, u64::from(days) * 86_400).await?;
    custody().forget_draft(None);
    let name = redacted.get("name").and_then(Value::as_str).unwrap_or("Setup kit").to_owned();
    if let Err(error) = relay::remember(&sealed.id, &link.relay, &name, expires_at) {
        log::warn!("the kit list wasn't saved: {error}");
    }
    Ok(json!({
        "id": sealed.id,
        "link": link.web().as_str(),
        "appLink": link.app().as_str(),
        "pin": sealed.pin.as_ref().map(|p| p.as_str()),
        "expiresAt": expires_at,
        "name": name,
    }))
}

/// Fetches a kit from the relay its link names, once, and keeps it in Rust. Resolves `{ needsPin }`.
pub async fn claim(link_text: &str, client: Option<relay::Client>) -> Result<Value, String> {
    let link = seal::Link::parse(link_text)?;
    let client = client.unwrap_or_else(|| relay::Client::for_relay(&link.relay, None));
    let blob = client.claim(&link.id).await?;
    let needs_pin = custody().claimed(link, blob)?;
    Ok(json!({ "needsPin": needs_pin }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: &str = "sk-or-v1-0ddba11c0ffee0123456";

    /// A real relay on a loopback port.
    async fn relay() -> (String, std::sync::Arc<divergent_relay::Relay>) {
        let state = std::sync::Arc::new(divergent_relay::Relay::new(divergent_relay::Mailbox::in_memory(), "t0ken".into(), Box::new(divergent_relay::now)));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let app = divergent_relay::router(state.clone());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (base, state)
    }

    #[tokio::test]
    async fn a_kit_travels_through_the_relay_once_and_its_key_never_reaches_javascript() {
        let (base, _relay) = relay().await;
        let maker = relay::Client::with_base(base.clone(), Some("t0ken".into()));
        let kit = json!({ "format": "divergent.setup-kit", "version": 1, "name": "For Mum", "models": { "provider": "openrouter" } }).to_string();
        custody().draft_key("openrouter", KEY).unwrap();
        assert!(create(&maker, "relay.example.com", &kit, 2).await.unwrap_err().contains("one, three or seven"));
        // A wrong token keeps the draft, so the key needn't be typed again.
        let wrong = relay::Client::with_base(base.clone(), Some("nope".into()));
        assert!(create(&wrong, "relay.example.com", &kit, 3).await.unwrap_err().contains("token"));
        assert_eq!(custody().drafted(), vec!["openrouter"]);
        let made = create(&maker, "relay.example.com", &kit, 3).await.unwrap();
        assert!(custody().drafted().is_empty());
        assert!(!made.to_string().contains(KEY));
        let pin = made["pin"].as_str().unwrap().to_owned();
        let link = made["link"].as_str().unwrap().to_owned();
        assert!(link.starts_with("https://relay.example.com/k/"));

        // The recipient claims it (no token), and a second claim is refused.
        let recipient = || Some(relay::Client::with_base(base.clone(), None));
        assert_eq!(claim(&link, recipient()).await.unwrap(), json!({ "needsPin": true }));
        assert!(claim(&link, recipient()).await.unwrap_err().contains("already used"));

        let preview = custody().open(Some(&pin)).unwrap();
        assert!(!preview.to_string().contains(KEY));
        let digest = preview["digest"].as_str().unwrap().to_owned();
        let mut written = Vec::new();
        let applied = custody()
            .apply(&digest, |_| false, |p, k| {
                written.push((p.to_owned(), k.to_owned()));
                Ok(())
            })
            .unwrap();
        assert_eq!(written, vec![("openrouter".to_owned(), KEY.to_owned())]);
        assert!(!applied.message.to_string().contains(KEY));
        assert_eq!(maker.status(made["id"].as_str().unwrap()).await.unwrap().unwrap()["state"], "claimed");
    }
}
