//! Handing sealed notifications to Apple's push service (docs/architecture/devices.md "Notifications"). Apple takes them
//! only with a key of the app's publisher, so a relay without one leaves an iPhone's for when its app is open.
//!
//! Apple gets the sealed bytes, a text that says nothing, and what tells one item from another without naming it.

use std::sync::Mutex;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use p256::ecdsa::signature::Signer;
use p256::ecdsa::{Signature, SigningKey};
use p256::pkcs8::DecodePrivateKey;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const PRODUCTION: &str = "https://api.push.apple.com";
const SANDBOX: &str = "https://api.sandbox.push.apple.com";
/// Apple refuses a larger one.
const MOST: usize = 4096;
/// A token is good for an hour, and Apple refuses more than one new one in 20 minutes.
const RENEWED_AFTER: u64 = 45 * 60;
const PATIENCE: Duration = Duration::from_secs(15);
/// How often one is tried when Apple can't take it now.
const TRIES: u32 = 4;

/// Where Apple reaches a device's app.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Target {
    pub token: String,
    /// The app's bundle identifier.
    pub topic: String,
    /// The app is a development build, which another service of Apple's serves.
    pub sandbox: bool,
}

impl Target {
    pub fn read(value: &Value) -> Option<Target> {
        let (token, topic) = (value["token"].as_str()?, value["topic"].as_str()?);
        let token_ok = (32..=200).contains(&token.len()) && token.bytes().all(|b| b.is_ascii_hexdigit());
        let topic_ok = (1..=155).contains(&topic.len()) && topic.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-');
        (token_ok && topic_ok).then(|| Target { token: token.to_ascii_lowercase(), topic: topic.into(), sandbox: value["sandbox"] == true })
    }

    pub fn kept(&self) -> Value {
        json!({ "token": self.token, "topic": self.topic, "sandbox": self.sandbox })
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Sent {
    Taken,
    /// The app is gone from the device, or the token was never one of it.
    Gone,
    Failed,
}

pub struct Apple {
    key: SigningKey,
    key_id: String,
    team: String,
    /// The token in use, and when it was made.
    token: Mutex<Option<(String, u64)>>,
    client: reqwest::Client,
    /// Stands in for Apple's service in tests.
    instead: Option<String>,
}

impl Apple {
    /// `pem` is the text of the `.p8` file Apple gives out for the key.
    pub fn new(pem: &str, key_id: &str, team: &str) -> Result<Apple, String> {
        let name_ok = |name: &str| name.len() == 10 && name.bytes().all(|b| b.is_ascii_alphanumeric());
        if !name_ok(key_id) || !name_ok(team) {
            return Err("the IDs of Apple's key and team have ten letters and digits each".into());
        }
        let key = SigningKey::from_pkcs8_pem(pem.trim()).map_err(|_| "that isn't a push key of Apple's (.p8)")?;
        let client = reqwest::Client::builder().redirect(reqwest::redirect::Policy::none()).timeout(PATIENCE).build().map_err(|e| e.to_string())?;
        Ok(Apple { key, key_id: key_id.into(), team: team.into(), token: Mutex::default(), client, instead: None })
    }

    #[cfg(test)]
    pub fn at(mut self, url: String) -> Apple {
        self.instead = Some(url);
        self
    }

    fn token(&self, now: u64) -> String {
        let mut kept = self.token.lock().unwrap();
        if let Some((token, made)) = &*kept
            && now < made + RENEWED_AFTER
        {
            return token.clone();
        }
        let part = |value: Value| URL_SAFE_NO_PAD.encode(value.to_string());
        let body = format!("{}.{}", part(json!({ "alg": "ES256", "kid": self.key_id })), part(json!({ "iss": self.team, "iat": now })));
        let signature: Signature = self.key.sign(body.as_bytes());
        let token = format!("{body}.{}", URL_SAFE_NO_PAD.encode(signature.to_bytes()));
        *kept = Some((token.clone(), now));
        token
    }

    /// Brings one to the device. `expires` is when it is no longer worth showing.
    pub async fn send(&self, to: &Target, item: &str, sealed: &[u8], now: u64, expires: u64) -> Sent {
        let base = self.instead.as_deref().unwrap_or(if to.sandbox { SANDBOX } else { PRODUCTION });
        let body = payload(sealed);
        let mut wait = Duration::from_secs(1);
        for tried in 1..=TRIES {
            let asked = self
                .client
                .post(format!("{base}/3/device/{}", to.token))
                .bearer_auth(self.token(now))
                .header("apns-topic", &to.topic)
                .header("apns-push-type", "alert")
                .header("apns-priority", "10")
                .header("apns-expiration", expires.to_string())
                .header("apns-collapse-id", collapse(&to.token, item))
                .body(body.clone());
            let again = match asked.send().await {
                Ok(answer) => {
                    let status = answer.status();
                    if status.is_success() {
                        return Sent::Taken;
                    }
                    let said: Value = answer.text().await.ok().and_then(|text| serde_json::from_str(&text).ok()).unwrap_or_default();
                    let reason = said["reason"].as_str().unwrap_or_default();
                    if status == 410 || matches!(reason, "BadDeviceToken" | "DeviceTokenNotForTopic" | "Unregistered") {
                        return Sent::Gone;
                    }
                    log::warn!("Apple didn't take a notification: {status} {reason}");
                    if reason == "ExpiredProviderToken" {
                        *self.token.lock().unwrap() = None;
                    }
                    status == 429 || status.is_server_error() || reason == "ExpiredProviderToken"
                }
                Err(error) => {
                    // Without the address, which has the device's token in it.
                    log::warn!("Apple's push service can't be reached: {}", error.without_url());
                    true
                }
            };
            if !again || tried == TRIES {
                break;
            }
            tokio::time::sleep(wait).await;
            wait *= 4;
        }
        Sent::Failed
    }
}

/// What Apple is given. The extension on the device puts the sealed text in the place of this one.
fn payload(sealed: &[u8]) -> String {
    let aps = json!({ "alert": { "title": "Divergent", "body": "Open Divergent to see what's new." }, "mutable-content": 1, "sound": "default" });
    let whole = json!({ "aps": aps, "sealed": STANDARD.encode(sealed) }).to_string();
    // Better one that says only that there is something than none.
    if whole.len() <= MOST { whole } else { json!({ "aps": aps }).to_string() }
}

/// The same for the same item of a device, so that a newer one takes the place of the one before.
fn collapse(token: &str, item: &str) -> String {
    Sha256::digest(format!("{token}\n{item}")).iter().take(16).map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use axum::extract::{Path, State};
    use axum::http::{HeaderMap, StatusCode};
    use p256::ecdsa::signature::Verifier;
    use p256::pkcs8::EncodePrivateKey;
    use std::sync::Arc;
    use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

    pub const TOKEN: &str = "00aa00aa00aa00aa00aa00aa00aa00aa00aa00aa00aa00aa00aa00aa00aa00aa";

    pub fn target() -> Target {
        Target { token: TOKEN.into(), topic: "dev.divergent.app".into(), sandbox: false }
    }

    pub struct Request {
        pub token: String,
        pub headers: HeaderMap,
        pub body: Value,
    }

    struct Service {
        said: UnboundedSender<Request>,
        answers: Mutex<Vec<(u16, &'static str)>>,
    }

    async fn device(State(service): State<Arc<Service>>, Path(token): Path<String>, headers: HeaderMap, body: String) -> (StatusCode, String) {
        let _ = service.said.send(Request { token, headers, body: serde_json::from_str(&body).unwrap() });
        let (status, reason) = service.answers.lock().unwrap().pop().unwrap_or((200, ""));
        (StatusCode::from_u16(status).unwrap(), json!({ "reason": reason }).to_string())
    }

    fn key() -> SigningKey {
        SigningKey::from_slice(&[7; 32]).unwrap()
    }

    /// Stands in for Apple's service, and gives these answers, the last first, before it takes everything.
    pub async fn service(answers: Vec<(u16, &'static str)>) -> (Apple, UnboundedReceiver<Request>) {
        let (said, hears) = unbounded_channel();
        let app = axum::Router::new().route("/3/device/{token}", axum::routing::post(device)).with_state(Arc::new(Service { said, answers: Mutex::new(answers) }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let pem = key().to_pkcs8_pem(Default::default()).unwrap();
        (Apple::new(&pem, "KEYKEYKEY1", "TEAMTEAM12").unwrap().at(url), hears)
    }

    #[tokio::test]
    async fn apple_gets_the_sealed_text_and_nothing_of_what_it_is_about() {
        let (apple, mut hears) = service(vec![]).await;
        assert_eq!(apple.send(&target(), "seen-jarvis", b"sealed", 1000, 2000).await, Sent::Taken);
        let request = hears.recv().await.unwrap();
        assert_eq!((request.token.as_str(), request.body["sealed"].as_str()), (TOKEN, Some(STANDARD.encode("sealed").as_str())));
        assert_eq!(request.body["aps"]["mutable-content"], 1);
        let header = |name: &str| request.headers[name].to_str().unwrap().to_owned();
        assert_eq!((header("apns-topic"), header("apns-push-type"), header("apns-expiration")), ("dev.divergent.app".into(), "alert".into(), "2000".into()));
        assert!(!format!("{:?}{}", request.headers, request.body).contains("jarvis"));

        // It is signed as Apple wants it.
        let bearer = header("authorization");
        let (body, signature) = bearer.strip_prefix("Bearer ").unwrap().rsplit_once('.').unwrap();
        let signature = Signature::from_slice(&URL_SAFE_NO_PAD.decode(signature).unwrap()).unwrap();
        key().verifying_key().verify(body.as_bytes(), &signature).unwrap();
        let parts: Vec<Value> = body.split('.').map(|part| serde_json::from_slice(&URL_SAFE_NO_PAD.decode(part).unwrap()).unwrap()).collect();
        assert_eq!(parts, [json!({ "alg": "ES256", "kid": "KEYKEYKEY1" }), json!({ "iss": "TEAMTEAM12", "iat": 1000 })]);
        // The same one for a while, then another.
        assert_eq!(apple.token(1000 + RENEWED_AFTER - 1), apple.token(1000));
        assert_ne!(apple.token(1000 + RENEWED_AFTER), format!("{body}.x"));
        assert_eq!(apple.token.lock().unwrap().as_ref().unwrap().1, 1000 + RENEWED_AFTER);
    }

    #[tokio::test]
    async fn it_is_tried_again_only_when_that_can_help() {
        let (apple, mut hears) = service(vec![(503, "ServiceUnavailable")]).await;
        assert_eq!(apple.send(&target(), "a", b"x", 0, 1).await, Sent::Taken);
        assert!(hears.try_recv().is_ok() && hears.try_recv().is_ok() && hears.try_recv().is_err());
        for (answer, sent) in [((410, "Unregistered"), Sent::Gone), ((400, "BadDeviceToken"), Sent::Gone), ((403, "InvalidProviderToken"), Sent::Failed)] {
            let (apple, mut hears) = service(vec![answer]).await;
            assert_eq!(apple.send(&target(), "a", b"x", 0, 1).await, sent);
            assert!(hears.try_recv().is_ok() && hears.try_recv().is_err());
        }
    }

    #[test]
    fn one_too_large_for_apple_says_only_that_there_is_something() {
        assert!(payload(&[1; 2850]).contains("sealed\":\""));
        let large = payload(&[1; crate::push::MAX_SEALED]);
        assert!(large.len() < 200 && large.contains("mutable-content"), "{large}");
        assert_eq!(collapse("t", "a").len(), 32);
        assert!(collapse("t", "a") != collapse("t", "b") && collapse("t", "a") != collapse("u", "a"));
    }

    #[test]
    fn only_what_can_be_a_target_or_a_key_is_taken() {
        assert_eq!(Target::read(&target().kept()), Some(target()));
        for bad in [json!({}), json!({ "token": "../x", "topic": "a" }), json!({ "token": TOKEN, "topic": "a b" }), json!({ "token": TOKEN })] {
            assert_eq!(Target::read(&bad), None);
        }
        let pem = key().to_pkcs8_pem(Default::default()).unwrap();
        assert!(Apple::new("no key", "KEYKEYKEY1", "TEAMTEAM12").is_err() && Apple::new(&pem, "short", "TEAMTEAM12").is_err());
    }
}
