//! Signed webhooks (docs/architecture/routines.md "Event sources"). A delivery is `POST /hooks/<space>/<source>` with
//! `X-Delivery-ID` and `X-Signature: sha256=<hex>`, the HMAC-SHA256 of the source, a line feed, the delivery ID, a line feed
//! and the exact body, under the space's signing key. Bodies are UTF-8 JSON objects of at most 64 KiB.
//!
//! - **The server's part** ([`listen`]) is one listener on `127.0.0.1`. It reads a request and says whose it is, no more.
//! - **The space's part** ([`take`]) checks the signature with its own key, which never leaves it. Only a delivery that
//!   passes reaches the agent, which dedupes it by delivery ID and wakes matching routines.
//!
//! The agent answers through the binding `webhookReply(handle, json)`; deliveries reach it as
//! `__piHost.webhookEvent(handle, json)`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rquickjs::{Ctx, Function, Object};
use serde::{Deserialize, Serialize};
use serde_json::{Value as JsonValue, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::oneshot;

use super::{Host, call_js};

const KEY: &str = "private-webhook-key";
const BODY_LIMIT: usize = 64 * 1024;
const HEAD_LIMIT: usize = 8 * 1024;
/// How long a request may take to arrive, and how long the agent has to answer it.
const WITHIN: Duration = Duration::from_secs(10);
/// How many are served at once. Others wait for their turn.
const AT_ONCE: usize = 32;

static PENDING: Mutex<Option<HashMap<u32, oneshot::Sender<String>>>> = Mutex::new(None);
static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);

/// A request as it came: nothing in it was checked but its form.
#[derive(Serialize, Deserialize)]
pub struct Request {
    pub space: String,
    pub source: String,
    pub id: String,
    pub signature: String,
    pub body: String,
}

/// An HTTP status, and what is said with it.
pub type Answer = (u16, JsonValue);

pub fn refusal(status: u16, why: &str) -> Answer {
    (status, json!({ "error": why }))
}

/// HMAC-SHA256 (RFC 2104).
pub fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    let mut block = [0u8; 64];
    if key.len() > 64 {
        block[..32].copy_from_slice(&Sha256::digest(key));
    } else {
        block[..key.len()].copy_from_slice(key);
    }
    let mut inner = Sha256::new();
    inner.update(block.map(|b| b ^ 0x36));
    inner.update(message);
    let mut outer = Sha256::new();
    outer.update(block.map(|b| b ^ 0x5c));
    outer.update(inner.finalize());
    outer.finalize().into()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn constant_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Whether webhooks are on: they have a key.
pub fn is_on() -> bool {
    crate::secrets::private_get(KEY).is_some()
}

/// Turns them on with a new signing key, which is returned this once.
pub fn enable() -> Result<String, String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|e| e.to_string())?;
    let key = hex(&bytes);
    crate::secrets::private_set(KEY, &key)?;
    Ok(key)
}

/// Turns them off and deletes the key.
pub fn disable() -> Result<(), String> {
    crate::secrets::private_delete(KEY)
}

/// Listens until it is dropped.
pub struct Listener {
    port: u16,
    task: tokio::task::AbortHandle,
}

impl Listener {
    pub fn port(&self) -> u16 {
        self.port
    }
}

impl Drop for Listener {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Listens on `127.0.0.1:<port>` and hands each request on. Without an answer in time the sender is told to try again.
pub fn listen(port: u16, hand_on: impl Fn(Request) -> oneshot::Receiver<Answer> + Send + Sync + 'static) -> Result<Listener, String> {
    let listener = std::net::TcpListener::bind(("127.0.0.1", port)).map_err(|e| format!("Port {port} is in use or not allowed: {e}"))?;
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();
    let hand_on = Arc::new(hand_on);
    let task = super::runtime().spawn(async move {
        let Ok(listener) = tokio::net::TcpListener::from_std(listener) else { return };
        let turns = Arc::new(tokio::sync::Semaphore::new(AT_ONCE));
        loop {
            let Ok(turn) = turns.clone().acquire_owned().await else { return };
            let Ok((mut stream, _)) = listener.accept().await else {
                // Out of file descriptors, for example: not at once again.
                tokio::time::sleep(Duration::from_millis(100)).await;
                continue;
            };
            let hand_on = hand_on.clone();
            super::runtime().spawn(async move {
                let _turn = turn;
                let (status, body) = match tokio::time::timeout(WITHIN, read(&mut stream)).await {
                    Ok(Ok(request)) => match tokio::time::timeout(WITHIN + Duration::from_secs(2), hand_on(request)).await {
                        Ok(Ok(answer)) => answer,
                        _ => refusal(503, "nobody answered in time; send it again with the same delivery ID"),
                    },
                    Ok(Err(Some(refused))) => refused,
                    // It left, or never finished.
                    Ok(Err(None)) | Err(_) => return,
                };
                let _ = tokio::time::timeout(WITHIN, respond(&mut stream, status, body)).await;
            });
        }
    });
    Ok(Listener { port, task: task.abort_handle() })
}

async fn respond(stream: &mut tokio::net::TcpStream, status: u16, body: JsonValue) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        413 => "Payload Too Large",
        _ => "Service Unavailable",
    };
    let text = body.to_string();
    let response = format!("HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}", text.len());
    let _ = stream.write_all(response.as_bytes()).await;
    let _ = stream.shutdown().await;
    // What was refused may still be on its way. Closed over that, the connection is reset, and the sender never reads why.
    let (mut rest, mut left) = ([0; 4096], 1 << 20);
    while let Ok(Ok(count @ 1..)) = tokio::time::timeout(Duration::from_secs(1), stream.read(&mut rest)).await
        && left > count
    {
        left -= count;
    }
}

fn word(text: &str, most: usize, also: &str) -> bool {
    (1..=most).contains(&text.len()) && text.chars().all(|c| c.is_ascii_alphanumeric() || also.contains(c))
}

/// Reads one request. `None` when the sender left before it was whole.
async fn read(stream: &mut tokio::net::TcpStream) -> Result<Request, Option<Answer>> {
    let refuse = |status, why: &str| Err(Some(refusal(status, why)));
    let mut buffer = Vec::with_capacity(4096);
    let head_end = loop {
        let mut chunk = [0u8; 4096];
        match stream.read(&mut chunk).await {
            Ok(count @ 1..) => buffer.extend_from_slice(&chunk[..count]),
            _ => return Err(None),
        }
        if let Some(at) = buffer.windows(4).position(|w| w == b"\r\n\r\n") {
            break at;
        }
        if buffer.len() > HEAD_LIMIT {
            return refuse(400, "headers too large");
        }
    };
    let head = String::from_utf8_lossy(&buffer[..head_end]).into_owned();
    let mut lines = head.split("\r\n");
    let mut parts = lines.next().unwrap_or_default().split(' ');
    let (method, path) = (parts.next().unwrap_or_default(), parts.next().unwrap_or_default());
    let headers: HashMap<String, String> = lines.filter_map(|line| line.split_once(':').map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_owned()))).collect();
    if method != "POST" {
        return refuse(405, "use POST");
    }
    let Some((space, source)) = path.strip_prefix("/hooks/").and_then(|path| path.split_once('/')).filter(|(space, source)| word(space, 64, "") && word(source, 64, "_-")) else {
        return refuse(404, "post to /hooks/<space>/<source>; a source has 1\u{2013}64 letters, digits, underscores or hyphens");
    };
    let Some(id) = headers.get("x-delivery-id").filter(|id| word(id, 128, "_-.")) else {
        return refuse(400, "set X-Delivery-ID: up to 128 letters, digits, dots, underscores or hyphens");
    };
    let Some(length) = headers.get("content-length").and_then(|v| v.parse::<usize>().ok()) else {
        return refuse(400, "set Content-Length");
    };
    if length > BODY_LIMIT {
        return refuse(413, "the body is larger than 64 KiB");
    }
    let mut body = buffer[head_end + 4..].to_vec();
    while body.len() < length {
        let mut chunk = vec![0u8; (length - body.len()).min(16 * 1024)];
        match stream.read(&mut chunk).await {
            Ok(count @ 1..) => body.extend_from_slice(&chunk[..count]),
            _ => return Err(None),
        }
    }
    body.truncate(length);
    let Ok(body) = String::from_utf8(body) else {
        return refuse(400, "the body isn't UTF-8");
    };
    let signature = headers.get("x-signature").and_then(|s| s.strip_prefix("sha256=")).unwrap_or_default().to_ascii_lowercase();
    Ok(Request { space: space.into(), source: source.into(), id: id.clone(), signature, body })
}

fn check(request: &Request) -> Result<(), Answer> {
    let Some(key) = crate::secrets::private_get(KEY) else { return Err(refusal(503, "webhooks are off")) };
    let expected = hex(&hmac_sha256(key.as_bytes(), format!("{}\n{}\n{}", request.source, request.id, request.body).as_bytes()));
    if !constant_eq(expected.as_bytes(), request.signature.as_bytes()) {
        return Err(refusal(401, "bad signature"));
    }
    if !serde_json::from_str::<JsonValue>(&request.body).is_ok_and(|body| body.is_object()) {
        return Err(refusal(400, "the body must be a JSON object"));
    }
    Ok(())
}

/// Checks a request for this space and hands it to the agent. `answer` gets what its sender is told, once.
pub fn take(host: &Host, request: Request, answer: impl FnOnce(Answer) + Send + 'static) {
    if let Err(refused) = check(&request) {
        return answer(refused);
    }
    let handle = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let (sender, receiver) = oneshot::channel();
    PENDING.lock().unwrap().get_or_insert_with(HashMap::new).insert(handle, sender);
    let event = json!({ "source": request.source, "id": request.id, "hash": hex(&Sha256::digest(request.body.as_bytes())), "body": request.body }).to_string();
    host.post(Box::new(move |ctx| call_js(&ctx, "__piHost", "webhookEvent", (handle, event))));
    super::runtime().spawn(async move {
        answer(match tokio::time::timeout(WITHIN, receiver).await {
            Ok(Ok(reply)) => {
                let mut reply: JsonValue = serde_json::from_str(&reply).unwrap_or(JsonValue::Null);
                (reply["status"].as_u64().and_then(|status| status.try_into().ok()).unwrap_or(503), reply["body"].take())
            }
            _ => {
                PENDING.lock().unwrap().get_or_insert_with(HashMap::new).remove(&handle);
                refusal(503, "the assistant didn't answer in time; send it again with the same delivery ID")
            }
        });
    });
}

pub fn install<'js>(ctx: &Ctx<'js>, native: &Object<'js>) -> rquickjs::Result<()> {
    native.set(
        "webhookReply",
        Function::new(ctx.clone(), |handle: u32, json_text: String| {
            if let Some(sender) = PENDING.lock().unwrap().get_or_insert_with(HashMap::new).remove(&handle) {
                let _ = sender.send(json_text);
            }
        })?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hmac_matches_rfc_4231() {
        // RFC 4231 test case 2.
        let mac = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(hex(&mac), "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");
    }

    /// What the listener says to `request`, with a space behind it that takes everything.
    fn say(port: u16, request: &[u8]) -> String {
        use std::io::{Read, Write};
        let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        stream.write_all(request).unwrap();
        let mut said = String::new();
        stream.read_to_string(&mut said).unwrap();
        said
    }

    #[test]
    fn a_request_is_handed_on_whole_or_refused() {
        let listener = listen(0, |request| {
            let (sender, answer) = oneshot::channel();
            // One it can't deal with is dropped, as by a space that ends.
            if request.source != "gone" {
                let _ = sender.send((200, serde_json::to_value(&request).unwrap()));
            }
            answer
        })
        .unwrap();
        let port = listener.port();
        let post = |path: &str, headers: &str, body: &str| say(port, format!("POST {path} HTTP/1.1\r\nHost: x\r\n{headers}Content-Length: {}\r\n\r\n{body}", body.len()).as_bytes());
        let named = "X-Delivery-ID: a.1\r\nx-signature: sha256=ABC\r\n";
        let good = post("/hooks/s1/ci_x", named, "{\"ä\":1}");
        assert!(good.starts_with("HTTP/1.1 200 "), "{good}");
        let request: Request = serde_json::from_str(good.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!((&*request.space, &*request.source, &*request.id, &*request.signature, &*request.body), ("s1", "ci_x", "a.1", "abc", "{\"ä\":1}"));
        for (status, said) in [
            (503, post("/hooks/s1/gone", named, "{}")),
            (404, post("/hooks/ci", named, "{}")),
            (404, post("/hooks/s1/a/b", named, "{}")),
            (404, post("/hooks/../ci", named, "{}")),
            (400, post("/hooks/s1/ci", "", "{}")),
            (413, post("/hooks/s1/ci", named, &"x".repeat(BODY_LIMIT + 1))),
            (400, say(port, b"POST /hooks/s1/ci HTTP/1.1\r\nX-Delivery-ID: a\r\n\r\n")),
            (400, say(port, b"POST /hooks/s1/ci HTTP/1.1\r\nX-Delivery-ID: a\r\nContent-Length: 1\r\n\r\n\xff")),
            (405, say(port, b"GET /hooks/s1/ci HTTP/1.1\r\n\r\n")),
        ] {
            assert!(said.starts_with(&format!("HTTP/1.1 {status} ")), "{status}: {said}");
        }
    }
}
