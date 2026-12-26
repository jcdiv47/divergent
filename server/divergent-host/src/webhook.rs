//! Signed webhooks on the Mac (docs/architecture/routines.md "Event sources"): a listener on `127.0.0.1` only, turned
//! on in Settings → Webhooks after device authentication. A delivery is `POST /hooks/<source>` with `X-Delivery-ID`
//! and `X-Signature: sha256=<hex>`, the HMAC-SHA256 of the source, a line feed, the delivery ID, a line feed and the
//! exact body, under the signing key kept in the Keychain. Bodies are UTF-8 JSON objects of at most 64 KiB. Only a
//! delivery that passes all of this reaches the agent, which dedupes it by delivery ID and wakes matching routines.
//!
//! The agent answers through the binding `webhookReply(handle, json)`; deliveries reach it as
//! `__piHost.webhookEvent(handle, json)`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use rquickjs::{Ctx, Function, Object};
use serde_json::{Value as JsonValue, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::{Host, call_js};

const KEY: &str = "private-webhook-key";
const BODY_LIMIT: usize = 64 * 1024;
const HEAD_LIMIT: usize = 8 * 1024;

static DIR: OnceLock<PathBuf> = OnceLock::new();
static HOST: OnceLock<Host> = OnceLock::new();
static LISTENER: Mutex<Option<(u16, tokio::task::AbortHandle)>> = Mutex::new(None);
static LAST_ERROR: Mutex<Option<String>> = Mutex::new(None);
static PENDING: Mutex<Option<HashMap<u32, tokio::sync::oneshot::Sender<String>>>> = Mutex::new(None);
static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);

fn file() -> Option<PathBuf> {
    Some(DIR.get()?.join("webhooks.json"))
}

fn config() -> JsonValue {
    file().and_then(|p| std::fs::read_to_string(p).ok()).and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(JsonValue::Null)
}

fn store(value: &JsonValue) -> Result<(), String> {
    let path = file().ok_or("The agent is not running")?;
    std::fs::write(&path, value.to_string()).map_err(|e| e.to_string())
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

/// Called at start: remembers the tenant folder and the host, and listens again when webhooks are on.
pub fn start(dir: PathBuf, host: Host) {
    let _ = DIR.set(dir);
    let _ = HOST.set(host);
    let saved = config();
    if saved.get("enabled").and_then(|v| v.as_bool()) == Some(true) {
        if let Some(port) = saved.get("port").and_then(|v| v.as_u64()) {
            if let Err(error) = listen(port as u16) {
                log::warn!("webhooks: {error}");
                *LAST_ERROR.lock().unwrap() = Some(error);
            }
        }
    }
}

pub fn status() -> JsonValue {
    let saved = config();
    let listening = LISTENER.lock().unwrap().as_ref().map(|(port, _)| *port);
    json!({
        "enabled": saved.get("enabled").and_then(|v| v.as_bool()).unwrap_or(false),
        "port": saved.get("port").cloned().unwrap_or(JsonValue::Null),
        "listening": listening.is_some(),
        "error": LAST_ERROR.lock().unwrap().clone(),
    })
}

/// Enable Webhooks (after device authentication): a new signing key, saved in the Keychain and returned once so the
/// user can save it, and the listener on `127.0.0.1:<port>`.
pub fn enable(port: u16) -> Result<JsonValue, String> {
    if port < 1024 {
        return Err("Choose a port from 1024 to 65535.".into());
    }
    stop();
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|e| e.to_string())?;
    let key = hex(&bytes);
    crate::secrets::private_set(KEY, &key)?;
    listen(port)?;
    store(&json!({ "enabled": true, "port": port }))?;
    *LAST_ERROR.lock().unwrap() = None;
    Ok(json!({ "key": key, "port": port }))
}

/// Disable Webhooks and Delete Key.
pub fn disable() -> Result<(), String> {
    stop();
    crate::secrets::private_delete(KEY)?;
    let mut saved = config();
    if let Some(object) = saved.as_object_mut() {
        object.insert("enabled".into(), JsonValue::Bool(false));
    } else {
        saved = json!({ "enabled": false });
    }
    store(&saved)
}

fn stop() {
    if let Some((_, handle)) = LISTENER.lock().unwrap().take() {
        handle.abort();
    }
}

fn listen(port: u16) -> Result<(), String> {
    let std_listener = std::net::TcpListener::bind(("127.0.0.1", port)).map_err(|e| format!("Port {port} is in use or not allowed: {e}"))?;
    std_listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    let task = super::runtime().spawn(async move {
        let Ok(listener) = tokio::net::TcpListener::from_std(std_listener) else { return };
        loop {
            let Ok((stream, _)) = listener.accept().await else { continue };
            super::runtime().spawn(serve(stream));
        }
    });
    *LISTENER.lock().unwrap() = Some((port, task.abort_handle()));
    Ok(())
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
}

async fn serve(mut stream: tokio::net::TcpStream) {
    let deadline = Duration::from_secs(10);
    let mut buffer = Vec::with_capacity(4096);
    let head_end = loop {
        let mut chunk = [0u8; 4096];
        let Ok(Ok(n)) = tokio::time::timeout(deadline, stream.read(&mut chunk)).await else { return };
        if n == 0 {
            return;
        }
        buffer.extend_from_slice(&chunk[..n]);
        if let Some(at) = buffer.windows(4).position(|w| w == b"\r\n\r\n") {
            break at;
        }
        if buffer.len() > HEAD_LIMIT {
            return respond(&mut stream, 400, json!({ "error": "headers too large" })).await;
        }
    };
    let head = String::from_utf8_lossy(&buffer[..head_end]).into_owned();
    let mut lines = head.split("\r\n");
    let request_line = lines.next().unwrap_or_default();
    let mut parts = request_line.split(' ');
    let (method, path) = (parts.next().unwrap_or_default(), parts.next().unwrap_or_default());
    let headers: HashMap<String, String> = lines
        .filter_map(|line| line.split_once(':').map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_owned())))
        .collect();
    if method != "POST" {
        return respond(&mut stream, 405, json!({ "error": "use POST" })).await;
    }
    let Some(source) = path.strip_prefix("/hooks/").filter(|s| (1..=64).contains(&s.len()) && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')) else {
        return respond(&mut stream, 404, json!({ "error": "post to /hooks/<source>: 1–64 letters, digits, underscores or hyphens" })).await;
    };
    let source = source.to_owned();
    let Some(id) = headers.get("x-delivery-id").filter(|s| (1..=128).contains(&s.len()) && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))).cloned() else {
        return respond(&mut stream, 400, json!({ "error": "set X-Delivery-ID: up to 128 letters, digits, dots, underscores or hyphens" })).await;
    };
    let Some(length) = headers.get("content-length").and_then(|v| v.parse::<usize>().ok()) else {
        return respond(&mut stream, 400, json!({ "error": "set Content-Length" })).await;
    };
    if length > BODY_LIMIT {
        return respond(&mut stream, 413, json!({ "error": "the body is larger than 64 KiB" })).await;
    }
    let mut body = buffer[head_end + 4..].to_vec();
    while body.len() < length {
        let mut chunk = vec![0u8; (length - body.len()).min(16 * 1024)];
        let Ok(Ok(n)) = tokio::time::timeout(deadline, stream.read(&mut chunk)).await else { return };
        if n == 0 {
            return;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(length);
    let Some(key) = crate::secrets::private_get(KEY) else {
        return respond(&mut stream, 503, json!({ "error": "webhooks are off" })).await;
    };
    let signature = headers.get("x-signature").and_then(|s| s.strip_prefix("sha256=")).unwrap_or_default().to_ascii_lowercase();
    let mut message = Vec::with_capacity(source.len() + id.len() + body.len() + 2);
    message.extend_from_slice(source.as_bytes());
    message.push(b'\n');
    message.extend_from_slice(id.as_bytes());
    message.push(b'\n');
    message.extend_from_slice(&body);
    let expected = hex(&hmac_sha256(key.as_bytes(), &message));
    if !constant_eq(expected.as_bytes(), signature.as_bytes()) {
        return respond(&mut stream, 401, json!({ "error": "bad signature" })).await;
    }
    let Ok(text) = String::from_utf8(body) else {
        return respond(&mut stream, 400, json!({ "error": "the body isn't UTF-8" })).await;
    };
    if !serde_json::from_str::<JsonValue>(&text).map(|v| v.is_object()).unwrap_or(false) {
        return respond(&mut stream, 400, json!({ "error": "the body must be a JSON object" })).await;
    }
    let Some(host) = HOST.get() else {
        return respond(&mut stream, 503, json!({ "error": "the assistant isn't running" })).await;
    };
    let handle = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let (sender, receiver) = tokio::sync::oneshot::channel();
    PENDING.lock().unwrap().get_or_insert_with(HashMap::new).insert(handle, sender);
    let event = json!({ "source": source, "id": id, "body": text, "hash": hex(&Sha256::digest(text.as_bytes())) }).to_string();
    host.post(Box::new(move |ctx| call_js(&ctx, "__piHost", "webhookEvent", (handle, event))));
    match tokio::time::timeout(deadline, receiver).await {
        Ok(Ok(reply)) => {
            let reply: JsonValue = serde_json::from_str(&reply).unwrap_or(JsonValue::Null);
            let status = reply.get("status").and_then(|v| v.as_u64()).unwrap_or(503) as u16;
            respond(&mut stream, status, reply.get("body").cloned().unwrap_or(JsonValue::Null)).await
        }
        _ => {
            PENDING.lock().unwrap().get_or_insert_with(HashMap::new).remove(&handle);
            respond(&mut stream, 503, json!({ "error": "the assistant didn't answer in time; send it again with the same delivery ID" })).await
        }
    }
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
}
