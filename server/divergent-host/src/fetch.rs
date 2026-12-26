//! Streaming fetch for the agent: a native HTTP client (rustls with webpki
//! roots) on the host's runtime. Key placeholders are substituted here, only
//! for the service's allow-listed hosts, and a keyed request never follows a
//! redirect. Events go back to `__piHost.fetchEvent(id, type, payload)`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::mpsc;
use std::time::Duration;

use futures_util::StreamExt;
use rquickjs::prelude::Opt;
use rquickjs::{Ctx, Function, Object, TypedArray};

use super::{Job, bytes_of, call_js, runtime, throw};
use crate::secrets;

thread_local! {
    static REQUESTS: RefCell<HashMap<u32, tokio::task::AbortHandle>> = RefCell::new(HashMap::new());
}

fn client(follow_redirects: bool) -> &'static reqwest::Client {
    static FOLLOWING: OnceLock<reqwest::Client> = OnceLock::new();
    static KEYED: OnceLock<reqwest::Client> = OnceLock::new();
    let cell = if follow_redirects { &FOLLOWING } else { &KEYED };
    cell.get_or_init(|| {
        reqwest::Client::builder()
            .redirect(if follow_redirects {
                reqwest::redirect::Policy::limited(10)
            } else {
                reqwest::redirect::Policy::none()
            })
            .connect_timeout(Duration::from_secs(20))
            .tcp_keepalive(Duration::from_secs(30))
            .user_agent("Divergent/0.1")
            .build()
            .expect("HTTP client")
    })
}

struct Prepared {
    request: reqwest::Request,
    keyed: bool,
}

fn prepare(url: &str, method: &str, headers: Vec<(String, String)>, body: Option<Vec<u8>>) -> Result<Prepared, String> {
    let parsed = reqwest::Url::parse(url).map_err(|e| format!("Invalid URL: {e}"))?;
    if parsed.scheme() != "https" && parsed.scheme() != "http" {
        return Err(format!("Unsupported protocol {}", parsed.scheme()));
    }
    let (url, mut keyed) = secrets::substitute(url, &parsed)?;
    let url = reqwest::Url::parse(&url).map_err(|e| format!("Invalid URL: {e}"))?;
    let method = reqwest::Method::from_bytes(method.as_bytes()).map_err(|_| format!("Invalid method {method}"))?;
    let mut request = reqwest::Request::new(method, url);
    for (name, value) in headers {
        let (value, substituted) = secrets::substitute(&value, &parsed)?;
        keyed |= substituted;
        let name = reqwest::header::HeaderName::from_bytes(name.as_bytes()).map_err(|_| format!("Invalid header {name}"))?;
        let value = reqwest::header::HeaderValue::from_str(&value).map_err(|_| "Invalid header value".to_owned())?;
        request.headers_mut().append(name, value);
    }
    if let Some(body) = body {
        *request.body_mut() = Some(body.into());
    }
    Ok(Prepared { request, keyed })
}

pub fn install<'js>(ctx: &Ctx<'js>, native: &Object<'js>, sender: mpsc::Sender<Job>) -> rquickjs::Result<()> {
    native.set(
        "fetchStart",
        Function::new(
            ctx.clone(),
            move |ctx: Ctx<'js>,
                  id: u32,
                  url: String,
                  method: String,
                  headers_json: String,
                  body: Opt<TypedArray<'js, u8>>|
                  -> rquickjs::Result<()> {
                let headers: Vec<(String, String)> =
                    serde_json::from_str(&headers_json).map_err(|e| throw(&ctx, format!("fetch headers: {e}")))?;
                let body = body.0.map(|array| bytes_of(&array));
                let sender = sender.clone();
                let send = move |job: Job| {
                    let _ = sender.send(job);
                };
                let prepared = match prepare(&url, &method, headers, body) {
                    Ok(prepared) => prepared,
                    Err(message) => {
                        send(Box::new(move |ctx| event_error(&ctx, id, message)));
                        return Ok(());
                    }
                };
                let task = runtime().spawn(async move {
                    let response = match client(!prepared.keyed).execute(prepared.request).await {
                        Ok(response) => response,
                        Err(error) => {
                            let message = error_text(&error);
                            send(Box::new(move |ctx| event_error(&ctx, id, message)));
                            return;
                        }
                    };
                    let status = response.status();
                    let head = serde_json::json!({
                        "status": status.as_u16(),
                        "statusText": status.canonical_reason().unwrap_or(""),
                        "url": response.url().to_string(),
                        "headers": response
                            .headers()
                            .iter()
                            .map(|(name, value)| [name.as_str().to_owned(), String::from_utf8_lossy(value.as_bytes()).into_owned()])
                            .collect::<Vec<_>>(),
                    })
                    .to_string();
                    send(Box::new(move |ctx| {
                        let payload = ctx.json_parse(head).unwrap_or_else(|_| rquickjs::Value::new_null(ctx.clone()));
                        call_js(&ctx, "__piHost", "fetchEvent", (id, "response", payload));
                    }));
                    let mut stream = response.bytes_stream();
                    while let Some(chunk) = stream.next().await {
                        match chunk {
                            Ok(bytes) => {
                                let bytes = bytes.to_vec();
                                send(Box::new(move |ctx| {
                                    if let Ok(array) = TypedArray::<u8>::new(ctx.clone(), bytes) {
                                        call_js(&ctx, "__piHost", "fetchEvent", (id, "chunk", array));
                                    }
                                }));
                            }
                            Err(error) => {
                                let message = error_text(&error);
                                send(Box::new(move |ctx| event_error(&ctx, id, message)));
                                return;
                            }
                        }
                    }
                    send(Box::new(move |ctx| {
                        REQUESTS.with(|requests| requests.borrow_mut().remove(&id));
                        call_js(&ctx, "__piHost", "fetchEvent", (id, "end", rquickjs::Value::new_null(ctx.clone())));
                    }));
                });
                REQUESTS.with(|requests| requests.borrow_mut().insert(id, task.abort_handle()));
                Ok(())
            },
        )?,
    )?;
    native.set(
        "fetchCancel",
        Function::new(ctx.clone(), |id: u32| {
            REQUESTS.with(|requests| {
                if let Some(handle) = requests.borrow_mut().remove(&id) {
                    handle.abort();
                }
            });
        })?,
    )?;
    Ok(())
}

fn event_error(ctx: &Ctx<'_>, id: u32, message: String) {
    REQUESTS.with(|requests| requests.borrow_mut().remove(&id));
    call_js(ctx, "__piHost", "fetchEvent", (id, "error", message));
}

fn error_text(error: &reqwest::Error) -> String {
    use std::error::Error;
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        text.push_str(": ");
        text.push_str(&cause.to_string());
        source = cause.source();
    }
    text
}
