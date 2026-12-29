//! A safe wrapper over libtailcat's C API (ABI version 1; `tailcat.h` in tailcat's `cmd/libtailcat`). Every call is
//! synchronous and may block on the network, so callers run them on their own threads.
//!
//! Tailcat addresses and private and pre-shared keys are secrets: they are held in `Zeroizing` strings here and never
//! logged.

use std::ffi::{CStr, c_char};
use std::time::Duration;

use serde_json::Value;
use zeroize::Zeroizing;

mod ffi {
    use std::ffi::c_char;

    pub const TC_EOF: i32 = 6;
    pub const TC_TCP: i32 = 1;

    unsafe extern "C" {
        pub fn tc_abi_version() -> u32;
        pub fn tc_token_new(timeout_ns: i64, out: *mut u64, error: *mut *mut c_char) -> i32;
        pub fn tc_close(resource: u64, error: *mut *mut c_char) -> i32;
        pub fn tc_free(allocation: *mut std::ffi::c_void);
        pub fn tc_client_new(config_json: *const c_char, out: *mut u64, error: *mut *mut c_char) -> i32;
        pub fn tc_server_new(config_json: *const c_char, out: *mut u64, error: *mut *mut c_char) -> i32;
        pub fn tc_client_dial(client: u64, token: u64, port: u16, network: i32, out: *mut u64, error: *mut *mut c_char) -> i32;
        pub fn tc_server_start(server: u64, token: u64, error: *mut *mut c_char) -> i32;
        pub fn tc_server_listen(server: u64, token: u64, port: u16, network: i32, out: *mut u64, error: *mut *mut c_char) -> i32;
        pub fn tc_listener_accept(listener: u64, token: u64, out: *mut u64, error: *mut *mut c_char) -> i32;
        pub fn tc_conn_read(connection: u64, token: u64, buffer: *mut u8, capacity: usize, count: *mut usize, error: *mut *mut c_char) -> i32;
        pub fn tc_conn_write(connection: u64, token: u64, buffer: *const u8, length: usize, count: *mut usize, error: *mut *mut c_char) -> i32;
        pub fn tc_info(resource: u64, token: u64, out: *mut *mut c_char, error: *mut *mut c_char) -> i32;
        pub fn tc_server_allow_client(server: u64, token: u64, public_key: *const c_char, error: *mut *mut c_char) -> i32;
        pub fn tc_key_generate(out: *mut *mut c_char, error: *mut *mut c_char) -> i32;
    }
}

/// The ABI version this wrapper speaks.
pub const ABI_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    pub status: i32,
    pub message: String,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "tailcat ({}): {}", self.status, self.message)
    }
}

/// Takes ownership of a string the library allocated.
fn take(pointer: *mut c_char) -> Option<Zeroizing<String>> {
    if pointer.is_null() {
        return None;
    }
    // SAFETY: the library returns NUL-terminated UTF-8 it allocated; we copy it, then release it with tc_free.
    let text = unsafe { CStr::from_ptr(pointer) }.to_string_lossy().into_owned();
    unsafe { ffi::tc_free(pointer.cast()) };
    Some(Zeroizing::new(text))
}

/// Runs a call that reports status and an error string.
fn check(call: impl FnOnce(*mut *mut c_char) -> i32) -> Result<(), Error> {
    let mut error: *mut c_char = std::ptr::null_mut();
    let status = call(&mut error);
    let message = take(error).map(|m| m.to_string()).unwrap_or_default();
    if status == 0 { Ok(()) } else { Err(Error { status, message }) }
}

/// A NUL-terminated copy of `text`, cleared when dropped (configurations hold keys).
struct CText(Zeroizing<Vec<u8>>);

impl CText {
    fn as_ptr(&self) -> *const c_char {
        self.0.as_ptr().cast()
    }
}

fn c_string(text: &str) -> Result<CText, Error> {
    if text.contains('\0') {
        return Err(Error { status: 1, message: "a NUL in an argument".into() });
    }
    let mut bytes = Zeroizing::new(Vec::with_capacity(text.len() + 1));
    bytes.extend_from_slice(text.as_bytes());
    bytes.push(0);
    Ok(CText(bytes))
}

/// Whether the linked library speaks [`ABI_VERSION`].
pub fn abi_ok() -> bool {
    // SAFETY: a plain query that can't fail.
    unsafe { ffi::tc_abi_version() == ABI_VERSION }
}

/// A handle the library owns; dropping it releases it (and, for a server or client, everything it owns).
#[derive(Debug)]
struct Handle(u64);

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: the handle came from the library and is closed once, here.
        let _ = check(|e| unsafe { ffi::tc_close(self.0, e) });
    }
}

/// A deadline for one call, or none (`TC_NO_CANCEL`).
struct Token(u64);

impl Token {
    fn new(timeout: Option<Duration>) -> Result<Token, Error> {
        let Some(timeout) = timeout else { return Ok(Token(0)) };
        let mut out = 0u64;
        let nanos = i64::try_from(timeout.as_nanos()).unwrap_or(i64::MAX);
        // SAFETY: out is a valid pointer for the call.
        check(|e| unsafe { ffi::tc_token_new(nanos, &mut out, e) })?;
        Ok(Token(out))
    }
}

impl Drop for Token {
    fn drop(&mut self) {
        if self.0 != 0 {
            // SAFETY: a token this wrapper made, closed once.
            let _ = check(|e| unsafe { ffi::tc_close(self.0, e) });
        }
    }
}

fn info(handle: u64, timeout: Option<Duration>) -> Result<Value, Error> {
    let token = Token::new(timeout)?;
    let mut out: *mut c_char = std::ptr::null_mut();
    // SAFETY: valid pointers for the call; the result is taken and freed below.
    check(|e| unsafe { ffi::tc_info(handle, token.0, &mut out, e) })?;
    let text = take(out).unwrap_or_default();
    serde_json::from_str(&text).map_err(|e| Error { status: 5, message: e.to_string() })
}

/// A node key pair and a pre-shared key, in tailcat's text encodings.
pub struct Keys {
    pub private_key: Zeroizing<String>,
    pub public_key: String,
    pub preshared_key: Zeroizing<String>,
}

pub fn generate_keys() -> Result<Keys, Error> {
    let mut out: *mut c_char = std::ptr::null_mut();
    // SAFETY: out is valid; the JSON is taken and freed below.
    check(|e| unsafe { ffi::tc_key_generate(&mut out, e) })?;
    let text = take(out).unwrap_or_default();
    let value: Value = serde_json::from_str(&text).map_err(|e| Error { status: 5, message: e.to_string() })?;
    let field = |name: &str| value[name].as_str().unwrap_or_default().to_owned();
    Ok(Keys { private_key: Zeroizing::new(field("private_key")), public_key: field("public_key"), preshared_key: Zeroizing::new(field("preshared_key")) })
}

/// A tailcat server: a node with a secret address that allowed clients dial.
pub struct Server {
    handle: Handle,
}

impl Server {
    /// `config`: tailcat's server JSON (`key`, `preshared_key`, `region`, `allowed_clients`, …).
    pub fn new(config: &Value) -> Result<Server, Error> {
        let json = c_string(&config.to_string())?;
        let mut out = 0u64;
        // SAFETY: valid NUL-terminated input and output pointer.
        check(|e| unsafe { ffi::tc_server_new(json.as_ptr(), &mut out, e) })?;
        Ok(Server { handle: Handle(out) })
    }

    pub fn start(&self, timeout: Duration) -> Result<(), Error> {
        let token = Token::new(Some(timeout))?;
        // SAFETY: a live server handle.
        check(|e| unsafe { ffi::tc_server_start(self.handle.0, token.0, e) })
    }

    /// The secret address clients dial, and the server's public key (after [`Server::start`]).
    pub fn address(&self) -> Result<(Zeroizing<String>, String), Error> {
        let value = info(self.handle.0, Some(Duration::from_secs(10)))?;
        Ok((Zeroizing::new(value["address"].as_str().unwrap_or_default().to_owned()), value["public_key"].as_str().unwrap_or_default().to_owned()))
    }

    /// Adds a client key to the allowlist (it can't be removed from a running server).
    pub fn allow(&self, public_key: &str) -> Result<(), Error> {
        let key = c_string(public_key)?;
        let token = Token::new(Some(Duration::from_secs(10)))?;
        // SAFETY: a live server handle and a NUL-terminated key.
        check(|e| unsafe { ffi::tc_server_allow_client(self.handle.0, token.0, key.as_ptr(), e) })
    }

    pub fn listen_tcp(&self, port: u16, timeout: Duration) -> Result<Listener, Error> {
        let token = Token::new(Some(timeout))?;
        let mut out = 0u64;
        // SAFETY: a live server handle and an output pointer.
        check(|e| unsafe { ffi::tc_server_listen(self.handle.0, token.0, port, ffi::TC_TCP, &mut out, e) })?;
        Ok(Listener { handle: Handle(out) })
    }
}

pub struct Listener {
    handle: Handle,
}

// SAFETY: tailcat's handles may be used from any thread (calls on one handle are serialized by the library, and
// closing interrupts and waits for them); servers are shared behind an Arc and closed once, when dropped.
unsafe impl Send for Server {}
unsafe impl Sync for Server {}
unsafe impl Send for Listener {}
unsafe impl Send for Client {}
unsafe impl Sync for Client {}

impl Listener {
    /// Waits for the next connection (no deadline: closing the server ends the wait).
    pub fn accept(&self) -> Result<Conn, Error> {
        let mut out = 0u64;
        // SAFETY: a live listener handle and an output pointer.
        check(|e| unsafe { ffi::tc_listener_accept(self.handle.0, 0, &mut out, e) })?;
        Ok(Conn { handle: Handle(out) })
    }
}

/// A tailcat client: dials its one server.
pub struct Client {
    handle: Handle,
}

impl Client {
    pub fn new(address: &str, private_key: &str) -> Result<Client, Error> {
        let config = Zeroizing::new(serde_json::json!({ "address": address, "key": private_key }).to_string());
        let json = c_string(&config)?;
        let mut out = 0u64;
        // SAFETY: valid NUL-terminated input and output pointer.
        check(|e| unsafe { ffi::tc_client_new(json.as_ptr(), &mut out, e) })?;
        Ok(Client { handle: Handle(out) })
    }

    pub fn dial_tcp(&self, port: u16, timeout: Duration) -> Result<Conn, Error> {
        let token = Token::new(Some(timeout))?;
        let mut out = 0u64;
        // SAFETY: a live client handle and an output pointer.
        check(|e| unsafe { ffi::tc_client_dial(self.handle.0, token.0, port, ffi::TC_TCP, &mut out, e) })?;
        Ok(Conn { handle: Handle(out) })
    }
}

/// A TCP stream in the tunnel. One read and one write may run at once, from different threads.
pub struct Conn {
    handle: Handle,
}

// SAFETY: the library allows one concurrent read and one concurrent write on a connection, from any threads, and
// serializes same-direction calls itself; the handle is a plain integer.
unsafe impl Send for Conn {}
unsafe impl Sync for Conn {}

impl Conn {
    /// Reads what is there; `Ok(0)` at end of stream.
    pub fn read(&self, buffer: &mut [u8]) -> Result<usize, Error> {
        let mut count = 0usize;
        let mut error: *mut c_char = std::ptr::null_mut();
        // SAFETY: buffer is valid for its length; count and error are valid pointers.
        let status = unsafe { ffi::tc_conn_read(self.handle.0, 0, buffer.as_mut_ptr(), buffer.len(), &mut count, &mut error) };
        let message = take(error).map(|m| m.to_string()).unwrap_or_default();
        match status {
            0 => Ok(count),
            ffi::TC_EOF => Ok(0),
            status => Err(Error { status, message }),
        }
    }

    pub fn write_all(&self, bytes: &[u8]) -> Result<(), Error> {
        self.write(bytes, None)
    }

    /// As [`Conn::write_all`], given up after `timeout`: what is written may then end in the middle, so the connection
    /// is of no more use.
    pub fn write_within(&self, bytes: &[u8], timeout: Duration) -> Result<(), Error> {
        self.write(bytes, Some(timeout))
    }

    fn write(&self, mut bytes: &[u8], timeout: Option<Duration>) -> Result<(), Error> {
        let token = Token::new(timeout)?;
        while !bytes.is_empty() {
            let mut count = 0usize;
            // SAFETY: bytes is valid for its length; count is a valid pointer.
            check(|e| unsafe { ffi::tc_conn_write(self.handle.0, token.0, bytes.as_ptr(), bytes.len(), &mut count, e) })?;
            bytes = &bytes[count.min(bytes.len())..];
        }
        Ok(())
    }

    /// Closes the connection while others still hold it: what was written is delivered, and calls waiting on it end. The
    /// library never gives a handle out twice, so the close as the last holder drops it finds nothing.
    pub fn close(&self) {
        // SAFETY: a handle this wrapper made; closing one already closed only reports so.
        let _ = check(|e| unsafe { ffi::tc_close(self.handle.0, e) });
    }

    /// The peer's address inside the tunnel, `[ip]:port`.
    pub fn remote_ip(&self) -> Option<std::net::Ipv6Addr> {
        let value = info(self.handle.0, Some(Duration::from_secs(5))).ok()?;
        let remote = value["remote_address"].as_str()?;
        remote.strip_prefix('[')?.split(']').next()?.parse().ok()
    }
}

/// The address tailcat gives a client inside the tunnel: Tailscale's ULA prefix `fd7a:115c:a1e0::/48` and the first 10
/// bytes of its node key. A connection's remote address names its key this way, which is how a space knows which
/// device a connection is; [`tests`] checks the rule against a real connection.
pub fn tunnel_ip(public_key: &str) -> Option<std::net::Ipv6Addr> {
    let hex = public_key.strip_prefix("nodekey:")?;
    if hex.len() != 64 {
        return None;
    }
    let mut a = [0u8; 16];
    a[..6].copy_from_slice(&[0xfd, 0x7a, 0x11, 0x5c, 0xa1, 0xe0]);
    for i in 0..10 {
        a[6 + i] = u8::from_str_radix(hex.get(i * 2..i * 2 + 2)?, 16).ok()?;
    }
    Some(std::net::Ipv6Addr::from(a))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::process::Command;

    /// Runs `name` again in a child test process with tailcat's DERP-over-HTTP switch, which Go reads at load.
    pub fn in_child(name: &str) {
        if std::env::var_os("DIVERGENT_TAILCAT_CHILD").is_some() {
            return;
        }
        // One at a time: each child runs a derper on the same loopback ports.
        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let status = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--nocapture", "--test-threads=1", "--include-ignored"])
            .env("DIVERGENT_TAILCAT_CHILD", "1")
            .env("TS_DEBUG_USE_DERP_HTTP", "1")
            .status()
            .unwrap();
        assert!(status.success(), "{name} failed in its child process");
    }

    /// A DERP server on loopback (`derper -dev`: plain HTTP on 3340, STUN on 3478), built from the pinned module.
    pub struct Derper(std::process::Child, #[allow(dead_code)] std::fs::File);

    impl Drop for Derper {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    pub fn derper() -> Derper {
        derper_with(&[])
    }

    /// `derper -dev` with more flags (an admission URL).
    pub fn derper_with(flags: &[&str]) -> Derper {
        let module = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tailcat");
        let binary = std::env::temp_dir().join("divergent-test-derper");
        let built = Command::new("go").current_dir(&module).args(["build", "-o"]).arg(&binary).arg("tailscale.com/cmd/derper").status().unwrap();
        assert!(built.success(), "building derper");
        // The server's tests use the same ports.
        let lock = std::fs::File::create(std::env::temp_dir().join("divergent-test-derper.lock")).unwrap();
        lock.lock().unwrap();
        let child = Command::new(&binary).args(["-dev"]).args(flags).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).spawn().unwrap();
        for _ in 0..100 {
            if std::net::TcpStream::connect("127.0.0.1:3340").is_ok() {
                return Derper(child, lock);
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        panic!("derper didn't start");
    }

    /// The loopback relay as a DERP region, which a server embeds in its address.
    pub fn region() -> Value {
        serde_json::json!({
            "RegionID": 900,
            "RegionCode": "loop",
            "RegionName": "Loopback",
            "Nodes": [{ "Name": "900a", "RegionID": 900, "HostName": "127.0.0.1", "IPv4": "127.0.0.1", "IPv6": "none", "DERPPort": 3340, "STUNPort": 3478 }]
        })
    }

    #[test]
    fn the_relay_admits_only_registered_keys() {
        in_child("tunnel::tailcat::tests::admission");
    }

    #[test]
    #[ignore = "runs in a child process (the_relay_admits_only_registered_keys)"]
    fn admission() {
        // divergent-relay on a loopback port answers derper's admission checks.
        let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
        let relay = std::sync::Arc::new(divergent_relay::Relay::new(divergent_relay::Mailbox::in_memory(), "t0ken".into(), Box::new(divergent_relay::now)));
        let port = runtime.block_on(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let app = divergent_relay::router(relay.clone()).into_make_service_with_connect_info::<std::net::SocketAddr>();
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            port
        });
        let server_keys = generate_keys().unwrap();
        let device = generate_keys().unwrap();
        let unregistered = generate_keys().unwrap();
        relay.tunnel.register(&[server_keys.public_key.clone(), device.public_key.clone()]).unwrap();
        let url = format!("--verify-client-url=http://127.0.0.1:{port}/derp/admit");
        let _derper = derper_with(&[&url, "--verify-client-url-fail-open=false"]);
        let both = serde_json::json!([device.public_key, unregistered.public_key]);
        let server = Server::new(&serde_json::json!({ "key": server_keys.private_key.as_str(), "preshared_key": server_keys.preshared_key.as_str(), "region": region(), "allowed_clients": both })).unwrap();
        server.start(Duration::from_secs(20)).unwrap();
        let listener = server.listen_tcp(4748, Duration::from_secs(10)).unwrap();
        let (address, _) = server.address().unwrap();
        std::thread::spawn(move || {
            while let Ok(conn) = listener.accept() {
                let _ = conn.write_all(b"hi\n");
                std::mem::forget(conn);
            }
        });
        // Registered: through.
        let client = Client::new(&address, &device.private_key).unwrap();
        let conn = client.dial_tcp(4748, Duration::from_secs(30)).unwrap();
        let mut buffer = [0u8; 8];
        assert_eq!(conn.read(&mut buffer).unwrap(), 3);
        // On the server's allowlist but not registered with the relay: derper turns it away.
        let other = Client::new(&address, &unregistered.private_key).unwrap();
        assert!(other.dial_tcp(4748, Duration::from_secs(8)).is_err());
        drop(runtime);
    }

    #[test]
    fn the_abi_is_version_one() {
        assert!(abi_ok());
    }

    #[test]
    fn tunnel_ips_come_from_the_key() {
        let key = format!("nodekey:{}", "0102030405060708090a".to_owned() + &"ff".repeat(22));
        assert_eq!(tunnel_ip(&key).unwrap().to_string(), "fd7a:115c:a1e0:102:304:506:708:90a");
        assert!(tunnel_ip("nodekey:12").is_none());
        assert!(tunnel_ip("mkey:00").is_none());
    }

    #[test]
    fn a_client_reaches_its_server_through_the_relay() {
        in_child("tunnel::tailcat::tests::loopback");
    }

    #[test]
    #[ignore = "runs in a child process (a_client_reaches_its_server_through_the_relay)"]
    fn loopback() {
        let _derper = derper();
        let server_keys = generate_keys().unwrap();
        let allowed = generate_keys().unwrap();
        let stranger = generate_keys().unwrap();
        let server = Server::new(&serde_json::json!({
            "key": server_keys.private_key.as_str(),
            "preshared_key": server_keys.preshared_key.as_str(),
            "region": region(),
            "allowed_clients": [allowed.public_key],
        }))
        .unwrap();
        server.start(Duration::from_secs(20)).unwrap();
        let listener = server.listen_tcp(4747, Duration::from_secs(10)).unwrap();
        let (address, public_key) = server.address().unwrap();
        assert_eq!(public_key, server_keys.public_key);
        let accepted = std::thread::spawn(move || {
            let conn = listener.accept().unwrap();
            let mut buffer = [0u8; 64];
            let n = conn.read(&mut buffer).unwrap();
            conn.write_all(b"pong\n").unwrap();
            (conn.remote_ip(), buffer[..n].to_vec(), conn)
        });
        let client = Client::new(&address, &allowed.private_key).unwrap();
        let conn = client.dial_tcp(4747, Duration::from_secs(30)).unwrap();
        conn.write_all(b"ping\n").unwrap();
        let mut buffer = [0u8; 64];
        let n = conn.read(&mut buffer).unwrap();
        assert_eq!(&buffer[..n], b"pong\n");
        let (remote, got, _kept) = accepted.join().unwrap();
        assert_eq!(got, b"ping\n");
        // The space's way of telling which device connected holds for this tailcat build.
        assert_eq!(remote, tunnel_ip(&allowed.public_key));
        // A key that isn't on the allowlist never gets a connection.
        let other = Client::new(&address, &stranger.private_key).unwrap();
        assert!(other.dial_tcp(4747, Duration::from_secs(8)).is_err());
        drop(client);
        drop(other);
        drop(server);
    }
}
