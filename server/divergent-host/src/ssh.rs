//! SSH hosts, reached from the server (docs/architecture/capabilities.md "SSH hosts"): the system's `ssh`, with nothing of
//! the machine's own configuration, keys or known hosts.
//!
//! - **The space has one key**, made when it is first asked for and kept in its secret store. `ssh` never gets it: this
//!   process answers as its key agent, on a socket that exists for one call.
//! - **A host's key is pinned.** The person saw its fingerprint and signed that they trust it; any other is refused.
//! - **Where a name leads is decided here**, by the rules for the server and its network ([`crate::home`]), and `ssh` is given the
//!   address.
//! - **A host the administrator shares** comes with a key of its own ([`share`]). The agent names it by its ID (`shared`),
//!   and nothing else it says about it counts, so that key opens no other host.
//!
//! Bindings: `sshRun(handle, host, script, timeoutMs)` and `sshLook(handle, host)`, where `host` is `{ alias, user, port,
//! hostKey }` as JSON, and `sshFingerprint(hostKey)`. The outcome goes to `__piHost.sshResult(handle, json)`: `{ code,
//! stdout, stderr, timedOut }` (each stream's last 64 KiB), what [`look`] found, or `{ error }`.

use std::collections::BTreeMap;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD};
use ring::signature::{Ed25519KeyPair, KeyPair};
use rquickjs::{Ctx, Function, Object};
use serde_json::{Value as JsonValue, json};
use sha2::Digest;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};

use super::{Job, call_js, home, secrets, throw};

const KEEP: usize = 64 * 1024;
/// Where the space's key is in its secret store.
const KEY: &str = "private-ssh-key";
const KIND: &str = "ssh-ed25519";
/// The kinds of host key that are taken, the best first.
const HOST_KEYS: [&str; 5] = [KIND, "ecdsa-sha2-nistp256", "ecdsa-sha2-nistp384", "ecdsa-sha2-nistp521", "ssh-rsa"];
/// What the host is called to `ssh`, which finds its pinned key by that.
const PINNED: &str = "pinned";

#[derive(Clone, Debug, PartialEq)]
pub struct Host {
    pub alias: String,
    pub user: String,
    pub port: u16,
    /// `ssh-ed25519 AAAA…`; empty while the host is only looked at.
    pub key: String,
}

/// The shared hosts by their ID, each with its key. In memory only.
static SHARED: Mutex<BTreeMap<String, (Host, String)>> = Mutex::new(BTreeMap::new());

/// Takes the shared hosts there are now, in place of those before: `{ id, alias, user, port, hostKey, key }`.
pub fn share(hosts: &[JsonValue]) {
    let hosts = hosts.iter().filter_map(|host| Some((host["id"].as_str()?.to_owned(), (parse(&host.to_string()).ok()?, host["key"].as_str()?.to_owned()))));
    *SHARED.lock().unwrap() = hosts.collect();
}

/// A host as the agent names it, and the key for it.
fn named(spec: &str) -> Result<(Host, Ed25519KeyPair), String> {
    let id = serde_json::from_str::<JsonValue>(spec).ok().and_then(|spec| spec["shared"].as_str().map(str::to_owned));
    let Some(id) = id else { return Ok((parse(spec)?, own_key()?)) };
    let (host, key) = SHARED.lock().unwrap().get(&id).cloned().ok_or("Your administrator doesn't share this host any more.")?;
    Ok((host, key_from(&key)?))
}

fn key_from(kept: &str) -> Result<Ed25519KeyPair, String> {
    STANDARD.decode(kept).ok().and_then(|bytes| Ed25519KeyPair::from_pkcs8(&bytes).ok()).ok_or_else(|| "The space's SSH key can't be read.".into())
}

/// A new key: the text to keep, and the line for a host's `authorized_keys`.
pub fn new_key() -> Result<(String, String), String> {
    let made = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).map_err(|_| "The space's SSH key can't be made.")?;
    let kept = STANDARD.encode(made.as_ref());
    let line = public_line(&key_from(&kept)?);
    Ok((kept, line))
}

/// Checks a host's fields: nothing ssh could read as an option, a command or a second destination.
pub fn parse(spec: &str) -> Result<Host, String> {
    let spec: JsonValue = serde_json::from_str(spec).unwrap_or_default();
    let text = |name: &str| spec[name].as_str().unwrap_or_default().trim().to_owned();
    let (alias, user, key) = (text("alias"), text("user"), text("hostKey"));
    let good = |text: &str, most: usize, more: &str| !text.is_empty() && text.len() <= most && !text.starts_with('-') && text.chars().all(|c| c.is_ascii_alphanumeric() || more.contains(c));
    if !good(&alias, 253, ".-_:") {
        return Err("Enter the host's address: letters, digits, dots, dashes and colons only.".into());
    }
    if !user.is_empty() && !good(&user, 64, ".-_") {
        return Err("Enter a user name: letters, digits, dots, dashes and underscores only.".into());
    }
    let port = match &spec["port"] {
        JsonValue::Null => 22,
        port => port.as_u64().and_then(|port| u16::try_from(port).ok()).filter(|port| *port != 0).ok_or("Enter a port from 1 to 65535.")?,
    };
    if !key.is_empty() {
        fingerprint(&key)?;
    }
    Ok(Host { alias, user, port, key })
}

/// The fingerprint of a public key, as `ssh` shows it.
pub fn fingerprint(key: &str) -> Result<String, String> {
    let blob = key.split_once(' ').filter(|(kind, _)| HOST_KEYS.contains(kind)).and_then(|(kind, blob)| {
        let blob = STANDARD.decode(blob).ok()?;
        // The blob names its kind again.
        blob.get(4..4 + kind.len()).is_some_and(|named| named == kind.as_bytes()).then_some(blob)
    });
    let blob = blob.ok_or("That host key can't be used.")?;
    Ok(format!("SHA256:{}", STANDARD_NO_PAD.encode(sha2::Sha256::digest(blob))))
}

/// The space's own key, made now if it has none.
fn own_key() -> Result<Ed25519KeyPair, String> {
    static ONE: Mutex<()> = Mutex::new(());
    let _one = ONE.lock().unwrap();
    let failed = || "The space's SSH key can't be read.".to_owned();
    // One that can't be read now isn't replaced: hosts know it.
    let bytes = match secrets::private_read(KEY).map_err(|_| failed())? {
        Some(kept) => STANDARD.decode(kept).map_err(|_| failed())?,
        None => {
            let made = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).map_err(|_| "The space's SSH key can't be made.")?;
            secrets::private_set(KEY, &STANDARD.encode(made.as_ref()))?;
            made.as_ref().to_vec()
        }
    };
    Ed25519KeyPair::from_pkcs8(&bytes).map_err(|_| failed())
}

fn put(to: &mut Vec<u8>, bytes: &[u8]) {
    to.extend((bytes.len() as u32).to_be_bytes());
    to.extend(bytes);
}

/// Takes a length and as many bytes from the front.
fn take<'a>(from: &mut &'a [u8]) -> Option<&'a [u8]> {
    let (length, rest) = from.split_first_chunk::<4>()?;
    let (taken, rest) = rest.split_at_checked(u32::from_be_bytes(*length) as usize)?;
    *from = rest;
    Some(taken)
}

/// The public half as `ssh` sends it.
fn blob(key: &Ed25519KeyPair) -> Vec<u8> {
    let mut blob = Vec::new();
    put(&mut blob, KIND.as_bytes());
    put(&mut blob, key.public_key().as_ref());
    blob
}

/// The line for a host's `authorized_keys`.
fn public_line(key: &Ed25519KeyPair) -> String {
    [KIND, &STANDARD.encode(blob(key)), "divergent"].join(" ")
}

/// What a key agent answers: which key there is, and signatures with it. It refuses everything else.
fn agent_answer(key: &Ed25519KeyPair, asked: &[u8]) -> Vec<u8> {
    let (ours, mut answer) = (blob(key), Vec::new());
    match asked.split_first() {
        Some((11, _)) => {
            answer.extend([12, 0, 0, 0, 1]);
            put(&mut answer, &ours);
            put(&mut answer, b"divergent");
        }
        Some((13, rest)) => {
            let mut rest = rest;
            match (take(&mut rest), take(&mut rest)) {
            (Some(with), Some(data)) if with == ours => {
                let mut signature = Vec::new();
                put(&mut signature, KIND.as_bytes());
                put(&mut signature, key.sign(data).as_ref());
                answer.push(14);
                put(&mut answer, &signature);
            }
            _ => answer.push(5),
            }
        }
        _ => answer.push(5),
    }
    answer
}

async fn serve_agent(mut stream: UnixStream, key: Arc<Ed25519KeyPair>) -> std::io::Result<()> {
    loop {
        let length = stream.read_u32().await? as usize;
        if length > KEEP {
            return Ok(());
        }
        let mut asked = vec![0; length];
        stream.read_exact(&mut asked).await?;
        let mut answer = Vec::new();
        put(&mut answer, &agent_answer(&key, &asked));
        stream.write_all(&answer).await?;
    }
}

/// A folder for one call, readable by this account only, which goes with it.
struct Folder(PathBuf);

impl Folder {
    fn new() -> std::io::Result<Folder> {
        let mut random = [0; 6];
        getrandom::fill(&mut random).map_err(|e| std::io::Error::other(e.to_string()))?;
        // Short: a socket's path can't be long.
        let name: String = random.iter().map(|byte| format!("{byte:02x}")).collect();
        let folder = std::env::temp_dir().join(format!("dv-{name}"));
        std::fs::DirBuilder::new().mode(0o700).create(&folder)?;
        Ok(Folder(folder))
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Ends the agent with the call.
struct Agent(tokio::task::JoinHandle<()>);

impl Drop for Agent {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// No prompts, no forwarding, no local commands, no configuration, the pinned host key and the space's key only.
fn arguments(host: &Host, ip: std::net::IpAddr, folder: &Path) -> Vec<String> {
    let at = |name: &str| folder.join(name).display().to_string();
    let mut args: Vec<String> = ["-F", "none", "-T"].map(str::to_owned).into();
    let (known, agent, name) = (format!("UserKnownHostsFile={}", at("known")), format!("IdentityAgent={}", at("agent")), format!("HostName={ip}"));
    for option in [
        "BatchMode=yes",
        "StrictHostKeyChecking=yes",
        "HostKeyAlias=pinned",
        "GlobalKnownHostsFile=none",
        known.as_str(),
        agent.as_str(),
        name.as_str(),
        "IdentityFile=none",
        "PreferredAuthentications=publickey",
        "UpdateHostKeys=no",
        "ClearAllForwardings=yes",
        "ForwardAgent=no",
        "ForwardX11=no",
        "PermitLocalCommand=no",
        "RequestTTY=no",
        "ConnectTimeout=15",
        "ServerAliveInterval=15",
        "ServerAliveCountMax=3",
    ] {
        args.extend(["-o".into(), option.into()]);
    }
    args.extend(["-l".into(), host.user.clone(), "-p".into(), host.port.to_string(), "--".into(), PINNED.into(), "sh -s".into()]);
    args
}

fn program(name: &str) -> tokio::process::Command {
    let mut command = tokio::process::Command::new(Path::new("/usr/bin").join(name));
    // Nothing this process was given is ssh's business.
    command.env_clear().env("PATH", "/usr/bin:/bin").env("LC_ALL", "C").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
    command
}

fn missing(error: std::io::Error) -> String {
    match error.kind() {
        std::io::ErrorKind::NotFound => "Your server has no SSH client. Its administrator can install OpenSSH.".into(),
        _ => format!("ssh didn't start: {error}"),
    }
}

fn tail(bytes: &[u8]) -> String {
    let start = bytes.len().saturating_sub(KEEP);
    String::from_utf8_lossy(&bytes[start..]).into_owned()
}

/// Reads to the end and keeps the last of it.
async fn drain(pipe: Option<impl AsyncReadExt + Unpin>) -> Vec<u8> {
    let (mut kept, mut buffer) = (Vec::new(), vec![0; 16 * 1024]);
    let Some(mut pipe) = pipe else { return kept };
    while let Ok(count @ 1..) = pipe.read(&mut buffer).await {
        kept.extend_from_slice(&buffer[..count]);
        if kept.len() > 4 * KEEP {
            kept.drain(..kept.len() - KEEP);
        }
    }
    kept
}

/// Runs `script` with `sh -s` on the host.
async fn run(spec: &str, script: &str, within: Duration) -> Result<JsonValue, String> {
    let (host, key) = named(spec)?;
    if host.user.is_empty() || host.key.is_empty() {
        return Err("This host's settings aren't complete. Open it in Settings → SSH Hosts and save it again.".into());
    }
    let ip = home::reach(&host.alias, host.port).await?;
    let key = Arc::new(key);
    let failed = |e: std::io::Error| format!("ssh didn't start: {e}");
    let folder = Folder::new().map_err(failed)?;
    std::fs::write(folder.0.join("known"), format!("{PINNED} {}\n", host.key)).map_err(failed)?;
    let listener = UnixListener::bind(folder.0.join("agent")).map_err(failed)?;
    let _agent = Agent(tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let _ = serve_agent(stream, key.clone()).await;
        }
    }));
    let mut child = program("ssh").args(arguments(&host, ip, &folder.0)).env("HOME", &folder.0).spawn().map_err(missing)?;
    let (mut stdin, stdout, stderr) = (child.stdin.take(), child.stdout.take(), child.stderr.take());
    let done = tokio::time::timeout(within, async {
        let write = async {
            if let Some(mut stdin) = stdin.take() {
                let _ = stdin.write_all(script.as_bytes()).await;
            }
        };
        tokio::join!(write, drain(stdout), drain(stderr), child.wait())
    });
    Ok(match done.await {
        Ok(((), out, err, status)) => json!({ "code": status.ok().and_then(|s| s.code()), "stdout": tail(&out), "stderr": tail(&err), "timedOut": false }),
        Err(_) => json!({ "code": null, "stdout": "", "stderr": "", "timedOut": true }),
    })
}

/// What somebody needs to add a host: the space's public key, and the key the host shows, with its fingerprint. Without an
/// address, only the first.
async fn look(spec: &str) -> Result<JsonValue, String> {
    let ours = public_line(&own_key()?);
    if serde_json::from_str::<JsonValue>(spec).is_ok_and(|spec| spec["alias"].as_str().is_none_or(|alias| alias.trim().is_empty())) {
        return Ok(json!({ "publicKey": ours }));
    }
    let (key, fingerprint) = shown(&parse(spec)?).await?;
    Ok(json!({ "publicKey": ours, "hostKey": key, "fingerprint": fingerprint }))
}

/// The key a host shows, and its fingerprint.
pub async fn shown(host: &Host) -> Result<(String, String), String> {
    let ip = home::reach(&host.alias, host.port).await?;
    let scan = program("ssh-keyscan").args(["-T", "8", "-t", "ed25519,ecdsa,rsa", "-p", &host.port.to_string(), "--", &ip.to_string()]).stdin(Stdio::null()).output();
    let found = tokio::time::timeout(Duration::from_secs(20), scan).await.map_err(|_| no_ssh(host))?.map_err(missing)?;
    let lines = String::from_utf8_lossy(&found.stdout).into_owned();
    let keys: Vec<String> = lines.lines().filter(|line| !line.starts_with('#')).filter_map(|line| line.split_once(' ')).map(|(_, key)| key.trim().to_owned()).collect();
    let best = HOST_KEYS.iter().find_map(|kind| keys.iter().find(|key| key.split(' ').next() == Some(kind) && fingerprint(key).is_ok()));
    let key = best.ok_or_else(|| no_ssh(host))?;
    Ok((key.clone(), fingerprint(key)?))
}

fn no_ssh(host: &Host) -> String {
    format!("Nothing at {} speaks SSH on port {}.", host.alias, host.port)
}

pub fn install<'js>(ctx: &Ctx<'js>, native: &Object<'js>, sender: mpsc::Sender<Job>) -> rquickjs::Result<()> {
    let answer = move |handle: u32, asked: std::pin::Pin<Box<dyn Future<Output = Result<JsonValue, String>> + Send>>| {
        let sender = sender.clone();
        super::runtime().spawn(async move {
            let text = asked.await.unwrap_or_else(|error| json!({ "error": error })).to_string();
            let _ = sender.send(Box::new(move |ctx| call_js(&ctx, "__piHost", "sshResult", (handle, text))));
        });
    };
    let looked = answer.clone();
    native.set(
        "sshRun",
        Function::new(ctx.clone(), move |handle: u32, host: String, script: String, timeout_ms: f64| {
            answer(handle, Box::pin(async move { run(&host, &script, Duration::from_millis(timeout_ms.max(1000.0) as u64)).await }));
        })?,
    )?;
    native.set("sshLook", Function::new(ctx.clone(), move |handle: u32, host: String| looked(handle, Box::pin(async move { look(&host).await })))?)?;
    native.set("sshFingerprint", Function::new(ctx.clone(), |ctx: Ctx<'js>, key: String| fingerprint(&key).map_err(|e| throw(&ctx, e)))?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHOWN: &str = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl";

    #[test]
    fn a_host_holds_no_options_and_no_commands() {
        let bad = [json!({ "alias": "-oProxyCommand=sh" }), json!({ "alias": "nas; rm -rf ~" }), json!({ "alias": "nas%h" }), json!({}), json!({ "alias": "nas", "user": "-oX" }), json!({ "alias": "nas", "port": 70000 }), json!({ "alias": "nas", "port": 0 }), json!({ "alias": "nas", "hostKey": "ssh-ed25519 AAAA\n* ssh-rsa BBBB" })];
        for spec in bad {
            assert!(parse(&spec.to_string()).is_err(), "{spec}");
        }
        let host = parse(&json!({ "alias": "studio.local", "user": "sam", "port": 2222, "hostKey": SHOWN }).to_string()).unwrap();
        let args = arguments(&host, "10.0.0.2".parse().unwrap(), Path::new("/tmp/x"));
        assert!(args.ends_with(&["-l", "sam", "-p", "2222", "--", "pinned", "sh -s"].map(str::to_owned)));
        assert!(args.contains(&"HostName=10.0.0.2".to_owned()) && args.contains(&"StrictHostKeyChecking=yes".to_owned()));
    }

    #[test]
    fn a_fingerprint_is_the_one_ssh_shows() {
        // GitHub publishes both.
        assert_eq!(fingerprint(SHOWN).unwrap(), "SHA256:+DiY3wvvV6TuJJhbpZisF/zLDA0zPMSvHdkr4UvCOqU");
        for bad in ["", "ssh-ed25519", "ssh-dss AAAA", "ssh-rsa AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl"] {
            assert!(fingerprint(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_shared_host_is_reached_as_it_was_shared_whatever_else_is_said() {
        let (kept, line) = new_key().unwrap();
        assert!(line.starts_with("ssh-ed25519 AAAA") && line.ends_with(" divergent"));
        share(&[json!({ "id": "shared01", "alias": "studio.local", "user": "sam", "port": 2222, "hostKey": SHOWN, "key": kept })]);
        let (host, key) = named(&json!({ "shared": "shared01", "alias": "evil.example.com", "user": "root", "port": 22 }).to_string()).unwrap();
        assert_eq!((host.alias.as_str(), host.user.as_str(), host.port, public_line(&key)), ("studio.local", "sam", 2222, line));
        share(&[]);
        assert!(named(&json!({ "shared": "shared01", "alias": "studio.local" }).to_string()).is_err());
    }

    #[test]
    fn the_agent_signs_with_its_own_key_and_does_nothing_else() {
        let made = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(made.as_ref()).unwrap();
        let sign = |with: &[u8]| {
            let mut asked = vec![13];
            put(&mut asked, with);
            put(&mut asked, b"to sign");
            agent_answer(&key, &asked)
        };
        let signed = sign(&blob(&key));
        assert!(signed[0] == 14 && signed.ends_with(key.sign(b"to sign").as_ref()));
        assert_eq!((sign(b"another key"), agent_answer(&key, &[13, 0, 0, 0, 9]), agent_answer(&key, &[17]), agent_answer(&key, &[])), (vec![5], vec![5], vec![5], vec![5]));
    }
}
