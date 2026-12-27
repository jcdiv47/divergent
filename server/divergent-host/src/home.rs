//! The home network is closed to a server's spaces (docs/architecture/administration.md "Tools"): what a person's bots
//! connect to can't be the machine itself or anything beside it, whatever name leads there. The administrator can open
//! single addresses with their port.
//!
//! An address is judged when it is connected to: a name by what it resolves to at that moment. A host that isn't
//! [`close`]d, as the app's own, connects anywhere.

use std::net::{IpAddr, Ipv6Addr, SocketAddr, UdpSocket};
use std::sync::RwLock;

/// `None` while nothing is closed.
static OPENED: RwLock<Option<Vec<Opened>>> = RwLock::new(None);

/// An address the administrator opened, as they wrote it.
#[derive(Clone, Debug, PartialEq)]
struct Opened {
    host: String,
    port: u16,
}

/// A host as every part of this compares it: lowercase, without the brackets of IPv6 and a name's last dot.
fn plain(host: &str) -> String {
    host.trim_start_matches('[').trim_end_matches(']').trim_end_matches('.').to_ascii_lowercase()
}

fn parse(text: &str) -> Option<Opened> {
    let (host, port) = text.trim().rsplit_once(':')?;
    let port = port.parse().ok().filter(|port| *port != 0)?;
    let bracketed = host.starts_with('[') && host.ends_with(']');
    let host = plain(host);
    let named = !host.is_empty() && host.len() <= 253 && !host.starts_with('-') && host.chars().all(|c| c.is_ascii_alphanumeric() || ".-_".contains(c));
    let good = if bracketed { host.parse::<Ipv6Addr>().is_ok() } else { named };
    good.then_some(Opened { host, port })
}

/// An address and its port as they are kept: `nas.local:5230` or `[fd00::2]:80`.
pub fn address(text: &str) -> Result<String, String> {
    let Opened { host, port } = parse(text).ok_or("Name an address with its port, such as nas.local:5230.")?;
    Ok(if host.contains(':') { format!("[{host}]:{port}") } else { format!("{host}:{port}") })
}

/// Closes the home network to this process, except for `opened`. Said again, it replaces what was open before.
pub fn close(opened: &[String]) {
    *OPENED.write().unwrap() = Some(opened.iter().filter_map(|text| parse(text)).collect());
    // Their open connections could outlive the change.
    crate::fetch::renew();
}

pub(crate) fn is_closed() -> bool {
    OPENED.read().unwrap().is_some()
}

/// Whether `ip` is this machine or in a network that isn't the internet.
fn is_home(ip: IpAddr) -> bool {
    let private = match ip {
        IpAddr::V4(ip) => {
            let [a, b, ..] = ip.octets();
            // 100.64.0.0/10 is what carriers and tailnets use.
            a == 0 || ip.is_private() || ip.is_loopback() || ip.is_link_local() || ip.is_broadcast() || ip.is_multicast() || (a == 100 && (64..128).contains(&b))
        }
        IpAddr::V6(ip) => {
            // The same address in another writing: mapped, or through NAT64.
            let within = ip.to_ipv4_mapped().or_else(|| {
                let [0x64, 0xff9b, 0, 0, 0, 0, high, low] = ip.segments() else { return None };
                Some((((high as u32) << 16) | low as u32).into())
            });
            if let Some(ip) = within {
                return is_home(ip.into());
            }
            let first = ip.segments()[0];
            ip.is_loopback() || ip.is_unspecified() || ip.is_multicast() || first & 0xfe00 == 0xfc00 || first & 0xffc0 == 0xfe80 || first & 0xffc0 == 0xfec0
        }
    };
    // A public address can be this machine's own, too: only then can it be bound.
    private || UdpSocket::bind((ip, 0)).is_ok()
}

/// Stands for the port where only the name is known.
const PORT: &str = "<port>";

fn refusal(host: &str, port: Option<u16>) -> String {
    let port = port.map_or(PORT.to_owned(), |port| port.to_string());
    let host = if host.contains(':') { format!("[{host}]") } else { host.to_owned() };
    format!("{host} is in your server's home network, which is closed. Its administrator can open it: divergent-server open {host}:{port}")
}

pub(crate) fn is_refusal(text: &str) -> bool {
    text.contains(" is in your server's home network, which is closed.") && !text.contains("error")
}

pub(crate) fn with_port(refusal: &str, port: u16) -> String {
    refusal.replace(PORT, &port.to_string())
}

/// Judges `host` and `port` before anything is looked up. A name that wasn't opened passes, and is judged by its
/// addresses ([`of_name`]).
pub(crate) fn check(host: &str, port: u16) -> Result<(), String> {
    let opened = OPENED.read().unwrap();
    let Some(opened) = &*opened else { return Ok(()) };
    let host = plain(host);
    let ip = host.parse::<IpAddr>().ok();
    let same = |one: &Opened| one.host == host || ip.is_some() && one.host.parse().ok() == ip;
    if opened.iter().any(|one| same(one) && one.port == port) {
        return Ok(());
    }
    // An opened name leads home on every port, and only the opened ones are.
    if ip.is_some_and(is_home) || opened.iter().any(same) { Err(refusal(&host, Some(port))) } else { Ok(()) }
}

/// The addresses of a name that may be connected to: all of an opened one's, and no other's in the home network.
fn of_name(name: &str, found: Vec<IpAddr>) -> Result<Vec<IpAddr>, String> {
    let opened = OPENED.read().unwrap();
    let Some(opened) = &*opened else { return Ok(found) };
    let name = plain(name);
    if opened.iter().any(|one| one.host == name) {
        return Ok(found);
    }
    // One such address is enough: which of them is tried isn't decided here.
    if found.iter().any(|ip| is_home(*ip)) { Err(refusal(&name, None)) } else { Ok(found) }
}

/// Looks a name up, and refuses one that leads home.
async fn look_up(name: &str) -> Result<Vec<IpAddr>, String> {
    let found = tokio::net::lookup_host((name, 0)).await.map_err(|e| format!("no address for {name}: {e}"))?;
    of_name(name, found.map(|at| at.ip()).collect())
}

/// The address at which `host` answers on `port`: what connects by itself is given that and no name.
pub(crate) async fn reach(host: &str, port: u16) -> Result<IpAddr, String> {
    check(host, port)?;
    let name = plain(host);
    let found = match name.parse() {
        Ok(ip) => vec![ip],
        Err(_) => match tokio::net::lookup_host((name.as_str(), 0)).await {
            Ok(found) => of_name(&name, found.map(|at| at.ip()).collect()).map_err(|refused| with_port(&refused, port))?,
            Err(_) => return Err(format!("Nothing is called {name}. Check the address.")),
        },
    };
    for ip in found {
        let tried = tokio::time::timeout(std::time::Duration::from_secs(8), tokio::net::TcpStream::connect((ip, port)));
        if matches!(tried.await, Ok(Ok(_))) {
            return Ok(ip);
        }
    }
    Err(format!("Your server can't reach {name} on port {port}."))
}

/// Looks up what every connection of [`crate::fetch`] goes to.
pub(crate) struct Resolver;

impl reqwest::dns::Resolve for Resolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        Box::pin(async move {
            let found = look_up(name.as_str()).await?;
            Ok(Box::new(found.into_iter().map(|ip| SocketAddr::new(ip, 0))) as reqwest::dns::Addrs)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // One test: what is closed is the process's.
    #[test]
    fn home_is_closed_whatever_leads_there_but_for_what_was_opened() {
        let ips = |all: &[&str]| all.iter().map(|ip| ip.parse::<IpAddr>().unwrap()).collect::<Vec<_>>();
        assert!(check("192.168.1.2", 80).is_ok(), "nothing is closed yet");
        close(&["nas.local:5230".into(), "192.168.1.9:8123".into(), "[fd00::2]:80".into(), "nonsense".into()]);
        for home in ["127.0.0.1", "10.1.2.3", "172.16.0.1", "192.168.1.2", "169.254.169.254", "100.100.1.1", "0.0.0.0", "[::1]", "[::]", "[fe80::1]", "[fd00::3]", "[::ffff:192.168.1.2]", "[64:ff9b::a01:203]"] {
            assert!(check(home, 443).is_err(), "{home}");
        }
        for public in ["1.1.1.1", "172.32.0.1", "[2606:4700:4700::1111]", "example.com"] {
            assert!(check(public, 443).is_ok(), "{public}");
        }
        // Opened: that port, by the address as it was opened.
        assert!(check("NAS.local.", 5230).is_ok() && check("nas.local", 22).is_err());
        assert!(check("192.168.1.9", 8123).is_ok() && check("192.168.1.9", 22).is_err());
        assert!(check("[fd00:0::2]", 80).is_ok());
        assert_eq!(of_name("nas.local", ips(&["192.168.1.9"])), Ok(ips(&["192.168.1.9"])));
        assert_eq!(of_name("example.com", ips(&["1.1.1.1"])), Ok(ips(&["1.1.1.1"])));
        assert!(of_name("rebound.example.com", ips(&["1.1.1.1", "192.168.1.9"])).is_err());
        assert_eq!(address(" NAS.local:5230 ").unwrap(), "nas.local:5230");
        assert_eq!(address("[FD00::2]:80").unwrap(), "[fd00::2]:80");
        for bad in ["nas.local", "nas.local:0", "nas.local:70000", ":80", "http://nas.local:80", "-x:80", "fd00::2:80", "a b:80"] {
            assert!(address(bad).is_err(), "{bad}");
        }

        // The same through a request, with a name the system resolves here.
        let ask = |url: &str| crate::runtime().block_on(crate::fetch::client(true).get(url).send()).unwrap_err();
        assert_eq!(crate::fetch::error_text(&ask("http://localhost:9/")), refusal("localhost", Some(9)));
        *OPENED.write().unwrap() = None;
        crate::fetch::renew();
        assert!(!crate::fetch::error_text(&ask("http://localhost:9/")).contains("closed"));
    }
}
