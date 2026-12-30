//! What a server's spaces may connect to beside the internet (docs/architecture/administration.md "Tools"). A person's
//! bots reach neither the machine they run on nor the network it is in, whatever name leads there, but for single
//! addresses with their port: those the administrator opened, or that a shared connection has. The administrator's own
//! bots reach what the machine can, except Divergent's own ports on it.
//!
//! An address is judged when it is connected to: a name by what it resolves to at that moment. A host that isn't
//! [`close`]d, as the app's own, connects anywhere.

use std::net::{IpAddr, Ipv6Addr, SocketAddr, ToSocketAddrs, UdpSocket};
use std::sync::RwLock;

/// `None` while nothing is closed.
static RULES: RwLock<Option<Rules>> = RwLock::new(None);

struct Rules {
    opened: Vec<Opened>,
    /// In the administrator's space, the ports of this machine that stay closed there.
    administrator: Option<Vec<u16>>,
}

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

/// Closes the machine and its network to this process, except for `opened`. In the administrator's space only the ports
/// they name are closed, on this machine. Said again, it replaces what held before.
pub fn close(opened: &[String], administrator: Option<Vec<u16>>) {
    *RULES.write().unwrap() = Some(Rules { opened: opened.iter().filter_map(|text| parse(text)).collect(), administrator });
    // Their open connections could outlive the change.
    crate::fetch::renew();
}

pub(crate) fn is_closed() -> bool {
    RULES.read().unwrap().is_some()
}

#[derive(Clone, Copy, PartialEq)]
enum Place {
    Machine,
    /// Link-local and the like, which nobody's bots need: a cloud's machine gets its credentials from one.
    Link,
    Home,
    Elsewhere,
}

fn place(ip: IpAddr) -> Place {
    let place = match ip {
        IpAddr::V4(ip) => {
            let [a, b, ..] = ip.octets();
            match () {
                _ if a == 0 || ip.is_loopback() => Place::Machine,
                _ if ip.is_link_local() || ip.is_broadcast() || ip.is_multicast() => Place::Link,
                // 100.64.0.0/10 is what carriers and tailnets use.
                _ if ip.is_private() || (a == 100 && (64..128).contains(&b)) => Place::Home,
                _ => Place::Elsewhere,
            }
        }
        IpAddr::V6(ip) => {
            // The same address in another writing: mapped, or through NAT64.
            let within = ip.to_ipv4_mapped().or_else(|| {
                let [0x64, 0xff9b, 0, 0, 0, 0, high, low] = ip.segments() else { return None };
                Some((((high as u32) << 16) | low as u32).into())
            });
            if let Some(ip) = within {
                return self::place(ip.into());
            }
            let first = ip.segments()[0];
            match () {
                _ if ip.is_loopback() || ip.is_unspecified() => Place::Machine,
                _ if ip.is_multicast() || first & 0xffc0 == 0xfe80 => Place::Link,
                _ if first & 0xfe00 == 0xfc00 || first & 0xffc0 == 0xfec0 => Place::Home,
                _ => Place::Elsewhere,
            }
        }
    };
    // Any other address is this machine's own if it can be bound.
    if matches!(place, Place::Home | Place::Elsewhere) && UdpSocket::bind((ip, 0)).is_ok() { Place::Machine } else { place }
}

impl Rules {
    fn opens(&self, host: &str, port: u16) -> bool {
        let ip = host.parse::<IpAddr>().ok();
        self.opened.iter().any(|one| one.port == port && (one.host == host || ip.is_some() && one.host.parse().ok() == ip))
    }

    /// Where `ip` is, if it is closed. Without a port, only what is closed on every one.
    fn closes(&self, ip: IpAddr, port: Option<u16>) -> Option<Place> {
        let place = place(ip);
        let closed = match (&self.administrator, place) {
            (_, Place::Elsewhere) | (Some(_), Place::Home) => false,
            (None, _) | (Some(_), Place::Link) => true,
            (Some(ports), Place::Machine) => port.is_some_and(|port| ports.contains(&port)),
        };
        closed.then_some(place)
    }
}

/// Stands for the port where only the name is known.
const PORT: &str = "<port>";

fn refusal(host: &str, port: Option<u16>, place: Place) -> String {
    let port = port.map_or(PORT.to_owned(), |port| port.to_string());
    let host = if host.contains(':') { format!("[{host}]") } else { host.to_owned() };
    if place == Place::Machine {
        return format!("{host} is your server itself, which is closed. Its administrator can open it: divergent-server open {host}:{port}");
    }
    format!("{host} is in your server's home network, which is closed. Its administrator can open it: divergent-server open {host}:{port}")
}

pub(crate) fn is_refusal(text: &str) -> bool {
    [" is your server itself, which is closed.", " is in your server's home network, which is closed."].iter().any(|said| text.contains(said)) && !text.contains("error")
}

pub(crate) fn with_port(refusal: &str, port: u16) -> String {
    refusal.replace(PORT, &port.to_string())
}

/// Judges `host` and `port` before anything is connected to. A name is judged by its addresses once those are looked up
/// ([`of_name`]), where the port isn't known: what depends on it is judged here.
pub(crate) fn check(host: &str, port: u16) -> Result<(), String> {
    let rules = RULES.read().unwrap();
    let Some(rules) = &*rules else { return Ok(()) };
    let host = plain(host);
    if rules.opens(&host, port) {
        return Ok(());
    }
    let closed = match host.parse::<IpAddr>() {
        Ok(ip) => rules.closes(ip, Some(port)),
        Err(_) if rules.opened.iter().any(|one| one.host == host) || rules.administrator.as_ref().is_some_and(|ports| ports.contains(&port)) => {
            let found = (host.as_str(), port).to_socket_addrs().ok();
            found.into_iter().flatten().find_map(|at| rules.closes(at.ip(), Some(port)))
        }
        Err(_) => None,
    };
    closed.map_or(Ok(()), |place| Err(refusal(&host, Some(port), place)))
}

/// The addresses of a name that may be connected to: all of an opened one's, and no closed ones of another's.
fn of_name(name: &str, found: Vec<IpAddr>) -> Result<Vec<IpAddr>, String> {
    let rules = RULES.read().unwrap();
    let Some(rules) = &*rules else { return Ok(found) };
    let name = plain(name);
    if rules.opened.iter().any(|one| one.host == name) {
        return Ok(found);
    }
    // One such address is enough: which of them is tried isn't decided here.
    match found.iter().find_map(|ip| rules.closes(*ip, None)) {
        Some(place) => Err(refusal(&name, None, place)),
        None => Ok(found),
    }
}

/// Looks a name up, and refuses one that leads where it is closed.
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
    fn a_person_reaches_what_was_opened_and_the_administrator_all_but_divergents_ports() {
        let ips = |all: &[&str]| all.iter().map(|ip| ip.parse::<IpAddr>().unwrap()).collect::<Vec<_>>();
        let machine = ["127.0.0.1", "127.1.2.3", "0.0.0.0", "[::1]", "[::]", "[::ffff:127.0.0.1]", "[64:ff9b::7f00:1]"];
        let link = ["169.254.169.254", "[fe80::1]", "224.0.0.1"];
        let home = ["10.1.2.3", "172.16.0.1", "192.168.1.2", "100.100.1.1", "[fd00::3]", "[::ffff:192.168.1.2]", "[64:ff9b::a01:203]"];
        let public = ["1.1.1.1", "172.32.0.1", "[2606:4700:4700::1111]", "example.com"];
        assert!(check("127.0.0.1", 80).is_ok(), "nothing is closed yet");

        close(&["nas.local:5230".into(), "192.168.1.9:8123".into(), "[fd00::2]:80".into(), "localhost:5230".into(), "nonsense".into()], None);
        for closed in machine.iter().chain(&link).chain(&home) {
            assert!(is_refusal(&check(closed, 443).unwrap_err()), "{closed}");
        }
        for open in public {
            assert!(check(open, 443).is_ok(), "{open}");
        }
        assert!(check("127.0.0.1", 443).unwrap_err().contains("is your server itself") && check("192.168.1.2", 443).unwrap_err().contains("home network"));
        // Opened: that port, by the address as it was opened.
        assert!(check("NAS.local.", 5230).is_ok());
        assert!(check("LOCALHOST.", 5230).is_ok() && check("localhost", 22).is_err());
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

        // The administrator's space.
        close(&[], Some(vec![8720]));
        for open in machine.iter().chain(&home).chain(&public) {
            assert!(check(open, 443).is_ok(), "{open}");
        }
        for own in machine.iter().chain(&["localhost"]) {
            assert!(check(own, 8720).is_err(), "{own}");
        }
        assert!(check("192.168.1.2", 8720).is_ok() && link.iter().all(|ip| check(ip, 80).is_err()));
        assert!(of_name("nas.local", ips(&["192.168.1.9"])).is_ok() && of_name("cloud", ips(&["169.254.169.254"])).is_err());

        // The same through a request, with a name the system resolves here.
        close(&[], None);
        let ask = |url: &str| crate::runtime().block_on(crate::fetch::client(true).get(url).send()).unwrap_err();
        assert_eq!(crate::fetch::error_text(&ask("http://localhost:9/")), refusal("localhost", Some(9), Place::Machine));
        close(&[], Some(vec![]));
        assert!(!crate::fetch::error_text(&ask("http://localhost:9/")).contains("closed"));
        *RULES.write().unwrap() = None;
        crate::fetch::renew();
        assert!(!crate::fetch::error_text(&ask("http://localhost:9/")).contains("closed"));
    }
}
