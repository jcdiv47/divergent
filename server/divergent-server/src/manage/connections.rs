//! The connections the administrator shares (docs/architecture/administration.md "Shared connections"): MCP servers and
//! SSH hosts that are set up once, for everybody or for chosen people. `server.connections` has what the page shows, and
//! `secrets.connections` each one's token or SSH key. A space gets those that are shared with it, with what they need,
//! and may reach their addresses.

use super::*;
use divergent_host::{home, secrets, ssh};

const MOST: usize = 24;
/// What their IDs begin with, which no connection of a person's own does.
const PREFIX: &str = "shared";

fn text(message: &Value, name: &str, most: usize, what: &str) -> Result<String, String> {
    let text = message[name].as_str().unwrap_or_default().trim().to_owned();
    if text.chars().count() > most || text.chars().any(char::is_control) { Err(format!("{what} has at most {most} characters.")) } else { Ok(text) }
}

/// Looks at a host for the page. Not in the manager's own loop, since it takes a while.
pub fn look(message: &Value) -> Result<Value, String> {
    let host = ssh::parse(&json!({ "alias": message["alias"], "port": message["port"] }).to_string())?;
    let (key, fingerprint) = divergent_host::runtime().block_on(ssh::shown(&host))?;
    Ok(json!({ "type": "host", "hostKey": key, "fingerprint": fingerprint }))
}

/// The address and port a connection goes to, as an opened one is kept.
fn address(connection: &Value) -> Option<String> {
    if connection["kind"] == "ssh" {
        let alias = connection["alias"].as_str()?;
        let host = if alias.contains(':') { format!("[{alias}]") } else { alias.to_owned() };
        return home::address(&format!("{host}:{}", connection["port"])).ok();
    }
    let url = reqwest::Url::parse(connection["url"].as_str()?).ok()?;
    home::address(&format!("{}:{}", url.host_str()?, url.port_or_known_default()?)).ok()
}

fn is_for(connection: &Value, id: &str) -> bool {
    connection["people"].as_array().is_none_or(|people| people.iter().any(|person| person == id))
}

/// What the page asked for, checked: everything but the ID and what is secret.
fn checked(message: &Value, spaces: &[String]) -> Result<Value, String> {
    let people = match &message["people"] {
        Value::Null => Value::Null,
        Value::Array(people) if !people.is_empty() && people.iter().all(|id| spaces.iter().any(|space| id == space)) => json!(people),
        _ => return Err("Choose who gets this connection.".into()),
    };
    let description = text(message, "description", 200, "A description")?;
    match message["kind"].as_str() {
        Some("mcp") => {
            let name = text(message, "name", 32, "A name")?;
            if name.is_empty() {
                return Err("Give the server a name.".into());
            }
            let url = text(message, "url", 2000, "An address")?;
            let parsed = reqwest::Url::parse(&url).ok().filter(|url| matches!(url.scheme(), "https" | "http") && url.host_str().is_some());
            let parsed = parsed.ok_or("Enter the server's full address, starting with https://.")?;
            if !parsed.username().is_empty() || parsed.password().is_some() || url.contains(secrets::PLACEHOLDER) {
                return Err("Keep credentials out of the address. The token has a field of its own.".into());
            }
            Ok(json!({ "kind": "mcp", "name": name, "url": url, "description": description, "people": people }))
        }
        Some("ssh") => {
            let host = ssh::parse(&json!({ "alias": message["alias"], "user": message["user"], "port": message["port"], "hostKey": message["hostKey"] }).to_string())?;
            if host.user.is_empty() {
                return Err("Enter the user the bots sign in as.".into());
            }
            if host.key.is_empty() {
                return Err("Look at the host first, and compare its fingerprint.".into());
            }
            Ok(json!({ "kind": "ssh", "name": host.alias, "alias": host.alias, "user": host.user, "port": host.port, "hostKey": host.key, "fingerprint": ssh::fingerprint(&host.key)?, "readOnly": message["readOnly"] == true, "description": description, "people": people }))
        }
        _ => Err("The manager doesn't know that kind of connection.".into()),
    }
}

impl Manager {
    fn connections(&self) -> impl Iterator<Item = &Value> {
        self.store.server["connections"].as_array().into_iter().flatten()
    }

    /// Adds a connection, changes one or removes it.
    pub(super) fn change_connection(&mut self, message: &Value) -> Result<(), String> {
        if self.store.administrator().is_none() {
            return Err("Set the server up first: divergent-server setup.".into());
        }
        let known = |id: &str| self.connections().find(|one| one["id"] == id).cloned();
        let before = match message["id"].as_str() {
            Some(id) => Some(known(id).ok_or("This connection was removed meanwhile.")?),
            None => None,
        };
        if message["do"] == "remove" {
            let gone = before.ok_or("Which connection?")?;
            let id = gone["id"].as_str().unwrap_or_default().to_owned();
            self.keep(|store| {
                store.server["connections"].as_array_mut().into_iter().for_each(|all| all.retain(|one| one["id"] != *id));
                store.secrets["connections"].as_object_mut().into_iter().for_each(|all| drop(all.remove(&id)));
                people::note(store, "unshared", &id, gone["name"].clone());
                Ok(())
            })?;
            self.tell_reach();
            return Ok(());
        }
        let mut new = checked(message, &self.store.spaces())?;
        if before.as_ref().is_some_and(|before| before["kind"] != new["kind"]) {
            return Err("A connection stays of its kind. Add another one.".into());
        }
        let id = match &before {
            Some(before) => before["id"].as_str().unwrap_or_default().to_owned(),
            None if self.connections().count() >= MOST => return Err(format!("A server shares at most {MOST} connections.")),
            // As long as a connection's ID can be.
            None => format!("{PREFIX}{}", people::new_id()?.trim_start_matches('s')),
        };
        // By these names the bots call them.
        let named = |one: &Value| one["name"].as_str().unwrap_or_default().to_lowercase();
        if self.connections().any(|one| one["id"] != *id && one["kind"] == new["kind"] && named(one) == named(&new)) {
            return Err(format!("There is a connection called {} already.", new["name"].as_str().unwrap_or_default()));
        }
        let kept = self.store.secrets["connections"][&id].clone();
        let secret = if new["kind"] == "ssh" {
            // The key stays, so that the line on the host goes on to count.
            match before.as_ref().filter(|_| kept.is_string()) {
                Some(before) => {
                    new["publicKey"] = before["publicKey"].clone();
                    kept
                }
                None => {
                    let (key, line) = ssh::new_key()?;
                    new["publicKey"] = json!(line);
                    json!(key)
                }
            }
        } else {
            match message["token"].as_str().map(str::trim).filter(|token| !token.is_empty()) {
                Some(token) => json!(secrets::typed_token(new["url"].as_str().unwrap_or_default(), token)?),
                // The one that is kept goes to the address it was entered for and no other.
                None if message["forgetToken"] != true && before.as_ref().is_some_and(|before| origin(before) == origin(&new)) => kept,
                None => Value::Null,
            }
        };
        new["id"] = json!(id);
        new["hasToken"] = json!(new["kind"] == "mcp" && secret.is_string());
        new["rev"] = json!(before.as_ref().and_then(|before| before["rev"].as_u64()).unwrap_or(0) + 1);
        self.keep(|store| {
            for (at, empty) in [(&mut store.server["connections"], json!([])), (&mut store.secrets["connections"], json!({}))] {
                if at.is_null() {
                    *at = empty;
                }
            }
            store.secrets["connections"][&id] = secret;
            let name = new["name"].clone();
            let all = store.server["connections"].as_array_mut().ok_or("The list of connections is damaged.")?;
            match all.iter_mut().find(|one| one["id"] == *id) {
                Some(one) => *one = new,
                None => all.push(new),
            }
            people::note(store, if before.is_some() { "reshared" } else { "shared" }, &id, name);
            Ok(())
        })?;
        self.tell_reach();
        Ok(())
    }

    /// What a space may reach beside the internet: its opened addresses, the ports of this machine that stay closed to the
    /// administrator, and the connections shared with it, which also open their addresses.
    pub(super) fn reach_of(&self, id: &str) -> Value {
        let shared: Vec<&Value> = self.connections().filter(|one| is_for(one, id)).collect();
        let mut open = self.home_of(id);
        open.extend(shared.iter().filter_map(|one| address(one)).map(Value::from));
        let shared: Vec<Value> = shared
            .into_iter()
            .map(|one| {
                let mut one = one.clone();
                one["secret"] = self.store.secrets["connections"][one["id"].as_str().unwrap_or_default()].clone();
                // Who else has it is the administrator's to know.
                one.as_object_mut().into_iter().for_each(|one| drop(one.remove("people")));
                one
            })
            .collect();
        let own: Vec<Value> = [&self.store.server["web"]["port"], &self.store.server["webhooks"]["port"]].into_iter().filter(|port| port.is_u64()).cloned().collect();
        let closed = if self.store.administrator().as_deref() == Some(id) { json!(own) } else { Value::Null };
        json!({ "home": open, "closedPorts": closed, "shared": shared })
    }

    /// Tells every space what it may reach now.
    pub(super) fn tell_reach(&self) {
        for id in self.store.running() {
            self.tell_reach_of(&id);
        }
    }

    pub(super) fn tell_reach_of(&self, id: &str) {
        let mut message = self.reach_of(id);
        message["type"] = json!("home");
        self.tell(id, &message);
    }
}

fn origin(connection: &Value) -> Option<String> {
    reqwest::Url::parse(connection["url"].as_str()?).ok().map(|url| secrets::origin_of(&url))
}

/// Somebody was erased: nothing is shared with them any more. What was for them alone is the administrator's to share
/// again, and until then nobody's.
pub fn forget(store: &mut Store, id: &str) {
    for one in store.server["connections"].as_array_mut().into_iter().flatten() {
        one["people"].as_array_mut().into_iter().for_each(|people| people.retain(|person| person != id));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_shared_is_checked_and_opens_its_own_address() {
        let spaces = ["s1".to_owned(), "s2".to_owned()];
        let server = |url: &str| json!({ "kind": "mcp", "name": "Lab", "url": url, "people": ["s1"] });
        let good = checked(&server("http://nas.local:8080/mcp"), &spaces).unwrap();
        assert_eq!(address(&good).unwrap(), "nas.local:8080");
        assert!(is_for(&good, "s1") && !is_for(&good, "s2") && is_for(&json!({ "people": null }), "s2"));
        assert_eq!(address(&server("https://lab.example.ts.net/mcp")).unwrap(), "lab.example.ts.net:443");
        assert_eq!(address(&server("http://[fd00::2]/mcp")).unwrap(), "[fd00::2]:80");
        for bad in ["nas.local", "file:///etc", "https://me:secret@nas.local/", "https://nas.local/?key=pi-host-key:amap"] {
            assert!(checked(&server(bad), &spaces).is_err(), "{bad}");
        }
        for people in [json!([]), json!(["s3"]), json!("s1")] {
            let mut asked = server("https://nas.local/");
            asked["people"] = people;
            assert!(checked(&asked, &spaces).is_err());
        }
        // No host without its key, which somebody compared.
        assert!(checked(&json!({ "kind": "ssh", "alias": "nas.local", "user": "sam" }), &spaces).unwrap_err().contains("fingerprint"));
        assert_eq!(address(&json!({ "kind": "ssh", "alias": "fd00::2", "port": 22 })).unwrap(), "[fd00::2]:22");
    }
}
