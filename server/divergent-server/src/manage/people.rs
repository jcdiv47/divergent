//! Who is on the server (docs/architecture/administration.md "People"): adding, suspending, removing and erasing. The
//! administrator's page asks for these over the manager's socket, as the terminal does.
//!
//! A person's record says what holds for them: `suspended`, `removed` (when), and `erase` once their space is to delete
//! itself. The manager can't read or delete a space's files, which belong to another account.

use super::*;

/// How long somebody who was removed can be brought back.
const KEPT: u64 = 30 * 24 * 60 * 60 * 1000;
/// When a person who is gone has no backup left that is worth keeping, and when nobody looks for them any more.
const AGED: u64 = 35 * 24 * 60 * 60 * 1000;
const MOST_PEOPLE: usize = 32;
const MOST_LOGGED: usize = 500;

pub fn is_active(person: &Value) -> bool {
    person["suspended"] != true && person["removed"].is_null()
}

/// Whether the space has to run: somebody uses it, or it has yet to delete itself.
pub fn runs(person: &Value) -> bool {
    is_active(person) || person["erase"] == true
}

fn state(person: &Value) -> &'static str {
    match person {
        _ if person["erase"] == true => "erasing",
        _ if !person["removed"].is_null() => "removed",
        _ if person["suspended"] == true => "suspended",
        _ => "active",
    }
}

/// What the status says of a person beside how their space is.
pub fn describe(person: &Value) -> Value {
    json!({ "administrator": person["administrator"] == true, "state": state(person), "erasedAt": person["removed"].as_u64().map(|at| at + KEPT) })
}

fn name_of(message: &Value) -> Result<String, String> {
    let name = message["name"].as_str().unwrap_or_default().trim().to_owned();
    if (1..=64).contains(&name.chars().count()) && !name.chars().any(char::is_control) { Ok(name) } else { Err("A name has 1 to 64 characters.".into()) }
}

impl Manager {
    /// Changes what is kept, all of it or nothing.
    pub(super) fn keep(&mut self, change: impl FnOnce(&mut Store) -> Result<(), String>) -> Result<(), String> {
        let before = (self.store.server.clone(), self.store.secrets.clone());
        let done = change(&mut self.store).and_then(|()| self.store.save());
        if done.is_err() {
            (self.store.server, self.store.secrets) = before;
        }
        done
    }

    /// The administration log: what, for whom and when.
    pub(super) fn record(&mut self, what: &str, id: &str) {
        let name = self.store.person(id).map_or(Value::Null, |person| person["name"].clone());
        note(&mut self.store, what, id, name);
        let _ = self.store.save().inspect_err(|error| log::error!("{error}"));
    }

    /// An empty space for somebody new. Resolves its ID.
    pub(super) fn add_person(&mut self, message: &Value) -> Result<String, String> {
        if self.store.administrator().is_none() {
            return Err("Set the server up first: divergent-server setup.".into());
        }
        let name = name_of(message)?;
        if self.store.spaces().len() >= MOST_PEOPLE {
            return Err(format!("A server has at most {MOST_PEOPLE} people."));
        }
        let id = new_id()?;
        let tunnel = Config::new(self.store.server["relay"]["region"].clone())?.into_value();
        self.keep(|store| {
            store.secrets["tunnels"][&id] = tunnel;
            store.server["people"].as_array_mut().ok_or("The list of people is damaged.")?.push(json!({ "id": id, "name": name }));
            note(store, "added", &id, json!(name));
            Ok(())
        })?;
        self.start(&id);
        Ok(id)
    }

    /// Everything else that is done to a person.
    pub(super) fn change_person(&mut self, message: &Value) -> Result<(), String> {
        let (id, what) = (message["id"].as_str().unwrap_or_default().to_owned(), message["do"].as_str().unwrap_or_default().to_owned());
        let person = self.store.person(&id).ok_or("There is no such person.")?.clone();
        let now = state(&person);
        if person["administrator"] == true && what != "rename" {
            return Err("The administrator can't be suspended or removed.".into());
        }
        if now == "erasing" && what != "erase" {
            return Err("This person's space is being erased.".into());
        }
        match (what.as_str(), now) {
            ("rename", _) => {
                let name = name_of(message)?;
                self.set(&id, "renamed", |person| person["name"] = json!(name))
            }
            ("suspend", "active") => {
                self.set(&id, "suspended", |person| person["suspended"] = json!(true))?;
                self.shut(&id)
            }
            ("resume", "suspended") | ("restore", "removed") => {
                self.set(&id, if what == "resume" { "resumed" } else { "restored" }, |person| {
                    (person["suspended"], person["removed"]) = (Value::Null, Value::Null);
                })?;
                self.admit();
                self.start(&id);
                Ok(())
            }
            // Nobody ever used it: there is nothing to bring back.
            ("remove", "active") if self.spaces.get(&id).is_some_and(|space| space.health["joined"] == false) => self.erase(&id),
            ("remove", "active" | "suspended") => {
                let at = crate::now();
                self.set(&id, "removed", |person| person["removed"] = json!(at))?;
                self.shut(&id)
            }
            ("erase", "removed" | "erasing") => self.erase(&id),
            _ => Err("That can't be done to this person now. Look at the list again.".into()),
        }
    }

    fn set(&mut self, id: &str, what: &str, change: impl FnOnce(&mut Value)) -> Result<(), String> {
        self.keep(|store| {
            let person = store.person(id).ok_or("There is no such person.")?;
            change(person);
            let name = person["name"].clone();
            note(store, what, id, name);
            Ok(())
        })
    }

    /// Ends a space, which locks it, and has the relay turn its devices away.
    fn shut(&mut self, id: &str) -> Result<(), String> {
        if self.pairing.as_ref().is_some_and(|waiting| waiting.space == id) {
            self.end_pairing(&json!({ "type": "failed", "error": "This person was suspended or removed meanwhile." }));
        }
        self.admit();
        // It may take a moment to end, and hears nothing more: what comes next is for the one that starts after it. One that
        // goes on all the same connects again, and is told again to stop, or is let in if it may run by then.
        if let Some(space) = self.spaces.get_mut(id) {
            if let Some(connection) = space.connection.take() {
                connection.end();
            }
            space.health = Value::Null;
        }
        self.launcher.lock().unwrap().stop(id).map_err(|error| format!("It is noted, but the space didn't stop: {error}"))
    }

    /// Has a space delete all it has. It says when it did, also after either of them started again.
    fn erase(&mut self, id: &str) -> Result<(), String> {
        if self.pairing.as_ref().is_some_and(|waiting| waiting.space == id) {
            self.end_pairing(&json!({ "type": "failed", "error": "This person was removed meanwhile." }));
        }
        let at = crate::now();
        self.set(id, "erase", |person| {
            person["erase"] = json!(true);
            if person["removed"].is_null() {
                person["removed"] = json!(at);
            }
        })?;
        self.not_erased.remove(id);
        self.admit();
        if !self.tell(id, &json!({ "type": "erase" })) {
            self.start(id);
        }
        Ok(())
    }

    /// The space deleted itself.
    pub(super) fn erased(&mut self, id: &str) {
        // Nobody asked it to.
        if self.store.person(id).is_none_or(|person| person["erase"] != true) {
            return log::error!("space {id} says it is erased, and wasn't asked to");
        }
        let done = self.keep(|store| {
            let name = store.person(id).map_or(Value::Null, |person| person["name"].clone());
            store.server["people"].as_array_mut().ok_or("The list of people is damaged.")?.retain(|person| person["id"] != id);
            if let Some(tunnels) = store.secrets["tunnels"].as_object_mut() {
                tunnels.remove(id);
            }
            // Only for the backups there may be.
            if !store.server["backup"]["folder"].is_null() {
                if !store.server["gone"].is_array() {
                    store.server["gone"] = json!([]);
                }
                store.server["gone"].as_array_mut().into_iter().for_each(|gone| gone.push(json!({ "id": id, "at": crate::now() })));
            }
            connections::forget(store, id);
            note(store, "erased", id, name);
            Ok(())
        });
        if let Err(error) = done {
            return log::error!("{error}");
        }
        log::info!("space {id} is erased");
        self.spaces.remove(id);
        self.not_erased.remove(id);
        self.not_restored.remove(id);
        let _ = self.launcher.lock().unwrap().stop(id).inspect_err(|error| log::warn!("space {id}: {error}"));
        self.admit();
    }

    /// Those whose thirty days are over.
    pub(super) fn erase_if_due(&mut self) {
        let now = crate::now();
        let people = self.store.server["people"].as_array().into_iter().flatten();
        let due: Vec<String> = people.filter(|person| person["erase"] != true && person["removed"].as_u64().is_some_and(|at| now > at + KEPT)).filter_map(|person| person["id"].as_str().map(str::to_owned)).collect();
        for id in due {
            let _ = self.erase(&id).inspect_err(|error| log::error!("space {id} isn't erased: {error}"));
        }
    }

    /// People who were erased so long ago that their backups go too.
    pub(super) fn aged(&self) -> Vec<String> {
        let now = crate::now();
        let gone = self.store.server["gone"].as_array().into_iter().flatten();
        gone.filter(|gone| gone["at"].as_u64().is_some_and(|at| now > at + AGED)).filter_map(|gone| gone["id"].as_str().map(str::to_owned)).collect()
    }
}

pub fn note(store: &mut Store, what: &str, id: &str, name: Value) {
    if !store.server["log"].is_array() {
        store.server["log"] = json!([]);
    }
    if let Some(log) = store.server["log"].as_array_mut() {
        log.push(json!({ "at": crate::now(), "what": what, "id": id, "name": name }));
        let over = log.len().saturating_sub(MOST_LOGGED);
        log.drain(..over);
    }
}

pub fn new_id() -> Result<String, String> {
    let mut random = [0; 5];
    getrandom::fill(&mut random).map_err(|e| e.to_string())?;
    Ok(std::iter::once("s".to_owned()).chain(random.iter().map(|byte| format!("{byte:02x}"))).collect())
}
