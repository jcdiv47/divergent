//! Tools that a device lends to its person's bots (docs/architecture/server.md "Device tools"). The agent asks for a tool;
//! which device runs it is decided here: the one the request came from if it has the tool, else the one that connected
//! last of those that do. Only that device's answer counts, and with its connection the wait for it ends.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use divergent_host::services::{Answer, Device};
use serde_json::{Value, json};
use tokio::sync::oneshot;

use crate::devices::Clients;
use crate::roster::Members;

/// Somebody may have to answer their system's question first, and a position takes its time.
const WITHIN: Duration = Duration::from_secs(90);

type Waiting = Mutex<HashMap<String, (String, oneshot::Sender<Result<Value, String>>)>>;

pub struct Lent {
    clients: Arc<Clients>,
    members: Arc<Members>,
    waiting: Arc<Waiting>,
}

/// A call that is over, however it ended: nobody waits for it any more.
struct Call(String, Arc<Waiting>);

impl Drop for Call {
    fn drop(&mut self) {
        self.1.lock().unwrap().remove(&self.0);
    }
}

impl Lent {
    pub fn new(clients: Arc<Clients>, members: Arc<Members>) -> Arc<Lent> {
        Arc::new(Lent { clients, members, waiting: Arc::default() })
    }

    /// A device's answer to a call.
    pub fn answered(&self, device: &str, message: &mut Value) {
        let mut waiting = self.waiting.lock().unwrap();
        let id = message["callId"].as_str().unwrap_or_default();
        if waiting.get(id).is_none_or(|(asked, _)| asked != device) {
            return;
        }
        if let Some((_, waiter)) = waiting.remove(id) {
            let _ = waiter.send(match message["error"].as_str() {
                Some(error) => Err(error.chars().take(300).collect()),
                None => Ok(message["result"].take()),
            });
        }
    }

    /// The device's connection ended, and its answers with it.
    pub fn gone(&self, device: &str) {
        self.waiting.lock().unwrap().retain(|_, (asked, _)| asked != device);
    }

    async fn ask(self: Arc<Self>, asked: Value) -> Result<Value, String> {
        let (tool, from) = (asked["tool"].as_str().unwrap_or_default(), asked["device"].as_str());
        let session = self.clients.lends(tool, from).ok_or_else(|| format!("unavailable: none of the user's devices that are connected now has {tool}"))?;
        let device = session.device().to_owned();
        let name = self.members.now().device(&device).map(|device| device.name.clone()).ok_or("unavailable: that device was removed")?;
        let mut random = [0; 12];
        getrandom::fill(&mut random).map_err(|e| e.to_string())?;
        let id: String = random.iter().map(|byte| format!("{byte:02x}")).collect();
        let (sender, answer) = oneshot::channel();
        self.waiting.lock().unwrap().insert(id.clone(), (device.clone(), sender));
        let call = Call(id, self.waiting.clone());
        // `here`: the person is at this device, so it may ask them something.
        session.send(json!({ "type": "tool-call", "callId": call.0, "tool": tool, "args": asked["args"], "here": from == Some(&device) }).to_string());
        match tokio::time::timeout(WITHIN, answer).await {
            Ok(Ok(Ok(result))) => Ok(json!({ "device": name, "result": result })),
            Ok(Ok(Err(error))) => Err(format!("{name}: {error}")),
            Ok(Err(_)) => Err(format!("unavailable: {name} disconnected before it answered")),
            Err(_) => {
                session.send(json!({ "type": "tool-cancel", "callId": call.0 }).to_string());
                Err(format!("unavailable: {name} didn't answer"))
            }
        }
    }
}

/// What the agent's host asks of the device around it: here that is somebody's phone.
pub struct Lending(pub Arc<Lent>);

impl Device for Lending {
    fn call(&self, name: &str, args: Value) -> Option<Answer> {
        (name == "device.tool").then(|| Box::pin(self.0.clone().ask(args)) as Answer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::devices::Session;
    use crate::devices::tests::{PHONE, roster};

    #[test]
    fn a_call_is_answered_by_the_device_it_went_to_and_ends_with_its_connection() {
        let data = std::env::temp_dir().join(format!("divergent-lend-{}", std::process::id()));
        std::fs::create_dir_all(&data).unwrap();
        let members = Arc::new(Members::open(&data, Some(&roster().entries()[0])));
        let clients = Arc::new(Clients::default());
        let lent = Lent::new(clients.clone(), members);
        let ask = || {
            let answer = Lending(lent.clone()).call("device.tool", json!({ "tool": "location_current", "args": { "ask": true }, "device": PHONE })).unwrap();
            divergent_host::runtime().spawn(answer)
        };
        let end = |asked: tokio::task::JoinHandle<Result<Value, String>>| divergent_host::runtime().block_on(asked).unwrap();
        assert!(Lending(lent.clone()).call("location.current", Value::Null).is_none());
        assert!(end(ask()).unwrap_err().starts_with("unavailable: none of"));

        let (phone, lines) = Session::new(PHONE, || {});
        clients.connect(&phone);
        phone.greet(&json!(["location_current"]));
        let next = || serde_json::from_str::<Value>(&lines.recv_timeout(Duration::from_secs(5)).unwrap()).unwrap();
        let asked = ask();
        let call = next();
        assert_eq!((&call["type"], &call["tool"], &call["args"], &call["here"]), (&json!("tool-call"), &json!("location_current"), &json!({ "ask": true }), &json!(true)));
        let answer = json!({ "type": "tool-result", "callId": call["callId"], "result": { "status": "granted" } });
        // Another device can't answer for it, and nothing counts twice.
        lent.answered("0202020202020202", &mut json!({ "callId": call["callId"], "result": "a lie" }));
        lent.answered(PHONE, &mut answer.clone());
        lent.answered(PHONE, &mut answer.clone());
        assert_eq!(end(asked), Ok(json!({ "device": "Phone", "result": { "status": "granted" } })));

        let asked = ask();
        lent.answered(PHONE, &mut json!({ "callId": next()["callId"], "error": "no" }));
        assert_eq!(end(asked), Err("Phone: no".into()));
        let asked = ask();
        next();
        lent.gone(PHONE);
        assert!(end(asked).unwrap_err().contains("disconnected"));
        assert!(lent.waiting.lock().unwrap().is_empty());
        std::fs::remove_dir_all(&data).unwrap();
    }
}
