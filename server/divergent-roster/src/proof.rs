//! The proof that a person allowed one call of a device's tool (docs/architecture/server.md "Device tools"). For what
//! always asks, a device doesn't take the space's word: the space passes on the signed Allow, and the device checks it
//! against the roster it verified itself, for exactly the call it is asked to make.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{Roster, canonical};

/// The tools of devices that run only with a proof.
pub const PROVEN: [&str; 5] = ["calendar_update_event", "alarms_set", "alarms_cancel", "photos_search", "health_query"];

/// How long a signed Allow counts, in ms: before and after its time, since clocks differ.
pub const COUNTS_FOR: u64 = 10 * 60 * 1000;

/// What an approval is for: this tool with exactly these arguments. The agent works it out the same way.
pub fn call_key(tool: &str, args: &Value) -> String {
    let mut text = String::new();
    canonical(&json!([tool, args]), &mut text);
    Sha256::digest(text.as_bytes()).iter().map(|byte| format!("{byte:02x}")).collect()
}

/// A proof, of a device's message that allows something; `None` for any other. It is only as good as its signature.
pub fn of(device: &str, message: &Value) -> Option<Value> {
    let command = if message["type"] == "bot-request" { &message["command"] } else { message };
    (command["type"] == "approval" && command["allow"] == true && message["signature"].is_string())
        .then(|| json!({ "device": device, "requestId": message["requestId"], "command": command, "signature": message["signature"] }))
}

/// Whether `proof` allows this call now. Resolves the ID it counts under, once.
pub fn check(roster: &Roster, proof: &Value, tool: &str, args: &Value, now: u64) -> Result<String, &'static str> {
    let refused = "This device wants the user's own approval for that, and it didn't come with the call.";
    let text = |name: &str| proof[name].as_str().ok_or(refused);
    let (device, id, command) = (text("device")?, text("requestId")?, &proof["command"]);
    if command["type"] != "approval" || command["allow"] != true || command["key"] != call_key(tool, args) || !roster.signed(device, id, command, text("signature")?) {
        return Err(refused);
    }
    let made: u64 = id.split_once('-').and_then(|(made, _)| made.parse().ok()).ok_or(refused)?;
    if made.abs_diff(now) > COUNTS_FOR { Err("The user's approval is too old. Ask them again.") } else { Ok(id.to_owned()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::command_bytes;
    use crate::tests::{begun, id, sign};

    #[test]
    fn a_proof_is_one_devices_yes_to_one_call() {
        // As core/src/agent/approvals.ts writes it (core/test/approvals_test.ts has the same).
        let args = json!({ "revision": "r", "id": "e1", "title": "Zoë \"x\"\n" });
        assert_eq!(call_key("calendar_update_event", &args), "d695e4b1df533664d691a44dd122f4f4c588b7587d178e84de0604e66238f98a");
        let roster = begun();
        let now = 1_800_000_000_000;
        let allow = |change: &dyn Fn(&mut Value), seed: u8| {
            let mut command = json!({ "type": "approval", "id": "a", "key": call_key("calendar_update_event", &args), "allow": true, "always": false });
            change(&mut command);
            let request = format!("{now}-x");
            let signature = sign(seed, &command_bytes(roster.space(), &request, &command));
            of(&id(1), &json!({ "type": "bot-request", "botId": "b", "requestId": request, "command": command, "signature": signature }))
        };
        let good = allow(&|_| {}, 1).unwrap();
        let ask = |proof: &Value, args: &Value, now: u64| check(&roster, proof, "calendar_update_event", args, now);
        assert_eq!(ask(&good, &args, now + 5), Ok(format!("{now}-x")));
        assert!(ask(&good, &json!({ "id": "e1", "revision": "r", "title": "Other" }), now).is_err());
        assert!(check(&roster, &good, "calendar_create_event", &args, now).is_err());
        assert!(ask(&good, &args, now + COUNTS_FOR + 1).is_err());
        assert!(ask(&allow(&|_| {}, 2).unwrap(), &args, now).is_err(), "somebody else's key");
        assert!(ask(&Value::Null, &args, now).is_err());
        assert_eq!(allow(&|command| command["allow"] = json!(false), 1), None);
        // Turned into a yes afterwards.
        let mut no = good.clone();
        no["command"]["always"] = json!(true);
        assert!(ask(&no, &args, now).is_err());
        assert_eq!(of("d", &json!({ "type": "approval", "allow": true })), None);
    }
}
