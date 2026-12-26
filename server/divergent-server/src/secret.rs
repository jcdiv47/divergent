//! A person's own keys, typed on one of their devices (docs/architecture/trust.md "Secrets"). They go from the device's
//! native side to the space's secret store and never to the agent, which only hears that something changed. A model key is
//! tried first with a small request to its provider; one that is refused isn't kept, and the one before it stays.

use std::time::Duration;

use divergent_host::{runtime, secrets};
use serde_json::Value;
use zeroize::Zeroizing;

/// Less than a device waits for its answer.
const WITHIN: Duration = Duration::from_secs(15);

/// What a `secret` message asks for: the service, and its new key or none to remove the one it has. No other copy of the
/// key stays behind in the message.
pub fn read(message: &mut Value) -> Result<(String, Option<Zeroizing<String>>), String> {
    let value = match message["value"].take() {
        Value::Null => None,
        Value::String(value) => Some(Zeroizing::new(value)),
        _ => return Err("The key has invalid characters".into()),
    };
    let service = message["service"].as_str().unwrap_or_default().to_owned();
    if !secrets::SERVICES.contains(&service.as_str()) {
        return Err(format!("Unknown service {service}"));
    }
    if value.as_ref().is_some_and(|value| value.is_empty() || value.len() > 512 || !value.bytes().all(|byte| byte.is_ascii_graphic())) {
        return Err("The key has invalid characters".into());
    }
    Ok((service, value))
}

/// A model provider's name, and the address that answers only to a good key and costs nothing. The other services have none.
fn provider(service: &str) -> Option<(&'static str, &'static str)> {
    match service {
        "openai" => Some(("OpenAI", "https://api.openai.com/v1/models")),
        "openrouter" => Some(("OpenRouter", "https://openrouter.ai/api/v1/key")),
        "deepseek" => Some(("DeepSeek", "https://api.deepseek.com/models")),
        _ => None,
    }
}

/// Asks the provider whether it takes the key. This waits for the answer.
pub fn try_key(service: &str, key: &str) -> Result<(), String> {
    let Some((name, address)) = provider(service) else { return Ok(()) };
    // The tests have a provider of their own. No release looks for one.
    #[cfg(debug_assertions)]
    let own = std::env::var("DIVERGENT_TEST_PROVIDER").ok();
    #[cfg(debug_assertions)]
    let address = own.as_deref().unwrap_or(address);
    let asked = runtime().block_on(async {
        // A redirect could take the key elsewhere.
        let client = reqwest::Client::builder().redirect(reqwest::redirect::Policy::none()).timeout(WITHIN).user_agent("Divergent/0.1").build()?;
        let answer = client.get(address).bearer_auth(key).send().await?;
        let status = answer.status().as_u16();
        // Only this answer has to be read to be understood.
        let text = if status == 403 { answer.text().await? } else { String::new() };
        Ok::<_, reqwest::Error>((status, text))
    });
    match asked {
        // It knows the key: a limit is reached, or the account is out of money.
        Ok((200..=299 | 402 | 429, _)) => Ok(()),
        // An OpenAI key can be limited to answering.
        Ok((403, text)) if text.contains("Missing scopes") => Ok(()),
        Ok((401, _)) => Err(format!("{name} didn't accept this key. Copy it again and paste the whole thing.")),
        Ok((403, _)) => Err(format!("{name} refuses your server or this account, so the key wasn't saved.")),
        Ok((status, _)) => {
            log::warn!("a key couldn't be tried: {service} answered {status}");
            Err(format!("{name} couldn't check the key, so it wasn't saved. Try again later."))
        }
        Err(_) => Err(format!("Your server can't reach {name}, so the key wasn't saved. Try again.")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_message_names_a_known_service_and_a_whole_key() {
        let mut message = json!({ "type": "secret", "service": "deepseek", "value": "sk-1" });
        let (service, key) = read(&mut message).unwrap();
        assert_eq!((service.as_str(), key.unwrap().as_str(), message["value"].clone()), ("deepseek", "sk-1", Value::Null));
        assert!(read(&mut json!({ "service": "brave" })).unwrap().1.is_none());
        for service in ["mcp-abcd12", "private-webhook-key", "../deepseek", ""] {
            assert!(read(&mut json!({ "service": service, "value": "k" })).is_err(), "{service}");
        }
        for value in [json!(""), json!("a b"), json!("a\nb"), json!("schlüssel"), json!("k".repeat(513)), json!(7), json!(["k"])] {
            assert!(read(&mut json!({ "service": "openai", "value": value })).is_err(), "{value}");
        }
    }
}
