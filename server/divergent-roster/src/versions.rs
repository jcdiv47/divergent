//! Which versions of the client protocol are spoken (docs/architecture/server.md "Client protocol"). An app and a server
//! update separately, so each names the oldest and the newest it speaks, and both use the newest they share.

use serde_json::{Value, json};

/// What this build speaks. A change that isn't only an added field is a new version, and a server goes on speaking the one
/// before it.
pub const OLDEST: u64 = 1;
pub const NEWEST: u64 = 1;

/// Who has to be updated when nothing is shared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Behind {
    /// This side.
    Us,
    Them,
}

/// A debug build speaks what `DIVERGENT_DEV_VERSIONS` says (`2,3`), to try a side that is older or newer.
fn range() -> (u64, u64) {
    let said = if cfg!(debug_assertions) { std::env::var("DIVERGENT_DEV_VERSIONS").ok() } else { None };
    said.and_then(|text| text.split_once(',').and_then(|(from, to)| Some((from.parse().ok()?, to.parse().ok()?)))).unwrap_or((OLDEST, NEWEST))
}

/// As `hello` and `outdated` carry them.
pub fn ours() -> Value {
    let (oldest, newest) = range();
    json!([oldest, newest])
}

/// The version to use with a side that speaks `theirs`. One that names none speaks the first.
pub fn shared(theirs: &Value) -> Result<u64, Behind> {
    between(range(), theirs)
}

fn between((oldest, newest): (u64, u64), theirs: &Value) -> Result<u64, Behind> {
    let (from, to) = match (theirs[0].as_u64(), theirs[1].as_u64()) {
        (Some(from), Some(to)) => (from, to),
        _ => (1, 1),
    };
    if from > newest {
        Err(Behind::Us)
    } else if to < oldest {
        Err(Behind::Them)
    } else {
        Ok(to.min(newest))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_newest_both_speak_is_used_and_with_none_the_older_side_is_behind() {
        assert_eq!(between((1, 2), &json!([2, 3])), Ok(2));
        assert_eq!(between((2, 3), &json!([1, 2])), Ok(2));
        assert_eq!(between((1, 1), &Value::Null), Ok(1));
        assert_eq!(between((1, 2), &json!([3, 4])), Err(Behind::Us));
        assert_eq!(between((3, 4), &json!([1, 2])), Err(Behind::Them));
        assert_eq!(between((2, 3), &Value::Null), Err(Behind::Them));
        assert!(shared(&ours()).is_ok());
    }
}
