use serde::{Deserialize, Serialize};
use std::borrow::Cow;

/// Which harness wrote a session.
///
/// Open on purpose: a ledger or a synced record can name a harness only a
/// newer version knows, and that name is kept as it is. The default is Claude
/// Code, the only harness before ids were recorded, so an absent id means it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct HarnessId(Cow<'static, str>);

impl HarnessId {
    pub const CLAUDE_CODE: Self = Self::known("claude-code");

    /// The id of an adapter in this build.
    pub const fn known(id: &'static str) -> Self {
        Self(Cow::Borrowed(id))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// For `skip_serializing_if`: Claude Code is written as an absent field.
    pub fn is_default(&self) -> bool {
        *self == Self::CLAUDE_CODE
    }
}

impl Default for HarnessId {
    fn default() -> Self {
        Self::CLAUDE_CODE
    }
}

impl std::fmt::Display for HarnessId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unknown_id_round_trips_and_an_absent_one_is_claude_code() {
        #[derive(Serialize, Deserialize)]
        struct Row {
            #[serde(default, skip_serializing_if = "HarnessId::is_default")]
            harness: HarnessId,
        }
        let newer = r#"{"harness":"from-the-future"}"#;
        let row: Row = serde_json::from_str(newer).unwrap();
        assert_eq!(row.harness.as_str(), "from-the-future");
        assert_eq!(serde_json::to_string(&row).unwrap(), newer);

        let row: Row = serde_json::from_str("{}").unwrap();
        assert_eq!(row.harness, HarnessId::CLAUDE_CODE);
        assert_eq!(serde_json::to_string(&row).unwrap(), "{}");
    }
}
