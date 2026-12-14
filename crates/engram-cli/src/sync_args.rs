//! The flags of `engramdb sync` and `engramdb daemon run` that set
//! `[remote]` and `[sync]` settings (flag > `ENGRAMDB_*` env > global
//! config file > default; see `engram_types::settings`). They are kept for
//! the process (`engram_storage::config::set_sync_flags`), so every store
//! the command opens and every sync it runs reads the same values.

use std::path::PathBuf;

use clap::Args;
use engramdb::types::config::{RemoteOverrides, SyncOverrides, TranscriptsFetch};
use engramdb::types::settings::parse_bool;

/// The kinds `--sync-kinds` names, each a `[sync]` switch.
const SYNC_KINDS: &[&str] = &[
    "shared",
    "personal",
    "global",
    "groups",
    "transcripts",
    "usage",
    "hook_stats",
    "ledger",
    "summaries",
];

/// `[remote]` and `[sync]` flags.
#[derive(Args, Debug, Clone, Default, PartialEq)]
pub struct SyncArgs {
    /// The server to sync with [config: remote.url; env: ENGRAMDB_REMOTE_URL]
    #[arg(long, value_name = "URL", global = true)]
    pub url: Option<String>,

    /// File of extra request headers, mode 0600 [config: remote.headers_file; env: ENGRAMDB_REMOTE_HEADERS_FILE]
    #[arg(long, value_name = "PATH", global = true)]
    pub headers_file: Option<PathBuf>,

    /// Seconds before a request to the server times out [config: remote.request_timeout_secs; default: 30]
    #[arg(long, value_name = "SECS", global = true)]
    pub request_timeout_secs: Option<u64>,

    /// Seconds between the daemon's pulls [config: remote.pull_interval_secs; default: 60]
    #[arg(long, value_name = "SECS", global = true)]
    pub pull_interval_secs: Option<u64>,

    /// Milliseconds the daemon waits for more writes before a push [config: remote.push_debounce_ms; default: 1000]
    #[arg(long, value_name = "MS", global = true)]
    pub push_debounce_ms: Option<u64>,

    /// Keep the daemon running for sync while no session is connected [config: remote.keep_daemon_for_sync; default: false]
    #[arg(long, value_name = "BOOL", num_args = 0..=1, default_missing_value = "true", value_parser = parse_bool, global = true)]
    pub keep_for_sync: Option<bool>,

    /// Turn sync on [config: sync.enabled; default: on when remote.url is set]
    #[arg(long, overrides_with = "no_sync", global = true)]
    pub sync: bool,

    /// Turn sync off
    #[arg(long, overrides_with = "sync", global = true)]
    pub no_sync: bool,

    /// Days of ops kept before they fold into the snapshot [config: sync.keep_ops_days; default: 30]
    #[arg(long, value_name = "DAYS", global = true)]
    pub keep_ops_days: Option<u32>,

    /// Size in bytes at which an op-log segment is closed and compressed [config: sync.segment_bytes; default: 4 MiB]
    #[arg(long, value_name = "BYTES", global = true)]
    pub segment_bytes: Option<u64>,

    /// This device's name [config: sync.device_label; default: the host name]
    #[arg(long, value_name = "NAME", global = true)]
    pub device_label: Option<String>,

    /// The only kinds to replicate, comma-separated: shared, personal, global, groups, transcripts, usage, hook_stats, ledger, summaries [config: sync.<kind>; default: all]
    #[arg(long, value_name = "KINDS", value_delimiter = ',', global = true)]
    pub sync_kinds: Option<Vec<String>>,

    /// How transcript copies are fetched: lazy or eager [config: sync.transcripts_fetch; default: lazy]
    #[arg(long, value_name = "MODE", value_parser = parse_fetch, global = true)]
    pub transcripts_fetch: Option<TranscriptsFetch>,
}

fn parse_fetch(raw: &str) -> Result<TranscriptsFetch, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "lazy" => Ok(TranscriptsFetch::Lazy),
        "eager" => Ok(TranscriptsFetch::Eager),
        other => Err(format!("`{other}` is not lazy or eager")),
    }
}

impl SyncArgs {
    /// The flag layers, or an error naming an unknown kind.
    pub fn overrides(&self) -> anyhow::Result<(RemoteOverrides, SyncOverrides)> {
        let remote = RemoteOverrides {
            url: self.url.clone(),
            headers_file: self.headers_file.clone(),
            pull_interval_secs: self.pull_interval_secs,
            push_debounce_ms: self.push_debounce_ms,
            request_timeout_secs: self.request_timeout_secs,
            keep_daemon_for_sync: self.keep_for_sync,
        };
        let mut sync = SyncOverrides {
            enabled: match (self.sync, self.no_sync) {
                (true, _) => Some(true),
                (_, true) => Some(false),
                _ => None,
            },
            keep_ops_days: self.keep_ops_days,
            segment_bytes: self.segment_bytes,
            device_label: self.device_label.clone(),
            transcripts_fetch: self.transcripts_fetch,
            ..SyncOverrides::default()
        };
        if let Some(kinds) = &self.sync_kinds {
            let kinds: Vec<String> = kinds
                .iter()
                .map(|k| k.trim().replace('-', "_"))
                .filter(|k| !k.is_empty())
                .collect();
            if let Some(bad) = kinds.iter().find(|k| !SYNC_KINDS.contains(&k.as_str())) {
                anyhow::bail!(
                    "--sync-kinds: `{bad}` is not one of {}",
                    SYNC_KINDS.join(", ")
                );
            }
            let on = |k: &str| Some(kinds.iter().any(|x| x == k));
            sync.shared = on("shared");
            sync.personal = on("personal");
            sync.global = on("global");
            sync.groups = on("groups");
            sync.transcripts = on("transcripts");
            sync.usage = on("usage");
            sync.hook_stats = on("hook_stats");
            sync.ledger = on("ledger");
            sync.summaries = on("summaries");
        }
        Ok((remote, sync))
    }

    /// Keep the flags for this process, before anything reads the config.
    pub fn install(&self) -> anyhow::Result<()> {
        if *self == Self::default() {
            return Ok(());
        }
        let (remote, sync) = self.overrides()?;
        engramdb::storage::config::set_sync_flags(remote, sync);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sync_kinds_turn_the_unnamed_kinds_off() {
        let args = SyncArgs {
            sync_kinds: Some(vec!["shared".into(), "hook-stats".into()]),
            ..SyncArgs::default()
        };
        let (_, sync) = args.overrides().unwrap();
        assert_eq!(sync.shared, Some(true));
        assert_eq!(sync.hook_stats, Some(true));
        assert_eq!(sync.personal, Some(false));
        assert_eq!(sync.summaries, Some(false));
        let bad = SyncArgs {
            sync_kinds: Some(vec!["memories".into()]),
            ..SyncArgs::default()
        };
        assert!(bad.overrides().is_err());
    }

    #[test]
    fn no_sync_turns_sync_off_and_flags_reach_the_global_config() {
        let args = SyncArgs {
            no_sync: true,
            pull_interval_secs: Some(7),
            ..SyncArgs::default()
        };
        let (remote, sync) = args.overrides().unwrap();
        assert_eq!(sync.enabled, Some(false));
        assert_eq!(remote.pull_interval_secs, Some(7));
    }
}
