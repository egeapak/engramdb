//! Configuration loading with defaults.
//!
//! This module provides the `load_config()` function to load EngramDB
//! configuration from config.toml in the project directory. If the file
//! doesn't exist, returns default configuration values.
//!
//! Configuration is defined in [`engram_types::EngramConfig`] and includes
//! scoring weights, retrieval thresholds, scope bonuses, and trust weights.
//!
//! The global, per-user config file ([`engram_types::GlobalConfig`], at
//! [`crate::paths::global_config_path`]) is loaded by [`load_global_config`] /
//! [`load_global_config_or_default`]. It holds the shared daemon's `[daemon]`
//! section; a project config that still sets `[daemon]` keys loads, but the
//! keys are ignored and reported once per path.

use super::error::Result;
use engram_types::config::{
    RemoteOverrides, SecurityOverrides, SecurityProfile, SettingError, SyncOverrides,
};
use engram_types::{EngramConfig, GlobalConfig};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};

/// The process's [`SecurityProfile`]: `Local` unless `serve --listen` set
/// `Server` at start.
static PROFILE: AtomicU8 = AtomicU8::new(0);

/// Set the process's security profile. `serve --listen` calls this with
/// [`SecurityProfile::Server`] before it loads any config; every other
/// process keeps the default, [`SecurityProfile::Local`].
pub fn set_security_profile(profile: SecurityProfile) {
    let v = match profile {
        SecurityProfile::Local => 0,
        SecurityProfile::Server => 1,
    };
    PROFILE.store(v, Ordering::SeqCst);
}

/// The process's security profile (see [`set_security_profile`]).
pub fn security_profile() -> SecurityProfile {
    match PROFILE.load(Ordering::SeqCst) {
        1 => SecurityProfile::Server,
        _ => SecurityProfile::Local,
    }
}

/// The `[security]` flags of this process (`serve --listen`), applied over
/// the file and the environment by every global-config load.
static SECURITY_FLAGS: Mutex<Option<SecurityOverrides>> = Mutex::new(None);

/// Record the `[security]` flags given to `serve --listen`. They apply only
/// while the process profile is [`SecurityProfile::Server`], like
/// `ENGRAMDB_SECURITY_*`. The `[security]` gates are read afresh on each
/// call, so the flags are kept for the process rather than passed down.
pub fn set_security_flags(flags: SecurityOverrides) {
    *SECURITY_FLAGS.lock().unwrap_or_else(|e| e.into_inner()) = Some(flags);
}

/// The `[remote]` and `[sync]` flags given to `sync` or `daemon run`.
static SYNC_FLAGS: Mutex<Option<(RemoteOverrides, SyncOverrides)>> = Mutex::new(None);

/// Record the `[remote]` and `[sync]` flags of this process's command
/// (`sync`, `daemon run`). Every later global-config read in the process
/// applies them, so the stores it opens and the sync it runs agree.
pub fn set_sync_flags(remote: RemoteOverrides, sync: SyncOverrides) {
    *SYNC_FLAGS.lock().unwrap_or_else(|e| e.into_inner()) = Some((remote, sync));
}

/// Apply the environment, the `[remote]`/`[sync]` flags and, in a server
/// process, the security flags. Returns the invalid variables.
fn apply_process_layers(config: &mut GlobalConfig, profile: SecurityProfile) -> Vec<SettingError> {
    let errors = config.apply_env(profile, &process_env);
    let sync_flags = SYNC_FLAGS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some((remote, sync)) = sync_flags {
        config.remote.apply_overrides(&remote, &mut config.sources);
        config.sync.apply_overrides(&sync, &mut config.sources);
    }
    if profile == SecurityProfile::Server {
        let flags = SECURITY_FLAGS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(flags) = flags {
            config.security.apply_overrides(&flags, &mut config.sources);
        }
    }
    errors
}

/// Look a variable up in this process's environment. A variable whose value
/// is not valid Unicode counts as unset.
pub fn process_env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// Load configuration from config.toml, or return defaults if file doesn't exist
///
/// A config that parses but fails [`EngramConfig::validate`] (weights not
/// summing to 1.0, out-of-range timeouts, …) is returned as-is with a loud
/// warning: runtime behavior stays permissive (score math clamps; `doctor`
/// is the diagnostic surface), but the problem is no longer invisible.
pub async fn load_config(config_path: &Path) -> Result<EngramConfig> {
    if !config_path.exists() {
        return Ok(EngramConfig::default());
    }

    let content = crate::bounded_read::read_config_file(config_path).await?;
    let config: EngramConfig = toml::from_str(&content)?;
    warn_legacy_daemon_keys(config_path, &config);
    warn_legacy_security_keys(config_path, &config);
    if let Some(message) = legacy_global_message(config_path, &config) {
        warn_once(config_path, WarnKind::LegacyGlobal, &message);
    }
    if let Some(message) = retired_keys_message(config_path, &config) {
        warn_once(config_path, WarnKind::RetiredKeys, &message);
    }
    if let Some(message) = embeddings_problems_message(config_path, &config) {
        warn_once(config_path, WarnKind::Embeddings, &message);
    }
    if let Err(e) = config.validate() {
        warn_once(
            config_path,
            WarnKind::Invalid,
            &format!(
                "config file {} is invalid ({e}); continuing with the values as written — \
                 run `engramdb doctor` for details",
                config_path.display()
            ),
        );
    }
    Ok(config)
}

/// Load configuration, falling back to defaults on ANY failure — loudly.
///
/// This is the shared replacement for the `load_config(...).unwrap_or_default()`
/// pattern: front-ends that must never fail because of a bad config (the MCP
/// server, provider resolution, store open) still get defaults, but a config
/// file that fails to parse is reported once per path per process instead of
/// being silently ignored wholesale. One bad value (a wrong type, a weight
/// table without `relevance`) fails the whole-file parse, so without the
/// warning a user's entire config — including valid sections — vanished
/// without a trace.
pub async fn load_config_or_default(config_path: &Path) -> EngramConfig {
    match load_config(config_path).await {
        Ok(config) => config,
        Err(e) => {
            warn_once(
                config_path,
                WarnKind::Unreadable,
                &format!(
                    "ignoring config file {}: {e}; ALL settings in it are falling back to \
                     defaults — fix the file (see `engramdb doctor`) to restore them",
                    config_path.display()
                ),
            );
            EngramConfig::default()
        }
    }
}

/// The message for a project config that still sets `[daemon]` keys, or
/// `None` when it sets none. Shared by the loader's warning and `doctor`, so
/// both name the same keys and the same replacement path.
pub fn legacy_daemon_message(config_path: &Path, config: &EngramConfig) -> Option<String> {
    let mut keys = config.legacy_daemon_keys();
    if keys.is_empty() {
        return None;
    }
    keys.sort();
    let keys = keys
        .iter()
        .map(|k| format!("daemon.{k}"))
        .collect::<Vec<_>>()
        .join(", ");
    let global = crate::paths::global_config_path()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "the global config file".to_string());
    Some(format!(
        "{} sets {keys}, which is ignored: the daemon is shared by every project, \
         so [daemon] is read only from the global config {global} — move the \
         keys there and delete them from the project config",
        config_path.display()
    ))
}

/// Warn once per path when a project config still sets `[daemon]` keys.
fn warn_legacy_daemon_keys(config_path: &Path, config: &EngramConfig) {
    if let Some(message) = legacy_daemon_message(config_path, config) {
        warn_once(config_path, WarnKind::LegacyDaemon, &message);
    }
}

/// The message for a project config that sets `[security]` keys, or `None`
/// when it sets none. Shared by the loader's warning and `doctor`.
///
/// A project config is committed, so in a cloned repository its author wrote
/// it. `[security]` there grants nothing; the message says so, because a key
/// set to `true` used to open a gate.
pub fn legacy_security_message(config_path: &Path, config: &EngramConfig) -> Option<String> {
    let mut keys = config.legacy_security_keys();
    if keys.is_empty() {
        return None;
    }
    keys.sort();
    let keys = keys
        .iter()
        .map(|k| format!("security.{k}"))
        .collect::<Vec<_>>()
        .join(", ");
    let global = crate::paths::global_config_path()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "the global config file".to_string());
    Some(format!(
        "{} sets {keys}, which is ignored: a project config is committed with the \
         repository, so [security] is read only from the global config {global}. A key \
         set to true here grants nothing. Set it in the global config if you want it, \
         and delete it from the project config",
        config_path.display()
    ))
}

/// The message for a project config that sets `[server]`, `[remote]`,
/// `[sync]` or `[dashboard]` keys, or `None` when it sets none. Shared by the
/// loader's warning and `doctor`.
pub fn legacy_global_message(config_path: &Path, config: &EngramConfig) -> Option<String> {
    let mut keys = config.legacy_global_keys();
    if keys.is_empty() {
        return None;
    }
    keys.sort();
    let global = crate::paths::global_config_path()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "the global config file".to_string());
    Some(format!(
        "{} sets {}, which is ignored: [server], [remote], [sync] and [dashboard] are \
         read only from the global config {global}, ENGRAMDB_* environment variables \
         and flags — move the keys there and delete them from the project config",
        config_path.display(),
        keys.join(", ")
    ))
}

/// The message for a config that still sets retired keys (see
/// [`EngramConfig::retired_keys`]), or `None` when it sets none. Shared by the
/// loader's warning and `doctor`.
pub fn retired_keys_message(config_path: &Path, config: &EngramConfig) -> Option<String> {
    let keys = config.retired_keys();
    if keys.is_empty() {
        return None;
    }
    Some(format!(
        "{}: these keys are no longer read and have no effect: {} (remove them)",
        config_path.display(),
        keys.join(", ")
    ))
}

/// The message for an `[embeddings]` section that loads but will not do
/// what it says (see [`engram_types::EmbeddingsConfig::problems`]: an unknown
/// provider, or a `dimensions` that is not the provider's width), or `None`.
/// Shared by the loader's warning and `doctor`.
pub fn embeddings_problems_message(config_path: &Path, config: &EngramConfig) -> Option<String> {
    let problems = config.embeddings.problems();
    if problems.is_empty() {
        return None;
    }
    Some(format!(
        "{}: [embeddings] {}",
        config_path.display(),
        problems.join("; ")
    ))
}

/// Warn once per path when a project config sets `[security]` keys.
fn warn_legacy_security_keys(config_path: &Path, config: &EngramConfig) {
    if let Some(message) = legacy_security_message(config_path, config) {
        warn_once(config_path, WarnKind::LegacySecurity, &message);
    }
}

/// Load the global, per-user config file at `config_path`, or defaults when
/// it does not exist.
///
/// Same contract as [`load_config`]: a parse error is an error, a file that
/// parses but fails [`GlobalConfig::validate`] is returned as written with a
/// warning. Top-level sections this version does not read (for example a
/// `[embeddings]` a user expected to apply everywhere) are named in a warning
/// rather than ignored silently.
pub async fn load_global_config(config_path: &Path) -> Result<GlobalConfig> {
    if !config_path.exists() {
        return Ok(GlobalConfig::default());
    }
    let content = tokio::fs::read_to_string(config_path).await?;
    parse_global_config(config_path, &content)
}

/// [`load_global_config`] over text already read from `config_path`.
fn parse_global_config(config_path: &Path, content: &str) -> Result<GlobalConfig> {
    let table: toml::Table = toml::from_str(content)?;
    let unknown = GlobalConfig::unknown_top_level_keys(&table);
    if !unknown.is_empty() {
        warn_once(
            config_path,
            WarnKind::UnknownGlobalKeys,
            &format!(
                "global config file {} sets [{}], which is ignored: only [daemon], \
                 [security], [server], [remote], [sync] and [dashboard] are read from the \
                 global config — model settings stay in each project's .engramdb/config.toml",
                config_path.display(),
                unknown.join("], [")
            ),
        );
    }
    let mut config: GlobalConfig = table.clone().try_into()?;
    config.record_file_sources(&table);
    if let Err(e) = config.validate() {
        warn_once(
            config_path,
            WarnKind::Invalid,
            &format!(
                "global config file {} is invalid ({e}); continuing with the values as \
                 written — run `engramdb doctor` for details",
                config_path.display()
            ),
        );
    }
    Ok(config)
}

/// Load the global settings: the global config file, then the process's
/// `ENGRAMDB_*` environment variables (`[security]`'s only when `profile`
/// is [`SecurityProfile::Server`]). Flags are the caller's layer: apply
/// them with each section's `apply_overrides`.
///
/// Strict: an unreadable file or an invalid variable is an error, naming
/// every invalid variable. Use it where a bad setting should stop the
/// command (`serve --listen`, `dashboard`); paths that must never fail on
/// config use [`load_global_config_or_default`].
pub async fn load_global_settings(profile: SecurityProfile) -> Result<GlobalConfig> {
    let config_path = crate::paths::global_config_path()?;
    let mut config = load_global_config(&config_path).await?;
    if profile == SecurityProfile::Server && global_file_has_content(&config_path).await {
        remember_server_security(&config);
    }
    let errors = apply_process_layers(&mut config, profile);
    if !errors.is_empty() {
        return Err(super::error::StorageError::Validation(
            settings_errors_message(&errors),
        ));
    }
    Ok(config)
}

/// One message for every invalid setting variable.
pub fn settings_errors_message(errors: &[SettingError]) -> String {
    errors
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

/// Load the global config from [`crate::paths::global_config_path`] and
/// apply the process's environment variables for the process's
/// [`security_profile`], falling back to defaults on a file failure —
/// loudly, once per path per process. A file that is TOML but has a bad
/// section keeps its other sections. An invalid variable is skipped with a
/// warning (once per variable), and the others still apply.
///
/// This is what every `[daemon]` and `[security]` read goes through: the client resolve path,
/// the MCP heartbeat, `daemon run/status/stop/restart`, `doctor` and
/// `stats --daemon`. Daemon failures must never break an operation, so a bad
/// file means defaults, not an error.
pub async fn load_global_config_or_default() -> GlobalConfig {
    let profile = security_profile();
    let mut config = load_global_file_or_default(profile).await;
    for error in apply_process_layers(&mut config, profile) {
        warn_once(
            Path::new(error.env),
            WarnKind::InvalidEnv,
            &format!("ignoring {error}"),
        );
    }
    warn_invalid_after_layers(&config);
    config
}

/// The global config file alone, defaults on any failure (warned once),
/// except `[security]` under [`SecurityProfile::Server`] (see
/// [`lenient_fallback`]).
async fn load_global_file_or_default(profile: SecurityProfile) -> GlobalConfig {
    let config_path = match crate::paths::global_config_path() {
        Ok(p) => p,
        Err(e) => {
            tracing::warn!("cannot resolve the global config path ({e}); using defaults");
            let mut config = GlobalConfig::default();
            if profile == SecurityProfile::Server {
                deny_security(&mut config, Path::new("<global config path>"));
            }
            return config;
        }
    };
    // One read: whether the file is missing or empty must be decided on the
    // bytes that are parsed, or a truncate-then-write editor slips between.
    let text = match tokio::fs::read_to_string(&config_path).await {
        Ok(text) => Some(text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return lenient_fallback(&config_path, None, &e.to_string(), profile),
    };
    let mut config = match text.as_deref() {
        None => GlobalConfig::default(),
        Some(text) => match parse_global_config(&config_path, text) {
            Ok(config) => config,
            Err(e) => return lenient_fallback(&config_path, Some(text), &e.to_string(), profile),
        },
    };
    if profile == SecurityProfile::Server {
        settle_server_security(&mut config, text.as_deref(), &config_path);
    }
    config
}

/// The `[security]` section of the last global file a server process read
/// with content in it (the strict start-up load, then every later read).
static LAST_SERVER_SECURITY: Mutex<Option<engram_types::config::SecurityConfig>> = Mutex::new(None);

fn remember_server_security(config: &GlobalConfig) {
    *LAST_SERVER_SECURITY
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(config.security.clone());
}

/// Whether the global file exists and holds more than whitespace.
async fn global_file_has_content(path: &Path) -> bool {
    tokio::fs::read_to_string(path)
        .await
        .is_ok_and(|t| !t.trim().is_empty())
}

/// Under [`SecurityProfile::Server`], an unset switch defaults to *allow*.
/// A global file read as missing or empty (deleted, or caught between an
/// editor's truncate and its write) would therefore open every gate the
/// file closed. Such a read keeps the `[security]` values of the last read
/// that had content (warned once); any other read becomes the new
/// last-known values. With no earlier read, the defaults apply, as they did
/// at start-up.
fn settle_server_security(config: &mut GlobalConfig, text: Option<&str>, path: &Path) {
    let absent = text.is_none_or(|t| t.trim().is_empty());
    if !absent {
        remember_server_security(config);
        return;
    }
    let last = LAST_SERVER_SECURITY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    if let Some(last) = last {
        config.security = last;
        warn_once(
            path,
            WarnKind::SecurityKept,
            &format!(
                "the global config file {} is missing or empty; keeping the [security] \
                 values it held before (restart the server to drop them)",
                path.display()
            ),
        );
    }
}

/// The global file when the strict parse failed: section by section if the
/// file is TOML at all (a bad section keeps its defaults, the others still
/// apply), defaults otherwise. Warned once per path either way.
///
/// `[security]` is the exception under [`SecurityProfile::Server`]: there an
/// unset switch defaults to *allow*, so falling back to the defaults would
/// open a gate the file closed (a typo anywhere in the file, a string where
/// a bool belongs, an unreadable file). When the `[security]` section could
/// not be read, every switch is set to `false` instead (fail closed), and
/// the warning says so. Flags and environment variables still apply over it.
fn lenient_fallback(
    config_path: &Path,
    text: Option<&str>,
    error: &str,
    profile: SecurityProfile,
) -> GlobalConfig {
    let server = profile == SecurityProfile::Server;
    if let Some(table) = text.and_then(|t| toml::from_str::<toml::Table>(t).ok()) {
        let (mut config, errors) = GlobalConfig::from_table_lenient(&table);
        if server && errors.iter().any(|e| e.starts_with("[security]")) {
            deny_security(&mut config, config_path);
        }
        warn_once(
            config_path,
            WarnKind::Unreadable,
            &format!(
                "global config file {}: ignoring {} (those sections fall back to defaults; \
                 the others apply) — fix the file (see `engramdb doctor`) to restore them",
                config_path.display(),
                errors.join("; ")
            ),
        );
        return config;
    }
    warn_once(
        config_path,
        WarnKind::Unreadable,
        &format!(
            "ignoring global config file {}: {error}; ALL settings in it are falling \
             back to defaults — fix the file (see `engramdb doctor`) to restore them",
            config_path.display()
        ),
    );
    let mut config = GlobalConfig::default();
    if server {
        deny_security(&mut config, config_path);
    }
    config
}

/// Close every `[security]` switch: the server's fallback when the section
/// could not be read (see [`lenient_fallback`]). Warned once per path.
fn deny_security(config: &mut GlobalConfig, config_path: &Path) {
    config.security.allow_cross_project_writes = Some(false);
    config.security.allow_all_projects_harvest = Some(false);
    config.security.allow_custom_model_repos = Some(false);
    warn_once(
        config_path,
        WarnKind::SecurityDenied,
        &format!(
            "the [security] section of the global config file {} could not be read; \
             every [security] switch is OFF (cross-project writes, all-projects harvest \
             and custom model repos are refused) until the file is fixed — \
             see `engramdb doctor`",
            config_path.display()
        ),
    );
}

/// Warn once when the settings are invalid only after the environment and
/// flags were applied (the file alone was validated by the file loader).
fn warn_invalid_after_layers(config: &GlobalConfig) {
    if let Err(e) = config.validate() {
        warn_once(
            Path::new("ENGRAMDB_*"),
            WarnKind::Invalid,
            &format!(
                "the global settings are invalid ({e}); continuing with the values as \
                 given — check the ENGRAMDB_* variables and the global config file"
            ),
        );
    }
}

/// Synchronous counterpart of [`load_global_config_or_default`], for the
/// callers that are not async (the model policy). Same layers and the same
/// warnings.
pub fn load_global_config_or_default_sync() -> GlobalConfig {
    let profile = security_profile();
    let mut config = match crate::paths::global_config_path() {
        Err(_) => {
            let mut config = GlobalConfig::default();
            if profile == SecurityProfile::Server {
                deny_security(&mut config, Path::new("<global config path>"));
            }
            config
        }
        Ok(path) => match std::fs::read_to_string(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let mut config = GlobalConfig::default();
                if profile == SecurityProfile::Server {
                    settle_server_security(&mut config, None, &path);
                }
                config
            }
            Err(e) => lenient_fallback(&path, None, &e.to_string(), profile),
            Ok(text) => match toml::from_str::<toml::Table>(&text) {
                Ok(table) => match table.clone().try_into::<GlobalConfig>() {
                    Ok(mut config) => {
                        config.record_file_sources(&table);
                        if profile == SecurityProfile::Server {
                            settle_server_security(&mut config, Some(&text), &path);
                        }
                        config
                    }
                    Err(e) => lenient_fallback(&path, Some(&text), &e.to_string(), profile),
                },
                Err(e) => lenient_fallback(&path, None, &e.to_string(), profile),
            },
        },
    };
    for error in apply_process_layers(&mut config, profile) {
        warn_once(
            Path::new(error.env),
            WarnKind::InvalidEnv,
            &format!("ignoring {error}"),
        );
    }
    warn_invalid_after_layers(&config);
    config
}

/// Which config problem a warning is about. Part of the dedup key, so one
/// path can carry more than one distinct warning (an invalid value *and* a
/// leftover `[daemon]` table are two problems, and the second must not be
/// swallowed because the first was already reported).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum WarnKind {
    Invalid,
    Unreadable,
    LegacyDaemon,
    LegacySecurity,
    LegacyGlobal,
    InvalidEnv,
    RetiredKeys,
    Embeddings,
    UnknownGlobalKeys,
    SecurityDenied,
    SecurityKept,
}

/// Emit `tracing::warn!` for a config problem once per path and kind per
/// process, so per-tool-call config loads don't flood the log with the same
/// diagnosis.
fn warn_once(config_path: &Path, kind: WarnKind, message: &str) {
    static WARNED: OnceLock<Mutex<HashSet<(PathBuf, WarnKind)>>> = OnceLock::new();
    let warned = WARNED.get_or_init(|| Mutex::new(HashSet::new()));
    let fresh = warned
        .lock()
        .map(|mut set| set.insert((config_path.to_path_buf(), kind)))
        .unwrap_or(true);
    if fresh {
        tracing::warn!("{message}");
        #[cfg(test)]
        if let Ok(mut log) = emitted().lock() {
            log.push(message.to_string());
        }
    }
}

/// Every warning [`warn_once`] emitted in this test process, so a test can
/// assert what the user would see without installing a tracing subscriber.
#[cfg(test)]
fn emitted() -> &'static Mutex<Vec<String>> {
    static EMITTED: OnceLock<Mutex<Vec<String>>> = OnceLock::new();
    EMITTED.get_or_init(|| Mutex::new(Vec::new()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    /// A clone can hold any of these paths as a link to a device. A plain
    /// read ran until memory was exhausted.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_settings_file_linked_to_a_device_is_refused() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("config.toml");
        std::os::unix::fs::symlink("/dev/zero", &path).unwrap();
        for error in [
            load_config(&path).await.unwrap_err(),
            crate::manifest::load_manifest(&path).await.unwrap_err(),
        ] {
            assert!(error.to_string().contains("not a regular file"), "{error}");
        }
    }

    #[tokio::test]
    async fn test_load_config_returns_defaults_when_missing() {
        let dir = tempdir().unwrap();
        let config_path = dir.path().join("config.toml");

        let config = load_config(&config_path).await.unwrap();
        let default_config = EngramConfig::default();

        assert_eq!(
            config.retrieval.max_results,
            default_config.retrieval.max_results
        );
        assert_eq!(
            config.retrieval.relevance_threshold,
            default_config.retrieval.relevance_threshold
        );
    }

    #[tokio::test]
    async fn test_load_config_from_valid_file() {
        let dir = tempdir().unwrap();
        let config_path = dir.path().join("config.toml");

        let toml_content = r#"
[retrieval]
max_results = 10
relevance_threshold = 0.8
include_expired = true

[retrieval.scoring.with_query]
semantic = 0.6
relevance = 0.25
scope = 0.1
trust = 0.05

[retrieval.scoring.scope_only]
relevance = 0.6
scope = 0.3
trust = 0.1

[retrieval.scoring.degraded]
relevance = 0.7
scope = 0.2
trust = 0.1

[trust_weights]
human = 0.95
agent = 0.85
inferred = 0.55
imported = 0.65
"#;
        tokio::fs::write(&config_path, toml_content).await.unwrap();

        let config = load_config(&config_path).await.unwrap();

        assert_eq!(config.retrieval.max_results, 10);
        assert_eq!(config.retrieval.relevance_threshold, 0.8);
        assert!(config.retrieval.include_expired);
        assert_eq!(config.trust_weights.human, 0.95);
        assert_eq!(config.trust_weights.agent, 0.85);
        assert_eq!(config.trust_weights.inferred, 0.55);
        assert_eq!(config.trust_weights.imported, 0.65);
    }

    #[tokio::test]
    async fn test_load_config_invalid_toml() {
        let dir = tempdir().unwrap();
        let config_path = dir.path().join("config.toml");

        tokio::fs::write(&config_path, "invalid { toml content")
            .await
            .unwrap();

        let result = load_config(&config_path).await;
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            super::super::error::StorageError::Toml(_)
        ));
    }

    #[test]
    fn legacy_daemon_message_names_each_key_and_the_global_path() {
        let cfg: EngramConfig =
            toml::from_str("[daemon]\nidle_timeout_secs = 60\nsocket_path = \"/x\"\n").unwrap();
        let msg = legacy_daemon_message(Path::new("/p/.engramdb/config.toml"), &cfg).unwrap();
        assert!(msg.contains("daemon.idle_timeout_secs"), "{msg}");
        assert!(msg.contains("daemon.socket_path"), "{msg}");
        let global = crate::paths::global_config_path().unwrap();
        assert!(msg.contains(&global.display().to_string()), "{msg}");

        let cfg = EngramConfig::default();
        assert!(legacy_daemon_message(Path::new("/p"), &cfg).is_none());
    }

    #[test]
    fn legacy_security_message_names_each_key_and_the_global_path() {
        let cfg: EngramConfig = toml::from_str(
            "[security]\nallow_all_projects_harvest = true\nallow_cross_project_writes = true\n",
        )
        .unwrap();
        let msg = legacy_security_message(Path::new("/p/.engramdb/config.toml"), &cfg).unwrap();
        assert!(msg.contains("security.allow_all_projects_harvest"), "{msg}");
        assert!(msg.contains("security.allow_cross_project_writes"), "{msg}");
        assert!(msg.contains("grants nothing"), "{msg}");
        let global = crate::paths::global_config_path().unwrap();
        assert!(msg.contains(&global.display().to_string()), "{msg}");

        let cfg = EngramConfig::default();
        assert!(legacy_security_message(Path::new("/p"), &cfg).is_none());
    }

    /// Each project config with `[security]` keys gets one warning, however
    /// often it is reloaded, and it is not masked by a `[daemon]` warning
    /// for the same file.
    #[tokio::test]
    async fn each_project_with_security_keys_warns_once() {
        let a = tempdir().unwrap();
        let b = tempdir().unwrap();
        let path_a = a.path().join("config.toml");
        let path_b = b.path().join("config.toml");
        tokio::fs::write(&path_a, "[security]\nallow_all_projects_harvest = true\n")
            .await
            .unwrap();
        tokio::fs::write(
            &path_b,
            "[security]\nallow_cross_project_writes = true\n[daemon]\nenabled = false\n",
        )
        .await
        .unwrap();
        for _ in 0..3 {
            load_config_or_default(&path_a).await;
            load_config_or_default(&path_b).await;
        }
        let log = emitted().lock().unwrap().clone();
        let about = |p: &Path, key: &str| {
            log.iter()
                .filter(|m| m.contains(&p.display().to_string()) && m.contains(key))
                .count()
        };
        assert_eq!(
            about(&path_a, "security.allow_all_projects_harvest"),
            1,
            "{log:?}"
        );
        assert_eq!(
            about(&path_b, "security.allow_cross_project_writes"),
            1,
            "{log:?}"
        );
        assert_eq!(about(&path_b, "daemon.enabled"), 1, "{log:?}");
    }

    /// Retired keys are named once per file, beside (not instead of) the
    /// `[daemon]` warning for the same file.
    #[tokio::test]
    async fn retired_keys_warn_once_per_path() {
        let a = tempdir().unwrap();
        let b = tempdir().unwrap();
        let path_a = a.path().join("config.toml");
        let path_b = b.path().join("config.toml");
        tokio::fs::write(
            &path_a,
            "[scope_proximity]
exact_file = 1.0
",
        )
        .await
        .unwrap();
        tokio::fs::write(
            &path_b,
            "[search]
semantic_weight = 3.0
threshold = 0.2
[daemon]
enabled = false
",
        )
        .await
        .unwrap();
        for _ in 0..3 {
            load_config_or_default(&path_a).await;
            load_config_or_default(&path_b).await;
        }
        let log = emitted().lock().unwrap().clone();
        let about = |p: &Path, key: &str| {
            log.iter()
                .filter(|m| m.contains(&p.display().to_string()) && m.contains(key))
                .count()
        };
        assert_eq!(about(&path_a, "scope_proximity.exact_file"), 1, "{log:?}");
        assert_eq!(about(&path_b, "search.semantic_weight"), 1, "{log:?}");
        assert_eq!(about(&path_b, "daemon.enabled"), 1, "{log:?}");
        assert!(log.iter().any(|m| m.contains("no longer read")), "{log:?}");
    }

    /// A project config's `[server]` / `[remote]` / `[sync]` /
    /// `[dashboard]` are named in a warning, never read.
    #[test]
    fn legacy_global_message_names_each_key() {
        let cfg: EngramConfig =
            toml::from_str("[server]\nlisten = [\"0.0.0.0\"]\n[sync]\n[dashboard]\nport = 1\n")
                .unwrap();
        let msg = legacy_global_message(Path::new("/p/.engramdb/config.toml"), &cfg).unwrap();
        assert!(msg.contains("server.listen"), "{msg}");
        assert!(msg.contains("dashboard.port"), "{msg}");
        assert!(
            msg.contains("sync,") || msg.ends_with("sync") || msg.contains(" sync"),
            "{msg}"
        );
        assert!(legacy_global_message(Path::new("/p"), &EngramConfig::default()).is_none());
    }

    /// The new sections are known to the global file.
    #[tokio::test]
    async fn server_sections_are_known_global_sections() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("config.toml");
        tokio::fs::write(
            &path,
            "[server]\nlisten = [\"tailscale0\"]\n[remote]\n[sync]\n[dashboard]\nport = 9000\n",
        )
        .await
        .unwrap();
        let cfg = load_global_config(&path).await.unwrap();
        assert_eq!(cfg.server.listen, ["tailscale0"]);
        assert_eq!(cfg.dashboard.port, Some(9000));
        let log = emitted().lock().unwrap().clone();
        assert!(
            !log.iter().any(|m| m.contains(&path.display().to_string())),
            "{log:?}"
        );
    }

    /// ST-1, the empty and the missing file: under the server profile a
    /// read that finds the global file missing or empty keeps the
    /// `[security]` values of the last read that had content, instead of
    /// the allow defaults; a later file with content replaces them.
    #[test]
    fn an_empty_or_missing_file_keeps_the_last_security_on_the_server() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let read = |text: Option<&str>| {
            let mut cfg = match text {
                Some(t) => parse_global_config(&path, t).unwrap(),
                None => GlobalConfig::default(),
            };
            settle_server_security(&mut cfg, text, &path);
            cfg.effective_security(SecurityProfile::Server)
        };
        let closed =
            "[security]\nallow_cross_project_writes = false\nallow_all_projects_harvest = false\n";
        assert!(!read(Some(closed)).allow_cross_project_writes);
        for absent in [Some(""), Some("  \n"), None] {
            let eff = read(absent);
            assert!(!eff.allow_cross_project_writes, "{absent:?}");
            assert!(!eff.allow_all_projects_harvest, "{absent:?}");
        }
        // A file with content that sets nothing is a deliberate change.
        assert!(read(Some("[daemon]\nenabled = true\n")).allow_cross_project_writes);
        assert!(read(Some("")).allow_cross_project_writes);
        let log = emitted().lock().unwrap().clone();
        assert!(
            log.iter()
                .any(|m| m.contains("missing or empty") && m.contains("keeping")),
            "{log:?}"
        );
    }

    /// A bad value in one new section keeps `[security]` and `[daemon]`.
    #[test]
    fn the_fallback_keeps_the_good_sections() {
        let path = Path::new("/nonexistent/global.toml");
        let cfg = lenient_fallback(
            path,
            Some("[dashboard]\nbind = \"localhost\"\n[daemon]\nenabled = false\n"),
            "bad",
            SecurityProfile::Local,
        );
        assert!(!cfg.daemon.enabled);
        let log = emitted().lock().unwrap().clone();
        assert!(
            log.iter()
                .any(|m| m.contains("[dashboard]") && m.contains("the others apply")),
            "{log:?}"
        );
        assert!(
            lenient_fallback(path, Some("not toml {"), "bad", SecurityProfile::Local)
                .daemon
                .enabled
        );
    }

    /// Under the server profile a `[security]` section that cannot be read
    /// closes every gate: an unset switch would default to allow there.
    #[test]
    fn a_broken_security_section_fails_closed_on_the_server() {
        let path = Path::new("/nonexistent/server-global.toml");
        let closed = |cfg: GlobalConfig| {
            let eff = cfg.effective_security(SecurityProfile::Server);
            !eff.allow_cross_project_writes
                && !eff.allow_all_projects_harvest
                && !eff.allow_custom_model_repos
        };
        // Not TOML at all, a bad value in [security], an unreadable file.
        for text in [
            Some("[security]\nallow_cross_project_writes = false\n\"unclosed"),
            Some("[security]\nallow_cross_project_writes = \"false\"\n"),
            None,
        ] {
            let cfg = lenient_fallback(path, text, "bad", SecurityProfile::Server);
            assert!(closed(cfg), "{text:?}");
        }
        // A bad *other* section keeps the server defaults for [security].
        let cfg = lenient_fallback(
            path,
            Some("[dashboard]\nbind = \"localhost\"\n"),
            "bad",
            SecurityProfile::Server,
        );
        assert!(
            cfg.effective_security(SecurityProfile::Server)
                .allow_cross_project_writes
        );
        // The local profile keeps the plain defaults.
        let cfg = lenient_fallback(path, Some("not toml {"), "bad", SecurityProfile::Local);
        assert_eq!(cfg.security.allow_cross_project_writes, None);
        let log = emitted().lock().unwrap().clone();
        assert!(
            log.iter()
                .any(|m| m.contains("server-global.toml") && m.contains("switch is OFF")),
            "{log:?}"
        );
    }

    /// `[security]` in the global file is read, and is not reported as an
    /// unknown section.
    #[tokio::test]
    async fn security_is_a_known_global_section() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("config.toml");
        tokio::fs::write(&path, "[security]\nallow_all_projects_harvest = true\n")
            .await
            .unwrap();
        let cfg = load_global_config(&path).await.unwrap();
        let eff = cfg.effective_security(SecurityProfile::Local);
        assert!(eff.allow_all_projects_harvest);
        assert!(!eff.allow_cross_project_writes);
        assert_eq!(
            cfg.source_of("security.allow_all_projects_harvest"),
            engram_types::SettingSource::File
        );
        let log = emitted().lock().unwrap().clone();
        assert!(
            !log.iter().any(|m| m.contains(&path.display().to_string())),
            "{log:?}"
        );
    }

    #[tokio::test]
    async fn global_config_missing_means_defaults() {
        let dir = tempdir().unwrap();
        let cfg = load_global_config(&dir.path().join("config.toml"))
            .await
            .unwrap();
        assert!(cfg.daemon.enabled);
        assert_eq!(cfg.daemon.idle_timeout_secs, 900);
    }

    #[tokio::test]
    async fn global_config_reads_daemon_section_and_tolerates_unknown_sections() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("config.toml");
        tokio::fs::write(
            &path,
            "[daemon]\nidle_timeout_secs = 120\nuse_for_cli = false\n\n[embeddings]\nprovider = \"x\"\n",
        )
        .await
        .unwrap();
        let cfg = load_global_config(&path).await.unwrap();
        assert_eq!(cfg.daemon.idle_timeout_secs, 120);
        assert!(!cfg.daemon.use_for_cli);
    }

    #[tokio::test]
    async fn global_config_or_default_follows_the_config_dir() {
        // The test harness points ENGRAMDB_CONFIG_DIR at a per-process temp
        // dir, so this writes the real global path for this process only.
        let path = crate::paths::global_config_path().unwrap();
        tokio::fs::create_dir_all(path.parent().unwrap())
            .await
            .unwrap();
        tokio::fs::write(&path, "[daemon]\nidle_timeout_secs = 321\n")
            .await
            .unwrap();
        assert_eq!(
            load_global_config_or_default()
                .await
                .daemon
                .idle_timeout_secs,
            321
        );
        tokio::fs::write(&path, "not { toml").await.unwrap();
        assert_eq!(
            load_global_config_or_default()
                .await
                .daemon
                .idle_timeout_secs,
            900,
            "an unreadable global config falls back to defaults"
        );
    }

    /// Two projects that set different `[daemon]` values both still load,
    /// and each gets its own warning naming its keys and the global file —
    /// once per path, however often the config is reloaded.
    #[tokio::test]
    async fn each_project_with_daemon_keys_warns_once() {
        let a = tempdir().unwrap();
        let b = tempdir().unwrap();
        let path_a = a.path().join("config.toml");
        let path_b = b.path().join("config.toml");
        tokio::fs::write(&path_a, "[daemon]\nidle_timeout_secs = 60\n")
            .await
            .unwrap();
        tokio::fs::write(
            &path_b,
            "[daemon]\nidle_timeout_secs = 3000\nsocket_path = \"/b.sock\"\n",
        )
        .await
        .unwrap();

        for _ in 0..3 {
            load_config_or_default(&path_a).await;
            load_config_or_default(&path_b).await;
        }

        let global = crate::paths::global_config_path().unwrap();
        let global = global.display().to_string();
        let log = emitted().lock().unwrap().clone();
        let about = |p: &Path| {
            log.iter()
                .filter(|m| m.contains(&p.display().to_string()))
                .cloned()
                .collect::<Vec<_>>()
        };
        let for_a = about(&path_a);
        let for_b = about(&path_b);
        assert_eq!(for_a.len(), 1, "one warning per path: {log:?}");
        assert_eq!(for_b.len(), 1, "one warning per path: {log:?}");
        assert!(for_a[0].contains("daemon.idle_timeout_secs") && for_a[0].contains(&global));
        assert!(
            for_b[0].contains("daemon.idle_timeout_secs")
                && for_b[0].contains("daemon.socket_path")
                && for_b[0].contains(&global),
            "{}",
            for_b[0]
        );
    }

    /// An invalid value and a leftover `[daemon]` table in one file are two
    /// problems; the second warning must not be swallowed by the first.
    #[tokio::test]
    async fn legacy_daemon_warning_is_not_masked_by_another_warning() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("config.toml");
        tokio::fs::write(
            &path,
            "[nli]\nenabled = true\nmodel = \"m\"\ncontradiction_threshold = 7.0\n\
             max_comparisons = 1\nsimilarity_threshold = 0.5\n[daemon]\nenabled = false\n",
        )
        .await
        .unwrap();
        load_config_or_default(&path).await;
        let log = emitted().lock().unwrap().clone();
        let shown = path.display().to_string();
        assert!(
            log.iter()
                .any(|m| m.contains(&shown) && m.contains("daemon.enabled")),
            "{log:?}"
        );
    }

    /// An `[embeddings]` problem is named once per file, beside (not instead
    /// of) another warning for the same file.
    #[tokio::test]
    async fn embedding_problem_warning_is_emitted_once() {
        let a = tempdir().unwrap();
        let b = tempdir().unwrap();
        let path_a = a.path().join("config.toml");
        let path_b = b.path().join("config.toml");
        tokio::fs::write(&path_a, "[embeddings]\nprovider = \"bogus-embedder\"\n")
            .await
            .unwrap();
        tokio::fs::write(
            &path_b,
            "[embeddings]\nprovider = \"nomic-embed-text\"\ndimensions = 384\n[daemon]\nenabled = false\n",
        )
        .await
        .unwrap();
        for _ in 0..3 {
            load_config_or_default(&path_a).await;
            load_config_or_default(&path_b).await;
        }
        let log = emitted().lock().unwrap().clone();
        let about = |p: &Path, key: &str| {
            log.iter()
                .filter(|m| m.contains(&p.display().to_string()) && m.contains(key))
                .count()
        };
        assert_eq!(about(&path_a, "`bogus-embedder`"), 1, "{log:?}");
        assert_eq!(about(&path_b, "768-dimensional"), 1, "{log:?}");
        assert_eq!(about(&path_b, "daemon.enabled"), 1, "{log:?}");

        // A clean section says nothing.
        let cfg: EngramConfig =
            toml::from_str("[embeddings]\nprovider = \"all-minilm\"\n").unwrap();
        assert!(embeddings_problems_message(&path_a, &cfg).is_none());
    }
}

/// Set (or, with `None`, remove) one key of the global config file. See
/// [`set_global_keys`].
pub fn set_global_key(section: &str, key: &str, value: Option<&str>) -> Result<()> {
    set_global_keys(section, &[(key, value)])
}

/// Set (or, with `None`, remove) keys of one section of the global config
/// file in one write, keeping every other line, comment included. A value
/// is TOML text (`"\"https://x\""`, `60`). The result must still parse and
/// validate as the global config, or nothing is written. The file keeps its
/// mode, a symlink is written through, and the new text replaces the old
/// atomically (temp file, fsync, rename). Used by `remote attach` /
/// `detach`. Declared: two concurrent edits of the file can lose one.
pub fn set_global_keys(section: &str, keys: &[(&str, Option<&str>)]) -> Result<()> {
    let invalid = |what: &str, e: &dyn std::fmt::Display, path: &Path| {
        crate::error::StorageError::Validation(format!(
            "{} {what} after setting [{section}] keys: {e}",
            path.display()
        ))
    };
    let link = crate::paths::global_config_path()?;
    // Write through a symlink (a dotfiles checkout), not over it.
    let path = std::fs::canonicalize(&link).unwrap_or(link);
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e.into()),
    };
    let mut updated = text.clone();
    for (key, value) in keys {
        updated = edit_toml_key(&updated, section, key, *value)
            .map_err(|e| invalid("cannot be edited", &e, &path))?;
    }
    let parsed: toml::Table =
        toml::from_str(&updated).map_err(|e| invalid("would not parse", &e, &path))?;
    let config: GlobalConfig = parsed
        .try_into()
        .map_err(|e: toml::de::Error| invalid("would not load", &e, &path))?;
    config
        .validate()
        .map_err(|e| invalid("would be invalid", &e, &path))?;
    let dir = path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    std::fs::create_dir_all(&dir)?;
    let mut tmp = tempfile::NamedTempFile::new_in(&dir)?;
    std::io::Write::write_all(&mut tmp, updated.as_bytes())?;
    if let Ok(meta) = std::fs::metadata(&path) {
        std::fs::set_permissions(tmp.path(), meta.permissions())?;
    }
    tmp.as_file().sync_all()?;
    crate::replace_file::persist_replacing(tmp, &path).map_err(|e| e.error)?;
    if let Ok(d) = std::fs::File::open(&dir) {
        let _ = d.sync_all();
    }
    Ok(())
}

/// Whether a line is the header `[section]` (spaces inside the brackets
/// and a trailing comment allowed).
fn is_header(line: &str, section: &str) -> bool {
    let code = line.split('#').next().unwrap_or("").trim();
    code.strip_prefix('[')
        .and_then(|r| r.strip_suffix(']'))
        .is_some_and(|inner| !inner.starts_with('[') && inner.trim() == section)
}

/// The text edit behind [`set_global_keys`]. Errors on a value that spans
/// lines (a multi-line string), which a line edit would cut in half.
pub(crate) fn edit_toml_key(
    text: &str,
    section: &str,
    key: &str,
    value: Option<&str>,
) -> std::result::Result<String, String> {
    let header = format!("[{section}]");
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    let start = lines.iter().position(|l| is_header(l, section));
    let is_key = |l: &str| {
        let t = l.trim_start();
        let t = t
            .strip_prefix('"')
            .and_then(|r| r.strip_prefix(key))
            .and_then(|r| r.strip_prefix('"'))
            .or_else(|| t.strip_prefix(key));
        t.is_some_and(|rest| rest.trim_start().starts_with('='))
    };
    match start {
        Some(h) => {
            let end = lines[h + 1..]
                .iter()
                .position(|l| l.trim_start().starts_with('['))
                .map_or(lines.len(), |i| h + 1 + i);
            let found = lines[h + 1..end].iter().position(|l| is_key(l));
            if let Some(i) = found {
                let line = &lines[h + 1 + i];
                if line.contains("\"\"\"") || line.contains("'''") {
                    return Err(format!("[{section}] {key} spans lines; edit it by hand"));
                }
            }
            match (found, value) {
                (Some(i), Some(v)) => lines[h + 1 + i] = format!("{key} = {v}"),
                (Some(i), None) => {
                    lines.remove(h + 1 + i);
                }
                (None, Some(v)) => lines.insert(h + 1, format!("{key} = {v}")),
                (None, None) => {}
            }
        }
        None => {
            if let Some(v) = value {
                if lines.last().is_some_and(|l| !l.trim().is_empty()) {
                    lines.push(String::new());
                }
                lines.push(header);
                lines.push(format!("{key} = {v}"));
            }
        }
    }
    let mut out = lines.join("\n");
    out.push('\n');
    Ok(out)
}

#[cfg(test)]
mod edit_tests {
    use super::edit_toml_key;

    #[test]
    fn a_key_is_set_replaced_and_removed_keeping_comments() {
        let start = "# mine\n[daemon]\nidle_timeout_secs = 600\n";
        let set = edit_toml_key(start, "remote", "url", Some("\"https://a\"")).unwrap();
        assert_eq!(
            set,
            "# mine\n[daemon]\nidle_timeout_secs = 600\n\n[remote]\nurl = \"https://a\"\n"
        );
        let replaced = edit_toml_key(&set, "remote", "url", Some("\"https://b\"")).unwrap();
        assert!(replaced.contains("url = \"https://b\"") && !replaced.contains("https://a"));
        let removed = edit_toml_key(&replaced, "remote", "url", None).unwrap();
        assert!(!removed.contains("url ="));
        assert!(removed.starts_with("# mine\n[daemon]\nidle_timeout_secs = 600\n"));
        // A key of the same prefix in another section is left alone.
        let other = edit_toml_key(
            "[x]\nurl = 1\n[remote]\nurl_x = 2\n",
            "remote",
            "url",
            Some("3"),
        )
        .unwrap();
        assert_eq!(other, "[x]\nurl = 1\n[remote]\nurl = 3\nurl_x = 2\n");
        // A spaced header with a comment, a quoted key, and a subtable.
        let spaced = edit_toml_key(
            "[ remote ] # mine\n\"url\" = 1\n[remote.x]\nurl = 2\n",
            "remote",
            "url",
            Some("3"),
        )
        .unwrap();
        assert_eq!(spaced, "[ remote ] # mine\nurl = 3\n[remote.x]\nurl = 2\n");
        // A multi-line value is refused, not cut.
        assert!(
            edit_toml_key("[remote]\nurl = \"\"\"\nx\n\"\"\"\n", "remote", "url", None).is_err()
        );
    }
}
