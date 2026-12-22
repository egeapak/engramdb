//! Per-user settings that come from the global config file, the environment
//! and command-line flags: `[server]`, `[remote]`, `[sync]`, `[dashboard]`,
//! `[daemon]` and `[security]`.
//!
//! **Precedence.** Flag > `ENGRAMDB_*` environment variable > global
//! `config.toml` > default. A setting's environment variable is
//! `ENGRAMDB_<SECTION>_<KEY>` in upper case (one exception, kept for
//! compatibility: `daemon.socket_path` is `ENGRAMDB_DAEMON_SOCKET`).
//!
//! - Lists are comma-separated; blanks are trimmed and empty items dropped.
//! - Booleans accept `1`/`true`/`yes`/`on` and `0`/`false`/`no`/`off`, in
//!   any case.
//! - An empty value for an optional setting clears it, except for an
//!   optional switch (`Option<bool>`: `[security]`, `sync.enabled`), where
//!   it is an error.
//! - Per-project tables (`[sync.projects."<id>"]`) are config-file only.
//!
//! These sections are read only from the **global** config file. A project's
//! `.engramdb/config.toml` cannot set them: there they parse into raw
//! `legacy_*` tables and produce a warning (see `EngramConfig`).
//!
//! Each section has a `*Config` struct (the resolved values), a `*Overrides`
//! struct (the flag layer: every field optional, `None` = flag not given)
//! and a `SETTINGS` table that names every key's environment variable and
//! flag. `GlobalConfig::apply_env` applies the environment layer, and each
//! section's `apply_overrides` applies the flag layer.
//!
//! `[security]` is different in two ways. Its fields are `Option<bool>`:
//! the default depends on the process mode ([`SecurityProfile`]), so an
//! unset key must stay distinguishable from one set to the default. And
//! its environment variables (`ENGRAMDB_SECURITY_*`) are honoured only in a
//! `serve --listen` process ([`SecurityProfile::Server`]); everywhere else
//! `[security]` comes from the global file alone, as before.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::net::{IpAddr, Ipv4Addr};
use std::path::PathBuf;

/// One setting's names: its dotted config key, its environment variable and
/// its flag (`None` when the setting has no flag of its own).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SettingSpec {
    /// Dotted config key, `section.key`.
    pub key: &'static str,
    /// Environment variable.
    pub env: &'static str,
    /// Command-line flag and the command it belongs to, as the docs table
    /// writes it (`serve --allowed-host`). `None` for a setting with no flag.
    pub flag: Option<&'static str>,
}

/// Where a setting's value came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SettingSource {
    /// Nothing set it: the built-in default (for `[security]`, the
    /// default of the process's [`SecurityProfile`]).
    Default,
    /// The global config file.
    File,
    /// An `ENGRAMDB_*` environment variable.
    Env,
    /// A command-line flag.
    Flag,
}

impl fmt::Display for SettingSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Default => "default",
            Self::File => "config file",
            Self::Env => "environment",
            Self::Flag => "flag",
        })
    }
}

/// Where each explicitly set setting came from, by dotted key. A key that
/// is absent here was not set and has its default.
pub type SettingSources = BTreeMap<String, SettingSource>;

/// An environment variable whose value does not parse.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettingError {
    /// The environment variable.
    pub env: &'static str,
    /// The config key it sets.
    pub key: &'static str,
    /// The value as given.
    pub value: String,
    /// Why it does not parse.
    pub reason: String,
}

impl fmt::Display for SettingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}={:?} is not valid for {}: {}",
            self.env, self.value, self.key, self.reason
        )
    }
}

impl std::error::Error for SettingError {}

/// The mode of the process, which decides the defaults of `[security]` and
/// whether `ENGRAMDB_SECURITY_*` is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SecurityProfile {
    /// Every process except `serve --listen`: stdio MCP sessions, CLI runs
    /// and the daemon, also on a server host.
    #[default]
    Local,
    /// A `serve --listen` process.
    Server,
}

impl fmt::Display for SecurityProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Local => "local",
            Self::Server => "server",
        })
    }
}

/// How a device fetches transcript copies from the server.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptsFetch {
    /// Fetch a copy when something needs it.
    Lazy,
    /// Fetch every copy as soon as it is announced.
    Eager,
}

/// A value type a setting can have: how it parses from an environment
/// variable, and how its flag (an `Option`) is applied.
pub trait SettingValue: Clone {
    /// The type of the flag layer's field: always an `Option`, `None` when
    /// the flag was not given.
    type Flag: Clone + Default + fmt::Debug + PartialEq + serde::de::DeserializeOwned;

    /// Parse an environment variable's value.
    fn parse_env(raw: &str) -> Result<Self, String>;

    /// Apply a flag. Returns whether the flag was given.
    fn apply_flag(&mut self, flag: &Self::Flag) -> bool;
}

/// Parse a boolean the way every `ENGRAMDB_*` switch does.
pub fn parse_bool(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err("expected one of 1, true, yes, on, 0, false, no, off".to_string()),
    }
}

/// Parse a comma-separated list: items trimmed, empty items dropped.
pub fn parse_list(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

macro_rules! plain_setting_value {
    ($($ty:ty => $parse:expr;)*) => {$(
        impl SettingValue for $ty {
            type Flag = Option<$ty>;
            fn parse_env(raw: &str) -> Result<Self, String> {
                let parse: fn(&str) -> Result<$ty, String> = $parse;
                parse(raw)
            }
            fn apply_flag(&mut self, flag: &Self::Flag) -> bool {
                match flag {
                    Some(v) => {
                        *self = v.clone();
                        true
                    }
                    None => false,
                }
            }
        }

        impl SettingValue for Option<$ty> {
            type Flag = Option<$ty>;
            fn parse_env(raw: &str) -> Result<Self, String> {
                if raw.trim().is_empty() {
                    return Ok(None);
                }
                <$ty as SettingValue>::parse_env(raw).map(Some)
            }
            fn apply_flag(&mut self, flag: &Self::Flag) -> bool {
                match flag {
                    Some(v) => {
                        *self = Some(v.clone());
                        true
                    }
                    None => false,
                }
            }
        }
    )*};
}

fn parse_number<T: std::str::FromStr>(raw: &str) -> Result<T, String> {
    raw.trim()
        .parse::<T>()
        .map_err(|_| format!("expected a whole number from 0 to {}", max_of::<T>()))
}

/// The largest value of a number type, for the parse error. Spelled out
/// because `FromStr` gives no bound to ask.
fn max_of<T>() -> &'static str {
    match std::any::type_name::<T>() {
        "u16" => "65535",
        "u32" => "4294967295",
        _ => "18446744073709551615",
    }
}

impl SettingValue for bool {
    type Flag = Option<bool>;
    fn parse_env(raw: &str) -> Result<Self, String> {
        parse_bool(raw)
    }
    fn apply_flag(&mut self, flag: &Self::Flag) -> bool {
        flag.map(|v| *self = v).is_some()
    }
}

/// An optional switch (`[security]`, `sync.enabled`). Unlike the other
/// optional settings an empty value is an error, not "unset": under
/// `serve --listen` unsetting a `[security]` switch falls back to the
/// profile default, which is `true`, so an empty template value would
/// silently open a gate the file closed.
impl SettingValue for Option<bool> {
    type Flag = Option<bool>;
    fn parse_env(raw: &str) -> Result<Self, String> {
        parse_bool(raw).map(Some)
    }
    fn apply_flag(&mut self, flag: &Self::Flag) -> bool {
        flag.map(|v| *self = Some(v)).is_some()
    }
}

plain_setting_value! {
    u16 => parse_number::<u16>;
    u32 => parse_number::<u32>;
    u64 => parse_number::<u64>;
    usize => parse_number::<usize>;
    String => |raw| Ok(raw.to_string());
    PathBuf => |raw| Ok(PathBuf::from(raw));
    IpAddr => |raw| raw.trim().parse::<IpAddr>().map_err(|_| "expected an IP address".to_string());
    TranscriptsFetch => |raw| match raw.trim().to_ascii_lowercase().as_str() {
        "lazy" => Ok(TranscriptsFetch::Lazy),
        "eager" => Ok(TranscriptsFetch::Eager),
        _ => Err("expected lazy or eager".to_string()),
    };
}

impl SettingValue for Vec<String> {
    type Flag = Option<Vec<String>>;
    fn parse_env(raw: &str) -> Result<Self, String> {
        Ok(parse_list(raw))
    }
    fn apply_flag(&mut self, flag: &Self::Flag) -> bool {
        match flag {
            Some(v) => {
                *self = v.clone();
                true
            }
            None => false,
        }
    }
}

/// Define a settings section: the config struct with its defaults, the
/// flag-layer struct, the `SETTINGS` table, and `apply_env` /
/// `apply_overrides`.
macro_rules! settings_section {
    (
        $(#[$meta:meta])*
        section $section:literal;
        $Config:ident / $Overrides:ident {
            $(
                $(#[$fmeta:meta])*
                $field:ident : $ty:ty = $default:expr,
                    env $env:literal, flag $flag:expr;
            )*
            $(
                @file_only {
                    $(
                        $(#[$xmeta:meta])*
                        $xfield:ident : $xty:ty = $xdefault:expr;
                    )*
                }
            )?
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
        #[serde(default)]
        pub struct $Config {
            $( $(#[$fmeta])* pub $field: $ty, )*
            $($( $(#[$xmeta])* pub $xfield: $xty, )*)?
        }

        impl Default for $Config {
            fn default() -> Self {
                Self {
                    $( $field: $default, )*
                    $($( $xfield: $xdefault, )*)?
                }
            }
        }

        #[doc = concat!("The flag layer of `[", $section, "]`: `None` = flag not given.")]
        #[derive(Debug, Clone, Default, PartialEq, Deserialize)]
        #[serde(default, deny_unknown_fields)]
        pub struct $Overrides {
            $(
                #[doc = concat!("Flag for `", $section, ".", stringify!($field), "`.")]
                pub $field: <$ty as SettingValue>::Flag,
            )*
        }

        impl $Config {
            /// The section's name in the config file.
            pub const SECTION: &'static str = $section;

            /// Every key of the section, with its environment variable and flag.
            pub const SETTINGS: &'static [SettingSpec] = &[
                $( SettingSpec {
                    key: concat!($section, ".", stringify!($field)),
                    env: $env,
                    flag: $flag,
                }, )*
            ];

            /// Apply the environment layer. `lookup` returns a variable's
            /// value. Every valid variable is applied and recorded in
            /// `sources`; each invalid one is returned and leaves its
            /// setting as it was.
            pub fn apply_env(
                &mut self,
                lookup: &dyn Fn(&str) -> Option<String>,
                sources: &mut SettingSources,
            ) -> Vec<SettingError> {
                let mut errors = Vec::new();
                $(
                    if let Some(raw) = lookup($env) {
                        let key = concat!($section, ".", stringify!($field));
                        match <$ty as SettingValue>::parse_env(&raw) {
                            Ok(v) => {
                                self.$field = v;
                                sources.insert(key.to_string(), SettingSource::Env);
                            }
                            Err(reason) => errors.push(SettingError {
                                env: $env,
                                key,
                                value: raw,
                                reason,
                            }),
                        }
                    }
                )*
                errors
            }

            /// Apply the flag layer, recording each given flag in `sources`.
            pub fn apply_overrides(&mut self, flags: &$Overrides, sources: &mut SettingSources) {
                $(
                    if SettingValue::apply_flag(&mut self.$field, &flags.$field) {
                        sources.insert(
                            concat!($section, ".", stringify!($field)).to_string(),
                            SettingSource::Flag,
                        );
                    }
                )*
            }
        }
    };
}

const MIB: u64 = 1024 * 1024;

settings_section! {
    /// `[server]`: the network server, `engramdb serve --listen`.
    ///
    /// Network mode starts only when `serve` gets `--listen`; `listen` here
    /// and `ENGRAMDB_SERVER_LISTEN` only supply the addresses.
    section "server";
    ServerConfig / ServerOverrides {
        /// Addresses to listen on, as written: an IP and port, or an
        /// interface name with or without a port. Kept as raw strings:
        /// interface names are resolved when `serve` starts.
        listen: Vec<String> = Vec::new(),
            env "ENGRAMDB_SERVER_LISTEN", flag Some("serve --listen");
        /// Port for a `listen` entry that names no port.
        default_port: u16 = 7443,
            env "ENGRAMDB_SERVER_DEFAULT_PORT", flag Some("serve --default-port");
        /// Host names accepted in addition to loopback names and the bound
        /// addresses (for example the reverse proxy's public name).
        allowed_hosts: Vec<String> = Vec::new(),
            env "ENGRAMDB_SERVER_ALLOWED_HOSTS", flag Some("serve --allowed-host");
        /// Browser origins that are let through. Any other request that
        /// carries an `Origin` header is refused.
        allowed_origins: Vec<String> = Vec::new(),
            env "ENGRAMDB_SERVER_ALLOWED_ORIGINS", flag Some("serve --allowed-origin");
        /// Largest MCP request body, in bytes.
        max_body_bytes: u64 = 16 * MIB,
            env "ENGRAMDB_SERVER_MAX_BODY_BYTES", flag Some("serve --max-body-bytes");
        /// Largest sync push batch, in bytes.
        max_sync_body_bytes: u64 = 64 * MIB,
            env "ENGRAMDB_SERVER_MAX_SYNC_BODY_BYTES", flag Some("serve --max-sync-body-bytes");
        /// Largest compressed transcript blob, in bytes.
        max_blob_bytes: u64 = 64 * MIB,
            env "ENGRAMDB_SERVER_MAX_BLOB_BYTES", flag Some("serve --max-blob-bytes");
        /// Seconds a legacy (pre-2026-07-28) MCP session may stay idle.
        mcp_session_keep_alive_secs: u64 = 1800,
            env "ENGRAMDB_SERVER_MCP_SESSION_KEEP_ALIVE_SECS",
            flag Some("serve --mcp-session-keep-alive-secs");
        /// Detached ingests (embedding after a write) that may run at once.
        max_concurrent_ingests: usize = 2,
            env "ENGRAMDB_SERVER_MAX_CONCURRENT_INGESTS",
            flag Some("serve --max-concurrent-ingests");
        /// Most stores one all-projects query fans into.
        fan_in_max_stores: usize = 1000,
            env "ENGRAMDB_SERVER_FAN_IN_MAX_STORES", flag Some("serve --fan-in-max-stores");
        /// Keep each store's parsed index rows in memory, keyed by the
        /// memories table's version, so a query does not scan and parse them
        /// again while the store is unchanged.
        index_row_cache: bool = true,
            env "ENGRAMDB_SERVER_INDEX_ROW_CACHE", flag Some("serve --index-row-cache");
        /// Keep each store's chunk vectors in memory, keyed by the index's
        /// generation, and run the exact vector search on them (same results
        /// as the index's own search). Costs about 400 bytes per chunk (384
        /// dimensions).
        vector_cache: bool = true,
            env "ENGRAMDB_SERVER_VECTOR_CACHE", flag Some("serve --vector-cache");
        /// Seconds between returns of freed heap memory to the OS (glibc
        /// `malloc_trim`); 0 turns it off.
        heap_trim_interval_secs: u64 = 10,
            env "ENGRAMDB_SERVER_HEAP_TRIM_INTERVAL_SECS",
            flag Some("serve --heap-trim-interval-secs");
        /// Keep every transcript copy, ignoring the archive size budget.
        keep_all_transcripts: bool = true,
            env "ENGRAMDB_SERVER_KEEP_ALL_TRANSCRIPTS", flag Some("serve --keep-all-transcripts");
        /// Also bind the daemon socket, so CLI runs and hooks on the server
        /// host share the server's models.
        local_daemon: bool = false,
            env "ENGRAMDB_SERVER_LOCAL_DAEMON", flag Some("serve --local-daemon");
    }
}

settings_section! {
    /// `[remote]`: the server this device replicates with.
    section "remote";
    RemoteConfig / RemoteOverrides {
        /// The server's URL. Sync is on when it is set (see
        /// [`SyncConfig::enabled`]).
        url: Option<String> = None,
            env "ENGRAMDB_REMOTE_URL", flag Some("remote attach <url>; sync / daemon run --url");
        /// File of extra request headers (proxy credentials); mode 0600.
        headers_file: Option<PathBuf> = None,
            env "ENGRAMDB_REMOTE_HEADERS_FILE", flag Some("remote attach --headers-file; sync / daemon run --headers-file");
        /// Seconds between pulls.
        pull_interval_secs: u64 = 60,
            env "ENGRAMDB_REMOTE_PULL_INTERVAL_SECS", flag Some("sync / daemon run --pull-interval-secs");
        /// Milliseconds a push waits for more writes.
        push_debounce_ms: u64 = 1000,
            env "ENGRAMDB_REMOTE_PUSH_DEBOUNCE_MS", flag Some("sync / daemon run --push-debounce-ms");
        /// Seconds before a request to the server times out.
        request_timeout_secs: u64 = 30,
            env "ENGRAMDB_REMOTE_REQUEST_TIMEOUT_SECS", flag Some("sync / daemon run --request-timeout-secs");
        /// Keep the local daemon running for the sync loop when no session
        /// is connected.
        keep_daemon_for_sync: bool = false,
            env "ENGRAMDB_REMOTE_KEEP_DAEMON_FOR_SYNC", flag Some("sync / daemon run --keep-for-sync");
    }
}

settings_section! {
    /// `[sync]`: what this device replicates. Per-project tables
    /// (`[sync.projects."<id>"]`) are config-file only.
    section "sync";
    SyncConfig / SyncOverrides {
        /// Whether sync runs. `None` = on exactly when `remote.url` is set;
        /// see [`SyncConfig::is_enabled`].
        enabled: Option<bool> = None,
            env "ENGRAMDB_SYNC_ENABLED", flag Some("sync / daemon run --sync / --no-sync");
        /// Days of operations kept before they fold into the snapshot.
        keep_ops_days: u32 = 30,
            env "ENGRAMDB_SYNC_KEEP_OPS_DAYS", flag Some("sync / daemon run --keep-ops-days");
        /// Size at which an op-log segment is closed and compressed, in bytes.
        segment_bytes: u64 = 4 * MIB,
            env "ENGRAMDB_SYNC_SEGMENT_BYTES", flag Some("sync / daemon run --segment-bytes");
        /// This device's name. `None` = the host name.
        device_label: Option<String> = None,
            env "ENGRAMDB_SYNC_DEVICE_LABEL", flag Some("sync / daemon run --device-label");
        /// Replicate shared (committed) project memories.
        shared: bool = true, env "ENGRAMDB_SYNC_SHARED", flag Some("sync / daemon run --sync-kinds");
        /// Replicate personal project memories.
        personal: bool = true, env "ENGRAMDB_SYNC_PERSONAL", flag Some("sync / daemon run --sync-kinds");
        /// Replicate the global store.
        global: bool = true, env "ENGRAMDB_SYNC_GLOBAL", flag Some("sync / daemon run --sync-kinds");
        /// Replicate subscribed group stores.
        groups: bool = true, env "ENGRAMDB_SYNC_GROUPS", flag Some("sync / daemon run --sync-kinds");
        /// Replicate transcript copies.
        transcripts: bool = true, env "ENGRAMDB_SYNC_TRANSCRIPTS", flag Some("sync / daemon run --sync-kinds");
        /// Replicate usage events.
        usage: bool = true, env "ENGRAMDB_SYNC_USAGE", flag Some("sync / daemon run --sync-kinds");
        /// Replicate hook call stats.
        hook_stats: bool = true, env "ENGRAMDB_SYNC_HOOK_STATS", flag Some("sync / daemon run --sync-kinds");
        /// Replicate the harvest ledger.
        ledger: bool = true, env "ENGRAMDB_SYNC_LEDGER", flag Some("sync / daemon run --sync-kinds");
        /// Replicate curated conversation summaries.
        summaries: bool = true, env "ENGRAMDB_SYNC_SUMMARIES", flag Some("sync / daemon run --sync-kinds");
        /// How transcript copies are fetched. `None` = lazy on a device,
        /// eager on the server; see [`SyncConfig::transcripts_fetch_for`].
        transcripts_fetch: Option<TranscriptsFetch> = None,
            env "ENGRAMDB_SYNC_TRANSCRIPTS_FETCH", flag Some("sync / daemon run --transcripts-fetch");
        @file_only {
            /// Per-project settings, by project id (`[sync.projects."<id>"]`).
            /// Config-file only: no environment variable or flag.
            projects: BTreeMap<String, SyncProjectConfig> = BTreeMap::new();
        }
    }
}

/// How a project's shared (committed) memories travel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SharedSync {
    /// Replicate them like every other memory.
    #[default]
    Replicate,
    /// Leave them to git: only the repository carries them.
    GitOnly,
}

/// `[sync.projects."<id>"]`: one project's sync settings. Config-file only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SyncProjectConfig {
    /// Whether this project replicates at all.
    pub enabled: bool,
    /// How its shared memories travel.
    pub shared: SharedSync,
}

impl Default for SyncProjectConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            shared: SharedSync::Replicate,
        }
    }
}

settings_section! {
    /// `[dashboard]`: `engramdb dashboard`.
    section "dashboard";
    DashboardConfig / DashboardOverrides {
        /// The public origin (`https://dash.example.com`) when the
        /// dashboard sits behind a reverse proxy. Kept as written.
        public_origin: Option<String> = None,
            env "ENGRAMDB_DASHBOARD_PUBLIC_ORIGIN", flag Some("dashboard --public-origin");
        /// Address to listen on.
        bind: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST),
            env "ENGRAMDB_DASHBOARD_BIND", flag Some("dashboard --bind");
        /// Port to listen on. `None` = 7341, or a free port when 7341 is
        /// taken; `0` = any free port.
        port: Option<u16> = None,
            env "ENGRAMDB_DASHBOARD_PORT", flag Some("dashboard --port");
        /// Allow the one write: confirming or rejecting proposed relations.
        allow_writes: bool = false,
            env "ENGRAMDB_DASHBOARD_ALLOW_WRITES", flag Some("dashboard --allow-writes");
    }
}

settings_section! {
    /// Shared embedding-daemon settings.
    ///
    /// stdio MCP is one process per agent session, so without a daemon every
    /// concurrent session loads its own copy of the embedding (and optional
    /// NLI / reranker) models. When `enabled`, MCP processes delegate all model
    /// inference to a single long-lived daemon over a Unix domain socket, so the
    /// models load exactly once machine-wide. When disabled — or when the daemon
    /// is unreachable — each process falls back to loading the models in-process.
    ///
    /// Read **only** from the global config file (`[daemon]` in
    /// `<global_config_dir>/config.toml`, see `GlobalConfig`) and the
    /// environment, never from a project's `.engramdb/config.toml`: one daemon
    /// serves every project, so a per-project value would make the daemon's
    /// behavior depend on which project happened to spawn it.
    section "daemon";
    DaemonConfig / DaemonOverrides {
        /// Master switch. When `true` (default) MCP delegates embedding / NLI /
        /// rerank to the shared daemon (auto-spawning it if needed). When `false`
        /// the daemon is never contacted and models load in-process.
        enabled: bool = true, env "ENGRAMDB_DAEMON_ENABLED", flag None;

        /// Seconds the daemon stays alive with no active connections before
        /// exiting. A fresh daemon is auto-spawned on demand by the next MCP
        /// process, so a low value just trades a one-time respawn for not keeping
        /// idle model memory resident.
        idle_timeout_secs: u64 = 900,
            env "ENGRAMDB_DAEMON_IDLE_TIMEOUT_SECS", flag Some("daemon run --idle-timeout");

        /// Override the Unix socket path. When unset the per-user default is
        /// used. Resolution precedence (highest first): an explicit `--socket`
        /// CLI flag, the `ENGRAMDB_DAEMON_SOCKET` env var, this config value,
        /// then the default per-user runtime path.
        ///
        /// The socket's parent directory is the daemon's folder: it also holds
        /// the reclaim lock and `daemon.log`. The daemon creates it with mode
        /// 0700, and refuses to bind when it exists with another owner or a
        /// looser mode.
        socket_path: Option<String> = None,
            env "ENGRAMDB_DAEMON_SOCKET", flag Some("daemon --socket");

        /// Whether CLI model-needing ops route through the daemon when one is
        /// reachable. Default `true`. When `false` (or when `enabled = false`),
        /// the CLI always loads models in-process. Override ladder:
        /// `--in-process` flag > `ENGRAMDB_IN_PROCESS` env >
        /// `ENGRAMDB_DAEMON_USE_FOR_CLI` env > this config value.
        use_for_cli: bool = true,
            env "ENGRAMDB_DAEMON_USE_FOR_CLI", flag None;
    }
}

impl DaemonConfig {
    /// Validate that daemon configuration values are within acceptable ranges.
    pub fn validate(&self) -> Result<(), anyhow::Error> {
        if self.idle_timeout_secs < 60 {
            anyhow::bail!(
                "daemon.idle_timeout_secs must be >= 60 (got {}): the MCP heartbeat \
                 pings at most every 30s, so a smaller idle timeout makes the daemon \
                 idle-reap and respawn between pings",
                self.idle_timeout_secs
            );
        }
        Ok(())
    }
}

settings_section! {
    /// Security / access-control settings.
    ///
    /// Guards the confused-deputy surface of the MCP server: nearly every tool
    /// accepts an optional `project` override that `resolve_dir` resolves to *any*
    /// project registered in the global registry — not just the session's own
    /// project. An MCP agent operating in project A, if steered (e.g. by injected
    /// memory content) with project B's path/id, could otherwise mutate a
    /// different registered project B on the same machine.
    ///
    /// Read **only** from the global config file (`GlobalConfig::security`),
    /// never from a project's `.engramdb/config.toml`: that file is committed, so
    /// in a cloned repository it is the repository author's, and a gate the
    /// gated party can open is no gate.
    ///
    /// **The fields are `Option<bool>`**: an unset key takes the default of
    /// the process's [`SecurityProfile`] (see
    /// [`SecurityConfig::profile_default`]), so read the gates through
    /// [`SecurityConfig::effective`] / `GlobalConfig::effective_security`,
    /// never the raw fields. The `ENGRAMDB_SECURITY_*` variables and the
    /// `serve` flags apply only in a `serve --listen` process.
    section "security";
    SecurityConfig / SecurityOverrides {
        /// Whether MCP mutating tools may write to a *different* registered
        /// project than the session's own. Default `false` (`true` under
        /// `serve --listen`, whose `/mcp` endpoint has no own project).
        /// Unless on, MCP mutating
        /// tools (`create`, `update`, `delete`, `challenge`, `resolve`, `verify`,
        /// `link`, `unlink`, `link_status`, `task_complete`, `compress_apply`,
        /// `gc`, `reindex`, `harvest_mark`, `handoff_save`, `handoff_close`, and
        /// `handoff_load`, which records the load on the handoff) are
        /// rejected when their `project` override resolves to a project id other
        /// than the session's own. `doctor` is gated too, but only for a call that
        /// passes `fix: true` — a plain diagnostic read stays open, the flip to
        /// `needs_review` does not. `harvest_mark` needs
        /// `allow_all_projects_harvest` as well, for the reason recorded
        /// there. The
        /// session's own project (`project` omitted) and the shared global store
        /// (`project = "global"`) are always allowed.
        ///
        /// Keep this list in step with the `check_cross_project_write` call sites
        /// in `engram_mcp::server` and with `docs/users/configuration.md`; the
        /// three drifted apart once already.
        allow_cross_project_writes: Option<bool> = None,
            env "ENGRAMDB_SECURITY_ALLOW_CROSS_PROJECT_WRITES",
            flag Some("serve --allow-cross-project-writes");

        /// Whether the **MCP** harvest tools may read transcripts beyond the
        /// session's own project. Default `false` (`true` under
        /// `serve --listen`).
        ///
        /// Two things, not one, because both widen the same read: setting
        /// `all_projects` (every Claude Code conversation on the machine) *and*
        /// naming a different `project` (that one project's raw conversations).
        /// Cross-project *memory* reads stay ungated — memories are curated.
        ///
        /// A read, so the write gate above does not cover it — and unlike every
        /// other cross-project read, what comes back is raw conversation rather
        /// than curated memories: shell output, pasted credentials, source from
        /// an unrelated repo that happens to share the laptop. The harvest tools
        /// are auto-approved by `engramdb setup`, so without this the *model*
        /// decides to widen the scope, with no prompt, while reading content an
        /// attacker may have influenced.
        ///
        /// `harvest_mark` rides this too, even though it is a write. It resolves
        /// a session-id *prefix* against the target's transcripts and ledger and
        /// names every match in its ambiguity error, so under the write gate
        /// alone it answered the question `harvest_list` refuses: which sessions
        /// does that project have?
        ///
        /// The CLI's `--all-projects` is deliberately **not** gated: a human
        /// typing the flag is the request. This only governs an agent asking on
        /// its own behalf.
        allow_all_projects_harvest: Option<bool> = None,
            env "ENGRAMDB_SECURITY_ALLOW_ALL_PROJECTS_HARVEST",
            flag Some("serve --allow-all-projects-harvest");

        /// Whether a project's `[nli].model` may name a Hugging Face repository
        /// that is not one of the built-in NLI models. Default `false` in
        /// every mode.
        ///
        /// A project config is committed, and the model it names is downloaded
        /// and loaded (in the shared daemon when one is up) as soon as a session
        /// starts. Without this, opening a cloned repository could make the
        /// daemon fetch and parse any repository its author chose.
        allow_custom_model_repos: Option<bool> = None,
            env "ENGRAMDB_SECURITY_ALLOW_CUSTOM_MODEL_REPOS",
            flag Some("serve --allow-custom-model-repos");
    }
}

/// One `[security]` switch's effective value and where it came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct EffectiveSwitch {
    /// Dotted config key.
    pub key: &'static str,
    /// The value in force.
    pub value: bool,
    /// Where it came from. `Default` means the profile's default.
    pub source: SettingSource,
}

/// The `[security]` switches in force in a process: the explicit value
/// where one was set, otherwise the default of the process's profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct EffectiveSecurity {
    /// The profile whose defaults fill the unset switches.
    pub profile: SecurityProfile,
    /// See `SecurityConfig::allow_cross_project_writes`.
    pub allow_cross_project_writes: bool,
    /// See `SecurityConfig::allow_all_projects_harvest`.
    pub allow_all_projects_harvest: bool,
    /// See `SecurityConfig::allow_custom_model_repos`.
    pub allow_custom_model_repos: bool,
    sources: [SettingSource; 3],
}

impl EffectiveSecurity {
    /// Every switch with its value and source, in declaration order.
    pub fn switches(&self) -> [EffectiveSwitch; 3] {
        let keys = SecurityConfig::SETTINGS;
        [
            EffectiveSwitch {
                key: keys[0].key,
                value: self.allow_cross_project_writes,
                source: self.sources[0],
            },
            EffectiveSwitch {
                key: keys[1].key,
                value: self.allow_all_projects_harvest,
                source: self.sources[1],
            },
            EffectiveSwitch {
                key: keys[2].key,
                value: self.allow_custom_model_repos,
                source: self.sources[2],
            },
        ]
    }
}

impl SecurityConfig {
    /// A switch's default in a process of `profile`. `serve --listen`
    /// allows cross-project writes and harvest (its `/mcp` endpoint has no
    /// own project); `allow_custom_model_repos` is off in every mode,
    /// because it is about downloading arbitrary repositories, not access.
    pub fn profile_default(profile: SecurityProfile, key: &str) -> bool {
        profile == SecurityProfile::Server
            && matches!(
                key,
                "security.allow_cross_project_writes" | "security.allow_all_projects_harvest"
            )
    }

    /// The switches in force for `profile`. `sources` says where each
    /// explicit value came from; an explicit value with no entry there is
    /// taken to come from the file.
    pub fn effective(
        &self,
        profile: SecurityProfile,
        sources: &SettingSources,
    ) -> EffectiveSecurity {
        let keys = Self::SETTINGS;
        let resolve = |explicit: Option<bool>, key: &'static str| match explicit {
            Some(v) => (v, sources.get(key).copied().unwrap_or(SettingSource::File)),
            None => (Self::profile_default(profile, key), SettingSource::Default),
        };
        let (cross, cross_src) = resolve(self.allow_cross_project_writes, keys[0].key);
        let (harvest, harvest_src) = resolve(self.allow_all_projects_harvest, keys[1].key);
        let (repos, repos_src) = resolve(self.allow_custom_model_repos, keys[2].key);
        EffectiveSecurity {
            profile,
            allow_cross_project_writes: cross,
            allow_all_projects_harvest: harvest,
            allow_custom_model_repos: repos,
            sources: [cross_src, harvest_src, repos_src],
        }
    }

    /// Validate security configuration. There are no numeric bounds, so this
    /// is trivially `Ok`; it exists to mirror the other sections' `validate`
    /// pattern and give `GlobalConfig::validate` a uniform call site.
    pub fn validate(&self) -> Result<(), anyhow::Error> {
        Ok(())
    }
}

impl ServerConfig {
    /// Validate the values a server cannot start with.
    pub fn validate(&self) -> Result<(), anyhow::Error> {
        if self.default_port == 0 {
            anyhow::bail!("server.default_port must not be 0");
        }
        for (key, value) in [
            (
                "server.max_concurrent_ingests",
                self.max_concurrent_ingests as u64,
            ),
            ("server.fan_in_max_stores", self.fan_in_max_stores as u64),
            // 0 would answer every request with 413.
            ("server.max_body_bytes", self.max_body_bytes),
            ("server.max_sync_body_bytes", self.max_sync_body_bytes),
            ("server.max_blob_bytes", self.max_blob_bytes),
        ] {
            if value == 0 {
                anyhow::bail!("{key} must be at least 1");
            }
        }
        Ok(())
    }
}

impl RemoteConfig {
    /// Validate the intervals: a zero interval would spin the sync loop.
    pub fn validate(&self) -> Result<(), anyhow::Error> {
        for (key, value) in [
            ("remote.pull_interval_secs", self.pull_interval_secs),
            ("remote.request_timeout_secs", self.request_timeout_secs),
        ] {
            if value == 0 {
                anyhow::bail!("{key} must be at least 1");
            }
        }
        Ok(())
    }
}

impl SyncConfig {
    /// Validate the values the op log cannot work with.
    pub fn validate(&self) -> Result<(), anyhow::Error> {
        if self.keep_ops_days == 0 {
            anyhow::bail!("sync.keep_ops_days must be at least 1");
        }
        if self.segment_bytes < 64 * 1024 {
            anyhow::bail!(
                "sync.segment_bytes must be at least 65536 (got {})",
                self.segment_bytes
            );
        }
        // A closed segment is read back whole, up to 256 MiB decompressed
        // (one op past the limit fits under 64 MiB).
        if self.segment_bytes > 64 * MIB {
            anyhow::bail!(
                "sync.segment_bytes must be at most 67108864 (64 MiB, got {})",
                self.segment_bytes
            );
        }
        Ok(())
    }

    /// Whether sync runs: `enabled` when it is set, else whether a remote
    /// URL is set.
    pub fn is_enabled(&self, remote: &RemoteConfig) -> bool {
        self.enabled.unwrap_or(remote.url.is_some())
    }

    /// How transcript copies are fetched in a process of this profile:
    /// `transcripts_fetch` when it is set, else eager on the server and
    /// lazy on a device.
    pub fn transcripts_fetch_for(&self, profile: SecurityProfile) -> TranscriptsFetch {
        self.transcripts_fetch.unwrap_or(match profile {
            SecurityProfile::Server => TranscriptsFetch::Eager,
            SecurityProfile::Local => TranscriptsFetch::Lazy,
        })
    }

    /// The `--sync-kinds a,b,…` flag as overrides: the listed kinds on,
    /// every other kind off. An unknown kind is an error naming the known
    /// ones.
    pub fn kinds_overrides(kinds: &[String]) -> Result<SyncOverrides, String> {
        const KINDS: [&str; 9] = [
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
        if let Some(bad) = kinds.iter().find(|k| !KINDS.contains(&k.as_str())) {
            return Err(format!(
                "unknown sync kind {bad:?}; expected some of {}",
                KINDS.join(", ")
            ));
        }
        let on = |k: &str| Some(kinds.iter().any(|x| x == k));
        Ok(SyncOverrides {
            shared: on("shared"),
            personal: on("personal"),
            global: on("global"),
            groups: on("groups"),
            transcripts: on("transcripts"),
            usage: on("usage"),
            hook_stats: on("hook_stats"),
            ledger: on("ledger"),
            summaries: on("summaries"),
            ..SyncOverrides::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env_of(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: BTreeMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |k| map.get(k).cloned()
    }

    #[test]
    fn env_names_follow_the_section_key_rule() {
        for spec in ServerConfig::SETTINGS
            .iter()
            .chain(RemoteConfig::SETTINGS)
            .chain(SyncConfig::SETTINGS)
            .chain(DashboardConfig::SETTINGS)
        {
            let expected = format!("ENGRAMDB_{}", spec.key.replace('.', "_").to_uppercase());
            assert_eq!(spec.env, expected, "{}", spec.key);
        }
    }

    #[test]
    fn lists_split_on_commas_and_drop_blanks() {
        let mut cfg = ServerConfig::default();
        let mut sources = SettingSources::new();
        let errors = cfg.apply_env(
            &env_of(&[("ENGRAMDB_SERVER_LISTEN", " 127.0.0.1:7443, ,tailscale0 ")]),
            &mut sources,
        );
        assert!(errors.is_empty());
        assert_eq!(cfg.listen, ["127.0.0.1:7443", "tailscale0"]);
        assert_eq!(sources["server.listen"], SettingSource::Env);
    }

    #[test]
    fn a_bad_value_is_reported_and_leaves_the_setting() {
        let mut cfg = ServerConfig::default();
        let mut sources = SettingSources::new();
        let errors = cfg.apply_env(
            &env_of(&[
                ("ENGRAMDB_SERVER_DEFAULT_PORT", "70000"),
                ("ENGRAMDB_SERVER_LOCAL_DAEMON", "maybe"),
                ("ENGRAMDB_SERVER_MAX_BODY_BYTES", "10"),
            ]),
            &mut sources,
        );
        assert_eq!(errors.len(), 2, "{errors:?}");
        assert_eq!(cfg.default_port, 7443);
        assert!(!cfg.local_daemon);
        assert_eq!(cfg.max_body_bytes, 10, "the valid variable still applies");
        let msg = errors[0].to_string();
        assert!(msg.contains("ENGRAMDB_SERVER_DEFAULT_PORT"), "{msg}");
        assert!(msg.contains("server.default_port"), "{msg}");
        assert!(!sources.contains_key("server.default_port"));
    }

    #[test]
    fn an_empty_value_clears_an_optional_setting() {
        let mut cfg = RemoteConfig {
            url: Some("https://x".into()),
            ..RemoteConfig::default()
        };
        let errors = cfg.apply_env(
            &env_of(&[("ENGRAMDB_REMOTE_URL", "")]),
            &mut SettingSources::new(),
        );
        assert!(errors.is_empty());
        assert_eq!(cfg.url, None);
    }

    #[test]
    fn flags_win_over_env() {
        let mut cfg = DashboardConfig::default();
        let mut sources = SettingSources::new();
        cfg.apply_env(
            &env_of(&[("ENGRAMDB_DASHBOARD_PORT", "9000")]),
            &mut sources,
        );
        cfg.apply_overrides(
            &DashboardOverrides {
                port: Some(9001),
                ..Default::default()
            },
            &mut sources,
        );
        assert_eq!(cfg.port, Some(9001));
        assert_eq!(sources["dashboard.port"], SettingSource::Flag);
    }

    #[test]
    fn sync_defaults_follow_the_remote_and_the_profile() {
        let sync = SyncConfig::default();
        let mut remote = RemoteConfig::default();
        assert!(!sync.is_enabled(&remote));
        remote.url = Some("https://memory.example.com".into());
        assert!(sync.is_enabled(&remote));
        let off = SyncConfig {
            enabled: Some(false),
            ..SyncConfig::default()
        };
        assert!(!off.is_enabled(&remote));

        assert_eq!(
            sync.transcripts_fetch_for(SecurityProfile::Server),
            TranscriptsFetch::Eager
        );
        assert_eq!(
            sync.transcripts_fetch_for(SecurityProfile::Local),
            TranscriptsFetch::Lazy
        );
    }

    #[test]
    fn sync_kinds_flag_turns_off_the_unlisted_kinds() {
        let flags = SyncConfig::kinds_overrides(&["shared".into(), "ledger".into()]).unwrap();
        let mut cfg = SyncConfig::default();
        cfg.apply_overrides(&flags, &mut SettingSources::new());
        assert!(cfg.shared && cfg.ledger);
        assert!(!cfg.personal && !cfg.transcripts && !cfg.summaries);
        let err = SyncConfig::kinds_overrides(&["bogus".into()]).unwrap_err();
        assert!(err.contains("bogus") && err.contains("hook_stats"), "{err}");
    }

    #[test]
    fn booleans_accept_the_usual_spellings() {
        for t in ["1", "true", "TRUE", "Yes", "on"] {
            assert_eq!(parse_bool(t), Ok(true), "{t}");
        }
        for f in ["0", "false", "No", "OFF"] {
            assert_eq!(parse_bool(f), Ok(false), "{f}");
        }
        assert!(parse_bool("").is_err());
        assert!(<Option<bool> as SettingValue>::parse_env("").is_err());
    }

    #[test]
    fn sections_parse_from_toml_with_defaults_for_missing_keys() {
        let cfg: ServerConfig = toml::from_str("listen = [\"tailscale0\"]\n").unwrap();
        assert_eq!(cfg.listen, ["tailscale0"]);
        assert_eq!(cfg.default_port, 7443);
        let dash: DashboardConfig = toml::from_str("bind = \"0.0.0.0\"\n").unwrap();
        assert_eq!(dash.bind, IpAddr::V4(Ipv4Addr::UNSPECIFIED));
        let sync: SyncConfig = toml::from_str(
            "transcripts_fetch = \"eager\"\n[projects.\"0123456789abcdef\"]\nshared = \"git-only\"\n",
        )
        .unwrap();
        assert_eq!(sync.transcripts_fetch, Some(TranscriptsFetch::Eager));
        let project = &sync.projects["0123456789abcdef"];
        assert_eq!(project.shared, SharedSync::GitOnly);
        assert!(project.enabled);
    }
}
