//! The flags of `engramdb serve` that set `[server]` and `[security]`
//! settings, and the resolution of the network server's settings (flag >
//! `ENGRAMDB_*` env > global config file > default; see
//! `engram_types::settings`).
//!
//! `--listen`, the switch into network mode, is not here: it chooses the
//! mode as well as supplying `server.listen`, so it lives with the serve
//! command. Every flag here applies only in network mode.

use clap::Args;
use engramdb::types::config::{GlobalConfig, SecurityOverrides, SecurityProfile, ServerOverrides};
use engramdb::types::settings::parse_bool;

/// `[server]` and `[security]` flags of `engramdb serve`. They apply only
/// to the network server.
#[derive(Args, Debug, Clone, Default, PartialEq)]
pub struct ServeServerArgs {
    /// Port for a listen address that names no port [config: server.default_port; env: ENGRAMDB_SERVER_DEFAULT_PORT; default: 7443]
    #[arg(long, value_name = "PORT")]
    pub default_port: Option<u16>,

    /// Host name to accept besides loopback names and the bound addresses, e.g. the proxy's public name; repeatable [config: server.allowed_hosts; env: ENGRAMDB_SERVER_ALLOWED_HOSTS]
    #[arg(long = "allowed-host", value_name = "NAME", value_delimiter = ',')]
    pub allowed_hosts: Vec<String>,

    /// Browser origin to let through; repeatable [config: server.allowed_origins; env: ENGRAMDB_SERVER_ALLOWED_ORIGINS]
    #[arg(long = "allowed-origin", value_name = "ORIGIN", value_delimiter = ',')]
    pub allowed_origins: Vec<String>,

    /// Largest MCP request body in bytes [config: server.max_body_bytes; default: 16 MiB]
    #[arg(long, value_name = "BYTES")]
    pub max_body_bytes: Option<u64>,

    /// Largest sync push batch in bytes [config: server.max_sync_body_bytes; default: 64 MiB]
    #[arg(long, value_name = "BYTES")]
    pub max_sync_body_bytes: Option<u64>,

    /// Largest compressed transcript blob in bytes [config: server.max_blob_bytes; default: 64 MiB]
    #[arg(long, value_name = "BYTES")]
    pub max_blob_bytes: Option<u64>,

    /// Seconds a legacy MCP session may stay idle [config: server.mcp_session_keep_alive_secs; default: 1800]
    #[arg(long, value_name = "SECS")]
    pub mcp_session_keep_alive_secs: Option<u64>,

    /// Embedding ingests that may run at once [config: server.max_concurrent_ingests; default: 2]
    #[arg(long, value_name = "N")]
    pub max_concurrent_ingests: Option<usize>,

    /// Most stores one all-projects query fans into [config: server.fan_in_max_stores; default: 1000]
    #[arg(long, value_name = "N")]
    pub fan_in_max_stores: Option<usize>,

    /// Keep each store's parsed index rows in memory between queries [config: server.index_row_cache; default: true]
    #[arg(long, value_name = "BOOL", num_args = 0..=1, default_missing_value = "true", value_parser = parse_bool)]
    pub index_row_cache: Option<bool>,

    /// Keep each store's chunk vectors in memory for the vector search [config: server.vector_cache; default: true]
    #[arg(long, value_name = "BOOL", num_args = 0..=1, default_missing_value = "true", value_parser = parse_bool)]
    pub vector_cache: Option<bool>,

    /// Seconds between returns of freed heap memory to the OS; 0 turns it off [config: server.heap_trim_interval_secs; default: 10]
    #[arg(long, value_name = "SECS")]
    pub heap_trim_interval_secs: Option<u64>,

    /// Keep every transcript copy, ignoring the archive size budget [config: server.keep_all_transcripts; default: true]
    #[arg(long, value_name = "BOOL", num_args = 0..=1, default_missing_value = "true", value_parser = parse_bool)]
    pub keep_all_transcripts: Option<bool>,

    /// Also bind the daemon socket, so CLI runs and hooks on this host share the server's models [config: server.local_daemon; default: false]
    #[arg(long, value_name = "BOOL", num_args = 0..=1, default_missing_value = "true", value_parser = parse_bool)]
    pub local_daemon: Option<bool>,

    /// Let MCP tools write to any project [config: security.allow_cross_project_writes; env: ENGRAMDB_SECURITY_ALLOW_CROSS_PROJECT_WRITES; default on the server: true]
    #[arg(long, value_name = "BOOL", num_args = 0..=1, default_missing_value = "true", value_parser = parse_bool)]
    pub allow_cross_project_writes: Option<bool>,

    /// Let MCP harvest tools read every project's transcripts [config: security.allow_all_projects_harvest; env: ENGRAMDB_SECURITY_ALLOW_ALL_PROJECTS_HARVEST; default on the server: true]
    #[arg(long, value_name = "BOOL", num_args = 0..=1, default_missing_value = "true", value_parser = parse_bool)]
    pub allow_all_projects_harvest: Option<bool>,

    /// Let [nli].model name a repository that is not built in [config: security.allow_custom_model_repos; env: ENGRAMDB_SECURITY_ALLOW_CUSTOM_MODEL_REPOS; default: false]
    #[arg(long, value_name = "BOOL", num_args = 0..=1, default_missing_value = "true", value_parser = parse_bool)]
    pub allow_custom_model_repos: Option<bool>,
}

impl ServeServerArgs {
    /// Whether no flag was given.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// The flags that were given, as the long names a user typed.
    pub fn given(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        let (server, security) = self.overrides();
        let mut push = |given: bool, name: &'static str| {
            if given {
                out.push(name);
            }
        };
        push(server.default_port.is_some(), "--default-port");
        push(server.allowed_hosts.is_some(), "--allowed-host");
        push(server.allowed_origins.is_some(), "--allowed-origin");
        push(server.max_body_bytes.is_some(), "--max-body-bytes");
        push(
            server.max_sync_body_bytes.is_some(),
            "--max-sync-body-bytes",
        );
        push(server.max_blob_bytes.is_some(), "--max-blob-bytes");
        push(
            server.mcp_session_keep_alive_secs.is_some(),
            "--mcp-session-keep-alive-secs",
        );
        push(
            server.max_concurrent_ingests.is_some(),
            "--max-concurrent-ingests",
        );
        push(server.fan_in_max_stores.is_some(), "--fan-in-max-stores");
        push(server.index_row_cache.is_some(), "--index-row-cache");
        push(server.vector_cache.is_some(), "--vector-cache");
        push(
            server.heap_trim_interval_secs.is_some(),
            "--heap-trim-interval-secs",
        );
        push(
            server.keep_all_transcripts.is_some(),
            "--keep-all-transcripts",
        );
        push(server.local_daemon.is_some(), "--local-daemon");
        push(
            security.allow_cross_project_writes.is_some(),
            "--allow-cross-project-writes",
        );
        push(
            security.allow_all_projects_harvest.is_some(),
            "--allow-all-projects-harvest",
        );
        push(
            security.allow_custom_model_repos.is_some(),
            "--allow-custom-model-repos",
        );
        out
    }

    /// The flag layers of `[server]` and `[security]`. `server.listen` is
    /// left unset: `--listen` belongs to the serve command.
    pub fn overrides(&self) -> (ServerOverrides, SecurityOverrides) {
        let list = |v: &Vec<String>| (!v.is_empty()).then(|| v.clone());
        (
            ServerOverrides {
                listen: None,
                default_port: self.default_port,
                allowed_hosts: list(&self.allowed_hosts),
                allowed_origins: list(&self.allowed_origins),
                max_body_bytes: self.max_body_bytes,
                max_sync_body_bytes: self.max_sync_body_bytes,
                max_blob_bytes: self.max_blob_bytes,
                mcp_session_keep_alive_secs: self.mcp_session_keep_alive_secs,
                max_concurrent_ingests: self.max_concurrent_ingests,
                fan_in_max_stores: self.fan_in_max_stores,
                index_row_cache: self.index_row_cache,
                vector_cache: self.vector_cache,
                heap_trim_interval_secs: self.heap_trim_interval_secs,
                keep_all_transcripts: self.keep_all_transcripts,
                local_daemon: self.local_daemon,
            },
            SecurityOverrides {
                allow_cross_project_writes: self.allow_cross_project_writes,
                allow_all_projects_harvest: self.allow_all_projects_harvest,
                allow_custom_model_repos: self.allow_custom_model_repos,
            },
        )
    }
}

/// Enter network-server mode and resolve its settings.
///
/// Sets the process's security profile to [`SecurityProfile::Server`] and
/// records the `[security]` flags for the process (the gates re-read the
/// global config on every call), then loads the global config file and the
/// environment strictly — a bad `ENGRAMDB_*` value is an error — and
/// applies the `[server]` flags. `listen` is the `--listen` flag's
/// addresses, `None` for a bare `--listen`.
///
/// Call it first thing in `serve --listen`, before anything reads config.
pub async fn enter_server_mode(
    args: &ServeServerArgs,
    listen: Option<Vec<String>>,
) -> anyhow::Result<GlobalConfig> {
    engramdb::storage::config::set_security_profile(SecurityProfile::Server);
    let (mut server, security) = args.overrides();
    server.listen = listen;
    engramdb::storage::config::set_security_flags(security);
    let mut config =
        engramdb::storage::config::load_global_settings(SecurityProfile::Server).await?;
    let mut sources = std::mem::take(&mut config.sources);
    config.server.apply_overrides(&server, &mut sources);
    config.sources = sources;
    config.server.validate()?;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: ServeServerArgs,
    }

    fn parse(argv: &[&str]) -> ServeServerArgs {
        let mut full = vec!["serve"];
        full.extend_from_slice(argv);
        Cli::try_parse_from(full).unwrap().args
    }

    #[test]
    fn no_flags_is_empty() {
        let args = parse(&[]);
        assert!(args.is_empty());
        assert!(args.given().is_empty());
    }

    #[test]
    fn a_bare_switch_means_true_and_a_value_is_parsed() {
        let args = parse(&[
            "--local-daemon",
            "--allow-cross-project-writes=false",
            "--allowed-host",
            "a.example,b.example",
            "--allowed-host",
            "c.example",
        ]);
        let (server, security) = args.overrides();
        assert_eq!(server.local_daemon, Some(true));
        assert_eq!(security.allow_cross_project_writes, Some(false));
        assert_eq!(
            server.allowed_hosts.as_deref(),
            Some(&["a.example".into(), "b.example".into(), "c.example".into()][..])
        );
        assert_eq!(server.listen, None);
        assert_eq!(
            args.given(),
            [
                "--allowed-host",
                "--local-daemon",
                "--allow-cross-project-writes"
            ]
        );
    }

    #[test]
    fn a_bad_boolean_is_refused() {
        let mut full = vec!["serve", "--local-daemon=maybe"];
        full.truncate(2);
        assert!(Cli::try_parse_from(full).is_err());
    }

    #[tokio::test]
    async fn server_mode_sets_the_profile_and_applies_flags_over_defaults() {
        let args = parse(&[
            "--default-port",
            "9443",
            "--allow-all-projects-harvest=false",
        ]);
        let config = enter_server_mode(&args, Some(vec!["127.0.0.1".into()]))
            .await
            .unwrap();
        assert_eq!(
            engramdb::storage::config::security_profile(),
            SecurityProfile::Server
        );
        assert_eq!(config.server.default_port, 9443);
        assert_eq!(config.server.listen, ["127.0.0.1"]);
        let eff = engramdb::storage::config::load_global_config_or_default()
            .await
            .effective_security(SecurityProfile::Server);
        assert!(eff.allow_cross_project_writes, "server default");
        assert!(!eff.allow_all_projects_harvest, "the flag wins");
    }
}
