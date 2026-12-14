//! Start the MCP server: stdio for one agent session, or network mode with
//! `--listen`.

pub mod listen;

use crate::output::OutputFormatter;
use anyhow::Result;
use engram_mcp::server;
use engramdb::types::EmbeddingBackend;
use std::net::SocketAddr;
use std::path::Path;

/// The port `--transport sse` used when `--port` was not given.
const SSE_DEFAULT_PORT: u16 = 3100;

/// The network-server flags this release reads. `--listen` warns about any
/// other given flag rather than accepting it in silence.
const USED_SERVER_FLAGS: &[&str] = &[
    "--default-port",
    "--allowed-host",
    "--allowed-origin",
    "--max-body-bytes",
    "--max-sync-body-bytes",
    "--mcp-session-keep-alive-secs",
    "--max-concurrent-ingests",
    "--fan-in-max-stores",
    "--allow-cross-project-writes",
    "--allow-all-projects-harvest",
    "--allow-custom-model-repos",
];

/// How `serve` was asked to run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServeMode {
    /// stdio MCP for one session (`--transport stdio`, the default).
    Stdio,
    /// Network mode: `--listen` with its values (empty for a bare flag).
    Listen(Vec<String>),
    /// The deprecated `--transport sse [--port N]`, an alias of
    /// `--listen 127.0.0.1:N`.
    LegacySse(Option<u16>),
}

impl ServeMode {
    /// Decide the mode from the `serve` arguments. clap already refuses
    /// `--listen` together with `--transport` or `--port`.
    pub fn from_args(
        transport: Option<&str>,
        port: Option<u16>,
        listen: Option<Vec<String>>,
    ) -> Result<Self> {
        if let Some(values) = listen {
            return Ok(Self::Listen(values));
        }
        match transport.unwrap_or("stdio") {
            "stdio" => Ok(Self::Stdio),
            "sse" => Ok(Self::LegacySse(port)),
            other => anyhow::bail!(
                "Unknown transport: {}. Use 'stdio', or `--listen <addr>` for network mode.",
                other
            ),
        }
    }
}

/// How often a stdio session hands the stores it wrote to the daemon.
const STDIO_HINT_PERIOD: std::time::Duration = std::time::Duration::from_secs(2);

/// Start the MCP server in `mode`. `server_args` are the network-server
/// flags; a stdio session refuses them rather than ignoring them.
pub async fn run_serve(
    dir: &Path,
    mode: ServeMode,
    server_args: &crate::server_args::ServeServerArgs,
    embedding_backend: Option<EmbeddingBackend>,
    formatter: &OutputFormatter,
) -> Result<()> {
    let dir = dir.to_path_buf();
    let refuse_server_flags = |session: &str| -> Result<()> {
        if server_args.is_empty() {
            return Ok(());
        }
        anyhow::bail!(
            "{} only apply to the network server (`engramdb serve --listen`), not to {session}",
            server_args.given().join(", ")
        )
    };
    // `None` for the deprecated alias, which keeps today's one-project
    // HTTP server; the network server otherwise.
    let (global, entries) = match mode {
        ServeMode::Stdio => {
            refuse_server_flags("a stdio session")?;
            // Tell the daemon's sync loop which stores this session wrote,
            // every few seconds and once at the end.
            let global = engramdb::storage::config::load_global_config_or_default().await;
            let flusher = engramdb::sync::agent::install_hint_collector(
                &global,
                !engramdb::types::in_process_override(),
            )
            .then(|| engramdb::sync::agent::spawn_hint_flusher(STDIO_HINT_PERIOD))
            .flatten();
            let result = server::run_stdio(dir, embedding_backend).await;
            if let Some(flusher) = flusher {
                flusher.abort();
                engramdb::sync::agent::flush_hints(engramdb::sync::agent::HINT_TIMEOUT).await;
            }
            result?;
            return Ok(());
        }
        ServeMode::LegacySse(port) => {
            // The alias keeps what it did before: the local security
            // profile, no network-server flags, loopback only, `--dir` as
            // its project.
            refuse_server_flags("`--transport sse`")?;
            let port = port.unwrap_or(SSE_DEFAULT_PORT);
            formatter.print_warning(&format!(
                "`serve --transport sse` is deprecated and will be removed in the next \
                 release. Use `serve --listen 127.0.0.1:{port}` instead."
            ));
            (None, vec![format!("127.0.0.1:{port}")])
        }
        ServeMode::Listen(flag) => {
            // First thing in network mode: the server security profile and
            // the server flags, then the settings (flag > env > global file
            // > default).
            let flag_listen = (!flag.is_empty()).then(|| flag.clone());
            let config = crate::server_args::enter_server_mode(server_args, flag_listen).await?;
            let unused = server_args
                .given()
                .into_iter()
                .filter(|f| !USED_SERVER_FLAGS.contains(f))
                .collect::<Vec<_>>();
            if !unused.is_empty() {
                formatter.print_warning(&format!(
                    "{} have no effect yet: this release does not use them",
                    unused.join(", ")
                ));
            }
            let entries = listen::choose_entries(flag, config.server.listen.clone())?;
            (Some(config), entries)
        }
    };
    let server_config = global
        .as_ref()
        .map(|g| g.server.clone())
        .unwrap_or_default();
    let resolved = listen::resolve_entries(&entries, server_config.default_port)?;

    // Bind every address before any startup work, so a wrong address fails
    // at once and names itself.
    let mut listeners = Vec::with_capacity(resolved.addrs.len());
    let mut bound = Vec::with_capacity(resolved.addrs.len());
    for addr in &resolved.addrs {
        let l = bind(*addr).map_err(|e| bind_error(*addr, &resolved.addrs, e))?;
        bound.push(l.local_addr().unwrap_or(*addr));
        listeners.push(l);
    }

    let interfaces = if bound.iter().any(|a| a.ip().is_unspecified()) {
        listen::system_interfaces().unwrap_or_default()
    } else {
        listen::Interfaces::new()
    };
    let mut extra_hosts = resolved.host_names.clone();
    extra_hosts.extend(server_config.allowed_hosts.iter().cloned());
    let allowed_hosts = listen::allowed_hosts_for(&bound, &interfaces, &extra_hosts);

    // Printed once the startup work has succeeded, right before the
    // listeners accept: a startup failure never follows a "listening" line.
    let line = listen::startup_line(&bound);
    let on_ready = || {
        tracing::info!("{line}");
        formatter.print_message(&line);
    };
    match global {
        Some(global) => {
            let options = engram_server::ServerOptions::from_config(&global, allowed_hosts);
            engram_server::run(listeners, options, on_ready).await
        }
        None => {
            let options = server::HttpOptions {
                allowed_hosts,
                allowed_origins: server_config.allowed_origins.clone(),
                max_body_bytes: usize::try_from(server_config.max_body_bytes).unwrap_or(usize::MAX),
            };
            server::run_http(dir, listeners, options, embedding_backend, on_ready).await
        }
    }
}

/// Bind one listen address. An IPv6 socket is IPv6-only, so `[::]` and
/// `0.0.0.0` on one port are two separate listeners, exactly as listed (on
/// Linux a dual-stack `[::]` would otherwise take the IPv4 port too).
fn bind(addr: SocketAddr) -> std::io::Result<tokio::net::TcpListener> {
    use socket2::{Domain, Protocol, Socket, Type};
    let socket = Socket::new(Domain::for_address(addr), Type::STREAM, Some(Protocol::TCP))?;
    if addr.is_ipv6() {
        socket.set_only_v6(true)?;
    }
    // What `tokio::net::TcpListener::bind` does: a restarted server can bind
    // while the old connections sit in TIME_WAIT.
    #[cfg(unix)]
    socket.set_reuse_address(true)?;
    socket.bind(&addr.into())?;
    socket.listen(1024)?;
    socket.set_nonblocking(true)?;
    tokio::net::TcpListener::from_std(socket.into())
}

/// The error for a failed bind of `addr`, naming the other listed address it
/// overlaps with when that is the likely cause.
fn bind_error(addr: SocketAddr, all: &[SocketAddr], e: std::io::Error) -> anyhow::Error {
    let overlap = (e.kind() == std::io::ErrorKind::AddrInUse)
        .then(|| {
            all.iter().find(|o| {
                **o != addr
                    && o.port() == addr.port()
                    && o.is_ipv4() == addr.is_ipv4()
                    && (o.ip().is_unspecified() || addr.ip().is_unspecified())
            })
        })
        .flatten();
    match overlap {
        Some(o) => anyhow::anyhow!(
            "cannot listen on {addr}: {e}. It overlaps {o}, also listed: an unspecified \
             address already takes every address of its family on that port. List one or \
             the other"
        ),
        None => anyhow::Error::new(e).context(format!("cannot listen on {addr}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn listen_selects_network_mode() {
        let m = ServeMode::from_args(None, None, Some(vec![])).unwrap();
        assert_eq!(m, ServeMode::Listen(vec![]));
    }

    #[test]
    fn stdio_is_the_default() {
        assert_eq!(
            ServeMode::from_args(None, None, None).unwrap(),
            ServeMode::Stdio
        );
    }

    #[test]
    fn sse_is_the_deprecated_alias() {
        assert_eq!(
            ServeMode::from_args(Some("sse"), Some(9), None).unwrap(),
            ServeMode::LegacySse(Some(9))
        );
    }

    /// `[::]` is IPv6-only, so it and `0.0.0.0` share a port.
    #[tokio::test]
    async fn ipv4_and_ipv6_wildcards_bind_side_by_side() {
        let v4 = bind("0.0.0.0:0".parse().unwrap()).unwrap();
        let port = v4.local_addr().unwrap().port();
        match bind(SocketAddr::new("::".parse().unwrap(), port)) {
            Ok(_) => {}
            // A machine without IPv6 cannot test this.
            Err(e) if e.kind() == std::io::ErrorKind::AddrNotAvailable => {}
            Err(e) if e.raw_os_error() == Some(97) => {} // EAFNOSUPPORT
            Err(e) => panic!("[::]:{port} did not bind beside 0.0.0.0: {e}"),
        }
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn an_overlap_with_a_wildcard_is_named() {
        let wild: SocketAddr = "0.0.0.0:0".parse().unwrap();
        let _v4 = bind(wild).unwrap();
        let port = _v4.local_addr().unwrap().port();
        let wild = SocketAddr::new(wild.ip(), port);
        let specific = SocketAddr::new(std::net::Ipv4Addr::LOCALHOST.into(), port);
        let e = bind(specific).unwrap_err();
        let msg = bind_error(specific, &[wild, specific], e).to_string();
        assert!(msg.contains("overlaps 0.0.0.0"), "{msg}");
    }

    #[test]
    fn an_unknown_transport_is_refused() {
        assert!(ServeMode::from_args(Some("pigeon"), None, None).is_err());
    }
}
