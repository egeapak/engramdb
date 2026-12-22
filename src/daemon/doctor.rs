//! Daemon health probe for the environment doctor.
//!
//! This lives in the `daemon` module (which may depend on `ops`) rather than in
//! `ops::doctor`, so that `ops` does not depend "upward" on `daemon`. The CLI
//! layer — which depends on both — injects the resulting [`EnvironmentCheck`]
//! into [`crate::ops::doctor_environment`].

use crate::ops::{CheckStatus, EnvironmentCheck};

/// How many trailing daemon-log lines to surface. Enough to carry a panic
/// message plus its context, short enough not to bury the rest of `doctor`.
const LOG_TAIL_LINES: usize = 10;

/// Inspect the shared embedding daemon: configured? reachable? Informational
/// only — the daemon is optional and auto-spawned by the next MCP run, so a
/// stopped daemon is never a failure.
///
/// Takes no project directory: the daemon's settings come only from the
/// global config file, whichever project `doctor` runs in. A project config
/// that still sets `[daemon]` keys is reported by the project's own config
/// check (`ops::doctor`), not here.
pub async fn check_daemon() -> EnvironmentCheck {
    let global_path = crate::storage::paths::global_config_path().ok();
    let config = match &global_path {
        Some(p) => match crate::storage::config::load_global_config(p).await {
            Ok(c) => c,
            Err(e) => {
                return EnvironmentCheck {
                    name: "Embedding daemon".to_string(),
                    passed: false,
                    message: format!("global config {} does not parse: {e}", p.display()),
                    suggestion: Some(format!(
                        "Fix the syntax in {}; until then every daemon setting is a default",
                        p.display()
                    )),
                    details: vec![],
                    status: Some(CheckStatus::Fail),
                };
            }
        },
        None => crate::types::GlobalConfig::default(),
    };
    let socket = super::resolve_socket(None, &config.daemon);
    let mut details = vec![
        format!("socket: {}", socket.display()),
        format!(
            "config: {} (enabled={}, idle_timeout_secs={})",
            global_path
                .as_deref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "<no global config dir>".to_string()),
            config.daemon.enabled,
            config.daemon.idle_timeout_secs
        ),
    ];
    if let Err(e) = config.validate() {
        details.push(format!("invalid global config value: {e}"));
    }

    if !config.daemon.enabled {
        return EnvironmentCheck {
            name: "Embedding daemon".to_string(),
            passed: true,
            message: "disabled in the global config (models load in-process per MCP)".to_string(),
            suggestion: None,
            details,
            status: Some(CheckStatus::Info),
        };
    }

    // Attach the tail of the daemon log whenever there is one. An
    // auto-spawned daemon is detached, so this file is the only record of why
    // it failed; surfacing it here is what turns "the daemon isn't running"
    // into an actionable diagnosis.
    let log_path = super::daemon_log_path(&socket);
    let tail = super::logging::tail(&log_path, LOG_TAIL_LINES);
    if !tail.is_empty() {
        details.push(format!("log: {}", log_path.display()));
        details.extend(tail.into_iter().map(|l| format!("  {l}")));
    }

    // A folder the daemon refuses (another owner, group/other bits) makes
    // every spawn fail the same way. It is not self-correcting, so it must not
    // read as the ordinary "not running yet".
    let daemon_dir = super::daemon_dir_for(&socket);
    let folder_problem = super::transport::daemon_dir_problem(&daemon_dir);

    let status = super::query_status(&socket).await;
    // A listener that runs as another user is refused by every client
    // (`transport::connect`'s peer check), so it reads as "not running" to
    // `query_status`. It is not self-correcting: a spawn cannot bind a path
    // someone else holds.
    let connect_error = match &status {
        Ok(Some(_)) => None,
        _ => super::transport::connect(&socket).await.err(),
    };
    // A socket that refuses the connection has no listener: what every
    // stopped daemon leaves behind, and what the next one takes over
    // (`transport::bind_or_yield`).
    let left_behind = connect_error
        .as_ref()
        .is_some_and(|e| e.kind() == std::io::ErrorKind::ConnectionRefused)
        && is_socket(&socket);
    let peer_refused = connect_error.filter(|e| e.kind() == std::io::ErrorKind::PermissionDenied);

    match status {
        _ if peer_refused.is_some() => EnvironmentCheck {
            name: "Embedding daemon".to_string(),
            passed: false,
            message: format!(
                "the daemon socket is served by another user — every session refuses it: {}",
                peer_refused.map(|e| e.to_string()).unwrap_or_default()
            ),
            suggestion: Some(
                "Find out who runs that process and stop it, or point the socket at a \
                 private folder (global [daemon].socket_path); until then models load \
                 in-process."
                    .to_string(),
            ),
            details,
            status: Some(CheckStatus::Fail),
        },
        Ok(Some(s)) => {
            details.push(format!(
                "pid {}, uptime {}s, {} model(s) loaded, {} requests served (cumulative)",
                s.pid, s.uptime_secs, s.bundles_loaded, s.requests.total
            ));
            EnvironmentCheck {
                name: "Embedding daemon".to_string(),
                passed: true,
                message: format!("running (protocol v{})", s.version),
                suggestion: None,
                details,
                status: Some(CheckStatus::Info),
            }
        }
        // Nothing answered. Whether that is normal depends on what is at the
        // socket path. Nothing there (no daemon has been needed yet), or a
        // socket no process listens on (the last daemon stopped), is fine and
        // self-correcting. Anything else at the path — a file, or a daemon
        // that accepts and never replies — is not: the next spawn hits the
        // same obstruction this one did, and reporting it as "auto-spawned on
        // the next MCP run" would be wrong.
        _ if folder_problem.is_some() => EnvironmentCheck {
            name: "Embedding daemon".to_string(),
            passed: false,
            message: format!(
                "the daemon folder is refused — every spawn will keep failing: {}",
                folder_problem.map(|e| e.to_string()).unwrap_or_default()
            ),
            suggestion: Some(format!(
                "Make {} yours with mode 700 (`chmod 700 {}`), or point the socket at a \
                 private folder; until then models load in-process.",
                daemon_dir.display(),
                daemon_dir.display()
            )),
            details,
            status: Some(CheckStatus::Fail),
        },
        _ if socket.exists() && !left_behind => EnvironmentCheck {
            name: "Embedding daemon".to_string(),
            passed: false,
            message: "socket exists but no daemon answers — every spawn will keep failing"
                .to_string(),
            suggestion: Some(format!(
                "Stop any wedged daemon, then remove {} and run `engramdb daemon restart`.",
                socket.display()
            )),
            details,
            status: Some(CheckStatus::Fail),
        },
        _ => EnvironmentCheck {
            name: "Embedding daemon".to_string(),
            passed: true,
            message: "not running (auto-spawned on the next MCP run)".to_string(),
            suggestion: Some(
                "Run `engramdb daemon status` or `engramdb daemon restart`.".to_string(),
            ),
            details,
            status: Some(CheckStatus::Info),
        },
    }
}

#[cfg(unix)]
fn is_socket(path: &std::path::Path) -> bool {
    use std::os::unix::fs::FileTypeExt;
    std::fs::metadata(path).is_ok_and(|m| m.file_type().is_socket())
}

/// A named pipe vanishes with its daemon and leaves nothing behind.
#[cfg(not(unix))]
fn is_socket(_path: &std::path::Path) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use tempfile::TempDir;

    /// Write the global config (per-process temp dir under the test harness).
    fn write_global(toml: &str) {
        let path = crate::storage::paths::global_config_path().unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, toml).unwrap();
    }

    /// Point the global `[daemon].socket_path` at `socket`.
    fn global_with_socket(socket: &Path, enabled: bool) {
        write_global(&format!(
            "[daemon]\nenabled = {enabled}\nsocket_path = {:?}\n",
            socket.display().to_string()
        ));
    }

    #[tokio::test]
    async fn occupied_socket_with_no_daemon_is_a_failure() {
        // The pathological case: something owns the path but will not serve.
        // Reporting this as "auto-spawned on the next MCP run" is wrong — the
        // next run hits the same obstruction, forever.
        let sock_dir = crate::daemon::private_tempdir();
        let socket = sock_dir.path().join("d.sock");
        std::fs::write(&socket, b"not a socket").unwrap();
        global_with_socket(&socket, true);

        let check = check_daemon().await;

        assert!(
            !check.passed,
            "an occupied-but-dead socket must fail, got: {}",
            check.message
        );
        assert_eq!(check.status, Some(CheckStatus::Fail));
        assert!(
            check.suggestion.is_some_and(|s| s.contains("restart")),
            "a failing daemon check must say how to recover"
        );
    }

    /// A daemon that stopped leaves its socket file behind, and the next one
    /// takes it over: that is "not running", not a failure.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_socket_left_by_a_stopped_daemon_is_not_a_failure() {
        let sock_dir = crate::daemon::private_tempdir();
        let socket = sock_dir.path().join("d.sock");
        drop(
            crate::daemon::transport::bind_or_yield(&socket)
                .await
                .unwrap()
                .expect("bound"),
        );
        assert!(socket.exists(), "the socket file stays behind");
        global_with_socket(&socket, true);

        let check = check_daemon().await;

        assert!(check.passed, "got: {}", check.message);
        assert_eq!(check.status, Some(CheckStatus::Info));
        assert!(check.message.contains("not running"), "{}", check.message);
    }

    /// A daemon that accepts and never replies is wedged, and still fails.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_listener_that_never_replies_is_a_failure() {
        let sock_dir = crate::daemon::private_tempdir();
        let socket = sock_dir.path().join("d.sock");
        let _listener = crate::daemon::transport::bind_or_yield(&socket)
            .await
            .unwrap()
            .expect("bound");
        global_with_socket(&socket, true);

        let check = check_daemon().await;

        assert!(!check.passed, "got: {}", check.message);
        assert_eq!(check.status, Some(CheckStatus::Fail));
    }

    /// A socket served by another user is refused by every client, so doctor
    /// must report it as a failure rather than "not running".
    #[cfg(unix)]
    #[tokio::test]
    async fn a_socket_served_by_another_user_is_a_failure() {
        let sock_dir = crate::daemon::private_tempdir();
        let socket = sock_dir.path().join("d.sock");
        let _listener = crate::daemon::transport::bind_or_yield(&socket)
            .await
            .unwrap()
            .expect("bound");
        global_with_socket(&socket, true);
        crate::daemon::transport::set_expected_peer_uid_for_test(
            crate::daemon::current_euid().wrapping_add(1),
        );

        let check = check_daemon().await;

        assert!(!check.passed, "got: {}", check.message);
        assert_eq!(check.status, Some(CheckStatus::Fail));
        assert!(check.message.contains("another user"), "{}", check.message);
    }

    /// A loose daemon folder makes every spawn fail, so doctor must say so —
    /// not report the ordinary "not running, auto-spawned next time".
    #[cfg(unix)]
    #[tokio::test]
    async fn refused_daemon_folder_is_a_failure() {
        use std::os::unix::fs::PermissionsExt;
        let sock_dir = TempDir::new().unwrap();
        std::fs::set_permissions(sock_dir.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
        global_with_socket(&sock_dir.path().join("d.sock"), true);

        let check = check_daemon().await;

        assert!(!check.passed, "got: {}", check.message);
        assert_eq!(check.status, Some(CheckStatus::Fail));
        assert!(check.message.contains("refused"), "{}", check.message);
        assert!(
            check.suggestion.is_some_and(|s| s.contains("chmod 700")),
            "the check must name the fix"
        );
    }

    #[tokio::test]
    async fn absent_socket_is_informational_not_a_failure() {
        // The control: no socket at all is the ordinary cold-start state and
        // really is self-correcting, so it must stay Info. Without this the
        // test above could be satisfied by failing on everything.
        let sock_dir = crate::daemon::private_tempdir();
        let socket = sock_dir.path().join("never-created.sock");
        global_with_socket(&socket, true);

        let check = check_daemon().await;

        assert!(check.passed, "a cold start is not a failure");
        assert_eq!(check.status, Some(CheckStatus::Info));
        assert!(check.message.contains("not running"));
        let global = crate::storage::paths::global_config_path().unwrap();
        assert!(
            check
                .details
                .iter()
                .any(|d| d.contains(&global.display().to_string())),
            "the check must name the global config it read: {:?}",
            check.details
        );
    }

    #[tokio::test]
    async fn disabled_daemon_short_circuits_before_the_socket_probe() {
        let sock_dir = crate::daemon::private_tempdir();
        let socket = sock_dir.path().join("d.sock");
        // Occupied *and* disabled: config wins, so this must not be a failure.
        std::fs::write(&socket, b"not a socket").unwrap();
        global_with_socket(&socket, false);

        let check = check_daemon().await;

        assert!(check.passed);
        assert_eq!(check.status, Some(CheckStatus::Info));
        assert!(check.message.contains("disabled"));
    }

    #[tokio::test]
    async fn an_unparseable_global_config_is_reported() {
        write_global("[daemon\n");
        let check = check_daemon().await;
        assert!(!check.passed);
        assert!(
            check.message.contains("does not parse"),
            "{}",
            check.message
        );
    }

    #[tokio::test]
    async fn the_daemon_log_tail_is_surfaced() {
        // The log is the only record of why a detached daemon died, so the
        // check has to show it — otherwise the user is told something is
        // wrong but not what. It lives in the daemon folder, beside the socket.
        let sock_dir = crate::daemon::private_tempdir();
        let socket = sock_dir.path().join("d.sock");
        let log = crate::daemon::daemon_log_path(&socket);
        std::fs::write(&log, "error: ORT dylib not found at /nope\n").unwrap();
        global_with_socket(&socket, true);

        let check = check_daemon().await;

        assert!(
            check
                .details
                .iter()
                .any(|d| d.contains("ORT dylib not found")),
            "the daemon log tail must appear in the check details: {:?}",
            check.details
        );
    }
}
