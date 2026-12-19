//! `engramdb health`: ask a network server's `/readyz` whether it is ready.
//!
//! The Docker image's `HEALTHCHECK` runs this command. The image has no
//! shell and no HTTP client, so the check is one plain HTTP/1.0 request over
//! a TCP socket, with the standard library only. It reads no config, no
//! registry and no store, so a check every few seconds costs nothing but
//! the process start.

use crate::app::HealthArgs;
use crate::output::{outln, OutputFormatter};
use anyhow::{bail, Context, Result};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

/// The port when neither `--port` nor `ENGRAMDB_HEALTH_PORT` names one: the
/// server's default port (`[server] default_port`).
const DEFAULT_PORT: u16 = 7443;

/// The most bytes read from the answer: the status line is all we need.
const MAX_ANSWER_BYTES: usize = 1024;

/// Run `engramdb health`. Ok when `/readyz` answers 200; an error (exit 1)
/// otherwise, naming what failed.
pub fn run_health(args: &HealthArgs, formatter: &OutputFormatter) -> Result<()> {
    let port = match args.port {
        Some(port) => port,
        None => port_from_env(std::env::var("ENGRAMDB_HEALTH_PORT").ok().as_deref())?,
    };
    let timeout = Duration::from_secs(args.timeout_secs.max(1));
    // `[::1]` and `::1` both name the IPv6 loopback.
    let host = args.host.trim_start_matches('[').trim_end_matches(']');
    let status = readyz_status(host, port, timeout)?;
    if status != 200 {
        bail!(
            "not ready: {} answered {status} on /readyz",
            display_addr(host, port)
        );
    }
    outln!(formatter, "ready");
    Ok(())
}

/// The port `ENGRAMDB_HEALTH_PORT` names, or the default when it is unset or
/// empty. A value that is not a port is an error, not the default: a check
/// that asks the wrong port reports a healthy server as down, or the reverse.
fn port_from_env(value: Option<&str>) -> Result<u16> {
    match value.map(str::trim) {
        None | Some("") => Ok(DEFAULT_PORT),
        Some(v) => v
            .parse()
            .with_context(|| format!("ENGRAMDB_HEALTH_PORT is not a port: {v:?}")),
    }
}

/// `host:port`, with an IPv6 address in brackets (`[::1]:7443`).
fn display_addr(host: &str, port: u16) -> String {
    if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// Send `GET /readyz` to `host:port` and return the answer's status code.
fn readyz_status(host: &str, port: u16, timeout: Duration) -> Result<u16> {
    let addr_text = display_addr(host, port);
    let addrs: Vec<_> = (host, port)
        .to_socket_addrs()
        .with_context(|| format!("cannot resolve {host}"))?
        .collect();
    let mut last_err = None;
    let mut stream = None;
    for addr in &addrs {
        match TcpStream::connect_timeout(addr, timeout) {
            Ok(s) => {
                stream = Some(s);
                break;
            }
            Err(e) => last_err = Some(e),
        }
    }
    let Some(mut stream) = stream else {
        return Err(match last_err {
            Some(e) => anyhow::Error::new(e).context(format!("cannot connect to {addr_text}")),
            None => anyhow::anyhow!("{host} resolves to no address"),
        });
    };
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    // The server checks `Host` like rmcp does on `/mcp`; `localhost` is
    // always accepted.
    stream
        .write_all(b"GET /readyz HTTP/1.0\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .with_context(|| format!("cannot send the request to {addr_text}"))?;

    let mut answer = Vec::with_capacity(256);
    let mut buf = [0u8; 256];
    while answer.len() < MAX_ANSWER_BYTES && !answer.contains(&b'\n') {
        let n = stream
            .read(&mut buf)
            .with_context(|| format!("no answer from {addr_text}"))?;
        if n == 0 {
            break;
        }
        answer.extend_from_slice(&buf[..n]);
    }
    parse_status(&answer)
        .with_context(|| format!("{addr_text} did not answer with an HTTP status line"))
}

/// The status code of an HTTP/1.x status line (`HTTP/1.1 200 OK`).
fn parse_status(answer: &[u8]) -> Option<u16> {
    let line = answer.split(|&b| b == b'\n').next()?;
    let line = std::str::from_utf8(line).ok()?.trim_end();
    let mut parts = line.split(' ');
    if !parts.next()?.starts_with("HTTP/1.") {
        return None;
    }
    let code = parts.next()?;
    if code.len() != 3 {
        return None;
    }
    code.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    /// A one-shot server that answers the first connection with `answer`
    /// and returns the request it read.
    fn serve_once(answer: &'static [u8]) -> (u16, std::thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let mut req = Vec::new();
            let mut buf = [0u8; 256];
            while !req.ends_with(b"\r\n\r\n") {
                let n = conn.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                req.extend_from_slice(&buf[..n]);
            }
            conn.write_all(answer).unwrap();
            String::from_utf8(req).unwrap()
        });
        (port, handle)
    }

    #[test]
    fn health_reads_the_status_of_readyz() {
        let (port, server) = serve_once(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\nok");
        let status = readyz_status("127.0.0.1", port, Duration::from_secs(5)).unwrap();
        assert_eq!(status, 200);
        let request = server.join().unwrap();
        assert!(request.starts_with("GET /readyz HTTP/1.0\r\n"), "{request}");
        assert!(request.contains("\r\nHost: localhost\r\n"), "{request}");
    }

    #[test]
    fn health_reports_a_server_that_is_not_ready() {
        let (port, server) = serve_once(b"HTTP/1.1 503 Service Unavailable\r\n\r\n");
        let status = readyz_status("127.0.0.1", port, Duration::from_secs(5)).unwrap();
        assert_eq!(status, 503);
        server.join().unwrap();
    }

    #[test]
    fn health_refuses_an_answer_that_is_not_http() {
        let (port, server) = serve_once(b"SSH-2.0-OpenSSH_9.9\r\n");
        let err = readyz_status("127.0.0.1", port, Duration::from_secs(5)).unwrap_err();
        assert!(err.to_string().contains("did not answer"), "{err:#}");
        server.join().unwrap();
    }

    #[test]
    fn health_fails_when_nothing_listens() {
        // Bind, then drop: the port is free and nothing listens on it.
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let err = readyz_status("127.0.0.1", port, Duration::from_secs(5)).unwrap_err();
        assert!(err.to_string().contains("cannot connect"), "{err:#}");
    }

    #[test]
    fn health_port_comes_from_the_env_or_the_default() {
        assert_eq!(port_from_env(None).unwrap(), DEFAULT_PORT);
        assert_eq!(port_from_env(Some("")).unwrap(), DEFAULT_PORT);
        assert_eq!(port_from_env(Some(" 8443 ")).unwrap(), 8443);
        assert!(port_from_env(Some("http")).is_err());
        assert!(port_from_env(Some("70000")).is_err());
    }

    #[test]
    fn health_brackets_ipv6_addresses_in_messages() {
        assert_eq!(display_addr("127.0.0.1", 7443), "127.0.0.1:7443");
        assert_eq!(display_addr("localhost", 7443), "localhost:7443");
        assert_eq!(display_addr("::1", 7443), "[::1]:7443");
    }

    #[test]
    fn health_parses_only_http_status_lines() {
        assert_eq!(parse_status(b"HTTP/1.1 200 OK\r\n"), Some(200));
        assert_eq!(parse_status(b"HTTP/1.0 503 Service Unavailable"), Some(503));
        assert_eq!(parse_status(b"HTTP/2 200\r\n"), None);
        assert_eq!(parse_status(b"HTTP/1.1 20 OK\r\n"), None);
        assert_eq!(parse_status(b""), None);
    }
}
