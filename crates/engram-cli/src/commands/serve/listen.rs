//! `serve --listen`: which addresses network mode binds.
//!
//! Network mode starts only when `serve` gets the `--listen` flag. The flag
//! may carry addresses or be bare. A bare flag takes its addresses from the
//! first of these that is set: `ENGRAMDB_SERVER_LISTEN` (comma-separated),
//! then `[server] listen` in the global config file. A bare flag with neither
//! set is an error that names all three places.
//!
//! An entry is one of:
//!
//! - an IP address and a port: `127.0.0.1:7443`, `[::1]:7443`, `0.0.0.0:7443`;
//! - an IP address without a port: `0.0.0.0`, `::1`, `[::1]` (the port is
//!   `[server] default_port`);
//! - a name, with or without a port: `tailscale0`, `tailscale0:7443`,
//!   `localhost:7443`. A name that is a network interface on this machine
//!   binds every address of that interface. Any other name is looked up as a
//!   host name and binds every address it resolves to.
//!
//! Names are resolved **once, at start**. An interface that gets a new
//! address later is not followed; restart the server.
//!
//! Every listed address binds, `0.0.0.0` and `[::]` included. There is no
//! extra flag to allow an unspecified address: the server is the user's own,
//! and the proxy in front of it is the boundary.

use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;
use std::net::{IpAddr, SocketAddr, SocketAddrV6, ToSocketAddrs};

/// The environment variable a bare `--listen` reads first.
pub const LISTEN_ENV: &str = "ENGRAMDB_SERVER_LISTEN";

/// The port for an entry that names no port, when nothing sets one.
pub const DEFAULT_PORT: u16 = 7443;

/// Pick the listen entries: the flag's values, else `fallback` (the
/// environment variable, else the config file, as the settings layer
/// resolves them).
///
/// `flag` is `--listen`'s values, already split on commas; empty for a bare
/// `--listen`.
pub fn choose_entries(flag: Vec<String>, fallback: Vec<String>) -> Result<Vec<String>> {
    if !flag.is_empty() {
        return Ok(flag);
    }
    let fallback: Vec<String> = fallback
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if fallback.is_empty() {
        bail!(
            "`serve --listen` was given no address. Give one with `--listen <addr>`, \
             the {LISTEN_ENV} environment variable (comma-separated), or `listen` \
             under `[server]` in the global config file"
        );
    }
    Ok(fallback)
}

/// One parsed `--listen` entry, before names are resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ListenSpec {
    /// An IP address and a port.
    Addr(SocketAddr),
    /// An IP address with no port: the default port applies.
    Ip(IpAddr),
    /// An interface or host name, resolved at start.
    Name { name: String, port: Option<u16> },
}

/// Parse one entry. Nothing is looked up here.
pub fn parse_entry(entry: &str) -> Result<ListenSpec> {
    let s = entry.trim();
    if s.is_empty() {
        bail!("an empty listen address was given (check for a stray comma)");
    }
    if let Ok(addr) = s.parse::<SocketAddr>() {
        return Ok(ListenSpec::Addr(addr));
    }
    if let Ok(ip) = s.parse::<IpAddr>() {
        return Ok(ListenSpec::Ip(ip));
    }
    if let Some(inner) = s.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
        if let Ok(ip) = inner.parse::<IpAddr>() {
            return Ok(ListenSpec::Ip(ip));
        }
    }
    if s.starts_with('[') {
        bail!("`{s}` is not a valid address. Write an IPv6 address as `[::1]:7443`");
    }
    let (name, port) = match s.rsplit_once(':') {
        Some((name, port)) => {
            let port = port.parse::<u16>().map_err(|_| {
                anyhow::anyhow!(
                    "`{s}` is not a valid address: `{port}` is not a port number (0-65535)"
                )
            })?;
            (name, Some(port))
        }
        None => (s, None),
    };
    if name.is_empty() {
        bail!("`{s}` is not a valid address: the host part is empty");
    }
    if name.contains(':') && !is_alias_name(name) {
        bail!("`{s}` is not a valid address. Write an IPv6 address as `[::1]:7443`");
    }
    if let Some(bad) = name
        .chars()
        .find(|c| c.is_whitespace() || c.is_control() || matches!(c, '/' | '[' | ']'))
    {
        bail!(
            "`{s}` is not a valid address: it contains `{}`",
            bad.escape_default()
        );
    }
    Ok(ListenSpec::Name {
        name: name.to_string(),
        port,
    })
}

/// A Linux interface alias label such as `eth0:1` (one colon, digits after
/// it). `getifaddrs` reports legacy IPv4 aliases under these names.
fn is_alias_name(name: &str) -> bool {
    match name.split_once(':') {
        Some((base, label)) => {
            !base.is_empty()
                && !base.contains(':')
                && !label.is_empty()
                && label.bytes().all(|b| b.is_ascii_digit())
        }
        None => false,
    }
}

/// An address of a network interface. `scope_id` is set for IPv6 link-local
/// addresses, which cannot be bound without it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InterfaceAddr {
    pub ip: IpAddr,
    pub scope_id: u32,
}

/// Every interface on this machine, by name, with its IP addresses. An
/// interface with no IP address is listed with an empty list.
pub type Interfaces = BTreeMap<String, Vec<InterfaceAddr>>;

/// What a listen list resolved to.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Resolved {
    /// The socket addresses to bind, in order, without duplicates.
    pub addrs: Vec<SocketAddr>,
    /// The entries that resolved as host names (not interfaces). A client
    /// that reaches the server by such a name sends it as `Host`, so it
    /// joins the `Host` allowlist.
    pub host_names: Vec<String>,
}

/// Resolve parsed entries to the socket addresses to bind, in order, without
/// duplicates.
///
/// `interfaces` is this machine's interface table ([`system_interfaces`] in
/// production); `lookup_host` resolves a host name (`std`'s resolver in
/// production). Both are parameters so tests need neither.
pub fn resolve(
    specs: &[ListenSpec],
    default_port: u16,
    interfaces: &Interfaces,
    lookup_host: &dyn Fn(&str, u16) -> std::io::Result<Vec<SocketAddr>>,
) -> Result<Resolved> {
    let mut host_names: Vec<String> = Vec::new();
    let mut out: Vec<SocketAddr> = Vec::new();
    let mut push = |addr: SocketAddr| {
        if !out.contains(&addr) {
            out.push(addr);
        }
    };
    for spec in specs {
        match spec {
            ListenSpec::Addr(addr) => push(*addr),
            ListenSpec::Ip(ip) => push(SocketAddr::new(*ip, default_port)),
            ListenSpec::Name { name, port } => {
                // `eth0:1` is either interface `eth0` on port 1 or the alias
                // interface `eth0:1`; the interface table decides.
                let (name, port) = match port {
                    Some(p) if interfaces.contains_key(&format!("{name}:{p}")) => {
                        (format!("{name}:{p}"), default_port)
                    }
                    _ => (name.clone(), port.unwrap_or(default_port)),
                };
                let name = name.as_str();
                if let Some(addrs) = interfaces.get(name) {
                    if addrs.is_empty() {
                        bail!(
                            "network interface `{name}` has no IP address. Is it up? \
                             Names are resolved once, when the server starts"
                        );
                    }
                    for a in addrs {
                        push(interface_socket_addr(*a, port));
                    }
                    continue;
                }
                if name.contains(':') {
                    bail!(
                        "`{name}` is not a network interface on this machine{}",
                        known_interfaces_hint(interfaces)
                    );
                }
                let found = lookup_host(name, port).map_err(|e| {
                    anyhow::anyhow!(
                        "`{name}` is neither a network interface on this machine{} nor a \
                         host name that resolves ({e})",
                        known_interfaces_hint(interfaces)
                    )
                })?;
                if found.is_empty() {
                    bail!("host name `{name}` resolved to no address");
                }
                for addr in found {
                    push(addr);
                }
                if !host_names.iter().any(|h| h == name) {
                    host_names.push(name.to_string());
                }
            }
        }
    }
    Ok(Resolved {
        addrs: out,
        host_names,
    })
}

fn interface_socket_addr(a: InterfaceAddr, port: u16) -> SocketAddr {
    match a.ip {
        IpAddr::V4(ip) => SocketAddr::new(IpAddr::V4(ip), port),
        IpAddr::V6(ip) => SocketAddr::V6(SocketAddrV6::new(ip, port, 0, a.scope_id)),
    }
}

fn known_interfaces_hint(interfaces: &Interfaces) -> String {
    if interfaces.is_empty() {
        if cfg!(unix) {
            String::new()
        } else {
            " (interface names are supported on Unix only)".to_string()
        }
    } else {
        let names: Vec<&str> = interfaces.keys().map(String::as_str).collect();
        format!(" (interfaces: {})", names.join(", "))
    }
}

/// Resolve a host name with the system resolver.
pub fn system_lookup_host(name: &str, port: u16) -> std::io::Result<Vec<SocketAddr>> {
    Ok((name, port).to_socket_addrs()?.collect())
}

/// Parse `entries` and resolve them against this machine.
pub fn resolve_entries(entries: &[String], default_port: u16) -> Result<Resolved> {
    let specs = entries
        .iter()
        .map(|e| parse_entry(e))
        .collect::<Result<Vec<_>>>()?;
    let needs_interfaces = specs.iter().any(|s| matches!(s, ListenSpec::Name { .. }));
    let interfaces = if needs_interfaces {
        system_interfaces().context("cannot list this machine's network interfaces")?
    } else {
        Interfaces::new()
    };
    resolve(&specs, default_port, &interfaces, &system_lookup_host)
}

/// The host names the server accepts in a request's `Host` header: the
/// loopback names, the `extra` names (listen entries that resolved as host
/// names, and configured names), every bound IP, and for an unspecified
/// address (`0.0.0.0`, `[::]`) every address of every interface.
///
/// A reverse proxy that forwards the client's `Host` unchanged needs that
/// name here too.
pub fn allowed_hosts_for(
    bound: &[SocketAddr],
    interfaces: &Interfaces,
    extra: &[String],
) -> Vec<String> {
    let mut hosts: Vec<String> = vec!["localhost".into(), "127.0.0.1".into(), "[::1]".into()];
    for name in extra {
        let name = name.trim().to_ascii_lowercase();
        if !name.is_empty() && !hosts.contains(&name) {
            hosts.push(name);
        }
    }
    let mut add = |ip: IpAddr| {
        let h = match ip {
            IpAddr::V4(v4) => v4.to_string(),
            IpAddr::V6(v6) => format!("[{v6}]"),
        };
        if !hosts.contains(&h) {
            hosts.push(h);
        }
    };
    for addr in bound {
        if addr.ip().is_unspecified() {
            for a in interfaces.values().flatten() {
                add(a.ip);
            }
        } else {
            add(addr.ip());
        }
    }
    hosts
}

/// The one startup line: where the server listens, and that it has no
/// authentication of its own.
pub fn startup_line(bound: &[SocketAddr]) -> String {
    let urls: Vec<String> = bound.iter().map(|a| format!("http://{a}/mcp")).collect();
    format!(
        "EngramDB server listening on {}. It has no authentication of its own: anyone who \
         can reach these addresses can read, change and delete your memories. Put an \
         authenticating proxy in front of it, or bind only addresses that nobody else reaches.",
        urls.join(", ")
    )
}

/// This machine's network interfaces and their IP addresses, from
/// `getifaddrs(3)`.
#[cfg(unix)]
pub fn system_interfaces() -> std::io::Result<Interfaces> {
    use std::ffi::CStr;
    use std::net::{Ipv4Addr, Ipv6Addr};

    let mut map = Interfaces::new();
    let mut out = std::mem::MaybeUninit::<*mut libc::ifaddrs>::uninit();
    // SAFETY: `getifaddrs` writes a list head we own until `freeifaddrs`.
    if unsafe { libc::getifaddrs(out.as_mut_ptr()) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `getifaddrs` returned 0, so it wrote the head (possibly null
    // for an empty list, which the loop below checks).
    let head = unsafe { out.assume_init() };
    let mut cur = head;
    while !cur.is_null() {
        // SAFETY: `cur` is a node of the list `getifaddrs` returned, which
        // stays valid until `freeifaddrs` below.
        let ifa = unsafe { &*cur };
        cur = ifa.ifa_next;
        if ifa.ifa_name.is_null() {
            continue;
        }
        // SAFETY: `ifa_name` is a NUL-terminated string owned by the list.
        let name = unsafe { CStr::from_ptr(ifa.ifa_name) }
            .to_string_lossy()
            .into_owned();
        let entry = map.entry(name).or_default();
        if ifa.ifa_addr.is_null() {
            continue;
        }
        // SAFETY: `ifa_addr` is non-null and points to a sockaddr whose
        // `sa_family` says which concrete type it is.
        let family = i32::from(unsafe { (*ifa.ifa_addr).sa_family });
        let addr = if family == libc::AF_INET {
            // SAFETY: the family is AF_INET, so this is a `sockaddr_in`.
            let sin = unsafe { &*(ifa.ifa_addr as *const libc::sockaddr_in) };
            InterfaceAddr {
                ip: IpAddr::V4(Ipv4Addr::from(u32::from_be(sin.sin_addr.s_addr))),
                scope_id: 0,
            }
        } else if family == libc::AF_INET6 {
            // SAFETY: the family is AF_INET6, so this is a `sockaddr_in6`.
            let sin6 = unsafe { &*(ifa.ifa_addr as *const libc::sockaddr_in6) };
            let mut octets = sin6.sin6_addr.s6_addr;
            let link_local = octets[0] == 0xfe && (octets[1] & 0xc0) == 0x80;
            let mut scope_id = sin6.sin6_scope_id;
            if link_local {
                // BSD-derived kernels (macOS included) embed the scope in
                // bytes 2-3 of a link-local address (`fe80:4::1`) and may
                // leave `sin6_scope_id` at 0. Move it out, so the address
                // binds and prints as it really is.
                let embedded = u16::from_be_bytes([octets[2], octets[3]]);
                if embedded != 0 && cfg!(not(target_os = "linux")) {
                    if scope_id == 0 {
                        scope_id = u32::from(embedded);
                    }
                    octets[2] = 0;
                    octets[3] = 0;
                }
                if scope_id == 0 {
                    // SAFETY: `ifa_name` is a NUL-terminated string owned by
                    // the list.
                    scope_id = unsafe { libc::if_nametoindex(ifa.ifa_name) };
                }
            }
            InterfaceAddr {
                ip: IpAddr::V6(Ipv6Addr::from(octets)),
                scope_id: if link_local { scope_id } else { 0 },
            }
        } else {
            continue;
        };
        if !entry.contains(&addr) {
            entry.push(addr);
        }
    }
    if !head.is_null() {
        // SAFETY: `head` came from a successful `getifaddrs` and is freed
        // once.
        unsafe { libc::freeifaddrs(head) };
    }
    Ok(map)
}

/// Interface names are supported on Unix only. Elsewhere a name is looked up
/// as a host name.
#[cfg(not(unix))]
pub fn system_interfaces() -> std::io::Result<Interfaces> {
    Ok(Interfaces::new())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Ipv4Addr, Ipv6Addr};

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    fn no_lookup(name: &str, _: u16) -> std::io::Result<Vec<SocketAddr>> {
        Err(std::io::Error::other(format!("no such host {name}")))
    }

    fn table() -> Interfaces {
        let mut t = Interfaces::new();
        t.insert(
            "tailscale0".into(),
            vec![
                InterfaceAddr {
                    ip: IpAddr::V4(Ipv4Addr::new(100, 101, 2, 3)),
                    scope_id: 0,
                },
                InterfaceAddr {
                    ip: IpAddr::V6("fd7a:115c::1".parse().unwrap()),
                    scope_id: 0,
                },
            ],
        );
        t.insert(
            "eth0".into(),
            vec![InterfaceAddr {
                ip: IpAddr::V6("fe80::1".parse().unwrap()),
                scope_id: 2,
            }],
        );
        t.insert("down0".into(), vec![]);
        t
    }

    fn resolve_strs(entries: &[&str]) -> Result<Vec<String>> {
        let specs = entries
            .iter()
            .map(|e| parse_entry(e))
            .collect::<Result<Vec<_>>>()?;
        Ok(resolve(&specs, DEFAULT_PORT, &table(), &no_lookup)?
            .addrs
            .iter()
            .map(ToString::to_string)
            .collect())
    }

    #[test]
    fn the_flag_wins_over_the_fallback() {
        let got = choose_entries(s(&["127.0.0.1:1"]), s(&["127.0.0.1:2"])).unwrap();
        assert_eq!(got, s(&["127.0.0.1:1"]));
    }

    #[test]
    fn a_bare_flag_takes_the_fallback_trimmed() {
        let got = choose_entries(vec![], s(&[" 127.0.0.1:2 ", "", "tailscale0"])).unwrap();
        assert_eq!(got, s(&["127.0.0.1:2", "tailscale0"]));
    }

    #[test]
    fn a_bare_flag_with_nothing_set_names_every_place() {
        let err = choose_entries(vec![], s(&["  "])).unwrap_err().to_string();
        assert!(err.contains("--listen <addr>"), "{err}");
        assert!(err.contains(LISTEN_ENV), "{err}");
        assert!(err.contains("[server]"), "{err}");
    }

    #[test]
    fn parses_every_address_form() {
        assert_eq!(
            parse_entry("127.0.0.1:7443").unwrap(),
            ListenSpec::Addr("127.0.0.1:7443".parse().unwrap())
        );
        assert_eq!(
            parse_entry("[::]:7443").unwrap(),
            ListenSpec::Addr("[::]:7443".parse().unwrap())
        );
        assert_eq!(
            parse_entry("0.0.0.0").unwrap(),
            ListenSpec::Ip(IpAddr::V4(Ipv4Addr::UNSPECIFIED))
        );
        assert_eq!(
            parse_entry("::1").unwrap(),
            ListenSpec::Ip(IpAddr::V6(Ipv6Addr::LOCALHOST))
        );
        assert_eq!(
            parse_entry("[::1]").unwrap(),
            ListenSpec::Ip(IpAddr::V6(Ipv6Addr::LOCALHOST))
        );
        assert_eq!(
            parse_entry(" tailscale0:7443 ").unwrap(),
            ListenSpec::Name {
                name: "tailscale0".into(),
                port: Some(7443)
            }
        );
        assert_eq!(
            parse_entry("tailscale0").unwrap(),
            ListenSpec::Name {
                name: "tailscale0".into(),
                port: None
            }
        );
    }

    #[test]
    fn rejects_malformed_entries() {
        for bad in [
            "",
            "   ",
            "127.0.0.1:99999",
            "host:port",
            ":7443",
            "[::1",
            "[nope]:1",
            "fe80::1::2:7443x",
            "eth 0",
            "a/b",
        ] {
            assert!(parse_entry(bad).is_err(), "{bad:?} must be refused");
        }
    }

    #[test]
    fn ips_bind_directly_and_take_the_default_port() {
        let got = resolve_strs(&["0.0.0.0", "[::]:9", "127.0.0.1:1"]).unwrap();
        assert_eq!(got, s(&["0.0.0.0:7443", "[::]:9", "127.0.0.1:1"]));
    }

    #[test]
    fn an_interface_binds_every_address_it_has() {
        let got = resolve_strs(&["tailscale0:8000"]).unwrap();
        assert_eq!(got, s(&["100.101.2.3:8000", "[fd7a:115c::1]:8000"]));
    }

    #[test]
    fn a_link_local_address_keeps_its_scope() {
        let specs = [parse_entry("eth0").unwrap()];
        let got = resolve(&specs, 7, &table(), &no_lookup).unwrap().addrs;
        match got[0] {
            SocketAddr::V6(v6) => assert_eq!(v6.scope_id(), 2),
            other => panic!("expected v6, got {other}"),
        }
    }

    #[test]
    fn duplicates_bind_once() {
        let got = resolve_strs(&["tailscale0", "100.101.2.3:7443", "100.101.2.3"]).unwrap();
        assert_eq!(got, s(&["100.101.2.3:7443", "[fd7a:115c::1]:7443"]));
    }

    #[test]
    fn a_linux_alias_interface_is_not_split_as_a_port() {
        let mut t = table();
        t.insert(
            "eth0:1".into(),
            vec![InterfaceAddr {
                ip: IpAddr::V4(Ipv4Addr::new(10, 0, 0, 9)),
                scope_id: 0,
            }],
        );
        for (entry, want) in [
            ("eth0:1", "10.0.0.9:7443"),
            ("eth0:1:8000", "10.0.0.9:8000"),
        ] {
            let specs = [parse_entry(entry).unwrap()];
            let got = resolve(&specs, DEFAULT_PORT, &t, &no_lookup).unwrap().addrs;
            assert_eq!(got, vec![want.parse::<SocketAddr>().unwrap()], "{entry}");
        }
        // Without such an alias, `eth0:1` is interface `eth0` on port 1, and
        // `eth9:1:8000` names no interface.
        let got = resolve_strs(&["eth0:1"]).unwrap();
        assert_eq!(got, s(&["[fe80::1%2]:1"]));
        assert!(resolve_strs(&["eth9:1:8000"]).is_err());
    }

    #[test]
    fn an_interface_with_no_address_is_an_error() {
        let err = resolve_strs(&["down0"]).unwrap_err().to_string();
        assert!(
            err.contains("down0") && err.contains("no IP address"),
            "{err}"
        );
    }

    #[test]
    fn a_name_that_is_not_an_interface_is_looked_up_as_a_host() {
        let specs = [parse_entry("localhost:5").unwrap()];
        let lookup = |name: &str, port: u16| -> std::io::Result<Vec<SocketAddr>> {
            assert_eq!(name, "localhost");
            Ok(vec![SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port)])
        };
        let got = resolve(&specs, 7, &table(), &lookup).unwrap();
        assert_eq!(
            got.addrs,
            vec!["127.0.0.1:5".parse::<SocketAddr>().unwrap()]
        );
        assert_eq!(got.host_names, s(&["localhost"]));
    }

    #[test]
    fn an_unknown_name_lists_the_interfaces() {
        let err = resolve_strs(&["tailscale1"]).unwrap_err().to_string();
        assert!(err.contains("`tailscale1`"), "{err}");
        assert!(err.contains("down0, eth0, tailscale0"), "{err}");
    }

    #[test]
    fn allowed_hosts_cover_bound_ips_and_every_interface_for_unspecified() {
        let bound: Vec<SocketAddr> = vec!["100.101.2.3:1".parse().unwrap()];
        let hosts = allowed_hosts_for(&bound, &table(), &s(&["Memory.Example.com"]));
        assert_eq!(
            hosts,
            s(&[
                "localhost",
                "127.0.0.1",
                "[::1]",
                "memory.example.com",
                "100.101.2.3"
            ])
        );

        let bound: Vec<SocketAddr> = vec!["0.0.0.0:1".parse().unwrap()];
        let hosts = allowed_hosts_for(&bound, &table(), &[]);
        assert!(hosts.contains(&"[fe80::1]".to_string()), "{hosts:?}");
        assert!(hosts.contains(&"[fd7a:115c::1]".to_string()), "{hosts:?}");
        assert!(hosts.contains(&"100.101.2.3".to_string()), "{hosts:?}");
    }

    #[test]
    fn the_startup_line_names_every_address_and_the_missing_auth() {
        let line = startup_line(&[
            "127.0.0.1:7443".parse().unwrap(),
            "[::1]:7443".parse().unwrap(),
        ]);
        assert!(
            line.contains("http://127.0.0.1:7443/mcp, http://[::1]:7443/mcp"),
            "{line}"
        );
        assert!(line.contains("no authentication"), "{line}");
        assert!(!line.contains('\n'), "one line: {line}");
    }

    #[cfg(unix)]
    #[test]
    fn this_machine_has_a_loopback_interface() {
        let ifs = system_interfaces().unwrap();
        assert!(
            ifs.values()
                .flatten()
                .any(|a| a.ip == IpAddr::V4(Ipv4Addr::LOCALHOST)),
            "{ifs:?}"
        );
    }
}
