//! The dashboard's request guard and response headers.
//!
//! Four checks, all in [`guard`], in this order:
//!
//! 1. **Host**, on every request. A DNS-rebinding page gets the browser to
//!    send requests to 127.0.0.1 under the *attacker's* host name, which
//!    makes them same-origin to that page. Accepting only loopback names (or
//!    the explicit `--bind` address) with the right port refuses every such
//!    request. An IP-literal host cannot be rebound, so a `--bind 0.0.0.0`
//!    dashboard accepts any IP literal and still no name.
//! 2. **Token, on `/api` only**, as `Authorization: Bearer`. A random
//!    32-byte token per run reaches the page in the URL *fragment*
//!    (`/#token=…`), which a browser never sends to a server, never puts in a
//!    `Referer`, and which the page strips with `history.replaceState` after
//!    moving it to `sessionStorage`. **No cookie**: cookies are not isolated
//!    by port, so every other server on 127.0.0.1 would receive one (and
//!    could plant a shadowing one), and `SameSite` does not help — all of
//!    127.0.0.1 is one site. A query-string token is not accepted either; it
//!    would land in history and logs. The static files (`index.html`, CSS,
//!    JS) are served without the token: they are the same for every user and
//!    hold no secret, and the page needs them before it can read the
//!    fragment. Every byte of store data is behind `/api`.
//! 3. **Origin + CSRF** on anything but GET/HEAD: the `Origin` must be this
//!    server's own and `X-EngramDB-CSRF` must carry the per-run value from
//!    `/api/session`. A bearer header is never attached by a browser on its
//!    own, so this is the second lock, kept for the phase-4 write endpoint.
//!
//! **Behind a reverse proxy** (`--public-origin https://dash.example.com`,
//! [`PublicOrigin`]), the dashboard also answers to that origin: the Host
//! check accepts its host with its port (or, when the origin names none, the
//! scheme's default port, or no port at all), and the Origin check accepts
//! exactly that origin. The name was chosen by the user, so a rebinding page
//! cannot use it. The token is unchanged; the sign-in URL then starts with
//! the public origin.
//!
//! [`headers`] then stamps every response: a strict CSP (`'self'` only, no
//! inline script or style, so an injected `<script>` in memory text would
//! not run even if a renderer slipped), `X-Frame-Options: DENY` and
//! `frame-ancestors 'none'` (no clickjacking), `Referrer-Policy: no-referrer`,
//! `nosniff`, and `no-store` on everything but the ETag'd static files.
//!
//! Another local user can connect to the port but cannot read the token: it
//! is printed to our terminal only, and the browser is opened through a
//! 0600 file (see [`crate::open_browser`]), never with the token in argv.

use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use crate::{ApiError, AppState};

/// The CSRF request header for non-GET calls.
pub const CSRF_HEADER: &str = "x-engramdb-csrf";

pub const CSP: &str = "default-src 'self'; script-src 'self'; style-src 'self'; \
     img-src 'self'; font-src 'self'; connect-src 'self'; object-src 'none'; \
     base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

/// The origin a reverse proxy serves the dashboard at
/// (`--public-origin`, `[dashboard].public_origin`,
/// `ENGRAMDB_DASHBOARD_PUBLIC_ORIGIN`): `http` or `https`, a host, an
/// optional port, and no path, query, fragment or user info. The assets are
/// served from `/`, so a path prefix would break them; a trailing `/` alone
/// is accepted and dropped.
///
/// Stored in the form a browser sends in `Origin`: scheme and host in lower
/// case, and the port left out when it is the scheme's default.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicOrigin {
    https: bool,
    /// Lower case; an IPv6 literal keeps its brackets.
    host: String,
    /// `None` when it is the scheme's default port.
    port: Option<u16>,
}

impl PublicOrigin {
    /// Parse a configured origin. The error names what is wrong, for the CLI
    /// and the config loader to show.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let text = raw.trim();
        let lower = text.to_ascii_lowercase();
        let (https, rest) = if let Some(r) = lower.strip_prefix("https://") {
            (true, r)
        } else if let Some(r) = lower.strip_prefix("http://") {
            (false, r)
        } else {
            return Err(format!(
                "public origin `{text}` must start with `https://` or `http://`"
            ));
        };
        let authority = rest.strip_suffix('/').unwrap_or(rest);
        if authority.contains(['/', '?', '#']) {
            return Err(format!(
                "public origin `{text}` must have no path, query or fragment \
                 (the dashboard is served from `/`; give it its own host name)"
            ));
        }
        if authority.contains('@') {
            return Err(format!("public origin `{text}` must have no user info"));
        }
        let (name, port) = split_host(authority)
            .ok_or_else(|| format!("public origin `{text}` has no valid host and port"))?;
        let host = canonical_host(name, authority.starts_with('['))
            .map_err(|why| format!("public origin `{text}` {why}"))?;
        if port == Some(0) {
            return Err(format!("public origin `{text}` has port 0"));
        }
        let default = if https { 443 } else { 80 };
        Ok(Self {
            https,
            host,
            port: port.filter(|p| *p != default),
        })
    }

    fn default_port(&self) -> u16 {
        if self.https {
            443
        } else {
            80
        }
    }

    /// The port the proxy listens on: the explicit one, or the default.
    fn effective_port(&self) -> u16 {
        self.port.unwrap_or_else(|| self.default_port())
    }

    /// Whether a `Host` header names this origin. Without a port in the
    /// header the scheme's default port is meant (RFC 9110 §7.2).
    fn matches_host(&self, name: &str, port: Option<u16>, bracketed: bool) -> bool {
        // A browser sends the host in the same canonical form `parse`
        // stores; anything it cannot canonicalize names some other host.
        let name_ok = canonical_host(name, bracketed).is_ok_and(|h| h == self.host);
        name_ok && port.unwrap_or_else(|| self.default_port()) == self.effective_port()
    }
}

/// The host as a browser serializes it in `Host` and `Origin`: an IPv6
/// literal in brackets and its shortest form, an IPv4 literal in dotted
/// decimal, a name in lower case. `Err` says what is wrong.
///
/// Refused: a loopback name or address (the local checks already accept it,
/// and a public origin there would make local reviews need its scheme),
/// non-canonical IPv4 forms (`127.1`, `0x7f.0.0.1`: a browser rewrites them,
/// so they would never match), non-ASCII names (a browser sends the punycode
/// form), and names with an empty, overlong or hyphen-edged label.
fn canonical_host(name: &str, bracketed: bool) -> Result<String, String> {
    if bracketed {
        let ip: std::net::Ipv6Addr = name
            .parse()
            .map_err(|_| "has no valid IPv6 address in its brackets".to_string())?;
        if ip.is_loopback() || ip.is_unspecified() {
            return Err("names a loopback address; the dashboard already answers to it".into());
        }
        return Ok(format!("[{ip}]"));
    }
    if !name.is_ascii() {
        return Err("has a non-ASCII host name; use its punycode (`xn--…`) form".into());
    }
    let lower = name.to_ascii_lowercase();
    let last = lower.rsplit('.').next().unwrap_or("");
    if !last.is_empty() && last.chars().all(|c| c.is_ascii_digit() || c == 'x') {
        // Looks like an IPv4 literal: only the dotted-decimal form matches.
        let ip: std::net::Ipv4Addr = lower
            .parse()
            .map_err(|_| "has an IPv4 address that is not in dotted-decimal form".to_string())?;
        if ip.is_loopback() || ip.is_unspecified() {
            return Err("names a loopback address; the dashboard already answers to it".into());
        }
        return Ok(ip.to_string());
    }
    let labels_ok = !lower.is_empty()
        && lower.split('.').all(|l| {
            !l.is_empty()
                && l.len() <= 63
                && !l.starts_with('-')
                && !l.ends_with('-')
                && l.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
        });
    if !labels_ok {
        return Err("has no valid host name".into());
    }
    if lower == "localhost" || lower.ends_with(".localhost") {
        return Err("names localhost; the dashboard already answers to it".into());
    }
    Ok(lower)
}

impl std::fmt::Display for PublicOrigin {
    /// The serialized origin, exactly as a browser sends it in `Origin`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let scheme = if self.https { "https" } else { "http" };
        match self.port {
            Some(p) => write!(f, "{scheme}://{}:{p}", self.host),
            None => write!(f, "{scheme}://{}", self.host),
        }
    }
}

impl std::str::FromStr for PublicOrigin {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        Self::parse(s)
    }
}

/// Per-run secrets and the address they are valid for.
#[derive(Clone)]
pub struct Security {
    token: String,
    csrf: String,
    addr: SocketAddr,
    public_origin: Option<PublicOrigin>,
}

impl std::fmt::Debug for Security {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print the secrets, not even into a debug log.
        f.debug_struct("Security")
            .field("addr", &self.addr)
            .field("public_origin", &self.public_origin)
            .finish_non_exhaustive()
    }
}

fn random_hex(bytes: usize) -> anyhow::Result<String> {
    let mut buf = vec![0u8; bytes];
    getrandom::fill(&mut buf).map_err(|e| anyhow::anyhow!("no OS randomness: {e}"))?;
    Ok(engramdb::types::hex::lower_hex(&buf))
}

impl Security {
    pub fn new(addr: SocketAddr) -> anyhow::Result<Self> {
        Ok(Self::with_secrets(addr, random_hex(32)?, random_hex(16)?))
    }

    /// Fixed secrets, for tests.
    pub fn with_secrets(addr: SocketAddr, token: String, csrf: String) -> Self {
        Self {
            token,
            csrf,
            addr,
            public_origin: None,
        }
    }

    /// Also answer to `origin`, the address a reverse proxy serves the
    /// dashboard at (see the module docs).
    pub fn with_public_origin(mut self, origin: Option<PublicOrigin>) -> Self {
        self.public_origin = origin;
        self
    }

    pub fn public_origin(&self) -> Option<&PublicOrigin> {
        self.public_origin.as_ref()
    }

    pub fn csrf(&self) -> &str {
        &self.csrf
    }

    /// The host part a browser on this machine should use.
    fn url_host(&self) -> String {
        match self.addr.ip() {
            IpAddr::V4(ip) if ip.is_unspecified() || ip.is_loopback() => "127.0.0.1".into(),
            // `::` may be a v6-only socket, where 127.0.0.1 would not connect.
            IpAddr::V6(ip) if ip.is_unspecified() => "[::1]".into(),
            IpAddr::V6(ip) => format!("[{ip}]"),
            IpAddr::V4(ip) => ip.to_string(),
        }
    }

    /// `http://HOST:PORT/#token=…`, the URL that is printed and opened, or
    /// `<public origin>/#token=…` when one is set. The token rides the
    /// fragment, which never reaches a server or a `Referer`.
    pub fn launch_url(&self) -> String {
        if let Some(origin) = &self.public_origin {
            return format!("{origin}/#token={}", self.token);
        }
        self.local_url()
    }

    /// `http://HOST:PORT/#token=…` even when a public origin is set: what a
    /// browser on this machine opens, which works without the proxy.
    pub fn local_url(&self) -> String {
        format!(
            "http://{}:{}/#token={}",
            self.url_host(),
            self.addr.port(),
            self.token
        )
    }

    /// Whether a `Host` header value names this server (see the module docs).
    pub fn host_allowed(&self, host: &str) -> bool {
        let (name, port) = match split_host(host) {
            Some(v) => v,
            None => return false,
        };
        if self.names_public_origin(host) {
            return true;
        }
        let port_ok = match port {
            Some(p) => p == self.addr.port(),
            None => self.addr.port() == 80,
        };
        if !port_ok {
            return false;
        }
        if name.eq_ignore_ascii_case("localhost") {
            return true;
        }
        let Ok(ip) = name.parse::<IpAddr>() else {
            return false;
        };
        let bound = self.addr.ip();
        ip.is_loopback() || ip == bound || bound.is_unspecified()
    }

    /// Whether a `Host` header value names the public origin's host.
    fn names_public_origin(&self, host: &str) -> bool {
        let Some(origin) = &self.public_origin else {
            return false;
        };
        split_host(host)
            .is_some_and(|(name, port)| origin.matches_host(name, port, host.starts_with('[')))
    }

    /// Whether an `Origin` header value is this server's own for a request
    /// that named `host`: the public origin exactly, or, when the request did
    /// not name the public host, `http://<Host>` as in local use.
    fn origin_allowed(&self, origin: &str, host: &str) -> bool {
        if let Some(public) = &self.public_origin {
            if origin == public.to_string() {
                return true;
            }
            if self.names_public_origin(host) {
                return false;
            }
        }
        origin == format!("http://{host}")
    }

    fn token_matches(&self, candidate: &str) -> bool {
        constant_time_eq(candidate.as_bytes(), self.token.as_bytes())
    }
}

/// `name[:port]` or `[v6][:port]`. `None` for anything malformed.
fn split_host(host: &str) -> Option<(&str, Option<u16>)> {
    if let Some(rest) = host.strip_prefix('[') {
        let (ip, after) = rest.split_once(']')?;
        let port = match after {
            "" => None,
            p => Some(p.strip_prefix(':')?.parse().ok()?),
        };
        return Some((ip, port));
    }
    match host.rsplit_once(':') {
        // A bare IPv6 address without brackets is not a valid Host.
        Some((name, _)) if name.contains(':') => None,
        Some((name, port)) => Some((name, Some(port.parse().ok()?))),
        None => Some((host, None)),
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn is_api(path: &str) -> bool {
    path == "/api" || path.starts_with("/api/")
}

fn refuse(path: &str, status: StatusCode, code: &'static str, message: &str) -> Response {
    if is_api(path) {
        ApiError::new(status, code, message).into_response()
    } else {
        let mut r = (status, format!("{message}\n")).into_response();
        r.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/plain; charset=utf-8"),
        );
        r
    }
}

/// The request guard: Host, then the token on `/api`, then Origin + CSRF for
/// unsafe methods.
pub async fn guard(State(state): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    let sec = &state.security;
    let path = req.uri().path().to_string();

    let host = req
        .headers()
        .get(header::HOST)
        .and_then(|h| h.to_str().ok())
        .map(str::to_string);
    let Some(host) = host.filter(|h| sec.host_allowed(h)) else {
        return refuse(
            &path,
            StatusCode::FORBIDDEN,
            "host_not_allowed",
            "This dashboard only answers to localhost and its public origin. Run \
             `engramdb dashboard` again, or run it with `--no-open` and open the sign-in URL \
             it prints.",
        );
    };

    // Authentication: the API only, by bearer header only.
    if is_api(&path) {
        let authorized = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .is_some_and(|t| sec.token_matches(t));
        if !authorized {
            return refuse(
                &path,
                StatusCode::UNAUTHORIZED,
                "unauthorized",
                "Missing or wrong dashboard token (each run has a new one). Run \
                 `engramdb dashboard` again, or run it with `--no-open` and open the sign-in \
                 URL it prints.",
            );
        }
    }

    if !matches!(*req.method(), Method::GET | Method::HEAD) {
        let origin_ok = req
            .headers()
            .get(header::ORIGIN)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|o| sec.origin_allowed(o, &host));
        let csrf_ok = req
            .headers()
            .get(CSRF_HEADER)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| constant_time_eq(v.as_bytes(), sec.csrf.as_bytes()));
        if !origin_ok || !csrf_ok {
            return refuse(
                &path,
                StatusCode::FORBIDDEN,
                "csrf",
                "A request that is not a GET needs this dashboard's own Origin and CSRF header.",
            );
        }
    }

    next.run(req).await
}

/// Stamp the security headers on every response, the guard's refusals
/// included.
pub async fn headers(req: Request, next: Next) -> Response {
    let mut res = next.run(req).await;
    let h = res.headers_mut();
    let set = |h: &mut HeaderMap, k: header::HeaderName, v: &'static str| {
        h.insert(k, HeaderValue::from_static(v));
    };
    set(h, header::CONTENT_SECURITY_POLICY, CSP);
    set(h, header::X_FRAME_OPTIONS, "DENY");
    set(h, header::REFERRER_POLICY, "no-referrer");
    set(h, header::X_CONTENT_TYPE_OPTIONS, "nosniff");
    set(
        h,
        header::HeaderName::from_static("cross-origin-opener-policy"),
        "same-origin",
    );
    set(
        h,
        header::HeaderName::from_static("cross-origin-resource-policy"),
        "same-origin",
    );
    if !h.contains_key(header::CACHE_CONTROL) {
        set(h, header::CACHE_CONTROL, "no-store");
    }
    res
}

/// Wrap `app` in the guard and then the header stamp (outermost), so even a
/// refusal carries the headers.
pub fn layer(
    app: axum::Router<Arc<AppState>>,
    state: Arc<AppState>,
) -> axum::Router<Arc<AppState>> {
    app.layer(axum::middleware::from_fn_with_state(state, guard))
        .layer(axum::middleware::from_fn(headers))
}

#[cfg(test)]
mod unit {
    use super::*;

    fn sec(addr: &str) -> Security {
        Security::with_secrets(addr.parse().unwrap(), "t".into(), "c".into())
    }

    #[test]
    fn host_allows_loopback_names_on_the_right_port_only() {
        let s = sec("127.0.0.1:7341");
        for ok in [
            "127.0.0.1:7341",
            "localhost:7341",
            "LOCALHOST:7341",
            "[::1]:7341",
            "127.0.0.2:7341",
        ] {
            assert!(s.host_allowed(ok), "{ok}");
        }
        for bad in [
            "127.0.0.1:7342",
            "localhost",
            "evil.example:7341",
            "localhost.evil.example:7341",
            "192.168.1.5:7341",
            "::1:7341",
            "[::1]",
            "127.0.0.1:abc",
            "",
        ] {
            assert!(!s.host_allowed(bad), "{bad}");
        }
    }

    #[test]
    fn host_allows_the_explicit_bind_address() {
        let s = sec("192.168.1.5:9000");
        assert!(s.host_allowed("192.168.1.5:9000"));
        assert!(s.host_allowed("localhost:9000"));
        assert!(!s.host_allowed("192.168.1.6:9000"));
        assert!(!s.host_allowed("myhost.lan:9000"), "names can be rebound");
        let any = sec("0.0.0.0:9000");
        assert!(any.host_allowed("10.0.0.7:9000"));
        assert!(!any.host_allowed("myhost.lan:9000"));
    }

    #[test]
    fn launch_url_uses_a_loopback_host_for_unspecified_binds() {
        assert_eq!(sec("0.0.0.0:5").launch_url(), "http://127.0.0.1:5/#token=t");
        assert_eq!(sec("[::]:5").launch_url(), "http://[::1]:5/#token=t");
        assert_eq!(sec("[::1]:5").launch_url(), "http://[::1]:5/#token=t");
        assert_eq!(sec("10.1.2.3:5").launch_url(), "http://10.1.2.3:5/#token=t");
    }

    fn origin(s: &str) -> PublicOrigin {
        PublicOrigin::parse(s).unwrap()
    }

    #[test]
    fn public_origin_parses_to_the_browser_form() {
        for (raw, want) in [
            ("https://dash.example.com", "https://dash.example.com"),
            ("https://dash.example.com/", "https://dash.example.com"),
            ("HTTPS://Dash.Example.COM", "https://dash.example.com"),
            ("https://dash.example.com:443", "https://dash.example.com"),
            ("http://dash.example.com:80", "http://dash.example.com"),
            (
                "https://dash.example.com:8443",
                "https://dash.example.com:8443",
            ),
            (
                "http://box.tail1234.ts.net:7341",
                "http://box.tail1234.ts.net:7341",
            ),
            ("https://[2001:DB8::1]:9000", "https://[2001:db8::1]:9000"),
            ("  https://10.0.0.5  ", "https://10.0.0.5"),
            ("https://[2001:DB8:0:0::1]", "https://[2001:db8::1]"),
            ("https://[::ffff:1.2.3.4]", "https://[::ffff:1.2.3.4]"),
            (
                "https://xn--bcher-kva.example",
                "https://xn--bcher-kva.example",
            ),
            ("https://dash.example.com:+443", "https://dash.example.com"),
            ("https://dash.example.com:0443", "https://dash.example.com"),
        ] {
            assert_eq!(origin(raw).to_string(), want, "{raw}");
        }
        for bad in [
            "",
            "dash.example.com",
            "ftp://dash.example.com",
            "https://",
            "https://dash.example.com/engramdb",
            "https://dash.example.com/?a=1",
            "https://dash.example.com#x",
            "https://user@dash.example.com",
            "https://dash.example.com:0",
            "https://dash.example.com:99999",
            "https://dash.example.com:abc",
            "https://dash_example.com",
            "https://[not-v6]:1",
            "https://::1",
            "https://[fe80::1%25eth0]",
            "https://dash.example.com.",
            "https://.",
            "https://-",
            "https://a..b",
            "https://-foo.example",
            "https://foo-.example",
            "https://bücher.example",
            "https://127.1",
            "https://0x7f.0.0.1",
            "https://2130706433",
            "https://localhost",
            "https://app.localhost",
            "http://127.0.0.1:7341",
            "https://[::1]",
            "https://0.0.0.0",
        ] {
            assert!(PublicOrigin::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn host_allows_the_public_origin_with_its_port_or_the_default() {
        let s = sec("127.0.0.1:7341").with_public_origin(Some(origin("https://dash.example.com")));
        for ok in [
            "dash.example.com",
            "dash.example.com:443",
            "DASH.example.com",
            "127.0.0.1:7341",
            "localhost:7341",
        ] {
            assert!(s.host_allowed(ok), "{ok}");
        }
        for bad in [
            "dash.example.com:80",
            "dash.example.com:7341",
            "other.example.com",
            "dash.example.com.evil:443",
            "evil.example:7341",
        ] {
            assert!(!s.host_allowed(bad), "{bad}");
        }
        let p = sec("127.0.0.1:7341").with_public_origin(Some(origin("http://box.ts.net:8080")));
        assert!(p.host_allowed("box.ts.net:8080"));
        assert!(!p.host_allowed("box.ts.net"));
        assert!(!p.host_allowed("box.ts.net:80"));
        let v6 = sec("127.0.0.1:7341").with_public_origin(Some(origin("https://[2001:db8::1]")));
        assert!(v6.host_allowed("[2001:DB8::1]"));
        assert!(v6.host_allowed("[2001:db8::1]:443"));
        assert!(!v6.host_allowed("2001:db8::1"));
        assert!(
            v6.host_allowed("[2001:db8:0:0::1]"),
            "compared as addresses"
        );
        let trailing =
            sec("127.0.0.1:7341").with_public_origin(Some(origin("https://dash.example.com")));
        assert!(!trailing.host_allowed("dash.example.com."));
    }

    #[test]
    fn launch_url_starts_with_the_public_origin_when_set() {
        let s = sec("127.0.0.1:7341")
            .with_public_origin(Some(origin("https://dash.example.com:8443/")));
        assert_eq!(s.launch_url(), "https://dash.example.com:8443/#token=t");
        assert_eq!(s.local_url(), "http://127.0.0.1:7341/#token=t");
    }

    #[test]
    fn debug_never_prints_secrets() {
        let s = Security::with_secrets(
            "127.0.0.1:1".parse().unwrap(),
            "SECRET".into(),
            "CSRF".into(),
        );
        let d = format!("{s:?}");
        // Never echo `d` in the message: it is built from secrets.
        assert!(!d.contains("SECRET"), "Debug output contains the token");
        assert!(!d.contains("CSRF"), "Debug output contains the CSRF value");
    }

    #[test]
    fn generated_secrets_are_long_and_distinct() {
        let a = Security::new("127.0.0.1:1".parse().unwrap()).unwrap();
        let b = Security::new("127.0.0.1:1".parse().unwrap()).unwrap();
        assert_eq!(a.token.len(), 64);
        assert_ne!(a.token, b.token);
        assert_ne!(a.token, a.csrf);
    }
}
