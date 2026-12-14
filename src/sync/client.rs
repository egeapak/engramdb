//! The device's HTTP client for the server's `/sync/v1` routes.
//!
//! Proxy credentials come from `[remote] headers_file`: one `Name: value`
//! per line (blank lines and `#` comments skipped). The file must belong to
//! this user and be readable by no one else (mode 0600 or tighter), checked
//! like the daemon folder; its values never reach argv, URLs or logs.

use std::path::Path;
use std::time::Duration;

use engram_storage::oplog::Snapshot;
use engram_types::sync::{Op, StoreKey};
use engram_types::sync_wire::{
    store_path, Heads, Hello, HelloReply, PullReply, PushBatch, PushReply, SnapshotReply,
    SyncError, SNAPSHOT_REQUIRED, SYNC_PREFIX,
};
use engram_types::RemoteConfig;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};

/// Why a sync call failed.
#[derive(Debug, thiserror::Error)]
pub enum CallError {
    /// A pull after a sequence the server no longer keeps (HTTP 410): the
    /// device re-bootstraps from the snapshot.
    #[error("the server no longer keeps those ops (floor {floor:?}); a snapshot is required")]
    SnapshotRequired { floor: Option<u64> },
    /// Any other answer than success.
    #[error("the server answered {status}: {code}: {message}")]
    Server {
        status: u16,
        code: String,
        message: String,
    },
    /// The request did not complete (network, timeout, TLS, a body that is
    /// not JSON).
    #[error("the request to the server failed: {0}")]
    Transport(String),
}

/// A client for one server.
#[derive(Clone, Debug)]
pub struct RemoteClient {
    base: String,
    http: reqwest::Client,
}

/// Read `[remote] headers_file`: `Name: value` lines.
pub fn read_headers_file(path: &Path) -> anyhow::Result<HeaderMap> {
    check_private_file(path)?;
    let text = std::fs::read_to_string(path)
        .map_err(|e| anyhow::anyhow!("cannot read {}: {e}", path.display()))?;
    let mut headers = HeaderMap::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (name, value) = line.split_once(':').ok_or_else(|| {
            anyhow::anyhow!("{} line {}: expected `Name: value`", path.display(), n + 1)
        })?;
        let name = HeaderName::from_bytes(name.trim().as_bytes())
            .map_err(|_| anyhow::anyhow!("{} line {}: not a header name", path.display(), n + 1))?;
        let mut value = HeaderValue::from_str(value.trim()).map_err(|_| {
            anyhow::anyhow!("{} line {}: not a header value", path.display(), n + 1)
        })?;
        value.set_sensitive(true);
        headers.append(name, value);
    }
    Ok(headers)
}

#[cfg(unix)]
fn check_private_file(path: &Path) -> anyhow::Result<()> {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::metadata(path)
        .map_err(|e| anyhow::anyhow!("cannot read {}: {e}", path.display()))?;
    // SAFETY: geteuid has no preconditions and cannot fail.
    let euid = unsafe { libc::geteuid() };
    if meta.uid() != euid {
        anyhow::bail!(
            "{} belongs to another user; the headers file must be yours",
            path.display()
        );
    }
    if meta.mode() & 0o077 != 0 {
        anyhow::bail!(
            "{} is readable by others (mode {:o}); run `chmod 600 {}`",
            path.display(),
            meta.mode() & 0o777,
            path.display()
        );
    }
    Ok(())
}

#[cfg(not(unix))]
fn check_private_file(_path: &Path) -> anyhow::Result<()> {
    Ok(())
}

/// A blob (a transcript copy, up to tens of MB) gets longer than a plain
/// request's `[remote] request_timeout_secs`.
const BLOB_TIMEOUT: Duration = Duration::from_secs(600);

impl RemoteClient {
    /// A client for `[remote]`. Errors when no URL is set or the headers
    /// file is not private.
    pub fn from_config(remote: &RemoteConfig) -> anyhow::Result<Self> {
        let url = remote
            .url
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("no server is configured ([remote] url)"))?;
        let headers = match &remote.headers_file {
            Some(p) => read_headers_file(p)?,
            None => HeaderMap::new(),
        };
        Self::new(
            url,
            headers,
            Duration::from_secs(remote.request_timeout_secs.max(1)),
        )
    }

    /// A client for the server at `url` (`https://host[:port]`, any path
    /// prefix the proxy adds included).
    pub fn new(url: &str, headers: HeaderMap, timeout: Duration) -> anyhow::Result<Self> {
        let base = url.trim_end_matches('/').to_string();
        let Some(rest) = base
            .strip_prefix("https://")
            .or_else(|| base.strip_prefix("http://"))
        else {
            anyhow::bail!("the server URL must start with http:// or https://");
        };
        let authority = rest.split('/').next().unwrap_or_default();
        if authority.contains('@') {
            // Credentials in a URL end up in reports and logs: they go in
            // the headers file.
            anyhow::bail!(
                "the server URL must not hold a user name or password; put credentials in \
                 [remote] headers_file"
            );
        }
        if base.starts_with("http://") && !headers.is_empty() {
            let host = authority.rsplit_once(':').map_or(authority, |(h, _)| h);
            let loopback = matches!(host, "localhost" | "127.0.0.1" | "[::1]");
            if !loopback {
                tracing::warn!(
                    "sync: the headers file's values are sent over plain http to {host}; use https"
                );
            }
        }
        let http = reqwest::Client::builder()
            .default_headers(headers)
            // The headers file holds proxy credentials, which reqwest
            // would send on to whatever host a redirect names.
            .redirect(reqwest::redirect::Policy::none())
            .timeout(timeout)
            .user_agent(concat!("engramdb/", env!("CARGO_PKG_VERSION")))
            .build()?;
        Ok(Self { base, http })
    }

    /// The server's URL.
    pub fn url(&self) -> &str {
        &self.base
    }

    async fn send<T: serde::de::DeserializeOwned>(
        &self,
        req: reqwest::RequestBuilder,
    ) -> Result<T, CallError> {
        let resp = req
            .send()
            .await
            .map_err(|e| CallError::Transport(e.without_url().to_string()))?;
        let status = resp.status();
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| CallError::Transport(e.without_url().to_string()))?;
        if status.is_success() {
            return serde_json::from_slice(&bytes).map_err(|e| {
                CallError::Transport(format!("the answer is not what was expected: {e}"))
            });
        }
        let err: SyncError = serde_json::from_slice(&bytes).unwrap_or_else(|_| SyncError {
            error: "http".into(),
            message: String::from_utf8_lossy(&bytes).chars().take(300).collect(),
            ..Default::default()
        });
        if status.as_u16() == 410 && err.error == SNAPSHOT_REQUIRED {
            return Err(CallError::SnapshotRequired { floor: err.floor });
        }
        Err(CallError::Server {
            status: status.as_u16(),
            code: err.error,
            message: err.message,
        })
    }

    fn url_of(&self, path: &str) -> String {
        format!("{}{path}", self.base)
    }

    pub async fn hello(&self, hello: &Hello) -> Result<HelloReply, CallError> {
        self.send(
            self.http
                .post(self.url_of(&format!("{SYNC_PREFIX}/hello")))
                .json(hello),
        )
        .await
    }

    pub async fn heads(&self) -> Result<Heads, CallError> {
        self.send(self.http.get(self.url_of(&format!("{SYNC_PREFIX}/heads"))))
            .await
    }

    pub async fn push(&self, store: &StoreKey, ops: &[Op]) -> Result<PushReply, CallError> {
        #[derive(serde::Serialize)]
        struct Body<'a> {
            ops: &'a [Op],
        }
        let _ = std::marker::PhantomData::<PushBatch>;
        self.send(
            self.http
                .post(self.url_of(&format!("{}/ops", store_path(store))))
                .json(&Body { ops }),
        )
        .await
    }

    pub async fn pull(
        &self,
        store: &StoreKey,
        after: u64,
        limit: usize,
    ) -> Result<PullReply, CallError> {
        self.send(self.http.get(self.url_of(&format!(
            "{}/ops?after={after}&limit={limit}",
            store_path(store)
        ))))
        .await
    }

    /// Upload a transcript copy's compressed bytes under their SHA-256.
    /// The server checks the digest; uploading a blob it holds is a no-op.
    pub async fn put_blob(&self, sha256: &str, bytes: Vec<u8>) -> Result<(), CallError> {
        let _: serde_json::Value = self
            .send(
                self.http
                    .put(self.url_of(&format!("{SYNC_PREFIX}/blobs/{sha256}")))
                    .header(reqwest::header::CONTENT_TYPE, "application/octet-stream")
                    .timeout(BLOB_TIMEOUT)
                    .body(bytes),
            )
            .await?;
        Ok(())
    }

    /// Download a blob. `Ok(None)`: the server does not hold it. A body over
    /// `max_bytes` is refused.
    pub async fn get_blob(
        &self,
        sha256: &str,
        max_bytes: u64,
    ) -> Result<Option<Vec<u8>>, CallError> {
        let resp = self
            .http
            .get(self.url_of(&format!("{SYNC_PREFIX}/blobs/{sha256}")))
            .timeout(BLOB_TIMEOUT)
            .send()
            .await
            .map_err(|e| CallError::Transport(e.without_url().to_string()))?;
        let status = resp.status();
        if status.as_u16() == 404 {
            return Ok(None);
        }
        if !status.is_success() {
            return Err(CallError::Server {
                status: status.as_u16(),
                code: "http".into(),
                message: format!("blob download failed with {status}"),
            });
        }
        if resp.content_length().is_some_and(|n| n > max_bytes) {
            return Err(CallError::Transport(format!(
                "the blob is larger than {max_bytes} bytes"
            )));
        }
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| CallError::Transport(e.without_url().to_string()))?;
        if bytes.len() as u64 > max_bytes {
            return Err(CallError::Transport(format!(
                "the blob is larger than {max_bytes} bytes"
            )));
        }
        Ok(Some(bytes.to_vec()))
    }

    pub async fn snapshot(&self, store: &StoreKey) -> Result<SnapshotReply<Snapshot>, CallError> {
        self.send(
            self.http
                .get(self.url_of(&format!("{}/snapshot", store_path(store)))),
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_headers_file_is_read_and_must_be_private() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("headers");
        std::fs::write(
            &path,
            "# Cloudflare Access\nCF-Access-Client-Id: abc\n\nCF-Access-Client-Secret: s3cret\n",
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
            let err = read_headers_file(&path).unwrap_err().to_string();
            assert!(err.contains("chmod 600"), "{err}");
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        let h = read_headers_file(&path).unwrap();
        assert_eq!(h["cf-access-client-id"], "abc");
        assert!(h["cf-access-client-secret"].is_sensitive());

        std::fs::write(&path, "no colon here\n").unwrap();
        assert!(read_headers_file(&path).is_err());
    }

    #[test]
    fn the_url_must_be_http() {
        assert!(RemoteClient::new("ftp://x", HeaderMap::new(), Duration::from_secs(1)).is_err());
        let c = RemoteClient::new(
            "https://m.example/",
            HeaderMap::new(),
            Duration::from_secs(1),
        )
        .unwrap();
        assert_eq!(c.url(), "https://m.example");
        assert!(RemoteClient::new(
            "https://me:pw@m.example",
            HeaderMap::new(),
            Duration::from_secs(1)
        )
        .is_err());
    }
}
