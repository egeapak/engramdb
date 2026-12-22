//! Ollama-based embedding provider.
//!
//! Connects to a running Ollama server to generate embeddings via its
//! `/api/embed` endpoint.  The server address is read from the `OLLAMA_HOST`
//! environment variable (default `http://localhost:11434`), in every form
//! Ollama itself accepts (see [`base_url_from_host`]).

use super::{EmbeddingError, EmbeddingProvider};
use anyhow::{Context, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::time::Duration;

/// Static specification for an Ollama-hosted embedding model.
#[derive(Debug, Clone, Copy)]
pub struct OllamaModelSpec {
    pub model_name: &'static str,
    pub dimensions: usize,
    pub max_tokens: usize,
}

pub const NOMIC_EMBED_TEXT: OllamaModelSpec = OllamaModelSpec {
    model_name: "nomic-embed-text",
    dimensions: 768,
    max_tokens: 8192,
};

pub const MXBAI_EMBED_LARGE: OllamaModelSpec = OllamaModelSpec {
    model_name: "mxbai-embed-large",
    dimensions: 1024,
    max_tokens: 512,
};

pub const ALL_MINILM: OllamaModelSpec = OllamaModelSpec {
    model_name: "all-minilm",
    dimensions: 384,
    max_tokens: 256,
};

/// Embedding provider backed by an Ollama server.
pub struct OllamaProvider {
    client: reqwest::Client,
    base_url: String,
    spec: OllamaModelSpec,
}

#[derive(Serialize)]
struct EmbedRequest {
    model: String,
    input: Vec<String>,
}

#[derive(Deserialize)]
struct EmbedResponse {
    embeddings: Vec<Vec<f32>>,
}

/// Validate an Ollama embed response against the expected input count and the
/// provider's declared dimensionality.
///
/// A misconfigured Ollama model (wrong `dimensions` in config vs the actual
/// model) would otherwise feed wrong-width vectors downstream toward the index;
/// catching it here with a clear error beats a confusing index-write failure
/// later (finding #25).
fn validate_embedding_response(
    embeddings: &[Vec<f32>],
    expected_count: usize,
    expected_dim: usize,
) -> Result<()> {
    if embeddings.len() != expected_count {
        anyhow::bail!(
            "Ollama returned {} embeddings for {} inputs",
            embeddings.len(),
            expected_count
        );
    }
    for (i, emb) in embeddings.iter().enumerate() {
        if emb.len() != expected_dim {
            anyhow::bail!(
                "Ollama embedding {} has dimension {} (expected {}) — check the model's \
                 configured `dimensions`",
                i,
                emb.len(),
                expected_dim
            );
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct TagsResponse {
    models: Vec<TagModel>,
}

#[derive(Deserialize)]
struct TagModel {
    name: String,
}

#[derive(Serialize)]
struct PullRequest {
    name: String,
}

const DEFAULT_BASE_URL: &str = "http://localhost:11434";
const DEFAULT_PORT: u16 = 11434;

/// The server's URL for an `OLLAMA_HOST` value, read as Ollama's own client
/// reads it: `[scheme://]host[:port][/path]`. Without a scheme it is `http`;
/// without a port it is 11434, or the scheme's own when one was given
/// (`https://ollama.example.com`). An address that means "every interface"
/// (what a server listens on, `0.0.0.0`) becomes loopback, because a client
/// cannot connect to it on every system. No trailing slash.
///
/// The second value is a warning when the port is not one and the default is
/// used. It never quotes the value: in a URL with a `/` in its password, what
/// stands after the `:` is a part of the password.
fn base_url_from_host(raw: &str) -> (String, Option<String>) {
    let raw = raw.trim().trim_matches(['"', '\'']).trim();
    let (scheme, rest) = match raw.split_once("://") {
        Some((scheme, rest)) => (Some(scheme), rest),
        None => (None, raw),
    };
    let (authority, path) = match rest.find('/') {
        Some(at) => rest.split_at(at),
        None => (rest, ""),
    };
    let (userinfo, authority) = match authority.rfind('@') {
        Some(at) => authority.split_at(at + 1),
        None => ("", authority),
    };
    let default_port = match scheme {
        Some("http") => 80,
        Some("https") => 443,
        _ => DEFAULT_PORT,
    };
    // The port is after the last `:`, unless that is inside an IPv6 address
    // (`[::1]:11434`, or a bare `::1`).
    let bare_v6 = authority.parse::<std::net::Ipv6Addr>().is_ok();
    let (host, port) = match authority.rsplit_once(':') {
        Some((host, port)) if !bare_v6 && !port.contains(']') => (host, port),
        _ => (authority, ""),
    };
    let (port, warning) = match port.parse::<u16>() {
        Ok(port) => (port, None),
        Err(_) if port.is_empty() => (default_port, None),
        Err(_) => (
            default_port,
            Some(format!(
                "the port in OLLAMA_HOST is not a number from 0 to 65535; using {default_port}"
            )),
        ),
    };
    let host = match host.trim_start_matches('[').trim_end_matches(']') {
        "" | "0.0.0.0" => "127.0.0.1".to_string(),
        "::" => "[::1]".to_string(),
        v6 if v6.contains(':') => format!("[{v6}]"),
        host => host.to_string(),
    };
    let scheme = scheme.unwrap_or("http");
    let path = path.trim_end_matches('/');
    (format!("{scheme}://{userinfo}{host}:{port}{path}"), warning)
}

impl OllamaProvider {
    /// Create a new Ollama provider for the given model spec.
    ///
    /// Reads `OLLAMA_HOST` env var for the server address (default
    /// `http://localhost:11434`; see [`base_url_from_host`]).  The reqwest
    /// client is configured with a 30-second timeout for embed requests.
    pub fn new(spec: OllamaModelSpec) -> Result<Self> {
        let base_url = std::env::var("OLLAMA_HOST")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map_or_else(
                || DEFAULT_BASE_URL.to_string(),
                |v| {
                    let (url, warning) = base_url_from_host(&v);
                    if let Some(warning) = warning {
                        tracing::warn!("{warning}");
                    }
                    url
                },
            );
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .context("Failed to build HTTP client")?;
        Ok(Self {
            client,
            base_url,
            spec,
        })
    }

    /// Try to create a new provider, returning `None` on failure.
    pub fn try_new(spec: OllamaModelSpec) -> Option<Self> {
        Self::new(spec).ok()
    }

    /// Check whether the configured model is already pulled on the server.
    pub async fn check_model_available(&self) -> Result<bool> {
        let url = format!("{}/api/tags", self.base_url);
        let resp: TagsResponse = self
            .client
            .get(&url)
            .send()
            .await
            .with_context(|| format!("Failed to connect to Ollama at {}", self.shown_url()))?
            .json()
            .await
            .context("Failed to parse Ollama tags response")?;

        let target = self.spec.model_name;
        Ok(resp.models.iter().any(|m| {
            let name = m.name.as_str();
            // Ollama stores names as "model:latest" — match with or without tag
            name == target
                || name == format!("{}:latest", target)
                || name.starts_with(&format!("{}:", target))
        }))
    }

    /// Pull the model from the Ollama library (streaming; consumes the
    /// response with a 10-minute timeout).
    pub async fn pull_model(&self) -> Result<()> {
        let url = format!("{}/api/pull", self.base_url);
        let pull_client = reqwest::Client::builder()
            .timeout(Duration::from_secs(600))
            .build()
            .context("Failed to build pull client")?;

        let resp = pull_client
            .post(&url)
            .json(&PullRequest {
                name: self.spec.model_name.to_string(),
            })
            .send()
            .await
            .with_context(|| {
                format!(
                    "Failed to send pull request to Ollama at {}",
                    self.shown_url()
                )
            })?;

        if !resp.status().is_success() {
            anyhow::bail!("Ollama pull failed with status {}", resp.status());
        }

        // Consume the streaming response to completion
        let _body = resp
            .bytes()
            .await
            .context("Failed to read pull response stream")?;

        Ok(())
    }

    /// The server's URL for a message: without a `user:password@`.
    fn shown_url(&self) -> String {
        match (self.base_url.split_once("://"), self.base_url.rfind('@')) {
            (Some((scheme, _)), Some(at)) => format!("{scheme}://{}", &self.base_url[at + 1..]),
            _ => self.base_url.clone(),
        }
    }

    /// Return a human-readable hint for installing the model.
    pub fn installation_hint(&self) -> String {
        format!(
            "Install Ollama (https://ollama.ai), then: ollama pull {}",
            self.spec.model_name
        )
    }
}

#[async_trait]
impl EmbeddingProvider for OllamaProvider {
    async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let results = self.embed_batch(&[text]).await?;
        results
            .into_iter()
            .next()
            .ok_or_else(|| EmbeddingError::Failed("No embedding returned".to_string()).into())
    }

    async fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(vec![]);
        }

        let url = format!("{}/api/embed", self.base_url);
        let request = EmbedRequest {
            model: self.spec.model_name.to_string(),
            input: texts.iter().map(|t| t.to_string()).collect(),
        };

        let resp = self
            .client
            .post(&url)
            .json(&request)
            .send()
            .await
            .with_context(|| {
                format!(
                    "Failed to send embed request to Ollama at {}",
                    self.shown_url()
                )
            })?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("Ollama embed failed ({}): {}", status, body);
        }

        let embed_resp: EmbedResponse = resp
            .json()
            .await
            .context("Failed to parse Ollama embed response")?;

        validate_embedding_response(&embed_resp.embeddings, texts.len(), self.spec.dimensions)?;

        Ok(embed_resp.embeddings)
    }

    fn dimensions(&self) -> usize {
        self.spec.dimensions
    }

    fn max_tokens(&self) -> usize {
        self.spec.max_tokens
    }

    fn model_id(&self) -> String {
        format!("ollama/{}", self.spec.model_name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Finding #25: validate per-vector dimensions, not just the count.
    #[test]
    fn validate_embedding_response_checks_dimensions() {
        // POSITIVE: correct count and width passes.
        let good = vec![vec![0.0_f32; 4], vec![1.0_f32; 4]];
        assert!(validate_embedding_response(&good, 2, 4).is_ok());

        // NEGATIVE: wrong count fails (already worked before the fix).
        assert!(validate_embedding_response(&good, 3, 4).is_err());

        // NEGATIVE (red before fix): right count, but a vector has the wrong
        // width — must be rejected.
        let wrong_dim = vec![vec![0.0_f32; 4], vec![0.0_f32; 3]];
        assert!(
            validate_embedding_response(&wrong_dim, 2, 4).is_err(),
            "a wrong-width vector must be rejected"
        );
    }

    #[test]
    fn test_model_spec_constants() {
        assert_eq!(NOMIC_EMBED_TEXT.dimensions, 768);
        assert_eq!(NOMIC_EMBED_TEXT.max_tokens, 8192);
        assert_eq!(NOMIC_EMBED_TEXT.model_name, "nomic-embed-text");

        assert_eq!(MXBAI_EMBED_LARGE.dimensions, 1024);
        assert_eq!(MXBAI_EMBED_LARGE.max_tokens, 512);
        assert_eq!(MXBAI_EMBED_LARGE.model_name, "mxbai-embed-large");

        assert_eq!(ALL_MINILM.dimensions, 384);
        assert_eq!(ALL_MINILM.max_tokens, 256);
        assert_eq!(ALL_MINILM.model_name, "all-minilm");
    }

    #[test]
    fn test_provider_creation() {
        let provider = OllamaProvider::new(NOMIC_EMBED_TEXT);
        assert!(provider.is_ok());
    }

    #[test]
    fn test_try_new_succeeds() {
        let provider = OllamaProvider::try_new(NOMIC_EMBED_TEXT);
        assert!(provider.is_some());
    }

    #[test]
    fn test_base_url_is_string() {
        // Provider should have a non-empty base_url regardless of env
        let provider = OllamaProvider::new(ALL_MINILM).unwrap();
        assert!(!provider.base_url.is_empty());
        assert!(provider.base_url.starts_with("http"));
    }

    #[test]
    fn every_ollama_host_form_becomes_a_url() {
        for (value, url) in [
            // Ollama's own usual forms.
            ("127.0.0.1:11434", "http://127.0.0.1:11434"),
            ("localhost:18434", "http://localhost:18434"),
            ("gpu-box", "http://gpu-box:11434"),
            (":18434", "http://127.0.0.1:18434"),
            ("0.0.0.0", "http://127.0.0.1:11434"),
            ("0.0.0.0:18434", "http://127.0.0.1:18434"),
            ("http://0.0.0.0:11434", "http://127.0.0.1:11434"),
            ("[::1]:18434", "http://[::1]:18434"),
            ("[::]:11434", "http://[::1]:11434"),
            ("::1", "http://[::1]:11434"),
            (" \"localhost:11434\" ", "http://localhost:11434"),
            // Full URLs, which worked before.
            ("http://localhost:11434", "http://localhost:11434"),
            ("http://localhost:11434/", "http://localhost:11434"),
            ("http://ollama.lan", "http://ollama.lan:80"),
            (
                "https://ollama.example.com",
                "https://ollama.example.com:443",
            ),
            (
                "https://me:pw@example.com/ollama/",
                "https://me:pw@example.com:443/ollama",
            ),
        ] {
            assert_eq!(
                base_url_from_host(value),
                (url.to_string(), None),
                "OLLAMA_HOST={value}"
            );
            assert!(reqwest::Url::parse(url).is_ok(), "{url}");
        }
    }

    #[test]
    fn an_invalid_port_is_reported_without_quoting_it() {
        for (value, url) in [
            ("gpu-box:abc", "http://gpu-box:11434"),
            ("gpu-box:70000", "http://gpu-box:11434"),
            ("https://me:pw@gpu-box:x", "https://me:pw@gpu-box:443"),
            (
                "http://me:secret/rest@gpu-box:1",
                "http://me:80/rest@gpu-box:1",
            ),
        ] {
            let (got, warning) = base_url_from_host(value);
            assert_eq!(got, url);
            let warning = warning.unwrap_or_else(|| panic!("no warning for {value}"));
            assert!(warning.contains("OLLAMA_HOST"), "{warning}");
            for part in ["abc", "70000", "me", "pw", "secret"] {
                assert!(!warning.contains(part), "{part} in {warning}");
            }
        }
        assert_eq!(base_url_from_host("gpu-box:").1, None);
    }

    #[tokio::test]
    async fn an_unreachable_server_is_named_without_its_password() {
        let provider = OllamaProvider {
            client: reqwest::Client::new(),
            base_url: base_url_from_host("http://me:pw@127.0.0.1:1").0,
            spec: ALL_MINILM,
        };
        let err = provider.embed("text").await.unwrap_err();
        assert_eq!(
            err.to_string(),
            "Failed to send embed request to Ollama at http://127.0.0.1:1"
        );
    }

    #[test]
    fn test_dimensions_and_max_tokens() {
        let provider = OllamaProvider::new(NOMIC_EMBED_TEXT).unwrap();
        assert_eq!(provider.dimensions(), 768);
        assert_eq!(provider.max_tokens(), 8192);
    }

    #[test]
    fn test_installation_hint() {
        let provider = OllamaProvider::new(NOMIC_EMBED_TEXT).unwrap();
        let hint = provider.installation_hint();
        assert!(hint.contains("ollama pull nomic-embed-text"));
        assert!(hint.contains("https://ollama.ai"));
    }

    /// Helper: returns true if Ollama is reachable and the given model is pulled.
    async fn ollama_available(spec: OllamaModelSpec) -> bool {
        let provider = match OllamaProvider::new(spec) {
            Ok(p) => p,
            Err(_) => return false,
        };
        provider.check_model_available().await.unwrap_or(false)
    }

    #[tokio::test]
    #[ignore = "needs a local Ollama server with the model pulled"]
    async fn test_embed_single_ollama() {
        // Ignored, so it runs only when asked for (`--run-ignored only -E
        // 'test(ollama::)'`), and then a missing server is a failure rather
        // than a pass.
        assert!(
            ollama_available(ALL_MINILM).await,
            "Ollama not available with all-minilm"
        );
        let provider = OllamaProvider::new(ALL_MINILM).unwrap();
        let result = provider.embed("Hello, world!").await;
        assert!(
            result.is_ok(),
            "Embedding should succeed: {:?}",
            result.err()
        );
        let embedding = result.unwrap();
        assert_eq!(embedding.len(), 384);
        assert!(embedding.iter().any(|&x| x != 0.0));
    }

    #[tokio::test]
    #[ignore = "needs a local Ollama server with the model pulled"]
    async fn test_embed_batch_ollama() {
        // Ignored, so it runs only when asked for (`--run-ignored only -E
        // 'test(ollama::)'`), and then a missing server is a failure rather
        // than a pass.
        assert!(
            ollama_available(ALL_MINILM).await,
            "Ollama not available with all-minilm"
        );
        let provider = OllamaProvider::new(ALL_MINILM).unwrap();
        let texts = vec!["First text", "Second text", "Third text"];
        let result = provider.embed_batch(&texts).await;
        assert!(result.is_ok(), "Batch should succeed: {:?}", result.err());
        let embeddings = result.unwrap();
        assert_eq!(embeddings.len(), 3);
        for emb in &embeddings {
            assert_eq!(emb.len(), 384);
        }
    }

    #[tokio::test]
    #[ignore = "needs a local Ollama server with the model pulled"]
    async fn test_embed_nomic_embed_text() {
        // Ignored, so it runs only when asked for (`--run-ignored only -E
        // 'test(ollama::)'`), and then a missing server is a failure rather
        // than a pass.
        assert!(
            ollama_available(NOMIC_EMBED_TEXT).await,
            "Ollama not available with nomic-embed-text"
        );
        let provider = OllamaProvider::new(NOMIC_EMBED_TEXT).unwrap();
        let result = provider.embed("Hello, world!").await;
        assert!(
            result.is_ok(),
            "Embedding should succeed: {:?}",
            result.err()
        );
        let embedding = result.unwrap();
        assert_eq!(embedding.len(), 768);
        assert!(embedding.iter().any(|&x| x != 0.0));
    }

    #[tokio::test]
    async fn test_check_model_available_nomic() {
        let provider = match OllamaProvider::new(NOMIC_EMBED_TEXT) {
            Ok(p) => p,
            Err(_) => return,
        };
        // If Ollama is reachable, check_model_available should succeed (not error)
        if let Ok(available) = provider.check_model_available().await {
            // nomic-embed-text should be pulled if Ollama is reachable
            assert!(available, "nomic-embed-text should be available");
        }
    }

    #[tokio::test]
    async fn test_check_model_available_unreachable() {
        // Point at a port nothing is listening on
        let provider = OllamaProvider {
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(2))
                .build()
                .unwrap(),
            base_url: "http://127.0.0.1:19999".to_string(),
            spec: ALL_MINILM,
        };
        let result = provider.check_model_available().await;
        assert!(result.is_err());
    }
}
