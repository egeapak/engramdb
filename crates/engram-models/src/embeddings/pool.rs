//! Round-robin pool of embedding providers.
//!
//! One model instance runs one call at a time (its thread team is
//! serialized), so under concurrent load (the daemon serving N agent
//! sessions) a single instance makes every caller wait for the others.
//! Spreading requests across several instances lifts that ceiling.
//!
//! The members must split the cores between them: each is built with
//! `cores / pool_size` threads (`EmbeddingsConfig::session_intra_threads`),
//! the same `pool_size × threads ≤ cores` rule as the T5 pool. Members that
//! each used every core made the pool slower than one instance (measured
//! with ONNX Runtime sessions on a 4-vCPU host: 27 vs 56 doc/s for a single
//! caller, `experiments/inference-engines/README.md`).

use super::EmbeddingProvider;
use anyhow::Result;
use async_trait::async_trait;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// A pool of independent embedding providers that round-robins requests
/// across them so concurrent callers don't all serialize behind one model
/// session's mutex. Every member must be the same model (callers build them
/// from a single spec), so metadata (`dimensions` / `max_tokens` /
/// `model_id`) is answered from the first member.
pub struct PooledEmbeddingProvider {
    members: Vec<Arc<dyn EmbeddingProvider>>,
    next: AtomicUsize,
}

impl PooledEmbeddingProvider {
    /// Build a pool from pre-constructed providers.
    ///
    /// Collapses to the sole provider when `members.len() == 1` (no point
    /// paying the round-robin indirection or an extra `Arc` hop), and yields
    /// `None` when empty so the caller treats embeddings as unavailable
    /// exactly as it would for a failed single load. Returns a trait object
    /// (not `Self`) precisely because the 0/1 cases are not a `Self`.
    pub fn build(members: Vec<Arc<dyn EmbeddingProvider>>) -> Option<Arc<dyn EmbeddingProvider>> {
        match members.len() {
            0 => None,
            // A 1-element iterator's `next()` is `Some(member)` — no unwrap.
            1 => members.into_iter().next(),
            _ => Some(Arc::new(Self {
                members,
                next: AtomicUsize::new(0),
            })),
        }
    }

    /// Pick the next member, round-robin. `Relaxed` suffices: we only need
    /// even work distribution, not a happens-before relationship between
    /// callers.
    fn pick(&self) -> &Arc<dyn EmbeddingProvider> {
        let i = self.next.fetch_add(1, Ordering::Relaxed) % self.members.len();
        &self.members[i]
    }
}

#[async_trait]
impl EmbeddingProvider for PooledEmbeddingProvider {
    async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        self.pick().embed(text).await
    }

    /// A batch of at least [`SPLIT_MIN_PER_MEMBER`] texts per member is
    /// split into contiguous parts, one per member, embedded at once and
    /// joined in order. One member has only `cores / pool_size` threads, so
    /// a large batch on one member left the other cores idle: a bulk embed
    /// (an initial sync, a reindex in the daemon) ran on a fraction of the
    /// machine. The vectors are the same: each text is embedded on its own
    /// quantization ranges, so a text's vector does not depend on the rest
    /// of its batch. A pool whose members do not promise that
    /// ([`EmbeddingProvider::batch_invariant`], e.g. Ollama) does not split.
    async fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let parts = if self.batch_invariant() {
            split_parts(texts.len(), self.members.len())
        } else {
            1
        };
        if parts < 2 {
            return self.pick().embed_batch(texts).await;
        }
        let first = self.next.fetch_add(parts, Ordering::Relaxed);
        let size = texts.len().div_ceil(parts);
        let calls = texts.chunks(size).enumerate().map(|(i, part)| {
            let member = &self.members[(first + i) % self.members.len()];
            member.embed_batch(part)
        });
        let mut out = Vec::with_capacity(texts.len());
        for part in futures_util::future::join_all(calls).await {
            out.extend(part?);
        }
        Ok(out)
    }

    fn dimensions(&self) -> usize {
        self.members[0].dimensions()
    }

    fn max_tokens(&self) -> usize {
        self.members[0].max_tokens()
    }

    fn model_id(&self) -> String {
        self.members[0].model_id()
    }

    fn batch_invariant(&self) -> bool {
        self.members.iter().all(|m| m.batch_invariant())
    }
}

/// The fewest texts each member gets when a batch is split across the
/// pool. Below it a batch goes to one member whole: a short batch (a query,
/// one memory's chunks) gains nothing from the split, and would hold every
/// member at once.
pub const SPLIT_MIN_PER_MEMBER: usize = 8;

/// How many members a batch of `texts` is split across: at most one part
/// per member, each at least [`SPLIT_MIN_PER_MEMBER`] texts. 0 or 1 means
/// no split.
fn split_parts(texts: usize, members: usize) -> usize {
    (texts / SPLIT_MIN_PER_MEMBER).min(members)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    /// Records how many times it was called and reports its own id as the
    /// embedding, so a test can see which member served each request.
    struct CountingProvider {
        id: usize,
        calls: Arc<AtomicU32>,
    }

    #[async_trait]
    impl EmbeddingProvider for CountingProvider {
        async fn embed(&self, _text: &str) -> Result<Vec<f32>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(vec![self.id as f32])
        }
        async fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(texts.iter().map(|_| vec![self.id as f32]).collect())
        }
        fn dimensions(&self) -> usize {
            384
        }
        fn max_tokens(&self) -> usize {
            256
        }
        fn model_id(&self) -> String {
            "mock/model".to_string()
        }
    }

    fn provider(id: usize, calls: &Arc<AtomicU32>) -> Arc<dyn EmbeddingProvider> {
        Arc::new(CountingProvider {
            id,
            calls: Arc::clone(calls),
        })
    }

    #[test]
    fn empty_pool_is_none() {
        assert!(PooledEmbeddingProvider::build(vec![]).is_none());
    }

    #[tokio::test]
    async fn single_member_collapses_to_that_member() {
        let calls = Arc::new(AtomicU32::new(0));
        let p = PooledEmbeddingProvider::build(vec![provider(7, &calls)])
            .expect("one member yields a provider");
        assert_eq!(p.embed("x").await.unwrap(), vec![7.0]);
        assert_eq!(p.model_id(), "mock/model");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn round_robins_across_members_and_delegates_metadata() {
        let c0 = Arc::new(AtomicU32::new(0));
        let c1 = Arc::new(AtomicU32::new(0));
        let c2 = Arc::new(AtomicU32::new(0));
        let pool = PooledEmbeddingProvider::build(vec![
            provider(0, &c0),
            provider(1, &c1),
            provider(2, &c2),
        ])
        .expect("three members yield a pool");

        // 9 sequential calls over 3 members → strict 0,1,2 rotation.
        let mut seen = Vec::new();
        for _ in 0..9 {
            seen.push(pool.embed("x").await.unwrap()[0] as usize);
        }
        assert_eq!(seen, vec![0, 1, 2, 0, 1, 2, 0, 1, 2]);
        assert_eq!(c0.load(Ordering::Relaxed), 3);
        assert_eq!(c1.load(Ordering::Relaxed), 3);
        assert_eq!(c2.load(Ordering::Relaxed), 3);

        // batch path rotates too (continues the same cursor).
        let _ = pool.embed_batch(&["a", "b"]).await.unwrap();
        assert_eq!(c0.load(Ordering::Relaxed), 4);

        // metadata answered from member 0.
        assert_eq!(pool.dimensions(), 384);
        assert_eq!(pool.max_tokens(), 256);
        assert_eq!(pool.model_id(), "mock/model");
    }

    /// Echoes each text, parsed as a number, beside its member id.
    struct EchoProvider {
        id: usize,
        calls: Arc<AtomicU32>,
        invariant: bool,
    }

    #[async_trait]
    impl EmbeddingProvider for EchoProvider {
        async fn embed(&self, text: &str) -> Result<Vec<f32>> {
            Ok(vec![text.parse().unwrap(), self.id as f32])
        }
        async fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(texts
                .iter()
                .map(|t| vec![t.parse().unwrap(), self.id as f32])
                .collect())
        }
        fn dimensions(&self) -> usize {
            2
        }
        fn max_tokens(&self) -> usize {
            256
        }
        fn model_id(&self) -> String {
            "mock/echo".to_string()
        }
        fn batch_invariant(&self) -> bool {
            self.invariant
        }
    }

    /// Four echo members and their call counters.
    fn echo_pool(invariant: bool) -> (Arc<dyn EmbeddingProvider>, Vec<Arc<AtomicU32>>) {
        let calls: Vec<Arc<AtomicU32>> = (0..4).map(|_| Arc::new(AtomicU32::new(0))).collect();
        let pool = PooledEmbeddingProvider::build(
            (0..4)
                .map(|id| {
                    Arc::new(EchoProvider {
                        id,
                        calls: Arc::clone(&calls[id]),
                        invariant,
                    }) as Arc<dyn EmbeddingProvider>
                })
                .collect(),
        )
        .unwrap();
        (pool, calls)
    }

    /// Members that do not promise batch-invariant vectors (Ollama) get a
    /// large batch whole, as before the split.
    #[tokio::test]
    async fn a_pool_of_batch_dependent_members_does_not_split() {
        let (pool, calls) = echo_pool(false);
        let texts: Vec<String> = (0..64).map(|i| i.to_string()).collect();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let out = pool.embed_batch(&refs).await.unwrap();
        assert_eq!(out.len(), 64);
        let used = calls
            .iter()
            .filter(|c| c.load(Ordering::Relaxed) > 0)
            .count();
        assert_eq!(used, 1);
        assert!(!pool.batch_invariant());
    }

    #[tokio::test]
    async fn a_large_batch_is_split_across_every_member_in_order() {
        let (pool, calls) = echo_pool(true);
        let texts: Vec<String> = (0..37).map(|i| i.to_string()).collect();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let out = pool.embed_batch(&refs).await.unwrap();
        // Every text once, in the caller's order.
        let order: Vec<usize> = out.iter().map(|v| v[0] as usize).collect();
        assert_eq!(order, (0..37).collect::<Vec<_>>());
        // Four parts, one per member.
        let mut members: Vec<usize> = out.iter().map(|v| v[1] as usize).collect();
        members.dedup();
        assert_eq!(members.len(), 4, "{members:?}");
        assert!(calls.iter().all(|c| c.load(Ordering::Relaxed) == 1));
    }

    #[tokio::test]
    async fn a_short_batch_goes_to_one_member() {
        let (pool, calls) = echo_pool(true);
        let texts: Vec<String> = (0..(2 * SPLIT_MIN_PER_MEMBER - 1))
            .map(|i| i.to_string())
            .collect();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let out = pool.embed_batch(&refs).await.unwrap();
        assert_eq!(out.len(), refs.len());
        let used = calls
            .iter()
            .filter(|c| c.load(Ordering::Relaxed) > 0)
            .count();
        assert_eq!(used, 1);
    }

    #[test]
    fn split_parts_needs_enough_texts_per_member() {
        assert_eq!(split_parts(7, 4), 0);
        assert_eq!(split_parts(15, 4), 1);
        assert_eq!(split_parts(16, 4), 2);
        assert_eq!(split_parts(64, 4), 4);
        assert_eq!(split_parts(64, 2), 2);
    }
}
