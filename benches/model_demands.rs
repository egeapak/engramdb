//! What reading the trained-model manifest costs provider resolution.
//!
//! `model_demands` (the daemon's per-request key computation, reached here
//! through the public `ops::provider_cache_key`) asks
//! `engram_models::custom::active_custom_model` once per role it keys
//! (embedding, NLI, reranker), so the daemon request path now pays:
//!
//! - **no manifest** (every user who never ran `engramdb train activate`):
//!   resolving the data dir and one failed `stat` per role;
//! - **manifest present, nothing active for the role**: one `stat` of the
//!   manifest per role (the parse is memoized per manifest stamp);
//! - **manifest with an active model**: that, plus one `stat` of the role's
//!   load-failure record.
//!
//! Arms (the same config, reranker on, NLI off):
//!
//! | arm | manifest |
//! |-----|----------|
//! | `model_demands/no_manifest` | none |
//! | `model_demands/manifest_inactive` | present, no role active |
//! | `model_demands/manifest_active` | `embed` and `rerank` active |
//! | `custom_lookup/no_manifest` | one `active_custom_model` call, none |
//!
//! Run with: `cargo bench --bench model_demands`

use std::path::Path;

use criterion::{criterion_group, criterion_main, Criterion};

use engramdb::types::{EmbeddingBackend, EngramConfig};

fn config() -> EngramConfig {
    let mut c = EngramConfig::default();
    c.embeddings.backend = EmbeddingBackend::Burn;
    c.embeddings.provider = "all-minilm".into();
    c.embeddings.dimensions = 384;
    c.rerank.enabled = true;
    c.nli.enabled = false;
    c
}

fn write_manifest(dir: &Path, active: bool) {
    std::fs::create_dir_all(dir.join("v")).unwrap();
    std::fs::write(dir.join("v/model.engw"), b"placeholder").unwrap();
    std::fs::write(dir.join("v/tokenizer.json"), b"{}").unwrap();
    let mut text = String::from("schema_version = 1\n");
    for role in ["embed", "rerank"] {
        let active_line = if active { "active = \"v1\"\n" } else { "" };
        text.push_str(&format!(
            "[roles.{role}]\n{active_line}[[roles.{role}.versions]]\nid = \"v1\"\n\
             base_model = \"minilm\"\nengw_file = \"v/model.engw\"\n\
             tokenizer_file = \"v/tokenizer.json\"\nsha256 = \"{}\"\nhidden_size = 384\n",
            "a".repeat(64)
        ));
    }
    let tmp = dir.join("manifest.tmp");
    std::fs::write(&tmp, text).unwrap();
    std::fs::rename(&tmp, dir.join("manifest.toml")).unwrap();
}

fn bench(c: &mut Criterion) {
    engram_test_support::arm();
    let dir = engram_models::custom::custom_models_dir().unwrap();
    let config = config();
    let key = || engramdb::ops::provider_cache_key(&config, None, 4);

    let _ = std::fs::remove_dir_all(&dir);
    assert!(!key().contains("Some("), "no manifest: built-in keys");
    let mut g = c.benchmark_group("model_demands");
    g.bench_function("no_manifest", |b| b.iter(key));

    write_manifest(&dir, false);
    assert!(!key().contains("Some("));
    g.bench_function("manifest_inactive", |b| b.iter(key));

    write_manifest(&dir, true);
    assert!(key().contains("engw/custom/minilm@aaaaaaaa"), "{}", key());
    g.bench_function("manifest_active", |b| b.iter(key));
    g.finish();

    let _ = std::fs::remove_dir_all(&dir);
    c.bench_function("custom_lookup/no_manifest", |b| {
        b.iter(|| engram_models::custom::active_custom_model("embed"))
    });
}

criterion_group!(benches, bench);
criterion_main!(benches);
