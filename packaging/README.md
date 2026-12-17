# Packaging

Status: the Scoop manifests in `scoop/` are templates. No bucket is published.

Package definitions for distributing EngramDB. They are kept in-tree so they
are versioned next to the code, but they are **not** consumed by any build:
publishing means copying them into a Scoop bucket and filling in the release
hashes.

The **Homebrew formula lives in a separate tap repo**, not here.

## No runtime dependency

Since 0.10 EngramDB runs every local model (embeddings, NLI, the reranker and
T5 titles) on its own inference engine (`crates/engram-burn`). The binary needs
no ONNX Runtime or other shared library at run time, so no package declares
one. Packages for 0.9 and earlier declared `onnxruntime` as a dependency
(Homebrew `depends_on "onnxruntime"`, Scoop `"depends": "onnxruntime"`); remove
that line when you update a package to 0.10. A user who installed the runtime only for
EngramDB can uninstall it.

The models are downloaded on first use into the model cache, exactly as
before; no package ships them.

## Publishing checklist

1. Tag a release so the archives exist.
2. Scoop: copy `scoop/*.json` into the bucket, update `version` and the `hash`
   of every architecture (`scoop hash <url>`).
3. Homebrew: update the formula in the tap repo (`url` + `sha256` for the source
   tarball). Build with default features.
4. Verify each one loads its models rather than falling back to keyword
   search:

   ```
   engramdb doctor          # the "Embedding model" check must pass
   ```

5. Docker, **first tagged release only**: the `docker-publish` job creates
   the `ghcr.io/<owner>/engramdb` package, and GitHub creates a new package
   **private**. Until it is made public, `docker pull ghcr.io/egeapak/engramdb`
   and the compose file fail with `denied` for everyone else. Make it public
   once: GitHub → your profile → Packages → `engramdb` → Package settings →
   Danger Zone → Change visibility → Public. Then check from a machine that is
   not logged in to ghcr.io:

   ```
   docker logout ghcr.io; docker pull ghcr.io/egeapak/engramdb:latest
   ```

   Later releases push to the same package and keep its visibility.

## Upgrades and the shared daemon

A daemon that keeps running across an upgrade is the previous release's binary,
and it resolves model names with that release's defaults. That is not
cosmetic: the client fingerprints the embedding model it expects, so
`reindex --embeddings-only` re-embeds via the old daemon, stamps the old model
id, and `doctor` immediately reports a mismatch again — running the suggested
command can never converge. This happened on 0.8.0 → 0.9.0, where the embedding
default moved from all-MiniLM-L6 to L12.

Clients handle this themselves as of protocol 4: `Ping` returns the daemon's
crate version, and a daemon older than the client is asked to shut down so a
current one replaces it. **No package manager post-install step is needed**,
which is what makes it work for `cargo install` and manual downloads too —
Homebrew has no post-install hook for binary-only formulae anyway.

Bump `PROTOCOL_VERSION` when a release changes a model default, even if the
wire format is untouched; it is the explicit lever for evicting stale daemons.
To force it by hand:

```
engramdb daemon restart
```
