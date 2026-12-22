# Installation

## Prerequisites

- **A recent stable Rust toolchain** to build from source. Get it from <https://rustup.rs>.
- Network access on first use, to download the models. The default embedding
  model is about 33 MB. The reranker (about 37 MB) and the T5 title model
  (about 77 MB) are also on by default. After that, EngramDB works offline.
  EngramDB checks the SHA-256 of each built-in model file it downloads
  itself (the default embedding, T5, NLI and reranker models). A file that
  does not match is not loaded, and `engramdb doctor` names it; delete it
  from the model cache to download it again.

### Platform support

EngramDB runs every local model (embeddings, NLI, the reranker and T5 titles)
on its own inference engine (`crates/engram-burn`). Nothing else is installed
or linked, on any platform: Linux, macOS (Apple Silicon and Intel) and
Windows all use the same build. The engine picks the fastest kernels the CPU
supports when it starts (AMX, AVX-512 VNNI, AVX2 or the portable baseline on
x86-64; NEON on ARM). The choice changes speed, never results.

Versions 0.9 and earlier loaded ONNX Runtime instead. If you installed it
only for EngramDB (`brew install onnxruntime`, `scoop install onnxruntime`, or
a `libonnxruntime` package), you can uninstall it. A store embedded with the
default model keeps its vectors: the engine records the same model id
(`onnx/all-MiniLM-L12-v2-u8`), so no reindex is needed. A store that used one of the removed embedding providers (the
`*-int8`, `all-minilm-l12-fp32` and quantized 1024-dimension providers) has
embeddings disabled until you choose a supported provider and run
`engramdb reindex --embeddings-only`.

## Install

### From the GitHub repository

```bash
cargo install --locked --git https://github.com/egeapak/engramdb engram-cli
```

The package is `engram-cli`; the binary it installs is `engramdb`. The package
name is required, because the repository holds other packages that also have
binaries. This builds with default features (`ollama` enabled). The binary
lands in `~/.cargo/bin/engramdb`.

### With a package manager

```bash
brew install egeapak/tap/engramdb     # macOS / Linuxbrew
```

The Homebrew formula can be behind the newest release. Compare
`engramdb --version` with the
[releases](https://github.com/egeapak/engramdb/releases), and use a release
archive when you need the newest one. The formula for 0.9 and older also
installs ONNX Runtime; from 0.10 on there is nothing else to install. If you
come from 0.10 or older, open every project once with 0.11 before you install
0.12 (see the [0.12.0 release notes](../release-notes-0.12.0.md)).

There is no published Scoop package yet. On Windows, use a release archive or
`cargo install`.

### From a release archive

Each [GitHub release](https://github.com/egeapak/engramdb/releases) has one
archive per platform, each holding the `engramdb` binary only:

| Platform | Archive |
|---|---|
| macOS, Apple Silicon | `engramdb-aarch64-apple-darwin.tar.gz` |
| macOS, Intel | `engramdb-x86_64-apple-darwin.tar.gz` |
| Linux, x86-64 (glibc 2.39 or later) | `engramdb-x86_64-unknown-linux-gnu.tar.gz` |
| Linux, ARM64 (glibc 2.39 or later) | `engramdb-aarch64-unknown-linux-gnu.tar.gz` |
| Windows, x86-64 | `engramdb-x86_64-pc-windows-msvc.zip` |

Each archive has a `.sha256` file beside it. To check that an archive was
built by the release workflow, run
`gh attestation verify <archive> --repo egeapak/engramdb`.

### Docker (the network server)

A container image of the network server (`engramdb serve --listen`) is
published for amd64 and arm64 as `ghcr.io/egeapak/engramdb`. See
[Running a server](./server.md).

### Build from a local checkout

```bash
git clone https://github.com/egeapak/engramdb
cd engramdb
cargo build --release
# binary at target/release/engramdb
```

To install your local build onto your `PATH`:

```bash
cargo install --locked --path crates/engram-cli
```

### Feature flags

| Flag | Default | What it does |
|------|---------|--------------|
| `burn` | **on** | The local models (embeddings, NLI, reranker, T5 titles) on EngramDB's own engine (`crates/engram-burn`). Without it, embeddings use Ollama and NLI, reranking and T5 titles are not available. See [embeddings.md](./embeddings.md#backends). |
| `ollama` | **on** | Adds the Ollama embedding backend (uses `reqwest`). To build without it: `cargo install --locked --git https://github.com/egeapak/engramdb engram-cli --no-default-features --features burn`. |

## Verify

```bash
engramdb --version
engramdb doctor
```

`doctor` reports the embedding backend, model cache path, daemon reachability, and platform paths. Missing-model warnings before your first store are normal — models download on first use.

## What gets installed where

EngramDB writes to platform-standard locations via the `dirs` crate. Each respects an environment-variable override:

| Purpose | macOS | Linux | Env override |
|---------|-------|-------|--------------|
| Models (embeddings, NLI, reranker) | `~/Library/Caches/engramdb/models/` | `~/.cache/engramdb/models/` | `ENGRAMDB_MODEL_CACHE_DIR` |
| Global config (`registry.json`, `config.toml` with `[daemon]`) | `~/Library/Application Support/engramdb/` | `~/.config/engramdb/` | `ENGRAMDB_CONFIG_DIR` |
| Global data (personal memories, vector indexes, transcript copies) | `~/Library/Application Support/engramdb/` | `~/.local/share/engramdb/` | `ENGRAMDB_DATA_DIR` |
| Daemon folder (socket, lock, log) | `~/Library/Caches/engramdb/daemon/` | `$XDG_RUNTIME_DIR/engramdb/` (else `~/.cache/engramdb/daemon/`); a named pipe (`\\.\pipe\engramdb-<hash>`) on Windows | `ENGRAMDB_DAEMON_SOCKET` |

Per-project state lives in `<project>/.engramdb/`. The vector index and personal-visibility memories live under `<global_data_dir>/projects/<project_id>/`. See [projects-and-worktrees.md](./projects-and-worktrees.md) for the full layout.

## Uninstall

```bash
cargo uninstall engram-cli
# Optionally also remove all data:
rm -rf ~/.local/share/engramdb ~/.config/engramdb ~/.cache/engramdb   # Linux
rm -rf "$HOME/Library/Application Support/engramdb" "$HOME/Library/Caches/engramdb"   # macOS
```

Per-project `.engramdb/` directories are not touched — remove them manually.
