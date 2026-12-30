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
   - **Never have more than one tag waiting.** Releases run one after the
     other, and GitHub keeps only one waiting run: a third tag cancels the
     release that waits. Push a tag only when at most one release is running
     and none is waiting. To restore a cancelled release, run it again from the
     Actions page.
   - **Before the v0.11.0 tag, run the upgrade test through 0.11 by hand.** CI
     has never run it (it is skipped until v0.11.0 is published) and runs it on
     every pull request afterwards. In a 0.12 checkout, with the models staged
     (`.claude/CLAUDE.md`):

     ```
     ENGRAMDB_UPGRADE_FROM=<0.10.0 release binary> \
     ENGRAMDB_UPGRADE_VIA=<engramdb built from the 0.11 branch> \
       cargo nextest run -p engram-cli --run-ignored only \
       -E 'test(a_store_upgraded_through_0_11_keeps_vectors_summaries_and_usage)'
     ```
   - **Push the v0.12.0 tag only after v0.11.0 is published**: its release
     page exists and `docker manifest inspect ghcr.io/egeapak/engramdb:0.11`
     finds the image. The 0.12 release notes, its warnings and
     `docker/compose.yaml` send a user who comes from 0.10 to both.
2. Scoop: copy `scoop/*.json` into the bucket, update `version` and the `hash`
   of every architecture (`scoop hash <url>`).
3. Homebrew: update the formula in the tap repo. See
   [The Homebrew formula](#the-homebrew-formula). Do not skip a release that
   the next one needs for its upgrade: `engramdb` goes to 0.11.0 first, and
   to 0.12.0 only after `engramdb@0.11` exists.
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
6. Which release is "Latest" and what the image tags `latest` and
   `<major>.<minor>` name is decided by version, not by date
   (`.github/scripts/release_channels.py`). A patch of an older version moves
   none of them past a newer one.

## The Homebrew formula

The tap is <https://github.com/egeapak/homebrew-tap>, the formula
`Formula/engramdb.rb`. It installs the release archives, so it needs one
`url` and one `sha256` for each of the four platforms, not the source tarball.

The formula there is 0.11.0. **The steps that moved it from 0.9.0:**

1. Get the hashes:

   ```
   gh release download v0.11.0 -R egeapak/engramdb -p 'engramdb-*.tar.gz.sha256' -O -
   ```

2. Replace the formula with the one below. Against the 0.9.0 formula it drops
   `depends_on "onnxruntime"` (nothing uses it since 0.10), allows ARM Linux
   (an archive exists since 0.10.0), and has a new `test do`: the old one looks
   for "ONNX Runtime" in the output of `doctor`, which 0.10 and later do not
   print. Write the version into the four URLs and add no `version` line:
   Homebrew reads it from the URL, and `brew audit` rejects a second copy.
3. Check it: `brew install --build-from-source ./Formula/engramdb.rb`,
   `brew test engramdb`, `brew audit --strict engramdb`, then commit.

```ruby
class Engramdb < Formula
  desc "Project-scoped persistent memory store for coding agents"
  homepage "https://github.com/egeapak/engramdb"
  license "MIT"

  on_macos do
    on_arm do
      url "https://github.com/egeapak/engramdb/releases/download/v0.11.0/engramdb-aarch64-apple-darwin.tar.gz"
      sha256 "<hash>"
    end
    on_intel do
      url "https://github.com/egeapak/engramdb/releases/download/v0.11.0/engramdb-x86_64-apple-darwin.tar.gz"
      sha256 "<hash>"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/egeapak/engramdb/releases/download/v0.11.0/engramdb-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "<hash>"
    end
    on_intel do
      url "https://github.com/egeapak/engramdb/releases/download/v0.11.0/engramdb-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "<hash>"
    end
  end

  def install
    bin.install "engramdb"
    # Ad-hoc signature: an arm64 Mac does not start an unsigned binary.
    system "codesign", "--force", "--sign", "-", bin/"engramdb" if OS.mac?
  end

  def caveats
    <<~EOS
      Set up Claude Code:      engramdb setup --global
      Start in a project:      engramdb init
      Check the installation:  engramdb doctor
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/engramdb --version")
    # No model is downloaded: the memory is stored without a vector.
    ENV["ENGRAMDB_OFFLINE"] = "1"
    ENV["ENGRAMDB_IN_PROCESS"] = "1"
    system bin/"engramdb", "init"
    system bin/"engramdb", "add", "-t", "decision", "-s", "Brewed", "-c", "Installed with Homebrew."
    assert_match "Brewed", shell_output("#{bin}/engramdb list")
  end
end
```

**Before `engramdb` moves to 0.12.0:** add the 0.11.0 formula as
`Formula/engramdb@0.11.rb`, with the class name `EngramdbAT011` and the line
`keg_only "it is only needed to upgrade from EngramDB 0.10 or older"`. Do not
use `keg_only :versioned_formula`: Homebrew links such a formula when no other
version is installed, and `engramdb` then cannot link its own binary (the tap's
CI stays green and skips the test of `engramdb`). A store that 0.11 never
opened loses its vectors, curated conversation summaries and usage counts in
0.12, and this is how a Homebrew user who comes from 0.10 or older gets 0.11.
Leave `engramdb` at 0.11.0 for a while, then set the four URLs and hashes of
0.12.0, and add to its `caveats`:

```
Coming from 0.10 or older? Open every project once with 0.11 first:
  brew install egeapak/tap/engramdb@0.11
  cd <project> && $(brew --prefix engramdb@0.11)/bin/engramdb doctor
  $(brew --prefix engramdb@0.11)/bin/engramdb doctor --global
```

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
