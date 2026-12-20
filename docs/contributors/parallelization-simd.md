# Parallelization and SIMD

> **Since 0.10 EngramDB runs no ONNX Runtime.** Every local model runs on
> `crates/engram-burn` (see [burn-inference.md](./burn-inference.md)), and
> the providers it does not run were removed. The measurements below were
> taken on ONNX Runtime and are kept as a record; names such as `fastembed`,
> `ort` or `onnx.rs` refer to code that no longer exists.

A survey of EngramDB's CPU-bound bulk paths, what each one costs, and which
ones were worth parallelizing. Everything here is measured;
`benches/parallel_simd.rs` is the harness and re-running it reproduces the
numbers.

```
cargo bench --bench parallel_simd
```

Numbers below: 4-core Intel Xeon @ 2.80GHz (AVX-512 capable), `profile.bench`,
rayon's default pool (4 threads). Treat the ratios as the result, not the
absolute times — `profile.bench` tracks `[profile.release]`'s `opt-level`, and
that value has changed twice over this document's life (`2`, then `"z"`, now
`3`), so an absolute figure only means something next to the profile it was
taken at.

> **How this document evolved.** It started by measuring rayon over the bulk
> paths, then claimed the fast dot product was SIMD, then retracted that after
> disassembly showed it was instruction-level parallelism, then established
> that neither survives the release profile — and arrived at explicit
> intrinsics, which do. Then the release profile itself changed, and the
> intrinsics were deleted. The dead ends are kept because each one is a trap
> someone will otherwise re-enter.

> ## ⚠️ Read this first: the profile changed
>
> **`[profile.release]` is `opt-level = 3`. It was `"z"` for most of this
> document's life, and large parts of it are written against `"z"`.**
>
> Everything below that reasons about `-Oz` — that auto-vectorization is off,
> that portable SIMD crates cannot be used, that hand-written `std::arch`
> intrinsics are the only way to get vector instructions into the binary — was
> true and is now history. It is kept because the measurements are real and the
> reasoning is reusable, not because it describes the build you have.
>
> What is true today:
>
> - `ops::compress::dot_unit` is [`fearless_simd`](https://github.com/linebender/fearless_simd),
>   one generic kernel, no `#[cfg(target_arch)]`, **no `unsafe`**. That was
>   the last `unsafe` in EngramDB's own logic; the only production `unsafe`
>   left in the workspace is the `dlopen` in `engram-onnx`, which is
>   irreducible.
> - It is *faster* than the four hand-written backends it replaced (1.02×), not
>   merely competitive.
> - The binary is **+91% larger** (58.60 -> 111.96 MiB) and takes about twice
>   as long to build. That was the price, measured, and it was paid knowingly.
>
> Start at [Adopting fearless_simd](#adopting-fearless_simd-and-raising-opt-level).

## Summary

| Path | Where | Before | After | Speedup |
|---|---|---|---|---|
| Single cosine, 384-dim, **in a release build** | `ops::compress::consolidation_pass` | 1126 ns | 55 ns | **20×** (no threads) |
| Pairwise cosine, 500 observations (bench profile) | same | 62.9 ms | 4.25 ms | **14.8×** |
| Memory-file parse, 5,000 | `MemoryStore::{reindex_dir, get_batch}` | 101.8 ms | 28.4 ms | **3.6×** |
| Keyword-stem derivation, 5,000 | `IndexEntry::from`, query fallback | 85.5 ms | 24.7 ms | **3.5×** |
| Composite scoring, 5,000 rows | `RetrievalEngine` score loops | 3.03 ms | 866 µs | **3.5×** |
| Reindex CPU (parse + stems), 5,000 | `MemoryStore::reindex_dir` | 219 ms | 64.2 ms | **3.4×** |
| Embedding 64 texts | `ops::compress::consolidation_pass` | 511 ms | 208 ms | **2.5×** |
| Reading 256 memories' vectors | `MemoryStore::export_chunks` | 13.48 s | 136 ms | **98.7×** (O(n²)→O(n)) |

## Does rayon give you SIMD?

No. Rayon is thread-level data parallelism: it splits a range across a
work-stealing pool and never affects the instructions in the loop body. Every
row in the table above except the cosine rows is purely rayon over an
already-existing loop body; the cosine rows are a separate story that took
three attempts to get right.

## What the lane trick actually does (a dead end, kept as a warning)

Rust's `f32` addition is IEEE-strict, so a single running sum is a dependency
chain the optimizer may not reassociate — each multiply-add waits on the
previous one, and the CPU's multiple FP units sit idle. Splitting the
accumulator into eight independent chains removes the dependency:

```rust
// one dependency chain: every add waits on the previous
for (x, y) in a.iter().zip(b) { dot += x * y; }

// eight independent chains: the CPU issues them in parallel
let mut lanes = [0.0f32; 8];
for (ac, bc) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
    let ac: &[f32; 8] = ac.try_into().unwrap();
    let bc: &[f32; 8] = bc.try_into().unwrap();
    for l in 0..8 { lanes[l] += ac[l] * bc[l]; }
}
```

`chunks_exact` + `try_into` is load-bearing: it hands LLVM a `&[f32; 8]` whose
length is a compile-time constant, so the bounds checks disappear. The same
unrolling written as `&a[k*8..k*8+8]` measured *slower* than the scalar version
(327 ns vs 314 ns) — the slice has a runtime length and the bounds check stays
in the loop. Both variants are kept in the bench as `cosine_f32_lanes8` (slice
indexing, slow) and `cosine_f32_arr8` (array chunks, fast).

**But the eight chains stay scalar.** Disassembling the generated code settles
what LLVM actually emits for `dot_unit`:

| built at | instructions in `dot_unit` |
|---|---|
| `opt-level = 2` | 22 `addss`, 15 `mulss` — **all scalar**, zero packed |
| `opt-level = 3` | 3 `mulps`, 3 `addps` + scalar tail — genuinely vectorized |
| `opt-level = "z"` | neither: no unrolling, no vectorization |

So at `opt-level = 2` — which is `profile.bench`, i.e. every benchmark number
in this repo — the eight lanes are eight scalar `xmm` registers issued in
parallel. That is instruction-level parallelism. Only `opt-level = 3` turns
them into packed SSE.

This also re-explains the register-pressure result. `cosine_f32_arr8` computes
three quantities (`Σab`, `Σa²`, `Σb²`), so eight accumulators each means 24
live values against sixteen `xmm` registers — it spills, and lands at 314 ns,
indistinguishable from scalar. One accumulator set fits, and reaches 114 ns:

| variant | ns/pair | note |
|---|---|---|
| `f64_scalar` (what the code did) | 496 | widens every `f32` to `f64` |
| `f32_scalar` | 314 | narrower type, still one chain |
| `f32_lanes8` (slice indexing) | 327 | bounds checks block the unroll |
| `f32_arr8` (array chunks) | 314 | unrollable, but 24 accumulators spill |
| `dot_unit` (normalize first) | **114** | one accumulator set, stays in registers |

Getting to one accumulator set is an algorithmic change, not a codegen trick:
L2-normalize each vector once in an O(n) prepass and the O(n²) body is a bare
dot product. That also deletes real work — the old loop recomputed `‖a‖` and
`‖b‖` inside all n(n−1)/2 comparisons even though each vector has exactly one
norm. **Two thirds of the arithmetic was redundant**, and removing it is what
made the remaining third fit in registers.

The same ordering holds on the full pairwise pass, which is what actually runs
— at 500 vectors: 63.4 ms today, 39.8 ms for `f32_arr8`, 14.6 ms once the norms
are hoisted, 4.11 ms with rayon on top.

**None of this is what shipped.** Everything above is measured at
`opt-level = 2`, and the release profile is `opt-level = "z"`, where the
unrolled form is *slower than the naive loop*. The next section is what
actually ended up in the binary.

## The release profile is the whole story

`[profile.release]` sets `opt-level = "z"`, which runs neither the loop
vectorizer nor the unroller. Every arithmetic result in the section above
evaporates there — and the unrolled form is actively *worse* than the naive
loop, because the optimizer that would have cleaned it up is switched off.
Measured at `opt-level = "z"` with the real release profile (`lto = true`,
`codegen-units = 1`), 384-dim pairs:

| form | ns/pair | vs the unrolled version |
|---|---|---|
| plain scalar loop | 461 | **1.6× faster** |
| eight unrolled accumulators | 720 | 1.0× |
| `wide` crate (safe, portable SIMD wrapper) | 384 | 1.9× faster |
| **SSE2 intrinsics** | **65** | **11.0× faster** |
| **AVX2 + FMA intrinsics** | **55** | **13.1× faster** |

Two lessons, and the second is the one that matters.

### Benchmarks lie about this repo

`profile.bench` is `opt-level = 2`; `profile.release` is `opt-level = "z"`.
**Every Criterion number in this repo is measured on a more aggressively
optimized build than the one users run**, and for arithmetic-bound code the
two profiles do not even rank the candidates the same way. Tuning against
`cargo bench` alone produced a change that was 4.4× faster in the benchmark
and 1.6× *slower* in production. Rayon results are unaffected — thread-level
parallelism does not care about `opt-level` — but anything that depends on
codegen must be checked at `-Oz` before it is believed.

### Intrinsics work where auto-vectorization cannot

Auto-vectorization is an optimizer pass, so `-Oz` disables it. Intrinsics are
*semantic*: `_mm256_fmadd_ps` lowers to `vfmadd231ps` regardless of what the
optimizer is doing. That makes explicit SIMD the only way to get vector
arithmetic into a size-optimized build — the exact case where hand-written
SIMD earns its keep, and the opposite of the usual advice.

`ops::compress::dot_unit` therefore dispatches: AVX2+FMA when
`is_x86_feature_detected!` says so, SSE2 otherwise (x86-64 baseline, no
detection needed), NEON on aarch64 (mandatory there), single-accumulator
scalar elsewhere. Verified in the actual stripped release binary:
`dot_unit_avx2` contains `vfmadd231ps` and `vaddps`.

**Cost: 2,968 bytes.** 57,717,584 → 57,720,552 (+0.01%).

### Raising `opt-level` instead — rejected here, adopted later

> **Superseded.** This section rejected raising `opt-level`; the project later
> did it anyway. The measurements stand — the trade really is ~+91% binary for
> ~23% off a reindex — but the conclusion drawn from them was reversed once
> `-Oz` turned out to also be blocking a safe SIMD crate. See
> [Adopting fearless_simd](#adopting-fearless_simd-and-raising-opt-level).

The alternative is to let the auto-vectorizer do it, which means raising
`opt-level` across the whole dependency chain. Both levels were built and
measured end to end (everything else in the profile held fixed; speed is
`reindex --index-only` over a 1,200-memory store, 9 reps, interleaved):

| `opt-level` | binary | vs `"z"` | reindex min | reindex median | build |
|---|---|---|---|---|---|
| `"z"` | 55.04 MiB | — | 154 ms | 160 ms | 19m12s |
| `2` | 105.17 MiB | **+91.1%** | 119 ms | 127 ms | 35m57s |
| `3` | 110.83 MiB | **+101.4%** | 118 ms | 123 ms | 37m43s |

Roughly **double the binary for ~23% off a reindex** — and `3` over `2` buys
~3% more speed for another 5.7 MiB, so `2` is the knee. The binary ships as a
prebuilt artifact (release archives, Homebrew, Scoop) and is spawned per
Claude Code hook invocation, so its size is download and cold-start cost, not
disk.

That is what made this look like a bad trade at the time: the intrinsics got
11–13× on the arithmetic for 3 KB, so the arithmetic did not need `opt-level`.
What the framing missed is that `opt-level` was not only buying arithmetic — it
was also the thing keeping every safe SIMD crate out of the codebase. `2` is
still the knee; it is now the shipped value.

`reindex` improves far less than the microbenchmarks suggest because it is a
*mixed* workload — LanceDB commits, file I/O, allocator traffic — in which
arithmetic-bound code is a small slice.

### Per-package `opt-level` does not survive fat LTO

> **Partly superseded.** This holds for small crates (the two-crate repro, and
> EngramDB's own crates). It does **not** hold for large dependencies: building
> sqlparser, DataFusion, Arrow and most of LanceDB at `"z"` shrinks the release
> binary by 36%. See [Shrinking the LanceDB stack](#shrinking-the-lancedb-stack-per-package-z).

The tempting middle ground is to raise `opt-level` for only the hot crates:

```toml
[profile.release.package.engramdb]
opt-level = 2
```

**This was built, measured, and reverted.** A minimal two-crate reproduction
(`hotlib` at `opt-level = 2`, binary at `"z"`, fat LTO) produces a
**byte-identical binary** — same SHA-256 — to the same build with no override.
`cargo build -v` confirms rustc really is passed `-C opt-level=2`, so the
override is applied and then discarded: the fat-LTO link step re-runs the
pipeline at the top-level profile's `opt-level`. `lto = "thin"` behaves the
same. In the real binary the override changed the size slightly (+1.46%) but
disassembly found no trace of the `opt-level = 2` codegen shape in the hot
function.

Extending it to all seven workspace crates cost **+37.2%** (55.04 → 75.54 MiB)
— LTO inlining monomorphized dependency generics into our crates' codegen
units — for a `reindex` A/B of 196 ms min / 248 ms median baseline vs 192 ms /
201 ms overridden: inside the noise on the minimum.

Reindex would not have moved much regardless: its bulk work is frontmatter
deserialization and Snowball stemming, inside `toml`, `serde_yaml_ng` and
`rust-stemmers`, not in EngramDB's crates.

## Adopting fearless_simd, and raising `opt-level`

`ops::compress::dot_unit` used to be four hand-written backends
(`dot_unit_{sse2,avx2,neon,scalar}`) behind `is_x86_feature_detected!`. It is
now a single generic kernel over
[`fearless_simd`](https://github.com/linebender/fearless_simd) — and with it
went the last `unsafe` in EngramDB's own logic. (The workspace is not
`unsafe`-free: `engram-onnx` still `dlopen`s the ONNX Runtime, which no crate
can do safely, and two tests call `libc::mkfifo`.)

That was only possible because `[profile.release]` moved off `opt-level = "z"`.
The two decisions are one decision: at `-Oz` the crate was 1.3–2.5× *slower*
than the intrinsics (measured in detail below, and kept, because it is the
reason this took two attempts). At `2` or `3` it is ~1.02× *faster*.

The probe is committed at `tools/simd-probe/` — a standalone crate (its own
`[workspace]`, like `fuzz/`) that mirrors `[profile.release]` key-for-key, with
every candidate timed interleaved in one process. `./size.sh` gives the size
axis. Re-checking a future version is one `cargo run --release`.

### The numbers that decided it

384-dim pairs, AVX-512 host, candidates interleaved and scored on their
minimum. "intrinsics dispatch" is the old `dot_unit`, verbatim:

| kernel | `-Oz` | `opt-level = 2` | **`opt-level = 3`** |
|---|---|---|---|
| scalar loop | 441.0 | 442.1 | 445.9 |
| intrinsics dispatch (the old `dot_unit`) | 49.7 | 34.4 | 36.3 |
| fearless_simd, 1 accumulator | 373.0 | 53.0 | 53.3 |
| fearless_simd, 2 accumulators | 317.0 | 38.2 | 38.6 |
| **fearless_simd, 4 accumulators (shipped)** | 184.9 | 33.7 | **34.3** |

Three results in that table are worth stating outright.

**Four accumulators, not two.** Two is the obvious choice — it is what the
hand-written backends did — and it left ~10% on the table. A 512-bit `mul_add`
has enough latency that two dependency chains do not fill the pipeline. Going
to four is the entire difference between 0.90× of the intrinsics and 1.02×. It
cost one line and would never have been found by reasoning about it.

**`opt-level` is the win; the crate is free.** Of the 49.7 → 33.7 ns, almost
all of it (49.7 → 34.4) is the profile change, which the intrinsics would have
got too. fearless_simd's contribution is the last 2% — and deleting four
backends and the `unsafe` in them. Sell it as maintainability that costs
nothing, not as a speedup.

Confirmed in the shipped profile rather than inferred from the benchmark:
the AVX-512 monomorphisation emits `vfmadd231ps` on `zmm` and the AVX2 one
on `ymm`, two accumulators per issue, with `vaddps` folding them at the end.

**The kernel cannot tell `2` from `3`** (33.7 vs 34.3 ns, inside the noise).
That is a fact about the kernel, not about the profile — see
[`2` vs `3`](#2-vs-3-the-kernel-is-the-wrong-place-to-ask) below, where the
*workload* turns out to disagree.

### The scalar loop never vectorizes, at any `opt-level`

Note row one: 441 ns at `-Oz`, 442 at `2`, 446 at `3`. Raising `opt-level` does
**not** make a plain `f32` dot product vectorize, because IEEE addition is not
associative and LLVM will not reassociate the accumulator without fast-math.
That is why this kernel is explicitly SIMD rather than a tidy loop, and it is
unchanged by the profile move. `-Oz` was never the reason explicit SIMD was
needed here; it was only the reason it had to be *unsafe* explicit SIMD.

### Getting the API right — two mistakes worth not repeating

**The loop shape is `opt-level`-dependent, and reverses.** The crate's
documented idiom is zipping two `chunks_exact` iterators (its `sigmoid.rs`
example). Hand-rolled `&a[i..i + w]` indexing measured **much better at `-Oz`**
(75 vs 317 ns) and **worse at `2`** (49.8 vs 38.2). Had the API been evaluated
only at `-Oz`, the idiomatic form — the one that wins in production — would
have been discarded as hopeless.

**Do not force a level with `Token::assume_supported()`.** It hands over a
proof token but does *not* enable the target feature on the calling function,
so the body compiles for the baseline and you measure emulation. That route
reported AVX2 ~12× slower than the same kernel through `dispatch!`. The
supported knob is `--cfg disable_dispatch_*` at build time.

### What v0.7.0 did not have, and what 1.0 changed

- ~~**No horizontal sum.**~~ **Fixed in 1.0.** 0.7.0 had no `reduce_sum`, and
  `SimdSplit` was not among `S::f32s`' trait bounds, so a log-depth lane fold
  could not even be *written* generically, and every kernel ended in a scalar
  walk over N lanes. 1.0 adds `reduce_sum`: an in-register halving fold in a
  fixed order that is identical on every backend for a given lane count.
  `dot_unit_kernel` uses it. Measured at 384 dims in the probe, interleaved
  against the old lane walk before switching: equal to 1% faster on AVX2,
  1–4% faster on SSE4.2. The fold runs
  once per call, so the gain grows as the dimension shrinks.
- **No runtime way down a level through `dispatch!`.** `dispatch!` normalises
  *up* to the best the CPU has (`Level::__dispatch_target`). This is unchanged
  in 1.0 and has a real testing consequence, below.

1.0 also renamed `SimdBase::N` to `LEN` (matching `std::simd`), and fixed a
possible `dispatch!` panic under custom x86 target-feature configurations
(`adx` was missing from the AVX-512 checks). Neither the MSRV (1.89) nor the
dependency count changed.

### The AVX-512 downgrade: offered, measured, not used

`examples/disable_avx2_for_one_function.rs` exists for the case where "a
specific instruction set regresses performance", and downgrading AVX-512 →
AVX2 for this kernel looked indicated: at `-Oz` the AVX-512 level did 32 floats
per iteration for the same time AVX2 took over 16.

It was implemented (`dot_no512` in the probe) and measured: **37.3 ns against
38.2 without it at `opt-level = 2` — inside the noise.** Not shipped.

An earlier revision of this document explained that `-Oz` result as 512-bit
frequency licensing. **That was speculation and it was wrong.** The real cause
is that at `-Oz` the loop is bound by per-element overhead — bounds checks and
an un-inlined wrapper — so vector *width* buys nothing at any level; per float
all three levels cost the same 0.19 ns. Once the optimizer is on and that
overhead is gone, AVX-512 is fine. The lesson is the general one: a mechanism
you did not verify is a guess, and this document should not have stated it as
fact.

### aarch64: no hardware, but not nothing

The NEON backend was deleted with the rest, and every CI runner and dev box
here is x86-64, so "did Apple Silicon regress?" had no obvious way to be
answered. Two things can be established off-host, and `./aarch64.sh` in the
probe does both (cross-compile + QEMU + `llvm-mca`; needs `qemu-user-static`,
`gcc-aarch64-linux-gnu`, `llvm`, and the `aarch64-unknown-linux-gnu` target).

**Correctness, exactly.** QEMU user-mode is an architectural emulator — the
arithmetic it performs is the arithmetic the hardware performs. `Level::Neon`
is selected, and the shipped kernel and the deleted NEON backend both agree
with a scalar reference across 23 lengths × 8 seeds, worst absolute error
9.537e-7 against a 1e-5 tolerance.

**Throughput, as a static estimate.** `llvm-mca` models a named core's pipeline
and reports cycles for a loop body; Apple M1 is one of the cores it models. The
two hot loops, extracted from the cross-compiled binary:

| core | NEON intrinsics (deleted) | fearless_simd (ships) | |
|---|---|---|---|
| **apple-m1** | 0.5014 cyc/float | **0.2507** | **2.0×** |
| neoverse-n1 | 0.5013 | 0.2507 | 2.0× |
| cortex-a72 | 0.6270 | 0.5636 | 1.11× |

Both loops come out at ~4 cycles per iteration on M1 and N1 — but the new one
does 16 floats per iteration against the old one's 8, because four accumulators
fill the pipeline where two left it idle. Same effect as on x86, and it is the
whole margin. On cortex-a72, a narrower older core, the loop is
throughput-bound rather than latency-bound and the advantage mostly disappears.

Worth noting separately: at `opt-level = 3` the kernel **inlines** on aarch64 —
four `fmla` sit directly in `dot_fearless` with no `bl vectorize_neon`. At
`-Oz` it did not, and that out-of-line wrapper was the single biggest reason
the crate lost there. The disassembly is the evidence that the profile change
fixed it on ARM too, not only on x86.

**What this is not: a wall-clock benchmark.** QEMU timings are meaningless (it
translates to x86), and `llvm-mca` assumes a perfect front end — no cache
misses, no branch mispredicts — and models steady state only. Apple does not
publish full pipeline details, so LLVM's M1 model is itself an approximation.
Treat the *ratio* as the result and ignore the absolutes. **A measurement on
real silicon supersedes all of this the moment anyone has a Mac to hand**; the
claim being made here is the narrow one, that the NEON path is correct and is
not obviously slower.

### Per-level test coverage had to be rebuilt

The hand-written backends could be called directly, so one test run checked
SSE2, AVX2, NEON and scalar together. `dispatch!` offers no runtime way down,
and every dev box and CI runner has AVX2 or better — so the SSE2 kernel, which
is what every pre-Haswell CPU and every AVX2-masking VM executes, would have
been compiled, shipped, and never once executed.

The `simd-levels` CI job restores the guarantee by rebuilding the arithmetic
tests under each `--cfg disable_dispatch_*` combination. **This is not
optional bookkeeping** — it is the only thing standing between a green suite
and an untested kernel on the CPUs least likely to be in front of a developer.

### `2` vs `3`: the kernel is the wrong place to ask

The dot product cannot distinguish them — 33.7 ns at `2` against 34.3 at `3`,
inside the run-to-run spread. On that evidence `2` was chosen, and an earlier
revision of this document justified it with a borrowed figure: that `3` bought
"~3% more speed for another 5.7 MiB".

**Both halves of that were wrong**, and the whole-program measurement is what
showed it. Three binaries, one commit, one machine, `reindex --index-only` over
a 1,200-memory store, interleaved round-robin and scored on the minimum of 15:

| build | binary | min | vs `"z"` |
|---|---|---|---|
| `"z"` + intrinsics | 61,442,928 (58.60 MiB) | 153 ms | — |
| `opt-level = 2` | 112,087,952 (106.90 MiB) | 143 ms | +82% size, −7% time |
| **`opt-level = 3` (ships)** | **117,397,488 (111.96 MiB)** | **136 ms** | +91% size, −11% time |

`3` over `2` is **~5% faster for ~4.7% more binary** — close to 1:1, and an
easy call once the +82% step has been taken. The old claim had it as 3% for
5.7 MiB, i.e. a clearly bad trade.

The reason the microbenchmark misleads is worth internalising, because it is
the same shape as the `-Oz` mistake earlier in this document: **`reindex` is
not arithmetic-bound.** Its time goes to TOML frontmatter deserialization and
Snowball stemming, and those are exactly the code `3` helps and the dot product
is not. Tuning the profile on the kernel measures the one part of the workload
that had already been hand-optimised into insensitivity.

This also retired the `[profile.release.package.*]` block. Fourteen crates were
pinned to `opt-level = 3` back when the profile was `"z"`; with the profile at
`3` every entry named the value it already had.

That removal was predicted to be byte-identical and **was not** — worth
recording, because the prediction was the same kind of unverified reasoning
this document keeps having to retract. The binary is 7,264 bytes *smaller*, and
`.text` alone accounts for 6,720 of it, so codegen genuinely differs though no
crate's `opt-level` did. The likeliest cause is fat-LTO module ordering
shifting inlining decisions, since a per-package profile feeds cargo's crate
metadata hash — but that is a hypothesis, not a finding. Speed is unaffected
(138–140 ms either way) and the size moved the right way, so it was left there.

### Size — what this actually cost

Two scales. The kernel itself is noise; the profile change is the bill.

**The kernel.** `.text` bytes added over a plain scalar loop, from `size.sh`
(differencing three minimal single-kernel binaries so std and formatting
cancel; the fearless case carries the same four-accumulator body that ships):

| | intrinsics | fearless_simd |
|---|---|---|
| `"z"` (old profile) | +2,088 | +4,520 |
| `2` | +2,163 | +6,259 |
| **`3` (ships)** | +2,163 | **+6,211** |

fearless_simd is never the smaller option — `dispatch!` emits a copy of the
kernel per SIMD level where the hand-written code emitted two — and four
accumulators cost ~900 bytes over two. At ~4 KB more than the intrinsics on a
100 MB binary this does not register.

**The profile.** This is the real number, and it is large. Same commit range,
same machine, same toolchain, both `cargo build --release`:

| | binary | build |
|---|---|---|
| intrinsics, `opt-level = "z"` | 61,442,928 (58.60 MiB) | 17m13s |
| **fearless_simd, `opt-level = 3`** | **117,397,488 (111.96 MiB)** | 34m43s |
| | **+91.0%** | **+102%** |

The binary ships as a prebuilt artifact (release archives, Homebrew, Scoop) and
is spawned per Claude Code hook invocation, so this is download and cold-start
cost, not disk. It was accepted deliberately.

Note the earlier section quotes a `-Oz` baseline of 57,717,584 bytes. That
baseline is **6.5% stale** — the tree gained harvest and `projects discover`
between that measurement and this one — so any percentage computed against it
is measuring partly unrelated growth. Old absolute byte counts in this document
should be treated as of-their-time; only the ratios carry, and only when both
halves were measured together.

### Shrinking the LanceDB stack: per-package `"z"`

`cargo bloat` on the `3` build put most of the growth in the LanceDB stack
(sqlparser 1.6 → 8.9 MiB; lance / datafusion / arrow / sqlparser together
25.4 → 53.6 MiB of `.text`) and in standard-library generics instantiated by
those crates. `std` itself cannot be targeted; it shrinks only when its
callers are built for size. So `[profile.release.package.*]` sets
`opt-level = "z"` for those crates. Linux x86-64, one commit, stripped:

| build | binary | gzipped | vector query min / median |
|---|---|---|---|
| all `3` | 123.2 MiB | 46.8 MiB | 198 / 225 ms |
| `"z"`: sqlparser, datafusion-\*, arrow-\* | 95.0 MiB | 37.5 MiB | within noise |
| `"z"`: also every lance-\* and lancedb | 74.6 MiB | 29.5 MiB | 204 / 229 ms (2–3% slower) |
| **`"z"`: as above, but `lance-linalg` and `lance-index` at `3` (ships)** | **78.6 MiB** | **31.0 MiB** | **194 / 226 ms** |
| all `"z"` | 60.5 MiB | 23.9 MiB | 219 / 253 ms |

Vector queries: 1,200 memories with vectors, queries embedded by one shared
daemon so each process times only its own LanceDB work, 120 interleaved runs.
`reindex --index-only`, `query --mode filter`, `list` and start-up measured
the same for the shipped build and all `3` (25 interleaved rounds, noise about
±5%).

`lance-linalg` holds the vector-distance kernels and `lance-index` the index
search; at `"z"` they are what made vector queries slower.

## Why not just use `fastembed::similarity`?

Reasonable question — `fastembed` is already in the tree and exports
`similarity::{dot, cosine_similarity, top_k}`. Three reasons, in order of how
decisive they are.

**1. It would not compile in every supported configuration.** `fastembed` is an
*optional* dependency of `engram-models`, gated behind the `onnxruntime`
feature, and the core `engramdb` crate deliberately carries no `fastembed`
dependency at all (see the layering rules in `.claude/CLAUDE.md`).
`consolidation_pass` lives in the core and must keep working under
`--no-default-features --features ollama`, where `fastembed` is not built. So a
`#[cfg]`-gated fallback would be needed regardless — meaning we would be
maintaining our own implementation *anyway*, plus a second code path.

**2. It is the shape we started from.** Its cosine is:

```rust
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()          // one dependency chain
}
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let na = dot(a, a).sqrt();                          // recomputed per call
    let nb = dot(b, b).sqrt();                          // recomputed per call
    if na == 0.0 || nb == 0.0 { return 0.0; }
    dot(a, b) / (na * nb)
}
```

Three `dot` calls per comparison, with both norms recomputed every time. In an
O(n²) loop where each vector has exactly one norm, that is the same 3×
redundancy `ops::compress::cosine` had before this work — and the single
accumulator chain does not vectorize at `-Oz`.

**3. Measured, at `opt-level = "z"`, 384-dim, identical results:**

| | ns/pair |
|---|---|
| `fastembed::similarity::cosine_similarity` | 1358 |
| ours, SSE2 | 68 |
| ours, AVX2 + FMA | **51** |

Adopting it would be a **26× regression** on this path. Nothing is wrong with
fastembed's version — it is a correct, readable convenience helper for scoring
a handful of candidates, which is what its `top_k` doc example does. It is just
not built for an all-pairs loop, and neither was ours until it was measured.

## Why not let LanceDB do the distance math?

LanceDB is already in the tree, already stores these vectors, and has tuned
SIMD distance kernels. For the query path it *is* what does the work — nothing
here reimplements vector search.

It is the wrong tool for `consolidation_pass` specifically:

- **Shape.** LanceDB answers "top-k nearest to *this* vector" over a large
  persisted index. The pass needs the full pairwise graph over ≤ 500 in-memory
  vectors. Getting that from LanceDB means ~500 separate searches, each paying
  query planning and I/O, against 125k dot products at ~51 ns ≈ 6 ms in-process.
- **Metric.** The chunks table uses LanceDB's default **L2** distance — nothing
  configures `DistanceType::Cosine` — which is why `backend::lance::memories` converts with
  `1.0 / (1.0 + distance)`. That is a monotone transform of L2, not cosine, so
  it is not interchangeable with the `[epistemic] consolidation_similarity`
  threshold users configure.

## Reading stored vectors instead of re-embedding

`consolidation_pass` calls `embed_text` on `summary + content` for every
observation — re-deriving vectors for memories that were **already embedded on
the write path** and are sitting in the chunks table. Reading them back should
obviously be cheaper than running a transformer. It was not, and finding out
why turned up a genuine O(n²).

### The per-memory read was quadratic

`MemoryStore::export_chunks` → `LanceIndex::chunks_for_memory` filters the
chunks table by `memory_id`. Every call re-opens the dataset (re-reading a
manifest whose fragment list grows with the table), builds its own query plan,
and scans. In a loop that is O(n²):

| n | per-memory loop | **per memory** |
|---|---|---|
| 16 | 91.1 ms | 5.69 ms |
| 32 | 298.9 ms | 9.34 ms |
| 64 | 922.3 ms | 14.4 ms |
| 128 | 3.477 s | 27.2 ms |
| 256 | 13.476 s | 52.6 ms |

Per-memory cost doubles on every doubling of n. Small samples are the cheap way
to see this — the shape is unmistakable by n=256, and confirming it at n=500
costs 65 s per sample.

### An index is *not* the fix

The obvious response is a scalar index on `chunks.memory_id`. It does not fix
this, and it is worth being precise about why: an index removes the row-filter
term only. It cannot remove the per-call table open, manifest read, or query
plan — and in a write-then-read pass it is stale for exactly the rows just
written, since LanceDB scans fragments added after the last `optimize` without
it. The shape stays `N × O(N)`.

### Batching is the fix

`LanceIndex::chunks_for_memories` collapses N opens/plans/scans into one (per
500-id sub-batch, matching `delete_chunks_batch`'s existing predicate bound).
That holds regardless of index state or fragmentation:

| n | per-memory | batched | speedup | per-memory cost: loop → batched |
|---|---|---|---|---|
| 16 | 91.1 ms | 7.73 ms | 11.8× | 5.69 ms → **0.48 ms** |
| 32 | 298.9 ms | 12.73 ms | 23.5× | 9.34 ms → **0.40 ms** |
| 64 | 922.3 ms | 25.81 ms | 35.7× | 14.4 ms → **0.40 ms** |
| 128 | 3.477 s | 57.36 ms | 60.6× | 27.2 ms → **0.45 ms** |
| 256 | 13.476 s | 136.5 ms | 98.7× | 52.6 ms → **0.53 ms** |

The last column is the result: **flat**. O(n²) → O(n), so the speedup grows
without bound rather than being a constant factor.

A BTree index on `chunks.memory_id` is still worth having and is now built
best-effort in `optimize()` — but for the lookups that are genuinely single-id
(`has_chunks`, `delete_chunks`, `vector_search`'s `restrict_to` prefilter), not
as the answer to the loop. BTree rather than Bitmap because `memory_id` has one
distinct value per memory; no schema-version bump, since an index adds no
column.

### So: read, or re-embed?

With the batch read in place, reading finally wins as expected — at n=64,
25.8 ms against 212 ms to embed the same 64 texts (**8×**), and the gap widens
with n because embedding is strictly linear while the read amortizes.

It is still **not a drop-in**, for reasons that are about behaviour rather than
speed:

| | re-embed (today) | stored chunks |
|---|---|---|
| text | `"{summary} {content}"` as one string | metadata row + content chunks |
| vectors per memory | 1 | 1 + N |
| long memories | **truncated** at the model's token limit | fully covered |
| title / tags | **absent** | included via the metadata row |
| unembedded memories | embedded on demand | absent, would be skipped |

Two of those are strict improvements (truncation, title/tag signal — the latter
is the composition the query path already uses, E1: MRR@10 0.75 → 0.89). One is
a real design decision: clustering needs one similarity per pair, but the
stored form is multi-vector, so the aggregation has to be chosen (max over
chunk pairs, matching query-path aggregation, is the obvious candidate). One is
a regression to handle: memories with no stored vectors drop out of
consolidation unless a fallback embeds them.

Left undone deliberately — it changes which clusters are found, which is a
product decision, not an optimization.

## Other per-item store calls in a loop

The same anti-pattern audited across the workspace. `export_chunks` was not the
worst instance:

| Location | N bounded by | When | Severity |
|---|---|---|---|
| `ops/reindex.rs:150` — `embed_memory` per memory | whole store | `reindex`, the documented fix for an embedding-fingerprint mismatch | **severe** — the `get_batch` at :145 is defeated one frame down by `store.get` inside `upsert_chunks_if_current` |
| `ops/gc.rs:179` — `delete_if` per candidate | ≤ whole store | `gc --confirm` | **high** — ~7 scans/commits per candidate |
| `worktree.rs:52` — `get`/`create`/`upsert_chunks` per stray file | stray `.md` files, usually 0 | first command inside a linked worktree | low — one-shot, and the cost is O(W × main store), not O(W²) |
| `ops/task.rs:127`, `ops/mod.rs:108`, `compress.rs:174`/`:230`, `cli/gc.rs:109` | tens | various | low — `get_batch` already exists for most of these |

None are fixed here. They are listed so the next person does not have to
rediscover them, and because the top two are worth doing before any further
micro-optimization of the arithmetic.

## What was parallelized, and why those

Two properties make a loop a rayon candidate here: it is a pure per-item map
over shared read-only state (so results are order-preserving and identical),
and it is big enough that entering the pool pays for itself.

### `ops::compress::consolidation_pass` — pairwise similarity

The O(n²) heart of the consolidation pass, bounded at
`MAX_OBSERVATIONS_PER_PASS = 500` precisely because it was expensive. Now
normalize-once + an intrinsics dot product + rayon over the outer index. Row
`i` does `n − i` comparisons, so the work is triangular; rayon's work stealing
absorbs that without manual chunking.

Hoisting the norms is the algorithmic half and it is worth stating on its own:
the old code recomputed `‖a‖` and `‖b‖` inside all n(n−1)/2 comparisons even
though each vector has exactly one norm, so **two thirds of the arithmetic was
redundant** before any codegen question arose.

`dot_unit_backends_agree` runs every backend against the scalar reference
across lengths straddling the 4/8/16-element strides. This is not ceremony:
any developer machine dispatches to AVX2, so without it the SSE2 path — what
every pre-Haswell CPU and every AVX2-masking VM executes — would ship
untested.

`similar_pairs` returns pairs in the same order the nested loops did — a test
asserts exact equality against the sequential reference, and a second test
asserts `dot_unit` agrees with the original `cosine` to 1e-5 across lengths
that do and do not divide by the accumulator count.

### `MemoryStore::reindex_dir` — parse + index-row construction

Restructured into phases: enumerate → read (bounded-concurrency async, as
before) → **parse in parallel** → resolve duplicate IDs (sequential, it is a
fold over a shared map, and it is cheap) → **build index rows in parallel**.

The two parallel phases are the two dominant costs: frontmatter
deserialization ~20 µs/memory, and the keyword-stem derivation inside
`IndexEntry::from` (tokenize → stoplist → Snowball stem → dedup, three fields)
~16 µs/memory.

### `MemoryStore::get_batch` — parse

Reads were already overlapped with `buffered(16)`; parsing still ran inline on
the tokio worker. Now factored into `parse_batch`, which goes through rayon at
or above `PARALLEL_PARSE_MIN = 32`. Below that it stays sequential — the
retrieval path calls `get_batch` with a handful of survivor IDs on most
queries, and paying pool-entry latency there to save nothing would be a
regression on the most common shape.

### `RetrievalEngine` — scoring and the keyword-stem fallback

Three loops, all guarded by `PARALLEL_SCORE_MIN = 64`:

- `rank_scope_only_from_index` — scores *every* index row. This is the
  no-query Rank shape the SessionStart/PreToolUse hooks take, where nothing
  narrows the candidate set first, so scoring is the whole cost rather than a
  tail behind file loading.
- the main scoring loop in `query`.
- the pre-v0.5.0 keyword-stem fallback, for stores not yet reindexed since the
  `keyword_stems` column landed.

Scope matching goes through `scope::physical`'s process-wide
`Mutex<HashMap<String, Option<Arc<GlobMatcher>>>>` matcher cache, so this was
the one place lock contention could have eaten the gain. It does not: the
cache's fast path is a read under the mutex with no allocation (and, since
literal scopes are compared directly, only glob scopes reach it at all), and
the measured scaling (3.5× on four cores at 5,000 rows) leaves no room for
meaningful serialization.

**Does a one-shot hook pay for starting the pool?** A hook is a fresh
process, so the first `par_iter` there starts rayon's global pool, which a
long-lived `serve` or daemon pays once. Measured (2026-11, `engramdb hook
pre-tool-use` built with the bench profile, `ENGRAMDB_IN_PROCESS=1`, maintenance
off, 4 cores; p50 of 40 runs at 1,000 rows and 20 at 10,000, the 1,000-row
pair run twice):

| rows | `PARALLEL_SCORE_MIN = 64` | `= 2000` (serial below) |
|---|---|---|
| 1,000 | 21.26 / 22.19 ms | 21.56 / 21.04 ms |
| 10,000 | 57.12 ms | 59.10 ms |

At 1,000 rows the two runs disagree in sign (−0.3 ms, +1.2 ms) and the
run-to-run spread of one binary is ~0.9 ms, so there is no gain to claim; at
10,000 rows the pool wins, as it should. The rule set before measuring was "a
separate threshold for one-shot processes only if serial is ≥ 0.3 ms better at
1,000 rows", so the threshold stays 64 everywhere and no `set_long_lived`
switch was added.

### `consolidation_pass` — one batched embed instead of N

Not parallelism, but it was found by the same survey and it dwarfs everything
else in this document. The pass embedded its observations in a `for` loop, one
`embed_text` await each, even though every text is known up front and the
provider has always exposed `embed_batch`. Measured on the default quantized
all-MiniLM:

| texts | one at a time | batched | |
|---|---|---|---|
| 8 | 60.0 ms | 38.6 ms | 1.6× |
| 64 | 511 ms | 208 ms | **2.5×** |

Extrapolated to the pass's `MAX_OBSERVATIONS_PER_PASS = 500` cap, that is
roughly 4.0 s → 1.6 s. For scale: the work above took the similarity scan at
that size from 62.9 ms to 4.25 ms. **Embedding was, and after batching still
is, one to two orders of magnitude more wall-clock than the O(n²) scan it
feeds** — the scan was never the bottleneck, it was just the part that looked
like one.

What batching removes is per-invocation overhead paid N times: the provider
mutex, the `spawn_blocking` hop, tokenizer setup and ONNX session entry for the
local backend; a full HTTP round trip for Ollama; a full socket round trip for
the daemon. It also gives ONNX Runtime one padded batch to schedule instead of
N single-row matmuls.

`RetrievalEngine::embed_texts` chunks at `EMBED_BATCH_CHUNK = 64` — the ratio
is flat by then, the ONNX backend pads every row in a batch to the longest one,
and the daemon/Ollama backends put a whole batch in a single message. A failed
chunk falls back to per-text embedding, so one unembeddable text still costs
only itself.

## Rayon inside async

Every call site above already did this CPU work inline on a tokio worker
thread. Handing it to rayon blocks the calling worker for *less* time than
before, so this is strictly an improvement over the status quo — but it is not
the same thing as `spawn_blocking`, and it does not make the paths
cancellation-friendly. `reindex` runs under the per-project write lock and is
not latency-critical; the query paths are short enough that the difference does
not show up. If a future path parallelizes something long, route it through
`tokio::task::spawn_blocking` instead.

## Measured and rejected

- **`[profile.release.package.*] opt-level`** — see above. Silently discarded
  under fat LTO; +1.46% binary for one crate, +37.2% for all seven, no
  surviving speedup.
- ~~**Raising `opt-level`**~~ — **later adopted.** Roughly double the binary
  for ~23% off a reindex. Rejected while the arithmetic was the only thing it
  bought; taken once `-Oz` proved to be what blocked a safe SIMD crate.
- **Hand-unrolled accumulators without intrinsics.** 1.6× *slower* than a
  naive loop at `-Oz`; only wins at `opt-level >= 2`, which is now the shipped
  value. Still not used: a plain `f32` reduction does not vectorize at any
  `opt-level` (IEEE addition is not associative), so this buys ILP, not SIMD.
- **The `wide` crate.** Safe, no `unsafe`, portable across x86 and aarch64 from
  one source, and it does emit `mulps`/`addps` at `-Oz` — but 384 ns/pair
  against 55 ns for intrinsics, because its abstraction layers do not get
  inlined without an optimizer. Measured only at `-Oz`; given that
  `fearless_simd` went from 2.5× slower to 1.02× faster on the profile change
  alone, this verdict should be treated as untested against the current
  profile rather than settled.
- ~~**The `fearless_simd` crate (v0.7.0, now 1.0)**~~ — **adopted; it is what
  `dot_unit` is now.** Rejected on the first pass at 1.3–2.5× slower than the
  intrinsics, which was a true measurement of `-Oz` and a wrong conclusion
  about the crate. At `opt-level = 2` with four accumulators it is 1.02×
  *faster*. Two things had to change together: the profile, and the kernel.
  Full write-up above.
- **`std::simd`.** Nightly-only; the repo is stable-only.
- **`-C target-cpu=native`.** Under 10% on the auto-vectorized variants, and it
  makes the binary unshippable as a prebuilt artifact. Runtime dispatch gets
  the same instructions without giving that up.
- **Parallelizing `keyword_search_stems`' scoring loop.** The stems come from
  the index now; the residual scoring is a few hundred µs at 5,000 memories and
  is dominated by the surrounding I/O.

## If you add more arithmetic-bound code

1. **Measure at the profile that ships**, which is now `opt-level = 3`.
   `[profile.bench]` is kept in sync with it deliberately — it was `2` while
   release shipped `"z"`, and that mismatch is how a 1.6× pessimization got
   merged. Measure the *workload* too, not only the kernel: picking `2` over
   `3` on the dot product alone got the profile wrong by ~5%, because `reindex`
   is bound by parsing and stemming rather than arithmetic. The bench profile still keeps `lto = false` / `codegen-units = 16`
   so the suite stays usable for iteration, which leaves *cross-crate inlining*
   unmeasured; for anything that lives or dies on inlining, use a standalone
   crate that mirrors `[profile.release]` key-for-key. `tools/simd-probe/` is
   the worked example.
2. **A reduction over `f32`/`f64` will not auto-vectorize at any `opt-level`** —
   IEEE addition is not associative and LLVM will not reassociate the
   accumulator without fast-math. Reach for `fearless_simd`, following
   `ops::compress::dot_unit_kernel`. Do not add `unsafe` intrinsics; there are
   none left in this workspace and the crate now beats the ones there were.
3. **Use several accumulators, and measure how many.** Two matched the old
   hand-written backends and left 10% on the table against them; four closed
   it. Vector width and FMA latency both grow with the level, so the right
   count is not the obvious one.
4. **Test every SIMD level, not just this machine's.** `dispatch!` always
   selects the best level the CPU has and offers no runtime way down, so
   lower levels are only reachable by rebuilding with `--cfg
   disable_dispatch_*`. The `simd-levels` CI job does this; extend its filter
   when you add kernels, or they ship covered on AVX2 alone.
5. **Disassemble the release binary** to confirm the instructions are there
   (`objdump -d | grep vfmadd`). Do not infer it from a benchmark. When a
   candidate is slower than it should be, the disassembly is also where the
   *reason* is — surviving bounds checks, an un-inlined wrapper, or a call
   into `core::iter::Sum`.
6. **Do not state a mechanism you have not verified.** This document once
   attributed an AVX-512 result to frequency licensing; the real cause was
   per-element overhead, and the wrong explanation would have sent the next
   reader after a non-existent problem.


## Intrinsics Audit Additions (2026-12)

- **Kept:**
  - `src/ops/compress.rs::similar_pairs`: flattened `flat_data` slab + hoisted `Level::new()` / `dispatch!` outside the inner loop (**−4.2%** on `similar_pairs_200x3`); `prompt_intent.rs` and `retrieval::engine::mean_direction` reuse `dot_unit`.
  - `src/search/keyword.rs::keyword_search_stems`: single-pass `u64` bitmask + `TZCNT`/`BLSR` (`trailing_zeros` / `mask &= mask - 1`) for `<= 64` terms (**−29.3%**, 1.41× faster, 100% bit-exact).
  - `src/scope/logical.rs`: zero-alloc SWAR `u64::trailing_zeros` + `memrchr(b'.')` `lca_distance`/`ancestor_distance`.
  - `src/ops/harvest.rs`, `engram-storage/src/{transcripts,memory_file,sql,digest}.rs`: `memchr`/`memrchr`/`memmem`, `simdutf8`, and 128-bit ASCII bitmasks (**−91.7%** `defang`, **−47.6%** `transcript-digest`).
  - `.github/workflows/ci.yml`: `simd-levels` extended to `-p engram-infer -p engram-dashboard`.
- **Reverted (Rule Zero):**
  - `src/prompt_intent.rs::keyword_situation` static `aho-corasick` with `ascii_case_insensitive(true)`: **+34.8% regression** (`0.762 → 1.027 ms`) on short 40–60 B prompts because case-insensitive mode disables fast Teddy SIMD.
