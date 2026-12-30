//! uint8 × uint8 matrix multiply with exact `i32` sums, then the float
//! epilogue of ONNX Runtime's `MatMulInteger` → `Cast` → `Mul` → `Add`
//! sequence:
//!
//! ```text
//! acc[m][n] = Σ_k (a[m][k] - za) · (w[k][n] - zw)          (exact i32)
//! out[m][n] = (acc[m][n] as f32) · (sa · sw) + bias[n]
//! ```
//!
//! The kernels compute `S = Σ a·w` on unsigned bytes and the epilogue
//! subtracts the zero-point terms:
//!
//! ```text
//! acc = S - zw·Σ_k a[m][k] - za·Σ_k w[k][n] + K·za·zw
//! ```
//!
//! Integer arithmetic is exact, so every kernel (AVX-512 VNNI, AVX2, NEON,
//! scalar) returns the same integers, and the same integers as ONNX Runtime.
//!
//! Weights are packed once at load ([`PackedWeights`]). The activations are
//! a plain row-major `u8` matrix with `k` padded to a multiple of 4 with
//! zeros ([`super::quant::quantize_rows`]).

use super::quant::QParams;

/// Columns per packed panel. One AVX-512 register holds 16 `i32` columns, and
/// a panel is four registers wide.
pub const PANEL: usize = 64;

/// `k` is padded to a multiple of this (one VNNI dot-product group).
pub const K_GROUP: usize = 4;

pub fn pad_k(k: usize) -> usize {
    k.div_ceil(K_GROUP) * K_GROUP
}

/// Which kernel runs. Chosen once per process from the CPU's features.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isa {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    /// The 256-bit VEX form of VNNI (`vpdpbusd ymm`), on CPUs that have it
    /// without AVX-512 (Intel Alder Lake and later client cores). Same
    /// weight layout and sign flip as `Avx512Vnni`.
    #[cfg(target_arch = "x86_64")]
    AvxVnni,
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
    /// Intel AMX tile multiplies (`tdpbusd`). Same weight layout as
    /// `Avx512Vnni`, which it falls back to when `k` is not a multiple of 64.
    #[cfg(target_arch = "x86_64")]
    Amx,
    #[cfg(target_arch = "aarch64")]
    Neon,
    /// The dot-product extension (`udot`, ARMv8.2, on every Apple and
    /// recent server core): 4 `u8 × u8` products summed into each `u32`
    /// lane, exact.
    #[cfg(target_arch = "aarch64")]
    NeonDot,
    /// The int8 matrix-multiply extension (`ummla`, ARMv8.6: Apple M2 and
    /// later, Graviton 3 and later, Neoverse N2/V1/V2): a 2 × 8 by 8 × 2
    /// `u8` product into 2 × 2 `u32` sums per instruction, exact. Its
    /// panels group 8 k per column instead of 4.
    #[cfg(target_arch = "aarch64")]
    NeonI8mm,
}

impl Isa {
    /// The fastest kernel this CPU supports. `ENGRAMDB_BURN_ISA=scalar|avx2|...`
    /// forces a lower one, for tests and benchmarks.
    pub fn detect() -> Self {
        let forced = std::env::var("ENGRAMDB_BURN_ISA").ok();
        let best = Self::best();
        match forced.as_deref() {
            Some("scalar") => Self::Scalar,
            #[cfg(target_arch = "aarch64")]
            Some("neon") => Self::Neon,
            #[cfg(target_arch = "aarch64")]
            Some("dotprod") if Self::available().contains(&Self::NeonDot) => Self::NeonDot,
            #[cfg(target_arch = "aarch64")]
            Some("i8mm") if Self::available().contains(&Self::NeonI8mm) => Self::NeonI8mm,
            #[cfg(target_arch = "x86_64")]
            Some("avx2") if Self::available().contains(&Self::Avx2) => Self::Avx2,
            #[cfg(target_arch = "x86_64")]
            Some("avxvnni") if Self::available().contains(&Self::AvxVnni) => Self::AvxVnni,
            #[cfg(target_arch = "x86_64")]
            Some("vnni") if Self::available().contains(&Self::Avx512Vnni) => Self::Avx512Vnni,
            _ => best,
        }
    }

    fn best() -> Self {
        *Self::available().last().unwrap_or(&Self::Scalar)
    }

    /// Every kernel this CPU can run, slowest first.
    pub fn available() -> Vec<Self> {
        #[allow(unused_mut)]
        let mut v = vec![Self::Scalar];
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                v.push(Self::Avx2);
                if is_x86_feature_detected!("avxvnni") {
                    v.push(Self::AvxVnni);
                }
            }
            if is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vnni")
            {
                v.push(Self::Avx512Vnni);
                if amx::available() {
                    v.push(Self::Amx);
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                v.push(Self::Neon);
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    v.push(Self::NeonDot);
                }
                if std::arch::is_aarch64_feature_detected!("i8mm") {
                    v.push(Self::NeonI8mm);
                }
            }
        }
        v
    }
}

/// 64-byte aligned block for cache-line-aligned packed weight panels (AVX-512 / AMX / AVX2).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
struct Align64([u8; 64]);

/// A `[k, n]` uint8 weight matrix, packed for one [`Isa`].
#[derive(Debug, Clone)]
pub struct PackedWeights {
    pub k: usize,
    pub n: usize,
    pub q: QParams,
    /// The ISA the panels were packed for, checked against
    /// [`Isa::available`] when packing. Private: [`qgemm`] dispatches on it
    /// to `#[target_feature]` kernels, so a caller that could set it would
    /// make safe code run instructions the CPU lacks. Read it with
    /// [`PackedWeights::isa`].
    isa: Isa,
    /// Σ_k w[k][n] per column, for the zero-point correction.
    pub col_sums: Vec<i32>,
    /// The bytes, in the kernel's layout (64-byte aligned; columns padded to a whole panel).
    data: Vec<Align64>,
    /// A scale and zero point per output column, when the weight was
    /// quantized per channel (`q` is then unused).
    pub per_col: Option<PerColumn>,
}

/// Per-column weight quantization (`MatMulInteger` with a `[n]` zero point,
/// and a `[n]` scale in the multiply that follows).
#[derive(Debug, Clone)]
pub struct PerColumn {
    pub scales: Vec<f32>,
    pub zero_points: Vec<i32>,
}

impl PackedWeights {
    /// The ISA these weights were packed for (always one of
    /// [`Isa::available`]).
    ///
    /// ```
    /// use engram_kernels::kernels::{qgemm::{Isa, PackedWeights}, quant::QParams};
    /// let q = QParams { scale: 1.0, zero_point: 0 };
    /// let w = PackedWeights::pack(&[0u8; 4], 2, 2, q, Isa::Scalar);
    /// assert_eq!(w.isa(), Isa::Scalar);
    /// ```
    ///
    /// The field cannot be changed after packing:
    ///
    /// ```compile_fail
    /// use engram_kernels::kernels::{qgemm::{Isa, PackedWeights}, quant::QParams};
    /// let q = QParams { scale: 1.0, zero_point: 0 };
    /// let mut w = PackedWeights::pack(&[0u8; 4], 2, 2, q, Isa::Scalar);
    /// w.isa = Isa::Scalar;
    /// ```
    #[inline]
    pub fn isa(&self) -> Isa {
        self.isa
    }

    fn alloc_aligned(bytes: usize) -> Vec<Align64> {
        debug_assert!(bytes.is_multiple_of(64));
        vec![Align64([0u8; 64]); bytes / 64]
    }

    #[inline]
    fn as_bytes(buf: &[Align64]) -> &[u8] {
        // SAFETY: `Align64` is `#[repr(C, align(64))]` wrapping `[u8; 64]` with no padding.
        unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, buf.len() * 64) }
    }

    #[inline]
    fn as_bytes_mut(buf: &mut [Align64]) -> &mut [u8] {
        // SAFETY: `Align64` is `#[repr(C, align(64))]` wrapping `[u8; 64]` with no padding.
        unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, buf.len() * 64) }
    }

    /// Packs a row-major `[k, n]` matrix (`w[k * n + n]`).
    pub fn pack(w: &[u8], k: usize, n: usize, q: QParams, isa: Isa) -> Self {
        assert_eq!(w.len(), k * n, "weight shape");
        assert!(
            Isa::available().contains(&isa),
            "requested ISA {isa:?} is not supported on this CPU"
        );
        let mut col_sums = vec![0i32; n];
        if n > 0 {
            for row in w.chunks_exact(n) {
                for (s, &v) in col_sums.iter_mut().zip(row) {
                    *s += i32::from(v);
                }
            }
        }
        let panels = n.div_ceil(PANEL);
        // Layout: [panel][jb in 0..PANEL/sub_cols][k / g][sub_cols][g k values].
        // `sub_cols` matches the micro-kernel's column block (8 for AVX2, 16 for
        // AVX-VNNI/NEON, 64 for AVX-512/AMX/Scalar) so every K-loop streams
        // contiguous memory instead of striding over unread cache lines.
        // VNNI/AMX multiply unsigned by signed bytes, so their copy stores
        // `w ^ 0x80` (= w - 128 as i8) and the epilogue adds back 128·Σa.
        let (group, pk) = panel_group(isa, k);
        let sub_cols = panel_sub_cols(isa);
        let k_groups = pk / group;
        let num_jb = PANEL / sub_cols;
        let flip = isa_flips_sign(isa);
        let mut aligned = Self::alloc_aligned(panels * pk * PANEL);
        let data = Self::as_bytes_mut(&mut aligned);
        for p in 0..panels {
            let p_base = p * pk * PANEL;
            for jb in 0..num_jb {
                let jb_base = p_base + jb * k_groups * sub_cols * group;
                let col_base = p * PANEL + jb * sub_cols;
                let full_cols = col_base + sub_cols <= n;
                for kg in 0..k_groups {
                    let kg_base = jb_base + kg * sub_cols * group;
                    let row_base = kg * group;
                    #[cfg(target_arch = "x86_64")]
                    if group == 4 && full_cols && row_base + 4 <= k {
                        // SAFETY: SSE2 is baseline on x86_64; `col_base + sub_cols <= n`
                        // and `row_base + 4 <= k`, and `sub_cols` is a multiple of 8.
                        unsafe {
                            use std::arch::x86_64::*;
                            let v80 = _mm_set1_epi8(if flip { -128i8 } else { 0 });
                            let wp = w.as_ptr();
                            let dp = data.as_mut_ptr().add(kg_base);
                            let mut sc = 0usize;
                            while sc < sub_cols {
                                let c = col_base + sc;
                                let r0 = _mm_loadl_epi64(wp.add(row_base * n + c) as *const _);
                                let r1 =
                                    _mm_loadl_epi64(wp.add((row_base + 1) * n + c) as *const _);
                                let r2 =
                                    _mm_loadl_epi64(wp.add((row_base + 2) * n + c) as *const _);
                                let r3 =
                                    _mm_loadl_epi64(wp.add((row_base + 3) * n + c) as *const _);
                                let t01 = _mm_unpacklo_epi8(r0, r1);
                                let t23 = _mm_unpacklo_epi8(r2, r3);
                                let lo = _mm_xor_si128(_mm_unpacklo_epi16(t01, t23), v80);
                                let hi = _mm_xor_si128(_mm_unpackhi_epi16(t01, t23), v80);
                                _mm_storeu_si128(dp.add(sc * 4) as *mut _, lo);
                                _mm_storeu_si128(dp.add(sc * 4 + 16) as *mut _, hi);
                                sc += 8;
                            }
                        }
                        continue;
                    }
                    let _ = full_cols;
                    for sc in 0..sub_cols {
                        let col = col_base + sc;
                        let dst_base = kg_base + sc * group;
                        if col < n && row_base + group <= k {
                            for kk in 0..group {
                                let v = w[(row_base + kk) * n + col];
                                data[dst_base + kk] = if flip { v ^ 0x80 } else { v };
                            }
                        } else {
                            for kk in 0..group {
                                let row = row_base + kk;
                                let v = if col < n && row < k {
                                    w[row * n + col]
                                } else {
                                    0
                                };
                                data[dst_base + kk] = if flip { v ^ 0x80 } else { v };
                            }
                        }
                    }
                }
            }
        }
        Self {
            k,
            n,
            q,
            isa,
            col_sums,
            data: aligned,
            per_col: None,
        }
    }

    /// Packs a row-major transposed `[n, k]` weight matrix (`w_nt[col * k + row]`),
    /// matching `engram-infer`'s `[out_features, in_features]` storage without an
    /// intermediate transpose buffer.
    pub fn pack_nt(w_nt: &[u8], k: usize, n: usize, q: QParams, isa: Isa) -> Self {
        assert_eq!(w_nt.len(), n * k, "weight_nt shape");
        assert!(
            Isa::available().contains(&isa),
            "requested ISA {isa:?} is not supported on this CPU"
        );
        let mut col_sums = vec![0i32; n];
        if k > 0 {
            for (c, row) in w_nt.chunks_exact(k).enumerate() {
                let mut sum = 0i32;
                let mut chunks = row.chunks_exact(16);
                for ch in &mut chunks {
                    let mut s = 0u32;
                    for &v in ch {
                        s += u32::from(v);
                    }
                    sum += s as i32;
                }
                for &v in chunks.remainder() {
                    sum += i32::from(v);
                }
                col_sums[c] = sum;
            }
        }
        let panels = n.div_ceil(PANEL);
        let (group, pk) = panel_group(isa, k);
        let sub_cols = panel_sub_cols(isa);
        let k_groups = pk / group;
        let num_jb = PANEL / sub_cols;
        let flip = isa_flips_sign(isa);
        let flip_u32 = if flip { 0x8080_8080u32 } else { 0u32 };
        let mut aligned = Self::alloc_aligned(panels * pk * PANEL);
        let data = Self::as_bytes_mut(&mut aligned);
        for p in 0..panels {
            let p_base = p * pk * PANEL;
            for jb in 0..num_jb {
                let jb_base = p_base + jb * k_groups * sub_cols * group;
                let col_base = p * PANEL + jb * sub_cols;
                for kg in 0..k_groups {
                    let kg_base = jb_base + kg * sub_cols * group;
                    let row_base = kg * group;
                    for sc in 0..sub_cols {
                        let col = col_base + sc;
                        let dst_base = kg_base + sc * group;
                        if group == 4 && col < n && row_base + 4 <= k {
                            let src = &w_nt[col * k + row_base..col * k + row_base + 4];
                            let word =
                                u32::from_ne_bytes([src[0], src[1], src[2], src[3]]) ^ flip_u32;
                            data[dst_base..dst_base + 4].copy_from_slice(&word.to_ne_bytes());
                        } else if col < n && row_base + group <= k {
                            let src = &w_nt[col * k + row_base..col * k + row_base + group];
                            for kk in 0..group {
                                let v = src[kk];
                                data[dst_base + kk] = if flip { v ^ 0x80 } else { v };
                            }
                        } else {
                            for kk in 0..group {
                                let row = row_base + kk;
                                let v = if col < n && row < k {
                                    w_nt[col * k + row]
                                } else {
                                    0
                                };
                                data[dst_base + kk] = if flip { v ^ 0x80 } else { v };
                            }
                        }
                    }
                }
            }
        }
        Self {
            k,
            n,
            q,
            isa,
            col_sums,
            data: aligned,
            per_col: None,
        }
    }

    /// Packs a weight quantized per output column. One shared scale and
    /// zero point packs as [`PackedWeights::pack`].
    pub fn pack_per_column(
        w: &[u8],
        k: usize,
        n: usize,
        scales: &[f32],
        zero_points: &[u8],
        isa: Isa,
    ) -> Self {
        assert!(
            scales.len() == n && zero_points.len() == n,
            "per-column quantization of {n} columns with {} scales and {} zero points",
            scales.len(),
            zero_points.len()
        );
        let uniform = scales.iter().all(|&s| s.to_bits() == scales[0].to_bits())
            && zero_points.iter().all(|&z| z == zero_points[0]);
        if uniform && n > 0 {
            let q = QParams {
                scale: scales[0],
                zero_point: zero_points[0],
            };
            return Self::pack(w, k, n, q, isa);
        }
        let q = QParams {
            scale: 1.0,
            zero_point: 0,
        };
        let mut p = Self::pack(w, k, n, q, isa);
        p.per_col = Some(PerColumn {
            scales: scales.to_vec(),
            zero_points: zero_points.iter().map(|&z| i32::from(z)).collect(),
        });
        p
    }

    pub fn k_padded(&self) -> usize {
        pad_k(self.k)
    }

    pub fn panels(&self) -> usize {
        self.n.div_ceil(PANEL)
    }

    fn panel(&self, p: usize) -> &[u8] {
        let len = panel_group(self.isa, self.k).1 * PANEL;
        &Self::as_bytes(&self.data)[p * len..(p + 1) * len]
    }

    /// Unpacks the packed layout back into a row-major transposed `[n, k]`
    /// `u8` weight matrix (`out[col * k + row]`), reversing any ISA sign flip.
    pub fn unpack_nt(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.n * self.k];
        if self.n == 0 || self.k == 0 {
            return out;
        }
        let (group, pk) = panel_group(self.isa, self.k);
        let sub_cols = panel_sub_cols(self.isa);
        let k_groups = pk / group;
        let num_jb = PANEL / sub_cols;
        let flip = isa_flips_sign(self.isa);
        let data = Self::as_bytes(&self.data);
        let panels = self.panels();
        for p in 0..panels {
            let p_base = p * pk * PANEL;
            for jb in 0..num_jb {
                let jb_base = p_base + jb * k_groups * sub_cols * group;
                let col_base = p * PANEL + jb * sub_cols;
                for kg in 0..k_groups {
                    let kg_base = jb_base + kg * sub_cols * group;
                    let row_base = kg * group;
                    for sc in 0..sub_cols {
                        let col = col_base + sc;
                        if col >= self.n {
                            continue;
                        }
                        let src_base = kg_base + sc * group;
                        for kk in 0..group {
                            let row = row_base + kk;
                            if row < self.k {
                                let v = data[src_base + kk];
                                out[col * self.k + row] = if flip { v ^ 0x80 } else { v };
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Resident bytes of the packed weights.
    pub fn bytes(&self) -> usize {
        self.data.len() * 64
            + self.col_sums.len() * 4
            + self.per_col.as_ref().map_or(0, |p| p.scales.len() * 8)
    }
}

/// k values per column group in a packed panel, and `k` padded to it.
fn panel_group(isa: Isa, k: usize) -> (usize, usize) {
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::NeonI8mm {
        return (8, k.div_ceil(8) * 8);
    }
    let _ = isa;
    (K_GROUP, pad_k(k))
}

/// Columns per contiguous sub-panel inside a 64-column panel.
fn panel_sub_cols(isa: Isa) -> usize {
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => 8,
        #[cfg(target_arch = "x86_64")]
        Isa::AvxVnni => 16,
        #[cfg(target_arch = "aarch64")]
        Isa::Neon | Isa::NeonDot | Isa::NeonI8mm => 16,
        _ => PANEL,
    }
}

fn isa_flips_sign(isa: Isa) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        matches!(isa, Isa::AvxVnni | Isa::Avx512Vnni | Isa::Amx)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = isa;
        false
    }
}

/// The quantized activations of one matrix multiply.
pub struct QuantizedRows<'a> {
    /// `[m, k_padded]`, row-major.
    pub data: &'a [u8],
    pub row_sums: &'a [i32],
    pub m: usize,
    /// Scale and zero point of each row (`m` entries). Rows of one tensor
    /// share them; rows of different sequences in one batch need not.
    pub row_q: &'a [QParams],
}

/// What the float epilogue does after the dequantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Epilogue {
    /// `dequant(a × w) + bias`.
    Plain,
    /// GELU of that.
    Gelu,
    /// ReLU of that.
    Relu,
}

/// RAII guard that calls [`release_tiles`] on drop (including stack unwind),
/// ensuring AMX tile state is never left dirty after a panic.
pub struct TileGuard;

impl Drop for TileGuard {
    fn drop(&mut self) {
        release_tiles();
    }
}

/// Safe single-threaded wrapper computing all panels of `out = epi(dequant(a × w) + bias)`.
pub fn qgemm(
    a: &QuantizedRows<'_>,
    w: &PackedWeights,
    bias: Option<&[f32]>,
    epi: Epilogue,
    out: &mut [f32],
) {
    assert_eq!(out.len(), a.m * w.n, "qgemm output shape");
    assert!(a.row_sums.len() >= a.m, "qgemm row_sums len");
    assert!(a.row_q.len() >= a.m, "qgemm row_q len");
    assert!(a.data.len() >= a.m * w.k_padded(), "qgemm data len");
    if let Some(b) = bias {
        assert_eq!(b.len(), w.n, "qgemm bias shape");
    }
    if a.m == 0 || w.n == 0 {
        return;
    }
    let _guard = TileGuard;
    let out_ptr = out.as_mut_ptr();
    for p in 0..w.panels() {
        // SAFETY: `out` has length `a.m * w.n`, and panels are disjoint.
        unsafe { qgemm_tile(a, w, bias, out_ptr, p, 0, a.m, epi) };
    }
}

/// Computes columns `[panel_start * PANEL, panel_end * PANEL)` of
/// `out = dequant(a × w) + bias` into `out` (`[m, n]`, row-major, full width).
///
/// Separate panel ranges write disjoint columns, which is how the caller
/// splits one multiply across threads.
///
/// # Safety
///
/// `out` must point at `m * w.n` writable `f32`s. Concurrent callers must use
/// disjoint panel ranges.
pub unsafe fn qgemm_panels(
    a: &QuantizedRows<'_>,
    w: &PackedWeights,
    bias: Option<&[f32]>,
    out: *mut f32,
    panel_start: usize,
    panel_end: usize,
) {
    let _guard = TileGuard;
    for p in panel_start..panel_end {
        qgemm_tile(a, w, bias, out, p, 0, a.m, Epilogue::Plain);
    }
}

/// Computes panel `p` of rows `[m0, m1)` of the multiply into `out`
/// (`[m, n]`, row-major, full width), with epilogue `epi`.
///
/// A thread that ran this with AMX keeps its tile configuration loaded for
/// the next call; it calls [`release_tiles`] when it is done.
///
/// # Safety
///
/// `out` must point at `m * w.n` writable `f32`s, and concurrent callers
/// must write disjoint (panel, row) blocks.
#[allow(clippy::too_many_arguments)]
pub unsafe fn qgemm_tile(
    a: &QuantizedRows<'_>,
    w: &PackedWeights,
    bias: Option<&[f32]>,
    out: *mut f32,
    p: usize,
    m0: usize,
    m1: usize,
    epi: Epilogue,
) {
    let kp = w.k_padded();
    assert!(
        a.data.len() >= a.m * kp && m1 <= a.m,
        "qgemm_tile: input and weight shapes disagree"
    );
    let corr = Correction::new(a, w, bias, epi);
    #[cfg(target_arch = "x86_64")]
    if w.isa == Isa::Amx && kp > 0 && kp.is_multiple_of(amx::K_STEP) {
        return amx::tile(a, w, &corr, out, p, m0, m1);
    }
    let panel = w.panel(p);
    let col0 = p * PANEL;
    let mut m = m0;
    while m < m1 {
        let mr = MR.min(m1 - m);
        let mut tile = [[0i32; PANEL]; MR];
        let rows = &a.data[m * kp..(m + mr) * kp];
        match w.isa {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512Vnni | Isa::Amx => x86::tile_vnni(rows, kp, mr, panel, &mut tile),
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => x86::tile_avx2(rows, kp, mr, panel, &mut tile),
            #[cfg(target_arch = "x86_64")]
            Isa::AvxVnni => x86::tile_avx_vnni(rows, kp, mr, panel, &mut tile),
            #[cfg(target_arch = "aarch64")]
            Isa::Neon => neon::tile(rows, kp, mr, panel, &mut tile),
            #[cfg(target_arch = "aarch64")]
            Isa::NeonDot => neon::tile_dot(rows, kp, mr, panel, &mut tile),
            #[cfg(target_arch = "aarch64")]
            Isa::NeonI8mm => neon::tile_i8mm(rows, kp, mr, panel, &mut tile),
            Isa::Scalar => tile_scalar(rows, kp, mr, panel, &mut tile),
        }
        for (r, acc_row) in tile.iter().enumerate().take(mr) {
            corr.apply(m + r, col0, acc_row, out);
        }
        m += mr;
    }
}

/// Computes panel `p` of a fused GeGLU `ffn_up` multiply (`w.n == 2 * inter`,
/// `inter % PANEL == 0`) for rows `[m0, m1)`:
/// `out[r, col0..col0 + PANEL] = gelu(panel_a) * panel_b`, where `panel_a` is
/// panel `p` and `panel_b` is panel `p + inter / PANEL`.
///
/// Both panels consume the same `MR` quantized input rows while they are hot
/// in L1 cache and write directly to the `inter`-wide output without an
/// intermediate `2 * inter` buffer.
///
/// # Safety
///
/// `out` must point at `a.m * (w.n / 2)` writable `f32`s, and concurrent
/// callers must write disjoint `(panel, row)` blocks.
#[allow(clippy::too_many_arguments)]
pub unsafe fn qgemm_geglu_tile(
    a: &QuantizedRows<'_>,
    w: &PackedWeights,
    bias: Option<&[f32]>,
    out: *mut f32,
    p: usize,
    m0: usize,
    m1: usize,
) {
    let kp = w.k_padded();
    let inter = w.n / 2;
    debug_assert!(w.n == 2 * inter && inter.is_multiple_of(PANEL));
    assert!(
        a.data.len() >= a.m * kp && m1 <= a.m,
        "qgemm_geglu_tile: input and weight shapes disagree"
    );
    let half_panels = inter / PANEL;
    let corr_a = Correction::new(a, w, bias, Epilogue::Gelu);
    let corr_b = Correction::new(a, w, bias, Epilogue::Plain);
    let col_a = p * PANEL;
    let col_b = (p + half_panels) * PANEL;

    #[cfg(target_arch = "x86_64")]
    if w.isa == Isa::Amx && kp > 0 && kp.is_multiple_of(amx::K_STEP) {
        return amx::tile_geglu(
            a,
            w,
            &corr_a,
            &corr_b,
            out,
            p,
            p + half_panels,
            inter,
            m0,
            m1,
        );
    }

    let panel_a = w.panel(p);
    let panel_b = w.panel(p + half_panels);
    let mut m = m0;
    while m < m1 {
        let mr = MR.min(m1 - m);
        let mut tile_a = [[0i32; PANEL]; MR];
        let mut tile_b = [[0i32; PANEL]; MR];
        let rows = &a.data[m * kp..(m + mr) * kp];
        match w.isa {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512Vnni | Isa::Amx => {
                x86::tile_vnni(rows, kp, mr, panel_a, &mut tile_a);
                x86::tile_vnni(rows, kp, mr, panel_b, &mut tile_b);
            }
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => {
                x86::tile_avx2(rows, kp, mr, panel_a, &mut tile_a);
                x86::tile_avx2(rows, kp, mr, panel_b, &mut tile_b);
            }
            #[cfg(target_arch = "x86_64")]
            Isa::AvxVnni => {
                x86::tile_avx_vnni(rows, kp, mr, panel_a, &mut tile_a);
                x86::tile_avx_vnni(rows, kp, mr, panel_b, &mut tile_b);
            }
            #[cfg(target_arch = "aarch64")]
            Isa::Neon => {
                neon::tile(rows, kp, mr, panel_a, &mut tile_a);
                neon::tile(rows, kp, mr, panel_b, &mut tile_b);
            }
            #[cfg(target_arch = "aarch64")]
            Isa::NeonDot => {
                neon::tile_dot(rows, kp, mr, panel_a, &mut tile_a);
                neon::tile_dot(rows, kp, mr, panel_b, &mut tile_b);
            }
            #[cfg(target_arch = "aarch64")]
            Isa::NeonI8mm => {
                neon::tile_i8mm(rows, kp, mr, panel_a, &mut tile_a);
                neon::tile_i8mm(rows, kp, mr, panel_b, &mut tile_b);
            }
            Isa::Scalar => {
                tile_scalar(rows, kp, mr, panel_a, &mut tile_a);
                tile_scalar(rows, kp, mr, panel_b, &mut tile_b);
            }
        }
        let mut buf_a = [0.0f32; PANEL];
        let mut buf_b = [0.0f32; PANEL];
        for r in 0..mr {
            corr_a.apply_slice(m + r, col_a, &tile_a[r], &mut buf_a);
            corr_b.apply_slice(m + r, col_b, &tile_b[r], &mut buf_b);
            let dst = std::slice::from_raw_parts_mut(out.add((m + r) * inter + col_a), PANEL);
            for c in 0..PANEL {
                dst[c] = buf_a[c] * buf_b[c];
            }
        }
        m += mr;
    }
}

/// Releases this thread's AMX tile state, if [`qgemm_tile`] loaded it.
pub fn release_tiles() {
    #[cfg(target_arch = "x86_64")]
    amx::release();
}

/// Rows per register tile.
pub const MR: usize = 4;

/// The zero-point terms and the scale, folded so the per-element epilogue is
/// one integer add, one convert, one multiply and one add.
struct Correction<'a> {
    row_sums: &'a [i32],
    /// Per row: `row_mul·Σa + k_term` (`-zw·Σa + K·za·zw`, plus `128·Σa` for
    /// the sign-flipped kernels).
    row_mul: i32,
    zw: i32,
    k: i32,
    row_q: &'a [QParams],
    w_scale: f32,
    col_sums: &'a [i32],
    bias: &'a [f32],
    gelu: bool,
    relu: bool,
    n: usize,
    /// `128` for the sign-flipped kernels, else 0.
    flip: i32,
    per_col: Option<&'a PerColumn>,
}

impl<'a> Correction<'a> {
    fn new(
        a: &QuantizedRows<'a>,
        w: &'a PackedWeights,
        bias: Option<&'a [f32]>,
        epi: Epilogue,
    ) -> Self {
        let zw = i32::from(w.q.zero_point);
        let flip = if isa_flips_sign(w.isa) { 128 } else { 0 };
        Self {
            row_sums: a.row_sums,
            row_mul: flip - zw,
            zw,
            k: w.k as i32,
            row_q: a.row_q,
            w_scale: w.q.scale,
            col_sums: &w.col_sums,
            bias: bias.unwrap_or(&[]),
            gelu: epi == Epilogue::Gelu,
            relu: epi == Epilogue::Relu,
            n: w.n,
            flip,
            per_col: w.per_col.as_ref(),
        }
    }

    /// Writes row `m`, columns `col0..` (up to one panel) from `acc` into `out`.
    #[inline(always)]
    unsafe fn apply(&self, m: usize, col0: usize, acc: &[i32], out: *mut f32) {
        let cols = PANEL.min(self.n - col0);
        let dst = std::slice::from_raw_parts_mut(out.add(m * self.n + col0), cols);
        self.apply_slice(m, col0, &acc[..cols], dst);
    }

    /// Writes row `m`, columns `col0..col0 + dst.len()` from `acc` into `dst`.
    #[inline(always)]
    fn apply_slice(&self, m: usize, col0: usize, acc: &[i32], dst: &mut [f32]) {
        let cols = dst.len();
        let q = self.row_q[m];
        let za = i32::from(q.zero_point);
        if let Some(pc) = self.per_col {
            let bias = if self.bias.is_empty() {
                self.bias
            } else {
                &self.bias[col0..col0 + cols]
            };
            let cs = col0..col0 + cols;
            super::math::dequant_row_cols(
                &acc[..cols],
                self.flip * self.row_sums[m],
                self.row_sums[m],
                self.k * za,
                za,
                &self.col_sums[cs.clone()],
                &pc.zero_points[cs.clone()],
                q.scale,
                &pc.scales[cs],
                bias,
                self.gelu,
                self.relu,
                dst,
            );
            return;
        }
        let rt = self.row_mul * self.row_sums[m] + self.k * za * self.zw;
        // Same single f32 product ONNX Runtime forms (`Mul` of the two
        // scales), so the rounding of the product matches.
        let scale = q.scale * self.w_scale;
        let bias = if self.bias.is_empty() {
            self.bias
        } else {
            &self.bias[col0..col0 + cols]
        };
        super::math::dequant_row(
            &acc[..cols],
            rt,
            za,
            &self.col_sums[col0..col0 + cols],
            scale,
            bias,
            self.gelu,
            self.relu,
            dst,
        );
    }
}

/// Portable kernel: `tile[r][c] = Σ_k a[r][k] · panel[k][c]` on unsigned bytes.
fn tile_scalar(rows: &[u8], kp: usize, mr: usize, panel: &[u8], tile: &mut [[i32; PANEL]; MR]) {
    for kg in 0..kp / K_GROUP {
        let wg = &panel[kg * PANEL * K_GROUP..(kg + 1) * PANEL * K_GROUP];
        for r in 0..mr {
            let a = &rows[r * kp + kg * K_GROUP..r * kp + (kg + 1) * K_GROUP];
            let (a0, a1, a2, a3) = (
                i32::from(a[0]),
                i32::from(a[1]),
                i32::from(a[2]),
                i32::from(a[3]),
            );
            let t = &mut tile[r];
            for c in 0..PANEL {
                let w = &wg[c * K_GROUP..(c + 1) * K_GROUP];
                t[c] += a0 * i32::from(w[0])
                    + a1 * i32::from(w[1])
                    + a2 * i32::from(w[2])
                    + a3 * i32::from(w[3]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{K_GROUP, MR, PANEL};
    use std::arch::x86_64::*;

    /// AVX-512 VNNI: `vpdpbusd` multiplies 4 unsigned bytes of `a` by 4 signed
    /// bytes of the (sign-flipped) weights and adds them into one `i32` lane.
    pub fn tile_vnni(
        rows: &[u8],
        kp: usize,
        mr: usize,
        panel: &[u8],
        tile: &mut [[i32; PANEL]; MR],
    ) {
        // SAFETY: only selected when the CPU reports avx512f/bw/vnni.
        unsafe {
            match mr {
                4 => vnni::<4>(rows, kp, panel, tile),
                3 => vnni::<3>(rows, kp, panel, tile),
                2 => vnni::<2>(rows, kp, panel, tile),
                _ => vnni::<1>(rows, kp, panel, tile),
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    unsafe fn vnni<const R: usize>(
        rows: &[u8],
        kp: usize,
        panel: &[u8],
        tile: &mut [[i32; PANEL]; MR],
    ) {
        let mut acc = [[_mm512_setzero_si512(); 4]; R];
        let wp = panel.as_ptr();
        let ap = rows.as_ptr();
        for kg in 0..kp / K_GROUP {
            let w = wp.add(kg * PANEL * K_GROUP);
            let w0 = _mm512_load_si512(w as *const _);
            let w1 = _mm512_load_si512(w.add(64) as *const _);
            let w2 = _mm512_load_si512(w.add(128) as *const _);
            let w3 = _mm512_load_si512(w.add(192) as *const _);
            for r in 0..R {
                let a = _mm512_set1_epi32(
                    (ap.add(r * kp + kg * K_GROUP) as *const i32).read_unaligned(),
                );
                acc[r][0] = _mm512_dpbusd_epi32(acc[r][0], a, w0);
                acc[r][1] = _mm512_dpbusd_epi32(acc[r][1], a, w1);
                acc[r][2] = _mm512_dpbusd_epi32(acc[r][2], a, w2);
                acc[r][3] = _mm512_dpbusd_epi32(acc[r][3], a, w3);
            }
        }
        for r in 0..R {
            for j in 0..4 {
                _mm512_storeu_si512(tile[r].as_mut_ptr().add(j * 16) as *mut _, acc[r][j]);
            }
        }
    }

    /// AVX-VNNI: the 256-bit `vpdpbusd`. One register is 8 columns, so a
    /// panel is 8 registers wide; it is done 16 columns at a time, which
    /// keeps the R × 2 accumulators in registers.
    pub fn tile_avx_vnni(
        rows: &[u8],
        kp: usize,
        mr: usize,
        panel: &[u8],
        tile: &mut [[i32; PANEL]; MR],
    ) {
        // SAFETY: only selected when the CPU reports avx2 and avxvnni.
        unsafe {
            match mr {
                4 => avx_vnni::<4>(rows, kp, panel, tile),
                3 => avx_vnni::<3>(rows, kp, panel, tile),
                2 => avx_vnni::<2>(rows, kp, panel, tile),
                _ => avx_vnni::<1>(rows, kp, panel, tile),
            }
        }
    }

    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn avx_vnni<const R: usize>(
        rows: &[u8],
        kp: usize,
        panel: &[u8],
        tile: &mut [[i32; PANEL]; MR],
    ) {
        let groups = kp / K_GROUP;
        let wp = panel.as_ptr();
        let ap = rows.as_ptr();
        for jb in 0..4 {
            let mut acc0 = [_mm256_setzero_si256(); R];
            let mut acc1 = [_mm256_setzero_si256(); R];
            let mut w = wp.add(jb * groups * 64);
            for kg in 0..groups {
                let w0 = _mm256_load_si256(w as *const _);
                let w1 = _mm256_load_si256(w.add(32) as *const _);
                for r in 0..R {
                    let a = _mm256_set1_epi32(
                        (ap.add(r * kp + kg * K_GROUP) as *const i32).read_unaligned(),
                    );
                    acc0[r] = _mm256_dpbusd_avx_epi32(acc0[r], a, w0);
                    acc1[r] = _mm256_dpbusd_avx_epi32(acc1[r], a, w1);
                }
                w = w.add(64);
            }
            for r in 0..R {
                let t = tile[r].as_mut_ptr().add(jb * 16);
                _mm256_storeu_si256(t as *mut _, acc0[r]);
                _mm256_storeu_si256(t.add(8) as *mut _, acc1[r]);
            }
        }
    }

    /// AVX2: widen to 16 bits and use `vpmaddwd`, which is exact (unlike
    /// `vpmaddubsw`, whose 16-bit pair sums saturate for these ranges).
    pub fn tile_avx2(
        rows: &[u8],
        kp: usize,
        mr: usize,
        panel: &[u8],
        tile: &mut [[i32; PANEL]; MR],
    ) {
        // SAFETY: only selected when the CPU reports avx2.
        unsafe {
            match mr {
                4 => avx2::<4>(rows, kp, panel, tile),
                3 => avx2::<3>(rows, kp, panel, tile),
                2 => avx2::<2>(rows, kp, panel, tile),
                _ => avx2::<1>(rows, kp, panel, tile),
            }
        }
    }

    thread_local! {
        /// The tile's rows widened to `i16`, one `u64` (4 × `i16`) per k group.
        static WIDE: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    #[target_feature(enable = "avx2")]
    unsafe fn avx2<const R: usize>(
        rows: &[u8],
        kp: usize,
        panel: &[u8],
        tile: &mut [[i32; PANEL]; MR],
    ) {
        // The packed group holds, per column, 4 consecutive k bytes. One
        // 128-bit load = 4 columns × 4 k. Widened to 16 bits that is one
        // 256-bit register of (column, k pair) i16 pairs:
        //   c0(k0,k1) c0(k2,k3) c1(k0,k1) c1(k2,k3) ... (columns 0..3)
        // `vpmaddwd` with a = (a_k0,a_k1, a_k2,a_k3) repeated gives, per
        // column, two partial sums in adjacent lanes; they are added at the
        // end by a horizontal pair add.
        //
        // The rows are widened once per tile, so a row's 4 k values are one
        // `vpbroadcastq` load. The 64 columns are packed in 8-column contiguous
        // sub-panels so each K-loop streams 32 contiguous bytes per step with
        // R × 2 accumulators staying in registers.
        let groups = kp / K_GROUP;
        WIDE.with(|cell| {
            let mut wide = cell.borrow_mut();
            if wide.len() < R * groups {
                wide.resize(R * groups, 0);
            }
            let ap = rows.as_ptr();
            let dst = wide.as_mut_ptr();
            for r in 0..R {
                let src = ap.add(r * kp);
                let out = dst.add(r * groups) as *mut u8;
                let mut b = 0;
                while b + 16 <= kp {
                    let v = _mm256_cvtepu8_epi16(_mm_loadu_si128(src.add(b) as *const _));
                    _mm256_storeu_si256(out.add(b * 2) as *mut _, v);
                    b += 16;
                }
                while b < kp {
                    (out.add(b * 2) as *mut u16).write_unaligned(u16::from(*src.add(b)));
                    b += 1;
                }
            }
            let wa = wide.as_ptr();
            let wp = panel.as_ptr();
            for jb in 0..8 {
                let mut acc0 = [_mm256_setzero_si256(); R];
                let mut acc1 = [_mm256_setzero_si256(); R];
                let mut w = wp.add(jb * groups * 32);
                for kg in 0..groups {
                    let w0 = _mm256_cvtepu8_epi16(_mm_load_si128(w as *const _));
                    let w1 = _mm256_cvtepu8_epi16(_mm_load_si128(w.add(16) as *const _));
                    for r in 0..R {
                        let a = _mm256_set1_epi64x(*(wa.add(r * groups + kg) as *const i64));
                        acc0[r] = _mm256_add_epi32(acc0[r], _mm256_madd_epi16(a, w0));
                        acc1[r] = _mm256_add_epi32(acc1[r], _mm256_madd_epi16(a, w1));
                    }
                    w = w.add(32);
                }
                for r in 0..R {
                    // lanes: c0a c0b c1a c1b | c2a c2b c3a c3b, same for c4..c7.
                    // hadd(acc0, acc1): c0 c1 c4 c5 | c2 c3 c6 c7.
                    let s = _mm256_hadd_epi32(acc0[r], acc1[r]);
                    let s = _mm256_permute4x64_epi64(s, 0b11_01_10_00);
                    _mm256_storeu_si256(tile[r].as_mut_ptr().add(jb * 8) as *mut _, s);
                }
            }
        });
    }
}

/// Intel AMX: 2 × 2 tiles of 16 rows × 16 columns per step, written with
/// inline assembly (the AMX intrinsics are not available on stable Rust).
///
/// `tdpbusd` multiplies unsigned bytes of A by signed bytes of B, like
/// `vpdpbusd`, and reads B as `[k / 4][columns][4 k]`, which is the packed
/// weight layout: a B tile is 16 k groups of 16 columns with a row stride of
/// one panel row (`PANEL * 4` bytes).
#[cfg(target_arch = "x86_64")]
mod amx {
    use super::{Correction, PackedWeights, QuantizedRows, K_GROUP, PANEL};
    use std::arch::asm;
    use std::arch::x86_64::__cpuid_count;
    use std::cell::Cell;

    /// `k` bytes per A tile row.
    pub const K_STEP: usize = 64;
    /// Rows per block (two A tiles).
    const BLOCK_ROWS: usize = 32;
    /// Bytes from one k group of a panel to the next.
    const B_STRIDE: usize = PANEL * K_GROUP;

    /// True when the CPU has AMX-TILE and AMX-INT8 and the kernel lets this
    /// process use the tile registers (Linux asks for that permission once).
    pub fn available() -> bool {
        use std::sync::OnceLock;
        static OK: OnceLock<bool> = OnceLock::new();
        *OK.get_or_init(|| {
            let l7 = __cpuid_count(7, 0);
            let tile = l7.edx & (1 << 24) != 0;
            let int8 = l7.edx & (1 << 25) != 0;
            tile && int8 && request_permission()
        })
    }

    #[cfg(target_os = "linux")]
    fn request_permission() -> bool {
        const ARCH_REQ_XCOMP_PERM: libc::c_long = 0x1023;
        const XFEATURE_XTILEDATA: libc::c_long = 18;
        // SAFETY: arch_prctl with these arguments only changes this
        // process's permission to use the AMX state.
        unsafe {
            libc::syscall(
                libc::SYS_arch_prctl,
                ARCH_REQ_XCOMP_PERM,
                XFEATURE_XTILEDATA,
            ) == 0
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn request_permission() -> bool {
        // Other systems either grant AMX without a request or do not
        // support it; without a way to ask, stay on VNNI.
        false
    }

    /// The 64-byte tile configuration `ldtilecfg` reads.
    #[repr(C, align(64))]
    struct TileConfig {
        palette: u8,
        start_row: u8,
        reserved: [u8; 14],
        colsb: [u16; 16],
        rows: [u8; 16],
    }

    impl TileConfig {
        /// tmm0..3: C (r0, r0, r1, r1 rows of 16 i32), tmm4/5: A (r0/r1 rows
        /// of 64 bytes), tmm6/7: B (16 rows of 64 bytes).
        fn new(r0: u8, r1: u8) -> Self {
            let mut c = Self {
                palette: 1,
                start_row: 0,
                reserved: [0; 14],
                colsb: [0; 16],
                rows: [0; 16],
            };
            let mut set = |t: usize, rows: u8| {
                if rows > 0 {
                    c.rows[t] = rows;
                    c.colsb[t] = 64;
                }
            };
            set(0, r0);
            set(1, r0);
            set(2, r1);
            set(3, r1);
            set(4, r0);
            set(5, r1);
            set(6, 16);
            set(7, 16);
            c
        }
    }

    thread_local! {
        /// The (r0, r1) row counts of the configuration this thread loaded.
        static LOADED: Cell<(u8, u8)> = const { Cell::new((0, 0)) };
    }

    pub fn release() {
        LOADED.with(|l| {
            if l.get() != (0, 0) {
                // SAFETY: a configuration is loaded on this thread.
                unsafe { asm!("tilerelease", options(nostack, nomem)) };
                l.set((0, 0));
            }
        });
    }

    /// [`super::qgemm_tile`] with AMX. `kp` is a multiple of [`K_STEP`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn tile(
        a: &QuantizedRows<'_>,
        w: &PackedWeights,
        corr: &Correction<'_>,
        out: *mut f32,
        p: usize,
        m0: usize,
        m1: usize,
    ) {
        let kp = w.k_padded();
        let steps = kp / K_STEP;
        #[repr(align(64))]
        #[allow(dead_code)]
        struct AlignTile([[i32; PANEL]; BLOCK_ROWS]);
        // 32 rows × 64 columns of i32 sums (64B-aligned for `tilestored`,
        // uninitialized to avoid an 8 KiB memset LLVM cannot elide across `asm!`).
        let mut c = std::mem::MaybeUninit::<AlignTile>::uninit();
        let panel = w.panel(p).as_ptr();
        let col0 = p * PANEL;
        let mut m = m0;
        while m < m1 {
            let rows = BLOCK_ROWS.min(m1 - m);
            let r0 = rows.min(16) as u8;
            let r1 = (rows - r0 as usize) as u8;
            LOADED.with(|l| {
                if l.get() != (r0, r1) {
                    let cfg = TileConfig::new(r0, r1);
                    asm!("ldtilecfg [{}]", in(reg) &cfg, options(nostack, readonly));
                    l.set((r0, r1));
                }
            });
            let a0 = a.data.as_ptr().add(m * kp);
            let cp = c.as_mut_ptr() as *mut u8;
            for half in 0..2 {
                let b = panel.add(half * 32 * K_GROUP);
                let cdst = cp.add(half * 32 * 4);
                if r1 > 0 {
                    block_2x2(a0, a0.add(16 * kp), kp, b, steps, cdst);
                } else {
                    block_1x2(a0, kp, b, steps, cdst);
                }
            }
            let c_rows = std::slice::from_raw_parts(c.as_ptr() as *const [i32; PANEL], rows);
            for (r, acc) in c_rows.iter().enumerate() {
                corr.apply(m + r, col0, acc, out);
            }
            m += rows;
        }
    }

    /// Fused GeGLU panel pair with AMX. `kp` is a multiple of [`K_STEP`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn tile_geglu(
        a: &QuantizedRows<'_>,
        w: &PackedWeights,
        corr_a: &Correction<'_>,
        corr_b: &Correction<'_>,
        out: *mut f32,
        pa: usize,
        pb: usize,
        inter: usize,
        m0: usize,
        m1: usize,
    ) {
        let kp = w.k_padded();
        let steps = kp / K_STEP;
        #[repr(align(64))]
        #[allow(dead_code)]
        struct AlignTile([[i32; PANEL]; BLOCK_ROWS]);
        let mut ca = std::mem::MaybeUninit::<AlignTile>::uninit();
        let mut cb = std::mem::MaybeUninit::<AlignTile>::uninit();
        let panel_a = w.panel(pa).as_ptr();
        let panel_b = w.panel(pb).as_ptr();
        let col_a = pa * PANEL;
        let col_b = pb * PANEL;
        let mut buf_a = [0.0f32; PANEL];
        let mut buf_b = [0.0f32; PANEL];
        let mut m = m0;
        while m < m1 {
            let rows = BLOCK_ROWS.min(m1 - m);
            let r0 = rows.min(16) as u8;
            let r1 = (rows - r0 as usize) as u8;
            LOADED.with(|l| {
                if l.get() != (r0, r1) {
                    let cfg = TileConfig::new(r0, r1);
                    asm!("ldtilecfg [{}]", in(reg) &cfg, options(nostack, readonly));
                    l.set((r0, r1));
                }
            });
            let a0 = a.data.as_ptr().add(m * kp);
            for (panel, c_out) in [
                (panel_a, ca.as_mut_ptr() as *mut u8),
                (panel_b, cb.as_mut_ptr() as *mut u8),
            ] {
                for half in 0..2 {
                    let b = panel.add(half * 32 * K_GROUP);
                    let cdst = c_out.add(half * 32 * 4);
                    if r1 > 0 {
                        block_2x2(a0, a0.add(16 * kp), kp, b, steps, cdst);
                    } else {
                        block_1x2(a0, kp, b, steps, cdst);
                    }
                }
            }
            let ca_rows = std::slice::from_raw_parts(ca.as_ptr() as *const [i32; PANEL], rows);
            let cb_rows = std::slice::from_raw_parts(cb.as_ptr() as *const [i32; PANEL], rows);
            for r in 0..rows {
                corr_a.apply_slice(m + r, col_a, &ca_rows[r], &mut buf_a);
                corr_b.apply_slice(m + r, col_b, &cb_rows[r], &mut buf_b);
                let dst = std::slice::from_raw_parts_mut(out.add((m + r) * inter + col_a), PANEL);
                for c in 0..PANEL {
                    dst[c] = buf_a[c] * buf_b[c];
                }
            }
            m += rows;
        }
    }

    /// C (32 × 32 i32, row stride 256 bytes) = A0/A1 (16 rows each) × B (two
    /// 16-column tiles), over `steps` blocks of 64 k.
    #[inline(always)]
    unsafe fn block_2x2(
        a0: *const u8,
        a1: *const u8,
        a_stride: usize,
        b: *const u8,
        steps: usize,
        c: *mut u8,
    ) {
        asm!(
            "tilezero tmm0",
            "tilezero tmm1",
            "tilezero tmm2",
            "tilezero tmm3",
            "2:",
            "tileloadd tmm4, [{a0} + {ast}*1]",
            "tileloadd tmm5, [{a1} + {ast}*1]",
            "tileloadd tmm6, [{b} + {bs}*1]",
            "tileloadd tmm7, [{b} + {bs}*1 + 64]",
            "tdpbusd tmm0, tmm4, tmm6",
            "tdpbusd tmm1, tmm4, tmm7",
            "tdpbusd tmm2, tmm5, tmm6",
            "tdpbusd tmm3, tmm5, tmm7",
            "add {a0}, 64",
            "add {a1}, 64",
            "add {b}, {bstep}",
            "dec {n}",
            "jnz 2b",
            "tilestored [{c} + {cs}*1], tmm0",
            "tilestored [{c} + {cs}*1 + 64], tmm1",
            "add {c}, {chalf}",
            "tilestored [{c} + {cs}*1], tmm2",
            "tilestored [{c} + {cs}*1 + 64], tmm3",
            a0 = inout(reg) a0 => _,
            a1 = inout(reg) a1 => _,
            b = inout(reg) b => _,
            n = inout(reg) steps => _,
            c = inout(reg) c => _,
            ast = in(reg) a_stride,
            bs = in(reg) B_STRIDE,
            bstep = in(reg) 16 * B_STRIDE,
            cs = in(reg) PANEL * 4,
            chalf = in(reg) 16 * PANEL * 4,
            options(nostack),
        );
    }

    /// [`block_2x2`] for a block of at most 16 rows.
    #[inline(always)]
    unsafe fn block_1x2(a0: *const u8, a_stride: usize, b: *const u8, steps: usize, c: *mut u8) {
        asm!(
            "tilezero tmm0",
            "tilezero tmm1",
            "2:",
            "tileloadd tmm4, [{a0} + {ast}*1]",
            "tileloadd tmm6, [{b} + {bs}*1]",
            "tileloadd tmm7, [{b} + {bs}*1 + 64]",
            "tdpbusd tmm0, tmm4, tmm6",
            "tdpbusd tmm1, tmm4, tmm7",
            "add {a0}, 64",
            "add {b}, {bstep}",
            "dec {n}",
            "jnz 2b",
            "tilestored [{c} + {cs}*1], tmm0",
            "tilestored [{c} + {cs}*1 + 64], tmm1",
            a0 = inout(reg) a0 => _,
            b = inout(reg) b => _,
            n = inout(reg) steps => _,
            c = in(reg) c,
            ast = in(reg) a_stride,
            bs = in(reg) B_STRIDE,
            bstep = in(reg) 16 * B_STRIDE,
            cs = in(reg) PANEL * 4,
            options(nostack),
        );
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{K_GROUP, MR, PANEL};
    use std::arch::aarch64::*;

    /// NEON: widening `u8 × u8 → u16` multiplies, pairwise-added into `u32`,
    /// blocked 4 rows × 16 columns over contiguous 16-column sub-panels.
    pub fn tile(rows: &[u8], kp: usize, mr: usize, panel: &[u8], tile: &mut [[i32; PANEL]; MR]) {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe {
            match mr {
                4 => neon_base::<4>(rows, kp, panel, tile),
                3 => neon_base::<3>(rows, kp, panel, tile),
                2 => neon_base::<2>(rows, kp, panel, tile),
                _ => neon_base::<1>(rows, kp, panel, tile),
            }
        }
    }

    unsafe fn neon_base<const R: usize>(
        rows: &[u8],
        kp: usize,
        panel: &[u8],
        tile: &mut [[i32; PANEL]; MR],
    ) {
        let groups = kp / K_GROUP;
        let (ap, wp) = (rows.as_ptr(), panel.as_ptr());
        for jb in 0..PANEL / 16 {
            let (mut c0, mut c1, mut c2, mut c3) = (
                [vdupq_n_u32(0); R],
                [vdupq_n_u32(0); R],
                [vdupq_n_u32(0); R],
                [vdupq_n_u32(0); R],
            );
            let mut w = wp.add(jb * groups * 64);
            for kg in 0..groups {
                let w0 = vld1q_u8(w);
                let w1 = vld1q_u8(w.add(16));
                let w2 = vld1q_u8(w.add(32));
                let w3 = vld1q_u8(w.add(48));
                for r in 0..R {
                    let a4 = (ap.add(r * kp + kg * K_GROUP) as *const u32).read_unaligned();
                    let a = vreinterpretq_u8_u32(vdupq_n_u32(a4));
                    let al = vget_low_u8(a);
                    c0[r] = vaddq_u32(
                        c0[r],
                        vpaddq_u32(
                            vpaddlq_u16(vmull_u8(al, vget_low_u8(w0))),
                            vpaddlq_u16(vmull_high_u8(a, w0)),
                        ),
                    );
                    c1[r] = vaddq_u32(
                        c1[r],
                        vpaddq_u32(
                            vpaddlq_u16(vmull_u8(al, vget_low_u8(w1))),
                            vpaddlq_u16(vmull_high_u8(a, w1)),
                        ),
                    );
                    c2[r] = vaddq_u32(
                        c2[r],
                        vpaddq_u32(
                            vpaddlq_u16(vmull_u8(al, vget_low_u8(w2))),
                            vpaddlq_u16(vmull_high_u8(a, w2)),
                        ),
                    );
                    c3[r] = vaddq_u32(
                        c3[r],
                        vpaddq_u32(
                            vpaddlq_u16(vmull_u8(al, vget_low_u8(w3))),
                            vpaddlq_u16(vmull_high_u8(a, w3)),
                        ),
                    );
                }
                w = w.add(64);
            }
            for r in 0..R {
                let t = tile[r].as_mut_ptr().add(jb * 16);
                vst1q_s32(t, vreinterpretq_s32_u32(c0[r]));
                vst1q_s32(t.add(4), vreinterpretq_s32_u32(c1[r]));
                vst1q_s32(t.add(8), vreinterpretq_s32_u32(c2[r]));
                vst1q_s32(t.add(12), vreinterpretq_s32_u32(c3[r]));
            }
        }
    }

    /// `udot`: one instruction multiplies 4 columns × 4 k of the packed
    /// panel by a row's 4 k and adds into the 4 columns' `u32` sums. The
    /// panel is done 16 columns at a time (R × 4 accumulators), and a row's
    /// next 4 k groups are one load, used lane by lane.
    pub fn tile_dot(
        rows: &[u8],
        kp: usize,
        mr: usize,
        panel: &[u8],
        tile: &mut [[i32; PANEL]; MR],
    ) {
        // SAFETY: only selected when the CPU reports dotprod.
        unsafe {
            match mr {
                4 => dot::<4>(rows, kp, panel, tile),
                3 => dot::<3>(rows, kp, panel, tile),
                2 => dot::<2>(rows, kp, panel, tile),
                _ => dot::<1>(rows, kp, panel, tile),
            }
        }
    }

    /// `ummla`: 2 rows × 8 k by 8 k × 2 columns into a 2 × 2 block of sums.
    /// A tile is two row pairs × 16 columns (8 column pairs): 16
    /// accumulators. `kp` is a multiple of 4; when it is not one of 8, the
    /// last group reads 4 bytes per row and the panel's zero padding covers
    /// the other 4.
    pub fn tile_i8mm(
        rows: &[u8],
        kp: usize,
        mr: usize,
        panel: &[u8],
        tile: &mut [[i32; PANEL]; MR],
    ) {
        // SAFETY: only selected when the CPU reports i8mm.
        unsafe { i8mm(rows, kp, mr, panel, tile) }
    }

    #[target_feature(enable = "neon,i8mm")]
    unsafe fn i8mm(rows: &[u8], kp: usize, mr: usize, panel: &[u8], tile: &mut [[i32; PANEL]; MR]) {
        // `vmmlaq_u32` is not stable yet; the instruction is.
        macro_rules! ummla {
            ($acc:expr, $a:expr, $b:expr) => {{
                let mut r: uint32x4_t = $acc;
                std::arch::asm!(
                    "ummla {r:v}.4s, {a:v}.16b, {b:v}.16b",
                    r = inout(vreg) r,
                    a = in(vreg) $a,
                    b = in(vreg) $b,
                    options(pure, nomem, nostack, preserves_flags)
                );
                r
            }};
        }
        let full = kp / 8;
        let groups = kp.div_ceil(8);
        let ap = rows.as_ptr();
        // Rows past `mr` repeat the last row; their sums are not stored.
        let row = |i: usize| ap.add(i.min(mr - 1) * kp);
        let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
        let load = |r: *const u8, g: usize| -> uint8x8_t {
            if g < full {
                vld1_u8(r.add(g * 8))
            } else {
                vcreate_u8(u64::from((r.add(g * 8) as *const u32).read_unaligned()))
            }
        };
        let step = 16 * 8;
        for jb in 0..PANEL / 16 {
            let mut lo = [vdupq_n_u32(0); 8];
            let mut hi = [vdupq_n_u32(0); 8];
            let wb = panel.as_ptr().add(jb * groups * step);
            for g in 0..groups {
                let x01 = vcombine_u8(load(r0, g), load(r1, g));
                let x23 = vcombine_u8(load(r2, g), load(r3, g));
                let w = wb.add(g * step);
                for cp in 0..8 {
                    let wv = vld1q_u8(w.add(cp * 16));
                    lo[cp] = ummla!(lo[cp], x01, wv);
                    hi[cp] = ummla!(hi[cp], x23, wv);
                }
            }
            // A block is [ra·c0, ra·c1, rb·c0, rb·c1].
            for cp in 0..8 {
                let c = jb * 16 + cp * 2;
                for (pair, acc) in [(0, lo[cp]), (2, hi[cp])] {
                    let v = vreinterpretq_s32_u32(acc);
                    if pair < mr {
                        vst1_s32(tile[pair].as_mut_ptr().add(c), vget_low_s32(v));
                    }
                    if pair + 1 < mr {
                        vst1_s32(tile[pair + 1].as_mut_ptr().add(c), vget_high_s32(v));
                    }
                }
            }
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    unsafe fn dot<const R: usize>(
        rows: &[u8],
        kp: usize,
        panel: &[u8],
        tile: &mut [[i32; PANEL]; MR],
    ) {
        let groups = kp / K_GROUP;
        let (ap, wp) = (rows.as_ptr(), panel.as_ptr());
        let step = 16 * K_GROUP;
        for jb in 0..PANEL / 16 {
            let (mut c0, mut c1, mut c2, mut c3) = (
                [vdupq_n_u32(0); R],
                [vdupq_n_u32(0); R],
                [vdupq_n_u32(0); R],
                [vdupq_n_u32(0); R],
            );
            let wb = wp.add(jb * groups * step);
            macro_rules! lane {
                ($l:literal, $kg:expr, $av:expr) => {{
                    let w = wb.add(($kg + $l) * step);
                    let (w0, w1, w2, w3) = (
                        vld1q_u8(w),
                        vld1q_u8(w.add(16)),
                        vld1q_u8(w.add(32)),
                        vld1q_u8(w.add(48)),
                    );
                    for r in 0..R {
                        c0[r] = vdotq_laneq_u32::<$l>(c0[r], w0, $av[r]);
                        c1[r] = vdotq_laneq_u32::<$l>(c1[r], w1, $av[r]);
                        c2[r] = vdotq_laneq_u32::<$l>(c2[r], w2, $av[r]);
                        c3[r] = vdotq_laneq_u32::<$l>(c3[r], w3, $av[r]);
                    }
                }};
            }
            let mut kg = 0;
            while kg + 4 <= groups {
                let mut av = [vdupq_n_u8(0); R];
                for r in 0..R {
                    av[r] = vld1q_u8(ap.add(r * kp + kg * K_GROUP));
                }
                lane!(0, kg, av);
                lane!(1, kg, av);
                lane!(2, kg, av);
                lane!(3, kg, av);
                kg += 4;
            }
            while kg < groups {
                let mut av = [vdupq_n_u8(0); R];
                for r in 0..R {
                    let a4 = (ap.add(r * kp + kg * K_GROUP) as *const u32).read_unaligned();
                    av[r] = vreinterpretq_u8_u32(vdupq_n_u32(a4));
                }
                lane!(0, kg, av);
                kg += 1;
            }
            for r in 0..R {
                let t = tile[r].as_mut_ptr().add(jb * 16);
                vst1q_s32(t, vreinterpretq_s32_u32(c0[r]));
                vst1q_s32(t.add(4), vreinterpretq_s32_u32(c1[r]));
                vst1q_s32(t.add(8), vreinterpretq_s32_u32(c2[r]));
                vst1q_s32(t.add(12), vreinterpretq_s32_u32(c3[r]));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::math;
    use super::super::quant::quantize_rows;
    use super::*;

    /// A small deterministic generator, so the test needs no `rand`.
    fn lcg(seed: &mut u64) -> u32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 33) as u32
    }

    #[allow(clippy::too_many_arguments)]
    fn reference(
        a: &[u8],
        m: usize,
        kp: usize,
        za: u8,
        sa: f32,
        w: &[u8],
        k: usize,
        n: usize,
        zw: u8,
        sw: f32,
        bias: &[f32],
    ) -> Vec<f32> {
        let mut out = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0i64;
                for kk in 0..k {
                    acc += (i64::from(a[i * kp + kk]) - i64::from(za))
                        * (i64::from(w[kk * n + j]) - i64::from(zw));
                }
                out[i * n + j] = acc as i32 as f32 * (sa * sw) + bias[j];
            }
        }
        out
    }

    #[test]
    fn every_kernel_equals_the_integer_reference() {
        let mut seed = 7u64;
        for &(m, k, n) in &[
            (1, 4, 64),
            (3, 7, 70),
            (10, 384, 384),
            (5, 33, 129),
            (9, 1536, 64),
            (40, 384, 128),
            (17, 64, 70),
            (33, 128, 64),
        ] {
            for &(za, zw) in &[(0u8, 0u8), (128, 127), (255, 3), (17, 255)] {
                let kp = pad_k(k);
                let w: Vec<u8> = (0..k * n).map(|_| lcg(&mut seed) as u8).collect();
                let x: Vec<f32> = (0..m * k)
                    .map(|_| (lcg(&mut seed) % 1000) as f32 / 100.0 - 5.0)
                    .collect();
                let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
                let qa = QParams {
                    scale: 0.05,
                    zero_point: za,
                };
                let mut a = vec![0u8; m * kp];
                let mut sums = vec![0i32; m];
                quantize_rows(&x, m, k, kp, qa, &mut a, &mut sums);
                // Force edge values into a few cells.
                a[0] = 255;
                sums[0] = a[..k].iter().map(|&v| i32::from(v)).sum();
                let qw = QParams {
                    scale: 0.02,
                    zero_point: zw,
                };
                let want = reference(&a, m, kp, za, qa.scale, &w, k, n, zw, qw.scale, &bias);
                for isa in Isa::available() {
                    let pw = PackedWeights::pack(&w, k, n, qw, isa);
                    let row_q = vec![qa; m];
                    let rows = QuantizedRows {
                        data: &a,
                        row_sums: &sums,
                        m,
                        row_q: &row_q,
                    };
                    let mut out = vec![f32::NAN; m * n];
                    unsafe {
                        qgemm_panels(&rows, &pw, Some(&bias), out.as_mut_ptr(), 0, pw.panels())
                    };
                    assert_eq!(out, want, "isa {isa:?} m={m} k={k} n={n} za={za} zw={zw}");
                }
            }
        }
    }

    #[test]
    fn per_column_weights_equal_the_integer_reference() {
        let mut seed = 11u64;
        for &(m, k, n) in &[(1, 4, 64), (5, 33, 129), (10, 384, 384), (9, 1536, 70)] {
            let kp = pad_k(k);
            let w: Vec<u8> = (0..k * n).map(|_| lcg(&mut seed) as u8).collect();
            let zw: Vec<u8> = (0..n).map(|_| lcg(&mut seed) as u8).collect();
            let sw: Vec<f32> = (0..n).map(|c| 0.001 + c as f32 * 1e-4).collect();
            let x: Vec<f32> = (0..m * k)
                .map(|_| (lcg(&mut seed) % 1000) as f32 / 100.0 - 5.0)
                .collect();
            let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
            let qa = QParams {
                scale: 0.05,
                zero_point: 131,
            };
            let mut a = vec![0u8; m * kp];
            let mut sums = vec![0i32; m];
            quantize_rows(&x, m, k, kp, qa, &mut a, &mut sums);
            let mut want = vec![0f32; m * n];
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0i64;
                    for kk in 0..k {
                        acc += (i64::from(a[i * kp + kk]) - i64::from(qa.zero_point))
                            * (i64::from(w[kk * n + j]) - i64::from(zw[j]));
                    }
                    want[i * n + j] = acc as i32 as f32 * (qa.scale * sw[j]) + bias[j];
                }
            }
            for isa in Isa::available() {
                let pw = PackedWeights::pack_per_column(&w, k, n, &sw, &zw, isa);
                assert!(pw.per_col.is_some());
                let row_q = vec![qa; m];
                let rows = QuantizedRows {
                    data: &a,
                    row_sums: &sums,
                    m,
                    row_q: &row_q,
                };
                let mut out = vec![f32::NAN; m * n];
                unsafe { qgemm_panels(&rows, &pw, Some(&bias), out.as_mut_ptr(), 0, pw.panels()) };
                assert_eq!(out, want, "isa {isa:?} m={m} k={k} n={n}");
            }
        }
    }

    #[test]
    fn pack_nt_relu_and_zero_dim_qgemm() {
        let mut seed = 77u64;
        let (m, k, n) = (5, 37, 70);
        let kp = pad_k(k);
        let w_kn: Vec<u8> = (0..k * n).map(|_| lcg(&mut seed) as u8).collect();
        let mut w_nt = vec![0u8; n * k];
        for r in 0..k {
            for c in 0..n {
                w_nt[c * k + r] = w_kn[r * n + c];
            }
        }
        let x: Vec<f32> = (0..m * k)
            .map(|_| (lcg(&mut seed) % 1000) as f32 / 100.0 - 5.0)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.02 - 0.5).collect();
        let qa = QParams {
            scale: 0.04,
            zero_point: 127,
        };
        let qw = QParams {
            scale: 0.02,
            zero_point: 128,
        };
        let mut a = vec![0u8; m * kp];
        let mut sums = vec![0i32; m];
        quantize_rows(&x, m, k, kp, qa, &mut a, &mut sums);
        let row_q = vec![qa; m];
        let rows = QuantizedRows {
            data: &a,
            row_sums: &sums,
            m,
            row_q: &row_q,
        };

        for isa in Isa::available() {
            let p_kn = PackedWeights::pack(&w_kn, k, n, qw, isa);
            let p_nt = PackedWeights::pack_nt(&w_nt, k, n, qw, isa);
            let mut out_kn = vec![0f32; m * n];
            let mut out_nt = vec![0f32; m * n];
            qgemm(&rows, &p_kn, Some(&bias), Epilogue::Plain, &mut out_kn);
            qgemm(&rows, &p_nt, Some(&bias), Epilogue::Plain, &mut out_nt);
            assert_eq!(out_kn, out_nt, "pack_nt must equal pack for {isa:?}");

            let mut out_relu = vec![0f32; m * n];
            qgemm(&rows, &p_nt, Some(&bias), Epilogue::Relu, &mut out_relu);
            for (&plain, &relued) in out_kn.iter().zip(&out_relu) {
                let want = plain.max(0.0);
                assert_eq!(
                    relued.to_bits(),
                    want.to_bits(),
                    "ReLU mismatch for {isa:?}"
                );
            }

            // Zero-dimension edge cases must not panic or UB.
            let p_k0 = PackedWeights::pack_nt(&[], 0, 4, qw, isa);
            let empty_rows = QuantizedRows {
                data: &[],
                row_sums: &[0, 0],
                m: 2,
                row_q: &[qa, qa],
            };
            let mut out_k0 = vec![-1.0f32; 8];
            qgemm(&empty_rows, &p_k0, None, Epilogue::Relu, &mut out_k0);
            assert!(out_k0.iter().all(|&v| v.to_bits() == 0.0f32.to_bits()));
        }
    }

    /// The fused gated multiply gives what the plain multiply, the GELU of the
    /// first half and the product give, on every ISA and for both kinds of
    /// weight quantization.
    #[test]
    fn geglu_tile_equals_the_separate_steps() {
        let (m, k, inter) = (37, 48, 2 * PANEL);
        let n = 2 * inter;
        let w: Vec<u8> = (0..k * n).map(|i| ((i * 37 + 11) % 256) as u8).collect();
        let bias: Vec<f32> = (0..n).map(|i| (i % 13) as f32 * 0.1 - 0.6).collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i * 29) % 101) as f32 / 25.0 - 2.0)
            .collect();
        let kp = pad_k(k);
        let (mut data, mut row_sums) = (vec![0u8; m * kp], vec![0i32; m]);
        let q = crate::kernels::quant::dynamic_params(&x);
        math::quantize_rows_fast(&x, k, kp, q.scale, q.zero_point, &mut data, &mut row_sums);
        let row_q = vec![q; m];
        let a = QuantizedRows {
            data: &data,
            row_sums: &row_sums,
            m,
            row_q: &row_q,
        };
        let scales: Vec<f32> = (0..n).map(|c| 0.001 + c as f32 * 1e-6).collect();
        let zero_points: Vec<u8> = (0..n).map(|c| (120 + c % 17) as u8).collect();
        for isa in Isa::available() {
            let one = QParams {
                scale: 0.002,
                zero_point: 131,
            };
            for packed in [
                PackedWeights::pack(&w, k, n, one, isa),
                PackedWeights::pack_per_column(&w, k, n, &scales, &zero_points, isa),
            ] {
                for bias in [None, Some(bias.as_slice())] {
                    let mut gated = vec![0f32; m * n];
                    qgemm(&a, &packed, bias, Epilogue::Plain, &mut gated);
                    let mut expected = vec![0f32; m * inter];
                    math::geglu(&gated, inter, &mut expected);

                    let mut got = vec![0f32; m * inter];
                    for p in 0..inter / PANEL {
                        // Two row blocks, the second not a multiple of a tile.
                        for (m0, m1) in [(0, 32), (32, m)] {
                            // SAFETY: `got` has `m * inter` values, and the
                            // calls run one after the other.
                            unsafe {
                                qgemm_geglu_tile(&a, &packed, bias, got.as_mut_ptr(), p, m0, m1);
                            }
                        }
                    }
                    release_tiles();
                    let what = (isa, packed.per_col.is_some(), bias.is_some());
                    assert!(expected == got, "{what:?}");
                }
            }
        }
    }
}
