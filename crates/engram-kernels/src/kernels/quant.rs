//! Dynamic uint8 quantization, with the exact rules of ONNX Runtime's
//! `DynamicQuantizeLinear` (`onnxruntime/core/providers/cpu/quantization/
//! dynamicquantizelinear.cc` and `GetQuantizationParameter`):
//!
//! ```text
//! min   = min(0, min(x))            max = max(0, max(x))
//! scale = (max - min) / 255         (1.0 when max == min)
//! zp    = round_half_away(clamp(0 - min / scale, 0, 255))
//! q     = clamp(round_half_even(x / scale) + zp, 0, 255)
//! ```
//!
//! The zero point uses `std::round` (half away from zero) and the values use
//! the CPU's round-to-nearest-even conversion, so both rounding modes are
//! reproduced here. Matching these rules is what lets the integer matrix
//! multiply that follows produce the same integers as ONNX Runtime.

/// Scale and zero point of one quantized tensor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QParams {
    pub scale: f32,
    pub zero_point: u8,
}

/// Quantization parameters for `x`, as `DynamicQuantizeLinear` computes them.
pub fn dynamic_params(x: &[f32]) -> QParams {
    let (mut lo, mut hi) = (0f32, 0f32);
    for &v in x {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    params_from_range(lo, hi)
}

/// [`dynamic_params`] from a known range. `lo <= 0 <= hi` is enforced here.
pub fn params_from_range(lo: f32, hi: f32) -> QParams {
    let lo = if lo.is_finite() { lo.min(0.0) } else { 0.0 };
    let hi = if hi.is_finite() { hi.max(0.0) } else { 0.0 };
    let raw_scale = (hi - lo) / 255.0;
    if !raw_scale.is_finite() || raw_scale < f32::MIN_POSITIVE || !(1.0 / raw_scale).is_finite() {
        return QParams {
            scale: 1.0,
            zero_point: 0,
        };
    }
    let zp = (0.0 - lo / raw_scale).clamp(0.0, 255.0).round();
    QParams {
        scale: raw_scale,
        zero_point: zp as u8,
    }
}

/// Quantizes one value with `p`.
#[inline(always)]
pub fn quantize_one(v: f32, p: QParams) -> u8 {
    let q = (v / p.scale).round_ties_even() + f32::from(p.zero_point);
    q.clamp(0.0, 255.0) as u8
}

/// Quantizes a `[rows, k]` row-major matrix into `out` (`[rows, k_padded]`,
/// padding columns set to 0) and returns each row's sum of quantized values.
///
/// The padding is 0, not the zero point: a padded column must add nothing to
/// the integer dot product, and the zero-point corrections use the real `k`.
pub fn quantize_rows(
    x: &[f32],
    rows: usize,
    k: usize,
    k_padded: usize,
    p: QParams,
    out: &mut [u8],
    row_sums: &mut [i32],
) {
    debug_assert_eq!(x.len(), rows * k);
    debug_assert!(out.len() >= rows * k_padded);
    debug_assert!(row_sums.len() >= rows);
    let inv_zp = f32::from(p.zero_point);
    for r in 0..rows {
        let src = &x[r * k..(r + 1) * k];
        let dst = &mut out[r * k_padded..(r + 1) * k_padded];
        let mut sum = 0i32;
        for (d, &v) in dst.iter_mut().zip(src) {
            let q = ((v / p.scale).round_ties_even() + inv_zp).clamp(0.0, 255.0) as u8;
            *d = q;
            sum += i32::from(q);
        }
        dst[k..].fill(0);
        row_sums[r] = sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn params_match_the_onnx_rules() {
        // From the ONNX DynamicQuantizeLinear reference test: x in [-1, 2].
        let x = [0.0, 2.0, -3.0, -2.5, 1.34, 0.5];
        let p = dynamic_params(&x);
        assert_eq!(p.scale, 5.0 / 255.0);
        assert_eq!(p.zero_point, 153);
        let q: Vec<u8> = x.iter().map(|&v| quantize_one(v, p)).collect();
        assert_eq!(q, vec![153, 255, 0, 26, 221, 179]);
    }

    #[test]
    fn all_positive_and_all_negative_inputs() {
        // ONNX reference: [1, 2.1, 1.3, 2.5, 3.34, 4.0, 1.5, 2.6, 3.9, 4.0, 3.0, 2.345]
        let x = [
            1.0, 2.1, 1.3, 2.5, 3.34, 4.0, 1.5, 2.6, 3.9, 4.0, 3.0, 2.345,
        ];
        let p = dynamic_params(&x);
        assert_eq!(p.zero_point, 0);
        let q: Vec<u8> = x.iter().map(|&v| quantize_one(v, p)).collect();
        assert_eq!(
            q,
            vec![64, 134, 83, 159, 213, 255, 96, 166, 249, 255, 191, 149]
        );

        // ONNX reference: [-1, -2.1, -1.3, -2.5, -3.34, -4.0, ...]
        let x = [
            -1.0, -2.1, -1.3, -2.5, -3.34, -4.0, -1.5, -2.6, -3.9, -4.0, -3.0, -2.345,
        ];
        let p = dynamic_params(&x);
        assert_eq!(p.zero_point, 255);
        let q: Vec<u8> = x.iter().map(|&v| quantize_one(v, p)).collect();
        assert_eq!(q, vec![191, 121, 172, 96, 42, 0, 159, 89, 6, 0, 64, 106]);
    }

    #[test]
    fn all_zero_input_uses_scale_one() {
        let p = dynamic_params(&[0.0; 4]);
        assert_eq!(
            p,
            QParams {
                scale: 1.0,
                zero_point: 0
            }
        );
    }

    #[test]
    fn rows_are_padded_with_zero_and_summed() {
        let x = [1.0f32, -1.0, 0.5, 0.25, 0.0, -0.5];
        let p = dynamic_params(&x);
        let mut out = [9u8; 8];
        let mut sums = [0i32; 2];
        quantize_rows(&x, 2, 3, 4, p, &mut out, &mut sums);
        assert_eq!(out[3], 0);
        assert_eq!(out[7], 0);
        for r in 0..2 {
            let want: Vec<u8> = x[r * 3..r * 3 + 3]
                .iter()
                .map(|&v| quantize_one(v, p))
                .collect();
            assert_eq!(&out[r * 4..r * 4 + 3], want.as_slice());
            assert_eq!(sums[r], want.iter().map(|&v| i32::from(v)).sum::<i32>());
        }
    }
}
