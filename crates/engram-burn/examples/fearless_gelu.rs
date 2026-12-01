//! Trial: the GELU kernel written with `fearless_simd` against the crate's
//! own (`math::gelu`, autovectorized under `multiversion!`). Checks the
//! outputs are bit-identical and times both.
//!
//! `cargo run --release -p engram-burn --example fearless_gelu`

use std::time::Instant;

use engram_burn::kernels::math;
use fearless_simd::{dispatch, prelude::*, Level};

#[inline(always)]
fn exp_v<S: Simd>(simd: S, x: S::f32s) -> S::f32s {
    let f = |v: f32| S::f32s::splat(simd, v);
    let magic = 12_582_912.0f32;
    let xc = x.clamp(f(-87.33654), f(88.0));
    let nm = xc.mul_add(f(std::f32::consts::LOG2_E), f(magic));
    let n = nm - f(magic);
    let r = (-n).mul_add(f(1.428_606_8e-6), (-n).mul_add(f(0.693_145_75), xc));
    let mut p = f(1.987_569_1e-4);
    for c in [
        1.398_199_9e-3,
        8.333_452e-3,
        4.166_579_6e-2,
        1.666_666_5e-1,
        0.5,
    ] {
        p = p.mul_add(r, f(c));
    }
    let e = p.mul_add(r * r, r) + f(1.0);
    type Bits<S> = <<S as Simd>::f32s as SimdFloat<S>>::Bits;
    let u = |v: u32| Bits::<S>::splat(simd, v);
    let bits = (nm.to_bits() - u(magic.to_bits()) + u(127)) << 23;
    let v = e * S::f32s::from_bits(bits);
    x.simd_lt(f(-87.33654)).select(f(0.0), v)
}

#[inline(always)]
fn erf_v<S: Simd>(simd: S, x: S::f32s) -> S::f32s {
    let f = |v: f32| S::f32s::splat(simd, v);
    let a = x.abs();
    let t = a * a;
    let mut p = f(7.933_494e-5);
    for c in [
        -8.034_846_4e-4,
        5.191_218_6e-3,
        -2.685_54e-2,
        1.128_362_6e-1,
        -3.761_263e-1,
        std::f32::consts::FRAC_2_SQRT_PI,
    ] {
        p = p.mul_add(t, f(c));
    }
    let small = a * p;
    let mut q = f(-4.104_853_7e-8);
    for c in [
        9.603_848e-7,
        -8.218_798e-6,
        1.227_925_1e-5,
        3.765_638_4e-4,
        -4.206_083e-3,
        2.548_406_8e-2,
        -1.090_252_5e-1,
        -6.325_818_3e-1,
        -1.129_922,
        2.640_036e-4,
    ] {
        q = q.mul_add(a, f(c));
    }
    let large = f(1.0) - exp_v(simd, q);
    let r = a
        .simd_lt(f(1.0))
        .select(small, a.simd_lt(f(4.0)).select(large, f(1.0)));
    r.copysign(x)
}

#[inline(always)]
fn gelu_kernel<S: Simd>(simd: S, x: &mut [f32]) {
    let n = S::f32s::LEN;
    let mut chunks = x.chunks_exact_mut(n);
    for c in &mut chunks {
        let v = S::f32s::from_slice(simd, c);
        let e = erf_v(
            simd,
            v * S::f32s::splat(simd, std::f32::consts::FRAC_1_SQRT_2),
        );
        let g = (v * (e + S::f32s::splat(simd, 1.0))) * S::f32s::splat(simd, 0.5);
        g.store_slice(c);
    }
    let tail = chunks.into_remainder();
    if !tail.is_empty() {
        // The tail through the same vector code on a padded copy, so it
        // rounds as the body does.
        let mut buf = vec![0f32; n];
        buf[..tail.len()].copy_from_slice(tail);
        gelu_kernel(simd, &mut buf);
        tail.copy_from_slice(&buf[..tail.len()]);
    }
}

fn gelu_fearless(x: &mut [f32]) {
    dispatch!(Level::new(), simd => gelu_kernel(simd, x))
}

fn best(mut f: impl FnMut(), reps: usize) -> f64 {
    let mut b = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        f();
        b = b.min(t.elapsed().as_secs_f64() * 1e3);
    }
    b
}

fn main() {
    let n = 186 * 1536;
    let src: Vec<f32> = (0..n)
        .map(|i| ((i * 7919) % 20001) as f32 / 2000.0 - 5.0)
        .collect();
    let level = dispatch!(Level::new(), simd => simd.level());
    println!("fearless_simd level: {level:?}");
    let (mut a, mut b) = (src.clone(), src.clone());
    math::gelu(&mut a);
    gelu_fearless(&mut b);
    let diff = a
        .iter()
        .zip(&b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    println!("values differing in any bit: {diff} of {n}");
    for _ in 0..3 {
        let t_own = best(
            || {
                a.copy_from_slice(&src);
                math::gelu(&mut a)
            },
            50,
        );
        let t_fs = best(
            || {
                b.copy_from_slice(&src);
                gelu_fearless(&mut b)
            },
            50,
        );
        println!(
            "gelu {n} values: own {:.2} ns/value, fearless_simd {:.2} ns/value",
            t_own * 1e6 / n as f64,
            t_fs * 1e6 / n as f64
        );
    }
}
