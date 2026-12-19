#![allow(clippy::needless_range_loop)] // index loops kept deliberately in SIMD/NTT hot paths for codegen
//! Scalar Montgomery arithmetic and NTT / INTT for FIPS 204 ML-DSA-44.

use crate::params::{INVNTT_F, N, Q, QINV, ZETAS};

#[inline(always)]
pub fn montgomery_reduce(a: i64) -> i32 {
    let t = (a as i32).wrapping_mul(QINV) as i64;
    ((a - t * (Q as i64)) >> 32) as i32
}

#[inline(always)]
pub fn reduce32(a: i32) -> i32 {
    let t = (a + (1 << 22)) >> 23;
    a - t * Q
}

#[inline(always)]
pub fn caddq(a: i32) -> i32 {
    a + ((a >> 31) & Q)
}

pub fn ntt_scalar(a: &mut [i32; N]) {
    let mut k = 0usize;
    let mut len = 128usize;
    while len > 0 {
        let mut start = 0usize;
        while start < N {
            k += 1;
            let zeta = ZETAS[k] as i64;
            for j in start..(start + len) {
                let t = montgomery_reduce(zeta * (a[j + len] as i64));
                a[j + len] = a[j] - t;
                a[j] += t;
            }
            start += 2 * len;
        }
        len >>= 1;
    }
}

pub fn invntt_tomont_scalar(a: &mut [i32; N]) {
    let mut k = 256usize;
    let mut len = 1usize;
    while len < N {
        let mut start = 0usize;
        while start < N {
            k -= 1;
            let zeta = -(ZETAS[k] as i64);
            for j in start..(start + len) {
                let t = a[j];
                a[j] = t + a[j + len];
                a[j + len] = t - a[j + len];
                a[j + len] = montgomery_reduce(zeta * (a[j + len] as i64));
            }
            start += 2 * len;
        }
        len <<= 1;
    }
    let f = INVNTT_F as i64;
    for j in 0..N {
        a[j] = montgomery_reduce(f * (a[j] as i64));
    }
}

#[inline]
pub fn pointwise_montgomery_scalar(c: &mut [i32; N], a: &[i32; N], b: &[i32; N]) {
    for i in 0..N {
        c[i] = montgomery_reduce((a[i] as i64) * (b[i] as i64));
    }
}

#[inline]
pub fn pointwise_acc_montgomery_scalar(acc: &mut [i32; N], a: &[i32; N], b: &[i32; N]) {
    for i in 0..N {
        acc[i] += montgomery_reduce((a[i] as i64) * (b[i] as i64));
    }
}
