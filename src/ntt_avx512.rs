#![allow(clippy::needless_range_loop)] // index loops kept deliberately in SIMD/NTT hot paths for codegen
//! 16-lane AVX-512 Montgomery NTT, INTT, pointwise ops, UseHint, and norm check.
//! Entire 256-coefficient polynomial lives in 16 ZMM registers (zero stack spills).

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::params::{GAMMA2, INVNTT_F, N, Q, QINV, ZETAS};

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn mont_mul_16x(a: __m512i, b: __m512i, q: __m512i, qinv: __m512i) -> __m512i {
    let a_odd = _mm512_srli_epi64(a, 32);
    let b_odd = _mm512_srli_epi64(b, 32);
    let p_even = _mm512_mul_epi32(a, b);
    let p_odd = _mm512_mul_epi32(a_odd, b_odd);
    let t_even = _mm512_mul_epi32(p_even, qinv);
    let t_odd = _mm512_mul_epi32(p_odd, qinv);
    let u_even = _mm512_mul_epi32(t_even, q);
    let u_odd = _mm512_mul_epi32(t_odd, q);
    let r_even = _mm512_sub_epi64(p_even, u_even);
    let r_odd = _mm512_sub_epi64(p_odd, u_odd);
    let r_even_lo = _mm512_srli_epi64(r_even, 32);
    _mm512_mask_mov_epi32(r_even_lo, 0xAAAA, r_odd)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn ct_butterfly(a: &mut __m512i, b: &mut __m512i, zeta: __m512i, q: __m512i, qinv: __m512i) {
    let t = mont_mul_16x(*b, zeta, q, qinv);
    *b = _mm512_sub_epi32(*a, t);
    *a = _mm512_add_epi32(*a, t);
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn gs_butterfly(a: &mut __m512i, b: &mut __m512i, zeta: __m512i, q: __m512i, qinv: __m512i) {
    let sum = _mm512_add_epi32(*a, *b);
    let diff = _mm512_sub_epi32(*a, *b);
    *a = sum;
    *b = mont_mul_16x(diff, zeta, q, qinv);
}

// Permute tables for pair-transposing two ZMM registers (v0, v1) at len = 4, 2, 1.
// Indices 0..15 select from first source, 16..31 select from second source.
const IDX_L5_LO: [i32; 16] = [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27];
const IDX_L5_HI: [i32; 16] = [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31];
const IDX_L5_U0: [i32; 16] = [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23];
const IDX_L5_U1: [i32; 16] = [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31];

const IDX_L6_LO: [i32; 16] = [0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29];
const IDX_L6_HI: [i32; 16] = [2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31];
const IDX_L6_U0: [i32; 16] = [0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23];
const IDX_L6_U1: [i32; 16] = [8, 9, 24, 25, 10, 11, 26, 27, 12, 13, 28, 29, 14, 15, 30, 31];

const IDX_L7_LO: [i32; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30];
const IDX_L7_HI: [i32; 16] = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31];
const IDX_L7_U0: [i32; 16] = [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23];
const IDX_L7_U1: [i32; 16] = [8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31];

///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn ntt_avx512(a: &mut [i32; N]) {
    let q = _mm512_set1_epi32(Q);
    let qinv = _mm512_set1_epi32(QINV);

    let ptr = a.as_mut_ptr();
    let mut v = [_mm512_setzero_si512(); 16];
    for i in 0..16 {
        v[i] = _mm512_loadu_si512(ptr.add(i * 16) as *const __m512i);
    }

    // Layer 0: len = 128, zeta = ZETAS[1]
    {
        let z = _mm512_set1_epi32(ZETAS[1]);
        for j in 0..8 {
            let (mut a0, mut b0) = (v[j], v[j + 8]);
            ct_butterfly(&mut a0, &mut b0, z, q, qinv);
            v[j] = a0;
            v[j + 8] = b0;
        }
    }

    // Layer 1: len = 64, zetas = ZETAS[2..4]
    for g in 0..2 {
        let z = _mm512_set1_epi32(ZETAS[2 + g]);
        let base = g * 8;
        for j in 0..4 {
            let (mut a0, mut b0) = (v[base + j], v[base + j + 4]);
            ct_butterfly(&mut a0, &mut b0, z, q, qinv);
            v[base + j] = a0;
            v[base + j + 4] = b0;
        }
    }

    // Layer 2: len = 32, zetas = ZETAS[4..8]
    for g in 0..4 {
        let z = _mm512_set1_epi32(ZETAS[4 + g]);
        let base = g * 4;
        for j in 0..2 {
            let (mut a0, mut b0) = (v[base + j], v[base + j + 2]);
            ct_butterfly(&mut a0, &mut b0, z, q, qinv);
            v[base + j] = a0;
            v[base + j + 2] = b0;
        }
    }

    // Layer 3: len = 16, zetas = ZETAS[8..16]
    for g in 0..8 {
        let z = _mm512_set1_epi32(ZETAS[8 + g]);
        let (mut a0, mut b0) = (v[2 * g], v[2 * g + 1]);
        ct_butterfly(&mut a0, &mut b0, z, q, qinv);
        v[2 * g] = a0;
        v[2 * g + 1] = b0;
    }

    // Layer 4: len = 8, zetas = ZETAS[16..32]
    for g in 0..8 {
        let z0 = ZETAS[16 + 2 * g];
        let z1 = ZETAS[16 + 2 * g + 1];
        let z = _mm512_set_epi32(z1, z1, z1, z1, z1, z1, z1, z1, z0, z0, z0, z0, z0, z0, z0, z0);
        let mut lo = _mm512_shuffle_i32x4::<0x44>(v[2 * g], v[2 * g + 1]);
        let mut hi = _mm512_shuffle_i32x4::<0xEE>(v[2 * g], v[2 * g + 1]);
        ct_butterfly(&mut lo, &mut hi, z, q, qinv);
        v[2 * g] = _mm512_shuffle_i32x4::<0x44>(lo, hi);
        v[2 * g + 1] = _mm512_shuffle_i32x4::<0xEE>(lo, hi);
    }

    // Layer 5: len = 4, zetas = ZETAS[32..64]
    {
        let idx_lo = _mm512_loadu_si512(IDX_L5_LO.as_ptr() as *const __m512i);
        let idx_hi = _mm512_loadu_si512(IDX_L5_HI.as_ptr() as *const __m512i);
        let idx_u0 = _mm512_loadu_si512(IDX_L5_U0.as_ptr() as *const __m512i);
        let idx_u1 = _mm512_loadu_si512(IDX_L5_U1.as_ptr() as *const __m512i);
        for g in 0..8 {
            let zb = 32 + 4 * g;
            let (z0, z1, z2, z3) = (ZETAS[zb], ZETAS[zb + 1], ZETAS[zb + 2], ZETAS[zb + 3]);
            let z = _mm512_set_epi32(z3, z3, z3, z3, z2, z2, z2, z2, z1, z1, z1, z1, z0, z0, z0, z0);
            let mut lo = _mm512_permutex2var_epi32(v[2 * g], idx_lo, v[2 * g + 1]);
            let mut hi = _mm512_permutex2var_epi32(v[2 * g], idx_hi, v[2 * g + 1]);
            ct_butterfly(&mut lo, &mut hi, z, q, qinv);
            v[2 * g] = _mm512_permutex2var_epi32(lo, idx_u0, hi);
            v[2 * g + 1] = _mm512_permutex2var_epi32(lo, idx_u1, hi);
        }
    }

    // Layer 6: len = 2, zetas = ZETAS[64..128]
    {
        let idx_lo = _mm512_loadu_si512(IDX_L6_LO.as_ptr() as *const __m512i);
        let idx_hi = _mm512_loadu_si512(IDX_L6_HI.as_ptr() as *const __m512i);
        let idx_u0 = _mm512_loadu_si512(IDX_L6_U0.as_ptr() as *const __m512i);
        let idx_u1 = _mm512_loadu_si512(IDX_L6_U1.as_ptr() as *const __m512i);
        for g in 0..8 {
            let zb = 64 + 8 * g;
            let z = _mm512_set_epi32(
                ZETAS[zb + 7], ZETAS[zb + 7], ZETAS[zb + 6], ZETAS[zb + 6],
                ZETAS[zb + 5], ZETAS[zb + 5], ZETAS[zb + 4], ZETAS[zb + 4],
                ZETAS[zb + 3], ZETAS[zb + 3], ZETAS[zb + 2], ZETAS[zb + 2],
                ZETAS[zb + 1], ZETAS[zb + 1], ZETAS[zb],     ZETAS[zb],
            );
            let mut lo = _mm512_permutex2var_epi32(v[2 * g], idx_lo, v[2 * g + 1]);
            let mut hi = _mm512_permutex2var_epi32(v[2 * g], idx_hi, v[2 * g + 1]);
            ct_butterfly(&mut lo, &mut hi, z, q, qinv);
            v[2 * g] = _mm512_permutex2var_epi32(lo, idx_u0, hi);
            v[2 * g + 1] = _mm512_permutex2var_epi32(lo, idx_u1, hi);
        }
    }

    // Layer 7: len = 1, zetas = ZETAS[128..256]
    {
        let idx_lo = _mm512_loadu_si512(IDX_L7_LO.as_ptr() as *const __m512i);
        let idx_hi = _mm512_loadu_si512(IDX_L7_HI.as_ptr() as *const __m512i);
        let idx_u0 = _mm512_loadu_si512(IDX_L7_U0.as_ptr() as *const __m512i);
        let idx_u1 = _mm512_loadu_si512(IDX_L7_U1.as_ptr() as *const __m512i);
        for g in 0..8 {
            let z = _mm512_loadu_si512(ZETAS.as_ptr().add(128 + 16 * g) as *const __m512i);
            let mut lo = _mm512_permutex2var_epi32(v[2 * g], idx_lo, v[2 * g + 1]);
            let mut hi = _mm512_permutex2var_epi32(v[2 * g], idx_hi, v[2 * g + 1]);
            ct_butterfly(&mut lo, &mut hi, z, q, qinv);
            v[2 * g] = _mm512_permutex2var_epi32(lo, idx_u0, hi);
            v[2 * g + 1] = _mm512_permutex2var_epi32(lo, idx_u1, hi);
        }
    }

    for i in 0..16 {
        _mm512_storeu_si512(ptr.add(i * 16) as *mut __m512i, v[i]);
    }
}

///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn invntt_tomont_avx512(a: &mut [i32; N]) {
    let q = _mm512_set1_epi32(Q);
    let qinv = _mm512_set1_epi32(QINV);
    let zero = _mm512_setzero_si512();

    let ptr = a.as_mut_ptr();
    let mut v = [_mm512_setzero_si512(); 16];
    for i in 0..16 {
        v[i] = _mm512_loadu_si512(ptr.add(i * 16) as *const __m512i);
    }

    // Layer 7 (len = 1): k goes 255 down to 128, so group g uses -ZETAS[255 - 16*g - i]
    {
        let idx_lo = _mm512_loadu_si512(IDX_L7_LO.as_ptr() as *const __m512i);
        let idx_hi = _mm512_loadu_si512(IDX_L7_HI.as_ptr() as *const __m512i);
        let idx_u0 = _mm512_loadu_si512(IDX_L7_U0.as_ptr() as *const __m512i);
        let idx_u1 = _mm512_loadu_si512(IDX_L7_U1.as_ptr() as *const __m512i);
        let rev16 = _mm512_set_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        for g in 0..8 {
            let raw = _mm512_loadu_si512(ZETAS.as_ptr().add(256 - 16 * (g + 1)) as *const __m512i);
            let z = _mm512_sub_epi32(zero, _mm512_permutexvar_epi32(rev16, raw));
            let mut lo = _mm512_permutex2var_epi32(v[2 * g], idx_lo, v[2 * g + 1]);
            let mut hi = _mm512_permutex2var_epi32(v[2 * g], idx_hi, v[2 * g + 1]);
            gs_butterfly(&mut lo, &mut hi, z, q, qinv);
            v[2 * g] = _mm512_permutex2var_epi32(lo, idx_u0, hi);
            v[2 * g + 1] = _mm512_permutex2var_epi32(lo, idx_u1, hi);
        }
    }

    // Layer 6 (len = 2): k goes 127 down to 64
    {
        let idx_lo = _mm512_loadu_si512(IDX_L6_LO.as_ptr() as *const __m512i);
        let idx_hi = _mm512_loadu_si512(IDX_L6_HI.as_ptr() as *const __m512i);
        let idx_u0 = _mm512_loadu_si512(IDX_L6_U0.as_ptr() as *const __m512i);
        let idx_u1 = _mm512_loadu_si512(IDX_L6_U1.as_ptr() as *const __m512i);
        for g in 0..8 {
            let zb = 127 - 8 * g;
            let z = _mm512_set_epi32(
                -ZETAS[zb - 7], -ZETAS[zb - 7], -ZETAS[zb - 6], -ZETAS[zb - 6],
                -ZETAS[zb - 5], -ZETAS[zb - 5], -ZETAS[zb - 4], -ZETAS[zb - 4],
                -ZETAS[zb - 3], -ZETAS[zb - 3], -ZETAS[zb - 2], -ZETAS[zb - 2],
                -ZETAS[zb - 1], -ZETAS[zb - 1], -ZETAS[zb],     -ZETAS[zb],
            );
            let mut lo = _mm512_permutex2var_epi32(v[2 * g], idx_lo, v[2 * g + 1]);
            let mut hi = _mm512_permutex2var_epi32(v[2 * g], idx_hi, v[2 * g + 1]);
            gs_butterfly(&mut lo, &mut hi, z, q, qinv);
            v[2 * g] = _mm512_permutex2var_epi32(lo, idx_u0, hi);
            v[2 * g + 1] = _mm512_permutex2var_epi32(lo, idx_u1, hi);
        }
    }

    // Layer 5 (len = 4): k goes 63 down to 32
    {
        let idx_lo = _mm512_loadu_si512(IDX_L5_LO.as_ptr() as *const __m512i);
        let idx_hi = _mm512_loadu_si512(IDX_L5_HI.as_ptr() as *const __m512i);
        let idx_u0 = _mm512_loadu_si512(IDX_L5_U0.as_ptr() as *const __m512i);
        let idx_u1 = _mm512_loadu_si512(IDX_L5_U1.as_ptr() as *const __m512i);
        for g in 0..8 {
            let zb = 63 - 4 * g;
            let (z0, z1, z2, z3) = (-ZETAS[zb], -ZETAS[zb - 1], -ZETAS[zb - 2], -ZETAS[zb - 3]);
            let z = _mm512_set_epi32(z3, z3, z3, z3, z2, z2, z2, z2, z1, z1, z1, z1, z0, z0, z0, z0);
            let mut lo = _mm512_permutex2var_epi32(v[2 * g], idx_lo, v[2 * g + 1]);
            let mut hi = _mm512_permutex2var_epi32(v[2 * g], idx_hi, v[2 * g + 1]);
            gs_butterfly(&mut lo, &mut hi, z, q, qinv);
            v[2 * g] = _mm512_permutex2var_epi32(lo, idx_u0, hi);
            v[2 * g + 1] = _mm512_permutex2var_epi32(lo, idx_u1, hi);
        }
    }

    // Layer 4 (len = 8): k goes 31 down to 16
    for g in 0..8 {
        let z0 = -ZETAS[31 - 2 * g];
        let z1 = -ZETAS[31 - 2 * g - 1];
        let z = _mm512_set_epi32(z1, z1, z1, z1, z1, z1, z1, z1, z0, z0, z0, z0, z0, z0, z0, z0);
        let mut lo = _mm512_shuffle_i32x4::<0x44>(v[2 * g], v[2 * g + 1]);
        let mut hi = _mm512_shuffle_i32x4::<0xEE>(v[2 * g], v[2 * g + 1]);
        gs_butterfly(&mut lo, &mut hi, z, q, qinv);
        v[2 * g] = _mm512_shuffle_i32x4::<0x44>(lo, hi);
        v[2 * g + 1] = _mm512_shuffle_i32x4::<0xEE>(lo, hi);
    }

    // Layer 3 (len = 16): k goes 15 down to 8
    for g in 0..8 {
        let z = _mm512_set1_epi32(-ZETAS[15 - g]);
        let (mut a0, mut b0) = (v[2 * g], v[2 * g + 1]);
        gs_butterfly(&mut a0, &mut b0, z, q, qinv);
        v[2 * g] = a0;
        v[2 * g + 1] = b0;
    }

    // Layer 2 (len = 32): k goes 7 down to 4
    for g in 0..4 {
        let z = _mm512_set1_epi32(-ZETAS[7 - g]);
        let base = g * 4;
        for j in 0..2 {
            let (mut a0, mut b0) = (v[base + j], v[base + j + 2]);
            gs_butterfly(&mut a0, &mut b0, z, q, qinv);
            v[base + j] = a0;
            v[base + j + 2] = b0;
        }
    }

    // Layer 1 (len = 64): k goes 3 down to 2
    for g in 0..2 {
        let z = _mm512_set1_epi32(-ZETAS[3 - g]);
        let base = g * 8;
        for j in 0..4 {
            let (mut a0, mut b0) = (v[base + j], v[base + j + 4]);
            gs_butterfly(&mut a0, &mut b0, z, q, qinv);
            v[base + j] = a0;
            v[base + j + 4] = b0;
        }
    }

    // Layer 0 (len = 128): k = 1
    {
        let z = _mm512_set1_epi32(-ZETAS[1]);
        for j in 0..8 {
            let (mut a0, mut b0) = (v[j], v[j + 8]);
            gs_butterfly(&mut a0, &mut b0, z, q, qinv);
            v[j] = a0;
            v[j + 8] = b0;
        }
    }

    // Final scaling by INVNTT_F
    let f = _mm512_set1_epi32(INVNTT_F);
    for i in 0..16 {
        let r = mont_mul_16x(v[i], f, q, qinv);
        _mm512_storeu_si512(ptr.add(i * 16) as *mut __m512i, r);
    }
}

///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn pointwise_montgomery_avx512(c: &mut [i32; N], a: &[i32; N], b: &[i32; N]) {
    let q = _mm512_set1_epi32(Q);
    let qinv = _mm512_set1_epi32(QINV);
    for i in 0..16 {
        let va = _mm512_loadu_si512(a.as_ptr().add(i * 16) as *const __m512i);
        let vb = _mm512_loadu_si512(b.as_ptr().add(i * 16) as *const __m512i);
        let vc = mont_mul_16x(va, vb, q, qinv);
        _mm512_storeu_si512(c.as_mut_ptr().add(i * 16) as *mut __m512i, vc);
    }
}

///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn pointwise_acc_montgomery_avx512(acc: &mut [i32; N], a: &[i32; N], b: &[i32; N]) {
    let q = _mm512_set1_epi32(Q);
    let qinv = _mm512_set1_epi32(QINV);
    for i in 0..16 {
        let vacc = _mm512_loadu_si512(acc.as_ptr().add(i * 16) as *const __m512i);
        let va = _mm512_loadu_si512(a.as_ptr().add(i * 16) as *const __m512i);
        let vb = _mm512_loadu_si512(b.as_ptr().add(i * 16) as *const __m512i);
        let prod = mont_mul_16x(va, vb, q, qinv);
        let sum = _mm512_add_epi32(vacc, prod);
        _mm512_storeu_si512(acc.as_mut_ptr().add(i * 16) as *mut __m512i, sum);
    }
}

/// acc = reduce32(acc - mont_mul(c, t1)) in 16-lane AVX-512.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn sub_pointwise_reduce32_avx512(acc: &mut [i32; N], c: &[i32; N], t1: &[i32; N]) {
    let q = _mm512_set1_epi32(Q);
    let qinv = _mm512_set1_epi32(QINV);
    let c22 = _mm512_set1_epi32(1 << 22);
    for i in 0..16 {
        let vacc = _mm512_loadu_si512(acc.as_ptr().add(i * 16) as *const __m512i);
        let vc = _mm512_loadu_si512(c.as_ptr().add(i * 16) as *const __m512i);
        let vt1 = _mm512_loadu_si512(t1.as_ptr().add(i * 16) as *const __m512i);
        let prod = mont_mul_16x(vc, vt1, q, qinv);
        let diff = _mm512_sub_epi32(vacc, prod);
        let t = _mm512_srai_epi32(_mm512_add_epi32(diff, c22), 23);
        let red = _mm512_sub_epi32(diff, _mm512_mullo_epi32(t, q));
        _mm512_storeu_si512(acc.as_mut_ptr().add(i * 16) as *mut __m512i, red);
    }
}

/// 16-lane AVX-512 infinity-norm check: returns true iff all |a[i]| < bound.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn poly_chknorm_avx512(a: &[i32; N], bound: i32) -> bool {
    let vbound = _mm512_set1_epi32(bound);
    let mut bad: u16 = 0;
    for i in 0..16 {
        let va = _mm512_loadu_si512(a.as_ptr().add(i * 16) as *const __m512i);
        let vabs = _mm512_abs_epi32(va);
        bad |= _mm512_cmpge_epi32_mask(vabs, vbound);
    }
    bad == 0
}

/// 16-lane AVX-512 reduce32 + caddq + Decompose + UseHint for GAMMA2 = (Q - 1) / 88.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn use_hint_poly_avx512(w1: &mut [i32; N], acc: &[i32; N], h: &[u8; N]) {
    let q = _mm512_set1_epi32(Q);
    let q_half = _mm512_set1_epi32((Q - 1) / 2);
    let c22 = _mm512_set1_epi32(1 << 22);
    let c127 = _mm512_set1_epi32(127);
    let c11275 = _mm512_set1_epi32(11275);
    let c23 = _mm512_set1_epi32(1 << 23);
    let c43 = _mm512_set1_epi32(43);
    let c2g2 = _mm512_set1_epi32(2 * GAMMA2);
    let zero = _mm512_setzero_si512();
    let one = _mm512_set1_epi32(1);

    for i in 0..16 {
        // reduce32 + caddq
        let va = _mm512_loadu_si512(acc.as_ptr().add(i * 16) as *const __m512i);
        let t = _mm512_srai_epi32(_mm512_add_epi32(va, c22), 23);
        let mut r = _mm512_sub_epi32(va, _mm512_mullo_epi32(t, q));
        let neg = _mm512_cmplt_epi32_mask(r, zero);
        r = _mm512_mask_add_epi32(r, neg, r, q);

        // Decompose
        let mut a1 = _mm512_srai_epi32(_mm512_add_epi32(r, c127), 7);
        a1 = _mm512_srai_epi32(_mm512_add_epi32(_mm512_mullo_epi32(a1, c11275), c23), 24);
        let gt43 = _mm512_cmpgt_epi32_mask(a1, c43);
        a1 = _mm512_mask_mov_epi32(a1, gt43, zero);

        let mut a0 = _mm512_sub_epi32(r, _mm512_mullo_epi32(a1, c2g2));
        let gt_half = _mm512_cmpgt_epi32_mask(a0, q_half);
        a0 = _mm512_mask_sub_epi32(a0, gt_half, a0, q);

        // Load 16 hint bytes -> 16-bit mask
        let h_bytes = _mm_loadu_si128(h.as_ptr().add(i * 16) as *const __m128i);
        let h_i32 = _mm512_cvtepu8_epi32(h_bytes);
        let h_mask = _mm512_cmpneq_epi32_mask(h_i32, zero);

        // UseHint
        let pos_mask = _mm512_cmpgt_epi32_mask(a0, zero);
        let inc_mask = h_mask & pos_mask;
        let dec_mask = h_mask & !pos_mask;

        let eq43 = _mm512_cmpeq_epi32_mask(a1, c43);
        let eq0 = _mm512_cmpeq_epi32_mask(a1, zero);

        let a1_inc = _mm512_mask_mov_epi32(_mm512_add_epi32(a1, one), eq43, zero);
        let a1_dec = _mm512_mask_mov_epi32(_mm512_sub_epi32(a1, one), eq0, c43);

        let res = _mm512_mask_mov_epi32(a1, inc_mask, a1_inc);
        let res = _mm512_mask_mov_epi32(res, dec_mask, a1_dec);

        _mm512_storeu_si512(w1.as_mut_ptr().add(i * 16) as *mut __m512i, res);
    }
}
