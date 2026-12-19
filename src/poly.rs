#![allow(clippy::needless_range_loop)] // index loops kept deliberately in SIMD/NTT hot paths for codegen
//! Polynomial packing, unpacking, hint decoding, UseHint, and norm checks.

use crate::params::{D, GAMMA1, GAMMA2, K, L, N, OMEGA, POLYT1_PACKED_BYTES, POLYW1_PACKED_BYTES, POLYZ_PACKED_BYTES, Q};

#[inline]
pub fn polyt1_unpack(r: &mut [i32; N], a: &[u8]) {
    debug_assert!(a.len() >= POLYT1_PACKED_BYTES);
    for i in 0..(N / 4) {
        let base = 5 * i;
        let b0 = a[base] as u32;
        let b1 = a[base + 1] as u32;
        let b2 = a[base + 2] as u32;
        let b3 = a[base + 3] as u32;
        let b4 = a[base + 4] as u32;
        r[4 * i]     = ((b0 | (b1 << 8)) & 0x3FF) as i32;
        r[4 * i + 1] = (((b1 >> 2) | (b2 << 6)) & 0x3FF) as i32;
        r[4 * i + 2] = (((b2 >> 4) | (b3 << 4)) & 0x3FF) as i32;
        r[4 * i + 3] = (((b3 >> 6) | (b4 << 2)) & 0x3FF) as i32;
    }
}

#[inline]
pub fn polyt1_unpack_shiftl(r: &mut [i32; N], a: &[u8]) {
    debug_assert!(a.len() >= POLYT1_PACKED_BYTES);
    for i in 0..(N / 4) {
        let base = 5 * i;
        let b0 = a[base] as u32;
        let b1 = a[base + 1] as u32;
        let b2 = a[base + 2] as u32;
        let b3 = a[base + 3] as u32;
        let b4 = a[base + 4] as u32;
        r[4 * i]     = (((b0 | (b1 << 8)) & 0x3FF) << D) as i32;
        r[4 * i + 1] = ((((b1 >> 2) | (b2 << 6)) & 0x3FF) << D) as i32;
        r[4 * i + 2] = ((((b2 >> 4) | (b3 << 4)) & 0x3FF) << D) as i32;
        r[4 * i + 3] = ((((b3 >> 6) | (b4 << 2)) & 0x3FF) << D) as i32;
    }
}

#[inline]
pub fn polyz_unpack(r: &mut [i32; N], a: &[u8]) {
    debug_assert!(a.len() >= POLYZ_PACKED_BYTES);
    for i in 0..(N / 4) {
        let base = 9 * i;
        let b0 = a[base] as u32;
        let b1 = a[base + 1] as u32;
        let b2 = a[base + 2] as u32;
        let b3 = a[base + 3] as u32;
        let b4 = a[base + 4] as u32;
        let b5 = a[base + 5] as u32;
        let b6 = a[base + 6] as u32;
        let b7 = a[base + 7] as u32;
        let b8 = a[base + 8] as u32;

        let t0 = (b0 | (b1 << 8) | (b2 << 16)) & 0x3FFFF;
        let t1 = ((b2 >> 2) | (b3 << 6) | (b4 << 14)) & 0x3FFFF;
        let t2 = ((b4 >> 4) | (b5 << 4) | (b6 << 12)) & 0x3FFFF;
        let t3 = ((b6 >> 6) | (b7 << 2) | (b8 << 10)) & 0x3FFFF;

        r[4 * i]     = GAMMA1 - (t0 as i32);
        r[4 * i + 1] = GAMMA1 - (t1 as i32);
        r[4 * i + 2] = GAMMA1 - (t2 as i32);
        r[4 * i + 3] = GAMMA1 - (t3 as i32);
    }
}

/// Returns true iff all coefficients satisfy |a[i]| < bound.
#[inline]
pub fn poly_chknorm(a: &[i32; N], bound: i32) -> bool {
    for &c in a.iter() {
        let t = c >> 31;
        let abs = c - (t & (2 * c));
        if abs >= bound {
            return false;
        }
    }
    true
}

/// Unpack z and check ||z||_inf < bound in one pass.
#[inline]
pub fn polyvecl_unpack_z_chknorm(z: &mut [[i32; N]; L], sig_z: &[u8], bound: i32) -> bool {
    for i in 0..L {
        polyz_unpack(&mut z[i], &sig_z[i * POLYZ_PACKED_BYTES..(i + 1) * POLYZ_PACKED_BYTES]);
        if !poly_chknorm(&z[i], bound) {
            return false;
        }
    }
    true
}

/// FIPS 204 Algorithm 21: HintBitUnpack. Returns false if malformed.
#[inline]
pub fn unpack_hints(h: &mut [[u8; N]; K], sig_h: &[u8]) -> bool {
    debug_assert!(sig_h.len() == OMEGA + K);
    let mut k = 0usize;
    for i in 0..K {
        h[i] = [0u8; N];
        let limit = sig_h[OMEGA + i] as usize;
        if limit < k || limit > OMEGA {
            return false;
        }
        let first = k;
        while k < limit {
            if k > first && sig_h[k] <= sig_h[k - 1] {
                return false;
            }
            h[i][sig_h[k] as usize] = 1;
            k += 1;
        }
    }
    for j in k..OMEGA {
        if sig_h[j] != 0 {
            return false;
        }
    }
    true
}

/// FIPS 204 Decompose for GAMMA2 = (Q - 1) / 88 = 95232. Input a must be in [0, Q - 1].
#[inline(always)]
pub fn decompose_scalar(a: i32) -> (i32, i32) {
    let mut a1 = (a + 127) >> 7;
    a1 = (a1 * 11275 + (1 << 23)) >> 24;
    a1 ^= ((43 - a1) >> 31) & a1;
    let mut a0 = a - a1 * 2 * GAMMA2;
    a0 -= (((Q - 1) / 2 - a0) >> 31) & Q;
    (a0, a1)
}

/// FIPS 204 Algorithm 40: UseHint for GAMMA2 = (Q - 1) / 88. Input a must be in [0, Q - 1].
#[inline(always)]
pub fn use_hint_scalar(a: i32, hint: u8) -> i32 {
    let (a0, a1) = decompose_scalar(a);
    if hint == 0 {
        return a1;
    }
    if a0 > 0 {
        if a1 == 43 { 0 } else { a1 + 1 }
    } else {
        if a1 == 0 { 43 } else { a1 - 1 }
    }
}

/// Pack w1 polynomial (each coeff in 0..43, 6 bits per coeff) into 192 bytes.
#[inline]
pub fn polyw1_pack(r: &mut [u8], a: &[i32; N]) {
    debug_assert!(r.len() >= POLYW1_PACKED_BYTES);
    for i in 0..(N / 4) {
        let a0 = a[4 * i] as u8;
        let a1 = a[4 * i + 1] as u8;
        let a2 = a[4 * i + 2] as u8;
        let a3 = a[4 * i + 3] as u8;
        r[3 * i]     = a0 | (a1 << 6);
        r[3 * i + 1] = (a1 >> 2) | (a2 << 4);
        r[3 * i + 2] = (a2 >> 4) | (a3 << 2);
    }
}

/// Rejection-sample 256 coefficients in [0, Q-1] from SHAKE128 stream bytes.
/// Returns number of coefficients written (up to N).
#[inline]
pub fn rej_uniform(a: &mut [i32], buf: &[u8]) -> usize {
    let mut ctr = 0usize;
    let mut pos = 0usize;
    let len = a.len();
    let buflen = buf.len();
    let ptr = buf.as_ptr();
    while ctr < len && pos + 4 <= buflen {
        let t = unsafe { (ptr.add(pos) as *const u32).read_unaligned() } & 0x7F_FFFF;
        pos += 3;
        if (t as i32) < Q {
            unsafe { *a.get_unchecked_mut(ctr) = t as i32; }
            ctr += 1;
        }
    }
    while ctr < len && pos + 3 <= buflen {
        let mut t = buf[pos] as u32;
        t |= (buf[pos + 1] as u32) << 8;
        t |= (buf[pos + 2] as u32) << 16;
        t &= 0x7F_FFFF;
        pos += 3;
        if (t as i32) < Q {
            a[ctr] = t as i32;
            ctr += 1;
        }
    }
    ctr
}
