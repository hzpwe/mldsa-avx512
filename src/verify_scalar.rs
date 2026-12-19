#![allow(clippy::needless_range_loop)] // index loops kept deliberately in SIMD/NTT hot paths for codegen
//! Scalar FIPS 204 ML-DSA-44 verification reference implementation.

use crate::keccak_scalar::{Shake128Scalar, Shake256Scalar, SHAKE128_RATE, SHAKE256_RATE};
use crate::ntt_scalar::{
    caddq, invntt_tomont_scalar, ntt_scalar, pointwise_acc_montgomery_scalar,
    pointwise_montgomery_scalar, reduce32,
};
use crate::params::{
    BETA, C_TILDE_BYTES, GAMMA1, K, L, MU_BYTES, N, PK_BYTES, POLYT1_PACKED_BYTES,
    POLYW1_PACKED_BYTES, POLYZ_PACKED_BYTES, SEED_BYTES, SIG_BYTES, TAU, TR_BYTES,
};
use crate::poly::{
    polyt1_unpack_shiftl, polyvecl_unpack_z_chknorm, polyw1_pack, rej_uniform, unpack_hints,
    use_hint_scalar,
};

pub fn sample_in_ball_scalar(c: &mut [i32; N], c_tilde: &[u8; C_TILDE_BYTES]) {
    let mut shake = Shake256Scalar::new();
    shake.absorb(c_tilde);
    shake.finalize();
    let mut buf = [0u8; SHAKE256_RATE];
    shake.squeeze_block(&mut buf);

    let mut signs = u64::from_le_bytes(buf[0..8].try_into().unwrap());
    let mut pos = 8usize;
    *c = [0i32; N];

    for i in (N - TAU)..N {
        let b = loop {
            if pos >= SHAKE256_RATE {
                shake.squeeze_block(&mut buf);
                pos = 0;
            }
            let v = buf[pos] as usize;
            pos += 1;
            if v <= i {
                break v;
            }
        };
        c[i] = c[b];
        c[b] = 1 - 2 * ((signs & 1) as i32);
        signs >>= 1;
    }
}

pub fn expand_a_entry_scalar(a: &mut [i32; N], rho: &[u8; SEED_BYTES], row: u8, col: u8) {
    let mut shake = Shake128Scalar::new();
    let mut seed = [0u8; SEED_BYTES + 2];
    seed[..SEED_BYTES].copy_from_slice(rho);
    seed[SEED_BYTES] = col;
    seed[SEED_BYTES + 1] = row;
    shake.absorb(&seed);
    shake.finalize();

    let mut buf = [0u8; SHAKE128_RATE * 5];
    for b in 0..5 {
        let mut blk = [0u8; SHAKE128_RATE];
        shake.squeeze_block(&mut blk);
        buf[b * SHAKE128_RATE..(b + 1) * SHAKE128_RATE].copy_from_slice(&blk);
    }
    let mut ctr = rej_uniform(a, &buf);
    while ctr < N {
        let mut blk = [0u8; SHAKE128_RATE];
        shake.squeeze_block(&mut blk);
        ctr += rej_uniform(&mut a[ctr..], &blk);
    }
}

/// Compute tr = SHAKE256(pk, 64) and mu = SHAKE256(tr || M', 64) for external Pure ML-DSA.
#[inline]
pub fn compute_mu_external_scalar(pk: &[u8; PK_BYTES], msg: &[u8], ctx: &[u8]) -> Option<[u8; MU_BYTES]> {
    if ctx.len() > 255 {
        return None;
    }
    let mut tr = [0u8; TR_BYTES];
    let mut s1 = Shake256Scalar::new();
    s1.absorb(pk);
    s1.finalize();
    s1.squeeze(&mut tr);

    let mut mu = [0u8; MU_BYTES];
    let mut s2 = Shake256Scalar::new();
    s2.absorb(&tr);
    let prefix = [0u8, ctx.len() as u8];
    s2.absorb(&prefix);
    s2.absorb(ctx);
    s2.absorb(msg);
    s2.finalize();
    s2.squeeze(&mut mu);
    Some(mu)
}

/// Compute tr = SHAKE256(pk, 64) and mu = SHAKE256(tr || msg, 64) for internal ML-DSA.
#[inline]
pub fn compute_mu_internal_scalar(pk: &[u8; PK_BYTES], msg: &[u8]) -> [u8; MU_BYTES] {
    let mut tr = [0u8; TR_BYTES];
    let mut s1 = Shake256Scalar::new();
    s1.absorb(pk);
    s1.finalize();
    s1.squeeze(&mut tr);

    let mut mu = [0u8; MU_BYTES];
    let mut s2 = Shake256Scalar::new();
    s2.absorb(&tr);
    s2.absorb(msg);
    s2.finalize();
    s2.squeeze(&mut mu);
    mu
}

/// Verify ML-DSA-44 given precomputed 64-byte mu.
pub fn verify_mu_scalar(pk: &[u8; PK_BYTES], mu: &[u8; MU_BYTES], sig: &[u8; SIG_BYTES]) -> bool {
    let c_tilde: &[u8; C_TILDE_BYTES] = sig[0..C_TILDE_BYTES].try_into().unwrap();
    let sig_z = &sig[C_TILDE_BYTES..C_TILDE_BYTES + L * POLYZ_PACKED_BYTES];
    let sig_h = &sig[C_TILDE_BYTES + L * POLYZ_PACKED_BYTES..SIG_BYTES];

    let mut z = [[0i32; N]; L];
    if !polyvecl_unpack_z_chknorm(&mut z, sig_z, GAMMA1 - BETA) {
        return false;
    }

    let mut h = [[0u8; N]; K];
    if !unpack_hints(&mut h, sig_h) {
        return false;
    }

    let mut c = [0i32; N];
    sample_in_ball_scalar(&mut c, c_tilde);
    ntt_scalar(&mut c);

    for j in 0..L {
        ntt_scalar(&mut z[j]);
    }

    let rho: &[u8; SEED_BYTES] = pk[0..SEED_BYTES].try_into().unwrap();
    let mut w1_packed = [0u8; K * POLYW1_PACKED_BYTES];

    for i in 0..K {
        let mut acc = [0i32; N];
        let mut a_ij = [0i32; N];
        for j in 0..L {
            expand_a_entry_scalar(&mut a_ij, rho, i as u8, j as u8);
            if j == 0 {
                pointwise_montgomery_scalar(&mut acc, &a_ij, &z[0]);
            } else {
                pointwise_acc_montgomery_scalar(&mut acc, &a_ij, &z[j]);
            }
        }

        let mut t1 = [0i32; N];
        polyt1_unpack_shiftl(
            &mut t1,
            &pk[SEED_BYTES + i * POLYT1_PACKED_BYTES..SEED_BYTES + (i + 1) * POLYT1_PACKED_BYTES],
        );
        ntt_scalar(&mut t1);
        let mut ct1 = [0i32; N];
        pointwise_montgomery_scalar(&mut ct1, &c, &t1);

        for idx in 0..N {
            acc[idx] = reduce32(acc[idx] - ct1[idx]);
        }
        invntt_tomont_scalar(&mut acc);

        let mut w1 = [0i32; N];
        for idx in 0..N {
            let v = caddq(reduce32(acc[idx]));
            w1[idx] = use_hint_scalar(v, h[i][idx]);
        }
        polyw1_pack(&mut w1_packed[i * POLYW1_PACKED_BYTES..(i + 1) * POLYW1_PACKED_BYTES], &w1);
    }

    let mut c_tilde_prime = [0u8; C_TILDE_BYTES];
    let mut s = Shake256Scalar::new();
    s.absorb(mu);
    s.absorb(&w1_packed);
    s.finalize();
    s.squeeze(&mut c_tilde_prime);

    c_tilde_prime == *c_tilde
}

pub fn verify_scalar(pk: &[u8; PK_BYTES], msg: &[u8], ctx: &[u8], sig: &[u8; SIG_BYTES]) -> bool {
    let Some(mu) = compute_mu_external_scalar(pk, msg, ctx) else {
        return false;
    };
    verify_mu_scalar(pk, &mu, sig)
}

pub fn verify_internal_scalar(pk: &[u8; PK_BYTES], msg: &[u8], sig: &[u8; SIG_BYTES]) -> bool {
    let mu = compute_mu_internal_scalar(pk, msg);
    verify_mu_scalar(pk, &mu, sig)
}
