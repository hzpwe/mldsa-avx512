#![allow(clippy::needless_range_loop)] // index loops kept deliberately in SIMD/NTT hot paths for codegen
//! Single-signature and 8-way batch AVX-512 ML-DSA-44 verification engines.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::keccak_avx512::{
    sample_in_ball_8x, shake128_8x_expand_a_5blocks, shake128_8x_squeeze_block,
    shake256_8x_c_tilde, shake256_8x_fixed, shake256_8x_mu_external,
};
use crate::keccak_scalar::{Shake256Scalar, SHAKE128_RATE};
use crate::ntt_avx512::{
    invntt_tomont_avx512, ntt_avx512, pointwise_acc_montgomery_avx512,
    pointwise_montgomery_avx512, poly_chknorm_avx512, sub_pointwise_reduce32_avx512,
    use_hint_poly_avx512,
};
use crate::params::{
    BETA, C_TILDE_BYTES, GAMMA1, K, L, MU_BYTES, N, PK_BYTES, POLYT1_PACKED_BYTES,
    POLYW1_PACKED_BYTES, POLYZ_PACKED_BYTES, SEED_BYTES, SIG_BYTES, TR_BYTES,
};
use crate::poly::{
    polyt1_unpack_shiftl, polyw1_pack, polyz_unpack, rej_uniform, unpack_hints,
};
use crate::verify_scalar::{
    compute_mu_external_scalar, compute_mu_internal_scalar, sample_in_ball_scalar,
};
use crate::VerifyItem;

/// Single-signature ML-DSA-44 verification with AVX-512:
/// - 8-way AVX-512 SHAKE128 for ExpandA (2 calls cover all 16 matrix polynomials A[0..4][0..4])
/// - 16-lane AVX-512 NTT, INTT, pointwise multiply-accumulate, UseHint, and norm check.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn verify_mu_avx512(
    pk: &[u8; PK_BYTES],
    mu: &[u8; MU_BYTES],
    sig: &[u8; SIG_BYTES],
) -> bool {
    let c_tilde: &[u8; C_TILDE_BYTES] = sig[0..C_TILDE_BYTES].try_into().unwrap();
    let sig_z = &sig[C_TILDE_BYTES..C_TILDE_BYTES + L * POLYZ_PACKED_BYTES];
    let sig_h = &sig[C_TILDE_BYTES + L * POLYZ_PACKED_BYTES..SIG_BYTES];

    let mut z = [[0i32; N]; L];
    for j in 0..L {
        polyz_unpack(&mut z[j], &sig_z[j * POLYZ_PACKED_BYTES..(j + 1) * POLYZ_PACKED_BYTES]);
        if !poly_chknorm_avx512(&z[j], GAMMA1 - BETA) {
            return false;
        }
    }

    let mut h = [[0u8; N]; K];
    if !unpack_hints(&mut h, sig_h) {
        return false;
    }

    let mut c = [0i32; N];
    sample_in_ball_scalar(&mut c, c_tilde);
    ntt_avx512(&mut c);

    for j in 0..L {
        ntt_avx512(&mut z[j]);
    }

    let rho: &[u8; SEED_BYTES] = pk[0..SEED_BYTES].try_into().unwrap();
    let rhos = [rho; 8];
    let mut w1_packed = [0u8; K * POLYW1_PACKED_BYTES];

    // Two 8-way ExpandA calls: first for rows 0..2 (8 polys), second for rows 2..4 (8 polys).
    let mut bufs = [[0u8; SHAKE128_RATE * 5]; 8];
    let mut st = [_mm512_setzero_si512(); 25];
    let mut extra = [[0u8; SHAKE128_RATE]; 8];
    let mut a_polys = [[0i32; N]; 8];

    for half in 0..2usize {
        let r0 = (half * 2) as u8;
        let r1 = r0 + 1;
        let rows = [r0, r0, r0, r0, r1, r1, r1, r1];
        let cols = [0, 1, 2, 3, 0, 1, 2, 3];
        shake128_8x_expand_a_5blocks(rhos, cols, rows, &mut bufs, &mut st);

        let mut counts = [0usize; 8];
        for lane in 0..8 {
            counts[lane] = rej_uniform(&mut a_polys[lane], &bufs[lane]);
        }
        while counts.iter().any(|&c| c < N) {
            shake128_8x_squeeze_block(&mut st, &mut extra);
            for lane in 0..8 {
                if counts[lane] < N {
                    counts[lane] += rej_uniform(&mut a_polys[lane][counts[lane]..], &extra[lane]);
                }
            }
        }

        for local_r in 0..2usize {
            let row = half * 2 + local_r;
            let mut acc = [0i32; N];
            for col in 0..L {
                let lane = local_r * 4 + col;
                if col == 0 {
                    pointwise_montgomery_avx512(&mut acc, &a_polys[lane], &z[0]);
                } else {
                    pointwise_acc_montgomery_avx512(&mut acc, &a_polys[lane], &z[col]);
                }
            }

            let mut t1 = [0i32; N];
            polyt1_unpack_shiftl(
                &mut t1,
                &pk[SEED_BYTES + row * POLYT1_PACKED_BYTES..SEED_BYTES + (row + 1) * POLYT1_PACKED_BYTES],
            );
            ntt_avx512(&mut t1);
            sub_pointwise_reduce32_avx512(&mut acc, &c, &t1);
            invntt_tomont_avx512(&mut acc);

            let mut w1 = [0i32; N];
            use_hint_poly_avx512(&mut w1, &acc, &h[row]);
            polyw1_pack(
                &mut w1_packed[row * POLYW1_PACKED_BYTES..(row + 1) * POLYW1_PACKED_BYTES],
                &w1,
            );
        }
    }

    let mut c_tilde_prime = [0u8; C_TILDE_BYTES];
    let mut s = Shake256Scalar::new();
    s.absorb(mu);
    s.absorb(&w1_packed);
    s.finalize();
    s.squeeze(&mut c_tilde_prime);

    c_tilde_prime == *c_tilde
}

///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn verify_single_avx512(
    pk: &[u8; PK_BYTES],
    msg: &[u8],
    ctx: &[u8],
    sig: &[u8; SIG_BYTES],
) -> bool {
    let Some(mu) = compute_mu_external_scalar(pk, msg, ctx) else {
        return false;
    };
    verify_mu_avx512(pk, &mu, sig)
}

///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn verify_internal_avx512(
    pk: &[u8; PK_BYTES],
    msg: &[u8],
    sig: &[u8; SIG_BYTES],
) -> bool {
    let mu = compute_mu_internal_scalar(pk, msg);
    verify_mu_avx512(pk, &mu, sig)
}

/// 8-way lockstep AVX-512 batch verifier for 8 ML-DSA-44 external Pure signatures.
/// Runs 8-way AVX-512 Keccak across tr, mu, SampleInBall, ExpandA (all 16 entries), and c_tilde',
/// plus 16-lane AVX-512 NTT/INTT/pointwise/UseHint/chknorm.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn verify_batch_8x_avx512(items: &[VerifyItem<'_>; 8]) -> [bool; 8] {
    let mut valid = [true; 8];
    let mut any_valid = false;

    let mut zs = [[[0i32; N]; L]; 8];
    let mut hs = [[[0u8; N]; K]; 8];

    for lane in 0..8 {
        if items[lane].ctx.len() > 255 {
            valid[lane] = false;
            continue;
        }
        let sig = items[lane].sig;
        let sig_z = &sig[C_TILDE_BYTES..C_TILDE_BYTES + L * POLYZ_PACKED_BYTES];
        let sig_h = &sig[C_TILDE_BYTES + L * POLYZ_PACKED_BYTES..SIG_BYTES];

        let mut ok = true;
        for j in 0..L {
            polyz_unpack(
                &mut zs[lane][j],
                &sig_z[j * POLYZ_PACKED_BYTES..(j + 1) * POLYZ_PACKED_BYTES],
            );
            if !poly_chknorm_avx512(&zs[lane][j], GAMMA1 - BETA) {
                ok = false;
                break;
            }
        }
        if !ok || !unpack_hints(&mut hs[lane], sig_h) {
            valid[lane] = false;
            continue;
        }
        any_valid = true;
    }

    if !any_valid {
        return [false; 8];
    }

    // 1. 8-way tr = SHAKE256(pk, 64)
    let pk_slices = [
        items[0].pk.as_slice(), items[1].pk.as_slice(), items[2].pk.as_slice(), items[3].pk.as_slice(),
        items[4].pk.as_slice(), items[5].pk.as_slice(), items[6].pk.as_slice(), items[7].pk.as_slice(),
    ];
    let mut trs = [[0u8; TR_BYTES]; 8];
    shake256_8x_fixed::<TR_BYTES>(pk_slices, &mut trs);

    // 2. 8-way mu = SHAKE256(tr || 0x00 || len(ctx) || ctx || msg, 64)
    let ctxs = [
        if valid[0] { items[0].ctx } else { &[] },
        if valid[1] { items[1].ctx } else { &[] },
        if valid[2] { items[2].ctx } else { &[] },
        if valid[3] { items[3].ctx } else { &[] },
        if valid[4] { items[4].ctx } else { &[] },
        if valid[5] { items[5].ctx } else { &[] },
        if valid[6] { items[6].ctx } else { &[] },
        if valid[7] { items[7].ctx } else { &[] },
    ];
    let msgs = [
        if valid[0] { items[0].msg } else { &[] },
        if valid[1] { items[1].msg } else { &[] },
        if valid[2] { items[2].msg } else { &[] },
        if valid[3] { items[3].msg } else { &[] },
        if valid[4] { items[4].msg } else { &[] },
        if valid[5] { items[5].msg } else { &[] },
        if valid[6] { items[6].msg } else { &[] },
        if valid[7] { items[7].msg } else { &[] },
    ];
    let mut mus = [[0u8; MU_BYTES]; 8];
    shake256_8x_mu_external(&trs, ctxs, msgs, &mut mus);

    // 3. 8-way SampleInBall(c_tilde)
    let c_tildes: [&[u8; C_TILDE_BYTES]; 8] = [
        items[0].sig[0..C_TILDE_BYTES].try_into().unwrap(),
        items[1].sig[0..C_TILDE_BYTES].try_into().unwrap(),
        items[2].sig[0..C_TILDE_BYTES].try_into().unwrap(),
        items[3].sig[0..C_TILDE_BYTES].try_into().unwrap(),
        items[4].sig[0..C_TILDE_BYTES].try_into().unwrap(),
        items[5].sig[0..C_TILDE_BYTES].try_into().unwrap(),
        items[6].sig[0..C_TILDE_BYTES].try_into().unwrap(),
        items[7].sig[0..C_TILDE_BYTES].try_into().unwrap(),
    ];
    let mut cs = [[0i32; N]; 8];
    sample_in_ball_8x(c_tildes, &mut cs);

    // 4. 16-lane AVX-512 NTT(c) and NTT(z) for valid lanes
    for lane in 0..8 {
        if !valid[lane] {
            continue;
        }
        ntt_avx512(&mut cs[lane]);
        for j in 0..L {
            ntt_avx512(&mut zs[lane][j]);
        }
    }

    // 5. Streaming 8-way ExpandA + 16-lane AVX-512 A*z - c*(t1<<13) + INTT + UseHint + w1Encode
    let rhos: [&[u8; SEED_BYTES]; 8] = [
        items[0].pk[0..SEED_BYTES].try_into().unwrap(),
        items[1].pk[0..SEED_BYTES].try_into().unwrap(),
        items[2].pk[0..SEED_BYTES].try_into().unwrap(),
        items[3].pk[0..SEED_BYTES].try_into().unwrap(),
        items[4].pk[0..SEED_BYTES].try_into().unwrap(),
        items[5].pk[0..SEED_BYTES].try_into().unwrap(),
        items[6].pk[0..SEED_BYTES].try_into().unwrap(),
        items[7].pk[0..SEED_BYTES].try_into().unwrap(),
    ];

    let mut w1_packed = [[0u8; K * POLYW1_PACKED_BYTES]; 8];
    let mut bufs = [[0u8; SHAKE128_RATE * 5]; 8];
    let mut st = [_mm512_setzero_si512(); 25];
    let mut extra = [[0u8; SHAKE128_RATE]; 8];
    let mut accs = [[0i32; N]; 8];
    let mut a_polys = [[0i32; N]; 8];
    let mut t1 = [0i32; N];
    let mut w1 = [0i32; N];

    for row in 0..K {
        for col in 0..L {
            shake128_8x_expand_a_5blocks(rhos, [col as u8; 8], [row as u8; 8], &mut bufs, &mut st);
            let mut counts = [N; 8];
            for lane in 0..8 {
                if valid[lane] {
                    counts[lane] = rej_uniform(&mut a_polys[lane], &bufs[lane]);
                }
            }
            while counts.iter().any(|&c| c < N) {
                shake128_8x_squeeze_block(&mut st, &mut extra);
                for lane in 0..8 {
                    if counts[lane] < N {
                        counts[lane] += rej_uniform(&mut a_polys[lane][counts[lane]..], &extra[lane]);
                    }
                }
            }
            for lane in 0..8 {
                if !valid[lane] {
                    continue;
                }
                if col == 0 {
                    pointwise_montgomery_avx512(&mut accs[lane], &a_polys[lane], &zs[lane][0]);
                } else {
                    pointwise_acc_montgomery_avx512(&mut accs[lane], &a_polys[lane], &zs[lane][col]);
                }
            }
        }

        // Finish row: subtract c * (t1 << 13), INTT, UseHint, pack w1
        for lane in 0..8 {
            if !valid[lane] {
                continue;
            }
            let pk = items[lane].pk;
            polyt1_unpack_shiftl(
                &mut t1,
                &pk[SEED_BYTES + row * POLYT1_PACKED_BYTES..SEED_BYTES + (row + 1) * POLYT1_PACKED_BYTES],
            );
            ntt_avx512(&mut t1);
            sub_pointwise_reduce32_avx512(&mut accs[lane], &cs[lane], &t1);
            invntt_tomont_avx512(&mut accs[lane]);
            use_hint_poly_avx512(&mut w1, &accs[lane], &hs[lane][row]);
            polyw1_pack(
                &mut w1_packed[lane][row * POLYW1_PACKED_BYTES..(row + 1) * POLYW1_PACKED_BYTES],
                &w1,
            );
        }
    }

    // 6. 8-way c_tilde' = SHAKE256(mu || w1_packed, 32)
    let mut c_tilde_primes = [[0u8; C_TILDE_BYTES]; 8];
    shake256_8x_c_tilde(&mus, &w1_packed, &mut c_tilde_primes);

    let mut out = [false; 8];
    for lane in 0..8 {
        out[lane] = valid[lane] && (c_tilde_primes[lane] == *c_tildes[lane]);
    }
    out
}
