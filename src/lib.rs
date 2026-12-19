//! 8-way AVX-512 batch ML-DSA-44 (FIPS 204) signature verification engine for Solana Edgenet.

pub mod keccak_scalar;
pub mod ntt_scalar;
pub mod params;
pub mod poly;
pub mod verify_scalar;

#[cfg(target_arch = "x86_64")]
pub mod keccak_avx512;
#[cfg(target_arch = "x86_64")]
pub mod ntt_avx512;
#[cfg(target_arch = "x86_64")]
pub mod verify_avx512;

pub use params::{MU_BYTES, PK_BYTES, SIG_BYTES};

/// A single verification request for batch verification.
#[derive(Clone, Copy)]
pub struct VerifyItem<'a> {
    pub pk: &'a [u8; PK_BYTES],
    pub msg: &'a [u8],
    pub ctx: &'a [u8],
    pub sig: &'a [u8; SIG_BYTES],
}

#[inline]
pub fn has_avx512() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// FIPS 204 Pure ML-DSA-44 external verification (`M' = 0x00 || len(ctx) || ctx || msg`).
/// Automatically dispatches to AVX-512 when supported at runtime.
pub fn verify(pk: &[u8; PK_BYTES], msg: &[u8], ctx: &[u8], sig: &[u8; SIG_BYTES]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") {
        return unsafe { verify_avx512::verify_single_avx512(pk, msg, ctx, sig) };
    }
    verify_scalar::verify_scalar(pk, msg, ctx, sig)
}

/// FIPS 204 ML-DSA-44 internal verification (`ML-DSA.Verify_internal`).
pub fn verify_internal(pk: &[u8; PK_BYTES], msg: &[u8], sig: &[u8; SIG_BYTES]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") {
        return unsafe { verify_avx512::verify_internal_avx512(pk, msg, sig) };
    }
    verify_scalar::verify_internal_scalar(pk, msg, sig)
}

/// FIPS 204 ML-DSA-44 verification with precomputed 64-byte external `mu`.
pub fn verify_mu(pk: &[u8; PK_BYTES], mu: &[u8; MU_BYTES], sig: &[u8; SIG_BYTES]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") {
        return unsafe { verify_avx512::verify_mu_avx512(pk, mu, sig) };
    }
    verify_scalar::verify_mu_scalar(pk, mu, sig)
}

/// Single-threaded 8-way AVX-512 batch verification.
/// Falls back cleanly to scalar on CPUs without AVX-512.
pub fn verify_batch(items: &[VerifyItem<'_>]) -> Vec<bool> {
    let mut results = vec![false; items.len()];
    verify_batch_into(items, &mut results);
    results
}

/// Zero-allocation single-threaded 8-way AVX-512 batch verification into a caller-provided slice.
pub fn verify_batch_into(items: &[VerifyItem<'_>], out: &mut [bool]) {
    assert_eq!(items.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") {
        let mut i = 0usize;
        while i + 8 <= items.len() {
            let chunk: &[VerifyItem<'_>; 8] = items[i..i + 8].try_into().unwrap();
            let res = unsafe { verify_avx512::verify_batch_8x_avx512(chunk) };
            out[i..i + 8].copy_from_slice(&res);
            i += 8;
        }
        let rem = items.len() - i;
        if rem == 1 {
            let it = &items[i];
            out[i] = unsafe { verify_avx512::verify_single_avx512(it.pk, it.msg, it.ctx, it.sig) };
        } else if rem > 1 {
            let mut padded = [items[i]; 8];
            for k in 0..rem {
                padded[k] = items[i + k];
            }
            let res = unsafe { verify_avx512::verify_batch_8x_avx512(&padded) };
            out[i..i + rem].copy_from_slice(&res[..rem]);
        }
        return;
    }

    for (it, slot) in items.iter().zip(out.iter_mut()) {
        *slot = verify_scalar::verify_scalar(it.pk, it.msg, it.ctx, it.sig);
    }
}

/// Multi-threaded Rayon + 8-way AVX-512 batch verification for Solana validator sigverify stage.
#[cfg(feature = "rayon")]
pub fn verify_batch_par(items: &[VerifyItem<'_>]) -> Vec<bool> {
    use rayon::prelude::*;

    if items.len() <= 1 {
        return verify_batch(items);
    }
    // For tiny batches (2..=15), fanning out single-sig AVX-512 across cores beats 1-core 8x batch.
    if items.len() < 16 {
        return items
            .par_iter()
            .map(|it| verify(it.pk, it.msg, it.ctx, it.sig))
            .collect();
    }

    let mut out = vec![false; items.len()];
    // Process in chunks of 8 so each Rayon work unit executes a full 8-way AVX-512 batch.
    items
        .par_chunks(8)
        .zip(out.par_chunks_mut(8))
        .for_each(|(chunk, out_chunk)| {
            verify_batch_into(chunk, out_chunk);
        });
    out
}
