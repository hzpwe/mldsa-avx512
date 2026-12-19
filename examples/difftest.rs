#![allow(clippy::needless_range_loop)]
use fips204::ml_dsa_44;
use fips204::traits::{SerDes, Signer, Verifier};
use ml_dsa::{EncodedSignature, EncodedVerifyingKey, MlDsa44, Signature, VerifyingKey};
use mldsa_avx512::params::{BETA, C_TILDE_BYTES, GAMMA1, L, OMEGA, POLYZ_PACKED_BYTES};
use mldsa_avx512::verify_scalar::verify_scalar;
use mldsa_avx512::{has_avx512, verify, verify_batch, VerifyItem, PK_BYTES, SIG_BYTES};
use rand::{Rng, RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

struct BaseSig {
    pk: [u8; PK_BYTES],
    msg: Vec<u8>,
    ctx: Vec<u8>,
    sig: [u8; SIG_BYTES],
}

/// Overwrite coefficient 0 of polynomial `poly_idx` in sig's z section with `val` in [-(GAMMA1-1), GAMMA1].
fn set_z_coeff0(sig: &mut [u8; SIG_BYTES], poly_idx: usize, val: i32) {
    let t0 = (GAMMA1 - val) as u32;
    let off = C_TILDE_BYTES + poly_idx * POLYZ_PACKED_BYTES;
    sig[off] = (t0 & 0xFF) as u8;
    sig[off + 1] = ((t0 >> 8) & 0xFF) as u8;
    sig[off + 2] = (sig[off + 2] & 0xFC) | (((t0 >> 16) & 0x03) as u8);
}

fn main() {
    assert!(has_avx512(), "Expected AVX-512F on Xeon host");
    let total_cases: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1_000_000);
    assert!(total_cases.is_multiple_of(8), "total_cases must be a multiple of 8");

    let start_all = Instant::now();
    println!("=== mldsa-avx512 Differential Fuzzer vs fips204 0.5.1 & ml-dsa 0.1.3 ===");
    println!("Target cases: {} ({} 8-way batches) across {} cores", total_cases, total_cases / 8, rayon::current_num_threads());

    // Pre-generate 512 diverse valid ML-DSA-44 keypairs & signatures (varying msg & ctx lengths)
    let pool: Vec<BaseSig> = (0..512usize)
        .into_par_iter()
        .map(|i| {
            let mut rng = ChaCha20Rng::seed_from_u64(0xCAFE_0000 + i as u64);
            let (pk, sk) = ml_dsa_44::try_keygen_with_rng(&mut rng).unwrap();
            let msg_len = match i % 8 {
                0 => 0,
                1 => 1,
                2 => 32,
                3 => 135,
                4 => 136,
                5 => 256,
                6 => 512,
                _ => rng.gen_range(0..1024),
            };
            let ctx_len = match i % 5 {
                0 => 0,
                1 => 1,
                2 => 16,
                3 => 255,
                _ => rng.gen_range(0..64),
            };
            let mut msg = vec![0u8; msg_len];
            let mut ctx = vec![0u8; ctx_len];
            rng.fill_bytes(&mut msg);
            rng.fill_bytes(&mut ctx);
            let sig = sk.try_sign_with_rng(&mut rng, &msg, &ctx).unwrap();
            BaseSig {
                pk: pk.into_bytes(),
                msg,
                ctx,
                sig,
            }
        })
        .collect();

    println!("Generated 512 base valid signatures in {:.2}s. Starting differential fuzzing...", start_all.elapsed().as_secs_f64());

    let fuzz_start = Instant::now();
    let num_batches = total_cases / 8;
    let valid_seen = AtomicUsize::new(0);
    let invalid_seen = AtomicUsize::new(0);
    let mldsa_checked = AtomicUsize::new(0);
    let scalar_checked = AtomicUsize::new(0);
    let diffs = AtomicUsize::new(0);

    (0..num_batches).into_par_iter().for_each(|batch_idx| {
        let mut rng = ChaCha20Rng::seed_from_u64(0xBADC_0FFE_0000_0000 ^ (batch_idx as u64));

        let mut pks = [[0u8; PK_BYTES]; 8];
        let mut sigs = [[0u8; SIG_BYTES]; 8];
        let mut msgs: Vec<Vec<u8>> = Vec::with_capacity(8);
        let mut ctxs: Vec<Vec<u8>> = Vec::with_capacity(8);

        for lane in 0..8 {
            let base = &pool[rng.gen_range(0..pool.len())];
            let mut pk = base.pk;
            let mut sig = base.sig;
            let mut msg = base.msg.clone();
            let mut ctx = base.ctx.clone();

            // Category distribution:
            // 0..20: valid unmodified (20%)
            // 20..35: pk bit-flip (15%)
            // 35..50: sig c_tilde or z bit-flip (15%)
            // 50..60: msg or ctx mutation / ctx.len()==256 (10%)
            // 60..75: adversarial hint mutations (15%)
            // 75..85: ||z||_inf boundary mutations around GAMMA1 - BETA = 130994 (10%)
            // 85..100: random garbage / all-zero / all-0xFF (15%)
            let cat: u32 = rng.gen_range(0..100);
            match cat {
                0..20 => {
                    // valid unmodified
                }
                20..35 => {
                    let byte = rng.gen_range(0..PK_BYTES);
                    pk[byte] ^= 1u8 << rng.gen_range(0..8);
                }
                35..50 => {
                    let byte = rng.gen_range(0..(C_TILDE_BYTES + L * POLYZ_PACKED_BYTES));
                    sig[byte] ^= 1u8 << rng.gen_range(0..8);
                }
                50..60 => {
                    match rng.gen_range(0..3) {
                        0 => {
                            if msg.is_empty() {
                                msg.push(rng.gen());
                            } else {
                                let b = rng.gen_range(0..msg.len());
                                msg[b] ^= 1u8 << rng.gen_range(0..8);
                            }
                        }
                        1 => {
                            ctx = vec![0x42u8; 256]; // exact overlong context boundary (> 255)
                        }
                        _ => {
                            if ctx.is_empty() {
                                ctx.push(0x01);
                            } else {
                                let b = rng.gen_range(0..ctx.len());
                                ctx[b] ^= 1u8 << rng.gen_range(0..8);
                            }
                        }
                    }
                }
                60..75 => {
                    let h_off = C_TILDE_BYTES + L * POLYZ_PACKED_BYTES;
                    match rng.gen_range(0..5) {
                        0 => {
                            // limit > OMEGA (80)
                            sig[h_off + OMEGA + rng.gen_range(0..4)] = rng.gen_range(81..=255);
                        }
                        1 => {
                            // non-monotonic limit
                            sig[h_off + OMEGA] = 10;
                            sig[h_off + OMEGA + 1] = 5;
                        }
                        2 => {
                            // duplicate / non-strictly-increasing hint indices
                            sig[h_off] = 42;
                            sig[h_off + 1] = 42;
                            sig[h_off + OMEGA] = 2;
                            for r in 1..4 {
                                if sig[h_off + OMEGA + r] < 2 {
                                    sig[h_off + OMEGA + r] = 2;
                                }
                            }
                        }
                        3 => {
                            // non-zero trailing hint byte
                            let last = sig[h_off + OMEGA + 3] as usize;
                            if last < OMEGA {
                                sig[h_off + last] = rng.gen_range(1..=255);
                            } else {
                                sig[h_off + OMEGA + 3] = 81;
                            }
                        }
                        _ => {
                            // random hint byte flip
                            let b = rng.gen_range(0..(OMEGA + 4));
                            sig[h_off + b] ^= 1u8 << rng.gen_range(0..8);
                        }
                    }
                }
                75..85 => {
                    let bound = GAMMA1 - BETA; // 130_994
                    let val = match rng.gen_range(0..4) {
                        0 => bound,      // invalid boundary
                        1 => -bound,     // invalid boundary
                        2 => bound - 1,  // valid norm, breaks sig check
                        _ => -(bound - 1),
                    };
                    set_z_coeff0(&mut sig, rng.gen_range(0..L), val);
                }
                _ => {
                    match rng.gen_range(0..3) {
                        0 => {
                            sig = [0u8; SIG_BYTES];
                        }
                        1 => {
                            sig = [0xFFu8; SIG_BYTES];
                        }
                        _ => {
                            rng.fill_bytes(&mut sig);
                            if rng.gen_bool(0.3) {
                                rng.fill_bytes(&mut pk);
                            }
                        }
                    }
                }
            }

            pks[lane] = pk;
            sigs[lane] = sig;
            msgs.push(msg);
            ctxs.push(ctx);
        }

        let items: Vec<VerifyItem<'_>> = (0..8)
            .map(|lane| VerifyItem {
                pk: &pks[lane],
                msg: &msgs[lane],
                ctx: &ctxs[lane],
                sig: &sigs[lane],
            })
            .collect();

        let batch_res = verify_batch(&items);
        let check_extra = batch_idx % 10 == 0; // 100,000 cases also checked vs ml-dsa + single + scalar

        let mut lv = 0usize;
        let mut li = 0usize;
        for lane in 0..8 {
            let fips_pk = ml_dsa_44::PublicKey::try_from_bytes(pks[lane]).unwrap();
            let fips_ok = fips_pk.verify(&msgs[lane], &sigs[lane], &ctxs[lane]);
            let avx_batch_ok = batch_res[lane];

            if avx_batch_ok != fips_ok {
                diffs.fetch_add(1, Ordering::Relaxed);
                eprintln!(
                    "DIFF batch={} lane={}: avx512_batch={} fips204={} ctx_len={} msg_len={}",
                    batch_idx, lane, avx_batch_ok, fips_ok, ctxs[lane].len(), msgs[lane].len()
                );
            }

            if check_extra {
                let avx_single_ok = verify(&pks[lane], &msgs[lane], &ctxs[lane], &sigs[lane]);
                let scalar_ok = verify_scalar(&pks[lane], &msgs[lane], &ctxs[lane], &sigs[lane]);
                if avx_single_ok != fips_ok || scalar_ok != fips_ok {
                    diffs.fetch_add(1, Ordering::Relaxed);
                    eprintln!(
                        "DIFF_EXTRA batch={} lane={}: single={} scalar={} fips204={}",
                        batch_idx, lane, avx_single_ok, scalar_ok, fips_ok
                    );
                }
                scalar_checked.fetch_add(1, Ordering::Relaxed);

                // RustCrypto ml-dsa 0.1.3 check
                let vk = VerifyingKey::<MlDsa44>::decode(
                    &EncodedVerifyingKey::<MlDsa44>::try_from(pks[lane].as_slice()).unwrap(),
                );
                let mldsa_ok = match Signature::<MlDsa44>::decode(
                    &EncodedSignature::<MlDsa44>::try_from(sigs[lane].as_slice()).unwrap(),
                ) {
                    Some(s) => vk.verify_with_context(&msgs[lane], &ctxs[lane], &s),
                    None => false,
                };
                if mldsa_ok != fips_ok {
                    diffs.fetch_add(1, Ordering::Relaxed);
                    eprintln!(
                        "DIFF_MLDSA batch={} lane={}: ml-dsa={} fips204={}",
                        batch_idx, lane, mldsa_ok, fips_ok
                    );
                }
                mldsa_checked.fetch_add(1, Ordering::Relaxed);
            }

            if fips_ok { lv += 1; } else { li += 1; }
        }
        valid_seen.fetch_add(lv, Ordering::Relaxed);
        invalid_seen.fetch_add(li, Ordering::Relaxed);
    });

    let elapsed = fuzz_start.elapsed().as_secs_f64();
    let d = diffs.load(Ordering::Relaxed);
    let v = valid_seen.load(Ordering::Relaxed);
    let inv = invalid_seen.load(Ordering::Relaxed);
    let mc = mldsa_checked.load(Ordering::Relaxed);
    let sc = scalar_checked.load(Ordering::Relaxed);

    println!("=== Differential Fuzzing Complete ===");
    println!("Total cases vs fips204 0.5.1:  {} ({} valid, {} invalid)", v + inv, v, inv);
    println!("Cross-checked vs ml-dsa 0.1.3: {}", mc);
    println!("Cross-checked single + scalar: {}", sc);
    println!("Divergences found:             {}", d);
    println!("Elapsed time:                  {:.2}s ({:.0} cases/sec)", elapsed, (total_cases as f64) / elapsed);
    assert_eq!(d, 0, "Differential fuzzing found {} divergences!", d);
}
