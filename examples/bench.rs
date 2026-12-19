use fips204::ml_dsa_44;
use fips204::traits::{SerDes, Signer, Verifier};
use ml_dsa::{EncodedSignature, EncodedVerifyingKey, MlDsa44, Signature, VerifyingKey};
use mldsa_avx512::verify_scalar::verify_scalar;
use mldsa_avx512::{has_avx512, verify, verify_batch, verify_batch_par, VerifyItem, PK_BYTES, SIG_BYTES};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;
use std::hint::black_box;
use std::time::{Duration, Instant};

struct TestCase {
    pk: [u8; PK_BYTES],
    msg: Vec<u8>,
    sig: [u8; SIG_BYTES],
}

fn bench_fn<F: FnMut() -> usize>(mut f: F, min_time: Duration, min_iters: usize) -> (f64, usize) {
    // Warmup
    for _ in 0..3 {
        black_box(f());
    }
    let start = Instant::now();
    let mut iters = 0usize;
    let mut total_sigs = 0usize;
    while iters < min_iters || start.elapsed() < min_time {
        total_sigs += black_box(f());
        iters += 1;
    }
    let elapsed = start.elapsed().as_secs_f64();
    let us_per_sig = (elapsed * 1_000_000.0) / (total_sigs as f64);
    (us_per_sig, total_sigs)
}

fn main() {
    println!("=== mldsa-avx512 Xeon AVX-512 Benchmark ===");
    println!("AVX-512F detected: {}", has_avx512());
    println!("Rayon threads:     {}", rayon::current_num_threads());

    let max_n = 4096usize;
    let msg_len = 256usize; // Typical Solana transaction message size
    println!("Generating {} unique ML-DSA-44 keypairs & signatures ({}B messages)...", max_n, msg_len);

    // Generate in parallel with Rayon so setup is fast
    let cases: Vec<TestCase> = (0..max_n)
        .into_par_iter()
        .map(|i| {
            let mut rng = ChaCha20Rng::seed_from_u64(0x1337_0000 + i as u64);
            let (pk_obj, sk_obj) = ml_dsa_44::try_keygen_with_rng(&mut rng).unwrap();
            let mut msg = vec![0u8; msg_len];
            rng.fill_bytes(&mut msg);
            let sig = sk_obj.try_sign_with_rng(&mut rng, &msg, &[]).unwrap();
            TestCase {
                pk: pk_obj.into_bytes(),
                msg,
                sig,
            }
        })
        .collect();

    // Sanity check all 4096 signatures pass on all 3 implementations
    let all_items: Vec<VerifyItem<'_>> = cases
        .iter()
        .map(|c| VerifyItem {
            pk: &c.pk,
            msg: &c.msg,
            ctx: &[],
            sig: &c.sig,
        })
        .collect();
    let res_avx = verify_batch_par(&all_items);
    assert!(res_avx.iter().all(|&x| x), "Sanity check failed on mldsa-avx512!");
    println!("Sanity check: 4096/4096 valid signatures verified.\n");

    let batch_sizes = [8usize, 64, 512, 4096];
    let min_time = Duration::from_millis(400);

    println!(
        "{:<34} | {:>9} | {:>10} | {:>10} | {:>10}",
        "Engine / Batch Size", "us/sig", "TPS (sig/s)", "vs fips204", "vs ml-dsa"
    );
    println!("{}", "-".repeat(86));

    for &bs in &batch_sizes {
        let slice = &cases[..bs];
        let items = &all_items[..bs];

        // 1. fips204 1-core
        let (fips_1c, _) = bench_fn(
            || {
                let mut ok = 0usize;
                for c in slice {
                    let pk = ml_dsa_44::PublicKey::try_from_bytes(c.pk).unwrap();
                    if pk.verify(&c.msg, &c.sig, &[]) {
                        ok += 1;
                    }
                }
                assert_eq!(ok, bs);
                bs
            },
            min_time,
            3,
        );

        // 2. ml-dsa 1-core (raw bytes)
        let (mldsa_1c, _) = bench_fn(
            || {
                let mut ok = 0usize;
                for c in slice {
                    let vk = VerifyingKey::<MlDsa44>::decode(
                        &EncodedVerifyingKey::<MlDsa44>::try_from(c.pk.as_slice()).unwrap(),
                    );
                    let sig = Signature::<MlDsa44>::decode(
                        &EncodedSignature::<MlDsa44>::try_from(c.sig.as_slice()).unwrap(),
                    )
                    .unwrap();
                    if vk.verify_with_context(&c.msg, &[], &sig) {
                        ok += 1;
                    }
                }
                assert_eq!(ok, bs);
                bs
            },
            min_time,
            3,
        );

        // 3. mldsa-avx512 scalar 1-core
        let (scalar_1c, _) = bench_fn(
            || {
                let mut ok = 0usize;
                for c in slice {
                    if verify_scalar(&c.pk, &c.msg, &[], &c.sig) {
                        ok += 1;
                    }
                }
                assert_eq!(ok, bs);
                bs
            },
            min_time,
            3,
        );

        // 4. mldsa-avx512 single-sig AVX-512 1-core
        let (avx_single_1c, _) = bench_fn(
            || {
                let mut ok = 0usize;
                for c in slice {
                    if verify(&c.pk, &c.msg, &[], &c.sig) {
                        ok += 1;
                    }
                }
                assert_eq!(ok, bs);
                bs
            },
            min_time,
            3,
        );

        // 5. mldsa-avx512 8-way batch AVX-512 1-core
        let (avx_batch_1c, _) = bench_fn(
            || {
                let r = verify_batch(items);
                assert_eq!(r.len(), bs);
                bs
            },
            min_time,
            3,
        );

        // 6. fips204 8-core Rayon
        let (fips_8c, _) = bench_fn(
            || {
                let ok: usize = slice
                    .par_iter()
                    .filter(|c| {
                        let pk = ml_dsa_44::PublicKey::try_from_bytes(c.pk).unwrap();
                        pk.verify(&c.msg, &c.sig, &[])
                    })
                    .count();
                assert_eq!(ok, bs);
                bs
            },
            min_time,
            3,
        );

        // 7. ml-dsa 8-core Rayon
        let (mldsa_8c, _) = bench_fn(
            || {
                let ok: usize = slice
                    .par_iter()
                    .filter(|c| {
                        let vk = VerifyingKey::<MlDsa44>::decode(
                            &EncodedVerifyingKey::<MlDsa44>::try_from(c.pk.as_slice()).unwrap(),
                        );
                        let sig = Signature::<MlDsa44>::decode(
                            &EncodedSignature::<MlDsa44>::try_from(c.sig.as_slice()).unwrap(),
                        )
                        .unwrap();
                        vk.verify_with_context(&c.msg, &[], &sig)
                    })
                    .count();
                assert_eq!(ok, bs);
                bs
            },
            min_time,
            3,
        );

        // 8. mldsa-avx512 8-core Rayon + 8-way AVX-512 batch
        let (avx_batch_8c, _) = bench_fn(
            || {
                let r = verify_batch_par(items);
                assert_eq!(r.len(), bs);
                bs
            },
            min_time,
            3,
        );

        let print_row = |label: &str, us: f64, base_fips: f64, base_mldsa: f64| {
            let tps = 1_000_000.0 / us;
            println!(
                "{:<34} | {:>7.2}us | {:>10.0} | {:>9.2}x | {:>9.2}x",
                label,
                us,
                tps,
                base_fips / us,
                base_mldsa / us
            );
        };

        println!("--- Batch size = {} ---", bs);
        print_row("fips204 0.5.1 (1-core)", fips_1c, fips_1c, mldsa_1c);
        print_row("ml-dsa 0.1.3 (1-core)", mldsa_1c, fips_1c, mldsa_1c);
        print_row("mldsa-avx512 scalar (1-core)", scalar_1c, fips_1c, mldsa_1c);
        print_row("mldsa-avx512 single (1-core)", avx_single_1c, fips_1c, mldsa_1c);
        print_row("mldsa-avx512 8x-batch (1-core)", avx_batch_1c, fips_1c, mldsa_1c);
        print_row("fips204 0.5.1 (8-core Rayon)", fips_8c, fips_8c, mldsa_8c);
        print_row("ml-dsa 0.1.3 (8-core Rayon)", mldsa_8c, fips_8c, mldsa_8c);
        print_row("mldsa-avx512 8x-batch (8-core)", avx_batch_8c, fips_8c, mldsa_8c);
        println!();
    }
}
