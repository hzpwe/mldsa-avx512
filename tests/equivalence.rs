#![allow(clippy::needless_range_loop)]
use mldsa_avx512::keccak_scalar::keccak_f1600_scalar;
use mldsa_avx512::ntt_scalar::{
    caddq, invntt_tomont_scalar, ntt_scalar, pointwise_montgomery_scalar, reduce32,
};
use mldsa_avx512::params::{N, Q};
use mldsa_avx512::poly::{poly_chknorm, use_hint_scalar};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

#[cfg(target_arch = "x86_64")]
#[test]
fn avx512_vs_scalar_bit_exact_equivalence() {
    if !mldsa_avx512::has_avx512() {
        eprintln!("Skipping AVX-512 equivalence test: CPU lacks avx512f");
        return;
    }

    use core::arch::x86_64::*;
    use mldsa_avx512::keccak_avx512::keccak_f1600_8x;
    use mldsa_avx512::ntt_avx512::{
        invntt_tomont_avx512, ntt_avx512, pointwise_montgomery_avx512, poly_chknorm_avx512,
        use_hint_poly_avx512,
    };

    let mut rng = ChaCha20Rng::seed_from_u64(0xDEAD_BEEF_CAFE_BABE);

    // 1. Keccak-f[1600] 8-way vs 8x scalar
    for _ in 0..64 {
        let mut scalar_states = [[0u64; 25]; 8];
        for lane in 0..8 {
            for w in 0..25 {
                scalar_states[lane][w] = rng.gen();
            }
        }
        unsafe {
            let mut avx_st = [_mm512_setzero_si512(); 25];
            for w in 0..25 {
                avx_st[w] = _mm512_set_epi64(
                    scalar_states[7][w] as i64,
                    scalar_states[6][w] as i64,
                    scalar_states[5][w] as i64,
                    scalar_states[4][w] as i64,
                    scalar_states[3][w] as i64,
                    scalar_states[2][w] as i64,
                    scalar_states[1][w] as i64,
                    scalar_states[0][w] as i64,
                );
            }
            keccak_f1600_8x(&mut avx_st);
            for lane in 0..8 {
                keccak_f1600_scalar(&mut scalar_states[lane]);
            }
            for w in 0..25 {
                let mut tmp = [0u64; 8];
                _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, avx_st[w]);
                for lane in 0..8 {
                    assert_eq!(tmp[lane], scalar_states[lane][w], "Keccak mismatch lane={} w={}", lane, w);
                }
            }
        }
    }

    // 2. NTT, INTT, pointwise, UseHint, chknorm
    for _ in 0..256 {
        let mut a = [0i32; N];
        let mut b = [0i32; N];
        let mut h = [0u8; N];
        for i in 0..N {
            a[i] = rng.gen_range(-Q..Q);
            b[i] = rng.gen_range(-Q..Q);
            h[i] = rng.gen_range(0..=1);
        }

        // Forward NTT
        let mut a_s = a;
        let mut a_v = a;
        ntt_scalar(&mut a_s);
        unsafe { ntt_avx512(&mut a_v) };
        assert_eq!(a_s, a_v, "NTT mismatch");

        // Pointwise Montgomery
        let mut c_s = [0i32; N];
        let mut c_v = [0i32; N];
        let mut b_s = b;
        ntt_scalar(&mut b_s);
        pointwise_montgomery_scalar(&mut c_s, &a_s, &b_s);
        unsafe { pointwise_montgomery_avx512(&mut c_v, &a_v, &b_s) };
        assert_eq!(c_s, c_v, "Pointwise Montgomery mismatch");

        // Inverse NTT
        let mut i_s = c_s;
        let mut i_v = c_v;
        invntt_tomont_scalar(&mut i_s);
        unsafe { invntt_tomont_avx512(&mut i_v) };
        assert_eq!(i_s, i_v, "INTT mismatch");

        // UseHint
        let mut w1_s = [0i32; N];
        let mut w1_v = [0i32; N];
        for idx in 0..N {
            let v = caddq(reduce32(i_s[idx]));
            w1_s[idx] = use_hint_scalar(v, h[idx]);
        }
        unsafe { use_hint_poly_avx512(&mut w1_v, &i_v, &h) };
        assert_eq!(w1_s, w1_v, "UseHint mismatch");

        // chknorm
        let bound = 130_994;
        let mut z = [0i32; N];
        for idx in 0..N {
            z[idx] = rng.gen_range(-bound..bound);
        }
        assert_eq!(poly_chknorm(&z, bound), unsafe { poly_chknorm_avx512(&z, bound) });
        z[rng.gen_range(0..N)] = bound;
        assert_eq!(poly_chknorm(&z, bound), unsafe { poly_chknorm_avx512(&z, bound) });
        z[rng.gen_range(0..N)] = -bound;
        assert_eq!(poly_chknorm(&z, bound), unsafe { poly_chknorm_avx512(&z, bound) });
    }

    println!("ALL AVX-512 vs Scalar bit-exact equivalence checks PASSED!");
}
