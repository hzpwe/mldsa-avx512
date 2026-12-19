#![allow(clippy::needless_range_loop)] // index loops kept deliberately in SIMD/NTT hot paths for codegen
//! 8-way AVX-512 Keccak-f[1600], SHAKE128x8, and SHAKE256x8 using vpternlogq & vprolq.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::keccak_scalar::{KECCAK_RC, SHAKE128_RATE, SHAKE256_RATE};
use crate::params::{C_TILDE_BYTES, MU_BYTES, N, SEED_BYTES, TAU, TR_BYTES};

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn xor3(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
    _mm512_ternarylogic_epi64::<0x96>(a, b, c)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn chi(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
    _mm512_ternarylogic_epi64::<0xD2>(a, b, c)
}

/// 8-way parallel Keccak-f[1600] over 25 __m512i lanes (8 independent 1600-bit states).
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn keccak_f1600_8x(st: &mut [__m512i; 25]) {
    let mut aba = st[0];  let mut abe = st[1];  let mut abi = st[2];  let mut abo = st[3];  let mut abu = st[4];
    let mut aga = st[5];  let mut age = st[6];  let mut agi = st[7];  let mut ago = st[8];  let mut agu = st[9];
    let mut aka = st[10]; let mut ake = st[11]; let mut aki = st[12]; let mut ako = st[13]; let mut aku = st[14];
    let mut ama = st[15]; let mut ame = st[16]; let mut ami = st[17]; let mut amo = st[18]; let mut amu = st[19];
    let mut asa = st[20]; let mut ase = st[21]; let mut asi = st[22]; let mut aso = st[23]; let mut asu = st[24];

    for round in (0..24).step_by(2) {
        // Round 0
        let bca = xor3(xor3(aba, aga, aka), ama, asa);
        let bce = xor3(xor3(abe, age, ake), ame, ase);
        let bci = xor3(xor3(abi, agi, aki), ami, asi);
        let bco = xor3(xor3(abo, ago, ako), amo, aso);
        let bcu = xor3(xor3(abu, agu, aku), amu, asu);

        let da = _mm512_xor_si512(bcu, _mm512_rol_epi64::<1>(bce));
        let de = _mm512_xor_si512(bca, _mm512_rol_epi64::<1>(bci));
        let di = _mm512_xor_si512(bce, _mm512_rol_epi64::<1>(bco));
        let do_ = _mm512_xor_si512(bci, _mm512_rol_epi64::<1>(bcu));
        let du = _mm512_xor_si512(bco, _mm512_rol_epi64::<1>(bca));

        let bca = _mm512_xor_si512(aba, da);
        let bce = _mm512_rol_epi64::<44>(_mm512_xor_si512(age, de));
        let bci = _mm512_rol_epi64::<43>(_mm512_xor_si512(aki, di));
        let bco = _mm512_rol_epi64::<21>(_mm512_xor_si512(amo, do_));
        let bcu = _mm512_rol_epi64::<14>(_mm512_xor_si512(asu, du));
        let eba = _mm512_xor_si512(chi(bca, bce, bci), _mm512_set1_epi64(KECCAK_RC[round] as i64));
        let ebe = chi(bce, bci, bco);
        let ebi = chi(bci, bco, bcu);
        let ebo = chi(bco, bcu, bca);
        let ebu = chi(bcu, bca, bce);

        let bca = _mm512_rol_epi64::<28>(_mm512_xor_si512(abo, do_));
        let bce = _mm512_rol_epi64::<20>(_mm512_xor_si512(agu, du));
        let bci = _mm512_rol_epi64::<3>(_mm512_xor_si512(aka, da));
        let bco = _mm512_rol_epi64::<45>(_mm512_xor_si512(ame, de));
        let bcu = _mm512_rol_epi64::<61>(_mm512_xor_si512(asi, di));
        let ega = chi(bca, bce, bci);
        let ege = chi(bce, bci, bco);
        let egi = chi(bci, bco, bcu);
        let ego = chi(bco, bcu, bca);
        let egu = chi(bcu, bca, bce);

        let bca = _mm512_rol_epi64::<1>(_mm512_xor_si512(abe, de));
        let bce = _mm512_rol_epi64::<6>(_mm512_xor_si512(agi, di));
        let bci = _mm512_rol_epi64::<25>(_mm512_xor_si512(ako, do_));
        let bco = _mm512_rol_epi64::<8>(_mm512_xor_si512(amu, du));
        let bcu = _mm512_rol_epi64::<18>(_mm512_xor_si512(asa, da));
        let eka = chi(bca, bce, bci);
        let eke = chi(bce, bci, bco);
        let eki = chi(bci, bco, bcu);
        let eko = chi(bco, bcu, bca);
        let eku = chi(bcu, bca, bce);

        let bca = _mm512_rol_epi64::<27>(_mm512_xor_si512(abu, du));
        let bce = _mm512_rol_epi64::<36>(_mm512_xor_si512(aga, da));
        let bci = _mm512_rol_epi64::<10>(_mm512_xor_si512(ake, de));
        let bco = _mm512_rol_epi64::<15>(_mm512_xor_si512(ami, di));
        let bcu = _mm512_rol_epi64::<56>(_mm512_xor_si512(aso, do_));
        let ema = chi(bca, bce, bci);
        let eme = chi(bce, bci, bco);
        let emi = chi(bci, bco, bcu);
        let emo = chi(bco, bcu, bca);
        let emu = chi(bcu, bca, bce);

        let bca = _mm512_rol_epi64::<62>(_mm512_xor_si512(abi, di));
        let bce = _mm512_rol_epi64::<55>(_mm512_xor_si512(ago, do_));
        let bci = _mm512_rol_epi64::<39>(_mm512_xor_si512(aku, du));
        let bco = _mm512_rol_epi64::<41>(_mm512_xor_si512(ama, da));
        let bcu = _mm512_rol_epi64::<2>(_mm512_xor_si512(ase, de));
        let esa = chi(bca, bce, bci);
        let ese = chi(bce, bci, bco);
        let esi = chi(bci, bco, bcu);
        let eso = chi(bco, bcu, bca);
        let esu = chi(bcu, bca, bce);

        // Round 1
        let bca = xor3(xor3(eba, ega, eka), ema, esa);
        let bce = xor3(xor3(ebe, ege, eke), eme, ese);
        let bci = xor3(xor3(ebi, egi, eki), emi, esi);
        let bco = xor3(xor3(ebo, ego, eko), emo, eso);
        let bcu = xor3(xor3(ebu, egu, eku), emu, esu);

        let da = _mm512_xor_si512(bcu, _mm512_rol_epi64::<1>(bce));
        let de = _mm512_xor_si512(bca, _mm512_rol_epi64::<1>(bci));
        let di = _mm512_xor_si512(bce, _mm512_rol_epi64::<1>(bco));
        let do_ = _mm512_xor_si512(bci, _mm512_rol_epi64::<1>(bcu));
        let du = _mm512_xor_si512(bco, _mm512_rol_epi64::<1>(bca));

        let bca = _mm512_xor_si512(eba, da);
        let bce = _mm512_rol_epi64::<44>(_mm512_xor_si512(ege, de));
        let bci = _mm512_rol_epi64::<43>(_mm512_xor_si512(eki, di));
        let bco = _mm512_rol_epi64::<21>(_mm512_xor_si512(emo, do_));
        let bcu = _mm512_rol_epi64::<14>(_mm512_xor_si512(esu, du));
        aba = _mm512_xor_si512(chi(bca, bce, bci), _mm512_set1_epi64(KECCAK_RC[round + 1] as i64));
        abe = chi(bce, bci, bco);
        abi = chi(bci, bco, bcu);
        abo = chi(bco, bcu, bca);
        abu = chi(bcu, bca, bce);

        let bca = _mm512_rol_epi64::<28>(_mm512_xor_si512(ebo, do_));
        let bce = _mm512_rol_epi64::<20>(_mm512_xor_si512(egu, du));
        let bci = _mm512_rol_epi64::<3>(_mm512_xor_si512(eka, da));
        let bco = _mm512_rol_epi64::<45>(_mm512_xor_si512(eme, de));
        let bcu = _mm512_rol_epi64::<61>(_mm512_xor_si512(esi, di));
        aga = chi(bca, bce, bci);
        age = chi(bce, bci, bco);
        agi = chi(bci, bco, bcu);
        ago = chi(bco, bcu, bca);
        agu = chi(bcu, bca, bce);

        let bca = _mm512_rol_epi64::<1>(_mm512_xor_si512(ebe, de));
        let bce = _mm512_rol_epi64::<6>(_mm512_xor_si512(egi, di));
        let bci = _mm512_rol_epi64::<25>(_mm512_xor_si512(eko, do_));
        let bco = _mm512_rol_epi64::<8>(_mm512_xor_si512(emu, du));
        let bcu = _mm512_rol_epi64::<18>(_mm512_xor_si512(esa, da));
        aka = chi(bca, bce, bci);
        ake = chi(bce, bci, bco);
        aki = chi(bci, bco, bcu);
        ako = chi(bco, bcu, bca);
        aku = chi(bcu, bca, bce);

        let bca = _mm512_rol_epi64::<27>(_mm512_xor_si512(ebu, du));
        let bce = _mm512_rol_epi64::<36>(_mm512_xor_si512(ega, da));
        let bci = _mm512_rol_epi64::<10>(_mm512_xor_si512(eke, de));
        let bco = _mm512_rol_epi64::<15>(_mm512_xor_si512(emi, di));
        let bcu = _mm512_rol_epi64::<56>(_mm512_xor_si512(eso, do_));
        ama = chi(bca, bce, bci);
        ame = chi(bce, bci, bco);
        ami = chi(bci, bco, bcu);
        amo = chi(bco, bcu, bca);
        amu = chi(bcu, bca, bce);

        let bca = _mm512_rol_epi64::<62>(_mm512_xor_si512(ebi, di));
        let bce = _mm512_rol_epi64::<55>(_mm512_xor_si512(ego, do_));
        let bci = _mm512_rol_epi64::<39>(_mm512_xor_si512(eku, du));
        let bco = _mm512_rol_epi64::<41>(_mm512_xor_si512(ema, da));
        let bcu = _mm512_rol_epi64::<2>(_mm512_xor_si512(ese, de));
        asa = chi(bca, bce, bci);
        ase = chi(bce, bci, bco);
        asi = chi(bci, bco, bcu);
        aso = chi(bco, bcu, bca);
        asu = chi(bcu, bca, bce);
    }

    st[0] = aba;  st[1] = abe;  st[2] = abi;  st[3] = abo;  st[4] = abu;
    st[5] = aga;  st[6] = age;  st[7] = agi;  st[8] = ago;  st[9] = agu;
    st[10] = aka; st[11] = ake; st[12] = aki; st[13] = ako; st[14] = aku;
    st[15] = ama; st[16] = ame; st[17] = ami; st[18] = amo; st[19] = amu;
    st[20] = asa; st[21] = ase; st[22] = asi; st[23] = aso; st[24] = asu;
}

/// Load 8 u64 words (one from each of 8 pointers at byte offset `off`) into one __m512i.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn load_u64_8x(ptrs: &[*const u8; 8], off: usize) -> __m512i {
    let w0 = (ptrs[0].add(off) as *const u64).read_unaligned() as i64;
    let w1 = (ptrs[1].add(off) as *const u64).read_unaligned() as i64;
    let w2 = (ptrs[2].add(off) as *const u64).read_unaligned() as i64;
    let w3 = (ptrs[3].add(off) as *const u64).read_unaligned() as i64;
    let w4 = (ptrs[4].add(off) as *const u64).read_unaligned() as i64;
    let w5 = (ptrs[5].add(off) as *const u64).read_unaligned() as i64;
    let w6 = (ptrs[6].add(off) as *const u64).read_unaligned() as i64;
    let w7 = (ptrs[7].add(off) as *const u64).read_unaligned() as i64;
    _mm512_set_epi64(w7, w6, w5, w4, w3, w2, w1, w0)
}

/// Store one __m512i (8 u64 lanes) to 8 output buffers at byte offset `off`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn store_u64_8x(v: __m512i, ptrs: &[*mut u8; 8], off: usize) {
    let mut tmp = [0u64; 8];
    _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, v);
    (ptrs[0].add(off) as *mut u64).write_unaligned(tmp[0]);
    (ptrs[1].add(off) as *mut u64).write_unaligned(tmp[1]);
    (ptrs[2].add(off) as *mut u64).write_unaligned(tmp[2]);
    (ptrs[3].add(off) as *mut u64).write_unaligned(tmp[3]);
    (ptrs[4].add(off) as *mut u64).write_unaligned(tmp[4]);
    (ptrs[5].add(off) as *mut u64).write_unaligned(tmp[5]);
    (ptrs[6].add(off) as *mut u64).write_unaligned(tmp[6]);
    (ptrs[7].add(off) as *mut u64).write_unaligned(tmp[7]);
}

/// 8-way lockstep SHAKE256 for 8 fixed-length inputs of length `len`, producing `OUT` bytes each (OUT <= 136).
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn shake256_8x_fixed<const OUT: usize>(
    inputs: [&[u8]; 8],
    outputs: &mut [[u8; OUT]; 8],
) {
    debug_assert!(OUT <= SHAKE256_RATE);
    let len = inputs[0].len();
    let ptrs = [
        inputs[0].as_ptr(), inputs[1].as_ptr(), inputs[2].as_ptr(), inputs[3].as_ptr(),
        inputs[4].as_ptr(), inputs[5].as_ptr(), inputs[6].as_ptr(), inputs[7].as_ptr(),
    ];

    let mut st = [_mm512_setzero_si512(); 25];
    let mut off = 0usize;
    while off + SHAKE256_RATE <= len {
        for w in 0..(SHAKE256_RATE / 8) {
            let v = load_u64_8x(&ptrs, off + w * 8);
            st[w] = _mm512_xor_si512(st[w], v);
        }
        keccak_f1600_8x(&mut st);
        off += SHAKE256_RATE;
    }

    // Final partial block + padding (0x1F ... 0x80)
    let rem = len - off;
    let mut tails = [[0u8; SHAKE256_RATE]; 8];
    for lane in 0..8 {
        if rem > 0 {
            tails[lane][..rem].copy_from_slice(&inputs[lane][off..len]);
        }
        tails[lane][rem] ^= 0x1F;
        tails[lane][SHAKE256_RATE - 1] ^= 0x80;
    }
    let tail_ptrs = [
        tails[0].as_ptr(), tails[1].as_ptr(), tails[2].as_ptr(), tails[3].as_ptr(),
        tails[4].as_ptr(), tails[5].as_ptr(), tails[6].as_ptr(), tails[7].as_ptr(),
    ];
    for w in 0..(SHAKE256_RATE / 8) {
        let v = load_u64_8x(&tail_ptrs, w * 8);
        st[w] = _mm512_xor_si512(st[w], v);
    }
    keccak_f1600_8x(&mut st);

    let out_ptrs = [
        outputs[0].as_mut_ptr(), outputs[1].as_mut_ptr(), outputs[2].as_mut_ptr(), outputs[3].as_mut_ptr(),
        outputs[4].as_mut_ptr(), outputs[5].as_mut_ptr(), outputs[6].as_mut_ptr(), outputs[7].as_mut_ptr(),
    ];
    let full_words = OUT / 8;
    for w in 0..full_words {
        store_u64_8x(st[w], &out_ptrs, w * 8);
    }
    let tail_bytes = OUT % 8;
    if tail_bytes > 0 {
        let mut tmp = [0u64; 8];
        _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, st[full_words]);
        for lane in 0..8 {
            let b = tmp[lane].to_le_bytes();
            outputs[lane][full_words * 8..OUT].copy_from_slice(&b[..tail_bytes]);
        }
    }
}

/// 8-way lockstep SHAKE256 of `mu[lane] || w1_packed[lane]` (64 + 768 = 832 bytes) -> 32-byte c_tilde'.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn shake256_8x_c_tilde(
    mus: &[[u8; MU_BYTES]; 8],
    w1s: &[[u8; 768]; 8],
    out: &mut [[u8; C_TILDE_BYTES]; 8],
) {
    // 64 + 768 = 832 bytes = 6 * 136 + 16 bytes
    let mut st = [_mm512_setzero_si512(); 25];

    // Block 0: 64 bytes of mu + first 72 bytes of w1
    let mu_ptrs = [
        mus[0].as_ptr(), mus[1].as_ptr(), mus[2].as_ptr(), mus[3].as_ptr(),
        mus[4].as_ptr(), mus[5].as_ptr(), mus[6].as_ptr(), mus[7].as_ptr(),
    ];
    let w1_ptrs = [
        w1s[0].as_ptr(), w1s[1].as_ptr(), w1s[2].as_ptr(), w1s[3].as_ptr(),
        w1s[4].as_ptr(), w1s[5].as_ptr(), w1s[6].as_ptr(), w1s[7].as_ptr(),
    ];
    for w in 0..8 {
        st[w] = load_u64_8x(&mu_ptrs, w * 8);
    }
    for w in 0..9 {
        st[8 + w] = load_u64_8x(&w1_ptrs, w * 8);
    }
    keccak_f1600_8x(&mut st);

    // Blocks 1..5: 5 full blocks of w1 starting at byte 72 (72..752)
    let mut off = 72usize;
    for _ in 0..5 {
        for w in 0..17 {
            let v = load_u64_8x(&w1_ptrs, off + w * 8);
            st[w] = _mm512_xor_si512(st[w], v);
        }
        keccak_f1600_8x(&mut st);
        off += SHAKE256_RATE;
    }

    // Final block: remaining 16 bytes of w1 (752..768) + 0x1F at byte 16 + 0x80 at byte 135
    st[0] = _mm512_xor_si512(st[0], load_u64_8x(&w1_ptrs, 752));
    st[1] = _mm512_xor_si512(st[1], load_u64_8x(&w1_ptrs, 760));
    st[2] = _mm512_xor_si512(st[2], _mm512_set1_epi64(0x1F));
    st[16] = _mm512_xor_si512(st[16], _mm512_set1_epi64(0x8000_0000_0000_0000u64 as i64));
    keccak_f1600_8x(&mut st);

    let out_ptrs = [
        out[0].as_mut_ptr(), out[1].as_mut_ptr(), out[2].as_mut_ptr(), out[3].as_mut_ptr(),
        out[4].as_mut_ptr(), out[5].as_mut_ptr(), out[6].as_mut_ptr(), out[7].as_mut_ptr(),
    ];
    for w in 0..4 {
        store_u64_8x(st[w], &out_ptrs, w * 8);
    }
}

/// 8-way SHAKE256 for mu = SHAKE256(tr || 0x00 || len(ctx) || ctx || msg, 64),
/// supporting arbitrary (including differing) message and context lengths across the 8 lanes.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn shake256_8x_mu_external(
    trs: &[[u8; TR_BYTES]; 8],
    ctxs: [&[u8]; 8],
    msgs: [&[u8]; 8],
    mus: &mut [[u8; MU_BYTES]; 8],
) {
    // Each lane streams: tr (64B) || [0, ctx.len()] (2B) || ctx || msg
    let mut pos = [0usize; 8];
    let mut total = [0usize; 8];
    let mut finished = [false; 8];
    for lane in 0..8 {
        total[lane] = TR_BYTES + 2 + ctxs[lane].len() + msgs[lane].len();
    }

    let mut st = [_mm512_setzero_si512(); 25];
    let mut remaining = 8usize;

    while remaining > 0 {
        let mut blk = [[0u8; SHAKE256_RATE]; 8];
        let mut finishing_this_round = [false; 8];

        for lane in 0..8 {
            if finished[lane] {
                continue;
            }
            let avail = total[lane] - pos[lane];
            let take = avail.min(SHAKE256_RATE);
            // Fill blk[lane][0..take] from logical stream [tr, prefix, ctx, msg]
            let mut dst = 0usize;
            let mut cur = pos[lane];
            let prefix = [0u8, ctxs[lane].len() as u8];
            let c_end = TR_BYTES + 2 + ctxs[lane].len();

            while dst < take {
                if cur < TR_BYTES {
                    let n = (TR_BYTES - cur).min(take - dst);
                    blk[lane][dst..dst + n].copy_from_slice(&trs[lane][cur..cur + n]);
                    dst += n;
                    cur += n;
                } else if cur < TR_BYTES + 2 {
                    let off = cur - TR_BYTES;
                    let n = (2 - off).min(take - dst);
                    blk[lane][dst..dst + n].copy_from_slice(&prefix[off..off + n]);
                    dst += n;
                    cur += n;
                } else if cur < c_end {
                    let off = cur - (TR_BYTES + 2);
                    let n = (ctxs[lane].len() - off).min(take - dst);
                    blk[lane][dst..dst + n].copy_from_slice(&ctxs[lane][off..off + n]);
                    dst += n;
                    cur += n;
                } else {
                    let off = cur - c_end;
                    let n = (msgs[lane].len() - off).min(take - dst);
                    blk[lane][dst..dst + n].copy_from_slice(&msgs[lane][off..off + n]);
                    dst += n;
                    cur += n;
                }
            }

            pos[lane] = cur;
            if take < SHAKE256_RATE {
                blk[lane][take] ^= 0x1F;
                blk[lane][SHAKE256_RATE - 1] ^= 0x80;
                finishing_this_round[lane] = true;
            }
        }

        let ptrs = [
            blk[0].as_ptr(), blk[1].as_ptr(), blk[2].as_ptr(), blk[3].as_ptr(),
            blk[4].as_ptr(), blk[5].as_ptr(), blk[6].as_ptr(), blk[7].as_ptr(),
        ];
        for w in 0..17 {
            st[w] = _mm512_xor_si512(st[w], load_u64_8x(&ptrs, w * 8));
        }
        keccak_f1600_8x(&mut st);

        for lane in 0..8 {
            if finishing_this_round[lane] {
                for w in 0..8 {
                    let mut tmp = [0u64; 8];
                    _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, st[w]);
                    mus[lane][w * 8..w * 8 + 8].copy_from_slice(&tmp[lane].to_le_bytes());
                }
                finished[lane] = true;
                remaining -= 1;
            }
        }
    }
}

/// 8-way SHAKE128 for ExpandA: absorbs 8 34-byte seeds (rho[lane] || [col[lane], row[lane]]),
/// squeezes 5 blocks (840 bytes) per lane into `out`, and leaves state in `st_out` for rare 6th block.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn shake128_8x_expand_a_5blocks(
    rhos: [&[u8; SEED_BYTES]; 8],
    cols: [u8; 8],
    rows: [u8; 8],
    out: &mut [[u8; SHAKE128_RATE * 5]; 8],
    st_out: &mut [__m512i; 25],
) {
    let mut st = [_mm512_setzero_si512(); 25];
    let rho_ptrs = [
        rhos[0].as_ptr(), rhos[1].as_ptr(), rhos[2].as_ptr(), rhos[3].as_ptr(),
        rhos[4].as_ptr(), rhos[5].as_ptr(), rhos[6].as_ptr(), rhos[7].as_ptr(),
    ];
    for w in 0..4 {
        st[w] = load_u64_8x(&rho_ptrs, w * 8);
    }
    // Word 4 holds: byte 0 = col, byte 1 = row, byte 2 = 0x1F
    let w4 = _mm512_set_epi64(
        (cols[7] as i64) | ((rows[7] as i64) << 8) | (0x1F << 16),
        (cols[6] as i64) | ((rows[6] as i64) << 8) | (0x1F << 16),
        (cols[5] as i64) | ((rows[5] as i64) << 8) | (0x1F << 16),
        (cols[4] as i64) | ((rows[4] as i64) << 8) | (0x1F << 16),
        (cols[3] as i64) | ((rows[3] as i64) << 8) | (0x1F << 16),
        (cols[2] as i64) | ((rows[2] as i64) << 8) | (0x1F << 16),
        (cols[1] as i64) | ((rows[1] as i64) << 8) | (0x1F << 16),
        (cols[0] as i64) | ((rows[0] as i64) << 8) | (0x1F << 16),
    );
    st[4] = w4;
    st[20] = _mm512_set1_epi64(0x8000_0000_0000_0000u64 as i64);

    let out_ptrs = [
        out[0].as_mut_ptr(), out[1].as_mut_ptr(), out[2].as_mut_ptr(), out[3].as_mut_ptr(),
        out[4].as_mut_ptr(), out[5].as_mut_ptr(), out[6].as_mut_ptr(), out[7].as_mut_ptr(),
    ];

    for b in 0..5 {
        keccak_f1600_8x(&mut st);
        let base = b * SHAKE128_RATE;
        for w in 0..(SHAKE128_RATE / 8) {
            store_u64_8x(st[w], &out_ptrs, base + w * 8);
        }
    }
    *st_out = st;
}

/// Squeeze one additional SHAKE128 block from an 8-way state.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn shake128_8x_squeeze_block(
    st: &mut [__m512i; 25],
    out: &mut [[u8; SHAKE128_RATE]; 8],
) {
    keccak_f1600_8x(st);
    let out_ptrs = [
        out[0].as_mut_ptr(), out[1].as_mut_ptr(), out[2].as_mut_ptr(), out[3].as_mut_ptr(),
        out[4].as_mut_ptr(), out[5].as_mut_ptr(), out[6].as_mut_ptr(), out[7].as_mut_ptr(),
    ];
    for w in 0..(SHAKE128_RATE / 8) {
        store_u64_8x(st[w], &out_ptrs, w * 8);
    }
}

/// 8-way SampleInBall using 8-way AVX-512 SHAKE256.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX-512F (and AVX-512BW where used) and that
/// all slice/pointer arguments are valid for the lengths this function reads and writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn sample_in_ball_8x(
    c_tildes: [&[u8; C_TILDE_BYTES]; 8],
    cs: &mut [[i32; N]; 8],
) {
    let mut st = [_mm512_setzero_si512(); 25];
    let ptrs = [
        c_tildes[0].as_ptr(), c_tildes[1].as_ptr(), c_tildes[2].as_ptr(), c_tildes[3].as_ptr(),
        c_tildes[4].as_ptr(), c_tildes[5].as_ptr(), c_tildes[6].as_ptr(), c_tildes[7].as_ptr(),
    ];
    for w in 0..4 {
        st[w] = load_u64_8x(&ptrs, w * 8);
    }
    st[4] = _mm512_set1_epi64(0x1F);
    st[16] = _mm512_set1_epi64(0x8000_0000_0000_0000u64 as i64);
    keccak_f1600_8x(&mut st);

    let mut bufs = [[0u8; SHAKE256_RATE]; 8];
    let out_ptrs = [
        bufs[0].as_mut_ptr(), bufs[1].as_mut_ptr(), bufs[2].as_mut_ptr(), bufs[3].as_mut_ptr(),
        bufs[4].as_mut_ptr(), bufs[5].as_mut_ptr(), bufs[6].as_mut_ptr(), bufs[7].as_mut_ptr(),
    ];
    for w in 0..(SHAKE256_RATE / 8) {
        store_u64_8x(st[w], &out_ptrs, w * 8);
    }

    for lane in 0..8 {
        let mut signs = u64::from_le_bytes(bufs[lane][0..8].try_into().unwrap());
        let mut pos = 8usize;
        cs[lane] = [0i32; N];
        let mut need_scalar_fallback = false;

        for i in (N - TAU)..N {
            let b = loop {
                if pos >= SHAKE256_RATE {
                    need_scalar_fallback = true;
                    break 0;
                }
                let v = bufs[lane][pos] as usize;
                pos += 1;
                if v <= i {
                    break v;
                }
            };
            if need_scalar_fallback {
                break;
            }
            cs[lane][i] = cs[lane][b];
            cs[lane][b] = 1 - 2 * ((signs & 1) as i32);
            signs >>= 1;
        }

        if need_scalar_fallback {
            crate::verify_scalar::sample_in_ball_scalar(&mut cs[lane], c_tildes[lane]);
        }
    }
}
