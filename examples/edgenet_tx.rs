//! Verifies the ML-DSA-44 signatures of a real Solana edgenet v2 transaction (SIMD-0759).
//!
//! Default input: test_vectors/edgenet/quantum-escrow-tx.b64, the base64 wire bytes of
//! edgenet tx 13b2fd9f78212d221b210b222394391972ee02296596b0b8412fdaa811ec27b2
//! (a maker/taker swap through the quantum-escrow Anchor program, two ML-DSA-44 signers).
//!
//! Wire layout: message bytes (start with 0x82) followed by one typed signature per signer.
//! An ML-DSA-44 typed signature is [scheme 0x01][bump][public key 1312][signature 2420].
//! Each signature is ML-DSA.Sign (pure) over the message bytes, with the signer's 32-byte
//! address as the context string. The address is the System Program PDA of
//! ["typed-signer", 0x01, sha256(public key), bump].
//!
//! Run: cargo run --release --example edgenet_tx [path/to/tx.b64]

use mldsa_avx512::{verify, verify_batch, VerifyItem};
use sha2::{Digest, Sha256};

const ED25519_SCHEME: u8 = 0x00;
const ML_DSA_44_SCHEME: u8 = 0x01;
const PK: usize = 1312;
const SIG: usize = 2420;
const ML_DSA_ENTRY: usize = 2 + PK + SIG;
const ED25519_ENTRY: usize = 1 + 64;

fn typed_signer_address(pk: &[u8], bump: u8) -> [u8; 32] {
    let pk_hash = Sha256::digest(pk);
    let mut h = Sha256::new();
    h.update(b"typed-signer");
    h.update([ML_DSA_44_SCHEME]);
    h.update(pk_hash);
    h.update([bump]);
    h.update([0u8; 32]); // System Program id
    h.update(b"ProgramDerivedAddress");
    h.finalize().into()
}

fn b64_decode(s: &str) -> Vec<u8> {
    let val = |c: u8| match c { b'A'..=b'Z' => c - b'A', b'a'..=b'z' => c - b'a' + 26, b'0'..=b'9' => c - b'0' + 52, b'+' => 62, b'/' => 63, _ => panic!("bad base64") };
    let mut out = Vec::new();
    let mut acc = 0u32;
    let mut bits = 0;
    for &c in s.as_bytes().iter().filter(|&&c| c != b'=') {
        acc = acc << 6 | val(c) as u32;
        bits += 6;
        if bits >= 8 { bits -= 8; out.push((acc >> bits) as u8); }
    }
    out
}

fn b58(bytes: &[u8]) -> String {
    const A: &[u8] = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
    let mut digits = vec![0u8];
    for &b in bytes {
        let mut carry = b as u32;
        for d in digits.iter_mut() {
            carry += (*d as u32) << 8;
            *d = (carry % 58) as u8;
            carry /= 58;
        }
        while carry > 0 { digits.push((carry % 58) as u8); carry /= 58; }
    }
    let zeros = bytes.iter().take_while(|&&b| b == 0).count();
    let mut s = "1".repeat(zeros);
    s.extend(digits.iter().rev().map(|&d| A[d as usize] as char));
    s
}

/// Splits the tail of a v2 wire transaction into typed signatures, walking back from the end.
/// Returns (message, entries) where each entry is (bump, pk, sig) for ML-DSA-44 signers.
type Split<'a> = (&'a [u8], Vec<(u8, &'a [u8], &'a [u8])>);

fn split(wire: &[u8], signers: usize) -> Option<Split<'_>> {
    // Try every ML-DSA/Ed25519 mix whose tail parses and whose message starts with 0x82.
    for mask in 0u32..(1 << signers) {
        let tail: usize = (0..signers).map(|i| if mask >> i & 1 == 1 { ED25519_ENTRY } else { ML_DSA_ENTRY }).sum();
        if tail >= wire.len() { continue; }
        let msg_len = wire.len() - tail;
        if wire[0] != 0x82 { return None; }
        let mut off = msg_len;
        let mut out = Vec::new();
        let mut ok = true;
        for i in 0..signers {
            let ed = mask >> i & 1 == 1;
            let want = if ed { ED25519_SCHEME } else { ML_DSA_44_SCHEME };
            if wire[off] != want { ok = false; break; }
            if ed { off += ED25519_ENTRY; continue; }
            out.push((wire[off + 1], &wire[off + 2..off + 2 + PK], &wire[off + 2 + PK..off + ML_DSA_ENTRY]));
            off += ML_DSA_ENTRY;
        }
        if ok && off == wire.len() { return Some((&wire[..msg_len], out)); }
    }
    None
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| "test_vectors/edgenet/quantum-escrow-tx.b64".into());
    let wire = b64_decode(std::fs::read_to_string(&path).expect("read tx").trim());
    let signers = wire[1] as usize; // header.numRequiredSignatures
    let (msg, entries) = split(&wire, signers).expect("not a v2 transaction with typed signatures");
    println!("tx: {} bytes, message {} bytes, {} signer(s), {} ML-DSA-44", wire.len(), msg.len(), signers, entries.len());

    let mut owned = Vec::new();
    for (bump, pk, sig) in &entries {
        let addr = typed_signer_address(pk, *bump);
        let in_msg = msg.windows(32).any(|w| w == addr);
        owned.push((addr, <[u8; PK]>::try_from(*pk).unwrap(), <[u8; SIG]>::try_from(*sig).unwrap(), in_msg));
    }

    let mut all = true;
    for (i, (addr, pk, sig, in_msg)) in owned.iter().enumerate() {
        let ok = verify(pk, msg, addr, sig);
        all &= ok && *in_msg;
        println!("signer {i}: {}  address in message: {}  signature: {}", b58(addr), in_msg, if ok { "VALID" } else { "INVALID" });
    }

    let items: Vec<VerifyItem<'_>> = owned.iter().map(|(a, pk, sig, _)| VerifyItem { pk, msg, ctx: a, sig }).collect();
    let batch = verify_batch(&items);
    println!("8-way AVX-512 batch: {:?}", batch);
    all &= batch.iter().all(|&b| b);

    // Negative check: one flipped message bit must fail.
    let mut bad = msg.to_vec();
    bad[msg.len() - 1] ^= 1;
    let rejected = !verify(&owned[0].1, &bad, &owned[0].0, &owned[0].2);
    println!("tampered message rejected: {rejected}");
    all &= rejected;

    println!("{}", if all { "PASS" } else { "FAIL" });
    std::process::exit(if all { 0 } else { 1 });
}
