<p align="center">
  <img src=".github/logo.svg" alt="mldsa-avx512" width="640" />
</p>

# mldsa-avx512

8-way AVX-512 batch **ML-DSA-44 (FIPS 204)** signature verification engine in pure Rust, built for high-throughput validator `sigverify` pipelines (Solana Edgenet).

- **478,235 verifications/sec** (`2.09 µs/sig`) on 8 Intel Xeon cores (`4096`-sig batch, cold raw wire bytes) — **8.23× faster** than `fips204 0.5.1`, **4.06× faster** than RustCrypto `ml-dsa 0.1.3` (raw bytes), and **1.66× faster** than `ml-dsa 0.1.3` even with **pre-decoded** keys & signatures.
- **61,843 verifications/sec** (`16.17 µs/sig`) on a **single core** (`8`-way AVX-512 batch) — **8.39× faster** than `fips204`, **4.19× faster** than `ml-dsa` (raw), and **1.75× faster** than `ml-dsa` (pre-decoded).
- **45 / 45** official NIST ACVP FIPS 204 ML-DSA-44 Pure / Internal / External-`μ` `sigVer` test vectors passing across scalar, single-sig AVX-512, 8-way AVX-512 batch, and Rayon batch.
- **1,000,000 / 1,000,000** differential fuzzing cases against `fips204 0.5.1` (and 100,000 cross-checked against `ml-dsa 0.1.3` + scalar reference) with **0 divergences**.
- Zero C FFI, zero unsafe external crypto dependencies, runtime CPUID dispatch (`is_x86_feature_detected!("avx512f")`) with bit-exact scalar fallback on non-AVX-512 CPUs.

---

## Real Solana Edgenet Transaction

`examples/edgenet_tx.rs` verifies both ML-DSA-44 signatures of a live edgenet v2 transaction ([SIMD-0759](https://github.com/solana-foundation/solana-improvement-documents/blob/main/proposals/0759-typed-transaction-signers.md) typed signers): [`13b2fd9f…27b2`](https://explorer.solana.com/tx/13b2fd9f78212d221b210b222394391972ee02296596b0b8412fdaa811ec27b2?cluster=edgenet), a maker/taker token swap through the [quantum-escrow](https://github.com/ASCorreia/quantum-escrow) Anchor program. The base64 wire bytes are in `test_vectors/edgenet/`.

It parses the typed signatures, derives each signer address from its public key (`["typed-signer", 0x01, sha256(pk), bump]`), checks the address is in the message, and verifies with that address as the FIPS 204 context string, both single and 8-way batch:

```text
tx: 8036 bytes, message 568 bytes, 2 signer(s), 2 ML-DSA-44
signer 0: FxrAyyH6scMA7RzfBwKP2WPkmKM4y1cCJd91aMtnxQrb  address in message: true  signature: VALID
signer 1: HpPhbCshBTGZsaZLpizUJTWif6Dv1CxQHw2SqpzK6Nfe  address in message: true  signature: VALID
8-way AVX-512 batch: [true, true]
tampered message rejected: true
PASS
```

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release --example edgenet_tx
```

---

## Architecture

### 1. 8-Way AVX-512 `Keccak-f[1600]` (`src/keccak_avx512.rs`)
- Holds 8 independent 1600-bit sponge states across 25 `__m512i` (`zmm`) lanes.
- Uses **`vpternlogq`** (`_mm512_ternarylogic_epi64`) for 3-input XOR (`0x96`) in `θ` and fused `a ^ (~b & c)` (`0xD2`) in `χ`, plus native single-instruction **`vprolq`** (`_mm512_rol_epi64`) for `θ`/`ρ` rotations.
- Runs all 5 SHAKE stages in 8-way lockstep:
  - `tr = SHAKE256(pk, 64)`
  - `μ = SHAKE256(tr || M', 64)` (supports arbitrary & differing message/context lengths across lanes)
  - `SampleInBall(c̃)`
  - `ExpandA(ρ)` — streams all 16 matrix polynomials `A[0..4][0..4]` in 8-way lockstep without materializing the matrix in RAM (for single-sig `verify()`, packs 8 matrix entries per call so all 16 entries complete in 2 calls)
  - `c̃' = SHAKE256(μ || w1Encode(w₁), 32)`

### 2. 16-Lane AVX-512 Montgomery NTT & Polynomial Kernels (`src/ntt_avx512.rs`)
- Loads all 256 `i32` coefficients into 16 `zmm` registers (`zmm0..zmm15`), leaving 16 `zmm` registers for constants and temporaries — **zero stack spills** across all 8 Cooley-Tukey / Gentleman-Sande layers.
- Pair-transposes `(v[2g], v[2g+1])` via `_mm512_shuffle_i32x4` (layer 4) and `_mm512_permutex2var_epi32` (layers 5–7) for **100% 16-lane SIMD utilization** on every layer.
- 16-lane Montgomery multiplication via `_mm512_mul_epi32` (`vpmuldq`) + single-instruction masked recombination (`_mm512_mask_mov_epi32(..., 0xAAAA, ...)`).
- Vectorized 16-lane `pointwise_montgomery`, `pointwise_acc_montgomery`, `sub_pointwise_reduce32`, `UseHint` (`γ₂ = (q-1)/88 = 95232`), and `||z||_∞ < γ₁ - β` norm check.

---

## Benchmarks (Measured on 8-Core Intel Xeon AVX-512)

**Host:** 8-core Intel Xeon (`avx512f`, `avx512dq`, `avx512bw`, `avx512vl`, `avx512ifma`, `avx512vbmi`, `gfni`, `sha_ni`)  
**Compiler:** `rustc 1.100.1`, `RUSTFLAGS="-C target-cpu=native"`, `--release` (`lto = "fat"`, `codegen-units = 1`)  
**Workload:** Unique ML-DSA-44 keypairs & valid signatures over 256-byte transaction messages. All rows verify `assert!(all_valid)` inside the timed loop. Both **raw wire bytes** (`[u8; 1312]` pk + `[u8; 2420]` sig, matching validator `sigverify`) and **pre-decoded** `ml-dsa 0.1.3` (`VerifyingKey` + `Signature` decoded outside the timed loop) are reported for full fairness.

### Single-Core Throughput

| Engine | Batch = 8 | Batch = 64 | Batch = 512 | Batch = 4096 | vs `fips204` (4096) | vs `ml-dsa` raw (4096) | vs `ml-dsa` pre-dec (4096) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fips204 0.5.1` raw (1-core) | 135.81 µs (7,363/s) | 135.24 µs (7,394/s) | 135.60 µs (7,375/s) | 135.61 µs (7,374/s) | 1.00× | 0.50× | 0.21× |
| `ml-dsa 0.1.3` raw (1-core) | 67.74 µs (14,762/s) | 67.07 µs (14,909/s) | 69.39 µs (14,411/s) | 67.69 µs (14,773/s) | 2.00× | 1.00× | 0.42× |
| `ml-dsa 0.1.3` pre-decoded (1-core) | 26.27 µs (38,067/s) | 25.49 µs (39,226/s) | 26.52 µs (37,701/s) | 28.36 µs (35,262/s) | 4.78× | 2.39× | 1.00× |
| `mldsa-avx512` scalar raw (1-core) | 46.48 µs (21,516/s) | 44.48 µs (22,480/s) | 45.24 µs (22,106/s) | 44.26 µs (22,594/s) | 3.06× | 1.53× | 0.64× |
| `mldsa-avx512` single raw (1-core) | 24.29 µs (41,169/s) | 21.41 µs (46,711/s) | 21.40 µs (46,738/s) | 21.22 µs (47,125/s) | 6.39× | 3.19× | 1.34× |
| **`mldsa-avx512` 8×-batch raw (1-core)** | **16.39 µs (61,013/s)** | **15.95 µs (62,681/s)** | **15.92 µs (62,829/s)** | **16.17 µs (61,843/s)** | **8.39×** | **4.19×** | **1.75×** |

### 8-Core Parallel Throughput (Rayon)

| Engine | Batch = 8 | Batch = 64 | Batch = 512 | Batch = 4096 | vs `fips204` (4096) | vs `ml-dsa` raw (4096) | vs `ml-dsa` pre-dec (4096) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fips204 0.5.1` raw (8-core) | 24.34 µs (41,087/s) | 18.66 µs (53,584/s) | 17.42 µs (57,414/s) | 17.21 µs (58,089/s) | 1.00× | 0.49× | 0.20× |
| `ml-dsa 0.1.3` raw (8-core) | 13.63 µs (73,366/s) | 9.58 µs (104,434/s) | 8.76 µs (114,175/s) | 8.49 µs (117,775/s) | 2.03× | 1.00× | 0.41× |
| `ml-dsa 0.1.3` pre-decoded (8-core) | 6.24 µs (160,356/s) | 4.08 µs (245,286/s) | 3.61 µs (277,310/s) | 3.47 µs (288,466/s) | 4.97× | 2.45× | 1.00× |
| **`mldsa-avx512` 8×-batch raw (8-core)** | **5.94 µs (168,387/s)** | **3.11 µs (321,216/s)** | **2.22 µs (451,212/s)** | **2.09 µs (478,235/s)** | **8.23×** | **4.06×** | **1.66×** |

---

## Verification & Correctness

### 1. Official NIST ACVP FIPS 204 ML-DSA-44 KATs
Source: `usnistgov/ACVP-Server` `ML-DSA-sigVer-FIPS204` (`test_vectors/acvp/prompt.json` & `expectedResults.json`).

| ACVP Test Group | Interface | Vectors | Valid | Invalid | Scalar | AVX-512 Single | AVX-512 8× Batch | Rayon Batch |
|---|---|---:|---:|---:|---|---|---|---|
| `tgId=1` | External Pure (`verify`) | 15 | 3 | 12 | 15/15 | 15/15 | 15/15 | 15/15 |
| `tgId=7` | Internal `externalMu` (`verify_mu`) | 15 | 3 | 12 | 15/15 | 15/15 | — | — |
| `tgId=8` | Internal (`verify_internal`) | 15 | 3 | 12 | 15/15 | 15/15 | — | — |
| **Total** | **ML-DSA-44 Pure / Internal / `μ`** | **45** | **9** | **36** | **45/45** | **45/45** | **15/15** | **15/15** |

*(HashML-DSA `tgId=2` pre-hash mode is intentionally out of scope; Solana Edgenet uses Pure ML-DSA-44.)*

### 2. Differential Fuzzing (1,000,000 Cases)
Executed via `examples/difftest.rs` across 8 cores in `17.20s` (`58,145 cases/sec`):

| Oracle / Path | Cases Executed | Valid | Invalid | Divergences |
|---|---:|---:|---:|---:|
| `mldsa-avx512` 8×-batch vs `fips204 0.5.1` | 1,000,000 | 200,482 | 799,518 | **0** |
| Cross-check vs RustCrypto `ml-dsa 0.1.3` | 100,000 | ~20,000 | ~80,000 | **0** |
| Cross-check `verify()` single + `verify_scalar()` | 100,000 | ~20,000 | ~80,000 | **0** |

Mutation coverage includes: valid signatures with varying message lengths (`0..1024 B`) and context lengths (`0..255 B`), `pk` bit-flips (`ρ` and `t₁`), `sig` bit-flips (`c̃` and `z`), `ctx.len() == 256` overlong context boundary, adversarial hint decoding (index overflow `limit > 80`, non-monotonic limits, duplicate/non-increasing hint indices, non-zero trailing hint bytes), exact `||z||_∞ == γ₁ - β = 130994` norm boundaries (`±130994`, `±130993`), all-zero / all-`0xFF` / random garbage inputs, and mixed valid/invalid 8-way batches with differing message lengths.

### 3. Bit-Exact AVX-512 vs Scalar Kernel Equivalence
`tests/equivalence.rs` verifies bit-for-bit equality between scalar and AVX-512 implementations on randomized inputs for:
- `keccak_f1600_8x` vs 8× `keccak_f1600_scalar`
- `ntt_avx512` vs `ntt_scalar`
- `invntt_tomont_avx512` vs `invntt_tomont_scalar`
- `pointwise_montgomery_avx512` vs `pointwise_montgomery_scalar`
- `use_hint_poly_avx512` vs `use_hint_scalar`
- `poly_chknorm_avx512` vs `poly_chknorm`

---

## API

```rust
use mldsa_avx512::{verify, verify_internal, verify_mu, verify_batch, verify_batch_par, VerifyItem};

// Single signature (FIPS 204 Pure ML-DSA-44, default ctx = b"" for Solana Edgenet)
let ok: bool = verify(&pk, msg, b"", &sig);

// Single-threaded 8-way AVX-512 batch
let results: Vec<bool> = verify_batch(&items);

// Multi-threaded Rayon + 8-way AVX-512 batch
let results: Vec<bool> = verify_batch_par(&items);
```

---

## Reproducing All Results

```bash
# 1. Run NIST ACVP KATs + AVX-512 vs scalar bit-exact equivalence tests
RUSTFLAGS="-C target-cpu=native" cargo test --release -- --nocapture

# 2. Run 1,000,000 differential fuzzing cases vs fips204 & ml-dsa
RUSTFLAGS="-C target-cpu=native" cargo run --release --example difftest -- 1000000

# 3. Run Xeon AVX-512 benchmarks vs fips204 0.5.1 & ml-dsa 0.1.3 (raw + pre-decoded)
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench
```

Requires Rust `>= 1.89` (for stable `stdarch_x86_avx512`).

## License

MIT — see [LICENSE](LICENSE).
