<p align="center">
  <img src=".github/logo.svg" alt="mldsa-avx512" width="640" />
</p>

# mldsa-avx512

8-way AVX-512 batch **ML-DSA-44 (FIPS 204)** signature verification engine in pure Rust, built for high-throughput validator `sigverify` pipelines (Solana Edgenet).

- **494,484 verifications/sec** (`2.02 µs/sig`) on 8 Intel Xeon cores (`4096`-sig batch) — **8.55× faster** than `fips204 0.5.1` and **4.43× faster** than RustCrypto `ml-dsa 0.1.3`.
- **63,125 verifications/sec** (`15.84 µs/sig`) on a **single core** (`8`-way AVX-512 batch) — **8.48× faster** than `fips204` and **4.26× faster** than `ml-dsa`.
- **45 / 45** official NIST ACVP FIPS 204 ML-DSA-44 Pure / Internal / External-`μ` `sigVer` test vectors passing across scalar, single-sig AVX-512, 8-way AVX-512 batch, and Rayon batch.
- **1,000,000 / 1,000,000** differential fuzzing cases against `fips204 0.5.1` (and 100,000 cross-checked against `ml-dsa 0.1.3` + scalar reference) with **0 divergences**.
- Zero C FFI, zero unsafe external crypto dependencies, runtime CPUID dispatch (`is_x86_feature_detected!("avx512f")`) with bit-exact scalar fallback.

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
**Workload:** Unique ML-DSA-44 keypairs & valid signatures over 256-byte transaction messages, raw-byte verification (`[u8; 1312]` pk + `[u8; 2420]` sig).

### Single-Core Throughput

| Engine | Batch = 8 | Batch = 64 | Batch = 512 | Batch = 4096 | Speedup vs `fips204` (4096) | Speedup vs `ml-dsa` (4096) |
|---|---:|---:|---:|---:|---:|---:|
| `fips204 0.5.1` (1-core) | 134.42 µs (7,439/s) | 134.13 µs (7,455/s) | 134.34 µs (7,444/s) | 134.37 µs (7,442/s) | 1.00× | 0.50× |
| `ml-dsa 0.1.3` (1-core) | 70.27 µs (14,231/s) | 66.74 µs (14,984/s) | 67.08 µs (14,907/s) | 67.49 µs (14,817/s) | 1.99× | 1.00× |
| `mldsa-avx512` scalar (1-core) | 44.07 µs (22,693/s) | 44.35 µs (22,549/s) | 44.48 µs (22,482/s) | 44.26 µs (22,595/s) | 3.04× | 1.52× |
| `mldsa-avx512` single (1-core) | 20.24 µs (49,396/s) | 20.53 µs (48,699/s) | 22.15 µs (45,147/s) | 20.42 µs (48,964/s) | 6.58× | 3.30× |
| **`mldsa-avx512` 8×-batch (1-core)** | **15.61 µs (64,053/s)** | **16.81 µs (59,483/s)** | **15.83 µs (63,176/s)** | **15.84 µs (63,125/s)** | **8.48×** | **4.26×** |

### 8-Core Parallel Throughput (Rayon)

| Engine | Batch = 8 | Batch = 64 | Batch = 512 | Batch = 4096 | Speedup vs `fips204` (4096) | Speedup vs `ml-dsa` (4096) |
|---|---:|---:|---:|---:|---:|---:|
| `fips204 0.5.1` (8-core) | 20.33 µs (49,193/s) | 19.00 µs (52,633/s) | 18.12 µs (55,185/s) | 17.29 µs (57,851/s) | 1.00× | 0.52× |
| `ml-dsa 0.1.3` (8-core) | 12.48 µs (80,102/s) | 9.62 µs (103,914/s) | 8.87 µs (112,711/s) | 8.95 µs (111,725/s) | 1.93× | 1.00× |
| **`mldsa-avx512` 8×-batch (8-core)** | **4.53 µs (220,524/s)** | **2.63 µs (380,759/s)** | **2.19 µs (457,380/s)** | **2.02 µs (494,484/s)** | **8.55×** | **4.43×** |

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
Executed via `examples/difftest.rs` across 8 cores in `16.40s` (`60,964 cases/sec`):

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

# 3. Run Xeon AVX-512 benchmarks vs fips204 0.5.1 & ml-dsa 0.1.3
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench
```

Requires Rust `>= 1.89` (for stable `stdarch_x86_avx512`).

## License

MIT — see [LICENSE](LICENSE).
