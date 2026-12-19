#![allow(clippy::needless_range_loop)]
use mldsa_avx512::verify_scalar::{verify_internal_scalar, verify_mu_scalar, verify_scalar};
use mldsa_avx512::{
    has_avx512, verify, verify_batch, verify_batch_par, verify_internal, verify_mu, VerifyItem,
    MU_BYTES, PK_BYTES, SIG_BYTES,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct PromptFile {
    #[serde(rename = "testGroups")]
    test_groups: Vec<PromptGroup>,
}

#[derive(Deserialize)]
struct PromptGroup {
    #[serde(rename = "tgId")]
    tg_id: u32,
    #[serde(rename = "parameterSet")]
    parameter_set: String,
    #[serde(rename = "signatureInterface")]
    signature_interface: Option<String>,
    #[serde(rename = "preHash")]
    pre_hash: Option<String>,
    #[serde(rename = "externalMu")]
    external_mu: Option<bool>,
    tests: Vec<PromptTest>,
}

#[derive(Deserialize)]
struct PromptTest {
    #[serde(rename = "tcId")]
    tc_id: u32,
    pk: String,
    signature: String,
    message: Option<String>,
    context: Option<String>,
    mu: Option<String>,
}

#[derive(Deserialize)]
struct ExpectedFile {
    #[serde(rename = "testGroups")]
    test_groups: Vec<ExpectedGroup>,
}

#[derive(Deserialize)]
struct ExpectedGroup {
    tests: Vec<ExpectedTest>,
}

#[derive(Deserialize)]
struct ExpectedTest {
    #[serde(rename = "tcId")]
    tc_id: u32,
    #[serde(rename = "testPassed")]
    test_passed: bool,
}

#[test]
fn nist_acvp_fips204_mldsa44_sigver_all_paths() {
    let avx512 = has_avx512();
    if !avx512 {
        eprintln!("Note: AVX-512F not available on this CPU; verifying scalar fallback paths.");
    }

    let prompt_str = std::fs::read_to_string("test_vectors/acvp/prompt.json").unwrap();
    let expected_str = std::fs::read_to_string("test_vectors/acvp/expectedResults.json").unwrap();
    let prompt: PromptFile = serde_json::from_str(&prompt_str).unwrap();
    let expected: ExpectedFile = serde_json::from_str(&expected_str).unwrap();

    let mut exp_map = std::collections::HashMap::new();
    for g in expected.test_groups {
        for t in g.tests {
            exp_map.insert(t.tc_id, t.test_passed);
        }
    }

    let mut total = 0usize;
    let mut valid_cnt = 0usize;
    let mut invalid_cnt = 0usize;

    // Also collect all external pure cases to test 8-way batch & Rayon batch!
    let mut ext_pks: Vec<[u8; PK_BYTES]> = Vec::new();
    let mut ext_msgs: Vec<Vec<u8>> = Vec::new();
    let mut ext_ctxs: Vec<Vec<u8>> = Vec::new();
    let mut ext_sigs: Vec<[u8; SIG_BYTES]> = Vec::new();
    let mut ext_exp: Vec<bool> = Vec::new();

    for g in prompt.test_groups {
        if g.parameter_set != "ML-DSA-44" {
            continue;
        }
        if g.pre_hash.as_deref() == Some("preHash") {
            continue;
        }

        let iface = g.signature_interface.as_deref().unwrap_or("");
        let ext_mu = g.external_mu.unwrap_or(false);

        for t in g.tests {
            let pk_vec = hex::decode(&t.pk).unwrap();
            let sig_vec = hex::decode(&t.signature).unwrap();
            let expected_ok = *exp_map.get(&t.tc_id).unwrap();

            let (scalar_ok, avx_ok) = if pk_vec.len() != PK_BYTES || sig_vec.len() != SIG_BYTES {
                (false, false)
            } else {
                let pk: [u8; PK_BYTES] = pk_vec.try_into().unwrap();
                let sig: [u8; SIG_BYTES] = sig_vec.try_into().unwrap();
                match (iface, ext_mu) {
                    ("external", _) => {
                        let msg = hex::decode(t.message.as_deref().unwrap_or("")).unwrap();
                        let ctx = hex::decode(t.context.as_deref().unwrap_or("")).unwrap();
                        let s_ok = verify_scalar(&pk, &msg, &ctx, &sig);
                        let a_ok = verify(&pk, &msg, &ctx, &sig);
                        ext_pks.push(pk);
                        ext_msgs.push(msg);
                        ext_ctxs.push(ctx);
                        ext_sigs.push(sig);
                        ext_exp.push(expected_ok);
                        (s_ok, a_ok)
                    }
                    ("internal", true) => {
                        let mu: [u8; MU_BYTES] = hex::decode(t.mu.as_deref().unwrap()).unwrap().try_into().unwrap();
                        (verify_mu_scalar(&pk, &mu, &sig), verify_mu(&pk, &mu, &sig))
                    }
                    ("internal", false) => {
                        let msg = hex::decode(t.message.as_deref().unwrap_or("")).unwrap();
                        (verify_internal_scalar(&pk, &msg, &sig), verify_internal(&pk, &msg, &sig))
                    }
                    _ => panic!("Unexpected group tgId={}", g.tg_id),
                }
            };

            assert_eq!(scalar_ok, expected_ok, "Scalar ACVP mismatch tcId={}", t.tc_id);
            assert_eq!(avx_ok, expected_ok, "AVX-512 ACVP mismatch tcId={}", t.tc_id);
            total += 1;
            if expected_ok { valid_cnt += 1; } else { invalid_cnt += 1; }
        }
    }

    // Test verify_batch and verify_batch_par on all external ACVP vectors (15 items -> exercises 8-way + 7-item remainder!)
    let items: Vec<VerifyItem<'_>> = (0..ext_pks.len())
        .map(|i| VerifyItem {
            pk: &ext_pks[i],
            msg: &ext_msgs[i],
            ctx: &ext_ctxs[i],
            sig: &ext_sigs[i],
        })
        .collect();
    assert_eq!(verify_batch(&items), ext_exp, "verify_batch ACVP mismatch");
    assert_eq!(verify_batch_par(&items), ext_exp, "verify_batch_par ACVP mismatch");

    assert_eq!(total, 45);
    println!(
        "NIST ACVP ML-DSA-44 sigVer PASSED (avx512={}, scalar + single + 8-way batch + Rayon): {}/{} (valid={}, invalid={})", avx512,
        total, total, valid_cnt, invalid_cnt
    );
}
