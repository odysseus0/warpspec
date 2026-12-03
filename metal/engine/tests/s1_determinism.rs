//! S1 repeat-run determinism test: runs every inner-test model 5 times with default S3/S4/S5
//! verification and per-level digests enabled, requiring bit-for-bit identical totals and
//! per-level digests on every run (one differing run is a failure, not a flake).

use std::path::{Path, PathBuf};

use warpspec_metal::bfs::{BfsConfig, Strategy, run_bfs};
use warpspec_metal::metal_rt::MetalContext;
use warpspec_metal::model_abi::load_model;
use warpspec_metal::verify::VerifyMode;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn test_s1_repeat_run_determinism_all_inner_models() {
    let ctx = MetalContext::new().expect("Metal device required");
    let root = repo_root();
    let models = [
        ("ewd998_n3", "model/gen/ewd998_n3.rs"),
        ("lm_c10", "model/gen/lm_c10.rs"),
        ("pc_a4", "model/gen/pc_a4.rs"),
        ("kvs_medium", "model/gen/kvs_medium.rs"),
        ("kvs_medium_nosym", "model/gen/kvs_medium_nosym.rs"),
    ];

    const REPEATS: usize = 5;

    for (name, rel) in models {
        let p = root.join(rel);
        let model = load_model(name, Some(&p), false).unwrap();
        let mut baseline_totals: Option<(u64, u64, u64, u64)> = None;
        let mut baseline_levels: Option<serde_json::Value> = None;

        for rep in 0..REPEATS {
            let cfg = BfsConfig {
                strategy: Strategy::Auto,
                threads: 16,
                slots: None,
                frontier: None,
                inline: false,
                digests: true,
                profile: false,
                no_trace: true,
                trace_limit: 1 << 20,
                gpu_min_width: 16_384,
                chunk_states: 524_288,
                cand_cap: 2_097_152,
                verify_mode: VerifyMode::Default,
                force_build_check: rep == 0,
                verify_report: false,
                save_failing_level: None,
            };
            let out = run_bfs(&ctx, &model, &cfg)
                .unwrap_or_else(|e| panic!("run {rep} of {name} failed: {e}"));
            let totals = (
                out["distinct"].as_u64().unwrap(),
                out["generated_all"].as_u64().unwrap(),
                out["generated_in_model"].as_u64().unwrap(),
                out["depth"].as_u64().unwrap(),
            );
            let levels = out["extra"]["levels"].clone();
            assert!(
                levels.as_array().is_some_and(|a| !a.is_empty()),
                "{name} run {rep} missing per-level digests"
            );
            if let Some(bt) = baseline_totals {
                assert_eq!(
                    totals, bt,
                    "determinism failure on {name} run {rep}: totals {totals:?} != {bt:?}"
                );
                assert_eq!(
                    &levels,
                    baseline_levels.as_ref().unwrap(),
                    "determinism failure on {name} run {rep}: per-level digests differed!"
                );
            } else {
                baseline_totals = Some(totals);
                baseline_levels = Some(levels);
            }
        }
        let bt = baseline_totals.unwrap();
        eprintln!(
            "S1 determinism {name}: {REPEATS}/{REPEATS} runs identical ({}/{}/{})",
            bt.0, bt.1, bt.3
        );
    }
}
