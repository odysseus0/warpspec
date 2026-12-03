//! S4 runtime checking, S6 shadow mode, and failing-level save/replay verification tests.
//!
//! Covers:
//! 1. S6 `--shadow` passes on real multi-million-state and family-loop models.
//! 2. S4 negative control: over-dropping GPU RO filter is caught live by `verify_chunk_rand_samples`
//!    with `"GPU filter dropped unseen fingerprint"`.
//! 3. S4 negative control: mistranslated successor is caught live by `verify_chunk_rand_samples`
//!    and `drain_cov_samples`.
//! 4. S6 negative control: 1-state dropped unseen successor is caught by `verify_shadow_chunk`.
//! 5. Failing-level snapshot save (`save_level_snapshot`) + 20x deterministic GPU replay
//!    (`replay_level_snapshot`) with exact CPU parity.

use std::fs;
use std::path::{Path, PathBuf};

use warpspec_metal::bfs::{BfsConfig, Strategy, replay_level_snapshot, run_bfs};
use warpspec_metal::dedup::SharedFpTable;
use warpspec_metal::metal_rt::{
    ExpandParams, MetalContext, ModelPipelines, TgStats, bind_buffer, bind_bytes,
};
use warpspec_metal::model_abi::{load_model, sha256_hex};
use warpspec_metal::msl_trans::{TranslateOpts, translate_model_to_msl_opts};
use warpspec_metal::verify::{
    COV_SAMPLE_CAP, COV_TARGET_K_DEFAULT, RAND_REC_CAP, RuntimeChecker, VerifyMode,
    save_level_snapshot, verify_shadow_chunk,
};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn build_pipes_from_msl(
    ctx: &MetalContext,
    translated: warpspec_metal::msl_trans::TranslatedModel,
) -> ModelPipelines {
    let msl_hash = sha256_hex(&[translated.msl.as_bytes()]);
    let lib = ctx
        .compile_library_source(&translated.msl)
        .expect("MSL must compile");
    ModelPipelines {
        fp_pipe: ctx
            .build_pipeline(lib.as_ref(), "metal_fp_kernel", None)
            .unwrap(),
        expand_emit_pipe: ctx
            .build_pipeline(lib.as_ref(), "metal_expand_emit_kernel", None)
            .unwrap(),
        s3_funcs_pipe: ctx
            .build_pipeline(lib.as_ref(), "metal_s3_check_funcs_kernel", None)
            .unwrap(),
        s3_actions_pipe: ctx
            .build_pipeline(lib.as_ref(), "metal_s3_check_actions_kernel", None)
            .unwrap(),
        level_digest_pipe: ctx
            .build_pipeline(lib.as_ref(), "metal_level_digest_kernel", None)
            .unwrap(),
        msl_hash,
        translated,
    }
}

#[test]
fn test_s6_shadow_mode_passes_on_real_and_family_models() {
    let ctx = MetalContext::new().expect("Metal device required");
    let root = repo_root();

    // 1. ewd998_n3 (1.52M states, wide GPU levels)
    let ewd_path = root.join("model/gen/ewd998_n3.rs");
    let ewd = load_model("ewd998_n3", Some(&ewd_path), false).unwrap();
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
        verify_mode: VerifyMode::Shadow,
        force_build_check: false,
        verify_report: false,
        save_failing_level: None,
    };
    let out = run_bfs(&ctx, &ewd, &cfg).expect("S6 shadow BFS on ewd998_n3 must pass");
    assert_eq!(out["distinct"].as_u64(), Some(1_520_618));
    assert_eq!(out["extra"]["verify"]["mode"].as_str(), Some("shadow"));
    assert!(out["extra"]["verify"]["gpu_host_digests_checked"].as_u64().unwrap() > 10);

    // 2. Family-loop model forced onto GPU from depth 0 in S6 shadow mode
    let fam_path = root.join("metal/refs/models/s_specs_regress_familyloops.rs");
    let fam = load_model("s_specs_regress_familyloops", Some(&fam_path), false).unwrap();
    let fam_cfg = BfsConfig {
        gpu_min_width: 1,
        ..cfg
    };
    let fam_out = run_bfs(&ctx, &fam, &fam_cfg).expect("S6 shadow BFS on familyloops must pass");
    assert!(fam_out["distinct"].as_u64().unwrap() > 0);
    assert!(fam_out["extra"]["verify"]["s4"]["total_gpu_states"].as_u64().unwrap() > 0);
}

#[test]
fn test_s4_negative_controls_catch_over_dropping_filter_and_mistranslation() {
    let ctx = MetalContext::new().expect("Metal device required");
    let root = repo_root();
    let ewd_path = root.join("model/gen/ewd998_n3.rs");
    let model = load_model("ewd998_n3", Some(&ewd_path), false).unwrap();
    let w = model.w();

    // Seed init states into table & frontier buffer
    let table = SharedFpTable::new(&ctx, 65_536).unwrap();
    let init_words = model.init_words();
    let cur_len = init_words.len() / w;
    let mut init_fps = vec![0u64; cur_len];
    model.fingerprint_batch(init_words, &mut init_fps);
    for &fp in &init_fps {
        let _ = table.insert(fp);
    }
    let mut cur_buf = ctx.alloc_shared(cur_len * w * 8).unwrap();
    cur_buf
        .as_mut_slice::<u64>(cur_len * w)
        .copy_from_slice(init_words);

    // Control A: Mutate `ro_table_contains` to always return `true` (over-dropping filter!)
    let mut bad_filter_tr = translate_model_to_msl_opts(
        &model.source_text,
        TranslateOpts {
            include_bench: false,
            include_verify: true,
        },
    )
    .unwrap();
    let needle = "if (fp_lo == 0u || fp_hi == 0u) return false;";
    assert!(bad_filter_tr.msl.contains(needle));
    bad_filter_tr.msl = bad_filter_tr
        .msl
        .replacen(needle, "return true; // injected over-drop bug", 1);
    let bad_filter_pipes = build_pipes_from_msl(&ctx, bad_filter_tr);

    let mut checker = RuntimeChecker::new(
        &ctx,
        w,
        &bad_filter_pipes.translated,
        VerifyMode::Default,
        COV_TARGET_K_DEFAULT,
    )
    .unwrap();

    let cand_cap = 65_536usize;
    let cand_fps = ctx.alloc_shared(cand_cap * 8).unwrap();
    let cand_states = ctx.alloc_shared(cand_cap * w * 8).unwrap();
    let mut cand_len = ctx.alloc_shared(64).unwrap();
    cand_len.as_mut_slice::<u32>(1)[0] = 0;
    let tg_out = ctx.alloc_shared(16 * size_of::<TgStats>()).unwrap();
    checker.reset_slot_rand_len(0);

    let params = ExpandParams {
        base: 0,
        count: cur_len as u64,
        cand_cap: cand_cap as u64,
        table_cap: table.cap,
        filter_mode: 1,
        cov_enabled: 1,
        cov_words: checker.cov_words as u32,
        cov_target_k: COV_TARGET_K_DEFAULT,
        cov_sample_cap: COV_SAMPLE_CAP as u32,
        rand_sample_cap: RAND_REC_CAP as u32,
        sample_mask: 1, // sample ~50% of states so dropped unseen fps are immediately sampled
        sample_seed: 12345,
    };
    ctx.dispatch_threadgroups_sync(bad_filter_pipes.expand_emit_pipe.as_ref(), 1, 256, |enc| unsafe {
        bind_buffer(enc, &cur_buf, 0, 0);
        bind_buffer(enc, &cand_fps, 0, 1);
        bind_buffer(enc, &cand_states, 0, 2);
        bind_buffer(enc, &cand_len, 0, 3);
        bind_buffer(enc, &tg_out, 0, 4);
        bind_buffer(enc, &table.buf, 0, 5);
        bind_bytes(enc, &params, 6);
        bind_buffer(enc, &checker.cov_need_buf, 0, 7);
        bind_buffer(enc, &checker.cov_claimed_buf, 0, 8);
        bind_buffer(enc, &checker.cov_sample_states_buf, 0, 9);
        bind_buffer(enc, &checker.cov_sample_len_buf, 0, 10);
        bind_buffer(enc, &checker.rand_recs_bufs[0], 0, 11);
        bind_buffer(enc, &checker.rand_states_bufs[0], 0, 12);
        bind_buffer(enc, &checker.rand_rec_len_bufs[0], 0, 13);
    })
    .unwrap();

    let err_a = checker
        .verify_chunk_rand_samples(&model, &table, init_words, 0, 0)
        .expect_err("S4 MUST catch over-dropping RO filter");
    assert!(
        format!("{err_a}").contains("GPU filter dropped unseen fingerprint"),
        "unexpected error message: {err_a}"
    );

    // Control B: Mutate a successor bit inside `build()` and verify BOTH random S4 and coverage-first S4 catch it!
    let mut bad_build_tr = translate_model_to_msl_opts(
        &model.source_text,
        TranslateOpts {
            include_bench: false,
            include_verify: true,
        },
    )
    .unwrap();
    bad_build_tr.msl = bad_build_tr
        .msl
        .replacen("case 3u: {", "case 3u: { t.w[0] ^= (1ULL << 63);", 1);
    let bad_build_pipes = build_pipes_from_msl(&ctx, bad_build_tr);
    let mut checker_b = RuntimeChecker::new(
        &ctx,
        w,
        &bad_build_pipes.translated,
        VerifyMode::Default,
        COV_TARGET_K_DEFAULT,
    )
    .unwrap();
    cand_len.as_mut_slice::<u32>(1)[0] = 0;
    checker_b.reset_slot_rand_len(0);
    ctx.dispatch_threadgroups_sync(bad_build_pipes.expand_emit_pipe.as_ref(), 1, 256, |enc| unsafe {
        bind_buffer(enc, &cur_buf, 0, 0);
        bind_buffer(enc, &cand_fps, 0, 1);
        bind_buffer(enc, &cand_states, 0, 2);
        bind_buffer(enc, &cand_len, 0, 3);
        bind_buffer(enc, &tg_out, 0, 4);
        bind_buffer(enc, &table.buf, 0, 5);
        bind_bytes(enc, &params, 6);
        bind_buffer(enc, &checker_b.cov_need_buf, 0, 7);
        bind_buffer(enc, &checker_b.cov_claimed_buf, 0, 8);
        bind_buffer(enc, &checker_b.cov_sample_states_buf, 0, 9);
        bind_buffer(enc, &checker_b.cov_sample_len_buf, 0, 10);
        bind_buffer(enc, &checker_b.rand_recs_bufs[0], 0, 11);
        bind_buffer(enc, &checker_b.rand_states_bufs[0], 0, 12);
        bind_buffer(enc, &checker_b.rand_rec_len_bufs[0], 0, 13);
    })
    .unwrap();

    let err_b_rand = checker_b
        .verify_chunk_rand_samples(&model, &table, init_words, 0, 0)
        .expect_err("S4 random check MUST catch mistranslated successor");
    assert!(format!("{err_b_rand}").contains("S4 runtime check"));

    let err_b_cov = checker_b
        .drain_cov_samples(&ctx, &bad_build_pipes, &model, init_words, 0)
        .expect_err("S4 coverage-first check MUST catch mistranslated action");
    assert!(format!("{err_b_cov}").contains("S4 coverage-first check mismatch"));

    // Control C: S6 shadow negative control (pass empty GPU candidate list when unseen successors exist)
    let err_c = verify_shadow_chunk(&model, &table, init_words, 0, cur_len, &[], &[], 0, 0, 0, 4, 0)
        .expect_err("S6 shadow MUST catch missing GPU candidates");
    assert!(format!("{err_c}").contains("S6 shadow mismatch"));
}

#[test]
fn test_failing_level_snapshot_save_and_20x_replay() {
    let ctx = MetalContext::new().expect("Metal device required");
    let root = repo_root();
    let ewd_path = root.join("model/gen/ewd998_n3.rs");
    let model = load_model("ewd998_n3", Some(&ewd_path), false).unwrap();
    let w = model.w();

    // Advance 6 BFS levels on CPU so we have a real mid-search frontier (> 5,000 states) + populated visited table
    let table = SharedFpTable::new(&ctx, 131_072).unwrap();
    let mut cur = Vec::new();
    for ch in model.init_words().chunks_exact(w) {
        let fp = model.fingerprint_one(ch);
        if table.insert(fp) == 1 {
            cur.extend_from_slice(ch);
        }
    }
    let mut out_fps = vec![0u64; 4096];
    let mut out_sts = vec![0u64; 4096 * w];
    for _depth in 0..5 {
        let cur_n = cur.len() / w;
        let mut next = Vec::new();
        let mut pos = 0;
        while pos < cur_n {
            let st = model.expand_batch_flat(&cur[pos * w..], cur_n - pos, false, &mut out_fps, &mut out_sts);
            for j in 0..st.emitted {
                if table.insert(out_fps[j]) == 1 {
                    next.extend_from_slice(&out_sts[j * w..(j + 1) * w]);
                }
            }
            pos += st.states_consumed.max(1);
        }
        cur = next;
    }
    assert!(cur.len() / w > 1000, "expected > 1000 frontier states at depth 5");

    let tmp_dir = std::env::temp_dir().join(format!("ws-replay-test-{}", std::process::id()));
    let snap_path = save_level_snapshot(&tmp_dir, &model.name, 5, w, &table, &cur).unwrap();

    let rep = replay_level_snapshot(&ctx, &model, &snap_path, 20, 16, true)
        .expect("20x GPU replay must match CPU bit-for-bit on every iteration");
    assert_eq!(rep["cpu_parity"].as_bool(), Some(true));
    assert_eq!(rep["all_iters_identical"].as_bool(), Some(true));
    assert_eq!(rep["iters"].as_u64(), Some(20));

    let _ = fs::remove_dir_all(&tmp_dir);
}
