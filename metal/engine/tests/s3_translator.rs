//! S3 translator soundness, strict subset refusal, and GPU-vs-CPU differential tests.
//!
//! Covers:
//! 1. Rust-vs-C++ integer semantics on the real Metal GPU: signed wrapping overflow, shift
//!    widths (0, 31, 32, 33, 63, 64, 65) on signed & unsigned types, signed truncating `/` & `%`,
//!    `div_euclid` / `rem_euclid` across all 4 sign quadrants + `i64::MIN` edge cases, bitops.
//! 2. Strict translator subset refusal on 14 unsupported Rust constructs.
//! 3. Negative control: deliberate 1-instruction mistranslation causes `ensure_s3_verified` to
//!    fail and refuse execution.
//! 4. Real-model S3 verification across SYMMETRY, family-loops, residual constraints, and bitops.
//! 5. Translation of all 161 public corpus models through the strict subset.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use warpspec_metal::metal_rt::{MetalContext, ModelPipelines, bind_buffer, bind_bytes};
use warpspec_metal::model_abi::{load_model, sha256_hex};
use warpspec_metal::msl_trans::{TranslateOpts, translate_model_to_msl, translate_model_to_msl_opts};
use warpspec_metal::verify::ensure_s3_verified;

fn repo_root() -> PathBuf {
    // CARGO_MANIFEST_DIR is `<repo>/metal/engine`
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn minimal_valid_model(build_arm0: &str, extra_top: &str, enabled_body: &str) -> String {
    format!(
        r#"
pub const W: usize = 2;
pub const SLOTS: usize = 2;
pub const MASK_WORDS: usize = 1;
pub const CHECK_DEADLOCK: bool = false;
pub const INV_EVAL_ERROR: u32 = 1 << 30;
pub const INV_OVERFLOW: u32 = 1 << 29;
pub const BUILT: u32 = 0;
pub const CONSTRAINED: u32 = 1;
pub const DISABLED: u32 = 2;
pub const OVERFLOW: u32 = 3;
pub const INIT_GENERATED: u64 = 1;
pub const INIT: [State; 1] = [[0x1234_5678_9abc_def0, 0xfedc_ba98_7654_3210]];
pub const SLOT_NAMES: &[&str] = &["a0", "a1"];
pub const INVARIANT_NAMES: &[&str] = &["I0"];
pub const VAR_NAMES: &[&str] = &["x", "y"];

pub type State = [u64; W];
#[derive(Clone, Copy)]
pub struct Params;
pub trait Sink {{
    fn generated(&mut self);
    fn emit(&mut self, s: &State);
    fn overflow(&mut self);
}}

#[inline(always)]
pub unsafe fn load(p: *const u64) -> State {{
    unsafe {{ [*p.add(0), *p.add(1)] }}
}}

#[inline(always)]
pub unsafe fn store(p: *mut u64, s: &State) {{
    unsafe {{
        *p.add(0) = s[0];
        *p.add(1) = s[1];
    }}
}}

{extra_top}

#[inline(always)]
pub fn fmix(mut k: u64) -> u64 {{
    k ^= k >> 33;
    k = k.wrapping_mul(0xff51afd7ed558ccd);
    k ^= k >> 33;
    k = k.wrapping_mul(0xc4ceb9fe1a85ec53);
    k ^ (k >> 33)
}}

#[inline(always)]
pub fn fingerprint(s: &State) -> u64 {{
    let mut h = 0x9e3779b97f4a7c15u64;
    h ^= fmix(s[0]);
    h = h.wrapping_mul(0x9e3779b97f4a7c15u64) ^ fmix(s[1]);
    if h == 0 {{ 1 }} else {{ h }}
}}

#[inline(always)]
pub fn invariants_hold(s: &State, _p: &Params) -> u32 {{
    if (s[0] & 1) == 0 {{ 0 }} else {{ 1 }}
}}

#[inline(always)]
pub fn enabled(s: &State) -> [u64; MASK_WORDS] {{
    {enabled_body}
}}

#[inline(always)]
fn build(s: &State, t: &mut State, k: u32) -> u32 {{
    match k {{
        0 => {{
            {build_arm0}
            BUILT | (1u32 << 2)
        }}
        1 => {{
            t[0] = s[0] ^ 1u64;
            t[1] = s[1].wrapping_add(1u64);
            BUILT | (1u32 << 2)
        }}
        _ => DISABLED,
    }}
}}

pub fn successors<K: Sink>(s: &State, _p: &Params, sink: &mut K) -> u32 {{
    let m = enabled(s);
    let mut n = 0u32;
    let mut b = m[0];
    while b != 0 {{
        let k = b.trailing_zeros();
        b &= b - 1;
        let mut t = *s;
        let r = build(s, &mut t, k);
        let c = r & 3;
        if c != DISABLED {{
            let j = r >> 2;
            if j > 0 {{
                n += j;
                for _ in 0..j {{
                    sink.generated();
                    if c == BUILT {{
                        sink.emit(&t);
                    }} else if c == OVERFLOW {{
                        sink.overflow();
                    }}
                }}
            }}
        }}
    }}
    n
}}

pub mod live {{
    pub const ON: bool = false;
}}
"#
    )
}

#[test]
fn test_s3_strict_subset_refusal() {
    let default_en = "let mut m: [u64; MASK_WORDS] = [0; MASK_WORDS]; m[0] = 3u64; m";
    let ok_src = minimal_valid_model("t[0] = s[0].wrapping_add(s[1]);", "", default_en);
    assert!(
        translate_model_to_msl(&ok_src).is_ok(),
        "baseline valid subset model must translate: {:?}",
        translate_model_to_msl(&ok_src).err()
    );

    let bad_cases: &[(&str, &str, &str, &str)] = &[
        ("float f64", "let x: f64 = 1.0; t[0] = x as u64;", "", default_en),
        ("u128 type", "let x: u128 = s[0] as u128; t[0] = x as u64;", "", default_en),
        ("for loop", "for i in 0..4u64 { t[0] ^= i; }", "", default_en),
        ("closure", "let f = |x: u64| x + 1u64; t[0] = f(s[0]);", "", default_en),
        ("unsafe block", "unsafe { t[0] = s[0]; }", "", default_en),
        ("top-level static", "t[0] = s[0];", "static BAD_STATIC: u64 = 7;", default_en),
        ("unknown top-level const", "t[0] = s[0];", "const SECRET: u64 = 9;", default_en),
        ("unknown top-level fn", "t[0] = s[0];", "fn sneaky(x: u64) -> u64 { x }", default_en),
        ("unknown fn call", "t[0] = std::cmp::min(s[0], s[1]);", "", default_en),
        ("unknown method call", "t[0] = s[0].rotate_left(3);", "", default_en),
        ("unknown macro", "println!(\"boom\");", "", default_en),
        ("non-zero array repeat", "let a = [1u64; 4]; t[0] = a[0];", "", default_en),
        (
            "match outside build",
            "t[0] = s[0];",
            "",
            "let mut m: [u64; MASK_WORDS] = [0; MASK_WORDS]; m[0] = match s[0] { 0 => 1u64, _ => 3u64 }; m",
        ),
        ("async fn", "t[0] = s[0];", "async fn bad() -> u64 { 0 }", default_en),
    ];

    for (label, arm0, top, en) in bad_cases {
        let src = minimal_valid_model(arm0, top, en);
        let res = translate_model_to_msl(&src);
        assert!(
            res.is_err(),
            "strict translator MUST refuse unsupported construct: {label}"
        );
    }
}

#[test]
fn test_s3_gpu_rust_cpp_integer_edge_cases() {
    // 1. Direct GPU execution of UB-free MSL helpers across all edge cases (signed overflow,
    // shift widths 0/1/31/32/33/63/64/65, negative shifts, signed / % div_euclid rem_euclid,
    // including i64::MIN / -1 and b == i64::MIN).
    let ctx = MetalContext::new().expect("Metal device required");
    let default_en = "let mut m: [u64; MASK_WORDS] = [0; MASK_WORDS]; m[0] = 3u64; m";
    let baseline = minimal_valid_model("t[0] = s[0];", "", default_en);
    let translated = translate_model_to_msl(&baseline).expect("translate baseline");
    // Extract the header containing all `ws_*` helpers (everything before `kernel void metal_fp_kernel`)
    let header_end = translated
        .find("kernel void metal_fp_kernel")
        .expect("metal_fp_kernel marker");
    let helper_header = &translated[..header_end];

    let test_msl = format!(
        r#"{helper_header}
struct EdgeIn {{
    int64_t a;
    int64_t b;
    uint32_t sh;
    uint32_t _pad;
}};
struct EdgeOut {{
    int64_t add64;
    int64_t sub64;
    int64_t mul64;
    int64_t neg64;
    int64_t shl64;
    int64_t shr64;
    uint64_t ushl64;
    uint64_t ushr64;
    int64_t div64;
    int64_t rem64;
    int64_t dive64;
    int64_t reme64;
    int32_t add32;
    int32_t sub32;
    int32_t mul32;
    int32_t neg32;
    int32_t shl32;
    int32_t shr32;
    uint32_t ushl32;
    uint32_t ushr32;
    int64_t abs64;
    uint32_t ctz_zero;
    uint32_t clz_zero;
    uint32_t popcnt;
}};
kernel void edge_test_kernel(
    device const EdgeIn* ins [[buffer(0)]],
    device EdgeOut* outs [[buffer(1)]],
    constant uint32_t& count [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {{
    if (tid >= count) return;
    EdgeIn e = ins[tid];
    EdgeOut o;
    o.add64 = ws_add_i64(e.a, e.b);
    o.sub64 = ws_sub_i64(e.a, e.b);
    o.mul64 = ws_mul_i64(e.a, e.b);
    o.neg64 = ws_neg_i64(e.a);
    o.shl64 = ws_shl_i64(e.a, e.sh);
    o.shr64 = ws_shr_i64(e.a, e.sh);
    o.ushl64 = ws_shl_u64(uint64_t(e.a), e.sh);
    o.ushr64 = ws_shr_u64(uint64_t(e.a), e.sh);
    o.div64 = ws_div_i64(e.a, e.b);
    o.rem64 = ws_rem_i64(e.a, e.b);
    o.dive64 = ws_div_euclid_i64(e.a, e.b);
    o.reme64 = ws_rem_euclid_i64(e.a, e.b);
    int32_t a32 = int32_t(e.a);
    int32_t b32 = int32_t(e.b);
    o.add32 = ws_add_i32(a32, b32);
    o.sub32 = ws_sub_i32(a32, b32);
    o.mul32 = ws_mul_i32(a32, b32);
    o.neg32 = ws_neg_i32(a32);
    o.shl32 = ws_shl_i32(a32, e.sh);
    o.shr32 = ws_shr_i32(a32, e.sh);
    o.ushl32 = ws_shl_u32(uint32_t(a32), e.sh);
    o.ushr32 = ws_shr_u32(uint32_t(a32), e.sh);
    o.abs64 = ws_abs_i64(e.a);
    o.ctz_zero = uint32_t(ctz(uint64_t(0ULL)));
    o.clz_zero = uint32_t(clz(uint64_t(0ULL)));
    o.popcnt = uint32_t(popcount(uint64_t(e.a)));
    outs[tid] = o;
}}
"#
    );

    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    struct EdgeIn {
        a: i64,
        b: i64,
        sh: u32,
        _pad: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    struct EdgeOut {
        add64: i64,
        sub64: i64,
        mul64: i64,
        neg64: i64,
        shl64: i64,
        shr64: i64,
        ushl64: u64,
        ushr64: u64,
        div64: i64,
        rem64: i64,
        dive64: i64,
        reme64: i64,
        add32: i32,
        sub32: i32,
        mul32: i32,
        neg32: i32,
        shl32: i32,
        shr32: i32,
        ushl32: u32,
        ushr32: u32,
        abs64: i64,
        ctz_zero: u32,
        clz_zero: u32,
        popcnt: u32,
    }

    let vals: &[i64] = &[
        0,
        1,
        -1,
        7,
        -7,
        3,
        -3,
        i32::MAX as i64,
        i32::MIN as i64,
        i64::MAX,
        i64::MIN,
        i64::MIN + 1,
        -0x1234_5678_9abc_def0,
        0x7fff_ffff_0000_0001,
    ];
    let shifts: &[u32] = &[0, 1, 7, 15, 31, 32, 33, 63, 64, 65, 127];

    let mut cases = Vec::new();
    for &a in vals {
        for &b in vals {
            let sh = shifts[cases.len() % shifts.len()];
            cases.push(EdgeIn { a, b, sh, _pad: 0 });
        }
    }
    // Also sweep every shift on negative & extreme values
    for &a in &[i64::MIN, -1, -7, i64::MAX, i32::MIN as i64] {
        for &sh in shifts {
            cases.push(EdgeIn { a, b: 3, sh, _pad: 0 });
        }
    }

    let lib = ctx
        .compile_library_source(&test_msl)
        .expect("compile edge_test_kernel");
    let pipe = ctx
        .build_pipeline(lib.as_ref(), "edge_test_kernel", None)
        .expect("pipeline");

    let mut in_buf = ctx.alloc_shared(cases.len() * size_of::<EdgeIn>()).unwrap();
    in_buf
        .as_mut_slice::<EdgeIn>(cases.len())
        .copy_from_slice(&cases);
    let out_buf = ctx
        .alloc_shared(cases.len() * size_of::<EdgeOut>())
        .unwrap();
    let count = cases.len() as u32;
    ctx.dispatch_1d_sync(pipe.as_ref(), cases.len(), 64, |enc| unsafe {
        bind_buffer(enc, &in_buf, 0, 0);
        bind_buffer(enc, &out_buf, 0, 1);
        bind_bytes(enc, &count, 2);
    })
    .expect("dispatch edge_test_kernel");

    let outs = out_buf.as_slice::<EdgeOut>(cases.len());
    for (i, (inp, out)) in cases.iter().zip(outs.iter()).enumerate() {
        let a = inp.a;
        let b = inp.b;
        let sh = inp.sh;
        assert_eq!(out.add64, a.wrapping_add(b), "case {i} add64 ({a}, {b})");
        assert_eq!(out.sub64, a.wrapping_sub(b), "case {i} sub64 ({a}, {b})");
        assert_eq!(out.mul64, a.wrapping_mul(b), "case {i} mul64 ({a}, {b})");
        assert_eq!(out.neg64, a.wrapping_neg(), "case {i} neg64 ({a})");
        assert_eq!(out.shl64, a.wrapping_shl(sh), "case {i} shl64 ({a}, {sh})");
        assert_eq!(out.shr64, a.wrapping_shr(sh), "case {i} shr64 ({a}, {sh})");
        assert_eq!(
            out.ushl64,
            (a as u64).wrapping_shl(sh),
            "case {i} ushl64 ({a}, {sh})"
        );
        assert_eq!(
            out.ushr64,
            (a as u64).wrapping_shr(sh),
            "case {i} ushr64 ({a}, {sh})"
        );

        let exp_div = if b == 0 { 0 } else { a.wrapping_div(b) };
        let exp_rem = if b == 0 { 0 } else { a.wrapping_rem(b) };
        let exp_dive = if b == 0 { 0 } else { a.wrapping_div_euclid(b) };
        let exp_reme = if b == 0 { 0 } else { a.wrapping_rem_euclid(b) };
        assert_eq!(out.div64, exp_div, "case {i} div64 ({a}, {b})");
        assert_eq!(out.rem64, exp_rem, "case {i} rem64 ({a}, {b})");
        assert_eq!(out.dive64, exp_dive, "case {i} div_euclid ({a}, {b})");
        assert_eq!(out.reme64, exp_reme, "case {i} rem_euclid ({a}, {b})");

        let a32 = a as i32;
        let b32 = b as i32;
        assert_eq!(out.add32, a32.wrapping_add(b32), "case {i} add32");
        assert_eq!(out.sub32, a32.wrapping_sub(b32), "case {i} sub32");
        assert_eq!(out.mul32, a32.wrapping_mul(b32), "case {i} mul32");
        assert_eq!(out.neg32, a32.wrapping_neg(), "case {i} neg32");
        assert_eq!(out.shl32, a32.wrapping_shl(sh), "case {i} shl32");
        assert_eq!(out.shr32, a32.wrapping_shr(sh), "case {i} shr32");
        assert_eq!(out.ushl32, (a32 as u32).wrapping_shl(sh), "case {i} ushl32");
        assert_eq!(out.ushr32, (a32 as u32).wrapping_shr(sh), "case {i} ushr32");
        assert_eq!(out.abs64, a.wrapping_abs(), "case {i} abs64");
        assert_eq!(out.ctz_zero, 64, "ctz(0u64) == 64");
        assert_eq!(out.clz_zero, 64, "clz(0u64) == 64");
        assert_eq!(out.popcnt, (a as u64).count_ones(), "popcount");
    }

    // 2. End-to-end Rust-to-MSL model translation + S3 differential verification on an integer-heavy
    // synthetic model exercising signed overflow, shifts, div_euclid, rem_euclid, and compound ops.
    let edge_model_src = minimal_valid_model(
        r#"
            let a: i64 = s[0] as i64;
            let raw_b: i64 = s[1] as i64;
            let b: i64 = if raw_b == 0 || (a == i64::MIN && raw_b == -1) { 3i64 } else { raw_b };
            let sh: u32 = (s[0] & 0x7f) as u32;
            let mut x: i64 = a + b;
            x -= a * 3i64;
            x = -x;
            let q: i64 = a.div_euclid(b);
            let r: i64 = a.rem_euclid(b);
            let s1: i64 = a >> sh;
            let s2: i64 = a << sh;
            t[0] = (x as u64) ^ (q as u64) ^ (s1 as u64);
            t[1] = (r as u64) ^ (s2 as u64) ^ (s[0] >> sh) ^ (s[1] << sh);
        "#,
        "",
        default_en,
    );
    let tmp_dir = std::env::temp_dir().join(format!("ws-s3-edge-{}", std::process::id()));
    let _ = fs::create_dir_all(&tmp_dir);
    let tmp_rs = tmp_dir.join("s3_edge_int.rs");
    fs::write(&tmp_rs, &edge_model_src).unwrap();

    let model = load_model("s3_edge_int", Some(&tmp_rs), false).expect("compile edge model dylib");
    let (pipes, _) = ctx
        .compile_model_pipelines(&model.source_text, &model.source_hash)
        .expect("compile edge model MSL");
    let rep = ensure_s3_verified(&ctx, &model, &pipes, true).expect("S3 edge model must pass");
    assert!(rep.passed);
    assert!(rep.checked_states >= 64);

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_s3_refuses_mistranslation() {
    let ctx = MetalContext::new().expect("Metal device required");
    let root = repo_root();
    let ewd_path = root.join("model/gen/ewd998_n3.rs");
    let model = load_model("ewd998_n3", Some(&ewd_path), false).expect("load ewd998_n3");

    let mut translated = translate_model_to_msl_opts(
        &model.source_text,
        TranslateOpts {
            include_bench: false,
            include_verify: true,
        },
    )
    .expect("translate ewd998_n3");

    // Inject a 1-instruction mistranslation inside `build()` (corrupt BUILT return in one arm)
    let needle = "case 0u: {";
    assert!(
        translated.msl.contains(needle),
        "expected case 0u in build()"
    );
    translated.msl = translated
        .msl
        .replacen(needle, "case 0u: { t.w[0] ^= 1ULL;", 1);

    let bad_msl_hash = sha256_hex(&[translated.msl.as_bytes()]);
    let lib = ctx
        .compile_library_source(&translated.msl)
        .expect("corrupted MSL still compiles");
    let bad_pipes = ModelPipelines {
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
        msl_hash: bad_msl_hash,
        translated,
    };

    let err = ensure_s3_verified(&ctx, &model, &bad_pipes, true)
        .expect_err("S3 MUST refuse to run when MSL is mistranslated");
    let msg = format!("{err}");
    assert!(
        msg.contains("S3 build check failed"),
        "expected S3 failure diagnostic, got: {msg}"
    );
}

#[test]
fn test_s3_diverse_real_models() {
    let ctx = MetalContext::new().expect("Metal device required");
    let root = repo_root();
    let models = [
        ("ewd998_n3", "model/gen/ewd998_n3.rs"),
        ("kvs_medium", "model/gen/kvs_medium.rs"),
        (
            "s_specs_regress_familyloops",
            "metal/refs/models/s_specs_regress_familyloops.rs",
        ),
        (
            "s_specs_regress_javabits",
            "metal/refs/models/s_specs_regress_javabits.rs",
        ),
        (
            "s_specs_regress_dyadicmsgs",
            "metal/refs/models/s_specs_regress_dyadicmsgs.rs",
        ),
        (
            "s_specs_regress_constraintboundhidesfield",
            "metal/refs/models/s_specs_regress_constraintboundhidesfield.rs",
        ),
    ];

    for (name, rel) in models {
        let p = root.join(rel);
        let model = load_model(name, Some(&p), false)
            .unwrap_or_else(|e| panic!("load {name}: {e}"));
        let (pipes, _) = ctx
            .compile_model_pipelines(&model.source_text, &model.source_hash)
            .unwrap_or_else(|e| panic!("compile MSL {name}: {e}"));
        let rep = ensure_s3_verified(&ctx, &model, &pipes, true)
            .unwrap_or_else(|e| panic!("S3 failed on {name}: {e}"));
        assert!(rep.passed, "S3 must pass on {name}");
        assert!(rep.checked_states > 0, "S3 checked 0 states on {name}");
    }
}

#[test]
fn test_s3_all_161_corpus_models_translate() {
    let root = repo_root();
    let tsv = fs::read_to_string(root.join("metal/refs/corpus.tsv")).expect("read corpus.tsv");
    let models_dir = root.join("metal/refs/models");
    let mut count = 0usize;
    let mut total_bytes = 0usize;
    let t0 = Instant::now();
    for line in tsv.lines().skip(1) {
        let Some(name) = line.split('\t').next() else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        let path = models_dir.join(format!("{name}.rs"));
        let src = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("missing corpus model {}: {e}", path.display()));
        total_bytes += src.len();
        let tr = translate_model_to_msl_opts(&src, TranslateOpts::default())
            .unwrap_or_else(|e| panic!("strict subset translator rejected corpus model {name}: {e}"));
        assert!(!tr.msl.is_empty());
        count += 1;
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(count, 161, "expected all 161 public corpus models");
    eprintln!(
        "S3 strict subset translated all {count} corpus models ({:.2} MB Rust) in {:.1} ms ({:.2} ms/model)",
        total_bytes as f64 / 1e6,
        elapsed_ms,
        elapsed_ms / count as f64
    );
}
