//! Language-neutral model ABI (`WarpspecModelV1`) and content-addressed per-model `.dylib` cache.
//!
//! Each generated Rust state machine (`model/gen/<M>.rs`, `metal/refs/models/<M>.rs`, or any
//! external `--model-file` from TLA+, Veil/Lean, etc.) is compiled ONCE into a native dynamic
//! library keyed solely on the SHA-256 of its generated Rust source, the frozen
//! `metal/accept/digest.rs` helper, and `ABI_VERSION`.
//!
//! Rebuilding the Metal engine crate never invalidates any cached model `.dylib`, eliminating
//! the ~81% build-time overhead observed in Phase 0.

use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::Instant;

use color_eyre::eyre::{Context, Result, bail};
use libloading::Library;
use sha2::{Digest, Sha256};

pub const ABI_VERSION: u32 = 1;
const WRAPPER_TAG: &str = "warpspec-model-abi-v1.1";

#[repr(C)]
#[derive(Clone, Copy)]
pub struct StrSlice {
    pub ptr: *const u8,
    pub len: usize,
}

impl StrSlice {
    pub unsafe fn as_str<'a>(self) -> &'a str {
        let bytes = unsafe { std::slice::from_raw_parts(self.ptr, self.len) };
        unsafe { std::str::from_utf8_unchecked(bytes) }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ExpandBatchStats {
    pub states_consumed: usize,
    pub emitted: usize,
    pub gen_all: u64,
    pub gen_in: u64,
    pub overflow: u8,
    pub deadlock: u8,
}

#[repr(C)]
pub struct TraceVisitorVtable {
    pub int: extern "C" fn(ctx: *mut c_void, v: i64),
    pub boolean: extern "C" fn(ctx: *mut c_void, v: bool),
    pub string: extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize),
    pub model_value: extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize),
    /// kind: 0 = Set, 1 = Seq, 2 = Rec, 3 = Fun
    pub open: extern "C" fn(ctx: *mut c_void, kind: u32),
    pub field: extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize),
    pub close: extern "C" fn(ctx: *mut c_void),
}

#[repr(C)]
pub struct WarpspecModelV1 {
    pub abi_version: u32,
    pub w: usize,
    pub slots: usize,
    pub mask_words: usize,
    pub check_deadlock: bool,
    pub live_on: bool,
    pub init_generated: u64,
    pub init_len: usize,
    pub init_ptr: *const u64,
    pub inv_eval_error: u32,
    pub inv_overflow: u32,
    pub inv_names_len: usize,
    pub inv_names_ptr: *const StrSlice,
    pub var_names_len: usize,
    pub var_names_ptr: *const StrSlice,
    pub slot_names_len: usize,
    pub slot_names_ptr: *const StrSlice,

    /// Computes `fingerprint` for `count` packed states (`count * w` words).
    pub fingerprint_batch: extern "C" fn(states: *const u64, count: usize, out_fps: *mut u64),

    /// Computes `invariants_hold` for `count` packed states.
    pub invariants_batch: extern "C" fn(states: *const u64, count: usize, out_codes: *mut u32),

    /// Computes lowest nonzero `invariants_hold` failure code across `count` packed states (0 if all hold).
    pub invariants_first_failure: extern "C" fn(states: *const u64, count: usize) -> u32,

    /// Expands a batch of packed states on CPU, writing `(fp, state[0..w])` into caller buffers.
    /// Stops early if `out_cap` cannot hold another state's worst-case single-step emission or reaches
    /// `out_cap` (resumable from `stats.states_consumed`, unless one single state exceeds `out_cap` in
    /// which case `expand_batch_cb` handles unbounded family loops).
    pub expand_batch_cb: extern "C" fn(
        states: *const u64,
        count: usize,
        inline: bool,
        cb_ctx: *mut c_void,
        emit_cb: extern "C" fn(ctx: *mut c_void, fp: u64, state_words: *const u64),
        stats: *mut ExpandBatchStats,
    ),

    /// Expands `count` states into flat `(out_fps, out_states)` buffers with ZERO per-successor callback
    /// overhead; stops before exceeding `out_cap` unless `states_consumed == 0` (returns `overflow=2`
    /// if a single state overflows `out_cap`, signalling caller to grow buffer or use `expand_batch_cb`).
    pub expand_batch_flat: extern "C" fn(
        states: *const u64,
        count: usize,
        inline: bool,
        out_fps: *mut u64,
        out_states: *mut u64,
        out_cap: usize,
        stats: *mut ExpandBatchStats,
    ),

    /// Computes `[depth, count, sum, xor]` over a flat word buffer on the host via `metal/accept/digest.rs`.
    pub digest_words:
        extern "C" fn(depth: u64, words: *const u64, len_words: usize, threads: usize, out: *mut [u64; 4]),

    /// Trace hooks (for byte-for-byte counterexample parity with `host/src/trace.rs`).
    pub traced_successors: extern "C" fn(
        state: *const u64,
        ctx: *mut c_void,
        cb: extern "C" fn(ctx: *mut c_void, slot: u32, succ: *const u64),
    ),
    pub visit_var: extern "C" fn(
        state: *const u64,
        var_idx: usize,
        ctx: *mut c_void,
        vtable: *const TraceVisitorVtable,
    ),
    pub fmt_var: extern "C" fn(
        state: *const u64,
        var_idx: usize,
        ctx: *mut c_void,
        write_cb: extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize) -> bool,
    ) -> bool,
    pub fmt_state: extern "C" fn(
        state: *const u64,
        ctx: *mut c_void,
        write_cb: extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize) -> bool,
    ) -> bool,
}

unsafe impl Sync for WarpspecModelV1 {}
unsafe impl Send for WarpspecModelV1 {}

pub struct LoadedModel {
    pub name: String,
    pub source_path: PathBuf,
    pub source_hash: String,
    pub source_text: String,
    pub dylib_build_s: f64,
    _lib: Library,
    vtable: *const WarpspecModelV1,
}

unsafe impl Send for LoadedModel {}
unsafe impl Sync for LoadedModel {}

impl LoadedModel {
    #[inline]
    pub fn abi(&self) -> &WarpspecModelV1 {
        unsafe { &*self.vtable }
    }

    #[inline]
    pub fn w(&self) -> usize {
        self.abi().w
    }

    #[inline]
    pub fn init_words(&self) -> &[u64] {
        let a = self.abi();
        if a.init_len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(a.init_ptr, a.init_len * a.w) }
        }
    }

    pub fn inv_names(&self) -> Vec<&str> {
        let a = self.abi();
        if a.inv_names_len == 0 {
            return Vec::new();
        }
        let slices = unsafe { std::slice::from_raw_parts(a.inv_names_ptr, a.inv_names_len) };
        slices.iter().map(|s| unsafe { s.as_str() }).collect()
    }

    pub fn var_names(&self) -> Vec<&str> {
        let a = self.abi();
        if a.var_names_len == 0 {
            return Vec::new();
        }
        let slices = unsafe { std::slice::from_raw_parts(a.var_names_ptr, a.var_names_len) };
        slices.iter().map(|s| unsafe { s.as_str() }).collect()
    }

    pub fn slot_names(&self) -> Vec<&str> {
        let a = self.abi();
        if a.slot_names_len == 0 {
            return Vec::new();
        }
        let slices = unsafe { std::slice::from_raw_parts(a.slot_names_ptr, a.slot_names_len) };
        slices.iter().map(|s| unsafe { s.as_str() }).collect()
    }

    #[inline]
    pub fn fingerprint_one(&self, state: &[u64]) -> u64 {
        let mut fp = 0u64;
        (self.abi().fingerprint_batch)(state.as_ptr(), 1, &mut fp);
        fp
    }

    #[inline]
    pub fn fingerprint_batch(&self, states: &[u64], out_fps: &mut [u64]) {
        let count = out_fps.len();
        debug_assert_eq!(states.len(), count * self.w());
        (self.abi().fingerprint_batch)(states.as_ptr(), count, out_fps.as_mut_ptr());
    }

    #[inline]
    pub fn invariants_one(&self, state: &[u64]) -> u32 {
        let mut code = 0u32;
        (self.abi().invariants_batch)(state.as_ptr(), 1, &mut code);
        code
    }

    #[inline]
    pub fn invariants_first_failure(&self, states: &[u64], count: usize) -> u32 {
        debug_assert!(states.len() >= count * self.w());
        (self.abi().invariants_first_failure)(states.as_ptr(), count)
    }

    #[inline]
    pub fn digest_words(&self, depth: u64, words: &[u64], threads: usize) -> [u64; 4] {
        let mut out = [0u64; 4];
        (self.abi().digest_words)(depth, words.as_ptr(), words.len(), threads, &mut out);
        out
    }

    #[inline]
    pub fn expand_batch_flat(
        &self,
        states: &[u64],
        count: usize,
        inline: bool,
        out_fps: &mut [u64],
        out_states: &mut [u64],
    ) -> ExpandBatchStats {
        let cap = out_fps.len().min(out_states.len() / self.w());
        let mut stats = ExpandBatchStats::default();
        (self.abi().expand_batch_flat)(
            states.as_ptr(),
            count,
            inline,
            out_fps.as_mut_ptr(),
            out_states.as_mut_ptr(),
            cap,
            &mut stats,
        );
        stats
    }
}

/// Locate the repository root (the directory containing `metal/accept/digest.rs`).
pub fn repo_root() -> Result<PathBuf> {
    if let Ok(env_root) = std::env::var("WARPSPEC_ROOT") {
        let p = PathBuf::from(env_root);
        if p.join("metal/accept/digest.rs").is_file() {
            return Ok(p);
        }
    }
    // Check cwd and its ancestors
    if let Ok(mut cur) = std::env::current_dir() {
        loop {
            if cur.join("metal/accept/digest.rs").is_file() {
                return Ok(cur);
            }
            if !cur.pop() {
                break;
            }
        }
    }
    // Check executable path ancestors (e.g., _scratch/target-metal/release/warpspec-metal)
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(Path::to_path_buf);
        while let Some(mut dir) = cur {
            if dir.join("metal/accept/digest.rs").is_file() {
                return Ok(dir);
            }
            cur = if dir.pop() { Some(dir) } else { None };
        }
    }
    bail!("cannot find repository root containing metal/accept/digest.rs (set WARPSPEC_ROOT)")
}

/// Cache directory inside the fork's gitignored `_scratch/metal-cache`.
pub fn cache_dir() -> Result<PathBuf> {
    if let Ok(env_dir) = std::env::var("WARPSPEC_METAL_CACHE") {
        return Ok(PathBuf::from(env_dir));
    }
    Ok(repo_root()?.join("_scratch/metal-cache"))
}

/// Resolve a model name (or explicit file path) to its generated `.rs` source file.
pub fn resolve_model_source(model: &str, model_file: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = model_file {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        bail!("model file does not exist: {}", p.display());
    }
    let root = repo_root()?;
    let gen_path = root.join("model/gen").join(format!("{model}.rs"));
    if gen_path.is_file() {
        return Ok(gen_path);
    }
    let ref_path = root.join("metal/refs/models").join(format!("{model}.rs"));
    if ref_path.is_file() {
        return Ok(ref_path);
    }
    bail!(
        "unknown generated model {model:?} (checked {} and {})",
        gen_path.display(),
        ref_path.display()
    )
}

fn find_rustc() -> Result<(PathBuf, String)> {
    static RUSTC_INFO: OnceLock<(PathBuf, String)> = OnceLock::new();
    if let Some(info) = RUSTC_INFO.get() {
        return Ok(info.clone());
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("WARPSPEC_RUSTC") {
        candidates.push(PathBuf::from(v));
    }
    // Prefer rustc in PATH, then ~/.cargo/bin/rustc
    candidates.push(PathBuf::from("rustc"));
    if let Ok(home) = std::env::var("HOME") {
        candidates.push(PathBuf::from(home).join(".cargo/bin/rustc"));
    }

    for cand in candidates {
        if let Ok(out) = Command::new(&cand).arg("-vV").output()
            && out.status.success()
        {
            let ver = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let _ = RUSTC_INFO.set((cand.clone(), ver.clone()));
            return Ok((cand, ver));
        }
    }
    bail!("could not locate rustc binary (checked PATH and ~/.cargo/bin/rustc)")
}

pub fn sha256_hex(parts: &[&[u8]]) -> String {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p);
    }
    let digest = h.finalize();
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Ensure the per-model `.dylib` is built and cached; returns `(dylib_path, source_hash, source_text, build_s)`.
pub fn ensure_model_dylib(model: &str, model_file: Option<&Path>) -> Result<(PathBuf, String, String, f64)> {
    let source_path = resolve_model_source(model, model_file)?;
    let source_text = fs::read_to_string(&source_path)
        .wrap_err_with(|| format!("reading model source {}", source_path.display()))?;
    let root = repo_root()?;
    let digest_rs_path = root.join("metal/accept/digest.rs");
    let digest_rs_bytes = fs::read(&digest_rs_path)
        .wrap_err_with(|| format!("reading {}", digest_rs_path.display()))?;
    let (rustc_bin, rustc_ver) = find_rustc()?;

    let source_hash = sha256_hex(&[source_text.as_bytes()]);
    let cache_key = sha256_hex(&[
        WRAPPER_TAG.as_bytes(),
        b"\0",
        rustc_ver.as_bytes(),
        b"\0",
        source_text.as_bytes(),
        b"\0",
        &digest_rs_bytes,
    ]);

    let dir = cache_dir()?.join("models").join(&cache_key[..32]);
    let dylib_path = dir.join("libmodel.dylib");
    if dylib_path.is_file() {
        return Ok((dylib_path, source_hash, source_text, 0.0));
    }

    let t0 = Instant::now();
    fs::create_dir_all(&dir).wrap_err_with(|| format!("creating {}", dir.display()))?;

    let pid = std::process::id();
    let wrapper_src = generate_wrapper_source(&source_path, &digest_rs_path);
    let wrapper_path = dir.join(format!("wrapper.{pid}.rs"));
    let tmp_dylib = dir.join(format!("libmodel.{pid}.dylib"));
    fs::write(&wrapper_path, wrapper_src)
        .wrap_err_with(|| format!("writing {}", wrapper_path.display()))?;

    let mut cmd = Command::new(&rustc_bin);
    cmd.arg("--edition=2024")
        .arg("--crate-type=cdylib")
        .arg("--crate-name=ws_model")
        .arg("-C")
        .arg("opt-level=3")
        .arg("-C")
        .arg("debuginfo=0")
        .arg("-C")
        .arg("codegen-units=1")
        .arg("-A")
        .arg("warnings")
        .arg(&wrapper_path)
        .arg("-o")
        .arg(&tmp_dylib)
        .env("RUST_MIN_STACK", "268435456");

    let out = cmd
        .output()
        .wrap_err_with(|| format!("spawning rustc for model {model}"))?;
    let _ = fs::remove_file(&wrapper_path);

    if !out.status.success() {
        let _ = fs::remove_file(&tmp_dylib);
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!(
            "rustc failed compiling model {model} ({}):\n{}",
            source_path.display(),
            stderr.chars().take(2000).collect::<String>()
        );
    }

    // Atomic publish into cache
    if let Err(e) = fs::rename(&tmp_dylib, &dylib_path) {
        let _ = fs::remove_file(&tmp_dylib);
        if !dylib_path.is_file() {
            return Err(e).wrap_err_with(|| format!("publishing {}", dylib_path.display()));
        }
    }

    let build_s = t0.elapsed().as_secs_f64();
    Ok((dylib_path, source_hash, source_text, build_s))
}

pub fn load_model(model: &str, model_file: Option<&Path>) -> Result<LoadedModel> {
    let source_path = resolve_model_source(model, model_file)?;
    let (dylib_path, source_hash, source_text, dylib_build_s) =
        ensure_model_dylib(model, model_file)?;

    let lib = unsafe { Library::new(&dylib_path) }
        .wrap_err_with(|| format!("loading model dylib {}", dylib_path.display()))?;
    let get_vtable: libloading::Symbol<extern "C" fn() -> *const WarpspecModelV1> =
        unsafe { lib.get(b"warpspec_model_v1\0") }
            .wrap_err_with(|| format!("symbol warpspec_model_v1 missing in {}", dylib_path.display()))?;
    let vtable = get_vtable();
    if vtable.is_null() {
        bail!("warpspec_model_v1 returned null for {model}");
    }
    let abi_ver = unsafe { (*vtable).abi_version };
    if abi_ver != ABI_VERSION {
        bail!("model dylib ABI mismatch: got {abi_ver}, expected {ABI_VERSION}");
    }

    Ok(LoadedModel {
        name: model.to_string(),
        source_path,
        source_hash,
        source_text,
        dylib_build_s,
        _lib: lib,
        vtable,
    })
}

/// Build multiple models' `.dylib`s in parallel across CPU workers.
pub fn prebuild_models_parallel(models: &[String], workers: usize) -> Result<Vec<(String, PathBuf, String, String)>> {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let uniq: Vec<String> = {
        let mut seen = std::collections::HashSet::new();
        models.iter().filter(|m| seen.insert((*m).clone())).cloned().collect()
    };
    if uniq.is_empty() {
        return Ok(Vec::new());
    }

    let idx = AtomicUsize::new(0);
    let results: Mutex<Vec<Result<(usize, String, PathBuf, String, String)>>> = Mutex::new(Vec::new());
    let n_workers = workers.clamp(1, uniq.len());

    std::thread::scope(|sc| {
        for _ in 0..n_workers {
            sc.spawn(|| {
                loop {
                    let i = idx.fetch_add(1, Ordering::Relaxed);
                    if i >= uniq.len() {
                        break;
                    }
                    let m = &uniq[i];
                    let r = ensure_model_dylib(m, None)
                        .map(|(p, h, src, _)| (i, m.clone(), p, h, src));
                    results.lock().unwrap().push(r);
                }
            });
        }
    });

    let mut ok_list = Vec::with_capacity(uniq.len());
    for r in results.into_inner().unwrap() {
        ok_list.push(r?);
    }
    ok_list.sort_by_key(|x| x.0);
    Ok(ok_list
        .into_iter()
        .map(|(_, m, p, h, src)| (m, p, h, src))
        .collect())
}

/// Generates the standalone Rust wrapper compiled into `libmodel.dylib`.
/// Has zero external crate dependencies (`std` only + generated model + frozen `metal/accept/digest.rs`).
fn generate_wrapper_source(model_path: &Path, digest_path: &Path) -> String {
    let model_str = model_path.to_str().expect("utf-8 model path");
    let digest_str = digest_path.to_str().expect("utf-8 digest path");
    format!(
        r##"#![allow(dead_code, unused_variables, clippy::all)]

use std::ffi::c_void;
use std::fmt::Write as _;

#[path = {model_str:?}]
mod model;

#[path = {digest_str:?}]
mod accept_digest;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct StrSlice {{
    pub ptr: *const u8,
    pub len: usize,
}}

unsafe impl Sync for StrSlice {{}}

impl StrSlice {{
    const fn from_str(s: &'static str) -> Self {{
        Self {{ ptr: s.as_ptr(), len: s.len() }}
    }}
}}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ExpandBatchStats {{
    pub states_consumed: usize,
    pub emitted: usize,
    pub gen_all: u64,
    pub gen_in: u64,
    pub overflow: u8,
    pub deadlock: u8,
}}

#[repr(C)]
pub struct TraceVisitorVtable {{
    pub int: extern "C" fn(ctx: *mut c_void, v: i64),
    pub boolean: extern "C" fn(ctx: *mut c_void, v: bool),
    pub string: extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize),
    pub model_value: extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize),
    pub open: extern "C" fn(ctx: *mut c_void, kind: u32),
    pub field: extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize),
    pub close: extern "C" fn(ctx: *mut c_void),
}}

#[repr(C)]
pub struct WarpspecModelV1 {{
    pub abi_version: u32,
    pub w: usize,
    pub slots: usize,
    pub mask_words: usize,
    pub check_deadlock: bool,
    pub live_on: bool,
    pub init_generated: u64,
    pub init_len: usize,
    pub init_ptr: *const u64,
    pub inv_eval_error: u32,
    pub inv_overflow: u32,
    pub inv_names_len: usize,
    pub inv_names_ptr: *const StrSlice,
    pub var_names_len: usize,
    pub var_names_ptr: *const StrSlice,
    pub slot_names_len: usize,
    pub slot_names_ptr: *const StrSlice,
    pub fingerprint_batch: extern "C" fn(states: *const u64, count: usize, out_fps: *mut u64),
    pub invariants_batch: extern "C" fn(states: *const u64, count: usize, out_codes: *mut u32),
    pub invariants_first_failure: extern "C" fn(states: *const u64, count: usize) -> u32,
    pub expand_batch_cb: extern "C" fn(
        states: *const u64,
        count: usize,
        inline: bool,
        cb_ctx: *mut c_void,
        emit_cb: extern "C" fn(ctx: *mut c_void, fp: u64, state_words: *const u64),
        stats: *mut ExpandBatchStats,
    ),
    pub expand_batch_flat: extern "C" fn(
        states: *const u64,
        count: usize,
        inline: bool,
        out_fps: *mut u64,
        out_states: *mut u64,
        out_cap: usize,
        stats: *mut ExpandBatchStats,
    ),
    pub digest_words: extern "C" fn(depth: u64, words: *const u64, len_words: usize, threads: usize, out: *mut [u64; 4]),
    pub traced_successors: extern "C" fn(
        state: *const u64,
        ctx: *mut c_void,
        cb: extern "C" fn(ctx: *mut c_void, slot: u32, succ: *const u64),
    ),
    pub visit_var: extern "C" fn(
        state: *const u64,
        var_idx: usize,
        ctx: *mut c_void,
        vtable: *const TraceVisitorVtable,
    ),
    pub fmt_var: extern "C" fn(
        state: *const u64,
        var_idx: usize,
        ctx: *mut c_void,
        write_cb: extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize) -> bool,
    ) -> bool,
    pub fmt_state: extern "C" fn(
        state: *const u64,
        ctx: *mut c_void,
        write_cb: extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize) -> bool,
    ) -> bool,
}}

unsafe impl Sync for WarpspecModelV1 {{}}

const fn build_slices<const N: usize>(src: &'static [&'static str]) -> [StrSlice; N] {{
    let mut out = [StrSlice {{ ptr: core::ptr::null(), len: 0 }}; N];
    let mut i = 0;
    while i < N {{
        out[i] = StrSlice::from_str(src[i]);
        i += 1;
    }}
    out
}}

const INV_N: usize = model::INVARIANT_NAMES.len();
const VAR_N: usize = model::VAR_NAMES.len();
const SLOT_N: usize = model::SLOT_NAMES.len();

static INV_SLICES: [StrSlice; INV_N] = build_slices::<INV_N>(model::INVARIANT_NAMES);
static VAR_SLICES: [StrSlice; VAR_N] = build_slices::<VAR_N>(model::VAR_NAMES);
static SLOT_SLICES: [StrSlice; SLOT_N] = build_slices::<SLOT_N>(model::SLOT_NAMES);

#[inline(always)]
fn load_slice(w: &[u64]) -> model::State {{
    unsafe {{ model::load(w.as_ptr()) }}
}}

#[inline(always)]
fn first_failure(a: u32, b: u32) -> u32 {{
    match (a, b) {{
        (0, x) | (x, 0) => x,
        (a, b) => a.min(b),
    }}
}}

extern "C" fn abi_fingerprint_batch(states: *const u64, count: usize, out_fps: *mut u64) {{
    for i in 0..count {{
        unsafe {{
            let s = model::load(states.add(i * model::W));
            *out_fps.add(i) = model::fingerprint(&s);
        }}
    }}
}}

extern "C" fn abi_invariants_batch(states: *const u64, count: usize, out_codes: *mut u32) {{
    for i in 0..count {{
        unsafe {{
            let s = model::load(states.add(i * model::W));
            *out_codes.add(i) = model::invariants_hold(&s, &model::Params);
        }}
    }}
}}

extern "C" fn abi_invariants_first_failure(states: *const u64, count: usize) -> u32 {{
    let mut inv = 0u32;
    for i in 0..count {{
        unsafe {{
            let s = model::load(states.add(i * model::W));
            let c = model::invariants_hold(&s, &model::Params);
            if c != 0 {{
                inv = first_failure(inv, c);
            }}
        }}
    }}
    inv
}}

struct CbSink {{
    ctx: *mut c_void,
    cb: extern "C" fn(ctx: *mut c_void, fp: u64, state_words: *const u64),
    gen_all: u64,
    gen_in: u64,
    emitted: usize,
    overflow: u8,
}}

impl model::Sink for CbSink {{
    #[inline(always)]
    fn generated(&mut self) {{
        self.gen_all += 1;
    }}
    #[inline(always)]
    fn emit(&mut self, s: &model::State) {{
        self.gen_in += 1;
        let fp = model::fingerprint(s);
        (self.cb)(self.ctx, fp, s.as_ptr());
        self.emitted += 1;
    }}
    #[inline(always)]
    fn overflow(&mut self) {{
        self.overflow = 1;
    }}
}}

extern "C" fn abi_expand_batch_cb(
    states: *const u64,
    count: usize,
    inline: bool,
    cb_ctx: *mut c_void,
    emit_cb: extern "C" fn(ctx: *mut c_void, fp: u64, state_words: *const u64),
    stats: *mut ExpandBatchStats,
) {{
    let mut sink = CbSink {{
        ctx: cb_ctx,
        cb: emit_cb,
        gen_all: 0,
        gen_in: 0,
        emitted: 0,
        overflow: 0,
    }};
    let mut deadlock = 0u8;
    for i in 0..count {{
        let s = unsafe {{ model::load(states.add(i * model::W)) }};
        let n = if inline {{
            model::successors_inline(&s, &model::Params, &mut sink)
        }} else {{
            model::successors(&s, &model::Params, &mut sink)
        }};
        if n == 0 && model::CHECK_DEADLOCK {{
            deadlock = 1;
        }}
    }}
    unsafe {{
        *stats = ExpandBatchStats {{
            states_consumed: count,
            emitted: sink.emitted,
            gen_all: sink.gen_all,
            gen_in: sink.gen_in,
            overflow: sink.overflow,
            deadlock,
        }};
    }}
}}

struct FlatSink {{
    out_fps: *mut u64,
    out_states: *mut u64,
    out_cap: usize,
    emitted: usize,
    gen_all: u64,
    gen_in: u64,
    overflow: u8,
    buf_full: bool,
}}

impl model::Sink for FlatSink {{
    #[inline(always)]
    fn generated(&mut self) {{
        self.gen_all += 1;
    }}
    #[inline(always)]
    fn emit(&mut self, s: &model::State) {{
        self.gen_in += 1;
        if self.emitted < self.out_cap {{
            let fp = model::fingerprint(s);
            unsafe {{
                *self.out_fps.add(self.emitted) = fp;
                model::store(self.out_states.add(self.emitted * model::W), s);
            }}
            self.emitted += 1;
        }} else {{
            self.buf_full = true;
        }}
    }}
    #[inline(always)]
    fn overflow(&mut self) {{
        self.overflow = 1;
    }}
}}

extern "C" fn abi_expand_batch_flat(
    states: *const u64,
    count: usize,
    inline: bool,
    out_fps: *mut u64,
    out_states: *mut u64,
    out_cap: usize,
    stats: *mut ExpandBatchStats,
) {{
    let mut sink = FlatSink {{
        out_fps,
        out_states,
        out_cap,
        emitted: 0,
        gen_all: 0,
        gen_in: 0,
        overflow: 0,
        buf_full: false,
    }};
    let mut consumed = 0usize;
    let mut deadlock = 0u8;
    for i in 0..count {{
        let prev_emitted = sink.emitted;
        let prev_gen_all = sink.gen_all;
        let prev_gen_in = sink.gen_in;
        let prev_ovf = sink.overflow;
        let s = unsafe {{ model::load(states.add(i * model::W)) }};
        let n = if inline {{
            model::successors_inline(&s, &model::Params, &mut sink)
        }} else {{
            model::successors(&s, &model::Params, &mut sink)
        }};
        if sink.buf_full {{
            // Roll back partial state emission so caller can drain and re-run state i cleanly
            sink.emitted = prev_emitted;
            sink.gen_all = prev_gen_all;
            sink.gen_in = prev_gen_in;
            sink.overflow = prev_ovf;
            if consumed == 0 {{
                // Single state exceeded out_cap
                sink.overflow = 2;
            }}
            break;
        }}
        if n == 0 && model::CHECK_DEADLOCK {{
            deadlock = 1;
        }}
        consumed += 1;
    }}
    unsafe {{
        *stats = ExpandBatchStats {{
            states_consumed: consumed,
            emitted: sink.emitted,
            gen_all: sink.gen_all,
            gen_in: sink.gen_in,
            overflow: sink.overflow,
            deadlock,
        }};
    }}
}}

extern "C" fn abi_digest_words(
    depth: u64,
    words: *const u64,
    len_words: usize,
    threads: usize,
    out: *mut [u64; 4],
) {{
    let slice = if len_words == 0 {{
        &[]
    }} else {{
        unsafe {{ std::slice::from_raw_parts(words, len_words) }}
    }};
    let d = accept_digest::digest_words(depth, slice, model::W, threads, load_slice, model::fingerprint);
    unsafe {{
        *out = d.as_array();
    }}
}}

extern "C" fn abi_traced_successors(
    state: *const u64,
    ctx: *mut c_void,
    cb: extern "C" fn(ctx: *mut c_void, slot: u32, succ: *const u64),
) {{
    let s = unsafe {{ model::load(state) }};
    model::trace::successors(&s, &mut |slot: u32, t: &model::State| {{
        cb(ctx, slot, t.as_ptr());
    }});
}}

struct FfiVisitor {{
    ctx: *mut c_void,
    vt: *const TraceVisitorVtable,
}}

impl model::trace::Visit for FfiVisitor {{
    fn int(&mut self, v: i64) {{
        unsafe {{ ((*self.vt).int)(self.ctx, v) }}
    }}
    fn boolean(&mut self, v: bool) {{
        unsafe {{ ((*self.vt).boolean)(self.ctx, v) }}
    }}
    fn string(&mut self, s: &'static str) {{
        unsafe {{ ((*self.vt).string)(self.ctx, s.as_ptr(), s.len()) }}
    }}
    fn model_value(&mut self, name: &'static str) {{
        unsafe {{ ((*self.vt).model_value)(self.ctx, name.as_ptr(), name.len()) }}
    }}
    fn open(&mut self, k: model::trace::Kind) {{
        let kind = match k {{
            model::trace::Kind::Set => 0,
            model::trace::Kind::Seq => 1,
            model::trace::Kind::Rec => 2,
            model::trace::Kind::Fun => 3,
        }};
        unsafe {{ ((*self.vt).open)(self.ctx, kind) }}
    }}
    fn field(&mut self, name: &'static str) {{
        unsafe {{ ((*self.vt).field)(self.ctx, name.as_ptr(), name.len()) }}
    }}
    fn close(&mut self) {{
        unsafe {{ ((*self.vt).close)(self.ctx) }}
    }}
}}

extern "C" fn abi_visit_var(
    state: *const u64,
    var_idx: usize,
    ctx: *mut c_void,
    vtable: *const TraceVisitorVtable,
) {{
    let s = unsafe {{ model::load(state) }};
    let mut v = FfiVisitor {{ ctx, vt: vtable }};
    model::trace::var(&s, var_idx, &mut v);
}}

struct CbWriter {{
    ctx: *mut c_void,
    cb: extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize) -> bool,
}}

impl std::fmt::Write for CbWriter {{
    fn write_str(&mut self, s: &str) -> std::fmt::Result {{
        if (self.cb)(self.ctx, s.as_ptr(), s.len()) {{
            Ok(())
        }} else {{
            Err(std::fmt::Error)
        }}
    }}
}}

extern "C" fn abi_fmt_var(
    state: *const u64,
    var_idx: usize,
    ctx: *mut c_void,
    write_cb: extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize) -> bool,
) -> bool {{
    let s = unsafe {{ model::load(state) }};
    let mut w = CbWriter {{ ctx, cb: write_cb }};
    model::trace::fmt_var(&s, var_idx, &mut w).is_ok()
}}

extern "C" fn abi_fmt_state(
    state: *const u64,
    ctx: *mut c_void,
    write_cb: extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize) -> bool,
) -> bool {{
    let s = unsafe {{ model::load(state) }};
    let mut w = CbWriter {{ ctx, cb: write_cb }};
    model::trace::fmt_state(&s, &mut w).is_ok()
}}

static MODEL_V1: WarpspecModelV1 = WarpspecModelV1 {{
    abi_version: 1,
    w: model::W,
    slots: model::SLOTS,
    mask_words: model::MASK_WORDS,
    check_deadlock: model::CHECK_DEADLOCK,
    live_on: model::live::ON,
    init_generated: model::INIT_GENERATED,
    init_len: model::INIT.len(),
    init_ptr: model::INIT.as_ptr() as *const u64,
    inv_eval_error: model::INV_EVAL_ERROR,
    inv_overflow: model::INV_OVERFLOW,
    inv_names_len: INV_N,
    inv_names_ptr: INV_SLICES.as_ptr(),
    var_names_len: VAR_N,
    var_names_ptr: VAR_SLICES.as_ptr(),
    slot_names_len: SLOT_N,
    slot_names_ptr: SLOT_SLICES.as_ptr(),
    fingerprint_batch: abi_fingerprint_batch,
    invariants_batch: abi_invariants_batch,
    invariants_first_failure: abi_invariants_first_failure,
    expand_batch_cb: abi_expand_batch_cb,
    expand_batch_flat: abi_expand_batch_flat,
    digest_words: abi_digest_words,
    traced_successors: abi_traced_successors,
    visit_var: abi_visit_var,
    fmt_var: abi_fmt_var,
    fmt_state: abi_fmt_state,
}};

#[unsafe(no_mangle)]
pub extern "C" fn warpspec_model_v1() -> *const WarpspecModelV1 {{
    &MODEL_V1
}}
"##
    )
}
