//! Language-neutral model ABI (`WarpspecModelV1` + lazy `WarpspecTraceV1`) and content-addressed
//! per-model `.dylib` cache.
//!
//! Each generated Rust state machine (`model/gen/<M>.rs`, `metal/refs/models/<M>.rs`, or any
//! external `--model-file` from TLA+, Veil/Lean, etc.) is compiled ONCE into a native dynamic
//! library keyed solely on the SHA-256 of its generated Rust source, the frozen
//! `metal/accept/digest.rs` helper, `rustc -vV`, `inline` mode, and `ABI_VERSION`.
//!
//! Cold-compile engineering (fixes the 244 s cold-run defect on large multi-action models):
//! 1. Core BFS dylib strips unused `pub fn successors_inline` (when `!inline`), `pub mod trace`
//!    (compiled lazily into `libtrace.dylib` only on failure or `metal-build --check verdicts`),
//!    and `pub mod live` (preserving `live::ON`).
//! 2. Unifies flat and callback expansion into a SINGLE `model::successors` monomorphization and
//!    a SINGLE `invariants_hold` instantiation (cutting 5 copies of `build()` down to 1).
//! 3. Outlines large `fn build` match arms and large `pub fn enabled` guard blocks into separate
//!    functions so `rustc` NLL borrowck and LLVM scale linearly across `-C codegen-units=16`.

use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::Instant;

use color_eyre::eyre::{Context, Result, bail};
use libloading::Library;
use sha2::{Digest, Sha256};

pub const ABI_VERSION: u32 = 2;
const CORE_WRAPPER_TAG: &str = "warpspec-model-abi-v2.0-core";
const TRACE_WRAPPER_TAG: &str = "warpspec-model-abi-v2.0-trace";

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
    pub fam: usize,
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

    /// Computes `enabled` bitmasks (`count * mask_words` u64s) for `count` packed states.
    pub enabled_batch: extern "C" fn(states: *const u64, count: usize, out_masks: *mut u64),

    /// Action-by-action build invocation on one state for S3 build-time differential verification.
    /// Invokes `cb(ctx, slot_k, iter_idx, raw_r, fp, next_state_words)` for every enabled action
    /// (and every family cursor step if `fam > 0`).
    pub build_enabled_actions_cb: extern "C" fn(
        state: *const u64,
        cb_ctx: *mut c_void,
        cb: extern "C" fn(
            ctx: *mut c_void,
            slot_k: u32,
            iter_idx: u32,
            raw_r: u32,
            fp: u64,
            next_state: *const u64,
        ),
    ),

    /// Expands a batch of packed states on CPU, invoking `emit_cb` for each emitted successor.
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
}

#[repr(C)]
pub struct WarpspecTraceV1 {
    pub abi_version: u32,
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
unsafe impl Sync for WarpspecTraceV1 {}
unsafe impl Send for WarpspecTraceV1 {}

struct LoadedTrace {
    _lib: Library,
    vtable: *const WarpspecTraceV1,
}

unsafe impl Send for LoadedTrace {}
unsafe impl Sync for LoadedTrace {}

pub struct LoadedModel {
    pub name: String,
    pub source_path: PathBuf,
    pub source_hash: String,
    pub source_text: String,
    pub dylib_build_s: f64,
    _lib: Library,
    vtable: *const WarpspecModelV1,
    trace_slot: OnceLock<std::result::Result<LoadedTrace, String>>,
}

unsafe impl Send for LoadedModel {}
unsafe impl Sync for LoadedModel {}

impl LoadedModel {
    #[inline]
    pub fn abi(&self) -> &WarpspecModelV1 {
        unsafe { &*self.vtable }
    }

    pub fn trace_abi(&self) -> Result<&WarpspecTraceV1> {
        let res = self.trace_slot.get_or_init(|| {
            load_trace_dylib(&self.name, &self.source_path, &self.source_text)
                .map_err(|e| format!("{e:#}"))
        });
        match res {
            Ok(lt) => Ok(unsafe { &*lt.vtable }),
            Err(msg) => bail!("{msg}"),
        }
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
    pub fn invariants_batch(&self, states: &[u64], out_codes: &mut [u32]) {
        let count = out_codes.len();
        debug_assert_eq!(states.len(), count * self.w());
        (self.abi().invariants_batch)(states.as_ptr(), count, out_codes.as_mut_ptr());
    }

    #[inline]
    pub fn enabled_batch(&self, states: &[u64], out_masks: &mut [u64]) {
        let mw = self.abi().mask_words;
        let count = out_masks.len() / mw;
        debug_assert_eq!(states.len(), count * self.w());
        (self.abi().enabled_batch)(states.as_ptr(), count, out_masks.as_mut_ptr());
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

/// RAII temp-file guard so failed/interrupted compilations never leave stale temp files behind.
struct TempGuard(PathBuf);
impl Drop for TempGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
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

// ---------------------------------------------------------------------------
// Source-level preprocessing for fast cold compilation (100% semantics-preserving)
// ---------------------------------------------------------------------------

/// Find the byte index of the closing `}` matching the `{` at `open_idx`, respecting Rust
/// line comments, nested block comments, string literals, raw strings, and char literals.
fn find_matching_brace(src: &str, open_idx: usize) -> Option<usize> {
    let bytes = src.as_bytes();
    if bytes.get(open_idx) != Some(&b'{') {
        return None;
    }
    let n = bytes.len();
    let mut i = open_idx;
    let mut depth = 0usize;

    while i < n {
        let b = bytes[i];
        // Line comment
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment (nested in Rust)
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            i += 2;
            let mut cdepth = 1usize;
            while i + 1 < n && cdepth > 0 {
                if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    cdepth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    cdepth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        // Raw string literal r#"..."#
        if b == b'r'
            && i + 1 < n
            && (bytes[i + 1] == b'#' || bytes[i + 1] == b'"')
            && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
        {
            let mut j = i + 1;
            let mut hashes = 0usize;
            while j < n && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < n && bytes[j] == b'"' {
                j += 1;
                while j < n {
                    if bytes[j] == b'"' {
                        let mut k = 0;
                        while k < hashes && j + 1 + k < n && bytes[j + 1 + k] == b'#' {
                            k += 1;
                        }
                        if k == hashes {
                            i = j + 1 + hashes;
                            break;
                        }
                    }
                    j += 1;
                }
                if j >= n {
                    return None;
                }
                continue;
            }
        }
        // Normal string literal
        if b == b'"' {
            i += 1;
            while i < n {
                if bytes[i] == b'\\' {
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        // Char literal vs lifetime ('b: / 'static)
        if b == b'\'' {
            if i + 2 < n && bytes[i + 1] == b'\\' {
                i += 2;
                while i < n && bytes[i] != b'\'' {
                    i += 1;
                }
                i += 1;
                continue;
            } else if i + 2 < n && bytes[i + 2] == b'\'' {
                i += 3;
                continue;
            }
            // Otherwise a lifetime/label like `'b:` — advance past `'`
            i += 1;
            continue;
        }
        if b == b'{' {
            depth += 1;
        } else if b == b'}' {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

/// Walk backwards over contiguous doc-comment / attribute / blank lines immediately preceding
/// a top-level item at `item_start`.
fn item_start_with_attrs(src: &str, item_start: usize) -> usize {
    let prefix = &src[..item_start];
    let mut pos = item_start;
    for line in prefix.split_inclusive('\n').rev() {
        let trimmed = line.trim();
        if trimmed.starts_with("///") || trimmed.starts_with("#[") || trimmed.is_empty() {
            pos -= line.len();
        } else {
            break;
        }
    }
    pos
}

/// Find a top-level item starting at column 0 with `needle` (i.e. at byte 0 or right after `\n`).
fn find_top_level(src: &str, needle: &str) -> Option<usize> {
    if src.starts_with(needle) {
        return Some(0);
    }
    let pat = format!("\n{needle}");
    src.find(&pat).map(|i| i + 1)
}

/// Remove a top-level braced item (e.g. `pub mod trace`, `pub mod live`, `pub fn successors_inline`)
/// along with its attached attributes/doc comments.
fn strip_top_level_item(src: &str, needle: &str) -> (String, Option<String>) {
    let Some(pos) = find_top_level(src, needle) else {
        return (src.to_string(), None);
    };
    let Some(rel_brace) = src[pos..].find('{') else {
        return (src.to_string(), None);
    };
    let open = pos + rel_brace;
    let Some(close) = find_matching_brace(src, open) else {
        return (src.to_string(), None);
    };
    let start = item_start_with_attrs(src, pos);
    let end = if src.as_bytes().get(close + 1) == Some(&b'\n') {
        close + 2
    } else {
        close + 1
    };
    let removed = src[start..end].to_string();
    let mut out = String::with_capacity(src.len() - (end - start));
    out.push_str(&src[..start]);
    out.push_str(&src[end..]);
    (out, Some(removed))
}

/// Outline each `<k> => 'b: { ... }` arm of `fn build(...)` into its own helper function so
/// `rustc` NLL borrowck and LLVM optimize arms linearly and in parallel across CGUs.
fn outline_build_arms(src: &str, force_noinline: bool) -> String {
    let Some(pos) = find_top_level(src, "pub fn build(") else {
        return src.to_string();
    };
    let Some(rel_brace) = src[pos..].find('{') else {
        return src.to_string();
    };
    let fn_open = pos + rel_brace;
    let Some(fn_close) = find_matching_brace(src, fn_open) else {
        return src.to_string();
    };
    let fn_body = &src[fn_open + 1..fn_close];
    if fn_body.len() < 12_000 {
        return src.to_string();
    }

    let sig = src[pos..fn_open].trim();
    let Some(p_open) = sig.find('(') else {
        return src.to_string();
    };
    let Some(p_close) = sig.rfind(')') else {
        return src.to_string();
    };
    let params = &sig[p_open + 1..p_close];
    let has_fam = params.contains("it:");
    let (arm_params, arm_args) = if has_fam {
        ("s: &State, t: &mut State, it: &mut [u64; FAM]", "s, t, it")
    } else {
        ("s: &State, t: &mut State", "s, t")
    };

    let Some(mk) = fn_body.find("match k") else {
        return src.to_string();
    };
    let Some(m_rel) = fn_body[mk..].find('{') else {
        return src.to_string();
    };
    let m_open = mk + m_rel;
    let Some(m_close) = find_matching_brace(fn_body, m_open) else {
        return src.to_string();
    };
    // Verify nothing else is in `fn build` besides `match k { ... }`
    if !fn_body[..mk].trim().is_empty() || !fn_body[m_close + 1..].trim().is_empty() {
        return src.to_string();
    }

    let arms_str = &fn_body[m_open + 1..m_close];
    let mut helpers = String::with_capacity(arms_str.len() + 4096);
    let mut dispatch = String::with_capacity(2048);
    let attr = if force_noinline { "#[inline(never)]\n" } else { "" };

    let mut cur = 0usize;
    let mut n_arms = 0usize;
    while cur < arms_str.len() {
        let rest = arms_str[cur..].trim_start();
        let skipped = arms_str.len() - cur - rest.len();
        cur += skipped;
        if rest.is_empty() {
            break;
        }
        if rest.starts_with("_ =>") {
            let line_end = rest.find('\n').unwrap_or(rest.len());
            dispatch.push_str("        ");
            dispatch.push_str(rest[..line_end].trim());
            dispatch.push('\n');
            cur += line_end;
            continue;
        }
        // Expect `<digits> => 'b: { ... },`
        let digits_len = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits_len == 0 {
            return src.to_string();
        }
        let k_str = &rest[..digits_len];
        let after_k = rest[digits_len..].trim_start();
        let Some(after_arrow) = after_k.strip_prefix("=>") else {
            return src.to_string();
        };
        let after_arrow = after_arrow.trim_start();
        let (labeled, after_lbl) = if let Some(s) = after_arrow.strip_prefix("'b:") {
            (true, s.trim_start())
        } else {
            (false, after_arrow)
        };
        if !after_lbl.starts_with('{') {
            return src.to_string();
        }
        let b_open_in_rest = rest.len() - after_lbl.len();
        let b_open = cur + b_open_in_rest;
        let Some(b_close) = find_matching_brace(arms_str, b_open) else {
            return src.to_string();
        };
        let block = &arms_str[b_open..=b_close];
        helpers.push_str(attr);
        helpers.push_str(&format!(
            "fn __ws_build_arm_{k_str}({arm_params}) -> u32 {{\n    {}{block}\n}}\n",
            if labeled { "'b: " } else { "" }
        ));
        dispatch.push_str(&format!(
            "        {k_str} => __ws_build_arm_{k_str}({arm_args}),\n"
        ));
        n_arms += 1;
        cur = b_close + 1;
        let trail = arms_str[cur..].trim_start();
        cur = arms_str.len() - trail.len();
        if arms_str[cur..].starts_with(',') {
            cur += 1;
        }
    }

    if n_arms == 0 {
        return src.to_string();
    }

    // Strip any `#[inline(always)]` immediately preceding `pub fn build`
    let fn_start = item_start_with_attrs(src, pos);
    let mut out = String::with_capacity(src.len() + 4096);
    out.push_str(&src[..fn_start]);
    out.push_str(&helpers);
    out.push_str(attr);
    out.push_str(&format!(
        "pub fn build({params}) -> u32 {{\n    match k {{\n{dispatch}    }}\n}}"
    ));
    out.push_str(&src[fn_close + 1..]);
    out
}

/// Outline huge `pub fn enabled(s: &State) -> [u64; MASK_WORDS]` bodies (> 32 KB, e.g. `trace_hanoi.rs`)
/// by grouping its independent `{ ... m[w] |= ...; }` slot blocks into chunks of 8.
fn outline_enabled_blocks(src: &str) -> String {
    let Some(pos) = find_top_level(src, "pub fn enabled(") else {
        return src.to_string();
    };
    let Some(rel_brace) = src[pos..].find('{') else {
        return src.to_string();
    };
    let fn_open = pos + rel_brace;
    let Some(fn_close) = find_matching_brace(src, fn_open) else {
        return src.to_string();
    };
    let body = &src[fn_open + 1..fn_close];
    if body.len() < 32_000 {
        return src.to_string();
    }

    let body_trim = body.trim();
    let Some(after_init) = body_trim.strip_prefix("let mut m = [0u64; MASK_WORDS];") else {
        return src.to_string();
    };
    let Some(middle) = after_init.trim_end().strip_suffix('m') else {
        return src.to_string();
    };
    // Verify the `m` we stripped is a standalone identifier token
    if middle
        .bytes()
        .last()
        .is_some_and(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return src.to_string();
    }

    // Scan top-level `{ ... }` blocks in `middle`
    let mut blocks: Vec<&str> = Vec::new();
    let mut cur = 0usize;
    while cur < middle.len() {
        let rest = middle[cur..].trim_start();
        cur = middle.len() - rest.len();
        if rest.is_empty() {
            break;
        }
        if !rest.starts_with('{') {
            return src.to_string();
        }
        let Some(b_close) = find_matching_brace(middle, cur) else {
            return src.to_string();
        };
        blocks.push(&middle[cur..=b_close]);
        cur = b_close + 1;
    }

    let avg_blk = middle.len() / blocks.len().max(1);
    let group_sz = if avg_blk > 8_000 {
        1
    } else if avg_blk > 2_000 {
        2
    } else {
        8
    };
    if blocks.len() <= group_sz {
        return src.to_string();
    }

    let mut helpers = String::with_capacity(middle.len() + 2048);
    let mut calls = String::with_capacity(1024);
    for (gi, chunk) in blocks.chunks(group_sz).enumerate() {
        helpers.push_str(&format!(
            "#[inline(never)]\nfn __ws_enabled_grp_{gi}(s: &State, m: &mut [u64; MASK_WORDS]) {{\n"
        ));
        for blk in chunk {
            helpers.push_str("    ");
            helpers.push_str(blk);
            helpers.push('\n');
        }
        helpers.push_str("}\n");
        calls.push_str(&format!("    __ws_enabled_grp_{gi}(s, &mut m);\n"));
    }

    let fn_start = item_start_with_attrs(src, pos);
    let mut out = String::with_capacity(src.len() + 2048);
    out.push_str(&src[..fn_start]);
    out.push_str(&helpers);
    out.push_str(&format!(
        "#[inline(never)]\npub fn enabled(s: &State) -> [u64; MASK_WORDS] {{\n    let mut m = [0u64; MASK_WORDS];\n{calls}    m\n}}"
    ));
    out.push_str(&src[fn_close + 1..]);
    out
}

/// Promote private core items (`fn build`, `const FAM`, `fn cursor_done`, status consts) to `pub`
/// in our wrapper's temporary model copy so the wrapper can expose action-by-action S3 checking.
fn expose_core_items_pub(src: &str) -> String {
    let mut out = String::with_capacity(src.len() + 128);
    for line in src.split_inclusive('\n') {
        if line.starts_with("fn build(")
            || line.starts_with("fn cursor_done(")
            || line.starts_with("const FAM:")
        {
            out.push_str("pub ");
            out.push_str(line);
        } else if line.starts_with("const BUILT:")
            || line.starts_with("const CONSTRAINED:")
            || line.starts_with("const DISABLED:")
            || line.starts_with("const OVERFLOW:")
        {
            // Handle single-line or multi-const lines cleanly
            let replaced = line
                .replace("const BUILT:", "pub const BUILT:")
                .replace("const CONSTRAINED:", "pub const CONSTRAINED:")
                .replace("const DISABLED:", "pub const DISABLED:")
                .replace("const OVERFLOW:", "pub const OVERFLOW:");
            out.push_str(&replaced);
        } else {
            out.push_str(line);
        }
    }
    out
}

fn extract_live_on(live_mod: Option<&str>) -> bool {
    let Some(m) = live_mod else {
        return false;
    };
    m.contains("pub const ON: bool = true")
}

/// Prepare fast-compiling core model source (strips `pub mod trace`, `pub mod live`, and
/// `pub fn successors_inline` when `!inline`; outlines large `build` / `enabled`).
fn prepare_core_model_source(orig_src: &str, inline: bool) -> (String, bool, bool) {
    let (s1, _trace_mod) = strip_top_level_item(orig_src, "pub mod trace");
    let (s2, live_mod) = strip_top_level_item(&s1, "pub mod live");
    let live_on = extract_live_on(live_mod.as_deref());
    let s3 = if inline {
        s2
    } else {
        strip_top_level_item(&s2, "pub fn successors_inline").0
    };
    let s4 = expose_core_items_pub(&s3);
    let has_fam = find_top_level(&s4, "pub const FAM:").is_some();
    let force_noinline = s4.len() >= 64_000;
    let s5 = outline_build_arms(&s4, force_noinline);
    let mut s6 = outline_enabled_blocks(&s5);
    s6.push_str(&format!(
        "\npub mod live {{ pub const ON: bool = {live_on}; }}\n"
    ));
    (s6, has_fam, live_on)
}

/// Prepare fast-compiling trace model source (strips `pub fn successors_inline` and `pub mod live`;
/// outlines large `build` / `enabled` so `trace::successors` stays tiny).
fn prepare_trace_model_source(orig_src: &str) -> String {
    let (s1, _live_mod) = strip_top_level_item(orig_src, "pub mod live");
    let (s2, _) = strip_top_level_item(&s1, "pub fn successors_inline");
    let s3 = expose_core_items_pub(&s2);
    let s4 = outline_build_arms(&s3, true);
    outline_enabled_blocks(&s4)
}

fn spawn_rustc_cdylib(
    rustc_bin: &Path,
    wrapper_path: &Path,
    tmp_dylib: &Path,
    opt_level: &str,
    model_name: &str,
    source_path: &Path,
) -> Result<()> {
    let mut cmd = Command::new(rustc_bin);
    cmd.arg("--edition=2024")
        .arg("--crate-type=cdylib")
        .arg("--crate-name=ws_model")
        .arg("-C")
        .arg(format!("opt-level={opt_level}"))
        .arg("-C")
        .arg("debuginfo=0")
        .arg("-C")
        .arg("codegen-units=16")
        .arg("-A")
        .arg("warnings")
        .arg(wrapper_path)
        .arg("-o")
        .arg(tmp_dylib)
        .env("RUST_MIN_STACK", "268435456");

    let out = cmd
        .output()
        .wrap_err_with(|| format!("spawning rustc for model {model_name}"))?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!(
            "rustc failed compiling model {model_name} ({}):\n{}",
            source_path.display(),
            stderr.chars().take(2000).collect::<String>()
        );
    }
    Ok(())
}

/// Ensure the per-model core `.dylib` is built and cached; returns
/// `(dylib_path, source_path, source_hash, source_text, build_s)`.
pub fn ensure_model_dylib(
    model: &str,
    model_file: Option<&Path>,
    inline: bool,
) -> Result<(PathBuf, PathBuf, String, String, f64)> {
    let source_path = resolve_model_source(model, model_file)?;
    let source_text = fs::read_to_string(&source_path)
        .wrap_err_with(|| format!("reading model source {}", source_path.display()))?;
    let root = repo_root()?;
    let digest_rs_path = root.join("metal/accept/digest.rs");
    let digest_rs_bytes = fs::read(&digest_rs_path)
        .wrap_err_with(|| format!("reading {}", digest_rs_path.display()))?;
    let (rustc_bin, rustc_ver) = find_rustc()?;

    let source_hash = sha256_hex(&[source_text.as_bytes()]);
    let inline_tag: &[u8] = if inline { b"inline=1" } else { b"inline=0" };
    let cache_key = sha256_hex(&[
        CORE_WRAPPER_TAG.as_bytes(),
        b"\0",
        inline_tag,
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
        return Ok((dylib_path, source_path, source_hash, source_text, 0.0));
    }

    let t0 = Instant::now();
    fs::create_dir_all(&dir).wrap_err_with(|| format!("creating {}", dir.display()))?;

    let (core_src, has_fam, _live_on) = prepare_core_model_source(&source_text, inline);
    let opt_level = if core_src.len() > 512_000 { "1" } else { "2" };

    let pid = std::process::id();
    let core_path = dir.join(format!("core.{pid}.rs"));
    let wrapper_path = dir.join(format!("wrapper.{pid}.rs"));
    let tmp_dylib = dir.join(format!("libmodel.{pid}.dylib"));
    let _g_core = TempGuard(core_path.clone());
    let _g_wrap = TempGuard(wrapper_path.clone());
    let _g_dylib = TempGuard(tmp_dylib.clone());

    fs::write(&core_path, &core_src)
        .wrap_err_with(|| format!("writing {}", core_path.display()))?;
    let wrapper_src = generate_core_wrapper_source(&core_path, &digest_rs_path, inline, has_fam);
    fs::write(&wrapper_path, wrapper_src)
        .wrap_err_with(|| format!("writing {}", wrapper_path.display()))?;

    spawn_rustc_cdylib(
        &rustc_bin,
        &wrapper_path,
        &tmp_dylib,
        opt_level,
        model,
        &source_path,
    )?;

    if let Err(e) = fs::rename(&tmp_dylib, &dylib_path)
        && !dylib_path.is_file()
    {
        return Err(e).wrap_err_with(|| format!("publishing {}", dylib_path.display()));
    }

    let build_s = t0.elapsed().as_secs_f64();
    Ok((dylib_path, source_path, source_hash, source_text, build_s))
}

/// Ensure the lazy per-model `libtrace.dylib` is built and cached.
pub fn ensure_trace_dylib(model: &str, source_path: &Path, source_text: &str) -> Result<PathBuf> {
    let (rustc_bin, rustc_ver) = find_rustc()?;
    let cache_key = sha256_hex(&[
        TRACE_WRAPPER_TAG.as_bytes(),
        b"\0",
        rustc_ver.as_bytes(),
        b"\0",
        source_text.as_bytes(),
    ]);

    let dir = cache_dir()?.join("models").join(&cache_key[..32]);
    let dylib_path = dir.join("libtrace.dylib");
    if dylib_path.is_file() {
        return Ok(dylib_path);
    }

    fs::create_dir_all(&dir).wrap_err_with(|| format!("creating {}", dir.display()))?;
    let trace_model_src = prepare_trace_model_source(source_text);

    let pid = std::process::id();
    let model_copy = dir.join(format!("trace_model.{pid}.rs"));
    let wrapper_path = dir.join(format!("trace_wrapper.{pid}.rs"));
    let tmp_dylib = dir.join(format!("libtrace.{pid}.dylib"));
    let _g_mod = TempGuard(model_copy.clone());
    let _g_wrap = TempGuard(wrapper_path.clone());
    let _g_dylib = TempGuard(tmp_dylib.clone());

    fs::write(&model_copy, &trace_model_src)
        .wrap_err_with(|| format!("writing {}", model_copy.display()))?;
    let wrapper_src = generate_trace_wrapper_source(&model_copy);
    fs::write(&wrapper_path, wrapper_src)
        .wrap_err_with(|| format!("writing {}", wrapper_path.display()))?;

    spawn_rustc_cdylib(&rustc_bin, &wrapper_path, &tmp_dylib, "1", model, source_path)?;

    if let Err(e) = fs::rename(&tmp_dylib, &dylib_path)
        && !dylib_path.is_file()
    {
        return Err(e).wrap_err_with(|| format!("publishing {}", dylib_path.display()));
    }
    Ok(dylib_path)
}

fn load_trace_dylib(model: &str, source_path: &Path, source_text: &str) -> Result<LoadedTrace> {
    let dylib_path = ensure_trace_dylib(model, source_path, source_text)?;
    let lib = unsafe { Library::new(&dylib_path) }
        .wrap_err_with(|| format!("loading trace dylib {}", dylib_path.display()))?;
    let get_vtable: libloading::Symbol<extern "C" fn() -> *const WarpspecTraceV1> =
        unsafe { lib.get(b"warpspec_trace_v1\0") }.wrap_err_with(|| {
            format!(
                "symbol warpspec_trace_v1 missing in {}",
                dylib_path.display()
            )
        })?;
    let vtable = get_vtable();
    if vtable.is_null() {
        bail!("warpspec_trace_v1 returned null for {model}");
    }
    let abi_ver = unsafe { (*vtable).abi_version };
    if abi_ver != ABI_VERSION {
        bail!("trace dylib ABI mismatch: got {abi_ver}, expected {ABI_VERSION}");
    }
    Ok(LoadedTrace { _lib: lib, vtable })
}

pub fn load_model(model: &str, model_file: Option<&Path>, inline: bool) -> Result<LoadedModel> {
    let (dylib_path, source_path, source_hash, source_text, dylib_build_s) =
        ensure_model_dylib(model, model_file, inline)?;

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
        trace_slot: OnceLock::new(),
    })
}

/// Build multiple models' `.dylib`s in parallel across CPU workers.
/// When `include_trace` is true (e.g. `metal-build --check verdicts`), also prebuilds `libtrace.dylib`.
pub fn prebuild_models_parallel(
    models: &[String],
    workers: usize,
    include_trace: bool,
) -> Result<Vec<(String, PathBuf, String, String)>> {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let uniq: Vec<String> = {
        let mut seen = std::collections::HashSet::new();
        models
            .iter()
            .filter(|m| seen.insert((*m).clone()))
            .cloned()
            .collect()
    };
    if uniq.is_empty() {
        return Ok(Vec::new());
    }

    // Build core (and optionally trace) as independent parallel tasks so large models like
    // `trace_hanoi` compile core + trace concurrently across cores.
    let mut jobs: Vec<(usize, String, bool)> = Vec::with_capacity(uniq.len() * if include_trace { 2 } else { 1 });
    for (i, m) in uniq.iter().enumerate() {
        jobs.push((i, m.clone(), false));
        if include_trace {
            jobs.push((i, m.clone(), true));
        }
    }

    let idx = AtomicUsize::new(0);
    let results: Mutex<Vec<Result<Option<(usize, String, PathBuf, String, String)>>>> =
        Mutex::new(Vec::new());
    let n_workers = workers.clamp(1, jobs.len());

    std::thread::scope(|sc| {
        for _ in 0..n_workers {
            sc.spawn(|| {
                loop {
                    let ji = idx.fetch_add(1, Ordering::Relaxed);
                    if ji >= jobs.len() {
                        break;
                    }
                    let (orig_i, ref m, is_trace) = jobs[ji];
                    let r = if is_trace {
                        resolve_model_source(m, None).and_then(|sp| {
                            let src = fs::read_to_string(&sp).wrap_err_with(|| {
                                format!("reading model source {}", sp.display())
                            })?;
                            ensure_trace_dylib(m, &sp, &src)?;
                            Ok(None)
                        })
                    } else {
                        ensure_model_dylib(m, None, false)
                            .map(|(p, _sp, h, src, _)| Some((orig_i, m.clone(), p, h, src)))
                    };
                    results.lock().unwrap().push(r);
                }
            });
        }
    });

    let mut ok_list = Vec::with_capacity(uniq.len());
    for r in results.into_inner().unwrap() {
        if let Some(item) = r? {
            ok_list.push(item);
        }
    }
    ok_list.sort_by_key(|x| x.0);
    Ok(ok_list
        .into_iter()
        .map(|(_, m, p, h, src)| (m, p, h, src))
        .collect())
}

/// Generates the core standalone Rust wrapper compiled into `libmodel.dylib`.
/// Uses a SINGLE monomorphization of `model::successors` (or `successors_inline` if `inline`)
/// and a SINGLE `invariants_hold` instantiation.
fn generate_core_wrapper_source(
    model_path: &Path,
    digest_path: &Path,
    inline: bool,
    has_fam: bool,
) -> String {
    let model_str = model_path.to_str().expect("utf-8 model path");
    let digest_str = digest_path.to_str().expect("utf-8 digest path");
    let expand_call = if inline {
        "model::successors_inline(&s, &model::Params, sink)"
    } else {
        "model::successors(&s, &model::Params, sink)"
    };
    let fam_const = if has_fam { "model::FAM" } else { "0" };
    let build_actions_body = if has_fam {
        r#"    let s = unsafe { model::load(state) };
    let m = model::enabled(&s);
    let mut w = 0usize;
    while w < model::MASK_WORDS {
        let mut b = m[w];
        while b != 0 {
            let k = (w as u32) * 64 + b.trailing_zeros();
            b &= b - 1;
            let mut it = [0u64; model::FAM];
            let mut iter_idx = 0u32;
            loop {
                let mut t = s;
                let r = model::build(&s, &mut t, k, &mut it);
                let c = r & 3;
                let j = r >> 2;
                let fp = if c == model::BUILT && j > 0 { model::fingerprint(&t) } else { 0 };
                cb(cb_ctx, k, iter_idx, r, fp, t.as_ptr());
                iter_idx = iter_idx.wrapping_add(1);
                if model::cursor_done(&it) {
                    break;
                }
            }
        }
        w += 1;
    }"#
    } else {
        r#"    let s = unsafe { model::load(state) };
    let m = model::enabled(&s);
    let mut w = 0usize;
    while w < model::MASK_WORDS {
        let mut b = m[w];
        while b != 0 {
            let k = (w as u32) * 64 + b.trailing_zeros();
            b &= b - 1;
            let mut t = s;
            let r = model::build(&s, &mut t, k);
            let c = r & 3;
            let j = r >> 2;
            let fp = if c == model::BUILT && j > 0 { model::fingerprint(&t) } else { 0 };
            cb(cb_ctx, k, 0, r, fp, t.as_ptr());
        }
        w += 1;
    }"#
    };

    format!(
        r##"#![allow(dead_code, unused_variables, clippy::all)]

use std::ffi::c_void;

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
pub struct WarpspecModelV1 {{
    pub abi_version: u32,
    pub w: usize,
    pub slots: usize,
    pub mask_words: usize,
    pub fam: usize,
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
    pub enabled_batch: extern "C" fn(states: *const u64, count: usize, out_masks: *mut u64),
    pub build_enabled_actions_cb: extern "C" fn(
        state: *const u64,
        cb_ctx: *mut c_void,
        cb: extern "C" fn(
            ctx: *mut c_void,
            slot_k: u32,
            iter_idx: u32,
            raw_r: u32,
            fp: u64,
            next_state: *const u64,
        ),
    ),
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

#[inline(never)]
fn inv_one(s: &model::State) -> u32 {{
    model::invariants_hold(s, &model::Params)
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
            *out_codes.add(i) = inv_one(&s);
        }}
    }}
}}

extern "C" fn abi_invariants_first_failure(states: *const u64, count: usize) -> u32 {{
    let mut inv = 0u32;
    for i in 0..count {{
        unsafe {{
            let s = model::load(states.add(i * model::W));
            let c = inv_one(&s);
            if c != 0 {{
                inv = first_failure(inv, c);
            }}
        }}
    }}
    inv
}}

extern "C" fn abi_enabled_batch(states: *const u64, count: usize, out_masks: *mut u64) {{
    for i in 0..count {{
        unsafe {{
            let s = model::load(states.add(i * model::W));
            let m = model::enabled(&s);
            for w in 0..model::MASK_WORDS {{
                *out_masks.add(i * model::MASK_WORDS + w) = m[w];
            }}
        }}
    }}
}}

extern "C" fn abi_build_enabled_actions_cb(
    state: *const u64,
    cb_ctx: *mut c_void,
    cb: extern "C" fn(
        ctx: *mut c_void,
        slot_k: u32,
        iter_idx: u32,
        raw_r: u32,
        fp: u64,
        next_state: *const u64,
    ),
) {{
{build_actions_body}
}}

/// Unified sink supporting both flat buffer and callback emission behind a SINGLE
/// `model::successors` monomorphization.
struct UnifiedSink {{
    out_fps: *mut u64,
    out_states: *mut u64,
    out_cap: usize,
    cb_ctx: *mut c_void,
    emit_cb: Option<extern "C" fn(ctx: *mut c_void, fp: u64, state_words: *const u64)>,
    emitted: usize,
    gen_all: u64,
    gen_in: u64,
    overflow: u8,
    buf_full: bool,
}}

impl model::Sink for UnifiedSink {{
    #[inline(always)]
    fn generated(&mut self) {{
        self.gen_all += 1;
    }}
    #[inline(always)]
    fn emit(&mut self, s: &model::State) {{
        self.gen_in += 1;
        if let Some(cb) = self.emit_cb {{
            let fp = model::fingerprint(s);
            cb(self.cb_ctx, fp, s.as_ptr());
            self.emitted += 1;
        }} else if self.emitted < self.out_cap {{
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

#[inline(never)]
fn expand_one(s: model::State, sink: &mut UnifiedSink) -> u32 {{
    {expand_call}
}}

extern "C" fn abi_expand_batch_cb(
    states: *const u64,
    count: usize,
    _inline: bool,
    cb_ctx: *mut c_void,
    emit_cb: extern "C" fn(ctx: *mut c_void, fp: u64, state_words: *const u64),
    stats: *mut ExpandBatchStats,
) {{
    let mut sink = UnifiedSink {{
        out_fps: core::ptr::null_mut(),
        out_states: core::ptr::null_mut(),
        out_cap: 0,
        cb_ctx,
        emit_cb: Some(emit_cb),
        emitted: 0,
        gen_all: 0,
        gen_in: 0,
        overflow: 0,
        buf_full: false,
    }};
    let mut deadlock = 0u8;
    for i in 0..count {{
        let s = unsafe {{ model::load(states.add(i * model::W)) }};
        let n = expand_one(s, &mut sink);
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

extern "C" fn abi_expand_batch_flat(
    states: *const u64,
    count: usize,
    _inline: bool,
    out_fps: *mut u64,
    out_states: *mut u64,
    out_cap: usize,
    stats: *mut ExpandBatchStats,
) {{
    let mut sink = UnifiedSink {{
        out_fps,
        out_states,
        out_cap,
        cb_ctx: core::ptr::null_mut(),
        emit_cb: None,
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
        let n = expand_one(s, &mut sink);
        if sink.buf_full {{
            sink.emitted = prev_emitted;
            sink.gen_all = prev_gen_all;
            sink.gen_in = prev_gen_in;
            sink.overflow = prev_ovf;
            if consumed == 0 {{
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

static MODEL_V1: WarpspecModelV1 = WarpspecModelV1 {{
    abi_version: {ABI_VERSION},
    w: model::W,
    slots: model::SLOTS,
    mask_words: model::MASK_WORDS,
    fam: {fam_const},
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
    enabled_batch: abi_enabled_batch,
    build_enabled_actions_cb: abi_build_enabled_actions_cb,
    expand_batch_cb: abi_expand_batch_cb,
    expand_batch_flat: abi_expand_batch_flat,
    digest_words: abi_digest_words,
}};

#[unsafe(no_mangle)]
pub extern "C" fn warpspec_model_v1() -> *const WarpspecModelV1 {{
    &MODEL_V1
}}
"##
    )
}

/// Generates the lazy counterexample-trace wrapper compiled into `libtrace.dylib` ONLY when a
/// failure trace is rendered (or prebuilt by `metal-build --check verdicts`).
fn generate_trace_wrapper_source(model_path: &Path) -> String {
    let model_str = model_path.to_str().expect("utf-8 model path");
    format!(
        r##"#![allow(dead_code, unused_variables, clippy::all)]

use std::ffi::c_void;

#[path = {model_str:?}]
mod model;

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
pub struct WarpspecTraceV1 {{
    pub abi_version: u32,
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

unsafe impl Sync for WarpspecTraceV1 {{}}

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

static TRACE_V1: WarpspecTraceV1 = WarpspecTraceV1 {{
    abi_version: {ABI_VERSION},
    traced_successors: abi_traced_successors,
    visit_var: abi_visit_var,
    fmt_var: abi_fmt_var,
    fmt_state: abi_fmt_state,
}};

#[unsafe(no_mangle)]
pub extern "C" fn warpspec_trace_v1() -> *const WarpspecTraceV1 {{
    &TRACE_V1
}}
"##
    )
}
