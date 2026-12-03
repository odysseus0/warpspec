//! Counterexample trace reconstruction and rendering over the language-neutral `LoadedModel` ABI.
//!
//! Mirrors `host/src/trace.rs` exactly so counterexample traces on stderr (TLC format) and
//! stdout (JSON) match byte for byte.

use std::collections::HashSet;
use std::ffi::c_void;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};

use color_eyre::eyre::{Result, bail, eyre};
use serde_json::{Map, Value, json};

use crate::model_abi::{ExpandBatchStats, LoadedModel, TraceVisitorVtable};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Set,
    Seq,
    Rec,
    Fun,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Val {
    Int(i64),
    Bool(bool),
    Str(String),
    Model(String),
    Set(Vec<Val>),
    Seq(Vec<Val>),
    Rec(Vec<(String, Val)>),
    Fun(Vec<(Val, Val)>),
}

impl Val {
    pub fn to_json(&self) -> Value {
        match self {
            Val::Int(i) => json!(i),
            Val::Bool(b) => json!(b),
            Val::Str(s) | Val::Model(s) => json!(s),
            Val::Set(xs) | Val::Seq(xs) => Value::Array(xs.iter().map(Val::to_json).collect()),
            Val::Rec(fs) => {
                Value::Object(fs.iter().map(|(n, v)| (n.clone(), v.to_json())).collect())
            }
            Val::Fun(kv) => {
                let key = |k: &Val| match k {
                    Val::Int(i) => Some((0u8, i.to_string())),
                    Val::Bool(b) => Some((1u8, if *b { "TRUE" } else { "FALSE" }.to_string())),
                    Val::Str(s) => Some((2u8, s.clone())),
                    Val::Model(s) => Some((3u8, s.clone())),
                    _ => None,
                };
                let keyed: Option<Vec<(u8, String)>> = kv.iter().map(|(k, _)| key(k)).collect();
                let keys = keyed
                    .filter(|ks| ks.iter().all(|(c, _)| *c == ks[0].0))
                    .map(|ks| ks.into_iter().map(|(_, k)| k).collect::<Vec<_>>());
                match keys {
                    Some(keys) => Value::Object(
                        keys.into_iter()
                            .zip(kv)
                            .map(|(k, (_, v))| (k, v.to_json()))
                            .collect(),
                    ),
                    None => Value::Array(
                        kv.iter()
                            .map(|(k, v)| json!([k.to_json(), v.to_json()]))
                            .collect(),
                    ),
                }
            }
        }
    }
}

struct Frame {
    kind: Kind,
    items: Vec<Val>,
    fields: Vec<String>,
}

#[derive(Default)]
struct Builder {
    stack: Vec<Frame>,
    done: Option<Val>,
}

impl Builder {
    fn push(&mut self, v: Val) {
        match self.stack.last_mut() {
            Some(f) => f.items.push(v),
            None => self.done = Some(v),
        }
    }

    fn finish(self) -> Result<Val> {
        if !self.stack.is_empty() {
            bail!("decoder left {} values open", self.stack.len());
        }
        self.done.ok_or_else(|| eyre!("decoder produced no value"))
    }
}

extern "C" fn vis_int(ctx: *mut c_void, v: i64) {
    unsafe { (*(ctx as *mut Builder)).push(Val::Int(v)) };
}
extern "C" fn vis_bool(ctx: *mut c_void, v: bool) {
    unsafe { (*(ctx as *mut Builder)).push(Val::Bool(v)) };
}
extern "C" fn vis_string(ctx: *mut c_void, ptr: *const u8, len: usize) {
    let s = unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr, len)) };
    unsafe { (*(ctx as *mut Builder)).push(Val::Str(s.to_string())) };
}
extern "C" fn vis_model(ctx: *mut c_void, ptr: *const u8, len: usize) {
    let s = unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr, len)) };
    unsafe { (*(ctx as *mut Builder)).push(Val::Model(s.to_string())) };
}
extern "C" fn vis_open(ctx: *mut c_void, kind: u32) {
    let k = match kind {
        0 => Kind::Set,
        1 => Kind::Seq,
        2 => Kind::Rec,
        _ => Kind::Fun,
    };
    unsafe {
        (*(ctx as *mut Builder)).stack.push(Frame {
            kind: k,
            items: Vec::new(),
            fields: Vec::new(),
        });
    }
}
extern "C" fn vis_field(ctx: *mut c_void, ptr: *const u8, len: usize) {
    let s = unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr, len)) };
    let b = unsafe { &mut *(ctx as *mut Builder) };
    if let Some(f) = b.stack.last_mut() {
        f.fields.push(s.to_string());
    }
}
extern "C" fn vis_close(ctx: *mut c_void) {
    let b = unsafe { &mut *(ctx as *mut Builder) };
    let Some(f) = b.stack.pop() else { return };
    let v = match f.kind {
        Kind::Set => Val::Set(f.items),
        Kind::Seq => Val::Seq(f.items),
        Kind::Rec => Val::Rec(f.fields.into_iter().zip(f.items).collect()),
        Kind::Fun => {
            let mut it = f.items.into_iter();
            let mut kv = Vec::new();
            while let (Some(k), Some(v)) = (it.next(), it.next()) {
                kv.push((k, v));
            }
            Val::Fun(kv)
        }
    };
    b.push(v);
}

static VISITOR_VTABLE: TraceVisitorVtable = TraceVisitorVtable {
    int: vis_int,
    boolean: vis_bool,
    string: vis_string,
    model_value: vis_model,
    open: vis_open,
    field: vis_field,
    close: vis_close,
};

extern "C" fn write_string_cb(ctx: *mut c_void, ptr: *const u8, len: usize) -> bool {
    let out = unsafe { &mut *(ctx as *mut String) };
    let s = unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr, len)) };
    out.push_str(s);
    true
}

fn decode_var(model: &LoadedModel, state: &[u64], var_idx: usize) -> Result<Val> {
    let mut b = Builder::default();
    let tabi = model.trace_abi()?;
    (tabi.visit_var)(
        state.as_ptr(),
        var_idx,
        &mut b as *mut Builder as *mut c_void,
        &VISITOR_VTABLE,
    );
    b.finish()
}

fn fmt_var(model: &LoadedModel, state: &[u64], var_idx: usize) -> Result<String> {
    let mut out = String::new();
    let tabi = model.trace_abi()?;
    let ok = (tabi.fmt_var)(
        state.as_ptr(),
        var_idx,
        &mut out as *mut String as *mut c_void,
        write_string_cb,
    );
    if !ok {
        bail!("fmt_var failed");
    }
    Ok(out)
}

fn fmt_state(model: &LoadedModel, state: &[u64]) -> Result<String> {
    let mut out = String::new();
    let tabi = model.trace_abi()?;
    let ok = (tabi.fmt_state)(
        state.as_ptr(),
        &mut out as *mut String as *mut c_void,
        write_string_cb,
    );
    if !ok {
        bail!("fmt_state failed");
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InvFailure {
    Violated(String),
    EvalError(String),
    Overflow(String),
}

impl InvFailure {
    pub fn parse(model: &LoadedModel, code: u32) -> Result<Self> {
        let a = model.abi();
        let inv_names = model.inv_names();
        let i = code & !(a.inv_eval_error | a.inv_overflow);
        let name = (i as usize)
            .checked_sub(1)
            .and_then(|idx| inv_names.get(idx).copied())
            .ok_or_else(|| eyre!("invariant code {code:#x} names none of {} invariants", inv_names.len()))?
            .to_string();
        Ok(if code & a.inv_overflow != 0 {
            Self::Overflow(name)
        } else if code & a.inv_eval_error != 0 {
            Self::EvalError(name)
        } else {
            Self::Violated(name)
        })
    }
}

impl std::fmt::Display for InvFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Violated(n) => write!(f, "invariant violated: {n}"),
            Self::EvalError(n) => write!(f, "error evaluating invariant {n}"),
            Self::Overflow(n) => write!(f, "encoding overflow in invariant {n}"),
        }
    }
}

#[derive(Default)]
struct FpHasher(u64);

impl Hasher for FpHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("only u64 fingerprints are hashed");
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = x;
    }
}

type FpSet = HashSet<u64, BuildHasherDefault<FpHasher>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Invariant(u32),
    Deadlock,
}

#[derive(Debug)]
pub struct TracePath {
    pub target: Target,
    pub states: Vec<Vec<u64>>,
    pub slots: Vec<u32>,
}

#[derive(Debug)]
pub struct Rendered {
    pub text: String,
    pub json: Value,
}

struct ChunkOut {
    kids: Vec<(Vec<u64>, u64, u32, usize)>,
    dead: Option<usize>,
}

const CHUNK: usize = 1024;

struct Expanded {
    chunks: Vec<ChunkOut>,
    full: bool,
}

struct EmitCollect {
    w: usize,
    items: Vec<(Vec<u64>, u64)>,
}

extern "C" fn collect_cb(ctx: *mut c_void, fp: u64, state_words: *const u64) {
    let col = unsafe { &mut *(ctx as *mut EmitCollect) };
    let sl = unsafe { std::slice::from_raw_parts(state_words, col.w) };
    col.items.push((sl.to_vec(), fp));
}

fn expand_level(
    model: &LoadedModel,
    level: &[(Vec<u64>, usize)],
    seen: &FpSet,
    threads: usize,
    cap: usize,
    dead: bool,
) -> Expanded {
    let w = model.w();
    let check_deadlock = model.abi().check_deadlock;
    let n = level.len().div_ceil(CHUNK);
    let idx = AtomicUsize::new(0);
    let held = AtomicUsize::new(0);
    let mut outs: Vec<(usize, ChunkOut)> = std::thread::scope(|sc| {
        let handles: Vec<_> = (0..threads.clamp(1, n.max(1)))
            .map(|_| {
                sc.spawn(|| {
                    let mut mine = Vec::new();
                    let mut col = EmitCollect { w, items: Vec::new() };
                    loop {
                        let c = idx.fetch_add(1, Ordering::Relaxed);
                        let full = held.load(Ordering::Relaxed) > cap;
                        if c >= n || (full && !dead) {
                            break;
                        }
                        let mut out = ChunkOut { kids: Vec::new(), dead: None };
                        for (i, (s, _)) in level.iter().enumerate().skip(c * CHUNK).take(CHUNK) {
                            col.items.clear();
                            let mut stats = ExpandBatchStats::default();
                            (model.abi().expand_batch_cb)(
                                s.as_ptr(),
                                1,
                                false,
                                &mut col as *mut EmitCollect as *mut c_void,
                                collect_cb,
                                &mut stats,
                            );
                            if stats.deadlock != 0 && check_deadlock && out.dead.is_none() {
                                out.dead = Some(i);
                            }
                            if !full {
                                for (t, fp) in col.items.drain(..) {
                                    if !seen.contains(&fp) {
                                        let code = model.invariants_one(&t);
                                        out.kids.push((t, fp, code, i));
                                    }
                                }
                            }
                        }
                        held.fetch_add(out.kids.len(), Ordering::Relaxed);
                        mine.push((c, out));
                    }
                    mine
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("trace worker panicked"))
            .collect()
    });
    outs.sort_by_key(|(c, _)| *c);
    Expanded {
        chunks: outs.into_iter().map(|(_, o)| o).collect(),
        full: held.into_inner() > cap,
    }
}

fn slot_between(model: &LoadedModel, from: &[u64], to: &[u64]) -> Result<Option<u32>> {
    struct Ctx<'a> {
        to: &'a [u64],
        slot: Option<u32>,
    }
    extern "C" fn cb(ctx: *mut c_void, slot: u32, succ: *const u64) {
        let c = unsafe { &mut *(ctx as *mut Ctx) };
        if c.slot.is_none() {
            let sl = unsafe { std::slice::from_raw_parts(succ, c.to.len()) };
            if sl == c.to {
                c.slot = Some(slot);
            }
        }
    }
    let tabi = model.trace_abi()?;
    let mut ctx = Ctx { to, slot: None };
    (tabi.traced_successors)(from.as_ptr(), &mut ctx as *mut Ctx as *mut c_void, cb);
    Ok(ctx.slot)
}

pub fn reconstruct(
    model: &LoadedModel,
    target: Target,
    threads: usize,
    limit: u64,
) -> Result<TracePath> {
    let hit = |code: u32| matches!(target, Target::Invariant(want) if code == want);
    let over = || eyre!("the trace search passed --trace-limit ({limit} states)");
    let cap = usize::try_from(limit).unwrap_or(usize::MAX);
    let w = model.w();

    let mut seen = FpSet::default();
    let mut levels: Vec<Vec<(Vec<u64>, usize)>> = Vec::new();
    let mut first = Vec::new();
    let mut bad = None;

    for chunk in model.init_words().chunks_exact(w) {
        let fp = model.fingerprint_one(chunk);
        if seen.insert(fp) {
            if bad.is_none() && hit(model.invariants_one(chunk)) {
                bad = Some(first.len());
            }
            first.push((chunk.to_vec(), usize::MAX));
        }
    }

    levels.push(first);
    let mut total = levels[0].len() as u64;
    if total > limit {
        return Err(over());
    }

    let end = loop {
        let d = levels.len() - 1;
        if let Some(i) = bad {
            break (d, i);
        }
        if levels[d].is_empty() {
            bail!("the trace search explored {total} states without reaching the failure the run reported");
        }
        let deadlock = target == Target::Deadlock;
        let level = expand_level(model, &levels[d], &seen, threads, cap, deadlock);
        if let (true, Some(i)) = (deadlock, level.chunks.iter().find_map(|o| o.dead)) {
            break (d, i);
        }
        if level.full {
            return Err(over());
        }
        let mut next = Vec::new();
        for o in level.chunks {
            for (t, fp, code, parent) in o.kids {
                if seen.insert(fp) {
                    if bad.is_none() && hit(code) {
                        bad = Some(next.len());
                    }
                    next.push((t, parent));
                }
            }
        }
        total += next.len() as u64;
        if total > limit {
            return Err(over());
        }
        levels.push(next);
    };

    let (mut d, mut i) = end;
    let mut states = vec![levels[d][i].0.clone()];
    while d > 0 {
        i = levels[d][i].1;
        d -= 1;
        states.push(levels[d][i].0.clone());
    }
    states.reverse();

    let mut slots = Vec::with_capacity(states.len().saturating_sub(1));
    for (j, win) in states.windows(2).enumerate() {
        slots.push(
            slot_between(model, &win[0], &win[1])?
                .ok_or_else(|| eyre!("no slot builds trace state {} from state {}", j + 2, j + 1))?,
        );
    }

    Ok(TracePath { target, states, slots })
}

pub fn render(model: &LoadedModel, path: &TracePath, inv: Option<&InvFailure>) -> Result<Rendered> {
    let slot_names = model.slot_names();
    let var_names = model.var_names();
    let action = |i: usize| -> &str {
        match i {
            0 => "Initial predicate",
            _ => slot_names
                .get(path.slots[i - 1] as usize)
                .copied()
                .unwrap_or("Next"),
        }
    };

    let (kind, name, head) = match (path.target, inv) {
        (Target::Deadlock, _) => ("deadlock", None, "Error: Deadlock reached.".to_string()),
        (Target::Invariant(_), Some(InvFailure::Violated(n))) => (
            "invariant",
            Some(n.as_str()),
            format!("Error: Invariant {n} is violated"),
        ),
        (Target::Invariant(_), Some(InvFailure::EvalError(n))) => (
            "invariant evaluation error",
            Some(n.as_str()),
            format!("Error: Evaluating invariant {n} failed"),
        ),
        (Target::Invariant(_), Some(InvFailure::Overflow(n))) => (
            "invariant encoding overflow",
            Some(n.as_str()),
            format!("Error: Encoding overflow evaluating invariant {n}"),
        ),
        (Target::Invariant(c), None) => bail!("invariant code {c:#x} with no failure to name"),
    };

    let mut text = head;
    let mut steps = Vec::new();
    for (i, s) in path.states.iter().enumerate() {
        let state = fmt_state(model, s)?;
        if matches!(inv, Some(InvFailure::Violated(_))) && path.states.len() == 1 {
            text.push_str(" by the initial state:\n");
        } else {
            if i == 0 {
                text.push_str(if matches!(path.target, Target::Deadlock) { "\n" } else { ".\n" });
                text.push_str("Error: The behavior up to this point is:\n");
            }
            text.push_str(&format!("State {}: <{}>\n", i + 1, action(i)));
        }
        text.push_str(&state);
        text.push_str("\n\n");

        let (mut vars, mut tla) = (Map::new(), Map::new());
        for (vi, vname) in var_names.iter().enumerate() {
            vars.insert((*vname).to_string(), decode_var(model, s, vi)?.to_json());
            tla.insert((*vname).to_string(), Value::String(fmt_var(model, s, vi)?));
        }
        let mut step = json!({
            "state": i + 1,
            "action": action(i),
            "vars": Value::Object(vars),
            "tla": Value::Object(tla),
        });
        if let Some(j) = i.checked_sub(1) {
            step["slot"] = json!(path.slots[j]);
        }
        steps.push(step);
    }

    Ok(Rendered {
        text,
        json: json!({
            "violation": { "kind": kind, "name": name },
            "trace": steps,
        }),
    })
}
