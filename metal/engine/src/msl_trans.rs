//! `syn`-based Rust-to-MSL translator for generated warpspec state machines.
//!
//! Strict-subset translator:
//! - Accepts ONLY the generated `no_std` state-machine subset (`W`, `SLOTS`, `MASK_WORDS`, `FAM`,
//!   `CHECK_DEADLOCK`, `enabled`, `build`, `cursor_done`, `constraint_holds`,
//!   `constraint_checks_hold`, `invariants_hold`, `fmix`, `SYM_*`, `sym_field`, `canon`,
//!   `fingerprint`) over `bool`, `u8`, `u32`, `i32`, `u64`, `i64`, `usize`, `State`, `Mask`,
//!   and `FamCursor`.
//! - Refuses any construct outside this subset with a descriptive error (unknown top-level items,
//!   floats, 128-bit ints, unknown types/identifiers/functions/methods/macros/operators, `unsafe`,
//!   `for` loops, closures, arbitrary `match` outside `build`, non-zero array repeats).
//! - Emits UB-free helpers for every integer case where Rust and C++/MSL differ:
//!   - Signed `+`, `-`, `*`, unary `-` wrap in two's complement via unsigned casts.
//!   - All shifts (`<<`, `>>`, `wrapping_shl`, `wrapping_shr`) mask shift widths modulo bit-width
//!     and implement signed shifts without C++ UB.
//!   - Signed `/`, `%`, `div_euclid`, `rem_euclid` match Rust exactly across negative operands
//!     and avoid UB on `INT_MIN / -1` or `/ 0`.
//! - Instruments static branches in translated functions for S4 coverage-first runtime checking
//!   while keeping inner symmetry loops (`sym_field`/`canon`) free of memory reads.

use std::collections::{HashMap, HashSet};
use std::fmt::Write;

use color_eyre::eyre::{Result, bail, eyre};
use syn::{
    BinOp, Block, Expr, ExprAssign, ExprBinary, ExprBlock, ExprBreak, ExprCall, ExprCast, ExprIf,
    ExprIndex, ExprLit, ExprLoop, ExprMatch, ExprMethodCall, ExprParen, ExprPath, ExprReference,
    ExprUnary, ExprWhile, File, FnArg, Item, ItemConst, ItemFn, Lit, Local, Pat, ReturnType, Stmt,
    Type, UnOp,
};

pub const MSL_TRANSLATOR_VERSION: &str = "msl-trans-v2.0";

/// Metadata for one static branch instrumented for S4 coverage-first verification.
#[derive(Clone, Debug)]
pub struct BranchInfo {
    pub id: u32,
    pub func: String,
    pub kind: &'static str,
}

#[derive(Clone, Copy, Debug)]
pub struct TranslateOpts {
    /// Emit `metal_expand_bench_kernel` (only needed for `metal-bench`; omitted for BFS/FP).
    pub include_bench: bool,
    /// Emit S3/S4 verification & GPU-digest kernels alongside `metal_expand_emit_kernel`.
    pub include_verify: bool,
}

impl Default for TranslateOpts {
    fn default() -> Self {
        Self {
            include_bench: false,
            include_verify: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TranslatedModel {
    pub msl: String,
    pub w: usize,
    pub slots: usize,
    pub mask_words: usize,
    pub fam: usize,
    pub branches: Vec<BranchInfo>,
    pub cov_points: usize,
    pub cov_words: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TyKind {
    Bool,
    U8,
    U32,
    I32,
    U64,
    I64,
    Usize,
    State,
    MaskArr,
    FamArr,
    Params,
}

impl TyKind {
    fn is_int(self) -> bool {
        matches!(
            self,
            TyKind::U8 | TyKind::U32 | TyKind::I32 | TyKind::U64 | TyKind::I64 | TyKind::Usize
        )
    }

    fn is_signed(self) -> bool {
        matches!(self, TyKind::I32 | TyKind::I64)
    }

    fn msl_name(self) -> Result<&'static str> {
        Ok(match self {
            TyKind::Bool => "bool",
            TyKind::U8 => "uint8_t",
            TyKind::U32 => "uint32_t",
            TyKind::I32 => "int32_t",
            TyKind::U64 => "uint64_t",
            TyKind::I64 => "int64_t",
            TyKind::Usize => "uint64_t",
            TyKind::State => "State",
            TyKind::MaskArr => "Mask",
            TyKind::FamArr => "FamCursor",
            TyKind::Params => bail!("Params type cannot be materialized as an MSL value"),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CovMode {
    /// No branch coverage recording (e.g. `fmix`, `fingerprint`, `invariants_hold`).
    None,
    /// Record branch outcomes against constant `cov_need` + `cov_hit` (and optional full bitmask).
    Direct,
    /// Record branch outcomes into a single register `sym_mask` (zero memory loads in `canon`/`sym_field`).
    SymMask,
}

struct ModelMeta {
    w: usize,
    slots: usize,
    mask_words: usize,
    fam: usize,
    check_deadlock: bool,
    inv_eval_error: u32,
    inv_overflow: u32,
    sym_keep_len: usize,
    has_canon: bool,
    has_residual: bool,
    has_residual_checks: bool,
}

struct Emitter {
    meta: ModelMeta,
    out: String,
    env: Vec<HashMap<String, TyKind>>,
    known_fns: HashSet<String>,
    tmp_counter: usize,
    cur_fn: String,
    cov_mode: CovMode,
    branches: Vec<BranchInfo>,
    sym_branch_ids: Vec<u32>,
}

const ALLOWED_CONSTS: &[&str] = &[
    "W",
    "SLOTS",
    "MASK_WORDS",
    "FAM",
    "CHECK_DEADLOCK",
    "INIT_GENERATED",
    "INIT",
    "INVARIANT_NAMES",
    "INV_EVAL_ERROR",
    "INV_OVERFLOW",
    "VAR_NAMES",
    "SLOT_NAMES",
    "BUILT",
    "CONSTRAINED",
    "DISABLED",
    "OVERFLOW",
    "SYM_KEEP",
    "SYM_START",
    "SYM_MOVES",
    "SYM_TAB",
];

const ALLOWED_FNS: &[&str] = &[
    "load",
    "store",
    "fmix",
    "sym_field",
    "canon",
    "fingerprint",
    "constraint_checks_hold",
    "constraint_holds",
    "invariants_hold",
    "cursor_done",
    "enabled",
    "build",
    "successors",
    "successors_inline",
    "slot_of",
];

impl Emitter {
    fn new(meta: ModelMeta, known_fns: HashSet<String>) -> Self {
        Self {
            meta,
            out: String::with_capacity(64 * 1024),
            env: vec![HashMap::new()],
            known_fns,
            tmp_counter: 0,
            cur_fn: String::new(),
            cov_mode: CovMode::None,
            branches: Vec::new(),
            sym_branch_ids: Vec::new(),
        }
    }

    fn push_scope(&mut self) {
        self.env.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.env.pop();
    }

    fn bind(&mut self, name: &str, ty: TyKind) {
        if let Some(top) = self.env.last_mut() {
            top.insert(name.to_string(), ty);
        }
    }

    fn lookup(&self, name: &str) -> Result<TyKind> {
        for scope in self.env.iter().rev() {
            if let Some(&ty) = scope.get(name) {
                return Ok(ty);
            }
        }
        Ok(match name {
            "BUILT" | "CONSTRAINED" | "DISABLED" | "OVERFLOW" | "INV_EVAL_ERROR"
            | "INV_OVERFLOW" => TyKind::U32,
            "W" | "SLOTS" | "MASK_WORDS" | "FAM" => TyKind::Usize,
            "CHECK_DEADLOCK" => TyKind::Bool,
            "SYM_KEEP" | "SYM_TAB" | "SYM_START" | "SYM_MOVES" => TyKind::U64,
            other => bail!("unsupported/unknown identifier {other:?} in MSL translator"),
        })
    }

    fn fresh_tmp(&mut self, prefix: &str) -> String {
        let id = self.tmp_counter;
        self.tmp_counter += 1;
        format!("_{prefix}_{id}")
    }

    fn alloc_branch(&mut self, kind: &'static str) -> u32 {
        let id = self.branches.len() as u32;
        self.branches.push(BranchInfo {
            id,
            func: self.cur_fn.clone(),
            kind,
        });
        id
    }

    fn wrap_cond_cov(&mut self, cond_msl: String, kind: &'static str) -> String {
        match self.cov_mode {
            CovMode::None => cond_msl,
            CovMode::Direct => {
                let bid = self.alloc_branch(kind);
                let pt_t = self.meta.slots as u32 + bid * 2;
                format!("ws_cov_br(({cond_msl}), {pt_t}u, _cov)")
            }
            CovMode::SymMask => {
                let sym_idx = self.sym_branch_ids.len() as u32;
                if sym_idx < 16 {
                    let bid = self.alloc_branch(kind);
                    self.sym_branch_ids.push(bid);
                    format!("ws_sym_br(({cond_msl}), {sym_idx}u, _sym_br)")
                } else {
                    cond_msl
                }
            }
        }
    }

    fn parse_ty(&self, ty: &Type) -> Result<TyKind> {
        match ty {
            Type::Path(tp) => {
                if tp.qself.is_some() || tp.path.segments.len() != 1 {
                    bail!("unsupported qualified/path type in MSL translator");
                }
                let seg = &tp.path.segments[0];
                if !seg.arguments.is_empty() {
                    bail!("unsupported generic type argument on {}", seg.ident);
                }
                let name = seg.ident.to_string();
                match name.as_str() {
                    "bool" => Ok(TyKind::Bool),
                    "u8" => Ok(TyKind::U8),
                    "u32" => Ok(TyKind::U32),
                    "i32" => Ok(TyKind::I32),
                    "u64" => Ok(TyKind::U64),
                    "i64" => Ok(TyKind::I64),
                    "usize" => Ok(TyKind::Usize),
                    "State" => Ok(TyKind::State),
                    "Params" => Ok(TyKind::Params),
                    other => bail!("unsupported type {other:?} in MSL translator"),
                }
            }
            Type::Reference(r) => self.parse_ty(&r.elem),
            Type::Array(arr) => {
                let elem_ty = self.parse_ty(&arr.elem)?;
                if elem_ty != TyKind::U64 {
                    bail!("unsupported array element type {:?} in MSL translator", elem_ty);
                }
                let len_str = expr_to_simple_str(&arr.len);
                match len_str.as_str() {
                    "MASK_WORDS" => Ok(TyKind::MaskArr),
                    "FAM" => Ok(TyKind::FamArr),
                    "W" => Ok(TyKind::State),
                    other => bail!("unsupported array length {other:?} in MSL translator"),
                }
            }
            other => bail!(
                "unsupported type syntax in MSL translator: {:?}",
                std::mem::discriminant(other)
            ),
        }
    }

    fn infer_expr_ty(&self, expr: &Expr) -> Result<TyKind> {
        match expr {
            Expr::Paren(p) => self.infer_expr_ty(&p.expr),
            Expr::Group(g) => self.infer_expr_ty(&g.expr),
            Expr::Macro(em) => {
                let mname = em
                    .mac
                    .path
                    .segments
                    .last()
                    .map(|s| s.ident.to_string())
                    .unwrap_or_default();
                if mname == "matches" {
                    Ok(TyKind::Bool)
                } else {
                    bail!("unsupported macro {mname}! in MSL translator")
                }
            }
            Expr::Lit(ExprLit { lit, .. }) => match lit {
                Lit::Bool(_) => Ok(TyKind::Bool),
                Lit::Int(li) => match li.suffix() {
                    "u8" => Ok(TyKind::U8),
                    "u32" => Ok(TyKind::U32),
                    "i32" => Ok(TyKind::I32),
                    "u64" => Ok(TyKind::U64),
                    "i64" => Ok(TyKind::I64),
                    "usize" => Ok(TyKind::Usize),
                    "" => Ok(TyKind::I64),
                    other => bail!("unsupported integer literal suffix {other:?}"),
                },
                other => bail!("unsupported literal kind {:?}", std::mem::discriminant(other)),
            },
            Expr::Path(p) => {
                let segs: Vec<String> = p.path.segments.iter().map(|s| s.ident.to_string()).collect();
                if segs.len() == 2 && (segs[1] == "MAX" || segs[1] == "MIN") {
                    return match segs[0].as_str() {
                        "u8" => Ok(TyKind::U8),
                        "u32" => Ok(TyKind::U32),
                        "i32" => Ok(TyKind::I32),
                        "u64" => Ok(TyKind::U64),
                        "i64" => Ok(TyKind::I64),
                        other => bail!("unsupported {}::{} in MSL translator", other, segs[1]),
                    };
                }
                if segs.len() == 1 {
                    self.lookup(&segs[0])
                } else {
                    bail!("unsupported path expression {}", segs.join("::"))
                }
            }
            Expr::Cast(c) => self.parse_ty(&c.ty),
            Expr::Unary(u) => match u.op {
                UnOp::Not(_) => {
                    let inner = self.infer_expr_ty(&u.expr)?;
                    Ok(inner)
                }
                UnOp::Neg(_) => {
                    let inner = self.infer_expr_ty(&u.expr)?;
                    if inner.is_signed() {
                        Ok(inner)
                    } else {
                        Ok(TyKind::I64)
                    }
                }
                UnOp::Deref(_) => self.infer_expr_ty(&u.expr),
                _ => bail!("unsupported unary operator in MSL translator"),
            },
            Expr::Binary(b) => match b.op {
                BinOp::Eq(_)
                | BinOp::Ne(_)
                | BinOp::Lt(_)
                | BinOp::Le(_)
                | BinOp::Gt(_)
                | BinOp::Ge(_)
                | BinOp::And(_)
                | BinOp::Or(_) => Ok(TyKind::Bool),
                BinOp::BitAnd(_) | BinOp::BitOr(_) | BinOp::BitXor(_) => {
                    let lt = self.infer_expr_ty(&b.left)?;
                    if lt == TyKind::Bool {
                        Ok(TyKind::Bool)
                    } else {
                        Ok(lt)
                    }
                }
                _ => self.infer_expr_ty(&b.left),
            },
            Expr::If(eif) => {
                if let Some(Stmt::Expr(e, None)) = eif.then_branch.stmts.last() {
                    self.infer_expr_ty(e)
                } else {
                    bail!("non-expression if used in value position")
                }
            }
            Expr::MethodCall(mc) => match mc.method.to_string().as_str() {
                "count_ones" | "trailing_zeros" | "leading_zeros" => Ok(TyKind::U32),
                "len" => Ok(TyKind::Usize),
                "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "wrapping_shl"
                | "wrapping_shr" | "div_euclid" | "rem_euclid" | "abs" | "max" => {
                    self.infer_expr_ty(&mc.receiver)
                }
                other => bail!("unsupported method call .{other}() in MSL translator"),
            },
            Expr::Call(c) => {
                let name = expr_to_simple_str(&c.func);
                match name.as_str() {
                    "fmix" | "sym_field" | "fingerprint" => Ok(TyKind::U64),
                    "canon" => Ok(TyKind::State),
                    "constraint_holds" | "constraint_checks_hold" | "cursor_done" => {
                        Ok(TyKind::Bool)
                    }
                    "invariants_hold" | "build" => Ok(TyKind::U32),
                    "enabled" => Ok(TyKind::MaskArr),
                    other => bail!("unsupported function call {other}() in MSL translator"),
                }
            }
            Expr::Index(idx) => {
                let base = expr_to_simple_str(&idx.expr);
                if base == "SYM_START" {
                    Ok(TyKind::U32)
                } else {
                    Ok(TyKind::U64)
                }
            }
            Expr::Reference(r) => self.infer_expr_ty(&r.expr),
            Expr::Repeat(rep) => {
                let ls = expr_to_simple_str(&rep.len);
                match ls.as_str() {
                    "W" => Ok(TyKind::State),
                    "MASK_WORDS" => Ok(TyKind::MaskArr),
                    "FAM" => Ok(TyKind::FamArr),
                    other => bail!("unsupported array repeat length {other:?}"),
                }
            }
            Expr::Block(b) => {
                if let Some(Stmt::Expr(e, None)) = b.block.stmts.last() {
                    self.infer_expr_ty(e)
                } else {
                    bail!("block expression without tail value")
                }
            }
            other => bail!(
                "unsupported expression in MSL translator: {:?}",
                std::mem::discriminant(other)
            ),
        }
    }

    fn emit_expr(&mut self, expr: &Expr, expected: Option<TyKind>) -> Result<String> {
        match expr {
            Expr::Paren(ExprParen { expr, .. }) => {
                Ok(format!("({})", self.emit_expr(expr, expected)?))
            }
            Expr::Group(g) => self.emit_expr(&g.expr, expected),
            Expr::Reference(ExprReference { expr, .. }) => self.emit_expr(expr, expected),
            Expr::Lit(ExprLit { lit, .. }) => self.emit_lit(lit, expected),
            Expr::Path(ExprPath { path, .. }) => {
                let segs: Vec<String> = path.segments.iter().map(|s| s.ident.to_string()).collect();
                if segs.len() == 2 && segs[1] == "MAX" {
                    return Ok(match segs[0].as_str() {
                        "u8" => "uint8_t(0xFFu)".into(),
                        "u32" => "0xFFFFFFFFu".into(),
                        "i32" => "2147483647".into(),
                        "u64" => "0xFFFFFFFFFFFFFFFFULL".into(),
                        "i64" => "9223372036854775807LL".into(),
                        other => bail!("unsupported ::MAX on {other}"),
                    });
                }
                if segs.len() == 2 && segs[1] == "MIN" {
                    return Ok(match segs[0].as_str() {
                        "i32" => "(-2147483647 - 1)".into(),
                        "i64" => "(-9223372036854775807LL - 1LL)".into(),
                        other => bail!("unsupported ::MIN on {other}"),
                    });
                }
                if segs.len() == 1 {
                    let _ = self.lookup(&segs[0])?;
                    Ok(segs[0].clone())
                } else {
                    bail!("unsupported path expression: {}", segs.join("::"))
                }
            }
            Expr::Unary(ExprUnary { op, expr, .. }) => match op {
                UnOp::Deref(_) => self.emit_expr(expr, expected),
                UnOp::Neg(_) => {
                    if let Expr::Lit(ExprLit { lit: Lit::Int(li), .. }) = &**expr {
                        if li.base10_digits() == "9223372036854775808" {
                            return Ok("(-9223372036854775807LL - 1LL)".into());
                        }
                        if li.base10_digits() == "2147483648"
                            && (li.suffix() == "i32" || expected == Some(TyKind::I32))
                        {
                            return Ok("(-2147483647 - 1)".into());
                        }
                    }
                    let inner_ty = self.infer_expr_ty(expr)?;
                    let ty = if inner_ty.is_signed() {
                        inner_ty
                    } else {
                        expected.filter(|t| t.is_signed()).unwrap_or(TyKind::I64)
                    };
                    let inner = self.emit_expr(expr, Some(ty))?;
                    match ty {
                        TyKind::I32 => Ok(format!("ws_neg_i32({inner})")),
                        TyKind::I64 => Ok(format!("ws_neg_i64({inner})")),
                        _ => bail!("unary negation on non-signed type {:?}", ty),
                    }
                }
                UnOp::Not(_) => {
                    let inner_ty = self.infer_expr_ty(expr)?;
                    let is_bool = inner_ty == TyKind::Bool
                        || (expected == Some(TyKind::Bool) && !inner_ty.is_int());
                    if is_bool {
                        let inner = self.emit_expr(expr, Some(TyKind::Bool))?;
                        Ok(format!("(!({inner}))"))
                    } else {
                        let target = if inner_ty.is_int() {
                            Some(inner_ty)
                        } else {
                            expected.filter(|t| t.is_int()).or(Some(TyKind::U64))
                        };
                        let inner = self.emit_expr(expr, target)?;
                        Ok(format!("(~({inner}))"))
                    }
                }
                _ => bail!("unsupported unary op"),
            },
            Expr::Binary(ExprBinary { left, op, right, .. }) => {
                // Special case: lexicographical State comparison `t < m` in `canon`
                if matches!(op, BinOp::Lt(_))
                    && self.infer_expr_ty(left)? == TyKind::State
                    && self.infer_expr_ty(right)? == TyKind::State
                {
                    let l = self.emit_expr(left, Some(TyKind::State))?;
                    let r = self.emit_expr(right, Some(TyKind::State))?;
                    return Ok(format!("ws_state_lt({l}, {r})"));
                }

                let lt = self.infer_expr_ty(left)?;
                let rt = self.infer_expr_ty(right)?;
                let operand_hint = match op {
                    BinOp::And(_) | BinOp::Or(_) => Some(TyKind::Bool),
                    BinOp::BitAnd(_) | BinOp::BitOr(_) | BinOp::BitXor(_) => {
                        if lt == TyKind::Bool
                            || rt == TyKind::Bool
                            || expected == Some(TyKind::Bool)
                        {
                            Some(TyKind::Bool)
                        } else if lt.is_int() && !is_unsuffixed_int_lit(left) {
                            Some(lt)
                        } else if rt.is_int() && !is_unsuffixed_int_lit(right) {
                            Some(rt)
                        } else {
                            expected.or(Some(lt))
                        }
                    }
                    BinOp::Shl(_) | BinOp::Shr(_) | BinOp::ShlAssign(_) | BinOp::ShrAssign(_) => {
                        if lt.is_int() && !is_unsuffixed_int_lit(left) {
                            Some(lt)
                        } else {
                            expected.filter(|t| t.is_int()).or(Some(TyKind::U64))
                        }
                    }
                    BinOp::Eq(_)
                    | BinOp::Ne(_)
                    | BinOp::Lt(_)
                    | BinOp::Le(_)
                    | BinOp::Gt(_)
                    | BinOp::Ge(_) => {
                        if lt == TyKind::Bool || rt == TyKind::Bool {
                            Some(TyKind::Bool)
                        } else if lt.is_int() && !is_unsuffixed_int_lit(left) {
                            Some(lt)
                        } else if rt.is_int() && !is_unsuffixed_int_lit(right) {
                            Some(rt)
                        } else {
                            Some(lt)
                        }
                    }
                    _ => {
                        if lt.is_int() && !is_unsuffixed_int_lit(left) {
                            Some(lt)
                        } else if rt.is_int() && !is_unsuffixed_int_lit(right) {
                            Some(rt)
                        } else {
                            expected.filter(|t| t.is_int()).or(Some(TyKind::I64))
                        }
                    }
                };

                let l = self.emit_expr(left, operand_hint)?;
                let r_hint = if matches!(
                    op,
                    BinOp::Shl(_) | BinOp::Shr(_) | BinOp::ShlAssign(_) | BinOp::ShrAssign(_)
                ) {
                    Some(TyKind::U32)
                } else {
                    operand_hint
                };
                let r = self.emit_expr(right, r_hint)?;

                let eff_ty = operand_hint.unwrap_or(lt);

                // UB-free Rust-exact integer arithmetic, shifts, and division/remainder
                match op {
                    BinOp::Add(_) if eff_ty == TyKind::I64 => {
                        return Ok(format!("ws_add_i64({l}, {r})"));
                    }
                    BinOp::Add(_) if eff_ty == TyKind::I32 => {
                        return Ok(format!("ws_add_i32({l}, {r})"));
                    }
                    BinOp::Sub(_) if eff_ty == TyKind::I64 => {
                        return Ok(format!("ws_sub_i64({l}, {r})"));
                    }
                    BinOp::Sub(_) if eff_ty == TyKind::I32 => {
                        return Ok(format!("ws_sub_i32({l}, {r})"));
                    }
                    BinOp::Mul(_) if eff_ty == TyKind::I64 => {
                        return Ok(format!("ws_mul_i64({l}, {r})"));
                    }
                    BinOp::Mul(_) if eff_ty == TyKind::I32 => {
                        return Ok(format!("ws_mul_i32({l}, {r})"));
                    }
                    BinOp::AddAssign(_) if eff_ty == TyKind::I64 => {
                        return Ok(format!("{l} = ws_add_i64({l}, {r})"));
                    }
                    BinOp::AddAssign(_) if eff_ty == TyKind::I32 => {
                        return Ok(format!("{l} = ws_add_i32({l}, {r})"));
                    }
                    BinOp::SubAssign(_) if eff_ty == TyKind::I64 => {
                        return Ok(format!("{l} = ws_sub_i64({l}, {r})"));
                    }
                    BinOp::SubAssign(_) if eff_ty == TyKind::I32 => {
                        return Ok(format!("{l} = ws_sub_i32({l}, {r})"));
                    }
                    BinOp::MulAssign(_) if eff_ty == TyKind::I64 => {
                        return Ok(format!("{l} = ws_mul_i64({l}, {r})"));
                    }
                    BinOp::MulAssign(_) if eff_ty == TyKind::I32 => {
                        return Ok(format!("{l} = ws_mul_i32({l}, {r})"));
                    }
                    BinOp::Div(_) => {
                        return Ok(match eff_ty {
                            TyKind::I64 => format!("ws_div_i64({l}, {r})"),
                            TyKind::I32 => format!("ws_div_i32({l}, {r})"),
                            TyKind::U64 | TyKind::Usize => format!("ws_div_u64({l}, {r})"),
                            TyKind::U32 | TyKind::U8 => format!("ws_div_u32({l}, {r})"),
                            _ => bail!("division on unsupported type {:?}", eff_ty),
                        });
                    }
                    BinOp::Rem(_) => {
                        return Ok(match eff_ty {
                            TyKind::I64 => format!("ws_rem_i64({l}, {r})"),
                            TyKind::I32 => format!("ws_rem_i32({l}, {r})"),
                            TyKind::U64 | TyKind::Usize => format!("ws_rem_u64({l}, {r})"),
                            TyKind::U32 | TyKind::U8 => format!("ws_rem_u32({l}, {r})"),
                            _ => bail!("remainder on unsupported type {:?}", eff_ty),
                        });
                    }
                    BinOp::Shl(_) => {
                        return Ok(emit_shift_call("shl", eff_ty, &l, &r)?);
                    }
                    BinOp::Shr(_) => {
                        return Ok(emit_shift_call("shr", eff_ty, &l, &r)?);
                    }
                    BinOp::ShlAssign(_) => {
                        let rhs = emit_shift_call("shl", eff_ty, &l, &r)?;
                        return Ok(format!("{l} = {rhs}"));
                    }
                    BinOp::ShrAssign(_) => {
                        let rhs = emit_shift_call("shr", eff_ty, &l, &r)?;
                        return Ok(format!("{l} = {rhs}"));
                    }
                    _ => {}
                }

                let op_str = match op {
                    BinOp::Add(_) => "+",
                    BinOp::Sub(_) => "-",
                    BinOp::Mul(_) => "*",
                    BinOp::And(_) => "&&",
                    BinOp::Or(_) => "||",
                    BinOp::BitXor(_) => "^",
                    BinOp::BitAnd(_) => "&",
                    BinOp::BitOr(_) => "|",
                    BinOp::Eq(_) => "==",
                    BinOp::Ne(_) => "!=",
                    BinOp::Lt(_) => "<",
                    BinOp::Le(_) => "<=",
                    BinOp::Gt(_) => ">",
                    BinOp::Ge(_) => ">=",
                    BinOp::AddAssign(_) => "+=",
                    BinOp::SubAssign(_) => "-=",
                    BinOp::MulAssign(_) => "*=",
                    BinOp::BitXorAssign(_) => "^=",
                    BinOp::BitAndAssign(_) => "&=",
                    BinOp::BitOrAssign(_) => "|=",
                    _ => bail!("unsupported binary op in MSL translator"),
                };
                if operand_hint == Some(TyKind::Bool)
                    && matches!(op, BinOp::BitAnd(_) | BinOp::BitOr(_) | BinOp::BitXor(_))
                {
                    Ok(format!("bool(uint32_t({l}) {op_str} uint32_t({r}))"))
                } else {
                    Ok(format!("({l} {op_str} {r})"))
                }
            }
            Expr::Cast(ExprCast { expr, ty, .. }) => {
                let dst = self.parse_ty(ty)?;
                let src = self.emit_expr(expr, None)?;
                Ok(format!("{}({src})", dst.msl_name()?))
            }
            Expr::Index(ExprIndex { expr, index, .. }) => {
                let base_ty = self.infer_expr_ty(expr)?;
                let base = self.emit_expr(expr, None)?;
                let idx = self.emit_expr(index, Some(TyKind::U32))?;
                match base_ty {
                    TyKind::State | TyKind::MaskArr | TyKind::FamArr => {
                        Ok(format!("{base}.w[{idx}]"))
                    }
                    _ => Ok(format!("{base}[{idx}]")),
                }
            }
            Expr::If(ExprIf {
                cond,
                then_branch,
                else_branch,
                ..
            }) => {
                let raw_c = self.emit_expr(cond, Some(TyKind::Bool))?;
                let c = self.wrap_cond_cov(raw_c, "ternary");
                let then_e = single_block_expr(then_branch)
                    .ok_or_else(|| eyre!("non-expression then-branch inside ternary if"))?;
                let Some((_, else_expr)) = else_branch else {
                    bail!("expression if without else");
                };
                let else_e = match &**else_expr {
                    Expr::Block(b) => single_block_expr(&b.block)
                        .ok_or_else(|| eyre!("non-expression else-branch inside ternary if"))?,
                    other => other,
                };
                let t = self.emit_expr(then_e, expected)?;
                let e = self.emit_expr(else_e, expected)?;
                Ok(format!("(({c}) ? ({t}) : ({e}))"))
            }
            Expr::MethodCall(ExprMethodCall {
                receiver,
                method,
                args,
                ..
            }) => {
                let m = method.to_string();
                let rty = self.infer_expr_ty(receiver)?;
                let recv = self.emit_expr(receiver, None)?;
                match m.as_str() {
                    "wrapping_add" => {
                        check_arity(&m, args.len(), 1)?;
                        let arg = self.emit_expr(&args[0], Some(rty))?;
                        match rty {
                            TyKind::I64 => Ok(format!("ws_add_i64({recv}, {arg})")),
                            TyKind::I32 => Ok(format!("ws_add_i32({recv}, {arg})")),
                            _ => Ok(format!("({recv} + {arg})")),
                        }
                    }
                    "wrapping_sub" => {
                        check_arity(&m, args.len(), 1)?;
                        let arg = self.emit_expr(&args[0], Some(rty))?;
                        match rty {
                            TyKind::I64 => Ok(format!("ws_sub_i64({recv}, {arg})")),
                            TyKind::I32 => Ok(format!("ws_sub_i32({recv}, {arg})")),
                            _ => Ok(format!("({recv} - {arg})")),
                        }
                    }
                    "wrapping_mul" => {
                        check_arity(&m, args.len(), 1)?;
                        let arg = self.emit_expr(&args[0], Some(rty))?;
                        match rty {
                            TyKind::I64 => Ok(format!("ws_mul_i64({recv}, {arg})")),
                            TyKind::I32 => Ok(format!("ws_mul_i32({recv}, {arg})")),
                            _ => Ok(format!("({recv} * {arg})")),
                        }
                    }
                    "wrapping_shl" => {
                        check_arity(&m, args.len(), 1)?;
                        let arg = self.emit_expr(&args[0], Some(TyKind::U32))?;
                        emit_shift_call("shl", rty, &recv, &arg)
                    }
                    "wrapping_shr" => {
                        check_arity(&m, args.len(), 1)?;
                        let arg = self.emit_expr(&args[0], Some(TyKind::U32))?;
                        emit_shift_call("shr", rty, &recv, &arg)
                    }
                    "div_euclid" => {
                        check_arity(&m, args.len(), 1)?;
                        let arg = self.emit_expr(&args[0], Some(TyKind::I64))?;
                        Ok(format!("ws_div_euclid_i64(int64_t({recv}), int64_t({arg}))"))
                    }
                    "rem_euclid" => {
                        check_arity(&m, args.len(), 1)?;
                        let arg = self.emit_expr(&args[0], Some(TyKind::I64))?;
                        Ok(format!("ws_rem_euclid_i64(int64_t({recv}), int64_t({arg}))"))
                    }
                    "count_ones" => {
                        check_arity(&m, args.len(), 0)?;
                        match rty {
                            TyKind::I32 | TyKind::U32 => Ok(format!("uint32_t(popcount(uint32_t({recv})))")),
                            TyKind::U8 => Ok(format!("uint32_t(popcount(uint32_t(uint8_t({recv}))))")),
                            _ => Ok(format!("uint32_t(popcount(uint64_t({recv})))")),
                        }
                    }
                    "trailing_zeros" => {
                        check_arity(&m, args.len(), 0)?;
                        match rty {
                            TyKind::I32 | TyKind::U32 => Ok(format!("uint32_t(ctz(uint32_t({recv})))")),
                            _ => Ok(format!("uint32_t(ctz(uint64_t({recv})))")),
                        }
                    }
                    "leading_zeros" => {
                        check_arity(&m, args.len(), 0)?;
                        match rty {
                            TyKind::I32 | TyKind::U32 => Ok(format!("uint32_t(clz(uint32_t({recv})))")),
                            _ => Ok(format!("uint32_t(clz(uint64_t({recv})))")),
                        }
                    }
                    "abs" => {
                        check_arity(&m, args.len(), 0)?;
                        match rty {
                            TyKind::I32 => Ok(format!("ws_abs_i32(int32_t({recv}))")),
                            _ => Ok(format!("ws_abs_i64(int64_t({recv}))")),
                        }
                    }
                    "max" => {
                        check_arity(&m, args.len(), 1)?;
                        let arg = self.emit_expr(&args[0], Some(rty))?;
                        match rty {
                            TyKind::I32 => Ok(format!("ws_max_i32(int32_t({recv}), int32_t({arg}))")),
                            _ => Ok(format!("ws_max_i64(int64_t({recv}), int64_t({arg}))")),
                        }
                    }
                    "len" => {
                        check_arity(&m, args.len(), 0)?;
                        if recv == "SYM_KEEP" {
                            Ok(format!("{}ULL", self.meta.sym_keep_len))
                        } else {
                            bail!("unsupported .len() on {recv}")
                        }
                    }
                    other => bail!("unsupported method call .{other}()"),
                }
            }
            Expr::Call(ExprCall { func, args, .. }) => {
                let fname = expr_to_simple_str(func);
                if !self.known_fns.contains(&fname) {
                    bail!("unsupported/untranslated function call {fname}() in MSL translator");
                }
                let mut rendered_args = Vec::with_capacity(args.len() + 1);
                for a in args {
                    rendered_args.push(self.emit_expr(a, None)?);
                }
                // Thread `_sym_br` or `_cov` implicitly when calling instrumented helpers
                if matches!(fname.as_str(), "sym_field" | "canon") && self.cov_mode == CovMode::SymMask {
                    rendered_args.push("_sym_br".into());
                } else if matches!(fname.as_str(), "constraint_holds" | "constraint_checks_hold")
                    && self.cov_mode == CovMode::Direct
                {
                    rendered_args.push("_cov".into());
                }
                Ok(format!("{fname}({})", rendered_args.join(", ")))
            }
            Expr::Assign(ExprAssign { left, right, .. }) => {
                let lt = self.infer_expr_ty(left)?;
                let l = self.emit_expr(left, None)?;
                let r = self.emit_expr(right, Some(lt))?;
                Ok(format!("{l} = {r}"))
            }
            Expr::Repeat(rep) => {
                // Only zero-initialized fixed arrays (`[0u64; W]`, `[0u64; MASK_WORDS]`, `[0u64; FAM]`)
                if parse_u64_lit(&rep.expr).ok() != Some(0) {
                    bail!("unsupported non-zero array repeat initializer in MSL translator");
                }
                let ty = expected.unwrap_or_else(|| {
                    let ls = expr_to_simple_str(&rep.len);
                    match ls.as_str() {
                        "W" => TyKind::State,
                        "MASK_WORDS" => TyKind::MaskArr,
                        "FAM" => TyKind::FamArr,
                        _ => TyKind::Params,
                    }
                });
                Ok(format!("{}{{}}", ty.msl_name()?))
            }
            Expr::Macro(em) => {
                let mname = em
                    .mac
                    .path
                    .segments
                    .last()
                    .map(|s| s.ident.to_string())
                    .unwrap_or_default();
                if mname != "matches" {
                    bail!("unsupported macro {mname}! in MSL translator");
                }
                let parser = |input: syn::parse::ParseStream| -> syn::Result<(Expr, Pat)> {
                    let e: Expr = input.parse()?;
                    let _comma: syn::Token![,] = input.parse()?;
                    let p: Pat = Pat::parse_multi(input)?;
                    Ok((e, p))
                };
                let (scrut_expr, pat) = syn::parse::Parser::parse2(parser, em.mac.tokens.clone())
                    .map_err(|e| eyre!("parsing matches!(...) macro: {e}"))?;
                let sty = self.infer_expr_ty(&scrut_expr)?;
                let sv = self.emit_expr(&scrut_expr, None)?;
                let raw = self.emit_pat_match(&sv, sty, &pat)?;
                Ok(self.wrap_cond_cov(raw, "matches"))
            }
            other => bail!(
                "unsupported expression in MSL translator: {:?}",
                std::mem::discriminant(other)
            ),
        }
    }

    fn emit_pat_match(&mut self, sv: &str, sty: TyKind, pat: &Pat) -> Result<String> {
        match pat {
            Pat::Wild(_) => Ok("true".into()),
            Pat::Lit(pl) => {
                let lv = self.emit_lit(&pl.lit, Some(sty))?;
                Ok(format!("(({sv}) == ({lv}))"))
            }
            Pat::Or(po) => {
                let mut parts = Vec::with_capacity(po.cases.len());
                for c in &po.cases {
                    parts.push(self.emit_pat_match(sv, sty, c)?);
                }
                Ok(format!("({})", parts.join(" || ")))
            }
            Pat::Range(pr) => {
                let lo = match &pr.start {
                    Some(e) => Some(self.emit_expr(e, Some(sty))?),
                    None => None,
                };
                let hi = match &pr.end {
                    Some(e) => Some(self.emit_expr(e, Some(sty))?),
                    None => None,
                };
                let hi_op = match pr.limits {
                    syn::RangeLimits::Closed(_) => "<=",
                    syn::RangeLimits::HalfOpen(_) => "<",
                };
                match (lo, hi) {
                    (Some(l), Some(h)) => {
                        Ok(format!("((({sv}) >= ({l})) && (({sv}) {hi_op} ({h})))"))
                    }
                    (Some(l), None) => Ok(format!("(({sv}) >= ({l}))")),
                    (None, Some(h)) => Ok(format!("(({sv}) {hi_op} ({h}))")),
                    (None, None) => Ok("true".into()),
                }
            }
            Pat::Paren(pp) => self.emit_pat_match(sv, sty, &pp.pat),
            other => bail!(
                "unsupported pattern in matches!: {:?}",
                std::mem::discriminant(other)
            ),
        }
    }

    fn emit_lit(&self, lit: &Lit, expected: Option<TyKind>) -> Result<String> {
        match lit {
            Lit::Bool(b) => Ok(if b.value { "true" } else { "false" }.into()),
            Lit::Int(li) => {
                let raw = li.to_string().replace('_', "");
                let suffix = li.suffix();
                let digits = raw.strip_suffix(suffix).unwrap_or(&raw);
                let ty = match suffix {
                    "u8" => TyKind::U8,
                    "u32" => TyKind::U32,
                    "i32" => TyKind::I32,
                    "u64" => TyKind::U64,
                    "i64" => TyKind::I64,
                    "usize" => TyKind::Usize,
                    "" => expected.filter(|t| t.is_int()).unwrap_or(TyKind::U64),
                    other => bail!("unsupported integer suffix {other:?}"),
                };
                Ok(match ty {
                    TyKind::U64 | TyKind::Usize => format!("{digits}ULL"),
                    TyKind::I64 => format!("{digits}LL"),
                    TyKind::U32 | TyKind::U8 => format!("{digits}u"),
                    TyKind::I32 => digits.to_string(),
                    other => bail!("integer literal with non-integer expected type {:?}", other),
                })
            }
            other => bail!(
                "unsupported literal in MSL translator: {:?}",
                std::mem::discriminant(other)
            ),
        }
    }

    fn emit_stmt(&mut self, stmt: &Stmt, ind: &str, break_as_return: bool) -> Result<()> {
        match stmt {
            Stmt::Local(local) => self.emit_local(local, ind, break_as_return),
            Stmt::Expr(expr, _semi) => self.emit_expr_stmt(expr, ind, break_as_return),
            Stmt::Item(_) => bail!("unsupported nested item statement inside model function"),
            Stmt::Macro(_) => bail!("unexpected macro stmt in generated model"),
        }
    }

    fn emit_local(&mut self, local: &Local, ind: &str, break_as_return: bool) -> Result<()> {
        let Some(init) = &local.init else {
            bail!("uninitialized let in generated model");
        };
        if init.diverge.is_some() {
            bail!("unsupported let-else in MSL translator");
        }

        if let Pat::Tuple(pt) = &local.pat {
            let names: Vec<String> = pt.elems.iter().map(pat_ident_name).collect::<Result<_>>()?;
            if let Expr::Tuple(et) = &*init.expr {
                if names.len() != et.elems.len() {
                    bail!("tuple let arity mismatch");
                }
                for (name, elem_expr) in names.iter().zip(et.elems.iter()) {
                    let ty = self.infer_expr_ty(elem_expr)?;
                    let val = self.emit_expr(elem_expr, Some(ty))?;
                    self.bind(name, ty);
                    writeln!(self.out, "{ind}{} {name} = {val};", ty.msl_name()?).unwrap();
                }
                return Ok(());
            }
            if let Expr::Index(idx) = &*init.expr
                && expr_to_simple_str(&idx.expr) == "SYM_MOVES"
            {
                let i_expr = self.emit_expr(&idx.index, Some(TyKind::U32))?;
                let tmp = self.fresh_tmp("mv");
                writeln!(self.out, "{ind}SymMove {tmp} = SYM_MOVES[{i_expr}];").unwrap();
                let fields = [
                    "sw", "so", "width", "dw", "dof", "tab", "cw", "co", "cwidth", "cmin",
                ];
                let ftys = [
                    TyKind::U32,
                    TyKind::U32,
                    TyKind::U32,
                    TyKind::U32,
                    TyKind::U32,
                    TyKind::U32,
                    TyKind::U32,
                    TyKind::U32,
                    TyKind::U32,
                    TyKind::I64,
                ];
                if names.len() != fields.len() {
                    bail!("unexpected SYM_MOVES tuple arity {}", names.len());
                }
                for ((name, fld), ty) in names.iter().zip(fields.iter()).zip(ftys.iter()) {
                    self.bind(name, *ty);
                    writeln!(self.out, "{ind}{} {name} = {tmp}.{fld};", ty.msl_name()?).unwrap();
                }
                return Ok(());
            }
            bail!("unsupported tuple let destructuring");
        }

        let (name, ann_ty) = match &local.pat {
            Pat::Type(pt) => (pat_ident_name(&pt.pat)?, Some(self.parse_ty(&pt.ty)?)),
            other => (pat_ident_name(other)?, None),
        };

        // Special case: `let s = &canon(s);` in fingerprint()
        if name == "s"
            && matches!(&*init.expr, Expr::Reference(r) if matches!(&*r.expr, Expr::Call(c) if expr_to_simple_str(&c.func) == "canon"))
        {
            writeln!(self.out, "{ind}State _s_canon = canon(s, _sym_br);").unwrap();
            writeln!(self.out, "{ind}s = _s_canon;").unwrap();
            return Ok(());
        }

        if let Expr::Block(ExprBlock { block, .. }) = &*init.expr {
            let ty = match ann_ty {
                Some(t) => t,
                None => self.infer_expr_ty(&init.expr)?,
            };
            writeln!(self.out, "{ind}{} {name};", ty.msl_name()?).unwrap();
            writeln!(self.out, "{ind}{{").unwrap();
            self.push_scope();
            let sub_ind = format!("{ind}    ");
            let n = block.stmts.len();
            for (i, st) in block.stmts.iter().enumerate() {
                if i + 1 == n
                    && let Stmt::Expr(tail, None) = st
                {
                    let val = self.emit_expr(tail, Some(ty))?;
                    writeln!(self.out, "{sub_ind}{name} = {val};").unwrap();
                } else {
                    self.emit_stmt(st, &sub_ind, break_as_return)?;
                }
            }
            self.pop_scope();
            writeln!(self.out, "{ind}}}").unwrap();
            self.bind(&name, ty);
            return Ok(());
        }

        let ty = match ann_ty {
            Some(t) => t,
            None => self.infer_expr_ty(&init.expr)?,
        };
        let val = self.emit_expr(&init.expr, Some(ty))?;
        self.bind(&name, ty);
        writeln!(self.out, "{ind}{} {name} = {val};", ty.msl_name()?).unwrap();
        Ok(())
    }

    fn emit_expr_stmt(&mut self, expr: &Expr, ind: &str, break_as_return: bool) -> Result<()> {
        match expr {
            Expr::Block(ExprBlock { block, .. }) => {
                writeln!(self.out, "{ind}{{").unwrap();
                self.push_scope();
                let sub = format!("{ind}    ");
                for st in &block.stmts {
                    self.emit_stmt(st, &sub, break_as_return)?;
                }
                self.pop_scope();
                writeln!(self.out, "{ind}}}").unwrap();
                Ok(())
            }
            Expr::If(ExprIf {
                cond,
                then_branch,
                else_branch,
                ..
            }) => {
                let raw_c = self.emit_expr(cond, Some(TyKind::Bool))?;
                let c = self.wrap_cond_cov(raw_c, "if");
                writeln!(self.out, "{ind}if ({c}) {{").unwrap();
                self.push_scope();
                let sub = format!("{ind}    ");
                for st in &then_branch.stmts {
                    self.emit_stmt(st, &sub, break_as_return)?;
                }
                self.pop_scope();
                if let Some((_, eb)) = else_branch {
                    writeln!(self.out, "{ind}}} else {{").unwrap();
                    self.push_scope();
                    match &**eb {
                        Expr::Block(b) => {
                            for st in &b.block.stmts {
                                self.emit_stmt(st, &sub, break_as_return)?;
                            }
                        }
                        other => self.emit_expr_stmt(other, &sub, break_as_return)?,
                    }
                    self.pop_scope();
                }
                writeln!(self.out, "{ind}}}").unwrap();
                Ok(())
            }
            Expr::While(ExprWhile { cond, body, .. }) => {
                let raw_c = self.emit_expr(cond, Some(TyKind::Bool))?;
                let c = self.wrap_cond_cov(raw_c, "while");
                writeln!(self.out, "{ind}while ({c}) {{").unwrap();
                self.push_scope();
                let sub = format!("{ind}    ");
                for st in &body.stmts {
                    self.emit_stmt(st, &sub, break_as_return)?;
                }
                self.pop_scope();
                writeln!(self.out, "{ind}}}").unwrap();
                Ok(())
            }
            Expr::Loop(ExprLoop { body, .. }) => {
                writeln!(self.out, "{ind}while (true) {{").unwrap();
                self.push_scope();
                let sub = format!("{ind}    ");
                for st in &body.stmts {
                    self.emit_stmt(st, &sub, break_as_return)?;
                }
                self.pop_scope();
                writeln!(self.out, "{ind}}}").unwrap();
                Ok(())
            }
            Expr::Break(ExprBreak { expr, .. }) => {
                if let Some(e) = expr {
                    if break_as_return {
                        let v = self.emit_expr(e, Some(TyKind::U32))?;
                        writeln!(self.out, "{ind}return {v};").unwrap();
                    } else {
                        bail!("break with value outside labeled build arm");
                    }
                } else {
                    writeln!(self.out, "{ind}break;").unwrap();
                }
                Ok(())
            }
            Expr::Return(ret) => {
                if let Some(e) = &ret.expr {
                    let v = self.emit_expr(e, Some(TyKind::U32))?;
                    writeln!(self.out, "{ind}return {v};").unwrap();
                } else {
                    writeln!(self.out, "{ind}return;").unwrap();
                }
                Ok(())
            }
            Expr::Assign(_) | Expr::Binary(_) => {
                let e = self.emit_expr(expr, None)?;
                writeln!(self.out, "{ind}{e};").unwrap();
                Ok(())
            }
            other => {
                let e = self.emit_expr(other, None)?;
                writeln!(self.out, "{ind}(void)({e});").unwrap();
                Ok(())
            }
        }
    }

    fn emit_fn_body_returning(&mut self, block: &Block, ret_ty: TyKind, ind: &str) -> Result<()> {
        let n = block.stmts.len();
        for (i, st) in block.stmts.iter().enumerate() {
            if i + 1 == n
                && let Stmt::Expr(tail, None) = st
            {
                let v = self.emit_expr(tail, Some(ret_ty))?;
                writeln!(self.out, "{ind}return {v};").unwrap();
            } else {
                self.emit_stmt(st, ind, false)?;
            }
        }
        Ok(())
    }

    fn emit_build_fn(&mut self, f: &ItemFn) -> Result<()> {
        self.cur_fn = "build".into();
        self.cov_mode = CovMode::Direct;

        if self.meta.fam > 0 {
            writeln!(
                self.out,
                "static inline uint32_t build(State s, thread State& t, uint32_t k, thread FamCursor& it, thread WsCovCtx& _cov) {{"
            )
            .unwrap();
        } else {
            writeln!(
                self.out,
                "static inline uint32_t build(State s, thread State& t, uint32_t k, thread WsCovCtx& _cov) {{"
            )
            .unwrap();
        }
        self.push_scope();
        self.bind("s", TyKind::State);
        self.bind("t", TyKind::State);
        self.bind("k", TyKind::U32);
        if self.meta.fam > 0 {
            self.bind("it", TyKind::FamArr);
        }

        let Some(Stmt::Expr(Expr::Match(ExprMatch { arms, .. }), None)) = f.block.stmts.last()
        else {
            bail!("expected `match k {{ ... }}` in build()");
        };

        writeln!(self.out, "    switch (k) {{").unwrap();
        for arm in arms {
            if arm.guard.is_some() {
                bail!("unsupported match arm guard in build()");
            }
            match &arm.pat {
                Pat::Lit(pl) => {
                    let case_val = self.emit_lit(&pl.lit, Some(TyKind::U32))?;
                    writeln!(self.out, "        case {case_val}: {{").unwrap();
                    self.push_scope();
                    match &*arm.body {
                        Expr::Block(eb) => {
                            let n = eb.block.stmts.len();
                            for (i, st) in eb.block.stmts.iter().enumerate() {
                                if i + 1 == n
                                    && let Stmt::Expr(tail, None) = st
                                {
                                    let v = self.emit_expr(tail, Some(TyKind::U32))?;
                                    writeln!(self.out, "            return {v};").unwrap();
                                } else {
                                    self.emit_stmt(st, "            ", true)?;
                                }
                            }
                        }
                        other => {
                            let v = self.emit_expr(other, Some(TyKind::U32))?;
                            writeln!(self.out, "            return {v};").unwrap();
                        }
                    }
                    self.pop_scope();
                    writeln!(self.out, "        }}").unwrap();
                }
                Pat::Wild(_) => {
                    let v = self.emit_expr(&arm.body, Some(TyKind::U32))?;
                    writeln!(self.out, "        default: return {v};").unwrap();
                }
                _ => bail!("unexpected pattern in build() match"),
            }
        }
        writeln!(self.out, "    }}").unwrap();
        self.pop_scope();
        writeln!(self.out, "}}\n").unwrap();
        self.cov_mode = CovMode::None;
        Ok(())
    }

    fn emit_regular_fn(&mut self, f: &ItemFn, name: &str, cov_mode: CovMode) -> Result<()> {
        self.cur_fn = name.to_string();
        self.cov_mode = cov_mode;
        let ret_ty = match &f.sig.output {
            ReturnType::Default => bail!("unsupported unit return type on fn {name}"),
            ReturnType::Type(_, ty) => self.parse_ty(ty)?,
        };
        let mut params = Vec::new();
        self.push_scope();
        for arg in &f.sig.inputs {
            match arg {
                FnArg::Typed(pt) => {
                    let pname = pat_ident_name(&pt.pat)?;
                    let pty = self.parse_ty(&pt.ty)?;
                    if pty == TyKind::Params {
                        continue;
                    }
                    self.bind(&pname, pty);
                    params.push(format!("{} {pname}", pty.msl_name()?));
                }
                FnArg::Receiver(_) => bail!("unsupported self receiver on fn {name}"),
            }
        }
        if cov_mode == CovMode::Direct {
            params.push("thread WsCovCtx& _cov".into());
        } else if cov_mode == CovMode::SymMask {
            params.push("thread uint32_t& _sym_br".into());
        }
        writeln!(
            self.out,
            "static inline {} {name}({}) {{",
            ret_ty.msl_name()?,
            params.join(", ")
        )
        .unwrap();
        self.emit_fn_body_returning(&f.block, ret_ty, "    ")?;
        self.pop_scope();
        writeln!(self.out, "}}\n").unwrap();
        self.cov_mode = CovMode::None;
        Ok(())
    }
}

fn check_arity(method: &str, got: usize, want: usize) -> Result<()> {
    if got != want {
        bail!("method .{method}() expected {want} arg(s), got {got}");
    }
    Ok(())
}

fn is_unsuffixed_int_lit(expr: &Expr) -> bool {
    match expr {
        Expr::Lit(ExprLit {
            lit: Lit::Int(li), ..
        }) => li.suffix().is_empty(),
        Expr::Unary(ExprUnary {
            op: UnOp::Neg(_),
            expr,
            ..
        }) => is_unsuffixed_int_lit(expr),
        Expr::Paren(p) => is_unsuffixed_int_lit(&p.expr),
        _ => false,
    }
}

fn emit_shift_call(kind: &str, ty: TyKind, l: &str, r: &str) -> Result<String> {
    Ok(match ty {
        TyKind::U64 | TyKind::Usize => format!("ws_{kind}_u64(uint64_t({l}), uint32_t({r}))"),
        TyKind::I64 => format!("ws_{kind}_i64(int64_t({l}), uint32_t({r}))"),
        TyKind::U32 => format!("ws_{kind}_u32(uint32_t({l}), uint32_t({r}))"),
        TyKind::I32 => format!("ws_{kind}_i32(int32_t({l}), uint32_t({r}))"),
        TyKind::U8 => format!("ws_{kind}_u8(uint8_t({l}), uint32_t({r}))"),
        other => bail!("shift operator on non-integer type {:?}", other),
    })
}

fn single_block_expr(b: &Block) -> Option<&Expr> {
    if b.stmts.len() == 1
        && let Stmt::Expr(e, None) = &b.stmts[0]
    {
        Some(e)
    } else {
        None
    }
}

fn pat_ident_name(pat: &Pat) -> Result<String> {
    match pat {
        Pat::Ident(pi) => Ok(pi.ident.to_string()),
        Pat::Wild(_) => Ok("_unused".into()),
        _ => bail!("expected identifier pattern"),
    }
}

fn expr_to_simple_str(expr: &Expr) -> String {
    match expr {
        Expr::Path(p) => p
            .path
            .segments
            .iter()
            .map(|s| s.ident.to_string())
            .collect::<Vec<_>>()
            .join("::"),
        Expr::Paren(p) => expr_to_simple_str(&p.expr),
        _ => String::new(),
    }
}

fn parse_const_usize(c: &ItemConst) -> Result<usize> {
    match &*c.expr {
        Expr::Lit(ExprLit {
            lit: Lit::Int(li), ..
        }) => Ok(li.base10_parse()?),
        _ => bail!("expected integer literal for const {}", c.ident),
    }
}

fn parse_const_bool(c: &ItemConst) -> Result<bool> {
    match &*c.expr {
        Expr::Lit(ExprLit {
            lit: Lit::Bool(b), ..
        }) => Ok(b.value),
        _ => bail!("expected bool literal for const {}", c.ident),
    }
}

fn parse_const_u32_expr(expr: &Expr) -> Result<u32> {
    match expr {
        Expr::Lit(ExprLit {
            lit: Lit::Int(li), ..
        }) => Ok(li.base10_parse()?),
        Expr::Binary(b) if matches!(b.op, BinOp::Shl(_)) => {
            let l = parse_const_u32_expr(&b.left)?;
            let r = parse_const_u32_expr(&b.right)?;
            Ok(l << r)
        }
        Expr::Paren(p) => parse_const_u32_expr(&p.expr),
        _ => bail!("unsupported u32 const expr"),
    }
}

fn parse_u64_lit(expr: &Expr) -> Result<u64> {
    match expr {
        Expr::Lit(ExprLit {
            lit: Lit::Int(li), ..
        }) => Ok(li.base10_parse()?),
        Expr::Paren(p) => parse_u64_lit(&p.expr),
        _ => bail!("expected u64 literal"),
    }
}

fn parse_i64_lit(expr: &Expr) -> Result<i64> {
    match expr {
        Expr::Lit(ExprLit {
            lit: Lit::Int(li), ..
        }) => Ok(li.base10_parse()?),
        Expr::Unary(ExprUnary {
            op: UnOp::Neg(_),
            expr,
            ..
        }) => Ok(-parse_i64_lit(expr)?),
        Expr::Paren(p) => parse_i64_lit(&p.expr),
        _ => bail!("expected i64 literal"),
    }
}

/// Convenience entry point returning MSL source with default options (BFS + S3/S4 verify, no bench).
pub fn translate_model_to_msl(rust_src: &str) -> Result<String> {
    Ok(translate_model_to_msl_opts(rust_src, TranslateOpts::default())?.msl)
}

/// Translate a generated warpspec Rust model source into MSL 3.1 compute shaders + static branch
/// inventory, strictly refusing any Rust construct outside the supported subset.
pub fn translate_model_to_msl_opts(
    rust_src: &str,
    opts: TranslateOpts,
) -> Result<TranslatedModel> {
    // Strip host-only `pub mod trace` (and trailing `pub mod live`) before parsing core state machine
    let core_src = if let Some(pos) = rust_src.find("pub mod trace") {
        let prefix = &rust_src[..pos];
        let lines: Vec<&str> = prefix.lines().collect();
        let mut keep = lines.len();
        while keep > 0 {
            let trimmed = lines[keep - 1].trim();
            if trimmed.starts_with("#[") || trimmed.starts_with("///") || trimmed.is_empty() {
                keep -= 1;
            } else {
                break;
            }
        }
        let cut = lines[..keep]
            .iter()
            .map(|l| l.len() + 1)
            .sum::<usize>()
            .min(pos);
        &rust_src[..cut]
    } else {
        rust_src
    };
    let file: File = syn::parse_str(core_src)?;

    let mut meta = ModelMeta {
        w: 0,
        slots: 0,
        mask_words: 1,
        fam: 0,
        check_deadlock: false,
        inv_eval_error: 1 << 30,
        inv_overflow: 1 << 29,
        sym_keep_len: 0,
        has_canon: false,
        has_residual: false,
        has_residual_checks: false,
    };

    let mut consts: HashMap<String, &ItemConst> = HashMap::new();
    let mut fns: HashMap<String, &ItemFn> = HashMap::new();

    for item in &file.items {
        match item {
            Item::Const(c) => {
                let name = c.ident.to_string();
                if !ALLOWED_CONSTS.contains(&name.as_str()) {
                    bail!("unsupported top-level const {name:?} outside MSL translator subset");
                }
                match name.as_str() {
                    "W" => meta.w = parse_const_usize(c)?,
                    "SLOTS" => meta.slots = parse_const_usize(c)?,
                    "MASK_WORDS" => meta.mask_words = parse_const_usize(c)?,
                    "FAM" => meta.fam = parse_const_usize(c)?,
                    "CHECK_DEADLOCK" => meta.check_deadlock = parse_const_bool(c)?,
                    "INV_EVAL_ERROR" => meta.inv_eval_error = parse_const_u32_expr(&c.expr)?,
                    "INV_OVERFLOW" => meta.inv_overflow = parse_const_u32_expr(&c.expr)?,
                    "SYM_KEEP" => {
                        if let Expr::Array(arr) = &*c.expr {
                            meta.sym_keep_len = arr.elems.len();
                        } else {
                            bail!("SYM_KEEP must be a fixed array literal");
                        }
                    }
                    _ => {}
                }
                consts.insert(name, c);
            }
            Item::Fn(f) => {
                let name = f.sig.ident.to_string();
                if !ALLOWED_FNS.contains(&name.as_str()) {
                    bail!("unsupported top-level fn {name:?} outside MSL translator subset");
                }
                if f.sig.asyncness.is_some() {
                    bail!("unsupported async fn {name:?}");
                }
                if f.sig.unsafety.is_some() && !matches!(name.as_str(), "load" | "store") {
                    bail!("unsupported unsafe fn {name:?} outside load/store");
                }
                match name.as_str() {
                    "canon" => meta.has_canon = true,
                    "constraint_holds" => meta.has_residual = true,
                    "constraint_checks_hold" => meta.has_residual_checks = true,
                    _ => {}
                }
                fns.insert(name, f);
            }
            Item::Type(t) => {
                if t.ident != "State" {
                    bail!("unsupported type alias {} outside MSL subset", t.ident);
                }
            }
            Item::Struct(s) => {
                if s.ident != "Params" {
                    bail!("unsupported struct {} outside MSL subset", s.ident);
                }
            }
            Item::Trait(tr) => {
                if tr.ident != "Sink" {
                    bail!("unsupported trait {} outside MSL subset", tr.ident);
                }
            }
            Item::Mod(m) => {
                if m.ident != "live" && m.ident != "trace" {
                    bail!("unsupported module {} outside MSL subset", m.ident);
                }
            }
            other => bail!(
                "unsupported top-level item outside MSL translator subset: {:?}",
                std::mem::discriminant(other)
            ),
        }
    }

    if meta.w == 0 {
        bail!("generated model missing `pub const W: usize`");
    }
    if !fns.contains_key("fingerprint")
        || !fns.contains_key("enabled")
        || !fns.contains_key("build")
        || !fns.contains_key("invariants_hold")
    {
        bail!("generated model missing one of fingerprint/enabled/build/invariants_hold");
    }

    let w = meta.w;
    let slots = meta.slots;
    let mask_words = meta.mask_words;
    let fam = meta.fam;
    let check_deadlock = meta.check_deadlock;
    let inv_eval_error = meta.inv_eval_error;
    let inv_overflow = meta.inv_overflow;

    let known_fns: HashSet<String> = fns
        .keys()
        .filter(|k| {
            !matches!(
                k.as_str(),
                "load" | "store" | "successors" | "successors_inline" | "slot_of"
            )
        })
        .cloned()
        .collect();

    let mut em = Emitter::new(meta, known_fns);

    // Header, types, coverage context, and UB-free Rust-exact integer arithmetic helpers
    write!(
        em.out,
        r#"// Auto-translated by {MSL_TRANSLATOR_VERSION} from generated Rust state machine.
#include <metal_stdlib>
using namespace metal;

constant uint32_t W = {w}u;
constant uint32_t SLOTS = {slots}u;
constant uint32_t MASK_WORDS = {mask_words}u;
constant bool CHECK_DEADLOCK = {check_deadlock};
constant uint32_t BUILT = 0u;
constant uint32_t CONSTRAINED = 1u;
constant uint32_t DISABLED = 2u;
constant uint32_t OVERFLOW = 3u;
constant uint32_t INV_EVAL_ERROR = {inv_eval_error}u;
constant uint32_t INV_OVERFLOW = {inv_overflow}u;

struct State {{
    uint64_t w[{w}];
}};

struct Mask {{
    uint64_t w[{mask_words}];
}};
"#
    )
    .unwrap();

    if fam > 0 {
        writeln!(
            em.out,
            r#"
constant uint32_t FAM = {fam}u;
struct FamCursor {{
    uint64_t w[{fam}];
}};"#
        )
        .unwrap();
    }

    em.out.push_str(
        r#"
// S4 runtime coverage context passed by thread-local reference.
// When `record_bits == nullptr` (hot BFS kernel): zero global writes during branch evaluation;
// reads tiny constant/cached `cov_need` bitmask and records at most one `hit_pt` per thread.
// When `record_bits != nullptr` (S4 sample verification kernel): sets exact bit per fired point.
struct WsCovCtx {
    constant uint32_t* need;
    device atomic_uint* record_bits;
    uint32_t cov_words;
    uint32_t hit_pt;
    uint32_t enabled;
};

static inline void ws_cov_mark(uint32_t pt, thread WsCovCtx& cov) {
    if (cov.enabled == 0u) return;
    uint32_t wi = pt >> 5;
    uint32_t bm = 1u << (pt & 31u);
    if (cov.record_bits != nullptr) {
        if (wi < cov.cov_words) {
            atomic_fetch_or_explicit(&cov.record_bits[wi], bm, memory_order_relaxed);
        }
    } else if (cov.need != nullptr && wi < cov.cov_words) {
        if ((cov.need[wi] & bm) != 0u) {
            cov.hit_pt = pt + 1u;
        }
    }
}

static inline bool ws_cov_br(bool cond, uint32_t pt_t, thread WsCovCtx& cov) {
    if (cov.enabled != 0u) {
        ws_cov_mark(cond ? pt_t : (pt_t + 1u), cov);
    }
    return cond;
}

static inline bool ws_sym_br(bool cond, uint32_t sym_idx, thread uint32_t& sym_mask) {
    sym_mask |= (1u << (sym_idx * 2u + (cond ? 0u : 1u)));
    return cond;
}

// ---------------------------------------------------------------------------
// UB-free Rust-exact integer arithmetic, shift, and division helpers
// ---------------------------------------------------------------------------
static inline int64_t ws_add_i64(int64_t a, int64_t b) { return int64_t(uint64_t(a) + uint64_t(b)); }
static inline int64_t ws_sub_i64(int64_t a, int64_t b) { return int64_t(uint64_t(a) - uint64_t(b)); }
static inline int64_t ws_mul_i64(int64_t a, int64_t b) { return int64_t(uint64_t(a) * uint64_t(b)); }
static inline int64_t ws_neg_i64(int64_t a) { return int64_t(0ULL - uint64_t(a)); }

static inline int32_t ws_add_i32(int32_t a, int32_t b) { return int32_t(uint32_t(a) + uint32_t(b)); }
static inline int32_t ws_sub_i32(int32_t a, int32_t b) { return int32_t(uint32_t(a) - uint32_t(b)); }
static inline int32_t ws_mul_i32(int32_t a, int32_t b) { return int32_t(uint32_t(a) * uint32_t(b)); }
static inline int32_t ws_neg_i32(int32_t a) { return int32_t(0u - uint32_t(a)); }

static inline uint64_t ws_shl_u64(uint64_t a, uint32_t b) { return a << (b & 63u); }
static inline uint64_t ws_shr_u64(uint64_t a, uint32_t b) { return a >> (b & 63u); }
static inline int64_t ws_shl_i64(int64_t a, uint32_t b) { return int64_t(uint64_t(a) << (b & 63u)); }
static inline int64_t ws_shr_i64(int64_t a, uint32_t b) {
    uint32_t s = b & 63u;
    uint64_t u = uint64_t(a);
    if (s == 0u) return a;
    uint64_t sign_fill = (a < 0) ? (~0ULL << (64u - s)) : 0ULL;
    return int64_t((u >> s) | sign_fill);
}

static inline uint32_t ws_shl_u32(uint32_t a, uint32_t b) { return a << (b & 31u); }
static inline uint32_t ws_shr_u32(uint32_t a, uint32_t b) { return a >> (b & 31u); }
static inline int32_t ws_shl_i32(int32_t a, uint32_t b) { return int32_t(uint32_t(a) << (b & 31u)); }
static inline int32_t ws_shr_i32(int32_t a, uint32_t b) {
    uint32_t s = b & 31u;
    uint32_t u = uint32_t(a);
    if (s == 0u) return a;
    uint32_t sign_fill = (a < 0) ? (~0u << (32u - s)) : 0u;
    return int32_t((u >> s) | sign_fill);
}

static inline uint8_t ws_shl_u8(uint8_t a, uint32_t b) { return uint8_t((uint32_t(a) << (b & 7u)) & 0xFFu); }
static inline uint8_t ws_shr_u8(uint8_t a, uint32_t b) { return uint8_t(uint32_t(a) >> (b & 7u)); }

static inline int64_t ws_div_i64(int64_t a, int64_t b) {
    if (b == 0LL) return 0LL;
    if (a == (-9223372036854775807LL - 1LL) && b == -1LL) return a;
    return a / b;
}
static inline int64_t ws_rem_i64(int64_t a, int64_t b) {
    if (b == 0LL) return 0LL;
    if (a == (-9223372036854775807LL - 1LL) && b == -1LL) return 0LL;
    return a % b;
}
static inline int32_t ws_div_i32(int32_t a, int32_t b) {
    if (b == 0) return 0;
    if (a == (-2147483647 - 1) && b == -1) return a;
    return a / b;
}
static inline int32_t ws_rem_i32(int32_t a, int32_t b) {
    if (b == 0) return 0;
    if (a == (-2147483647 - 1) && b == -1) return 0;
    return a % b;
}
static inline uint64_t ws_div_u64(uint64_t a, uint64_t b) { return (b == 0ULL) ? 0ULL : (a / b); }
static inline uint64_t ws_rem_u64(uint64_t a, uint64_t b) { return (b == 0ULL) ? 0ULL : (a % b); }
static inline uint32_t ws_div_u32(uint32_t a, uint32_t b) { return (b == 0u) ? 0u : (a / b); }
static inline uint32_t ws_rem_u32(uint32_t a, uint32_t b) { return (b == 0u) ? 0u : (a % b); }

static inline int64_t ws_div_euclid_i64(int64_t a, int64_t b) {
    if (b == 0LL) return 0LL;
    if (a == (-9223372036854775807LL - 1LL) && b == -1LL) return a;
    int64_t q = a / b;
    int64_t r = a % b;
    if (r < 0LL) q = ws_add_i64(q, (b > 0LL) ? -1LL : 1LL);
    return q;
}

static inline int64_t ws_rem_euclid_i64(int64_t a, int64_t b) {
    if (b == 0LL) return 0LL;
    if (a == (-9223372036854775807LL - 1LL) && b == -1LL) return 0LL;
    int64_t r = a % b;
    if (r < 0LL) {
        uint64_t abs_b = (b < 0LL) ? (0ULL - uint64_t(b)) : uint64_t(b);
        r = int64_t(uint64_t(r) + abs_b);
    }
    return r;
}

static inline int64_t ws_abs_i64(int64_t a) { return a < 0LL ? ws_neg_i64(a) : a; }
static inline int32_t ws_abs_i32(int32_t a) { return a < 0 ? ws_neg_i32(a) : a; }
static inline int64_t ws_max_i64(int64_t a, int64_t b) { return a > b ? a : b; }
static inline int32_t ws_max_i32(int32_t a, int32_t b) { return a > b ? a : b; }

static inline bool ws_state_lt(State a, State b) {
    for (uint32_t i = 0; i < W; i++) {
        if (a.w[i] != b.w[i]) return a.w[i] < b.w[i];
    }
    return false;
}

static inline State ws_load_state(device const uint64_t* base, uint64_t state_idx) {
    State s;
    uint64_t off = state_idx * uint64_t(W);
    for (uint32_t i = 0; i < W; i++) {
        s.w[i] = base[off + i];
    }
    return s;
}

static inline void ws_store_state(device uint64_t* base, uint64_t state_idx, State s) {
    uint64_t off = state_idx * uint64_t(W);
    for (uint32_t i = 0; i < W; i++) {
        base[off + i] = s.w[i];
    }
}

"#,
    );

    // Emit SYMMETRY tables if present
    if em.meta.has_canon {
        em.out.push_str(
            r#"struct SymMove {
    uint32_t sw, so, width, dw, dof, tab, cw, co, cwidth;
    int64_t cmin;
};

"#,
        );
        if let Some(c) = consts.get("SYM_KEEP") {
            let Expr::Array(outer) = &*c.expr else {
                bail!("SYM_KEEP must be an array");
            };
            write!(em.out, "constant uint64_t SYM_KEEP[{}][{w}] = {{", outer.elems.len()).unwrap();
            for row in &outer.elems {
                let Expr::Array(inner) = row else {
                    bail!("SYM_KEEP element must be an array");
                };
                em.out.push_str("{");
                for (j, val) in inner.elems.iter().enumerate() {
                    if j > 0 {
                        em.out.push_str(", ");
                    }
                    let v = parse_u64_lit(val)?;
                    write!(em.out, "{v:#x}ULL").unwrap();
                }
                em.out.push_str("}, ");
            }
            em.out.push_str("};\n");
        }
        if let Some(c) = consts.get("SYM_START") {
            let Expr::Array(arr) = &*c.expr else {
                bail!("SYM_START must be an array");
            };
            write!(em.out, "constant uint32_t SYM_START[{}] = {{", arr.elems.len()).unwrap();
            for (j, val) in arr.elems.iter().enumerate() {
                if j > 0 {
                    em.out.push_str(", ");
                }
                let v = parse_u64_lit(val)?;
                write!(em.out, "{v}u").unwrap();
            }
            em.out.push_str("};\n");
        }
        if let Some(c) = consts.get("SYM_MOVES") {
            let Expr::Array(arr) = &*c.expr else {
                bail!("SYM_MOVES must be an array");
            };
            write!(em.out, "constant SymMove SYM_MOVES[{}] = {{\n", arr.elems.len()).unwrap();
            for elem in &arr.elems {
                let Expr::Tuple(tup) = elem else {
                    bail!("SYM_MOVES element must be a tuple");
                };
                if tup.elems.len() != 10 {
                    bail!("SYM_MOVES tuple expected 10 fields, got {}", tup.elems.len());
                }
                let mut vals = Vec::with_capacity(10);
                for (idx, te) in tup.elems.iter().enumerate() {
                    if idx < 9 {
                        vals.push(format!("{}u", parse_u64_lit(te)?));
                    } else {
                        vals.push(format!("{}LL", parse_i64_lit(te)?));
                    }
                }
                writeln!(em.out, "    {{{}}},", vals.join(", ")).unwrap();
            }
            em.out.push_str("};\n");
        }
        if let Some(c) = consts.get("SYM_TAB") {
            let Expr::Array(arr) = &*c.expr else {
                bail!("SYM_TAB must be an array");
            };
            write!(em.out, "constant uint64_t SYM_TAB[{}] = {{", arr.elems.len()).unwrap();
            for (j, val) in arr.elems.iter().enumerate() {
                if j > 0 {
                    em.out.push_str(", ");
                }
                let v = parse_u64_lit(val)?;
                write!(em.out, "{v:#x}ULL").unwrap();
            }
            em.out.push_str("};\n\n");
        }
    }

    // Emit model functions in dependency order
    if let Some(f) = fns.get("fmix") {
        em.emit_regular_fn(f, "fmix", CovMode::None)?;
    }
    if let Some(f) = fns.get("sym_field") {
        em.emit_regular_fn(f, "sym_field", CovMode::SymMask)?;
    }
    if let Some(f) = fns.get("canon") {
        em.emit_regular_fn(f, "canon", CovMode::SymMask)?;
    }
    if let Some(f) = fns.get("fingerprint") {
        // Emit `fingerprint_cov` (collecting `_sym_br` if canon exists) plus plain `fingerprint(s)`
        if em.meta.has_canon {
            em.emit_regular_fn(f, "fingerprint_sym", CovMode::SymMask)?;
            writeln!(
                em.out,
                "static inline uint64_t fingerprint(State s) {{ uint32_t _sb = 0u; return fingerprint_sym(s, _sb); }}\n"
            )
            .unwrap();
        } else {
            em.emit_regular_fn(f, "fingerprint", CovMode::None)?;
        }
    }
    if let Some(f) = fns.get("constraint_checks_hold") {
        em.emit_regular_fn(f, "constraint_checks_hold", CovMode::Direct)?;
    }
    if let Some(f) = fns.get("constraint_holds") {
        em.emit_regular_fn(f, "constraint_holds", CovMode::Direct)?;
    }
    if let Some(f) = fns.get("invariants_hold") {
        em.emit_regular_fn(f, "invariants_hold", CovMode::None)?;
    }
    if let Some(f) = fns.get("cursor_done") {
        em.emit_regular_fn(f, "cursor_done", CovMode::None)?;
    }
    if let Some(f) = fns.get("enabled") {
        em.emit_regular_fn(f, "enabled", CovMode::Direct)?;
    }
    if let Some(f) = fns.get("build") {
        em.emit_build_fn(f)?;
    }

    // Emit sym-branch flush helper (maps register `_sym_br` bits into `WsCovCtx` ONCE per state!)
    em.out.push_str("static inline void ws_flush_sym_cov(uint32_t sym_mask, thread WsCovCtx& cov) {\n");
    em.out.push_str("    if (cov.enabled == 0u || sym_mask == 0u) return;\n");
    for (si, &bid) in em.sym_branch_ids.iter().enumerate() {
        let pt_t = slots as u32 + bid * 2;
        let pt_f = pt_t + 1;
        writeln!(
            em.out,
            "    if ((sym_mask & (1u << {}u)) != 0u) ws_cov_mark({pt_t}u, cov);",
            si * 2
        )
        .unwrap();
        writeln!(
            em.out,
            "    if ((sym_mask & (1u << {}u)) != 0u) ws_cov_mark({pt_f}u, cov);",
            si * 2 + 1
        )
        .unwrap();
    }
    em.out.push_str("}\n");

    let cov_points = slots + em.branches.len() * 2;
    let cov_words = cov_points.div_ceil(32).max(1);

    // Append compute kernels
    em.out.push_str(&generate_model_kernels(
        fam > 0,
        em.meta.has_canon,
        opts.include_bench,
        opts.include_verify,
    ));

    Ok(TranslatedModel {
        msl: em.out,
        w,
        slots,
        mask_words,
        fam,
        branches: em.branches,
        cov_points,
        cov_words,
    })
}

fn generate_model_kernels(
    has_family: bool,
    has_canon: bool,
    include_bench: bool,
    include_verify: bool,
) -> String {
    let fp_call = if has_canon {
        "fingerprint_sym(t, _sym_br)"
    } else {
        "fingerprint(t)"
    };

    let slot_expand_body = if has_family {
        format!(
            r#"
            FamCursor it{{}};
            while (true) {{
                State t = s;
                uint32_t r = build(s, t, k, it, _cov);
                uint32_t c = r & 3u;
                if (c != DISABLED) {{
                    uint32_t j = r >> 2;
                    if (j > 0u) {{
                        n_gen += j;
                        local_gen_all += uint64_t(j);
                        if (c == BUILT) {{
                            local_gen_in += uint64_t(j);
                            uint64_t fp = {fp_call};
                            EMIT_SITE(fp, t, j)
                        }} else if (c == OVERFLOW) {{
                            local_err |= ERR_ENCODING;
                        }}
                    }}
                }}
                if (cursor_done(it)) {{
                    break;
                }}
            }}
"#
        )
    } else {
        format!(
            r#"
            State t = s;
            uint32_t r = build(s, t, k, _cov);
            uint32_t c = r & 3u;
            if (c != DISABLED) {{
                uint32_t j = r >> 2;
                if (j > 0u) {{
                    n_gen += j;
                    local_gen_all += uint64_t(j);
                    if (c == BUILT) {{
                        local_gen_in += uint64_t(j);
                        uint64_t fp = {fp_call};
                        EMIT_SITE(fp, t, j)
                    }} else if (c == OVERFLOW) {{
                        local_err |= ERR_ENCODING;
                    }}
                }}
            }}
"#
        )
    };

    let s3_action_loop = if has_family {
        format!(
            r#"
            FamCursor it{{}};
            uint32_t iter_idx = 0u;
            while (true) {{
                State t = s;
                uint32_t r = build(s, t, k, it, _cov);
                uint32_t c = r & 3u;
                uint32_t j = r >> 2;
                uint64_t fp = (c == BUILT && j > 0u) ? {fp_call} : 0ULL;
                uint32_t pos = atomic_fetch_add_explicit(rec_len, 1u, memory_order_relaxed);
                if (uint64_t(pos) < params.rec_cap) {{
                    out_recs[pos].state_idx = uint32_t(idx);
                    out_recs[pos].slot_k = k;
                    out_recs[pos].iter_idx = iter_idx;
                    out_recs[pos].raw_r = r;
                    out_recs[pos].fp = fp;
                    ws_store_state(out_states, uint64_t(pos), t);
                }}
                iter_idx++;
                if (cursor_done(it)) break;
            }}
"#
        )
    } else {
        format!(
            r#"
            State t = s;
            uint32_t r = build(s, t, k, _cov);
            uint32_t c = r & 3u;
            uint32_t j = r >> 2;
            uint64_t fp = (c == BUILT && j > 0u) ? {fp_call} : 0ULL;
            uint32_t pos = atomic_fetch_add_explicit(rec_len, 1u, memory_order_relaxed);
            if (uint64_t(pos) < params.rec_cap) {{
                out_recs[pos].state_idx = uint32_t(idx);
                out_recs[pos].slot_k = k;
                out_recs[pos].iter_idx = 0u;
                out_recs[pos].raw_r = r;
                out_recs[pos].fp = fp;
                ws_store_state(out_states, uint64_t(pos), t);
            }}
"#
        )
    };

    let ro_filter_msl = crate::metal_rt::RO_FILTER_MSL;
    let mut out = format!(
        r#"
constant uint32_t ERR_INVARIANT = 1u;
constant uint32_t ERR_FRONTIER_FULL = 2u;
constant uint32_t ERR_ENCODING = 4u;
constant uint32_t ERR_TABLE_FULL = 8u;
constant uint32_t ERR_DEADLOCK = 16u;
constant uint32_t ERR_CAND_FULL = 64u;
{ro_filter_msl}

static inline uint64_t ws_splitmix64(uint64_t x) {{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}}

// ---------------------------------------------------------------------------
// Kernel 1: Fingerprint batch (`metal-fp` acceptance check)
// ---------------------------------------------------------------------------
struct FpParams {{
    uint64_t count;
}};

kernel void metal_fp_kernel(
    device const uint64_t* states [[buffer(0)]],
    device uint64_t* out_fps [[buffer(1)]],
    constant FpParams& params [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {{
    uint64_t idx = uint64_t(tid);
    if (idx >= params.count) return;
    State s = ws_load_state(states, idx);
    out_fps[idx] = fingerprint(s);
}}

// ---------------------------------------------------------------------------
// Kernel 2: GPU Expand -> Shared Candidate Buffer (Design A+ with S5 32-bit
// atomic-half RO filter + S4 coverage-first & random sampling hooks)
// ---------------------------------------------------------------------------
struct TgStats {{
    uint64_t gen_all;
    uint64_t gen_in;
    uint64_t fp_xor;
    uint64_t err_and_extra;
}};

struct ExpandParams {{
    uint64_t base;
    uint64_t count;
    uint64_t cand_cap;
    uint64_t table_cap;
    uint32_t filter_mode;
    uint32_t cov_enabled;
    uint32_t cov_words;
    uint32_t cov_target_k;
    uint32_t cov_sample_cap;
    uint32_t rand_sample_cap;
    uint64_t sample_mask;   // 0 = disabled; otherwise sample if (splitmix(idx^seed) & mask) == 0
    uint64_t sample_seed;
}};

struct RandSampleRec {{
    uint64_t state_idx;
    uint64_t fp;
    uint32_t mult;
    uint32_t flags; // bit 0 = dropped_by_filter, bit 1 = summary_sentinel
}};

static inline uint32_t ws_simd_reserve(device atomic_uint* counter, uint32_t simd_lane) {{
    uint64_t mask = uint64_t(simd_active_threads_mask());
    uint32_t count = uint32_t(popcount(mask));
    uint32_t rank = uint32_t(popcount(mask & ((1ULL << simd_lane) - 1ULL)));
    uint32_t leader = uint32_t(ctz(mask));
    uint32_t base = 0u;
    if (simd_lane == leader) {{
        base = atomic_fetch_add_explicit(counter, count, memory_order_relaxed);
    }}
    base = simd_broadcast(base, ushort(leader));
    return base + rank;
}}

kernel void metal_expand_emit_kernel(
    device const uint64_t* frontier [[buffer(0)]],
    device uint64_t* cand_fps [[buffer(1)]],
    device uint64_t* cand_states [[buffer(2)]],
    device atomic_uint* cand_len [[buffer(3)]],
    device TgStats* tg_out [[buffer(4)]],
    device const atomic_uint* visited_table [[buffer(5)]],
    constant ExpandParams& params [[buffer(6)]],
    constant uint32_t* cov_need [[buffer(7)]],
    device atomic_uint* cov_claimed [[buffer(8)]],
    device uint64_t* cov_sample_states [[buffer(9)]],
    device atomic_uint* cov_sample_len [[buffer(10)]],
    device RandSampleRec* rand_recs [[buffer(11)]],
    device uint64_t* rand_states [[buffer(12)]],
    device atomic_uint* rand_rec_len [[buffer(13)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {{
    uint64_t local_gen_all = 0ULL;
    uint64_t local_gen_in = 0ULL;
    uint64_t local_dropped_filt = 0ULL;
    uint32_t local_err = 0u;

    uint64_t idx = uint64_t(tid);
    if (idx < params.count) {{
        uint64_t global_idx = params.base + idx;
        bool is_rand = (params.sample_mask != 0ULL)
            && ((ws_splitmix64(global_idx ^ params.sample_seed) & params.sample_mask) == 0ULL);
        WsCovCtx _cov {{ cov_need, nullptr, params.cov_words, 0u, params.cov_enabled }};
        uint32_t _sym_br = 0u;

        State s = ws_load_state(frontier, global_idx);
        Mask m = enabled(s, _cov);
        uint32_t n_gen = 0u;
        for (uint32_t w = 0; w < MASK_WORDS; w++) {{
            uint64_t b = m.w[w];
            while (b != 0ULL) {{
                uint32_t k = w * 64u + uint32_t(ctz(b));
                b &= (b - 1ULL);
                if (params.cov_enabled != 0u) {{
                    ws_cov_mark(k, _cov);
                }}
                #define EMIT_SITE(fp, t, j) \
                    bool _dropped = (params.filter_mode != 0u && ro_table_contains(visited_table, params.table_cap, (fp))); \
                    if (is_rand) {{ \
                        uint32_t rpos = atomic_fetch_add_explicit(rand_rec_len, 1u, memory_order_relaxed); \
                        if (rpos < params.rand_sample_cap) {{ \
                            rand_recs[rpos].state_idx = global_idx; \
                            rand_recs[rpos].fp = (fp); \
                            rand_recs[rpos].mult = (j); \
                            rand_recs[rpos].flags = _dropped ? 1u : 0u; \
                            ws_store_state(rand_states, uint64_t(rpos), (t)); \
                        }} \
                    }} \
                    if (_dropped) {{ \
                        local_dropped_filt += uint64_t(j); \
                    }} else {{ \
                        uint32_t pos = ws_simd_reserve(cand_len, simd_lane); \
                        if (uint64_t(pos) < params.cand_cap) {{ \
                            cand_fps[pos] = (fp); \
                            ws_store_state(cand_states, uint64_t(pos), (t)); \
                        }} else {{ \
                            local_err |= ERR_CAND_FULL; \
                        }} \
                    }}
                {slot_expand_body}
                #undef EMIT_SITE
            }}
        }}
        if (n_gen == 0u && CHECK_DEADLOCK) {{
            local_err |= ERR_DEADLOCK;
        }}
        if (params.cov_enabled != 0u && _sym_br != 0u) {{
            ws_flush_sym_cov(_sym_br, _cov);
        }}
        if (is_rand) {{
            // Emit summary sentinel for this random-sampled state so CPU also checks 0-successor states,
            // gen_all, gen_in, deadlock, and encoding overflow!
            uint32_t rpos = atomic_fetch_add_explicit(rand_rec_len, 1u, memory_order_relaxed);
            if (rpos < params.rand_sample_cap) {{
                rand_recs[rpos].state_idx = global_idx;
                rand_recs[rpos].fp = (local_gen_all & 0xFFFFFFFFULL) | (local_gen_in << 32);
                rand_recs[rpos].mult = local_err;
                rand_recs[rpos].flags = 2u;
            }}
        }}
        if (params.cov_enabled != 0u && _cov.hit_pt != 0u) {{
            uint32_t pt = _cov.hit_pt - 1u;
            uint32_t prev = atomic_fetch_add_explicit(&cov_claimed[pt], 1u, memory_order_relaxed);
            if (prev < params.cov_target_k) {{
                uint32_t cpos = atomic_fetch_add_explicit(cov_sample_len, 1u, memory_order_relaxed);
                if (cpos < params.cov_sample_cap) {{
                    cov_sample_states[cpos] = global_idx;
                }}
            }}
        }}
    }}

    threadgroup uint64_t tg_ga[256];
    threadgroup uint64_t tg_gi[256];
    threadgroup uint64_t tg_df[256];
    threadgroup uint32_t tg_er[256];
    tg_ga[lid] = local_gen_all;
    tg_gi[lid] = local_gen_in;
    tg_df[lid] = local_dropped_filt;
    tg_er[lid] = local_err;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0u; s >>= 1) {{
        if (lid < s) {{
            tg_ga[lid] += tg_ga[lid + s];
            tg_gi[lid] += tg_gi[lid + s];
            tg_df[lid] += tg_df[lid + s];
            tg_er[lid] |= tg_er[lid + s];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (lid == 0u) {{
        tg_out[tgid].gen_all = tg_ga[0];
        tg_out[tgid].gen_in = tg_gi[0];
        tg_out[tgid].fp_xor = tg_df[0];
        tg_out[tgid].err_and_extra = uint64_t(tg_er[0]);
    }}
}}
"#
    );

    if include_verify {
        write!(
            out,
            r#"
// ---------------------------------------------------------------------------
// Kernel 3: S3 Build-Time Differential Check (fingerprint + invariants + enabled)
// ---------------------------------------------------------------------------
struct S3FuncParams {{
    uint64_t count;
}};

kernel void metal_s3_check_funcs_kernel(
    device const uint64_t* states [[buffer(0)]],
    device uint64_t* out_fps [[buffer(1)]],
    device uint32_t* out_invs [[buffer(2)]],
    device uint64_t* out_masks [[buffer(3)]],
    constant S3FuncParams& params [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {{
    uint64_t idx = uint64_t(tid);
    if (idx >= params.count) return;
    WsCovCtx _cov {{ nullptr, nullptr, 0u, 0u, 0u }};
    State s = ws_load_state(states, idx);
    out_fps[idx] = fingerprint(s);
    out_invs[idx] = invariants_hold(s);
    Mask m = enabled(s, _cov);
    uint64_t off = idx * uint64_t(MASK_WORDS);
    for (uint32_t w = 0; w < MASK_WORDS; w++) {{
        out_masks[off + w] = m.w[w];
    }}
}}

// ---------------------------------------------------------------------------
// Kernel 4: S3 & S4 Action-by-Action Differential Check + Exact Branch Bitmask
// ---------------------------------------------------------------------------
struct S3ActionParams {{
    uint64_t count;
    uint64_t rec_cap;
    uint32_t cov_words;
    uint32_t record_cov;
}};

struct S3ActionRec {{
    uint32_t state_idx;
    uint32_t slot_k;
    uint32_t iter_idx;
    uint32_t raw_r;
    uint64_t fp;
}};

kernel void metal_s3_check_actions_kernel(
    device const uint64_t* states [[buffer(0)]],
    device S3ActionRec* out_recs [[buffer(1)]],
    device uint64_t* out_states [[buffer(2)]],
    device atomic_uint* rec_len [[buffer(3)]],
    device atomic_uint* cov_bits [[buffer(4)]],
    constant S3ActionParams& params [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {{
    uint64_t idx = uint64_t(tid);
    if (idx >= params.count) return;
    WsCovCtx _cov {{ nullptr, (params.record_cov != 0u) ? cov_bits : nullptr, params.cov_words, 0u, params.record_cov }};
    uint32_t _sym_br = 0u;

    State s = ws_load_state(states, idx);
    Mask m = enabled(s, _cov);
    for (uint32_t w = 0; w < MASK_WORDS; w++) {{
        uint64_t b = m.w[w];
        while (b != 0ULL) {{
            uint32_t k = w * 64u + uint32_t(ctz(b));
            b &= (b - 1ULL);
            if (params.record_cov != 0u) {{
                ws_cov_mark(k, _cov);
            }}
            {s3_action_loop}
        }}
    }}
    if (params.record_cov != 0u && _sym_br != 0u) {{
        ws_flush_sym_cov(_sym_br, _cov);
    }}
}}

// ---------------------------------------------------------------------------
// Kernel 5: GPU-side Level Digest (verifies GPU and host compute identical
// [count, sum, xor] per-level digests whenever digests are enabled)
// ---------------------------------------------------------------------------
struct DigestParams {{
    uint64_t count;
}};

struct DigestTg {{
    uint64_t count;
    uint64_t sum;
    uint64_t xr;
}};

kernel void metal_level_digest_kernel(
    device const uint64_t* states [[buffer(0)]],
    device DigestTg* tg_out [[buffer(1)]],
    constant DigestParams& params [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {{
    uint64_t idx = uint64_t(tid);
    uint64_t lc = 0ULL;
    uint64_t ls = 0ULL;
    uint64_t lx = 0ULL;
    if (idx < params.count) {{
        State s = ws_load_state(states, idx);
        uint64_t h = fingerprint(s);
        lc = 1ULL;
        ls = h;
        lx = h;
    }}
    threadgroup uint64_t tg_c[256];
    threadgroup uint64_t tg_s[256];
    threadgroup uint64_t tg_x[256];
    tg_c[lid] = lc;
    tg_s[lid] = ls;
    tg_x[lid] = lx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = tg_size >> 1; step > 0u; step >>= 1) {{
        if (lid < step) {{
            tg_c[lid] += tg_c[lid + step];
            tg_s[lid] += tg_s[lid + step];
            tg_x[lid] ^= tg_x[lid + step];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (lid == 0u) {{
        tg_out[tgid].count = tg_c[0];
        tg_out[tgid].sum = tg_s[0];
        tg_out[tgid].xr = tg_x[0];
    }}
}}
"#
        )
        .unwrap();
    }

    if include_bench {
        write!(
            out,
            r#"
// ---------------------------------------------------------------------------
// Optional Benchmark Kernel (emitted ONLY for `metal-bench`)
// ---------------------------------------------------------------------------
struct RawBenchParams {{
    uint64_t base;
    uint64_t count;
}};

kernel void metal_expand_bench_kernel(
    device const uint64_t* frontier [[buffer(0)]],
    device TgStats* tg_out [[buffer(1)]],
    constant RawBenchParams& params [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {{
    uint64_t local_gen_all = 0ULL;
    uint64_t local_gen_in = 0ULL;
    uint64_t local_xor = 0ULL;
    uint32_t local_err = 0u;

    uint64_t idx = uint64_t(tid);
    if (idx < params.count) {{
        WsCovCtx _cov {{ nullptr, nullptr, 0u, 0u, 0u }};
        uint32_t _sym_br = 0u;
        State s = ws_load_state(frontier, params.base + idx);
        Mask m = enabled(s, _cov);
        uint32_t n_gen = 0u;
        for (uint32_t w = 0; w < MASK_WORDS; w++) {{
            uint64_t b = m.w[w];
            while (b != 0ULL) {{
                uint32_t k = w * 64u + uint32_t(ctz(b));
                b &= (b - 1ULL);
                #define EMIT_SITE(fp, t, j) if (((j) & 1u) != 0u) {{ local_xor ^= (fp); }}
                {slot_expand_body}
                #undef EMIT_SITE
            }}
        }}
        if (n_gen == 0u && CHECK_DEADLOCK) {{
            local_err |= ERR_DEADLOCK;
        }}
    }}

    threadgroup uint64_t tg_ga[256];
    threadgroup uint64_t tg_gi[256];
    threadgroup uint64_t tg_xr[256];
    threadgroup uint32_t tg_er[256];
    tg_ga[lid] = local_gen_all;
    tg_gi[lid] = local_gen_in;
    tg_xr[lid] = local_xor;
    tg_er[lid] = local_err;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0u; s >>= 1) {{
        if (lid < s) {{
            tg_ga[lid] += tg_ga[lid + s];
            tg_gi[lid] += tg_gi[lid + s];
            tg_xr[lid] ^= tg_xr[lid + s];
            tg_er[lid] |= tg_er[lid + s];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (lid == 0u) {{
        tg_out[tgid].gen_all = tg_ga[0];
        tg_out[tgid].gen_in = tg_gi[0];
        tg_out[tgid].fp_xor = tg_xr[0];
        tg_out[tgid].err_and_extra = uint64_t(tg_er[0]);
    }}
}}
"#
        )
        .unwrap();
    }

    out
}
