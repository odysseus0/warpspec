//! `syn`-based Rust-to-MSL translator for generated warpspec state machines.
//!
//! Translates the language-neutral core of any generated Rust model (`W`, `SLOTS`, `MASK_WORDS`,
//! `FAM`, `CHECK_DEADLOCK`, `enabled`, `build`, `cursor_done`, `constraint_holds`,
//! `constraint_checks_hold`, `invariants_hold`, `fmix`, `SYM_*`, `sym_field`, `canon`,
//! `fingerprint`) directly into native Metal Shading Language (MSL 3.1) with full 64-bit
//! buffer indexing (`uint64_t` / `ulong`) and SIMD-group reductions.

use std::collections::HashMap;
use std::fmt::Write;

use color_eyre::eyre::{Result, bail, eyre};
use syn::{
    BinOp, Block, Expr, ExprAssign, ExprBinary, ExprBlock, ExprBreak, ExprCall, ExprCast, ExprIf,
    ExprIndex, ExprLit, ExprLoop, ExprMatch, ExprMethodCall, ExprParen, ExprPath, ExprReference,
    ExprUnary, ExprWhile, File, FnArg, Item, ItemConst, ItemFn, Lit, Local, Pat, ReturnType, Stmt,
    Type, UnOp,
};

pub const MSL_TRANSLATOR_VERSION: &str = "msl-trans-v1.3";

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
    Other,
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

    fn msl_name(self) -> &'static str {
        match self {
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
            TyKind::Other => "uint64_t",
        }
    }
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
    tmp_counter: usize,
}

impl Emitter {
    fn new(meta: ModelMeta) -> Self {
        Self {
            meta,
            out: String::with_capacity(64 * 1024),
            env: vec![HashMap::new()],
            tmp_counter: 0,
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

    fn lookup(&self, name: &str) -> TyKind {
        for scope in self.env.iter().rev() {
            if let Some(&ty) = scope.get(name) {
                return ty;
            }
        }
        match name {
            "BUILT" | "CONSTRAINED" | "DISABLED" | "OVERFLOW" | "INV_EVAL_ERROR"
            | "INV_OVERFLOW" => TyKind::U32,
            "W" | "SLOTS" | "MASK_WORDS" | "FAM" => TyKind::Usize,
            "CHECK_DEADLOCK" => TyKind::Bool,
            _ => TyKind::U64,
        }
    }

    fn fresh_tmp(&mut self, prefix: &str) -> String {
        let id = self.tmp_counter;
        self.tmp_counter += 1;
        format!("_{prefix}_{id}")
    }

    fn parse_ty(&self, ty: &Type) -> TyKind {
        match ty {
            Type::Path(tp) => {
                let name = tp
                    .path
                    .segments
                    .last()
                    .map(|s| s.ident.to_string())
                    .unwrap_or_default();
                match name.as_str() {
                    "bool" => TyKind::Bool,
                    "u8" => TyKind::U8,
                    "u32" => TyKind::U32,
                    "i32" => TyKind::I32,
                    "u64" => TyKind::U64,
                    "i64" => TyKind::I64,
                    "usize" => TyKind::Usize,
                    "State" => TyKind::State,
                    _ => TyKind::Other,
                }
            }
            Type::Reference(r) => self.parse_ty(&r.elem),
            Type::Array(arr) => {
                let len_str = expr_to_simple_str(&arr.len);
                if len_str == "MASK_WORDS" {
                    TyKind::MaskArr
                } else if len_str == "FAM" {
                    TyKind::FamArr
                } else if len_str == "W" {
                    TyKind::State
                } else {
                    TyKind::Other
                }
            }
            _ => TyKind::Other,
        }
    }

    fn infer_expr_ty(&self, expr: &Expr) -> TyKind {
        match expr {
            Expr::Paren(p) => self.infer_expr_ty(&p.expr),
            Expr::Group(g) => self.infer_expr_ty(&g.expr),
            Expr::Lit(ExprLit { lit, .. }) => match lit {
                Lit::Bool(_) => TyKind::Bool,
                Lit::Int(li) => match li.suffix() {
                    "u8" => TyKind::U8,
                    "u32" => TyKind::U32,
                    "i32" => TyKind::I32,
                    "u64" => TyKind::U64,
                    "i64" => TyKind::I64,
                    "usize" => TyKind::Usize,
                    _ => TyKind::I64,
                },
                _ => TyKind::Other,
            },
            Expr::Path(p) => {
                let segs: Vec<String> = p.path.segments.iter().map(|s| s.ident.to_string()).collect();
                if segs.len() == 2 && segs[1] == "MAX" {
                    return match segs[0].as_str() {
                        "u8" => TyKind::U8,
                        "u32" => TyKind::U32,
                        "i32" => TyKind::I32,
                        "u64" => TyKind::U64,
                        "i64" => TyKind::I64,
                        _ => TyKind::U64,
                    };
                }
                if let Some(ident) = p.path.get_ident() {
                    self.lookup(&ident.to_string())
                } else {
                    TyKind::Other
                }
            }
            Expr::Cast(c) => self.parse_ty(&c.ty),
            Expr::Unary(u) => match u.op {
                UnOp::Not(_) => {
                    let inner = self.infer_expr_ty(&u.expr);
                    if inner == TyKind::Bool {
                        TyKind::Bool
                    } else {
                        inner
                    }
                }
                UnOp::Neg(_) => {
                    let inner = self.infer_expr_ty(&u.expr);
                    if inner.is_signed() {
                        inner
                    } else {
                        TyKind::I64
                    }
                }
                UnOp::Deref(_) => self.infer_expr_ty(&u.expr),
                _ => TyKind::Other,
            },
            Expr::Binary(b) => match b.op {
                BinOp::Eq(_)
                | BinOp::Ne(_)
                | BinOp::Lt(_)
                | BinOp::Le(_)
                | BinOp::Gt(_)
                | BinOp::Ge(_)
                | BinOp::And(_)
                | BinOp::Or(_) => TyKind::Bool,
                BinOp::BitAnd(_) | BinOp::BitOr(_) | BinOp::BitXor(_) => {
                    let lt = self.infer_expr_ty(&b.left);
                    if lt == TyKind::Bool {
                        TyKind::Bool
                    } else {
                        lt
                    }
                }
                _ => self.infer_expr_ty(&b.left),
            },
            Expr::If(eif) => {
                if let Some(Stmt::Expr(e, None)) = eif.then_branch.stmts.last() {
                    self.infer_expr_ty(e)
                } else {
                    TyKind::Other
                }
            }
            Expr::MethodCall(mc) => match mc.method.to_string().as_str() {
                "count_ones" | "trailing_zeros" | "leading_zeros" => TyKind::U32,
                "len" => TyKind::Usize,
                _ => self.infer_expr_ty(&mc.receiver),
            },
            Expr::Call(c) => {
                let name = expr_to_simple_str(&c.func);
                match name.as_str() {
                    "fmix" | "sym_field" | "fingerprint" => TyKind::U64,
                    "canon" => TyKind::State,
                    "constraint_holds" | "constraint_checks_hold" | "cursor_done" => TyKind::Bool,
                    "invariants_hold" | "build" => TyKind::U32,
                    "enabled" => TyKind::MaskArr,
                    _ => TyKind::U64,
                }
            }
            Expr::Index(idx) => {
                let base = expr_to_simple_str(&idx.expr);
                if base == "SYM_START" {
                    TyKind::U32
                } else {
                    TyKind::U64
                }
            }
            Expr::Reference(r) => self.infer_expr_ty(&r.expr),
            Expr::Repeat(rep) => {
                let ls = expr_to_simple_str(&rep.len);
                match ls.as_str() {
                    "W" => TyKind::State,
                    "MASK_WORDS" => TyKind::MaskArr,
                    "FAM" => TyKind::FamArr,
                    _ => TyKind::Other,
                }
            }
            Expr::Block(b) => {
                if let Some(Stmt::Expr(e, None)) = b.block.stmts.last() {
                    self.infer_expr_ty(e)
                } else {
                    TyKind::Other
                }
            }
            _ => TyKind::U64,
        }
    }

    fn emit_expr(&mut self, expr: &Expr, expected: Option<TyKind>) -> Result<String> {
        match expr {
            Expr::Paren(ExprParen { expr, .. }) => Ok(format!("({})", self.emit_expr(expr, expected)?)),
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
                    Ok(segs[0].clone())
                } else {
                    bail!("unsupported path expression: {}", segs.join("::"))
                }
            }
            Expr::Unary(ExprUnary { op, expr, .. }) => match op {
                UnOp::Deref(_) => self.emit_expr(expr, expected),
                UnOp::Neg(_) => {
                    // Handle negative i64::MIN literal directly
                    if let Expr::Lit(ExprLit { lit: Lit::Int(li), .. }) = &**expr
                        && li.base10_digits() == "9223372036854775808"
                    {
                        return Ok("(-9223372036854775807LL - 1LL)".into());
                    }
                    let inner = self.emit_expr(expr, expected)?;
                    Ok(format!("(-{inner})"))
                }
                UnOp::Not(_) => {
                    let inner_ty = self.infer_expr_ty(expr);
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
                    && self.infer_expr_ty(left) == TyKind::State
                    && self.infer_expr_ty(right) == TyKind::State
                {
                    let l = self.emit_expr(left, Some(TyKind::State))?;
                    let r = self.emit_expr(right, Some(TyKind::State))?;
                    return Ok(format!("ws_state_lt({l}, {r})"));
                }

                let lt = self.infer_expr_ty(left);
                let rt = self.infer_expr_ty(right);
                let operand_hint = match op {
                    BinOp::And(_) | BinOp::Or(_) => Some(TyKind::Bool),
                    BinOp::BitAnd(_) | BinOp::BitOr(_) | BinOp::BitXor(_) => {
                        if lt == TyKind::Bool || rt == TyKind::Bool || expected == Some(TyKind::Bool)
                        {
                            Some(TyKind::Bool)
                        } else if lt.is_int() {
                            Some(lt)
                        } else if rt.is_int() {
                            Some(rt)
                        } else {
                            expected
                        }
                    }
                    BinOp::Shl(_) | BinOp::Shr(_) => {
                        if lt.is_int() {
                            Some(lt)
                        } else {
                            expected.or(Some(TyKind::U64))
                        }
                    }
                    BinOp::Eq(_) | BinOp::Ne(_) | BinOp::Lt(_) | BinOp::Le(_) | BinOp::Gt(_)
                    | BinOp::Ge(_) => {
                        if lt == TyKind::Bool || rt == TyKind::Bool {
                            Some(TyKind::Bool)
                        } else if lt.is_int() && !matches!(&**left, Expr::Lit(_)) {
                            Some(lt)
                        } else if rt.is_int() && !matches!(&**right, Expr::Lit(_)) {
                            Some(rt)
                        } else {
                            Some(lt)
                        }
                    }
                    _ => {
                        if lt.is_int() && !matches!(&**left, Expr::Lit(_)) {
                            Some(lt)
                        } else if rt.is_int() && !matches!(&**right, Expr::Lit(_)) {
                            Some(rt)
                        } else {
                            expected.or(Some(TyKind::I64))
                        }
                    }
                };

                let l = self.emit_expr(left, operand_hint)?;
                let r_hint = if matches!(op, BinOp::Shl(_) | BinOp::Shr(_)) {
                    Some(TyKind::U32)
                } else {
                    operand_hint
                };
                let r = self.emit_expr(right, r_hint)?;

                let op_str = match op {
                    BinOp::Add(_) => "+",
                    BinOp::Sub(_) => "-",
                    BinOp::Mul(_) => "*",
                    BinOp::Div(_) => "/",
                    BinOp::Rem(_) => "%",
                    BinOp::And(_) => "&&",
                    BinOp::Or(_) => "||",
                    BinOp::BitXor(_) => "^",
                    BinOp::BitAnd(_) => "&",
                    BinOp::BitOr(_) => "|",
                    BinOp::Shl(_) => "<<",
                    BinOp::Shr(_) => ">>",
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
                    BinOp::ShlAssign(_) => "<<=",
                    BinOp::ShrAssign(_) => ">>=",
                    _ => bail!("unsupported binary op"),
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
                let dst = self.parse_ty(ty);
                let src = self.emit_expr(expr, None)?;
                Ok(format!("{}({src})", dst.msl_name()))
            }
            Expr::Index(ExprIndex { expr, index, .. }) => {
                let base_ty = self.infer_expr_ty(expr);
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
                let c = self.emit_expr(cond, Some(TyKind::Bool))?;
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
                let rty = self.infer_expr_ty(receiver);
                let recv = self.emit_expr(receiver, None)?;
                match m.as_str() {
                    "wrapping_add" => {
                        let arg = self.emit_expr(&args[0], Some(rty))?;
                        if rty == TyKind::I64 {
                            Ok(format!("int64_t(uint64_t({recv}) + uint64_t({arg}))"))
                        } else if rty == TyKind::I32 {
                            Ok(format!("int32_t(uint32_t({recv}) + uint32_t({arg}))"))
                        } else {
                            Ok(format!("({recv} + {arg})"))
                        }
                    }
                    "wrapping_sub" => {
                        let arg = self.emit_expr(&args[0], Some(rty))?;
                        if rty == TyKind::I64 {
                            Ok(format!("int64_t(uint64_t({recv}) - uint64_t({arg}))"))
                        } else if rty == TyKind::I32 {
                            Ok(format!("int32_t(uint32_t({recv}) - uint32_t({arg}))"))
                        } else {
                            Ok(format!("({recv} - {arg})"))
                        }
                    }
                    "wrapping_mul" => {
                        let arg = self.emit_expr(&args[0], Some(rty))?;
                        if rty == TyKind::I64 {
                            Ok(format!("int64_t(uint64_t({recv}) * uint64_t({arg}))"))
                        } else if rty == TyKind::I32 {
                            Ok(format!("int32_t(uint32_t({recv}) * uint32_t({arg}))"))
                        } else {
                            Ok(format!("({recv} * {arg})"))
                        }
                    }
                    "wrapping_shl" => {
                        let arg = self.emit_expr(&args[0], Some(TyKind::U32))?;
                        match rty {
                            TyKind::I64 => {
                                Ok(format!("int64_t(uint64_t({recv}) << (uint32_t({arg}) & 63u))"))
                            }
                            TyKind::I32 => {
                                Ok(format!("int32_t(uint32_t({recv}) << (uint32_t({arg}) & 31u))"))
                            }
                            TyKind::U32 => Ok(format!("(uint32_t({recv}) << (uint32_t({arg}) & 31u))")),
                            _ => Ok(format!("(uint64_t({recv}) << (uint32_t({arg}) & 63u))")),
                        }
                    }
                    "wrapping_shr" => {
                        let arg = self.emit_expr(&args[0], Some(TyKind::U32))?;
                        match rty {
                            TyKind::I64 => {
                                Ok(format!("(int64_t({recv}) >> (uint32_t({arg}) & 63u))"))
                            }
                            TyKind::I32 => {
                                Ok(format!("(int32_t({recv}) >> (uint32_t({arg}) & 31u))"))
                            }
                            TyKind::U32 => Ok(format!("(uint32_t({recv}) >> (uint32_t({arg}) & 31u))")),
                            _ => Ok(format!("(uint64_t({recv}) >> (uint32_t({arg}) & 63u))")),
                        }
                    }
                    "div_euclid" => {
                        let arg = self.emit_expr(&args[0], Some(TyKind::I64))?;
                        Ok(format!("ws_div_euclid_i64(int64_t({recv}), int64_t({arg}))"))
                    }
                    "rem_euclid" => {
                        let arg = self.emit_expr(&args[0], Some(TyKind::I64))?;
                        Ok(format!("ws_rem_euclid_i64(int64_t({recv}), int64_t({arg}))"))
                    }
                    "count_ones" => Ok(format!("uint32_t(popcount({recv}))")),
                    "trailing_zeros" => Ok(format!("uint32_t(ctz({recv}))")),
                    "leading_zeros" => {
                        if matches!(rty, TyKind::I32 | TyKind::U32) {
                            Ok(format!("uint32_t(clz(uint32_t({recv})))"))
                        } else {
                            Ok(format!("uint32_t(clz(uint64_t({recv})))"))
                        }
                    }
                    "abs" => Ok(format!("ws_abs_i64(int64_t({recv}))")),
                    "max" => {
                        let arg = self.emit_expr(&args[0], Some(rty))?;
                        Ok(format!("ws_max_i64(int64_t({recv}), int64_t({arg}))"))
                    }
                    "len" => {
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
                let mut rendered_args = Vec::with_capacity(args.len());
                for a in args {
                    rendered_args.push(self.emit_expr(a, None)?);
                }
                Ok(format!("{fname}({})", rendered_args.join(", ")))
            }
            Expr::Assign(ExprAssign { left, right, .. }) => {
                let lt = self.infer_expr_ty(left);
                let l = self.emit_expr(left, None)?;
                let r = self.emit_expr(right, Some(lt))?;
                Ok(format!("{l} = {r}"))
            }
            Expr::Repeat(rep) => {
                // `[0u64; W]`, `[0u64; MASK_WORDS]`, `[0u64; FAM]`
                let ty = expected.unwrap_or_else(|| {
                    let ls = expr_to_simple_str(&rep.len);
                    match ls.as_str() {
                        "W" => TyKind::State,
                        "MASK_WORDS" => TyKind::MaskArr,
                        "FAM" => TyKind::FamArr,
                        _ => TyKind::State,
                    }
                });
                Ok(format!("{}{{}}", ty.msl_name()))
            }
            other => bail!("unsupported expression in MSL translator: {:?}", std::mem::discriminant(other)),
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
                    "" => expected.unwrap_or(TyKind::U64),
                    other => bail!("unsupported integer suffix {other}"),
                };
                Ok(match ty {
                    TyKind::U64 | TyKind::Usize => format!("{digits}ULL"),
                    TyKind::I64 => format!("{digits}LL"),
                    TyKind::U32 | TyKind::U8 => format!("{digits}u"),
                    TyKind::I32 => digits.to_string(),
                    _ => format!("{digits}ULL"),
                })
            }
            _ => bail!("unsupported literal in MSL translator"),
        }
    }

    /// Emit a statement inside a function body. `break_as_return` translates `break 'b expr;` into `return expr;`.
    fn emit_stmt(&mut self, stmt: &Stmt, ind: &str, break_as_return: bool) -> Result<()> {
        match stmt {
            Stmt::Local(local) => self.emit_local(local, ind, break_as_return),
            Stmt::Expr(expr, _semi) => self.emit_expr_stmt(expr, ind, break_as_return),
            Stmt::Item(_) => Ok(()),
            Stmt::Macro(_) => bail!("unexpected macro stmt in generated model"),
        }
    }

    fn emit_local(&mut self, local: &Local, ind: &str, break_as_return: bool) -> Result<()> {
        let Some(init) = &local.init else {
            bail!("uninitialized let in generated model");
        };

        // Handle tuple destructuring:
        // 1) `let (mut a, mut b) = (e1, e2);` (dyadicmsgs gcd)
        // 2) `let (sw, so, ...) = SYM_MOVES[i];` (canon)
        if let Pat::Tuple(pt) = &local.pat {
            let names: Vec<String> = pt.elems.iter().map(pat_ident_name).collect::<Result<_>>()?;
            if let Expr::Tuple(et) = &*init.expr {
                for (name, elem_expr) in names.iter().zip(et.elems.iter()) {
                    let ty = self.infer_expr_ty(elem_expr);
                    let val = self.emit_expr(elem_expr, Some(ty))?;
                    self.bind(name, ty);
                    writeln!(self.out, "{ind}{} {name} = {val};", ty.msl_name()).unwrap();
                }
                return Ok(());
            }
            if let Expr::Index(idx) = &*init.expr
                && expr_to_simple_str(&idx.expr) == "SYM_MOVES"
            {
                let i_expr = self.emit_expr(&idx.index, Some(TyKind::U32))?;
                let tmp = self.fresh_tmp("mv");
                writeln!(self.out, "{ind}SymMove {tmp} = SYM_MOVES[{i_expr}];").unwrap();
                let fields = ["sw", "so", "width", "dw", "dof", "tab", "cw", "co", "cwidth", "cmin"];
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
                for ((name, fld), ty) in names.iter().zip(fields.iter()).zip(ftys.iter()) {
                    self.bind(name, *ty);
                    writeln!(self.out, "{ind}{} {name} = {tmp}.{fld};", ty.msl_name()).unwrap();
                }
                return Ok(());
            }
            bail!("unsupported tuple let destructuring");
        }

        let (name, ann_ty) = match &local.pat {
            Pat::Type(pt) => (pat_ident_name(&pt.pat)?, Some(self.parse_ty(&pt.ty))),
            other => (pat_ident_name(other)?, None),
        };

        // Special case: `let s = &canon(s);` in fingerprint()
        if name == "s"
            && matches!(&*init.expr, Expr::Reference(r) if matches!(&*r.expr, Expr::Call(c) if expr_to_simple_str(&c.func) == "canon"))
        {
            writeln!(self.out, "{ind}State _s_canon = canon(s);").unwrap();
            writeln!(self.out, "{ind}s = _s_canon;").unwrap();
            return Ok(());
        }

        // Special case: block-expression RHS `let v13: i64 = { ...; tail };`
        if let Expr::Block(ExprBlock { block, .. }) = &*init.expr {
            let ty = ann_ty.unwrap_or_else(|| self.infer_expr_ty(&init.expr));
            writeln!(self.out, "{ind}{} {name};", ty.msl_name()).unwrap();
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

        let ty = ann_ty.unwrap_or_else(|| self.infer_expr_ty(&init.expr));
        let val = self.emit_expr(&init.expr, Some(ty))?;
        self.bind(&name, ty);
        writeln!(self.out, "{ind}{} {name} = {val};", ty.msl_name()).unwrap();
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
                let c = self.emit_expr(cond, Some(TyKind::Bool))?;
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
                let c = self.emit_expr(cond, Some(TyKind::Bool))?;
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
        if self.meta.fam > 0 {
            writeln!(
                self.out,
                "static inline uint32_t build(State s, thread State& t, uint32_t k, thread FamCursor& it) {{"
            )
            .unwrap();
        } else {
            writeln!(
                self.out,
                "static inline uint32_t build(State s, thread State& t, uint32_t k) {{"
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

        // Expect `match k { ... }` as the single expression in `build`
        let Some(Stmt::Expr(Expr::Match(ExprMatch { arms, .. }), None)) = f.block.stmts.last()
        else {
            bail!("expected `match k {{ ... }}` in build()");
        };

        writeln!(self.out, "    switch (k) {{").unwrap();
        for arm in arms {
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
        Ok(())
    }

    fn emit_regular_fn(&mut self, f: &ItemFn, name: &str) -> Result<()> {
        let ret_ty = match &f.sig.output {
            ReturnType::Default => TyKind::Other,
            ReturnType::Type(_, ty) => self.parse_ty(ty),
        };
        let mut params = Vec::new();
        self.push_scope();
        for arg in &f.sig.inputs {
            if let FnArg::Typed(pt) = arg {
                let pname = pat_ident_name(&pt.pat)?;
                let pty = self.parse_ty(&pt.ty);
                // Skip empty Params
                if pname == "p" && pty == TyKind::Other {
                    continue;
                }
                self.bind(&pname, pty);
                params.push(format!("{} {pname}", pty.msl_name()));
            }
        }
        writeln!(
            self.out,
            "static inline {} {name}({}) {{",
            ret_ty.msl_name(),
            params.join(", ")
        )
        .unwrap();
        self.emit_fn_body_returning(&f.block, ret_ty, "    ")?;
        self.pop_scope();
        writeln!(self.out, "}}\n").unwrap();
        Ok(())
    }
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
        Expr::Lit(ExprLit { lit: Lit::Int(li), .. }) => Ok(li.base10_parse()?),
        _ => bail!("expected integer literal for const {}", c.ident),
    }
}

fn parse_const_bool(c: &ItemConst) -> Result<bool> {
    match &*c.expr {
        Expr::Lit(ExprLit { lit: Lit::Bool(b), .. }) => Ok(b.value),
        _ => bail!("expected bool literal for const {}", c.ident),
    }
}

fn parse_const_u32_expr(expr: &Expr) -> Result<u32> {
    match expr {
        Expr::Lit(ExprLit { lit: Lit::Int(li), .. }) => Ok(li.base10_parse()?),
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
        Expr::Lit(ExprLit { lit: Lit::Int(li), .. }) => Ok(li.base10_parse()?),
        Expr::Paren(p) => parse_u64_lit(&p.expr),
        _ => bail!("expected u64 literal"),
    }
}

fn parse_i64_lit(expr: &Expr) -> Result<i64> {
    match expr {
        Expr::Lit(ExprLit { lit: Lit::Int(li), .. }) => Ok(li.base10_parse()?),
        Expr::Unary(ExprUnary { op: UnOp::Neg(_), expr, .. }) => Ok(-parse_i64_lit(expr)?),
        Expr::Paren(p) => parse_i64_lit(&p.expr),
        _ => bail!("expected i64 literal"),
    }
}

/// Translate a generated warpspec Rust model source into complete MSL compute shader source.
pub fn translate_model_to_msl(rust_src: &str) -> Result<String> {
    // Strip `pub mod trace` (and any preceding attributes/doc-comments attached to it) so syn parses
    // only the state machine core fast.
    let core_src = if let Some(pos) = rust_src.find("pub mod trace") {
        let mut cut = pos;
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
        cut = lines[..keep].iter().map(|l| l.len() + 1).sum::<usize>().min(pos);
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
                        }
                    }
                    _ => {}
                }
                consts.insert(name, c);
            }
            Item::Fn(f) => {
                let name = f.sig.ident.to_string();
                match name.as_str() {
                    "canon" => meta.has_canon = true,
                    "constraint_holds" => meta.has_residual = true,
                    "constraint_checks_hold" => meta.has_residual_checks = true,
                    _ => {}
                }
                fns.insert(name, f);
            }
            _ => {}
        }
    }

    if meta.w == 0 {
        bail!("generated model missing `pub const W: usize`");
    }

    let w = meta.w;
    let mask_words = meta.mask_words;
    let fam = meta.fam;
    let check_deadlock = meta.check_deadlock;
    let inv_eval_error = meta.inv_eval_error;
    let inv_overflow = meta.inv_overflow;

    let mut em = Emitter::new(meta);

    // Header, types, and exact Rust arithmetic helpers
    write!(
        em.out,
        r#"// Auto-translated by {MSL_TRANSLATOR_VERSION} from generated Rust state machine.
#include <metal_stdlib>
using namespace metal;

constant uint32_t W = {w}u;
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
static inline bool ws_state_lt(State a, State b) {
    for (uint32_t i = 0; i < W; i++) {
        if (a.w[i] != b.w[i]) return a.w[i] < b.w[i];
    }
    return false;
}

static inline int64_t ws_div_euclid_i64(int64_t a, int64_t b) {
    if (b == 0) return 0;
    int64_t q = a / b;
    int64_t r = a % b;
    if (r < 0) q += (b > 0 ? -1LL : 1LL);
    return q;
}

static inline int64_t ws_rem_euclid_i64(int64_t a, int64_t b) {
    if (b == 0) return 0;
    int64_t r = a % b;
    if (r < 0) r += (b > 0 ? b : -b);
    return r;
}

static inline int64_t ws_abs_i64(int64_t a) {
    return a < 0 ? int64_t(0ULL - uint64_t(a)) : a;
}

static inline int64_t ws_max_i64(int64_t a, int64_t b) {
    return a > b ? a : b;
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
        if let Some(c) = consts.get("SYM_KEEP")
            && let Expr::Array(outer) = &*c.expr
        {
            write!(em.out, "constant uint64_t SYM_KEEP[{}][{w}] = {{", outer.elems.len()).unwrap();
            for row in &outer.elems {
                em.out.push_str("{");
                if let Expr::Array(inner) = row {
                    for (j, val) in inner.elems.iter().enumerate() {
                        if j > 0 {
                            em.out.push_str(", ");
                        }
                        let v = parse_u64_lit(val)?;
                        write!(em.out, "{v:#x}ULL").unwrap();
                    }
                }
                em.out.push_str("}, ");
            }
            em.out.push_str("};\n");
        }
        if let Some(c) = consts.get("SYM_START")
            && let Expr::Array(arr) = &*c.expr
        {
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
        if let Some(c) = consts.get("SYM_MOVES")
            && let Expr::Array(arr) = &*c.expr
        {
            write!(em.out, "constant SymMove SYM_MOVES[{}] = {{\n", arr.elems.len()).unwrap();
            for elem in &arr.elems {
                if let Expr::Tuple(tup) = elem {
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
            }
            em.out.push_str("};\n");
        }
        if let Some(c) = consts.get("SYM_TAB")
            && let Expr::Array(arr) = &*c.expr
        {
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

    // Emit functions in dependency order
    if let Some(f) = fns.get("fmix") {
        em.emit_regular_fn(f, "fmix")?;
    }
    if let Some(f) = fns.get("sym_field") {
        em.emit_regular_fn(f, "sym_field")?;
    }
    if let Some(f) = fns.get("canon") {
        em.emit_regular_fn(f, "canon")?;
    }
    if let Some(f) = fns.get("fingerprint") {
        em.emit_regular_fn(f, "fingerprint")?;
    }
    if let Some(f) = fns.get("constraint_checks_hold") {
        em.emit_regular_fn(f, "constraint_checks_hold")?;
    }
    if let Some(f) = fns.get("constraint_holds") {
        em.emit_regular_fn(f, "constraint_holds")?;
    }
    if let Some(f) = fns.get("invariants_hold") {
        em.emit_regular_fn(f, "invariants_hold")?;
    }
    if let Some(f) = fns.get("cursor_done") {
        em.emit_regular_fn(f, "cursor_done")?;
    }
    if let Some(f) = fns.get("enabled") {
        em.emit_regular_fn(f, "enabled")?;
    }
    if let Some(f) = fns.get("build") {
        em.emit_build_fn(f)?;
    }

    // Append generic compute kernels parameterized by the translated model functions above!
    em.out.push_str(&generate_model_kernels(fam > 0));
    Ok(em.out)
}

fn generate_model_kernels(has_family: bool) -> String {
    let slot_expand_body = if has_family {
        r#"
            FamCursor it{};
            while (true) {
                State t = s;
                uint32_t r = build(s, t, k, it);
                uint32_t c = r & 3u;
                if (c != DISABLED) {
                    uint32_t j = r >> 2;
                    if (j > 0u) {
                        n_gen += j;
                        local_gen_all += uint64_t(j);
                        if (c == BUILT) {
                            local_gen_in += uint64_t(j);
                            uint64_t fp = fingerprint(t);
                            EMIT_SITE(fp, t, j)
                        } else if (c == OVERFLOW) {
                            local_err |= ERR_ENCODING;
                        }
                    }
                }
                if (cursor_done(it)) {
                    break;
                }
            }
"#
    } else {
        r#"
            State t = s;
            uint32_t r = build(s, t, k);
            uint32_t c = r & 3u;
            if (c != DISABLED) {
                uint32_t j = r >> 2;
                if (j > 0u) {
                    n_gen += j;
                    local_gen_all += uint64_t(j);
                    if (c == BUILT) {
                        local_gen_in += uint64_t(j);
                        uint64_t fp = fingerprint(t);
                        EMIT_SITE(fp, t, j)
                    } else if (c == OVERFLOW) {
                        local_err |= ERR_ENCODING;
                    }
                }
            }
"#
    };

    format!(
        r#"
constant uint32_t ERR_INVARIANT = 1u;
constant uint32_t ERR_FRONTIER_FULL = 2u;
constant uint32_t ERR_ENCODING = 4u;
constant uint32_t ERR_TABLE_FULL = 8u;
constant uint32_t ERR_DEADLOCK = 16u;
constant uint32_t ERR_CAND_FULL = 64u;
constant uint32_t MAX_PROBE_RO = 65536u;

static inline uint64_t slot_of_u64(uint64_t fp, uint64_t cap) {{
    uint64_t hi = fp >> 32;
    // Exact 128-bit product ((fp >> 32) * cap) >> 32 using 64-bit mulhi + lo
    uint64_t lo = hi * cap;
    uint64_t mh = mulhi(hi, cap);
    return (mh << 32) | (lo >> 32);
}}

/// Read-only probe against the shared visited hash table.
/// Returns true ONLY if exact 64-bit key `fp` is observed in the table; returns false on empty slot
/// or probe limit (any uncertainty survives to the exact CPU stage).
static inline bool ro_table_contains(device const uint64_t* table, uint64_t cap, uint64_t fp) {{
    uint64_t i = slot_of_u64(fp, cap);
    uint32_t probes = (cap < uint64_t(MAX_PROBE_RO)) ? uint32_t(cap) : MAX_PROBE_RO;
    for (uint32_t p = 0; p < probes; p++) {{
        uint64_t cur = table[i];
        if (cur == fp) return true;
        if (cur == 0ULL) return false;
        i++;
        if (i == cap) i = 0ULL;
    }}
    return false;
}}

// ---------------------------------------------------------------------------
// Kernel 1: Fingerprint batch (`metal-fp` acceptance check & GPU FP bench)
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
// Kernel 2: Raw GPU expand + fingerprint benchmark (no candidate buffer writes)
// Measures pure arithmetic ceiling of expand + fingerprint on the GPU.
// ---------------------------------------------------------------------------
struct RawBenchParams {{
    uint64_t base;
    uint64_t count;
}};

struct TgStats {{
    uint64_t gen_all;
    uint64_t gen_in;
    uint64_t fp_xor;
    uint64_t err_and_extra;
}};

kernel void metal_expand_bench_kernel(
    device const uint64_t* frontier [[buffer(0)]],
    device TgStats* tg_out [[buffer(1)]],
    constant RawBenchParams& params [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {{
    uint64_t local_gen_all = 0ULL;
    uint64_t local_gen_in = 0ULL;
    uint64_t local_xor = 0ULL;
    uint32_t local_err = 0u;

    uint64_t idx = uint64_t(tid);
    if (idx < params.count) {{
        State s = ws_load_state(frontier, params.base + idx);
        Mask m = enabled(s);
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

    // Reduce across threadgroup (supports full 64-bit sums/xors cleanly in MSL 3.1)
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

// ---------------------------------------------------------------------------
// Kernel 3: GPU Expand -> Shared Candidate Buffer (Design A & A+ with optional RO filter)
// When params.filter_mode == 1, drops candidates already found in `visited_table`
// via lock-free read-only probe before emitting into `cand_fps` / `cand_states`.
// ---------------------------------------------------------------------------
struct ExpandParams {{
    uint64_t base;
    uint64_t count;
    uint64_t cand_cap;
    uint64_t table_cap;
    uint32_t filter_mode; // 0 = no filter (Design A), 1 = read-only table filter (Design A+)
    uint32_t _pad;
}};

/// SIMD-group coalesced reservation from a global 32-bit atomic counter.
/// Safe inside arbitrarily divergent control flow (`simd_active_threads_mask` includes only
/// the lanes currently executing this call). Reduces global atomic contention by up to 32x.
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
    device const uint64_t* visited_table [[buffer(5)]],
    constant ExpandParams& params [[buffer(6)]],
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
        State s = ws_load_state(frontier, params.base + idx);
        Mask m = enabled(s);
        uint32_t n_gen = 0u;
        for (uint32_t w = 0; w < MASK_WORDS; w++) {{
            uint64_t b = m.w[w];
            while (b != 0ULL) {{
                uint32_t k = w * 64u + uint32_t(ctz(b));
                b &= (b - 1ULL);
                #define EMIT_SITE(fp, t, j) \
                    if (params.filter_mode != 0u && ro_table_contains(visited_table, params.table_cap, (fp))) {{ \
                        local_dropped_filt += uint64_t(j); \
                    }} else {{ \
                        if (atomic_load_explicit(cand_len, memory_order_relaxed) >= uint32_t(params.cand_cap)) {{ \
                            local_err |= ERR_CAND_FULL; \
                        }} else {{ \
                            uint32_t pos = ws_simd_reserve(cand_len, simd_lane); \
                            if (uint64_t(pos) < params.cand_cap) {{ \
                                cand_fps[pos] = (fp); \
                                ws_store_state(cand_states, uint64_t(pos), (t)); \
                            }} else {{ \
                                local_err |= ERR_CAND_FULL; \
                            }} \
                        }} \
                    }}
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

// ---------------------------------------------------------------------------
// Kernel 4: Design B — GPU Expand + Radix Partition Histogram & Scatter
// Partitions candidates by top `part_bits` of `fp` (P = 1 << part_bits <= 256)
// so each CPU thread owns a cache-sized partition table with ZERO atomics.
// ---------------------------------------------------------------------------
struct PartParams {{
    uint64_t base;
    uint64_t count;
    uint64_t cand_cap;
    uint32_t part_bits; // e.g. 8 -> 256 partitions
    uint32_t _pad;
}};

kernel void metal_part_count_kernel(
    device const uint64_t* frontier [[buffer(0)]],
    device atomic_uint* part_counts [[buffer(1)]],
    device TgStats* tg_out [[buffer(2)]],
    constant PartParams& params [[buffer(3)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {{
    uint num_parts = 1u << params.part_bits;
    uint shift = 64u - params.part_bits;
    threadgroup atomic_uint local_hist[256];
    for (uint i = lid; i < num_parts; i += tg_size) {{
        atomic_store_explicit(&local_hist[i], 0u, memory_order_relaxed);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t local_gen_all = 0ULL;
    uint64_t local_gen_in = 0ULL;
    uint32_t local_err = 0u;

    uint64_t idx = uint64_t(tid);
    if (idx < params.count) {{
        State s = ws_load_state(frontier, params.base + idx);
        Mask m = enabled(s);
        uint32_t n_gen = 0u;
        for (uint32_t w = 0; w < MASK_WORDS; w++) {{
            uint64_t b = m.w[w];
            while (b != 0ULL) {{
                uint32_t k = w * 64u + uint32_t(ctz(b));
                b &= (b - 1ULL);
                #define EMIT_SITE(fp, t, j) \
                    uint32_t bucket = uint32_t((fp) >> shift); \
                    atomic_fetch_add_explicit(&local_hist[bucket], 1u, memory_order_relaxed);
                {slot_expand_body}
                #undef EMIT_SITE
            }}
        }}
        if (n_gen == 0u && CHECK_DEADLOCK) {{
            local_err |= ERR_DEADLOCK;
        }}
    }}

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lid; i < num_parts; i += tg_size) {{
        uint c = atomic_load_explicit(&local_hist[i], memory_order_relaxed);
        if (c > 0u) {{
            atomic_fetch_add_explicit(&part_counts[i], c, memory_order_relaxed);
        }}
    }}

    threadgroup uint64_t tg_ga[256];
    threadgroup uint64_t tg_gi[256];
    threadgroup uint32_t tg_er[256];
    tg_ga[lid] = local_gen_all;
    tg_gi[lid] = local_gen_in;
    tg_er[lid] = local_err;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0u; s >>= 1) {{
        if (lid < s) {{
            tg_ga[lid] += tg_ga[lid + s];
            tg_gi[lid] += tg_gi[lid + s];
            tg_er[lid] |= tg_er[lid + s];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (lid == 0u) {{
        tg_out[tgid].gen_all = tg_ga[0];
        tg_out[tgid].gen_in = tg_gi[0];
        tg_out[tgid].fp_xor = 0ULL;
        tg_out[tgid].err_and_extra = uint64_t(tg_er[0]);
    }}
}}

kernel void metal_part_scatter_kernel(
    device const uint64_t* frontier [[buffer(0)]],
    device uint64_t* cand_fps [[buffer(1)]],
    device uint64_t* cand_states [[buffer(2)]],
    device atomic_uint* part_cursors [[buffer(3)]],
    constant PartParams& params [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {{
    uint shift = 64u - params.part_bits;
    uint64_t idx = uint64_t(tid);
    if (idx >= params.count) return;
    State s = ws_load_state(frontier, params.base + idx);
    Mask m = enabled(s);
    uint32_t n_gen = 0u;
    uint64_t local_gen_all = 0ULL;
    uint64_t local_gen_in = 0ULL;
    uint32_t local_err = 0u;
    for (uint32_t w = 0; w < MASK_WORDS; w++) {{
        uint64_t b = m.w[w];
        while (b != 0ULL) {{
            uint32_t k = w * 64u + uint32_t(ctz(b));
            b &= (b - 1ULL);
            #define EMIT_SITE(fp, t, j) \
                uint32_t bucket = uint32_t((fp) >> shift); \
                uint32_t pos = atomic_fetch_add_explicit(&part_cursors[bucket], 1u, memory_order_relaxed); \
                if (uint64_t(pos) < params.cand_cap) {{ \
                    cand_fps[pos] = (fp); \
                    ws_store_state(cand_states, uint64_t(pos), (t)); \
                }}
            {slot_expand_body}
            #undef EMIT_SITE
        }}
    }}
    (void)n_gen; (void)local_gen_all; (void)local_gen_in; (void)local_err;
}}
"#
    )
}
