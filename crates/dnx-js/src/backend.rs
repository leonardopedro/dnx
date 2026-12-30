//! Lower `CoreExpr` to the shared dnx core λ-IR
//! `dnx_ast::Ast<NixPrimVal, NixPrimFun>`.
//!
//! Every binder is alpha-renamed to a globally unique name and its uses are
//! wrapped with `Era` (0 uses), a direct wire (1 use), or a `Rep` chain (N uses)
//! so `dnx-elab::pass1` accepts the term as linear.

use std::sync::Arc;

use dnx_ast::{Ast, HandlerBranch};
use dnx_prim::prim::{NixPrimFun, NixPrimVal};

use crate::ir::{BinOp, CoreExpr, Literal, LowerError, Span, UnaryOp};

type E = Ast<NixPrimVal, NixPrimFun>;
type Name = Arc<str>;

fn prim_fun(name: &str) -> E {
    E::Fun(NixPrimFun::Builtin(Arc::from(name)))
}

fn app(f: E, x: E) -> E {
    E::App(Box::new(f), Box::new(x))
}

fn app2(f: E, a: E, b: E) -> E {
    app(app(f, a), b)
}

fn app3(f: E, a: E, b: E, c: E) -> E {
    app(app2(f, a, b), c)
}

fn number_val(n: f64) -> NixPrimVal {
    if n.is_finite() && n.fract() == 0.0 && n >= (i64::MIN as f64) && n < (i64::MAX as f64) {
        NixPrimVal::Int(n as i64)
    } else {
        NixPrimVal::Float(n)
    }
}

struct AstLowerer {
    next_id: usize,
    env: Vec<(String, Name)>,
}

impl AstLowerer {
    fn new() -> Self {
        Self {
            next_id: 0,
            env: Vec::new(),
        }
    }

    fn fresh(&mut self, base: &str) -> Name {
        let id = self.next_id;
        self.next_id += 1;
        let clean: String = base
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        Arc::from(format!("{clean}__js{id}").as_str())
    }

    fn resolve(&self, name: &str) -> Option<Name> {
        self.env
            .iter()
            .rev()
            .find(|(src, _)| src == name)
            .map(|(_, target)| target.clone())
    }

    fn lower_binder(
        &mut self,
        source_name: &str,
        body: &CoreExpr,
    ) -> Result<(Name, E), LowerError> {
        let fresh = self.fresh(source_name);
        self.env.push((source_name.to_string(), fresh.clone()));
        let body_ast = self.lower(body);
        self.env.pop();
        let body_ast = body_ast?;
        let uses = count_uses(&body_ast, &fresh);
        let wrapped = wrap_uses(fresh.clone(), uses, body_ast);
        Ok((fresh, wrapped))
    }

    fn lower(&mut self, expr: &CoreExpr) -> Result<E, LowerError> {
        Ok(match expr {
            CoreExpr::Lit(Literal::Null) => E::Val(NixPrimVal::Null),
            CoreExpr::Lit(Literal::Bool(b)) => E::Val(NixPrimVal::Bool(*b)),
            CoreExpr::Lit(Literal::Number(n)) => E::Val(number_val(*n)),
            CoreExpr::Lit(Literal::String(s)) => E::Val(NixPrimVal::Str(Arc::from(s.as_str()))),

            CoreExpr::Var(name) => {
                if let Some(prim) = name.strip_prefix("__jsprim_") {
                    return Ok(prim_fun(prim));
                }
                let resolved = self.resolve(name).ok_or_else(|| {
                    LowerError::unsupported(
                        crate::ir::Span::default(),
                        format!("unbound variable `{name}` in dnx lowering"),
                    )
                })?;
                E::Name(resolved)
            }

            CoreExpr::Lam(param, body) => {
                let (fresh, wrapped) = self.lower_binder(param, body)?;
                E::Abs(fresh, Box::new(wrapped))
            }

            CoreExpr::App(f, x) => {
                let f_ast = self.lower(f)?;
                let x_ast = self.lower(x)?;
                E::App(Box::new(f_ast), Box::new(x_ast))
            }

            CoreExpr::Let(name, val, body) => {
                // `(λx. body) val` — the same shape Nix/Python `let` uses.
                let val_ast = self.lower(val)?;
                let (fresh, wrapped) = self.lower_binder(name, body)?;
                E::App(
                    Box::new(E::Abs(fresh, Box::new(wrapped))),
                    Box::new(val_ast),
                )
            }

            CoreExpr::Fix(inner) => {
                let inner_ast = self.lower(inner)?;
                E::Fix(Box::new(inner_ast))
            }

            CoreExpr::If(cond, then_br, else_br) => {
                // `((js_truthy cond) then else)`: js_truthy returns a tagged
                // Bool PrimVal, which dnx-core coerces to a Church bool when
                // applied to the two branches.
                let c = self.lower(cond)?;
                let t = self.lower(then_br)?;
                let e = self.lower(else_br)?;
                app3(prim_fun("js_truthy"), c, t, e)
            }

            CoreExpr::BinOp(op, lhs, rhs) => {
                let name = match op {
                    BinOp::Add => "js_add",
                    BinOp::Sub => "js_sub",
                    BinOp::Mul => "js_mul",
                    BinOp::Div => "js_div",
                    BinOp::Mod => "js_mod",
                    BinOp::Exp => "js_exp",
                    BinOp::StrictEq => "js_strict_eq",
                    BinOp::StrictNeq => "js_strict_ne",
                    BinOp::LooseEq => "js_loose_eq",
                    BinOp::LooseNeq => "js_loose_ne",
                    BinOp::Lt => "js_lt",
                    BinOp::Lte => "js_le",
                    BinOp::Gt => "js_gt",
                    BinOp::Gte => "js_ge",
                    BinOp::And => "js_and",
                    BinOp::Or => "js_or",
                    BinOp::BitAnd => "js_bit_and",
                    BinOp::BitOr => "js_bit_or",
                    BinOp::BitXor => "js_bit_xor",
                    BinOp::Shl => "js_shl",
                    BinOp::Shr => "js_shr",
                    BinOp::UShr => "js_ushr",
                    BinOp::In => "js_in",
                };
                let l = self.lower(lhs)?;
                let r = self.lower(rhs)?;
                app2(prim_fun(name), l, r)
            }

            CoreExpr::UnaryOp(op, arg) => {
                // `typeof obj.field` must read `"undefined"` for a missing own
                // property, which the shared null/undefined value cannot tell
                // apart from a property holding null.
                if matches!(op, UnaryOp::Typeof) {
                    if let CoreExpr::FieldAccess(rec, field) = arg.as_ref() {
                        let r = self.lower(rec)?;
                        let key_val = E::Val(NixPrimVal::Str(Arc::from(field.as_str())));
                        return Ok(app2(prim_fun("js_typeof_field"), r, key_val));
                    }
                }
                let name = match op {
                    UnaryOp::Neg => "js_neg",
                    UnaryOp::Pos => "js_pos",
                    UnaryOp::Not => "js_not",
                    UnaryOp::BitNot => "js_bit_not",
                    UnaryOp::Typeof => "js_typeof",
                    UnaryOp::Length => "js_length",
                };
                let a = self.lower(arg)?;
                app(prim_fun(name), a)
            }

            CoreExpr::Record(fields) => {
                let mut set = E::Fun(NixPrimFun::EmptyAttrSet);
                for (key, value) in fields {
                    let v = self.lower(value)?;
                    let key_val = E::Val(NixPrimVal::Str(Arc::from(key.as_str())));
                    set = app(app2(E::Fun(NixPrimFun::Insert), set, key_val), v);
                }
                set
            }

            CoreExpr::FieldAccess(rec, field) => {
                let r = self.lower(rec)?;
                let key_val = E::Val(NixPrimVal::Str(Arc::from(field.as_str())));
                app2(prim_fun("js_field"), r, key_val)
            }

            CoreExpr::Index(rec, index) => {
                // Use the runtime dispatcher for every element read: the
                // receiver may be an array (attrset), a string, or a list,
                // and Nix `select` only accepts attrsets.
                let r = self.lower(rec)?;
                let idx = self.lower(index)?;
                app2(prim_fun("js_index"), r, idx)
            }

            CoreExpr::List(items) => {
                // Arrays are records with numeric keys and a `length` field.
                // This keeps indexing and `.length` on the working attrset
                // primitives; Scott lists hang in the current dnx reducer.
                let mut set = E::Fun(NixPrimFun::EmptyAttrSet);
                for (idx, item) in items.iter().enumerate() {
                    let v = self.lower(item)?;
                    let key_val = E::Val(NixPrimVal::Str(Arc::from(idx.to_string().as_str())));
                    set = app(app2(E::Fun(NixPrimFun::Insert), set, key_val), v);
                }
                let len_key = E::Val(NixPrimVal::Str(Arc::from("length")));
                let len_val = E::Val(NixPrimVal::Int(items.len() as i64));
                let set = app(app2(E::Fun(NixPrimFun::Insert), set, len_key), len_val);
                let mark_key = E::Val(NixPrimVal::Str(Arc::from(crate::runtime::ARRAY_MARKER)));
                let mark_val = E::Val(NixPrimVal::Bool(true));
                app(app2(E::Fun(NixPrimFun::Insert), set, mark_key), mark_val)
            }

            CoreExpr::Effect(label, args) => {
                let mut list = E::Name(Arc::from("nil"));
                for arg in args.iter().rev() {
                    let v = self.lower(arg)?;
                    list = app2(E::Name(Arc::from("cons")), v, list);
                }
                E::Perform(Arc::from(label.as_str()), Box::new(list))
            }
        })
    }
}

fn core_expr_size(expr: &CoreExpr) -> usize {
    match expr {
        CoreExpr::Lit(_) | CoreExpr::Var(_) => 1,
        CoreExpr::Lam(_, b) | CoreExpr::Fix(b) => 1 + core_expr_size(b),
        CoreExpr::Let(_, v, b) => 1 + core_expr_size(v) + core_expr_size(b),
        CoreExpr::App(f, x) | CoreExpr::BinOp(_, f, x) | CoreExpr::Index(f, x) => {
            1 + core_expr_size(f) + core_expr_size(x)
        }
        CoreExpr::UnaryOp(_, i) | CoreExpr::FieldAccess(i, _) => 1 + core_expr_size(i),
        CoreExpr::If(c, t, e) => 1 + core_expr_size(c) + core_expr_size(t) + core_expr_size(e),
        CoreExpr::Record(fields) => 1 + fields.values().map(core_expr_size).sum::<usize>(),
        CoreExpr::List(items) => 1 + items.iter().map(core_expr_size).sum::<usize>(),
        CoreExpr::Effect(_, args) => 1 + args.iter().map(core_expr_size).sum::<usize>(),
    }
}

fn bound_names(expr: &CoreExpr, out: &mut std::collections::HashSet<String>) {
    match expr {
        CoreExpr::Lit(_) | CoreExpr::Var(_) => {}
        CoreExpr::Lam(p, b) => {
            out.insert(p.clone());
            bound_names(b, out);
        }
        CoreExpr::Let(n, v, b) => {
            out.insert(n.clone());
            bound_names(v, out);
            bound_names(b, out);
        }
        CoreExpr::Fix(b) | CoreExpr::UnaryOp(_, b) | CoreExpr::FieldAccess(b, _) => {
            bound_names(b, out)
        }
        CoreExpr::App(f, x) | CoreExpr::BinOp(_, f, x) | CoreExpr::Index(f, x) => {
            bound_names(f, out);
            bound_names(x, out);
        }
        CoreExpr::If(c, t, e) => {
            bound_names(c, out);
            bound_names(t, out);
            bound_names(e, out);
        }
        CoreExpr::Record(fields) => {
            for v in fields.values() {
                bound_names(v, out);
            }
        }
        CoreExpr::List(items) => {
            for v in items {
                bound_names(v, out);
            }
        }
        CoreExpr::Effect(_, args) => {
            for v in args {
                bound_names(v, out);
            }
        }
    }
}

fn free_vars(
    expr: &CoreExpr,
    bound: &std::collections::HashSet<String>,
    out: &mut std::collections::HashSet<String>,
) {
    match expr {
        CoreExpr::Lit(_) => {}
        CoreExpr::Var(v) => {
            if !bound.contains(v) {
                out.insert(v.clone());
            }
        }
        CoreExpr::Lam(p, b) => {
            let mut inner = bound.clone();
            inner.insert(p.clone());
            free_vars(b, &inner, out);
        }
        CoreExpr::Let(n, v, b) => {
            free_vars(v, bound, out);
            let mut inner = bound.clone();
            inner.insert(n.clone());
            free_vars(b, &inner, out);
        }
        CoreExpr::App(f, x) | CoreExpr::BinOp(_, f, x) | CoreExpr::Index(f, x) => {
            free_vars(f, bound, out);
            free_vars(x, bound, out);
        }
        CoreExpr::Fix(b) | CoreExpr::UnaryOp(_, b) | CoreExpr::FieldAccess(b, _) => {
            free_vars(b, bound, out)
        }
        CoreExpr::If(c, t, e) => {
            free_vars(c, bound, out);
            free_vars(t, bound, out);
            free_vars(e, bound, out);
        }
        CoreExpr::Record(fields) => {
            for v in fields.values() {
                free_vars(v, bound, out);
            }
        }
        CoreExpr::List(items) => {
            for v in items {
                free_vars(v, bound, out);
            }
        }
        CoreExpr::Effect(_, args) => {
            for v in args {
                free_vars(v, bound, out);
            }
        }
    }
}

/// Inlines a function-valued binding (`Lam` or `Fix`) into its uses when it has
/// more than one use. Duplicating a function value through a `Rep` chain inside
/// nested binders/call positions can hang or corrupt the cyclic net on the
/// current engine, while independent copies of the lambda body evaluate
/// correctly. Substitution is bounded by size and refuses capture.
fn inline_multi_use_functions(expr: CoreExpr, budget: &mut usize) -> Result<CoreExpr, LowerError> {
    Ok(match expr {
        CoreExpr::Let(name, val, body) => {
            let val = inline_multi_use_functions(*val, budget)?;
            let body = inline_multi_use_functions(*body, budget)?;
            let is_fn = matches!(val, CoreExpr::Lam(..) | CoreExpr::Fix(..));
            let uses = count_var_uses(&body, &name);
            if is_fn && uses > 1 {
                let size = core_expr_size(&val);
                let growth = size.saturating_mul(uses.saturating_sub(1));
                if growth > *budget {
                    return Err(LowerError::unsupported(
                        Span::default(),
                        "program size limit exceeded while lowering repeated function uses",
                    ));
                }
                let mut fv = std::collections::HashSet::new();
                free_vars(&val, &std::collections::HashSet::new(), &mut fv);
                let mut bn = std::collections::HashSet::new();
                bound_names(&body, &mut bn);
                if fv.is_disjoint(&bn) {
                    *budget -= growth;
                    return Ok(substitute_var(body, &name, &val));
                }
            }
            CoreExpr::Let(name, Box::new(val), Box::new(body))
        }
        CoreExpr::Fix(inner) => {
            CoreExpr::Fix(Box::new(inline_multi_use_functions(*inner, budget)?))
        }
        CoreExpr::Lam(p, body) => {
            CoreExpr::Lam(p, Box::new(inline_multi_use_functions(*body, budget)?))
        }
        CoreExpr::App(f, x) => CoreExpr::App(
            Box::new(inline_multi_use_functions(*f, budget)?),
            Box::new(inline_multi_use_functions(*x, budget)?),
        ),
        CoreExpr::BinOp(op, f, x) => CoreExpr::BinOp(
            op,
            Box::new(inline_multi_use_functions(*f, budget)?),
            Box::new(inline_multi_use_functions(*x, budget)?),
        ),
        CoreExpr::Index(f, x) => CoreExpr::Index(
            Box::new(inline_multi_use_functions(*f, budget)?),
            Box::new(inline_multi_use_functions(*x, budget)?),
        ),
        CoreExpr::UnaryOp(op, inner) => {
            CoreExpr::UnaryOp(op, Box::new(inline_multi_use_functions(*inner, budget)?))
        }
        CoreExpr::FieldAccess(inner, field) => {
            CoreExpr::FieldAccess(Box::new(inline_multi_use_functions(*inner, budget)?), field)
        }
        CoreExpr::If(c, t, e) => CoreExpr::If(
            Box::new(inline_multi_use_functions(*c, budget)?),
            Box::new(inline_multi_use_functions(*t, budget)?),
            Box::new(inline_multi_use_functions(*e, budget)?),
        ),
        CoreExpr::Record(fields) => {
            let mut out = std::collections::BTreeMap::new();
            for (k, v) in fields {
                out.insert(k, inline_multi_use_functions(v, budget)?);
            }
            CoreExpr::Record(out)
        }
        CoreExpr::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for v in items {
                out.push(inline_multi_use_functions(v, budget)?);
            }
            CoreExpr::List(out)
        }
        CoreExpr::Effect(label, args) => {
            let mut out = Vec::with_capacity(args.len());
            for v in args {
                out.push(inline_multi_use_functions(v, budget)?);
            }
            CoreExpr::Effect(label, out)
        }
        CoreExpr::Lit(_) | CoreExpr::Var(_) => expr,
    })
}

/// Hoists nested calls out of strict operand positions into `let` bindings.
///
/// The dnx engine reduces a recursive call reliably when its result reaches a
/// primitive through a bound variable (for example `let r = f (n - 1) in 1 + r`)
/// but can grow the LO path when the same call is nested directly as an operand
/// (`1 + f (n - 1)`). This pass uses deterministic fresh names and preserves the
/// left-to-right operand order.
struct CallHoister {
    next_id: usize,
    fix_depth: usize,
}

impl CallHoister {
    fn fresh(&mut self) -> String {
        let id = self.next_id;
        self.next_id += 1;
        format!("$call{id}")
    }

    fn is_hoistable(expr: &CoreExpr, fix_depth: usize) -> bool {
        fix_depth > 0 && matches!(expr, CoreExpr::App(..))
    }

    fn bind_operand(&mut self, expr: CoreExpr, bindings: &mut Vec<(String, CoreExpr)>) -> CoreExpr {
        let lowered = self.anf(expr);
        if Self::is_hoistable(&lowered, self.fix_depth) {
            let name = self.fresh();
            bindings.push((name.clone(), lowered));
            CoreExpr::Var(name)
        } else {
            lowered
        }
    }

    fn anf(&mut self, expr: CoreExpr) -> CoreExpr {
        match expr {
            CoreExpr::BinOp(op, lhs, rhs) => {
                let mut bindings = Vec::new();
                let lhs = self.bind_operand(*lhs, &mut bindings);
                let rhs = self.bind_operand(*rhs, &mut bindings);
                wrap_lets(bindings, CoreExpr::BinOp(op, Box::new(lhs), Box::new(rhs)))
            }
            CoreExpr::UnaryOp(op, arg) => {
                let mut bindings = Vec::new();
                let arg = self.bind_operand(*arg, &mut bindings);
                wrap_lets(bindings, CoreExpr::UnaryOp(op, Box::new(arg)))
            }
            CoreExpr::If(cond, then_br, else_br) => {
                let mut bindings = Vec::new();
                let cond = self.bind_operand(*cond, &mut bindings);
                let then_br = Box::new(self.anf(*then_br));
                let else_br = Box::new(self.anf(*else_br));
                wrap_lets(bindings, CoreExpr::If(Box::new(cond), then_br, else_br))
            }
            CoreExpr::Let(name, val, body) => {
                CoreExpr::let_in(name, self.anf(*val), self.anf(*body))
            }
            CoreExpr::Lam(param, body) => CoreExpr::lam(param, self.anf(*body)),
            CoreExpr::Fix(inner) => {
                self.fix_depth += 1;
                let inner = self.anf(*inner);
                self.fix_depth -= 1;
                CoreExpr::Fix(Box::new(inner))
            }
            CoreExpr::App(f, x) => CoreExpr::app(self.anf(*f), self.anf(*x)),
            CoreExpr::FieldAccess(rec, field) => {
                let mut bindings = Vec::new();
                let rec = self.bind_operand(*rec, &mut bindings);
                wrap_lets(bindings, CoreExpr::FieldAccess(Box::new(rec), field))
            }
            CoreExpr::Index(rec, index) => {
                let mut bindings = Vec::new();
                let rec = self.bind_operand(*rec, &mut bindings);
                let index = self.bind_operand(*index, &mut bindings);
                wrap_lets(bindings, CoreExpr::Index(Box::new(rec), Box::new(index)))
            }
            CoreExpr::Record(fields) => {
                let mut bindings = Vec::new();
                let mut lowered = std::collections::BTreeMap::new();
                for (key, value) in fields {
                    let value = self.bind_operand(value, &mut bindings);
                    lowered.insert(key, value);
                }
                wrap_lets(bindings, CoreExpr::Record(lowered))
            }
            CoreExpr::List(items) => {
                let mut bindings = Vec::new();
                let items = items
                    .into_iter()
                    .map(|item| self.bind_operand(item, &mut bindings))
                    .collect();
                wrap_lets(bindings, CoreExpr::List(items))
            }
            CoreExpr::Effect(label, args) => {
                let mut bindings = Vec::new();
                let args = args
                    .into_iter()
                    .map(|arg| self.bind_operand(arg, &mut bindings))
                    .collect();
                wrap_lets(bindings, CoreExpr::Effect(label, args))
            }
            other => other,
        }
    }
}

fn wrap_lets(bindings: Vec<(String, CoreExpr)>, body: CoreExpr) -> CoreExpr {
    bindings
        .into_iter()
        .rev()
        .fold(body, |body, (name, value)| {
            CoreExpr::let_in(name, value, body)
        })
}

/// Counts free occurrences of `name` in `expr`, respecting shadowing.
fn count_var_uses(expr: &CoreExpr, name: &str) -> usize {
    match expr {
        CoreExpr::Var(v) => usize::from(v == name),
        CoreExpr::Lit(_) => 0,
        CoreExpr::Lam(p, body) => {
            if p == name {
                0
            } else {
                count_var_uses(body, name)
            }
        }
        CoreExpr::App(f, x) | CoreExpr::BinOp(_, f, x) | CoreExpr::Index(f, x) => {
            count_var_uses(f, name) + count_var_uses(x, name)
        }
        CoreExpr::Let(n, val, body) => {
            count_var_uses(val, name)
                + if n == name {
                    0
                } else {
                    count_var_uses(body, name)
                }
        }
        CoreExpr::Fix(inner) | CoreExpr::UnaryOp(_, inner) | CoreExpr::FieldAccess(inner, _) => {
            count_var_uses(inner, name)
        }
        CoreExpr::If(c, t, e) => {
            count_var_uses(c, name) + count_var_uses(t, name) + count_var_uses(e, name)
        }
        CoreExpr::Record(fields) => fields.values().map(|v| count_var_uses(v, name)).sum(),
        CoreExpr::List(items) => items.iter().map(|v| count_var_uses(v, name)).sum(),
        CoreExpr::Effect(_, args) => args.iter().map(|v| count_var_uses(v, name)).sum(),
    }
}

/// Replaces free occurrences of `name` in `expr` with `replacement`.
fn substitute_var(expr: CoreExpr, name: &str, replacement: &CoreExpr) -> CoreExpr {
    match expr {
        CoreExpr::Var(v) if v == name => replacement.clone(),
        CoreExpr::Var(_) | CoreExpr::Lit(_) => expr,
        CoreExpr::Lam(p, body) => {
            if p == name {
                CoreExpr::Lam(p, body)
            } else {
                CoreExpr::Lam(p, Box::new(substitute_var(*body, name, replacement)))
            }
        }
        CoreExpr::App(f, x) => CoreExpr::App(
            Box::new(substitute_var(*f, name, replacement)),
            Box::new(substitute_var(*x, name, replacement)),
        ),
        CoreExpr::BinOp(op, f, x) => CoreExpr::BinOp(
            op,
            Box::new(substitute_var(*f, name, replacement)),
            Box::new(substitute_var(*x, name, replacement)),
        ),
        CoreExpr::Index(f, x) => CoreExpr::Index(
            Box::new(substitute_var(*f, name, replacement)),
            Box::new(substitute_var(*x, name, replacement)),
        ),
        CoreExpr::Let(n, val, body) => {
            let val = Box::new(substitute_var(*val, name, replacement));
            let body = if n == name {
                body
            } else {
                Box::new(substitute_var(*body, name, replacement))
            };
            CoreExpr::Let(n, val, body)
        }
        CoreExpr::Fix(inner) => CoreExpr::Fix(Box::new(substitute_var(*inner, name, replacement))),
        CoreExpr::UnaryOp(op, inner) => {
            CoreExpr::UnaryOp(op, Box::new(substitute_var(*inner, name, replacement)))
        }
        CoreExpr::FieldAccess(inner, field) => {
            CoreExpr::FieldAccess(Box::new(substitute_var(*inner, name, replacement)), field)
        }
        CoreExpr::If(c, t, e) => CoreExpr::If(
            Box::new(substitute_var(*c, name, replacement)),
            Box::new(substitute_var(*t, name, replacement)),
            Box::new(substitute_var(*e, name, replacement)),
        ),
        CoreExpr::Record(fields) => CoreExpr::Record(
            fields
                .into_iter()
                .map(|(k, v)| (k, substitute_var(v, name, replacement)))
                .collect(),
        ),
        CoreExpr::List(items) => CoreExpr::List(
            items
                .into_iter()
                .map(|v| substitute_var(v, name, replacement))
                .collect(),
        ),
        CoreExpr::Effect(label, args) => CoreExpr::Effect(
            label,
            args.into_iter()
                .map(|v| substitute_var(v, name, replacement))
                .collect(),
        ),
    }
}

/// True when `name` is bound anywhere inside `expr`.
fn binds_name(expr: &CoreExpr, name: &str) -> bool {
    match expr {
        CoreExpr::Lit(_) | CoreExpr::Var(_) => false,
        CoreExpr::Lam(p, body) => p == name || binds_name(body, name),
        CoreExpr::App(f, x) | CoreExpr::BinOp(_, f, x) | CoreExpr::Index(f, x) => {
            binds_name(f, name) || binds_name(x, name)
        }
        CoreExpr::Let(n, val, body) => n == name || binds_name(val, name) || binds_name(body, name),
        CoreExpr::Fix(inner) | CoreExpr::UnaryOp(_, inner) | CoreExpr::FieldAccess(inner, _) => {
            binds_name(inner, name)
        }
        CoreExpr::If(c, t, e) => binds_name(c, name) || binds_name(t, name) || binds_name(e, name),
        CoreExpr::Record(fields) => fields.values().any(|v| binds_name(v, name)),
        CoreExpr::List(items) => items.iter().any(|v| binds_name(v, name)),
        CoreExpr::Effect(_, args) => args.iter().any(|v| binds_name(v, name)),
    }
}

/// Removes `let` beta-redexes inside a `Fix` body. The ΔK reducer can keep a
/// primitive-value redex inside a cyclic net alive indefinitely, so loops and
/// recursion lower their in-loop bindings by substitution instead.
struct InlineFixLets;

impl InlineFixLets {
    fn run(expr: CoreExpr, inside_fix: bool) -> CoreExpr {
        match expr {
            CoreExpr::Let(name, val, body) => {
                let val = Self::run(*val, inside_fix);
                let body = Self::run(*body, inside_fix);
                if !inside_fix {
                    return CoreExpr::Let(name, Box::new(val), Box::new(body));
                }
                let uses = count_var_uses(&body, &name);
                if uses == 0 && !matches!(val, CoreExpr::Effect(_, _)) {
                    return body;
                }
                match val {
                    CoreExpr::Lit(_) => substitute_var(body, &name, &val),
                    CoreExpr::Index(..) => substitute_var(body, &name, &val),
                    CoreExpr::Var(ref v) if uses <= 1 && !binds_name(&body, v) => {
                        substitute_var(body, &name, &val)
                    }
                    val if uses == 1 && !name.contains('$') => substitute_var(body, &name, &val),
                    val => CoreExpr::Let(name, Box::new(val), Box::new(body)),
                }
            }
            CoreExpr::Fix(inner) => CoreExpr::Fix(Box::new(Self::run(*inner, true))),
            CoreExpr::Lam(p, body) => CoreExpr::Lam(p, Box::new(Self::run(*body, inside_fix))),
            CoreExpr::App(f, x) => CoreExpr::App(
                Box::new(Self::run(*f, inside_fix)),
                Box::new(Self::run(*x, inside_fix)),
            ),
            CoreExpr::BinOp(op, f, x) => CoreExpr::BinOp(
                op,
                Box::new(Self::run(*f, inside_fix)),
                Box::new(Self::run(*x, inside_fix)),
            ),
            CoreExpr::Index(f, x) => CoreExpr::Index(
                Box::new(Self::run(*f, inside_fix)),
                Box::new(Self::run(*x, inside_fix)),
            ),
            CoreExpr::UnaryOp(op, inner) => {
                CoreExpr::UnaryOp(op, Box::new(Self::run(*inner, inside_fix)))
            }
            CoreExpr::FieldAccess(inner, field) => {
                CoreExpr::FieldAccess(Box::new(Self::run(*inner, inside_fix)), field)
            }
            CoreExpr::If(c, t, e) => CoreExpr::If(
                Box::new(Self::run(*c, inside_fix)),
                Box::new(Self::run(*t, inside_fix)),
                Box::new(Self::run(*e, inside_fix)),
            ),
            CoreExpr::Record(fields) => CoreExpr::Record(
                fields
                    .into_iter()
                    .map(|(k, v)| (k, Self::run(v, inside_fix)))
                    .collect(),
            ),
            CoreExpr::List(items) => CoreExpr::List(
                items
                    .into_iter()
                    .map(|v| Self::run(v, inside_fix))
                    .collect(),
            ),
            CoreExpr::Effect(label, args) => CoreExpr::Effect(
                label,
                args.into_iter().map(|v| Self::run(v, inside_fix)).collect(),
            ),
            other => other,
        }
    }
}

/// Inlines single-use primitive-call `let` bindings inside `Fix` bodies.
/// CallHoister runs after InlineFixLets, so a primitive call nested in an
/// operand becomes a `$callN` binding inside the recursive body; the ΔK
/// reducer keeps that redex alive in the cyclic net. User/recursive calls stay
/// hoisted (that keeps the LO path short) and only prim applications inline.
fn prim_app_head(expr: &CoreExpr) -> bool {
    let mut cur = expr;
    while let CoreExpr::App(f, _) = cur {
        cur = f;
    }
    matches!(cur, CoreExpr::Var(v) if v.starts_with("__jsprim_"))
}

fn inline_fix_prim_calls(expr: CoreExpr, inside_fix: bool) -> CoreExpr {
    match expr {
        CoreExpr::Let(name, val, body) => {
            let val = inline_fix_prim_calls(*val, inside_fix);
            let body = inline_fix_prim_calls(*body, inside_fix);
            if inside_fix
                && name.starts_with("$call")
                && prim_app_head(&val)
                && count_var_uses(&body, &name) == 1
            {
                substitute_var(body, &name, &val)
            } else {
                CoreExpr::Let(name, Box::new(val), Box::new(body))
            }
        }
        CoreExpr::Fix(inner) => CoreExpr::Fix(Box::new(inline_fix_prim_calls(*inner, true))),
        CoreExpr::Lam(p, body) => {
            CoreExpr::Lam(p, Box::new(inline_fix_prim_calls(*body, inside_fix)))
        }
        CoreExpr::App(f, x) => CoreExpr::App(
            Box::new(inline_fix_prim_calls(*f, inside_fix)),
            Box::new(inline_fix_prim_calls(*x, inside_fix)),
        ),
        CoreExpr::BinOp(op, f, x) => CoreExpr::BinOp(
            op,
            Box::new(inline_fix_prim_calls(*f, inside_fix)),
            Box::new(inline_fix_prim_calls(*x, inside_fix)),
        ),
        CoreExpr::Index(f, x) => CoreExpr::Index(
            Box::new(inline_fix_prim_calls(*f, inside_fix)),
            Box::new(inline_fix_prim_calls(*x, inside_fix)),
        ),
        CoreExpr::UnaryOp(op, inner) => {
            CoreExpr::UnaryOp(op, Box::new(inline_fix_prim_calls(*inner, inside_fix)))
        }
        CoreExpr::FieldAccess(inner, field) => {
            CoreExpr::FieldAccess(Box::new(inline_fix_prim_calls(*inner, inside_fix)), field)
        }
        CoreExpr::If(c, t, e) => CoreExpr::If(
            Box::new(inline_fix_prim_calls(*c, inside_fix)),
            Box::new(inline_fix_prim_calls(*t, inside_fix)),
            Box::new(inline_fix_prim_calls(*e, inside_fix)),
        ),
        CoreExpr::Record(fields) => CoreExpr::Record(
            fields
                .into_iter()
                .map(|(k, v)| (k, inline_fix_prim_calls(v, inside_fix)))
                .collect(),
        ),
        CoreExpr::List(items) => CoreExpr::List(
            items
                .into_iter()
                .map(|v| inline_fix_prim_calls(v, inside_fix))
                .collect(),
        ),
        CoreExpr::Effect(label, args) => CoreExpr::Effect(
            label,
            args.into_iter()
                .map(|v| inline_fix_prim_calls(v, inside_fix))
                .collect(),
        ),
        other => other,
    }
}

/// Lowers a `CoreExpr` program to the shared dnx core AST.
///
/// The result is wrapped in an identity application `(λr. r) program`. This
/// forces the final wire through one β-interaction so a bare loop/recursion
/// parameter result is read back with its final value instead of the initial
/// root binding.
pub fn lower_core_to_ast(expr: &CoreExpr) -> Result<E, LowerError> {
    let mut hoister = CallHoister {
        next_id: 0,
        fix_depth: 0,
    };
    let expr = InlineFixLets::run(expr.clone(), false);
    let mut inline_budget: usize = 1_000_000;
    let expr = inline_multi_use_functions(expr, &mut inline_budget)?;
    let expr = hoister.anf(expr);
    let expr = inline_fix_prim_calls(expr, false);
    let mut lowerer = AstLowerer::new();
    let lowered = lowerer.lower(&expr)?;
    let id = lowerer.fresh("$result");
    Ok(E::App(
        Box::new(E::Abs(id.clone(), Box::new(E::Name(id)))),
        Box::new(lowered),
    ))
}

fn wrap_uses(name: Name, uses: usize, body: E) -> E {
    match uses {
        0 => E::Era(Box::new(E::Name(name)), Box::new(body)),
        1 => body,
        n => build_rep_chain(name, n, body),
    }
}

fn build_rep_chain(name: Name, uses: usize, body: E) -> E {
    if uses <= 1 {
        return body;
    }
    let split: Vec<Name> = (0..uses)
        .map(|i| Arc::from(format!("{name}__u{i}").as_str()))
        .collect();
    let mut idx = 0;
    let body = indexed_rename(body, &name, &split, &mut idx);
    nest_reps(E::Name(name), &split, body)
}

fn indexed_rename(expr: E, from: &Name, names: &[Name], idx: &mut usize) -> E {
    match expr {
        E::Name(n) if &n == from => {
            let r = names[*idx].clone();
            *idx += 1;
            E::Name(r)
        }
        E::Name(n) => E::Name(n),
        E::Abs(x, body) if &x == from => E::Abs(x, body),
        E::Abs(x, body) => E::Abs(x, Box::new(indexed_rename(*body, from, names, idx))),
        E::App(f, x) => E::App(
            Box::new(indexed_rename(*f, from, names, idx)),
            Box::new(indexed_rename(*x, from, names, idx)),
        ),
        E::Rep(e, a, b, body) => {
            let e2 = indexed_rename(*e, from, names, idx);
            if &a == from || &b == from {
                E::Rep(Box::new(e2), a, b, body)
            } else {
                E::Rep(
                    Box::new(e2),
                    a,
                    b,
                    Box::new(indexed_rename(*body, from, names, idx)),
                )
            }
        }
        E::Era(e, body) => E::Era(
            Box::new(indexed_rename(*e, from, names, idx)),
            Box::new(indexed_rename(*body, from, names, idx)),
        ),
        E::Fix(e) => E::Fix(Box::new(indexed_rename(*e, from, names, idx))),
        E::Val(v) => E::Val(v),
        E::Fun(f) => E::Fun(f),
        E::Perform(label, e) => E::Perform(label, Box::new(indexed_rename(*e, from, names, idx))),
        E::Handle(comp, branches) => E::Handle(
            Box::new(indexed_rename(*comp, from, names, idx)),
            branches
                .into_iter()
                .map(|b| {
                    let body = if &b.arg_name == from || &b.k_name == from {
                        b.body
                    } else {
                        Box::new(indexed_rename(*b.body, from, names, idx))
                    };
                    HandlerBranch {
                        label: b.label,
                        arg_name: b.arg_name,
                        k_name: b.k_name,
                        body,
                    }
                })
                .collect(),
        ),
    }
}

fn nest_reps(expr: E, names: &[Name], body: E) -> E {
    if names.len() == 2 {
        E::Rep(
            Box::new(expr),
            names[0].clone(),
            names[1].clone(),
            Box::new(body),
        )
    } else {
        let rest: Name = Arc::from(format!("__rr_{}", names[1]).as_str());
        let inner = nest_reps(E::Name(rest.clone()), &names[1..], body);
        E::Rep(Box::new(expr), names[0].clone(), rest, Box::new(inner))
    }
}

fn count_uses(expr: &E, name: &Name) -> usize {
    match expr {
        E::Name(n) if n == name => 1,
        E::Name(_) => 0,
        E::Abs(x, _) if x == name => 0,
        E::Abs(_, body) => count_uses(body, name),
        E::App(f, x) => count_uses(f, name) + count_uses(x, name),
        E::Rep(e, a, b, body) => {
            count_uses(e, name)
                + if a == name || b == name {
                    0
                } else {
                    count_uses(body, name)
                }
        }
        E::Era(e, body) => count_uses(e, name) + count_uses(body, name),
        E::Fix(e) => count_uses(e, name),
        E::Perform(_, e) => count_uses(e, name),
        E::Handle(comp, branches) => {
            let mut total = count_uses(comp, name);
            for b in branches {
                if &b.arg_name != name && &b.k_name != name {
                    total += count_uses(&b.body, name);
                }
            }
            total
        }
        E::Val(_) | E::Fun(_) => 0,
    }
}
