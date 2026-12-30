use std::collections::{BTreeMap, HashMap, HashSet};

use oxc_ast::ast::*;
use oxc_semantic::Semantic;
use oxc_span::{GetSpan, Span as OxcSpan};
use oxc_syntax::symbol::SymbolId;

use crate::ir::{BinOp, CoreExpr, Literal, LowerError, Span, UnaryOp};

fn span_of(span: OxcSpan) -> Span {
    Span::new(span.start as usize, span.end as usize)
}

/// Readable name for an expression form that has no lowering, used in the
/// refusal diagnostic instead of the AST debug dump.
fn expression_kind(expr: &Expression<'_>) -> &'static str {
    match expr {
        Expression::NewExpression(_) => "new expression",
        Expression::RegExpLiteral(_) => "regular expression literal",
        Expression::TaggedTemplateExpression(_) => "tagged template literal",
        Expression::ClassExpression(_) => "class expression",
        Expression::AwaitExpression(_) => "await expression",
        Expression::YieldExpression(_) => "yield expression",
        Expression::ImportExpression(_) => "dynamic import",
        Expression::MetaProperty(_) => "meta property",
        Expression::Super(_) => "super",
        Expression::PrivateInExpression(_) => "private brand check",
        Expression::ChainExpression(_) => "optional chain",
        Expression::JSXElement(_) | Expression::JSXFragment(_) => "JSX",
        Expression::TSAsExpression(_)
        | Expression::TSSatisfiesExpression(_)
        | Expression::TSNonNullExpression(_)
        | Expression::TSTypeAssertion(_)
        | Expression::TSInstantiationExpression(_) => "TypeScript type expression",
        _ => "this expression",
    }
}

fn statement_kind(stmt: &Statement<'_>) -> &'static str {
    match stmt {
        Statement::DebuggerStatement(_) => "debugger statement",
        Statement::TSInterfaceDeclaration(_) => "interface declaration",
        Statement::TSTypeAliasDeclaration(_) => "type alias declaration",
        Statement::TSEnumDeclaration(_) => "enum declaration",
        Statement::TSModuleDeclaration(_) => "namespace declaration",
        Statement::TSImportEqualsDeclaration(_) => "import-equals declaration",
        Statement::TSExportAssignment(_) => "export-assignment declaration",
        _ => "this statement",
    }
}

#[derive(Clone)]
enum BreakContext {
    UnsupportedLoop,
    Switch { vars: Vec<String> },
}

/// Tracks SSA versions for locally mutated `let` variables so imperative
/// reassignments compile cleanly into pure functional bindings without breaking
/// Δ-Net confluence.
#[derive(Clone, Default)]
struct LowerEnv {
    /// Maps SymbolId -> current SSA name.
    symbols: HashMap<SymbolId, String>,
    /// Maps raw variable names -> current SSA name (fallback for globals and
    /// synthesized bindings).
    name_map: HashMap<String, String>,
    /// Counter per raw base name, so two distinct JS bindings with the same
    /// source name never share an SSA wire by accident.
    name_counts: HashMap<String, usize>,
    /// Counter for internal continuation/lambda names.
    internal_counts: HashMap<String, usize>,
    /// Static lengths of bindings initialised from a literal array or string.
    known_lengths: HashMap<String, usize>,
    /// Arity of functions bound under a SymbolId and under a source name.
    fn_arities: HashMap<SymbolId, usize>,
    fn_arity_names: HashMap<String, usize>,
    /// SSA wires visible outside the current function. Mutating them inside a
    /// nested function would change shared state; this lowering refuses that
    /// instead of silently returning stale values.
    captured_values: HashSet<String>,
    /// Function declarations already hoisted by the enclosing statement scope.
    hoisted_functions: HashSet<SymbolId>,
    /// True while lowering statements in a switch case, so `return` produces a
    /// return envelope that the switch lifts out before running its continuation.
    return_envelope: bool,
    /// Innermost construct that handles `break`.
    break_ctx: Option<BreakContext>,
}

impl LowerEnv {
    fn alloc_name(&mut self, base: &str) -> String {
        let count = self.name_counts.entry(base.to_string()).or_insert(0);
        *count += 1;
        if *count == 1 {
            base.to_string()
        } else {
            format!("{base}${count}")
        }
    }

    fn fresh_internal(&mut self, base: &str) -> String {
        let count = self.internal_counts.entry(base.to_string()).or_insert(0);
        *count += 1;
        if *count == 1 {
            base.to_string()
        } else {
            format!("{base}_{count}")
        }
    }

    fn bind_fresh(&mut self, sym_id: Option<SymbolId>, base_name: &str) -> String {
        let ssa_name = self.alloc_name(base_name);
        if let Some(id) = sym_id {
            self.symbols.insert(id, ssa_name.clone());
        }
        self.name_map
            .insert(base_name.to_string(), ssa_name.clone());
        ssa_name
    }

    /// Points a source name and every symbol currently using its old SSA name
    /// at a new binding (used for join-point and loop parameters).
    fn override_var(&mut self, base_name: &str, new_name: String) {
        let old = self
            .name_map
            .get(base_name)
            .cloned()
            .unwrap_or_else(|| base_name.to_string());
        for val in self.symbols.values_mut() {
            if *val == old {
                *val = new_name.clone();
            }
        }
        self.name_map.insert(base_name.to_string(), new_name);
    }

    fn lookup(&self, sym_id: Option<SymbolId>, base_name: &str) -> String {
        if let Some(id) = sym_id {
            if let Some(name) = self.symbols.get(&id) {
                return name.clone();
            }
        }
        self.name_map
            .get(base_name)
            .cloned()
            .unwrap_or_else(|| base_name.to_string())
    }

    fn lookup_var(&self, base_name: &str) -> String {
        self.lookup(None, base_name)
    }

    fn set_fn_arity(&mut self, sym_id: Option<SymbolId>, name: &str, arity: usize) {
        if let Some(id) = sym_id {
            self.fn_arities.insert(id, arity);
        }
        self.fn_arity_names.insert(name.to_string(), arity);
    }

    fn lookup_fn_arity(&self, sym_id: Option<SymbolId>, name: &str) -> Option<usize> {
        sym_id
            .and_then(|id| self.fn_arities.get(&id).copied())
            .or_else(|| self.fn_arity_names.get(name).copied())
    }

    fn enter_function_boundary(&mut self) {
        for ssa in self.symbols.values() {
            self.captured_values.insert(ssa.clone());
        }
        for ssa in self.name_map.values() {
            self.captured_values.insert(ssa.clone());
        }
    }
}

/// Largest statement-sequence / expression recursion depth accepted by the
/// lowerer. Deeper input returns a located error instead of overflowing the
/// stack.
const MAX_STMT_SEQUENCE: usize = 4096;

struct DepthGuard<'a>(&'a std::cell::Cell<usize>);

impl Drop for DepthGuard<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get().saturating_sub(1));
    }
}

pub struct JsLowerer<'a> {
    semantic: &'a Semantic<'a>,
    expr_depth: std::cell::Cell<usize>,
    stmt_depth: std::cell::Cell<usize>,
}

impl<'a> JsLowerer<'a> {
    pub fn new(semantic: &'a Semantic<'a>) -> Self {
        Self {
            semantic,
            expr_depth: std::cell::Cell::new(0),
            stmt_depth: std::cell::Cell::new(0),
        }
    }

    fn enter_expr(&self, span: Span) -> Result<DepthGuard<'_>, LowerError> {
        let next = self.expr_depth.get() + 1;
        if next > crate::MAX_NESTING_DEPTH {
            return Err(LowerError::unsupported(
                span,
                format!(
                    "expression nesting depth exceeds the supported limit ({})",
                    crate::MAX_NESTING_DEPTH
                ),
            ));
        }
        self.expr_depth.set(next);
        Ok(DepthGuard(&self.expr_depth))
    }

    fn enter_stmt_sequence(&self, span: Span) -> Result<DepthGuard<'_>, LowerError> {
        let next = self.stmt_depth.get() + 1;
        if next > MAX_STMT_SEQUENCE {
            return Err(LowerError::unsupported(
                span,
                format!(
                    "statement sequence length exceeds the supported limit ({MAX_STMT_SEQUENCE}) in one scope"
                ),
            ));
        }
        self.stmt_depth.set(next);
        Ok(DepthGuard(&self.stmt_depth))
    }

    pub fn lower_program(&self, program: &Program<'a>) -> Result<CoreExpr, LowerError> {
        let mut env = LowerEnv::default();
        self.lower_stmt_scope(&program.body, &mut env, None)
    }

    /// Lowers one statement-list scope, hoisting `function` declarations to the
    /// start of the scope so calls before the declaration work like JavaScript.
    fn lower_stmt_scope(
        &self,
        stmts: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<CoreExpr, LowerError> {
        // Only a function that is referenced before its declaration position
        // must be lifted to the scope start. A function used from its own
        // position onward stays in place so its body can capture `let`/`const`
        // bindings declared earlier in the scope (the env is populated at the
        // declaration point). A function whose body writes an earlier outer
        // binding keeps the old lifted lowering (where the write is a local
        // binding), preserving existing capture-mutation behavior. Function
        // declarations referenced from a lifted function are lifted too, so
        // mutual recursion still reaches the cycle check below.
        let all_decls: Vec<&Function<'a>> = stmts
            .iter()
            .filter_map(|stmt| match stmt {
                Statement::FunctionDeclaration(func) => Some(&**func),
                _ => None,
            })
            .collect();
        let mut is_hoisted: Vec<bool> = all_decls
            .iter()
            .map(|func| {
                let sym = func.id.as_ref().and_then(|ident| ident.symbol_id.get());
                let referenced_before = sym
                    .map(|id| {
                        self.semantic.symbol_references(id).any(|r| {
                            let span =
                                span_of(GetSpan::span(self.semantic.nodes().get_node(r.node_id())));
                            span.start < func.span.start as usize
                        })
                    })
                    .unwrap_or(false);
                if referenced_before {
                    return true;
                }
                let start = func.span.start as usize;
                let end = func.span.end as usize;
                let symbols = self.semantic.symbols();
                symbols.symbol_ids().any(|id| {
                    if symbols.get_span(id).start as usize >= start {
                        return false;
                    }
                    self.semantic.symbol_references(id).any(|r| {
                        let span =
                            span_of(GetSpan::span(self.semantic.nodes().get_node(r.node_id())));
                        span.start >= start && span.end <= end && r.is_write()
                    })
                })
            })
            .collect();
        loop {
            let mut changed = false;
            for (caller_idx, caller) in all_decls.iter().enumerate() {
                if !is_hoisted[caller_idx] {
                    continue;
                }
                let caller_span = caller.span;
                for (target_idx, target) in all_decls.iter().enumerate() {
                    if is_hoisted[target_idx] {
                        continue;
                    }
                    let Some(target_sym) = target.id.as_ref().and_then(|i| i.symbol_id.get())
                    else {
                        continue;
                    };
                    let calls_target = self.semantic.symbol_references(target_sym).any(|r| {
                        let span =
                            span_of(GetSpan::span(self.semantic.nodes().get_node(r.node_id())));
                        span.start >= caller_span.start as usize
                            && span.end <= caller_span.end as usize
                    });
                    if calls_target {
                        is_hoisted[target_idx] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let hoisted: Vec<&Function<'a>> = all_decls
            .into_iter()
            .zip(is_hoisted)
            .filter_map(|(func, lifted)| lifted.then_some(func))
            .collect();
        if hoisted.is_empty() {
            return self.lower_stmt_list(stmts, env, tail_cont);
        }
        let mut info: Vec<(String, &Function<'a>, Option<SymbolId>)> =
            Vec::with_capacity(hoisted.len());
        for func in hoisted {
            if func.r#async {
                return Err(LowerError::unsupported(
                    span_of(func.span),
                    "async functions are not supported",
                ));
            }
            if func.generator {
                return Err(LowerError::unsupported(
                    span_of(func.span),
                    "generator functions are not supported",
                ));
            }
            let ident = func.id.as_ref().ok_or_else(|| {
                LowerError::unsupported(span_of(func.span), "anonymous function declaration")
            })?;
            let sym_id = ident.symbol_id.get();
            if let Some(id) = sym_id {
                env.hoisted_functions.insert(id);
            }
            let bound = env.bind_fresh(sym_id, ident.name.as_str());
            env.set_fn_arity(sym_id, ident.name.as_str(), func.params.items.len());
            info.push((bound, func, sym_id));
        }
        // Order hoisted definitions so a function that calls another hoisted
        // function binds outside it; mutual recursion has no such order.
        let count = info.len();
        let mut deps: Vec<Vec<usize>> = vec![Vec::new(); count];
        for i in 0..count {
            let caller_span = info[i].1.span;
            for j in 0..count {
                if i == j {
                    continue;
                }
                let Some(target_sym) = info[j].2 else {
                    continue;
                };
                let calls_target = self.semantic.symbol_references(target_sym).any(|r| {
                    let node_span = GetSpan::span(self.semantic.nodes().get_node(r.node_id()));
                    node_span.start >= caller_span.start && node_span.end <= caller_span.end
                });
                if calls_target {
                    deps[i].push(j);
                }
            }
        }
        let mut state = vec![0u8; count];
        let mut order = Vec::with_capacity(count);
        fn visit(
            node: usize,
            deps: &[Vec<usize>],
            state: &mut [u8],
            order: &mut Vec<usize>,
        ) -> bool {
            match state[node] {
                2 => return true,
                1 => return false,
                _ => {}
            }
            state[node] = 1;
            for &next in &deps[node] {
                if !visit(next, deps, state, order) {
                    return false;
                }
            }
            state[node] = 2;
            order.push(node);
            true
        }
        for i in 0..count {
            if !visit(i, &deps, &mut state, &mut order) {
                let span = span_of(info[i].1.span);
                return Err(LowerError::unsupported(
                    span,
                    "mutually recursive hoisted functions are not supported",
                ));
            }
        }
        let mut defs: Vec<(String, CoreExpr)> = Vec::with_capacity(count);
        for idx in order {
            let (bound, func, _) = &info[idx];
            let fn_expr = self.lower_function_body(&func.params, func.body.as_deref(), env)?;
            let fixed = CoreExpr::Fix(Box::new(CoreExpr::lam(bound.clone(), fn_expr)));
            defs.push((bound.clone(), fixed));
        }
        let body = self.lower_stmt_list(stmts, env, tail_cont)?;
        Ok(wrap_lets(defs, body))
    }

    fn trim_trailing_hoisted<'b>(
        &self,
        stmts: &'b [Statement<'a>],
        env: &LowerEnv,
    ) -> &'b [Statement<'a>] {
        let mut end = stmts.len();
        while end > 0 {
            if let Statement::FunctionDeclaration(func) = &stmts[end - 1] {
                let hoisted = func
                    .id
                    .as_ref()
                    .and_then(|ident| ident.symbol_id.get())
                    .is_some_and(|id| env.hoisted_functions.contains(&id));
                if hoisted {
                    end -= 1;
                    continue;
                }
            }
            break;
        }
        &stmts[..end]
    }

    fn reference_symbol(&self, ident: &IdentifierReference<'a>) -> Option<SymbolId> {
        ident
            .reference_id
            .get()
            .and_then(|rid| self.semantic.symbols().get_reference(rid).symbol_id())
    }

    /// Wraps a function/program result in `(λid. id) result` so control-flow
    /// joins and recursion always pass the final wire through one β-step.
    fn wrap_identity(&self, expr: CoreExpr, env: &mut LowerEnv) -> CoreExpr {
        let id = env.fresh_internal("$id");
        CoreExpr::app(CoreExpr::lam(id.clone(), CoreExpr::Var(id)), expr)
    }

    /// Lowers a sequence of statements in let-nested style. `tail_cont` is the
    /// continuation used when the sequence falls off its end (for example a
    /// loop's next iteration or a branch's join-point call).
    fn lower_stmt_list(
        &self,
        stmts: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<CoreExpr, LowerError> {
        let stmts = self.trim_trailing_hoisted(stmts, env);
        let Some((first, rest)) = stmts.split_first() else {
            return Ok(tail_cont.cloned().unwrap_or(CoreExpr::Lit(Literal::Null)));
        };
        let _stmt_guard = self.enter_stmt_sequence(span_of(first.span()))?;

        match first {
            Statement::VariableDeclaration(decl) => {
                self.lower_var_decl(&decl.declarations, rest, env, tail_cont)
            }
            Statement::FunctionDeclaration(func) => {
                let already_hoisted = func
                    .id
                    .as_ref()
                    .and_then(|ident| ident.symbol_id.get())
                    .is_some_and(|id| env.hoisted_functions.contains(&id));
                if already_hoisted {
                    self.lower_stmt_list(rest, env, tail_cont)
                } else {
                    self.lower_function_decl(func, rest, env, tail_cont)
                }
            }
            Statement::ExpressionStatement(expr_stmt) => {
                let mut stmt_expr = &expr_stmt.expression;
                while let Expression::ParenthesizedExpression(p) = stmt_expr {
                    stmt_expr = &p.expression;
                }
                match stmt_expr {
                    Expression::AssignmentExpression(assign) => {
                        self.lower_assignment_stmt(assign, rest, env, tail_cont)
                    }
                    Expression::UpdateExpression(update) => {
                        if let Some(out) =
                            self.try_lower_property_update_stmt(update, rest, env, tail_cont)?
                        {
                            return Ok(out);
                        }
                        let mut bindings = Vec::new();
                        self.lower_update_expr_into(update, env, &mut bindings)?;
                        let next = self.lower_stmt_list(rest, env, tail_cont)?;
                        Ok(wrap_lets(bindings, next))
                    }
                    Expression::SequenceExpression(seq) => {
                        let mut out = Vec::new();
                        for (idx, expr) in seq.expressions.iter().enumerate() {
                            if idx + 1 == seq.expressions.len() {
                                // Last expression value is the statement value.
                                let last = self.lower_expr(expr, env)?;
                                if rest.is_empty() && tail_cont.is_none() {
                                    return Ok(last);
                                }
                                let seq_tmp = env.fresh_internal("$seq");
                                out.push((seq_tmp, last));
                                break;
                            }
                            match expr {
                                Expression::AssignmentExpression(assign) => {
                                    self.lower_assignment_into(assign, env, &mut out)?
                                }
                                Expression::UpdateExpression(update) => {
                                    self.lower_update_expr_into(update, env, &mut out)?
                                }
                                other => {
                                    let val = self.lower_expr(other, env)?;
                                    let tmp = env.fresh_internal("$seq");
                                    out.push((tmp, val));
                                }
                            }
                        }
                        let next = if rest.is_empty() && tail_cont.is_none() {
                            CoreExpr::Lit(Literal::Null)
                        } else {
                            self.lower_stmt_list(rest, env, tail_cont)?
                        };
                        Ok(wrap_lets(out, next))
                    }
                    other => {
                        if let Expression::CallExpression(call) = other {
                            if let Some(out) =
                                self.try_lower_object_mark_stmt(call, rest, env, tail_cont)?
                            {
                                return Ok(out);
                            }
                            if let Some(out) =
                                self.try_lower_push_stmt(call, rest, env, tail_cont)?
                            {
                                return Ok(out);
                            }
                            if let Some(out) =
                                self.try_lower_reverse_sort_stmt(call, rest, env, tail_cont)?
                            {
                                return Ok(out);
                            }
                            if let Some(out) =
                                self.try_lower_array_mutator_stmt(call, rest, env, tail_cont)?
                            {
                                return Ok(out);
                            }
                        }
                        if let Expression::UnaryExpression(un) = other {
                            if let Some(out) =
                                self.try_lower_delete_stmt(un, rest, env, tail_cont)?
                            {
                                return Ok(out);
                            }
                        }
                        let val = self.lower_expr(other, env)?;
                        if rest.is_empty() && tail_cont.is_none() {
                            Ok(val)
                        } else {
                            let next = self.lower_stmt_list(rest, env, tail_cont)?;
                            let tmp = env.fresh_internal("$seq");
                            Ok(CoreExpr::let_in(tmp, val, next))
                        }
                    }
                }
            }
            Statement::ReturnStatement(ret) => {
                let value = match &ret.argument {
                    Some(expr) => self.lower_expr(expr, env)?,
                    None => CoreExpr::Lit(Literal::Null),
                };
                if env.return_envelope {
                    Ok(switch_envelope(value, true))
                } else {
                    Ok(value)
                }
            }
            Statement::IfStatement(if_stmt) => self.lower_if_stmt(if_stmt, rest, env, tail_cont),
            Statement::WhileStatement(while_stmt) => {
                self.lower_while(while_stmt, rest, env, tail_cont)
            }
            Statement::DoWhileStatement(do_stmt) => {
                self.lower_do_while(do_stmt, rest, env, tail_cont)
            }
            Statement::ForStatement(for_stmt) => self.lower_for(for_stmt, rest, env, tail_cont),
            Statement::BlockStatement(block) => self.lower_block_stmt(block, rest, env, tail_cont),
            Statement::ExportNamedDeclaration(exp) => {
                if let Some(decl) = &exp.declaration {
                    self.lower_declaration(decl, rest, env, tail_cont)
                } else {
                    Err(LowerError::unsupported(
                        span_of(exp.span),
                        "export list without a declaration is not supported",
                    ))
                }
            }
            Statement::EmptyStatement(_) => self.lower_stmt_list(rest, env, tail_cont),
            Statement::BreakStatement(s) => {
                if s.label.is_some() {
                    return Err(LowerError::unsupported(
                        span_of(s.span),
                        "labeled break statements are not supported",
                    ));
                }
                match &env.break_ctx {
                    Some(BreakContext::Switch { vars }) => {
                        Ok(switch_envelope(switch_state_expr(vars, env), false))
                    }
                    Some(BreakContext::UnsupportedLoop) => Err(LowerError::unsupported(
                        span_of(s.span),
                        "break statements in loops are not supported",
                    )),
                    None => Err(LowerError::unsupported(
                        span_of(s.span),
                        "break statement is not inside a switch",
                    )),
                }
            }
            Statement::ContinueStatement(s) => Err(LowerError::unsupported(
                span_of(s.span),
                "continue statements are not supported",
            )),
            Statement::SwitchStatement(s) => self.lower_switch_stmt(s, rest, env, tail_cont),
            Statement::ThrowStatement(s) => Err(LowerError::unsupported(
                span_of(s.span),
                "throw statements are not supported",
            )),
            Statement::TryStatement(s) => Err(LowerError::unsupported(
                span_of(s.span),
                "try/catch/finally is not supported",
            )),
            Statement::ForInStatement(s) => Err(LowerError::unsupported(
                span_of(s.span),
                "for...in loops are not supported",
            )),
            Statement::ForOfStatement(s) => self.lower_for_of(s, rest, env, tail_cont),
            Statement::LabeledStatement(s) => Err(LowerError::unsupported(
                span_of(s.span),
                "labeled statements are not supported",
            )),
            Statement::WithStatement(s) => Err(LowerError::unsupported(
                span_of(s.span),
                "with statements are not supported",
            )),
            Statement::ClassDeclaration(s) => Err(LowerError::unsupported(
                span_of(s.span),
                "class declarations are not supported",
            )),
            Statement::ImportDeclaration(s) => Err(LowerError::unsupported(
                span_of(s.span),
                "import declarations are not supported",
            )),
            Statement::ExportDefaultDeclaration(s) => Err(LowerError::unsupported(
                span_of(s.span),
                "export default is not supported",
            )),
            Statement::ExportAllDeclaration(s) => Err(LowerError::unsupported(
                span_of(s.span),
                "export * is not supported",
            )),
            other => {
                let span = span_of(GetSpan::span(other));
                Err(LowerError::unsupported(
                    span,
                    format!(
                        "statement form `{}` is not supported",
                        statement_kind(other)
                    ),
                ))
            }
        }
    }

    fn lower_declaration(
        &self,
        decl: &Declaration<'a>,
        rest: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<CoreExpr, LowerError> {
        match decl {
            Declaration::VariableDeclaration(v) => {
                self.lower_var_decl(&v.declarations, rest, env, tail_cont)
            }
            Declaration::FunctionDeclaration(f) => {
                self.lower_function_decl(f, rest, env, tail_cont)
            }
            other => {
                let span = span_of(GetSpan::span(other));
                Err(LowerError::unsupported(
                    span,
                    format!("declaration is not supported: {other:?}"),
                ))
            }
        }
    }

    fn lower_single_stmt(
        &self,
        stmt: &Statement<'a>,
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<CoreExpr, LowerError> {
        self.lower_stmt_list(std::slice::from_ref(stmt), env, tail_cont)
    }

    /// Lowers declarators into `env` and appends SSA bindings to `out`.
    fn bind_var_decls_into(
        &self,
        decls: &[VariableDeclarator<'a>],
        env: &mut LowerEnv,
        out: &mut Vec<(String, CoreExpr)>,
    ) -> Result<(), LowerError> {
        for decl in decls {
            let init_expr = match &decl.init {
                Some(expr) => self.lower_expr(expr, env)?,
                None => CoreExpr::Lit(Literal::Null),
            };
            self.bind_pattern_into(&decl.id, init_expr, env, out)?;
        }
        Ok(())
    }

    fn lower_var_decl(
        &self,
        decls: &[VariableDeclarator<'a>],
        rest: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<CoreExpr, LowerError> {
        let Some((first, tail_decls)) = decls.split_first() else {
            return self.lower_stmt_list(rest, env, tail_cont);
        };

        let arity_hint = first
            .init
            .as_ref()
            .and_then(|expr| self.expr_arity_hint(expr, env));
        let init_expr = match &first.init {
            Some(expr) => self.lower_expr(expr, env)?,
            None => CoreExpr::Lit(Literal::Null),
        };

        let mut bindings = Vec::new();
        self.bind_pattern_into(&first.id, init_expr, env, &mut bindings)?;
        if let (Some(arity), BindingPatternKind::BindingIdentifier(ident)) =
            (arity_hint, &first.id.kind)
        {
            env.set_fn_arity(ident.symbol_id.get(), ident.name.as_str(), arity);
        }
        let body = self.lower_var_decl(tail_decls, rest, env, tail_cont)?;
        Ok(wrap_lets(bindings, body))
    }

    /// Lowers a binding pattern into a list of SSA `let` bindings. Object
    /// properties use record projection; array elements use numeric `Index`.
    fn bind_pattern_into(
        &self,
        pattern: &BindingPattern<'a>,
        value: CoreExpr,
        env: &mut LowerEnv,
        out: &mut Vec<(String, CoreExpr)>,
    ) -> Result<(), LowerError> {
        match &pattern.kind {
            BindingPatternKind::BindingIdentifier(ident) => {
                let sym_id = ident.symbol_id.get();
                if let Some(len) = static_collection_len(&value) {
                    let ssa_name = env.alloc_name(ident.name.as_str());
                    if let Some(id) = sym_id {
                        env.symbols.insert(id, ssa_name.clone());
                    }
                    env.name_map
                        .insert(ident.name.to_string(), ssa_name.clone());
                    env.known_lengths.insert(ssa_name.clone(), len);
                    out.push((ssa_name, value));
                    return Ok(());
                }
                let ssa_name = env.bind_fresh(sym_id, ident.name.as_str());
                out.push((ssa_name, value));
                Ok(())
            }
            BindingPatternKind::ObjectPattern(obj) => {
                if obj.rest.is_some() {
                    return Err(LowerError::unsupported(
                        span_of(obj.span),
                        "object rest destructuring is not supported",
                    ));
                }
                let tmp = env.fresh_internal("$destructure");
                out.push((tmp.clone(), value));
                for prop in &obj.properties {
                    if prop.computed {
                        return Err(LowerError::unsupported(
                            span_of(prop.span),
                            "computed destructuring key is not supported",
                        ));
                    }
                    let key = match &prop.key {
                        PropertyKey::StaticIdentifier(id) => id.name.to_string(),
                        PropertyKey::StringLiteral(s) => s.value.to_string(),
                        PropertyKey::NumericLiteral(n) => n.value.to_string(),
                        other => {
                            return Err(LowerError::unsupported(
                                span_of(GetSpan::span(&prop.key)),
                                format!("destructuring key is not supported: {other:?}"),
                            ));
                        }
                    };
                    let projected = match &prop.value.kind {
                        BindingPatternKind::AssignmentPattern(_) => CoreExpr::Index(
                            Box::new(CoreExpr::Var(tmp.clone())),
                            Box::new(CoreExpr::Lit(Literal::String(key))),
                        ),
                        _ => CoreExpr::FieldAccess(Box::new(CoreExpr::Var(tmp.clone())), key),
                    };
                    self.bind_pattern_into(&prop.value, projected, env, out)?;
                }
                Ok(())
            }
            BindingPatternKind::ArrayPattern(arr) => {
                if arr.rest.is_some() {
                    return Err(LowerError::unsupported(
                        span_of(arr.span),
                        "array rest destructuring is not supported",
                    ));
                }
                let tmp = env.fresh_internal("$destructure");
                out.push((tmp.clone(), value));
                for (idx, elem) in arr.elements.iter().enumerate() {
                    let Some(elem) = elem else {
                        continue;
                    };
                    let projected = CoreExpr::Index(
                        Box::new(CoreExpr::Var(tmp.clone())),
                        Box::new(CoreExpr::Lit(Literal::Number(idx as f64))),
                    );
                    self.bind_pattern_into(elem, projected, env, out)?;
                }
                Ok(())
            }
            BindingPatternKind::AssignmentPattern(assign) => {
                let tmp = env.fresh_internal("$default");
                out.push((tmp.clone(), value));
                let default = self.lower_expr(&assign.right, env)?;
                let is_null = CoreExpr::BinOp(
                    BinOp::StrictEq,
                    Box::new(CoreExpr::Var(tmp.clone())),
                    Box::new(CoreExpr::Lit(Literal::Null)),
                );
                let chosen = CoreExpr::If(
                    Box::new(is_null),
                    Box::new(default),
                    Box::new(CoreExpr::Var(tmp)),
                );
                self.bind_pattern_into(&assign.left, chosen, env, out)
            }
        }
    }

    fn lower_function_decl(
        &self,
        func: &Function<'a>,
        rest: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<CoreExpr, LowerError> {
        if func.r#async {
            return Err(LowerError::unsupported(
                span_of(func.span),
                "async functions are not supported",
            ));
        }
        if func.generator {
            return Err(LowerError::unsupported(
                span_of(func.span),
                "generator functions are not supported",
            ));
        }
        let ident = func.id.as_ref().ok_or_else(|| {
            LowerError::unsupported(span_of(func.span), "anonymous function declaration")
        })?;
        let name = ident.name.as_str();
        let sym_id = ident.symbol_id.get();
        let bound_name = env.bind_fresh(sym_id, name);
        env.set_fn_arity(sym_id, name, func.params.items.len());
        let fn_expr = self.lower_function_body(&func.params, func.body.as_deref(), env)?;
        let fixed = CoreExpr::Fix(Box::new(CoreExpr::lam(bound_name.clone(), fn_expr)));
        let next = self.lower_stmt_list(rest, env, tail_cont)?;
        Ok(CoreExpr::let_in(bound_name, fixed, next))
    }

    /// Binds parameter names and patterns into a fresh function environment.
    /// Plain identifiers become lambda parameters; patterns and defaults use a
    /// temporary lambda parameter plus `let` bindings around the function body.
    fn bind_params(
        &self,
        params: &FormalParameters<'a>,
        env: &mut LowerEnv,
    ) -> Result<(Vec<String>, Vec<(String, CoreExpr)>), LowerError> {
        let mut param_names = Vec::with_capacity(params.items.len());
        let mut bindings = Vec::new();
        for param in &params.items {
            match &param.pattern.kind {
                BindingPatternKind::BindingIdentifier(ident) => {
                    let sym_id = ident.symbol_id.get();
                    let ssa_name = env.bind_fresh(sym_id, ident.name.as_str());
                    param_names.push(ssa_name);
                }
                _ => {
                    let temp = env.fresh_internal("$param");
                    param_names.push(temp.clone());
                    self.bind_pattern_into(
                        &param.pattern,
                        CoreExpr::Var(temp),
                        env,
                        &mut bindings,
                    )?;
                }
            }
        }
        Ok((param_names, bindings))
    }

    fn lower_function_body(
        &self,
        params: &FormalParameters<'a>,
        body: Option<&FunctionBody<'a>>,
        parent_env: &LowerEnv,
    ) -> Result<CoreExpr, LowerError> {
        if params.rest.is_some() {
            return Err(LowerError::unsupported(
                span_of(params.span),
                "rest parameters are not supported",
            ));
        }
        let mut fn_env = parent_env.clone();
        fn_env.break_ctx = None;
        fn_env.return_envelope = false;
        fn_env.enter_function_boundary();
        let (param_names, param_bindings) = self.bind_params(params, &mut fn_env)?;

        let fallthrough = CoreExpr::Lit(Literal::Null);
        let expr = match body {
            Some(b) => self.lower_stmt_scope(&b.statements, &mut fn_env, Some(&fallthrough))?,
            None => CoreExpr::Lit(Literal::Null),
        };
        let mut expr = wrap_lets(param_bindings, expr);
        for p in param_names.into_iter().rev() {
            expr = CoreExpr::lam(p, expr);
        }
        if params.items.is_empty() {
            expr = CoreExpr::lam("_unit", expr);
        }
        Ok(expr)
    }

    fn lower_assignment_stmt(
        &self,
        assign: &AssignmentExpression<'a>,
        rest: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<CoreExpr, LowerError> {
        if matches!(assign.operator, AssignmentOperator::Assign)
            && matches!(
                assign.left,
                AssignmentTarget::ArrayAssignmentTarget(_)
                    | AssignmentTarget::ObjectAssignmentTarget(_)
            )
        {
            let mut bindings = Vec::new();
            let rhs = self.lower_expr(&assign.right, env)?;
            self.lower_destructure_target(&assign.left, rhs, env, &mut bindings)?;
            let next = self.lower_stmt_list(rest, env, tail_cont)?;
            return Ok(wrap_lets(bindings, next));
        }
        if let Some(out) = self.try_lower_property_assignment_stmt(assign, rest, env, tail_cont)? {
            return Ok(out);
        }
        let mut bindings = Vec::new();
        self.lower_assignment_into(assign, env, &mut bindings)?;
        let next = self.lower_stmt_list(rest, env, tail_cont)?;
        Ok(wrap_lets(bindings, next))
    }

    /// Lowers `obj.x = v`, `obj[k] = v`, and their compound forms as a statement
    /// into a fresh binding for the object, like `push` and `delete`. The
    /// object must be a bound variable and must not be captured by a nested
    /// function; nested property targets stay refused.
    fn try_lower_property_assignment_stmt(
        &self,
        assign: &AssignmentExpression<'a>,
        rest: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<Option<CoreExpr>, LowerError> {
        let (object, key, is_computed) = match &assign.left {
            AssignmentTarget::StaticMemberExpression(member) => (
                &member.object,
                CoreExpr::Lit(Literal::String(member.property.name.to_string())),
                false,
            ),
            AssignmentTarget::ComputedMemberExpression(member) => {
                let key = self.lower_expr(&member.expression, env)?;
                (&member.object, key, true)
            }
            _ => return Ok(None),
        };
        let Expression::Identifier(ident) = object else {
            return Err(LowerError::mutation(
                span_of(assign.left.span()),
                "nested property assignment mutates shared state",
            ));
        };
        let sym_id = self.reference_symbol(ident);
        let base_name = ident.name.as_str();
        let current = env.lookup(sym_id, base_name);
        if env.captured_values.contains(&current) {
            return Err(LowerError::mutation(
                span_of(assign.span),
                format!("mutation of captured variable `{base_name}` is not supported"),
            ));
        }
        let key_tmp = env.fresh_internal("$setkey");
        let old_tmp = env.fresh_internal("$setold");
        let new_tmp = env.fresh_internal("$setval");
        let rhs = self.lower_expr(&assign.right, env)?;
        let old_read = if is_computed {
            self.prim_call(
                "index",
                vec![
                    CoreExpr::Var(current.clone()),
                    CoreExpr::Var(key_tmp.clone()),
                ],
            )
        } else {
            self.prim_call(
                "field",
                vec![
                    CoreExpr::Var(current.clone()),
                    CoreExpr::Var(key_tmp.clone()),
                ],
            )
        };
        let old_var = || CoreExpr::Var(old_tmp.clone());
        let new_val = match assign.operator {
            AssignmentOperator::Assign => rhs,
            AssignmentOperator::LogicalOr => CoreExpr::let_in(
                old_tmp.clone(),
                old_read,
                CoreExpr::If(Box::new(old_var()), Box::new(old_var()), Box::new(rhs)),
            ),
            AssignmentOperator::LogicalAnd => CoreExpr::let_in(
                old_tmp.clone(),
                old_read,
                CoreExpr::If(Box::new(old_var()), Box::new(rhs), Box::new(old_var())),
            ),
            AssignmentOperator::LogicalNullish => CoreExpr::let_in(
                old_tmp.clone(),
                old_read,
                CoreExpr::If(
                    Box::new(CoreExpr::BinOp(
                        BinOp::StrictNeq,
                        Box::new(old_var()),
                        Box::new(CoreExpr::Lit(Literal::Null)),
                    )),
                    Box::new(old_var()),
                    Box::new(rhs),
                ),
            ),
            op => {
                let bin = match op {
                    AssignmentOperator::Addition => BinOp::Add,
                    AssignmentOperator::Subtraction => BinOp::Sub,
                    AssignmentOperator::Multiplication => BinOp::Mul,
                    AssignmentOperator::Division => BinOp::Div,
                    AssignmentOperator::Remainder => BinOp::Mod,
                    AssignmentOperator::Exponential => BinOp::Exp,
                    AssignmentOperator::ShiftLeft => BinOp::Shl,
                    AssignmentOperator::ShiftRight => BinOp::Shr,
                    AssignmentOperator::ShiftRightZeroFill => BinOp::UShr,
                    AssignmentOperator::BitwiseOR => BinOp::BitOr,
                    AssignmentOperator::BitwiseXOR => BinOp::BitXor,
                    AssignmentOperator::BitwiseAnd => BinOp::BitAnd,
                    _ => unreachable!(),
                };
                CoreExpr::let_in(
                    old_tmp.clone(),
                    old_read,
                    CoreExpr::BinOp(bin, Box::new(old_var()), Box::new(rhs)),
                )
            }
        };
        let set_call = self.prim_call(
            "object_set",
            vec![
                CoreExpr::Var(current),
                CoreExpr::Var(key_tmp.clone()),
                CoreExpr::Var(new_tmp.clone()),
            ],
        );
        let next_ssa = env.bind_fresh(sym_id, base_name);
        let next = self.lower_stmt_list(rest, env, tail_cont)?;
        let with_set = CoreExpr::let_in(next_ssa, set_call, next);
        let with_new = CoreExpr::let_in(new_tmp, new_val, with_set);
        let with_key = CoreExpr::let_in(key_tmp, key, with_new);
        Ok(Some(with_key))
    }

    /// Rebinds an identifier target of a destructuring assignment statement.
    fn rebind_destructure_ident(
        &self,
        ident: &IdentifierReference<'a>,
        value: CoreExpr,
        env: &mut LowerEnv,
        out: &mut Vec<(String, CoreExpr)>,
    ) -> Result<(), LowerError> {
        let sym_id = self.reference_symbol(ident);
        let base_name = ident.name.as_str();
        let current = env.lookup(sym_id, base_name);
        if env.captured_values.contains(&current) {
            return Err(LowerError::mutation(
                span_of(ident.span),
                format!("mutation of captured variable `{base_name}` is not supported"),
            ));
        }
        let next_ssa = env.bind_fresh(sym_id, base_name);
        out.push((next_ssa, value));
        Ok(())
    }

    /// Lowers the left-hand pattern of a destructuring assignment statement.
    fn lower_destructure_target(
        &self,
        target: &AssignmentTarget<'a>,
        value: CoreExpr,
        env: &mut LowerEnv,
        out: &mut Vec<(String, CoreExpr)>,
    ) -> Result<(), LowerError> {
        let tmp = env.fresh_internal("$destrval");
        out.push((tmp.clone(), value));
        match target {
            AssignmentTarget::AssignmentTargetIdentifier(ident) => {
                self.rebind_destructure_ident(ident, CoreExpr::Var(tmp), env, out)
            }
            AssignmentTarget::ArrayAssignmentTarget(arr) => {
                self.lower_destructure_array(&tmp, arr, env, out)
            }
            AssignmentTarget::ObjectAssignmentTarget(obj) => {
                self.lower_destructure_object(&tmp, obj, env, out)
            }
            other => Err(LowerError::unsupported(
                span_of(GetSpan::span(other)),
                "destructuring assignment target is not supported",
            )),
        }
    }

    fn lower_destructure_array(
        &self,
        tmp: &str,
        arr: &ArrayAssignmentTarget<'a>,
        env: &mut LowerEnv,
        out: &mut Vec<(String, CoreExpr)>,
    ) -> Result<(), LowerError> {
        if arr.rest.is_some() {
            return Err(LowerError::unsupported(
                span_of(arr.span),
                "array rest destructuring is not supported",
            ));
        }
        for (idx, elem) in arr.elements.iter().enumerate() {
            let Some(elem) = elem else {
                continue;
            };
            let projected = CoreExpr::Index(
                Box::new(CoreExpr::Var(tmp.to_string())),
                Box::new(CoreExpr::Lit(Literal::Number(idx as f64))),
            );
            self.lower_destructure_element(elem, projected, env, out)?;
        }
        Ok(())
    }

    fn lower_destructure_object(
        &self,
        tmp: &str,
        obj: &ObjectAssignmentTarget<'a>,
        env: &mut LowerEnv,
        out: &mut Vec<(String, CoreExpr)>,
    ) -> Result<(), LowerError> {
        if obj.rest.is_some() {
            return Err(LowerError::unsupported(
                span_of(obj.span),
                "object rest destructuring is not supported",
            ));
        }
        for prop in &obj.properties {
            match prop {
                AssignmentTargetProperty::AssignmentTargetPropertyIdentifier(p) => {
                    let key = p.binding.name.to_string();
                    let projected = CoreExpr::Index(
                        Box::new(CoreExpr::Var(tmp.to_string())),
                        Box::new(CoreExpr::Lit(Literal::String(key))),
                    );
                    if let Some(init) = &p.init {
                        let default = self.lower_expr(init, env)?;
                        let default_tmp = env.fresh_internal("$destrdef");
                        out.push((default_tmp.clone(), projected));
                        let is_null = CoreExpr::BinOp(
                            BinOp::StrictEq,
                            Box::new(CoreExpr::Var(default_tmp.clone())),
                            Box::new(CoreExpr::Lit(Literal::Null)),
                        );
                        let chosen = CoreExpr::If(
                            Box::new(is_null),
                            Box::new(default),
                            Box::new(CoreExpr::Var(default_tmp)),
                        );
                        self.rebind_destructure_ident(&p.binding, chosen, env, out)?;
                    } else {
                        self.rebind_destructure_ident(&p.binding, projected, env, out)?;
                    }
                }
                AssignmentTargetProperty::AssignmentTargetPropertyProperty(p) => {
                    if p.computed {
                        return Err(LowerError::unsupported(
                            span_of(p.span),
                            "computed destructuring key is not supported",
                        ));
                    }
                    let key = match &p.name {
                        PropertyKey::StaticIdentifier(id) => id.name.to_string(),
                        PropertyKey::StringLiteral(s) => s.value.to_string(),
                        PropertyKey::NumericLiteral(n) => n.value.to_string(),
                        other => {
                            return Err(LowerError::unsupported(
                                span_of(GetSpan::span(&p.name)),
                                format!("destructuring key is not supported: {other:?}"),
                            ));
                        }
                    };
                    let projected = CoreExpr::Index(
                        Box::new(CoreExpr::Var(tmp.to_string())),
                        Box::new(CoreExpr::Lit(Literal::String(key))),
                    );
                    self.lower_destructure_element(&p.binding, projected, env, out)?;
                }
            }
        }
        Ok(())
    }

    fn lower_destructure_element(
        &self,
        elem: &AssignmentTargetMaybeDefault<'a>,
        value: CoreExpr,
        env: &mut LowerEnv,
        out: &mut Vec<(String, CoreExpr)>,
    ) -> Result<(), LowerError> {
        match elem {
            AssignmentTargetMaybeDefault::AssignmentTargetWithDefault(d) => {
                let tmp = env.fresh_internal("$destrdef");
                out.push((tmp.clone(), value));
                let default = self.lower_expr(&d.init, env)?;
                let is_null = CoreExpr::BinOp(
                    BinOp::StrictEq,
                    Box::new(CoreExpr::Var(tmp.clone())),
                    Box::new(CoreExpr::Lit(Literal::Null)),
                );
                let chosen = CoreExpr::If(
                    Box::new(is_null),
                    Box::new(default),
                    Box::new(CoreExpr::Var(tmp)),
                );
                self.lower_destructure_target(&d.binding, chosen, env, out)
            }
            AssignmentTargetMaybeDefault::AssignmentTargetIdentifier(ident) => {
                self.rebind_destructure_ident(ident, value, env, out)
            }
            AssignmentTargetMaybeDefault::ArrayAssignmentTarget(arr) => {
                let tmp = env.fresh_internal("$destrval");
                out.push((tmp.clone(), value));
                self.lower_destructure_array(&tmp, arr, env, out)
            }
            AssignmentTargetMaybeDefault::ObjectAssignmentTarget(obj) => {
                let tmp = env.fresh_internal("$destrval");
                out.push((tmp.clone(), value));
                self.lower_destructure_object(&tmp, obj, env, out)
            }
            _ => Err(LowerError::unsupported(
                span_of(GetSpan::span(elem)),
                "destructuring assignment element is not supported",
            )),
        }
    }

    /// Lowers an assignment into SSA bindings appended to `out` and updates `env`.
    fn lower_assignment_into(
        &self,
        assign: &AssignmentExpression<'a>,
        env: &mut LowerEnv,
        out: &mut Vec<(String, CoreExpr)>,
    ) -> Result<(), LowerError> {
        let AssignmentTarget::AssignmentTargetIdentifier(ident) = &assign.left else {
            return Err(LowerError::mutation(
                span_of(assign.left.span()),
                "property/index assignment (e.g. obj.x = 1) mutates shared state",
            ));
        };

        let base_name = ident.name.as_str();
        let arity_hint = self.expr_arity_hint(&assign.right, env);
        let mut right_expr = &assign.right;
        while let Expression::ParenthesizedExpression(p) = right_expr {
            right_expr = &p.expression;
        }
        let rhs = match right_expr {
            Expression::AssignmentExpression(inner)
                if matches!(assign.operator, AssignmentOperator::Assign)
                    && matches!(inner.left, AssignmentTarget::AssignmentTargetIdentifier(_)) =>
            {
                self.lower_assignment_into(inner, env, out)?;
                let AssignmentTarget::AssignmentTargetIdentifier(inner_ident) = &inner.left else {
                    unreachable!()
                };
                let inner_sym = self.reference_symbol(inner_ident);
                CoreExpr::Var(env.lookup(inner_sym, inner_ident.name.as_str()))
            }
            _ => self.lower_expr(&assign.right, env)?,
        };
        let sym_id = self.reference_symbol(ident);
        let current = env.lookup(sym_id, base_name);
        if env.captured_values.contains(&current) {
            return Err(LowerError::mutation(
                span_of(assign.span),
                format!("mutation of captured variable `{base_name}` is not supported"),
            ));
        }

        let val = match assign.operator {
            AssignmentOperator::Assign => rhs,
            AssignmentOperator::LogicalOr => CoreExpr::If(
                Box::new(CoreExpr::Var(current.clone())),
                Box::new(CoreExpr::Var(current.clone())),
                Box::new(rhs),
            ),
            AssignmentOperator::LogicalAnd => CoreExpr::If(
                Box::new(CoreExpr::Var(current.clone())),
                Box::new(rhs),
                Box::new(CoreExpr::Var(current.clone())),
            ),
            AssignmentOperator::LogicalNullish => CoreExpr::If(
                Box::new(CoreExpr::BinOp(
                    BinOp::StrictNeq,
                    Box::new(CoreExpr::Var(current.clone())),
                    Box::new(CoreExpr::Lit(Literal::Null)),
                )),
                Box::new(CoreExpr::Var(current.clone())),
                Box::new(rhs),
            ),
            AssignmentOperator::Addition => {
                CoreExpr::BinOp(BinOp::Add, Box::new(CoreExpr::Var(current)), Box::new(rhs))
            }
            AssignmentOperator::Subtraction => {
                CoreExpr::BinOp(BinOp::Sub, Box::new(CoreExpr::Var(current)), Box::new(rhs))
            }
            AssignmentOperator::Multiplication => {
                CoreExpr::BinOp(BinOp::Mul, Box::new(CoreExpr::Var(current)), Box::new(rhs))
            }
            AssignmentOperator::Division => {
                CoreExpr::BinOp(BinOp::Div, Box::new(CoreExpr::Var(current)), Box::new(rhs))
            }
            AssignmentOperator::Remainder => {
                CoreExpr::BinOp(BinOp::Mod, Box::new(CoreExpr::Var(current)), Box::new(rhs))
            }
            AssignmentOperator::Exponential => {
                CoreExpr::BinOp(BinOp::Exp, Box::new(CoreExpr::Var(current)), Box::new(rhs))
            }
            AssignmentOperator::ShiftLeft => {
                CoreExpr::BinOp(BinOp::Shl, Box::new(CoreExpr::Var(current)), Box::new(rhs))
            }
            AssignmentOperator::ShiftRight => {
                CoreExpr::BinOp(BinOp::Shr, Box::new(CoreExpr::Var(current)), Box::new(rhs))
            }
            AssignmentOperator::ShiftRightZeroFill => {
                CoreExpr::BinOp(BinOp::UShr, Box::new(CoreExpr::Var(current)), Box::new(rhs))
            }
            AssignmentOperator::BitwiseOR => CoreExpr::BinOp(
                BinOp::BitOr,
                Box::new(CoreExpr::Var(current)),
                Box::new(rhs),
            ),
            AssignmentOperator::BitwiseXOR => CoreExpr::BinOp(
                BinOp::BitXor,
                Box::new(CoreExpr::Var(current)),
                Box::new(rhs),
            ),
            AssignmentOperator::BitwiseAnd => CoreExpr::BinOp(
                BinOp::BitAnd,
                Box::new(CoreExpr::Var(current)),
                Box::new(rhs),
            ),
        };

        let next_ssa = env.bind_fresh(sym_id, base_name);
        if let Some(arity) = arity_hint {
            env.set_fn_arity(sym_id, base_name, arity);
        }
        out.push((next_ssa, val));
        Ok(())
    }

    fn try_lower_property_update_stmt(
        &self,
        update: &UpdateExpression<'a>,
        rest: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<Option<CoreExpr>, LowerError> {
        let (object, key, is_computed) = match &update.argument {
            SimpleAssignmentTarget::StaticMemberExpression(member) => (
                &member.object,
                CoreExpr::Lit(Literal::String(member.property.name.to_string())),
                false,
            ),
            SimpleAssignmentTarget::ComputedMemberExpression(member) => {
                let key = self.lower_expr(&member.expression, env)?;
                (&member.object, key, true)
            }
            _ => return Ok(None),
        };
        let Expression::Identifier(ident) = object else {
            return Err(LowerError::mutation(
                span_of(update.span),
                "update expressions on nested properties mutate shared state",
            ));
        };
        let sym_id = self.reference_symbol(ident);
        let base_name = ident.name.as_str();
        let current = env.lookup(sym_id, base_name);
        if env.captured_values.contains(&current) {
            return Err(LowerError::mutation(
                span_of(update.span),
                format!("mutation of captured variable `{base_name}` is not supported"),
            ));
        }
        let key_tmp = env.fresh_internal("$updkey");
        let old_tmp = env.fresh_internal("$updold");
        let new_tmp = env.fresh_internal("$updval");
        let old_read = if is_computed {
            self.prim_call(
                "index",
                vec![
                    CoreExpr::Var(current.clone()),
                    CoreExpr::Var(key_tmp.clone()),
                ],
            )
        } else {
            self.prim_call(
                "field",
                vec![
                    CoreExpr::Var(current.clone()),
                    CoreExpr::Var(key_tmp.clone()),
                ],
            )
        };
        let prim_name = match update.operator {
            UpdateOperator::Increment => "inc",
            UpdateOperator::Decrement => "dec",
        };
        let new_val = self.prim_call(prim_name, vec![CoreExpr::Var(old_tmp.clone())]);
        let set_call = self.prim_call(
            "object_set",
            vec![
                CoreExpr::Var(current),
                CoreExpr::Var(key_tmp.clone()),
                CoreExpr::Var(new_tmp.clone()),
            ],
        );
        let next_ssa = env.bind_fresh(sym_id, base_name);
        let next = self.lower_stmt_list(rest, env, tail_cont)?;
        let with_set = CoreExpr::let_in(next_ssa, set_call, next);
        let with_new = CoreExpr::let_in(new_tmp, new_val, with_set);
        let with_old = CoreExpr::let_in(old_tmp, old_read, with_new);
        let with_key = CoreExpr::let_in(key_tmp, key, with_old);
        Ok(Some(with_key))
    }

    fn lower_update_expr_into(
        &self,
        update: &UpdateExpression<'a>,
        env: &mut LowerEnv,
        out: &mut Vec<(String, CoreExpr)>,
    ) -> Result<(), LowerError> {
        let SimpleAssignmentTarget::AssignmentTargetIdentifier(ident) = &update.argument else {
            return Err(LowerError::mutation(
                span_of(update.span),
                "update expressions on properties/indices mutate shared state",
            ));
        };
        let base_name = ident.name.as_str();
        let sym_id = self.reference_symbol(ident);
        let current = env.lookup(sym_id, base_name);
        if env.captured_values.contains(&current) {
            return Err(LowerError::mutation(
                span_of(update.span),
                format!("mutation of captured variable `{base_name}` is not supported"),
            ));
        }
        let prim_name = match update.operator {
            UpdateOperator::Increment => "inc",
            UpdateOperator::Decrement => "dec",
        };
        let val = self.prim_call(prim_name, vec![CoreExpr::Var(current)]);
        let next_ssa = env.bind_fresh(sym_id, base_name);
        out.push((next_ssa, val));
        Ok(())
    }

    fn lower_block_stmt(
        &self,
        block: &BlockStatement<'a>,
        rest: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<CoreExpr, LowerError> {
        // When nothing follows the block, the block's own value is the result.
        if rest.is_empty() && tail_cont.is_none() {
            let mut branch_env = env.clone();
            let branch_expr = self.lower_stmt_scope(&block.body, &mut branch_env, None)?;
            *env = branch_env;
            return Ok(branch_expr);
        }
        // A block is sequential SSA in this IR: probe the body to learn the
        // post-block symbol bindings, lower the continuation in that env, then
        // lower the body with the continuation as its tail. This preserves
        // shadowing via SymbolId without introducing a join lambda inside
        // loops (which would add a non-tail call per iteration).
        let mut body_env = env.clone();
        self.lower_stmt_scope(&block.body, &mut body_env, None)?;
        let mut rest_env = body_env.clone();
        let rest_expr = self.lower_stmt_list(rest, &mut rest_env, tail_cont)?;

        let mut branch_env = env.clone();
        let branch_expr = self.lower_stmt_scope(&block.body, &mut branch_env, Some(&rest_expr))?;
        *env = rest_env;
        Ok(branch_expr)
    }

    fn lower_if_stmt(
        &self,
        if_stmt: &IfStatement<'a>,
        rest: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<CoreExpr, LowerError> {
        let cond = self.lower_expr(&if_stmt.test, env)?;

        let mut mutated = HashSet::new();
        collect_assigned_inner(&if_stmt.consequent, &mut mutated);
        if let Some(alt) = &if_stmt.alternate {
            collect_assigned_inner(alt, &mut mutated);
        }

        if mutated.is_empty() {
            if rest.is_empty() && tail_cont.is_none() {
                let mut then_env = env.clone();
                let then_expr = self.lower_single_stmt(&if_stmt.consequent, &mut then_env, None)?;
                let else_expr = match &if_stmt.alternate {
                    Some(alt) => {
                        let mut else_env = env.clone();
                        self.lower_single_stmt(alt, &mut else_env, None)?
                    }
                    None => CoreExpr::Lit(Literal::Null),
                };
                return Ok(CoreExpr::If(
                    Box::new(cond),
                    Box::new(then_expr),
                    Box::new(else_expr),
                ));
            }
            let mut rest_env = env.clone();
            let rest_expr = self.lower_stmt_list(rest, &mut rest_env, tail_cont)?;
            let mut then_env = env.clone();
            let then_expr =
                self.lower_single_stmt(&if_stmt.consequent, &mut then_env, Some(&rest_expr))?;
            let else_expr = match &if_stmt.alternate {
                Some(alt) => {
                    let mut else_env = env.clone();
                    self.lower_single_stmt(alt, &mut else_env, Some(&rest_expr))?
                }
                None => rest_expr,
            };
            *env = rest_env;
            return Ok(CoreExpr::If(
                Box::new(cond),
                Box::new(then_expr),
                Box::new(else_expr),
            ));
        }

        let mut phi_vars: Vec<String> = mutated.into_iter().collect();
        phi_vars.sort();

        // Simple branches (assignments, declarations, nested simple `if`)
        // lower to conditional expressions for the mutated variables. This
        // keeps a single recursive loop call in a loop body instead of
        // duplicating the call through a join lambda, which the current
        // engine cannot reduce inside a cyclic `Fix`.
        if let Some(out) = self.try_lower_if_conditional(
            if_stmt, &phi_vars, &cond, rest, env, tail_cont,
        )? {
            return Ok(out);
        }

        let join_name = env.fresh_internal("$phi_join");
        let mut join_env = env.clone();
        let mut join_params = Vec::with_capacity(phi_vars.len());
        for var in &phi_vars {
            let phi_param = join_env.fresh_internal(&format!("{var}$phi"));
            join_env.override_var(var, phi_param.clone());
            join_params.push(phi_param);
        }
        let mut join_body = self.lower_stmt_list(rest, &mut join_env, tail_cont)?;
        for param in join_params.iter().rev() {
            join_body = CoreExpr::lam(param.clone(), join_body);
        }

        let then_expr =
            self.lower_jump_branch(Some(&if_stmt.consequent), &join_name, &phi_vars, env)?;
        let else_expr =
            self.lower_jump_branch(if_stmt.alternate.as_ref(), &join_name, &phi_vars, env)?;
        *env = join_env;

        Ok(CoreExpr::let_in(
            join_name,
            join_body,
            CoreExpr::If(Box::new(cond), Box::new(then_expr), Box::new(else_expr)),
        ))
    }

    /// Lowers an `if` that mutates outer variables into `let` bindings whose
    /// values are `If(cond, then_value, else_value)`. Returns `None` when a
    /// branch contains control flow (return, loops, switch) or a binding that
    /// cannot be reduced to a plain value expression.
    fn try_lower_if_conditional(
        &self,
        if_stmt: &IfStatement<'a>,
        phi_vars: &[String],
        cond: &CoreExpr,
        rest: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<Option<CoreExpr>, LowerError> {
        if !stmt_can_conditionalize(&if_stmt.consequent) {
            return Ok(None);
        }
        if let Some(alt) = &if_stmt.alternate {
            if !stmt_can_conditionalize(alt) {
                return Ok(None);
            }
        }
        let mut then_env = env.clone();
        let then_body = self.lower_single_stmt(&if_stmt.consequent, &mut then_env, None)?;
        let mut then_bindings = HashMap::new();
        if !collect_let_chain(&then_body, &mut then_bindings) {
            return Ok(None);
        }
        let mut else_env = env.clone();
        let else_body = match &if_stmt.alternate {
            Some(alt) => self.lower_single_stmt(alt, &mut else_env, None)?,
            None => CoreExpr::Lit(Literal::Null),
        };
        let mut else_bindings = HashMap::new();
        if !collect_let_chain(&else_body, &mut else_bindings) {
            return Ok(None);
        }

        let mut values: Vec<(CoreExpr, CoreExpr)> = Vec::with_capacity(phi_vars.len());
        for var in phi_vars {
            let then_name = then_env.lookup_var(var);
            let then_val = match then_bindings.get(&then_name) {
                Some(v) => match expand_bindings(v, &then_bindings, 0) {
                    Some(e) => e,
                    None => return Ok(None),
                },
                None => CoreExpr::Var(then_name),
            };
            let else_name = else_env.lookup_var(var);
            let else_val = match else_bindings.get(&else_name) {
                Some(v) => match expand_bindings(v, &else_bindings, 0) {
                    Some(e) => e,
                    None => return Ok(None),
                },
                None => CoreExpr::Var(else_name),
            };
            if !is_plain_value_expr(&then_val) || !is_plain_value_expr(&else_val) {
                return Ok(None);
            }
            values.push((then_val, else_val));
        }

        let cond_name = env.fresh_internal("$ifcond");
        let cond_var = CoreExpr::Var(cond_name.clone());
        let mut new_names = Vec::with_capacity(phi_vars.len());
        for var in phi_vars {
            let new_name = env.alloc_name(&format!("{var}__if"));
            new_names.push((var.clone(), new_name));
        }
        for (var, new_name) in &new_names {
            env.override_var(var, new_name.clone());
        }
        let next = self.lower_stmt_list(rest, env, tail_cont)?;
        let mut body = next;
        for ((_, new_name), (then_val, else_val)) in
            new_names.iter().rev().zip(values.iter().rev())
        {
            let value = CoreExpr::If(
                Box::new(cond_var.clone()),
                Box::new(then_val.clone()),
                Box::new(else_val.clone()),
            );
            body = CoreExpr::let_in(new_name.clone(), value, body);
        }
        Ok(Some(CoreExpr::let_in(cond_name, cond.clone(), body)))
    }

    fn lower_jump_branch(
        &self,
        stmt: Option<&Statement<'a>>,
        join_name: &str,
        phi_vars: &[String],
        env: &LowerEnv,
    ) -> Result<CoreExpr, LowerError> {
        let mut jump = CoreExpr::Var(join_name.to_string());
        match stmt {
            Some(stmt) => {
                let mut probe_env = env.clone();
                self.lower_single_stmt(stmt, &mut probe_env, None)?;
                for var in phi_vars {
                    jump = CoreExpr::app(jump, CoreExpr::Var(probe_env.lookup_var(var)));
                }
                let mut branch_env = env.clone();
                self.lower_single_stmt(stmt, &mut branch_env, Some(&jump))
            }
            None => {
                for var in phi_vars {
                    jump = CoreExpr::app(jump, CoreExpr::Var(env.lookup_var(var)));
                }
                Ok(jump)
            }
        }
    }

    /// Lowers several statement slices as one fallthrough sequence.
    fn lower_stmt_slices(
        &self,
        slices: &[&[Statement<'a>]],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<CoreExpr, LowerError> {
        let Some((first, rest)) = slices.split_first() else {
            return Ok(tail_cont.cloned().unwrap_or(CoreExpr::Lit(Literal::Null)));
        };
        let _stmt_guard =
            self.enter_stmt_sequence(first.first().map(|s| span_of(s.span())).unwrap_or_default())?;
        let mut probe_env = env.clone();
        self.lower_stmt_list(first, &mut probe_env, None)?;
        let rest_expr = self.lower_stmt_slices(rest, &mut probe_env, tail_cont)?;
        let mut branch_env = env.clone();
        let first_expr = self.lower_stmt_list(first, &mut branch_env, Some(&rest_expr))?;
        *env = probe_env;
        Ok(first_expr)
    }

    /// Lowers `switch` as a join lambda plus a chain of strict-equality tests.
    /// Each label's suffix includes all later labels, so fallthrough follows
    /// source order. `break` calls the join lambda with the current state.
    fn lower_switch_stmt(
        &self,
        switch_stmt: &SwitchStatement<'a>,
        rest: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<CoreExpr, LowerError> {
        let cases = &switch_stmt.cases;
        let parent_envelope = env.return_envelope;
        let disc_name = env.fresh_internal("$switch_disc");
        let disc_expr = self.lower_expr(&switch_stmt.discriminant, env)?;

        let mut mutated = HashSet::new();
        for case in cases {
            if let Some(test) = &case.test {
                collect_assigned_expr(test, &mut mutated);
            }
            for stmt in &case.consequent {
                collect_assigned_inner(stmt, &mut mutated);
            }
        }
        let mut phi_vars: Vec<String> = mutated.into_iter().collect();
        phi_vars.sort();

        let state_name = env.fresh_internal("$switch_state");
        let mut join_env = env.clone();
        let mut join_params: Vec<(String, String)> = Vec::with_capacity(phi_vars.len());
        for var in &phi_vars {
            let param = join_env.fresh_internal(&format!("{var}$switch"));
            join_env.override_var(var, param.clone());
            join_params.push((var.clone(), param));
        }
        let mut join_body = self.lower_stmt_list(rest, &mut join_env, tail_cont)?;
        join_body = self.wrap_identity(join_body, &mut join_env);

        let mut case_base = env.clone();
        case_base.return_envelope = true;
        case_base.break_ctx = Some(BreakContext::Switch {
            vars: phi_vars.clone(),
        });

        let mut suffix_exprs = Vec::with_capacity(cases.len());
        for start in 0..cases.len() {
            let slices: Vec<&[Statement<'a>]> = cases[start..]
                .iter()
                .map(|case| case.consequent.as_slice())
                .collect();
            let mut probe_env = case_base.clone();
            self.lower_stmt_slices(&slices, &mut probe_env, None)?;
            let fallthrough_state =
                switch_envelope(switch_state_expr(&phi_vars, &probe_env), false);
            let mut suffix_env = case_base.clone();
            let expr =
                self.lower_stmt_slices(&slices, &mut suffix_env, Some(&fallthrough_state))?;
            suffix_exprs.push(expr);
            // Each suffix is lowered from a clone; advance the base counters so
            // sibling branches never reuse the same SSA binder name.
            for source in [&probe_env, &suffix_env] {
                for (key, value) in &source.name_counts {
                    let entry = case_base.name_counts.entry(key.clone()).or_insert(0);
                    if *value > *entry {
                        *entry = *value;
                    }
                }
                for (key, value) in &source.internal_counts {
                    let entry = case_base.internal_counts.entry(key.clone()).or_insert(0);
                    if *value > *entry {
                        *entry = *value;
                    }
                }
            }
        }

        let default_idx = cases.iter().position(|case| case.test.is_none());
        let mut selection = match default_idx {
            Some(idx) => suffix_exprs[idx].clone(),
            None => switch_envelope(switch_state_expr(&phi_vars, &case_base), false),
        };
        let mut test_env = env.clone();
        for (idx, case) in cases.iter().enumerate().rev() {
            let Some(test) = &case.test else {
                continue;
            };
            let test_expr = self.lower_expr(test, &mut test_env)?;
            let cond = CoreExpr::BinOp(
                BinOp::StrictEq,
                Box::new(CoreExpr::Var(disc_name.clone())),
                Box::new(test_expr),
            );
            selection = CoreExpr::If(
                Box::new(cond),
                Box::new(suffix_exprs[idx].clone()),
                Box::new(selection),
            );
        }

        *env = join_env;
        let raw_state = CoreExpr::FieldAccess(
            Box::new(CoreExpr::Var(state_name.clone())),
            SWITCH_VAL_KEY.to_string(),
        );
        let mut joined = join_body;
        if !join_params.is_empty() {
            let bindings: Vec<(String, CoreExpr)> = join_params
                .into_iter()
                .map(|(var, param)| {
                    (
                        param,
                        CoreExpr::FieldAccess(Box::new(raw_state.clone()), var),
                    )
                })
                .collect();
            joined = wrap_lets(bindings, joined);
        }
        let ret_flag = CoreExpr::FieldAccess(
            Box::new(CoreExpr::Var(state_name.clone())),
            SWITCH_RET_KEY.to_string(),
        );
        let returned_value = if parent_envelope {
            CoreExpr::Var(state_name.clone())
        } else {
            raw_state
        };
        let selected_result = CoreExpr::If(
            Box::new(ret_flag),
            Box::new(returned_value),
            Box::new(joined),
        );
        let join_expr = CoreExpr::let_in(state_name, selection, selected_result);
        Ok(CoreExpr::let_in(disc_name, disc_expr, join_expr))
    }

    /// Desugars `while (cond) { body } rest` into a tail-recursive
    /// state-passing `Fix` loop.
    fn lower_while(
        &self,
        while_stmt: &WhileStatement<'a>,
        rest: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<CoreExpr, LowerError> {
        self.lower_while_parts(&while_stmt.test, &while_stmt.body, rest, env, tail_cont)
    }

    fn lower_while_parts(
        &self,
        test: &Expression<'a>,
        body: &Statement<'a>,
        rest: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<CoreExpr, LowerError> {
        // Only carry variables that are already bound in the enclosing scope.
        // Assignments to names declared inside the body (for example a nested
        // loop's own counter) are local and must not become loop parameters.
        let mutated_vars: Vec<String> = collect_assigned_vars(body)
            .into_iter()
            .filter(|var| env.name_map.contains_key(var))
            .collect();
        let loop_fn_name = env.fresh_internal("$while_loop");

        let mut loop_env = env.clone();
        let mut param_names = Vec::with_capacity(mutated_vars.len());
        for var in &mutated_vars {
            let param = loop_env.fresh_internal(&format!("{var}$loop"));
            loop_env.override_var(var, param.clone());
            param_names.push(param);
        }

        let cond = self.lower_expr(test, &mut loop_env)?;

        let mut probe_env = loop_env.clone();
        probe_env.break_ctx = Some(BreakContext::UnsupportedLoop);
        self.lower_single_stmt(body, &mut probe_env, None)?;
        let mut next_iter_call = CoreExpr::Var(loop_fn_name.clone());
        if mutated_vars.is_empty() {
            next_iter_call = CoreExpr::app(next_iter_call, CoreExpr::Lit(Literal::Null));
        } else {
            for var in &mutated_vars {
                next_iter_call =
                    CoreExpr::app(next_iter_call, CoreExpr::Var(probe_env.lookup_var(var)));
            }
        }

        let mut body_env = loop_env.clone();
        body_env.break_ctx = Some(BreakContext::UnsupportedLoop);
        let body_expr = self.lower_single_stmt(body, &mut body_env, Some(&next_iter_call))?;

        let mut exit_env = loop_env.clone();
        let exit_expr = self.lower_stmt_list(rest, &mut exit_env, tail_cont)?;
        let exit_expr = self.wrap_identity(exit_expr, &mut exit_env);

        let mut loop_lambda =
            CoreExpr::If(Box::new(cond), Box::new(body_expr), Box::new(exit_expr));
        for param in param_names.iter().rev() {
            loop_lambda = CoreExpr::lam(param.clone(), loop_lambda);
        }
        if param_names.is_empty() {
            loop_lambda = CoreExpr::lam("_unit", loop_lambda);
        }

        let fixed_loop = CoreExpr::Fix(Box::new(CoreExpr::lam(loop_fn_name.clone(), loop_lambda)));
        let mut init_call = CoreExpr::Var(loop_fn_name.clone());
        if mutated_vars.is_empty() {
            init_call = CoreExpr::app(init_call, CoreExpr::Lit(Literal::Null));
        } else {
            for var in &mutated_vars {
                init_call = CoreExpr::app(init_call, CoreExpr::Var(env.lookup_var(var)));
            }
        }

        *env = exit_env;
        Ok(CoreExpr::let_in(loop_fn_name, fixed_loop, init_call))
    }

    /// Desugars `do { body } while (cond) rest` as `body; while (cond) body`:
    /// the first body runs once, then the standard `while` loop tests the
    /// condition with the updated loop state. The lowered `while` shape starts
    /// with a branch, avoiding a top-level let inside the recursive lambda.
    fn lower_do_while(
        &self,
        do_stmt: &DoWhileStatement<'a>,
        rest: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<CoreExpr, LowerError> {
        let mut first_env = env.clone();
        first_env.break_ctx = Some(BreakContext::UnsupportedLoop);
        self.lower_single_stmt(&do_stmt.body, &mut first_env, None)?;
        let mut while_env = first_env.clone();
        while_env.break_ctx = env.break_ctx.clone();
        let while_expr = self.lower_while_parts(
            &do_stmt.test,
            &do_stmt.body,
            rest,
            &mut while_env,
            tail_cont,
        )?;
        let mut body_env = env.clone();
        body_env.break_ctx = Some(BreakContext::UnsupportedLoop);
        let body_expr = self.lower_single_stmt(&do_stmt.body, &mut body_env, Some(&while_expr))?;
        *env = while_env;
        Ok(body_expr)
    }

    /// Desugars `for (init; test; update) body rest` into init bindings plus a
    /// state-passing `Fix` loop whose body runs `body` then `update`.
    fn lower_for(
        &self,
        for_stmt: &ForStatement<'a>,
        rest: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<CoreExpr, LowerError> {
        let mut init_env = env.clone();
        let mut init_bindings = Vec::new();
        if let Some(init) = &for_stmt.init {
            match init {
                ForStatementInit::VariableDeclaration(decl) => {
                    self.bind_var_decls_into(
                        &decl.declarations,
                        &mut init_env,
                        &mut init_bindings,
                    )?;
                }
                ForStatementInit::AssignmentExpression(assign) => {
                    self.lower_assignment_into(assign, &mut init_env, &mut init_bindings)?;
                }
                ForStatementInit::UpdateExpression(update) => {
                    self.lower_update_expr_into(update, &mut init_env, &mut init_bindings)?;
                }
                ForStatementInit::SequenceExpression(seq) => {
                    for item in &seq.expressions {
                        match item {
                            Expression::AssignmentExpression(assign) => {
                                self.lower_assignment_into(
                                    assign,
                                    &mut init_env,
                                    &mut init_bindings,
                                )?;
                            }
                            Expression::UpdateExpression(update) => {
                                self.lower_update_expr_into(
                                    update,
                                    &mut init_env,
                                    &mut init_bindings,
                                )?;
                            }
                            other => {
                                return Err(LowerError::unsupported(
                                    span_of(other.span()),
                                    "for-loop init expression must be an assignment or update",
                                ));
                            }
                        }
                    }
                }
                other => {
                    return Err(LowerError::unsupported(
                        span_of(GetSpan::span(other)),
                        "for-loop init expression must be a declaration or assignment",
                    ));
                }
            }
        }

        let mut mutated = HashSet::new();
        collect_assigned_inner(&for_stmt.body, &mut mutated);
        if let Some(update) = &for_stmt.update {
            collect_assigned_expr(update, &mut mutated);
        }
        if let Some(test) = &for_stmt.test {
            collect_assigned_expr(test, &mut mutated);
        }
        let mut mutated_vars: Vec<String> = mutated
            .into_iter()
            .filter(|var| init_env.name_map.contains_key(var))
            .collect();
        mutated_vars.sort();

        let loop_fn_name = env.fresh_internal("$for_loop");

        let mut loop_env = init_env.clone();
        let mut param_names = Vec::with_capacity(mutated_vars.len());
        for var in &mutated_vars {
            let param = loop_env.fresh_internal(&format!("{var}$loop"));
            loop_env.override_var(var, param.clone());
            param_names.push(param);
        }

        let cond = match &for_stmt.test {
            Some(test) => self.lower_expr(test, &mut loop_env)?,
            None => CoreExpr::Lit(Literal::Bool(true)),
        };

        let mut probe_env = loop_env.clone();
        probe_env.break_ctx = Some(BreakContext::UnsupportedLoop);
        self.lower_single_stmt(&for_stmt.body, &mut probe_env, None)?;
        let mut update_bindings = Vec::new();
        if let Some(update) = &for_stmt.update {
            self.lower_for_update(update, &mut probe_env, &mut update_bindings)?;
        }
        let mut next_iter_call = CoreExpr::Var(loop_fn_name.clone());
        if mutated_vars.is_empty() {
            next_iter_call = CoreExpr::app(next_iter_call, CoreExpr::Lit(Literal::Null));
        } else {
            for var in &mutated_vars {
                next_iter_call =
                    CoreExpr::app(next_iter_call, CoreExpr::Var(probe_env.lookup_var(var)));
            }
        }
        let update_tail = wrap_lets(update_bindings, next_iter_call);

        let mut body_env = loop_env.clone();
        body_env.break_ctx = Some(BreakContext::UnsupportedLoop);
        let body_expr =
            self.lower_single_stmt(&for_stmt.body, &mut body_env, Some(&update_tail))?;

        let mut exit_env = loop_env.clone();
        let exit_expr = self.lower_stmt_list(rest, &mut exit_env, tail_cont)?;
        let exit_expr = self.wrap_identity(exit_expr, &mut exit_env);

        let mut loop_lambda =
            CoreExpr::If(Box::new(cond), Box::new(body_expr), Box::new(exit_expr));
        for param in param_names.iter().rev() {
            loop_lambda = CoreExpr::lam(param.clone(), loop_lambda);
        }
        if param_names.is_empty() {
            loop_lambda = CoreExpr::lam("_unit", loop_lambda);
        }
        let fixed_loop = CoreExpr::Fix(Box::new(CoreExpr::lam(loop_fn_name.clone(), loop_lambda)));
        let mut init_call = CoreExpr::Var(loop_fn_name.clone());
        if mutated_vars.is_empty() {
            init_call = CoreExpr::app(init_call, CoreExpr::Lit(Literal::Null));
        } else {
            for var in &mutated_vars {
                init_call = CoreExpr::app(init_call, CoreExpr::Var(init_env.lookup_var(var)));
            }
        }
        *env = exit_env;
        let loop_expr = CoreExpr::let_in(loop_fn_name, fixed_loop, init_call);
        Ok(wrap_lets(init_bindings, loop_expr))
    }

    /// Desugars `for (const x of iterable) body rest` into an index loop over
    /// the iterable's statically known length and computed indexing.
    fn lower_for_of(
        &self,
        for_stmt: &ForOfStatement<'a>,
        rest: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<CoreExpr, LowerError> {
        if for_stmt.r#await {
            return Err(LowerError::unsupported(
                span_of(for_stmt.span),
                "for await loops are not supported",
            ));
        }
        let ForStatementLeft::VariableDeclaration(decl) = &for_stmt.left else {
            return Err(LowerError::unsupported(
                span_of(for_stmt.left.span()),
                "for...of without a declaration is not supported",
            ));
        };
        if decl.declarations.len() != 1 {
            return Err(LowerError::unsupported(
                span_of(decl.span),
                "for...of must declare exactly one binding",
            ));
        }
        let item_decl = &decl.declarations[0];
        if item_decl.init.is_some() {
            return Err(LowerError::unsupported(
                span_of(item_decl.span),
                "for...of initializer is not supported",
            ));
        }

        let iter_expr = self.lower_expr(&for_stmt.right, env)?;
        let len = match &iter_expr {
            CoreExpr::List(items) => items.len(),
            CoreExpr::Lit(Literal::String(text)) => text.encode_utf16().count(),
            CoreExpr::Var(name) => match env.known_lengths.get(name) {
                Some(len) => *len,
                None => {
                    return Err(LowerError::unsupported(
                        span_of(for_stmt.right.span()),
                        "for...of requires an iterable with a statically known length",
                    ));
                }
            },
            _ => {
                return Err(LowerError::unsupported(
                    span_of(for_stmt.right.span()),
                    "for...of requires an iterable with a statically known length",
                ));
            }
        };

        let iter_name = env.fresh_internal("$forof_iter");
        let idx_param = env.fresh_internal("$forof_idx");
        let next_idx_name = env.fresh_internal("$forof_nextidx");
        let loop_fn_name = env.fresh_internal("$forof_loop");

        let mut mutated = HashSet::new();
        collect_assigned_inner(&for_stmt.body, &mut mutated);
        let mut mutated_vars: Vec<String> = mutated
            .into_iter()
            .filter(|var| env.name_map.contains_key(var))
            .collect();
        mutated_vars.sort();

        let mut loop_env = env.clone();
        let mut param_names = Vec::with_capacity(mutated_vars.len() + 1);
        for var in &mutated_vars {
            let param = loop_env.fresh_internal(&format!("{var}$loop"));
            loop_env.override_var(var, param.clone());
            param_names.push(param);
        }
        param_names.push(idx_param.clone());

        let mut item_env = loop_env.clone();
        let mut item_bindings = Vec::new();
        let item_value = CoreExpr::Index(
            Box::new(CoreExpr::Var(iter_name.clone())),
            Box::new(CoreExpr::Var(idx_param.clone())),
        );
        self.bind_pattern_into(&item_decl.id, item_value, &mut item_env, &mut item_bindings)?;

        let cond = CoreExpr::BinOp(
            BinOp::Lt,
            Box::new(CoreExpr::Var(idx_param.clone())),
            Box::new(CoreExpr::Lit(Literal::Number(len as f64))),
        );

        let mut probe_env = item_env.clone();
        probe_env.break_ctx = Some(BreakContext::UnsupportedLoop);
        self.lower_single_stmt(&for_stmt.body, &mut probe_env, None)?;
        let next_idx = CoreExpr::BinOp(
            BinOp::Add,
            Box::new(CoreExpr::Var(idx_param.clone())),
            Box::new(CoreExpr::Lit(Literal::Number(1.0))),
        );
        let mut next_iter_call = CoreExpr::Var(loop_fn_name.clone());
        for var in &mutated_vars {
            next_iter_call =
                CoreExpr::app(next_iter_call, CoreExpr::Var(probe_env.lookup_var(var)));
        }
        next_iter_call = CoreExpr::app(next_iter_call, CoreExpr::Var(next_idx_name.clone()));
        let update_tail = CoreExpr::let_in(next_idx_name, next_idx, next_iter_call);

        let mut body_env = item_env.clone();
        body_env.break_ctx = Some(BreakContext::UnsupportedLoop);
        let body_expr =
            self.lower_single_stmt(&for_stmt.body, &mut body_env, Some(&update_tail))?;
        let body_expr = wrap_lets(item_bindings, body_expr);

        let mut exit_env = loop_env.clone();
        let exit_expr = self.lower_stmt_list(rest, &mut exit_env, tail_cont)?;
        let exit_expr = self.wrap_identity(exit_expr, &mut exit_env);

        let mut loop_lambda =
            CoreExpr::If(Box::new(cond), Box::new(body_expr), Box::new(exit_expr));
        for param in param_names.iter().rev() {
            loop_lambda = CoreExpr::lam(param.clone(), loop_lambda);
        }
        let fixed_loop = CoreExpr::Fix(Box::new(CoreExpr::lam(loop_fn_name.clone(), loop_lambda)));
        let mut init_call = CoreExpr::Var(loop_fn_name.clone());
        for var in &mutated_vars {
            init_call = CoreExpr::app(init_call, CoreExpr::Var(env.lookup_var(var)));
        }
        init_call = CoreExpr::app(init_call, CoreExpr::Lit(Literal::Number(0.0)));
        let loop_expr = CoreExpr::let_in(loop_fn_name, fixed_loop, init_call);
        *env = exit_env;
        Ok(CoreExpr::let_in(iter_name, iter_expr, loop_expr))
    }

    fn lower_for_update(
        &self,
        update: &Expression<'a>,
        env: &mut LowerEnv,
        out: &mut Vec<(String, CoreExpr)>,
    ) -> Result<(), LowerError> {
        match update {
            Expression::AssignmentExpression(assign) => {
                self.lower_assignment_into(assign, env, out)?;
            }
            Expression::UpdateExpression(update_expr) => {
                self.lower_update_expr_into(update_expr, env, out)?;
            }
            Expression::SequenceExpression(seq) => {
                for item in &seq.expressions {
                    match item {
                        Expression::AssignmentExpression(assign) => {
                            self.lower_assignment_into(assign, env, out)?;
                        }
                        Expression::UpdateExpression(update_expr) => {
                            self.lower_update_expr_into(update_expr, env, out)?;
                        }
                        other => {
                            return Err(LowerError::unsupported(
                                span_of(other.span()),
                                "for-loop update must be an assignment or update",
                            ));
                        }
                    }
                }
            }
            other => {
                return Err(LowerError::unsupported(
                    span_of(other.span()),
                    "for-loop update must be an assignment or update",
                ));
            }
        }
        Ok(())
    }

    fn lower_arrow(
        &self,
        arrow: &ArrowFunctionExpression<'a>,
        parent_env: &LowerEnv,
    ) -> Result<CoreExpr, LowerError> {
        if arrow.r#async {
            return Err(LowerError::unsupported(
                span_of(arrow.span),
                "async arrow functions are not supported",
            ));
        }
        if arrow.params.rest.is_some() {
            return Err(LowerError::unsupported(
                span_of(arrow.params.span),
                "rest parameters are not supported",
            ));
        }
        let mut fn_env = parent_env.clone();
        fn_env.break_ctx = None;
        fn_env.return_envelope = false;
        fn_env.enter_function_boundary();
        let (param_names, param_bindings) = self.bind_params(&arrow.params, &mut fn_env)?;
        let body = if arrow.expression {
            self.lower_stmt_scope(&arrow.body.statements, &mut fn_env, None)?
        } else {
            let fallthrough = CoreExpr::Lit(Literal::Null);
            self.lower_stmt_scope(&arrow.body.statements, &mut fn_env, Some(&fallthrough))?
        };
        let mut body_expr = wrap_lets(param_bindings, body);
        for p in param_names.into_iter().rev() {
            body_expr = CoreExpr::lam(p, body_expr);
        }
        if arrow.params.items.is_empty() {
            body_expr = CoreExpr::lam("_unit", body_expr);
        }
        Ok(body_expr)
    }

    fn lower_function_expr(
        &self,
        func: &Function<'a>,
        env: &mut LowerEnv,
    ) -> Result<CoreExpr, LowerError> {
        if func.r#async {
            return Err(LowerError::unsupported(
                span_of(func.span),
                "async functions are not supported",
            ));
        }
        if func.generator {
            return Err(LowerError::unsupported(
                span_of(func.span),
                "generator functions are not supported",
            ));
        }
        let mut fn_env = env.clone();
        let bound = if let Some(ident) = &func.id {
            let ssa_name = fn_env.bind_fresh(ident.symbol_id.get(), ident.name.as_str());
            fn_env.set_fn_arity(
                ident.symbol_id.get(),
                ident.name.as_str(),
                func.params.items.len(),
            );
            Some(ssa_name)
        } else {
            None
        };
        let fn_expr = self.lower_function_body(&func.params, func.body.as_deref(), &fn_env)?;
        Ok(match bound {
            Some(name) => CoreExpr::Fix(Box::new(CoreExpr::lam(name, fn_expr))),
            None => fn_expr,
        })
    }

    fn lower_expr(
        &self,
        expr: &Expression<'a>,
        env: &mut LowerEnv,
    ) -> Result<CoreExpr, LowerError> {
        let _depth_guard = self.enter_expr(span_of(expr.span()))?;
        match expr {
            Expression::NullLiteral(_) => Ok(CoreExpr::Lit(Literal::Null)),
            Expression::BooleanLiteral(b) => Ok(CoreExpr::Lit(Literal::Bool(b.value))),
            Expression::NumericLiteral(n) => Ok(CoreExpr::Lit(Literal::Number(n.value))),
            Expression::StringLiteral(s) => Ok(CoreExpr::Lit(Literal::String(s.value.to_string()))),
            Expression::TemplateLiteral(tpl) => self.lower_template(tpl, env),
            Expression::Identifier(ident) => match ident.name.as_str() {
                "undefined" if self.reference_symbol(ident).is_none() => {
                    Ok(CoreExpr::Lit(Literal::Null))
                }
                "NaN" if self.reference_symbol(ident).is_none() => {
                    Ok(CoreExpr::Lit(Literal::Number(f64::NAN)))
                }
                "Infinity" if self.reference_symbol(ident).is_none() => {
                    Ok(CoreExpr::Lit(Literal::Number(f64::INFINITY)))
                }
                _ => {
                    let sym = self.reference_symbol(ident);
                    if sym.is_none() && !env.name_map.contains_key(ident.name.as_str()) {
                        return Err(LowerError::unsupported(
                            span_of(ident.span),
                            format!("unbound identifier `{}`", ident.name),
                        ));
                    }
                    Ok(CoreExpr::Var(env.lookup(sym, ident.name.as_str())))
                }
            },
            Expression::ParenthesizedExpression(p) => self.lower_expr(&p.expression, env),
            Expression::ArrowFunctionExpression(arrow) => self.lower_arrow(arrow, env),
            Expression::FunctionExpression(func) => self.lower_function_expr(func, env),
            Expression::CallExpression(call) => {
                if let Some(builtin) = self.try_lower_builtin_call(call, env)? {
                    return Ok(builtin);
                }
                if let Expression::StaticMemberExpression(member) = &call.callee {
                    if member.property.name == "push" {
                        return Err(LowerError::unsupported(
                            span_of(call.span),
                            "array push is only supported as a statement on a variable",
                        ));
                    }
                }
                // Intercept declared effect calls like dnx.effect("fetch", url).
                if let Expression::StaticMemberExpression(member) = &call.callee {
                    if let Expression::Identifier(obj) = &member.object {
                        if obj.name == "dnx" && member.property.name == "effect" {
                            let mut args = Vec::new();
                            let mut label = None;
                            for (idx, arg) in call.arguments.iter().enumerate() {
                                let e = arg.as_expression().ok_or_else(|| {
                                    LowerError::unsupported(
                                        span_of(arg.span()),
                                        "spread arguments are not supported",
                                    )
                                })?;
                                if idx == 0 {
                                    if let Expression::StringLiteral(s) = e {
                                        label = Some(s.value.to_string());
                                        continue;
                                    }
                                }
                                args.push(self.lower_expr(e, env)?);
                            }
                            let label = label.ok_or_else(|| {
                                LowerError::unsupported(
                                    span_of(call.span),
                                    "dnx.effect requires a string literal label as its first argument",
                                )
                            })?;
                            return Ok(CoreExpr::Effect(label, args));
                        }
                    }
                }
                let callee_arity = match &call.callee {
                    Expression::Identifier(ident) => {
                        env.lookup_fn_arity(self.reference_symbol(ident), ident.name.as_str())
                    }
                    _ => None,
                };
                let mut arg_exprs = Vec::with_capacity(call.arguments.len());
                for arg in &call.arguments {
                    let e = arg.as_expression().ok_or_else(|| {
                        LowerError::unsupported(
                            span_of(arg.span()),
                            "spread arguments are not supported",
                        )
                    })?;
                    arg_exprs.push(self.lower_expr(e, env)?);
                }
                if let Some(arity) = callee_arity {
                    // A zero-parameter function lowers to one dummy unit lambda.
                    let target = arity.max(1);
                    while arg_exprs.len() < target {
                        arg_exprs.push(CoreExpr::Lit(Literal::Null));
                    }
                    arg_exprs.truncate(target);
                } else if arg_exprs.is_empty() {
                    arg_exprs.push(CoreExpr::Lit(Literal::Null));
                }
                let mut acc = self.lower_expr(&call.callee, env)?;
                for arg in arg_exprs {
                    acc = CoreExpr::app(acc, arg);
                }
                Ok(acc)
            }
            Expression::ConditionalExpression(cond) => Ok(CoreExpr::If(
                Box::new(self.lower_expr(&cond.test, env)?),
                Box::new(self.lower_expr(&cond.consequent, env)?),
                Box::new(self.lower_expr(&cond.alternate, env)?),
            )),
            Expression::BinaryExpression(bin) => {
                let op = match bin.operator {
                    BinaryOperator::Addition => BinOp::Add,
                    BinaryOperator::Subtraction => BinOp::Sub,
                    BinaryOperator::Multiplication => BinOp::Mul,
                    BinaryOperator::Division => BinOp::Div,
                    BinaryOperator::Remainder => BinOp::Mod,
                    BinaryOperator::Exponential => BinOp::Exp,
                    BinaryOperator::StrictEquality => BinOp::StrictEq,
                    BinaryOperator::StrictInequality => BinOp::StrictNeq,
                    BinaryOperator::Equality => BinOp::LooseEq,
                    BinaryOperator::Inequality => BinOp::LooseNeq,
                    BinaryOperator::LessThan => BinOp::Lt,
                    BinaryOperator::LessEqualThan => BinOp::Lte,
                    BinaryOperator::GreaterThan => BinOp::Gt,
                    BinaryOperator::GreaterEqualThan => BinOp::Gte,
                    BinaryOperator::ShiftLeft => BinOp::Shl,
                    BinaryOperator::ShiftRight => BinOp::Shr,
                    BinaryOperator::ShiftRightZeroFill => BinOp::UShr,
                    BinaryOperator::BitwiseOR => BinOp::BitOr,
                    BinaryOperator::BitwiseXOR => BinOp::BitXor,
                    BinaryOperator::BitwiseAnd => BinOp::BitAnd,
                    BinaryOperator::In => BinOp::In,
                    other => {
                        return Err(LowerError::unsupported(
                            span_of(bin.span),
                            format!("binary operator {other:?} is not supported"),
                        ));
                    }
                };
                Ok(CoreExpr::BinOp(
                    op,
                    Box::new(self.lower_expr(&bin.left, env)?),
                    Box::new(self.lower_expr(&bin.right, env)?),
                ))
            }
            Expression::LogicalExpression(log) => {
                let left = self.lower_expr(&log.left, env)?;
                let rhs = self.lower_expr(&log.right, env)?;
                let tmp = env.fresh_internal("$logic");
                match log.operator {
                    LogicalOperator::And => Ok(CoreExpr::let_in(
                        tmp.clone(),
                        left,
                        CoreExpr::If(
                            Box::new(CoreExpr::Var(tmp.clone())),
                            Box::new(rhs),
                            Box::new(CoreExpr::Var(tmp)),
                        ),
                    )),
                    LogicalOperator::Or => Ok(CoreExpr::let_in(
                        tmp.clone(),
                        left,
                        CoreExpr::If(
                            Box::new(CoreExpr::Var(tmp.clone())),
                            Box::new(CoreExpr::Var(tmp)),
                            Box::new(rhs),
                        ),
                    )),
                    LogicalOperator::Coalesce => Ok(CoreExpr::let_in(
                        tmp.clone(),
                        left,
                        CoreExpr::If(
                            Box::new(CoreExpr::BinOp(
                                BinOp::StrictNeq,
                                Box::new(CoreExpr::Var(tmp.clone())),
                                Box::new(CoreExpr::Lit(Literal::Null)),
                            )),
                            Box::new(CoreExpr::Var(tmp)),
                            Box::new(rhs),
                        ),
                    )),
                }
            }
            Expression::UnaryExpression(un) => match un.operator {
                UnaryOperator::UnaryNegation => Ok(CoreExpr::UnaryOp(
                    UnaryOp::Neg,
                    Box::new(self.lower_expr(&un.argument, env)?),
                )),
                UnaryOperator::UnaryPlus => Ok(CoreExpr::UnaryOp(
                    UnaryOp::Pos,
                    Box::new(self.lower_expr(&un.argument, env)?),
                )),
                UnaryOperator::LogicalNot => Ok(CoreExpr::UnaryOp(
                    UnaryOp::Not,
                    Box::new(self.lower_expr(&un.argument, env)?),
                )),
                UnaryOperator::BitwiseNot => Ok(CoreExpr::UnaryOp(
                    UnaryOp::BitNot,
                    Box::new(self.lower_expr(&un.argument, env)?),
                )),
                UnaryOperator::Typeof => {
                    let mut arg = &un.argument;
                    while let Expression::ParenthesizedExpression(p) = arg {
                        arg = &p.expression;
                    }
                    if let Expression::Identifier(ident) = arg {
                        if self.is_global_unbound(ident, env) {
                            let typeof_name = match ident.name.as_str() {
                                "undefined" => Some("undefined"),
                                "NaN" | "Infinity" => Some("number"),
                                "Math" | "JSON" => Some("object"),
                                "String" | "Number" | "Boolean" | "Array" | "Object"
                                | "parseInt" | "parseFloat" | "isNaN" | "isFinite"
                                | "encodeURI" | "encodeURIComponent" | "decodeURI"
                                | "decodeURIComponent" => Some("function"),
                                _ => None,
                            };
                            if let Some(name) = typeof_name {
                                return Ok(CoreExpr::Lit(Literal::String(name.to_string())));
                            }
                            return Ok(CoreExpr::Lit(Literal::String("undefined".to_string())));
                        }
                    }
                    Ok(CoreExpr::UnaryOp(
                        UnaryOp::Typeof,
                        Box::new(self.lower_expr(&un.argument, env)?),
                    ))
                }
                UnaryOperator::Void => {
                    let arg = self.lower_expr(&un.argument, env)?;
                    let tmp = env.fresh_internal("$void");
                    Ok(CoreExpr::let_in(tmp, arg, CoreExpr::Lit(Literal::Null)))
                }
                other => Err(LowerError::unsupported(
                    span_of(un.span),
                    format!("unary operator {other:?} is not supported"),
                )),
            },
            Expression::UpdateExpression(update) => Err(LowerError::unsupported(
                span_of(update.span),
                "update expressions are only supported as statements",
            )),
            Expression::AssignmentExpression(assign) => Err(LowerError::unsupported(
                span_of(assign.span),
                "assignment expressions are only supported as statements",
            )),
            Expression::ObjectExpression(obj) => {
                let needs_build = obj.properties.iter().any(|prop| match prop {
                    ObjectPropertyKind::ObjectProperty(p) => p.computed,
                    ObjectPropertyKind::SpreadProperty(_) => true,
                });
                if !needs_build {
                    let mut fields = BTreeMap::new();
                    for prop in &obj.properties {
                        let ObjectPropertyKind::ObjectProperty(p) = prop else {
                            unreachable!()
                        };
                        if matches!(p.kind, PropertyKind::Get | PropertyKind::Set) {
                            return Err(LowerError::unsupported(
                                span_of(p.span),
                                "object getters/setters are not supported",
                            ));
                        }
                        if p.method {
                            return Err(LowerError::unsupported(
                                span_of(p.span),
                                "object methods are not supported",
                            ));
                        }
                        let key = match &p.key {
                            PropertyKey::StaticIdentifier(id) => id.name.to_string(),
                            PropertyKey::StringLiteral(s) => s.value.to_string(),
                            PropertyKey::NumericLiteral(n) => n.value.to_string(),
                            other => {
                                return Err(LowerError::unsupported(
                                    span_of(GetSpan::span(&p.key)),
                                    format!("object key is not supported: {other:?}"),
                                ));
                            }
                        };
                        fields.insert(key, self.lower_expr(&p.value, env)?);
                    }
                    return Ok(CoreExpr::Record(fields));
                }
                let mut entries = Vec::with_capacity(obj.properties.len());
                for prop in &obj.properties {
                    match prop {
                        ObjectPropertyKind::SpreadProperty(sp) => {
                            let v = self.lower_expr(&sp.argument, env)?;
                            let mut fields = BTreeMap::new();
                            fields.insert(
                                crate::runtime::SPREAD_KEY.to_string(),
                                CoreExpr::Lit(Literal::Bool(true)),
                            );
                            fields.insert("value".to_string(), v);
                            entries.push(CoreExpr::Record(fields));
                        }
                        ObjectPropertyKind::ObjectProperty(p) => {
                            if matches!(p.kind, PropertyKind::Get | PropertyKind::Set) {
                                return Err(LowerError::unsupported(
                                    span_of(p.span),
                                    "object getters/setters are not supported",
                                ));
                            }
                            if p.method {
                                return Err(LowerError::unsupported(
                                    span_of(p.span),
                                    "object methods are not supported",
                                ));
                            }
                            let key_val = if p.computed {
                                match p.key.as_expression() {
                                    Some(e) => self.lower_expr(e, env)?,
                                    None => {
                                        return Err(LowerError::unsupported(
                                            span_of(GetSpan::span(&p.key)),
                                            "computed object key is not supported",
                                        ));
                                    }
                                }
                            } else {
                                let key = match &p.key {
                                    PropertyKey::StaticIdentifier(id) => id.name.to_string(),
                                    PropertyKey::StringLiteral(s) => s.value.to_string(),
                                    PropertyKey::NumericLiteral(n) => n.value.to_string(),
                                    other => {
                                        return Err(LowerError::unsupported(
                                            span_of(GetSpan::span(&p.key)),
                                            format!("object key is not supported: {other:?}"),
                                        ));
                                    }
                                };
                                CoreExpr::Lit(Literal::String(key))
                            };
                            let value = self.lower_expr(&p.value, env)?;
                            let mut fields = BTreeMap::new();
                            fields.insert("key".to_string(), key_val);
                            fields.insert("value".to_string(), value);
                            entries.push(CoreExpr::Record(fields));
                        }
                    }
                }
                Ok(self.prim_call("object_build", vec![CoreExpr::List(entries)]))
            }
            Expression::StaticMemberExpression(member) => {
                if let Expression::Identifier(ident) = &member.object {
                    if self.is_global_unbound(ident, env) {
                        match ident.name.as_str() {
                            "Math" => {
                                let v = match member.property.name.as_str() {
                                    "PI" => std::f64::consts::PI,
                                    "E" => std::f64::consts::E,
                                    "LN2" => std::f64::consts::LN_2,
                                    "LN10" => std::f64::consts::LN_10,
                                    "LOG2E" => std::f64::consts::LOG2_E,
                                    "LOG10E" => std::f64::consts::LOG10_E,
                                    "SQRT2" => std::f64::consts::SQRT_2,
                                    "SQRT1_2" => std::f64::consts::FRAC_1_SQRT_2,
                                    other => {
                                        return Err(LowerError::unsupported(
                                            span_of(member.span),
                                            format!("Math.{other} is not a supported property"),
                                        ));
                                    }
                                };
                                return Ok(CoreExpr::Lit(Literal::Number(v)));
                            }
                            "Number" => {
                                let v = match member.property.name.as_str() {
                                    "MAX_SAFE_INTEGER" => 9007199254740991.0,
                                    "MIN_SAFE_INTEGER" => -9007199254740991.0,
                                    "EPSILON" => f64::EPSILON,
                                    "MAX_VALUE" => f64::MAX,
                                    "MIN_VALUE" => 5e-324,
                                    "NaN" => f64::NAN,
                                    "POSITIVE_INFINITY" => f64::INFINITY,
                                    "NEGATIVE_INFINITY" => f64::NEG_INFINITY,
                                    other => {
                                        return Err(LowerError::unsupported(
                                            span_of(member.span),
                                            format!("Number.{other} is not a supported property"),
                                        ));
                                    }
                                };
                                return Ok(CoreExpr::Lit(Literal::Number(v)));
                            }
                            _ => {}
                        }
                    }
                }
                if member.property.name == "length" {
                    if let Expression::Identifier(ident) = &member.object {
                        if let Some(ident_sym) = self.reference_symbol(ident) {
                            let ssa = env.lookup(Some(ident_sym), ident.name.as_str());
                            if let Some(len) = env.known_lengths.get(&ssa) {
                                return Ok(CoreExpr::Lit(Literal::Number(*len as f64)));
                            }
                        }
                    }
                }
                let object = self.lower_expr(&member.object, env)?;
                if member.property.name == "length" {
                    if let Some(len) = static_collection_len(&object) {
                        return Ok(CoreExpr::Lit(Literal::Number(len as f64)));
                    }
                    return Ok(CoreExpr::UnaryOp(UnaryOp::Length, Box::new(object)));
                }
                Ok(CoreExpr::FieldAccess(
                    Box::new(object),
                    member.property.name.to_string(),
                ))
            }
            Expression::ComputedMemberExpression(member) => {
                let object = self.lower_expr(&member.object, env)?;
                match &member.expression {
                    Expression::NumericLiteral(n) => Ok(CoreExpr::Index(
                        Box::new(object),
                        Box::new(CoreExpr::Lit(Literal::Number(n.value))),
                    )),
                    Expression::StringLiteral(s) => Ok(CoreExpr::Index(
                        Box::new(object),
                        Box::new(CoreExpr::Lit(Literal::String(s.value.to_string()))),
                    )),
                    other => Ok(CoreExpr::Index(
                        Box::new(object),
                        Box::new(self.lower_expr(other, env)?),
                    )),
                }
            }
            Expression::ChainExpression(chain) => self.lower_chain_element(&chain.expression, env),
            Expression::ArrayExpression(arr) => {
                let has_spread = arr
                    .elements
                    .iter()
                    .any(|el| matches!(el, ArrayExpressionElement::SpreadElement(_)));
                if !has_spread {
                    let mut items = Vec::with_capacity(arr.elements.len());
                    for el in &arr.elements {
                        if matches!(el, ArrayExpressionElement::Elision(_)) {
                            items.push(CoreExpr::Lit(Literal::Null));
                            continue;
                        }
                        let e = el.as_expression().ok_or_else(|| {
                            LowerError::unsupported(
                                span_of(el.span()),
                                "array element is not supported",
                            )
                        })?;
                        items.push(self.lower_expr(e, env)?);
                    }
                    return Ok(CoreExpr::List(items));
                }
                let mut parts = Vec::with_capacity(arr.elements.len());
                for el in &arr.elements {
                    match el {
                        ArrayExpressionElement::SpreadElement(sp) => {
                            let v = self.lower_expr(&sp.argument, env)?;
                            let mut fields = BTreeMap::new();
                            fields.insert(
                                crate::runtime::SPREAD_KEY.to_string(),
                                CoreExpr::Lit(Literal::Bool(true)),
                            );
                            fields.insert("value".to_string(), v);
                            parts.push(CoreExpr::Record(fields));
                        }
                        ArrayExpressionElement::Elision(_) => {
                            parts.push(CoreExpr::Lit(Literal::Null))
                        }
                        _ => {
                            let e = el.as_expression().ok_or_else(|| {
                                LowerError::unsupported(
                                    span_of(el.span()),
                                    "array element is not supported",
                                )
                            })?;
                            parts.push(self.lower_expr(e, env)?);
                        }
                    }
                }
                Ok(self.prim_call("array_build", vec![CoreExpr::List(parts)]))
            }
            Expression::SequenceExpression(seq) => {
                let mut bindings = Vec::new();
                let mut last_name = None;
                for item in &seq.expressions {
                    let val = self.lower_expr(item, env)?;
                    let tmp = env.fresh_internal("$seq");
                    bindings.push((tmp.clone(), val));
                    last_name = Some(tmp);
                }
                match last_name {
                    Some(name) => Ok(wrap_lets(bindings, CoreExpr::Var(name))),
                    None => Ok(CoreExpr::Lit(Literal::Null)),
                }
            }
            other => Err(LowerError::unsupported(
                span_of(other.span()),
                format!(
                    "expression form `{}` is not supported",
                    expression_kind(other)
                ),
            )),
        }
    }

    fn lower_chain_element(
        &self,
        elem: &ChainElement<'a>,
        env: &mut LowerEnv,
    ) -> Result<CoreExpr, LowerError> {
        let mut steps = Vec::new();
        let base = self.flatten_chain_element(elem, env, &mut steps)?;
        self.build_chain_steps(&steps, base, env)
    }

    fn flatten_chain_element(
        &self,
        elem: &ChainElement<'a>,
        env: &mut LowerEnv,
        steps: &mut Vec<ChainStep>,
    ) -> Result<CoreExpr, LowerError> {
        match elem {
            ChainElement::StaticMemberExpression(m) => self.flatten_chain_static(m, env, steps),
            ChainElement::ComputedMemberExpression(m) => self.flatten_chain_computed(m, env, steps),
            ChainElement::CallExpression(c) => self.flatten_chain_call(c, env, steps),
            ChainElement::TSNonNullExpression(n) => {
                self.flatten_chain_expr(&n.expression, env, steps)
            }
            ChainElement::PrivateFieldExpression(m) => Err(LowerError::unsupported(
                span_of(m.span),
                "private fields are not supported",
            )),
        }
    }

    fn flatten_chain_expr(
        &self,
        expr: &Expression<'a>,
        env: &mut LowerEnv,
        steps: &mut Vec<ChainStep>,
    ) -> Result<CoreExpr, LowerError> {
        match expr {
            Expression::StaticMemberExpression(m) => self.flatten_chain_static(m, env, steps),
            Expression::ComputedMemberExpression(m) => self.flatten_chain_computed(m, env, steps),
            Expression::CallExpression(c) => self.flatten_chain_call(c, env, steps),
            Expression::TSNonNullExpression(n) => {
                self.flatten_chain_expr(&n.expression, env, steps)
            }
            _ => self.lower_expr(expr, env),
        }
    }

    fn flatten_chain_static(
        &self,
        member: &StaticMemberExpression<'a>,
        env: &mut LowerEnv,
        steps: &mut Vec<ChainStep>,
    ) -> Result<CoreExpr, LowerError> {
        let base = self.flatten_chain_expr(&member.object, env, steps)?;
        steps.push(ChainStep::Static {
            name: member.property.name.to_string(),
            optional: member.optional,
        });
        Ok(base)
    }

    fn flatten_chain_computed(
        &self,
        member: &ComputedMemberExpression<'a>,
        env: &mut LowerEnv,
        steps: &mut Vec<ChainStep>,
    ) -> Result<CoreExpr, LowerError> {
        let base = self.flatten_chain_expr(&member.object, env, steps)?;
        let key = match &member.expression {
            Expression::NumericLiteral(n) => CoreExpr::Lit(Literal::Number(n.value)),
            Expression::StringLiteral(s) => CoreExpr::Lit(Literal::String(s.value.to_string())),
            other => self.lower_expr(other, env)?,
        };
        steps.push(ChainStep::Computed {
            key,
            optional: member.optional,
        });
        Ok(base)
    }

    fn flatten_chain_call(
        &self,
        call: &CallExpression<'a>,
        env: &mut LowerEnv,
        steps: &mut Vec<ChainStep>,
    ) -> Result<CoreExpr, LowerError> {
        if let Expression::StaticMemberExpression(member) = &call.callee {
            if let Expression::Identifier(ident) = &member.object {
                if self.is_global_unbound(ident, env) {
                    if let Some(expr) = self.try_lower_builtin_call(call, env)? {
                        return Ok(expr);
                    }
                }
            }
            let base = self.flatten_chain_expr(&member.object, env, steps)?;
            let name = member.property.name.as_str();
            let args = self.lower_call_args(call, env)?;
            if name == "concat" || name == "toSpliced" {
                // Variadic method; argument count is checked at run time.
            } else if let Some((min, max)) = method_arity(name) {
                if args.len() < min || args.len() > max {
                    return Err(LowerError::unsupported(
                        span_of(call.span),
                        format!("method `{name}` expects {min} to {max} arguments"),
                    ));
                }
            } else if is_unsupported_method(name) {
                return Err(LowerError::unsupported(
                    span_of(member.span),
                    format!("method `{name}` is not supported"),
                ));
            }
            steps.push(ChainStep::MethodCall {
                name: name.to_string(),
                receiver_optional: member.optional,
                call_optional: call.optional,
                args,
            });
            return Ok(base);
        }
        let arity = match &call.callee {
            Expression::Identifier(ident) => {
                env.lookup_fn_arity(self.reference_symbol(ident), ident.name.as_str())
            }
            _ => None,
        };
        let base = self.flatten_chain_expr(&call.callee, env, steps)?;
        let args = self.lower_call_args(call, env)?;
        steps.push(ChainStep::Call {
            optional: call.optional,
            arity,
            args,
        });
        Ok(base)
    }

    fn build_chain_steps(
        &self,
        steps: &[ChainStep],
        mut current: CoreExpr,
        env: &mut LowerEnv,
    ) -> Result<CoreExpr, LowerError> {
        for (idx, step) in steps.iter().enumerate() {
            let rest = &steps[idx + 1..];
            match step {
                ChainStep::Static { name, optional } => {
                    if *optional {
                        let tmp = env.fresh_internal("$chain");
                        let access = chain_static_access(CoreExpr::Var(tmp.clone()), name);
                        let inner = self.build_chain_steps(rest, access, env)?;
                        let checked = CoreExpr::let_in(
                            tmp.clone(),
                            current,
                            CoreExpr::If(
                                Box::new(CoreExpr::BinOp(
                                    BinOp::StrictNeq,
                                    Box::new(CoreExpr::Var(tmp)),
                                    Box::new(CoreExpr::Lit(Literal::Null)),
                                )),
                                Box::new(inner),
                                Box::new(CoreExpr::Lit(Literal::Null)),
                            ),
                        );
                        return Ok(checked);
                    }
                    current = chain_static_access(current, name);
                }
                ChainStep::Computed { key, optional } => {
                    if *optional {
                        let tmp = env.fresh_internal("$chain");
                        let access = CoreExpr::Index(
                            Box::new(CoreExpr::Var(tmp.clone())),
                            Box::new(key.clone()),
                        );
                        let inner = self.build_chain_steps(rest, access, env)?;
                        let checked = CoreExpr::let_in(
                            tmp.clone(),
                            current,
                            CoreExpr::If(
                                Box::new(CoreExpr::BinOp(
                                    BinOp::StrictNeq,
                                    Box::new(CoreExpr::Var(tmp)),
                                    Box::new(CoreExpr::Lit(Literal::Null)),
                                )),
                                Box::new(inner),
                                Box::new(CoreExpr::Lit(Literal::Null)),
                            ),
                        );
                        return Ok(checked);
                    }
                    current = CoreExpr::Index(Box::new(current), Box::new(key.clone()));
                }
                ChainStep::Call {
                    optional,
                    arity,
                    args,
                } => {
                    if *optional {
                        let tmp = env.fresh_internal("$chain");
                        let inner = self.build_call_continuation(
                            CoreExpr::Var(tmp.clone()),
                            *arity,
                            args,
                            rest,
                            env,
                        )?;
                        let checked = CoreExpr::let_in(
                            tmp.clone(),
                            current,
                            CoreExpr::If(
                                Box::new(CoreExpr::BinOp(
                                    BinOp::StrictNeq,
                                    Box::new(CoreExpr::Var(tmp)),
                                    Box::new(CoreExpr::Lit(Literal::Null)),
                                )),
                                Box::new(inner),
                                Box::new(CoreExpr::Lit(Literal::Null)),
                            ),
                        );
                        return Ok(checked);
                    }
                    return self.build_call_continuation(current, *arity, args, rest, env);
                }
                ChainStep::MethodCall {
                    name,
                    receiver_optional,
                    call_optional,
                    args,
                } => {
                    if *receiver_optional {
                        let tmp = env.fresh_internal("$chain");
                        let inner = self.build_method_call_step(
                            name,
                            *call_optional,
                            args,
                            CoreExpr::Var(tmp.clone()),
                            rest,
                            env,
                        )?;
                        let checked = CoreExpr::let_in(
                            tmp.clone(),
                            current,
                            CoreExpr::If(
                                Box::new(CoreExpr::BinOp(
                                    BinOp::StrictNeq,
                                    Box::new(CoreExpr::Var(tmp)),
                                    Box::new(CoreExpr::Lit(Literal::Null)),
                                )),
                                Box::new(inner),
                                Box::new(CoreExpr::Lit(Literal::Null)),
                            ),
                        );
                        return Ok(checked);
                    }
                    return self.build_method_call_step(
                        name,
                        *call_optional,
                        args,
                        current,
                        rest,
                        env,
                    );
                }
            }
        }
        Ok(current)
    }

    fn build_call_continuation(
        &self,
        callee: CoreExpr,
        arity: Option<usize>,
        args: &[CoreExpr],
        rest: &[ChainStep],
        env: &mut LowerEnv,
    ) -> Result<CoreExpr, LowerError> {
        let mut args = args.to_vec();
        if let Some(arity) = arity {
            let target = arity.max(1);
            while args.len() < target {
                args.push(CoreExpr::Lit(Literal::Null));
            }
            args.truncate(target);
        }
        let call_expr = apply_call(callee, args);
        self.build_chain_steps(rest, call_expr, env)
    }

    fn build_method_call_step(
        &self,
        name: &str,
        call_optional: bool,
        args: &[CoreExpr],
        receiver: CoreExpr,
        rest: &[ChainStep],
        env: &mut LowerEnv,
    ) -> Result<CoreExpr, LowerError> {
        if name == "concat" || name == "toSpliced" {
            let list = CoreExpr::List(args.to_vec());
            let call_expr = self.prim_call(
                "method_args",
                vec![
                    CoreExpr::Lit(Literal::String(name.to_string())),
                    receiver,
                    list,
                ],
            );
            return self.build_chain_steps(rest, call_expr, env);
        }
        if method_arity(name).is_some() {
            let prim = match args.len() {
                0 => "method0",
                1 => "method1",
                _ => "method2",
            };
            let mut prim_args = vec![CoreExpr::Lit(Literal::String(name.to_string())), receiver];
            prim_args.extend(args.iter().cloned());
            let call_expr = self.prim_call(prim, prim_args);
            return self.build_chain_steps(rest, call_expr, env);
        }
        let field = chain_static_access(receiver, name);
        if call_optional {
            let f = env.fresh_internal("$callee");
            let call_expr = apply_call(CoreExpr::Var(f.clone()), args.to_vec());
            let after = self.build_chain_steps(rest, call_expr, env)?;
            Ok(CoreExpr::let_in(
                f.clone(),
                field,
                CoreExpr::If(
                    Box::new(CoreExpr::BinOp(
                        BinOp::StrictNeq,
                        Box::new(CoreExpr::Var(f)),
                        Box::new(CoreExpr::Lit(Literal::Null)),
                    )),
                    Box::new(after),
                    Box::new(CoreExpr::Lit(Literal::Null)),
                ),
            ))
        } else {
            let call_expr = apply_call(field, args.to_vec());
            self.build_chain_steps(rest, call_expr, env)
        }
    }

    fn is_global_unbound(&self, ident: &IdentifierReference<'a>, env: &LowerEnv) -> bool {
        self.reference_symbol(ident).is_none() && !env.name_map.contains_key(ident.name.as_str())
    }

    fn expr_arity_hint(&self, expr: &Expression<'a>, env: &LowerEnv) -> Option<usize> {
        match expr {
            Expression::ArrowFunctionExpression(a) => Some(a.params.items.len()),
            Expression::FunctionExpression(f) => Some(f.params.items.len()),
            Expression::ParenthesizedExpression(p) => self.expr_arity_hint(&p.expression, env),
            Expression::Identifier(id) => {
                env.lookup_fn_arity(self.reference_symbol(id), id.name.as_str())
            }
            _ => None,
        }
    }

    fn prim_call(&self, name: &str, args: Vec<CoreExpr>) -> CoreExpr {
        let mut acc = CoreExpr::Var(format!("__jsprim_js_{name}"));
        for arg in args {
            acc = CoreExpr::app(acc, arg);
        }
        acc
    }

    fn lower_call_args(
        &self,
        call: &CallExpression<'a>,
        env: &mut LowerEnv,
    ) -> Result<Vec<CoreExpr>, LowerError> {
        let mut out = Vec::with_capacity(call.arguments.len());
        for arg in &call.arguments {
            let e = arg.as_expression().ok_or_else(|| {
                LowerError::unsupported(span_of(arg.span()), "spread arguments are not supported")
            })?;
            out.push(self.lower_expr(e, env)?);
        }
        Ok(out)
    }

    fn try_lower_builtin_call(
        &self,
        call: &CallExpression<'a>,
        env: &mut LowerEnv,
    ) -> Result<Option<CoreExpr>, LowerError> {
        if let Expression::Identifier(ident) = &call.callee {
            if self.is_global_unbound(ident, env) {
                match ident.name.as_str() {
                    "parseInt" => {
                        let args = self.lower_call_args(call, env)?;
                        return match args.len() {
                            1 => Ok(Some(self.prim_call("parse_int", args))),
                            2 => Ok(Some(self.prim_call("parse_int_radix", args))),
                            _ => Err(LowerError::unsupported(
                                span_of(call.span),
                                "parseInt expects one or two arguments",
                            )),
                        };
                    }
                    "parseFloat" => {
                        let args = self.lower_call_args(call, env)?;
                        if args.len() != 1 {
                            return Err(LowerError::unsupported(
                                span_of(call.span),
                                "parseFloat expects one argument",
                            ));
                        }
                        return Ok(Some(self.prim_call("parse_float", args)));
                    }
                    "String" => {
                        let args = self.lower_call_args(call, env)?;
                        return match args.len() {
                            0 => Ok(Some(CoreExpr::Lit(Literal::String(String::new())))),
                            1 => Ok(Some(self.prim_call("to_string", args))),
                            _ => Err(LowerError::unsupported(
                                span_of(call.span),
                                "String expects zero or one argument",
                            )),
                        };
                    }
                    "Number" => {
                        let args = self.lower_call_args(call, env)?;
                        return match args.len() {
                            0 => Ok(Some(CoreExpr::Lit(Literal::Number(0.0)))),
                            1 => Ok(Some(self.prim_call("to_number", args))),
                            _ => Err(LowerError::unsupported(
                                span_of(call.span),
                                "Number expects zero or one argument",
                            )),
                        };
                    }
                    "Boolean" => {
                        let args = self.lower_call_args(call, env)?;
                        return match args.len() {
                            0 => Ok(Some(CoreExpr::Lit(Literal::Bool(false)))),
                            1 => Ok(Some(self.prim_call("truthy", args))),
                            _ => Err(LowerError::unsupported(
                                span_of(call.span),
                                "Boolean expects zero or one argument",
                            )),
                        };
                    }
                    "Array" => {
                        let args = self.lower_call_args(call, env)?;
                        let list = CoreExpr::List(args);
                        return Ok(Some(self.prim_call("array_construct", vec![list])));
                    }
                    "isNaN" => {
                        let args = self.lower_call_args(call, env)?;
                        if args.len() != 1 {
                            return Err(LowerError::unsupported(
                                span_of(call.span),
                                "isNaN expects one argument",
                            ));
                        }
                        return Ok(Some(self.prim_call("is_nan", args)));
                    }
                    "isFinite" => {
                        let args = self.lower_call_args(call, env)?;
                        if args.len() != 1 {
                            return Err(LowerError::unsupported(
                                span_of(call.span),
                                "isFinite expects one argument",
                            ));
                        }
                        return Ok(Some(self.prim_call("is_finite", args)));
                    }
                    "encodeURIComponent" | "encodeURI" | "decodeURIComponent" | "decodeURI" => {
                        let args = self.lower_call_args(call, env)?;
                        if args.len() != 1 {
                            return Err(LowerError::unsupported(
                                span_of(call.span),
                                format!("{name} expects one argument", name = ident.name),
                            ));
                        }
                        let prim = match ident.name.as_str() {
                            "encodeURIComponent" => "encode_uri_component",
                            "encodeURI" => "encode_uri",
                            "decodeURIComponent" => "decode_uri_component",
                            _ => "decode_uri",
                        };
                        return Ok(Some(self.prim_call(prim, args)));
                    }
                    _ => {}
                }
            }
        }
        if let Expression::StaticMemberExpression(member) = &call.callee {
            if let Expression::Identifier(ident) = &member.object {
                if self.is_global_unbound(ident, env) && ident.name == "JSON" {
                    let property = member.property.name.as_str();
                    match property {
                        "stringify" => {
                            let args = self.lower_call_args(call, env)?;
                            if args.is_empty() || args.len() > 3 {
                                return Err(LowerError::unsupported(
                                    span_of(call.span),
                                    "JSON.stringify expects 1 to 3 arguments",
                                ));
                            }
                            let list = CoreExpr::List(args);
                            return Ok(Some(self.prim_call("json_stringify_args", vec![list])));
                        }
                        "parse" => {
                            let args = self.lower_call_args(call, env)?;
                            let args = match args.len() {
                                1 => args,
                                2 => {
                                    let second = &args[1];
                                    let ignored = matches!(second, CoreExpr::Lit(Literal::Null))
                                        || matches!(
                                            second,
                                            CoreExpr::Var(name) if name == "undefined"
                                        );
                                    if !ignored {
                                        return Err(LowerError::unsupported(
                                            span_of(call.span),
                                            "JSON.parse reviver function is not supported",
                                        ));
                                    }
                                    vec![args[0].clone()]
                                }
                                _ => {
                                    return Err(LowerError::unsupported(
                                        span_of(call.span),
                                        "JSON.parse expects one argument",
                                    ));
                                }
                            };
                            return Ok(Some(self.prim_call("json_parse", args)));
                        }
                        other => {
                            return Err(LowerError::unsupported(
                                span_of(member.span),
                                format!("JSON.{other} is not supported"),
                            ));
                        }
                    }
                }
            }
        }
        if let Expression::StaticMemberExpression(member) = &call.callee {
            if let Expression::Identifier(ident) = &member.object {
                if self.is_global_unbound(ident, env) && ident.name == "Math" {
                    let property = member.property.name.as_str();
                    let args = self.lower_call_args(call, env)?;
                    return match property {
                        "max" | "min" => {
                            if args.is_empty() {
                                let v = if property == "max" {
                                    f64::NEG_INFINITY
                                } else {
                                    f64::INFINITY
                                };
                                return Ok(Some(CoreExpr::Lit(Literal::Number(v))));
                            }
                            let mut iter = args.into_iter();
                            let first = iter.next().unwrap();
                            let prim = if property == "max" {
                                "math_max"
                            } else {
                                "math_min"
                            };
                            let mut acc = match iter.next() {
                                Some(second) => self.prim_call(prim, vec![first, second]),
                                None => self.prim_call("to_number", vec![first]),
                            };
                            for next in iter {
                                acc = self.prim_call(prim, vec![acc, next]);
                            }
                            Ok(Some(acc))
                        }
                        "hypot" => {
                            if args.is_empty() {
                                return Ok(Some(CoreExpr::Lit(Literal::Number(0.0))));
                            }
                            let list = CoreExpr::List(args);
                            Ok(Some(self.prim_call("math_hypot_args", vec![list])))
                        }
                        "pow" => {
                            if args.len() != 2 {
                                return Err(LowerError::unsupported(
                                    span_of(call.span),
                                    "Math.pow expects two arguments",
                                ));
                            }
                            Ok(Some(self.prim_call("math_pow", args)))
                        }
                        "abs" | "floor" | "ceil" | "round" | "trunc" | "sqrt" | "sign" | "sin"
                        | "cos" | "tan" | "log" | "exp" | "cbrt" | "log2" | "log10" | "asin"
                        | "acos" | "atan" | "log1p" | "expm1" | "sinh" | "cosh" | "tanh"
                        | "asinh" | "acosh" | "atanh" | "clz32" | "fround" => {
                            if args.len() != 1 {
                                return Err(LowerError::unsupported(
                                    span_of(call.span),
                                    format!("Math.{property} expects one argument"),
                                ));
                            }
                            Ok(Some(self.prim_call(&format!("math_{property}"), args)))
                        }
                        "atan2" | "imul" => {
                            if args.len() != 2 {
                                return Err(LowerError::unsupported(
                                    span_of(call.span),
                                    format!("Math.{property} expects two arguments"),
                                ));
                            }
                            Ok(Some(self.prim_call(&format!("math_{property}"), args)))
                        }
                        "random" => {
                            // JS evaluates the arguments and ignores them. The
                            // runtime primitive takes one token argument so the
                            // interaction net can saturate it.
                            let dummy = args
                                .into_iter()
                                .next()
                                .unwrap_or(CoreExpr::Lit(Literal::Null));
                            Ok(Some(self.prim_call("math_random", vec![dummy])))
                        }
                        other => Err(LowerError::unsupported(
                            span_of(member.span),
                            format!("Math.{other} is not supported"),
                        )),
                    };
                }
            }
        }
        if let Expression::StaticMemberExpression(member) = &call.callee {
            if let Expression::Identifier(ident) = &member.object {
                if self.is_global_unbound(ident, env) {
                    let property = member.property.name.as_str();
                    match ident.name.as_str() {
                        "Object" => {
                            let args = self.lower_call_args(call, env)?;
                            return match property {
                                "keys"
                                | "values"
                                | "entries"
                                | "fromEntries"
                                | "getOwnPropertyNames" => {
                                    if args.len() != 1 {
                                        return Err(LowerError::unsupported(
                                            span_of(call.span),
                                            format!("Object.{property} expects one argument"),
                                        ));
                                    }
                                    let prim = match property {
                                        "keys" => "object_keys",
                                        "values" => "object_values",
                                        "entries" => "object_entries",
                                        "getOwnPropertyNames" => "object_get_own_property_names",
                                        _ => "object_from_entries",
                                    };
                                    Ok(Some(self.prim_call(prim, args)))
                                }
                                "is" | "hasOwn" => {
                                    if args.len() != 2 {
                                        return Err(LowerError::unsupported(
                                            span_of(call.span),
                                            format!("Object.{property} expects two arguments"),
                                        ));
                                    }
                                    let prim = if property == "is" {
                                        "object_is"
                                    } else {
                                        "object_has_own"
                                    };
                                    Ok(Some(self.prim_call(prim, args)))
                                }
                                "freeze" | "seal" | "isFrozen" | "isSealed"
                                | "preventExtensions" | "isExtensible" => {
                                    if args.len() != 1 {
                                        return Err(LowerError::unsupported(
                                            span_of(call.span),
                                            format!("Object.{property} expects one argument"),
                                        ));
                                    }
                                    let prim = match property {
                                        "freeze" => "object_freeze",
                                        "seal" => "object_seal",
                                        "isFrozen" => "object_is_frozen",
                                        "isSealed" => "object_is_sealed",
                                        "preventExtensions" => "object_prevent_extensions",
                                        _ => "object_is_extensible",
                                    };
                                    Ok(Some(self.prim_call(prim, args)))
                                }
                                "defineProperty" => {
                                    if args.len() != 3 {
                                        return Err(LowerError::unsupported(
                                            span_of(call.span),
                                            "Object.defineProperty expects three arguments",
                                        ));
                                    }
                                    Ok(Some(self.prim_call("object_define_property", args)))
                                }
                                "defineProperties" => {
                                    if args.len() != 2 {
                                        return Err(LowerError::unsupported(
                                            span_of(call.span),
                                            "Object.defineProperties expects two arguments",
                                        ));
                                    }
                                    Ok(Some(self.prim_call("object_define_properties", args)))
                                }
                                "getOwnPropertyDescriptor" => {
                                    if args.len() != 2 {
                                        return Err(LowerError::unsupported(
                                            span_of(call.span),
                                            "Object.getOwnPropertyDescriptor expects two arguments",
                                        ));
                                    }
                                    Ok(Some(
                                        self.prim_call("object_get_own_property_descriptor", args),
                                    ))
                                }
                                "create" => {
                                    if args.len() != 1 {
                                        return Err(LowerError::unsupported(
                                            span_of(call.span),
                                            "Object.create expects one argument",
                                        ));
                                    }
                                    Ok(Some(self.prim_call("object_create", args)))
                                }
                                "assign" => {
                                    if args.is_empty() {
                                        return Err(LowerError::unsupported(
                                            span_of(call.span),
                                            "Object.assign expects at least one argument",
                                        ));
                                    }
                                    let list = CoreExpr::List(args);
                                    Ok(Some(self.prim_call("object_assign", vec![list])))
                                }
                                other => Err(LowerError::unsupported(
                                    span_of(member.span),
                                    format!("Object.{other} is not supported"),
                                )),
                            };
                        }
                        "Array" => {
                            let args = self.lower_call_args(call, env)?;
                            return match property {
                                "isArray" => {
                                    if args.len() != 1 {
                                        return Err(LowerError::unsupported(
                                            span_of(call.span),
                                            "Array.isArray expects one argument",
                                        ));
                                    }
                                    Ok(Some(self.prim_call("array_is_array", args)))
                                }
                                "of" => {
                                    let list = CoreExpr::List(args);
                                    Ok(Some(self.prim_call("array_of", vec![list])))
                                }
                                "from" => {
                                    if args.len() != 1 {
                                        return Err(LowerError::unsupported(
                                            span_of(call.span),
                                            if args.is_empty() {
                                                "Array.from expects one argument"
                                            } else {
                                                "Array.from with a map function is not supported"
                                            },
                                        ));
                                    }
                                    Ok(Some(self.prim_call("array_from", args)))
                                }
                                other => Err(LowerError::unsupported(
                                    span_of(member.span),
                                    format!("Array.{other} is not supported"),
                                )),
                            };
                        }
                        "Number" => {
                            let args = self.lower_call_args(call, env)?;
                            return match property {
                                "isNaN" | "isFinite" | "isInteger" | "isSafeInteger" => {
                                    if args.len() != 1 {
                                        return Err(LowerError::unsupported(
                                            span_of(call.span),
                                            format!("Number.{property} expects one argument"),
                                        ));
                                    }
                                    let prim = match property {
                                        "isNaN" => "number_is_nan",
                                        "isFinite" => "number_is_finite",
                                        "isSafeInteger" => "number_is_safe_integer",
                                        _ => "number_is_integer",
                                    };
                                    Ok(Some(self.prim_call(prim, args)))
                                }
                                "parseInt" => match args.len() {
                                    1 => Ok(Some(self.prim_call("parse_int", args))),
                                    2 => Ok(Some(self.prim_call("parse_int_radix", args))),
                                    _ => Err(LowerError::unsupported(
                                        span_of(call.span),
                                        "Number.parseInt expects one or two arguments",
                                    )),
                                },
                                "parseFloat" => {
                                    if args.len() != 1 {
                                        return Err(LowerError::unsupported(
                                            span_of(call.span),
                                            "Number.parseFloat expects one argument",
                                        ));
                                    }
                                    Ok(Some(self.prim_call("parse_float", args)))
                                }
                                other => Err(LowerError::unsupported(
                                    span_of(member.span),
                                    format!("Number.{other} is not supported"),
                                )),
                            };
                        }
                        "String" => {
                            let args = self.lower_call_args(call, env)?;
                            return match property {
                                "fromCharCode" => {
                                    let list = CoreExpr::List(args);
                                    Ok(Some(self.prim_call("string_from_char_codes", vec![list])))
                                }
                                "fromCodePoint" => {
                                    let list = CoreExpr::List(args);
                                    Ok(Some(self.prim_call("string_from_code_points", vec![list])))
                                }
                                other => Err(LowerError::unsupported(
                                    span_of(member.span),
                                    format!("String.{other} is not supported"),
                                )),
                            };
                        }
                        _ => {}
                    }
                }
            }
        }
        if let Expression::StaticMemberExpression(member) = &call.callee {
            let name = member.property.name.as_str();
            if name == "concat" || name == "toSpliced" {
                let recv = self.lower_expr(&member.object, env)?;
                let args = self.lower_call_args(call, env)?;
                let recv_name = env.fresh_internal("$recv");
                let list = CoreExpr::List(args);
                return Ok(Some(CoreExpr::let_in(
                    recv_name.clone(),
                    recv,
                    self.prim_call(
                        "method_args",
                        vec![
                            CoreExpr::Lit(Literal::String(name.to_string())),
                            CoreExpr::Var(recv_name),
                            list,
                        ],
                    ),
                )));
            }
            if let Some((min, max)) = method_arity(name) {
                let recv = self.lower_expr(&member.object, env)?;
                let args = self.lower_call_args(call, env)?;
                if args.len() < min || args.len() > max {
                    return Err(LowerError::unsupported(
                        span_of(call.span),
                        format!("method `{name}` expects {min} to {max} arguments"),
                    ));
                }
                let recv_name = env.fresh_internal("$recv");
                let prim = match args.len() {
                    0 => "method0",
                    1 => "method1",
                    _ => "method2",
                };
                let mut prim_args = vec![
                    CoreExpr::Lit(Literal::String(name.to_string())),
                    CoreExpr::Var(recv_name.clone()),
                ];
                prim_args.extend(args);
                return Ok(Some(CoreExpr::let_in(
                    recv_name,
                    recv,
                    self.prim_call(prim, prim_args),
                )));
            }
            if is_unsupported_method(name) {
                return Err(LowerError::unsupported(
                    span_of(member.span),
                    format!("method `{name}` is not supported"),
                ));
            }
        }
        Ok(None)
    }

    fn try_lower_object_mark_stmt(
        &self,
        call: &CallExpression<'a>,
        rest: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<Option<CoreExpr>, LowerError> {
        let Expression::StaticMemberExpression(member) = &call.callee else {
            return Ok(None);
        };
        let Expression::Identifier(obj_ident) = &member.object else {
            return Ok(None);
        };
        if obj_ident.name.as_str() != "Object" || !self.is_global_unbound(obj_ident, env) {
            return Ok(None);
        }
        let property = member.property.name.as_str();
        if property == "assign" {
            if call.arguments.is_empty() {
                return Err(LowerError::unsupported(
                    span_of(call.span),
                    "Object.assign expects at least one argument",
                ));
            }
            let Some(arg_expr) = call.arguments[0].as_expression() else {
                return Ok(None);
            };
            let mut arg_expr = arg_expr;
            while let Expression::ParenthesizedExpression(p) = arg_expr {
                arg_expr = &p.expression;
            }
            let Expression::Identifier(ident) = arg_expr else {
                return Ok(None);
            };
            let sym_id = self.reference_symbol(ident);
            if sym_id.is_none() && !env.name_map.contains_key(ident.name.as_str()) {
                return Ok(None);
            }
            let base_name = ident.name.as_str();
            let current = env.lookup(sym_id, base_name);
            if env.captured_values.contains(&current) {
                return Err(LowerError::mutation(
                    span_of(call.span),
                    format!("mutation of captured variable `{base_name}` is not supported"),
                ));
            }
            let args = self.lower_call_args(call, env)?;
            let val = self.prim_call("object_assign", vec![CoreExpr::List(args)]);
            let next_ssa = env.bind_fresh(sym_id, base_name);
            let next = self.lower_stmt_list(rest, env, tail_cont)?;
            return Ok(Some(CoreExpr::let_in(next_ssa, val, next)));
        }
        let (prim, expected_args) = match property {
            "freeze" => ("object_freeze", 1),
            "seal" => ("object_seal", 1),
            "preventExtensions" => ("object_prevent_extensions", 1),
            "defineProperty" => ("object_define_property", 3),
            "defineProperties" => ("object_define_properties", 2),
            _ => return Ok(None),
        };
        if call.arguments.len() != expected_args {
            return Ok(None);
        }
        let Some(arg_expr) = call.arguments[0].as_expression() else {
            return Ok(None);
        };
        let mut arg_expr = arg_expr;
        while let Expression::ParenthesizedExpression(p) = arg_expr {
            arg_expr = &p.expression;
        }
        let Expression::Identifier(ident) = arg_expr else {
            return Ok(None);
        };
        let sym_id = self.reference_symbol(ident);
        if sym_id.is_none() && !env.name_map.contains_key(ident.name.as_str()) {
            return Ok(None);
        }
        let base_name = ident.name.as_str();
        let args = self.lower_call_args(call, env)?;
        let val = self.prim_call(prim, args);
        let next_ssa = env.bind_fresh(sym_id, base_name);
        let next = self.lower_stmt_list(rest, env, tail_cont)?;
        Ok(Some(CoreExpr::let_in(next_ssa, val, next)))
    }

    fn try_lower_push_stmt(
        &self,
        call: &CallExpression<'a>,
        rest: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<Option<CoreExpr>, LowerError> {
        let Expression::StaticMemberExpression(member) = &call.callee else {
            return Ok(None);
        };
        if member.property.name != "push" {
            return Ok(None);
        }
        let Expression::Identifier(ident) = &member.object else {
            return Ok(None);
        };
        if call.arguments.is_empty() {
            return Err(LowerError::unsupported(
                span_of(call.span),
                "push expects at least one argument",
            ));
        }
        let sym_id = self.reference_symbol(ident);
        let base_name = ident.name.as_str();
        let current = env.lookup(sym_id, base_name);
        let args = self.lower_call_args(call, env)?;
        let mut val = CoreExpr::Var(current);
        for arg in args {
            val = self.prim_call("array_push", vec![val, arg]);
        }
        let next_ssa = env.bind_fresh(sym_id, base_name);
        let next = self.lower_stmt_list(rest, env, tail_cont)?;
        Ok(Some(CoreExpr::let_in(next_ssa, val, next)))
    }

    fn try_lower_reverse_sort_stmt(
        &self,
        call: &CallExpression<'a>,
        rest: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<Option<CoreExpr>, LowerError> {
        let Expression::StaticMemberExpression(member) = &call.callee else {
            return Ok(None);
        };
        let name = member.property.name.as_str();
        if name != "reverse" && name != "sort" {
            return Ok(None);
        }
        let Expression::Identifier(ident) = &member.object else {
            return Ok(None);
        };
        if name == "sort" && !call.arguments.is_empty() {
            return Err(LowerError::unsupported(
                span_of(call.span),
                "sort comparator function is not supported",
            ));
        }
        if name == "reverse" && !call.arguments.is_empty() {
            return Err(LowerError::unsupported(
                span_of(call.span),
                "reverse expects no arguments",
            ));
        }
        let sym_id = self.reference_symbol(ident);
        let base_name = ident.name.as_str();
        let current = env.lookup(sym_id, base_name);
        let val = self.prim_call(
            "method0",
            vec![
                CoreExpr::Lit(Literal::String(name.to_string())),
                CoreExpr::Var(current),
            ],
        );
        let next_ssa = env.bind_fresh(sym_id, base_name);
        let next = self.lower_stmt_list(rest, env, tail_cont)?;
        Ok(Some(CoreExpr::let_in(next_ssa, val, next)))
    }

    fn try_lower_array_mutator_stmt(
        &self,
        call: &CallExpression<'a>,
        rest: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<Option<CoreExpr>, LowerError> {
        let Expression::StaticMemberExpression(member) = &call.callee else {
            return Ok(None);
        };
        let name = member.property.name.as_str();
        if !matches!(
            name,
            "pop" | "shift" | "unshift" | "splice" | "fill" | "copyWithin"
        ) {
            return Ok(None);
        }
        let Expression::Identifier(ident) = &member.object else {
            return Ok(None);
        };
        if matches!(name, "pop" | "shift") && !call.arguments.is_empty() {
            return Err(LowerError::unsupported(
                span_of(call.span),
                format!("{name} expects no arguments"),
            ));
        }
        let sym_id = self.reference_symbol(ident);
        let base_name = ident.name.as_str();
        let current = env.lookup(sym_id, base_name);
        let val = if matches!(name, "pop" | "shift") {
            let prim_name = if name == "pop" {
                "pop_assign"
            } else {
                "shift_assign"
            };
            self.prim_call(
                "method0",
                vec![
                    CoreExpr::Lit(Literal::String(prim_name.to_string())),
                    CoreExpr::Var(current),
                ],
            )
        } else {
            let args = self.lower_call_args(call, env)?;
            self.prim_call(
                "method_args",
                vec![
                    CoreExpr::Lit(Literal::String(format!("{name}_assign"))),
                    CoreExpr::Var(current),
                    CoreExpr::List(args),
                ],
            )
        };
        let next_ssa = env.bind_fresh(sym_id, base_name);
        let next = self.lower_stmt_list(rest, env, tail_cont)?;
        Ok(Some(CoreExpr::let_in(next_ssa, val, next)))
    }

    fn try_lower_delete_stmt(
        &self,
        un: &UnaryExpression<'a>,
        rest: &[Statement<'a>],
        env: &mut LowerEnv,
        tail_cont: Option<&CoreExpr>,
    ) -> Result<Option<CoreExpr>, LowerError> {
        if !matches!(un.operator, UnaryOperator::Delete) {
            return Ok(None);
        }
        let mut arg = &un.argument;
        while let Expression::ParenthesizedExpression(p) = arg {
            arg = &p.expression;
        }
        let (object, key) = match arg {
            Expression::StaticMemberExpression(member) => (
                &member.object,
                CoreExpr::Lit(Literal::String(member.property.name.to_string())),
            ),
            Expression::ComputedMemberExpression(member) => {
                let key = self.lower_expr(&member.expression, env)?;
                (&member.object, key)
            }
            _ => {
                return Err(LowerError::unsupported(
                    span_of(un.span),
                    "delete is only supported on a property as a statement",
                ))
            }
        };
        let Expression::Identifier(ident) = object else {
            return Err(LowerError::unsupported(
                span_of(un.span),
                "delete is only supported on a variable property as a statement",
            ));
        };
        let sym_id = self.reference_symbol(ident);
        let base_name = ident.name.as_str();
        let current = env.lookup(sym_id, base_name);
        let val = self.prim_call("object_delete", vec![CoreExpr::Var(current), key]);
        let next_ssa = env.bind_fresh(sym_id, base_name);
        let next = self.lower_stmt_list(rest, env, tail_cont)?;
        Ok(Some(CoreExpr::let_in(next_ssa, val, next)))
    }

    fn lower_template(
        &self,
        tpl: &TemplateLiteral<'a>,
        env: &mut LowerEnv,
    ) -> Result<CoreExpr, LowerError> {
        let piece = |idx: usize| -> Result<String, LowerError> {
            let quasi = &tpl.quasis[idx];
            match &quasi.value.cooked {
                Some(cooked) => Ok(cooked.to_string()),
                None => Err(LowerError::unsupported(
                    span_of(quasi.span),
                    "template literal has an invalid escape sequence",
                )),
            }
        };
        if tpl.expressions.is_empty() {
            return Ok(CoreExpr::Lit(Literal::String(piece(0)?)));
        }
        let mut acc = CoreExpr::Lit(Literal::String(piece(0)?));
        for (idx, expr) in tpl.expressions.iter().enumerate() {
            let value = self.lower_expr(expr, env)?;
            acc = CoreExpr::BinOp(BinOp::Add, Box::new(acc), Box::new(value));
            let next = piece(idx + 1)?;
            if !next.is_empty() {
                acc = CoreExpr::BinOp(
                    BinOp::Add,
                    Box::new(acc),
                    Box::new(CoreExpr::Lit(Literal::String(next))),
                );
            }
        }
        Ok(acc)
    }
}

fn method_arity(name: &str) -> Option<(usize, usize)> {
    match name {
        "valueOf" => Some((0, 1)),
        "toString" | "toUpperCase" | "toLowerCase" | "trim" | "trimStart" | "trimEnd"
        | "trimLeft" | "trimRight" | "charAt" | "charCodeAt" | "codePointAt" | "at" | "repeat"
        | "toFixed" | "toPrecision" | "toExponential" => Some((0, 1)),
        "join" | "flat" | "toReversed" | "toSorted" => Some((0, 1)),
        "with" => Some((2, 2)),
        "replace" | "replaceAll" => Some((1, 2)),
        "slice" | "substring" | "substr" | "split" => Some((0, 2)),
        "padStart" | "padEnd" => Some((1, 2)),
        "indexOf" | "lastIndexOf" | "includes" | "startsWith" | "endsWith" | "localeCompare" => {
            Some((1, 2))
        }
        _ => None,
    }
}

fn is_unsupported_method(name: &str) -> bool {
    matches!(
        name,
        "map"
            | "filter"
            | "reduce"
            | "reduceRight"
            | "forEach"
            | "find"
            | "findIndex"
            | "findLast"
            | "some"
            | "every"
            | "sort"
            | "reverse"
            | "pop"
            | "shift"
            | "unshift"
            | "splice"
            | "flatMap"
            | "fill"
            | "copyWithin"
            | "match"
            | "matchAll"
            | "search"
            | "normalize"
            | "toLocaleLowerCase"
            | "toLocaleUpperCase"
            | "toLocaleString"
            | "isWellFormed"
            | "toWellFormed"
            | "hasOwnProperty"
            | "propertyIsEnumerable"
            | "isPrototypeOf"
            | "entries"
            | "keys"
            | "values"
            | "findLastIndex"
    )
}

/// Returns the length of a constant array/string value, if statically known.
fn static_collection_len(expr: &CoreExpr) -> Option<usize> {
    match expr {
        CoreExpr::List(items) => Some(items.len()),
        CoreExpr::Lit(Literal::String(s)) => Some(s.encode_utf16().count()),
        _ => None,
    }
}

fn wrap_lets(bindings: Vec<(String, CoreExpr)>, mut body: CoreExpr) -> CoreExpr {
    for (name, value) in bindings.into_iter().rev() {
        body = CoreExpr::let_in(name, value, body);
    }
    body
}

const SWITCH_RET_KEY: &str = "\u{0}js_switch_ret";
const SWITCH_VAL_KEY: &str = "\u{0}js_switch_val";

/// One step of an optional-chain evaluation. Flattening the chain into a list
/// lets each `?.` guard wrap only the steps that come after it.
enum ChainStep {
    Static {
        name: String,
        optional: bool,
    },
    Computed {
        key: CoreExpr,
        optional: bool,
    },
    MethodCall {
        name: String,
        receiver_optional: bool,
        call_optional: bool,
        args: Vec<CoreExpr>,
    },
    Call {
        optional: bool,
        arity: Option<usize>,
        args: Vec<CoreExpr>,
    },
}

fn chain_static_access(receiver: CoreExpr, name: &str) -> CoreExpr {
    if name == "length" {
        CoreExpr::UnaryOp(UnaryOp::Length, Box::new(receiver))
    } else {
        CoreExpr::FieldAccess(Box::new(receiver), name.to_string())
    }
}

/// Applies a callable to arguments, adding the dummy argument the lambda
/// encoding expects when the call has none.
fn apply_call(func: CoreExpr, mut args: Vec<CoreExpr>) -> CoreExpr {
    if args.is_empty() {
        args.push(CoreExpr::Lit(Literal::Null));
    }
    let mut acc = func;
    for arg in args {
        acc = CoreExpr::app(acc, arg);
    }
    acc
}

/// Wraps a switch branch value so `return` inside a case can bypass the code
/// that follows the switch while normal `break`/fallthrough still reaches it.
fn switch_envelope(value: CoreExpr, returned: bool) -> CoreExpr {
    let mut fields = BTreeMap::new();
    fields.insert(
        SWITCH_RET_KEY.to_string(),
        CoreExpr::Lit(Literal::Bool(returned)),
    );
    fields.insert(SWITCH_VAL_KEY.to_string(), value);
    CoreExpr::Record(fields)
}

/// Builds the state value a switch branch hands to the code after the switch.
/// A single record carries every mutated variable, so branches return plain
/// values and the engine never applies a join lambda inside a nested test.
fn switch_state_expr(vars: &[String], env: &LowerEnv) -> CoreExpr {
    if vars.is_empty() {
        return CoreExpr::Lit(Literal::Null);
    }
    let mut fields = BTreeMap::new();
    for var in vars {
        fields.insert(var.clone(), CoreExpr::Var(env.lookup_var(var)));
    }
    CoreExpr::Record(fields)
}

fn collect_assigned_vars(stmt: &Statement<'_>) -> Vec<String> {
    let mut vars = HashSet::new();
    collect_assigned_inner(stmt, &mut vars);
    let mut sorted: Vec<String> = vars.into_iter().collect();
    sorted.sort();
    sorted
}

fn collect_assigned_inner(stmt: &Statement<'_>, vars: &mut HashSet<String>) {
    match stmt {
        Statement::BlockStatement(b) => {
            for s in &b.body {
                collect_assigned_inner(s, vars);
            }
        }
        Statement::ExpressionStatement(e) => {
            collect_assigned_expr(&e.expression, vars);
        }
        Statement::VariableDeclaration(decl) => {
            for d in &decl.declarations {
                if let Some(init) = &d.init {
                    collect_assigned_expr(init, vars);
                }
            }
        }
        Statement::IfStatement(i) => {
            collect_assigned_expr(&i.test, vars);
            collect_assigned_inner(&i.consequent, vars);
            if let Some(alt) = &i.alternate {
                collect_assigned_inner(alt, vars);
            }
        }
        Statement::WhileStatement(w) => {
            collect_assigned_expr(&w.test, vars);
            collect_assigned_inner(&w.body, vars);
        }
        Statement::DoWhileStatement(d) => {
            collect_assigned_inner(&d.body, vars);
            collect_assigned_expr(&d.test, vars);
        }
        Statement::ForStatement(f) => {
            if let Some(init) = &f.init {
                if let Some(expr) = init.as_expression() {
                    collect_assigned_expr(expr, vars);
                }
            }
            if let Some(test) = &f.test {
                collect_assigned_expr(test, vars);
            }
            if let Some(update) = &f.update {
                collect_assigned_expr(update, vars);
            }
            collect_assigned_inner(&f.body, vars);
        }
        Statement::ReturnStatement(r) => {
            if let Some(arg) = &r.argument {
                collect_assigned_expr(arg, vars);
            }
        }
        Statement::ExportNamedDeclaration(e) => {
            if let Some(decl) = &e.declaration {
                if let Declaration::VariableDeclaration(v) = decl {
                    for d in &v.declarations {
                        if let Some(init) = &d.init {
                            collect_assigned_expr(init, vars);
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

fn collect_assigned_expr(expr: &Expression<'_>, vars: &mut HashSet<String>) {
    match expr {
        Expression::AssignmentExpression(assign) => {
            if let AssignmentTarget::AssignmentTargetIdentifier(ident) = &assign.left {
                vars.insert(ident.name.to_string());
            }
            collect_assigned_expr(&assign.right, vars);
        }
        Expression::UpdateExpression(update) => {
            if let SimpleAssignmentTarget::AssignmentTargetIdentifier(ident) = &update.argument {
                vars.insert(ident.name.to_string());
            }
        }
        Expression::ConditionalExpression(c) => {
            collect_assigned_expr(&c.test, vars);
            collect_assigned_expr(&c.consequent, vars);
            collect_assigned_expr(&c.alternate, vars);
        }
        Expression::BinaryExpression(b) => {
            collect_assigned_expr(&b.left, vars);
            collect_assigned_expr(&b.right, vars);
        }
        Expression::LogicalExpression(l) => {
            collect_assigned_expr(&l.left, vars);
            collect_assigned_expr(&l.right, vars);
        }
        Expression::UnaryExpression(u) => collect_assigned_expr(&u.argument, vars),
        Expression::CallExpression(c) => {
            collect_assigned_expr(&c.callee, vars);
            for arg in &c.arguments {
                if let Some(e) = arg.as_expression() {
                    collect_assigned_expr(e, vars);
                }
            }
        }
        Expression::ParenthesizedExpression(p) => collect_assigned_expr(&p.expression, vars),
        Expression::SequenceExpression(s) => {
            for e in &s.expressions {
                collect_assigned_expr(e, vars);
            }
        }
        Expression::ArrayExpression(a) => {
            for el in &a.elements {
                match el {
                    ArrayExpressionElement::SpreadElement(sp) => {
                        collect_assigned_expr(&sp.argument, vars)
                    }
                    _ => {
                        if let Some(e) = el.as_expression() {
                            collect_assigned_expr(e, vars);
                        }
                    }
                }
            }
        }
        Expression::ObjectExpression(o) => {
            for p in &o.properties {
                match p {
                    ObjectPropertyKind::SpreadProperty(sp) => {
                        collect_assigned_expr(&sp.argument, vars)
                    }
                    ObjectPropertyKind::ObjectProperty(prop) => {
                        if prop.computed {
                            if let Some(e) = prop.key.as_expression() {
                                collect_assigned_expr(e, vars);
                            }
                        }
                        collect_assigned_expr(&prop.value, vars);
                    }
                }
            }
        }
        Expression::StaticMemberExpression(m) => collect_assigned_expr(&m.object, vars),
        Expression::ComputedMemberExpression(m) => {
            collect_assigned_expr(&m.object, vars);
            collect_assigned_expr(&m.expression, vars);
        }
        Expression::ChainExpression(c) => match &c.expression {
            ChainElement::CallExpression(call) => {
                collect_assigned_expr(&call.callee, vars);
                for arg in &call.arguments {
                    if let Some(e) = arg.as_expression() {
                        collect_assigned_expr(e, vars);
                    }
                }
            }
            ChainElement::TSNonNullExpression(n) => collect_assigned_expr(&n.expression, vars),
            ChainElement::StaticMemberExpression(m) => collect_assigned_expr(&m.object, vars),
            ChainElement::ComputedMemberExpression(m) => {
                collect_assigned_expr(&m.object, vars);
                collect_assigned_expr(&m.expression, vars);
            }
            ChainElement::PrivateFieldExpression(m) => collect_assigned_expr(&m.object, vars),
        },
        _ => {}
    }
}
