//! `dnx-js` — ECMAScript/TypeScript frontend for the dnx Δ-Net engine.
//!
//! Pipeline: oxc parse → TypeScript type strip → semantic/symbol analysis →
//! `CoreExpr` JS IR (SSA lowering) → `dnx_ast::Ast<NixPrimVal, NixPrimFun>` →
//! `dnx-elab` → `dnx-core` ΔK interaction net.

pub mod backend;
pub mod ir;
pub mod lower;
pub mod runtime;

use std::path::Path;

use oxc_allocator::Allocator;
use oxc_diagnostics::OxcDiagnostic;
use oxc_parser::Parser;
use oxc_semantic::SemanticBuilder;
use oxc_span::SourceType;
use oxc_transformer::{TransformOptions, Transformer};

use crate::ir::{CoreExpr, LowerError, ParseDiagnostic, Span};
use crate::lower::JsLowerer;

fn parse_diagnostics(diags: &[OxcDiagnostic]) -> Vec<ParseDiagnostic> {
    diags
        .iter()
        .map(|d| {
            let span = d
                .labels
                .as_ref()
                .and_then(|labels| labels.first())
                .map(|label| Span::new(label.offset(), label.offset() + label.len()));
            ParseDiagnostic {
                message: d.to_string(),
                span,
            }
        })
        .collect()
}

/// Largest delimiter/expression nesting accepted by the parser and lowerer.
/// Input that nests deeper is refused with a located error instead of
/// overflowing the stack (the production no-panic property).
pub(crate) const MAX_NESTING_DEPTH: usize = 512;

/// Stack reserve for the worker thread that parses, lowers and evaluates a
/// program. Sequential statements become nested `let` chains, so a valid
/// multi-hundred-statement program needs far more stack than the default.
const WORKER_STACK_BYTES: usize = 256 * 1024 * 1024;

/// Runs `f` on a worker thread with a large stack. A panic inside the worker
/// is turned into an error string instead of unwinding into the caller.
pub(crate) fn with_large_stack<T: Send>(f: impl FnOnce() -> T + Send) -> Result<T, String> {
    std::thread::scope(|scope| {
        let spawned = std::thread::Builder::new()
            .name("dnx-js".to_string())
            .stack_size(WORKER_STACK_BYTES)
            .spawn_scoped(scope, f);
        match spawned {
            Ok(handle) => handle
                .join()
                .map_err(|_| "internal error: dnx-js worker panicked".to_string()),
            Err(e) => Err(format!("could not start dnx-js worker thread: {e}")),
        }
    })
}

/// Rejects source that nests delimiters deeper than [`MAX_NESTING_DEPTH`]
/// before the recursive-descent parser can overflow its stack. Strings,
/// comments, template literals and regex literals are skipped so brackets in
/// them do not count.
pub(crate) fn check_source_nesting(source: &str) -> Result<(), LowerError> {
    let bytes = source.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    // Stack entries: b'(' b'[' b'{' for code brackets, b'`' for template text.
    let mut stack: Vec<u8> = Vec::new();
    // Last significant code byte: decides whether `/` starts a regex literal.
    let mut prev: u8 = b'\0';
    let regex_ok_after = |b: u8| -> bool {
        matches!(
            b,
            b'\0'
                | b'('
                | b'['
                | b'{'
                | b'}'
                | b','
                | b';'
                | b':'
                | b'?'
                | b'='
                | b'!'
                | b'&'
                | b'|'
                | b'+'
                | b'-'
                | b'*'
                | b'%'
                | b'~'
                | b'^'
                | b'<'
                | b'>'
                | b'\n'
        )
    };
    while i < n {
        let b = bytes[i];
        if stack.last() == Some(&b'`') {
            // Inside template text.
            match b {
                b'\\' => i += 2,
                b'`' => {
                    stack.pop();
                    prev = b')';
                    i += 1;
                }
                b'$' if i + 1 < n && bytes[i + 1] == b'{' => {
                    stack.push(b'{');
                    if stack.iter().filter(|c| **c != b'`').count() > MAX_NESTING_DEPTH {
                        return Err(LowerError::unsupported(
                            Span::new(i, i + 2),
                            format!(
                                "nesting depth exceeds the supported limit ({MAX_NESTING_DEPTH})"
                            ),
                        ));
                    }
                    prev = b'{';
                    i += 2;
                }
                _ => i += 1,
            }
            continue;
        }
        match b {
            b'/' if i + 1 < n && bytes[i + 1] == b'/' => {
                while i < n && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if i + 1 < n && bytes[i + 1] == b'*' => {
                i += 2;
                while i + 1 < n && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(n);
            }
            b'/' if regex_ok_after(prev) => {
                // Regex literal: skip escapes and a character class.
                i += 1;
                let mut in_class = false;
                while i < n {
                    match bytes[i] {
                        b'\\' => i += 2,
                        b'[' => {
                            in_class = true;
                            i += 1;
                        }
                        b']' => {
                            in_class = false;
                            i += 1;
                        }
                        b'/' if !in_class => {
                            i += 1;
                            break;
                        }
                        b'\n' => break,
                        _ => i += 1,
                    }
                }
                while i < n && bytes[i].is_ascii_alphabetic() {
                    i += 1;
                }
                prev = b')';
            }
            b'\'' | b'"' => {
                let quote = b;
                i += 1;
                while i < n {
                    match bytes[i] {
                        b'\\' => i += 2,
                        c if c == quote => {
                            i += 1;
                            break;
                        }
                        _ => i += 1,
                    }
                }
                prev = b'"';
            }
            b'`' => {
                stack.push(b'`');
                i += 1;
            }
            b'(' | b'[' | b'{' => {
                stack.push(b);
                if stack.iter().filter(|c| **c != b'`').count() > MAX_NESTING_DEPTH {
                    return Err(LowerError::unsupported(
                        Span::new(i, i + 1),
                        format!("nesting depth exceeds the supported limit ({MAX_NESTING_DEPTH})"),
                    ));
                }
                prev = b;
                i += 1;
            }
            b')' | b']' | b'}' => {
                let open = match b {
                    b')' => b'(',
                    b']' => b'[',
                    _ => b'{',
                };
                if stack.last() == Some(&open) {
                    stack.pop();
                }
                prev = b;
                i += 1;
            }
            b' ' | b'\t' | b'\r' => i += 1,
            _ => {
                prev = b;
                i += 1;
            }
        }
    }
    Ok(())
}

/// Parses JS or TypeScript source, strips TS types, runs scope/symbol analysis,
/// and lowers into the typed JS IR (`CoreExpr`).
pub fn compile_js_source(source: &str, filename: &str) -> Result<CoreExpr, LowerError> {
    check_source_nesting(source)?;
    match with_large_stack(|| compile_js_source_inner(source, filename)) {
        Ok(result) => result,
        Err(message) => Err(worker_error(message)),
    }
}

fn worker_error(message: String) -> LowerError {
    LowerError::ParseErrors(vec![ParseDiagnostic {
        message,
        span: None,
    }])
}

pub(crate) fn compile_js_source_inner(
    source: &str,
    filename: &str,
) -> Result<CoreExpr, LowerError> {
    let allocator = Allocator::default();
    let source_type = SourceType::from_path(Path::new(filename)).unwrap_or_default();

    let parsed = Parser::new(&allocator, source, source_type).parse();
    if !parsed.errors.is_empty() {
        return Err(LowerError::ParseErrors(parse_diagnostics(&parsed.errors)));
    }
    let mut program = parsed.program;

    let semantic_ret = SemanticBuilder::new().build(&program);
    if !semantic_ret.errors.is_empty() {
        return Err(LowerError::ParseErrors(parse_diagnostics(
            &semantic_ret.errors,
        )));
    }
    let (symbols, scopes) = semantic_ret.semantic.into_symbol_table_and_scope_tree();

    if source_type.is_typescript() {
        let transform_opts = TransformOptions::default();
        let transformed = Transformer::new(&allocator, Path::new(filename), &transform_opts)
            .build_with_symbols_and_scopes(symbols, scopes, &mut program);
        if !transformed.errors.is_empty() {
            return Err(LowerError::ParseErrors(parse_diagnostics(
                &transformed.errors,
            )));
        }
    }

    let clean = SemanticBuilder::new().build(&program);
    if !clean.errors.is_empty() {
        return Err(LowerError::ParseErrors(parse_diagnostics(&clean.errors)));
    }

    let lowerer = JsLowerer::new(&clean.semantic);
    lowerer.lower_program(&program)
}

/// Compiles JS/TS source directly to the shared dnx core AST.
pub fn compile_js_to_ast(
    source: &str,
    filename: &str,
) -> Result<dnx_ast::Ast<dnx_prim::prim::NixPrimVal, dnx_prim::prim::NixPrimFun>, LowerError> {
    check_source_nesting(source)?;
    match with_large_stack(|| compile_js_to_ast_inner(source, filename)) {
        Ok(result) => result,
        Err(message) => Err(worker_error(message)),
    }
}

pub(crate) fn compile_js_to_ast_inner(
    source: &str,
    filename: &str,
) -> Result<dnx_ast::Ast<dnx_prim::prim::NixPrimVal, dnx_prim::prim::NixPrimFun>, LowerError> {
    let core = compile_js_source_inner(source, filename)?;
    backend::lower_core_to_ast(&core)
}

/// Evaluates JS/TS source on the shared dnx ΔK Δ-Net engine.
pub fn eval_js_source(source: &str, filename: &str) -> dnx_lang::runtime::NixEvalResult {
    runtime::JsRuntime::pure().eval(source, filename)
}

/// Evaluates a JS/TS file on the shared dnx ΔK Δ-Net engine.
pub fn eval_js_file(path: &Path) -> dnx_lang::runtime::NixEvalResult {
    runtime::JsRuntime::pure().eval_file(path)
}

/// Formats an error with `file:line:column`, message and the offending source line.
pub fn render_error(source: &str, filename: &str, err: &LowerError) -> String {
    let Some(span) = err.span() else {
        return format!("{filename}: {}", err.message());
    };
    let start = span.start.min(source.len());
    let (line_no, col_no, line_text) = line_col(source, start);
    format!(
        "{filename}:{line_no}:{col_no}: {}\n  {line_text}",
        err.message()
    )
}

fn line_col(source: &str, byte_offset: usize) -> (usize, usize, &str) {
    let mut line = 1usize;
    let mut line_start = 0usize;
    for (idx, ch) in source.char_indices() {
        if idx >= byte_offset {
            break;
        }
        if ch == '\n' {
            line += 1;
            line_start = idx + 1;
        }
    }
    let line_end = source[line_start..]
        .find('\n')
        .map(|i| line_start + i)
        .unwrap_or(source.len());
    let col = source[line_start..byte_offset.min(line_end)]
        .chars()
        .count()
        + 1;
    (line, col, &source[line_start..line_end])
}
