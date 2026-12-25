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

/// Parses JS or TypeScript source, strips TS types, runs scope/symbol analysis,
/// and lowers into the typed JS IR (`CoreExpr`).
pub fn compile_js_source(source: &str, filename: &str) -> Result<CoreExpr, LowerError> {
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
    let core = compile_js_source(source, filename)?;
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
