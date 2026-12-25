use std::collections::BTreeMap;
use thiserror::Error;

/// Half-open byte span in the source file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl Span {
    pub fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Literal {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Exp,
    StrictEq,
    StrictNeq,
    LooseEq,
    LooseNeq,
    Lt,
    Lte,
    Gt,
    Gte,
    And,
    Or,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    UShr,
    In,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Pos,
    Not,
    BitNot,
    Typeof,
    Length,
}

/// Typed JavaScript/TypeScript IR consumed by the dnx Ast backend.
#[derive(Debug, Clone, PartialEq)]
pub enum CoreExpr {
    Lit(Literal),
    Var(String),
    Lam(String, Box<CoreExpr>),
    App(Box<CoreExpr>, Box<CoreExpr>),
    Let(String, Box<CoreExpr>, Box<CoreExpr>),
    Fix(Box<CoreExpr>), // Fixed-point combinator (Y / Z) for loops & recursion
    If(Box<CoreExpr>, Box<CoreExpr>, Box<CoreExpr>),
    BinOp(BinOp, Box<CoreExpr>, Box<CoreExpr>),
    UnaryOp(UnaryOp, Box<CoreExpr>),
    Record(BTreeMap<String, CoreExpr>), // Maps directly to Nix AttrSets / JS Objects
    FieldAccess(Box<CoreExpr>, String),
    Index(Box<CoreExpr>, Box<CoreExpr>), // Array / computed element access
    List(Vec<CoreExpr>),
    Effect(String, Vec<CoreExpr>), // Declared side-effect boundary (e.g., IO / fetch)
}

impl CoreExpr {
    pub fn lam(param: impl Into<String>, body: CoreExpr) -> Self {
        Self::Lam(param.into(), Box::new(body))
    }

    pub fn app(func: CoreExpr, arg: CoreExpr) -> Self {
        Self::App(Box::new(func), Box::new(arg))
    }

    pub fn let_in(name: impl Into<String>, val: CoreExpr, body: CoreExpr) -> Self {
        Self::Let(name.into(), Box::new(val), Box::new(body))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseDiagnostic {
    pub message: String,
    pub span: Option<Span>,
}

#[derive(Debug, Error)]
pub enum LowerError {
    #[error("parse errors: {}", format_parse_errors(.0))]
    ParseErrors(Vec<ParseDiagnostic>),
    #[error("unsupported JS construct: {message}")]
    Unsupported { message: String, span: Span },
    #[error("shared mutable object/array mutation is forbidden in pure mode: {message}")]
    ImpureMutation { message: String, span: Span },
}

fn format_parse_errors(errs: &[ParseDiagnostic]) -> String {
    errs.iter()
        .map(|e| e.message.as_str())
        .collect::<Vec<_>>()
        .join("; ")
}

impl LowerError {
    pub fn unsupported(span: Span, message: impl Into<String>) -> Self {
        Self::Unsupported {
            message: message.into(),
            span,
        }
    }

    pub fn mutation(span: Span, message: impl Into<String>) -> Self {
        Self::ImpureMutation {
            message: message.into(),
            span,
        }
    }

    pub fn span(&self) -> Option<Span> {
        match self {
            Self::ParseErrors(errs) => errs.iter().find_map(|e| e.span),
            Self::Unsupported { span, .. } | Self::ImpureMutation { span, .. } => Some(*span),
        }
    }

    pub fn message(&self) -> String {
        match self {
            Self::ParseErrors(errs) => format!("parse errors: {}", format_parse_errors(errs)),
            Self::Unsupported { message, .. } | Self::ImpureMutation { message, .. } => {
                message.clone()
            }
        }
    }
}
