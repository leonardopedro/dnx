//! JS/TS runtime on the shared dnx engine.
//!
//! `JsRuntime::eval` lowers JS/TS to `CoreExpr`, then to the shared
//! `dnx_ast::Ast<NixPrimVal, NixPrimFun>`, elaborates on `dnx-core`'s ΔK
//! interaction net and reads the result back as `NixEvalResult`.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use dnx_ast::Ast;
use dnx_core::prim::{PrimFunEntry, PrimImpl, PrimState, PrimValue};
use dnx_core::{
    force_whnf_with_prims, normalize_demand, Canonical, DnxError, LOPath, Net, NormalizeConfig,
    PortId, PortKind, Proper, SlotView, ΔK,
};
use dnx_elab::{alpha_rename, elaborate_with_prims, pass0, pass1, PrimCtx};
use dnx_lang::runtime::{NixEvalError, NixEvalResult};
use dnx_prim::prim::{nixprimfun_to_entry, nixprimval_to_value, NixPrimFun, NixPrimVal};

use crate::ir::LowerError;
use crate::{compile_js_to_ast, compile_js_to_ast_inner, render_error, with_large_stack};

type JsAst = Ast<NixPrimVal, NixPrimFun>;

/// Scott-encoded list prelude, shared with Nix/Python (`nil`, `cons`, `elemAt`).
const PRELUDE: &[(&str, &str)] = &[("nil", "c: n: n"), ("cons", "h: t: c: n: c h t")];

pub struct JsRuntime;

impl JsRuntime {
    pub fn pure() -> Self {
        JsRuntime
    }

    /// Compile JS/TS source to the shared dnx core AST.
    pub fn compile(&self, source: &str, filename: &str) -> Result<JsAst, LowerError> {
        compile_js_to_ast(source, filename)
    }

    fn prelude_defs() -> Result<HashMap<Arc<str>, JsAst>, LowerError> {
        let mut defs = HashMap::with_capacity(PRELUDE.len());
        for (name, src) in PRELUDE {
            let ast = dnx_lang::nix_to_expr(src).map_err(|e| {
                LowerError::ParseErrors(vec![crate::ir::ParseDiagnostic {
                    message: e.to_string(),
                    span: None,
                }])
            })?;
            defs.insert(Arc::from(*name), ast);
        }
        Ok(defs)
    }

    fn build_net(
        &self,
        source: &str,
        filename: &str,
    ) -> Result<(Net<Proper, ΔK>, PrimState, PortId), NixEvalResult> {
        let ast = crate::check_source_nesting(source)
            .and_then(|()| compile_js_to_ast_inner(source, filename))
            .map_err(|e| {
                NixEvalResult::Error(NixEvalError::Readback(render_error(source, filename, &e)))
            })?;
        let defs = Self::prelude_defs()
            .map_err(|e| NixEvalResult::Error(NixEvalError::Readback(e.to_string())))?;
        let ast =
            pass0(&defs, &ast).map_err(|e| NixEvalResult::Error(NixEvalError::Elaborate2(e)))?;
        let ast = alpha_rename(&ast);
        let r1 = pass1(&ast).map_err(|e| NixEvalResult::Error(NixEvalError::Elaborate2(e)))?;

        let mut prim_state = PrimState::default();
        let mut net = Net::<Proper, ΔK>::new(1 << 16);
        let mut env = HashMap::new();
        let (rp, _) = {
            let mut ctx = PrimCtx {
                state: &mut prim_state,
                to_fun: jsprimfun_to_entry,
                to_val: nixprimval_to_value,
            };
            elaborate_with_prims(
                &mut net,
                &mut ctx,
                0,
                &mut env,
                LOPath::root(),
                &ast,
                &r1.usage_levels,
            )
            .map_err(|e| NixEvalResult::Error(NixEvalError::Elaborate(e)))?
        };

        let root_port = if rp.port_kind() != PortKind::Principal {
            let rs = net
                .alloc_free(0)
                .map_err(|e| NixEvalResult::Error(NixEvalError::Elaborate(e)))?;
            net.connect(rp, rs, LOPath::root())
                .map_err(|e| NixEvalResult::Error(NixEvalError::Elaborate(e)))?;
            rs
        } else {
            rp
        };
        net.add_root(Arc::from("r"), root_port);
        Ok((net, prim_state, root_port))
    }

    /// Evaluate JS/TS source on the shared Δ-Net engine.
    pub fn eval(&self, source: &str, filename: &str) -> NixEvalResult {
        match with_large_stack(|| self.eval_inner(source, filename)) {
            Ok(result) => result,
            Err(message) => {
                NixEvalResult::Error(NixEvalError::Readback(format!("{filename}: {message}")))
            }
        }
    }

    fn eval_inner(&self, source: &str, filename: &str) -> NixEvalResult {
        let (mut net, mut prim_state, root_port) = match self.build_net(source, filename) {
            Ok(t) => t,
            Err(e) => return e,
        };
        let cfg = NormalizeConfig {
            max_steps: Some(50_000_000),
            max_agents: Some((1 << 16) - 16),
        };
        if let Err(e) = force_whnf_with_prims(&mut net, &mut prim_state, root_port, &cfg) {
            return NixEvalResult::Error(NixEvalError::Elaborate(e));
        }
        if let Some(r) = read_scalar_head(&net, &prim_state, root_port) {
            return r;
        }
        if let Some(PrimValue::List(xs)) =
            dnx_read::read_value(&mut net, &mut prim_state, root_port, &cfg, 0)
        {
            return NixEvalResult::List(xs);
        }
        let canonical = match normalize_demand(net, &mut prim_state, root_port, &cfg) {
            Ok((c, _)) => c,
            Err(e) => return NixEvalResult::Error(NixEvalError::Elaborate(e)),
        };
        readback_result(&canonical, &prim_state)
    }

    pub fn eval_file(&self, path: &Path) -> NixEvalResult {
        match std::fs::read_to_string(path) {
            Ok(source) => self.eval(&source, &path.display().to_string()),
            Err(e) => {
                NixEvalResult::Error(NixEvalError::Readback(format!("{}: {e}", path.display())))
            }
        }
    }
}

// ---- readback helpers (mirrors dnx-lang / dnx-pyparse) ----

fn is_prim_val(s: SlotView) -> bool {
    s.is_prim() && (s.tag & 1) == 0
}

/// Hidden attribute that marks an array record. Arrays and plain objects share
/// the attrset representation; the marker keeps an object with `length` and
/// numeric fields from being mistaken for an array.
pub(crate) const ARRAY_MARKER: &str = "\u{0}js_array";
pub(crate) const SPREAD_KEY: &str = "\u{0}js_spread";
pub(crate) const FROZEN_KEY: &str = "\u{0}js_frozen";
pub(crate) const SEALED_KEY: &str = "\u{0}js_sealed";
pub(crate) const NON_ENUM_KEY: &str = "\u{0}js_non_enum";
pub(crate) const NON_EXT_KEY: &str = "\u{0}js_non_ext";
pub(crate) const NON_WRITABLE_KEY: &str = "\u{0}js_non_writable";
pub(crate) const NON_CONFIG_KEY: &str = "\u{0}js_non_config";

fn is_internal_key(k: &str) -> bool {
    k == ARRAY_MARKER
        || k == SPREAD_KEY
        || k == FROZEN_KEY
        || k == SEALED_KEY
        || k == NON_ENUM_KEY
        || k == NON_EXT_KEY
        || k == NON_WRITABLE_KEY
        || k == NON_CONFIG_KEY
}

fn key_list_field(kvs: &[(Arc<str>, PrimValue)], field: &str) -> Vec<String> {
    kvs.iter()
        .find(|(k, _)| k.as_ref() == field)
        .and_then(|(_, v)| array_elements(v))
        .map(|elems| {
            elems
                .into_iter()
                .filter_map(|e| match e {
                    PrimValue::Str(s) => Some(s.to_string()),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default()
}

fn is_key_listed(kvs: &[(Arc<str>, PrimValue)], field: &str, key: &str) -> bool {
    key_list_field(kvs, field).iter().any(|k| k == key)
}

fn set_key_list_field(kvs: &mut Vec<(Arc<str>, PrimValue)>, field: &str, keys: Vec<String>) {
    kvs.retain(|(k, _)| k.as_ref() != field);
    if !keys.is_empty() {
        let list = make_array(
            keys.into_iter()
                .map(|k| PrimValue::Str(Arc::from(k.as_str())))
                .collect(),
        );
        kvs.push((Arc::from(field), list));
    }
}

fn non_enumerable_keys(kvs: &[(Arc<str>, PrimValue)]) -> Vec<String> {
    key_list_field(kvs, NON_ENUM_KEY)
}

fn is_non_enumerable(kvs: &[(Arc<str>, PrimValue)], key: &str) -> bool {
    is_key_listed(kvs, NON_ENUM_KEY, key)
}

fn is_non_writable(kvs: &[(Arc<str>, PrimValue)], key: &str) -> bool {
    is_key_listed(kvs, NON_WRITABLE_KEY, key)
}

fn is_non_configurable(kvs: &[(Arc<str>, PrimValue)], key: &str) -> bool {
    is_key_listed(kvs, NON_CONFIG_KEY, key)
}

fn is_non_extensible_obj(v: &PrimValue) -> bool {
    matches!(v, PrimValue::AttrSet(kvs)
        if has_marker(kvs, FROZEN_KEY)
            || has_marker(kvs, SEALED_KEY)
            || has_marker(kvs, NON_EXT_KEY))
}

fn add_marker(v: &PrimValue, marker: &str) -> PrimValue {
    match v {
        PrimValue::AttrSet(kvs) => {
            if has_marker(kvs, marker) {
                return v.clone();
            }
            let mut out = kvs.clone();
            out.push((Arc::from(marker), PrimValue::Bool(true)));
            PrimValue::AttrSet(out)
        }
        _ => v.clone(),
    }
}

fn has_marker(kvs: &[(Arc<str>, PrimValue)], marker: &str) -> bool {
    kvs.iter()
        .any(|(k, v)| k.as_ref() == marker && matches!(v, PrimValue::Bool(true)))
}

fn is_array_marked(kvs: &[(Arc<str>, PrimValue)]) -> bool {
    has_marker(kvs, ARRAY_MARKER)
}

fn is_frozen_obj(v: &PrimValue) -> bool {
    matches!(v, PrimValue::AttrSet(kvs) if has_marker(kvs, FROZEN_KEY))
}

fn is_sealed_obj(v: &PrimValue) -> bool {
    matches!(v, PrimValue::AttrSet(kvs)
        if has_marker(kvs, FROZEN_KEY) || has_marker(kvs, SEALED_KEY))
}

fn mark_object(v: &PrimValue, marker: &str) -> PrimValue {
    match v {
        PrimValue::AttrSet(kvs) => {
            let mut out: Vec<(Arc<str>, PrimValue)> = kvs
                .iter()
                .filter(|(k, _)| k.as_ref() != SEALED_KEY && k.as_ref() != FROZEN_KEY)
                .cloned()
                .collect();
            out.push((Arc::from(marker), PrimValue::Bool(true)));
            PrimValue::AttrSet(out)
        }
        _ => v.clone(),
    }
}

fn array_elements(v: &PrimValue) -> Option<Vec<PrimValue>> {
    let PrimValue::AttrSet(kvs) = v else {
        return None;
    };
    if !is_array_marked(kvs) {
        return None;
    }
    let n = kvs
        .iter()
        .find(|(k, _)| k.as_ref() == "length")
        .and_then(|(_, v)| match v {
            PrimValue::Int(n) if *n >= 0 => Some(*n as usize),
            _ => None,
        })?;
    let mut elems = Vec::with_capacity(n);
    for i in 0..n {
        let key = i.to_string();
        let (_, value) = kvs.iter().find(|(k, _)| k.as_ref() == key)?;
        elems.push(value.clone());
    }
    Some(elems)
}

fn prim_to_result(v: &PrimValue) -> Option<NixEvalResult> {
    if let Some(elems) = array_elements(v) {
        return Some(NixEvalResult::List(elems));
    }
    Some(match v {
        PrimValue::Int(n) => NixEvalResult::Int(*n),
        PrimValue::Float(f) => NixEvalResult::Float(*f),
        PrimValue::Str(s) => NixEvalResult::Str(s.clone()),
        PrimValue::Bool(b) => NixEvalResult::Bool(*b),
        PrimValue::Null => NixEvalResult::Null,
        PrimValue::List(xs) => NixEvalResult::List(xs.clone()),
        PrimValue::AttrSet(kvs) => NixEvalResult::AttrSet(kvs.clone()),
        _ => return None,
    })
}

fn read_scalar_head(net: &Net<Proper, ΔK>, ps: &PrimState, root: PortId) -> Option<NixEvalResult> {
    let s0 = net.slot_view(root);
    let hp = if s0.is_free() { net.peer(root) } else { root };
    if hp.is_null() || hp.is_eraser() {
        return None;
    }
    let s = net.slot_view(hp);
    if !is_prim_val(s) {
        return None;
    }
    prim_to_result(ps.vals.get(s.data as usize)?)
}

fn readback_result(net: &Net<Canonical, ΔK>, ps: &PrimState) -> NixEvalResult {
    use dnx_read::{psi_native, ReadbackResult};

    let root_slot = match net.roots().get("r").copied() {
        Some(p) => p,
        None => return NixEvalResult::Error(NixEvalError::Readback("no root".into())),
    };
    if root_slot.is_null() || root_slot.is_eraser() {
        return NixEvalResult::Error(NixEvalError::Readback("null root".into()));
    }
    let root_port = if net.slot_is_live(root_slot) && net.slot_view(root_slot).is_free() {
        net.peer(root_slot)
    } else {
        root_slot
    };
    if root_port.is_null() || root_port.is_eraser() {
        return NixEvalResult::Error(NixEvalError::Readback("null result".into()));
    }
    let s = net.slot_view(root_port);
    if is_prim_val(s) {
        match ps.vals.get(s.data as usize).and_then(prim_to_result) {
            Some(r) => r,
            None => NixEvalResult::Error(NixEvalError::Readback("unreadable prim".into())),
        }
    } else if s.is_prim() {
        NixEvalResult::Error(NixEvalError::Readback("unsaturated prim fun".into()))
    } else {
        match psi_native::<ΔK, NixPrimVal, NixPrimFun>(net) {
            ReadbackResult::Lambda(ast) => NixEvalResult::Lambda(ast),
            ReadbackResult::Partial(_) => {
                NixEvalResult::Error(NixEvalError::Readback("open term".into()))
            }
        }
    }
}

// ---- JS primitive table ----

fn jsprimfun_to_entry(f: &NixPrimFun) -> Option<PrimFunEntry> {
    let name = match f {
        NixPrimFun::Builtin(n) if n.starts_with("js_") => n.clone(),
        _ => return nixprimfun_to_entry(f),
    };
    let (arity, func): (u8, fn(&[PrimValue]) -> Result<PrimValue, DnxError>) = match name.as_ref() {
        "js_add" => (2, js_add),
        "js_sub" => (2, js_sub),
        "js_mul" => (2, js_mul),
        "js_div" => (2, js_div),
        "js_mod" => (2, js_mod),
        "js_exp" => (2, js_exp),
        "js_strict_eq" => (2, js_strict_eq),
        "js_strict_ne" => (2, js_strict_ne),
        "js_loose_eq" => (2, js_loose_eq),
        "js_loose_ne" => (2, js_loose_ne),
        "js_lt" => (2, js_lt),
        "js_le" => (2, js_le),
        "js_gt" => (2, js_gt),
        "js_ge" => (2, js_ge),
        "js_and" => (2, js_and),
        "js_or" => (2, js_or),
        "js_bit_and" => (2, js_bit_and),
        "js_bit_or" => (2, js_bit_or),
        "js_bit_xor" => (2, js_bit_xor),
        "js_bit_not" => (1, js_bit_not),
        "js_in" => (2, js_in),
        "js_shl" => (2, js_shl),
        "js_shr" => (2, js_shr),
        "js_ushr" => (2, js_ushr),
        "js_truthy" => (1, js_truthy),
        "js_neg" => (1, js_neg),
        "js_pos" => (1, js_pos),
        "js_not" => (1, js_not),
        "js_typeof" => (1, js_typeof),
        "js_typeof_field" => (2, js_typeof_field),
        "js_length" => (1, js_length),
        "js_field" => (2, js_field),
        "js_index" => (2, js_index),
        "js_to_string" => (1, js_to_string),
        "js_to_number" => (1, js_to_number),
        "js_inc" => (1, js_inc),
        "js_dec" => (1, js_dec),
        "js_array_push" => (2, js_array_push),
        "js_json_stringify" => (1, js_json_stringify),
        "js_json_stringify_args" => (1, js_json_stringify_args),
        "js_json_parse" => (1, js_json_parse),
        "js_method0" => (2, js_method0),
        "js_method1" => (3, js_method1),
        "js_method2" => (4, js_method2),
        "js_method_args" => (3, js_method_args),
        "js_object_keys" => (1, js_object_keys),
        "js_object_values" => (1, js_object_values),
        "js_object_entries" => (1, js_object_entries),
        "js_object_from_entries" => (1, js_object_from_entries),
        "js_object_is" => (2, js_object_is),
        "js_object_has_own" => (2, js_object_has_own),
        "js_object_assign" => (1, js_object_assign),
        "js_object_get_own_property_names" => (1, js_object_get_own_property_names),
        "js_object_freeze" => (1, js_object_freeze),
        "js_object_seal" => (1, js_object_seal),
        "js_object_is_frozen" => (1, js_object_is_frozen),
        "js_object_is_sealed" => (1, js_object_is_sealed),
        "js_object_define_property" => (3, js_object_define_property),
        "js_object_define_properties" => (2, js_object_define_properties),
        "js_object_get_own_property_descriptor" => (2, js_object_get_own_property_descriptor),
        "js_object_prevent_extensions" => (1, js_object_prevent_extensions),
        "js_object_is_extensible" => (1, js_object_is_extensible),
        "js_object_create" => (1, js_object_create),
        "js_object_delete" => (2, js_object_delete),
        "js_object_set" => (3, js_object_set),
        "js_array_is_array" => (1, js_array_is_array),
        "js_array_of" => (1, js_array_of),
        "js_array_construct" => (1, js_array_construct),
        "js_array_from" => (1, js_array_from),
        "js_array_build" => (1, js_array_build),
        "js_object_build" => (1, js_object_build),
        "js_number_is_nan" => (1, js_number_is_nan),
        "js_number_is_finite" => (1, js_number_is_finite),
        "js_number_is_integer" => (1, js_number_is_integer),
        "js_number_is_safe_integer" => (1, js_number_is_safe_integer),
        "js_string_from_char_codes" => (1, js_string_from_char_codes),
        "js_string_from_code_points" => (1, js_string_from_code_points),
        "js_math_cbrt" => (1, js_math_cbrt),
        "js_math_log2" => (1, js_math_log2),
        "js_math_log10" => (1, js_math_log10),
        "js_math_asin" => (1, js_math_asin),
        "js_math_acos" => (1, js_math_acos),
        "js_math_atan" => (1, js_math_atan),
        "js_math_log1p" => (1, js_math_log1p),
        "js_math_expm1" => (1, js_math_expm1),
        "js_math_sinh" => (1, js_math_sinh),
        "js_math_cosh" => (1, js_math_cosh),
        "js_math_tanh" => (1, js_math_tanh),
        "js_math_asinh" => (1, js_math_asinh),
        "js_math_acosh" => (1, js_math_acosh),
        "js_math_atanh" => (1, js_math_atanh),
        "js_math_atan2" => (2, js_math_atan2),
        "js_math_imul" => (2, js_math_imul),
        "js_math_clz32" => (1, js_math_clz32),
        "js_math_fround" => (1, js_math_fround),
        "js_math_hypot" => (2, js_math_hypot),
        "js_math_hypot_args" => (1, js_math_hypot_args),
        "js_parse_int" => (1, js_parse_int),
        "js_parse_int_radix" => (2, js_parse_int_radix),
        "js_parse_float" => (1, js_parse_float),
        "js_is_nan" => (1, js_is_nan),
        "js_is_finite" => (1, js_is_finite),
        "js_encode_uri_component" => (1, js_encode_uri_component),
        "js_encode_uri" => (1, js_encode_uri),
        "js_decode_uri_component" => (1, js_decode_uri_component),
        "js_decode_uri" => (1, js_decode_uri),
        "js_math_max" => (2, js_math_max),
        "js_math_min" => (2, js_math_min),
        "js_math_pow" => (2, js_math_pow),
        "js_math_random" => (1, js_math_random),
        "js_math_abs" => (1, js_math_abs),
        "js_math_floor" => (1, js_math_floor),
        "js_math_ceil" => (1, js_math_ceil),
        "js_math_round" => (1, js_math_round),
        "js_math_trunc" => (1, js_math_trunc),
        "js_math_sqrt" => (1, js_math_sqrt),
        "js_math_sign" => (1, js_math_sign),
        "js_math_sin" => (1, js_math_sin),
        "js_math_cos" => (1, js_math_cos),
        "js_math_tan" => (1, js_math_tan),
        "js_math_log" => (1, js_math_log),
        "js_math_exp" => (1, js_math_exp),
        _ => return None,
    };
    Some(PrimFunEntry {
        name,
        arity_remaining: arity,
        captured: vec![],
        impl_: PrimImpl::Pure(func),
    })
}

fn err(msg: &str) -> DnxError {
    DnxError::PrimError(Arc::from(msg))
}

fn as_number(v: &PrimValue) -> Option<f64> {
    match v {
        PrimValue::Int(n) => Some(*n as f64),
        PrimValue::Float(f) => Some(*f),
        _ => None,
    }
}

fn number_val(n: f64) -> PrimValue {
    if n.is_finite()
        && n.fract() == 0.0
        && n >= (i64::MIN as f64)
        && n < (i64::MAX as f64)
        && !(n == 0.0 && n.is_sign_negative())
    {
        PrimValue::Int(n as i64)
    } else {
        PrimValue::Float(n)
    }
}

/// Formats a number as JavaScript `Number::toString` does: shortest round-trip
/// digits, fixed notation for `1e-6 <= |x| < 1e21`, exponent notation otherwise.
pub fn js_number_to_string(x: f64) -> String {
    if x.is_nan() {
        return "NaN".to_string();
    }
    if x == f64::INFINITY {
        return "Infinity".to_string();
    }
    if x == f64::NEG_INFINITY {
        return "-Infinity".to_string();
    }
    if x == 0.0 {
        return "0".to_string();
    }
    let neg = x.is_sign_negative();
    let sci = format!("{:e}", x.abs());
    let (mant, exp_part) = sci.split_once('e').expect("scientific format has exponent");
    let exp: i32 = exp_part.parse().unwrap_or(0);
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let body = if (-6..21).contains(&exp) {
        if exp >= 0 {
            let e = exp as usize;
            if digits.len() > e + 1 {
                format!("{}.{}", &digits[..=e], &digits[e + 1..])
            } else {
                let mut s = digits.clone();
                while s.len() < e + 1 {
                    s.push('0');
                }
                s
            }
        } else {
            let zeros = (-exp - 1) as usize;
            format!("0.{}{}", "0".repeat(zeros), digits)
        }
    } else {
        let m = if digits.len() > 1 {
            format!("{}.{}", &digits[..1], &digits[1..])
        } else {
            digits.clone()
        };
        let sign = if exp >= 0 { "+" } else { "-" };
        format!("{m}e{sign}{}", exp.abs())
    };
    if neg {
        format!("-{body}")
    } else {
        body
    }
}

fn array_element_string(v: &PrimValue) -> String {
    match v {
        PrimValue::Null => String::new(),
        _ => js_string(v),
    }
}

fn js_string(v: &PrimValue) -> String {
    match v {
        PrimValue::Int(n) => n.to_string(),
        PrimValue::Float(f) => js_number_to_string(*f),
        PrimValue::Str(s) => s.to_string(),
        PrimValue::AttrSet(_) => {
            if let Some(elems) = array_elements(v) {
                elems
                    .iter()
                    .map(array_element_string)
                    .collect::<Vec<_>>()
                    .join(",")
            } else {
                "[object Object]".into()
            }
        }
        PrimValue::List(xs) => xs
            .iter()
            .map(array_element_string)
            .collect::<Vec<_>>()
            .join(","),
        PrimValue::Bool(b) => b.to_string(),
        PrimValue::Null => "null".into(),
        PrimValue::Path(p) => p.to_string(),
        PrimValue::Closure(_) | PrimValue::Lambda => "function".into(),
    }
}

fn js_add(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a, b] => {
            let primitive_number = |v: &PrimValue| {
                matches!(
                    v,
                    PrimValue::Int(_) | PrimValue::Float(_) | PrimValue::Bool(_) | PrimValue::Null
                )
            };
            if primitive_number(a) && primitive_number(b) {
                return Ok(number_val(to_number(a) + to_number(b)));
            }
            let mut s = js_string(a);
            s.push_str(&js_string(b));
            Ok(make_str(s))
        }
        _ => Err(err("js_add: expected two arguments")),
    }
}

fn numeric_binop(args: &[PrimValue], op: impl Fn(f64, f64) -> f64) -> Result<PrimValue, DnxError> {
    match args {
        [a, b] => Ok(number_val(op(to_number(a), to_number(b)))),
        _ => Err(err("js numeric operator: expected two arguments")),
    }
}

fn js_sub(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    numeric_binop(args, |a, b| a - b)
}

fn js_mul(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    numeric_binop(args, |a, b| a * b)
}

fn js_div(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    numeric_binop(args, |a, b| a / b)
}

fn js_mod(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    numeric_binop(args, |a, b| a % b)
}

fn js_exp(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a, b] => Ok(number_val(js_pow(to_number(a), to_number(b)))),
        _ => Err(err("js_exp: expected two arguments")),
    }
}

fn js_pow(base: f64, exp: f64) -> f64 {
    if exp.is_nan() {
        return f64::NAN;
    }
    if exp == 0.0 {
        return 1.0;
    }
    if base.is_nan() {
        return f64::NAN;
    }
    if (base == 1.0 || base == -1.0) && exp.is_infinite() {
        return f64::NAN;
    }
    let odd_integer = |e: f64| e.is_finite() && e.fract() == 0.0 && e.abs() % 2.0 == 1.0;
    if base == 0.0 {
        let neg = base.is_sign_negative();
        if exp > 0.0 {
            return if neg && odd_integer(exp) { -0.0 } else { 0.0 };
        }
        return if neg && odd_integer(exp) {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if base.is_infinite() {
        let neg = base.is_sign_negative();
        if exp > 0.0 {
            return if neg && odd_integer(exp) {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        return if neg && odd_integer(exp) { -0.0 } else { 0.0 };
    }
    base.powf(exp)
}

fn js_strict_eq_values(a: &PrimValue, b: &PrimValue) -> bool {
    match (a, b) {
        (PrimValue::Int(_) | PrimValue::Float(_), PrimValue::Int(_) | PrimValue::Float(_)) => {
            match (as_number(a), as_number(b)) {
                (Some(x), Some(y)) => x == y,
                _ => false,
            }
        }
        (PrimValue::Str(x), PrimValue::Str(y)) => x == y,
        (PrimValue::Bool(x), PrimValue::Bool(y)) => x == y,
        (PrimValue::Null, PrimValue::Null) => true,
        (PrimValue::List(x), PrimValue::List(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(a, b)| js_strict_eq_values(a, b))
        }
        (PrimValue::AttrSet(x), PrimValue::AttrSet(y)) => {
            x.len() == y.len()
                && x.iter()
                    .zip(y)
                    .all(|((ka, va), (kb, vb))| ka == kb && js_strict_eq_values(va, vb))
        }
        _ => false,
    }
}

fn same_value_zero(a: &PrimValue, b: &PrimValue) -> bool {
    if let (Some(x), Some(y)) = (as_number(a), as_number(b)) {
        return x == y || (x.is_nan() && y.is_nan());
    }
    js_strict_eq_values(a, b)
}

fn loose_eq_values(a: &PrimValue, b: &PrimValue) -> bool {
    if js_strict_eq_values(a, b) {
        return true;
    }
    match (a, b) {
        (PrimValue::Null, _) | (_, PrimValue::Null) => false,
        (PrimValue::Bool(x), other) => {
            loose_eq_values(&PrimValue::Int(if *x { 1 } else { 0 }), other)
        }
        (other, PrimValue::Bool(y)) => {
            loose_eq_values(other, &PrimValue::Int(if *y { 1 } else { 0 }))
        }
        (PrimValue::Int(_) | PrimValue::Float(_), PrimValue::Str(s))
        | (PrimValue::Str(s), PrimValue::Int(_) | PrimValue::Float(_)) => {
            let num = if matches!(a, PrimValue::Str(_)) {
                to_number(b)
            } else {
                to_number(a)
            };
            num == parse_js_number_string(s)
        }
        (
            PrimValue::AttrSet(_) | PrimValue::List(_),
            PrimValue::Int(_) | PrimValue::Float(_) | PrimValue::Str(_),
        )
        | (
            PrimValue::Int(_) | PrimValue::Float(_) | PrimValue::Str(_),
            PrimValue::AttrSet(_) | PrimValue::List(_),
        ) => {
            // ToPrimitive on an array/object joins its elements (or gives
            // `[object Object]`), then the primitive comparison continues.
            let left = to_primitive_cmp(a);
            let right = to_primitive_cmp(b);
            loose_eq_values(&left, &right)
        }
        _ => false,
    }
}

fn js_strict_eq(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a, b] => Ok(PrimValue::Bool(js_strict_eq_values(a, b))),
        _ => Err(err("js_strict_eq: expected two arguments")),
    }
}

fn js_strict_ne(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match js_strict_eq(args)? {
        PrimValue::Bool(b) => Ok(PrimValue::Bool(!b)),
        _ => Err(err("js_strict_ne: expected two arguments")),
    }
}

fn js_loose_eq(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a, b] => Ok(PrimValue::Bool(loose_eq_values(a, b))),
        _ => Err(err("js_loose_eq: expected two arguments")),
    }
}

fn js_loose_ne(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match js_loose_eq(args)? {
        PrimValue::Bool(b) => Ok(PrimValue::Bool(!b)),
        _ => Err(err("js_loose_ne: expected two arguments")),
    }
}

fn to_primitive_cmp(v: &PrimValue) -> PrimValue {
    match v {
        PrimValue::AttrSet(_) | PrimValue::List(_) => {
            PrimValue::Str(Arc::from(js_string(v).as_str()))
        }
        PrimValue::Path(p) => PrimValue::Str(Arc::from(p.to_string().as_str())),
        other => other.clone(),
    }
}

/// Compares two strings by UTF-16 code units, as ECMAScript relational
/// operators do (not by Unicode scalar value).
fn compare_utf16(x: &str, y: &str) -> std::cmp::Ordering {
    let mut a = x.encode_utf16();
    let mut b = y.encode_utf16();
    loop {
        match (a.next(), b.next()) {
            (Some(u), Some(v)) => match u.cmp(&v) {
                std::cmp::Ordering::Equal => continue,
                ord => return ord,
            },
            (Some(_), None) => return std::cmp::Ordering::Greater,
            (None, Some(_)) => return std::cmp::Ordering::Less,
            (None, None) => return std::cmp::Ordering::Equal,
        }
    }
}

fn compare_values(a: &PrimValue, b: &PrimValue) -> Option<std::cmp::Ordering> {
    let a = to_primitive_cmp(a);
    let b = to_primitive_cmp(b);
    match (&a, &b) {
        (PrimValue::Str(x), PrimValue::Str(y)) => Some(compare_utf16(x, y)),
        _ => to_number(&a).partial_cmp(&to_number(&b)),
    }
}

fn relop(
    args: &[PrimValue],
    test: impl Fn(std::cmp::Ordering) -> bool,
) -> Result<PrimValue, DnxError> {
    match args {
        [a, b] => Ok(PrimValue::Bool(
            compare_values(a, b).map(test).unwrap_or(false),
        )),
        _ => Err(err("js comparison: expected two arguments")),
    }
}

fn js_lt(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    relop(args, |o| o == std::cmp::Ordering::Less)
}

fn js_le(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    relop(args, |o| o != std::cmp::Ordering::Greater)
}

fn js_gt(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    relop(args, |o| o == std::cmp::Ordering::Greater)
}

fn js_ge(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    relop(args, |o| o != std::cmp::Ordering::Less)
}

fn truthy(v: &PrimValue) -> bool {
    match v {
        PrimValue::Bool(b) => *b,
        PrimValue::Null => false,
        PrimValue::Int(n) => *n != 0,
        PrimValue::Float(f) => *f != 0.0 && !f.is_nan(),
        PrimValue::Str(s) => !s.is_empty(),
        _ => true,
    }
}

fn js_truthy(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a] => Ok(PrimValue::Bool(truthy(a))),
        _ => Err(err("js_truthy: expected one argument")),
    }
}

fn js_not(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a] => Ok(PrimValue::Bool(!truthy(a))),
        _ => Err(err("js_not: expected one argument")),
    }
}

fn js_and(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a, b] => Ok(PrimValue::Bool(truthy(a) && truthy(b))),
        _ => Err(err("js_and: expected two arguments")),
    }
}

fn js_or(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a, b] => Ok(PrimValue::Bool(truthy(a) || truthy(b))),
        _ => Err(err("js_or: expected two arguments")),
    }
}

fn js_typeof(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    let name = match args {
        [v] => match v {
            PrimValue::Null => "object",
            PrimValue::Bool(_) => "boolean",
            PrimValue::Int(_) | PrimValue::Float(_) => "number",
            PrimValue::Str(_) => "string",
            PrimValue::List(_) | PrimValue::AttrSet(_) => "object",
            PrimValue::Closure(_) | PrimValue::Lambda => "function",
            PrimValue::Path(_) => "string",
        },
        _ => return Err(err("js_typeof: expected one argument")),
    };
    Ok(PrimValue::Str(Arc::from(name)))
}

/// `typeof obj[key]` for a static property read: a missing own property is
/// `"undefined"` (the shared null value cannot distinguish it from `null`).
fn js_typeof_field(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [obj, key] => {
            let key = match key {
                PrimValue::Str(name) => name.clone(),
                other => Arc::from(js_string(other)),
            };
            let value = match obj {
                PrimValue::AttrSet(kvs) => kvs
                    .iter()
                    .find(|(k, _)| k.as_ref() == key.as_ref())
                    .map(|(_, v)| v.clone()),
                PrimValue::List(xs) => {
                    if key.as_ref() == "length" {
                        Some(PrimValue::Int(xs.len() as i64))
                    } else {
                        canonical_index(key.as_ref()).and_then(|i| xs.get(i).cloned())
                    }
                }
                PrimValue::Str(s) => {
                    if key.as_ref() == "length" {
                        Some(PrimValue::Int(s.encode_utf16().count() as i64))
                    } else {
                        None
                    }
                }
                PrimValue::Null => {
                    return Err(err(
                        "js_typeof_field: cannot read property of null or undefined",
                    ))
                }
                _ => None,
            };
            match value {
                Some(v) => js_typeof(&[v]),
                None => Ok(PrimValue::Str(Arc::from("undefined"))),
            }
        }
        _ => Err(err("js_typeof_field: expected two arguments")),
    }
}

fn js_length(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [PrimValue::Str(s)] => Ok(PrimValue::Int(s.encode_utf16().count() as i64)),
        [PrimValue::List(xs)] => Ok(PrimValue::Int(xs.len() as i64)),
        [PrimValue::AttrSet(kvs)] => Ok(kvs
            .iter()
            .find(|(k, _)| k.as_ref() == "length")
            .map(|(_, v)| v.clone())
            .unwrap_or(PrimValue::Null)),
        [PrimValue::Null] => Err(err("js_length: cannot read length of null or undefined")),
        [PrimValue::Bool(_)]
        | [PrimValue::Int(_)]
        | [PrimValue::Float(_)]
        | [PrimValue::Closure(_)]
        | [PrimValue::Lambda]
        | [PrimValue::Path(_)] => Ok(PrimValue::Null),
        _ => Err(err("js_length: expected one argument")),
    }
}

/// Static property read. Missing own properties read as `undefined` (Null),
/// matching JavaScript; reading through null/undefined is an error.
fn js_field(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [obj, key] => {
            let key = match key {
                PrimValue::Str(name) => name.clone(),
                other => Arc::from(js_string(other)),
            };
            match obj {
                PrimValue::AttrSet(kvs) => Ok(kvs
                    .iter()
                    .find(|(k, _)| k.as_ref() == key.as_ref())
                    .map(|(_, v)| v.clone())
                    .unwrap_or(PrimValue::Null)),
                PrimValue::List(xs) => {
                    if key.as_ref() == "length" {
                        Ok(PrimValue::Int(xs.len() as i64))
                    } else {
                        Ok(canonical_index(key.as_ref())
                            .and_then(|i| xs.get(i).cloned())
                            .unwrap_or(PrimValue::Null))
                    }
                }
                PrimValue::Str(s) => {
                    if key.as_ref() == "length" {
                        Ok(PrimValue::Int(s.encode_utf16().count() as i64))
                    } else {
                        Ok(PrimValue::Null)
                    }
                }
                PrimValue::Null => Err(err("js_field: cannot read property of null or undefined")),
                _ => Ok(PrimValue::Null),
            }
        }
        _ => Err(err("js_field: expected two arguments")),
    }
}

/// Returns the index for a canonical array-index property name (`"0"`, `"1"`, …).
fn canonical_index(key: &str) -> Option<usize> {
    if key == "0" {
        return Some(0);
    }
    if key.is_empty() || key.starts_with('0') || !key.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    key.parse::<usize>().ok()
}

fn js_index(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [obj, idx] => match idx {
            PrimValue::Str(key) => match obj {
                PrimValue::AttrSet(kvs) => Ok(kvs
                    .iter()
                    .find(|(k, _)| k.as_ref() == key.as_ref())
                    .map(|(_, v)| v.clone())
                    .unwrap_or(PrimValue::Null)),
                PrimValue::List(xs) => match canonical_index(key) {
                    Some(i) => Ok(xs.get(i).cloned().unwrap_or(PrimValue::Null)),
                    None => Ok(PrimValue::Null),
                },
                PrimValue::Str(s) => {
                    if key.as_ref() == "length" {
                        return Ok(PrimValue::Int(s.encode_utf16().count() as i64));
                    }
                    let units: Vec<u16> = s.encode_utf16().collect();
                    match canonical_index(key).and_then(|i| units.get(i).copied()) {
                        Some(u) => Ok(make_str(units_string(&[u]))),
                        None => Ok(PrimValue::Null),
                    }
                }
                _ => Err(err("js_index: value is not indexable")),
            },
            _ => {
                let n = to_number(idx);
                if !n.is_finite() || n < 0.0 || n > usize::MAX as f64 {
                    return Ok(PrimValue::Null);
                }
                let i = n.trunc() as usize;
                match obj {
                    PrimValue::AttrSet(kvs) => {
                        if let Some(elems) = array_elements(obj) {
                            Ok(elems.get(i).cloned().unwrap_or(PrimValue::Null))
                        } else {
                            let key = i.to_string();
                            Ok(kvs
                                .iter()
                                .find(|(k, _)| k.as_ref() == key)
                                .map(|(_, v)| v.clone())
                                .unwrap_or(PrimValue::Null))
                        }
                    }
                    PrimValue::List(xs) => Ok(xs.get(i).cloned().unwrap_or(PrimValue::Null)),
                    PrimValue::Str(s) => {
                        let units: Vec<u16> = s.encode_utf16().collect();
                        match units.get(i) {
                            Some(u) => Ok(make_str(units_string(&[*u]))),
                            None => Ok(PrimValue::Null),
                        }
                    }
                    _ => Err(err("js_index: value is not indexable")),
                }
            }
        },
        _ => Err(err("js_index: expected two arguments")),
    }
}

fn js_to_string(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a] => Ok(PrimValue::Str(Arc::from(js_string(a)))),
        _ => Err(err("js_to_string: expected one argument")),
    }
}

fn is_js_space(c: char) -> bool {
    matches!(
        c,
        '\u{0009}'..='\u{000D}'
            | '\u{0020}'
            | '\u{00A0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200A}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202F}'
            | '\u{205F}'
            | '\u{3000}'
            | '\u{FEFF}'
    )
}

fn js_trim(s: &str) -> &str {
    s.trim_matches(is_js_space)
}

fn js_trim_start(s: &str) -> &str {
    s.trim_start_matches(is_js_space)
}

fn js_trim_end(s: &str) -> &str {
    s.trim_end_matches(is_js_space)
}

fn parse_radix_number(rest: &str, radix: u32) -> f64 {
    if rest.is_empty() {
        return f64::NAN;
    }
    let mut value = 0.0f64;
    for c in rest.chars() {
        let Some(d) = c.to_digit(radix) else {
            return f64::NAN;
        };
        value = value * radix as f64 + d as f64;
    }
    value
}

/// Parses a string the way ECMAScript `ToNumber` does (`Number("…")`).
/// True when the text is an unsigned decimal number literal (digits, optional
/// fraction and exponent). This excludes Rust-only words such as `inf` and
/// `nan`, while still accepting decimal overflow (`1e999`) that parses to
/// infinity in ECMAScript `ToNumber`.
fn is_decimal_number_syntax(t: &str) -> bool {
    let bytes = t.as_bytes();
    let mut i = 0;
    let mut digits = false;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
        digits = true;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
            digits = true;
        }
    }
    if !digits {
        return false;
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let exp_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_start {
            return false;
        }
    }
    i == bytes.len()
}

fn parse_js_number_string(s: &str) -> f64 {
    let t = js_trim(s);
    if t.is_empty() {
        return 0.0;
    }
    if let Some(rest) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        return parse_radix_number(rest, 16);
    }
    if let Some(rest) = t.strip_prefix("0b").or_else(|| t.strip_prefix("0B")) {
        return parse_radix_number(rest, 2);
    }
    if let Some(rest) = t.strip_prefix("0o").or_else(|| t.strip_prefix("0O")) {
        return parse_radix_number(rest, 8);
    }
    match t {
        "Infinity" | "+Infinity" => return f64::INFINITY,
        "-Infinity" => return f64::NEG_INFINITY,
        _ => {}
    }
    let unsigned = t
        .strip_prefix('+')
        .or_else(|| t.strip_prefix('-'))
        .unwrap_or(t);
    if !is_decimal_number_syntax(unsigned) {
        return f64::NAN;
    }
    t.parse::<f64>().unwrap_or(f64::NAN)
}

fn to_number(v: &PrimValue) -> f64 {
    match v {
        PrimValue::Int(n) => *n as f64,
        PrimValue::Float(f) => *f,
        PrimValue::Bool(b) => {
            if *b {
                1.0
            } else {
                0.0
            }
        }
        PrimValue::Null => 0.0,
        PrimValue::Str(s) => parse_js_number_string(s),
        PrimValue::AttrSet(_) | PrimValue::List(_) => parse_js_number_string(&js_string(v)),
        _ => f64::NAN,
    }
}

fn js_inc(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a] => Ok(number_val(to_number(a) + 1.0)),
        _ => Err(err("js_inc: expected one argument")),
    }
}

fn js_dec(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a] => Ok(number_val(to_number(a) - 1.0)),
        _ => Err(err("js_dec: expected one argument")),
    }
}

fn js_to_number(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a] => Ok(number_val(to_number(a))),
        _ => Err(err("js_to_number: expected one argument")),
    }
}

fn make_array(elems: Vec<PrimValue>) -> PrimValue {
    let len = elems.len() as i64;
    let mut kvs: Vec<(Arc<str>, PrimValue)> = elems
        .into_iter()
        .enumerate()
        .map(|(i, v)| (Arc::from(i.to_string().as_str()), v))
        .collect();
    kvs.push((Arc::from("length"), PrimValue::Int(len)));
    kvs.push((Arc::from(ARRAY_MARKER), PrimValue::Bool(true)));
    PrimValue::AttrSet(kvs)
}

fn js_array_push(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [arr, elem] => {
            let mut elems =
                array_elements(arr).ok_or_else(|| err("push: value is not an array"))?;
            if is_non_extensible_obj(arr) {
                return Err(err("Cannot add property, object is not extensible"));
            }
            elems.push(elem.clone());
            Ok(make_array(elems))
        }
        _ => Err(err("js_array_push: expected two arguments")),
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_stringify_value(v: &PrimValue, out: &mut String, keys: Option<&[String]>) {
    match v {
        PrimValue::Null => out.push_str("null"),
        PrimValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        PrimValue::Int(n) => out.push_str(&n.to_string()),
        PrimValue::Float(f) => {
            if f.is_finite() {
                out.push_str(&js_number_to_string(*f));
            } else {
                out.push_str("null");
            }
        }
        PrimValue::Str(s) => out.push_str(&json_escape(s)),
        PrimValue::List(xs) => {
            out.push('[');
            for (i, x) in xs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                json_stringify_value(x, out, keys);
            }
            out.push(']');
        }
        PrimValue::AttrSet(kvs) => {
            if let Some(elems) = array_elements(v) {
                out.push('[');
                for (i, x) in elems.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    json_stringify_value(x, out, keys);
                }
                out.push(']');
            } else {
                out.push('{');
                let mut first = true;
                match keys {
                    Some(keys) => {
                        for key in keys {
                            let Some((_, val)) =
                                kvs.iter().find(|(k, _)| k.as_ref() == key.as_str())
                            else {
                                continue;
                            };
                            if !first {
                                out.push(',');
                            }
                            first = false;
                            out.push_str(&json_escape(key));
                            out.push(':');
                            json_stringify_value(val, out, Some(keys));
                        }
                    }
                    None => {
                        for (k, val) in kvs {
                            if is_internal_key(k) || is_non_enumerable(kvs, k.as_ref()) {
                                continue;
                            }
                            if !first {
                                out.push(',');
                            }
                            first = false;
                            out.push_str(&json_escape(k));
                            out.push(':');
                            json_stringify_value(val, out, None);
                        }
                    }
                }
                out.push('}');
            }
        }
        PrimValue::Path(p) => out.push_str(&json_escape(&p.to_string())),
        PrimValue::Closure(_) | PrimValue::Lambda => out.push_str("null"),
    }
}

fn json_stringify_pretty(
    v: &PrimValue,
    out: &mut String,
    gap: &str,
    depth: usize,
    keys: Option<&[String]>,
) {
    if gap.is_empty() {
        json_stringify_value(v, out, keys);
        return;
    }
    match v {
        PrimValue::AttrSet(kvs) => {
            if let Some(elems) = array_elements(v) {
                if elems.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push_str("[\n");
                for (i, x) in elems.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    out.push_str(&gap.repeat(depth + 1));
                    json_stringify_pretty(x, out, gap, depth + 1, keys);
                }
                out.push('\n');
                out.push_str(&gap.repeat(depth));
                out.push(']');
            } else {
                let mut props: Vec<(&Arc<str>, &PrimValue)> = Vec::new();
                match keys {
                    Some(keys) => {
                        for key in keys {
                            if let Some((k, val)) =
                                kvs.iter().find(|(k, _)| k.as_ref() == key.as_str())
                            {
                                props.push((k, val));
                            }
                        }
                    }
                    None => {
                        for (k, val) in kvs {
                            if !is_internal_key(k) && !is_non_enumerable(kvs, k.as_ref()) {
                                props.push((k, val));
                            }
                        }
                    }
                }
                if props.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push_str("{\n");
                for (i, (k, val)) in props.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    out.push_str(&gap.repeat(depth + 1));
                    out.push_str(&json_escape(k));
                    out.push_str(": ");
                    json_stringify_pretty(val, out, gap, depth + 1, keys);
                }
                out.push('\n');
                out.push_str(&gap.repeat(depth));
                out.push('}');
            }
        }
        PrimValue::List(xs) => {
            if xs.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push_str("[\n");
            for (i, x) in xs.iter().enumerate() {
                if i > 0 {
                    out.push_str(",\n");
                }
                out.push_str(&gap.repeat(depth + 1));
                json_stringify_pretty(x, out, gap, depth + 1, keys);
            }
            out.push('\n');
            out.push_str(&gap.repeat(depth));
            out.push(']');
        }
        _ => json_stringify_value(v, out, keys),
    }
}

fn json_replacer_keys(replacer: Option<&PrimValue>) -> Option<Vec<String>> {
    let elems = array_elements(replacer?)?;
    let mut keys: Vec<String> = Vec::new();
    for e in elems {
        let key = match e {
            PrimValue::Str(s) => s.to_string(),
            PrimValue::Int(n) => n.to_string(),
            PrimValue::Float(f) => js_number_to_string(f),
            _ => continue,
        };
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    Some(keys)
}

fn json_stringify_gap(space: Option<&PrimValue>) -> String {
    match space {
        Some(PrimValue::Str(s)) => {
            let units: Vec<u16> = s.encode_utf16().take(10).collect();
            units_string(&units)
        }
        Some(PrimValue::Int(n)) => json_number_gap(*n as f64),
        Some(PrimValue::Float(f)) => json_number_gap(*f),
        _ => String::new(),
    }
}

fn json_number_gap(n: f64) -> String {
    if n.is_nan() || n <= 0.0 {
        return String::new();
    }
    let count = if n.is_infinite() || n >= 10.0 {
        10
    } else {
        n.trunc() as usize
    };
    " ".repeat(count)
}

fn js_json_stringify(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => {
            let mut out = String::new();
            json_stringify_value(v, &mut out, None);
            Ok(PrimValue::Str(Arc::from(out.as_str())))
        }
        _ => Err(err("js_json_stringify: expected one argument")),
    }
}

fn js_json_stringify_args(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [list] => {
            let items = array_elements(list)
                .ok_or_else(|| err("JSON.stringify: expected an argument list"))?;
            let Some(value) = items.first() else {
                return Err(err("JSON.stringify: expected at least one argument"));
            };
            if let Some(replacer) = items.get(1) {
                if matches!(replacer, PrimValue::Closure(_) | PrimValue::Lambda) {
                    return Err(err("JSON.stringify: replacer function is not supported"));
                }
            }
            let replacer_keys = json_replacer_keys(items.get(1));
            let keys = replacer_keys.as_deref();
            let gap = json_stringify_gap(items.get(2));
            let mut out = String::new();
            if gap.is_empty() {
                json_stringify_value(value, &mut out, keys);
            } else {
                json_stringify_pretty(value, &mut out, &gap, 0, keys);
            }
            Ok(make_str(out))
        }
        _ => Err(err("js_json_stringify_args: expected one argument")),
    }
}

struct JsonParser {
    chars: Vec<char>,
    pos: usize,
}

impl JsonParser {
    fn new(input: &str) -> Self {
        Self {
            chars: input.chars().collect(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(' ' | '\t' | '\n' | '\r')) {
            self.pos += 1;
        }
    }

    fn parse(&mut self) -> Result<PrimValue, String> {
        self.skip_ws();
        let value = self.parse_value()?;
        self.skip_ws();
        if self.pos != self.chars.len() {
            return Err("trailing characters".into());
        }
        Ok(value)
    }

    fn parse_value(&mut self) -> Result<PrimValue, String> {
        self.skip_ws();
        match self.peek() {
            Some('{') => self.parse_object(),
            Some('[') => self.parse_array(),
            Some('"') => {
                let s = self.parse_string()?;
                Ok(PrimValue::Str(Arc::from(s.as_str())))
            }
            Some('t') => {
                self.expect_word("true")?;
                Ok(PrimValue::Bool(true))
            }
            Some('f') => {
                self.expect_word("false")?;
                Ok(PrimValue::Bool(false))
            }
            Some('n') => {
                self.expect_word("null")?;
                Ok(PrimValue::Null)
            }
            Some(c) if c == '-' || c.is_ascii_digit() => self.parse_number(),
            Some(c) => Err(format!("unexpected character `{c}`")),
            None => Err("unexpected end of input".into()),
        }
    }

    fn expect_word(&mut self, word: &str) -> Result<(), String> {
        for expected in word.chars() {
            if self.bump() != Some(expected) {
                return Err(format!("expected `{word}`"));
            }
        }
        Ok(())
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.bump() != Some('"') {
            return Err("expected string".into());
        }
        let mut out = String::new();
        loop {
            let Some(c) = self.bump() else {
                return Err("unterminated string".into());
            };
            match c {
                '"' => return Ok(out),
                '\\' => {
                    let Some(esc) = self.bump() else {
                        return Err("unterminated escape".into());
                    };
                    match esc {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\u{08}'),
                        'f' => out.push('\u{0c}'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => {
                            let first = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&first) {
                                if self.peek() == Some('\\')
                                    && self.chars.get(self.pos + 1) == Some(&'u')
                                {
                                    self.pos += 2;
                                    let second = self.parse_hex4()?;
                                    if (0xDC00..=0xDFFF).contains(&second) {
                                        let cp = 0x10000
                                            + (((first - 0xD800) as u32) << 10)
                                            + (second - 0xDC00) as u32;
                                        out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                                    } else {
                                        out.push(
                                            char::from_u32(first as u32).unwrap_or('\u{FFFD}'),
                                        );
                                        out.push(
                                            char::from_u32(second as u32).unwrap_or('\u{FFFD}'),
                                        );
                                    }
                                } else {
                                    out.push(char::from_u32(first as u32).unwrap_or('\u{FFFD}'));
                                }
                            } else {
                                out.push(char::from_u32(first as u32).unwrap_or('\u{FFFD}'));
                            }
                        }
                        other => return Err(format!("invalid escape `\\{other}`")),
                    }
                }
                c if (c as u32) < 0x20 => return Err("control character in string".into()),
                c => out.push(c),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let mut value = 0u16;
        for _ in 0..4 {
            let Some(c) = self.bump() else {
                return Err("truncated unicode escape".into());
            };
            let Some(d) = c.to_digit(16) else {
                return Err("invalid unicode escape".into());
            };
            value = value * 16 + d as u16;
        }
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<PrimValue, String> {
        let start = self.pos;
        if self.peek() == Some('-') {
            self.pos += 1;
        }
        match self.peek() {
            Some('0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                    return Err("leading zero in number".into());
                }
            }
            Some(c) if c.is_ascii_digit() => {
                while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => return Err("invalid number".into()),
        }
        if self.peek() == Some('.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                return Err("invalid fraction".into());
            }
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some('+' | '-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                return Err("invalid exponent".into());
            }
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        let text: String = self.chars[start..self.pos].iter().collect();
        let number = text
            .parse::<f64>()
            .map_err(|_| "invalid number".to_string())?;
        Ok(number_val(number))
    }

    fn parse_array(&mut self) -> Result<PrimValue, String> {
        self.pos += 1;
        let mut elems = Vec::new();
        self.skip_ws();
        if self.peek() == Some(']') {
            self.pos += 1;
            return Ok(make_array(elems));
        }
        loop {
            elems.push(self.parse_value()?);
            self.skip_ws();
            match self.bump() {
                Some(',') => {
                    self.skip_ws();
                }
                Some(']') => return Ok(make_array(elems)),
                _ => return Err("expected `,` or `]` in array".into()),
            }
        }
    }

    fn parse_object(&mut self) -> Result<PrimValue, String> {
        self.pos += 1;
        let mut kvs: Vec<(Arc<str>, PrimValue)> = Vec::new();
        self.skip_ws();
        if self.peek() == Some('}') {
            self.pos += 1;
            return Ok(PrimValue::AttrSet(kvs));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some('"') {
                return Err("expected string key in object".into());
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bump() != Some(':') {
                return Err("expected `:` in object".into());
            }
            let value = self.parse_value()?;
            if let Some((_, existing)) = kvs.iter_mut().find(|(k, _)| k.as_ref() == key.as_str()) {
                *existing = value;
            } else {
                kvs.push((Arc::from(key.as_str()), value));
            }
            self.skip_ws();
            match self.bump() {
                Some(',') => {
                    self.skip_ws();
                }
                Some('}') => return Ok(PrimValue::AttrSet(kvs)),
                _ => return Err("expected `,` or `}` in object".into()),
            }
        }
    }
}

fn js_json_parse(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => {
            let text = js_string(v);
            let mut parser = JsonParser::new(&text);
            parser
                .parse()
                .map_err(|reason| err(&format!("JSON.parse: invalid JSON ({reason})")))
        }
        _ => Err(err("js_json_parse: expected one argument")),
    }
}

fn make_str(s: String) -> PrimValue {
    PrimValue::Str(Arc::from(s.as_str()))
}

fn string_units(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

fn units_string(units: &[u16]) -> String {
    String::from_utf16_lossy(units)
}

fn require_str<'a>(v: &'a PrimValue, ctx: &str) -> Result<&'a str, DnxError> {
    match v {
        PrimValue::Str(s) => Ok(s.as_ref()),
        _ => Err(err(&format!("{ctx}: expected string"))),
    }
}

fn optional_number(args: &[PrimValue], idx: usize, default: f64) -> f64 {
    match args.get(idx) {
        Some(v) if !matches!(v, PrimValue::Null) => to_number(v),
        _ => default,
    }
}

fn relative_index(n: f64, len: usize) -> usize {
    let len_f = len as f64;
    if n.is_nan() || n <= -len_f {
        0
    } else if n >= len_f {
        len
    } else if n < 0.0 {
        (len_f + n.trunc()).max(0.0) as usize
    } else {
        n.trunc() as usize
    }
}

fn to_integer_or_infinity(n: f64) -> f64 {
    if n.is_nan() {
        0.0
    } else if n.is_infinite() {
        n
    } else {
        n.trunc()
    }
}

fn at_index(n: f64, len: usize) -> Option<usize> {
    let t = to_integer_or_infinity(n);
    let idx = if t < 0.0 { len as f64 + t } else { t };
    if idx < 0.0 || idx >= len as f64 {
        None
    } else {
        Some(idx as usize)
    }
}

/// Index for `charAt`/`charCodeAt`/`codePointAt`: NaN is 0, negative
/// indexes are out of range (unlike `.at`, they do not wrap).
fn string_position(n: f64, len: usize) -> Option<usize> {
    let t = to_integer_or_infinity(n);
    if t < 0.0 || t >= len as f64 {
        None
    } else {
        Some(t as usize)
    }
}

fn clamp_from(n: f64, len: usize) -> usize {
    if n.is_nan() || n <= 0.0 {
        0
    } else if n >= len as f64 {
        len
    } else {
        n.trunc() as usize
    }
}

/// Starting index for array `indexOf`/`includes`: negative indexes count from
/// the end of the array (unlike string `indexOf`, where negative clamps to 0).
fn array_from_index(n: f64, len: usize) -> usize {
    if n.is_nan() {
        return 0;
    }
    if n >= 0.0 {
        return if n >= len as f64 {
            len
        } else {
            n.trunc() as usize
        };
    }
    let adjusted = len as f64 + n.trunc();
    if adjusted <= 0.0 {
        0
    } else if adjusted >= len as f64 {
        len
    } else {
        adjusted as usize
    }
}

fn find_units(hay: &[u16], needle: &[u16], from: usize) -> Option<usize> {
    if needle.is_empty() {
        return Some(from.min(hay.len()));
    }
    if needle.len() > hay.len() {
        return None;
    }
    (from..=hay.len() - needle.len()).find(|&i| hay[i..i + needle.len()] == *needle)
}

fn method_dispatch(
    name: &str,
    recv: &PrimValue,
    args: &[PrimValue],
) -> Result<PrimValue, DnxError> {
    let needle_value = args.first().cloned().unwrap_or(PrimValue::Null);
    match name {
        "valueOf" => Ok(recv.clone()),
        "toString" => {
            let radix_opt = match args.first() {
                None | Some(PrimValue::Null) => None,
                Some(v) => Some(to_number(v)),
            };
            if matches!(recv, PrimValue::Int(_) | PrimValue::Float(_)) {
                if let Some(r) = radix_opt {
                    let rt = if r.is_nan() { 0.0 } else { r.trunc() };
                    if !(2.0..=36.0).contains(&rt) {
                        return Err(err("toString: radix must be between 2 and 36"));
                    }
                    if rt != 10.0 {
                        let n = as_number(recv).unwrap_or(f64::NAN);
                        return Ok(make_str(number_to_radix_string(n, rt as u32)?));
                    }
                }
            }
            Ok(make_str(js_string(recv)))
        }
        "toUpperCase" => {
            let s = require_str(recv, name)?;
            Ok(make_str(s.to_uppercase()))
        }
        "toLowerCase" => {
            let s = require_str(recv, name)?;
            Ok(make_str(s.to_lowercase()))
        }
        "trim" => {
            let s = require_str(recv, name)?;
            Ok(make_str(js_trim(s).to_string()))
        }
        "trimStart" | "trimLeft" => {
            let s = require_str(recv, name)?;
            Ok(make_str(js_trim_start(s).to_string()))
        }
        "trimEnd" | "trimRight" => {
            let s = require_str(recv, name)?;
            Ok(make_str(js_trim_end(s).to_string()))
        }
        "charAt" => {
            let units = string_units(require_str(recv, name)?);
            let Some(i) = string_position(optional_number(args, 0, 0.0), units.len()) else {
                return Ok(make_str(String::new()));
            };
            Ok(make_str(units_string(&units[i..i + 1])))
        }
        "charCodeAt" => {
            let units = string_units(require_str(recv, name)?);
            match string_position(optional_number(args, 0, 0.0), units.len()) {
                Some(i) => Ok(number_val(units[i] as f64)),
                None => Ok(number_val(f64::NAN)),
            }
        }
        "codePointAt" => {
            let units = string_units(require_str(recv, name)?);
            match string_position(optional_number(args, 0, 0.0), units.len()) {
                Some(i) => {
                    let first = units[i] as u32;
                    if (0xD800..=0xDBFF).contains(&first)
                        && i + 1 < units.len()
                        && (0xDC00..=0xDFFF).contains(&(units[i + 1] as u32))
                    {
                        let second = units[i + 1] as u32;
                        let cp = 0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00);
                        Ok(number_val(cp as f64))
                    } else {
                        Ok(number_val(first as f64))
                    }
                }
                None => Ok(PrimValue::Null),
            }
        }
        "padStart" | "padEnd" => {
            let units = string_units(require_str(recv, name)?);
            let target = optional_number(args, 0, 0.0);
            if target.is_nan() || target <= units.len() as f64 {
                return Ok(make_str(units_string(&units)));
            }
            if target.is_infinite() {
                return Err(err(&format!("{name}: target length must be finite")));
            }
            if target > 10_000_000.0 {
                return Err(err(&format!("{name}: target length too large")));
            }
            let filler_text = match args.get(1) {
                None | Some(PrimValue::Null) => " ".to_string(),
                Some(v) => js_string(v),
            };
            let filler = string_units(&filler_text);
            if filler.is_empty() {
                return Ok(make_str(units_string(&units)));
            }
            let need = target.trunc() as usize - units.len();
            let mut pad = Vec::with_capacity(need);
            while pad.len() < need {
                let take = (need - pad.len()).min(filler.len());
                pad.extend_from_slice(&filler[..take]);
            }
            let out = if name == "padStart" {
                let mut out = pad;
                out.extend_from_slice(&units);
                out
            } else {
                let mut out = units;
                out.extend_from_slice(&pad);
                out
            };
            Ok(make_str(units_string(&out)))
        }
        "localeCompare" => {
            let hay = string_units(require_str(recv, name)?);
            let other = string_units(&js_string(&needle_value));
            let ord = hay.cmp(&other);
            let n = match ord {
                std::cmp::Ordering::Less => -1.0,
                std::cmp::Ordering::Equal => 0.0,
                std::cmp::Ordering::Greater => 1.0,
            };
            Ok(number_val(n))
        }
        "toExponential" => {
            let value = as_number(recv).ok_or_else(|| err("toExponential: expected number"))?;
            let digits_raw = args.first().filter(|v| !matches!(v, PrimValue::Null));
            let p_opt = match digits_raw {
                None => None,
                Some(raw) => {
                    let f = to_number(raw);
                    if f.is_nan() {
                        Some(0usize)
                    } else if f < 0.0 || f > 100.0 || f.is_infinite() {
                        return Err(err("toExponential: digits must be between 0 and 100"));
                    } else {
                        Some(f.trunc() as usize)
                    }
                }
            };
            if value.is_nan() || !value.is_finite() {
                return Ok(make_str(js_string(recv)));
            }
            let negative = value < 0.0;
            let abs = value.abs();
            let body = match p_opt {
                None => {
                    if abs == 0.0 {
                        "0e+0".to_string()
                    } else {
                        let sci = format!("{:e}", abs);
                        let (mant, exp_part) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
                        let exp: i64 = exp_part.parse().unwrap_or(0);
                        let sign = if exp >= 0 { "+" } else { "-" };
                        format!("{mant}e{sign}{}", exp.abs())
                    }
                }
                Some(p) => {
                    if abs == 0.0 {
                        if p == 0 {
                            "0e+0".to_string()
                        } else {
                            format!("0.{}e+0", "0".repeat(p))
                        }
                    } else {
                        let (raw, mut e) = exact_decimal_digits(abs);
                        let sig = p + 1;
                        let mut digits: Vec<u8> = raw.iter().take(sig).copied().collect();
                        while digits.len() < sig {
                            digits.push(b'0');
                        }
                        if raw.len() > sig && raw[sig] >= b'5' {
                            let mut carry = true;
                            for d in digits.iter_mut().rev() {
                                if !carry {
                                    break;
                                }
                                if *d < b'9' {
                                    *d += 1;
                                    carry = false;
                                } else {
                                    *d = b'0';
                                }
                            }
                            if carry {
                                e += 1;
                                digits.clear();
                                digits.push(b'1');
                                digits.resize(sig, b'0');
                            }
                        }
                        let text = String::from_utf8(digits).unwrap_or_default();
                        let mant = if p > 0 {
                            format!("{}.{}", &text[..1], &text[1..])
                        } else {
                            text
                        };
                        let sign = if e >= 0 { "+" } else { "-" };
                        format!("{mant}e{sign}{}", e.abs())
                    }
                }
            };
            if negative {
                return Ok(make_str(format!("-{body}")));
            }
            Ok(make_str(body))
        }
        "toPrecision" => {
            let value = as_number(recv).ok_or_else(|| err("toPrecision: expected number"))?;
            let Some(raw) = args.first().filter(|v| !matches!(v, PrimValue::Null)) else {
                return Ok(make_str(js_string(recv)));
            };
            let p_raw = to_number(raw);
            if p_raw.is_nan() || p_raw < 1.0 || p_raw > 100.0 {
                return Err(err("toPrecision: precision must be between 1 and 100"));
            }
            let p = p_raw.trunc() as usize;
            if value.is_nan() || !value.is_finite() {
                return Ok(make_str(js_string(recv)));
            }
            if value == 0.0 {
                let body = if p == 1 {
                    "0".to_string()
                } else {
                    format!("0.{}", "0".repeat(p - 1))
                };
                return Ok(make_str(body));
            }
            Ok(make_str(format_to_precision(value, p)))
        }
        "toFixed" => {
            let value = as_number(recv).ok_or_else(|| err("toFixed: expected number"))?;
            let digits_raw = optional_number(args, 0, 0.0);
            if digits_raw.is_nan() || digits_raw < 0.0 || digits_raw > 100.0 {
                return Err(err("toFixed: digits must be between 0 and 100"));
            }
            let digits = digits_raw.trunc() as usize;
            if !value.is_finite() {
                return Ok(make_str(js_string(recv)));
            }
            if value.abs() >= 1e21 {
                return Ok(make_str(js_string(recv)));
            }
            let normalized = if value == 0.0 { 0.0 } else { value };
            Ok(make_str(format_to_fixed(normalized, digits)))
        }
        "at" => {
            let n = optional_number(args, 0, 0.0);
            match recv {
                PrimValue::Str(s) => {
                    let units = string_units(s);
                    match at_index(n, units.len()) {
                        Some(i) => Ok(make_str(units_string(&units[i..i + 1]))),
                        None => Ok(PrimValue::Null),
                    }
                }
                _ => {
                    let elems =
                        array_elements(recv).ok_or_else(|| err("at: expected string or array"))?;
                    match at_index(n, elems.len()) {
                        Some(i) => Ok(elems[i].clone()),
                        None => Ok(PrimValue::Null),
                    }
                }
            }
        }
        "indexOf" => match recv {
            PrimValue::Str(s) => {
                let hay = string_units(s);
                let needle = string_units(&js_string(&needle_value));
                let from = clamp_from(optional_number(args, 1, 0.0), hay.len());
                let pos = find_units(&hay, &needle, from)
                    .map(|i| i as f64)
                    .unwrap_or(-1.0);
                Ok(number_val(pos))
            }
            _ => {
                let elems =
                    array_elements(recv).ok_or_else(|| err("indexOf: expected string or array"))?;
                let from = array_from_index(optional_number(args, 1, 0.0), elems.len());
                let pos = (from..elems.len())
                    .find(|&i| js_strict_eq_values(&elems[i], &needle_value))
                    .map(|i| i as f64)
                    .unwrap_or(-1.0);
                Ok(number_val(pos))
            }
        },
        "lastIndexOf" => match recv {
            PrimValue::Str(s) => {
                let hay = string_units(s);
                let needle = string_units(&js_string(&needle_value));
                let from_raw = optional_number(args, 1, hay.len() as f64);
                let from = if from_raw.is_nan() || from_raw >= hay.len() as f64 {
                    hay.len()
                } else if from_raw <= 0.0 {
                    0
                } else {
                    from_raw.trunc() as usize
                };
                let pos = if needle.is_empty() {
                    Some(from)
                } else if needle.len() > hay.len() {
                    None
                } else {
                    let max_start = from.min(hay.len() - needle.len());
                    (0..=max_start)
                        .rev()
                        .find(|&i| hay[i..i + needle.len()] == needle[..])
                };
                Ok(number_val(pos.map(|i| i as f64).unwrap_or(-1.0)))
            }
            _ => {
                let elems = array_elements(recv)
                    .ok_or_else(|| err("lastIndexOf: expected string or array"))?;
                if elems.is_empty() {
                    return Ok(number_val(-1.0));
                }
                let default_from = (elems.len() - 1) as f64;
                let from_raw = optional_number(args, 1, default_from);
                let start = if from_raw.is_nan() || from_raw < 0.0 {
                    if from_raw < 0.0 {
                        let adjusted = elems.len() as f64 + from_raw.trunc();
                        if adjusted < 0.0 {
                            return Ok(number_val(-1.0));
                        }
                        adjusted as usize
                    } else {
                        0
                    }
                } else if from_raw >= elems.len() as f64 {
                    elems.len() - 1
                } else {
                    from_raw.trunc() as usize
                };
                let pos = (0..=start.min(elems.len() - 1))
                    .rev()
                    .find(|&i| js_strict_eq_values(&elems[i], &needle_value))
                    .map(|i| i as f64)
                    .unwrap_or(-1.0);
                Ok(number_val(pos))
            }
        },
        "includes" => {
            let found = match recv {
                PrimValue::Str(s) => {
                    let hay = string_units(s);
                    let needle = string_units(&js_string(&needle_value));
                    let from = clamp_from(optional_number(args, 1, 0.0), hay.len());
                    find_units(&hay, &needle, from).is_some()
                }
                _ => {
                    let elems = array_elements(recv)
                        .ok_or_else(|| err("includes: expected string or array"))?;
                    let from = array_from_index(optional_number(args, 1, 0.0), elems.len());
                    elems[from..]
                        .iter()
                        .any(|e| same_value_zero(e, &needle_value))
                }
            };
            Ok(PrimValue::Bool(found))
        }
        "startsWith" => {
            let hay = string_units(require_str(recv, name)?);
            let needle = string_units(&js_string(&needle_value));
            let pos = clamp_from(optional_number(args, 1, 0.0), hay.len());
            Ok(PrimValue::Bool(hay[pos..].starts_with(&needle)))
        }
        "endsWith" => {
            let hay = string_units(require_str(recv, name)?);
            let needle = string_units(&js_string(&needle_value));
            let end = match args.get(1) {
                None | Some(PrimValue::Null) => hay.len(),
                Some(v) => clamp_from(to_number(v), hay.len()),
            };
            Ok(PrimValue::Bool(hay[..end].ends_with(&needle)))
        }
        "slice" => {
            let len = match recv {
                PrimValue::Str(s) => string_units(s).len(),
                _ => array_elements(recv)
                    .map(|e| e.len())
                    .ok_or_else(|| err("slice: expected string or array"))?,
            };
            let s = relative_index(optional_number(args, 0, 0.0), len);
            let e = relative_index(optional_number(args, 1, len as f64), len);
            if s >= e {
                return match recv {
                    PrimValue::Str(_) => Ok(make_str(String::new())),
                    _ => Ok(make_array(Vec::new())),
                };
            }
            match recv {
                PrimValue::Str(text) => {
                    let units = string_units(text);
                    Ok(make_str(units_string(&units[s..e])))
                }
                _ => {
                    let elems = array_elements(recv).unwrap_or_default();
                    Ok(make_array(elems[s..e].to_vec()))
                }
            }
        }
        "substring" => {
            let units = string_units(require_str(recv, name)?);
            let len = units.len();
            let clamp = |v: f64| -> usize {
                if v.is_nan() || v <= 0.0 {
                    0
                } else if v >= len as f64 {
                    len
                } else {
                    v.trunc() as usize
                }
            };
            let a = clamp(optional_number(args, 0, 0.0));
            let b = match args.get(1) {
                None | Some(PrimValue::Null) => len,
                Some(v) => clamp(to_number(v)),
            };
            let (s, e) = if a <= b { (a, b) } else { (b, a) };
            Ok(make_str(units_string(&units[s..e])))
        }
        "substr" => {
            let units = string_units(require_str(recv, name)?);
            let len = units.len();
            let start = relative_index(optional_number(args, 0, 0.0), len);
            let length_num = match args.get(1) {
                None | Some(PrimValue::Null) => (len - start) as f64,
                Some(v) => to_number(v),
            };
            let count = if length_num.is_nan() || length_num <= 0.0 {
                0
            } else if length_num.is_infinite() {
                len
            } else {
                (length_num.trunc() as usize).min(len)
            };
            let end = (start + count).min(len);
            Ok(make_str(units_string(&units[start..end])))
        }
        "split" => {
            let text = require_str(recv, name)?;
            let limit = match args.get(1) {
                None | Some(PrimValue::Null) => usize::MAX,
                Some(v) => {
                    // ECMAScript applies ToUint32 to `limit`: negative and
                    // large values wrap modulo 2^32, NaN and Infinity give 0.
                    to_uint32_value(to_number(v)) as usize
                }
            };
            if limit == 0 {
                return Ok(make_array(Vec::new()));
            }
            match args.first() {
                None | Some(PrimValue::Null) => Ok(make_array(vec![recv.clone()])),
                Some(v) => {
                    let sep = js_string(v);
                    if sep.is_empty() {
                        let parts: Vec<PrimValue> = string_units(text)
                            .iter()
                            .take(limit)
                            .map(|u| make_str(units_string(&[*u])))
                            .collect();
                        Ok(make_array(parts))
                    } else {
                        let hay = string_units(text);
                        let needle = string_units(&sep);
                        let mut parts = Vec::new();
                        let mut pos = 0usize;
                        while parts.len() < limit {
                            match find_units(&hay, &needle, pos) {
                                Some(i) => {
                                    parts.push(make_str(units_string(&hay[pos..i])));
                                    pos = i + needle.len();
                                }
                                None => {
                                    parts.push(make_str(units_string(&hay[pos..])));
                                    break;
                                }
                            }
                        }
                        Ok(make_array(parts))
                    }
                }
            }
        }
        "repeat" => {
            let text = require_str(recv, name)?;
            let n = optional_number(args, 0, 0.0);
            let t = to_integer_or_infinity(n);
            if t < 0.0 || t.is_infinite() {
                return Err(err("repeat: count must be a non-negative finite integer"));
            }
            let count = t as usize;
            if count > 10_000_000 {
                return Err(err("repeat: count too large"));
            }
            Ok(make_str(text.repeat(count)))
        }
        "concat" => match recv {
            PrimValue::Str(_) => {
                let mut out = js_string(recv);
                for a in args {
                    out.push_str(&js_string(a));
                }
                Ok(make_str(out))
            }
            _ => {
                let mut elems =
                    array_elements(recv).ok_or_else(|| err("concat: expected string or array"))?;
                for a in args {
                    if let Some(inner) = array_elements(a) {
                        elems.extend(inner);
                    } else {
                        elems.push(a.clone());
                    }
                }
                Ok(make_array(elems))
            }
        },
        "flat" => {
            let elems = array_elements(recv).ok_or_else(|| err("flat: expected array"))?;
            let depth_raw = optional_number(args, 0, 1.0);
            let depth = if depth_raw.is_nan() || depth_raw <= 0.0 {
                0
            } else if depth_raw.is_infinite() {
                usize::MAX
            } else {
                depth_raw.trunc() as usize
            };
            let mut out = Vec::new();
            flatten_elements(elems, depth, &mut out);
            Ok(make_array(out))
        }
        "toReversed" | "reverse" => {
            if name == "reverse" && is_frozen_obj(recv) {
                return Err(err("Cannot modify a frozen array"));
            }
            let mut elems =
                array_elements(recv).ok_or_else(|| err(&format!("{name}: expected array")))?;
            elems.reverse();
            Ok(make_array(elems))
        }
        "toSorted" | "sort" => {
            if name == "sort" && is_frozen_obj(recv) {
                return Err(err("Cannot modify a frozen array"));
            }
            let elems =
                array_elements(recv).ok_or_else(|| err(&format!("{name}: expected array")))?;
            if let Some(comparator) = args.first() {
                if !matches!(comparator, PrimValue::Null) {
                    return Err(err(&format!(
                        "{name}: comparator function is not supported"
                    )));
                }
            }
            let mut pairs: Vec<(Vec<u16>, PrimValue)> = elems
                .into_iter()
                .map(|v| (js_string(&v).encode_utf16().collect(), v))
                .collect();
            pairs.sort_by(|a, b| a.0.cmp(&b.0));
            Ok(make_array(pairs.into_iter().map(|(_, v)| v).collect()))
        }
        "pop_assign" | "shift_assign" => {
            if is_sealed_obj(recv) {
                return Err(err("Cannot delete property, object is not extensible"));
            }
            let mut elems =
                array_elements(recv).ok_or_else(|| err(&format!("{name}: expected array")))?;
            if !elems.is_empty() {
                if name == "pop_assign" {
                    elems.pop();
                } else {
                    elems.remove(0);
                }
            }
            Ok(make_array(elems))
        }
        "unshift_assign" => {
            if is_sealed_obj(recv) {
                return Err(err("Cannot add property, object is not extensible"));
            }
            let elems =
                array_elements(recv).ok_or_else(|| err("unshift_assign: expected array"))?;
            let mut out = args.to_vec();
            out.extend(elems);
            Ok(make_array(out))
        }
        "fill_assign" => {
            if is_frozen_obj(recv) {
                return Err(err("Cannot modify a frozen array"));
            }
            let mut elems =
                array_elements(recv).ok_or_else(|| err("fill_assign: expected array"))?;
            let value = args.first().cloned().unwrap_or(PrimValue::Null);
            let len = elems.len();
            let start = relative_index(optional_number(args, 1, 0.0), len);
            let end = relative_index(optional_number(args, 2, len as f64), len);
            for elem in elems.iter_mut().take(end).skip(start) {
                *elem = value.clone();
            }
            Ok(make_array(elems))
        }
        "copyWithin_assign" => {
            if is_frozen_obj(recv) {
                return Err(err("Cannot modify a frozen array"));
            }
            let mut elems =
                array_elements(recv).ok_or_else(|| err("copyWithin_assign: expected array"))?;
            let len = elems.len();
            let to = relative_index(optional_number(args, 0, 0.0), len);
            let from = relative_index(optional_number(args, 1, 0.0), len);
            let end = relative_index(optional_number(args, 2, len as f64), len);
            let count = end.saturating_sub(from).min(len.saturating_sub(to));
            let copied: Vec<PrimValue> = elems[from..from + count].to_vec();
            elems[to..to + count].clone_from_slice(&copied);
            Ok(make_array(elems))
        }
        "with" => {
            let elems = array_elements(recv).ok_or_else(|| err("with: expected array"))?;
            let index_raw = to_integer_or_infinity(optional_number(args, 0, 0.0));
            let len = elems.len() as f64;
            let rel = if index_raw < 0.0 {
                len + index_raw
            } else {
                index_raw
            };
            if rel.is_nan() || rel < 0.0 || rel >= len {
                return Err(err("with: index out of range"));
            }
            let idx = rel as usize;
            let mut out = elems;
            out[idx] = args.get(1).cloned().unwrap_or(PrimValue::Null);
            Ok(make_array(out))
        }
        "toSpliced" | "splice_assign" => {
            if name == "splice_assign" && is_sealed_obj(recv) {
                return Err(err("Cannot modify a sealed array"));
            }
            let elems =
                array_elements(recv).ok_or_else(|| err(&format!("{name}: expected array")))?;
            if args.is_empty() {
                return Ok(make_array(elems));
            }
            let len = elems.len();
            let start_raw = to_integer_or_infinity(optional_number(args, 0, 0.0));
            let rel_start = if start_raw < 0.0 {
                len as f64 + start_raw
            } else {
                start_raw
            };
            let actual_start = if rel_start.is_nan() || rel_start <= 0.0 {
                0
            } else if rel_start >= len as f64 {
                len
            } else {
                rel_start.trunc() as usize
            };
            let delete_count = if args.len() < 2 {
                len - actual_start
            } else {
                let dc_raw = to_integer_or_infinity(optional_number(args, 1, 0.0));
                if dc_raw.is_nan() || dc_raw <= 0.0 {
                    0
                } else if dc_raw >= (len - actual_start) as f64 {
                    len - actual_start
                } else {
                    dc_raw.trunc() as usize
                }
            };
            let mut out = Vec::with_capacity(len - delete_count + args.len().saturating_sub(2));
            out.extend_from_slice(&elems[..actual_start]);
            if args.len() > 2 {
                out.extend_from_slice(&args[2..]);
            }
            out.extend_from_slice(&elems[actual_start + delete_count..]);
            Ok(make_array(out))
        }
        "replace" | "replaceAll" => {
            let hay = string_units(require_str(recv, name)?);
            if matches!(
                args.first(),
                Some(PrimValue::Closure(_) | PrimValue::Lambda)
            ) {
                return Err(err(&format!(
                    "{name}: function search value is not supported"
                )));
            }
            if matches!(args.get(1), Some(PrimValue::Closure(_) | PrimValue::Lambda)) {
                return Err(err(&format!("{name}: function replacer is not supported")));
            }
            let pattern_value = args.first().cloned().unwrap_or(PrimValue::Null);
            let replacement_value = args.get(1).cloned().unwrap_or(PrimValue::Null);
            let needle = string_units(&js_string(&pattern_value));
            let repl = string_units(&js_string(&replacement_value));
            let replace_all = name == "replaceAll";
            let mut out: Vec<u16> = Vec::with_capacity(hay.len());
            let mut pos = 0usize;
            while let Some(start) = find_units(&hay, &needle, pos) {
                out.extend_from_slice(&hay[pos..start]);
                expand_js_replacement(&mut out, &repl, &hay, start, start + needle.len());
                pos = start + needle.len();
                if !replace_all {
                    break;
                }
                if needle.is_empty() {
                    if pos < hay.len() {
                        out.push(hay[pos]);
                        pos += 1;
                    } else {
                        break;
                    }
                }
            }
            out.extend_from_slice(&hay[pos.min(hay.len())..]);
            Ok(make_str(units_string(&out)))
        }
        "join" => {
            let elems = array_elements(recv).ok_or_else(|| err("join: expected array"))?;
            let sep = match args.first() {
                None | Some(PrimValue::Null) => ",".to_string(),
                Some(v) => js_string(v),
            };
            let parts: Vec<String> = elems
                .iter()
                .map(|e| match e {
                    PrimValue::Null => String::new(),
                    _ => js_string(e),
                })
                .collect();
            Ok(make_str(parts.join(&sep)))
        }
        other => Err(err(&format!("js method: unsupported method `{other}`"))),
    }
}

/// Formats a number with `digits` fractional digits as ECMAScript `toFixed`:
/// exact decimal rounding with ties rounded up (away from zero for negatives).
/// Exact positive f64 value as (decimal digits, base-10 exponent of the most
/// significant digit). Digits have no leading zeros and no decimal point.
fn exact_decimal_digits(abs: f64) -> (Vec<u8>, i64) {
    let bits = abs.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mantissa, e2) = if exp_bits == 0 {
        (frac, 1 - 1023 - 52)
    } else {
        (frac | (1u64 << 52), exp_bits - 1023 - 52)
    };
    // Store the big integer in base 1e9 little-endian limbs.
    let mut limbs: Vec<u64> = Vec::new();
    let mut m = mantissa;
    while m > 0 {
        limbs.push(m % 1_000_000_000);
        m /= 1_000_000_000;
    }
    let mul_small = |limbs: &mut Vec<u64>, factor: u64| {
        let mut carry = 0u64;
        for limb in limbs.iter_mut() {
            let v = *limb * factor + carry;
            *limb = v % 1_000_000_000;
            carry = v / 1_000_000_000;
        }
        while carry > 0 {
            limbs.push(carry % 1_000_000_000);
            carry /= 1_000_000_000;
        }
    };
    let k: i64;
    if e2 >= 0 {
        for _ in 0..e2 {
            mul_small(&mut limbs, 2);
        }
        k = 0;
    } else {
        let neg = -e2;
        for _ in 0..neg {
            mul_small(&mut limbs, 5);
        }
        k = neg as i64;
    }
    let mut out = String::new();
    if let Some((last, rest)) = limbs.split_last() {
        out.push_str(&last.to_string());
        for limb in rest.iter().rev() {
            out.push_str(&format!("{limb:09}"));
        }
    }
    let s = out.trim_start_matches('0');
    if s.is_empty() {
        return (vec![b'0'], 0);
    }
    let digits: Vec<u8> = s.bytes().collect();
    let exp10 = digits.len() as i64 - 1 - k;
    (digits, exp10)
}

fn format_to_precision(value: f64, p: usize) -> String {
    let negative = value < 0.0;
    let (raw, mut e) = exact_decimal_digits(value.abs());
    let mut digits: Vec<u8> = raw.iter().take(p).copied().collect();
    while digits.len() < p {
        digits.push(b'0');
    }
    if raw.len() > p && raw[p] >= b'5' {
        let mut carry = true;
        for d in digits.iter_mut().rev() {
            if !carry {
                break;
            }
            if *d < b'9' {
                *d += 1;
                carry = false;
            } else {
                *d = b'0';
            }
        }
        if carry {
            e += 1;
            digits.clear();
            digits.push(b'1');
            digits.resize(p, b'0');
        }
    }
    let text = String::from_utf8(digits).unwrap_or_default();
    let body = if e < -6 || e >= p as i64 {
        let mant = if p > 1 {
            format!("{}.{}", &text[..1], &text[1..])
        } else {
            text.clone()
        };
        let sign = if e >= 0 { "+" } else { "-" };
        format!("{mant}e{sign}{}", e.abs())
    } else if e >= 0 {
        let int_len = (e + 1) as usize;
        if text.len() > int_len {
            format!("{}.{}", &text[..int_len], &text[int_len..])
        } else {
            text.clone()
        }
    } else {
        format!("0.{}{}", "0".repeat((-e - 1) as usize), text)
    };
    if negative {
        format!("-{body}")
    } else {
        body
    }
}

fn format_to_fixed(value: f64, digits: usize) -> String {
    let negative = value < 0.0;
    let abs = value.abs();
    // A decimal tie at `digits` places needs the exact binary value to have a
    // short decimal expansion; 110 fractional digits exposes it for every
    // value that can round to a non-zero result at <= 100 digits.
    let precision = digits.max(110);
    let raw = format!("{abs:.precision$}");
    let (int_part, frac_part) = match raw.split_once('.') {
        Some((i, f)) => (i, f),
        None => (raw.as_str(), ""),
    };
    let mut frac: Vec<u8> = frac_part.bytes().collect();
    let round_up = frac.get(digits).is_some_and(|&d| d >= b'5');
    frac.truncate(digits);
    while frac.len() < digits {
        frac.push(b'0');
    }
    let mut int_digits: Vec<u8> = int_part.bytes().collect();
    if round_up {
        let mut carry = true;
        for i in (0..frac.len()).rev() {
            if !carry {
                break;
            }
            if frac[i] < b'9' {
                frac[i] += 1;
                carry = false;
            } else {
                frac[i] = b'0';
            }
        }
        if carry {
            for i in (0..int_digits.len()).rev() {
                if !carry {
                    break;
                }
                if int_digits[i] < b'9' {
                    int_digits[i] += 1;
                    carry = false;
                } else {
                    int_digits[i] = b'0';
                }
            }
            if carry {
                int_digits.insert(0, b'1');
            }
        }
    }
    let int_s = String::from_utf8(int_digits).unwrap_or_else(|_| "0".into());
    let body = if digits == 0 {
        int_s
    } else {
        let frac_s = String::from_utf8(frac).unwrap_or_default();
        format!("{int_s}.{frac_s}")
    };
    if negative {
        format!("-{body}")
    } else {
        body
    }
}

fn expand_js_replacement(out: &mut Vec<u16>, repl: &[u16], hay: &[u16], start: usize, end: usize) {
    let mut i = 0usize;
    while i < repl.len() {
        if repl[i] == b'$' as u16 && i + 1 < repl.len() {
            match repl[i + 1] {
                0x24 => {
                    out.push(0x24);
                    i += 2;
                    continue;
                }
                0x26 => {
                    out.extend_from_slice(&hay[start..end]);
                    i += 2;
                    continue;
                }
                0x60 => {
                    out.extend_from_slice(&hay[..start]);
                    i += 2;
                    continue;
                }
                0x27 => {
                    out.extend_from_slice(&hay[end..]);
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }
        out.push(repl[i]);
        i += 1;
    }
}

fn flatten_elements(elems: Vec<PrimValue>, depth: usize, out: &mut Vec<PrimValue>) {
    for e in elems {
        if depth > 0 {
            if let Some(inner) = array_elements(&e) {
                flatten_elements(inner, depth - 1, out);
                continue;
            }
        }
        out.push(e);
    }
}

fn number_to_radix_string(n: f64, radix: u32) -> Result<String, DnxError> {
    if n.is_nan() {
        return Ok("NaN".to_string());
    }
    if n.is_infinite() {
        return Ok(if n > 0.0 {
            "Infinity".to_string()
        } else {
            "-Infinity".to_string()
        });
    }
    if n == 0.0 {
        return Ok("0".to_string());
    }
    if n.fract() != 0.0 {
        return Err(err(
            "toString: radix for non-integer numbers is not supported",
        ));
    }
    let neg = n < 0.0;
    let abs = n.abs();
    let bits = abs.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mantissa, e2) = if exp_bits == 0 {
        (frac, 1 - 1023 - 52)
    } else {
        (frac | (1u64 << 52), exp_bits - 1023 - 52)
    };
    let mut limbs: Vec<u64> = Vec::new();
    let mut m = mantissa;
    while m > 0 {
        limbs.push(m % 1_000_000_000);
        m /= 1_000_000_000;
    }
    if limbs.is_empty() {
        limbs.push(0);
    }
    let mul_small = |limbs: &mut Vec<u64>, factor: u64| {
        let mut carry = 0u64;
        for limb in limbs.iter_mut() {
            let v = *limb * factor + carry;
            *limb = v % 1_000_000_000;
            carry = v / 1_000_000_000;
        }
        while carry > 0 {
            limbs.push(carry % 1_000_000_000);
            carry /= 1_000_000_000;
        }
    };
    let div_small = |limbs: &mut Vec<u64>, divisor: u64| -> u64 {
        let mut rem = 0u64;
        for limb in limbs.iter_mut().rev() {
            let cur = rem * 1_000_000_000 + *limb;
            *limb = cur / divisor;
            rem = cur % divisor;
        }
        rem
    };
    if e2 >= 0 {
        for _ in 0..e2 {
            mul_small(&mut limbs, 2);
        }
    } else {
        for _ in 0..(-e2) {
            div_small(&mut limbs, 2);
        }
    }
    let digits = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut chars = Vec::new();
    loop {
        while limbs.len() > 1 && *limbs.last().unwrap() == 0 {
            limbs.pop();
        }
        if limbs.len() == 1 && limbs[0] == 0 {
            break;
        }
        let rem = div_small(&mut limbs, radix as u64);
        chars.push(digits[rem as usize] as char);
    }
    if neg {
        chars.push('-');
    }
    chars.reverse();
    Ok(chars.into_iter().collect())
}

fn method_name(v: &PrimValue) -> Result<&str, DnxError> {
    match v {
        PrimValue::Str(s) => Ok(s.as_ref()),
        _ => Err(err("js method: name must be a string")),
    }
}

fn js_method0(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [name, recv] => method_dispatch(method_name(name)?, recv, &[]),
        _ => Err(err("js_method0: expected two arguments")),
    }
}

fn js_method1(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [name, recv, a] => method_dispatch(method_name(name)?, recv, &[a.clone()]),
        _ => Err(err("js_method1: expected three arguments")),
    }
}

fn js_method2(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [name, recv, a, b] => method_dispatch(method_name(name)?, recv, &[a.clone(), b.clone()]),
        _ => Err(err("js_method2: expected four arguments")),
    }
}

fn js_method_args(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [name, recv, list] => {
            let items = array_elements(list)
                .ok_or_else(|| err("js_method_args: expected an argument list"))?;
            method_dispatch(method_name(name)?, recv, &items)
        }
        _ => Err(err("js_method_args: expected three arguments")),
    }
}

fn object_entry_list(v: &PrimValue) -> Result<Vec<(String, PrimValue)>, DnxError> {
    match v {
        PrimValue::AttrSet(_) => {
            if let Some(elems) = array_elements(v) {
                Ok(elems
                    .into_iter()
                    .enumerate()
                    .map(|(i, e)| (i.to_string(), e))
                    .collect())
            } else if let PrimValue::AttrSet(kvs) = v {
                Ok(kvs
                    .iter()
                    .filter(|(k, _)| !is_internal_key(k) && !is_non_enumerable(kvs, k.as_ref()))
                    .map(|(k, val)| (k.to_string(), val.clone()))
                    .collect())
            } else {
                unreachable!()
            }
        }
        PrimValue::Str(s) => Ok(string_units(s)
            .into_iter()
            .enumerate()
            .map(|(i, u)| (i.to_string(), make_str(units_string(&[u]))))
            .collect()),
        PrimValue::Bool(_) | PrimValue::Int(_) | PrimValue::Float(_) | PrimValue::Path(_) => {
            Ok(Vec::new())
        }
        _ => Err(err("Object method: expected object")),
    }
}

fn js_object_keys(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => {
            let entries = object_entry_list(v)?;
            Ok(make_array(
                entries.into_iter().map(|(k, _)| make_str(k)).collect(),
            ))
        }
        _ => Err(err("js_object_keys: expected one argument")),
    }
}

fn js_object_values(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => {
            let entries = object_entry_list(v)?;
            Ok(make_array(entries.into_iter().map(|(_, v)| v).collect()))
        }
        _ => Err(err("js_object_values: expected one argument")),
    }
}

fn js_object_entries(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => {
            let entries = object_entry_list(v)?;
            Ok(make_array(
                entries
                    .into_iter()
                    .map(|(k, v)| make_array(vec![make_str(k), v]))
                    .collect(),
            ))
        }
        _ => Err(err("js_object_entries: expected one argument")),
    }
}

fn js_object_is(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a, b] => {
            if let (Some(x), Some(y)) = (as_number(a), as_number(b)) {
                let same = if x.is_nan() && y.is_nan() {
                    true
                } else if x == 0.0 && y == 0.0 {
                    x.is_sign_positive() == y.is_sign_positive()
                } else {
                    x == y
                };
                return Ok(PrimValue::Bool(same));
            }
            Ok(PrimValue::Bool(js_strict_eq_values(a, b)))
        }
        _ => Err(err("js_object_is: expected two arguments")),
    }
}

fn js_object_has_own(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [obj, key] => {
            let key_s = js_string(key);
            let has = match obj {
                PrimValue::AttrSet(kvs) => {
                    if let Some(elems) = array_elements(obj) {
                        if key_s == "length" {
                            true
                        } else if let Some(i) = canonical_index(&key_s) {
                            i < elems.len()
                        } else {
                            false
                        }
                    } else {
                        kvs.iter().any(|(k, _)| k.as_ref() == key_s.as_str())
                    }
                }
                PrimValue::Str(s) => {
                    if key_s == "length" {
                        true
                    } else if let Some(i) = canonical_index(&key_s) {
                        i < s.encode_utf16().count()
                    } else {
                        false
                    }
                }
                PrimValue::Null => {
                    return Err(err("Object.hasOwn: target must be an object"));
                }
                _ => false,
            };
            Ok(PrimValue::Bool(has))
        }
        _ => Err(err("js_object_has_own: expected two arguments")),
    }
}

fn js_object_assign(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => {
            let items =
                array_elements(v).ok_or_else(|| err("Object.assign: expected an argument list"))?;
            let Some(target) = items.first() else {
                return Err(err("Object.assign: expected at least one argument"));
            };
            let PrimValue::AttrSet(kvs) = target else {
                return Err(err("Object.assign: target must be an object"));
            };
            let target_is_array = array_elements(target).is_some();
            let target_frozen = is_frozen_obj(target);
            let target_non_ext = is_sealed_obj(target) || is_non_extensible_obj(target);
            let mut out: Vec<(Arc<str>, PrimValue)> = kvs.clone();
            let set_key_checked = |out: &mut Vec<(Arc<str>, PrimValue)>,
                                   key: Arc<str>,
                                   val: PrimValue|
             -> Result<(), DnxError> {
                if let Some(existing) = out.iter_mut().find(|(k, _)| *k == key) {
                    if target_frozen {
                        return Err(err("Object.assign: target is not extensible"));
                    }
                    if is_non_writable(kvs, key.as_ref()) {
                        return Ok(());
                    }
                    existing.1 = val;
                } else {
                    if target_frozen || target_non_ext {
                        return Err(err("Object.assign: target is not extensible"));
                    }
                    out.push((key, val));
                }
                Ok(())
            };
            for src in &items[1..] {
                match src {
                    PrimValue::AttrSet(_) => {
                        if let Some(elems) = array_elements(src) {
                            for (i, val) in elems.into_iter().enumerate() {
                                set_key_checked(&mut out, Arc::from(i.to_string().as_str()), val)?;
                            }
                        } else if let PrimValue::AttrSet(src_kvs) = src {
                            for (k, val) in src_kvs {
                                if is_internal_key(k) || is_non_enumerable(src_kvs, k.as_ref()) {
                                    continue;
                                }
                                set_key_checked(&mut out, k.clone(), val.clone())?;
                            }
                        }
                    }
                    PrimValue::Str(s) => {
                        for (i, u) in s.encode_utf16().enumerate() {
                            set_key_checked(
                                &mut out,
                                Arc::from(i.to_string().as_str()),
                                make_str(units_string(&[u])),
                            )?;
                        }
                    }
                    _ => {}
                }
            }
            if target_is_array {
                let old_len = array_elements(target).map(|e| e.len()).unwrap_or_default();
                let max_index = out
                    .iter()
                    .filter_map(|(k, _)| canonical_index(k.as_ref()))
                    .max();
                let new_len = old_len.max(max_index.map(|i| i + 1).unwrap_or(0));
                for i in 0..new_len {
                    let key = i.to_string();
                    if !out.iter().any(|(k, _)| k.as_ref() == key) {
                        out.push((Arc::from(key.as_str()), PrimValue::Null));
                    }
                }
                set_key_checked(
                    &mut out,
                    Arc::from("length"),
                    PrimValue::Int(new_len as i64),
                )?;
            }
            Ok(PrimValue::AttrSet(out))
        }
        _ => Err(err("js_object_assign: expected one argument")),
    }
}

fn js_object_get_own_property_names(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => {
            let entries = object_entry_list(v)?;
            let mut keys: Vec<PrimValue> = entries.into_iter().map(|(k, _)| make_str(k)).collect();
            if let PrimValue::AttrSet(kvs) = v {
                if array_elements(v).is_none() {
                    let mut all: Vec<String> = kvs
                        .iter()
                        .filter(|(k, _)| !is_internal_key(k))
                        .map(|(k, _)| k.to_string())
                        .collect();
                    for key in non_enumerable_keys(kvs) {
                        if !all.contains(&key) {
                            all.push(key);
                        }
                    }
                    keys = all.into_iter().map(make_str).collect();
                }
            }
            if array_elements(v).is_some() || matches!(v, PrimValue::Str(_)) {
                keys.push(make_str("length".to_string()));
            }
            Ok(make_array(keys))
        }
        _ => Err(err(
            "js_object_get_own_property_names: expected one argument",
        )),
    }
}

fn js_object_freeze(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => Ok(mark_object(v, FROZEN_KEY)),
        _ => Err(err("js_object_freeze: expected one argument")),
    }
}

fn js_object_seal(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => {
            if is_frozen_obj(v) {
                Ok(v.clone())
            } else {
                Ok(mark_object(v, SEALED_KEY))
            }
        }
        _ => Err(err("js_object_seal: expected one argument")),
    }
}

fn js_object_is_frozen(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => match v {
            PrimValue::Null => Err(err(
                "js_object_is_frozen: cannot convert null or undefined to object",
            )),
            PrimValue::AttrSet(_) => Ok(PrimValue::Bool(is_frozen_obj(v))),
            _ => Ok(PrimValue::Bool(true)),
        },
        _ => Err(err("js_object_is_frozen: expected one argument")),
    }
}

fn js_object_is_sealed(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => match v {
            PrimValue::Null => Err(err(
                "js_object_is_sealed: cannot convert null or undefined to object",
            )),
            PrimValue::AttrSet(_) => Ok(PrimValue::Bool(is_sealed_obj(v))),
            _ => Ok(PrimValue::Bool(true)),
        },
        _ => Err(err("js_object_is_sealed: expected one argument")),
    }
}

fn attr_field<'a>(v: &'a PrimValue, key: &str) -> Option<&'a PrimValue> {
    if let PrimValue::AttrSet(kvs) = v {
        kvs.iter()
            .find(|(k, _)| k.as_ref() == key)
            .map(|(_, val)| val)
    } else {
        None
    }
}

fn define_property_into(
    kvs: &mut Vec<(Arc<str>, PrimValue)>,
    key: Arc<str>,
    desc: &PrimValue,
) -> Result<(), DnxError> {
    if !matches!(desc, PrimValue::AttrSet(_)) {
        return Err(err(
            "Object.defineProperty: property descriptor must be an object",
        ));
    }
    if attr_field(desc, "get").is_some() || attr_field(desc, "set").is_some() {
        return Err(err(
            "Object.defineProperty: accessor properties are not supported",
        ));
    }
    let value = attr_field(desc, "value")
        .cloned()
        .unwrap_or(PrimValue::Null);
    let enumerable = attr_field(desc, "enumerable").map(truthy).unwrap_or(false);
    let writable = attr_field(desc, "writable").map(truthy).unwrap_or(false);
    let configurable = attr_field(desc, "configurable")
        .map(truthy)
        .unwrap_or(false);
    let frozen = has_marker(kvs, FROZEN_KEY) || has_marker(kvs, SEALED_KEY);
    let non_ext = has_marker(kvs, NON_EXT_KEY);
    let existing_non_config = is_non_configurable(kvs, key.as_ref());
    let existing_non_writable = is_non_writable(kvs, key.as_ref());
    let existing_enumerable = !is_non_enumerable(kvs, key.as_ref());
    if let Some(existing) = kvs.iter_mut().find(|(k, _)| k.as_ref() == key.as_ref()) {
        if frozen {
            return Err(err(
                "Object.defineProperty: cannot redefine property of a frozen object",
            ));
        }
        if existing_non_config {
            let same_value = existing.1 == value;
            let violates = configurable
                || enumerable != existing_enumerable
                || (writable && existing_non_writable)
                || (existing_non_writable && !same_value);
            if violates {
                return Err(err(&format!(
                    "Object.defineProperty: cannot redefine property: {}",
                    key
                )));
            }
        }
        existing.1 = value;
    } else {
        if frozen || non_ext {
            return Err(err(
                "Object.defineProperty: cannot define property, object is not extensible",
            ));
        }
        kvs.push((key.clone(), value));
    }
    let mut non_enum = non_enumerable_keys(kvs);
    non_enum.retain(|k| k != key.as_ref());
    if !enumerable {
        non_enum.push(key.to_string());
    }
    set_key_list_field(kvs, NON_ENUM_KEY, non_enum);
    let mut non_writable = key_list_field(kvs, NON_WRITABLE_KEY);
    non_writable.retain(|k| k != key.as_ref());
    if !writable {
        non_writable.push(key.to_string());
    }
    set_key_list_field(kvs, NON_WRITABLE_KEY, non_writable);
    let mut non_config = key_list_field(kvs, NON_CONFIG_KEY);
    non_config.retain(|k| k != key.as_ref());
    if !configurable {
        non_config.push(key.to_string());
    }
    set_key_list_field(kvs, NON_CONFIG_KEY, non_config);
    Ok(())
}

fn js_object_define_property(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [obj, key, desc] => {
            let key_str = match key {
                PrimValue::Str(s) => s.clone(),
                other => Arc::from(js_string(other)),
            };
            match obj {
                PrimValue::AttrSet(kvs) => {
                    let mut out = kvs.clone();
                    define_property_into(&mut out, key_str, desc)?;
                    Ok(PrimValue::AttrSet(out))
                }
                PrimValue::Null => Err(err("Object.defineProperty: target must be an object")),
                _ => Err(err("Object.defineProperty: target must be an object")),
            }
        }
        _ => Err(err("js_object_define_property: expected three arguments")),
    }
}

fn js_object_define_properties(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [obj, props] => {
            let PrimValue::AttrSet(kvs) = obj else {
                return Err(err("Object.defineProperties: target must be an object"));
            };
            let entries = object_entry_list(props)?;
            let mut out = kvs.clone();
            for (key, desc) in entries {
                define_property_into(&mut out, Arc::from(key.as_str()), &desc)?;
            }
            Ok(PrimValue::AttrSet(out))
        }
        _ => Err(err("js_object_define_properties: expected two arguments")),
    }
}

fn js_object_get_own_property_descriptor(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [obj, key] => {
            let key_str = match key {
                PrimValue::Str(s) => s.clone(),
                other => Arc::from(js_string(other)),
            };
            if let Some(elems) = array_elements(obj) {
                if let Some(idx) = canonical_index(key_str.as_ref()) {
                    if let Some(val) = elems.get(idx) {
                        return Ok(PrimValue::AttrSet(vec![
                            (Arc::from("value"), val.clone()),
                            (Arc::from("writable"), PrimValue::Bool(true)),
                            (Arc::from("enumerable"), PrimValue::Bool(true)),
                            (Arc::from("configurable"), PrimValue::Bool(true)),
                        ]));
                    }
                }
                if key_str.as_ref() == "length" {
                    return Ok(PrimValue::AttrSet(vec![
                        (Arc::from("value"), PrimValue::Int(elems.len() as i64)),
                        (Arc::from("writable"), PrimValue::Bool(true)),
                        (Arc::from("enumerable"), PrimValue::Bool(false)),
                        (Arc::from("configurable"), PrimValue::Bool(false)),
                    ]));
                }
                return Ok(PrimValue::Null);
            }
            let PrimValue::AttrSet(kvs) = obj else {
                return Ok(PrimValue::Null);
            };
            let Some((_, val)) = kvs.iter().find(|(k, _)| k.as_ref() == key_str.as_ref()) else {
                return Ok(PrimValue::Null);
            };
            if is_internal_key(key_str.as_ref()) {
                return Ok(PrimValue::Null);
            }
            let enumerable = !is_non_enumerable(kvs, key_str.as_ref());
            let writable = !is_non_writable(kvs, key_str.as_ref());
            let configurable = !is_non_configurable(kvs, key_str.as_ref());
            Ok(PrimValue::AttrSet(vec![
                (Arc::from("value"), val.clone()),
                (Arc::from("writable"), PrimValue::Bool(writable)),
                (Arc::from("enumerable"), PrimValue::Bool(enumerable)),
                (Arc::from("configurable"), PrimValue::Bool(configurable)),
            ]))
        }
        _ => Err(err(
            "js_object_get_own_property_descriptor: expected two arguments",
        )),
    }
}

fn js_object_prevent_extensions(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => Ok(add_marker(v, NON_EXT_KEY)),
        _ => Err(err("js_object_prevent_extensions: expected one argument")),
    }
}

fn js_object_is_extensible(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => match v {
            PrimValue::Null => Err(err(
                "js_object_is_extensible: cannot convert null or undefined to object",
            )),
            PrimValue::AttrSet(_) => Ok(PrimValue::Bool(!is_non_extensible_obj(v))),
            _ => Ok(PrimValue::Bool(false)),
        },
        _ => Err(err("js_object_is_extensible: expected one argument")),
    }
}

fn js_object_create(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => match v {
            PrimValue::Null => Ok(PrimValue::AttrSet(Vec::new())),
            PrimValue::AttrSet(_) | PrimValue::List(_) => Err(err(
                "Object.create: prototype objects are not supported (use null)",
            )),
            _ => Err(err("Object.create: prototype must be an object or null")),
        },
        _ => Err(err("js_object_create: expected one argument")),
    }
}

fn js_object_delete(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [obj, key] => {
            let key = match key {
                PrimValue::Str(s) => s.clone(),
                other => Arc::from(js_string(other)),
            };
            if is_sealed_obj(obj) {
                return Ok(obj.clone());
            }
            if let PrimValue::AttrSet(kvs) = obj {
                if is_non_configurable(kvs, key.as_ref()) {
                    return Ok(obj.clone());
                }
            }
            match obj {
                PrimValue::AttrSet(_) => {
                    if array_elements(obj).is_some() {
                        return Err(err("delete on arrays is not supported"));
                    }
                    let PrimValue::AttrSet(kvs) = obj else {
                        unreachable!()
                    };
                    let out: Vec<(Arc<str>, PrimValue)> = kvs
                        .iter()
                        .filter(|(k, _)| k.as_ref() != key.as_ref())
                        .cloned()
                        .collect();
                    Ok(PrimValue::AttrSet(out))
                }
                PrimValue::Null => Err(err(
                    "js_object_delete: cannot delete property of null or undefined",
                )),
                _ => Ok(obj.clone()),
            }
        }
        _ => Err(err("js_object_delete: expected two arguments")),
    }
}

fn js_object_set(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [obj, key, val] => {
            let key_str = match key {
                PrimValue::Str(s) => s.clone(),
                other => Arc::from(js_string(other)),
            };
            if is_frozen_obj(obj) {
                return Ok(obj.clone());
            }
            match obj {
                PrimValue::AttrSet(_) => {
                    if let Some(mut elems) = array_elements(obj) {
                        if is_sealed_obj(obj) || is_non_extensible_obj(obj) {
                            let existing_index = canonical_index(key_str.as_ref())
                                .map(|i| i < elems.len())
                                .unwrap_or(false);
                            if key_str.as_ref() == "length" || !existing_index {
                                return Ok(obj.clone());
                            }
                        }
                        if key_str.as_ref() == "length" {
                            let n = to_number(val);
                            if n.is_nan() || n < 0.0 || n.fract() != 0.0 || n > (u32::MAX as f64) {
                                return Err(err("array length must be a non-negative integer"));
                            }
                            let len = n as usize;
                            if len > 10_000_000 {
                                return Err(err("array length too large"));
                            }
                            if len < elems.len() {
                                elems.truncate(len);
                            } else {
                                elems.resize(len, PrimValue::Null);
                            }
                            return Ok(make_array(elems));
                        }
                        if let Some(idx) = canonical_index(key_str.as_ref()) {
                            if idx > 10_000_000 {
                                return Err(err("array index too large"));
                            }
                            if idx >= elems.len() {
                                elems.resize(idx + 1, PrimValue::Null);
                            }
                            elems[idx] = val.clone();
                            return Ok(make_array(elems));
                        }
                        return Err(err(
                            "js_object_set: only numeric indices and length are supported on arrays",
                        ));
                    }
                    let PrimValue::AttrSet(kvs) = obj else {
                        unreachable!()
                    };
                    let mut out = kvs.clone();
                    if let Some(existing) =
                        out.iter_mut().find(|(k, _)| k.as_ref() == key_str.as_ref())
                    {
                        if is_non_writable(kvs, key_str.as_ref()) {
                            return Ok(obj.clone());
                        }
                        existing.1 = val.clone();
                    } else if is_sealed_obj(obj) || is_non_extensible_obj(obj) {
                        return Ok(obj.clone());
                    } else {
                        out.push((key_str, val.clone()));
                    }
                    Ok(PrimValue::AttrSet(out))
                }
                PrimValue::List(xs) => {
                    let mut elems = xs.clone();
                    if let Some(idx) = canonical_index(key_str.as_ref()) {
                        if idx >= elems.len() {
                            elems.resize(idx + 1, PrimValue::Null);
                        }
                        elems[idx] = val.clone();
                        return Ok(make_array(elems));
                    }
                    Err(err(
                        "js_object_set: only numeric indices are supported on lists",
                    ))
                }
                PrimValue::Null => Err(err(
                    "js_object_set: cannot set property of null or undefined",
                )),
                _ => Ok(obj.clone()),
            }
        }
        _ => Err(err("js_object_set: expected three arguments")),
    }
}

fn js_object_from_entries(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => {
            let entries = array_elements(v)
                .ok_or_else(|| err("Object.fromEntries: expected an array of entries"))?;
            let mut out: Vec<(Arc<str>, PrimValue)> = Vec::with_capacity(entries.len());
            for entry in entries {
                let pair = array_elements(&entry)
                    .ok_or_else(|| err("Object.fromEntries: each entry must be an array pair"))?;
                if pair.len() < 2 {
                    return Err(err("Object.fromEntries: each entry must be an array pair"));
                }
                let key = Arc::from(js_string(&pair[0]).as_str());
                let value = pair[1].clone();
                if let Some(existing) = out.iter_mut().find(|(k, _)| *k == key) {
                    existing.1 = value;
                } else {
                    out.push((key, value));
                }
            }
            Ok(PrimValue::AttrSet(out))
        }
        _ => Err(err("js_object_from_entries: expected one argument")),
    }
}

fn js_array_is_array(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => Ok(PrimValue::Bool(array_elements(v).is_some())),
        _ => Err(err("js_array_is_array: expected one argument")),
    }
}

fn js_array_of(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => {
            let elems =
                array_elements(v).ok_or_else(|| err("Array.of: expected an argument list"))?;
            Ok(make_array(elems))
        }
        _ => Err(err("js_array_of: expected one argument")),
    }
}

fn js_array_construct(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => {
            let items = array_elements(v).ok_or_else(|| err("Array: expected an argument list"))?;
            if items.len() == 1 {
                if let Some(n) = as_number(&items[0]) {
                    if n.is_nan() || n < 0.0 || n.fract() != 0.0 || n > (u32::MAX as f64) {
                        return Err(err("Array: invalid array length"));
                    }
                    let len = n as usize;
                    if len > 10_000_000 {
                        return Err(err("Array: length too large"));
                    }
                    return Ok(make_array(vec![PrimValue::Null; len]));
                }
            }
            Ok(make_array(items))
        }
        _ => Err(err("js_array_construct: expected one argument")),
    }
}

/// Returns the wrapped value of a spread-marker record, if `v` is one.
fn spread_marker(v: &PrimValue) -> Option<&PrimValue> {
    let PrimValue::AttrSet(kvs) = v else {
        return None;
    };
    let marked = kvs
        .iter()
        .any(|(k, val)| k.as_ref() == SPREAD_KEY && matches!(val, PrimValue::Bool(true)));
    if !marked {
        return None;
    }
    kvs.iter()
        .find(|(k, _)| k.as_ref() == "value")
        .map(|(_, val)| val)
}

fn js_array_build(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => {
            let parts =
                array_elements(v).ok_or_else(|| err("js_array_build: expected a list of parts"))?;
            let mut out: Vec<PrimValue> = Vec::new();
            for part in parts {
                if let Some(inner) = spread_marker(&part) {
                    match inner {
                        PrimValue::Str(s) => {
                            out.extend(s.chars().map(|c| make_str(c.to_string())));
                        }
                        PrimValue::AttrSet(_) | PrimValue::List(_) => {
                            if let Some(elems) = array_elements(inner) {
                                out.extend(elems);
                            } else if let PrimValue::List(xs) = inner {
                                out.extend(xs.clone());
                            } else {
                                return Err(err("...spread: value is not iterable"));
                            }
                        }
                        _ => return Err(err("...spread: value is not iterable")),
                    }
                } else {
                    out.push(part);
                }
            }
            Ok(make_array(out))
        }
        _ => Err(err("js_array_build: expected one argument")),
    }
}

fn js_object_build(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => {
            let entries = array_elements(v)
                .ok_or_else(|| err("js_object_build: expected a list of entries"))?;
            let mut out: Vec<(Arc<str>, PrimValue)> = Vec::new();
            let set_key = |out: &mut Vec<(Arc<str>, PrimValue)>, key: Arc<str>, val: PrimValue| {
                if let Some(existing) = out.iter_mut().find(|(k, _)| *k == key) {
                    existing.1 = val;
                } else {
                    out.push((key, val));
                }
            };
            for entry in entries {
                if let Some(spread) = spread_marker(&entry) {
                    match spread {
                        PrimValue::AttrSet(_) => {
                            if let Some(elems) = array_elements(spread) {
                                for (i, val) in elems.into_iter().enumerate() {
                                    set_key(&mut out, Arc::from(i.to_string().as_str()), val);
                                }
                            } else if let PrimValue::AttrSet(src_kvs) = spread {
                                for (k, val) in src_kvs {
                                    if is_internal_key(k) || is_non_enumerable(src_kvs, k.as_ref())
                                    {
                                        continue;
                                    }
                                    set_key(&mut out, k.clone(), val.clone());
                                }
                            }
                        }
                        PrimValue::List(xs) => {
                            for (i, val) in xs.iter().enumerate() {
                                set_key(&mut out, Arc::from(i.to_string().as_str()), val.clone());
                            }
                        }
                        PrimValue::Str(s) => {
                            for (i, u) in s.encode_utf16().enumerate() {
                                set_key(
                                    &mut out,
                                    Arc::from(i.to_string().as_str()),
                                    make_str(units_string(&[u])),
                                );
                            }
                        }
                        _ => {}
                    }
                } else {
                    let PrimValue::AttrSet(kvs) = &entry else {
                        return Err(err("js_object_build: entry must be an object"));
                    };
                    let key_val = kvs
                        .iter()
                        .find(|(k, _)| k.as_ref() == "key")
                        .map(|(_, v)| v.clone())
                        .unwrap_or(PrimValue::Null);
                    let value = kvs
                        .iter()
                        .find(|(k, _)| k.as_ref() == "value")
                        .map(|(_, v)| v.clone())
                        .unwrap_or(PrimValue::Null);
                    let key: Arc<str> = match key_val {
                        PrimValue::Str(s) => s,
                        other => Arc::from(js_string(&other).as_str()),
                    };
                    set_key(&mut out, key, value);
                }
            }
            Ok(PrimValue::AttrSet(out))
        }
        _ => Err(err("js_object_build: expected one argument")),
    }
}

fn js_array_from(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => {
            let elems: Vec<PrimValue> = match v {
                PrimValue::Str(s) => s
                    .chars()
                    .map(|c| make_str(c.to_string()))
                    .collect::<Vec<_>>(),
                _ => {
                    if let Some(elems) = array_elements(v) {
                        elems
                    } else if let PrimValue::AttrSet(kvs) = v {
                        let len = kvs
                            .iter()
                            .find(|(k, _)| k.as_ref() == "length")
                            .map(|(_, lv)| to_number(lv))
                            .unwrap_or(0.0);
                        if !len.is_finite() || len < 0.0 {
                            Vec::new()
                        } else if len > 10_000_000.0 {
                            return Err(err("Array.from: length too large"));
                        } else {
                            let n = len.trunc() as usize;
                            (0..n)
                                .map(|i| {
                                    let key = i.to_string();
                                    kvs.iter()
                                        .find(|(k, _)| k.as_ref() == key)
                                        .map(|(_, val)| val.clone())
                                        .unwrap_or(PrimValue::Null)
                                })
                                .collect()
                        }
                    } else {
                        return Err(err("Array.from: value is not iterable or array-like"));
                    }
                }
            };
            Ok(make_array(elems))
        }
        _ => Err(err("js_array_from: expected one argument")),
    }
}

fn js_number_is_nan(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => Ok(PrimValue::Bool(
            matches!(v, PrimValue::Float(f) if f.is_nan()),
        )),
        _ => Err(err("js_number_is_nan: expected one argument")),
    }
}

fn js_number_is_finite(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => Ok(PrimValue::Bool(match v {
            PrimValue::Int(_) => true,
            PrimValue::Float(f) => f.is_finite(),
            _ => false,
        })),
        _ => Err(err("js_number_is_finite: expected one argument")),
    }
}

fn js_number_is_integer(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => Ok(PrimValue::Bool(match v {
            PrimValue::Int(_) => true,
            PrimValue::Float(f) => f.is_finite() && f.fract() == 0.0,
            _ => false,
        })),
        _ => Err(err("js_number_is_integer: expected one argument")),
    }
}

fn js_number_is_safe_integer(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    const MAX_SAFE: f64 = 9_007_199_254_740_991.0;
    match args {
        [v] => Ok(PrimValue::Bool(match v {
            PrimValue::Int(n) => (*n as f64).abs() <= MAX_SAFE,
            PrimValue::Float(f) => f.is_finite() && f.fract() == 0.0 && f.abs() <= MAX_SAFE,
            _ => false,
        })),
        _ => Err(err("js_number_is_safe_integer: expected one argument")),
    }
}

fn js_string_from_char_codes(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => {
            let values: Vec<PrimValue> = match array_elements(v) {
                Some(elems) => elems,
                None => vec![v.clone()],
            };
            let units: Vec<u16> = values
                .iter()
                .map(|e| ((to_number(e).trunc() as i64 as u32) & 0xFFFF) as u16)
                .collect();
            Ok(make_str(String::from_utf16_lossy(&units)))
        }
        _ => Err(err("js_string_from_char_codes: expected one argument")),
    }
}

fn js_string_from_code_points(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => {
            let values: Vec<PrimValue> = match array_elements(v) {
                Some(elems) => elems,
                None => vec![v.clone()],
            };
            let mut out = String::new();
            for e in &values {
                let n = to_number(e);
                let valid = n.is_finite()
                    && n.fract() == 0.0
                    && n >= 0.0
                    && n <= 0x10FFFF as f64
                    && !((0xD800 as f64)..=(0xDFFF as f64)).contains(&n);
                if !valid {
                    return Err(err("String.fromCodePoint: invalid code point"));
                }
                match char::from_u32(n as u32) {
                    Some(c) => out.push(c),
                    None => return Err(err("String.fromCodePoint: invalid code point")),
                }
            }
            Ok(make_str(out))
        }
        _ => Err(err("js_string_from_code_points: expected one argument")),
    }
}

fn js_math_cbrt(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::cbrt)
}

fn js_math_log2(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::log2)
}

fn js_math_log10(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::log10)
}

fn js_math_asin(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::asin)
}

fn js_math_acos(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::acos)
}

fn js_math_atan(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::atan)
}

fn js_math_log1p(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::ln_1p)
}

fn js_math_expm1(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::exp_m1)
}

fn js_math_sinh(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::sinh)
}

fn js_math_cosh(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::cosh)
}

fn js_math_tanh(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::tanh)
}

fn js_math_asinh(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::asinh)
}

fn js_math_acosh(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::acosh)
}

fn js_math_atanh(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::atanh)
}

fn js_math_atan2(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a, b] => Ok(number_val(to_number(a).atan2(to_number(b)))),
        _ => Err(err("js_math_atan2: expected two arguments")),
    }
}

fn to_uint32_value(n: f64) -> u32 {
    if !n.is_finite() || n == 0.0 {
        0
    } else {
        n.trunc().rem_euclid(4294967296.0) as u32
    }
}

fn js_math_imul(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a, b] => {
            let x = to_uint32_value(to_number(a)) as i32;
            let y = to_uint32_value(to_number(b)) as i32;
            Ok(PrimValue::Int(x.wrapping_mul(y) as i64))
        }
        _ => Err(err("js_math_imul: expected two arguments")),
    }
}

fn js_math_clz32(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => Ok(PrimValue::Int(
            to_uint32_value(to_number(v)).leading_zeros() as i64,
        )),
        _ => Err(err("js_math_clz32: expected one argument")),
    }
}

fn js_math_fround(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, |x| (x as f32) as f64)
}

fn hypot_algorithm(values: &[f64]) -> f64 {
    let mut has_inf = false;
    let mut has_nan = false;
    let mut max = 0.0f64;
    for &x in values {
        if x.is_infinite() {
            has_inf = true;
        } else if x.is_nan() {
            has_nan = true;
        } else {
            let a = x.abs();
            if a > max {
                max = a;
            }
        }
    }
    if has_inf {
        return f64::INFINITY;
    }
    if has_nan {
        return f64::NAN;
    }
    if max == 0.0 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for &x in values {
        let r = x / max;
        sum += r * r;
    }
    max * sum.sqrt()
}

fn js_math_random(_args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    static STATE: AtomicU64 = AtomicU64::new(0);
    let mut state = STATE.load(Ordering::Relaxed);
    if state == 0 {
        state = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0)
            ^ 0x9E37_79B9_7F4A_7C15;
        if state == 0 {
            state = 0x9E37_79B9_7F4A_7C15;
        }
    }
    // SplitMix64: one step per call, top 53 bits give a uniform double.
    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    STATE.store(state, Ordering::Relaxed);
    let value = ((z >> 11) as f64) / ((1u64 << 53) as f64);
    Ok(PrimValue::Float(value))
}

fn js_math_hypot(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a, b] => Ok(number_val(hypot_algorithm(&[to_number(a), to_number(b)]))),
        _ => Err(err("js_math_hypot: expected two arguments")),
    }
}

fn js_math_hypot_args(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => {
            let values: Vec<f64> = match array_elements(v) {
                Some(elems) => elems.iter().map(to_number).collect(),
                None => vec![to_number(v)],
            };
            Ok(number_val(hypot_algorithm(&values)))
        }
        _ => Err(err("js_math_hypot_args: expected one argument")),
    }
}

fn digit_value(c: char) -> Option<u32> {
    c.to_digit(36)
}

fn parse_int_value(text: &str, radix_arg: Option<&PrimValue>) -> f64 {
    let mut radix: i64 = match radix_arg {
        None => 0,
        Some(v) => {
            let n = to_number(v);
            if !n.is_finite() || n == 0.0 {
                0
            } else {
                let m = n.trunc().rem_euclid(4294967296.0);
                (m as u32 as i32) as i64
            }
        }
    };
    let auto_radix = radix == 0;
    if radix == 0 {
        radix = 10;
    } else if radix < 2 || radix > 36 {
        return f64::NAN;
    }
    let t = js_trim_start(text);
    let (sign, rest) = match t.strip_prefix('-') {
        Some(r) => (-1.0, r),
        None => (1.0, t.strip_prefix('+').unwrap_or(t)),
    };
    let mut digits = rest;
    if (radix == 16 || auto_radix) && (rest.starts_with("0x") || rest.starts_with("0X")) {
        radix = 16;
        digits = &rest[2..];
    }
    let mut value = 0.0f64;
    let mut any = false;
    for c in digits.chars() {
        let Some(d) = digit_value(c) else { break };
        if d >= radix as u32 {
            break;
        }
        value = value * radix as f64 + d as f64;
        any = true;
    }
    if !any {
        return f64::NAN;
    }
    sign * value
}

fn js_parse_int(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => Ok(number_val(parse_int_value(&js_string(v), None))),
        _ => Err(err("js_parse_int: expected one argument")),
    }
}

fn js_parse_int_radix(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v, r] => Ok(number_val(parse_int_value(&js_string(v), Some(r)))),
        _ => Err(err("js_parse_int_radix: expected two arguments")),
    }
}

fn parse_float_value(text: &str) -> f64 {
    let t = js_trim_start(text);
    if t.starts_with("Infinity") || t.starts_with("+Infinity") {
        return f64::INFINITY;
    }
    if t.starts_with("-Infinity") {
        return f64::NEG_INFINITY;
    }
    let bytes = t.as_bytes();
    let mut i = 0;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        i += 1;
    }
    let int_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    let mut has_digits = i > int_start;
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        let frac_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        has_digits |= i > frac_start;
    }
    if !has_digits {
        return f64::NAN;
    }
    let mut end = i;
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        let mut j = i + 1;
        if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
            j += 1;
        }
        let exp_start = j;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j > exp_start {
            end = j;
        }
    }
    t[..end].parse::<f64>().unwrap_or(f64::NAN)
}

fn js_parse_float(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => Ok(number_val(parse_float_value(&js_string(v)))),
        _ => Err(err("js_parse_float: expected one argument")),
    }
}

fn js_is_nan(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => Ok(PrimValue::Bool(to_number(v).is_nan())),
        _ => Err(err("js_is_nan: expected one argument")),
    }
}

fn js_is_finite(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => Ok(PrimValue::Bool(to_number(v).is_finite())),
        _ => Err(err("js_is_finite: expected one argument")),
    }
}

fn uri_component_unescaped(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '!' | '~' | '*' | '\'' | '(' | ')')
}

fn uri_unescaped(c: char) -> bool {
    uri_component_unescaped(c)
        || matches!(
            c,
            ';' | '/' | '?' | ':' | '@' | '&' | '=' | '+' | '$' | ',' | '#'
        )
}

fn percent_encode(s: &str, keep: fn(char) -> bool) -> String {
    let mut out = String::new();
    for ch in s.chars() {
        if ch.is_ascii() && keep(ch) {
            out.push(ch);
        } else {
            let mut buf = [0u8; 4];
            for b in ch.encode_utf8(&mut buf).as_bytes() {
                out.push_str(&format!("%{:02X}", b));
            }
        }
    }
    out
}

fn hex_digit(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode(s: &str, keep_reserved: bool) -> Result<String, DnxError> {
    let mut out = String::new();
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let mut decoded: Vec<u8> = Vec::new();
            let mut tokens: Vec<String> = Vec::new();
            while i < bytes.len() && bytes[i] == b'%' {
                if i + 2 >= bytes.len() {
                    return Err(err("URIError: malformed URI sequence"));
                }
                let Some(hi) = hex_digit(bytes[i + 1]) else {
                    return Err(err("URIError: malformed URI sequence"));
                };
                let Some(lo) = hex_digit(bytes[i + 2]) else {
                    return Err(err("URIError: malformed URI sequence"));
                };
                decoded.push((hi << 4) | lo);
                tokens.push(s[i..i + 3].to_string());
                i += 3;
            }
            let text = std::str::from_utf8(&decoded)
                .map_err(|_| err("URIError: malformed URI sequence"))?;
            let mut pos = 0usize;
            for ch in text.chars() {
                let width = ch.len_utf8();
                if keep_reserved
                    && matches!(
                        ch,
                        ';' | '/' | '?' | ':' | '@' | '&' | '=' | '+' | '$' | ',' | '#'
                    )
                {
                    for token in &tokens[pos..pos + width] {
                        out.push_str(token);
                    }
                } else {
                    out.push(ch);
                }
                pos += width;
            }
        } else {
            let ch = s[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Ok(out)
}

fn js_encode_uri_component(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => Ok(make_str(percent_encode(
            &js_string(v),
            uri_component_unescaped,
        ))),
        _ => Err(err("js_encode_uri_component: expected one argument")),
    }
}

fn js_encode_uri(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => Ok(make_str(percent_encode(&js_string(v), uri_unescaped))),
        _ => Err(err("js_encode_uri: expected one argument")),
    }
}

fn js_decode_uri_component(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => Ok(make_str(percent_decode(&js_string(v), false)?)),
        _ => Err(err("js_decode_uri_component: expected one argument")),
    }
}

fn js_decode_uri(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => Ok(make_str(percent_decode(&js_string(v), true)?)),
        _ => Err(err("js_decode_uri: expected one argument")),
    }
}

fn math_unary(args: &[PrimValue], f: impl Fn(f64) -> f64) -> Result<PrimValue, DnxError> {
    match args {
        [v] => Ok(number_val(f(to_number(v)))),
        _ => Err(err("js math: expected one argument")),
    }
}

fn js_math_max(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a, b] => {
            let x = to_number(a);
            let y = to_number(b);
            Ok(number_val(if x.is_nan() || y.is_nan() {
                f64::NAN
            } else if x == 0.0 && y == 0.0 {
                if x.is_sign_positive() || y.is_sign_positive() {
                    0.0
                } else {
                    -0.0
                }
            } else if x >= y {
                x
            } else {
                y
            }))
        }
        _ => Err(err("js_math_max: expected two arguments")),
    }
}

fn js_math_min(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a, b] => {
            let x = to_number(a);
            let y = to_number(b);
            Ok(number_val(if x.is_nan() || y.is_nan() {
                f64::NAN
            } else if x == 0.0 && y == 0.0 {
                if x.is_sign_negative() || y.is_sign_negative() {
                    -0.0
                } else {
                    0.0
                }
            } else if x <= y {
                x
            } else {
                y
            }))
        }
        _ => Err(err("js_math_min: expected two arguments")),
    }
}

fn js_math_pow(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a, b] => Ok(number_val(js_pow(to_number(a), to_number(b)))),
        _ => Err(err("js_math_pow: expected two arguments")),
    }
}

fn js_math_abs(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::abs)
}

fn js_math_floor(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::floor)
}

fn js_math_ceil(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::ceil)
}

fn js_math_round(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, |x| {
        if x.is_nan() || x.is_infinite() || x == 0.0 || x.abs() >= 4503599627370496.0 {
            return x;
        }
        if x > 0.0 && x < 0.5 {
            return 0.0;
        }
        if x < 0.0 && x >= -0.5 {
            return -0.0;
        }
        (x + 0.5).floor()
    })
}

fn js_math_trunc(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::trunc)
}

fn js_math_sqrt(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::sqrt)
}

fn js_math_sign(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, |x| {
        if x.is_nan() {
            f64::NAN
        } else if x > 0.0 {
            1.0
        } else if x < 0.0 {
            -1.0
        } else {
            x
        }
    })
}

fn js_math_sin(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::sin)
}

fn js_math_cos(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::cos)
}

fn js_math_tan(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::tan)
}

fn js_math_log(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::ln)
}

fn js_math_exp(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    math_unary(args, f64::exp)
}

fn js_neg(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a] => Ok(number_val(-to_number(a))),
        _ => Err(err("js_neg: expected one argument")),
    }
}

fn js_pos(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a] => Ok(number_val(to_number(a))),
        _ => Err(err("js_pos: expected one argument")),
    }
}

fn to_int32(v: &PrimValue) -> Option<i32> {
    let n = to_number(v);
    if !n.is_finite() || n == 0.0 {
        return Some(0);
    }
    let t = n.trunc();
    let m = t.rem_euclid(4294967296.0);
    Some(m as u32 as i32)
}

fn bitop(args: &[PrimValue], op: impl Fn(i32, i32) -> i32) -> Result<PrimValue, DnxError> {
    match args {
        [a, b] => Ok(PrimValue::Int(op(
            to_int32(a).ok_or_else(|| err("js bitwise: expected numbers"))?,
            to_int32(b).ok_or_else(|| err("js bitwise: expected numbers"))?,
        ) as i64)),
        _ => Err(err("js bitwise: expected two arguments")),
    }
}

fn js_bit_and(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    bitop(args, |a, b| a & b)
}

fn js_bit_or(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    bitop(args, |a, b| a | b)
}

fn js_bit_xor(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    bitop(args, |a, b| a ^ b)
}

fn js_bit_not(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [v] => Ok(PrimValue::Int((!to_int32(v).unwrap_or(0)) as i64)),
        _ => Err(err("js_bit_not: expected one argument")),
    }
}

fn js_in(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [key, obj] => {
            let key_s = js_string(key);
            let has = match obj {
                PrimValue::AttrSet(kvs) => {
                    if let Some(elems) = array_elements(obj) {
                        if key_s == "length" {
                            true
                        } else if let Some(i) = canonical_index(&key_s) {
                            i < elems.len()
                        } else {
                            false
                        }
                    } else {
                        kvs.iter().any(|(k, _)| k.as_ref() == key_s.as_str())
                    }
                }
                _ => return Err(err("js_in: right operand must be an object")),
            };
            Ok(PrimValue::Bool(has))
        }
        _ => Err(err("js_in: expected two arguments")),
    }
}

fn shift_count(v: &PrimValue) -> Option<u32> {
    to_int32(v).map(|n| (n as u32) & 31)
}

fn js_shl(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a, b] => {
            let x = to_int32(a).ok_or_else(|| err("js_shl: expected numbers"))?;
            let s = shift_count(b).ok_or_else(|| err("js_shl: expected numbers"))?;
            Ok(PrimValue::Int((((x as u32) << s) as i32) as i64))
        }
        _ => Err(err("js_shl: expected two arguments")),
    }
}

fn js_shr(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a, b] => {
            let x = to_int32(a).ok_or_else(|| err("js_shr: expected numbers"))?;
            let s = shift_count(b).ok_or_else(|| err("js_shr: expected numbers"))?;
            Ok(PrimValue::Int((x >> s) as i64))
        }
        _ => Err(err("js_shr: expected two arguments")),
    }
}

fn js_ushr(args: &[PrimValue]) -> Result<PrimValue, DnxError> {
    match args {
        [a, b] => {
            let x = to_int32(a).ok_or_else(|| err("js_ushr: expected numbers"))?;
            let s = shift_count(b).ok_or_else(|| err("js_ushr: expected numbers"))?;
            Ok(PrimValue::Int(((x as u32) >> s) as i64))
        }
        _ => Err(err("js_ushr: expected two arguments")),
    }
}

#[allow(dead_code)]
fn _unused_lower_marker(_: LowerError) {}
