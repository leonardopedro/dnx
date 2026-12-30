use dnx_js::compile_js_source;
use dnx_js::ir::{CoreExpr, Literal, LowerError};
use dnx_js::{compile_js_to_ast, eval_js_source, render_error};
use dnx_lang::runtime::NixEvalResult;

fn walk(expr: &CoreExpr, f: &mut impl FnMut(&CoreExpr)) {
    f(expr);
    match expr {
        CoreExpr::Lit(_) | CoreExpr::Var(_) => {}
        CoreExpr::Lam(_, body)
        | CoreExpr::Fix(body)
        | CoreExpr::UnaryOp(_, body)
        | CoreExpr::FieldAccess(body, _) => walk(body, f),
        CoreExpr::App(a, b) | CoreExpr::BinOp(_, a, b) | CoreExpr::Index(a, b) => {
            walk(a, f);
            walk(b, f);
        }
        CoreExpr::Let(_, val, body) => {
            walk(val, f);
            walk(body, f);
        }
        CoreExpr::If(c, t, e) => {
            walk(c, f);
            walk(t, f);
            walk(e, f);
        }
        CoreExpr::Record(fields) => {
            for v in fields.values() {
                walk(v, f);
            }
        }
        CoreExpr::List(items) => {
            for v in items {
                walk(v, f);
            }
        }
        CoreExpr::Effect(_, args) => {
            for v in args {
                walk(v, f);
            }
        }
    }
}

fn has_var(expr: &CoreExpr, name: &str) -> bool {
    let mut found = false;
    walk(expr, &mut |e| {
        if matches!(e, CoreExpr::Var(v) if v == name) {
            found = true;
        }
    });
    found
}

fn eval(src: &str) -> NixEvalResult {
    match eval_js_source(src, "eval.js") {
        NixEvalResult::Error(e) => panic!("eval failed for {src:?}: {e}"),
        other => other,
    }
}

fn show(r: &NixEvalResult) -> String {
    match r {
        NixEvalResult::Int(n) => format!("Int({n})"),
        NixEvalResult::Float(f) => format!("Float({f})"),
        NixEvalResult::Str(s) => format!("Str({s:?})"),
        NixEvalResult::Bool(b) => format!("Bool({b})"),
        NixEvalResult::Null => "Null".into(),
        NixEvalResult::List(xs) => format!("List({xs:?})"),
        NixEvalResult::AttrSet(kv) => format!("AttrSet({kv:?})"),
        NixEvalResult::Lambda(_) => "Lambda".into(),
        NixEvalResult::Error(e) => format!("Error({e})"),
    }
}

#[test]
fn typescript_phi_merges_if_assignment() {
    let src = r#"
        function absDiff(a: number, b: number): number {
            let diff = 0;
            if (a > b) { diff = a - b; } else { diff = b - a; }
            return diff;
        }
    "#;
    let expr = compile_js_source(src, "absDiff.ts").expect("TypeScript must lower");
    assert!(matches!(expr, CoreExpr::Let(ref name, _, _) if name == "absDiff"));
    assert!(has_var(&expr, "$phi_join"));
    assert!(has_var(&expr, "diff$phi"));
    assert!(!matches!(expr, CoreExpr::Lit(Literal::Null)));
}

#[test]
fn while_desugars_to_fix_with_loop_state() {
    let src = r#"
        function count() {
            let i = 0;
            while (i < 3) { i = i + 1; }
            return i;
        }
    "#;
    let expr = compile_js_source(src, "count.js").expect("while must lower");
    let mut has_fix = false;
    let mut has_loop_phi = false;
    walk(&expr, &mut |e| match e {
        CoreExpr::Fix(_) => has_fix = true,
        CoreExpr::Var(v) if v.contains("$loop") => has_loop_phi = true,
        _ => {}
    });
    assert!(has_fix, "while must emit a Fix node");
    assert!(
        has_loop_phi,
        "loop state must pass through a loop parameter"
    );
}

#[test]
fn for_and_do_while_lower_to_fix_loops() {
    let src = r#"
        function sumFor(n) {
            let s = 0;
            for (let i = 0; i < n; i++) { s = s + i; }
            return s;
        }
        function doCount(n) {
            let i = 0;
            do { i = i + 1; } while (i < n);
            return i;
        }
    "#;
    let expr = compile_js_source(src, "loops.js").expect("for/do-while must lower");
    let mut fixes = 0;
    let mut has_for_loop = false;
    let mut has_while_loop = false;
    walk(&expr, &mut |e| match e {
        CoreExpr::Fix(_) => fixes += 1,
        CoreExpr::Var(v) if v.contains("$for_loop") => has_for_loop = true,
        CoreExpr::Var(v) if v.contains("$while_loop") => has_while_loop = true,
        _ => {}
    });
    assert!(
        fixes >= 2,
        "for/do-while loops must emit Fix nodes (plus function declarations), got {fixes}"
    );
    assert!(has_for_loop);
    assert!(has_while_loop, "do-while desugars to the while loop shape");
}

#[test]
fn typescript_arrow_object_list_and_effect() {
    let src = r#"
        const f = (x: number) => ({ v: x, a: [x + 1] });
        const g = dnx.effect("fetch", f(2).v);
    "#;
    let expr = compile_js_source(src, "values.ts").expect("TS expressions must lower");
    let mut record_keys = None;
    let mut effect_name = None;
    walk(&expr, &mut |e| match e {
        CoreExpr::Record(fields) => {
            record_keys = Some(fields.keys().cloned().collect::<Vec<_>>());
        }
        CoreExpr::Effect(name, _) => effect_name = Some(name.clone()),
        _ => {}
    });
    assert_eq!(record_keys, Some(vec!["a".to_string(), "v".to_string()]));
    assert_eq!(effect_name.as_deref(), Some("fetch"));
}

#[test]
fn template_literals_update_and_unary_lower() {
    let src = r#"
        function f(name) {
            let n = 1;
            n++;
            --n;
            void n;
            return `${name}:${n}:${typeof name}`;
        }
    "#;
    let expr = compile_js_source(src, "ops.js").expect("template/update must lower");
    let mut has_typeof = false;
    let mut has_add = false;
    walk(&expr, &mut |e| match e {
        CoreExpr::UnaryOp(dnx_js::ir::UnaryOp::Typeof, _) => has_typeof = true,
        CoreExpr::BinOp(dnx_js::ir::BinOp::Add, _, _) => has_add = true,
        _ => {}
    });
    assert!(has_typeof);
    assert!(has_add);
}

#[test]
fn property_mutation_is_refused_with_span() {
    let src = "function f() {\n  let obj = {};\n  obj.a.x = 1;\n  return obj;\n}\n";
    let err = compile_js_source(src, "mut.js").expect_err("shared mutation must be refused");
    assert!(
        matches!(err, LowerError::ImpureMutation { .. }),
        "got {err:?}"
    );
    let rendered = render_error(src, "mut.js", &err);
    assert!(rendered.starts_with("mut.js:3:3:"), "got {rendered}");
}

#[test]
fn object_and_array_destructuring_lower_to_projections() {
    let src = r#"
        const obj = { a: 1, b: 2 };
        const { a, b: renamed } = obj;
        const [x, y] = [3, 4];
        const nested = { inner: { z: 5 } };
        const { inner: { z } } = nested;
        const out = [a, renamed, x, y, z];
    "#;
    let expr = compile_js_source(src, "destructure.js").expect("destructuring must lower");
    for name in ["a", "renamed", "x", "y", "z"] {
        assert!(has_var(&expr, name), "missing destructured binding {name}");
    }
    let mut field_keys = Vec::new();
    let mut has_index = false;
    walk(&expr, &mut |e| match e {
        CoreExpr::FieldAccess(_, key) => field_keys.push(key.clone()),
        CoreExpr::Index(_, _) => has_index = true,
        _ => {}
    });
    for key in ["a", "b", "inner", "z"] {
        assert!(
            field_keys.iter().any(|k| k == key),
            "missing projection key {key} in {field_keys:?}"
        );
    }
    assert!(has_index, "array destructuring must use Index");
}

#[test]
fn destructuring_defaults_lower_and_apply() {
    let src = "const { a = 1 } = { a: null }; const [x = 2] = [null]; a + x;";
    let expr = compile_js_source(src, "default.js").expect("defaults must lower");
    assert!(has_var(&expr, "a"));
    assert!(has_var(&expr, "x"));
    let result = eval(src);
    assert!(
        matches!(result, NixEvalResult::Int(3)),
        "default eval: {}",
        show(&result)
    );
}

#[test]
fn parameter_destructuring_and_defaults_work() {
    let src = r#"
        function f({ a, b = 2 }, [x, y = 5]) { return a + b + x + y; }
        function inc(n = 10) { return n + 1; }
        function add(a, b = a) { return a + b; }
        const g = ([p, q]) => p + q;
        f({ a: 1, b: null }, [4, 9]) + inc() + add(3, null) + g([2, 3]);
    "#;
    let result = eval(src);
    assert!(
        matches!(result, NixEvalResult::Int(38)),
        "param destructuring eval: {}",
        show(&result)
    );
}

#[test]
fn unsupported_constructs_report_locations() {
    let src = "function f() {\n  for (const x in [1]) {}\n}\n";
    let err = compile_js_source(src, "bad.js").expect_err("for-in must be refused");
    assert!(matches!(err, LowerError::Unsupported { .. }), "got {err:?}");
    let rendered = render_error(src, "bad.js", &err);
    assert!(rendered.starts_with("bad.js:2:3:"), "got {rendered}");
}

#[test]
fn parse_errors_report_locations() {
    let src = "const x = ;\n";
    let err = compile_js_source(src, "parse.js").expect_err("syntax error must fail");
    assert!(matches!(err, LowerError::ParseErrors(_)), "got {err:?}");
    let rendered = render_error(src, "parse.js", &err);
    assert!(rendered.starts_with("parse.js:1:"), "got {rendered}");
    assert!(rendered.contains("const x = ;"), "got {rendered}");
}

#[test]
fn switch_cases_fallthrough_and_break() {
    let cases = [
        (
            "let r=0; switch(1){ case 1: r=r+1; case 2: r=r+2; break; default: r=r+10; } r;",
            3,
        ),
        (
            "let r=0; switch(9){ case 1: r=r+1; break; default: r=r+10; } r;",
            10,
        ),
        (
            "let r=0; switch(1){ case 1: switch(2){ case 2: r=5; break; } r=r+1; break; } r;",
            6,
        ),
        ("let r=0; switch(2){ default: r=10; case 1: r=r+1; } r;", 11),
        ("let r=0; switch(1){ default: r=10; case 1: r=r+1; } r;", 1),
    ];
    for (src, expected) in cases {
        let result = eval(src);
        assert!(
            matches!(result, NixEvalResult::Int(n) if n == expected),
            "switch eval for {src:?}: {}",
            show(&result)
        );
    }
}

#[test]
fn break_outside_switch_and_in_loops_are_refused() {
    let err = compile_js_source("break;", "break.js").expect_err("bare break must fail");
    assert!(matches!(err, LowerError::Unsupported { .. }), "got {err:?}");
    let err = compile_js_source("while (false) { break; }", "loop-break.js")
        .expect_err("loop break must fail");
    assert!(matches!(err, LowerError::Unsupported { .. }), "got {err:?}");
}

#[test]
fn backend_lowers_to_linear_dnx_ast() {
    let src = "function add(a, b) { return a + b; }\nconst x = add(2, 3);\nx;";
    let ast = compile_js_to_ast(src, "ast.js").expect("dnx ast lowering must succeed");
    assert!(!format!("{ast:?}").is_empty());
}

#[test]
fn runtime_arithmetic_strings_and_conditionals() {
    assert!(matches!(
        eval("const x = 2 + 3 * 4; x;"),
        NixEvalResult::Int(14)
    ));
    assert!(matches!(
        eval("const a = 5 / 2; a;"),
        NixEvalResult::Float(f) if (f - 2.5).abs() < 1e-9
    ));
    assert!(matches!(eval("const x = 5 % 3; x;"), NixEvalResult::Int(2)));
    assert!(matches!(
        eval("const s = 'a' + 1; s;"),
        NixEvalResult::Str(s) if &*s == "a1"
    ));
    assert!(matches!(
        eval("const x = 1 < 2 ? 'yes' : 'no'; x;"),
        NixEvalResult::Str(s) if &*s == "yes"
    ));
    assert!(matches!(
        eval("const x = !0; x;"),
        NixEvalResult::Bool(true)
    ));
    assert!(matches!(
        eval("const x = 1 === 1; x;"),
        NixEvalResult::Bool(true)
    ));
    assert!(matches!(
        eval("const x = 1 == '1'; x;"),
        NixEvalResult::Bool(true)
    ));
    assert!(matches!(
        eval("const x = (5 & 3) + (1 << 2); x;"),
        NixEvalResult::Int(5)
    ));
}

#[test]
fn runtime_functions_closures_records_and_lists() {
    assert!(matches!(
        eval("function add(a, b) { return a + b; } add(2, 3);"),
        NixEvalResult::Int(5)
    ));
    assert!(matches!(
        eval("const make = (x) => (y) => x + y; const f = make(10); f(5);"),
        NixEvalResult::Int(15)
    ));
    let obj = eval("const o = { a: 1, b: 2 }; o.a + o.b;");
    assert!(
        matches!(obj, NixEvalResult::Int(3)),
        "obj eval: {}",
        show(&obj)
    );

    let list = eval("const xs = [10, 20, 30]; xs[1];");
    assert!(
        matches!(list, NixEvalResult::Int(20)),
        "list eval: {}",
        show(&list)
    );

    let destructured = eval(
        "const o = { a: 1, b: 2 }; const { a, b: c } = o; \
         const [x, y] = [10, 20]; a + c + x + y;",
    );
    assert!(
        matches!(destructured, NixEvalResult::Int(33)),
        "destructure eval: {}",
        show(&destructured)
    );

    let tpl = eval("const name = 'world'; `hi ${name}!`;");
    assert!(
        matches!(&tpl, NixEvalResult::Str(s) if &**s == "hi world!"),
        "template eval: {}",
        show(&tpl)
    );
}

#[test]
fn runtime_loops() {
    let result =
        eval("function count(n) { let i = 0; while (i < n) { i = i + 1; } return i; } count(3);");
    assert!(
        matches!(result, NixEvalResult::Int(3)),
        "while eval: {}",
        show(&result)
    );
    let for_sum = eval(
        "function sum(n) { let s = 0; for (let i = 0; i < n; i++) { s = s + i; } return s; } sum(5);",
    );
    assert!(
        matches!(for_sum, NixEvalResult::Int(10)),
        "for eval: {}",
        show(&for_sum)
    );
    let do_count = eval(
        "function count(n) { let i = 0; do { i = i + 1; } while (i < n); return i; } count(3);",
    );
    assert!(
        matches!(do_count, NixEvalResult::Int(3)),
        "do-while eval: {}",
        show(&do_count)
    );
    let mixed = eval(
        "function sum(n) { let total = 0; for (let i = 0; i < n; i++) { total = total + i; } return total; } \
         const obj = { a: 1 }; const [x, y] = [10, 20]; sum(5) + obj.a + x + y;",
    );
    assert!(
        matches!(mixed, NixEvalResult::Int(41)),
        "mixed loop/index eval: {}",
        show(&mixed)
    );
}

#[test]
fn runtime_recursion_undefined_and_arrow_loop() {
    let fact = eval("function fact(n) { if (n <= 1) return 1; return n * fact(n - 1); } fact(5);");
    assert!(
        matches!(fact, NixEvalResult::Int(120)),
        "recursion eval: {}",
        show(&fact)
    );
    let named_expr =
        eval("const r = (function fact(n) { return n <= 1 ? 1 : n * fact(n - 1); })(5); r;");
    assert!(
        matches!(named_expr, NixEvalResult::Int(120)),
        "named function expression eval: {}",
        show(&named_expr)
    );
    let literal_recursion =
        eval("function count(n) { if (n <= 0) return 0; return 1 + count(n - 1); } count(5);");
    assert!(
        matches!(literal_recursion, NixEvalResult::Int(5)),
        "literal arithmetic recursion eval: {}",
        show(&literal_recursion)
    );
    let arrow_loop =
        eval("const f = (n) => { let i = 0; while (i < n) { i = i + 1; } return i; }; f(3);");
    assert!(
        matches!(arrow_loop, NixEvalResult::Int(3)),
        "arrow loop eval: {}",
        show(&arrow_loop)
    );
    assert!(matches!(eval("undefined;"), NixEvalResult::Null));
    assert!(matches!(
        eval("null === undefined;"),
        NixEvalResult::Bool(true)
    ));
}

#[test]
fn runtime_length_and_array_records() {
    let array_length = eval("let a = [1, 2, 3]; a.length;");
    assert!(
        matches!(array_length, NixEvalResult::Int(3)),
        "array length eval: {}",
        show(&array_length)
    );
    let string_length = eval("'hello'.length;");
    assert!(
        matches!(string_length, NixEvalResult::Int(5)),
        "string length eval: {}",
        show(&string_length)
    );
    let object_length = eval("let o = { length: 7 }; o.length;");
    assert!(
        matches!(object_length, NixEvalResult::Int(7)),
        "object length eval: {}",
        show(&object_length)
    );
    let array_index = eval("let a = [10, 20, 30]; a[1];");
    assert!(
        matches!(array_index, NixEvalResult::Int(20)),
        "array index eval: {}",
        show(&array_index)
    );
    let dynamic_index = eval("let a = [10, 20, 30]; let i = 1; a[i];");
    assert!(
        matches!(dynamic_index, NixEvalResult::Int(20)),
        "dynamic array index eval: {}",
        show(&dynamic_index)
    );
    let dynamic_string_index = eval("let s = 'abc'; let i = 1; s[i];");
    assert!(
        matches!(&dynamic_string_index, NixEvalResult::Str(s) if &**s == "b"),
        "dynamic string index eval: {}",
        show(&dynamic_string_index)
    );
    let array_concat = eval("'a' + [1, 2];");
    assert!(
        matches!(&array_concat, NixEvalResult::Str(s) if &**s == "a1,2"),
        "array string eval: {}",
        show(&array_concat)
    );
}

#[test]
fn runtime_math_and_conversions() {
    let max = eval("Math.max(3, 7, 2);");
    assert!(matches!(max, NixEvalResult::Int(7)), "max: {}", show(&max));
    let min = eval("Math.min(3, 7, 2);");
    assert!(matches!(min, NixEvalResult::Int(2)), "min: {}", show(&min));
    let abs = eval("Math.abs(-5);");
    assert!(matches!(abs, NixEvalResult::Int(5)), "abs: {}", show(&abs));
    let floor = eval("Math.floor(3.7);");
    assert!(
        matches!(floor, NixEvalResult::Int(3)),
        "floor: {}",
        show(&floor)
    );
    let ceil = eval("Math.ceil(3.2);");
    assert!(
        matches!(ceil, NixEvalResult::Int(4)),
        "ceil: {}",
        show(&ceil)
    );
    let round = eval("Math.round(2.5);");
    assert!(
        matches!(round, NixEvalResult::Int(3)),
        "round: {}",
        show(&round)
    );
    let trunc = eval("Math.trunc(-2.7);");
    assert!(
        matches!(trunc, NixEvalResult::Int(-2)),
        "trunc: {}",
        show(&trunc)
    );
    let sqrt = eval("Math.sqrt(16);");
    assert!(
        matches!(sqrt, NixEvalResult::Int(4)),
        "sqrt: {}",
        show(&sqrt)
    );
    let pow = eval("Math.pow(2, 10);");
    assert!(
        matches!(pow, NixEvalResult::Int(1024)),
        "pow: {}",
        show(&pow)
    );
    let pi = eval("Math.PI > 3 && Math.PI < 4;");
    assert!(matches!(pi, NixEvalResult::Bool(true)), "pi: {}", show(&pi));
    let basic = eval("parseInt('42');");
    assert!(
        matches!(basic, NixEvalResult::Int(42)),
        "parseInt: {}",
        show(&basic)
    );
    let radix = eval("parseInt('ff', 16);");
    assert!(
        matches!(radix, NixEvalResult::Int(255)),
        "parseInt radix: {}",
        show(&radix)
    );
    let trailing = eval("parseInt('12px');");
    assert!(
        matches!(trailing, NixEvalResult::Int(12)),
        "parseInt trailing: {}",
        show(&trailing)
    );
    let bad = eval("parseInt('nope');");
    assert!(
        matches!(&bad, NixEvalResult::Float(f) if f.is_nan()),
        "parseInt bad: {}",
        show(&bad)
    );
    let float = eval("parseFloat('3.5rem');");
    assert!(
        matches!(float, NixEvalResult::Float(f) if (f - 3.5).abs() < 1e-12),
        "parseFloat: {}",
        show(&float)
    );
    let stringified = eval("String(42);");
    assert!(
        matches!(&stringified, NixEvalResult::Str(s) if &**s == "42"),
        "String: {}",
        show(&stringified)
    );
    let number = eval("Number('42');");
    assert!(
        matches!(number, NixEvalResult::Int(42)),
        "Number: {}",
        show(&number)
    );
    let boolean = eval("Boolean(0);");
    assert!(
        matches!(boolean, NixEvalResult::Bool(false)),
        "Boolean: {}",
        show(&boolean)
    );
    let nan = eval("isNaN(parseInt('x'));");
    assert!(
        matches!(nan, NixEvalResult::Bool(true)),
        "isNaN: {}",
        show(&nan)
    );
    let finite = eval("isFinite(10);");
    assert!(
        matches!(finite, NixEvalResult::Bool(true)),
        "isFinite: {}",
        show(&finite)
    );
}

#[test]
fn runtime_array_push_and_json_stringify() {
    let pushed = eval("let a = [1, 2, 3]; a.push(4); a.length;");
    assert!(
        matches!(pushed, NixEvalResult::Int(4)),
        "push length: {}",
        show(&pushed)
    );
    let pushed_value = eval("let a = [1, 2]; a.push(3); a[2];");
    assert!(
        matches!(pushed_value, NixEvalResult::Int(3)),
        "push value: {}",
        show(&pushed_value)
    );
    let obj = eval("JSON.stringify({a: 1});");
    assert!(
        matches!(&obj, NixEvalResult::Str(s) if &**s == "{\"a\":1}"),
        "json object: {}",
        show(&obj)
    );
    let arr = eval("JSON.stringify([1, 'x', true, null]);");
    assert!(
        matches!(&arr, NixEvalResult::Str(s) if &**s == "[1,\"x\",true,null]"),
        "json array: {}",
        show(&arr)
    );
    let nested = eval("JSON.stringify({a: [1, 2], b: 'q'});");
    assert!(
        matches!(&nested, NixEvalResult::Str(s) if &**s == "{\"a\":[1,2],\"b\":\"q\"}"),
        "json nested: {}",
        show(&nested)
    );
    let pushed_refused = compile_js_source("let a = [1]; let n = a.push(2); n;", "push.js");
    assert!(pushed_refused.is_err());
}

#[test]
fn runtime_json_parse() {
    let obj = eval("JSON.parse('{\"a\":1,\"b\":\"x\"}').a;");
    assert!(
        matches!(obj, NixEvalResult::Int(1)),
        "json parse object: {}",
        show(&obj)
    );
    let arr = eval("JSON.parse('[1,2,3]')[1];");
    assert!(
        matches!(arr, NixEvalResult::Int(2)),
        "json parse array: {}",
        show(&arr)
    );
    let len = eval("JSON.parse('[1,2,3]').length;");
    assert!(
        matches!(len, NixEvalResult::Int(3)),
        "json parse length: {}",
        show(&len)
    );
    let str = eval("JSON.parse('\"a' + String.fromCharCode(92) + 'nb\"');");
    assert!(
        matches!(&str, NixEvalResult::Str(s) if &**s == "a\nb"),
        "json parse escapes: {}",
        show(&str)
    );
    let nested = eval("JSON.parse('{\"a\":[true,null]}').a[0];");
    assert!(
        matches!(nested, NixEvalResult::Bool(true)),
        "json parse nested: {}",
        show(&nested)
    );
    let invalid = eval_js_source("JSON.parse('{');", "badjson.js");
    assert!(
        matches!(invalid, NixEvalResult::Error(_)),
        "invalid JSON must error: {}",
        show(&invalid)
    );
}

#[test]
fn runtime_string_methods() {
    let upper = eval("'hello'.toUpperCase();");
    assert!(
        matches!(&upper, NixEvalResult::Str(s) if &**s == "HELLO"),
        "toUpperCase: {}",
        show(&upper)
    );
    let lower = eval("'HELLO'.toLowerCase();");
    assert!(
        matches!(&lower, NixEvalResult::Str(s) if &**s == "hello"),
        "toLowerCase: {}",
        show(&lower)
    );
    let ch = eval("'abc'.charAt(1);");
    assert!(
        matches!(&ch, NixEvalResult::Str(s) if &**s == "b"),
        "charAt: {}",
        show(&ch)
    );
    let code = eval("'ABC'.charCodeAt(0);");
    assert!(
        matches!(code, NixEvalResult::Int(65)),
        "charCodeAt: {}",
        show(&code)
    );
    let idx = eval("'hello world'.indexOf('world');");
    assert!(
        matches!(idx, NixEvalResult::Int(6)),
        "indexOf: {}",
        show(&idx)
    );
    let inc = eval("'hello'.includes('ell');");
    assert!(
        matches!(inc, NixEvalResult::Bool(true)),
        "includes: {}",
        show(&inc)
    );
    let slice = eval("'abcdef'.slice(1, 4);");
    assert!(
        matches!(&slice, NixEvalResult::Str(s) if &**s == "bcd"),
        "slice: {}",
        show(&slice)
    );
    let starts = eval("'hello'.startsWith('he');");
    assert!(matches!(starts, NixEvalResult::Bool(true)), "startsWith");
    let ends = eval("'hello'.endsWith('lo');");
    assert!(matches!(ends, NixEvalResult::Bool(true)), "endsWith");
    let trim = eval("'  x  '.trim();");
    assert!(
        matches!(&trim, NixEvalResult::Str(s) if &**s == "x"),
        "trim: {}",
        show(&trim)
    );
    let rep = eval("'ab'.repeat(3);");
    assert!(
        matches!(&rep, NixEvalResult::Str(s) if &**s == "ababab"),
        "repeat: {}",
        show(&rep)
    );
    let cat = eval("'a'.concat('b', 'c');");
    assert!(
        matches!(&cat, NixEvalResult::Str(s) if &**s == "abc"),
        "concat: {}",
        show(&cat)
    );
    let split = eval("'a,b,c'.split(',').length;");
    assert!(
        matches!(split, NixEvalResult::Int(3)),
        "split length: {}",
        show(&split)
    );
    let joined = eval("'a,b,c'.split(',').join('-');");
    assert!(
        matches!(&joined, NixEvalResult::Str(s) if &**s == "a-b-c"),
        "split join: {}",
        show(&joined)
    );
    let sub = eval("'abcdef'.substring(4, 1);");
    assert!(
        matches!(&sub, NixEvalResult::Str(s) if &**s == "bcd"),
        "substring: {}",
        show(&sub)
    );
    let at = eval("'abc'.at(-1);");
    assert!(
        matches!(&at, NixEvalResult::Str(s) if &**s == "c"),
        "string at: {}",
        show(&at)
    );
    let pad_start = eval("'5'.padStart(3, '0');");
    assert!(
        matches!(&pad_start, NixEvalResult::Str(s) if &**s == "005"),
        "padStart: {}",
        show(&pad_start)
    );
    let pad_end = eval("'ab'.padEnd(5, 'xy');");
    assert!(
        matches!(&pad_end, NixEvalResult::Str(s) if &**s == "abxyx"),
        "padEnd: {}",
        show(&pad_end)
    );
    let cp = eval("'A'.codePointAt(0);");
    assert!(
        matches!(cp, NixEvalResult::Int(65)),
        "codePointAt: {}",
        show(&cp)
    );
    let cp_surrogate = eval("String.fromCodePoint(0x1F600).codePointAt(0);");
    assert!(
        matches!(cp_surrogate, NixEvalResult::Int(128512)),
        "codePointAt surrogate: {}",
        show(&cp_surrogate)
    );
    let cmp = eval("'a'.localeCompare('b');");
    assert!(
        matches!(cmp, NixEvalResult::Int(-1)),
        "localeCompare: {}",
        show(&cmp)
    );
    let trim_left = eval("'  x'.trimLeft();");
    assert!(
        matches!(&trim_left, NixEvalResult::Str(s) if &**s == "x"),
        "trimLeft: {}",
        show(&trim_left)
    );
    let fixed = eval("(1.005).toFixed(2);");
    assert!(
        matches!(&fixed, NixEvalResult::Str(s) if &**s == "1.00"),
        "toFixed edge: {}",
        show(&fixed)
    );
    let fixed_ok = eval("(1.5).toFixed(2);");
    assert!(
        matches!(&fixed_ok, NixEvalResult::Str(s) if &**s == "1.50"),
        "toFixed: {}",
        show(&fixed_ok)
    );
    let fixed_large = eval("(1e21).toFixed(2);");
    assert!(
        matches!(&fixed_large, NixEvalResult::Str(s) if &**s == "1e+21"),
        "toFixed large: {}",
        show(&fixed_large)
    );
    let big_str = eval("String(1e20);");
    assert!(
        matches!(&big_str, NixEvalResult::Str(s) if &**s == "100000000000000000000"),
        "large number string: {}",
        show(&big_str)
    );
    let rep = eval("'a-b-c'.replace('-', '+');");
    assert!(
        matches!(&rep, NixEvalResult::Str(s) if &**s == "a+b-c"),
        "replace: {}",
        show(&rep)
    );
    let rep_all = eval("'a-b-c'.replaceAll('-', '+');");
    assert!(
        matches!(&rep_all, NixEvalResult::Str(s) if &**s == "a+b+c"),
        "replaceAll: {}",
        show(&rep_all)
    );
    let rep_special = eval("'abc'.replace('b', \"[$&]-$$-[$`][$']\");");
    assert!(
        matches!(&rep_special, NixEvalResult::Str(s) if &**s == "a[b]-$-[a][c]c"),
        "replace special patterns: {}",
        show(&rep_special)
    );
    let rep_empty = eval("'abc'.replaceAll('', '-');");
    assert!(
        matches!(&rep_empty, NixEvalResult::Str(s) if &**s == "-a-b-c-"),
        "replaceAll empty pattern: {}",
        show(&rep_empty)
    );
    let rep_empty_once = eval("'abc'.replace('', '-');");
    assert!(
        matches!(&rep_empty_once, NixEvalResult::Str(s) if &**s == "-abc"),
        "replace empty pattern: {}",
        show(&rep_empty_once)
    );
    let radix = eval("(255).toString(16);");
    assert!(
        matches!(&radix, NixEvalResult::Str(s) if &**s == "ff"),
        "toString radix 16: {}",
        show(&radix)
    );
    let radix_neg = eval("(-10).toString(2);");
    assert!(
        matches!(&radix_neg, NixEvalResult::Str(s) if &**s == "-1010"),
        "toString radix 2 negative: {}",
        show(&radix_neg)
    );
    let radix_bad = eval_js_source("(1.5).toString(2);", "radix.js");
    assert!(
        matches!(radix_bad, NixEvalResult::Error(_)),
        "non-integer radix must error: {}",
        show(&radix_bad)
    );
}

#[test]
fn runtime_node_parity_edge_cases() {
    let cases: &[(&str, &str)] = &[
        ("String(Number('inf'))", "NaN"),
        ("String(Number('infinity'))", "NaN"),
        ("String(Number('Infinity'))", "Infinity"),
        ("String(Number('0b101'))", "5"),
        ("String(Number('0o17'))", "15"),
        ("String(Number('1.'))", "1"),
        ("String(Number('.5'))", "0.5"),
        ("String([1, null, 2])", "1,,2"),
        ("String([[1, null], 2])", "1,,2"),
        ("String(1 > null)", "true"),
        ("String(true > 0)", "true"),
        ("String('2' > true)", "true"),
        ("String([2] > 1)", "true"),
        ("String(parseFloat('infinity'))", "NaN"),
        ("String(parseFloat('Infinity'))", "Infinity"),
        ("String(parseInt('10', '16'))", "16"),
        ("String(parseInt('10', NaN))", "10"),
        ("String(parseInt('0x'))", "NaN"),
        ("String(parseInt('0x1g'))", "1"),
        ("String(parseInt('-0x10'))", "-16"),
        ("JSON.stringify(1e21)", "1e+21"),
        ("JSON.stringify(1e-7)", "1e-7"),
        ("String(Math.round(0.49999999999999994))", "0"),
        ("String(Math.round(4503599627370497))", "4503599627370497"),
        ("String(1 / Math.round(-0.5))", "-Infinity"),
        ("String(Math.round(-1.5))", "-1"),
        ("(1.25).toFixed(1)", "1.3"),
        ("(1.005).toFixed(2)", "1.00"),
        ("(0.5).toFixed(0)", "1"),
        ("(-0.4).toFixed(0)", "-0"),
        ("String(1 / Math.max(-0, 0))", "Infinity"),
        ("String(1 / Math.min(-0, 0))", "-Infinity"),
        ("String(1 / (-0))", "-Infinity"),
        ("String(+'5')", "5"),
        ("String(-'3')", "-3"),
        ("String('6' / 2)", "3"),
        ("String(true * 5)", "5"),
        ("String('5' | 2)", "7"),
        ("let o = {a: 7}; let k = 'a'; String(o[k])", "7"),
        ("let o = {a: 7}; let k = 'b'; String(o[k])", "null"),
        ("'\\u{FEFF} x \\u{FEFF}'.trim()", "x"),
        ("String('abc'[1])", "b"),
        ("String('abc'['1'])", "b"),
        ("String('abc'['length'])", "3"),
        ("String('abc'.at(-1))", "c"),
        ("String([1, 2].at(NaN))", "1"),
        ("String('abc'.charAt(NaN))", "a"),
        ("String('abc'.charAt(-1))", ""),
        ("String('abc'.charCodeAt(NaN))", "97"),
        ("String('abc'.charCodeAt(-1))", "NaN"),
        ("String([].lastIndexOf(1))", "-1"),
        ("String([1, 2, 1].lastIndexOf(1, NaN))", "0"),
        ("String('abcabc'.lastIndexOf('a', NaN))", "3"),
        ("String('abcabc'.lastIndexOf('c', -1))", "-1"),
        ("'a,b'.split(',', -1).join('|')", "a|b"),
        ("'a,b'.split(',', Infinity).join('|')", ""),
        ("'a,b'.split(',', 4294967296).join('|')", ""),
        ("'a,b'.split(',', 4294967297).join('|')", "a"),
        ("String(Math.hypot())", "0"),
        ("String(Math.hypot(-3))", "3"),
        ("String(Math.hypot(3, 4))", "5"),
        ("String(Math.hypot(Infinity, NaN))", "Infinity"),
        ("String(Math.hypot(3, NaN))", "NaN"),
        ("String(Math.imul(-5, 12))", "-60"),
        ("String(Math.imul(0xffffffff, 5))", "-5"),
        ("String(Math.clz32(0))", "32"),
        ("String(Math.clz32(-1))", "0"),
        ("String(Math.fround(1.1))", "1.100000023841858"),
        ("String(Math.fround(Infinity))", "Infinity"),
        ("String(Math.fround(NaN))", "NaN"),
        (
            "[Number.isSafeInteger(5), Number.isSafeInteger(2 ** 53)].join(',')",
            "true,false",
        ),
        ("String(Number.isSafeInteger('5'))", "false"),
        ("String(Array.of().length)", "0"),
        ("Array.of(7).join(',')", "7"),
        ("Array.from('abc').join(',')", "a,b,c"),
        ("Array.from([1, 2]).join(',')", "1,2"),
        ("Array.from({0: 'a', 1: 'b', length: 2}).join(',')", "a,b"),
        ("String(Object.fromEntries([['a', 1], ['b', 2]]).a)", "1"),
        (
            "Object.keys(Object.fromEntries([['a', 1], ['b', 2]])).join(',')",
            "a,b",
        ),
        ("String(Math.log1p(0))", "0"),
        ("String(Math.log1p(-1))", "-Infinity"),
        ("String(Math.log1p(-2))", "NaN"),
        ("String(Math.expm1(0))", "0"),
        ("String(Math.sinh(0))", "0"),
        ("String(Math.cosh(0))", "1"),
        ("String(Math.tanh(0))", "0"),
        ("String(Math.asinh(0))", "0"),
        ("String(Math.acosh(1))", "0"),
        ("String(Math.atanh(0))", "0"),
        ("String(Math.pow(1, NaN))", "NaN"),
        ("String(Math.pow(-1, Infinity))", "NaN"),
        ("String(Math.pow(NaN, 0))", "1"),
        ("String(Math.pow(-0, -3))", "-Infinity"),
        ("String(Math.pow(-0, -2))", "Infinity"),
        ("String(2 ** -3)", "0.125"),
        ("String('\u{85}a\u{85}'.trim().length)", "3"),
        ("String([1, 2].includes(NaN))", "false"),
        ("String([NaN].includes(NaN))", "true"),
        ("String([NaN].indexOf(NaN))", "-1"),
        ("[1].concat([2], [3], 4).join(',')", "1,2,3,4"),
        ("'a'.concat('b', 'c', 'd')", "abcd"),
        ("(123.456).toPrecision(4)", "123.5"),
        ("(0.000123).toPrecision(2)", "0.00012"),
        ("(0).toPrecision(3)", "0.00"),
        ("String((2.5).toPrecision(1))", "3"),
        ("String((1.25).toPrecision(2))", "1.3"),
        ("String((1.005).toPrecision(3))", "1.00"),
        ("String((12345).toPrecision(2))", "1.2e+4"),
        ("String((9.99).toPrecision(1))", "1e+1"),
        ("String((0.0000001).toPrecision(2))", "1.0e-7"),
        ("String((123.456).toPrecision())", "123.456"),
        ("String((NaN).toPrecision(3))", "NaN"),
        ("String('\\u{10000}' < '\\uE000')", "true"),
        ("String('\\uE000' < '\\u{10000}')", "false"),
        ("String(Number('1e999'))", "Infinity"),
        ("String(Number('-1e999'))", "-Infinity"),
        ("String(Number('1e309'))", "Infinity"),
        ("String(Number('inf'))", "NaN"),
        ("String([1, 2, 1].indexOf(1, -1))", "2"),
        ("String([1, 2, 3].indexOf(1, -1))", "-1"),
        ("String([1, 2, 3].includes(1, -1))", "false"),
        ("String([1, 2, 3].includes(3, -1))", "true"),
        ("String([1] == 1)", "true"),
        ("String([] == 0)", "true"),
        ("String([] == '')", "true"),
        ("String('1' == [1])", "true"),
        ("String([1, 2] == '1,2')", "true"),
        ("String({} == '[object Object]')", "true"),
        ("String([0] == false)", "true"),
        ("String(Array.isArray([1]))", "true"),
        ("String(Array.isArray({length: 0}))", "false"),
        ("String({length: 0})", "[object Object]"),
        ("String({0: 'a', 1: 'b', length: 2})", "[object Object]"),
    ];
    for (src, expected) in cases {
        let result = eval(src);
        let got = match &result {
            NixEvalResult::Str(s) => s.to_string(),
            other => panic!("src {src}: expected string result, got {}", show(other)),
        };
        assert_eq!(&got, expected, "src: {src}");
    }
}

#[test]
fn runtime_array_and_static_helpers() {
    let join = eval("[1, 2, 3].join('-');");
    assert!(
        matches!(&join, NixEvalResult::Str(s) if &**s == "1-2-3"),
        "join: {}",
        show(&join)
    );
    let idx = eval("[10, 20, 30].indexOf(20);");
    assert!(
        matches!(idx, NixEvalResult::Int(1)),
        "array indexOf: {}",
        show(&idx)
    );
    let inc = eval("[1, 2].includes(3);");
    assert!(
        matches!(inc, NixEvalResult::Bool(false)),
        "array includes: {}",
        show(&inc)
    );
    let slice = eval("[1, 2, 3, 4].slice(1, 3)[0];");
    assert!(
        matches!(slice, NixEvalResult::Int(2)),
        "array slice: {}",
        show(&slice)
    );
    let cat = eval("[1, 2].concat([3], 4).length;");
    assert!(
        matches!(cat, NixEvalResult::Int(4)),
        "array concat: {}",
        show(&cat)
    );
    let at = eval("[7, 8, 9].at(-1);");
    assert!(
        matches!(at, NixEvalResult::Int(9)),
        "array at: {}",
        show(&at)
    );
    let flat = eval("[1, [2, [3]]].flat().length;");
    assert!(
        matches!(flat, NixEvalResult::Int(3)),
        "array flat default depth: {}",
        show(&flat)
    );
    let flat_deep = eval("[1, [2, [3]]].flat(Infinity)[2];");
    assert!(
        matches!(flat_deep, NixEvalResult::Int(3)),
        "array flat Infinity: {}",
        show(&flat_deep)
    );
    let keys = eval("Object.keys({a: 1, b: 2}).join(',');");
    assert!(
        matches!(&keys, NixEvalResult::Str(s) if &**s == "a,b"),
        "Object.keys: {}",
        show(&keys)
    );
    let values = eval("Object.values({a: 1, b: 2}).join(',');");
    assert!(
        matches!(&values, NixEvalResult::Str(s) if &**s == "1,2"),
        "Object.values: {}",
        show(&values)
    );
    let entries = eval("Object.entries({a: 1})[0][0];");
    assert!(
        matches!(&entries, NixEvalResult::Str(s) if &**s == "a"),
        "Object.entries: {}",
        show(&entries)
    );
    let is_arr = eval("Array.isArray([1]);");
    assert!(matches!(is_arr, NixEvalResult::Bool(true)), "isArray");
    let is_obj = eval("Array.isArray({a: 1});");
    assert!(
        matches!(is_obj, NixEvalResult::Bool(false)),
        "isArray object: {}",
        show(&is_obj)
    );
    let is_int = eval("Number.isInteger(4);");
    assert!(
        matches!(is_int, NixEvalResult::Bool(true)),
        "isInteger: {}",
        show(&is_int)
    );
    let is_nan = eval("Number.isNaN('x');");
    assert!(
        matches!(is_nan, NixEvalResult::Bool(false)),
        "Number.isNaN no coercion: {}",
        show(&is_nan)
    );
    let from_code = eval("String.fromCharCode(65, 66);");
    assert!(
        matches!(&from_code, NixEvalResult::Str(s) if &**s == "AB"),
        "fromCharCode: {}",
        show(&from_code)
    );
    let from_cp = eval("String.fromCodePoint(0x1F600).length;");
    assert!(
        matches!(from_cp, NixEvalResult::Int(2)),
        "fromCodePoint length: {}",
        show(&from_cp)
    );
    let parse_int = eval("Number.parseInt('ff', 16);");
    assert!(
        matches!(parse_int, NixEvalResult::Int(255)),
        "Number.parseInt: {}",
        show(&parse_int)
    );
    let unsafe_method = compile_js_source("[1, 2].map(x => x);", "map.js");
    assert!(unsafe_method.is_err());
}

#[test]
fn runtime_extra_math_and_constants() {
    let cbrt = eval("Math.cbrt(27);");
    assert!(
        matches!(cbrt, NixEvalResult::Int(3)),
        "cbrt: {}",
        show(&cbrt)
    );
    let log10 = eval("Math.log10(100);");
    assert!(
        matches!(log10, NixEvalResult::Int(2)),
        "log10: {}",
        show(&log10)
    );
    let log2 = eval("Math.log2(8);");
    assert!(
        matches!(log2, NixEvalResult::Int(3)),
        "log2: {}",
        show(&log2)
    );
    let atan2 = eval("Math.atan2(0, 1);");
    assert!(
        matches!(atan2, NixEvalResult::Int(0)),
        "atan2: {}",
        show(&atan2)
    );
    let max_safe = eval("Number.MAX_SAFE_INTEGER;");
    assert!(
        matches!(max_safe, NixEvalResult::Int(9007199254740991)),
        "MAX_SAFE_INTEGER: {}",
        show(&max_safe)
    );
    let sqrt2 = eval("Math.SQRT2 > 1.414 && Math.SQRT2 < 1.415;");
    assert!(
        matches!(sqrt2, NixEvalResult::Bool(true)),
        "SQRT2: {}",
        show(&sqrt2)
    );
    let bool_add = eval("1 + true;");
    assert!(
        matches!(bool_add, NixEvalResult::Int(2)),
        "1 + true: {}",
        show(&bool_add)
    );
    let array_add = eval("[1, 2] + 1;");
    assert!(
        matches!(&array_add, NixEvalResult::Str(s) if &**s == "1,21"),
        "[1,2] + 1: {}",
        show(&array_add)
    );
}

#[test]
fn nested_loop_counters_are_not_outer_loop_state() {
    let src =
        "let s = 0; for (let i = 0; i < 5; i++) { for (let j = 0; j < 5; j++) { s = s + 1; } } s;";
    // The inner counter `j` is local to the inner loop and must not be
    // referenced as an outer loop parameter by the backend.
    compile_js_to_ast(src, "nested.js").expect("nested loops must lower to dnx AST");
}

#[test]
fn array_and_object_reads_inside_loops() {
    let array_sum = eval(
        "let a = [1, 2, 3]; let s = 0; let i = 0; \
         while (i < 3) { let x = a[i]; s = s + x; i++; } s;",
    );
    assert!(
        matches!(array_sum, NixEvalResult::Int(6)),
        "array read in while loop: {}",
        show(&array_sum)
    );
    let field_sum =
        eval("let o = { x: 5 }; let s = 0; for (let i = 0; i < 3; i++) { s = s + o.x; } s;");
    assert!(
        matches!(field_sum, NixEvalResult::Int(15)),
        "field read in loop: {}",
        show(&field_sum)
    );
    let literal_let = eval("let i = 0; let s = 0; while (i < 3) { let y = 1; s = s + y; i++; } s;");
    assert!(
        matches!(literal_let, NixEvalResult::Int(3)),
        "literal let in loop: {}",
        show(&literal_let)
    );
    let computed_let = eval(
        "let a = [1, 2, 3]; let s = 0; for (let i = 0; i < 3; i++) { \
         let y = i * 2; s = s + a[i] + y; } s;",
    );
    assert!(
        matches!(computed_let, NixEvalResult::Int(12)),
        "computed let in loop: {}",
        show(&computed_let)
    );
}

#[test]
fn for_of_over_known_arrays_and_strings() {
    let sum = eval("let a = [1, 2, 3]; let s = 0; for (let x of a) { s = s + x; } s;");
    assert!(
        matches!(sum, NixEvalResult::Int(6)),
        "for-of array sum: {}",
        show(&sum)
    );
    let concat = eval("let s = ''; for (const c of 'abc') { s = s + c; } s;");
    assert!(
        matches!(&concat, NixEvalResult::Str(s) if &**s == "abc"),
        "for-of string: {}",
        show(&concat)
    );
    let destructured =
        eval("let s = 0; for (const [x, y] of [[1, 2], [3, 4]]) { s = s + x * y; } s;");
    assert!(
        matches!(destructured, NixEvalResult::Int(14)),
        "for-of destructuring: {}",
        show(&destructured)
    );
    let empty = eval("let a = []; let s = 0; for (let x of a) { s = s + 1; } s;");
    assert!(
        matches!(empty, NixEvalResult::Int(0)),
        "for-of empty array: {}",
        show(&empty)
    );
}

#[test]
fn for_of_with_unknown_length_is_refused() {
    let src = "function f(a) { let s = 0; for (let x of a) { s = s + x; } return s; }";
    let err = compile_js_source(src, "forof.js").expect_err("unknown length must be refused");
    assert!(matches!(err, LowerError::Unsupported { .. }), "got {err:?}");
}

#[test]
fn runtime_exponential_object_hypot_and_radix() {
    let exp = eval("String((123.456).toExponential(2)) + '|' + (9.99).toExponential(1) + '|' + (123.456).toExponential()");
    assert!(
        matches!(&exp, NixEvalResult::Str(s) if &**s == "1.23e+2|1.0e+1|1.23456e+2"),
        "toExponential: {}",
        show(&exp)
    );
    let special = eval("String((NaN).toExponential(2)) + '|' + String((0).toExponential(2)) + '|' + String((-0).toExponential(2))");
    assert!(
        matches!(&special, NixEvalResult::Str(s) if &**s == "NaN|0.00e+0|0.00e+0"),
        "toExponential special: {}",
        show(&special)
    );
    let object_is = eval(
        "String(Object.is(NaN, NaN)) + ',' + String(Object.is(0, -0)) + ',' + String(Object.is('a', 'a'))",
    );
    assert!(
        matches!(&object_is, NixEvalResult::Str(s) if &**s == "true,false,true"),
        "Object.is: {}",
        show(&object_is)
    );
    let has_own = eval(
        "String(Object.hasOwn({a: 1}, 'a')) + ',' + String(Object.hasOwn([1, 2], '1')) + ',' + String(Object.hasOwn([1, 2], '2')) + ',' + String(Object.hasOwn([1, 2], 'length'))",
    );
    assert!(
        matches!(&has_own, NixEvalResult::Str(s) if &**s == "true,true,false,true"),
        "Object.hasOwn: {}",
        show(&has_own)
    );
    let assign = eval("JSON.stringify(Object.assign({a: 1}, {b: 2}, {a: 3}))");
    assert!(
        matches!(&assign, NixEvalResult::Str(s) if &**s == "{\"a\":3,\"b\":2}"),
        "Object.assign: {}",
        show(&assign)
    );
    let hypot = eval("String(Math.hypot(1e-300, 1e-300))");
    assert!(
        matches!(&hypot, NixEvalResult::Str(s) if &**s == "1.4142135623730952e-300"),
        "Math.hypot scaling: {}",
        show(&hypot)
    );
    let radix = eval("String((1e21).toString(16)) + '|' + String((9007199254740992).toString(16))");
    assert!(
        matches!(&radix, NixEvalResult::Str(s) if &**s == "3635c9adc5dea00000|20000000000000"),
        "large integer radix: {}",
        show(&radix)
    );
}

#[test]
fn hoisting_defaults_switch_and_capture_rules() {
    let hoisted = eval("String(f(3)); function f(x) { return x * 2; }");
    assert!(
        matches!(&hoisted, NixEvalResult::Str(s) if &**s == "6"),
        "function hoisting: {}",
        show(&hoisted)
    );
    let forward = eval("String(a()); function a() { return f(); } function f() { return 7; }");
    assert!(
        matches!(&forward, NixEvalResult::Str(s) if &**s == "7"),
        "hoisted forward call: {}",
        show(&forward)
    );
    let missing = eval("function f(a, b = a + 1) { return a + b; } String(f(2))");
    assert!(
        matches!(&missing, NixEvalResult::Str(s) if &**s == "5"),
        "missing default arg: {}",
        show(&missing)
    );
    let extra = eval("function f(a) { return a; } String(f(1, 2, 3))");
    assert!(
        matches!(&extra, NixEvalResult::Str(s) if &**s == "1"),
        "extra call args ignored: {}",
        show(&extra)
    );
    let implicit = eval("function f() { 5; } String(f())");
    assert!(
        matches!(&implicit, NixEvalResult::Str(s) if &**s == "null"),
        "implicit return is null/undefined: {}",
        show(&implicit)
    );
    let block = eval("function f(n) { switch (n) { case 1: return 'a'; case 2: return 'b'; default: return 'd'; } } String(f(3))");
    assert!(
        matches!(&block, NixEvalResult::Str(s) if &**s == "d"),
        "switch default selection: {}",
        show(&block)
    );
    let switch_mid = eval("let r = ''; switch (3) { case 1: r = 'a'; break; default: r = 'd'; break; case 2: r = 'b'; break; } String(r)");
    assert!(
        matches!(&switch_mid, NixEvalResult::Str(s) if &**s == "d"),
        "switch default in middle: {}",
        show(&switch_mid)
    );
    let destr = eval("let { a = 5, b: c = 6 } = { a: 1 }; String(a + c)");
    assert!(
        matches!(&destr, NixEvalResult::Str(s) if &**s == "7"),
        "missing destructuring default: {}",
        show(&destr)
    );
    let not = eval("String(~5)");
    assert!(
        matches!(&not, NixEvalResult::Str(s) if &**s == "-6"),
        "unary bitwise not: {}",
        show(&not)
    );
    let typeof_undef = eval("typeof undefined");
    assert!(
        matches!(&typeof_undef, NixEvalResult::Str(s) if &**s == "undefined"),
        "typeof undefined: {}",
        show(&typeof_undef)
    );
    let err = compile_js_source(
        "function counter() { let n = 0; return function () { n += 1; return n; }; }",
        "capture.js",
    )
    .expect_err("captured mutation must be refused");
    assert!(
        matches!(err, LowerError::ImpureMutation { .. }),
        "got {err:?}"
    );
    let mutual = compile_js_source(
        "function even(n) { return n === 0 ? true : odd(n - 1); } function odd(n) { return n === 0 ? false : even(n - 1); }",
        "mutual.js",
    )
    .expect_err("mutual hoisted recursion must be refused");
    assert!(
        matches!(mutual, LowerError::Unsupported { .. }),
        "got {mutual:?}"
    );
}

#[test]
fn runtime_json_pretty_and_in_operator() {
    let arr = eval("JSON.stringify([1, 2], null, 2)");
    assert!(
        matches!(&arr, NixEvalResult::Str(s) if &**s == "[\n  1,\n  2\n]"),
        "pretty array: {}",
        show(&arr)
    );
    let obj = eval("JSON.stringify({ a: 1, b: [2] }, null, 2)");
    assert!(
        matches!(&obj, NixEvalResult::Str(s) if &**s == "{\n  \"a\": 1,\n  \"b\": [\n    2\n  ]\n}"),
        "pretty object: {}",
        show(&obj)
    );
    let compact = eval("JSON.stringify({ a: 1 }, null, 0)");
    assert!(
        matches!(&compact, NixEvalResult::Str(s) if &**s == "{\"a\":1}"),
        "compact stringify: {}",
        show(&compact)
    );
    let in_obj = eval("String('a' in { a: 1 }) + ',' + String('b' in { a: 1 })");
    assert!(
        matches!(&in_obj, NixEvalResult::Str(s) if &**s == "true,false"),
        "in object: {}",
        show(&in_obj)
    );
    let in_arr = eval(
        "String('0' in [1, 2]) + ',' + String('2' in [1, 2]) + ',' + String('length' in [1, 2])",
    );
    assert!(
        matches!(&in_arr, NixEvalResult::Str(s) if &**s == "true,false,true"),
        "in array: {}",
        show(&in_arr)
    );
    let if_value = eval("if (true) { 1 } else { 2 }");
    assert!(
        matches!(if_value, NixEvalResult::Int(1)),
        "if completion value: {}",
        show(&if_value)
    );
}

#[test]
fn runtime_array_copy_methods() {
    let cases = [
        ("String([1, 2, 3].toReversed())", "3,2,1"),
        ("String([10, 2, 1].toSorted())", "1,10,2"),
        ("String([1, 2, 3].with(-1, 9))", "1,2,9"),
        ("String([1, 2, 3].toSpliced(1))", "1"),
        ("String([1, 2, 3].toSpliced(1, 1, 9, 8))", "1,9,8,3"),
        ("String([1, 2, 3].toSpliced(-1, 0, 9))", "1,2,9,3"),
        ("String([1, 2, 3].slice())", "1,2,3"),
    ];
    for (src, expected) in cases {
        let got = eval(src);
        assert!(
            matches!(&got, NixEvalResult::Str(s) if &**s == expected),
            "{src}: {}",
            show(&got)
        );
    }
}

#[test]
fn runtime_uri_encoding() {
    let cases = [
        ("encodeURIComponent('a b;/?')", "a%20b%3B%2F%3F"),
        ("encodeURI('a b;/?')", "a%20b;/?"),
        ("encodeURIComponent('é😀')", "%C3%A9%F0%9F%98%80"),
        ("encodeURI('é😀')", "%C3%A9%F0%9F%98%80"),
        ("decodeURIComponent('%3b%20%C3%A9')", "; é"),
        ("decodeURI('%3b%2f%25')", "%3b%2f%"),
        ("decodeURI('%C3%A9')", "é"),
    ];
    for (src, expected) in cases {
        let got = eval(src);
        assert!(
            matches!(&got, NixEvalResult::Str(s) if &**s == expected),
            "{src}: {}",
            show(&got)
        );
    }
}

#[test]
fn runtime_nullish_and_logical_assignment() {
    let cases = [
        ("String(null ?? 3)", "3"),
        ("String(0 ?? 5)", "0"),
        ("String(null ?? 0 ?? 4)", "0"),
        ("String(1 ?? ((null).a))", "1"),
        ("let x = 0; x ||= 4; String(x)", "4"),
        ("let x = 1; x ||= 4; String(x)", "1"),
        ("let x = 2; x ||= (null).a; String(x)", "2"),
        ("let x = 1; x &&= 4; String(x)", "4"),
        ("let x = 0; x &&= (null).a; String(x)", "0"),
        ("let x = null; x ??= 4; String(x)", "4"),
        ("let x = 0; x ??= 4; String(x)", "0"),
        ("let x = 1; x ??= (null).a; String(x)", "1"),
        ("let x = 0; x ||= 3; x += 2; String(x)", "5"),
    ];
    for (src, expected) in cases {
        let got = eval(src);
        assert!(
            matches!(&got, NixEvalResult::Str(s) if &**s == expected),
            "{src}: {}",
            show(&got)
        );
    }
}

#[test]
fn runtime_optional_chaining() {
    let cases = [
        ("String(null?.a ?? 'd')", "d"),
        ("String(undefined?.a ?? 'd')", "d"),
        ("String(({a: 5})?.a)", "5"),
        ("String(({a: 5})?.b ?? 'd')", "d"),
        ("let o = {a: {b: 7}}; String(o?.a?.b)", "7"),
        ("let o = {a: null}; String(o?.a?.b ?? 9)", "9"),
        ("let o = null; String(o?.a.b ?? 9)", "9"),
        ("let o = null; String(o?.['a'] ?? 3)", "3"),
        ("let o = {x: [10, 20]}; String(o?.x?.[1])", "20"),
        ("let o = null; String(o?.[0] ?? 'z')", "z"),
        ("let f = null; String(f?.(1) ?? 'nc')", "nc"),
        ("let f = (x) => x + 1; String(f?.(4))", "5"),
        ("let o = null; String(o?.m?.(3) ?? 'nc')", "nc"),
        ("let a = [1, 2, 3]; JSON.stringify(a?.slice(1) ?? [])", "[2,3]"),
        ("let a = null; JSON.stringify(a?.slice(1) ?? [])", "[]"),
        ("let a = [1, 2, 3]; String(a.slice?.(1).length)", "2"),
        ("let o = null; String(o?.length ?? 'none')", "none"),
        ("let a = [1, 2]; String(a?.length)", "2"),
        ("let s = 'abc'; String(s?.toUpperCase())", "ABC"),
        ("let o = null; String(o?.a?.b?.c ?? 'x')", "x"),
        ("let o = {a: {b: null}}; String(o?.a?.b?.c ?? 'x')", "x"),
        ("let o = {a: null}; String(o.a?.b ?? 5)", "5"),
        ("let o = {a: null}; String(o?.a?.b ?? 5)", "5"),
        (
            "let calls = 0; function bad() { calls = 1; return 'x'; } null?.[bad()] ?? 1; String(calls)",
            "0",
        ),
        ("String(({a: 2})?.a * 3)", "6"),
        ("let o = {a: {b: {c: 42}}}; String(o?.a?.b?.c)", "42"),
        ("let a = [1, 2]; String(a?.[0])", "1"),
        ("let a = null; String(a?.length ?? -1)", "-1"),
        ("let o = {a: 1}; String(o.b ?? 'd')", "d"),
    ];
    for (src, expected) in cases {
        let got = eval(src);
        assert!(
            matches!(&got, NixEvalResult::Str(s) if &**s == expected),
            "{src}: {}",
            show(&got)
        );
    }
}

#[test]
fn runtime_spread_and_computed_keys() {
    let cases = [
        ("JSON.stringify([0, ...[1, 2], 3])", "[0,1,2,3]"),
        ("JSON.stringify([...[1], ...[2, 3]])", "[1,2,3]"),
        ("JSON.stringify([...[], 1])", "[1]"),
        ("JSON.stringify([...'ab'])", "[\"a\",\"b\"]"),
        ("let a = [1, 2]; JSON.stringify([...a, 3])", "[1,2,3]"),
        ("let a = [1, 2]; let b = [...a]; b.join(',')", "1,2"),
        (
            "JSON.stringify({...{a: 1, b: 2}, c: 3})",
            "{\"a\":1,\"b\":2,\"c\":3}",
        ),
        (
            "JSON.stringify({a: 1, ...{a: 2, b: 3}})",
            "{\"a\":2,\"b\":3}",
        ),
        (
            "JSON.stringify({...['x', 'y'], k: 1})",
            "{\"0\":\"x\",\"1\":\"y\",\"k\":1}",
        ),
        ("JSON.stringify({...'ab'})", "{\"0\":\"a\",\"1\":\"b\"}"),
        ("JSON.stringify({...null, a: 1})", "{\"a\":1}"),
        ("JSON.stringify({...5, a: 1})", "{\"a\":1}"),
        (
            "JSON.stringify({...{a: 1}, ...{b: 2}, ...{a: 3}})",
            "{\"a\":3,\"b\":2}",
        ),
        ("let k = 'x'; JSON.stringify({[k]: 5})", "{\"x\":5}"),
        (
            "JSON.stringify({['a' + 'b']: 1, c: 2})",
            "{\"ab\":1,\"c\":2}",
        ),
        ("JSON.stringify({[1]: 2})", "{\"1\":2}"),
        ("let k = 'a'; JSON.stringify({a: 1, [k]: 2})", "{\"a\":2}"),
        ("JSON.stringify({[{}]: 1})", "{\"[object Object]\":1}"),
        ("let a = [1, , 3]; a.length + ':' + a.join('-')", "3:1--3"),
        ("JSON.stringify([1, , 3])", "[1,null,3]"),
    ];
    for (src, expected) in cases {
        let got = eval(src);
        assert!(
            matches!(&got, NixEvalResult::Str(s) if &**s == expected),
            "{src}: {}",
            show(&got)
        );
    }

    let getter = compile_js_source("let o = {get x() { return 5; }}; o.x", "getter.js")
        .expect_err("getters must be refused");
    assert!(
        matches!(&getter, LowerError::Unsupported { message, .. } if message.contains("getters/setters")),
        "got {getter:?}"
    );
    let setter = compile_js_source("let o = {set x(v) {}}; 1", "setter.js")
        .expect_err("setters must be refused");
    assert!(
        matches!(&setter, LowerError::Unsupported { message, .. } if message.contains("getters/setters")),
        "got {setter:?}"
    );
}

#[test]
fn runtime_sort_reverse_and_string_object_keys() {
    let cases = [
        (
            "let a = [3, 1, 20, 10, 2]; a.sort(); a.join(',')",
            "1,10,2,20,3",
        ),
        ("let a = [1, 2, 3]; a.reverse(); a.join(',')", "3,2,1"),
        (
            "let a = [1, 2, 3]; a.reverse(); a.reverse(); a.join(',')",
            "1,2,3",
        ),
        ("let a = [2, 1]; a.sort(); a.length + ':' + a[0]", "2:1"),
        ("Object.keys('ab').join(',')", "0,1"),
        ("Object.values('ab').join(',')", "a,b"),
        (
            "JSON.stringify(Object.entries('ab'))",
            "[[\"0\",\"a\"],[\"1\",\"b\"]]",
        ),
        ("String(Object.keys(5).length)", "0"),
        ("String(Object.keys(true).length)", "0"),
    ];
    for (src, expected) in cases {
        let got = eval(src);
        assert!(
            matches!(&got, NixEvalResult::Str(s) if &**s == expected),
            "{src}: {}",
            show(&got)
        );
    }

    let comparator = compile_js_source("let a = [1, 2]; a.sort((x, y) => x - y);", "sort_cmp.js")
        .expect_err("sort with a comparator must be refused");
    assert!(
        matches!(&comparator, LowerError::Unsupported { message, .. } if message.contains("sort comparator")),
        "got {comparator:?}"
    );
    let reverse_expr = compile_js_source("JSON.stringify([1, 2].reverse())", "rev_expr.js")
        .expect_err("reverse on a non-identifier receiver must be refused");
    assert!(
        matches!(&reverse_expr, LowerError::Unsupported { message, .. } if message.contains("reverse")),
        "got {reverse_expr:?}"
    );
}

#[test]
fn runtime_statement_mutators_and_delete() {
    let cases = [
        ("let a = [1, 2, 3]; a.pop(); a.join(',')", "1,2"),
        ("let a = []; a.pop(); String(a.length)", "0"),
        ("let a = [1, 2, 3]; a.shift(); a.join(',')", "2,3"),
        ("let a = [2, 3]; a.unshift(0, 1); a.join(',')", "0,1,2,3"),
        (
            "let a = [1, 2, 3, 4]; a.splice(1, 2, 'x', 'y'); JSON.stringify(a)",
            "[1,\"x\",\"y\",4]",
        ),
        (
            "let a = [1, 2, 3]; a.splice(1, 0, 9); a.join(',')",
            "1,9,2,3",
        ),
        (
            "let a = [1, 2, 3, 4]; a.fill(9, 1, 3); a.join(',')",
            "1,9,9,4",
        ),
        (
            "let a = [1, 2, 3, 4]; a.fill(9, -2); a.join(',')",
            "1,2,9,9",
        ),
        (
            "let o = {a: 1, b: 2}; delete o.a; JSON.stringify(o)",
            "{\"b\":2}",
        ),
        (
            "let k = 'a'; let o = {a: 1, b: 2}; delete o[k]; JSON.stringify(o)",
            "{\"b\":2}",
        ),
        ("let o = {a: 1}; delete o.x; JSON.stringify(o)", "{\"a\":1}"),
    ];
    for (src, expected) in cases {
        let got = eval(src);
        assert!(
            matches!(&got, NixEvalResult::Str(s) if &**s == expected),
            "{src}: {}",
            show(&got)
        );
    }

    let pop_expr = compile_js_source("let a = [1, 2]; let x = a.pop();", "pop_expr.js")
        .expect_err("pop in expression position must be refused");
    assert!(
        matches!(&pop_expr, LowerError::Unsupported { message, .. } if message.contains("pop")),
        "got {pop_expr:?}"
    );
    let delete_expr = compile_js_source("let o = {a: 1}; let x = delete o.a;", "del_expr.js")
        .expect_err("delete in expression position must be refused");
    assert!(
        matches!(&delete_expr, LowerError::Unsupported { message, .. } if message.to_lowercase().contains("delete")),
        "got {delete_expr:?}"
    );
}

#[test]
fn runtime_property_assignment_statements() {
    let cases = [
        ("let o = {a: 1}; o.a = 2; String(o.a)", "2"),
        (
            "let o = {a: 1}; o.b = 3; JSON.stringify(o)",
            "{\"a\":1,\"b\":3}",
        ),
        (
            "let k = 'b'; let o = {a: 1}; o[k] = 2; JSON.stringify(o)",
            "{\"a\":1,\"b\":2}",
        ),
        ("let k = 'x'; let o = {}; o[k] = 5; String(o.x)", "5"),
        ("let a = [1, 2, 3]; a[1] = 9; JSON.stringify(a)", "[1,9,3]"),
        ("let a = [1]; a[2] = 7; JSON.stringify(a)", "[1,null,7]"),
        (
            "let a = [1, 2, 3]; a.length = 2; JSON.stringify(a)",
            "[1,2]",
        ),
        ("let a = [1]; a.length = 3; String(a.length)", "3"),
        ("let o = {n: 2}; o.n += 3; String(o.n)", "5"),
        ("let o = {s: 'a'}; o.s += 'b'; String(o.s)", "ab"),
        ("let o = {x: 0}; o.x ||= 5; String(o.x)", "5"),
        ("let o = {x: null}; o.x ??= 7; String(o.x)", "7"),
        ("let o = {x: 0}; o.x &&= (null).a; String(o.x)", "0"),
        ("let a = [1]; a[0] |= 6; String(a[0])", "7"),
        ("let o = {x: 1}; o.x++; String(o.x)", "2"),
        ("let o = {x: 1}; --o.x; String(o.x)", "0"),
        ("let a = [1]; a[0]++; String(a[0])", "2"),
        ("let o = {s: '1'}; o.s++; String(o.s)", "2"),
        ("let s = '1'; s++; String(s)", "2"),
    ];
    for (src, expected) in cases {
        let got = eval(src);
        assert!(
            matches!(&got, NixEvalResult::Str(s) if &**s == expected),
            "{src}: {}",
            show(&got)
        );
    }

    let captured = compile_js_source(
        "let o = {a: 1}; let f = () => { o.a = 2; };",
        "capture_prop.js",
    )
    .expect_err("captured property mutation must be refused");
    assert!(
        matches!(&captured, LowerError::ImpureMutation { message, .. } if message.contains("captured")),
        "got {captured:?}"
    );
    let expr = compile_js_source("let o = {a: 1}; let x = (o.a = 2);", "prop_expr.js")
        .expect_err("property assignment in expression position must be refused");
    assert!(
        matches!(&expr, LowerError::Unsupported { message, .. } if message.contains("assignment")),
        "got {expr:?}"
    );
}

#[test]
fn runtime_array_construct_own_names_and_copy_within() {
    let cases = [
        ("String(Array(3).length)", "3"),
        ("Array(1, 2).join(',')", "1,2"),
        ("Array('a').join(',')", "a"),
        ("String(Array().length)", "0"),
        ("Array(3).join(',')", ",,"),
        ("Object.getOwnPropertyNames({a: 1, b: 2}).join(',')", "a,b"),
        (
            "Object.getOwnPropertyNames([10, 20]).join(',')",
            "0,1,length",
        ),
        ("Object.getOwnPropertyNames('ab').join(',')", "0,1,length"),
        ("String(Object.assign([1, 2], {a: 3}).length)", "2"),
        ("String(Object.assign([1, 2], {a: 3}).a)", "3"),
        (
            "let a = [1, 2, 3, 4, 5]; a.copyWithin(0, 3); a.join(',')",
            "4,5,3,4,5",
        ),
        (
            "let a = [1, 2, 3, 4, 5]; a.copyWithin(1, -2); a.join(',')",
            "1,4,5,4,5",
        ),
    ];
    for (src, expected) in cases {
        let got = eval(src);
        assert!(
            matches!(&got, NixEvalResult::Str(s) if &**s == expected),
            "{src}: {}",
            show(&got)
        );
    }

    let locale = compile_js_source("'ABC'.toLocaleLowerCase()", "locale.js")
        .expect_err("toLocaleLowerCase must be refused");
    assert!(
        matches!(&locale, LowerError::Unsupported { message, .. } if message.contains("toLocaleLowerCase")),
        "got {locale:?}"
    );
    let well_formed = compile_js_source("'abc'.isWellFormed()", "wf.js")
        .expect_err("isWellFormed must be refused");
    assert!(
        matches!(&well_formed, LowerError::Unsupported { message, .. } if message.contains("isWellFormed")),
        "got {well_formed:?}"
    );
}

#[test]
fn runtime_typeof_unbound_and_json_replacer_array() {
    let cases = [
        ("typeof missingVar", "undefined"),
        ("typeof Math", "object"),
        ("typeof JSON", "object"),
        ("typeof Array", "function"),
        ("typeof NaN", "number"),
        ("typeof undefined", "undefined"),
        ("typeof null", "object"),
        ("typeof (() => 1)", "function"),
        ("let x = 1; typeof x", "number"),
        ("JSON.stringify({a: 1, b: 2}, ['a'])", "{\"a\":1}"),
        (
            "JSON.stringify({a: 1, b: 2}, ['b', 'a'])",
            "{\"b\":2,\"a\":1}",
        ),
        (
            "JSON.stringify({a: 1, b: {c: 2, d: 3}}, ['b', 'c'])",
            "{\"b\":{\"c\":2}}",
        ),
        ("JSON.stringify({a: 1, b: 2}, ['b'], 2)", "{\n  \"b\": 2\n}"),
        ("JSON.stringify({1: 'x', 2: 'y'}, [1])", "{\"1\":\"x\"}"),
        ("JSON.stringify({a: 1, b: 2}, ['a', 'a'])", "{\"a\":1}"),
        ("JSON.stringify([{a: 1, b: 2}], ['a'])", "[{\"a\":1}]"),
        ("JSON.stringify({a: 1, b: 2}, [])", "{}"),
    ];
    for (src, expected) in cases {
        let got = eval(src);
        assert!(
            matches!(&got, NixEvalResult::Str(s) if &**s == expected),
            "{src}: {}",
            show(&got)
        );
    }
}

#[test]
fn runtime_freeze_seal_json_reviver_and_loop_prims() {
    let cases = [
        (
            "let o = {a: 1}; Object.freeze(o); o.a = 2; String(o.a)",
            "1",
        ),
        (
            "let o = {a: 1}; Object.freeze(o); o.b = 2; JSON.stringify(o)",
            "{\"a\":1}",
        ),
        (
            "let o = {a: 1}; Object.freeze(o); JSON.stringify(o)",
            "{\"a\":1}",
        ),
        ("String(Object.isFrozen(Object.freeze({a: 1})))", "true"),
        ("String(Object.isFrozen({a: 1}))", "false"),
        ("String(Object.isFrozen(5))", "true"),
        ("let o = {a: 1}; Object.seal(o); o.a = 2; String(o.a)", "2"),
        (
            "let o = {a: 1}; Object.seal(o); o.b = 2; JSON.stringify(o)",
            "{\"a\":1}",
        ),
        ("String(Object.isSealed(Object.seal({a: 1})))", "true"),
        ("String(Object.isSealed(Object.freeze({a: 1})))", "true"),
        ("String(Object.isSealed({a: 1}))", "false"),
        (
            "let a = [1, 2]; Object.freeze(a); String(Object.isFrozen(a))",
            "true",
        ),
        ("String(JSON.parse('{\"a\":1}', null).a)", "1"),
        (
            "String((() => { let s = 0; for (let i = 0; i < 3; i++) s += Math.abs(1); return s; })())",
            "3",
        ),
        (
            "String((() => { let s = 0; for (const c of 'abc') s += c.charCodeAt(0); return s; })())",
            "294",
        ),
        (
            "String((() => { let s = 0; for (const c of 'abc') s += String(1).length; return s; })())",
            "3",
        ),
        (
            "String((() => { let s = 0; let i = 0; while (i < 3) { s += parseInt('2'); i++; } return s; })())",
            "6",
        ),
    ];
    for (src, expected) in cases {
        let got = eval(src);
        assert!(
            matches!(&got, NixEvalResult::Str(s) if &**s == expected),
            "{src}: {}",
            show(&got)
        );
    }

    let frozen_push = eval_js_source(
        "let a = [1]; Object.freeze(a); a.push(2); a.length",
        "frozen_push.js",
    );
    assert!(
        matches!(&frozen_push, NixEvalResult::Error(_)),
        "frozen push must fail: {}",
        show(&frozen_push)
    );

    let reviver = compile_js_source("JSON.parse('{}', (k, v) => v)", "reviver.js")
        .expect_err("reviver function must be refused");
    assert!(
        matches!(&reviver, LowerError::Unsupported { message, .. } if message.contains("reviver")),
        "got {reviver:?}"
    );
}

#[test]
fn runtime_value_of_define_property_capture_and_chain() {
    let cases = [
        ("String((5).valueOf())", "5"),
        ("'ab'.valueOf()", "ab"),
        ("String(({a: 7}).valueOf().a)", "7"),
        (
            "let o = {}; Object.defineProperty(o, 'a', {value: 1}); String(o.a)",
            "1",
        ),
        (
            "let o = {}; Object.defineProperty(o, 'a', {value: 1, enumerable: false}); Object.keys(o).join(',')",
            "",
        ),
        (
            "let o = {}; Object.defineProperty(o, 'a', {value: 1, enumerable: false}); JSON.stringify(o)",
            "{}",
        ),
        (
            "let o = {}; Object.defineProperty(o, 'a', {value: 1, enumerable: false}); Object.getOwnPropertyNames(o).join(',')",
            "a",
        ),
        (
            "String(Object.defineProperty({x: 1}, 'a', {value: 2}).a)",
            "2",
        ),
        (
            "let o = {}; Object.defineProperties(o, {a: {value: 1}, b: {value: 2}}); String(o.a + o.b)",
            "3",
        ),
        (
            "let o = {a: 1}; JSON.stringify(Object.getOwnPropertyDescriptor(o, 'a'))",
            "{\"value\":1,\"writable\":true,\"enumerable\":true,\"configurable\":true}",
        ),
        (
            "let o = {a: 1}; Object.preventExtensions(o); o.b = 2; JSON.stringify(o)",
            "{\"a\":1}",
        ),
        ("String(Object.isExtensible({}))", "true"),
        (
            "let o = {}; Object.preventExtensions(o); String(Object.isExtensible(o))",
            "false",
        ),
        (
            "let o = Object.create(null); o.a = 1; JSON.stringify(o)",
            "{\"a\":1}",
        ),
        (
            "let x = 2; function f() { return x * 2; } String(f())",
            "4",
        ),
        (
            "let a = 1, b = 2; a = b = 3; String(a + b)",
            "6",
        ),
        (
            "let a = 1, b = 2, c = 3; a = b = c = 4; String(a + b + c)",
            "12",
        ),
    ];
    for (src, expected) in cases {
        let got = eval(src);
        assert!(
            matches!(&got, NixEvalResult::Str(s) if &**s == expected),
            "{src}: {}",
            show(&got)
        );
    }

    let proto = eval_js_source("Object.create({x: 1})", "create.js");
    assert!(
        matches!(&proto, NixEvalResult::Error(_)),
        "Object.create with prototype must fail: {}",
        show(&proto)
    );
}

#[test]
fn runtime_descriptor_flags_assign_statements_and_destructuring_assignment() {
    let cases = [
        (
            "let o = {}; Object.defineProperty(o, 'a', {value: 1, enumerable: false, writable: false}); let d = Object.getOwnPropertyDescriptor(o, 'a'); String(d.writable) + ',' + String(d.enumerable) + ',' + String(d.configurable)",
            "false,false,false",
        ),
        (
            "let o = {}; Object.defineProperty(o, 'a', {value: 1}); o.a = 2; String(o.a)",
            "1",
        ),
        (
            "let o = {}; Object.defineProperty(o, 'a', {value: 1}); delete o.a; String(o.a)",
            "1",
        ),
        (
            "let o = {}; Object.defineProperty(o, 'a', {value: 1, writable: true, configurable: true}); o.a = 2; String(o.a)",
            "2",
        ),
        (
            "let o = {}; Object.defineProperty(o, 'a', {value: 1, writable: true, configurable: true}); delete o.a; String(typeof o.a)",
            "undefined",
        ),
        (
            "JSON.stringify(Object.getOwnPropertyDescriptor([1, 2], 'length'))",
            "{\"value\":2,\"writable\":true,\"enumerable\":false,\"configurable\":false}",
        ),
        (
            "let a = [1, 2]; Object.assign(a, {0: 9}); a.join(',')",
            "9,2",
        ),
        (
            "let a = [1]; Object.assign(a, {2: 9}); a.join(',')",
            "1,,9",
        ),
        (
            "let o = {a: 1}; Object.assign(o, {b: 2}); JSON.stringify(o)",
            "{\"a\":1,\"b\":2}",
        ),
        ("let a = 1, b = 2; [a, b] = [b, a]; String(a) + '-' + String(b)", "2-1"),
        (
            "let a = 1, b = 2, c = 3; [a, b] = [c]; String(a) + '-' + String(b)",
            "3-null",
        ),
        (
            "let a = 9, b = 9; [a = 1, b = 2] = []; String(a + b)",
            "3",
        ),
        (
            "let a = 1, b; [b, a] = [a + 5, a + 6]; String(a) + ',' + String(b)",
            "7,6",
        ),
        (
            "let a, b; [a, {b}] = [1, {b: 2}]; String(a + b)",
            "3",
        ),
        (
            "let a, b; ({a, b} = {a: 4, b: 5}); String(a + b)",
            "9",
        ),
        (
            "let o = {a: 1}; let x, y; ([x, y] = [o.a, 9]); String(x + y)",
            "10",
        ),
        (
            "let a = 9, b = 9; ({a = 1, b = 2} = {}); String(a + b)",
            "3",
        ),
    ];
    for (src, expected) in cases {
        let got = eval(src);
        assert!(
            matches!(&got, NixEvalResult::Str(s) if &**s == expected),
            "{src}: {}",
            show(&got)
        );
    }

    let redefine = eval_js_source(
        "let o = {}; Object.defineProperty(o, 'a', {value: 1}); Object.defineProperty(o, 'a', {value: 2}); o.a",
        "redefine.js",
    );
    assert!(
        matches!(&redefine, NixEvalResult::Error(_)),
        "redefining a non-configurable property must fail: {}",
        show(&redefine)
    );

    let frozen_assign = eval_js_source(
        "let t = {}; Object.freeze(t); Object.assign(t, {a: 1}); t.a",
        "frozen_assign.js",
    );
    assert!(
        matches!(&frozen_assign, NixEvalResult::Error(_)),
        "Object.assign to a frozen object must fail: {}",
        show(&frozen_assign)
    );
}

#[test]
fn runtime_math_random_in_range() {
    for src in ["Math.random()", "Math.random(1, 2)"] {
        let got = eval(src);
        match &got {
            NixEvalResult::Float(f) => assert!((*f >= 0.0 && *f < 1.0), "{src}: {f}"),
            NixEvalResult::Int(0) => (),
            _ => panic!("{src}: {}", show(&got)),
        }
    }
    let t = eval("typeof Math.random()");
    assert!(
        matches!(&t, NixEvalResult::Str(s) if &**s == "number"),
        "{}",
        show(&t)
    );
}

#[test]
fn compilation_is_deterministic() {
    let src = "function add(a, b) { return a + b; } const o = { b: 2, a: 1 }; add(o.a, o.b);";
    let first = compile_js_source(src, "det.js").expect("first compile");
    let second = compile_js_source(src, "det.js").expect("second compile");
    assert_eq!(first, second);
}

#[test]
fn deep_nesting_is_refused_not_overflowing() {
    for depth in [600usize, 5000] {
        let src = format!("{}1{}", "(".repeat(depth), ")".repeat(depth));
        let err = compile_js_source(&src, "deep.js").expect_err("deep nesting must be refused");
        assert!(
            err.message().contains("nesting depth"),
            "unexpected error: {}",
            err.message()
        );
        assert!(err.span().is_some(), "refusal must carry a span");
    }
    let unary = format!("{}true", "!".repeat(600));
    let err = compile_js_source(&unary, "unary.js").expect_err("deep unary chain must be refused");
    assert!(
        err.message().contains("expression nesting depth"),
        "unexpected error: {}",
        err.message()
    );
    let nested_arrays = format!("{}{}", "[".repeat(600), "]".repeat(600));
    let err = compile_js_source(&nested_arrays, "arrays.js")
        .expect_err("deeply nested arrays must be refused");
    assert!(err.message().contains("nesting depth"), "{}", err.message());
}

#[test]
fn long_statement_sequence_compiles_without_stack_overflow() {
    let long: String = (0..1000)
        .map(|i| format!("let x{i}={i}"))
        .collect::<Vec<_>>()
        .join(";")
        + "; x0";
    let core = compile_js_source(&long, "long.js").expect("long sequence must compile");
    assert!(matches!(core, CoreExpr::Let(..)));
    compile_js_to_ast(&long, "long.js").expect("long sequence must lower to Ast");
    // Evaluation may hit the engine's documented LO path limit, but it must
    // return a value or an error, never crash.
    match eval_js_source(&long, "long.js") {
        NixEvalResult::Int(_) | NixEvalResult::Error(_) => {}
        other => panic!("unexpected long-sequence result: {}", show(&other)),
    }
}

#[test]
fn repeated_function_calls_are_not_corrupted() {
    assert_eq!(show(&eval("let f=(x)=>x+1; f(1)+f(2)+f(3)")), "Int(9)");
    assert_eq!(
        show(&eval(
            "function f(x){return x+1} let a=f(1); let b=f(2); let c=f(3); a+b+c"
        )),
        "Int(9)"
    );
    assert_eq!(
        show(&eval(
            "function f(x){ switch(x){ case 1: return 'one'; default: return 'other' } } f(1)+f(2)"
        )),
        "Str(\"oneother\")"
    );
    assert_eq!(
        show(&eval(
            "function f(x){ if (x<0) { return -1 } else if (x===0) { return 0 } return 1 } f(-3)+f(0)+f(2)"
        )),
        "Int(0)"
    );
    let cases: String = (1..=120)
        .map(|i| format!("case {i}: return {i}; "))
        .collect();
    let src = format!("function f(x){{ switch(x){{ {cases} default: return 0 }} }} f(1)+f(2)+f(3)");
    assert_eq!(show(&eval(&src)), "Int(6)");
}

#[test]
fn array_length_in_loop_condition_is_statically_bounded() {
    let got = eval("let a=[1,2,3]; let s=0; let i=0; while(i<a.length){ s+=a[i]; i++ } s");
    assert_eq!(show(&got), "Int(6)");
    let got = eval("let s='abc'; let i=0; let n=0; while(i<s.length){ n++; i++ } n");
    assert_eq!(show(&got), "Int(3)");
    // Reassignment and mutators still report the current length.
    assert_eq!(show(&eval("let a=[1,2]; a=[1,2,3]; a.length")), "Int(3)");
    assert_eq!(show(&eval("let a=[1,2,3]; a.push(4); a.length")), "Int(4)");
}
