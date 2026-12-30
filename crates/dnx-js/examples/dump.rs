fn main() {
    let src = std::env::args().nth(1).unwrap();
    match dnx_js::compile_js_source(&src, "<js>") {
        Ok(e) => println!("{e:#?}"),
        Err(e) => eprintln!("ERR: {e:?}"),
    }
}
