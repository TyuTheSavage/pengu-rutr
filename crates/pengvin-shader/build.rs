use std::fs;
use std::path::PathBuf;

#[path = "build/source.rs"]
mod source;
#[path = "build/trace.rs"]
mod trace;

const WHOLE: &str = "ir/graph/";

fn feed(state: &mut blake3::Hasher, name: &str, text: &str) {
    state.update(name.as_bytes()).update(&[0]);
    state.update(blake3::hash(source::code(text).as_bytes()).as_bytes());
}

fn main() {
    let root = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let src = root.join("src");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=Cargo.toml");
    let mut common = blake3::Hasher::new();
    common.update(b"pengvin-trace-v1");
    feed(&mut common, "trace", include_str!("build/trace.rs"));
    feed(&mut common, "source", include_str!("build/source.rs"));
    common
        .update(source::manifest(&fs::read_to_string(root.join("Cargo.toml")).unwrap()).as_bytes());
    common.update(&[u8::from(cfg!(feature = "op-tally"))]);
    let mut state = common.clone();
    let mut program = trace::Program::default();
    let mut parsed = Vec::new();
    let mut whole = String::new();
    for file in source::rust(&src) {
        let rel = file.path.strip_prefix(&src).unwrap();
        if rel.starts_with("harness") {
            continue;
        }
        let name = rel.to_str().unwrap().replace('\\', "/");
        feed(&mut state, &name, &file.text);
        if matches!(name.as_str(), "dependencies.rs" | "lib.rs") {
            feed(&mut common, &name, &file.text);
            continue;
        }
        if name.starts_with(WHOLE) {
            whole.push_str(&name);
            whole.push_str(&source::code(&file.text));
            continue;
        }
        let syntax = program.parse(&name, &file.text);
        parsed.push((name, file, syntax));
    }
    let mut files = std::collections::HashMap::new();
    for (name, file, syntax) in parsed {
        let mut code = fs::read_to_string(&file.path).unwrap();
        program.instrument(&name, &syntax, &file.text, &mut code);
        files.insert(file.path, code);
    }
    for item in walkdir::WalkDir::new(&src) {
        let path = item.unwrap().into_path();
        let rel = path.strip_prefix(&src).unwrap();
        if path.extension().is_none_or(|x| x != "rs") || rel.starts_with("harness") {
            continue;
        }
        let dest = out.join(rel);
        fs::create_dir_all(dest.parent().unwrap()).unwrap();
        if let Some(code) = files.remove(&path) {
            fs::write(dest, code).unwrap();
        } else if rel.components().count() > 1 {
            fs::copy(path, dest).unwrap();
        }
    }
    fs::write(out.join("translator.rs"), "pub mod dxbc; pub mod gfx10; pub(crate) mod ir; pub mod lane; pub mod linkage; pub mod merge; pub mod native; pub mod recode; pub mod spirv;").unwrap();
    fs::write(out.join("source_hash"), state.finalize().to_hex().as_str()).unwrap();
    fs::write(out.join("graph"), program.whole(WHOLE, whole).to_string()).unwrap();
    let units = program.finish(&mut common);
    fs::write(out.join("layout"), common.finalize().as_bytes()).unwrap();
    fs::write(out.join("units"), units.as_flattened()).unwrap();
}
