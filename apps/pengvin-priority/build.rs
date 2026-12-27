use std::path::Path;
use std::process::Command;

const SIGNED: &str = "signed/pengvin-priority";
const SIGNATURE: usize = 64;
const RELEASE: usize = 4;

fn digest(files: &[&str]) -> u64 {
    files.iter().flat_map(|file| std::fs::read(file).unwrap_or_else(|why| panic!("{file}: {why}"))).fold(0xcbf2_9ce4_8422_2325, |sum, byte| {
        (sum ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn main() {
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=object");
    println!("cargo:rerun-if-changed={SIGNED}");
    let sources = ["src/scheduler.bpf.c", "src/shared.h"];
    let object = format!("object/{:016x}.o", digest(&sources));
    if !Path::new(&object).is_file() {
        for old in std::fs::read_dir("object").into_iter().flatten().flatten() {
            let _ = std::fs::remove_file(old.path());
        }
        let _ = std::fs::create_dir_all("object");
        let full = Path::new(&std::env::var("OUT_DIR").expect("cargo sets OUT_DIR")).join("scheduler.o");
        let mut clang = Command::new("clang");
        clang.args(["-O2", "-g", "-mcpu=v3", "-target", "bpf", "-D__TARGET_ARCH_x86", "-Wall", "-Werror", "-fdebug-compilation-dir=."]);
        let multiarch = Path::new("/usr/include/x86_64-linux-gnu");
        if multiarch.is_dir() {
            clang.arg("-idirafter").arg(multiarch);
        }
        let built = clang.args(["-c", sources[0], "-o"]).arg(&full).status();
        assert!(built.is_ok_and(|status| status.success()), "scheduler.bpf.c changed and clang could not build it");
        let strip = Command::new("llvm-strip").arg("-g").arg(&full).args(["-o", &object]).status();
        assert!(strip.is_ok_and(|status| status.success()), "llvm-strip could not finish {object}");
    }
    let mut all: Vec<String> = std::fs::read_dir("src").expect("src").flatten().map(|entry| entry.path().display().to_string()).collect();
    all.sort();
    let all: Vec<&str> = all.iter().map(String::as_str).collect();
    let object = std::fs::canonicalize(&object).expect("the object is there");
    println!("cargo:rustc-env=SCHEDULER_OBJECT={}", object.display());
    let sources = digest(&all);
    println!("cargo:rustc-env=PRIORITY_SOURCES={sources:016x}");
    let signed = std::fs::read(SIGNED).unwrap_or_default();
    let from = signed.len().checked_sub(SIGNATURE + RELEASE).and_then(|end| signed[..end].last_chunk().copied());
    if from.map(u64::from_le_bytes) != Some(sources) {
        println!("cargo:warning=players get the signed program, which is from other sources: scripts/sign-priority.sh signs this one");
    }
}
