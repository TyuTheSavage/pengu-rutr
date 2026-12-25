#[path = "build/catalogs.rs"]
mod catalogs;
#[cfg(feature = "interpreted")]
#[path = "build/interpreted.rs"]
mod interpreted;

const INTERFACE: &str = "ui/app.slint";

#[cfg(feature = "interpreted")]
fn interpret() -> bool {
    if !matches!(std::env::var("OPT_LEVEL").as_deref(), Ok("0" | "1")) {
        return false;
    }
    let root = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    interpreted::compile(&root.join(INTERFACE), &out);
    println!("cargo:rustc-cfg=interpreted");
    true
}

#[cfg(not(feature = "interpreted"))]
fn interpret() -> bool {
    false
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build/interpreted.rs");
    println!("cargo:rustc-check-cfg=cfg(interpreted)");
    println!("cargo:rerun-if-changed=build/catalogs.rs");
    let root = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    catalogs::write(&root.join("translations"), &std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()));
    if interpret() {
        return;
    }
    slint_build::compile_with_config(
        INTERFACE,
        slint_build::CompilerConfiguration::new()
            .with_style("fluent-dark".into())
            .embed_resources(slint_build::EmbedResourcesKind::EmbedFiles),
    )
    .expect("compile the interface");
}
