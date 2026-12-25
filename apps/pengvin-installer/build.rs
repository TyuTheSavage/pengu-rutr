#[path = "../../crates/pengvin-gui/build/catalogs.rs"]
mod catalogs;

use std::path::Path;
use std::process::Command;

// The commit the installer is built from, as the launcher's build script finds it: from Git, or from `.snapshot`
// in a source tree without one. Empty when neither is there.
fn commit(root: &Path) -> String {
    let snapshot = root.join(".snapshot");
    if !root.join(".git").exists() && snapshot.is_file() {
        println!("cargo:rerun-if-changed={}", snapshot.display());
        let id = std::fs::read_to_string(snapshot).unwrap_or_default();
        return id.get(..8).filter(|id| id.bytes().all(|b| b.is_ascii_hexdigit())).unwrap_or("").to_owned();
    }
    let git = |args: &[&str]| {
        Command::new("git")
            .arg("-C")
            .arg(root)
            .args(args)
            .output()
            .ok()
            .filter(|output| output.status.success())
            .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
            .unwrap_or_default()
    };
    for file in ["HEAD", "logs/HEAD"] {
        let path = git(&["rev-parse", "--path-format=absolute", "--git-path", file]);
        if !path.is_empty() {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    git(&["rev-parse", "--short=8", "HEAD"])
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    std::fs::write(out.join("commit.rs"), format!("const COMMIT: &str = {:?};\n", commit(&root))).unwrap();
    // The launcher's translations, which hold the installer's text too.
    catalogs::write(&root.join("crates/pengvin-gui/translations"), &out);
    slint_build::compile_with_config(
        "installer.slint",
        slint_build::CompilerConfiguration::new()
            .with_style("fluent-dark".into())
            .embed_resources(slint_build::EmbedResourcesKind::EmbedFiles),
    )
    .expect("compile the installer");
}
