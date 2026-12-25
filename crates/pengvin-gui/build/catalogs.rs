use std::path::Path;

/// Writes `catalogs.rs` into `out`: every `.po` file in `dir`, the translations, in the order of their codes. A file
/// added there is a language the windows offer.
pub fn write(dir: &Path, out: &Path) {
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut files: Vec<_> = std::fs::read_dir(dir).map(|entries| entries.filter_map(|entry| Some(entry.ok()?.path())).collect()).unwrap_or_default();
    files.retain(|path| path.extension().is_some_and(|ext| ext == "po"));
    files.sort();
    let mut code = String::from("const CATALOGS: &[(&str, &str)] = &[\n");
    for path in files {
        println!("cargo:rerun-if-changed={}", path.display());
        let name = path.file_stem().unwrap().to_string_lossy();
        code += &format!("    ({name:?}, include_str!({:?})),\n", path.canonicalize().unwrap());
    }
    std::fs::write(out.join("catalogs.rs"), code + "];\n").unwrap();
}
