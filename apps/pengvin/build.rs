use std::path::Path;
use std::process::Command;

#[path = "build/digests.rs"]
mod digests;
#[path = "../../crates/pengvin-shader/build/source.rs"]
mod source;

fn git(args: &[&str]) -> String {
    git_in(None, args)
}

fn git_in(root: Option<&Path>, args: &[&str]) -> String {
    let mut command = Command::new("git");
    if let Some(root) = root {
        command.arg("-C").arg(root);
    }
    command
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| String::from("unknown"))
}

/// Whether tracked files had uncommitted changes at build time (untracked ones are not watched), or `None`.
fn dirty(root: &Path) -> Option<bool> {
    let output = Command::new("git")
        .arg("-C")
        .arg(root)
        .args([
            "--no-optional-locks",
            "status",
            "--porcelain",
            "--untracked-files=no",
        ])
        .output()
        .ok()?;
    output.status.success().then_some(!output.stdout.is_empty())
}

fn shader_inputs(root: &Path, digests: &mut digests::Digests) -> blake3::Hash {
    let mut hash = blake3::Hasher::new();
    let lock: toml::Table =
        toml::from_str(&std::fs::read_to_string(root.join("Cargo.lock")).unwrap()).unwrap();
    let packages = lock["package"].as_array().unwrap();
    let mut selected = std::collections::BTreeSet::new();
    let mut pending = vec![
        "pengvin-vk",
        "pengvin-gpu",
        "pengvin-shader",
        "pengvin-formats",
    ];
    while let Some(dep) = pending.pop() {
        let mut words = dep.split_whitespace();
        let name = words.next().unwrap();
        let version = words.next();
        for package in packages.iter().filter(|p| {
            p["name"].as_str() == Some(name)
                && version.is_none_or(|v| p["version"].as_str() == Some(v))
        }) {
            let id = (
                name,
                package["version"].as_str().unwrap(),
                package
                    .get("checksum")
                    .and_then(|p| p.as_str())
                    .unwrap_or_default(),
            );
            if selected.insert(id)
                && let Some(deps) = package.get("dependencies").and_then(|v| v.as_array())
            {
                pending.extend(deps.iter().filter_map(|v| v.as_str()));
            }
        }
    }
    for (name, version, checksum) in selected {
        hash.update(name.as_bytes())
            .update(&[0])
            .update(version.as_bytes())
            .update(&[0])
            .update(checksum.as_bytes());
    }
    let skipped = |relative: &Path| {
        relative.starts_with("crates/pengvin-gpu/src/d3d12x/streamed_textures")
            || relative == Path::new("crates/pengvin-gpu/src/d3d12x/streamed_textures.rs")
    };
    for path in [
        "first-uses",
        "crates/pengvin-formats/src",
        "crates/pengvin-gpu/src/d3d12x",
        "crates/pengvin-vk/src/d3d12x",
        "crates/pengvin-vk/src/vk",
        "crates/pengvin-vk/src/settings.rs",
        "crates/pengvin-vk/src/fast_hash.rs",
        "crates/pengvin-gpu/src/root.rs",
        "crates/pengvin-vk/src/root_signature.rs",
        "crates/pengvin-gpu/src/signature.rs",
    ] {
        for item in walkdir::WalkDir::new(root.join(path)).sort_by_file_name() {
            let item = item.expect("shader compilation input");
            let relative = item.path().strip_prefix(root).unwrap();
            if item.file_type().is_file() && item.path().extension().is_none_or(|x| x != "rs") && !skipped(relative) {
                hash.update(relative.as_os_str().as_encoded_bytes());
                hash.update(blake3::hash(&std::fs::read(item.path()).unwrap()).as_bytes());
            }
        }
        for (file, code) in digests.rust(&root.join(path)) {
            let relative = file.strip_prefix(root).unwrap();
            if !skipped(relative) {
                hash.update(relative.as_os_str().as_encoded_bytes());
                hash.update(code.as_bytes());
            }
        }
    }
    for path in ["crates/pengvin-formats", "crates/pengvin-gpu", "crates/pengvin-vk"] {
        let manifest = std::fs::read_to_string(root.join(path).join("Cargo.toml")).unwrap();
        hash.update(path.as_bytes());
        hash.update(blake3::hash(source::manifest(&manifest).as_bytes()).as_bytes());
    }
    for (name, value) in std::env::vars_os().collect::<std::collections::BTreeMap<_, _>>() {
        if matches!(
            name.to_str(),
            Some("CARGO_FEATURE_DIAGNOSTICS" | "CARGO_FEATURE_PROFILING")
        ) {
            hash.update(name.as_encoded_bytes())
                .update(value.as_encoded_bytes());
        }
    }
    hash.finalize()
}

fn main() {
    println!("cargo:rustc-link-arg-bin=pengvin=-Wl,--compress-debug-sections=zlib");
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let snapshot = root.join(".snapshot");
    let (hash, commit, branch, count, commit_date, dirty) =
        if !root.join(".git").exists() && snapshot.is_file() {
            println!("cargo:rerun-if-changed={}", snapshot.display());
            let id = std::fs::read_to_string(snapshot).unwrap();
            assert!(id.len() == 40 && id.bytes().all(|b| b.is_ascii_hexdigit()));
            (
                id[..8].to_owned(),
                id,
                "snapshot".into(),
                "0".into(),
                "unknown".into(),
                "Some(false)",
            )
        } else {
            let hash = git(&["rev-parse", "--short=8", "HEAD"]);
            let commit = git(&["rev-parse", "HEAD"]);
            let branch = git(&["rev-parse", "--abbrev-ref", "HEAD"]);
            let count = git(&["rev-list", "--count", "HEAD"]);
            let commit_date = git(&["log", "-1", "--format=%cs"]);

            let dirty = match dirty(&root) {
                Some(true) => "Some(true)",
                Some(false) => "Some(false)",
                None => "None",
            };

            (hash, commit, branch, count, commit_date, dirty)
        };
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let mut digests = digests::Digests::open(out.join("digests"));
    let inputs = shader_inputs(&root, &mut digests);
    digests.save();
    std::fs::write(out.join("shader_inputs"), inputs.to_hex().as_str()).unwrap();
    std::fs::write(
        out.join("git.rs"),
        format!(
            "const GIT_HASH: &str = {hash:?};\nconst GIT_COMMIT: &str = {commit:?};\nconst GIT_BRANCH: &str = {branch:?};\nconst GIT_COUNT: &str = {count:?};\nconst COMMIT_DATE: &str = {commit_date:?};\nconst GIT_DIRTY: Option<bool> = {dirty};\n"
        ),
    )
    .unwrap();
    if branch == "snapshot" && !root.join(".git").exists() {
        for relative in ["apps", "crates", "mods", "Cargo.toml", "Cargo.lock", "first-uses"] {
            println!("cargo:rerun-if-changed={}", root.join(relative).display());
        }
        return;
    }
    for file in ["HEAD", "logs/HEAD", "index"] {
        let path = git_in(
            Some(&root),
            &["rev-parse", "--path-format=absolute", "--git-path", file],
        );
        if path != "unknown" {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    // An edit to anything the repository tracks changes the dirty state, and data outside the
    // workspace members (routes, first uses, patches) is built in too. The repository root itself
    // is not watched: it holds `target/`, which would rerun the build script on every build.
    let tracked = git_in(Some(&root), &["ls-tree", "--name-only", "HEAD"]);
    let entries: Vec<&str> = if tracked == "unknown" {
        vec!["apps", "crates", "Cargo.toml", "Cargo.lock"]
    } else {
        tracked.lines().collect()
    };
    for relative in entries {
        println!("cargo:rerun-if-changed={}", root.join(relative).display());
    }
}
