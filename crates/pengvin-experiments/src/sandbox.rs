use crate::{model::Config, storage};
use anyhow::{Context, Result, ensure};
use pengvin_core::measurement::{self, Task};
use pengvin_core::mesa::Driver;

use crate::display::Display;
use std::{
    ffi::OsStr,
    fs,
    path::{Path, PathBuf},
    process::Stdio,
};
use tokio::process::Command;

type InstallProfile = fn(&Path, &Path, Option<(&[u8], &[u8])>) -> std::io::Result<()>;

const ENVIRONMENT: [&str; 6] = [
    "--setenv",
    "HOME",
    "/home/experiment",
    "--setenv",
    "LANG",
    "C.UTF-8",
];

#[derive(Clone)]
pub struct Profile {
    pub install_profile: InstallProfile,
    pub gpu: Option<[u32; 2]>,
    pub mesa: Option<Driver>,
    pub game: PathBuf,
    pub shader_cache: PathBuf,
    pub deps: PathBuf,
    pub keep_free: u64,
    pub compile_keep_free: u64,
    pub swap_max: u64,
    pub check_graphics: fn(&str, &Path) -> Result<()>,
    pub config: std::sync::Arc<dyn Fn(&Config, bool) -> Result<String> + Send + Sync>,
}

impl Profile {
    pub fn check(&self, experiment: &crate::model::Experiment) -> Result<()> {
        let study = &experiment.settings;
        if let Some(plan) = &study.radv {
            ensure!(
                crate::radv::available(self)
                    && plan.recipe == crate::radv::recipe()
                    && plan.upstream == pengvin_core::mesa::COMMIT,
                "This experiment needs the local Mesa checkout and build tools."
            );
        }
        if let Some(driver) = self.mesa {
            self.mesa_manifest(driver, study.radv.is_some())?;
        }
        for settings in experiment.configs() {
            let config = self.benchmark_config(experiment, &settings)?;
            (self.check_graphics)(&config, &self.deps)?;
        }
        Ok(())
    }
    fn mesa_manifest(&self, driver: Driver, custom: bool) -> Result<serde_json::Value> {
        let (label, library) = match driver {
            Driver::Radv => ("RADV", "libvulkan_radeon.so"),
            Driver::Nvk => ("NVK", "libvulkan_nouveau.so"),
        };
        let path = self.deps.join(driver.icd());
        let repair = || format!("Patched {label} needs repair");
        let bytes = fs::read(&path).with_context(|| format!("Patched {label} is not installed"))?;
        let mut manifest: serde_json::Value = serde_json::from_slice(&bytes).with_context(repair)?;
        let name = manifest["ICD"]["library_path"].as_str().with_context(repair)?;
        if custom {
            ensure!(driver == Driver::Radv, "This experiment requires RADV.");
            manifest["ICD"]["library_path"] = "/libvulkan_radeon.so".into();
        } else {
            let root = self.deps.canonicalize()?;
            let install = root.join(driver.install_dir());
            let library = [
                path.parent().unwrap().join(name),
                install.join("lib").join(library),
                install.join("lib64").join(library),
            ]
            .into_iter()
            .filter_map(|file| file.canonicalize().ok())
            .find(|file| file.starts_with(&install) && file.is_file())
            .with_context(repair)?;
            manifest["ICD"]["library_path"] = Path::new("/deps")
                .join(library.strip_prefix(root)?)
                .to_string_lossy()
                .into_owned()
                .into();
        }
        Ok(manifest)
    }
    fn mount_deps(
        &self,
        cmd: &mut Command,
        work: &Path,
        radv: Option<&crate::radv::Artifact>,
    ) -> Result<()> {
        bind(cmd, "--ro-bind-try", &self.deps, "/deps");
        if let Some(driver) = self.mesa {
            let manifest = self.mesa_manifest(driver, radv.is_some())?;
            let local = work.join("mesa.json");
            fs::write(&local, serde_json::to_vec(&manifest)?)?;
            bind(cmd, "--ro-bind", local, Path::new("/deps").join(driver.icd()));
            if let Some(artifact) = radv {
                bind(cmd, "--ro-bind", &artifact.binary, "/libvulkan_radeon.so");
            }
        }
        Ok(())
    }
    pub fn benchmark_config(
        &self,
        experiment: &crate::model::Experiment,
        settings: &Config,
    ) -> Result<String> {
        (self.config)(settings, !experiment.settings.configuration)
    }
}

fn bind(cmd: &mut Command, flag: &str, from: impl AsRef<OsStr>, to: impl AsRef<OsStr>) {
    cmd.arg(flag).arg(from).arg(to);
}

fn nix_paths(key: &str, leaf: &str) -> Vec<PathBuf> {
    std::env::split_paths(&std::env::var_os(key).unwrap_or_default())
        .filter(|p| p.starts_with("/nix/store") && p.ends_with(leaf) && p.components().count() == 5)
        .collect()
}

fn bwrap(mut cmd: Command) -> Command {
    cmd.args([
        "--unshare-user",
        "--disable-userns",
        "--cap-drop",
        "ALL",
        "--unshare-net",
        "--unshare-ipc",
        "--unshare-uts",
        "--unshare-pid",
        "--unshare-cgroup-try",
        "--hostname",
        "pengvin",
        "--new-session",
        "--die-with-parent",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/run",
        "--dir",
        "/home/experiment",
    ]);
    for path in [
        "/usr",
        "/bin",
        "/sbin",
        "/lib",
        "/lib64",
        "/lib32",
        "/nix/store",
        "/run/current-system",
        "/opt/cuda",
        "/etc/ld.so.cache",
        "/etc/alternatives",
        "/etc/vulkan",
        "/etc/drirc",
        "/etc/fonts",
        "/etc/localtime",
        "/etc/os-release",
    ] {
        bind(&mut cmd, "--ro-bind-try", path, path);
    }

    let mut bins = nix_paths("PATH", "bin");
    bins.extend([
        PathBuf::from("/usr/local/bin"),
        PathBuf::from("/usr/bin"),
        PathBuf::from("/bin"),
        PathBuf::from("/run/current-system/sw/bin"),
    ]);
    for bin in &bins {
        let path = bin.join("systemd-run");
        if let Ok(target) = path.canonicalize() {
            let destination = if path.is_symlink() { target } else { path };
            bind(&mut cmd, "--ro-bind", "/dev/null", destination);
        }
    }
    bins.insert(0, PathBuf::from("/tools/bin"));
    cmd.args(["--clearenv", "--setenv", "PATH"])
        .arg(std::env::join_paths(bins).unwrap());
    cmd.stdin(Stdio::null()).kill_on_drop(true);
    cmd
}

fn channel() -> Result<String> {
    let toolchain: toml::Table = toml::from_str(include_str!("../../../rust-toolchain.toml"))?;
    Ok(toolchain["toolchain"]["channel"]
        .as_str()
        .context("missing Rust toolchain")?
        .to_owned())
}

const NIX_CARGO_CONFIG: &str = "etc/pengvin/cargo.toml";

fn nix_rust() -> Option<PathBuf> {
    nix_paths("PATH", "bin").into_iter().find_map(|bin| {
        let root = bin.parent()?;
        root.join(NIX_CARGO_CONFIG)
            .is_file()
            .then(|| root.to_owned())
    })
}

fn base_compiler(build: Option<&Path>, channel: &str, reserve: u64) -> Result<(Command, u64)> {
    let (mut cmd, limit) = limited(reserve, 0, false)?;
    cmd.args(ENVIRONMENT).args([
        "--setenv",
        "CARGO_HOME",
        "/build/cargo",
        "--setenv",
        "CARGO_TARGET_DIR",
        "/build/target",
    ]);
    if let Some(build) = build {
        bind(&mut cmd, "--bind", build, "/build");
    }
    if let Some(root) = nix_rust() {
        bind(&mut cmd, "--symlink", &root, "/tools");
        bind(
            &mut cmd,
            "--ro-bind",
            root.join(NIX_CARGO_CONFIG),
            "/build/cargo/config.toml",
        );
        return Ok((cmd, limit));
    }
    let rustup = std::env::var_os("RUSTUP_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| storage::home().join(".rustup"));
    let toolchain = rustup
        .join("toolchains")
        .join(format!("{channel}-x86_64-unknown-linux-gnu"));
    if toolchain.is_dir() {
        bind(&mut cmd, "--ro-bind", toolchain, "/tools");
    }
    if build.is_some() {
        let cargo = std::env::var_os("CARGO_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| storage::home().join(".cargo"));
        for name in ["cache", "index"] {
            bind(
                &mut cmd,
                "--ro-bind-try",
                cargo.join("registry").join(name),
                format!("/build/cargo/registry/{name}"),
            );
        }
    }
    Ok((cmd, limit))
}

fn compiler_id(bytes: &[u8]) -> String {
    let mut hash = blake3::Hasher::new();
    hash.update(b"sandbox-v6");
    hash.update(bytes);
    if let Some(root) = nix_rust() {
        hash.update(root.as_os_str().as_encoded_bytes());
    }
    hash.finalize().to_hex().to_string()
}

fn compiler_hint() -> PathBuf {
    let id = compiler_id(include_bytes!("../../../rust-toolchain.toml"));
    storage::cache().join(format!("compiler-{id}"))
}

pub fn last_compiler() -> Option<String> {
    fs::read_to_string(compiler_hint())
        .ok()
        .filter(|id| crate::model::hex(id, 64))
}

fn build_script(script: &str) -> String {
    format!(r#"
if ! command -v glslangValidator >/dev/null; then
    tool=$(command -v glslang) || exit 42
    mkdir /tmp/shader-tools
    ln -s "$tool" /tmp/shader-tools/glslangValidator
    export PATH="/tmp/shader-tools:$PATH"
fi
glslangValidator --version >/dev/null || exit 42
{script}"#)
}

pub async fn ready() -> Result<String> {
    Display::open()?;
    let channel = channel()?;
    let output = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        base_compiler(None, &channel, 2048)?.0
            .args(["--", "sh", "-ec"])
            .arg(build_script(r#"
cc --version >/dev/null || exit 43
strip --version >/dev/null || exit 44
git --version >/dev/null || exit 45
tar --version >/dev/null || exit 46
cargo -V >/dev/null
exec rustc -vV
"#))
            .output(),
    )
    .await
    .context("The experiment setup check timed out.")?
    .map_err(|error| {
        let message = match error.kind() {
            std::io::ErrorKind::NotFound => "PengVIn couldn't find bwrap on PATH.",
            std::io::ErrorKind::PermissionDenied => {
                "PengVIn doesn't have permission to run bubblewrap."
            }
            _ => "PengVIn couldn't start bubblewrap.",
        };
        anyhow::Error::new(error).context(message)
    })?;
    if !output.status.success() {
        let reason = String::from_utf8_lossy(&output.stderr);
        let message = match output.status.code() {
            Some(42) => "The experiment sandbox couldn't run glslangValidator or glslang.".into(),
            Some(43) => "The experiment sandbox couldn't run the C compiler (cc).".into(),
            Some(44) => "The experiment sandbox couldn't run strip from binutils.".into(),
            Some(45) => "The experiment sandbox couldn't run Git.".into(),
            Some(46) => "The experiment sandbox couldn't run tar.".into(),
            _ if reason.starts_with("bwrap:") => "Bubblewrap couldn't start the experiment sandbox.".into(),
            _ => format!("Experiments require Rust {channel} and Cargo."),
        };
        return Err(anyhow::anyhow!("{}", reason.trim()).context(message));
    }
    let version = std::str::from_utf8(&output.stdout)?
        .lines()
        .find_map(|line| line.strip_prefix("release: "))
        .context("Couldn't check the Rust version.")?;
    ensure!(
        version == channel,
        "Experiments require Rust {channel}, but this PC has {version}."
    );
    let id = compiler_id(&output.stdout);
    if last_compiler().as_ref() != Some(&id) {
        let _ = fs::write(compiler_hint(), &id);
    }
    Ok(id)
}

pub fn extract(view: &Path, reserve: u64) -> Result<Command> {
    let (mut cmd, _) = limited(reserve, 0, false)?;
    storage::folder(&view.join("src"))?;
    bind(&mut cmd, "--bind", view.join("src"), "/src");
    bind(&mut cmd, "--ro-bind", view.join("base.tar"), "/base.tar");
    bind(
        &mut cmd,
        "--ro-bind",
        view.join("source.diff"),
        "/source.diff",
    );
    cmd.args([
        "--chdir",
        "/src",
        "--",
        "sh",
        "-ec",
        "tar -xf /base.tar && git apply --no-index --allow-empty --whitespace=nowarn /source.diff",
    ])
    .stdout(Stdio::null());
    Ok(cmd)
}

pub fn radv(
    root: &Path,
    archive: &Path,
    patch: &Path,
    profile: &Profile,
    key: &str,
) -> Result<Command> {
    let (mut cmd, limit) = limited(profile.compile_keep_free, 0, false)?;
    bind(&mut cmd, "--ro-bind", profile.deps.join("venv"), "/venv");
    bind(&mut cmd, "--ro-bind", archive, "/mesa.tar");
    bind(&mut cmd, "--ro-bind", patch, "/mesa.patch");
    bind(&mut cmd, "--bind", root, "/work");
    let jobs = build_jobs(limit, 4);
    cmd.args(ENVIRONMENT).args(["--chdir","/work","--","sh","-ec",r#"
export PATH="/venv/bin:$PATH"
mkdir source
cd source
tar -xf /mesa.tar
git apply --no-index --whitespace=nowarn /mesa.patch
jobs="$1"
shift
/venv/bin/python -m mesonbuild.mesonmain setup /work/build /work/source --wrap-mode=nodownload --prefix=/deps/mesa-inst "$@"
ninja -C /work/build -j "$jobs" src/amd/vulkan/libvulkan_radeon.so
strip --strip-debug -o /work/libvulkan_radeon.so /work/build/src/amd/vulkan/libvulkan_radeon.so
"#,"radv",&jobs]).args(pengvin_core::mesa::Driver::Radv.meson(&key[..40])).stdout(Stdio::piped());
    Ok(cmd)
}

pub fn compile(view: &Path, tree: &str, reserve: u64) -> Result<Command> {
    let build = view.join("build");
    let output = view.join("output");
    storage::folder(&build)?;
    storage::folder(&output)?;
    let (mut cmd, limit) = base_compiler(Some(&build), &channel()?, reserve)?;
    bind(&mut cmd, "--bind", &output, "/output");
    bind(&mut cmd, "--ro-bind", view.join("src"), "/src");
    let jobs = build_jobs(limit, 6);
    cmd.args([
        "--chdir",
        "/src",
        "--",
        "sh",
        "-ec",
        &build_script(r#"
cargo build --frozen --release --no-default-features -j "$2" -p pengvin --message-format=json
strip --strip-debug -o /output/pengvin /build/target/release/pengvin
printf '%s' "$1" >/output/revision
"#),
        "build",
        tree,
        &jobs,
    ])
    .stdout(Stdio::piped());
    Ok(cmd)
}

#[derive(Clone, Copy)]
pub enum Phase<'a> {
    Identify,
    Probe(Option<u32>),
    Update(&'a Path),
    Native(&'a Path, crate::model::Scenario, bool, bool, &'a [u32]),
    Prepare(&'a Path),
    Verify(&'a Path),
    Measure(&'a Path),
    Diagnostics(&'a Path),
}

fn build_jobs(limit_mib: u64, max: usize) -> String {
    let by_memory = (limit_mib.saturating_sub(2048) / 2048).max(1) as usize;
    std::thread::available_parallelism().map_or(1, |n| n.get().min(max).min(by_memory)).to_string()
}

fn limited(reserve: u64, swap: u64, benchmark: bool) -> Result<(Command, u64)> {
    ensure!(
        std::env::var_os("XDG_RUNTIME_DIR")
            .is_some_and(|dir| Path::new(&dir).join("systemd/private").exists()),
        "Experiments require a systemd user session."
    );
    let available = crate::hardware::meminfo("MemAvailable:")
        .context("available memory unknown")?
        / 1024;
    let limit = available.saturating_sub(reserve);
    ensure!(limit >= 2048, "Not enough free memory for this experiment.");
    let mut cmd = Command::new("systemd-run");
    cmd.args([
        "--user",
        "--scope",
        "--collect",
        "--quiet",
        "-p",
        "TasksMax=1024",
        "-p",
        &format!("MemoryMax={limit}M"),
        "-p",
        &format!("MemorySwapMax={swap}M"),
        "--",
        "bwrap",
    ]);
    let mut cmd = bwrap(cmd);
    crate::filter::install(&mut cmd, benchmark)?;
    Ok((cmd, limit))
}

fn sandbox_command(profile: &Profile, launch: bool) -> Result<Command> {
    let (reserve, swap) = if launch {
        (profile.keep_free, profile.swap_max)
    } else {
        (profile.compile_keep_free, 0)
    };
    let (mut cmd, _) = limited(reserve, swap, true)?;
    cmd.args(ENVIRONMENT).args([
        "--setenv",
        "WAYLAND_DISPLAY",
        "wayland-0",
        "--setenv",
        "XDG_RUNTIME_DIR",
        "/run/wayland",
    ]);
    let libraries = nix_paths("LD_LIBRARY_PATH", "lib");
    if !libraries.is_empty() {
        cmd.args(["--setenv", "LD_LIBRARY_PATH"])
            .arg(std::env::join_paths(libraries)?);
    }
    Ok(cmd)
}

pub fn benchmark(
    work: &Path,
    build: &crate::executor::Build,
    profile: &Profile,
    phase: Phase<'_>,
    first: bool,
    instruments: Option<measurement::Instruments>,
    display: &Display,
) -> Result<Command> {
    let launch = matches!(
        phase,
        Phase::Native(..) | Phase::Measure(_) | Phase::Diagnostics(_)
    );
    let mut cmd = sandbox_command(profile, launch)?;
    bind(
        &mut cmd,
        "--ro-bind",
        &display.relay_socket,
        "/run/wayland/wayland-0",
    );
    bind(&mut cmd, "--ro-bind", "/sys", "/sys");
    bind(
        &mut cmd,
        "--ro-bind-try",
        "/run/udev/data",
        "/run/udev/data",
    );
    bind(
        &mut cmd,
        "--ro-bind-try",
        "/run/opengl-driver",
        "/run/opengl-driver",
    );
    for item in fs::read_dir("/dev")?.flatten() {
        let name = item.file_name();
        if name == "dri" || (profile.mesa.is_none() && name.to_string_lossy().starts_with("nvidia")) {
            bind(&mut cmd, "--dev-bind", item.path(), item.path());
        }
    }
    bind(
        &mut cmd,
        "--ro-bind",
        profile.game.canonicalize()?,
        "/title",
    );
    profile.mount_deps(&mut cmd, work, build.radv.as_ref())?;
    bind(&mut cmd, "--ro-bind", &build.binary, "/pengvin");
    bind(
        &mut cmd,
        "--ro-bind",
        work.join("config.toml"),
        "/config.toml",
    );
    bind(&mut cmd, "--bind", work.join("out"), "/out");
    let data = work.join("data");
    storage::folder(&data)?;
    bind(
        &mut cmd,
        "--bind",
        &data,
        "/home/experiment/.local/share/PengVIn",
    );
    let destination = "/home/experiment/.cache";
    let action = match phase {
        Phase::Identify => Task::Identify,
        Phase::Probe(compute) => Task::Probe { compute },
        Phase::Prepare(cache) => {
            bind(&mut cmd, "--bind", cache, destination);
            Task::Prepare
        }
        Phase::Diagnostics(cache)
        | Phase::Native(cache, ..)
        | Phase::Update(cache)
        | Phase::Measure(cache)
        | Phase::Verify(cache) => {
            let upper = work.join("writes");
            let scratch = work.join("scratch");
            fs::create_dir(&upper)?;
            fs::create_dir(&scratch)?;
            cmd.arg("--overlay-src")
                .arg(cache)
                .arg("--overlay")
                .arg(upper)
                .arg(scratch)
                .arg(destination);
            match phase {
                Phase::Verify(_) | Phase::Update(_) => Task::Prepare,
                Phase::Native(_, scenario, diagnostics, gpu, shaders) => {
                    Task::Gameplay {
                        route: scenario.route().context("invalid gameplay route")?,
                        diagnostics,
                        gpu,
                        shaders: shaders.to_vec(),
                    }
                }
                _ => Task::Measure {
                    diagnostics: matches!(phase, Phase::Diagnostics(_)),
                },
            }
        }
    };
    let request = work.join("request.json");
    fs::write(
        &request,
        serde_json::to_vec(&measurement::Request {
            version: measurement::VERSION,
            first,
            task: action,
            instruments,
        })?,
    )?;
    bind(&mut cmd, "--ro-bind", request, "/request.json");
    cmd.args([
        "--chdir",
        "/tmp",
        "--",
        "/pengvin",
        "measure",
        "/request.json",
    ]);
    cmd.stderr(Stdio::piped()).stdout(Stdio::piped());
    Ok(cmd)
}
