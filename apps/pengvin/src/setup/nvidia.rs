use std::fs;
use pengvin_core::config::en;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use pengvin_gpu::external::dlss::{Active, Arithmetic, ENGINE, Files, LEGACY, engine_path};
use pengvin_gpu::vk::dlssg::{self, NVML};
use pengvin_gpu::vk::host::MenuFacts;
use pengvin_gpu::vk::ngx;

use super::kernels;
use super::sdk::{Download, fetch, verified};
use super::tool::{self, tool};
use crate::run::driver::{FrameGenerationKernels, Gpu, gpus};
use crate::run::failure::{At, Failure};
use crate::run::{Reporter, child};

const D4R: &str = "https://codeload.github.com/countervolts/d4r/tar.gz/5f64897f72c90cd5ad74e9a3c879e6e4385bad3d";
const KIT: &str = "https://github.com/countervolts/d4r/releases/download/v0.2.0/d4r-0.2.0-linux.zip";
const PROTON: &str =
    "https://github.com/GloriousEggroll/proton-ge-custom/releases/download/GE-Proton11-3/GE-Proton11-3.tar.gz";
const NVXRT: &str = "https://codeload.github.com/HoppCX/dlssg-amd/tar.gz/784abb8c43f1d0086690fdb0406feb8958f9b88e";
const SDK: &str = "https://raw.githubusercontent.com/NVIDIA/DLSS/9981c6350dc58c0ce21f024fd65e31e851c31689";

struct SdkLibrary {
    name: &'static str,
    sha256: &'static str,
}

const SR: SdkLibrary = SdkLibrary {
    name: "libnvidia-ngx-dlss.so",
    sha256: "30982c937afed85c96b8d313323de9a650a2eec6de1bb0f714b21750f4ce98f6",
};
const RR: SdkLibrary = SdkLibrary {
    name: "libnvidia-ngx-dlssd.so",
    sha256: "a5d59de18841f15779039dda567a15dd723ba737915f489271fdb5f109fbfb96",
};
const FG: SdkLibrary = SdkLibrary {
    name: dlssg::LIBRARY_NAME,
    sha256: "574839cae01c835de4d5845c36ca9cf75361f8160bd52397142c36a24e29e6f7",
};

const SHIM: &str = include_str!("../../../../crates/pengvin-nvml/src/lib.rs");
const SCALAR_MMA: &str = include_str!("../../../../patches/dlssg-amd-scalar-mma.patch");
const BUILD: &[tool::Need] = &[
    tool("curl", "curl", "curl", "curl"),
    tool("tar", "tar", "tar", "tar"),
    tool("bash", "bash", "bash", "bash"),
    tool("g++", "gcc", "gcc-c++", "g++"),
    tool("python3", "python", "python3", "python3"),
    tool("glslangValidator", "glslang", "glslang", "glslang-tools"),
    tool::library("vulkan", "vulkan-icd-loader", "vulkan-loader-devel", "libvulkan-dev"),
    tool::header("vulkan/vulkan.h", "vulkan-headers", "vulkan-headers", "libvulkan-dev"),
];

const RUSTC: tool::Need = tool("rustc", "rust", "rust", "rustc");

fn binary(path: &Path) -> bool {
    use std::io::Read;
    let mut header = [0; 20];
    fs::File::open(path)
        .and_then(|mut file| file.read_exact(&mut header))
        .is_ok()
        && header.starts_with(b"\x7fELF\x02\x01")
        && header[16..] == [3, 0, 62, 0]
}

fn validated(dir: &Path, manifest: &serde_json::Value, required: &[&str]) -> bool {
    let Some(files) = manifest.as_object() else {
        return false;
    };
    required.iter().all(|key| files.contains_key(*key))
        && files.iter().all(|(file, hash)| {
            !file.is_empty()
                && Path::new(file)
                    .components()
                    .all(|c| matches!(c, Component::Normal(_)))
                && hash
                    .as_str()
                    .is_some_and(|sha| verified(&dir.join(file), sha))
        })
}

fn model(dir: &Path, preset: Active) -> bool {
    let json = |name: &str| {
        fs::read(dir.join(name))
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .unwrap_or_default()
    };
    let manifest = json("model.json");
    match preset {
        Active::M | Active::L => {
            let (letter, format, enc, dec) = if preset == Active::M {
                ("M", "D4RM0007", "enc0_m.spv", "dec0_m.spv")
            } else {
                ("L", "D4RL0002", "enc0_l.spv", "dec0_l.spv")
            };
            manifest["preset"] == letter
                && manifest["format"] == format
                && validated(
                    dir,
                    &manifest["files"],
                    &["offsets.bin", "weights16.bin", "weights8.bin", enc, dec],
                )
        }
        Active::J | Active::K => {
            let weights = if preset == Active::J {
                "2de1e7f19207d363fa4ec54fa5671b4c16f05415890fe09ca2ec4fcd887fe17e"
            } else {
                "c6aa97a451627f6667f626e3ac71d1c2b4ca3fdea2babb6bb64aabb442472387"
            };
            manifest["format"] == "d4r-k"
                && manifest["sha256"]["weights.bin"] == weights
                && manifest["variant"] == (if dir.ends_with("k-ldr") || dir.ends_with("j-ldr") { "ldr" } else { "hdr" })
                && validated(
                    dir,
                    &manifest["sha256"],
                    &["weights.bin", "lut.bin", "input_k.spv", "dec0.spv"],
                )
        }
        _ => {
            let (index, version, required): (_, _, &[&str]) = match preset {
                Active::E | Active::F => (
                    "e.txt",
                    "D4RE0002",
                    &["e.txt", "weights.bin", "enc0.spv", "exposure_e0.spv"],
                ),
                Active::RayA | Active::RayB | Active::RayC => (
                    "rr.txt",
                    "D4RR0003",
                    &["rr.txt", "input.spv", "weights-cnn.bin", "output.spv"],
                ),
                Active::RayF => (
                    "rr.txt",
                    "D4RR0002",
                    &["rr.txt", "enc0.spv", "enc0-aux.bin", "post.spv", "post32.spv"],
                ),
                _ => (
                    "rr.txt",
                    "D4RR0001",
                    &["rr.txt", "enc0_m.spv", "weights-enc0m.bin", "hkpn.spv"],
                ),
            };
            let Ok(text) = fs::read_to_string(dir.join(index)) else {
                return false;
            };
            text.starts_with(&format!("{version}\npreset {}\n", preset as u8 % 100))
                && (!preset.ray()
                    || text
                        .lines()
                        .find_map(|line| line.strip_prefix("arithmetic "))
                        .map_or_else(|| preset.folder().to_owned(), |kind| format!("{}-{kind}", preset.folder()))
                        .as_str()
                        == dir.file_name().unwrap_or_default())
                && validated(dir, &json("files.sha256.json"), required)
        }
    }
}

fn models(dir: &Path, preset: Active, cards: &[Arithmetic]) -> bool {
    preset
        .variants(cards)
        .iter()
        .all(|name| model(&dir.join(name), preset))
}

fn engine(dir: &Path, preset: Active) -> bool {
    binary(&engine_path(dir, preset))
        || (matches!(preset, Active::M | Active::L) && binary(&dir.join(LEGACY)))
}

pub(super) fn installed_models(files: &Files) -> Vec<Active> {
    let dir = files.folder();
    let native = native_ready(files, verified);
    let valid = receipt_matches(dir);
    Active::ALL.into_iter().rev().filter(|&p| {
        native.as_ref().is_some_and(|libs| files.native_hint(p).is_some() && (!p.ray() || libs.reconstruction))
            || (valid && files.supports(p) && engine(dir, p) && models(dir, p, &files.arithmetic))
    }).collect()
}

pub(super) fn native_ready(
    files: &Files,
    verified: impl Fn(&Path, &str) -> bool,
) -> Option<ngx::Libraries> {
    if !files.native || !SR.verified_in(files.folder(), &verified) {
        return None;
    }
    let reconstruction = RR.verified_in(files.folder(), &verified);
    if !reconstruction && files.native_reconstruction().is_some() {
        return None;
    }
    if files.nvml && !nvml_ready(files.folder()) {
        return None;
    }
    let compiled = |library: &SdkLibrary| files.kernels.is_none_or(|card| kernels::ready(files.folder(), card, library.sha256));
    if !compiled(&SR) || files.native_reconstruction().is_some() && !compiled(&RR) {
        return None;
    }
    let reconstruction = reconstruction && compiled(&RR);
    Some(ngx::Libraries { folder: files.folder().to_owned(), reconstruction, nvml: files.nvml })
}

const NVML_STAMP: &str = ".pengvin-nvml";

fn nvml_ready(dir: &Path) -> bool {
    binary(&dir.join(NVML))
        && fs::read_to_string(dir.join(NVML_STAMP)).is_ok_and(|saved| saved == tool::sha256(SHIM.as_bytes()))
}

fn build_nvml(work: &Path, to: &Path, reporter: &Reporter) -> Result<(), Failure> {
    fs::write(work.join("nvml.rs"), SHIM).at("nvml.rs")?;
    run(
        Command::new("rustc")
            .args([
                "--crate-type=cdylib",
                "--edition=2024",
                "-O",
                "-C",
                "link-arg=-Wl,-soname,libnvidia-ml.so.1",
                "nvml.rs",
                "-o",
            ])
            .arg(to)
            .current_dir(work),
        reporter,
    )
}

pub fn dlss_ready(files: &Files) -> bool {
    if files.native && native_ready(files, verified).is_none() {
        return false;
    }
    let dir = files.folder();
    files.requested().all(|p| {
        files.native_hint(p).is_some() || (engine(dir, p) && models(dir, p, &files.arithmetic) && receipt_matches(dir))
    })
}

// A compatible installation can still run offline. Only setup needs to refresh it.
// Each preset can have been built separately, even though all share one engine.
const D4R_STAMP: &str = ".pengvin-d4r";

fn d4r_stamp() -> String {
    let own = [include_str!("dlss.cpp"), include_str!("guides.comp")].concat();
    tool::sha256(format!("{D4R}\n{KIT}\n{own}").as_bytes())
}

fn current_build(dir: &Path) -> bool {
    fs::read_to_string(dir.join(D4R_STAMP)).is_ok_and(|saved| saved == d4r_stamp())
}

fn current_variants(dir: &Path, preset: Active, cards: &[Arithmetic]) -> bool {
    preset.variants(cards).iter().all(|name| current_build(&dir.join(name)))
}

pub(super) fn dlss_current(files: &Files) -> bool {
    let dir = files.folder();
    dlss_ready(files) && (files.native_only() || (current_build(dir)
        && binary(&dir.join(ENGINE))
        && files.requested().all(|p| files.native_hint(p).is_some() || current_variants(dir, p, &files.arithmetic))))
}

pub fn cache(dir: &Path) -> PathBuf {
    let cache = dir.join("cache");
    if cache.is_dir() {
        cache
    } else {
        std::env::var_os("NVXRT_CACHE")
            .map(PathBuf::from)
            .unwrap_or_else(|| pengvin_core::paths::home().join(".cache/nvxrt"))
    }
}

fn translated(cache: &Path) -> bool {
    let Ok(stamp) = fs::read_to_string(cache.join("setup-done.txt")) else {
        return false;
    };
    let Ok(modules) = fs::read_to_string(cache.join(format!("modules-{}.txt", &FG.sha256[..16]))) else {
        return false;
    };
    stamp.lines().any(|line| line.starts_with(FG.sha256))
        && !modules.is_empty()
        && modules.lines().all(|line| {
            let mut fields = line.split_whitespace();
            let Some(hash) = fields.next() else {
                return false;
            };
            let folder = cache.join("kernels").join(hash);
            fields.next();
            let mut names = fields.peekable();
            names.peek().is_some()
                && names.all(|name| {
                    ["spv", "meta"]
                        .iter()
                        .all(|ext| folder.join(format!("{name}.{ext}")).is_file())
                })
        })
}

#[derive(Debug, PartialEq, Eq)]
struct Mma {
    matrix: bool,
    scalar: std::collections::BTreeSet<u32>,
}

impl Mma {
    fn of(gpus: &[Gpu]) -> Self {
        let mut matrix = gpus.is_empty();
        let mut scalar = std::collections::BTreeSet::new();
        for gpu in gpus {
            let id = gpu.device_id().unwrap_or_default();
            if dlssg::needs_scalar_mma(MenuFacts::resolve(gpu.vendor, id, "")) {
                scalar.insert(id);
            } else {
                matrix = true;
            }
        }
        Self { matrix, scalar }
    }

    fn installed(&self, cache: &Path) -> bool {
        let scalar = cache.join("scalar");
        (!self.matrix || translated(cache))
            && (self.scalar.is_empty()
                || (self.scalar.iter().all(|id| scalar.join(id.to_string()).is_file()) && translated(&scalar)))
    }
}

pub fn dlssg_ready(dir: &Path, kernels: FrameGenerationKernels) -> bool {
    dlssg::library_in(dir).is_some_and(|lib| verified(&lib, FG.sha256))
        && binary(&dir.join(NVML))
        && match kernels {
            FrameGenerationKernels::Driver => true,
            FrameGenerationKernels::Compiled(card) => kernels::ready(dir, card, FG.sha256),
            FrameGenerationKernels::Nvxrt => {
                Mma::of(&gpus()).installed(&cache(dir))
                    && system_cxx(&dir.join("nvxrt/libVkLayer_nvxrt.so"))
                    && dir.join("nvxrt/nvxrt_layer.json").is_file()
            }
        }
        && receipt_matches(dir)
}

fn system_cxx(layer: &Path) -> bool {
    binary(layer)
        && fs::read(layer).is_ok_and(|code| memchr::memmem::find(&code, b"libstdc++.so.6\0").is_some())
}

const RECEIPT: &str = ".pengvin-sha256";

fn receipt_matches(dir: &Path) -> bool {
    match fs::read_to_string(dir.join(RECEIPT)) {
        Ok(text) => {
            !text.is_empty()
                && text.lines().all(|line| {
                    line.split_once(' ').is_some_and(|(sha, name)| {
                        Path::new(name).components().all(|c| matches!(c, Component::Normal(_)))
                            && verified(&dir.join(name), sha)
                    })
                })
        }
        Err(e) => e.kind() == std::io::ErrorKind::NotFound,
    }
}

fn record(root: &Path, path: &Path, list: &mut String) -> std::io::Result<()> {
    if path.is_dir() {
        for item in fs::read_dir(path)? {
            record(root, &item?.path(), list)?;
        }
    } else {
        let name = path.strip_prefix(root).unwrap();
        list.push_str(&format!("{} {}\n", tool::sha256_of(path)?, name.display()));
    }
    Ok(())
}

fn publish(stage: &Path, dest: &Path) -> Result<(), Failure> {
    let mut list = String::new();
    record(stage, stage, &mut list).at(stage.display())?;
    fs::write(stage.join(RECEIPT), list).at(stage.display())?;
    if child::stopped() {
        return Err(Failure::Build("Installation cancelled".into()));
    }
    if !dest.exists() {
        return fs::rename(stage, dest).at(dest.display());
    }
    let backup = tempfile::tempdir_in(dest).at(dest.display())?;
    let entries = fs::read_dir(stage)
        .and_then(|it| it.collect::<std::io::Result<Vec<_>>>())
        .at(stage.display())?;
    let mut placed: Vec<(PathBuf, PathBuf)> = Vec::new();
    for src in entries {
        let to = dest.join(src.file_name());
        let old = backup.path().join(src.file_name());
        let replace = || -> std::io::Result<()> {
            if to.symlink_metadata().is_ok() {
                fs::rename(&to, &old)?;
            }
            fs::rename(src.path(), &to)
        };
        if let Err(error) = replace() {
            let backups = backup.keep();
            for (file, saved) in placed.into_iter().rev() {
                let _ = fs::rename(&file, stage.join(file.file_name().unwrap()));
                let _ = fs::rename(saved, file);
            }
            let _ = fs::rename(old, &to);
            return Err(Failure::Build(format!(
                "{}: {error}. Backups: {}",
                to.display(),
                backups.display()
            )));
        }
        placed.push((to, old));
    }
    Ok(())
}

fn run(cmd: &mut Command, reporter: &Reporter) -> Result<(), Failure> {
    tool::shows(cmd, reporter).map_err(Failure::Build)
}

fn unpack(work: &Path, url: &str, sha: &str, name: &str, reporter: &Reporter) -> Result<PathBuf, Failure> {
    let archive = work.join(format!("{name}.tar.gz"));
    fetch(url, sha, &archive, reporter)?;
    let dir = work.join(name);
    fs::create_dir(&dir).at(dir.display())?;
    run(
        Command::new("tar")
            .args(["-xzf"])
            .arg(archive)
            .args(["--strip-components=1", "-C"])
            .arg(&dir),
        reporter,
    )?;
    Ok(dir)
}

fn model_needs(sr: bool) -> Vec<tool::Need> {
    let mut needs = vec![tool::python("numpy", "python-numpy", "python3-numpy", "python3-numpy")];
    if sr {
        needs.push(tool("unzip", "unzip", "unzip", "unzip"));
        let cache = std::env::var_os("D4R_CACHE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::var_os("XDG_CACHE_HOME")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| pengvin_core::paths::home().join(".cache"))
                    .join("d4r")
            });
        if !cache.join("nvidia/_nvngx.dll").is_file()
            && !["7zz", "7za"].into_iter().any(crate::run::plan::on_path)
        {
            needs.push(tool("7z", "7zip", "7zip", "7zip"));
        }
    }
    needs
}

fn build_models(
    work: &Path,
    stage: &Path,
    preset: Active,
    cards: &[Arithmetic],
    reporter: &Reporter,
) -> Result<(), Failure> {
    reporter.installing(en("Downloading the DLSS model builder…"));
    let zip = work.join("kit.zip");
    fetch(
        KIT,
        "82cd057afe0f066de3603f4e613eb19c7440b9457cc3275b1a1e26d34e338d26",
        &zip,
        reporter,
    )?;
    run(
        Command::new("unzip").arg("-q").arg(zip).current_dir(work),
        reporter,
    )?;
    let src = work.join("source");
    let mut probe = Command::new("bash");
    probe
        .arg(src.join("packaging/build_engine_models.sh"))
        .arg("--find-proton");
    let found = tool::output(probe).map_err(Failure::Build)?;
    let proton = if found.is_empty() {
        reporter.installing(en("Downloading GE-Proton for DLSS…"));
        unpack(
            work,
            PROTON,
            "861c2edc8d40d051fb1e7a692deb953be52bd339c46d90f2b7dde50ddad91266",
            "proton",
            reporter,
        )?
    } else {
        PathBuf::from(found)
    };
    reporter.installing(en("Preparing NVIDIA DLSS and NGX…"));
    run(
        Command::new("bash")
            .args([
                "install.sh",
                "--no-engine",
                "--no-fg",
                "--no-fsr-rr",
                "--no-optipatcher",
            ])
            .current_dir(work)
            .env("TMPDIR", work),
        reporter,
    )?;
    let bin = work.join("d4r/tools/models/bin");
    let app = work.join("app");
    let capture = work.join("capture");
    let prefix = work.join("prefix");
    for folder in [&app, &prefix, &capture.join("replay")] {
        fs::create_dir_all(folder).at(folder.display())?;
    }
    let exe = "d3d12_dlss_harness.exe";
    fs::rename(bin.join(exe), app.join(exe)).at(exe)?;
    for dll in ["d3d12.dll", "d3d12core.dll"] {
        fs::rename(work.join(dll), app.join(dll)).at(dll)?;
    }
    reporter.installing(en("Preparing the DLSS model…"));
    let model_tools = src.join("packaging/model_tools.py");
    let stubs = work.join("stubs");
    let stubbed = !matches!(preset, Active::E | Active::F);
    if stubbed {
        run(
            Command::new("python3")
                .arg(&model_tools)
                .arg("stub-ptx")
                .arg(work.join("d4r/nvngx_dlss.dll"))
                .arg(&stubs),
            reporter,
        )?;
    }
    let windows = |path: &Path| format!("Z:{}", path.to_string_lossy().replace('/', "\\"));
    let steam = proton
        .ancestors()
        .nth(2)
        .filter(|root| root.join("steamapps").is_dir())
        .map(Path::to_owned)
        .unwrap_or_else(|| pengvin_core::paths::home().join(".local/share/Steam"));
    run(
        Command::new("python3")
            .arg(&model_tools)
            .args(["run", "--log"])
            .arg(capture.join("run.log"))
            .args(["--timeout", "900", "--"])
            .arg(proton.join("proton"))
            .arg("run")
            .arg(app.join(exe))
            .arg(windows(&work.join("d4r/nvngx.dll")))
            .arg(windows(&capture.join("out.raw")))
            .args(["1", "640", "360", "1280", "720"])
            .current_dir(&app)
            .env("STEAM_COMPAT_CLIENT_INSTALL_PATH", steam)
            .env("STEAM_COMPAT_DATA_PATH", prefix)
            .env("PROTON_FORCE_NVAPI", "1")
            .env("DXVK_NVAPI_GPU_ARCH", "AD100")
            .env("WINEDLLOVERRIDES", "d3d12=n,b;d3d12core=n,b;d4r12core=n,b")
            .env("D4R_ENGINE", "0")
            .env("D4R_SHIM_GPU_INPUT_WAIT", "0")
            .env("D4R_DLSS_PRESET", (preset as u8).to_string())
            .env(
                "D4R_HARNESS_CREATE_FLAGS",
                if matches!(preset, Active::E | Active::F) {
                    "0xa"
                } else {
                    "0x4B"
                },
            )
            .env("D4R_SHIM_LOG", windows(&capture.join("shim.log")))
            .env("D4R_CUDA_TRACE", windows(&capture.join("cuda.log")))
            .env("D4R_CUDA_VERBOSE", "1")
            .env("D4R_CUDA_REPLAY_DUMP_DIR", capture.join("replay"))
            .env("D4R_CUDA_REPLAY_DUMP_LIMIT", "60")
            .envs(stubbed.then_some(("D4R_CUDA_REPLACE_DIR", &stubs))),
        reporter,
    )?;
    run(
        Command::new("python3")
            .arg(&model_tools)
            .arg("capture")
            .arg(&capture)
            .arg(if preset.pwin() { "k" } else { preset.folder() })
            .args(stubbed.then_some("--stubbed")),
        reporter,
    )?;
    let path = std::env::var_os("PATH").unwrap_or_default();
    let path = std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(&path)))
        .map_err(|e| Failure::Build(e.to_string()))?;
    reporter.installing(en("Building DLSS Super Resolution…"));
    let script = |name: &str| {
        let mut cmd = Command::new("python3");
        cmd.arg(src.join("engine").join(name)).env("PATH", &path);
        cmd
    };
    if preset.pwin() {
        run(
            script("extract_k.py")
                .arg(capture.join("replay"))
                .arg(capture.join("model")),
            reporter,
        )?;
        run(
            script("prepare_k.py")
                .arg(&capture)
                .arg(capture.join("case"))
                .arg("--lut-only"),
            reporter,
        )?;
    }
    for name in preset.variants(&[]) {
        let mut compile = match preset {
            Active::E | Active::F => {
                let mut cmd = script("compile_sr_e.py");
                cmd.arg(capture.join("replay"))
                    .arg(work.join("d4r/nvngx_dlss.dll"))
                    .arg(stage.join(&name))
                    .arg("--preset")
                    .arg(name.to_uppercase());
                cmd
            }
            Active::J | Active::K => {
                let mut cmd = script("compile_k.py");
                cmd.arg(capture.join("model"))
                    .arg(capture.join("case/lut.bin"))
                    .arg(stage.join(&name));
                cmd
            }
            _ => {
                let mut cmd = script("compile_m.py");
                cmd.arg(&capture).arg(stage.join(&name));
                if relaxed(preset, cards) {
                    cmd.env("M_RELAXED", "1");
                }
                cmd
            }
        };
        if name.ends_with("-ldr") {
            compile.arg("--ldr");
        }
        run(&mut compile, reporter)?;
        if matches!(preset, Active::E | Active::F) {
            manifest(&src, &stage.join(name), reporter)?;
        }
    }
    Ok(())
}

/// d4r builds preset M's faster shaders (`D4R_ENGINE_M_FAST`) beside those with NVIDIA's roundings, not beside the
/// relaxed ones. They are for FP8 matrices, and as close to NVIDIA's picture as the relaxed ones.
fn relaxed(preset: Active, cards: &[Arithmetic]) -> bool {
    preset != Active::M || !cards.contains(&Arithmetic::Fp8)
}

fn manifest(src: &Path, dir: &Path, reporter: &Reporter) -> Result<(), Failure> {
    run(
        Command::new("python3")
            .arg(src.join("packaging/model_tools.py"))
            .arg("manifest")
            .arg(dir),
        reporter,
    )
}

fn ray_options(preset: Active, card: Arithmetic) -> &'static [(&'static str, &'static str)] {
    match (preset, card) {
        (Active::RayF, Arithmetic::Fp8) => &[("D4R_RR_GFX11", "0"), ("D4R_RR_POST_3_2", "1")],
        (_, Arithmetic::Fp8) => &[("D4R_RR_GFX11", "0")],
        (Active::RayF, Arithmetic::Half) => &[
            ("D4R_RR_GFX11", "1"),
            ("D4R_RR_ULTRA", "1"),
            ("D4R_RR_POST_3_2", "1"),
        ],
        (_, Arithmetic::Half) => &[("D4R_RR_GFX11", "1")],
        (_, Arithmetic::Dot2) => &[
            ("D4R_RR_GFX10", "1"),
            ("D4R_RR_GFX10_INT8", "1"),
            ("D4R_RR_G10_QK16", "enc0 dec0_0 dec0_1"),
            ("D4R_RR_G10_ACC16", "enc3 enc4 enc5 dec4_0 dec4_1 dec3_0 dec3_1"),
            ("D4R_RR_POST_3_2", "1"),
        ],
    }
}

fn build_ray(
    work: &Path,
    stage: &Path,
    preset: Active,
    cards: &[Arithmetic],
    reporter: &Reporter,
) -> Result<(), Failure> {
    let (revision, digest) = if preset.legacy_ray() {
        ("a8ed84e2d1cc1efa7bef63fb9394be6cb06c0d74", "e43fdcead51c388390fd74211dcc4ee8c218e7650d4f7ce3e8ca9d899db7f33a")
    } else {
        ("374959484e79a640feaba44c93ac8cfb0a03f5b5", "4bc7ea5fcb2f32cf86bc2cb072e8d2860914a0be511cbdcb2fc206c1d9d83b80")
    };
    let cached = pengvin_core::paths::home().join(".cache/d4r/nvidia/nvngx_dlssd.dll");
    let dll = work.join("nvngx_dlssd.dll");
    if verified(&cached, digest) {
        fs::copy(&cached, &dll).at(cached.display())?;
    } else {
        let url = format!("https://raw.githubusercontent.com/NVIDIA/DLSS/{revision}/lib/Windows_x86_64/rel/nvngx_dlssd.dll");
        fetch(&url, digest, &dll, reporter)?;
    }
    let src = work.join("source");
    if preset.legacy_ray() {
        let out = stage.join(preset.folder());
        run(Command::new("python3").arg(src.join("engine/compile_rr_cnn.py"))
            .arg(&dll).arg(preset.folder().trim_start_matches("rr-").to_ascii_uppercase()).arg(&out), reporter)?;
        return manifest(&src, &out, reporter);
    }
    let ptx = work.join("ptx");
    if preset == Active::RayF {
        run(
            Command::new("python3")
                .arg(src.join("kernels/tools/extract_dlss_ptx.py"))
                .arg(&dll)
                .arg(&ptx),
            reporter,
        )?;
    }
    reporter.installing(en("Building DLSS Ray Reconstruction…"));
    for &card in cards.iter().filter(|&&card| preset.runs_on(card)) {
        let name = preset.variant(card);
        let out = work.join(&name);
        let mut cmd = if preset == Active::RayF {
            let mut cmd = Command::new("python3");
            cmd.arg(src.join("engine/compile_rr2.py"))
                .arg("--dll")
                .arg(&dll)
                .arg(&out)
                .arg("--ptx-dir")
                .arg(&ptx);
            cmd
        } else {
            let mut cmd = Command::new("bash");
            cmd.arg(src.join("engine/rr/build_native_model.sh"))
                .arg("--dll")
                .arg(&dll)
                .arg(if preset == Active::RayD { "D" } else { "E" })
                .arg(&out);
            cmd
        };
        run(cmd.envs(ray_options(preset, card).iter().copied()), reporter)?;
        let dest = stage.join(name);
        fs::create_dir(&dest).at(dest.display())?;
        for item in fs::read_dir(&out).at(out.display())? {
            let file = item.at(out.display())?.path();
            if file.is_file()
                && matches!(
                    file.extension().and_then(|e| e.to_str()),
                    Some("spv" | "args" | "txt" | "bin")
                )
            {
                fs::rename(&file, dest.join(file.file_name().unwrap())).at(file.display())?;
            }
        }
        manifest(&src, &dest, reporter)?;
    }
    Ok(())
}

fn build_engine(src: &Path, stage: &Path, reporter: &Reporter) -> Result<(), Failure> {
    let header = src.join("engine/runtime.h");
    let mut code = fs::read_to_string(&header).at(header.display())?;
    for ty in ["FrameImages", "RFrameImages"] {
        let key = format!("struct {ty} {{");
        code = code.replace(&key, &format!("{key}\n    bool operator==(const {ty}&) const = default;"));
    }
    fs::write(&header, code).at(header.display())?;
    for file in ["runtime_e.inc", "runtime_rr.inc", "runtime_rr2.inc", "runtime_rr_cnn.inc"] {
        let path = src.join("engine").join(file);
        let mut code = fs::read_to_string(&path).at(path.display())?;
        if file == "runtime_e.inc" {
            let read = "f >> kspread;";
            if !code.contains(read) {
                return Err(Failure::Build(format!("Unexpected model reader in {file}")));
            }
            code = code.replace(read, r#"{
                std::string text;
                f >> text;
                const auto end = text.data() + text.size();
                const auto result = std::from_chars(text.data(), end, kspread);
                if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(kspread))
                    throw std::runtime_error("invalid kspread in e.txt");
            }"#);
        }
        let comparison = "!std::memcmp(&b.images, &images, sizeof(images))";
        if !code.contains(comparison) {
            return Err(Failure::Build(format!("Unexpected descriptor cache in {file}")));
        }
        fs::write(&path, code.replace(comparison, "b.images == images")).at(path.display())?;
    }
    run(Command::new("python3").current_dir(src).args(["scripts/build_vkhip_donor.py", "build/vkhip"]), reporter)?;
    for (name, bytes) in [
        ("dlss.cpp", include_str!("dlss.cpp")),
        ("guides.h", include_str!("guides.h")),
        ("guides.comp", include_str!("guides.comp")),
        ("engine/capi.h", include_str!("capi.h")),
        ("engine/capi.cpp", include_str!("capi.cpp")),
    ] {
        fs::write(src.join(name), bytes).at(name)?;
    }
    run(
        Command::new("glslangValidator").current_dir(src).args([
            "-V",
            "--target-env",
            "vulkan1.3",
            "--vn",
            "unpack_spv",
            "guides.comp",
            "-o",
            "unpack.h",
        ]),
        reporter,
    )?;
    run(
        Command::new("g++")
            .current_dir(src)
            .args([
                "-std=c++20",
                "-O3",
                "-Iengine",
                "-Ibuild/vkhip",
                "-include",
                "charconv",
                "-fPIC",
                "-shared",
                "dlss.cpp",
                "engine/vkhip/vkhip.cpp",
                "engine/runtime.cpp",
                "engine/k_frame.cpp",
                "engine/game.cpp",
                "engine/game_m.cpp",
                "engine/game_rr.cpp",
                "engine/game_e.cpp",
                "engine/capi.cpp",
                "-Wl,-z,defs",
                "-lvulkan",
                "-o",
            ])
            .arg(stage.join(ENGINE)),
        reporter,
    )
}

pub fn dlss(files: &Files, reporter: &Reporter) -> Result<(), Failure> {
    if dlss_current(files) {
        reporter.note("DLSS is up to date.");
        return Ok(());
    }
    let dir = files.folder();
    if files.native && native_ready(files, verified).is_none() {
        reporter.installing(en("Downloading DLSS…"));
        fs::create_dir_all(dir).at(dir.display())?;
        let temp = tempfile::tempdir_in(dir).at(dir.display())?;
        for file in native_downloads(files) {
            if verified(&dir.join(&file.name), file.sha256) {
                continue;
            }
            let path = temp.path().join(&file.name);
            fetch(&file.url, file.sha256, &path, reporter)?;
            fs::rename(&path, dir.join(&file.name)).at(path.display())?;
        }
        if files.nvml && !nvml_ready(dir) {
            tool::require("DLSS", &[RUSTC])?;
            let work = temp.path().canonicalize().at(dir.display())?;
            let built = work.join(NVML);
            build_nvml(&work, &built, reporter)?;
            fs::rename(&built, dir.join(NVML)).at(built.display())?;
            fs::write(dir.join(NVML_STAMP), tool::sha256(SHIM.as_bytes())).at(dir.display())?;
        }
        if let Some(card) = files.kernels {
            let work = temp.path().canonicalize().at(dir.display())?;
            let wanted = files.native_reconstruction().map(|_| &RR);
            let libraries: Vec<_> = std::iter::once(&SR).chain(wanted).map(|library| (dir.join(library.name), library.sha256)).collect();
            let libraries: Vec<_> = libraries.iter().map(|(path, sha256)| kernels::Library { path, sha256: *sha256 }).collect();
            kernels::build(dir, &work, card, &libraries, reporter)?;
        }
        if dlss_current(files) {
            return Ok(());
        }
    }
    let needed: Vec<_> = files.requested().filter(|&p| {
        files.native_hint(p).is_none()
            && (!current_variants(dir, p, &files.arithmetic) || !models(dir, p, &files.arithmetic))
    }).collect();
    let mut needs = BUILD.to_vec();
    if !needed.is_empty() {
        needs.extend(model_needs(needed.iter().any(|p| !p.ray())));
    }
    tool::require("DLSS", &needs)?;
    let temp = tempfile::tempdir_in(dir.parent().unwrap()).at(dir.display())?;
    let work = temp.path().canonicalize().at(dir.display())?;
    let stage = work.join("install");
    fs::create_dir(&stage).at(stage.display())?;
    reporter.installing(en("Building the DLSS Vulkan engine…"));
    let src = unpack(
        &work,
        D4R,
        "bb1cdc44f1a0715ac0886c98668dd0a41dcdfb4f70d2d8ee43fdcdbe47c31566",
        "source",
        reporter,
    )?;
    build_engine(&src, &stage, reporter)?;
    if !binary(&stage.join(ENGINE)) {
        return Err(Failure::Build("DLSS engine verification failed".into()));
    }
    let stamp = d4r_stamp();
    fs::write(stage.join(D4R_STAMP), &stamp).at(stage.display())?;
    for preset in needed {
        if preset.ray() {
            build_ray(&work, &stage, preset, &files.arithmetic, reporter)?;
        } else {
            build_models(&work, &stage, preset, &files.arithmetic, reporter)?;
        }
        if !models(&stage, preset, &files.arithmetic) {
            return Err(Failure::Build(format!(
                "{} verification failed",
                preset.name()
            )));
        }
        for name in preset.variants(&files.arithmetic) {
            let path = stage.join(name).join(D4R_STAMP);
            fs::write(&path, &stamp).at(path.display())?;
        }
    }
    publish(&stage, dir)
}

fn sdk_license() -> Download {
    Download {
        name: "LICENSE.txt".to_owned(),
        url: format!("{SDK}/LICENSE.txt"),
        sha256: "d4216e39ebef5f9b50a6712ebb37beeb5379862a67733a9999c651f21592aaf0",
    }
}

impl SdkLibrary {
    fn verified_in(&self, dir: &Path, verify: &impl Fn(&Path, &str) -> bool) -> bool {
        verify(&dir.join(self.name), self.sha256)
    }

    fn download(&self) -> Download {
        Download {
            name: self.name.to_owned(),
            url: format!("{SDK}/lib/Linux_x86_64/rel/{}.310.9.16", self.name),
            sha256: self.sha256,
        }
    }
}

pub fn native_downloads(files: &Files) -> Vec<Download> {
    let mut downloads = vec![sdk_license(), SR.download()];
    if files.native_reconstruction().is_some() {
        downloads.push(RR.download());
    }
    if files.kernels.is_some() {
        downloads.push(kernels::download());
    }
    downloads
}

fn nvxrt() -> Download {
    Download {
        name: "dlssg-amd.tar.gz".to_owned(),
        url: NVXRT.to_owned(),
        sha256: "1cc1e92513c3a6bd0c64def7f62fdf1db530f322a6b8306fc1305df216c480ee",
    }
}

pub fn dlssg_downloads(kernels: FrameGenerationKernels) -> Vec<Download> {
    let mut downloads = vec![sdk_license(), FG.download()];
    match kernels {
        FrameGenerationKernels::Driver => {}
        FrameGenerationKernels::Compiled(_) => downloads.push(kernels::download()),
        FrameGenerationKernels::Nvxrt => downloads.push(nvxrt()),
    }
    downloads
}

pub fn dlssg(dir: &Path, kernels: FrameGenerationKernels, reporter: &Reporter) -> Result<(), Failure> {
    if dlssg_ready(dir, kernels) {
        reporter.note("DLSS Frame Generation is up to date.");
        return Ok(());
    }
    let mut needs = vec![RUSTC];
    if kernels == FrameGenerationKernels::Nvxrt {
        needs.extend_from_slice(BUILD);
        needs.extend([tool("make", "make", "make", "make"), tool("spirv-val", "spirv-tools", "spirv-tools", "spirv-tools")]);
        if !Mma::of(&gpus()).scalar.is_empty() {
            needs.push(tool("patch", "patch", "patch", "patch"));
        }
    } else {
        needs.push(tool("curl", "curl", "curl", "curl"));
    }
    tool::require("DLSS Frame Generation", &needs)?;
    fs::create_dir_all(dir.parent().unwrap()).at(dir.display())?;
    let temp = tempfile::tempdir_in(dir.parent().unwrap()).at(dir.display())?;
    let work = temp.path().canonicalize().at(dir.display())?;
    let stage = work.join("install");
    fs::create_dir(&stage).at(stage.display())?;
    reporter.installing(en("Downloading DLSS-G…"));
    for (file, name) in [(sdk_license(), "LICENSE.txt"), (FG.download(), FG.name)] {
        fetch(&file.url, file.sha256, &stage.join(name), reporter)?;
    }
    build_nvml(&work, &stage.join(NVML), reporter)?;
    match kernels {
        FrameGenerationKernels::Driver => {}
        FrameGenerationKernels::Compiled(card) => {
            let library = kernels::Library { path: &stage.join(FG.name), sha256: FG.sha256 };
            kernels::build(&stage, &work, card, &[library], reporter)?;
        }
        FrameGenerationKernels::Nvxrt => build_nvxrt(dir, &work, &stage, reporter)?,
    }
    if !dlssg_ready(&stage, kernels) {
        return Err(Failure::Build("DLSS Frame Generation verification failed".into()));
    }
    publish(&stage, dir)
}

fn build_nvxrt(dir: &Path, work: &Path, stage: &Path, reporter: &Reporter) -> Result<(), Failure> {
    let mma = Mma::of(&gpus());
    let layer = stage.join("nvxrt");
    fs::create_dir(&layer).at(layer.display())?;
    let source = nvxrt();
    let src = unpack(work, &source.url, source.sha256, "source", reporter)?;
    if !mma.scalar.is_empty() {
        let patch = work.join("scalar-mma.patch");
        fs::write(&patch, SCALAR_MMA).at(patch.display())?;
        run(
            Command::new("patch")
                .args(["--batch", "--fuzz=0", "-p1", "-s", "-d"])
                .arg(&src)
                .arg("-i")
                .arg(&patch),
            reporter,
        )?;
    }
    reporter.installing(en("Building the DLSS-G Vulkan layer…"));
    run(
        Command::new("make")
            .args(["-j2", "LDFLAGS=-shared -Wl,-z,defs -pthread"])
            .current_dir(src.join("nvxrt")),
        reporter,
    )?;
    for name in ["libVkLayer_nvxrt.so", "nvxrt_layer.json"] {
        fs::rename(src.join("nvxrt/build").join(name), layer.join(name)).at(name)?;
    }
    let cache = stage.join("cache");
    let built = dir.join("cache");
    let kept = built.is_dir() && receipt_matches(dir) && mma.installed(&built);
    if kept {
        run(Command::new("cp").args(["-a", "--reflink=auto"]).args([&built, &cache]), reporter)?;
    } else {
        reporter.installing(en("Compiling DLSS-G kernels…"));
    }
    let translate = |target: &Path| {
        let mut cmd = Command::new("bash");
        cmd.arg(src.join("tools/dlssg-setup"))
            .arg(stage.join(FG.name))
            .arg(target)
            .env_remove("PTXC_SCALAR_MMA")
            .env_remove("NVXRT_T1_DIR");
        cmd
    };
    if !kept && mma.matrix {
        run(&mut translate(&cache), reporter)?;
    }
    if !kept && !mma.scalar.is_empty() {
        let scalar = cache.join("scalar");
        run(
            translate(&scalar).env("PTXC_SCALAR_MMA", "1").env("NVXRT_T1_DIR", work.join("no-t1")),
            reporter,
        )?;
        for device in mma.scalar {
            let marker = scalar.join(device.to_string());
            fs::write(&marker, []).at(marker.display())?;
        }
    }
    Ok(())
}
