use std::ffi::CString;
use pengvin_core::config::en;
use std::fs;
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::process::Command;

use pengvin_gpu::vk::dlssnr;
use pengvin_win32::version;

use super::sdk::{self, Download};
use super::tool;
use crate::run::Reporter;
use crate::run::failure::{At, Failure, Refusal};

const COMMIT: &str = "94190508acf079c8aa330c7bd2d778fdc0ca24b9";
const SOURCE_SHA: &str = "14af6ba92cb4ff3e87918278bbb9d72dfc14c7d286d1bc3fa20a36879781dec3";
const RELEASE_SHA: &str = "d68af89d679b77299e7554256717c7a66b256a7e439983c9b2631f5022764b13";
const BRIDGE: &str = include_str!("../../../../crates/pengvin-vk/src/vk/dlssnr/bridge.cpp");
const PROJECT: &str = "https://gitlab.com/api/v4/projects/88319462";
const MODEL: &str = "https://github.com/RankFTW/rhi-repo/releases/download/dlssnr-310.9.16-nvidia/nvngx_dlssnr_310.9.16-nvidia.zip";
const MODEL_SHA: &str = "5277355f0578d36f2a25413d8c7ff4c6f9966cea5bad714305f23b20173e09f6";

pub const VERSIONS: &str = en("310.9.16 or 310.8.0");
const ORIGINALS: [(&str, &str); 2] = [
    (
        "310.9.16",
        "2bc19bc09a7b89dd44f73e2ac0108fcc586e2154bdd0830f242f4f040e28789f",
    ),
    (
        "310.8.0",
        "e16bcf15e16e13f527491cdf7845b2fe6521a738d8f7c9c721866a8496e1fc8e",
    ),
];
const DLL_BYTES: u64 = 1 << 30;
const UNZIP: &str = r#"
import sys, zipfile
from pathlib import PurePath
path, most, many, none, unreadable = sys.argv[1], int(sys.argv[2]), *sys.argv[3:]
if not zipfile.is_zipfile(path):
    sys.exit()
try:
    with zipfile.ZipFile(path) as archive:
        found = [entry for entry in archive.infolist() if PurePath(entry.filename).name.lower() == "nvngx_dlssnr.dll"]
        if len(found) != 1:
            sys.exit(many if found else none)
        with archive.open(found[0]) as dll:
            sys.stdout.buffer.write(dll.read(most))
except Exception:
    sys.exit(unreadable)
"#;

const PYTHON: tool::Need = tool::tool("python3", "python", "python3", "python3");
const NEEDS: &[tool::Need] = &[
    tool::tool("tar", "tar", "tar", "tar"),
    PYTHON,
    tool::tool("c++", "gcc", "gcc-c++", "g++"),
    tool::header(
        "vulkan/vulkan.h",
        "vulkan-headers",
        "vulkan-headers",
        "libvulkan-dev",
    ),
    tool::module(
        "vulkan",
        "vulkan-icd-loader",
        "vulkan-loader-devel",
        "libvulkan-dev",
    ),
];

fn build_stamp(model_hash: &str, bridge: &str) -> String {
    tool::sha256(format!("{model_hash}\n{SOURCE_SHA}\n{RELEASE_SHA}\n{bridge}").as_bytes())
}

fn current(dir: &Path, model_hash: Option<&str>) -> bool {
    let Ok(stamp) = fs::read_to_string(dir.join(dlssnr::BUILD_STAMP)) else {
        return false;
    };
    let built_from = |hash: &str| stamp == build_stamp(hash, BRIDGE);
    dlssnr::installed(dir)
        && match model_hash {
            Some(hash) => built_from(hash),
            None => ORIGINALS.iter().any(|(_, original)| built_from(original)),
        }
}

pub fn downloads() -> [Download; 3] {
    let version = dlssnr::RELEASE;
    let release = format!("DLSSNR-AMD-Vulkan-Linux-{version}-x86_64.tar.gz");
    [
        Download {
            name: MODEL.rsplit('/').next().unwrap_or(MODEL).to_owned(),
            url: MODEL.to_owned(),
            sha256: MODEL_SHA,
        },
        Download {
            name: format!("DLSSNR-AMD-{COMMIT}.tar.gz"),
            url: format!("{PROJECT}/repository/archive.tar.gz?sha={COMMIT}"),
            sha256: SOURCE_SHA,
        },
        Download {
            url: format!("{PROJECT}/packages/generic/dlssnr-amd/{version}/{release}"),
            name: release,
            sha256: RELEASE_SHA,
        },
    ]
}

fn original(hash: &str) -> bool {
    ORIGINALS.iter().any(|(_, known)| *known == hash)
}

fn unzipped(zip: &Path) -> Result<Vec<u8>, Failure> {
    tool::require("read the ZIP", &[PYTHON])?;
    let read = Command::new("python3")
        .args(["-c", UNZIP])
        .arg(zip)
        .arg(DLL_BYTES.to_string())
        .args([
            en("This ZIP has more than one nvngx_dlssnr.dll."),
            en("This ZIP has no nvngx_dlssnr.dll."),
            en("This ZIP can't be read."),
        ])
        .output()
        .at("python3")?;
    if read.status.success() {
        Ok(read.stdout)
    } else {
        let why = String::from_utf8_lossy(&read.stderr);
        Err(Failure::Requirement(why.trim().to_owned()))
    }
}

fn refusal(dll: &[u8]) -> Refusal {
    let name: Vec<u8> = "DLSSNR".encode_utf16().flat_map(u16::to_le_bytes).collect();
    let named = version::resource(dll)
        .is_ok_and(|info| info.windows(name.len()).any(|bytes| bytes == name));
    let Some(version) = version::file_version(dll).filter(|_| named) else {
        return Refusal::new(
            en("This file isn't nvngx_dlssnr.dll. Choose version {versions}, or its ZIP."),
            vec![("versions", VERSIONS.to_owned())],
        );
    };
    let version = version.strip_suffix(".0").unwrap_or(&version);
    if ORIGINALS.iter().any(|(known, _)| *known == version) {
        Refusal::new(
            en("This nvngx_dlssnr.dll {version} is modified or damaged. Choose NVIDIA's original file."),
            vec![("version", version.to_owned())],
        )
    } else {
        Refusal::new(
            en("This nvngx_dlssnr.dll is version {version}. Choose version {versions}."),
            vec![("version", version.to_owned()), ("versions", VERSIONS.to_owned())],
        )
    }
}

fn check(model: &Path) -> Result<String, Failure> {
    if !model.is_file() {
        return Err(Failure::Config(format!(
            "DLSSNR-AMD model input is not a file: {}",
            model.display()
        )));
    }
    let hash = tool::sha256_of(model).at(model.display())?;
    if original(&hash) {
        return Ok(hash);
    }
    let mut dll = Vec::new();
    let mut file = fs::File::open(model).at(model.display())?;
    file.by_ref()
        .take(2)
        .read_to_end(&mut dll)
        .at(model.display())?;
    if dll == b"MZ" {
        file.take(DLL_BYTES)
            .read_to_end(&mut dll)
            .at(model.display())?;
    } else {
        dll = unzipped(model)?;
        let inside = tool::sha256(&dll);
        if original(&inside) {
            return Ok(inside);
        }
    }
    Err(Failure::Refused(Box::new(refusal(&dll))))
}

pub fn plan(dir: &Path, model: Option<&Path>) -> Result<String, Failure> {
    let hash = model.map(check).transpose()?;
    if current(dir, hash.as_deref()) {
        return Ok(format!("current in {}", dir.display()));
    }
    let source = model.map_or_else(|| MODEL.to_owned(), |file| file.display().to_string());
    Ok(format!(
        "would build the Vulkan adapter in {} using {source}",
        dir.display()
    ))
}

pub fn install(dir: &Path, model: Option<&Path>, reporter: &Reporter) -> Result<(), Failure> {
    let chosen = match model {
        Some(file) => {
            let file = file.canonicalize().at(file.display())?;
            reporter.installing(en("Checking nvngx_dlssnr.dll…"));
            let hash = check(&file)?;
            Some((file, hash))
        }
        None => None,
    };
    if current(dir, chosen.as_ref().map(|(_, hash)| hash.as_str())) {
        reporter.note(&format!("DLSSNR-AMD: current in {}", dir.display()));
        return Ok(());
    }
    tool::require("build DLSSNR-AMD", NEEDS)?;
    let parent = dir.parent().expect("DLSSNR-AMD lives under deps");
    let work = tempfile::tempdir_in(parent).at(parent.display())?;
    let source = work.path().join("source.tar.gz");
    let release = work.path().join("release.tar.gz");
    let ready = work.path().join("install");
    fs::create_dir(&ready).at(ready.display())?;
    let [published, code, package] = downloads();
    let (model, hash) = match chosen {
        Some(chosen) => chosen,
        None => {
            let zip = work.path().join(&published.name);
            reporter.installing(en("Downloading nvngx_dlssnr.dll…"));
            sdk::fetch(&published.url, published.sha256, &zip, reporter)?;
            let hash = check(&zip)?;
            (zip, hash)
        }
    };
    reporter.installing(en("Downloading DLSSNR-AMD…"));
    sdk::fetch(&code.url, code.sha256, &source, reporter)?;
    sdk::fetch(&package.url, package.sha256, &release, reporter)?;
    let root = format!("DLSSNR-AMD-{COMMIT}-{COMMIT}");
    let core = format!("{root}/linux/src/core");
    let license = format!("{root}/LICENSE");
    let target = format!("{root}/linux/build/arch/rdna4.sh");
    tool::shows(
        Command::new("tar")
            .arg("-xf")
            .arg(source)
            .args(["--strip-components=1", "-C"])
            .arg(work.path())
            .args([core, license, target]),
        reporter,
    )
    .map_err(Failure::Build)?;
    tool::shows(
        Command::new("tar")
            .arg("-xf")
            .arg(release)
            .arg("-C")
            .arg(&ready)
            .args(["./dlssnr-amd/shaders", "./model-tools"]),
        reporter,
    )
    .map_err(Failure::Build)?;

    reporter.installing(en("Extracting the DLSSNR-AMD model…"));
    tool::shows(
        Command::new("bash")
            .arg(ready.join("model-tools/extract_model.sh"))
            .arg(model)
            .arg(ready.join("dlssnr-amd")),
        reporter,
    )
    .map_err(Failure::Build)?;
    fs::remove_dir_all(ready.join("model-tools")).at(ready.display())?;
    fs::rename(work.path().join("LICENSE"), ready.join("LICENSE")).at(ready.display())?;
    let bridge = work.path().join("bridge.cpp");
    fs::write(&bridge, BRIDGE).at(bridge.display())?;
    reporter.installing(en("Building the DLSSNR-AMD Vulkan adapter…"));
    tool::shows(
        Command::new("bash")
            .current_dir(work.path())
            .args([
                "-c",
                "set -eu; source linux/build/arch/rdna4.sh; exec c++ \"${NR_PRODUCT_DEFINES[@]}\" \"$@\"",
                "build-dlssnr",
                "-std=c++17",
                "-O2",
                "-DNDEBUG",
                "-DNR_NO_MAIN=1",
                "-Ilinux/src/core",
                "-fPIC",
                "-fvisibility=hidden",
                "-shared",
                "-Wl,-z,defs",
            ])
            .arg(bridge)
            .args([
                "linux/src/core/nr_runtime.cpp",
                "linux/src/core/nr_native_plan.cpp",
                "-o",
            ])
            .arg(ready.join(dlssnr::LIBRARY))
            .args(["-lvulkan", "-pthread"]),
        reporter,
    )
    .map_err(Failure::Build)?;
    fs::write(ready.join(dlssnr::BUILD_STAMP), build_stamp(&hash, BRIDGE)).at(ready.display())?;
    if !dlssnr::installed(&ready) || crate::run::child::stopped() {
        return Err(Failure::Build(
            "DLSSNR-AMD installation did not complete".into(),
        ));
    }
    if dir.try_exists().at(dir.display())? {
        let from = CString::new(ready.as_os_str().as_bytes())
            .map_err(|why| Failure::Config(why.to_string()))?;
        let to = CString::new(dir.as_os_str().as_bytes())
            .map_err(|why| Failure::Config(why.to_string()))?;
        // SAFETY: both paths are terminated and on the same filesystem under the setup lock.
        if unsafe {
            libc::renameat2(
                libc::AT_FDCWD,
                from.as_ptr(),
                libc::AT_FDCWD,
                to.as_ptr(),
                libc::RENAME_EXCHANGE,
            )
        } != 0
        {
            return Err(std::io::Error::last_os_error()).at(dir.display());
        }
    } else {
        fs::rename(&ready, dir).at(dir.display())?;
    }
    reporter.note(&format!("DLSSNR-AMD: installed in {}", dir.display()));
    Ok(())
}
