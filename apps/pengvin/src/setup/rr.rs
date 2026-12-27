use super::sdk::{self, Download, FSR};
use pengvin_core::config::en;
use super::tool::{self, tool};
use crate::run::Reporter;
use crate::run::failure::{At, Failure};
use pengvin_gpu::external::rr::{DLL, LIB, SHA};
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};

const BUILD: &[tool::Need] = &[
    tool("curl", "curl", "curl", "curl"),
    tool("patch", "patch", "patch", "patch"),
    tool("tar", "tar", "tar", "tar"),
    tool("cmake", "cmake", "cmake", "cmake"),
    tool("ninja", "ninja", "ninja-build", "ninja-build"),
    tool("c++", "gcc", "gcc-c++", "g++"),
    tool("glslangValidator", "glslang", "glslang", "glslang-tools"),
    tool::library(
        "vulkan",
        "vulkan-icd-loader",
        "vulkan-loader-devel",
        "libvulkan-dev",
    ),
    tool::header(
        "vulkan/vulkan.h",
        "vulkan-headers",
        "vulkan-headers",
        "libvulkan-dev",
    ),
];

const SOURCES: &[(&str, &str)] = &[
    ("rdna4.patch", include_str!("rr/rdna4.patch")),
    ("CMakeLists.txt", include_str!("rr/CMakeLists.txt")),
    ("denoiser.cpp", include_str!("rr/denoiser.cpp")),
    ("reflectance.glsl", include_str!("rr/reflectance.glsl")),
    ("coat.glsl", include_str!("rr/coat.glsl")),
    ("glare.glsl", include_str!("rr/glare.glsl")),
    ("traced.glsl", include_str!("rr/traced.glsl")),
    ("mark.glsl", include_str!("rr/mark.glsl")),
    ("dull.comp", include_str!("rr/dull.comp")),
    ("wavy.comp", include_str!("rr/wavy.comp")),
    ("pick.comp", include_str!("rr/pick.comp")),
    ("pick.glsl", include_str!("rr/pick.glsl")),
    ("partpick.comp", include_str!("rr/partpick.comp")),
    ("ratio.glsl", include_str!("rr/ratio.glsl")),
    ("part.comp", include_str!("rr/part.comp")),
    ("stretch.comp", include_str!("rr/stretch.comp")),
    ("whole.comp", include_str!("rr/whole.comp")),
    ("dx12.hpp", include_str!("rr/dx12.hpp")),
    ("commands.hpp", include_str!("rr/commands.hpp")),
    ("pipeline.hpp", include_str!("rr/pipeline.hpp")),
    ("gate.hpp", include_str!("rr/gate.hpp")),
    ("nearest.hpp", include_str!("rr/nearest.hpp")),
    ("network.hpp", include_str!("rr/network.hpp")),
    ("network.glsl", include_str!("rr/network.glsl")),
    ("block.comp", include_str!("rr/block.comp")),
    ("shrink.comp", include_str!("rr/shrink.comp")),
    ("grow.comp", include_str!("rr/grow.comp")),
    ("matrix.comp", include_str!("rr/matrix.comp")),
    ("resources.hpp", include_str!("rr/resources.hpp")),
    ("halved.glsl", include_str!("rr/halved.glsl")),
    ("halved.comp", include_str!("rr/halved.comp")),
    ("panes.comp", include_str!("rr/panes.comp")),
    ("pane.glsl", include_str!("rr/pane.glsl")),
    ("enlarge.glsl", include_str!("rr/enlarge.glsl")),
    ("unveil.comp", include_str!("rr/unveil.comp")),
    ("enlarge.comp", include_str!("rr/enlarge.comp")),
    ("rays.comp", include_str!("rr/rays.comp")),
    ("water.comp", include_str!("rr/water.comp")),
    ("glass.comp", include_str!("rr/glass.comp")),
    ("mark.comp", include_str!("rr/mark.comp")),
    ("spread.comp", include_str!("rr/spread.comp")),
    ("list.comp", include_str!("rr/list.comp")),
    ("reflection.comp", include_str!("rr/reflection.comp")),
    ("frost.comp", include_str!("rr/frost.comp")),
    ("haze.comp", include_str!("rr/haze.comp")),
    ("glazing.comp", include_str!("rr/glazing.comp")),
    ("glazing.glsl", include_str!("rr/glazing.glsl")),
    ("window.comp", include_str!("rr/window.comp")),
    ("pattern.glsl", include_str!("rr/pattern.glsl")),
    ("bare.comp", include_str!("rr/bare.comp")),
    ("paint.comp", include_str!("rr/paint.comp")),
    ("steps.hpp", include_str!("rr/steps.hpp")),
    ("squares.glsl", include_str!("rr/squares.glsl")),
    ("step.glsl", include_str!("rr/step.glsl")),
    ("blur.glsl", include_str!("rr/blur.glsl")),
    ("tiles.comp", include_str!("rr/tiles.comp")),
    ("encode.comp", include_str!("rr/encode.comp")),
    ("blend.comp", include_str!("rr/blend.comp")),
    ("soften.comp", include_str!("rr/soften.comp")),
    ("blur.comp", include_str!("rr/blur.comp")),
    ("last.comp", include_str!("rr/last.comp")),
    ("diffuse.comp", include_str!("rr/diffuse.comp")),
    ("relight.comp", include_str!("rr/relight.comp")),
    ("light.glsl", include_str!("rr/light.glsl")),
    ("packable.glsl", include_str!("rr/packable.glsl")),
    ("geometry.glsl", include_str!("rr/geometry.glsl")),
    ("travel.glsl", include_str!("rr/travel.glsl")),
    ("surface.glsl", include_str!("rr/surface.glsl")),
    ("mask.glsl", include_str!("rr/mask.glsl")),
    ("layer.glsl", include_str!("rr/layer.glsl")),
    ("shadow.comp", include_str!("rr/shadow.comp")),
    ("visibility.comp", include_str!("rr/visibility.comp")),
];

const ARCHIVES: &[(&str, &str, &str, &str)] = &[
    (
        "HansKristian-Work/dxil-spirv",
        "53aac41815f8203dff4e081969438ed5063dbff3",
        "c44afc2acdefcfa9cef106eb93bdecc62c768f86467d132d57ff3066d0d5494e",
        "dxil-spirv",
    ),
    (
        "KhronosGroup/SPIRV-Headers",
        "c63848ecf2200425511319fd8bf2c17b751e501e",
        "e62af3ae847d3dd4b4cf87ee70a3180bd527594c9f18c20f7434224a2ab20139",
        "dxil-spirv/third_party/spirv-headers",
    ),
    (
        "doitsujin/dxbc-spirv",
        "d82d9eaa6cab5c7277a6839f328e1b4d2f146894",
        "3ff8a9c75845a9b9f3dd0f4fdb82fdbe9d8ee24a31cc6f13473ee62945966022",
        "dxil-spirv/subprojects/dxbc-spirv",
    ),
];

const COMPILER: (&str, &str, &str, &str) = (
    "KhronosGroup/glslang",
    "8a85691a0740d390761a1008b4696f57facd02c4",
    "1d1497cfb763cdc80782a86ec269b053f3cae0e7cbef2278bf0eb1855ab0bfcb",
    "glslang",
);

const HEADERS: &[(&str, &str)] = &[
    (
        "api/include/ffx_api.h",
        "4d9dcf243ef5efbf03340a02f16b51a22053243a22e8a9a0b3ce91c26982b4bf",
    ),
    (
        "api/include/ffx_api_types.h",
        "53f07c113a9ba493f297656e4481b6539aed0afc9f3cc8da682aa477d270c46c",
    ),
    (
        "denoisers/include/ffx_denoiser.h",
        "64deddd5482a302903b06d1a319b83e66d1792f493447204a2356de2d48f3ca5",
    ),
];

const STAMP: &str = "ray-regeneration.source";

fn header(&(path, digest): &(&str, &'static str)) -> Download {
    Download {
        name: path.rsplit('/').next().unwrap_or(path).to_owned(),
        url: format!("{FSR}/{path}"),
        sha256: digest,
    }
}

fn library() -> Download {
    Download {
        name: DLL.to_owned(),
        url: format!("{FSR}/signedbin/{DLL}"),
        sha256: SHA,
    }
}

fn license() -> Download {
    Download {
        name: "license.md".to_owned(),
        url: format!("{FSR}/docs/license.md"),
        sha256: sdk::FSR_LICENSE,
    }
}

fn archive(&(repo, revision, hash, target): &(&str, &str, &'static str, &str)) -> Download {
    Download {
        name: format!("{}.tar.gz", target.rsplit('/').next().unwrap_or(target)),
        url: format!("https://codeload.github.com/{repo}/tar.gz/{revision}"),
        sha256: hash,
    }
}

pub fn downloads() -> Vec<Download> {
    HEADERS
        .iter()
        .map(header)
        .chain([library(), license()])
        .chain(ARCHIVES.iter().chain([&COMPILER]).map(archive))
        .collect()
}

fn source() -> String {
    let parts: Vec<_> = SOURCES
        .iter()
        .map(|(_, s)| s.as_bytes())
        .chain(ARCHIVES.iter().map(|a| a.2.as_bytes()))
        .chain(HEADERS.iter().map(|h| h.1.as_bytes()))
        .collect();
    tool::sha1(&parts)
}

pub fn installed(dir: &Path) -> bool {
    dir.join(LIB).is_file()
        && dir.join("license.md").is_file()
        && sdk::verified(&dir.join(DLL), SHA)
        && fs::read_to_string(dir.join(STAMP)).is_ok_and(|s| s == source())
}

fn reads_fp8(work: &Path) -> bool {
    Command::new("glslangValidator")
        .current_dir(work)
        .args(["-V", "--target-env", "vulkan1.2", "-o", "matrix.spv", "matrix.comp"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

pub fn build(dir: &Path, reporter: &Reporter) -> Result<(), Failure> {
    if installed(dir) {
        return Ok(());
    }
    tool::require("AMD Ray Regeneration", BUILD)?;
    fs::create_dir_all(dir).at(dir.display())?;
    let temp = tempfile::tempdir_in(dir).at(dir.display())?;
    let work = temp.path();
    reporter.installing(en("Downloading AMD Ray Regeneration…"));
    for entry in HEADERS {
        let file = work.join(entry.0);
        fs::create_dir_all(file.parent().unwrap()).at(entry.0)?;
        let source = header(entry);
        sdk::fetch(&source.url, source.sha256, &file, reporter)?;
    }
    for (source, name) in [(library(), DLL), (license(), "license.md")] {
        sdk::fetch(&source.url, source.sha256, &work.join(name), reporter)?;
    }
    let run =
        |cmd: &mut Command| tool::shows(cmd.current_dir(work), reporter).map_err(Failure::Build);
    for (name, text) in SOURCES {
        fs::write(work.join(name), text).at(name)?;
    }
    let compiler = (!reads_fp8(work)).then_some(&COMPILER);
    for entry in ARCHIVES.iter().chain(compiler) {
        let target = entry.3;
        let source = archive(entry);
        fs::create_dir_all(work.join(target)).at(target)?;
        sdk::fetch(
            &source.url,
            source.sha256,
            &work.join("source.tar.gz"),
            reporter,
        )?;
        run(Command::new("tar").args([
            "xzf",
            "source.tar.gz",
            "--strip-components=1",
            "-C",
            target,
        ]))?;
    }
    reporter.installing(en("Building AMD Ray Regeneration…"));
    run(Command::new("patch").args([
        "--batch",
        "--fuzz=0",
        "-s",
        "-p1",
        "-d",
        "dxil-spirv",
        "-i",
        "../rdna4.patch",
    ]))?;
    run(Command::new("cmake").args([
        "-S",
        ".",
        "-B",
        "build",
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DDXIL_SPIRV_CLI=OFF",
    ]))?;
    run(Command::new("cmake").args(["--build", "build", "--target", "pengvin_rr", "-j", "4"]))?;
    for file in [DLL, "license.md"] {
        fs::rename(work.join(file), dir.join(file)).at(file)?;
    }
    fs::rename(work.join("build").join(LIB), dir.join(LIB)).at(LIB)?;
    fs::write(dir.join(STAMP), source()).at(STAMP)
}
