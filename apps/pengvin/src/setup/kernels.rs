use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use pengvin_core::config::en;
use pengvin_gpu::vk::cuda::{Architecture, Fatbin, Source, compiled_in, compiled_name};

use super::sdk::{Download, fetch};
use super::tool::{self, tool};
use crate::run::failure::{At, Failure};
use crate::run::{Reporter, child};

const PTXAS_SHA: &str = "7a1a5b652e5ef85c82b721d10672fc9a2dbaab44e9bd3c65a69517bf53998c35";
const PTXAS: &str = "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.9.86-archive.tar.xz";
const NEEDS: [tool::Need; 3] = [
    tool("curl", "curl", "curl", "curl"),
    tool("tar", "tar", "tar", "tar"),
    tool("xz", "xz", "xz", "xz-utils"),
];

pub struct Library<'a> {
    pub path: &'a Path,
    pub sha256: &'static str,
}

fn options(architecture: Architecture) -> &'static [&'static str] {
    match architecture {
        Architecture::Blackwell => &["--set-texmode-raw=true"],
        Architecture::Turing | Architecture::Ampere | Architecture::Ada => &[],
    }
}

fn list_of(library: &str, architecture: Architecture) -> String {
    let raw = if options(architecture).is_empty() { "" } else { "-raw" };
    format!("{}{raw}.txt", &library[..16])
}

pub fn download() -> Download {
    Download { name: "ptxas.tar.xz".to_owned(), url: PTXAS.to_owned(), sha256: PTXAS_SHA }
}

pub fn ready(dir: &Path, architecture: Architecture, library: &str) -> bool {
    let folder = compiled_in(dir, architecture);
    fs::read_to_string(folder.join(list_of(library, architecture))).is_ok_and(|list| {
        list.lines().all(|line| {
            line.split_once(' ').is_some_and(|(name, bytes)| {
                fs::metadata(folder.join(compiled_name(name))).is_ok_and(|file| bytes.parse() == Ok(file.len()))
            })
        })
    })
}

struct Kernel {
    name: String,
    source: Vec<u8>,
}

fn sources(library: &Path, architecture: Architecture) -> Result<Vec<Kernel>, Failure> {
    let bytes = fs::read(library).at(library.display())?;
    let unreadable = || Failure::Build(format!("{}: a kernel has no source for {}", library.display(), architecture.series()));
    let sm = architecture.sm();
    let mut kernels: Vec<Kernel> = Vec::new();
    for fatbin in Fatbin::all(&bytes).filter(|fatbin| !fatbin.runs_on(sm)) {
        let name = fatbin.name();
        if kernels.iter().any(|kernel| kernel.name == name) {
            continue;
        }
        let (source, written_for) = fatbin.source(sm).ok_or_else(unreadable)?;
        let mut source = match source {
            Source::Text(text) => text,
            Source::Zstd(packed, size) => zstd::bulk::decompress(&packed, size).at(library.display())?,
        };
        if written_for > sm {
            source = retarget(source, written_for, sm).ok_or_else(unreadable)?;
        }
        source.truncate(source.iter().rposition(|&byte| byte != 0).map_or(0, |last| last + 1));
        kernels.push(Kernel { name, source });
    }
    Ok(kernels)
}

fn retarget(source: Vec<u8>, from: u32, to: u32) -> Option<Vec<u8>> {
    let text = String::from_utf8(source).ok()?;
    let target = format!(".target sm_{from}");
    text.contains(&target).then(|| text.replacen(&target, &format!(".target sm_{to}"), 1).into_bytes())
}

fn compiler(work: &Path, reporter: &Reporter) -> Result<(), Failure> {
    let file = download();
    let archive = work.join(&file.name);
    fetch(&file.url, file.sha256, &archive, reporter)?;
    tool::shows(
        Command::new("tar").arg("-xJf").arg(&archive).args(["--strip-components=1", "--wildcards", "*/bin/ptxas", "*/LICENSE"]).current_dir(work),
        reporter,
    )
    .map_err(Failure::Build)
}

pub fn build(
    dir: &Path,
    work: &Path,
    architecture: Architecture,
    libraries: &[Library],
    reporter: &Reporter,
) -> Result<(), Failure> {
    let missing: Vec<_> = libraries.iter().filter(|library| !ready(dir, architecture, library.sha256)).collect();
    if missing.is_empty() {
        return Ok(());
    }
    tool::require("DLSS", &NEEDS)?;
    reporter.installing(en("Downloading NVIDIA's kernel compiler…"));
    compiler(work, reporter)?;
    let to = compiled_in(dir, architecture);
    let made = compiled_in(work, architecture);
    for folder in [&to, &made] {
        fs::create_dir_all(folder).at(folder.display())?;
    }
    fs::copy(work.join("LICENSE"), to.join("LICENSE")).at(to.display())?;
    for library in missing {
        let kernels = sources(library.path, architecture)?;
        reporter.installing_named(en("Compiling DLSS kernels for {name}…"), architecture.series());
        let next = AtomicUsize::new(0);
        let list = Mutex::new(Vec::new());
        let failed = Mutex::new(None);
        let workers = std::thread::available_parallelism().map_or(2, |all| (all.get() / 2).clamp(1, 8));
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    while let Some(kernel) = kernels.get(next.fetch_add(1, Ordering::Relaxed)) {
                        if child::stopped() || failed.lock().unwrap().is_some() {
                            return;
                        }
                        match compile(work, &made, architecture, kernel) {
                            Ok(bytes) => list.lock().unwrap().push(format!("{} {bytes}\n", kernel.name)),
                            Err(why) => *failed.lock().unwrap() = Some(why),
                        }
                    }
                });
            }
        });
        if child::stopped() {
            return Err(Failure::Build("Installation cancelled".into()));
        }
        if let Some(why) = failed.into_inner().unwrap() {
            return Err(why);
        }
        for kernel in &kernels {
            let name = compiled_name(&kernel.name);
            fs::rename(made.join(&name), to.join(&name)).at(to.display())?;
        }
        let list = list.into_inner().unwrap().concat();
        fs::write(to.join(list_of(library.sha256, architecture)), list).at(to.display())?;
    }
    Ok(())
}

fn compile(work: &Path, to: &Path, architecture: Architecture, kernel: &Kernel) -> Result<u64, Failure> {
    let source = work.join(format!("{}.ptx", kernel.name));
    let compiled = to.join(compiled_name(&kernel.name));
    fs::write(&source, &kernel.source).at(source.display())?;
    let out = Command::new(work.join("bin/ptxas"))
        .args(["-m64", "-O3", &format!("-arch=sm_{}", architecture.sm())])
        .args(options(architecture))
        .arg("-o")
        .arg(&compiled)
        .arg(&source)
        .output()
        .at("ptxas")?;
    fs::remove_file(&source).at(source.display())?;
    if !out.status.success() {
        return Err(Failure::Build(format!("DLSS kernel {}: {}", kernel.name, String::from_utf8_lossy(&out.stderr).trim())));
    }
    Ok(fs::metadata(&compiled).at(compiled.display())?.len())
}
