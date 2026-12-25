use std::collections::HashMap;
use std::os::fd::AsRawFd;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use object::Object;
use pengvin_core::diagnostics::crash::{Origin, file_name, mod_name};
use pengvin_loader::TitleFrames;
use pengvin_profile::symbols::{self, Elf};
use pengvin_profile::unwind::Cfi;

use super::Options;
use super::process::Region;

const MOD_COPY: &str = ".pengvin-mod-";

pub struct File {
    pub data: &'static [u8],
    loads: Vec<(u64, u64, u64)>,
    cfi: OnceLock<Option<Cfi>>,
    symbols: OnceLock<Option<Elf>>,
    build_id: Vec<u8>,
}

impl File {
    fn open(mapped: &Path, path: &Path) -> Option<Arc<Self>> {
        static OPENED: Mutex<Option<HashMap<(u64, u64, i64, u64), Option<Arc<File>>>>> =
            Mutex::new(None);
        let file = std::fs::File::open(mapped)
            .or_else(|_| std::fs::File::open(path))
            .ok()?;
        let meta = file.metadata().ok()?;
        let key = (meta.dev(), meta.ino(), meta.mtime(), meta.len());
        let mut opened = OPENED.lock().unwrap_or_else(|e| e.into_inner());
        opened
            .get_or_insert_with(HashMap::new)
            .entry(key)
            .or_insert_with(|| {
                let len = usize::try_from(meta.len()).ok().filter(|&len| len > 0)?;
                let map = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        len,
                        libc::PROT_READ,
                        libc::MAP_PRIVATE,
                        file.as_raw_fd(),
                        0,
                    )
                };
                if map == libc::MAP_FAILED {
                    return None;
                }
                let data: &'static [u8] = unsafe { std::slice::from_raw_parts(map.cast(), len) };
                let Some(loads) = symbols::loads(data) else {
                    unsafe { libc::munmap(map, len) };
                    return None;
                };
                let build_id = object::File::parse(data)
                    .ok()
                    .and_then(|file| file.build_id().ok().flatten().map(<[u8]>::to_vec))
                    .unwrap_or_default();
                Some(Arc::new(Self {
                    data,
                    loads,
                    cfi: OnceLock::new(),
                    symbols: OnceLock::new(),
                    build_id,
                }))
            })
            .clone()
    }

    pub fn cfi(&self) -> Option<&Cfi> {
        self.cfi.get_or_init(|| Cfi::parse(self.data)).as_ref()
    }

    pub fn symbols(&self) -> Option<&Elf> {
        self.symbols.get_or_init(|| Elf::parse(self.data)).as_ref()
    }

    pub fn build_id(&self) -> &[u8] {
        &self.build_id
    }

    pub fn of(path: &Path) -> Option<Arc<Self>> {
        Self::open(path, path)
    }
}

pub enum Code {
    Elf { bias: u64, file: Arc<File> },
    Title(TitleFrames),
    Other,
}

pub struct Module {
    pub start: u64,
    pub end: u64,
    pub path: String,
    pub name: String,
    pub origin: Origin,
    pub code: Code,
}

impl Module {
    pub fn offset(&self, pc: u64) -> u64 {
        match &self.code {
            Code::Elf { bias, .. } => pc.wrapping_sub(*bias),
            Code::Title(_) | Code::Other => pc - self.start,
        }
    }

    pub fn build_id(&self) -> String {
        match &self.code {
            Code::Elf { file, .. } => file
                .build_id()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect(),
            Code::Title(_) | Code::Other => String::new(),
        }
    }
}

pub struct Modules {
    list: Vec<Module>,
}

fn driver(name: &str) -> bool {
    const DRIVERS: [&str; 9] = [
        "libvulkan_",
        "libnvidia",
        "libGLX_nvidia",
        "libEGL_nvidia",
        "libdrm",
        "libgallium",
        "libLLVM",
        "libVkLayer",
        "libnvoptix",
    ];
    DRIVERS.iter().any(|prefix| name.starts_with(prefix))
}

fn in_mods<'a>(path: &'a Path, options: &Options) -> Option<&'a Path> {
    let mods = options.mods.as_deref()?;
    let real = || path.strip_prefix(mods.canonicalize().ok()?).ok();
    path.strip_prefix(mods).ok().or_else(real)
}

fn mod_id(path: &Path, options: &Options) -> Option<String> {
    if let Some(inside) = in_mods(path, options) {
        let mut parts = inside.iter();
        let first = parts.next()?;
        if parts.next().is_some() {
            return Some(first.to_str()?.to_owned());
        }
    }
    let file = path.file_name()?.to_str()?;
    let id = match file.strip_prefix(MOD_COPY) {
        Some(copy) => copy.rsplit_once('-')?.0,
        None => file.strip_suffix(".so").unwrap_or(file),
    };
    Some(id.to_owned())
}

fn owner(path: &Path, options: &Options) -> (String, Origin) {
    let named = || {
        let names = options.mod_names.as_ref()?;
        let id = mod_id(path, options)?;
        let name = names.get(&id).cloned().unwrap_or_else(|| mod_name(&id));
        Some(name).filter(|name| !name.is_empty())
    };
    (named().unwrap_or_else(|| "mod".to_owned()), Origin::Mod)
}

fn library(path: &str, options: &Options, exe: Option<&Path>) -> (String, Origin) {
    let at = Path::new(path);
    if exe == Some(at) || at == options.exe {
        return ("pengvin".to_owned(), Origin::Pengvin);
    }
    if in_mods(at, options).is_some() {
        return owner(at, options);
    }
    let name = file_name(path);
    match name.as_str() {
        "" => ("library".to_owned(), Origin::Library),
        name if driver(name) => (name.to_owned(), Origin::Driver),
        name => (name.to_owned(), Origin::Library),
    }
}

fn image(path: &Path, options: &Options) -> (String, Origin) {
    use crate::run::plan::{GAME_EXE, TITLE_DLLS};

    if in_mods(path, options).is_some() {
        return owner(path, options);
    }
    if options.providers.iter().any(|provider| provider == path) {
        return (file_name(&path.to_string_lossy()), Origin::Library);
    }
    if path.parent() == Some(options.title_dir.as_path()) {
        let name = file_name(&path.to_string_lossy());
        let known = [
            GAME_EXE,
            "amd_fidelityfx_loader_xbox.dll",
            "amd_fidelityfx_upscaler_xbox.dll",
            "concrt140.dll",
            "msvcp140_1.dll",
            "msvcp140_2.dll",
            "msvcp140_atomic_wait.dll",
            "msvcp140_codecvt_ids.dll",
            "vccorlib140.dll",
            "vcomp140.dll",
            "XboxBvhBuilder.dll",
            "XCurl.dll",
        ];
        if let Some(original) = known.into_iter().chain(TITLE_DLLS).find(|dll| dll.eq_ignore_ascii_case(&name)) {
            return (original.to_owned(), Origin::Title);
        }
    }
    owner(path, options)
}

fn mod_copies(pid: i32) -> HashMap<PathBuf, PathBuf> {
    let mut copies = HashMap::new();
    let Ok(fds) = std::fs::read_dir(format!("/proc/{pid}/fd")) else {
        return copies;
    };
    for fd in fds.flatten() {
        let Ok(target) = std::fs::read_link(fd.path()) else {
            continue;
        };
        if let Some(name) = target.file_name().and_then(|v| v.to_str())
            && name.starts_with(MOD_COPY)
            && let Some(file) = name.strip_suffix(" (deleted)")
        {
            copies.insert(target.with_file_name(file), fd.path());
        }
    }
    copies
}

impl Modules {
    pub fn load(
        regions: &[Region],
        images: &[(u64, PathBuf)],
        pid: i32,
        options: &Options,
    ) -> Self {
        let exe = std::fs::read_link(format!("/proc/{pid}/exe")).ok();
        let mut list: Vec<Module> = Vec::new();
        for (base, path) in images {
            let Some(frames) = TitleFrames::read(path, *base) else {
                continue;
            };
            let (start, end) = (*base, base.saturating_add(frames.size()));
            if list
                .iter()
                .any(|module| module.start < end && start < module.end)
            {
                continue;
            }
            let (name, origin) = image(path, options);
            list.push(Module {
                start,
                end,
                path: path.to_string_lossy().into_owned(),
                name,
                origin,
                code: Code::Title(frames),
            });
        }
        let copies = OnceLock::new();
        for region in regions.iter().filter(|region| region.execute) {
            if list
                .iter()
                .any(|module| module.start <= region.start && region.end <= module.end)
            {
                continue;
            }
            let mapped = format!("/proc/{pid}/map_files/{:x}-{:x}", region.start, region.end);
            let path = Path::new(&region.path);
            let copy = path.file_name()
                .filter(|name| name.as_encoded_bytes().starts_with(MOD_COPY.as_bytes()))
                .and_then(|_| copies.get_or_init(|| mod_copies(pid)).get(path));
            let file = path.is_absolute()
                .then(|| File::open(Path::new(&mapped), copy.map_or(path, PathBuf::as_path)))
                .flatten();
            let bias = file
                .as_ref()
                .and_then(|file| symbols::bias(&file.loads, region.start, region.offset));
            let module = match (file, bias) {
                (Some(file), Some(bias)) => {
                    let (name, origin) = if copy.is_some() {
                        owner(path, options)
                    } else {
                        library(&region.path, options, exe.as_deref())
                    };
                    Module {
                        start: region.start,
                        end: region.end,
                        path: region.path.clone(),
                        name,
                        origin,
                        code: Code::Elf { bias, file },
                    }
                }
                _ => {
                    let (name, origin) = match region.path.as_str() {
                        "[vdso]" => ("vdso", Origin::Library),
                        "" => ("generated", Origin::Generated),
                        _ => ("unknown", Origin::Unknown),
                    };
                    Module {
                        start: region.start,
                        end: region.end,
                        path: region.path.clone(),
                        name: name.to_owned(),
                        origin,
                        code: Code::Other,
                    }
                }
            };
            list.push(module);
        }
        list.sort_by_key(|module| module.start);
        Self { list }
    }

    pub fn at(&self, pc: u64) -> Option<&Module> {
        let found = self
            .list
            .partition_point(|module| module.start <= pc)
            .checked_sub(1)?;
        self.list.get(found).filter(|module| pc < module.end)
    }

    pub fn pengvin(&self) -> Option<&Module> {
        self.list
            .iter()
            .find(|module| module.origin == Origin::Pengvin)
    }

    pub fn all(&self) -> &[Module] {
        &self.list
    }
}
