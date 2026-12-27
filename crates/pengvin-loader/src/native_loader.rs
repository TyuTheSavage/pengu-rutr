use pengvin_probe::Mutex;
use std::collections::HashSet;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, bail};
use object::read::pe::PeFile64;
use object::{LittleEndian as LE, Object, ObjectSection};
use pengvin_linux::mem::{self, Access, Owner, Place};

use pengvin_pe::{ImageInfo, ImportSymbol, PeError};
use crate::iat_resolver::{NativeBindReport, resolve_imports};
use crate::resolve::{ImportResolver, Provenance, Resolution};
use crate::seh::fault::install_signal_handlers;

#[derive(Debug)]
pub struct NativeLoadedImage {
    pub name: String,
    pub image_base: *mut u8,
    pub size_of_image: usize,
    pub info: ImageInfo,
    header_size: usize,
    reservation: Reservation,
}

impl NativeLoadedImage {
    pub fn promote_code_pages(&self) {
        use object::pe::IMAGE_SCN_MEM_DISCARDABLE;
        const LARGE_PAGE: usize = 2 << 20;
        for section in &self.info.sections {
            if section.characteristics & IMAGE_SCN_MEM_DISCARDABLE.0 != 0 {
                continue;
            }
            let offset = section.rva as usize;
            let virtual_bytes = section.virtual_size as usize;
            if offset.saturating_add(virtual_bytes) > self.size_of_image {
                continue;
            }
            let at = self.reservation.0 + offset;
            // Advise 2 MiB THP across the whole resident section (.text, .rdata, .data, .bss)
            // so future faults in zero-initialized tails also land on 2 MiB huge pages.
            let adv_start = at.next_multiple_of(LARGE_PAGE);
            let adv_end = (at + virtual_bytes) / LARGE_PAGE * LARGE_PAGE;
            if adv_start < adv_end {
                unsafe { libc::madvise(adv_start as *mut c_void, adv_end - adv_start, libc::MADV_HUGEPAGE) };
            }
            // Eagerly collapse already-populated pages (code, .rdata, initialized .data)
            // into 2 MiB huge pages before title threads start.
            let populated = (section.file_size as usize).min(virtual_bytes);
            let col_start = at.next_multiple_of(LARGE_PAGE);
            let col_end = (at + populated) / LARGE_PAGE * LARGE_PAGE;
            if col_start < col_end {
                unsafe { libc::madvise(col_start as *mut c_void, col_end - col_start, libc::MADV_COLLAPSE) };
            }
        }
    }

    fn export(&self, symbol: &ImportSymbol) -> Option<Result<usize, String>> {
        let found = self.info.exports.iter().find(|e| match symbol {
            ImportSymbol::Name { name, .. } => e.name.as_deref() == Some(name.as_str()),
            ImportSymbol::Ordinal(o) => e.ordinal == *o,
        })?;
        match (&found.rva, &found.forward) {
            (Some(rva), _) => Some(Ok(self.image_base as usize + *rva as usize)),
            (None, Some(forward)) => Some(Err(forward.clone())),
            (None, None) => None,
        }
    }
}

#[derive(Debug)]
pub struct NativeTitle {
    pub main: NativeLoadedImage,
    pub dlls: Vec<NativeLoadedImage>,
}

struct Mapped {
    version: Option<String>,
    name: String,
    base: usize,
    size: usize,
    entry: u32,
    exports: Vec<pengvin_pe::ExportInfo>,
}

static MODULES: Mutex<Vec<Mapped>> = Mutex::new(Vec::new());

static MAIN: AtomicUsize = AtomicUsize::new(0);

struct Registry;

impl pengvin_win32::loader::Modules for Registry {
    fn main(&self) -> Option<usize> {
        Some(MAIN.load(Ordering::Acquire)).filter(|&base| base != 0)
    }

    fn at(&self, address: usize) -> Option<usize> {
        image_range(address).map(|r| r.start)
    }

    fn named(&self, file: &str) -> Option<usize> {
        MODULES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|m| m.name.eq_ignore_ascii_case(file))
            .map(|m| m.base)
            .or_else(|| system_module(file))
    }

    fn images(&self) -> Vec<pengvin_win32::loader::ModuleImage> {
        let mut images: Vec<_> = MODULES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|m| pengvin_win32::loader::ModuleImage {
                base: m.base,
                size: m.size as u32,
                entry: m.entry,
                name: m.name.clone(),
            })
            .collect();
        images.sort_unstable_by_key(|image| image.base);
        images.dedup_by_key(|image| image.base);
        images
    }

    fn image(&self, base: usize) -> Option<pengvin_win32::loader::ModuleImage> {
        MODULES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|m| m.base == base)
            .map(|m| pengvin_win32::loader::ModuleImage {
                base: m.base,
                size: m.size as u32,
                entry: m.entry,
                name: m.name.clone(),
            })
    }
}

pub fn module_at(address: usize) -> Option<(String, usize)> {
    MODULES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|m| (m.base..m.base + m.size).contains(&address))
        .map(|m| (m.name.clone(), m.base))
}

pub fn image_range(address: usize) -> Option<std::ops::Range<usize>> {
    MODULES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|m| (m.base..m.base + m.size).contains(&address))
        .map(|m| m.base..m.base + m.size)
}

pub(crate) unsafe extern "win64" fn pc_to_file_header(pc: *const c_void, base: *mut *mut c_void) -> *mut c_void {
    let found = image_range(pc as usize).map_or(std::ptr::null_mut(), |r| r.start as *mut c_void);
    if !base.is_null() {
        unsafe { base.write(found) };
    }
    found
}

static SYSTEM: Mutex<Vec<(usize, String)>> = Mutex::new(Vec::new());

pub fn system_module(file: &str) -> Option<usize> {
    if !pengvin_win32::claims(file) {
        return None;
    }
    let file = file.to_ascii_lowercase();
    let mut system = SYSTEM.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((handle, _)) = system.iter().find(|(_, n)| *n == file) {
        return Some(*handle);
    }
    let handle = Box::leak(Box::new([0u64; 64])).as_ptr() as usize;
    system.push((handle, file));
    Some(handle)
}

pub fn system_module_name(module: usize) -> Option<String> {
    SYSTEM
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|(h, _)| *h == module)
        .map(|(_, n)| n.clone())
}

pub fn proc_address(module: usize, symbol: &str, first: &dyn Fn(&str, &str) -> Option<usize>) -> Option<usize> {
    if let Some(dll) = system_module_name(module) {
        return system_export(&dll, symbol, first);
    }
    let found = {
        let modules = MODULES.lock().unwrap_or_else(|e| e.into_inner());
        let image = modules.iter().find(|m| m.base == module)?;
        let ordinal = symbol.strip_prefix('#').and_then(|o| o.parse::<u32>().ok());
        let export = image.exports.iter().find(|e| match ordinal {
            Some(o) => u32::from(e.ordinal) == o,
            None => e.name.as_deref() == Some(symbol),
        })?;
        match (&export.rva, &export.forward) {
            (Some(rva), _) => Ok(image.base + *rva as usize),
            (None, Some(forward)) => Err(forward.clone()),
            (None, None) => return None,
        }
    };
    let forward = match found {
        Ok(address) => return Some(address),
        Err(forward) => forward,
    };
    let (target, name) = forward.split_once('.')?;
    let dll = format!("{target}.dll");
    let mapped = MODULES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|m| m.name.eq_ignore_ascii_case(&dll))
        .map(|m| m.base);
    match mapped {
        Some(base) => proc_address(base, name, first),
        None => system_export(&dll, name, first),
    }
}

fn system_export(dll: &str, symbol: &str, first: &dyn Fn(&str, &str) -> Option<usize>) -> Option<usize> {
    first(dll, symbol).or_else(|| crate::iat_resolver::slice_export(dll, symbol).map(|a| a as usize))
}

pub(crate) fn place(address: usize) -> String {
    match module_at(address) {
        Some((name, base)) => format!("{address:#x} ({name}+{:#x})", address - base),
        None => format!("{address:#x} (no mapped image)"),
    }
}

/// # Safety
/// Nothing else is mapped where the image goes.
unsafe fn map_bytes(
    name: String,
    data: &[u8],
    info: ImageInfo,
    late: Option<&dyn ImportResolver>,
) -> Result<NativeLoadedImage> {
    if late.is_some_and(|resolver| !resolver.accepts_late_image(data)) {
        bail!("{name}: unsupported library version");
    }
    let pe = PeFile64::parse(data).map_err(PeError::from)?;

    const MACHINE_AMD64: u16 = 0x8664;
    if info.machine != MACHINE_AMD64 {
        bail!("{name}: only AMD64 PE32+ images are supported");
    }
    const IMAGE_FILE_DLL: u16 = 0x2000;
    let exe = info.characteristics & IMAGE_FILE_DLL == 0;
    if exe {
        pengvin_win32::thread::set_default_stack_reserve(
            usize::try_from(info.stack_reserve).unwrap_or(usize::MAX),
        );
    }
    let reservation = map_image_at_base(data, &info, &pe)?;
    let base = reservation.0;
    let image_base = base as *mut u8;
    apply_relocations(image_base, &info, &pe)?;
    pengvin_win32::loader::set_modules(&Registry);
    // SAFETY: mapped and relocated above; it stays mapped until dropped, which removes it.
    let _ = unsafe { crate::seh::table::add_image(base, info.size_of_image as usize, &name) };
    let version = if exe { None } else { pengvin_win32::version::file_version(data) };
    MODULES.lock().unwrap_or_else(|e| e.into_inner()).push(Mapped {
        version,
        name: name.clone(),
        base,
        size: info.size_of_image as usize,
        entry: info.entry_rva,
        exports: info.exports.clone(),
    });
    if exe {
        MAIN.store(base, Ordering::Release);
    }
    Ok(NativeLoadedImage {
        name,
        image_base,
        size_of_image: info.size_of_image as usize,
        header_size: pe.nt_headers().optional_header.size_of_headers.get(LE) as usize,
        info,
        reservation,
    })
}

/// # Safety
/// Nothing else is mapped where the image goes.
unsafe fn map_one(path: &Path, late: Option<&dyn ImportResolver>) -> Result<NativeLoadedImage> {
    let data = std::fs::read(path)
        .with_context(|| format!("failed to read PE file: {}", path.display()))?;
    if late.is_some_and(|resolver| !resolver.accepts_late_image(&data)) {
        bail!("{}: unsupported library version", path.display());
    }
    unsafe { map_file(path, &data) }
}

unsafe fn map_file(path: &Path, data: &[u8]) -> Result<NativeLoadedImage> {
    let info = pengvin_pe::ImageInfo::parse(data)?;
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    // SAFETY: the caller's contract.
    unsafe { map_bytes(name, data, info, None) }
}

fn find_in(dir: &Path, dll: &str) -> Option<PathBuf> {
    std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .find(|p| {
            p.file_name().is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(dll))
        })
}

/// # Safety
/// Nothing else is mapped where the images go; the images stay mapped for the process.
pub unsafe fn map_native_title(exe: &Path, bytes: &[u8], wanted: &dyn Fn(&str) -> bool) -> Result<NativeTitle> {
    // SAFETY: the caller's contract.
    let main = unsafe { map_file(exe, bytes)? };
    let dir = exe.parent().unwrap_or(Path::new("."));
    let mut dlls = Vec::new();
    let mut seen = HashSet::new();
    // SAFETY: as above.
    unsafe { map_imports(&main.info, dir, wanted, &mut seen, &mut dlls)? };
    Ok(NativeTitle { main, dlls })
}

/// # Safety
/// As [`map_native_title`].
unsafe fn map_imports(
    info: &ImageInfo,
    dir: &Path,
    wanted: &dyn Fn(&str) -> bool,
    seen: &mut HashSet<String>,
    dlls: &mut Vec<NativeLoadedImage>,
) -> Result<()> {
    for module in info.imports.iter().chain(&info.delay_imports) {
        let key = module.dll.to_ascii_lowercase();
        if !seen.insert(key) || !wanted(&module.dll) {
            continue;
        }
        let Some(path) = find_in(dir, &module.dll) else {
            continue;
        };
        // SAFETY: as above.
        let dll = unsafe { map_one(&path, None)? };
        unsafe { map_imports(&dll.info, dir, wanted, seen, dlls)? };
        dlls.push(dll);
    }
    Ok(())
}

pub struct NativeTitleDlls<'a> {
    pub inner: &'a dyn ImportResolver,
    pub dlls: &'a [NativeLoadedImage],
}

impl ImportResolver for NativeTitleDlls<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let found = self.inner.resolve(dll, symbol);
        if found != Resolution::Missing {
            return found;
        }
        let Some(image) = self.dlls.iter().find(|d| d.name.eq_ignore_ascii_case(dll)) else {
            return Resolution::Missing;
        };
        match image.export(symbol) {
            Some(Ok(address)) => Resolution::Found {
                address,
                provenance: Provenance::Title,
            },
            Some(Err(forward)) => {
                let Some((target, name)) = forward.split_once('.') else {
                    return Resolution::Missing;
                };
                let symbol = match name.strip_prefix('#').and_then(|o| o.parse().ok()) {
                    Some(ordinal) => ImportSymbol::Ordinal(ordinal),
                    None => ImportSymbol::Name {
                        name: name.to_owned(),
                        hint: 0,
                    },
                };
                let target = format!("{target}.dll");
                match self.resolve(&target, &symbol) {
                    Resolution::Missing => crate::iat_resolver::slice_export(&target, &symbol.to_string())
                        .map_or(Resolution::Missing, |address| Resolution::Found {
                            address: address as usize,
                            provenance: Provenance::Host,
                        }),
                    found => found,
                }
            }
            None => Resolution::Missing,
        }
    }
}

impl NativeTitle {
    pub fn bind(&self, first: &dyn ImportResolver) -> Result<Vec<(String, NativeBindReport)>> {
        let mut reports = Vec::new();
        for image in self.dlls.iter().chain(std::iter::once(&self.main)) {
            let main = std::ptr::eq(image, &self.main);
            // SAFETY: each image is mapped at `image_base` as `info` describes, not yet protected.
            let report = unsafe { resolve_imports(image.image_base, &image.info, first, main) }?;
            reports.push((image.name.clone(), report));
        }
        Ok(reports)
    }

    /// # Safety
    /// Called once, after [`NativeTitle::bind`], before any title code runs.
    pub unsafe fn finish(&self) -> Result<()> {
        install_signal_handlers()?;
        let images: Vec<(usize, &ImageInfo)> = std::iter::once(&self.main)
            .chain(&self.dlls)
            .map(|i| (i.image_base as usize, &i.info))
            .collect();
        // SAFETY: the caller's contract; the images are bound and still writable.
        unsafe { crate::teb_peb::set_up_process(&images)? };
        for image in std::iter::once(&self.main).chain(&self.dlls) {
            // SAFETY: mapped, bound, still writable, and no title thread is running yet.
            unsafe { crate::console_insn::patch_image(image.image_base as usize, &image.info) };
            apply_section_protections(image.image_base, &image.info, image.header_size)?;
        }
        Ok(())
    }
}

pub struct MappedDlls<'a> {
    pub inner: &'a dyn ImportResolver,
}

impl ImportResolver for MappedDlls<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let found = self.inner.resolve(dll, symbol);
        if found != Resolution::Missing {
            return found;
        }
        let Some(base) = mapped_named(dll) else {
            return Resolution::Missing;
        };
        let first = |dll: &str, name: &str| {
            let symbol = match name.strip_prefix('#').and_then(|o| o.parse().ok()) {
                Some(ordinal) => ImportSymbol::Ordinal(ordinal),
                None => ImportSymbol::Name { name: name.to_owned(), hint: 0 },
            };
            match self.inner.resolve(dll, &symbol) {
                Resolution::Found { address, .. } => Some(address),
                Resolution::Missing => None,
            }
        };
        match proc_address(base, &symbol.to_string(), &first) {
            Some(address) => Resolution::Found { address, provenance: Provenance::Title },
            None => Resolution::Missing,
        }
    }
}

pub fn module_version(base: usize) -> Option<String> {
    MODULES.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|m| m.base == base)?.version.clone()
}

fn mapped_named(file: &str) -> Option<usize> {
    MODULES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|m| m.name.eq_ignore_ascii_case(file))
        .map(|m| m.base)
}

#[derive(Debug)]
pub struct LateDll {
    pub name: String,
    pub base: usize,
    pub bound: NativeBindReport,
}

/// The Windows loader lock's shape: one thread at a time, re-entered by the thread that holds
/// it, so a `DllMain` that loads another DLL goes on and another thread's load waits for it.
struct LoaderLock {
    owner: Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: pengvin_probe::Condvar,
}

static LOADER_LOCK: LoaderLock = LoaderLock {
    owner: Mutex::new((None, 0)),
    free: pengvin_probe::Condvar::new(),
};

impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = std::thread::current().id();
        let lock = || self.owner.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut owner = lock();
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        struct Release<'a>(&'a LoaderLock);
        impl Drop for Release<'_> {
            fn drop(&mut self) {
                let mut owner = self.0.owner.lock().unwrap_or_else(|e| e.into_inner());
                owner.1 -= 1;
                if owner.1 == 0 {
                    owner.0 = None;
                    self.0.free.notify_one();
                }
            }
        }
        let _release = Release(self);
        f()
    }
}

struct PendingImage {
    name: String,
    path: PathBuf,
    data: Vec<u8>,
    info: ImageInfo,
}

fn collect_pending(
    path: &Path,
    dir: &Path,
    wanted: &dyn Fn(&str) -> bool,
    seen: &mut HashSet<String>,
    pending: &mut Vec<PendingImage>,
) -> Result<()> {
    let data = std::fs::read(path)
        .with_context(|| format!("failed to read PE file: {}", path.display()))?;
    let info = pengvin_pe::ImageInfo::parse(&data)?;
    const MACHINE_AMD64: u16 = 0x8664;
    if info.machine != MACHINE_AMD64 {
        bail!("{}: only AMD64 PE32+ images are supported", path.display());
    }
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    for module in info.imports.iter().chain(&info.delay_imports) {
        let key = module.dll.to_ascii_lowercase();
        if !seen.insert(key) || !wanted(&module.dll) {
            continue;
        }
        let Some(dep_path) = find_in(dir, &module.dll) else {
            continue;
        };
        collect_pending(&dep_path, dir, wanted, seen, pending)?;
    }
    pending.push(PendingImage {
        name,
        path: path.to_path_buf(),
        data,
        info,
    });
    Ok(())
}

/// Dry-run resolver over pending, not-yet-mapped local PE images so transitive
/// census validation sees sibling exports (and their forwarders) before a
/// single page is mapped.
struct PendingExports<'a> {
    inner: &'a dyn ImportResolver,
    pending: &'a [PendingImage],
}

impl PendingExports<'_> {
    fn resolve_depth(&self, dll: &str, symbol: &ImportSymbol, depth: u8) -> Resolution {
        if depth >= 8 {
            return Resolution::Missing;
        }
        let found = self.inner.resolve(dll, symbol);
        if found != Resolution::Missing {
            return found;
        }
        let Some(image) = self
            .pending
            .iter()
            .find(|p| p.name.eq_ignore_ascii_case(dll))
        else {
            return Resolution::Missing;
        };
        let Some(export) = image.info.exports.iter().find(|e| match symbol {
            ImportSymbol::Name { name, .. } => e.name.as_deref() == Some(name.as_str()),
            ImportSymbol::Ordinal(o) => e.ordinal == *o,
        }) else {
            return Resolution::Missing;
        };
        match (&export.rva, &export.forward) {
            (Some(_), _) => Resolution::Found {
                address: 1,
                provenance: Provenance::Title,
            },
            (None, Some(forward)) => {
                let Some((target, name)) = forward.split_once('.') else {
                    return Resolution::Missing;
                };
                let symbol = match name.strip_prefix('#').and_then(|o| o.parse().ok()) {
                    Some(ordinal) => ImportSymbol::Ordinal(ordinal),
                    None => ImportSymbol::Name {
                        name: name.to_owned(),
                        hint: 0,
                    },
                };
                let target = format!("{target}.dll");
                match self.resolve_depth(&target, &symbol, depth + 1) {
                    Resolution::Missing => {
                        crate::iat_resolver::slice_export(&target, &symbol.to_string()).map_or(
                            Resolution::Missing,
                            |address| Resolution::Found {
                                address: address as usize,
                                provenance: Provenance::Host,
                            },
                        )
                    }
                    found => found,
                }
            }
            (None, None) => Resolution::Missing,
        }
    }
}

impl ImportResolver for PendingExports<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        self.resolve_depth(dll, symbol, 0)
    }
}

const ERROR_DLL_INIT_FAILED: u32 = 1114;
const IMAGE_GRANULARITY: usize = 64 << 10;

/// # Safety
/// Called after [`NativeTitle::finish`], on a thread with a TEB, with the caller's chain as
/// [`NativeTitle::bind`] got it.
pub unsafe fn load_late(
    file: &str,
    dir: &Path,
    wanted: &dyn Fn(&str) -> bool,
    first: &dyn ImportResolver,
    strict: bool,
) -> Result<Option<(usize, Vec<LateDll>)>> {
    // SAFETY: the caller's contract.
    unsafe { load_late_as(file, dir, wanted, first, strict, &|name| dir.join(name)) }
}

/// [`load_late`], with the path each DLL gets to see as its own (`GetModuleFileName`), for one
/// loaded from a copy: it looks for its files there, as early as in its `DllMain`.
///
/// # Safety
/// As [`load_late`].
pub unsafe fn load_late_as(
    file: &str,
    dir: &Path,
    wanted: &dyn Fn(&str) -> bool,
    first: &dyn ImportResolver,
    strict: bool,
    path_of: &dyn Fn(&str) -> PathBuf,
) -> Result<Option<(usize, Vec<LateDll>)>> {
    LOADER_LOCK.hold(|| {
        if let Some(base) = mapped_named(file) {
            return Ok(Some((base, Vec::new())));
        }
        let Some(path) = find_in(dir, file) else {
            return Ok(None);
        };
        let mut seen: HashSet<String> = MODULES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|m| m.name.to_ascii_lowercase())
            .collect();
        seen.insert(file.to_ascii_lowercase());
        let mut new = Vec::new();
        if strict {
            // Transitive, TOCTOU-free census gate before mapping: read every
            // undiscovered local image in the dependency tree once into memory,
            // verify all imports across the entire tree, and only then map from
            // those exact bytes. A refused tree never maps a page or touches
            // `MODULES` or `pengvin_win32::loader`.
            let mut pending = Vec::new();
            collect_pending(&path, dir, wanted, &mut seen, &mut pending)?;
            if let Some(root) = pending.last()
                && !first.accepts_late_image(&root.data)
            {
                bail!("{}: unsupported library version", root.path.display());
            }
            let mapped = MappedDlls { inner: first };
            let census_resolver = PendingExports {
                inner: &mapped,
                pending: &pending,
            };
            let failures = crate::iat_resolver::missing_imports_batch(
                &census_resolver,
                pending.iter().map(|p| (p.name.as_str(), &p.info)),
            );
            if !failures.is_empty() {
                let summary: Vec<String> = failures
                    .into_iter()
                    .map(|(module, missing)| {
                        format!("{module}: missing imports ({})", missing.join(", "))
                    })
                    .collect();
                bail!("{}; refusing to load", summary.join("; "));
            }
            let last_idx = pending.len().saturating_sub(1);
            for (idx, item) in pending.into_iter().enumerate() {
                let late = (idx == last_idx).then_some(first);
                // SAFETY: the loader maps where nothing is; the images stay mapped for the process.
                new.push(unsafe { map_bytes(item.name, &item.data, item.info, late)? });
            }
        } else {
            let image = unsafe { map_one(&path, Some(first))? };
            unsafe { map_imports(&image.info, dir, wanted, &mut seen, &mut new)? };
            new.push(image);
        }
        let resolver = MappedDlls { inner: first };
        let mut loaded = Vec::new();
        for dll in &new {
            // SAFETY: mapped at `image_base` as `info` describes, not yet protected.
            let bound = unsafe { resolve_imports(dll.image_base, &dll.info, &resolver, false)? };
            // SAFETY: bound and still writable; none of its code has run.
            unsafe { crate::teb_peb::add_image(dll.image_base as usize, &dll.info)? };
            // Recorded before DllMain below: mods (ViceHook) read their own
            // path in DllMain via GetModuleFileName and assume success.
            pengvin_win32::loader::register_module_path(
                dll.image_base as usize,
                path_of(&dll.name),
            );
            // SAFETY: bound and still writable; none of its code has run.
            unsafe { crate::console_insn::patch_image(dll.image_base as usize, &dll.info) };
            unsafe {
                crate::counter_polls::pace_if_asked(&dll.name, dll.image_base as usize, &dll.info)
            };
            apply_section_protections(dll.image_base, &dll.info, dll.header_size)?;
            loaded.push(LateDll { name: dll.name.clone(), base: dll.image_base as usize, bound });
        }
        for dll in new {
            let base = dll.image_base as usize;
            crate::teb_peb::run_module_tls_callbacks(base, crate::teb_peb::DLL_PROCESS_ATTACH);
            if dll.info.entry_rva != 0 {
                // SAFETY: the DLL's entry point, its imports bound; `reserved` null as for a DLL
                // loaded by `LoadLibrary`.
                let dll_main: extern "win64" fn(usize, u32, usize) -> i32 =
                    unsafe { std::mem::transmute(base + dll.info.entry_rva as usize) };
                if dll_main(base, crate::teb_peb::DLL_PROCESS_ATTACH, 0) == 0 {
                    pengvin_win32::thread::set_last_error(ERROR_DLL_INIT_FAILED);
                    bail!("{}'s DllMain refused DLL_PROCESS_ATTACH", dll.name);
                }
            }
            crate::teb_peb::module_attached(base);
            std::mem::forget(dll.reservation);
        }
        let base = loaded.last().map_or(0, |d| d.base);
        Ok(Some((base, loaded)))
    })
}

/// Forget a mapped image's loader registrations (PEB list and module table).
/// The reservation itself is released separately (`mem::release`).
pub(crate) fn forget_loaded(base: usize) {
    let _ = MAIN.compare_exchange(base, 0, Ordering::AcqRel, Ordering::Acquire);
    crate::teb_peb::forget_image(base);
    crate::seh::table::remove_base(base);
    pengvin_win32::loader::forget_module_path(base);
    MODULES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|m| m.base != base);
}

#[derive(Debug)]
struct Reservation(usize);

impl Drop for Reservation {
    fn drop(&mut self) {
        forget_loaded(self.0);
        let _ = mem::release(self.0);
    }
}

fn map_image_at_base(data: &[u8], info: &ImageInfo, pe: &PeFile64<'_>) -> Result<Reservation> {
    let preferred = info.image_base as usize;
    let size = info.size_of_image as usize;
    let reserved = size.next_multiple_of(IMAGE_GRANULARITY);

    let base = match mem::reserve(Place::At(preferred), reserved, IMAGE_GRANULARITY, Owner::Image) {
        Ok(b) => b,
        Err(_) => {
            let anywhere = Place::Within {
                lowest: 0x10000, // 64 KiB
                highest: 0x7FFFFFFF0000, // near 128 TiB
            };
            mem::reserve(anywhere, reserved, IMAGE_GRANULARITY, Owner::Image)
                .map_err(|why| anyhow::anyhow!("no free region for image: {why}"))?
        }
    };

    let reservation = Reservation(base);
    mem::commit(base, size, Access::ReadWrite)
        .map_err(|why| anyhow::anyhow!("failed to commit image at base {base:#x}: {why}"))?;

    let header_size = pe
        .nt_headers()
        .optional_header
        .size_of_headers
        .get(LE) as usize;
    let image = unsafe { std::slice::from_raw_parts_mut(base as *mut u8, size) };
    image.get_mut(..header_size).context("headers exceed the image")?
        .copy_from_slice(data.get(..header_size).context("truncated headers")?);
    for section in pe.sections() {
        let bytes = section.data().map_err(PeError::from)?;
        let header = section.pe_section();
        let start = header.virtual_address.get(LE) as usize;
        let count = bytes.len().min(header.virtual_size.get(LE) as usize);
        if count != 0 {
            image.get_mut(start..start + count).context("section exceeds the image")?
                .copy_from_slice(&bytes[..count]);
        }
    }
    Ok(reservation)
}

fn apply_section_protections(base: *mut u8, info: &ImageInfo, header_size: usize) -> Result<()> {
    let base_addr = base as usize;

    if header_size > 0 {
        let old = mem::protect(base_addr, header_size, Access::Read)
            .map_err(|why| anyhow::anyhow!("mem::protect failed for headers: {why}"))?;
        if old == Access::None {
            bail!("headers were not committed");
        }
    }

    for section in &info.sections {
        let section_va = base_addr + section.rva as usize;
        let size = section.virtual_size as usize;
        if size == 0 {
            continue;
        }

        let prot = match section.characteristics {
            c if c & 0x20000000 != 0 && c & 0x80000000 != 0 => Access::ReadWriteExecute, // EXECUTE | WRITE
            c if c & 0x20000000 != 0 => Access::ReadExecute, // EXECUTE
            c if c & 0x80000000 != 0 => Access::ReadWrite,   // WRITE
            _ => Access::Read,                                // READ-only
        };

        let old = mem::protect(section_va, size, prot)
            .map_err(|why| {
            anyhow::anyhow!("mem::protect failed for section {}: {why}", section.name)
        })?;

        if old == Access::None {
            bail!("section {} was not committed", section.name);
        }
    }

    Ok(())
}

fn apply_relocations(base: *mut u8, info: &ImageInfo, pe: &PeFile64<'_>) -> Result<()> {
    let delta = base as i64 - info.image_base as i64;
    if delta == 0 {
        return Ok(());
    }

    let reloc_dir = pe.data_directory(5).ok_or_else(|| anyhow::anyhow!("no base-relocation data directory"))?;

    let reloc_rva = reloc_dir.virtual_address.get(LE) as usize;
    let reloc_size = reloc_dir.size.get(LE) as usize;
    if reloc_rva == 0 || reloc_size == 0 {
        return Ok(());
    }

    let blocks = unsafe { std::slice::from_raw_parts(base.add(reloc_rva), reloc_size) }.to_vec();
    unsafe { relocate(base, &blocks, delta) };
    Ok(())
}

unsafe fn relocate(base: *mut u8, blocks: &[u8], delta: i64) {
    let mut offset = 0;
    while offset + 8 <= blocks.len() {
        let page_rva = u32::from_le_bytes([
            blocks[offset],
            blocks[offset + 1],
            blocks[offset + 2],
            blocks[offset + 3],
        ]) as usize;
        let block_size = u32::from_le_bytes([
            blocks[offset + 4],
            blocks[offset + 5],
            blocks[offset + 6],
            blocks[offset + 7],
        ]) as usize;
        offset += 8;

        if block_size < 8 {
            break;
        }

        let entry_count = (block_size - 8) / 2;
        for i in 0..entry_count {
            let entry_offset = offset + (i * 2);
            if entry_offset + 2 > blocks.len() {
                break;
            }
            let entry = u16::from_le_bytes([
                blocks[entry_offset],
                blocks[entry_offset + 1],
            ]);
            let reloc_type = entry >> 12;
            let reloc_rva = (entry & 0xFFF) as usize + page_rva;

            if reloc_type == 10 {
                let target_ptr = unsafe { base.add(reloc_rva) as *mut u64 };
                let orig = unsafe { target_ptr.read_unaligned() };
                unsafe { target_ptr.write_unaligned(orig.wrapping_add(delta as u64)) };
            }
        }

        offset += entry_count * 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dir64_relocations_land_on_unaligned_targets() {
        let mut image = [0u8; 32];
        image[3..11].copy_from_slice(&0x1_4000_1000u64.to_le_bytes());
        image[17..25].copy_from_slice(&0x1_4000_2000u64.to_le_bytes());
        let mut blocks = Vec::new();
        blocks.extend_from_slice(&0u32.to_le_bytes());
        blocks.extend_from_slice(&16u32.to_le_bytes());
        for entry in [(10u16 << 12) | 3, (10 << 12) | 17, 0, 0] {
            blocks.extend_from_slice(&entry.to_le_bytes());
        }
        unsafe { relocate(image.as_mut_ptr(), &blocks, 0x10_0000) };
        assert_eq!(u64::from_le_bytes(image[3..11].try_into().unwrap()), 0x1_4010_1000);
        assert_eq!(u64::from_le_bytes(image[17..25].try_into().unwrap()), 0x1_4010_2000);
        assert!(image[..3].iter().chain(&image[11..17]).chain(&image[25..]).all(|&b| b == 0));
    }
}
