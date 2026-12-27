//! Resolve native handlers once at launch by live `.text` discovery.
//!
//! Every callable handler must be located by the install-time scan (unique `mov rcx, id` in a
//! `.pdata` function of handler shape); on the pinned 1.0.2.1 build, catalog and profile entries
//! act as a cross-check (disagreements and scan misses are refused fail-closed).
pub(crate) use crate::native_catalog as catalog;

use std::cell::Cell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result, ensure};
use pengvin_mod::Utf8;
use serde::Deserialize;

use crate::script_hook;

/// PE `TimeDateStamp` of the title build 1.0.2.1 (`1794606036`).
const BUILD_1_0_2_1_TIMESTAMP: u32 = 0x6af7_83d4;

/// Maximum argument cells accepted by [`invoke`].
pub(super) const MAX_NATIVE_ARGS: usize = 32;
/// Maximum return cells accepted by [`invoke`].
pub(super) const MAX_NATIVE_RESULTS: usize = 16;

#[derive(Deserialize)]
struct Profile {
    schema: String,
    build: String,
    natives: Vec<Entry>,
}

#[derive(Deserialize)]
struct Entry {
    name: String,
    hash: String,
    rva: String,
}

#[derive(Default)]
pub(super) struct Registry {
    names: HashMap<String, u64>,
    handlers: HashMap<u64, usize>,
}

static REGISTRY: OnceLock<Registry> = OnceLock::new();

thread_local! {
    static IN_TICK: Cell<bool> = const { Cell::new(false) };
}

pub(super) fn during_tick(run: impl FnOnce()) {
    struct Scope;
    impl Drop for Scope {
        fn drop(&mut self) {
            IN_TICK.set(false);
        }
    }
    if !IN_TICK.replace(true) {
        let _scope = Scope;
        run();
    }
}

/// Runs `run` as on the script thread, also when already there (a watched native's callback).
pub(crate) fn as_script_thread<R>(run: impl FnOnce() -> R) -> R {
    struct Scope(bool);
    impl Drop for Scope {
        fn drop(&mut self) {
            IN_TICK.set(self.0);
        }
    }
    let _scope = Scope(IN_TICK.replace(true));
    run()
}

pub(super) extern "C" fn on_script_thread() -> bool {
    IN_TICK.get()
}

pub(crate) fn handler_for_hash(hash: u64) -> Option<usize> {
    if hash == 0 {
        return None;
    }
    REGISTRY.get()?.handlers.get(&hash).copied()
}

struct ImageLayout<'a> {
    base: usize,
    text: std::ops::Range<usize>,
    functions: &'a [(u32, u32)],
    cross_check_catalog: bool,
}

impl ImageLayout<'_> {
    fn is_exact_pdata_start(&self, rva: usize) -> bool {
        self.text.contains(&rva)
            && u32::try_from(rva).ok().is_some_and(|rva| {
                self.functions
                    .binary_search_by_key(&rva, |&(begin, _)| begin)
                    .is_ok()
            })
    }
}

impl Registry {
    fn from_discovered(base: usize, verified: &HashMap<u64, usize>) -> Self {
        let handlers = verified
            .iter()
            .filter(|&(&hash, _)| hash != 0)
            .map(|(&hash, &rva)| (hash, base + rva))
            .collect();
        Self {
            names: HashMap::new(),
            handlers,
        }
    }

    fn contains(&self, hash: u64) -> bool {
        hash != 0 && self.handlers.contains_key(&hash)
    }

    /// The name `lookup` maps to callable `hash`; the smallest when several alias it.
    fn name_of(&self, hash: u64) -> Option<&str> {
        if !self.contains(hash) {
            return None;
        }
        self.names
            .iter()
            .filter(|&(_, &h)| h == hash)
            .map(|(name, _)| name.as_str())
            .min()
    }

    fn lookup(&self, name: &str) -> Option<u64> {
        self.names.get(name).copied().or_else(|| {
            name.bytes()
                .any(|b| b.is_ascii_lowercase())
                .then(|| self.names.get(&name.to_ascii_uppercase()).copied())
                .flatten()
        })
    }

    fn bind(
        &mut self,
        base: usize,
        name: String,
        hash: u64,
        expected: usize,
        found: Option<usize>,
    ) {
        if hash != 0 && found == Some(expected) {
            self.handlers.insert(hash, base + expected);
            self.names.insert(name, hash);
        }
    }

    fn bind_verified(
        &mut self,
        layout: &ImageLayout<'_>,
        name: String,
        hash: u64,
        expected: usize,
        found: Option<usize>,
    ) -> bool {
        if hash == 0 {
            return false;
        }
        match found {
            Some(discovered) if discovered == expected && layout.is_exact_pdata_start(expected) => {
                self.bind(layout.base, name, hash, expected, Some(discovered));
                true
            }
            Some(_) => {
                // On the pinned catalog build, a catalog/scan RVA disagreement
                // refuses the handler fail-closed rather than guessing.
                if layout.cross_check_catalog {
                    self.handlers.remove(&hash);
                }
                false
            }
            // Fail closed on scan miss: never call a catalog RVA without a live scan hit.
            None => false,
        }
    }

    fn populate(
        layout: &ImageLayout<'_>,
        verified: &HashMap<u64, usize>,
        catalog_entries: &[(&str, u64, u32)],
        extra_entries: Vec<(String, u64, usize)>,
    ) -> Self {
        let mut registry = Self::from_discovered(layout.base, verified);
        for &(name, hash, rva) in catalog_entries {
            registry.bind_verified(
                layout,
                name.to_owned(),
                hash,
                rva as usize,
                verified.get(&hash).copied(),
            );
        }
        for (name, hash, rva) in extra_entries {
            registry.bind_verified(layout, name, hash, rva, verified.get(&hash).copied());
        }
        registry
    }

    fn candidates(profile: Option<Profile>) -> Result<Vec<(String, u64, usize)>> {
        let mut candidates: Vec<_> = script_hook::known_natives()
            .map(|(name, hash, rva)| (name.to_owned(), hash, rva))
            .collect();
        if let Some(profile) = profile {
            ensure!(
                profile.schema == "vise.native_map.v1" && profile.build == "1.0.2.1",
                "incompatible native profile map"
            );
            let mut names = std::collections::HashSet::new();
            for entry in profile.natives {
                ensure!(
                    entry.name.contains("::") && names.insert(entry.name.clone()),
                    "invalid or duplicate native profile entry {}",
                    entry.name
                );
                let number = |s: &str| {
                    let hex = s
                        .strip_prefix("0x")
                        .or_else(|| s.strip_prefix("0X"))
                        .unwrap_or(s);
                    u64::from_str_radix(hex, 16)
                };
                candidates.push((
                    entry.name,
                    number(&entry.hash)?,
                    number(&entry.rva)? as usize,
                ));
            }
        }
        Ok(candidates)
    }
}

fn find_profile_path(root: &Path) -> Result<Option<PathBuf>> {
    for rel in [
        "vise/profiles/natives.1.0.2.1.json",
        "profiles/natives.1.0.2.1.json",
        "natives.1.0.2.1.json",
    ] {
        let path = root.join(rel);
        if path.try_exists()? {
            return Ok(Some(path));
        }
    }
    Ok(None)
}

/// # Safety
/// Called serially while the title image and its section headers are mapped.
unsafe fn build_registry(
    root: &Path,
    base: usize,
    info: &pengvin_pe::ImageInfo,
) -> Result<Registry> {
    // SAFETY: forwarded under the caller's contract.
    unsafe { build_registry_with_catalog(root, base, info, catalog::NATIVES) }
}

/// # Safety
/// Called serially while the title image and its section headers are mapped.
unsafe fn build_registry_with_catalog(
    root: &Path,
    base: usize,
    info: &pengvin_pe::ImageInfo,
    catalog_entries: &[(&str, u64, u32)],
) -> Result<Registry> {
    let section = |name: &str| info.sections.iter().find(|s| s.name == name);
    let text = section(".text").context("missing .text")?;
    let pdata = section(".pdata").context("missing .pdata")?;
    let range = text.rva as usize..text.rva as usize + text.virtual_size as usize;
    ensure!(
        range.end <= info.size_of_image as usize
            && pdata.rva as usize + pdata.virtual_size as usize <= info.size_of_image as usize,
        "invalid title sections"
    );
    let is_build_1_0_2_1 = info.timestamp == BUILD_1_0_2_1_TIMESTAMP;
    let extra_entries = if is_build_1_0_2_1 {
        let profile = match find_profile_path(root)? {
            Some(path) => Some(
                serde_json::from_slice(&std::fs::read(&path)?)
                    .with_context(|| path.display().to_string())?,
            ),
            None => None,
        };
        Registry::candidates(profile)?
    } else {
        Vec::new()
    };
    let functions = script_hook::functions(base, pdata);
    // SAFETY: the loader has mapped the headers and code through the end of `.text`.
    let image = unsafe { std::slice::from_raw_parts(base as *const u8, range.end) };
    let verified = script_hook::discover_all_handlers(image, range.clone(), &functions);
    let layout = ImageLayout {
        base,
        text: range,
        functions: &functions,
        cross_check_catalog: is_build_1_0_2_1,
    };
    let registry = Registry::populate(&layout, &verified, catalog_entries, extra_entries);
    ensure!(
        !registry.handlers.is_empty(),
        "no verified script natives for this build"
    );
    Ok(registry)
}

/// # Safety
/// Called serially while the title image and its section headers are mapped.
pub(super) unsafe fn prepare(root: &Path, base: usize, info: &pengvin_pe::ImageInfo) -> Result<()> {
    if REGISTRY.get().is_some() {
        return Ok(());
    }
    // SAFETY: forwarded under the caller's contract.
    let registry = unsafe { build_registry(root, base, info)? };
    let _ = REGISTRY.set(registry);
    Ok(())
}

fn count_in(registry: Option<&Registry>) -> usize {
    registry.map_or(0, |r| r.handlers.len())
}

pub(super) fn count() -> usize {
    count_in(REGISTRY.get())
}

pub(super) fn name_of(hash: u64) -> Option<&'static str> {
    REGISTRY.get()?.name_of(hash)
}

pub(super) extern "C" fn exists(hash: u64) -> bool {
    hash != 0 && REGISTRY.get().is_some_and(|r| r.contains(hash))
}

unsafe fn resolve_in(registry: Option<&Registry>, name: Utf8) -> u64 {
    // SAFETY: caller lends the UTF-8 byte view for this synchronous lookup.
    let Some(name) = (unsafe { name.text(1024) }) else {
        return 0;
    };
    if name.is_empty() {
        return 0;
    }
    registry.and_then(|r| r.lookup(name)).unwrap_or(0)
}

unsafe fn call_in(
    registry: Option<&Registry>,
    hash: u64,
    args: &[u64],
) -> Option<[u64; MAX_NATIVE_RESULTS]> {
    if !on_script_thread() || hash == 0 || args.len() > MAX_NATIVE_ARGS {
        return None;
    }
    let address = *registry?.handlers.get(&hash)?;
    // SAFETY: checked script thread, arg bound, and verified handler address; guarded against faults.
    unsafe { script_hook::mod_call_16_guarded(hash, address, args) }.ok()
}

/// Calls the native `hash` for PengVIn itself; none off the script thread, for one that is not there
/// or when it faults.
pub(crate) fn call(hash: u64, args: &[u64]) -> Option<[u64; MAX_NATIVE_RESULTS]> {
    // SAFETY: forwarded against the published global registry.
    unsafe { call_in(REGISTRY.get(), hash, args) }
}

unsafe fn invoke_in(
    registry: Option<&Registry>,
    hash: u64,
    args: *const u64,
    arg_count: usize,
    results: *mut u64,
    result_cap: usize,
) -> bool {
    if arg_count > MAX_NATIVE_ARGS
        || result_cap > MAX_NATIVE_RESULTS
        || (arg_count != 0 && (args.is_null() || !args.is_aligned()))
        || (result_cap != 0 && (results.is_null() || !results.is_aligned()))
    {
        return false;
    }
    let arg_slice = if arg_count == 0 {
        &[]
    } else {
        // SAFETY: caller lends `arg_count` readable argument cells for this synchronous call.
        unsafe { std::slice::from_raw_parts(args, arg_count) }
    };
    let Some(output) = (unsafe { call_in(registry, hash, arg_slice) }) else {
        return false;
    };
    if result_cap > 0 {
        // SAFETY: caller lends `result_cap <= MAX_NATIVE_RESULTS` writable result cells.
        unsafe {
            std::ptr::copy_nonoverlapping(output.as_ptr(), results, result_cap);
        }
    }
    true
}

/// Invokes a verified title script native on the script thread (up to 32 args, up to 16 results).
///
/// # Safety
/// Must be called on the script thread with valid readable `args` (when `arg_count > 0`) and
/// writable `results` (when `result_cap > 0`).
pub(super) unsafe extern "C" fn invoke(
    hash: u64,
    args: *const u64,
    arg_count: usize,
    results: *mut u64,
    result_cap: usize,
) -> bool {
    super::fibers::leave_if_ending();
    // SAFETY: forwarded against the published global registry.
    unsafe { invoke_in(REGISTRY.get(), hash, args, arg_count, results, result_cap) }
}

pub(super) unsafe extern "C" fn resolve_ffi(name: Utf8) -> u64 {
    // SAFETY: forwarded under the FFI caller's contract.
    unsafe { resolve_in(REGISTRY.get(), name) }
}

pub(super) extern "C" fn script_thread_ffi() -> usize {
    crate::script_hook::current_script_thread()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_scanned_handler_bytes(hash: u64) -> Vec<u8> {
        let mut handler = vec![
            0x56, 0x57, 0x48, 0x83, 0xEC, 0x38, 0x83, 0x79, 0x10, 0x00, 0x48, 0x89, 0xCE, 0x78, 0,
        ];
        handler.extend([0x90u8; 8]);
        handler.extend([0x48, 0x83, 0xC4, 0x38, 0x5F, 0x5E, 0xC3]);
        handler[14] = (handler.len() - 15) as u8;
        handler.extend([0x48, 0x8B, 0x06, 0x48, 0xB9]);
        handler.extend(hash.to_le_bytes());
        handler.extend([0x48, 0x89, 0x08, 0xEB, 0x00]);
        handler
    }

    fn make_synthetic_image(
        timestamp: u32,
        text_rva: u32,
        text_size: u32,
        pdata_rva: u32,
        pdata_entries: &[(u32, u32)],
        size_of_image: u32,
    ) -> (Vec<u32>, pengvin_pe::ImageInfo) {
        let mut words = vec![0u32; (size_of_image as usize).div_ceil(4)];
        let pdata_word_base = (pdata_rva as usize) / 4;
        for (i, &(begin, end)) in pdata_entries.iter().enumerate() {
            words[pdata_word_base + i * 3] = begin;
            words[pdata_word_base + i * 3 + 1] = end;
            words[pdata_word_base + i * 3 + 2] = pdata_rva + 0x100;
        }
        let info = pengvin_pe::ImageInfo {
            machine: 0x8664,
            characteristics: 0,
            timestamp,
            subsystem: 0,
            dll_characteristics: 0,
            image_base: 0x1_4000_0000,
            size_of_image,
            entry_rva: text_rva,
            stack_reserve: 0,
            stack_commit: 0,
            sections: vec![
                pengvin_pe::SectionInfo {
                    name: ".text".to_owned(),
                    rva: text_rva,
                    virtual_size: text_size,
                    file_offset: 0,
                    file_size: 0,
                    characteristics: 0,
                },
                pengvin_pe::SectionInfo {
                    name: ".pdata".to_owned(),
                    rva: pdata_rva,
                    virtual_size: (pdata_entries.len() * 12) as u32,
                    file_offset: 0,
                    file_size: 0,
                    characteristics: 0,
                },
            ],
            imports: Vec::new(),
            delay_imports: Vec::new(),
            exports: Vec::new(),
            tls: None,
            has_relocations: false,
            has_exception_table: true,
            has_load_config: false,
            codeview: None,
        };
        (words, info)
    }

    fn write_image_bytes(words: &mut [u32], rva: usize, bytes: &[u8]) {
        // SAFETY: `words` owns `words.len() * 4` writable bytes.
        let raw = unsafe {
            std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), words.len() * 4)
        };
        raw[rva..rva + bytes.len()].copy_from_slice(bytes);
    }

    #[test]
    fn build_1_0_2_1_resolution_fails_closed_on_scan_miss_and_catalog_mismatch() {
        let base = 0x10_0000;
        let functions = [(0x0040u32, 0x0090u32), (0x00A0, 0x00E0), (0x0240, 0x0280)];
        let layout = ImageLayout {
            base,
            text: 0x0040..0x0100,
            functions: &functions,
            cross_check_catalog: true,
        };
        let verified = HashMap::from([
            (0x1001u64, 0x0040usize),
            (0x1002u64, 0x0040usize),
            (0x1099u64, 0x00A0usize),
        ]);
        let test_catalog: &[(&str, u64, u32)] = &[
            ("CAT::SCANNED_MATCH", 0x1001, 0x0040),
            ("CAT::SCANNED_MISMATCH", 0x1002, 0x00A0),
            ("CAT::SCAN_MISS", 0x1003, 0x00A0),
            ("CAT::MID_FUNCTION", 0x1004, 0x00B0),
            ("CAT::OUTSIDE_TEXT", 0x1005, 0x0240),
            ("CAT::ZERO_HASH", 0, 0x00A0),
        ];

        let registry = Registry::populate(&layout, &verified, test_catalog, Vec::new());

        let cases = [
            (
                "scanned_match",
                "CAT::SCANNED_MATCH",
                0x1001,
                Some(0x1001),
                Some(base + 0x0040),
            ),
            (
                "scanned_mismatch",
                "CAT::SCANNED_MISMATCH",
                0x1002,
                None,
                None,
            ),
            ("scan_miss", "CAT::SCAN_MISS", 0x1003, None, None),
            ("mid_function", "CAT::MID_FUNCTION", 0x1004, None, None),
            ("outside_text", "CAT::OUTSIDE_TEXT", 0x1005, None, None),
            ("zero_hash", "CAT::ZERO_HASH", 0, None, None),
        ];
        for (label, name, hash, want_lookup, want_handler) in cases {
            assert_eq!(registry.lookup(name), want_lookup, "lookup case {label}");
            assert_eq!(
                registry.handlers.get(&hash).copied(),
                want_handler,
                "handler case {label}"
            );
        }
        assert_eq!(registry.handlers.get(&0x1099).copied(), Some(base + 0x00A0));

        // End-to-end through `build_registry_with_catalog` with a build 1.0.2.1 PE image.
        let scanned_hash = 0xAA00_0000_0000_0001u64;
        let scan_miss_hash = 0xAA00_0000_0000_0002u64;
        let scanned_bytes = make_scanned_handler_bytes(scanned_hash);
        let (mut words, info) = make_synthetic_image(
            BUILD_1_0_2_1_TIMESTAMP,
            0x40,
            0xC0,
            0x200,
            &[(0x40, 0x40 + scanned_bytes.len() as u32), (0xA0, 0xC0)],
            0x400,
        );
        write_image_bytes(&mut words, 0x40, &scanned_bytes);
        write_image_bytes(&mut words, 0xA0, &[0xC3]);

        let dir = tempfile::tempdir().unwrap();
        let img_base = words.as_ptr() as usize;
        let mini_catalog: &[(&str, u64, u32)] = &[
            ("END2END::SCANNED", scanned_hash, 0x40),
            ("END2END::UNSCANNED", scan_miss_hash, 0xA0),
            ("END2END::MID", 0xAA00_0000_0000_0003, 0xA4),
        ];
        let reg = unsafe { build_registry_with_catalog(dir.path(), img_base, &info, mini_catalog) }
            .unwrap();
        assert_eq!(reg.lookup("END2END::SCANNED"), Some(scanned_hash));
        assert_eq!(reg.handlers.get(&scanned_hash), Some(&(img_base + 0x40)));
        assert_eq!(reg.lookup("END2END::UNSCANNED"), None);
        assert!(!reg.contains(scan_miss_hash));
        assert_eq!(reg.lookup("END2END::MID"), None);
        assert!(!reg.contains(0xAA00_0000_0000_0003));
    }
}
