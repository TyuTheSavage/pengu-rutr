use std::ffi::{CStr, c_char};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use ash::vk::CuModuleCreateInfoNVX;
use sha2::{Digest, Sha256};

use super::ffi::{
    PFN_vkGetDeviceProcAddr, PFN_vkGetInstanceProcAddr, PFN_vkVoidFunction, VkDevice, VkInstance, VkResult, load_device_fn,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture {
    Turing,
    Ampere,
    Ada,
    Blackwell,
}

impl Architecture {
    pub fn of_device(device: u32) -> Option<Self> {
        Some(match device {
            0x1e00..=0x1fff | 0x2180..=0x21ff => Self::Turing,
            0x2200..=0x25ff => Self::Ampere,
            0x2680..=0x28ff => Self::Ada,
            0x2b80..=0x2fff => Self::Blackwell,
            _ => return None,
        })
    }

    pub fn of_nvk(device_name: &str) -> Option<Self> {
        let (_, chip) = device_name.rsplit_once("NVK ")?;
        [("TU", Self::Turing), ("GA", Self::Ampere), ("AD", Self::Ada), ("GB", Self::Blackwell)]
            .into_iter()
            .find_map(|(family, architecture)| chip.starts_with(family).then_some(architecture))
    }

    pub fn nvml(self) -> u32 {
        match self {
            Self::Turing => 6,
            Self::Ampere => 7,
            Self::Ada => 8,
            Self::Blackwell => 10,
        }
    }

    pub fn sm(self) -> u32 {
        match self {
            Self::Turing => 75,
            Self::Ampere => 86,
            Self::Ada => 89,
            Self::Blackwell => 120,
        }
    }

    pub fn series(self) -> &'static str {
        match self {
            Self::Turing => "RTX 20",
            Self::Ampere => "RTX 30",
            Self::Ada => "RTX 40",
            Self::Blackwell => "RTX 50",
        }
    }
}

/// The chip of a PCI device ID, by the name its firmware folder has. NVIDIA numbers the cards of a chip in blocks of 128.
pub fn chip_of_device(device: u32) -> Option<&'static str> {
    Some(match device {
        0x1e00..=0x1e7f => "tu102",
        0x1e80..=0x1eff => "tu104",
        0x1f00..=0x1f7f => "tu106",
        0x1f80..=0x1fff => "tu117",
        0x2180..=0x21ff => "tu116",
        0x2200..=0x227f => "ga102",
        0x2400..=0x247f => "ga103",
        0x2480..=0x24ff => "ga104",
        0x2500..=0x257f => "ga106",
        0x2580..=0x25ff => "ga107",
        0x2680..=0x26ff => "ad102",
        0x2700..=0x277f => "ad103",
        0x2780..=0x27ff => "ad104",
        0x2800..=0x287f => "ad106",
        0x2880..=0x28ff => "ad107",
        0x2b80..=0x2bff => "gb202",
        0x2c00..=0x2c7f => "gb203",
        0x2d00..=0x2d7f => "gb206",
        0x2d80..=0x2dff => "gb207",
        0x2f00..=0x2f7f => "gb205",
        _ => return None,
    })
}

const MAGIC: [u8; 4] = [0x50, 0xed, 0x55, 0xba];
const HEADER: usize = 16;
const OBJECT: usize = 64;
const SOURCE: u16 = 1;
const COMPILED: u16 = 2;
const LZ4: u64 = 1 << 13;
const ZSTD: u64 = 1 << 15;

fn word<const N: usize>(data: &[u8], at: usize) -> Option<[u8; N]> {
    data.get(at..at.checked_add(N)?)?.try_into().ok()
}

fn u32_at(data: &[u8], at: usize) -> Option<u32> {
    word(data, at).map(u32::from_le_bytes)
}

fn size_at(data: &[u8], at: usize) -> Option<usize> {
    word(data, at).map(u64::from_le_bytes)?.try_into().ok()
}

struct Object<'a> {
    kind: u16,
    sm: u32,
    flags: u64,
    packed: usize,
    unpacked: usize,
    payload: &'a [u8],
}

pub enum Source {
    Text(Vec<u8>),
    Zstd(Vec<u8>, usize),
}

#[derive(Clone, Copy)]
pub struct Fatbin<'a>(&'a [u8]);

impl<'a> Fatbin<'a> {
    pub fn read(data: &'a [u8]) -> Option<Self> {
        let shaped = data.starts_with(&MAGIC) && word(data, 6).map(u16::from_le_bytes)? as usize == HEADER;
        shaped.then_some(())?;
        data.get(..size_at(data, 8)?.checked_add(HEADER)?).map(Self)
    }

    pub fn all(library: &'a [u8]) -> impl Iterator<Item = Self> {
        let mut at = 0;
        std::iter::from_fn(move || {
            loop {
                at += library.get(at..)?.windows(MAGIC.len()).position(|word| word == MAGIC)?;
                match Self::read(&library[at..]) {
                    Some(fatbin) => {
                        at += fatbin.0.len();
                        return Some(fatbin);
                    }
                    None => at += MAGIC.len(),
                }
            }
        })
    }

    pub fn name(self) -> String {
        Sha256::digest(self.0)[..12].iter().map(|byte| format!("{byte:02x}")).collect()
    }

    fn objects(self) -> impl Iterator<Item = Object<'a>> {
        let mut at = HEADER;
        std::iter::from_fn(move || {
            let data = self.0.get(at..).filter(|rest| rest.len() >= OBJECT)?;
            let header = u32_at(data, 4)? as usize;
            let size = size_at(data, 8)?;
            let payload = data.get(header..header.checked_add(size)?)?;
            at += header + size;
            Some(Object {
                kind: word(data, 0).map(u16::from_le_bytes)?,
                sm: u32_at(data, 28)?,
                flags: word(data, 40).map(u64::from_le_bytes)?,
                packed: u32_at(data, 16)? as usize,
                unpacked: size_at(data, 56)?,
                payload,
            })
        })
    }

    pub fn runs_on(self, sm: u32) -> bool {
        self.objects().any(|object| object.kind == COMPILED && object.sm == sm)
    }

    pub fn source(self, sm: u32) -> Option<(Source, u32)> {
        let sources = || self.objects().filter(|object| object.kind == SOURCE);
        let object = sources()
            .filter(|object| object.sm <= sm)
            .max_by_key(|object| object.sm)
            .or_else(|| sources().min_by_key(|object| object.sm))?;
        let packed = match object.packed {
            0 => object.payload,
            size => object.payload.get(..size)?,
        };
        let source = if object.flags & LZ4 != 0 {
            Source::Text(unpack(packed, object.unpacked)?)
        } else if object.flags & ZSTD != 0 {
            Source::Zstd(packed.to_vec(), object.unpacked)
        } else {
            Source::Text(packed.to_vec())
        };
        Some((source, object.sm))
    }
}

fn unpack(from: &[u8], size: usize) -> Option<Vec<u8>> {
    fn run(from: &[u8], at: &mut usize, short: u8) -> Option<usize> {
        let mut length = usize::from(short);
        if short == 15 {
            loop {
                let more = *from.get(*at)?;
                *at += 1;
                length += usize::from(more);
                if more != u8::MAX {
                    break;
                }
            }
        }
        Some(length)
    }
    let mut out = Vec::with_capacity(size);
    let mut at = 0;
    while out.len() < size {
        let token = *from.get(at)?;
        at += 1;
        let literals = run(from, &mut at, token >> 4)?;
        out.extend_from_slice(from.get(at..at.checked_add(literals)?)?);
        at += literals;
        if out.len() >= size {
            break;
        }
        let back = usize::from(word(from, at).map(u16::from_le_bytes)?);
        at += 2;
        let length = run(from, &mut at, token & 15)? + 4;
        let start = out.len().checked_sub(back).filter(|_| back != 0)?;
        for at in start..start + length {
            out.push(out[at]);
        }
    }
    (out.len() == size).then_some(out)
}

pub fn compiled_in(folder: &Path, architecture: Architecture) -> PathBuf {
    folder.join("kernels").join(format!("sm{}", architecture.sm()))
}

pub fn compiled_name(fatbin: &str) -> String {
    format!("{fatbin}.cubin")
}

struct Driver {
    instance: PFN_vkGetInstanceProcAddr,
    device: PFN_vkGetDeviceProcAddr,
    architecture: Architecture,
}

type CreateModule =
    unsafe extern "system" fn(VkDevice, *const CuModuleCreateInfoNVX<'static>, *const std::ffi::c_void, *mut u64) -> VkResult;

static DRIVER: OnceLock<Driver> = OnceLock::new();
static CREATE_MODULE: AtomicUsize = AtomicUsize::new(0);

pub(super) type Lookup = (PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr);

pub(super) fn through_nvk((instance, device): Lookup, made: VkDevice, device_name: &str) -> Result<Lookup, String> {
    type Version = unsafe extern "system" fn(VkDevice) -> u32;
    if unsafe { load_device_fn::<Version>(device, made, c"vkGetNvkCudaVersionPENGVIN") }.is_none() {
        return Err("it needs a newer NVK. Run pengvin setup mesa".into());
    }
    let architecture = Architecture::of_nvk(device_name).ok_or_else(|| format!("{device_name} has no DLSS kernels"))?;
    DRIVER.get_or_init(|| Driver { instance, device, architecture });
    Ok((instance_proc, device_proc))
}

unsafe extern "system" fn instance_proc(instance: VkInstance, name: *const c_char) -> Option<PFN_vkVoidFunction> {
    ours(name, unsafe { (DRIVER.get()?.instance)(instance, name) })
}

unsafe extern "system" fn device_proc(device: VkDevice, name: *const c_char) -> Option<PFN_vkVoidFunction> {
    ours(name, unsafe { (DRIVER.get()?.device)(device, name) })
}

fn ours(name: *const c_char, found: Option<PFN_vkVoidFunction>) -> Option<PFN_vkVoidFunction> {
    let found = found?;
    let replaced = match unsafe { CStr::from_ptr(name) }.to_bytes() {
        b"vkGetInstanceProcAddr" => instance_proc as *const (),
        b"vkGetDeviceProcAddr" => device_proc as *const (),
        b"vkCreateCuModuleNVX" => {
            CREATE_MODULE.store(found as usize, Ordering::Release);
            create_module as *const ()
        }
        _ => return Some(found),
    };
    Some(unsafe { std::mem::transmute::<*const (), PFN_vkVoidFunction>(replaced) })
}

unsafe extern "system" fn create_module(
    device: VkDevice,
    info: *const CuModuleCreateInfoNVX<'static>,
    allocator: *const std::ffi::c_void,
    module: *mut u64,
) -> VkResult {
    let create = unsafe { std::mem::transmute::<usize, CreateModule>(CREATE_MODULE.load(Ordering::Acquire)) };
    let mut asked = unsafe { info.read() };
    let compiled = unsafe { std::slice::from_raw_parts(asked.p_data.cast::<u8>(), asked.data_size) };
    let compiled = Fatbin::read(compiled).and_then(compiled_for_this_card);
    if let Some(kernel) = &compiled {
        asked.data_size = kernel.len();
        asked.p_data = kernel.as_ptr().cast();
    }
    unsafe { create(device, &asked, allocator, module) }
}

fn compiled_for_this_card(fatbin: Fatbin<'_>) -> Option<Vec<u8>> {
    let architecture = DRIVER.get()?.architecture;
    if fatbin.runs_on(architecture.sm()) {
        return None;
    }
    let settings = crate::settings::settings();
    let folders = [settings.ngx.as_ref().map(|libraries| &libraries.folder), settings.dlssg.as_ref().map(|asked| &asked.folder)];
    let name = fatbin.name();
    let found = folders
        .into_iter()
        .flatten()
        .find_map(|folder| std::fs::read(compiled_in(folder, architecture).join(compiled_name(&name))).ok());
    if found.is_none() {
        if folders.into_iter().flatten().any(|folder| has_compiled_kernels(folder, architecture)) {
            tracing::debug!(name, card = architecture.series(), "NVIDIA ships this DLSS kernel without code for the card");
        } else {
            tracing::warn!(name, card = architecture.series(), "NVIDIA ships this DLSS kernel without code for the card. Run pengvin setup");
        }
    }
    found
}

fn has_compiled_kernels(folder: &Path, architecture: Architecture) -> bool {
    std::fs::read_dir(compiled_in(folder, architecture)).is_ok_and(|entries| {
        entries.flatten().any(|entry| entry.file_name().to_string_lossy().ends_with(".txt"))
    })
}
