//! Which of FSR 4's networks AMD's upscaler DLL runs (`display.fsr4_model`).
//!
//! The DLL registers one provider per network, all under the one version ("4.1.2"): FP8 for RDNA 4, INT8 for RDNA 3,
//! INT8 for RDNA 2 and Lite (INT8) for the RDNA 3.5 and Van Gogh APUs. Creating a context runs each provider's support
//! check in that order and takes the first that answers yes; the checks read the device's FP8 extensions and the AMD
//! family and revision `gdi32`'s `D3DKMTQueryAdapterInfo` reports. PengVIn finds the providers by their RTTI class
//! names and puts its own check in each one's vtable slot: Auto asks AMD's check, a chosen network answers yes only
//! for itself.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use serde::{Deserialize, Serialize};

/// `display.fsr4_model`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fsr4Model {
    /// AMD's own choice for the card.
    #[default]
    Auto,
    Fp8,
    Int8,
    /// The INT8 network as built for RDNA 2.
    Int8Rdna2,
    Lite,
}

pengvin_core::choices!(rows Fsr4Model {
    Fsr4Model::Auto => "Auto",
    Fsr4Model::Fp8 => "FP8",
    Fsr4Model::Int8 => "INT8",
    Fsr4Model::Int8Rdna2 => "INT8 (RDNA 2)",
    Fsr4Model::Lite => "Lite",
});

impl Fsr4Model {
    /// The name the performance overlay and logs give the network.
    pub fn short(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Fp8 => "fp8",
            Self::Int8 => "int8",
            Self::Int8Rdna2 => "int8_rdna2",
            Self::Lite => "lite",
        }
    }

    /// The menu's row for `self`: its place in `ALL`.
    pub fn row(self) -> i32 {
        self as i32
    }

    fn from_u8(v: u8) -> Self {
        Self::ALL.get(usize::from(v)).copied().unwrap_or_default()
    }
}

/// The providers' classes, in the order the DLL tries them.
const PROVIDERS: [(Fsr4Model, &[u8]); 4] = [
    (Fsr4Model::Fp8, b".?AVffxProvider_FSR4@@\0"),
    (Fsr4Model::Int8, b".?AVffxProvider_FSR4_Int8@@\0"),
    (Fsr4Model::Int8Rdna2, b".?AVffxProvider_FSR4_Int8_Navi2@@\0"),
    (Fsr4Model::Lite, b".?AVffxProvider_FSR4Lite_Int8@@\0"),
];

/// The support check's slot in each provider's vtable.
const CHECK_SLOT: usize = 2;

/// The choice and its generation in one word, so they are always read together: the generation (above the low byte)
/// counts the choices that changed the network, and a context made under an older one is made again.
static STATE: AtomicU32 = AtomicU32::new(Fsr4Model::Auto as u32);
static ORIGINAL: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static HOOKED: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// The choice (and its generation) a context being made on this thread holds for all four checks.
    static PINNED: Cell<Option<(Fsr4Model, u32)>> = const { Cell::new(None) };
    /// The first provider that answered yes while `PINNED` was set: the network that context runs.
    static SEEN: Cell<Option<Fsr4Model>> = const { Cell::new(None) };
}

/// Whether the loaded DLL's networks are PengVIn's to choose.
pub fn hooked() -> bool {
    HOOKED.load(Ordering::SeqCst)
}

fn unpack(word: u32) -> (Fsr4Model, u32) {
    (Fsr4Model::from_u8(word as u8), word >> 8)
}

/// The network the next upscaler context runs.
pub fn choose(model: Fsr4Model) {
    let _ = STATE.try_update(Ordering::SeqCst, Ordering::SeqCst, |word| {
        let (old, generation) = unpack(word);
        (old != model).then(|| (generation.wrapping_add(1) << 8) | model as u32)
    });
}

pub fn chosen() -> Fsr4Model {
    unpack(STATE.load(Ordering::SeqCst)).0
}

/// The generation of the current choice.
pub(super) fn generation() -> u32 {
    unpack(STATE.load(Ordering::SeqCst)).1
}

/// Runs `make`, which queries the DLL's versions and makes a context on this thread, under one choice for every
/// check those run.
pub(super) fn making<R>(make: impl FnOnce() -> R) -> R {
    PINNED.set(Some(unpack(STATE.load(Ordering::SeqCst))));
    SEEN.set(None);
    let made = make();
    PINNED.set(None);
    SEEN.set(None);
    made
}

/// Inside `making`: the generation of the choice it holds, and the network the DLL took so far (`None` before an
/// FSR 4 provider answered yes, or when the DLL is not hooked).
pub(super) fn made() -> (u32, Option<Fsr4Model>) {
    (PINNED.get().map_or_else(generation, |(_, generation)| generation), SEEN.get())
}

type Check = unsafe extern "win64" fn(this: usize, desc: usize) -> u8;

/// Whether the provider of `own` answers yes, given what was chosen and AMD's own answer.
fn answer(chosen: Fsr4Model, own: Fsr4Model, amd: impl FnOnce() -> bool) -> bool {
    match chosen {
        Fsr4Model::Auto => amd(),
        // FP8 needs the device's FP8 matrices: AMD's check says whether it has them.
        Fsr4Model::Fp8 => own == Fsr4Model::Fp8 && amd(),
        chosen => own == chosen,
    }
}

fn check(index: usize, this: usize, desc: usize) -> u8 {
    let own = PROVIDERS[index].0;
    let original = ORIGINAL[index].load(Ordering::SeqCst);
    // SAFETY: `original` is the DLL's own check, read from this slot before it was replaced.
    let amd = || original != 0 && unsafe { std::mem::transmute::<usize, Check>(original)(this, desc) } != 0;
    // Without a device the DLL only lists versions, and a DLL hooked only in part keeps its own choice.
    if desc == 0 || !hooked() {
        return u8::from(amd());
    }
    let pinned = PINNED.get().map(|(model, _)| model);
    let yes = answer(pinned.unwrap_or_else(chosen), own, amd);
    if yes && pinned.is_some() && SEEN.get().is_none() {
        SEEN.set(Some(own));
    }
    u8::from(yes)
}

unsafe extern "win64" fn check_fp8(this: usize, desc: usize) -> u8 {
    check(0, this, desc)
}
unsafe extern "win64" fn check_int8(this: usize, desc: usize) -> u8 {
    check(1, this, desc)
}
unsafe extern "win64" fn check_int8_rdna2(this: usize, desc: usize) -> u8 {
    check(2, this, desc)
}
unsafe extern "win64" fn check_lite(this: usize, desc: usize) -> u8 {
    check(3, this, desc)
}

const CHECKS: [Check; 4] = [check_fp8, check_int8, check_int8_rdna2, check_lite];

/// A section of the mapped image, by RVA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Section {
    rva: usize,
    size: usize,
}

fn u16_at(image: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(image.get(at..at + 2)?.try_into().ok()?))
}
fn u32_at(image: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(image.get(at..at + 4)?.try_into().ok()?))
}
fn u64_at(image: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(image.get(at..at + 8)?.try_into().ok()?))
}

/// The named section of a mapped PE image's headers.
fn section(image: &[u8], name: &[u8]) -> Option<Section> {
    let nt = u32_at(image, 0x3c)? as usize;
    let count = usize::from(u16_at(image, nt + 6)?);
    let optional = usize::from(u16_at(image, nt + 20)?);
    let table = nt + 24 + optional;
    (0..count).map(|i| table + i * 40).find_map(|at| {
        let raw = image.get(at..at + 8)?;
        let len = raw.iter().position(|&b| b == 0).unwrap_or(8);
        (&raw[..len] == name).then(|| Section {
            size: u32_at(image, at + 8).unwrap_or(0) as usize,
            rva: u32_at(image, at + 12).unwrap_or(0) as usize,
        })
    })
}

/// The RVA of the support check's slot in the vtable of the class named `class` (MSVC x64 RTTI): its type
/// descriptor's name, the complete object locator (signature 1, offset 0, its own RVA last) naming that descriptor in
/// `.rdata`, and the vtable after the locator's address there.
fn check_slot(image: &[u8], base: u64, rdata: Section, class: &[u8]) -> Option<usize> {
    let rdata_end = (rdata.rva + rdata.size).min(image.len());
    let names = image.windows(class.len()).enumerate().filter(|(_, w)| *w == class).map(|(at, _)| at);
    names.filter_map(|name| u32::try_from(name.checked_sub(0x10)?).ok()).find_map(|descriptor| {
        let locator = (rdata.rva..=rdata_end.checked_sub(0x18)?).step_by(4).find(|&at| {
            u32_at(image, at) == Some(1)
                && u32_at(image, at + 4) == Some(0)
                && u32_at(image, at + 0xc) == Some(descriptor)
                && u32_at(image, at + 0x14) == u32::try_from(at).ok()
        })?;
        let pointer = base + locator as u64;
        let meta = (rdata.rva..=rdata_end.checked_sub(8)?).step_by(8).find(|&at| u64_at(image, at) == Some(pointer))?;
        let slot = meta + 8 + CHECK_SLOT * 8;
        (slot + 8 <= rdata_end).then_some(slot)
    })
}

/// Puts PengVIn's checks in the DLL mapped at `base`, after its `DllMain` made the providers. A DLL without the
/// providers (another version) keeps its own choice, and says so.
///
/// # Safety
/// `base` is the upscaler DLL's mapped image, whose code runs on no other thread yet.
pub unsafe fn hook(base: usize) -> Result<(), String> {
    // SAFETY: the headers of the mapped image.
    let headers = unsafe { std::slice::from_raw_parts(base as *const u8, 0x1000) };
    let size = u32_at(headers, u32_at(headers, 0x3c).ok_or("no PE header")? as usize + 24 + 56)
        .ok_or("no image size")? as usize;
    // SAFETY: the whole image is mapped and readable.
    let image = unsafe { std::slice::from_raw_parts(base as *const u8, size) };
    let rdata = section(image, b".rdata").ok_or("no .rdata")?;
    let text = section(image, b".text").ok_or("no .text")?;
    let mut slots = [0usize; 4];
    for (i, (model, class)) in PROVIDERS.iter().enumerate() {
        slots[i] = check_slot(image, base as u64, rdata, class)
            .ok_or_else(|| format!("no {model:?} provider in the DLL"))?;
        let original = u64_at(image, slots[i]).unwrap_or(0) as usize;
        if !(base + text.rva..base + text.rva + text.size).contains(&original) {
            return Err(format!("the {model:?} provider's check is not code: {original:#x}"));
        }
    }
    for (i, slot) in slots.into_iter().enumerate() {
        let at = base + slot;
        // SAFETY: the vtable slot found above, in the DLL's read-only data; nothing calls it while it is written.
        unsafe {
            pengvin_linux::mem::patch(at, 8, |bytes| {
                ORIGINAL[i].store(usize::from_le_bytes(bytes.try_into().unwrap_or_default()), Ordering::SeqCst);
                bytes.copy_from_slice(&(CHECKS[i] as usize).to_le_bytes());
            })
        }
        .map_err(|e| format!("the {:?} provider's check could not be replaced: {e}", PROVIDERS[i].0))?;
    }
    HOOKED.store(true, Ordering::SeqCst);
    Ok(())
}
