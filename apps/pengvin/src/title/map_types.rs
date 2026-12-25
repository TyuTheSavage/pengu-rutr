use pengvin_loader::detour::{DetourError, detour};
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicUsize, Ordering};

const FITS: usize = 0x96_2d70;
const FITS_ENTRY: usize = 15;
const FIND: usize = 0xb_f810;
const GLOBAL_INDEX: usize = 0x4d9_edb0;
const PLACED: usize = 0x540_67b0;
const RESERVE: usize = 0x98f_14d0;

const RESERVE_SIZE: usize = 0xc;
const RESERVE_USED: usize = 0x10;
const FIRST_INDEX: usize = 0x8;
const KEPT: usize = 0xdc;
const ADMITTED: usize = 0xe0;
const FULL: usize = 0xe4;
const TYPES: usize = 0x18;
const TYPE_COUNT: usize = 0x20;
const NAME: usize = 0x8;

const FITS_CODE: [u8; 117] = [
    0x56, 0x57, 0x48, 0x81, 0xec, 0xc8, 0x00, 0x00, 0x00, 0x8b, 0x81, 0xdc, 0x00, 0x00, 0x00, 0x85,
    0xc0, 0x74, 0x5e, 0x48, 0x89, 0xce, 0x8b, 0x49, 0x08, 0x48, 0x8d, 0x7c, 0x24, 0x2c, 0x41, 0x89,
    0xd0, 0x48, 0x89, 0xfa, 0xe8, 0x17, 0xc0, 0x43, 0x04, 0x8b, 0x17, 0x48, 0x8d, 0x7c, 0x24, 0x30,
    0x48, 0x89, 0xf9, 0xe8, 0x08, 0x3a, 0xaa, 0x04, 0x48, 0x8b, 0x47, 0x10, 0x0f, 0xb7, 0x78, 0x20,
    0xf0, 0x0f, 0xc1, 0xbe, 0xe0, 0x00, 0x00, 0x00, 0x03, 0x3d, 0xea, 0x2e, 0xd7, 0x06, 0x03, 0xbe,
    0xd8, 0x00, 0x00, 0x00, 0xe8, 0x27, 0x00, 0x00, 0x00, 0x39, 0xc7, 0x0f, 0x92, 0xc0, 0x72, 0x07,
    0xc6, 0x86, 0xe4, 0x00, 0x00, 0x00, 0x01, 0x48, 0x81, 0xc4, 0xc8, 0x00, 0x00, 0x00, 0x5f, 0x5e,
    0xc3, 0xb0, 0x01, 0xeb, 0xf2,
];
const FIND_CODE: [u8; 16] = [
    0x56, 0x57, 0x55, 0x53, 0x48, 0x85, 0xc9, 0x74, 0x4b, 0x44, 0x8b, 0x15, 0xb4, 0x64, 0x61, 0x07,
];

type Fits = unsafe extern "win64" fn(usize, u32) -> u8;
type Find = unsafe extern "win64" fn(u64, *mut u32, u8) -> usize;
type GlobalIndex = unsafe extern "win64" fn(u32, *mut u32, u32) -> *mut u32;
type Placed = unsafe extern "win64" fn(*mut [usize; 19], u32);

static BASE: AtomicUsize = AtomicUsize::new(0);
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

unsafe fn missing(base: usize, store: usize, file: u32) -> u32 {
    unsafe {
        let global_index: GlobalIndex = std::mem::transmute(base + GLOBAL_INDEX);
        let placed: Placed = std::mem::transmute(base + PLACED);
        let find: Find = std::mem::transmute(base + FIND);
        let mut index = 0;
        global_index(((store + FIRST_INDEX) as *const u32).read(), &mut index, file);
        let mut resource = [0; 19];
        placed(&mut resource, index);
        let contents = resource[2];
        let types = ((contents + TYPES) as *const *const usize).read();
        let count = ((contents + TYPE_COUNT) as *const u16).read();
        (0..usize::from(count))
            .filter(|&at| {
                let name = ((types.add(at).read() + NAME) as *const u64).read();
                find(name, std::ptr::null_mut(), 1) == 0
            })
            .count() as u32
    }
}

unsafe extern "win64" fn fits(store: usize, file: u32) -> u8 {
    unsafe {
        let kept = AtomicU32::from_ptr((store + KEPT) as *mut u32);
        let counted = kept.load(Ordering::Acquire) != 0;
        let original: Fits = std::mem::transmute(ORIGINAL.load(Ordering::Acquire));
        if original(store, file) == 0 {
            return 0;
        }
        if counted && kept.load(Ordering::Acquire) != 0 {
            return 1;
        }
        let base = BASE.load(Ordering::Relaxed);
        let new = missing(base, store, file);
        let admitted = AtomicU32::from_ptr((store + ADMITTED) as *mut u32);
        let before = admitted.fetch_add(new, Ordering::AcqRel);
        let reserve = ((base + RESERVE) as *const usize).read();
        let size = ((reserve + RESERVE_SIZE) as *const u32).read();
        let used = AtomicU32::from_ptr((reserve + RESERVE_USED) as *mut u32).load(Ordering::Acquire);
        if u64::from(used) + u64::from(before) + u64::from(new) <= u64::from(size) {
            return 1;
        }
        admitted.fetch_sub(new, Ordering::AcqRel);
        AtomicU8::from_ptr((store + FULL) as *mut u8).store(1, Ordering::Release);
        0
    }
}

pub(super) unsafe fn install(base: usize) -> Result<(), DetourError> {
    let holds = |at: usize, code: &[u8]| {
        (unsafe { std::slice::from_raw_parts((base + at) as *const u8, code.len()) }) == code
    };
    if !holds(FITS, &FITS_CODE) || !holds(FIND, &FIND_CODE) {
        tracing::warn!("map types: keeping the title's own limit, instructions differ");
        return Ok(());
    }
    BASE.store(base, Ordering::Relaxed);
    let hook = fits as *const () as usize;
    match unsafe { detour(base + FITS, &FITS_CODE[..FITS_ENTRY], &[], hook, &ORIGINAL) } {
        Err(DetourError::Write(at, error)) if error.written => Err(DetourError::Write(at, error)),
        Err(error) => {
            tracing::warn!(%error, "map types: keeping the title's own limit");
            Ok(())
        }
        Ok(()) => Ok(()),
    }
}
