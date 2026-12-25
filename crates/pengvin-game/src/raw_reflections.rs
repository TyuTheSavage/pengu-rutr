use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, Ordering};

use pengvin_loader::detour;

use crate::frame_rate::Patched;
use crate::resolution::{Site, commit, matches};

const FRAME: Site = Site {
    at: 0x22_aef9,
    what: "the reflections' check for a camera cut",
    bytes: &[
        0xe8, 0x62, 0x37, 0xe0, 0x01, 0x84, 0xc0, 0x75, 0x0d, 0x80, 0x3d, 0x2f, 0x31, 0x92, 0x06, 0x00, 0x0f, 0x84,
        0x03, 0x01, 0x00, 0x00,
    ],
};
const UPSCALE_READ: Site = Site {
    at: 0x4f9_42d0,
    what: "the reflections' upscale switch",
    bytes: &[0x8a, 0x05, 0x82, 0x9c, 0xbb, 0x01, 0xc3],
};
const FILTERS_READ: Site = Site {
    at: 0x52d_22f0,
    what: "the reflections' spatial filter count",
    bytes: &[0x83, 0x3d, 0x39, 0xbd, 0x87, 0x01, 0x00, 0x0f, 0x9f, 0xc0, 0x22, 0x05, 0x28, 0xbc, 0x87, 0x01, 0xc3],
};
const SCREEN_SPACE: Site = Site {
    at: 0x359_2869,
    what: "the opaque reflections' choice of screen space rays",
    bytes: &[
        0xc5, 0xfa, 0x10, 0x05, 0x4b, 0x90, 0x5b, 0x07, 0xc5, 0xf8, 0x2e, 0x05, 0x5f, 0x46, 0xa3, 0x02, 0x0f, 0x93,
        0xc0,
    ],
};

const CAMERA_CUT: usize = 0x202_e660;
const SCREEN_SPACE_AMOUNT: usize = 0xab4_b8bc;
const ONE: usize = 0x5fc_6ed8;
const UPSCALE: usize = 0x6b4_df58;
const FILTERS: usize = 0x6b4_e030;
const CUT: usize = 0x6b4_e038;
const GRIDS: [usize; 3] = [0x6b4_d780, 0x6b4_d880, 0x6b4_d980];
const LIGHTING_QUALITY: usize = 0x6b4_def4;
const QUALITIES: i32 = 4;
const QUALITY_STRIDE: usize = 0x100;
const HALF: [u8; 12] = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0];
const FULL: [u8; 12] = [0; 12];

pub type Begin = fn(bool) -> bool;

struct Title {
    base: usize,
    begin: Begin,
}

static TITLE: OnceLock<Title> = OnceLock::new();
static RAW: AtomicBool = AtomicBool::new(false);
static WHOLE: AtomicBool = AtomicBool::new(false);
static STOCK_FILTERS: AtomicI32 = AtomicI32::new(0);
static STOCK_UPSCALE: AtomicU8 = AtomicU8::new(0);

fn screen_space(base: usize) -> Vec<u8> {
    let mut code = vec![0x48, 0xb9];
    code.extend((RAW.as_ptr() as u64).to_le_bytes());
    code.extend([0x80, 0x39, 0x00, 0x74, 0x03, 0x31, 0xc0, 0xc3, 0x48, 0xb9]);
    code.extend(((base + SCREEN_SPACE_AMOUNT) as u64).to_le_bytes());
    code.extend([0xc5, 0xfa, 0x10, 0x01, 0x48, 0xb9]);
    code.extend(((base + ONE) as u64).to_le_bytes());
    code.extend([0xc5, 0xf8, 0x2e, 0x01, 0x0f, 0x93, 0xc0, 0xc3]);
    code
}

extern "win64" fn frame() -> u8 {
    let Some(title) = TITLE.get() else { return 1 };
    let whole = traces_whole(title.base);
    let raw = (title.begin)(whole);
    let regridded = WHOLE.swap(whole, Ordering::Relaxed) != whole;
    let changed = RAW.swap(raw, Ordering::Relaxed) != raw;
    unsafe {
        let upscale = AtomicU8::from_ptr((title.base + UPSCALE) as *mut u8);
        let filters = AtomicI32::from_ptr((title.base + FILTERS) as *mut i32);
        if whole {
            let stock = upscale.swap(0, Ordering::Relaxed);
            if stock != 0 {
                STOCK_UPSCALE.store(stock, Ordering::Relaxed);
            }
        } else if regridded {
            upscale.store(STOCK_UPSCALE.load(Ordering::Relaxed), Ordering::Relaxed);
        }
        if raw {
            let stock = filters.swap(0, Ordering::Relaxed);
            if stock != 0 {
                STOCK_FILTERS.store(stock, Ordering::Relaxed);
            }
        } else if changed {
            filters.store(STOCK_FILTERS.load(Ordering::Relaxed), Ordering::Relaxed);
        }
        if changed || regridded {
            AtomicU8::from_ptr((title.base + CUT) as *mut u8).store(1, Ordering::Relaxed);
        }
        let camera_cut: extern "win64" fn() -> u8 = std::mem::transmute(title.base + CAMERA_CUT);
        camera_cut()
    }
}

fn traces_whole(base: usize) -> bool {
    unsafe {
        let quality = AtomicI32::from_ptr((base + LIGHTING_QUALITY) as *mut i32).load(Ordering::Relaxed);
        let record = quality.clamp(0, QUALITIES - 1) as usize * QUALITY_STRIDE;
        ((base + GRIDS[0] + record) as *const [u8; 12]).read() == FULL
    }
}

pub fn full_grid() -> Option<bool> {
    let title = TITLE.get()?;
    Some(unsafe { ((title.base + GRIDS[0]) as *const [u8; 12]).read() } == FULL)
}

pub fn set_grid(full: bool) -> bool {
    let Some(title) = TITLE.get() else { return false };
    let grid = if full { &FULL } else { &HALF };
    commit(title.base, "reflection grid", GRIDS.map(|at| (at, &grid[..])))
}

/// # Safety
/// The image of `size` bytes at `base` stays mapped for the process and no thread runs its code yet.
pub unsafe fn install(base: usize, size: usize, full: bool, begin: Begin) -> bool {
    let code = [&FRAME, &UPSCALE_READ, &FILTERS_READ, &SCREEN_SPACE];
    let grids = GRIDS.map(|at| Site { at, what: "the reflections' half resolution", bytes: &HALF });
    if let Some(site) = code.into_iter().chain(&grids).find(|site| unsafe { matches(base, size, site) } != Patched::Done) {
        tracing::warn!(what = site.what, "raw reflections: the title's bytes differ, its own reflections stay");
        return false;
    }
    let (call, _) = FRAME.bytes.split_first_chunk::<5>().expect("a call");
    let placed = unsafe {
        detour::call_stub(base + SCREEN_SPACE.at, SCREEN_SPACE.bytes, &screen_space(base))
            .and_then(|()| detour::call_site(base + FRAME.at, call, frame as *const () as usize))
    };
    if let Err(why) = placed {
        tracing::warn!(%why, "raw reflections: not installed");
        return false;
    }
    TITLE.set(Title { base, begin }).is_ok() && (!full || set_grid(true))
}
