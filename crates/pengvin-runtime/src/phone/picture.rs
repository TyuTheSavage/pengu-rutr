//! Pictures of PengVIn's own for the phone: an app's icon becomes a texture the title's picture
//! store holds under the app's key, and the three places the title asks about a picture answer for
//! those keys. The title 1.0.2.1 only, every function checked by its bytes.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use pengvin_loader::title_read;

use super::title::{self, Code, Fault, Title};

const STORE: usize = 0xAB4_2E88;
const STORE_VTABLE: usize = 0x61C_F7C0;
const CREATE_TEXTURE: usize = 0x34_BEB0;
const MAKE_DICTIONARY: usize = 0x1D5_A370;
const ADD_TEXTURE: usize = 0x5C0_61F0;
const REGISTER_DICTIONARY: usize = 0x1D5_A3E0;
const KEY_EXISTS: usize = 0x1D5_A310;
const RELEASE_TEXTURE: usize = 0x4FB_0380;
const ALLOCATE: usize = 0x4F9_7130;
const STORE_LOOKUP: usize = 0x1A2_FED0;
/// Where the title turns an asset key into a picture, whether one is ready, and its size.
const ASSET: usize = 0x403_7A10;
const READY: usize = 0x13B_8A20;
const SIZE: usize = 0x15B_E960;

const FUNCTIONS: [Code; 14] = [
    (
        "texture create",
        CREATE_TEXTURE,
        &[
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83,
            0xEC, 0x68,
        ],
    ),
    (
        "dictionary",
        MAKE_DICTIONARY,
        &[0x56, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xCE, 0xE8],
    ),
    (
        "dictionary arrays",
        MAKE_DICTIONARY + 0x2E,
        &[
            0x48, 0x89, 0x46, 0x20, 0x89, 0x46, 0x28, 0x48, 0x89, 0x46, 0x30, 0x89, 0x46, 0x38,
        ],
    ),
    (
        "texture add",
        ADD_TEXTURE,
        &[
            0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30, 0x48, 0x89, 0xCF, 0x89, 0x54, 0x24, 0x24,
            0x4C, 0x89, 0xC6, 0x48, 0x83, 0xC1, 0x20, 0x31, 0xDB, 0x0F, 0xB7, 0x47, 0x28,
        ],
    ),
    (
        "texture array",
        ADD_TEXTURE + 0x2B,
        &[
            0x48, 0x83, 0xC7, 0x30, 0x4C, 0x8D, 0x44, 0x24, 0x28, 0x89, 0xDA, 0x48, 0x89, 0xF9,
            0x49, 0x89, 0x30,
        ],
    ),
    (
        "dictionary register",
        REGISTER_DICTIONARY,
        &[
            0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89,
            0xCF, 0x48, 0x8B, 0x09,
        ],
    ),
    (
        "key check",
        KEY_EXISTS,
        &[
            0x44, 0x8B, 0x91, 0x98, 0x00, 0x00, 0x00, 0x49, 0x89, 0xD0, 0x48, 0x89, 0xD0, 0x31,
            0xD2,
        ],
    ),
    (
        "texture release",
        RELEASE_TEXTURE,
        &[
            0x56, 0x48, 0x83, 0xEC, 0x20, 0x66, 0xB8, 0xFF, 0xFF, 0x66, 0xF0, 0x0F, 0xC1, 0x41,
            0x46,
        ],
    ),
    ("allocate", ALLOCATE, &[0xBA, 0x10, 0x00, 0x00, 0x00, 0xE9]),
    (
        "store lookup",
        STORE_LOOKUP,
        &[0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x60],
    ),
    (
        "store lookup wrap",
        STORE_LOOKUP + 0x128,
        &[0xE8, 0x23, 0x6F, 0x60, 0x02],
    ),
    ("asset", ASSET, &ASSET_BYTES),
    ("ready", READY, &READY_BYTES),
    ("size", SIZE, &SIZE_BYTES),
];
const ASSET_BYTES: [u8; 15] = [
    0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x58, 0x48, 0x89, 0xCF, 0x4C, 0x89, 0xC1,
];
const READY_BYTES: [u8; 19] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30, 0x4C,
    0x8B, 0x79, 0x08,
];
const SIZE_BYTES: [u8; 15] = [
    0x56, 0x48, 0x83, 0xEC, 0x20, 0x48, 0xC7, 0x01, 0x00, 0x00, 0x00, 0x00, 0x48, 0x85, 0xD2,
];

/// The largest side of an icon.
pub const MAX_SIDE: u32 = 512;
/// The first picture key of PengVIn's; a picture's key adds its number.
const KEY_BASE: u64 = 0x5056_5049_0000_0000;
/// The title's slot number for none.
const NO_SLOT: u32 = 0x3F_FFFF;

/// The pictures made so far: key, texture hash, width and height. Read by the title's threads.
struct Made {
    key: AtomicU64,
    hash: AtomicU32,
    size: AtomicU64,
}

/// The most pictures: the apps' icons, the folders' looks and the phone's backgrounds.
const MOST: usize = super::apps::MOST_ICONS
    + super::penguins::COLORS.len() * super::penguins::PENGUINS.len()
    + super::wall::MOST;

static MADE: [Made; MOST] = [const {
    Made {
        key: AtomicU64::new(0),
        hash: AtomicU32::new(0),
        size: AtomicU64::new(0),
    }
}; MOST];
static ASSET_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static READY_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static SIZE_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static BASE: AtomicUsize = AtomicUsize::new(0);

/// An app's icon: `width` by `height` RGBA8 pixels, rows top first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Icon {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl Icon {
    /// Whether the sizes hold together.
    pub fn valid(&self) -> bool {
        self.within((MAX_SIDE, MAX_SIDE))
    }

    fn within(&self, (width, height): (u32, u32)) -> bool {
        (1..=width).contains(&self.width)
            && (1..=height).contains(&self.height)
            && self.rgba.len() == self.width as usize * self.height as usize * 4
    }
}

/// The picture of key `key`: its texture hash, width and height.
fn ours(key: u64) -> Option<(u32, u32, u32)> {
    if key & !0xFFFF_FFFF != KEY_BASE {
        return None;
    }
    MADE.iter()
        .find(|m| m.key.load(Ordering::Acquire) == key)
        .map(|m| {
            let size = m.size.load(Ordering::Acquire);
            (
                m.hash.load(Ordering::Acquire),
                size as u32,
                (size >> 32) as u32,
            )
        })
}

/// Whether `key` is of a picture of PengVIn's.
pub(super) fn is_ours(key: u64) -> bool {
    ours(key).is_some()
}

/// The key of picture `number`, if it is made.
pub(super) fn key_of(number: u32) -> Option<u64> {
    let key = KEY_BASE | u64::from(number);
    ours(key).map(|_| key)
}

/// Checks the title's picture functions and hooks the three questions; before the title starts.
pub(super) fn install(base: usize) -> Result<(), String> {
    (Title { base }).known(&FUNCTIONS)?;
    BASE.store(base, Ordering::Release);
    let questions: [(usize, &[u8], usize, &AtomicUsize); 3] = [
        (
            ASSET,
            &ASSET_BYTES,
            asset as *const () as usize,
            &ASSET_ORIGINAL,
        ),
        (
            READY,
            &READY_BYTES,
            ready as *const () as usize,
            &READY_ORIGINAL,
        ),
        (
            SIZE,
            &SIZE_BYTES,
            size as *const () as usize,
            &SIZE_ORIGINAL,
        ),
    ];
    for (rva, bytes, detour, original) in questions {
        crate::mods::chain_builtin_detour(base + rva, bytes, detour, original)?;
    }
    Ok(())
}

/// The key of picture `number`, made from `icon` now if it is not yet: on the script thread, in the
/// phone's natives. `Ok(Err(why))` when the title refused it.
pub(super) fn make(t: Title, number: u32, icon: &Icon) -> Result<Result<u64, &'static str>, Fault> {
    let key = KEY_BASE | u64::from(number);
    if ours(key).is_some() {
        return Ok(Ok(key));
    }
    let Some(made) = MADE.iter().find(|m| m.key.load(Ordering::Acquire) == 0) else {
        return Ok(Err("no room for another picture"));
    };
    if !icon.within(super::SCREEN) {
        return Ok(Err("the icon's sizes do not hold together"));
    }
    let mut insert = Insert {
        base: t.base,
        key,
        hash: number,
        icon,
        refused: None,
        slot: NO_SLOT,
    };
    t.lock()?;
    // SAFETY: `insert` lives across the call; `run` reads nothing else of ours.
    let guarded = unsafe { crate::mods::guard::run_guarded(run, (&raw mut insert) as usize) };
    t.unlock()?;
    if guarded.is_err() {
        return Err(Fault("making a picture faulted"));
    }
    if let Some(why) = insert.refused {
        return Ok(Err(why));
    }
    made.hash.store(number, Ordering::Release);
    made.size.store(
        u64::from(icon.width) | u64::from(icon.height) << 32,
        Ordering::Release,
    );
    made.key.store(key, Ordering::Release);
    Ok(Ok(key))
}

struct Insert<'a> {
    base: usize,
    key: u64,
    hash: u32,
    icon: &'a Icon,
    refused: Option<&'static str>,
    slot: u32,
}

/// The title's texture description, of which it reads 14 bytes; every one is written.
#[repr(C)]
struct Desc {
    width: u16,
    height: u16,
    mips: u16,
    unk6: u8,
    /// DXGI_FORMAT_R8G8B8A8_UNORM.
    format: u8,
    unk8: u8,
    unk9: u8,
    unk10: u8,
    unk11: u8,
    flags12: u8,
    /// Bit 1 keeps the texture to a few formats, RGBA8 not among them.
    flags13: u8,
    reserved: [u8; 2],
}

#[repr(C)]
struct Source {
    pixels: *const u8,
    size: u64,
    reserved: [u64; 3],
}

/// Makes the texture, its dictionary and its place in the store; under the UI lock and the guard.
unsafe extern "C" fn run(arg: usize) {
    // SAFETY: `make`'s own `Insert`.
    let insert = unsafe { &mut *(arg as *mut Insert) };
    let at = |rva: usize| insert.base + rva;
    // SAFETY: each a title function checked by its bytes, called as the title calls it.
    unsafe {
        let store = at(STORE);
        if (store as *const usize).read() != at(STORE_VTABLE) {
            insert.refused = Some("the picture store is not as known");
            return;
        }
        let key_exists: extern "win64" fn(usize, u64) -> u8 = std::mem::transmute(at(KEY_EXISTS));
        if key_exists(store, insert.key) != 0 {
            insert.refused = Some("the title already has a picture of this key");
            return;
        }
        let desc = Desc {
            width: insert.icon.width as u16,
            height: insert.icon.height as u16,
            mips: 1,
            unk6: 1,
            format: 0x1C,
            unk8: 0xFF,
            unk9: 0,
            unk10: 1,
            unk11: 0,
            flags12: 0,
            flags13: 0,
            reserved: [0; 2],
        };
        let source = Source {
            pixels: insert.icon.rgba.as_ptr(),
            size: insert.icon.rgba.len() as u64,
            reserved: [0; 3],
        };
        let mut extra = [0u8; 0x30];
        let create: extern "win64" fn(
            u64,
            *const Desc,
            u32,
            u32,
            *const Source,
            u32,
            u8,
            *mut u8,
            u64,
            usize,
        ) -> usize = std::mem::transmute(at(CREATE_TEXTURE));
        let texture = create(0, &desc, 0, 2, &source, 8, 0, extra.as_mut_ptr(), 0, 0);
        let release: extern "win64" fn(usize) = std::mem::transmute(at(RELEASE_TEXTURE));
        if texture == 0 {
            insert.refused = Some("the title made no texture");
            return;
        }
        let allocate: extern "win64" fn(u64) -> usize = std::mem::transmute(at(ALLOCATE));
        let dictionary = allocate(0x40);
        if dictionary == 0 {
            insert.refused = Some("the title had no memory for a dictionary");
            release(texture);
            return;
        }
        let make_dictionary: extern "win64" fn(usize) -> usize =
            std::mem::transmute(at(MAKE_DICTIONARY));
        make_dictionary(dictionary);
        let add: extern "win64" fn(usize, u32, usize) -> u8 = std::mem::transmute(at(ADD_TEXTURE));
        let drop_dictionary = || {
            let count = std::sync::atomic::AtomicU32::from_ptr((dictionary + 0x18) as *mut u32);
            if count.fetch_sub(1, Ordering::AcqRel) == 1 {
                let vtable = (dictionary as *const usize).read();
                let destroy: extern "win64" fn(usize, u32) =
                    std::mem::transmute((vtable as *const usize).read());
                destroy(dictionary, 1);
            }
        };
        if add(dictionary, insert.hash, texture) == 0 {
            insert.refused = Some("the title put no texture in the dictionary");
            drop_dictionary();
            release(texture);
            return;
        }
        let register: extern "win64" fn(*mut usize, *mut u32, u64, usize) =
            std::mem::transmute(at(REGISTER_DICTIONARY));
        let mut store_slot = store;
        register(&mut store_slot, &mut insert.slot, insert.key, dictionary);
        if insert.slot == NO_SLOT {
            insert.refused = Some("the picture store had no room");
            // The dictionary owns the texture.
            drop_dictionary();
        }
    }
}

#[repr(C, align(16))]
struct Rect([f32; 4]);

/// The title asks for the picture of `key` to draw at `place`: one of ours comes from the store.
unsafe extern "win64" fn asset(context: usize, data: usize, key: u64, place: usize) -> usize {
    if let Some((hash, ..)) = ours(key)
        && let Some(found) = lookup(context, data, key, hash, place)
    {
        return found;
    }
    // SAFETY: the title's own function, as the chain left it.
    let original: extern "win64" fn(usize, usize, u64, usize) -> usize =
        unsafe { std::mem::transmute(ASSET_ORIGINAL.load(Ordering::Acquire)) };
    original(context, data, key, place)
}

fn lookup(context: usize, data: usize, key: u64, hash: u32, place: usize) -> Option<usize> {
    if context == 0 || data == 0 || place == 0 {
        return None;
    }
    let renderer = title::read::<u64>(context as u64 + 0x18).filter(|&r| r != 0)?;
    let flags = title::read::<u32>(data as u64 + 0x10)?;
    let rect = Rect(title::read::<[f32; 4]>(place as u64)?);
    let base = BASE.load(Ordering::Acquire);
    let args = [
        renderer,
        u64::from(flags),
        key,
        u64::from(hash),
        (&raw const rect) as u64,
        0,
        0,
        0,
    ];
    // SAFETY: the title's store lookup, checked by its bytes; it makes the renderer's reference.
    let found = unsafe { title_read::call_win64_guarded_at(base + STORE_LOOKUP, &args) }.ok()?;
    (found != 0).then_some(found as usize)
}

/// Whether the picture a reference names is ready: one of ours always is.
unsafe extern "win64" fn ready(reference: usize) -> u8 {
    if reference != 0
        && title::read::<u64>(reference as u64 + 8).is_some_and(|key| ours(key).is_some())
    {
        return 1;
    }
    // SAFETY: as in `asset`.
    let original: extern "win64" fn(usize) -> u8 =
        unsafe { std::mem::transmute(READY_ORIGINAL.load(Ordering::Acquire)) };
    original(reference)
}

/// The natural size of the picture of `key`.
unsafe extern "win64" fn size(out: *mut f32, key: u64) {
    if !out.is_null()
        && let Some((_, width, height)) = ours(key)
    {
        // SAFETY: the title's two floats.
        unsafe {
            out.write(width as f32);
            out.add(1).write(height as f32);
        }
        return;
    }
    // SAFETY: as in `asset`.
    let original: extern "win64" fn(*mut f32, u64) =
        unsafe { std::mem::transmute(SIZE_ORIGINAL.load(Ordering::Acquire)) };
    original(out, key)
}
