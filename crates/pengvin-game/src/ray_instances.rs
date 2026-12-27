use std::sync::OnceLock;

use crate::frame_rate::Patched;
use crate::resolution::{Site, matches};

pub type Instance = ([[f32; 4]; 3], u32, u64);
pub type Tell = fn(u64, usize, &mut dyn Iterator<Item = Instance>);

const FILL: Site = Site {
    at: 0x16e_fb43,
    what: "the scene fill's call for a top level's inputs",
    bytes: &[
        0x4a, 0x8b, 0x44, 0x31, 0x28, 0x48, 0x8d, 0x8c, 0x24, 0x10, 0x01, 0x00, 0x00, 0x48, 0x89, 0x84, 0x24, 0x30,
        0x01, 0x00, 0x00, 0xe8, 0x03, 0x1d, 0x7f, 0x03, 0x48, 0x85, 0xc0,
    ],
};
const CALL_AT: usize = 0x16e_fb58;
const CALL: [u8; 5] = [0xe8, 0x03, 0x1d, 0x7f, 0x03];

const INPUTS_JUMP: Site = Site {
    at: 0x4ee_1860,
    what: "the jump to the function that fills acceleration structure inputs",
    bytes: &[0xe9, 0x1b, 0x3c, 0x19, 0xfb],
};

const RECORDS: Site = Site {
    at: 0x7_5819,
    what: "the copy of the scene's records into instance descriptions",
    bytes: &[
        0x4c, 0x8b, 0x36, 0x4f, 0x8b, 0x7c, 0x2e, 0x48, 0x4c, 0x89, 0xf9, 0x48, 0xc1, 0xe9, 0x18, 0x48, 0x23, 0x4e,
        0x18, 0x48, 0xc1, 0xe1, 0x1d, 0x74, 0x69, 0x4b, 0x8d, 0x14, 0x2e, 0x48, 0x8d, 0x4c, 0x24, 0x30, 0xc5, 0xf8,
        0x77, 0xe8, 0xed, 0x75, 0x53, 0x05, 0x43, 0x8b, 0x44, 0x2e, 0x40, 0x44, 0x89, 0xff, 0x49, 0xc1, 0xef, 0x3b,
        0x44, 0x89, 0xf9, 0x81, 0xe7, 0xff, 0xff, 0xff, 0x00, 0x89, 0x44, 0x24, 0x60, 0xe8, 0x4f, 0x76, 0x53, 0x05,
        0x0f, 0xb6, 0xc0, 0xc1, 0xe0, 0x18, 0x09, 0xf8, 0x89, 0x44, 0x24, 0x64, 0x4b, 0x8b, 0x44, 0x2e, 0x50, 0x48,
        0x89, 0x44, 0x24, 0x68, 0x89, 0xd8, 0xff, 0xc3, 0xc5, 0xfc, 0x10, 0x44, 0x24, 0x30, 0x48, 0xc1, 0xe0, 0x06,
        0xc4, 0xc1, 0x7c, 0x11, 0x04, 0x04, 0xc5, 0xfc, 0x10, 0x44, 0x24, 0x50, 0xc4, 0xc1, 0x7c, 0x11, 0x44, 0x04,
        0x20, 0x8b, 0x46, 0x10, 0x89, 0xc1, 0x48, 0xff, 0xc5, 0x49, 0x83, 0xc5, 0x60, 0x81, 0xe1, 0xff, 0xff, 0xff,
        0x03, 0x48, 0x39, 0xcd, 0x0f, 0x82, 0x56, 0xff, 0xff, 0xff,
    ],
};

const RESULT: Site = Site {
    at: 0x7_5902,
    what: "the instance descriptions' address and count in the inputs",
    bytes: &[
        0x49, 0x8b, 0x04, 0xc6, 0x48, 0x8b, 0x40, 0x38, 0x48, 0x89, 0x47, 0x38, 0x89, 0x5f, 0x30,
    ],
};

const TOP: u32 = 1 << 28;
const COUNT: u32 = 0x3ff_ffff;
const LEVELS: u64 = 0x7_ffff_ffff;

#[repr(C)]
struct Record {
    columns: [[f32; 4]; 4],
    id_and_mask: u32,
    _unused: u32,
    contribution_and_levels: u64,
    structure: u64,
    _rest: u64,
}

const _: () = assert!(size_of::<Record>() == 0x60);

impl Record {
    fn instance(&self) -> Instance {
        let rows = std::array::from_fn(|row| self.columns.map(|column| column[row]));
        (rows, self.id_and_mask, self.structure)
    }
}

#[repr(C)]
struct Request {
    records: *const Record,
    _buffer: usize,
    asked: u32,
    _unused: u32,
    levels: u64,
}

#[repr(C)]
struct Inputs {
    _sizes: [u64; 5],
    _kind_and_flags: u64,
    count: u32,
    _layout: u32,
    descs: u64,
}

const _: () = assert!(std::mem::offset_of!(Inputs, count) == 0x30 && std::mem::offset_of!(Inputs, descs) == 0x38);

type Fill = unsafe extern "win64" fn(*const Request) -> *const Inputs;

static TITLE: OnceLock<(Fill, Tell)> = OnceLock::new();

unsafe extern "win64" fn filled(request: *const Request) -> *const Inputs {
    let Some(&(title, tell)) = TITLE.get() else { return std::ptr::null() };
    let made = unsafe { title(request) };
    if made.is_null() {
        return made;
    }
    let (asked, inputs) = unsafe { (&*request, &*made) };
    let count = (asked.asked & COUNT) as usize;
    if asked.asked & TOP == 0 || inputs.descs == 0 || count == 0 || asked.records.is_null() {
        return made;
    }
    let records = unsafe { std::slice::from_raw_parts(asked.records, count) };
    let named = records.iter().filter(|record| record.contribution_and_levels >> 24 & asked.levels & LEVELS != 0);
    tell(inputs.descs, inputs.count as usize, &mut named.map(Record::instance));
    made
}

pub unsafe fn install(base: usize, size: usize, tell: Tell) {
    for site in [&FILL, &INPUTS_JUMP, &RECORDS, &RESULT] {
        if unsafe { matches(base, size, site) } != Patched::Done {
            tracing::warn!("ray tracing instances: read from the card's buffer, {} differs (another build?)", site.what);
            return;
        }
    }
    let title = unsafe { std::mem::transmute::<usize, Fill>(base + INPUTS_JUMP.at) };
    TITLE.get_or_init(|| (title, tell));
    match unsafe { pengvin_loader::detour::call_site(base + CALL_AT, &CALL, filled as *const () as usize) } {
        Ok(()) => tracing::info!("ray tracing instances: told from the title's records"),
        Err(error) => tracing::warn!(%error, "ray tracing instances: read from the card's buffer"),
    }
}
