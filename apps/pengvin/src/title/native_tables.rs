use std::arch::x86_64::*;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use pengvin_core::gpu::streamed::is_handle;
use pengvin_game::table_copies::OwnLane;
use pengvin_gpu::d3d12x::{aside, staged};
use pengvin_loader::replace::{Call, replace_all};

mod track;

const CONTEXT: usize = 0x12780;
const SHARED_CONTEXT: usize = 0x12300;
const STAGES: usize = 0x12760;
const SHADER_VIEWS: usize = 0x12740;
const STORAGE_VIEWS: usize = 0xedc0;
const CONSTANT_VIEWS: usize = 0xd240;
const DYNAMIC_VIEWS: usize = 0xc580;
const DYNAMIC_CONSTANTS: usize = 0xb6c0;
const CONSTANT_RECORDS: usize = 0xb340;
const VIEW_RECORDS: usize = 0x1fa20;
const VIEW_SLOT: usize = 0x18;
const CONSTANT_SLOT: usize = 0x38;

const NULL_SHADER_VIEWS: usize = 0x75e_7540;
const NULL_STORAGE_VIEWS: usize = 0x75e_7570;
const NULL_CONSTANTS: usize = 0x75e_7598;
const FORMAT_BITS: usize = 0x61e_d5b8;
const MIRROR: usize = 0x9e1_dac0;

const ALLOCATE: usize = 0x4d9_f3e0;
const REPLACE_VIEW: usize = 0x4430;
const REFRESH_CONSTANTS: usize = 0x4d9_f510;
const DROP_BLOCK: usize = 0x4da_9f50;
const NEXT_PAGE: usize = 0x5_c280;
const AWAIT_PAGE: usize = 0x4e9_b530;
const PAGE_BYTES: usize = 0x75d_f1cc;

const BINDINGS: [(usize, usize); 7] = [
    (0x40, 0x3980),
    (0x39c0, 0x1b80),
    (0x5540, 0xcc0),
    (0x6200, 0xec0),
    (0x70c0, 0x380),
    (0xda40, 0x20),
    (0xdac0, 0x20),
];
const BLOCKS: std::ops::Range<usize> = 0xdb40..0x12180;
const PAGE_NODE: usize = 0x18;

const RESOURCE_STATES: usize = 0xa94_3ac0;
const RESOURCE_INDEX: usize = 0x12;
const SUBRESOURCES: usize = 0x80;
const CONTEXT_STATE: usize = 0x88;
const STATE_SLOT: usize = 0x1_2190;
const GROUPED: usize = 0x1_220c;
const GROUP_STATE: u16 = 0x1c;
const AHEAD: usize = 256;

const RUN_PHASE: usize = 0x43c_3890;
const RUN_PHASE_CALL: usize = 0x43c_3f6e;
const EXPECT_LIST: usize = 0x55a_cf10;
const EXPECT_LIST_CALL: usize = 0x43c_3d4f;

const BATCH: usize = 64;

type CopyTables = unsafe extern "win64" fn(usize, usize, usize);
type Refresh = unsafe extern "win64" fn(usize, usize, usize, usize) -> usize;
type Allocate = unsafe extern "win64" fn(usize, u32, u32) -> usize;
type ReplaceView = unsafe extern "win64" fn(usize, usize, usize, u32);
type Clear = unsafe extern "win64" fn(usize);
type DropBlock = unsafe extern "win64" fn(usize, usize) -> bool;
type NextPage = unsafe extern "win64" fn(usize) -> usize;
type AwaitPage = unsafe extern "win64" fn(usize, u32);
type BarrierList = unsafe extern "win64" fn(usize);
type Phase = unsafe extern "win64" fn(usize);
type Transition = unsafe extern "win64" fn(usize, usize, usize, usize, usize);
type BindBuffer = unsafe extern "win64" fn(usize, u32, u64, u64, u64, u8);

struct Hook {
    name: &'static str,
    at: usize,
    head: &'static [u8],
    displaced: usize,
    with: usize,
    original: &'static AtomicUsize,
}

static BASE: AtomicUsize = AtomicUsize::new(0);
static SENDING: AtomicBool = AtomicBool::new(false);
static COPY_TABLES: AtomicUsize = AtomicUsize::new(0);
static REFRESH_VIEW: AtomicUsize = AtomicUsize::new(0);
static BIND_BUFFER: AtomicUsize = AtomicUsize::new(0);
static BIND_CONSTANTS: AtomicUsize = AtomicUsize::new(0);
static CLEAR_BINDINGS: AtomicUsize = AtomicUsize::new(0);
static DROP_BINDINGS: AtomicUsize = AtomicUsize::new(0);
static TAKE_PAGE: AtomicUsize = AtomicUsize::new(0);
static TAKE_SHARED_PAGE: AtomicUsize = AtomicUsize::new(0);
static OPEN_BARRIERS: AtomicUsize = AtomicUsize::new(0);
static CLOSE_BARRIERS: AtomicUsize = AtomicUsize::new(0);
static TRANSITION: AtomicUsize = AtomicUsize::new(0);

pub(super) unsafe fn install(base: usize) {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    BASE.store(base, Ordering::Relaxed);
    let hooks = [
        Hook {
            name: "table copies",
            at: 0x4d9_efd0,
            head: &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83,
                0xec, 0x28, 0x80, 0x7a, 0x0b, 0x00, 0x4c, 0x89, 0xc6, 0x48, 0x89, 0xd7, 0x48, 0x89,
                0xcb, 0x4c, 0x8d, 0xb1, 0x80, 0xd8, 0xfe, 0xff, 0x4c, 0x8d, 0x62, 0x18, 0x0f, 0x84,
                0xba, 0x00, 0x00, 0x00, 0x31, 0xed, 0xba, 0x0c, 0x02, 0x00, 0x00,
            ],
            displaced: 6,
            with: copy_tables as *const () as usize,
            original: &COPY_TABLES,
        },
        Hook {
            name: "dynamic views",
            at: 0x4d9_f200,
            head: &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0x98, 0x00,
                0x00, 0x00, 0x4d, 0x89, 0xce, 0x4c, 0x8d, 0xb9, 0x80, 0xd8, 0xfe, 0xff, 0x4d, 0x89,
                0xc4, 0x48, 0x89, 0xd6, 0x48, 0x89, 0xcf, 0x41, 0xb8, 0x10, 0x00, 0x00, 0x00, 0x4c,
                0x89, 0xf9, 0x44, 0x89, 0xf2, 0xe8, 0xac, 0x01, 0x00, 0x00,
            ],
            displaced: 6,
            with: refresh_view as *const () as usize,
            original: &REFRESH_VIEW,
        },
        Hook {
            name: "buffer views",
            at: 0x4d9_dce0,
            head: &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x81, 0xec,
                0xa0, 0x00, 0x00, 0x00, 0xc5, 0xfb, 0x12, 0x05, 0x86, 0xe3, 0x3b, 0x01, 0x89, 0xd7,
                0x0f, 0xb7, 0xd2, 0x48, 0x89, 0xce, 0x4c, 0x89, 0xc8, 0x0f, 0xb6, 0x8c, 0x24, 0x08,
                0x01, 0x00, 0x00, 0x4c, 0x8b, 0xbc, 0x24, 0x00, 0x01, 0x00, 0x00, 0xc1, 0xea, 0x02,
                0x41, 0x89, 0xd1, 0x41, 0xc1, 0xe1, 0x05, 0x4e, 0x8d, 0xb4, 0x0e, 0x20, 0xfa, 0x01,
                0x00,
            ],
            displaced: 6,
            with: bind_buffer as *const () as usize,
            original: &BIND_BUFFER,
        },
        Hook {
            name: "constant views",
            at: 0x4da_8e70,
            head: &[
                0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x38, 0x0f, 0xb7, 0xfa, 0x89, 0xd6,
                0x48, 0x8b, 0x94, 0x24, 0x80, 0x00, 0x00, 0x00, 0xc1, 0xef, 0x02, 0x41, 0x89, 0xfa,
                0x41, 0xc1, 0xe2, 0x06, 0x48, 0x89, 0xd0, 0x83, 0xc2, 0x0f, 0x4a, 0x8d, 0x9c, 0x11,
                0xc0, 0x4c, 0xff, 0xff, 0x48, 0xc1, 0xe8, 0x04, 0x42, 0x89, 0x84, 0x11, 0xc8, 0x4c,
                0xff, 0xff, 0xb8, 0x00, 0xf0,
            ],
            displaced: 5,
            with: bind_constants as *const () as usize,
            original: &BIND_CONSTANTS,
        },
        Hook {
            name: "binding clears",
            at: 0x4e8_aa10,
            head: &[
                0x48, 0x8d, 0x41, 0x40, 0x4c, 0x8d, 0x91, 0xc0, 0x39, 0x00, 0x00, 0x4c, 0x8d, 0x89,
                0x40, 0x55, 0x00, 0x00, 0x4c, 0x8d, 0x81, 0x00, 0x62, 0x00, 0x00, 0x48, 0x8d, 0x91,
                0xc0, 0x70, 0x00, 0x00, 0x48, 0x3d, 0x7f, 0xc6, 0xff, 0xff, 0x0f, 0x87, 0xe9, 0x00,
                0x00, 0x00, 0x49, 0x81, 0xfa, 0x7f, 0xe4, 0xff, 0xff, 0x0f, 0x87, 0xdc, 0x00, 0x00,
                0x00, 0x49, 0x81, 0xf9, 0x3f, 0xf3, 0xff, 0xff, 0x0f, 0x87, 0xcf, 0x00, 0x00, 0x00,
                0x49, 0x81, 0xf8, 0x3f, 0xf1, 0xff, 0xff, 0x0f, 0x87, 0xc2, 0x00, 0x00, 0x00, 0x48,
                0x81, 0xfa, 0x7f, 0xfc, 0xff, 0xff, 0x0f, 0x87, 0xb5, 0x00, 0x00, 0x00,
            ],
            displaced: 11,
            with: clear_bindings as *const () as usize,
            original: &CLEAR_BINDINGS,
        },
        Hook {
            name: "binding drops",
            at: 0x4da_9ec0,
            head: &[
                0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce, 0xe8, 0x42, 0x0b, 0x0e, 0x00,
                0xbf, 0x40, 0xdb, 0x00, 0x00, 0x66, 0x66, 0x66, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x14, 0x3e, 0x48, 0x85, 0xd2, 0x75, 0x0f, 0x48,
                0x83, 0xc7, 0x08, 0x48, 0x81, 0xff, 0x00, 0xe8, 0x00, 0x00, 0x75, 0xea, 0xeb, 0x12,
                0x48, 0x89, 0xf1, 0xe8, 0x50, 0x00, 0x00, 0x00, 0x48, 0xc7, 0x04, 0x3e, 0x00, 0x00,
                0x00, 0x00, 0xeb, 0xdf, 0xbf, 0x00, 0xe8, 0x00, 0x00, 0x90,
            ],
            displaced: 6,
            with: drop_bindings as *const () as usize,
            original: &DROP_BINDINGS,
        },
        Hook {
            name: "constant pages",
            at: 0x4e9_b480,
            head: &[
                0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x8b, 0x59,
                0x08, 0x48, 0x81, 0xc1, 0x80, 0xd8, 0xfe, 0xff, 0x4c, 0x89, 0xc6, 0x49, 0x89, 0xd6,
                0xe8, 0xdf, 0x0d, 0x1c, 0xfb, 0x48, 0x89, 0xc7, 0x48, 0x85, 0xc0, 0x74, 0x5d, 0x4c,
                0x8b, 0x7f, 0x48, 0x4d, 0x85, 0xff, 0x74, 0x15, 0x49, 0x8b, 0x4f, 0x08, 0x41, 0x8b,
                0x57, 0x10, 0xe8, 0x71, 0x00, 0x00, 0x00, 0x4d, 0x8b, 0x3f, 0x4d, 0x85, 0xff, 0x75,
                0xeb, 0x48, 0x8b, 0x47, 0x10, 0x44, 0x8b, 0x3d, 0xfa, 0x3c, 0x74, 0x02, 0x49, 0x89,
                0x06, 0x48, 0x85, 0xdb, 0x74, 0x22, 0x4d, 0x8d,
            ],
            displaced: 6,
            with: take_page as *const () as usize,
            original: &TAKE_PAGE,
        },
        Hook {
            name: "shared constant pages",
            at: 0x50b_8970,
            head: &[
                0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x8b, 0x59,
                0x08, 0x48, 0x81, 0xc1, 0x00, 0xdd, 0xfe, 0xff, 0x4c, 0x89, 0xc6, 0x49, 0x89, 0xd6,
                0xe8, 0xef, 0x38, 0xfa, 0xfa, 0x48, 0x89, 0xc7, 0x48, 0x85, 0xc0, 0x74, 0x5a, 0x4c,
                0x8b, 0x7f, 0x48, 0x4d, 0x85, 0xff, 0x74, 0x12, 0x49, 0x8b, 0x4f, 0x08, 0x41, 0x8b,
                0x57, 0x10, 0xe8, 0x81, 0x2b, 0xde, 0xff, 0x4d, 0x8b, 0x3f, 0xeb, 0xe9, 0x48, 0x8b,
                0x47, 0x10, 0x44, 0x8b, 0x3d, 0x0d, 0x68, 0x52, 0x02, 0x49, 0x89, 0x06, 0x48, 0x85,
                0xdb, 0x74, 0x22, 0x4d, 0x8d, 0x74, 0x07, 0xe8,
            ],
            displaced: 6,
            with: take_shared_page as *const () as usize,
            original: &TAKE_SHARED_PAGE,
        },
        Hook {
            name: "opening barriers",
            at: 0x247_4f80,
            head: &[
                0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x48, 0x85, 0xc9, 0x74, 0x35,
                0x65, 0x48, 0x8b, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x35, 0x4a, 0xa0,
                0x16, 0x05, 0x48, 0x89, 0xcf, 0x48, 0x8b, 0x00, 0x48, 0x8d, 0x98, 0xa8, 0x12, 0x00,
                0x00, 0x4c, 0x8b, 0x33, 0x48, 0x89, 0x33, 0x48, 0x89, 0xf9, 0xe8, 0xd7, 0x60, 0x9c,
                0x02, 0x48, 0x8b, 0x3f, 0x48, 0x85, 0xff, 0x75, 0xf0, 0xeb, 0x29,
            ],
            displaced: 5,
            with: open_barriers as *const () as usize,
            original: &OPEN_BARRIERS,
        },
        Hook {
            name: "closing barriers",
            at: 0x4da_9930,
            head: &[
                0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x85, 0xc9, 0x74, 0x16, 0x48, 0x89, 0xce, 0x0f,
                0x1f, 0x00, 0x48, 0x89, 0xf1, 0xe8, 0x18, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x36, 0x48,
                0x85, 0xf6, 0x75, 0xf0, 0x48, 0x83, 0xc4, 0x20, 0x5e,
            ],
            displaced: 5,
            with: close_barriers as *const () as usize,
            original: &CLOSE_BARRIERS,
        },
        Hook {
            name: "grouped barriers",
            at: 0x4db_f3c0,
            head: &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81,
                0xec, 0x58, 0x01, 0x00, 0x00, 0x44, 0x89, 0xcb, 0x48, 0x89, 0xd6, 0x45, 0x0f, 0xb7,
                0xc8, 0x49, 0x89, 0xcf, 0x0f, 0xb7, 0xd3, 0x41, 0x39, 0xd1, 0x0f, 0x94, 0xc0, 0x41,
                0x83, 0xf9, 0x05, 0x0f, 0x95, 0xc1, 0x84, 0xc1, 0x0f, 0x85, 0xe2, 0x01, 0x00, 0x00,
                0x4d, 0x8d, 0xb7, 0x80, 0xd8, 0xfe, 0xff, 0x44, 0x89, 0x44, 0x24, 0x5c, 0x89, 0x94,
                0x24, 0x14, 0x01, 0x00, 0x00, 0x44, 0x89, 0x8c, 0x24, 0x10, 0x01, 0x00, 0x00, 0x48,
                0x89, 0xb4, 0x24, 0xa0, 0x00, 0x00, 0x00, 0x41, 0x83, 0xf9, 0x1c, 0x0f, 0x84, 0xca,
                0x01, 0x00, 0x00,
            ],
            displaced: 6,
            with: transition as *const () as usize,
            original: &TRANSITION,
        },
    ];
    for hook in &hooks {
        let target = base + hook.at;
        let found = unsafe { std::slice::from_raw_parts(target as *const u8, hook.head.len()) };
        if found != hook.head {
            tracing::warn!(name = hook.name, "keeping the title's descriptor writes");
            continue;
        }
        if let Err(error) = unsafe {
            pengvin_loader::detour::detour(
                target,
                &hook.head[..hook.displaced],
                &[],
                hook.with,
                hook.original,
            )
        } {
            tracing::warn!(%error, name = hook.name, "keeping the title's descriptor writes");
        }
    }
    let call = |name, at: usize, target: usize, with: usize| {
        let [a, b, c, d] = (target as i32 - at as i32 - 5).to_le_bytes();
        Call {
            name,
            at: base + at,
            expected: [0xe8, a, b, c, d],
            with,
        }
    };
    let calls = [
        call(
            "a phase recorded in place",
            RUN_PHASE_CALL,
            RUN_PHASE,
            run_phase as *const () as usize,
        ),
        call(
            "a recorded list expected",
            EXPECT_LIST_CALL,
            EXPECT_LIST,
            expect_list as *const () as usize,
        ),
    ];
    if let Err(error) = unsafe { replace_all(&[], &calls) } {
        tracing::warn!(%error, "barrier lists stay on the title's thread");
    }
}

#[inline(always)]
unsafe fn read<T: Copy>(at: usize) -> T {
    unsafe { (at as *const T).read_unaligned() }
}

#[inline(always)]
unsafe fn write<T>(at: usize, value: T) {
    unsafe { (at as *mut T).write_unaligned(value) }
}

#[inline(always)]
fn title(rva: usize) -> usize {
    BASE.load(Ordering::Relaxed) + rva
}

struct Pending {
    lane: OwnLane,
    count: usize,
    holders: [MaybeUninit<usize>; BATCH],
    slots: [MaybeUninit<usize>; BATCH],
}

impl Pending {
    #[inline(always)]
    unsafe fn push(&mut self, holder: usize, slot: usize) {
        unsafe { _mm_prefetch::<_MM_HINT_T0>(holder as *const i8) };
        // SAFETY: `self.count` starts at 0 and is reset to 0 whenever it reaches `BATCH`.
        unsafe {
            self.holders.get_unchecked_mut(self.count).write(holder);
            self.slots.get_unchecked_mut(self.count).write(slot);
        }
        self.count += 1;
        if self.count == BATCH {
            unsafe { self.flush() };
        }
    }

    #[inline(always)]
    unsafe fn flush(&mut self) {
        let count = std::mem::take(&mut self.count);
        unsafe {
            let held =
                std::slice::from_raw_parts_mut(self.holders.as_mut_ptr().cast::<usize>(), count);
            for source in held.iter_mut() {
                *source = read::<usize>(*source);
                _mm_prefetch::<_MM_HINT_T0>(*source as *const i8);
            }
            OwnLane::copy_win64(
                self.lane.raw(),
                held.as_ptr(),
                self.slots.as_ptr().cast::<usize>(),
                count,
            );
        }
    }
}

#[inline(always)]
fn null_view(base: usize, entry: u32, nulls: usize) -> usize {
    let kind = if entry & 0x8000 != 0 {
        4
    } else {
        entry >> 12 & 3
    };
    base + nulls + 8 * kind as usize
}

#[target_feature(enable = "avx2")]
unsafe extern "win64" fn copy_tables(owner: usize, layout: usize, table: usize) {
    unsafe {
        let Some(lane) = OwnLane::get() else {
            let original: CopyTables = std::mem::transmute(COPY_TABLES.load(Ordering::Relaxed));
            return original(owner, layout, table);
        };
        let base = BASE.load(Ordering::Relaxed);
        let mut pending = Pending {
            lane,
            count: 0,
            holders: [MaybeUninit::uninit(); BATCH],
            slots: [MaybeUninit::uninit(); BATCH],
        };
        let slot = |entry: u32| table + (entry >> 11 & 0x7fe0) as usize;
        let index = |entry: u32| (entry & 0x7ff) as usize;
        let [shader, storage, constant] =
            [0xb, 0xd, 0xf].map(|at| usize::from(read::<u8>(layout + at)));
        let mut at = layout + 0x18;
        for k in 0..shader {
            if k + 4 < shader {
                let ahead_i = index(read::<u32>(at + 16));
                _mm_prefetch::<_MM_HINT_T0>((owner + 8 * ahead_i - SHADER_VIEWS) as *const i8);
            }
            let entry: u32 = read(at);
            at += 4;
            let i = index(entry);
            let held = owner + 8 * i - SHADER_VIEWS;
            let dynamic = owner + 2 * i - DYNAMIC_VIEWS;
            let mut object: usize = read(held);
            let size: u16 = read(dynamic);
            if size != 0 {
                write(dynamic, 0u16);
                object = refresh_view(owner, i, object, usize::from(size));
                write(held, object);
            }
            pending.push(
                if object != 0 {
                    object + VIEW_SLOT
                } else {
                    null_view(base, entry, NULL_SHADER_VIEWS)
                },
                slot(entry),
            );
        }
        for k in 0..storage {
            if k + 4 < storage {
                let ahead_i = index(read::<u32>(at + 16));
                _mm_prefetch::<_MM_HINT_T0>((owner + 8 * ahead_i - STORAGE_VIEWS) as *const i8);
            }
            let entry: u32 = read(at);
            at += 4;
            let object: usize = read(owner + 8 * index(entry) - STORAGE_VIEWS);
            pending.push(
                if object != 0 {
                    object + VIEW_SLOT
                } else {
                    null_view(base, entry, NULL_STORAGE_VIEWS)
                },
                slot(entry),
            );
        }
        let null_const = base + NULL_CONSTANTS;
        let refresh_const: Refresh = std::mem::transmute(base + REFRESH_CONSTANTS);
        for k in 0..constant {
            if k + 4 < constant {
                let ahead_i = index(read::<u32>(at + 16));
                _mm_prefetch::<_MM_HINT_T0>((owner + 8 * ahead_i - CONSTANT_VIEWS) as *const i8);
            }
            let entry: u32 = read(at);
            at += 4;
            let i = index(entry);
            let held = owner + 8 * i - CONSTANT_VIEWS;
            let dynamic = owner + 2 * i - DYNAMIC_CONSTANTS;
            let mut object: usize = read(held);
            let size: u16 = read(dynamic);
            if size != 0 {
                write(dynamic, 0u16);
                object = refresh_const(owner, i, object, usize::from(size));
                write(held, object);
            }
            pending.push(
                if object != 0 {
                    object + CONSTANT_SLOT
                } else {
                    null_const
                },
                slot(entry),
            );
        }
        if pending.count != 0 {
            pending.flush();
        }
    }
}

#[inline(always)]
unsafe fn shown(at: usize) -> u64 {
    unsafe {
        let mirror = title(MIRROR);
        let start: usize = read(mirror);
        let offset = at.wrapping_sub(start);
        let at = if at >= start && offset < read::<usize>(mirror + 8) {
            offset + read::<usize>(mirror + 16)
        } else {
            at
        };
        at as u64
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn copy(to: usize, from: usize, bytes: usize) {
    unsafe {
        if bytes < 32 || bytes > 1024 {
            std::arch::asm!(
                "rep movsb",
                inout("rcx") bytes => _,
                inout("rdi") to => _,
                inout("rsi") from => _,
                options(nostack, preserves_flags)
            );
            return;
        }
        let tail = bytes - 32;
        let last = _mm256_loadu_si256((from + tail) as *const __m256i);
        let mut at = 0;
        while at < tail {
            _mm256_storeu_si256(
                (to + at) as *mut __m256i,
                _mm256_loadu_si256((from + at) as *const __m256i),
            );
            at += 32;
        }
        _mm256_storeu_si256((to + tail) as *mut __m256i, last);
    }
}

#[target_feature(enable = "avx2")]
unsafe extern "win64" fn refresh_view(
    owner: usize,
    index: usize,
    held: usize,
    size: usize,
) -> usize {
    unsafe {
        let allocate: Allocate = std::mem::transmute(title(ALLOCATE));
        let replace: ReplaceView = std::mem::transmute(title(REPLACE_VIEW));
        let room = allocate(owner - CONTEXT, size as u32, 16);
        copy(room, held, size);
        replace(owner - CONTEXT, index, room, 0);
        let record = owner + 32 * index + VIEW_RECORDS;
        staged::raw(read(record + VIEW_SLOT), shown(room), size as u64);
        record
    }
}

#[target_feature(enable = "avx2")]
unsafe extern "win64" fn bind_buffer(
    owner: usize,
    binding: u32,
    address: u64,
    bytes: u64,
    stride: u64,
    format: u8,
) {
    unsafe {
        if is_handle(address) {
            let original: BindBuffer = std::mem::transmute(BIND_BUFFER.load(Ordering::Relaxed));
            return original(owner, binding, address, bytes, stride, format);
        }
        let index = (binding as u16 >> 2) as usize;
        let record = owner + 32 * index + VIEW_RECORDS;
        write(owner + 8 * index - SHADER_VIEWS, record);
        let count = if stride != 0 {
            bytes / stride
        } else {
            let bits = if format as i8 > 0 {
                read::<u32>(title(FORMAT_BITS) + 4 * (usize::from(format) - 1))
            } else {
                0
            };
            if bits < 8 {
                1
            } else {
                bytes / u64::from(bits >> 3)
            }
        };
        staged::buffer(
            read(record + VIEW_SLOT),
            shown(address as usize),
            bytes,
            u32::from(format),
            count as u32,
            stride as u32,
        );
        let stages = owner - STAGES;
        write(stages, read::<u64>(stages) | 1 << (binding & 3));
    }
}

#[target_feature(enable = "avx2")]
unsafe extern "win64" fn bind_constants(
    owner: usize,
    binding: u32,
    start: u64,
    offset: u32,
    size: u64,
) {
    unsafe {
        let index = (binding as u16 >> 2) as usize;
        let record = owner + 64 * index - CONSTANT_RECORDS;
        write(record + 0x8, (size >> 4) as u32);
        write(
            record + 0xc,
            (read::<u32>(record + 0xc) & 0xffff_f000 | 0x10) as u16,
        );
        write(record + 0x14, offset);
        write(record + 0x20, 0u64);
        let rounded = (size as u32).wrapping_add(15) & !15;
        staged::constants(
            read(record + CONSTANT_SLOT),
            start.wrapping_add(u64::from(offset)),
            u64::from(rounded),
        );
        let stages = owner - STAGES;
        write(stages, read::<u64>(stages) | 0x1000 << (binding & 3));
        write(owner + 8 * index - CONSTANT_VIEWS, record);
    }
}

#[target_feature(enable = "avx2")]
unsafe extern "win64" fn clear_bindings(context: usize) {
    unsafe {
        if !context.is_multiple_of(64) {
            let original: Clear = std::mem::transmute(CLEAR_BINDINGS.load(Ordering::Relaxed));
            return original(context);
        }
        let zero = _mm256_setzero_si256();
        for (start, bytes) in BINDINGS {
            for at in (start..start + bytes).step_by(32) {
                _mm256_store_si256((context + at) as *mut __m256i, zero);
            }
        }
        track::cleared(context);
        write(context + 0x20, 0xff_ffff_ffffu64);
    }
}

#[target_feature(enable = "avx2")]
unsafe extern "win64" fn drop_bindings(context: usize) {
    unsafe {
        if track::still_clear(context) {
            write(context + 0x20, 0xff_ffff_ffffu64);
        } else {
            clear_bindings(context);
        }
        let drop_block: DropBlock = std::mem::transmute(title(DROP_BLOCK));
        for line in BLOCKS.step_by(64) {
            let half = |at: usize| _mm256_loadu_si256((context + line + at) as *const __m256i);
            let any = _mm256_or_si256(half(0), half(32));
            if _mm256_testz_si256(any, any) != 0 {
                continue;
            }
            for at in (line..line + 64).step_by(8) {
                let block: usize = read(context + at);
                if block != 0 {
                    drop_block(context, block);
                    write(context + at, 0usize);
                }
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn page_node(at: usize) -> (usize, usize, u32) {
    unsafe {
        let mut lines = [_mm256_setzero_si256(); 2];
        let first = at & !31;
        lines[0] = _mm256_stream_load_si256(first as *const __m256i);
        if at + 20 > first + 32 {
            lines[1] = _mm256_stream_load_si256((first + 32) as *const __m256i);
        }
        let node = lines.as_ptr() as usize + (at - first);
        (read(node), read(node + 8), read(node + 16))
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn renew_page(owner: usize, context: usize, start: *mut usize, room: *mut usize) -> usize {
    unsafe {
        let next: NextPage = std::mem::transmute(title(NEXT_PAGE));
        let page = next(context);
        if page == 0 {
            return 0;
        }
        let reached: AwaitPage = std::mem::transmute(title(AWAIT_PAGE));
        let mut at: usize = read(page + 0x48);
        while at != 0 {
            let (after, fence, value) = page_node(at);
            reached(fence, value);
            at = after;
        }
        let base: usize = read(page + 0x10);
        let bytes = read::<u32>(title(PAGE_BYTES)) as usize;
        start.write(base);
        let (node, left) = if owner != 0 {
            let node = base + bytes - PAGE_NODE;
            write(node, 0usize);
            write(node + 8, owner);
            write(node + 16, read::<u32>(owner + 8));
            (node, bytes - PAGE_NODE)
        } else {
            (0, bytes)
        };
        write(page + 0x48, node);
        room.write(left);
        page
    }
}

#[target_feature(enable = "avx2")]
unsafe extern "win64" fn take_page(owner: usize, start: *mut usize, room: *mut usize) -> usize {
    unsafe { renew_page(read(owner + 8), owner - CONTEXT, start, room) }
}

#[target_feature(enable = "avx2")]
unsafe extern "win64" fn take_shared_page(
    owner: usize,
    start: *mut usize,
    room: *mut usize,
) -> usize {
    unsafe { renew_page(read(owner + 8), owner - SHARED_CONTEXT, start, room) }
}

struct Expected {
    count: usize,
    resources: [MaybeUninit<usize>; AHEAD],
}

impl Expected {
    #[inline(always)]
    fn new() -> Self {
        Self {
            count: 0,
            resources: [MaybeUninit::uninit(); AHEAD],
        }
    }

    #[inline(always)]
    unsafe fn push(&mut self, resource: usize) {
        unsafe { _mm_prefetch::<_MM_HINT_T0>((resource + RESOURCE_INDEX) as *const i8) };
        self.resources[self.count].write(resource);
        self.count += 1;
    }

    #[inline(always)]
    unsafe fn states(&mut self, context: usize) {
        if self.count < 2 {
            return;
        }
        unsafe {
            let states: usize = read(title(RESOURCE_STATES));
            let slot = 8 * read::<u32>(context + STATE_SLOT) as usize;
            let held = std::slice::from_raw_parts_mut(
                self.resources.as_mut_ptr().cast::<usize>(),
                self.count,
            );
            for at in held.iter_mut() {
                *at = states + 8 * usize::from(read::<u16>(*at + RESOURCE_INDEX)) - 8;
                _mm_prefetch::<_MM_HINT_T0>(*at as *const i8);
            }
            for &at in held.iter() {
                let state: usize = read(at);
                _mm_prefetch::<_MM_HINT_T0>(state.wrapping_add(SUBRESOURCES) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(state.wrapping_add(CONTEXT_STATE + slot) as *const i8);
            }
        }
    }
}

unsafe fn open_each(first: usize) {
    unsafe {
        if first != 0 {
            return track::open(first);
        }
        let original: BarrierList = std::mem::transmute(OPEN_BARRIERS.load(Ordering::Relaxed));
        original(first)
    }
}

unsafe extern "win64" fn open_barriers(first: usize) {
    if SENDING.load(Ordering::Relaxed) {
        aside::run(|| unsafe { open_each(first) });
    } else {
        unsafe { open_each(first) };
    }
}

unsafe extern "win64" fn expect_list(list: usize) {
    unsafe {
        SENDING.store(true, Ordering::Relaxed);
        let original: Phase = std::mem::transmute(title(EXPECT_LIST));
        original(list);
    }
}

unsafe extern "win64" fn run_phase(phase: usize) {
    unsafe {
        SENDING.store(false, Ordering::Relaxed);
        aside::drain();
        let original: Phase = std::mem::transmute(title(RUN_PHASE));
        original(phase);
    }
}

unsafe extern "win64" fn close_barriers(first: usize) {
    unsafe {
        track::close(first);
    }
}

#[inline(never)]
unsafe extern "win64" fn expect_group(owner: usize, resource: usize) {
    unsafe {
        if read::<u8>(resource + 0x10) & 4 != 0 {
            return;
        }
        let group: usize = read(resource + 0x30);
        let context = owner - CONTEXT;
        if group == 0 || read::<u8>(group) & 7 != 2 || read::<u8>(context + GROUPED) != 1 {
            return;
        }
        let mut expected = Expected::new();
        for i in 0..(read::<u32>(group + 0x14) as usize).min(AHEAD) {
            expected.push(read(group + 0x18 + 8 * i));
        }
        expected.states(context);
    }
}

unsafe extern "win64" fn transition(
    owner: usize,
    resource: usize,
    before: usize,
    after: usize,
    range: usize,
) {
    unsafe {
        if before as u16 == GROUP_STATE && after as u16 != GROUP_STATE {
            expect_group(owner, resource);
        }
        let original: Transition = std::mem::transmute(TRANSITION.load(Ordering::Relaxed));
        original(owner, resource, before, after, range)
    }
}
