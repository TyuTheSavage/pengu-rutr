mod blocks;
mod lighting;
mod passes;
mod relocate;
mod replay;

const BUILT: usize = 5;
pub const WIDEST: usize = 8;

const BUILT_CONTEXT_IDS: usize = 12;
const CONTEXT_IDS: usize = 24;

const ASYNC_SLOT_BASE: u8 = 5;
const ASYNC_SLOTS: usize = 10;
const EXPANDED_FENCE_RANGE: [u8; 6] = [0x8D, 0x48, 0xF1, 0x83, 0xF9, 0xF5];

const BUILT_ASYNC_FENCE_SLOTS: usize = 11;
const ASYNC_FENCE_SLOTS: usize = 16;

const ASYNC_RING_STRIDE: usize = 0x210;
const ASYNC_RING_SENTINEL: u64 = 0xFF00_0000_0000_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum AsyncCompute {
    #[default]
    Keep,
    Off,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum By {
    Slot,
    Worker,
    Thread,
    Rank,
    ContextId,
    AsyncSlot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fill {
    Zero,
    Ones,
    Copy,
}

#[derive(Debug, Clone, Copy)]
struct Table {
    rva: usize,
    len: usize,
    stride: usize,
    rows: &'static [usize],
    by: By,
    fill: Fill,
    sites: u32,
    extra: &'static [u32],
    fields: &'static [(u32, i32)],
    fix: &'static [usize],
}

#[derive(Debug, Clone, Copy)]
struct Site {
    rva: usize,
    old: &'static [u8],
}

#[derive(Debug, Clone, Copy)]
struct CallSite {
    rva: usize,
    target: usize,
}

const fn call(rva: usize, target: usize) -> CallSite {
    let displacement = target as i64 - rva as i64 - 5;
    assert!(i32::MIN as i64 <= displacement && displacement <= i32::MAX as i64);
    CallSite { rva, target }
}

impl CallSite {
    fn expected(self) -> [u8; 5] {
        let offset = (self.target as i64 - self.rva as i64 - 5) as i32;
        let [a, b, c, d] = offset.to_le_bytes();
        [0xE8, a, b, c, d]
    }
}

const WORKER_BYTES: usize = 0x730;
const WORKER_ROW: isize = (BUILT * WORKER_BYTES) as isize;

#[derive(Debug, Clone, Copy)]
struct SlotViewports {
    table: usize,
    create: usize,
    refresh: usize,
    allocate: usize,
    size: usize,
}

#[derive(Debug, Clone, Copy)]
struct Allocation {
    alloc: usize,
    free: usize,
    size: u32,
}

impl Allocation {
    const fn new(alloc: usize, free: usize, size: u32) -> Self {
        Self { alloc, free, size }
    }

    fn sites(self) -> [(usize, u8); 2] {
        [(self.alloc, 0xB9), (self.free, 0xBA)]
    }
}

#[derive(Debug, Clone, Copy)]
struct AsyncQueue {
    allocation: Allocation,
    construct: CallSite,
    events_at: usize,
    event_create: usize,
    rings_at: usize,
    ring_count_at: usize,
    turns: &'static [(Site, &'static [u8])],
    allocate: usize,
    release: usize,
}

#[derive(Debug, Clone, Copy)]
struct ContextIds {
    init: Site,
    alloc: Site,
    release: Site,
}

#[derive(Debug, Clone, Copy)]
struct AsyncSlots {
    init: Site,
    alloc: Site,
    free: Site,
    fence_ranges: [Site; 2],
}

#[derive(Debug, Clone, Copy)]
struct TrackRecord {
    alloc_scale: Site,
    alloc_base_a: Site,
    alloc_base_b: Site,
    shift_sites: [Site; 6],
    epoch_sites: [Site; 6],
}

#[derive(Debug, Clone, Copy)]
struct Particles {
    allocation: Allocation,
    constructor: usize,
    arrays: [(usize, usize, u8); 3],
    uses: &'static [(usize, usize)],
}

#[derive(Debug, Clone, Copy)]
struct Subrender {
    tables: &'static [Table],
    wait_semaphores: usize,
    semaphore_create: usize,
    replay: &'static [(usize, u32)],
    dirty_words: usize,
    run_phases: usize,
    count: Site,
    worker_affinity: Site,
    index_store: Site,
    tag_index: Site,
    rank_bounds: [Site; 3],
    async_compute: Site,
    async_queue: AsyncQueue,
    context_slots: Site,
    context_ids: ContextIds,
    async_slots: AsyncSlots,
    track_record: TrackRecord,
    track_slots: [Site; 6],
    shadow_views: [Site; 2],
    track_made: CallSite,
    workers: &'static [(CallSite, &'static [isize])],
    staging: CallSite,
    slot_viewports: SlotViewports,
    grown: &'static [(Allocation, u32)],
    reset: (usize, usize),
    particles: Particles,
    flag_at: usize,
    index_at: usize,
    added: &'static [u8],
}

include!("tables.rs");

const WIDER_TURNS: &[(Site, &[u8])] = &[
    (Site { rva: 0x13_31A8, old: &[0x48, 0x8B, 0x8C, 0xCE, 0x30, 0x08, 0x00, 0x00] }, &[0x48, 0x8B, 0x8C, 0xCE, 0x30, 0x10, 0x00, 0x00]),
    (Site { rva: 0x247_AA6B, old: &[0x48, 0x89, 0x86, 0x30, 0x08, 0x00, 0x00] }, &[0x48, 0x89, 0x86, 0x30, 0x10, 0x00, 0x00]),
    (Site { rva: 0x247_AA77, old: &[0x48, 0x89, 0x86, 0x38, 0x08, 0x00, 0x00] }, &[0x48, 0x89, 0x86, 0x38, 0x10, 0x00, 0x00]),
    (Site { rva: 0x247_AA83, old: &[0x48, 0x89, 0x86, 0x40, 0x08, 0x00, 0x00] }, &[0x48, 0x89, 0x86, 0x40, 0x10, 0x00, 0x00]),
    (Site { rva: 0x247_AA8F, old: &[0x48, 0x89, 0x86, 0x48, 0x08, 0x00, 0x00] }, &[0x48, 0x89, 0x86, 0x48, 0x10, 0x00, 0x00]),
    (Site { rva: 0x247_AA9B, old: &[0x48, 0x89, 0x86, 0x50, 0x08, 0x00, 0x00] }, &[0x48, 0x89, 0x86, 0x50, 0x10, 0x00, 0x00]),
    (Site { rva: 0x247_AAA7, old: &[0x48, 0x89, 0x86, 0x58, 0x08, 0x00, 0x00] }, &[0x48, 0x89, 0x86, 0x58, 0x10, 0x00, 0x00]),
    (Site { rva: 0x248_BE81, old: &[0x48, 0x8B, 0x8E, 0x30, 0x08, 0x00, 0x00] }, &[0x48, 0x8B, 0x8E, 0x30, 0x10, 0x00, 0x00]),
    (Site { rva: 0x248_BE8D, old: &[0x48, 0x8B, 0x8E, 0x38, 0x08, 0x00, 0x00] }, &[0x48, 0x8B, 0x8E, 0x38, 0x10, 0x00, 0x00]),
    (Site { rva: 0x248_BE99, old: &[0x48, 0x8B, 0x8E, 0x40, 0x08, 0x00, 0x00] }, &[0x48, 0x8B, 0x8E, 0x40, 0x10, 0x00, 0x00]),
    (Site { rva: 0x248_BEA5, old: &[0x48, 0x8B, 0x8E, 0x48, 0x08, 0x00, 0x00] }, &[0x48, 0x8B, 0x8E, 0x48, 0x10, 0x00, 0x00]),
    (Site { rva: 0x248_BEB1, old: &[0x48, 0x8B, 0x8E, 0x50, 0x08, 0x00, 0x00] }, &[0x48, 0x8B, 0x8E, 0x50, 0x10, 0x00, 0x00]),
    (Site { rva: 0x248_BEBD, old: &[0x48, 0x8B, 0x8E, 0x58, 0x08, 0x00, 0x00] }, &[0x48, 0x8B, 0x8E, 0x58, 0x10, 0x00, 0x00]),
    (Site { rva: 0x4FB_0A18, old: &[0x48, 0x8B, 0x8C, 0xF8, 0x30, 0x08, 0x00, 0x00] }, &[0x48, 0x8B, 0x8C, 0xF8, 0x30, 0x10, 0x00, 0x00]),
    (Site { rva: 0x4FD_FDAA, old: &[0x41, 0x83, 0xE1, 0x3F] }, &[0x41, 0x83, 0xE1, 0x7F]),
    (Site { rva: 0x4FD_FE5F, old: &[0x8D, 0x73, 0x40, 0x48, 0xB8, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0x00, 0x00, 0x48, 0xC7, 0x47, 0x18, 0x00, 0x00, 0x00, 0x00, 0x48, 0x09, 0xC6] }, &[0x8D, 0xB3, 0x80, 0x00, 0x00, 0x00, 0xB8, 0xFF, 0x00, 0x00, 0x00, 0x48, 0xC1, 0xE0, 0x28, 0x48, 0x83, 0x67, 0x18, 0x00, 0x48, 0x09, 0xC6, 0x90]),
    (Site { rva: 0x4FD_FF7D, old: &[0x4B, 0x8B, 0x8C, 0xC6, 0x28, 0x08, 0x00, 0x00] }, &[0x4B, 0x8B, 0x8C, 0xC6, 0x28, 0x10, 0x00, 0x00]),
    (Site { rva: 0x537_8C8D, old: &[0x41, 0x83, 0xE0, 0x3F] }, &[0x41, 0x83, 0xE0, 0x7F]),
    (Site { rva: 0x537_8D1A, old: &[0x4B, 0x8B, 0x8C, 0xCE, 0x30, 0x08, 0x00, 0x00] }, &[0x4B, 0x8B, 0x8C, 0xCE, 0x30, 0x10, 0x00, 0x00]),
    (Site { rva: 0x55A_CD47, old: &[0x49, 0x83, 0xF8, 0x3F] }, &[0x49, 0x83, 0xF8, 0x7F]),
];

const SUBRENDER_1_0_2_1: Subrender = Subrender {
    tables: TABLES,
    wait_semaphores: SEMAPHORE_TABLE,
    semaphore_create: 0x166_2430,
    replay: REPLAY,
    dirty_words: DIRTY_TABLE,
    run_phases: 0x43C_38A0,
    count: Site {
        rva: 0x43C_38DC,
        old: &[0xC7, 0x05, 0x7A, 0x9D, 0x87, 0x05, 0x05, 0x00, 0x00, 0x00],
    },
    worker_affinity: Site {
        rva: 0x43C_3977,
        old: &[0xC7, 0x44, 0x24, 0x20, 0x00, 0x1F, 0x00, 0x00],
    },
    index_store: Site {
        rva: 0x43C_41DB,
        old: &[0xC6, 0x80, 0x10, 0x11, 0x00, 0x00, 0x01],
    },
    tag_index: Site {
        rva: 0x3_7A5D,
        old: &[0x44, 0x0F, 0xB6, 0x90, 0x94, 0x12, 0x00, 0x00],
    },
    rank_bounds: [
        Site {
            rva: 0x55C_C060,
            old: &[0x41, 0x83, 0xF9, 0x04],
        },
        Site {
            rva: 0x55C_C066,
            old: &[0x41, 0x83, 0xFA, 0x04],
        },
        Site {
            rva: 0x4DE_B657,
            old: &[0x48, 0x83, 0xF8, 0x04],
        },
    ],
    async_compute: Site {
        rva: 0x19F_4F78,
        old: &[0xC6, 0x05, 0xDA, 0xE9, 0xF4, 0x08, 0x01],
    },
    context_slots: Site {
        rva: 0x247_0CE4,
        old: &[0xC6, 0x05, 0x91, 0xCE, 0x16, 0x05, 0x1F],
    },
    context_ids: ContextIds {
        init: Site {
            rva: 0x247_116E,
            old: &[0x66, 0xC7, 0x05, 0x41, 0x6D, 0x17, 0x05, 0xFF, 0x0F],
        },
        alloc: Site {
            rva: 0x5EB_21B0,
            old: &[
                0x66, 0x8B, 0x15, 0x01, 0x5D, 0x73, 0x01, 0xC4, 0xE2, 0x38, 0xF3, 0xDA, 0x41, 0x89,
            ],
        },
        release: Site {
            rva: 0x247_51C0,
            old: &[
                0x8A, 0x81, 0x90, 0x21, 0x01, 0x00, 0xBA, 0x01, 0x00, 0x00, 0x00, 0xC4, 0xE2, 0x79,
            ],
        },
    },
    async_slots: AsyncSlots {
        init: Site {
            rva: 0x247_1140,
            old: &[0xC6, 0x05, 0xCE, 0x6A, 0x17, 0x05, 0x3F],
        },
        alloc: Site {
            rva: 0x1C2_B7B1,
            old: &[
                0x8A, 0x0D, 0x5E, 0xC4, 0x9B, 0x05, 0x89, 0xCA, 0x41, 0x89, 0xC8, 0x89, 0xC8, 0xF6,
                0xDA, 0x20, 0xCA, 0x41, 0x28, 0xD0, 0xF0, 0x44, 0x0F, 0xB0, 0x05, 0x47, 0xC4, 0x9B,
                0x05, 0x38, 0xC1, 0x89, 0xC1, 0x75, 0xE3, 0x48, 0x85, 0xF6, 0x0F, 0xB6, 0xC2, 0xB2,
                0x0C, 0x48, 0x8D, 0x8E, 0x00, 0x23, 0x01, 0x00, 0x0F, 0x94, 0xC3, 0xF3, 0x0F, 0xBD,
                0xC0, 0x83, 0xC0, 0xE8, 0x28, 0xC2,
            ],
        },
        free: Site {
            rva: 0x247_53BE,
            old: &[
                0x8A, 0x86, 0x00, 0x23, 0x01, 0x00, 0x04, 0xFB, 0xC4, 0xE2, 0x79, 0xF7, 0xC2, 0xF0,
                0x08, 0x05, 0x43, 0x28, 0x17, 0x05,
            ],
        },
        fence_ranges: [
            Site {
                rva: 0x4DA_D00A,
                old: &[0x8D, 0x48, 0xF5, 0x83, 0xF9, 0xF9],
            },
            Site {
                rva: 0x4FB_0A5D,
                old: &[0x8D, 0x48, 0xF5, 0x83, 0xF9, 0xF9],
            },
        ],
    },
    track_record: TrackRecord {
        alloc_scale: Site {
            rva: 0x48_D845,
            old: &[0x8D, 0x04, 0xBD, 0x00, 0x00, 0x00, 0x00],
        },
        alloc_base_a: Site {
            rva: 0x48_D84F,
            old: &[0x48, 0x8D, 0x14, 0xC5, 0x84, 0x00, 0x00, 0x00],
        },
        alloc_base_b: Site {
            rva: 0x48_D857,
            old: &[0x48, 0x8D, 0x04, 0xC5, 0x87, 0x00, 0x00, 0x00],
        },
        shift_sites: [
            Site {
                rva: 0x48_D9BB,
                old: &[0xC1, 0xE2, 0x05],
            },
            Site {
                rva: 0x16_4EA7,
                old: &[0xC1, 0xE2, 0x05],
            },
            Site {
                rva: 0x193_E0A9,
                old: &[0xC1, 0xE1, 0x05],
            },
            Site {
                rva: 0x193_E0DE,
                old: &[0xC1, 0xE1, 0x05],
            },
            Site {
                rva: 0x50A_62BE,
                old: &[0xC1, 0xE1, 0x05],
            },
            Site {
                rva: 0x50A_646C,
                old: &[0xC1, 0xE1, 0x05],
            },
        ],
        epoch_sites: [
            Site {
                rva: 0x4DB_D748,
                old: &[0x41, 0x8B, 0x5C, 0xAD, 0x50],
            },
            Site {
                rva: 0x4DB_D7F2,
                old: &[0x41, 0x89, 0x74, 0xAD, 0x50],
            },
            Site {
                rva: 0x4DB_E4EA,
                old: &[0x47, 0x8B, 0x6C, 0xBE, 0x50],
            },
            Site {
                rva: 0x4DB_E584,
                old: &[0x43, 0x89, 0x6C, 0xBE, 0x50],
            },
            Site {
                rva: 0x153_31EE,
                old: &[0x41, 0x89, 0x54, 0x82, 0x50],
            },
            Site {
                rva: 0x153_3215,
                old: &[0x41, 0x89, 0x54, 0x80, 0x50],
            },
        ],
    },
    track_slots: [
        Site {
            rva: 0x4DB_D74D,
            old: &[0x4D, 0x8B, 0x64, 0xFD, 0x00],
        },
        Site {
            rva: 0x4DB_D7E0,
            old: &[0x4D, 0x89, 0x64, 0xFD, 0x00],
        },
        Site {
            rva: 0x4DB_D7E9,
            old: &[0x49, 0xC7, 0x44, 0xFD, 0x28, 0x00, 0x00, 0x00, 0x00],
        },
        Site {
            rva: 0x4DB_E4EF,
            old: &[0x4B, 0x8B, 0x5C, 0xE6, 0x28],
        },
        Site {
            rva: 0x4DB_E572,
            old: &[0x4B, 0x89, 0x5C, 0xE6, 0x28],
        },
        Site {
            rva: 0x4DB_E57C,
            old: &[0x4B, 0xC7, 0x04, 0xE6, 0x00, 0x00, 0x00, 0x00],
        },
    ],
    shadow_views: [
        Site {
            rva: 0x106_4B45,
            old: &[0x48, 0x8B, 0x04, 0x10, 0x4C, 0x8B, 0x24, 0xC8],
        },
        Site {
            rva: 0x106_5347,
            old: &[0x48, 0x8B, 0x04, 0x10, 0x4C, 0x8B, 0x3C, 0xC8],
        },
    ],
    track_made: call(0x48_D881, 0x5F4_0580),
    async_queue: AsyncQueue {
        allocation: Allocation::new(0x247_89AC, 0x248_B607, 0x860),
        construct: call(0x247_89C8, 0x247_A670),
        events_at: 0x1030,
        event_create: 0x19E_CD00,
        rings_at: 0x18,
        ring_count_at: 0x24,
        turns: WIDER_TURNS,
        allocate: 0x4F9_7130,
        release: 0x4D9_C130,
    },
    workers: &[
        (call(0x325_219D, 0x51D_17A0), &[0]),
        (call(0x32B_2E09, 0x51D_17A0), &[0]),
        (call(0x32B_439B, 0x51D_17A0), &[0]),
        (call(0x106_5E98, 0x51D_17A0), &[0]),
        (call(0x354_C846, 0x51D_17A0), &[0]),
        (call(0x106_5707, 0x5F4_0560), &[0]),
        (call(0x1D_C3DE, 0x51D_1B40), &[0]),
        (call(0x5D4_48D7, 0x51D_17A0), &[0]),
        (call(0x32B_5CB1, 0x51D_17A0), &[0]),
        (call(0x1D1_8650, 0x5F4_0560), &[0]),
        (call(0x5C0_C668, 0x51D_17A0), &[0]),
        (call(0x5C0_C6A4, 0x51D_17A0), &[0]),
        (call(0x5C0_C6E0, 0x51D_17A0), &[0]),
        (call(0x200_EC63, 0x535_5850), &[0]),
        (call(0x557_74CC, 0x535_5850), &[0]),
        (call(0xCD_FE4D, 0x5F4_0560), &[0]),
        (call(0x65_4996, 0x51D_1B40), &[-WORKER_ROW, 0, WORKER_ROW]),
    ],
    staging: call(0x247_92E5, 0x6_DE60),
    slot_viewports: SlotViewports {
        table: VIEWPORT_POINTERS_TABLE,
        create: 0x580_45B0,
        refresh: 0x249_3310,
        allocate: 0x4F9_7130,
        size: 0x730,
    },
    grown: &[
        (Allocation::new(0x1D8_86E7, 0x32B_0B04, 0x2B90), 0xC260),
        (Allocation::new(0x1D8_8669, 0x32B_9E34, 0x2BE0), 0xC2A0),
        (Allocation::new(0x1D8_85FF, 0x329_B604, 0x9960), 0xC290),
        (Allocation::new(0x1D8_81A5, 0x329_6154, 0x73C0), 0x1_1510),
    ],
    reset: (0x51_1AF0, RESET_TABLE),
    particles: Particles {
        allocation: Allocation::new(0x15E_08D1, 0x4AD_E444, 0x2_B7B0),
        constructor: 0x58A_4210,
        arrays: [(0x2_95E8, 4, 0xFF), (0x2_95FC, 4, 0xFF), (0x2_9610, 1, 0)],
        uses: PARTICLE_USES,
    },
    flag_at: 0x1110,
    index_at: 0x1294,
    added: &[21, 22, 23, 24, 25],
};

impl By {
    const fn original(self) -> usize {
        match self {
            Self::Slot => BUILT + 1,
            Self::Worker | Self::Thread | Self::Rank => BUILT,
            Self::ContextId => BUILT_CONTEXT_IDS,
            Self::AsyncSlot => BUILT_ASYNC_FENCE_SLOTS,
        }
    }

    const fn table(self, rva: usize, stride: usize, sites: u32, fill: Fill) -> Table {
        Table {
            rva,
            len: self.original() * stride,
            stride,
            rows: &[0],
            by: self,
            fill,
            sites,
            extra: &[],
            fields: &[],
            fix: &[],
        }
    }

    fn element(self, k: usize, index: u8) -> usize {
        match self {
            Self::Slot => usize::from(index) + 1,
            Self::Worker => usize::from(index),
            _ => self.original() + k,
        }
    }

    fn capacity(self, highest: u8) -> usize {
        match self {
            Self::Slot | Self::Worker => self.element(0, highest) + 1,
            Self::Thread | Self::Rank => 16,
            Self::ContextId => CONTEXT_IDS,
            Self::AsyncSlot => ASYNC_FENCE_SLOTS,
        }
    }
}

impl Table {
    fn moved(&self, highest: u8) -> relocate::Moved {
        let added = self.by.capacity(highest) - self.by.original();
        relocate::Moved {
            rva: self.rva as u32,
            len: self.len as u32,
            room: (self.len + added * self.stride) as u32,
            sites: self.sites,
            extra: self.extra,
            fields: self.fields,
        }
    }
}

fn worker_affinity_mask(threads: usize) -> u32 {
    debug_assert!((BUILT..=8).contains(&threads));
    ((1u32 << threads) - 1) << 8
}

fn alloc_bit_u32(mask: &std::sync::atomic::AtomicU32) -> u32 {
    use std::sync::atomic::Ordering;
    loop {
        let cur = mask.load(Ordering::Acquire);
        if cur == 0 {
            return u32::MAX;
        }
        let bit = cur.trailing_zeros();
        if mask
            .compare_exchange_weak(
                cur,
                cur & !(1u32 << bit),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            return bit;
        }
    }
}

fn release_bit_u32(mask: &std::sync::atomic::AtomicU32, id: u8) {
    use std::sync::atomic::Ordering;
    if usize::from(id) < CONTEXT_IDS {
        mask.fetch_or(1u32 << id, Ordering::Release);
    }
}

fn alloc_async_slot_from(mask: &std::sync::atomic::AtomicU16) -> u8 {
    use std::sync::atomic::Ordering;
    loop {
        let cur = mask.load(Ordering::Acquire);
        if cur == 0 {
            return ASYNC_SLOT_BASE - 1;
        }
        let bit = cur.trailing_zeros() as u8;
        if mask
            .compare_exchange_weak(
                cur,
                cur & !(1u16 << bit),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            return ASYNC_SLOT_BASE + bit;
        }
    }
}

fn release_async_slot_to(mask: &std::sync::atomic::AtomicU16, slot: u8) {
    use std::sync::atomic::Ordering;
    if let Some(bit) = slot.checked_sub(ASYNC_SLOT_BASE)
        && usize::from(bit) < ASYNC_SLOTS
    {
        mask.fetch_or(1u16 << bit, Ordering::Release);
    }
}

fn particle_arrays(s: &Subrender) -> ([(usize, usize, u8); 3], usize) {
    let all = usize::from(*s.added.iter().max().unwrap_or(&0)) + 1;
    let mut at = s.particles.allocation.size as usize;
    let arrays = s.particles.arrays.map(|(_, stride, fill)| {
        let array = (at, all * stride, fill);
        at += (all * stride).next_multiple_of(8);
        array
    });
    (arrays, at.next_multiple_of(16))
}

fn async_queue_size(s: &Subrender) -> usize {
    (s.async_queue.events_at + (usize::from(*s.added.iter().max().unwrap_or(&0)) + 2) * 8)
        .next_multiple_of(16)
        .max(s.async_queue.allocation.size as usize)
}

fn index_store_stub(s: &Subrender) -> Vec<u8> {
    let mut stub = s.index_store.old.to_vec();
    stub.extend([0x40, 0x80, 0xFE, BUILT as u8, 0x72, 0x04]);
    stub.extend([0x40, 0x80, 0xC6, s.added[0] - BUILT as u8]);
    stub.extend([0x40, 0x88, 0xB0]);
    stub.extend((s.index_at as u32).to_le_bytes());
    stub.push(0xC3);
    stub
}

fn tag_stub(s: &Subrender) -> Vec<u8> {
    let mut stub = s.tag_index.old.to_vec();
    stub.extend([0x41, 0x80, 0xFA, s.added[0], 0x72, 0x04]);
    stub.extend([0x41, 0x83, 0xEA, s.added[0] - BUILT as u8]);
    stub.push(0xC3);
    stub
}

struct PatchJournal {
    bytes: Vec<(usize, Vec<u8>)>,
    originals: Vec<&'static std::sync::atomic::AtomicUsize>,
}

impl PatchJournal {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            originals: Vec::new(),
        }
    }

    fn record_bytes(&mut self, addr: usize, original: &[u8]) {
        self.bytes.push((addr, original.to_vec()));
    }

    fn record_original(&mut self, slot: &'static std::sync::atomic::AtomicUsize) {
        self.originals.push(slot);
    }

    fn run<T, E>(
        &mut self,
        step: impl FnOnce(&mut Self) -> Result<T, E>,
        mut restore: impl FnMut(usize, &[u8]),
    ) -> Result<T, E> {
        match step(self) {
            Ok(val) => Ok(val),
            Err(err) => {
                self.rollback(&mut restore);
                Err(err)
            }
        }
    }

    fn rollback(&mut self, mut restore: impl FnMut(usize, &[u8])) {
        for (addr, original) in self.bytes.drain(..).rev() {
            restore(addr, &original);
        }
        for slot in self.originals.drain(..).rev() {
            slot.store(0, std::sync::atomic::Ordering::Release);
        }
    }
}

mod runtime {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{OnceLock, RwLock};

    use super::*;

    static CONTEXT_ID_MASK: AtomicU32 = AtomicU32::new((1u32 << CONTEXT_IDS) - 1);

    static ASYNC_SLOT_MASK: AtomicU16 = AtomicU16::new((1u16 << ASYNC_SLOTS) - 1);

    extern "win64" fn alloc_context_id(ctx: usize) {
        let id = alloc_bit_u32(&CONTEXT_ID_MASK);
        unsafe { ((ctx + 0x12190) as *mut u32).write(id) };
    }

    extern "win64" fn release_context_id(ctx: usize) {
        unsafe {
            let id = ((ctx + 0x12190) as *const u8).read();
            release_bit_u32(&CONTEXT_ID_MASK, id);
            ((ctx + 0x12190) as *mut u32).write(0x8080_8080);
        }
    }

    extern "win64" fn alloc_async_slot() -> u8 {
        alloc_async_slot_from(&ASYNC_SLOT_MASK)
    }

    extern "win64" fn free_async_slot(slot: u8) {
        release_async_slot_to(&ASYNC_SLOT_MASK, slot);
    }

    struct Live {
        table: &'static Subrender,
        base: usize,
        homes: Vec<usize>,
        added: &'static [u8],
    }

    static LIVE: OnceLock<Live> = OnceLock::new();

    impl Live {
        fn added_elements(&self, i: usize, mut each: impl FnMut(usize, usize)) {
            let t = &self.table.tables[i];
            let last = t.by.original() - 1;
            for &row in t.rows {
                let first = self.homes[i] + row;
                let mut visit = |n: usize| each(first + n * t.stride, first + last * t.stride);
                match t.by {
                    By::ContextId | By::AsyncSlot => {
                        (last + 1..t.by.capacity(0)).for_each(visit);
                    }
                    _ => {
                        for (k, &index) in self.added.iter().enumerate() {
                            visit(t.by.element(k, index));
                        }
                    }
                }
            }
        }
    }

    static TRACK: RwLock<Option<HashMap<usize, &'static [AtomicU64; 6]>>> = RwLock::new(None);

    #[derive(Default)]
    struct EntryHasher(u64);

    impl std::hash::Hasher for EntryHasher {
        fn finish(&self) -> u64 {
            self.0
        }
        fn write(&mut self, bytes: &[u8]) {
            for &b in bytes {
                self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
            }
        }
        fn write_usize(&mut self, i: usize) {
            self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    type NearMap =
        HashMap<usize, &'static [AtomicU64; 6], std::hash::BuildHasherDefault<EntryHasher>>;

    thread_local! {
        static NEAR: std::cell::RefCell<NearMap> = std::cell::RefCell::new(NearMap::default());
    }

    extern "win64" fn track_cell(entry: usize, slot: usize, kind: usize) -> *const AtomicU64 {
        let at = ((slot - BUILT) * 2 + kind).min(5);
        if let Some(cells) = NEAR.with(|near| near.borrow().get(&entry).copied()) {
            return &cells[at];
        }
        let known = TRACK
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|map| map.get(&entry).copied());
        let cells = known.unwrap_or_else(|| {
            let mut map = TRACK.write().unwrap_or_else(|e| e.into_inner());
            *map.get_or_insert_with(Default::default)
                .entry(entry)
                .or_insert_with(|| Box::leak(Box::new([const { AtomicU64::new(0) }; 6])))
        });
        NEAR.with(|near| near.borrow_mut().insert(entry, cells));
        &cells[at]
    }

    fn track_made(entry: usize, _: usize) {
        if let Some(cells) = TRACK
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|map| map.get(&entry))
        {
            for cell in cells.iter() {
                cell.store(0, Ordering::Relaxed);
            }
        }
    }

    #[repr(C, align(16))]
    struct View([u8; 32]);

    static SHADOW_VIEWS: RwLock<Option<HashMap<(usize, usize, usize), usize>>> = RwLock::new(None);

    extern "win64" fn shadow_view(row: usize, scaled: usize, index: usize) -> usize {
        let key = (row, scaled >> 4, index);
        let known = SHADOW_VIEWS
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|map| map.get(&key).copied());
        let view = known.unwrap_or_else(|| {
            let mut map = SHADOW_VIEWS.write().unwrap_or_else(|e| e.into_inner());
            *map.get_or_insert_with(Default::default)
                .entry(key)
                .or_insert_with(|| Box::leak(Box::new(View([0; 32]))) as *mut View as usize)
        });
        unsafe {
            let first = *((*(row as *const usize) + index * 8) as *const usize);
            std::ptr::copy_nonoverlapping(first as *const u8, view as *mut u8, 32);
        }
        view
    }

    unsafe extern "C" {
        fn victory_shadow_view_r12();
        fn victory_shadow_view_r15();
        fn victory_track_load_first();
        fn victory_track_store_first();
        fn victory_track_clear_second();
        fn victory_track_load_second();
        fn victory_track_store_second();
        fn victory_track_clear_first();
        fn victory_track_epoch_load_1();
        fn victory_track_epoch_store_1();
        fn victory_track_epoch_load_2();
        fn victory_track_epoch_store_2();
        fn victory_track_epoch_store_3();
        fn victory_track_epoch_store_4();
        fn victory_async_slot_alloc();
        fn victory_async_slot_free();
    }

    std::arch::global_asm!(
        "
        .globl victory_track_cell
    victory_track_cell:
        pushfq
        push rbp
        mov rbp, rsp
        push rcx
        push rdx
        push r8
        push r9
        push r10
        push r11
        lea rsp, [rsp - 0x80]
        and rsp, -16
        movups [rsp + 0x20], xmm0
        movups [rsp + 0x30], xmm1
        movups [rsp + 0x40], xmm2
        movups [rsp + 0x50], xmm3
        movups [rsp + 0x60], xmm4
        movups [rsp + 0x70], xmm5
        mov rcx, [rbp + 40]
        mov rdx, [rbp + 32]
        mov r8, [rbp + 24]
        call {cell}
        movups xmm0, [rsp + 0x20]
        movups xmm1, [rsp + 0x30]
        movups xmm2, [rsp + 0x40]
        movups xmm3, [rsp + 0x50]
        movups xmm4, [rsp + 0x60]
        movups xmm5, [rsp + 0x70]
        lea rsp, [rbp - 48]
        pop r11
        pop r10
        pop r9
        pop r8
        pop rdx
        pop rcx
        pop rbp
        popfq
        ret

        .globl victory_shadow_view
    victory_shadow_view:
        pushfq
        push rbp
        mov rbp, rsp
        push rcx
        push rdx
        push r8
        push r9
        push r10
        push r11
        lea rsp, [rsp - 0x80]
        and rsp, -16
        movups [rsp + 0x20], xmm0
        movups [rsp + 0x30], xmm1
        movups [rsp + 0x40], xmm2
        movups [rsp + 0x50], xmm3
        movups [rsp + 0x60], xmm4
        movups [rsp + 0x70], xmm5
        mov rcx, [rbp + 40]
        mov rdx, [rbp + 32]
        mov r8, [rbp + 24]
        call {view}
        movups xmm0, [rsp + 0x20]
        movups xmm1, [rsp + 0x30]
        movups xmm2, [rsp + 0x40]
        movups xmm3, [rsp + 0x50]
        movups xmm4, [rsp + 0x60]
        movups xmm5, [rsp + 0x70]
        lea rsp, [rbp - 48]
        pop r11
        pop r10
        pop r9
        pop r8
        pop rdx
        pop rcx
        pop rbp
        popfq
        ret

        .globl victory_shadow_view_r12
    victory_shadow_view_r12:
        pushfq
        cmp eax, 80
        jae 1f
        mov rax, [rax + rdx]
        mov r12, [rax + rcx*8]
        popfq
        ret
    1:  push rdx
        push rax
        push rcx
        call victory_shadow_view
        lea rsp, [rsp + 24]
        mov r12, rax
        popfq
        ret

        .globl victory_shadow_view_r15
    victory_shadow_view_r15:
        pushfq
        cmp eax, 80
        jae 1f
        mov rax, [rax + rdx]
        mov r15, [rax + rcx*8]
        popfq
        ret
    1:  push rdx
        push rax
        push rcx
        call victory_shadow_view
        lea rsp, [rsp + 24]
        mov r15, rax
        popfq
        ret

        .globl victory_track_load_first
    victory_track_load_first:
        cmp edi, 5
        jae 1f
        mov r12, [r13 + rdi*8]
        ret
    1:  push rax
        push r13
        push rdi
        push 0
        call victory_track_cell
        lea rsp, [rsp + 24]
        mov r12, [rax]
        pop rax
        ret

        .globl victory_track_store_first
    victory_track_store_first:
        cmp edi, 5
        jae 1f
        mov [r13 + rdi*8], r12
        ret
    1:  push rax
        push r13
        push rdi
        push 0
        call victory_track_cell
        lea rsp, [rsp + 24]
        mov [rax], r12
        pop rax
        ret

        .globl victory_track_clear_second
    victory_track_clear_second:
        pushfq
        cmp edi, 5
        jae 1f
        mov qword ptr [r13 + rdi*8 + 0x28], 0
        popfq
        ret
    1:  push rax
        push r13
        push rdi
        push 1
        call victory_track_cell
        lea rsp, [rsp + 24]
        mov qword ptr [rax], 0
        pop rax
        popfq
        ret

        .globl victory_track_load_second
    victory_track_load_second:
        cmp r12d, 5
        jae 1f
        mov rbx, [r14 + r12*8 + 0x28]
        ret
    1:  push rax
        push r14
        push r12
        push 1
        call victory_track_cell
        lea rsp, [rsp + 24]
        mov rbx, [rax]
        pop rax
        ret

        .globl victory_track_store_second
    victory_track_store_second:
        cmp r12d, 5
        jae 1f
        mov [r14 + r12*8 + 0x28], rbx
        ret
    1:  push rax
        push r14
        push r12
        push 1
        call victory_track_cell
        lea rsp, [rsp + 24]
        mov [rax], rbx
        pop rax
        ret

        .globl victory_track_clear_first
    victory_track_clear_first:
        pushfq
        cmp r12d, 5
        jae 1f
        mov qword ptr [r14 + r12*8], 0
        popfq
        ret
    1:  push rax
        push r14
        push r12
        push 0
        call victory_track_cell
        lea rsp, [rsp + 24]
        mov qword ptr [rax], 0
        pop rax
        popfq
        ret

        .globl victory_track_epoch_load_1
    victory_track_epoch_load_1:
        pushfq
        cmp ebp, 12
        jae 1f
        mov ebx, dword ptr [r13 + rbp*4 + 0x50]
        popfq
        ret
    1:  push rcx
        movzx ecx, word ptr [r13 + 0x80]
        lea rcx, [rcx + rcx*2]
        shl rcx, 6
        lea rcx, [r13 + rcx + 0x64]
        mov ebx, dword ptr [rcx + rbp*4]
        pop rcx
        popfq
        ret

        .globl victory_track_epoch_store_1
    victory_track_epoch_store_1:
        pushfq
        cmp ebp, 12
        jae 1f
        mov dword ptr [r13 + rbp*4 + 0x50], esi
        popfq
        ret
    1:  push rcx
        movzx ecx, word ptr [r13 + 0x80]
        lea rcx, [rcx + rcx*2]
        shl rcx, 6
        lea rcx, [r13 + rcx + 0x64]
        mov dword ptr [rcx + rbp*4], esi
        pop rcx
        popfq
        ret

        .globl victory_track_epoch_load_2
    victory_track_epoch_load_2:
        pushfq
        cmp r15d, 12
        jae 1f
        mov r13d, dword ptr [r14 + r15*4 + 0x50]
        popfq
        ret
    1:  push rcx
        movzx ecx, word ptr [r14 + 0x80]
        lea rcx, [rcx + rcx*2]
        shl rcx, 6
        lea rcx, [r14 + rcx + 0x64]
        mov r13d, dword ptr [rcx + r15*4]
        pop rcx
        popfq
        ret

        .globl victory_track_epoch_store_2
    victory_track_epoch_store_2:
        pushfq
        cmp r15d, 12
        jae 1f
        mov dword ptr [r14 + r15*4 + 0x50], ebp
        popfq
        ret
    1:  push rcx
        movzx ecx, word ptr [r14 + 0x80]
        lea rcx, [rcx + rcx*2]
        shl rcx, 6
        lea rcx, [r14 + rcx + 0x64]
        mov dword ptr [rcx + r15*4], ebp
        pop rcx
        popfq
        ret

        .globl victory_track_epoch_store_3
    victory_track_epoch_store_3:
        pushfq
        cmp eax, 12
        jae 1f
        mov dword ptr [r10 + rax*4 + 0x50], edx
        popfq
        ret
    1:  push rcx
        movzx ecx, word ptr [r10 + 0x80]
        lea rcx, [rcx + rcx*2]
        shl rcx, 6
        lea rcx, [r10 + rcx + 0x64]
        mov dword ptr [rcx + rax*4], edx
        pop rcx
        popfq
        ret

        .globl victory_track_epoch_store_4
    victory_track_epoch_store_4:
        pushfq
        cmp eax, 12
        jae 1f
        mov dword ptr [r8 + rax*4 + 0x50], edx
        popfq
        ret
    1:  push rcx
        movzx ecx, word ptr [r8 + 0x80]
        lea rcx, [rcx + rcx*2]
        shl rcx, 6
        lea rcx, [r8 + rcx + 0x64]
        mov dword ptr [rcx + rax*4], edx
        pop rcx
        popfq
        ret

        .globl victory_async_slot_alloc
    victory_async_slot_alloc:
        sub rsp, 0x28
        call {alloc_async}
        add rsp, 0x28
        movzx edx, al
        test rsi, rsi
        sete bl
        lea rcx, [rsi + 0x12300]
        ret

        .globl victory_async_slot_free
    victory_async_slot_free:
        push rcx
        sub rsp, 0x20
        movzx ecx, byte ptr [rsi + 0x12300]
        call {free_async}
        add rsp, 0x20
        pop rcx
        ret
        ",
        cell = sym track_cell,
        view = sym shadow_view,
        alloc_async = sym alloc_async_slot,
        free_async = sym free_async_slot,
    );

    static RUN_PHASES: AtomicUsize = AtomicUsize::new(0);

    extern "win64" fn run_phases(list: usize, b: usize, c: usize, d: usize) -> u64 {
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| {
            let Some(live) = LIVE.get() else { return };
            let s = live.table;
            for (i, t) in s.tables.iter().enumerate() {
                if t.fill == Fill::Copy {
                    live.added_elements(i, |element, last| unsafe {
                        std::ptr::copy_nonoverlapping(
                            last as *const u8,
                            element as *mut u8,
                            t.stride,
                        );
                        for &at in t.fix {
                            let pointer = (element + at) as *mut usize;
                            if let Some(inside) = pointer
                                .read()
                                .checked_sub(last)
                                .filter(|&inside| inside < t.stride)
                            {
                                pointer.write(element + inside);
                            }
                        }
                    });
                }
            }
            let create: extern "win64" fn(u32) -> usize =
                unsafe { std::mem::transmute(live.base + s.semaphore_create) };
            live.added_elements(s.wait_semaphores, |element, _| unsafe {
                (element as *mut usize).write(create(0))
            });
            replay::replay_for(live.added);
        });
        let original: extern "win64" fn(usize, usize, usize, usize) -> u64 =
            unsafe { std::mem::transmute(RUN_PHASES.load(Ordering::Acquire)) };
        original(list, b, c, d)
    }

    static RESET: AtomicUsize = AtomicUsize::new(0);

    extern "win64" fn reset(a: usize, b: usize, c: usize, d: usize) -> u64 {
        let original: extern "win64" fn(usize, usize, usize, usize) -> u64 =
            unsafe { std::mem::transmute(RESET.load(Ordering::Acquire)) };
        let result = original(a, b, c, d);
        if let Some(live) = LIVE.get() {
            let i = live.table.reset.1;
            let stride = live.table.tables[i].stride;
            live.added_elements(i, |element, _| unsafe {
                std::ptr::write_bytes(element as *mut u8, 0xFF, stride)
            });
        }
        result
    }

    fn copy_workers(first: usize, group: usize) {
        let Some(live) = LIVE.get() else { return };
        for &row in live.table.workers[group].1 {
            let last = first.wrapping_add_signed(row);
            for &index in live.added {
                let offset = (By::Worker.element(0, index) + 1 - BUILT) * WORKER_BYTES;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        last as *const u8,
                        (last + offset) as *mut u8,
                        WORKER_BYTES,
                    );
                }
            }
        }
    }

    fn start_staging(_: usize, _: usize) {
        let Some(live) = LIVE.get() else { return };
        let create: extern "win64" fn(usize) -> usize =
            unsafe { std::mem::transmute(live.base + live.table.staging.target) };
        live.added_elements(STAGING_TABLE, |element, _| {
            create(element);
        });
    }

    static VIEWPORTS_CREATE: AtomicUsize = AtomicUsize::new(0);
    static VIEWPORTS_REFRESH: AtomicUsize = AtomicUsize::new(0);

    fn slot_viewports() {
        let Some(live) = LIVE.get() else { return };
        let v = &live.table.slot_viewports;
        let table = live.homes[v.table] as *mut usize;
        unsafe {
            let last = table.add(BUILT + 1).read();
            if last == 0 {
                return;
            }
            let allocate: extern "win64" fn(usize) -> usize =
                std::mem::transmute(live.base + v.allocate);
            for &index in live.added {
                for entry in [usize::from(index) + 1, usize::from(index) + 2] {
                    let mut viewport = table.add(entry).read();
                    if viewport == 0 {
                        viewport = allocate(v.size);
                        if viewport == 0 {
                            continue;
                        }
                    }
                    std::ptr::copy_nonoverlapping(last as *const u8, viewport as *mut u8, v.size);
                    table.add(entry).write(viewport);
                }
            }
        }
    }

    extern "win64" fn viewports_create(a: usize, b: usize, c: usize, d: usize) -> u64 {
        let original: extern "win64" fn(usize, usize, usize, usize) -> u64 =
            unsafe { std::mem::transmute(VIEWPORTS_CREATE.load(Ordering::Acquire)) };
        let result = original(a, b, c, d);
        slot_viewports();
        result
    }

    extern "win64" fn viewports_refresh(a: usize, b: usize, c: usize, d: usize) -> u64 {
        let original: extern "win64" fn(usize, usize, usize, usize) -> u64 =
            unsafe { std::mem::transmute(VIEWPORTS_REFRESH.load(Ordering::Acquire)) };
        let result = original(a, b, c, d);
        slot_viewports();
        result
    }

    static PARTICLES: AtomicUsize = AtomicUsize::new(0);

    extern "win64" fn particles(this: usize, b: usize, c: usize, d: usize) -> usize {
        let original: extern "win64" fn(usize, usize, usize, usize) -> usize =
            unsafe { std::mem::transmute(PARTICLES.load(Ordering::Acquire)) };
        let result = original(this, b, c, d);
        if let Some(live) = LIVE.get() {
            for (at, bytes, fill) in particle_arrays(live.table).0 {
                unsafe { std::ptr::write_bytes((this + at) as *mut u8, fill, bytes) };
            }
        }
        result
    }

    extern "win64" fn async_queue(this: usize, b: usize, c: usize, d: usize) -> usize {
        let Some(live) = LIVE.get() else { return 0 };
        let q = &live.table.async_queue;
        let target = live.base + q.construct.target;
        unsafe {
            let constructor: extern "win64" fn(usize, usize, usize, usize) -> usize =
                std::mem::transmute(target);
            let result = constructor(this, b, c, d);
            let create: extern "win64" fn() -> usize =
                std::mem::transmute(live.base + q.event_create);
            for slot in BUILT + 1..(async_queue_size(live.table) - q.events_at) / 8 {
                ((this + q.events_at + slot * 8) as *mut usize).write(create());
            }
            let allocate: extern "win64" fn(usize) -> usize =
                std::mem::transmute(live.base + q.allocate);
            let release: extern "win64" fn(usize) = std::mem::transmute(live.base + q.release);
            let rings = allocate(ASYNC_SLOTS * ASYNC_RING_STRIDE);
            if rings == 0 {
                std::alloc::handle_alloc_error(std::alloc::Layout::new::<
                    [u8; ASYNC_SLOTS * ASYNC_RING_STRIDE],
                >());
            }
            for r in 0..ASYNC_SLOTS {
                let ring = rings + r * ASYNC_RING_STRIDE;
                for i in 0..64 {
                    ((ring + i * 8) as *mut u64).write(ASYNC_RING_SENTINEL);
                }
                ((ring + 0x200) as *mut u64).write(u64::MAX);
                ((ring + 0x208) as *mut u64).write(0);
            }
            let old = ((this + q.rings_at) as *const usize).read();
            ((this + q.rings_at) as *mut usize).write(rings);
            ((this + q.ring_count_at) as *mut u32).write(ASYNC_SLOTS as u32);
            if old != 0 {
                release(old);
            }
            result
        }
    }

    pub unsafe fn install(
        base: usize,
        threads: usize,
        keep_async: bool,
    ) -> Result<(), String> {
        let most = (BUILT + SUBRENDER_1_0_2_1.added.len().min(replay::MAX_ADDED)).min(8);
        if !(BUILT + 1..=most).contains(&threads) {
            return Err(format!(
                "recording threads: expected {} to {most} workers",
                BUILT + 1
            ));
        }
        let s = &SUBRENDER_1_0_2_1;
        let async_compute = if keep_async {
            AsyncCompute::Keep
        } else {
            AsyncCompute::Off
        };
        let added = &s.added[..threads - BUILT];
        let tls = pengvin_loader::title_tls_index()
            .ok_or("recording threads: the title's TLS index is not known")?;
        let highest = *s.added.iter().max().unwrap_or(&0);

        let moved: Vec<_> = s.tables.iter().map(|t| t.moved(highest)).collect();
        let homes = unsafe { relocate::move_data(base, &moved) }
            .map_err(|e| format!("recording threads: could not move the title's arrays: {e}"))?;
        let sites: u32 = s.tables.iter().map(|t| t.sites).sum();
        tracing::debug!(
            "recording threads: {} arrays moved, {sites} instructions aimed at them",
            s.tables.len()
        );
        let live = LIVE.get_or_init(|| Live {
            table: s,
            base,
            homes,
            added,
        });
        for (i, t) in s.tables.iter().enumerate() {
            if t.fill == Fill::Ones {
                live.added_elements(i, |element, _| unsafe {
                    std::ptr::write_bytes(element as *mut u8, 0xFF, t.stride)
                });
            }
        }

        let replayed = unsafe { place(s, base, tls, threads, async_compute) }
            .map_err(|e| format!("recording threads: {e}"))?;
        let async_label = match async_compute {
            AsyncCompute::Keep => "async compute kept",
            AsyncCompute::Off => "async compute off (experiments.recording_async_compute = false)",
        };
        tracing::info!(
            "recording threads: {threads} (index bytes {added:?} for the added ones), {replayed} setters reach each; {async_label}"
        );
        Ok(())
    }

    pub unsafe fn leave_async_off(base: usize) -> Result<(), String> {
        let site = &SUBRENDER_1_0_2_1.async_compute;
        let mut off = site.old.to_vec();
        *off.last_mut().unwrap() = 0;
        unsafe { pengvin_loader::detour::patch(base + site.rva, site.old, &off) }
            .map_err(|e| format!("async compute's switch at title+{:#x} not patched: {e}", site.rva))?;
        tracing::info!("recording threads: {BUILT}, the title's own; async compute off");
        Ok(())
    }

    const DETOUR_MAX_DISPLACED: usize = 19;

    struct Patcher<'a> {
        base: usize,
        journal: &'a mut PatchJournal,
    }

    impl<'a> Patcher<'a> {
        unsafe fn snapshot(&mut self, addr: usize, len: usize) {
            if len == 0 {
                return;
            }
            let orig = unsafe { std::slice::from_raw_parts(addr as *const u8, len) };
            self.journal.record_bytes(addr, orig);
        }

        fn ends(&self, starts: &[usize]) -> Result<Vec<(usize, usize)>, String> {
            let rvas: Vec<u32> = starts.iter().map(|&f| f as u32).collect();
            unsafe { relocate::function_ends(self.base, &rvas) }
                .iter()
                .zip(starts)
                .map(|(end, &start)| {
                    end.map(|end| (self.base + start, self.base + end as usize))
                        .ok_or_else(|| format!("title+{start:#x} is no function of the image"))
                })
                .collect()
        }

        unsafe fn patch(
            &mut self,
            what: &str,
            rva: usize,
            old: &[u8],
            new: &[u8],
        ) -> Result<(), String> {
            let addr = self.base + rva;
            unsafe { self.snapshot(addr, old.len()) };
            unsafe { pengvin_loader::detour::patch(addr, old, new) }
                .map_err(|e| format!("{what} at title+{rva:#x} not patched: {e}"))
        }

        unsafe fn detour(
            &mut self,
            what: &str,
            rva: usize,
            hook: usize,
            original: &'static AtomicUsize,
        ) -> Result<(), String> {
            let (start, end) = self.ends(&[rva])?[0];
            unsafe { self.snapshot(start, (end - start).min(DETOUR_MAX_DISPLACED)) };
            self.journal.record_original(original);
            unsafe { replay::detour_found(start, end, hook, original) }
                .map_err(|e| format!("{what} at title+{rva:#x} not placed: {e}"))
        }

        unsafe fn resize(&mut self, what: &str, allocation: Allocation, size: u32) -> Result<(), String> {
            for (rva, opcode) in allocation.sites() {
                let instruction = |bytes: u32| {
                    let [a, b, c, d] = bytes.to_le_bytes();
                    [opcode, a, b, c, d]
                };
                unsafe { self.patch(what, rva, &instruction(allocation.size), &instruction(size)) }?;
            }
            Ok(())
        }

        unsafe fn call_site(
            &mut self,
            what: &str,
            site: CallSite,
            hook: usize,
        ) -> Result<(), String> {
            let rva = site.rva;
            let addr = self.base + rva;
            let old = &site.expected();
            unsafe { self.snapshot(addr, old.len()) };
            unsafe { pengvin_loader::detour::call_site(addr, old, hook) }
                .map_err(|e| format!("{what} not replaced: {e}"))
        }

        unsafe fn call_after(
            &mut self,
            what: &str,
            site: CallSite,
            after: fn(usize, usize),
            cookie: usize,
        ) -> Result<(), String> {
            let rva = site.rva;
            let addr = self.base + rva;
            let old = &site.expected();
            unsafe { self.snapshot(addr, old.len()) };
            unsafe { pengvin_loader::after::call_after(addr, old, after, cookie) }
                .map_err(|e| format!("{what} at title+{rva:#x} not replaced: {e}"))
        }

        unsafe fn call_stub(
            &mut self,
            what: &str,
            rva: usize,
            old: &[u8],
            stub: &[u8],
        ) -> Result<(), String> {
            let addr = self.base + rva;
            unsafe { self.snapshot(addr, old.len()) };
            unsafe { pengvin_loader::detour::call_stub(addr, old, stub) }
                .map_err(|e| format!("{what} at title+{rva:#x} not patched: {e}"))
        }
    }

    unsafe fn place(
        s: &'static Subrender,
        base: usize,
        tls: u32,
        threads: usize,
        async_compute: AsyncCompute,
    ) -> Result<usize, String> {
        let mut journal = PatchJournal::new();
        journal.run(
            |journal| unsafe { place_with_journal(journal, s, base, tls, threads, async_compute) },
            |addr, original| {
                if let Err(e) = unsafe { pengvin_loader::detour::restore_bytes(addr, original) } {
                    tracing::error!(
                        "recording threads: rollback at {addr:#x} ({} bytes) failed: {e}",
                        original.len()
                    );
                }
            },
        )
    }

    unsafe fn place_with_journal(
        journal: &mut PatchJournal,
        s: &'static Subrender,
        base: usize,
        tls: u32,
        threads: usize,
        async_compute: AsyncCompute,
    ) -> Result<usize, String> {
        let mut patcher = Patcher { base, journal };
        let with_last = |site: &Site, last: &[u8]| -> Vec<u8> {
            let mut new = site.old.to_vec();
            let at = new.len() - last.len();
            new[at..].copy_from_slice(last);
            new
        };

        replay::replay_bytes(tls, s.flag_at, s.index_at);
        let dirty = LIVE.get().map_or(0, |live| live.homes[s.dirty_words]);
        replay::replay_dirty(std::array::from_fn(|row| {
            dirty + s.tables[s.dirty_words].rows[row]
        }));
        let starts: Vec<usize> = s.replay.iter().map(|&(start, _)| start).collect();
        let functions: Vec<(usize, usize, u32)> = patcher
            .ends(&starts)?
            .iter()
            .zip(s.replay)
            .map(|(&(start, end), &(_, dirty))| (start, end, dirty))
            .collect();
        for &(start, end, _) in &functions {
            unsafe { patcher.snapshot(start, (end - start).min(DETOUR_MAX_DISPLACED)) };
        }
        let failed = unsafe { replay::replay_install(&functions) };
        if let Some((at, e)) = failed.first() {
            return Err(format!(
                "{} of {} setters not detoured, the first at {at:#x}: {e}",
                failed.len(),
                s.replay.len()
            ));
        }

        let p = &s.particles;
        let (arrays, size) = particle_arrays(s);
        unsafe {
            patcher.resize("the particle manager's size", p.allocation, size as u32)?;
            patcher.detour(
                "the particle manager's constructor",
                p.constructor,
                particles as *const () as usize,
                &PARTICLES,
            )?;
            for &(rva, array) in p.uses {
                patcher.patch(
                    "a particle array's offset",
                    rva,
                    &(p.arrays[array].0 as u32).to_le_bytes(),
                    &(arrays[array].0 as u32).to_le_bytes(),
                )?;
            }
            let q = &s.async_queue;
            patcher.resize("the async queue's size", q.allocation, async_queue_size(s) as u32)?;
            for (site, new) in q.turns {
                patcher.patch("the async queue's turns", site.rva, site.old, new)?;
            }
            patcher.call_site(
                "the async queue's constructor call",
                q.construct,
                async_queue as *const () as usize,
            )?;
            for (group, &(site, _)) in s.workers.iter().enumerate() {
                patcher.call_after("the worker setup", site, copy_workers, group)?;
            }
            patcher.call_after("the staging setup", s.staging, start_staging, 0)?;
            for &(allocation, size) in s.grown {
                patcher.resize("an object's size", allocation, size)?;
            }
            patcher.detour(
                "the slot viewports' maker",
                s.slot_viewports.create,
                viewports_create as *const () as usize,
                &VIEWPORTS_CREATE,
            )?;
            patcher.detour(
                "the slot viewports' refresh",
                s.slot_viewports.refresh,
                viewports_refresh as *const () as usize,
                &VIEWPORTS_REFRESH,
            )?;
            patcher.detour(
                "the reset of an array",
                s.reset.0,
                reset as *const () as usize,
                &RESET,
            )?;

            patcher.call_stub(
                "the waiter's tag",
                s.tag_index.rva,
                s.tag_index.old,
                &tag_stub(s),
            )?;
            patcher.call_stub(
                "the index byte's store",
                s.index_store.rva,
                s.index_store.old,
                &index_store_stub(s),
            )?;
            for bound in &s.rank_bounds {
                patcher.patch(
                    "a rank bound",
                    bound.rva,
                    bound.old,
                    &with_last(bound, &[(BUILT + s.added.len() - 1) as u8]),
                )?;
            }
            let routines: [unsafe extern "C" fn(); 6] = [
                victory_track_load_first,
                victory_track_store_first,
                victory_track_clear_second,
                victory_track_load_second,
                victory_track_store_second,
                victory_track_clear_first,
            ];
            for (site, routine) in s.track_slots.iter().zip(routines) {
                let mut stub = vec![0xFF, 0x25, 0, 0, 0, 0];
                stub.extend((routine as usize as u64).to_le_bytes());
                patcher.call_stub("a state record's slot", site.rva, site.old, &stub)?;
            }
            let views: [unsafe extern "C" fn(); 2] =
                [victory_shadow_view_r12, victory_shadow_view_r15];
            for (site, routine) in s.shadow_views.iter().zip(views) {
                let mut stub = vec![0xFF, 0x25, 0, 0, 0, 0];
                stub.extend((routine as usize as u64).to_le_bytes());
                patcher.call_stub("a shadow map's view", site.rva, site.old, &stub)?;
            }
            patcher.call_after("the state record's clearing", s.track_made, track_made, 0)?;
            patcher.patch(
                "the contexts' slot mask",
                s.context_slots.rva,
                s.context_slots.old,
                &with_last(&s.context_slots, &[((1u32 << threads) - 1) as u8]),
            )?;

            let check_site = |what: &str, site: &Site| -> Result<(), String> {
                let there =
                    std::slice::from_raw_parts((base + site.rva) as *const u8, site.old.len());
                if there != site.old {
                    return Err(format!(
                        "{what} at title+{:#x} does not match expected bytes",
                        site.rva
                    ));
                }
                Ok(())
            };
            let jump_to = |target: usize| -> [u8; 14] {
                let mut code = [0xFF, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
                code[6..14].copy_from_slice(&(target as u64).to_le_bytes());
                code
            };
            check_site("context ID bitmask init", &s.context_ids.init)?;
            patcher.patch(
                "context ID allocator",
                s.context_ids.alloc.rva,
                s.context_ids.alloc.old,
                &jump_to(alloc_context_id as *const () as usize),
            )?;
            patcher.patch(
                "context ID releaser",
                s.context_ids.release.rva,
                s.context_ids.release.old,
                &jump_to(release_context_id as *const () as usize),
            )?;

            let tr = &s.track_record;
            let mut scale_new = tr.alloc_scale.old.to_vec();
            scale_new[2] = 0xFD;
            patcher.patch(
                "state record's allocation scale",
                tr.alloc_scale.rva,
                tr.alloc_scale.old,
                &scale_new,
            )?;
            patcher.patch(
                "state record's allocation base",
                tr.alloc_base_a.rva,
                tr.alloc_base_a.old,
                &with_last(&tr.alloc_base_a, &0xC4u32.to_le_bytes()),
            )?;
            patcher.patch(
                "state record's fast-clear allocation base",
                tr.alloc_base_b.rva,
                tr.alloc_base_b.old,
                &with_last(&tr.alloc_base_b, &0xC7u32.to_le_bytes()),
            )?;
            for site in &tr.shift_sites {
                patcher.patch(
                    "state record's 24-ID shift",
                    site.rva,
                    site.old,
                    &with_last(site, &[6]),
                )?;
            }
            let epoch_routines: [unsafe extern "C" fn(); 6] = [
                victory_track_epoch_load_1,
                victory_track_epoch_store_1,
                victory_track_epoch_load_2,
                victory_track_epoch_store_2,
                victory_track_epoch_store_3,
                victory_track_epoch_store_4,
            ];
            for (site, routine) in tr.epoch_sites.iter().zip(epoch_routines) {
                let stub = jump_to(routine as usize);
                patcher.call_stub("a state record's epoch slot", site.rva, site.old, &stub)?;
            }

            check_site("async slot bitmask init", &s.async_slots.init)?;
            let async_alloc_stub = jump_to(victory_async_slot_alloc as *const () as usize);
            patcher.call_stub(
                "async slot allocator",
                s.async_slots.alloc.rva,
                s.async_slots.alloc.old,
                &async_alloc_stub,
            )?;
            let async_free_stub = jump_to(victory_async_slot_free as *const () as usize);
            patcher.call_stub(
                "async slot releaser",
                s.async_slots.free.rva,
                s.async_slots.free.old,
                &async_free_stub,
            )?;
            for site in &s.async_slots.fence_ranges {
                patcher.patch(
                    "async fence tag range",
                    site.rva,
                    site.old,
                    &EXPANDED_FENCE_RANGE,
                )?;
            }

            patcher.patch(
                "recording worker affinity mask",
                s.worker_affinity.rva,
                s.worker_affinity.old,
                &with_last(
                    &s.worker_affinity,
                    &worker_affinity_mask(threads).to_le_bytes(),
                ),
            )?;

            patcher.detour(
                "frame_run_render_phases",
                s.run_phases,
                run_phases as *const () as usize,
                &RUN_PHASES,
            )?;

            match async_compute {
                AsyncCompute::Keep => {
                    check_site("async compute's switch", &s.async_compute)?;
                    passes::prepare(base);
                    patcher.call_site(
                        "the frame's async passes",
                        passes::LATCH,
                        passes::latch as *const () as usize,
                    )?;
                    for site in passes::MAKERS {
                        patcher.call_site(
                            "a maker of what the async passes use",
                            site,
                            passes::made_for_both as *const () as usize,
                        )?;
                    }
                }
                AsyncCompute::Off => {
                    patcher.patch(
                        "async compute's switch",
                        s.async_compute.rva,
                        s.async_compute.old,
                        &with_last(&s.async_compute, &[0]),
                    )?;
                }
            }

            patcher.patch(
                "the count",
                s.count.rva,
                s.count.old,
                &with_last(&s.count, &(threads as u32).to_le_bytes()),
            )?;
        }
        Ok(s.replay.len())
    }
}

pub enum Plan {
    Stock,
    StockWithoutAsync,
    Wide,
    LightingFirst,
    Expanded { threads: usize, keep_async: bool },
}

impl Plan {
    pub fn resolve(threads: usize, keep_async: bool, lighting_first: bool) -> Self {
        match threads {
            BUILT if lighting_first => Self::LightingFirst,
            BUILT if !keep_async => Self::StockWithoutAsync,
            BUILT => Self::Stock,
            _ => Self::Expanded { threads, keep_async },
        }
    }

    pub unsafe fn install(self, verified: Option<crate::hooks::VerifiedHooks>, base: usize, size: usize) -> Result<(), String> {
        let retail = verified.is_some_and(|v| v.get().blake3 == crate::RETAIL_BLAKE3);
        match self {
            Self::Stock => Ok(()),
            Self::Wide if !retail => Ok(()),
            _ if !retail => Err("recording threads: unsupported title build".into()),
            Self::StockWithoutAsync => unsafe { runtime::leave_async_off(base) },
            Self::Wide => {
                unsafe { blocks::install(base) }.map_err(|e| e.to_string())?;
                unsafe { runtime::install(base, WIDEST, true) }
            }
            Self::LightingFirst => {
                unsafe { lighting::install(base, size) }.map_err(|e| e.to_string())?;
                println!("lighting       starts first");
                Ok(())
            }
            Self::Expanded { threads, keep_async } => unsafe { runtime::install(base, threads, keep_async) },
        }
    }
}
