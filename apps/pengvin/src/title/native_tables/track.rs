use super::{read, title, write};
use std::arch::x86_64::{_MM_HINT_ET0, _MM_HINT_T0, _mm_prefetch};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

const STATES: usize = 0xa94_3ac0;
const CONTEXT: usize = 0x75d_efe8;
const OPEN_NODE: usize = 0x4e3_b090;
const CLOSE_NODE: usize = 0x4da_9960;
const FLUSH: usize = 0x4e9_e100;
const NEEDED: usize = 0x75d_eff0;
const BEGIN: usize = 0x3_6bc0;
const PLAIN: usize = 0x5eb_2130;
const SYNC: usize = 0x4e3_a780;
const ACCESS: usize = 0x4e3_a820;
const LAYOUT: usize = 0x4db_ffb0;
const CURRENT: usize = 0x12a8;

const HELD: usize = 0x8;
const WANTED: usize = 0x10;

const PLANES: usize = 0xe;
const KIND: usize = 0x10;
const INDEX: usize = 0x12;
const OBJECT: usize = 0x20;
const GROUP: usize = 0x30;
const FORMAT: usize = 0x3f;

const PARTS: usize = 0x80;
const STATE: usize = 0x84;
const SEEN: usize = 0x88;

const SLOT: usize = 0x1_2190;
const TURN: usize = 0x1_2194;
const QUEUE: usize = 0x1_2295;

const WORK: usize = 0x24;
const GROUPS: usize = 0x1_2820;
const TEXTURES: usize = 0x1_38e0;
const BUFFERS: usize = 0x2_38f8;
const GROUPS_HELD: usize = 0x2_d920;
const TEXTURES_HELD: usize = 0x2_d928;
const BUFFERS_HELD: usize = 0x2_d92c;
const MOST_GROUPS: u32 = 0x100;
const MOST_HELD: u32 = 0x400;

const NEW: u32 = 0x1c;
const STORAGE: u32 = 5;
const STATES_KNOWN: usize = 64;

const BATCH: usize = 32;

const OUTSIDE: u8 = 0;
const OPENING: u8 = 1;
const CLEARED: u8 = 2;

static FRONT: AtomicU8 = AtomicU8::new(OUTSIDE);

type Node = unsafe extern "win64" fn(usize);
type Convert = unsafe extern "win64" fn(u32, u32, u32) -> u32;

struct Scopes {
    sync: [[u32; STATES_KNOWN]; 4],
    access: [u32; STATES_KNOWN],
    layout: [u32; STATES_KNOWN],
}

fn scopes() -> &'static Scopes {
    static SCOPES: OnceLock<Scopes> = OnceLock::new();
    SCOPES.get_or_init(|| {
        let convert = |at: usize, state: usize, queue: usize| unsafe {
            std::mem::transmute::<usize, Convert>(title(at))(state as u32, queue as u32, 0)
        };
        Scopes {
            sync: std::array::from_fn(|queue| {
                std::array::from_fn(|state| convert(SYNC, state, queue))
            }),
            access: std::array::from_fn(|state| convert(ACCESS, state, 0)),
            layout: std::array::from_fn(|state| convert(LAYOUT, state, 0)),
        }
    })
}

#[inline(always)]
pub(super) unsafe fn cleared(context: usize) {
    if FRONT.load(Ordering::Relaxed) == OPENING
        && context == unsafe { read::<usize>(title(CONTEXT)) }
    {
        FRONT.store(CLEARED, Ordering::Relaxed);
    }
}

#[inline(always)]
pub(super) unsafe fn still_clear(context: usize) -> bool {
    FRONT.load(Ordering::Relaxed) == CLEARED && context == unsafe { read::<usize>(title(CONTEXT)) }
}

#[inline(always)]
unsafe fn state_at(resource: usize) -> usize {
    unsafe { read::<usize>(title(STATES)) + 8 * usize::from(read::<u16>(resource + INDEX)) - 8 }
}

#[inline(always)]
unsafe fn each(first: usize, slot: usize, mut take: impl FnMut(usize, usize)) {
    let mut nodes = [0usize; BATCH];
    let mut held = [0usize; BATCH];
    let mut node = first;
    while node != 0 {
        let mut count = 0;
        unsafe {
            while node != 0 && count < BATCH {
                let resource: usize = read(node + HELD);
                _mm_prefetch::<_MM_HINT_T0>((resource + KIND) as *const i8);
                nodes[count] = node;
                held[count] = resource;
                count += 1;
                node = read(node);
            }
            for held in &mut held[..count] {
                *held = state_at(*held);
                _mm_prefetch::<_MM_HINT_T0>(*held as *const i8);
            }
            for &held in &held[..count] {
                let state: usize = read(held);
                _mm_prefetch::<_MM_HINT_ET0>(state.wrapping_add(PARTS) as *const i8);
                _mm_prefetch::<_MM_HINT_ET0>(state.wrapping_add(SEEN + slot) as *const i8);
            }
            for &node in &nodes[..count] {
                take(node, read(state_at(read(node + HELD))));
            }
        }
    }
}

fn planes(kind: u16, format: u8) -> u32 {
    if kind & 0x1f80 == 0x980 && matches!(format, 0x14 | 0x76) {
        3
    } else {
        1
    }
}

#[inline(always)]
fn moves(queue: u8, planes: impl FnOnce() -> u32, state: u32, wanted: u32) -> bool {
    let mode = state >> 28 & 3;
    if state & 0x1000_0000 != 0 && wanted & 0x40 != 0
        || wanted & 0x100 != 0 && matches!(mode, 0 | 3)
        || wanted & 0x80 != 0 && mode != 3
    {
        return true;
    }
    let state = state & 0xcfff_ffff;
    let beside = matches!(queue, 1 | 2);
    match wanted & 0x3f {
        read @ (3 | 4) => match state {
            1 | 0xa | 0xb => false,
            2 => beside && read == 3,
            0x13 => !beside,
            0x14 => !beside || planes() != 1,
            0x15 => !beside || planes() != 2,
            _ => true,
        },
        12 => !matches!(state, 8 | 0xa),
        13 => !matches!(state, 9 | 0xb),
        31 => !matches!(state, 0x1f | 5),
        wanted => state != wanted,
    }
}

fn left_in(wanted: u32) -> u32 {
    let state = wanted & 0x3f;
    match (wanted & 0x40 != 0, wanted & 0x100 != 0, wanted & 0x80 != 0) {
        (true, true, _) => state | 0x2000_0000,
        (true, false, _) => state,
        (false, true, _) => state | 0x1000_0000,
        (false, false, true) => state | 0x3000_0000,
        (false, false, false) => state,
    }
}

const NAMED: u32 = 35;

fn on_queue(queue: u8, wanted: u32) -> u32 {
    let state = match (wanted & 0x3f, queue) {
        (3 | 4, 0) => 2,
        (3 | 4, _) => 1,
        (12, _) => 8,
        (13, _) => 9,
        (state, _) => state,
    };
    wanted & !0x3f | state
}

struct Front {
    context: usize,
    queue: u8,
    slot: usize,
    scopes: &'static Scopes,
}

impl Front {
    #[inline(always)]
    unsafe fn room(&self, kind: u32, held: usize) -> Option<(usize, u32, u32)> {
        unsafe {
            let count = read::<u32>(self.context + held) + 1;
            let groups: u32 = read(self.context + GROUPS_HELD);
            let last = self.context + GROUPS + 16 * groups as usize;
            if count > MOST_HELD {
                None
            } else if groups != 0 && read::<u32>(last - 16) == kind {
                Some((last - 16, groups, count))
            } else {
                (groups < MOST_GROUPS).then_some((last, groups + 1, count))
            }
        }
    }

    #[inline(always)]
    unsafe fn step(&self, node: usize, state: usize, wanted: u32) -> bool {
        unsafe {
            let resource: usize = read(node + HELD);
            let before = read::<u32>(state + STATE + self.slot) & 0xffff;
            let next = left_in(on_queue(self.queue, wanted));
            let after = next & 0xffff;
            let about: u16 = read(resource + KIND);
            let texture = about & 0x1f80 == 0x980;
            if before as usize >= STATES_KNOWN
                || before == NEW && about & 4 == 0 && read::<usize>(resource + GROUP) != 0
                || texture
                    && read::<u8>(resource + PLANES) & 0x40 != 0
                    && matches!(read::<u8>(resource + FORMAT), 0x14 | 0x76)
            {
                return false;
            }
            let (kind, held) = if texture {
                (1u32, TEXTURES_HELD)
            } else {
                (2, BUFFERS_HELD)
            };
            let Some((group, groups, count)) = self.room(kind, held) else {
                return false;
            };
            if read::<u8>(title(NEEDED)) != 1 {
                std::mem::transmute::<usize, Node>(title(BEGIN))(self.context);
            }
            if before != after || before == STORAGE {
                let at = self.context
                    + if texture {
                        TEXTURES + 64 * count as usize
                    } else {
                        BUFFERS + 40 * count as usize
                    };
                if groups != read::<u32>(self.context + GROUPS_HELD) {
                    write(group, u64::from(kind));
                }
                let inside: u32 = read(group + 4);
                write(group + 4, inside + 1);
                if inside == 0 {
                    write(group + 8, at);
                }
                let (from, to) = (before as usize, after as usize);
                let scopes = self.scopes;
                let sync = &scopes.sync[usize::from(self.queue & 3)];
                write(
                    at,
                    [sync[from], sync[to], scopes.access[from], scopes.access[to]],
                );
                let object: usize = read(resource + OBJECT);
                if texture {
                    write(at + 0x10, [scopes.layout[from], scopes.layout[to]]);
                    write(at + 0x18, object);
                    let fresh = u32::from(before == NEW && !matches!(after, 29 | 30));
                    write(at + 0x20, [u32::MAX, 0, 0, 0, 0, 0, fresh]);
                } else {
                    write(at + 0x10, [object, 0, usize::MAX]);
                }
                write(self.context + held, count);
                write(self.context + GROUPS_HELD, groups);
                write(self.context + WORK, read::<u8>(self.context + WORK) | 2);
            }
            write(state + STATE + self.slot, next);
            true
        }
    }
}

pub(super) unsafe fn open(first: usize) {
    unsafe {
        let context: usize = read(title(CONTEXT));
        let current = {
            let slots: usize;
            std::arch::asm!("mov {}, gs:[0x58]", out(reg) slots, options(nostack, readonly, preserves_flags));
            read::<usize>(slots) + CURRENT
        };
        let before: usize = read(current);
        write(current, context);
        FRONT.store(OPENING, Ordering::Relaxed);
        let slot = 8 * read::<u32>(context + SLOT) as usize;
        let queue: u8 = read(context + QUEUE);
        let original: Node = std::mem::transmute(title(OPEN_NODE));
        let plain = matches!(queue, 0 | 1 | 3)
            && read::<usize>(read::<usize>(context) + 0x10) == title(PLAIN);
        let front = Front {
            context,
            queue,
            slot,
            scopes: scopes(),
        };
        each(first, slot, |node, state| {
            let wanted = u32::from(read::<u16>(node + WANTED));
            if read::<u16>(state + PARTS) == 1 && wanted & 0x200 == 0 && wanted & 0x3f < NAMED {
                let planes = || {
                    let resource: usize = read(node + HELD);
                    planes(read(resource + KIND), read(resource + FORMAT))
                };
                if !moves(queue, planes, read(state + STATE + slot), wanted & 0x1ff)
                    || plain && front.step(node, state, wanted & 0x1ff)
                {
                    return;
                }
            }
            original(node);
        });
        let flush: Node = std::mem::transmute(title(FLUSH));
        flush(context);
        FRONT.store(OUTSIDE, Ordering::Relaxed);
        write(current, before);
    }
}

pub(super) unsafe fn close(first: usize) {
    unsafe {
        let context: usize = read(title(CONTEXT));
        let slot = 8 * read::<u32>(context + SLOT) as usize;
        let turn: u32 = read(context + TURN);
        let original: Node = std::mem::transmute(title(CLOSE_NODE));
        each(first, slot, |node, state| {
            let wanted = u32::from(read::<u16>(node + WANTED)) & 0x1ff;
            if read::<u16>(state + PARTS) != 1 || wanted & 0x3f >= NAMED {
                return original(node);
            }
            if wanted != 0 {
                write(state + STATE + slot, left_in(wanted));
                write(state + SEEN + slot, turn);
            }
        });
    }
}
