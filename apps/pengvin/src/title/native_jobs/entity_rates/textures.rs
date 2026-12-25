use super::{SECTOR, TITLE, Title, call, place, read, same};
use pengvin_loader::replace::ReplaceError;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

const FRAME: usize = 0xabb_ef44;
const POOLS: usize = 0xabb_e7c0;
const NOBODY: u32 = 0x1_ffff;
const KINDS: u32 = 1 << 1 | 1 << 4 | 1 << 9 | 1 << 10 | 1 << 12 | 1 << 13;
const NEAR: u32 = 2;
const FAR: u32 = 6;
const METERS_A_FRAME: f32 = 25.0;
const SPREAD: u32 = 4;
const EXPIRY_A_FRAME_MS: u32 = 50;
const KEPT: usize = 1 << 15;

type Ask = unsafe extern "win64" fn(*mut u8, *const u8) -> bool;

static ASK: OnceLock<Ask> = OnceLock::new();
static ANSWERS: [AtomicU64; KEPT] = [const { AtomicU64::new(0) }; KEPT];

struct Answer {
    frame: u32,
    left: u32,
    marks: [u8; 3],
}

impl Answer {
    fn held(held: u64) -> Self {
        let [_, level, finest, sized] = (held as u32).to_be_bytes();
        Self {
            frame: (held >> 28) as u32 & 0xfff,
            left: (held >> 24) as u32 & 0xf,
            marks: [level, finest, sized],
        }
    }

    fn keep(&self, slot: &AtomicU64, tag: u64) {
        let [level, finest, sized] = self.marks;
        let marks = u32::from_be_bytes([0, level, finest, sized]);
        let held = tag << 40
            | u64::from(self.frame & 0xfff) << 28
            | u64::from(self.left) << 24
            | u64::from(marks);
        slot.store(held, Ordering::Relaxed);
    }
}

unsafe fn settles(item: *const u8) -> bool {
    unsafe {
        let (kind, part) = (read::<u8>(item, 0x76), read::<u8>(item, 0x77));
        KINDS >> (kind & 31) & 1 != 0
            && !(kind == 4 && matches!(part, 0x15 | 0x19))
            && read::<u32>(item, 0x1c) == 0
    }
}

unsafe fn distance(title: &Title, item: *const u8, view: *const u8) -> f32 {
    unsafe {
        let id = read::<u32>(item, 0x70);
        let pools = (title.base + POOLS) as *const *const u8;
        let pool = pools.add((id >> 17 & 31) as usize).read_volatile();
        if id & NOBODY == NOBODY || pool.is_null() {
            return 0.0;
        }
        let first = read::<*const u8>(pool, 0);
        if first.is_null() {
            return 0.0;
        }
        let entity = first.add((id & NOBODY) as usize * read::<u32>(pool, 8) as usize);
        let [x, y, z] = read::<[f32; 3]>(entity, 0x70);
        let sector = read::<[i16; 2]>(entity, 0x7c).map(|cells| f32::from(cells) * SECTOR);
        let eye = read::<[f32; 3]>(view, 0xbe0);
        let away = [x + sector[0] - eye[0], y + sector[1] - eye[1], z - eye[2]];
        away.iter().map(|axis| axis * axis).sum::<f32>().sqrt()
    }
}

unsafe extern "win64" fn ask(item: *mut u8, view: *const u8) -> bool {
    let title = TITLE.get().unwrap();
    let real = ASK.get().unwrap();
    unsafe {
        if !settles(item) {
            return real(item, view);
        }
        let frame = ((title.base + FRAME) as *const u32).read_volatile();
        let key = (read::<u64>(item, 0x70) ^ (view.addr() as u64).rotate_right(20))
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let slot = &ANSWERS[(key >> 49) as usize];
        let tag = key >> 25 & 0xff_ffff;
        let held = slot.load(Ordering::Relaxed);
        let same = held >> 40 == tag;
        let last = Answer::held(held);
        if same && last.left != 0 && frame.wrapping_sub(last.frame) & 0xfff <= 1 {
            let [level, finest, sized] = last.marks;
            item.add(0x79)
                .cast::<[u8; 4]>()
                .write([level, finest, 0, sized]);
            Answer {
                frame,
                left: last.left - 1,
                ..last
            }
            .keep(slot, tag);
            return false;
        }
        if real(item, view) {
            if same {
                slot.store(0, Ordering::Relaxed);
            }
            return true;
        }
        let calm = (distance(title, item, view) / METERS_A_FRAME) as u32;
        Answer {
            frame,
            left: (NEAR + calm.min(FAR - NEAR) + (key >> 8) as u32 % SPREAD)
                .min(u32::from(read::<u16>(item, 0x74)) / EXPIRY_A_FRAME_MS),
            marks: [read(item, 0x79), read(item, 0x7a), read(item, 0x7c)],
        }
        .keep(slot, tag);
        false
    }
}

pub(super) unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    const TARGET: usize = 0x220_2280;
    let same = |start, end, expected| unsafe { same(base, start, end, expected) };
    let known = same(
        TARGET,
        0x220_234b,
        "ce8724059a4834547af8fc7d1dca1c97765249ae9ba26a7354ccf7a5c132b69d",
    ) && same(
        0x62_b9e0,
        0x62_bccc,
        "11c53692356b74572bf21159da089023c7dd6d780eda3a949fdebbf185a3eda5",
    );
    if !known {
        tracing::warn!("texture requests: keeping the title's own");
        return Ok(());
    }
    if ASK
        .set(unsafe { std::mem::transmute::<usize, Ask>(base + TARGET) })
        .is_err()
    {
        return Ok(());
    }
    let with = ask as *const () as usize;
    place(
        "texture requests",
        &[call(base, "texture_requests", 0x220_2174, TARGET, with)],
    )
    .map(drop)
}
