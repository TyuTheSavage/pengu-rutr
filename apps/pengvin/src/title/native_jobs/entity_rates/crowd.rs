mod asleep;
mod unwatched;

use super::{
    FIGHT_UNSEEN, Item, List, Manager, PED, TITLE as RATES, distance_squared, fighting, items,
    player, rate_of, read, same, step,
};
use pengvin_loader::replace::{Call, ReplaceError, replace_all};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

const VIEWS: u8 = 0xf;
const DUE: u8 = 0x8;
const FORCED: u8 = 0x50;

const HIDDEN: u32 = 8;
const RETURNED: u32 = 4;
const SLOTS: usize = 2048;

const FRAME: usize = 0xabb_ef44;
const STEP: usize = 0xa94_3774;

type Share = unsafe extern "win64" fn(*mut Manager, *const List);
type Lookup = unsafe extern "win64" fn(u32) -> *const u8;

struct Title {
    base: usize,
    share: Share,
    director: Lookup,
}

static TITLE: OnceLock<Title> = OnceLock::new();
static SEEN: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
static AGAIN: [AtomicU32; SLOTS] = [const { AtomicU32::new(0) }; SLOTS];

impl Title {
    unsafe fn global<T: Copy>(&self, rva: usize) -> T {
        unsafe { ((self.base + rva) as *const T).read_volatile() }
    }
}

fn last_seen(id: u32) -> Option<u32> {
    let held = SEEN[id as usize % SLOTS].load(Ordering::Relaxed);
    ((held >> 32) as u32 == id).then_some(held as u32)
}

unsafe fn settle(title: &Title, manager: *mut Manager, items: &[Item]) {
    unsafe {
        let rates = RATES.get().unwrap();
        let player = player(rates);
        let frame: u32 = title.global(FRAME);
        let step = step().max(title.global::<f32>(STEP).clamp(0.002, 0.1));
        let sleeping = asleep::begin(manager, frame) && !player.is_null();
        for item in items {
            let entity = item.entity;
            if entity.is_null() || read::<u8>(entity, 0x30) != PED {
                continue;
            }
            let id: u32 = read(entity, 0x9c);
            let slot = id as usize % SLOTS;
            let last = last_seen(id);
            let seen = item.seen & VIEWS != 0;
            if seen || last.is_none() {
                let at = if seen {
                    frame
                } else {
                    frame.wrapping_sub(HIDDEN + 1)
                };
                SEEN[slot].store(u64::from(id) << 32 | u64::from(at), Ordering::Relaxed);
            }
            let returned = seen && last.is_none_or(|last| frame.wrapping_sub(last) > RETURNED);
            let again =
                seen && AGAIN[slot].swap(if returned { id } else { 0 }, Ordering::Relaxed) == id;
            let resting =
                sleeping && !seen && last.is_some_and(|last| frame.wrapping_sub(last) > HIDDEN);
            if !(returned || again || resting) {
                continue;
            }
            let director = (title.director)(id);
            if director.is_null() {
                continue;
            }
            let rate = rate_of(rates, director);
            if rate.is_null() || read::<u8>(rate, 0x119) & FORCED != 0 {
                continue;
            }
            if resting {
                let fights = fighting(rates, entity) == Some(true);
                if entity != player
                    && let Some(seconds) = asleep::rest(distance_squared(entity, player), fights)
                {
                    asleep::keep(rate, id, frame, seconds, step);
                }
            } else if read::<u8>(rate, 0x116) != 0 && read::<u8>(rate, 0x11a) & DUE != 0 {
                rate.add(0x116).write(0);
            }
        }
    }
}

unsafe extern "win64" fn share(manager: *mut Manager, list: *const List) {
    let title = TITLE.get().unwrap();
    unsafe {
        let items = items(list);
        (title.share)(manager, list);
        settle(title, manager, items);
    }
}

pub(super) unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    if !unsafe {
        same(
            base,
            0x500_8010,
            0x500_85d6,
            "c2ea445ec77e39ffe1fe5dfb83bfc721b3942d25b0054e2e5423c5cc0110f390",
        )
    } {
        tracing::warn!("crowd rates: keeping the title's own");
        return Ok(());
    }
    let title = unsafe {
        Title {
            base,
            share: std::mem::transmute::<usize, Share>(base + 0x500_8010),
            director: std::mem::transmute::<usize, Lookup>(base + 0x4d9_fa40),
        }
    };
    if TITLE.set(title).is_err() {
        return Ok(());
    }
    let call = Call {
        name: "crowd_rates",
        at: base + 0x500_77bc,
        expected: [0xe8, 0x4f, 0x08, 0x00, 0x00],
        with: share as *const () as usize,
    };
    match unsafe { replace_all(&[], &[call]) } {
        Ok(_) => unsafe { unwatched::install(base) },
        Err(error @ ReplaceError::NotPutBack { .. }) => Err(error),
        Err(error) => {
            tracing::warn!(%error, "crowd rates: keeping the title's own");
            Ok(())
        }
    }
}
