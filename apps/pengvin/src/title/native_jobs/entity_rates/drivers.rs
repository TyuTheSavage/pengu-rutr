use super::{TITLE, distance_squared, periods, player, pool, read, same, scaled, step};
use pengvin_loader::replace::{Call, ReplaceError, replace_all};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

const EVERY: f32 = 15.0;
const CLOSE: f32 = 25.0;
const STOPPED: f32 = 0.25;
const LOOKED: u32 = 500;
const MOST: usize = 512;
const FORCED: u32 = 0x8;
const SLICEABLE: u32 = 0x4;
const SLICED: u32 = 0x10;
const LEAVING: u32 = 0x7ffe;
const KEPT: [usize; 4] = [0x6c, 0x74, 0x84, 0x88];

#[derive(Clone, Copy)]
struct Held {
    driver: *mut u8,
    kept: [u32; 4],
}

type Pass = unsafe extern "win64" fn();

static PASS: OnceLock<Pass> = OnceLock::new();
static FRAME: AtomicU32 = AtomicU32::new(0);

unsafe fn period(driver: *const u8, player: *const u8, every: [u8; 2], now: u32) -> u32 {
    unsafe {
        let entity = (read::<usize>(driver, 8) & !15) as *const u8;
        let reach = read::<f32>(driver, 0x4c).clamp(0.0, 40.0);
        let apart = distance_squared(entity, player);
        if apart < (EVERY + reach) * (EVERY + reach) {
            return 1;
        }
        let looked = read::<u8>(driver, 0x62) != 0 || now.wrapping_sub(read(driver, 0x8c)) < LOOKED;
        if looked && apart < (CLOSE + reach) * (CLOSE + reach) {
            return u32::from(every[0].div_ceil(2));
        }
        let moves = read::<f32>(driver, 0x64) >= STOPPED;
        let sliceable = read::<u32>(driver, 0x28) & SLICEABLE != 0;
        u32::from(every[usize::from(sliceable && !(looked && moves))])
    }
}

unsafe extern "win64" fn choose() {
    let title = TITLE.get().unwrap();
    let pass = PASS.get().unwrap();
    let frame = FRAME.fetch_add(1, Ordering::Relaxed);
    let mut held = [const { std::mem::MaybeUninit::<Held>::uninit() }; MOST];
    let mut count = 0;
    unsafe {
        let player = player(title);
        let now = ((title.base + 0xabb_ef40) as *const u32).read();
        let step = step();
        if !player.is_null() && step > 0.0 {
            let every = periods(step);
            let step = scaled(title, step);
            pool::each(title.base + 0xa21_b6a0, |slot, driver| {
                let entity = (read::<usize>(driver, 8) & !15) as *const u8;
                if entity.is_null()
                    || read::<u32>(entity, 0xa4) & 0xfffe == LEAVING
                    || read::<u8>(driver, 0x63) != 0
                    || read::<u32>(driver, 0x28) & SLICED != 0
                {
                    return;
                }
                if read::<u32>(driver, 0x10) & FORCED != 0 || count == MOST {
                    return;
                }
                let period = period(driver, player, every, now);
                let waited = read::<f32>(driver, 0x68);
                if frame.wrapping_add(slot) % period == 0 || waited >= (period as f32 + 1.25) * step
                {
                    return;
                }
                held[count].write(Held {
                    driver,
                    kept: KEPT.map(|offset| read(driver, offset)),
                });
                count += 1;
            });
        }
        pass();
        for held in &held[..count] {
            let Held { driver, kept } = held.assume_init_read();
            driver.add(0x60).write(0);
            for (offset, value) in KEPT.into_iter().zip(kept) {
                driver.add(offset).cast::<u32>().write_unaligned(value);
            }
        }
    }
}

pub(super) unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    let same = |start, end, expected| unsafe { same(base, start, end, expected) };
    let known = same(
        0x103_2af0,
        0x103_2b03,
        "49139f588122c974ea2e30610924be2eddc4bc8a4b7e97ec6b9928b0d50ca035",
    ) && same(
        0x103_2b10,
        0x103_3245,
        "72c3218feb0a63736e4b2cf6a6cf618062c4679a5afade03222a3158b3783e9e",
    ) && same(
        0x2e2_a700,
        0x2e2_aa04,
        "ae99f5a0d8ff01bc376210b5eabc078e4902a55f8c05a9ecb95c5f7d4ac1b55a",
    ) && same(
        0x55c_5ef0,
        0x55c_5f1e,
        "75fdd6784e99c87a54d6d4169dce7ca6234814a0f11f73ff868dab777f5d54e6",
    ) && same(
        0x55c_5f20,
        0x55c_5f2f,
        "721f61815ce6b97abee1bcf0654797a1feec16ac721f95b778c61d3a4214e91b",
    );
    if !known {
        tracing::warn!("entity drivers: keeping the title's own");
        return Ok(());
    }
    let pass = unsafe { std::mem::transmute::<usize, Pass>(base + 0x103_2af0) };
    if PASS.set(pass).is_err() {
        return Ok(());
    }
    let call = Call {
        name: "entity_drivers",
        at: base + 0x2e2_7be4,
        expected: [0xe8, 0x07, 0xaf, 0x20, 0xfe],
        with: choose as *const () as usize,
    };
    match unsafe { replace_all(&[], &[call]) } {
        Ok(_) => Ok(()),
        Err(error @ ReplaceError::NotPutBack { .. }) => Err(error),
        Err(error) => {
            tracing::warn!(%error, "entity drivers: keeping the title's own");
            Ok(())
        }
    }
}
