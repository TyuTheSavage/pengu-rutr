use super::{DUE, FORCED, FRAME, HIDDEN, PED, RATES, TITLE, VIEWS, last_seen};
use super::{player, rate_of, read, same};
use pengvin_loader::replace::{Call, ReplaceError, replace_all};
use std::sync::OnceLock;

const AFTER_PHYSICS: u8 = 0x4;
const GROUPS: usize = 0xab7_ef10;

type AfterPhysics = unsafe extern "win64" fn(*const u8, usize, usize, usize) -> u64;
type AfterCamera = unsafe extern "win64" fn(*mut u8, f32, usize) -> u64;
type GroupOf = unsafe extern "win64" fn(*const u8, u32) -> *const u8;

struct Passes {
    after_physics: AfterPhysics,
    after_camera: AfterCamera,
    group_of: GroupOf,
}

static PASSES: OnceLock<Passes> = OnceLock::new();

/// People posed together wait for each other's update, so skipping one stops the frame for good.
unsafe fn grouped(id: u32) -> bool {
    unsafe {
        let groups: *const u8 = TITLE.get().unwrap().global(GROUPS);
        !groups.is_null() && shared((PASSES.get().unwrap().group_of)(groups.add(0x280), id))
    }
}

unsafe fn shared(group: *const u8) -> bool {
    unsafe { !group.is_null() && read::<u32>(group, 4) > 1 }
}

unsafe fn unwatched(director: *const u8, rate: *const u8, frame: u32) -> bool {
    unsafe {
        let entity: *const u8 = read(director, 0);
        !rate.is_null()
            && read::<u8>(entity, 0x30) == PED
            && entity != player(RATES.get().unwrap())
            && read::<u8>(rate, 0xe8) & VIEWS == 0
            && read::<u8>(rate, 0x119) & FORCED == 0
            && last_seen(read(entity, 0x9c)).is_some_and(|last| frame.wrapping_sub(last) > HIDDEN)
            && !grouped(read(entity, 0x9c))
    }
}

unsafe extern "win64" fn after_physics(
    part: *const u8,
    second: usize,
    third: usize,
    counter: usize,
) -> u64 {
    unsafe {
        let director: *const u8 = read(part, 0x30);
        let rate = rate_of(RATES.get().unwrap(), director);
        if !unwatched(director, rate, TITLE.get().unwrap().global(FRAME)) {
            return (PASSES.get().unwrap().after_physics)(part, second, third, counter);
        }
        let marks: u8 = read(rate, 0x119);
        if marks & DUE != 0 || read::<u8>(rate, 0x116) == 0 && read::<u8>(rate, 0x11a) & DUE != 0 {
            rate.add(0x119).write(marks | AFTER_PHYSICS);
        }
        1
    }
}

unsafe extern "win64" fn after_camera(director: *mut u8, step: f32, counter: usize) -> u64 {
    unsafe {
        let frame: u32 = TITLE.get().unwrap().global(FRAME);
        if !unwatched(director, rate_of(RATES.get().unwrap(), director), frame) {
            return (PASSES.get().unwrap().after_camera)(director, step, counter);
        }
        if read::<u32>(director, 0x408) == frame || read::<u32>(director, 0x418) == 1 {
            director.add(0x40c).cast::<u32>().write_unaligned(frame);
        }
        1
    }
}

pub(super) unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    let same = |start, end, expected| unsafe { same(base, start, end, expected) };
    let known = same(
        0x506_4f50,
        0x506_502d,
        "fc26e0c9d445cf72eb75cc68605b14b2b01813688a607d7609adcbf7bbb8970c",
    ) && same(
        0x500_1b40,
        0x500_1cab,
        "85775994050069c31343b4feb3dd52de67f4c236af213a74b07ef8b9ed797779",
    ) && same(
        0x4ec_a690,
        0x4ec_a72f,
        "1e42eccef081453658741f1edb9fdd4d7f2b767caab5a5db079d99622d1a20fa",
    ) && same(
        0x4ec_a8c0,
        0x4ec_aa05,
        "1a3eef293eaea2056edc964f213bf414d5671a79f5c365f66966dccaf7ebb6cb",
    );
    if !known {
        tracing::warn!("unwatched people: keeping the title's own");
        return Ok(());
    }
    let passes = unsafe {
        Passes {
            after_physics: std::mem::transmute::<usize, AfterPhysics>(base + 0x506_4f50),
            after_camera: std::mem::transmute::<usize, AfterCamera>(base + 0x500_1b40),
            group_of: std::mem::transmute::<usize, GroupOf>(base + 0x4ec_a8c0),
        }
    };
    if PASSES.set(passes).is_err() {
        return Ok(());
    }
    let calls = [
        Call {
            name: "unwatched_after_physics",
            at: base + 0x506_4f30,
            expected: [0xe8, 0x1b, 0x00, 0x00, 0x00],
            with: after_physics as *const () as usize,
        },
        Call {
            name: "unwatched_after_camera",
            at: base + 0x399_458d,
            expected: [0xe8, 0xae, 0xd5, 0x66, 0x01],
            with: after_camera as *const () as usize,
        },
    ];
    match unsafe { replace_all(&[], &calls) } {
        Ok(_) => Ok(()),
        Err(error @ ReplaceError::NotPutBack { .. }) => Err(error),
        Err(error) => {
            tracing::warn!(%error, "unwatched people: keeping the title's own");
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_group_of_one_waits_for_nobody() {
        unsafe {
            assert!(!shared(std::ptr::null()));
            assert!(!shared([4u32, 1].as_ptr().cast()));
            assert!(shared([4u32, 2].as_ptr().cast()));
        }
    }
}
