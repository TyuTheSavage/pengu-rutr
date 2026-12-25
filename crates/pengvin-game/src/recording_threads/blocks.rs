use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use pengvin_loader::replace::{Call, ReplaceError, replace_all};

const SHARE_CALL: usize = 0x43C_3A45;
const SHARE: usize = 0x7D_1550;
const SPARE: usize = 0x9C3_D7EC;
const BLOCKS_READ: usize = 0x5C5_FF62;
const BLOCKS_READER: [u8; 6] = [0x8B, 0x05, 0xAC, 0x39, 0xCE, 0x04];
const BLOCKS: usize = 0xA94_3914;
const BUILT_BLOCKS: u32 = 32;
const MORE_BLOCKS: u32 = 96;

struct Title {
    base: usize,
    share: extern "win64" fn(u32, u32),
}

static TITLE: OnceLock<Title> = OnceLock::new();

extern "win64" fn share(blocks: u32, workers: u32) {
    let title = TITLE.get().unwrap();
    (title.share)(blocks - MORE_BLOCKS, workers);
    unsafe { &*((title.base + SPARE) as *const AtomicU32) }
        .fetch_add(MORE_BLOCKS, Ordering::Relaxed);
}

pub(super) unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    let reader = unsafe { ((base + BLOCKS_READ) as *const [u8; 6]).read() };
    let blocks = (base + BLOCKS) as *mut u32;
    if reader != BLOCKS_READER || unsafe { blocks.read() } != 0 {
        tracing::warn!(
            "recording threads: keeping the title's constant blocks, instructions differ"
        );
        return Ok(());
    }
    let title = Title {
        base,
        share: unsafe { std::mem::transmute::<usize, extern "win64" fn(u32, u32)>(base + SHARE) },
    };
    if TITLE.set(title).is_err() {
        return Ok(());
    }
    let [a, b, c, d] = (SHARE as i32 - SHARE_CALL as i32 - 5).to_le_bytes();
    let call = Call {
        name: "the recording blocks shared",
        at: base + SHARE_CALL,
        expected: [0xE8, a, b, c, d],
        with: share as *const () as usize,
    };
    unsafe { blocks.write(BUILT_BLOCKS + MORE_BLOCKS) };
    match unsafe { replace_all(&[], &[call]) } {
        Ok(_) => Ok(()),
        Err(error @ ReplaceError::NotPutBack { .. }) => Err(error),
        Err(error) => {
            unsafe { blocks.write(0) };
            tracing::warn!(%error, "recording threads: keeping the title's constant blocks");
            Ok(())
        }
    }
}
