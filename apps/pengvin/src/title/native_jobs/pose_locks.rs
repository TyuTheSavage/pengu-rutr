use super::image::{Code, base, call, kept, place, read, same, title, write};
use pengvin_loader::replace::{ReplaceError, patch_group};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI64, Ordering};

const STEP: usize = 0x50e_4750;
const FIRST: usize = 0x21_7e10;
const SECOND: usize = 0x50e_4b70;
const SKIPS: usize = 0x50e_49a0;
const WAIT: usize = 0x6180;
const WAKE: usize = 0x62d0;

const LOCK: usize = 8;
const STATE: usize = 0x60;
const FREE: i64 = 1 << 32;
const KEEP_GOING: [u8; 6] = [0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00];

type Slow = unsafe extern "win64" fn(*mut i64, u32, *mut i64) -> u8;

struct Title {
    skips: unsafe extern "win64" fn(usize, usize) -> u8,
    first: unsafe extern "win64" fn(usize, f32, u8) -> u8,
    second: unsafe extern "win64" fn(usize, u8),
    wait: Slow,
    wake: Slow,
}

static TITLE: OnceLock<Title> = OnceLock::new();

impl Title {
    unsafe fn skips(&self, node: usize) -> bool {
        unsafe { (self.skips)(read(node + 0x20), read(node + 0x28)) != 0 }
    }

    unsafe fn take(&self, node: usize) {
        let lock = unsafe { AtomicI64::from_ptr((node + LOCK) as *mut i64) };
        let mut seen = lock.load(Ordering::Acquire);
        loop {
            if seen >= FREE {
                match lock.compare_exchange(seen, seen - FREE, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => return,
                    Err(now) => seen = now,
                }
            } else if unsafe { (self.wait)(lock.as_ptr(), 1, &mut seen) } != 0 {
                return;
            }
        }
    }

    unsafe fn give_back(&self, node: usize) {
        let lock = unsafe { AtomicI64::from_ptr((node + LOCK) as *mut i64) };
        let mut seen = lock.load(Ordering::Acquire);
        while seen < FREE {
            if seen >= 0 {
                match lock.compare_exchange(seen, seen + FREE, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => return,
                    Err(now) => seen = now,
                }
            } else if unsafe { (self.wake)(lock.as_ptr(), 1, &mut seen) } != 0 {
                return;
            }
        }
    }

    unsafe fn skipped(&self, node: usize, begins: u8) -> bool {
        unsafe {
            if !self.skips(node) {
                return false;
            }
            if begins != 0 {
                self.take(node);
            } else {
                self.give_back(node);
            }
            true
        }
    }
}

unsafe extern "win64" fn first(node: usize, seconds: f32, begins: u8) -> u8 {
    let title = TITLE.get().unwrap();
    unsafe {
        if title.skipped(node, begins) {
            1
        } else {
            (title.first)(node, seconds, begins)
        }
    }
}

unsafe extern "win64" fn second(node: usize, begins: u8) {
    let title = TITLE.get().unwrap();
    unsafe {
        if !title.skipped(node, begins) {
            (title.second)(node, begins);
        }
    }
}

unsafe extern "win64" fn leave(owner: usize, clip: usize, step: usize, is_first: u8) -> u8 {
    let title = TITLE.get().unwrap();
    unsafe {
        if (title.skips)(owner, clip) == 0 {
            return 0;
        }
        let state: u8 = read(step + STATE);
        let between = if is_first != 0 { 1 } else { 2 };
        if state & between == 0 {
            write(step + STATE, state | between);
            title.give_back(read(step + 0x50));
        }
        1
    }
}

#[unsafe(naked)]
unsafe extern "win64" fn leaves() {
    core::arch::naked_asm!("mov r8, rsi", "mov r9d, r15d", "jmp {}", sym leave);
}

pub(super) fn install() -> Result<(), ReplaceError> {
    let code = [
        Code(
            STEP,
            0x50e_4996,
            "0752e17cb4eac17c12ed2b2d674bbe811e38ce20c33b34402851d140d2e0444a",
        ),
        Code(
            FIRST,
            0x21_8096,
            "e4a11d0c5d9c519c95b0df680f79a2da31138ab2c2d69a0845c390ad0d54f90f",
        ),
        Code(
            SECOND,
            0x50e_4de3,
            "25e2648d3806e708f98f879dcacfd8cfbc5ba231ecd1275157a496b4d6fed303",
        ),
        Code(
            SKIPS,
            0x50e_49ec,
            "2af867767e7a9518e63e4e1dc140df0f7c2a45732f3fdf6df9307aa6ceb4721b",
        ),
        Code(
            WAIT,
            0x62c1,
            "fb034fde3a4963be4b5c0d1fda1617e688ed2319743f263ca17976b8607addd3",
        ),
        Code(
            WAKE,
            0x63e3,
            "a43b472b7b515063947a8638966d30b73bc4c80d7fcba702a99c3c785f2a6a8c",
        ),
    ];
    if !same("pose locks", &code) {
        return Ok(());
    }
    let functions = unsafe {
        Title {
            skips: title(SKIPS),
            first: title(FIRST),
            second: title(SECOND),
            wait: title(WAIT),
            wake: title(WAKE),
        }
    };
    if TITLE.set(functions).is_err() {
        return Ok(());
    }
    let (first, second) = (first as *const () as usize, second as *const () as usize);
    let calls = [
        call("pose_step_skips", 0x50e_477f, SKIPS, leaves as *const () as usize),
        call("pose_first_begins", 0x50e_4815, FIRST, first),
        call("pose_first_ends", 0x50e_4862, FIRST, first),
        call("pose_first_ends_later", 0x50e_48a3, FIRST, first),
        call("pose_second_ends_later", 0x50e_48eb, SECOND, second),
        call("pose_second_begins", 0x50e_4906, SECOND, second),
        call("pose_second_ends", 0x50e_4951, SECOND, second),
    ];
    if place("pose locks", &[], &calls)? {
        let looks_again = [0x21_7e40, 0x50e_4b8f].map(|at| (base() + at, &KEEP_GOING[..]));
        kept("pose locks", unsafe { patch_group("pose_locks", looks_again) })?;
    }
    Ok(())
}
