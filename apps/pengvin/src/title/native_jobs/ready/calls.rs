use pengvin_loader::replace::{Entry, ReplaceError, replace_all};
use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, AtomicU16, Ordering};

const DRAIN: usize = 0x390_d5d0;
const REFRESH: usize = 0x40d_56a0;
const ENTRY: usize = 0xa8;
const RUN: usize = 0x90;
const STEPS: u16 = 7;

const KIND: u32 = 0x3e_0000;
const ITEM: u32 = 0x1_ffff;
const PART_KIND: u32 = 0x4_0000;
const PART_STRIDE: usize = 0xabb_dfe4;
const PART_SLOTS: usize = 0xabb_dff0;
const PART_POOL: usize = 0xabb_e000;
const OWNERS: usize = 0xabb_f3b0;
const OWNER: usize = 0x238;

#[repr(C)]
struct Calls {
    _head: [u8; 0x588],
    entries: AtomicPtr<u8>,
    _gap: u64,
    first: AtomicU16,
    _first: u16,
    end: AtomicU16,
    capacity: AtomicU16,
}

const _: () = {
    assert!(std::mem::offset_of!(Calls, entries) == 0x588);
    assert!(std::mem::offset_of!(Calls, first) == 0x598);
    assert!(std::mem::offset_of!(Calls, end) == 0x59c);
    assert!(std::mem::offset_of!(Calls, capacity) == 0x59e);
};

type Run = unsafe extern "win64" fn(*const u8);

static BASE: OnceLock<usize> = OnceLock::new();

#[inline(always)]
unsafe fn read<T: Copy>(at: usize) -> T {
    unsafe { (at as *const T).read_volatile() }
}

#[inline(always)]
fn fetch(at: usize) {
    unsafe { _mm_prefetch::<_MM_HINT_T0>(at as *const i8) }
}

#[inline(always)]
fn own(entry: usize) -> usize {
    (entry + 15) & !15
}

fn some(at: usize) -> Option<usize> {
    (at != 0).then_some(at)
}

unsafe fn part_slot(base: usize, id: u32) -> Option<usize> {
    if id & KIND != PART_KIND {
        return None;
    }
    unsafe {
        let at = (id & ITEM)
            .wrapping_mul(read(base + PART_STRIDE))
            .wrapping_add(1);
        Some(read::<usize>(base + PART_SLOTS) + at as usize * 2)
    }
}

unsafe fn part(base: usize, id: u32) -> Option<usize> {
    unsafe {
        let index = read::<u16>(part_slot(base, id)?) as usize;
        let pool: usize = read(base + PART_POOL);
        (index != 0xffff).then(|| read::<usize>(pool + 0x10) + index * read::<usize>(pool + 0x18))
    }
}

unsafe fn owner_slot(base: usize, id: u32) -> Option<(usize, usize)> {
    unsafe {
        let kind = base + OWNERS + ((id >> 17) & 31) as usize * OWNER;
        let stride: u32 = read(kind + 0x14);
        let place: u8 = read(kind + 0x61);
        if stride == 0 || place == 0xff {
            return None;
        }
        let at = stride
            .wrapping_mul(id & ITEM)
            .wrapping_add(u32::from(place));
        let pool = read::<usize>(kind + 0x30) + place as usize * 16;
        Some((read::<usize>(kind + 0x20) + at as usize * 2, pool))
    }
}

unsafe fn owner(base: usize, id: u32) -> Option<usize> {
    unsafe {
        let (slot, pool) = owner_slot(base, id)?;
        let index = read::<u16>(slot) as usize;
        (index != 0xffff).then(|| read::<usize>(pool) + index * read::<usize>(pool + 8))
    }
}

unsafe fn look(base: usize, entry: usize, step: u16) -> Option<()> {
    unsafe {
        if step == 0 {
            for line in [0, 0x40, 0x80, ENTRY - 1] {
                fetch(entry + line);
            }
            return None;
        }
        if read::<usize>(entry + RUN) != base + REFRESH {
            return None;
        }
        let object = some(read(own(entry)))?;
        if step == 1 {
            fetch(object + 0x9c);
            return None;
        }
        let id: u32 = read(object + 0x9c);
        if step == 2 {
            fetch(part_slot(base, id)?);
            fetch(owner_slot(base, id)?.0);
            return None;
        }
        let part = part(base, id)?;
        let owner = owner(base, id)?;
        if step == 3 {
            fetch(part + 8);
            fetch(owner + 0x18);
            return None;
        }
        let shape = some(read(owner + 0x18))?;
        if step == 4 {
            fetch(shape + 0x170);
            fetch(shape + 0x1bc);
            return None;
        }
        let frame = some(read(shape + 0x170))?;
        if step == 5 {
            fetch(frame + 0x118);
            return None;
        }
        let pieces = some(read(frame + 0x118))?;
        fetch(pieces + 0x78);
        fetch(pieces + 0x12c);
        None
    }
}

impl Calls {
    unsafe fn look_ahead(&self, base: usize, at: u16, entered: bool) {
        let entries = self.entries.load(Ordering::Relaxed).addr();
        let capacity = u32::from(self.capacity.load(Ordering::Relaxed));
        let end = u32::from(self.end.load(Ordering::Acquire));
        let at = u32::from(at);
        let left = if end > at { end } else { end + capacity } - at - 1;
        for step in 0..STEPS {
            let far = STEPS - step;
            for ahead in if entered { 1 } else { far }..=far {
                let ahead = u32::from(ahead);
                if ahead <= left {
                    let entry = entries + ((at + ahead) % capacity) as usize * ENTRY;
                    unsafe { look(base, entry, step) };
                }
            }
        }
    }

    fn pass(&self) -> u16 {
        let capacity = u32::from(self.capacity.load(Ordering::Relaxed));
        let mut seen = self.first.load(Ordering::Relaxed);
        loop {
            let next = ((u32::from(seen) + 1) % capacity) as u16;
            match self
                .first
                .compare_exchange(seen, next, Ordering::SeqCst, Ordering::Relaxed)
            {
                Ok(_) => return next,
                Err(now) => seen = now,
            }
        }
    }
}

unsafe extern "win64" fn drain(calls: *const Calls) {
    unsafe {
        let calls = &*calls;
        let mut at = calls.first.load(Ordering::Relaxed);
        if at == calls.end.load(Ordering::Acquire) {
            return;
        }
        let base = *BASE.get().unwrap();
        let mut entered = true;
        loop {
            calls.look_ahead(base, at, entered);
            entered = false;
            let entry = calls.entries.load(Ordering::Relaxed).addr() + usize::from(at) * ENTRY;
            read::<Run>(entry + RUN)(own(entry) as *const u8);
            at = calls.pass();
            if at == calls.end.load(Ordering::Acquire) {
                return;
            }
        }
    }
}

pub(super) unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    let known = [
        (
            DRAIN,
            0x7a,
            "21596c990ca500b2da84249a81352ea71d66e542764c5dbdf9b9f0142e3bd4a5",
        ),
        (
            REFRESH,
            0x29,
            "f63fd52ac01fb2ccfd9f15e709b697f1fbce20da49e4127138eb14172f7fd192",
        ),
        (
            0x501_f900,
            0xb5,
            "0f808df62bc7a155f80d6dbe92d1301d0111601a1bc49f53d6f3c874427f0e5c",
        ),
        (
            0x4db_7a10,
            0x44,
            "d16d245497733a2f316944112fc3e56a4799680e3d501e3fc857bfc9ce707a72",
        ),
        (
            0x4e2_5990,
            0x65,
            "d5c941f6918abfa7d09f36a1b870b38bc57e732ba4d4e5d31bda5de6d1f9347c",
        ),
        (
            0x4e9_8af0,
            0x25,
            "6583735016a464db1f92102bf67225cfc3e1c255502e5a3a763d2db2e2078617",
        ),
        (
            0x4e9_8ae0,
            0x10,
            "104f5141df189d8abb1c6c1ec941dc43632374a9e0e0a99e75d04f0c2dc3ece6",
        ),
    ];
    let same = |&(at, len, digest): &(usize, usize, &str)| {
        let code = unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) };
        blake3::hash(code).to_hex().as_str() == digest
    };
    if !known.iter().all(same) {
        tracing::warn!("queued calls: keeping the title's loop, instructions differ");
        return Ok(());
    }
    let entry = Entry {
        name: "run_queued_calls",
        at: base + DRAIN,
        expected: &[
            0x56, 0x48, 0x83, 0xec, 0x20, 0x0f, 0xb7, 0x91, 0x98, 0x05, 0, 0,
        ],
        with: drain as *const () as usize,
    };
    if BASE.set(base).is_err() {
        return Ok(());
    }
    match unsafe { replace_all(&[entry], &[]) } {
        Ok(_) => {}
        Err(error @ ReplaceError::NotPutBack { .. }) => return Err(error),
        Err(error) => tracing::warn!(%error, "queued calls: keeping the title's loop"),
    }
    Ok(())
}
