use super::frameheap::{align_down, align_up, bump, lcm};
use super::*;

use std::sync::Arc;
use std::sync::atomic::AtomicU32;

use pengvin_linux::mem::{Access, Mapping};

/// Code of our own, readable and executable, at a fixed spot of one mapping.
fn code(pieces: &[(usize, &[u8])]) -> Mapping {
    let len = pieces.iter().map(|(at, c)| at + c.len()).max().unwrap();
    let mut map = Mapping::anonymous(len, Access::ReadWrite).unwrap();
    let bytes = map.as_mut_slice().unwrap();
    bytes.fill(0xCC);
    for (at, c) in pieces {
        bytes[*at..*at + c.len()].copy_from_slice(c);
    }
    map.protect(0..len, Access::ReadExecute).unwrap();
    map
}

const SLOW_AT: usize = 0x100;
const STUB_AT: usize = 0x200;

/// The stub over a mapping whose `base + 0x4BAB` answers 1 and `base + 0x4BDF` answers 2.
fn critical_stub() -> (Mapping, usize) {
    let slow: &[u8] = &[0xB8, 1, 0, 0, 0, 0xC3];
    let acquired: &[u8] = &[0xB8, 2, 0, 0, 0, 0xC3];
    let len = STUB_AT + critical_spin_stub(0).len();
    let mut map = Mapping::anonymous(len, Access::ReadWrite).unwrap();
    let base = (map.addr() + SLOW_AT).wrapping_sub(CRITICAL_SLOW);
    let stub = critical_spin_stub(base);
    let bytes = map.as_mut_slice().unwrap();
    bytes.fill(0xCC);
    for (at, c) in [(SLOW_AT, slow), (SLOW_AT + CRITICAL_ACQUIRED - CRITICAL_SLOW, acquired), (STUB_AT, &stub[..])] {
        bytes[at..at + c.len()].copy_from_slice(c);
    }
    let all = bytes.len();
    map.protect(0..all, Access::ReadExecute).unwrap();
    let at = map.addr() + STUB_AT;
    (map, at)
}

/// Runs the stub as the lock's spin phase: RSI the lock, R15 the owner word wanted, EBP the
/// count. Answers which way it left (1 slow, 2 acquired) and what EBP was then.
fn spin(stub: usize, lock: &AtomicU64, want: u64, count: u32) -> (u64, u32) {
    let way: u64;
    let left: u64;
    // SAFETY: the stub touches RAX, R14, EBP and the flags, and leaves by a jump to code that
    // returns to the call; RBP is saved and put back around it. Every operand names its register:
    // the compiler may pick RBP for a `reg` one, which the count then overwrites.
    unsafe {
        std::arch::asm!(
            "push rbp",
            "mov ebp, ecx",
            "call rax",
            "mov rdx, rbp",
            "pop rbp",
            in("ecx") count,
            out("rdx") left,
            in("rsi") lock.as_ptr(),
            in("r15") want,
            inlateout("rax") stub as u64 => way,
            out("r14") _,
        );
    }
    (way, left as u32)
}

#[test]
fn a_free_lock_is_taken_at_once() {
    let (_map, stub) = critical_stub();
    let lock = AtomicU64::new(CS_FREE);
    let want = (7u64 << 32) | 1;
    let (way, left) = spin(stub, &lock, want, 1000);
    assert_eq!((way, left), (2, 1000));
    assert_eq!(lock.load(Ordering::Relaxed), want);
}

#[test]
fn a_held_lock_spins_out_to_the_slow_wait_unwritten() {
    let (_map, stub) = critical_stub();
    let held = (9u64 << 32) | 1;
    let lock = AtomicU64::new(held);
    for count in [0, 1, 1000, CRITICAL_SPIN_CAP, 100_000] {
        assert_eq!(spin(stub, &lock, (7 << 32) | 1, count), (1, 0), "count {count}");
        assert_eq!(lock.load(Ordering::Relaxed), held);
    }
}

/// A 2048-slot queue as the title lays it out: dequeue position at +4, sequences from +8,
/// items from +0x2008.
struct Queue(Box<[u64]>);

impl Queue {
    fn new() -> Self {
        let q = Self(vec![0u64; 0x2008 / 8 + 2048].into_boxed_slice());
        for i in 0..2048 {
            q.seq(i).store(i as u32, Ordering::Relaxed);
        }
        q
    }

    fn word(&self, at: usize) -> &AtomicU32 {
        // SAFETY: inside the queue, four-byte aligned.
        unsafe { AtomicU32::from_ptr((self.0.as_ptr() as *mut u8).add(at).cast()) }
    }

    fn seq(&self, i: usize) -> &AtomicU32 {
        self.word(8 + i * 4)
    }

    fn push(&self, pos: u32, item: u64) {
        let i = (pos & 0x7FF) as usize;
        // SAFETY: inside the queue; only this producer writes the slot until it is published.
        unsafe { (self.0.as_ptr() as *mut u8).add(0x2008 + i * 8).cast::<u64>().write(item) };
        self.seq(i).store(pos + 1, Ordering::Release);
    }

    fn addr(&self) -> usize {
        self.0.as_ptr() as usize
    }
}

#[test]
fn the_paused_pop_returns_what_the_original_does() {
    let pops = code(&[(0, &MPMC_POP), (0x100, &MPMC_POP_PAUSED)]);
    // SAFETY: the pop's Win64 signature, over queues laid out as the title's.
    let [old, new] = [0, 0x100].map(|at| unsafe { std::mem::transmute::<usize, extern "win64" fn(usize) -> u64>(pops.addr() + at) });
    let (a, b) = (Queue::new(), Queue::new());
    assert_eq!((old(a.addr()), new(b.addr())), (0, 0), "empty");
    let mut pos = 0;
    for round in 0..3000u64 {
        for _ in 0..(round % 5) {
            a.push(pos, round * 31 + 1);
            b.push(pos, round * 31 + 1);
            pos += 1;
        }
        for _ in 0..(round % 3 + 1) {
            assert_eq!(old(a.addr()), new(b.addr()), "round {round}");
        }
    }
    assert_eq!(a.word(4).load(Ordering::Relaxed), b.word(4).load(Ordering::Relaxed));
}

#[test]
fn concurrent_paused_pops_take_every_item_once() {
    let pops = code(&[(0, &MPMC_POP_PAUSED)]);
    let pop = pops.addr();
    let queue = Arc::new(Queue::new());
    for pos in 0..2000 {
        queue.push(pos, u64::from(pos) + 1);
    }
    let takers: Vec<_> = (0..4)
        .map(|_| {
            let queue = queue.clone();
            std::thread::spawn(move || {
                // SAFETY: as above.
                let pop = unsafe { std::mem::transmute::<usize, extern "win64" fn(usize) -> u64>(pop) };
                std::iter::from_fn(|| Some(pop(queue.addr())).filter(|&i| i != 0)).collect::<Vec<_>>()
            })
        })
        .collect();
    let mut all: Vec<u64> = takers.into_iter().flat_map(|t| t.join().unwrap()).collect();
    all.sort_unstable();
    assert_eq!(all, (1..=2000).collect::<Vec<_>>());
}

fn lcm_exact(table: u64, caller: u64) -> u64 {
    fn gcd(a: u64, b: u64) -> u64 {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    table.wrapping_mul(caller) / gcd(table, caller)
}

#[test]
fn the_lcm_is_the_titles_without_a_div() {
    let aligns = [1u64, 2, 4, 8, 16, 0x20, 0x30, 0x40, 0x60, 0x80, 0xC0, 0x100, 0x1000, 3, 5, 7, 12, 1 << 40, 1 << 57];
    for &t in &aligns {
        for &c in &aligns {
            // An LCM that wraps to zero goes to the original, which divides by it as it always did.
            assert_eq!(lcm(t, c), Some(lcm_exact(t, c)).filter(|&l| l != 0), "lcm({t:#x}, {c:#x})");
        }
        assert_eq!(lcm(t, 0), None);
        assert_eq!(lcm(0, t), None);
    }
}

#[test]
fn alignment_matches_the_titles_leaves() {
    let up = |off: u64, delta: u64, a: u64| {
        let r9 = delta.wrapping_add(off);
        if r9.is_multiple_of(a) { off } else { a.wrapping_add(off).wrapping_sub(1).wrapping_sub(a.wrapping_add(r9).wrapping_sub(1) % a) }
    };
    for a in [0x10u64, 0x30, 0x60, 0x100, 7] {
        for off in (0..5000u64).step_by(37) {
            for delta in [0u64, 0x10, 0x18, 0x7FFF_0040, u64::MAX - 0x20] {
                assert_eq!(align_up(off, delta, a), up(off, delta, a));
                assert_eq!(align_down(off, delta, a), off.wrapping_sub(delta.wrapping_add(off) % a));
                assert_eq!(delta.wrapping_add(align_up(off, delta, a)) % a, 0);
            }
        }
    }
}

#[test]
fn the_bump_places_both_ways_until_they_meet() {
    let state = AtomicU64::new(0x1000u64 << 32);
    assert_eq!(bump(&state, 0x10, false, 0, 0x10), Some(0));
    assert_eq!(bump(&state, 0x10, false, 0, 0x100), Some(0x100));
    assert_eq!(state.load(Ordering::Relaxed), (0x1000 << 32) | 0x110);
    assert_eq!(bump(&state, 0x40, true, 0, 0x10), Some(0xF80));
    assert_eq!(state.load(Ordering::Relaxed), (0xF80 << 32) | 0x110);
    assert_eq!(bump(&state, 0x2000, false, 0, 0x10), None);
    assert_eq!(bump(&state, 0x2000, true, 0, 0x10), None);
    assert_eq!(state.load(Ordering::Relaxed), (0xF80 << 32) | 0x110, "a refusal writes nothing");

    // Signed-32-bit boundary and overflow cases must fall back without touching either half.
    let fresh = AtomicU64::new(0x1000u64 << 32);
    for size in [0x7FFF_FFFFu32, 0x8000_0000, 0xFFFF_FFF0, u32::MAX] {
        assert_eq!(bump(&fresh, size, false, 0, 0x10), None, "forward size {size:#x}");
        assert_eq!(bump(&fresh, size, true, 0, 0x10), None, "reverse size {size:#x}");
        assert_eq!(fresh.load(Ordering::Relaxed), 0x1000u64 << 32, "both halves unchanged for {size:#x}");
    }
    // Near i32::MAX where `placed + size` would cross into negative i32.
    let near_max = AtomicU64::new((0x7FFF_FF00u64 << 32) | 0x7FFF_FE00);
    assert_eq!(bump(&near_max, 0x200, false, 0, 0x10), None);
    assert_eq!(bump(&near_max, 0x200, true, 0, 0x10), None);
    assert_eq!(near_max.load(Ordering::Relaxed), (0x7FFF_FF00u64 << 32) | 0x7FFF_FE00);
}

#[test]
fn concurrent_bumps_never_overlap() {
    let state = Arc::new(AtomicU64::new(0x10_0000u64 << 32));
    let threads: Vec<_> = (0..4)
        .map(|n| {
            let state = state.clone();
            std::thread::spawn(move || {
                (0..2000).filter_map(|_| bump(&state, 0x30, n % 2 == 1, 0, 0x10).map(|at| (at, n % 2 == 1))).collect::<Vec<_>>()
            })
        })
        .collect();
    let mut all: Vec<_> = threads.into_iter().flat_map(|t| t.join().unwrap()).collect();
    all.sort_unstable();
    for pair in all.windows(2) {
        assert!(pair[0].0 + 0x30 <= pair[1].0, "{pair:x?} overlap");
    }
    assert_eq!(all.len(), 8000);
}
