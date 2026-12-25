use pengvin_loader::replace::{Entry, ReplaceError, replace_all};
use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

type Lane = unsafe extern "win64" fn() -> i32;
type Allocate = unsafe extern "win64" fn(usize) -> *mut Log;
type Copy = unsafe extern "win64" fn(*mut Log, *const u8);

struct Title {
    lane: Lane,
    allocate: Allocate,
    copy: Copy,
}

type Log = [u64; 4];

#[repr(C)]
struct Logs {
    _head: [u8; 0x168],
    shared: [u8; 0x20],
    _lanes: [usize; 8],
    capacity: u32,
    first: AtomicU32,
    next: AtomicU32,
    _reserved: u32,
    turns: *const AtomicU32,
    logs: *const AtomicUsize,
}

const _: () = {
    assert!(std::mem::offset_of!(Logs, shared) == 0x168);
    assert!(std::mem::offset_of!(Logs, _lanes) == 0x188);
    assert!(std::mem::offset_of!(Logs, capacity) == 0x1c8);
    assert!(std::mem::offset_of!(Logs, first) == 0x1cc);
    assert!(std::mem::offset_of!(Logs, next) == 0x1d0);
    assert!(std::mem::offset_of!(Logs, turns) == 0x1d8);
    assert!(std::mem::offset_of!(Logs, logs) == 0x1e0);
};

const OPEN: usize = 16;
const DETAIL: u32 = 3;

static TITLE: OnceLock<Title> = OnceLock::new();

thread_local! {
    static LOGS: [Cell<(usize, *mut Log)>; OPEN] =
        const { [const { Cell::new((0, std::ptr::null_mut())) }; OPEN] };
    static LEVEL: Cell<u32> = const { Cell::new(DETAIL) };
}

fn working() -> bool {
    unsafe { (TITLE.get().unwrap().lane)() != -1 }
}

unsafe extern "win64" fn find(owner: *const Logs) -> *mut Log {
    LOGS.with(|open| {
        let Some(entry) = open.iter().find(|entry| entry.get().0 == owner.addr()) else {
            return std::ptr::null_mut();
        };
        let owner = unsafe { &*owner };
        if owner.first.load(Ordering::Acquire) == owner.next.load(Ordering::Acquire) {
            entry.set((0, std::ptr::null_mut()));
        }
        entry.get().1
    })
}

unsafe extern "win64" fn open(owner: *const Logs) -> *mut Log {
    if !working() {
        return std::ptr::null_mut();
    }
    let title = TITLE.get().unwrap();
    unsafe {
        let log = (title.allocate)(size_of::<Log>());
        if !log.is_null() {
            log.write([0; 4]);
        }
        LOGS.with(|open| {
            let entry = open
                .iter()
                .find(|entry| entry.get().0 == owner.addr())
                .or_else(|| open.iter().find(|entry| entry.get().0 == 0))
                .unwrap_or(&open[0]);
            entry.set((owner.addr(), log));
        });
        (title.copy)(log, &raw const (*owner).shared as *const u8);
        let owner = &*owner;
        loop {
            let next = owner.next.load(Ordering::Acquire);
            if next.wrapping_sub(owner.first.load(Ordering::Acquire)) >= owner.capacity {
                break;
            }
            let slot = (next & (owner.capacity - 1)) as usize;
            let turn = &*owner.turns.add(slot);
            if turn.load(Ordering::Acquire) != next {
                std::hint::spin_loop();
                continue;
            }
            if owner
                .next
                .compare_exchange(
                    next,
                    next.wrapping_add(1),
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                (*owner.logs.add(slot)).store(log.addr(), Ordering::Relaxed);
                turn.store(next.wrapping_add(1), Ordering::Release);
                break;
            }
        }
        log
    }
}

unsafe extern "win64" fn close(owner: *const Logs) {
    LOGS.with(|open| {
        if let Some(entry) = open.iter().find(|entry| entry.get().0 == owner.addr()) {
            entry.set((0, std::ptr::null_mut()));
        }
    });
}

unsafe extern "win64" fn level() -> u32 {
    LEVEL.get()
}

unsafe extern "win64" fn set_level(level: u32) {
    if working() {
        LEVEL.set(level);
    }
}

unsafe extern "win64" fn reset_level() {
    LEVEL.set(DETAIL);
}

pub(super) unsafe fn install(base: usize) -> Result<bool, ReplaceError> {
    let title = unsafe {
        Title {
            lane: std::mem::transmute::<usize, Lane>(base + 0x502_fd60),
            allocate: std::mem::transmute::<usize, Allocate>(base + 0x4f9_7130),
            copy: std::mem::transmute::<usize, Copy>(base + 0x4dd_4ec0),
        }
    };
    let bodies = [
        (
            "lane_logs",
            0x502_fd30,
            0x26,
            8,
            find as *const () as usize,
            "6354bb0af86c99530d2d08990d1d2234f961f956313c3fa24a803cb214b29f37",
        ),
        (
            "open_lane_log",
            0x25_31e0,
            0xd5,
            10,
            open as *const () as usize,
            "26a73dfa91c8d86eaf3116f596a542ea7935c540a7ab215ab2da575f1610d3fb",
        ),
        (
            "close_lane_log",
            0x510_4c50,
            0x26,
            8,
            close as *const () as usize,
            "a2bdb6060dd6f11c723962213960d156b253bd547e595204ce388fae2cd2a49e",
        ),
        (
            "lane_level",
            0x52e_3b40,
            0x26,
            9,
            level as *const () as usize,
            "cb1929fe94c3938c50fbf60d0c8a682405fd719adb4151cb26179c6809f08bb1",
        ),
        (
            "set_lane_level",
            0x350_9850,
            0x23,
            7,
            set_level as *const () as usize,
            "fc0a30f8ba84154cf7eae710ff5a1917eed4ea3309e1464678f981b10f307903",
        ),
        (
            "reset_lane_level",
            0xc4_8bd0,
            0x23,
            9,
            reset_level as *const () as usize,
            "22b04dff7287ea01f3747e44725aa510df0825b5f79a5f0264a925047347b59b",
        ),
    ];
    let code =
        |at: usize, len| unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) };
    let lane = code(0x502_fd60, 0x13);
    if blake3::hash(lane).to_hex().as_str()
        != "16cc79149ec834ec554a48804bf352f3c850bb9f5a272362f2604a8c2990d0a6"
        || bodies.iter().any(|&(_, at, len, _, _, digest)| {
            blake3::hash(code(at, len)).to_hex().as_str() != digest
        })
    {
        tracing::warn!("job queue: keeping eight simulation workers, per-worker storage differs");
        return Ok(false);
    }
    if TITLE.set(title).is_err() {
        return Ok(false);
    }
    let entries = bodies.map(|(name, at, _, head, with, _)| Entry {
        name,
        at: base + at,
        expected: code(at, head),
        with,
    });
    match unsafe { replace_all(&entries, &[]) } {
        Ok(_) => Ok(true),
        Err(error @ ReplaceError::NotPutBack { .. }) => Err(error),
        Err(error) => {
            tracing::warn!(%error, "job queue: keeping the title's per-worker storage");
            Ok(false)
        }
    }
}
