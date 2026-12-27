use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, OnceLock};
use pengvin_probe::{Condvar, Mutex, MutexGuard};
use smallvec::SmallVec;
use std::time::{Duration, Instant};

use crate::d3d12x::backend::{self, VkCommandBuffer, VkCommandPool};
use crate::fast_hash::FastHasher;
use crate::vk::tape;

const MAX_PENDING: usize = 512;
const RESET_TOGETHER: usize = 32;
const SPARE: usize = 32;
const LOCAL_BATCH: usize = 16;
const IDLE: Duration = Duration::from_secs(5);
const SHARED: usize = 8;

pengvin_core::switch!(SHARED_POOLS = "dev.gpu.shared_command_pools", Nvidia, Live,
    "Eight lists share a command pool and no pool is given back, so recording seldom asks the driver for memory, which can wait for the whole card.");

static SHARING: AtomicBool = AtomicBool::new(false);

struct Shelf {
    family: u32,
    cmds: Vec<VkCommandBuffer>,
    given: usize,
    out: usize,
    writing: Option<VkCommandBuffer>,
}

impl Shelf {
    fn left(&self) -> bool {
        self.given < self.cmds.len()
    }
}

struct LocalCache(SmallVec<[(u32, VkCommandBuffer); LOCAL_BATCH]>);

impl Drop for LocalCache {
    fn drop(&mut self) {
        if self.0.is_empty() {
            return;
        }
        let now = Instant::now();
        let mut s = stock();
        for (family, cmd) in self.0.drain(..) {
            s.free.entry(family).or_default().push_back((cmd, now));
        }
    }
}

thread_local! {
    static LOCAL_FREE: RefCell<LocalCache> = const { RefCell::new(LocalCache(SmallVec::new_const())) };
}

#[derive(Default)]
struct Stock {
    shelves: HashMap<VkCommandPool, Shelf, BuildHasherDefault<FastHasher<32>>>,
    open: BTreeMap<u32, VecDeque<VkCommandPool>>,
    worn: Vec<VkCommandPool>,
    pools: HashMap<VkCommandBuffer, VkCommandPool, BuildHasherDefault<FastHasher<32>>>,
    free: BTreeMap<u32, VecDeque<(VkCommandBuffer, Instant)>>,
    used: Vec<(u32, VkCommandBuffer)>,
    quiet: bool,
    stopping: bool,
    worker: Option<std::thread::JoinHandle<()>>,
}

static STOCK: LazyLock<Mutex<Stock>> = LazyLock::new(Mutex::default);
static USED: Condvar = Condvar::new();
static RESETTER: OnceLock<bool> = OnceLock::new();

fn stock() -> MutexGuard<'static, Stock> {
    STOCK.lock().unwrap_or_else(|e| e.into_inner())
}

impl Stock {
    fn hand(&mut self, pool: VkCommandPool) -> Option<VkCommandBuffer> {
        let shelf = self.shelves.get_mut(&pool)?;
        let cmd = *shelf.cmds.get(shelf.given)?;
        shelf.given += 1;
        shelf.out += 1;
        shelf.writing = Some(cmd);
        Some(cmd)
    }

    fn written(&mut self, cmd: VkCommandBuffer) {
        let Some(&pool) = self.pools.get(&cmd) else { return };
        let Some(shelf) = self.shelves.get_mut(&pool).filter(|shelf| shelf.writing == Some(cmd)) else { return };
        shelf.writing = None;
        if shelf.left() {
            self.open.entry(shelf.family).or_default().push_back(pool);
        }
    }

    fn back(&mut self, cmd: VkCommandBuffer) -> bool {
        self.written(cmd);
        let Some(&pool) = self.pools.get(&cmd) else { return false };
        let Some(shelf) = self.shelves.get_mut(&pool) else { return false };
        shelf.out -= 1;
        if shelf.out == 0 && !shelf.left() {
            self.worn.push(pool);
        }
        true
    }

    fn drop_shelf(&mut self, pool: VkCommandPool) {
        if let Some(shelf) = self.shelves.remove(&pool) {
            for cmd in shelf.cmds {
                self.pools.remove(&cmd);
            }
        }
    }
}

fn take_shared(family: u32) -> Option<VkCommandBuffer> {
    let worn = {
        let mut s = stock();
        if let Some(pool) = s.open.get_mut(&family).and_then(VecDeque::pop_back) {
            return s.hand(pool);
        }
        let at = s.worn.iter().rposition(|pool| s.shelves.get(pool).is_some_and(|shelf| shelf.family == family));
        at.map(|at| s.worn.swap_remove(at))
    };
    let vk = backend::get()?;
    if let Some(pool) = worn {
        if vk.reset_command_pool(pool) {
            let mut s = stock();
            if let Some(shelf) = s.shelves.get_mut(&pool) {
                shelf.given = 0;
            }
            return s.hand(pool);
        }
        stock().drop_shelf(pool);
        vk.destroy_command_pool(pool);
    }
    let pool = vk.create_family_pool(family)?;
    let cmds: Vec<_> = (0..SHARED).map_while(|_| vk.allocate_command_buffer(pool, false)).collect();
    if cmds.is_empty() {
        vk.destroy_command_pool(pool);
        return None;
    }
    SHARING.store(true, Ordering::Relaxed);
    let mut s = stock();
    s.pools.extend(cmds.iter().map(|&cmd| (cmd, pool)));
    s.shelves.insert(pool, Shelf { family, cmds, given: 0, out: 0, writing: None });
    s.hand(pool)
}

pub(in crate::d3d12x) fn ended(cmd: VkCommandBuffer) {
    if SHARING.load(Ordering::Relaxed) {
        stock().written(cmd);
    }
}

fn refresh_shelves(vk: &backend::VkBackend) {
    let keep = SHARED_POOLS.on();
    let worn = {
        let mut guard = stock();
        let s = &mut *guard;
        let mut worn = std::mem::take(&mut s.worn);
        if !keep {
            for open in s.open.values_mut() {
                open.retain(|pool| {
                    let idle = s.shelves.get(pool).is_none_or(|shelf| shelf.out == 0);
                    if idle {
                        worn.push(*pool);
                    }
                    !idle
                });
            }
        }
        worn
    };
    for pool in worn {
        if keep && vk.reset_command_pool(pool) {
            let mut s = stock();
            if let Some(shelf) = s.shelves.get_mut(&pool) {
                shelf.given = 0;
                let family = shelf.family;
                s.open.entry(family).or_default().push_front(pool);
            }
        } else {
            stock().drop_shelf(pool);
            vk.destroy_command_pool(pool);
        }
    }
}

pub(in crate::d3d12x) fn take(family: u32) -> Option<VkCommandBuffer> {
    if SHARED_POOLS.on() && !tape::records() {
        return take_shared(family);
    }
    let cached = LOCAL_FREE
        .try_with(|cache| {
            let mut cache = cache.borrow_mut();
            cache
                .0
                .iter()
                .rposition(|&(f, _)| f == family)
                .map(|i| cache.0.swap_remove(i).1)
        })
        .ok()
        .flatten();
    if let Some(cmd) = cached {
        return Some(cmd);
    }
    let pending = {
        let mut s = stock();
        let free = s.free.get_mut(&family).and_then(|free| {
            let (cmd, _) = free.pop_back()?;
            let mut extra = SmallVec::<[VkCommandBuffer; LOCAL_BATCH]>::new();
            while extra.len() < LOCAL_BATCH - 1 && free.len() > SPARE {
                if let Some((next, _)) = free.pop_back() {
                    extra.push(next);
                } else {
                    break;
                }
            }
            Some((cmd, extra, free.len()))
        });
        if let Some((cmd, extra, left)) = free {
            let wake = left <= SPARE && s.quiet;
            drop(s);
            if !extra.is_empty() {
                let _ = LOCAL_FREE.try_with(|cache| {
                    let mut cache = cache.borrow_mut();
                    for c in extra {
                        cache.0.push((family, c));
                    }
                });
            }
            if wake {
                USED.notify_one();
            }
            return Some(cmd);
        }
        s.used.iter().rposition(|&(f, _)| f == family).and_then(|i| {
            let (_, cmd) = s.used.swap_remove(i);
            s.pools.get(&cmd).copied().map(|pool| (cmd, pool))
        })
    };
    let vk = backend::get()?;
    if let Some((cmd, pool)) = pending {
        tape::cancel(cmd);
        if vk.reset_command_pool(pool) {
            return Some(cmd);
        }
        destroy(&[cmd]);
    }
    let (pool, cmd) = make(vk, family)?;
    let cmd = if vk.keeps_buffer_scopes() { cmd } else { tape::over(cmd) };
    stock().pools.insert(cmd, pool);
    Some(cmd)
}

fn make(vk: &backend::VkBackend, family: u32) -> Option<(VkCommandPool, VkCommandBuffer)> {
    let pool = vk.create_family_pool(family)?;
    let Some(cmd) = vk.allocate_command_buffer(pool, false) else {
        vk.destroy_command_pool(pool);
        return None;
    };
    Some((pool, cmd))
}

pub(in crate::d3d12x) fn give(family: u32, mut cmds: Vec<VkCommandBuffer>) {
    if SHARING.load(Ordering::Relaxed) && !cmds.is_empty() {
        let mut s = stock();
        cmds.retain(|&cmd| !s.back(cmd));
        let wake = !s.worn.is_empty();
        drop(s);
        if wake && resetter() {
            USED.notify_one();
        }
    }
    if cmds.is_empty() {
        return;
    }
    if resetter() {
        let mut s = stock();
        if s.stopping {
            return;
        }
        if s.used.len() + cmds.len() <= MAX_PENDING {
            let before = s.used.len();
            s.used.extend(cmds.into_iter().map(|cmd| (family, cmd)));
            let wake = (before < RESET_TOGETHER && s.used.len() >= RESET_TOGETHER)
                || s.free.get(&family).map_or(0, VecDeque::len) < SPARE;
            s.quiet = !wake;
            drop(s);
            if wake {
                USED.notify_one();
            }
            return;
        }
    }
    let mut batch = Vec::with_capacity(cmds.len());
    let s = stock();
    batch.extend(cmds.into_iter().filter_map(|cmd| s.pools.get(&cmd).map(|&pool| (family, cmd, pool))));
    drop(s);
    reset(&mut batch);
}

fn resetter() -> bool {
    *RESETTER.get_or_init(|| {
        match pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Io, "list resets", 0, resetting) {
            Ok(worker) => {
                stock().worker = Some(worker);
                unsafe { libc::atexit(stop) };
                true
            }
            Err(error) => {
                tracing::error!(%error, "could not start the command buffer resetter: lists reset theirs on the title's thread");
                false
            }
        }
    })
}

extern "C" fn stop() {
    let worker = {
        let mut s = stock();
        s.stopping = true;
        s.worker.take()
    };
    USED.notify_one();
    if let Some(worker) = worker {
        let _ = worker.join();
    }
}

fn resetting() {
    crate::topology::pin_background_worker();
    pengvin_linux::thread::lower_current(5);
    let mut batch: Vec<(u32, VkCommandBuffer, VkCommandPool)> = Vec::new();
    loop {
        {
            let mut guard = stock();
            while !guard.stopping && guard.used.is_empty() && guard.worn.is_empty() {
                guard = USED.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            if guard.stopping {
                return;
            }
            let s = &mut *guard;
            s.quiet = false;
            batch.extend(s.used.drain(..).filter_map(|(family, cmd)| s.pools.get(&cmd).map(|&pool| (family, cmd, pool))));
        }
        if SHARING.load(Ordering::Relaxed)
            && let Some(vk) = backend::get()
        {
            refresh_shelves(vk);
        }
        reset(&mut batch);
    }
}

fn reset(batch: &mut Vec<(u32, VkCommandBuffer, VkCommandPool)>) {
    let Some(vk) = backend::get() else {
        batch.clear();
        return;
    };
    batch.retain(|&(_, cmd, pool)| {
        tape::cancel(cmd);
        if vk.reset_command_pool(pool) {
            return true;
        }
        destroy(&[cmd]);
        false
    });
    let now = Instant::now();
    let mut idle = Vec::new();
    {
        let mut guard = stock();
        let s = &mut *guard;
        for (family, cmd, _) in batch.drain(..) {
            s.free.entry(family).or_default().push_back((cmd, now));
        }
        for free in s.free.values_mut() {
            while let Some((cmd, _)) = free.pop_front_if(|&mut (_, since)| now.saturating_duration_since(since) >= IDLE) {
                if let Some(pool) = s.pools.remove(&cmd) {
                    tape::give_back(cmd);
                    idle.push(pool);
                }
            }
        }
    }
    for pool in idle {
        vk.destroy_command_pool(pool);
    }
}

pub(super) fn destroy(cmds: &[VkCommandBuffer]) {
    let pools: Vec<VkCommandPool> = {
        let mut s = stock();
        cmds.iter()
            .filter_map(|&cmd| {
                let pool = s.pools.remove(&cmd)?;
                tape::give_back(cmd);
                Some(pool)
            })
            .collect()
    };
    if let Some(vk) = backend::get() {
        for pool in pools {
            vk.destroy_command_pool(pool);
        }
    }
}
