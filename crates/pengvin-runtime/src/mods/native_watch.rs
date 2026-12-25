//! The native watch table (ABI v1.6): mods watch the title's scripts calling one native. The
//! script interpreter calls every native at one site, `lea rcx, [rsp+0xa8]; vzeroupper; call r15`
//! (the call's context, then its handler). Nothing there changes until the first watch: then the
//! site's first instruction becomes a jump to a stub near it, which goes back to the site's call for
//! an unwatched handler and sends a watched one through [`dispatch`]. With the last watch gone the
//! site's bytes come back. Either way the handler returns to the site's next instruction, as before.
//!
//! A mod can put a call of its own code in place of `vzeroupper; call r15`; every native, watched or
//! not, then goes through that code. Such a mod looks for the site as the title has it, so the jump
//! waits until every mod has loaded ([`loaded`]).

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use pengvin_mod::native_watch::{NativePostFn, NativePreFn, NativeWatchDesc};

use crate::script_hook::Context;

/// The title 1.0.2.1's call of a native from its scripts.
const SITE: usize = 0x3de_7503;
const SITE_BYTES: [u8; 14] = [
    0x48, 0x8D, 0x8C, 0x24, 0xA8, 0x00, 0x00, 0x00, // lea rcx, [rsp+0xa8]
    0xC5, 0xF8, 0x77, // vzeroupper
    0x41, 0xFF, 0xD7, // call r15
];
/// The jump takes the `lea`'s 8 bytes, written whole; threads only ever stand at its start.
const JUMP: usize = 8;
/// A near call, followed by a nop: what a mod puts in place of the site's `vzeroupper; call r15`.
const CALL: u8 = 0xE8;
const NOP: u8 = 0x90;
const TIMESTAMP: u32 = 1_794_606_036;
const PAGE: usize = 0x1000;
/// Watched handlers the stub looks for itself; past that it sends every call to [`dispatch`].
const SLOTS: usize = 64;
/// The stub's count of slots to look at, or [`ALL`].
const D_COUNT: usize = 0;
const D_SLOTS: usize = 8;
const ALL: u32 = u32::MAX;

struct Watch {
    handle: u64,
    owner: usize,
    hash: u64,
    handler: usize,
    pre: Option<NativePreFn>,
    post: Option<NativePostFn>,
    user: usize,
    /// Its callbacks under way.
    running: AtomicU32,
    removed: AtomicBool,
}

thread_local! {
    /// The watches whose callbacks run on this thread, innermost last.
    static INSIDE: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

/// Wakes an unwatch waiting for a watch's last callback to end.
static ENDED: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

impl Watch {
    fn enter(&self) -> bool {
        self.running.fetch_add(1, Ordering::SeqCst);
        if self.removed.load(Ordering::SeqCst) {
            self.ended();
            return false;
        }
        INSIDE.with_borrow_mut(|inside| inside.push(self.handle));
        true
    }

    fn leave(&self) {
        INSIDE.with_borrow_mut(|inside| inside.pop());
        self.ended();
    }

    fn ended(&self) {
        if self.running.fetch_sub(1, Ordering::SeqCst) == 1 && self.removed.load(Ordering::SeqCst) {
            let _ended = ENDED.0.lock().unwrap_or_else(|e| e.into_inner());
            ENDED.1.notify_all();
        }
    }

    /// No callback of it starts from now on; returns once none runs, unless this thread is in one.
    fn retire(&self) {
        self.removed.store(true, Ordering::SeqCst);
        if INSIDE.with_borrow(|inside| inside.contains(&self.handle)) {
            return;
        }
        let mut ended = ENDED.0.lock().unwrap_or_else(|e| e.into_inner());
        while self.running.load(Ordering::SeqCst) != 0 {
            ended = ENDED.1.wait(ended).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Where a mod's own call at the site `at` goes, if one took the place of the title's.
///
/// # Safety
/// `at` is a mapped interpreter site.
unsafe fn mod_call(at: usize) -> Option<usize> {
    // SAFETY: the caller's promise.
    let bytes = unsafe { std::ptr::read_unaligned((at + JUMP) as *const [u8; SITE_BYTES.len() - JUMP]) };
    let [CALL, a, b, c, d, NOP] = bytes else { return None };
    Some((at + JUMP + 5).wrapping_add_signed(i32::from_le_bytes([a, b, c, d]) as isize))
}

/// Whether what follows the site's `lea` is the title's call or a mod's, and nothing else.
///
/// # Safety
/// `at` is a mapped interpreter site.
unsafe fn call_known(at: usize) -> bool {
    // SAFETY: the caller's promise.
    let bytes = unsafe { std::ptr::read_unaligned((at + JUMP) as *const [u8; SITE_BYTES.len() - JUMP]) };
    // SAFETY: as above.
    bytes == SITE_BYTES[JUMP..] || unsafe { mod_call(at) }.is_some()
}

/// Calls a mod's code as the site does: the context in rcx, the native's handler in r15.
///
/// # Safety
/// `call` is from [`mod_call`]; `ctx` and `handler` are what the interpreter calls.
#[unsafe(naked)]
unsafe extern "win64" fn through(ctx: *mut Context, handler: usize, call: usize) {
    core::arch::naked_asm!(
        "push r15",
        "sub rsp, 0x20",
        "mov r15, rdx",
        "call r8",
        "add rsp, 0x20",
        "pop r15",
        "ret",
    )
}

/// The site and its stub: code in the first page, the watched handlers in the second.
struct Site {
    at: usize,
    data: usize,
    original: [u8; JUMP],
    jump: [u8; JUMP],
    on: bool,
}

impl Site {
    /// # Safety
    /// `at` holds [`SITE_BYTES`]'s code, mapped, and `watches` outlives every call through it.
    unsafe fn new(at: usize, watches: *const Watches) -> Option<Site> {
        // The 8 bytes are written as one store, which a thread fetching them sees whole only
        // within one cache line.
        if at % 64 + JUMP > 64 {
            return None;
        }
        // SAFETY: the caller's promise.
        let first = unsafe { std::ptr::read_unaligned(at as *const [u8; JUMP]) };
        // SAFETY: as above.
        if first != SITE_BYTES[..JUMP] || !unsafe { call_known(at) } {
            return None;
        }
        let place = pengvin_linux::mem::near(at..at + JUMP, 2 * PAGE).ok()?;
        let code = place.as_ptr() as usize;
        let data = code + PAGE;
        let body = stub(code, data, at, watches as usize);
        // SAFETY: the fresh mapping, writable and two pages long; nothing runs it yet.
        unsafe { std::ptr::copy_nonoverlapping(body.as_ptr(), place.as_ptr(), body.len()) };
        if pengvin_linux::mem::seal(place, PAGE).is_err() {
            pengvin_linux::mem::unmap_near(place);
            return None;
        }
        pengvin_probe::code(code, PAGE, at, "native watch");
        let mut jump = [0xCC; JUMP];
        jump[..5].copy_from_slice(&pengvin_loader::near::jump(at, code)?);
        let mut original = [0; JUMP];
        original.copy_from_slice(&SITE_BYTES[..JUMP]);
        Some(Site { at, data, original, jump, on: false })
    }

    fn count(&self) -> &AtomicU32 {
        // SAFETY: the stub's data page lives for the process; aligned.
        unsafe { AtomicU32::from_ptr((self.data + D_COUNT) as *mut u32) }
    }

    fn slot(&self, i: usize) -> &AtomicU64 {
        // SAFETY: as above; `i < SLOTS`.
        unsafe { AtomicU64::from_ptr((self.data + D_SLOTS + 8 * i) as *mut u64) }
    }

    /// The stub looks for `handlers`. A handler kept keeps its slot, so a call never misses it.
    fn look_for(&self, handlers: &BTreeSet<usize>) {
        let mut placed = BTreeSet::new();
        for i in 0..SLOTS {
            let h = self.slot(i).load(Ordering::Relaxed) as usize;
            if h != 0 && !handlers.contains(&h) {
                self.slot(i).store(0, Ordering::Release);
            } else if h != 0 {
                placed.insert(h);
            }
        }
        let mut free = (0..SLOTS).filter(|&i| self.slot(i).load(Ordering::Relaxed) == 0);
        let mut fits = true;
        for &h in handlers.difference(&placed) {
            match free.next() {
                Some(i) => self.slot(i).store(h as u64, Ordering::Release),
                None => fits = false,
            }
        }
        let used = (0..SLOTS).rev().find(|&i| self.slot(i).load(Ordering::Relaxed) != 0);
        let count = if fits { used.map_or(0, |i| i as u32 + 1) } else { ALL };
        self.count().store(count, Ordering::Release);
    }

    /// Puts the jump in or the site's own bytes back. No jump goes in once the rest of the site is
    /// changed in a way [`dispatch`] would not follow.
    fn set(&mut self, on: bool) -> bool {
        if self.on == on {
            return true;
        }
        // SAFETY: the site [`Site::new`] was given.
        if on && !unsafe { call_known(self.at) } {
            return false;
        }
        let (from, to) = if on { (self.original, self.jump) } else { (self.jump, self.original) };
        let mut matched = false;
        // SAFETY: the site's 8 bytes, checked below to be what they were left as; one store.
        let patched = unsafe {
            pengvin_linux::mem::patch_reporting(self.at, JUMP, |bytes| {
                let ptr = bytes.as_mut_ptr().cast::<u64>();
                matched = ptr.read_unaligned() == u64::from_le_bytes(from);
                if matched {
                    ptr.write_unaligned(u64::from_le_bytes(to));
                    std::sync::atomic::fence(Ordering::SeqCst);
                }
            })
        };
        if patched.is_ok() && matched {
            self.on = on;
        }
        self.on == on
    }
}

/// The stub: the site's `lea`, then for a handler it does not look for back to the rest of the site,
/// else `vzeroupper` and `dispatch(context, handler, watches)`, which returns to the instruction
/// after the site.
fn stub(code: usize, data: usize, at: usize, watches: usize) -> Vec<u8> {
    let mut c = Vec::with_capacity(128);
    let rip = |c: &Vec<u8>, to: usize| ((to as i64) - ((code + c.len() + 4) as i64)) as i32;
    let rel8 = |from_end: usize, to: usize| (to as isize - from_end as isize) as i8 as u8;
    c.extend_from_slice(&SITE_BYTES[..JUMP]);
    c.extend([0x8B, 0x05]); // mov eax, [rip+count]
    c.extend(rip(&c, data + D_COUNT).to_le_bytes());
    c.extend([0x85, 0xC0, 0x75, 0]); // test eax, eax; jnz look
    let to_look = c.len();
    let fast = c.len();
    c.push(0xE9); // jmp to the site's call
    c.extend(rip(&c, at + JUMP).to_le_bytes());
    let look = c.len();
    c[to_look - 1] = rel8(to_look, look);
    c.extend([0x83, 0xF8, SLOTS as u8, 0x77, 0]); // cmp eax, SLOTS; ja slow
    let to_slow_all = c.len();
    c.extend([0x48, 0x8D, 0x15]); // lea rdx, [rip+slots]
    c.extend(rip(&c, data + D_SLOTS).to_le_bytes());
    let next = c.len();
    c.extend([0x4C, 0x3B, 0x3A, 0x74, 0]); // cmp r15, [rdx]; je slow
    let to_slow_found = c.len();
    c.extend([0x48, 0x83, 0xC2, 0x08, 0xFF, 0xC8, 0x75, 0]); // add rdx, 8; dec eax; jnz next
    let to_next = c.len();
    c[to_next - 1] = rel8(to_next, next);
    c.extend([0xEB, 0]); // jmp fast
    let to_fast = c.len();
    c[to_fast - 1] = rel8(to_fast, fast);
    let slow = c.len();
    c[to_slow_all - 1] = rel8(to_slow_all, slow);
    c[to_slow_found - 1] = rel8(to_slow_found, slow);
    c.extend_from_slice(&SITE_BYTES[JUMP..11]);
    c.extend([0x4C, 0x89, 0xFA, 0x49, 0xB8]); // mov rdx, r15; mov r8, watches
    c.extend((watches as u64).to_le_bytes());
    c.extend([0x48, 0xB8]); // mov rax, back
    c.extend(((at + SITE_BYTES.len()) as u64).to_le_bytes());
    c.extend([0x50, 0x48, 0xB8]); // push rax; mov rax, dispatch
    c.extend((dispatch as *const () as u64).to_le_bytes());
    c.extend([0xFF, 0xE0]); // jmp rax
    c
}

type Table = HashMap<usize, Arc<[Arc<Watch>]>>;

struct State {
    watches: Vec<Arc<Watch>>,
    site: Option<Site>,
}

/// The watches at one interpreter site.
pub(super) struct Watches {
    at: usize,
    /// While set, the site stays as it is, whatever is watched.
    held: &'static AtomicBool,
    next: AtomicU64,
    state: Mutex<State>,
    /// Each watched handler's watches, in the order they were set; read by [`dispatch`].
    table: Mutex<Arc<Table>>,
}

impl Watches {
    /// # Safety
    /// As [`Site::new`]; the box is never dropped while the site may jump to the stub.
    unsafe fn new(at: usize, held: &'static AtomicBool) -> Option<Box<Watches>> {
        let watches = Box::new(Watches {
            at,
            held,
            next: AtomicU64::new(0),
            state: Mutex::new(State { watches: Vec::new(), site: None }),
            table: Mutex::new(Arc::default()),
        });
        // SAFETY: the caller's promise; the box's address is stable.
        let site = unsafe { Site::new(at, &*watches) }?;
        watches.state.lock().unwrap_or_else(|e| e.into_inner()).site = Some(site);
        Some(watches)
    }

    /// Makes the table and the stub follow `state`'s watches; the site jumps while there are any.
    fn publish(&self, state: &mut State) -> bool {
        let mut table: HashMap<usize, Vec<Arc<Watch>>> = HashMap::new();
        for w in &state.watches {
            table.entry(w.handler).or_default().push(w.clone());
        }
        let handlers: BTreeSet<usize> = table.keys().copied().collect();
        let table: Table = table.into_iter().map(|(h, list)| (h, Arc::from(list))).collect();
        *self.table.lock().unwrap_or_else(|e| e.into_inner()) = Arc::new(table);
        let Some(site) = state.site.as_mut() else {
            return false;
        };
        site.look_for(&handlers);
        self.held.load(Ordering::SeqCst) || site.set(!handlers.is_empty())
    }

    /// A nonzero handle, or 0 when the site could not be changed.
    fn watch(
        &self,
        owner: usize,
        hash: u64,
        handler: usize,
        pre: Option<NativePreFn>,
        post: Option<NativePostFn>,
        user: usize,
    ) -> u64 {
        let handle = self.next.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        if handle == 0 || handler == 0 {
            return 0;
        }
        let watch = Arc::new(Watch {
            handle,
            owner,
            hash,
            handler,
            pre,
            post,
            user,
            running: AtomicU32::new(0),
            removed: AtomicBool::new(false),
        });
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.watches.push(watch);
        if self.publish(&mut state) {
            return handle;
        }
        state.watches.retain(|w| w.handle != handle);
        self.publish(&mut state);
        0
    }

    /// Ends `owner`'s watch `handle`; false from inside one of its own callbacks.
    fn unwatch(&self, owner: usize, handle: u64) -> bool {
        if INSIDE.with_borrow(|inside| inside.contains(&handle)) {
            return false;
        }
        let removed = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(i) = state.watches.iter().position(|w| w.handle == handle && w.owner == owner) else {
                return false;
            };
            let removed = state.watches.remove(i);
            self.publish(&mut state);
            removed
        };
        removed.retire();
        true
    }

    /// The site follows the watches after it was held. When it cannot, they all end; whose they were.
    fn settle(&self) -> BTreeSet<usize> {
        let ended = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if self.publish(&mut state) {
                return BTreeSet::new();
            }
            let ended = std::mem::take(&mut state.watches);
            self.publish(&mut state);
            ended
        };
        for w in &ended {
            w.retire();
        }
        ended.iter().map(|w| w.owner).collect()
    }

    /// Ends every watch of `owner`'s.
    fn close_owner(&self, owner: usize) {
        let removed: Vec<_> = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let (gone, kept) = std::mem::take(&mut state.watches).into_iter().partition(|w| w.owner == owner);
            state.watches = kept;
            self.publish(&mut state);
            gone
        };
        for w in removed {
            w.retire();
        }
    }
}

/// Runs a watched handler's call: each watch's `pre` in the order the watches were set (the first
/// that skips the native ends them, the native's results as it left them), the native, then each
/// `post`. Reached from the stub with the interpreter's frame and shadow space, as the handler is.
///
/// # Safety
/// `ctx` is the interpreter's call context, `handler` its handler, `watches` the stub's.
unsafe extern "win64" fn dispatch(ctx: *mut Context, handler: usize, watches: *const Watches) {
    // SAFETY: the stub's own watches, which outlive it.
    let watches = unsafe { &*watches };
    let native = || {
        // SAFETY: the watches' site.
        if let Some(call) = unsafe { mod_call(watches.at) } {
            // SAFETY: the mod's code, called as the site calls it.
            return unsafe { through(ctx, handler, call) };
        }
        // SAFETY: the handler the interpreter was about to call, with its context.
        let f: extern "win64" fn(*mut Context) = unsafe { std::mem::transmute(handler) };
        f(ctx);
    };
    let list = watches.table.lock().unwrap_or_else(|e| e.into_inner()).get(&handler).cloned();
    let Some(list) = list else {
        return native();
    };
    // SAFETY: the interpreter's context for this call.
    let (args, argc, results) = unsafe {
        ((*ctx).args.cast_const(), u32::try_from((*ctx).argc).unwrap_or(0), (*ctx).ret)
    };
    for w in list.iter() {
        if let Some(pre) = w.pre
            && w.enter()
        {
            // SAFETY: the mod's callback, given the native's own cells.
            let skip = super::natives::as_script_thread(|| unsafe { pre(w.user, w.hash, args, argc, results) });
            w.leave();
            if skip {
                return;
            }
        }
    }
    native();
    for w in list.iter() {
        if let Some(post) = w.post
            && w.enter()
        {
            // SAFETY: as above.
            super::natives::as_script_thread(|| unsafe { post(w.user, w.hash, args, argc, results) });
            w.leave();
        }
    }
}

static TITLE: OnceLock<Option<&'static Watches>> = OnceLock::new();
/// Mods are still loading.
static LOADING: AtomicBool = AtomicBool::new(true);

/// Every mod has loaded and its patches are in: the site follows the watches from here on. When a
/// mod's patch keeps it from that, the watches set so far end; the owners who had any.
pub(super) fn loaded() -> BTreeSet<usize> {
    // A first watch being set right now either sees this or is in `TITLE` below.
    LOADING.store(false, Ordering::SeqCst);
    TITLE.get().copied().flatten().map(Watches::settle).unwrap_or_default()
}

/// The title's site, made ready at the first watch: the title 1.0.2.1 only.
fn title_watches() -> Option<&'static Watches> {
    *TITLE.get_or_init(|| {
        let base = super::TITLE_BASE.load(Ordering::Acquire);
        let size = super::TITLE_IMAGE_SIZE.load(Ordering::Acquire);
        if base == 0 || SITE + SITE_BYTES.len() > size {
            return None;
        }
        // SAFETY: the mapped title's PE headers.
        let timestamp = unsafe {
            let pe = ((base + 0x3C) as *const u32).read_unaligned() as usize;
            ((base + pe + 8) as *const u32).read_unaligned()
        };
        if timestamp != TIMESTAMP {
            return None;
        }
        // SAFETY: the site is in the mapped title, checked by its bytes; the watches live for
        // the process.
        let made = unsafe { Watches::new(base + SITE, &LOADING) }.map(|w| &*Box::leak(w));
        if made.is_none() {
            tracing::warn!("mods: the title's natives cannot be watched: its script interpreter is not as known");
        }
        made
    })
}

pub(super) unsafe extern "C" fn watch_ffi(ctx: usize, desc: *const NativeWatchDesc) -> u64 {
    // SAFETY: `ctx` is the mod's own context, as the host gave it.
    let Some(c) = (unsafe { super::mod_ctx(ctx) }) else {
        return 0;
    };
    if desc.is_null() || !desc.is_aligned() {
        return 0;
    }
    // SAFETY: the leading `size` says how much the mod lends.
    if unsafe { (&raw const (*desc).size).read() } < NativeWatchDesc::SIZE_V1_6 {
        return 0;
    }
    // SAFETY: `size` covers the v1.6 fields.
    let d = unsafe { desc.read() };
    let Some(handler) = super::natives::handler_for_hash(d.hash) else {
        return 0;
    };
    // Under the mod's call lock: a mod that has begun to close (its watches already ended by
    // `close_owner`, its shutdown perhaps running) gets none, so none outlives it.
    c.calls.install(|| title_watches().map_or(0, |w| w.watch(c.owner(), d.hash, handler, d.pre, d.post, d.user)))
}

/// The owner of PengVIn's own watches; no mod's context has this address.
const BUILTIN: usize = 1;

/// Watches the title's native `hash` for PengVIn itself, for the rest of the process; 0 when it
/// cannot.
pub(crate) fn watch_builtin(hash: u64, pre: Option<NativePreFn>, post: Option<NativePostFn>) -> u64 {
    let Some(handler) = super::natives::handler_for_hash(hash) else {
        return 0;
    };
    title_watches().map_or(0, |w| w.watch(BUILTIN, hash, handler, pre, post, 0))
}

pub(super) unsafe extern "C" fn unwatch_ffi(ctx: usize, handle: u64) -> bool {
    // SAFETY: as in `watch_ffi`.
    let Some(c) = (unsafe { super::mod_ctx(ctx) }) else {
        return false;
    };
    TITLE.get().copied().flatten().is_some_and(|w| w.unwatch(c.owner(), handle))
}

/// Ends every watch of a mod that closes.
pub(super) fn close_owner(owner: usize) {
    if let Some(Some(w)) = TITLE.get() {
        w.close_owner(owner);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        static LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
        static SELF_UNWATCH: std::cell::Cell<(usize, u64)> = const { std::cell::Cell::new((0, 0)) };
    }

    fn log(line: String) {
        LOG.with_borrow_mut(|l| l.push(line));
    }

    fn taken() -> Vec<String> {
        LOG.with_borrow_mut(std::mem::take)
    }

    /// `fn(handler, context)` (Win64) that copies the context into its frame and calls the
    /// handler through the interpreter's site, which starts at [`FAKE_SITE`].
    const FAKE: &[u8] = &[
        0x41, 0x57, // push r15
        0x48, 0x81, 0xEC, 0xD0, 0, 0, 0, // sub rsp, 0xd0
        0x49, 0x89, 0xCF, // mov r15, rcx
        0x48, 0x8B, 0x02, 0x48, 0x89, 0x84, 0x24, 0xA8, 0, 0, 0, // [rsp+0xa8] = [rdx]
        0x48, 0x8B, 0x42, 0x08, 0x48, 0x89, 0x84, 0x24, 0xB0, 0, 0, 0, // [rsp+0xb0] = [rdx+8]
        0x48, 0x8B, 0x42, 0x10, 0x48, 0x89, 0x84, 0x24, 0xB8, 0, 0, 0, // [rsp+0xb8] = [rdx+16]
    ];
    const FAKE_TAIL: &[u8] = &[0x48, 0x81, 0xC4, 0xD0, 0, 0, 0, 0x41, 0x5F, 0xC3];
    const FAKE_SITE: usize = FAKE.len();

    struct Interpreter {
        code: usize,
        watches: Box<Watches>,
    }

    impl Interpreter {
        fn new() -> Self {
            static FREE: AtomicBool = AtomicBool::new(false);
            Self::changed(&FREE, |_| ()).unwrap()
        }

        /// One whose site `change` has been at before it is known.
        fn changed(held: &'static AtomicBool, change: impl FnOnce(usize)) -> Option<Self> {
            let bytes = [FAKE, &SITE_BYTES[..], FAKE_TAIL].concat();
            let code = pengvin_linux::mem::code(&bytes).unwrap().as_ptr() as usize;
            change(code + FAKE_SITE);
            // SAFETY: our own page holding the site; the box outlives every call in the test.
            let watches = unsafe { Watches::new(code + FAKE_SITE, held) }?;
            Some(Self { code, watches })
        }

        fn site(&self) -> [u8; 14] {
            // SAFETY: our own code page.
            unsafe { std::ptr::read_unaligned((self.code + FAKE_SITE) as *const [u8; 14]) }
        }

        fn call(&self, handler: extern "win64" fn(*mut Context), arg: u64) -> u64 {
            let mut args = [arg, 0];
            let mut ret = [0u64; 2];
            let mut context = Context { args: args.as_mut_ptr(), ret: ret.as_mut_ptr(), argc: 1, retc: 1 };
            // SAFETY: the fake interpreter, of this shape.
            let f: extern "win64" fn(usize, *mut Context) = unsafe { std::mem::transmute(self.code) };
            f(handler as usize, &mut context);
            ret[0]
        }

        fn watch(&self, owner: usize, handler: extern "win64" fn(*mut Context), user: usize) -> u64 {
            self.watches.watch(owner, 0xA, handler as usize, Some(pre), Some(post), user)
        }
    }

    extern "win64" fn add_one(ctx: *mut Context) {
        // SAFETY: the test's context.
        unsafe { *(*ctx).ret = *(*ctx).args + 1 };
        log("native".into());
    }

    extern "win64" fn double(ctx: *mut Context) {
        // SAFETY: the test's context.
        unsafe { *(*ctx).ret = *(*ctx).args * 2 };
        log("double".into());
    }

    /// User 9 skips the native and answers 777; user 8 tries to unwatch its own watch.
    unsafe extern "C" fn pre(user: usize, hash: u64, args: *const u64, argc: u32, results: *mut u64) -> bool {
        // SAFETY: the native's cells.
        let arg = unsafe { *args };
        log(format!("pre{user} {hash:#x} {argc} {arg}"));
        if user == 8 {
            let (watches, handle) = SELF_UNWATCH.get();
            // SAFETY: the test's watches, alive for the call.
            let done = unsafe { &*(watches as *const Watches) }.unwatch(1, handle);
            log(format!("unwatch from inside {done}"));
        }
        if user == 9 {
            // SAFETY: as above.
            unsafe { *results = 777 };
        }
        user == 9
    }

    unsafe extern "C" fn post(user: usize, _: u64, _: *const u64, _: u32, results: *const u64) {
        // SAFETY: the native's cells.
        log(format!("post{user} {}", unsafe { *results }));
    }

    #[test]
    fn the_site_changes_only_while_a_native_is_watched_and_watches_run_in_order() {
        let fake = Interpreter::new();
        assert_eq!(fake.site(), SITE_BYTES);
        assert_eq!(fake.call(add_one, 5), 6);
        assert_eq!(taken(), ["native"]);

        let first = fake.watch(1, add_one, 1);
        let second = fake.watch(2, add_one, 2);
        assert!(first != 0 && second != 0 && first != second);
        assert_ne!(fake.site(), SITE_BYTES);
        assert_eq!(fake.site()[JUMP..], SITE_BYTES[JUMP..], "the vzeroupper and call stay");
        assert_eq!(fake.call(add_one, 5), 6);
        assert_eq!(taken(), ["pre1 0xa 1 5", "pre2 0xa 1 5", "native", "post1 6", "post2 6"]);
        assert_eq!(fake.call(double, 5), 10, "an unwatched native");
        assert_eq!(taken(), ["double"]);

        // More watched natives than the stub looks for: every call goes through the dispatch.
        let others: Vec<u64> = (1..=SLOTS)
            .map(|i| fake.watches.watch(3, 0xB, 0x1000 * i, None, None, 0))
            .collect();
        assert_eq!(fake.call(add_one, 1), 2);
        assert_eq!(taken(), ["pre1 0xa 1 1", "pre2 0xa 1 1", "native", "post1 2", "post2 2"]);
        assert_eq!(fake.call(double, 1), 2);
        assert_eq!(taken(), ["double"]);
        for handle in others {
            assert!(fake.watches.unwatch(3, handle));
        }
        assert_eq!(fake.call(add_one, 1), 2);
        assert_eq!(taken(), ["pre1 0xa 1 1", "pre2 0xa 1 1", "native", "post1 2", "post2 2"]);

        assert!(!fake.watches.unwatch(2, first), "another mod's watch");
        assert!(fake.watches.unwatch(1, first));
        assert!(fake.watches.unwatch(2, second));
        assert!(!fake.watches.unwatch(2, second), "already gone");
        assert_eq!(fake.site(), SITE_BYTES);
        assert_eq!(fake.call(add_one, 5), 6);
        assert_eq!(taken(), ["native"]);
    }

    #[test]
    fn a_watch_cannot_end_itself_from_its_own_callback() {
        let fake = Interpreter::new();
        let handle = fake.watch(1, add_one, 8);
        SELF_UNWATCH.set((std::ptr::from_ref(&*fake.watches) as usize, handle));
        assert_eq!(fake.call(add_one, 5), 6);
        assert_eq!(taken(), ["pre8 0xa 1 5", "unwatch from inside false", "native", "post8 6"]);
        assert!(fake.watches.unwatch(1, handle));
    }
}
