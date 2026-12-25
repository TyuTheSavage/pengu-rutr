//! The saves table (ABI v1.6): mods' own blobs in the title's save containers. The game save
//! runtime (`pengvin-hle`'s `xgamesave`) asks [`SaveWatchers::any`] first and does nothing more
//! while no mod watches; otherwise it tells the watchers of each read and lets them join each
//! update it submits. A mod's blobs are stored in the container under names of their own, which
//! no other mod's and none of the title's can be, and the title never sees them.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use pengvin_mod::Utf8;
use pengvin_mod::saves::{SAVE_ABSENT, SAVE_BLOB_MOST, SAVE_FAILED, SaveBlobs, SaveWatcher};

/// Reads one blob: its full length, writing at most `out.len()` bytes, or [`SAVE_ABSENT`] or
/// [`SAVE_FAILED`].
pub type BlobReader<'a> = &'a dyn Fn(&str, &mut [u8]) -> i64;

/// Whether the title's own read or update names a blob.
pub type TitleTouches<'a> = &'a dyn Fn(&str) -> bool;

/// Reads `name` from the stored container `container` now, as [`BlobReader`]; set by the game save
/// runtime.
pub type ReadNow = fn(container: &str, name: &str, out: &mut [u8]) -> i64;

/// The most bytes of a blob name.
const NAME_MOST: usize = 64;

/// What every mod's stored blob name starts with.
const STORED: &str = "~pengvin/mods/";

/// The name `mod_id`'s blob `name` is stored by.
pub fn stored_name(mod_id: &str, name: &str) -> String {
    format!("{STORED}{mod_id}/{name}")
}

/// Whether a stored blob is a mod's, which the title never sees.
pub fn is_mods(name: &str) -> bool {
    name.starts_with(STORED)
}

static READ_NOW: OnceLock<ReadNow> = OnceLock::new();
static WATCHERS: LazyLock<SaveWatchers> = LazyLock::new(SaveWatchers::default);

/// The watchers of the title's saves, for the game save runtime.
pub fn watchers() -> &'static SaveWatchers {
    &WATCHERS
}

/// Lets mods read stored blobs at any time; the game save runtime calls it once it has a store.
pub fn serve_read_now(read: ReadNow) {
    let _ = READ_NOW.set(read);
}

/// A blob name a mod may use: 1 to 64 printable ASCII characters.
fn name_ok(name: &str) -> bool {
    (1..=NAME_MOST).contains(&name.len()) && name.bytes().all(|b| (0x20..=0x7E).contains(&b))
}

struct Entry {
    handle: u64,
    owner: usize,
    /// Whose blobs it reads and writes.
    mod_id: Arc<str>,
    watcher: SaveWatcher,
    user: usize,
    removed: AtomicBool,
    dispatch: Mutex<()>,
}

thread_local! {
    /// The watches whose callbacks run on this thread, outermost first. This thread holds the
    /// `dispatch` lock of each, so it must not take one again: a callback may lead the title into
    /// another save call on the same thread.
    static INSIDE: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

/// Whether a callback of watch `handle` runs further up this thread's stack.
fn inside(handle: u64) -> bool {
    INSIDE.with_borrow(|stack| stack.contains(&handle))
}

#[derive(Default)]
pub struct SaveWatchers {
    next: AtomicU64,
    count: AtomicUsize,
    entries: Mutex<Arc<Vec<Arc<Entry>>>>,
}

impl SaveWatchers {
    /// Whether any mod watches; nothing else here needs calling while none does.
    pub fn any(&self) -> bool {
        self.count.load(Ordering::Acquire) != 0
    }

    /// The title read a blob by this name or wrote one: from now on no mod may use it.
    fn refused(&self, name: &str) -> bool {
        !name_ok(name)
    }

    fn edit<T>(&self, change: impl FnOnce(&mut Vec<Arc<Entry>>) -> T) -> T {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let result = change(Arc::make_mut(&mut entries));
        self.count.store(entries.len(), Ordering::Release);
        result
    }

    /// A nonzero handle for `watcher`, copied, or 0.
    pub fn watch(&self, owner: usize, mod_id: &str, watcher: &SaveWatcher, user: usize) -> u64 {
        if watcher.size < SaveWatcher::SIZE_V1_6 {
            return 0;
        }
        let handle = self.next.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        if handle == 0 {
            return 0;
        }
        let entry = Arc::new(Entry {
            handle,
            owner,
            mod_id: Arc::from(mod_id),
            watcher: *watcher,
            user,
            removed: AtomicBool::new(false),
            dispatch: Mutex::new(()),
        });
        self.edit(|e| e.push(entry));
        handle
    }

    /// Ends a watch of `owner`'s. Returns once no callback of it runs, unless called from one.
    pub fn unwatch(&self, owner: usize, handle: u64) -> bool {
        let removed = self.edit(|entries| {
            let i = entries.iter().position(|e| e.handle == handle && e.owner == owner)?;
            Some(entries.remove(i))
        });
        removed.map(|entry| Self::retire(&entry)).is_some()
    }

    /// Ends every watch of `owner`'s.
    pub fn close_owner(&self, owner: usize) {
        let removed = self.edit(|entries| {
            let (gone, kept) = std::mem::take(entries).into_iter().partition(|e| e.owner == owner);
            *entries = kept;
            gone
        });
        removed.iter().for_each(Self::retire);
    }

    fn retire(entry: &Arc<Entry>) {
        entry.removed.store(true, Ordering::Release);
        if !inside(entry.handle) {
            drop(entry.dispatch.lock().unwrap_or_else(|e| e.into_inner()));
        }
    }

    fn each(&self, mut call: impl FnMut(&Entry)) {
        let entries = self.entries.lock().unwrap_or_else(|e| e.into_inner()).clone();
        for entry in entries.iter() {
            // Held already when this is a nested dispatch from one of this watch's own callbacks.
            let _dispatch = (!inside(entry.handle)).then(|| entry.dispatch.lock().unwrap_or_else(|e| e.into_inner()));
            if entry.removed.load(Ordering::Acquire) {
                continue;
            }
            INSIDE.with_borrow_mut(|stack| stack.push(entry.handle));
            call(entry);
            INSIDE.with_borrow_mut(|stack| stack.pop());
        }
    }

    /// The title is about to read blobs from `container`.
    pub fn read_begins(&self, container: &str) {
        let name = Utf8::new(container);
        self.each(|e| {
            if let Some(begins) = e.watcher.on_read_begins {
                // SAFETY: the mod's callback, with its own `user`.
                unsafe { begins(e.user, name) };
            }
        });
    }

    /// The title read blobs from `container`, asking for those `asked` names; `read` reads them as
    /// that read found them.
    pub fn read_done(&self, container: &str, asked: TitleTouches<'_>, read: BlobReader<'_>) {
        let name = Utf8::new(container);
        self.each(|e| {
            if let Some(on_read) = e.watcher.on_read {
                let lent = Lent { watchers: self, mod_id: &e.mod_id, read, touches: asked, writes: None };
                // SAFETY: the mod's callback; `blobs` lives for the call.
                unsafe { on_read(e.user, name, &lent.blobs()) };
            }
        });
    }

    /// The title submits an update of `container` writing or erasing the names `title_writes`
    /// holds; `read` reads the container as stored. What the watchers write and erase, in order,
    /// to join the update: `None` erases.
    pub fn write(
        &self,
        container: &str,
        title_writes: TitleTouches<'_>,
        read: BlobReader<'_>,
    ) -> Vec<(String, Option<Vec<u8>>)> {
        let name = Utf8::new(container);
        let mut joined = Vec::new();
        self.each(|e| {
            if let Some(on_write) = e.watcher.on_write {
                let writes = Writes { changes: RefCell::new(Vec::new()) };
                let lent = Lent { watchers: self, mod_id: &e.mod_id, read, touches: title_writes, writes: Some(writes) };
                // SAFETY: the mod's callback; `blobs` lives for the call.
                unsafe { on_write(e.user, name, &lent.blobs()) };
                if let Some(writes) = lent.writes {
                    joined.extend(writes.changes.into_inner());
                }
            }
        });
        joined
    }

    /// After [`write`](Self::write): whether the title's submit of that update of `container`
    /// was accepted.
    pub fn write_done(&self, container: &str, accepted: bool) {
        let name = Utf8::new(container);
        self.each(|e| {
            if let Some(done) = e.watcher.on_write_done {
                // SAFETY: the mod's callback, with its own `user`.
                unsafe { done(e.user, name, accepted) };
            }
        });
    }
}

struct Writes {
    changes: RefCell<Vec<(String, Option<Vec<u8>>)>>,
}

/// What a `SaveBlobs` lent for one callback reaches.
struct Lent<'a> {
    watchers: &'a SaveWatchers,
    /// The mod whose blobs it reads and writes.
    mod_id: &'a str,
    read: BlobReader<'a>,
    /// The names the title's read asks for, or its update writes or erases.
    touches: TitleTouches<'a>,
    /// In `on_write` only.
    writes: Option<Writes>,
}

impl Lent<'_> {
    fn blobs(&self) -> SaveBlobs {
        SaveBlobs {
            ctx: std::ptr::from_ref(self) as usize,
            read: blobs_read,
            write: blobs_write,
            erase: blobs_erase,
            title_touches: blobs_title_touches,
        }
    }

    fn read(&self, name: &str, out: &mut [u8]) -> i64 {
        if self.watchers.refused(name) {
            return SAVE_FAILED;
        }
        let stored = stored_name(self.mod_id, name);
        // This update's own writes come first.
        if let Some(writes) = &self.writes
            && let Some((_, data)) = writes.changes.borrow().iter().rev().find(|(n, _)| *n == stored)
        {
            return match data {
                Some(data) => copy_out(data, out),
                None => SAVE_ABSENT,
            };
        }
        (self.read)(&stored, out)
    }

    fn change(&self, name: &str, data: Option<Vec<u8>>) -> bool {
        let Some(writes) = &self.writes else {
            return false;
        };
        if self.watchers.refused(name) {
            return false;
        }
        writes.changes.borrow_mut().push((stored_name(self.mod_id, name), data));
        true
    }
}

/// `data` into `out` as far as it holds; `data`'s length.
pub fn copy_out(data: &[u8], out: &mut [u8]) -> i64 {
    let n = data.len().min(out.len());
    out[..n].copy_from_slice(&data[..n]);
    data.len() as i64
}

/// The mod's `out[..cap]`, or an empty slice for a null `out`.
///
/// # Safety
/// `out` is null or writable for `cap` bytes.
unsafe fn out_slice<'a>(out: *mut u8, cap: usize) -> &'a mut [u8] {
    if out.is_null() || cap == 0 {
        &mut []
    } else {
        // `from_raw_parts_mut` takes at most `isize::MAX` bytes; no buffer is larger in practice.
        let cap = cap.min(isize::MAX as usize);
        // SAFETY: the caller's promise, for a length no larger than it gave.
        unsafe { std::slice::from_raw_parts_mut(out, cap) }
    }
}

unsafe extern "C" fn blobs_read(ctx: usize, name: Utf8, out: *mut u8, cap: usize) -> i64 {
    // SAFETY: `ctx` is the `Lent` of the callback under way.
    let lent = unsafe { &*(ctx as *const Lent<'_>) };
    // SAFETY: the mod lends its name and buffer for the call.
    match unsafe { name.text(NAME_MOST) } {
        Some(name) => lent.read(name, unsafe { out_slice(out, cap) }),
        None => SAVE_FAILED,
    }
}

unsafe extern "C" fn blobs_write(ctx: usize, name: Utf8, data: *const u8, len: usize) -> bool {
    // SAFETY: as in `blobs_read`.
    let lent = unsafe { &*(ctx as *const Lent<'_>) };
    if len > SAVE_BLOB_MOST as usize || (data.is_null() && len != 0) {
        return false;
    }
    let bytes = if len == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(data, len) }.to_vec() };
    // SAFETY: the mod lends its name for the call.
    unsafe { name.text(NAME_MOST) }.is_some_and(|name| lent.change(name, Some(bytes)))
}

unsafe extern "C" fn blobs_erase(ctx: usize, name: Utf8) -> bool {
    // SAFETY: as in `blobs_read`.
    let lent = unsafe { &*(ctx as *const Lent<'_>) };
    // SAFETY: the mod lends its name for the call.
    unsafe { name.text(NAME_MOST) }.is_some_and(|name| lent.change(name, None))
}

unsafe extern "C" fn blobs_title_touches(ctx: usize, name: Utf8) -> bool {
    // SAFETY: as in `blobs_read`.
    let lent = unsafe { &*(ctx as *const Lent<'_>) };
    // SAFETY: the mod lends its name for the call.
    unsafe { name.text(NAME_MOST) }.is_some_and(|name| (lent.touches)(name))
}

pub(super) unsafe extern "C" fn watch_ffi(ctx: usize, watcher: *const SaveWatcher, user: usize) -> u64 {
    // SAFETY: `ctx` is the mod's own context, as the host gave it.
    let Some(c) = (unsafe { super::mod_ctx(ctx) }) else {
        return 0;
    };
    if watcher.is_null() || !watcher.is_aligned() {
        return 0;
    }
    // SAFETY: the leading `size` says how much the mod lends.
    if unsafe { (&raw const (*watcher).size).read() } < SaveWatcher::SIZE_V1_6 {
        return 0;
    }
    // SAFETY: `size` covers the v1.6 fields.
    let watcher = unsafe { &*watcher };
    // Under the mod's call lock: a mod that has begun to close (its watchers already ended by
    // `close_owner`, its shutdown perhaps running) gets none, so none outlives it.
    c.calls.install(|| watchers().watch(c.owner(), &c.identity.id, watcher, user))
}

pub(super) unsafe extern "C" fn unwatch_ffi(ctx: usize, handle: u64) -> bool {
    // SAFETY: as in `watch_ffi`.
    let Some(c) = (unsafe { super::mod_ctx(ctx) }) else {
        return false;
    };
    watchers().unwatch(c.owner(), handle)
}

pub(super) unsafe extern "C" fn read_now_ffi(
    ctx: usize,
    container: Utf8,
    name: Utf8,
    out: *mut u8,
    cap: usize,
) -> i64 {
    // SAFETY: as in `watch_ffi`.
    let Some(c) = (unsafe { super::mod_ctx(ctx) }) else {
        return SAVE_FAILED;
    };
    // SAFETY: the mod lends its strings and buffer for the call.
    let (Some(container), Some(name)) = (unsafe { container.text(256) }, unsafe { name.text(NAME_MOST) }) else {
        return SAVE_FAILED;
    };
    if watchers().refused(name) {
        return SAVE_FAILED;
    }
    match READ_NOW.get() {
        Some(read) => read(container, &stored_name(&c.identity.id, name), unsafe { out_slice(out, cap) }),
        None => SAVE_FAILED,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        static SEEN: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }

    fn text(s: Utf8) -> String {
        unsafe { s.text(256) }.unwrap().to_owned()
    }

    unsafe extern "C" fn begins(user: usize, c: Utf8) {
        SEEN.with_borrow_mut(|s| s.push(format!("{user} begins {}", text(c))));
    }

    unsafe extern "C" fn on_read(user: usize, c: Utf8, blobs: *const SaveBlobs) {
        let b = unsafe { &*blobs };
        let mut out = [0u8; 8];
        let got = unsafe { (b.read)(b.ctx, Utf8::new("mine"), out.as_mut_ptr(), out.len()) };
        let wrote = unsafe { (b.write)(b.ctx, Utf8::new("mine"), out.as_ptr(), 1) };
        let touches = |n: &str| unsafe { (b.title_touches)(b.ctx, Utf8::new(n)) };
        let asked = (touches("data"), touches("mine"));
        SEEN.with_borrow_mut(|s| s.push(format!("{user} read {} {got} write {wrote} asked {asked:?}", text(c))));
    }

    unsafe extern "C" fn on_write(user: usize, _: Utf8, blobs: *const SaveBlobs) {
        let b = unsafe { &*blobs };
        let w = |name: &str, data: &[u8]| unsafe { (b.write)(b.ctx, Utf8::new(name), data.as_ptr(), data.len()) };
        let big = vec![0u8; SAVE_BLOB_MOST as usize + 1];
        let results = [
            w("mine", b"new"),
            w("title's", b"x"),
            w("", b"x"),
            w(&"n".repeat(65), b"x"),
            w("tab\there", b"x"),
            w("big", &big),
            unsafe { (b.erase)(b.ctx, Utf8::new("old")) },
        ];
        let mut out = [0u8; 3];
        let back = unsafe { (b.read)(b.ctx, Utf8::new("mine"), out.as_mut_ptr(), 3) };
        let erased = unsafe { (b.read)(b.ctx, Utf8::new("old"), out.as_mut_ptr(), 0) };
        let touches = |n: &str| unsafe { (b.title_touches)(b.ctx, Utf8::new(n)) };
        let title = (touches("title's"), touches("mine"));
        SEEN.with_borrow_mut(|s| {
            s.push(format!("{user} write {results:?} back {back} {out:?} erased {erased} title {title:?}"))
        });
    }

    unsafe extern "C" fn write_done(user: usize, c: Utf8, accepted: bool) {
        SEEN.with_borrow_mut(|s| s.push(format!("{user} done {} {accepted}", text(c))));
    }

    fn watcher() -> SaveWatcher {
        SaveWatcher {
            size: SaveWatcher::SIZE_V1_6,
            on_read_begins: Some(begins),
            on_read: Some(on_read),
            on_write: Some(on_write),
            on_write_done: Some(write_done),
        }
    }

    fn seen() -> Vec<String> {
        SEEN.with_borrow_mut(std::mem::take)
    }

    #[test]
    fn watchers_see_reads_and_join_writes_with_names_checked() {
        let watchers = SaveWatchers::default();
        assert!(!watchers.any());
        let short = SaveWatcher { size: SaveWatcher::SIZE_V1_6 - 1, ..watcher() };
        assert_eq!(watchers.watch(1, "a", &short, 7), 0, "too small a watcher");
        let handle = watchers.watch(1, "a", &watcher(), 7);
        assert_ne!(handle, 0);
        assert!(watchers.any());

        watchers.read_begins("SARC0001");
        let read = |name: &str, out: &mut [u8]| match name {
            "~pengvin/mods/a/mine" => copy_out(b"stored", out),
            "~pengvin/mods/a/data" => copy_out(b"own", out),
            _ => SAVE_ABSENT,
        };
        watchers.read_done("SARC0001", &|n| n == "data", &read);
        assert_eq!(seen(), ["7 begins SARC0001", "7 read SARC0001 6 write false asked (true, false)"]);

        let joined = watchers.write("SARC0001", &|n| n == "title's", &read);
        assert_eq!(
            seen(),
            ["7 write [true, true, false, false, false, false, true] back 3 [110, 101, 119] erased -1 title (true, false)"]
        );
        watchers.write_done("SARC0001", false);
        assert_eq!(seen(), ["7 done SARC0001 false"]);
        assert_eq!(
            joined,
            [
                ("~pengvin/mods/a/mine".to_owned(), Some(b"new".to_vec())),
                ("~pengvin/mods/a/title's".to_owned(), Some(b"x".to_vec())),
                ("~pengvin/mods/a/old".to_owned(), None),
            ]
        );
        let mut out = [0u8; 4];
        let lent = Lent { watchers: &watchers, mod_id: "a", read: &read, touches: &|_| false, writes: None };
        assert_eq!(lent.read("data", &mut out), 3, "a name the title also uses is the mod's own");
        assert_eq!(&out[..3], b"own");

        assert!(!watchers.unwatch(2, handle), "another mod's watch");
        assert!(watchers.unwatch(1, handle));
        assert!(!watchers.any());
        watchers.read_begins("SARC0001");
        assert!(seen().is_empty());
    }

    #[test]
    fn two_mods_blobs_of_one_name_never_meet() {
        unsafe extern "C" fn write_own(user: usize, _: Utf8, blobs: *const SaveBlobs) {
            let b = unsafe { &*blobs };
            let data = [user as u8];
            let mut out = [0u8; 1];
            let before = unsafe { (b.read)(b.ctx, Utf8::new("note"), out.as_mut_ptr(), 1) };
            let wrote = unsafe { (b.write)(b.ctx, Utf8::new("note"), data.as_ptr(), 1) };
            SEEN.with_borrow_mut(|s| s.push(format!("{user} found {before} {out:?} wrote {wrote}")));
        }
        let watchers = SaveWatchers::default();
        let w = SaveWatcher { on_write: Some(write_own), ..watcher() };
        watchers.watch(1, "a", &w, 1);
        watchers.watch(2, "b", &w, 2);
        let stored = |name: &str, out: &mut [u8]| match name {
            "~pengvin/mods/a/note" => copy_out(b"A", out),
            _ => SAVE_ABSENT,
        };
        let joined = watchers.write("c", &|_| false, &stored);
        assert_eq!(seen(), ["1 found 1 [65] wrote true", "2 found -1 [0] wrote true"], "each reads only its own");
        assert_eq!(joined, [
            ("~pengvin/mods/a/note".to_owned(), Some(vec![1])),
            ("~pengvin/mods/b/note".to_owned(), Some(vec![2])),
        ]);
        let names = ["~pengvin/mods/a/note", "~pengvin/mods/b/x", "Save Game Data", "note", "~pengvin/other"];
        let mods: Vec<bool> = names.iter().map(|n| is_mods(n)).collect();
        assert_eq!(mods, [true, true, false, false, false]);
    }

    #[test]
    fn a_callback_that_leads_into_another_save_call_on_its_thread_goes_on() {
        static WATCHERS: LazyLock<SaveWatchers> = LazyLock::new(SaveWatchers::default);
        static FIRST: AtomicU64 = AtomicU64::new(0);
        static LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());
        unsafe extern "C" fn first(_: usize, c: Utf8) {
            let c = text(c);
            LOG.lock().unwrap().push(format!("first {c}"));
            if c == "outer" {
                // As if the mod called into the title and it read another container on this thread.
                WATCHERS.read_begins("nested");
            }
        }
        unsafe extern "C" fn second(_: usize, c: Utf8) {
            let c = text(c);
            LOG.lock().unwrap().push(format!("second {c}"));
            if c == "nested" {
                // Ends the watch whose callback runs further up this thread, not the innermost.
                assert!(WATCHERS.unwatch(1, FIRST.load(Ordering::Acquire)));
            }
        }
        let w = |begins| SaveWatcher {
            size: SaveWatcher::SIZE_V1_6,
            on_read_begins: Some(begins),
            on_read: None,
            on_write: None,
            on_write_done: None,
        };
        FIRST.store(WATCHERS.watch(1, "a", &w(first), 0), Ordering::Release);
        WATCHERS.watch(2, "b", &w(second), 0);
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            WATCHERS.read_begins("outer");
            WATCHERS.read_begins("after");
            done.send(()).unwrap();
        });
        finished
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("a save call made from a watcher's callback deadlocked");
        assert_eq!(
            *LOG.lock().unwrap(),
            ["first outer", "first nested", "second nested", "second outer", "second after"]
        );
    }
}
