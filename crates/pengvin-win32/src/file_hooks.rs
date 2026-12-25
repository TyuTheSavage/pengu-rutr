//! File watchers: a mod claims a file when the title opens it to read, and is then called before
//! and after every read of it. Reads of files nobody claimed never come here. A watcher's calls
//! may still begin shortly after its `unwatch` (see [`unwatch`]).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

/// A watcher of the title's file opens and reads. Its calls come from title threads and from
/// DirectStorage workers, several at once, never under a lock of the registry's. A call may begin
/// just after the watcher's [`unwatch`] returned (see there), so what its methods use must stay
/// alive for the process.
pub trait FileWatch: Send + Sync {
    /// The title opened `path` (as the title named it) to read; `len` is its length now. A
    /// nonzero token claims the file for this watcher; 0 leaves it.
    fn open(&self, path: &str, len: u64) -> u64;
    /// The last holder of a claim is gone; `token` is not used again.
    fn close(&self, token: u64);
    /// Before a read of a claimed file: how to read it, and a cookie handed to [`Self::after`].
    fn before(&self, token: u64, read: &Read<'_>) -> (Plan, u64);
    /// After the bytes are produced: `out` is the whole destination, its first `filled` bytes
    /// from the file or the decoder. None: fail the read. Some(n): n bytes served.
    fn after(
        &self,
        token: u64,
        read: &Read<'_>,
        out: &mut [u8],
        filled: usize,
        cookie: u64,
    ) -> Option<usize>;
    /// A DirectStorage open of the claimed file made `object`, the file object the title gets
    /// back. Once per such open, on the opening thread; not for other opens.
    fn object(&self, _token: u64, _object: usize) {}
}

/// One read of a claimed file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Read<'a> {
    pub kind: ReadKind,
    pub compression: u32,
    pub offset: u64,
    pub source_size: u64,
    pub destination_size: u64,
    pub destination: u64,
    pub name: &'a str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadKind {
    DirectStorage,
    ReadFile,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Plan {
    AsUsual,
    /// Read or decode only the first `n` bytes of the destination.
    Prefix(usize),
    /// Read nothing; the watchers fill the destination.
    Skip,
}

struct Watched {
    watcher: Arc<dyn FileWatch>,
    live: AtomicBool,
}

impl Watched {
    /// The watcher, unless it was unwatched.
    fn get(&self) -> Option<&dyn FileWatch> {
        self.live.load(Ordering::Acquire).then_some(&*self.watcher)
    }
}

struct List {
    next: u64,
    watchers: Vec<(u64, Arc<Watched>)>,
}

struct Registry {
    /// How many watchers are registered; read alone on every open.
    count: AtomicUsize,
    list: RwLock<List>,
}

static REGISTRY: Registry = Registry::new();

/// The claims on one open file, in the order their watchers registered. Shared by the file's
/// handle and the reads in flight; each claim's `close` comes when the last holder drops it.
pub struct Claims {
    held: Vec<(Arc<Watched>, u64)>,
}

const _: fn() = || {
    fn shared_across_threads<T: Send + Sync>() {}
    shared_across_threads::<Claims>();
};

impl Registry {
    const fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            list: RwLock::new(List {
                next: 1,
                watchers: Vec::new(),
            }),
        }
    }

    fn list(&self) -> std::sync::RwLockReadGuard<'_, List> {
        self.list.read().unwrap_or_else(|e| e.into_inner())
    }

    fn watch(&self, watcher: Arc<dyn FileWatch>) -> u64 {
        let mut list = self.list.write().unwrap_or_else(|e| e.into_inner());
        let handle = list.next;
        list.next += 1;
        let live = AtomicBool::new(true);
        list.watchers
            .push((handle, Arc::new(Watched { watcher, live })));
        self.count.fetch_add(1, Ordering::Relaxed);
        handle
    }

    /// See [`unwatch`].
    fn unwatch(&self, handle: u64) -> bool {
        let watched = {
            let mut list = self.list.write().unwrap_or_else(|e| e.into_inner());
            let Some(at) = list.watchers.iter().position(|(h, _)| *h == handle) else {
                return false;
            };
            self.count.fetch_sub(1, Ordering::Relaxed);
            list.watchers.remove(at).1
        };
        watched.live.store(false, Ordering::Release);
        // Dropped with the lock released: the watcher's own drop may watch or unwatch.
        drop(watched);
        true
    }

    fn watching(&self) -> bool {
        self.count.load(Ordering::Relaxed) != 0
    }

    fn claim(&self, path: &str, len: u64) -> Option<Arc<Claims>> {
        if !self.watching() {
            return None;
        }
        // The watchers are called with no lock held: one may watch or unwatch from inside.
        let watchers: Vec<Arc<Watched>> = self
            .list()
            .watchers
            .iter()
            .map(|(_, w)| w.clone())
            .collect();
        let held: Vec<_> = watchers
            .into_iter()
            .filter_map(|watched| {
                let token = watched.get()?.open(path, len);
                (token != 0).then_some((watched, token))
            })
            .collect();
        (!held.is_empty()).then(|| Arc::new(Claims { held }))
    }
}

/// Registers a watcher; it is asked about every later open of a file to read, after the watchers
/// registered before it. Returns a nonzero handle.
pub fn watch(watcher: Arc<dyn FileWatch>) -> u64 {
    REGISTRY.watch(watcher)
}

/// Removes a watcher. After this returns, the watcher is asked about no new open and its claims
/// stop calling it (`close` included), except that a call whose check ran on another thread just
/// before this returned may still begin, once. So whatever the watcher's methods use must stay
/// alive after this: hold it for the process. False if `handle` names no registered watcher.
pub fn unwatch(handle: u64) -> bool {
    REGISTRY.unwatch(handle)
}

/// Whether any watcher is registered: one relaxed load.
pub(crate) fn watching() -> bool {
    REGISTRY.watching()
}

/// Asks the watchers, in registration order, whether they claim the file the title opened as
/// `path`; None if none does. With no watcher registered: one relaxed load.
pub fn claim(path: &str, len: u64) -> Option<Arc<Claims>> {
    REGISTRY.claim(path, len)
}

impl Claims {
    /// Asks the claims in order for a plan; the first that is not [`Plan::AsUsual`] is used and
    /// later claims are not asked. Returns the plan and one cookie per claim (0 if not asked).
    pub fn before(&self, read: &Read<'_>) -> (Plan, Vec<u64>) {
        let mut cookies = vec![0; self.held.len()];
        for ((watched, token), cookie) in self.held.iter().zip(&mut cookies) {
            let Some(watcher) = watched.get() else {
                continue;
            };
            let plan;
            (plan, *cookie) = watcher.before(*token, read);
            if plan != Plan::AsUsual {
                return (plan, cookies);
            }
        }
        (Plan::AsUsual, cookies)
    }

    /// Hands the read's bytes to every claim in order, each seeing the count the previous one
    /// served (the first sees `filled`). None, or a count past `out`, from any of them fails the
    /// read and ends the chain. Returns the count served.
    pub fn after(
        &self,
        read: &Read<'_>,
        out: &mut [u8],
        filled: usize,
        cookies: &[u64],
    ) -> Option<usize> {
        let mut served = filled;
        for (at, (watched, token)) in self.held.iter().enumerate() {
            let Some(watcher) = watched.get() else {
                continue;
            };
            let cookie = cookies.get(at).copied().unwrap_or(0);
            served = watcher
                .after(*token, read, out, served, cookie)
                .filter(|&n| n <= out.len())?;
        }
        Some(served)
    }

    /// Tells every claim, in order, the DirectStorage file object made for the file.
    pub fn object(&self, object: usize) {
        for (watched, token) in &self.held {
            if let Some(watcher) = watched.get() {
                watcher.object(*token, object);
            }
        }
    }
}

impl Drop for Claims {
    fn drop(&mut self) {
        for (watched, token) in &self.held {
            if let Some(watcher) = watched.get() {
                watcher.close(*token);
            }
        }
    }
}
