//! Only delay a packed billboard for a root in a selected main-view group.
//! A miss (including stale data or a full bucket) leaves the native fade alone.
//!
//! Selection and list recording belong to the title's frame. The queue can
//! present an older frame between them, so its completion count cannot
//! identify either the selected roots or the next frame's child mask.
use crate::frame;
use std::sync::{LazyLock, Mutex};

type PackedEntry = [u32; 2];
type ChildEntry = [u32; 5];
use pengvin_shader::spirv::{PACKED_PROBES, PACKED_SLOTS};

#[derive(Default)]
struct Roots {
    frame: Option<u64>,
    cells: Vec<PackedEntry>,
    keys: Vec<(u32, f32)>,
}

// The origin wait can occur anywhere in the selector job. In particular,
// two successive jobs can both publish with the same title frame number.
// Once the first culler has acquired a view, subsequent writes are for the
// next view. Keep the acquired data immutable for all remaining batches.
#[derive(Default)]
struct View {
    selected: Vec<Selected>,
    packed: Roots,
    children: Children,
}

const HELD_FRAMES: u64 = 3;

#[derive(Clone, Copy)]
struct Selected {
    key: u128,
    end: f32,
}

const PACKED: u128 = 1 << 16;
const AHEAD: usize = 12;

impl Selected {
    fn packed(&self) -> bool {
        self.key & PACKED != 0
    }

    fn place(&self) -> [f32; 3] {
        [96, 64, 32].map(|at| f32::from_bits((self.key >> at) as u32))
    }

    fn slot(&self) -> u16 {
        self.key as u16
    }

    fn child(&self) -> [u32; 4] {
        let [x, y, z] = self.place().map(f32::to_bits);
        [x, y, z, u32::from(self.slot())]
    }
}

#[derive(Default)]
struct Visibility {
    recorded: Option<u64>,
    uploads: [Option<Upload>; 2],
    active: View,
    pending: View,
    following: Children,
    last: Vec<Selected>,
}

impl Visibility {
    fn publication(&self, now: u64) -> u64 {
        now.wrapping_add(u64::from(self.recorded == Some(now)))
    }

    fn recent(&self, frame: u64) -> bool {
        self.recorded
            .is_some_and(|recorded| frame.wrapping_sub(recorded) <= HELD_FRAMES)
    }

    fn acquire(&mut self, now: u64) -> &View {
        if self.recorded != Some(now) {
            if !self.recent(now) {
                self.last.clear();
            }
            self.uploads = Default::default();
            self.recorded = Some(now);
            std::mem::swap(&mut self.active, &mut self.pending);
            // Only a previously unconsumed table may arrive one frame late.
            for stamp in [
                &mut self.active.packed.frame,
                &mut self.active.children.frame,
            ] {
                *stamp = stamp.filter(|f| now.wrapping_sub(*f) <= 1).map(|_| now);
            }
            self.active.resolve(now, &mut self.last);
            // Child coverage produced alongside this selection is consumed
            // by the parent one view later. Recycle storage, never entries.
            std::mem::swap(&mut self.pending.children, &mut self.following);
            self.pending.packed.frame = None;
            self.following.frame = None;
            let next = now.wrapping_add(1);
            self.pending.children.frame = self
                .pending
                .children
                .frame
                .filter(|f| next.wrapping_sub(*f) <= 1)
                .map(|_| next);
        }
        &self.active
    }
}

static VISIBILITY: LazyLock<Mutex<Visibility>> = LazyLock::new(Mutex::default);

// These are exactly the slots read by the GPU. Entries are never deleted
// during construction, so the first empty slot also terminates a CPU lookup.
fn probes(hash: u32, slots: u32, count: u32) -> impl Iterator<Item = usize> {
    let first = hash >> (slots.leading_zeros() + 1);
    (0..count).map(move |i| {
        let at = first.wrapping_add(i.wrapping_mul(hash | 1));
        (at & (slots - 1)) as usize
    })
}

// A full probe chain need not mean a full table. Selection order varies
// between jobs, so dropping the last insert can flash a different billboard
// each frame. Move at most two occupants, only to their own legal slots,
// and only after finding an empty destination. Never evict another tree.
#[cold]
fn make_room<T: Copy>(
    cells: &mut [T],
    hash: u32,
    count: u32,
    occupied: impl Fn(T) -> Option<u32>,
) -> Option<usize> {
    let slots = cells.len() as u32;
    for src in probes(hash, slots, count) {
        let key = occupied(cells[src])?;
        for dst in probes(key, slots, count) {
            if occupied(cells[dst]).is_none() {
                cells[dst] = cells[src];
                return Some(src);
            }
        }
    }
    for src in probes(hash, slots, count) {
        let key = occupied(cells[src])?;
        for mid in probes(key, slots, count).filter(|&i| i != src) {
            let other = occupied(cells[mid])?;
            for dst in probes(other, slots, count) {
                if occupied(cells[dst]).is_none() {
                    cells[dst] = cells[mid];
                    cells[mid] = cells[src];
                    return Some(src);
                }
            }
        }
    }
    None
}

impl View {
    fn open(&mut self, frame: u64, culled: bool) {
        match self.children.frame {
            Some(open) if open == frame => {}
            Some(open) if culled && frame.wrapping_sub(open) == 1 => {
                self.children.frame = Some(frame)
            }
            _ => {
                self.selected.clear();
                self.children.begin(frame);
            }
        }
    }

    fn select(&mut self, xyz: [f32; 3], slot: u16, packed: bool, end: f32) {
        if !xyz.iter().all(|x| x.is_finite()) {
            return;
        }
        let place = xyz
            .iter()
            .fold(0, |key, v| key << 32 | u128::from(v.to_bits()));
        let kind = if packed { PACKED } else { 0 };
        self.selected.push(Selected {
            key: place << 32 | kind | u128::from(slot),
            end,
        });
    }

    // Resolve once before either culler sees the view. A distance does not
    // identify an owner. Merge groups with the same exact root and slot
    // before distinct owners compete for the same packed shader key.
    fn resolve(&mut self, frame: u64, last: &mut Vec<Selected>) {
        if self.children.frame.is_none() {
            if last.is_empty() {
                return;
            }
            self.selected.clear();
            self.children.begin(frame);
        }
        self.selected.sort_unstable_by_key(|root| root.key);
        self.selected.dedup_by(|next, kept| {
            let same = next.key == kept.key;
            if same {
                kept.end = if kept.packed() {
                    kept.end.max(next.end)
                } else {
                    kept.end.min(next.end)
                };
            }
            same
        });
        std::mem::swap(last, &mut self.selected);
        for (at, root) in last.iter().enumerate() {
            if let Some(next) = last.get(at + AHEAD) {
                self.children.expect(next.child());
            }
            insert(&mut self.children, &mut self.packed, frame, root);
        }
        let mut newer = last.iter().map(|root| root.key).peekable();
        for root in self.selected.drain(..) {
            while newer.next_if(|&key| key < root.key).is_some() {}
            if newer.peek() != Some(&root.key) && !self.children.selected(root.child()) {
                insert(&mut self.children, &mut self.packed, frame, &root);
            }
        }
        self.packed.fill();
    }
}

fn insert(children: &mut Children, packed: &mut Roots, frame: u64, root: &Selected) {
    let xyz = root.place();
    children.insert(frame, xyz, root.slot(), 0, root.end);
    if root.packed() {
        packed.insert(frame, xyz, root.end);
    }
}

fn expect<T>(cells: &[T], hash: u32) {
    let first = probes(hash, cells.len() as u32, 1).next().unwrap();
    let cell = &raw const cells[first];
    unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(cell.cast()) };
}

impl Roots {
    fn insert(&mut self, frame: u64, [x, y, z]: [f32; 3], end: f32) {
        if !(x.abs() < 13000. && y.abs() < 13000. && z.abs() < 1600.) {
            return;
        }
        if self.frame != Some(frame) {
            self.cells.resize(PACKED_SLOTS as usize, [0; 2]);
            self.cells.fill([0; 2]);
            self.frame = Some(frame);
        }
        // Float rounding can put the two endpoints two cells apart.
        // Include the shader's center even when it is neither endpoint.
        let cells = |v: f32, radius: f32, scale: f32, bias: f32| {
            let cell = |p: f32| (p * scale + bias) as u32;
            cell(v - radius)..=cell(v + radius)
        };
        let xy = |v| cells(v, 0.05, 10., 131072.);
        for a in xy(x) {
            for b in xy(y) {
                for c in cells(z, 0.01, 20., 32768.) {
                    let key = a.wrapping_mul(0x9e37_79b9)
                        ^ b.wrapping_mul(0x85eb_ca6b)
                        ^ c.wrapping_mul(0xc2b2_ae35);
                    self.keys.push((key, end));
                }
            }
        }
    }

    fn fill(&mut self) {
        let mut keys = std::mem::take(&mut self.keys);
        for (at, &(key, end)) in keys.iter().enumerate() {
            if let Some(&(next, _)) = keys.get(at + AHEAD) {
                expect(&self.cells, next);
            }
            self.insert_key(key, end);
        }
        keys.clear();
        self.keys = keys;
    }

    fn insert_key(&mut self, key: u32, end: f32) {
        if key == 0 {
            return; // Reserved for a miss by the shader.
        }
        for at in probes(key, PACKED_SLOTS, PACKED_PROBES) {
            let entry = &mut self.cells[at];
            if entry[0] == 0 {
                *entry = [key, end.to_bits()];
                return;
            }
            if entry[0] == key {
                entry[1] = entry[1].min(end.to_bits());
                return;
            }
        }
        if let Some(at) = make_room(&mut self.cells, key, PACKED_PROBES, |[k, _]| {
            (k != 0).then_some(k)
        }) {
            self.cells[at] = [key, end.to_bits()];
        }
    }

    fn current(&self, frame: u64) -> Option<&[[u32; 2]]> {
        (self.frame == Some(frame)).then_some(&self.cells)
    }
}

pub(super) fn reset() {
    *VISIBILITY.lock().unwrap_or_else(|e| e.into_inner()) = Visibility::default();
}

pub fn selected_tree_roots(packed: bool, roots: impl Iterator<Item = (f32, f32, f32, f32)>) {
    let mut tables = VISIBILITY.lock().unwrap_or_else(|e| e.into_inner());
    let frame = tables.publication(frame::current());
    let culled = tables.recent(frame);
    let pending = &mut tables.pending;
    let mut open = false;
    for (slot, (x, y, z, end)) in roots.enumerate() {
        if !(20.0..=500.).contains(&end) || slot > u16::MAX as usize {
            continue;
        }
        if !std::mem::replace(&mut open, true) {
            pending.open(frame, culled);
        }
        pending.select([x, y, z], slot as u16, packed, end);
    }
}

// A list allocator can reset before another list using this view is
// submitted. Keep shared bytes outside both allocators. Limit the number
// of outstanding snapshots and fall back to the original private upload
// if retirement lags (never wait or overwrite a busy snapshot).
#[derive(Default)]
struct Pool {
    allocated: usize,
    free: Vec<usize>,
}

static POOLS: LazyLock<[Mutex<Pool>; 2]> = LazyLock::new(Default::default);

impl Pool {
    fn take(&mut self, allocate: impl FnOnce() -> Option<usize>) -> Option<usize> {
        if let Some(at) = self.free.pop() {
            return Some(at);
        }
        if self.allocated >= 8 {
            return None;
        }
        let at = allocate()?;
        self.allocated += 1;
        Some(at)
    }
}

struct Slab {
    pool: &'static Mutex<Pool>,
    at: usize,
}

impl Drop for Slab {
    fn drop(&mut self) {
        self.pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .free
            .push(self.at);
    }
}

struct Upload {
    born: u64,
    slab: Option<Slab>,
}

impl Drop for Upload {
    fn drop(&mut self) {
        // First use was recorded after born. Wait for every open list
        // since then and all submitted lanes, including deferred batches.
        if let Some(slab) = self.slab.take() {
            super::sync::retire_since(slab, self.born);
        }
    }
}

pub(super) fn upload(program: u32, private: impl FnOnce(usize) -> u64) -> u64 {
    let mut tables = VISIBILITY.lock().unwrap_or_else(|e| e.into_inner());
    let now = frame::current();
    tables.acquire(now);
    let Visibility {
        active, uploads, ..
    } = &mut *tables;
    let (kind, src, bytes) = match program {
        pengvin_shader::spirv::TREE_CULL => {
            let Some(cells) = active.packed.current(now) else {
                return 0;
            };
            (0, cells.as_ptr().cast::<u8>(), std::mem::size_of_val(cells))
        }
        pengvin_shader::spirv::CHILD_CULL if active.children.frame == Some(now) => {
            let cells = active.children.cells.as_slice();
            (1, cells.as_ptr().cast::<u8>(), std::mem::size_of_val(cells))
        }
        _ => return 0,
    };
    let entry = &mut uploads[kind];
    if let Some(slab) = entry.as_ref().and_then(|u| u.slab.as_ref()) {
        slab.at as u64
    } else {
        let shared = POOLS[kind]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take(|| super::list::tree_upload_slab(bytes));
        let at = if let Some(at) = shared {
            crate::um::used("a tree visibility table", at as u64, bytes as u64);
            *entry = Some(Upload {
                born: super::sync::now(),
                slab: Some(Slab {
                    pool: &POOLS[kind],
                    at,
                }),
            });
            at as u64
        } else {
            private(bytes)
        };
        if at != 0 {
            // SAFETY: the source is immutable under VISIBILITY. Both paths
            // return exclusive CPU upload memory of this table's exact size.
            unsafe { std::ptr::copy_nonoverlapping(src, at as *mut u8, bytes) };
        }
        at
    }
}

// The parent copies its coverage mask one frame after the child marks it.
// Keep CPU records for that same interval, never guest pointers. Every
// command list for the same view can share one immutable upload.
use pengvin_shader::spirv::{CHILD_HASH, CHILD_PROBES, CHILD_SLOTS};
#[derive(Default)]
struct Children {
    frame: Option<u64>,
    cells: Vec<ChildEntry>,
}

fn child_hash(key: [u32; 4]) -> u32 {
    key.into_iter()
        .zip(CHILD_HASH)
        .fold(0, |h, (x, c)| h ^ x.wrapping_mul(c))
}

impl Children {
    fn begin(&mut self, frame: u64) {
        self.cells.resize(CHILD_SLOTS as usize, [0; 5]);
        self.cells.fill([0; 5]);
        self.frame = Some(frame);
    }

    fn expect(&self, key: [u32; 4]) {
        expect(&self.cells, child_hash(key));
    }

    fn selected(&self, key: [u32; 4]) -> bool {
        for at in probes(child_hash(key), CHILD_SLOTS, CHILD_PROBES) {
            let [x, y, z, tag, end] = self.cells[at];
            if tag == 0 && end == 0 {
                return false;
            }
            if [x, y, z, tag >> 8] == key {
                return end != 0;
            }
        }
        false
    }

    fn insert(&mut self, frame: u64, xyz: [f32; 3], slot: u16, alpha: u8, end: f32) {
        if (alpha == 0 && end == 0.) || !xyz.iter().all(|x| x.is_finite()) {
            return;
        }
        if self.frame != Some(frame) {
            self.begin(frame);
        }
        let [x, y, z] = xyz.map(f32::to_bits);
        let slot = u32::from(slot);
        let hash = child_hash([x, y, z, slot]);
        for at in probes(hash, CHILD_SLOTS, CHILD_PROBES) {
            let [a, b, c, d, old] = self.cells[at];
            if (d == 0 && old == 0) || [a, b, c, d >> 8] == [x, y, z, slot] {
                let cutoff = match (old, end) {
                    (0, _) => end.to_bits(),
                    (_, 0.) => old,
                    _ => old.min(end.to_bits()),
                };
                let amount = if alpha == 0 {
                    d & 255
                } else {
                    u32::from(alpha)
                };
                self.cells[at] = [x, y, z, slot << 8 | amount, cutoff];
                return;
            }
        }
        if let Some(at) = make_room(&mut self.cells, hash, CHILD_PROBES, |[a, b, c, d, old]| {
            (d != 0 || old != 0).then(|| child_hash([a, b, c, d >> 8]))
        }) {
            self.cells[at] = [x, y, z, slot << 8 | u32::from(alpha), end.to_bits()];
        }
        // On overflow leave the title's own coverage decision in place.
    }
}

pub fn tree_child_alpha(xyz: [f32; 3], slot: u16, alpha: u8) {
    let mut tables = VISIBILITY.lock().unwrap_or_else(|e| e.into_inner());
    // Parent mask consumes this alpha on the following title frame.
    let f = tables.publication(frame::current()).wrapping_add(1);
    tables.following.insert(f, xyz, slot, alpha, 0.);
}
