use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering};

use pengvin_shader::spirv::{MOST_CONSTANT_BYTES, ROOT_BINDINGS, ROOT_SHIFTS, Root, RootSource};
use smallvec::SmallVec;

use super::{CommandList, backend, heap};
use crate::d3d12x::descriptors::indexed::heap::{self as card_heap, Heap, ROOT_WORDS, Row};
use crate::d3d12x::descriptors::indexed::roots::{BUFFER_ALIGN, CONSTANT_ALIGN, Roots};
use crate::um::CardView;
use crate::vk::ffi::{VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_BIND_POINT_GRAPHICS, VkDescriptorBufferInfo};

pub(super) const AT: usize = ROOT_SHIFTS as usize;
const END: usize = AT + 2;

struct Pushed {
    words: [[u32; 4]; ROOT_BINDINGS as usize],
    grains: [u32; ROOT_BINDINGS as usize],
    valid: u32,
    shifts: [u32; 2],
    /// What the bank of push data holds, where the card has a descriptor heap.
    bank: [u32; ROOT_WORDS],
}

struct Buffer {
    info: VkDescriptorBufferInfo,
    address: u64,
}

const LATELY: usize = 128;

/// The descriptors the list being recorded gave to buffers.
#[derive(Default)]
struct Rows {
    held: Vec<Row>,
    lately: Vec<(u64, u32, u32)>,
}

impl Rows {
    fn find(&mut self, heap: &'static Heap, address: u64, bytes: u32) -> u32 {
        self.lately.resize(LATELY, (0, 0, 0));
        let at = (address ^ u64::from(bytes).rotate_left(32)).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - LATELY.ilog2());
        let lately = &mut self.lately[at as usize];
        if (lately.0, lately.1) == (address, bytes) {
            return lately.2;
        }
        let given = self.held.last_mut().and_then(|row| row.describe(address, bytes)).or_else(|| {
            let mut row = heap.row()?;
            let given = row.describe(address, bytes);
            self.held.push(row);
            given
        });
        let Some(given) = given else {
            warn_once!("root buffers: every descriptor of the heap is in a list the card has not finished, so a buffer is read as null");
            return 0;
        };
        *lately = (address, bytes, given);
        given
    }
}

pub(super) struct RootBuffers {
    rows: Rows,
    pushed: [Pushed; 2],
    tables: Range<u64>,
    memory: Option<CardView>,
    /// Every descriptor one recording in [`WATCHED`] was given, to be read again as the list is sent.
    seen: Option<Vec<(u64, [u32; 4])>>,
}

const WATCHED: u32 = 16;

impl Default for RootBuffers {
    fn default() -> Self {
        let pushed = || Pushed {
            words: [[0; 4]; ROOT_BINDINGS as usize],
            grains: [0; ROOT_BINDINGS as usize],
            valid: 0,
            shifts: [0; 2],
            bank: [0; ROOT_WORDS],
        };
        Self { rows: Rows::default(), pushed: [pushed(), pushed()], tables: 0..0, memory: None, seen: None }
    }
}

impl RootBuffers {
    pub(super) fn reset(&mut self) {
        drop(self.finished());
        static TURN: AtomicU32 = AtomicU32::new(0);
        let watched = TURN.fetch_add(1, Ordering::Relaxed).is_multiple_of(WATCHED);
        self.seen = watched.then(|| std::mem::take(&mut self.seen).unwrap_or_default()).map(|mut seen| {
            seen.clear();
            seen
        });
    }

    /// The title may write a table until it sends the list, but a root was read as its call was recorded.
    pub(super) fn sent(&self) {
        let Some(seen) = &self.seen else { return };
        for &(at, words) in seen {
            // SAFETY: a slot of a descriptor heap that outlives the list being sent.
            let now = unsafe { std::ptr::read(at as *const [u32; 4]) };
            if now != words {
                pengvin_probe::count!("d3d12x: descriptors changed after the call that reads them", 1);
                warn_once!(format!("root buffers: the title changed the descriptor {words:08x?} to {now:08x?} after the call that reads it"));
            }
        }
    }

    /// What the card reads until it is done with the list.
    pub(super) fn finished(&mut self) -> Vec<Row> {
        self.rows.lately.clear();
        std::mem::take(&mut self.rows.held)
    }

    fn name(&mut self, heap: &'static Heap, cmd: backend::VkCommandBuffer, graphics: bool, changed: &[(u8, Buffer)]) {
        let bank = &mut self.pushed[usize::from(graphics)].bank;
        let mut span = ROOT_WORDS..0;
        for (binding, buffer) in changed {
            let words = card_heap::ROOTS.words(u32::from(*binding));
            span = span.start.min(words.start)..span.end.max(words.end);
            if words.len() == 2 {
                bank[words].copy_from_slice(&super::halves(buffer.address));
            } else {
                bank[words.start] = self.rows.find(heap, buffer.address, buffer.info.range as u32);
            }
        }
        heap.push_roots(cmd, graphics, span.start, &bank[span]);
    }

    pub(super) fn forget(&mut self, graphics: bool) {
        self.pushed[usize::from(graphics)].valid = 0;
    }

    pub(super) fn shifts(&self, graphics: bool) -> [u32; 2] {
        self.pushed[usize::from(graphics)].shifts
    }

    #[inline]
    fn words(&mut self, table: u32, root: Root) -> [u32; 4] {
        if table == 0 {
            return [0; 4];
        }
        let at = u64::from(table & !3) + 4 * u64::from(root.table_dword);
        if let RootSource::Table { bytes } = root.source {
            return [at as u32, (at >> 32) as u32, bytes, 0];
        }
        if !self.tables.contains(&at) {
            let Some(tables) = heap::view_heap_at(at) else {
                warn_once!("root buffers: a table outside every descriptor heap is read as null");
                return [0; 4];
            };
            self.tables = tables;
        }
        // SAFETY: `at` is a 32-byte slot of a live descriptor heap, which the title fills before the call that reads it.
        let words = unsafe { std::ptr::read(at as *const [u32; 4]) };
        if let Some(seen) = &mut self.seen {
            seen.push((at, words));
        }
        words
    }

    fn place(&mut self, root: Root, words: [u32; 4]) -> Option<(Buffer, u32)> {
        let [low, high, records, _] = words;
        let start = u64::from(low) | u64::from(high & 0xffff) << 32;
        let base = start & !3;
        let stride = high >> 16 & 0x3fff;
        let bytes = u64::from(records) * u64::from(stride.max(1));
        if base == 0 || bytes == 0 {
            return None;
        }
        if stride != root.stride() {
            warn_once!(format!("root buffers: a view {words:08x?} where the program reads {root:?}"));
        }
        let align = if root.constant() { CONSTANT_ALIGN } else { BUFFER_ALIGN };
        let grain = u64::from(root.grain());
        let lead = base & (align - 1);
        if !start.is_multiple_of(grain) {
            warn_once!(format!("root buffers: a view {words:08x?} does not start at a multiple of {grain} bytes"));
        }
        let most = if root.constant() { u64::from(MOST_CONSTANT_BYTES) } else { u64::from(u32::MAX) };
        let (at, len) = (base - lead, (bytes + lead).min(most));
        if self.memory.as_ref().and_then(|memory| memory.reach(at, len)).is_none() {
            self.memory = CardView::now();
        }
        let Some((buffer, offset, range)) = self.memory.as_ref().and_then(|memory| memory.reach(at, len)) else {
            warn_once!(format!("root buffers: a view {words:08x?} outside the title's memory is read as null"));
            return None;
        };
        let address = crate::um::to_gpu_va(at);
        Some((Buffer { info: VkDescriptorBufferInfo { buffer, offset, range }, address }, (lead / grain) as u32))
    }

    fn update(&mut self, table: &Roots, graphics: bool, roots: &[Root], user: &[u32]) -> SmallVec<[(u8, Buffer); 16]> {
        let mut changed = SmallVec::new();
        for &root in roots {
            let words = self.words(user.get(usize::from(root.user_data)).copied().unwrap_or(0), root);
            let binding = usize::from(root.binding);
            let held = &mut self.pushed[usize::from(graphics)];
            if held.valid >> binding & 1 != 0 && held.words[binding] == words && held.grains[binding] == root.grain() {
                continue;
            }
            held.valid |= 1 << binding;
            (held.words[binding], held.grains[binding]) = (words, root.grain());
            let nothing = || Buffer { info: table.nothing(), address: table.nothing_at() };
            let (buffer, shift) = self.place(root, words).unwrap_or_else(|| (nothing(), 0));
            let word = &mut self.pushed[usize::from(graphics)].shifts[root.shift_word() as usize - AT];
            *word = *word & !(3 << root.shift_bit()) | shift << root.shift_bit();
            changed.push((root.binding, buffer));
        }
        changed
    }
}

impl CommandList {
    /// Puts the descriptor heap back where a pass of ours bound a set or pushed constants the older way, which also drops what was pushed.
    #[inline]
    pub(super) fn keep_heap(&mut self, vk: &backend::VkBackend) {
        if vk.descriptors.regain(self.cmd, &mut self.heap_seen) {
            self.cmd_pushed_bytes = 0;
            self.cmd_pushed_pso = 0;
            self.roots.forget(false);
            self.roots.forget(true);
        }
    }

    pub(super) fn bind_sets(&mut self, vk: &backend::VkBackend, graphics: bool) {
        if vk.descriptors.heap().is_some() {
            self.keep_heap(vk);
            return;
        }
        let point = if graphics { VK_PIPELINE_BIND_POINT_GRAPHICS } else { VK_PIPELINE_BIND_POINT_COMPUTE };
        vk.descriptors.bind(self.cmd, point, vk.pipeline_layout);
        self.roots.forget(graphics);
    }

    #[inline]
    pub(super) fn push_graphics_roots(&mut self, vk: &backend::VkBackend) {
        let Some(table) = vk.descriptors.roots() else { return };
        self.keep_heap(vk);
        let Some(held) = self.graphics_resolved.held(self.graphics.resolved) else { return };
        let before = self.roots.shifts(true);
        push(vk, table, self.cmd, &mut self.roots, true, held.bound.roots(), &self.graphics_user);
        if self.roots.shifts(true) != before {
            self.cmd_pushed_pso = 0;
        }
    }

    pub(super) fn push_row_roots(&mut self, vk: &backend::VkBackend, resolved: u16, words: &mut [u32; 64]) {
        let Some(table) = vk.descriptors.roots() else { return };
        self.keep_heap(vk);
        let Some(held) = self.graphics_resolved.held(resolved) else { return };
        push(vk, table, self.cmd, &mut self.roots, true, held.bound.roots(), &words[..32]);
        words[AT..END].copy_from_slice(&self.roots.shifts(true));
    }

    pub(super) fn push_compute_roots(&mut self, vk: &backend::VkBackend, roots: Option<&[Root]>) {
        let Some(table) = vk.descriptors.roots() else { return };
        let bound = || self.compute_resolved.held(self.compute.resolved).map(|held| &**held.bound.roots());
        let Some(roots) = roots.or_else(bound).filter(|roots| !roots.is_empty()) else { return };
        push(vk, table, self.cmd, &mut self.roots, false, roots, &self.compute_user);
        let shifts = self.roots.shifts(false);
        let valid = self.cmd_pushed_bytes as usize / 4;
        if valid < END {
            let mut words = [0; END];
            words[AT..].copy_from_slice(&shifts);
            self.push_at(vk, valid, &words[valid..]);
            self.cmd_pushed_bytes = 4 * END as u32;
        } else if self.cmd_pushed[AT..END] != shifts {
            self.push_at(vk, AT, &shifts);
        }
    }
}

fn push(
    vk: &backend::VkBackend,
    table: &Roots,
    cmd: backend::VkCommandBuffer,
    held: &mut RootBuffers,
    graphics: bool,
    roots: &[Root],
    user: &[u32],
) {
    if roots.is_empty() {
        return;
    }
    let changed = held.update(table, graphics, roots, user);
    if changed.is_empty() {
        return;
    }
    if let Some(heap) = table.heap() {
        held.name(heap, cmd, graphics, &changed);
        return;
    }
    let writes: SmallVec<[_; 16]> = changed.iter().map(|(binding, buffer)| Roots::write(*binding, &buffer.info)).collect();
    let point = if graphics { VK_PIPELINE_BIND_POINT_GRAPHICS } else { VK_PIPELINE_BIND_POINT_COMPUTE };
    table.push(cmd, point, vk.pipeline_layout, &writes);
}
