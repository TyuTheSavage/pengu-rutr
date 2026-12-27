//! Per-call GPU markers (`dev.marks`): marks title draws, direct and indirect dispatches,
//! rectangular attachment clears, UAV color clears, resolves, memory/image copies and fills in
//! `list.rs`, and internal command-list kernels in `list/commands.rs`. Auxiliary copies and clears
//! in `barriers.rs`, `sync.rs`, `textures.rs`, `readback.rs`, `bindless_split.rs`, `list/a8_copy.rs`,
//! full unpredicated attachment-load clears, and the packed-image copies around `sync_packed4` are
//! unmarked.
//!
//! Each marked call writes its non-zero 32-bit marker tag into shared host-coherent memory at
//! `TOP_OF_PIPE` and again at `ALL_COMMANDS`. A background thread samples the ring every 10 ms
//! and logs the oldest in-flight candidate (by recording id) that stands past the threshold,
//! together with its program ids, active render phase, and (for compute dispatches) the 35
//! compute root push words (32 root words plus the 3 `DISPATCH_THREADS` words). When every call the card
//! started has ended and nothing moves for 2 s, it names the calls that never started, so a card that
//! stands in unmarked work between two calls can still be placed.
//!
//! Limits: ring coverage wraps after 65,536 newer calls; overlapping simultaneous or back-to-back
//! replays of a reusable command list share slot ids; serialized replays of previously completed
//! lists are discovered on the 100 ms prefix sweep (so persistent hangs are discovered within
//! 100 ms, while short replays finishing between sweeps may not be sampled); an id recorded
//! but never executed pins the scan cursor until the 65,536-call window passes it; and packed
//! mesh draws sample the active render phase when `flush_mesh_rows` emits the batch, so if a
//! phase ends before the flush the logged label may reflect a later phase or be absent.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use crate::d3d12x::backend::{
    self, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
    VK_STRUCTURE_TYPE_MEMORY_MARKER_INFO_AMD, VkBackend, VkCommandBuffer, VkDeviceAddressRange,
    VkMemoryMarkerInfo,
};
use crate::vk::context::VkBufferAlloc;
use crate::vk::sent::{self, Sent};

pub(crate) const COMPUTE_ROOT_WORDS: usize = pengvin_shader::spirv::DISPATCH_THREADS as usize + 3;

const SLOTS: usize = 1 << 16;
const WRITE_LOCK_SHARDS: usize = 256;
const NO_PHASE: u32 = u32::MAX;
const COMPUTE_ROOT_ADDR_PAIRS: usize = pengvin_shader::spirv::DISPATCH_THREADS as usize / 2;

const POLL_INTERVAL: Duration = Duration::from_millis(10);
const PREFIX_SWEEP_INTERVAL: Duration = Duration::from_millis(100);
const REPORT_THRESHOLD: Duration = Duration::from_millis(20);
const STILL_INTERVAL: Duration = Duration::from_secs(1);
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(10);
/// How often the whole ring is counted to see whether the card still starts or ends calls.
const MOVED_CHECK: Duration = Duration::from_millis(250);
/// How long the ring may stand still, with no call in flight, before the calls that never started are named.
const UNMOVED_AFTER: Duration = Duration::from_secs(2);
const UNMOVED_LOWEST: usize = 6;
const UNMOVED_AFTER_ENDED: usize = 16;
const MAX_LINES_PER_SEC: u32 = 40;
const JOIN_TIMEOUT: Duration = Duration::from_secs(1);

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Draw = 0,
    Indexed = 1,
    Mesh = 2,
    IndirectDraw = 3,
    Dispatch = 4,
    IndirectDispatch = 5,
    Internal = 6,
}

impl Kind {
    fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::Draw,
            1 => Self::Indexed,
            2 => Self::Mesh,
            3 => Self::IndirectDraw,
            4 => Self::Dispatch,
            5 => Self::IndirectDispatch,
            6 => Self::Internal,
            _ => return None,
        })
    }

    fn label(self) -> &'static str {
        match self {
            Self::Draw => "draw",
            Self::Indexed => "indexed",
            Self::Mesh => "mesh",
            Self::IndirectDraw => "indirect_draw",
            Self::Dispatch => "dispatch",
            Self::IndirectDispatch => "indirect_dispatch",
            Self::Internal => "internal",
        }
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InternalSite {
    SyncTwin = 1,
    CopyMemory = 2,
    FillMemory = 3,
    UpdateMemory = 4,
    FillCopyMemory = 5,
    CopyMemoryToImage = 6,
    CopyImageToMemory = 7,
    CopyImage = 8,
    ClearAttachments = 9,
    ClearColorImage = 10,
    ResolveImage = 11,
    SyncPacked4 = 12,
    GatherQueries = 13,
    Predicate = 14,
    TabledRecords = 15,
    BatchRecords = 16,
    RecordsHere = 17,
}

impl InternalSite {
    pub(super) fn from_code(code: u32) -> Option<Self> {
        Some(match code {
            1 => Self::SyncTwin,
            2 => Self::CopyMemory,
            3 => Self::FillMemory,
            4 => Self::UpdateMemory,
            5 => Self::FillCopyMemory,
            6 => Self::CopyMemoryToImage,
            7 => Self::CopyImageToMemory,
            8 => Self::CopyImage,
            9 => Self::ClearAttachments,
            10 => Self::ClearColorImage,
            11 => Self::ResolveImage,
            12 => Self::SyncPacked4,
            13 => Self::GatherQueries,
            14 => Self::Predicate,
            15 => Self::TabledRecords,
            16 => Self::BatchRecords,
            17 => Self::RecordsHere,
            _ => return None,
        })
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::SyncTwin => "list::sync_twin",
            Self::CopyMemory => "list::copy_memory",
            Self::FillMemory => "list::fill_memory",
            Self::UpdateMemory => "list::update_memory",
            Self::FillCopyMemory => "list::fill_copy_memory",
            Self::CopyMemoryToImage => "list::copy_memory_to_image",
            Self::CopyImageToMemory => "list::copy_image_to_memory",
            Self::CopyImage => "list::copy_image",
            Self::ClearAttachments => "list::clear_attachments",
            Self::ClearColorImage => "list::clear_color_image",
            Self::ResolveImage => "list::resolve_image",
            Self::SyncPacked4 => "commands::sync_packed4",
            Self::GatherQueries => "commands::gather_queries",
            Self::Predicate => "commands::set_predicate",
            Self::TabledRecords => "commands::run_tabled",
            Self::BatchRecords => "commands::run_each",
            Self::RecordsHere => "commands::run_records_here",
        }
    }
}

/// Maps a positive host call id onto `1..=u32::MAX` so 0 stays reserved for unwritten/cleared markers.
#[inline]
fn marker_tag(id: u64) -> u32 {
    debug_assert!(id >= 1);
    (((id - 1) % u64::from(u32::MAX)) as u32) + 1
}

#[inline]
fn step_tag(tag: u32) -> u32 {
    if tag == u32::MAX { 1 } else { tag + 1 }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WrappedSlot {
    oldest: Option<u64>,
    slot: usize,
    tag: u32,
}

struct Call {
    /// Odd/even seqlock counter: odd while a writer updates fields, even when published.
    seq: AtomicU64,
    id: AtomicU64,
    programs: [AtomicU64; 2],
    extra: AtomicU64,
    groups: [AtomicU32; 3],
    phase_id: AtomicU32,
    root_args: [AtomicU32; COMPUTE_ROOT_WORDS],
    kind: AtomicU8,
    has_root_args: AtomicBool,
}

impl Call {
    fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            id: AtomicU64::new(0),
            programs: [AtomicU64::new(0), AtomicU64::new(0)],
            extra: AtomicU64::new(0),
            groups: [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)],
            phase_id: AtomicU32::new(NO_PHASE),
            root_args: std::array::from_fn(|_| AtomicU32::new(0)),
            kind: AtomicU8::new(0),
            has_root_args: AtomicBool::new(false),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CallSnapshot {
    id: u64,
    kind: Option<Kind>,
    programs: [u32; 4],
    groups: [u32; 3],
    extra: u64,
    phase_id: Option<u32>,
    root_args: Option<[u32; COMPUTE_ROOT_WORDS]>,
}

impl CallSnapshot {
    fn title_programs(&self) -> [u32; 4] {
        if self.kind == Some(Kind::Internal) { [0; 4] } else { self.programs }
    }

    fn format_text(&self, phase_name: fn(u32) -> Option<&'static str>) -> String {
        let kind = self.kind.map_or("?", Kind::label);
        let [gx, gy, gz] = self.groups;
        let mut out = format!("id={} kind={kind} groups={gx}x{gy}x{gz}", self.id);
        if self.kind == Some(Kind::Internal) {
            let site =
                InternalSite::from_code(self.programs[0]).map_or("unknown", InternalSite::name);
            let _ = write!(out, " site={site}");
        } else {
            let _ = write!(out, " args_at={:#x} programs=", self.extra);
            let mut first = true;
            for p in self.programs {
                if p != 0 {
                    if !first {
                        out.push('/');
                    }
                    let _ = write!(out, "{p:08x}");
                    first = false;
                }
            }
        }
        match self.phase_id {
            Some(id) => match phase_name(id) {
                Some(name) => {
                    let _ = write!(out, " phase=\"phase {id}: {name}\"");
                }
                None => {
                    let _ = write!(out, " phase=\"phase {id}\"");
                }
            },
            None => out.push_str(" phase=\"none\""),
        }
        if let Some(words) = &self.root_args {
            let mut any_pair = false;
            for pair in 0..COMPUTE_ROOT_ADDR_PAIRS {
                let lo = words[2 * pair];
                let hi = words[2 * pair + 1];
                if hi != 0 && hi < 0x0001_0000 {
                    let addr = u64::from(lo) | (u64::from(hi) << 32);
                    if !any_pair {
                        out.push_str(" addr_pairs=[");
                        any_pair = true;
                    } else {
                        out.push_str(", ");
                    }
                    let _ = write!(out, "w{}..{}={addr:#x}", 2 * pair, 2 * pair + 1);
                }
            }
            if any_pair {
                out.push(']');
            }
            out.push_str(" root_words=[");
            for (i, w) in words.iter().enumerate() {
                if i != 0 {
                    out.push(' ');
                }
                let _ = write!(out, "{w:08x}");
            }
            out.push(']');
        }
        out
    }
}

struct Standing {
    queue: usize,
    turn: u64,
    first: u64,
    before: Option<u64>,
    calls: u32,
}

struct MarkTable {
    calls: Box<[Call]>,
    lists: Box<[(AtomicU64, AtomicU64)]>,
    write_locks: Box<[Mutex<()>]>,
    slots: usize,
    next: AtomicU64,
}

impl MarkTable {
    fn new(slots: usize) -> Self {
        Self::with_start_id(slots, 1)
    }

    fn with_start_id(slots: usize, start_id: u64) -> Self {
        let calls = (0..slots)
            .map(|_| Call::new())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let shards = slots.clamp(1, WRITE_LOCK_SHARDS);
        let write_locks = (0..shards)
            .map(|_| Mutex::new(()))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            calls,
            lists: (0..slots).map(|_| (AtomicU64::new(0), AtomicU64::new(0))).collect(),
            write_locks,
            slots,
            next: AtomicU64::new(start_id.max(1)),
        }
    }

    fn record(
        &self,
        programs: [u32; 4],
        kind: Kind,
        groups: [u32; 3],
        extra: u64,
        phase_id: Option<u32>,
        root_args: Option<&[u32; COMPUTE_ROOT_WORDS]>,
    ) -> u64 {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let slot = (id as usize) % self.slots;
        let _guard = self.write_locks[slot % self.write_locks.len()]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let call = &self.calls[slot];
        let seq = call.seq.load(Ordering::Relaxed);
        // mark the slot odd before writing fields so concurrent readers reject torn snapshots.
        call.seq.store(seq.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        call.id.store(id, Ordering::Relaxed);
        call.programs[0].store(
            u64::from(programs[0]) | (u64::from(programs[1]) << 32),
            Ordering::Relaxed,
        );
        call.programs[1].store(
            u64::from(programs[2]) | (u64::from(programs[3]) << 32),
            Ordering::Relaxed,
        );
        call.groups[0].store(groups[0], Ordering::Relaxed);
        call.groups[1].store(groups[1], Ordering::Relaxed);
        call.groups[2].store(groups[2], Ordering::Relaxed);
        call.extra.store(extra, Ordering::Relaxed);
        call.kind.store(kind as u8, Ordering::Relaxed);
        call.phase_id
            .store(phase_id.unwrap_or(NO_PHASE), Ordering::Relaxed);
        if let Some(words) = root_args {
            for (slot, &word) in call.root_args.iter().zip(words.iter()) {
                slot.store(word, Ordering::Relaxed);
            }
            call.has_root_args.store(true, Ordering::Relaxed);
        } else {
            call.has_root_args.store(false, Ordering::Relaxed);
        }
        call.seq.store(seq.wrapping_add(2), Ordering::Release);
        id
    }

    fn snapshot(&self, id: u64) -> Option<CallSnapshot> {
        if id == 0 {
            return None;
        }
        let call = &self.calls[(id as usize) % self.slots];
        let seq1 = call.seq.load(Ordering::Acquire);
        if seq1 & 1 != 0 {
            return None;
        }
        if call.id.load(Ordering::Relaxed) != id {
            return None;
        }
        let a = call.programs[0].load(Ordering::Relaxed);
        let b = call.programs[1].load(Ordering::Relaxed);
        let programs = [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32];
        let groups = [
            call.groups[0].load(Ordering::Relaxed),
            call.groups[1].load(Ordering::Relaxed),
            call.groups[2].load(Ordering::Relaxed),
        ];
        let extra = call.extra.load(Ordering::Relaxed);
        let kind = Kind::from_u8(call.kind.load(Ordering::Relaxed));
        let raw_phase_id = call.phase_id.load(Ordering::Relaxed);
        let has_root_args = call.has_root_args.load(Ordering::Relaxed);
        let root_args = has_root_args
            .then(|| std::array::from_fn(|i| call.root_args[i].load(Ordering::Relaxed)));
        fence(Ordering::Acquire);
        if call.seq.load(Ordering::Acquire) != seq1 {
            return None;
        }
        let phase_id = (raw_phase_id != NO_PHASE).then_some(raw_phase_id);
        Some(CallSnapshot {
            id,
            kind,
            programs,
            groups,
            extra,
            phase_id,
            root_args,
        })
    }

    fn describe(&self, id: u64, phase_name: fn(u32) -> Option<&'static str>) -> String {
        match self.snapshot(id) {
            Some(snap) => snap.format_text(phase_name),
            None => format!("id={id} (overwritten)"),
        }
    }

    fn next_id(&self) -> u64 {
        self.next.load(Ordering::Relaxed)
    }

    fn scan_range(&self, next: u64) -> std::ops::Range<u64> {
        next.saturating_sub(self.slots as u64).max(1)..next
    }

    fn wrapped_in_flight(
        &self,
        id: u64,
        slot: usize,
        started: u32,
        read_marker: &impl Fn(usize) -> u32,
    ) -> Option<WrappedSlot> {
        if id <= self.slots as u64 || started == 0 {
            return None;
        }
        if started == marker_tag(id.saturating_add(self.slots as u64)) {
            return None;
        }
        if read_marker(self.slots + slot) == started {
            return None;
        }
        // re-check begin so a concurrent slot reuse landing between the two reads is discarded.
        if read_marker(slot) != started {
            return None;
        }
        let prev = id - self.slots as u64;
        let oldest = (marker_tag(prev) == started).then_some(prev);
        Some(WrappedSlot {
            oldest,
            slot,
            tag: started,
        })
    }

    fn confirm_wrapped_slot(
        &self,
        next: u64,
        pending: WrappedSlot,
        read_marker: &impl Fn(usize) -> u32,
    ) -> bool {
        let range = self.scan_range(next);
        if range.is_empty() {
            return false;
        }
        let offset =
            (pending.slot + self.slots - ((range.start as usize) % self.slots)) % self.slots;
        let id = range.start + offset as u64;
        if id >= range.end {
            return false;
        }
        let started = read_marker(pending.slot);
        self.wrapped_in_flight(id, pending.slot, started, read_marker) == Some(pending)
    }

    fn find_oldest_in_flight(
        &self,
        cursor: &mut u64,
        sweep_prefix: bool,
        check_wrap: bool,
        read_marker: &impl Fn(usize) -> u32,
    ) -> (u64, u64, Option<WrappedSlot>) {
        let next = self.next_id();
        let range = self.scan_range(next);
        let scan_start = range.start;
        let fast_start = (*cursor).max(scan_start).min(next);
        let mut new_cursor = fast_start;
        let mut contiguous_ended = true;
        let mut oldest = 0u64;
        let mut wrapped: Option<WrappedSlot> = None;

        if fast_start < next {
            let mut slot = (fast_start as usize) % self.slots;
            let mut tag = marker_tag(fast_start);
            for id in fast_start..next {
                let started = read_marker(slot);
                if started == tag {
                    if read_marker(self.slots + slot) == tag {
                        if contiguous_ended {
                            new_cursor = id + 1;
                        }
                    } else {
                        contiguous_ended = false;
                        if oldest == 0 {
                            oldest = id;
                            if !check_wrap || scan_start <= 1 || wrapped.is_some() {
                                break;
                            }
                        }
                    }
                } else {
                    contiguous_ended = false;
                    if check_wrap
                        && let Some(prev) = self.wrapped_in_flight(id, slot, started, read_marker)
                    {
                        wrapped =
                            Some(wrapped.map_or(prev, |cur| match (cur.oldest, prev.oldest) {
                                (Some(a), Some(b)) if b < a => prev,
                                (None, Some(_)) => prev,
                                _ => cur,
                            }));
                        if oldest != 0 {
                            break;
                        }
                    }
                }
                slot += 1;
                if slot == self.slots {
                    slot = 0;
                }
                tag = step_tag(tag);
            }
        }

        // periodically sweep already-ended prefix slots (even while the tail is busy) so a
        // serialized replay of an older command list on another queue is caught without paying
        // a full-ring idle scan every poll tick.
        if sweep_prefix && fast_start > scan_start {
            let mut prefix_oldest = 0u64;
            let mut slot = (scan_start as usize) % self.slots;
            let mut tag = marker_tag(scan_start);
            for id in scan_start..fast_start {
                let started = read_marker(slot);
                if started == tag {
                    if prefix_oldest == 0 && read_marker(self.slots + slot) != tag {
                        prefix_oldest = id;
                        new_cursor = id;
                        if !check_wrap || scan_start <= 1 || wrapped.is_some() {
                            break;
                        }
                    }
                } else if check_wrap
                    && let Some(prev) = self.wrapped_in_flight(id, slot, started, read_marker)
                {
                    wrapped = Some(wrapped.map_or(prev, |cur| match (cur.oldest, prev.oldest) {
                        (Some(a), Some(b)) if b < a => prev,
                        (None, Some(_)) => prev,
                        _ => cur,
                    }));
                    if prefix_oldest != 0 {
                        break;
                    }
                }
                slot += 1;
                if slot == self.slots {
                    slot = 0;
                }
                tag = step_tag(tag);
            }
            if prefix_oldest != 0 {
                oldest = prefix_oldest;
            }
        }

        *cursor = new_cursor;
        (next, oldest, wrapped)
    }

    /// The lowest `lowest` ids in the window that never started, and up to `after` that never started right after an
    /// id that ended.
    fn unstarted(&self, next: u64, read_marker: &impl Fn(usize) -> u32, lowest: usize, after: usize) -> (Vec<u64>, Vec<u64>) {
        let state = |id: u64| {
            let slot = (id as usize) % self.slots;
            let tag = marker_tag(id);
            (read_marker(slot) == tag, read_marker(self.slots + slot) == tag)
        };
        let range = self.scan_range(next);
        let (mut low, mut after_ended) = (Vec::new(), Vec::new());
        let mut ended_before = false;
        for id in range {
            let (started, ended) = state(id);
            if !started {
                if low.len() < lowest {
                    low.push(id);
                }
                if ended_before && after_ended.len() < after {
                    after_ended.push(id);
                }
            }
            ended_before = ended;
        }
        (low, after_ended)
    }

    fn drawing(&self, next: u64, read_marker: &impl Fn(usize) -> u32) -> Option<(CallSnapshot, bool)> {
        let mut last = None;
        for id in self.scan_range(next).rev() {
            let (slot, tag) = ((id as usize) % self.slots, marker_tag(id));
            if read_marker(slot) != tag {
                continue;
            }
            let ended = read_marker(self.slots + slot) == tag;
            if ended && last.is_some() {
                continue;
            }
            let drawn = |call: &CallSnapshot| matches!(call.kind, Some(Kind::Draw | Kind::Indexed | Kind::Mesh | Kind::IndirectDraw));
            if let Some(call) = self.snapshot(id).filter(drawn) {
                last = Some((call, ended));
            }
        }
        last
    }

    fn recorded_in(&self, id: u64, cmd: VkCommandBuffer, sent_before: u64) {
        let (list, turn) = &self.lists[(id as usize) % self.slots];
        list.store(cmd as u64, Ordering::Relaxed);
        turn.store(sent_before, Ordering::Release);
    }

    fn list_of(&self, id: u64) -> (VkCommandBuffer, u64) {
        let (list, turn) = &self.lists[(id as usize) % self.slots];
        let sent_before = turn.load(Ordering::Acquire);
        (list.load(Ordering::Relaxed) as VkCommandBuffer, sent_before)
    }

    fn standing(
        &self,
        next: u64,
        read_marker: &impl Fn(usize) -> u32,
        sent: impl Fn(VkCommandBuffer) -> Option<Sent>,
    ) -> Vec<Standing> {
        let ended = |id: u64| {
            let (slot, tag) = ((id as usize) % self.slots, marker_tag(id));
            (read_marker(slot) == tag).then(|| read_marker(self.slots + slot) == tag)
        };
        let mut queues: Vec<Standing> = Vec::new();
        for id in self.scan_range(next).filter(|&id| ended(id) == Some(false)) {
            let (list, sent_before) = self.list_of(id);
            let at = sent(list).filter(|at| at.turn > sent_before);
            let (queue, turn) = at.map_or((0, u64::MAX), |at| (at.queue, at.turn));
            match queues.iter_mut().find(|of| of.queue == queue) {
                Some(of) => {
                    of.calls += 1;
                    if turn < of.turn {
                        (of.first, of.turn) = (id, turn);
                    }
                }
                None => queues.push(Standing { queue, turn, first: id, before: None, calls: 1 }),
            }
        }
        for of in &mut queues {
            let list = self.list_of(of.first);
            let earlier = self.scan_range(next).start..of.first;
            of.before = earlier.rev().find(|&id| self.list_of(id) == list && ended(id) == Some(true));
        }
        queues.sort_unstable_by_key(|of| of.turn);
        queues
    }

    fn count_ring(&self, next: u64, read_marker: &impl Fn(usize) -> u32) -> (u32, u32) {
        let range = self.scan_range(next);
        if range.is_empty() {
            return (0, 0);
        }
        let (mut started, mut ended) = (0u32, 0u32);
        let mut slot = (range.start as usize) % self.slots;
        let mut tag = marker_tag(range.start);
        for _ in range {
            started += u32::from(read_marker(slot) == tag);
            ended += u32::from(read_marker(self.slots + slot) == tag);
            slot += 1;
            if slot == self.slots {
                slot = 0;
            }
            tag = step_tag(tag);
        }
        (started, ended)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Report {
    Heartbeat {
        next: u64,
        started: u32,
        ended: u32,
        window: u32,
    },
    CoverageWrapped {
        oldest: Option<u64>,
        slot: usize,
        tag: u32,
        next: u64,
        slots: usize,
    },
    Stood {
        stood_ms: u128,
        completed: bool,
        snapshot: Option<CallSnapshot>,
        text: String,
    },
    StillStuck {
        stood_secs: u32,
        snapshot: Option<CallSnapshot>,
        text: String,
        next_recorded: Vec<String>,
    },
    /// Every call the card started has ended, and nothing started or ended for [`UNMOVED_AFTER`]: the card stands
    /// in work that is not marked, before the first call of each list that never started.
    Unmoved {
        next: u64,
        started: u32,
        /// The lowest ids that never started.
        lowest: Vec<String>,
        /// Ids that never started right after an id that ended: where a list may have stopped.
        after_ended: Vec<(String, String)>,
    },
}

struct DetectorState {
    oldest: u64,
    cursor: u64,
    since: Instant,
    reported_initial: bool,
    told_secs: u32,
    lines_at: Instant,
    lines_count: u32,
    counted_at: Instant,
    prefix_swept_at: Instant,
    wrap_warned: bool,
    pending_wrap: Option<WrappedSlot>,
    /// The ring's last (next, started, ended), when it last changed and when it was last counted.
    moved: (u64, u32, u32),
    moved_at: Instant,
    moved_checked_at: Option<Instant>,
    told_unmoved: bool,
    phase_name: fn(u32) -> Option<&'static str>,
}

impl DetectorState {
    fn new(now: Instant, phase_name: fn(u32) -> Option<&'static str>) -> Self {
        Self {
            oldest: 0,
            cursor: 1,
            since: now,
            reported_initial: false,
            told_secs: 0,
            lines_at: now,
            lines_count: 0,
            counted_at: now,
            prefix_swept_at: now,
            wrap_warned: false,
            pending_wrap: None,
            moved: (0, 0, 0),
            moved_at: now,
            moved_checked_at: None,
            told_unmoved: false,
            phase_name,
        }
    }

    fn check_moved(&mut self, table: &MarkTable, next: u64, now: Instant, read_marker: &impl Fn(usize) -> u32, on_report: &mut impl FnMut(Report)) {
        if self.moved_checked_at.is_some_and(|at| now.saturating_duration_since(at) < MOVED_CHECK) {
            return;
        }
        self.moved_checked_at = Some(now);
        let (started, ended) = table.count_ring(next, read_marker);
        if self.moved != (next, started, ended) {
            self.moved = (next, started, ended);
            self.moved_at = now;
            self.told_unmoved = false;
            return;
        }
        if self.told_unmoved || started != ended || now.saturating_duration_since(self.moved_at) < UNMOVED_AFTER {
            return;
        }
        let (lowest, after_ended) = table.unstarted(next, read_marker, UNMOVED_LOWEST, UNMOVED_AFTER_ENDED);
        if lowest.is_empty() {
            return;
        }
        self.told_unmoved = true;
        on_report(Report::Unmoved {
            next,
            started,
            lowest: lowest.into_iter().map(|id| table.describe(id, self.phase_name)).collect(),
            after_ended: after_ended
                .into_iter()
                .map(|id| (table.describe(id - 1, self.phase_name), table.describe(id, self.phase_name)))
                .collect(),
        });
    }

    fn emit_stood(
        &mut self,
        table: &MarkTable,
        now: Instant,
        stood: Duration,
        completed: bool,
        on_report: &mut impl FnMut(Report),
    ) {
        if now.saturating_duration_since(self.lines_at) >= Duration::from_secs(1) {
            self.lines_at = now;
            self.lines_count = 0;
        }
        self.lines_count += 1;
        if self.lines_count <= MAX_LINES_PER_SEC {
            let snapshot = table.snapshot(self.oldest);
            let text = snapshot.as_ref().map_or_else(
                || format!("id={} (overwritten)", self.oldest),
                |snap| snap.format_text(self.phase_name),
            );
            on_report(Report::Stood {
                stood_ms: stood.as_millis(),
                completed,
                snapshot,
                text,
            });
        }
    }

    fn poll(
        &mut self,
        table: &MarkTable,
        now: Instant,
        read_marker: &impl Fn(usize) -> u32,
        on_report: &mut impl FnMut(Report),
    ) {
        let sweep_prefix =
            now.saturating_duration_since(self.prefix_swept_at) >= PREFIX_SWEEP_INTERVAL;
        if sweep_prefix {
            self.prefix_swept_at = now;
        }
        let check_wrap = !self.wrap_warned;
        let (next, found, wrapped_in_flight) =
            table.find_oldest_in_flight(&mut self.cursor, sweep_prefix, check_wrap, read_marker);
        if !self.wrap_warned {
            let tracked_wrap =
                if self.oldest != 0 && next.saturating_sub(self.oldest) > table.slots as u64 {
                    Some(WrappedSlot {
                        oldest: Some(self.oldest),
                        slot: (self.oldest as usize) % table.slots,
                        tag: marker_tag(self.oldest),
                    })
                } else {
                    None
                };
            // confirm per-slot wrap observations on two consecutive polls so a single reordered
            // begin-marker sample never latches `wrap_warned` for the rest of the session.
            // recheck any pending slot directly before adopting a different candidate so a
            // transient tail observation cannot starve a persistent prefix wrap.
            let observed_wrap = self
                .pending_wrap
                .filter(|&pending| {
                    wrapped_in_flight == Some(pending)
                        || table.confirm_wrapped_slot(next, pending, read_marker)
                })
                .or(wrapped_in_flight);
            let confirmed_wrap = if let Some(w) = tracked_wrap {
                self.pending_wrap = None;
                Some(w)
            } else if let Some(w) = observed_wrap {
                if self.pending_wrap == Some(w) {
                    self.pending_wrap = None;
                    Some(w)
                } else {
                    self.pending_wrap = Some(w);
                    None
                }
            } else {
                self.pending_wrap = None;
                None
            };
            if let Some(w) = confirmed_wrap {
                self.wrap_warned = true;
                on_report(Report::CoverageWrapped {
                    oldest: w.oldest,
                    slot: w.slot,
                    tag: w.tag,
                    next,
                    slots: table.slots,
                });
            }
        }
        self.check_moved(table, next, now, read_marker, on_report);
        if now.saturating_duration_since(self.counted_at) >= HEARTBEAT_INTERVAL {
            self.counted_at = now;
            let (started, ended) = table.count_ring(next, read_marker);
            on_report(Report::Heartbeat {
                next,
                started,
                ended,
                window: table.slots as u32,
            });
        }
        if found != self.oldest {
            let stood = now.saturating_duration_since(self.since);
            // only emit a completion report when the previous id actually holds its matching end
            // tag in-window; preemption by an older replay or aging out is not completion.
            let prev_completed =
                self.oldest != 0 && next.saturating_sub(self.oldest) <= table.slots as u64 && {
                    let prev_slot = (self.oldest as usize) % table.slots;
                    let prev_tag = marker_tag(self.oldest);
                    read_marker(prev_slot) == prev_tag
                        && read_marker(table.slots + prev_slot) == prev_tag
                };
            if prev_completed && stood >= REPORT_THRESHOLD {
                self.emit_stood(table, now, stood, true, on_report);
            }
            self.oldest = found;
            self.since = now;
            self.reported_initial = false;
            self.told_secs = 0;
        } else if self.oldest != 0 {
            let stood = now.saturating_duration_since(self.since);
            let ticks = (stood.as_millis() / STILL_INTERVAL.as_millis()) as u32;
            if ticks >= 1 && ticks > self.told_secs {
                self.told_secs = ticks;
                self.reported_initial = true;
                let snapshot = table.snapshot(self.oldest);
                let text = snapshot.as_ref().map_or_else(
                    || format!("id={} (overwritten)", self.oldest),
                    |snap| snap.format_text(self.phase_name),
                );
                let next_recorded = (self.oldest.saturating_add(1)
                    ..next.min(self.oldest.saturating_add(4)))
                    .map(|id| table.describe(id, self.phase_name))
                    .collect();
                on_report(Report::StillStuck {
                    stood_secs: stood.as_secs() as u32,
                    snapshot,
                    text,
                    next_recorded,
                });
            } else if !self.reported_initial && stood >= REPORT_THRESHOLD {
                self.reported_initial = true;
                self.emit_stood(table, now, stood, false, on_report);
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stuck {
    pub seconds: u32,
    pub kind: &'static str,
    pub site: Option<&'static str>,
    pub programs: [u32; 4],
    pub groups: [u32; 3],
    pub args_at: Option<u64>,
    pub phase: Option<&'static str>,
    pub phase_id: Option<u32>,
    pub started: u32,
    pub ended: u32,
    pub standing: u32,
    pub before: [u32; 4],
    pub draw: Option<Drawn>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Drawn {
    pub kind: &'static str,
    pub programs: [u32; 4],
    pub groups: [u32; 3],
    pub phase: Option<&'static str>,
    pub phase_id: Option<u32>,
    pub ended: bool,
}

static ON_STUCK: OnceLock<fn(&Stuck)> = OnceLock::new();

pub fn on_stuck(tell: fn(&Stuck)) {
    let _ = ON_STUCK.set(tell);
}

fn tell_stuck(seconds: u32, oldest: Option<&CallSnapshot>, table: &MarkTable, read_marker: &impl Fn(usize) -> u32) {
    let next = table.next_id();
    let standing = table.standing(next, read_marker, sent::last);
    if matches!(seconds, 0 | 1 | 3 | 10 | 30) {
        sent::report(if seconds == 0 { "device loss" } else { "stalled calls" });
        for of in &standing {
            let first = table.describe(of.first, crate::frame::phase_name);
            let before = of.before.map_or_else(
                || "no marked call".to_owned(),
                |id| table.describe(id, crate::frame::phase_name),
            );
            tracing::warn!(
                "gpu marks: {} calls stand on queue {:#x}, the first it was sent is {first} ; the last that ended before it in the same list: {before}",
                of.calls,
                of.queue,
            );
        }
    }
    let first = standing.first();
    let snapshot = first.and_then(|of| table.snapshot(of.first));
    let (Some(call), Some(tell)) = (snapshot.as_ref().or(oldest), ON_STUCK.get()) else { return };
    let internal = call.kind == Some(Kind::Internal);
    let (started, ended) = table.count_ring(next, read_marker);
    let draw = table.drawing(next, read_marker).map(|(draw, ended)| Drawn {
        kind: draw.kind.map_or("unknown", Kind::label),
        programs: draw.programs,
        groups: draw.groups,
        phase: draw.phase_id.and_then(crate::frame::phase_name),
        phase_id: draw.phase_id,
        ended,
    });
    tell(&Stuck {
        seconds,
        kind: call.kind.map_or("unknown", Kind::label),
        site: internal.then(|| InternalSite::from_code(call.programs[0]).map(InternalSite::name)).flatten(),
        programs: call.title_programs(),
        groups: call.groups,
        args_at: Some(call.extra).filter(|&at| !internal && at != 0),
        phase: call.phase_id.and_then(crate::frame::phase_name),
        phase_id: call.phase_id,
        started,
        ended,
        standing: first.map_or(0, |of| of.calls),
        before: first
            .and_then(|of| table.snapshot(of.before?))
            .map_or([0; 4], |before| before.title_programs()),
        draw,
    });
}

pub(super) fn lost() {
    if FINISHED.load(Ordering::Acquire) {
        return;
    }
    let Some(Some(live)) = LIVE.get() else { return };
    let ring = live.buffer.mapped as *mut u32;
    let read_marker = |slot: usize| unsafe { AtomicU32::from_ptr(ring.add(slot)).load(Ordering::Acquire) };
    tell_stuck(0, None, &live.table, &read_marker);
}

fn log_report(report: Report) {
    match report {
        Report::Heartbeat {
            next,
            started,
            ended,
            window,
        } => {
            tracing::info!(
                next,
                started,
                ended,
                window,
                "gpu marks: of the last calls recorded, those the card started and ended"
            );
        }
        Report::CoverageWrapped {
            oldest,
            slot,
            tag,
            next,
            slots,
        } => {
            tracing::warn!(
                ?oldest,
                slot,
                tag,
                next,
                slots,
                "gpu marks: ring wrapped past in-flight call; marker coverage wrapped"
            );
        }
        Report::Stood {
            stood_ms,
            completed,
            text,
            ..
        } => {
            if completed {
                tracing::warn!("gpu marks: oldest call in flight stood {stood_ms} ms: {text}");
            } else {
                tracing::warn!("gpu marks: oldest call in flight standing {stood_ms} ms: {text}");
            }
        }
        Report::Unmoved { next, started, lowest, after_ended } => {
            sent::report(&format!("idle marks for {} s, {started} started, next {next}, first unstarted: {}", UNMOVED_AFTER.as_secs(), lowest.join("; ")));
            tracing::warn!(
                next,
                started,
                "gpu marks: every call the card started has ended and nothing moved for {} s: it stands in unmarked work",
                UNMOVED_AFTER.as_secs()
            );
            for call in lowest {
                tracing::warn!("gpu marks: never started (lowest): {call}");
            }
            for (ended, call) in after_ended {
                tracing::warn!("gpu marks: never started, right after one that ended: {call} ; ended: {ended}");
            }
        }
        Report::StillStuck {
            stood_secs,
            snapshot,
            text,
            next_recorded,
        } => {
            tracing::warn!(
                "gpu marks: oldest call in flight STILL standing {stood_secs} s: {text} ; next recorded: {}",
                next_recorded.join(" | ")
            );
            crate::vk::warps::stands(stood_secs, snapshot.as_ref().map_or([0; 4], CallSnapshot::title_programs));
        }
    }
}

struct NotifyOnDrop {
    tx: mpsc::SyncSender<bool>,
    clean: bool,
}

impl NotifyOnDrop {
    fn new(tx: mpsc::SyncSender<bool>) -> Self {
        Self {
            tx,
            clean: false,
        }
    }

    fn mark_clean(&mut self) {
        self.clean = true;
    }
}

impl Drop for NotifyOnDrop {
    fn drop(&mut self) {
        let _ = self.tx.try_send(self.clean);
    }
}

struct Sampler {
    stop: Option<mpsc::Sender<()>>,
    done: mpsc::Receiver<bool>,
    join_timeout: Duration,
}

impl Sampler {
    fn start(
        poll_interval: Duration,
        tick: impl FnMut() + Send + 'static,
    ) -> std::io::Result<Self> {
        Self::start_with_join_timeout(poll_interval, JOIN_TIMEOUT, tick)
    }

    fn start_with_join_timeout(
        poll_interval: Duration,
        join_timeout: Duration,
        tick: impl FnMut() + Send + 'static,
    ) -> std::io::Result<Self> {
        let (stop_tx, stop_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::sync_channel(1);
        let _handle = pengvin_linux::thread::spawn(
            pengvin_linux::thread::Class::Background,
            "gpu-marks",
            0,
            move || {
                // declare `notify` before `tick` so `tick` drops before `done_tx` signals exit.
                let mut notify = NotifyOnDrop::new(done_tx);
                let mut tick = tick;
                while stop_rx.recv_timeout(poll_interval) == Err(mpsc::RecvTimeoutError::Timeout) {
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(&mut tick)).is_err() {
                        tracing::warn!("gpu marks: sampler panicked; stopping");
                        break;
                    }
                }
                notify.mark_clean();
            },
        )?;
        Ok(Self {
            stop: Some(stop_tx),
            done: done_rx,
            join_timeout,
        })
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        // wait bounded on `done` without calling unbounded `JoinHandle::join()` so process exit
        // never hangs if thread-registration teardown stalls after the sampler loop finishes.
        if let Err(mpsc::RecvTimeoutError::Timeout) = self.done.recv_timeout(self.join_timeout) {
            tracing::warn!(
                "gpu marks: sampler did not stop within {:?}; detaching on exit",
                self.join_timeout
            );
        }
    }
}

struct Live {
    vk: &'static VkBackend,
    table: Arc<MarkTable>,
    buffer: VkBufferAlloc,
    sampler: pengvin_probe::Mutex<Option<Sampler>>,
}

static LIVE: OnceLock<Option<Live>> = OnceLock::new();
static FINISHED: AtomicBool = AtomicBool::new(false);

pub fn finish_loading() {
    FINISHED.store(true, Ordering::Release);
    sent::stop_watching();
    shutdown();
}

#[inline]
pub(crate) fn enabled() -> bool {
    crate::settings::settings().marks && !FINISHED.load(Ordering::Acquire)
}

/// Initializes and returns the live shared host-coherent marker ring and sampler thread.
///
/// `VK_AMD_buffer_marker` writes into `HOST_VISIBLE | HOST_COHERENT` memory are polled with
/// atomic loads and without a completion fence specifically because a hung GPU queue never
/// signals one (best-effort hang diagnosis).
#[inline]
fn live() -> Option<&'static Live> {
    if !enabled() {
        return None;
    }
    let live = LIVE.get_or_init(|| {
        let vk = backend::get()?;
        let visible = crate::vk::ffi::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | crate::vk::ffi::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let cached = visible | crate::vk::ffi::VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        let bytes = (2 * SLOTS * 4) as u64;
        let alloc = match vk.ctx.create_shared_buffer(
            bytes,
            crate::vk::ffi::VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            cached,
            true,
        ) {
            Ok(alloc) => alloc,
            Err(cached_err) => match vk.ctx.create_shared_buffer(
                bytes,
                crate::vk::ffi::VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                visible,
                true,
            ) {
                Ok(alloc) => {
                    tracing::warn!(
                        %cached_err,
                        "gpu marks: HOST_CACHED unavailable; polling uncached HOST_COHERENT memory"
                    );
                    alloc
                }
                Err(why) => {
                    tracing::error!(%why, "gpu marks: no host buffer, off");
                    return None;
                }
            },
        };
        if alloc.mapped.is_null()
            || alloc.device_address == 0
            || !(alloc.mapped as *const AtomicU32).is_aligned()
        {
            tracing::error!(
                "gpu marks: host buffer has no aligned mapped address or device address, off"
            );
            return None;
        }
        // SAFETY: `alloc.mapped` points to `bytes` of freshly allocated host-visible memory.
        unsafe { std::ptr::write_bytes(alloc.mapped, 0, bytes as usize) };
        sent::watch();
        let table = Arc::new(MarkTable::new(SLOTS));
        let ring_addr = alloc.mapped as usize;
        let sampler_table = Arc::clone(&table);
        let mut detector = DetectorState::new(Instant::now(), crate::frame::phase_name);
        let sampler = match Sampler::start(POLL_INTERVAL, move || {
            let ring = ring_addr as *mut u32;
            let read_marker = |slot: usize| -> u32 {
                // SAFETY: `ring` is non-null, `AtomicU32`-aligned, lives in `LIVE` for the
                // process, and `slot < 2 * SLOTS`.
                unsafe { AtomicU32::from_ptr(ring.add(slot)).load(Ordering::Acquire) }
            };
            super::loop_cap::report();
            detector.poll(&sampler_table, Instant::now(), &read_marker, &mut |report| {
                if let Report::StillStuck { stood_secs, snapshot, .. } = &report {
                    tell_stuck(*stood_secs, snapshot.as_ref(), &sampler_table, &read_marker);
                }
                log_report(report);
            });
        }) {
            Ok(sampler) => sampler,
            Err(why) => {
                tracing::error!(%why, "gpu marks: could not start sampler thread, off");
                return None;
            }
        };
        tracing::warn!(
            slots = SLOTS,
            "gpu marks: on (dev.marks); marking title draws, direct/indirect dispatches, list copies/fills/clears/resolves, and internal list kernels (auxiliary copies/clears in barriers/sync/textures/readback/bindless_split/a8_copy are unmarked; overlapping reusable-list replays share slot ids, serialized replays are swept every 100 ms so short replays between sweeps may be missed, and an unexecuted id pins the cursor until the ring wraps)"
        );
        Some(Live {
            vk,
            table,
            buffer: alloc,
            sampler: pengvin_probe::Mutex::new(Some(sampler)),
        })
    });
    if FINISHED.load(Ordering::Acquire) {
        shutdown();
        return None;
    }
    live.as_ref()
}

pub(super) fn oldest_programs() -> [u32; 4] {
    if FINISHED.load(Ordering::Acquire) {
        return [0; 4];
    }
    let Some(Some(live)) = LIVE.get() else { return [0; 4] };
    let ring = live.buffer.mapped as *mut u32;
    let read_marker = |slot: usize| unsafe { AtomicU32::from_ptr(ring.add(slot)).load(Ordering::Acquire) };
    let (_, oldest, _) = live.table.find_oldest_in_flight(&mut 1, false, false, &read_marker);
    live.table.snapshot(oldest).map_or([0; 4], |call| call.title_programs())
}

pub(crate) struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {
        shutdown();
    }
}

pub(crate) fn start() -> Guard {
    Guard
}

fn shutdown() {
    if let Some(Some(live)) = LIVE.get() {
        let sampler = live
            .sampler
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        drop(sampler);
    }
}

fn begin_marker_writes(slots: usize, id: u64) -> [(usize, u32); 2] {
    let slot = (id as usize) % slots;
    // publish the new `begin` tag before clearing `end` so slot reuse after a ring wrap never
    // exposes `begin == old_tag, end == 0` in command order.
    [(slot, marker_tag(id)), (slots + slot, 0)]
}

fn end_marker_write(slots: usize, id: u64) -> (usize, u32) {
    let slot = (id as usize) % slots;
    (slots + slot, marker_tag(id))
}

pub(crate) fn begin(
    cmd: VkCommandBuffer,
    programs: [u32; 4],
    kind: Kind,
    groups: [u32; 3],
    extra: u64,
    root_args: Option<&[u32; COMPUTE_ROOT_WORDS]>,
) -> u64 {
    let Some(live) = live() else {
        return 0;
    };
    let phase_id = pengvin_core::gpu::phase::current();
    let id = live
        .table
        .record(programs, kind, groups, extra, phase_id, root_args);
    live.table.recorded_in(id, cmd, sent::last(cmd).map_or(0, |at| at.turn));
    // publish `begin = tag` and clear stale `end == tag` from an earlier execution of a replayed
    // command list. both overlapping concurrent executions and back-to-back single-queue replays
    // of a reusable command list can still race the `TOP_OF_PIPE` clear against the prior
    // execution's `ALL_COMMANDS` end write.
    for (slot, marker) in begin_marker_writes(live.table.slots, id) {
        write_raw(
            live.vk,
            cmd,
            &live.buffer,
            slot,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            marker,
        );
    }
    id
}

#[inline]
pub(crate) fn begin_internal(cmd: VkCommandBuffer, site: InternalSite) -> u64 {
    super::pass_time::ours(cmd, site);
    begin(
        cmd,
        [site as u32, 0, 0, 0],
        Kind::Internal,
        [0, 0, 0],
        0,
        None,
    )
}

#[inline]
pub(crate) fn end(cmd: VkCommandBuffer, id: u64) {
    if id == 0 {
        return;
    }
    if let Some(Some(live)) = LIVE.get() {
        let (slot, marker) = end_marker_write(live.table.slots, id);
        write_raw(
            live.vk,
            cmd,
            &live.buffer,
            slot,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            marker,
        );
    }
}

fn write_raw(
    vk: &VkBackend,
    cmd: VkCommandBuffer,
    ring: &VkBufferAlloc,
    slot: usize,
    stage: u64,
    marker: u32,
) {
    let info = VkMemoryMarkerInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_MARKER_INFO_AMD,
        pNext: std::ptr::null(),
        stage,
        dst: VkDeviceAddressRange {
            address: ring.device_address + 4 * slot as u64,
            size: 4,
        },
        flags: 0,
        marker,
    };
    // SAFETY: `cmd` is an open Vulkan command buffer and `ring.device_address` covers `2 * slots` dwords.
    unsafe { (vk.fns.cmd_write_marker)(cmd, &info) };
}
