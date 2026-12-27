use std::cell::Cell;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU32, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};

use super::context::{VkBufferAlloc, VkContext};
use super::ffi::*;
use super::tape;

mod slots;
pub use slots::Slots;

const TAKES: usize = 1 << 11;
const BLOCKS: usize = 1 << 12;
const STEPS: usize = 32;
const HELD: usize = 64;
const STRETCH: u32 = 32;
const SHORT_STRETCH: u32 = 4;
const PLACES: usize = 64;
const RECORDING: u64 = u64::MAX;
const GRAPHICS: u64 = 1 << 32;
const FIRST: u64 = 1 << 33;
const NOTHING_SINCE: u8 = 1 << 2;
const ALL_UNSAID: u8 = 0b111;

type WriteMarker = unsafe extern "system" fn(VkCommandBuffer, *const VkMemoryMarkerInfo);
type Mark = unsafe extern "system" fn(VkCommandBuffer, u64, u32);

const UNDECIDED: u8 = 0;
const OFF: u8 = 1;
const ON: u8 = 2;

static WANTED: AtomicBool = AtomicBool::new(false);
static ASKED: AtomicBool = AtomicBool::new(false);
static MARKING: AtomicU8 = AtomicU8::new(UNDECIDED);
static BOARD: OnceLock<Option<Board>> = OnceLock::new();

pengvin_core::switch!(CARD_PROGRESS = "dev.gpu.card_progress", Nvk, Launch,
    "The card notes how far it gets in each command list, so the report of a lost card names the work it was in.");

pub fn want() {
    WANTED.store(true, Relaxed);
}

pub fn ask() {
    ASKED.store(true, Relaxed);
}

#[inline]
fn marking() -> bool {
    match MARKING.load(Relaxed) {
        ON => true,
        OFF => false,
        _ => decide(),
    }
}

#[cold]
fn decide() -> bool {
    if VkContext::opened().is_none() {
        return false;
    }
    let on = BOARD.get_or_init(Board::new).is_some();
    MARKING.store(if on { ON } else { OFF }, Relaxed);
    on
}

enum Way {
    Timeline(WriteMarker),
    Passing(Mark),
}

impl Way {
    fn write(&self, cmd: VkCommandBuffer, address: u64, marker: u32, stage: u64) {
        match self {
            Self::Passing(mark) => unsafe { mark(cmd, address, marker) },
            Self::Timeline(write) => {
                let info = VkMemoryMarkerInfo {
                    sType: VK_STRUCTURE_TYPE_MEMORY_MARKER_INFO_AMD,
                    pNext: std::ptr::null(),
                    stage,
                    dst: VkDeviceAddressRange { address, size: 4 },
                    flags: 0,
                    marker,
                };
                unsafe { write(cmd, &info) };
            }
        }
    }
}

fn way(ctx: &VkContext, wanted: bool) -> Option<Way> {
    match ctx.driver_id {
        VK_DRIVER_ID_MESA_NVK if wanted || CARD_PROGRESS.on() => {
            Board::passing(ctx).or_else(|| wanted.then(|| Board::timeline(ctx)).flatten())
        }
        VK_DRIVER_ID_MESA_RADV | VK_DRIVER_ID_NVIDIA_PROPRIETARY if wanted => Board::timeline(ctx),
        _ => None,
    }
}

struct Block {
    owner: AtomicU64,
    steps: [[AtomicU64; 3]; STEPS],
}

struct Take {
    number: AtomicU64,
    closed: AtomicU64,
    steps: AtomicU32,
    generator: AtomicBool,
    blocks: [AtomicU32; HELD],
    marks: [AtomicU32; PLACES],
}

struct Board {
    way: Way,
    places: usize,
    stretch: u32,
    in_draws: bool,
    memory: VkBufferAlloc,
    takes: Box<[Take]>,
    blocks: Box<[Block]>,
    newest: AtomicU64,
    next_block: AtomicU32,
    generated: AtomicU64,
}

fn reached_word(number: u64, position: u32) -> u32 {
    ((number / TAKES as u64 + 1) as u32) << 16 | position.min(0xffff)
}

impl Board {
    #[cold]
    fn new() -> Option<Self> {
        let ctx = VkContext::opened()?;
        let wanted = WANTED.load(Relaxed);
        let close = wanted || ASKED.load(Relaxed);
        let way = way(ctx, close)?;
        let places = if ctx.driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY { PLACES } else { 1 };
        let bytes = 8 * TAKES * places;
        let memory = ctx
            .create_shared_buffer(
                bytes as u64,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                    | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                    | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                true,
            )
            .inspect_err(|why| tracing::warn!(%why, "device fault: no memory for the card to mark its progress in"))
            .ok()?;
        if memory.mapped.is_null() || memory.device_address == 0 {
            return None;
        }
        unsafe { memory.mapped.write_bytes(0, bytes) };
        if wanted {
            tracing::info!("the card was lost in a recent session: it marks how far it gets");
        }
        Some(Self {
            stretch: if close && matches!(way, Way::Passing(_)) { SHORT_STRETCH } else { STRETCH },
            in_draws: close,
            way,
            places,
            memory,
            takes: (0..TAKES)
                .map(|_| Take {
                    number: AtomicU64::new(0),
                    closed: AtomicU64::new(0),
                    steps: AtomicU32::new(0),
                    generator: AtomicBool::new(false),
                    blocks: [const { AtomicU32::new(0) }; HELD],
                    marks: [const { AtomicU32::new(0) }; PLACES],
                })
                .collect(),
            blocks: (0..BLOCKS)
                .map(|_| Block {
                    owner: AtomicU64::new(0),
                    steps: [const { [const { AtomicU64::new(0) }; 3] }; STEPS],
                })
                .collect(),
            newest: AtomicU64::new(0),
            next_block: AtomicU32::new(0),
            generated: AtomicU64::new(0),
        })
    }

    fn timeline(ctx: &VkContext) -> Option<Way> {
        const NAME: &std::ffi::CStr = c"vkCmdWriteMarkerToMemoryAMD";
        if !ctx.extensions.buffer_marker {
            return None;
        }
        let found = unsafe {
            load_device_fn::<WriteMarker>(ctx.inst.get_device_proc_addr, ctx.device, NAME)
        };
        tape::laid(found, NAME).map(Way::Timeline)
    }

    fn passing(ctx: &VkContext) -> Option<Way> {
        const NAME: &std::ffi::CStr = c"vkCmdMarkPENGVIN";
        let found =
            unsafe { load_device_fn::<Mark>(ctx.inst.get_device_proc_addr, ctx.device, NAME) };
        tape::laid(found, NAME).map(Way::Passing)
    }

    fn place(&self, number: u64, position: u32) -> usize {
        number as usize % TAKES * self.places + position as usize % self.places
    }

    fn mark(&self, cmd: VkCommandBuffer, number: u64, position: u32) {
        let address = self.memory.device_address + 8 * self.place(number, position) as u64;
        self.way.write(cmd, address, reached_word(number, position), VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
    }

    fn word(&self, number: u64, place: u32, at: usize) -> Option<u32> {
        let at = 2 * self.place(number, place) + at;
        let word = unsafe { AtomicU32::from_ptr(self.memory.mapped.cast::<u32>().add(at)).load(Acquire) };
        (word >> 16 == reached_word(number, 0) >> 16).then_some(word & 0xffff)
    }

    fn furthest(&self, number: u64, at: usize) -> Option<u32> {
        (0..self.places as u32).filter_map(|place| self.word(number, place, at)).max()
    }

    fn reached(&self, number: u64) -> Option<u32> {
        self.furthest(number, 0)
    }

    fn ended(&self, number: u64) -> Option<u32> {
        self.furthest(number, usize::from(matches!(self.way, Way::Passing(_))))
    }

    fn late(&self, number: u64, take: &Take, reached: u32) -> Vec<Range<u32>> {
        if self.places == 1 {
            return Vec::new();
        }
        let mut marks: Vec<u32> = take.marks.iter().filter_map(|mark| mark.load(Acquire).checked_sub(1)).collect();
        marks.sort_unstable();
        marks
            .windows(2)
            .filter(|pair| pair[1] < reached && self.word(number, pair[1], 0) != Some(pair[1]))
            .map(|pair| pair[0]..pair[1])
            .collect()
    }

    fn take(&self, number: u64) -> Option<&Take> {
        let take = &self.takes[number as usize % TAKES];
        (number != 0 && take.number.load(Acquire) == number).then_some(take)
    }
}

pub const fn own(name: [u8; 4], part: u32) -> [u32; 4] {
    [0, u32::from_be_bytes(name), part, 0]
}

const fn side(graphics: bool) -> u8 {
    if graphics { 1 << 1 } else { 1 }
}

#[derive(Default)]
pub struct Pen(Option<Box<Strokes>>);

thread_local! {
    static LENT: Cell<*const Strokes> = const { Cell::new(std::ptr::null()) };
}

struct Lent(*const Strokes);

impl Drop for Lent {
    fn drop(&mut self) {
        LENT.set(self.0);
    }
}

#[inline]
pub fn within(cmd: VkCommandBuffer, name: [u8; 4], part: impl FnOnce() -> u32) {
    if marking() {
        within_marked(cmd, name, part());
    }
}

#[cold]
fn within_marked(cmd: VkCommandBuffer, name: [u8; 4], part: u32) {
    if let Some(strokes) = unsafe { LENT.get().as_ref() } {
        strokes.rest(cmd);
        strokes.own(cmd, name, part);
    }
}

impl Pen {
    pub fn list() -> Self {
        Self::new(false)
    }

    pub(super) fn generator() -> Self {
        Self::new(true)
    }

    #[inline]
    fn new(generator: bool) -> Self {
        if marking() {
            Self::marking(generator)
        } else {
            Self(None)
        }
    }

    #[cold]
    fn marking(generator: bool) -> Self {
        let board = board();
        Self(board.map(|board| Box::new(Strokes::new(board, generator))))
    }

    #[inline]
    pub fn marks(&self) -> bool {
        self.0.is_some()
    }

    #[inline]
    pub fn unsaid(&self, graphics: bool) -> bool {
        self.0
            .as_ref()
            .is_some_and(|strokes| strokes.unsaid.get() & side(graphics) != 0)
    }

    #[inline]
    pub fn step(
        &self,
        cmd: VkCommandBuffer,
        graphics: bool,
        calls: u64,
        programs: [u32; 4],
    ) -> bool {
        self.0
            .as_ref()
            .is_some_and(|strokes| strokes.step(cmd, graphics, calls, programs))
    }

    #[inline]
    pub fn also(&self, graphics: bool, calls: u64, programs: [u32; 4]) {
        if let Some(strokes) = &self.0 {
            strokes.also(graphics, calls, programs);
        }
    }

    #[inline]
    pub fn begin(&self, cmd: VkCommandBuffer) {
        if let Some(strokes) = &self.0 {
            strokes.begin(cmd);
        }
    }

    #[inline]
    pub fn own(&self, cmd: VkCommandBuffer, name: [u8; 4], part: u32) {
        if let Some(strokes) = &self.0 {
            strokes.own(cmd, name, part);
        }
    }

    #[inline]
    pub fn rest(&self, cmd: VkCommandBuffer) {
        if let Some(strokes) = &self.0 {
            strokes.rest(cmd);
        }
    }

    #[inline]
    pub fn lend<R>(&self, record: impl FnOnce() -> R) -> R {
        let _lent = self
            .0
            .as_deref()
            .map(|strokes| Lent(LENT.replace(std::ptr::from_ref(strokes))));
        record()
    }

    #[inline]
    pub fn close(&mut self, closed: u64) {
        if let Some(strokes) = self.0.take() {
            strokes.close(closed);
        }
    }
}

struct Strokes {
    board: &'static Board,
    generator: bool,
    number: Cell<u64>,
    block: Cell<u32>,
    steps: Cell<u32>,
    marked: Cell<u32>,
    unsaid: Cell<u8>,
}

impl Strokes {
    fn new(board: &'static Board, generator: bool) -> Self {
        Self {
            board,
            generator,
            number: Cell::new(0),
            block: Cell::new(0),
            steps: Cell::new(0),
            marked: Cell::new(0),
            unsaid: Cell::new(ALL_UNSAID),
        }
    }

    #[cold]
    fn step(&self, cmd: VkCommandBuffer, graphics: bool, calls: u64, programs: [u32; 4]) -> bool {
        if cmd == 0 {
            return false;
        }
        let marked = self.reach(cmd, graphics);
        self.also(graphics, calls, programs);
        marked
    }

    #[cold]
    fn also(&self, graphics: bool, calls: u64, programs: [u32; 4]) {
        self.unsaid.set(self.unsaid.get() & !side(graphics));
        self.write(graphics, calls, programs);
    }

    #[cold]
    fn own(&self, cmd: VkCommandBuffer, name: [u8; 4], part: u32) {
        if cmd != 0 {
            self.reach(cmd, false);
            self.write(false, u64::from(self.steps.get()), own(name, part));
        }
    }

    #[cold]
    fn rest(&self, cmd: VkCommandBuffer) {
        if cmd != 0 && self.steps.get() > self.marked.get() {
            self.mark(cmd, self.steps.get());
        }
    }

    #[cold]
    fn close(&self, closed: u64) {
        if let Some(take) = self.board.take(self.number.get()) {
            take.closed.store(closed, Release);
            if self.generator {
                self.board.generated.fetch_add(1, Release);
            }
        }
    }

    #[cold]
    fn begin(&self, cmd: VkCommandBuffer) -> bool {
        if cmd == 0 || self.number.get() != 0 {
            return false;
        }
        self.open();
        self.mark(cmd, 0);
        true
    }

    fn reach(&self, cmd: VkCommandBuffer, draws: bool) -> bool {
        if self.begin(cmd) {
            return true;
        }
        let at = self.steps.get();
        let stretch = if self.generator || self.board.places != 1 && !draws { 1 } else { self.board.stretch };
        if draws && !self.board.in_draws || at - self.marked.get() < stretch {
            return false;
        }
        self.mark(cmd, at);
        true
    }

    fn open(&self) {
        let number = self.board.newest.fetch_add(1, Relaxed) + 1;
        let take = &self.board.takes[number as usize % TAKES];
        take.number.store(0, Release);
        take.steps.store(0, Release);
        take.closed.store(RECORDING, Release);
        take.generator.store(self.generator, Release);
        take.marks.iter().for_each(|mark| mark.store(0, Release));
        take.number.store(number, Release);
        self.number.set(number);
    }

    fn mark(&self, cmd: VkCommandBuffer, position: u32) {
        self.marked.set(position);
        self.unsaid.set(ALL_UNSAID);
        if let Some(take) = self.board.take(self.number.get()) {
            take.marks[position as usize % PLACES].store(position + 1, Release);
            self.board.mark(cmd, self.number.get(), position);
        }
    }

    fn write(&self, graphics: bool, calls: u64, programs: [u32; 4]) {
        let at = self.steps.get();
        let first = self.unsaid.get() & NOTHING_SINCE != 0;
        self.unsaid.set(self.unsaid.get() & !NOTHING_SINCE);
        let [a, b, c, d] = programs.map(u64::from);
        let kind = if graphics { GRAPHICS } else { 0 } | if first { FIRST } else { 0 };
        self.note(
            at,
            [
                a | b << 32,
                c | d << 32,
                calls.min(u64::from(u32::MAX)) | kind,
            ],
        );
        self.steps.set(at + 1);
    }

    fn note(&self, at: u32, words: [u64; 3]) {
        let number = self.number.get();
        let Some(take) = self.board.take(number) else {
            return;
        };
        let (held, slot) = (at as usize / STEPS, at as usize % STEPS);
        if held < HELD {
            if slot == 0 {
                let block = self.board.next_block.fetch_add(1, Relaxed);
                self.board.blocks[block as usize % BLOCKS]
                    .owner
                    .store(number, Release);
                take.blocks[held].store(block, Release);
                self.block.set(block);
            }
            let block = &self.board.blocks[self.block.get() as usize % BLOCKS];
            if block.owner.load(Relaxed) == number {
                for (kept, word) in block.steps[slot].iter().zip(words) {
                    kept.store(word, Release);
                }
            }
        }
        take.steps.store(at + 1, Release);
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub at: u32,
    pub first: bool,
    pub graphics: bool,
    pub calls: u32,
    pub programs: [u32; 4],
}

pub struct Recording {
    pub number: u64,
    pub generator: bool,
    pub closed: Option<u64>,
    pub reached: Option<u32>,
    pub ended: Option<u32>,
    pub late: Vec<Range<u32>>,
    pub count: u32,
    pub steps: Vec<Step>,
}

impl Recording {
    fn read(number: u64, board: &Board) -> Option<Self> {
        let take = board.take(number)?;
        let count = take.steps.load(Acquire);
        let mut steps = Vec::with_capacity((count as usize).min(STEPS * HELD));
        for (held, block) in take
            .blocks
            .iter()
            .enumerate()
            .take((count as usize).div_ceil(STEPS))
        {
            let block = &board.blocks[block.load(Acquire) as usize % BLOCKS];
            for (slot, words) in block
                .steps
                .iter()
                .enumerate()
                .take(count as usize - held * STEPS)
            {
                let [ab, cd, kind] = [0, 1, 2].map(|at| words[at].load(Acquire));
                if block.owner.load(Acquire) != number {
                    break;
                }
                steps.push(Step {
                    at: (held * STEPS + slot) as u32,
                    first: kind & FIRST != 0,
                    graphics: kind & GRAPHICS != 0,
                    calls: kind as u32,
                    programs: [ab as u32, (ab >> 32) as u32, cd as u32, (cd >> 32) as u32],
                });
            }
        }
        let closed = take.closed.load(Acquire);
        let reached = board.reached(number);
        let found = Self {
            number,
            generator: take.generator.load(Acquire),
            closed: (closed != RECORDING).then_some(closed),
            reached,
            ended: board.ended(number),
            late: reached.map(|at| board.late(number, take, at)).unwrap_or_default(),
            count,
            steps,
        };
        (take.number.load(Acquire) == number).then_some(found)
    }

    pub fn finished(&self) -> bool {
        self.ended.is_some_and(|at| at >= self.count) && self.late.is_empty()
    }

    pub fn standing(&self) -> Range<u32> {
        let Some(at) = self.reached else {
            return 0..0;
        };
        let end = self
            .steps
            .iter()
            .find(|step| step.at > at && step.first)
            .map_or(self.count, |step| step.at);
        self.ended.unwrap_or(0).min(at)..end.max(at)
    }
}

fn board() -> Option<&'static Board> {
    BOARD.get()?.as_ref()
}

pub fn recent() -> Vec<Recording> {
    let Some(board) = board() else {
        return Vec::new();
    };
    let newest = board.newest.load(Acquire);
    (newest.saturating_sub(TAKES as u64) + 1..=newest)
        .filter_map(|number| Recording::read(number, board))
        .collect()
}

pub fn generated() -> Option<(u64, u64)> {
    let sent = board()?.generated.load(Acquire);
    let behind = recent()
        .iter()
        .filter(|r| r.generator && r.closed.is_some() && !r.finished())
        .count() as u64;
    (sent != 0).then(|| (sent, sent.saturating_sub(behind)))
}
