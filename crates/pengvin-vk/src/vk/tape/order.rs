use std::cell::Cell;

use pengvin_core::cuts::Cut;

use super::*;

static DEPTH: Cut = Cut::new(45);
static COLOR: Cut = Cut::new(46);
static LOOSE: Cut = Cut::new(47);

static FACTS: AtomicUsize = AtomicUsize::new(0);
static CONTEXT: AtomicUsize = AtomicUsize::new(0);

pub(crate) type ShaderOrder = unsafe extern "system" fn(VkShaderEXT) -> u64;
pub(crate) type ContextKey = unsafe extern "system" fn(VkShaderEXT, VkShaderEXT) -> u64;

const WRITES: u64 = 1 << 32;
const ORDERED: u64 = 1 << 33;
const UNKNOWN: u64 = 1 << 63;

pub(crate) fn install(facts: ShaderOrder, context: Option<ContextKey>) {
    CONTEXT.store(context.map_or(0, |f| f as *const () as usize), Ordering::Relaxed);
    FACTS.store(facts as *const () as usize, Ordering::Release);
    DEPTH.register("order-depth");
    COLOR.register("order-color");
    LOOSE.register("order-target5");
}

#[inline(always)]
pub(super) fn wanted() -> bool {
    (DEPTH.on() || COLOR.on() || warm::wanted() || twin::wanted()) && FACTS.load(Ordering::Acquire) != 0
}

const WORDS: usize = 124;
const TEST: usize = 0;
const WRITE: usize = 1;
const COMPARE: usize = 2;
const STENCIL: usize = 3;
const BIAS_ON: usize = 4;
const POLYGON: usize = 5;
const CLAMP: usize = 6;
const CLIP: usize = 7;
const CONSERVATIVE: usize = 8;
const COVERAGE: usize = 9;
const ONE: usize = 10;
const LOGIC_ON: usize = 11;
const LOGIC: usize = 12;
const SAMPLES: usize = 13;
const DISCARD: usize = 14;
const TOPOLOGY: usize = 15;
const RESTART: usize = 16;
const CULL: usize = 17;
const FRONT: usize = 18;
const LINE: usize = 19;
const BOUNDS_ON: usize = 20;
const VERTEX: usize = 21;
const VIEWS: usize = 22;
const SCISSORS: usize = 23;
const OPS: usize = 24;
const READ: usize = 32;
const STAMP: usize = 34;
const REFERENCE: usize = 36;
const BIAS: usize = 38;
const MASK: usize = 41;
const BOUNDS: usize = 43;
const CONSTANTS: usize = 45;
const QUAD: usize = 49;
const INDEX: usize = 51;
const BLEND: usize = 58;
const CHANNELS: usize = 66;
const EQUATION: usize = 74;
const RATE: usize = 122;

const KEEP: u32 = 0;
const KEEP_RATE: [u32; 2] = [VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR; 2];
const REPLACE: u32 = 2;
const ALWAYS: u32 = 7;

const fn bits(at: usize, count: usize) -> u128 {
    ((1 << count) - 1) << at
}

const FULL: usize = 4096;
const PUSH_WORDS: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(C, align(64))]
struct State {
    known: u128,
    words: [u32; WORDS],
}

const NONE: State = State {
    known: 0,
    words: [0; WORDS],
};

impl State {
    fn hash(&self) -> u64 {
        let (mut key, mut known) = (0, self.known);
        while known != 0 {
            let at = known.trailing_zeros() as usize;
            key ^= word_key(at, self.words[at]);
            known &= known - 1;
        }
        key
    }

    fn has(&self, at: usize, count: usize) -> bool {
        let want = bits(at, count);
        self.known & want == want
    }

    fn is(&self, at: usize, value: u32) -> bool {
        self.has(at, 1) && self.words[at] == value
    }
}

#[inline(always)]
fn word_key(at: usize, value: u32) -> u64 {
    mixed(u64::from(value) | (at as u64 + 1) << 32, 0)
}

#[inline(always)]
fn mixed(a: u64, b: u64) -> u64 {
    let hash = (a ^ b).wrapping_mul(0x9fb2_1c65_1e98_df25);
    hash ^ hash >> 32
}

#[inline(always)]
fn differs<const N: usize>(a: &[u32; N], b: &[u32; N]) -> u128 {
    let mut out = 0u128;
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{_mm_castsi128_ps, _mm_cmpeq_epi32, _mm_loadu_si128, _mm_movemask_ps};
        const { assert!(N.is_multiple_of(4) && N <= 128) };
        for i in (0..N).step_by(4) {
            let same = _mm_cmpeq_epi32(_mm_loadu_si128(a.as_ptr().add(i).cast()), _mm_loadu_si128(b.as_ptr().add(i).cast()));
            out |= ((!_mm_movemask_ps(_mm_castsi128_ps(same)) & 15) as u128) << i;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    for i in 0..N {
        out |= u128::from(a[i] != b[i]) << i;
    }
    out
}

#[derive(Clone, Copy)]
pub(super) struct Push {
    pub(super) known: u64,
    pub(super) words: [u32; PUSH_WORDS],
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Bound {
    known: u8,
    stages: [VkShaderEXT; 8],
}

const UNBOUND: Bound = Bound {
    known: 0,
    stages: [0; 8],
};

const PIXEL: usize = 4;
const COMPUTE: usize = 5;
const MESH: usize = 7;

struct Pair {
    bound: Bound,
    facts: u64,
    context: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Class {
    deeper: bool,
    stencil: [u16; 2],
    references: [u8; 2],
    colors: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Look {
    state: u32,
    pair: u32,
    shape: u32,
    group: u32,
}

struct Group {
    state: u32,
    pair: u32,
    context: u64,
    class: Option<Class>,
    epoch: u32,
    place: u32,
}

#[derive(Clone, Copy)]
struct Draw {
    op: *const Head,
    mesh: MeshBatchDraw,
    group: u32,
    hint: u32,
    plan: Option<&'static warm::Plan>,
}

struct Epoch {
    start: u32,
    class: Option<Class>,
}

struct Witness {
    begin: *const Head,
    targets: twin::Targets,
    now: State,
    bound: Bound,
    push: Push,
    call: u32,
    writes: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Pass {
    known: bool,
    depth: bool,
    stencil: bool,
    colors: u8,
    count: u32,
}

const OUTSIDE: Pass = Pass {
    known: false,
    depth: false,
    stencil: false,
    colors: 0,
    count: 0,
};

const MESHES: u32 = 1;
const INDEXED: u32 = 2;

#[derive(Default)]
struct Table {
    slots: Vec<u32>,
    held: usize,
}

impl Table {
    fn clear(&mut self) {
        if self.held != 0 {
            self.slots.fill(0);
            self.held = 0;
        }
    }

    #[inline(always)]
    fn find(&self, hash: u64, same: impl Fn(usize) -> bool) -> Option<usize> {
        if self.held == 0 {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut at = hash as usize & mask;
        loop {
            match self.slots[at] {
                0 => return None,
                held if same(held as usize - 1) => return Some(held as usize - 1),
                _ => at = (at + 1) & mask,
            }
        }
    }

    fn add(&mut self, hash: u64, index: usize, hash_of: impl Fn(usize) -> u64) {
        if self.slots.len() < 2 * (self.held + 1) {
            let grown = (2 * self.slots.len()).max(1024);
            let old = std::mem::replace(&mut self.slots, vec![0; grown]);
            for held in old.into_iter().filter(|&held| held != 0) {
                self.seat(hash_of(held as usize - 1), held);
            }
        }
        self.seat(hash, index as u32 + 1);
        self.held += 1;
    }

    fn seat(&mut self, hash: u64, held: u32) {
        let mask = self.slots.len() - 1;
        let mut at = hash as usize & mask;
        while self.slots[at] != 0 {
            at = (at + 1) & mask;
        }
        self.slots[at] = held;
    }
}

struct Deck {
    cmd: VkCommandBuffer,
    depth: bool,
    color: bool,
    loose: bool,
    fresh: bool,
    foreign: bool,
    layout: VkPipelineLayout,
    stages: VkFlags,
    now: State,
    key: u64,
    out: State,
    bound: Bound,
    driver: Bound,
    push: Push,
    pushed: Push,
    tag: Option<Tag>,
    call: u32,
    called: u32,
    queries: u32,
    pass: Pass,
    turned: bool,
    current: u32,
    shape: u32,
    known: u64,
    draws: Vec<Draw>,
    pushes: Vec<Push>,
    epochs: Vec<Epoch>,
    states: Vec<State>,
    state_keys: Vec<u64>,
    state_table: Table,
    pairs: Vec<Pair>,
    pair_table: Table,
    looks: Vec<Look>,
    look_table: Table,
    groups: Vec<Group>,
    group_table: Table,
    rects: Vec<(bool, u32, *const u8)>,
    order: Vec<u32>,
    ranks: Vec<u32>,
    seen: Vec<u32>,
    batch: Vec<MeshBatchDraw>,
    words: Vec<u32>,
    warmer: warm::Warmer,
    plan: Option<&'static warm::Plan>,
    hints: Vec<warm::Rows>,
    hint: Option<warm::Rows>,
    rendering: bool,
    targets: Option<twin::Targets>,
    witness: Option<Box<Witness>>,
    given: Option<twin::Given>,
    compute: VkShaderEXT,
    held: SmallVec<[(*const Head, u32); 2]>,
}

thread_local! {
    static DECK: Cell<Option<Box<Deck>>> = const { Cell::new(None) };
}

pub(super) unsafe fn play(first: *const Head, works: u32, cmd: VkCommandBuffer) {
    let mut deck = DECK.take().unwrap_or_else(Deck::new);
    deck.start(cmd);
    let after_begin = unsafe { first.as_ref() }.filter(|head| head.kind == Kind::begin).map_or(null(), |head| head.next);
    deck.warmer.start(after_begin, works);
    let mut op = first;
    while let Some(head) = unsafe { op.as_ref() } {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            _mm_prefetch::<_MM_HINT_T0>(op.cast::<i8>().wrapping_add(512));
            _mm_prefetch::<_MM_HINT_T0>(op.cast::<i8>().wrapping_add(576));
        }
        unsafe {
            if deck.warmer.ready(op) && !deck.rendering && deck.queries == 0 && !deck.foreign {
                deck.warmer.look(op, cmd);
            }
            deck.take(op, head);
        }
        op = head.next;
    }
    unsafe { deck.settle() };
    DECK.set(Some(deck));
}

impl Deck {
    fn new() -> Box<Self> {
        Box::new(Self {
            cmd: 0,
            depth: false,
            color: false,
            loose: false,
            fresh: false,
            foreign: false,
            layout: 0,
            stages: 0,
            now: NONE,
            key: 0,
            out: NONE,
            bound: UNBOUND,
            driver: UNBOUND,
            push: Push {
                known: 0,
                words: [0; PUSH_WORDS],
            },
            pushed: Push {
                known: 0,
                words: [0; PUSH_WORDS],
            },
            tag: None,
            call: 0,
            called: 0,
            queries: 0,
            pass: OUTSIDE,
            turned: true,
            current: 0,
            shape: 0,
            known: 0,
            draws: Vec::new(),
            pushes: Vec::new(),
            epochs: Vec::new(),
            states: Vec::new(),
            state_keys: Vec::new(),
            state_table: Table::default(),
            pairs: Vec::new(),
            pair_table: Table::default(),
            looks: Vec::new(),
            look_table: Table::default(),
            groups: Vec::new(),
            group_table: Table::default(),
            rects: Vec::new(),
            order: Vec::new(),
            ranks: Vec::new(),
            seen: Vec::new(),
            batch: Vec::new(),
            words: Vec::new(),
            warmer: warm::Warmer::new(),
            plan: None,
            hints: Vec::new(),
            hint: None,
            rendering: false,
            targets: None,
            witness: None,
            given: None,
            compute: 0,
            held: SmallVec::new(),
        })
    }

    fn start(&mut self, cmd: VkCommandBuffer) {
        self.cmd = cmd;
        self.depth = DEPTH.on();
        self.color = COLOR.on();
        self.loose = LOOSE.on();
        self.fresh = false;
        self.rendering = false;
        self.foreign = false;
        (self.now.known, self.key) = (0, 0);
        self.out.known = 0;
        self.bound = UNBOUND;
        self.driver = UNBOUND;
        self.push.known = 0;
        self.pushed.known = 0;
        (self.tag, self.call, self.called) = (None, 0, 0);
        self.queries = 0;
        (self.plan, self.hint) = (None, None);
        (self.targets, self.witness, self.given, self.compute) = (None, None, None, 0);
        self.held.clear();
        self.hints.clear();
        self.pass = OUTSIDE;
        self.turned = true;
        self.rects.clear();
        self.clear_states();
        self.pairs.clear();
        self.pair_table.clear();
        self.forget_looks();
    }

    fn clear_states(&mut self) {
        self.states.clear();
        self.state_keys.clear();
        self.state_table.clear();
    }

    fn forget_looks(&mut self) {
        self.turned = true;
        self.looks.clear();
        self.look_table.clear();
        self.groups.clear();
        self.group_table.clear();
    }

    #[inline(always)]
    fn unkey(&mut self, at: usize) {
        if self.now.known >> at & 1 != 0 {
            self.key ^= word_key(at, self.now.words[at]);
        }
    }

    #[inline(always)]
    fn set<const N: usize>(&mut self, at: usize, values: [u32; N]) {
        let want = bits(at, N);
        if self.now.known & want == want && self.now.words[at..at + N] == values {
            return;
        }
        for (at, value) in (at..).zip(values) {
            self.unkey(at);
            self.key ^= word_key(at, value);
            self.now.words[at] = value;
        }
        self.now.known |= want;
        self.turned = true;
    }

    fn faces(&mut self, at: usize, faces: u32, value: u32) {
        for face in (0..2).filter(|face| faces >> face & 1 != 0) {
            self.set(at + face, [value]);
        }
    }

    unsafe fn each(&mut self, at: usize, first: u32, count: u32, values: *const u32) {
        for (i, &value) in unsafe { slice(values, count as usize) }.iter().enumerate() {
            self.set(at + first as usize + i, [value]);
        }
    }

    unsafe fn rect(&mut self, at: usize, scissor: bool, count: u32, from: *const u8) {
        let bytes = count as usize * if scissor { size_of::<VkRect2D>() } else { size_of::<VkViewport>() };
        let given = unsafe { slice(from, bytes) };
        let known = self
            .rects
            .iter()
            .position(|&(kind, n, at)| kind == scissor && n == count && unsafe { slice(at, bytes) } == given);
        let index = known.unwrap_or_else(|| {
            self.rects.push((scissor, count, from));
            self.rects.len() - 1
        });
        self.set(at, [index as u32]);
    }

    fn forget(&mut self, at: usize, count: usize) {
        (at..at + count).for_each(|at| self.unkey(at));
        self.now.known &= !bits(at, count);
        self.out.known &= !bits(at, count);
        self.turned = true;
    }

    #[inline(always)]
    unsafe fn take(&mut self, op: *const Head, head: &Head) {
        if self.foreign {
            unsafe { (head.play)(op, self.cmd) };
            return;
        }
        match head.kind {
            Kind::push_constants => {
                let a = args!(op, push_constants);
                if !a.offset.is_multiple_of(4) || !a.size.is_multiple_of(4) || (a.offset + a.size) as usize > 4 * PUSH_WORDS {
                    unsafe { self.through(op, head) };
                    self.push.known = 0;
                    self.pushed.known = 0;
                    return;
                }
                if (self.layout, self.stages) != (a.layout, a.stages) {
                    unsafe { self.flush() };
                    unsafe { self.sync_push() };
                    (self.layout, self.stages) = (a.layout, a.stages);
                }
                unsafe { self.store(a.offset as usize / 4, slice(a.values.cast(), a.size as usize / 4)) };
            }
            Kind::bind_shaders => {
                let a = args!(op, bind_shaders);
                let stages = unsafe { slice(a.stages, a.count as usize) };
                if stages == [1 << COMPUTE] {
                    self.compute = if a.shaders.is_null() { 0 } else { unsafe { *a.shaders } };
                    unsafe { (head.play)(op, self.cmd) };
                    return;
                }
                if a.shaders.is_null() || stages.iter().any(|stage| !stage.is_power_of_two() || *stage > 1 << MESH || *stage == 1 << COMPUTE) {
                    unsafe { self.through(op, head) };
                    self.foreign = true;
                    return;
                }
                for (stage, &shader) in stages.iter().zip(unsafe { slice(a.shaders, a.count as usize) }) {
                    let at = stage.trailing_zeros() as usize;
                    self.turned |= self.bound.known >> at & 1 == 0 || self.bound.stages[at] != shader;
                    self.bound.known |= 1 << at;
                    self.bound.stages[at] = shader;
                }
            }
            Kind::tag => {
                let tag = *run_of::<Tag>(op);
                self.call = unsafe { *tag.call };
                if self.tag.is_none() {
                    self.called = !self.call;
                }
                self.tag = Some(tag);
            }

            Kind::draw_mesh_batch => {
                let a = args!(op, draw_mesh_batch);
                let mut words = a.words;
                for draw in unsafe { slice(a.draws, a.count as usize) } {
                    let count = usize::from(draw.size) / 4;
                    if count != 0 {
                        unsafe { self.store(usize::from(draw.offset) / 4, slice(words, count)) };
                        words = unsafe { words.add(count) };
                    }
                    unsafe { self.draw(null(), *draw, MESHES) };
                }
            }
            Kind::draw_mesh_indirect => {
                let info = unsafe { &*args!(op, draw_mesh_indirect).info };
                let single = info.drawCount == 1;
                let mesh = MeshBatchDraw {
                    address: info.range.address,
                    tag: self.call,
                    offset: 0,
                    size: 0,
                };
                unsafe { self.draw(if single { null() } else { op }, mesh, MESHES) };
            }
            Kind::draw_mesh_tasks | Kind::draw_mesh_count => unsafe { self.other(op, MESHES) },
            Kind::draw | Kind::draw_indirect | Kind::draw_count => unsafe { self.other(op, 0) },
            Kind::draw_indexed | Kind::draw_indexed_indirect | Kind::draw_indexed_count => unsafe { self.other(op, INDEXED) },

            Kind::set_depth_test => self.set(TEST, [args!(op, set_depth_test).value]),
            Kind::set_depth_write => self.set(WRITE, [args!(op, set_depth_write).value]),
            Kind::set_depth_compare => self.set(COMPARE, [args!(op, set_depth_compare).value]),
            Kind::set_stencil_test => self.set(STENCIL, [args!(op, set_stencil_test).value]),
            Kind::set_depth_bias_enable => self.set(BIAS_ON, [args!(op, set_depth_bias_enable).value]),
            Kind::set_polygon_mode => self.set(POLYGON, [args!(op, set_polygon_mode).value]),
            Kind::set_depth_clamp => self.set(CLAMP, [args!(op, set_depth_clamp).value]),
            Kind::set_depth_clip => self.set(CLIP, [args!(op, set_depth_clip).value]),
            Kind::set_conservative => self.set(CONSERVATIVE, [args!(op, set_conservative).value]),
            Kind::set_alpha_to_coverage => self.set(COVERAGE, [args!(op, set_alpha_to_coverage).value]),
            Kind::set_alpha_to_one => self.set(ONE, [args!(op, set_alpha_to_one).value]),
            Kind::set_logic_enable => self.set(LOGIC_ON, [args!(op, set_logic_enable).value]),
            Kind::set_logic_op => self.set(LOGIC, [args!(op, set_logic_op).value]),
            Kind::set_samples => self.set(SAMPLES, [args!(op, set_samples).value]),
            Kind::set_discard => self.set(DISCARD, [args!(op, set_discard).value]),
            Kind::set_topology => self.set(TOPOLOGY, [args!(op, set_topology).value]),
            Kind::set_restart => self.set(RESTART, [args!(op, set_restart).value]),
            Kind::set_cull_mode => self.set(CULL, [args!(op, set_cull_mode).value]),
            Kind::set_front_face => self.set(FRONT, [args!(op, set_front_face).value]),
            Kind::set_fragment_shading_rate => {
                let a = args!(op, set_fragment_shading_rate);
                if unsafe { *a.combiner_ops } == KEEP_RATE {
                    let size = unsafe { *a.size };
                    self.set(RATE, [size.width | size.height << 16]);
                } else {
                    unsafe { self.through(op, head) };
                    self.forget(RATE, 1);
                }
            }
            Kind::set_line_width => self.set(LINE, [args!(op, set_line_width).value.to_bits()]),
            Kind::set_depth_bounds_test => self.set(BOUNDS_ON, [args!(op, set_depth_bounds_test).value]),
            Kind::set_vertex_input => self.set(VERTEX, [0]),
            Kind::set_viewports => {
                let a = args!(op, set_viewports);
                unsafe { self.rect(VIEWS, false, a.count, a.viewports.cast()) };
            }
            Kind::set_scissors => {
                let a = args!(op, set_scissors);
                unsafe { self.rect(SCISSORS, true, a.count, a.scissors.cast()) };
            }
            Kind::set_stencil_op => {
                let a = args!(op, set_stencil_op);
                for face in (0..2).filter(|face| a.faces >> face & 1 != 0) {
                    self.set(OPS + 4 * face, [a.fail, a.pass, a.depth_fail, a.compare]);
                }
            }
            Kind::set_stencil_compare => {
                let a = args!(op, set_stencil_compare);
                self.faces(READ, a.faces, a.value);
            }
            Kind::set_stencil_write => {
                let a = args!(op, set_stencil_write);
                self.faces(STAMP, a.faces, a.value);
            }
            Kind::set_stencil_reference => {
                let a = args!(op, set_stencil_reference);
                self.faces(REFERENCE, a.faces, a.value);
            }
            Kind::set_depth_bias => {
                let a = args!(op, set_depth_bias);
                self.set(BIAS, [a.constant.to_bits(), a.clamp.to_bits(), a.slope.to_bits()]);
            }
            Kind::set_depth_bounds => {
                let a = args!(op, set_depth_bounds);
                self.set(BOUNDS, [a.low.to_bits(), a.high.to_bits()]);
            }
            Kind::set_blend_constants => {
                let constants = unsafe { *args!(op, set_blend_constants).constants };
                self.set(CONSTANTS, constants.map(f32::to_bits));
            }
            Kind::set_sample_mask => {
                let a = args!(op, set_sample_mask);
                self.set(MASK, [a.samples, unsafe { *a.mask }]);
            }
            Kind::set_quad_mask => {
                let mask = args!(op, set_quad_mask).mask;
                self.set(QUAD, [mask as u32, (mask >> 32) as u32]);
            }
            Kind::set_blend_enable => {
                let a = args!(op, set_blend_enable);
                unsafe { self.each(BLEND, a.first, a.count, a.values) };
            }
            Kind::set_write_mask => {
                let a = args!(op, set_write_mask);
                unsafe { self.each(CHANNELS, a.first, a.count, a.values) };
            }
            Kind::set_blend_equation => {
                let a = args!(op, set_blend_equation);
                for (i, &equation) in unsafe { slice(a.values, a.count as usize) }.iter().enumerate() {
                    self.set(EQUATION + 6 * (a.first as usize + i), equation);
                }
            }
            Kind::bind_index => {
                let info = unsafe { &*args!(op, bind_index).info };
                let (at, size) = (info.range.address, info.range.size);
                self.set(
                    INDEX,
                    [at as u32, (at >> 32) as u32, size as u32, (size >> 32) as u32, info.flags, info.indexType, info.sType],
                );
            }

            Kind::begin => {
                unsafe { (head.play)(op, self.cmd) };
                self.fresh = true;
                (self.now.known, self.key) = (0, 0);
                self.out.known = 0;
                self.set(QUAD, [u32::MAX; 2]);
                self.out.words[QUAD..QUAD + 2].fill(u32::MAX);
                self.out.known |= bits(QUAD, 2);
            }
            Kind::end => {
                unsafe { self.flush() };
                unsafe { (head.play)(op, self.cmd) };
            }
            Kind::barrier if self.warmer.meshes && self.queries == 0 && unsafe { opens(head.next) } => {
                unsafe { self.flush() };
                self.held.push((op, self.call));
            }
            Kind::begin_rendering => {
                self.rendering = true;
                let watched = self.targets.take();
                if let Some(targets) = &watched {
                    unsafe { self.watch(op, targets) };
                }
                if self.warmer.meshes && watched.is_none() && self.queries == 0 {
                    if self.held.is_empty() {
                        unsafe { self.flush() };
                    }
                    self.held.push((op, self.call));
                } else {
                    unsafe { self.through(op, head) };
                }
                let info = unsafe { &*args!(op, begin_rendering).info };
                let viewed = |at: *const VkRenderingAttachmentInfo| unsafe { at.as_ref() }.is_some_and(|a| a.imageView != VK_NULL_HANDLE);
                let colors = unsafe { slice(info.pColorAttachments, info.colorAttachmentCount as usize) };
                let pass = Pass {
                    known: true,
                    depth: viewed(info.pDepthAttachment),
                    stencil: viewed(info.pStencilAttachment),
                    colors: colors.iter().enumerate().fold(0, |held, (i, a)| held | u8::from(a.imageView != VK_NULL_HANDLE) << i),
                    count: info.colorAttachmentCount,
                };
                if self.pass != pass {
                    self.pass = pass;
                    self.forget_looks();
                }
            }
            Kind::end_rendering => {
                unsafe { self.through(op, head) };
                self.rendering = false;
                if let Some(witness) = self.witness.take() {
                    unsafe { self.again(*witness, op) };
                }
            }
            Kind::begin_query => {
                unsafe { self.through(op, head) };
                self.queries += 1;
            }
            Kind::end_query => {
                unsafe { self.through(op, head) };
                self.queries = self.queries.saturating_sub(1);
            }
            Kind::set_viewport => {
                unsafe { self.through(op, head) };
                self.forget(VIEWS, 1);
            }
            Kind::set_scissor => {
                unsafe { self.through(op, head) };
                self.forget(SCISSORS, 1);
            }
            Kind::bind_index_buffer => {
                unsafe { self.through(op, head) };
                self.forget(INDEX, 7);
            }
            Kind::bind_pipeline => {
                if args!(op, bind_pipeline).point != VK_PIPELINE_BIND_POINT_GRAPHICS {
                    unsafe { (head.play)(op, self.cmd) };
                    return;
                }
                unsafe { self.settle() };
                unsafe { (head.play)(op, self.cmd) };
                self.foreign = true;
            }
            Kind::plan => {
                let set = run_of::<warm::Set>(op);
                if set.graphics {
                    self.plan = set.plan;
                }
            }
            Kind::rows => self.hint = Some(*run_of::<warm::Rows>(op)),
            Kind::targets => self.targets = Some(*run_of::<twin::Targets>(op)),
            Kind::other => {
                unsafe { self.settle() };
                unsafe { (head.play)(op, self.cmd) };
            }
            _ => unsafe { self.through(op, head) },
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn watch(&mut self, begin: *const Head, targets: &twin::Targets) {
        unsafe { self.flush() };
        if !twin::wanted() || self.color || self.given.is_some() || !unsafe { twin::start(self.cmd, targets) } {
            return;
        }
        self.witness = Some(Box::new(Witness {
            begin,
            targets: *targets,
            now: self.now,
            bound: self.bound,
            push: self.push,
            call: self.call,
            writes: false,
        }));
    }

    #[cold]
    #[inline(never)]
    unsafe fn again(&mut self, witness: Witness, end: *const Head) {
        if witness.writes {
            twin::skip();
            return;
        }
        let after = (self.now, self.bound, self.push, self.call, self.color, self.loose, self.warmer.meshes);
        (self.now, self.bound, self.push, self.call) = (witness.now, witness.bound, witness.push, witness.call);
        self.key = self.now.hash();
        let given = twin::next();
        self.given = Some(given);
        (self.color, self.loose, self.warmer.meshes) = (true, given == twin::Given::Loose, false);
        self.forget_looks();
        unsafe {
            twin::begin(self.cmd, &*args!(witness.begin, begin_rendering).info);
            let mut op = (*witness.begin).next;
            while op != end
                && let Some(head) = op.as_ref()
            {
                match head.kind {
                    Kind::tag | Kind::plan | Kind::rows | Kind::targets | Kind::write_timestamp => {}
                    Kind::other => self.flush(),
                    Kind::begin_query => {
                        self.flush();
                        self.queries += 1;
                    }
                    Kind::end_query => {
                        self.flush();
                        self.queries = self.queries.saturating_sub(1);
                    }
                    _ => self.take(op, head),
                }
                op = head.next;
            }
            self.flush();
            end_rendering::real()(self.cmd);
            twin::compare(self.cmd, &witness.targets, given, self.layout, self.stages);
            if self.compute != 0 {
                bind_shaders::real()(self.cmd, 1, &VK_SHADER_STAGE_COMPUTE_BIT, &self.compute);
            }
        }
        (self.now, self.bound, self.push, self.call, self.color, self.loose, self.warmer.meshes) = after;
        self.key = self.now.hash();
        self.pushed.known = 0;
        self.given = None;
        self.forget_looks();
    }

    unsafe fn through(&mut self, op: *const Head, head: &Head) {
        unsafe {
            self.flush();
            self.sync_push();
            self.sync_tag(self.call);
            (head.play)(op, self.cmd);
        }
    }

    unsafe fn settle(&mut self) {
        if self.foreign {
            return;
        }
        unsafe {
            self.flush();
            apply(self.cmd, &mut self.out, &self.rects, &self.now);
            self.bind(self.bound);
            self.sync_push();
            self.sync_tag(self.call);
        }
    }

    #[inline(always)]
    fn store(&mut self, at: usize, values: &[u32]) {
        self.push.words[at..at + values.len()].copy_from_slice(values);
        self.push.known |= bits(at, values.len()) as u64;
    }

    unsafe fn sync_push(&mut self) {
        let turn = differs(&self.push.words, &self.pushed.words) as u64 & self.push.known | self.push.known & !self.pushed.known;
        if turn == 0 {
            return;
        }
        let (first, count) = span(turn);
        unsafe {
            push_constants::real()(
                self.cmd,
                self.layout,
                self.stages,
                4 * first as u32,
                4 * count as u32,
                self.push.words[first..].as_ptr().cast(),
            );
        }
        self.pushed = self.push;
    }

    #[inline(always)]
    unsafe fn sync_tag(&mut self, call: u32) {
        if let Some(tag) = self.tag
            && self.called != call
        {
            unsafe { (tag.set)(self.cmd, call) };
            self.called = call;
        }
    }

    unsafe fn other(&mut self, op: *const Head, shape: u32) {
        let mesh = MeshBatchDraw {
            address: 0,
            tag: self.call,
            offset: 0,
            size: 0,
        };
        unsafe { self.draw(op, mesh, shape) };
    }

    #[inline(always)]
    unsafe fn draw(&mut self, op: *const Head, mesh: MeshBatchDraw, shape: u32) {
        if self.draws.len() == FULL {
            unsafe { self.flush() };
        }
        if self.turned || self.shape != shape {
            self.look(shape);
        }
        let group = self.current;
        let class = if self.queries == 0 { self.groups[group as usize].class } else { None };
        let known = if self.fresh { 0 } else { self.push.known };
        let starts = match (self.epochs.last(), self.draws.last()) {
            (Some(epoch), Some(last)) => {
                let same = epoch.class == class && (class.is_some() || last.group == group);
                let wider = self.groups[group as usize].state != self.groups[last.group as usize].state && {
                    let state = &self.states[self.groups[group as usize].state as usize];
                    let was = &self.states[self.groups[last.group as usize].state as usize];
                    state.known & !was.known & !self.out.known & !LAZY != 0
                };
                !same || wider || known != self.known
            }
            _ => true,
        };
        if starts {
            self.known = known;
            self.epochs.push(Epoch {
                start: self.draws.len() as u32,
                class,
            });
        }
        let hint = self.hint.take().map_or(0, |hint| {
            self.hints.push(hint);
            self.hints.len() as u32
        });
        self.draws.push(Draw { op, mesh, group, hint, plan: self.plan });
        self.pushes.push(self.push);
    }

    #[cold]
    #[inline(never)]
    fn look(&mut self, shape: u32) {
        self.turned = false;
        self.shape = shape;
        let state = keep(&mut self.states, &mut self.state_keys, &mut self.state_table, &self.now, self.key);
        let pair = self.pair();
        let hash = |look: &Look| mixed(u64::from(look.state) << 32 | u64::from(look.pair), u64::from(look.shape));
        let mut look = Look {
            state,
            pair,
            shape,
            group: 0,
        };
        let key = hash(&look);
        if let Some(at) = self.look_table.find(key, |i| {
            let held = &self.looks[i];
            (held.state, held.pair, held.shape) == (state, pair, shape)
        }) {
            self.current = self.looks[at].group;
            return;
        }
        let facts = self.pairs[pair as usize].facts;
        let class = self.class(&self.now, facts);
        let cared = self.cared(&self.now, facts, shape);
        let state = keep(&mut self.states, &mut self.state_keys, &mut self.state_table, &cared, cared.hash());
        let group_hash = |state: u32, pair: u32| mixed(u64::from(state) << 32 | u64::from(pair), 1);
        let key_of = group_hash(state, pair);
        let group = self.group_table.find(key_of, |i| (self.groups[i].state, self.groups[i].pair) == (state, pair));
        let group = group.unwrap_or_else(|| {
            self.groups.push(Group {
                state,
                pair,
                context: self.pairs[pair as usize].context,
                class,
                epoch: u32::MAX,
                place: 0,
            });
            let groups = &self.groups;
            self.group_table.add(key_of, groups.len() - 1, |i| group_hash(groups[i].state, groups[i].pair));
            groups.len() - 1
        });
        look.group = group as u32;
        self.looks.push(look);
        let looks = &self.looks;
        self.look_table.add(key, looks.len() - 1, |i| hash(&looks[i]));
        self.current = look.group;
    }

    fn pair(&mut self) -> u32 {
        let hash = |bound: &Bound| bound.stages.iter().fold(u64::from(bound.known), |hash, &shader| mixed(hash, shader));
        let bound = self.bound;
        let key = hash(&bound);
        if let Some(at) = self.pair_table.find(key, |i| self.pairs[i].bound == bound) {
            return at as u32;
        }
        let facts_of = unsafe { std::mem::transmute::<usize, ShaderOrder>(FACTS.load(Ordering::Acquire)) };
        let held = |at: usize| (bound.known >> at & 1 != 0).then_some(bound.stages[at]);
        let ask = |shader: VkShaderEXT| if shader == 0 { 0 } else { unsafe { facts_of(shader) } };
        let mut facts = held(PIXEL).map_or(UNKNOWN, ask);
        let mut first = 0;
        for at in [0, 1, 2, 3, 6, MESH] {
            match held(at) {
                Some(0) | None => {}
                Some(shader) => {
                    facts |= ask(shader) & (WRITES | UNKNOWN);
                    first = shader;
                }
            }
        }
        if first == 0 {
            facts |= UNKNOWN;
        }
        let context = match CONTEXT.load(Ordering::Relaxed) {
            at if at != 0 && facts & UNKNOWN == 0 => {
                let key = unsafe { std::mem::transmute::<usize, ContextKey>(at) };
                unsafe { key(first, bound.stages[PIXEL]) }
            }
            _ => 0,
        };
        self.pairs.push(Pair {
            bound,
            facts,
            context,
        });
        let pairs = &self.pairs;
        self.pair_table.add(key, pairs.len() - 1, |i| hash(&pairs[i].bound));
        pairs.len() as u32 - 1
    }

    fn cared(&self, raw: &State, facts: u64, shape: u32) -> State {
        let (mut free, mut off) = (0, 0);
        if shape & MESHES != 0 {
            free |= bits(TOPOLOGY, 1) | bits(VERTEX, 1);
        }
        if shape & INDEXED == 0 {
            free |= bits(INDEX, 7) | bits(RESTART, 1);
        }
        if raw.is(BIAS_ON, 0) {
            free |= bits(BIAS, 3);
        }
        if raw.is(BOUNDS_ON, 0) {
            free |= bits(BOUNDS, 2);
        }
        if raw.is(LOGIC_ON, 0) {
            free |= bits(LOGIC, 1);
        }
        if raw.is(STENCIL, 0) || self.pass.known && !self.pass.stencil {
            free |= bits(OPS, 8) | bits(READ, 2) | bits(STAMP, 2) | bits(REFERENCE, 2);
        }
        let mut blends = false;
        for target in 0..8 {
            if facts & UNKNOWN == 0 && facts >> (4 * target) & 15 == 0 {
                off |= bits(BLEND + target, 1) | bits(CHANNELS + target, 1);
                free |= bits(EQUATION + 6 * target, 6);
            } else {
                blends |= !raw.is(BLEND + target, 0);
            }
        }
        if !blends {
            free |= bits(CONSTANTS, 4);
        }
        let mut cared = *raw;
        cared.known &= !free;
        for (at, word) in cared.words.iter_mut().enumerate() {
            if (cared.known & !off) >> at & 1 == 0 {
                *word = 0;
            }
        }
        cared
    }

    fn class(&self, raw: &State, facts: u64) -> Option<Class> {
        let words = &raw.words;
        if !self.depth && !self.color || !self.pass.known || !self.pass.depth || facts & (WRITES | ORDERED | UNKNOWN) != 0 {
            return None;
        }
        if !raw.has(TEST, 4) || words[TEST] == 0 || words[WRITE] == 0 || !raw.is(DISCARD, 0) {
            return None;
        }
        if raw.has(BOUNDS_ON, 1) && words[BOUNDS_ON] != 0 {
            return None;
        }
        let deeper = match words[COMPARE] {
            1 | 3 => false,
            4 | 6 => true,
            _ => return None,
        };
        let mut colors = 0;
        for target in (0..8).filter(|&target| self.pass.colors >> target & 1 != 0 && facts >> (4 * target) & 15 != 0) {
            if !raw.has(CHANNELS + target, 1) || !raw.has(BLEND + target, 1) {
                return None;
            }
            let written = (facts >> (4 * target)) as u32 & 15 & words[CHANNELS + target];
            if written != 0 && words[BLEND + target] != 0 {
                return None;
            }
            colors |= written << (4 * target);
        }
        if colors != 0 && !raw.is(LOGIC_ON, 0) {
            return None;
        }
        let mut class = Class {
            deeper,
            stencil: [0; 2],
            references: [0; 2],
            colors,
        };
        if words[STENCIL] != 0 && self.pass.stencil {
            if !raw.has(OPS, 14) {
                return None;
            }
            for face in 0..2 {
                let ops = &words[OPS + 4 * face..OPS + 4 * face + 4];
                let written = words[STAMP + face] & 255;
                if written == 0 || ops[..3] == [KEEP; 3] {
                    class.stencil[face] = u16::from(ops[3] != ALWAYS) << 9;
                } else if ops[1..] == [REPLACE, KEEP, ALWAYS] {
                    class.stencil[face] = 256 | written as u16;
                    class.references[face] = (words[REFERENCE + face] & written) as u8;
                } else {
                    return None;
                }
            }
        }
        let stamps = class.stencil[0] & 256 != 0 || class.stencil[1] & 256 != 0;
        if colors != 0 {
            if !self.color || !self.fresh || !raw.has(SCISSORS, 1) {
                return None;
            }
            class.references = [0; 2];
            if self.loose && self.pass.count == 6 && colors & !(15 << 20) != 0 {
                class.colors &= !(15 << 20);
            }
        } else if !self.depth || stamps && (class.stencil[0] != class.stencil[1] || class.references[0] != class.references[1]) {
            return None;
        }
        Some(class)
    }

    unsafe fn enter(&mut self) {
        for (op, call) in std::mem::take(&mut self.held) {
            unsafe {
                self.sync_tag(call);
                ((*op).play)(op, self.cmd);
            }
        }
    }

    unsafe fn flush(&mut self) {
        if self.draws.is_empty() {
            unsafe { self.enter() };
            return;
        }
        let total = self.draws.len();
        if let Some(witness) = &mut self.witness {
            let facts = |draw: &Draw| self.pairs[self.groups[draw.group as usize].pair as usize].facts;
            witness.writes |= self.draws.iter().any(|draw| facts(draw) & (WRITES | UNKNOWN) != 0);
        }
        self.order.clear();
        self.order.extend(0..total as u32);
        let clipped = self.color && self.rects.iter().filter(|rect| rect.0).nth(1).is_some();
        for i in 0..self.epochs.len() {
            let start = self.epochs[i].start as usize;
            let end = self.epochs.get(i + 1).map_or(total, |next| next.start as usize);
            let Some(class) = self.epochs[i].class else { continue };
            if end - start < 2 {
                continue;
            }
            match self.given {
                Some(twin::Given::Title) => {}
                Some(twin::Given::Backwards) => {
                    self.order[start..end].reverse();
                    twin::turned(end - start);
                }
                _ if class.colors == 0 => self.arrange(i as u32, start, end),
                _ if clipped => unsafe { self.arrange_color(start, end) },
                _ => {}
            }
        }
        if !self.held.is_empty() {
            if self.warmer.meshes && (total >= warm::SOME || !self.hints.is_empty()) {
                unsafe { self.ahead() };
            }
            unsafe { self.enter() };
        }
        let mut at = 0;
        let mut runs = 0;
        while at < total {
            let group = self.draws[self.order[at] as usize].group;
            let mut end = at + 1;
            while end < total && self.draws[self.order[end] as usize].group == group {
                end += 1;
            }
            unsafe { self.run(at, end, group) };
            at = end;
            runs += 1;
        }
        if pengvin_probe::ON {
            let given = 1 + self.draws.windows(2).filter(|pair| pair[0].group != pair[1].group).count();
            pengvin_probe::count!("vk: tape: runs of like draws as the title gave them", given as u64);
            pengvin_probe::count!("vk: tape: runs of like draws as played", runs as u64);
        }
        self.draws.clear();
        self.pushes.clear();
        self.epochs.clear();
        self.hints.clear();
        for group in &mut self.groups {
            group.epoch = u32::MAX;
        }
        if self.states.len() > FULL {
            self.clear_states();
            self.forget_looks();
        }
    }

    unsafe fn arrange_color(&mut self, start: usize, end: usize) {
        let scissor = |draw: &Draw| {
            let group = &self.groups[draw.group as usize];
            self.states[group.state as usize].words[SCISSORS]
        };
        let overlaps = |a: VkRect2D, b: VkRect2D| {
            let before = |x: i32, width: u32, y: i32| i64::from(x) + i64::from(width) <= i64::from(y);
            !before(a.offset.x, a.extent.width, b.offset.x)
                && !before(b.offset.x, b.extent.width, a.offset.x)
                && !before(a.offset.y, a.extent.height, b.offset.y)
                && !before(b.offset.y, b.extent.height, a.offset.y)
        };
        let mut areas = SmallVec::<[(u32, VkRect2D); 8]>::new();
        let mut previous = u32::MAX;
        let mut returns = false;
        for draw in &self.draws[start..end] {
            let key = scissor(draw);
            if key == previous {
                continue;
            }
            previous = key;
            if areas.iter().any(|&(seen, _)| seen == key) {
                returns = true;
                continue;
            }
            let (true, 1, rect) = self.rects[key as usize] else { return };
            let area = unsafe { rect.cast::<VkRect2D>().read_unaligned() };
            if areas.len() == 8 || areas.iter().any(|&(_, other)| overlaps(area, other)) {
                return;
            }
            areas.push((key, area));
        }
        if returns {
            self.order[start..end].sort_by_key(|&at| scissor(&self.draws[at as usize]));
            pengvin_probe::count!("vk: tape: color draws grouped by disjoint scissors", (end - start) as u64);
        }
    }

    fn arrange(&mut self, epoch: u32, start: usize, end: usize) {
        self.seen.clear();
        for draw in &self.draws[start..end] {
            let group = &mut self.groups[draw.group as usize];
            if group.epoch != epoch {
                group.epoch = epoch;
                group.place = 0;
                self.seen.push(draw.group);
            }
            group.place += 1;
        }
        if self.seen.len() < 2 || self.seen.len() == end - start && self.seen.len() < 3 {
            return;
        }
        self.ranks.resize(self.states.len(), 0);
        for (rank, &group) in self.seen.iter().enumerate().rev() {
            self.ranks[self.groups[group as usize].state as usize] = rank as u32;
        }
        let (groups, ranks) = (&self.groups, &self.ranks);
        self.seen.sort_by_key(|&group| {
            let group = &groups[group as usize];
            (ranks[group.state as usize], group.context)
        });
        let mut at = start as u32;
        for &group in &self.seen {
            let group = &mut self.groups[group as usize];
            at += std::mem::replace(&mut group.place, at);
        }
        for (i, draw) in self.draws[start..end].iter().enumerate() {
            let group = &mut self.groups[draw.group as usize];
            self.order[group.place as usize] = (start + i) as u32;
            group.place += 1;
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn ahead(&mut self) {
        for &index in &self.order {
            if self.warmer.full() {
                break;
            }
            let index = index as usize;
            let draw = &self.draws[index];
            let pair = &self.pairs[self.groups[draw.group as usize].pair as usize];
            let first = [MESH, 0].into_iter().find(|&at| pair.bound.known >> at & 1 != 0 && pair.bound.stages[at] != 0);
            let stages = [first.map_or(0, |at| pair.bound.stages[at]), pair.bound.stages[PIXEL]];
            if let Some(hint) = (draw.hint as usize).checked_sub(1) {
                self.warmer.rows(&self.hints[hint], stages);
                continue;
            }
            let groups = match unsafe { draw.op.as_ref() } {
                Some(head) if head.kind == Kind::draw_mesh_tasks => {
                    let a = args!(draw.op, draw_mesh_tasks);
                    a.x.saturating_mul(a.y).saturating_mul(a.z)
                }
                _ => 0,
            };
            self.warmer.draw(draw.plan, stages, &self.pushes[index], draw.mesh.address, groups);
        }
        self.warmer.send(self.cmd);
    }

    unsafe fn run(&mut self, start: usize, end: usize, group: u32) {
        let Group { state, pair, .. } = self.groups[group as usize];
        unsafe { apply(self.cmd, &mut self.out, &self.rects, &self.states[state as usize]) };
        let bound = self.pairs[pair as usize].bound;
        unsafe { self.bind(bound) };
        let mut at = start;
        while at < end {
            let draw = self.draws[self.order[at] as usize];
            if draw.op.is_null() {
                let mut last = at + 1;
                while last < end && self.draws[self.order[last] as usize].op.is_null() {
                    last += 1;
                }
                unsafe { self.meshes(at, last) };
                at = last;
                continue;
            }
            let kept = std::mem::replace(&mut self.push, self.pushes[self.order[at] as usize]);
            unsafe {
                self.sync_push();
                self.sync_tag(draw.mesh.tag);
                ((*draw.op).play)(draw.op, self.cmd);
            }
            self.push = kept;
            at += 1;
        }
    }

    unsafe fn meshes(&mut self, start: usize, end: usize) {
        self.batch.clear();
        self.words.clear();
        let mut was = &self.pushed;
        for &index in &self.order[start..end] {
            let push = &self.pushes[index as usize];
            let turn = (differs(&push.words, &was.words) as u64 | !was.known) & push.known;
            let mut mesh = self.draws[index as usize].mesh;
            (mesh.offset, mesh.size) = (0, 0);
            if turn != 0 {
                let (first, count) = span(turn);
                self.words.extend_from_slice(&push.words[first..first + count]);
                (mesh.offset, mesh.size) = (4 * first as u16, 4 * count as u16);
            }
            self.batch.push(mesh);
            was = push;
        }
        self.pushed = *was;
        unsafe { draw_mesh_batch::real()(self.cmd, self.batch.len() as u32, self.batch.as_ptr(), self.words.as_ptr()) };
    }

    unsafe fn bind(&mut self, bound: Bound) {
        if self.driver == bound {
            return;
        }
        let (mut stages, mut shaders, mut count) = ([0; 8], [0; 8], 0);
        for at in (0..8).filter(|&at| bound.known >> at & 1 != 0) {
            if self.driver.known >> at & 1 == 0 || self.driver.stages[at] != bound.stages[at] {
                stages[count] = 1 << at;
                shaders[count] = bound.stages[at];
                self.driver.known |= 1 << at;
                self.driver.stages[at] = bound.stages[at];
                count += 1;
            }
        }
        if count != 0 {
            unsafe { bind_shaders::real()(self.cmd, count as u32, stages.as_ptr(), shaders.as_ptr()) };
        }
    }
}

unsafe fn apply(cmd: VkCommandBuffer, out: &mut State, rects: &[(bool, u32, *const u8)], want: &State) {
    let mut turn = (differs(&out.words, &want.words) | !out.known) & want.known;
    if turn == 0 {
        return;
    }
    let w = &want.words;
    while turn != 0 {
        let at = turn.trailing_zeros() as usize;
        let value = w[at];
        let float = |i: usize| f32::from_bits(w[at + i]);
        let mut span = 1;
        unsafe {
            match at {
                TEST => set_depth_test::real()(cmd, value),
                WRITE => set_depth_write::real()(cmd, value),
                COMPARE => set_depth_compare::real()(cmd, value),
                STENCIL => set_stencil_test::real()(cmd, value),
                BIAS_ON => set_depth_bias_enable::real()(cmd, value),
                POLYGON => set_polygon_mode::real()(cmd, value),
                CLAMP => set_depth_clamp::real()(cmd, value),
                CLIP => set_depth_clip::real()(cmd, value),
                CONSERVATIVE => set_conservative::real()(cmd, value),
                COVERAGE => set_alpha_to_coverage::real()(cmd, value),
                ONE => set_alpha_to_one::real()(cmd, value),
                LOGIC_ON => set_logic_enable::real()(cmd, value),
                LOGIC => set_logic_op::real()(cmd, value),
                SAMPLES => set_samples::real()(cmd, value),
                DISCARD => set_discard::real()(cmd, value),
                TOPOLOGY => set_topology::real()(cmd, value),
                RESTART => set_restart::real()(cmd, value),
                CULL => set_cull_mode::real()(cmd, value),
                FRONT => set_front_face::real()(cmd, value),
                LINE => set_line_width::real()(cmd, float(0)),
                BOUNDS_ON => set_depth_bounds_test::real()(cmd, value),
                VERTEX => set_vertex_input::real()(cmd, 0, null(), 0, null()),
                VIEWS => {
                    let (_, count, views) = rects[value as usize];
                    set_viewports::real()(cmd, count, views.cast());
                }
                SCISSORS => {
                    let (_, count, rects) = rects[value as usize];
                    set_scissors::real()(cmd, count, rects.cast());
                }
                OPS..READ => {
                    let face = (at - OPS) / 4;
                    let from = OPS + 4 * face;
                    span = from + 4 - at;
                    set_stencil_op::real()(cmd, 1 << face, w[from], w[from + 1], w[from + 2], w[from + 3]);
                }
                READ..BIAS => {
                    let pair = (at - READ) & !1;
                    let both = at & 1 == 0 && turn >> (at + 1) & 1 != 0 && w[at + 1] == value;
                    let faces = if both { 3 } else { 1 << ((at - READ) & 1) };
                    span = 1 + usize::from(both);
                    match READ + pair {
                        READ => set_stencil_compare::real()(cmd, faces, value),
                        STAMP => set_stencil_write::real()(cmd, faces, value),
                        _ => set_stencil_reference::real()(cmd, faces, value),
                    }
                }
                BIAS..MASK => {
                    span = MASK - at;
                    let [constant, clamp, slope] = [0, 1, 2].map(|i| f32::from_bits(w[BIAS + i]));
                    set_depth_bias::real()(cmd, constant, clamp, slope);
                }
                MASK..BOUNDS => {
                    span = BOUNDS - at;
                    set_sample_mask::real()(cmd, w[MASK], &w[MASK + 1]);
                }
                BOUNDS..CONSTANTS => {
                    span = CONSTANTS - at;
                    set_depth_bounds::real()(cmd, f32::from_bits(w[BOUNDS]), f32::from_bits(w[BOUNDS + 1]));
                }
                CONSTANTS..QUAD => {
                    span = QUAD - at;
                    let constants = [0, 1, 2, 3].map(|i| f32::from_bits(w[CONSTANTS + i]));
                    set_blend_constants::real()(cmd, &constants);
                }
                QUAD..INDEX => {
                    span = INDEX - at;
                    set_quad_mask::real()(cmd, u64::from(w[QUAD + 1]) << 32 | u64::from(w[QUAD]));
                }
                INDEX..BLEND => {
                    span = BLEND - at;
                    let w = &w[INDEX..BLEND];
                    let info = VkBindIndexBuffer3Info {
                        sType: w[6],
                        pNext: null(),
                        range: VkDeviceAddressRange {
                            address: u64::from(w[1]) << 32 | u64::from(w[0]),
                            size: u64::from(w[3]) << 32 | u64::from(w[2]),
                        },
                        flags: w[4],
                        indexType: w[5],
                    };
                    bind_index::real()(cmd, &info);
                }
                BLEND..EQUATION => {
                    let from = if at < CHANNELS { BLEND } else { CHANNELS };
                    span = ((turn >> at).trailing_ones() as usize).min(from + 8 - at);
                    let set = if from == BLEND { set_blend_enable::real() } else { set_write_mask::real() };
                    set(cmd, (at - from) as u32, span as u32, &w[at]);
                }
                RATE.. => {
                    let size = VkExtent2D { width: value & 0xffff, height: value >> 16 };
                    set_fragment_shading_rate::real()(cmd, &size, &KEEP_RATE);
                }
                EQUATION.. => {
                    let first = (at - EQUATION) / 6;
                    let six = |target: usize| target < 8 && turn >> (EQUATION + 6 * target) & 63 != 0;
                    let last = (first..8).take_while(|&target| six(target)).last().unwrap_or(first);
                    span = EQUATION + 6 * (last + 1) - at;
                    set_blend_equation::real()(cmd, first as u32, (last - first + 1) as u32, w[EQUATION + 6 * first..].as_ptr().cast());
                }
            }
        }
        out.words[at..at + span].copy_from_slice(&w[at..at + span]);
        turn &= !(bits(0, span) << at);
    }
    out.known |= want.known;
}

unsafe fn opens(mut op: *const Head) -> bool {
    while let Some(head) = unsafe { op.as_ref() } {
        match head.kind {
            Kind::begin_rendering => return true,
            Kind::tag | Kind::plan | Kind::rows | Kind::targets | Kind::push_constants | Kind::bind_shaders => op = head.next,
            _ => return false,
        }
    }
    false
}

const LAZY: u128 = bits(INDEX, 7) | bits(TOPOLOGY, 1) | bits(RESTART, 1) | bits(VERTEX, 1);

#[inline(always)]
fn span(turn: u64) -> (usize, usize) {
    let first = turn.trailing_zeros() as usize;
    (first, 64 - turn.leading_zeros() as usize - first)
}

fn keep(all: &mut Vec<State>, keys: &mut Vec<u64>, table: &mut Table, value: &State, key: u64) -> u32 {
    if let Some(at) = table.find(key, |i| all[i] == *value) {
        return at as u32;
    }
    all.push(*value);
    keys.push(key);
    table.add(key, all.len() - 1, |i| keys[i]);
    all.len() as u32 - 1
}
