use std::sync::atomic::AtomicU64;

use pengvin_core::cuts::Cut;

use super::*;

static MESHES: Cut = Cut::new(65);
static WORK: Cut = Cut::new(66);
static CODE: Cut = Cut::new(67);

pub const ENTITY: u32 = 2;
pub const MATERIAL: u32 = 4;
const ROW: u32 = 1;
const TITLE: u32 = 0;
const TABLE: u32 = 1 << 30;
const MESH: u32 = 3 << 30;

const LEAST: u64 = 4 << 20;
const FEW: usize = 4;
const STEP: usize = 64;
const LEAD: u32 = 8;
const PLACES: usize = 1024;
const KEPT: u32 = 6;

pub(super) const SOME: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Slots {
    pub word: u8,
    pub first: u16,
    pub mask: [u32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Mesh {
    pub own: [u32; 2],
    pub side: u32,
    pub how: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Plan {
    pub mesh: Option<Mesh>,
    pub tables: Vec<Slots>,
}

#[derive(Clone, Copy)]
pub struct Rows {
    pub words: u64,
    pub groups: u64,
    pub count: u32,
    pub plan: &'static Plan,
}

#[repr(C)]
pub(crate) struct Order {
    kernel: VkShaderEXT,
    end: u64,
    entries: *const [u32; 16],
    shaders: *const VkShaderEXT,
    entry_count: u32,
    shader_count: u32,
}

pub(crate) type CmdWarm = unsafe extern "system" fn(VkCommandBuffer, *const Order);

static REAL: AtomicUsize = AtomicUsize::new(0);
static KERNEL: AtomicU64 = AtomicU64::new(0);

pub(crate) fn install(warm: CmdWarm) {
    REAL.store(warm as *const () as usize, Ordering::Release);
    MESHES.register("warm-meshes");
    WORK.register("warm-dispatches");
    CODE.register("warm-code");
}

pub fn can() -> bool {
    REAL.load(Ordering::Acquire) != 0
}

pub fn with(kernel: VkShaderEXT) {
    KERNEL.store(kernel, Ordering::Release);
}

#[inline]
pub fn wanted() -> bool {
    KERNEL.load(Ordering::Acquire) != 0 && (MESHES.on() || WORK.on() || CODE.on())
}

#[derive(Clone, Copy)]
pub(super) struct Set {
    pub(super) graphics: bool,
    pub(super) plan: Option<&'static Plan>,
}

pub(super) unsafe fn nothing(_: *const Head, _: VkCommandBuffer) {}

#[inline]
pub fn plan(cmd: VkCommandBuffer, graphics: bool, plan: impl FnOnce() -> Option<&'static Plan>) {
    let source = if graphics { &MESHES } else { &WORK };
    if !source.on() || KERNEL.load(Ordering::Acquire) == 0 {
        return;
    }
    let On::Tape(tape) = on(cmd) else { return };
    let ink = tape.ink();
    let plan = plan();
    let held = &mut ink.plans[usize::from(graphics)];
    let address = |plan: Option<&'static Plan>| plan.map_or(null(), std::ptr::from_ref);
    if address(*held) != address(plan) {
        *held = plan;
        ink.lay(Kind::plan, nothing, Set { graphics, plan });
    }
}

#[inline]
pub fn rows(cmd: VkCommandBuffer, rows: Rows) {
    if let On::Tape(tape) = on(cmd) {
        tape.ink().lay(Kind::rows, nothing, rows);
    }
}

#[derive(Clone, Copy)]
struct Ahead {
    at: *const Head,
    trip: *const Head,
    words: [u32; 32],
    plan: Option<&'static Plan>,
    shader: VkShaderEXT,
}

pub(super) struct Warmer {
    pub(super) meshes: bool,
    mesh_data: bool,
    work_data: bool,
    code: bool,
    warm: Option<(CmdWarm, VkShaderEXT)>,
    entries: Vec<[u32; 16]>,
    pieces: usize,
    codes: Vec<VkShaderEXT>,
    known: Box<[(u64, u32); PLACES]>,
    turn: u32,
    ahead: Ahead,
}

impl Warmer {
    pub(super) fn new() -> Self {
        Self {
            meshes: false,
            mesh_data: false,
            work_data: false,
            code: false,
            warm: None,
            entries: Vec::new(),
            pieces: 0,
            codes: Vec::new(),
            known: Box::new([(0, 0); PLACES]),
            turn: 0,
            ahead: Ahead {
                at: null(),
                trip: null(),
                words: [0; 32],
                plan: None,
                shader: 0,
            },
        }
    }

    pub(super) fn start(&mut self, first: *const Head, works: u32) {
        let (warm, kernel) = (REAL.load(Ordering::Acquire), KERNEL.load(Ordering::Acquire));
        self.warm = (!first.is_null() && warm != 0 && kernel != 0).then(|| (unsafe { std::mem::transmute::<usize, CmdWarm>(warm) }, kernel));
        self.mesh_data = self.warm.is_some() && MESHES.on();
        self.work_data = self.warm.is_some() && WORK.on();
        self.code = self.warm.is_some() && CODE.on();
        self.meshes = self.mesh_data || self.code;
        self.entries.clear();
        self.codes.clear();
        self.pieces = 0;
        self.turn = self.turn.wrapping_add(2 * KEPT);
        if self.turn < 2 * KEPT {
            self.known.fill((0, 0));
        }
        let start = if (self.work_data || self.code) && works >= FEW as u32 { first } else { null() };
        self.ahead = Ahead {
            at: start,
            trip: start,
            words: [0; 32],
            plan: None,
            shader: 0,
        };
    }

    #[inline]
    fn knows(&mut self, key: u64) -> bool {
        let place = &mut self.known[(key.wrapping_mul(0x9fb2_1c65_1e98_df25) >> 54) as usize];
        if place.0 == key && self.turn.wrapping_sub(place.1) < KEPT {
            return true;
        }
        *place = (key, self.turn);
        false
    }

    #[inline]
    fn piece(&mut self, words: [u32; 4]) {
        if self.pieces & 3 == 0 {
            self.pieces = 4 * self.entries.len();
            self.entries.push([0; 16]);
        }
        let at = 4 * (self.pieces & 3);
        self.entries[self.pieces / 4][at..at + 4].copy_from_slice(&words);
        self.pieces += 1;
    }

    #[inline]
    fn range(&mut self, at: u64, bytes: u32) {
        if at >= LEAST && !self.knows(at) {
            self.piece([at as u32, (at >> 32) as u32, bytes, TITLE]);
        }
    }

    #[inline]
    fn tables(&mut self, plan: &Plan, words: &[u32], known: u64) {
        for slots in &plan.tables {
            let Some(&table) = words.get(usize::from(slots.word)).filter(|_| known >> slots.word & 1 != 0) else {
                continue;
            };
            let at = table.wrapping_add(32 * u32::from(slots.first));
            let key = u64::from(at) << 32 | u64::from(slots.mask[0] ^ slots.mask[1].rotate_left(13));
            if u64::from(table) >= LEAST && !self.knows(key) {
                self.piece([at, slots.mask[0], slots.mask[1], TABLE]);
            }
        }
    }

    #[inline]
    fn shader(&mut self, shader: VkShaderEXT) {
        if self.code && shader != 0 && !self.knows(shader) {
            self.codes.push(shader);
        }
    }

    pub(super) fn draw(&mut self, plan: Option<&'static Plan>, stages: [VkShaderEXT; 2], push: &order::Push, arguments: u64, groups: u32) {
        stages.into_iter().for_each(|shader| self.shader(shader));
        let Some(plan) = plan.filter(|_| self.mesh_data) else { return };
        let words = &push.words;
        self.tables(plan, words, push.known);
        if let Some(mesh) = plan.mesh.filter(|_| push.known >> 8 & 255 == 255) {
            let mut entry = [0; 16];
            (entry[0], entry[1], entry[2]) = (mesh.own[0], mesh.own[1], mesh.side);
            entry[4..12].copy_from_slice(&words[8..16]);
            (entry[12], entry[13], entry[14]) = (arguments as u32, (arguments >> 32) as u32, groups);
            entry[15] = MESH | mesh.how;
            self.entries.push(entry);
        }
    }

    pub(super) fn rows(&mut self, rows: &Rows, stages: [VkShaderEXT; 2]) {
        stages.into_iter().for_each(|shader| self.shader(shader));
        let Some(mesh) = rows.plan.mesh.filter(|_| self.mesh_data) else { return };
        for row in 0..u64::from(rows.count.min(STEP as u32)) {
            let (words, groups) = (rows.words + 64 * row, rows.groups + 16 * row);
            let mut entry = [0; 16];
            (entry[0], entry[1], entry[2]) = (mesh.own[0], mesh.own[1], mesh.side);
            (entry[4], entry[5]) = (words as u32, (words >> 32) as u32);
            (entry[6], entry[7]) = (groups as u32, (groups >> 32) as u32);
            entry[15] = MESH | mesh.how | ROW;
            self.entries.push(entry);
        }
    }

    #[inline]
    pub(super) fn full(&self) -> bool {
        self.entries.len() >= STEP || self.codes.len() >= STEP
    }

    pub(super) fn send(&mut self, cmd: VkCommandBuffer) {
        if let Some((warm, kernel)) = self.warm
            && self.entries.len() + self.codes.len() >= FEW
        {
            let order = Order {
                kernel,
                end: crate::vk::arena::SPAN,
                entries: self.entries.as_ptr(),
                shaders: self.codes.as_ptr(),
                entry_count: self.entries.len() as u32,
                shader_count: self.codes.len() as u32,
            };
            unsafe { warm(cmd, &order) };
            pengvin_probe::count!("vk: tape: commands whose memory is read ahead", self.entries.len() as u64);
            pengvin_probe::count!("vk: tape: shaders whose code is read ahead", self.codes.len() as u64);
        }
        self.entries.clear();
        self.codes.clear();
        self.pieces = 0;
        self.turn = self.turn.wrapping_add(1);
    }

    #[inline(always)]
    pub(super) fn ready(&self, op: *const Head) -> bool {
        op == self.ahead.trip
    }

    #[cold]
    #[inline(never)]
    pub(super) unsafe fn look(&mut self, now: *const Head, cmd: VkCommandBuffer) {
        loop {
            let from = self.ahead.at;
            self.ahead.trip = from;
            let mut found = 0;
            while found < LEAD
                && let Some(head) = unsafe { self.ahead.at.as_ref() }
            {
                found += u32::from(unsafe { self.heed(self.ahead.at, head) });
                self.ahead.at = head.next;
            }
            self.send(cmd);
            if self.ahead.at.is_null() {
                self.ahead.trip = null();
                return;
            }
            if from != now {
                return;
            }
        }
    }

    unsafe fn heed(&mut self, op: *const Head, head: &Head) -> bool {
        let arguments = match head.kind {
            Kind::push_constants if self.work_data => {
                let a = args!(op, push_constants);
                if a.stages & VK_SHADER_STAGE_COMPUTE_BIT == 0 {
                    return false;
                }
                let (at, count) = (a.offset as usize / 4, a.size as usize / 4);
                if at < 32 {
                    let words = unsafe { slice(a.values.cast::<u32>(), count.min(32 - at)) };
                    self.ahead.words[at..at + words.len()].copy_from_slice(words);
                }
                return false;
            }
            Kind::bind_shaders => {
                let a = args!(op, bind_shaders);
                if a.count == 1 && unsafe { *a.stages } == VK_SHADER_STAGE_COMPUTE_BIT {
                    self.ahead.shader = if a.shaders.is_null() { 0 } else { unsafe { *a.shaders } };
                }
                return false;
            }
            Kind::bind_pipeline if args!(op, bind_pipeline).point == VK_PIPELINE_BIND_POINT_COMPUTE => {
                self.ahead.shader = 0;
                self.ahead.plan = None;
                return false;
            }
            Kind::plan if self.work_data => {
                let set = run_of::<Set>(op);
                if !set.graphics {
                    self.ahead.plan = set.plan;
                }
                return false;
            }
            Kind::dispatch => 0,
            Kind::dispatch_indirect => unsafe { (*args!(op, dispatch_indirect).info).range.address },
            _ => return false,
        };
        self.shader(self.ahead.shader);
        if !self.work_data {
            return true;
        }
        self.range(arguments, 4);
        if let Some(plan) = self.ahead.plan {
            let words = self.ahead.words;
            self.tables(plan, &words, u64::MAX);
        }
        true
    }
}
