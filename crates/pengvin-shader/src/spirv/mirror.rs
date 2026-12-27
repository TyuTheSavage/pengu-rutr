use std::collections::{BTreeMap, HashMap, HashSet};

use smallvec::SmallVec;

use super::cfg::{Cfg, Terminator};
use super::lower::LoweringCtx;
use super::ops::*;
use crate::gfx10::{Fields, Filter, ImageOp, Instruction, Lod, Operand, effects, image_dimensions};

pub(super) mod buffers;
mod cubes;
mod lanes;
mod tags;

pub(super) use cubes::Cubes;
pub(super) use lanes::{LaneImage, open};
pub(super) use tags::{Place, Tags};

const SGPRS: usize = 128;
const NOTHING: u32 = 0;
const OTHER: u32 = 1;
const SWAPPED: u32 = 1 << 31;
const FOREIGN: u32 = u32::MAX;
const TEXTURE_SLOT: u32 = 8;
const NULL: u8 = 125;

const BASE_LEVEL: u32 = 0x0004_000c;
const LAST_LEVEL: u32 = 0x0004_0010;
const WIDTH_LOW: u32 = 0x0002_001e;

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Slot {
    pub index: u32,
    pub divergent: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Texture {
    pub start: u8,
    pub read: u8,
}

#[derive(Default)]
pub(super) struct Plan {
    pub textures: HashMap<usize, SmallVec<[Texture; 2]>>,
    pub samplers: HashMap<usize, SmallVec<[u8; 1]>>,
    pub images: HashSet<usize>,
    pub sampled: HashSet<usize>,
    pub stored: HashSet<usize>,
    pub cubes: Cubes,
    pub tags: Tags,
}

#[derive(Default)]
struct Pool {
    sets: Vec<SmallVec<[u32; 4]>>,
    ids: HashMap<SmallVec<[u32; 4]>, u32>,
    unions: HashMap<(u32, u32), u32>,
    swaps: Vec<(u32, u32)>,
    swap_ids: HashMap<(u32, u32), u32>,
}

impl Pool {
    fn new() -> Self {
        let mut pool = Self::default();
        assert_eq!(pool.id(SmallVec::new()), NOTHING);
        assert_eq!(pool.id(SmallVec::from_slice(&[FOREIGN])), OTHER);
        pool
    }

    fn id(&mut self, set: SmallVec<[u32; 4]>) -> u32 {
        *self.ids.entry(set).or_insert_with_key(|set| {
            self.sets.push(set.clone());
            self.sets.len() as u32 - 1
        })
    }

    fn set(&self, id: u32) -> &[u32] {
        if id & SWAPPED != 0 { &self.sets[OTHER as usize] } else { &self.sets[id as usize] }
    }

    fn union(&mut self, a: u32, b: u32) -> u32 {
        if a == b || b == NOTHING {
            return a;
        }
        if a == NOTHING {
            return b;
        }
        let key = (a.min(b), a.max(b));
        if let Some(&id) = self.unions.get(&key) {
            return id;
        }
        let mut set = SmallVec::from_slice(self.set(a));
        set.extend_from_slice(self.set(b));
        set.sort_unstable();
        set.dedup();
        let id = self.id(set);
        self.unions.insert(key, id);
        id
    }

    fn exclusive_or(&mut self, a: u32, b: u32) -> u32 {
        for (pair, other) in [(a, b), (b, a)] {
            if pair & SWAPPED != 0 {
                let (x, y) = self.swaps[(pair & !SWAPPED) as usize];
                if other == x {
                    return y;
                }
                if other == y {
                    return x;
                }
            }
        }
        if (a | b) & SWAPPED != 0 || a == NOTHING || b == NOTHING {
            return OTHER;
        }
        *self.swap_ids.entry((a, b)).or_insert_with(|| {
            self.swaps.push((a, b));
            SWAPPED | (self.swaps.len() as u32 - 1)
        })
    }
}

#[derive(Clone)]
struct State {
    sgprs: [u32; SGPRS],
    lanes: BTreeMap<(u8, u8), u32>,
}

impl State {
    fn join(&mut self, other: &Self, pool: &mut Pool) -> bool {
        let mut changed = false;
        for (mine, &theirs) in self.sgprs.iter_mut().zip(&other.sgprs) {
            let both = pool.union(*mine, theirs);
            changed |= both != *mine;
            *mine = both;
        }
        for (&lane, &theirs) in &other.lanes {
            let mine = self.lanes.entry(lane).or_insert(NOTHING);
            let both = pool.union(*mine, theirs);
            changed |= both != *mine;
            *mine = both;
        }
        changed
    }

    fn get(&self, op: &Operand, word: usize) -> u32 {
        scalar(op).and_then(|(code, _)| self.sgprs.get(code + word)).copied().unwrap_or(OTHER)
    }

    fn put(&mut self, at: usize, value: u32) {
        if let Some(reg) = self.sgprs.get_mut(at) {
            *reg = value;
        }
    }
}

struct Load {
    offset: usize,
    dwords: u8,
    first: Option<u32>,
}

struct Program<'a> {
    cfg: &'a Cfg,
    wave64: bool,
    loads: Vec<Load>,
    numbers: HashMap<usize, u32>,
    pool: Pool,
}

fn lane(op: &Operand) -> Option<u8> {
    match *op {
        Operand::Const(c @ 128..=191) => Some(c - 128),
        Operand::Literal(v) if v < 64 => Some(v as u8),
        _ => None,
    }
}

fn scalar(op: &Operand) -> Option<(usize, u8)> {
    match *op {
        Operand::Scalar { code, dwords } if usize::from(code) < SGPRS && code != NULL => Some((code.into(), dwords)),
        _ => None,
    }
}

fn vector_written(name: &str, fields: &Fields) -> Option<(u8, u8)> {
    let into = match fields {
        Fields::Valu(v) => v.dst,
        Fields::Flat { dst, .. } | Fields::Ds { dst, .. } => *dst,
        Fields::Buffer { data, .. } if name.contains("_load_") => *data,
        Fields::Image { data, .. } if !name.starts_with("image_store") => Some(*data),
        Fields::Vintrp { dst, .. } => Some(*dst),
        _ => None,
    };
    match into {
        Some(Operand::Vector { reg, dwords }) => Some((reg, dwords)),
        _ => None,
    }
}

impl Program<'_> {
    fn new(cfg: &Cfg, wave64: bool) -> Program<'_> {
        let mut loads = Vec::new();
        let mut numbers = HashMap::new();
        for inst in cfg.blocks.iter().flat_map(|b| &b.insts) {
            if inst.name().is_some_and(|name| name.starts_with("s_load_dword"))
                && let Fields::Smem { data: Some(Operand::Scalar { dwords, .. }), offset, .. } = inst.fields(wave64)
            {
                numbers.insert(inst.offset, loads.len() as u32);
                loads.push(Load { offset: inst.offset, dwords, first: (offset % 4 == 0).then_some((offset / 4) as u32 % TEXTURE_SLOT) });
            }
        }
        Program { cfg, wave64, loads, numbers, pool: Pool::new() }
    }

    fn step(&mut self, state: &mut State, inst: &Instruction) {
        let name = inst.name().unwrap_or("");
        let fields = inst.fields(self.wave64);
        if name.is_empty() || name.starts_with("s_movrel") {
            state.sgprs.fill(OTHER);
            return;
        }
        match (&fields, name) {
            (
                Fields::Sop { dst: Some(dst), src, .. },
                "s_mov_b32" | "s_mov_b64" | "s_cmov_b32" | "s_cmov_b64" | "s_cselect_b32" | "s_cselect_b64" | "s_xor_b32"
                | "s_xor_b64",
            ) => {
                let Some((dst, dwords)) = scalar(dst) else { return };
                let words: SmallVec<[u32; 2]> = (0..usize::from(dwords))
                    .map(|k| {
                        let a = state.get(&src[0], k);
                        if name.starts_with("s_mov") {
                            return a;
                        }
                        let b = if name.starts_with("s_cmov") { state.sgprs[(dst + k).min(SGPRS - 1)] } else { state.get(&src[1], k) };
                        if name.starts_with("s_xor") { self.pool.exclusive_or(a, b) } else { self.pool.union(a, b) }
                    })
                    .collect();
                for (k, word) in words.into_iter().enumerate() {
                    state.put(dst + k, word);
                }
                return;
            }
            (Fields::Valu(v), "v_writelane_b32") => {
                if let (Some(Operand::Vector { reg, .. }), Some(value)) = (v.dst, v.src.first()) {
                    let value = state.get(value, 0);
                    match v.src.get(1).and_then(lane) {
                        Some(at) => {
                            state.lanes.insert((reg, at), value);
                        }
                        None => {
                            for (_, held) in state.lanes.range_mut((reg, 0)..=(reg, 63)) {
                                *held = self.pool.union(*held, value);
                            }
                        }
                    }
                }
                return;
            }
            (Fields::Valu(v), "v_readlane_b32") => {
                if let (Some(dst), Some(Operand::Vector { reg, .. })) = (v.dst, v.src.first()) {
                    let value = v.src.get(1).and_then(lane).and_then(|at| state.lanes.get(&(*reg, at)).copied()).unwrap_or(OTHER);
                    if let Some((dst, _)) = scalar(&dst) {
                        state.put(dst, value);
                    }
                }
                return;
            }
            (Fields::Smem { data: Some(data), .. }, _) if self.numbers.contains_key(&inst.offset) => {
                let number = self.numbers[&inst.offset];
                if let Some((dst, dwords)) = scalar(data) {
                    for k in 0..u32::from(dwords) {
                        let word = self.pool.id(SmallVec::from_slice(&[number << 4 | k]));
                        state.put(dst + k as usize, word);
                    }
                }
                return;
            }
            _ => {}
        }
        for reg in effects::operands(&fields, name).write.regs() {
            state.put(reg, OTHER);
        }
        if let Some((reg, dwords)) = vector_written(name, &fields) {
            state.lanes.retain(|&(r, _), _| r < reg || r - reg >= dwords);
        }
    }

    fn at_entry(&mut self) -> Vec<Option<State>> {
        let entry = State { sgprs: [NOTHING; SGPRS], lanes: BTreeMap::new() };
        let program = std::cell::RefCell::new(self);
        let cfg = program.borrow().cfg;
        cfg.propagate(
            entry,
            |state, block| {
                if matches!(block.term, Terminator::Call { .. } | Terminator::IndirectJump { .. }) {
                    state.sgprs.fill(OTHER);
                    return;
                }
                for inst in &block.insts {
                    program.borrow_mut().step(state, inst);
                }
            },
            |old, new| old.join(new, &mut program.borrow_mut().pool),
        )
    }

    fn descriptors(&self, state: &State, code: u8, words: usize) -> (SmallVec<[u32; 2]>, bool) {
        let first = usize::from(code);
        let Some(regs) = state.sgprs.get(first..first + words) else {
            return (SmallVec::new(), false);
        };
        let found: SmallVec<[u32; 2]> = self
            .pool
            .set(regs[0])
            .iter()
            .copied()
            .filter(|&at| at != FOREIGN && regs.iter().enumerate().all(|(k, &reg)| self.pool.set(reg).contains(&(at + k as u32))))
            .collect();
        let sole = found.len() == 1 && regs.iter().all(|&reg| self.pool.set(reg).len() == 1);
        (found, sole)
    }

    fn whole(&self, state: &State, code: u8, found: &[u32]) -> bool {
        !found.is_empty()
            && state.sgprs.get(usize::from(code)).is_some_and(|&first| self.pool.set(first).iter().all(|at| found.contains(at)))
    }
}

#[derive(Default, Clone, Copy)]
struct Uses {
    image: bool,
    image_sole: bool,
    sampler: bool,
    sampler_sole: bool,
    buffer: bool,
    buffer_sole: bool,
    size: bool,
    stored: bool,
    read: u8,
}

struct User {
    offset: usize,
    found: SmallVec<[u32; 2]>,
    whole: bool,
}

#[derive(Default)]
struct Found {
    uses: BTreeMap<u32, Uses>,
    images: Vec<User>,
    sampled: Vec<User>,
    views: Vec<User>,
}

fn settle(users: &[User], good: &mut HashSet<u32>) -> HashSet<usize> {
    loop {
        let before = good.len();
        for user in users {
            if !user.whole || !user.found.iter().all(|at| good.contains(at)) {
                for at in &user.found {
                    good.remove(at);
                }
            }
        }
        if good.len() == before {
            break;
        }
    }
    users.iter().filter(|user| user.whole && user.found.iter().any(|at| good.contains(at))).map(|user| user.offset).collect()
}

impl Found {
    fn gather(&mut self, program: &Program<'_>, state: &State, inst: &Instruction) {
        let name = inst.name().unwrap_or("");
        let fields = inst.fields(program.wave64);
        let mut skip = effects::Sgprs::NONE;
        let mut take = |code: u8, dwords: usize| {
            for reg in usize::from(code)..usize::from(code) + dwords {
                if reg < SGPRS {
                    skip.add(reg);
                }
            }
            program.descriptors(state, code, dwords.min(4))
        };
        match &fields {
            Fields::Image { op, rsrc: Operand::Scalar { code, .. }, sampler, r128, .. } if !name.starts_with("image_bvh") => {
                let (found, sole) = take(*code, if *r128 { 4 } else { 8 });
                if !program.cfg.lane_images.contains_key(&inst.offset) {
                    let whole = program.whole(state, *code, &found);
                    for &at in &found {
                        let uses = self.uses.entry(at).or_default();
                        uses.image = true;
                        uses.image_sole |= sole;
                        uses.stored |= matches!(op, ImageOp::Store { .. } | ImageOp::Atomic);
                    }
                    self.images.push(User { offset: inst.offset, found, whole });
                }
                if let Some(Operand::Scalar { code, .. }) = sampler {
                    let (found, sole) = take(*code, 4);
                    let whole = program.whole(state, *code, &found);
                    for &at in &found {
                        let uses = self.uses.entry(at).or_default();
                        uses.sampler = true;
                        uses.sampler_sole |= sole;
                    }
                    self.sampled.push(User { offset: inst.offset, found, whole });
                }
            }
            Fields::Image { rsrc: Operand::Scalar { code, .. }, .. } | Fields::Buffer { rsrc: Operand::Scalar { code, .. }, .. } => {
                let (found, sole) = take(*code, 4);
                if name.contains("_format_") {
                    let whole = program.whole(state, *code, &found);
                    self.views.push(User { offset: inst.offset, found: found.clone(), whole });
                }
                self.buffers(&found, sole);
            }
            Fields::Smem { base: Operand::Scalar { code, .. }, .. } if name.starts_with("s_buffer_") => {
                let (found, sole) = take(*code, 4);
                self.buffers(&found, sole);
            }
            Fields::Sop { src, .. } if name == "s_bfe_u32" => {
                if let [Operand::Scalar { code, .. }, Operand::Literal(field)] = src.as_slice() {
                    let word = match *field {
                        BASE_LEVEL | LAST_LEVEL => 3,
                        WIDTH_LOW => 1,
                        _ => 0,
                    };
                    if word != 0 {
                        for &at in program.pool.set(state.sgprs[usize::from(*code) & (SGPRS - 1)]) {
                            if at != FOREIGN && at & 15 >= word {
                                self.uses.entry(at - word).or_default().size = true;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        if carries(name) {
            return;
        }
        for reg in effects::operands(&fields, name).read.minus(skip).regs() {
            for &at in program.pool.set(state.sgprs[reg]) {
                if at != FOREIGN {
                    self.uses.entry(at).or_default().read = 1;
                }
            }
        }
    }

    fn buffers(&mut self, found: &[u32], sole: bool) {
        for &at in found {
            let uses = self.uses.entry(at).or_default();
            uses.buffer = true;
            uses.buffer_sole |= sole;
        }
    }

    fn plan(&self, program: &Program<'_>) -> Plan {
        let mut plan = Plan::default();
        let mut textures = HashSet::new();
        let mut samplers = HashSet::new();
        for (&at, uses) in &self.uses {
            let load = &program.loads[(at >> 4) as usize];
            let start = at & 15;
            let left = u32::from(load.dwords) - start;
            let whole = load.first.is_some_and(|first| (first + start) % TEXTURE_SLOT == 0);
            if whole && uses.image && left >= TEXTURE_SLOT && (uses.image_sole || !uses.buffer_sole) {
                textures.insert(at);
            } else if uses.sampler && left >= 4 && start % 4 == 0 && load.first.is_some() && (uses.sampler_sole || !uses.buffer_sole) {
                samplers.insert(at);
            }
        }
        plan.images = settle(&self.images, &mut textures);
        plan.sampled = settle(&self.sampled, &mut samplers);
        for (&at, uses) in &self.uses {
            let load = &program.loads[(at >> 4) as usize];
            let start = at & 15;
            let left = u32::from(load.dwords) - start;
            let whole = load.first.is_some_and(|first| (first + start) % TEXTURE_SLOT == 0);
            if textures.contains(&at) || whole && uses.size && !uses.image && left >= 4 && !uses.buffer {
                let read = (1..left.min(TEXTURE_SLOT)).filter(|k| self.uses.get(&(at + k)).is_some_and(|u| u.read != 0)).fold(0, |all, k| all | 1 << k);
                plan.textures.entry(load.offset).or_default().push(Texture { start: start as u8, read });
            } else if samplers.contains(&at) {
                plan.samplers.entry(load.offset).or_default().push(start as u8);
            }
        }
        plan.stored = self
            .images
            .iter()
            .filter(|user| user.found.iter().any(|at| self.uses[at].stored))
            .map(|user| user.offset)
            .collect();
        plan
    }
}

fn carries(name: &str) -> bool {
    matches!(
        name,
        "s_mov_b32"
            | "s_mov_b64"
            | "s_cmov_b32"
            | "s_cmov_b64"
            | "s_cselect_b32"
            | "s_cselect_b64"
            | "s_xor_b32"
            | "s_xor_b64"
            | "v_writelane_b32"
    )
}

fn found<'a>(cfg: &'a Cfg, wave64: bool, views: bool) -> Option<(Program<'a>, Found, Vec<Option<State>>)> {
    let images = cfg.blocks.iter().flat_map(|b| &b.insts).any(|inst| {
        inst.encoding == crate::gfx10::Encoding::Mimg
            || views && inst.name().is_some_and(|name| name.contains("buffer_") && name.contains("_format_"))
            || inst.name() == Some("s_bfe_u32")
                && matches!(inst.fields(wave64), Fields::Sop { ref src, .. } if matches!(src[..], [_, Operand::Literal(BASE_LEVEL | LAST_LEVEL)]))
    });
    if !images || cfg.blocks.is_empty() {
        return None;
    }
    let mut program = Program::new(cfg, wave64);
    let entries = program.at_entry();
    let mut found = Found::default();
    for (block, entry) in cfg.blocks.iter().zip(&entries) {
        let Some(mut state) = entry.clone() else { continue };
        for inst in &block.insts {
            found.gather(&program, &state, inst);
            program.step(&mut state, inst);
        }
    }
    Some((program, found, entries))
}

pub(super) fn plan(cfg: &Cfg, wave64: bool, views: bool) -> Plan {
    let Some((mut program, found, entries)) = found(cfg, wave64, views) else {
        return Plan::default();
    };
    let plan = found.plan(&program);
    let tags = if views { tags::find(&mut program, &entries, &found.views) } else { Tags::default() };
    Plan { cubes: cubes::find(cfg, wave64), tags, ..plan }
}

#[doc(hidden)]
pub fn census(code: &[u8], wave64: bool) -> Result<Vec<String>, super::SpirvError> {
    let mut cfg = std::borrow::Cow::Owned(Cfg::build(code, wave64, 0)?);
    let mut out: Vec<String> = lanes::find(&cfg, wave64).iter().map(|opened| lanes::describe(&cfg, opened)).collect();
    open(&mut cfg, wave64);
    let Some((mut program, found, entries)) = found(&cfg, wave64, true) else {
        return Ok(out);
    };
    for block in &cfg.blocks {
        let name = |k: usize| block.insts.iter().filter(|i| i.name() != Some("s_waitcnt")).nth(k).and_then(|i| i.name()).unwrap_or("");
        if name(0).starts_with("v_readfirstlane")
            && name(1).starts_with("v_cmpx_eq")
            && block.insts.iter().any(|i| i.encoding == crate::gfx10::Encoding::Mimg)
        {
            out.push(format!("waterfall KEPT {:x}", block.offset));
        }
    }
    let tags = tags::find(&mut program, &entries, &found.views);
    for view in &found.views {
        out.push(if tags.views.contains(&view.offset) { "view ok".into() } else { format!("view MISSED {:x}", view.offset) });
    }
    let plan = Plan { cubes: cubes::find(&cfg, wave64), ..found.plan(&program) };
    let literal = super::execflow::samplers::<108>(&cfg, wave64);
    for inst in cfg.blocks.iter().flat_map(|b| &b.insts) {
        let Fields::Image { sampler, dim, .. } = inst.fields(wave64) else { continue };
        if inst.name().is_some_and(|name| name.starts_with("image_bvh")) {
            continue;
        }
        let kind = |yes: bool, what: &str| if yes { format!("{what} ok") } else { format!("{what} MISSED") };
        let lane = cfg.lane_images.contains_key(&inst.offset);
        out.push(if lane { "image lane".into() } else { kind(plan.images.contains(&inst.offset), "image") });
        if !lane && !plan.images.contains(&inst.offset) {
            out.push(format!("lost {:x} {}", inst.offset, inst.text(wave64)));
        }
        if sampler.is_some() {
            out.push(match literal.get(&inst.offset) {
                Some(super::execflow::Sampler::Fixed(_)) => "sampler literal".into(),
                _ if plan.sampled.contains(&inst.offset) => "sampler heap".into(),
                Some(super::execflow::Sampler::Inline) => "sampler inline".into(),
                None => format!("sampler MISSED {:x} {}", inst.offset, inst.text(wave64)),
            });
        }
        if dim == 3 {
            out.push(kind(plan.cubes.images.contains_key(&inst.offset), "cube"));
        }
    }
    for (&at, uses) in &found.uses {
        let load = &program.loads[(at >> 4) as usize];
        if (uses.image || uses.size) && uses.buffer {
            out.push(format!(
                "both image_sole={} buffer_sole={} size={} dwords={}",
                uses.image_sole, uses.buffer_sole, uses.size, load.dwords
            ));
        }
    }
    for texture in plan.textures.values().flatten() {
        out.push(format!("read {:08b}", texture.read));
    }
    Ok(out)
}

impl LoweringCtx<'_> {
    pub(super) fn heap_index(&mut self, parts: &[u32], bytes: i64, slot: u32) -> u32 {
        let ty = self.b.ty_u32();
        let shift = self.b.const_u32(slot.trailing_zeros());
        let zero = self.b.const_u32(0);
        let whole = bytes % i64::from(slot) == 0;
        let mut sum: Option<u32> = None;
        let more = if whole { bytes >> slot.trailing_zeros() } else { bytes };
        for &part in parts.iter().filter(|&&part| part != zero) {
            let part = if whole { self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, ty, &[part, shift]) } else { part };
            sum = Some(match sum {
                Some(sum) => self.b.emit_res(OP_I_ADD, ty, &[sum, part]),
                None => part,
            });
        }
        let more = self.b.const_u32(more as u32);
        let sum = match sum {
            Some(sum) if more != zero => self.b.emit_res(OP_I_ADD, ty, &[sum, more]),
            Some(sum) => sum,
            None => more,
        };
        if whole { sum } else { self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, ty, &[sum, shift]) }
    }

    pub(super) fn read_table(&mut self, base: &Operand) -> u32 {
        match *base {
            Operand::Scalar { code, .. } => self.read_sgpr(code),
            _ => self.read_op_u32(base),
        }
    }

    pub(super) fn mirrored_load(&self, offset: usize) -> bool {
        self.mirror.textures.contains_key(&offset) || self.mirror.samplers.contains_key(&offset)
    }

    pub(super) fn mirrored_words(&mut self, site: usize, parts: &[u32], bytes: i64, address: u32, dwords: u8, subtracted_from: Option<u32>) -> Vec<u32> {
        let zero = self.b.const_u32(0);
        let u64_ty = self.b.ty_u64();
        let mut words = vec![zero; usize::from(dwords)];
        let mut taken = vec![false; usize::from(dwords)];
        let at = |ctx: &mut Self, word: usize| {
            let more = ctx.b.const_u64(4 * word as u64);
            if word == 0 { address } else { ctx.b.emit_res(OP_I_ADD, u64_ty, &[address, more]) }
        };
        for texture in self.mirror.textures.get(&site).cloned().unwrap_or_default() {
            let first = usize::from(texture.start);
            let end = (first + TEXTURE_SLOT as usize).min(words.len());
            words[first] = self.heap_index(parts, bytes + 4 * first as i64, 4 * TEXTURE_SLOT);
            taken[first..end].fill(true);
            if texture.read != 0 {
                let header = at(self, first + 4);
                let header = self.load_words(header, 4, true);
                let console = self.console_words([header[0], header[1], header[3]]);
                for (k, word) in console.into_iter().enumerate().filter(|(k, _)| first + 1 + k < end) {
                    words[first + 1 + k] = word;
                }
            }
        }
        for start in self.mirror.samplers.get(&site).cloned().unwrap_or_default() {
            let first = usize::from(start);
            words[first] = self.heap_index(parts, bytes + 4 * first as i64, 16);
            let kept = at(self, first + 1);
            let kept = self.load_words(kept, 3, true);
            words[first + 1..first + 4].copy_from_slice(&kept);
            taken[first..first + 4].fill(true);
        }
        let mut k = 0;
        while k < words.len() {
            if taken[k] {
                k += 1;
                continue;
            }
            let end = (k..words.len()).find(|&j| taken[j]).unwrap_or(words.len());
            let start = at(self, k);
            let loaded = self.direct_scalar_words(start, end - k, subtracted_from);
            words[k..end].copy_from_slice(&loaded);
            k = end;
        }
        words
    }

    pub(super) fn heap_header_word(&mut self, index: u32, word: u32) -> u32 {
        let ty = self.b.ty_u64();
        let index = self.b.emit_res(OP_U_CONVERT, ty, &[index]);
        let five = self.b.const_u32(5);
        let slot = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, ty, &[index, five]);
        let more = self.b.const_u64(u64::from(4 * word));
        let at = self.b.emit_res(OP_I_ADD, ty, &[slot, more]);
        self.load_words(at, 1, true)[0]
    }

    pub(super) fn keep_direction(&mut self, site: usize, direction: [u32; 3]) {
        let Some(&group) = self.mirror.cubes.faces.get(&site) else { return };
        for (var, value) in self.direction_vars(group).into_iter().zip(direction) {
            self.b.store(var, value);
        }
    }

    pub(super) fn kept_direction(&mut self, site: usize) -> Option<[u32; 3]> {
        let group = *self.mirror.cubes.images.get(&site)?;
        let ty = self.b.ty_f32();
        Some(self.direction_vars(group).map(|var| self.b.load(ty, var)))
    }

    fn direction_vars(&mut self, group: u16) -> [u32; 3] {
        if let Some(&vars) = self.cube_vars.get(&group) {
            return vars;
        }
        let ty = self.b.ty_f32();
        let zero = self.b.const_f32(0.0);
        let vars = [0; 3].map(|_| self.b.local_var_init(ty, zero));
        self.cube_vars.insert(group, vars);
        vars
    }

    fn console_words(&mut self, [size, more, levels]: [u32; 3]) -> [u32; 4] {
        let ty = self.b.ty_u32();
        let field = |ctx: &mut Self, word: u32, from: u32, bits: u32, to: u32| {
            let (from, bits, to) = (ctx.b.const_u32(from), ctx.b.const_u32(bits), ctx.b.const_u32(to));
            let value = ctx.b.emit_res(OP_BITFIELD_U_EXTRACT, ty, &[word, from, bits]);
            ctx.b.emit_res(OP_SHIFT_LEFT_LOGICAL, ty, &[value, to])
        };
        let both = |ctx: &mut Self, a: u32, b: u32| ctx.b.emit_res(OP_BITWISE_OR, ty, &[a, b]);
        let narrow = field(self, size, 0, 2, 30);
        let present = field(self, size, 17, 1, 0);
        let one = both(self, narrow, present);
        let wide = field(self, size, 2, 12, 0);
        let high = field(self, more, 0, 14, 14);
        let two = both(self, wide, high);
        let three = field(self, levels, 0, 8, 12);
        let four = field(self, more, 17, 15, 0);
        [one, two, three, four]
    }
}

pub(super) fn coordinates(op: ImageOp, dim: u8) -> Option<usize> {
    let ImageOp::Sample(Filter { offset, shadow, lod, .. }) = op else { return None };
    let (_, grads) = image_dimensions(dim);
    let gradients = if lod == Lod::Gradients { 2 * grads } else { 0 };
    Some(usize::from(offset) + usize::from(shadow) + usize::from(lod == Lod::Bias) + gradients)
}
