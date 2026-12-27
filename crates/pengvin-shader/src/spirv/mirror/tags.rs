use std::collections::{HashMap, HashSet};

use smallvec::SmallVec;

use super::{Program, SGPRS, SWAPPED, Slot, State, TEXTURE_SLOT, User, lane, scalar, settle};
use crate::gfx10::{Fields, Instruction, Operand};
use crate::spirv::lower::LoweringCtx;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::spirv) enum Place {
    Scalar(u8),
    Lane(u8, u8),
}

#[derive(Default)]
pub(in crate::spirv) struct Tags {
    pub loads: HashMap<usize, SmallVec<[(u8, u8); 2]>>,
    pub moves: HashSet<usize>,
    pub views: HashSet<usize>,
}

fn first_words(program: &Program<'_>, set: u32, good: &HashSet<u32>) -> bool {
    set & SWAPPED == 0 && program.pool.set(set).iter().any(|at| good.contains(at))
}

fn touched(program: &Program<'_>, state: &State, inst: &Instruction) -> SmallVec<[u32; 2]> {
    match (inst.fields(program.wave64), inst.name().unwrap_or("")) {
        (Fields::Sop { dst: Some(dst), .. }, _) => {
            scalar(&dst).map_or_else(SmallVec::new, |(at, dwords)| state.sgprs[at..(at + usize::from(dwords)).min(SGPRS)].into())
        }
        (Fields::Valu(v), "v_readlane_b32") => {
            v.dst.as_ref().and_then(scalar).map_or_else(SmallVec::new, |(at, _)| state.sgprs[at..at + 1].into())
        }
        (Fields::Valu(v), "v_writelane_b32") => match (v.dst, v.src.get(1).and_then(lane)) {
            (Some(Operand::Vector { reg, .. }), Some(at)) => state.lanes.get(&(reg, at)).copied().into_iter().collect(),
            _ => SmallVec::new(),
        },
        _ => SmallVec::new(),
    }
}

pub(super) fn find(program: &mut Program<'_>, entries: &[Option<State>], users: &[User]) -> Tags {
    let mut good: HashSet<u32> = users
        .iter()
        .flat_map(|user| &user.found)
        .copied()
        .filter(|&at| {
            let load = &program.loads[(at >> 4) as usize];
            load.first.is_some_and(|first| (first + (at & 15)) % TEXTURE_SLOT == 0)
        })
        .collect();
    let mut views = settle(users, &mut good);
    let mut moves = HashSet::new();
    let cfg = program.cfg;
    loop {
        moves.clear();
        let mut lost = false;
        for (block, entry) in cfg.blocks.iter().zip(entries) {
            let Some(mut state) = entry.clone() else { continue };
            for inst in &block.insts {
                program.step(&mut state, inst);
                let name = inst.name().unwrap_or("");
                let made = touched(program, &state, inst);
                if name.starts_with("s_xor") {
                    for &set in &made {
                        let inside: SmallVec<[u32; 4]> = match set & SWAPPED {
                            0 => program.pool.set(set).into(),
                            _ => {
                                let (a, b) = program.pool.swaps[(set & !SWAPPED) as usize];
                                program.pool.set(a).iter().chain(program.pool.set(b)).copied().collect()
                            }
                        };
                        for at in inside {
                            lost |= good.remove(&at);
                        }
                    }
                } else if made.iter().any(|&set| first_words(program, set, &good)) {
                    moves.insert(inst.offset);
                }
            }
        }
        if !lost {
            break;
        }
        views = settle(users, &mut good);
    }
    let mut loads: HashMap<usize, SmallVec<[(u8, u8); 2]>> = HashMap::new();
    for load in cfg.blocks.iter().flat_map(|b| &b.insts) {
        let Some(&number) = program.numbers.get(&load.offset) else { continue };
        let Fields::Smem { data: Some(data), .. } = load.fields(program.wave64) else { continue };
        let Some((into, _)) = scalar(&data) else { continue };
        for start in 0..program.loads[number as usize].dwords {
            if good.contains(&(number << 4 | u32::from(start))) {
                loads.entry(load.offset).or_default().push((start, into as u8 + start));
            }
        }
    }
    Tags { loads, moves, views }
}

impl LoweringCtx<'_> {
    #[allow(dead_code)]
    pub(in crate::spirv) fn mirror_slot(&mut self, offset: usize, rsrc: Operand) -> Option<Slot> {
        let Operand::Scalar { code, .. } = rsrc else { return None };
        if !self.mirror.tags.views.contains(&offset) {
            return None;
        }
        Some(Slot { index: self.tag(Place::Scalar(code)), divergent: self.lane_scalars })
    }

    pub(in crate::spirv) fn tag_load(&mut self, site: usize, parts: &[u32], bytes: i64) {
        for (start, into) in self.mirror.tags.loads.get(&site).cloned().unwrap_or_default() {
            let index = self.heap_index(parts, bytes + 4 * i64::from(start), 4 * TEXTURE_SLOT);
            self.set_tag(Place::Scalar(into), index);
        }
    }

    pub(in crate::spirv) fn move_tags(&mut self, inst: &Instruction) {
        if !self.mirror.tags.moves.contains(&inst.offset) {
            return;
        }
        let ty = self.b.ty_u32();
        let zero = self.b.const_u32(0);
        let name = inst.name().unwrap_or("");
        match inst.fields(self.wave64) {
            Fields::Sop { dst: Some(Operand::Scalar { code, dwords }), src, .. } => {
                let from = |ctx: &mut Self, op: &Operand, word: u8| match *op {
                    Operand::Scalar { code, .. } if usize::from(code + word) < SGPRS => ctx.tag(Place::Scalar(code + word)),
                    _ => zero,
                };
                let made: SmallVec<[u32; 2]> = (0..dwords)
                    .map(|word| {
                        let first = from(self, &src[0], word);
                        if name.starts_with("s_mov") {
                            return first;
                        }
                        let second = match src.get(1) {
                            Some(op) => from(self, op, word),
                            None => self.tag(Place::Scalar(code + word)),
                        };
                        let scc = self.read_scc();
                        self.b.select(ty, scc, first, second)
                    })
                    .collect();
                for (word, index) in made.into_iter().enumerate() {
                    self.set_tag(Place::Scalar(code + word as u8), index);
                }
            }
            Fields::Valu(v) if name == "v_writelane_b32" => {
                if let (Some(Operand::Vector { reg, .. }), Some(Operand::Scalar { code, .. }), Some(at)) =
                    (v.dst, v.src.first().copied(), v.src.get(1).and_then(lane))
                {
                    let index = self.tag(Place::Scalar(code));
                    self.set_tag(Place::Lane(reg, at), index);
                }
            }
            Fields::Valu(v) if name == "v_readlane_b32" => {
                if let (Some(Operand::Scalar { code, .. }), Some(Operand::Vector { reg, .. }), Some(at)) =
                    (v.dst, v.src.first().copied(), v.src.get(1).and_then(lane))
                {
                    let index = self.tag(Place::Lane(reg, at));
                    self.set_tag(Place::Scalar(code), index);
                }
            }
            _ => {}
        }
    }

    fn tag_var(&mut self, place: Place) -> u32 {
        if let Some(&var) = self.tag_vars.get(&place) {
            return var;
        }
        let ty = self.b.ty_u32();
        let zero = self.b.const_u32(0);
        let var = self.b.local_var_init(ty, zero);
        self.tag_vars.insert(place, var);
        var
    }

    fn tag(&mut self, place: Place) -> u32 {
        let ty = self.b.ty_u32();
        let var = self.tag_var(place);
        self.b.load(ty, var)
    }

    fn set_tag(&mut self, place: Place, index: u32) {
        let var = self.tag_var(place);
        self.b.store(var, index);
    }
}
