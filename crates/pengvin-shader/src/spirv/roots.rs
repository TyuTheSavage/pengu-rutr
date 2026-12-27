use std::collections::{BTreeMap, HashMap, HashSet};

use super::cfg::Cfg;
use super::lower::LoweringCtx;
use super::ops::*;
use super::table_cbv::{self, Binding, TableLoad, View};
use super::{Addresses, Descriptors, ShaderOptions, ShaderStage, SpirvError};
use crate::gfx10::{Cache, Fields, Instruction, NULL, Operand};
use crate::ir::builder::RootLanes;
use crate::native::ResourceType;

pub const SET: u32 = 1;
pub const SHIFTS: u32 = 60;
pub const PER_KIND: u32 = 16;
pub const BINDINGS: u32 = 2 * PER_KIND;
pub const MOST_CONSTANT_BYTES: u32 = 64 << 10;

const LOOP_BOOST: u64 = 8;
const LOOP_LEVELS: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Constants,
    Buffer { stride: u16 },
    Table { bytes: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Root {
    pub user_data: u8,
    pub binding: u8,
    pub table_dword: u32,
    pub source: Source,
}

impl Root {
    pub const fn constant(self) -> bool {
        (self.binding as u32) < PER_KIND
    }

    pub const fn grain(self) -> u32 {
        4 * self.lanes().count()
    }

    pub const fn stride(self) -> u32 {
        match self.source {
            Source::Constants => 16,
            Source::Buffer { stride } => stride as u32,
            Source::Table { .. } => 0,
        }
    }

    pub const fn shift_word(self) -> u32 {
        SHIFTS + self.binding as u32 / PER_KIND
    }

    pub const fn shift_bit(self) -> u32 {
        2 * (self.binding as u32 % PER_KIND)
    }

    const fn lanes(self) -> RootLanes {
        match self.source {
            Source::Constants | Source::Table { .. } => RootLanes::Constant,
            Source::Buffer { stride } if stride != 0 && stride.is_multiple_of(16) => RootLanes::Four,
            Source::Buffer { stride } if stride != 0 && stride.is_multiple_of(8) => RootLanes::Two,
            Source::Buffer { .. } => RootLanes::One,
        }
    }
}

const fn room(stage: ShaderStage) -> (u32, usize) {
    match stage {
        ShaderStage::Compute => (0, PER_KIND as usize),
        ShaderStage::Pixel => (PER_KIND / 2, PER_KIND as usize / 2),
        _ => (0, PER_KIND as usize / 2),
    }
}

#[derive(Default)]
pub(crate) struct Chosen {
    pub list: Vec<Root>,
    pub sites: HashMap<usize, Root>,
    pub tables: HashMap<usize, (Root, u32)>,
}

impl ShaderOptions {
    pub(crate) fn root_buffers(&self) -> bool {
        self.target.root_buffers
            && self.knows_views()
            && self.target.descriptors == Descriptors::Indexed
            && self.target.addresses == Addresses::Rebased
            && !self.target.mesh_via_compute
            && matches!(self.stage, ShaderStage::Compute | ShaderStage::Pixel | ShaderStage::Vertex | ShaderStage::Mesh)
            && u32::from(self.user_sgpr_count) <= SHIFTS - 32
            && self.user_sgpr_base == 0
            && self.probe.is_none()
            && self.pixel_offsets.is_none()
            && self.mesh_offset.is_none()
            && !(self.full_buffers || self.dispatch_rows || self.mesh_rows || self.mesh_draws || self.mesh_statistics || self.mesh_table || self.row_param.is_some())
    }
}

fn reads(inst: &Instruction, view: View, wave64: bool) -> bool {
    if view.stride().is_none() {
        return false;
    }
    let name = inst.name().unwrap_or("");
    let plain = |cache: Cache| cache == Cache::default();
    match inst.fields(wave64) {
        Fields::Smem { offset, cache, .. } => name.starts_with("s_buffer_load_dword") && offset >= 0 && plain(cache),
        Fields::Buffer { lds: false, tfe: false, format: None, cache, .. } => {
            (name.starts_with("buffer_load_dword") || narrow(name).is_some()) && plain(cache)
        }
        _ => false,
    }
}

fn narrow(name: &str) -> Option<(u32, bool)> {
    match name {
        "buffer_load_ubyte" => Some((8, false)),
        "buffer_load_sbyte" => Some((8, true)),
        "buffer_load_ushort" => Some((16, false)),
        "buffer_load_sshort" => Some((16, true)),
        _ => None,
    }
}

fn depths(cfg: &Cfg) -> Vec<u32> {
    let mut depth = vec![0; cfg.blocks.len()];
    let mut loops: Vec<(usize, usize)> = (0..cfg.blocks.len())
        .flat_map(|b| cfg.successors(b).into_iter().filter(move |&to| to <= b).map(move |to| (to, b)))
        .collect();
    loops.sort_unstable_by_key(|&(first, last)| (first, std::cmp::Reverse(last)));
    loops.dedup_by_key(|l| l.0);
    for (first, last) in loops {
        for d in &mut depth[first..=last] {
            *d += 1;
        }
    }
    depth
}

fn most_tables(stage: ShaderStage) -> usize {
    room(stage).1 / 4
}

fn covers(load: &TableLoad) -> impl Iterator<Item = u32> {
    (load.first & !7..load.first + u32::from(load.dwords)).step_by(8)
}

pub(super) fn choose(cfg: &Cfg, opts: &ShaderOptions, first_user: u8) -> Chosen {
    if !opts.root_buffers() {
        return Chosen::default();
    }
    let views = table_cbv::views(cfg, opts, first_user);
    let mut weights = BTreeMap::<u16, (u64, u16)>::new();
    let mut sites = Vec::new();
    let mut heat = HashMap::new();
    for (block, depth) in cfg.blocks.iter().zip(depths(cfg)) {
        let weight = LOOP_BOOST.pow(depth.min(LOOP_LEVELS));
        for inst in &block.insts {
            heat.insert(inst.offset, weight);
            let Some(&Binding { slot, view, .. }) = views.buffers.get(&inst.offset) else { continue };
            let resource = opts.table_views[usize::from(slot)];
            if !matches!(resource.kind, ResourceType::Cbv | ResourceType::Srv) || !reads(inst, view, opts.wave64) {
                continue;
            }
            weights.entry(slot).or_insert((0, view.stride().unwrap_or(0) as u16)).0 += weight;
            sites.push((inst.offset, slot));
        }
    }
    let mut ranked: Vec<_> = weights.into_iter().map(|(slot, held)| (slot, opts.table_views[usize::from(slot)], held)).collect();
    ranked.sort_by_key(|&(_, resource, (weight, _))| {
        (std::cmp::Reverse(weight), resource.user_data, resource.table_offset_dwords)
    });
    let (first, room) = room(opts.stage);
    let place = |tables: usize| {
        let mut taken = [tables, 0];
        let mut roots = HashMap::new();
        for &(slot, resource, (_, stride)) in &ranked {
            let kind = usize::from(resource.kind != ResourceType::Cbv);
            if taken[kind] == room {
                continue;
            }
            let root = Root {
                user_data: resource.user_data,
                binding: (first + kind as u32 * PER_KIND) as u8 + taken[kind] as u8,
                table_dword: resource.table_offset_dwords,
                source: if kind == 0 { Source::Constants } else { Source::Buffer { stride } },
            };
            taken[kind] += 1;
            roots.insert(slot, root);
        }
        roots
    };
    let tables = |roots: &HashMap<u16, Root>| {
        let held: HashSet<(u8, u32)> = roots.values().map(|root| (root.user_data, root.table_dword)).collect();
        let mut tables = BTreeMap::<u8, (u64, u32, u32)>::new();
        for load in &views.tables {
            if covers(load).all(|dword| held.contains(&(load.user_data, dword))) {
                continue;
            }
            let to = load.first + u32::from(load.dwords);
            let (from, to) = (load.first & !7, if opts.target.card_cells { to.next_multiple_of(8) } else { to });
            let table = tables.entry(load.user_data).or_insert((0, from, to));
            table.0 += heat.get(&load.at).copied().unwrap_or(1);
            (table.1, table.2) = (table.1.min(from), table.2.max(to));
        }
        let mut tables: Vec<_> = tables.into_iter().filter(|(_, (_, from, to))| 4 * (to - from) <= MOST_CONSTANT_BYTES - 48).collect();
        tables.sort_by_key(|&(user_data, (weight, ..))| (std::cmp::Reverse(weight), user_data));
        tables.truncate(most_tables(opts.stage));
        tables
    };
    let mut roots = place(most_tables(opts.stage));
    let kept = tables(&roots).len();
    roots = place(kept);
    let mut kept = tables(&roots);
    kept.truncate(most_tables(opts.stage));
    let mut list: Vec<Root> = roots.values().copied().collect();
    let free = (first as u8..).filter(|binding| !roots.values().any(|root| root.binding == *binding));
    let mut table_sites = HashMap::new();
    for ((user_data, (_, from, to)), binding) in kept.into_iter().zip(free.take_while(|&binding| usize::from(binding) < first as usize + room)) {
        let root = Root { user_data, binding, table_dword: from, source: Source::Table { bytes: 4 * (to - from) } };
        list.push(root);
        let held = |load: &&TableLoad| load.user_data == user_data && from <= load.first && load.first + u32::from(load.dwords) <= to;
        for load in views.tables.iter().filter(held) {
            table_sites.insert(load.at, (root, load.first - from));
        }
    }
    list.sort_by_key(|root| root.binding);
    let sites = sites.into_iter().filter_map(|(at, slot)| Some((at, *roots.get(&slot)?))).collect();
    Chosen { list, sites, tables: table_sites }
}

pub(crate) fn chosen(code: &[u8], opts: &ShaderOptions) -> Result<Chosen, SpirvError> {
    if !opts.root_buffers() {
        return Ok(Chosen::default());
    }
    let (cfg, _) = super::lifted(code, opts)?;
    Ok(choose(&cfg, opts, super::lower::first_user_sgpr(opts)))
}

pub fn roots(code: &[u8], opts: &ShaderOptions) -> Result<Vec<Root>, SpirvError> {
    if !opts.root_buffers() {
        return Ok(Vec::new());
    }
    let (cfg, _) = super::lifted(code, opts)?;
    Ok(choose(&cfg, opts, super::lower::first_user_sgpr(opts)).list)
}

#[derive(Clone, Copy)]
struct Place {
    index: Option<u32>,
    bytes: Option<u32>,
    fixed: u32,
}

impl LoweringCtx<'_> {
    fn root(&self, inst: &Instruction) -> Option<Root> {
        self.roots.sites.get(&inst.offset).copied().filter(|_| !self.coherent && self.title_space())
    }

    fn root_shift(&mut self, root: Root) -> Option<u32> {
        if root.lanes() == RootLanes::Four {
            return None;
        }
        let word = self.draw_word(root.shift_word());
        let u = self.b.ty_u32();
        let bit = self.b.const_u32(root.shift_bit());
        let two = self.b.const_u32(2);
        Some(self.b.emit_res(OP_BITFIELD_U_EXTRACT, u, &[word, bit, two]))
    }

    fn sum(&mut self, parts: impl IntoIterator<Item = Option<u32>>) -> Option<u32> {
        let u = self.b.ty_u32();
        parts.into_iter().flatten().reduce(|a, b| self.b.emit_res(OP_I_ADD, u, &[a, b]))
    }

    fn some_const(&mut self, value: u32) -> Option<u32> {
        (value != 0).then(|| self.b.const_u32(value))
    }

    fn root_words(&mut self, root: Root, at: Place, count: usize) -> Vec<u32> {
        let u = self.b.ty_u32();
        let (binding, lanes) = (u32::from(root.binding), root.lanes());
        let each = lanes.count();
        let shift = self.root_shift(root);
        let fixed = at.fixed / 4;
        let stride = root.stride();
        let index = at.index.filter(|_| stride != 0);
        let Some(bytes) = at.bytes else {
            let index = index.map(|index| {
                let rows = self.b.const_u32(stride / root.grain());
                self.b.emit_res(OP_I_MUL, u, &[index, rows])
            });
            let base = self.sum([index, shift]);
            let mut held = None;
            let mut out = Vec::with_capacity(count);
            for word in fixed..fixed + count as u32 {
                let (row, lane) = (word / each, word % each);
                let value = match held {
                    Some((at, value)) if at == row => value,
                    _ => {
                        let more = self.some_const(row);
                        let at = self.sum([base, more]).unwrap_or_else(|| self.b.const_u32(0));
                        self.b.root_row(binding, lanes, at)
                    }
                };
                held = Some((row, value));
                out.push(if each == 1 { value } else { self.b.composite_extract(u, value, lane) });
            }
            return out;
        };
        let two = self.b.const_u32(2);
        let index = index.map(|index| {
            let words = self.b.const_u32(stride / 4);
            self.b.emit_res(OP_I_MUL, u, &[index, words])
        });
        let words = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u, &[bytes, two]);
        let words = self.sum([index, Some(words)]).unwrap_or(words);
        (0..count as u32)
            .map(|k| {
                let more = self.some_const(fixed + k);
                if each == 1 {
                    let at = self.sum([Some(words), shift, more]).unwrap_or(words);
                    return self.b.root_row(binding, lanes, at);
                }
                let word = self.sum([Some(words), more]).unwrap_or(words);
                let log = self.b.const_u32(each.ilog2());
                let mask = self.b.const_u32(each - 1);
                let row = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u, &[word, log]);
                let row = self.sum([Some(row), shift]).unwrap_or(row);
                let lane = self.b.emit_res(OP_BITWISE_AND, u, &[word, mask]);
                self.b.root_word(binding, lanes, row, lane)
            })
            .collect()
    }

    pub(super) fn root_table_words(&mut self, inst: &Instruction, dwords: u8) -> Option<Vec<u32>> {
        let &(root, first) = self.roots.tables.get(&inst.offset).filter(|_| !self.coherent && self.title_space())?;
        Some(self.root_words(root, Place { index: None, bytes: None, fixed: 4 * first }, usize::from(dwords)))
    }

    pub(super) fn root_view_tail(&mut self, inst: &Instruction, view: u8) -> Option<Vec<u32>> {
        let &(root, first) = self.roots.tables.get(&inst.offset).filter(|_| !self.coherent && self.title_space())?;
        Some(self.root_words(root, Place { index: None, bytes: None, fixed: 4 * (first + 8 * u32::from(view) + 4) }, 4))
    }

    pub(super) fn root_scalar_words(&mut self, inst: &Instruction, soffset: Operand, offset: i32, dwords: u8) -> Option<Vec<u32>> {
        let root = self.root(inst)?;
        let fixed = offset as u32 & !3;
        let place = match soffset {
            Operand::Scalar { code: NULL, .. } | Operand::Const(125 | 128) => Place { index: None, bytes: None, fixed },
            Operand::Literal(add) => Place { index: None, bytes: None, fixed: fixed.wrapping_add(add & !3) },
            _ => Place { index: None, bytes: Some(self.read_op_u32(&soffset)), fixed },
        };
        Some(self.root_words(root, place, usize::from(dwords)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn root_buffer_load(
        &mut self,
        inst: &Instruction,
        name: &str,
        reg: u8,
        addr: Operand,
        soffset: Operand,
        offset: u16,
        offen: bool,
        idxen: bool,
        dwords: u8,
    ) -> bool {
        let Operand::Vector { reg: at, .. } = addr else { return false };
        let Some(root) = self.root(inst) else { return false };
        let u = self.b.ty_u32();
        let index = idxen.then(|| self.read_vgpr(at));
        let lane = offen.then(|| self.read_vgpr(at.saturating_add(u8::from(idxen))));
        let (scalar, add) = match soffset {
            Operand::Scalar { code: NULL, .. } | Operand::Const(125 | 128) => (None, 0),
            Operand::Literal(add) => (None, add),
            Operand::Const(code) => (None, super::lower::inline_const(code).unwrap_or(0)),
            _ => (Some(self.read_op_u32(&soffset)), 0),
        };
        let mut fixed = u32::from(offset).wrapping_add(add);
        let mut bytes = self.sum([lane, scalar]);
        if let Some(dynamic) = bytes
            && fixed % 4 != 0
        {
            let odd = self.b.const_u32(fixed % 4);
            bytes = Some(self.b.emit_res(OP_I_ADD, u, &[dynamic, odd]));
            fixed &= !3;
        }
        let Some((width, signed)) = narrow(name) else {
            let words = self.root_words(root, Place { index, bytes, fixed }, usize::from(dwords));
            for (k, value) in words.into_iter().enumerate() {
                self.write_vgpr(reg.saturating_add(k as u8), value);
            }
            return true;
        };
        let word = self.root_words(root, Place { index, bytes, fixed }, 1)[0];
        let bit = match bytes {
            Some(bytes) => {
                let three = self.b.const_u32(3);
                let byte = self.b.emit_res(OP_BITWISE_AND, u, &[bytes, three]);
                self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u, &[byte, three])
            }
            None => self.b.const_u32(8 * (fixed % 4)),
        };
        let width = self.b.const_u32(width);
        let op = if signed { OP_BITFIELD_S_EXTRACT } else { OP_BITFIELD_U_EXTRACT };
        let value = self.b.emit_res(op, u, &[word, bit, width]);
        self.write_vgpr(reg, value);
        true
    }
}

const _: () = {
    assert!(SHIFTS + 2 < super::QUAD_HIDDEN);
    assert!(SHIFTS >= super::TREE_FADE_WORD + 4);
};
