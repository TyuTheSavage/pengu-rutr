use super::{
    BTreeMap, Cfg, Fields, HashMap, Instruction, LoweringCtx, Operand, Region, ShaderOptions,
    Builder, TableCbvSlot, collect_region_blocks, single_entry_block, word_tag,
};
use crate::spirv::table_cbv::TableCbvPlan;
use crate::spirv::{Descriptors, ops::*};

fn falls_through(region: &Region) -> bool {
    match region {
        Region::Block(_) => true,
        Region::Seq(items) => items.iter().all(falls_through),
        Region::If {
            then_body,
            else_body,
            ..
        } => falls_through(then_body) && else_body.as_deref().is_none_or(falls_through),
        _ => false,
    }
}

pub(super) struct Entry {
    header: usize,
    slots: Vec<usize>,
}

// A barrier in gather_constants needs every invocation. Only the first root loop
// after a prefix without exits qualifies, even if an earlier branch rejoins.
fn uniform_entry(root: &Region) -> Option<(usize, &[Region])> {
    let Region::Seq(items) = root else {
        return None;
    };
    let index = items
        .iter()
        .position(|item| matches!(item, Region::Loop(_)))?;
    let prefix = &items[..index];
    if !prefix.iter().all(falls_through) {
        return None;
    }
    Some((single_entry_block(&items[index])?, prefix))
}

pub(super) fn entry(
    cfg: &Cfg,
    root: &Region,
    plan: &TableCbvPlan,
    opts: &ShaderOptions,
) -> Option<Entry> {
    if opts.target.descriptors != Descriptors::Indexed
        || opts.wave64
        || opts.dispatch_threads
        || opts.full_buffers
        || opts.card_check.is_some()
        || opts.card_range.is_some()
        || cfg.uses_lds
        || opts.lds_bytes != 0
        || opts
            .workgroup_size
            .into_iter()
            .try_fold(1, u32::checked_mul)
            != Some(32)
        || plan.buffer_loads.is_empty()
    {
        return None;
    }
    let (header, prefix) = uniform_entry(root)?;
    // TableCbvPlan proves a user-table pointer with a constant offset. Require
    // its only load to dominate the loop so no path can replace the cached base.
    let mut counts = vec![0usize; plan.slot_count];
    for &slot in plan.desc_loads.values() {
        counts[slot] += 1;
    }
    let slots: Vec<_> = prefix
        .iter()
        .filter_map(single_entry_block)
        .flat_map(|id| &cfg.blocks[id].insts)
        .filter_map(|inst| plan.desc_loads.get(&inst.offset).copied())
        .filter(|&slot| counts[slot] == 1)
        .collect();
    (!slots.is_empty()).then_some(Entry { header, slots })
}

type PageMasks = BTreeMap<(usize, u32), u32>;

fn page_masks<'a>(
    insts: impl Iterator<Item = &'a Instruction>,
    loads: &HashMap<usize, usize>,
    slots: &[usize],
) -> Option<PageMasks> {
    let mut masks = PageMasks::new();
    for inst in insts {
        if let Some(&slot) = loads.get(&inst.offset)
            && slots.contains(&slot)
            && let Fields::Smem {
                data: Some(Operand::Scalar { dwords, .. }),
                offset,
                cache,
                ..
            } = inst.fields(false)
            && !cache.glc
        {
            let first = offset as u32 / 4;
            for word in first..first + u32::from(dwords) {
                *masks.entry((slot, word / 32)).or_default() |= 1 << (word % 32);
            }
        }
    }
    if masks.is_empty() {
        return None;
    }
    Some(masks)
}

pub(super) struct Gather {
    words: u32,
    word_ptr: u32,
    pages: BTreeMap<(usize, u32), (u32, u32)>,
}

impl Gather {
    fn allocate(b: &mut Builder, count: usize) -> Self {
        let u = b.ty_u32();
        let array = b.ty_array(u, 32 * count as u32);
        let ptr = b.ty_ptr(SC_WORKGROUP, array);
        let words = b.global_var(ptr, SC_WORKGROUP);
        b.add_interface_var(words);
        let word_ptr = b.ty_ptr(SC_WORKGROUP, u);
        Self {
            words,
            word_ptr,
            pages: BTreeMap::new(),
        }
    }

    fn store(
        &mut self,
        b: &mut Builder,
        lane: u32,
        page: (usize, u32),
        mask: u32,
        value: u32,
    ) {
        let u = b.ty_u32();
        let start = self.pages.len() as u32 * 32;
        self.pages.insert(page, (start, mask));
        let first = b.const_u32(start);
        let pos = b.emit_res(OP_I_ADD, u, &[first, lane]);
        let dest = b.access_chain(self.word_ptr, self.words, &[pos]);
        b.store_workgroup(dest, value);
    }

    fn publish(self, b: &mut Builder) -> Self {
        let wg = b.const_u32(SCOPE_WORKGROUP);
        let sem = b.const_u32(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEMORY);
        b.emit(OP_CONTROL_BARRIER, &[wg, wg, sem]);
        self
    }

    pub(super) fn load(
        &self,
        b: &mut Builder,
        read_only: bool,
        slot: usize,
        first: u32,
        count: u8,
    ) -> Option<Vec<u32>> {
        if !read_only {
            return None;
        }
        let mut words = Vec::with_capacity(usize::from(count));
        for word in first..first + u32::from(count) {
            let &(start, mask) = self.pages.get(&(slot, word / 32))?;
            if mask & (1 << (word % 32)) == 0 {
                return None;
            }
            words.push(start + word % 32);
        }
        let ty = b.ty_u32();
        for word in &mut words {
            let at = b.const_u32(*word);
            let src = b.access_chain(self.word_ptr, self.words, &[at]);
            *word = b.load_workgroup(ty, src);
        }
        Some(words)
    }
}

impl LoweringCtx<'_> {
    pub(super) fn gather_constants(&mut self, body: &Region) -> Option<Gather> {
        let entry = self.gather_entry.as_ref()?;
        if single_entry_block(body)? != entry.header
            || !self.scalar_cache_only
            || self.coherent_access(false, false, true)
            || !self.reads_cannot_fault()
        {
            return None;
        }
        let mut blocks = Vec::new();
        collect_region_blocks(body, &mut blocks);
        let insts = blocks.iter().flat_map(|&id| &self.cfg.blocks[id].insts);
        let masks = page_masks(insts, &self.table_cbv.buffer_loads, &entry.slots)?;
        // Amortize the barrier over at least four waves of words. Bound the
        // extra shared storage to 4 KiB so sparse loads cannot consume all LDS.
        if masks.len() > 32
            || masks.len() * 128 > self.opts.target.lds_limits.compute as usize
            || masks.values().map(|mask| mask.count_ones()).sum::<u32>() < 128
        {
            return None;
        }
        let pages = masks
            .into_iter()
            .map(|((slot, page), mask)| {
                let &TableCbvSlot::Software {
                    base_var,
                    limit_var,
                } = self.table_cbv_slots.get(slot)?
                else {
                    return None;
                };
                Some((slot, page, mask, base_var, limit_var))
            })
            .collect::<Option<Vec<_>>>()?;

        // Each lane fetches one word per 128-byte page. Unused and partial
        // words take the same safe address as an out-of-range scalar load.
        let u = self.b.ty_u32();
        let wide = self.b.ty_u64();
        let flag = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let one = self.b.const_u32(1);
        let four = self.b.const_u32(4);
        let lane = self.load_local_invocation_index();
        let bit = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u, &[one, lane]);
        let byte = self.b.emit_res(OP_I_MUL, u, &[lane, four]);
        let mut cache = Gather::allocate(&mut self.b, pages.len());
        let (arena, _) = self.arena_and_size();
        for (slot, page, mask, base_var, limit_var) in pages {
            let base = self.b.load(wide, base_var);
            let limit = self.b.load(u, limit_var);
            let start = self.b.const_u32(page * 128);
            let off = self.b.emit_res(OP_I_ADD, u, &[start, byte]);
            let end = self.b.emit_res(OP_I_ADD, u, &[off, four]);
            let fits = self.b.emit_res(OP_U_LESS_THAN_EQUAL, flag, &[end, limit]);
            let lanes = self.b.const_u32(mask);
            let active = self.b.emit_res(OP_BITWISE_AND, u, &[lanes, bit]);
            let used = self.b.emit_res(OP_I_NOT_EQUAL, flag, &[active, zero]);
            let valid = self.b.emit_res(OP_LOGICAL_AND, flag, &[fits, used]);
            let offset = self.b.emit_res(OP_U_CONVERT, wide, &[off]);
            let addr = self.b.emit_res(OP_I_ADD, wide, &[base, offset]);
            let at = self.b.select(wide, valid, addr, arena);
            let source = self.card_ptr(at, u, word_tag(true));
            let raw = self.b.load_aligned(u, source, 4);
            let value = self.b.select(u, valid, raw, zero);
            cache.store(&mut self.b, lane, (slot, page), mask, value);
        }
        Some(cache.publish(&mut self.b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spirv::cfg::Cond;

    #[test]
    fn gather_needs_every_lane_to_reach_the_loop() {
        use Region::*;
        let branch = |arm| If {
            header: 1,
            cond_op: Cond::Op("s_cbranch_execz"),
            then_body: Box::new(arm),
            else_body: None,
        };
        let march = Loop(Box::new(Block(3)));
        let root = Seq(vec![Block(0), branch(Block(2)), march.clone()]);
        assert_eq!(uniform_entry(&root).unwrap().0, 3);
        let nested = Seq(vec![Block(0), branch(march.clone()), march.clone()]);
        assert_eq!(uniform_entry(&nested), None);
        for exit in [Return, Exit(0), End(2)] {
            let early = Seq(vec![Block(0), branch(exit), march.clone()]);
            assert_eq!(uniform_entry(&early), None);
        }
    }
}
