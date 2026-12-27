use super::*;
use crate::spirv::Addresses;
use crate::spirv::offsets::{Address, Offset};
use crate::spirv::origins::Even;
use crate::spirv::texel;

const TOP: u32 = (texel::END >> 32) as u32 - 2;
const ENDLESS: u32 = !15;

#[derive(Clone, Copy)]
enum Limit {
    Endless,
    Own(u32),
    Apart { at: u32, limit: u32 },
}

#[derive(Clone, Copy)]
pub(super) struct Reach {
    base: u32,
    off: u32,
    facts: Offset,
    bits: [Option<(u32, u32)>; 3],
    on: Option<u32>,
    limit: Limit,
    element: Option<u32>,
    tag: u32,
}

impl Reach {
    fn whole(&self, count: usize) -> bool {
        self.element.is_some_and(|element| {
            self.facts.in_record(element).is_some_and(|start| start % 4 == 0 && start + 4 * count as u32 <= element)
        })
    }
}

#[derive(Clone, Copy)]
struct Row {
    word: usize,
    start: usize,
    count: usize,
}

#[derive(Clone, Copy)]
pub(super) struct Asked {
    pub v: [u32; 4],
    pub stride: u32,
    pub at: [u32; 3],
    pub plain: bool,
    pub offset: u16,
    pub idxen: bool,
}

#[derive(Clone, Copy)]
enum Cell {
    Words,
    Halves,
    Half { float: bool },
    Byte,
}

pub(super) enum Done {
    Whole,
    Arms(Vec<u32>),
}

fn rows(lead: usize, count: usize, grain: usize) -> Vec<Row> {
    let mut out = Vec::new();
    let mut word = 0;
    while word < count {
        let start = (lead + word) % grain;
        let take = (count - word).min(grain - start);
        out.push(Row { word, start, count: take });
        word += take;
    }
    out
}

impl LoweringCtx<'_> {
    pub(in crate::spirv) fn windowed(&self) -> bool {
        self.opts.target.card_windows
            && self.opts.target.addresses == Addresses::Rebased
            && self.reads_cannot_fault()
    }

    fn compare(&mut self, op: u32, a: u32, b: u32) -> u32 {
        let flag = self.b.ty_bool();
        self.b.emit_res(op, flag, &[a, b])
    }

    fn word_op(&mut self, op: u32, a: u32, b: u32) -> u32 {
        let word = self.b.ty_u32();
        self.b.emit_res(op, word, &[a, b])
    }

    fn plus(&mut self, a: u32, b: u32) -> u32 {
        let zero = self.b.const_u32(0);
        if a == zero {
            b
        } else if b == zero {
            a
        } else {
            self.word_op(OP_I_ADD, a, b)
        }
    }

    fn both(&mut self, a: Option<u32>, b: Option<u32>) -> Option<u32> {
        match (a, b) {
            (Some(a), Some(b)) => Some(self.compare(OP_LOGICAL_AND, a, b)),
            (one, other) => one.or(other),
        }
    }

    fn when(&mut self, cond: Option<u32>, zeros: usize, body: impl FnOnce(&mut Self) -> Vec<u32>) -> Vec<u32> {
        let Some(cond) = cond else { return body(self) };
        let zero = self.b.const_u32(0);
        self.guarded(cond, true, &vec![zero; zeros], body)
    }

    fn guarded(&mut self, cond: u32, taken: bool, kept: &[u32], body: impl FnOnce(&mut Self) -> Vec<u32>) -> Vec<u32> {
        let word = self.b.ty_u32();
        let before = self.b.current_label();
        let (then, end) = (self.b.alloc_id(), self.b.alloc_id());
        self.b.selection_merge(end);
        let [yes, no] = if taken { [then, end] } else { [end, then] };
        self.b.branch_cond(cond, yes, no);
        self.b.label(then);
        let values = body(self);
        let last = self.b.current_label();
        self.b.branch(end);
        self.b.label(end);
        values.into_iter().zip(kept).map(|(value, &kept)| self.b.phi(word, &[(value, last), (kept, before)])).collect()
    }

    pub(super) fn window_reach(&mut self, inst: &Instruction, asked: Asked, known: KnownModes) -> Option<Reach> {
        let Asked { v: [lo, hi, records, w3], stride, at: [vindex, voffset, soff], plain, offset, idxen } = asked;
        if !plain && matches!(known.oob_select, None | Some(0)) {
            return None;
        }
        let word = self.b.ty_u32();
        let wide = self.b.ty_u64();
        let zero = self.b.const_u32(0);
        let endless = self.b.const_u32(ENDLESS);
        let active = self.exec_active();
        let mut on = (active != self.b.const_bool(true)).then_some(active);

        let half = self.b.const_u32(0xffff);
        let hi = self.word_op(OP_BITWISE_AND, hi, half);
        let top = self.b.const_u32(TOP);
        let inside = self.compare(OP_U_LESS_THAN, hi, top);
        let records = self.b.select(word, inside, records, zero);
        let even = self.even_buffers.get(&inst.offset).copied().unwrap_or(Even { base: 1, limit: 1, element: None });
        let start = if even.base > 1 {
            let mask = self.b.const_u32(even.base.wrapping_neg());
            self.word_op(OP_BITWISE_AND, lo, mask)
        } else {
            lo
        };
        let title = self.pack_u64(start, hi);
        let (arena, _) = self.arena_and_size();
        let base = self.b.emit_res(OP_I_ADD, wide, &[arena, title]);

        let moved = self.b.const_u32(u32::from(offset));
        let local = self.plus(voffset, moved);
        let rest = if plain { local } else { self.plus(local, soff) };
        let strided = idxen && known.stride != Some(0);
        let off = if strided {
            let row = self.word_op(OP_I_MUL, vindex, stride);
            self.plus(row, rest)
        } else {
            rest
        };

        let found = self.addresses.get(&inst.offset).copied().unwrap_or(Address::ANY);
        let mut facts = found.offset.add(Offset::exact(u32::from(offset)));
        if !plain {
            facts = facts.add(found.scalar);
        }
        let mut bits = [Some((lo, even.base)), None, None];
        if strided {
            match known.stride {
                Some(stride) => facts = facts.add(Offset::ANY.mul(Offset::exact(stride))),
                None => bits[1] = Some((stride, 1)),
            }
        }

        let some = |ctx: &mut Self, limit: u32| {
            let some = ctx.compare(OP_I_NOT_EQUAL, records, zero);
            ctx.b.select(word, some, limit, zero)
        };
        let limit = match known.oob_select {
            Some(3) => records,
            Some(mode) => {
                let limit = if mode == 0 { stride } else { endless };
                if idxen && mode != 2 {
                    let found = self.compare(OP_U_LESS_THAN, vindex, records);
                    on = self.both(on, Some(found));
                    limit
                } else {
                    some(self, limit)
                }
            }
            None => {
                let field = self.b.const_u32(3 << 28);
                let mode = self.word_op(OP_BITWISE_AND, w3, field);
                let raw = self.compare(OP_I_EQUAL, mode, field);
                let by_stride = self.compare(OP_I_EQUAL, mode, zero);
                let other = self.b.select(word, by_stride, stride, endless);
                if idxen {
                    let open = self.b.const_u32(2 << 28);
                    let open = self.compare(OP_I_EQUAL, mode, open);
                    let found = self.compare(OP_U_LESS_THAN, vindex, records);
                    let found = self.compare(OP_LOGICAL_OR, found, raw);
                    let found = self.compare(OP_LOGICAL_OR, found, open);
                    on = self.both(on, Some(found));
                    let any = some(self, endless);
                    let other = self.b.select(word, open, any, other);
                    self.b.select(word, raw, records, other)
                } else {
                    let other = some(self, other);
                    self.b.select(word, raw, records, other)
                }
            }
        };
        let limit = if limit == endless {
            Limit::Endless
        } else if strided {
            Limit::Apart { at: rest, limit }
        } else {
            bits[2] = Some((limit, even.limit));
            Limit::Own(limit)
        };
        let tag = if self.steady_loads.contains(&inst.offset) { READ_ONLY_BLOCK } else { 0 };
        let element = even.element.filter(|_| matches!(limit, Limit::Own(_)));
        Some(Reach { base, off, facts, bits, on, limit, element, tag })
    }

    fn window_at(&mut self, base: u32, off: u32, moved: i64) -> u32 {
        let wide = self.b.ty_u64();
        let off = self.b.emit_res(OP_U_CONVERT, wide, &[off]);
        let at = self.b.emit_res(OP_I_ADD, wide, &[base, off]);
        if moved == 0 {
            return at;
        }
        let moved = self.b.const_u64(moved as u64);
        self.b.emit_res(OP_I_ADD, wide, &[at, moved])
    }

    fn window_unit(&mut self, at: u32, words: usize, align: u32, tag: u32) -> Vec<u32> {
        let word = self.b.ty_u32();
        let ty = if words == 1 { word } else { self.b.ty_vec(word, words as u32) };
        let ptr = self.card_ptr(at, ty, align | tag);
        let value = self.b.load_aligned(ty, ptr, align);
        if words == 1 {
            return vec![value];
        }
        (0..words).map(|k| self.b.composite_extract(word, value, k as u32)).collect()
    }

    fn window_room(&mut self, reach: &Reach) -> Option<(u32, u32)> {
        let (at, limit) = match reach.limit {
            Limit::Endless => return None,
            Limit::Own(limit) => (reach.off, limit),
            Limit::Apart { at, limit } => (at, limit),
        };
        let inside = self.compare(OP_U_LESS_THAN, at, limit);
        Some((inside, self.word_op(OP_I_SUB, limit, at)))
    }

    fn window_fits(&mut self, on: Option<u32>, room: Option<(u32, u32)>, bytes: u32) -> Option<u32> {
        let Some((inside, room)) = room else { return on };
        let bytes = self.b.const_u32(bytes);
        let fits = self.compare(OP_U_GREATER_THAN_EQUAL, room, bytes);
        let fits = self.compare(OP_LOGICAL_AND, inside, fits);
        self.both(on, Some(fits))
    }

    fn window_single(&mut self, reach: &Reach, bytes: u32) -> Option<u32> {
        if let Limit::Own(limit) = reach.limit
            && reach.whole(bytes.div_ceil(4) as usize)
        {
            let fits = self.compare(OP_U_LESS_THAN, reach.off, limit);
            return self.both(reach.on, Some(fits));
        }
        if let Limit::Own(limit) = reach.limit
            && reach.facts.residue(bytes) == Some(0)
        {
            let whole = self.b.const_u32(bytes.wrapping_neg());
            let limit = if bytes == 1 { limit } else { self.word_op(OP_BITWISE_AND, limit, whole) };
            let fits = self.compare(OP_U_LESS_THAN, reach.off, limit);
            return self.both(reach.on, Some(fits));
        }
        let room = self.window_room(reach);
        self.window_fits(reach.on, room, bytes)
    }

    fn reach_words(&mut self, reach: &Reach, count: usize) -> Vec<u32> {
        let word = self.b.ty_u32();
        let zero = self.b.const_u32(0);
        if count == 1 || matches!(reach.limit, Limit::Endless) || reach.whole(count) {
            let kept = if matches!(reach.limit, Limit::Endless) { reach.on } else { self.window_single(reach, 4 * count as u32) };
            return self.when(kept, count, |ctx| {
                (0..count).flat_map(|k| {
                    let at = ctx.window_at(reach.base, reach.off, 4 * k as i64);
                    ctx.window_unit(at, 1, 4, reach.tag)
                }).collect()
            });
        }
        let room = self.window_room(reach);
        let kept: Vec<_> = (1..=count as u32).filter_map(|k| self.window_fits(reach.on, room, 4 * k)).collect();
        let nothing = self.b.undef(word);
        let read = self.guarded(kept[0], true, &vec![nothing; count], |ctx| {
            (0..count).flat_map(|k| {
                let at = ctx.window_at(reach.base, reach.off, 4 * k as i64);
                ctx.window_unit(at, 1, 4, reach.tag)
            }).collect()
        });
        read.into_iter().zip(kept).map(|(value, kept)| self.b.select(word, kept, value, zero)).collect()
    }

    fn window_grain(&self, reach: &Reach, count: usize) -> Option<(usize, usize)> {
        if count < 2 {
            return None;
        }
        [16u32, 8].into_iter().find_map(|grain| {
            let start = reach.facts.residue(grain).filter(|start| start % 4 == 0)?;
            Some((grain as usize / 4, start as usize / 4))
        })
    }

    fn window_even(&mut self, reach: &Reach, align: u32) -> Option<u32> {
        let open = reach.bits.into_iter().flatten().filter(|&(_, known)| known < align).map(|(bits, _)| bits);
        let bits = open.collect::<Vec<_>>().into_iter().reduce(|a, b| self.word_op(OP_BITWISE_OR, a, b));
        let even = bits.map(|bits| {
            let zero = self.b.const_u32(0);
            let mask = self.b.const_u32(align - 1);
            let low = self.word_op(OP_BITWISE_AND, bits, mask);
            self.compare(OP_I_EQUAL, low, zero)
        });
        let Limit::Apart { limit, .. } = reach.limit else { return even };
        let endless = self.b.const_u32(ENDLESS);
        let clear = self.compare(OP_I_EQUAL, limit, endless);
        self.both(even, Some(clear))
    }

    fn window_kept(&mut self, reach: &Reach, even: Option<u32>, rows: &[Row]) -> Vec<Option<u32>> {
        let mut first = None;
        let whole = reach.whole(rows.iter().map(|row| row.count).sum());
        rows.iter().map(|row| {
            if whole && row.word > 0 {
                return first;
            }
            let fits = match reach.limit {
                Limit::Own(limit) => {
                    let moved = self.b.const_u32(4 * row.word as u32);
                    let at = self.plus(reach.off, moved);
                    Some(self.compare(OP_U_LESS_THAN, at, limit))
                }
                _ => None,
            };
            let before = first.or_else(|| self.both(even, reach.on));
            let kept = self.both(before, fits);
            first = first.or(kept);
            kept
        }).collect()
    }

    pub(super) fn window_load(&mut self, reach: &Reach, count: usize) -> Vec<u32> {
        let Some((grain, lead)) = self.window_grain(reach, count) else {
            return self.reach_words(reach, count);
        };
        let rows = rows(lead, count, grain);
        let even = self.window_even(reach, 4 * grain as u32);
        let kept = self.window_kept(reach, even, &rows);
        let mut values = Vec::with_capacity(count);
        for (row, kept) in rows.into_iter().zip(kept) {
            values.extend(self.when(kept, row.count, |ctx| {
                let (from, words) = match row {
                    Row { count: 1, start, .. } => (start, 1),
                    Row { count: 2, start, .. } if start % 2 == 0 => (start, 2),
                    _ => (0, grain),
                };
                let skipped = row.start - from;
                let at = ctx.window_at(reach.base, reach.off, 4 * (row.word as i64 - skipped as i64));
                ctx.window_unit(at, words, 4 * words as u32, reach.tag)[skipped..skipped + row.count].to_vec()
            }));
        }
        match even {
            Some(even) => self.guarded(even, false, &values, |ctx| ctx.reach_words(reach, count)),
            None => values,
        }
    }

    pub(super) fn window_narrow(&mut self, reach: &Reach, bytes: u32, signed: bool) -> u32 {
        let kept = self.window_single(reach, bytes);
        self.when(kept, 1, |ctx| {
            let ty = if bytes == 1 { ctx.b.ty_u8() } else { ctx.b.ty_u16() };
            let word = ctx.b.ty_u32();
            let at = ctx.window_at(reach.base, reach.off, 0);
            let ptr = ctx.card_ptr(at, ty, bytes | reach.tag);
            let value = ctx.b.load_aligned(ty, ptr, bytes);
            vec![ctx.b.emit_res(if signed { OP_S_CONVERT } else { OP_U_CONVERT }, word, &[value])]
        })[0]
    }

    fn window_put(&mut self, reach: &Reach, word: usize, values: &[u32], align: u32) {
        let ty = self.b.ty_u32();
        let at = self.window_at(reach.base, reach.off, 4 * word as i64);
        let (ty, value) = if values.len() == 1 {
            (ty, values[0])
        } else {
            let ty = self.b.ty_vec(ty, values.len() as u32);
            (ty, self.b.composite_construct(ty, values))
        };
        let ptr = self.card_ptr(at, ty, align);
        self.b.store_aligned(ptr, value, align);
    }

    fn window_store_words(&mut self, reach: &Reach, values: &[u32]) {
        if matches!(reach.limit, Limit::Endless) || reach.whole(values.len()) {
            let kept = if matches!(reach.limit, Limit::Endless) { reach.on } else { self.window_single(reach, 4 * values.len() as u32) };
            self.when(kept, 0, |ctx| {
                for (k, &value) in values.iter().enumerate() {
                    ctx.window_put(reach, k, &[value], 4);
                }
                Vec::new()
            });
            return;
        }
        if let &[value] = values {
            let kept = self.window_single(reach, 4);
            self.when(kept, 0, |ctx| {
                ctx.window_put(reach, 0, &[value], 4);
                Vec::new()
            });
            return;
        }
        let room = self.window_room(reach);
        for (k, &value) in values.iter().enumerate() {
            let kept = self.window_fits(reach.on, room, 4 * (k as u32 + 1));
            self.when(kept, 0, |ctx| {
                ctx.window_put(reach, k, &[value], 4);
                Vec::new()
            });
        }
    }

    pub(super) fn window_store(&mut self, reach: &Reach, values: &[u32]) {
        let Some((grain, lead)) = self.window_grain(reach, values.len()) else {
            return self.window_store_words(reach, values);
        };
        let rows = rows(lead, values.len(), grain);
        let even = self.window_even(reach, 4 * grain as u32);
        let kept = self.window_kept(reach, even, &rows);
        for (row, kept) in rows.into_iter().zip(kept) {
            self.when(kept, 0, |ctx| {
                let mut done = 0;
                while done < row.count {
                    let start = row.start + done;
                    let left = row.count - done;
                    let take = [4, 2, 1].into_iter().find(|&n| n <= left && start % n == 0).unwrap_or(1);
                    let first = row.word + done;
                    ctx.window_put(reach, first, &values[first..first + take], 4 * take as u32);
                    done += take;
                }
                Vec::new()
            });
        }
        if let Some(even) = even {
            self.guarded(even, false, &[], |ctx| {
                ctx.window_store_words(reach, values);
                Vec::new()
            });
        }
    }

    pub(super) fn window_store_narrow(&mut self, reach: &Reach, value: u32, bytes: u32) {
        let kept = self.window_single(reach, bytes);
        self.when(kept, 0, |ctx| {
            let ty = if bytes == 1 { ctx.b.ty_u8() } else { ctx.b.ty_u16() };
            let value = ctx.b.emit_res(OP_U_CONVERT, ty, &[value]);
            let at = ctx.window_at(reach.base, reach.off, 0);
            let ptr = ctx.card_ptr(at, ty, bytes);
            ctx.b.store_aligned(ptr, value, bytes);
            Vec::new()
        });
    }

    pub(super) fn window_cell(&mut self, reach: &Reach, bytes: u32) -> (u32, u32) {
        let kept = self.window_single(reach, bytes);
        let at = self.window_at(reach.base, reach.off, 0);
        (kept.unwrap_or_else(|| self.b.const_bool(true)), at)
    }

    pub(in crate::spirv) fn window_descriptors(&mut self, address: u32, count: usize) -> Vec<u32> {
        let wide = self.b.ty_u64();
        let mask = self.b.const_u64(!15);
        let address = self.b.emit_res(OP_BITWISE_AND, wide, &[address, mask]);
        let at = self.title_va(address, 4 * count as u64);
        let tag = if self.scalar_cache_only { READ_ONLY_BLOCK } else { 0 };
        (0..count).step_by(4).flat_map(|k| {
            let at = self.word_address(at, k);
            self.window_unit(at, 4, 16, tag)
        }).take(count).collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn window_access(
        &mut self,
        inst: &Instruction,
        name: &str,
        asked: Asked,
        known: KnownModes,
        reg: u8,
        dwords: u8,
        glc: bool,
    ) -> Result<Done, SpirvError> {
        let nothing = Ok(Done::Arms(Vec::new()));
        let count = usize::from(mem_dword_count(name, dwords));
        let narrow = match name {
            "buffer_load_ubyte" | "buffer_store_byte" => Some((1, false)),
            "buffer_load_sbyte" => Some((1, true)),
            "buffer_load_ushort" | "buffer_store_short" => Some((2, false)),
            "buffer_load_sshort" => Some((2, true)),
            _ => None,
        };
        let comps = matches!(name, "buffer_load_format_x" | "buffer_load_format_xy" | "buffer_load_format_xyz" | "buffer_load_format_xyzw")
            .then(|| format_comp_count(name));
        let words = name.starts_with("buffer_load_dword") || name.starts_with("buffer_store_dword");
        let atomic = name.starts_with("buffer_atomic_");
        if narrow.is_none() && !words && !atomic && (comps.is_none() || !asked.idxen || known.format.is_some()) {
            return nothing;
        }
        let Some(reach) = self.window_reach(inst, asked, known) else { return nothing };
        if let Some(comps) = comps {
            return Ok(Done::Arms(self.window_typed(&reach, asked.v[3], comps, reg)));
        }
        if atomic {
            let (kept, at) = self.window_cell(&reach, if name.contains("_x2") { 8 } else { 4 });
            self.lower_atomic_at(name, kept, reg, glc.then_some(reg), |ctx, ty, bytes| ctx.card_ptr(at, ty, bytes))?;
            return Ok(Done::Whole);
        }
        let store = name.starts_with("buffer_store_");
        match (narrow, store) {
            (Some((bytes, _)), true) => {
                let value = self.read_vgpr(reg);
                self.window_store_narrow(&reach, value, bytes);
            }
            (Some((bytes, signed)), false) => {
                let value = self.window_narrow(&reach, bytes, signed);
                self.write_vgpr(reg, value);
            }
            (None, true) => {
                let values = self.read_vgprs(reg, count);
                self.window_store(&reach, &values);
            }
            (None, false) => {
                let values = self.window_load(&reach, count);
                self.write_vgprs(reg, values);
            }
        }
        Ok(Done::Whole)
    }

    fn window_typed(&mut self, reach: &Reach, w3: u32, comps: usize, reg: u8) -> Vec<u32> {
        if matches!(reach.limit, Limit::Own(_)) || reach.facts.residue(4) != Some(0) {
            return Vec::new();
        }
        let word = self.b.ty_u32();
        let [twelve, seven] = [12, 7].map(|v| self.b.const_u32(v));
        let format = self.b.emit_res(OP_BITFIELD_U_EXTRACT, word, &[w3, twelve, seven]);
        let sels = (1 << (3 * comps as u32)) - 1;
        let mask = self.b.const_u32(sels);
        let own = self.b.const_u32(IN_PLACE & sels);
        let picked = self.word_op(OP_BITWISE_AND, w3, mask);
        let picked = self.compare(OP_I_EQUAL, picked, own);
        let kinds: &[(Cell, u32, &[(u32, u32)])] = match comps {
            1 => &[
                (Cell::Words, 4, &[(20, 3), (62, 3), (72, 6)]),
                (Cell::Half { float: false }, 2, &[(11, 1)]),
                (Cell::Byte, 1, &[(5, 1)]),
                (Cell::Half { float: true }, 2, &[(13, 1)]),
            ],
            2 => &[(Cell::Words, 8, &[(62, 3), (72, 6)])],
            3 => &[(Cell::Words, 4, &[(72, 6)])],
            _ => &[(Cell::Words, 16, &[(75, 3)]), (Cell::Halves, 8, &[(69, 1), (71, 1)])],
        };
        let mut open = Vec::new();
        for &(cell, align, formats) in kinds {
            if reach.facts.residue(align) != Some(0) {
                continue;
            }
            let is = formats.iter().fold(None, |any, &(first, count)| {
                let [first, count] = [first, count].map(|v| self.b.const_u32(v));
                let past = self.word_op(OP_I_SUB, format, first);
                let one = self.compare(OP_U_LESS_THAN, past, count);
                Some(match any {
                    Some(any) => self.compare(OP_LOGICAL_OR, any, one),
                    None => one,
                })
            });
            let even = self.window_even(reach, align);
            let taken = self.both(is, even);
            let taken = self.both(taken, Some(picked)).unwrap_or(picked);
            let arms = self.open_if_else(taken);
            let values = self.when(reach.on, comps, |ctx| ctx.window_cells(reach, cell, comps, align, format));
            self.write_vgprs(reg, values);
            self.open_else(arms);
            open.push(arms[1]);
        }
        open
    }

    fn window_cells(&mut self, reach: &Reach, cell: Cell, comps: usize, align: u32, format: u32) -> Vec<u32> {
        let word = self.b.ty_u32();
        let float = self.b.ty_f32();
        let widen = |ctx: &mut Self, half: u32| {
            let ty = ctx.b.ty_f16();
            let half = ctx.b.bitcast(ty, half);
            let value = ctx.b.emit_res(OP_F_CONVERT, float, &[half]);
            ctx.b.bitcast(word, value)
        };
        match cell {
            Cell::Words => {
                let each = align as usize / 4;
                (0..comps).step_by(each).flat_map(|k| {
                    let at = self.window_at(reach.base, reach.off, 4 * k as i64);
                    self.window_unit(at, each, align, reach.tag)
                }).collect()
            }
            Cell::Halves => {
                let half = self.b.ty_u16();
                let at = self.window_at(reach.base, reach.off, 0);
                let pairs = self.window_unit(at, 2, 8, reach.tag);
                let whole = self.b.const_u32(69);
                let whole = self.compare(OP_I_EQUAL, format, whole);
                let sixteen = self.b.const_u32(16);
                (0..comps).map(|k| {
                    let from = self.b.const_u32(16 * (k as u32 % 2));
                    let bits = self.b.emit_res(OP_BITFIELD_U_EXTRACT, word, &[pairs[k / 2], from, sixteen]);
                    let value = self.b.emit_res(OP_U_CONVERT, half, &[bits]);
                    let wide = widen(self, value);
                    self.b.select(word, whole, bits, wide)
                }).collect()
            }
            Cell::Byte | Cell::Half { .. } => {
                let ty = if align == 1 { self.b.ty_u8() } else { self.b.ty_u16() };
                let at = self.window_at(reach.base, reach.off, 0);
                let ptr = self.card_ptr(at, ty, align | reach.tag);
                let value = self.b.load_aligned(ty, ptr, align);
                vec![match cell {
                    Cell::Half { float: true } => widen(self, value),
                    _ => self.b.emit_res(OP_U_CONVERT, word, &[value]),
                }]
            }
        }
    }
}
