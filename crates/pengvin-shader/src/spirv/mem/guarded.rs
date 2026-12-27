use super::*;
use crate::spirv::nvk::{At, Order};
use crate::spirv::offsets::{Address, Offset};
use crate::spirv::table_cbv::Source;

const NULL_WINDOW_HIGH: u32 = 32;
const CONSTANT_BYTES: u32 = (1 << 16) - 48;

#[derive(Clone, Copy)]
struct Limit {
    check: u32,
    fact: Offset,
    imm: u32,
    bytes: u32,
    step: u32,
}

#[derive(Clone, Copy)]
pub(super) struct Span {
    base: u32,
    offset: u32,
    imm: u32,
    modulus: u32,
    residue: u32,
    gate: Option<u32>,
    limit: Option<Limit>,
}

#[derive(Clone, Copy)]
struct Chunk {
    first: u32,
    bytes: u32,
    fetch: u32,
}

impl Limit {
    fn covers(&self, start: u32, bytes: u32) -> bool {
        self.fact.residue(self.step).is_some_and(|rem| (rem + self.imm + start) % self.step + bytes <= self.step)
    }

    fn block(&self, start: u32, bytes: u32) -> Option<u32> {
        let size = 1 << self.step.trailing_zeros().min(self.fact.step.trailing_zeros()).min(16);
        let inside = (self.fact.rem % size + self.imm + start) % size;
        (inside + bytes <= size).then(|| (self.imm + start).saturating_sub(inside))
    }

    fn whole(&self, start: u32, bytes: u32) -> bool {
        self.covers(start, bytes) || self.block(start, bytes).is_some()
    }

    fn excess(&self, start: u32, bytes: u32) -> u32 {
        if let Some(rem) = self.fact.residue(self.step).filter(|_| self.covers(start, bytes)) {
            (rem + self.imm + start) / self.step * self.step
        } else {
            self.block(start, bytes).unwrap_or(self.imm + start + bytes - 1)
        }
    }
}

fn low_bit(value: u32) -> u32 {
    1 << value.trailing_zeros().min(4)
}

impl Span {
    fn chunk(&self, start: u32, left: u32, load: bool) -> Option<Chunk> {
        let at = (self.residue + start) % self.modulus;
        [16, 8, 4].into_iter().find_map(|fetch| {
            let bytes = if load && fetch == 16 && left == 12 { 12 } else { fetch };
            let fits = bytes <= left && self.modulus >= fetch && at.is_multiple_of(fetch)
                && self.limit.is_none_or(|limit| fetch == 4 || limit.whole(start, fetch));
            fits.then_some(Chunk { first: start, bytes, fetch })
        })
    }

    fn chunks(&self, bytes: u32, load: bool) -> Option<Vec<Chunk>> {
        let mut out = Vec::new();
        let mut start = 0;
        while start < bytes {
            let chunk = self.chunk(start, bytes - start, load)?;
            start += chunk.bytes;
            out.push(chunk);
        }
        Some(out)
    }

    fn at(&self, start: u32, live: u32) -> At {
        At {
            base: self.base,
            offset: self.offset,
            imm: self.imm + start,
            live,
            modulus: self.modulus,
            residue: (self.residue + start) % self.modulus,
        }
    }

    fn holds(&self, bytes: u32) -> bool {
        self.modulus >= bytes && self.residue.is_multiple_of(bytes)
    }
}

impl LoweringCtx<'_> {
    pub(super) fn guards_memory(&self) -> bool {
        self.opts.null_window() && self.reads_cannot_fault() && !self.code_space
            && self.space == crate::spirv::task::Space::Memory
    }

    fn joined_sum(&mut self, a: u32, b: u32) -> u32 {
        if self.b.const_u32_val(a) == Some(0) {
            return b;
        }
        if self.b.const_u32_val(b) == Some(0) {
            return a;
        }
        let word = self.b.ty_u32();
        self.b.emit_res(OP_I_ADD, word, &[a, b])
    }

    fn all_of(&mut self, gate: Option<u32>, more: u32) -> u32 {
        let flag = self.b.ty_bool();
        gate.map_or(more, |gate| self.b.emit_res(OP_LOGICAL_AND, flag, &[gate, more]))
    }

    pub(crate) fn window_high(&mut self, high: u32) -> u32 {
        let word = self.b.ty_u32();
        let most = self.b.const_u32(NULL_WINDOW_HIGH);
        self.b.glsl(word, GLSL_U_MIN, &[high, most])
    }

    pub(crate) fn window_address(&mut self, address: u32) -> u32 {
        if self.windowed.contains(&address) {
            return address;
        }
        let (low, high) = self.unpack_u64(address);
        let high = self.window_high(high);
        let at = self.pack_u64(low, high);
        self.windowed.insert(at);
        at
    }

    fn window_base(&mut self, w0: u32, w1: u32) -> u32 {
        let word = self.b.ty_u32();
        let mask = self.b.const_u32(0xffff);
        let high = self.b.emit_res(OP_BITWISE_AND, word, &[w1, mask]);
        let high = self.window_high(high);
        self.pack_u64(w0, high)
    }

    fn below(&mut self, span: &Span, start: u32, bytes: u32) -> u32 {
        let flag = self.b.ty_bool();
        let word = self.b.ty_u32();
        let Some(limit) = span.limit else {
            return span.gate.unwrap_or_else(|| self.b.const_bool(true));
        };
        let excess = limit.excess(start, bytes);
        let known = self.b.const_u32_val(limit.bytes);
        let bound = match (excess, known) {
            (0, _) => limit.bytes,
            (_, Some(bytes)) => self.b.const_u32(bytes.saturating_sub(excess)),
            _ => {
                let excess = self.b.const_u32(excess);
                let most = self.b.glsl(word, GLSL_U_MAX, &[limit.bytes, excess]);
                self.b.emit_res(OP_I_SUB, word, &[most, excess])
            }
        };
        let fits = match (limit.fact.constant(), self.b.const_u32_val(bound)) {
            (Some(at), Some(bound)) => self.b.const_bool(at < bound),
            _ => self.b.emit_res(OP_U_LESS_THAN, flag, &[limit.check, bound]),
        };
        self.all_of(span.gate, fits)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn guarded_span(
        &mut self,
        site: usize,
        known: KnownModes,
        [w0, w1, records]: [u32; 3],
        stride: u32,
        [vindex, voffset, soff]: [u32; 3],
        offset: u16,
        idxen: bool,
        active: u32,
    ) -> Option<Span> {
        if !self.guards_memory() {
            return None;
        }
        let source = self.table_views.sources.get(&site).copied();
        let (mode, step) = match source {
            Some(source) if source.constant() && !source.raw => (0, Some(16)),
            Some(Source { raw: true, .. }) => (3, Some(0)),
            Some(Source { stride, .. }) if stride >= 4 => (1, Some(stride)),
            _ => (known.oob_select?, known.stride),
        };
        let word = self.b.ty_u32();
        let flag = self.b.ty_bool();
        let facts = self.address_facts.get(&site).copied().unwrap_or(Address::ANY);
        let imm = u32::from(offset);
        let place = |ctx: &mut Self, value: u32, fact: Offset, max: u64| {
            if max + u64::from(imm) <= u64::from(u32::MAX) {
                (value, fact, imm)
            } else {
                let delta = ctx.b.const_u32(imm);
                (ctx.joined_sum(value, delta), fact.add(Offset::exact(imm)), 0)
            }
        };
        let sum = self.joined_sum(voffset, soff);
        let most = u64::from(facts.offset.max) + u64::from(facts.scalar.max);
        let (mut at, mut fact, imm_at) = place(self, sum, facts.offset.add(facts.scalar), most);
        let limit = match mode {
            0 => {
                let (check, fact, imm) = place(self, voffset, facts.offset, u64::from(facts.offset.max));
                let bytes = step.map_or(stride, |step| self.b.const_u32(step));
                Some(Limit { check, fact, imm, bytes, step: step.map_or(1, low_bit) })
            }
            3 => Some(Limit { check: at, fact, imm: imm_at, bytes: records, step: source.map_or(1, Source::length_step) }),
            _ => None,
        };
        let gate = match mode {
            3 => None,
            0 | 1 if idxen => Some(self.b.emit_res(OP_U_LESS_THAN, flag, &[vindex, records])),
            _ => {
                let zero = self.b.const_u32(0);
                Some(self.b.emit_res(OP_I_NOT_EQUAL, flag, &[records, zero]))
            }
        };
        let gate = gate.map_or(active, |gate| self.all_of(Some(active), gate));
        let mut align = source.map_or(if known.aligned_base { 4 } else { 1 }, |source| source.base_align(fact.align()));
        let base = if !idxen || step == Some(0) {
            self.window_base(w0, w1)
        } else if let Some(step) = step
            && source.is_some_and(|source| source.kind.is_some()) && mode < 2
            && u64::from(fact.max) + u64::from(imm_at) <= 0xffff
        {
            at = {
                let step = self.b.const_u32(step);
                self.b.nvk_imad(vindex, step, at)
            };
            fact = facts.index.scaled(step).add(fact);
            self.window_base(w0, w1)
        } else {
            let wide = self.b.ty_u64();
            let mask = self.b.const_u32(0xffff);
            let high = self.b.emit_res(OP_BITWISE_AND, word, &[w1, mask]);
            let start = self.pack_u64(w0, high);
            let index = self.b.emit_res(OP_U_CONVERT, wide, &[vindex]);
            let scale = match step {
                Some(step) => self.b.const_u64(u64::from(step)),
                None => self.b.emit_res(OP_U_CONVERT, wide, &[stride]),
            };
            let row = self.b.emit_res(OP_I_MUL, wide, &[index, scale]);
            let row = self.b.emit_res(OP_I_ADD, wide, &[start, row]);
            align = align.min(step.map_or(if known.aligned_stride { 4 } else { 1 }, low_bit));
            self.window_address(row)
        };
        let modulus = align.min(16).min(low_bit(fact.step));
        let residue = (fact.rem % modulus + imm_at) % modulus;
        Some(Span { base, offset: at, imm: imm_at, modulus, residue, gate: Some(gate), limit })
    }

    fn read_order(&self, site: usize) -> Order {
        if self.coherent {
            return Order::Coherent;
        }
        let fixed = self.table_views.sources.get(&site).is_some_and(|source| source.immutable);
        match self.nvk_loads {
            _ if fixed => Order::Invariant,
            crate::spirv::nvk::Loads::Invariant => Order::Invariant,
            crate::spirv::nvk::Loads::Mutable => Order::Local,
            _ => Order::Shared,
        }
    }

    fn read_span(&mut self, span: &Span, words: u32, order: Order) -> Option<Vec<u32>> {
        let chunks = span.chunks(4 * words, true)?;
        let mut out = Vec::with_capacity(words as usize);
        for chunk in chunks {
            let live = self.below(span, chunk.first, chunk.fetch);
            let at = span.at(chunk.first, live);
            let mut read = self.nvk_read(at, chunk.fetch, order, false);
            read.truncate(chunk.bytes as usize / 4);
            out.extend(read);
        }
        Some(out)
    }

    pub(super) fn guarded_load(&mut self, site: usize, name: &str, span: &Span, count: usize) -> Option<Vec<u32>> {
        let order = self.read_order(site);
        if name.contains("dword") {
            return self.read_span(span, count as u32, order);
        }
        let bytes = if name.contains("byte") { 1 } else { 2 };
        if !span.holds(bytes) {
            return None;
        }
        let live = self.below(span, 0, bytes);
        let at = span.at(0, live);
        Some(self.nvk_read(at, bytes, order, name.contains("_sbyte") || name.contains("_sshort")))
    }

    pub(super) fn guarded_store(&mut self, name: &str, span: &Span, values: &[u32]) -> bool {
        let coherent = self.coherent;
        if name.contains("dword") {
            let Some(chunks) = span.chunks(4 * values.len() as u32, false) else { return false };
            for chunk in chunks {
                let live = self.below(span, chunk.first, chunk.bytes);
                let at = span.at(chunk.first, live);
                let first = chunk.first as usize / 4;
                self.nvk_write(at, &values[first..first + chunk.bytes as usize / 4], chunk.bytes, coherent);
            }
            return true;
        }
        let bytes = if name.contains("byte") { 1 } else { 2 };
        if !span.holds(bytes) {
            return false;
        }
        let live = self.below(span, 0, bytes);
        let value = if name.contains("_d16_hi") {
            let word = self.b.ty_u32();
            let shift = self.b.const_u32(16);
            self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, word, &[values[0], shift])
        } else {
            values[0]
        };
        self.nvk_write(span.at(0, live), &[value], bytes, coherent);
        true
    }

    pub(super) fn guarded_place(&mut self, span: &Span, bytes: u32) -> (u32, u32) {
        let wide = self.b.ty_u64();
        let live = self.below(span, 0, bytes);
        let offset = self.b.emit_res(OP_U_CONVERT, wide, &[span.offset]);
        let mut at = self.b.emit_res(OP_I_ADD, wide, &[span.base, offset]);
        if span.imm != 0 {
            let imm = self.b.const_u64(u64::from(span.imm));
            at = self.b.emit_res(OP_I_ADD, wide, &[at, imm]);
        }
        self.windowed.insert(at);
        (live, at)
    }

    pub(crate) fn guarded_scalar_words(
        &mut self,
        site: usize,
        [w0, w1, records]: [u32; 3],
        soffset: &Operand,
        offset: i32,
        dwords: u8,
    ) -> Option<Vec<u32>> {
        if !self.guards_memory() || self.coherent || !self.scalar_cache_only || offset < 0 {
            return None;
        }
        let word = self.b.ty_u32();
        let source = self.table_views.sources.get(&site).copied();
        let fact = self.address_facts.get(&site).map_or(Offset::ANY, |facts| facts.scalar);
        let imm = offset as u32 & !3;
        let count = u32::from(dwords);
        if self.opts.constant_buffers()
            && source.is_some_and(|source| source.constant() && !source.raw)
            && let Some(first) = fact.constant().and_then(|soff| (soff & !3).checked_add(imm))
            && first.checked_add(4 * count).is_some_and(|end| end <= CONSTANT_BYTES)
        {
            let mut out = Vec::with_capacity(count as usize);
            for k in (0..count).step_by(4) {
                out.extend(self.nvk_constant([w0, w1, records], first + 4 * k, (count - k).min(4)));
            }
            return Some(out);
        }
        let dword = self.b.const_u32(!3);
        let align = source.map_or(1, |source| source.base_align(4));
        let w0 = if align >= 4 { w0 } else { self.b.emit_res(OP_BITWISE_AND, word, &[w0, dword]) };
        let base = self.window_base(w0, w1);
        let soff = self.read_op_u32(soffset);
        let (soff, fact) = if fact.align() >= 4 {
            (soff, fact)
        } else {
            (self.b.emit_res(OP_BITWISE_AND, word, &[soff, dword]), fact.dwords())
        };
        let bytes = match source {
            Some(source) if source.constant() && !source.raw => {
                let shift = self.b.const_u32(4);
                self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, word, &[records, shift])
            }
            Some(Source { raw: true, .. }) => records,
            Some(Source { stride, .. }) if stride >= 4 => {
                let stride = self.b.const_u32(stride);
                self.b.emit_res(OP_I_MUL, word, &[records, stride])
            }
            _ => {
                let vsharp = self.decode_sbuffer_vsharp([w0, w1, records]);
                let flag = self.b.ty_bool();
                let zero = self.b.const_u32(0);
                let most = self.b.const_u32(u32::MAX);
                let strided = self.b.emit_res(OP_LOGICAL_NOT, flag, &[vsharp.unstrided]);
                let over = self.b.emit_res(OP_I_NOT_EQUAL, flag, &[vsharp.scaled_hi, zero]);
                let over = self.b.emit_res(OP_LOGICAL_AND, flag, &[strided, over]);
                self.b.select(word, over, most, vsharp.limit_lo)
            }
        };
        let modulus = align.clamp(4, 16).min(low_bit(fact.step));
        let step = source.map_or(1, Source::length_step);
        let span = Span {
            base,
            offset: soff,
            imm,
            modulus,
            residue: (fact.rem % modulus + imm) % modulus,
            gate: None,
            limit: Some(Limit { check: soff, fact, imm, bytes, step }),
        };
        self.read_span(&span, count, Order::Uniform)
    }

    pub(crate) fn guarded_pointer_words(
        &mut self,
        site: usize,
        pointer: &Operand,
        [start, address]: [u32; 2],
        offset: i32,
        soffset: &Operand,
        dwords: u8,
        slot: bool,
    ) -> Option<Vec<u32>> {
        if !self.guards_memory() || self.coherent || !self.scalar_cache_only || offset < 0 {
            return None;
        }
        let table = self.table_views.table_pointers.contains(&site);
        let exact = self.address_facts.get(&site).map_or(Offset::ANY, |facts| facts.scalar);
        let fact = exact.dwords();
        let displacement = offset as u32 & !3;
        let mut stepped = false;
        let (mut base, imm) = if table && exact == fact
            && let Operand::Scalar { code, .. } = *pointer
        {
            stepped = fact.residue(16) == Some(0);
            let wide = self.b.ty_u64();
            let low = self.read_sgpr(code);
            let mut base = self.b.emit_res(OP_U_CONVERT, wide, &[low]);
            if fact.constant() != Some(0) {
                let more = self.read_op_u32(soffset);
                let more = self.b.emit_res(OP_U_CONVERT, wide, &[more]);
                base = self.b.emit_res(OP_I_ADD, wide, &[base, more]);
            }
            (base, displacement)
        } else if self.table_views.low_pointers.contains(&site) {
            (start, displacement)
        } else {
            (self.window_address(address), 0)
        };
        let (modulus, residue) = if slot && imm % 16 == 0 {
            if !stepped {
                let wide = self.b.ty_u64();
                let whole = self.b.const_u64(!15);
                base = self.b.emit_res(OP_BITWISE_AND, wide, &[base, whole]);
            }
            (16, 0)
        } else {
            let modulus = if table { low_bit(fact.step) } else { 4 };
            (modulus, (fact.rem % modulus + displacement) % modulus)
        };
        let zero = self.b.const_u32(0);
        let span = Span {
            base,
            offset: zero,
            imm,
            modulus,
            residue,
            gate: None,
            limit: None,
        };
        self.read_span(&span, u32::from(dwords), Order::Uniform)
    }

    fn shared_starts(name: &str, [first, second]: [u8; 2]) -> ([u32; 2], usize) {
        let wide = if name.ends_with("_b64") { 2 } else { 1 };
        if name.contains("2st64_") {
            ([first, second].map(|at| u32::from(at) * 256 * wide), 2)
        } else if name.contains("2_b") {
            ([first, second].map(|at| u32::from(at) * 4 * wide), 2)
        } else {
            ([u32::from(first) | u32::from(second) << 8, 0], 1)
        }
    }

    fn shared_words(name: &str) -> u32 {
        if name.contains("_b128") {
            4
        } else if name.contains("_b96") {
            3
        } else if name.contains("64") && !name.contains("2st64_b32") {
            2
        } else {
            1
        }
    }

    pub(super) fn shared_fits(&self, site: usize, name: &str, first: u8, second: u8) -> bool {
        let (starts, n) = Self::shared_starts(name, [first, second]);
        let fact = self.address_facts.get(&site).map_or(Offset::ANY, |facts| facts.offset);
        let last = starts[..n].iter().copied().max().unwrap_or(0) + 4 * Self::shared_words(name);
        u64::from(fact.max) + u64::from(last) <= 4 * u64::from(self.lds_dwords)
    }

    pub(super) fn shared_address(&mut self, site: usize, name: &str, base: u32) -> u32 {
        if !name.starts_with("ds_read") {
            return base;
        }
        let fact = self.address_facts.get(&site).map_or(Offset::ANY, |facts| facts.offset);
        let active = self.exec_active();
        let word = self.b.ty_u32();
        let still = self.b.const_u32(fact.rem % low_bit(fact.step));
        self.b.select(word, active, base, still)
    }

    pub(super) fn guarded_shared(
        &mut self,
        site: usize,
        name: &str,
        base: u32,
        dst: Option<Operand>,
        data: &[Operand],
        offsets: [u8; 2],
    ) -> bool {
        let read = matches!(name, "ds_read_b32" | "ds_read_b64" | "ds_read_b96" | "ds_read_b128" | "ds_read2_b32" | "ds_read2_b64" | "ds_read2st64_b32" | "ds_read2st64_b64");
        let write = matches!(name, "ds_write_b32" | "ds_write_b64" | "ds_write_b96" | "ds_write_b128" | "ds_write2_b32" | "ds_write2_b64" | "ds_write2st64_b32" | "ds_write2st64_b64");
        let fact = self.address_facts.get(&site).map_or(Offset::ANY, |facts| facts.offset);
        let (starts, n) = Self::shared_starts(name, offsets);
        if !read && !write || fact.align() < 4 || starts.iter().any(|start| start % 4 != 0)
            || !self.lds_dwords.is_multiple_of(4) || write && !self.lds_bounded && !self.lds_sink
        {
            return false;
        }
        let words = Self::shared_words(name);
        if read {
            let Some(Operand::Vector { reg, .. }) = dst else { return false };
            let mut out = Vec::new();
            let mut done = 0;
            if n == 2 && starts[1] == starts[0] + 4 * words {
                out = self.shared_chunks(base, fact, starts[0], 2 * words, None);
                done = 2;
            }
            for &start in &starts[done..n] {
                out.extend(self.shared_chunks(base, fact, start, words, None));
            }
            self.write_vgprs(reg, out);
            return true;
        }
        let mut values = Vec::new();
        for op in &data[..n.min(data.len())] {
            let Operand::Vector { reg, .. } = *op else { return false };
            values.extend(self.read_vgprs(reg, words as usize));
        }
        if values.len() != n * words as usize {
            return false;
        }
        self.emit_guarded(|ctx| {
            if n == 2 && starts[1] == starts[0] + 4 * words {
                ctx.shared_chunks(base, fact, starts[0], 2 * words, Some(&values));
                return;
            }
            for (k, &start) in starts[..n].iter().enumerate() {
                let first = k * words as usize;
                ctx.shared_chunks(base, fact, start, words, Some(&values[first..first + words as usize]));
            }
        });
        true
    }

    fn shared_chunks(&mut self, base: u32, fact: Offset, start: u32, words: u32, values: Option<&[u32]>) -> Vec<u32> {
        let word = self.b.ty_u32();
        let flag = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let total = self.b.const_u32(4 * self.lds_dwords);
        let modulus = low_bit(fact.step);
        let mut out = Vec::new();
        let mut at = 0;
        while at < 4 * words {
            let residue = (fact.rem % modulus + start + at) % modulus;
            let left = 4 * words - at;
            let fetch = [16, 8, 4].into_iter().find(|&size| {
                modulus >= size && residue.is_multiple_of(size)
                    && (left >= size || size == 16 && left == 12 && values.is_none())
            }).unwrap_or(4);
            let bytes = fetch.min(left);
            let align = [modulus, residue];
            let (place, imm, inside) = if self.lds_bounded {
                (base, start + at, None)
            } else {
                let delta = self.b.const_u32(start + at);
                let place = self.joined_sum(base, delta);
                let inside = self.b.emit_res(OP_U_LESS_THAN, flag, &[place, total]);
                let other = self.b.const_u32(residue + if values.is_some() { 4 * self.lds_dwords } else { 0 });
                (self.b.select(word, inside, place, other), 0, Some(inside))
            };
            let first = at as usize / 4;
            if let Some(values) = values {
                self.nvk_shared_write(place, imm, &values[first..first + bytes as usize / 4], align);
            } else {
                let read = self.nvk_shared_read(place, imm, fetch / 4, align);
                for value in read.into_iter().take(bytes as usize / 4) {
                    out.push(match inside {
                        Some(inside) => self.b.select(word, inside, value, zero),
                        None => value,
                    });
                }
            }
            at += bytes;
        }
        out
    }
}
