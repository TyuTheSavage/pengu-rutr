use super::build::{Lane, Reg};
use super::ir::*;
use crate::gfx10::{Operand, Valu};
use crate::spirv::indexed_abi::IMG_NUMBER_WORD;
use crate::spirv::{
    CHILD_HASH, CHILD_PROBES, CHILD_SLOTS, PACKED_PROBES, PACKED_SLOTS, RAW_REFLECTION_FRAME, SUN_BIAS_WORD, SUN_INSET,
    ShaderStage, TREE_FADE_WORD, c2, raw_reflections, tree, tree_child,
};

const TREE_TABLE_WORD: u32 = TREE_FADE_WORD + 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Own {
    Found,
    Root,
    Near,
    Last,
    Key(u8),
    Covered,
    Pixel,
    Base,
    Toward,
    Width,
}

impl Lane<'_> {
    pub fn ours(&mut self) {
        if self.opts.stage != ShaderStage::Compute {
            return;
        }
        if self.raw.is_some() {
            self.raw_reflections();
        }
        if !self.cone.is_empty() {
            self.sun_cone();
        }
        if self.opts.child_fade {
            self.child_fade();
        }
        if self.opts.tree_fade {
            self.tree_fade();
        }
    }

    pub fn own(&mut self, which: Own) -> V {
        self.read(Reg::Own(which))
    }

    pub fn set_own(&mut self, which: Own, v: V) {
        let v = self.f.cast(v, Ty::U32);
        self.define(Reg::Own(which), v);
    }

    pub fn float_at(&mut self, reg: Reg) -> V {
        let word = self.read(reg);
        self.f.cast(word, Ty::F32)
    }

    pub fn by(&mut self, op: Op, a: V, k: u32) -> V {
        let k = self.f.word(k);
        self.f.u(op, &[a, k])
    }

    pub fn scaled(&mut self, a: V, k: f32) -> V {
        let k = self.f.float(k);
        self.f.f(Op::FMul, &[a, k])
    }

    pub fn minus(&mut self, a: V, b: V) -> V {
        let b = self.f.f(Op::FNeg, &[b]);
        self.f.f(Op::FAdd, &[a, b])
    }

    pub fn same(&mut self, a: V, k: u32) -> V {
        let k = self.f.word(k);
        self.f.b(Op::UCmp(Cmp::Eq), &[a, k])
    }

    fn differs(&mut self, a: V, k: u32) -> V {
        let k = self.f.word(k);
        self.f.b(Op::UCmp(Cmp::Ne), &[a, k])
    }

    fn pushed(&mut self, word: u32) -> V {
        self.f.u(Op::Push(word as u8), &[])
    }

    fn pushed_float(&mut self, word: u32) -> V {
        let bits = self.pushed(word);
        self.f.cast(bits, Ty::F32)
    }

    pub fn enter(&mut self, cond: V) -> At {
        let (then, join) = (self.block(), self.block());
        self.f.end(self.at, End::If(cond, then, join));
        self.seal(then);
        self.at = then;
        join
    }

    pub fn leave(&mut self, join: At) {
        self.f.end(self.at, End::Jump(join));
        self.seal(join);
        self.at = join;
    }

    fn table_words(&mut self, at: V, dwords: u8, align: u8) -> Vec<V> {
        let inside = self.f.yes(true);
        let load = self.f.anchor(self.at, Op::Memory { dwords, align, coherent: false, fixed: false }, Ty::Words(dwords), &[at, inside]);
        (0..dwords).map(|k| self.f.part(load, k)).collect()
    }

    fn first_match(&mut self, armed: V, can: V, count: u32, mut probe: impl FnMut(&mut Self, u32) -> (V, V, V)) -> V {
        let zero = self.f.word(0);
        self.set_own(Own::Found, zero);
        let mut joins = vec![self.enter(armed)];
        let mut go = can;
        for k in 0..count {
            joins.push(self.enter(go));
            let (hit, empty, value) = probe(self, k);
            let found = self.f.select(hit, value, zero);
            self.set_own(Own::Found, found);
            let over = self.f.or(hit, empty);
            go = self.f.not(over);
        }
        for join in joins.into_iter().rev() {
            self.leave(join);
        }
        self.own(Own::Found)
    }

    fn trees_reach_further(&mut self) -> V {
        let scale = self.pushed_float(TREE_FADE_WORD);
        let one = self.f.float(1.0);
        self.f.b(Op::FCmp(Cmp::Gt, true), &[scale, one])
    }

    fn tree_table(&mut self) -> (V, V) {
        let [low, high] = [0, 1].map(|k| self.pushed(TREE_TABLE_WORD + k));
        let any = self.f.u(Op::Or, &[low, high]);
        let present = self.differs(any, 0);
        let further = self.trees_reach_further();
        (self.f.pure(Op::Join64, Ty::U64, &[low, high]), self.f.and(present, further))
    }

    fn tree_cutoff(&mut self) -> V {
        let (base, armed) = self.tree_table();
        let key = self.own(Own::Root);
        let (exec, some) = (self.exec(), self.differs(key, 0));
        let can = self.f.and(exec, some);
        let mut slot = self.by(Op::Shr, key, PACKED_SLOTS.leading_zeros() + 1);
        let step = self.by(Op::Or, key, 1);
        self.first_match(armed, can, PACKED_PROBES, |s, _| {
            let bytes = s.by(Op::Shl, slot, 3);
            let at = s.f.pure(Op::Add64, Ty::U64, &[base, bytes]);
            let entry = s.table_words(at, 2, 8);
            let hit = s.f.b(Op::UCmp(Cmp::Eq), &[key, entry[0]]);
            let empty = s.same(entry[0], 0);
            let next = s.f.u(Op::IAdd, &[slot, step]);
            slot = s.by(Op::And, next, PACKED_SLOTS - 1);
            (hit, empty, entry[1])
        })
    }

    fn tree_fade(&mut self) {
        match self.offset {
            tree::ROOT => {
                let (least, most) = (self.f.float(0.0), self.f.float(tree::KEY_MOST));
                let [x, y, z] = tree::KEY.map(|(reg, scale, bias, factor)| {
                    let v = self.float_at(Reg::Word(reg));
                    let v = self.scaled(v, scale);
                    let bias = self.f.float(bias);
                    let v = self.f.f(Op::FAdd, &[v, bias]);
                    let v = self.f.f(Op::FMax, &[v, least]);
                    let v = self.f.f(Op::FMin, &[v, most]);
                    let v = self.f.u(Op::FToU, &[v]);
                    self.by(Op::IMul, v, factor)
                });
                let key = self.f.u(Op::Xor, &[x, y]);
                let key = self.f.u(Op::Xor, &[key, z]);
                self.set_own(Own::Root, key);
            }
            tree::NEAR => {
                let cutoff = self.tree_cutoff();
                self.set_own(Own::Near, cutoff);
                let hit = self.differs(cutoff, 0);
                let end = self.f.cast(cutoff, Ty::F32);
                let back = self.f.float(-tree::SPAN);
                let start = self.f.f(Op::FAdd, &[end, back]);
                let stock = self.float_at(Reg::Word(16));
                let near = self.f.f(Op::FMin, &[start, stock]);
                let near = self.f.select(hit, near, stock);
                self.write(16, near);
            }
            tree::DISTANCE => {
                let cutoff = self.own(Own::Near);
                let hit = self.differs(cutoff, 0);
                let end = self.f.cast(cutoff, Ty::F32);
                let distance = self.float_at(Reg::Word(21));
                let left = self.minus(end, distance);
                let ramp = self.scaled(left, 1.0 / tree::SPAN);
                let t = self.f.f(Op::FSat, &[ramp]);
                let square = self.f.f(Op::FMul, &[t, t]);
                let twice = self.f.f(Op::FAdd, &[t, t]);
                let three = self.f.float(3.0);
                let slope = self.minus(three, twice);
                let fade = self.f.f(Op::FMul, &[square, slope]);
                let byte = self.scaled(fade, 255.0);
                let none = self.f.float(0.0);
                let byte = self.f.select(hit, byte, none);
                self.set_own(Own::Near, byte);
            }
            tree::PACK => {
                let near = self.own(Own::Near);
                let near = self.f.cast(near, Ty::F32);
                let stock = self.float_at(Reg::Word(5));
                let stronger = self.f.b(Op::FCmp(Cmp::Gt, true), &[near, stock]);
                let further = self.trees_reach_further();
                let stronger = self.f.and(stronger, further);
                let byte = self.f.select(stronger, near, stock);
                self.write(5, byte);
            }
            _ => {}
        }
    }

    fn child_fade(&mut self) {
        match self.offset {
            tree_child::ROOT => {
                for (k, reg) in (0..).zip(tree_child::KEY) {
                    let word = self.read(Reg::Word(reg));
                    self.set_own(Own::Key(k), word);
                }
                let none = self.f.word(0);
                self.set_own(Own::Covered, none);
            }
            tree_child::PRIMARY => {
                let (last, width) = (self.read(Reg::Scalar(18)), self.read(Reg::Scalar(101)));
                let current = self.read(Reg::Word(3));
                let marked = self.same(width, (-0.0f32).to_bits());
                let one = self.f.word(1);
                let several = self.f.b(Op::UCmp(Cmp::Gt), &[last, one]);
                let further = self.trees_reach_further();
                let direct = self.f.and(marked, several);
                let direct = self.f.and(direct, further);
                let none = self.f.word(0);
                let slot = self.f.select(direct, last, none);
                self.set_own(Own::Last, slot);
                let coarse = self.differs(current, 0);
                let redirect = self.f.and(direct, coarse);
                let primary = self.f.select(redirect, last, current);
                self.write(3, primary);
            }
            tree_child::SECONDARY => {
                let last = self.own(Own::Last);
                let current = self.read(Reg::Word(3));
                let (direct, first) = (self.differs(last, 0), self.same(current, 0));
                let redirect = self.f.and(direct, first);
                let before = self.by(Op::ISub, last, 1);
                let source = self.f.select(redirect, before, current);
                self.write(3, source);
            }
            tree_child::COVERED => {
                let (exec, bit, none) = (self.exec(), self.read(Reg::Word(6)), self.f.word(0));
                let bit = self.f.select(exec, bit, none);
                self.set_own(Own::Covered, bit);
            }
            tree_child::RAMP => self.child_weight(8, true),
            tree_child::WEIGHT => self.child_weight(6, false),
            _ => {}
        }
    }

    fn child_weight(&mut self, reg: u8, ramp: bool) {
        let (base, armed) = self.tree_table();
        let mut can = self.exec();
        if !ramp {
            let covered = self.own(Own::Covered);
            let covered = self.same(covered, 1);
            can = self.f.and(can, covered);
        }
        let key: [V; 4] = std::array::from_fn(|k| self.own(Own::Key(k as u8)));
        let mut hash = self.f.word(0);
        for (word, factor) in key.into_iter().zip(CHILD_HASH) {
            let term = self.by(Op::IMul, word, factor);
            hash = self.f.u(Op::Xor, &[hash, term]);
        }
        let first = self.by(Op::Shr, hash, CHILD_SLOTS.leading_zeros() + 1);
        let step = self.by(Op::Or, hash, 1);
        let payload = self.first_match(armed, can, CHILD_PROBES, |s, k| {
            let more = s.by(Op::IMul, step, k);
            let index = s.f.u(Op::IAdd, &[first, more]);
            let index = s.by(Op::And, index, CHILD_SLOTS - 1);
            let bytes = s.by(Op::IMul, index, tree_child::ENTRY_BYTES);
            let at = s.f.pure(Op::Add64, Ty::U64, &[base, bytes]);
            let entry = s.table_words(at, 4, 4);
            let sixteen = s.f.word(16);
            let at = s.f.pure(Op::Add64, Ty::U64, &[at, sixteen]);
            let cutoff = s.table_words(at, 1, 4)[0];
            let tag = entry[3];
            let mut hit = s.f.yes(true);
            for (k, &word) in key.iter().enumerate() {
                let held = if k == 3 { s.by(Op::Shr, tag, 8) } else { entry[k] };
                let same = s.f.b(Op::UCmp(Cmp::Eq), &[held, word]);
                hit = s.f.and(hit, same);
            }
            let any = s.f.u(Op::Or, &[tag, cutoff]);
            let empty = s.same(any, 0);
            let value = if ramp { cutoff } else { s.by(Op::And, tag, 255) };
            (hit, empty, value)
        });
        let hit = self.differs(payload, 0);
        let weight = if ramp {
            let squared = self.float_at(Reg::Word(11));
            let distance = self.f.f(Op::Sqrt, &[squared]);
            let end = self.f.cast(payload, Ty::F32);
            let back = self.f.float(-tree::SPAN);
            let start = self.f.f(Op::FAdd, &[end, back]);
            let past = self.minus(distance, start);
            let past = self.scaled(past, 1.0 / tree::SPAN);
            self.f.f(Op::FSat, &[past])
        } else {
            let byte = self.f.word(255);
            let rest = self.f.u(Op::ISub, &[byte, payload]);
            let rest = self.f.f(Op::UToF, &[rest]);
            self.scaled(rest, 1.0 / 255.0)
        };
        let stock = self.float_at(Reg::Word(reg));
        let weight = self.f.select(hit, weight, stock);
        self.write(reg, weight);
    }

    fn raw_reflections(&mut self) {
        let Some(edits) = self.raw else { return };
        let at = self.offset;
        if at == raw_reflections::PIXEL && !edits.rays.is_empty() {
            let [x, y] = [4, 5].map(|reg| self.read(Reg::Word(reg)));
            let y = self.by(Op::Shl, y, 16);
            let pixel = self.f.u(Op::Or, &[x, y]);
            self.set_own(Own::Pixel, pixel);
        }
        if let Some(&(.., reg, value, bits)) = edits.holds.iter().find(|hold| hold.0 == at) {
            let value = self.f.word(value);
            self.raw_choice(bits, reg, value);
        }
        if let Some((attempt, &(_, regs))) = edits.rays.iter().enumerate().find(|(_, ray)| ray.0 == at) {
            let pair = self.random_pair(attempt as u32);
            for (reg, value) in regs.into_iter().zip(pair) {
                self.raw_choice(raw_reflections::ALWAYS, reg, value);
            }
        }
    }

    fn raw_choice(&mut self, bits: u32, reg: u8, value: V) {
        let frame = self.pushed(RAW_REFLECTION_FRAME);
        let asked = self.by(Op::And, frame, bits);
        let raw = self.differs(asked, 0);
        let stock = self.read(Reg::Word(reg));
        let value = self.f.cast(value, Ty::U32);
        let value = self.f.select(raw, value, stock);
        self.write(reg, value);
    }

    fn random_pair(&mut self, attempt: u32) -> [V; 2] {
        let attempt = self.f.word(attempt);
        let pixel = self.own(Own::Pixel);
        let frame = self.pushed(RAW_REFLECTION_FRAME);
        let [scale, step] = raw_reflections::MIX;
        let mut v = [pixel, attempt, frame].map(|word| {
            let word = self.by(Op::IMul, word, scale);
            self.by(Op::IAdd, word, step)
        });
        for round in 0..2 {
            for (to, a, b) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] {
                let product = self.f.u(Op::IMul, &[v[a], v[b]]);
                v[to] = self.f.u(Op::IAdd, &[v[to], product]);
            }
            if round == 0 {
                v = v.map(|word| {
                    let high = self.by(Op::Shr, word, 16);
                    self.f.u(Op::Xor, &[word, high])
                });
            }
        }
        [v[0], v[1]].map(|word| {
            let bits = self.by(Op::Shr, word, 8);
            let value = self.f.f(Op::UToF, &[bits]);
            self.scaled(value, 1.0 / 65536.0)
        })
    }

    pub fn sun_mask(&mut self, v: &Valu, original: V, add: bool) -> V {
        if !self.opts.long_sun_depth || !v.clamp {
            return original;
        }
        let Some(reg) = c2::mask_register(self.code, self.offset as u32) else { return original };
        let mut edge = self.float_at(Reg::Word(reg));
        if add {
            let [scale, offset] = c2::MASK_EDGE;
            let scaled = self.scaled(edge, scale);
            let offset = self.f.float(offset);
            edge = self.f.f(Op::FAdd, &[scaled, offset]);
        }
        let (factor, one) = (self.pushed_float(SUN_BIAS_WORD), self.f.float(1.0));
        let extended = self.f.b(Op::FCmp(Cmp::Lt, true), &[factor, one]);
        self.f.select(extended, edge, original)
    }

    pub fn sun_cascade(&mut self, mask: V, selected: V) -> V {
        if !self.opts.long_sun_depth {
            return selected;
        }
        let Some(scores) = c2::edge_registers(self.code, self.offset as u32) else { return selected };
        let [edge, limit, inner] = scores.map(|reg| self.float_at(Reg::Word(reg)));
        let (enabled, inset) = (self.pushed(c2::INSET_WORD), self.pushed_float(c2::INSET_WORD));
        let enabled = self.differs(enabled, 0);
        let threshold = self.minus(limit, inset);
        let rim = self.f.b(Op::FCmp(Cmp::Ge, true), &[edge, threshold]);
        let one = self.f.float(1.0);
        let far = self.f.b(Op::FCmp(Cmp::Gt, true), &[inner, one]);
        let middle = self.same(selected, 2);
        let outer = self.by(Op::And, mask, 8);
        let eligible = self.differs(outer, 0);
        let change = [middle, eligible, far, rim].into_iter().fold(enabled, |all, on| self.f.and(all, on));
        let three = self.f.word(3);
        self.f.select(change, three, selected)
    }

    pub fn sun_margin(&mut self, v: &Valu, distance: V) -> V {
        if !self.opts.long_sun_depth || v.neg & 1 == 0 {
            return distance;
        }
        let Some(site) = c2::caster_site(self.code, self.offset) else { return distance };
        let inset = self.pushed(c2::INSET_WORD);
        let enabled = self.same(inset, SUN_INSET.to_bits());
        let [count, flags] = [site.count, site.flags].map(|code| self.read(Reg::Scalar(code)));
        let [regions, mode] = c2::FOUR_REGIONS;
        let (regions, mode) = (self.same(count, regions), self.same(flags, mode));
        let known = self.f.and(regions, mode);
        let active = self.f.and(enabled, known);
        let radius = self.float_at(Reg::Scalar(site.radius));
        let margin = self.scaled(radius, site.shrink);
        let adjusted = self.f.f(Op::FAdd, &[distance, margin]);
        self.f.select(active, adjusted, distance)
    }

    pub fn sun_bias(&mut self, bytes: u8, offset: u16, word: V) -> V {
        if !self.opts.long_sun_depth || !c2::bias_load(self.code, self.offset, offset) {
            return word;
        }
        let bytes = self.read(Reg::Word(bytes));
        let outer = self.same(bytes, c2::OUTER_BYTES);
        let (value, factor) = (self.f.cast(word, Ty::F32), self.pushed_float(SUN_BIAS_WORD));
        let adjusted = self.f.f(Op::FMul, &[value, factor]);
        self.f.select(outer, adjusted, value)
    }

    pub fn sun_center(&mut self, name: &str, source: &Operand) -> Option<u8> {
        if !self.opts.separate_sun_depth || !matches!(name, "image_sample_lz" | "image_sample_c_lz") {
            return None;
        }
        c2::atlas_center(self.code, self.offset, *source)
    }

    pub fn sun_tile(&mut self, args: &mut [V], center: u8) {
        let view = [0, 1, 2, 3, 4, 5, 6, 7].map(|k| self.pushed(c2::DESCRIPTOR + k));
        let (first, number) = (view[0], self.picture(&view, IMG_NUMBER_WORD));
        let [x, y] = [center, center + 1].map(|reg| self.float_at(Reg::Word(reg)));
        let [start, end] = c2::TILE_ROWS.map(|row| self.f.float(row));
        let armed = self.differs(first, 0);
        let below = self.f.b(Op::FCmp(Cmp::Ge, true), &[y, start]);
        let above = self.f.b(Op::FCmp(Cmp::Lt, true), &[y, end]);
        let inside = self.f.and(below, above);
        let own = self.f.and(armed, inside);
        let across = self.f.f(Op::FAdd, &[x, args[2]]);
        let across = self.scaled(across, 0.5);
        let (from, to) = (self.minus(y, start), self.minus(args[3], start));
        let down = self.f.f(Op::FAdd, &[from, to]);
        let down = self.scaled(down, 2.0);
        for (at, v) in [(0, number), (2, across), (3, down)] {
            args[at] = self.f.select(own, v, args[at]);
        }
    }
}
