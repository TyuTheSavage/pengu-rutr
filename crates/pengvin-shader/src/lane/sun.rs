use super::Refused;
use super::build::{EXEC, Lane, Reg};
use super::ir::*;
use super::mem::Slot;
use super::ours::Own;
use super::rays::{COMMIT, Ray};
use crate::spirv::indexed_abi::{IMG_NUMBER_WORD, SDIM_2D};
use crate::spirv::sun_alpha::{
    CHOICE, ConeRead, FLAGS, INDICES, LAYER_STREAM, LAYERS, PALETTE, RECORDS, Row, SAMPLER, SunWalk, TEXTURE, THRESHOLD,
    UV_SCALE, UV_SCALE_OFFSET, UV_STREAMS, VERTICES,
};

#[derive(Clone, Copy)]
struct Buffer {
    base: V,
    size: V,
    stride: V,
}

impl Lane<'_> {
    fn between(&mut self, from: V, to: V, at: V) -> V {
        let span = self.minus(to, from);
        self.f.f(Op::Fma, &[at, span, from])
    }

    pub fn sun_cone(&mut self) {
        match self.cone.get(&self.offset).copied() {
            Some(ConeRead::Lerp { row, f, x }) => {
                let [to, from] = [x, x + 1].map(|code| self.float_at(Reg::Scalar(code)));
                let at = self.float_at(Reg::Word(f));
                let radius = self.between(from, to, at);
                if row == Row::Blend {
                    self.set_own(Own::Toward, radius);
                    return;
                }
                let width = self.f.f(Op::FAdd, &[radius, radius]);
                self.set_own(Own::Base, radius);
                self.set_own(Own::Width, width);
            }
            Some(ConeRead::Blend { g }) => {
                let at = self.float_at(Reg::Word(g));
                let [base, toward, stock] = [Own::Base, Own::Toward, Own::Width].map(|which| self.float_at(Reg::Own(which)));
                let radius = self.between(base, toward, at);
                let width = self.f.f(Op::FAdd, &[radius, radius]);
                let exec = self.exec();
                let width = self.f.select(exec, width, stock);
                self.set_own(Own::Width, width);
            }
            None => {}
        }
    }

    pub fn sun_decide(&mut self, query: usize, walk: SunWalk) -> Result<(), Refused> {
        let yes = self.f.yes(true);
        if walk == SunWalk::Continuation {
            self.define(COMMIT, yes);
            return Ok(());
        }
        self.define(Reg::Mask(EXEC), yes);
        let zero = self.f.word(0);
        let [table, heap] = [4, 6].map(|code| self.initial.get(&Reg::Scalar(code)).copied().unwrap_or(zero));
        let records = self.sun_table(table, RECORDS);
        let [contribution, geometry] = [Ray::Offset, Ray::Geometry].map(|what| self.ray_get(query, false, what, None));
        let index = self.f.u(Op::IAdd, &[geometry, contribution]);
        let own = self.f.u(Op::IMul, &[index, records.stride]);
        let choice = self.sun_word(records, own, CHOICE);
        let open = self.by(Op::And, choice, 0x30);
        let open = self.same(open, 0);
        let decided = self.enter(open);

        let refused = self.f.yes(false);
        self.define(COMMIT, refused);
        let contribution = self.by(Op::And, contribution, 0x3fff);
        let index = self.f.u(Op::IAdd, &[geometry, contribution]);
        let record = self.f.u(Op::IMul, &[index, records.stride]);
        let flags = self.sun_word(records, record, FLAGS);
        let tested = self.by(Op::And, flags, 0x3c000);
        let tested = self.same(tested, 0);
        let whole = self.enter(tested);

        let [primitive, weights, distance] =
            [Ray::Primitive, Ray::Weights, Ray::Distance].map(|what| self.ray_get(query, false, what, None));
        let [indices, vertices] = [INDICES, VERTICES].map(|at| {
            let slot = self.sun_word(records, record, at);
            let words = self.sun_heap(heap, slot, 0, 4);
            self.sun_buffer(&words)
        });
        let mut corners = self.sun_corners(indices, primitive);
        let choice = self.sun_word(records, record, CHOICE);
        let forward = self.by(Op::And, choice, 0x40);
        let forward = self.same(forward, 0);
        let [first, _, last] = corners;
        corners[0] = self.f.select(forward, first, last);
        corners[2] = self.f.select(forward, last, first);
        let [second, third] = [0, 1].map(|k| self.f.part(weights, k));
        let one = self.f.float(1.0);
        let rest = self.minus(one, second);
        let weights = [self.minus(rest, third), second, third];

        let uv = self.sun_uv(vertices, UV_STREAMS[0], corners, weights);
        let [su, sv, ou, ov] = UV_SCALE_OFFSET.map(|at| self.sun_float(records, record, at));
        let at = [[su, uv[0], ou], [sv, uv[1], ov]].map(|line| self.f.f(Op::Fma, &line));
        let slot = self.sun_word(records, record, TEXTURE);
        let image = self.sun_image(heap, slot);
        let width = self.float_at(Reg::Own(Own::Width));
        let level = self.sun_level(image, width, distance);
        let alpha = self.sun_sample(image, at, level)?;
        let threshold = self.sun_float(records, record, THRESHOLD);
        let passes = self.f.b(Op::FCmp(Cmp::Le, true), &[threshold, alpha]);
        self.define(COMMIT, passes);
        let single = self.by(Op::And, flags, 1 << 18);
        let single = self.same(single, 0);
        let layered = self.f.not(single);
        let layered = self.f.and(passes, layered);
        let plain = self.enter(layered);

        let palette = self.sun_table(table, PALETTE);
        let layers = self.sun_word(records, record, LAYERS);
        let layer = self.sun_layer(vertices, corners[0]);
        let block = self.f.u(Op::IAdd, &[layers, layer]);
        let uv = self.sun_uv(vertices, UV_STREAMS[1], corners, weights);
        let at = [528, 656].map(|row| {
            let [x, y, offset] = [0, 4, 8].map(|k| self.sun_float(palette, block, row + k));
            let along = self.f.f(Op::Fma, &[y, uv[1], offset]);
            self.f.f(Op::Fma, &[x, uv[0], along])
        });
        let slot = self.sun_word(palette, block, 1936);
        let image = self.sun_image(heap, slot);
        let alpha = self.sun_sample(image, at, level)?;
        let threshold = self.f.float(0.125);
        let passes = self.f.b(Op::FCmp(Cmp::Le, true), &[threshold, alpha]);
        self.define(COMMIT, passes);

        self.leave(plain);
        self.leave(whole);
        self.leave(decided);
        Ok(())
    }

    fn sun_field(&mut self, word: V, shift: u32, mask: u32) -> V {
        let word = self.by(Op::Shr, word, shift);
        self.by(Op::And, word, mask)
    }

    fn sun_buffer(&mut self, words: &[V]) -> Buffer {
        let high = self.by(Op::And, words[1], 0xffff);
        let base = self.f.pure(Op::Join64, Ty::U64, &[words[0], high]);
        let stride = self.sun_field(words[1], 16, 0x3fff);
        let raw = self.same(stride, 0);
        let bytes = self.f.u(Op::IMul, &[words[2], stride]);
        Buffer { base, size: self.f.select(raw, words[2], bytes), stride }
    }

    fn sun_table(&mut self, table: V, at: u32) -> Buffer {
        let high = self.f.word(0);
        let words = self.title(Slot { lo: table, hi: high, more: None, offset: at as i32 }, 4);
        self.descriptor(&words);
        self.sun_buffer(&words)
    }

    fn sun_heap(&mut self, heap: V, slot: V, word: usize, dwords: u8) -> Vec<V> {
        let high = self.f.word(0);
        let more = self.by(Op::Shl, slot, 5);
        self.title(Slot { lo: heap, hi: high, more: Some(more), offset: 4 * word as i32 }, dwords)
    }

    fn sun_word(&mut self, buffer: Buffer, at: V, plus: u32) -> V {
        let at = self.by(Op::IAdd, at, plus);
        let at = self.by(Op::And, at, !3);
        let inside = self.f.b(Op::UCmp(Cmp::Lt), &[at, buffer.size]);
        let start = self.address(buffer.base, at);
        let (start, inside) = self.kept(start, 0, inside);
        let load = self.f.anchor(self.at, Op::Memory { dwords: 1, align: 4, coherent: false, fixed: false }, Ty::Words(1), &[start, inside]);
        self.f.part(load, 0)
    }

    fn sun_float(&mut self, buffer: Buffer, at: V, plus: u32) -> V {
        let word = self.sun_word(buffer, at, plus);
        self.f.cast(word, Ty::F32)
    }

    fn sun_corners(&mut self, indices: Buffer, primitive: V) -> [V; 3] {
        let zero = self.f.word(0);
        let start = self.sun_word(indices, zero, 0);
        let start = self.by(Op::Shl, start, 4);
        let start = self.by(Op::And, start, 0x1f_fff0);
        let start = self.by(Op::Or, start, 12);
        let at = self.by(Op::Shl, primitive, 2);
        let at = self.f.u(Op::IAdd, &[at, start]);
        let packed = self.sun_word(indices, at, 0);
        let cluster = self.sun_field(packed, 17, 0x7ff0);
        let [high, low] = [12, 16].map(|at| self.sun_word(indices, cluster, at));
        let high = self.by(Op::Shl, high, 2);
        let high = self.by(Op::And, high, 0x1_0000);
        let low = self.by(Op::And, low, 0xffff);
        let first = self.f.u(Op::Or, &[high, low]);
        let first = self.by(Op::Shl, first, 1);
        let vertices = self.sun_word(indices, zero, 4);
        let vertices = self.by(Op::Shl, vertices, 2);
        let vertices = self.f.u(Op::IAdd, &[vertices, start]);
        let vertices = self.f.u(Op::IAdd, &[vertices, first]);
        [(Op::Shl, 1), (Op::Shr, 6), (Op::Shr, 13)].map(|(op, by)| {
            let offset = self.by(op, packed, by);
            let offset = self.by(Op::And, offset, 0xfe);
            let at = self.f.u(Op::IAdd, &[vertices, offset]);
            let both = self.sun_word(indices, at, 0);
            let half = self.by(Op::And, at, 2);
            let half = self.by(Op::Shl, half, 3);
            let index = self.f.u(Op::Shr, &[both, half]);
            self.by(Op::And, index, 0xffff)
        })
    }

    fn sun_vertex(&mut self, description: V, vertex: V) -> V {
        let stride = self.sun_field(description, 3, 60);
        let start = self.sun_field(description, 7, 0x1ff_fffc);
        let at = self.f.u(Op::IMul, &[vertex, stride]);
        self.f.u(Op::IAdd, &[at, start])
    }

    fn sun_uv(&mut self, vertices: Buffer, stream: u32, corners: [V; 3], weights: [V; 3]) -> [V; 2] {
        let zero = self.f.word(0);
        let description = self.sun_word(vertices, zero, stream);
        let format = self.by(Op::And, description, 15);
        let floats = self.same(format, 2);
        let scale = self.sun_float(vertices, zero, UV_SCALE);
        let sixteen = self.f.word(16);
        let least = self.f.float(-1.0);
        let uv = corners.map(|vertex| {
            let at = self.sun_vertex(description, vertex);
            let words = [0, 4].map(|k| self.sun_word(vertices, at, k));
            [0, 1].map(|k| {
                let own = self.f.cast(words[k], Ty::F32);
                let from = self.f.word(16 * k as u32);
                let whole = self.f.u(Op::SBits, &[words[0], from, sixteen]);
                let whole = self.f.f(Op::SToF, &[whole]);
                let fraction = self.scaled(whole, 1.0 / 32767.0);
                let fraction = self.f.f(Op::FMax, &[fraction, least]);
                let scaled = self.f.f(Op::FMul, &[scale, fraction]);
                self.f.select(floats, own, scaled)
            })
        });
        [0, 1].map(|k| {
            let sum = self.f.f(Op::FMul, &[weights[0], uv[0][k]]);
            let sum = self.f.f(Op::Fma, &[weights[1], uv[1][k], sum]);
            self.f.f(Op::Fma, &[weights[2], uv[2][k], sum])
        })
    }

    fn sun_layer(&mut self, vertices: Buffer, vertex: V) -> V {
        let zero = self.f.word(0);
        let description = self.sun_word(vertices, zero, LAYER_STREAM);
        let at = self.sun_vertex(description, vertex);
        let word = self.sun_word(vertices, at, 0);
        let byte = self.sun_field(word, 8, 0xff);
        let layer = self.f.f(Op::UToF, &[byte]);
        let layer = self.scaled(layer, 1.0 / 255.0);
        let layer = self.scaled(layer, 63.0);
        let layer = self.f.u(Op::FToU, &[layer]);
        self.by(Op::Shl, layer, 4)
    }

    fn sun_image(&mut self, heap: V, slot: V) -> V {
        let slot = self.by(Op::And, slot, 0x07ff_ffff);
        if self.opts.texture_mirror() {
            let view = self.sun_heap(heap, slot, 0, 8);
            return self.picture(&view, IMG_NUMBER_WORD);
        }
        self.sun_heap(heap, slot, IMG_NUMBER_WORD, 1)[0]
    }

    fn sun_level(&mut self, image: V, width: V, distance: V) -> V {
        if self.opts.sun_alpha_full {
            return self.f.float(0.0);
        }
        let first = self.f.word(0);
        let size = self.fixed_read(Op::QuerySize(SDIM_2D as u8), Ty::Words(4), &[image, first], &[image]);
        let [across, down] = [0, 1].map(|k| self.f.part(size, k));
        let side = self.f.u(Op::UMin, &[across, down]);
        let side = self.f.f(Op::UToF, &[side]);
        let radius = self.f.f(Op::FMul, &[width, distance]);
        let across = self.f.f(Op::FAdd, &[radius, radius]);
        let none = self.f.float(0.0);
        let levels = [(across, 7.0), (side, -6.0)].map(|(texels, bias)| {
            let level = self.f.f(Op::Log2, &[texels]);
            let bias = self.f.float(bias);
            let level = self.f.f(Op::FAdd, &[level, bias]);
            self.f.f(Op::FMax, &[none, level])
        });
        self.f.f(Op::FMin, &levels)
    }

    fn sun_sample(&mut self, image: V, at: [V; 2], level: V) -> Result<V, Refused> {
        let words = SAMPLER.map(|word| self.f.word(word));
        let sampler = self.sampler(&words, image, false)?;
        let how = Sampling { dim: SDIM_2D as u8, lod: Lod::Level, shadow: false, gather: None, offset: false, clamp: false };
        let texel = self.effect(Op::Sample(how), Ty::Floats(4), &[image, sampler, at[0], at[1], level]);
        Ok(self.f.part(texel, 3))
    }
}
