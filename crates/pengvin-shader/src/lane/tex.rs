use super::build::{Lane, Reg};
use super::ir::*;
use super::{Refused, refuse};
use crate::gfx10::{self, Fields, Filter, ImageOp, Instruction, Operand, image_dimensions};
use crate::native::ResourceType;
use crate::spirv::indexed_abi::*;

const IMAGE: usize = 5;
const ATOMIC: usize = 6;

type Done = Result<(), Refused>;

struct Words {
    list: Vec<V>,
    next: usize,
}

impl Words {
    fn take(&mut self) -> Result<V, Refused> {
        let v = self.list.get(self.next).copied().ok_or(Refused("an image address too short".into()))?;
        self.next += 1;
        Ok(v)
    }
}

impl Lane<'_> {
    fn parts(&mut self, words: &mut Words, count: usize, halves: bool, float: bool) -> Result<Vec<V>, Refused> {
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            let w = words.take()?;
            if !halves {
                out.push(if float { self.f.cast(w, Ty::F32) } else { w });
                continue;
            }
            for k in 0..2u8 {
                if out.len() == count {
                    break;
                }
                out.push(if float {
                    let h = self.f.pure(Op::HalfOf(k), Ty::Half, &[w]);
                    self.f.cast(h, Ty::F32)
                } else {
                    let (at, n) = (self.f.word(16 * u32::from(k)), self.f.word(16));
                    self.f.u(Op::UBits, &[w, at, n])
                });
            }
        }
        Ok(out)
    }

    pub fn shown(&mut self, words: &[V]) -> Option<ResourceType> {
        let slot = self.known_slot(words)?;
        if slot.more.is_some() {
            return None;
        }
        let user = self.user_word(slot.lo)?.checked_sub(self.opts.user_sgpr_base)?;
        let dword = u32::try_from(slot.offset).ok()? / 4;
        self.opts
            .table_views
            .iter()
            .find(|r| u32::from(r.user_data) == user && r.table_offset_dwords == dword)
            .map(|r| r.kind)
    }

    pub fn picture(&mut self, view: &[V], number: usize) -> V {
        if !self.opts.texture_mirror() {
            return view[number];
        }
        self.f.u(if number == ATOMIC { Op::Twin } else { Op::Image }, &view[..8])
    }

    pub fn sampler(&mut self, words: &[V], image: V, shadow: bool) -> Result<V, Refused> {
        let fixed: Vec<u32> = words.iter().filter_map(|&w| self.f.constant(w)).collect();
        if let [a, b, c, d] = fixed[..] {
            return super::pass::interned(&mut self.f, &mut self.literals, ([a, b, c, d], shadow));
        }
        let known = self.known_slot(words).is_some();
        if self.opts.texture_mirror() {
            return Ok(self.f.u(Op::Sampler { shadow }, &[words[0], words[1], words[2], words[3], image]));
        }
        if !known {
            return Ok(self.f.u(Op::Sampler { shadow }, &words[..4]));
        }
        Ok(super::pass::sampler_number(&mut self.f, words))
    }

    fn cube_source(&self, root: V, want: fn(Op) -> bool) -> Option<V> {
        let mut stack = vec![(root, 0)];
        while let Some((v, depth)) = stack.pop() {
            if want(self.f.op(v)) {
                return Some(v);
            }
            if depth < 7 && matches!(self.f.op(v), Op::FAdd | Op::FMul | Op::Fma | Op::FNeg | Op::Bits | Op::Round | Op::Floor | Op::FromHalf | Op::ToHalf | Op::CutHalf) {
                stack.extend(self.f.args(v).iter().map(|&a| (a, depth + 1)));
            }
        }
        None
    }

    fn bare_float(&self, mut v: V) -> V {
        while matches!(self.f.op(v), Op::Bits | Op::FromHalf | Op::ToHalf | Op::CutHalf) {
            v = self.f.args(v)[0];
        }
        v
    }

    fn straight(&self, at: V, side: Op, dir: &[V]) -> bool {
        let at = self.bare_float(at);
        let centre = |v: V| self.f.is(v, 1.5f32.to_bits());
        let of = self.f.args(at);
        let (a, b) = match self.f.op(at) {
            Op::Fma if centre(of[2]) => (of[0], of[1]),
            Op::FAdd if centre(of[1]) => {
                let whole = self.bare_float(of[0]);
                if self.f.op(whole) != Op::FMul {
                    return false;
                }
                (self.f.args(whole)[0], self.f.args(whole)[1])
            }
            _ => return false,
        };
        let is_side = |v: V| self.f.op(v) == side && self.f.args(v) == dir;
        let is_scale = |v: V| {
            if self.f.op(v) != Op::Rcp {
                return false;
            }
            let size = self.bare_float(self.f.args(v)[0]);
            if self.f.op(size) != Op::FAbs {
                return false;
            }
            let major = self.bare_float(self.f.args(size)[0]);
            self.f.op(major) == Op::CubeMajor && self.f.args(major) == dir
        };
        let (a, b) = (self.bare_float(a), self.bare_float(b));
        is_side(a) && is_scale(b) || is_side(b) && is_scale(a)
    }

    fn unfold(&mut self, s: V, t: V, face: V) -> Vec<V> {
        let [s, t] = [s, t].map(|v| {
            let (two, less) = (self.f.float(2.0), self.f.float(-3.0));
            self.f.f(Op::Fma, &[v, two, less])
        });
        let [ns, nt] = [s, t].map(|v| self.f.f(Op::FNeg, &[v]));
        let (one, low) = (self.f.float(1.0), self.f.float(-1.0));
        let sides = [[one, nt, ns], [low, nt, s], [s, one, t], [s, low, nt], [s, nt, one], [ns, nt, low]];
        (0..3)
            .map(|axis| {
                (0..5).rev().fold(sides[5][axis], |rest, k| {
                    let k_value = self.f.float(k as f32);
                    let here = self.f.b(Op::FCmp(Cmp::Eq, true), &[face, k_value]);
                    self.f.select(here, sides[k][axis], rest)
                })
            })
            .collect()
    }

    fn cube(&mut self, at: &[V]) -> Result<(Vec<V>, bool), Refused> {
        let Some(face) = self.cube_source(at[2], |op| op == Op::CubeFace) else {
            let Some(face) = self.f.constant(at[2]).map(f32::from_bits).filter(|k| k.fract() == 0.0 && (0.0..6.0).contains(k)) else {
                let mut face = self.bare_float(at[2]);
                while matches!(self.f.op(face), Op::Select) {
                    face = self.bare_float(self.f.args(face)[1]);
                }
                if !matches!(self.f.op(face), Op::Const(_) | Op::UToF | Op::Round | Op::Floor | Op::CubeFace) {
                    return Err(Refused(format!("a cube face chosen by hand ({:?})", self.f.op(face))));
                }
                let face = self.f.cast(at[2], Ty::F32);
                return Ok((self.unfold(at[0], at[1], face), false));
            };
            let [s, t] = [at[0], at[1]].map(|v| {
                let (two, less) = (self.f.float(2.0), self.f.float(-3.0));
                self.f.f(Op::Fma, &[v, two, less])
            });
            let [ns, nt] = [s, t].map(|v| self.f.f(Op::FNeg, &[v]));
            let (one, low) = (self.f.float(1.0), self.f.float(-1.0));
            let out = match face as u32 {
                0 => vec![one, nt, ns],
                1 => vec![low, nt, s],
                2 => vec![s, one, t],
                3 => vec![s, low, nt],
                4 => vec![s, nt, one],
                _ => vec![ns, nt, low],
            };
            return Ok((out, false));
        };
        let dir = Args::from_slice(self.f.args(face));
        let mut out = if self.straight(at[0], Op::CubeS, &dir) && self.straight(at[1], Op::CubeT, &dir) {
            dir.to_vec()
        } else {
            self.unfold(at[0], at[1], face)
        };
        let mut place = at[2];
        while matches!(self.f.op(place), Op::Bits | Op::Round | Op::Floor) {
            place = self.f.args(place)[0];
        }
        if place == face {
            return Ok((out, false));
        }
        let args = self.f.args(place).to_vec();
        let layer = match self.f.op(place) {
            Op::Fma if args[2] == face && self.f.is(args[1], 8f32.to_bits()) => args[0],
            Op::FAdd => {
                let other = if args[0] == face { args[1] } else { args[0] };
                if self.f.op(other) != Op::FMul || !self.f.is(self.f.args(other)[1], 8f32.to_bits()) {
                    return refuse("a cube layer of another form");
                }
                self.f.args(other)[0]
            }
            _ => return refuse("a cube layer of another form"),
        };
        out.push(layer);
        Ok((out, true))
    }

    pub fn image(&mut self, _inst: &Instruction, name: &str, fields: &Fields) -> Done {
        let Fields::Image { op, data, addr, rsrc, sampler, dmask, dim, a16, d16, tfe, lwe, cache, .. } = fields else {
            unreachable!()
        };
        if *tfe || *lwe {
            return refuse("an image access with a status word");
        }
        let Operand::Vector { reg, .. } = *data else { return refuse("image data in scalars") };
        let view = self.words(rsrc)?;
        if view.len() < 8 {
            return refuse("a short image view");
        }
        self.descriptor(&view);
        let image = self.picture(&view, IMAGE);
        if *dim >= 6 && !matches!(op, ImageOp::Load { mip: false }) {
            return refuse("a multisampled image used another way");
        }
        let storage = matches!(op, ImageOp::Load { .. }) && *dim >= 6 && (self.coherent || self.shown(&view) == Some(ResourceType::Uav));
        if storage {
            return refuse("a multisampled image written by programs");
        }
        let mut list = Vec::new();
        for a in addr {
            list.extend(self.words(a)?);
        }
        let mut words = Words { list, next: 0 };
        let (coords, grads) = image_dimensions(*dim);
        let sdim = gfx10_dim_to_sdim(*dim, false) as u8;
        match op {
            ImageOp::Sample(filter) => {
                let s = sampler.as_ref().ok_or(Refused("a sample with no sampler".into()))?;
                let s = self.words(s)?;
                let center = if *d16 || u32::from(sdim) != SDIM_2D { None } else { self.sun_center(name, rsrc) };
                self.sample(filter, &view, &s, words, coords, grads, sdim, *a16, *d16, *dmask, reg, center)
            }
            ImageOp::QueryLod => {
                if !self.pixel() {
                    return refuse("a level query outside a pixel");
                }
                let s = sampler.as_ref().ok_or(Refused("a sample with no sampler".into()))?;
                let s = self.words(s)?;
                let s = self.sampler(&s, image, false)?;
                let at = self.parts(&mut words, coords, *a16, true)?;
                let (at, sdim) = if sdim == SDIM_CUBE as u8 { (self.cube(&at)?.0, sdim) } else { (at, sdim) };
                let mut args = vec![image, s];
                args.extend(at);
                let v = self.effect(Op::QueryLod(sdim), Ty::Floats(2), &args);
                self.spread(v, reg, *dmask, *d16, 2);
                Ok(())
            }
            ImageOp::Size if sdim == SDIM_CUBE as u8 && dmask & 4 != 0 => refuse("the count of cubes in an image"),
            ImageOp::Size => {
                let mip = words.take().unwrap_or_else(|_| self.f.word(0));
                let v = self.fixed_read(Op::QuerySize(sdim), Ty::Words(4), &[image, mip], &[image]);
                self.spread(v, reg, *dmask, false, 4);
                Ok(())
            }
            ImageOp::Load { mip } => {
                let at = self.parts(&mut words, coords + usize::from(*mip), *a16, false)?;
                let coherent = self.coherent;
                let storage = !*mip && (coherent || self.shown(&view) == Some(ResourceType::Uav));
                let sdim = if sdim == SDIM_CUBE as u8 { SDIM_2D_ARRAY as u8 } else { sdim };
                let mut args = vec![image];
                args.extend(at);
                let v = if storage {
                    self.look(Op::ImageRead { dim: sdim, coherent }, Ty::Floats(4), &args)
                } else {
                    self.look(Op::Fetch { dim: sdim, mip: *mip }, Ty::Floats(4), &args)
                };
                if *d16 {
                    let whole = self.whole_texels(&view);
                    let mut k = 0;
                    for c in (0..4).filter(|c| dmask >> c & 1 != 0) {
                        let x = self.f.part(v, c);
                        let h = self.texel_half(x, whole);
                        self.write_half(reg.wrapping_add(k / 2), k % 2 == 1, h);
                        k += 1;
                    }
                    return Ok(());
                }
                self.spread(v, reg, *dmask, false, 4);
                Ok(())
            }
            ImageOp::Store { mip: false } => {
                let at = self.parts(&mut words, coords, *a16, false)?;
                let mut args = vec![image];
                args.extend(at);
                let mut k = 0u8;
                let whole = d16.then(|| self.whole_texels(&view));
                for c in 0..4 {
                    if dmask >> c & 1 == 0 {
                        args.push(self.f.float(0.0));
                        continue;
                    }
                    let v = if let Some(whole) = whole {
                        let r = reg.wrapping_add(k / 2);
                        let h = self.read(if k % 2 == 1 { Reg::High(r) } else { Reg::Low(r) });
                        self.widen_half(h, whole)
                    } else {
                        let w = self.read(Reg::Word(reg.wrapping_add(k)));
                        self.f.cast(w, Ty::F32)
                    };
                    k += 1;
                    args.push(v);
                }
                let sdim = if sdim == SDIM_CUBE as u8 { SDIM_2D_ARRAY as u8 } else { sdim };
                self.effect(Op::ImageWrite { dim: sdim, coherent: self.coherent }, Ty::None, &args);
                Ok(())
            }
            ImageOp::Atomic => {
                let kind = match name.strip_prefix("image_atomic_") {
                    Some("swap") => Atomic::Swap,
                    Some("cmpswap") => Atomic::CmpSwap,
                    Some("add") => Atomic::Add,
                    Some("sub") => Atomic::Sub,
                    Some("smin") => Atomic::SMin,
                    Some("umin") => Atomic::UMin,
                    Some("smax") => Atomic::SMax,
                    Some("umax") => Atomic::UMax,
                    Some("and") => Atomic::And,
                    Some("or") => Atomic::Or,
                    Some("xor") => Atomic::Xor,
                    _ => return Err(Refused(format!("{name} is not translated"))),
                };
                let swap = kind == Atomic::CmpSwap;
                let wide = *dmask == if swap { 0xf } else { 0x3 };
                if wide && !super::module(self.opts) {
                    return refuse("a 64-bit image atomic without a numbered view");
                }
                let at = self.parts(&mut words, coords, *a16, false)?;
                let sdim = if sdim == SDIM_CUBE as u8 { SDIM_2D_ARRAY as u8 } else { sdim };
                let mut args = vec![self.picture(&view, ATOMIC)];
                args.extend(at);
                let mut src = reg;
                for _ in 0..=u8::from(swap) {
                    let lo = self.read(Reg::Word(src));
                    src = src.wrapping_add(1);
                    args.push(if wide {
                        let hi = self.read(Reg::Word(src));
                        src = src.wrapping_add(1);
                        self.f.pure(Op::Join64, Ty::U64, &[lo, hi])
                    } else {
                        lo
                    });
                }
                let ty = if wide { Ty::U64 } else { Ty::U32 };
                let v = self.effect(Op::ImageAtomic { dim: sdim, op: kind }, ty, &args);
                if cache.glc && wide {
                    let lo = self.f.u(Op::Low64, &[v]);
                    let hi = self.f.u(Op::High64, &[v]);
                    self.write(reg, lo);
                    self.write(reg.wrapping_add(1), hi);
                } else if cache.glc {
                    self.write(reg, v);
                }
                Ok(())
            }
            _ => Err(Refused(format!("{name} is not translated"))),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sample(
        &mut self,
        filter: &Filter,
        view: &[V],
        sampler: &[V],
        mut words: Words,
        coords: usize,
        grads: usize,
        sdim: u8,
        a16: bool,
        d16: bool,
        dmask: u8,
        reg: u8,
        center: Option<u8>,
    ) -> Done {
        let offset = if filter.offset { Some(words.take()?) } else { None };
        let bias = if filter.lod == gfx10::Lod::Bias { Some(self.parts(&mut words, 1, a16, true)?[0]) } else { None };
        let dref = if filter.shadow { Some(self.parts(&mut words, 1, false, true)?[0]) } else { None };
        let mut slopes = Vec::new();
        if filter.lod == gfx10::Lod::Gradients {
            for _ in 0..2 {
                slopes.extend(self.parts(&mut words, grads, a16 || filter.g16, true)?);
            }
        }
        let tail = filter.clamp || filter.lod == gfx10::Lod::Level;
        let mut at = self.parts(&mut words, coords + usize::from(tail), a16, true)?;
        let last = if tail { at.pop() } else { None };
        let cube = sdim == SDIM_CUBE as u8;
        let (at, sdim) = if cube {
            if matches!(filter.lod, gfx10::Lod::Level | gfx10::Lod::Zero) {
                let exec = self.exec();
                at.iter_mut().for_each(|v| *v = self.where_run(exec, *v));
            }
            let (at, layered) = self.cube(&at)?;
            if !slopes.is_empty() {
                let Some(d) = [at[0], at[1], at[2]].get(..3).map(Args::from_slice) else {
                    return refuse("slopes on a cube face");
                };
                slopes = self.cube_slopes(&d, &slopes);
            }
            (at, if layered { SDIM_CUBE_ARRAY as u8 } else { sdim })
        } else {
            (at, sdim)
        };
        let bias = bias.filter(|_| !filter.gather);
        let lod = match filter.lod {
            gfx10::Lod::Bias if filter.gather => Lod::Implicit,
            gfx10::Lod::Implicit if self.pixel() || filter.gather || self.quads.is_some() => Lod::Implicit,
            gfx10::Lod::Bias if self.pixel() || self.quads.is_some() => Lod::Bias,
            gfx10::Lod::Level => Lod::Level,
            gfx10::Lod::Zero => Lod::Zero,
            gfx10::Lod::Gradients => Lod::Gradients,
            _ => return refuse("a level chosen by the quad outside a pixel"),
        };
        if filter.gather && lod == Lod::Level && !last.is_some_and(|l| self.f.is(l, 0)) {
            if filter.clamp || !matches!(u32::from(sdim), SDIM_2D | SDIM_2D_ARRAY) {
                return refuse("a gather at a level");
            }
            return self.gather_level(view, sampler, &at, last.unwrap(), dref, offset, sdim, d16, dmask, reg);
        }
        let gather = filter.gather.then(|| (dmask & 15).trailing_zeros().min(3) as u8);
        let image = self.picture(view, IMAGE);
        let mut args = vec![image, image];
        args.extend(at);
        args.extend(bias);
        if lod == Lod::Level && !filter.gather {
            args.extend(last);
        }
        args.extend(slopes);
        args.extend(dref);
        args.extend(offset);
        if filter.clamp {
            args.extend(last);
        }
        if let Some(center) = center {
            self.sun_tile(&mut args, center);
        }
        args[1] = self.sampler(sampler, args[0], filter.shadow)?;
        let how = Sampling { dim: sdim, lod, shadow: filter.shadow, gather, offset: filter.offset, clamp: filter.clamp };
        let v = self.look(Op::Sample(how), Ty::Floats(4), &args);
        self.spread(v, reg, if filter.gather { 15 } else { dmask }, d16, if filter.shadow && !filter.gather { 1 } else { 4 });
        Ok(())
    }

    fn cube_slopes(&mut self, dir: &[V], face: &[V]) -> Vec<V> {
        let major = self.f.f(Op::CubeMajor, dir);
        let size = self.f.f(Op::FAbs, &[major]);
        let side = self.f.f(Op::CubeFace, dir);
        let (two, four, zero) = (self.f.float(2.0), self.f.float(4.0), self.f.float(0.0));
        let on_z = self.f.b(Op::FCmp(Cmp::Ge, true), &[side, four]);
        let past_x = self.f.b(Op::FCmp(Cmp::Ge, true), &[side, two]);
        let under = self.f.not(on_z);
        let on_y = self.f.and(past_x, under);
        let mut out = Vec::with_capacity(6);
        for pair in face.chunks(2) {
            let [s, t] = [pair[0], pair[1]];
            let a = self.f.f(Op::FMul, &[s, major]);
            let b = self.f.f(Op::FMul, &[s, size]);
            let c = self.f.f(Op::FMul, &[t, size]);
            let d = self.f.f(Op::FMul, &[t, major]);
            let (less_a, less_c) = (self.f.f(Op::FNeg, &[a]), self.f.f(Op::FNeg, &[c]));
            let x = self.f.select(on_y, b, zero);
            let x = self.f.select(on_z, a, x);
            let y = self.f.select(on_y, zero, less_c);
            let z = self.f.select(on_y, d, less_a);
            let z = self.f.select(on_z, zero, z);
            out.extend([x, y, z]);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_level(&mut self, view: &[V], sampler: &[V], at: &[V], level: V, dref: Option<V>, offset: Option<V>, sdim: u8, d16: bool, dmask: u8, reg: u8) -> Done {
        let (zero, first_level) = (self.f.float(0.0), self.f.word(0));
        let (up, down) = (self.f.float(0.5), self.f.float(-1.0));
        let whole = self.f.f(Op::FAdd, &[level, up]);
        let whole = self.f.f(Op::Ceil, &[whole]);
        let whole = self.f.f(Op::FAdd, &[whole, down]);
        let image = self.picture(view, IMAGE);
        let all = self.fixed_read(Op::QuerySize(sdim), Ty::Words(4), &[image, first_level], &[image]);
        let levels = self.f.part(all, 3);
        let levels = self.f.f(Op::UToF, &[levels]);
        let last = self.f.f(Op::FAdd, &[levels, down]);
        let whole = self.f.f(Op::FMin, &[whole, last]);
        let whole = self.f.f(Op::FMax, &[whole, zero]);
        let mip = self.f.u(Op::FToU, &[whole]);
        let size = self.fixed_read(Op::QuerySize(sdim), Ty::Words(4), &[image, mip], &[image]);
        let s = self.sampler(sampler, image, dref.is_some())?;
        let half = self.f.float(0.5);
        let mut first = [zero; 2];
        let mut step = [zero; 2];
        for k in 0..2 {
            let n = self.f.part(size, k as u8);
            let n = self.f.f(Op::UToF, &[n]);
            let less = self.f.float(-0.5);
            let texel = self.f.f(Op::Fma, &[at[k], n, less]);
            let mut texel = self.f.f(Op::Floor, &[texel]);
            if let Some(word) = offset {
                let (at, six) = (self.f.word(8 * k as u32), self.f.word(6));
                let by = self.f.u(Op::SBits, &[word, at, six]);
                let by = self.f.f(Op::SToF, &[by]);
                texel = self.f.f(Op::FAdd, &[texel, by]);
            }
            step[k] = self.f.f(Op::Rcp, &[n]);
            let centre = self.f.f(Op::FAdd, &[texel, half]);
            first[k] = self.f.f(Op::FMul, &[centre, step[k]]);
        }
        let channel = (dmask & 15).trailing_zeros().min(3) as u8;
        let how = Sampling { dim: sdim, lod: Lod::Level, shadow: dref.is_some(), gather: None, offset: false, clamp: false };
        let mut parts = Vec::new();
        for (dx, dy) in [(0, 1), (1, 1), (1, 0), (0, 0)] {
            let x = if dx == 1 { self.f.f(Op::FAdd, &[first[0], step[0]]) } else { first[0] };
            let y = if dy == 1 { self.f.f(Op::FAdd, &[first[1], step[1]]) } else { first[1] };
            let mut args = vec![image, s, x, y];
            args.extend(&at[2..]);
            args.push(whole);
            args.extend(dref);
            let v = self.effect(Op::Sample(how), Ty::Floats(4), &args);
            parts.push(self.f.part(v, if dref.is_some() { 0 } else { channel }));
        }
        for (k, &x) in parts.iter().enumerate() {
            let k = k as u8;
            if d16 {
                let h = self.to_half(x, false);
                self.write_half(reg.wrapping_add(k / 2), k % 2 == 1, h);
            } else {
                self.write(reg.wrapping_add(k), x);
            }
        }
        Ok(())
    }

    fn spread(&mut self, v: V, reg: u8, dmask: u8, d16: bool, have: u8) {
        let mut k = 0u8;
        for c in 0..4u8 {
            if dmask >> c & 1 == 0 {
                continue;
            }
            let x = if c < have { self.f.part(v, c) } else { self.f.float(0.0) };
            if d16 {
                let h = self.to_half(x, false);
                self.write_half(reg.wrapping_add(k / 2), k % 2 == 1, h);
            } else {
                self.write(reg.wrapping_add(k), x);
            }
            k += 1;
        }
    }
}
