use super::build::{EXEC, Lane, Reg};
use super::ir::*;
use super::{Refused, refuse};
use crate::gfx10::Operand;
use crate::spirv::psin::{AttrMode, Read};
use crate::spirv::{MESH_ROW_COUNT, MESH_ROW_WORDS, ShaderStage, mesh_row};

type Done = Result<(), Refused>;

impl Lane<'_> {
    pub fn begin_with(&mut self, reg: Reg, v: V) {
        self.initial.insert(reg, v);
    }

    pub fn input(&mut self, input: Input) -> V {
        let ty = match input {
            Input::FrontFacing | Input::Live => Ty::Bool,
            Input::FragCoord(_) | Input::Weight(..) => Ty::F32,
            _ => Ty::U32,
        };
        self.f.pure(Op::Input(input), ty, &[])
    }

    pub fn begin(&mut self) -> Done {
        let base = self.opts.user_sgpr_base;
        let count = u32::from(self.opts.user_sgpr_count).min(64u32.saturating_sub(base));
        let first = crate::spirv::first_user_sgpr(self.opts);
        let row = self.opts.mesh_rows.then(|| (self.begin_rows(), MESH_ROW_WORDS));
        let table = self.begin_table();
        let held = self.held_words();
        for s in 0..count {
            let v = match &row {
                Some((words, own)) if own.contains(&(s as usize)) => {
                    let field = self.f.word(s - own.start as u32);
                    let at = self.f.u(Op::IAdd, &[*words, field]);
                    self.f.u(Op::PushAt, &[at])
                }
                _ => match table {
                    Some(row) if held.contains(&(s as usize)) => self.f.u(Op::Row(s as u8), &[row]),
                    _ => self.f.u(Op::Push((base + s) as u8), &[]),
                },
            };
            self.begin_with(Reg::Scalar(first + s as u8), v);
        }
        match self.opts.stage {
            ShaderStage::Compute => self.begin_compute(),
            ShaderStage::Pixel => self.begin_pixel(),
            ShaderStage::Mesh => self.begin_mesh(),
            ShaderStage::Vertex => self.begin_vertex(),
            _ => refuse("a stage the title draws nothing with"),
        }
    }

    fn begin_rows(&mut self) -> V {
        let group = self.input(Input::MeshGroup);
        let last = MESH_ROW_COUNT - 1;
        let zero = self.f.word(0);
        let mut base = zero;
        let mut words = self.f.word(mesh_row(0).start as u32);
        for k in 0..last {
            let end = self.input(Input::RowEnd(k as u8));
            let past = self.f.b(Op::UCmp(Cmp::Ge), &[group, end]);
            let first = self.f.word(mesh_row(k + 1).start as u32);
            words = self.f.select(past, first, words);
            base = self.f.select(past, end, base);
        }
        let total = self.input(Input::RowEnd(last as u8));
        let live = self.f.b(Op::UCmp(Cmp::Lt), &[group, total]);
        let own = self.f.u(Op::ISub, &[group, base]);
        let own = self.f.select(live, own, zero);
        self.rows = Some((own, live));
        words
    }

    fn group(&mut self, k: u8) -> V {
        if k == 2 && self.opts.dispatch_rows { self.f.word(0) } else { self.input(Input::GroupId(k)) }
    }

    fn begin_compute(&mut self) -> Done {
        let rsrc2 = self.opts.compute_rsrc2;
        if rsrc2 != 0 {
            let mut next = (rsrc2 >> 1 & 0x1f) as u8;
            for (slot, bit) in [7u32, 8, 9, 10].into_iter().enumerate() {
                if rsrc2 >> bit & 1 == 0 {
                    continue;
                }
                let v = if slot < 3 {
                    self.group(slot as u8)
                } else {
                    let lanes = if self.wave64 { 64 } else { 32 };
                    let threads: u32 = self.opts.workgroup_size.iter().map(|&t| t.max(1)).product();
                    let waves = self.f.word(threads.div_ceil(lanes) & 0x3f);
                    let wave = self.input(Input::WaveInGroup);
                    let v = self.f.u(Op::Insert(6, 6), &[waves, wave]);
                    self.f.u(Op::Insert(20, 5), &[v, wave])
                };
                self.begin_with(Reg::Scalar(next), v);
                next = next.saturating_add(1);
            }
        }
        for k in 0..3u8 {
            let v = self.input(Input::LocalId(k));
            self.begin_with(Reg::Word(k), v);
        }
        let threads: u32 = self.opts.workgroup_size.iter().map(|&t| t.max(1)).product();
        if crate::spirv::flat_local_size(self.opts).is_some_and(|n| n > threads) {
            let index = self.input(Input::Index);
            let most = self.f.word(threads);
            let live = self.f.b(Op::UCmp(Cmp::Lt), &[index, most]);
            self.begin_with(Reg::Mask(EXEC), live);
        }
        if self.opts.dispatch_threads {
            let mut live = self.initial.get(&Reg::Mask(EXEC)).copied().unwrap_or(self.f.yes(true));
            for k in 0..3u8 {
                let size = self.opts.workgroup_size[usize::from(k)];
                if size <= 1 {
                    continue;
                }
                let group = self.group(k);
                let size = self.f.word(size);
                let first = self.f.u(Op::IMul, &[group, size]);
                let local = self.input(Input::LocalId(k));
                let at = self.f.u(Op::IAdd, &[first, local]);
                let most = self.f.u(Op::Push(crate::spirv::DISPATCH_THREADS as u8 + k), &[]);
                let inside = self.f.b(Op::UCmp(Cmp::Lt), &[at, most]);
                live = self.f.and(live, inside);
            }
            self.begin_with(Reg::Mask(EXEC), live);
        }
        Ok(())
    }

    fn begin_pixel(&mut self) -> Done {
        let live = self.input(Input::Live);
        self.begin_with(Reg::Mask(EXEC), live);
        let prim = self.opts.user_sgpr_count;
        let word = self.f.word(0);
        self.begin_with(Reg::Scalar(prim), word);
        let addr = self.opts.ps_input_addr;
        let mut next = 0u8;
        for bit in 0..16u32 {
            if addr >> bit & 1 == 0 {
                continue;
            }
            let values: Vec<V> = match bit {
                3 => vec![self.f.undef(Ty::U32); 3],
                0..=6 => (0..2).map(|k| self.input(Input::Weight(bit as u8, k))).collect(),
                7 => vec![self.f.undef(Ty::U32)],
                8..=10 => vec![self.input(Input::FragCoord((bit - 8) as u8))],
                11 => {
                    let w = self.input(Input::FragCoord(3));
                    vec![self.f.f(Op::Rcp, &[w])]
                }
                12 => {
                    let front = self.input(Input::FrontFacing);
                    let mask = self.opts.ps_baryc_cntl >> 24 & 1 != 0;
                    let (a, b) = if mask { (u32::MAX, 0) } else { (1f32.to_bits(), (-1f32).to_bits()) };
                    let (a, b) = (self.f.word(a), self.f.word(b));
                    vec![self.f.select(front, a, b)]
                }
                13 => {
                    let layer = self.input(Input::Layer);
                    let zero = self.f.word(0);
                    let v = if self.opts.ps_per_sample {
                        let id = self.input(Input::SampleId);
                        self.f.u(Op::Insert(8, 4), &[zero, id])
                    } else {
                        zero
                    };
                    vec![self.f.u(Op::Insert(16, 13), &[v, layer])]
                }
                14 => vec![self.input(Input::SampleMask)],
                _ => {
                    let (x, y) = (self.input(Input::FragCoord(0)), self.input(Input::FragCoord(1)));
                    let (x, y) = (self.f.u(Op::FToU, &[x]), self.f.u(Op::FToU, &[y]));
                    let n = self.f.word(16);
                    let y = self.f.u(Op::Shl, &[y, n]);
                    vec![self.f.u(Op::Or, &[x, y])]
                }
            };
            for v in values {
                let v = self.f.cast(v, Ty::U32);
                self.begin_with(Reg::Word(next), v);
                next = next.wrapping_add(1);
            }
        }
        Ok(())
    }

    fn place(&self, attr: u8, high: bool) -> Result<(u8, Interp, bool), Refused> {
        let Some(plan) = &self.plan else { return refuse("an attribute outside a pixel") };
        let cntl = self.opts.ps_input_cntl.as_slice();
        let Some(read) = plan.read_at(self.offset, attr) else { return refuse("an attribute read in two ways") };
        let how = |mode: AttrMode| match mode {
            AttrMode::Interpolated(set) | AttrMode::Halves(set) | AttrMode::Split(set) => Interp::Set(set),
            AttrMode::Flat => Interp::Flat,
            AttrMode::PerVertex => Interp::Vertex(0),
            AttrMode::PerPrimitive => Interp::Primitive,
        };
        Ok(match read {
            Read::Attr(mode) => (plan.attr_location(cntl, attr, mode) as u8, how(mode), false),
            Read::Split { key, primary, mode } => match plan.split_location(cntl, attr, key, primary) {
                Some(at) => (at as u8, how(mode), false),
                None => return refuse("an attribute with no place in the stage before"),
            },
            Read::Halves { set, primary } => match plan.half_locations(cntl, attr, set, primary) {
                Some(at) => (at[usize::from(high)] as u8, Interp::Set(set), true),
                None => return refuse("halves with no place in the stage before"),
            },
        })
    }

    fn corner(&mut self, at: u8, chan: u8, vertex: u8, half: Option<bool>) -> V {
        let v = self.f.f(Op::Interp { at, chan, mode: Interp::Vertex(vertex) }, &[]);
        match half {
            None => v,
            Some(high) => {
                let word = self.f.cast(v, Ty::U32);
                let h = self.f.pure(Op::HalfOf(u8::from(high)), Ty::Half, &[word]);
                self.f.cast(h, Ty::F32)
            }
        }
    }

    fn step(&mut self, at: u8, chan: u8, vertex: u8, half: Option<bool>) -> V {
        let (from, to) = (self.corner(at, chan, 0, half), self.corner(at, chan, vertex, half));
        let less = self.f.f(Op::FNeg, &[from]);
        self.f.f(Op::FAdd, &[to, less])
    }

    pub fn interpolate(&mut self, name: &str, dst: &Operand, src: &Operand, attr: &Operand) -> Done {
        let (Operand::Vector { reg, .. }, Operand::Attr { index, chan, high }) = (*dst, *attr) else {
            return refuse("an interpolation of another form");
        };
        let chan = chan & 3;
        let (at, mode, _) = self.place(index, high)?;
        let v = match (name, mode) {
            ("v_interp_mov_f32", Interp::Flat | Interp::Primitive) | ("v_interp_p1_f32" | "v_interp_p2_f32", Interp::Set(_)) => {
                self.f.f(Op::Interp { at, chan, mode }, &[])
            }
            ("v_interp_mov_f32", Interp::Vertex(_)) => match *src {
                Operand::Const(2) => self.corner(at, chan, 0, None),
                Operand::Const(p @ 0..=1) => self.step(at, chan, p as u8 + 1, None),
                _ => return refuse("an interpolation of another form"),
            },
            ("v_interp_p1_f32", Interp::Vertex(_)) => {
                let i = self.scalar32(src)?;
                let i = self.f.cast(i, Ty::F32);
                let (slope, from) = (self.step(at, chan, 1, None), self.corner(at, chan, 0, None));
                self.f.f(Op::Fma, &[slope, i, from])
            }
            ("v_interp_p2_f32", Interp::Vertex(_)) => {
                let j = self.scalar32(src)?;
                let j = self.f.cast(j, Ty::F32);
                let so_far = self.read(Reg::Word(reg));
                let so_far = self.f.cast(so_far, Ty::F32);
                let slope = self.step(at, chan, 2, None);
                self.f.f(Op::Fma, &[slope, j, so_far])
            }
            _ => return Err(Refused(format!("{name} is not translated"))),
        };
        self.write(reg, v);
        Ok(())
    }

    pub fn interpolate_half(&mut self, name: &str, v: &crate::gfx10::Valu) -> Done {
        let Operand::Attr { index, chan, high } = v.src[0] else { return refuse("an interpolation of another form") };
        let Some(Operand::Vector { reg, .. }) = v.dst else { return refuse("an interpolation into a scalar") };
        if v.neg != 0 || v.abs != 0 || v.omod != 0 {
            return refuse("an interpolation with modifiers");
        }
        let chan = chan & 3;
        let (at, mode, whole) = self.place(index, high)?;
        match (name, mode) {
            ("v_interp_p1ll_f16", Interp::Set(_)) if whole => {
                let h = self.f.pure(Op::InterpHalf { at, chan, mode }, Ty::Half, &[]);
                let x = self.f.cast(h, Ty::F32);
                self.write(reg, x);
            }
            ("v_interp_p1ll_f16", Interp::Vertex(_)) => {
                let i = self.scalar32(&v.src[1])?;
                let i = self.f.cast(i, Ty::F32);
                let (slope, from) = (self.step(at, chan, 1, Some(high)), self.corner(at, chan, 0, Some(high)));
                let x = self.f.f(Op::Fma, &[slope, i, from]);
                self.write(reg, x);
            }
            ("v_interp_p2_f16", _) => {
                let mut h = match mode {
                    Interp::Set(_) if whole => self.f.pure(Op::InterpHalf { at, chan, mode }, Ty::Half, &[]),
                    Interp::Vertex(_) => {
                        let j = self.scalar32(&v.src[1])?;
                        let j = self.f.cast(j, Ty::F32);
                        let so_far = self.scalar32(&v.src[2])?;
                        let so_far = self.f.cast(so_far, Ty::F32);
                        let slope = self.step(at, chan, 2, Some(high));
                        let x = self.f.f(Op::Fma, &[slope, j, so_far]);
                        let cut = self.toward_zero();
                        self.to_half(x, cut)
                    }
                    _ => return refuse("a half read as a whole"),
                };
                if v.clamp {
                    h = self.f.pure(Op::FSat, Ty::Half, &[h]);
                }
                self.write_half(reg, v.opsel & 8 != 0, h);
            }
            _ => return Err(Refused(format!("{name} is not translated"))),
        }
        Ok(())
    }

    fn halves_of(&mut self, reg: u8, nibble: u32, kind: u8) -> [V; 2] {
        if kind == 0 && !matches!(nibble, 5 | 6) {
            return [Reg::Low(reg), Reg::High(reg)].map(|r| {
                let h = self.read(r);
                self.f.cast(h, Ty::F32)
            });
        }
        let word = self.read(Reg::Word(reg));
        let signed = if kind == 0 { nibble == 6 } else { nibble == 8 || kind == 2 };
        [0, 16].map(|at| {
            let (at, n) = (self.f.word(at), self.f.word(16));
            let bits = self.f.u(if signed { Op::SBits } else { Op::UBits }, &[word, at, n]);
            if kind != 0 {
                return bits;
            }
            let x = self.f.f(if signed { Op::SToF } else { Op::UToF }, &[bits]);
            let k = self.f.float(if signed { 1.0 / 32767.0 } else { 1.0 / 65535.0 });
            let x = self.f.f(Op::FMul, &[x, k]);
            if signed {
                let low = self.f.float(-1.0);
                self.f.f(Op::FMax, &[x, low])
            } else {
                x
            }
        })
    }

    pub fn export(&mut self, target: u8, src: &[Option<Operand>; 4], compr: bool, done: bool, _vm: bool) -> Done {
        if !self.pixel() {
            return refuse("an export outside a pixel");
        }
        let exec = self.exec();
        let shown = self.visible(exec);
        match target {
            0..=7 => {
                let opts = self.opts;
                let dual = opts.ps_dual_source && target <= 1;
                let slot = if dual {
                    0
                } else if opts.ps_col_format != 0 && opts.ps_shader_mask != 0 {
                    crate::native::export_slots(opts.ps_col_format, opts.ps_shader_mask)[usize::from(target)].unwrap_or(target)
                } else {
                    target
                };
                let nibble = opts.ps_col_format >> (4 * u32::from(target)) & 0xf;
                let kind = opts.ps_output_kinds[usize::from(slot & 7)];
                let ty = if kind == 0 { Ty::F32 } else { Ty::U32 };
                let zero = self.f.word(0);
                let mut parts = [self.f.cast(zero, ty); 4];
                if compr {
                    for half in 0..2usize {
                        let Some(op) = src[2 * half].or(src[2 * half + 1]) else { continue };
                        let Operand::Vector { reg, .. } = op else { return refuse("a scalar exported in halves") };
                        let [low, high] = self.halves_of(reg, nibble, kind);
                        parts[2 * half] = low;
                        parts[2 * half + 1] = high;
                    }
                } else {
                    for (part, op) in parts.iter_mut().zip(src) {
                        if let Some(op) = op {
                            let word = self.scalar32(op)?;
                            *part = self.f.cast(word, ty);
                        }
                    }
                }
                let unused = opts.ps_unused_channels >> (4 * slot) & 15;
                if unused != 15 {
                    for (k, part) in parts.iter_mut().enumerate() {
                        if unused & (1 << k) != 0 {
                            *part = self.f.cast(zero, ty);
                        }
                    }
                    self.expose(Op::Color { slot, index: if dual { target } else { 0 }, kind }, &parts, shown);
                }
            }
            8 => {
                if let Some(op) = &src[0] {
                    let z = self.scalar32(op)?;
                    let z = self.f.cast(z, Ty::F32);
                    self.expose(Op::Depth, &[z], shown);
                }
                if let Some(op) = &src[1]
                    && self.opts.target.stencil_export
                {
                    let s = self.scalar32(op)?;
                    self.expose(Op::Stencil, &[s], shown);
                }
                if let Some(op) = &src[2] {
                    let m = self.scalar32(op)?;
                    self.expose(Op::Coverage, &[m], shown);
                }
            }
            9 => {}
            _ => return refuse("an export to somewhere else"),
        }
        if done && !self.f.is(shown, 1) {
            let dead = self.f.not(shown);
            self.f.anchor(self.at, Op::Demote, Ty::None, &[dead]);
            for (at, v) in std::mem::take(&mut self.shades) {
                let inst = &mut self.f.insts[v.0 as usize];
                if at == self.at && inst.guard == Some(shown) {
                    inst.guard = None;
                }
            }
        }
        Ok(())
    }

    fn expose(&mut self, op: Op, args: &[V], shown: V) {
        let v = self.f.anchor(self.at, op, Ty::None, args);
        if !self.f.is(shown, 1) {
            self.f.insts[v.0 as usize].guard = Some(shown);
            self.shades.push((self.at, v));
        }
    }

    pub fn visible(&mut self, v: V) -> V {
        if !self.pixel() {
            return v;
        }
        let mut memo = crate::lane::maps::HashMap::default();
        let mut stack = vec![v];
        while let Some(&top) = stack.last() {
            if memo.contains_key(&top) {
                stack.pop();
                continue;
            }
            let op = self.f.op(top);
            if op == Op::Input(Input::Live) {
                let yes = self.f.yes(true);
                memo.insert(top, yes);
                stack.pop();
                continue;
            }
            if !matches!(op, Op::BAnd | Op::BOr | Op::BXor | Op::BNot | Op::Select) || self.f.ty(top) != Ty::Bool {
                memo.insert(top, top);
                stack.pop();
                continue;
            }
            let missing: Vec<V> = self.f.args(top).iter().copied().filter(|a| !memo.contains_key(a)).collect();
            if !missing.is_empty() {
                stack.extend(missing);
                continue;
            }
            let args: Args = self.f.args(top).iter().map(|a| memo[a]).collect();
            let made = self.f.pure(op, Ty::Bool, &args);
            memo.insert(top, made);
            stack.pop();
        }
        memo[&v]
    }

    pub fn finish_exports(&mut self) -> Done {
        Ok(())
    }
}
