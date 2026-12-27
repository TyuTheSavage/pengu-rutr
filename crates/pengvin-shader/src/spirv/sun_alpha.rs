//! The alpha test the PS5 Pro makes in its ray-traced sun shadows, for the Xbox programs of the same traces.
//!
//! The Xbox programs accept a triangle that is not opaque from its material record alone, so a leaf casts the whole
//! card it is drawn on. Where the record leaves the choice open (byte 4 & 0x30 is 0), the PS5 Pro reads the texture at the
//! hit and accepts it only where its alpha reaches the record's threshold. Materials with a second UV set have a layer from
//! the palette that must pass too. The walk that continues behind a near back face accepts every triangle.
//!
//! The Xbox code still runs, and its choice stays where the record makes one. The mip comes from the width of the
//! sun's cone, which the Xbox code computes for its penumbra: [`SunTrace::of`] finds where.

use std::collections::HashMap;

use super::SpirvError;
use super::lower::LoweringCtx;
use super::ops::*;
use crate::gfx10::{Cache, Encoding, Fields, Filter, ImageOp, Instruction, Lod, Operand};

/// Whether program `id` is a sun trace with near walks. The FarOnly ones run no code of their own for a triangle.
pub fn sun_trace(id: u32) -> bool {
    matches!(
        id,
        0x9f5e_fd21 | 0x44d5_1a6b | 0x8740_6d32 | 0x76bc_4f8e | 0x1ecc_6bdc | 0xcb27_e24b | 0xed16_b197 | 0xf382_4cb5 | 0x4625_ca4e | 0xc62f_8300
    )
}

/// Which of a near / continuation / far triple a walk is; the far one has no code for a triangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SunWalk {
    Near,
    Continuation,
}

/// Bytes of the program's first table: the V#s of the palette and of the material records.
pub(crate) const PALETTE: u32 = 0xc0;
pub(crate) const RECORDS: u32 = 0x100;

/// Bytes of a material record.
pub(crate) const FLAGS: u32 = 0;
pub(crate) const CHOICE: u32 = 4;
pub(crate) const INDICES: u32 = 12;
pub(crate) const VERTICES: u32 = 16;
pub(crate) const TEXTURE: u32 = 52;
pub(crate) const LAYERS: u32 = 56;
pub(crate) const UV_SCALE_OFFSET: [u32; 4] = [68, 72, 76, 80];
pub(crate) const THRESHOLD: u32 = 84;

/// Bytes of a vertex buffer: its streams' descriptions and the scale of its packed UVs.
pub(crate) const LAYER_STREAM: u32 = 4;
pub(crate) const UV_STREAMS: [u32; 2] = [12, 16];
pub(crate) const UV_SCALE: u32 = 124;

/// Wrap, bilinear, linear mip.
pub(crate) const SAMPLER: [u32; 4] = [0, 0x00c0_0000, 0x1850_0000, 0];
/// The offsets of the image instructions made here start past the end of any program.
const MADE: usize = 0x4000_0000;
/// The VGPRs they take, saved around them: T# (8), S# (4), u, v, lod, results (2).
const T: u8 = 0;
const S: u8 = 8;
const U: u8 = 12;
const V: u8 = 13;
const L: u8 = 14;
const D: u8 = 15;
const SCRATCH: u8 = 17;
/// The steps of the cone's pattern follow each other within this many instructions.
const WINDOW: u32 = 8;

/// The two rows of constants the cone's width is made of, at bytes 0xb0 and 0xc0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Row {
    Base,
    Blend,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConeRead {
    /// `lerp(s[x + 1], s[x], v[f])` of a row.
    Lerp { row: Row, f: u8, x: u8 },
    /// The blend of the base toward the second row's lerp by `v[g]`.
    Blend { g: u8 },
}

/// Follows the program's instructions to where it computes the cone.
#[derive(Default)]
struct Matcher {
    rows: Vec<(u8, Row)>,
    sub: Option<(u8, u8, u32)>,
    c_reg: Option<(u8, u32)>,
    diff_reg: Option<(u8, u32)>,
    age: u32,
}

fn vreg(op: Option<&Operand>) -> Option<u8> {
    match op {
        Some(Operand::Vector { reg, .. }) => Some(*reg),
        _ => None,
    }
}

fn sreg(op: Option<&Operand>) -> Option<u8> {
    match op {
        Some(Operand::Scalar { code, .. }) => Some(*code),
        _ => None,
    }
}

impl Matcher {
    /// Two forms, by the compiler's choice:
    /// - `v_sub t, s[x], s[x+1]`, `v_mad d, f, t, s[x+1]` (either order of f and t, or `v_fma`) for each row's lerp; the
    ///   blend `v_sub e, c, base`, `v_mac base, g, e`;
    /// - the second row folded: `v_sub t, s[x], s[x+1]`, `v_sub e, s[x+1], base`, `v_fmac e, t, f` (e = c - base),
    ///   `v_fmac base, e, g`.
    fn feed(&mut self, name: &str, fields: &Fields) -> Option<ConeRead> {
        self.age = self.age.wrapping_add(1);
        let age = self.age;
        let fresh = |at: u32| age.wrapping_sub(at) <= WINDOW;
        if let ("s_buffer_load_dwordx2" | "s_buffer_load_dwordx4", Fields::Smem { data: Some(Operand::Scalar { code, .. }), offset, .. }) = (name, fields) {
            let row = match *offset {
                0xb0 => Some(Row::Base),
                0xc0 => Some(Row::Blend),
                _ => None,
            };
            self.rows.retain(|&(x, _)| x != *code);
            if let Some(row) = row {
                self.rows.push((*code, row));
            }
            return None;
        }
        let written = crate::gfx10::effects::sgprs(fields, name, false).write;
        self.rows.retain(|&(x, _)| !written.has(usize::from(x)) && !written.has(usize::from(x) + 1));
        let Fields::Valu(v) = fields else { return None };
        let row_of = |x: u8| self.rows.iter().find(|&&(r, _)| r == x).map(|&(_, row)| row);
        let dst = vreg(v.dst.as_ref());
        match name {
            "v_sub_f32" => {
                let (a, b) = (v.src.first(), v.src.get(1));
                if let (Some(x), Some(y), Some(t)) = (sreg(a), sreg(b), dst)
                    && y == x.wrapping_add(1)
                    && row_of(x).is_some()
                {
                    self.sub = Some((x, t, age));
                    return None;
                }
                // The folded second row: e = s[x+1] - base.
                if let (Some(y), Some(_), Some(e), Some((x, _, at))) = (sreg(a), vreg(b), dst, self.sub)
                    && fresh(at)
                    && y == x.wrapping_add(1)
                    && row_of(x) == Some(Row::Blend)
                {
                    self.c_reg = Some((e, age));
                    return None;
                }
                // The first form's blend: e = c - base.
                if let Some((c, at)) = self.c_reg
                    && fresh(at)
                    && vreg(a) == Some(c)
                    && let Some(d) = dst
                {
                    self.c_reg = None;
                    self.diff_reg = Some((d, age));
                }
                None
            }
            "v_mad_f32" | "v_fma_f32" => {
                let (x, t, at) = self.sub?;
                let [Operand::Vector { reg: a, .. }, Operand::Vector { reg: b, .. }, Operand::Scalar { code, .. }] = v.src[..] else {
                    return None;
                };
                if !fresh(at) || (a != t && b != t) || code != x.wrapping_add(1) {
                    return None;
                }
                self.sub = None;
                let row = row_of(x)?;
                if row == Row::Blend {
                    self.c_reg = dst.map(|d| (d, age));
                }
                Some(ConeRead::Lerp { row, f: if a == t { b } else { a }, x })
            }
            "v_mac_f32" | "v_fmac_f32" => {
                let (a, b) = (vreg(v.src.first())?, vreg(v.src.get(1))?);
                // The folded second row: e += t * f makes e = c - base.
                if let (Some((e, at)), Some((x, t, sat))) = (self.c_reg, self.sub)
                    && fresh(at)
                    && fresh(sat)
                    && dst == Some(e)
                    && (a == t || b == t)
                    && row_of(x) == Some(Row::Blend)
                {
                    self.sub = None;
                    self.c_reg = None;
                    self.diff_reg = Some((e, age));
                    return Some(ConeRead::Lerp { row: Row::Blend, f: if a == t { b } else { a }, x });
                }
                let (d, at) = self.diff_reg?;
                if !fresh(at) || (a != d && b != d) {
                    return None;
                }
                self.diff_reg = None;
                Some(ConeRead::Blend { g: if a == d { b } else { a } })
            }
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
struct Vars {
    /// The low halves of the table's and the heap's addresses, s4 and s6 at the start; the high halves are 0.
    table: u32,
    heap: u32,
    base: u32,
    toward: u32,
    width: u32,
}

/// What the alpha test needs of a sun trace besides the triangle.
pub(crate) struct SunTrace {
    reads: HashMap<usize, ConeRead>,
    vars: Option<Vars>,
    made: usize,
    full: bool,
}

/// `None` for a program that does not compute the cone in full wherever it starts to.
pub(crate) fn cone_reads<'i>(insts: impl IntoIterator<Item = &'i Instruction>, wave64: bool) -> Option<HashMap<usize, ConeRead>> {
    let mut matcher = Matcher::default();
    let reads: HashMap<_, _> = insts
        .into_iter()
        .filter_map(|inst| Some((inst.offset, matcher.feed(inst.name()?, &inst.fields(wave64))?)))
        .collect();
    let count = |is: fn(&ConeRead) -> bool| reads.values().filter(|read| is(read)).count();
    let bases = count(|read| matches!(read, ConeRead::Lerp { row: Row::Base, .. }));
    let whole = bases > 0
        && bases == count(|read| matches!(read, ConeRead::Lerp { row: Row::Blend, .. }))
        && bases == count(|read| matches!(read, ConeRead::Blend { .. }));
    whole.then_some(reads)
}

impl SunTrace {
    pub(super) fn of<'i>(insts: impl IntoIterator<Item = &'i Instruction>, wave64: bool, full: bool) -> Option<Self> {
        cone_reads(insts, wave64).map(|reads| Self { reads, vars: None, made: 0, full })
    }
}

/// A buffer: its address (u64), its size and its stride in bytes.
#[derive(Clone, Copy)]
struct View {
    base: u32,
    size: u32,
    stride: u32,
}

/// A 2D image instruction's fields, as the decoder gives them.
fn image_fields(op: ImageOp, data: Operand, addr: Vec<Operand>, sampler: Option<Operand>, dmask: u8) -> Fields {
    Fields::Image {
        op,
        data,
        addr,
        rsrc: Operand::Vector { reg: T, dwords: 8 },
        sampler,
        dmask,
        dim: 1,
        unorm: false,
        r128: false,
        a16: false,
        d16: false,
        tfe: false,
        lwe: false,
        cache: Cache::default(),
    }
}

impl LoweringCtx<'_> {
    /// Before each instruction of a sun trace: keeps the width of the cone where the program computes it. The base
    /// is kept for every lane, the blend for those that make it.
    pub(super) fn sun_cone(&mut self) {
        let Some(sun) = &self.sun else { return };
        let read = sun.reads.get(&(self.at as usize)).copied();
        let vars = sun.vars.unwrap_or_else(|| self.sun_vars());
        let float = self.b.ty_f32();
        let two = self.b.const_f32(2.0);
        match read {
            Some(ConeRead::Lerp { row, f, x }) => {
                let words = [self.read_sgpr(x), self.read_sgpr(x + 1), self.read_vgpr(f)];
                let [to, from, f] = words.map(|word| self.b.bitcast(float, word));
                let span = self.b.emit_res(OP_F_SUB, float, &[to, from]);
                let lerp = self.b.glsl(float, GLSL_FMA, &[f, span, from]);
                if row == Row::Base {
                    let width = self.b.emit_res(OP_F_MUL, float, &[two, lerp]);
                    self.b.store(vars.base, lerp);
                    self.b.store(vars.width, width);
                } else {
                    self.b.store(vars.toward, lerp);
                }
            }
            Some(ConeRead::Blend { g }) => {
                let g = self.read_vgpr(g);
                let g = self.b.bitcast(float, g);
                let [base, toward, own] = [vars.base, vars.toward, vars.width].map(|var| self.b.load(float, var));
                let span = self.b.emit_res(OP_F_SUB, float, &[toward, base]);
                let blended = self.b.glsl(float, GLSL_FMA, &[g, span, base]);
                let width = self.b.emit_res(OP_F_MUL, float, &[two, blended]);
                let active = self.exec_active();
                let width = self.b.select(float, active, width, own);
                self.b.store(vars.width, width);
            }
            None => {}
        }
    }

    /// Made before the first instruction, while s4 and s6 are still what the dispatch gave.
    fn sun_vars(&mut self) -> Vars {
        let [table, heap] = [4, 6].map(|reg| {
            let (uint, zero, word) = (self.b.ty_u32(), self.b.const_u32(0), self.read_sgpr(reg));
            let var = self.b.local_var_init(uint, zero);
            self.b.store(var, word);
            var
        });
        let [base, toward, width] = [(); 3].map(|()| {
            let (float, zero) = (self.b.ty_f32(), self.b.const_f32(0.0));
            self.b.local_var_init(float, zero)
        });
        let vars = Vars { table, heap, base, toward, width };
        if let Some(sun) = &mut self.sun {
            sun.vars = Some(vars);
        }
        vars
    }

    /// After the program's own code for a triangle: the PS5 Pro's choice into `commit_var`.
    pub(crate) fn sun_decide(&mut self, walk: SunWalk, rq_var: u32, commit_var: u32) -> Result<(), SpirvError> {
        let Some(vars) = self.sun.as_ref().and_then(|sun| sun.vars) else { return Ok(()) };
        if walk == SunWalk::Continuation {
            let all = self.b.const_bool(true);
            self.b.store(commit_var, all);
            return Ok(());
        }
        let saved: Vec<u32> = (0..SCRATCH).map(|reg| self.read_vgpr(reg)).collect();
        let exec_all = std::mem::replace(&mut self.exec_all, true);
        let done = self.sun_alpha_test(vars, rq_var, commit_var);
        for (reg, word) in (0..).zip(saved) {
            self.write_vgpr(reg, word);
        }
        self.exec_all = exec_all;
        done
    }

    fn sun_alpha_test(&mut self, vars: Vars, rq_var: u32, commit_var: u32) -> Result<(), SpirvError> {
        let (uint, float, boolean) = (self.b.ty_u32(), self.b.ty_f32(), self.b.ty_bool());
        let pair = self.b.ty_vec2_f32();
        let candidate = self.b.const_u32(RQ_INTERSECTION_CANDIDATE);
        let [contribution, geometry, primitive, bary, t] = [
            (OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_OFFSET_KHR, uint),
            (OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR, uint),
            (OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR, uint),
            (OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR, pair),
            (OP_RAY_QUERY_GET_INTERSECTION_T_KHR, float),
        ]
        .map(|(op, ty)| self.b.emit_res(op, ty, &[rq_var, candidate]));
        let width = self.b.load(float, vars.width);
        let zero = self.b.const_u32(0);
        let [table, heap] = [vars.table, vars.heap].map(|var| {
            let low = self.b.load(uint, var);
            self.pack_u64(low, zero)
        });
        let records = self.sun_table_view(table, RECORDS);

        // The choice is read with every bit of the instance's offset, the rest of the record with 14.
        let own = self.sun_record(records, geometry, contribution);
        let choice = self.sun_word(records, own, CHOICE);
        let open = self.sun_clear(choice, 0x30);
        self.sun_when(open, |ctx| {
            let refused = ctx.b.const_bool(false);
            ctx.b.store(commit_var, refused);
            let contribution = ctx.sun_bits(contribution, 0, 0x3fff);
            let record = ctx.sun_record(records, geometry, contribution);
            let flags = ctx.sun_word(records, record, FLAGS);
            let tested = ctx.sun_clear(flags, 0x3c000);
            ctx.sun_when(tested, |ctx| {
                let [indices, vertices] = [INDICES, VERTICES].map(|at| {
                    let slot = ctx.sun_word(records, record, at);
                    let at = ctx.sun_slot(heap, slot);
                    ctx.sun_view_at(at)
                });
                let mut corners = ctx.sun_corners(indices, primitive);
                let choice = ctx.sun_word(records, record, CHOICE);
                let kept = ctx.sun_clear(choice, 0x40);
                let [first, _, last] = corners;
                corners[0] = ctx.b.select(uint, kept, first, last);
                corners[2] = ctx.b.select(uint, kept, last, first);

                let [b1, b2] = [0, 1].map(|k| ctx.b.composite_extract(float, bary, k));
                let one = ctx.b.const_f32(1.0);
                let rest = ctx.b.emit_res(OP_F_SUB, float, &[one, b1]);
                let weights = [ctx.b.emit_res(OP_F_SUB, float, &[rest, b2]), b1, b2];

                let uv = ctx.sun_uv(vertices, UV_STREAMS[0], corners, weights);
                let [su, sv, ou, ov] = UV_SCALE_OFFSET.map(|at| ctx.sun_float(records, record, at));
                let at = [[su, uv[0], ou], [sv, uv[1], ov]].map(|line| ctx.b.glsl(float, GLSL_FMA, &line));
                let texture = ctx.sun_word(records, record, TEXTURE);
                ctx.sun_bind(heap, texture);
                let lod = ctx.sun_lod(width, t)?;
                let alpha = ctx.sun_sample(at, lod)?;
                let threshold = ctx.sun_float(records, record, THRESHOLD);
                let passes = ctx.b.emit_res(OP_F_ORD_LESS_THAN_EQUAL, boolean, &[threshold, alpha]);
                ctx.b.store(commit_var, passes);

                let single = ctx.sun_clear(flags, 1 << 18);
                let layered = ctx.b.emit_res(OP_LOGICAL_NOT, boolean, &[single]);
                let layered = ctx.b.emit_res(OP_LOGICAL_AND, boolean, &[passes, layered]);
                ctx.sun_when(layered, |ctx| {
                    let palette = ctx.sun_table_view(table, PALETTE);
                    let layers = ctx.sun_word(records, record, LAYERS);
                    let layer = ctx.sun_layer(vertices, corners[0]);
                    let block = ctx.b.emit_res(OP_I_ADD, uint, &[layers, layer]);
                    let uv = ctx.sun_uv(vertices, UV_STREAMS[1], corners, weights);
                    let at = [528, 656].map(|row| {
                        let [x, y, offset] = [0, 4, 8].map(|k| ctx.sun_float(palette, block, row + k));
                        let along = ctx.b.glsl(float, GLSL_FMA, &[y, uv[1], offset]);
                        ctx.b.glsl(float, GLSL_FMA, &[x, uv[0], along])
                    });
                    let texture = ctx.sun_word(palette, block, 1936);
                    ctx.sun_bind(heap, texture);
                    let alpha = ctx.sun_sample(at, lod)?;
                    let threshold = ctx.b.const_f32(0.125);
                    let passes = ctx.b.emit_res(OP_F_ORD_LESS_THAN_EQUAL, boolean, &[threshold, alpha]);
                    ctx.b.store(commit_var, passes);
                    Ok(())
                })
            })
        })
    }

    fn sun_when(&mut self, cond: u32, body: impl FnOnce(&mut Self) -> Result<(), SpirvError>) -> Result<(), SpirvError> {
        let (then, merge) = (self.b.alloc_id(), self.b.alloc_id());
        self.b.selection_merge(merge);
        self.b.branch_cond(cond, then, merge);
        self.b.label(then);
        self.invalidate_cache();
        body(self)?;
        self.b.branch(merge);
        self.b.label(merge);
        self.invalidate_cache();
        Ok(())
    }

    fn sun_with(&mut self, op: u32, word: u32, constant: u32) -> u32 {
        let (uint, constant) = (self.b.ty_u32(), self.b.const_u32(constant));
        self.b.emit_res(op, uint, &[word, constant])
    }

    fn sun_bits(&mut self, word: u32, shift: u32, mask: u32) -> u32 {
        let word = if shift == 0 { word } else { self.sun_with(OP_SHIFT_RIGHT_LOGICAL, word, shift) };
        self.sun_with(OP_BITWISE_AND, word, mask)
    }

    /// Whether no bit of `mask` is set.
    fn sun_clear(&mut self, word: u32, mask: u32) -> u32 {
        let (boolean, zero) = (self.b.ty_bool(), self.b.const_u32(0));
        let bits = self.sun_bits(word, 0, mask);
        self.b.emit_res(OP_I_EQUAL, boolean, &[bits, zero])
    }

    fn sun_view(&mut self, words: &[u32]) -> View {
        let (uint, boolean, zero) = (self.b.ty_u32(), self.b.ty_bool(), self.b.const_u32(0));
        let high = self.sun_bits(words[1], 0, 0xffff);
        let base = self.pack_u64(words[0], high);
        let stride = self.sun_bits(words[1], 16, 0x3fff);
        let raw = self.b.emit_res(OP_I_EQUAL, boolean, &[stride, zero]);
        let scaled = self.b.emit_res(OP_I_MUL, uint, &[words[2], stride]);
        View { base, size: self.b.select(uint, raw, words[2], scaled), stride }
    }

    fn sun_table_view(&mut self, table: u32, at: u32) -> View {
        let (wide, at) = (self.b.ty_u64(), self.b.const_u64(u64::from(at)));
        let at = self.b.emit_res(OP_I_ADD, wide, &[table, at]);
        self.sun_view_at(at)
    }

    fn sun_view_at(&mut self, at: u32) -> View {
        let at = if self.opts.buffer_mirror() {
            let (wide, header) = (self.b.ty_u64(), self.b.const_u64(16));
            self.b.emit_res(OP_I_ADD, wide, &[at, header])
        } else {
            at
        };
        let words = self.load_words(at, 4, true);
        self.sun_view(&words)
    }

    /// The address of the heap's slot of 32 bytes.
    fn sun_slot(&mut self, heap: u32, slot: u32) -> u32 {
        let wide = self.b.ty_u64();
        let at = self.sun_with(OP_SHIFT_LEFT_LOGICAL, slot, 5);
        let at = self.b.emit_res(OP_U_CONVERT, wide, &[at]);
        self.b.emit_res(OP_I_ADD, wide, &[heap, at])
    }

    fn sun_record(&mut self, records: View, geometry: u32, contribution: u32) -> u32 {
        let uint = self.b.ty_u32();
        let index = self.b.emit_res(OP_I_ADD, uint, &[geometry, contribution]);
        self.b.emit_res(OP_I_MUL, uint, &[index, records.stride])
    }

    /// The dword that holds byte `at + plus` of a view, 0 past its end.
    fn sun_word(&mut self, view: View, at: u32, plus: u32) -> u32 {
        let (uint, wide, boolean) = (self.b.ty_u32(), self.b.ty_u64(), self.b.ty_bool());
        let zero = self.b.const_u32(0);
        let at = self.sun_with(OP_I_ADD, at, plus);
        let at = self.sun_with(OP_BITWISE_AND, at, !3);
        let inside = self.b.emit_res(OP_U_LESS_THAN, boolean, &[at, view.size]);
        let (before, then, merge) = (self.b.current_label(), self.b.alloc_id(), self.b.alloc_id());
        self.b.selection_merge(merge);
        self.b.branch_cond(inside, then, merge);
        self.b.label(then);
        let at = self.b.emit_res(OP_U_CONVERT, wide, &[at]);
        let at = self.b.emit_res(OP_I_ADD, wide, &[view.base, at]);
        let word = self.phys_load_u32(at);
        let end = self.b.current_label();
        self.b.branch(merge);
        self.b.label(merge);
        self.invalidate_cache();
        self.b.phi(uint, &[(word, end), (zero, before)])
    }

    fn sun_float(&mut self, view: View, at: u32, plus: u32) -> u32 {
        let float = self.b.ty_f32();
        let word = self.sun_word(view, at, plus);
        self.b.bitcast(float, word)
    }

    /// The vertices of a triangle, from an index buffer packed in clusters.
    fn sun_corners(&mut self, indices: View, primitive: u32) -> [u32; 3] {
        let uint = self.b.ty_u32();
        let zero = self.b.const_u32(0);
        let start = self.sun_word(indices, zero, 0);
        let start = self.sun_with(OP_SHIFT_LEFT_LOGICAL, start, 4);
        let start = self.sun_bits(start, 0, 0x1f_fff0);
        let start = self.sun_with(OP_BITWISE_OR, start, 12);
        let at = self.sun_with(OP_SHIFT_LEFT_LOGICAL, primitive, 2);
        let at = self.b.emit_res(OP_I_ADD, uint, &[at, start]);
        let packed = self.sun_word(indices, at, 0);
        let cluster = self.sun_bits(packed, 17, 0x7ff0);
        let [high, low] = [12, 16].map(|at| self.sun_word(indices, cluster, at));
        let high = self.sun_with(OP_SHIFT_LEFT_LOGICAL, high, 2);
        let high = self.sun_bits(high, 0, 0x1_0000);
        let low = self.sun_bits(low, 0, 0xffff);
        let first = self.b.emit_res(OP_BITWISE_OR, uint, &[high, low]);
        let first = self.sun_with(OP_SHIFT_LEFT_LOGICAL, first, 1);
        let vertices = self.sun_word(indices, zero, 4);
        let vertices = self.sun_with(OP_SHIFT_LEFT_LOGICAL, vertices, 2);
        let vertices = self.b.emit_res(OP_I_ADD, uint, &[vertices, start]);
        let vertices = self.b.emit_res(OP_I_ADD, uint, &[vertices, first]);
        [(OP_SHIFT_LEFT_LOGICAL, 1), (OP_SHIFT_RIGHT_LOGICAL, 6), (OP_SHIFT_RIGHT_LOGICAL, 13)].map(|(op, by)| {
            let offset = self.sun_with(op, packed, by);
            let offset = self.sun_bits(offset, 0, 0xfe);
            let at = self.b.emit_res(OP_I_ADD, uint, &[vertices, offset]);
            let both = self.sun_word(indices, at, 0);
            let half = self.sun_bits(at, 0, 2);
            let half = self.sun_with(OP_SHIFT_LEFT_LOGICAL, half, 3);
            let index = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, uint, &[both, half]);
            self.sun_bits(index, 0, 0xffff)
        })
    }

    /// A vertex's place in the stream that `description` gives.
    fn sun_vertex(&mut self, description: u32, vertex: u32) -> u32 {
        let uint = self.b.ty_u32();
        let stride = self.sun_bits(description, 3, 60);
        let start = self.sun_bits(description, 7, 0x1ff_fffc);
        let at = self.b.emit_res(OP_I_MUL, uint, &[vertex, stride]);
        self.b.emit_res(OP_I_ADD, uint, &[at, start])
    }

    /// The UV at the hit: two floats a vertex, or two scaled 16-bit fractions.
    fn sun_uv(&mut self, vertices: View, stream: u32, corners: [u32; 3], weights: [u32; 3]) -> [u32; 2] {
        let (float, boolean, pair) = (self.b.ty_f32(), self.b.ty_bool(), self.b.ty_vec2_f32());
        let (zero, two) = (self.b.const_u32(0), self.b.const_u32(2));
        let description = self.sun_word(vertices, zero, stream);
        let format = self.sun_bits(description, 0, 15);
        let floats = self.b.emit_res(OP_I_EQUAL, boolean, &[format, two]);
        let scale = self.sun_float(vertices, zero, UV_SCALE);
        let uv = corners.map(|vertex| {
            let at = self.sun_vertex(description, vertex);
            let words = [0, 4].map(|k| self.sun_word(vertices, at, k));
            let packed = self.b.glsl(pair, GLSL_UNPACK_SNORM_2X16, &[words[0]]);
            [0, 1].map(|k| {
                let own = self.b.bitcast(float, words[k]);
                let fraction = self.b.composite_extract(float, packed, k as u32);
                let scaled = self.b.emit_res(OP_F_MUL, float, &[scale, fraction]);
                self.b.select(float, floats, own, scaled)
            })
        });
        [0, 1].map(|k| {
            let sum = self.b.emit_res(OP_F_MUL, float, &[weights[0], uv[0][k]]);
            let sum = self.b.glsl(float, GLSL_FMA, &[weights[1], uv[1][k], sum]);
            self.b.glsl(float, GLSL_FMA, &[weights[2], uv[2][k], sum])
        })
    }

    /// The byte offset of the palette layer a vertex names, one of 64 in its stream's second byte.
    fn sun_layer(&mut self, vertices: View, vertex: u32) -> u32 {
        let (uint, float, zero) = (self.b.ty_u32(), self.b.ty_f32(), self.b.const_u32(0));
        let description = self.sun_word(vertices, zero, LAYER_STREAM);
        let at = self.sun_vertex(description, vertex);
        let word = self.sun_word(vertices, at, 0);
        let byte = self.sun_bits(word, 8, 0xff);
        let mut layer = self.b.emit_res(OP_CONVERT_U_TO_F, float, &[byte]);
        for factor in [1.0 / 255.0, 63.0] {
            let factor = self.b.const_f32(factor);
            layer = self.b.emit_res(OP_F_MUL, float, &[factor, layer]);
        }
        let layer = self.b.emit_res(OP_CONVERT_F_TO_U, uint, &[layer]);
        self.sun_with(OP_SHIFT_LEFT_LOGICAL, layer, 4)
    }

    /// Puts the texture of a heap slot where the image instructions made here read it.
    fn sun_bind(&mut self, heap: u32, slot: u32) {
        let slot = self.sun_bits(slot, 0, 0x07ff_ffff);
        let at = self.sun_slot(heap, slot);
        if self.opts.texture_mirror() {
            let uint = self.b.ty_u32();
            let low = self.b.emit_res(OP_U_CONVERT, uint, &[at]);
            let place = self.sun_with(OP_SHIFT_RIGHT_LOGICAL, low, 5);
            self.write_vgpr(T, place);
            return;
        }
        for (reg, word) in (T..).zip(self.load_words(at, 8, true)) {
            self.write_vgpr(reg, word);
        }
    }

    /// An image instruction on the texture [`Self::sun_bind`] put in place: a heap slot's T#, in the card's layout.
    fn sun_image(&mut self, opcode: u16) -> Instruction {
        let made = self.sun.as_mut().map_or(0, |sun| {
            sun.made += 1;
            sun.made
        });
        let offset = MADE + 4 * made;
        self.tsharps.native.insert(offset);
        Instruction::new(offset, Encoding::Mimg, opcode, vec![0, 0])
    }

    /// The level for the bound texture: the cone's at distance `t`, but never under 64 texels a side.
    fn sun_lod(&mut self, width: u32, t: u32) -> Result<u32, SpirvError> {
        if self.sun.as_ref().is_some_and(|sun| sun.full) {
            return Ok(self.b.const_f32(0.0));
        }
        let (uint, float) = (self.b.ty_u32(), self.b.ty_f32());
        let zero = self.b.const_u32(0);
        self.write_vgpr(L, zero);
        let size = Operand::Vector { reg: D, dwords: 2 };
        let level = vec![Operand::Vector { reg: L, dwords: 1 }];
        let query = self.sun_image(0x00e);
        self.lower_image(&query, "image_get_resinfo", &image_fields(ImageOp::Size, size, level, None, 0x3))?;
        let sides = [self.read_vgpr(D), self.read_vgpr(D + 1)];
        let side = self.b.glsl(uint, GLSL_U_MIN, &sides);
        let side = self.b.emit_res(OP_CONVERT_U_TO_F, float, &[side]);
        let two = self.b.const_f32(2.0);
        let across = self.b.emit_res(OP_F_MUL, float, &[width, t]);
        let across = self.b.emit_res(OP_F_MUL, float, &[two, across]);
        let none = self.b.const_f32(0.0);
        let levels = [(across, 7.0), (side, -6.0)].map(|(texels, bias)| {
            let bias = self.b.const_f32(bias);
            let level = self.b.glsl(float, GLSL_LOG2, &[texels]);
            let level = self.b.emit_res(OP_F_ADD, float, &[level, bias]);
            self.b.glsl(float, GLSL_N_MAX, &[none, level])
        });
        Ok(self.b.glsl(float, GLSL_N_MIN, &levels))
    }

    /// The alpha of the bound texture.
    fn sun_sample(&mut self, uv: [u32; 2], lod: u32) -> Result<u32, SpirvError> {
        let (uint, float) = (self.b.ty_u32(), self.b.ty_f32());
        for (reg, word) in (S..).zip(SAMPLER) {
            let word = self.b.const_u32(word);
            self.write_vgpr(reg, word);
        }
        for (reg, value) in [(U, uv[0]), (V, uv[1]), (L, lod)] {
            let word = self.b.bitcast(uint, value);
            self.write_vgpr(reg, word);
        }
        let sample = self.sun_image(0x024);
        self.literal_samplers.insert(sample.offset, super::execflow::Sampler::Fixed(SAMPLER));
        let op = ImageOp::Sample(Filter { lod: Lod::Level, ..Filter::default() });
        let at = [U, V, L].map(|reg| Operand::Vector { reg, dwords: 1 }).to_vec();
        let alpha = Operand::Vector { reg: D, dwords: 1 };
        let sampler = Operand::Vector { reg: S, dwords: 4 };
        self.lower_image(&sample, "image_sample_l", &image_fields(op, alpha, at, Some(sampler), 0x8))?;
        let alpha = self.read_vgpr(D);
        Ok(self.b.bitcast(float, alpha))
    }
}
