mod guarded;
mod texels;
mod windows;

use crate::gfx10::effects::{Effects, Fence, Vgprs};

pub(super) struct NvkRows {
    descriptor: [u32; 4],
    rows: Vec<(u32, u8, u16)>,
    outputs: Vgprs,
    words: u8,
    active: u32,
}


use crate::spirv::cfg::Cond;
use crate::gfx10::{Encoding, Instruction, NULL, Operand};

use super::{HostGfx, ShaderStage, SpirvError};
use super::buffer_modes::KnownModes;
use super::lower::LoweringCtx;
use super::table_cbv::View;
use super::ops::*;
use super::salu::atomic_op_from_name;

pub(crate) fn vertex_buffer_load(name: &str) -> bool {
    name.contains("_load_")
}

const IN_PLACE: u32 = 4 | 5 << 3 | 6 << 6 | 7 << 9;

#[derive(Clone, Copy)]
struct NativeAccess {
    v: [u32; 4],
    base_va: u32,
    stride: u32,
    at: [u32; 3],
    soff_is_zero: bool,
    data_reg: u8,
    dwords: u8,
    rsrc_code: u8,
    known: KnownModes,
}

#[derive(Clone, Copy)]
enum SplitFormat {
    Packed(u32),
    Descriptor(u32),
}

pub(super) struct GuardedFormat {
    head: usize,
    source: usize,
    next: usize,
    site: usize,
    uses: Vec<usize>,
    pub(super) word: u8,
    pub(super) value: Option<TypedVSharp>,
    window: Option<MeshIndexWindow>,
}

#[derive(Clone, Copy)]
pub(super) struct MeshIndexWindow {
    label: u32,
    descriptor: [u32; 4],
    last_index: u32,
    byte_end: u32,
}

#[derive(Clone, Copy)]
pub(super) struct TypedVSharp {
    split: SplitFormat,
    raw_w3: u32,
    channels: u32,
    last_byte: u32,
    align_mask: u32,
    bytes: u32,
    static_align_mask: Option<u32>,
    none: u32,
    filled_mask: Option<u32>,
}

#[derive(Clone, Copy)]
struct NativeUnaligned {
    aligned_w0: u32,
    adj_w1: u32,
    raw_records: u32,
    disp32: u32,
    unaligned: u32,
}

/// The card's formatted access: whether it takes this `V#`, the descriptor it reads, which components are filled, the channel count and why it misses.
type CardFormatted = (u32, u32, [Option<u32>; 4], u32, [Option<u32>; 4]);

#[derive(Clone, Copy)]
pub(crate) struct Bounds {
    gate: Option<u32>,
    limit: u32,
    checks_offset: Option<u32>,
    check_offset_const: bool,
    byte_off: u32,
    vertex: Option<(u32, u32, u32)>,
}

struct UnalignedSplit {
    nfmt: u32,
    is_raw32: u32,
    lane_ok: u32,
    chan_step: u32,
    single_w3: u32,
    end: u32,
}

struct NumberFormat {
    one: u32,
    is_int: u32,
    is_unorm: u32,
    is_snorm: u32,
    signed: u32,
    is_num: u32,
}

impl<'a> LoweringCtx<'a> {

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_buffer(
        &mut self,
        inst: &Instruction,
        name: &str,
        data: Option<Operand>,
        addr: Operand,
        rsrc: Operand,
        soffset: Operand,
        offset: u16,
        offen: bool,
        idxen: bool,
        format: Option<u8>,
        lds: bool,
    ) -> Result<(), SpirvError> {
        let rooted = !lds
            && matches!(data, Some(Operand::Vector { reg, dwords })
                if self.root_buffer_load(inst, name, reg, addr, soffset, offset, offen, idxen, dwords));
        if !rooted {
            let loads = self.nvk_loads;
            if self.opts.nvk_ir() && !self.coherent && self.reads_cannot_fault()
                && self.table_views.buffers.get(&inst.offset).is_some_and(|binding| binding.immutable)
            {
                self.nvk_loads = super::nvk::Loads::Invariant;
            }
            let result = self.lower_buffer_access(inst, name, data, addr, rsrc, soffset, offset, offen, idxen, format, lds);
            self.nvk_loads = loads;
            result?;
        }
        if self.opts.long_sun_depth && self.opts.stage == ShaderStage::Compute
            && self.opts.variants.is_none() && name == "buffer_load_dword" && offen && !idxen
            && let Some(Operand::Vector { reg, dwords: 1 }) = data
            && let Operand::Vector { reg: index, .. } = addr
            && super::c2::bias_load(&self.plan.program, inst.offset, offset)
        {
            let byte_index = self.read_vgpr(index);
            let value = self.read_vgpr(reg);
            let corrected = super::c2::receiver_bias(&mut self.b, byte_index, value);
            self.write_vgpr(reg, corrected);
        }
        Ok(())
    }

    fn fetches_views(&self) -> bool {
        self.opts.nvk_constants() && self.space == super::task::Space::Memory && !self.code_space
    }

    fn lower_view(&mut self, site: usize, name: &str, slot: super::mirror::Slot, view: [u32; 4], at: Option<u8>, data: u8) {
        let at = match at {
            Some(at) => self.read_vgpr(at),
            None => self.b.const_u32(0),
        };
        let count = format_comp_count(name);
        if name.starts_with("buffer_load_") {
            let immutable = self.table_views.sources.get(&site).is_some_and(|source| source.immutable);
            let mut words = self.fetch_view(slot, at, immutable);
            if count == 4 && !immutable {
                words[3] = self.alpha_outside(view, at, words[3]);
            }
            for (c, value) in words.into_iter().enumerate().take(count) {
                self.write_vgpr(data.saturating_add(c as u8), value);
            }
            return;
        }
        let mut values = [self.b.const_u32(0); 4];
        if name.contains("_d16_") {
            let format = self.buffer_format(view[3], None);
            let (integer, signed) = self.d16_ints(format);
            for (c, value) in values.iter_mut().enumerate().take(count) {
                let word = self.read_vgpr(data.saturating_add((c / 2) as u8));
                *value = self.half_channel(word, c % 2 == 1, integer, signed).0;
            }
        } else {
            for (c, value) in values.iter_mut().enumerate().take(count) {
                *value = self.read_vgpr(data.saturating_add(c as u8));
            }
        }
        self.store_view(slot, view, at, &values[..count]);
    }

    fn alpha_outside(&mut self, [_, _, records, modes]: [u32; 4], at: u32, alpha: u32) -> u32 {
        let word = self.b.ty_u32();
        let flag = self.b.ty_bool();
        let format = self.buffer_format(modes, None);
        let (integer, _) = self.d16_ints(format);
        let [zero, whole, float, from, bits] = [0, 1, 0x3f80_0000, 9, 3].map(|v| self.b.const_u32(v));
        let one = self.b.select(word, integer, whole, float);
        let select = self.b.emit_res(OP_BITFIELD_U_EXTRACT, word, &[modes, from, bits]);
        let filled = self.b.emit_res(OP_I_EQUAL, flag, &[select, whole]);
        let outside = self.b.select(word, filled, one, zero);
        let inside = self.b.emit_res(OP_U_LESS_THAN, flag, &[at, records]);
        self.b.select(word, inside, alpha, outside)
    }

    fn half_channel(&mut self, word: u32, high: bool, integer: u32, signed: u32) -> (u32, u32) {
        let u32_ty = self.b.ty_u32();
        let f16_ty = self.b.ty_f16();
        let u16_ty = self.b.ty_u16();
        let f32_ty = self.b.ty_f32();
        let zero32 = self.b.const_u32(0);
        let c16 = self.b.const_u32(16);
        let shifted = if high { self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[word, c16]) } else { word };
        let h_u = self.b.emit_res(OP_U_CONVERT, u16_ty, &[shifted]);
        let h = self.b.bitcast(f16_ty, h_u);
        let f = self.b.emit_res(OP_F_CONVERT, f32_ty, &[h]);
        let float = self.b.bitcast(u32_ty, f);
        let unsigned = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[shifted, zero32, c16]);
        let sign = self.b.emit_res(OP_BITFIELD_S_EXTRACT, u32_ty, &[shifted, zero32, c16]);
        let int = self.b.select(u32_ty, signed, sign, unsigned);
        (self.b.select(u32_ty, integer, int, float), unsigned)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_buffer_access(
        &mut self,
        inst: &Instruction,
        name: &str,
        data: Option<Operand>,
        addr: Operand,
        rsrc: Operand,
        soffset: Operand,
        offset: u16,
        offen: bool,
        idxen: bool,
        format: Option<u8>,
        lds: bool,
    ) -> Result<(), SpirvError> {
        if name.ends_with("_inv") || name == "buffer_gl0_inv" || name == "buffer_gl1_inv" {
            return Ok(());
        }
        if lds && self.w64.plan.needs_lds_sync {
            if self.w64_lds_read {
                self.w64_lds_sync();
            }
            self.w64_lds_written = true;
        }
        let Operand::Scalar { code: rsrc_code, .. } = rsrc else {
            return Err(SpirvError::UnsupportedOpcode {
                offset: inst.offset,
                opcode: name.to_string(),
            });
        };

        let u32_ty = self.b.ty_u32();
        self.b.ty_u64();
        let bool_ty = self.b.ty_bool();
        let zero32 = self.b.const_u32(0);

        let w0 = self.read_sgpr(rsrc_code);
        let w1 = self.read_sgpr(rsrc_code.saturating_add(1));
        let num_records = self.read_sgpr(rsrc_code.saturating_add(2));
        let w3 = self.read_sgpr(rsrc_code.saturating_add(3));

        let mut known = self.buffer_modes.get(&inst.offset).copied().unwrap_or_default();
        if self.fetches_views()
            && self.mirror_buffers.fetches.contains(&inst.offset)
            && let Operand::Vector { reg: at, .. } = addr
            && let Some(Operand::Vector { reg: data, .. }) = data
            && let Some(slot) = self.mirror_slot(inst.offset, rsrc)
        {
            self.lower_view(inst.offset, name, slot, [w0, w1, num_records, w3], idxen.then_some(at), data);
            return Ok(());
        }
        let view = self.table_views.buffers.get(&inst.offset).map(|binding| binding.view).filter(|_| {
            self.reads_cannot_fault() && !self.coherent && !self.vertex_extents() && format.is_none()
        });
        if let Some(view) = view {
            known.oob_select = Some(match view {
                View::Raw => 3,
                View::Constant => 0,
                View::Structured(_) | View::Typed => 1,
            });
            known.stride = view.stride();
        }


        let mask16 = self.b.const_u32(0xFFFF);
        let hi16 = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w1, mask16]);
        let base_va = self.pack_u64(w0, hi16);

        let c16 = self.b.const_u32(16);
        let stride = match known.stride {
            Some(s) => self.b.const_u32(s),
            None => {
                let mask14 = self.b.const_u32(0x3FFF);
                let w1_hi = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[w1, c16]);
                self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w1_hi, mask14])
            }
        };

        let Operand::Vector { reg: addr_reg, .. } = addr else {
            return Err(SpirvError::UnsupportedOpcode {
                offset: inst.offset,
                opcode: name.to_string(),
            });
        };
        known.compact_vertex &= !self.is_shared_vgpr(addr_reg);
        let (vindex, voffset) = match (idxen, offen) {
            (true, true) => (
                self.read_vgpr(addr_reg),
                self.read_vgpr(addr_reg.saturating_add(1)),
            ),
            (true, false) => (self.read_vgpr(addr_reg), zero32),
            (false, true) => (zero32, self.read_vgpr(addr_reg)),
            (false, false) => (zero32, zero32),
        };
        let soff = self.read_op_u32(&soffset);
        let v = [w0, w1, num_records, w3];
        let glc = inst.words.first().copied().unwrap_or(0) >> 14 & 1 != 0;
        if self.native_buffers()
            && !lds
            && let Some(Operand::Vector { reg: data_reg, dwords }) = data
            && (name.contains("_format_") || format.is_some() || name.starts_with("buffer_load_dword") || name.starts_with("buffer_store_dword"))
        {
            let soff_is_zero = matches!(soffset, Operand::Const(128) | Operand::Scalar { code: NULL, .. });
            let access = NativeAccess { v, base_va, stride, at: [vindex, voffset, soff], soff_is_zero, data_reg, dwords, rsrc_code, known };
            if let Some(ring) = self.opts.card_check {
                return self.checked_buffer(inst, name, [data, Some(addr), Some(rsrc), Some(soffset)], offset, offen, idxen, format, ring, access);
            }
            self.native_buffer(name, access, offset, offen, idxen, format);
            return Ok(());
        }
        if self.native_buffers()
            && let Some(op_kind) = buffer_atomic_op_kind(name)
            && let Some(Operand::Vector { reg: data_reg, .. }) = data
        {
            self.native_buffer_atomic(op_kind, glc, data_reg, v, [vindex, voffset, soff], offset, offen, idxen, known);
            return Ok(());
        }
        let cell = if data.is_some() { self.cell(inst, vindex) } else { None };
        if let Some(cell) = cell
            && let Some(Operand::Vector { reg, .. }) = data
            && !name.contains("_d16_")
        {
            let comps = format_comp_count(name);
            if name.starts_with("buffer_store_") {
                let mut values = [zero32; 4];
                for (c, value) in values.iter_mut().enumerate().take(comps) {
                    *value = self.read_vgpr(reg.saturating_add(c as u8));
                }
                self.cell_store(cell, values);
            } else {
                let values = self.cell_load(cell, comps, self.sampled_loads.contains(&inst.offset));
                self.write_vgprs(reg, values.into_iter().take(comps));
            }
            return Ok(());
        }
        let mut arms = Vec::new();
        if cell.is_none() && self.windowed()
            && (!self.coherent || self.steady_loads.contains(&inst.offset) || name.starts_with("buffer_atomic_"))
            && !lds
            && format.is_none()
            && !(idxen && self.vertex_extents() && vertex_buffer_load(name))
            && let Some(Operand::Vector { reg, dwords }) = data
        {
            let plain = matches!(soffset, Operand::Const(128) | Operand::Scalar { code: NULL, .. });
            let asked = windows::Asked { v, stride, at: [vindex, voffset, soff], plain, offset, idxen };
            match self.window_access(inst, name, asked, known, reg, dwords, glc)? {
                windows::Done::Whole => return Ok(()),
                windows::Done::Arms(open) => arms = open,
            }
        }
        let (elem_va, bounds) = self.buffer_bounds(name, [num_records, w3], base_va, stride, [vindex, voffset, soff], offset, idxen, lds, rsrc_code, known);
        let in_range_dyn = |ctx: &mut Self, e: u32| -> u32 { ctx.within(bounds, e) };
        let in_range = |ctx: &mut Self, end: u64| -> u32 {
            let e = ctx.b.const_u32(end as u32);
            in_range_dyn(ctx, e)
        };

        let active = self.exec_active();

        if lds {
            let whole = in_range(self, 4);
            let eff_cond = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[active, whole]);
            let m0 = self.read_sgpr(124);
            let merge_lbl = self.open_if(eff_cond);
            let loaded = self.load_data_word(elem_va);
            self.lds_access(m0, |ctx, lds_ptr| {
                ctx.b.store(lds_ptr, loaded);
                loaded
            });
            self.close_if(merge_lbl);
            return Ok(());
        }

        let Some(Operand::Vector {
            reg: data_reg,
            dwords,
        }) = data
        else {
            return Ok(());
        };

        if name.contains("_format_") || format.is_some() {
            let windows = self.opts.target.texel_windows
                && format.is_none() && !self.coherent && self.harness.is_none()
                && self.space == super::task::Space::Memory && !self.code_space
                && matches!(view, Some(View::Typed))
                && bounds.vertex.is_none();
            let compact = (!windows && self.opts.nvk_ir()
                && !self.opts.wave64
                && self.reads_cannot_fault()
                && name == "buffer_load_format_x"
                && format.is_none()
                && idxen
                && !offen
                && offset == 0
                && matches!(soffset, Operand::Const(128) | Operand::Scalar { code: NULL, .. })
                && bounds.vertex.is_none())
            .then(|| self.nvk_indexed_uint(v, vindex, elem_va, active, data_reg));
            let asked_format = format;
            let format = format.or(known.format.filter(|_| self.opts.target.nvidia_shapes));
            let bytes = self.formatted_byte_count(w3, format);
            let whole = in_range_dyn(self, bytes);
            let eff_cond = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[active, whole]);
            let is_store = name.contains("_store_");
            let is_d16 = name.contains("_d16_");
            let d16_hi = name.contains("_d16_hi");
            let comps = format_comp_count(name);
            let asked = self.opts.card_range.is_none_or(|(from, to)| (from..to).contains(&(inst.offset as u32)));
            let by_index = idxen && !offen && offset == 0 && matches!(soffset, Operand::Const(128)) && !is_d16 && asked;
            let on_card = self.card_formatted([w0, w1, num_records, w3], base_va, stride, asked_format, by_index, is_store);
            let card_arm = |ctx: &mut Self, body: &mut dyn FnMut(&mut Self, u32)| {
                on_card.map(|(ok, desc, _, _, why)| {
                    let arms = ctx.open_if_else(ok);
                    body(ctx, desc);
                    ctx.open_else(arms);
                    ctx.card_missed(why);
                    arms[1]
                })
            };
            if is_store {
                let mut vals = [zero32; 4];
                let mut raw_halves = [zero32; 4];
                let ints = is_d16.then(|| {
                    let fmt = self.buffer_format(w3, format);
                    self.d16_ints(fmt)
                });
                for c in 0..comps {
                    vals[c] = if let Some((is_int, is_sint)) = ints {
                        let word = self.read_vgpr(data_reg.saturating_add((c / 2) as u8));
                        let (value, raw) = self.half_channel(word, c % 2 == 1 || d16_hi, is_int, is_sint);
                        raw_halves[c] = raw;
                        value
                    } else {
                        self.read_vgpr(data_reg.saturating_add(c as u8))
                    };
                }
                let format_channels = on_card.map_or(zero32, |card| card.3);
                let card_merge = card_arm(self, &mut |ctx, desc| ctx.card_store(desc, vindex, &vals, comps, format_channels));
                let merge_lbl = self.open_if(eff_cond);
                if let Some(cell) = cell {
                    self.cell_store(cell, vals);
                } else if windows && on_card.is_none() {
                    self.texel_store(elem_va, w3, vals, is_d16.then_some(raw_halves));
                } else {
                    self.emit_formatted_store(elem_va, w3, format, &vals, comps, is_d16.then_some(raw_halves));
                }
                self.close_if(merge_lbl);
                if let Some(merge) = card_merge {
                    self.close_if(merge);
                }
            } else {
                // RDNA2 buffer loads return zero out of range, except for explicit SEL_1.
                let straight = if let Some(cell) = cell {
                    Some(self.cell_load(cell, comps, self.sampled_loads.contains(&inst.offset)))
                } else if windows {
                    Some(self.texel_load(elem_va, w3, eff_cond, comps))
                } else if on_card.is_none() && self.reads_cannot_fault() {
                    // an element not kept is read at title address 0, the arena's start, aligned for
                    // every size: never at an address the title did not give in range
                    let u64_ty = self.b.ty_u64();
                    let nowhere = self.b.const_u64(0);
                    let at = self.b.select(u64_ty, eff_cond, elem_va, nowhere);
                    Some(if format.is_none() && self.opts.target.nvidia_shapes {
                        self.emit_formatted_load_kept(at, w3, comps, eff_cond)
                    } else {
                        let loaded = self.emit_formatted_load(at, w3, format, comps);
                        let outside = self.formatted_outside(w3, format, comps);
                        std::array::from_fn(|c| {
                            if c < comps { self.b.select(u32_ty, eff_cond, loaded[c], outside[c]) } else { zero32 }
                        })
                    })
                } else {
                    None
                };
                let mut out_vars = [0u32; 4];
                if straight.is_none() {
                    for var in out_vars.iter_mut().take(comps) {
                        *var = self.b.local_var(u32_ty);
                    }
                    let checked = self.opts.card_check.zip(on_card);
                    let card_merge = if checked.is_some() { None } else { Some(()) }.and_then(|()| card_arm(self, &mut |ctx, desc| {
                        let mut loaded = ctx.card_load(desc, vindex);
                        let filled = on_card.map_or([None; 4], |card| card.2);
                        if filled.iter().take(comps).any(Option::is_some) {
                            let inside = ctx.b.emit_res(OP_U_LESS_THAN, bool_ty, &[vindex, num_records]);
                            let outside = ctx.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[inside]);
                            for c in 0..comps {
                                if let Some(filled) = filled[c] {
                                    let clear = ctx.b.emit_res(OP_LOGICAL_AND, bool_ty, &[filled, outside]);
                                    loaded[c] = ctx.b.select(u32_ty, clear, zero32, loaded[c]);
                                }
                            }
                        }
                        for c in 0..comps {
                            ctx.b.store(out_vars[c], loaded[c]);
                        }
                    }));
                    let arms = self.open_if_else(eff_cond);
                    let loaded = self.emit_formatted_load(elem_va, w3, format, comps);
                    for c in 0..comps {
                        self.b.store(out_vars[c], loaded[c]);
                    }
                    self.open_else(arms);
                    let outside = self.formatted_outside(w3, format, comps);
                    for (c, &var) in out_vars.iter().take(comps).enumerate() {
                        self.b.store(var, outside[c]);
                    }
                    self.close_if(arms[1]);
                    if let Some(merge) = card_merge {
                        self.close_if(merge);
                    }
                    if let Some((ring, (ok, desc, filled, _, _))) = checked {
                        let both = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[ok, active]);
                        let card_end = self.open_if(both);
                        let mut loaded = self.card_load(desc, vindex);
                        let inside = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[vindex, num_records]);
                        let outside = self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[inside]);
                        let mut differs = self.b.const_bool(false);
                        let mut full = [zero32; 4];
                        for c in 0..comps {
                            if let Some(filled) = filled[c] {
                                let clear = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[filled, outside]);
                                loaded[c] = self.b.select(u32_ty, clear, zero32, loaded[c]);
                            }
                            full[c] = self.b.load(u32_ty, out_vars[c]);
                            let ne = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[loaded[c], full[c]]);
                            differs = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[differs, ne]);
                            if self.opts.card_check_takes {
                                self.b.store(out_vars[c], loaded[c]);
                            }
                        }
                        self.card_check_record(ring, differs, &mut |ctx| {
                            let code_at = ctx.b.const_u32(inst.offset as u32);
                            let one = ctx.b.const_u32(1);
                            let in_range = ctx.b.select(u32_ty, eff_cond, one, zero32);
                            let again = ctx.phys_load_u32(elem_va);
                            let program = ctx.b.const_u32(ctx.opts.card_check_program);
                            [code_at, vindex, loaded[0], full[0], w0, w1, num_records, w3, in_range, again, program, zero32]
                        });
                        self.close_if(card_end);
                    }
                }
                let out = |ctx: &mut Self, c: usize| match straight {
                    Some(vals) => vals[c],
                    None => ctx.b.load(u32_ty, out_vars[c]),
                };

                if is_d16 {
                    // Each channel narrowed to a half in integer arithmetic, the same on every
                    // driver, by the interpreter's rules (`d16_load_half`, measured on RDNA2).
                    let fmt = self.buffer_format(w3, format);
                    let entry = self.format_entry(fmt);
                    let nfmt = self.entry_field(entry, 24, 3);
                    let regs = comps.div_ceil(2);
                    // `d16_hi_x` puts its half in the high half and keeps the low half: RDNA2
                    // (GFX1036).
                    if name.contains("_d16_hi_") {
                        let a_u = out(self, 0);
                        let half = self.d16_load_half(a_u, nfmt);
                        let held = self.read_vgpr(data_reg);
                        let packed = self.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[held, half, c16, c16]);
                        self.write_vgpr(data_reg, packed);
                        return Ok(());
                    }
                    for r in 0..regs {
                        let reg = data_reg.saturating_add(r as u8);
                        let a_u = out(self, r * 2);
                        let low = self.d16_load_half(a_u, nfmt);
                        let high = if r * 2 + 1 < comps {
                            let b_u = out(self, r * 2 + 1);
                            self.d16_load_half(b_u, nfmt)
                        } else {
                            let held = self.read_vgpr(reg);
                            self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[held, c16])
                        };
                        let packed = self.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[low, high, c16, c16]);
                        self.write_vgpr(reg, packed);
                    }
                } else {
                    for c in 0..comps {
                        let val = out(self, c);
                        self.write_vgpr(data_reg.saturating_add(c as u8), val);
                    }
                }
            }
            if let Some(end) = compact {
                self.close_if(end);
            }
            for end in arms.into_iter().rev() {
                self.close_if(end);
            }
            return Ok(());
        }

        if name.starts_with("buffer_atomic_") {
            let size = if name.contains("_x2") { 8 } else { 4 };
            if bounds.vertex.is_none()
                && let Some(span) = self.guarded_span(inst.offset, known, [w0, w1, num_records], stride, [vindex, voffset, soff], offset, idxen, active)
            {
                let (live, at) = self.guarded_place(&span, size);
                return self.lower_flat_atomic(name, live, at, data_reg, glc.then_some(data_reg));
            }
            let whole = in_range(self, u64::from(size));
            let eff_cond = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[active, whole]);
            return self.lower_flat_atomic(name, eff_cond, elem_va, data_reg, glc.then_some(data_reg));
        }

        let count = mem_dword_count(name, dwords) as usize;
        if bounds.vertex.is_none() && !name.starts_with("buffer_atomic_")
            && let Some(span) = self.guarded_span(inst.offset, known, [w0, w1, num_records], stride, [vindex, voffset, soff], offset, idxen, active)
        {
            if name.starts_with("buffer_store_") {
                let values = self.read_vgprs(data_reg, count);
                if self.guarded_store(name, &span, &values) {
                    return Ok(());
                }
            } else if name.starts_with("buffer_load_") {
                if let Some(words) = self.guarded_load(inst.offset, name, &span, count) {
                    self.keep_loaded(name, data_reg, words);
                    return Ok(());
                }
            }
        }
        let ends: Vec<u64> = if name.contains("byte") {
            vec![1]
        } else if name.contains("short") {
            vec![2]
        } else {
            (1..=count as u64).map(|k| 4 * k).collect()
        };
        if self.opts.nvk_vectors() && self.nvk_bounded_loads()
            && known.oob_select == Some(3) && (!idxen || known.stride == Some(0))
            && bounds.vertex.is_none() && name.starts_with("buffer_load_dword") && (1..=4).contains(&count)
        {
            let words = self.nvk_raw_words(base_va, bounds.byte_off, num_records, active, count as u32);
            self.write_vgprs(data_reg, words);
            return Ok(());
        }
        if (self.opts.target.nvk_blocks && self.opts.nvk_ir() && self.nvk_loads()
            || self.opts.nvk_vectors() && self.opts.nvk_pixel() && self.nvk_bounded_loads())
            && name.starts_with("buffer_load_dword") && (1..=4).contains(&count)
        {
            let kept = self.guards(active, bounds, &ends);
            let words = self.nvk_read_block(elem_va, &kept);
            self.write_vgprs(data_reg, words);
            return Ok(());
        }
        if view.is_some() && name.starts_with("buffer_load_dword") {
            let words = if bounds.checks_offset.is_none() && !bounds.check_offset_const {
                let valid = self.guard(active, Some((bounds, &ends)), 0);
                let wide = self.b.ty_u64();
                let zero = self.b.const_u64(0);
                let safe = self.b.select(wide, valid, elem_va, zero);
                let words = self.load_data_words(safe, count);
                words.into_iter().map(|v| self.b.select(u32_ty, valid, v, zero32)).collect()
            } else {
                self.phys_load_selected(name, active, elem_va, count, Some((bounds, &ends)))
            };
            self.write_vgprs(data_reg, words);
            return Ok(());
        }
        if name.starts_with("buffer_store_") {
            self.lower_phys_store_guarded(name, active, elem_va, data_reg, dwords, Some((bounds, &ends)))?;
        } else {
            self.lower_phys_load_guarded(name, active, elem_va, data_reg, dwords, Some((bounds, &ends)))?;
        }
        Ok(())
    }

    fn vertex_buffer_extent(&mut self, rsrc: u8) -> (u32, u32) {
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let bool_ty = self.b.ty_bool();
        let table = self.vertex_table_pointer();
        let address = self.vertex_sgpr_origin(rsrc);
        let displacement = self.b.emit_res(OP_I_SUB, u64_ty, &[address, table]);
        let first = self.b.const_u64(0);
        let table_bytes = self.b.const_u64(16 * u64::from(crate::native::VERTEX_TABLE_ENTRIES));
        let low_bits = self.b.const_u64(15);
        let nonzero = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[table, first]);
        let in_table = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[displacement, table_bytes]);
        let tail = self.b.emit_res(OP_BITWISE_AND, u64_ty, &[displacement, low_bits]);
        let aligned = self.b.emit_res(OP_I_EQUAL, bool_ty, &[tail, first]);
        let both = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[nonzero, in_table]);
        let mut is_ia = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[both, aligned]);
        for k in 1..4 {
            let place = self.b.const_u64(4 * u64::from(k));
            let expected = self.b.emit_res(OP_I_ADD, u64_ty, &[address, place]);
            let other = self.vertex_sgpr_origin(rsrc.saturating_add(k));
            let equal = self.b.emit_res(OP_I_EQUAL, bool_ty, &[other, expected]);
            is_ia = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[is_ia, equal]);
        }
        let zero = self.b.const_u32(0);
        let extent = self.b.local_var_init(u32_ty, zero);
        self.b.store(extent, zero);
        let read = self.b.alloc_id();
        let next = self.b.alloc_id();
        self.b.selection_merge(next);
        self.b.branch_cond(is_ia, read, next);
        self.b.label(read);
        let shift = self.b.const_u32(2);
        let at = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u64_ty, &[displacement, shift]);
        let sidecar = self.b.emit_res(OP_I_ADD, u64_ty, &[table, table_bytes]);
        let at = self.b.emit_res(OP_I_ADD, u64_ty, &[sidecar, at]);
        let value = self.vertex_extent_load(at);
        self.b.store(extent, value);
        self.close_if(next);
        (is_ia, self.b.load(u32_ty, extent))
    }

    fn nvk_index_format(&mut self, [base, hi, _, format]: [u32; 4]) -> (u32, u32) {
        let word = self.b.ty_u32();
        let boolean = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let high = self.b.const_u32(0xffff_0000);
        let layout = self.b.emit_res(OP_BITWISE_AND, word, &[hi, high]);
        let mut packed = |bytes: u32, kind: u32| {
            let tag = self.b.const_u32(0x1100_0204 | (kind << 12));
            let delta = self.b.emit_res(OP_BITWISE_XOR, word, &[format, tag]);
            let mask = self.b.const_u32(bytes - 1);
            let low = self.b.emit_res(OP_BITWISE_AND, word, &[base, mask]);
            let step = self.b.const_u32(bytes << 16);
            let stride = self.b.emit_res(OP_BITWISE_XOR, word, &[layout, step]);
            let mismatch = self.b.emit_res(OP_BITWISE_OR, word, &[stride, delta]);
            let mismatch = self.b.emit_res(OP_BITWISE_OR, word, &[mismatch, low]);
            self.b.emit_res(OP_I_EQUAL, boolean, &[mismatch, zero])
        };
        let half = packed(2, 11);
        let full = packed(4, 20);
        let supported = self.b.emit_res(OP_LOGICAL_OR, boolean, &[half, full]);
        (supported, half)
    }

    fn nvk_indexed_uint(
        &mut self,
        descriptor: [u32; 4],
        index: u32,
        address: u32,
        active: u32,
        dst: u8,
    ) -> u32 {
        let word = self.b.ty_u32();
        let boolean = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let [_, _, records, _] = descriptor;
        let (supported, half) = self.nvk_index_format(descriptor);
        let fast = self.open_if_else(supported);
        let valid = self.b.emit_res(OP_U_LESS_THAN, boolean, &[index, records]);
        let valid = self.b.emit_res(OP_LOGICAL_AND, boolean, &[valid, active]);
        let wide = self.b.ty_u64();
        let nowhere = self.b.const_u64(0);
        let safe = self.b.select(wide, valid, address, nowhere);
        let result = self.b.local_var(word);
        let narrow = self.open_if_else(half);
        let value = self.phys_load_u16(safe);
        let value = self.b.emit_res(OP_U_CONVERT, word, &[value]);
        self.b.store(result, value);
        self.open_else(narrow);
        let value = self.phys_load_u32(safe);
        self.b.store(result, value);
        self.close_if(narrow[1]);
        let loaded = self.b.load(word, result);
        let value = self.b.select(word, valid, loaded, zero);
        self.write_vgpr(dst, value);
        self.open_else(fast);
        fast[1]
    }

    fn nvk_index_stream(&mut self, descriptor: [u32; 4], base: u32, stride: u32, active: u32, rows: &[(u32, u8, u16)]) {
        let [_, _, records, format] = descriptor;
        let word = self.b.ty_u32();
        let vector = self.b.ty_vec(word, rows.len() as u32);
        let wide = self.b.ty_u64();
        let flag = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let one = self.b.const_u32(1);
        let indices: Vec<_> = rows.iter().map(|&(src, _, _)| src).collect();
        let (packed, half) = self.nvk_index_format(descriptor);
        let width = self.b.emit_res(OP_U_CONVERT, wide, &[stride]);
        let extent = self.b.emit_res(OP_U_CONVERT, wide, &[records]);
        let extent = self.b.emit_res(OP_I_MUL, wide, &[extent, width]);
        let end = self.b.emit_res(OP_I_ADD, wide, &[base, extent]);
        let limit = self.b.const_u64(1 << 37);
        let fits = self.b.emit_res(OP_U_LESS_THAN_EQUAL, flag, &[end, limit]);
        let direct = self.b.emit_res(OP_LOGICAL_AND, flag, &[packed, fits]);
        let arms = self.open_if_else(direct);
        let widths = self.open_if_else(half);
        let read = |ctx: &mut Self, shift: u32| {
            let amount = ctx.b.const_u32(shift);
            let nowhere = ctx.b.const_u64(0);
            let mut values = Vec::with_capacity(indices.len());
            for &index in &indices {
                let valid = ctx.b.emit_res(OP_U_LESS_THAN, flag, &[index, records]);
                let valid = ctx.b.emit_res(OP_LOGICAL_AND, flag, &[valid, active]);
                let delta = ctx.b.emit_res(OP_U_CONVERT, wide, &[index]);
                let delta = ctx.b.emit_res(OP_SHIFT_LEFT_LOGICAL, wide, &[delta, amount]);
                let addr = ctx.b.emit_res(OP_I_ADD, wide, &[base, delta]);
                let safe = ctx.b.select(wide, valid, addr, nowhere);
                let raw = if shift == 1 {
                    let part = ctx.phys_load_u16(safe);
                    ctx.b.emit_res(OP_U_CONVERT, word, &[part])
                } else {
                    ctx.phys_load_u32(safe)
                };
                values.push(ctx.b.select(word, valid, raw, zero));
            }
            (ctx.b.composite_construct(vector, &values), ctx.b.current_label())
        };
        let short = read(self, 1);
        self.open_else(widths);
        let long = read(self, 2);
        self.close_if(widths[1]);
        let fast = self.b.phi(vector, &[short, long]);
        let done = self.b.current_label();
        self.open_else(arms);
        let input = self.b.composite_construct(vector, &indices);
        let cursor = self.b.local_var(word);
        let result = self.b.local_var(vector);
        let init = self.b.const_null(vector);
        self.b.store(cursor, zero);
        self.b.store(result, init);
        let top = self.b.alloc_id();
        let body = self.b.alloc_id();
        let step = self.b.alloc_id();
        let exit = self.b.alloc_id();
        let count = self.b.const_u32(indices.len() as u32);
        self.b.branch(top);
        self.b.label(top);
        let i = self.b.load(word, cursor);
        let more = self.b.emit_res(OP_U_LESS_THAN, flag, &[i, count]);
        self.b.emit(OP_LOOP_MERGE, &[exit, step, 2]);
        self.b.branch_cond(more, body, exit);
        self.b.label(body);
        let index = self.b.emit_res(OP_VECTOR_EXTRACT_DYNAMIC, word, &[input, i]);
        let (address, bounds) = self.buffer_bounds("buffer_load_format_x", [records, format], base, stride,
            [index, zero, zero], 0, true, false, 0, KnownModes::default());
        let size = self.formatted_byte_count(format, None);
        let fits = self.within(bounds, size);
        let valid = self.b.emit_res(OP_LOGICAL_AND, flag, &[active, fits]);
        let nowhere = self.b.const_u64(0);
        let safe = self.b.select(wide, valid, address, nowhere);
        let value = self.emit_formatted_load_x(safe, format, None)[0];
        let outside = self.formatted_outside(format, None, 1)[0];
        let value = self.b.select(word, valid, value, outside);
        let old = self.b.load(vector, result);
        let updated = self.b.emit_res(OP_VECTOR_INSERT_DYNAMIC, vector, &[old, value, i]);
        self.b.store(result, updated);
        self.b.branch(step);
        self.b.label(step);
        let next = self.b.emit_res(OP_I_ADD, word, &[i, one]);
        self.b.store(cursor, next);
        self.b.branch(top);
        self.b.label(exit);
        let slow = self.b.load(vector, result);
        self.close_if(arms[1]);
        let chosen = self.b.phi(vector, &[(fast, done), (slow, exit)]);
        for (i, &(_, dst, _)) in rows.iter().enumerate() {
            let value = self.b.composite_extract(word, chosen, i as u32);
            self.write_vgpr(dst, value);
        }
    }

    pub(super) fn nvk_drain_rows(&mut self, pending: &mut Vec<NvkRows>, insts: &[Instruction]) {
        if pending.is_empty() {
            return;
        }
        let needed = insts.iter().fold(Vgprs::NONE, |touched, inst| {
            let fields = inst.fields(self.wave64);
            let e = Effects::of(inst, &fields, self.wave64);
            let regular = matches!(fields, crate::gfx10::Fields::Buffer { cache, lds: false, .. }
                if !cache.glc && !cache.dlc && !cache.slc && inst.name().is_some_and(|name| name.starts_with("buffer_load")));
            if e.fence != Fence::default() || e.exec.write || e.vgpr.relative || e.memory.write.any()
                || (e.memory.read.any() && !regular)
            {
                Vgprs::ALL
            } else {
                touched.or(e.vgpr.read).or(e.vgpr.write)
            }
        });
        while let Some(i) = pending.iter().position(|rows| insts.is_empty() || rows.outputs.overlaps(needed)) {
            self.close_fused_group();
            self.flush_pending_rfl();
            self.nvk_emit_rows(pending.remove(i));
        }
    }

    pub(super) fn nvk_buffer_rows(&mut self, insts: &[Instruction], mut pending: Option<&mut Vec<NvkRows>>) -> usize {
        if insts.len() < 3 || !self.opts.nvk_ir() || !self.opts.compute_ssa() || !self.nvk_loads()
            || self.native_buffers() || self.resource_barrier_memory & MEM_SEM_UNIFORM_MEMORY != 0
            || self.cfg.uses_dynamic_vgprs || self.rq.is_active() || self.lane_gate.is_some()
            || self.w64_local_half || self.opts.variants.is_some()
        {
            return 0;
        }
        let words = match insts[0].name() {
            Some("buffer_load_format_x") if self.reads_cannot_fault() && !self.vertex_extents() => 1u8,
            Some("buffer_load_dwordx2") => 2,
            Some("buffer_load_dwordx3") => 3,
            Some("buffer_load_dwordx4") => 4,
            _ => return 0,
        };
        let align = u32::from(words).next_power_of_two() * 4;
        let mut written = [false; 256];
        let mut rows = Vec::new();
        let mut descriptor = None;
        for inst in insts.iter().take(if words == 3 { 3 } else { 4 }) {
            if inst.name() != insts[0].name() || self.mirror_buffers.fetches.contains(&inst.offset) {
                break;
            }
            let crate::gfx10::Fields::Buffer {
                data: Some(Operand::Vector { reg: dst, dwords }),
                addr: Operand::Vector { reg, .. },
                rsrc: Operand::Scalar { code, dwords: 4 },
                soffset: Operand::Const(128) | Operand::Scalar { code: NULL, .. },
                offset, offen, idxen, format: None, lds: false, tfe: false, cache, ..
            } = inst.fields(self.wave64) else { break };
            if (if words == 1 { !idxen || offen || offset != 0 } else { idxen || !offen })
                || cache.glc || cache.dlc || cache.slc || code > 102 || dwords != words || u32::from(offset) % align != 0
                || descriptor.is_some_and(|r| r != code) || written[usize::from(reg)]
                || self.is_shared_vgpr(reg) || dst.checked_add(words - 1).is_none_or(|v| self.is_shared_vgpr(v))
            {
                break;
            }
            descriptor = Some(code);
            written[usize::from(dst)..usize::from(dst) + usize::from(words)].fill(true);
            rows.push((reg, dst, offset));
        }
        if rows.len() < 3 {
            return 0;
        }
        let count = rows.len();
        if let Some(queue) = pending.as_deref_mut() {
            self.nvk_drain_rows(queue, &insts[..count]);
        }
        self.close_fused_group();
        self.flush_pending_rfl();
        let code = descriptor.unwrap();
        let [lo, hi, records, flags] = [0, 1, 2, 3].map(|k| self.read_sgpr(code + k));
        let active = self.exec_active();
        let mut outputs = Vgprs::NONE;
        let rows = rows.into_iter().map(|(src, dst, offset)| {
            for j in 0..words {
                outputs.insert(dst + j);
            }
            (self.read_vgpr(src), dst, offset)
        }).collect();
        let packet = NvkRows { descriptor: [lo, hi, records, flags], rows, outputs, words, active };
        if words > 1 && self.exec_all && !self.wave64 && let Some(queue) = pending {
            queue.push(packet);
        } else {
            self.nvk_emit_rows(packet);
        }
        count
    }

    fn nvk_emit_rows(&mut self, packet: NvkRows) {
        let NvkRows { descriptor: [lo, hi, records, flags], rows, active, words, .. } = packet;
        let word = self.b.ty_u32();
        let wide = self.b.ty_u64();
        let lo_mask = self.b.const_u32(65535);
        let upper = self.b.emit_res(OP_BITWISE_AND, word, &[hi, lo_mask]);
        let base = self.pack_u64(lo, upper);
        let c16 = self.b.const_u32(16);
        let c14 = self.b.const_u32(14);
        let stride = self.b.emit_res(OP_BITFIELD_U_EXTRACT, word, &[hi, c16, c14]);
        if words == 1 {
            self.nvk_index_stream([lo, hi, records, flags], base, stride, active, &rows);
            return;
        }
        let align = u32::from(words).next_power_of_two() * 4;
        let boolean = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let c28 = self.b.const_u32(28);
        let c2 = self.b.const_u32(2);
        let c3 = self.b.const_u32(3);
        let oob = self.b.emit_res(OP_BITFIELD_U_EXTRACT, word, &[flags, c28, c2]);
        let raw = self.b.emit_res(OP_I_EQUAL, boolean, &[oob, c3]);
        let strided = self.b.emit_res(OP_I_EQUAL, boolean, &[oob, zero]);
        let bound = self.b.select(word, strided, stride, zero);
        let bound = self.b.select(word, raw, records, bound);
        let mut bits = self.b.emit_res(OP_BITWISE_OR, word, &[lo, bound]);
        let mut addresses = Vec::with_capacity(rows.len());
        for &(index, _, offset) in &rows {
            if self.b.alignment(index) < align {
                bits = self.b.emit_res(OP_BITWISE_OR, word, &[bits, index]);
            }
            let add = self.b.const_u32(u32::from(offset));
            let delta = self.b.emit_res(OP_I_ADD, word, &[index, add]);
            addresses.push(delta);
        }
        let mask = self.b.const_u32(align - 1);
        let low = self.b.emit_res(OP_BITWISE_AND, word, &[bits, mask]);
        let aligned = self.b.emit_res(OP_I_EQUAL, boolean, &[low, zero]);
        let present = self.b.emit_res(OP_I_NOT_EQUAL, boolean, &[records, zero]);
        let enabled = self.b.emit_res(OP_LOGICAL_AND, boolean, &[present, active]);
        let checked = self.b.emit_res(OP_LOGICAL_OR, boolean, &[raw, strided]);
        let max = self.b.const_u32(u32::MAX);
        let limit = self.b.select(word, checked, bound, max);
        let arms = self.open_if_else(aligned);
        let end = self.b.const_u64(1 << 37);
        let last = self.b.emit_res(OP_U_LESS_THAN, boolean, &[base, end]);
        let within = self.b.emit_res(OP_LOGICAL_AND, boolean, &[enabled, last]);
        let span = self.b.emit_res(OP_I_SUB, wide, &[end, base]);
        let limit64 = self.b.emit_res(OP_U_CONVERT, wide, &[limit]);
        let cap = self.b.glsl(wide, GLSL_U_MIN, &[span, limit64]);
        let cap = self.b.emit_res(OP_U_CONVERT, word, &[cap]);
        let mut fast = Vec::new();
        for &delta in &addresses {
            let fits = self.b.emit_res(OP_U_LESS_THAN, boolean, &[delta, cap]);
            let keep = self.b.emit_res(OP_LOGICAL_AND, boolean, &[fits, within]);
            fast.extend(self.nvk_indexed_row(base, delta, keep, u32::from(words)));
        }
        let row_end = self.b.current_label();
        self.open_else(arms);
        let mut slow = Vec::new();
        for &byte_off in &addresses {
            let bytes = self.b.emit_res(OP_U_CONVERT, wide, &[byte_off]);
            let addr = self.b.emit_res(OP_I_ADD, wide, &[base, bytes]);
            let bounds = Bounds {
                gate: Some(present), limit, checks_offset: Some(checked), check_offset_const: false,
                byte_off, vertex: None,
            };
            let guards = self.guards(active, bounds, &[4, 8, 12, 16][..usize::from(words)]);
            slow.extend(self.nvk_read_block(addr, &guards));
        }
        let tail_end = self.b.current_label();
        self.close_if(arms[1]);
        let values: Vec<_> = fast.into_iter().zip(slow).map(|(a, b)| {
            self.b.phi(word, &[(a, row_end), (b, tail_end)])
        }).collect();
        for ((_, dst, _), row) in rows.iter().zip(values.chunks_exact(usize::from(words))) {
            self.write_vgprs(*dst, row.iter().copied());
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn buffer_bounds(
        &mut self,
        name: &str,
        [num_records, w3]: [u32; 2],
        base_va: u32,
        stride: u32,
        [vindex, voffset, soff]: [u32; 3],
        offset: u16,
        idxen: bool,
        lds: bool,
        rsrc_code: u8,
        known: KnownModes,
    ) -> (u32, Bounds) {
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let bool_ty = self.b.ty_bool();
        let zero32 = self.b.const_u32(0);
        let inst_off = self.b.const_u32(u32::from(offset));
        let local_off = self.b.emit_res(OP_I_ADD, u32_ty, &[voffset, inst_off]);
        let byte_off = self.b.emit_res(OP_I_ADD, u32_ty, &[local_off, soff]);

        let off64 = self.b.emit_res(OP_U_CONVERT, u64_ty, &[byte_off]);
        let (idx_bytes, elem_va) = if known.stride == Some(0) {
            (None, self.b.emit_res(OP_I_ADD, u64_ty, &[base_va, off64]))
        } else {
            let idx64 = self.b.emit_res(OP_U_CONVERT, u64_ty, &[vindex]);
            let stride64 = match known.stride {
                Some(s) => self.b.const_u64(u64::from(s)),
                None => self.b.emit_res(OP_U_CONVERT, u64_ty, &[stride]),
            };
            let idx_bytes = self.b.emit_res(OP_I_MUL, u64_ty, &[idx64, stride64]);
            let a1 = self.b.emit_res(OP_I_ADD, u64_ty, &[base_va, idx_bytes]);
            (Some(idx_bytes), self.b.emit_res(OP_I_ADD, u64_ty, &[a1, off64]))
        };

        let has_records = |ctx: &mut Self| ctx.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[num_records, zero32]);
        let idx_ok = |ctx: &mut Self| {
            if idxen {
                ctx.b.emit_res(OP_U_LESS_THAN, bool_ty, &[vindex, num_records])
            } else {
                has_records(ctx)
            }
        };
        let (gate, limit, checks_offset, check_offset_const, check_off) = if let Some(mode) = known.oob_select {
            match mode {
                0 => (Some(idx_ok(self)), stride, None, true, local_off),
                2 => (Some(has_records(self)), self.b.const_u32(u32::MAX), None, false, byte_off),
                3 => (None, num_records, None, true, byte_off),
                _ => (Some(idx_ok(self)), self.b.const_u32(u32::MAX), None, false, byte_off),
            }
        } else {
            let c28 = self.b.const_u32(28);
            let c2 = self.b.const_u32(2);
            let oob = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[w3, c28, c2]);
            let mode = |ctx: &mut Self, v: u32| {
                let k = ctx.b.const_u32(v);
                ctx.b.emit_res(OP_I_EQUAL, bool_ty, &[oob, k])
            };
            let is_swo = mode(self, 0);
            let is_disabled = mode(self, 2);
            let is_raw = mode(self, 3);
            let has_records = has_records(self);
            let idx_ok = if idxen {
                self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[vindex, num_records])
            } else {
                has_records
            };
            let t = self.b.const_bool(true);
            let gate = self.b.select(bool_ty, is_disabled, has_records, idx_ok);
            let gate = self.b.select(bool_ty, is_raw, t, gate);
            let max = self.b.const_u32(u32::MAX);
            let limit = self.b.select(u32_ty, is_swo, stride, max);
            let limit = self.b.select(u32_ty, is_raw, num_records, limit);
            let checks_offset = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[is_raw, is_swo]);
            let check_off = self.b.select(u32_ty, is_swo, local_off, byte_off);
            (Some(gate), limit, Some(checks_offset), false, check_off)
        };
        // RDNA2: an access of `end` bytes at `check_off` is in range only whole (`check_off + end <= limit`).
        // OOB_SELECT 0 checks `voffset + inst_offset` against `stride`; 3 checks it plus `soffset` against `num_records`.
        let vertex = if self.vertex_extents() && idxen && !lds && vertex_buffer_load(name) {
            let (is_ia, extent) = self.vertex_buffer_extent(rsrc_code);
            let v = self.b.emit_res(OP_U_CONVERT, u64_ty, &[voffset]);
            let s = self.b.emit_res(OP_U_CONVERT, u64_ty, &[soff]);
            let i = self.b.const_u64(u64::from(offset));
            let v = self.b.emit_res(OP_I_ADD, u64_ty, &[v, s]);
            let v = self.b.emit_res(OP_I_ADD, u64_ty, &[v, i]);
            let start = match idx_bytes {
                Some(idx_bytes) => self.b.emit_res(OP_I_ADD, u64_ty, &[idx_bytes, v]),
                None => v,
            };
            Some((is_ia, extent, start))
        } else {
            None
        };
        (elem_va, Bounds { gate, limit, checks_offset, check_offset_const, byte_off: check_off, vertex })
    }

    fn within(&mut self, bounds: Bounds, end: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let old = if bounds.checks_offset.is_none() && !bounds.check_offset_const {
            bounds.gate.unwrap_or_else(|| self.b.const_bool(true))
        } else {
            let adj = match bounds.checks_offset {
                Some(checks) => {
                    let zero = self.b.const_u32(0);
                    self.b.select(u32_ty, checks, end, zero)
                }
                None => end,
            };
            let room = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[bounds.limit, adj]);
            let last = self.b.emit_res(OP_I_SUB, u32_ty, &[bounds.limit, adj]);
            let fits = self.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[bounds.byte_off, last]);
            let off_ok = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[room, fits]);
            match bounds.gate {
                Some(gate) => self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[gate, off_ok]),
                None => off_ok,
            }
        };
        let Some((is_ia, extent, start)) = bounds.vertex else { return old };
        let u64_ty = self.b.ty_u64();
        let end = self.b.emit_res(OP_U_CONVERT, u64_ty, &[end]);
        let end = self.b.emit_res(OP_I_ADD, u64_ty, &[start, end]);
        let extent = self.b.emit_res(OP_U_CONVERT, u64_ty, &[extent]);
        let fits = self.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[end, extent]);
        let fits = match bounds.gate {
            Some(gate) => self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[gate, fits]),
            None => fits,
        };
        self.b.select(bool_ty, is_ia, fits, old)
    }

    fn guard(&mut self, cond: u32, ranges: Option<(Bounds, &[u64])>, k: usize) -> u32 {
        let Some((bounds, ends)) = ranges else {
            return cond;
        };
        let bool_ty = self.b.ty_bool();
        let end = self.b.const_u32(ends[k] as u32);
        let fits = self.within(bounds, end);
        self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[cond, fits])
    }

    /// Evaluates `cond && within(bounds, ends[k])` for every monotonically increasing `ends[k]`
    /// using a single `limit - byte_off` subtraction (and single `extent - start` for vertex buffers).
    /// Every `end` in `ends` must be non-zero so `start > extent` (which clamps vertex room to `0`)
    /// fails every check.
    fn guards(&mut self, cond: u32, bounds: Bounds, ends: &[u64]) -> Vec<u32> {
        debug_assert!(ends.iter().all(|&e| e > 0), "guards requires non-zero end offsets");
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let gated_cond = match bounds.gate {
            Some(gate) => self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[cond, gate]),
            None => cond,
        };
        if self.opts.nvk_vectors() && bounds.vertex.is_none() && bounds.checks_offset.is_none() {
            if !bounds.check_offset_const {
                return vec![gated_cond; ends.len()];
            }
            let clamped = self.b.glsl(u32_ty, GLSL_U_MIN, &[bounds.limit, bounds.byte_off]);
            let remaining = self.b.emit_res(OP_I_SUB, u32_ty, &[bounds.limit, clamped]);
            return ends.iter().map(|&end| {
                let width = self.b.const_u32(end as u32);
                let inside = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[remaining, width]);
                self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[gated_cond, inside])
            }).collect();
        }
        let old_avail = if bounds.checks_offset.is_none() && !bounds.check_offset_const {
            None
        } else {
            let in_old = self.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[bounds.byte_off, bounds.limit]);
            let room_old = self.b.emit_res(OP_I_SUB, u32_ty, &[bounds.limit, bounds.byte_off]);
            let base_old = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[gated_cond, in_old]);
            let avail_old = match bounds.checks_offset {
                Some(checks) => {
                    let max = self.b.const_u32(u32::MAX);
                    self.b.select(u32_ty, checks, room_old, max)
                }
                None => room_old,
            };
            Some((base_old, avail_old))
        };
        let vertex_avail = bounds.vertex.map(|(is_ia, extent, start)| {
            let u64_ty = self.b.ty_u64();
            let zero = self.b.const_u32(0);
            let ext64 = self.b.emit_res(OP_U_CONVERT, u64_ty, &[extent]);
            let in_v = self.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[start, ext64]);
            let room64 = self.b.emit_res(OP_I_SUB, u64_ty, &[ext64, start]);
            let max_end = ends.iter().copied().max().unwrap_or(0);
            let cap64 = self.b.const_u64(max_end);
            let cap32 = self.b.const_u32(max_end as u32);
            let full_room = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[room64, cap64]);
            let room32 = self.b.emit_res(OP_U_CONVERT, u32_ty, &[room64]);
            let clamped32 = self.b.select(u32_ty, full_room, cap32, room32);
            let avail_v = self.b.select(u32_ty, in_v, clamped32, zero);
            (is_ia, avail_v)
        });
        ends.iter()
            .map(|&e| {
                let end = self.b.const_u32(e as u32);
                let old = match old_avail {
                    None => gated_cond,
                    Some((base_old, avail_old)) => {
                        let fits = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[avail_old, end]);
                        self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[base_old, fits])
                    }
                };
                match vertex_avail {
                    None => old,
                    Some((is_ia, avail_v)) => {
                        let fits_v = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[avail_v, end]);
                        let fits_v = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[gated_cond, fits_v]);
                        self.b.select(bool_ty, is_ia, fits_v, old)
                    }
                }
            })
            .collect()
    }

    /// Whether a typed access by index goes to the card's own formatted instruction (`card_host`), and the `V#` it reads; `None` where it never does.
    /// The card gives a missing channel the format's first, and its stores follow DST_SEL: selectors become SEL_0/SEL_1 and X, Y, Z, W (RX 9070 XT).
    fn card_formatted(
        &mut self,
        v: [u32; 4],
        base_va: u32,
        stride: u32,
        static_fmt: Option<u8>,
        by_index: bool,
        is_store: bool,
    ) -> Option<CardFormatted> {
        let formats = self.opts.card_formats[usize::from(is_store)];
        if formats == 0
            || !by_index
            || self.software_only
            || !self.card_host()
            || self.opts.strip_custom_ext_for_validation
            || !self.title_space()
        {
            return None;
        }
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let [w0, w1, num_records, w3] = v;
        let host_of = |f: u32| if formats >> f & 1 != 0 { gfx11_buffer_format(f) } else { 0 };
        let c8 = self.b.const_u32(8);
        let c16 = self.b.const_u32(16);
        let (host_fmt, bytes, channels, mut ok) = match static_fmt {
            Some(f) => {
                let f = u32::from(f);
                let host = host_of(f);
                if host == 0 {
                    return None;
                }
                (self.b.const_u32(host), self.b.const_u32(format_bytes(f)), self.b.const_u32(format_channels(f)), None)
            }
            None => {
                let var = match self.card_fmt_var[usize::from(is_store)] {
                    Some(var) => var,
                    None => {
                        let entries: Vec<u32> =
                            (0..=77).map(|f| self.b.const_u32(host_of(f) | format_bytes(f) << 8 | format_channels(f) << 16)).collect();
                        let var = self.const_table(u32_ty, &entries);
                        *self.card_fmt_var[usize::from(is_store)].insert(var)
                    }
                };
                let fmt = self.buffer_format(w3, None);
                let max = self.b.const_u32(77);
                let idx = self.b.glsl(u32_ty, GLSL_U_MIN, &[fmt, max]);
                let entry = self.table_entry(var, idx);
                let host = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[entry, zero, c8]);
                let bytes = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[entry, c8, c8]);
                let channels = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[entry, c16, c8]);
                (host, bytes, channels, Some(self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[host, zero])))
            }
        };
        let mut why = [ok, None, None, None];
        let mut and = |ctx: &mut Self, reason: usize, cond: u32| {
            let mut with = |held: Option<u32>| Some(held.map_or(cond, |so_far| ctx.b.emit_res(OP_LOGICAL_AND, bool_ty, &[so_far, cond])));
            ok = with(ok);
            why[reason] = with(why[reason]);
        };
        let w3_bits = self.b.const_u32(0x2080_0000);
        let w1_bits = self.b.const_u32(0x8000_0000);
        let in3 = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w3, w3_bits]);
        let in1 = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w1, w1_bits]);
        let either = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[in3, in1]);
        let plain = self.b.emit_res(OP_I_EQUAL, bool_ty, &[either, zero]);
        and(self, 1, plain);
        // An RX 9070 XT hangs on a typed load whose element is larger than the stride (measured:
        // 16_UNORM, stride 1, OOB_SELECT 0). The console's GPU finds every such access out of range.
        let fits = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[stride, bytes]);
        and(self, 2, fits);
        if let Some((low, high)) = self.harness.is_some().then(|| self.harness_window()).flatten() {
            let n64 = self.b.emit_res(OP_U_CONVERT, u64_ty, &[num_records]);
            let stride64 = self.b.emit_res(OP_U_CONVERT, u64_ty, &[stride]);
            let bytes = self.b.emit_res(OP_I_MUL, u64_ty, &[n64, stride64]);
            let element = self.b.const_u64(16);
            let reach = self.b.emit_res(OP_I_ADD, u64_ty, &[base_va, bytes]);
            let reach = self.b.emit_res(OP_I_ADD, u64_ty, &[reach, element]);
            let from = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[base_va, low]);
            let to = self.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[reach, high]);
            and(self, 3, from);
            and(self, 3, to);
        }
        // GFX12's word 1 has SWIZZLE_ENABLE in bits 30-31; word 3 has a 6-bit format at bit 12, a stride scale in 18-19 and compression in 24-27,
        // where the console's has a 7-bit format, RESOURCE_LEVEL and LLC_NOALLOC.
        let keep1 = self.b.const_u32(self.buffer_high_word(is_store));
        let keep3 = self.b.const_u32(0xF060_0FFF);
        let c12 = self.b.const_u32(12);
        let c6 = self.b.const_u32(6);
        let host_w1 = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w1, keep1]);
        let host_w3 = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w3, keep3]);
        let mut host_w3 = self.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[host_w3, host_fmt, c12, c6]);
        let mut filled = [None; 4];
        if is_store {
            let in_place = self.b.const_u32(IN_PLACE);
            host_w3 = self.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[host_w3, in_place, zero, c12]);
        } else {
            let (c1, c3, c4, c7) = (self.b.const_u32(1), self.b.const_u32(3), self.b.const_u32(4), self.b.const_u32(7));
            for c in 0..4 {
                let at = self.b.const_u32(3 * c);
                let sel = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[w3, at, c3]);
                let names = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[sel, c4]);
                let channel = self.b.emit_res(OP_I_SUB, u32_ty, &[sel, c4]);
                let lacks = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[channel, channels]);
                let missing = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[names, lacks]);
                let is_w = self.b.emit_res(OP_I_EQUAL, bool_ty, &[sel, c7]);
                let fill = self.b.select(u32_ty, is_w, c1, zero);
                filled[c as usize] = Some(self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[missing, is_w]));
                let sel = self.b.select(u32_ty, missing, fill, sel);
                host_w3 = self.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[host_w3, sel, at, c3]);
            }
        }
        let uvec4_ty = self.b.ty_uvec4();
        let desc = self.b.composite_construct(uvec4_ty, &[w0, host_w1, num_records, host_w3]);
        ok.map(|ok| (ok, desc, filled, channels, why))
    }

    fn card_check_record(&mut self, ring: u64, differs: u32, record: &mut dyn FnMut(&mut Self) -> [u32; 12]) {
        self.ring_record(ring, CARD_CHECK_HEAD, CARD_CHECK_RECORD, CARD_CHECK_KEPT as u32, differs, &mut |ctx| record(ctx).to_vec());
    }

    pub(super) fn ring_record(
        &mut self,
        ring: u64,
        head: u64,
        size: u64,
        kept: u32,
        gate: u32,
        record: &mut dyn FnMut(&mut Self) -> Vec<u32>,
    ) {
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let bool_ty = self.b.ty_bool();
        let rec_end = self.open_if(gate);
        let at = self.b.const_u64(ring);
        let word = self.title_word(at);
        let scope = self.b.const_u32(SCOPE_DEVICE);
        let order = self.b.const_u32(MEM_SEM_NONE);
        let one = self.b.const_u32(1);
        let slot = self.b.emit_res(OP_ATOMIC_I_ADD, u32_ty, &[word, scope, order, one]);
        let kept = self.b.const_u32(kept);
        let room = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[slot, kept]);
        let keep_end = self.open_if(room);
        let slot64 = self.b.emit_res(OP_U_CONVERT, u64_ty, &[slot]);
        let size = self.b.const_u64(size);
        let first = self.b.const_u64(ring + head);
        let off = self.b.emit_res(OP_I_MUL, u64_ty, &[slot64, size]);
        let at = self.b.emit_res(OP_I_ADD, u64_ty, &[first, off]);
        for (k, value) in record(self).into_iter().enumerate() {
            let step = self.b.const_u64(4 * k as u64);
            let to = self.b.emit_res(OP_I_ADD, u64_ty, &[at, step]);
            let to = self.title_word(to);
            self.b.store_aligned(to, value, 4);
        }
        self.close_if(keep_end);
        self.close_if(rec_end);
    }

    #[allow(clippy::too_many_arguments)]
    fn checked_buffer(
        &mut self,
        inst: &Instruction,
        name: &str,
        [data, addr, rsrc, soffset]: [Option<Operand>; 4],
        offset: u16,
        offen: bool,
        idxen: bool,
        format: Option<u8>,
        ring: u64,
        access: NativeAccess,
    ) -> Result<(), SpirvError> {
        let (Some(addr), Some(rsrc), Some(soffset)) = (addr, rsrc, soffset) else {
            return Ok(());
        };
        let NativeAccess { v, base_va, stride, at: [vindex, voffset, soff], data_reg, dwords, rsrc_code, .. } = access;
        let [_, _, num_records, w3] = v;
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let is_store = name.contains("_store_");
        let formatted = name.contains("_format_") || format.is_some();
        let is_d16 = formatted && name.contains("_d16_");
        let kind = 1 + 3 * u32::from(is_store) + u32::from(formatted) + u32::from(is_d16);
        let (count, regs) = buffer_counts(name, formatted, is_d16, dwords);
        let takes = self.opts.card_check_takes;
        let software = |ctx: &mut Self| {
            ctx.software_only = true;
            let lowered = ctx.lower_buffer_access(inst, name, data, addr, rsrc, soffset, offset, offen, idxen, format, false);
            ctx.software_only = false;
            lowered
        };
        let card = |ctx: &mut Self| ctx.native_buffer(name, access, offset, offen, idxen, format);
        let active = self.exec_active();
        let (own, full) = if is_store {
            let (elem_va, bounds) = self.buffer_bounds(name, [num_records, w3], base_va, stride, [vindex, voffset, soff], offset, idxen, false, rsrc_code, KnownModes::default());
            let bytes = if formatted { self.formatted_byte_count(w3, format) } else { self.b.const_u32(4 * count as u32) };
            let whole = self.within(bounds, bytes);
            let seen = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[active, whole]);
            if takes {
                software(self)?;
                let full = self.element_words(elem_va, bytes, seen);
                card(self);
                (self.element_words(elem_va, bytes, seen), full)
            } else {
                card(self);
                let own = self.element_words(elem_va, bytes, seen);
                software(self)?;
                (own, self.element_words(elem_va, bytes, seen))
            }
        } else {
            let held = self.read_vgprs(data_reg, regs);
            software(self)?;
            let full = self.read_vgprs(data_reg, regs);
            self.write_vgprs(data_reg, held);
            card(self);
            let own = self.read_vgprs(data_reg, regs);
            if !takes {
                self.write_vgprs(data_reg, full.iter().copied());
            }
            (own, full)
        };
        let inst_off = self.b.const_u32(u32::from(offset));
        let place = self.b.emit_res(OP_I_ADD, u32_ty, &[voffset, inst_off]);
        let place = self.b.emit_res(OP_I_ADD, u32_ty, &[place, soff]);
        self.card_check_differ(ring, &own, &full, active, [inst.offset as u32, vindex, place, kind], v);
        Ok(())
    }

    fn element_words(&mut self, at: u32, bytes: u32, seen: u32) -> Vec<u32> {
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let low = self.b.emit_res(OP_U_CONVERT, u32_ty, &[at]);
        let c3 = self.b.const_u32(3);
        let lead = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[low, c3]);
        let end = self.b.emit_res(OP_I_ADD, u32_ty, &[lead, bytes]);
        let aligned = self.b.const_u64(!3);
        let first = self.b.emit_res(OP_BITWISE_AND, u64_ty, &[at, aligned]);
        let vars: Vec<u32> = (0..5)
            .map(|_| {
                let var = self.b.local_var(u32_ty);
                self.b.store(var, zero);
                var
            })
            .collect();
        let read_end = self.open_if(seen);
        let one = self.b.const_u64(1);
        let c8 = self.b.const_u32(8);
        for (k, &var) in vars.iter().enumerate() {
            let from = self.b.const_u32(4 * k as u32);
            let to = self.b.const_u32(4 * k as u32 + 4);
            let reached = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[from, end]);
            let word_end = self.open_if(reached);
            let step = self.b.const_u64(4 * k as u64);
            let word_at = self.b.emit_res(OP_I_ADD, u64_ty, &[first, step]);
            let word = self.phys_load_u32(word_at);
            let below = |ctx: &mut Self, edge: u32| {
                let bits = ctx.b.emit_res(OP_I_MUL, u32_ty, &[edge, c8]);
                let shifted = ctx.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u64_ty, &[one, bits]);
                ctx.b.emit_res(OP_I_SUB, u64_ty, &[shifted, one])
            };
            let start = self.b.glsl(u32_ty, GLSL_U_MAX, &[lead, from]);
            let start = self.b.emit_res(OP_I_SUB, u32_ty, &[start, from]);
            let stop = self.b.glsl(u32_ty, GLSL_U_MIN, &[end, to]);
            let stop = self.b.emit_res(OP_I_SUB, u32_ty, &[stop, from]);
            let upto = below(self, stop);
            let before = below(self, start);
            let mask = self.b.emit_res(OP_BITWISE_XOR, u64_ty, &[upto, before]);
            let mask = self.b.emit_res(OP_U_CONVERT, u32_ty, &[mask]);
            let kept = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[word, mask]);
            self.b.store(var, kept);
            self.close_if(word_end);
        }
        self.close_if(read_end);
        vars.into_iter().map(|var| self.b.load(u32_ty, var)).collect()
    }

    pub(super) fn card_check_differ(&mut self, ring: u64, own: &[u32], full: &[u32], gate: u32, [code_at, index, place, kind]: [u32; 4], v: [u32; 4]) {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let mut differs = self.b.const_bool(false);
        let (mut which, mut mask, mut card, mut translation) = (zero, zero, zero, zero);
        for k in (0..own.len()).rev() {
            let ne = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[own[k], full[k]]);
            differs = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[differs, ne]);
            let bit = self.b.const_u32(1 << k);
            let bit = self.b.select(u32_ty, ne, bit, zero);
            mask = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[mask, bit]);
            let at = self.b.const_u32(k as u32);
            which = self.b.select(u32_ty, ne, at, which);
            card = self.b.select(u32_ty, ne, own[k], card);
            translation = self.b.select(u32_ty, ne, full[k], translation);
        }
        let differs = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[differs, gate]);
        let [w0, w1, num_records, w3] = v;
        let c8 = self.b.const_u32(8);
        let kind = self.b.const_u32(kind);
        let tag = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[which, c8]);
        let tag = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[tag, kind]);
        let code_at = self.b.const_u32(code_at);
        let program = self.b.const_u32(self.opts.card_check_program);
        self.card_check_record(ring, differs, &mut |_| [code_at, index, card, translation, w0, w1, num_records, w3, place, mask, program, tag]);
    }

    fn card_host(&self) -> bool {
        match self.opts.target.gfx {
            HostGfx::Gfx12 => true,
            HostGfx::Gfx11 => self.opts.target.gfx11_native_buffers,
            HostGfx::Gfx10_1 | HostGfx::Gfx10_3 => false,
        }
    }

    fn compact_indexed_buffers(&self) -> bool {
        self.opts.compact_buffer_ops()
            && matches!(self.opts.stage, ShaderStage::Compute | ShaderStage::Mesh)
    }

    pub(super) fn native_buffers(&self) -> bool {
        native_buffers_allowed(self.opts) && !self.software_only && self.title_space()
    }

    fn native_buffer(&mut self, name: &str, access: NativeAccess, offset: u16, offen: bool, idxen: bool, format: Option<u8>) {
        let NativeAccess { v, base_va, stride, at: [vindex, voffset, soff], soff_is_zero, data_reg, dwords, rsrc_code: rsrc, known } = access;
        let zero = self.b.const_u32(0);
        let is_store = name.contains("_store_");
        let formatted = name.contains("_format_") || format.is_some();
        // `_d16_hi`: the one half is the register's high half, the low half stays (RDNA2).
        let d16_hi = name.contains("_d16_hi");
        let voff = if offen { voffset } else { zero };
        let mut flags = self.raw_flags();
        if formatted {
            flags |= RAW_DESC_FLAG_FORMAT;
        }
        let d16 = formatted && name.contains("_d16_");
        let (count, regs) = buffer_counts(name, formatted, d16, dwords);
        // The card's typed store copies data into channels the instruction does not name (the console writes 0) and takes a two-channel format's Y from the fourth value:
        // every typed store gives the card four values, 0 past the instruction's, and Y again as the fourth for a two-channel format (RX 9070 XT).
        let given = if formatted && is_store { 4 } else { count };
        if d16 {
            flags |= RAW_DESC_FLAG_D16 | (given as u32 - 1) << RAW_DESC_D16_HALVES;
        }
        if !formatted {
            let ignores_index = known.ignores_index();
            let desc = self.native_raw_vsharp(v, !idxen && !ignores_index, known, is_store);
            let index = if idxen && !ignores_index {
                self.with_lane_known(v[3], vindex, false, known.add_tid)
            } else {
                zero
            };
            if is_store {
                let vals = self.read_vgprs(data_reg, regs);
                self.native_store_active(flags, desc, [voff, soff, index], u32::from(offset), &vals);
                return;
            }
            let mut loaded = Vec::with_capacity(regs);
            for first in (0..regs).step_by(4) {
                let n = (regs - first).min(4);
                loaded.extend(self.native_load(flags, desc, [voff, soff, index], u32::from(offset) + 4 * first as u32, n));
            }
            if idxen && self.vertex_extents() {
                self.cut_at_vertex_extent(rsrc, v, [index, voff, soff], offset, format, (count, false, false, zero, zero), known, &mut loaded);
            }
            self.write_vgprs(data_reg, loaded);
            return;
        }

        // Typed buffer accesses hang with `stride > 0` and `offset + element_size > stride`, or an address that violates the format's alignment (RX 9070 XT, Mesa `ac_shader_util.c:516`).
        // A GFX12 access by index alone takes the card's strided `V#` behind a wave-uniform test that rules both out (`strided_typed_vsharp`). Every other access, and that one where
        // the test fails, goes through an unstrided raw `V#` gated by `console_in_range`, the offset range and `align_ok`; unaligned sites split per channel behind a wave-uniform guard.
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let bool_ty = self.b.ty_bool();
        let uvec4_ty = self.b.ty_uvec4();
        let ignores_index = known.ignores_index();
        let known_format = format.or(known.format);
        let typed = if known_format.is_none() && !is_store && !d16 && (2..=4).contains(&count)
            && let Some(typed) = self.reuse_guarded_format(rsrc, v[3], count)
        {
            typed
        } else {
            self.native_typed_vsharp(v[3], known_format, is_store, count)
        };
        let zero_offset = !offen && offset == 0 && soff_is_zero;
        let needs_index = !ignores_index;
        let console_index = self.lane_index(v[3], vindex, idxen, known);
        let local = if offset == 0 {
            voff
        } else {
            let inst_off = self.b.const_u32(u32::from(offset));
            self.b.emit_res(OP_I_ADD, u32_ty, &[voff, inst_off])
        };
        let whole = if soff_is_zero {
            local
        } else {
            self.b.emit_res(OP_I_ADD, u32_ty, &[local, soff])
        };
        // The values a store gives the card, whichever `V#` it takes.
        let stored = is_store.then(|| {
            let vals = self.read_vgprs(data_reg, regs);
            let (c2, c16) = (self.b.const_u32(2), self.b.const_u32(16));
            let mut four: Vec<u32> = (0..4)
                .map(|c| match (c < count, d16) {
                    (false, _) => zero,
                    (true, false) => vals[c],
                    (true, true) => {
                        let at = self.b.const_u32(if c % 2 == 1 || d16_hi { 16 } else { 0 });
                        self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[vals[c / 2], at, c16])
                    }
                })
                .collect();
            let raw_four: [u32; 4] = [four[0], four[1], four[2], four[3]];
            let two = self.b.emit_res(OP_I_EQUAL, bool_ty, &[typed.channels, c2]);
            four[3] = self.b.select(u32_ty, two, four[1], four[3]);
            let vals: Vec<u32> = if d16 {
                (0..2).map(|r| self.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[four[2 * r], four[2 * r + 1], c16, c16])).collect()
            } else {
                four
            };
            (vals, raw_four)
        });
        let strided = (self.opts.target.gfx == HostGfx::Gfx12
            && idxen
            && !offen
            && soff_is_zero
            && needs_index
            && !d16
            && known.stride != Some(0)
            && matches!(known.oob_select, None | Some(0 | 1))
            && known.add_tid != Some(true)
            && self.harness.is_none()
            && !self.w64.active()
            && self.guarded_formats.is_empty())
        .then(|| self.strided_typed_vsharp(v, stride, u32::from(offset), &typed, known));
        let raw = |ctx: &mut Self| -> Option<Vec<u32>> {
            let (desc, call_at, call_off, in_bounds, unaligned_ctx) = {
                let compact_span = ctx.opts.stage == ShaderStage::Mesh && offen && soff_is_zero;
                let vertex = compact_span
                    && known.compact_vertex
                    && offset <= 0xfff
                    && known.oob_select == Some(3)
                    && known.add_tid == Some(false)
                    && !idxen
                    && !is_store
                    && !d16
                    && offset & 3 == 0
                    && ctx.exec_all
                    && ctx.lane_gate.is_none()
                    && !ctx.w64.active()
                    && format.is_some_and(|f| {
                        let f = u32::from(f);
                        gfx11_buffer_format(f) != 0 && format_channels(f) != 0
                    });
                let window = if idxen
                    && zero_offset
                    && !is_store
                    && !d16
                    && known.stride.is_none()
                    && known.oob_select.is_none()
                    && !(known.aligned_base && known.aligned_stride)
                {
                    let mesh_win = if !ctx.guarded_formats.is_empty() && known_format.is_none() {
                        ctx.mesh_index_window(v, stride, &typed, RAW_RECORDS)
                    } else {
                        None
                    };
                    mesh_win.or_else(|| ctx.block_index_window(rsrc, v, stride, &typed, (known_format, count), RAW_RECORDS))
                } else {
                    None
                };
                let lane_in = if vertex || window.is_some() {
                    ctx.b.const_bool(true)
                } else if (ctx.compact_indexed_buffers() || ctx.opts.stage == ShaderStage::Compute && !is_store)
                    && (idxen && zero_offset || compact_span)
                    && known.oob_select.is_none()
                {
                    ctx.indexed_record_in_range(v, stride, console_index, compact_span.then_some(local), &typed)
                } else {
                    let inside = ctx.console_in_range([stride, v[2], v[3]], [console_index, local, whole], zero_offset, typed.last_byte, known.oob_select);
                    let valid = ctx.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[typed.none]);
                    ctx.b.emit_res(OP_LOGICAL_AND, bool_ty, &[inside, valid])
                };

                let mask16 = ctx.b.const_u32(0xFFFF);
                let (adj_w0, adj_w1, whole_rem) = if !offen && (offset != 0 || !soff_is_zero) {
                    let whole64 = ctx.b.emit_res(OP_U_CONVERT, u64_ty, &[whole]);
                    let adj_va = ctx.b.emit_res(OP_I_ADD, u64_ty, &[base_va, whole64]);
                    let c32_64 = ctx.b.const_u64(32);
                    let adj_w0 = ctx.b.emit_res(OP_U_CONVERT, u32_ty, &[adj_va]);
                    let adj_hi = ctx.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u64_ty, &[adj_va, c32_64]);
                    let adj_hi = ctx.b.emit_res(OP_U_CONVERT, u32_ty, &[adj_hi]);
                    let adj_w1 = ctx.b.emit_res(OP_BITWISE_AND, u32_ty, &[adj_hi, mask16]);
                    (adj_w0, adj_w1, zero)
                } else {
                    let adj_w1 = ctx.b.emit_res(OP_BITWISE_AND, u32_ty, &[v[1], mask16]);
                    (v[0], adj_w1, whole)
                };

                let c15 = ctx.b.const_u32(15);
                let not15 = ctx.b.const_u32(!15u32);
                let base_rem = ctx.b.emit_res(OP_BITWISE_AND, u32_ty, &[adj_w0, c15]);
                let aligned_w0 = ctx.b.emit_res(OP_BITWISE_AND, u32_ty, &[adj_w0, not15]);

                const RAW_RECORDS: u32 = 0x7FFF_FFF0;
                let no_index = known.stride == Some(0) || (!idxen && known.add_tid == Some(false));
                let fold_alignment = (ctx.opts.stage == ShaderStage::Compute || ctx.compact_indexed_buffers())
                    && zero_offset
                    && idxen
                    && !no_index
                    && known_format.is_none()
                    && !(known.aligned_base && known.aligned_stride);
                let (disp32, in_range_32) = if vertex {
                    (ctx.b.emit_res(OP_I_ADD, u32_ty, &[base_rem, local]), lane_in)
                } else if let Some(window) = window {
                    let inside = ctx.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[console_index, window.last_index]);
                    let indexed = ctx.b.emit_res(OP_I_MUL, u32_ty, &[console_index, stride]);
                    let disp = ctx.b.emit_res(OP_I_ADD, u32_ty, &[indexed, base_rem]);
                    let misaligned = ctx.b.emit_res(OP_BITWISE_AND, u32_ty, &[disp, typed.align_mask]);
                    let offset = ctx.pack_u64(indexed, misaligned);
                    let fits = ctx.b.emit_res(OP_U_LESS_THAN, bool_ty, &[offset, window.byte_end]);
                    (disp, ctx.b.emit_res(OP_LOGICAL_AND, bool_ty, &[inside, fits]))
                } else if no_index && !offen {
                    (base_rem, lane_in)
                } else {
                    let limit = ctx.b.const_u32(RAW_RECORDS);
                    let max_off = ctx.b.emit_res(OP_I_SUB, u32_ty, &[limit, typed.bytes]);
                    let idx_bytes = if no_index {
                        ctx.b.const_u64(0)
                    } else {
                        let idx64 = ctx.b.emit_res(OP_U_CONVERT, u64_ty, &[console_index]);
                        let stride64 = ctx.b.emit_res(OP_U_CONVERT, u64_ty, &[stride]);
                        ctx.b.emit_res(OP_I_MUL, u64_ty, &[idx64, stride64])
                    };
                    let indexed = ctx.b.emit_res(OP_U_CONVERT, u32_ty, &[idx_bytes]);
                    let start = ctx.b.emit_res(OP_I_ADD, u32_ty, &[indexed, base_rem]);
                    let disp = ctx.b.emit_res(OP_I_ADD, u32_ty, &[start, whole_rem]);
                    let fits = if no_index || !idxen {
                        let last = ctx.b.emit_res(OP_I_SUB, u32_ty, &[max_off, start]);
                        ctx.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[whole_rem, last])
                    } else {
                        let last = ctx.b.emit_res(OP_I_SUB, u32_ty, &[max_off, base_rem]);
                        let last = ctx.b.emit_res(OP_U_CONVERT, u64_ty, &[last]);
                        let at = if fold_alignment {
                            let misaligned = ctx.b.emit_res(OP_BITWISE_AND, u32_ty, &[disp, typed.align_mask]);
                            let reject = ctx.pack_u64(zero, misaligned);
                            ctx.b.emit_res(OP_BITWISE_OR, u64_ty, &[idx_bytes, reject])
                        } else if offen {
                            let whole64 = ctx.b.emit_res(OP_U_CONVERT, u64_ty, &[whole_rem]);
                            ctx.b.emit_res(OP_I_ADD, u64_ty, &[idx_bytes, whole64])
                        } else {
                            idx_bytes
                        };
                        ctx.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[at, last])
                    };
                    (disp, ctx.b.emit_res(OP_LOGICAL_AND, bool_ty, &[lane_in, fits]))
                };
                let raw_records = ctx.b.const_u32(RAW_RECORDS);
                let may_unalign_offset = offen
                    || !soff_is_zero
                    || match typed.static_align_mask {
                        Some(0) => false,
                        Some(mask) => (u32::from(offset) & mask) != 0,
                        None => (offset & 3) != 0,
                    };
                let aligned = known.aligned_base && (no_index || known.aligned_stride) && !may_unalign_offset;
                let (fits, unaligned_ctx) = if aligned || fold_alignment || window.is_some() || typed.static_align_mask == Some(0) {
                    (in_range_32, None)
                } else {
                    let check = if vertex { base_rem } else { disp32 };
                    let rem = ctx.b.emit_res(OP_BITWISE_AND, u32_ty, &[check, typed.align_mask]);
                    let align_ok = ctx.b.emit_res(OP_I_EQUAL, bool_ty, &[rem, zero]);
                    let fits = ctx.b.emit_res(OP_LOGICAL_AND, bool_ty, &[in_range_32, align_ok]);
                    let uctx = if may_unalign_offset {
                        let not_align = ctx.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[align_ok]);
                        let unaligned = ctx.b.emit_res(OP_LOGICAL_AND, bool_ty, &[in_range_32, not_align]);
                        Some(NativeUnaligned { aligned_w0, adj_w1, raw_records, disp32, unaligned })
                    } else {
                        None
                    };
                    (fits, uctx)
                };
                let oob_voff = ctx.b.const_u32(0x8000_0000);
                let hw_voff = ctx.b.select(u32_ty, fits, disp32, oob_voff);

                let raw_desc = ctx.b.composite_construct(uvec4_ty, &[aligned_w0, adj_w1, raw_records, typed.raw_w3]);
                (raw_desc, [hw_voff, zero, zero], 0, fits, unaligned_ctx)
            };
            if let Some((vals, raw_four)) = &stored {
                let active = ctx.native_store_active(flags, desc, call_at, call_off, vals);
                if let Some(uctx) = unaligned_ctx {
                    let uactive = ctx.b.emit_res(OP_LOGICAL_AND, bool_ty, &[uctx.unaligned, active]);
                    let uctx = NativeUnaligned { unaligned: uactive, ..uctx };
                    ctx.native_unaligned_typed_store(flags, count, d16, format, &typed, uctx, *raw_four);
                }
                return None;
            }
            let mut loaded = ctx.native_load(flags, desc, call_at, call_off, regs);
            ctx.clear_filled_outside(&typed, count, d16, in_bounds, &mut loaded);
            if let Some(uctx) = unaligned_ctx {
                ctx.native_unaligned_typed_load(count, d16, format, &typed, uctx, &mut loaded);
            }
            Some(loaded)
        };
        let loaded = match strided {
            None => raw(self),
            Some((takes, desc)) => {
                let arms = self.open_if_else(takes);
                let at = [zero, zero, console_index];
                let card = if let Some((vals, _)) = &stored {
                    self.native_store_active(flags, desc, at, u32::from(offset), vals);
                    None
                } else {
                    let mut loaded = self.native_load(flags, desc, at, u32::from(offset), regs);
                    // OOB_SELECT 0 and 1 alike: the index against NUM_RECORDS, the element fitting its stride.
                    let in_bounds = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[console_index, v[2]]);
                    self.clear_filled_outside(&typed, count, d16, in_bounds, &mut loaded);
                    Some(loaded)
                };
                let card_end = self.b.current_label();
                self.open_else(arms);
                let translated = raw(self);
                let raw_end = self.b.current_label();
                self.close_if(arms[1]);
                card.zip(translated).map(|(card, translated)| {
                    card.into_iter().zip(translated).map(|(c, t)| self.b.phi(u32_ty, &[(c, card_end), (t, raw_end)])).collect()
                })
            }
        };
        let Some(mut loaded) = loaded else {
            return;
        };
        if idxen && self.vertex_extents() {
            let shape = (count, true, d16, typed.channels, typed.bytes);
            self.cut_at_vertex_extent(rsrc, v, [console_index, voff, soff], offset, format, shape, known, &mut loaded);
        }
        for (r, value) in loaded.into_iter().enumerate() {
            let reg = data_reg.saturating_add(r as u8);
            // An odd last half leaves the register's high half as it was (measured on RDNA2).
            let value = if d16 && d16_hi {
                let (held, c16) = (self.read_vgpr(reg), self.b.const_u32(16));
                self.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[held, value, c16, c16])
            } else if d16 && count % 2 == 1 && r == regs - 1 {
                let (held, c16) = (self.read_vgpr(reg), self.b.const_u32(16));
                self.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[held, value, zero, c16])
            } else {
                value
            };
            self.write_vgpr(reg, value);
        }
    }

    /// A typed load the console finds out of range reads 0 in every channel, where the card fills a channel the format lacks from DST_SEL.
    fn clear_filled_outside(&mut self, typed: &TypedVSharp, count: usize, d16: bool, in_bounds: u32, loaded: &mut [u32]) {
        let Some(filled_mask) = typed.filled_mask else {
            return;
        };
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let outside = self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[in_bounds]);
        for c in 0..count {
            let bit_c = self.b.const_u32(1u32 << (3 * c));
            let hit = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[filled_mask, bit_c]);
            let filled = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[hit, zero]);
            let clear = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[filled, outside]);
            let (r, cleared) = if d16 {
                let (at, c16) = (self.b.const_u32(16 * (c as u32 % 2)), self.b.const_u32(16));
                (c / 2, self.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[loaded[c / 2], zero, at, c16]))
            } else {
                (c, zero)
            };
            loaded[r] = self.b.select(u32_ty, clear, cleared, loaded[r]);
        }
    }

    /// The card's strided `V#` for a typed access by index at a constant `offset` in the element, and whether the console's descriptor lets the card take it (a wave-uniform test):
    /// no SWIZZLE_ENABLE or ADD_TID_ENABLE, OOB_SELECT 0 or 1, a FORMAT the host has, `offset` and the element within the stride, and a base, stride and `offset` aligned to the format.
    /// Then no access can hang the card, and OOB_SELECT 0 and 1 both reduce to the index against NUM_RECORDS: the host checks that (OOB_SELECT 1, as RADV's texel buffers).
    fn strided_typed_vsharp(&mut self, [w0, w1, num_records, w3]: [u32; 4], stride: u32, offset: u32, typed: &TypedVSharp, known: KnownModes) -> (u32, u32) {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let mut stray = Vec::new();
        let w3_bits = if known.oob_select.is_none() { 0x2000_0000 } else { 0 } | if known.add_tid.is_none() { 0x0080_0000 } else { 0 };
        if w3_bits != 0 {
            let bits = self.b.const_u32(w3_bits);
            stray.push(self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w3, bits]));
        }
        if !known.swizzle_zero {
            let swizzle = self.b.const_u32(0x8000_0000);
            stray.push(self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w1, swizzle]));
        }
        // `aligned_base` and `aligned_stride` know 4 bytes, the most any format asks.
        let mask = typed.static_align_mask.unwrap_or(3);
        if mask != 0 && !(known.aligned_base && known.aligned_stride && offset & mask == 0) {
            let mut parts = Vec::new();
            if !known.aligned_base {
                parts.push(w0);
            }
            if !known.aligned_stride {
                parts.push(stride);
            }
            if offset != 0 {
                parts.push(self.b.const_u32(offset));
            }
            if let Some(at) = parts.into_iter().reduce(|a, b| self.b.emit_res(OP_BITWISE_OR, u32_ty, &[a, b])) {
                stray.push(self.b.emit_res(OP_BITWISE_AND, u32_ty, &[at, typed.align_mask]));
            }
        }
        let element = if offset == 0 {
            typed.bytes
        } else {
            let offset = self.b.const_u32(offset);
            self.b.emit_res(OP_I_ADD, u32_ty, &[typed.bytes, offset])
        };
        let fits = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[stride, element]);
        let valid = self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[typed.none]);
        let mut takes = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[fits, valid]);
        if let Some(stray) = stray.into_iter().reduce(|a, b| self.b.emit_res(OP_BITWISE_OR, u32_ty, &[a, b])) {
            let plain = self.b.emit_res(OP_I_EQUAL, bool_ty, &[stray, zero]);
            takes = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[takes, plain]);
        }
        let host_w1 = match known.stride {
            Some(s) => {
                let mask16 = self.b.const_u32(0xFFFF);
                let high = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w1, mask16]);
                let s = self.b.const_u32(s << 16);
                self.b.emit_res(OP_BITWISE_OR, u32_ty, &[high, s])
            }
            None => {
                let keep1 = self.b.const_u32(self.buffer_high_word(false));
                self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w1, keep1])
            }
        };
        // The typed `V#`'s word 3 has OOB_SELECT 3; 1 checks the index alone.
        let structured = self.b.const_u32(!0x2000_0000);
        let host_w3 = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[typed.raw_w3, structured]);
        let uvec4_ty = self.b.ty_uvec4();
        let desc = self.b.composite_construct(uvec4_ty, &[w0, host_w1, num_records, host_w3]);
        (takes, desc)
    }

    fn vertex_extents(&self) -> bool {
        self.opts.vertex_buffer_extents.0 && self.opts.stage == ShaderStage::Vertex && self.harness.is_none()
    }

    #[allow(clippy::too_many_arguments)]
    fn cut_at_vertex_extent(
        &mut self,
        rsrc: u8,
        [_, w1, _, w3]: [u32; 4],
        [index, voff, soff]: [u32; 3],
        offset: u16,
        format: Option<u8>,
        (count, formatted, d16, channels, bytes): (usize, bool, bool, u32, u32),
        known: KnownModes,
        loaded: &mut [u32],
    ) {
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let (is_ia, extent) = self.vertex_buffer_extent(rsrc);
        let (c14, c16) = (self.b.const_u32(14), self.b.const_u32(16));
        let wide = |ctx: &mut Self, x: u32| ctx.b.emit_res(OP_U_CONVERT, u64_ty, &[x]);
        let (voff, soff, extent) = (wide(self, voff), wide(self, soff), wide(self, extent));
        let at = if known.stride == Some(0) {
            self.b.emit_res(OP_I_ADD, u64_ty, &[voff, soff])
        } else {
            let index = wide(self, index);
            let stride = match known.stride {
                Some(s) => self.b.const_u64(u64::from(s)),
                None => {
                    let s = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[w1, c16, c14]);
                    wide(self, s)
                }
            };
            let at = self.b.emit_res(OP_I_MUL, u64_ty, &[index, stride]);
            let at = self.b.emit_res(OP_I_ADD, u64_ty, &[at, voff]);
            self.b.emit_res(OP_I_ADD, u64_ty, &[at, soff])
        };
        let inst_off = self.b.const_u64(u64::from(offset));
        let start = self.b.emit_res(OP_I_ADD, u64_ty, &[at, inst_off]);
        let past = |ctx: &mut Self, end: u32| {
            let end = wide(ctx, end);
            let end = ctx.b.emit_res(OP_I_ADD, u64_ty, &[start, end]);
            let over = ctx.b.emit_res(OP_U_GREATER_THAN, bool_ty, &[end, extent]);
            ctx.b.emit_res(OP_LOGICAL_AND, bool_ty, &[is_ia, over])
        };
        if !formatted {
            for (r, value) in loaded.iter_mut().enumerate() {
                let end = self.b.const_u32(4 * (r as u32 + 1));
                let cut = past(self, end);
                *value = self.b.select(u32_ty, cut, zero, *value);
            }
            return;
        }
        let known = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[channels, zero]);
        let cut = past(self, bytes);
        let cut = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[cut, known]);
        let fmt = self.buffer_format(w3, format);
        let (is_int, _) = self.d16_ints(fmt);
        let one_int = self.b.const_u32(1);
        let one_float = self.b.const_u32(1.0_f32.to_bits());
        let one = self.b.select(u32_ty, is_int, one_int, one_float);
        let nfmt = d16.then(|| {
            let entry = self.format_entry(fmt);
            self.entry_field(entry, 24, 3)
        });
        for c in 0..count {
            let selector = self.entry_field(w3, 3 * c as u32, 3);
            let explicit_one = self.b.emit_res(OP_I_EQUAL, bool_ty, &[selector, one_int]);
            let value = self.b.select(u32_ty, explicit_one, one, zero);
            let (r, value) = match nfmt {
                Some(nfmt) => {
                    let half = self.d16_load_half(value, nfmt);
                    let at = self.b.const_u32(16 * (c as u32 % 2));
                    (c / 2, self.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[loaded[c / 2], half, at, c16]))
                }
                None => (c, value),
            };
            loaded[r] = self.b.select(u32_ty, cut, value, loaded[r]);
        }
    }

    fn with_lane_known(&mut self, w3: u32, index: u32, index_is_zero: bool, add_tid: Option<bool>) -> u32 {
        match add_tid {
            Some(false) => index,
            Some(true) => {
                let lane = self.subgroup_local_id();
                if index_is_zero {
                    lane
                } else {
                    let u32_ty = self.b.ty_u32();
                    self.b.emit_res(OP_I_ADD, u32_ty, &[index, lane])
                }
            }
            None => {
                let u32_ty = self.b.ty_u32();
                let (c1, c23) = (self.b.const_u32(1), self.b.const_u32(23));
                let add_tid = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[w3, c23, c1]);
                let lane = self.subgroup_local_id();
                let tid = self.b.emit_res(OP_I_MUL, u32_ty, &[lane, add_tid]);
                if index_is_zero {
                    tid
                } else {
                    self.b.emit_res(OP_I_ADD, u32_ty, &[index, tid])
                }
            }
        }
    }

    fn compute_index_window(
        &mut self,
        label: u32,
        descriptor: [u32; 4],
        stride: u32,
        typed: &TypedVSharp,
        raw_records: u32,
    ) -> MeshIndexWindow {
        let [base, _, records, _] = descriptor;
        let [unindexed, enabled] = self.indexed_constraints(descriptor, stride, None, typed);
        let ty = self.b.ty_u32();
        let wide = self.b.ty_u64();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let one = self.b.const_u32(1);
        let all = self.b.const_u32(u32::MAX);
        let msb = self.b.glsl(ty, GLSL_FIND_U_MSB, &[stride]);
        let bits = self.b.emit_res(OP_I_ADD, ty, &[msb, one]);
        let no_wrap = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, ty, &[all, bits]);
        let last = self.b.emit_res(OP_I_SUB, ty, &[records, one]);
        let limit = self.b.select(ty, unindexed, all, last);
        let last_index = self.b.glsl(ty, GLSL_U_MIN, &[no_wrap, limit]);
        let some = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[records, zero]);
        let count_ok = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[unindexed, some]);
        let valid = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[enabled, count_ok]);
        let end = self.b.const_u32(raw_records + 1);
        let bias = self.entry_field(base, 0, 4);
        let end = self.b.emit_res(OP_I_SUB, ty, &[end, typed.bytes]);
        let end = self.b.emit_res(OP_I_SUB, ty, &[end, bias]);
        let end = self.b.select(ty, valid, end, zero);
        let byte_end = self.b.emit_res(OP_U_CONVERT, wide, &[end]);
        MeshIndexWindow { label, descriptor, last_index, byte_end }
    }

    fn block_index_window(
        &mut self,
        rsrc: u8,
        descriptor: [u32; 4],
        stride: u32,
        typed: &TypedVSharp,
        format_key: (Option<u8>, usize),
        raw_records: u32,
    ) -> Option<MeshIndexWindow> {
        if !self.opts.compact_buffer_ops()
            || !self.opts.target.native_lanes()
            || (self.wave64 && self.opts.stage != ShaderStage::Mesh)
            || self.harness.is_some()
            || self.opts.probe.is_some()
        {
            return None;
        }
        let label = self.b.current_label();
        let key = (label, descriptor, format_key.0, format_key.1);
        if let Some(&window) = self.block_index_windows.get(&key) {
            return Some(window);
        }
        let block_id = self.last_block?;
        let mut count = 0usize;
        for inst in &self.cfg.blocks[block_id].insts {
            let Some(name) = inst.name() else { continue };
            if !name.starts_with("buffer_load_format_") && !name.starts_with("tbuffer_load_format_") {
                continue;
            }
            if name.contains("_d16_") {
                continue;
            }
            if matches!(
                inst.fields(self.wave64),
                crate::gfx10::Fields::Buffer {
                    rsrc: Operand::Scalar { code, dwords: 4 },
                    idxen: true,
                    offen: false,
                    offset: 0,
                    lds: false,
                    tfe: false,
                    ..
                } if code == rsrc
            ) {
                count += 1;
                if count >= 4 {
                    break;
                }
            }
        }
        if count < 4 {
            return None;
        }
        let window = self.compute_index_window(label, descriptor, stride, typed, raw_records);
        self.block_index_windows.insert(key, window);
        Some(window)
    }

    fn mesh_index_window(
        &mut self,
        descriptor: [u32; 4],
        stride: u32,
        typed: &TypedVSharp,
        raw_records: u32,
    ) -> Option<MeshIndexWindow> {
        let plan = self.guarded_formats.last()?;
        if plan.uses.len() < 4
            || self.last_block != Some(plan.next)
            || !plan.uses.contains(&(self.at as usize))
            || plan.value?.bytes != typed.bytes
        {
            return None;
        }
        let label = self.b.current_label();
        if let Some(window) = plan.window
            && window.label == label
            && window.descriptor == descriptor
        {
            return Some(window);
        }
        let window = self.compute_index_window(label, descriptor, stride, typed, raw_records);
        self.guarded_formats.last_mut()?.window = Some(window);
        Some(window)
    }

    fn indexed_constraints(&mut self, [_, _, records, w3]: [u32; 4], stride: u32, at: Option<u32>, typed: &TypedVSharp) -> [u32; 2] {
        let ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let one = self.b.const_u32(1);
        let two = self.b.const_u32(2);
        let mode = self.entry_field(w3, 28, 2);
        let check_stride = self.b.emit_res(OP_I_EQUAL, bool_ty, &[mode, zero]);
        let capacity = self.b.select(ty, check_stride, stride, records);
        let from_one = self.b.emit_res(OP_I_SUB, ty, &[mode, one]);
        let count_only = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[from_one, two]);
        let required = self.b.select(ty, count_only, one, typed.bytes);
        let enough = self.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[required, capacity]);
        let fits = if let Some(at) = at {
            let last = self.b.emit_res(OP_I_SUB, ty, &[capacity, typed.bytes]);
            let inside = self.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[at, last]);
            let accepted = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[count_only, inside]);
            self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[enough, accepted])
        } else {
            enough
        };
        let valid = self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[typed.none]);
        let enabled = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[fits, valid]);
        let unindexed = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[mode, two]);
        [unindexed, enabled]
    }

    fn indexed_record_in_range(&mut self, v: [u32; 4], stride: u32, index: u32, at: Option<u32>, typed: &TypedVSharp) -> u32 {
        let [unindexed, enabled] = self.indexed_constraints(v, stride, at, typed);
        let records = v[2];
        let bool_ty = self.b.ty_bool();
        if !self.opts.compact_buffer_ops() {
            let ty = self.b.ty_u32();
            let zero = self.b.const_u32(0);
            let record = self.b.select(ty, unindexed, zero, index);
            let limit = self.b.select(ty, enabled, records, zero);
            return self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[record, limit]);
        }
        let in_records = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[index, records]);
        let index_ok = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[unindexed, in_records]);
        self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[index_ok, enabled])
    }

    fn console_in_range(
        &mut self,
        [stride, num_records, w3]: [u32; 3],
        [index, local, whole]: [u32; 3],
        zero_offset: bool,
        last_byte: u32,
        mode: Option<u32>,
    ) -> u32 {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let one = self.b.const_u32(1);
        let fits = |ctx: &mut Self, at: u32, tail: u32, limit: u32| {
            if zero_offset {
                return ctx.b.emit_res(OP_U_LESS_THAN, bool_ty, &[tail, limit]);
            }
            let high = ctx.b.glsl(u32_ty, GLSL_U_MAX, &[tail, limit]);
            let room = ctx.b.emit_res(OP_I_SUB, u32_ty, &[high, tail]);
            ctx.b.emit_res(OP_U_LESS_THAN, bool_ty, &[at, room])
        };
        if mode == Some(3) {
            return fits(self, whole, last_byte, num_records);
        }
        if mode == Some(2) {
            return self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[num_records, zero]);
        }
        let idx = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[index, num_records]);
        if mode == Some(1) {
            return idx;
        }
        if mode == Some(0) {
            let offset_ok = fits(self, local, last_byte, stride);
            return self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[idx, offset_ok]);
        }
        let mode = self.entry_field(w3, 28, 2);
        let c2 = self.b.const_u32(2);
        let no_index = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[mode, c2]);
        let idx_ok = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[no_index, idx]);
        let structured = self.b.emit_res(OP_I_EQUAL, bool_ty, &[mode, zero]);
        let limit = self.b.select(u32_ty, structured, stride, num_records);
        let from_one = self.b.emit_res(OP_I_SUB, u32_ty, &[mode, one]);
        let records_only = self.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[from_one, one]);
        let tail = self.b.select(u32_ty, records_only, zero, last_byte);
        let at = if zero_offset {
            zero
        } else {
            let offset = if local == whole { local } else { self.b.select(u32_ty, structured, local, whole) };
            self.b.select(u32_ty, records_only, zero, offset)
        };
        let offset_ok = fits(self, at, tail, limit);
        self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[idx_ok, offset_ok])
    }

    pub(super) fn native_raw_vsharp(&mut self, [w0, w1, num_records, w3]: [u32; 4], card_tid: bool, known: KnownModes, writes: bool) -> u32 {
        let u32_ty = self.b.ty_u32();
        let host_w1 = if known.swizzle_zero {
            w1
        } else {
            let keep1 = self.b.const_u32(self.buffer_high_word(writes));
            self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w1, keep1])
        };
        // RESOURCE_LEVEL (bit 24) on GFX10.3, as the driver sets it in every buffer V# of its own.
        let level = if self.opts.target.gfx.gfx10() { 1 << 24 } else { 0 };
        let raw_bits = IN_PLACE | 22 << 12 | level;
        let host_w3 = match (known.oob_select, card_tid, known.add_tid) {
            (Some(oob), false, _) => self.b.const_u32((oob << 28) | raw_bits),
            (Some(oob), true, Some(tid)) => self.b.const_u32((oob << 28) | (u32::from(tid) << 23) | raw_bits),
            (Some(oob), true, None) => {
                let m = self.b.const_u32(0x0080_0000);
                let tid = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w3, m]);
                let c = self.b.const_u32((oob << 28) | raw_bits);
                self.b.emit_res(OP_BITWISE_OR, u32_ty, &[tid, c])
            }
            (None, true, Some(tid)) => {
                let m = self.b.const_u32(0x3000_0000);
                let oob = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w3, m]);
                let c = self.b.const_u32((u32::from(tid) << 23) | raw_bits);
                self.b.emit_res(OP_BITWISE_OR, u32_ty, &[oob, c])
            }
            _ => {
                let oob = self.b.const_u32(if card_tid { 0x3080_0000 } else { 0x3000_0000 });
                let host_w3 = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w3, oob]);
                let raw = self.b.const_u32(raw_bits);
                self.b.emit_res(OP_BITWISE_OR, u32_ty, &[host_w3, raw])
            }
        };
        let uvec4_ty = self.b.ty_uvec4();
        self.b.composite_construct(uvec4_ty, &[w0, host_w1, num_records, host_w3])
    }

    pub(super) fn guarded_format(
        &self,
        head: usize,
        body: &super::cfg::Region,
    ) -> Option<GuardedFormat> {
        use super::cfg::{Region, Terminator};
        use crate::gfx10::Fields;
        if self.opts.stage != ShaderStage::Mesh
            || !self.opts.compact_buffer_ops()
            || !self.wave64
            || !self.opts.target.native_lanes()
            || !self.native_buffers()
            || self.harness.is_some()
            || self.opts.probe.is_some()
            || self.w64.active()
            || self.rq.is_active()
            || self.opts.target.nvidia_shapes
            || self.quads
            || self.cfg.uses_dynamic_vgprs
            || !self.loops.is_empty()
            || self.cfg.max_sgpr > 88
            || self.cfg.max_vgpr > 48
            || self.opts.card_check.is_some()
            || self.opts.card_range.is_some()
        {
            return None;
        }
        let first = match body {
            Region::Seq(items) => items.first()?,
            r => r,
        };
        let (Region::Block(next) | Region::If { header: next, .. }) = first else {
            return None;
        };
        let next = *next;
        if !matches!(self.cfg.blocks[head].term, Terminator::Branch {
            cond_op: Cond::Op("s_cbranch_execz"), taken, not_taken
        } if not_taken == next && taken > next && next > head)
        {
            return None;
        }
        let dynamic_word = |i: &Instruction| {
            if !matches!(
                i.name()?,
                "buffer_load_format_xy" | "buffer_load_format_xyz" | "buffer_load_format_xyzw"
            ) || self.mirror_buffers.fetches.contains(&i.offset) || self
                .buffer_modes
                .get(&i.offset)
                .is_some_and(|m| m.format.is_some())
            {
                return None;
            }
            match i.fields(true) {
                Fields::Buffer {
                    rsrc:
                        Operand::Scalar {
                            code: r @ 0..=102,
                            dwords: 4,
                        },
                    format: None,
                    lds: false,
                    tfe: false,
                    idxen: true,
                    offen: false,
                    offset: 0,
                    cache,
                    ..
                } if cache == Default::default() => Some(r + 3),
                _ => None,
            }
        };
        let insts = &self.cfg.blocks[head].insts;
        let at = insts
            .iter()
            .rposition(|i| i.name() == Some("buffer_load_format_xyzw"))?;
        let word = dynamic_word(&insts[at])?;
        let source = insts[..at].iter().rposition(|i| {
            i.name() == Some("s_load_dwordx4")
                && self.plain_scalar_load(i.offset)
                && matches!(i.fields(true), Fields::Smem {
                    data: Some(Operand::Scalar { code, dwords: 4 }), cache, ..
                } if code == word - 3 && cache == Default::default())
        })?;
        let tail = &self.cfg.blocks[next].insts;
        if insts[source + 1..]
            .iter()
            .chain(tail)
            .any(|i| i.name().is_some_and(|n| n.starts_with("s_movrel")))
        {
            return None;
        }
        let uses: Vec<_> = tail
            .iter()
            .filter(|i| dynamic_word(i) == Some(word))
            .map(|i| i.offset)
            .collect();
        (!uses.is_empty()).then_some(GuardedFormat {
            head,
            next,
            site: insts[at].offset,
            source: insts[source].offset,
            word,
            uses,
            value: None,
            window: None,
        })
    }

    pub(super) fn prepare_guarded_format(&mut self, offset: usize) {
        if let Some(plan) = self.guarded_formats.last()
            && plan.source == offset
            && self.last_block == Some(plan.head)
            && let Some(&word) = self.cache.get(&super::lower::RegKey::S(plan.word))
        {
            let value = self.native_typed_vsharp(word, None, false, 4);
            self.guarded_formats.last_mut().unwrap().value = Some(value);
        }
    }

    fn reuse_guarded_format(&mut self, rsrc: u8, word: u32, count: usize) -> Option<TypedVSharp> {
        if let Some((sites, resource, typed)) = self.loop_format
            && count == 3
            && rsrc == resource
            && sites.contains(&(self.at as usize))
        {
            return Some(typed);
        }
        if self.guarded_formats.is_empty() || !self.loops.is_empty() {
            return None;
        }
        let block = self.last_block?;
        let at = self.at as usize;
        let mut typed = self
            .guarded_formats
            .iter()
            .rev()
            .find(|p| {
                p.word == rsrc.saturating_add(3)
                    && ((block == p.head && at == p.site)
                        || (block == p.next && p.uses.contains(&at)))
            })?
            .value?;
        if count < 4 {
            let ty = self.b.ty_u32();
            let mask = 0xfff & !((1 << (3 * count)) - 1);
            let restore = self.b.const_u32(mask);
            let keep = self.b.emit_res(OP_BITWISE_AND, ty, &[word, restore]);
            let clear = self.b.const_u32(!mask);
            let kept = self.b.emit_res(OP_BITWISE_AND, ty, &[typed.raw_w3, clear]);
            typed.raw_w3 = self.b.emit_res(OP_BITWISE_OR, ty, &[kept, keep]);
        }
        Some(typed)
    }

    fn inline_format_entry(&mut self, fmt: u32, entry_of: impl Fn(u32) -> u32) -> u32 {
        const HOST_SHIFT: u32 = 7;
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let fallback = self.b.const_u32(entry_of(0));
        let mut bias = fallback;
        let mut start = 1;
        while start < 128 {
            let entry = entry_of(start);
            if entry == entry_of(0) {
                start += 1;
                continue;
            }
            let delta = entry.wrapping_sub(start << HOST_SHIFT);
            let mut end = start + 1;
            while end < 128 && entry_of(end).wrapping_sub(end << HOST_SHIFT) == delta {
                end += 1;
            }
            let first = self.b.const_u32(start);
            let matches = if end == start + 1 {
                self.b.emit_res(OP_I_EQUAL, bool_ty, &[fmt, first])
            } else {
                let index = self.b.emit_res(OP_I_SUB, u32_ty, &[fmt, first]);
                let length = self.b.const_u32(end - start);
                self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[index, length])
            };
            let value = self.b.const_u32(delta);
            bias = self.b.select(u32_ty, matches, value, bias);
            start = end;
        }
        let valid = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[bias, fallback]);
        let shift = self.b.const_u32(HOST_SHIFT);
        let scaled = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[fmt, shift]);
        let value = self.b.emit_res(OP_I_ADD, u32_ty, &[bias, scaled]);
        self.b.select(u32_ty, valid, value, fallback)
    }

    /// A FORMAT the host lacks (0, 78-127, GFX10-only 10_11_11/11_11_10 and 10_10_10_2 SCALED) goes as a 32_UINT access with no records: nothing stored, every channel loads 0.
    /// Word 3 never keeps ADD_TID_ENABLE: the unstrided `V#` takes the index's bytes in the offset.
    pub(super) fn native_typed_vsharp(
        &mut self,
        w3: u32,
        static_fmt: Option<u8>,
        is_store: bool,
        load_channels: usize,
    ) -> TypedVSharp {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let c1 = self.b.const_u32(1);
        let c4 = self.b.const_u32(4);
        let is_gfx10 = self.opts.target.gfx.gfx10();
        let selector_table = matches!(self.opts.target.gfx, HostGfx::Gfx10_3 | HostGfx::Gfx12)
            && self.opts.stage == ShaderStage::Compute;
        let host_of = |f: u32| {
            if is_gfx10 {
                if gfx10_format_entry(f) != 0 { f } else { 0 }
            } else {
                gfx11_buffer_format(f)
            }
        };
        let entry_of = |f: u32| {
            let (host, bytes, channels) = match host_of(f) {
                0 => (20, 4, 0),
                host => (host, format_bytes(f), format_channels(f)),
            };
            if selector_table {
                let pass = (1u32 << (4 + channels)) - 1;
                let fill = u32::from(channels < 4) << 23;
                pass << 24 | fill | host << 7 | channels << 4 | (bytes - 1)
            } else {
                let (single, kind, nfmt) = Self::unaligned_split_info(f);
                nfmt << 25 | kind << 23 | single << 19 | host << 12 | channels << 4 | (bytes - 1)
            }
        };
        let static_align_mask = static_fmt.map(|f| {
            let f = u32::from(f);
            if host_of(f) == 0 { 0 } else { format_bytes(f).min(4).saturating_sub(1) }
        });
        let entry = match static_fmt {
            Some(f) => self.b.const_u32(entry_of(u32::from(f))),
            None if selector_table
                && self.inline_gather_format
                && !is_store
                && load_channels == 1
                && self.last_block == Some(0)
                && self.cfg.blocks.iter().skip(1).any(|block| {
                    block.insts.windows(2).any(|pair| {
                        pair.iter().all(|i| i.name() == Some("buffer_load_format_xyz"))
                    })
                }) =>
            {
                let fmt = self.buffer_format(w3, None);
                self.inline_format_entry(fmt, entry_of)
            }
            None => {
                // One constant table over the 7-bit FORMAT field: a scalar load where a compare chain took about 60 scalar instructions.
                let var = match self.typed_fmt_var {
                    Some(var) => var,
                    None => {
                        let entries: Vec<u32> = (0..128).map(|f| self.b.const_u32(entry_of(f))).collect();
                        let var = self.const_table(u32_ty, &entries);
                        *self.typed_fmt_var.insert(var)
                    }
                };
                let fmt = self.buffer_format(w3, None);
                self.table_entry(var, fmt)
            }
        };
        let (bytes, last_byte, align_mask, channels) = {
            let last = self.entry_field(entry, 0, 4);
            let bytes = self.b.emit_res(OP_I_ADD, u32_ty, &[last, c1]);
            let mask = self.b.const_u32(3);
            let align = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[last, mask]);
            (bytes, last, align, self.entry_field(entry, 4, 3))
        };
        let none = self.b.emit_res(OP_I_EQUAL, bool_ty, &[channels, zero]);
        let static_four_ch = !is_store
            && static_fmt.is_some_and(|f| host_of(u32::from(f)) != 0 && format_channels(u32::from(f)) == 4);
        let rewrite_ch = if is_store || static_four_ch { 0u32 } else { load_channels.min(4) as u32 };
        let keep3_lo = if is_store {
            0x0000
        } else if static_four_ch {
            0x0FFF
        } else {
            0x0FFF & !((1u32 << (3 * rewrite_ch)) - 1)
        };
        let keep3 = self.b.const_u32(0xC060_0000 | keep3_lo);
        let host_w3 = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w3, keep3]);
        let set3 = self.b.const_u32(self.raw_oob_level());
        let host_w3 = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[host_w3, set3]);
        let mut raw_w3 = if self.opts.compact_buffer_ops() {
            // keep3 and the OOB setting both leave the host FORMAT bits clear (7 on GFX10.3, 6 on GFX12).
            let shifted = if selector_table {
                let five = self.b.const_u32(5);
                self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[entry, five])
            } else {
                entry
            };
            let fmt_mask = self.b.const_u32(if is_gfx10 { 0x0007_F000 } else { 0x0003_F000 });
            let host_fmt = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[shifted, fmt_mask]);
            self.b.emit_res(OP_BITWISE_OR, u32_ty, &[host_w3, host_fmt])
        } else {
            let c12 = self.b.const_u32(12);
            let fmt_bits = self.host_format_bits();
            let host_fmt = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[entry, c12]);
            self.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[host_w3, host_fmt, c12, fmt_bits])
        };
        let mut filled_mask = None;
        if is_store {
            let in_place = self.b.const_u32(IN_PLACE);
            raw_w3 = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[raw_w3, in_place]);
        } else if !static_four_ch {
            let (sels, filled) = if rewrite_ch == 1 && selector_table {
                let sel = self.entry_field(w3, 0, 3);
                let flags = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[entry, sel]);
                let pass = self.entry_field(flags, 24, 1);
                let pass = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[pass, zero]);
                let filled = self.entry_field(flags, 16, 1);
                (self.b.select(u32_ty, pass, sel, filled), filled)
            } else if rewrite_ch == 1 {
                let c7 = self.b.const_u32(7);
                let sel = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w3, c7]);
                let ch_end = self.b.emit_res(OP_I_ADD, u32_ty, &[channels, c4]);
                let missing = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[sel, ch_end]);
                let is_w = self.b.emit_res(OP_I_EQUAL, bool_ty, &[sel, c7]);
                let fill = self.b.select(u32_ty, is_w, c1, zero);
                let sels = self.b.select(u32_ty, missing, fill, sel);
                let filled = self.b.select(u32_ty, missing, fill, zero);
                (sels, filled)
            } else {
                self.packed_selectors(w3, channels, rewrite_ch)
            };
            let sels = self.b.select(u32_ty, none, zero, sels);
            raw_w3 = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[raw_w3, sels]);
            filled_mask = Some(filled);
        }
        let split = if selector_table { SplitFormat::Descriptor(w3) } else { SplitFormat::Packed(entry) };
        TypedVSharp { split, raw_w3, channels, last_byte, bytes, align_mask, static_align_mask, none, filled_mask }
    }

    fn packed_selectors(&mut self, word: u32, channels: u32, count: u32) -> (u32, u32) {
        let ty = self.b.ty_u32();
        let mask = (1 << (3 * count)) - 1;
        let lanes = mask / 7;
        let selectors = self.b.const_u32(mask);
        let low_bits = self.b.const_u32(3 * lanes);
        let high_bits = self.b.const_u32(4 * lanes);
        let repeat = self.b.const_u32(lanes);
        let one = self.b.const_u32(1);
        let two = self.b.const_u32(2);
        let four = self.b.const_u32(4);
        let seven = self.b.const_u32(7);
        let low = self.b.emit_res(OP_BITWISE_AND, ty, &[word, low_bits]);
        let high = self.b.emit_res(OP_BITWISE_AND, ty, &[word, high_bits]);
        let bias = self.b.emit_res(OP_I_SUB, ty, &[four, channels]);
        let bias = self.b.emit_res(OP_I_MUL, ty, &[bias, repeat]);
        let carries = self.b.emit_res(OP_I_ADD, ty, &[low, bias]);
        let missing = self.b.emit_res(OP_BITWISE_AND, ty, &[carries, high]);
        let missing = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, ty, &[missing, two]);
        let clear = self.b.emit_res(OP_I_MUL, ty, &[missing, seven]);
        let keep = self.b.emit_res(OP_BITWISE_XOR, ty, &[selectors, clear]);
        let kept = self.b.emit_res(OP_BITWISE_AND, ty, &[word, keep]);
        let shifted = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, ty, &[word, one]);
        let both = self.b.emit_res(OP_BITWISE_AND, ty, &[shifted, word]);
        let filled = self.b.emit_res(OP_BITWISE_AND, ty, &[both, missing]);
        let sels = self.b.emit_res(OP_BITWISE_OR, ty, &[kept, filled]);
        (sels, filled)
    }

    /// The width of a buffer `V#`'s FORMAT field on the host: 7 bits on GFX10.3, 6 after.
    fn host_format_bits(&mut self) -> u32 {
        self.b.const_u32(if self.opts.target.gfx.gfx10() { 7 } else { 6 })
    }

    fn raw_oob_level(&self) -> u32 {
        if self.opts.target.gfx.gfx10() { 0x3100_0000 } else { 0x3000_0000 }
    }

    fn unaligned_split_info(f: u32) -> (u32, u32, u32) {
        if gfx11_buffer_format(f) == 0 {
            return (5, 0, 0);
        }
        let nfmt = gfx10_format_entry(f) >> 24 & 7;
        let (single, kind) = match f {
            14..=19 => (gfx11_buffer_format(f - 13), 1),
            56..=61 => (gfx11_buffer_format(f - 55), 1),
            23..=29 => (gfx11_buffer_format(f - 16), 2),
            65..=71 => (gfx11_buffer_format(f - 58), 2),
            20..=22 | 62..=64 | 72..=77 => (5, 3),
            _ => (5, 0),
        };
        (single, kind, nfmt)
    }

    fn lookup_unaligned_split(&mut self, split: SplitFormat, static_fmt: Option<u8>) -> (u32, u32, u32) {
        let w3 = match split {
            SplitFormat::Packed(entry) => {
                return (self.entry_field(entry, 19, 4), self.entry_field(entry, 23, 2), self.entry_field(entry, 25, 3));
            }
            SplitFormat::Descriptor(w3) => w3,
        };
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        if let Some(f) = static_fmt {
            let (single, kind, nfmt) = Self::unaligned_split_info(u32::from(f));
            return (self.b.const_u32(single), self.b.const_u32(kind), self.b.const_u32(nfmt));
        }
        let fmt = self.buffer_format(w3, None);
        let in_range = |ctx: &mut Self, lo: u32, hi: u32| {
            let lo_c = ctx.b.const_u32(lo);
            let span = ctx.b.const_u32(hi - lo);
            let d = ctx.b.emit_res(OP_I_SUB, u32_ty, &[fmt, lo_c]);
            (d, ctx.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[d, span]))
        };
        let (c0, c1, c2, c3, c4, c5, c7) = (
            self.b.const_u32(0),
            self.b.const_u32(1),
            self.b.const_u32(2),
            self.b.const_u32(3),
            self.b.const_u32(4),
            self.b.const_u32(5),
            self.b.const_u32(7),
        );
        let mut single = c5;
        let mut kind = c0;
        let mut nfmt = c0;
        for (lo, hi) in [(14, 19), (56, 61)] {
            let (d, hit) = in_range(self, lo, hi);
            let s = self.b.emit_res(OP_I_ADD, u32_ty, &[d, c1]);
            single = self.b.select(u32_ty, hit, s, single);
            kind = self.b.select(u32_ty, hit, c1, kind);
        }
        for (lo, hi) in [(23, 29), (65, 71)] {
            let (d, hit) = in_range(self, lo, hi);
            let s = self.b.emit_res(OP_I_ADD, u32_ty, &[d, c7]);
            single = self.b.select(u32_ty, hit, s, single);
            kind = self.b.select(u32_ty, hit, c2, kind);
        }
        for (lo, hi) in [(20, 22), (62, 64), (72, 74), (75, 77)] {
            let (d, hit) = in_range(self, lo, hi);
            let nf = self.b.emit_res(OP_I_ADD, u32_ty, &[d, c4]);
            single = self.b.select(u32_ty, hit, c5, single);
            kind = self.b.select(u32_ty, hit, c3, kind);
            nfmt = self.b.select(u32_ty, hit, nf, nfmt);
        }
        (single, kind, nfmt)
    }

    fn open_unaligned_split(
        &mut self,
        typed: &TypedVSharp,
        static_fmt: Option<u8>,
        uctx: &NativeUnaligned,
    ) -> UnalignedSplit {
        let static_unaligned_kind = static_fmt.map(|f| Self::unaligned_split_info(u32::from(f)).1);
        let (u32_ty, bool_ty) = (self.b.ty_u32(), self.b.ty_bool());
        let [zero, c1, c2, c3, c4, c12] = [0, 1, 2, 3, 4, 12].map(|k| self.b.const_u32(k));
        let (single_host_fmt, unaligned_kind, nfmt) = self.lookup_unaligned_split(typed.split, static_fmt);

        let is_raw32 = match static_unaligned_kind {
            Some(3) => self.b.const_bool(true),
            Some(_) => self.b.const_bool(false),
            None => self.b.emit_res(OP_I_EQUAL, bool_ty, &[unaligned_kind, c3]),
        };
        let can_split = match static_unaligned_kind {
            Some(1) => self.b.const_bool(true),
            Some(2) => {
                let odd = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[uctx.disp32, c1]);
                self.b.emit_res(OP_I_EQUAL, bool_ty, &[odd, zero])
            }
            Some(_) => self.b.const_bool(false),
            None => {
                let is1 = self.b.emit_res(OP_I_EQUAL, bool_ty, &[unaligned_kind, c1]);
                let is2 = self.b.emit_res(OP_I_EQUAL, bool_ty, &[unaligned_kind, c2]);
                let odd = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[uctx.disp32, c1]);
                let even = self.b.emit_res(OP_I_EQUAL, bool_ty, &[odd, zero]);
                let s2 = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[is2, even]);
                self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[is1, s2])
            }
        };
        let handled = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[can_split, is_raw32]);
        let lane_ok = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[uctx.unaligned, handled]);
        let any_ok = self.any_lane(lane_ok);
        let ok_end = self.open_if(any_ok);

        let chan_step = self.b.select(u32_ty, is_raw32, c4, unaligned_kind);
        let fmt_bits = self.host_format_bits();
        let single_w3 = self.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[typed.raw_w3, single_host_fmt, c12, fmt_bits]);
        UnalignedSplit { nfmt, is_raw32, lane_ok, chan_step, single_w3, end: ok_end }
    }

    #[allow(clippy::too_many_arguments)]
    fn native_unaligned_typed_store(
        &mut self,
        flags: u32,
        count: usize,
        d16: bool,
        static_fmt: Option<u8>,
        typed: &TypedVSharp,
        uctx: NativeUnaligned,
        raw_four: [u32; 4],
    ) {
        let static_unaligned_kind = static_fmt.map(|f| Self::unaligned_split_info(u32::from(f)).1);
        if static_unaligned_kind == Some(0) {
            return;
        }
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let uvec4_ty = self.b.ty_uvec4();
        let [zero, ..] = [0, 1, 2, 3, 4, 12].map(|k| self.b.const_u32(k));
        let oob_voff = self.b.const_u32(0x8000_0000);

        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_VOTE);
        let any_unaligned = self.any_lane(uctx.unaligned);
        let done_lbl = self.open_if(any_unaligned);

        let UnalignedSplit { nfmt, is_raw32, lane_ok, chan_step, single_w3, end: ok_end } =
            self.open_unaligned_split(typed, static_fmt, &uctx);
        let single_desc = self.unaligned_desc(&uctx, single_w3);
        let raw_desc = self.unaligned_raw_desc(&uctx);
        let raw_flags = self.raw_flags();
        let four_vec = (count > 1).then(|| self.b.composite_construct(uvec4_ty, &raw_four));

        self.counted_loop(typed.channels, |ctx, k| {
            let step = ctx.b.emit_res(OP_I_MUL, u32_ty, &[k, chan_step]);
            let ch_off = ctx.b.emit_res(OP_I_ADD, u32_ty, &[uctx.disp32, step]);
            let ch_voff = ctx.b.select(u32_ty, lane_ok, ch_off, oob_voff);
            let val_k = match four_vec {
                Some(vec) => ctx.b.emit_res(OP_VECTOR_EXTRACT_DYNAMIC, u32_ty, &[vec, k]),
                None => {
                    let is0 = ctx.b.emit_res(OP_I_EQUAL, bool_ty, &[k, zero]);
                    ctx.b.select(u32_ty, is0, raw_four[0], zero)
                }
            };
            let raw = |ctx: &mut Self| {
                let word = if d16 { ctx.d16_widen_raw32(val_k, nfmt) } else { val_k };
                ctx.native_store(raw_flags, raw_desc, [ch_voff, zero, zero], 0, &[word]);
            };
            let split = |ctx: &mut Self| {
                let vals = [val_k, zero, zero, zero];
                ctx.native_store(flags, single_desc, [ch_voff, zero, zero], 0, &vals[..if d16 { 2 } else { 4 }]);
            };
            match static_unaligned_kind {
                Some(3) => raw(ctx),
                Some(1 | 2) => split(ctx),
                _ => ctx.either(is_raw32, raw, split),
            }
        });
        self.close_if(ok_end);
        self.close_if(done_lbl);
    }

    fn native_unaligned_typed_load(
        &mut self,
        count: usize,
        d16: bool,
        static_fmt: Option<u8>,
        typed: &TypedVSharp,
        uctx: NativeUnaligned,
        loaded: &mut [u32],
    ) {
        let static_unaligned_kind = static_fmt.map(|f| Self::unaligned_split_info(u32::from(f)).1);
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let [zero, c1, _, c3, c4, c6, c12, c16] = [0, 1, 2, 3, 4, 6, 12, 16].map(|k| self.b.const_u32(k));
        let oob_voff = self.b.const_u32(0x8000_0000);

        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_VOTE);
        let any_unaligned = self.any_lane(uctx.unaligned);
        let loaded_vars: Vec<u32> = loaded
            .iter()
            .map(|&v| {
                let var = self.b.local_var(u32_ty);
                self.b.store(var, v);
                var
            })
            .collect();

        let done_lbl = self.open_if(any_unaligned);

        let raw_flags = self.raw_flags();
        let u8_flags = raw_flags | RAW_DESC_FLAG_FORMAT;
        let single_load_flags = u8_flags | if d16 { RAW_DESC_FLAG_D16 } else { 0 };

        let write_comp = |ctx: &mut Self, c: u32, val: u32, lane_ok: u32| {
            for (r, &var) in loaded_vars.iter().enumerate() {
                let rc = ctx.b.const_u32(r as u32);
                let old = ctx.b.load(u32_ty, var);
                if d16 {
                    let reg_idx = ctx.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[c, c1]);
                    let hit = ctx.b.emit_res(OP_I_EQUAL, bool_ty, &[reg_idx, rc]);
                    let take = ctx.b.emit_res(OP_LOGICAL_AND, bool_ty, &[lane_ok, hit]);
                    let half_bit = ctx.b.emit_res(OP_BITWISE_AND, u32_ty, &[c, c1]);
                    let at = ctx.b.emit_res(OP_I_MUL, u32_ty, &[half_bit, c16]);
                    let ins = ctx.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[old, val, at, c16]);
                    let next = ctx.b.select(u32_ty, take, ins, old);
                    ctx.b.store(var, next);
                } else {
                    let hit = ctx.b.emit_res(OP_I_EQUAL, bool_ty, &[c, rc]);
                    let take = ctx.b.emit_res(OP_LOGICAL_AND, bool_ty, &[lane_ok, hit]);
                    let next = ctx.b.select(u32_ty, take, val, old);
                    ctx.b.store(var, next);
                }
            }
        };

        if static_unaligned_kind != Some(0) {
            let UnalignedSplit { nfmt, is_raw32, lane_ok, chan_step, single_w3: single_w3_base, end: ok_end } =
                self.open_unaligned_split(typed, static_fmt, &uctx);
            let raw_desc = self.unaligned_raw_desc(&uctx);
            let is_float = self.b.emit_res(OP_I_EQUAL, bool_ty, &[nfmt, c6]);
            let one_f = self.b.const_u32(1.0_f32.to_bits());
            let one_val = self.b.select(u32_ty, is_float, one_f, c1);

            let emit_comp = |ctx: &mut Self, c: u32| {
                let at3 = ctx.b.emit_res(OP_I_MUL, u32_ty, &[c, c3]);
                let sel = ctx.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[typed.raw_w3, at3, c3]);
                let in_ch = ctx.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[sel, c4]);
                let ch = ctx.b.emit_res(OP_BITWISE_AND, u32_ty, &[sel, c3]);
                let is_one = ctx.b.emit_res(OP_I_EQUAL, bool_ty, &[sel, c1]);
                let step = ctx.b.emit_res(OP_I_MUL, u32_ty, &[ch, chan_step]);
                let read_ch = ctx.b.emit_res(OP_LOGICAL_AND, bool_ty, &[lane_ok, in_ch]);
                let base = ctx.b.select(u32_ty, read_ch, uctx.disp32, oob_voff);
                let ch_voff = ctx.b.emit_res(OP_I_ADD, u32_ty, &[base, step]);

                let raw = |ctx: &mut Self| {
                    let word = ctx.native_load(raw_flags, raw_desc, [ch_voff, zero, zero], 0, 1)[0];
                    let fallback = ctx.b.select(u32_ty, is_one, one_val, zero);
                    let v = ctx.b.select(u32_ty, in_ch, word, fallback);
                    if d16 { ctx.d16_narrow_raw32(v, nfmt) } else { v }
                };
                let split = |ctx: &mut Self| {
                    let sel_const = ctx.b.select(u32_ty, is_one, c1, zero);
                    let sel0 = ctx.b.select(u32_ty, in_ch, c4, sel_const);
                    let ch_w3 = ctx.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[single_w3_base, sel0, zero, c12]);
                    let ch_desc = ctx.unaligned_desc(&uctx, ch_w3);
                    ctx.native_load(single_load_flags, ch_desc, [ch_voff, zero, zero], 0, 1)[0]
                };
                let val = match static_unaligned_kind {
                    Some(3) => raw(ctx),
                    Some(1 | 2) => split(ctx),
                    _ => {
                        let val_var = ctx.b.temp_var(u32_ty, zero);
                        ctx.either(
                            is_raw32,
                            |ctx| {
                                let v = raw(ctx);
                                ctx.b.store(val_var, v);
                            },
                            |ctx| {
                                let v = split(ctx);
                                ctx.b.store(val_var, v);
                            },
                        );
                        ctx.b.load(u32_ty, val_var)
                    }
                };
                write_comp(ctx, c, val, lane_ok);
            };

            if count == 1 {
                emit_comp(self, zero);
            } else {
                let count_c = self.b.const_u32(count as u32);
                self.counted_loop(count_c, emit_comp);
            }
            self.close_if(ok_end);
        }

        if let Some(f) = static_fmt
            && matches!(static_unaligned_kind, Some(0) | Some(2))
        {
            let lane_static = if static_unaligned_kind == Some(2) {
                let odd = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[uctx.disp32, c1]);
                let is_odd = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[odd, zero]);
                self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[uctx.unaligned, is_odd])
            } else {
                uctx.unaligned
            };
            let any_static = self.any_lane(lane_static);
            let st_end = self.open_if(any_static);

            let u8_fmt = self.b.const_u32(5); // 8_UINT
            let fmt_bits = self.host_format_bits();
            let u8_w3 = self.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[typed.raw_w3, u8_fmt, c12, fmt_bits]);
            let u8_w3 = self.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[u8_w3, c4, zero, c12]);
            let u8_desc = self.unaligned_desc(&uctx, u8_w3);
            let elem_bytes = format_bytes(u32::from(f));
            let nfmt_val = gfx10_format_entry(u32::from(f)) >> 24 & 7;
            let mut words = [zero; 4];
            let voff = self.b.select(u32_ty, lane_static, uctx.disp32, oob_voff);
            for b in 0..elem_bytes {
                let byte_v = self.native_load(u8_flags, u8_desc, [voff, zero, zero], b, 1)[0];
                let shift = self.b.const_u32((b & 3) * 8);
                let shifted = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[byte_v, shift]);
                words[(b / 4) as usize] = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[words[(b / 4) as usize], shifted]);
            }
            let decoded = self.decode_formatted_static(words, typed.raw_w3, f, count);
            let nfmt_c = self.b.const_u32(nfmt_val);
            for (c_idx, &ch_val) in decoded.iter().enumerate().take(count) {
                let val = if d16 { self.d16_load_half(ch_val, nfmt_c) } else { ch_val };
                let cc = self.b.const_u32(c_idx as u32);
                write_comp(self, cc, val, lane_static);
            }
            self.close_if(st_end);
        }

        self.close_if(done_lbl);
        for (slot, &var) in loaded.iter_mut().zip(&loaded_vars) {
            *slot = self.b.load(u32_ty, var);
        }
    }

    fn d16_narrow_raw32(&mut self, value: u32, nfmt: u32) -> u32 {
        let (u32_ty, f32_ty, bool_ty) = (self.b.ty_u32(), self.b.ty_f32(), self.b.ty_bool());
        let zero = self.b.const_u32(0);
        let c1 = self.b.const_u32(1);
        let c5 = self.b.const_u32(5);
        let c6 = self.b.const_u32(6);
        let c13 = self.b.const_u32(13);
        let c16 = self.b.const_u32(16);
        let c23 = self.b.const_u32(23);
        let max_u = self.b.const_u32(0xffff);
        let uint = self.b.glsl(u32_ty, GLSL_U_MIN, &[value, max_u]);
        let min_s = self.b.const_u32(0xffff_8000);
        let max_s = self.b.const_u32(0x7fff);
        let clamped_s = self.b.glsl(u32_ty, GLSL_S_CLAMP, &[value, min_s, max_s]);
        let sint = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[clamped_s, max_u]);
        let f = self.b.bitcast(f32_ty, value);
        let rtz = self.half_bits_toward_zero(f);
        let nan = self.b.emit_res(OP_IS_NAN, bool_ty, &[f]);
        let sign_bit = self.b.const_u32(0x8000);
        let high = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[value, c16]);
        let sign = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[high, sign_bit]);
        let mant = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[value, zero, c23]);
        let payload = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[mant, c13]);
        let payload = self.b.glsl(u32_ty, GLSL_U_MAX, &[payload, c1]);
        let inf = self.b.const_u32(0x7c00);
        let nan_bits = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[sign, inf]);
        let nan_bits = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[nan_bits, payload]);
        let flt = self.b.select(u32_ty, nan, nan_bits, rtz);
        let is_sint = self.b.emit_res(OP_I_EQUAL, bool_ty, &[nfmt, c5]);
        let is_flt = self.b.emit_res(OP_I_EQUAL, bool_ty, &[nfmt, c6]);
        let res = self.b.select(u32_ty, is_sint, sint, uint);
        self.b.select(u32_ty, is_flt, flt, res)
    }

    fn d16_widen_raw32(&mut self, half: u32, nfmt: u32) -> u32 {
        let (u32_ty, f32_ty, bool_ty, vec2_ty) = (self.b.ty_u32(), self.b.ty_f32(), self.b.ty_bool(), self.b.ty_vec2_f32());
        let zero = self.b.const_u32(0);
        let c5 = self.b.const_u32(5);
        let c6 = self.b.const_u32(6);
        let c16 = self.b.const_u32(16);
        let sint = self.b.emit_res(OP_BITFIELD_S_EXTRACT, u32_ty, &[half, zero, c16]);
        let v2 = self.b.glsl(vec2_ty, GLSL_UNPACK_HALF_2X16, &[half]);
        let f = self.b.composite_extract(f32_ty, v2, 0);
        let widened = self.b.bitcast(u32_ty, f);
        let flt = self.keep_typed_half_nan(half, widened);
        let is_sint = self.b.emit_res(OP_I_EQUAL, bool_ty, &[nfmt, c5]);
        let is_flt = self.b.emit_res(OP_I_EQUAL, bool_ty, &[nfmt, c6]);
        let res = self.b.select(u32_ty, is_sint, sint, half);
        self.b.select(u32_ty, is_flt, flt, res)
    }

    pub(super) fn native_load(&mut self, flags: u32, desc: u32, [voff, soff, index]: [u32; 3], base: u32, n: usize) -> Vec<u32> {
        let u32_ty = self.b.ty_u32();
        self.uses_raw_desc = true;
        let title = flags & RAW_DESC_FLAG_SCALAR != 0 && self.harness.is_none();
        let flags = flags | if title { RAW_DESC_FLAG_TITLE } else { 0 };
        let ty = if n == 1 { u32_ty } else { self.b.ty_vec(u32_ty, n as u32) };
        let v = self.b.emit_res(OP_BUFFER_LOAD, ty, &[flags, base, desc, voff, soff, index]);
        if n == 1 {
            return vec![v];
        }
        (0..n).map(|c| self.b.composite_extract(u32_ty, v, c as u32)).collect()
    }

    fn native_store(&mut self, flags: u32, desc: u32, [voff, soff, index]: [u32; 3], base: u32, vals: &[u32]) {
        let u32_ty = self.b.ty_u32();
        let void_ty = self.b.ty_void();
        self.uses_raw_desc = true;
        let data = if vals.len() == 1 {
            vals[0]
        } else {
            let ty = self.b.ty_vec(u32_ty, vals.len() as u32);
            self.b.composite_construct(ty, vals)
        };
        self.b.emit_res(OP_BUFFER_STORE, void_ty, &[flags, base, desc, voff, soff, index, data]);
    }

    #[allow(clippy::too_many_arguments)]
    fn native_buffer_atomic(
        &mut self,
        op_kind: u32,
        glc: bool,
        data_reg: u8,
        v: [u32; 4],
        [vindex, voffset, soff]: [u32; 3],
        offset: u16,
        offen: bool,
        idxen: bool,
        known: KnownModes,
    ) {
        let u32_ty = self.b.ty_u32();
        let zero = self.b.const_u32(0);
        let desc = self.native_raw_vsharp(v, false, known, true);
        let voff = if offen { voffset } else { zero };
        let index = self.lane_index(v[3], vindex, idxen, known);
        // GFX10 buffer_atomic_cmpswap: vdata[0] is the value to store, vdata[1] the compare.
        let mut data = vec![self.read_vgpr(data_reg)];
        if op_kind == RAW_DESC_ATOMIC_CMPSWAP {
            data.push(self.read_vgpr(data_reg.saturating_add(1)));
        }
        let res_var = self.b.result_var(u32_ty, zero);
        self.uses_raw_desc = true;
        let flags = RAW_DESC_DIM_BUFFER | op_kind << 4;
        let base = u32::from(offset);
        let args: Vec<u32> = [flags, base, desc, voff, soff, index].into_iter().chain(data).collect();
        self.emit_guarded(|ctx| {
            let old = ctx.b.emit_res(OP_BUFFER_ATOMIC, u32_ty, &args);
            ctx.b.assign(res_var, old);
        });
        if glc {
            let old = self.b.reload(u32_ty, res_var);
            self.write_vgpr(data_reg, old);
        }
    }

    fn card_missed(&mut self, why: [Option<u32>; 4]) {
        let Some(counts) = self.opts.card_missed else {
            return;
        };
        let u32_ty = self.b.ty_u32();
        let scope = self.b.const_u32(SCOPE_DEVICE);
        let order = self.b.const_u32(MEM_SEM_NONE);
        let (zero, one) = (self.b.const_u32(0), self.b.const_u32(1));
        for (reason, held) in why.into_iter().enumerate() {
            let Some(held) = held else {
                continue;
            };
            let failed = self.b.select(u32_ty, held, zero, one);
            let at = self.b.const_u64(counts + 4 * reason as u64);
            let word = self.title_word(at);
            self.b.emit_res(OP_ATOMIC_I_ADD, u32_ty, &[word, scope, order, failed]);
        }
    }

    fn card_coords(&mut self, vindex: u32) -> (u32, u32, u32) {
        let i32_ty = self.b.ty_i32();
        let ivec4_ty = self.b.ty_ivec4();
        let zero_i = self.b.const_i32(0);
        let index = self.b.bitcast(i32_ty, vindex);
        let coords = self.b.composite_construct(ivec4_ty, &[index, zero_i, zero_i, zero_i]);
        // Device scope, as the translation's own loads and stores of title memory have: a program's
        // waves read what other waves of the same dispatch store (measured: FormulaOperation).
        let flags = RAW_DESC_DIM_BUFFER | RAW_DESC_RET_F32 << 14 | RAW_DESC_FLAG_COHERENT;
        (flags, coords, zero_i)
    }

    fn card_load(&mut self, desc: u32, vindex: u32) -> [u32; 4] {
        let u32_ty = self.b.ty_u32();
        let f32_ty = self.b.ty_f32();
        let vec4_ty = self.b.ty_vec4_f32();
        self.uses_raw_desc = true;
        let (flags, coords, zero_i) = self.card_coords(vindex);
        let texel = self.b.emit_res(OP_UAV_LOAD, vec4_ty, &[flags, desc, coords, zero_i]);
        std::array::from_fn(|c| {
            let f = self.b.composite_extract(f32_ty, texel, c as u32);
            self.b.bitcast(u32_ty, f)
        })
    }

    /// Channels the instruction does not store are 0, as the console fills them; the card takes a two-channel format's Y from the fourth value (RX 9070 XT).
    fn card_store(&mut self, desc: u32, vindex: u32, vals: &[u32; 4], comps: usize, format_channels: u32) {
        let f32_ty = self.b.ty_f32();
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let vec4_ty = self.b.ty_vec4_f32();
        let void_ty = self.b.ty_void();
        self.uses_raw_desc = true;
        let zero = self.b.const_u32(0);
        let mut given: [u32; 4] = std::array::from_fn(|c| if c < comps { vals[c] } else { zero });
        let c2 = self.b.const_u32(2);
        let two = self.b.emit_res(OP_I_EQUAL, bool_ty, &[format_channels, c2]);
        given[3] = self.b.select(u32_ty, two, given[1], given[3]);
        let channels: Vec<u32> = given.iter().map(|&v| self.b.bitcast(f32_ty, v)).collect();
        let data = self.b.composite_construct(vec4_ty, &channels);
        self.emit_guarded(|ctx| {
            let (flags, coords, zero_i) = ctx.card_coords(vindex);
            let _ = ctx.b.emit_res(OP_UAV_STORE, void_ty, &[flags, desc, coords, zero_i, data]);
        });
    }

    fn buffer_format(&mut self, w3: u32, static_fmt: Option<u8>) -> u32 {
        if let Some(f) = static_fmt {
            return self.b.const_u32(u32::from(f));
        }
        let u32_ty = self.b.ty_u32();
        let c12 = self.b.const_u32(12);
        let c7 = self.b.const_u32(7);
        let own = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[w3, c12, c7]);
        if self.opts.target.card_buffers() { self.console_format(w3, own) } else { own }
    }

    fn console_format(&mut self, w3: u32, own: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let mut console = own;
        for (first, by) in [(30, 6), (31, 12), (32, 12), (34, 14)] {
            let (first, by) = (self.b.const_u32(first), self.b.const_u32(by));
            let past = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[own, first]);
            let moved = self.b.emit_res(OP_I_ADD, u32_ty, &[own, by]);
            console = self.b.select(u32_ty, past, moved, console);
        }
        let level = self.b.const_u32(1 << 24);
        let level = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w3, level]);
        let title = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[level, zero]);
        self.b.select(u32_ty, title, own, console)
    }

    fn formatted_byte_count(&mut self, w3: u32, static_fmt: Option<u8>) -> u32 {
        if let Some(fmt) = static_fmt {
            return self.b.const_u32(format_bytes(u32::from(fmt)));
        }
        let u32_ty = self.b.ty_u32();
        let (_, widths) = self.format_widths(w3, None);
        let [_, _, bits] = self.width_sums(widths);
        let shift = self.b.const_u32(3);
        self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[bits, shift])
    }

    pub(crate) fn d16_ints(&mut self, fmt: u32) -> (u32, u32) {
        let bool_ty = self.b.ty_bool();
        let entry = self.format_entry(fmt);
        let nfmt = self.entry_field(entry, 24, 3);
        let c4 = self.b.const_u32(4);
        let c5 = self.b.const_u32(5);
        let is_uint = self.b.emit_res(OP_I_EQUAL, bool_ty, &[nfmt, c4]);
        let is_sint = self.b.emit_res(OP_I_EQUAL, bool_ty, &[nfmt, c5]);
        (self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[is_uint, is_sint]), is_sint)
    }

    /// A `d16` formatted load channel narrowed to its half as `d16_load_half` does (RDNA2): UINT/SINT saturate, SCALED rounds to nearest even, others toward zero, NaN keeps sign and high payload bits (at least 1);
    /// in integer arithmetic, since GLSL leaves `packHalf2x16` rounding and NaNs to the driver.
    fn d16_load_half(&mut self, value: u32, nfmt: u32) -> u32 {
        let (u32_ty, bool_ty) = (self.b.ty_u32(), self.b.ty_bool());
        let k = |ctx: &mut Self, v: u32| ctx.b.const_u32(v);
        let (c0, c1) = (k(self, 0), k(self, 1));
        let max_u = k(self, 0xffff);
        let uint = self.b.glsl(u32_ty, GLSL_U_MIN, &[value, max_u]);
        let (min_s, max_s) = (k(self, 0xffff_8000), k(self, 0x7fff));
        let below = self.b.emit_res(OP_S_LESS_THAN, bool_ty, &[value, min_s]);
        let above = self.b.emit_res(OP_S_GREATER_THAN, bool_ty, &[value, max_s]);
        let sint = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[value, max_u]);
        let sint = self.b.select(u32_ty, above, max_s, sint);
        let sint_min = k(self, 0x8000);
        let sint = self.b.select(u32_ty, below, sint_min, sint);
        let c16 = k(self, 16);
        let sign_bit = k(self, 0x8000);
        let high = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[value, c16]);
        let sign = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[high, sign_bit]);
        let abs_mask = k(self, 0x7fff_ffff);
        let abs = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[value, abs_mask]);
        let c23 = k(self, 23);
        let exp = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[abs, c23]);
        let mant = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[abs, c0, c23]);
        let has_lead = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[exp, c0]);
        let lead = k(self, 0x80_0000);
        let lead = self.b.select(u32_ty, has_lead, lead, c0);
        let sig = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[mant, lead]);
        // A normal half from exponent 113 (2^-14): 13 bits go. Below, a denormal: 126 - exp bits,
        // at most 25, past which nothing of a 24-bit significand is left or rounds up.
        let c113 = k(self, 113);
        let normal = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[exp, c113]);
        let c126 = k(self, 126);
        let c25 = k(self, 25);
        let low_exp = self.b.glsl(u32_ty, GLSL_U_MIN, &[exp, c113]);
        let denormal_shift = self.b.emit_res(OP_I_SUB, u32_ty, &[c126, low_exp]);
        let denormal_shift = self.b.glsl(u32_ty, GLSL_U_MIN, &[denormal_shift, c25]);
        let c13 = k(self, 13);
        let shift = self.b.select(u32_ty, normal, c13, denormal_shift);
        let over = self.b.emit_res(OP_I_SUB, u32_ty, &[exp, c113]);
        let c10 = k(self, 10);
        let base = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[over, c10]);
        let base = self.b.select(u32_ty, normal, base, c0);
        let kept = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[sig, shift]);
        let toward_zero = self.b.emit_res(OP_I_ADD, u32_ty, &[base, kept]);
        let unit = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[c1, shift]);
        let rest_mask = self.b.emit_res(OP_I_SUB, u32_ty, &[unit, c1]);
        let rest = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[sig, rest_mask]);
        let halfway = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[unit, c1]);
        let past = self.b.emit_res(OP_U_GREATER_THAN, bool_ty, &[rest, halfway]);
        let tie = self.b.emit_res(OP_I_EQUAL, bool_ty, &[rest, halfway]);
        let odd = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[toward_zero, c1]);
        let odd = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[odd, c0]);
        let tie_up = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[tie, odd]);
        let up = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[past, tie_up]);
        let up = self.b.select(u32_ty, up, c1, c0);
        let nearest = self.b.emit_res(OP_I_ADD, u32_ty, &[toward_zero, up]);
        let c143 = k(self, 143);
        let too_big = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[exp, c143]);
        let (largest, inf) = (k(self, 0x7bff), k(self, 0x7c00));
        let toward_zero = self.b.select(u32_ty, too_big, largest, toward_zero);
        // SCALED: never a NaN or infinity; to nearest, past 65504 to 65504.
        let nearest = self.b.select(u32_ty, too_big, largest, nearest);
        let nearest = self.b.glsl(u32_ty, GLSL_U_MIN, &[nearest, largest]);
        let scaled = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[sign, nearest]);
        // Infinities kept; a NaN keeps its sign and high payload bits, at least 1.
        let inf32 = k(self, 0x7f80_0000);
        let is_inf = self.b.emit_res(OP_I_EQUAL, bool_ty, &[abs, inf32]);
        let is_nan = self.b.emit_res(OP_U_GREATER_THAN, bool_ty, &[abs, inf32]);
        let payload = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[mant, c13]);
        let payload = self.b.glsl(u32_ty, GLSL_U_MAX, &[payload, c1]);
        let nan = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[inf, payload]);
        let float = self.b.select(u32_ty, is_inf, inf, toward_zero);
        let float = self.b.select(u32_ty, is_nan, nan, float);
        let float = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[sign, float]);
        let is = |ctx: &mut Self, n: u32| {
            let n = ctx.b.const_u32(n);
            ctx.b.emit_res(OP_I_EQUAL, bool_ty, &[nfmt, n])
        };
        let (is_uscaled, is_sscaled, is_uint, is_sint) = (is(self, 2), is(self, 3), is(self, 4), is(self, 5));
        let is_scaled = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[is_uscaled, is_sscaled]);
        let half = self.b.select(u32_ty, is_scaled, scaled, float);
        let half = self.b.select(u32_ty, is_uint, uint, half);
        self.b.select(u32_ty, is_sint, sint, half)
    }

    fn format_entry(&mut self, fmt: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let var = match self.fmt_table_var {
            Some(v) => v,
            None => {
                let entries: Vec<u32> = (0..=78).map(|f| self.b.const_u32(gfx10_format_entry(f))).collect();
                let v = self.const_table(u32_ty, &entries);
                *self.fmt_table_var.insert(v)
            }
        };
        let max = self.b.const_u32(78);
        let idx = self.b.glsl(u32_ty, GLSL_U_MIN, &[fmt, max]);
        self.table_entry(var, idx)
    }

    fn norm_maxima(&mut self, w: u32) -> (u32, u32) {
        let u32_ty = self.b.ty_u32();
        let f32_ty = self.b.ty_f32();
        let ones = self.b.const_u32(u32::MAX);
        let c0 = self.b.const_u32(0);
        let c1 = self.b.const_u32(1);
        let w1 = self.b.glsl(u32_ty, GLSL_U_MAX, &[w, c1]);
        let wm1 = self.b.emit_res(OP_I_SUB, u32_ty, &[w1, c1]);
        let u = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[ones, c0, w]);
        let s = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[ones, c0, wm1]);
        (
            self.b.emit_res(OP_CONVERT_U_TO_F, f32_ty, &[u]),
            self.b.emit_res(OP_CONVERT_U_TO_F, f32_ty, &[s]),
        )
    }

    fn norm_inverses(&mut self, w: u32) -> (u32, u32) {
        let u32_ty = self.b.ty_u32();
        let f32_ty = self.b.ty_f32();
        let var = match self.norm_inv_var {
            Some(v) => v,
            None => {
                let entries: Vec<u32> = (0..=32u32)
                    .map(|k| {
                        let d = ((1u64 << k) - 1) as f32;
                        self.b.const_f32(1.0 / d)
                    })
                    .collect();
                let v = self.const_table(f32_ty, &entries);
                *self.norm_inv_var.insert(v)
            }
        };
        let c1 = self.b.const_u32(1);
        let c32 = self.b.const_u32(32);
        let ptr_ty = self.b.ty_ptr(SC_FUNCTION, f32_ty);
        let wu = self.b.glsl(u32_ty, GLSL_U_MIN, &[w, c32]);
        let w1 = self.b.glsl(u32_ty, GLSL_U_MAX, &[wu, c1]);
        let wm1 = self.b.emit_res(OP_I_SUB, u32_ty, &[w1, c1]);
        let up = self.b.access_chain(ptr_ty, var, &[wu]);
        let sp = self.b.access_chain(ptr_ty, var, &[wm1]);
        (self.b.load(f32_ty, up), self.b.load(f32_ty, sp))
    }

    pub(super) fn norm_divide(&mut self, value: u32, max: u32, inv: u32) -> u32 {
        let f32_ty = self.b.ty_f32();
        let q = self.b.emit_res(OP_F_MUL, f32_ty, &[value, inv]);
        let nq = self.b.emit_res(OP_F_NEGATE, f32_ty, &[q]);
        let r = self.b.glsl(f32_ty, GLSL_FMA, &[nq, max, value]);
        self.b.glsl(f32_ty, GLSL_FMA, &[r, inv, q])
    }

    /// RDNA2 normalized typed stores round the exact product once, ties away from zero: the rounded estimate picks the pair of integers,
    /// and the FMA compares the unrounded product to the exact midpoint, without Float64.
    fn norm_store(&mut self, value: u32, bound: u32, scale: u32) -> u32 {
        let (f32_ty, u32_ty, bool_ty) = (self.b.ty_f32(), self.b.ty_u32(), self.b.ty_bool());
        let zero = self.b.const_f32(0.0);
        let one = self.b.const_f32(1.0);
        let half = self.b.const_f32(0.5);
        let nan = self.b.emit_res(OP_IS_NAN, bool_ty, &[value]);
        let finite_or_inf = self.b.select(f32_ty, nan, zero, value);
        let clamped = self.b.glsl(f32_ty, GLSL_F_CLAMP, &[finite_or_inf, bound, one]);
        let mag = self.b.glsl(f32_ty, GLSL_F_ABS, &[clamped]);
        let estimate = self.b.emit_res(OP_F_MUL, f32_ty, &[mag, scale]);
        let lo = self.b.glsl(f32_ty, GLSL_FLOOR, &[estimate]);
        let mid = self.b.emit_res(OP_F_ADD, f32_ty, &[lo, half]);
        let neg_mid = self.b.emit_res(OP_F_NEGATE, f32_ty, &[mid]);
        let side = self.b.glsl(f32_ty, GLSL_FMA, &[mag, scale, neg_mid]);
        let up = self.b.emit_res(OP_F_ORD_GREATER_THAN_EQUAL, bool_ty, &[side, zero]);
        let base = self.b.emit_res(OP_CONVERT_F_TO_U, u32_ty, &[lo]);
        let zero_u = self.b.const_u32(0);
        let one_u = self.b.const_u32(1);
        let add = self.b.select(u32_ty, up, one_u, zero_u);
        let rounded = self.b.emit_res(OP_I_ADD, u32_ty, &[base, add]);
        let negative = self.b.emit_res(OP_F_ORD_LESS_THAN, bool_ty, &[clamped, zero]);
        let neg = self.b.emit_res(OP_I_SUB, u32_ty, &[zero_u, rounded]);
        self.b.select(u32_ty, negative, neg, rounded)
    }

    fn entry_field(&mut self, entry: u32, at: u32, bits: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let a = self.b.const_u32(at);
        let n = self.b.const_u32(bits);
        self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[entry, a, n])
    }

    /// Typed float loads preserve the NaN payload and signaling bit. For packed
    /// 10/11-bit channels, the caller has already shifted the bits into half layout.
    fn keep_typed_half_nan(&mut self, half: u32, widened: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let exp_mask = self.b.const_u32(0x7c00);
        let exp = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[half, exp_mask]);
        let special = self.b.emit_res(OP_I_EQUAL, bool_ty, &[exp, exp_mask]);
        let sign_mask = self.b.const_u32(0x8000);
        let sign = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[half, sign_mask]);
        let shift = self.b.const_u32(16);
        let sign = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[sign, shift]);
        let payload_mask = self.b.const_u32(0x03ff);
        let payload = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[half, payload_mask]);
        let shift = self.b.const_u32(13);
        let payload = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[payload, shift]);
        let inf = self.b.const_u32(0x7f80_0000);
        let leading = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[sign, inf]);
        let raw = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[leading, payload]);
        self.b.select(u32_ty, special, raw, widened)
    }

    /// What a formatted load gives out of range: zero, or one where the channel's selector is SEL_1.
    fn formatted_outside(&mut self, w3: u32, static_fmt: Option<u8>, comps: usize) -> [u32; 4] {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let zero32 = self.b.const_u32(0);
        let fmt = self.buffer_format(w3, static_fmt);
        let (is_int, _) = self.d16_ints(fmt);
        let one_int = self.b.const_u32(1);
        let one_float = self.b.const_u32(1.0_f32.to_bits());
        let one = self.b.select(u32_ty, is_int, one_int, one_float);
        let mut outside = [zero32; 4];
        for (c, value) in outside.iter_mut().take(comps).enumerate() {
            let selector = self.entry_field(w3, 3 * c as u32, 3);
            let explicit_one = self.b.emit_res(OP_I_EQUAL, bool_ty, &[selector, one_int]);
            *value = self.b.select(u32_ty, explicit_one, one, zero32);
        }
        outside
    }

    fn emit_formatted_load_static(&mut self, elem_va: u32, w3: u32, fmt: u8, comps: usize) -> [u32; 4] {
        let words = self.load_element(elem_va, format_bits(u32::from(fmt)));
        self.decode_formatted_static(words, w3, fmt, comps)
    }

    fn load_element(&mut self, elem_va: u32, bits: u32) -> [u32; 4] {
        let u32_ty = self.b.ty_u32();
        let zero = self.b.const_u32(0);
        let mut words = [zero; 4];
        match bits {
            8 => {
                let v = self.phys_load_u8(elem_va);
                words[0] = self.b.emit_res(OP_U_CONVERT, u32_ty, &[v]);
            }
            16 => {
                let v = self.load_data_half(elem_va);
                words[0] = self.b.emit_res(OP_U_CONVERT, u32_ty, &[v]);
            }
            32 | 64 | 96 | 128 => {
                for (w, v) in words.iter_mut().zip(self.load_data_words(elem_va, bits as usize / 32)) {
                    *w = v;
                }
            }
            _ => {}
        }
        words
    }

    fn decode_formatted_static(&mut self, words: [u32; 4], w3: u32, fmt: u8, comps: usize) -> [u32; 4] {
        let u32_ty = self.b.ty_u32();
        let f32_ty = self.b.ty_f32();
        let bool_ty = self.b.ty_bool();
        let vec2_ty = self.b.ty_vec2_f32();
        let zero = self.b.const_u32(0);
        let entry = gfx10_format_entry(u32::from(fmt));
        let widths: [u32; 4] = std::array::from_fn(|c| entry >> (6 * c) & 63);
        let nfmt = entry >> 24 & 7;
        let count = (entry >> 28 & 7) as usize;
        let is_int = nfmt == 4 || nfmt == 5;
        let one = self.b.const_u32(if is_int { 1 } else { 1.0f32.to_bits() });
        let mut channels = [zero; 4];
        let mut offset = 0u32;
        for (c, ch) in channels.iter_mut().enumerate() {
            let w = widths[c];
            if c >= count {
                *ch = if c == 3 { one } else { zero };
                offset += w;
                continue;
            }
            let word = words[(offset >> 5).min(3) as usize];
            let at = self.b.const_u32(offset & 31);
            let wc = self.b.const_u32(w);
            let as_bits = |ctx: &mut Self, f: u32| ctx.b.bitcast(u32_ty, f);
            *ch = match nfmt {
                0 | 2 => {
                    let u = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[word, at, wc]);
                    let f = self.b.emit_res(OP_CONVERT_U_TO_F, f32_ty, &[u]);
                    let f = if nfmt == 0 {
                        let d = ((1u64 << w) - 1) as f32;
                        let max = self.b.const_f32(d);
                        let inv = self.b.const_f32(1.0 / d);
                        self.norm_divide(f, max, inv)
                    } else {
                        f
                    };
                    as_bits(self, f)
                }
                1 | 3 => {
                    let si = self.b.emit_res(OP_BITFIELD_S_EXTRACT, u32_ty, &[word, at, wc]);
                    let f = self.b.emit_res(OP_CONVERT_S_TO_F, f32_ty, &[si]);
                    let f = if nfmt == 1 {
                        let d = ((1u64 << w.max(1).saturating_sub(1)) - 1) as f32;
                        let max = self.b.const_f32(d);
                        let inv = self.b.const_f32(1.0 / d);
                        let q = self.norm_divide(f, max, inv);
                        let m1 = self.b.const_f32(-1.0);
                        self.b.glsl(f32_ty, GLSL_F_MAX, &[q, m1])
                    } else {
                        f
                    };
                    as_bits(self, f)
                }
                4 => self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[word, at, wc]),
                5 => self.b.emit_res(OP_BITFIELD_S_EXTRACT, u32_ty, &[word, at, wc]),
                _ => {
                    let u = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[word, at, wc]);
                    if w == 32 {
                        u
                    } else {
                        let half = match w {
                            11 => {
                                let c4 = self.b.const_u32(4);
                                self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[u, c4])
                            }
                            10 => {
                                let c5 = self.b.const_u32(5);
                                self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[u, c5])
                            }
                            _ => u,
                        };
                        let v2 = self.b.glsl(vec2_ty, GLSL_UNPACK_HALF_2X16, &[half]);
                        let f = self.b.composite_extract(f32_ty, v2, 0);
                        let widened = as_bits(self, f);
                        if matches!(w, 10 | 11 | 16) { self.keep_typed_half_nan(half, widened) } else { widened }
                    }
                }
            };
            offset += w;
        }
        let uvec4_ty = self.b.ty_uvec4();
        let cvec = self.b.composite_construct(uvec4_ty, &channels);
        let c1 = self.b.const_u32(1);
        let c4 = self.b.const_u32(4);
        let three = self.b.const_u32(3);
        let mut res = [zero; 4];
        for (c, r) in res.iter_mut().enumerate().take(comps.min(4)) {
            let at = self.b.const_u32(3 * c as u32);
            let sel = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[w3, at, three]);
            let is_one = self.b.emit_res(OP_I_EQUAL, bool_ty, &[sel, c1]);
            let is_comp = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[sel, c4]);
            let ci = self.b.emit_res(OP_I_SUB, u32_ty, &[sel, c4]);
            let ci = self.b.glsl(u32_ty, GLSL_U_MIN, &[ci, three]);
            let picked = self.b.emit_res(OP_VECTOR_EXTRACT_DYNAMIC, u32_ty, &[cvec, ci]);
            let a = self.b.select(u32_ty, is_one, one, zero);
            *r = self.b.select(u32_ty, is_comp, picked, a);
        }
        res
    }

    fn number_format(&mut self, nfmt: u32) -> NumberFormat {
        let (u32_ty, bool_ty) = (self.b.ty_u32(), self.b.ty_bool());
        let [c1, c4, c6] = [1, 4, 6].map(|k| self.b.const_u32(k));
        let one_f = self.b.const_u32(1.0f32.to_bits());
        let is_int = {
            let ge4 = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[nfmt, c4]);
            let lt6 = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[nfmt, c6]);
            self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[ge4, lt6])
        };
        let one = self.b.select(u32_ty, is_int, c1, one_f);
        let nfmt_is = |ctx: &mut Self, k: u32| {
            let kc = ctx.b.const_u32(k);
            ctx.b.emit_res(OP_I_EQUAL, bool_ty, &[nfmt, kc])
        };
        let is_unorm = nfmt_is(self, 0);
        let is_snorm = nfmt_is(self, 1);
        let is_sscaled = nfmt_is(self, 3);
        let is_sint = nfmt_is(self, 5);
        let signed = {
            let a = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[is_snorm, is_sscaled]);
            self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[a, is_sint])
        };
        let is_num = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[nfmt, c4]);
        NumberFormat { one, is_int, is_unorm, is_snorm, signed, is_num }
    }

    fn decode_field(&mut self, word: u32, offset: u32, w: u32, f: &NumberFormat) -> [u32; 3] {
        let (u32_ty, f32_ty, bool_ty, vec2_ty) = (self.b.ty_u32(), self.b.ty_f32(), self.b.ty_bool(), self.b.ty_vec2_f32());
        let [c4, c5, c10, c11, c31, c32] = [4, 5, 10, 11, 31, 32].map(|k| self.b.const_u32(k));
        let bit = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[offset, c31]);
        let u = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[word, bit, w]);
        let si = self.b.emit_res(OP_BITFIELD_S_EXTRACT, u32_ty, &[word, bit, w]);
        let ival = self.b.select(u32_ty, f.signed, si, u);
        let uf = self.b.emit_res(OP_CONVERT_U_TO_F, f32_ty, &[u]);
        let sf = self.b.emit_res(OP_CONVERT_S_TO_F, f32_ty, &[si]);
        let conv = self.b.select(f32_ty, f.signed, sf, uf);
        let (umax, smax) = self.norm_maxima(w);
        let one_float = self.b.const_f32(1.0);
        let divisor = self.b.select(f32_ty, f.is_snorm, smax, one_float);
        let divisor = self.b.select(f32_ty, f.is_unorm, umax, divisor);
        let (uinv, sinv) = self.norm_inverses(w);
        let inverse = self.b.select(f32_ty, f.is_snorm, sinv, one_float);
        let inverse = self.b.select(f32_ty, f.is_unorm, uinv, inverse);
        let scaled = self.norm_divide(conv, divisor, inverse);
        let m1 = self.b.const_f32(-1.0);
        let clamped = self.b.glsl(f32_ty, GLSL_F_MAX, &[scaled, m1]);
        let norm = self.b.select(f32_ty, f.is_snorm, clamped, scaled);
        let half_bits = {
            let is11 = self.b.emit_res(OP_I_EQUAL, bool_ty, &[w, c11]);
            let is10 = self.b.emit_res(OP_I_EQUAL, bool_ty, &[w, c10]);
            let sh11 = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[u, c4]);
            let sh10 = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[u, c5]);
            let a = self.b.select(u32_ty, is10, sh10, u);
            self.b.select(u32_ty, is11, sh11, a)
        };
        let small_float = {
            let v2 = self.b.glsl(vec2_ty, GLSL_UNPACK_HALF_2X16, &[half_bits]);
            let f = self.b.composite_extract(f32_ty, v2, 0);
            let widened = self.b.bitcast(u32_ty, f);
            self.keep_typed_half_nan(half_bits, widened)
        };
        let is32 = self.b.emit_res(OP_I_EQUAL, bool_ty, &[w, c32]);
        let float = self.b.select(u32_ty, is32, u, small_float);
        let norm_bits = self.b.bitcast(u32_ty, norm);
        [ival, float, norm_bits]
    }

    fn emit_formatted_load(
        &mut self,
        elem_va: u32,
        w3: u32,
        static_fmt: Option<u8>,
        comps: usize,
    ) -> [u32; 4] {
        if let Some(f) = static_fmt {
            return self.emit_formatted_load_static(elem_va, w3, f, comps);
        }
        if comps == 1
            && self.harness.is_none()
            && self.space == super::task::Space::Memory
            && !self.code_space
        {
            return self.emit_formatted_load_x(elem_va, w3, None);
        }
        let (u32_ty, _, bool_ty, _) = (self.b.ty_u32(), self.b.ty_f32(), self.b.ty_bool(), self.b.ty_vec2_f32());
        let uvec4_ty = self.b.ty_uvec4();
        let zero = self.b.const_u32(0);
        let (entry, widths) = self.format_widths(w3, static_fmt);
        let nfmt = self.entry_field(entry, 24, 3);
        let count = self.entry_field(entry, 28, 3);
        let [s01, s012, bits] = self.width_sums(widths);

        let dw: Vec<u32> = if self.reads_cannot_fault() && !self.byte_addressed_data() {
            // a load of each size is made, the format's own at the element and every other at
            // title address 0, the arena's start: aligned for every size and never past the element
            let u64_ty = self.b.ty_u64();
            // Rebase the whole element before splitting it into dwords.
            let shift = self.b.const_u32(3);
            let bytes = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[bits, shift]);
            let bytes = self.b.emit_res(OP_U_CONVERT, u64_ty, &[bytes]);
            let (elem_va, _) = self.arena_offset(elem_va, bytes);
            let is = |ctx: &mut Self, size: u32| {
                let size = ctx.b.const_u32(size);
                ctx.b.emit_res(OP_I_EQUAL, bool_ty, &[bits, size])
            };
            let [b8, b16, b32, b64, b96, b128] = [8, 16, 32, 64, 96, 128].map(|size| is(self, size));
            let from3 = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[b96, b128]);
            let from2 = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[b64, from3]);
            let from1 = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[b32, from2]);
            let nowhere = self.b.const_u64(0);
            let (arena, _) = self.arena_and_size();
            let load = |ctx: &mut Self, kept: u32, k: u64, ty: u32, width: u32| {
                let own = if k == 0 {
                    elem_va
                } else {
                    let off = ctx.b.const_u64(4 * k);
                    ctx.b.emit_res(OP_I_ADD, u64_ty, &[elem_va, off])
                };
                let offset = ctx.b.select(u64_ty, kept, own, nowhere);
                let at = ctx.b.emit_res(OP_I_ADD, u64_ty, &[arena, offset]);
                let ptr = ctx.card_ptr(at, ty, width);
                ctx.memory_load(ty, ptr, width)
            };
            let u8_ty = self.b.ty_u8();
            let byte = load(self, b8, 0, u8_ty, 1);
            let byte = self.b.emit_res(OP_U_CONVERT, u32_ty, &[byte]);
            let u16_ty = self.b.ty_u16();
            let short = load(self, b16, 0, u16_ty, 2);
            let short = self.b.emit_res(OP_U_CONVERT, u32_ty, &[short]);
            let words: Vec<u32> = [from1, from2, from3, b128]
                .into_iter()
                .enumerate()
                .map(|(k, kept)| load(self, kept, k as u64, u32_ty, 4))
                .collect();
            let first = self.b.select(u32_ty, from1, words[0], zero);
            let first = self.b.select(u32_ty, b16, short, first);
            let first = self.b.select(u32_ty, b8, byte, first);
            vec![
                first,
                self.b.select(u32_ty, from2, words[1], zero),
                self.b.select(u32_ty, from3, words[2], zero),
                self.b.select(u32_ty, b128, words[3], zero),
            ]
        } else {
            let (arms, none, merge) = self.switch_on_bits(bits);
            let mut arm_vals: Vec<([u32; 4], u32)> = Vec::with_capacity(7);
            for (size, lbl) in arms {
                self.b.label(lbl);
                let vals = self.load_element(elem_va, size);
                arm_vals.push((vals, self.b.current_label()));
                self.b.branch(merge);
            }
            self.b.label(none);
            arm_vals.push(([zero; 4], none));
            self.close_if(merge);
            (0..4)
                .map(|d| {
                    let incoming: Vec<(u32, u32)> =
                        arm_vals.iter().map(|&(vals, lbl)| (vals[d], lbl)).collect();
                    self.b.phi(u32_ty, &incoming)
                })
                .collect()
        };
        let dvec = self.b.composite_construct(uvec4_ty, &dw);

        let [c0, c1, c4, c5, c6, ..] = [0, 1, 4, 5, 6, 10, 11, 31, 32].map(|k| self.b.const_u32(k));
        let format = self.number_format(nfmt);
        let one = format.one;
        let is_float = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[nfmt, c6]);
        let decode = |ctx: &mut Self, w: u32, offset: u32| -> u32 {
            let idx = ctx.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[offset, c5]);
            let three = ctx.b.const_u32(3);
            let idx = ctx.b.glsl(u32_ty, GLSL_U_MIN, &[idx, three]);
            let word = ctx.b.emit_res(OP_VECTOR_EXTRACT_DYNAMIC, u32_ty, &[dvec, idx]);
            let [ival, float, norm_bits] = ctx.decode_field(word, offset, w, &format);
            let v = ctx.b.select(u32_ty, format.is_int, ival, float);
            let v = ctx.b.select(u32_ty, is_float, float, v);
            ctx.b.select(u32_ty, format.is_num, norm_bits, v)
        };
        let channel_sel = |ctx: &mut Self, c: usize| {
            let at = ctx.b.const_u32(3 * c as u32);
            let three = ctx.b.const_u32(3);
            let sel = ctx.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[w3, at, three]);
            let is_one = ctx.b.emit_res(OP_I_EQUAL, bool_ty, &[sel, c1]);
            let is_comp = ctx.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[sel, c4]);
            let ci = ctx.b.emit_res(OP_I_SUB, u32_ty, &[sel, c4]);
            let ci = ctx.b.glsl(u32_ty, GLSL_U_MIN, &[ci, three]);
            let a = ctx.b.select(u32_ty, is_one, one, zero);
            (ci, is_comp, a)
        };
        let mut res = [zero; 4];
        if comps < 4 {
            // each result decodes only the channel its selector picks, at that channel's width and offset
            let wvec = self.b.composite_construct(uvec4_ty, &widths);
            let ovec = self.b.composite_construct(uvec4_ty, &[c0, widths[0], s01, s012]);
            for (c, r) in res.iter_mut().enumerate().take(comps) {
                let (ci, is_comp, a) = channel_sel(self, c);
                let w = self.b.emit_res(OP_VECTOR_EXTRACT_DYNAMIC, u32_ty, &[wvec, ci]);
                let offset = self.b.emit_res(OP_VECTOR_EXTRACT_DYNAMIC, u32_ty, &[ovec, ci]);
                let v = decode(self, w, offset);
                let present = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[ci, count]);
                let three = self.b.const_u32(3);
                let last = self.b.emit_res(OP_I_EQUAL, bool_ty, &[ci, three]);
                let missing = self.b.select(u32_ty, last, one, zero);
                let picked = self.b.select(u32_ty, present, v, missing);
                *r = self.b.select(u32_ty, is_comp, picked, a);
            }
            return res;
        }
        let mut offset = c0;
        let mut channels = [zero; 4];
        for c in 0..4usize {
            let w = widths[c];
            let v = decode(self, w, offset);
            let cc = self.b.const_u32(c as u32);
            let present = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[cc, count]);
            let missing = if c == 3 { one } else { zero };
            channels[c] = self.b.select(u32_ty, present, v, missing);
            offset = self.b.emit_res(OP_I_ADD, u32_ty, &[offset, w]);
        }
        let cvec = self.b.composite_construct(uvec4_ty, &channels);
        for (c, r) in res.iter_mut().enumerate() {
            let (ci, is_comp, a) = channel_sel(self, c);
            let picked = self.b.emit_res(OP_VECTOR_EXTRACT_DYNAMIC, u32_ty, &[cvec, ci]);
            *r = self.b.select(u32_ty, is_comp, picked, a);
        }
        res
    }

    /// Outlined 1-component (`buffer_load_format_x` / `_d16_x`) dynamic formatted load in title
    /// memory: selects the requested channel from `w3[2:0]` before loading and decoding,
    /// collapsing the 7-way multi-word switch + 4-channel decode to a 3-way single-scalar load
    /// (`8` / `16` / `32..=128`) + 1-channel decode inside a shared module helper function.
    fn emit_formatted_load_x(&mut self, elem_va: u32, w3: u32, kept: Option<u32>) -> [u32; 4] {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let u64_ty = self.b.ty_u64();
        let zero = self.b.const_u32(0);
        let slot = if self.coherent { 1 } else if self.nvk_loads == super::nvk::Loads::Invariant { 2 } else { 0 };
        let f = match self.formatted_load_x_fn[slot] {
            Some(f) => f,
            None => {
                let saved_cache = std::mem::take(&mut self.cache);
                let saved_fmt_table = self.fmt_table_var.take();
                let saved_norm_inv = self.norm_inv_var.take();
                let saved_norm_scale = self.norm_scale_var.take();
                let (state, params) = self.b.begin_helper_function(
                    if self.coherent { "formatted load x coherent" } else { "formatted load x" },
                    u32_ty,
                    &[u64_ty, u32_ty, bool_ty][..if kept.is_some() { 3 } else { 2 }],
                    FUNC_CONTROL_NONE,
                );
                let x = match params[..] {
                    [elem_va, w3, kept] => self.formatted_load_kept_body(elem_va, w3, 1, kept)[0],
                    _ => self.emit_formatted_load_x_body(params[0], params[1]),
                };
                self.b.ret_val(x);
                let f = self.b.end_helper_function(state);
                self.b.name(
                    f,
                    if self.coherent {
                        "formatted_load_x_coherent"
                    } else {
                        "formatted_load_x"
                    },
                );
                self.cache = saved_cache;
                self.fmt_table_var = saved_fmt_table;
                self.norm_inv_var = saved_norm_inv;
                self.norm_scale_var = saved_norm_scale;
                self.formatted_load_x_fn[slot] = Some(f);
                f
            }
        };
        let args: Vec<u32> = [elem_va, w3].into_iter().chain(kept).collect();
        let x = self.b.func_call(u32_ty, f, &args);
        [x, zero, zero, zero]
    }

    /// A formatted load of the arena whose format is only known at run time, by one load; `elem_va` is 0 where the element is not `kept`.
    fn emit_formatted_load_kept(&mut self, elem_va: u32, w3: u32, comps: usize, kept: u32) -> [u32; 4] {
        if comps == 1 { self.emit_formatted_load_x(elem_va, w3, Some(kept)) } else { self.formatted_load_kept_body(elem_va, w3, comps, kept) }
    }

    fn formatted_load_kept_body(&mut self, elem_va: u32, w3: u32, comps: usize, kept: u32) -> [u32; 4] {
        let (u32_ty, u64_ty, f32_ty, bool_ty) = (self.b.ty_u32(), self.b.ty_u64(), self.b.ty_f32(), self.b.ty_bool());
        let uvec4_ty = self.b.ty_uvec4();
        let [c0, c1, c2, c3, c4, c5, c16, c31, c32] = [0, 1, 2, 3, 4, 5, 16, 31, 32].map(|k| self.b.const_u32(k));
        let (entry, widths) = self.format_widths(w3, None);
        let nfmt = self.entry_field(entry, 24, 3);
        let count = self.entry_field(entry, 28, 3);
        let [s01, s012, bits] = self.width_sums(widths);
        let starts = [c0, widths[0], s01, s012];

        let selected: Vec<[u32; 3]> = (0..comps)
            .map(|c| {
                let sel = self.entry_field(w3, 3 * c as u32, 3);
                let is_one = self.b.emit_res(OP_I_EQUAL, bool_ty, &[sel, c1]);
                let is_channel = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[sel, c4]);
                let is_channel = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[is_channel, kept]);
                let channel = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[sel, c3]);
                [is_one, is_channel, channel]
            })
            .collect();
        // each channel decoded: its width, its first bit and whether the format has it
        let mut fields: Vec<[u32; 3]> = Vec::with_capacity(4);
        if comps < 4 {
            let wvec = self.b.composite_construct(uvec4_ty, &widths);
            let svec = self.b.composite_construct(uvec4_ty, &starts);
            for &[_, _, channel] in &selected {
                let width = self.b.emit_res(OP_VECTOR_EXTRACT_DYNAMIC, u32_ty, &[wvec, channel]);
                let start = self.b.emit_res(OP_VECTOR_EXTRACT_DYNAMIC, u32_ty, &[svec, channel]);
                let present = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[channel, count]);
                fields.push([width, start, present]);
            }
        } else {
            for c in 0..4 {
                let channel = self.b.const_u32(c as u32);
                let present = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[channel, count]);
                fields.push([widths[c], starts[c], present]);
            }
        }

        let bytes = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[bits, c3]);
        // an unknown format has none, and its load too must stay inside the arena
        let bytes = self.b.glsl(u32_ty, GLSL_U_MAX, &[bytes, c1]);
        let bytes64 = self.b.emit_res(OP_U_CONVERT, u64_ty, &[bytes]);
        let (elem, _) = self.arena_offset(elem_va, bytes64);
        // a byte or a half is read in the word that holds it, and a half across two words from its own word on
        let word_bytes = self.b.glsl(u32_ty, GLSL_U_MAX, &[bytes, c4]);
        let small = self.b.emit_res(OP_I_SUB, u32_ty, &[word_bytes, bytes]);
        let elem_low = self.b.emit_res(OP_U_CONVERT, u32_ty, &[elem]);
        let in_word = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[elem_low, c3]);
        let mut skipped = self.b.glsl(u32_ty, GLSL_U_MIN, &[in_word, small]);
        if comps > 1 {
            // in the arena's last 16 bytes the load ends where the element does
            let (_, size) = self.arena_and_size();
            let c16_64 = self.b.const_u64(16);
            let last = self.b.emit_res(OP_I_SUB, u64_ty, &[size, c16_64]);
            let past = self.b.emit_res(OP_U_GREATER_THAN, bool_ty, &[elem, last]);
            let over = self.b.emit_res(OP_I_SUB, u32_ty, &[c16, word_bytes]);
            let over = self.b.select(u32_ty, past, over, c0);
            skipped = self.b.emit_res(OP_I_ADD, u32_ty, &[skipped, over]);
        }
        let skipped64 = self.b.emit_res(OP_U_CONVERT, u64_ty, &[skipped]);
        let mut at = self.b.emit_res(OP_I_SUB, u64_ty, &[elem, skipped64]);
        if comps == 1 {
            let [_, start, present] = fields[0];
            let needed = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[selected[0][1], present]);
            let word = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[start, c5]);
            let word = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[word, c2]);
            let word = self.b.select(u32_ty, needed, word, c0);
            let word = self.b.emit_res(OP_U_CONVERT, u64_ty, &[word]);
            at = self.b.emit_res(OP_I_ADD, u64_ty, &[at, word]);
        }
        let (arena, _) = self.arena_and_size();
        let at = self.b.emit_res(OP_I_ADD, u64_ty, &[arena, at]);
        let (ptr, ty) = self.words_ptr(at, 0, if comps == 1 { 1 } else { 4 }, 4);
        let loaded = self.memory_load(ty, ptr, 4);
        let skipped_bits = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[skipped, c3]);

        // the odd number formats are the signed ones, UNORM and SNORM come first and UINT and SINT are 4 and 5
        let c6 = self.b.const_u32(6);
        let sign = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[nfmt, c1]);
        let is_signed = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[sign, c0]);
        let is_snorm = self.b.emit_res(OP_I_EQUAL, bool_ty, &[nfmt, c1]);
        let is_norm = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[nfmt, c2]);
        let is_num = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[nfmt, c4]);
        let kind = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[nfmt, c6]);
        let is_int = self.b.emit_res(OP_I_EQUAL, bool_ty, &[kind, c4]);
        let one_float = self.b.const_u32(1.0f32.to_bits());
        let one = self.b.select(u32_ty, is_int, c1, one_float);
        let minus_one = self.b.const_f32(-1.0);
        // below every SSCALED value
        let unbounded = self.b.const_f32(-65536.0);
        let least = self.b.select(f32_ty, is_snorm, minus_one, unbounded);
        let is32 = self.b.emit_res(OP_I_EQUAL, bool_ty, &[widths[0], c32]);
        let as_is = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[is_int, is32]);
        let mut values = Vec::with_capacity(4);
        for (c, [width, start, present]) in fields.into_iter().enumerate() {
            let from = self.b.emit_res(OP_I_ADD, u32_ty, &[start, skipped_bits]);
            let word = if comps == 1 {
                loaded
            } else {
                let word = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[from, c5, c2]);
                self.b.emit_res(OP_VECTOR_EXTRACT_DYNAMIC, u32_ty, &[loaded, word])
            };
            let bit = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[from, c31]);
            let unsigned = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[word, bit, width]);
            let signed = self.b.emit_res(OP_BITFIELD_S_EXTRACT, u32_ty, &[word, bit, width]);
            let int = self.b.select(u32_ty, is_signed, signed, unsigned);
            let number = {
                // 16 bits at most, so an unsigned value converts as a signed one
                let value = self.b.emit_res(OP_CONVERT_S_TO_F, f32_ty, &[int]);
                let magnitude = self.b.emit_res(OP_I_SUB, u32_ty, &[width, sign]);
                let magnitude = self.b.select(u32_ty, is_norm, magnitude, c1);
                let [max, inverse] = self.norm_scale(magnitude);
                let scaled = self.norm_divide(value, max, inverse);
                let scaled = self.b.glsl(f32_ty, GLSL_F_MAX, &[scaled, least]);
                self.b.bitcast(u32_ty, scaled)
            };
            let float = self.widen_small_float(unsigned, width);
            let value = self.b.select(u32_ty, as_is, int, float);
            let value = self.b.select(u32_ty, is_num, number, value);
            let missing = if comps == 4 {
                if c == 3 { one } else { c0 }
            } else {
                let is_w = self.b.emit_res(OP_I_EQUAL, bool_ty, &[selected[c][2], c3]);
                self.b.select(u32_ty, is_w, one, c0)
            };
            values.push(self.b.select(u32_ty, present, value, missing));
        }
        let channels = (comps == 4).then(|| self.b.composite_construct(uvec4_ty, &values));
        let mut out = [c0; 4];
        for (c, [is_one, is_channel, channel]) in selected.into_iter().enumerate() {
            let value = match channels {
                Some(channels) => self.b.emit_res(OP_VECTOR_EXTRACT_DYNAMIC, u32_ty, &[channels, channel]),
                None => values[c],
            };
            let constant = self.b.select(u32_ty, is_one, one, c0);
            out[c] = self.b.select(u32_ty, is_channel, value, constant);
        }
        out
    }

    /// The largest value of a `bits`-bit magnitude, 1 to 16, and its inverse.
    fn norm_scale(&mut self, bits: u32) -> [u32; 2] {
        let (u32_ty, f32_ty, vec2_ty) = (self.b.ty_u32(), self.b.ty_f32(), self.b.ty_vec2_f32());
        let table = match self.norm_scale_var {
            Some(table) => table,
            None => {
                let entries: Vec<u32> = (0..=16u32)
                    .map(|k| {
                        let max = ((1u32 << k.max(1)) - 1) as f32;
                        let pair = [max, 1.0 / max].map(|v| self.b.const_f32(v));
                        self.b.const_composite(vec2_ty, &pair)
                    })
                    .collect();
                let table = self.const_table(vec2_ty, &entries);
                *self.norm_scale_var.insert(table)
            }
        };
        let last = self.b.const_u32(16);
        let index = self.b.glsl(u32_ty, GLSL_U_MIN, &[bits, last]);
        let ptr_ty = self.b.ty_ptr(SC_FUNCTION, vec2_ty);
        let ptr = self.b.access_chain(ptr_ty, table, &[index]);
        let pair = self.b.load(vec2_ty, ptr);
        [0, 1].map(|k| self.b.composite_extract(f32_ty, pair, k))
    }

    /// The f32 bits of a 10-, 11- or 16-bit float, a NaN keeping its sign and payload.
    fn widen_small_float(&mut self, value: u32, width: u32) -> u32 {
        let (u32_ty, f32_ty, bool_ty, vec2_ty) = (self.b.ty_u32(), self.b.ty_f32(), self.b.ty_bool(), self.b.ty_vec2_f32());
        let [c0, c13, c15, c16] = [0, 13, 15, 16].map(|k| self.b.const_u32(k));
        let shift = self.b.emit_res(OP_I_SUB, u32_ty, &[c15, width]);
        let shift = self.b.glsl(u32_ty, GLSL_S_MAX, &[shift, c0]);
        let half = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[value, shift]);
        let pair = self.b.glsl(vec2_ty, GLSL_UNPACK_HALF_2X16, &[half]);
        let widened = self.b.composite_extract(f32_ty, pair, 0);
        let widened = self.b.bitcast(u32_ty, widened);
        let exponent = self.b.const_u32(0x7c00);
        let special = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[half, exponent]);
        let special = self.b.emit_res(OP_I_EQUAL, bool_ty, &[special, exponent]);
        let raw = self.b.emit_res(OP_BITFIELD_S_EXTRACT, u32_ty, &[half, c0, c16]);
        let raw = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[raw, c13]);
        let infinity = self.b.const_u32(0x7f80_0000);
        let raw = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[raw, infinity]);
        self.b.select(u32_ty, special, raw, widened)
    }

    fn emit_formatted_load_x_body(&mut self, elem_va: u32, w3: u32) -> u32 {
        let (u32_ty, u64_ty, _, bool_ty, _) =
            (self.b.ty_u32(), self.b.ty_u64(), self.b.ty_f32(), self.b.ty_bool(), self.b.ty_vec2_f32());
        let uvec4_ty = self.b.ty_uvec4();
        let zero = self.b.const_u32(0);
        let (entry, widths) = self.format_widths(w3, None);
        let nfmt = self.entry_field(entry, 24, 3);
        let count = self.entry_field(entry, 28, 3);
        let [s01, s012, bits] = self.width_sums(widths);

        let [c1, c2, c3, c4, c5, _, _, _, _, c32] = [1, 2, 3, 4, 5, 6, 10, 11, 31, 32].map(|k| self.b.const_u32(k));

        let sel = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[w3, zero, c3]);
        let is_one = self.b.emit_res(OP_I_EQUAL, bool_ty, &[sel, c1]);
        let is_comp = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[sel, c4]);
        let ci_raw = self.b.emit_res(OP_I_SUB, u32_ty, &[sel, c4]);
        let ci = self.b.glsl(u32_ty, GLSL_U_MIN, &[ci_raw, c3]);
        let in_count = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[ci, count]);
        let need_load = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[is_comp, in_count]);

        let wvec = self.b.composite_construct(uvec4_ty, &widths);
        let ovec = self.b.composite_construct(uvec4_ty, &[zero, widths[0], s01, s012]);
        let w = self.b.emit_res(OP_VECTOR_EXTRACT_DYNAMIC, u32_ty, &[wvec, ci]);
        let offset = self.b.emit_res(OP_VECTOR_EXTRACT_DYNAMIC, u32_ty, &[ovec, ci]);

        // Every GFX10 format packs each channel strictly inside a single 32-bit word, so a
        // 1-component load only ever needs the single byte / halfword / dword containing `offset`.
        let load_bits = self.b.select(u32_ty, need_load, bits, zero);
        let word = if self.reads_cannot_fault() && !self.byte_addressed_data() {
            // Rebase the whole element once against `bits / 8`; inactive sizes read title
            // address 0 (aligned for every size) so the helper stays a single basic block.
            let elem_bytes32 = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[bits, c3]);
            let elem_bytes64 = self.b.emit_res(OP_U_CONVERT, u64_ty, &[elem_bytes32]);
            let (elem_off, _) = self.arena_offset(elem_va, elem_bytes64);
            let (arena, _) = self.arena_and_size();
            let nowhere = self.b.const_u64(0);
            let c8 = self.b.const_u32(8);
            let c16 = self.b.const_u32(16);
            let b8 = self.b.emit_res(OP_I_EQUAL, bool_ty, &[load_bits, c8]);
            let b16 = self.b.emit_res(OP_I_EQUAL, bool_ty, &[load_bits, c16]);
            let b32 = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[load_bits, c32]);
            let u8_ty = self.b.ty_u8();
            let u16_ty = self.b.ty_u16();
            let load_at = |ctx: &mut Self, kept: u32, own: u32, ty: u32, width: u32| {
                let off = ctx.b.select(u64_ty, kept, own, nowhere);
                let at = ctx.b.emit_res(OP_I_ADD, u64_ty, &[arena, off]);
                let ptr = ctx.card_ptr(at, ty, width);
                ctx.memory_load(ty, ptr, width)
            };
            let v8_raw = load_at(self, b8, elem_off, u8_ty, 1);
            let v8 = self.b.emit_res(OP_U_CONVERT, u32_ty, &[v8_raw]);
            let v16_raw = load_at(self, b16, elem_off, u16_ty, 2);
            let v16 = self.b.emit_res(OP_U_CONVERT, u32_ty, &[v16_raw]);
            let word_idx = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[offset, c5]);
            let byte_off = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[word_idx, c2]);
            let byte_off64 = self.b.emit_res(OP_U_CONVERT, u64_ty, &[byte_off]);
            let word_off = self.b.emit_res(OP_I_ADD, u64_ty, &[elem_off, byte_off64]);
            let v32 = load_at(self, b32, word_off, u32_ty, 4);
            let w = self.b.select(u32_ty, b32, v32, zero);
            let w = self.b.select(u32_ty, b16, v16, w);
            self.b.select(u32_ty, b8, v8, w)
        } else {
            let l8 = self.b.alloc_id();
            let l16 = self.b.alloc_id();
            let l32 = self.b.alloc_id();
            let none = self.b.alloc_id();
            let merge = self.b.alloc_id();
            self.b.selection_merge(merge);
            self.b.switch(
                load_bits,
                none,
                &[(8, l8), (16, l16), (32, l32), (64, l32), (96, l32), (128, l32)],
            );
            self.b.label(l8);
            let v8_raw = self.phys_load_u8(elem_va);
            let v8 = self.b.emit_res(OP_U_CONVERT, u32_ty, &[v8_raw]);
            let l8_end = self.b.current_label();
            self.b.branch(merge);

            self.b.label(l16);
            let v16_raw = self.load_data_half(elem_va);
            let v16 = self.b.emit_res(OP_U_CONVERT, u32_ty, &[v16_raw]);
            let l16_end = self.b.current_label();
            self.b.branch(merge);

            self.b.label(l32);
            // Rebase `elem_va` once against the full element width (`bits / 8`), matching
            // `load_words`'s whole-element span check, then index the selected 32-bit word.
            let elem_bytes32 = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[bits, c3]);
            let elem_bytes64 = self.b.emit_res(OP_U_CONVERT, u64_ty, &[elem_bytes32]);
            let rebased_elem = self.title_va_bytes(elem_va, elem_bytes64);
            let word_idx = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[offset, c5]);
            let byte_off = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[word_idx, c2]);
            let byte_off64 = self.b.emit_res(OP_U_CONVERT, u64_ty, &[byte_off]);
            let word_va = self.b.emit_res(OP_I_ADD, u64_ty, &[rebased_elem, byte_off64]);
            let v32 = self.load_data_scalar(word_va, u32_ty, 4);
            let l32_end = self.b.current_label();
            self.b.branch(merge);

            self.b.label(none);
            self.close_if(merge);
            self.b
                .phi(u32_ty, &[(v8, l8_end), (v16, l16_end), (v32, l32_end), (zero, none)])
        };

        let format = self.number_format(nfmt);
        let one = format.one;

        let [ival, float, norm_bits] = self.decode_field(word, offset, w, &format);
        let v = self.b.select(u32_ty, format.is_int, ival, float);
        let v = self.b.select(u32_ty, format.is_num, norm_bits, v);

        let is_w = self.b.emit_res(OP_I_EQUAL, bool_ty, &[ci, c3]);
        let missing = self.b.select(u32_ty, is_w, one, zero);
        let picked = self.b.select(u32_ty, in_count, v, missing);
        let const_val = self.b.select(u32_ty, is_one, one, zero);
        self.b.select(u32_ty, is_comp, picked, const_val)
    }

    fn typed_channel(&mut self, given: u32, w: u32, nfmt: u32, raw_half: Option<u32>) -> u32 {
        let u32_ty = self.b.ty_u32();
        let f32_ty = self.b.ty_f32();
        let bool_ty = self.b.ty_bool();
        for k in [0, 1, 4, 5, 10, 11, 31, 32] {
            self.b.const_u32(k);
        }
        let f = self.b.bitcast(f32_ty, given);
        let norm = self.norm_channel(f, w, nfmt);
        let float = self.float_channel(given, f, w, raw_half);
        let [uint, sint] = self.int_channel(given, w);
        let opts = [norm, norm, norm, norm, uint, sint, float];
        let mut raw = opts[6];
        for k in (0..6u32).rev() {
            let kc = self.b.const_u32(k);
            let is = self.b.emit_res(OP_I_EQUAL, bool_ty, &[nfmt, kc]);
            raw = self.b.select(u32_ty, is, opts[k as usize], raw);
        }
        raw
    }

    fn norm_channel(&mut self, f: u32, w: u32, nfmt: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let f32_ty = self.b.ty_f32();
        let bool_ty = self.b.ty_bool();
        let c1 = self.b.const_u32(1);
        let (umax, smax) = self.norm_maxima(w);
        let z = self.b.const_f32(0.0);
        let m1 = self.b.const_f32(-1.0);
        // USCALED stores as UNORM and SSCALED as SNORM: the odd number formats below 4 are signed.
        // Measured on RDNA2 (GFX1036, 16_USCALED and 16_SSCALED) and on an RX 9070 XT.
        let odd = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[nfmt, c1]);
        let signed_norm = self.b.emit_res(OP_I_EQUAL, bool_ty, &[odd, c1]);
        let bound = self.b.select(f32_ty, signed_norm, m1, z);
        let scale = self.b.select(f32_ty, signed_norm, smax, umax);
        self.norm_store(f, bound, scale)
    }

    fn float_channel(&mut self, given: u32, f: u32, w: u32, raw_half: Option<u32>) -> u32 {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let [c0, c1, c4, c5, c10, c11, c31, c32] = [0, 1, 4, 5, 10, 11, 31, 32].map(|k| self.b.const_u32(k));
        // A narrow FLOAT channel rounds toward zero (`v_cvt_pkrtz_f16_f32`) and keeps a NaN's sign and high payload bits, at least 1 (RDNA2, RX 9070 XT);
        // packed 10/11-bit channels have no sign: a negative value, -0 and -Inf included, stores as 0.
        let rtz = self.half_bits_toward_zero(f);
        let nan = self.b.emit_res(OP_IS_NAN, bool_ty, &[f]);
        let c23 = self.b.const_u32(23);
        let mantissa = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[given, c0, c23]);
        let nan_of = |ctx: &mut Self, keep: u32, exponent: u32| {
            let at = ctx.b.const_u32(23 - keep);
            let high = ctx.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[mantissa, at]);
            let payload = ctx.b.glsl(u32_ty, GLSL_U_MAX, &[high, c1]);
            let exponent = ctx.b.const_u32(exponent);
            ctx.b.emit_res(OP_BITWISE_OR, u32_ty, &[exponent, payload])
        };
        let half = {
            let c16 = self.b.const_u32(16);
            let sign_bit = self.b.const_u32(0x8000);
            let high = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[given, c16]);
            let sign = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[high, sign_bit]);
            let quiet = nan_of(self, 10, 0x7c00);
            let kept = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[sign, quiet]);
            self.b.select(u32_ty, nan, kept, rtz)
        };
        let small = {
            let is11 = self.b.emit_res(OP_I_EQUAL, bool_ty, &[w, c11]);
            let is10 = self.b.emit_res(OP_I_EQUAL, bool_ty, &[w, c10]);
            let s11 = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[rtz, c4]);
            let s10 = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[rtz, c5]);
            let n11 = nan_of(self, 6, 0x7c0);
            let n10 = nan_of(self, 5, 0x3e0);
            let s11 = self.b.select(u32_ty, nan, n11, s11);
            let s10 = self.b.select(u32_ty, nan, n10, s10);
            let packed = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[is10, is11]);
            let negative = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[given, c31]);
            let negative = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[negative, c0]);
            let not_nan = self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[nan]);
            let negative = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[negative, not_nan]);
            let to_zero = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[packed, negative]);
            let a = self.b.select(u32_ty, is10, s10, half);
            let a = self.b.select(u32_ty, is11, s11, a);
            self.b.select(u32_ty, to_zero, c0, a)
        };
        let is32 = self.b.emit_res(OP_I_EQUAL, bool_ty, &[w, c32]);
        let narrow = if let Some(raw) = raw_half {
            let c16 = self.b.const_u32(16);
            let is16 = self.b.emit_res(OP_I_EQUAL, bool_ty, &[w, c16]);
            self.b.select(u32_ty, is16, raw, small)
        } else {
            small
        };
        self.b.select(u32_ty, is32, given, narrow)
    }

    fn int_channel(&mut self, given: u32, w: u32) -> [u32; 2] {
        let u32_ty = self.b.ty_u32();
        let zero = self.b.const_u32(0);
        let c1 = self.b.const_u32(1);
        let ones = self.b.const_u32(u32::MAX);
        let umax = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[ones, zero, w]);
        let uint = self.b.glsl(u32_ty, GLSL_U_MIN, &[given, umax]);
        let smax = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[umax, c1]);
        let smin = self.b.emit_res(OP_NOT, u32_ty, &[smax]);
        let sint = self.b.glsl(u32_ty, GLSL_S_CLAMP, &[given, smin, smax]);
        [uint, sint]
    }

    fn short_formatted_store(
        &mut self,
        elem_va: u32,
        w3: u32,
        static_fmt: Option<u8>,
        vals: &[u32],
        raw_halves: Option<[u32; 4]>,
    ) {
        let u32_ty = self.b.ty_u32();
        let f32_ty = self.b.ty_f32();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let c4 = self.b.const_u32(4);
        let c5 = self.b.const_u32(5);
        let c31 = self.b.const_u32(31);
        let c32 = self.b.const_u32(32);
        let c64 = self.b.const_u32(64);
        let (entry, widths) = self.format_widths(w3, static_fmt);
        let [_, _, bits] = self.width_sums(widths);
        let dvars: [u32; 4] = std::array::from_fn(|c| {
            let whole = vals.get(c).copied().unwrap_or(zero);
            self.b.temp_var(u32_ty, whole)
        });
        let narrow = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[widths[0], c32]);
        let end = self.open_if(narrow);
        let nfmt = self.entry_field(entry, 24, 3);
        let raws: Vec<u32> = vals.iter().map(|_| self.b.temp_var(u32_ty, zero)).collect();
        let least = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[nfmt, c4]);
        let most = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[c5, nfmt]);
        let ints = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[least, most]);
        let kinds = self.open_if_else(ints);
        let signed = self.b.emit_res(OP_I_EQUAL, bool_ty, &[nfmt, c5]);
        for (c, &given) in vals.iter().enumerate() {
            let [uint, sint] = self.int_channel(given, widths[c]);
            let raw = self.b.select(u32_ty, signed, sint, uint);
            self.b.store(raws[c], raw);
        }
        self.open_else(kinds);
        let floats = self.open_if_else(least);
        for (c, &given) in vals.iter().enumerate() {
            let f = self.b.bitcast(f32_ty, given);
            let raw = self.float_channel(given, f, widths[c], raw_halves.map(|halves| halves[c]));
            self.b.store(raws[c], raw);
        }
        self.open_else(floats);
        for (c, &given) in vals.iter().enumerate() {
            let f = self.b.bitcast(f32_ty, given);
            let raw = self.norm_channel(f, widths[c], nfmt);
            self.b.store(raws[c], raw);
        }
        self.close_if(floats[1]);
        self.close_if(kinds[1]);
        let raws: Vec<u32> = raws.iter().map(|&raw| self.b.load(u32_ty, raw)).collect();
        let (mut packed, mut offset, mut first_pair) = (zero, zero, zero);
        for (c, &w) in widths.iter().enumerate().take(if vals.len() > 2 { 4 } else { vals.len() }) {
            let raw = raws.get(c).copied().unwrap_or(zero);
            let bit = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[offset, c31]);
            packed = self.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[packed, raw, bit, w]);
            offset = self.b.emit_res(OP_I_ADD, u32_ty, &[offset, w]);
            if c < 2 {
                first_pair = packed;
            }
        }
        let second_pair = if vals.len() > 2 { packed } else { zero };
        let four_halves = self.b.emit_res(OP_I_EQUAL, bool_ty, &[bits, c64]);
        let lo = self.b.select(u32_ty, four_halves, first_pair, packed);
        self.b.store(dvars[0], lo);
        self.b.store(dvars[1], second_pair);
        self.close_if(end);
        self.store_packed(elem_va, bits, dvars);
    }

    fn store_packed(&mut self, elem_va: u32, bits: u32, dvars: [u32; 4]) {
        let u32_ty = self.b.ty_u32();
        let u8_ty = self.b.ty_u8();
        let u16_ty = self.b.ty_u16();
        let dw: Vec<u32> = dvars.iter().map(|&v| self.b.load(u32_ty, v)).collect();
        let (arms, none, merge) = self.switch_on_bits(bits);
        for (size, lbl) in arms {
            self.b.label(lbl);
            match size {
                8 => {
                    let b0 = self.b.emit_res(OP_U_CONVERT, u8_ty, &[dw[0]]);
                    self.phys_store_u8(elem_va, b0);
                }
                16 => {
                    let h0 = self.b.emit_res(OP_U_CONVERT, u16_ty, &[dw[0]]);
                    self.store_data(elem_va, &[h0], 2);
                }
                _ => self.store_data(elem_va, &dw[..size as usize / 32], 4),
            }
            self.b.branch(merge);
        }
        self.b.label(none);
        self.close_if(merge);
    }

    fn emit_formatted_store(
        &mut self,
        elem_va: u32,
        w3: u32,
        static_fmt: Option<u8>,
        vals: &[u32; 4],
        comps: usize,
        raw_halves: Option<[u32; 4]>,
    ) {
        if self.opts.target.short_stores {
            return self.short_formatted_store(elem_va, w3, static_fmt, &vals[..comps], raw_halves);
        }
        let u32_ty = self.b.ty_u32();
        self.b.ty_u8();
        self.b.ty_u16();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let (entry, widths) = self.format_widths(w3, static_fmt);
        let nfmt = self.entry_field(entry, 24, 3);
        let [_, _, bits] = self.width_sums(widths);
        let c0 = zero;
        let c5 = self.b.const_u32(5);
        let c31 = self.b.const_u32(31);
        let c32 = self.b.const_u32(32);
        let direct = self.opts.nvk_vectors() && static_fmt.is_none();
        let dvars = vals.map(|v| self.b.temp_var(u32_ty, if direct { v } else { zero }));
        let narrow = direct.then(|| {
            let pack = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[widths[0], c32]);
            self.open_if(pack)
        });
        let mut packed = zero;
        let mut first_pair = zero;
        let mut offset = c0;
        for c in 0..4usize {
            let w = widths[c];
            let given = if c < comps { vals[c] } else { zero };
            let raw = self.typed_channel(given, w, nfmt, raw_halves.map(|halves| halves[c]));
            let bit = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[offset, c31]);
            if direct {
                packed = self.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[packed, raw, bit, w]);
                if c == 1 {
                    first_pair = packed;
                }
            } else {
                let idx = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[offset, c5]);
                let has = self.b.emit_res(OP_U_GREATER_THAN, bool_ty, &[w, c0]);
                for (d, &dvar) in dvars.iter().enumerate() {
                    let dc = self.b.const_u32(d as u32);
                    let here = self.b.emit_res(OP_I_EQUAL, bool_ty, &[idx, dc]);
                    let here = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[here, has]);
                    let old = self.b.load(u32_ty, dvar);
                    let ins = self.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[old, raw, bit, w]);
                    let new = self.b.select(u32_ty, here, ins, old);
                    self.b.store(dvar, new);
                }
            }
            offset = self.b.emit_res(OP_I_ADD, u32_ty, &[offset, w]);
        }
        if let Some(end) = narrow {
            let c64 = self.b.const_u32(64);
            let four_halves = self.b.emit_res(OP_I_EQUAL, bool_ty, &[bits, c64]);
            let lo = self.b.select(u32_ty, four_halves, first_pair, packed);
            self.b.store(dvars[0], lo);
            self.b.store(dvars[1], packed);
            self.close_if(end);
        }
        self.store_packed(elem_va, bits, dvars);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_flat(
        &mut self,
        inst: &Instruction,
        name: &str,
        dst: Option<Operand>,
        addr: Option<Operand>,
        data: Option<Operand>,
        saddr: Option<Operand>,
        offset: i16,
        _lds: bool,
    ) -> Result<(), SpirvError> {
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();

        if inst.encoding == Encoding::Scratch || name.starts_with("scratch_") {
            let voff = match addr {
                Some(op) => self.read_op_u32(&op),
                None => self.b.const_u32(0),
            };
            let soff = match saddr {
                Some(Operand::Scalar { code, .. }) if code != NULL && code != 127 => {
                    self.read_sgpr(code)
                }
                _ => self.b.const_u32(0),
            };
            let imm = self.b.const_u32(i32::from(offset) as u32);
            let a1 = self.b.emit_res(OP_I_ADD, u32_ty, &[voff, soff]);
            let byte_off = self.b.emit_res(OP_I_ADD, u32_ty, &[a1, imm]);

            if name.contains("_store_") {
                if let Some(Operand::Vector { reg, dwords }) = data {
                    let count = mem_dword_count(name, dwords);
                    for k in 0..count {
                        let k_off = self.b.const_u32(u32::from(k) * 4);
                        let off_k = self.b.emit_res(OP_I_ADD, u32_ty, &[byte_off, k_off]);
                        let val = self.read_vgpr(reg.saturating_add(k));
                        self.emit_guarded(|ctx| {
                            let ptr = ctx.scratch_elem_ptr(off_k);
                            ctx.b.store(ptr, val);
                        });
                    }
                }
            } else if let Some(Operand::Vector { reg, dwords }) = dst {
                let count = mem_dword_count(name, dwords);
                for k in 0..count {
                    let k_off = self.b.const_u32(u32::from(k) * 4);
                    let off_k = self.b.emit_res(OP_I_ADD, u32_ty, &[byte_off, k_off]);
                    let ptr = self.scratch_elem_ptr(off_k);
                    let val = self.b.load(u32_ty, ptr);
                    self.write_vgpr(reg.saturating_add(k), val);
                }
            }
            return Ok(());
        }

        let base_va = match saddr {
            Some(Operand::Scalar { code, .. }) if code != NULL && code != 127 => {
                let s64 = self.read_sgpr64(code);
                let voff32 = match addr {
                    Some(op) => self.read_op_u32(&op),
                    None => self.b.const_u32(0),
                };
                let voff64 = self.b.emit_res(OP_U_CONVERT, u64_ty, &[voff32]);
                self.b.emit_res(OP_I_ADD, u64_ty, &[s64, voff64])
            }
            _ => {
                match addr {
                    Some(op) => self.read_op_u64(&op),
                    None => self.b.const_u64(0),
                }
            }
        };
        let imm64 = self.b.const_u64(i64::from(offset) as u64);
        let elem_va = self.b.emit_res(OP_I_ADD, u64_ty, &[base_va, imm64]);
        let active = self.exec_active();

        if name.contains("_atomic_") {
            let data_reg = match data {
                Some(Operand::Vector { reg, .. }) => reg,
                _ => 0,
            };
            let dst_reg = match dst {
                Some(Operand::Vector { reg, .. }) => Some(reg),
                _ => None,
            };
            self.lower_flat_atomic(name, active, elem_va, data_reg, dst_reg)?;
        } else if name.contains("_store_") {
            if let Some(Operand::Vector { reg, dwords }) = data {
                self.lower_phys_store_guarded(name, active, elem_va, reg, dwords, None)?;
            }
        } else if let Some(Operand::Vector { reg, dwords }) = dst {
            self.lower_phys_load_guarded(name, active, elem_va, reg, dwords, None)?;
        }
        Ok(())
    }

    fn lower_phys_load_guarded(
        &mut self,
        name: &str,
        cond: u32,
        elem_va: u32,
        dst_reg: u8,
        dwords: u8,
        ranges: Option<(Bounds, &[u64])>,
    ) -> Result<(), SpirvError> {
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let zero = self.b.const_u32(0);

        let count = mem_dword_count(name, dwords) as usize;
        let loaded_vals: Vec<u32> = if self.reads_cannot_fault() && !self.byte_addressed_data() {
            self.phys_load_selected(name, cond, elem_va, count, ranges)
        } else {
            let merge_lbl = self.b.alloc_id();
            if ranges.is_some_and(|(_, ends)| ends.len() > 1) {
                let whole = self.guard(cond, ranges, count - 1);
                let wide_lbl = self.b.alloc_id();
                let parts_lbl = self.b.alloc_id();
                self.b.selection_merge(merge_lbl);
                self.b.branch_cond(whole, wide_lbl, parts_lbl);
                self.b.label(wide_lbl);
                self.invalidate_cache();
                let wide_vals = self.load_data_words(elem_va, count);
                let wide_end = self.b.current_label();
                self.open_else([parts_lbl, merge_lbl]);
                let first = self.guard(cond, ranges, 0);
                let parts_entry = self.b.current_label();
                let parts_done = self.open_if(first);
                let mut in_vals = Vec::with_capacity(count);
                for k in 0..count {
                    let off = self.b.const_u64(k as u64 * 4);
                    let va = self.b.emit_res(OP_I_ADD, u64_ty, &[elem_va, off]);
                    if k == 0 {
                        in_vals.push(self.load_data_word(va));
                        continue;
                    }
                    let fits = self.guard(cond, ranges, k);
                    let before_k = self.b.current_label();
                    let then_lbl = self.b.alloc_id();
                    let next_lbl = self.b.alloc_id();
                    self.b.selection_merge(next_lbl);
                    self.b.branch_cond(fits, then_lbl, next_lbl);
                    self.b.label(then_lbl);
                    let v = self.load_data_word(va);
                    let then_end = self.b.current_label();
                    self.b.branch(next_lbl);
                    self.b.label(next_lbl);
                    in_vals.push(self.b.phi(u32_ty, &[(v, then_end), (zero, before_k)]));
                }
                let in_end = self.b.current_label();
                self.b.branch(parts_done);
                self.b.label(parts_done);
                let parts_vals: Vec<u32> = in_vals
                    .into_iter()
                    .map(|iv| self.b.phi(u32_ty, &[(iv, in_end), (zero, parts_entry)]))
                    .collect();
                self.close_if(merge_lbl);
                wide_vals
                    .into_iter()
                    .zip(parts_vals)
                    .map(|(wv, pv)| self.b.phi(u32_ty, &[(wv, wide_end), (pv, parts_done)]))
                    .collect()
            } else {
                let first = self.guard(cond, ranges, 0);
                let before_lbl = self.b.current_label();
                let then_lbl = self.b.alloc_id();
                self.b.selection_merge(merge_lbl);
                self.b.branch_cond(first, then_lbl, merge_lbl);
                self.b.label(then_lbl);
                self.invalidate_cache();
                let then_vals = self.load_sized(name, elem_va, count);
                let then_end = self.b.current_label();
                self.close_if(merge_lbl);
                let mut loaded: Vec<u32> = then_vals
                    .into_iter()
                    .map(|tv| self.b.phi(u32_ty, &[(tv, then_end), (zero, before_lbl)]))
                    .collect();
                loaded.resize(count, zero);
                loaded
            }
        };

        self.keep_loaded(name, dst_reg, loaded_vals);
        Ok(())
    }

    fn keep_loaded(&mut self, name: &str, dst_reg: u8, loaded_vals: Vec<u32>) {
        let u32_ty = self.b.ty_u32();
        if name.contains("_d16") {
            let is_d16_hi = name.ends_with("_d16_hi");
            let v = loaded_vals[0];
            let old = self.read_vgpr(dst_reg);
            let m16 = self.b.const_u32(0xFFFF);
            let c16 = self.b.const_u32(16);
            let v16 = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[v, m16]);
            let packed = if is_d16_hi {
                let old_lo = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[old, m16]);
                let hi = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[v16, c16]);
                self.b.emit_res(OP_BITWISE_OR, u32_ty, &[old_lo, hi])
            } else {
                let mask_hi = self.b.const_u32(0xFFFF_0000);
                let old_hi = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[old, mask_hi]);
                self.b.emit_res(OP_BITWISE_OR, u32_ty, &[old_hi, v16])
            };
            self.write_vgpr(dst_reg, packed);
        } else {
            self.write_vgprs(dst_reg, loaded_vals);
        }
    }

    /// The words `lower_phys_load_guarded` loads, read whatever the guard says and kept where it
    /// holds: zero elsewhere, as the branches leave them.
    fn phys_load_selected(
        &mut self,
        name: &str,
        cond: u32,
        elem_va: u32,
        count: usize,
        ranges: Option<(Bounds, &[u64])>,
    ) -> Vec<u32> {
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        // a word not kept is read at title address 0, the arena's start, aligned for every size:
        // never at an address the title did not give in range, or under a lane that is off
        let nowhere = self.b.const_u64(0);
        if let Some((bounds, ends)) = ranges
            && ends.len() > 1
        {
            let kept = self.guards(cond, bounds, ends);
            if self.opts.target.nvidia_shapes {
                // one load: its arena check covers the whole element, so it is the redirect too
                let elem_va = self.b.select(u64_ty, kept[0], elem_va, nowhere);
                let words = self.load_words(elem_va, count, false);
                return words.into_iter().zip(kept).map(|(word, kept)| self.b.select(u32_ty, kept, word, zero)).collect();
            }
            let whole = kept[count - 1];
            // The ends increase by four, so a word that fits implies all earlier words fit.
            let bytes = self.b.const_u64(4 * count as u64);
            let (_, size) = self.arena_and_size();
            let last = self.b.emit_res(OP_I_SUB, u64_ty, &[size, bytes]);
            let crosses = self.b.emit_res(OP_U_GREATER_THAN, bool_ty, &[elem_va, last]);
            let redirect = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[whole, crosses]);
            let elem_va = self.b.select(u64_ty, redirect, nowhere, elem_va);
            return (0..count)
                .map(|k| {
                    let at = if k == 0 {
                        elem_va
                    } else {
                        let off = self.b.const_u64(4 * k as u64);
                        self.b.emit_res(OP_I_ADD, u64_ty, &[elem_va, off])
                    };
                    let at = self.b.select(u64_ty, kept[k], at, nowhere);
                    let word = self.load_data_word(at);
                    self.b.select(u32_ty, kept[k], word, zero)
                })
                .collect();
        }
        let first = self.guard(cond, ranges, 0);
        let elem_va = self.b.select(u64_ty, first, elem_va, nowhere);
        let words = self.load_sized(name, elem_va, count);
        words.into_iter().map(|word| self.b.select(u32_ty, first, word, zero)).collect()
    }

    fn data_aligned(&mut self, addr: u32, width: u32) -> u32 {
        let ty = self.b.ty_u32();
        let low = self.b.emit_res(OP_U_CONVERT, ty, &[addr]);
        let mask = self.b.const_u32(width - 1);
        let rest = self.b.emit_res(OP_BITWISE_AND, ty, &[low, mask]);
        let zero = self.b.const_u32(0);
        let flag = self.b.ty_bool();
        self.b.emit_res(OP_I_EQUAL, flag, &[rest, zero])
    }

    fn store_data(&mut self, addr: u32, vals: &[u32], width: u32) {
        let native = |ctx: &mut Self| {
            if width == 2 {
                ctx.phys_store_u16(addr, vals[0]);
            } else {
                ctx.store_words(addr, vals);
            }
        };
        if !self.byte_addressed_data() || self.b.alignment(addr) >= width {
            return native(self);
        }
        let aligned = self.data_aligned(addr, width);
        self.either(aligned, native, |ctx| ctx.store_data_bytes(addr, vals, width));
    }

    fn nvk_block_range(&mut self, addr: u32, enabled: &[u32]) -> Vec<u32> {
        let flag = self.b.ty_bool();
        let word = self.b.ty_u32();
        let wide = self.b.ty_u64();
        let full = enabled[enabled.len() - 1];
        let last = self.b.const_u64((1u64 << 37) - 4 * enabled.len() as u64);
        let all = self.b.emit_res(OP_U_LESS_THAN_EQUAL, flag, &[addr, last]);
        if self.b.alignment(addr) >= 4 * enabled.len() as u32 || enabled.iter().all(|&v| v == full) {
            return enabled.iter().map(|&live| self.b.emit_res(OP_LOGICAL_AND, flag, &[live, all])).collect();
        }
        let shift = self.b.const_u64(32);
        let high = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, wide, &[addr, shift]);
        let high = self.b.emit_res(OP_U_CONVERT, word, &[high]);
        let low = self.b.emit_res(OP_U_CONVERT, word, &[addr]);
        let page = self.b.const_u32(31);
        let tail = self.b.emit_res(OP_I_EQUAL, flag, &[high, page]);
        let partial = self.b.emit_res(OP_LOGICAL_NOT, flag, &[full]);
        let tail = self.b.emit_res(OP_LOGICAL_AND, flag, &[partial, tail]);
        enabled.iter().enumerate().map(|(i, &live)| {
            let fits = if i + 1 == enabled.len() {
                all
            } else {
                let end = self.b.const_u32(0u32.wrapping_sub(4 * (i as u32 + 1)));
                let in_tail = self.b.emit_res(OP_U_LESS_THAN_EQUAL, flag, &[low, end]);
                let in_tail = self.b.emit_res(OP_LOGICAL_AND, flag, &[tail, in_tail]);
                self.b.emit_res(OP_LOGICAL_OR, flag, &[all, in_tail])
            };
            self.b.emit_res(OP_LOGICAL_AND, flag, &[live, fits])
        }).collect()
    }

    fn nvk_store_block(&mut self, addr: u32, values: &[u32], enabled: &[u32]) {
        let u32_ty = self.b.ty_u32();
        let fits = self.nvk_block_range(addr, enabled);
        let stores: Vec<_> = values.iter().enumerate().map(|(k, &value)| {
            (self.word_address(addr, k), value, fits[k])
        }).collect();
        let store = |ctx: &mut Self, aligned: bool| {
            for &(at, value, live) in &stores {
                let end = ctx.open_if(live);
                if aligned {
                    let ptr = ctx.card_ptr(at, u32_ty, 4);
                    ctx.b.store_aligned(ptr, value, 4);
                } else {
                    let byte = ctx.b.ty_u8();
                    let packed = ctx.b.ty_vec(byte, 4);
                    let ptr = ctx.card_ptr(at, packed, 1);
                    let data = ctx.b.bitcast(packed, value);
                    ctx.b.store_aligned(ptr, data, 1);
                }
                ctx.close_if(end);
            }
        };
        if self.b.alignment(addr) >= 4 {
            store(self, true);
        } else {
            let aligned = self.data_aligned(addr, 4);
            self.either(aligned, |ctx| store(ctx, true), |ctx| store(ctx, false));
        }
    }

    fn lower_phys_store_guarded(
        &mut self,
        name: &str,
        cond: u32,
        elem_va: u32,
        src_reg: u8,
        dwords: u8,
        ranges: Option<(Bounds, &[u64])>,
    ) -> Result<(), SpirvError> {
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let u8_ty = self.b.ty_u8();
        let u16_ty = self.b.ty_u16();

        let count = mem_dword_count(name, dwords) as usize;
        let vals = self.read_vgprs(src_reg, count);

        if self.opts.target.nvk_blocks && self.opts.nvk_ir() && self.byte_addressed_data()
            && !self.coherent && name.starts_with("buffer_store_dword") && (2..=4).contains(&count)
            && let Some((bounds, ends)) = ranges
        {
            let enabled = self.guards(cond, bounds, ends);
            self.nvk_store_block(elem_va, &vals, &enabled);
            return Ok(());
        }

        let merge_lbl = self.b.alloc_id();
        if ranges.is_some_and(|(_, ends)| ends.len() > 1) {
            let whole = self.guard(cond, ranges, count - 1);
            let wide_lbl = self.b.alloc_id();
            let parts_lbl = self.b.alloc_id();
            self.b.selection_merge(merge_lbl);
            self.b.branch_cond(whole, wide_lbl, parts_lbl);
            self.b.label(wide_lbl);
            self.invalidate_cache();
            self.store_data(elem_va, &vals, 4);
            self.open_else([parts_lbl, merge_lbl]);
            let first = self.guard(cond, ranges, 0);
            let parts_done = self.open_if(first);
            for (k, &v) in vals.iter().enumerate() {
                let off = self.b.const_u64(k as u64 * 4);
                let va = self.b.emit_res(OP_I_ADD, u64_ty, &[elem_va, off]);
                if k == 0 {
                    self.store_data(va, &[v], 4);
                    continue;
                }
                let fits = self.guard(cond, ranges, k);
                let then_lbl = self.b.alloc_id();
                let next_lbl = self.b.alloc_id();
                self.b.selection_merge(next_lbl);
                self.b.branch_cond(fits, then_lbl, next_lbl);
                self.b.label(then_lbl);
                self.store_data(va, &[v], 4);
                self.b.branch(next_lbl);
                self.b.label(next_lbl);
            }
            self.b.branch(parts_done);
            self.b.label(parts_done);
            self.b.branch(merge_lbl);
        } else {
            let first = self.guard(cond, ranges, 0);
            let then_lbl = self.b.alloc_id();
            self.b.selection_merge(merge_lbl);
            self.b.branch_cond(first, then_lbl, merge_lbl);
            self.b.label(then_lbl);
            self.invalidate_cache();
            if name.contains("_byte_d16_hi") {
                let c16 = self.b.const_u32(16);
                let sh = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[vals[0], c16]);
                let b0 = self.b.emit_res(OP_U_CONVERT, u8_ty, &[sh]);
                self.phys_store_u8(elem_va, b0);
            } else if name.contains("_byte") {
                let b0 = self.b.emit_res(OP_U_CONVERT, u8_ty, &[vals[0]]);
                self.phys_store_u8(elem_va, b0);
            } else if name.contains("_short_d16_hi") {
                let c16 = self.b.const_u32(16);
                let sh = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[vals[0], c16]);
                let h0 = self.b.emit_res(OP_U_CONVERT, u16_ty, &[sh]);
                self.store_data(elem_va, &[h0], 2);
            } else if name.contains("_short") {
                let h0 = self.b.emit_res(OP_U_CONVERT, u16_ty, &[vals[0]]);
                self.store_data(elem_va, &[h0], 2);
            } else {
                self.store_data(elem_va, &vals, 4);
            }
            self.b.branch(merge_lbl);
        }
        self.b.label(merge_lbl);
        self.invalidate_cache();
        Ok(())
    }

    fn lower_flat_atomic(
        &mut self,
        name: &str,
        cond: u32,
        elem_va: u32,
        data_reg: u8,
        dst_reg: Option<u8>,
    ) -> Result<(), SpirvError> {
        self.lower_atomic_at(name, cond, data_reg, dst_reg, |ctx, ty, bytes| ctx.phys_ptr(elem_va, ty, bytes))
    }

    fn lower_atomic_at(
        &mut self,
        name: &str,
        cond: u32,
        data_reg: u8,
        dst_reg: Option<u8>,
        pointer: impl FnOnce(&mut Self, u32, u32) -> u32,
    ) -> Result<(), SpirvError> {
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let zero32 = self.b.const_u32(0);
        let zero64 = self.b.const_u64(0);
        let is_64 = name.ends_with("_x2");
        let is_cmpswap = name.contains("cmpswap");
        let is_f32 = name.contains("_f32") || name.contains("fmin") || name.contains("fmax") || name.contains("fadd");

        let scope = self.b.const_u32(SCOPE_DEVICE);
        let sem = self.b.const_u32(MEM_SEM_NONE);

        let (ty, zero, regs, bytes) = if is_64 { (u64_ty, zero64, 2, 8) } else { (u32_ty, zero32, 1, 4) };
        if is_64 {
            self.b.add_capability(CAP_INT64_ATOMICS);
        }
        let operand = |ctx: &mut Self, at: u8| {
            let lo = ctx.read_vgpr(data_reg.saturating_add(at));
            if !is_64 {
                return lo;
            }
            let hi = ctx.read_vgpr(data_reg.saturating_add(at + 1));
            ctx.pack_u64(lo, hi)
        };
        let val0 = operand(self, 0);
        let cmp0 = if is_cmpswap { operand(self, regs) } else { zero };
        let res_var = is_64.then(|| self.b.temp_var(u64_ty, zero64));
        let before_lbl = self.b.current_label();
        let merge_lbl = self.open_if(cond);

        let ptr = pointer(self, ty, bytes);
        let old = if is_cmpswap {
            self.b.emit_res(OP_ATOMIC_COMPARE_EXCHANGE, ty, &[ptr, scope, sem, sem, val0, cmp0])
        } else if !is_64 && is_f32 {
            self.emit_cas_float_atomic(ptr, scope, sem, name, val0)
        } else if !is_64 && (name.contains("_inc") || name.contains("_dec")) {
            self.emit_cas_inc_dec_atomic(ptr, scope, sem, name.contains("_inc"), val0)
        } else {
            let op = atomic_op_from_name(name);
            self.b.emit_res(op, ty, &[ptr, scope, sem, val0])
        };
        if let Some(var) = res_var {
            self.b.store(var, old);
        }
        let then_end = self.b.current_label();
        self.close_if(merge_lbl);

        let Some(dreg) = dst_reg else {
            return Ok(());
        };
        match res_var {
            Some(var) => {
                let res = self.b.load(u64_ty, var);
                let (lo, hi) = self.unpack_u64(res);
                self.write_vgpr(dreg, lo);
                self.write_vgpr(dreg.saturating_add(1), hi);
            }
            None => {
                let res = self.b.phi(u32_ty, &[(old, then_end), (zero32, before_lbl)]);
                self.write_vgpr(dreg, res);
            }
        }
        Ok(())
    }

    fn emit_cas_float_atomic(&mut self, ptr: u32, scope: u32, sem: u32, name: &str, arg_u32: u32) -> u32 {
        let (u32_ty, f32_ty, _) = (self.b.ty_u32(), self.b.ty_f32(), self.b.ty_bool());
        let arg_f = self.b.bitcast(f32_ty, arg_u32);
        let init = self.b.load_aligned(u32_ty, ptr, 4);
        let old = self.cas_loop([ptr, scope, sem], init, |ctx, expected| {
            let exp_f = ctx.b.bitcast(f32_ty, expected);
            let next_f = ctx.float_atomic_op(name, exp_f, arg_f);
            ctx.b.bitcast(u32_ty, next_f)
        });
        self.invalidate_cache();
        old
    }

    fn emit_cas_inc_dec_atomic(&mut self, ptr: u32, scope: u32, sem: u32, is_inc: bool, bound: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let one = self.b.const_u32(1);
        let init = self.b.load_aligned(u32_ty, ptr, 4);
        let old = self.cas_loop([ptr, scope, sem], init, |ctx, expected| {
            if is_inc {
                let wrap = ctx.b.emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[expected, bound]);
                let plus1 = ctx.b.emit_res(OP_I_ADD, u32_ty, &[expected, one]);
                ctx.b.select(u32_ty, wrap, zero, plus1)
            } else {
                let eq0 = ctx.b.emit_res(OP_I_EQUAL, bool_ty, &[expected, zero]);
                let gt = ctx.b.emit_res(OP_U_GREATER_THAN, bool_ty, &[expected, bound]);
                let wrap = ctx.b.emit_res(OP_LOGICAL_OR, bool_ty, &[eq0, gt]);
                let minus1 = ctx.b.emit_res(OP_I_SUB, u32_ty, &[expected, one]);
                ctx.b.select(u32_ty, wrap, bound, minus1)
            }
        });
        self.invalidate_cache();
        old
    }

    fn cas_loop(&mut self, [ptr, scope, sem]: [u32; 3], init: u32, next: impl FnOnce(&mut Self, u32) -> u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let cur_var = self.b.local_var(u32_ty);
        self.b.store(cur_var, init);
        let (hdr, body, cont, merge) = (self.b.alloc_id(), self.b.alloc_id(), self.b.alloc_id(), self.b.alloc_id());
        self.b.branch(hdr);
        self.b.label(hdr);
        self.b.loop_merge(merge, cont);
        self.b.branch(body);
        self.b.label(body);
        let expected = self.b.load(u32_ty, cur_var);
        let next = next(self, expected);
        let actual = self.b.emit_res(OP_ATOMIC_COMPARE_EXCHANGE, u32_ty, &[ptr, scope, sem, sem, next, expected]);
        self.b.store(cur_var, actual);
        let ok = self.b.emit_res(OP_I_EQUAL, bool_ty, &[actual, expected]);
        self.b.branch_cond(ok, merge, cont);
        self.b.label(cont);
        self.b.branch(hdr);
        self.b.label(merge);
        self.b.load(u32_ty, cur_var)
    }

    fn float_atomic_op(&mut self, name: &str, current: u32, arg: u32) -> u32 {
        let f32_ty = self.b.ty_f32();
        if name.contains("min") {
            self.b.glsl(f32_ty, GLSL_N_MIN, &[current, arg])
        } else if name.contains("max") {
            self.b.glsl(f32_ty, GLSL_N_MAX, &[current, arg])
        } else {
            self.b.emit_res(OP_F_ADD, f32_ty, &[current, arg])
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_ds(
        &mut self,
        inst: &Instruction,
        name: &str,
        dst: Option<Operand>,
        addr: Option<Operand>,
        data: &[Operand],
        offset0: u8,
        offset1: u8,
        gds: bool,
    ) -> Result<(), SpirvError> {
        let u32_ty = self.b.ty_u32();
        let zero = self.b.const_u32(0);

        if gds || name.starts_with("ds_gws") || name == "ds_ordered_count" {
            return Err(SpirvError::UnsupportedOpcode {
                offset: inst.offset,
                opcode: format!("{name} on GDS"),
            });
        }

        match name {
            "ds_nop" => return Ok(()),
            "ds_swizzle_b32" => {
                self.b.ty_bool();
                let val = addr.map_or(zero, |o| self.read_op_u32(&o));
                let pattern = u16::from(offset0) | (u16::from(offset1) << 8);
                let lane = self.hw_subgroup_local_id();
                let target_lane = if pattern & 0x8000 != 0 {
                    let c3 = self.b.const_u32(3);
                    let c1 = self.b.const_u32(1);
                    let q_mask = self.b.const_u32(0xFFFF_FFFC);
                    let q_base = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[lane, q_mask]);
                    let q_lane = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[lane, c3]);
                    let sh = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[q_lane, c1]);
                    let pat_c = self.b.const_u32(u32::from(pattern & 0xFF));
                    let sel = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[pat_c, sh]);
                    let nib = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[sel, c3]);
                    self.b.emit_res(OP_BITWISE_OR, u32_ty, &[q_base, nib])
                } else {
                    let and_m = self.b.const_u32(u32::from(pattern & 0x1F) | 0x20);
                    let or_m = self.b.const_u32(u32::from((pattern >> 5) & 0x1F));
                    let xor_m = self.b.const_u32(u32::from((pattern >> 10) & 0x1F));
                    let t1 = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[lane, and_m]);
                    let t2 = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[t1, or_m]);
                    self.b.emit_res(OP_BITWISE_XOR, u32_ty, &[t2, xor_m])
                };
                self.write_shuffled(val, target_lane, dst);
                return Ok(());
            }
            "ds_bpermute_b32" | "ds_permute_b32" => {
                // On GFX10.3 Wave64 both instructions operate independently within each 32-lane
                // half (`other = (lane & !31) | (((addr + off16) >> 2) & 31)`), so under
                // `Wave64::Paired` each half is already one hardware 32-lane subgroup.
                let bool_ty = self.b.ty_bool();
                let addr_v = addr.map_or(zero, |o| self.read_op_u32(&o));
                let val = data.first().map_or(zero, |o| self.read_op_u32(o));
                let c2 = self.b.const_u32(2);
                let mask = self.b.const_u32(31);
                let addr_v = if offset0 != 0 || offset1 != 0 {
                    let off = self.b.const_u32(u32::from(offset0) | u32::from(offset1) << 8);
                    self.b.emit_res(OP_I_ADD, u32_ty, &[addr_v, off])
                } else {
                    addr_v
                };
                let lane_raw = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[addr_v, c2]);
                let target_lane = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[lane_raw, mask]);
                let hw_wave64 = self.wave64 && !self.w64.active();
                if name == "ds_permute_b32" {
                    self.b.add_capability(CAP_GROUP_NON_UNIFORM);
                    self.b.add_capability(CAP_GROUP_NON_UNIFORM_SHUFFLE);
                    let hw_lane = self.hw_subgroup_local_id();
                    let own = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[hw_lane, mask]);
                    let target = if self.cfg.modifies_exec && !self.exec_all {
                        let on = self.exec_active();
                        let nowhere = self.b.const_u32(32);
                        self.b.select(u32_ty, on, target_lane, nowhere)
                    } else {
                        target_lane
                    };
                    let half = hw_wave64.then(|| {
                        let c32 = self.b.const_u32(32);
                        self.b.emit_res(OP_BITWISE_AND, u32_ty, &[hw_lane, c32])
                    });
                    let scope = self.b.const_u32(SCOPE_SUBGROUP);
                    let guard_mask = if self.opts.target.guarded_lane_shuffle
                        || !super::every_lane_on_host(self.opts)
                    {
                        self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
                        let uvec4_ty = self.b.ty_uvec4();
                        let yes = self.b.const_bool(true);
                        let ballot = self.b.emit_res(
                            OP_GROUP_NON_UNIFORM_BALLOT,
                            uvec4_ty,
                            &[scope, yes],
                        );
                        let lo = self.b.composite_extract(u32_ty, ballot, 0);
                        if let Some(half) = half {
                            let hi = self.b.composite_extract(u32_ty, ballot, 1);
                            let is_hi = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[half, zero]);
                            Some(self.b.select(u32_ty, is_hi, hi, lo))
                        } else {
                            Some(lo)
                        }
                    } else {
                        None
                    };
                    let mut res = zero;
                    for source in 0..32u32 {
                        let source_c = self.b.const_u32(source);
                        let source_hw = match half {
                            Some(half) => self.b.emit_res(OP_BITWISE_OR, u32_ty, &[half, source_c]),
                            None => source_c,
                        };
                        let (src_lane, src_live) = match guard_mask {
                            Some(word) => {
                                let bit = self.b.const_u32(1u32 << source);
                                let masked = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[word, bit]);
                                let live = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[masked, zero]);
                                let safe = self.b.select(u32_ty, live, source_hw, hw_lane);
                                (safe, Some(live))
                            }
                            None => (source_hw, None),
                        };
                        let to = self.b.emit_res(
                            OP_GROUP_NON_UNIFORM_SHUFFLE,
                            u32_ty,
                            &[scope, target, src_lane],
                        );
                        let sent = self.b.emit_res(
                            OP_GROUP_NON_UNIFORM_SHUFFLE,
                            u32_ty,
                            &[scope, val, src_lane],
                        );
                        let eq = self.b.emit_res(OP_I_EQUAL, bool_ty, &[to, own]);
                        let hit = match src_live {
                            Some(live) => self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[live, eq]),
                            None => eq,
                        };
                        res = self.b.select(u32_ty, hit, sent, res);
                    }
                    if let Some(Operand::Vector { reg, .. }) = dst {
                        self.write_vgpr(reg, res);
                    }
                    return Ok(());
                }
                let target_lane = if hw_wave64 {
                    let lane = self.hw_subgroup_local_id();
                    let half = self.b.const_u32(32);
                    let half = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[lane, half]);
                    self.b.emit_res(OP_BITWISE_OR, u32_ty, &[target_lane, half])
                } else {
                    target_lane
                };
                self.write_shuffled(val, target_lane, dst);
                return Ok(());
            }
            "ds_append" | "ds_consume" if self.w64.folded => {
                let at = u32::from(offset0) | u32::from(offset1) << 8;
                self.folded_append(name == "ds_append", at, dst);
                return Ok(());
            }
            "ds_append" | "ds_consume" => {
                let lo = self.read_sgpr(126);
                let mut lanes = self.b.emit_res(OP_BIT_COUNT, u32_ty, &[lo]);
                if self.wave64 {
                    let hi = self.read_sgpr(127);
                    let n_hi = self.b.emit_res(OP_BIT_COUNT, u32_ty, &[hi]);
                    lanes = self.b.emit_res(OP_I_ADD, u32_ty, &[lanes, n_hi]);
                }
                let at = self
                    .b
                    .const_u32(u32::from(offset0) | (u32::from(offset1) << 8));
                let op = if name == "ds_append" {
                    OP_ATOMIC_I_ADD
                } else {
                    OP_ATOMIC_I_SUB
                };
                if self.w64.active() {
                    let v = self.w64_ds_append_consume(op, at, lanes);
                    if let Some(Operand::Vector { reg, .. }) = dst {
                        self.write_vgpr(reg, v);
                    }
                    return Ok(());
                }
                self.b.add_capability(CAP_GROUP_NON_UNIFORM);
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
                let bool_ty = self.b.ty_bool();
                let result = self.b.temp_var(u32_ty, zero);
                let scope = self.b.const_u32(SCOPE_SUBGROUP);
                let wg = self.b.const_u32(SCOPE_WORKGROUP);
                let sem = self.b.const_u32(MEM_SEM_NONE);
                self.emit_guarded(|ctx| {
                    let elected = ctx
                        .b
                        .emit_res(OP_GROUP_NON_UNIFORM_ELECT, bool_ty, &[scope]);
                    let then_lbl = ctx.b.alloc_id();
                    let merge_lbl = ctx.b.alloc_id();
                    ctx.b.selection_merge(merge_lbl);
                    ctx.b.branch_cond(elected, then_lbl, merge_lbl);
                    ctx.b.label(then_lbl);
                    let old = ctx.lds_access(at, |ctx, ptr| ctx.b.emit_res(op, u32_ty, &[ptr, wg, sem, lanes]));
                    ctx.b.store(result, old);
                    ctx.b.branch(merge_lbl);
                    ctx.b.label(merge_lbl);
                    let mine = ctx.b.load(u32_ty, result);
                    let first = ctx
                        .b
                        .emit_res(OP_GROUP_NON_UNIFORM_BROADCAST_FIRST, u32_ty, &[scope, mine]);
                    ctx.b.store(result, first);
                });
                self.invalidate_cache();
                if let Some(Operand::Vector { reg, .. }) = dst {
                    let v = self.b.load(u32_ty, result);
                    self.write_vgpr(reg, v);
                }
                return Ok(());
            }
            _ => {}
        }

        // Synchronize virtual Wave64 halves before LDS hazards, before any SSA value is computed, so cooperative yields never span live SSA operands.
        if self.w64.plan.needs_lds_sync {
            if name.starts_with("ds_read") {
                if self.w64_lds_written {
                    self.w64_lds_sync();
                }
                self.w64_lds_read = true;
            } else if name.starts_with("ds_write") {
                if self.w64_lds_read || self.w64_lds_written && self.w64.lds_rewrites.contains(&inst.offset) {
                    self.w64_lds_sync();
                }
                self.w64_lds_written = true;
            } else {
                if self.w64_lds_written || self.w64_lds_read {
                    self.w64_lds_sync();
                }
                self.w64_lds_written = true;
                self.w64_lds_read = true;
            }
        }
        let base_addr = addr.map_or(zero, |o| self.read_op_u32(&o));
        if self.opts.null_window() {
            self.lds_var();
            self.lds_bounded = self.shared_fits(inst.offset, name, offset0, offset1);
            let base_addr = self.shared_address(inst.offset, name, base_addr);
            let done = self.guarded_shared(inst.offset, name, base_addr, dst, data, [offset0, offset1]);
            let result = if done { Ok(()) } else { self.lower_ds_words(name, base_addr, dst, data, offset0, offset1) };
            self.lds_bounded = false;
            return result;
        }
        self.lower_ds_words(name, base_addr, dst, data, offset0, offset1)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_ds_words(
        &mut self,
        name: &str,
        base_addr: u32,
        dst: Option<Operand>,
        data: &[Operand],
        offset0: u8,
        offset1: u8,
    ) -> Result<(), SpirvError> {
        let u32_ty = self.b.ty_u32();
        let zero = self.b.const_u32(0);
        let off16 = u32::from(offset0) | (u32::from(offset1) << 8);
        let is_pair = name.contains("2_b") || name.contains("2st64_");

        if is_pair {
            let stride: u32 = if name.contains("2st64_") {
                if name.ends_with("_b64") { 512 } else { 256 }
            } else if name.ends_with("_b64") {
                8
            } else {
                4
            };
            let off_a = self.b.const_u32(u32::from(offset0) * stride);
            let off_b = self.b.const_u32(u32::from(offset1) * stride);
            let addr_a = self.b.emit_res(OP_I_ADD, u32_ty, &[base_addr, off_a]);
            let addr_b = self.b.emit_res(OP_I_ADD, u32_ty, &[base_addr, off_b]);
            let elem_dwords: u8 = if name.ends_with("_b64") { 2 } else { 1 };

            if name.starts_with("ds_read") {
                if let Some(Operand::Vector { reg, .. }) = dst {
                    for (at, first) in [(addr_a, 0), (addr_b, elem_dwords)] {
                        for k in 0..elem_dwords {
                            let ko = self.b.const_u32(u32::from(k) * 4);
                            let ak = self.b.emit_res(OP_I_ADD, u32_ty, &[at, ko]);
                            let value = self.lds_load(ak);
                            self.write_vgpr(reg.saturating_add(first + k), value);
                        }
                    }
                }
            } else if name.starts_with("ds_write")
                && let (
                    Some(&Operand::Vector { reg: r0, .. }),
                    Some(&Operand::Vector { reg: r1, .. }),
                ) = (data.first(), data.get(1))
                {
                    let mut v0s = Vec::new();
                    let mut v1s = Vec::new();
                    for k in 0..elem_dwords {
                        v0s.push(self.read_vgpr(r0.saturating_add(k)));
                        v1s.push(self.read_vgpr(r1.saturating_add(k)));
                    }
                    self.emit_guarded(|ctx| {
                        for k in 0..elem_dwords {
                            let ko = ctx.b.const_u32(u32::from(k) * 4);
                            let aa = ctx.b.emit_res(OP_I_ADD, u32_ty, &[addr_a, ko]);
                            ctx.lds_access(aa, |ctx, pa| {
                                ctx.b.store(pa, v0s[k as usize]);
                                zero
                            });
                            let ab = ctx.b.emit_res(OP_I_ADD, u32_ty, &[addr_b, ko]);
                            ctx.lds_access(ab, |ctx, pb| {
                                ctx.b.store(pb, v1s[k as usize]);
                                zero
                            });
                        }
                    });
                }
            return Ok(());
        }

        let off_c = self.b.const_u32(off16);
        let eff_addr = self.b.emit_res(OP_I_ADD, u32_ty, &[base_addr, off_c]);

        if name.starts_with("ds_read") {
            let Some(Operand::Vector { reg, dwords }) = dst else {
                return Ok(());
            };
            let narrow = if name.contains("_u8") || name.contains("_i8") {
                Some((3, 8, name.contains("_i8")))
            } else if name.contains("_u16") || name.contains("_i16") {
                Some((2, 16, name.contains("_i16")))
            } else {
                None
            };
            if let Some((align, width, signed)) = narrow {
                let word = self.lds_load(eff_addr);
                let (sh, width) = self.lds_lane_shift(eff_addr, align, width);
                let op = if signed { OP_BITFIELD_S_EXTRACT } else { OP_BITFIELD_U_EXTRACT };
                let val = self.b.emit_res(op, u32_ty, &[word, sh, width]);
                self.write_ds_narrow(name, reg, val);
            } else {
                let count = mem_dword_count(name, dwords);
                for k in 0..count {
                    let ko = self.b.const_u32(u32::from(k) * 4);
                    let ak = self.b.emit_res(OP_I_ADD, u32_ty, &[eff_addr, ko]);
                    let val = self.lds_load(ak);
                    self.write_vgpr(reg.saturating_add(k), val);
                }
            }
        } else if name.starts_with("ds_write") {
            let Some(&Operand::Vector { reg, dwords }) = data.first() else {
                return Ok(());
            };
            let mut val = self.read_vgpr(reg);
            if name.ends_with("_d16_hi") {
                let c16 = self.b.const_u32(16);
                val = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[val, c16]);
            }
            let narrow = if name.contains("_b8") {
                let (sh, _) = self.lds_lane_shift(eff_addr, 3, 8);
                Some((sh, self.b.const_u32(0xFF)))
            } else if name.contains("_b16") {
                Some(self.lds_lane_shift(eff_addr, 2, 0xFFFF))
            } else {
                None
            };
            if let Some((sh, mask)) = narrow {
                let part = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[val, mask]);
                let shifted_val = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[part, sh]);
                let mask_hi = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[mask, sh]);
                let inv_mask = self.b.emit_res(OP_NOT, u32_ty, &[mask_hi]);
                let scope = self.b.const_u32(SCOPE_WORKGROUP);
                let sem = self.b.const_u32(MEM_SEM_NONE);
                self.emit_guarded(|ctx| {
                    ctx.lds_access(eff_addr, |ctx, ptr| {
                        let _ = ctx.b.emit_res(OP_ATOMIC_AND, u32_ty, &[ptr, scope, sem, inv_mask]);
                        ctx.b.emit_res(OP_ATOMIC_OR, u32_ty, &[ptr, scope, sem, shifted_val])
                    });
                });
            } else {
                let count = mem_dword_count(name, dwords);
                let vals = self.read_vgprs(reg, count as usize);
                self.emit_guarded(|ctx| {
                    for k in 0..count {
                        let ko = ctx.b.const_u32(u32::from(k) * 4);
                        let ak = ctx.b.emit_res(OP_I_ADD, u32_ty, &[eff_addr, ko]);
                        ctx.lds_access(ak, |ctx, ptr| {
                            ctx.b.store(ptr, vals[k as usize]);
                            zero
                        });
                    }
                });
            }
        } else {
            let val0 = data.first().map_or(zero, |o| self.read_op_u32(o));
            let val1 = data.get(1).map_or(zero, |o| self.read_op_u32(o));
            let res_var = self.b.result_var(u32_ty, zero);
            let scope = self.b.const_u32(SCOPE_WORKGROUP);
            let sem = self.b.const_u32(MEM_SEM_NONE);
            let is_cmpst = name.contains("cmpst");
            let is_wrxchg = name.contains("wrxchg");
            let is_f32 = name.ends_with("_f32");
            let compares = is_f32 && (name.contains("min") || name.contains("max"));
            let val0 = if compares { self.flush_f32_input(val0) } else { val0 };

            self.emit_guarded(|ctx| {
                let old = ctx.lds_access(eff_addr, |ctx, ptr| if is_cmpst {
                    ctx.b.emit_res(
                        OP_ATOMIC_COMPARE_EXCHANGE,
                        u32_ty,
                        &[ptr, scope, sem, sem, val1, val0],
                    )
                } else if is_wrxchg {
                    ctx.b.emit_res(OP_ATOMIC_EXCHANGE, u32_ty, &[ptr, scope, sem, val0])
                } else if is_f32 {
                    let (f32_ty, _) = (ctx.b.ty_f32(), ctx.b.ty_bool());
                    let arg_f = ctx.b.bitcast(f32_ty, val0);
                    let init = ctx.b.load(u32_ty, ptr);
                    ctx.cas_loop([ptr, scope, sem], init, |ctx, exp| {
                        let seen = if compares { ctx.flush_f32_input(exp) } else { exp };
                        let exp_f = ctx.b.bitcast(f32_ty, seen);
                        let nxt_f = ctx.float_atomic_op(name, exp_f, arg_f);
                        ctx.b.bitcast(u32_ty, nxt_f)
                    })
                } else {
                    let op = if name.contains("_min_i") || name.contains("_min_rtn_i") {
                        OP_ATOMIC_S_MIN
                    } else if name.contains("_min_u") || name.contains("_min_rtn_u") {
                        OP_ATOMIC_U_MIN
                    } else if name.contains("_max_i") || name.contains("_max_rtn_i") {
                        OP_ATOMIC_S_MAX
                    } else if name.contains("_max_u") || name.contains("_max_rtn_u") {
                        OP_ATOMIC_U_MAX
                    } else {
                        atomic_op_from_name(name)
                    };
                    ctx.b.emit_res(op, u32_ty, &[ptr, scope, sem, val0])
                });
                ctx.b.assign(res_var, old);
            });

            if let Some(Operand::Vector { reg, .. }) = dst {
                let res = self.b.reload(u32_ty, res_var);
                self.write_vgpr(reg, res);
            }
        }
        Ok(())
    }
}

impl LoweringCtx<'_> {
    pub(super) fn open_if(&mut self, cond: u32) -> u32 {
        let (then, end) = (self.b.alloc_id(), self.b.alloc_id());
        self.b.selection_merge(end);
        self.b.branch_cond(cond, then, end);
        self.b.label(then);
        self.invalidate_cache();
        end
    }

    fn open_if_else(&mut self, cond: u32) -> [u32; 2] {
        let (then, other, end) = (self.b.alloc_id(), self.b.alloc_id(), self.b.alloc_id());
        self.b.selection_merge(end);
        self.b.branch_cond(cond, then, other);
        self.b.label(then);
        self.invalidate_cache();
        [other, end]
    }

    fn open_else(&mut self, [other, end]: [u32; 2]) {
        self.b.branch(end);
        self.b.label(other);
        self.invalidate_cache();
    }

    pub(super) fn close_if(&mut self, end: u32) {
        self.b.branch(end);
        self.b.label(end);
        self.invalidate_cache();
    }

    fn either(&mut self, cond: u32, then: impl FnOnce(&mut Self), other: impl FnOnce(&mut Self)) {
        let (then_lbl, other_lbl, end) = (self.b.alloc_id(), self.b.alloc_id(), self.b.alloc_id());
        self.b.selection_merge(end);
        self.b.branch_cond(cond, then_lbl, other_lbl);
        self.b.label(then_lbl);
        then(self);
        self.b.branch(end);
        self.b.label(other_lbl);
        other(self);
        self.b.branch(end);
        self.b.label(end);
    }

    fn counted_loop(&mut self, limit: u32, body: impl FnOnce(&mut Self, u32)) {
        self.emit_counted_loop(limit, LOOP_CONTROL_NONE, body)
    }

    fn serial_loop(&mut self, limit: u32, body: impl FnOnce(&mut Self, u32)) {
        self.emit_counted_loop(limit, 2, body)
    }

    fn emit_counted_loop(&mut self, limit: u32, control: u32, body: impl FnOnce(&mut Self, u32)) {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let var = self.b.temp_var(u32_ty, zero);
        let (hdr, body_lbl, cont, merge) = (self.b.alloc_id(), self.b.alloc_id(), self.b.alloc_id(), self.b.alloc_id());
        self.b.branch(hdr);
        self.b.label(hdr);
        let k = self.b.load(u32_ty, var);
        let more = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[k, limit]);
        self.b.emit(OP_LOOP_MERGE, &[merge, cont, control]);
        self.b.branch_cond(more, body_lbl, merge);
        self.b.label(body_lbl);
        body(self, k);
        self.b.branch(cont);
        self.b.label(cont);
        let one = self.b.const_u32(1);
        let next = self.b.emit_res(OP_I_ADD, u32_ty, &[k, one]);
        self.b.store(var, next);
        self.b.branch(hdr);
        self.b.label(merge);
    }

    fn any_lane(&mut self, cond: u32) -> u32 {
        let bool_ty = self.b.ty_bool();
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_VOTE);
        let scope = self.b.const_u32(SCOPE_SUBGROUP);
        self.b.emit_res(OP_GROUP_NON_UNIFORM_ANY, bool_ty, &[scope, cond])
    }

    fn native_store_active(&mut self, flags: u32, desc: u32, at: [u32; 3], offset: u32, vals: &[u32]) -> u32 {
        let active = self.exec_active();
        let (store_lbl, stored_lbl) = (self.b.alloc_id(), self.b.alloc_id());
        self.b.selection_merge(stored_lbl);
        self.b.branch_cond(active, store_lbl, stored_lbl);
        self.b.label(store_lbl);
        for first in (0..vals.len()).step_by(4) {
            let n = (vals.len() - first).min(4);
            self.native_store(flags, desc, at, offset + 4 * first as u32, &vals[first..first + n]);
        }
        self.close_if(stored_lbl);
        active
    }

    fn lane_index(&mut self, w3: u32, vindex: u32, idxen: bool, known: KnownModes) -> u32 {
        let zero = self.b.const_u32(0);
        if known.ignores_index() {
            return zero;
        }
        self.with_lane_known(w3, if idxen { vindex } else { zero }, !idxen, known.add_tid)
    }

    fn raw_flags(&self) -> u32 {
        if self.coherent { RAW_DESC_DIM_BUFFER | RAW_DESC_FLAG_COHERENT } else { RAW_DESC_DIM_BUFFER }
    }

    fn unaligned_desc(&mut self, uctx: &NativeUnaligned, w3: u32) -> u32 {
        let uvec4_ty = self.b.ty_uvec4();
        self.b.composite_construct(uvec4_ty, &[uctx.aligned_w0, uctx.adj_w1, uctx.raw_records, w3])
    }

    fn unaligned_raw_desc(&mut self, uctx: &NativeUnaligned) -> u32 {
        let w3 = self.b.const_u32(IN_PLACE | 22 << 12 | self.raw_oob_level());
        self.unaligned_desc(uctx, w3)
    }

    pub(super) fn const_table(&mut self, elem_ty: u32, entries: &[u32]) -> u32 {
        let arr_ty = self.b.ty_array(elem_ty, entries.len() as u32);
        let table = self.b.const_composite(arr_ty, entries);
        self.b.local_var_init(arr_ty, table)
    }

    pub(super) fn table_entry(&mut self, table: u32, index: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let ptr_ty = self.b.ty_ptr(SC_FUNCTION, u32_ty);
        let ptr = self.b.access_chain(ptr_ty, table, &[index]);
        self.b.load(u32_ty, ptr)
    }

    fn format_widths(&mut self, w3: u32, static_fmt: Option<u8>) -> (u32, [u32; 4]) {
        let fmt = self.buffer_format(w3, static_fmt);
        let entry = self.format_entry(fmt);
        (entry, std::array::from_fn(|c| self.entry_field(entry, 6 * c as u32, 6)))
    }

    fn width_sums(&mut self, [x, y, z, w]: [u32; 4]) -> [u32; 3] {
        let u32_ty = self.b.ty_u32();
        let s01 = self.b.emit_res(OP_I_ADD, u32_ty, &[x, y]);
        let s012 = self.b.emit_res(OP_I_ADD, u32_ty, &[s01, z]);
        [s01, s012, self.b.emit_res(OP_I_ADD, u32_ty, &[s012, w])]
    }

    fn switch_on_bits(&mut self, bits: u32) -> ([(u32, u32); 6], u32, u32) {
        let arms = [8, 16, 32, 64, 96, 128].map(|size| (size, self.b.alloc_id()));
        let none = self.b.alloc_id();
        let merge = self.b.alloc_id();
        self.b.selection_merge(merge);
        self.b.switch(bits, none, &arms);
        (arms, none, merge)
    }

    fn load_sized(&mut self, name: &str, elem_va: u32, count: usize) -> Vec<u32> {
        let u32_ty = self.b.ty_u32();
        let (narrow, convert) = if name.contains("_ubyte") {
            (Some(8), OP_U_CONVERT)
        } else if name.contains("_sbyte") {
            (Some(8), OP_S_CONVERT)
        } else if name.contains("_ushort") || name.contains("_short_d16") {
            (Some(16), OP_U_CONVERT)
        } else if name.contains("_sshort") {
            (Some(16), OP_S_CONVERT)
        } else {
            (None, OP_U_CONVERT)
        };
        let loaded = match narrow {
            Some(8) => self.phys_load_u8(elem_va),
            Some(_) => self.load_data_half(elem_va),
            None => return self.load_data_words(elem_va, count),
        };
        vec![self.b.emit_res(convert, u32_ty, &[loaded])]
    }

    fn read_vgprs(&mut self, first: u8, count: usize) -> Vec<u32> {
        (0..count).map(|r| self.read_vgpr(first.saturating_add(r as u8))).collect()
    }

    fn write_vgprs(&mut self, first: u8, values: impl IntoIterator<Item = u32>) {
        for (r, value) in values.into_iter().enumerate() {
            self.write_vgpr(first.saturating_add(r as u8), value);
        }
    }

    fn write_shuffled(&mut self, val: u32, target_lane: u32, dst: Option<Operand>) {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let (res, hw_on) = self.safe_subgroup_shuffle_status(val, target_lane, true);
        let on = match (hw_on, self.exec_bit_of_lane(target_lane, true)) {
            (Some(a), Some(b)) => Some(self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[a, b])),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        let res = match on {
            Some(on) => self.b.select(u32_ty, on, res, zero),
            None => res,
        };
        if let Some(Operand::Vector { reg, .. }) = dst {
            self.write_vgpr(reg, res);
        }
    }

    fn lds_lane_shift(&mut self, eff_addr: u32, align: u32, width: u32) -> (u32, u32) {
        let u32_ty = self.b.ty_u32();
        let align = self.b.const_u32(align);
        let c8 = self.b.const_u32(8);
        let width = self.b.const_u32(width);
        let lane = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[eff_addr, align]);
        (self.b.emit_res(OP_I_MUL, u32_ty, &[lane, c8]), width)
    }

    fn write_ds_narrow(&mut self, name: &str, reg: u8, val: u32) {
        if !name.contains("_d16") {
            self.write_vgpr(reg, val);
            return;
        }
        let u32_ty = self.b.ty_u32();
        let old = self.read_vgpr(reg);
        let at = self.b.const_u32(if name.ends_with("_hi") { 16 } else { 0 });
        let c16 = self.b.const_u32(16);
        let merged = self.b.emit_res(OP_BITFIELD_INSERT, u32_ty, &[old, val, at, c16]);
        self.write_vgpr(reg, merged);
    }
}

/// Whether `opts` let a buffer access take the card's raw descriptor (`native_buffers`), the
/// only path that adds a lane for ADD_TID_ENABLE (`with_lane_known`, or the card's own lane);
/// the software path (`buffer_bounds`) adds none.
pub(super) fn native_buffers_allowed(opts: &super::ShaderOptions) -> bool {
    (matches!(opts.target.gfx, HostGfx::Gfx10_1 | HostGfx::Gfx10_3 | HostGfx::Gfx12)
        || (opts.target.gfx == HostGfx::Gfx11 && (opts.target.gfx11_native_buffers || opts.gfx115_buffers)))
        && !opts.full_buffers
        && !opts.strip_custom_ext_for_validation
        // The title's addresses are the card's.
        && opts.target.addresses == super::Addresses::Identity
}

fn buffer_atomic_op_kind(name: &str) -> Option<u32> {
    Some(match name.strip_prefix("buffer_atomic_")? {
        "swap" => RAW_DESC_ATOMIC_SWAP,
        "cmpswap" => RAW_DESC_ATOMIC_CMPSWAP,
        "add" => RAW_DESC_ATOMIC_ADD,
        "sub" => RAW_DESC_ATOMIC_SUB,
        "smin" => RAW_DESC_ATOMIC_SMIN,
        "umin" => RAW_DESC_ATOMIC_UMIN,
        "smax" => RAW_DESC_ATOMIC_SMAX,
        "umax" => RAW_DESC_ATOMIC_UMAX,
        "and" => RAW_DESC_ATOMIC_AND,
        "or" => RAW_DESC_ATOMIC_OR,
        "xor" => RAW_DESC_ATOMIC_XOR,
        _ => return None,
    })
}

fn format_comp_count(name: &str) -> usize {
    if name.ends_with("_xyzw") {
        4
    } else if name.ends_with("_xyz") {
        3
    } else if name.ends_with("_xy") {
        2
    } else {
        1
    }
}

fn buffer_counts(name: &str, formatted: bool, d16: bool, dwords: u8) -> (usize, usize) {
    let count = if formatted { format_comp_count(name) } else { mem_dword_count(name, dwords) as usize };
    (count, if d16 { count.div_ceil(2) } else { count })
}

fn mem_dword_count(name: &str, decoded_dwords: u8) -> u8 {
    if name.contains("x4") || name.contains("_b128") {
        4
    } else if name.contains("x3") || name.contains("_b96") {
        3
    } else if name.contains("x2") || name.contains("_b64") {
        2
    } else if name.contains("dword") || name.contains("_b32") {
        1
    } else {
        decoded_dwords.max(1)
    }
}

/// The GFX11/GFX12 number of GFX10 buffer format `fmt`. 0 where the host has none: the 10_11_11 and
/// 11_11_10 formats that are not FLOAT, and 10_10_10_2 USCALED and SSCALED.
pub fn gfx11_buffer_format(fmt: u32) -> u32 {
    match fmt {
        1..=29 => fmt,
        36 => 30,
        43 => 31,
        44 | 45 => fmt - 12,
        48..=77 => fmt - 14,
        _ => 0,
    }
}

fn format_bits(fmt: u32) -> u32 {
    let entry = gfx10_format_entry(fmt);
    (0..4).map(|channel| entry >> (6 * channel) & 0x3f).sum()
}

pub(crate) fn format_bytes(fmt: u32) -> u32 {
    format_bits(fmt) / 8
}

pub(crate) fn format_channels(fmt: u32) -> u32 {
    gfx10_format_entry(fmt) >> 28 & 7
}

pub const CARD_CHECK_HEAD: u64 = 16;
pub const CARD_CHECK_RECORD: u64 = 48;
pub const CARD_CHECK_KEPT: u64 = 4096;
pub const CARD_CHECK_KINDS: [&str; 8] =
    ["typed load by index", "load", "typed load", "d16 typed load", "store", "typed store", "d16 typed store", "scalar load"];
pub(crate) const CARD_CHECK_SCALAR_LOAD: u32 = 7;

pub const CARD_FORMATS_GFX12: [u128; 2] = [0x3fff_ffff_3810_3fff_fffe; 2];

pub fn card_format_candidates() -> u128 {
    (1..=77).filter(|&f| gfx11_buffer_format(f) != 0).fold(0, |set, f| set | 1 << f)
}

/// GFX10 buffer format `fmt` (1-77) as a table entry: channel widths from X in bits 0-5, 6-11, 12-17, 18-23; number format in 24-26 (0 UNORM, 1 SNORM, 2 USCALED, 3 SSCALED, 4 UINT, 5 SINT, 6 FLOAT);
/// channel count in 28-30. 0 for an invalid format.
pub(crate) fn gfx10_format_entry(fmt: u32) -> u32 {
    const N6: [u32; 6] = [0, 1, 2, 3, 4, 5];
    const N7: [u32; 7] = [0, 1, 2, 3, 4, 5, 6];
    let (widths, nfmt): ([u32; 4], u32) = match fmt {
        1..=6 => ([8, 0, 0, 0], N6[(fmt - 1) as usize]),
        7..=13 => ([16, 0, 0, 0], N7[(fmt - 7) as usize]),
        14..=19 => ([8, 8, 0, 0], N6[(fmt - 14) as usize]),
        20..=22 => ([32, 0, 0, 0], [4, 5, 6][(fmt - 20) as usize]),
        23..=29 => ([16, 16, 0, 0], N7[(fmt - 23) as usize]),
        30..=36 => ([11, 11, 10, 0], N7[(fmt - 30) as usize]),
        37..=43 => ([10, 11, 11, 0], N7[(fmt - 37) as usize]),
        44..=49 => ([2, 10, 10, 10], N6[(fmt - 44) as usize]),
        50..=55 => ([10, 10, 10, 2], N6[(fmt - 50) as usize]),
        56..=61 => ([8, 8, 8, 8], N6[(fmt - 56) as usize]),
        62..=64 => ([32, 32, 0, 0], [4, 5, 6][(fmt - 62) as usize]),
        65..=71 => ([16, 16, 16, 16], N7[(fmt - 65) as usize]),
        72..=74 => ([32, 32, 32, 0], [4, 5, 6][(fmt - 72) as usize]),
        75..=77 => ([32, 32, 32, 32], [4, 5, 6][(fmt - 75) as usize]),
        _ => return 0,
    };
    let count = widths.iter().filter(|&&w| w != 0).count() as u32;
    widths[0] | widths[1] << 6 | widths[2] << 12 | widths[3] << 18 | nfmt << 24 | count << 28
}
