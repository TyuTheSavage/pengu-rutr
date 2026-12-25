use super::*;
use crate::gfx10::Fields;
use crate::spirv::task::Space;

#[derive(Clone, Copy)]
struct Stream {
    base: u32,
    stride: u32,
    records: u32,
    format: u32,
    direct: u32,
    slot: u32,
    class: u32,
    single: u32,
    origin: u32,
}

struct Access {
    binding: usize,
    index: u32,
    data: u32,
    reg: u8,
}

impl LoweringCtx<'_> {
    pub(in crate::spirv) fn texel_stream(
        &mut self,
        insts: &[Instruction],
    ) -> Result<usize, SpirvError> {
        let Some(name) = insts[0].name() else {
            return Ok(0);
        };
        let store = match name {
            "buffer_load_format_x"
            | "buffer_load_format_xy"
            | "buffer_load_format_xyz"
            | "buffer_load_format_xyzw" => false,
            "buffer_store_format_xyzw" => true,
            _ => return Ok(0),
        };
        if !self.opts.nvk_resources()
            || !self.opts.target.texel_windows
            || self.harness.is_some()
            || self.native_buffers()
            || !self.reads_cannot_fault()
            || self.vertex_extents()
            || self.opts.child_fade
            || self.opts.tree_fade
            || self.opts.stage != ShaderStage::Compute
            || self.resource_barrier_memory & MEM_SEM_UNIFORM_MEMORY != 0
            || self.w64.active()
            || self.coherent
            || self.software_only
            || self.cfg.uses_dynamic_vgprs
            || self.rq.is_active()
        {
            return Ok(0);
        }
        let comps = format_comp_count(name);
        let mut sites = Vec::new();
        let mut outputs = Vgprs::NONE;
        for (i, inst) in insts.iter().enumerate() {
            let fields = inst.fields(self.wave64);
            if matches!(
                inst.name(),
                Some("s_clause" | "s_waitcnt" | "s_nop" | "v_nop")
            ) {
                continue;
            }
            if inst.name() != Some(name) {
                if !matches!(
                    inst.name(),
                    Some(
                        "v_mov_b32"
                            | "v_add_nc_u32"
                            | "v_sub_nc_u32"
                            | "v_lshlrev_b32"
                            | "v_or_b32"
                            | "v_and_b32"
                            | "v_xor_b32"
                    )
                ) {
                    break;
                }
                let e = Effects::of(inst, &fields, self.wave64);
                if e.exec.write
                    || e.sgpr.write.any()
                    || e.vgpr.relative
                    || e.vgpr.read.or(e.vgpr.write).overlaps(outputs)
                    || e.memory.read.any()
                    || e.memory.write.any()
                    || e.fence != Fence::default()
                    || e.vgpr
                        .read
                        .or(e.vgpr.write)
                        .regs()
                        .any(|r| self.is_shared_vgpr(r))
                {
                    break;
                }
                continue;
            }
            let Fields::Buffer {
                data: Some(Operand::Vector { reg, dwords }),
                addr: Operand::Vector { reg: index, .. },
                rsrc: Operand::Scalar { code, dwords: 4 },
                soffset: Operand::Const(128) | Operand::Scalar { code: NULL, .. },
                offset: 0,
                offen: false,
                idxen: true,
                format: None,
                lds: false,
                tfe: false,
                cache,
                ..
            } = fields
            else {
                break;
            };
            if code > 102
                || cache != Default::default()
                || dwords as usize != comps
                || outputs.contains(index)
                || reg
                    .checked_add(dwords - 1)
                    .is_none_or(|last| self.is_shared_vgpr(last))
                || self.is_shared_vgpr(index)
                || self.code.reads(inst.offset)
                || self.plan.space(inst.offset) != Space::Memory
                || !self
                    .table_views
                    .buffers
                    .get(&inst.offset)
                    .is_some_and(|b| matches!(b.view, View::Typed))
            {
                break;
            }
            if !store {
                for k in 0..dwords {
                    outputs.insert(reg + k);
                }
            }
            sites.push((i, code, index, reg));
            if sites.len() == 8 {
                break;
            }
        }
        if sites.len() < 2 {
            return Ok(0);
        }
        self.close_fused_group();
        self.flush_pending_rfl();
        let word = self.b.ty_u32();
        let wide = self.b.ty_u64();
        let flag = self.b.ty_bool();
        let vector = self.b.ty_uvec4();
        let zero = self.b.const_null(vector);
        let active = self.exec_active();
        let mut runs = Vec::new();
        let mut rows = Vec::with_capacity(sites.len());
        let mut pos = 0;
        let mut supported = self.b.const_bool(true);
        for (at, code, index, reg) in sites {
            for inst in &insts[pos..at] {
                self.lower_inst(inst)?;
            }
            pos = at + 1;
            let binding = match runs.iter().position(|&(id, _)| code == id) {
                Some(binding) => binding,
                None => {
                    let stream = self.prepare_stream(code, comps, store);
                    supported = self
                        .b
                        .emit_res(OP_LOGICAL_AND, flag, &[supported, stream.direct]);
                    runs.push((code, stream));
                    runs.len() - 1
                }
            };
            let index = self.read_vgpr(index);
            let data = if store {
                let values = self.read_vgprs(reg, comps);
                self.b.composite_construct(vector, &values)
            } else {
                zero
            };
            rows.push(Access {
                binding,
                index,
                data,
                reg,
            });
        }
        let results: Vec<_> = if store {
            Vec::new()
        } else {
            rows.iter().map(|_| self.b.temp_var(vector, zero)).collect()
        };
        let mut reuse = vec![false; runs.len()];
        let mut seen = vec![false; runs.len()];
        for row in &rows {
            if std::mem::replace(&mut seen[row.binding], true) && !reuse[row.binding] {
                reuse[row.binding] = true;
                let run = runs[row.binding].1;
                supported = self
                    .b
                    .emit_res(OP_LOGICAL_AND, flag, &[supported, run.single]);
            }
        }
        let arms = self.open_if_else(supported);
        let table = if store { NUM_U32 + 2 } else { NUM_F32 };
        let scalar = if store { NUM_U32 } else { NUM_F32 };
        let handles: Vec<_> = runs
            .iter()
            .zip(reuse)
            .map(|((_, run), shared)| {
                shared.then(|| {
                    let slot = self.b.nvk_image_slot(run.slot, run.class, scalar);
                    self.texel_handle(table, slot)
                })
            })
            .collect();
        for (k, row) in rows.iter().enumerate() {
            let stream = runs[row.binding].1;
            let fits = self
                .b
                .emit_res(OP_U_LESS_THAN, flag, &[row.index, stream.records]);
            let keep = self.b.emit_res(OP_LOGICAL_AND, flag, &[active, fits]);
            let end = self.open_if(keep);
            let (handle, coordinate) = if let Some(handle) = handles[row.binding] {
                let coordinate = self.b.emit_res(OP_I_ADD, word, &[stream.origin, row.index]);
                (handle, coordinate)
            } else {
                let log = self.b.const_u32(texel::LOG_TEXELS);
                let mask = self.b.const_u32((1 << texel::LOG_TEXELS) - 1);
                let tail = self.b.emit_res(OP_BITWISE_AND, word, &[row.index, mask]);
                let low = self.b.emit_res(OP_I_ADD, word, &[stream.origin, tail]);
                let carry = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, word, &[low, log]);
                let high = self
                    .b
                    .emit_res(OP_SHIFT_RIGHT_LOGICAL, word, &[row.index, log]);
                let bank = self.b.emit_res(OP_I_ADD, word, &[high, carry]);
                let slot = self.b.emit_res(OP_I_ADD, word, &[stream.slot, bank]);
                let slot = self.b.nvk_image_slot(slot, stream.class, scalar);
                let coordinate = self.b.emit_res(OP_BITWISE_AND, word, &[low, mask]);
                (self.texel_handle(table, slot), coordinate)
            };
            if store {
                self.b.emit(OP_IMAGE_WRITE, &[handle, coordinate, row.data]);
            } else {
                let raw = self.fetch_texel(NUM_F32, handle, coordinate);
                self.b.store(results[k], raw);
            }
            self.close_if(end);
        }
        self.open_else(arms);
        let count = self.b.const_u32(rows.len() as u32);
        self.serial_loop(count, |ctx, i| {
            let first = &rows[0];
            let mut desc = runs[first.binding].1;
            let mut index = first.index;
            let mut data = first.data;
            let mut choices = Vec::new();
            for (k, row) in rows.iter().enumerate().skip(1) {
                let at = ctx.b.const_u32(k as u32);
                let use_row = ctx.b.emit_res(OP_I_EQUAL, flag, &[i, at]);
                choices.push(use_row);
                let s = runs[row.binding].1;
                desc.base = ctx.b.select(wide, use_row, s.base, desc.base);
                desc.stride = ctx.b.select(word, use_row, s.stride, desc.stride);
                desc.records = ctx.b.select(word, use_row, s.records, desc.records);
                desc.format = ctx.b.select(word, use_row, s.format, desc.format);
                index = ctx.b.select(word, use_row, row.index, index);
                data = ctx.b.select(vector, use_row, row.data, data);
            }
            let fits = ctx.b.emit_res(OP_U_LESS_THAN, flag, &[index, desc.records]);
            let keep = ctx.b.emit_res(OP_LOGICAL_AND, flag, &[active, fits]);
            let index = ctx.b.emit_res(OP_U_CONVERT, wide, &[index]);
            let stride = ctx.b.emit_res(OP_U_CONVERT, wide, &[desc.stride]);
            let delta = ctx.b.emit_res(OP_I_MUL, wide, &[index, stride]);
            let addr = ctx.b.emit_res(OP_I_ADD, wide, &[desc.base, delta]);
            if store {
                let end = ctx.open_if(keep);
                let values = std::array::from_fn(|j| ctx.b.composite_extract(word, data, j as u32));
                ctx.texel_store(addr, desc.format, values, None);
                ctx.close_if(end);
            } else {
                let values = ctx.texel_load(addr, desc.format, keep, comps);
                let value = ctx.b.composite_construct(vector, &values);
                let start = ctx.b.const_u32(0);
                let first = ctx.b.emit_res(OP_I_EQUAL, flag, &[i, start]);
                for (&dst, pick) in results.iter().zip(std::iter::once(first).chain(choices)) {
                    let old = ctx.b.load(vector, dst);
                    let v = ctx.b.select(vector, pick, value, old);
                    ctx.b.store(dst, v);
                }
            }
        });
        self.close_if(arms[1]);
        for (row, dst) in rows.iter().zip(results) {
            let value = self.b.load(vector, dst);
            for j in 0..comps as u8 {
                let elem = self.b.composite_extract(word, value, u32::from(j));
                self.write_vgpr(row.reg + j, elem);
            }
        }
        Ok(pos)
    }

    fn prepare_stream(&mut self, code: u8, comps: usize, store: bool) -> Stream {
        let word = self.b.ty_u32();
        let flag = self.b.ty_bool();
        let [lo, hi, records, format] = [0, 1, 2, 3].map(|k| self.read_sgpr(code + k));
        let upper = self.entry_field(hi, 0, 16);
        let base = self.pack_u64(lo, upper);
        let stride = self.entry_field(hi, 16, 14);
        let entry = self.texel_entry(format, store);
        let [mut direct, class, slot, origin] = self.texel_position(base, entry);
        let one = self.b.const_u32(1);
        let zero = self.b.const_u32(0);
        let shift = self.entry_field(entry, 14, 3);
        let step = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, word, &[one, shift]);
        let packed = self.b.emit_res(OP_I_EQUAL, flag, &[stride, step]);
        let native = if store {
            let conversion = self.entry_field(entry, 20, 2);
            self.b.emit_res(OP_I_EQUAL, flag, &[conversion, zero])
        } else {
            self.direct_channels(format, entry, comps)
        };
        let capacity = self.b.const_u32(1 << texel::LOG_TEXELS);
        let left = self.b.emit_res(OP_I_SUB, word, &[capacity, origin]);
        let single = self
            .b
            .emit_res(OP_U_LESS_THAN_EQUAL, flag, &[records, left]);
        let wide = self.b.ty_u64();
        let last = self.b.const_u64(texel::END);
        let extent = self.b.emit_res(OP_I_SUB, wide, &[last, base]);
        let available = self
            .b
            .emit_res(OP_SHIFT_RIGHT_LOGICAL, wide, &[extent, shift]);
        let size = self.b.emit_res(OP_U_CONVERT, wide, &[records]);
        let fits = self
            .b
            .emit_res(OP_U_LESS_THAN_EQUAL, flag, &[size, available]);
        for check in [packed, native, fits] {
            direct = self.b.emit_res(OP_LOGICAL_AND, flag, &[direct, check]);
        }
        Stream {
            base,
            stride,
            records,
            format,
            direct,
            slot,
            origin,
            class,
            single,
        }
    }
}
