mod stream;

use super::*;
use crate::spirv::indexed_abi::{NUM_F32, NUM_I32, NUM_U32};
use crate::spirv::texel;

impl LoweringCtx<'_> {
    fn texel_entry(&mut self, word: u32, store: bool) -> u32 {
        let table_id = usize::from(store);
        let ty = self.b.ty_u32();
        let table = match self.texel_table_var[table_id] {
            Some(table) => table,
            None => {
                let values: Vec<_> = (0..128).map(|f| self.b.const_u32(texel::entry(f, store))).collect();
                let table = self.const_table(ty, &values);
                self.texel_table_var[table_id] = Some(table);
                table
            }
        };
        let format = self.buffer_format(word, None);
        self.table_entry(table, format)
    }

    fn texel_handle(&mut self, binding: u32, slot: u32) -> u32 {
        let ty = self.b.ty_u32();
        let scalar = match binding {
            NUM_F32 => self.b.ty_f32(),
            NUM_I32 | 4 => self.b.ty_i32(),
            _ => ty,
        };
        let (array, image) = self.b.texel_array(binding, scalar);
        let ptr_ty = self.b.ty_ptr(SC_UNIFORM_CONSTANT, image);
        let idx = self.b.emit_res(OP_COPY_OBJECT, ty, &[slot]);
        self.b.decorate(idx, DEC_NON_UNIFORM, &[]);
        let ptr = self.b.access_chain(ptr_ty, array, &[idx]);
        self.b.decorate(ptr, DEC_NON_UNIFORM, &[]);
        let handle = self.b.load(image, ptr);
        self.b.decorate(handle, DEC_NON_UNIFORM, &[]);
        handle
    }

    fn fetch_channels(&mut self, class: u32, slot: u32, index: u32) -> u32 {
        let handle = self.texel_handle(class, slot);
        self.fetch_texel(class, handle, index)
    }

    fn fetch_texel(&mut self, class: u32, handle: u32, index: u32) -> u32 {
        let scalar = match class {
            NUM_F32 => self.b.ty_f32(),
            NUM_I32 => self.b.ty_i32(),
            _ => self.b.ty_u32(),
        };
        let result = self.b.ty_vec(scalar, 4);
        let raw = self.b.emit_res(OP_IMAGE_FETCH, result, &[handle, index]);
        let bits = self.b.ty_uvec4();
        if result == bits { raw } else { self.b.bitcast(bits, raw) }
    }

    fn rare_texel(&mut self, addr: u32, w3: u32, count: usize) -> u32 {
        let word = self.b.ty_u32();
        let vector = self.b.ty_uvec4();
        let flag = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let one = self.b.const_u32(1);
        let three = self.b.const_u32(3);
        if count == 1 {
            let channels = self.emit_formatted_load_x(addr, w3, None);
            return self.b.composite_construct(vector, &channels);
        }
        let index = self.b.local_var(word);
        let values = self.b.local_var(vector);
        self.b.store(index, zero);
        let init = self.b.const_null(vector);
        self.b.store(values, init);
        let header = self.b.alloc_id();
        let body = self.b.alloc_id();
        let step = self.b.alloc_id();
        let end = self.b.alloc_id();
        self.b.branch(header);
        self.b.label(header);
        let i = self.b.load(word, index);
        let n = self.b.const_u32(count as u32);
        let work = self.b.emit_res(OP_U_LESS_THAN, flag, &[i, n]);
        self.b.emit(OP_LOOP_MERGE, &[end, step, 2]);
        self.b.branch_cond(work, body, end);
        self.b.label(body);
        let bit = self.b.emit_res(OP_I_MUL, word, &[i, three]);
        let select = self.b.emit_res(OP_BITFIELD_U_EXTRACT, word, &[w3, bit, three]);
        let descriptor = self.b.emit_res(OP_BITFIELD_INSERT, word, &[w3, select, zero, three]);
        let channel = self.emit_formatted_load_x(addr, descriptor, None)[0];
        let old = self.b.load(vector, values);
        let next = self.b.emit_res(OP_VECTOR_INSERT_DYNAMIC, vector, &[old, channel, i]);
        self.b.store(values, next);
        self.b.branch(step);
        self.b.label(step);
        let next = self.b.emit_res(OP_I_ADD, word, &[i, one]);
        self.b.store(index, next);
        self.b.branch(header);
        self.b.label(end);
        self.b.load(vector, values)
    }

    fn texel_position(&mut self, addr: u32, entry: u32) -> [u32; 4] {
        let word = self.b.ty_u32();
        let wide = self.b.ty_u64();
        let flag = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let one = self.b.const_u32(1);
        let first = self.entry_field(entry, 0, 14);
        let shift = self.entry_field(entry, 14, 3);
        let class = self.entry_field(entry, 17, 2);
        let start = self.b.const_u64(texel::START);
        let offset = self.b.emit_res(OP_I_SUB, wide, &[addr, start]);
        let extent = self.b.const_u64(texel::END - texel::START);
        let size = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, word, &[one, shift]);
        let low_mask = self.b.emit_res(OP_I_SUB, word, &[size, one]);
        let low = self.b.emit_res(OP_U_CONVERT, word, &[offset]);
        let remainder = self.b.emit_res(OP_BITWISE_AND, word, &[low, low_mask]);
        let aligned = self.b.emit_res(OP_I_EQUAL, flag, &[remainder, zero]);
        let covered = self.b.emit_res(OP_U_LESS_THAN, flag, &[offset, extent]);
        let supported = self.b.emit_res(OP_I_NOT_EQUAL, flag, &[entry, zero]);
        let ok = self.b.emit_res(OP_LOGICAL_AND, flag, &[aligned, covered]);
        let ok = self.b.emit_res(OP_LOGICAL_AND, flag, &[ok, supported]);
        let position = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, wide, &[offset, shift]);
        let window = self.b.const_u32(texel::LOG_TEXELS);
        let bank = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, wide, &[position, window]);
        let bank = self.b.emit_res(OP_U_CONVERT, word, &[bank]);
        let slot = self.b.emit_res(OP_I_ADD, word, &[first, bank]);
        let mask = self.b.const_u32((1 << texel::LOG_TEXELS) - 1);
        let low = self.b.emit_res(OP_U_CONVERT, word, &[position]);
        let index = self.b.emit_res(OP_BITWISE_AND, word, &[low, mask]);
        [ok, class, slot, index]
    }

    fn write_channels(&mut self, class: u32, slot: u32, index: u32, value: u32) {
        let handle = self.texel_handle(class + 2, slot);
        let value = if class == NUM_I32 {
            let scalar = self.b.ty_i32();
            let signed = self.b.ty_vec(scalar, 4);
            self.b.bitcast(signed, value)
        } else {
            value
        };
        self.b.emit(OP_IMAGE_WRITE, &[handle, index, value]);
    }

    pub(super) fn texel_store(&mut self, addr: u32, w3: u32, vals: [u32; 4], halves: Option<[u32; 4]>) {
        let word = self.b.ty_u32();
        let vector = self.b.ty_uvec4();
        let flag = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let one = self.b.const_u32(1);
        let entry = self.texel_entry(w3, self.opts.nvk_resources());
        let [ok, class, slot, index] = self.texel_position(addr, entry);
        let convert = self.entry_field(entry, 20, 3);
        let native = if self.opts.nvk_resources() {
            ok
        } else {
            let two = self.b.const_u32(2);
            let scale_bit = self.b.emit_res(OP_BITWISE_AND, word, &[convert, two]);
            let unscaled = self.b.emit_res(OP_I_EQUAL, flag, &[scale_bit, zero]);
            let integer = self.b.emit_res(OP_I_NOT_EQUAL, flag, &[class, zero]);
            let fits = self.b.emit_res(OP_LOGICAL_AND, flag, &[unscaled, integer]);
            self.b.emit_res(OP_LOGICAL_AND, flag, &[ok, fits])
        };
        let value = self.b.composite_construct(vector, &vals);
        let packed = halves.map(|h| self.b.composite_construct(vector, &h));
        let arms = self.open_if_else(native);
        let half = self.b.emit_res(OP_I_EQUAL, flag, &[convert, one]);
        let data = self.b.temp_var(vector, value);
        let end = self.open_if(half);
        let narrow = packed.unwrap_or_else(|| {
            let bits = self.b.const_u32(16);
            let float = self.b.const_u32(6);
            let channels = vals.map(|v| if self.opts.nvk_resources() {
                self.b.nvk_typed_half(v)
            } else {
                self.typed_channel(v, bits, float, None)
            });
            self.b.composite_construct(vector, &channels)
        });
        self.b.store(data, narrow);
        self.close_if(end);
        if self.opts.nvk_resources() {
            let unorm = self.b.const_u32(5);
            let normalized = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, flag, &[convert, unorm]);
            let end = self.open_if(normalized);
            let channels = self.norm_channels(vals, entry, class);
            self.b.store(data, channels);
            self.close_if(end);
        }
        let data = self.b.load(vector, data);
        if self.opts.nvk_resources() {
            let slot = self.b.nvk_image_slot(slot, class, NUM_U32);
            self.write_channels(NUM_U32, slot, index, data);
        } else {
            let unsigned = self.b.emit_res(OP_I_EQUAL, flag, &[class, one]);
            self.either(unsigned,
                |ctx| ctx.write_channels(NUM_U32, slot, index, data),
                |ctx| ctx.write_channels(NUM_I32, slot, index, data),
            );
        }
        self.open_else(arms);
        self.rare_store(addr, w3, value, packed);
        self.close_if(arms[1]);
    }

    fn norm_channels(&mut self, vals: [u32; 4], entry: u32, class: u32) -> u32 {
        let float = self.b.ty_f32();
        let flag = self.b.ty_bool();
        let vector = self.b.ty_uvec4();
        let signed = self.b.const_u32(NUM_I32);
        let signed = self.b.emit_res(OP_I_EQUAL, flag, &[class, signed]);
        let width = self.entry_field(entry, 26, 6);
        let (u, s) = self.norm_maxima(width);
        let scale = self.b.select(float, signed, s, u);
        let zero = self.b.const_f32(0.0);
        let negative = self.b.const_f32(-1.0);
        let bound = self.b.select(float, signed, negative, zero);
        let ten = self.b.const_u32(10);
        let rgb10 = self.b.emit_res(OP_I_EQUAL, flag, &[width, ten]);
        let three = self.b.const_f32(3.0);
        let alpha = self.b.select(float, rgb10, three, scale);
        let channels: [u32; 4] = std::array::from_fn(|i| {
            let value = self.b.bitcast(float, vals[i]);
            self.norm_store(value, bound, if i == 3 { alpha } else { scale })
        });
        self.b.composite_construct(vector, &channels)
    }

    fn rare_store(&mut self, addr: u32, w3: u32, value: u32, halves: Option<u32>) {
        let word = self.b.ty_u32();
        let flag = self.b.ty_bool();
        let wide = self.b.ty_u64();
        let zero = self.b.const_u32(0);
        let six = self.b.const_u32(6);
        let eight = self.b.const_u32(8);
        let sixteen = self.b.const_u32(16);
        let full = self.b.const_u32(32);
        let four = self.b.const_u32(4);
        let format = self.buffer_format(w3, None);
        let entry = self.format_entry(format);
        let numeric = self.entry_field(entry, 24, 3);
        let count = self.entry_field(entry, 28, 3);
        let offset = self.b.temp_var(word, zero);
        let bank = self.b.temp_var(word, zero);
        let packed = self.b.temp_var(word, zero);
        self.counted_loop(count, |ctx, i| {
            let channel = ctx.b.emit_res(OP_VECTOR_EXTRACT_DYNAMIC, word, &[value, i]);
            let raw = halves.map(|v| ctx.b.emit_res(OP_VECTOR_EXTRACT_DYNAMIC, word, &[v, i]));
            let field = ctx.b.emit_res(OP_I_MUL, word, &[i, six]);
            let width = ctx.b.emit_res(OP_BITFIELD_U_EXTRACT, word, &[entry, field, six]);
            let raw = ctx.typed_channel(channel, width, numeric, raw);
            let bit = ctx.b.load(word, offset);
            let prev = ctx.b.load(word, packed);
            let next = ctx.b.emit_res(OP_BITFIELD_INSERT, word, &[prev, raw, bit, width]);
            let used = ctx.b.emit_res(OP_I_ADD, word, &[bit, width]);
            let flush = ctx.b.emit_res(OP_I_EQUAL, flag, &[used, full]);
            let base = ctx.b.load(word, bank);
            let end = ctx.open_if(flush);
            let delta = ctx.b.emit_res(OP_U_CONVERT, wide, &[base]);
            let at = ctx.b.emit_res(OP_I_ADD, wide, &[addr, delta]);
            ctx.store_data(at, &[next], 4);
            ctx.close_if(end);
            let advance = ctx.b.select(word, flush, four, zero);
            let base = ctx.b.emit_res(OP_I_ADD, word, &[base, advance]);
            let used = ctx.b.select(word, flush, zero, used);
            let next = ctx.b.select(word, flush, zero, next);
            ctx.b.store(bank, base);
            ctx.b.store(offset, used);
            ctx.b.store(packed, next);
        });
        let rest = self.b.load(word, offset);
        let bits = self.b.load(word, packed);
        let byte = self.b.emit_res(OP_I_EQUAL, flag, &[rest, eight]);
        let end = self.open_if(byte);
        let ty = self.b.ty_u8();
        let part = self.b.emit_res(OP_U_CONVERT, ty, &[bits]);
        self.phys_store_u8(addr, part);
        self.close_if(end);
        let short = self.b.emit_res(OP_I_EQUAL, flag, &[rest, sixteen]);
        let end = self.open_if(short);
        let ty = self.b.ty_u16();
        let part = self.b.emit_res(OP_U_CONVERT, ty, &[bits]);
        self.store_data(addr, &[part], 2);
        self.close_if(end);
    }

    fn direct_channels(&mut self, format: u32, entry: u32, comps: usize) -> u32 {
        let flag = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let conversion = self.entry_field(entry, 20, 2);
        let native = self.b.emit_res(OP_I_EQUAL, flag, &[conversion, zero]);
        let n = self.entry_field(entry, 23, 3);
        let count = self.b.const_u32(comps as u32);
        let full = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, flag, &[n, count]);
        let bits = comps as u32 * 3;
        let mapping = self.entry_field(format, 0, bits);
        let identity = self.b.const_u32(IN_PLACE & ((1 << bits) - 1));
        let ordered = self.b.emit_res(OP_I_EQUAL, flag, &[mapping, identity]);
        let direct = self.b.emit_res(OP_LOGICAL_AND, flag, &[native, full]);
        self.b.emit_res(OP_LOGICAL_AND, flag, &[direct, ordered])
    }

    pub(super) fn texel_load(&mut self, addr: u32, w3: u32, valid: u32, comps: usize) -> [u32; 4] {
        let word = self.b.ty_u32();
        let flag = self.b.ty_bool();
        let vec = self.b.ty_uvec4();
        let zero = self.b.const_u32(0);
        let one = self.b.const_u32(1);
        let three = self.b.const_u32(3);
        let four = self.b.const_u32(4);
        let float_one = self.b.const_u32(1f32.to_bits());
        let entry = self.texel_entry(w3, false);
        let [ok, class, slot, index] = self.texel_position(addr, entry);
        let result = self.b.local_var(vec);
        let load = self.open_if_else(valid);
        let fast = self.open_if_else(ok);
        let fp = self.b.emit_res(OP_I_EQUAL, flag, &[class, zero]);
        if self.opts.nvk_resources() {
            let slot = self.b.nvk_image_slot(slot, class, NUM_F32);
            let raw = self.fetch_channels(NUM_F32, slot, index);
            self.b.store(result, raw);
        } else {
            let float_arm = self.open_if_else(fp);
            let raw = self.fetch_channels(NUM_F32, slot, index);
            self.b.store(result, raw);
            self.open_else(float_arm);
            let unsigned = self.b.emit_res(OP_I_EQUAL, flag, &[class, one]);
            let uint_arm = self.open_if_else(unsigned);
            let raw = self.fetch_channels(NUM_U32, slot, index);
            self.b.store(result, raw);
            self.open_else(uint_arm);
            let raw = self.fetch_channels(NUM_I32, slot, index);
            self.b.store(result, raw);
            self.close_if(uint_arm[1]);
            self.close_if(float_arm[1]);
        }
        let decode = self.opts.nvk_resources().then(|| {
            let direct = self.direct_channels(w3, entry, comps);
            let needs_fix = self.b.emit_res(OP_LOGICAL_NOT, flag, &[direct]);
            self.open_if(needs_fix)
        });
        let channels = self.b.load(vec, result);
        let conversion = self.entry_field(entry, 20, 3);
        let count = self.entry_field(entry, 23, 3);
        let convert = self.b.emit_res(OP_I_NOT_EQUAL, flag, &[conversion, zero]);
        let floating = self.b.emit_res(OP_LOGICAL_OR, flag, &[fp, convert]);
        let unit = self.b.select(word, floating, float_one, one);
        let half = self.b.emit_res(OP_I_EQUAL, flag, &[conversion, one]);
        let two = self.b.const_u32(2);
        let scaled = self.b.emit_res(OP_I_EQUAL, flag, &[conversion, two]);
        let signed_scaled = self.b.emit_res(OP_I_EQUAL, flag, &[conversion, three]);
        let scalar = self.b.ty_f32();
        let floats = self.b.ty_vec2_f32();
        let mut values = [zero; 4];
        for (c, dst) in values.iter_mut().enumerate().take(comps) {
            let selector = self.entry_field(w3, c as u32 * 3, 3);
            let channel = self.b.emit_res(OP_BITWISE_AND, word, &[selector, three]);
            let pick = self.b.emit_res(OP_VECTOR_EXTRACT_DYNAMIC, word, &[channels, channel]);
            let halves = self.b.glsl(floats, GLSL_UNPACK_HALF_2X16, &[pick]);
            let f = self.b.composite_extract(scalar, halves, 0);
            let raw = self.b.bitcast(word, f);
            let widened = self.keep_typed_half_nan(pick, raw);
            let u = self.b.emit_res(OP_CONVERT_U_TO_F, scalar, &[pick]);
            let signed = self.b.ty_i32();
            let signed = self.b.bitcast(signed, pick);
            let s = self.b.emit_res(OP_CONVERT_S_TO_F, scalar, &[signed]);
            let u = self.b.bitcast(word, u);
            let s = self.b.bitcast(word, s);
            let value = self.b.select(word, half, widened, pick);
            let value = self.b.select(word, scaled, u, value);
            let value = self.b.select(word, signed_scaled, s, value);
            let present = self.b.emit_res(OP_U_LESS_THAN, flag, &[channel, count]);
            let w = self.b.emit_res(OP_I_EQUAL, flag, &[channel, three]);
            let missing = self.b.select(word, w, unit, zero);
            let pick = self.b.select(word, present, value, missing);
            let explicit = self.b.emit_res(OP_I_EQUAL, flag, &[selector, one]);
            let literal = self.b.select(word, explicit, unit, zero);
            let selected = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, flag, &[selector, four]);
            *dst = self.b.select(word, selected, pick, literal);
        }
        let values = self.b.composite_construct(vec, &values);
        self.b.store(result, values);
        if let Some(end) = decode {
            self.close_if(end);
        }
        self.open_else(fast);
        let slow = self.rare_texel(addr, w3, comps);
        self.b.store(result, slow);
        self.close_if(fast[1]);
        self.open_else(load);
        let outside = self.formatted_outside(w3, None, comps);
        let outside = self.b.composite_construct(vec, &outside);
        self.b.store(result, outside);
        self.close_if(load[1]);
        let raw = self.b.load(vec, result);
        std::array::from_fn(|i| if i < comps { self.b.composite_extract(word, raw, i as u32) } else { zero })
    }
}
