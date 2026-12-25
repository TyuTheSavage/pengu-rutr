use crate::gfx10::{Filter, ImageOp, Instruction, Lod, Operand};

use super::image::{ImageDesc, Sample};
use super::lower::LoweringCtx;
use super::indexed_abi::*;
use super::ops::*;
use super::ShaderStage;

const B5G5R5A1_FIELDS: [(u32, u32); 4] = [(10, 5), (5, 5), (0, 5), (15, 1)];

#[derive(Clone, Copy)]
struct DecodedImgHandle {
    valid: u32,
    srv_slot: u32,
    uav_slot: u32,
    atomic_slot: u32,
    num_class: u32,
    is_uav: u32,
    is_cube_array: u32,
}

#[derive(Clone, Copy)]
pub(super) struct IndexedImage {
    storage: Option<bool>,
    handle: [u32; 2],
    decoded: DecodedImgHandle,
    non_uniform: bool,
    sampler: u32,
    sampler_non_uniform: bool,
    sampler_lod: [u32; 2],
    view_min_lod: Option<u32>,
    texels: bool,
    dim: u8,
}

impl<'a> LoweringCtx<'a> {
    pub(super) fn indexed_image_desc(
        &mut self,
        inst: &Instruction,
        op: ImageOp,
        rsrc: Operand,
        sampler: Option<Operand>,
        dim: u8,
        d16: bool,
    ) -> ImageDesc {
        let zero_u = self.b.const_u32(0);
        let need_atomic = op == ImageOp::Atomic;
        let gather_lod = matches!(op, ImageOp::Sample(Filter { gather: true, lod: Lod::Level, .. }));
        let t_count = if gather_lod { IMG_MIN_LOD_WORD + 1 } else { 2 };
        let (t_words, rsrc_is_vgpr) = self.read_desc_words::<{ IMG_MIN_LOD_WORD + 1 }>(rsrc, t_count);
        let handle = [t_words[0], t_words[1]];
        let is_shadow = matches!(op, ImageOp::Sample(Filter { shadow: true, .. }));
        let is_outlined_op = matches!(op, ImageOp::Size | ImageOp::Load { .. } | ImageOp::Store { .. });
        let need_num_class = op.gather() && !is_shadow || need_atomic || is_outlined_op && d16;
        let need_cube_array = dim == 3 && op.sampled();
        let img_h = if !is_outlined_op || d16 {
            self.decode_indexed_image_handle(
                handle,
                !need_atomic && !is_outlined_op,
                false,
                need_atomic,
                need_num_class,
                need_cube_array,
            )
        } else {
            let c_false = self.b.const_bool(false);
            DecodedImgHandle {
                valid: c_false,
                srv_slot: zero_u,
                uav_slot: zero_u,
                atomic_slot: zero_u,
                num_class: zero_u,
                is_uav: c_false,
                is_cube_array: c_false,
            }
        };

        let (samp_slot, samp_non_uniform, texels, sampler_lod) =
            if let Some(&super::execflow::Sampler::Fixed(lit_ssharp)) = self.literal_samplers.get(&inst.offset) {
                let lod = sampler_lod_words_from_ssharp(lit_ssharp);
                let lod = lod.map(|word| self.b.const_u32(word));
                let texels = lit_ssharp[0] & (1 << 15) != 0;
                let mut ssharp = lit_ssharp;
                if texels {
                    ssharp[0] &= !((1 << 15) | (0x7 << 9));
                    ssharp[1] = 0;
                    ssharp[2] &= !0x000F_FFFF;
                }
                (
                    self.intern_indexed_literal_sampler(ssharp, is_shadow),
                    false,
                    texels,
                    lod,
                )
            } else if let Some(s_op) = sampler {
                let ([s0, s1, s2, s3], s_is_vgpr) = self.read_desc_words(s_op, 4);
                (self.decode_indexed_sampler_handle(s0, s1), s_is_vgpr, false, [s2, s3])
            } else {
                (zero_u, false, false, [zero_u; 2])
            };

        ImageDesc::Indexed(IndexedImage {
            storage: self.table_views.images.get(&inst.offset).copied(),
            handle,
            decoded: img_h,
            non_uniform: rsrc_is_vgpr,
            sampler: samp_slot,
            sampler_non_uniform: samp_non_uniform,
            sampler_lod,
            view_min_lod: gather_lod.then_some(t_words[IMG_MIN_LOD_WORD]),
            texels,
            dim,
        })
    }

    pub(super) fn indexed_sample(&mut self, bound: &IndexedImage, s: Sample) -> u32 {
        let uvec4_ty = self.b.ty_uvec4();
        let vec4_ty = self.b.ty_vec4_f32();
        let zero_f = self.b.const_f32(0.0);
        let texels = bound.texels;
        let is_cube = (bound.dim & 7) == 3;
        let sdim = match gfx10_dim_to_sdim(bound.dim, false) {
            SDIM_2DMS => SDIM_2D,
            SDIM_2DMS_ARRAY => SDIM_2D_ARRAY,
            other => other,
        };

        let res_u4 = if !is_cube && (s.filter.shadow || !s.filter.gather) {
            self.indexed_emit_sample_typed_val(NUM_F32, sdim, bound, &s)
        } else {
            let zero_u4 = self.b.const_null(uvec4_ty);
            let res_var = self.b.temp_var(uvec4_ty, zero_u4);
            if is_cube {
                let [x, y, z, _] = s.coords;
                let (dir3, slice_f, grad3_opt) = if texels {
                    ([x, y, z], zero_f, None)
                } else {
                    self.indexed_invert_cube_coords(x, y, z, (s.filter.lod == Lod::Gradients).then_some(([s.ddx[0], s.ddx[1]], [s.ddy[0], s.ddy[1]])))
                };
                let (ddx, ddy) = match grad3_opt {
                    Some(([x0, x1, x2], [y0, y1, y2])) => {
                        ([x0, x1, x2, zero_f], [y0, y1, y2, zero_f])
                    }
                    None if texels => (s.ddx, s.ddy),
                    None => ([zero_f; 4], [zero_f; 4]),
                };
                let arr_lbl = self.b.alloc_id();
                let single_lbl = self.b.alloc_id();
                let merge_lbl = self.b.alloc_id();
                self.b.selection_merge(merge_lbl);
                self.b.branch_cond(bound.decoded.is_cube_array, arr_lbl, single_lbl);

                self.b.label(arr_lbl);
                self.invalidate_cache();
                let at = Sample { coords: [dir3[0], dir3[1], dir3[2], slice_f], ddx, ddy, ..s };
                self.indexed_emit_sample_for_sdim(SDIM_CUBE_ARRAY, bound, &at, res_var);
                self.b.branch(merge_lbl);

                self.b.label(single_lbl);
                self.invalidate_cache();
                let at = Sample { coords: [dir3[0], dir3[1], dir3[2], zero_f], ddx, ddy, ..s };
                self.indexed_emit_sample_for_sdim(SDIM_CUBE, bound, &at, res_var);
                self.b.branch(merge_lbl);

                self.b.label(merge_lbl);
                self.invalidate_cache();
            } else {
                self.indexed_emit_sample_for_sdim(sdim, bound, &s, res_var);
            }
            self.b.load(uvec4_ty, res_var)
        };
        self.b.bitcast(vec4_ty, res_u4)
    }

    pub(super) fn indexed_lod(&mut self, bound: &IndexedImage, mut coord_arr: [u32; 4]) -> u32 {
        let vec4_ty = self.b.ty_vec4_f32();
        if self.opts.stage != ShaderStage::Pixel {
            return self.b.const_null(vec4_ty);
        }
        let zero_f = self.b.const_f32(0.0);
        self.b.add_capability(CAP_IMAGE_QUERY);
        let zero_v4 = self.b.const_null(vec4_ty);
        let res_var = self.b.temp_var(vec4_ty, zero_v4);
        if (bound.dim & 7) == 3 {
            if !bound.texels {
                let (dir, _, _) = self.indexed_invert_cube_coords(
                    coord_arr[0],
                    coord_arr[1],
                    coord_arr[2],
                    None,
                );
                coord_arr = [dir[0], dir[1], dir[2], zero_f];
            }
            let ca_lbl = self.b.alloc_id();
            let cu_lbl = self.b.alloc_id();
            let cm_lbl = self.b.alloc_id();
            self.b.selection_merge(cm_lbl);
            self.b.branch_cond(bound.decoded.is_cube_array, ca_lbl, cu_lbl);

            self.b.label(ca_lbl);
            self.invalidate_cache();
            self.indexed_emit_query_lod(SDIM_CUBE_ARRAY, bound, coord_arr, res_var);
            self.b.branch(cm_lbl);

            self.b.label(cu_lbl);
            self.invalidate_cache();
            self.indexed_emit_query_lod(SDIM_CUBE, bound, coord_arr, res_var);
            self.b.branch(cm_lbl);

            self.b.label(cm_lbl);
            self.invalidate_cache();
        } else {
            let sdim = match gfx10_dim_to_sdim(bound.dim, false) {
                SDIM_2DMS => SDIM_2D,
                SDIM_2DMS_ARRAY => SDIM_2D_ARRAY,
                other => other,
            };
            self.indexed_emit_query_lod(sdim, bound, coord_arr, res_var);
        }
        self.b.load(vec4_ty, res_var)
    }

    pub(super) fn indexed_resinfo(&mut self, bound: &IndexedImage, addr_words: &[u32]) -> u32 {
        self.b.add_capability(CAP_IMAGE_QUERY);
        let uvec4_ty = self.b.ty_uvec4();
        let zero_u = self.b.const_u32(0);
        let raw_x = addr_words.first().copied().unwrap_or(zero_u);
        let fn_id = self.get_or_emit_indexed_img_resinfo_fn(bound.dim & 7, bound.non_uniform, bound.storage);
        self.b.func_call(uvec4_ty, fn_id, &[bound.handle[0], bound.handle[1], raw_x])
    }

    pub(super) fn indexed_load(&mut self, bound: &IndexedImage, has_mip: bool, coord_arr: [u32; 4], lod_or_sample: u32) -> u32 {
        let uvec4_ty = self.b.ty_uvec4();
        let vec4_ty = self.b.ty_vec4_f32();
        let ivec4_ty = self.b.ty_ivec4();
        let coord4 = self.b.composite_construct(ivec4_ty, &coord_arr);
        let fn_id = self.get_or_emit_indexed_img_load_fn(bound.dim & 7, has_mip, bound.non_uniform, bound.storage);
        let res_u4 = self
            .b
            .func_call(uvec4_ty, fn_id, &[bound.handle[0], bound.handle[1], coord4, lod_or_sample]);
        self.b.bitcast(vec4_ty, res_u4)
    }

    pub(super) fn indexed_store(&mut self, bound: &IndexedImage, coord_arr: [u32; 4], sample: u32, data_f4: u32) {
        let udim = gfx10_dim_to_udim(bound.dim);
        let active = self.exec_active();
        let ivec4_ty = self.b.ty_ivec4();
        let void_ty = self.b.ty_void();
        let coord4 = self.b.composite_construct(ivec4_ty, &coord_arr);
        let is_ms = matches!(bound.dim & 7, 6 | 7);
        let fn_id = self.get_or_emit_indexed_img_store_fn(udim, is_ms, bound.non_uniform);
        self.b
            .func_call(void_ty, fn_id, &[active, bound.handle[0], bound.handle[1], coord4, sample, data_f4]);
    }

    pub(super) fn indexed_atomic(
        &mut self,
        bound: &IndexedImage,
        coord_arr: [u32; 4],
        sample: u32,
        op_kind: u32,
        data0: u32,
        data1: u32,
    ) -> u32 {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let zero_u = self.b.const_u32(0);
        let udim = gfx10_dim_to_udim(bound.dim);
        let non_null = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[bound.decoded.atomic_slot, zero_u]);
        let res_var = self.b.temp_var(u32_ty, zero_u);

        self.emit_guarded(|ctx| {
            let do_lbl = ctx.b.alloc_id();
            let done_lbl = ctx.b.alloc_id();
            ctx.b.selection_merge(done_lbl);
            ctx.b.branch_cond(non_null, do_lbl, done_lbl);

            ctx.b.label(do_lbl);
            ctx.invalidate_cache();
            ctx.indexed_emit_uav_atomic(
                udim,
                &bound.decoded,
                bound.non_uniform,
                coord_arr,
                sample,
                op_kind,
                data0,
                data1,
                res_var,
            );
            ctx.b.branch(done_lbl);

            ctx.b.label(done_lbl);
            ctx.invalidate_cache();
        });
        res_var
    }

    fn get_or_emit_indexed_img_resinfo_fn(&mut self, dim_kind: u8, non_uniform: bool, storage: Option<bool>) -> u32 {
        let key = (dim_kind, non_uniform, storage);
        if let Some(&fn_id) = self.indexed_img_resinfo_fns.get(&key) {
            return fn_id;
        }
        let u32_ty = self.b.ty_u32();
        let f32_ty = self.b.ty_f32();
        let bool_ty = self.b.ty_bool();
        let uvec4_ty = self.b.ty_uvec4();

        let saved_cache = std::mem::take(&mut self.cache);
        let (state, p) = self.b.begin_helper_function(
            "indexed image resinfo",
            uvec4_ty,
            &[u32_ty, u32_ty, u32_ty],
            FUNC_CONTROL_NONE,
        );

        let is_cube = dim_kind == 3;
        let img_h = self.decode_indexed_image_handle([p[0], p[1]], true, true, false, true, is_cube);
        let raw_x = p[2];
        let one_f_bits = self.b.const_u32(0x3F80_0000);
        let is_fl = self
            .b
            .emit_res(OP_U_GREATER_THAN_EQUAL, bool_ty, &[raw_x, one_f_bits]);
        let fl_x = self.b.bitcast(f32_ty, raw_x);
        let fl_u = self.b.emit_res(OP_CONVERT_F_TO_U, u32_ty, &[fl_x]);
        let lod_u = self.b.select(u32_ty, is_fl, fl_u, raw_x);

        let zero_u4 = self.b.const_null(uvec4_ty);
        let res_var = self.b.temp_var(uvec4_ty, zero_u4);
        let valid_lbl = self.b.alloc_id();
        let done_lbl = self.b.alloc_id();
        self.b.selection_merge(done_lbl);
        self.b.branch_cond(img_h.valid, valid_lbl, done_lbl);

        self.b.label(valid_lbl);
        self.invalidate_cache();

        let uav_lbl = self.b.alloc_id();
        let srv_lbl = self.b.alloc_id();
        let inner_merge = self.b.alloc_id();
        self.b.selection_merge(inner_merge);
        let use_storage = storage.map_or(img_h.is_uav, |uav| self.b.const_bool(uav));
        self.b.branch_cond(use_storage, uav_lbl, srv_lbl);

        self.b.label(uav_lbl);
        self.invalidate_cache();
        let udim = gfx10_dim_to_udim(dim_kind);
        self.indexed_emit_uav_resinfo(udim, &img_h, non_uniform, res_var);
        self.b.branch(inner_merge);

        self.b.label(srv_lbl);
        self.invalidate_cache();
        if is_cube {
            let ca_lbl = self.b.alloc_id();
            let cu_lbl = self.b.alloc_id();
            let cm_lbl = self.b.alloc_id();
            self.b.selection_merge(cm_lbl);
            self.b.branch_cond(img_h.is_cube_array, ca_lbl, cu_lbl);

            self.b.label(ca_lbl);
            self.invalidate_cache();
            self.indexed_emit_srv_resinfo(SDIM_CUBE_ARRAY, &img_h, lod_u, non_uniform, res_var);
            self.b.branch(cm_lbl);

            self.b.label(cu_lbl);
            self.invalidate_cache();
            self.indexed_emit_srv_resinfo(SDIM_CUBE, &img_h, lod_u, non_uniform, res_var);
            self.b.branch(cm_lbl);

            self.b.label(cm_lbl);
            self.invalidate_cache();
        } else {
            let sdim = gfx10_dim_to_sdim(dim_kind, false);
            self.indexed_emit_srv_resinfo(sdim, &img_h, lod_u, non_uniform, res_var);
        }
        self.b.branch(inner_merge);

        self.b.label(inner_merge);
        self.invalidate_cache();
        self.b.branch(done_lbl);

        self.b.label(done_lbl);
        self.invalidate_cache();

        let res_v4 = self.b.load(uvec4_ty, res_var);
        self.b.ret_val(res_v4);
        let fn_id = self.b.end_helper_function(state);
        let suffix = if non_uniform { "_nu" } else { "" };
        self.b.name(fn_id, &format!("indexed_img_resinfo_d{dim_kind}{suffix}"));
        self.invalidate_cache();
        self.cache = saved_cache;
        self.indexed_img_resinfo_fns.insert(key, fn_id);
        fn_id
    }

    fn get_or_emit_indexed_img_load_fn(
        &mut self,
        dim_kind: u8,
        has_mip: bool,
        non_uniform: bool,
        storage: Option<bool>,
    ) -> u32 {
        let is_ms = matches!(dim_kind, 6 | 7);
        let storage = if has_mip || is_ms { Some(false) } else { storage };
        let key = (dim_kind, has_mip, non_uniform, storage);
        if let Some(&fn_id) = self.indexed_img_load_fns.get(&key) {
            return fn_id;
        }
        let u32_ty = self.b.ty_u32();
        let i32_ty = self.b.ty_i32();
        let ivec4_ty = self.b.ty_ivec4();
        let uvec4_ty = self.b.ty_uvec4();

        let saved_cache = std::mem::take(&mut self.cache);
        let (state, p) = self.b.begin_helper_function(
            "indexed image load",
            uvec4_ty,
            &[u32_ty, u32_ty, ivec4_ty, i32_ty],
            FUNC_CONTROL_NONE,
        );

        let zero_i = self.b.const_i32(0);
        let need_uav = storage != Some(false);
        let img_h = self.decode_indexed_image_handle([p[0], p[1]], storage != Some(true), need_uav, false, true, false);
        let fetch_sdim = match dim_kind {
            3 => SDIM_2D_ARRAY,
            _ => gfx10_dim_to_sdim(dim_kind, false),
        };
        let udim = gfx10_dim_to_udim(dim_kind);
        let max_coord_n = sdim_fetch_coord_count(fetch_sdim).max(if need_uav {
            udim_coord_count(udim)
        } else {
            0
        });
        let mut coord_arr = [zero_i; 4];
        for (i, slot) in coord_arr.iter_mut().take(max_coord_n).enumerate() {
            *slot = self.b.composite_extract(i32_ty, p[2], i as u32);
        }
        let lod_or_sample = p[3];

        let zero_u4 = self.b.const_null(uvec4_ty);
        let res_var = self.b.temp_var(uvec4_ty, zero_u4);

        if storage == Some(false) {
            self.indexed_emit_fetch_dispatch(
                fetch_sdim,
                &img_h,
                non_uniform,
                coord_arr,
                if has_mip || is_ms { lod_or_sample } else { zero_i },
                is_ms,
                res_var,
            );
        } else if storage == Some(true) {
            self.indexed_emit_uav_read_dispatch(udim, &img_h, non_uniform, coord_arr, zero_i, false, res_var);
        } else {
            let uav_lbl = self.b.alloc_id();
            let srv_lbl = self.b.alloc_id();
            let merge_lbl = self.b.alloc_id();
            self.b.selection_merge(merge_lbl);
            self.b.branch_cond(img_h.is_uav, uav_lbl, srv_lbl);

            self.b.label(uav_lbl);
            self.invalidate_cache();
            self.indexed_emit_uav_read_dispatch(
                udim,
                &img_h,
                non_uniform,
                coord_arr,
                zero_i,
                false,
                res_var,
            );
            self.b.branch(merge_lbl);

            self.b.label(srv_lbl);
            self.invalidate_cache();
            self.indexed_emit_fetch_dispatch(
                fetch_sdim,
                &img_h,
                non_uniform,
                coord_arr,
                zero_i,
                false,
                res_var,
            );
            self.b.branch(merge_lbl);

            self.b.label(merge_lbl);
            self.invalidate_cache();
        }

        let res_u4 = self.b.load(uvec4_ty, res_var);
        self.b.ret_val(res_u4);
        let fn_id = self.b.end_helper_function(state);
        self.b.name(
            fn_id,
            &format!(
                "indexed_img_load_d{dim_kind}{}{}{}",
                if has_mip { "_m" } else { "" },
                if is_ms { "_ms" } else { "" },
                if non_uniform { "_nu" } else { "" },
            ),
        );
        self.invalidate_cache();
        self.cache = saved_cache;
        self.indexed_img_load_fns.insert(key, fn_id);
        fn_id
    }

    fn get_or_emit_indexed_img_store_fn(&mut self, udim: u32, is_ms: bool, non_uniform: bool) -> u32 {
        let key = (udim, is_ms, non_uniform);
        if let Some(&fn_id) = self.indexed_img_store_fns.get(&key) {
            return fn_id;
        }
        let void_ty = self.b.ty_void();
        let bool_ty = self.b.ty_bool();
        let u32_ty = self.b.ty_u32();
        let i32_ty = self.b.ty_i32();
        let ivec4_ty = self.b.ty_ivec4();
        let vec4_ty = self.b.ty_vec4_f32();

        let saved_cache = std::mem::take(&mut self.cache);
        let (state, p) = self.b.begin_helper_function(
            "indexed image store",
            void_ty,
            &[bool_ty, u32_ty, u32_ty, ivec4_ty, i32_ty, vec4_ty],
            FUNC_CONTROL_NONE,
        );

        let zero_u = self.b.const_u32(0);
        let zero_i = self.b.const_i32(0);
        let img_h = self.decode_indexed_image_handle([p[1], p[2]], false, true, false, true, false);
        let coord_n = udim_coord_count(udim);
        let mut coord_arr = [zero_i; 4];
        for (i, slot) in coord_arr.iter_mut().take(coord_n).enumerate() {
            *slot = self.b.composite_extract(i32_ty, p[3], i as u32);
        }

        let non_null = self
            .b
            .emit_res(OP_I_NOT_EQUAL, bool_ty, &[img_h.uav_slot, zero_u]);
        let do_write = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[p[0], non_null]);
        let write_lbl = self.b.alloc_id();
        let done_lbl = self.b.alloc_id();
        self.b.selection_merge(done_lbl);
        self.b.branch_cond(do_write, write_lbl, done_lbl);

        self.b.label(write_lbl);
        self.invalidate_cache();
        if udim == UDIM_2D_ARRAY {
            // The title fills its lamps' shadow maps with array stores through plain 2D views, and each shape has its
            // own table: the view's slot in the array table is another image.
            let shape_mask = self.b.const_u32(0xF);
            let shape = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[p[1], shape_mask]);
            let sdim_2d = self.b.const_u32(SDIM_2D);
            let plain = self.b.emit_res(OP_I_EQUAL, bool_ty, &[shape, sdim_2d]);
            let [plain_lbl, array_lbl, merge_lbl] = [(); 3].map(|()| self.b.alloc_id());
            self.b.selection_merge(merge_lbl);
            self.b.branch_cond(plain, plain_lbl, array_lbl);
            for (label, udim) in [(plain_lbl, UDIM_2D), (array_lbl, UDIM_2D_ARRAY)] {
                self.b.label(label);
                self.invalidate_cache();
                self.indexed_emit_uav_write_dispatch(udim, &img_h, non_uniform, coord_arr, p[4], is_ms, p[5]);
                self.b.branch(merge_lbl);
            }
            self.b.label(merge_lbl);
            self.invalidate_cache();
        } else {
            self.indexed_emit_uav_write_dispatch(udim, &img_h, non_uniform, coord_arr, p[4], is_ms, p[5]);
        }
        self.b.branch(done_lbl);

        self.b.label(done_lbl);
        self.invalidate_cache();
        self.b.ret();

        let fn_id = self.b.end_helper_function(state);
        self.b.name(
            fn_id,
            &format!(
                "indexed_img_store_u{udim}{}{}",
                if is_ms { "_ms" } else { "" },
                if non_uniform { "_nu" } else { "" },
            ),
        );
        self.invalidate_cache();
        self.cache = saved_cache;
        self.indexed_img_store_fns.insert(key, fn_id);
        fn_id
    }

    pub(super) fn d16_integer_class(&mut self, desc: ImageDesc, d16: bool) -> Option<(u32, u32)> {
        let ImageDesc::Indexed(bound) = desc else { return None };
        d16.then(|| {
            let class = bound.decoded.num_class;
            let ty = self.b.ty_bool();
            let unsigned = self.b.const_u32(NUM_U32);
            let signed = self.b.const_u32(NUM_I32);
            let is_uint = self.b.emit_res(OP_I_EQUAL, ty, &[class, unsigned]);
            let is_sint = self.b.emit_res(OP_I_EQUAL, ty, &[class, signed]);
            let is_int = self.b.emit_res(OP_LOGICAL_OR, ty, &[is_uint, is_sint]);
            (is_int, is_sint)
        })
    }

    fn decode_indexed_image_handle(
        &mut self,
        [header, slots]: [u32; 2],
        need_srv: bool,
        need_uav: bool,
        need_atomic: bool,
        need_num_class: bool,
        need_cube_array: bool,
    ) -> DecodedImgHandle {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let c_false = self.b.const_bool(false);
        // A sampled-only instruction must not use a storage slot as a sampled index.
        let tag_mask = if need_srv && !need_uav {
            0xFFFF_0000 | IMG_FLAG_IS_UAV
        } else {
            0xFFFF_0000
        };
        let mask = self.b.const_u32(tag_mask);
        let tag = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[header, mask]);
        let magic = self.b.const_u32(IMG_MAGIC_HI << 16);
        let valid = self.b.emit_res(OP_I_EQUAL, bool_ty, &[tag, magic]);

        let srv_slot = if need_srv {
            self.b.select(u32_ty, valid, slots, zero)
        } else {
            zero
        };
        let is_uav = if need_uav || need_atomic {
            let uav_bit = self.b.const_u32(IMG_FLAG_IS_UAV);
            let uav_and = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[header, uav_bit]);
            let uav_nz = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[uav_and, zero]);
            self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[valid, uav_nz])
        } else {
            c_false
        };
        let uav_slot = if need_uav {
            let mask = self.b.const_u32(MAX_STORAGE_IMAGES - 1);
            let slot = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[slots, mask]);
            self.b.select(u32_ty, is_uav, slot, zero)
        } else {
            zero
        };
        let atomic_slot = if need_atomic {
            let mask = self.b.const_u32(MAX_STORAGE_IMAGES - 1);
            let shift = self.b.const_u32(16);
            let high = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[slots, shift]);
            let slot = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[high, mask]);
            self.b.select(u32_ty, is_uav, slot, zero)
        } else {
            zero
        };

        let num_class = if need_num_class {
            let c4 = self.b.const_u32(4);
            let c3 = self.b.const_u32(3);
            let nc_raw = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[header, c4]);
            let nc_masked = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[nc_raw, c3]);
            self.b.select(u32_ty, valid, nc_masked, zero)
        } else {
            zero
        };

        let is_cube_array = if need_cube_array {
            let ca_bit = self.b.const_u32(IMG_FLAG_IS_CUBE_ARRAY);
            let ca_and = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[header, ca_bit]);
            let ca_nz = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[ca_and, zero]);
            self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[valid, ca_nz])
        } else {
            c_false
        };

        DecodedImgHandle {
            valid,
            srv_slot,
            uav_slot,
            atomic_slot,
            num_class,
            is_uav,
            is_cube_array,
        }
    }

    fn decode_indexed_sampler_handle(&mut self, s0: u32, s1: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let magic = self.b.const_u32(SAMP_MAGIC);
        let valid = self.b.emit_res(OP_I_EQUAL, bool_ty, &[s0, magic]);
        let max_s = self.b.const_u32(MAX_SAMPLERS - 1);
        let clamped = self.b.glsl(u32_ty, GLSL_U_MIN, &[s1, max_s]);
        self.b.select(u32_ty, valid, clamped, zero)
    }

    fn intern_indexed_literal_sampler(&mut self, ssharp: [u32; 4], compare: bool) -> u32 {
        for &(existing, compared, spec_id) in &self.indexed_literal_samplers {
            if existing == ssharp && compared == compare {
                return spec_id;
            }
        }
        let spec_idx = self.indexed_literal_samplers.len() as u32;
        let id = self.b.spec_const_u32(spec_idx, 0);
        self.indexed_literal_samplers.push((ssharp, compare, id));
        id
    }

    fn indexed_classes(&mut self, class: u32, storage: bool, packed: bool, mut emit: impl FnMut(&mut Self, u32)) {
        let native = self.opts.nvk_constants();
        if native && !packed {
            emit(self, NUM_F32);
            return;
        }
        let float = self.b.alloc_id();
        let mut cases = Vec::with_capacity(3);
        if !native {
            cases.push((NUM_U32, self.b.alloc_id()));
            cases.push((NUM_I32, self.b.alloc_id()));
        }
        if packed {
            cases.push((UAV_B5G5R5A1, self.b.alloc_id()));
        } else if storage {
            cases.push((UAV_B5G5R5A1, cases[0].1));
        }
        let merge = self.b.alloc_id();
        self.b.selection_merge(merge);
        self.b.switch(class, float, &cases);
        if storage && !packed {
            cases.pop();
        }
        for (kind, label) in std::iter::once((NUM_F32, float)).chain(cases) {
            self.b.label(label);
            self.invalidate_cache();
            emit(self, kind);
            self.b.branch(merge);
        }
        self.b.label(merge);
        self.invalidate_cache();
    }

    fn indexed_load_sampled_image(
        &mut self,
        num_class: u32,
        sdim: u32,
        image: &DecodedImgHandle,
        non_uniform: bool,
    ) -> (u32, u32) {
        let slot = image.srv_slot;
        let u32_ty = self.b.ty_u32();
        let mask = self.b.const_u32(IMG_SLOT_MASK);
        let slot = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[slot, mask]);
        let max_srv = self.b.const_u32(sampled_binding_capacity(num_class, sdim) - 1);
        let slot = self.b.glsl(u32_ty, GLSL_U_MIN, &[slot, max_srv]);
        let slot = if self.opts.nvk_constants() {
            self.b.nvk_image_slot(slot, image.num_class, NUM_F32)
        } else {
            slot
        };
        let (arr_var, img_ty) = self.b.indexed_sampled_image_array_var(num_class, sdim);
        let idx = if non_uniform {
            self.b.add_capability(CAP_SHADER_NON_UNIFORM);
            self.b.add_capability(CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
            let c = self.b.emit_res(OP_COPY_OBJECT, u32_ty, &[slot]);
            self.b.decorate(c, DEC_NON_UNIFORM, &[]);
            c
        } else {
            slot
        };
        let ptr_ty = self.b.ty_ptr(SC_UNIFORM_CONSTANT, img_ty);
        let ptr = self.b.access_chain(ptr_ty, arr_var, &[idx]);
        if non_uniform {
            self.b.decorate(ptr, DEC_NON_UNIFORM, &[]);
        }
        let img = self.b.load(img_ty, ptr);
        if non_uniform {
            self.b.decorate(img, DEC_NON_UNIFORM, &[]);
        }
        (img, img_ty)
    }

    fn indexed_load_sampler(&mut self, slot: u32, non_uniform: bool) -> u32 {
        let u32_ty = self.b.ty_u32();
        let arr_var = self.b.indexed_sampler_array_var();
        let samp_ty = self.b.ty_sampler();
        let idx = if non_uniform {
            self.b.add_capability(CAP_SHADER_NON_UNIFORM);
            self.b.add_capability(CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
            let c = self.b.emit_res(OP_COPY_OBJECT, u32_ty, &[slot]);
            self.b.decorate(c, DEC_NON_UNIFORM, &[]);
            c
        } else {
            slot
        };
        let ptr_ty = self.b.ty_ptr(SC_UNIFORM_CONSTANT, samp_ty);
        let ptr = self.b.access_chain(ptr_ty, arr_var, &[idx]);
        if non_uniform {
            self.b.decorate(ptr, DEC_NON_UNIFORM, &[]);
        }
        let samp = self.b.load(samp_ty, ptr);
        if non_uniform {
            self.b.decorate(samp, DEC_NON_UNIFORM, &[]);
        }
        samp
    }

    fn indexed_make_sampled_image(
        &mut self,
        img: u32,
        img_ty: u32,
        samp: u32,
        non_uniform: bool,
    ) -> u32 {
        let si_ty = self.b.ty_sampled_image(img_ty);
        let si = self.b.emit_res(OP_SAMPLED_IMAGE, si_ty, &[img, samp]);
        if non_uniform {
            self.b.decorate(si, DEC_NON_UNIFORM, &[]);
        }
        si
    }

    fn indexed_storage_image_ptr(
        &mut self,
        ufam: u32,
        udim: u32,
        slot: u32,
        non_uniform: bool,
    ) -> (u32, u32) {
        let u32_ty = self.b.ty_u32();
        let (arr_var, img_ty) = self.b.indexed_storage_image_array_var(ufam, udim);
        let idx = if non_uniform {
            self.b.add_capability(CAP_SHADER_NON_UNIFORM);
            self.b.add_capability(CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
            let c = self.b.emit_res(OP_COPY_OBJECT, u32_ty, &[slot]);
            self.b.decorate(c, DEC_NON_UNIFORM, &[]);
            c
        } else {
            slot
        };
        let ptr_ty = self.b.ty_ptr(SC_UNIFORM_CONSTANT, img_ty);
        let ptr = self.b.access_chain(ptr_ty, arr_var, &[idx]);
        if non_uniform {
            self.b.decorate(ptr, DEC_NON_UNIFORM, &[]);
        }
        (ptr, img_ty)
    }

    fn indexed_load_storage_image(
        &mut self,
        ufam: u32,
        udim: u32,
        image: &DecodedImgHandle,
        non_uniform: bool,
    ) -> u32 {
        let slot = if self.opts.nvk_constants() && ufam == UFAM_F32_UNKNOWN {
            self.b.nvk_image_slot(image.uav_slot, image.num_class, NUM_U32)
        } else {
            image.uav_slot
        };
        let (ptr, img_ty) = self.indexed_storage_image_ptr(ufam, udim, slot, non_uniform);
        let img = self.b.load(img_ty, ptr);
        if non_uniform {
            self.b.decorate(img, DEC_NON_UNIFORM, &[]);
        }
        img
    }

    #[allow(clippy::type_complexity)]
    fn indexed_invert_cube_coords(
        &mut self,
        u: u32,
        v: u32,
        z: u32,
        grads: Option<([u32; 2], [u32; 2])>,
    ) -> ([u32; 3], u32, Option<([u32; 3], [u32; 3])>) {
        let f32_ty = self.b.ty_f32();
        let i32_ty = self.b.ty_i32();
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();

        let f_1_5 = self.b.const_f32(1.5);
        let f_2 = self.b.const_f32(2.0);
        let f_1 = self.b.const_f32(1.0);
        let f_n1 = self.b.const_f32(-1.0);
        let f_0 = self.b.const_f32(0.0);

        let du = self.b.emit_res(OP_F_SUB, f32_ty, &[u, f_1_5]);
        let dv = self.b.emit_res(OP_F_SUB, f32_ty, &[v, f_1_5]);
        let s = self.b.emit_res(OP_F_MUL, f32_ty, &[du, f_2]);
        let t = self.b.emit_res(OP_F_MUL, f32_ty, &[dv, f_2]);
        let ns = self.b.emit_res(OP_F_NEGATE, f32_ty, &[s]);
        let nt = self.b.emit_res(OP_F_NEGATE, f32_ty, &[t]);

        let z_floor = self.b.glsl(f32_ty, GLSL_FLOOR, &[z]);
        let z_i = self.b.emit_res(OP_CONVERT_F_TO_S, i32_ty, &[z_floor]);
        let z_u = self.b.bitcast(u32_ty, z_i);
        let c7 = self.b.const_u32(7);
        let c3 = self.b.const_u32(3);
        let face = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[z_u, c7]);
        let slice_u = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[z_u, c3]);
        let slice_f = self.b.emit_res(OP_CONVERT_U_TO_F, f32_ty, &[slice_u]);

        let select_face = |ctx: &mut Self, v0: u32, v1: u32, v2: u32, v3: u32, v4: u32, v5: u32| {
            let eq = |ctx: &mut Self, k: u32| {
                let ck = ctx.b.const_u32(k);
                ctx.b.emit_res(OP_I_EQUAL, bool_ty, &[face, ck])
            };
            let is0 = eq(ctx, 0);
            let is1 = eq(ctx, 1);
            let is2 = eq(ctx, 2);
            let is3 = eq(ctx, 3);
            let is4 = eq(ctx, 4);
            let r = ctx.b.select(f32_ty, is4, v4, v5);
            let r = ctx.b.select(f32_ty, is3, v3, r);
            let r = ctx.b.select(f32_ty, is2, v2, r);
            let r = ctx.b.select(f32_ty, is1, v1, r);
            ctx.b.select(f32_ty, is0, v0, r)
        };

        let dx = select_face(self, f_1, f_n1, s, s, s, ns);
        let dy = select_face(self, nt, nt, f_1, f_n1, nt, nt);
        let dz = select_face(self, ns, s, t, nt, f_1, f_n1);

        let grad3 = grads.map(|(ddx2, ddy2)| {
            let map_g = |ctx: &mut Self, g: [u32; 2]| {
                let gs = ctx.b.emit_res(OP_F_MUL, f32_ty, &[g[0], f_2]);
                let gt = ctx.b.emit_res(OP_F_MUL, f32_ty, &[g[1], f_2]);
                let ngs = ctx.b.emit_res(OP_F_NEGATE, f32_ty, &[gs]);
                let ngt = ctx.b.emit_res(OP_F_NEGATE, f32_ty, &[gt]);
                let gx = select_face(ctx, f_0, f_0, gs, gs, gs, ngs);
                let gy = select_face(ctx, ngt, ngt, f_0, f_0, ngt, ngt);
                let gz = select_face(ctx, ngs, gs, gt, ngt, f_0, f_0);
                [gx, gy, gz]
            };
            let gx = map_g(self, ddx2);
            let gy = map_g(self, ddy2);
            (gx, gy)
        });

        ([dx, dy, dz], slice_f, grad3)
    }

    fn indexed_emit_sample_for_sdim(&mut self, sdim: u32, bound: &IndexedImage, s: &Sample, res_var: u32) {
        if s.filter.shadow || !s.filter.gather {
            let texel = self.indexed_emit_sample_typed_val(NUM_F32, sdim, bound, s);
            self.b.store(res_var, texel);
            return;
        }
        self.indexed_classes(bound.decoded.num_class, false, false, |ctx, nc| {
            let texel = ctx.indexed_emit_sample_typed_val(nc, sdim, bound, s);
            ctx.b.store(res_var, texel);
        });
    }

    fn indexed_emit_sample_typed_val(&mut self, num_class: u32, sdim: u32, bound: &IndexedImage, s: &Sample) -> u32 {
        let Sample { coords: mut coord_arr, ddx: mut ddx_arr, ddy: mut ddy_arr, offset: offset_packed, .. } = *s;
        let Sample { filter, dref: dref_f, min_lod: min_lod_f, .. } = *s;
        let Filter { gather: is_gather, shadow: is_shadow, lod, .. } = filter;
        let texels = bound.texels;
        let is_fragment = self.opts.stage == ShaderStage::Pixel;
        let has_grad = lod == Lod::Gradients;
        let has_bias = lod == Lod::Bias && is_fragment && !texels;
        let has_explicit_lod = matches!(lod, Lod::Level | Lod::Zero) || texels || !(is_fragment || is_gather || has_grad);
        let has_min_lod = filter.clamp && !texels;
        let lod_f = if lod == Lod::Level && !texels { s.lod } else { self.b.const_f32(0.0) };
        let f32_ty = self.b.ty_f32();
        let u32_ty = self.b.ty_u32();
        let i32_ty = self.b.ty_i32();
        let uvec4_ty = self.b.ty_uvec4();
        let vec4_ty = self.b.ty_vec4_f32();
        let (img, img_ty) =
            self.indexed_load_sampled_image(num_class, sdim, &bound.decoded, bound.non_uniform);

        let spatial = sdim_spatial_count(sdim);
        let coord_n = sdim_sample_coord_count(sdim);
        let is_cube = matches!(sdim, SDIM_CUBE | SDIM_CUBE_ARRAY);
        let supports_offset = !is_cube;
        let texel_size = texels.then(|| {
            self.indexed_normalize_texels(
                img,
                sdim,
                &mut coord_arr,
                has_grad.then_some((&mut ddx_arr, &mut ddy_arr)),
                offset_packed,
            )
        });
        let samp = self.indexed_load_sampler(bound.sampler, bound.sampler_non_uniform);
        let si = self.indexed_make_sampled_image(
            img,
            img_ty,
            samp,
            bound.non_uniform || bound.sampler_non_uniform,
        );

        let mut const_off_id: Option<u32> = None;
        let mut dyn_off_id: Option<u32> = None;
        if supports_offset && let Some(off_w) = offset_packed {
            if let Some(packed_const) = self.b.const_u32_val(off_w) {
                const_off_id = Some(self.indexed_const_offset_ivec(packed_const, spatial));
            } else if is_gather {
                self.b.add_capability(CAP_IMAGE_GATHER_EXTENDED);
                dyn_off_id = Some(self.indexed_dyn_offset_ivec(off_w, spatial));
            } else {
                self.b.add_capability(CAP_IMAGE_QUERY);
                let c0 = self.b.const_u32(0);
                let sz_n = sdim_query_size_count(sdim);
                let sz_ty = self.indexed_uvec_ty(sz_n);
                let sz = texel_size.unwrap_or_else(|| {
                    self.b.emit_res(OP_IMAGE_QUERY_SIZE_LOD, sz_ty, &[img, c0])
                });
                let f1 = self.b.const_f32(1.0);
                for (i, shift) in [0u32, 8, 16].into_iter().take(spatial).enumerate() {
                    let sh_c = self.b.const_u32(shift);
                    let w6 = self.b.const_u32(6);
                    let off_u = self.b.emit_res(OP_BITFIELD_S_EXTRACT, u32_ty, &[off_w, sh_c, w6]);
                    let off_i = self.b.bitcast(i32_ty, off_u);
                    let off_f = self.b.emit_res(OP_CONVERT_S_TO_F, f32_ty, &[off_i]);
                    let dim_u = if sz_n == 1 {
                        sz
                    } else {
                        self.b.composite_extract(u32_ty, sz, i as u32)
                    };
                    let dim_f = self.b.emit_res(OP_CONVERT_U_TO_F, f32_ty, &[dim_u]);
                    let dim_safe = self.b.glsl(f32_ty, GLSL_F_MAX, &[dim_f, f1]);
                    let delta = self.b.emit_res(OP_F_DIV, f32_ty, &[off_f, dim_safe]);
                    coord_arr[i] = self.b.emit_res(OP_F_ADD, f32_ty, &[coord_arr[i], delta]);
                }
            }
        }

        let coord_v = self.indexed_pack_fvec(&coord_arr[..coord_n]);

        let ret_elem_ty = match num_class {
            NUM_U32 => u32_ty,
            NUM_I32 => i32_ty,
            _ => f32_ty,
        };
        let ret_vec4_ty = self.b.ty_vec(ret_elem_ty, 4);

        let gather_lod = is_gather
            && has_explicit_lod
            && !has_grad
            && matches!(sdim, SDIM_2D | SDIM_2D_ARRAY)
            && lod_f != self.b.const_f32(0.0);
        if gather_lod {
            self.indexed_gather_at_level(bound, img, si, sdim, &coord_arr, lod_f, offset_packed, s.component as i32, is_shadow, dref_f, ret_elem_ty)
        } else if is_gather {
            let mut op_mask = IMG_OP_NONE;
            let mut op_args: Vec<u32> = Vec::new();
            if let Some(co) = const_off_id {
                op_mask |= IMG_OP_CONST_OFFSET;
                op_args.push(co);
            } else if let Some(doff) = dyn_off_id {
                op_mask |= IMG_OP_OFFSET;
                op_args.push(doff);
            }
            if is_shadow {
                let mut ops = vec![si, coord_v, dref_f];
                if op_mask != IMG_OP_NONE {
                    ops.push(op_mask);
                    ops.extend_from_slice(&op_args);
                }
                let r = self.b.emit_res(OP_IMAGE_DREF_GATHER, vec4_ty, &ops);
                self.b.bitcast(uvec4_ty, r)
            } else {
                let comp_i = self.b.const_i32(s.component as i32);
                let mut ops = vec![si, coord_v, comp_i];
                if op_mask != IMG_OP_NONE {
                    ops.push(op_mask);
                    ops.extend_from_slice(&op_args);
                }
                let r = self.b.emit_res(OP_IMAGE_GATHER, ret_vec4_ty, &ops);
                if ret_vec4_ty == uvec4_ty {
                    r
                } else {
                    self.b.bitcast(uvec4_ty, r)
                }
            }
        } else {
            let explicit = has_grad || has_explicit_lod;
            let mut op_mask = IMG_OP_NONE;
            let mut op_args: Vec<u32> = Vec::new();

            if !explicit && has_bias {
                op_mask |= IMG_OP_BIAS;
                op_args.push(s.lod);
            }
            if explicit && !has_grad {
                op_mask |= IMG_OP_LOD;
                op_args.push(lod_f);
            }
            if has_grad {
                op_mask |= IMG_OP_GRAD;
                let ddx_v = self.indexed_pack_fvec(&ddx_arr[..spatial]);
                let ddy_v = self.indexed_pack_fvec(&ddy_arr[..spatial]);
                op_args.push(ddx_v);
                op_args.push(ddy_v);
            }
            if let Some(co) = const_off_id {
                op_mask |= IMG_OP_CONST_OFFSET;
                op_args.push(co);
            }
            if has_min_lod && (!explicit || has_grad) {
                self.b.add_capability(CAP_MIN_LOD);
                op_mask |= IMG_OP_MIN_LOD;
                op_args.push(min_lod_f);
            }

            if is_shadow {
                let spv_op = if explicit {
                    OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
                } else {
                    OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
                };
                let mut ops = vec![si, coord_v, dref_f];
                if op_mask != IMG_OP_NONE {
                    ops.push(op_mask);
                    ops.extend_from_slice(&op_args);
                }
                let s_f = self.b.emit_res(spv_op, f32_ty, &ops);
                let z_f = self.b.const_f32(0.0);
                let v4 = self.b.composite_construct(vec4_ty, &[s_f, z_f, z_f, z_f]);
                self.b.bitcast(uvec4_ty, v4)
            } else {
                let spv_op = if explicit {
                    OP_IMAGE_SAMPLE_EXPLICIT_LOD
                } else {
                    OP_IMAGE_SAMPLE_IMPLICIT_LOD
                };
                let mut ops = vec![si, coord_v];
                if op_mask != IMG_OP_NONE {
                    ops.push(op_mask);
                    ops.extend_from_slice(&op_args);
                }
                let r = self.b.emit_res(spv_op, ret_vec4_ty, &ops);
                if ret_vec4_ty == uvec4_ty {
                    r
                } else {
                    self.b.bitcast(uvec4_ty, r)
                }
            }
        }
    }

    fn indexed_normalize_texels(
        &mut self,
        img: u32,
        sdim: u32,
        coord: &mut [u32; 4],
        mut grads: Option<(&mut [u32; 4], &mut [u32; 4])>,
        offset_packed: Option<u32>,
    ) -> u32 {
        self.b.add_capability(CAP_IMAGE_QUERY);
        let level_zero = self.b.const_u32(0);
        let size_count = sdim_query_size_count(sdim);
        let size_ty = self.indexed_uvec_ty(size_count);
        let size = self
            .b
            .emit_res(OP_IMAGE_QUERY_SIZE_LOD, size_ty, &[img, level_zero]);
        let is_cube = matches!(sdim, SDIM_CUBE | SDIM_CUBE_ARRAY);
        let axes = if is_cube { 2 } else { sdim_spatial_count(sdim) };
        let face_offset = offset_packed
            .filter(|_| is_cube)
            .map(|packed| self.indexed_dyn_offset_ivec(packed, 2));
        let u32_ty = self.b.ty_u32();
        let f32_ty = self.b.ty_f32();
        let one = self.b.const_f32(1.0);
        for (axis, coordinate) in coord.iter_mut().take(axes).enumerate() {
            if let Some(offset) = face_offset {
                let i32_ty = self.b.ty_i32();
                let offset = self.b.composite_extract(i32_ty, offset, axis as u32);
                let offset = self.b.emit_res(OP_CONVERT_S_TO_F, f32_ty, &[offset]);
                *coordinate = self.b.emit_res(OP_F_ADD, f32_ty, &[*coordinate, offset]);
            }
            let extent = if size_count == 1 {
                size
            } else {
                self.b.composite_extract(u32_ty, size, axis as u32)
            };
            let extent_f = self.b.emit_res(OP_CONVERT_U_TO_F, f32_ty, &[extent]);
            let extent_f = self.b.glsl(f32_ty, GLSL_F_MAX, &[extent_f, one]);
            *coordinate = self.b.emit_res(OP_F_DIV, f32_ty, &[*coordinate, extent_f]);
            if let Some((ddx, ddy)) = grads.as_mut() {
                ddx[axis] = self.b.emit_res(OP_F_DIV, f32_ty, &[ddx[axis], extent_f]);
                ddy[axis] = self.b.emit_res(OP_F_DIV, f32_ty, &[ddy[axis], extent_f]);
            }
        }
        if is_cube {
            let u = self.b.emit_res(OP_F_ADD, f32_ty, &[coord[0], one]);
            let v = self.b.emit_res(OP_F_ADD, f32_ty, &[coord[1], one]);
            let face_grads = grads
                .as_ref()
                .map(|(ddx, ddy)| ([ddx[0], ddx[1]], [ddy[0], ddy[1]]));
            let (dir, layer, direction_grads) =
                self.indexed_invert_cube_coords(u, v, coord[2], face_grads);
            *coord = [dir[0], dir[1], dir[2], layer];
            if let (Some((ddx, ddy)), Some((gx, gy))) = (grads, direction_grads) {
                ddx[..3].copy_from_slice(&gx);
                ddy[..3].copy_from_slice(&gy);
            }
        }
        size
    }

    fn indexed_emit_srv_resinfo(
        &mut self,
        sdim: u32,
        img_h: &DecodedImgHandle,
        lod_u: u32,
        non_uniform: bool,
        res_var: u32,
    ) {

        let u32_ty = self.b.ty_u32();
        let uvec4_ty = self.b.ty_uvec4();
        let zero = self.b.const_u32(0);
        let is_ms = matches!(sdim, SDIM_2DMS | SDIM_2DMS_ARRAY);
        let sz_n = sdim_query_size_count(sdim);
        let sz_ty = self.indexed_uvec_ty(sz_n);
        self.indexed_classes(img_h.num_class, false, false, |ctx, nc| {
            let (img, _) = ctx.indexed_load_sampled_image(nc, sdim, img_h, non_uniform);
            let sz = if is_ms {
                ctx.b.emit_res(OP_IMAGE_QUERY_SIZE, sz_ty, &[img])
            } else {
                ctx.b.emit_res(OP_IMAGE_QUERY_SIZE_LOD, sz_ty, &[img, lod_u])
            };
            let w_comp = if is_ms {
                ctx.b.emit_res(OP_IMAGE_QUERY_SAMPLES, u32_ty, &[img])
            } else {
                ctx.b.emit_res(OP_IMAGE_QUERY_LEVELS, u32_ty, &[img])
            };
            let c0 = if sz_n == 1 { sz } else { ctx.b.composite_extract(u32_ty, sz, 0) };
            let c1 = if sz_n > 1 { ctx.b.composite_extract(u32_ty, sz, 1) } else { zero };
            let c2 = if sz_n > 2 { ctx.b.composite_extract(u32_ty, sz, 2) } else { zero };
            let v4 = ctx.b.composite_construct(uvec4_ty, &[c0, c1, c2, w_comp]);
            ctx.b.store(res_var, v4);
        });
    }

    fn indexed_emit_uav_resinfo(
        &mut self,
        udim: u32,
        img_h: &DecodedImgHandle,
        non_uniform: bool,
        res_var: u32,
    ) {

        let u32_ty = self.b.ty_u32();
        let uvec4_ty = self.b.ty_uvec4();
        let zero = self.b.const_u32(0);
        let one = self.b.const_u32(1);
        let is_ms = matches!(udim, UDIM_2DMS | UDIM_2DMS_ARRAY);
        let sz_n = udim_coord_count(udim);
        let sz_ty = self.indexed_uvec_ty(sz_n);
        self.indexed_classes(img_h.num_class, true, false, |ctx, kind| {
            let ufam = match kind {
                NUM_U32 | UAV_B5G5R5A1 => UFAM_U32_UNKNOWN,
                NUM_I32 => UFAM_I32_UNKNOWN,
                _ => UFAM_F32_UNKNOWN,
            };
            let img = ctx.indexed_load_storage_image(ufam, udim, img_h, non_uniform);
            let sz = ctx.b.emit_res(OP_IMAGE_QUERY_SIZE, sz_ty, &[img]);
            let w_comp = if is_ms {
                ctx.b.emit_res(OP_IMAGE_QUERY_SAMPLES, u32_ty, &[img])
            } else {
                one
            };
            let c0 = if sz_n == 1 { sz } else { ctx.b.composite_extract(u32_ty, sz, 0) };
            let c1 = if sz_n > 1 { ctx.b.composite_extract(u32_ty, sz, 1) } else { zero };
            let c2 = if sz_n > 2 { ctx.b.composite_extract(u32_ty, sz, 2) } else { zero };
            let v4 = ctx.b.composite_construct(uvec4_ty, &[c0, c1, c2, w_comp]);
            ctx.b.store(res_var, v4);
        });
    }

    fn indexed_emit_query_lod(&mut self, sdim: u32, bound: &IndexedImage, mut coord_arr: [u32; 4], res_var: u32) {
        let f32_ty = self.b.ty_f32();
        let vec2_ty = self.b.ty_vec2_f32();
        let vec4_ty = self.b.ty_vec4_f32();
        let z_f = self.b.const_f32(0.0);
        let non_uniform = bound.non_uniform || bound.sampler_non_uniform;

        let (img, img_ty) = self.indexed_load_sampled_image(NUM_F32, sdim, &bound.decoded, bound.non_uniform);
        if bound.texels {
            self.indexed_normalize_texels(img, sdim, &mut coord_arr, None, None);
        }
        let samp = self.indexed_load_sampler(bound.sampler, bound.sampler_non_uniform);
        let si = self.indexed_make_sampled_image(img, img_ty, samp, non_uniform);
        let spatial = sdim_spatial_count(sdim);
        let coord_v = self.indexed_pack_fvec(&coord_arr[..spatial]);
        let lod2 = self.b.emit_res(OP_IMAGE_QUERY_LOD, vec2_ty, &[si, coord_v]);
        let l0 = self.b.composite_extract(f32_ty, lod2, 0);
        let l1 = self.b.composite_extract(f32_ty, lod2, 1);
        let v4 = self.b.composite_construct(vec4_ty, &[l0, l1, z_f, z_f]);
        self.b.store(res_var, v4);
    }

    #[allow(clippy::too_many_arguments)]
    fn indexed_emit_fetch_dispatch(
        &mut self,
        sdim: u32,
        img_h: &DecodedImgHandle,
        non_uniform: bool,
        coord_arr: [u32; 4],
        lod_or_sample: u32,
        is_ms: bool,
        res_var: u32,
    ) {

        let coord_n = sdim_fetch_coord_count(sdim);
        let u32_ty = self.b.ty_u32();
        let i32_ty = self.b.ty_i32();
        let f32_ty = self.b.ty_f32();
        let uvec4_ty = self.b.ty_uvec4();
        self.indexed_classes(img_h.num_class, false, false, |ctx, nc| {
            let (img, _) = ctx.indexed_load_sampled_image(nc, sdim, img_h, non_uniform);
            let coord_v = ctx.indexed_pack_ivec(&coord_arr[..coord_n]);
            let ret_elem = match nc {
                NUM_U32 => u32_ty,
                NUM_I32 => i32_ty,
                _ => f32_ty,
            };
            let ret_ty = ctx.b.ty_vec(ret_elem, 4);
            let mask = if is_ms { IMG_OP_SAMPLE } else { IMG_OP_LOD };
            let r = ctx
                .b
                .emit_res(OP_IMAGE_FETCH, ret_ty, &[img, coord_v, mask, lod_or_sample]);
            let r_u4 = if ret_ty == uvec4_ty {
                r
            } else {
                ctx.b.bitcast(uvec4_ty, r)
            };
            ctx.b.store(res_var, r_u4);
        });
    }

    fn pack_b5g5r5a1(&mut self, rgba: u32) -> u32 {
        let f = self.b.ty_f32();
        let u = self.b.ty_u32();
        let zero = self.b.const_u32(0);
        let lo = self.b.const_f32(0.0);
        let hi = self.b.const_f32(1.0);
        let mut word = zero;
        for (i, (shift, bits)) in B5G5R5A1_FIELDS.into_iter().enumerate() {
            let channel = self.b.composite_extract(f, rgba, i as u32);
            let clamped = self.b.glsl(f, GLSL_N_CLAMP, &[channel, lo, hi]);
            let scale = self.b.const_f32(((1 << bits) - 1) as f32);
            let scaled = self.b.emit_res(OP_F_MUL, f, &[clamped, scale]);
            let rounded = self.b.glsl(f, GLSL_ROUND_EVEN, &[scaled]);
            let value = self.b.emit_res(OP_CONVERT_F_TO_U, u, &[rounded]);
            let offset = self.b.const_u32(shift);
            let count = self.b.const_u32(bits);
            word = self.b.emit_res(OP_BITFIELD_INSERT, u, &[word, value, offset, count]);
        }
        let ty = self.b.ty_uvec4();
        self.b.composite_construct(ty, &[word, zero, zero, zero])
    }

    fn unpack_b5g5r5a1(&mut self, raw: u32) -> u32 {
        let f = self.b.ty_f32();
        let u = self.b.ty_u32();
        let word = self.b.composite_extract(u, raw, 0);
        let channels = B5G5R5A1_FIELDS.map(|(shift, bits)| {
            let offset = self.b.const_u32(shift);
            let count = self.b.const_u32(bits);
            let value = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u, &[word, offset, count]);
            let value = self.b.emit_res(OP_CONVERT_U_TO_F, f, &[value]);
            let normalized = if bits == 1 {
                value
            } else {
                let d = ((1 << bits) - 1) as f32;
                let max = self.b.const_f32(d);
                let inv = self.b.const_f32(1.0 / d);
                self.norm_divide(value, max, inv)
            };
            self.b.bitcast(u, normalized)
        });
        let ty = self.b.ty_uvec4();
        self.b.composite_construct(ty, &channels)
    }

    #[allow(clippy::too_many_arguments)]
    fn indexed_emit_uav_read_dispatch(
        &mut self,
        udim: u32,
        img_h: &DecodedImgHandle,
        non_uniform: bool,
        coord_arr: [u32; 4],
        sample: u32,
        is_ms: bool,
        res_var: u32,
    ) {
        self.b.add_capability(CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT);

        let coord_n = udim_coord_count(udim);
        let u32_ty = self.b.ty_u32();
        let i32_ty = self.b.ty_i32();
        let f32_ty = self.b.ty_f32();
        let uvec4_ty = self.b.ty_uvec4();
        self.indexed_classes(img_h.num_class, true, true, |ctx, kind| {
            let ufam = match kind {
                NUM_U32 | UAV_B5G5R5A1 => UFAM_U32_UNKNOWN,
                NUM_I32 => UFAM_I32_UNKNOWN,
                _ => UFAM_F32_UNKNOWN,
            };
            let ret_elem = match ufam {
                UFAM_U32_UNKNOWN => u32_ty,
                UFAM_I32_UNKNOWN => i32_ty,
                _ => f32_ty,
            };
            let img = ctx.indexed_load_storage_image(ufam, udim, img_h, non_uniform);
            let coord_v = ctx.indexed_pack_ivec(&coord_arr[..coord_n]);
            let ret_ty = ctx.b.ty_vec(ret_elem, 4);
            let r = if is_ms {
                ctx.b
                    .emit_res(OP_IMAGE_READ, ret_ty, &[img, coord_v, IMG_OP_SAMPLE, sample])
            } else {
                ctx.b.emit_res(OP_IMAGE_READ, ret_ty, &[img, coord_v])
            };
            let r_u4 = if kind == UAV_B5G5R5A1 {
                ctx.unpack_b5g5r5a1(r)
            } else if ret_ty == uvec4_ty {
                r
            } else {
                ctx.b.bitcast(uvec4_ty, r)
            };
            ctx.b.store(res_var, r_u4);
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn indexed_emit_uav_write_dispatch(
        &mut self,
        udim: u32,
        img_h: &DecodedImgHandle,
        non_uniform: bool,
        coord_arr: [u32; 4],
        sample: u32,
        is_ms: bool,
        data_f4: u32,
    ) {
        self.b.add_capability(CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);

        let coord_n = udim_coord_count(udim);
        let uvec4_ty = self.b.ty_uvec4();
        let ivec4_ty = self.b.ty_ivec4();
        self.indexed_classes(img_h.num_class, true, true, |ctx, kind| {
            let ufam = match kind {
                NUM_U32 | UAV_B5G5R5A1 => UFAM_U32_UNKNOWN,
                NUM_I32 => UFAM_I32_UNKNOWN,
                _ => UFAM_F32_UNKNOWN,
            };
            let img = ctx.indexed_load_storage_image(ufam, udim, img_h, non_uniform);
            let coord_v = ctx.indexed_pack_ivec(&coord_arr[..coord_n]);
            let val = match kind {
                UAV_B5G5R5A1 => ctx.pack_b5g5r5a1(data_f4),
                NUM_U32 => ctx.b.bitcast(uvec4_ty, data_f4),
                NUM_I32 => ctx.b.bitcast(ivec4_ty, data_f4),
                _ => data_f4,
            };
            if is_ms {
                ctx.b
                    .emit(OP_IMAGE_WRITE, &[img, coord_v, val, IMG_OP_SAMPLE, sample]);
            } else {
                ctx.b.emit(OP_IMAGE_WRITE, &[img, coord_v, val]);
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn indexed_emit_uav_atomic(
        &mut self,
        udim: u32,
        img_h: &DecodedImgHandle,
        non_uniform: bool,
        coord_arr: [u32; 4],
        sample_u: u32,
        op_kind: u32,
        data0: u32,
        data1: u32,
        res_var: u32,
    ) {
        let u32_ty = self.b.ty_u32();
        let i32_ty = self.b.ty_i32();
        let bool_ty = self.b.ty_bool();
        let c_i32 = self.b.const_u32(NUM_I32);
        let is_sint_view = self.b.emit_res(OP_I_EQUAL, bool_ty, &[img_h.num_class, c_i32]);

        let sint_lbl = self.b.alloc_id();
        let uint_lbl = self.b.alloc_id();
        let merge_lbl = self.b.alloc_id();
        self.b.selection_merge(merge_lbl);
        self.b.branch_cond(is_sint_view, sint_lbl, uint_lbl);

        self.b.label(sint_lbl);
        self.invalidate_cache();
        let r_i = self.indexed_emit_uav_atomic_typed(
            UFAM_R32I,
            i32_ty,
            udim,
            img_h.atomic_slot,
            non_uniform,
            coord_arr,
            sample_u,
            op_kind,
            data0,
            data1,
        );
        let r_i_u = self.b.bitcast(u32_ty, r_i);
        self.b.store(res_var, r_i_u);
        self.b.branch(merge_lbl);

        self.b.label(uint_lbl);
        self.invalidate_cache();
        let r_u = self.indexed_emit_uav_atomic_typed(
            UFAM_R32UI,
            u32_ty,
            udim,
            img_h.atomic_slot,
            non_uniform,
            coord_arr,
            sample_u,
            op_kind,
            data0,
            data1,
        );
        self.b.store(res_var, r_u);
        self.b.branch(merge_lbl);

        self.b.label(merge_lbl);
        self.invalidate_cache();
    }

    #[allow(clippy::too_many_arguments)]
    fn indexed_emit_uav_atomic_typed(
        &mut self,
        ufam: u32,
        elem_ty: u32,
        udim: u32,
        atomic_slot: u32,
        non_uniform: bool,
        coord_arr: [u32; 4],
        sample_u: u32,
        op_kind: u32,
        data0_u: u32,
        data1_u: u32,
    ) -> u32 {
        let u32_ty = self.b.ty_u32();
        let f32_ty = self.b.ty_f32();
        let bool_ty = self.b.ty_bool();
        let coord_n = udim_coord_count(udim);
        let (img_ptr, _) = self.indexed_storage_image_ptr(ufam, udim, atomic_slot, non_uniform);
        let coord_v = self.indexed_pack_ivec(&coord_arr[..coord_n]);
        let texel_ptr_ty = self.b.ty_ptr(SC_IMAGE, elem_ty);
        let texel_ptr = self
            .b
            .emit_res(OP_IMAGE_TEXEL_POINTER, texel_ptr_ty, &[img_ptr, coord_v, sample_u]);
        if non_uniform {
            self.b.decorate(texel_ptr, DEC_NON_UNIFORM, &[]);
        }

        let scope = self.b.const_u32(SCOPE_DEVICE);
        let sem = self.b.const_u32(MEM_SEM_NONE);
        let to_elem = |ctx: &mut Self, u: u32| {
            if elem_ty == u32_ty { u } else { ctx.b.bitcast(elem_ty, u) }
        };

        if matches!(
            op_kind,
            RAW_DESC_ATOMIC_FADD | RAW_DESC_ATOMIC_FMIN | RAW_DESC_ATOMIC_FMAX
        ) {
            let zero_u = self.b.const_u32(0);
            let zero_e = to_elem(self, zero_u);
            let arg_f = self.b.bitcast(f32_ty, data0_u);
            let old_var = self.b.temp_var(elem_ty, zero_e);
            let init = self.b.emit_res(OP_ATOMIC_OR, elem_ty, &[texel_ptr, scope, sem, zero_e]);
            self.b.store(old_var, init);

            let hdr = self.b.alloc_id();
            let body = self.b.alloc_id();
            let cont = self.b.alloc_id();
            let merge = self.b.alloc_id();
            self.b.branch(hdr);
            self.b.label(hdr);
            self.b.loop_merge(merge, cont);
            self.b.branch(body);

            self.b.label(body);
            self.invalidate_cache();
            let cur = self.b.load(elem_ty, old_var);
            let cur_f = self.b.bitcast(f32_ty, cur);
            let next_f = match op_kind {
                RAW_DESC_ATOMIC_FMIN => self.b.glsl(f32_ty, GLSL_F_MIN, &[cur_f, arg_f]),
                RAW_DESC_ATOMIC_FMAX => self.b.glsl(f32_ty, GLSL_F_MAX, &[cur_f, arg_f]),
                _ => self.b.emit_res(OP_F_ADD, f32_ty, &[cur_f, arg_f]),
            };
            let next_e = self.b.bitcast(elem_ty, next_f);
            let prev = self.b.emit_res(
                OP_ATOMIC_COMPARE_EXCHANGE,
                elem_ty,
                &[texel_ptr, scope, sem, sem, next_e, cur],
            );
            self.b.store(old_var, prev);
            let done = self.b.emit_res(OP_I_EQUAL, bool_ty, &[prev, cur]);
            self.b.branch_cond(done, merge, cont);

            self.b.label(cont);
            self.b.branch(hdr);

            self.b.label(merge);
            self.invalidate_cache();
            return self.b.load(elem_ty, old_var);
        }

        let d0 = to_elem(self, data0_u);
        if op_kind == RAW_DESC_ATOMIC_CMPSWAP {
            let d1 = to_elem(self, data1_u);
            return self.b.emit_res(
                OP_ATOMIC_COMPARE_EXCHANGE,
                elem_ty,
                &[texel_ptr, scope, sem, sem, d1, d0],
            );
        }
        let spv_op = match op_kind {
            RAW_DESC_ATOMIC_SWAP => OP_ATOMIC_EXCHANGE,
            RAW_DESC_ATOMIC_ADD => OP_ATOMIC_I_ADD,
            RAW_DESC_ATOMIC_SUB => OP_ATOMIC_I_SUB,
            RAW_DESC_ATOMIC_SMIN => OP_ATOMIC_S_MIN,
            RAW_DESC_ATOMIC_UMIN => OP_ATOMIC_U_MIN,
            RAW_DESC_ATOMIC_SMAX => OP_ATOMIC_S_MAX,
            RAW_DESC_ATOMIC_UMAX => OP_ATOMIC_U_MAX,
            RAW_DESC_ATOMIC_AND => OP_ATOMIC_AND,
            RAW_DESC_ATOMIC_OR => OP_ATOMIC_OR,
            RAW_DESC_ATOMIC_XOR => OP_ATOMIC_XOR,
            _ => OP_ATOMIC_I_ADD,
        };
        self.b.emit_res(spv_op, elem_ty, &[texel_ptr, scope, sem, d0])
    }

    #[allow(clippy::too_many_arguments)]
    fn indexed_gather_at_level(
        &mut self,
        bound: &IndexedImage,
        img: u32,
        si: u32,
        sdim: u32,
        coord_arr: &[u32; 4],
        lod_f: u32,
        offset_packed: Option<u32>,
        gather_comp: i32,
        is_shadow: bool,
        dref_f: u32,
        ret_elem_ty: u32,
    ) -> u32 {
        self.b.add_capability(CAP_IMAGE_QUERY);
        let f32_ty = self.b.ty_f32();
        let u32_ty = self.b.ty_u32();
        let i32_ty = self.b.ty_i32();
        let uvec4_ty = self.b.ty_uvec4();
        let half = self.b.const_f32(0.5);
        let f0 = self.b.const_f32(0.0);
        let u1 = self.b.const_u32(1);

        let [w2, w3] = bound.sampler_lod;
        let c0 = self.b.const_u32(0);
        let c12 = self.b.const_u32(12);
        let c14 = self.b.const_u32(14);
        let c31 = self.b.const_u32(31);
        let inv256 = self.b.const_f32(1.0 / 256.0);
        let u48 = |this: &mut Self, at: u32| {
            let raw = this.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[w2, at, c12]);
            let f = this.b.emit_res(OP_CONVERT_U_TO_F, f32_ty, &[raw]);
            this.b.emit_res(OP_F_MUL, f32_ty, &[f, inv256])
        };
        let min_lod = u48(self, c0);
        let max_lod = u48(self, c12);
        let bias_u = self.b.emit_res(OP_BITFIELD_S_EXTRACT, u32_ty, &[w3, c0, c14]);
        let bias_i = self.b.bitcast(i32_ty, bias_u);
        let bias = self.b.emit_res(OP_CONVERT_S_TO_F, f32_ty, &[bias_i]);
        let bias = self.b.emit_res(OP_F_MUL, f32_ty, &[bias, inv256]);
        let unnorm_bit = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[w3, c31, u1]);
        let bool_ty = self.b.ty_bool();
        let unnorm = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[unnorm_bit, c0]);

        let levels = self.b.emit_res(OP_IMAGE_QUERY_LEVELS, u32_ty, &[img]);
        let last = self.b.emit_res(OP_I_SUB, u32_ty, &[levels, u1]);
        let last_f = self.b.emit_res(OP_CONVERT_U_TO_F, f32_ty, &[last]);
        let lambda = self.b.emit_res(OP_F_ADD, f32_ty, &[lod_f, bias]);
        let lambda = self.b.glsl(f32_ty, GLSL_N_CLAMP, &[lambda, min_lod, max_lod]);
        let lambda = match bound.view_min_lod {
            Some(w4) => {
                let raw = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[w4, c0, c12]);
                let f = self.b.emit_res(OP_CONVERT_U_TO_F, f32_ty, &[raw]);
                let view_min = self.b.emit_res(OP_F_MUL, f32_ty, &[f, inv256]);
                self.b.glsl(f32_ty, GLSL_N_MAX, &[lambda, view_min])
            }
            None => lambda,
        };
        let up = self.b.emit_res(OP_F_ADD, f32_ty, &[lambda, half]);
        let up = self.b.glsl(f32_ty, GLSL_CEIL, &[up]);
        let one_f = self.b.const_f32(1.0);
        let near = self.b.emit_res(OP_F_SUB, f32_ty, &[up, one_f]);
        let near = self.b.glsl(f32_ty, GLSL_N_CLAMP, &[near, f0, last_f]);
        let near = self.b.select(f32_ty, unnorm, f0, near);
        let level = self.b.emit_res(OP_CONVERT_F_TO_U, u32_ty, &[near]);
        let sample_lod = self.b.emit_res(OP_F_SUB, f32_ty, &[near, bias]);
        let level_f = self.b.select(f32_ty, unnorm, f0, sample_lod);

        let sz_n = sdim_query_size_count(sdim);
        let sz_ty = self.indexed_uvec_ty(sz_n);
        let sz = self.b.emit_res(OP_IMAGE_QUERY_SIZE_LOD, sz_ty, &[img, level]);
        let mut first = [f0; 2];
        let mut size = [f0; 2];
        for (i, shift) in [0u32, 8].into_iter().enumerate() {
            let dim_u = self.b.composite_extract(u32_ty, sz, i as u32);
            let dim_f = self.b.emit_res(OP_CONVERT_U_TO_F, f32_ty, &[dim_u]);
            size[i] = self.b.select(f32_ty, unnorm, one_f, dim_f);
            let scaled = self.b.emit_res(OP_F_MUL, f32_ty, &[coord_arr[i], size[i]]);
            let scaled = self.b.emit_res(OP_F_SUB, f32_ty, &[scaled, half]);
            first[i] = self.b.glsl(f32_ty, GLSL_FLOOR, &[scaled]);
            if let Some(off_w) = offset_packed {
                let sh = self.b.const_u32(shift);
                let w6 = self.b.const_u32(6);
                let off_u = self.b.emit_res(OP_BITFIELD_S_EXTRACT, u32_ty, &[off_w, sh, w6]);
                let off_i = self.b.bitcast(i32_ty, off_u);
                let off_f = self.b.emit_res(OP_CONVERT_S_TO_F, f32_ty, &[off_i]);
                first[i] = self.b.emit_res(OP_F_ADD, f32_ty, &[first[i], off_f]);
            }
        }
        let centre = |this: &mut Self, axis: usize, step: f32| {
            let c = this.b.const_f32(step + 0.5);
            let t = this.b.emit_res(OP_F_ADD, f32_ty, &[first[axis], c]);
            this.b.emit_res(OP_F_DIV, f32_ty, &[t, size[axis]])
        };
        let (u0, u1c, v0, v1) = (centre(self, 0, 0.0), centre(self, 0, 1.0), centre(self, 1, 0.0), centre(self, 1, 1.0));

        let ret_vec4_ty = self.b.ty_vec(ret_elem_ty, 4);
        let mut texels = [0u32; 4];
        for (k, (u, v)) in [(u0, v1), (u1c, v1), (u1c, v0), (u0, v0)].into_iter().enumerate() {
            let coord = if sdim == SDIM_2D_ARRAY {
                self.indexed_pack_fvec(&[u, v, coord_arr[2]])
            } else {
                self.indexed_pack_fvec(&[u, v])
            };
            texels[k] = if is_shadow {
                let r = self.b.emit_res(OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD, f32_ty, &[si, coord, dref_f, IMG_OP_LOD, level_f]);
                self.b.bitcast(u32_ty, r)
            } else {
                let r = self.b.emit_res(OP_IMAGE_SAMPLE_EXPLICIT_LOD, ret_vec4_ty, &[si, coord, IMG_OP_LOD, level_f]);
                let c = self.b.composite_extract(ret_elem_ty, r, gather_comp as u32);
                if ret_elem_ty == u32_ty { c } else { self.b.bitcast(u32_ty, c) }
            };
        }
        self.b.composite_construct(uvec4_ty, &texels)
    }

    fn indexed_uvec_ty(&mut self, count: usize) -> u32 {
        match count {
            1 => self.b.ty_u32(),
            2 => self.b.ty_uvec2(),
            3 => self.b.ty_uvec3(),
            _ => self.b.ty_uvec4(),
        }
    }

    fn indexed_pack_fvec(&mut self, comps: &[u32]) -> u32 {
        match comps.len() {
            1 => comps[0],
            2 => {
                let ty = self.b.ty_vec2_f32();
                self.b.composite_construct(ty, comps)
            }
            3 => {
                let ty = self.b.ty_vec3_f32();
                self.b.composite_construct(ty, comps)
            }
            _ => {
                let ty = self.b.ty_vec4_f32();
                self.b.composite_construct(ty, &comps[..4])
            }
        }
    }

    fn indexed_pack_ivec(&mut self, comps: &[u32]) -> u32 {
        match comps.len() {
            1 => comps[0],
            2 => {
                let ty = self.b.ty_ivec2();
                self.b.composite_construct(ty, comps)
            }
            3 => {
                let ty = self.b.ty_ivec3();
                self.b.composite_construct(ty, comps)
            }
            _ => {
                let ty = self.b.ty_ivec4();
                self.b.composite_construct(ty, &comps[..4])
            }
        }
    }

    fn indexed_const_offset_ivec(&mut self, packed: u32, spatial: usize) -> u32 {
        let s6 = |shift: u32| -> i32 {
            let v = ((packed >> shift) & 0x3F) as i32;
            if v & 0x20 != 0 { v | !0x3F } else { v }
        };
        match spatial {
            1 => self.b.const_i32(s6(0)),
            2 => {
                let a = self.b.const_i32(s6(0));
                let b = self.b.const_i32(s6(8));
                let ty = self.b.ty_ivec2();
                self.b.const_composite(ty, &[a, b])
            }
            _ => {
                let a = self.b.const_i32(s6(0));
                let b = self.b.const_i32(s6(8));
                let c = self.b.const_i32(s6(16));
                let ty = self.b.ty_ivec3();
                self.b.const_composite(ty, &[a, b, c])
            }
        }
    }

    fn indexed_dyn_offset_ivec(&mut self, packed_u: u32, spatial: usize) -> u32 {
        let u32_ty = self.b.ty_u32();
        let i32_ty = self.b.ty_i32();
        let w6 = self.b.const_u32(6);
        let mut comps = Vec::with_capacity(spatial);
        for shift in [0u32, 8, 16].into_iter().take(spatial) {
            let sh = self.b.const_u32(shift);
            let u = self.b.emit_res(OP_BITFIELD_S_EXTRACT, u32_ty, &[packed_u, sh, w6]);
            comps.push(self.b.bitcast(i32_ty, u));
        }
        self.indexed_pack_ivec(&comps)
    }
}

const fn sdim_spatial_count(sdim: u32) -> usize {
    match sdim {
        SDIM_1D | SDIM_1D_ARRAY => 1,
        SDIM_2D | SDIM_2D_ARRAY | SDIM_2DMS | SDIM_2DMS_ARRAY => 2,
        SDIM_3D | SDIM_CUBE | SDIM_CUBE_ARRAY => 3,
        _ => 2,
    }
}

const fn sdim_sample_coord_count(sdim: u32) -> usize {
    match sdim {
        SDIM_1D => 1,
        SDIM_2D | SDIM_1D_ARRAY => 2,
        SDIM_3D | SDIM_CUBE | SDIM_2D_ARRAY => 3,
        SDIM_CUBE_ARRAY => 4,
        _ => 2,
    }
}

const fn sdim_fetch_coord_count(sdim: u32) -> usize {
    match sdim {
        SDIM_1D => 1,
        SDIM_2D | SDIM_1D_ARRAY | SDIM_2DMS => 2,
        SDIM_3D | SDIM_2D_ARRAY | SDIM_2DMS_ARRAY => 3,
        _ => 2,
    }
}

const fn sdim_query_size_count(sdim: u32) -> usize {
    match sdim {
        SDIM_1D => 1,
        SDIM_2D | SDIM_2DMS | SDIM_CUBE | SDIM_1D_ARRAY => 2,
        SDIM_3D | SDIM_2D_ARRAY | SDIM_2DMS_ARRAY | SDIM_CUBE_ARRAY => 3,
        _ => 2,
    }
}

const fn udim_coord_count(udim: u32) -> usize {
    match udim {
        UDIM_1D => 1,
        UDIM_2D | UDIM_1D_ARRAY | UDIM_2DMS => 2,
        UDIM_3D | UDIM_2D_ARRAY | UDIM_2DMS_ARRAY => 3,
        _ => 2,
    }
}
