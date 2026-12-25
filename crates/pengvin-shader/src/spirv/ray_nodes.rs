use super::lower::LoweringCtx;
use super::ops::*;

const MISS: u32 = u32::MAX;
const BOX16: u32 = 4;
const BOX32: u32 = 5;
const CORNERS: [[usize; 3]; 4] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]];

impl LoweringCtx<'_> {
    pub(crate) fn lowered_intersect(
        &mut self,
        desc: [u32; 4],
        node: u32,
        tmax: u32,
        origin: u32,
        dir: u32,
        inv_dir: u32,
    ) -> u32 {
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let f32_ty = self.b.ty_f32();
        let vec3_ty = self.b.ty_vec3_f32();
        let uvec4_ty = self.b.ty_uvec4();

        let at = self.node_address(desc, node);
        let low = self.b.emit_res(OP_U_CONVERT, u32_ty, &[node]);
        let seven = self.b.const_u32(7);
        let kind = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[low, seven]);
        let args = [at, kind, tmax, origin, dir, inv_dir];
        if self.harness.is_some() {
            return self.lowered_node(args);
        }
        let function = match self.ray_nodes_fn {
            Some(function) => function,
            None => {
                self.invalidate_cache();
                let params = [u64_ty, u32_ty, f32_ty, vec3_ty, vec3_ty, vec3_ty];
                let (interrupted, params) =
                    self.b
                        .begin_helper_function("ray node", uvec4_ty, &params, FUNC_CONTROL_NONE);
                let found = self.lowered_node(params.try_into().expect("six parameters"));
                self.b.ret_val(found);
                let function = self.b.end_helper_function(interrupted);
                self.b.name(function, "ray_nodes_intersect");
                self.invalidate_cache();
                self.ray_nodes_fn = Some(function);
                function
            }
        };
        self.b.func_call(uvec4_ty, function, &args)
    }

    fn lowered_node(&mut self, [at, kind, tmax, origin, dir, inv_dir]: [u32; 6]) -> u32 {
        let bool_ty = self.b.ty_bool();
        let uvec4_ty = self.b.ty_uvec4();
        let ray = Ray {
            tmax,
            origin,
            dir,
            inv: inv_dir,
        };

        let miss = self.b.const_u32(MISS);
        let missed = self.b.const_composite(uvec4_ty, &[miss, miss, miss, miss]);

        let four = self.b.const_u32(BOX16);
        let is_triangle = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[kind, four]);
        let triangle_lbl = self.b.alloc_id();
        let other_lbl = self.b.alloc_id();
        let merge_lbl = self.b.alloc_id();
        self.b.selection_merge(merge_lbl);
        self.b.branch_cond(is_triangle, triangle_lbl, other_lbl);

        self.b.label(triangle_lbl);
        let hit = self.lowered_triangle(at, kind, &ray);
        let tri_end = self.b.current_label();
        self.b.branch(merge_lbl);

        self.b.label(other_lbl);
        let five = self.b.const_u32(BOX32);
        let is_box16 = self.b.emit_res(OP_I_EQUAL, bool_ty, &[kind, four]);
        let is_box32 = self.b.emit_res(OP_I_EQUAL, bool_ty, &[kind, five]);
        let is_box = self
            .b
            .emit_res(OP_LOGICAL_OR, bool_ty, &[is_box16, is_box32]);
        let box_lbl = self.b.alloc_id();
        let box_merge = self.b.alloc_id();
        self.b.selection_merge(box_merge);
        self.b.branch_cond(is_box, box_lbl, box_merge);

        self.b.label(box_lbl);
        let children = self.lowered_box(at, is_box32, &ray);
        let box_end = self.b.current_label();
        self.b.branch(box_merge);

        self.b.label(box_merge);
        let box_res = self.b.phi(uvec4_ty, &[(children, box_end), (missed, other_lbl)]);
        self.b.branch(merge_lbl);

        self.b.label(merge_lbl);
        self.invalidate_cache();
        self.b.phi(uvec4_ty, &[(hit, tri_end), (box_res, box_merge)])
    }

    fn node_word(&mut self, at: u32, word: u64) -> u32 {
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let at = if word == 0 {
            at
        } else {
            let offset = self.b.const_u64(4 * word);
            self.b.emit_res(OP_I_ADD, u64_ty, &[at, offset])
        };
        let ptr = if self.harness.is_some() {
            self.phys_ptr(at, u32_ty, 4)
        } else {
            self.title_ptr(at, u32_ty, 4, 4)
        };
        self.b.load_aligned(u32_ty, ptr, 4)
    }

    /// Loads `count` contiguous dwords starting at `at + 4 * first_word`.
    /// BVH node addresses from [`Self::node_address`] are 64-byte aligned, so a 16-word or
    /// 12-word node slice checks the arena bound once and loads in `uvec4` chunks.
    fn node_words(&mut self, at: u32, first_word: u64, count: usize) -> Vec<u32> {
        if self.harness.is_some() || count < 4 {
            return (0..count)
                .map(|k| self.node_word(at, first_word + k as u64))
                .collect();
        }
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let start = if first_word == 0 {
            at
        } else {
            let offset = self.b.const_u64(4 * first_word);
            self.b.emit_res(OP_I_ADD, u64_ty, &[at, offset])
        };
        let base = self.title_va(start, 4 * count as u64);
        let mut out = Vec::with_capacity(count);
        for (k, n) in Self::word_chunks(count) {
            let align = if n == 4 && first_word.is_multiple_of(4) {
                16
            } else {
                4
            };
            let (ptr, ty) = self.words_ptr(base, k, n, 4);
            let value = self.b.load_aligned(ty, ptr, align);
            for j in 0..n {
                let word = if n == 1 {
                    value
                } else {
                    self.b.composite_extract(u32_ty, value, j as u32)
                };
                out.push(word);
            }
        }
        out
    }

    fn node_uvec4s(&mut self, at: u32, first_word: u64, quads: usize) -> Vec<u32> {
        let uvec4_ty = self.b.ty_uvec4();
        if self.harness.is_some() {
            return (0..quads)
                .map(|q| {
                    let w = [
                        self.node_word(at, first_word + 4 * q as u64),
                        self.node_word(at, first_word + 4 * q as u64 + 1),
                        self.node_word(at, first_word + 4 * q as u64 + 2),
                        self.node_word(at, first_word + 4 * q as u64 + 3),
                    ];
                    self.b.composite_construct(uvec4_ty, &w)
                })
                .collect();
        }
        let u64_ty = self.b.ty_u64();
        let start = if first_word == 0 {
            at
        } else {
            let offset = self.b.const_u64(4 * first_word);
            self.b.emit_res(OP_I_ADD, u64_ty, &[at, offset])
        };
        let base = self.title_va(start, 16 * quads as u64);
        (0..quads)
            .map(|q| {
                let (ptr, ty) = self.words_ptr(base, 4 * q, 4, 4);
                self.b.load_aligned(ty, ptr, 16)
            })
            .collect()
    }

    fn lowered_box(&mut self, at: u32, wide: u32, ray: &Ray) -> u32 {
        let u32_ty = self.b.ty_u32();
        let f32_ty = self.b.ty_f32();
        let vec2_ty = self.b.ty_vec2_f32();
        let vec3_ty = self.b.ty_vec3_f32();
        let bool_ty = self.b.ty_bool();
        let bvec3_ty = self.b.ty_vec(bool_ty, 3);
        let uvec4_ty = self.b.ty_uvec4();

        // Load the 16-dword header (4 aligned uvec4 loads) and conditionally the 12-dword
        // BOX32 tail (3 aligned uvec4 loads) purely in SSA, avoiding a 112-byte local array.
        let low_quads = self.node_uvec4s(at, 0, 4);
        let null_q = self.b.const_null(uvec4_ty);
        let before_wide = self.b.current_label();
        let wide_lbl = self.b.alloc_id();
        let wide_merge = self.b.alloc_id();
        self.b.selection_merge(wide_merge);
        self.b.branch_cond(wide, wide_lbl, wide_merge);

        self.b.label(wide_lbl);
        let hi_loaded = self.node_uvec4s(at, 16, 3);
        let wide_end = self.b.current_label();
        self.b.branch(wide_merge);

        self.b.label(wide_merge);
        self.invalidate_cache();
        let hi_quads: [u32; 3] = std::array::from_fn(|k| {
            self.b
                .phi(uvec4_ty, &[(hi_loaded[k], wide_end), (null_q, before_wide)])
        });
        let children_vec = low_quads[0];
        let mut w = [0u32; 28];
        for (q, &quad) in low_quads.iter().chain(&hi_quads).enumerate() {
            if q == 0 {
                continue;
            }
            for j in 0..4 {
                w[4 * q + j] = self.b.composite_extract(u32_ty, quad, j as u32);
            }
        }
        let miss = self.b.const_u32(MISS);
        let zero_f = self.b.const_f32(0.0);
        let rdna1 = self.opts.target.rdna1_boxes();
        let keys = rdna1 && self.opts.target.rdna1_box_keys;
        let near_ty = if keys { u32_ty } else { f32_ty };
        let far = if keys {
            miss
        } else {
            self.b.const_f32_bits(0x7F80_0000)
        };
        let backs = self.ray_sign_negative_v3(ray.inv);
        let neg_origin = self.b.emit_res(OP_F_NEGATE, vec3_ty, &[ray.origin]);
        let origin_inf = self.b.emit_res(OP_IS_INF, bvec3_ty, &[neg_origin]);
        let inv_exp0 = self.ray_exponent_zero_v3(ray.inv);
        let inv_inf = self.b.emit_res(OP_IS_INF, bvec3_ty, &[ray.inv]);

        let test = |ctx: &mut Self, child, packed: [u32; 3], full: [u32; 6]| {
            let half_pairs = packed.map(|hw| ctx.b.glsl(vec2_ty, GLSL_UNPACK_HALF_2X16, &[hw]));
            let corner = |ctx: &mut Self, high: usize, c: usize| -> u32 {
                let wide_word = full[3 * high + c];
                let wide_value = ctx.b.bitcast(f32_ty, wide_word);
                let half_at = 6 * high + 2 * c;
                let half_value = ctx.b.composite_extract(
                    f32_ty,
                    half_pairs[half_at / 4],
                    ((half_at % 4) / 2) as u32,
                );
                ctx.b.select(f32_ty, wide, wide_value, half_value)
            };
            let low_c = [corner(ctx, 0, 0), corner(ctx, 0, 1), corner(ctx, 0, 2)];
            let high_c = [corner(ctx, 1, 0), corner(ctx, 1, 1), corner(ctx, 1, 2)];
            let low = ctx.b.composite_construct(vec3_ty, &low_c);
            let high = ctx.b.composite_construct(vec3_ty, &high_c);

            let front_plane = ctx.b.select(vec3_ty, backs, high, low);
            let back_plane = ctx.b.select(vec3_ty, backs, low, high);
            let from_v = ctx.ray_slab_v3(
                front_plane,
                neg_origin,
                origin_inf,
                ray.inv,
                inv_exp0,
                inv_inf,
            );
            let to_v = ctx.ray_slab_v3(
                back_plane, neg_origin, origin_inf, ray.inv, inv_exp0, inv_inf,
            );
            let fx = ctx.b.composite_extract(f32_ty, from_v, 0);
            let fy = ctx.b.composite_extract(f32_ty, from_v, 1);
            let fz = ctx.b.composite_extract(f32_ty, from_v, 2);
            let tx = ctx.b.composite_extract(f32_ty, to_v, 0);
            let ty = ctx.b.composite_extract(f32_ty, to_v, 1);
            let tz = ctx.b.composite_extract(f32_ty, to_v, 2);
            let enter_xy = ctx.b.glsl(f32_ty, GLSL_N_MAX, &[fx, fy]);
            let enter = ctx.b.glsl(f32_ty, GLSL_N_MAX, &[enter_xy, fz]);
            let leave_xy = ctx.b.glsl(f32_ty, GLSL_N_MIN, &[tx, ty]);
            let leave = ctx.b.glsl(f32_ty, GLSL_N_MIN, &[leave_xy, tz]);

            let entered = ctx.b.glsl(f32_ty, GLSL_N_MAX, &[enter, zero_f]);
            let real = ctx.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[child, miss]);
            let crossed = ctx
                .b
                .emit_res(OP_F_ORD_GREATER_THAN_EQUAL, bool_ty, &[leave, enter]);
            let ahead = ctx
                .b
                .emit_res(OP_F_ORD_GREATER_THAN_EQUAL, bool_ty, &[leave, zero_f]);
            let within = ctx
                .b
                .emit_res(OP_F_ORD_LESS_THAN_EQUAL, bool_ty, &[entered, ray.tmax]);
            let hit = ctx.b.emit_res(OP_LOGICAL_AND, bool_ty, &[real, crossed]);
            let hit = ctx.b.emit_res(OP_LOGICAL_AND, bool_ty, &[hit, ahead]);
            let hit = ctx.b.emit_res(OP_LOGICAL_AND, bool_ty, &[hit, within]);

            // An ordered hit has a nonnegative entry. Clear the sign of -0 so both
            // zeroes tie. MISS sorts after even an infinite hit in unsigned order.
            let distance = if keys {
                let bits = ctx.b.bitcast(u32_ty, entered);
                let magnitude = ctx.b.const_u32(0x7fff_ffff);
                ctx.b.emit_res(OP_BITWISE_AND, u32_ty, &[bits, magnitude])
            } else {
                entered
            };
            let near = ctx.b.select(near_ty, hit, distance, far);
            let found = ctx.b.select(u32_ty, hit, child, miss);
            (near, found)
        };

        let (mut near, mut found) = if rdna1 && self.opts.target.rdna1_box_unroll {
            let hits: [_; 4] = std::array::from_fn(|i| {
                let child = self.b.composite_extract(u32_ty, children_vec, i as u32);
                let packed = std::array::from_fn(|k| w[4 + 3 * i + k]);
                let full = std::array::from_fn(|k| w[4 + 6 * i + k]);
                test(self, child, packed, full)
            });
            (hits.map(|pair| pair.0), hits.map(|pair| pair.1))
        } else {
            // Transpose child words into 4-wide vectors so child `i` extracts in O(1) without stack slots.
            let half_cols: [u32; 3] = std::array::from_fn(|h| {
                let elems = [w[4 + h], w[7 + h], w[10 + h], w[13 + h]];
                self.b.composite_construct(uvec4_ty, &elems)
            });
            let wide_cols: [u32; 6] = std::array::from_fn(|k| {
                let elems = [w[4 + k], w[10 + k], w[16 + k], w[22 + k]];
                self.b.composite_construct(uvec4_ty, &elems)
            });

            let zero = self.b.const_u32(0);
            let one = self.b.const_u32(1);
            let four = self.b.const_u32(4);
            let entry = self.b.current_label();
            let header = self.b.alloc_id();
            let body = self.b.alloc_id();
            let next = self.b.alloc_id();
            let done = self.b.alloc_id();
            self.b.branch(header);

            self.b.label(header);
            let i = self.b.alloc_id();
            let i_next = self.b.alloc_id();
            self.b.define(OP_PHI, u32_ty, i, &[zero, entry, i_next, next]);
            let near_phi: [u32; 4] = std::array::from_fn(|_| self.b.alloc_id());
            let near_next: [u32; 4] = std::array::from_fn(|_| self.b.alloc_id());
            let found_phi: [u32; 4] = std::array::from_fn(|_| self.b.alloc_id());
            let found_next: [u32; 4] = std::array::from_fn(|_| self.b.alloc_id());
            for k in 0..4 {
                self.b
                    .define(OP_PHI, near_ty, near_phi[k], &[far, entry, near_next[k], next]);
                self.b
                    .define(OP_PHI, u32_ty, found_phi[k], &[miss, entry, found_next[k], next]);
            }
            let more = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[i, four]);
            self.b.loop_merge(done, next);
            self.b.branch_cond(more, body, done);

            self.b.label(body);
            let extract = |ctx: &mut Self, column| {
                ctx.b
                    .emit_res(OP_VECTOR_EXTRACT_DYNAMIC, u32_ty, &[column, i])
            };
            let child = extract(self, children_vec);
            let packed = half_cols.map(|col| extract(self, col));
            let full = wide_cols.map(|col| extract(self, col));
            let (near, found) = test(self, child, packed, full);
            self.b.branch(next);

            self.b.label(next);
            for k in 0..4 {
                let kc = self.b.const_u32(k as u32);
                let is_k = self.b.emit_res(OP_I_EQUAL, bool_ty, &[i, kc]);
                self.b
                    .define(OP_SELECT, near_ty, near_next[k], &[is_k, near, near_phi[k]]);
                self.b
                    .define(OP_SELECT, u32_ty, found_next[k], &[is_k, found, found_phi[k]]);
            }
            self.b.define(OP_I_ADD, u32_ty, i_next, &[i, one]);
            self.b.branch(header);

            self.b.label(done);
            (near_phi, found_phi)
        };
        for (a, b) in [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)] {
            let swap = if keys {
                self.b
                    .emit_res(OP_U_LESS_THAN, bool_ty, &[near[b], near[a]])
            } else {
                let miss_a = self.b.emit_res(OP_I_EQUAL, bool_ty, &[found[a], miss]);
                let miss_b = self.b.emit_res(OP_I_EQUAL, bool_ty, &[found[b], miss]);
                let only_a = self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[miss_b]);
                let only_a = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[only_a, miss_a]);
                let same = self
                    .b
                    .emit_res(OP_LOGICAL_EQUAL, bool_ty, &[miss_a, miss_b]);
                let nearer = self
                    .b
                    .emit_res(OP_F_ORD_LESS_THAN, bool_ty, &[near[b], near[a]]);
                let nearer = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[same, nearer]);
                self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[only_a, nearer])
            };
            let (na, nb) = (near[a], near[b]);
            near[a] = self.b.select(near_ty, swap, nb, na);
            near[b] = self.b.select(near_ty, swap, na, nb);
            let (fa, fb) = (found[a], found[b]);
            found[a] = self.b.select(u32_ty, swap, fb, fa);
            found[b] = self.b.select(u32_ty, swap, fa, fb);
        }
        self.b.composite_construct(uvec4_ty, &found)
    }

    fn splat_f32_v3(&mut self, c: u32) -> u32 {
        let vec3_ty = self.b.ty_vec3_f32();
        self.b.const_composite(vec3_ty, &[c, c, c])
    }

    fn splat_u32_v3(&mut self, c: u32) -> u32 {
        let uvec3_ty = self.b.ty_uvec3();
        self.b.const_composite(uvec3_ty, &[c, c, c])
    }

    fn ray_slab_v3(
        &mut self,
        plane: u32,
        neg_origin: u32,
        origin_inf: u32,
        inv: u32,
        inv_exp0: u32,
        inv_inf: u32,
    ) -> u32 {
        if self.opts.target.rtz_f32 && !self.opts.strip_custom_ext_for_validation {
            let f32_ty = self.b.ty_f32();
            let vec3_ty = self.b.ty_vec3_f32();
            let axes: [u32; 3] = std::array::from_fn(|axis| {
                let [plane, neg_origin, inv] =
                    [plane, neg_origin, inv].map(|v| self.b.composite_extract(f32_ty, v, axis as u32));
                let from = self.b.emit_res(OP_F_ADD_RTZ, f32_ty, &[plane, neg_origin]);
                self.b.emit_res(OP_F_MUL_RTZ, f32_ty, &[from, inv])
            });
            return self.b.composite_construct(vec3_ty, &axes);
        }
        let vec3_ty = self.b.ty_vec3_f32();
        let bool_ty = self.b.ty_bool();
        let bvec3_ty = self.b.ty_vec(bool_ty, 3);
        let sum = self.b.emit_res(OP_F_ADD, vec3_ty, &[plane, neg_origin]);
        let part = self.b.emit_res(OP_F_SUB, vec3_ty, &[sum, plane]);
        let kept = self.b.emit_res(OP_F_SUB, vec3_ty, &[sum, part]);
        let lost_a = self.b.emit_res(OP_F_SUB, vec3_ty, &[plane, kept]);
        let lost_b = self.b.emit_res(OP_F_SUB, vec3_ty, &[neg_origin, part]);
        let lost = self.b.emit_res(OP_F_ADD, vec3_ty, &[lost_a, lost_b]);
        let plane_inf = self.b.emit_res(OP_IS_INF, bvec3_ty, &[plane]);
        let any_inf_add = self
            .b
            .emit_res(OP_LOGICAL_OR, bvec3_ty, &[plane_inf, origin_inf]);
        let from = self.ray_toward_zero_v3(sum, lost, any_inf_add);

        let product = self.b.emit_res(OP_F_MUL, vec3_ty, &[from, inv]);
        let a = self.ray_exponent_zero_v3(from);
        let scaled = self.b.emit_res(OP_F_MUL, vec3_ty, &[a, inv_exp0]);
        let unscaled = self.b.emit_res(OP_F_NEGATE, vec3_ty, &[scaled]);
        let lost = self.b.glsl(vec3_ty, GLSL_FMA, &[a, inv_exp0, unscaled]);
        let from_inf = self.b.emit_res(OP_IS_INF, bvec3_ty, &[from]);
        let any_inf_mul = self
            .b
            .emit_res(OP_LOGICAL_OR, bvec3_ty, &[from_inf, inv_inf]);
        self.ray_toward_zero_v3(product, lost, any_inf_mul)
    }

    fn ray_exponent_zero_v3(&mut self, x: u32) -> u32 {
        let uvec3_ty = self.b.ty_uvec3();
        let vec3_ty = self.b.ty_vec3_f32();
        let bool_ty = self.b.ty_bool();
        let bvec3_ty = self.b.ty_vec(bool_ty, 3);
        let size = self.b.glsl(vec3_ty, GLSL_F_ABS, &[x]);
        let smallest_s = self.b.const_f32(f32::MIN_POSITIVE);
        let smallest = self.splat_f32_v3(smallest_s);
        let tiny = self
            .b
            .emit_res(OP_F_ORD_LESS_THAN, bvec3_ty, &[size, smallest]);
        let up_s = self.b.const_f32(2f32.powi(64));
        let up = self.splat_f32_v3(up_s);
        let raised = self.b.emit_res(OP_F_MUL, vec3_ty, &[x, up]);
        let x = self.b.select(vec3_ty, tiny, raised, x);
        let bits = self.b.bitcast(uvec3_ty, x);
        let keep_s = self.b.const_u32(0x807F_FFFF);
        let keep = self.splat_u32_v3(keep_s);
        let bits = self.b.emit_res(OP_BITWISE_AND, uvec3_ty, &[bits, keep]);
        let one_s = self.b.const_u32(0x3F80_0000);
        let one = self.splat_u32_v3(one_s);
        let bits = self.b.emit_res(OP_BITWISE_OR, uvec3_ty, &[bits, one]);
        self.b.bitcast(vec3_ty, bits)
    }

    fn ray_toward_zero_v3(&mut self, rounded: u32, lost: u32, any_inf: u32) -> u32 {
        let uvec3_ty = self.b.ty_uvec3();
        let vec3_ty = self.b.ty_vec3_f32();
        let bool_ty = self.b.ty_bool();
        let bvec3_ty = self.b.ty_vec(bool_ty, 3);
        let zero_s = self.b.const_f32(0.0);
        let zero = self.splat_f32_v3(zero_s);
        let lost_up = self
            .b
            .emit_res(OP_F_ORD_GREATER_THAN, bvec3_ty, &[lost, zero]);
        let lost_down = self.b.emit_res(OP_F_ORD_LESS_THAN, bvec3_ty, &[lost, zero]);
        let up = self
            .b
            .emit_res(OP_F_ORD_GREATER_THAN, bvec3_ty, &[rounded, zero]);
        let down = self
            .b
            .emit_res(OP_F_ORD_LESS_THAN, bvec3_ty, &[rounded, zero]);
        let away_up = self.b.emit_res(OP_LOGICAL_AND, bvec3_ty, &[up, lost_down]);
        let away_down = self.b.emit_res(OP_LOGICAL_AND, bvec3_ty, &[down, lost_up]);
        let away = self
            .b
            .emit_res(OP_LOGICAL_OR, bvec3_ty, &[away_up, away_down]);
        let huge = self.b.emit_res(OP_IS_INF, bvec3_ty, &[rounded]);
        // In ray_slab_v3, stepping either infinity's encoding down by one
        // gives the largest finite value of that sign. Only step on overflow.
        let finite = self.b.emit_res(OP_LOGICAL_NOT, bvec3_ty, &[any_inf]);
        let step = self.b.select(bvec3_ty, huge, finite, away);
        let bits = self.b.bitcast(uvec3_ty, rounded);
        let one_s = self.b.const_u32(1);
        let one = self.splat_u32_v3(one_s);
        let closer = self.b.emit_res(OP_I_SUB, uvec3_ty, &[bits, one]);
        let bits = self.b.select(uvec3_ty, step, closer, bits);
        self.b.bitcast(vec3_ty, bits)
    }

    fn ray_sign_negative_v3(&mut self, x: u32) -> u32 {
        let uvec3_ty = self.b.ty_uvec3();
        let bool_ty = self.b.ty_bool();
        let bvec3_ty = self.b.ty_vec(bool_ty, 3);
        let bits = self.b.bitcast(uvec3_ty, x);
        let sign_s = self.b.const_u32(0x8000_0000);
        let sign = self.splat_u32_v3(sign_s);
        let sign = self.b.emit_res(OP_BITWISE_AND, uvec3_ty, &[bits, sign]);
        let zero_s = self.b.const_u32(0);
        let zero = self.splat_u32_v3(zero_s);
        self.b.emit_res(OP_I_NOT_EQUAL, bvec3_ty, &[sign, zero])
    }

    fn ray_settled(&mut self, x: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let bits = self.b.bitcast(u32_ty, x);
        let zero_f = self.b.const_f32(0.0);
        let zero = self.b.const_u32(0);
        let is_zero = self.b.emit_res(OP_F_ORD_EQUAL, bool_ty, &[x, zero_f]);
        let bits = self.b.select(u32_ty, is_zero, zero, bits);
        let nan = self.b.emit_res(OP_IS_NAN, bool_ty, &[x]);
        let canonical = self.b.const_u32(0xFFC0_0000);
        self.b.select(u32_ty, nan, canonical, bits)
    }

    // Loads only the three corners the kind names, plus the id word.
    fn triangle_corners_named(&mut self, at: u32, kind: u32) -> ([u32; 3], u32) {
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let vec3_ty = self.b.ty_vec3_f32();
        let eight = self.b.const_u32(8);
        let shift = self.b.emit_res(OP_I_MUL, u32_ty, &[kind, eight]);
        let mask = self.b.const_u32(0xff);
        let corners = std::array::from_fn(|j| {
            // One byte per kind: the byte offset of corner j.
            let table = (0..4).fold(0u32, |t, k| t | ((12 * CORNERS[k][j] as u32) << (8 * k)));
            let table = self.b.const_u32(table);
            let off = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[table, shift]);
            let off = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[off, mask]);
            let off = self.b.emit_res(OP_U_CONVERT, u64_ty, &[off]);
            let from = self.b.emit_res(OP_BITWISE_OR, u64_ty, &[at, off]);
            let base = self.title_va(from, 12);
            let (ptr, ty) = self.words_ptr(base, 0, 3, 4);
            let value = self.b.load_aligned(ty, ptr, 4);
            self.b.bitcast(vec3_ty, value)
        });
        (corners, self.node_word(at, 15))
    }

    // Loads the whole node and selects the corners by kind.
    fn triangle_corners_selected(&mut self, at: u32, kind: u32) -> ([u32; 3], u32) {
        let vec3_ty = self.b.ty_vec3_f32();
        let bool_ty = self.b.ty_bool();
        let uvec3_ty = self.b.ty_uvec3();
        let raw = self.node_words(at, 0, 16);
        let vertices: [u32; 5] = std::array::from_fn(|v| {
            let u = self
                .b
                .composite_construct(uvec3_ty, &[raw[3 * v], raw[3 * v + 1], raw[3 * v + 2]]);
            self.b.bitcast(vec3_ty, u)
        });
        let kinds: [u32; 4] = std::array::from_fn(|k| {
            let k = self.b.const_u32(k as u32);
            self.b.emit_res(OP_I_EQUAL, bool_ty, &[kind, k])
        });
        let corners = std::array::from_fn(|j| {
            let mut v = vertices[CORNERS[3][j]];
            for k in (0..3).rev() {
                v = self.b.select(vec3_ty, kinds[k], vertices[CORNERS[k][j]], v);
            }
            v
        });
        (corners, raw[15])
    }

    // Opens a block entered only when some of u, v, w is zero; returns (entry, merge).
    fn begin_tie_break(&mut self, off_edge_v: u32) -> (u32, u32) {
        let bool_ty = self.b.ty_bool();
        let all_off = (0..3).fold(None, |all, c| {
            let off = self.b.composite_extract(bool_ty, off_edge_v, c);
            Some(match all {
                Some(all) => self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[all, off]),
                None => off,
            })
        });
        let from = self.b.current_label();
        let tie = self.b.alloc_id();
        let merge = self.b.alloc_id();
        self.b.selection_merge(merge);
        self.b.branch_cond(all_off.unwrap(), merge, tie);
        self.b.label(tie);
        (from, merge)
    }

    // Closes the block: lanes that skipped it keep `skipped`.
    fn end_tie_break(&mut self, (from, merge): (u32, u32), skipped: u32, ok_v: u32) -> u32 {
        let bool_ty = self.b.ty_bool();
        let bvec3_ty = self.b.ty_vec(bool_ty, 3);
        let end = self.b.current_label();
        self.b.branch(merge);
        self.b.label(merge);
        self.invalidate_cache();
        self.b.phi(bvec3_ty, &[(skipped, from), (ok_v, end)])
    }

    fn lowered_triangle(&mut self, at: u32, kind: u32, ray: &Ray) -> u32 {
        let u32_ty = self.b.ty_u32();
        let f32_ty = self.b.ty_f32();
        let vec3_ty = self.b.ty_vec3_f32();
        let bool_ty = self.b.ty_bool();
        let bvec3_ty = self.b.ty_vec(bool_ty, 3);
        let uvec4_ty = self.b.ty_uvec4();

        let narrow = self.opts.target.gfx == super::HostGfx::Gfx10_1 && self.harness.is_none();
        let (corners, ids) = if narrow {
            self.triangle_corners_named(at, kind)
        } else {
            self.triangle_corners_selected(at, kind)
        };
        let eight = self.b.const_u32(8);
        let shift = self.b.emit_res(OP_I_MUL, u32_ty, &[kind, eight]);
        let id = self
            .b
            .emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[ids, shift]);

        let fmul = |ctx: &mut Self, a: u32, b: u32| ctx.b.emit_res(OP_F_MUL, f32_ty, &[a, b]);
        let fadd = |ctx: &mut Self, a: u32, b: u32| ctx.b.emit_res(OP_F_ADD, f32_ty, &[a, b]);
        let and = |ctx: &mut Self, a: u32, b: u32| ctx.b.emit_res(OP_LOGICAL_AND, bool_ty, &[a, b]);
        let or = |ctx: &mut Self, a: u32, b: u32| ctx.b.emit_res(OP_LOGICAL_OR, bool_ty, &[a, b]);
        let not = |ctx: &mut Self, a: u32| ctx.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[a]);
        let zero_f = self.b.const_f32(0.0);
        let zero_v3 = self.splat_f32_v3(zero_f);

        let orig_nan = self.b.emit_res(OP_IS_NAN, bvec3_ty, &[ray.origin]);
        let orig_inf = self.b.emit_res(OP_IS_INF, bvec3_ty, &[ray.origin]);
        let dir_nan = self.b.emit_res(OP_IS_NAN, bvec3_ty, &[ray.dir]);
        let inv_nan = self.b.emit_res(OP_IS_NAN, bvec3_ty, &[ray.inv]);
        let bad_v = self.b.emit_res(OP_LOGICAL_OR, bvec3_ty, &[orig_nan, orig_inf]);
        let bad_v = self.b.emit_res(OP_LOGICAL_OR, bvec3_ty, &[bad_v, dir_nan]);
        let bad_v = self.b.emit_res(OP_LOGICAL_OR, bvec3_ty, &[bad_v, inv_nan]);
        let bad_x = self.b.composite_extract(bool_ty, bad_v, 0);
        let bad_y = self.b.composite_extract(bool_ty, bad_v, 1);
        let bad_z = self.b.composite_extract(bool_ty, bad_v, 2);
        let tmax_nan = self.b.emit_res(OP_IS_NAN, bool_ty, &[ray.tmax]);
        let unusable = or(self, tmax_nan, bad_x);
        let unusable = or(self, unusable, bad_y);
        let unusable = or(self, unusable, bad_z);

        let split = |ctx: &mut Self, v: u32| -> [u32; 3] {
            std::array::from_fn(|c| ctx.b.composite_extract(f32_ty, v, c as u32))
        };
        let d = split(self, ray.dir);
        let wide_v = self.b.glsl(vec3_ty, GLSL_F_ABS, &[ray.dir]);
        let wide = split(self, wide_v);
        let ge = |ctx: &mut Self, a: u32, b: u32| {
            ctx.b
                .emit_res(OP_F_ORD_GREATER_THAN_EQUAL, bool_ty, &[a, b])
        };
        let x_over_y = ge(self, wide[0], wide[1]);
        let x_over_z = ge(self, wide[0], wide[2]);
        let y_over_z = ge(self, wide[1], wide[2]);
        let kz_x = and(self, x_over_y, x_over_z);
        let not_x_over_y = not(self, x_over_y);
        let kz_y = and(self, not_x_over_y, y_over_z);
        let pick = |ctx: &mut Self, v: [u32; 3], shift: usize| {
            let on_z = v[(2 + shift) % 3];
            let on_y = ctx.b.select(f32_ty, kz_y, v[(1 + shift) % 3], on_z);
            ctx.b.select(f32_ty, kz_x, v[shift % 3], on_y)
        };

        let from_v: [u32; 3] =
            std::array::from_fn(|k| self.b.emit_res(OP_F_SUB, vec3_ty, &[corners[k], ray.origin]));
        let from: [[u32; 3]; 3] = std::array::from_fn(|k| split(self, from_v[k]));
        let dz = pick(self, d, 0);
        let dx = pick(self, d, 1);
        let dy = pick(self, d, 2);
        let fz: [u32; 3] = std::array::from_fn(|k| pick(self, from[k], 0));
        let fx: [u32; 3] = std::array::from_fn(|k| pick(self, from[k], 1));
        let fy: [u32; 3] = std::array::from_fn(|k| pick(self, from[k], 2));
        let fz_v = self.b.composite_construct(vec3_ty, &fz);
        let fx_v = self.b.composite_construct(vec3_ty, &fx);
        let fy_v = self.b.composite_construct(vec3_ty, &fy);
        let dz_v = self.b.composite_construct(vec3_ty, &[dz, dz, dz]);
        let dx_v = self.b.composite_construct(vec3_ty, &[dx, dx, dx]);
        let dy_v = self.b.composite_construct(vec3_ty, &[dy, dy, dy]);
        let x_a = self.b.emit_res(OP_F_MUL, vec3_ty, &[fx_v, dz_v]);
        let x_b = self.b.emit_res(OP_F_MUL, vec3_ty, &[dx_v, fz_v]);
        let x_v = self.b.emit_res(OP_F_SUB, vec3_ty, &[x_a, x_b]);
        let y_a = self.b.emit_res(OP_F_MUL, vec3_ty, &[fy_v, dz_v]);
        let y_b = self.b.emit_res(OP_F_MUL, vec3_ty, &[dy_v, fz_v]);
        let y_v = self.b.emit_res(OP_F_SUB, vec3_ty, &[y_a, y_b]);
        let x = split(self, x_v);
        let y = split(self, y_v);
        // Lanes 0, 1, 2 compute u = cross(2, 1), v = cross(0, 2), w = cross(1, 0) in parallel.
        let x_to = self.b.composite_construct(vec3_ty, &[x[2], x[0], x[1]]);
        let x_from = self.b.composite_construct(vec3_ty, &[x[1], x[2], x[0]]);
        let y_to = self.b.composite_construct(vec3_ty, &[y[2], y[0], y[1]]);
        let y_from = self.b.composite_construct(vec3_ty, &[y[1], y[2], y[0]]);
        let c_a = self.b.emit_res(OP_F_MUL, vec3_ty, &[x_to, y_from]);
        let c_b = self.b.emit_res(OP_F_MUL, vec3_ty, &[y_to, x_from]);
        let uvw_v = self.b.emit_res(OP_F_SUB, vec3_ty, &[c_a, c_b]);
        let [u, v, w] = split(self, uvw_v);
        let uv = fadd(self, u, v);
        let uvw = fadd(self, uv, w);
        let det = fmul(self, uvw, dz);
        let t_v = self.b.emit_res(OP_F_MUL, vec3_ty, &[uvw_v, fz_v]);
        let [t0, t1, t2] = split(self, t_v);
        let t = fadd(self, t0, t1);
        let t = fadd(self, t, t2);

        let any_bvec3 = |ctx: &mut Self, bv: u32| {
            let b0 = ctx.b.composite_extract(bool_ty, bv, 0);
            let b1 = ctx.b.composite_extract(bool_ty, bv, 1);
            let b2 = ctx.b.composite_extract(bool_ty, bv, 2);
            let b01 = ctx.b.emit_res(OP_LOGICAL_OR, bool_ty, &[b0, b1]);
            ctx.b.emit_res(OP_LOGICAL_OR, bool_ty, &[b01, b2])
        };
        let back_v = self
            .b
            .emit_res(OP_F_ORD_LESS_THAN, bvec3_ty, &[uvw_v, zero_v3]);
        let front_v = self
            .b
            .emit_res(OP_F_ORD_GREATER_THAN, bvec3_ty, &[uvw_v, zero_v3]);
        let back = any_bvec3(self, back_v);
        let front = any_bvec3(self, front_v);

        let off_edge_v = self
            .b
            .emit_res(OP_F_UNORD_NOT_EQUAL, bvec3_ty, &[uvw_v, zero_v3]);
        // The tie-break only matters for a ray exactly on an edge.
        let tie_blocks = narrow.then(|| self.begin_tie_break(off_edge_v));
        let minus = self.b.const_f32(-1.0);
        let plus = self.b.const_f32(1.0);
        let dz_down = self.b.emit_res(OP_F_ORD_LESS_THAN, bool_ty, &[dz, zero_f]);
        let turn = self.b.select(f32_ty, dz_down, minus, plus);
        let turn_v = self.b.composite_construct(vec3_ty, &[turn, turn, turn]);
        // Vectorized top-left edge tie-breaker for edges (1->2, other=0), (2->0, other=1), (0->1, other=2).
        let along = self.b.emit_res(OP_F_SUB, vec3_ty, &[x_to, x_from]);
        let along = self.b.emit_res(OP_F_MUL, vec3_ty, &[along, turn_v]);
        let up = self.b.emit_res(OP_F_SUB, vec3_ty, &[y_to, y_from]);
        let ox = self.b.emit_res(OP_F_SUB, vec3_ty, &[x_v, x_from]);
        let ox = self.b.emit_res(OP_F_MUL, vec3_ty, &[ox, turn_v]);
        let ox = self.b.emit_res(OP_F_MUL, vec3_ty, &[ox, up]);
        let oy = self.b.emit_res(OP_F_SUB, vec3_ty, &[y_v, y_from]);
        let oy = self.b.emit_res(OP_F_MUL, vec3_ty, &[oy, along]);
        let away = self.b.emit_res(OP_F_SUB, vec3_ty, &[ox, oy]);
        let below = self
            .b
            .emit_res(OP_F_ORD_LESS_THAN, bvec3_ty, &[away, zero_v3]);
        let neg_up = self.b.emit_res(OP_F_NEGATE, vec3_ty, &[up]);
        let neg_along = self.b.emit_res(OP_F_NEGATE, vec3_ty, &[along]);
        let out = self.b.select(vec3_ty, below, up, neg_up);
        let rise = self.b.select(vec3_ty, below, neg_along, along);
        let out_below = self
            .b
            .emit_res(OP_F_ORD_LESS_THAN, bvec3_ty, &[out, zero_v3]);
        let out_zero = self.b.emit_res(OP_F_ORD_EQUAL, bvec3_ty, &[out, zero_v3]);
        let rising = self
            .b
            .emit_res(OP_F_ORD_GREATER_THAN, bvec3_ty, &[rise, zero_v3]);
        let flat = self.b.emit_res(OP_LOGICAL_AND, bvec3_ty, &[out_zero, rising]);
        let edge_v = self.b.emit_res(OP_LOGICAL_OR, bvec3_ty, &[out_below, flat]);
        let ok_v = self.b.emit_res(OP_LOGICAL_OR, bvec3_ty, &[off_edge_v, edge_v]);
        let ok_v = match tie_blocks {
            Some(blocks) => self.end_tie_break(blocks, off_edge_v, ok_v),
            None => ok_v,
        };
        let ok0 = self.b.composite_extract(bool_ty, ok_v, 0);
        let ok1 = self.b.composite_extract(bool_ty, ok_v, 1);
        let ok2 = self.b.composite_extract(bool_ty, ok_v, 2);

        let both = and(self, back, front);
        let inside = not(self, both);
        let inside = and(self, inside, ok0);
        let inside = and(self, inside, ok1);
        let inside = and(self, inside, ok2);
        let det_nonzero = self
            .b
            .emit_res(OP_F_UNORD_NOT_EQUAL, bool_ty, &[det, zero_f]);
        let td = fmul(self, t, det);
        let ahead = self
            .b
            .emit_res(OP_F_ORD_GREATER_THAN_EQUAL, bool_ty, &[td, zero_f]);
        let hit = and(self, inside, det_nonzero);
        let hit = and(self, hit, ahead);

        let det_bits = self.ray_settled(det);
        let sign = self.b.const_u32(0x8000_0000);
        let sign = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[det_bits, sign]);
        let inf = self.b.const_u32(0x7F80_0000);
        let missed = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[sign, inf]);
        let t_bits = self.ray_settled(t);
        let distance = self.b.select(u32_ty, hit, t_bits, missed);

        let scaled_v = self.b.emit_res(OP_F_MUL, vec3_ty, &[uvw_v, dz_v]);
        let scaled = split(self, scaled_v);
        let three = self.b.const_u32(3);
        let weight = |ctx: &mut Self, which: u32| {
            let which = ctx.b.emit_res(OP_BITWISE_AND, u32_ty, &[which, three]);
            let mut value = scaled[0];
            for (k, &s) in scaled.iter().enumerate().skip(1) {
                let k = ctx.b.const_u32(k as u32);
                let is = ctx.b.emit_res(OP_I_EQUAL, bool_ty, &[which, k]);
                value = ctx.b.select(f32_ty, is, s, value);
            }
            ctx.ray_settled(value)
        };
        let first = weight(self, id);
        let two = self.b.const_u32(2);
        let next = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[id, two]);
        let second = weight(self, next);

        let zero = self.b.const_u32(0);
        let one = self.b.const_u32(0x3F80_0000);
        let words = [
            self.b.select(u32_ty, unusable, inf, distance),
            self.b.select(u32_ty, unusable, one, det_bits),
            self.b.select(u32_ty, unusable, zero, first),
            self.b.select(u32_ty, unusable, zero, second),
        ];
        self.b.composite_construct(uvec4_ty, &words)
    }
}

struct Ray {
    tmax: u32,
    origin: u32,
    dir: u32,
    inv: u32,
}
