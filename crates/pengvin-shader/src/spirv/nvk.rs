use super::builder::Builder;
use super::cfg::Cfg;
use super::lower::LoweringCtx;
use super::ops::*;
use crate::gfx10::Encoding;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Loads {
    Portable,
    BoundedOnly,
    Mutable,
    Invariant,
}

impl Loads {
    pub(super) fn analyze(cfg: &Cfg, enabled: bool, stream: bool) -> Self {
        if !enabled {
            return Self::Portable;
        }
        let mut barrier = false;
        let mut loads = Self::Invariant;
        for inst in cfg.blocks.iter().flat_map(|block| &block.insts) {
            let Some(name) = inst.name() else {
                return Self::Portable;
            };
            barrier |= name.starts_with("s_barrier");
            if name.starts_with("s_dcache_")
                || name.contains("_inv")
                || name.contains("_wb")
            {
                return Self::Portable;
            }
            if name.contains("atomic") {
                loads = Self::BoundedOnly;
            } else if loads == Self::Invariant
                && name.contains("store")
                && matches!(
                    inst.encoding,
                    Encoding::Global
                        | Encoding::Flat
                        | Encoding::Smem
                        | Encoding::Mubuf
                        | Encoding::Mtbuf
                        | Encoding::Mimg
                )
            {
                loads = Self::Mutable;
            }
        }
        if barrier && (!stream || loads != Self::Invariant) {
            Self::Portable
        } else {
            loads
        }
    }
}

impl Builder {
    pub(super) fn nvk_half_rtz(&mut self, bits: u32) -> u32 {
        let word = self.ty_u32();
        self.emit_res(OP_NVK_HALF_RTZ, word, &[bits])
    }

    pub(super) fn nvk_typed_half(&mut self, bits: u32) -> u32 {
        let word = self.ty_u32();
        self.emit_res(OP_NVK_TYPED_HALF, word, &[bits])
    }

    pub(super) fn nvk_image_slot(&mut self, slot: u32, class: u32, packed: u32) -> u32 {
        let ty = self.ty_u32();
        let packed = self.const_u32(packed);
        self.emit_res(OP_NVK_IMAGE_SLOT, ty, &[slot, class, packed])
    }

    pub(super) fn nvk_imad(&mut self, a: u32, b: u32, c: u32) -> u32 {
        let ty = self.ty_u32();
        let id = self.emit_res(OP_NVK_I_MAD, ty, &[a, b, c]);
        self.record_imad_bits(id, a, b, c);
        id
    }

    pub(super) fn nvk_alignbyte(&mut self, hi: u32, lo: u32, offset: u32) -> u32 {
        let ty = self.ty_u32();
        self.emit_res(OP_NVK_ALIGN_BYTE, ty, &[hi, lo, offset])
    }
}

impl super::ShaderOptions {
    pub(super) fn nvk_sfu(&self) -> bool {
        self.target.nvk_ir && self.target.fast_shaders && self.harness.is_none()
            && self.probe.is_none() && self.card_check.is_none() && self.card_range.is_none()
    }

    pub fn nvk_sfu_program(&self, code: &[u8]) -> bool {
        self.nvk_sfu() && code.as_chunks::<4>().0.iter().any(|&raw| {
            let w = u32::from_le_bytes(raw);
            (w >> 25 == 0x3f && matches!(w >> 9 & 255, 0x27 | 0x35 | 0x36))
                || matches!(w >> 16, 0xd5a7 | 0xd5b5 | 0xd5b6)
        })
    }
}

impl LoweringCtx<'_> {
    pub(super) fn nvk_log(&mut self, x: u32) -> u32 {
        let ty = self.b.ty_f32();
        let boolean = self.b.ty_bool();
        let zero = self.b.const_f32(0.0);
        let neg = self.b.emit_res(OP_F_ORD_LESS_THAN, boolean, &[x, zero]);
        let nan = self.b.const_f32_bits(0xffc0_0000);
        let minus_inf = self.b.const_f32(f32::NEG_INFINITY);
        let small = self.b.const_f32(f32::MIN_POSITIVE);
        let magnitude = self.b.glsl(ty, GLSL_F_ABS, &[x]);
        let tiny = self.b.emit_res(OP_F_ORD_LESS_THAN, boolean, &[magnitude, small]);
        let log = self.b.glsl(ty, GLSL_LOG2, &[x]);
        let signed = self.b.select(ty, neg, nan, log);
        let v = self.b.select(ty, tiny, minus_inf, signed);
        let unordered = self.b.emit_res(OP_IS_NAN, boolean, &[x]);
        self.b.select(ty, unordered, x, v)
    }

    pub(super) fn nvk_turns(&mut self, x: u32, cosine: bool) -> u32 {
        let ty = self.b.ty_f32();
        let boolean = self.b.ty_bool();
        let zero = self.b.const_f32(0.0);
        let half = self.b.const_f32(0.5);
        let quarter = self.b.const_f32(0.25);
        let tau = self.b.const_f32(std::f32::consts::TAU);
        let whole = self.b.glsl(ty, GLSL_ROUND_EVEN, &[x]);
        let frac = self.b.emit_res(OP_F_SUB, ty, &[x, whole]);
        let size = self.b.glsl(ty, GLSL_F_ABS, &[frac]);
        let (phase, negative) = if cosine {
            let delta = self.b.emit_res(OP_F_SUB, ty, &[quarter, size]);
            let phase = self.b.glsl(ty, GLSL_F_ABS, &[delta]);
            (phase, self.b.emit_res(OP_F_ORD_LESS_THAN, boolean, &[delta, zero]))
        } else {
            let reflected = self.b.emit_res(OP_F_SUB, ty, &[half, size]);
            let phase = self.b.glsl(ty, GLSL_F_MIN, &[size, reflected]);
            (phase, self.b.emit_res(OP_F_ORD_LESS_THAN, boolean, &[frac, zero]))
        };
        let radians = self.b.emit_res(OP_F_MUL, ty, &[phase, tau]);
        let v = self.b.glsl(ty, GLSL_SIN, &[radians]);
        let minus = self.b.emit_res(OP_F_NEGATE, ty, &[v]);
        let value = self.b.select(ty, negative, minus, v);
        let axis = self.b.emit_res(OP_F_ORD_EQUAL, boolean, &[phase, zero]);
        let value = self.b.select(ty, axis, zero, value);
        if cosine { return value; }
        let origin = self.b.emit_res(OP_F_ORD_EQUAL, boolean, &[x, zero]);
        self.b.select(ty, origin, x, value)
    }
}

impl LoweringCtx<'_> {
    pub(super) fn nvk_loads(&self) -> bool {
        self.nvk_loads != Loads::BoundedOnly && self.nvk_bounded_loads()
    }

    pub(super) fn nvk_bounded_loads(&self) -> bool {
        self.nvk_loads != Loads::Portable && !self.coherent && self.reads_cannot_fault()
    }

    pub(super) fn nvk_raw_words(&mut self, base: u32, offset: u32, size: u32, active: u32, n: u32) -> Vec<u32> {
        let word = self.b.ty_u32();
        let ty = if n == 1 { word } else { self.b.ty_vec(word, n) };
        let mode = self.b.const_u32(match self.nvk_loads {
            Loads::Invariant => 2,
            Loads::Mutable => 1,
            Loads::BoundedOnly | Loads::Portable => 0,
        });
        let value = self.b.emit_res(OP_NVK_RAW_WORDS, ty, &[base, offset, size, active, mode]);
        (0..n).map(|i| if n == 1 { value } else { self.b.composite_extract(word, value, i) }).collect()
    }

    pub(super) fn nvk_read_block(&mut self, at: u32, guards: &[u32]) -> Vec<u32> {
        let align = self.b.alignment(at).min(16);
        let n = guards.len() as u32;
        let word = self.b.ty_u32();
        let ty = if n == 1 { word } else { self.b.ty_vec(word, n) };
        let enabled = if guards.iter().all(|&v| v == guards[0]) {
            guards[0]
        } else {
            let flag = self.b.ty_bool();
            let flags = self.b.ty_vec(flag, n);
            self.b.composite_construct(flags, guards)
        };
        let mode = self.b.const_u32(align | (u32::from(self.nvk_loads == Loads::Invariant) << 8));
        let value = self.b.emit_res(OP_NVK_READ_BLOCK, ty, &[at, enabled, mode]);
        (0..n).map(|i| if n == 1 { value } else { self.b.composite_extract(word, value, i) }).collect()
    }

    pub(super) fn nvk_indexed_row(&mut self, base: u32, delta: u32, valid: u32, n: u32) -> Vec<u32> {
        let word = self.b.ty_u32();
        let ty = self.b.ty_vec(word, n);
        let mode = self.b.const_u32(u32::from(self.nvk_loads == Loads::Invariant));
        let value = self.b.emit_res(OP_NVK_INDEXED_ROW, ty, &[base, delta, valid, mode]);
        (0..n).map(|i| self.b.composite_extract(word, value, i)).collect()
    }

    pub(super) fn nvk_bounded_words(
        &mut self,
        base: u32,
        offset: u32,
        limit: u32,
        count: usize,
    ) -> Vec<u32> {
        let wide = self.b.ty_u64();
        let warp = self.opts.nvk_constants() && self.opts.stage == super::ShaderStage::Compute;
        let first = if warp { base } else { self.b.emit_res(OP_I_ADD, wide, &[base, offset]) };
        self.nvk_word_chunks(first, count, |ctx, ty, at, k| {
            let start = ctx.word_address(offset, k);
            if warp {
                ctx.b.emit_res(OP_NVK_WARP_BLOCK, ty, &[base, start, limit])
            } else {
                ctx.b.emit_res(OP_NVK_LOAD_BOUNDED, ty, &[at, start, limit])
            }
        })
    }

    pub(super) fn nvk_words(&mut self, base: u32, count: usize, scalar: bool) -> Vec<u32> {
        let op = if scalar {
            OP_NVK_LOAD_SCALAR
        } else if self.nvk_loads == Loads::Invariant {
            OP_NVK_LOAD_INVARIANT
        } else {
            OP_NVK_LOAD_MUTABLE
        };
        self.nvk_word_chunks(base, count, |ctx, ty, at, _| {
            let align = ctx.b.alignment(at).max(if scalar { 4 } else { 1 });
            let align = ctx.b.const_u32(align);
            ctx.b.emit_res(op, ty, &[at, align])
        })
    }

    fn nvk_word_chunks(
        &mut self,
        base: u32,
        count: usize,
        mut load: impl FnMut(&mut Self, u32, u32, usize) -> u32,
    ) -> Vec<u32> {
        let word = self.b.ty_u32();
        let mut words = Vec::with_capacity(count);
        for (k, n) in Self::word_chunks(count) {
            let at = self.word_address(base, k);
            let ty = if n == 1 {
                word
            } else {
                self.b.ty_vec(word, n as u32)
            };
            let value = load(self, ty, at, k);
            for j in 0..n {
                words.push(if n == 1 {
                    value
                } else {
                    self.b.composite_extract(word, value, j as u32)
                });
            }
        }
        words
    }
}
