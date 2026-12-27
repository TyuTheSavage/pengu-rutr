//! Keep C2 and C3 caster coverage and receiver selection in sync.
//! Ultra also samples a double-resolution private C2 tile.
use super::builder::Builder;
use super::ops::*;
use crate::gfx10::Operand;

pub(crate) const DESCRIPTOR: u32 = 40;
const _: () = assert!(DESCRIPTOR > super::LIVE_PROBE_ADDRESS + 1 && DESCRIPTOR + 8 <= 64);

pub const SUN_BIAS_WORD: u32 = DESCRIPTOR + 8;
// Keep the title's own dither span (~0.00879). The outer map can lack
// blockers through edge 0.476 even when both projections are in bounds.
// Reserve only the last 1% in addition to the native filter guard.
pub const SUN_INSET: f32 = 0.01;
const CASTER_MARGIN: f32 = 0.11;
const _: () = assert!(CASTER_MARGIN > SUN_INSET + 0.009);

pub(crate) const INSET_WORD: u32 = SUN_BIAS_WORD + 1;
const _: () = assert!(INSET_WORD < 50);

pub(crate) const MASK_EDGE: [f32; 2] = [f32::from_bits(0x4185_5556), -7.0];
pub(crate) const FOUR_REGIONS: [u32; 2] = [4, 0x81fe];
pub(crate) const OUTER_BYTES: u32 = 3 * 4;
pub(crate) const TILE_ROWS: [f32; 2] = [0.5, 0.75];

// The tile classifiers and resolves must agree on when the distant mask
// is needed. The mask starts at the edge of C0..C2 even when C3 extends
// the atlas. Keep the four-map score for the separate squared atlas fade.
pub fn sun_mask_program(id: u32) -> bool {
    matches!(id, 0xaa03_42dc | 0x3c49_aa53 | 0x3f15_731f)
}

// At each saturating mask instruction the three-map score is still live.
// Both halves of a paired resolve have their own score.
fn mask_site(at: u32) -> Option<(u32, u8)> {
    Some(match at {
        0x0650 => (0xaa03_42dc, 19),
        0x066c => (0x3c49_aa53, 19),
        0x18e8 => (0x3f15_731f, 33),
        0x23dc => (0x9de7_f4ae, 26),
        0x320c => (0x8d12_8a5b, 26),
        0x337c => (0x4b86_febb, 45),
        0x4788 => (0x795c_a349, 45),
        0x7ba4 => (0x4b86_febb, 40),
        0x9964 => (0x795c_a349, 40),
        _ => return None,
    })
}

pub(crate) fn mask_register(code: &[u8], at: u32) -> Option<u8> {
    // Reject unrelated sites before hashing the complete shader.
    let (id, reg) = mask_site(at)?;
    (super::program_id(code) == id).then_some(reg)
}

pub(super) fn mask_operand(ctx: &mut super::lower::LoweringCtx<'_>, original: u32, add: bool) -> u32 {
    if !ctx.opts.long_sun_depth || ctx.opts.stage != super::ShaderStage::Compute
        || ctx.opts.harness.is_some() || ctx.opts.variants.is_some()
    {
        return original;
    }
    let Some(reg) = mask_register(&ctx.plan.program, ctx.at) else {
        return original;
    };
    let bits = ctx.read_vgpr(reg);
    let b = &mut ctx.b;
    let float = b.ty_f32();
    let mut edge = b.bitcast(float, bits);
    if add {
        // First pixel of a pair shares (edge * scale - 7) with the atlas.
        // Recreate only the addend of its saturating +1 mask instruction.
        let [scale, offset] = MASK_EDGE.map(|k| b.const_f32(k));
        let scaled = b.emit_res(OP_F_MUL, float, &[edge, scale]);
        edge = b.emit_res(OP_F_ADD, float, &[scaled, offset]);
    }
    // A rejected outer fit publishes unity. Keep its original operand.
    let boolean = b.ty_bool();
    let factor = depth_factor(b);
    let one = b.const_f32(1.0);
    let extended = b.emit_res(OP_F_ORD_LESS_THAN, boolean, &[factor, one]);
    b.select(float, extended, edge, original)
}

fn depth_factor(b: &mut Builder) -> u32 {
    let uint = b.ty_u32();
    let float = b.ty_f32();
    let pc = b.push_constants_var();
    b.add_interface_var(pc);
    let ptr = b.ty_ptr(SC_PUSH_CONSTANT, uint);
    let zero = b.const_u32(0);
    let word = b.const_u32(SUN_BIAS_WORD);
    let at = b.access_chain(ptr, pc, &[zero, word]);
    let bits = b.load(uint, at);
    b.bitcast(float, bits)
}

// C2 edge, jittered eligibility limit and C1 edge at each first-set-bit
// instruction. Paired pixels are independent.
fn selector(id: u32, at: u32) -> Option<[u8; 3]> {
    match (id, at) {
        (0x9de7_f4ae, 0x15a4) => Some([39, 4, 26]),
        (0x8d12_8a5b, 0x1600) => Some([39, 6, 26]),
        (0x4b86_febb, 0x1fc0) | (0x795c_a349, 0x2140) => Some([48, 7, 45]),
        (0x4b86_febb, 0x69e8) | (0x795c_a349, 0x7f3c) => Some([51, 8, 40]),
        _ => None,
    }
}

pub(crate) fn edge_registers(code: &[u8], at: u32) -> Option<[u8; 3]> {
    selector(super::program_id(code), at)
}

pub(super) fn handoff(b: &mut Builder, mask: u32, selected: u32, scores: [u32; 3]) -> u32 {
    let uint = b.ty_u32();
    let float = b.ty_f32();
    let boolean = b.ty_bool();
    let pc = b.push_constants_var();
    b.add_interface_var(pc);
    let ptr = b.ty_ptr(SC_PUSH_CONSTANT, uint);
    let zero = b.const_u32(0);
    let index = b.const_u32(INSET_WORD);
    let at = b.access_chain(ptr, pc, &[zero, index]);
    let bits = b.load(uint, at);
    let inset = b.bitcast(float, bits);
    let enabled = b.emit_res(OP_I_NOT_EQUAL, boolean, &[bits, zero]);

    // The forward-shifted C2 square also has a near edge. Protect receivers
    // within twice the C1 radius on that side of the fit.
    // The limit already contains the per-pixel dither. Widening it again
    // switches receivers to C3 before its casters cover the same surface.
    let [edge, limit, inner] = scores.map(|v| b.bitcast(float, v));
    let threshold = b.emit_res(OP_F_SUB, float, &[limit, inset]);
    let rim = b.emit_res(OP_F_ORD_GREATER_THAN_EQUAL, boolean, &[edge, threshold]);
    let one = b.const_f32(1.0);
    let far = b.emit_res(OP_F_ORD_GREATER_THAN, boolean, &[inner, one]);
    let two = b.const_u32(2);
    let three = b.const_u32(3);
    let eight = b.const_u32(8);
    let middle = b.emit_res(OP_I_EQUAL, boolean, &[selected, two]);
    let outer = b.emit_res(OP_BITWISE_AND, uint, &[mask, eight]);
    let eligible = b.emit_res(OP_I_NOT_EQUAL, boolean, &[outer, zero]);
    let change = [middle, eligible, far, rim]
        .into_iter()
        .fold(enabled, |a, v| b.emit_res(OP_LOGICAL_AND, boolean, &[a, v]));
    b.select(uint, change, three, selected)
}

// The two four-region tree batch programs use a positive extent for XY
// overlap, and a negative extent for containment. Only the latter removes
// a C2 caster from C3. Preserve the C2 overlap test and all LOD/area tests.
const BATCH: u32 = 0x0d9e_b586;
const IMPOSTERS: u32 = 0x7e44_a88b;

pub fn sun_caster_program(id: u32) -> bool {
    matches!(id, BATCH | IMPOSTERS)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Containment {
    pub count: u8,
    pub flags: u8,
    pub radius: u8,
    pub shrink: f32,
}

fn containment(id: u32, at: usize) -> Option<Containment> {
    let (count, flags, radius, depth) = match (id, at) {
        (BATCH, 0x2cbc | 0x2ccc) => (31, 30, 87, false),
        (BATCH, 0x2cd4) => (31, 30, 78, true),
        (IMPOSTERS, 0x2c20 | 0x2c30) => (29, 14, 71, false),
        (IMPOSTERS, 0x2c38) => (29, 14, 62, true),
        _ => return None,
    };
    // Radius is half the width. The resolve magnifies the outer depth
    // interval by five when computing the edge score.
    let shrink = 2.0 * CASTER_MARGIN / if depth { 5.0 } else { 1.0 };
    Some(Containment {
        count,
        flags,
        radius,
        shrink,
    })
}

pub(crate) fn caster_site(code: &[u8], at: usize) -> Option<Containment> {
    if !matches!(
        (code.len(), at),
        (37_184, 0x2cbc | 0x2ccc | 0x2cd4) | (17_088, 0x2c20 | 0x2c30 | 0x2c38)
    ) {
        return None;
    }
    containment(super::program_id(code), at)
}

impl Containment {
    pub(super) fn distance(
        self,
        b: &mut Builder,
        distance: u32,
        count: u32,
        flags: u32,
        radius: u32,
    ) -> u32 {
        let uint = b.ty_u32();
        let float = b.ty_f32();
        let boolean = b.ty_bool();
        let pc = b.push_constants_var();
        b.add_interface_var(pc);
        let ptr = b.ty_ptr(SC_PUSH_CONSTANT, uint);
        let zero = b.const_u32(0);
        let index = b.const_u32(INSET_WORD);
        let at = b.access_chain(ptr, pc, &[zero, index]);
        let bits = b.load(uint, at);
        let expected = b.const_u32(SUN_INSET.to_bits());
        let enabled = b.emit_res(OP_I_EQUAL, boolean, &[bits, expected]);
        let [four, known] = FOUR_REGIONS.map(|k| b.const_u32(k));
        let regions = b.emit_res(OP_I_EQUAL, boolean, &[count, four]);
        let mode = b.emit_res(OP_I_EQUAL, boolean, &[flags, known]);
        let view = b.emit_res(OP_LOGICAL_AND, boolean, &[regions, mode]);
        let active = b.emit_res(OP_LOGICAL_AND, boolean, &[enabled, view]);
        let radius = b.bitcast(float, radius);
        let fraction = b.const_f32(self.shrink);
        let margin = b.emit_res(OP_F_MUL, float, &[radius, fraction]);
        // -extent >= abs(center - origin) - radius + margin
        let adjusted = b.emit_res(OP_F_ADD, float, &[distance, margin]);
        b.select(float, active, adjusted, distance)
    }
}

// Each selector loads slope, base and cap as three adjacent instructions.
// Match the actual resolve and byte offsets. The preceding +152 projection
// coefficient also participates in the comparison and must stay unchanged.
fn bias_site(id: u32, at: usize, offset: u16) -> bool {
    let relative = match offset {
        288 => 0,
        272 => 8,
        304 => 16,
        _ => return false,
    };
    matches!(
        (id, at.checked_sub(relative)),
        (0x9de7_f4ae, Some(0x15bc))
            | (0x8d12_8a5b, Some(0x16b0))
            | (0x4b86_febb, Some(0x1fd8 | 0x6a00))
            | (0x795c_a349, Some(0x2204 | 0x8018))
    )
}

pub(crate) fn bias_load(code: &[u8], at: usize, offset: u16) -> bool {
    matches!(offset, 272 | 288 | 304) && bias_site(super::program_id(code), at, offset)
}

// All three terms are normalized depth distances. Scaling them together
// preserves both the slope response and its clamp in world units. The
// register used to address each array is four times the selected cascade.
pub(super) fn receiver_bias(b: &mut Builder, byte_index: u32, value: u32) -> u32 {
    let uint = b.ty_u32();
    let float = b.ty_f32();
    let boolean = b.ty_bool();
    let outer = b.const_u32(OUTER_BYTES);
    let is_outer = b.emit_res(OP_I_EQUAL, boolean, &[byte_index, outer]);
    let factor = depth_factor(b);
    let input = b.bitcast(float, value);
    let adjusted = b.emit_res(OP_F_MUL, float, &[input, factor]);
    let result = b.bitcast(uint, adjusted);
    b.select(uint, is_outer, result, value)
}

// Each range is dominated by a load from the image table at +0x360.
// Check the source register too: noise and alpha reads are interleaved.
fn resolve_id(len: usize, offset: usize, base: u8) -> Option<u32> {
    match (len, offset, base) {
        // Per-pixel opaque and alpha programs, including the second alpha path.
        (16_896, 0x1c00..=0x1fe0, 56) => Some(0x9de7_f4ae),
        (20_608, 0x1cb0..=0x205c, 48) | (20_608, 0x2480..=0x2a84, 56) => Some(0x8d12_8a5b),
        (40_000, 0x26ac..=0x2fb8 | 0x703c..=0x786c, 72) => Some(0x4b86_febb),
        (47_680, 0x2884..=0x2d84 | 0x3170..=0x3890, 40)
        | (47_680, 0x4174..=0x4400, 32)
        | (47_680, 0x8610..=0x8834 | 0x8b9c..=0x8ec4 | 0x9400..=0x9624, 48) => Some(0x795c_a349),
        _ => None,
    }
}

// The live, unoffset atlas UV pair differs for the two paired receivers.
fn center_register(id: u32, offset: usize) -> Option<u8> {
    match id {
        0x9de7_f4ae | 0x8d12_8a5b => Some(10),
        0x4b86_febb if offset >= 0x703c => Some(14),
        0x795c_a349 if offset >= 0x8610 => Some(42),
        0x4b86_febb | 0x795c_a349 => Some(22),
        _ => None,
    }
}

pub(crate) fn atlas_center(code: &[u8], offset: usize, rsrc: Operand) -> Option<u8> {
    let Operand::Scalar {
        code: base,
        dwords: 8,
    } = rsrc
    else {
        return None;
    };
    let id = resolve_id(code.len(), offset, base)?;
    if id != super::program_id(code) {
        return None;
    }
    center_register(id, offset)
}

pub(super) fn sample(
    b: &mut Builder,
    args: [u32; 8],
    mut coord: [u32; 4],
    center: [u32; 2],
) -> u32 {
    let uint = b.ty_u32();
    let float = b.ty_f32();
    let boolean = b.ty_bool();
    let vec4 = b.ty_vec4_f32();
    let pc = b.push_constants_var();
    let ptr = b.ty_ptr(SC_PUSH_CONSTANT, uint);
    let zero = b.const_u32(0);
    let word = |b: &mut Builder, i: u32| {
        let index = b.const_u32(DESCRIPTOR + i);
        let at = b.access_chain(ptr, pc, &[zero, index]);
        b.load(uint, at)
    };
    let first = word(b, 0);
    let armed = b.emit_res(OP_I_NOT_EQUAL, boolean, &[first, zero]);
    // Route the entire kernel by the receiver, even when a tap crosses a tile border.
    let [x, y] = center.map(|v| b.bitcast(float, v));
    let [start, end] = TILE_ROWS.map(|k| b.const_f32(k));
    let lo = b.emit_res(OP_F_ORD_GREATER_THAN_EQUAL, boolean, &[y, start]);
    let hi = b.emit_res(OP_F_ORD_LESS_THAN, boolean, &[y, end]);
    let inside = b.emit_res(OP_LOGICAL_AND, boolean, &[lo, hi]);
    let use_c2 = b.emit_res(OP_LOGICAL_AND, boolean, &[armed, inside]);

    // Branch per lane, with a uniform raw descriptor in each arm. A zero
    // first word disables the override and must never be sampled.
    let tile = b.alloc_id();
    let atlas = b.alloc_id();
    let merge = b.alloc_id();
    b.selection_merge_lanes(merge);
    b.branch_cond(use_c2, tile, atlas);
    b.label(tile);
    let mut desc = [first; 8];
    for (i, dst) in desc.iter_mut().enumerate().skip(1) {
        *dst = word(b, i as u32);
    }
    // The title builds taps at 1/4096. Halve the displacement around
    // the same receiver on the 8192 map. Remove the atlas Y origin before
    // averaging, then expand the quarter-height tile to the whole image.
    let half = b.const_f32(0.5);
    let two = b.const_f32(2.0);
    let sum_x = b.emit_res(OP_F_ADD, float, &[x, coord[0]]);
    coord[0] = b.emit_res(OP_F_MUL, float, &[sum_x, half]);
    let base_y = b.emit_res(OP_F_SUB, float, &[y, start]);
    let tap_y = b.emit_res(OP_F_SUB, float, &[coord[1], start]);
    let sum_y = b.emit_res(OP_F_ADD, float, &[base_y, tap_y]);
    coord[1] = b.emit_res(OP_F_MUL, float, &[sum_y, two]);
    let mut other = args;
    let uvec8 = b.ty_uvec8();
    other[1] = b.composite_construct(uvec8, &desc);
    other[3] = b.composite_construct(vec4, &coord);
    let separate = b.emit_res(OP_TEX_SAMPLE, vec4, &other);
    b.branch(merge);
    b.label(atlas);
    let original = b.emit_res(OP_TEX_SAMPLE, vec4, &args);
    b.branch(merge);
    b.label(merge);
    b.phi(vec4, &[(separate, tile), (original, atlas)])
}
