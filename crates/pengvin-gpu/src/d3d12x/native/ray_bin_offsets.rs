use pengvin_shader::{HostGfx, ResourceType, RootType, ShaderOptions, UsedResource, Wave64};
use sha2::{Digest, Sha256};

// CS_GenerateRayBinOffsets (dfd3007e). A second program has the same short name.
const RAY_BIN_OFFSETS: [u8; 32] = [
    0xdb, 0xc4, 0x51, 0x14, 0x0f, 0xb3, 0x05, 0x62, 0x5b, 0xa3, 0xd8, 0x44, 0x2f, 0x77, 0xa1, 0x69,
    0x37, 0x22, 0x29, 0xe0, 0x5e, 0xd4, 0x2d, 0xf4, 0xcb, 0x05, 0x0c, 0xb0, 0x36, 0xbb, 0x8a, 0x0d,
];

// The fifth descriptor in the table pointed to by s5 supplies the
// grid dimensions and the number of pages per tile.
pub(super) const GRID: UsedResource = UsedResource {
    kind: ResourceType::Cbv,
    root: RootType::Table,
    table_offset_dwords: 32,
    lower_bound: 3,
    stride: 0,
    dwords: 4,
    user_data: 5,
    slot: 1,
};

pub(super) fn matches_abi(code: &[u8], opts: &ShaderOptions) -> bool {
    let target = opts.target;
    let supported = if opts.target.indexed_nvidia() {
        target.wave64 == Wave64::Paired
    } else {
        target.native_lanes() && (target.gfx != HostGfx::Gfx11 || target.gfx11_native_buffers)
    };
    code.len() == 768
        && supported
        && opts.wave64
        && opts.workgroup_size == [64, 1, 1]
        && opts.vgprs == 24
        && opts.float_mode == 0xc0
        && opts.compute_rsrc2 == 0x8c
        && opts.user_sgpr_count == 6
        && opts.user_sgpr_base == 0
        && opts.lds_bytes == 0
        && opts.scratch_bytes == 0
        && !opts.vertex_buffer_extents.0
        && opts.table_cbvs.0.as_slice() == [GRID]
}

pub(super) fn matches(code: &[u8], opts: &ShaderOptions) -> bool {
    matches_abi(code, opts) && Sha256::digest(code)[..] == RAY_BIN_OFFSETS
}
