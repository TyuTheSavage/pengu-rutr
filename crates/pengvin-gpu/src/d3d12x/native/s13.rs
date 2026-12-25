use pengvin_shader::{Addresses, ShaderOptions, Target};
use sha2::{Digest, Sha256};

// SHA-256 of S13 (db7a388b, deformable rigid skinning + velocity, compute:134).
const DEFORMABLE_RIGID_SKINNING: [u8; 32] = [
    0x18, 0x9f, 0xce, 0xf5, 0x45, 0x97, 0x50, 0x6f, 0x7e, 0x19, 0xcb, 0x3a, 0xe7, 0x6a, 0x4e, 0x6a,
    0x60, 0x52, 0x8e, 0xf1, 0x5d, 0x5e, 0x48, 0xe6, 0x80, 0x04, 0x02, 0x59, 0x77, 0x24, 0x5f, 0xf9,
];

fn supported(t: &Target) -> bool {
    match t.addresses {
        Addresses::Identity => t.native_lanes() && t.turns && t.declares_f32_flush(),
        Addresses::Rebased | Addresses::Direct => t.indexed_nvidia(),
    }
}

pub(super) fn matches(code: &[u8], opts: &ShaderOptions) -> bool {
    code.len() == 13_056
        && supported(&opts.target)
        && !opts.wave64
        && opts.vgprs == 128
        && opts.float_mode == 0xc0
        && opts.user_sgpr_count == 11
        && opts.user_sgpr_base == 0
        && opts.lds_bytes == 0
        && opts.scratch_bytes == 0
        && opts.workgroup_size == [32, 1, 1]
        && opts.compute_rsrc2 == 0x96
        && opts.table_cbvs.0.is_empty()
        && !opts.vertex_buffer_extents.0
        && Sha256::digest(code)[..] == DEFORMABLE_RIGID_SKINNING
}
