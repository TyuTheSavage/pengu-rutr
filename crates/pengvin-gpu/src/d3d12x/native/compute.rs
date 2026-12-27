use pengvin_shader::{
    HostGfx, RayNodes, ResourceType, RootType, ShaderOptions, Target, UsedResource, Wave64,
};
use sha2::{Digest, Sha256};

pub(super) struct Kernel {
    bytes: usize,
    digest: [u8; 32],
    vgprs: u16,
    sgprs: u8,
    group: [u32; 3],
    rsrc2: u32,
    lds: u32,
    wave64: bool,
    constants: &'static [UsedResource],
    supports: fn(&ShaderOptions) -> bool,
}

impl Kernel {
    fn abi(&self, opts: &ShaderOptions) -> bool {
        opts.wave64 == self.wave64
            && opts.vgprs == self.vgprs
            && opts.float_mode == 0xc0
            && opts.user_sgpr_count == self.sgprs
            && opts.user_sgpr_base == 0
            && opts.lds_bytes == self.lds
            && opts.scratch_bytes == 0
            && opts.workgroup_size == self.group
            && opts.compute_rsrc2 == self.rsrc2
            && !opts.vertex_buffer_extents.0
            && opts.table_cbvs.0.as_slice() == self.constants
    }

    pub(super) fn recognizes(&self, code: &[u8], opts: &ShaderOptions) -> bool {
        code.len() == self.bytes && self.abi(opts) && Sha256::digest(code)[..] == self.digest
    }

    pub(super) fn matches(&self, code: &[u8], opts: &ShaderOptions) -> bool {
        (self.supports)(opts) && self.recognizes(code, opts)
    }
}

const fn cbv(user_data: u8, slot: u8, byte_offset: u32, lower_bound: u32) -> UsedResource {
    UsedResource {
        kind: ResourceType::Cbv,
        root: RootType::Table,
        table_offset_dwords: byte_offset / 4,
        lower_bound,
        stride: 0,
        dwords: 4,
        user_data,
        slot,
    }
}

fn raw(t: &Target) -> bool {
    t.on_nvk()
        || t.native_lanes()
            && t.declares_f32_flush()
            && (t.gfx != HostGfx::Gfx11 || t.gfx11_native_buffers)
}

fn turns(t: &Target) -> bool {
    t.on_nvk() || t.turns
}

fn irradiance(t: &Target) -> bool {
    raw(t) && (t.on_nvk() || t.f2i_sat && t.log2)
}

pub(super) const GATHER: Kernel = Kernel {
    bytes: 14_848,
    digest: [
        0xc8, 0xa4, 0xba, 0x19, 0x39, 0x9c, 0x20, 0x5d, 0x5c, 0x9d, 0xa6, 0x7e, 0xdc, 0xbf, 0xac,
        0x8f, 0xc3, 0x9f, 0x3b, 0x13, 0xf8, 0xef, 0x4d, 0x7a, 0x27, 0xed, 0x1d, 0x18, 0x10, 0x4c,
        0x97, 0xfc,
    ],
    vgprs: 64,
    sgprs: 6,
    group: [8, 4, 1],
    rsrc2: 0x88c,
    lds: 0,
    wave64: false,
    constants: &[
        cbv(4, 0, 0xf60, 11),
        cbv(5, 1, 0x220, 0),
        cbv(5, 1, 0x240, 3),
    ],
    supports: |o| irradiance(&o.target),
};

pub(super) const TRANSMISSION: Kernel = Kernel {
    bytes: 18_240,
    digest: [
        0xde, 0xf3, 0x48, 0xb3, 0xb5, 0x2b, 0x37, 0x54, 0x23, 0x42, 0x64, 0x3e, 0x63, 0x7d, 0x3b,
        0x29, 0x32, 0x5a, 0x20, 0x53, 0x09, 0x7c, 0xd3, 0x96, 0x5e, 0xa9, 0x2b, 0xf0, 0x14, 0xe9,
        0xb1, 0x95,
    ],
    vgprs: 80,
    ..GATHER
};

pub(super) const GATHER_FAST: Kernel = Kernel {
    supports: |o| {
        o.fast_lighting_gather && !o.target.indexed_nvidia() && irradiance(&o.target)
    },
    ..GATHER
};

pub(super) const TRANSMISSION_FAST: Kernel = Kernel {
    supports: |o| {
        o.fast_lighting_gather && !o.target.indexed_nvidia() && irradiance(&o.target)
    },
    ..TRANSMISSION
};

pub(super) const TEMPORAL: Kernel = Kernel {
    bytes: 7552,
    digest: [
        0x7a, 0x78, 0x4d, 0x90, 0xaa, 0x8c, 0xfd, 0x01, 0x54, 0x5f, 0x1d, 0xc8, 0xa0, 0xaf, 0x08,
        0x32, 0x08, 0xbd, 0x5f, 0x50, 0x70, 0xfc, 0x6b, 0x53, 0x48, 0xbc, 0xfa, 0x29, 0x5c, 0x6c,
        0x37, 0x76,
    ],
    vgprs: 64,
    sgprs: 6,
    group: [8, 4, 1],
    rsrc2: 0x98c,
    lds: 0,
    wave64: false,
    constants: &[
        cbv(4, 0, 0xf00, 16),
        cbv(4, 0, 0xf60, 11),
        cbv(5, 1, 0x360, 0),
        cbv(5, 1, 0x380, 3),
    ],
    supports: |o| raw(&o.target) && (o.target.on_nvk() || o.target.f2i_sat),
};

pub(super) const TEMPORAL_FAST: Kernel = Kernel {
    supports: |o| {
        o.fast_lighting_gather && !o.target.indexed_nvidia() && raw(&o.target) && o.target.f2i_sat
    },
    ..TEMPORAL
};

pub(super) const TILED_SUN_SHADOW: Kernel = Kernel {
    bytes: 16_896,
    digest: [
        0xfa, 0x05, 0xd0, 0x7d, 0x2f, 0x99, 0x61, 0x53, 0xf2, 0xf1, 0x1a, 0x29, 0x20, 0x57, 0x6a,
        0xa8, 0x3f, 0xf6, 0x78, 0xf0, 0x02, 0x51, 0xf8, 0x0a, 0x37, 0xdb, 0x39, 0x99, 0x47, 0x13,
        0xa5, 0x76,
    ],
    vgprs: 64,
    sgprs: 7,
    group: [16, 16, 1],
    rsrc2: 0x88e,
    lds: 0,
    wave64: true,
    constants: &[
        cbv(4, 0, 0x840, 5),
        cbv(4, 0, 0x860, 11),
        cbv(4, 0, 0x880, 15),
        cbv(4, 0, 0x8a0, 13),
        cbv(5, 1, 0xc0, 27),
        cbv(5, 1, 0xe0, 23),
        cbv(5, 1, 0x100, 0),
        cbv(5, 1, 0x120, 22),
    ],
    supports: |o| o.target.on_nvk(),
};

pub(super) const TILED_SUN_SHADOW_CHECKERED: Kernel = Kernel {
    bytes: 40_000,
    digest: [
        0x1e, 0x0f, 0x96, 0x47, 0x05, 0xc9, 0x37, 0x2b, 0xb3, 0x73, 0x3d, 0xfe, 0x5d, 0x8b, 0xd8,
        0xaf, 0x80, 0x38, 0x58, 0xcb, 0xc3, 0x9b, 0xd6, 0xf5, 0x15, 0x46, 0x51, 0xf3, 0xb0, 0xfd,
        0x1d, 0x5e,
    ],
    vgprs: 80,
    group: [8, 16, 1],
    ..TILED_SUN_SHADOW
};

pub(super) const SKINNING: Kernel = Kernel {
    bytes: 21_376,
    digest: [
        0x31, 0xd4, 0xb8, 0x6d, 0x86, 0x89, 0xc7, 0x83, 0x0a, 0xeb, 0x8f, 0x62, 0x3c, 0x8c, 0x1b,
        0x80, 0x08, 0x8c, 0x81, 0xfe, 0xc9, 0x07, 0x5f, 0xcd, 0x72, 0x8f, 0xde, 0x32, 0x9f, 0x33,
        0xc0, 0x63,
    ],
    vgprs: 80,
    sgprs: 11,
    group: [32, 1, 1],
    rsrc2: 0x96,
    lds: 0,
    wave64: false,
    constants: &[cbv(5, 1, 0x100, 9)],
    supports: |o| raw(&o.target) && turns(&o.target) && (o.target.on_nvk() || o.target.f2i_sat),
};

pub(super) const RIGID: Kernel = Kernel {
    bytes: 10_624,
    digest: [
        0x92, 0x86, 0x12, 0x24, 0x14, 0x96, 0xf6, 0x9f, 0x29, 0x19, 0xd9, 0x8d, 0x42, 0xab, 0xd6,
        0xe3, 0xdf, 0xbc, 0x8b, 0x1b, 0xc3, 0xf8, 0xc6, 0x3b, 0x06, 0xb2, 0x1b, 0x97, 0x3b, 0x43,
        0xb1, 0xe9,
    ],
    supports: |o| raw(&o.target) && turns(&o.target),
    ..SKINNING
};

pub(super) const SHADE_VERIFY: Kernel = Kernel {
    bytes: 85_568,
    digest: [
        0x5d, 0x4e, 0xf6, 0x3c, 0x85, 0x8d, 0xe7, 0xaf, 0x17, 0x3a, 0xf1, 0xb1, 0x96, 0x97, 0x44,
        0x91, 0x59, 0x2d, 0x0e, 0xd2, 0x90, 0xcd, 0x60, 0x12, 0xbb, 0x97, 0x39, 0x53, 0x21, 0xa4,
        0xcc, 0xdf,
    ],
    vgprs: 112,
    sgprs: 7,
    group: [32, 1, 1],
    rsrc2: 0x8e,
    lds: 0,
    wave64: false,
    constants: &[
        cbv(4, 0, 0xb80, 10),
        cbv(4, 0, 0xba0, 12),
        cbv(4, 0, 0xbc0, 11),
        cbv(4, 0, 0xc00, 13),
        cbv(5, 1, 0x200, 19),
        cbv(5, 1, 0x220, 0),
        cbv(5, 1, 0x240, 3),
    ],
    supports: |o| irradiance(&o.target) && turns(&o.target),
};

fn probe_rays(o: &ShaderOptions) -> bool {
    irradiance(&o.target)
        && turns(&o.target)
        && o.target.ray_nodes == RayNodes::Structures
        && o.target.ray_traversal_primitive_culling
        && o.rq_null_tlas_counter == Some(0x1f_fec0_0000)
        && o.rq_part_off == Some((0x1f_fec0_0040, 2))
}

pub(super) const PROBE_SHADOW: Kernel = Kernel {
    bytes: 5_248,
    digest: [
        0x50, 0x34, 0x71, 0x80, 0xda, 0xcb, 0x7d, 0x5e, 0x44, 0xd3, 0xe8, 0x48, 0x0a, 0x1b, 0x75, 0x3a,
        0x50, 0x2f, 0xfd, 0xb1, 0xe7, 0x7d, 0xc4, 0xba, 0x37, 0xc6, 0x1c, 0x0e, 0x38, 0xd7, 0x0f, 0x00,
    ],
    vgprs: 64,
    sgprs: 12,
    group: [32, 1, 1],
    rsrc2: 0x20098,
    lds: 2048,
    wave64: false,
    constants: &[cbv(5, 1, 0xe0, 3)],
    supports: probe_rays,
};

pub(super) const SCREEN_PROBES: Kernel = Kernel {
    bytes: 21_056,
    digest: [
        0x23, 0xf8, 0x14, 0xe7, 0x2f, 0xad, 0x88, 0xd4, 0x47, 0xa2, 0xad, 0xdb, 0x29, 0x62, 0x51, 0x97,
        0xf9, 0x2c, 0x12, 0x32, 0x74, 0xb1, 0x9f, 0x86, 0x37, 0x58, 0x4d, 0xf9, 0x61, 0xd1, 0xe2, 0xf9,
    ],
    vgprs: 64,
    sgprs: 8,
    group: [32, 1, 1],
    rsrc2: 0x20090,
    lds: 2048,
    wave64: false,
    constants: &[cbv(5, 1, 0x1c0, 3)],
    supports: probe_rays,
};

pub(super) const SCREEN_PROBES_FAST: Kernel = Kernel {
    supports: |o| o.fast_lighting_ray_binning && probe_rays(o),
    ..SCREEN_PROBES
};

pub(super) const PROBE_GATHER_PRIMARY_FAST: Kernel = Kernel {
    bytes: 39_936,
    digest: [
        0xd1, 0x22, 0xc5, 0xe0, 0xdf, 0x6c, 0xc0, 0xcb, 0xf6, 0x1d, 0xad, 0x02, 0x23, 0x74, 0x2a, 0xa7,
        0xb6, 0xb5, 0xd2, 0x8d, 0x2e, 0xf6, 0xf7, 0x6f, 0x0f, 0x06, 0x08, 0x34, 0x19, 0xfb, 0xac, 0x4e,
    ],
    vgprs: 64,
    sgprs: 12,
    group: [8, 4, 1],
    rsrc2: 0x20898,
    lds: 2048,
    wave64: false,
    constants: &[cbv(5, 1, 0x200, 0), cbv(5, 1, 0x220, 3)],
    supports: |o| o.fast_lighting_ray_binning && probe_rays(o),
};

pub(super) const PROBE_GATHER_PRIMARY: Kernel = Kernel {
    supports: probe_rays,
    ..PROBE_GATHER_PRIMARY_FAST
};

pub(super) const PROBE_GATHER_CACHE: Kernel = Kernel {
    supports: probe_rays,
    ..PROBE_GATHER_CACHE_FAST
};

pub(super) const PROBE_GATHER_CACHE_FAST: Kernel = Kernel {
    bytes: 37_824,
    digest: [
        0x30, 0xa0, 0x79, 0x80, 0x62, 0xd5, 0x2d, 0x3b, 0xd5, 0x82, 0xb5, 0x53, 0x4c, 0x87, 0xe2, 0xfc,
        0x80, 0x96, 0x98, 0x3f, 0x38, 0x8c, 0x9f, 0x53, 0x0d, 0xf9, 0x60, 0xc1, 0xdb, 0x88, 0xe7, 0xda,
    ],
    vgprs: 80,
    sgprs: 12,
    group: [32, 1, 1],
    rsrc2: 0x20098,
    lds: 2048,
    wave64: false,
    constants: &[cbv(5, 1, 0x200, 0), cbv(5, 1, 0x220, 3)],
    supports: |o| o.fast_lighting_ray_binning && probe_rays(o),
};

pub(super) const SHADE: Kernel = Kernel {
    bytes: 86_720,
    digest: [
        0x98, 0x8b, 0xb5, 0xcd, 0x25, 0xe0, 0x8f, 0xd7, 0x95, 0xb8, 0xe9, 0x25, 0x78, 0x53, 0xb1,
        0xc8, 0x26, 0xd1, 0x57, 0xef, 0x8f, 0x8b, 0xa0, 0x19, 0x39, 0x19, 0x7a, 0x7b, 0x1d, 0x91,
        0x06, 0x32,
    ],
    vgprs: 128,
    sgprs: 8,
    group: [64, 1, 1],
    rsrc2: 0x8090,
    lds: 512,
    wave64: true,
    constants: &[
        cbv(4, 0, 0xb80, 10),
        cbv(4, 0, 0xba0, 12),
        cbv(4, 0, 0xbc0, 11),
        cbv(4, 0, 0xc00, 13),
        cbv(5, 1, 0x1c0, 19),
        cbv(5, 1, 0x1e0, 0),
        cbv(5, 1, 0x200, 3),
    ],
    supports: |o| irradiance(&o.target) && turns(&o.target) && (o.target.on_nvk() || o.target.wave64 == Wave64::Native),
};

pub(super) const RAY_BINNING: Kernel = Kernel {
    bytes: 53_184,
    digest: [
        0xb0, 0x32, 0x41, 0xd4, 0xe9, 0x67, 0xb8, 0x90, 0xad, 0x75, 0x9c, 0xde, 0x21, 0x3e, 0x04,
        0x3a, 0x79, 0x56, 0x3f, 0xe6, 0x6b, 0x4b, 0xe2, 0xb4, 0xc5, 0x1a, 0x8b, 0x4b, 0x80, 0x95,
        0x12, 0x0f,
    ],
    vgprs: 80,
    sgprs: 12,
    group: [32, 1, 1],
    rsrc2: 0x20098,
    lds: 2048,
    wave64: false,
    constants: &[
        cbv(4, 0, 0x1020, 17),
        cbv(4, 0, 0x1080, 12),
        cbv(5, 1, 0x2a0, 0),
    ],
    supports: |o| {
        const COUNTER: u64 = (1 << 37) - (20 << 20);
        irradiance(&o.target)
            && turns(&o.target)
            && o.target.ray_nodes == RayNodes::Structures
            && o.target.ray_traversal_primitive_culling
            && o.rq_null_tlas_counter == Some(COUNTER)
            && o.rq_part_off == Some((COUNTER + 64, 1))
    },
};

pub(super) const RAY_BINNING_FAST: Kernel = Kernel {
    supports: |o| {
        const COUNTER: u64 = (1 << 37) - (20 << 20);
        o.fast_lighting_ray_binning
            && irradiance(&o.target)
            && turns(&o.target)
            && o.target.ray_nodes == RayNodes::Structures
            && o.target.ray_traversal_primitive_culling
            && o.rq_null_tlas_counter == Some(COUNTER)
            && o.rq_part_off == Some((COUNTER + 64, 1))
    },
    ..RAY_BINNING
};

pub(super) const CLOUDS: Kernel = Kernel {
    bytes: 2688,
    digest: [
        0x8b, 0x99, 0xf4, 0xe7, 0x30, 0x5f, 0x15, 0x70, 0x4a, 0x1f, 0xeb, 0x32, 0xd7, 0xf4, 0x5f,
        0xc2, 0x44, 0x1d, 0x3e, 0x6b, 0xfe, 0x8e, 0x19, 0x57, 0xc3, 0xd8, 0x3c, 0xd5, 0x27, 0x38,
        0xfe, 0x0f,
    ],
    vgprs: 24,
    sgprs: 6,
    group: [4, 4, 4],
    rsrc2: 0x138c,
    lds: 0,
    wave64: true,
    constants: &[cbv(4, 0, 0xca0, 11)],
    supports: |o| raw(&o.target),
};

pub(super) const PRIMARY_SHADE: Kernel = Kernel {
    bytes: 110_848,
    digest: [
        0x61, 0x64, 0xe1, 0x64, 0x56, 0xea, 0xbb, 0x8e, 0xa8, 0x30, 0x04, 0x5c, 0x45, 0xd0, 0x91,
        0x8c, 0x1b, 0xe3, 0x0e, 0x4e, 0xb7, 0x2c, 0xab, 0x0e, 0xac, 0x8e, 0x54, 0xda, 0x69, 0xb0,
        0xad, 0x78,
    ],
    vgprs: 112,
    sgprs: 7,
    group: [8, 4, 1],
    rsrc2: 0x88e,
    lds: 0,
    wave64: false,
    constants: &[
        cbv(4, 0, 0xb80, 10),
        cbv(4, 0, 0xba0, 12),
        cbv(4, 0, 0xbc0, 11),
        cbv(4, 0, 0xc00, 13),
        cbv(5, 1, 0x1e0, 19),
        cbv(5, 1, 0x200, 0),
        cbv(5, 1, 0x220, 3),
    ],
    supports: |o| irradiance(&o.target) && turns(&o.target),
};
