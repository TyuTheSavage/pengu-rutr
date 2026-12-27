use super::{Plan, Work, scaled};
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Pass {
    Geometry,
    Materials,
    Lighting,
    Shadows,
    Animation,
    Rays,
    Resolve,
    Effects,
    Post,
    Transfers,
    Other,
}

pub fn pass(name: &str) -> Pass {
    match name {
        "g-buffer and depth" | "visibility" => Pass::Geometry,
        "materials" | "screen draws" | "transparency" | "weathering" => Pass::Materials,
        "tiled lighting" | "final gather and probes" | "gather classified" | "irradiance cache" => Pass::Lighting,
        "drawn shadows" | "shadow masks" => Pass::Shadows,
        "animation and hair" | "neural network" => Pass::Animation,
        "rays" | "acceleration structures" => Pass::Rays,
        "raytracing resolve" => Pass::Resolve,
        "local lights in fog" | "volumes, sky, fog" | "water, wind, particles" => Pass::Effects,
        "post and temporal" | "upscale" => Pass::Post,
        "barriers" | "copies" | "copies and twins" | "copies and barriers"
        | "our uploads" | "textures retiled" | "copies to the title's RAM" => Pass::Transfers,
        _ => Pass::Other,
    }
}

impl Pass {
    pub const ALL: [Pass; 11] = [
        Self::Geometry, Self::Materials, Self::Lighting, Self::Shadows, Self::Animation, Self::Rays,
        Self::Resolve, Self::Effects, Self::Post, Self::Transfers, Self::Other,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Geometry => "geometry and depth",
            Self::Materials => "materials and pixels",
            Self::Lighting => "lighting",
            Self::Shadows => "shadows",
            Self::Animation => "animation and hair",
            Self::Rays => "rays and structures",
            Self::Resolve => "ray reconstruction",
            Self::Effects => "volumes and effects",
            Self::Post => "post and upscale",
            Self::Transfers => "copies and waits",
            Self::Other => "other and margin",
        }
    }

    fn reference(self) -> (u64, Work) {
        let (us, alu, memory, samples, triangles, ray_tests, serial) = match self {
            Self::Geometry => (2200, 128, 4, 1, 1, 0, 0),
            Self::Materials => (1800, 96, 4, 4, 0, 0, 0),
            Self::Lighting => (1000, 128, 3, 3, 0, 0, 0),
            Self::Shadows => (700, 96, 4, 2, 1, 0, 0),
            Self::Animation => (400, 128, 5, 0, 0, 0, 0),
            Self::Rays => (1200, 64, 4, 1, 0, 4, 0),
            Self::Resolve => (500, 128, 4, 3, 0, 0, 0),
            Self::Effects => (700, 96, 5, 4, 0, 0, 0),
            Self::Post => (1000, 64, 6, 3, 0, 0, 0),
            Self::Transfers => (400, 0, 6, 0, 0, 0, 1),
            Self::Other => (1600, 64, 3, 1, 0, 0, 1),
        };
        let per_sm = 70_000;
        let work = Work {
            instructions: alu * per_sm,
            bytes: memory * per_sm,
            textures: samples * per_sm,
            triangles: triangles * 6000,
            ray_tests: ray_tests * per_sm,
            serial_cycles: serial * 1000,
            ..Work::default()
        };
        (us * 1000, work)
    }
}

impl Plan {
    const REFERENCE: Self = Self {
        pci_id: 0x2c05,
        sm: 120,
        sms: 70,
        warps_per_sm: 48,
        shared_bytes: 99 << 10,
        core_mhz: 2452,
        clock_sampled: false,
        bus_bits: 256,
        l2_bytes: 48 << 20,
        vram_bytes: 16 << 30,
        bandwidth_bps: 896_000_000_000,
        gpcs: Some(6),
    };

    pub fn budget_ns(&self, pass: Pass) -> u64 {
        let (ns, work) = pass.reference();
        if self.pci_id == Self::REFERENCE.pci_id {
            return ns;
        }
        let reference = if self.gpcs.is_some() { Self::REFERENCE } else { Self { gpcs: None, ..Self::REFERENCE } };
        scaled(ns, self.floor_ns(&work), reference.floor_ns(&work))
    }
}
