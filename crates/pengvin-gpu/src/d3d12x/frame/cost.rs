use pengvin_core::gpu::nvidia::{Plan, Rates};

use super::pass::{Kind, Pass};

pub(super) const BUBBLE: u64 = 12_000;

const UNKNOWN: u64 = 24;
const SHORTEST: u64 = 500;
const OVERSTATED: u64 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Load {
    Issue,
    Memory,
    Textures,
    Raster,
    Rays,
    Matrices,
    Serial,
    Unknown,
}

impl Load {
    fn of(rates: &Rates) -> Self {
        let held = [
            (rates.issue_ns, Self::Issue),
            (rates.vram_ns, Self::Memory),
            (rates.texture_ns, Self::Textures),
            (rates.raster_ns.unwrap_or(0), Self::Raster),
            (rates.traversal_ns, Self::Rays),
            (rates.matrix_ns, Self::Matrices),
            (rates.serial_ns, Self::Serial),
        ];
        held.into_iter().max_by_key(|&(ns, _)| ns).filter(|&(ns, _)| ns != 0).map_or(Self::Unknown, |(_, load)| load)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Cost {
    pub ns: u64,
    pub load: Load,
}

impl Cost {
    pub(super) const NONE: Self = Self { ns: SHORTEST, load: Load::Unknown };

    pub(super) fn of(card: &Plan, pass: &Pass) -> Self {
        let least = match pass.kind {
            Kind::Draws => 4_000,
            Kind::Build => 40_000,
            Kind::Compute | Kind::Copy | Kind::Clear => 1_500,
            Kind::Wall => return Self::NONE,
        };
        let rates = card.rates(&pass.work);
        let load = Load::of(&rates);
        let guess = match load {
            Load::Unknown => card.budget_ns(pass.family) / UNKNOWN,
            _ => rates.longest(),
        };
        Self { ns: (guess.max(least) / OVERSTATED).max(SHORTEST), load }
    }

    pub(super) fn with(self, other: Self) -> Self {
        Self { ns: self.ns + other.ns, load: if other.ns > self.ns { other.load } else { self.load } }
    }
}

pub(super) fn moved_ns(card: &Plan, bytes: u64) -> u64 {
    (u128::from(bytes) * 1_000_000_000 / u128::from(card.bandwidth_bps.max(1))) as u64
}
