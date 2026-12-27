use pengvin_core::gpu::nvidia::{Pass as Family, Work};
use smallvec::SmallVec;

use super::fuse::{self, Launch};
use super::memory::Uses;
use super::super::list::joined::Crowded;
use crate::vk::ffi::pass::{Stale, Units};
use crate::vk::tape::Cut;

pub(in crate::d3d12x) const CARD: Units = Units(Units::ALL.0 & !Units::HOST.0);
pub(in crate::d3d12x) const SHADING: Units = Units(Units::GEOMETRY.0 | Units::PIXEL.0 | Units::COMPUTE.0);
pub(in crate::d3d12x) const EVERYTHING: (u64, u64) = (0, u64::MAX);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::d3d12x) enum Kind {
    Draws,
    Compute,
    Copy,
    Clear,
    Build,
    Wall,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::d3d12x) struct Place {
    pub list: u32,
    pub call: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::d3d12x) struct Ask {
    pub from: Units,
    pub to: Units,
    pub stale: Stale,
    pub memory: Option<(u64, u64)>,
}

pub(in crate::d3d12x) enum Body {
    Cut(Cut),
    Launch(Box<Launch>),
    Crowded(Box<Crowded>),
    Ordered(Box<super::order::Step>),
    Hits(Box<super::hits::Step>),
    Nothing,
}

impl fuse::Body for Body {
    fn launch(&self) -> Option<&Launch> {
        match self {
            Self::Launch(launch) => Some(launch),
            Self::Cut(_) | Self::Crowded(_) | Self::Ordered(_) | Self::Hits(_) | Self::Nothing => None,
        }
    }

    fn of(launch: Launch) -> Self {
        Self::Launch(Box::new(launch))
    }
}

pub(in crate::d3d12x) enum Step<B = Body> {
    Pass(Pass<B>),
    Barrier(SmallVec<[Ask; 4]>),
}

pub(in crate::d3d12x) struct Pass<B = Body> {
    pub kind: Kind,
    pub family: Family,
    pub units: Units,
    pub uses: Uses,
    pub work: Work,
    pub program: Option<u64>,
    pub place: Place,
    pub body: B,
}

impl Pass {
    pub(in crate::d3d12x) fn blank() -> Self {
        Self {
            kind: Kind::Wall,
            family: Family::Other,
            units: Units::ALL,
            uses: Uses::default(),
            work: Work::default(),
            program: None,
            place: Place::default(),
            body: Body::Nothing,
        }
    }
}
