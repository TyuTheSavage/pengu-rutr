use crate::canvas::Color;
use crate::environment::EntryRefusal;
use crate::theme::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FacetName {
    Clock,
    Weather,
    Entities,
    Input,
    Pose,
    Camera,
}

impl FacetName {
    pub const ALL: [FacetName; 6] = [FacetName::Clock, FacetName::Weather, FacetName::Entities, FacetName::Input, FacetName::Pose, FacetName::Camera];
    pub fn label(self) -> &'static str {
        match self {
            FacetName::Clock => "Clock",
            FacetName::Weather => "Weather",
            FacetName::Entities => "Entities",
            FacetName::Input => "Input",
            FacetName::Pose => "Player position",
            FacetName::Camera => "Camera",
        }
    }
}

/// Whether this build can change the facet, with the plain reason when it cannot or has not been proven.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FacetAvail {
    Unsupported(&'static str),
    Unverified(&'static str),
}

impl FacetAvail {
    pub fn label(&self) -> &'static str {
        match self {
            FacetAvail::Unsupported(_) => "Unsupported",
            FacetAvail::Unverified(_) => "Unverified",
        }
    }
    pub fn reason(&self) -> &'static str {
        match self {
            FacetAvail::Unsupported(r) | FacetAvail::Unverified(r) => r,
        }
    }
    pub fn colour(&self) -> Color {
        match self {
            FacetAvail::Unsupported(_) => DANGER,
            FacetAvail::Unverified(_) => WARNING,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FacetStatusView {
    pub facet: FacetName,
    pub availability: FacetAvail,
}

#[derive(Clone, Debug, PartialEq)]
pub struct WorldStatusView {
    pub facets: [FacetStatusView; 6],
    pub entry: Result<(), EntryRefusal>,
}
