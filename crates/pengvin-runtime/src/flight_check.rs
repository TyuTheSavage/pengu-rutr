mod clearance;
mod motion;

use std::path::Path;

use serde::Serialize;

pub(crate) use crate::route::flight::{Area, Pose, parse_route, pose};

pub const DENSE_CITY_AREA: &str = "dense-city-v1";
pub const DENSE_CITY_POLYGONS_M: [[[f64; 2]; 4]; 2] = [
    [
        [-1300.0, -900.0],
        [520.0, -900.0],
        [520.0, 1200.0],
        [-1300.0, 1200.0],
    ],
    [
        [950.0, 200.0],
        [2250.0, 200.0],
        [2250.0, 2350.0],
        [950.0, 2350.0],
    ],
];

pub const DISTANCE_M: std::ops::RangeInclusive<f64> = 6000.0..=8000.0;
pub const MEAN_SPEED_MPS: f64 = 32.0;
pub const MIN_SPEED_MPS: f64 = 18.0;
pub const SPEED_GRACE_S: f64 = 8.0;
pub const MAX_LATERAL_ACCEL_MPS2: f64 = 10.0;
pub const MAX_LATERAL_JERK_MPS3: f64 = 50.0;
pub const MAX_YAW_ACCEL_DEG_S2: f64 = 20.0;
pub const MIN_CLEARANCE_M: f64 = 3.0;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("route checker implementation is pending")]
    NotImplemented,
    #[error("reading route {path}: {source}")]
    ReadRoute {
        path: std::path::PathBuf,
        source: std::io::Error,
    },
    #[error("invalid camera route: {0}")]
    InvalidRoute(String),
    #[error("invalid clearance evidence: {0}")]
    InvalidGeometry(String),
}

#[derive(Debug, Serialize)]
pub struct MotionReport {
    pub distance_m: f64,
    pub dense_city_distance_m: f64,
    pub mean_speed_mps: f64,
    pub min_cruise_speed_mps: f64,
    pub max_lateral_accel_mps2: f64,
    pub max_lateral_jerk_mps3: f64,
    pub max_yaw_accel_deg_s2: f64,
}

#[derive(Debug, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ClearanceReport {
    Shown { min_clearance_m: f64 },
    NotShown { reason: ClearanceReason },
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ClearanceReason {
    MissingGeometry,
    IncompleteCoverage,
}

#[derive(Debug, Serialize)]
pub struct RouteReport {
    pub motion: MotionReport,
    pub clearance: ClearanceReport,
}

impl RouteReport {
    pub fn motion_passes(&self) -> bool {
        let motion = &self.motion;
        DISTANCE_M.contains(&motion.distance_m)
            && motion.dense_city_distance_m * 3.0 > motion.distance_m * 2.0
            && motion.mean_speed_mps >= MEAN_SPEED_MPS
            && motion.min_cruise_speed_mps >= MIN_SPEED_MPS
            && motion.max_lateral_accel_mps2 <= MAX_LATERAL_ACCEL_MPS2
            && motion.max_lateral_jerk_mps3 <= MAX_LATERAL_JERK_MPS3
            && motion.max_yaw_accel_deg_s2 <= MAX_YAW_ACCEL_DEG_S2
    }

    pub fn passes(&self) -> bool {
        self.motion_passes()
            && matches!(self.clearance, ClearanceReport::Shown { min_clearance_m } if min_clearance_m >= MIN_CLEARANCE_M)
    }
}

pub fn check_route(route: &Path, geometry: Option<&Path>) -> Result<RouteReport, Error> {
    let source = std::fs::read_to_string(route).map_err(|source| Error::ReadRoute {
        path: route.to_owned(),
        source,
    })?;
    check_source(&source, geometry)
}

pub use crate::route::rush_hour::{GameplayReport, check as check_builtin_route};

fn check_source(source: &str, geometry: Option<&Path>) -> Result<RouteReport, Error> {
    let areas = parse_route(source).map_err(Error::InvalidRoute)?;
    let motion = motion::check(&areas)?;
    let route_digest =
        geometry.map(|_| crate::route::flight::benchmark_route_hash(source.as_bytes()));
    let clearance = clearance::check(&areas, geometry.zip(route_digest.as_deref()))?;
    Ok(RouteReport { motion, clearance })
}
