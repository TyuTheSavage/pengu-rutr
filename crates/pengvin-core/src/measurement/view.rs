use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scene {
    RushHour,
    Downtown,
    Spin,
    Aim,
    Flight,
    Capture,
    Visit,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct View {
    pub at_us: u64,
    pub scene: Scene,
    pub player: [f32; 3],
    pub camera: [f32; 3],
    pub forward: [f32; 3],
    pub target: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearby_vehicles: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub police_engaged: Option<bool>,
}

pub fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1]).hypot(a[2] - b[2])
}

impl View {
    pub fn valid(&self) -> bool {
        self.player
            .into_iter()
            .chain(self.camera)
            .chain(self.target.into_iter().flatten())
            .all(|v| v.abs() <= 100_000.)
            && (0.99..=1.01).contains(&distance(self.forward, [0.; 3]))
            && match self.scene {
                Scene::Flight => self.target.is_some_and(|p| distance(p, self.camera) <= 35.),
                Scene::RushHour => self.target.is_some_and(|p| {
                    self.nearby_vehicles.is_some_and(|count| count <= 144)
                        && distance(p, self.player) <= 10.
                        && distance(self.player, self.camera) <= 20.
                }),
                Scene::Downtown => self.target.is_some_and(|p| {
                    distance(p, self.player) <= 20. && distance(p, self.camera) <= 45.
                }),
                _ => self.target.is_none() && distance(self.player, self.camera) <= 20.,
            }
    }
}
