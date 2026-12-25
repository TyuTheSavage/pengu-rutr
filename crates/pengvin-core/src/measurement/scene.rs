use serde::{Deserialize, Serialize};

pub const PIXELS: usize = 17_000_000;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Shot {
    pub name: Option<String>,
    pub position: Option<[f32; 3]>,
    pub heading: Option<f32>,
    pub clock: Option<[u8; 2]>,
    pub weather: Option<String>,
    pub freeze: Option<bool>,
    pub empty: Option<bool>,
    pub hide_player: Option<bool>,
    pub wait_ms: u32,
    pub crop: Option<[u32; 4]>,
}

impl Shot {
    pub fn downtown(crop: Option<[u32; 4]>) -> Self {
        Self {
            name: Some("Downtown".into()),
            position: Some([-652.87, -182.82, 2.39]),
            clock: Some([12, 0]),
            weather: Some("am_sunny".into()),
            wait_ms: 5000,
            crop,
            ..Self::default()
        }
    }

    pub fn valid(&self) -> bool {
        self.name.as_ref().is_none_or(|s| {
            !s.trim().is_empty() && s.len() <= 48 && !s.chars().any(char::is_control)
        }) && self
            .position
            .is_none_or(|p| p.iter().all(|v| v.abs() <= 100_000.))
            && self
                .heading
                .is_none_or(|v| self.position.is_some() && v.abs() <= 360.)
            && self.clock.is_none_or(|[h, m]| h < 24 && m < 60)
            && self.weather.as_ref().is_none_or(|s| {
                (1..=48).contains(&s.len())
                    && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            })
            && self.wait_ms <= 300_000
            && self.region([16384, 16384]).is_some()
    }

    pub fn region(&self, [width, height]: [u32; 2]) -> Option<[u32; 4]> {
        let [x, y, w, h] = self.crop.unwrap_or([0, 0, width, height]);
        (width <= 16384
            && height <= 16384
            && w > 0
            && h > 0
            && x.checked_add(w)? <= width
            && y.checked_add(h)? <= height)
            .then_some([x, y, w, h])
    }
}
