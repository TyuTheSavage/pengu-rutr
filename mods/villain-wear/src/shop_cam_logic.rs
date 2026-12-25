//! Pure parts of the shop camera logger (shop_cam_log.rs, findings/DF-shop-cameras.md s7): config, bone names, the
//! title's final camera block to a world-space camera, the marker key edge and the log text. No title access here.

/// `shop_cam_log = on|off` (default off) and `shop_cam_mark_key = F1` (a function key F1..F12, or `pause`, `scroll`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub on: bool,
    /// The marker key's virtual-key code; 0 when the configured key is refused (taken by the host, Kerosene or us).
    pub key: u16,
}

/// Keys another part of the stack uses: larp (F6 mouse, F7 first person, F9 performance panel, F10 settings, GIMZZY
/// F2), Vodka (F5 to F10), Kerosene's defaults (F4, F5, F8, F11, F12 under larp; F2, F3, F4 under Vodka) and ours (F3
/// opens the studio, F5 the menu). Findings/DF-shop-cameras.md s7.
pub const TAKEN: [u16; 11] = [0x71, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x7B];
/// F1 (0x70) is free everywhere; so are Pause (0x13) and Scroll Lock (0x91).
pub const DEFAULT_KEY: u16 = 0x70;

/// The virtual-key code of a key name, `None` when it is not one we accept.
pub fn key_code(name: &str) -> Option<u16> {
    let n = name.trim().to_ascii_lowercase();
    match n.as_str() {
        "pause" => Some(0x13),
        "scroll" | "scrolllock" => Some(0x91),
        _ => {
            let k: u16 = n.strip_prefix('f')?.parse().ok()?;
            (1..=12).contains(&k).then(|| 0x70 + k - 1)
        }
    }
}

pub fn parse_config(text: &str) -> (Config, Vec<String>) {
    let mut cfg = Config { on: false, key: DEFAULT_KEY };
    let mut warns = Vec::new();
    for line in text.lines() {
        let line = line.split(['#', ';']).next().unwrap_or("");
        let Some((k, v)) = line.split_once('=') else { continue };
        match k.trim().to_ascii_lowercase().as_str() {
            "shop_cam_log" => cfg.on = matches!(v.trim().to_ascii_lowercase().as_str(), "on" | "1" | "yes" | "true"),
            "shop_cam_mark_key" => match key_code(v) {
                Some(c) if TAKEN.contains(&c) => {
                    warns.push(format!("shop_cam_mark_key = {} is used by larp, Vodka, Kerosene or the studio; no marker key", v.trim()));
                    cfg.key = 0;
                }
                Some(c) => cfg.key = c,
                None => {
                    warns.push(format!("shop_cam_mark_key = {} not understood (F1, pause or scroll); no marker key", v.trim()));
                    cfg.key = 0;
                }
            },
            _ => {}
        }
    }
    (cfg, warns)
}

/// joaat32 (Jenkins one-at-a-time, lowercased), the title's bone id (findings/CE).
pub fn joaat(s: &str) -> u32 {
    let mut h: u32 = 0;
    for c in s.to_ascii_lowercase().bytes() {
        h = h.wrapping_add(u32::from(c));
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

/// Bones logged on every line, in order.
pub const BONES: [&str; 11] = [
    "skel_head", "skel_neck1", "skel_spine3", "skel_l_hand", "skel_r_hand", "skel_l_forearm", "skel_r_forearm", "skel_l_thigh", "skel_r_thigh", "skel_l_calf", "skel_r_calf",
];

/// The title's final camera block (0x80 bytes of f32 at FINAL_RVA) as a world camera. Layout (section_cam write_frame):
/// 0..2 right, 4..6 forward, 8..10 up, 12..14 position relative to a sector origin packed in word 15 (two i16 in
/// 32 m units, x low, y high), 20 fov degrees, 21 near, 22 far.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cam {
    pub pos: [f32; 3],
    pub fwd: [f32; 3],
    pub up: [f32; 3],
    pub fov: f32,
    pub near: f32,
    pub far: f32,
}

pub fn world_cam(m: &[f32]) -> Option<Cam> {
    if m.len() < 23 {
        return None;
    }
    let w = m[15].to_bits();
    let (ox, oy) = (32.0 * (w & 0xffff) as u16 as i16 as f32, 32.0 * (w >> 16) as u16 as i16 as f32);
    let c = Cam { pos: [m[12] + ox, m[13] + oy, m[14]], fwd: [m[4], m[5], m[6]], up: [m[8], m[9], m[10]], fov: m[20], near: m[21], far: m[22] };
    let all = c.pos.iter().chain(&c.fwd).chain(&c.up).chain([&c.fov, &c.near, &c.far]).all(|v| v.is_finite());
    (all && c.pos[0].abs() < 40000.0 && c.pos[1].abs() < 40000.0).then_some(c)
}

pub fn v3_text(v: [f32; 3]) -> String {
    format!("{:.3},{:.3},{:.3}", v[0], v[1], v[2])
}

pub fn opt_v3_text(v: Option<[f32; 3]>) -> String {
    v.map_or("-".into(), v3_text)
}

/// Distance between two points.
pub fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f32>().sqrt()
}

/// A camera point in the ped's frame: x to the ped's right, y forward, z up (heading in radians, 0 = facing +y,
/// game convention: forward is (-sin h, cos h)). Lets one number set be reused on any ped.
pub fn to_ped_frame(p: [f32; 3], ped: [f32; 3], heading: f32) -> [f32; 3] {
    let (d, s, c) = ([p[0] - ped[0], p[1] - ped[1], p[2] - ped[2]], heading.sin(), heading.cos());
    let fwd = [-s, c];
    let right = [c, s];
    [d[0] * right[0] + d[1] * right[1], d[0] * fwd[0] + d[1] * fwd[1], d[2]]
}

/// Rising edge of the marker key.
pub struct Edge(bool);

impl Edge {
    pub const fn new() -> Self {
        Edge(false)
    }

    pub fn pressed(&mut self, down: bool) -> bool {
        let r = down && !self.0;
        self.0 = down;
        r
    }
}
