use crate::vk::dlssg::{Prepare, projection};

type V = [f32; 3];
type Map = [[f32; 4]; 3];

fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}

fn add(a: V, scale: f32, b: V) -> V {
    std::array::from_fn(|i| a[i] + scale * b[i])
}

#[derive(Clone, Copy)]
pub(super) struct Camera {
    pose: [V; 4],
    scale: [f32; 2],
    z: [f32; 4],
    arm: f32,
    render: [u32; 2],
}

#[repr(C)]
#[derive(Default)]
pub(super) struct Transform {
    current: Map,
    previous: Map,
    z: [f32; 4],
    inverse_arm: f32,
    render: [u32; 2],
}

impl Camera {
    pub fn from_frame(values: Prepare, player: V, aspect: f32) -> Option<Self> {
        let Prepare { camera, jitter, render, .. } = values;
        let pose = camera?;
        let m = projection(&values, aspect)?;
        if !(0.2..=10.0).contains(&m[0][0]) || !(0.2..=10.0).contains(&m[1][1]) || m[3][2] == 0.0 {
            return None;
        }
        let z = [
            m[3][2].recip(),
            -m[2][2] / m[3][2],
            jitter[0] / render[0] as f32,
            jitter[1] / render[1] as f32,
        ];
        if !z.iter().all(|v| v.is_finite()) {
            return None;
        }
        let to_player = sub(player, pose[0]);
        let distance = dot(to_player, pose[3]);
        let arm = if (0.8..=14.0).contains(&distance)
            && dot(to_player, to_player) < distance * distance + 9.0
        {
            distance
        } else {
            0.0
        };
        Some(Self { pose, scale: [m[0][0], m[1][1]], z, arm, render })
    }

    pub fn continuous(&self, previous: &Self) -> bool {
        let shift = sub(self.pose[0], previous.pose[0]);
        dot(shift, shift) < 4.0
            && dot(self.pose[3], previous.pose[3]) > 0.98
            && dot(self.pose[1], previous.pose[1]) > 0.98
            && (self.scale[1] / previous.scale[1] - 1.0).abs() < 0.05
    }

    fn project(&self, rays: [V; 3], shift: V) -> Map {
        let [_, up, right, forward] = self.pose;
        let [sx, sy] = self.scale;
        [add(forward, sx, right).map(|x| x * 0.5), add(forward, -sy, up).map(|x| x * 0.5), forward]
            .map(|axis| {
                [dot(axis, rays[0]), dot(axis, rays[1]), dot(axis, rays[2]), dot(axis, shift)]
            })
    }

    pub fn bounded(&self, delta: [f32; 2]) -> [f32; 2] {
        let [sx, sy] = self.scale;
        let radius = (delta[0] * sx).hypot(delta[1] * sy);
        delta.map(|v| v * (0.13 / radius).min(1.0))
    }

    pub fn project_turn(&self, delta: [f32; 2], previous: Option<Self>) -> Transform {
        if delta == [0.0; 2] {
            return Transform::default();
        }
        let [_, up, right, forward] = self.pose;
        let [sx, sy] = self.scale;
        let [yaw, pitch] = self.bounded(delta);
        let (sh, ch) = yaw.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        let heading = |[x, y, z]: V| [ch * x - sh * y, sh * x + ch * y, z];
        let new_forward = heading(add(forward.map(|v| v * cp), sp, up));
        let new_up = heading(add(up.map(|v| v * cp), -sp, forward));
        let dx = heading(right).map(|x| x * 2.0 / sx);
        let dy = new_up.map(|x| x * -2.0 / sy);
        let rays = [dx, dy, add(add(new_forward, -0.5, dx), -0.5, dy)];
        let shift = sub(forward, new_forward).map(|d| d * self.arm);
        Transform {
            current: self.project(rays, shift),
            previous: previous.map_or([[0.0; 4]; 3], |p| p.project(rays, [0.0; 3])),
            inverse_arm: if self.arm > 0.0 { self.arm.recip() } else { 0.0 },
            z: self.z,
            render: self.render,
        }
    }
}
