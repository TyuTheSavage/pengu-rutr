use std::time::{Duration, Instant};

const STEP: Duration = Duration::from_millis(25);
/// A figure this far (metres) from where the previous step put it was moved by the title.
const DIED_OFF: f32 = 100.0;
const WORLD_HELD: Duration = Duration::from_secs(15);
const OFF: f32 = 20.0;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Plan {
    v: [f32; 2],
    up: f32,
    start: Duration,
    length: Duration,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fly {
    plan: FlyPlan,
    #[serde(default)]
    from: FlyFrom,
}

#[derive(Debug, Clone, PartialEq)]
struct FlyPlan {
    text: String,
    plan: Plan,
}

impl serde::Serialize for FlyPlan {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.text)
    }
}

impl<'de> serde::Deserialize<'de> for FlyPlan {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = <String as serde::Deserialize>::deserialize(deserializer)?;
        let plan = plan(&text).ok_or_else(|| {
            serde::de::Error::custom(format!("`{text}` is not vx,vy[,up[,start_s[,length_s]]]"))
        })?;
        Ok(Self { text, plan })
    }
}

pengvin_core::bounded!(
    pub struct FlyFrom([f32; 3]) = [-2_139.203, -5_542.176, 5.080_907],
    xyz if xyz.iter().all(|v| v.is_finite()),
    "[x, y, z] in metres"
);

fn plan(text: &str) -> Option<Plan> {
    let parts: Vec<f32> = text
        .split(',')
        .map(|p| p.trim().parse::<f32>().ok().filter(|v| v.is_finite()))
        .collect::<Option<_>>()?;
    if !(2..=5).contains(&parts.len()) {
        return None;
    }
    let start = parts.get(3).copied().unwrap_or(20.0);
    let length = parts.get(4).copied().unwrap_or(30.0);
    if start < 0.0 || length <= 0.0 {
        return None;
    }
    Some(Plan {
        v: [parts[0], parts[1]],
        up: parts.get(2).copied().unwrap_or(40.0),
        start: Duration::from_secs_f32(start),
        length: Duration::from_secs_f32(length),
    })
}

pub(crate) fn start(base: usize) {
    let settings = crate::settings::settings();
    if settings.fly_where
        && pengvin_linux::thread::spawn(
            pengvin_linux::thread::Class::Background,
            "pengvin-fly-where",
            0,
            move || title::where_is(base),
        )
        .is_err()
    {
        tracing::warn!("dev.fly_where: no thread; nothing logged");
    }
    let Some(fly) = &settings.fly else {
        return;
    };
    let (plan, from) = (fly.plan.plan, fly.from.get());
    if pengvin_linux::thread::spawn(
        pengvin_linux::thread::Class::Background,
        "pengvin-fly",
        0,
        move || title::fly(base, plan, from),
    )
    .is_err()
    {
        tracing::warn!("fly: no thread; nothing moved");
        pengvin_runtime::route::lost("no thread; nothing moved");
    }
}

mod title {
    use super::*;
    use rico::keyboard_events::capture;

    use pengvin_runtime::mods::api::title::{Figure, Scene, cell, unpack};

    fn scene(base: usize) -> Scene<'static> {
        Scene {
            base,
            read: &|at, out| pengvin_loader::title_read::read(at as u64, out),
            write: &pengvin_loader::title_read::write,
        }
    }

    pub(super) fn where_is(base: usize) {
        let yaw = |r: [f32; 3]| r[1].atan2(r[0]).to_degrees();
        let scene = scene(base);
        loop {
            std::thread::sleep(Duration::from_secs(2));
            let Some(pose) = scene.player_pose() else { continue };
            let (at, fig) = (pose.position, pose.rows);
            let camera = scene.camera();
            let cam = camera.as_ref().map(|c| c.rows);
            let cam_at = camera.map(|c| c.position);
            tracing::info!(x = at[0], y = at[1], z = at[2], figure_yaw = yaw(fig[1]), figure_rows = ?fig,
                camera_yaw = ?cam.map(|c| yaw(c[1])), camera_rows = ?cam, camera_at = ?cam_at,
                presents = pengvin_gpu::presents(), "dev.fly_where: the figure");
        }
    }

    /// The world is there once the title stayed out of its menu for [`WORLD_HELD`] with the same figure in the slot: boot and load flip the menu context more than once.
    fn world(scene: &Scene<'_>) -> Figure {
        let (mut since, mut seen) = (None::<Instant>, None::<Figure>);
        loop {
            let now = Instant::now();
            let found = if capture().menu {
                None
            } else {
                scene.player()
            };
            if found.is_none() || found != seen {
                (since, seen) = (found.map(|_| now), found);
            } else if let (Some(at), Some(figure)) = (since, seen)
                && now.duration_since(at) >= WORLD_HELD
            {
                return figure;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    }

    fn seen(scene: &Scene<'_>, figure: Figure) {
        let presents = pengvin_gpu::presents();
        match scene.position(figure) {
            Some(b) => {
                let ([x, y, z], [cell_x, cell_y]) = (unpack(&b), cell(&b));
                tracing::info!(
                    x,
                    y,
                    z,
                    cell_x,
                    cell_y,
                    presents,
                    "fly: the world is there; the figure stands where the title put it"
                );
            }
            None => tracing::warn!(
                presents,
                "fly: the world is there; the figure's position could not be read"
            ),
        }
    }

    pub(super) fn fly(base: usize, plan: Plan, start: [f32; 3]) {
        let scene = scene(base);
        let z = start[2] + plan.up;
        // Held 2 s at the start while the place loads: a figure that goes meanwhile was not the world's yet.
        let figure = 'world: loop {
            let figure = world(&scene);
            seen(&scene, figure);
            std::thread::sleep(plan.start);
            let held = Instant::now();
            while held.elapsed() < Duration::from_secs(2) {
                if scene.place(figure, [start[0], start[1], z]).is_none() {
                    tracing::info!(
                        "fly: the figure went before the flight; waiting for the world again"
                    );
                    continue 'world;
                }
                std::thread::sleep(STEP);
            }
            break figure;
        };
        tracing::info!(v = ?plan.v, up = plan.up, seconds = plan.length.as_secs_f32(), from = ?start,
            presents = pengvin_gpu::presents(), "fly: moving the player's figure");
        let began = Instant::now();
        let (mut logged, mut away, mut holds) = (began, None::<Instant>, 0u64);
        let mut target = [start[0], start[1], z];
        loop {
            std::thread::sleep(STEP);
            let now = Instant::now();
            let t = now.duration_since(began);
            if scene.player() != Some(figure) {
                tracing::warn!(
                    presents = pengvin_gpu::presents(),
                    "fly: the player's figure went away; fly ended"
                );
                pengvin_runtime::route::lost("the player's figure went away");
                return;
            }
            let Some(at) = scene.position(figure).map(|b| unpack(&b)) else {
                continue;
            };
            let off = (at[0] - target[0]).hypot(at[1] - target[1]);
            if off > DIED_OFF {
                tracing::warn!(
                    x = at[0],
                    y = at[1],
                    z = at[2],
                    off,
                    seconds = t.as_secs_f32(),
                    presents = pengvin_gpu::presents(),
                    "fly: fly died; fly ended"
                );
                pengvin_runtime::route::lost("fly died");
                return;
            }
            if off > OFF {
                if away.get_or_insert(now).elapsed() >= Duration::from_secs(1) {
                    tracing::warn!(
                        x = at[0],
                        y = at[1],
                        off,
                        seconds = t.as_secs_f32(),
                        presents = pengvin_gpu::presents(),
                        "fly: fly off the path; fly ended"
                    );
                    pengvin_runtime::route::lost("fly off the path");
                    return;
                }
            } else {
                away = None;
            }
            if t >= plan.length {
                pengvin_gpu::close_compile_window();
                crate::modules::audio::census::log();
                tracing::info!(
                    x = at[0],
                    y = at[1],
                    holds,
                    presents = pengvin_gpu::presents(),
                    "fly: fly done"
                );
                pengvin_runtime::route::ended(pengvin_runtime::route::End::Done);
                return;
            }
            let s = t.as_secs_f32();
            target = [start[0] + plan.v[0] * s, start[1] + plan.v[1] * s, z];
            holds += u64::from(scene.place(figure, target).unwrap_or(false));
            if now.duration_since(logged) >= Duration::from_secs(5) {
                logged = now;
                tracing::info!(x = target[0], y = target[1], z, "fly: the figure");
            }
        }
    }
}
