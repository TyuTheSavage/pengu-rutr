//! Noclip's camera-facing publisher and on-foot mover: moves the player figure in title memory
//! along the camera once per presented frame (avoiding `SET_ENTITY_COORDS_NO_OFFSET` deadlocks),
//! holding fall-ground state until landing. In a vehicle the script tick drives velocity instead.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use pengvin_mod::title::{Figure, Scene, unpack};
use pengvin_mod::{Host, LogLevel};

use crate::state::NoclipShared;

/// After noclip on foot, hold fall state until the figure stands still this many steps (within 2 cm)
/// or at most `LANDING_MOST`.
const LANDED_STEPS: u32 = 30;
const LANDING_MOST: Duration = Duration::from_secs(10);
/// How often noclip polls for the next present and refreshes camera facing, and the fallback
/// ceiling when presents do not advance.
const NOCLIP_POLL: Duration = Duration::from_millis(2);
const NOCLIP_LONGEST: Duration = Duration::from_millis(50);

pub(crate) fn spawn(
    host: Host,
    shared: Arc<NoclipShared>,
    presents: Arc<AtomicU64>,
    tick_frame: Arc<AtomicU32>,
    stop: Arc<AtomicBool>,
) -> Option<JoinHandle<()>> {
    let base = host.title_base();
    if base == 0 {
        return None;
    }
    match thread::Builder::new()
        .name("cheat-menu-noclip".into())
        .spawn(move || run_worker(host, base, shared, presents, tick_frame, stop))
    {
        Ok(handle) => Some(handle),
        Err(why) => {
            host.log(
                LogLevel::Warn,
                &format!("noclip: worker thread could not start: {why}"),
            );
            None
        }
    }
}

fn current_frame(presents: &AtomicU64, tick_frame: &AtomicU32) -> u64 {
    let p = presents.load(Ordering::Relaxed);
    if p != 0 {
        p
    } else {
        u64::from(tick_frame.load(Ordering::Relaxed))
    }
}

fn run_worker(
    host: Host,
    base: usize,
    shared: Arc<NoclipShared>,
    presents: Arc<AtomicU64>,
    tick_frame: Arc<AtomicU32>,
    stop: Arc<AtomicBool>,
) {
    let mem = host.memory();
    let scene = Scene {
        base,
        read: &|at, bytes| mem.read(at, bytes),
        write: &|at, bytes| unsafe { mem.write(at, bytes) },
    };
    let mut target = None::<([f32; 3], Figure)>;
    let mut landing = None::<(Figure, Instant, f32, u32)>;
    let mut last = Instant::now();
    let mut frame = current_frame(&presents, &tick_frame);

    while !stop.load(Ordering::Acquire) {
        thread::sleep(NOCLIP_POLL);
        if stop.load(Ordering::Acquire) {
            break;
        }
        let now = Instant::now();
        let cur = current_frame(&presents, &tick_frame);
        if cur == frame && now.duration_since(last) < NOCLIP_LONGEST {
            continue;
        }
        frame = cur;
        let dt = now.duration_since(last).as_secs_f32().min(0.1);
        last = now;

        let facing = scene.camera().map_or([0.0, 1.0, 0.0], |pose| pose.rows[1]);
        shared.set_noclip_facing(facing);

        let Some(fig) = scene.player() else {
            (target, landing) = (None, None);
            continue;
        };

        // The script tick says the player is on foot once it froze the figure's physics.
        if !shared.noclip_on_foot() {
            if let Some((_, owner)) = target.take()
                && owner == fig
            {
                landing = Some((fig, now, f32::NAN, 0));
                host.log(
                    LogLevel::Info,
                    "noclip: off; holding fall until figure lands",
                );
            }
            if landing.is_some_and(|(owner, ..)| owner != fig) {
                landing = None;
            }
            if let Some((_, since, was, still)) = landing.as_mut() {
                scene.hold_on_ground(fig);
                let z = scene.position(fig).map_or(*was, |b| unpack(&b)[2]);
                *still = if (z - *was).abs() < 0.02 {
                    *still + 1
                } else {
                    0
                };
                *was = z;
                if *still >= LANDED_STEPS || now.duration_since(*since) >= LANDING_MOST {
                    host.log(
                        LogLevel::Info,
                        &format!(
                            "noclip: fall released (z={z:.2}, landed={})",
                            *still >= LANDED_STEPS
                        ),
                    );
                    landing = None;
                }
            }
            continue;
        }

        landing = None;
        let at = match target.filter(|&(_, of)| of == fig) {
            Some((at, _)) => at,
            None => {
                let Some(at) = scene.position(fig).map(|b| unpack(&b)) else {
                    continue;
                };
                host.log(
                    LogLevel::Info,
                    &format!(
                        "noclip: engaged at ({:.2}, {:.2}, {:.2})",
                        at[0], at[1], at[2]
                    ),
                );
                at
            }
        };
        let step = shared.noclip_motion(shared.noclip_input(), facing, dt);
        let next = [at[0] + step[0], at[1] + step[1], at[2] + step[2]];
        target = scene.place(fig, next).map(|_| (next, fig));
    }
}
