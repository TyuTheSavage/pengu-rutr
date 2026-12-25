use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use pengvin_probe::Mutex;

use super::tour::Opening;
use super::{Ped, Scene, World, call, f, flag, located, put, seat, turn_to, vector, vehicle_of};
use crate::script_hook::{Native, Natives};

pub(crate) const PIN: usize = 0x381_A110;
pub(crate) const UNPIN: usize = 0x205_D410;
const VEHICLE_TASK: u64 = 0xB160_382E_3F59_FF92;
const BLISTA: u64 = 0x2C2A_ED8C_DC20_8C27;
const SPAWN_WAIT: Duration = Duration::from_secs(30);
/// A task that makes no entity normally ends within the tick that asked for it.
pub(crate) const TASK_WAIT: Duration = Duration::from_secs(10);

const ELECT_FRAMES: i64 = 60;
const LOST_FRAMES: i64 = 90;
// While the title streams, its frame counter can run hundreds of frames in a tenth of a second
// between two ticks of a live script thread (#1861): a lost thread is one that is also quiet this long.
const LOST_TIME: Duration = Duration::from_secs(2);
const COLLISION_QUERY_Z: f32 = 100.0;
const READY_TICKS: u8 = 3;
const TELEPORT_WAIT: Duration = Duration::from_secs(60);
const CORNER_WAIT: Duration = Duration::from_secs(120);
const TELEPORT_RETRY_DELAY: Duration = Duration::from_secs(3);
const GROUND_REASSERT: Duration = Duration::from_secs(12);
/// The engine teleport can finish before collision streaming at the corner
/// settles. Count wall time here, not presents, so FPS cannot shorten it.
const POST_TELEPORT_SETTLE: Duration = Duration::from_millis(2500);

static PRESENTS: OnceLock<fn() -> u64> = OnceLock::new();
static START: OnceLock<Instant> = OnceLock::new();
static TELEPORTING: AtomicBool = AtomicBool::new(false);
static MOVER: Mutex<Option<Ped>> = Mutex::new(None);
static WAKE_PLAYER: OnceLock<Instant> = OnceLock::new();
static DONE: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<Option<Driver>> = Mutex::new(None);
static SETUP_BEGAN: AtomicBool = AtomicBool::new(false);

pub fn movement_nudge() -> bool {
    !DONE.load(Ordering::Acquire)
        && !SETUP_BEGAN.load(Ordering::Acquire)
        && WAKE_PLAYER.get().is_some_and(|t| t.elapsed() < Duration::from_millis(450))
}

pub(super) fn camera_nudge() -> bool {
    !DONE.load(Ordering::Acquire)
        && START.get().is_some_and(|t| super::camera_nudge_due(t.elapsed().as_millis()))
}

fn presents() -> u64 {
    PRESENTS.get().map_or(0, |sample| sample())
}

#[derive(Debug)]
pub(crate) struct RouteError(String);

impl std::fmt::Display for RouteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

pub(crate) type Step<T> = Result<T, RouteError>;

pub(crate) const fn joaat(name: &[u8]) -> u32 {
    let mut h = 0u32;
    let mut i = 0;
    while i < name.len() {
        h = h.wrapping_add(name[i].to_ascii_lowercase() as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
        i += 1;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

fn ground_z(n: &Natives<'_>, x: f32, y: f32) -> Option<f32> {
    let mut z = 0f32;
    #[repr(align(16))]
    struct Normal([f32; 4]);
    let mut normal = Normal([0.; 4]);
    let [xy, high] = vector([x, y, 1000.0]);
    let args = [xy, high, &mut z as *mut f32 as u64, normal.0.as_mut_ptr() as u64];
    let found = call(n, Native::GetGroundZ, &args, 1)[0] & 0xff != 0;
    found.then_some(z)
}

pub(super) fn scene_wait(n: &Natives<'_>) -> Option<&'static str> {
    waiting_for(n, n.player())
}

pub(super) fn visible(n: &Natives<'_>, gameplay: bool) -> bool {
    let on = |native| flag(n, native, &[]);
    !on(Native::GetIsLoadingScreenActive)
        && !on(Native::IsCutscenePlaying)
        && !on(Native::IsPlayerSwitchInProgress)
        && on(Native::IsScreenFadedIn)
        && (!gameplay || on(Native::IsGameplayCamRendering))
}

fn waiting_for(n: &Natives<'_>, me: Ped) -> Option<&'static str> {
    let on = |native| flag(n, native, &[]);
    if me == [0; 2] {
        return Some("the player");
    }
    if on(Native::GetIsLoadingScreenActive) || on(Native::IsLoadSceneActive) {
        return Some("the world to load");
    }
    if on(Native::IsPlayerSwitchInProgress) || on(Native::IsCutscenePlaying) {
        return Some("the transition to finish");
    }
    if !on(Native::IsScreenFadedIn) {
        return Some("the screen to fade in");
    }
    if !n.collision_loaded(me) {
        return Some("collision around the player");
    }
    if !on(Native::IsGameplayCamRendering) {
        WAKE_PLAYER.get_or_init(Instant::now);
        return Some("the gameplay camera");
    }
    None
}

fn read<T: Copy>(at: u64) -> Option<T> {
    let mut value = std::mem::MaybeUninit::<T>::zeroed();
    // SAFETY: the zeroed bytes of a `T` of ours; the values read are integers.
    let bytes =
        unsafe { std::slice::from_raw_parts_mut(value.as_mut_ptr().cast::<u8>(), size_of::<T>()) };
    // SAFETY: every byte of `value` was written, zero or read.
    read_bytes(at, bytes).then(|| unsafe { value.assume_init() })
}

fn read_bytes(at: u64, out: &mut [u8]) -> bool {
    pengvin_loader::title_read::read(at, out)
}

/// The title's live VM frame. At +3de23a8h the frame builder writes the
/// current frame into thread+48h; +3de23c5h stores its program at frame+8h.
/// These fields are populated before this hook at the outermost interpreter entry.
pub(crate) fn current_program(n: &Natives<'_>) -> Step<u64> {
    let at = n.script_thread() as u64 + 0x48;
    let frame = read::<u64>(at).ok_or_else(|| {
        RouteError(format!("the thread's frame field at {at:#x} is not readable"))
    })?;
    if frame == 0 {
        return Err(RouteError("the thread has no live VM frame".into()));
    }
    let at = frame.wrapping_add(8);
    let program = read::<u64>(at).ok_or_else(|| {
        RouteError(format!("the live VM frame's program field at {at:#x} is not readable"))
    })?;
    if program == 0 {
        return Err(RouteError("the live VM frame has no script program".into()));
    }
    Ok(program)
}

/// The calling program's token for a task type: its type ranges are 24-byte
/// entries {module, ?, first token, end} at program +0x148 (count at
/// +0x144); a module's 136-byte type records are at [module + 0x30], the
/// type's hash at +0x10 of each.
fn token_for(n: &Natives<'_>, type_hash: u64) -> Step<(u64, u32)> {
    let program = current_program(n)?;
    find_token(program, type_hash).map(|token| (program, token))
}

pub(crate) fn vehicle_task_token(program: u64) -> Step<u32> {
    find_token(program, VEHICLE_TASK)
}

fn find_token(program: u64, type_hash: u64) -> Step<u32> {
    let none = || RouteError(format!("no vehicle task type in script program {program:#x}"));
    let table = read::<u64>(program + 0x148).ok_or_else(none)?;
    let count = read::<u32>(program + 0x144).ok_or_else(none)?;
    let mut records = vec![0u8; 136 * 4096];
    for i in 0..count.min(64) {
        let entry = table + u64::from(i) * 24;
        let (Some(module), Some(first), Some(end)) =
            (read::<u64>(entry), read::<u32>(entry + 16), read::<u32>(entry + 20))
        else {
            continue;
        };
        let Some(recs) = read::<u64>(module + 0x30) else {
            continue;
        };
        let mut at = first;
        while at < end {
            let n = (end - at).min(4096);
            let buf = &mut records[..n as usize * 136];
            if !read_bytes(recs + u64::from(at - first) * 136, buf) {
                break;
            }
            if let Some(k) = buf
                .as_chunks::<136>()
                .0
                .iter()
                .position(|r| r[0x10..0x18] == type_hash.to_le_bytes())
            {
                return Ok(at + k as u32);
            }
            at += n;
        }
    }
    Err(none())
}

/// Where a strong handle points now (the GC moves objects): [block +
/// 0x1470] -> [+0x1610] + slot * [+0x161C], each slot `object | 1 << 56`.
fn resolve_strong(handle: u32) -> Option<u64> {
    let context = read::<u64>(pengvin_loader::title_tls_block()? as u64 + 0x1470)?;
    let slots = read::<u64>(context + 0x1610)?;
    let stride = read::<u32>(context + 0x161c)?;
    let v = read::<u64>(slots + u64::from((handle >> 4) & 0xff_ffff) * u64::from(stride))?;
    Some(v & 0x00ff_ffff_ffff_ffff)
}

/// The elected thread can enter a different program after setup. A type token
/// is local to its program, so look it up on the tick that calls CreateVehicle.
#[derive(Clone, Copy)]
struct SpawnTokenWait {
    since: Instant,
    next_probe: Instant,
}

impl SpawnTokenWait {
    fn new(now: Instant) -> Self {
        Self { since: now, next_probe: now }
    }

    fn poll<T>(
        &mut self,
        now: Instant,
        resolve: impl FnOnce() -> Step<(u64, u32)>,
        create: impl FnOnce(u64, u32) -> Step<T>,
    ) -> Step<Option<T>> {
        if now.duration_since(self.since) >= SPAWN_WAIT {
            return Err(RouteError(format!(
                "no live vehicle task type for {} s",
                SPAWN_WAIT.as_secs()
            )));
        }
        if now < self.next_probe {
            return Ok(None);
        }
        match resolve() {
            Ok((program, token)) => create(program, token).map(Some),
            Err(error) => {
                if self.next_probe == self.since {
                    tracing::info!(%error, "bench route: waiting for a live vehicle task type");
                }
                // A missing type otherwise scans the entire table every tick.
                self.next_probe = now + Duration::from_millis(250);
                Ok(None)
            }
        }
    }
}

fn create_at_corner(n: &Natives<'_>, mut wait: SpawnTokenWait, ground: f32) -> Step<Phase> {
    let (x, y) = DOWNTOWN_CORNER;
    let spawning = wait.poll(
        Instant::now(),
        || token_for(n, VEHICLE_TASK),
        |program, token| {
            tracing::info!(
                program = format_args!("{program:#x}"),
                token = format_args!("{token:#x}"),
                "bench route: creating the Blista"
            );
            spawn_vehicle(n, BLISTA, [x, y, ground + 0.5], 0.0, token)
        },
    )?;
    Ok(match spawning {
        Some(task) => Phase::FlySpawn(task),
        None => Phase::FlyCreate(wait, ground),
    })
}

pub(crate) struct Spawning {
    holder: Option<Box<[u64; 4]>>,
    since: Instant,
    released: bool,
}

impl Drop for Spawning {
    fn drop(&mut self) {
        if !self.released {
            // A task still running stays held: releasing it corrupts the
            // heap, and the helper may still refer to the holder, so keep
            // both alive (a small leak) rather than free the box.
            if let Some(holder) = self.holder.take() {
                Box::leak(holder);
            }
        }
    }
}

pub(crate) fn spawn_vehicle(
    n: &Natives<'_>,
    model: u64,
    at: [f32; 3],
    heading: f32,
    token: u32,
) -> Step<Spawning> {
    // The 96-byte block as the title's own calls fill it: model at +0x00, no
    // setup (-1) at +0x1C, position at +0x20, heading at +0x30, flags
    // 0x10100 at +0x38, -1.0f at +0x54; then the cancel token (0) and the
    // type token.
    let p = vector(at);
    let mut cells = [0u64; 14];
    cells[0] = model;
    cells[3] = 0xffff_ffff << 32;
    cells[4] = p[0];
    cells[5] = p[1];
    cells[6] = f(heading);
    cells[7] = 0x10100;
    cells[10] = 0xbf80_0000_0000_0000;
    cells[13] = u64::from(token);
    hold_task(n, call(n, Native::CreateVehicle, &cells, 1)[0], "vehicle create")
}

/// Keeps `task`, from the native of `what`, alive until it is done.
pub(crate) fn hold_task(n: &Natives<'_>, task: u64, what: &str) -> Step<Spawning> {
    let mut holder = Box::new([0u64; 4]);
    if !read_bytes(task, &mut [0u8; 0x40]) {
        return Err(RouteError(format!("the {what} native gave no task")));
    }
    // SAFETY: checked helper, live task from the create native, and a holder of ours.
    let pin: extern "win64" fn(*mut u64, u64) =
        unsafe { std::mem::transmute(n.title_base() + PIN) };
    pin(holder.as_mut_ptr(), task);
    if holder[0] as u32 == 0 {
        return Err(RouteError(format!("the {what} task could not be held")));
    }
    Ok(Spawning { holder: Some(holder), since: Instant::now(), released: false })
}

impl Spawning {
    /// Whether a task that makes no entity had its [`TASK_WAIT`].
    pub(crate) fn expired(&self) -> bool {
        self.since.elapsed() > TASK_WAIT
    }

    /// The status and error of a task that makes no entity, once it ended (5 is success), or none of them after
    /// [`TASK_WAIT`].
    pub(crate) fn ended(&mut self, n: &Natives<'_>) -> Option<Option<(u8, u64)>> {
        let mut q = [0u64; 8];
        let at = self.holder.as_ref().and_then(|holder| resolve_strong(holder[0] as u32));
        // SAFETY: plain bytes; the array is ours.
        let bytes = unsafe { std::slice::from_raw_parts_mut(q.as_mut_ptr().cast::<u8>(), 64) };
        let status = if at.is_some_and(|at| read_bytes(at, bytes)) { (q[2] >> 16) as u8 } else { 0 };
        if status < 5 {
            return self.expired().then_some(None);
        }
        let holder = self.holder.as_mut()?;
        // SAFETY: checked helper and live holder, and the task has ended.
        let unpin: extern "win64" fn(*mut u64, u64) =
            unsafe { std::mem::transmute(n.title_base() + UNPIN) };
        unpin(holder.as_mut_ptr(), 0);
        self.released = true;
        Some(Some((status, q[4])))
    }

    /// The vehicle, once made. Task layout: status byte +0x12 (5 done),
    /// +0x20 error (0 when none), +0x28 the entity reference.
    pub(crate) fn poll(&mut self, n: &Natives<'_>) -> Step<Option<Ped>> {
        let mut q = [0u64; 8];
        let done = self
            .holder
            .as_ref()
            .and_then(|holder| resolve_strong(holder[0] as u32))
            .is_some_and(|at| {
                // SAFETY: plain bytes; the array is ours.
                let bytes =
                    unsafe { std::slice::from_raw_parts_mut(q.as_mut_ptr().cast::<u8>(), 64) };
                read_bytes(at, bytes) && (q[2] >> 16) & 0xff == 5
            });
        if !done {
            if self.since.elapsed() > SPAWN_WAIT {
                return Err(RouteError(format!(
                    "the vehicle was not made in {} s",
                    SPAWN_WAIT.as_secs()
                )));
            }
            return Ok(None);
        }
        let Some(holder) = self.holder.as_mut() else {
            return Err(RouteError("the vehicle create task lost its holder".into()));
        };
        // SAFETY: checked helper and live holder, and the task's status is done.
        let unpin: extern "win64" fn(*mut u64, u64) =
            unsafe { std::mem::transmute(n.title_base() + UNPIN) };
        unpin(holder.as_mut_ptr(), 0);
        self.released = true;
        if q[4] != 0 {
            return Err(RouteError("the title refused the vehicle".into()));
        }
        let vehicle = [q[5], q[6]];
        if vehicle == [0; 2] {
            return Err(RouteError("the vehicle create gave none".into()));
        }
        Ok(Some(vehicle))
    }
}

#[derive(Clone, Copy)]
struct Corner {
    since: Instant,
    attempt: u32,
}

enum Phase {
    WaitPlayer { since: Instant, opening: Opening, player: Ped, ticks: u8 },
    FlyTeleport { corner: Corner, teleport_since: Instant, ticks: u32 },
    FlyRetry { corner: Corner, resume_at: Instant },
    FlyGround { corner: Corner, ground_since: Instant },
    FlyCreate(SpawnTokenWait, f32),
    FlySpawn(Spawning),
    Fly(Flight),
    Stopped,
}

struct Flight {
    mover: Ped,
    start: Option<i64>,
    logged: u64,
    reported: Option<u32>,
}

struct Driver {
    phase: Phase,
    chosen: Option<(i64, i64, Instant)>,
    election: Option<(i64, Vec<(i64, i64, i64)>)>,
    started: bool,
    thread_lost: bool,
    qualified: HashMap<u32, (usize, bool)>,
    election_started: Option<Instant>,
}

impl Driver {
    fn new() -> Driver {
        Driver {
            phase: Phase::WaitPlayer {
                since: Instant::now(),
                opening: Opening::default(),
                player: [0; 2],
                ticks: 0,
            },
            chosen: None,
            election: None,
            started: false,
            thread_lost: false,
            qualified: HashMap::new(),
            election_started: None,
        }
    }

    fn elected(&mut self, frame: i64, thread: i64, eligible: bool, now: Instant) -> bool {
        if let Some((id, seen, at)) = self.chosen {
            if thread == id {
                self.chosen = Some((id, frame, now));
                return true;
            }
            if frame - seen < LOST_FRAMES || now.duration_since(at) < LOST_TIME {
                return false;
            }
            if self.started || SETUP_BEGAN.load(Ordering::Relaxed) {
                self.thread_lost = true;
                return false;
            }
            tracing::info!(thread = id, "bench route: the title script thread stopped; electing another");
            self.chosen = None;
            self.election_started = None;
        }
        if !eligible {
            return false;
        }
        let (start, seen) = self.election.get_or_insert_with(|| (frame, Vec::new()));
        match seen.iter_mut().find(|s| s.0 == thread) {
            Some(s) if s.2 != frame => {
                s.1 += 1;
                s.2 = frame;
            }
            Some(_) => {}
            None => seen.push((thread, 1, frame)),
        }
        if frame - *start < ELECT_FRAMES {
            return false;
        }
        let best = seen
            .iter()
            .max_by(|x, y| x.1.cmp(&y.1).then(y.0.cmp(&x.0)))
            .map(|s| (s.0, s.1));
        let span = frame - *start;
        let threads = seen.len();
        self.election = None;
        let Some((id, frames)) = best else {
            return false;
        };
        self.chosen = Some((id, frame, now));
        tracing::info!(
            thread = id,
            frames,
            of = span,
            threads,
            "bench route: runs in this title script thread"
        );
        id == thread
    }

    fn step(&mut self, n: &Natives<'_>) -> Step<()> {
        let (x, y) = DOWNTOWN_CORNER;
        let next = match &mut self.phase {
            Phase::WaitPlayer { since, opening, player, ticks } => {
                let me = n.player();
                if me != *player {
                    opening.reset();
                }
                *player = me;
                let ready = opening
                    .ready(waiting_for(n, me), super::title_shaders(), since.elapsed().as_millis())
                    .map_err(RouteError)?;
                *ticks = if ready { *ticks + 1 } else { 0 };
                if *ticks < READY_TICKS {
                    return Ok(());
                }
                tracing::info!(
                    elapsed_ms = since.elapsed().as_millis() as u64,
                    mission = ?crate::presence::mission(n.title_base()),
                    "bench route: gameplay ready"
                );
                setup(n)?
            }
            Phase::FlyTeleport { corner, teleport_since, ticks } => {
                if teleport_since.elapsed() > TELEPORT_WAIT || corner.since.elapsed() > CORNER_WAIT {
                    return Err(RouteError("the engine teleport to the corner timed out".into()));
                }
                if *ticks < 3 || n.teleport_active() {
                    *ticks += 1;
                    return Ok(());
                }
                let done = n.teleport_done();
                TELEPORTING.store(false, Ordering::Relaxed);
                let me = n.player();
                let [px, py, pz] = located(n, me, false);
                let dist = (px - x).hypot(py - y);
                let reached =
                    me != [0; 2] && [px, py, pz].iter().all(|v| v.is_finite()) && dist <= 15.0;
                let attempt = corner.attempt;
                tracing::info!(
                    px,
                    py,
                    pz,
                    done,
                    attempt,
                    elapsed_ms = teleport_since.elapsed().as_millis() as u64,
                    "bench route: engine teleport ended"
                );
                if reached {
                    n.freeze(me, true);
                    Phase::FlyGround { corner: *corner, ground_since: Instant::now() }
                } else if corner.since.elapsed() + TELEPORT_RETRY_DELAY < CORNER_WAIT {
                    tracing::info!(
                        attempt,
                        dist,
                        total_ms = corner.since.elapsed().as_millis() as u64,
                        "bench route: teleport did not reach corner (switch-in active?); retrying"
                    );
                    if me != [0; 2] {
                        n.freeze(me, false);
                    }
                    corner.retry()
                } else {
                    return Err(RouteError("the player's position did not reach the corner".into()));
                }
            }
            Phase::FlyRetry { corner, resume_at } => {
                if corner.since.elapsed() > CORNER_WAIT {
                    return Err(corner_timeout());
                }
                if Instant::now() < *resume_at {
                    return Ok(());
                }
                let me = n.player();
                if me == [0; 2] {
                    *resume_at = Instant::now() + Duration::from_millis(250);
                    return Ok(());
                }
                n.invincible(me, true);
                start_corner_teleport(n, me, *corner)
            }
            Phase::FlyGround { corner, ground_since } => {
                n.request_collision([x, y, COLLISION_QUERY_Z]);
                let ground = if ground_since.elapsed() < POST_TELEPORT_SETTLE {
                    None
                } else {
                    ground_z(n, x, y)
                };
                let total = corner.since.elapsed();
                if let Some(z) = ground {
                    tracing::info!(
                        attempt = corner.attempt,
                        elapsed_ms = ground_since.elapsed().as_millis() as u64,
                        total_ms = total.as_millis() as u64,
                        "bench route: corner ground ready"
                    );
                    let me = n.player();
                    put(n, me, [x + 3.0, y, z + 1.0]);
                    n.freeze(me, false);
                    create_at_corner(n, SpawnTokenWait::new(Instant::now()), z)?
                } else if total >= CORNER_WAIT {
                    return Err(corner_timeout());
                } else if ground_since.elapsed() >= GROUND_REASSERT
                    && total + TELEPORT_RETRY_DELAY < CORNER_WAIT
                {
                    let me = n.player();
                    let [px, py, pz] = located(n, me, false);
                    let collision = me != [0; 2] && n.collision_loaded(me);
                    tracing::info!(
                        attempt = corner.attempt,
                        ground_ms = ground_since.elapsed().as_millis() as u64,
                        total_ms = total.as_millis() as u64,
                        px,
                        py,
                        pz,
                        collision,
                        "bench route: corner ground not ready; unfreezing and re-asserting engine teleport"
                    );
                    if me != [0; 2] {
                        n.freeze(me, false);
                    }
                    corner.retry()
                } else {
                    return Ok(());
                }
            }
            Phase::FlyCreate(wait, ground) => create_at_corner(n, *wait, *ground)?,
            Phase::FlySpawn(spawning) => {
                let me = n.player();
                let Some(car) = spawning.poll(n)? else {
                    return Ok(());
                };
                seat(n, me, car);
                let flight = start_flight(n, car);
                super::marker();
                self.started = true;
                Phase::Fly(flight)
            }
            Phase::Fly(flight) => {
                if !flight.step(n)? {
                    return Ok(());
                }
                cleanup(n);
                DONE.store(true, Ordering::Release);
                super::stretch_end();
                tracing::info!(presents = presents(), "bench route: downtown: lap done");
                super::ended(super::End::Done);
                Phase::Stopped
            }
            Phase::Stopped => return Ok(()),
        };
        self.phase = next;
        Ok(())
    }
}

impl Corner {
    fn retry(self) -> Phase {
        let corner = Corner { attempt: self.attempt + 1, ..self };
        Phase::FlyRetry { corner, resume_at: Instant::now() + TELEPORT_RETRY_DELAY }
    }
}

fn corner_timeout() -> RouteError {
    RouteError(format!("the ground at the corner did not load in {} s", CORNER_WAIT.as_secs()))
}

fn setup(n: &Natives<'_>) -> Step<Phase> {
    let (program, token) = token_for(n, VEHICLE_TASK)?;
    SETUP_BEGAN.store(true, Ordering::Relaxed);
    // instant, and held until CLEAR_WEATHER_TYPE_PERSIST
    n.set_weather(joaat(b"sunny"));
    // No police: a chase (the flight and the spawned car can draw one) would
    // make every run different.
    n.max_wanted_level(0);
    tracing::info!("bench route: weather sunny (held), no wanted level");
    let me = n.player();
    n.invincible(me, true);
    let (x, y) = DOWNTOWN_CORNER;
    let [px, py, pz] = located(n, me, false);
    tracing::info!(
        px,
        py,
        pz,
        preflight_program = format_args!("{program:#x}"),
        preflight_token = format_args!("{token:#x}"),
        "bench route: downtown: engine teleport to ({x:.0}, {y:.0})"
    );
    Ok(start_corner_teleport(n, me, Corner { since: Instant::now(), attempt: 1 }))
}

fn start_corner_teleport(n: &Natives<'_>, me: Ped, corner: Corner) -> Phase {
    let (x, y) = DOWNTOWN_CORNER;
    if corner.attempt > 1 {
        let [px, py, pz] = located(n, me, false);
        tracing::info!(
            attempt = corner.attempt,
            px,
            py,
            pz,
            total_ms = corner.since.elapsed().as_millis() as u64,
            "bench route: downtown: re-asserting engine teleport to ({x:.0}, {y:.0})"
        );
    }
    n.start_teleport([x, y, DOWNTOWN_HEIGHT], 0.0);
    TELEPORTING.store(true, Ordering::Relaxed);
    Phase::FlyTeleport { corner, teleport_since: Instant::now(), ticks: 0 }
}

fn start_flight(n: &Natives<'_>, mover: Ped) -> Flight {
    *MOVER.lock().unwrap_or_else(|e| e.into_inner()) = Some(mover);
    n.invincible(mover, true);
    call(n, Native::SetEntityCollision, &[mover[0], mover[1], 0, 0, 0], 0);
    n.freeze(mover, true);
    // Same one-shot noon setting as the script tour. PAUSE_CLOCK hangs the title.
    n.set_clock(12, 0);
    tracing::info!("bench route: downtown: clock set to noon");
    let (x, y) = DOWNTOWN_CORNER;
    tracing::info!(
        presents = presents(),
        "bench route: downtown: start (corner {x:.0} {y:.0}, a path of {} points, {:.0} m high, {:.1} m/s)",
        DOWNTOWN_PATH.len(),
        DOWNTOWN_HEIGHT,
        downtown_speed()
    );
    let _ = START.set(Instant::now());
    Flight { mover, start: None, logged: u64::MAX, reported: None }
}

impl Flight {
    fn step(&mut self, n: &Natives<'_>) -> Step<bool> {
        // The lap's time is the title's own (GET_GAME_TIMER, whole ms), not the wall clock: the
        // title's chase camera follows the vehicle on the title's time, and a tick on which the two
        // clocks differ put the vehicle ahead of where the camera expected it and the next one back
        // (at 1000 m and 42 fps more than 20 ms, 0.6 m, every 13 s: #1692).
        let timer = call(n, Native::GetGameTimer, &[], 1)[0] as u32 as i64;
        let since = timer - *self.start.get_or_insert(timer);
        let t = (since as f32 / 1000.0).min(LAP_SECONDS);
        let ((x, y), heading, laps) = downtown_at(t);
        let z = DOWNTOWN_HEIGHT;
        put(n, self.mover, [x, y, z]);
        turn_to(n, self.mover, heading);
        // Rate 0 (what 0x19A22EB794602C16 always asks) makes the title take each new heading as a camera cut and tell the
        // upscaler to reset: 75 % of upscalings on this route. Rate 1 turns the camera the same way without a cut (#2122).
        n.cam_relative(downtown_sweep(t), -0.15, 1.0);
        if let Some(report) = super::PROGRESS.get() {
            let second = t as u32;
            if self.reported.is_none_or(|previous| second > previous) {
                self.reported = Some(second);
                report(second * 1000 / LAP_SECONDS as u32);
            }
        }
        let bin = (t as u64) / 5;
        if t < 1.0 || (bin == self.logged && laps == 0) {
            return Ok(laps != 0);
        }
        self.logged = bin;
        super::observe(n, Scene::Downtown, Some([x, y, z])).map_err(RouteError)?;
        let me = n.player();
        if me == [0; 2] || vehicle_of(n, me) == [0; 2] {
            return Err(RouteError("the player left the flight vehicle".into()));
        }
        let [cx, cy, cz] = located(n, self.mover, false);
        let [px, py, pz] = located(n, me, false);
        if ![cx, cy, cz, px, py, pz].iter().all(|v| v.is_finite())
            || (cx - x).hypot(cy - y) > 10.0
            || (cz - z).abs() > 10.0
            || (px - cx).hypot(py - cy) > 15.0
            || (pz - cz).abs() > 15.0
        {
            return Err(RouteError("the vehicle or player left the flight path".into()));
        }
        tracing::info!(
            seconds = t,
            x,
            y,
            z,
            cx,
            cy,
            cz,
            px,
            py,
            pz,
            heading_rad = heading,
            presents = presents(),
            "bench route: downtown: sample"
        );
        Ok(laps != 0)
    }
}

pub(crate) fn requested() -> bool {
    crate::settings::settings()
        .script
        .as_ref()
        .is_some_and(|script| script.route == super::Route::Downtown)
}

pub(crate) fn start(sample: fn() -> u64) {
    let _ = PRESENTS.set(sample);
    *STATE.lock().unwrap_or_else(|e| e.into_inner()) = Some(Driver::new());
}

pub(crate) fn finished() -> bool {
    DONE.load(Ordering::Acquire)
}

fn stop(driver: &mut Driver, why: &str) {
    driver.phase = Phase::Stopped;
    DONE.store(true, Ordering::Release);
    tracing::warn!("bench route: stopped: {why}");
}

pub(crate) fn owns_tick(n: &Natives<'_>, frame: u32, thread_id: u32) -> bool {
    if thread_id == 0 || finished() {
        return false;
    }
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(driver) = state.as_mut() else {
        return false;
    };
    let first = driver.election_started.get_or_insert_with(Instant::now);
    let eligible = if driver.chosen.is_some_and(|(id, ..)| id == i64::from(thread_id)) {
        true
    } else if let Some((instance, eligible)) = driver.qualified.get(&thread_id)
        && *instance == n.script_thread()
    {
        *eligible
    } else if driver.chosen.is_some() || driver.qualified.len() >= 256 {
        false
    } else {
        let found = token_for(n, VEHICLE_TASK);
        match &found {
            Ok((_program, token)) => {
                tracing::info!(thread = thread_id, token, "bench route: eligible script thread")
            }
            Err(e) => {
                tracing::debug!(thread = thread_id, %e, "bench route: ineligible script thread")
            }
        }
        driver.qualified.insert(thread_id, (n.script_thread(), found.is_ok()));
        found.is_ok()
    };
    let expired = driver.chosen.is_none() && first.elapsed() > Duration::from_secs(20);
    let owns = driver.elected(i64::from(frame), i64::from(thread_id), eligible, Instant::now());
    if expired && driver.chosen.is_none() {
        let why = "no eligible active vehicle script thread";
        tracing::warn!(threads = driver.qualified.len(), "bench route: stopped: {why}");
        driver.phase = Phase::Stopped;
        DONE.store(true, Ordering::Release);
        super::lost(why);
        return false;
    }
    if driver.thread_lost {
        // We cannot release script-owned state from a replacement thread. The
        // harness ends this private title process after the failure.
        let why = "the elected script thread ended after setup";
        stop(driver, why);
        super::lost(why);
    }
    owns
}

pub(crate) fn tick(n: &Natives<'_>) {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(driver) = state.as_mut() else { return };
    if let Err(e) = driver.step(n) {
        stop(driver, &e.0);
        cleanup(n);
        super::lost(e);
    }
}

fn cleanup(n: &Natives<'_>) {
    if !SETUP_BEGAN.load(Ordering::Relaxed) {
        return;
    }
    if TELEPORTING.swap(false, Ordering::Relaxed) {
        n.stop_teleport();
    }
    if let Some(e) = MOVER.lock().unwrap_or_else(|e| e.into_inner()).take() {
        call(n, Native::SetEntityCollision, &[e[0], e[1], 1, 1, 1], 0);
        n.freeze(e, false);
    }
    let me = n.player();
    if me != [0; 2] {
        n.freeze(me, false);
    }
}

/// One lap's time on the title's game timer: the speed follows from the path's length. The timer runs behind the wall clock where frames are long (296 s of it in
/// 318 s at 21 fps), so a lap takes longer than this on the wall clock, 332 s there.
const LAP_SECONDS: f32 = 320.0;
const DOWNTOWN_CORNER: (f32, f32) = (-2600.0, -1000.0);
const DOWNTOWN_HEIGHT: f32 = 45.0;
/// The lap's path, (x, y) in metres: a closed curve through these points, about 150 m apart.
const DOWNTOWN_PATH: [(f32, f32); 68] = [
    (-2540.0, -975.0),
    (-2450.0, -998.0),
    (-2300.0, -993.0),
    (-2150.0, -988.0),
    (-2000.0, -979.0),
    (-1850.0, -969.0),
    (-1701.0, -960.0),
    (-1552.0, -947.0),
    (-1402.0, -932.0),
    (-1253.0, -915.0),
    (-1104.0, -897.0),
    (-956.0, -876.0),
    (-806.0, -869.0),
    (-657.0, -858.0),
    (-552.0, -756.0),
    (-459.0, -638.0),
    (-363.0, -522.0),
    (-327.0, -379.0),
    (-331.0, -232.0),
    (-406.0, -102.0),
    (-429.0, 46.0),
    (-428.0, 196.0),
    (-428.0, 345.0),
    (-434.0, 495.0),
    (-442.0, 645.0),
    (-411.0, 791.0),
    (-377.0, 938.0),
    (-362.0, 1086.0),
    (-342.0, 1234.0),
    (-304.0, 1379.0),
    (-271.0, 1526.0),
    (-239.0, 1672.0),
    (-195.0, 1814.0),
    (-113.0, 1939.0),
    (-74.0, 2083.0),
    (-153.0, 2204.0),
    (-299.0, 2233.0),
    (-448.0, 2257.0),
    (-595.0, 2280.0),
    (-744.0, 2303.0),
    (-893.0, 2302.0),
    (-1033.0, 2324.0),
    (-1140.0, 2222.0),
    (-1271.0, 2151.0),
    (-1382.0, 2051.0),
    (-1499.0, 1958.0),
    (-1612.0, 1859.0),
    (-1676.0, 1730.0),
    (-1717.0, 1586.0),
    (-1777.0, 1450.0),
    (-1902.0, 1366.0),
    (-2021.0, 1275.0),
    (-2150.0, 1180.0),
    (-2300.0, 1080.0),
    (-2450.0, 960.0),
    (-2560.0, 820.0),
    (-2600.0, 670.0),
    (-2600.0, 520.0),
    (-2600.0, 370.0),
    (-2600.0, 220.0),
    (-2600.0, 70.0),
    (-2600.0, -80.0),
    (-2600.0, -230.0),
    (-2600.0, -380.0),
    (-2600.0, -530.0),
    (-2600.0, -680.0),
    (-2600.0, -800.0),
    (-2590.0, -900.0),
];
const PATH_STEPS: usize = 128;

fn path_curve(i: usize, u: f32) -> ((f32, f32), (f32, f32)) {
    let n = DOWNTOWN_PATH.len();
    let p = |k: usize| DOWNTOWN_PATH[(i + n + k - 1) % n];
    let (a, b, c, e) = (p(0), p(1), p(2), p(3));
    let curve = |a: f32, b: f32, c: f32, e: f32| {
        let (q, r) = (2.0 * a - 5.0 * b + 4.0 * c - e, 3.0 * b - a - 3.0 * c + e);
        (
            0.5 * (2.0 * b + (c - a) * u + q * u * u + r * u * u * u),
            0.5 * ((c - a) + 2.0 * q * u + 3.0 * r * u * u),
        )
    };
    let ((x, dx), (y, dy)) = (curve(a.0, b.0, c.0, e.0), curve(a.1, b.1, c.1, e.1));
    ((x, y), (dx, dy))
}

fn path_lengths() -> &'static [f32] {
    static LENGTHS: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    LENGTHS.get_or_init(|| {
        let mut lengths = vec![0.0];
        let (mut at, mut before) = (0.0f64, path_curve(0, 0.0).0);
        for step in 1..=DOWNTOWN_PATH.len() * PATH_STEPS {
            let u = (step % PATH_STEPS) as f32 / PATH_STEPS as f32;
            let now = path_curve((step / PATH_STEPS) % DOWNTOWN_PATH.len(), u).0;
            at += f64::from((now.0 - before.0).hypot(now.1 - before.1));
            lengths.push(at as f32);
            before = now;
        }
        lengths
    })
}

fn downtown_speed() -> f32 {
    path_lengths()[DOWNTOWN_PATH.len() * PATH_STEPS] / LAP_SECONDS
}

/// Where the `downtown` flight is `seconds` after it started: (x, y), the heading (the title's:
/// radians, 0 north, counter-clockwise) and the laps completed. The same distance of the path
/// in every second.
fn downtown_at(seconds: f32) -> ((f32, f32), f32, u32) {
    let lengths = path_lengths();
    let lap = lengths[lengths.len() - 1];
    let travelled = seconds.max(0.0) * downtown_speed();
    let d = travelled % lap;
    let step = lengths
        .partition_point(|&l| l <= d)
        .clamp(1, lengths.len() - 1)
        - 1;
    let within = (d - lengths[step]) / (lengths[step + 1] - lengths[step]).max(1e-6);
    let u = ((step % PATH_STEPS) as f32 + within.clamp(0.0, 1.0)) / PATH_STEPS as f32;
    let (at, (dx, dy)) = path_curve(step / PATH_STEPS, u);
    (at, (-dx).atan2(dy), (travelled / lap) as u32)
}

/// The camera's sweep (radians, relative to the heading) `seconds` into the
/// flight: +-60 degrees over a 6 s period.
fn downtown_sweep(seconds: f32) -> f32 {
    (seconds * std::f32::consts::TAU / 6.0).sin() * 60f32.to_radians()
}
