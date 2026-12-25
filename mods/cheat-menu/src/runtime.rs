//! Script-thread cheat execution, teleports, vehicle spawns via host events,
//! save confirmation, player/vehicle cheats, noclip, and `cmd-*.txt`/`status.txt` IPC.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use pengvin_mod::{Host, LogLevel};

use crate::hold::Hold;
use crate::movement;
use crate::natives::{
    H_AUTOSAVE_ENABLED, H_GET_ENTITY_HEALTH, H_GET_ENTITY_MAX_HEALTH, H_GET_ENTITY_SPEED,
    H_GET_LEFT_HEADLIGHT_DAMAGED, H_GET_RIGHT_HEADLIGHT_DAMAGED, H_GET_VEHICLE_BODY_HEALTH,
    H_GET_VEHICLE_ENGINE_HEALTH, H_GET_VEHICLE_PETROL_TANK_HEALTH, H_GET_WAYPOINT_COORDS,
    H_IS_PED_JUMPING, H_IS_WAYPOINT_ACTIVE, H_MODIFY_VEHICLE_TOP_SPEED, H_REQUEST_SCRIPT_SAVE,
    H_RESTORE_PED_STAMINA, H_SET_ENTITY_ANGULAR_VELOCITY,
    H_SET_ENTITY_COMPLETELY_DISABLE_COLLISION, H_SET_ENTITY_HAS_GRAVITY, H_SET_ENTITY_HEALTH,
    H_SET_ENTITY_ROTATION, H_SET_ENTITY_VELOCITY, H_SET_PED_CAN_RAGDOLL,
    H_SET_VEHICLE_BODY_HEALTH, H_SET_VEHICLE_CHEAT_POWER_INCREASE, H_SET_VEHICLE_ENGINE_HEALTH,
    H_SET_VEHICLE_FIXED, H_SET_VEHICLE_FORWARD_SPEED, H_SET_VEHICLE_GRAVITY,
    H_SET_VEHICLE_PETROL_TANK_HEALTH, NativeWorld, Ped, World, hash,
};
use crate::state::{
    CASH_AMOUNTS, Locks, DEFAULT_PLAYER_SPEED_INDEX, Destination, HoldStatus, JUMP_POWERS, MenuState,
    LEADS, Lock, NOCLIP_VEHICLE, NoclipShared, PLAYER_SPEEDS, PROFILES, Progress, Published, Request,
    SKILLS, Switch, VEHICLE_SPEEDS,
    Vehicle, cycle, noclip_heading, vehicle_by_model,
};
use crate::teleport::{
    FallProtection, Guarded, NOCLIP_GUARD_TIME, LANDING_TICKS, Landing, SEEK_REQUEST_TICKS,
    SEEK_TICKS, Seeking, Surface, Teleporting, WATER_SETTLE_TICKS, fallback_place,
    Ladder, WATER_FROM_HOLD, hold, landing_surface, needs_descent, probe_surface, seek_aim,
    waypoint_aim,
};
use crate::character;
use crate::training::{self, Training};
use crate::wallet;
use crate::weather;

const READY_TICKS: u32 = 60;
const POLL_TICKS: u32 = 15;
const STATUS_TICKS: u32 = 30;
const GOD_TICKS: u32 = 60;
/// Frequent enough that entering a vehicle protects it before taking heavy damage.
const VEHICLE_GOD_TICKS: u32 = 10;
const DEFAULT_MAX_WANTED: i32 = 5;
const BEGIN_TICKS: u32 = 120;
const TELEPORT_TICKS: u32 = 900;
const QUEUE_MAX: usize = 64;
const SPAWN_TIMEOUT: Duration = Duration::from_secs(65);
const SAVE_TIMEOUT: Duration = Duration::from_secs(30);
/// How often the Character submenu's readouts are refreshed while it is open.
const PROGRESS_TICKS: u32 = 15;
/// The relationship's grade follows its value after this many ticks.
const GRADE_TICKS: u32 = 15;
/// How often locked values are checked against the title's.
const LOCK_TICKS: u32 = 60;

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Command {
    Teleport { at: [f32; 3], degrees: f32 },
    Clock { hours: u32, minutes: u32 },
    Weather(String),
    Wanted(i32),
    ClearWanted,
    NeverWanted(bool),
    NeverWantedToggle,
    God(bool),
    GodToggle,
    InfiniteStaminaToggle,
    NoRagdollToggle,
    PlayerSpeedStep(i32),
    JumpPowerStep(i32),
    VehicleGodToggle,
    VehicleSpeedStep(i32),
    VehicleBoost,
    VehicleGravityToggle,
    ClockStep(i32),
    WeatherStep(i32),
    WeatherIntervalStep(i32),
    Destination(Destination),
    Spawn(&'static Vehicle),
    AddCash(i64),
    RemoveCash(i64),
    DepositBank(i64),
    SetProfile { who: usize, profile: usize },
    SetRelationship(i32),
    SetTraining { who: usize, skill: usize, level: u8 },
    Lock(Lock),
    RefillAmmo,
    Save,
    RepairVehicle,
    Heal,
    /// A world hold switch set explicitly, or toggled when `None`.
    Hold(Switch, Option<bool>),
}

fn number(word: Option<&str>, what: &str) -> Result<f32, String> {
    let word = word.ok_or_else(|| format!("{what} is missing"))?;
    word.parse::<f32>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("{what}: `{word}` is not a number"))
}

fn parse_cash_amount(verb: &str, word: Option<&str>) -> Result<i64, String> {
    match word {
        None => Ok(CASH_AMOUNTS[0].0),
        Some(word) => word
            .parse::<i64>()
            .ok()
            .filter(|&v| v > 0)
            .ok_or_else(|| format!("{verb}: `{word}` is not a positive amount")),
    }
}

pub(crate) fn parse(line: &str) -> Result<Option<Command>, String> {
    let line = line.split('#').next().unwrap_or("").trim();
    let mut words = line.split_whitespace();
    let Some(verb) = words.next() else {
        return Ok(None);
    };
    let command = match verb.to_ascii_lowercase().as_str() {
        "teleport" => {
            let at = [
                number(words.next(), "x")?,
                number(words.next(), "y")?,
                number(words.next(), "z")?,
            ];
            let degrees = words
                .next()
                .map_or(Ok(0.0), |w| number(Some(w), "heading"))?;
            Command::Teleport { at, degrees }
        }
        "clock" => {
            let hours = number(words.next(), "hours")?;
            let minutes = number(words.next(), "minutes")?;
            if !(0.0..24.0).contains(&hours) || !(0.0..60.0).contains(&minutes) {
                return Err(format!(
                    "clock {hours} {minutes}: hours 0 to 23, minutes 0 to 59"
                ));
            }
            Command::Clock {
                hours: hours as u32,
                minutes: minutes as u32,
            }
        }
        "weather" => {
            let name = words.next().ok_or("weather: no name")?;
            if !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                return Err(format!("weather: `{name}` is not a name"));
            }
            Command::Weather(name.to_ascii_lowercase())
        }
        "wanted" => {
            let level = number(words.next(), "level")?;
            if !(0.0..=9.0).contains(&level) {
                return Err(format!("wanted {level}: 0 to 9"));
            }
            Command::Wanted(level as i32)
        }
        "god" => match words.next() {
            Some("on") => Command::God(true),
            Some("off") => Command::God(false),
            other => {
                return Err(format!(
                    "god: `{}` is not on or off",
                    other.unwrap_or("")
                ));
            }
        },
        "spawn" => {
            let model = words.next().ok_or("spawn: missing vehicle model")?;
            let vehicle =
                vehicle_by_model(model).ok_or_else(|| format!("unknown vehicle `{model}`"))?;
            Command::Spawn(vehicle)
        }
        "destination" => Command::Destination(match words.next() {
            Some("waypoint") => Destination::Waypoint,
            Some("airport") => Destination::Airport,
            Some("beach") => Destination::Beach,
            Some("downtown") => Destination::Downtown,
            Some("golf_island") => Destination::GolfIsland,
            _ => return Err("unknown destination".into()),
        }),
        "clear_wanted" => Command::ClearWanted,
        "never_wanted" => match words.next() {
            None => Command::NeverWantedToggle,
            Some("on") => Command::NeverWanted(true),
            Some("off") => Command::NeverWanted(false),
            other => {
                return Err(format!(
                    "never_wanted: `{}` is not on or off",
                    other.unwrap_or("")
                ));
            }
        },
        action @ ("add_cash" | "remove_cash") => {
            let amount = parse_cash_amount(action, words.next())?;
            if words.next().is_some() {
                return Err(format!("{action}: expected a single amount"));
            }
            if action == "add_cash" {
                Command::AddCash(amount)
            } else {
                Command::RemoveCash(amount)
            }
        }
        "save" => Command::Save,
        "repair" => Command::RepairVehicle,
        "heal" => Command::Heal,
        verb @ ("freeze" | "empty" | "hide_player") => {
            let switch = match verb {
                "freeze" => Switch::Freeze,
                "empty" => Switch::Empty,
                _ => Switch::HidePlayer,
            };
            Command::Hold(
                switch,
                match words.next() {
                    None => None,
                    Some("on") => Some(true),
                    Some("off") => Some(false),
                    Some(other) => return Err(format!("{verb}: `{other}` is not on or off")),
                },
            )
        }
        other => return Err(format!("`{other}` is not a command")),
    };
    Ok(Some(command))
}

fn menu_wanted_cap(never_wanted: bool, wanted_max: i32) -> i32 {
    if never_wanted { 0 } else { wanted_max }
}

fn destination_label(destination: Destination) -> &'static str {
    match destination {
        Destination::Waypoint => "waypoint",
        Destination::Airport => "Airport",
        Destination::Beach => "Beach",
        Destination::Downtown => "Downtown",
        Destination::GolfIsland => "Golf Island",
    }
}

fn destination_coords(destination: Destination) -> [f32; 3] {
    match destination {
        Destination::Waypoint => {
            unreachable!("waypoint has no fixed place; `waypoint_teleport` handles it")
        }
        Destination::Airport => [-2860.3, -273.3, 5.0],
        Destination::Beach => [2201.70, 1547.74, 2.58],
        Destination::Downtown => [-652.87, -182.82, 2.39],
        Destination::GolfIsland => [723.04, 2385.31, 6.41],
    }
}

pub(crate) fn format_spawn_payload(vehicle: &Vehicle, at: [f32; 3], heading: f32) -> String {
    format!("{:#x} {} {} {} {}", vehicle.key, at[0], at[1], at[2], heading)
}

pub(crate) fn parse_spawn_result(payload: &str) -> String {
    let trimmed = payload.trim();
    if trimmed == "ok" {
        String::from("Vehicle spawned")
    } else if let Some(err) = trimmed.strip_prefix("err:") {
        err.trim().to_owned()
    } else if trimmed.is_empty() {
        String::from("Vehicle spawn failed")
    } else {
        trimmed.to_owned()
    }
}

pub(crate) fn command_files(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.starts_with("cmd-") && n.ends_with(".txt"))
        .collect();
    names.sort();
    names
}

/// The mod menu's own settings, kept across runs in its folder.
const SETTINGS_FILE: &str = "vehicle-controls.txt";

fn saved_drive_in_menu(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join(SETTINGS_FILE)).is_ok_and(|text| drive_in_menu_in(&text))
}

fn drive_in_menu_in(text: &str) -> bool {
    text.lines().any(|line| {
        let mut words = line.split_whitespace();
        words.next() == Some("drive_in_menu") && words.next() == Some("on")
    })
}

pub(crate) struct Runtime {
    dir: PathBuf,
    noclip: Arc<NoclipShared>,
    story_saves: Arc<AtomicU64>,
    spawn_results: Arc<Mutex<VecDeque<String>>>,
    ready: u32,
    ticks: u32,
    frame: Option<u32>,
    queue: VecDeque<Command>,
    teleport: Option<Teleporting>,
    landing: Option<Landing>,
    seeking: Option<Seeking>,
    /// Damage is off for these until a while after a waypoint teleport.
    safe: Guarded,
    god: bool,
    infinite_stamina: bool,
    no_ragdoll: bool,
    player_speed: usize,
    jump_power: usize,
    hail: weather::hail::Effect,
    /// The vehicle the player is in is kept invincible; the last one set, to clear when this goes off.
    vehicle_god: bool,
    god_vehicle: Option<Ped>,
    vehicle_speed: usize,
    tuned_vehicle: Option<Ped>,
    vehicle_gravity: bool,
    gravity_vehicle: Option<Ped>,
    /// The player whose physics on-foot noclip froze.
    noclip_ped: Option<Ped>,
    /// The vehicle noclip flies.
    noclip_car: Option<Ped>,
    /// Each entity noclip released stays protected while it lands.
    noclip_guard: FallProtection,
    wanted_max: i32,
    never_wanted: bool,
    never_wanted_applied: bool,
    spawning: Option<Instant>,
    saving: Option<(u64, Instant)>,
    status: String,
    full_said: bool,
    hold: Hold,
    drive_in_menu: bool,
    progress: Progress,
    training: Training,
    /// Relationship object, value, the tick its grade is due, and whether a lock (not the
    /// player) asked for it.
    grade_due: Option<(usize, i32, u32, bool)>,
    /// Noclip's last vehicle, and when damage comes back after noclip ended.
    noclip_last_car: Option<Ped>,
    damage_back_at: Option<Instant>,
    /// Locked criminal score and condition per lead.
    profile_lock: [Option<(f32, i32)>; 2],
    relationship_lock: Option<i32>,
    training_lock: [Option<[training::Value; 3]>; 2],
}

impl Runtime {
    pub(crate) fn new(
        dir: PathBuf,
        noclip: Arc<NoclipShared>,
        story_saves: Arc<AtomicU64>,
        spawn_results: Arc<Mutex<VecDeque<String>>>,
    ) -> Self {
        if !dir.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(&dir);
            for name in command_files(&dir) {
                let _ = std::fs::remove_file(dir.join(name));
            }
        }
        let drive_in_menu = !dir.as_os_str().is_empty() && saved_drive_in_menu(&dir);
        Self {
            dir,
            noclip,
            story_saves,
            spawn_results,
            ready: 0,
            ticks: 0,
            frame: None,
            queue: VecDeque::new(),
            teleport: None,
            landing: None,
            seeking: None,
            safe: Guarded::default(),
            god: false,
            infinite_stamina: false,
            no_ragdoll: false,
            player_speed: DEFAULT_PLAYER_SPEED_INDEX,
            jump_power: 0,
            hail: weather::hail::Effect::default(),
            vehicle_god: false,
            god_vehicle: None,
            vehicle_speed: 0,
            tuned_vehicle: None,
            vehicle_gravity: true,
            gravity_vehicle: None,
            noclip_ped: None,
            noclip_car: None,
            noclip_guard: FallProtection::default(),
            wanted_max: DEFAULT_MAX_WANTED,
            never_wanted: false,
            never_wanted_applied: false,
            spawning: None,
            saving: None,
            status: String::new(),
            full_said: false,
            hold: Hold::default(),
            drive_in_menu,
            progress: Progress::default(),
            training: Training::default(),
            grade_due: None,
            noclip_last_car: None,
            damage_back_at: None,
            profile_lock: [None; 2],
            relationship_lock: None,
            training_lock: [None; 2],
        }
    }

    pub(crate) fn drive_in_menu(&self) -> bool {
        self.drive_in_menu
    }

    pub(crate) fn tick(
        &mut self,
        host: Host,
        frame: u32,
        ped_exists: bool,
        menu: &Mutex<MenuState>,
    ) {
        if self.frame == Some(frame) {
            return;
        }
        self.frame = Some(frame);
        let world = NativeWorld::new(host.natives());
        self.hail.tick(&world, ped_exists);
        self.tick_inner(Some(host), ped_exists, &world, Some(&world), menu);
    }

    fn tick_inner(
        &mut self,
        host: Option<Host>,
        ped_exists: bool,
        world: &dyn World,
        natives: Option<&NativeWorld>,
        menu: &Mutex<MenuState>,
    ) {
        self.save_drive_in_menu(menu, host);
        self.drain_spawn_results(host);

        if !ped_exists {
            self.noclip.set_noclip(false);
            if let Some(n) = natives {
                // No player yet, so none is asked for: the title may still be loading.
                self.noclip_tick([0, 0], world, n, host);
            }
            self.ready = 0;
            self.teleport = None;
            self.landing = None;
            self.seeking = None;
            self.safe.clear();
            self.spawning = None;
            self.never_wanted_applied = false;
            self.noclip_ped = None;
            self.noclip_car = None;
            self.noclip.set_noclip_on_foot(false);
            movement::update(None, 0, false, 1.0, 1.0);
            self.publish_state(menu, None, None, "", false);
            return;
        }

        self.ready += 1;
        self.ticks = self.ticks.wrapping_add(1);
        if self.ready < READY_TICKS {
            return;
        }

        if self.never_wanted && !self.never_wanted_applied {
            world.max_wanted_level(0);
            self.never_wanted_applied = true;
        }

        self.hold.tick(world);
        self.poll_save(host);
        self.poll_spawn_timeout(host);
        self.take_requests(menu, host);
        if self.ticks.is_multiple_of(POLL_TICKS) {
            self.take_files(host);
        }

        let moving = self.teleport.is_some() || self.landing.is_some() || self.seeking.is_some();
        if let Some(safe) = self.safe.take_expired(Instant::now(), moving) {
            let player = world.player();
            for entity in safe {
                if !(self.god && entity == player)
                    && !(self.vehicle_god && self.god_vehicle == Some(entity))
                    && !self.temporary_protection(entity)
                {
                    world.invincible(entity, false);
                }
            }
            log_info(host, "damage back on after teleport landing");
        }

        if let Some(landing) = self.landing.take() {
            self.landing = natives.and_then(|n| self.land(landing, world, n, host));
            self.publish_world(world, natives, menu, false);
            return;
        }
        if let Some(seeking) = self.seeking.take() {
            self.seeking = natives.and_then(|n| self.seek(seeking, world, n, host));
            self.publish_world(world, natives, menu, false);
            return;
        }

        match self.teleport.take() {
            Some(t) => self.teleport = self.follow(t, world, natives, host),
            None => {
                if self.spawning.is_none()
                    && let Some(command) = self.queue.pop_front()
                {
                    self.run(command, world, natives, host);
                }
            }
        }

        if self.god && self.ticks.is_multiple_of(GOD_TICKS) {
            world.invincible(world.player(), true);
        }
        if self.vehicle_god
            && self.ticks.is_multiple_of(VEHICLE_GOD_TICKS)
            && let Some(n) = natives
        {
            self.keep_vehicle_god(world, n);
        }
        if let (Some(h), Some(n)) = (host, natives) {
            self.progress_tick(h, n, menu);
        }
        let in_vehicle = natives.is_some_and(|n| {
            self.noclip_tick(n.player(), world, n, host);
            self.player_vehicle_tick(n, host)
        });
        self.damage_after_noclip(world, host);
        if self.never_wanted {
            self.keep_wanted_clear(world);
        }

        self.publish_world(world, natives, menu, in_vehicle);
        if self.ticks.is_multiple_of(STATUS_TICKS) {
            self.write_status(world);
        }
    }

    fn drain_spawn_results(&mut self, host: Option<Host>) -> bool {
        let drained: Vec<String> = {
            let mut results = self
                .spawn_results
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            results.drain(..).collect()
        };
        let had_any = !drained.is_empty();
        for payload in drained {
            self.spawning = None;
            let msg = parse_spawn_result(&payload);
            self.feedback(host, msg);
        }
        had_any
    }

    fn poll_spawn_timeout(&mut self, host: Option<Host>) {
        if let Some(since) = self.spawning
            && since.elapsed() >= SPAWN_TIMEOUT
        {
            self.spawning = None;
            self.feedback(host, "Vehicle spawn timed out");
        }
    }

    fn take_files(&mut self, host: Option<Host>) {
        if self.dir.as_os_str().is_empty() {
            return;
        }
        for name in command_files(&self.dir) {
            let path = self.dir.join(&name);
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            let _ = std::fs::remove_file(&path);
            for line in text.lines() {
                match parse(line) {
                    Ok(None) => {}
                    Ok(Some(command)) => self.enqueue(command, host),
                    Err(why) => {
                        log_warn(host, &format!("cmd file {name}: skipped line: {why}"));
                    }
                }
            }
        }
    }

    fn enqueue(&mut self, command: Command, host: Option<Host>) {
        if self.queue.len() >= QUEUE_MAX {
            if !std::mem::replace(&mut self.full_said, true) {
                log_warn(
                    host,
                    &format!("{QUEUE_MAX} commands queued; dropping further input"),
                );
            }
        } else {
            self.queue.push_back(command);
        }
    }

    fn take_requests(&mut self, menu: &Mutex<MenuState>, host: Option<Host>) {
        let requests = menu
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take_requests();
        for request in requests {
            let command = match request {
                Request::GodToggle => Command::GodToggle,
                Request::InfiniteStaminaToggle => Command::InfiniteStaminaToggle,
                Request::NoRagdollToggle => Command::NoRagdollToggle,
                Request::PlayerSpeedStep(delta) => Command::PlayerSpeedStep(delta),
                Request::JumpPowerStep(delta) => Command::JumpPowerStep(delta),
                Request::VehicleGodToggle => Command::VehicleGodToggle,
                Request::VehicleSpeedStep(delta) => Command::VehicleSpeedStep(delta),
                Request::VehicleBoost => Command::VehicleBoost,
                Request::VehicleGravityToggle => Command::VehicleGravityToggle,
                Request::ClearWanted => Command::ClearWanted,
                Request::NeverWantedToggle => Command::NeverWantedToggle,
                Request::ClockStep(delta) => Command::ClockStep(delta),
                Request::WeatherStep(delta) => Command::WeatherStep(delta),
                Request::WeatherIntervalStep(delta) => Command::WeatherIntervalStep(delta),
                Request::Teleport(destination) => Command::Destination(destination),
                Request::Spawn(vehicle) => Command::Spawn(vehicle),
                Request::AddCash(amount) => Command::AddCash(amount),
                Request::RemoveCash(amount) => Command::RemoveCash(amount),
                Request::DepositBank(amount) => Command::DepositBank(amount),
                Request::SetProfile { who, profile } => Command::SetProfile { who, profile },
                Request::SetRelationship(points) => Command::SetRelationship(points),
                Request::SetTraining { who, skill, level } => {
                    Command::SetTraining { who, skill, level }
                }
                Request::Lock(lock) => Command::Lock(lock),
                Request::RefillAmmo => Command::RefillAmmo,
                Request::Save => Command::Save,
                Request::RepairVehicle => Command::RepairVehicle,
                Request::Heal => Command::Heal,
                Request::Hold(switch) => Command::Hold(switch, None),
            };
            self.enqueue(command, host);
        }
    }

    fn shown_hold(&self) -> HoldStatus {
        HoldStatus {
            freeze: self.hold.frozen(),
            empty: self.hold.empty(),
            hidden: self.hold.hidden(),
        }
    }

    fn publish_world(
        &self,
        world: &dyn World,
        natives: Option<&NativeWorld>,
        menu: &Mutex<MenuState>,
        in_vehicle: bool,
    ) {
        let (hours, minutes) = world.clock();
        let clock = Some((hours.rem_euclid(24) as u32, minutes.rem_euclid(60) as u32));
        let weather = natives.and_then(NativeWorld::current_weather);
        self.publish_state(menu, clock, weather, &self.status, in_vehicle);
    }

    fn publish_state(
        &self,
        menu: &Mutex<MenuState>,
        clock: Option<(u32, u32)>,
        weather: Option<usize>,
        status: &str,
        in_vehicle: bool,
    ) {
        menu.lock()
            .unwrap_or_else(|e| e.into_inner())
            .publish(Published {
                god: self.god,
                infinite_stamina: self.infinite_stamina,
                no_ragdoll: self.no_ragdoll,
                player_speed: self.player_speed,
                jump_power: self.jump_power,
                vehicle_god: self.vehicle_god,
                vehicle_speed: self.vehicle_speed,
                vehicle_gravity: self.vehicle_gravity,
                in_vehicle,
                never_wanted: self.never_wanted,
                clock,
                weather,
                weather_settings: weather::random::settings(),
                status,
                hold: self.shown_hold(),
                progress: self.progress,
            });
    }

    fn run(
        &mut self,
        command: Command,
        world: &dyn World,
        natives: Option<&NativeWorld>,
        host: Option<Host>,
    ) {
        log_info(host, &format!("running {command:?}"));
        match command {
            Command::Teleport { at, degrees } => self.teleport(world, natives, at, degrees, host),
            Command::Destination(Destination::Waypoint) => match natives {
                Some(n) => self.waypoint_teleport(world, n, host),
                None => self.feedback(host, "Waypoint unavailable"),
            },
            Command::Destination(destination) => {
                let at = destination_coords(destination);
                match natives {
                    Some(n) => self.teleport_with_vehicle(
                        world,
                        n,
                        at,
                        Some(at[2]),
                        destination_label(destination),
                        host,
                    ),
                    None => self.teleport(world, natives, at, 0.0, host),
                }
            }
            Command::Clock { hours, minutes } => world.set_clock(hours, minutes),
            Command::ClockStep(delta) => {
                let (h, m) = world.clock();
                let next = (h + i64::from(delta)).rem_euclid(24) as u32;
                world.set_clock(next, m.rem_euclid(60) as u32);
                log_info(host, &format!("clock adjusted {h} -> {next}:{m:02}"));
            }
            Command::Weather(name) if name == "hail" || name == "am_hail" => {
                if weather::random::select_hail() {
                    self.feedback(host, "Weather Hail");
                } else {
                    self.feedback(host, "Weather controls unavailable");
                }
            }
            Command::Weather(name) => world.set_weather(hash(&name)),
            Command::WeatherStep(delta) => match weather::random::step_mode(delta) {
                Some(mode) => self.feedback(host, format!("Weather: {}", mode.label())),
                None => self.feedback(host, "Weather controls unavailable"),
            },
            Command::WeatherIntervalStep(delta) => {
                if let Some(hours) = weather::random::step_interval(delta) {
                    self.feedback(host, format!("Weather changes every {hours} in-game hours"));
                }
            }
            Command::Wanted(level) => {
                self.wanted_max = level;
                world.max_wanted_level(level);
            }
            Command::ClearWanted => self.clear_wanted(world, host),
            Command::NeverWanted(on) => self.set_never_wanted(on, world, host),
            Command::NeverWantedToggle => self.set_never_wanted(!self.never_wanted, world, host),
            Command::God(on) => {
                self.god = on;
                let player = world.player();
                world.invincible(player, on || self.temporary_protection(player));
            }
            Command::GodToggle => {
                self.god = !self.god;
                let player = world.player();
                world.invincible(player, self.god || self.temporary_protection(player));
                self.feedback(host, if self.god { "God mode on" } else { "God mode off" });
            }
            Command::InfiniteStaminaToggle => {
                self.infinite_stamina = !self.infinite_stamina;
                if self.infinite_stamina
                    && let Some(n) = natives
                {
                    let ped = n.player();
                    if ped[0] != 0 {
                        restore_stamina(n, ped);
                    }
                }
                self.feedback(
                    host,
                    if self.infinite_stamina {
                        "Infinite stamina on"
                    } else {
                        "Infinite stamina off"
                    },
                );
            }
            Command::NoRagdollToggle => {
                self.no_ragdoll = !self.no_ragdoll;
                if let Some(n) = natives {
                    let ped = n.player();
                    if ped[0] != 0 {
                        let can = !self.no_ragdoll && self.noclip_ped != Some(ped);
                        set_can_ragdoll(n, ped, can);
                    }
                }
                self.feedback(
                    host,
                    if self.no_ragdoll {
                        "No ragdoll on"
                    } else {
                        "No ragdoll off"
                    },
                );
            }
            Command::PlayerSpeedStep(delta) => {
                self.player_speed = cycle(self.player_speed, delta, PLAYER_SPEEDS.len());
                let (label, _) = PLAYER_SPEEDS[self.player_speed];
                self.feedback(host, format!("Move speed {label}"));
            }
            Command::JumpPowerStep(delta) => {
                self.jump_power = cycle(self.jump_power, delta, JUMP_POWERS.len());
                let (label, _) = JUMP_POWERS[self.jump_power];
                self.feedback(host, format!("Jump power {label}"));
            }
            Command::VehicleGodToggle => {
                self.vehicle_god = !self.vehicle_god;
                if self.vehicle_god {
                    if let Some(n) = natives {
                        self.keep_vehicle_god(world, n);
                    }
                    self.feedback(host, "Vehicle god mode on");
                } else {
                    if let Some(car) = self.god_vehicle.take() {
                        world.invincible(car, self.temporary_protection(car));
                    }
                    self.feedback(host, "Vehicle god mode off");
                }
            }
            Command::VehicleSpeedStep(delta) => {
                self.vehicle_speed = cycle(self.vehicle_speed, delta, VEHICLE_SPEEDS.len());
                let (label, mult) = VEHICLE_SPEEDS[self.vehicle_speed];
                if let Some(n) = natives {
                    self.apply_vehicle_speed(n, mult);
                }
                self.feedback(host, format!("Vehicle speed {label}"));
            }
            Command::VehicleBoost => {
                if let Some(n) = natives {
                    self.boost_vehicle(n, host);
                }
            }
            Command::VehicleGravityToggle => {
                self.vehicle_gravity = !self.vehicle_gravity;
                if let Some(n) = natives {
                    let car = n.vehicle_ped_is_using(n.player());
                    if self.vehicle_gravity {
                        if let Some(old) = self.gravity_vehicle.take() {
                            set_vehicle_gravity(n, old, true);
                        }
                        if car[0] != 0 {
                            set_vehicle_gravity(n, car, true);
                        }
                    } else if self.noclip_car.is_none() && car[0] != 0 {
                        set_vehicle_gravity(n, car, false);
                        self.gravity_vehicle = Some(car);
                    }
                }
                self.feedback(
                    host,
                    if self.vehicle_gravity {
                        "Vehicle gravity on"
                    } else {
                        "Vehicle gravity off"
                    },
                );
            }
            Command::Spawn(vehicle) => {
                let Some(n) = natives else {
                    self.feedback(host, "Vehicle spawn point unavailable");
                    return;
                };
                let Some(h) = host else {
                    self.feedback(host, "Vehicle spawn unavailable");
                    return;
                };
                match n.spawn_position(vehicle) {
                    Ok((at, heading)) => {
                        let payload = format_spawn_payload(vehicle, at, heading);
                        self.spawning = Some(Instant::now());
                        self.feedback(host, format!("Spawning {}...", vehicle.name));
                        if !h.events().emit("pengvin:spawn_vehicle", &payload, 0) {
                            self.spawning = None;
                            if !self.drain_spawn_results(host) {
                                self.feedback(host, "Vehicle spawn unavailable");
                            }
                        }
                    }
                    Err(why) => self.feedback(host, why),
                }
            }
            Command::AddCash(amount) | Command::RemoveCash(amount) => {
                let apply = if matches!(command, Command::AddCash(_)) {
                    wallet::add
                } else {
                    wallet::remove
                };
                let result = host
                    .ok_or("Wallet unavailable")
                    .and_then(|h| apply(h, amount));
                match result {
                    Ok((before, after)) if after > before => {
                        self.feedback(host, format!("Added ${} cash", after - before))
                    }
                    Ok((before, after)) => {
                        self.feedback(host, format!("Removed ${} cash", before - after))
                    }
                    Err(why) => self.feedback(host, why),
                }
            }
            Command::DepositBank(amount) => {
                match host.ok_or("Bank unavailable").and_then(|h| wallet::deposit(h, amount)) {
                    Ok((paid, asked)) if paid < asked => self.feedback(
                        host,
                        format!("Deposited ${paid}; that's all BuckMe holds for now"),
                    ),
                    Ok((paid, _)) => self.feedback(host, format!("Deposited ${paid} to the bank")),
                    Err(why) => self.feedback(host, why),
                }
            }
            Command::SetProfile { who, profile } => {
                let Some(n) = natives else {
                    return self.feedback(host, "Criminal profile unavailable");
                };
                match character::set_profile(n, who, profile) {
                    Ok(()) => {
                        self.progress.profile[who] = Some(profile);
                        if self.profile_lock[who].is_some()
                            && let Some(now) = character::temperament(n, who)
                        {
                            self.profile_lock[who] = Some(now);
                        }
                        self.feedback(host, format!("{} is now {}", LEADS[who], PROFILES[profile]));
                    }
                    Err(why) => self.feedback(host, why),
                }
            }
            Command::SetRelationship(points) => {
                let (Some(h), Some(n)) = (host, natives) else {
                    return self.feedback(host, "Relationship unavailable");
                };
                match character::set_relationship(h, n, points) {
                    Ok(object) => {
                        let due = self.ticks.wrapping_add(GRADE_TICKS);
                        self.grade_due = Some((object, points, due, false));
                        if self.relationship_lock.is_some() {
                            self.relationship_lock = Some(points.clamp(0, 100));
                        }
                    }
                    Err(why) => self.feedback(host, why),
                }
            }
            Command::SetTraining { who, skill, level } => {
                let (Some(h), Some(n)) = (host, natives) else {
                    return self.feedback(host, "Training levels unavailable");
                };
                match self.training.set_level(h, n, who, skill, level) {
                    Ok(()) => {
                        self.progress.training[who][skill] = Some(level);
                        if let Some(lock) = self.training_lock[who].as_mut()
                            && let Some(now) = self.training.values(h, who)
                        {
                            lock[skill] = now[skill];
                        }
                        self.feedback(
                            host,
                            format!("{} {} level {}", LEADS[who], SKILLS[skill], level + 1),
                        );
                    }
                    Err(why) => self.feedback(host, why),
                }
            }
            Command::Lock(lock) => {
                let (Some(h), Some(n)) = (host, natives) else {
                    return self.feedback(host, "Locks unavailable");
                };
                self.toggle_lock(lock, h, n);
            }
            Command::RefillAmmo => match natives.map(character::refill_ammo) {
                Some(Ok(())) => self.feedback(host, "Ammo refilled"),
                Some(Err(why)) => self.feedback(host, why),
                None => self.feedback(host, "Ammo refill unavailable"),
            },
            Command::RepairVehicle => {
                if let Some(n) = natives {
                    self.repair_vehicle(n, host);
                }
            }
            Command::Heal => {
                if let Some(n) = natives {
                    self.heal(n, host);
                }
            }
            Command::Save => {
                if let Some(n) = natives {
                    self.request_save(n, host);
                }
            }
            Command::Hold(switch, on) => {
                let (now, set, name): (bool, fn(&mut Hold, bool), &str) = match switch {
                    Switch::Freeze => (self.hold.frozen(), Hold::set_frozen, "Freeze world"),
                    Switch::Empty => (self.hold.empty(), Hold::set_empty, "Empty streets"),
                    Switch::HidePlayer => (self.hold.hidden(), Hold::set_hidden, "Hide player"),
                };
                let on = on.unwrap_or(!now);
                set(&mut self.hold, on);
                self.feedback(host, format!("{name}: {}", if on { "On" } else { "Off" }));
            }
        }
    }

    /// Noclip's script-tick half: on foot, the noclip worker moves the figure directly (avoiding
    /// `SET_ENTITY_COORDS_NO_OFFSET` deadlocks) while this freezes physics and grants
    /// invincibility; in a vehicle, gravity and collision go off (physics kept) and velocity and a
    /// level rotation are driven directly. Released entities stay protected while they land.
    /// `ped` is zero without a player.
    fn noclip_tick(&mut self, ped: [u64; 2], world: &dyn World, n: &NativeWorld, host: Option<Host>) {
        let (god, vehicle_god, god_vehicle) = (self.god, self.vehicle_god, self.god_vehicle);
        let (noclip_ped, noclip_car) = (self.noclip_ped, self.noclip_car);
        let safe = &self.safe;
        self.noclip_guard.expire(Instant::now(), |entity| {
            let keep_ped = god && entity == ped;
            let keep_car = vehicle_god && god_vehicle == Some(entity);
            let flying = noclip_ped == Some(entity) || noclip_car == Some(entity);
            if !keep_ped && !keep_car && !flying && !safe.contains(entity) {
                world.invincible(entity, false);
            }
        });
        let on = self.noclip.noclip_on();
        if !on && self.noclip_car.is_none() && self.noclip_ped.is_none() {
            return;
        }
        let shared = Arc::clone(&self.noclip);
        let release_ped = |old: Ped, restore_ragdoll: bool, guard: &mut FallProtection| {
            shared.set_noclip_on_foot(false);
            set_collision(n, old, true);
            n.call_void(H_SET_ENTITY_HAS_GRAVITY, &[old[0], old[1], 1]);
            set_can_ragdoll(n, old, restore_ragdoll);
            stop_moving(n, old);
            world.freeze(old, false);
            guard.protect(old, Instant::now());
            log_info(host, "noclip released the player");
        };
        let release_car = |old: Ped, restore_gravity: bool, guard: &mut FallProtection| {
            set_collision(n, old, true);
            set_vehicle_gravity(n, old, restore_gravity);
            stop_moving(n, old);
            stop_turning(n, old);
            guard.protect(old, Instant::now());
            log_info(host, "noclip released vehicle");
        };
        if !on || ped[0] == 0 {
            shared.set_noclip_on_foot(false);
            if let Some(old) = self.noclip_ped.take() {
                release_ped(old, !self.no_ragdoll, &mut self.noclip_guard);
            }
            if let Some(old) = self.noclip_car.take() {
                release_car(old, self.vehicle_gravity, &mut self.noclip_guard);
            }
            return;
        }
        let car = n.vehicle_ped_is_using(ped);
        let facing = shared.noclip_facing();
        let input = shared.noclip_input();
        let heading = noclip_heading(facing);

        if car[0] != 0 {
            shared.set_noclip_on_foot(false);
            if let Some(old) = self.noclip_ped.take() {
                release_ped(old, !self.no_ragdoll, &mut self.noclip_guard);
            }
            if let Some(old) = self.noclip_car
                && old != car
            {
                release_car(old, self.vehicle_gravity, &mut self.noclip_guard);
                self.noclip_car = None;
            }
            if self.noclip_car.is_none() {
                world.invincible(car, true);
                set_vehicle_gravity(n, car, false);
                set_collision(n, car, false);
                stop_turning(n, car);
                self.noclip_car = Some(car);
                log_info(host, "noclip flying vehicle");
            }
            // A velocity each tick, not a place: the title's physics move the vehicle, so it bumps
            // off what it meets instead of being put inside it.
            let v = shared.noclip_motion(input, facing, NOCLIP_VEHICLE);
            let xy = f32_cell(v[0]) | (f32_cell(v[1]) << 32);
            stop_turning(n, car);
            // Pitch and roll level, yaw (radians) to the camera.
            n.call_void(
                H_SET_ENTITY_ROTATION,
                &[car[0], car[1], 0, f32_cell(heading), 2, 1],
            );
            n.call_void(H_SET_ENTITY_VELOCITY, &[car[0], car[1], xy, f32_cell(v[2])]);
        } else {
            if let Some(old) = self.noclip_car.take() {
                release_car(old, self.vehicle_gravity, &mut self.noclip_guard);
            }
            if self.noclip_ped != Some(ped) {
                if let Some(old) = self.noclip_ped.take() {
                    release_ped(old, !self.no_ragdoll, &mut self.noclip_guard);
                }
                world.invincible(ped, true);
                world.freeze(ped, true);
                set_can_ragdoll(n, ped, false);
                n.call_void(H_SET_ENTITY_HAS_GRAVITY, &[ped[0], ped[1], 0]);
                set_collision(n, ped, false);
                self.noclip_ped = Some(ped);
                log_info(host, "noclip on foot");
            }
            shared.set_noclip_on_foot(true);
            stop_moving(n, ped);
            if self.ticks.is_multiple_of(15) {
                set_can_ragdoll(n, ped, false);
            }
        }
    }

    fn player_vehicle_tick(&mut self, n: &NativeWorld, host: Option<Host>) -> bool {
        let ped = n.player();
        let mem = host.map(|h| h.memory());
        let base = host.map_or(0, |h| h.title_base());
        if ped[0] == 0 {
            movement::update(mem.as_ref(), base, false, 1.0, 1.0);
            return false;
        }
        if self.infinite_stamina && self.ticks.is_multiple_of(10) {
            restore_stamina(n, ped);
        }
        if self.no_ragdoll && self.ticks.is_multiple_of(15) {
            set_can_ragdoll(n, ped, false);
        }
        let car = n.vehicle_ped_is_using(ped);
        let free = !self.noclip.noclip_on()
            && self.teleport.is_none()
            && self.landing.is_none()
            && self.seeking.is_none();
        let in_vehicle = free && car[0] != 0;
        let active = free && !in_vehicle;
        let jumping = active
            && self.jump_power > 0
            && n.call::<1>(H_IS_PED_JUMPING, &ped)
                .is_some_and(|r| r[0] & 0xFF != 0);
        movement::update(
            mem.as_ref(),
            base,
            active,
            PLAYER_SPEEDS[self.player_speed].1,
            if jumping {
                JUMP_POWERS[self.jump_power].1
            } else {
                1.0
            },
        );
        if self.vehicle_speed > 0 && self.ticks.is_multiple_of(15) {
            let (_, mult) = VEHICLE_SPEEDS[self.vehicle_speed];
            self.apply_vehicle_speed(n, mult);
        }
        if !self.vehicle_gravity
            && self.noclip_car.is_none()
            && self.ticks.is_multiple_of(15)
            && car[0] != 0
        {
            if let Some(old) = self.gravity_vehicle.replace(car)
                && old != car
            {
                set_vehicle_gravity(n, old, true);
            }
            set_vehicle_gravity(n, car, false);
        }
        in_vehicle
    }

    fn apply_vehicle_speed(&mut self, n: &NativeWorld, mult: f32) {
        let ped = n.player();
        if ped[0] == 0 {
            return;
        }
        let apply = |car: Ped, power: f32, top_pct: f32| {
            n.call_void(
                H_SET_VEHICLE_CHEAT_POWER_INCREASE,
                &[car[0], car[1], f32_cell(power)],
            );
            n.call_void(H_MODIFY_VEHICLE_TOP_SPEED, &[car[0], car[1], f32_cell(top_pct)]);
        };
        let car = n.vehicle_ped_is_using(ped);
        if car[0] == 0 {
            if self.vehicle_speed == 0
                && let Some(old) = self.tuned_vehicle.take()
            {
                apply(old, 1.0, 0.0);
            }
            return;
        }
        if let Some(old) = self.tuned_vehicle
            && old != car
        {
            apply(old, 1.0, 0.0);
        }
        apply(car, mult, (mult - 1.0) * 100.0);
        self.tuned_vehicle = (self.vehicle_speed > 0).then_some(car);
    }

    fn boost_vehicle(&mut self, n: &NativeWorld, host: Option<Host>) {
        let ped = n.player();
        if ped[0] == 0 {
            self.feedback(host, "Player unavailable");
            return;
        }
        let car = n.vehicle_ped_is_using(ped);
        if car[0] == 0 {
            self.feedback(host, "Get in a vehicle first");
            return;
        }
        let speed = n
            .call::<1>(H_GET_ENTITY_SPEED, &car)
            .map_or(f32::NAN, |r| f32::from_bits(r[0] as u32));
        let next = if speed.is_finite() {
            (speed + 25.0).min(120.0)
        } else {
            35.0
        };
        n.call_void(
            H_SET_VEHICLE_FORWARD_SPEED,
            &[car[0], car[1], f32_cell(next), 0],
        );
        self.feedback(host, "Speed boost!");
    }

    fn keep_vehicle_god(&mut self, world: &dyn World, n: &NativeWorld) {
        let ped = n.player();
        if ped == [0, 0] {
            return;
        }
        let car = n.vehicle_ped_is_using(ped);
        if car[0] == 0 {
            return;
        }
        if let Some(old) = self.god_vehicle.replace(car)
            && old != car
        {
            world.invincible(old, self.temporary_protection(old));
        }
        world.invincible(car, true);
    }

    fn repair_vehicle(&mut self, n: &NativeWorld, host: Option<Host>) {
        let ped = n.player();
        if ped == [0, 0] {
            self.feedback(host, "Player unavailable");
            return;
        }
        let car = n.vehicle_ped_is_using(ped);
        if car[0] == 0 {
            self.feedback(host, "Get in a vehicle first");
            return;
        }
        let getters = [
            H_GET_VEHICLE_ENGINE_HEALTH,
            H_GET_VEHICLE_BODY_HEALTH,
            H_GET_VEHICLE_PETROL_TANK_HEALTH,
        ];
        let read_condition = || {
            getters.map(|native| {
                n.call::<1>(native, &car)
                    .map_or(0.0, |r| f32::from_bits(r[0] as u32))
            })
        };
        let read_headlights = || {
            [H_GET_LEFT_HEADLIGHT_DAMAGED, H_GET_RIGHT_HEADLIGHT_DAMAGED]
                .map(|native| n.call::<1>(native, &car).is_some_and(|r| r[0] & 0xFF != 0))
        };

        let condition_before = read_condition();
        let headlights_before = read_headlights();
        n.call_void(H_SET_VEHICLE_FIXED, &car);
        const FULL_CONDITION: f32 = 1_000.0;
        for native in [
            H_SET_VEHICLE_ENGINE_HEALTH,
            H_SET_VEHICLE_BODY_HEALTH,
            H_SET_VEHICLE_PETROL_TANK_HEALTH,
        ] {
            n.call_void(
                native,
                &[car[0], car[1], u64::from(FULL_CONDITION.to_bits())],
            );
        }
        let condition_after = read_condition();
        let headlights_after = read_headlights();
        log_info(
            host,
            &format!(
                "vehicle repair: before={condition_before:?}/{headlights_before:?} after={condition_after:?}/{headlights_after:?}"
            ),
        );
        let complete = condition_after
            .iter()
            .all(|&health| health >= FULL_CONDITION)
            && headlights_after == [false, false];
        self.feedback(
            host,
            if complete {
                "Vehicle repaired"
            } else {
                "Vehicle repair incomplete"
            },
        );
    }

    fn heal(&mut self, n: &NativeWorld, host: Option<Host>) {
        let ped = n.player();
        if ped == [0, 0] {
            self.feedback(host, "Player unavailable");
            return;
        }
        let before = n
            .call::<1>(H_GET_ENTITY_HEALTH, &ped)
            .map_or(0, |r| r[0] as i32);
        let maximum = n
            .call::<1>(H_GET_ENTITY_MAX_HEALTH, &[ped[0], ped[1], 0])
            .map_or(0, |r| r[0] as i32);
        if before <= 0 || maximum <= 0 {
            self.feedback(host, "Health unavailable");
            return;
        }
        if before < maximum {
            n.call_void(
                H_SET_ENTITY_HEALTH,
                &[ped[0], ped[1], maximum as u64, 0, 0, 0, 0],
            );
        }
        let after = n
            .call::<1>(H_GET_ENTITY_HEALTH, &ped)
            .map_or(0, |r| r[0] as i32);
        log_info(
            host,
            &format!("player health: before={before} after={after} max={maximum}"),
        );
        self.feedback(
            host,
            if after >= maximum {
                "Health full"
            } else {
                "Heal unconfirmed"
            },
        );
    }

    fn clear_wanted(&mut self, world: &dyn World, host: Option<Host>) {
        if world.player() == [0, 0] {
            self.feedback(host, "Player unavailable");
            return;
        }
        let before = world.wanted_level();
        world.clear_wanted_level();
        let after = world.wanted_level();
        log_info(host, &format!("wanted level: before={before} after={after}"));
        self.feedback(
            host,
            match (before, after) {
                (0, 0) => "No active wanted level",
                (_, 0) => "Wanted level cleared",
                _ => "Wanted clear unconfirmed",
            },
        );
    }

    fn set_never_wanted(&mut self, on: bool, world: &dyn World, host: Option<Host>) {
        self.never_wanted = on;
        self.never_wanted_applied = on;
        world.max_wanted_level(menu_wanted_cap(on, self.wanted_max));
        if on {
            self.keep_wanted_clear(world);
        }
        self.feedback(
            host,
            if on {
                "Never wanted on"
            } else {
                "Never wanted off"
            },
        );
    }

    fn keep_wanted_clear(&self, world: &dyn World) {
        if world.wanted_level() != 0 {
            world.clear_wanted_level();
        }
    }

    fn request_save(&mut self, n: &NativeWorld, host: Option<Host>) {
        if self.saving.is_some() {
            self.feedback(host, "Save already requested");
            return;
        }
        let enabled = n
            .call::<1>(H_AUTOSAVE_ENABLED, &[])
            .is_some_and(|r| r[0] & 0xFF != 0);
        log_info(host, &format!("title autosave setting enabled={enabled}"));
        let before = self.story_saves.load(Ordering::Acquire);
        let accepted = n
            .call::<1>(H_REQUEST_SCRIPT_SAVE, &[])
            .is_some_and(|r| r[0] & 0xFF != 0);
        if accepted {
            self.saving = Some((before, Instant::now()));
            self.feedback(host, "Save requested...");
        } else {
            self.feedback(host, "Save unavailable right now");
        }
    }

    fn poll_save(&mut self, host: Option<Host>) {
        let Some((before, since)) = self.saving else {
            return;
        };
        if self.story_saves.load(Ordering::Acquire) != before {
            self.saving = None;
            self.feedback(host, "Story save written");
        } else if since.elapsed() >= SAVE_TIMEOUT {
            self.saving = None;
            self.feedback(host, "Save write unconfirmed");
        }
    }

    /// Reads the Character submenu's values while it is open, and finishes a relationship change.
    fn progress_tick(&mut self, host: Host, n: &NativeWorld, menu: &Mutex<MenuState>) {
        if let Some((object, points, due, quiet)) = self.grade_due
            && self.ticks.wrapping_sub(due) < u32::MAX / 2
        {
            self.grade_due = None;
            let graded = character::set_relationship_grade(host, n, object, points);
            let now = character::relationship(n);
            if quiet {
                if !graded {
                    log_warn(Some(host), "relationship lock: grade not applied");
                }
            } else if graded && now == Some(points) {
                self.feedback(Some(host), format!("Relationship set to {points}"));
            } else {
                let now = now.map_or_else(|| "--".into(), |v| v.to_string());
                self.feedback(Some(host), format!("Relationship stayed at {now}"));
            }
        }
        let open = menu.lock().unwrap_or_else(|e| e.into_inner()).character_open();
        let training_locked = self.training_lock.iter().any(Option::is_some);
        if open || training_locked {
            self.training.tick(host, n);
        }
        if self.ticks.is_multiple_of(LOCK_TICKS) {
            self.keep_locks(host, n);
        }
        if !open {
            return;
        }
        if self.ticks.is_multiple_of(PROGRESS_TICKS) {
            self.progress = Progress {
                profile: [character::profile(n, 0), character::profile(n, 1)],
                relationship: character::relationship(n),
                training: self.training.levels(host),
                locks: self.lock_flags(),
            };
        }
    }

    fn toggle_lock(&mut self, lock: Lock, host: Host, n: &NativeWorld) {
        let (was, what) = match lock {
            Lock::Profile(who) => {
                let was = self.profile_lock[who].take().is_some();
                if !was {
                    self.profile_lock[who] = character::temperament(n, who);
                }
                (was, format!("{}'s profile", LEADS[who]))
            }
            Lock::Relationship => {
                let was = self.relationship_lock.take().is_some();
                if !was {
                    self.relationship_lock = self
                        .grade_due
                        .map(|(_, points, ..)| points)
                        .or_else(|| character::relationship(n));
                }
                (was, "Relationship".into())
            }
            Lock::Training(who) => {
                let was = self.training_lock[who].take().is_some();
                if !was {
                    self.training.tick(host, n);
                    self.training_lock[who] = self.training.values(host, who);
                }
                (was, format!("{}'s training", LEADS[who]))
            }
        };
        self.progress.locks = self.lock_flags();
        let status = if was {
            format!("{what} unlocked")
        } else if self.progress.locks.get(lock) {
            format!("{what} locked")
        } else if matches!(lock, Lock::Training(_)) {
            "Training levels not found yet, try again in a moment".into()
        } else {
            format!("{what} unavailable right now")
        };
        self.feedback(Some(host), status);
    }

    fn lock_flags(&self) -> Locks {
        Locks {
            profile: self.profile_lock.map(|l| l.is_some()),
            relationship: self.relationship_lock.is_some(),
            training: self.training_lock.map(|l| l.is_some()),
        }
    }

    /// Damage comes back `NOCLIP_GUARD_TIME` after noclip ends, even when the player's handle
    /// changed; God mode, Vehicle god mode and a later teleport's protection keep it off.
    fn damage_after_noclip(&mut self, world: &dyn World, host: Option<Host>) {
        let flying = self.noclip.noclip_on() || self.noclip_ped.is_some() || self.noclip_car.is_some();
        if let Some(car) = self.noclip_car {
            self.noclip_last_car = Some(car);
        }
        if flying {
            self.damage_back_at = Some(Instant::now() + NOCLIP_GUARD_TIME);
            return;
        }
        if self.damage_back_at.is_none_or(|at| Instant::now() < at) {
            return;
        }
        self.damage_back_at = None;
        let player = world.player();
        if !self.god && !self.temporary_protection(player) {
            world.invincible(player, false);
        }
        if let Some(car) = self.noclip_last_car.take()
            && !(self.vehicle_god && self.god_vehicle == Some(car))
            && !self.temporary_protection(car)
        {
            world.invincible(car, false);
        }
        log_info(host, "damage back on after noclip");
    }

    /// Puts back what the title moved under a lock.
    fn keep_locks(&mut self, host: Host, n: &NativeWorld) {
        for who in 0..2 {
            if let Some((score, condition)) = self.profile_lock[who]
                && character::restore_temperament(n, who, score, condition)
            {
                log_info(Some(host), &format!("{} profile moved while locked: put back", LEADS[who]));
            }
        }
        if let Some(points) = self.relationship_lock
            && self.grade_due.is_none()
            && character::relationship(n).is_some_and(|now| now != points)
            && let Ok(object) = character::set_relationship(host, n, points)
        {
            self.grade_due = Some((object, points, self.ticks.wrapping_add(GRADE_TICKS), true));
            log_info(Some(host), "relationship moved while locked: put back");
        }
        for who in 0..2 {
            let (Some(locked), Some(now)) = (self.training_lock[who], self.training.values(host, who))
            else {
                continue;
            };
            for skill in 0..3 {
                if now[skill] != locked[skill]
                    && self.training.set_value(host, n, who, skill, locked[skill]).is_ok()
                {
                    log_info(Some(host), &format!("{} training moved while locked: put back", LEADS[who]));
                }
            }
        }
    }

    fn feedback(&mut self, host: Option<Host>, status: impl Into<String>) {
        self.status = status.into();
        log_info(host, &format!("result: {}", self.status));
    }

    fn teleport(
        &mut self,
        world: &dyn World,
        natives: Option<&NativeWorld>,
        at: [f32; 3],
        degrees: f32,
        host: Option<Host>,
    ) {
        // A figure noclip puts every step would fight the teleport.
        self.noclip.set_noclip(false);
        if let Some(n) = natives {
            self.noclip_tick(n.player(), world, n, host);
        }
        world.start_teleport(at, degrees.to_radians());
        self.teleport = Some(Teleporting::new(at));
        self.feedback(host, "Teleporting...");
    }

    fn waypoint_teleport(&mut self, world: &dyn World, n: &NativeWorld, host: Option<Host>) {
        let active = n
            .call::<1>(H_IS_WAYPOINT_ACTIVE, &[])
            .is_some_and(|r| r[0] & 0xFF != 0);
        if !active {
            self.feedback(host, "No waypoint set");
            return;
        }
        let Some(r) = n.call::<2>(H_GET_WAYPOINT_COORDS, &[]) else {
            self.feedback(host, "Waypoint unavailable");
            return;
        };
        let (x, y, z) = (
            f32::from_bits(r[0] as u32),
            f32::from_bits((r[0] >> 32) as u32),
            f32::from_bits(r[1] as u32),
        );
        if !x.is_finite() || !y.is_finite() {
            self.feedback(host, "Waypoint unreadable");
            return;
        }
        self.teleport_with_vehicle(world, n, [x, y, z], None, "waypoint", host);
    }

    fn teleport_with_vehicle(
        &mut self,
        world: &dyn World,
        n: &NativeWorld,
        at: [f32; 3],
        fallback_z: Option<f32>,
        label: &'static str,
        host: Option<Host>,
    ) {
        // A figure noclip puts every step would fight the teleport.
        self.noclip.set_noclip(false);
        self.noclip_tick(n.player(), world, n, host);
        let ped = world.player();
        if ped == [0, 0] {
            self.feedback(host, "Player unavailable");
            return;
        }
        let vehicle = n.vehicle_ped_is_using(ped);
        // A vehicle carries everyone in it.
        let moved = if vehicle != [0, 0] { vehicle } else { ped };
        // Setting coordinates from the tick can hang the title, and a far jump into unstreamed
        // world made it stop running scripts. On foot, the engine's teleport streams the
        // destination in and puts the player down at the height it is given. A waypoint has no
        // known ground: `seek` looks for it before the player moves, so they are not seen in the air.
        if moved == ped {
            match fallback_z {
                Some(z) => self.teleport(world, Some(n), [at[0], at[1], z], 0.0, host),
                None => {
                    world.request_collision(at);
                    let home = world.coords(ped);
                    self.seeking = Some(Seeking { at, since: 0, home });
                    self.feedback(host, "Finding the ground...");
                }
            }
            return;
        }
        // Damage stays off from now until 10 s after the landing, which sets the real end.
        for entity in [ped, moved] {
            world.invincible(entity, true);
            self.guard(entity);
        }
        let to = [at[0], at[1], waypoint_aim(at[2])];
        n.place(moved, to);
        world.freeze(moved, true);
        log_info(
            host,
            &format!(
                "teleporting to {label} target={at:?} aim={to:?} vehicle={}",
                moved != ped
            ),
        );
        self.landing = Some(Landing {
            moved,
            x: at[0],
            y: at[1],
            fallback_z,
            label,
            since: 0,
            collision_ticks: 0,
        });
        self.feedback(host, "Finding the ground...");
    }

    fn land(
        &mut self,
        mut l: Landing,
        world: &dyn World,
        n: &NativeWorld,
        host: Option<Host>,
    ) -> Option<Landing> {
        l.since += 1;
        world.request_collision([l.x, l.y, 0.0]);
        let loaded = world.collision_loaded();
        if loaded {
            l.collision_ticks += 1;
        }
        let ground = loaded.then(|| n.ground_z(l.x, l.y)).flatten();
        let water = n.water_z(l.x, l.y);
        let ready = ground.is_some()
            || (water.is_some() && l.collision_ticks >= WATER_SETTLE_TICKS)
            || l.since >= LANDING_TICKS;
        if !ready {
            return Some(l);
        }
        match landing_surface(ground, water) {
            Some(surface @ Surface::Ground(z)) => {
                n.place(l.moved, [l.x, l.y, surface.z()]);
                log_info(
                    host,
                    &format!("landed at {} on ground z={z:.2} in {} ticks", l.label, l.since),
                );
                self.feedback(host, format!("Teleported to {}", l.label));
            }
            Some(surface @ Surface::Water(z)) => {
                n.place(l.moved, [l.x, l.y, surface.z()]);
                log_info(
                    host,
                    &format!(
                        "landed at {} on water z={z:.2} (ground={ground:?}) in {} ticks",
                        l.label, l.since
                    ),
                );
                self.feedback(host, format!("Teleported to {} (water)", l.label));
            }
            None => {
                if let Some(z) = l.fallback_z {
                    n.place(l.moved, [l.x, l.y, fallback_place(z)]);
                    log_info(
                        host,
                        &format!(
                            "landed at {} on fallback z={z:.2} in {} ticks",
                            l.label, l.since
                        ),
                    );
                    self.feedback(host, format!("Teleported to {}", l.label));
                } else {
                    log_warn(
                        host,
                        &format!("no ground or water found for {} after {} ticks", l.label, l.since),
                    );
                    self.feedback(host, "Destination ground not found; dropped");
                }
            }
        }
        world.freeze(l.moved, false);
        self.safe.landed(Instant::now());
        None
    }

    /// A waypoint on foot: teleports straight onto its ground once that is known, or, if the
    /// ground does not load from afar, above the waypoint, for `follow` to look again once there.
    fn seek(
        &mut self,
        mut s: Seeking,
        world: &dyn World,
        n: &NativeWorld,
        host: Option<Host>,
    ) -> Option<Seeking> {
        s.since += 1;
        if s.since.is_multiple_of(SEEK_REQUEST_TICKS) {
            world.request_collision(s.at);
        }
        let [x, y, _] = s.at;
        let Some(surface) =
            probe_surface(n.ground_z(x, y), || n.water_z(x, y), s.since, SEEK_TICKS)
        else {
            return Some(s);
        };
        let (z, find_ground) = seek_aim(surface, s.at[2]);
        let find_ground = find_ground.then_some(Ladder {
            step: 0,
            waypoint_z: s.at[2],
        });
        log_info(
            host,
            &format!(
                "waypoint at={:?} surface={surface:?} after {} ticks: teleporting to z={z:.2}{}",
                s.at,
                s.since,
                if find_ground.is_some() { ", above it" } else { "" }
            ),
        );
        let home = find_ground.is_some().then_some(s.home);
        self.teleport_guarded(world, Some(n), [x, y, z], find_ground, home, host);
        None
    }

    /// A waypoint teleport: damage off from now until a while after it ends.
    fn teleport_guarded(
        &mut self,
        world: &dyn World,
        natives: Option<&NativeWorld>,
        at: [f32; 3],
        find_ground: Option<Ladder>,
        home: Option<[f32; 3]>,
        host: Option<Host>,
    ) {
        let ped = world.player();
        world.invincible(ped, true);
        self.guard(ped);
        self.teleport(world, natives, at, 0.0, host);
        if let Some(t) = self.teleport.as_mut() {
            t.find_ground = find_ground;
            t.guarded = true;
            t.home = home;
        }
    }

    /// Keeps damage off for `entity`, adding to what is already guarded.
    fn guard(&mut self, entity: Ped) {
        self.safe.guard(entity, Instant::now());
    }

    fn temporary_protection(&self, entity: Ped) -> bool {
        self.noclip_ped == Some(entity)
            || self.noclip_car == Some(entity)
            || self.noclip_guard.contains(entity)
            || self.safe.contains(entity)
    }

    fn follow(
        &mut self,
        mut t: Teleporting,
        world: &dyn World,
        natives: Option<&NativeWorld>,
        host: Option<Host>,
    ) -> Option<Teleporting> {
        t.since += 1;
        if world.teleport_active() {
            t.begun = true;
        } else if t.begun {
            let at = world.coords(world.player());
            if let Some(ladder) = t.find_ground
                && let Some(n) = natives
            {
                let ped = world.player();
                t.probing += 1;
                if t.probing == 1 {
                    // Held still while the collision streams in around it.
                    world.freeze(ped, true);
                }
                world.request_collision(t.to);
                let [x, y, _] = t.to;
                let ticks = hold(ladder.waypoint_z, ladder.step).map_or(0, |h| h.1);
                let surface = match n.ground_z(x, y) {
                    Some(ground) => landing_surface(Some(ground), n.water_z(x, y)),
                    None if t.probing < ticks => return Some(t),
                    None if ladder.step >= WATER_FROM_HOLD => n.water_z(x, y).map(Surface::Water),
                    None => None,
                };
                world.freeze(ped, false);
                match surface {
                    Some(surface) if needs_descent(at[2], surface) => {
                        log_info(
                            host,
                            &format!(
                                "waypoint surface {surface:?} found from {at:?} at hold {} after {} ticks; teleporting down onto it",
                                ladder.step, t.probing
                            ),
                        );
                        let to = [x, y, surface.height()];
                        self.teleport_guarded(world, natives, to, None, t.home, host);
                        return self.teleport.take();
                    }
                    Some(_) => {}
                    None => {
                        let next = Ladder { step: ladder.step + 1, ..ladder };
                        if let Some((z, _)) = hold(ladder.waypoint_z, next.step) {
                            log_info(
                                host,
                                &format!("no ground under the waypoint from {at:?}; holding at z={z:.0}"),
                            );
                            let to = [x, y, z];
                            self.teleport_guarded(world, natives, to, Some(next), t.home, host);
                            self.feedback(host, "Finding the ground...");
                            return self.teleport.take();
                        }
                        let Some(home) = t.home else {
                            self.feedback(host, "No ground at the waypoint");
                            return None;
                        };
                        log_warn(
                            host,
                            &format!("no ground or water under the waypoint {:?}; going back", t.to),
                        );
                        self.teleport_guarded(world, natives, home, None, None, host);
                        self.feedback(host, "No ground at the waypoint; back where you were");
                        let mut back = self.teleport.take();
                        if let Some(b) = back.as_mut() {
                            b.done = "No ground at the waypoint; back where you were";
                        }
                        return back;
                    }
                }
            }
            if t.guarded {
                // The fall, if any, starts now: damage stays off from here, not from the command.
                let ped = world.player();
                world.invincible(ped, true);
                self.guard(ped);
            }
            log_info(
                host,
                &format!("teleport ended to={:?} at={at:?} ticks={}", t.to, t.since),
            );
            if (at[0] - t.to[0]).hypot(at[1] - t.to[1]) <= 15.0 {
                self.feedback(host, t.done);
            } else {
                self.feedback(host, "Teleport destination unconfirmed");
            }
            return None;
        } else if t.since >= BEGIN_TICKS {
            log_warn(host, &format!("teleport never began to={:?}", t.to));
            return self.teleport_failed(t, "Teleport did not start", world, natives, host);
        }
        if t.since >= TELEPORT_TICKS {
            world.stop_teleport();
            log_warn(host, &format!("teleport timed out to={:?}", t.to));
            return self.teleport_failed(t, "Teleport timed out", world, natives, host);
        }
        Some(t)
    }

    /// A waypoint search that already moved the player away takes them back where they were.
    fn teleport_failed(
        &mut self,
        t: Teleporting,
        why: &'static str,
        world: &dyn World,
        natives: Option<&NativeWorld>,
        host: Option<Host>,
    ) -> Option<Teleporting> {
        let Some(home) = t.home else {
            self.feedback(host, why);
            return None;
        };
        let at = world.coords(world.player());
        if (at[0] - home[0]).hypot(at[1] - home[1]) <= 15.0 && (at[2] - home[2]).abs() <= 3.0 {
            self.feedback(host, why);
            return None;
        }
        log_warn(host, &format!("{why}; going back to {home:?}"));
        self.teleport_guarded(world, natives, home, None, None, host);
        let back = "Teleport failed; back where you were";
        self.feedback(host, back);
        let mut back_t = self.teleport.take();
        if let Some(b) = back_t.as_mut() {
            b.done = back;
        }
        back_t
    }

    fn save_drive_in_menu(&mut self, menu: &Mutex<MenuState>, host: Option<Host>) {
        let on = menu
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drive_in_menu();
        if on == self.drive_in_menu {
            return;
        }
        self.drive_in_menu = on;
        if self.dir.as_os_str().is_empty() {
            return;
        }
        let text = format!("drive_in_menu {}\n", if on { "on" } else { "off" });
        let tmp = self.dir.join(".vehicle-controls.tmp");
        if let Err(why) = std::fs::write(&tmp, text)
            .and_then(|()| std::fs::rename(&tmp, self.dir.join(SETTINGS_FILE)))
        {
            log_warn(
                host,
                &format!("cheat-menu: drive setting was not saved: {why}"),
            );
        }
    }

    fn write_status(&self, world: &dyn World) {
        if self.dir.as_os_str().is_empty() {
            return;
        }
        let at = world.coords(world.player());
        let (hours, minutes) = world.clock();
        let text = format!(
            "{:.2} {:.2} {:.2} {hours} {minutes} {} {} {}\n",
            at[0],
            at[1],
            at[2] - 1.03,
            u8::from(self.teleport.is_some()),
            u8::from(self.god),
            u8::from(self.never_wanted)
        );
        let tmp = self.dir.join(".status.tmp");
        if std::fs::write(&tmp, text).is_ok() {
            let _ = std::fs::rename(&tmp, self.dir.join("status.txt"));
        }
    }
}

fn f32_cell(v: f32) -> u64 {
    u64::from(v.to_bits())
}

fn restore_stamina(n: &NativeWorld, ped: Ped) {
    n.call_void(H_RESTORE_PED_STAMINA, &[ped[0], ped[1], f32_cell(100.0)]);
}

fn set_can_ragdoll(n: &NativeWorld, ped: Ped, can: bool) {
    n.call_void(H_SET_PED_CAN_RAGDOLL, &[ped[0], ped[1], u64::from(can)]);
}

fn set_vehicle_gravity(n: &NativeWorld, car: Ped, on: bool) {
    n.call_void(H_SET_VEHICLE_GRAVITY, &[car[0], car[1], u64::from(on)]);
}

/// `on` restores collision; off disables it while keeping physics.
fn set_collision(n: &NativeWorld, entity: Ped, on: bool) {
    n.call_void(
        H_SET_ENTITY_COMPLETELY_DISABLE_COLLISION,
        &[entity[0], entity[1], u64::from(on), 1],
    );
}

fn stop_moving(n: &NativeWorld, entity: Ped) {
    n.call_void(H_SET_ENTITY_VELOCITY, &[entity[0], entity[1], 0, 0]);
}

fn stop_turning(n: &NativeWorld, entity: Ped) {
    n.call_void(H_SET_ENTITY_ANGULAR_VELOCITY, &[entity[0], entity[1], 0, 0]);
}

fn log_info(host: Option<Host>, msg: &str) {
    if let Some(h) = host {
        h.log(LogLevel::Info, msg);
    }
}

fn log_warn(host: Option<Host>, msg: &str) {
    if let Some(h) = host {
        h.log(LogLevel::Warn, msg);
    }
}
