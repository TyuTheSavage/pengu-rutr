#[derive(Clone, Debug, PartialEq)]
pub struct GateRefusal {
    pub gate: &'static str,
    pub reason: &'static str,
    pub blocking: Vec<MissingGate>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MissingGate {
    pub name: &'static str,
    pub why: &'static str,
}

/// What the title says about its own state, for the entry gate. `None` = no way to know (never guessed).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GateInfo {
    pub player_present: Option<bool>,
    pub paused: Option<bool>,
    pub in_vehicle: Option<bool>,
    pub wanted_stars: Option<u32>,
    /// 0.0 to 1.0.
    pub health_fraction: Option<f32>,
    pub loading: Option<bool>,
    pub cutscene: Option<bool>,
    pub mission: Option<bool>,
    pub interior_transition: Option<bool>,
    pub phone_open: Option<bool>,
    pub swimming: Option<bool>,
    pub ragdoll: Option<bool>,
}

/// Headline shown whenever entry is refused because a required gate is unknown.
pub const UNVERIFIED_HEADLINE: &str = "Unable to enter Wardrobe Studio: game state could not be verified.";

pub const MIN_HEALTH_FRACTION: f32 = 0.25;

pub fn check_gate_info(g: &GateInfo) -> Result<(), GateRefusal> {
    let mut blocking = Vec::new();
    let unknown = "no signal located yet";
    let health = g.health_fraction.filter(|h| h.is_finite()).map(|h| h < MIN_HEALTH_FRACTION);
    for (name, unsafe_now, reason, why) in [
        ("player", g.player_present.map(|v| !v), "The player character is not available", "ped pointer read (ptr 0 = absent)"),
        ("loading", g.loading, "The title is loading", "derived from ped and pause reads plus the load debounce"),
        ("pause", g.paused, "The title is paused", "pause byte read (0 running, 1 menu or phone, 2 load)"),
        ("cutscene", g.cutscene, "A cutscene is playing", unknown),
        ("mission", g.mission, "A mission is running", unknown),
        ("interior transition", g.interior_transition, "The title is changing interiors", unknown),
        ("vehicle", g.in_vehicle, "Get out of the vehicle first", "vehicle pointer read (0 = on foot)"),
        ("wanted level", g.wanted_stars.map(|s| s > 0), "The police are after you: lose the wanted level first", unknown),
        ("health", health, "Health is too low", unknown),
        ("phone", g.phone_open, "Close the phone first", "no own signal; pause byte 1 = pause menu or phone was seen once (Experiment 1), which is not proof the phone cannot be open with pause byte 0"),
        ("swimming", g.swimming, "Get out of the water first", unknown),
        ("ragdoll", g.ragdoll, "The character is falling or ragdolling", unknown),
    ] {
        match unsafe_now {
            Some(true) => return Err(GateRefusal { gate: name, reason, blocking: Vec::new() }),
            Some(false) => {}
            None => blocking.push(MissingGate { name, why }),
        }
    }
    if blocking.is_empty() {
        Ok(())
    } else {
        Err(GateRefusal { gate: "unverified", reason: UNVERIFIED_HEADLINE, blocking })
    }
}

/// The presentation environments. Order is the intended priority.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Environment {
    /// The intended default: a controlled interior (mirrors, neutral walls, warm light). No suitable interior has
    /// been found yet.
    DressingRoom,
    /// The scenic daylight beach. Not found in local data; location and streaming unverified.
    DogIsland,
    /// A neutral stage with controlled lighting.
    CharacterStudio,
    /// Fallback only: an intentional studio scene, never an empty-sky workaround.
    FloatingPlatform,
    /// Development only: stage where the player stands. Not the finished experience.
    CurrentLocation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Availability {
    Available,
    /// Cannot be used; the reason is shown to the player in plain words.
    Locked(&'static str),
}

impl Environment {
    pub const ALL: [Environment; 5] = [Environment::DressingRoom, Environment::DogIsland, Environment::CharacterStudio, Environment::FloatingPlatform, Environment::CurrentLocation];

    pub fn name(self) -> &'static str {
        match self {
            Environment::DressingRoom => "Dressing Room",
            Environment::DogIsland => "Dog Island, Daylight",
            Environment::CharacterStudio => "Character Studio",
            Environment::FloatingPlatform => "Presentation Platform",
            Environment::CurrentLocation => "Current Location (development)",
        }
    }

    /// What the evidence supports today. Nothing is claimed to work that has not been shown to work in the title.
    pub fn availability(self) -> Availability {
        match self {
            Environment::DressingRoom => Availability::Locked("No suitable interior has been found in this build yet"),
            Environment::DogIsland => Availability::Locked("Its location and loading have not been verified in this build"),
            Environment::CharacterStudio => Availability::Locked("Its stage has not been built yet"),
            Environment::FloatingPlatform => Availability::Locked("No platform model has been found yet"),
            Environment::CurrentLocation => Availability::Available,
        }
    }
}
