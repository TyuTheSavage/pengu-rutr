use pengvin_core::config::en;
use pengvin_linux::input::report::{LIGHT_BAR_DEFAULT, Output, Trigger};

use pengvin_probe::Mutex;
use rico::pad::layout::Button;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

const SLOT: usize = 0x65f_1cf0;
const HANDLER: usize = 0xc1_6250;

#[repr(C)]
struct EffectList {
    items: *const *const u8,
    count: u32,
}

type Handler = extern "win64" fn(usize, *const EffectList);
type EffectKind = extern "win64" fn(*const u8) -> i32;

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static SHOW: AtomicBool = AtomicBool::new(false);
/// The title's trigger effects reach the pad; off, both triggers are sent free of any effect.
static ADAPTIVE: AtomicBool = AtomicBool::new(true);
/// DualSense adaptive trigger strength scalar in `0.0..=1.0`, stored as `f32::to_bits`.
static TRIGGER_STRENGTH: AtomicU32 = AtomicU32::new(1.0f32.to_bits());

pengvin_core::bounded!(
    /// DualSense adaptive trigger strength: 0.0 frees the triggers, 1.0 leaves them at the title's level.
    pub struct TriggerStrength(f32) = 1.0,
    level if (0.0..=1.0).contains(&level),
    "a strength from 0.0 to 1.0",
    slider 0.0 ..= 1.0 by 0.05
);

/// Light bar brightness scalar in `0.0..=1.0`, stored as `f32::to_bits`.
static LIGHT_BAR_BRIGHTNESS: AtomicU32 = AtomicU32::new(1.0f32.to_bits());

pengvin_core::bounded!(
    /// DualSense and DualShock 4 light bar brightness: 0.0 turns it off, 1.0 leaves it at the title's level.
    pub struct LightBarBrightness(f32) = 1.0,
    level if (0.0..=1.0).contains(&level),
    "a brightness from 0.0 to 1.0",
    slider 0.0 ..= 1.0 by 0.05
);

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LightBarColor {
    #[default]
    Title,
    Blue,
    Cyan,
    Green,
    Yellow,
    Orange,
    Red,
    Pink,
    Purple,
    White,
}

impl LightBarColor {
    pub const ALL: [Self; 10] = [
        Self::Title,
        Self::Blue,
        Self::Cyan,
        Self::Green,
        Self::Yellow,
        Self::Orange,
        Self::Red,
        Self::Pink,
        Self::Purple,
        Self::White,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Self::Title => en("Title"),
            Self::Blue => en("Blue"),
            Self::Cyan => en("Cyan"),
            Self::Green => en("Green"),
            Self::Yellow => en("Yellow"),
            Self::Orange => en("Orange"),
            Self::Red => en("Red"),
            Self::Pink => en("Pink"),
            Self::Purple => en("Purple"),
            Self::White => en("White"),
        }
    }
}

impl pengvin_core::config::Setting for LightBarColor {
    fn shape() -> pengvin_core::config::Shape {
        pengvin_core::config::Shape::Choice {
            options: Self::ALL
                .iter()
                .map(|v| pengvin_core::config::Choice::new(v, v.label()))
                .collect(),
            open: false,
        }
    }
}

pub fn light_bar_color() -> LightBarColor {
    STATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .light_bar_color
}

pub fn set_light_bar_color(value: LightBarColor) {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if state.light_bar_color != value {
        state.light_bar_color = value;
        state.refresh_light_bar();
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LightBarLevel {
    #[default]
    Custom,
    Off,
    Quarter,
    Half,
    ThreeQuarters,
    Full,
}

impl LightBarLevel {
    pub const ALL: [Self; 6] = [
        Self::Custom,
        Self::Off,
        Self::Quarter,
        Self::Half,
        Self::ThreeQuarters,
        Self::Full,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Self::Custom => en("Custom"),
            Self::Off => en("Off"),
            Self::Quarter => "25%",
            Self::Half => "50%",
            Self::ThreeQuarters => "75%",
            Self::Full => "100%",
        }
    }
}

impl pengvin_core::config::Setting for LightBarLevel {
    fn shape() -> pengvin_core::config::Shape {
        pengvin_core::config::Shape::Choice {
            options: Self::ALL
                .iter()
                .map(|v| pengvin_core::config::Choice::new(v, v.label()))
                .collect(),
            open: false,
        }
    }
}

pub fn light_bar_level() -> LightBarLevel {
    STATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .light_bar_level
}

pub fn set_light_bar_level(value: LightBarLevel) {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if state.light_bar_level != value {
        state.light_bar_level = value;
        state.refresh_light_bar();
    }
}

/// Pending menu choices must survive title output updates without changing the
/// saved settings that the menu compares against when it closes.
#[derive(Clone, Copy)]
pub struct LightBarPreview {
    pub color: LightBarColor,
    pub level: LightBarLevel,
    pub brightness: LightBarBrightness,
}

pub fn preview_light_bar(preview: Option<LightBarPreview>) {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if preview.is_some() || state.preview.is_some() {
        state.preview = preview;
        state.refresh_light_bar();
        tracing::info!(rgb = ?state.out.light_bar, preview = preview.is_some(), "pad effects: light bar output");
    }
}

static STATE: Mutex<State> = Mutex::new(State {
    records: [None, None],
    dirty: false,
    light_bar_color: LightBarColor::Title,
    light_bar_level: LightBarLevel::Custom,
    preview: None,
    raw_light_bar: None,
    out: Output {
        triggers: [None, None],
        light_bar: None,
        player_indicator: None,
    },
});

struct State {
    records: [Option<Trigger>; 2],
    dirty: bool,
    light_bar_color: LightBarColor,
    light_bar_level: LightBarLevel,
    preview: Option<LightBarPreview>,
    raw_light_bar: Option<[u8; 3]>,
    out: Output,
}

fn scale_u8(v: u8, scale: f32) -> u8 {
    if v == 0 {
        0
    } else {
        ((f32::from(v) * scale).round() as u8).clamp(1, 8)
    }
}

fn scale_trigger(effect: Trigger, scale: f32) -> Trigger {
    if scale >= 1.0 {
        return effect;
    }
    if scale <= 0.0 {
        return Trigger::Off;
    }
    match effect {
        Trigger::Off => Trigger::Off,
        Trigger::Feedback { position, strength } => Trigger::Feedback {
            position,
            strength: scale_u8(strength, scale),
        },
        Trigger::Weapon { start, end, strength } => Trigger::Weapon {
            start,
            end,
            strength: scale_u8(strength, scale),
        },
        Trigger::Vibration { position, amplitude, frequency } => Trigger::Vibration {
            position,
            amplitude: scale_u8(amplitude, scale),
            frequency,
        },
        Trigger::MultiFeedback(zones) => Trigger::MultiFeedback(zones.map(|z| scale_u8(z, scale))),
        Trigger::MultiVibration { frequency, amplitudes } => Trigger::MultiVibration {
            frequency,
            amplitudes: amplitudes.map(|a| scale_u8(a, scale)),
        },
        Trigger::Slope {
            start,
            end,
            start_strength,
            end_strength,
        } => Trigger::Slope {
            start,
            end,
            start_strength: scale_u8(start_strength, scale),
            end_strength: scale_u8(end_strength, scale),
        },
    }
}

fn scale_light_bar(rgb: [u8; 3], brightness: f32) -> [u8; 3] {
    let scale = brightness.clamp(0.0, 1.0);
    rgb.map(|c| (f32::from(c) * scale).round().clamp(0.0, 255.0) as u8)
}

fn player_indicator_for(brightness: f32) -> (u8, u8) {
    if brightness <= 0.0 {
        (0x00, 2)
    } else if brightness <= 0.33 {
        (0x04, 2)
    } else if brightness <= 0.66 {
        (0x04, 1)
    } else {
        (0x04, 0)
    }
}

impl State {
    fn stop_vibration(&mut self) {
        // Clear both the current report and the records used when settings change.
        for effect in self.records.iter_mut().chain(&mut self.out.triggers) {
            if matches!(effect, Some(Trigger::Vibration { .. } | Trigger::MultiVibration { .. })) {
                *effect = Some(Trigger::Off);
            }
        }
    }

    fn send(&mut self, adaptive: bool) -> bool {
        if !std::mem::take(&mut self.dirty) {
            return true;
        }
        if !adaptive {
            self.out.triggers = [Some(Trigger::Off); 2];
            return true;
        }
        if !self.records.iter().flatten().all(Trigger::in_range) {
            return false;
        }
        let scale = trigger_strength().get();
        let effects = self.records.map(|r| Some(scale_trigger(r.unwrap_or(Trigger::Off), scale)));
        self.out.triggers = [Button::Lt, Button::Rt].map(|physical| match rico::pad::layout::sends(physical) {
            Button::Lt => effects[0],
            Button::Rt => effects[1],
            _ => Some(Trigger::Off),
        });
        true
    }

    fn refresh_light_bar(&mut self) {
        self.apply_light_bar(light_bar_brightness().get());
        if SHOW.load(Ordering::Relaxed) {
            crate::sony_pad::show(self.out);
        }
    }

    fn apply_light_bar(&mut self, brightness: f32) {
        let (color, level, brightness) = match self.preview {
            Some(p) => (p.color, p.level, p.brightness.get()),
            None => (self.light_bar_color, self.light_bar_level, brightness),
        };
        let brightness = match level {
            LightBarLevel::Custom => brightness,
            LightBarLevel::Off => 0.0,
            LightBarLevel::Quarter => 0.25,
            LightBarLevel::Half => 0.5,
            LightBarLevel::ThreeQuarters => 0.75,
            LightBarLevel::Full => 1.0,
        };
        let rgb = match color {
            LightBarColor::Title => self.raw_light_bar,
            LightBarColor::Blue => Some([0, 0, 255]),
            LightBarColor::Cyan => Some([0, 255, 255]),
            LightBarColor::Green => Some([0, 255, 0]),
            LightBarColor::Yellow => Some([255, 255, 0]),
            LightBarColor::Orange => Some([255, 96, 0]),
            LightBarColor::Red => Some([255, 0, 0]),
            LightBarColor::Pink => Some([255, 0, 96]),
            LightBarColor::Purple => Some([128, 0, 255]),
            LightBarColor::White => Some([255, 255, 255]),
        };
        self.out.light_bar = match rgb {
            Some(rgb) => Some(scale_light_bar(rgb, brightness)),
            None if brightness < 1.0 || self.out.light_bar.is_some() => {
                Some(scale_light_bar(LIGHT_BAR_DEFAULT, brightness))
            }
            None => None,
        };
        if brightness < 1.0 || self.out.player_indicator.is_some() {
            self.out.player_indicator = Some(player_indicator_for(brightness));
        }
    }
}

fn apply(state: &mut State, kind: i32, fields: &[u8; 24]) {
    let target = u32::from_le_bytes(fields[..4].try_into().unwrap());
    let v = &fields[8..];
    let trigger = match target {
        2 => Some(0),
        3 => Some(1),
        _ => None,
    };
    let effect = match kind {
        1 if target == 4 => {
            state.raw_light_bar = Some([v[0], v[1], v[2]]);
            return;
        }
        2 if target == 4 => {
            state.raw_light_bar = Some(LIGHT_BAR_DEFAULT);
            return;
        }
        2 => Trigger::Off,
        3 => Trigger::Feedback {
            position: v[0],
            strength: v[1],
        },
        4 => Trigger::Weapon {
            start: v[0],
            end: v[1],
            strength: v[2],
        },
        5 => Trigger::Vibration {
            position: v[0],
            amplitude: v[1],
            frequency: v[2],
        },
        7 => Trigger::MultiFeedback(v[..10].try_into().unwrap()),
        8 => Trigger::Slope {
            start: v[0],
            end: v[1],
            start_strength: v[2],
            end_strength: v[3],
        },
        9 => Trigger::MultiVibration {
            frequency: v[0],
            amplitudes: v[1..11].try_into().unwrap(),
        },
        _ => return,
    };
    if let Some(i) = trigger {
        if state.records[i] != Some(effect) {
            tracing::debug!(trigger = i, ?effect, "pad effects: title trigger effect");
        }
        state.records[i] = Some(effect);
        state.dirty = true;
    }
}

static BENCHMARK_CONTROL_COUNT: AtomicU32 = AtomicU32::new(0);

pub struct BenchmarkControl(());

impl BenchmarkControl {
    pub fn take() -> Self {
        BENCHMARK_CONTROL_COUNT.fetch_add(1, Ordering::AcqRel);
        stop_trigger_vibration();
        Self(())
    }
}

impl Drop for BenchmarkControl {
    fn drop(&mut self) {
        BENCHMARK_CONTROL_COUNT.fetch_sub(1, Ordering::AcqRel);
    }
}

/// From capturing the player through retries and the return to normal play.
pub fn benchmark_controls_player() -> bool {
    BENCHMARK_CONTROL_COUNT.load(Ordering::Acquire) != 0
}

fn stop_trigger_vibration() {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    state.stop_vibration();
    if SHOW.load(Ordering::Relaxed) {
        crate::sony_pad::show(state.out);
    }
}

/// Whether the title's trigger effects reach the pad.
pub fn adaptive_triggers() -> bool {
    ADAPTIVE.load(Ordering::Relaxed)
}

/// Lets the title's trigger effects reach the pad, or frees both triggers, at once. The title's latest
/// effects are kept either way, so switching back on restores the one in use.
pub fn set_adaptive_triggers(on: bool) {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if ADAPTIVE.swap(on, Ordering::Relaxed) == on {
        return;
    }
    state.dirty = true;
    state.send(on);
    if SHOW.load(Ordering::Relaxed) {
        crate::sony_pad::show(state.out);
    }
    tracing::info!(on, "pad effects: adaptive triggers switched");
}

/// DualSense adaptive trigger strength in `0.0..=1.0`.
pub fn trigger_strength() -> TriggerStrength {
    let raw = f32::from_bits(TRIGGER_STRENGTH.load(Ordering::Relaxed)).clamp(0.0, 1.0);
    TriggerStrength::new(raw).unwrap_or_default()
}

/// Scales DualSense adaptive trigger strengths live without losing the title's latest effects.
pub fn set_trigger_strength(strength: TriggerStrength) {
    let level = strength.get();
    let prev = f32::from_bits(TRIGGER_STRENGTH.swap(level.to_bits(), Ordering::Relaxed));
    if prev.to_bits() == level.to_bits() {
        return;
    }
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    state.dirty = true;
    state.send(ADAPTIVE.load(Ordering::Relaxed));
    if SHOW.load(Ordering::Relaxed) {
        crate::sony_pad::show(state.out);
    }
    tracing::info!(strength = level, "pad effects: trigger strength updated");
}

pub fn follow_button_layout() {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    state.dirty = true;
    state.send(ADAPTIVE.load(Ordering::Relaxed));
    if SHOW.load(Ordering::Relaxed) {
        crate::sony_pad::show(state.out);
    }
}

/// DualSense and DualShock 4 light bar brightness in `0.0..=1.0`.
pub fn light_bar_brightness() -> LightBarBrightness {
    let raw = f32::from_bits(LIGHT_BAR_BRIGHTNESS.load(Ordering::Relaxed)).clamp(0.0, 1.0);
    LightBarBrightness::new(raw).unwrap_or_default()
}

/// Sets DualSense and DualShock 4 light bar brightness live. The title's latest color is kept so raising
/// brightness back above 0 restores it.
pub fn set_light_bar_brightness(brightness: LightBarBrightness) {
    let level = brightness.get();
    let prev = f32::from_bits(LIGHT_BAR_BRIGHTNESS.swap(level.to_bits(), Ordering::Relaxed));
    if prev.to_bits() == level.to_bits() {
        return;
    }
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    state.refresh_light_bar();
    tracing::info!(
        brightness = level,
        "pad effects: light bar brightness updated"
    );
}

extern "win64" fn hook(pad: usize, list: *const EffectList) {
    // SAFETY: the title passes its effect list; each item is an object whose
    // table's second entry returns its kind (as the title's handler calls it),
    // followed by at least 24 bytes of fields.
    unsafe {
        if SHOW.load(Ordering::Relaxed) && pad != 0 {
            crate::vehicle_notch::sample_throttle(*((pad + 0x4c) as *const f32));
        }
        if !list.is_null() {
            let list = &*list;
            let show = SHOW.load(Ordering::Relaxed);
            let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
            for i in 0..list.count as usize {
                let effect = *list.items.add(i);
                if effect.is_null() {
                    continue;
                }
                let table = *(effect as *const *const usize);
                let kind: EffectKind = std::mem::transmute(*table.add(1));
                let kind = kind(effect);
                let mut fields = [0u8; 24];
                std::ptr::copy_nonoverlapping(effect.add(8), fields.as_mut_ptr(), 24);
                apply(&mut state, kind, &fields);
            }
            if benchmark_controls_player() {
                state.stop_vibration();
            }
            state.send(ADAPTIVE.load(Ordering::Relaxed));
            state.apply_light_bar(light_bar_brightness().get());
            if show {
                crate::sony_pad::show(state.out);
            }
        }
        let original: Handler = std::mem::transmute(ORIGINAL.load(Ordering::Acquire));
        original(pad, list);
    }
}

/// # Safety
/// The retail image at `base` is mapped for `size` bytes and has yet to run.
pub unsafe fn install_asked(base: usize, size: usize) {
    if SLOT + 8 > size || HANDLER >= size {
        return;
    }
    let at = base + SLOT;
    // SAFETY: the slot lies inside the mapped image, which has yet to run.
    let original = unsafe { (at as *const usize).read() };
    if original != base + HANDLER {
        tracing::warn!("pad effects: unexpected handler in the title's effect slot");
        return;
    }
    ORIGINAL.store(original, Ordering::Release);
    let target = (hook as *const () as usize).to_le_bytes();
    if let Err(error) =
        // SAFETY: the slot's 8 bytes lie in the mapped image (checked against `size`), which has
        // yet to run per the caller, and nothing else holds a reference to them.
        unsafe {
            pengvin_linux::mem::patch(at, target.len(), |slot| slot.copy_from_slice(&target))
        }
    {
        tracing::warn!(%error, "pad effects: could not patch the title's effect slot");
        return;
    }
    let show = crate::sony_pad::start();
    SHOW.store(show, Ordering::Relaxed);
    if show {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        state.apply_light_bar(light_bar_brightness().get());
        if state.out != Output::default() {
            crate::sony_pad::show(state.out);
        }
        // SAFETY: same mapped, idle image as above.
        unsafe { crate::vehicle_notch::install(base, size) };
    }
    tracing::info!(show, "pad effects: title handler hooked");
}
