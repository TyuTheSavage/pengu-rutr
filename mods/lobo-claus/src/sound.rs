//! What he says. The sounds are made by `model/voice.py`; PengVIn plays them where he is.

use pengvin_mod::Host;

use crate::title::Vec3;

use crate::animal::{camera, camera_place};

const RATE: u32 = 44_100;
/// How much higher or lower than written he says it at most: no two calls are the same.
const VARIES: f32 = 0.07;
/// Loud up to here, gone from there.
const NEAR: f32 = 1.5;
const FAR: f32 = 22.0;
/// How long a sound takes to fade when the next one comes, in seconds: cut off at once it would click.
const FADES: f32 = 0.09;
/// Far away the high tones are gone first: down to here, in Hz.
const DULL: f32 = 2_600.0;
/// How long he keeps quiet between two remarks, at least, and how much longer at most.
const QUIET: (f64, f64) = (9.0, 18.0);
/// How loud all of him is.
const LOUD: f32 = 0.6;
pub const FLAPS: f64 = 1.0 / 2.2;

macro_rules! sounds {
    ($($name:ident $file:literal),+ $(,)?) => {
        #[derive(Clone, Copy, PartialEq, Eq)]
        pub enum Sound { $($name),+ }
        static FILES: &[&[u8]] = &[$(include_bytes!(concat!("../sounds/", $file, ".wav"))),+];
    };
}
sounds! {
    Mep "mep", Wawek "wawek", Honk "honk", Coo "coo", Song "song", Huh "huh", Whee "whee", Flap "flap", Plop "plop",
    Hey "hey", Munch "munch", Bells "bells",
}

impl Sound {
    /// How loud he says it: as loud as so small a bird is, and what lasts longer more softly.
    fn level(self) -> f32 {
        match self {
            Self::Song | Self::Bells => 0.3,
            Self::Coo | Self::Flap => 0.315,
            Self::Munch => 0.63,
            _ => 0.21,
        }
    }
}

/// The samples of a file as `voice.py` writes it: 44 bytes of header, then 16 bits each.
fn samples(file: &[u8]) -> Vec<f32> {
    let data = file.get(44..).unwrap_or_default();
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|two| f32::from(i16::from_le_bytes(*two)) / 32_768.0)
        .collect()
}

pub struct Voice {
    host: Host,
    clips: Vec<Vec<f32>>,
    /// What he is saying.
    now: Option<(u32, f32)>,
    /// What he was saying, how loud, and how much of it is left.
    ending: Vec<(u32, f32, f32)>,
    /// When he may say something by himself, and when his wings beat next.
    remark: f64,
    flap: f64,
    dice: u32,
}

impl Voice {
    pub fn new(host: Host) -> Self {
        Self {
            host,
            clips: FILES.iter().map(|file| samples(file)).collect(),
            now: None,
            ending: Vec::new(),
            remark: 0.0,
            flap: 0.0,
            dice: 7,
        }
    }

    fn play(&mut self, sound: Sound, at: Vec3) -> Option<u32> {
        let clip = self.clips.get(sound as usize)?;
        let audio = self.host.audio();
        // the song keeps time with his feet
        let varies = if sound == Sound::Song { 0.0 } else { VARIES };
        let (_, part) = crate::animal::roll(&mut self.dice);
        let rate = (RATE as f32 * (1.0 + varies * (part * 2.0 - 1.0))) as u32;
        audio.spatial_play_at(
            clip,
            rate,
            1,
            at.x,
            at.y,
            at.z,
            NEAR,
            FAR,
            LOUD * sound.level(),
        )
    }

    /// Says one thing at a time: the old one fades under the new one.
    pub fn say(&mut self, sound: Sound, at: Vec3) {
        self.hush();
        self.now = self.play(sound, at).map(|voice| (voice, sound.level()));
    }

    /// A remark every now and then.
    pub fn chat(&mut self, at: Vec3, time: f64) {
        if time < self.remark || self.now.is_some() {
            return;
        }
        let (_, part) = crate::animal::roll(&mut self.dice);
        if self.remark > 0.0 {
            let one = [Sound::Mep, Sound::Wawek, Sound::Honk][(part * 2.99) as usize];
            self.say(one, at);
        }
        let (_, more) = crate::animal::roll(&mut self.dice);
        self.remark = time + QUIET.0 + f64::from(more) * QUIET.1;
    }

    /// A sound that is no voice: whatever he says goes on.
    pub fn noise(&mut self, sound: Sound, at: Vec3) {
        self.play(sound, at);
    }

    /// Another one with the same sounds.
    pub fn another(&self) -> Self {
        Self {
            clips: self.clips.clone(),
            now: None,
            ending: Vec::new(),
            ..*self
        }
    }

    /// What is heard long before it is seen, `part` as loud as it can be.
    pub fn far_noise(&mut self, sound: Sound, at: Vec3, far: f32, part: f32) {
        if let Some(clip) = self.clips.get(sound as usize) {
            self.host.audio().spatial_play_at(
                clip,
                RATE,
                1,
                at.x,
                at.y,
                at.z,
                6.0,
                far,
                LOUD * sound.level() * part,
            );
        }
    }

    /// The beat of his wings, under what he says.
    pub fn flap(&mut self, at: Vec3, time: f64) {
        if time >= self.flap {
            self.flap = time + FLAPS;
            self.play(Sound::Flap, at);
        }
    }

    /// Each moment: the sound goes where he goes, and is heard from the camera.
    pub fn follow(&mut self, at: Vec3, dt: f32) {
        self.fade(dt);
        let audio = self.host.audio();
        let mut far = 0.0;
        if let (Some(from), Some((_, heading))) = (camera_place(self.host), camera(self.host)) {
            audio.spatial_set_listener(from.x, from.y, from.z, heading);
            far = ((from.distance(at) - NEAR) / (FAR - NEAR)).clamp(0.0, 1.0);
        }
        if let Some((voice, _)) = self.now {
            if audio.spatial_move_voice(voice, at.x, at.y, at.z) {
                // from 16 kHz down, as evenly as ears hear it
                audio.spatial_set_filter(voice, 15_000.0 * (DULL / 15_000.0).powf(far));
            } else {
                self.now = None;
            }
        }
    }

    /// What he no longer says gets quieter, until it is gone.
    pub fn fade(&mut self, dt: f32) {
        let audio = self.host.audio();
        self.ending.retain_mut(|(voice, level, left)| {
            *left -= dt / FADES;
            if *left > 0.0 {
                audio.spatial_set_volume(*voice, LOUD * *level * *left)
            } else {
                audio.spatial_stop_voice(*voice);
                false
            }
        });
    }

    pub fn hush(&mut self) {
        if let Some((voice, level)) = self.now.take() {
            self.ending.push((voice, level, 1.0));
        }
    }
}
