//! Steam Input owns the controls. Only send PCM to the grips of a single
//! identified controller. Never change its input mode or touch the trackpads.

use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, Once};
use std::time::{Duration, Instant};

use super::{Report, SteamClient};
use crate::input::pad;
use crate::thread::{self, Class};

static ENABLED: AtomicBool = AtomicBool::new(false);
// Steam's virtual slot plus one, zero when there is no eligible player.
static WANTED: AtomicU32 = AtomicU32::new(0);
static PLAYING: AtomicU32 = AtomicU32::new(0);
static STRENGTH: AtomicU32 = AtomicU32::new(0);
static MOTORS: AtomicU32 = AtomicU32::new(0);
static CAPTURING: AtomicBool = AtomicBool::new(false);
static AUDIO: Mutex<VecDeque<[f32; 2]>> = Mutex::new(VecDeque::new());
static OUTPUT: Mutex<Option<File>> = Mutex::new(None);

/// The title's low and high motor levels already include rumble strength.
pub fn set_motors((low, high): (u16, u16)) {
    MOTORS.store(u32::from(low) << 16 | u32::from(high), Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Acquire)
}

pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Release);
    if !on && WANTED.swap(0, Ordering::AcqRel) != 0 {
        tracing::info!("Steam Controller HD haptics disabled, using standard rumble");
    }
}

pub(in crate::input) fn route(slot: Option<u8>, strength: f32) -> bool {
    let want = if enabled() && strength > 0.0 {
        slot.map_or(0, |n| u32::from(n) + 1)
    } else {
        0
    };
    let previous = WANTED.load(Ordering::Acquire);
    if previous == 0 && want == 0 {
        return false;
    }
    STRENGTH.store(strength.to_bits(), Ordering::Relaxed);
    if previous != want {
        WANTED.store(want, Ordering::Release);
        if previous != 0 && strength > 0.0 {
            tracing::info!(
                slot = previous - 1,
                "Steam Input slot no longer selected, falling back to standard rumble"
            );
        }
    }
    if want != 0 {
        static START: Once = Once::new();
        START.call_once(|| {
            if let Err(error) = thread::spawn(Class::Audio, "pengvin-grips", 0, run) {
                tracing::warn!(%error, "Steam Controller haptics worker failed to start, falling back to standard rumble");
            }
        });
    }
    want != 0 && PLAYING.load(Ordering::Acquire) == want
}

pub fn capturing() -> bool {
    CAPTURING.load(Ordering::Acquire)
}

// The title mixes 256 frames per call at 48 kHz. Keep at most four calls
// (21 ms), dropping old samples on stalls. Never wait for HID on the mixer.
const LIMIT: usize = 1024;
pub fn submit(left: &[f32], right: &[f32]) {
    if let Ok(mut audio) = AUDIO.try_lock()
        && capturing()
    {
        for (&l, &r) in left.iter().zip(right) {
            if audio.len() == LIMIT {
                audio.pop_front();
            }
            audio.push_back([l, r]);
        }
    }
}

// Steam describes the real controller behind each 28de:11ff virtual pad.
// Its PID can be 1302 even through a receiver. It does not identify which
// Puck interface to write, so also require exactly one reporting interface.
fn matches_slot(info: &str, wanted: u32) -> bool {
    let mut slots = info.split("[slot ").skip(1).filter_map(|section| {
        let (number, fields) = section.split_once(']')?;
        let id = |key| {
            fields.lines().find_map(|line| {
                let value = line.trim().strip_prefix(key)?;
                u16::from_str_radix(value.strip_prefix("0x")?, 16).ok()
            })
        };
        (id("VID=") == Some(0x28de) && matches!(id("PID="), Some(0x1302..=0x1305)))
            .then_some(number)
    });
    slots
        .next()
        .and_then(|n| n.parse::<u8>().ok())
        .map(|n| u32::from(n) + 1)
        == Some(wanted)
        && slots.next().is_none()
}

fn paired(wanted: u32) -> bool {
    let Some(home) = std::env::home_dir() else {
        return false;
    };
    [
        ".steam/root",
        ".steam/steam",
        ".local/share/Steam",
        ".var/app/com.valvesoftware.Steam/.local/share/Steam",
        "snap/steam/common/.local/share/Steam",
    ]
    .iter()
    .find_map(|root| fs::read_to_string(home.join(root).join("config/virtualgamepadinfo.txt")).ok())
    .is_some_and(|info| matches_slot(&info, wanted))
}

struct Interface {
    client: SteamClient,
    file: File,
    last: Option<Instant>,
    status: Status,
}

#[derive(Default)]
struct Status {
    accepted: u8,
    rejected: u8,
}

impl Status {
    fn update(&mut self, data: &[u8]) {
        if let [0x44, side @ 0..=1, flags, ..] = *data {
            if flags & 0x20 != 0 {
                self.accepted |= 1 << side;
            }
            if flags & 0x50 != 0 {
                self.rejected |= 1 << side;
            }
        }
    }

    fn ready(&self) -> bool {
        self.accepted == 3 && self.rejected == 0
    }
}

impl Interface {
    fn poll(&mut self, now: Instant) -> io::Result<()> {
        let mut bytes = [0; 64];
        for _ in 0..64 {
            let n = match self.file.read(&mut bytes) {
                Ok(0) => return Err(io::ErrorKind::NotConnected.into()),
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            };
            let data = &bytes[..n];
            if matches!(data, [0x79 | 0x46, 1]) {
                self.last = None;
            } else if Report::parse(data).is_some() {
                self.last = Some(now);
            } else {
                self.status.update(data);
            }
        }
        Ok(())
    }
}

fn scan(inputs: &mut Vec<Interface>) -> io::Result<()> {
    let clients = pad::steam_grip_clients(Path::new("/dev"), Path::new("/sys"));
    inputs.retain(|i| clients.contains(&i.client));
    for client in clients {
        if !inputs.iter().any(|i| i.client == client) {
            let file = client.open_verified()?;
            inputs.push(Interface {
                client,
                file,
                last: None,
                status: Status::default(),
            });
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Format {
    Cable,
    Receiver,
}

impl Format {
    fn frames(self) -> usize {
        match self {
            Self::Cable => 15,
            Self::Receiver => 31,
        }
    }

    fn stride(self) -> usize {
        match self {
            Self::Cable => 6,     // 48 kHz to 8 kHz, s16le
            Self::Receiver => 12, // 48 kHz to 4 kHz, G.711 mu-law
        }
    }

    fn period(self) -> Duration {
        Duration::from_micros((self.frames() * self.stride() * 1000 / 48) as u64)
    }

    fn enable(self) -> [u8; 4] {
        [
            0x86,
            2,
            2,
            match self {
                Self::Cable => 0,
                Self::Receiver => 9,
            },
        ]
    }
}

fn mu_law(sample: i16) -> u8 {
    let magnitude = sample.unsigned_abs().min(32635) + 132;
    let exponent = magnitude.ilog2() - 7;
    let mantissa = (magnitude >> (exponent + 3)) & 15;
    let sign = if sample < 0 { 0x80 } else { 0 };
    !(sign | (exponent as u8) << 4 | mantissa as u8)
}

// Two cascaded low-pass sections (fourth-order Butterworth, 250 Hz at
// 48 kHz). Filter before decimating so high frequencies don't alias into
// the grips. Keep the history across both mixer and HID packet boundaries.
#[derive(Default)]
struct Filter {
    state: [[[f32; 2]; 2]; 2],
    tones: MotorTones,
    compressor: Compressor,
}

// Link both grips so a quiet engine keeps its stereo balance. Follow peaks
// immediately, then let the envelope fall over 60 ms between cycles.
#[derive(Default)]
struct Compressor {
    envelope: f32,
    lift: f32,
}

impl Compressor {
    fn gain(&mut self, peak: f32, stride: usize) -> f32 {
        let seconds = stride as f32 / 48000.0;
        self.envelope = peak.max(self.envelope * (1.0 - seconds / 0.060));
        if self.envelope <= 0.001 {
            *self = Self::default();
            return 1.0;
        }

        // 2:1 upward compression below 36% of full scale, capped at 3x.
        // Fade out near the noise floor. Give sustained effects 35 ms to
        // build up, but drop the extra gain immediately on a loud impact.
        let activity = ((self.envelope - 0.001) / 0.004).min(1.0);
        let target = ((0.36 / self.envelope).sqrt().clamp(1.0, 3.0) - 1.0) * activity;
        self.lift = (self.lift + (target - self.lift) * (seconds / 0.035)).min(target);
        1.0 + self.lift
    }
}

// Some hits have motor levels but no PadHaptics waveform. Keep the two
// oscillators continuous across reports and duck them together whenever
// either grip has a distinct waveform, including across its zero crossings.
#[derive(Default)]
struct MotorTones {
    phase: [f32; 2],
    quiet_frames: usize,
    level: [f32; 2],
}

impl MotorTones {
    fn mix(&mut self, pcm: [f32; 2], motors: [f32; 2], stride: usize, strength: f32) -> [f32; 2] {
        if pcm[0].abs().max(pcm[1].abs()) > 0.01 {
            self.quiet_frames = 0;
        } else {
            self.quiet_frames = (self.quiet_frames + stride).min(480);
        }
        let mut out = pcm.map(|v| v * strength);
        for side in 0..2 {
            // Wait 10 ms after a waveform, then ramp over 4 ms to avoid clicks.
            let target = if self.quiet_frames == 480 {
                motors[side].min(strength)
            } else {
                0.0
            };
            let step = stride as f32 / 192.0;
            self.level[side] += (target - self.level[side]).clamp(-step, step);
            if self.level[side] > 0.0 {
                let phase = &mut self.phase[side];
                out[side] += self.level[side] * (std::f32::consts::TAU * *phase).sin();
                *phase = (*phase + [115.0, 155.0][side] * stride as f32 / 48000.0).fract();
            }
        }
        out
    }
}

impl Filter {
    fn next(&mut self, mut sample: [f32; 2]) -> [f32; 2] {
        for (stage, [b, a1, a2]) in self.state.iter_mut().zip([
            [0.00025985134, -1.9402775, 0.9413169],
            [0.00026439576, -1.97421, 0.9752676],
        ]) {
            for (value, [z1, z2]) in sample.iter_mut().zip(stage) {
                let x = if value.is_finite() {
                    value.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                *value = b * x + *z1;
                *z1 = 2.0 * b * x - a1 * *value + *z2;
                *z2 = b * x - a2 * *value;
            }
        }
        sample
    }

    // Report 0x88 has two fixed 31-byte areas, even for 30-byte s16 payloads.
    fn packet(&mut self, format: Format, input: &[[f32; 2]], strength: f32) -> ([u8; 64], bool) {
        let mut packet = [0; 64];
        packet[0] = 0x88;
        packet[1] = match format {
            Format::Cable => 30,
            Format::Receiver => 31,
        };
        let mut audible = false;
        // A motor request alone stays on Steam Input until HD playback takes over.
        let levels = if PLAYING.load(Ordering::Acquire) != 0 {
            MOTORS.load(Ordering::Relaxed)
        } else {
            0
        };
        let motors =
            [(levels >> 16) as u16, levels as u16].map(|v| f32::from(v) / f32::from(u16::MAX));
        for (i, chunk) in input.chunks_exact(format.stride()).enumerate() {
            let mut filtered = [0.0; 2];
            for &sample in chunk {
                filtered = self.next(sample);
            }
            let gain = grip_gain(filtered);
            let pcm = filtered.map(|v| v * gain);
            let mixed = self.tones.mix(pcm, motors, format.stride(), strength);
            // Detect activity before compression so it cannot extend an idle
            // stream. Measure relative to the player's chosen strength.
            let peak = mixed[0].abs().max(mixed[1].abs());
            audible |= (peak * 32768.0).round() > 4.0;
            let gain = self
                .compressor
                .gain(peak / strength.max(f32::EPSILON), format.stride());
            for (offset, level) in [2, 33].into_iter().zip(mixed) {
                let s = ((level * gain).clamp(-strength, strength) * 32768.0).round() as i16;
                match format {
                    Format::Cable => {
                        let at = offset + i * 2;
                        packet[at..at + 2].copy_from_slice(&s.to_le_bytes());
                    }
                    Format::Receiver => packet[offset + i] = mu_law(s),
                }
            }
        }
        (packet, audible)
    }
}

// Give quiet detail twice the DualSense mix's +8 dB gain. Above 75% of full
// scale, ease both grips toward the limit together to preserve the stereo
// balance. Apply the player's strength afterwards so it still caps peaks.
fn grip_gain([left, right]: [f32; 2]) -> f32 {
    const BOOST: f32 = 2.0 * 2.511_886_4;
    let peak = left.abs().max(right.abs());
    let boosted = peak * BOOST;
    if boosted <= 0.75 {
        BOOST
    } else {
        (1.0 - 0.0625 / (boosted - 0.5)) / peak
    }
}

// These are HID *output* reports. Feature command 0x86 has a different
// meaning. Target 2 selects the two internal actuators, never the trackpads.
const BOTH: u8 = 0b11;

fn report(mut file: &File, bytes: &[u8]) -> io::Result<()> {
    if file.write(bytes)? != bytes.len() {
        return Err(io::ErrorKind::WriteZero.into());
    }
    Ok(())
}

pub(crate) fn stop() {
    release(BOTH);
}

fn release(grips: u8) {
    PLAYING.store(0, Ordering::Release);
    set_motors((0, 0));
    if let Some(file) = OUTPUT.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let target = match grips {
            1 => 0,
            2 => 1,
            BOTH => 2,
            _ => return,
        };
        let _ = report(&file, &[0x86, 1, target, 0]);
    }
}

struct Stream {
    node: SteamClient,
    format: Format,
    filter: Filter,
    last_effect: Option<Instant>,
    started: Instant,
    deadline: Instant,
}

impl Drop for Stream {
    fn drop(&mut self) {
        CAPTURING.store(false, Ordering::Release);
        stop();
    }
}

impl Stream {
    fn new(node: SteamClient) -> Self {
        let format = if node.product == 0x1302 {
            Format::Cable
        } else {
            Format::Receiver
        };
        let mut audio = AUDIO.lock().unwrap_or_else(|e| e.into_inner());
        audio.clear();
        audio.reserve(LIMIT);
        CAPTURING.store(true, Ordering::Release);
        Self {
            node,
            format,
            filter: Filter::default(),
            last_effect: None,
            started: Instant::now(),
            deadline: Instant::now(),
        }
    }

    fn tick(&mut self, input: &mut Interface, wanted: u32) -> io::Result<Duration> {
        let file = &input.file;
        let count = self.format.frames() * self.format.stride();
        let mut samples = [[0.0; 2]; 31 * 12];
        let samples = &mut samples[..count];
        {
            let mut audio = AUDIO.lock().unwrap_or_else(|e| e.into_inner());
            if audio.len() < count && self.last_effect.is_none() {
                return Ok(Duration::from_millis(2));
            }
            let n = count.min(audio.len());
            for (dst, src) in samples.iter_mut().zip(audio.drain(..n)) {
                *dst = src;
            }
        }
        let strength = f32::from_bits(STRENGTH.load(Ordering::Relaxed));
        let (packet, audible) = self.filter.packet(self.format, samples, strength);
        let now = Instant::now();
        if audible {
            if self.last_effect.is_none() {
                let output = file.try_clone()?;
                crate::sys::ensure_exit_flush();
                let mut held = OUTPUT.lock().unwrap_or_else(|e| e.into_inner());
                input.status = Status::default();
                report(file, &self.format.enable())?;
                *held = Some(output);
                self.started = now;
                self.deadline = now;
            }
            self.last_effect = Some(now);
        } else if self
            .last_effect
            .is_some_and(|last| last.elapsed() >= Duration::from_secs(2))
        {
            stop();
            self.last_effect = None;
        }
        if self.last_effect.is_some() {
            if input.status.rejected != 0
                || (!input.status.ready() && self.started.elapsed() > Duration::from_millis(100))
            {
                // An enable can succeed before its acknowledgement arrives.
                // Only a refusal tells us to leave another producer's grip alone.
                release(BOTH & !input.status.rejected);
                return Err(if input.status.rejected != 0 {
                    io::Error::other("controller rejected grip playback")
                } else {
                    io::Error::new(io::ErrorKind::TimedOut, "grip acknowledgement timed out")
                });
            }
            report(file, &packet)?;
            if input.status.ready() {
                PLAYING.store(wanted, Ordering::Release);
            }
        }
        self.deadline = (self.deadline + self.format.period()).max(now);
        Ok(self.deadline.saturating_duration_since(Instant::now()))
    }
}

// Keep the last outcome across retries. Pairing alone is not recovery:
// both grips must acknowledge the stream before the same failure can recur.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Feedback {
    Paired,
    Streaming,
    Idle,
    Unavailable(&'static str),
    Failed(io::ErrorKind),
}

#[derive(Default)]
struct FeedbackLog(Option<(u32, Feedback)>);

impl FeedbackLog {
    fn changed(&mut self, wanted: u32, next: Feedback) -> bool {
        if let Some((slot, last)) = self.0
            && slot == wanted
            && (next == Feedback::Paired || next == last)
        {
            return false;
        }
        if next == Feedback::Idle && self.0 != Some((wanted, Feedback::Streaming)) {
            return false;
        }
        self.0 = Some((wanted, next));
        true
    }

    fn unavailable(&mut self, wanted: u32, reason: &'static str) {
        if self.changed(wanted, Feedback::Unavailable(reason)) {
            tracing::warn!(
                slot = wanted - 1,
                reason,
                "Steam Controller HD haptics unavailable, falling back to standard rumble"
            );
        }
    }
}

fn run() {
    let mut log = FeedbackLog::default();
    loop {
        let wanted = WANTED.load(Ordering::Acquire);
        if enabled() && wanted != 0 {
            if let Err(error) = serve(wanted, &mut log)
                && log.changed(wanted, Feedback::Failed(error.kind()))
            {
                tracing::warn!(slot = wanted - 1, %error, "Steam Controller HD haptics failed, falling back to standard rumble");
            }
        } else {
            log = FeedbackLog::default();
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

fn serve(wanted: u32, log: &mut FeedbackLog) -> io::Result<()> {
    let mut inputs = Vec::<Interface>::new();
    let mut stream = None::<Stream>;
    let mut rescan = Instant::now();
    // Newly opened Puck slots need time to deliver their first input report.
    let initial_wait = rescan + Duration::from_millis(250);
    while enabled() && WANTED.load(Ordering::Acquire) == wanted {
        let now = Instant::now();
        if now >= rescan {
            if !paired(wanted) {
                // A receiver may be plugged in while a different pad is in use.
                if log.0.is_some_and(|(slot, _)| slot == wanted) {
                    log.unavailable(
                        wanted,
                        "Steam Input metadata no longer identifies a unique Steam Controller",
                    );
                }
                return Ok(());
            }
            scan(&mut inputs)?;
            rescan = now + Duration::from_secs(1);
        }
        for input in &mut inputs {
            input.poll(now)?;
        }
        let mut live = inputs.iter_mut().filter(|i| {
            i.last
                .is_some_and(|t| t.elapsed() < Duration::from_millis(250))
        });
        let input = match (live.next(), live.next()) {
            (Some(input), None) => input,
            (first, _) => {
                if stream.take().is_some() || now >= initial_wait {
                    let reason = if first.is_some() {
                        "multiple controllers are reporting"
                    } else if inputs.is_empty() {
                        "no compatible USB or receiver interface"
                    } else {
                        "no live controller reports"
                    };
                    log.unavailable(wanted, reason);
                }
                std::thread::sleep(Duration::from_millis(20));
                continue;
            }
        };
        if stream.as_ref().is_some_and(|s| s.node != input.client) {
            stream = None;
            log.unavailable(wanted, "controller interface changed");
        }
        let player = stream.get_or_insert_with(|| {
            if log.changed(wanted, Feedback::Paired) {
                tracing::info!(path = %input.client.node.display(), slot = wanted - 1, "Steam Controller grips paired with Steam Input");
            }
            Stream::new(input.client.clone())
        });
        let wait = player.tick(input, wanted)?;
        if PLAYING.load(Ordering::Acquire) == wanted {
            if log.changed(wanted, Feedback::Streaming) {
                tracing::info!(slot = wanted - 1, path = %input.client.node.display(),
                    rate_hz = 48000 / player.format.stride(), "Steam Controller HD haptics active");
            }
        } else if player.last_effect.is_none() && log.changed(wanted, Feedback::Idle) {
            tracing::info!(
                slot = wanted - 1,
                "Steam Controller HD haptics idle, returning to standard rumble"
            );
        }
        std::thread::sleep(wait);
    }
    Ok(())
}
