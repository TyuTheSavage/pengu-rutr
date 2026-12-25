//! `dev.audio_capture`: records what the title plays, 48 kHz stereo 16-bit. The samples are taken
//! where the title's streams hand them to their sinks (`AudioSink::write_f32`), with each sink's
//! volume, so only our own sound is in the file and no sound server is needed. Stretches where
//! nothing was played are written as silence, so the file keeps real time.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{self, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use pengvin_probe::Mutex;

use super::lock;
use super::sink::{AudioSink, AudioSpec, f32_to_i16, remap_channels_f32};

const RATE: u32 = 48_000;
const FRAME_BYTES: usize = 4;
const MAX_FRAMES: u64 = (u32::MAX as u64 - 36) / FRAME_BYTES as u64;
const QUEUE_FRAMES: u64 = RATE as u64 * 5;
/// A stream that is further behind the clock than this ran dry: its next samples start now.
const DRY: u64 = RATE as u64 / 50;

/// The streams mixed on one clock, counted in frames since the recording began.
#[derive(Default)]
struct Mix {
    /// Frames already in the file.
    written: u64,
    /// Stereo samples not yet in the file, from frame `written` on.
    pending: VecDeque<f32>,
    /// Where each sink's next samples go.
    next: HashMap<u64, u64>,
}

impl Mix {
    fn add(&mut self, sink: u64, now: u64, stereo: &[f32]) -> bool {
        let mut at = self.next.get(&sink).copied().unwrap_or(now);
        if at + DRY < now {
            at = now;
        }
        let at = at.max(self.written);
        if at - self.written + stereo.len() as u64 / 2 > QUEUE_FRAMES {
            return false;
        }
        let from = (at - self.written) as usize * 2;
        if self.pending.len() < from + stereo.len() {
            self.pending.resize(from + stereo.len(), 0.0);
        }
        for (to, sample) in self.pending.range_mut(from..).zip(stereo) {
            *to += sample;
        }
        self.next.insert(sink, at + stereo.len() as u64 / 2);
        true
    }

    /// The samples up to frame `until`, as the file takes them.
    fn take(&mut self, until: u64) -> Vec<u8> {
        let frames = until.min(MAX_FRAMES).saturating_sub(self.written).min(QUEUE_FRAMES);
        let mut bytes = Vec::with_capacity(frames as usize * FRAME_BYTES);
        for _ in 0..frames * 2 {
            let sample = self.pending.pop_front().unwrap_or(0.0);
            bytes.extend_from_slice(&f32_to_i16(sample).to_le_bytes());
        }
        self.written += frames;
        self.next.retain(|_, next| *next > self.written);
        bytes
    }
}

fn header(frames: u64) -> [u8; 44] {
    let data = (frames.min(MAX_FRAMES) * FRAME_BYTES as u64) as u32;
    let mut h = [0u8; 44];
    let fields: [(&[u8], usize); 11] = [
        (b"RIFF", 0),
        (&(36 + data).to_le_bytes(), 4),
        (b"WAVEfmt ", 8),
        (&16u32.to_le_bytes(), 16),
        (&1u16.to_le_bytes(), 20),
        (&2u16.to_le_bytes(), 22),
        (&RATE.to_le_bytes(), 24),
        (&(RATE * FRAME_BYTES as u32).to_le_bytes(), 28),
        (&(FRAME_BYTES as u16).to_le_bytes(), 32),
        (&16u16.to_le_bytes(), 34),
        (b"data", 36),
    ];
    for (bytes, at) in fields {
        h[at..at + bytes.len()].copy_from_slice(bytes);
    }
    h[40..].copy_from_slice(&data.to_le_bytes());
    h
}

/// Appends `bytes` and writes the sizes: the file is whole at any time, as runs end by being
/// killed.
fn append(file: &mut File, bytes: &[u8], frames: u64) -> io::Result<()> {
    let before = frames * FRAME_BYTES as u64 - bytes.len() as u64;
    file.seek(SeekFrom::Start(44 + before))?;
    file.write_all(bytes)?;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(&header(frames))
}

struct Recorder {
    began: Instant,
    mix: Mutex<Option<Mix>>,
}

impl Recorder {
    fn now(&self) -> u64 {
        (self.began.elapsed().as_micros() * u128::from(RATE) / 1_000_000) as u64
    }
}

static RECORDER: OnceLock<Recorder> = OnceLock::new();

/// Starts recording to `path`. Before this, and on a second call, nothing changes.
pub fn start(path: PathBuf) {
    let mut first = false;
    let recorder = RECORDER.get_or_init(|| {
        first = true;
        Recorder {
            began: Instant::now(),
            mix: Mutex::new(Some(Mix::default())),
        }
    });
    if !first {
        return;
    }
    let write = move || {
        let result = recorder.record(&path);
        recorder.stop();
        if let Err(error) = result {
            tracing::warn!(%error, "audio capture stopped");
        }
    };
    if let Err(error) = pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Background, "pengvin audio capture", 0, write) {
        recorder.stop();
        tracing::warn!(%error, "audio capture not started");
    }
}

impl Recorder {
    fn stop(&self) {
        *lock(&self.mix) = None;
    }

    fn record(&self, path: &std::path::Path) -> io::Result<()> {
        let mut file = File::create_new(path)?;
        append(&mut file, &[], 0)?;
        tracing::info!(path = %path.display(), "recording the title's audio");
        loop {
            std::thread::sleep(Duration::from_millis(100));
            let (bytes, frames) = {
                let mut slot = lock(&self.mix);
                let Some(mix) = slot.as_mut() else { return Ok(()) };
                (mix.take(self.now()), mix.written)
            };
            append(&mut file, &bytes, frames)?;
            if frames == MAX_FRAMES {
                tracing::warn!("audio capture reached the WAV size limit");
                return Ok(());
            }
        }
    }
}

/// Records the frames the sink accepted, at its volume.
pub(super) fn played(sink: &AudioSink, spec: AudioSpec, interleaved: &[f32]) {
    let Some(recorder) = RECORDER.get() else {
        return;
    };
    if spec.sample_rate != RATE {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(rate = spec.sample_rate, "audio capture: a stream that is not 48 kHz is left out");
        });
        return;
    }
    let mut slot = lock(&recorder.mix);
    let Some(mix) = slot.as_mut() else { return };
    let mut stereo = vec![0.0; interleaved.len() / usize::from(spec.channels) * 2];
    remap_channels_f32(interleaved, spec.channels, &mut stereo, 2);
    super::sink::apply_volume_and_mute(&mut stereo, sink.volume(), sink.is_muted());
    if !mix.add(sink.id(), recorder.now(), &stereo) {
        *slot = None;
        tracing::warn!("audio capture stopped: more than five seconds of audio queued");
    }
}
