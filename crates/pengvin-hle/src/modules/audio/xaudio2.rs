#![allow(non_snake_case)]

use pengvin_probe::{Condvar, Mutex, MutexGuard};
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, Weak};
use std::time::Duration;

use pengvin_win32::com::{E_NOTIMPL, E_POINTER, Guid};

use super::lock;
use super::sink::{AudioSink, AudioSpec, SampleFormat, SinkBackend};
use super::wasapi::{
    E_INVALIDARG, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, KSDATAFORMAT_SUBTYPE_PCM, Live,
    WAVE_FORMAT_EXTENSIBLE, WAVE_FORMAT_IEEE_FLOAT, WAVE_FORMAT_PCM, query_interface,
};

mod matrix;
use crate::modules::xgameruntime::{HRESULT, S_OK};

pub const XAUDIO2_E_INVALID_CALL: HRESULT = 0x8896_0001_u32 as i32;
pub const XAUDIO2_E_DEVICE_INVALIDATED: HRESULT = 0x8896_0004_u32 as i32;

use super::census::{REFUSED_EFFECTS, REFUSED_FORMAT, REFUSED_WMA};

pub fn refused_calls() -> u64 {
    super::census::xaudio2_refused()
}

fn refuse(why: usize) {
    super::census::xaudio2_refuse(why);
}

/// Writes `value` to an out-parameter of a method the title called: `E_POINTER` if null, else
/// `S_OK`. Only for a pointer the title passed to one of our exports or COM methods, which their
/// contract makes room for a `T`.
pub(crate) fn title_out<T>(at: *mut T, value: T) -> HRESULT {
    if at.is_null() {
        return E_POINTER;
    }
    // SAFETY: non-null, and room for a `T` per the title's contract (this fn's doc); written
    // unaligned, as the title's structures may be packed.
    unsafe { at.write_unaligned(value) };
    S_OK
}

/// Reads an in-parameter of a method the title called, `None` if null. As [`title_out`]: only for
/// a pointer the title passed to one of our exports or COM methods, which points at a `T`.
pub(crate) fn title_in<T: Copy>(at: *const T) -> Option<T> {
    // SAFETY: checked non-null; a `T` per the title's contract (this fn's doc), read unaligned as
    // the title's structures may be packed.
    (!at.is_null()).then(|| unsafe { at.read_unaligned() })
}

/// A copy of the `n` values of an array the title passed, `None` if null. As [`title_in`]: only
/// for a pointer the title passed to one of this file's methods, which holds `n` aligned `T`s.
fn title_array<T: Copy>(at: *const T, n: usize) -> Option<Vec<T>> {
    // SAFETY: checked non-null; `n` aligned `T`s per the title's contract (this fn's doc).
    (!at.is_null()).then(|| unsafe { std::slice::from_raw_parts(at, n) }.to_vec())
}

/// Copies `values` to an array the title passed room for: `E_POINTER` if null, else `S_OK`. As
/// [`title_out`]: only for a pointer the title passed to one of this file's methods, which makes
/// room for `values.len()` `T`s.
fn title_out_array<T: Copy>(at: *mut T, values: &[T]) -> HRESULT {
    if at.is_null() {
        return E_POINTER;
    }
    // SAFETY: non-null, and room for `values.len()` `T`s per the method's contract (this fn's
    // doc); a title array does not overlap our `values`.
    unsafe { ptr::copy_nonoverlapping(values.as_ptr(), at, values.len()) };
    S_OK
}

fn invalid(why: std::fmt::Arguments) -> HRESULT {
    tracing::warn!("XAudio2: {why}; E_INVALIDARG");
    E_INVALIDARG
}

fn done(result: Result<(), HRESULT>) -> HRESULT {
    result.err().unwrap_or(S_OK)
}

pub const IID_IXAUDIO2: Guid = Guid::from_fields(
    0x2B02_E3CF,
    0x2E0B,
    0x4EC3,
    [0xBE, 0x45, 0x1B, 0x2A, 0x3F, 0xE7, 0x21, 0x0D],
);

pub const VOICE_NOPITCH: u32 = 0x2;
pub const VOICE_NOSRC: u32 = 0x4;
pub const VOICE_USEFILTER: u32 = 0x8;
pub const SEND_USEFILTER: u32 = 0x80;
pub const END_OF_STREAM: u32 = 0x40;
pub const VOICE_NOSAMPLESPLAYED: u32 = 0x100;
pub const LOOP_INFINITE: u32 = 255;
const MAX_LOOP_COUNT: u32 = 254;
const MAX_QUEUED_BUFFERS: usize = 64;
const MAX_CHANNELS: u32 = 64;
const MAX_MASTER_CHANNELS: u32 = 8;
const MIN_RATE: u32 = 1_000;
const MAX_RATE: u32 = 200_000;
const MIN_RATIO: f32 = 1.0 / 1024.0;
const MAX_RATIO: f32 = 1024.0;
const MAX_FILTER_FREQUENCY: f32 = 1.0;
const MAX_FILTER_ONE_OVER_Q: f32 = 1.5;
const MAX_VOLUME: f32 = 16_777_216.0;
const DEFAULT_RATE: u32 = 48_000;
const QUANTUM_MS: u32 = 10;

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct WaveFormatEx {
    pub tag: u16,
    pub channels: u16,
    pub rate: u32,
    pub bytes_per_second: u32,
    pub block_align: u16,
    pub bits: u16,
    pub extra: u16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct WaveFormatExtensible {
    pub format: WaveFormatEx,
    pub valid_bits: u16,
    pub channel_mask: u32,
    pub sub_format: Guid,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct Buffer {
    pub flags: u32,
    pub audio_bytes: u32,
    pub audio_data: *const u8,
    pub play_begin: u32,
    pub play_length: u32,
    pub loop_begin: u32,
    pub loop_length: u32,
    pub loop_count: u32,
    pub context: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub struct VoiceState {
    pub context: usize,
    pub buffers_queued: u32,
    pub samples_played: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VoiceDetails {
    pub creation_flags: u32,
    pub active_flags: u32,
    pub input_channels: u32,
    pub input_sample_rate: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct SendDescriptor {
    pub flags: u32,
    pub output: *mut VoiceObject,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct VoiceSends {
    pub count: u32,
    pub sends: *const SendDescriptor,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct EffectChain {
    pub count: u32,
    pub descriptors: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FilterParameters {
    pub kind: u32,
    pub frequency: f32,
    pub one_over_q: f32,
}

#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub struct PerformanceData {
    pub audio_cycles: u64,
    pub total_cycles: u64,
    pub min_cycles_per_quantum: u32,
    pub max_cycles_per_quantum: u32,
    pub memory_bytes: u32,
    pub latency_samples: u32,
    pub glitches: u32,
    pub active_source_voices: u32,
    pub total_source_voices: u32,
    pub active_submix_voices: u32,
    pub active_resamplers: u32,
    pub active_matrix_mixes: u32,
    pub active_xma_source_voices: u32,
    pub active_xma_streams: u32,
}

const _: () = {
    assert!(size_of::<WaveFormatEx>() == 18);
    assert!(size_of::<WaveFormatExtensible>() == 40);
    assert!(size_of::<Buffer>() == 44);
    assert!(std::mem::offset_of!(Buffer, audio_data) == 8);
    assert!(std::mem::offset_of!(Buffer, context) == 36);
    assert!(size_of::<VoiceState>() == 20);
    assert!(std::mem::offset_of!(VoiceState, buffers_queued) == 8);
    assert!(std::mem::offset_of!(VoiceState, samples_played) == 12);
    assert!(size_of::<SendDescriptor>() == 12);
    assert!(size_of::<VoiceSends>() == 12);
    assert!(size_of::<PerformanceData>() == 64);
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Encoding {
    Int(u16),
    Float,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Format {
    encoding: Encoding,
    channels: u32,
    rate: u32,
    block: u32,
}

impl Format {
    pub fn pcm16(channels: u32, rate: u32) -> Format {
        Format {
            encoding: Encoding::Int(16),
            channels,
            rate,
            block: channels * 2,
        }
    }

    fn read(format: *const WaveFormatEx) -> Result<Format, HRESULT> {
        let f = title_in(format).ok_or(E_POINTER)?;
        let (tag, bits) = (f.tag, f.bits);
        let int = matches!(bits, 8 | 16 | 24 | 32);
        // `extra >= 22` says the title's format is a whole `WAVEFORMATEXTENSIBLE`.
        let sub = (tag == WAVE_FORMAT_EXTENSIBLE && f.extra >= 22)
            .then(|| title_in(format.cast::<WaveFormatExtensible>()))
            .flatten()
            .map(|x| (x.sub_format, x.valid_bits));
        let encoding = match (tag, sub) {
            (WAVE_FORMAT_PCM, _) if int => Encoding::Int(bits),
            (WAVE_FORMAT_IEEE_FLOAT, _) if bits == 32 => Encoding::Float,
            (_, Some((s, valid))) if s == KSDATAFORMAT_SUBTYPE_PCM && int && valid <= bits => {
                Encoding::Int(bits)
            }
            (_, Some((s, _))) if s == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT && bits == 32 => {
                Encoding::Float
            }
            _ => {
                tracing::warn!(
                    tag = format_args!("{tag:#x}"),
                    bits,
                    sub = ?sub.map(|(s, _)| s),
                    "XAudio2: a source format this engine does not decode"
                );
                refuse(REFUSED_FORMAT);
                return Err(E_INVALIDARG);
            }
        };
        let channels = u32::from(f.channels);
        let rate = f.rate;
        let block = u32::from(f.block_align);
        if !(1..=MAX_CHANNELS).contains(&channels)
            || !(MIN_RATE..=MAX_RATE).contains(&rate)
            || block != channels * u32::from(bits / 8)
        {
            return Err(invalid(format_args!(
                "a source format of {channels} channels at {rate} Hz, {bits} bits, block align {block}"
            )));
        }
        Ok(Format {
            encoding,
            channels,
            rate,
            block,
        })
    }

    fn sample(&self, data: usize, frame: u64, channel: u32) -> f32 {
        let at = data + (frame * u64::from(self.block)) as usize;
        // SAFETY: `data` is the title's buffer of `total` frames (`Queued::from`), live until its
        // OnBufferEnd; the only caller, `pull`, asks `frame < end <= total` and `channel <
        // channels`.
        unsafe {
            match self.encoding {
                Encoding::Int(8) => {
                    (f32::from(*(at as *const u8).add(channel as usize)) - 128.0) / 128.0
                }
                Encoding::Int(16) => {
                    f32::from((at as *const i16).add(channel as usize).read_unaligned()) / 32_768.0
                }
                Encoding::Int(24) => {
                    let p = (at as *const u8).add(channel as usize * 3);
                    let v = i32::from_le_bytes([0, *p, *p.add(1), *p.add(2)]) >> 8;
                    v as f32 / 8_388_608.0
                }
                Encoding::Int(_) => {
                    (at as *const i32).add(channel as usize).read_unaligned() as f32
                        / (1u32 << 31) as f32
                }
                Encoding::Float => (at as *const f32).add(channel as usize).read_unaligned(),
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Queued {
    data: usize,
    end: u64,
    loop_begin: u64,
    loop_end: u64,
    loops: u32,
    context: usize,
    flags: u32,
    cursor: u64,
    started: bool,
}

impl Queued {
    fn from(buffer: &Buffer, format: &Format) -> Result<Queued, HRESULT> {
        let (bytes, data) = (buffer.audio_bytes, buffer.audio_data);
        if bytes % format.block != 0 || (bytes != 0 && data.is_null()) {
            return Err(XAUDIO2_E_INVALID_CALL);
        }
        let total = u64::from(bytes / format.block);
        let begin = u64::from(buffer.play_begin);
        let end = match buffer.play_length {
            0 => total,
            n => begin + u64::from(n),
        };
        if begin > end || end > total {
            return Err(XAUDIO2_E_INVALID_CALL);
        }
        let loops = buffer.loop_count;
        let (loop_begin, loop_end) = if loops == 0 {
            (begin, end)
        } else {
            let loop_begin = u64::from(buffer.loop_begin);
            let loop_end = match buffer.loop_length {
                0 => end,
                n => loop_begin + u64::from(n),
            };
            if (loops > MAX_LOOP_COUNT && loops != LOOP_INFINITE)
                || loop_begin >= loop_end
                || loop_end > end
            {
                return Err(XAUDIO2_E_INVALID_CALL);
            }
            (loop_begin, loop_end)
        };
        Ok(Queued {
            data: data as usize,
            end,
            loop_begin,
            loop_end,
            loops,
            context: buffer.context as usize,
            flags: buffer.flags,
            cursor: begin,
            started: false,
        })
    }

    fn stop(&self) -> u64 {
        if self.loops > 0 {
            self.loop_end
        } else {
            self.end
        }
    }

    fn frames_left(&self) -> u64 {
        if self.loops == LOOP_INFINITE {
            return u64::MAX / 4;
        }
        let looped = u64::from(self.loops) * (self.loop_end - self.loop_begin);
        self.stop().saturating_sub(self.cursor) + looped + (self.end - self.stop())
    }
}

#[derive(Clone, Debug)]
struct Filter {
    params: FilterParameters,
    low: Vec<f32>,
    band: Vec<f32>,
}

impl Filter {
    fn new(channels: u32) -> Filter {
        Filter {
            params: FilterParameters {
                kind: 0,
                frequency: MAX_FILTER_FREQUENCY,
                one_over_q: 1.0,
            },
            low: vec![0.0; channels as usize],
            band: vec![0.0; channels as usize],
        }
    }

    fn valid(p: &FilterParameters) -> bool {
        p.kind <= 5
            && (0.0..=MAX_FILTER_FREQUENCY).contains(&p.frequency)
            && p.one_over_q > 0.0
            && p.one_over_q <= MAX_FILTER_ONE_OVER_Q
    }

    fn bypassed(&self) -> bool {
        self.params.kind == 0 && self.params.frequency >= MAX_FILTER_FREQUENCY
    }

    fn run(&mut self, frames: &mut [f32], channels: usize) {
        if self.bypassed() {
            return;
        }
        let FilterParameters {
            kind,
            frequency: f,
            one_over_q: q,
        } = self.params;
        for frame in frames.chunks_exact_mut(channels) {
            for (c, x) in frame.iter_mut().enumerate() {
                let (low, band) = (&mut self.low[c], &mut self.band[c]);
                *x = match kind {
                    4 => {
                        *low += f * (*x - *low);
                        *low
                    }
                    5 => {
                        *low += f * (*x - *low);
                        *x - *low
                    }
                    _ => {
                        *low += f * *band;
                        let high = *x - *low - q * *band;
                        *band += f * high;
                        match kind {
                            0 => *low,
                            1 => *band,
                            2 => high,
                            _ => high + *low,
                        }
                    }
                };
            }
        }
    }
}

#[derive(Clone, Debug)]
struct Route {
    to: u64,
    matrix: Vec<f32>,
    filter: Option<Filter>,
}

#[derive(Debug)]
struct Source {
    format: Format,
    queue: VecDeque<Queued>,
    running: bool,
    ratio: f32,
    max_ratio: f32,
    played: u64,
    a: Vec<f32>,
    b: Vec<f32>,
    t: f64,
    primed: bool,
    callback: usize,
}

#[derive(Debug)]
enum Kind {
    Source(Box<Source>),
    Submix { stage: u32 },
    Master { mask: u32 },
}

impl Kind {
    fn vtable(&self) -> usize {
        let table: &[*const ()] = match self {
            Kind::Source(_) => &SOURCE_VTBL.0,
            Kind::Submix { .. } => &SUBMIX_VTBL.0,
            Kind::Master { .. } => &MASTER_VTBL.0,
        };
        table.as_ptr() as usize
    }
}

#[derive(Debug)]
struct Voice {
    kind: Kind,
    flags: u32,
    channels: u32,
    rate: u32,
    volume: f32,
    channel_volumes: Vec<f32>,
    routes: Vec<Route>,
    filter: Option<Filter>,
}

impl Voice {
    fn new(kind: Kind, flags: u32, channels: u32, rate: u32) -> Voice {
        Voice {
            kind,
            flags,
            channels,
            rate,
            volume: 1.0,
            channel_volumes: vec![1.0; channels as usize],
            routes: Vec::new(),
            filter: (flags & VOICE_USEFILTER != 0).then(|| Filter::new(channels)),
        }
    }

    fn new_source(format: Format, flags: u32, max_ratio: f32, callback: usize) -> Voice {
        let silence = vec![0.0; format.channels as usize];
        let source = Source {
            format,
            queue: VecDeque::new(),
            running: false,
            ratio: 1.0,
            max_ratio: max_ratio.clamp(MIN_RATIO, MAX_RATIO),
            played: 0,
            a: silence.clone(),
            b: silence,
            t: 0.0,
            primed: false,
            callback,
        };
        Voice::new(
            Kind::Source(Box::new(source)),
            flags,
            format.channels,
            format.rate,
        )
    }

    fn as_source(&mut self) -> Option<&mut Source> {
        match &mut self.kind {
            Kind::Source(s) => Some(s),
            _ => None,
        }
    }

    fn filter(&mut self, route: Option<usize>) -> Option<&mut Filter> {
        match route {
            Some(r) => self.routes.get_mut(r)?.filter.as_mut(),
            None => self.filter.as_mut(),
        }
    }

    fn gain(&self, signal: &mut [f32]) {
        for frame in signal.chunks_exact_mut(self.channels as usize) {
            for (x, gain) in frame.iter_mut().zip(&self.channel_volumes) {
                *x *= self.volume * gain;
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    PassStart(usize, u32),
    PassEnd(usize),
    StreamEnd(usize),
    BufferStart(usize, usize),
    BufferEnd(usize, usize),
    LoopEnd(usize, usize),
}

type Op = Box<dyn FnOnce(&mut Voice) + Send>;

#[derive(Default)]
pub struct Graph {
    voices: BTreeMap<u64, Voice>,
    objects: HashMap<usize, u64>,
    next: u64,
    master: Option<u64>,
    sink: Option<AudioSink>,
    running: bool,
    quit: bool,
    stopped: bool,
    engine_callbacks: Vec<usize>,
    pending: Vec<(u32, u64, Op)>,
    flushed: Vec<(u64, Event)>,
}

pub fn default_matrix(src: u32, dst: u32) -> Vec<f32> {
    let (s, d) = (src as usize, dst as usize);
    if (1..=8).contains(&s) && (1..=8).contains(&d) && !matrix::DEFAULTS[s - 1][d - 1].is_empty() {
        return matrix::DEFAULTS[s - 1][d - 1].to_vec();
    }
    let mut m = vec![0.0; s * d];
    if s == d {
        (0..s).for_each(|i| m[i * s + i] = 1.0);
    } else if s == 1 {
        (0..d.min(2)).for_each(|o| m[o] = 1.0);
    } else if d == 1 {
        m.iter_mut().for_each(|v| *v = 1.0 / s as f32);
    } else {
        (0..s.min(d)).for_each(|i| m[i * s + i] = 1.0);
    }
    m
}

impl Source {
    fn step(&self, out_rate: u32) -> f64 {
        f64::from(self.format.rate) * f64::from(self.ratio) / f64::from(out_rate)
    }

    fn pull(&mut self, events: &mut Vec<Event>) -> Option<Vec<f32>> {
        let callback = self.callback;
        loop {
            let q = self.queue.front_mut()?;
            if !q.started {
                q.started = true;
                events.push(Event::BufferStart(callback, q.context));
            }
            if q.cursor >= q.stop() {
                if q.loops > 0 {
                    q.cursor = q.loop_begin;
                    if q.loops != LOOP_INFINITE {
                        q.loops -= 1;
                    }
                    events.push(Event::LoopEnd(callback, q.context));
                    continue;
                }
                let done = self.queue.pop_front()?;
                events.push(Event::BufferEnd(callback, done.context));
                if done.flags & END_OF_STREAM != 0 {
                    events.push(Event::StreamEnd(callback));
                    self.played = 0;
                }
                continue;
            }
            let frame = (0..self.format.channels)
                .map(|c| self.format.sample(q.data, q.cursor, c))
                .collect();
            q.cursor += 1;
            self.played += 1;
            return Some(frame);
        }
    }

    fn render(&mut self, frames: usize, out_rate: u32, events: &mut Vec<Event>) -> Vec<f32> {
        let channels = self.format.channels as usize;
        let mut out = vec![0.0; frames * channels];
        if !self.running {
            return out;
        }
        let step = self.step(out_rate);
        if !self.primed {
            let Some(first) = self.pull(events) else {
                return out;
            };
            self.a = first;
            self.b = self.pull(events).unwrap_or_else(|| vec![0.0; channels]);
            self.t = 0.0;
            self.primed = true;
        }
        for frame in out.chunks_exact_mut(channels) {
            let t = self.t as f32;
            for (c, x) in frame.iter_mut().enumerate() {
                *x = self.a[c] + (self.b[c] - self.a[c]) * t;
            }
            self.t += step;
            while self.t >= 1.0 {
                self.t -= 1.0;
                std::mem::swap(&mut self.a, &mut self.b);
                match self.pull(events) {
                    Some(next) => self.b = next,
                    None => {
                        self.b.iter_mut().for_each(|v| *v = 0.0);
                        if self.a.iter().all(|v| *v == 0.0) && self.queue.is_empty() {
                            self.primed = false;
                        }
                    }
                }
            }
        }
        out
    }

    fn bytes_wanted(&self, frames: usize, out_rate: u32) -> u32 {
        let wanted = (frames as f64 * self.step(out_rate)).ceil() as u64 + 1;
        let queued: u64 = self
            .queue
            .iter()
            .map(Queued::frames_left)
            .fold(0, u64::saturating_add);
        let bytes = wanted.saturating_sub(queued) * u64::from(self.format.block);
        bytes.min(u64::from(u32::MAX)) as u32
    }
}

impl Graph {
    fn add(&mut self, voice: Voice) -> u64 {
        self.next += 1;
        if matches!(voice.kind, Kind::Master { .. }) {
            self.master = Some(self.next);
        }
        self.voices.insert(self.next, voice);
        self.next
    }

    fn remove(&mut self, id: u64) {
        if self.voices.remove(&id).is_none() {
            return;
        }
        self.objects.retain(|_, voice| *voice != id);
        self.flushed.retain(|&(voice, _)| voice != id);
        if self.master == Some(id) {
            self.master = None;
            self.sink = None;
        }
    }

    fn id_of(&self, object: *mut VoiceObject) -> Option<u64> {
        self.objects.get(&(object as usize)).copied()
    }

    fn master_rate(&self) -> Option<u32> {
        Some(self.voices.get(&self.master?)?.rate)
    }

    fn change(
        &mut self,
        set: u32,
        id: u64,
        op: impl FnOnce(&mut Voice) + Send + 'static,
    ) -> Result<(), HRESULT> {
        if set != 0 {
            self.pending.push((set, id, Box::new(op)));
        } else if let Some(voice) = self.voices.get_mut(&id) {
            op(voice);
        }
        Ok(())
    }

    fn commit(&mut self, set: u32) {
        let (now, later): (Vec<_>, Vec<_>) = std::mem::take(&mut self.pending)
            .into_iter()
            .partition(|(s, ..)| set == 0 || *s == set);
        self.pending = later;
        for (_, id, op) in now {
            if let Some(voice) = self.voices.get_mut(&id) {
                op(voice);
            }
        }
    }

    fn set_outputs(&mut self, id: u64, sends: Option<Vec<(u64, bool)>>) -> Result<(), HRESULT> {
        let sends = match sends {
            Some(sends) => sends,
            None => vec![(self.master.ok_or(XAUDIO2_E_INVALID_CALL)?, false)],
        };
        let from = &self.voices[&id];
        let stage = match from.kind {
            Kind::Submix { stage } => Some(stage),
            _ => None,
        };
        let reachable = sends.iter().all(|(to, _)| {
            *to != id
                && match self.voices.get(to).map(|v| &v.kind) {
                    Some(Kind::Master { .. }) => true,
                    Some(Kind::Submix { stage: next }) => stage.is_none_or(|own| *next > own),
                    _ => false,
                }
        });
        if !reachable {
            return Err(invalid(format_args!(
                "a send to itself, a cycle or a stage not after its own"
            )));
        }
        let channels = from.channels;
        let routes: Vec<Route> = sends
            .iter()
            .map(|&(to, filtered)| Route {
                to,
                matrix: default_matrix(channels, self.voices[&to].channels),
                filter: filtered.then(|| Filter::new(channels)),
            })
            .collect();
        if let Some(v) = self.voices.get_mut(&id) {
            v.routes = routes;
        }
        Ok(())
    }

    fn submit(&mut self, id: u64, buffer: &Buffer) -> Result<(), HRESULT> {
        let source = self
            .source(id)
            .filter(|s| s.queue.len() < MAX_QUEUED_BUFFERS)
            .ok_or(XAUDIO2_E_INVALID_CALL)?;
        let queued = Queued::from(buffer, &source.format)?;
        source.queue.push_back(queued);
        Ok(())
    }

    fn source(&mut self, id: u64) -> Option<&mut Source> {
        self.voices.get_mut(&id)?.as_source()
    }

    fn state(&self, id: u64) -> VoiceState {
        match self.voices.get(&id).map(|v| &v.kind) {
            Some(Kind::Source(s)) => VoiceState {
                context: s.queue.front().map_or(0, |q| q.context),
                buffers_queued: s.queue.len() as u32,
                samples_played: s.played,
            },
            _ => VoiceState::default(),
        }
    }

    fn flush(&mut self, id: u64) -> Result<(), HRESULT> {
        let s = self.source(id).ok_or(XAUDIO2_E_INVALID_CALL)?;
        let keep = usize::from(s.running && s.queue.front().is_some_and(|q| q.started));
        if keep == 0 {
            s.primed = false;
        }
        let callback = s.callback;
        let ends: Vec<(u64, Event)> = s
            .queue
            .drain(keep..)
            .map(|q| (id, Event::BufferEnd(callback, q.context)))
            .collect();
        if callback != 0 {
            self.flushed.extend(ends);
        }
        Ok(())
    }

    fn buffer_starts(&mut self) -> Vec<(u64, Event)> {
        self.voices
            .iter_mut()
            .filter_map(|(&id, v)| match &mut v.kind {
                Kind::Source(s) if s.running => {
                    let q = s.queue.front_mut()?;
                    if q.started {
                        return None;
                    }
                    q.started = true;
                    (s.callback != 0).then_some((id, Event::BufferStart(s.callback, q.context)))
                }
                _ => None,
            })
            .collect()
    }

    fn calling_back(&self) -> impl Iterator<Item = (u64, &Source)> {
        self.voices.iter().filter_map(|(&id, v)| match &v.kind {
            Kind::Source(s) if s.running && s.callback != 0 => Some((id, &**s)),
            _ => None,
        })
    }

    fn pass_starts(&self, frames: usize) -> Vec<(u64, Event)> {
        let Some(rate) = self.master_rate() else {
            return Vec::new();
        };
        self.calling_back()
            .map(|(id, s)| (id, Event::PassStart(s.callback, s.bytes_wanted(frames, rate))))
            .collect()
    }

    fn render_tagged(
        &mut self,
        frames: usize,
        events: &mut Vec<(u64, Event)>,
    ) -> Option<Vec<f32>> {
        let master = self.master?;
        let rate = self.master_rate()?;
        let mut inputs: HashMap<u64, (usize, Vec<f32>)> = self
            .voices
            .iter()
            .filter(|(_, v)| !matches!(v.kind, Kind::Source(_)))
            .map(|(id, v)| {
                let n = v.channels as usize;
                (*id, (n, vec![0.0; frames * n]))
            })
            .collect();
        let mut order: Vec<(u32, u64)> = self
            .voices
            .iter()
            .filter_map(|(id, v)| match v.kind {
                Kind::Source(_) => Some((0, *id)),
                Kind::Submix { stage } => Some((stage.saturating_add(1), *id)),
                Kind::Master { .. } => None,
            })
            .collect();
        order.sort_unstable();
        for (_, id) in order {
            let voice = self.voices.get_mut(&id)?;
            let n = voice.channels as usize;
            let mut signal = match &mut voice.kind {
                Kind::Source(s) => {
                    let mut voice_events = Vec::new();
                    let rendered = s.render(frames, rate, &mut voice_events);
                    events.extend(voice_events.into_iter().map(|event| (id, event)));
                    rendered
                }
                _ => inputs
                    .remove(&id)
                    .map_or_else(|| vec![0.0; frames * n], |(_, signal)| signal),
            };
            if let Some(filter) = &mut voice.filter {
                filter.run(&mut signal, n);
            }
            voice.gain(&mut signal);
            for route in &mut voice.routes {
                let Some((d, dst)) = inputs.get_mut(&route.to) else {
                    continue;
                };
                let mut routed;
                let from = match &mut route.filter {
                    Some(filter) => {
                        routed = signal.clone();
                        filter.run(&mut routed, n);
                        &routed
                    }
                    None => &signal,
                };
                for (src, out) in from.chunks_exact(n).zip(dst.chunks_exact_mut(*d)) {
                    for (o, y) in out.iter_mut().enumerate() {
                        *y += route.matrix[o * n..(o + 1) * n]
                            .iter()
                            .zip(src)
                            .map(|(m, x)| m * x)
                            .sum::<f32>();
                    }
                }
            }
        }
        let (_, mut out) = inputs.remove(&master)?;
        self.voices.get(&master)?.gain(&mut out);
        Some(out)
    }
}

/// What the title's voice pointer points at: the address of the voice's vtable, then its engine
/// and its id in the graph.
#[repr(C)]
pub struct VoiceObject {
    vtable: usize,
    engine: Arc<Engine>,
    id: u64,
}

impl VoiceObject {
    /// `f` on the graph and this voice's id, under the graph lock; `missing` once the voice has
    /// been destroyed.
    fn with<T>(&self, missing: T, f: impl FnOnce(&mut Graph, u64) -> T) -> T {
        let mut g = self.engine.lock();
        if g.voices.contains_key(&self.id) {
            f(&mut g, self.id)
        } else {
            missing
        }
    }
}

static VOICES: Live<VoiceObject> = Live::new();

/// What the title's engine pointer points at: the address of the engine's vtable.
#[repr(C)]
pub struct XAudio2 {
    vtable: usize,
    engine: Arc<Engine>,
}

static ENGINES: Live<XAudio2> = Live::new();

pub struct Engine {
    graph: Mutex<Graph>,
    wake: Condvar,
    dispatch: Mutex<()>,
    backend: Option<SinkBackend>,
}

thread_local! {
    static ON_MIXER: Cell<bool> = const { Cell::new(false) };
}

impl Engine {
    fn lock(&self) -> MutexGuard<'_, Graph> {
        lock(&self.graph)
    }

    fn quiet<T>(&self, f: impl FnOnce() -> T) -> T {
        if ON_MIXER.with(Cell::get) {
            return f();
        }
        let _held = lock(&self.dispatch);
        f()
    }

    fn mix(self: &Arc<Self>) {
        ON_MIXER.with(|m| m.set(true));
        loop {
            let g = self.lock();
            if g.quit {
                break;
            }
            let frames = g
                .master_rate()
                .map_or(0, |rate| (rate * QUANTUM_MS / 1000) as usize);
            let ready = g.running
                && frames > 0
                && g.sink
                    .as_ref()
                    .is_some_and(|s| s.available_write_frames() as usize >= frames);
            if !ready {
                let wait = Duration::from_millis(u64::from(QUANTUM_MS / 2));
                drop(
                    self.wake
                        .wait_timeout(g, wait)
                        .unwrap_or_else(|e| e.into_inner()),
                );
                continue;
            }
            drop(g);
            let _held = lock(&self.dispatch);
            self.pass(frames);
        }
        self.lock().stopped = true;
        self.wake.notify_all();
    }

    fn engine_cb_live(&self, cb: usize) -> bool {
        self.lock().engine_callbacks.contains(&cb)
    }

    fn voice_live(&self, id: u64) -> bool {
        self.lock().voices.contains_key(&id)
    }

    fn pass(&self, frames: usize) {
        let (engine_callbacks, starts) = {
            let g = self.lock();
            (g.engine_callbacks.clone(), g.pass_starts(frames))
        };
        for &cb in &engine_callbacks {
            if !self.engine_cb_live(cb) {
                continue;
            }
            // SAFETY: `cb` is still registered, and non-mixer threads wait on `dispatch`
            // (`mix` holds it for this pass); slot 0 is OnProcessingPassStart.
            unsafe { call0(cb, 0) };
        }
        let fire = |events: Vec<(u64, Event)>| {
            for (id, event) in events {
                if !self.voice_live(id) {
                    continue;
                }
                // SAFETY: voice `id` is still live (`DestroyVoice` waits on `dispatch` off-mixer
                // and removes `id` synchronously on-mixer).
                unsafe { dispatch(event) };
            }
        };
        fire(starts);
        let buffer_starts = self.lock().buffer_starts();
        fire(buffer_starts);
        let events = {
            let mut g = self.lock();
            let mut events = std::mem::take(&mut g.flushed);
            if let Some(out) = g.render_tagged(frames, &mut events)
                && let Some(sink) = &g.sink
            {
                sink.write_f32(&out);
            }
            events.extend(g.calling_back().map(|(id, s)| (id, Event::PassEnd(s.callback))));
            events
        };
        fire(events);
        for &cb in &engine_callbacks {
            if !self.engine_cb_live(cb) {
                continue;
            }
            // SAFETY: `cb` is still registered; slot 1 is OnProcessingPassEnd.
            unsafe { call0(cb, 1) };
        }
    }

    fn open_sink(self: &Arc<Self>, channels: u32, rate: u32) -> Result<AudioSink, HRESULT> {
        let quantum = rate * QUANTUM_MS / 1000;
        let spec = AudioSpec {
            sample_rate: rate,
            channels: channels as u16,
            channel_mask: super::speakers::mask_for(channels as u16),
            format: SampleFormat::F32,
            period_frames: quantum,
            buffer_frames: quantum * 4,
            // None: the engine's own thread renders each quantum as soon as there is room, so no late
            // title write leaves the device short.
            reserve_frames: 0,
        };
        let sink = AudioSink::open_with(spec, self.backend, "xaudio2").map_err(|e| {
            tracing::error!(
                source = "xaudio2",
                callers = %super::sink::sink_callers(),
                "XAudio2: no audio output: {e}"
            );
            XAUDIO2_E_DEVICE_INVALIDATED
        })?;
        let weak: Weak<Engine> = Arc::downgrade(self);
        sink.set_period_callback(Some(Arc::new(move || {
            if let Some(engine) = weak.upgrade() {
                engine.wake.notify_all();
            }
        })));
        Ok(sink)
    }
}

/// Slot `index` of the vtable of the callback object at `object`.
///
/// # Safety
///
/// `object` points at a live object whose first word points at more than `index` slots.
unsafe fn slot(object: usize, index: usize) -> usize {
    // SAFETY: per this fn's contract, `object`'s first word points at more than `index` slots.
    unsafe { *(*(object as *const *const usize)).add(index) }
}

/// # Safety
///
/// As [`slot`], and slot `index` is an `extern "win64" fn(this)`.
unsafe fn call0(object: usize, index: usize) {
    // SAFETY: per this fn's contract, slot `index` of `object` is an `extern "win64" fn(this)`.
    let f: extern "win64" fn(usize) = unsafe { std::mem::transmute(slot(object, index)) };
    f(object);
}

/// # Safety
///
/// As [`slot`], and slot `index` is an `extern "win64" fn(this, A)`.
unsafe fn call1<A>(object: usize, index: usize, value: A) {
    // SAFETY: per this fn's contract, slot `index` of `object` is an `extern "win64" fn(this, A)`.
    let f: extern "win64" fn(usize, A) = unsafe { std::mem::transmute(slot(object, index)) };
    f(object, value);
}

/// Calls the IXAudio2VoiceCallback method `event` names.
///
/// # Safety
///
/// The event's callback is a live IXAudio2VoiceCallback, or zero in an event whose arm
/// below skips zero (all but `PassStart`/`PassEnd`, which `Graph` makes for nonzero callbacks
/// only).
unsafe fn dispatch(event: Event) {
    // SAFETY: each arm calls the IXAudio2VoiceCallback slot of that event (0..=5) on a callback
    // this fn's contract says is live, skipping zero where the contract allows it.
    unsafe {
        match event {
            Event::PassStart(cb, bytes) => call1(cb, 0, bytes),
            Event::PassEnd(cb) => call0(cb, 1),
            Event::StreamEnd(cb) if cb != 0 => call0(cb, 2),
            Event::BufferStart(cb, ctx) if cb != 0 => call1(cb, 3, ctx),
            Event::BufferEnd(cb, ctx) if cb != 0 => call1(cb, 4, ctx),
            Event::LoopEnd(cb, ctx) if cb != 0 => call1(cb, 5, ctx),
            _ => {}
        }
    }
}

#[repr(transparent)]
struct Table<const N: usize>([*const (); N]);

// SAFETY: a `Table` is never written after it is built and holds only function addresses, so
// shared references to it may cross threads.
unsafe impl<const N: usize> Sync for Table<N> {}

fn with_voice<T>(this: *mut VoiceObject, missing: T, f: impl FnOnce(&mut Graph, u64) -> T) -> T {
    match VOICES.get(this) {
        Some(voice) => voice.with(missing, f),
        None => missing,
    }
}

fn on_voice(
    this: *mut VoiceObject,
    f: impl FnOnce(&mut Graph, u64) -> Result<(), HRESULT>,
) -> HRESULT {
    done(with_voice(this, Err(XAUDIO2_E_INVALID_CALL), f))
}

fn read_sends(g: &Graph, sends: *const VoiceSends) -> Result<Option<Vec<(u64, bool)>>, HRESULT> {
    let Some(s) = title_in(sends) else {
        return Ok(None);
    };
    let list = s.sends;
    if s.count > 0 && list.is_null() {
        let count = s.count;
        return Err(invalid(format_args!("{count} sends with no list")));
    }
    (0..s.count as usize)
        .map(|i| {
            // The title's array holds `count` send descriptors.
            let d = title_in(list.wrapping_add(i)).ok_or(E_POINTER)?;
            let to = g.id_of(d.output).ok_or_else(|| {
                invalid(format_args!("a send to a voice this engine did not make"))
            })?;
            Ok((to, d.flags & SEND_USEFILTER != 0))
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

fn route_index(g: &Graph, id: u64, dest: *mut VoiceObject) -> Option<usize> {
    let routes = &g.voices[&id].routes;
    if dest.is_null() {
        return (routes.len() == 1).then_some(0);
    }
    let to = g.id_of(dest)?;
    routes.iter().position(|r| r.to == to)
}

fn not_a_send() -> HRESULT {
    invalid(format_args!("a voice that is not one of its sends"))
}

fn read_levels(at: *const f32, n: usize, what: &str) -> Result<Vec<f32>, HRESULT> {
    let levels = title_array(at, n).ok_or(E_POINTER)?;
    if levels
        .iter()
        .any(|v| !(-MAX_VOLUME..=MAX_VOLUME).contains(v))
    {
        return Err(invalid(format_args!("{what} out of range")));
    }
    Ok(levels)
}

fn no_effects(chain: *const EffectChain) -> Result<(), HRESULT> {
    if title_in(chain).is_none_or(|chain| chain.count == 0) {
        return Ok(());
    }
    tracing::warn!("XAudio2: an effect chain (XAPO); effects are not run by this engine");
    refuse(REFUSED_EFFECTS);
    Err(E_NOTIMPL)
}

extern "win64" fn GetVoiceDetails(this: *mut VoiceObject, out: *mut VoiceDetails) {
    let details = with_voice(this, VoiceDetails::default(), |g, id| {
        let v = &g.voices[&id];
        VoiceDetails {
            creation_flags: v.flags,
            active_flags: 0,
            input_channels: v.channels,
            input_sample_rate: v.rate,
        }
    });
    title_out(out, details);
}

extern "win64" fn SetOutputVoices(this: *mut VoiceObject, sends: *const VoiceSends) -> HRESULT {
    on_voice(this, |g, id| {
        if matches!(g.voices[&id].kind, Kind::Master { .. }) {
            return Err(XAUDIO2_E_INVALID_CALL);
        }
        let sends = read_sends(g, sends)?;
        g.set_outputs(id, sends)
    })
}

extern "win64" fn SetEffectChain(_: *mut VoiceObject, chain: *const EffectChain) -> HRESULT {
    done(no_effects(chain))
}

extern "win64" fn EnableEffect(_: *mut VoiceObject, _: u32, _: u32) -> HRESULT {
    invalid(format_args!("EnableEffect: the voice has no effects"))
}

extern "win64" fn DisableEffect(_: *mut VoiceObject, _: u32, _: u32) -> HRESULT {
    invalid(format_args!("DisableEffect: the voice has no effects"))
}

extern "win64" fn GetEffectState(_: *mut VoiceObject, _: u32, enabled: *mut i32) {
    if !enabled.is_null() {
        title_out(enabled, 0);
    }
}

extern "win64" fn SetEffectParameters(
    _: *mut VoiceObject,
    _: u32,
    _: *const c_void,
    _: u32,
    _: u32,
) -> HRESULT {
    invalid(format_args!(
        "SetEffectParameters: the voice has no effects"
    ))
}

extern "win64" fn GetEffectParameters(
    _: *mut VoiceObject,
    _: u32,
    _: *mut c_void,
    _: u32,
) -> HRESULT {
    invalid(format_args!(
        "GetEffectParameters: the voice has no effects"
    ))
}

fn set_filter(
    this: *mut VoiceObject,
    dest: Option<*mut VoiceObject>,
    params: *const FilterParameters,
    set: u32,
) -> HRESULT {
    let Some(p) = title_in(params) else {
        return E_POINTER;
    };
    if !Filter::valid(&p) {
        let (kind, frequency, one_over_q) = (p.kind, p.frequency, p.one_over_q);
        return invalid(format_args!(
            "filter type {kind}, frequency {frequency}, 1/Q {one_over_q} out of range"
        ));
    }
    on_voice(this, |g, id| {
        let route = match dest {
            Some(dest) => Some(route_index(g, id, dest).ok_or_else(not_a_send)?),
            None => None,
        };
        if g.voices
            .get_mut(&id)
            .and_then(|v| v.filter(route))
            .is_none()
        {
            return Err(XAUDIO2_E_INVALID_CALL);
        }
        g.change(set, id, move |v| {
            if let Some(f) = v.filter(route) {
                f.params = p;
            }
        })
    })
}

fn get_filter(this: *mut VoiceObject, dest: Option<*mut VoiceObject>, out: *mut FilterParameters) {
    let found = with_voice(this, None, |g, id| {
        let route = match dest {
            Some(dest) => Some(route_index(g, id, dest)?),
            None => None,
        };
        g.voices.get_mut(&id)?.filter(route).map(|f| f.params)
    });
    if let Some(p) = found {
        title_out(out, p);
    }
}

extern "win64" fn SetFilterParameters(
    this: *mut VoiceObject,
    params: *const FilterParameters,
    set: u32,
) -> HRESULT {
    set_filter(this, None, params, set)
}

extern "win64" fn GetFilterParameters(this: *mut VoiceObject, out: *mut FilterParameters) {
    get_filter(this, None, out);
}

extern "win64" fn SetOutputFilterParameters(
    this: *mut VoiceObject,
    dest: *mut VoiceObject,
    params: *const FilterParameters,
    set: u32,
) -> HRESULT {
    set_filter(this, Some(dest), params, set)
}

extern "win64" fn GetOutputFilterParameters(
    this: *mut VoiceObject,
    dest: *mut VoiceObject,
    out: *mut FilterParameters,
) {
    get_filter(this, Some(dest), out);
}

extern "win64" fn SetVolume(this: *mut VoiceObject, volume: f32, set: u32) -> HRESULT {
    if !(-MAX_VOLUME..=MAX_VOLUME).contains(&volume) {
        return invalid(format_args!("SetVolume: {volume} out of range"));
    }
    on_voice(this, |g, id| g.change(set, id, move |v| v.volume = volume))
}

extern "win64" fn GetVolume(this: *mut VoiceObject, out: *mut f32) {
    title_out(out, with_voice(this, 0.0, |g, id| g.voices[&id].volume));
}

extern "win64" fn SetChannelVolumes(
    this: *mut VoiceObject,
    channels: u32,
    volumes: *const f32,
    set: u32,
) -> HRESULT {
    if volumes.is_null() {
        return E_POINTER;
    }
    on_voice(this, |g, id| {
        let own = g.voices[&id].channels;
        if own != channels {
            return Err(invalid(format_args!(
                "SetChannelVolumes: {channels} channels for a voice of {own}"
            )));
        }
        let list = read_levels(volumes, channels as usize, "SetChannelVolumes: a volume")?;
        g.change(set, id, move |v| v.channel_volumes = list)
    })
}

extern "win64" fn GetChannelVolumes(this: *mut VoiceObject, channels: u32, out: *mut f32) {
    with_voice(this, (), |g, id| {
        let v = &g.voices[&id];
        if v.channels == channels {
            title_out_array(out, &v.channel_volumes);
        }
    });
}

extern "win64" fn SetOutputMatrix(
    this: *mut VoiceObject,
    dest: *mut VoiceObject,
    src_channels: u32,
    dst_channels: u32,
    levels: *const f32,
    set: u32,
) -> HRESULT {
    if levels.is_null() {
        return E_POINTER;
    }
    on_voice(this, |g, id| {
        let r = route_index(g, id, dest).ok_or_else(not_a_send)?;
        let to = g.voices[&id].routes[r].to;
        let (from, into) = (g.voices[&id].channels, g.voices[&to].channels);
        if from != src_channels || into != dst_channels {
            return Err(invalid(format_args!(
                "SetOutputMatrix: {src_channels}x{dst_channels} for voices of {from} and {into} channels"
            )));
        }
        let n = (src_channels * dst_channels) as usize;
        let matrix = read_levels(levels, n, "SetOutputMatrix: a level")?;
        g.change(set, id, move |v| {
            if let Some(route) = v.routes.iter_mut().find(|r| r.to == to) {
                route.matrix = matrix;
            }
        })
    })
}

extern "win64" fn GetOutputMatrix(
    this: *mut VoiceObject,
    dest: *mut VoiceObject,
    src_channels: u32,
    dst_channels: u32,
    out: *mut f32,
) {
    with_voice(this, (), |g, id| {
        let Some(r) = route_index(g, id, dest) else {
            return;
        };
        let m = &g.voices[&id].routes[r].matrix;
        if m.len() == (src_channels * dst_channels) as usize {
            title_out_array(out, m);
        }
    });
}

extern "win64" fn DestroyVoice(this: *mut VoiceObject) {
    // `voice` keeps the address this voice's until the destroy returns.
    let Some(voice) = VOICES.get(this) else {
        return;
    };
    let (engine, id) = (&voice.engine, voice.id);
    engine.quiet(|| {
        let mut g = engine.lock();
        if g.voices
            .values()
            .any(|v| v.routes.iter().any(|r| r.to == id))
        {
            tracing::warn!("XAudio2: DestroyVoice on a voice others still send to; kept");
            return;
        }
        g.remove(id);
        VOICES.release(this);
    });
}

fn set_running(this: *mut VoiceObject, set: u32, running: bool) -> HRESULT {
    on_voice(this, |g, id| {
        g.change(set, id, move |v| {
            if let Some(s) = v.as_source() {
                s.running = running;
            }
        })
    })
}

extern "win64" fn Start(this: *mut VoiceObject, _flags: u32, set: u32) -> HRESULT {
    set_running(this, set, true)
}

extern "win64" fn Stop(this: *mut VoiceObject, _flags: u32, set: u32) -> HRESULT {
    set_running(this, set, false)
}

extern "win64" fn SubmitSourceBuffer(
    this: *mut VoiceObject,
    buffer: *const Buffer,
    wma: *const c_void,
) -> HRESULT {
    let Some(buffer) = title_in(buffer) else {
        return XAUDIO2_E_INVALID_CALL;
    };
    if !wma.is_null() {
        tracing::warn!("XAudio2: a WMA buffer; this engine decodes PCM and float only");
        refuse(REFUSED_WMA);
        return E_INVALIDARG;
    }
    on_voice(this, |g, id| g.submit(id, &buffer))
}

extern "win64" fn FlushSourceBuffers(this: *mut VoiceObject) -> HRESULT {
    on_voice(this, |g, id| g.flush(id))
}

extern "win64" fn Discontinuity(this: *mut VoiceObject) -> HRESULT {
    on_voice(this, |g, id| {
        if let Some(last) = g.source(id).and_then(|s| s.queue.back_mut()) {
            last.flags |= END_OF_STREAM;
        }
        Ok(())
    })
}

extern "win64" fn ExitLoop(this: *mut VoiceObject, set: u32) -> HRESULT {
    on_voice(this, |g, id| {
        g.change(set, id, |v| {
            if let Some(q) = v.as_source().and_then(|s| s.queue.front_mut()) {
                q.loops = 0;
            }
        })
    })
}

extern "win64" fn GetState(this: *mut VoiceObject, out: *mut VoiceState, flags: u32) {
    let mut state = with_voice(this, VoiceState::default(), |g, id| g.state(id));
    if flags & VOICE_NOSAMPLESPLAYED != 0 {
        state.samples_played = 0;
    }
    title_out(out, state);
}

extern "win64" fn SetFrequencyRatio(this: *mut VoiceObject, ratio: f32, set: u32) -> HRESULT {
    on_voice(this, |g, id| {
        let pitched = g.voices[&id].flags & VOICE_NOPITCH == 0;
        let Some(s) = g.source(id).filter(|_| pitched) else {
            return Err(XAUDIO2_E_INVALID_CALL);
        };
        let ratio = ratio.clamp(MIN_RATIO, s.max_ratio);
        g.change(set, id, move |v| {
            if let Some(s) = v.as_source() {
                s.ratio = ratio;
            }
        })
    })
}

extern "win64" fn GetFrequencyRatio(this: *mut VoiceObject, out: *mut f32) {
    let ratio = with_voice(this, 1.0, |g, id| g.source(id).map_or(1.0, |s| s.ratio));
    title_out(out, ratio);
}

extern "win64" fn SetSourceSampleRate(this: *mut VoiceObject, rate: u32) -> HRESULT {
    if !(MIN_RATE..=MAX_RATE).contains(&rate) {
        return invalid(format_args!("SetSourceSampleRate: {rate} Hz out of range"));
    }
    on_voice(this, |g, id| {
        let v = g.voices.get_mut(&id).ok_or(XAUDIO2_E_INVALID_CALL)?;
        match v.as_source() {
            Some(s) if s.queue.is_empty() => s.format.rate = rate,
            _ => return Err(XAUDIO2_E_INVALID_CALL),
        }
        v.rate = rate;
        Ok(())
    })
}

extern "win64" fn GetChannelMask(this: *mut VoiceObject, out: *mut u32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    on_voice(this, |g, id| match g.voices[&id].kind {
        Kind::Master { mask } => {
            title_out(out, mask);
            Ok(())
        }
        _ => Err(XAUDIO2_E_INVALID_CALL),
    })
}

const VOICE_METHODS: [*const (); 19] = [
    GetVoiceDetails as *const (),
    SetOutputVoices as *const (),
    SetEffectChain as *const (),
    EnableEffect as *const (),
    DisableEffect as *const (),
    GetEffectState as *const (),
    SetEffectParameters as *const (),
    GetEffectParameters as *const (),
    SetFilterParameters as *const (),
    GetFilterParameters as *const (),
    SetOutputFilterParameters as *const (),
    GetOutputFilterParameters as *const (),
    SetVolume as *const (),
    GetVolume as *const (),
    SetChannelVolumes as *const (),
    GetChannelVolumes as *const (),
    SetOutputMatrix as *const (),
    GetOutputMatrix as *const (),
    DestroyVoice as *const (),
];

const fn extend<const N: usize>(tail: &[*const ()]) -> [*const (); N] {
    let mut out = [ptr::null(); N];
    let mut i = 0;
    while i < VOICE_METHODS.len() {
        out[i] = VOICE_METHODS[i];
        i += 1;
    }
    let mut j = 0;
    while j < tail.len() {
        out[i + j] = tail[j];
        j += 1;
    }
    out
}

static SOURCE_VTBL: Table<29> = Table(extend(&[
    Start as *const (),
    Stop as *const (),
    SubmitSourceBuffer as *const (),
    FlushSourceBuffers as *const (),
    Discontinuity as *const (),
    ExitLoop as *const (),
    GetState as *const (),
    SetFrequencyRatio as *const (),
    GetFrequencyRatio as *const (),
    SetSourceSampleRate as *const (),
]));
static SUBMIX_VTBL: Table<19> = Table(extend(&[]));
static MASTER_VTBL: Table<20> = Table(extend(&[GetChannelMask as *const ()]));

fn engine(this: *mut XAudio2) -> Option<Arc<Engine>> {
    ENGINES.get(this).map(|xaudio2| Arc::clone(&xaudio2.engine))
}

extern "win64" fn QueryInterface(
    this: *mut XAudio2,
    riid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    query_interface(
        this.cast(),
        riid,
        out,
        &[IID_IXAUDIO2],
        "IXAudio2::QueryInterface",
        || AddRef(this),
    )
}

extern "win64" fn AddRef(this: *mut XAudio2) -> u32 {
    ENGINES.add_ref(this)
}

extern "win64" fn Release(this: *mut XAudio2) -> u32 {
    let (refs, last) = ENGINES.release(this);
    let Some(xaudio2) = last else {
        return refs;
    };
    let engine = &xaudio2.engine;
    let mut g = engine.lock();
    g.quit = true;
    engine.wake.notify_all();
    if !ON_MIXER.with(Cell::get) {
        while !g.stopped {
            g = engine.wake.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
    g.sink = None;
    0
}

extern "win64" fn RegisterForCallbacks(this: *mut XAudio2, callback: *mut c_void) -> HRESULT {
    if callback.is_null() {
        return invalid(format_args!("RegisterForCallbacks: no callback"));
    }
    let Some(engine) = engine(this) else {
        return XAUDIO2_E_INVALID_CALL;
    };
    let mut g = engine.lock();
    if !g.engine_callbacks.contains(&(callback as usize)) {
        g.engine_callbacks.push(callback as usize);
    }
    S_OK
}

extern "win64" fn UnregisterForCallbacks(this: *mut XAudio2, callback: *mut c_void) {
    let Some(engine) = engine(this) else {
        return;
    };
    engine.quiet(|| {
        engine
            .lock()
            .engine_callbacks
            .retain(|&c| c != callback as usize)
    });
}

fn create_voice(
    this: *mut XAudio2,
    out: *mut *mut VoiceObject,
    effects: *const EffectChain,
    sends: *const VoiceSends,
    voice: impl FnOnce() -> Result<Voice, HRESULT>,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    title_out(out, ptr::null_mut());
    match add_voice(this, effects, sends, voice) {
        Ok(at) => title_out(out, at),
        Err(hr) => hr,
    }
}

fn add_voice(
    this: *mut XAudio2,
    effects: *const EffectChain,
    sends: *const VoiceSends,
    voice: impl FnOnce() -> Result<Voice, HRESULT>,
) -> Result<*mut VoiceObject, HRESULT> {
    let voice = voice()?;
    no_effects(effects)?;
    let engine = engine(this).ok_or(XAUDIO2_E_INVALID_CALL)?;
    let master = matches!(voice.kind, Kind::Master { .. });
    if master && engine.lock().master.is_some() {
        return Err(XAUDIO2_E_INVALID_CALL);
    }
    let sink = master
        .then(|| engine.open_sink(voice.channels, voice.rate))
        .transpose()?;
    let mut g = engine.lock();
    let sends = read_sends(&g, sends)?;
    if g.master.is_none() && matches!(voice.kind, Kind::Submix { .. }) {
        return Err(XAUDIO2_E_INVALID_CALL);
    }
    if let Some(sink) = sink {
        if g.master.is_some() {
            return Err(XAUDIO2_E_INVALID_CALL);
        }
        if g.running {
            sink.start();
        }
        g.sink = Some(sink);
        engine.wake.notify_all();
    }
    let vtable = voice.kind.vtable();
    let id = g.add(voice);
    if !master && let Err(hr) = g.set_outputs(id, sends) {
        g.remove(id);
        return Err(hr);
    }
    let at = VOICES.add(VoiceObject {
        vtable,
        engine: Arc::clone(&engine),
        id,
    });
    g.objects.insert(at as usize, id);
    Ok(at)
}

extern "win64" fn CreateSourceVoice(
    this: *mut XAudio2,
    out: *mut *mut VoiceObject,
    format: *const WaveFormatEx,
    flags: u32,
    max_ratio: f32,
    callback: *mut c_void,
    sends: *const VoiceSends,
    effects: *const EffectChain,
) -> HRESULT {
    create_voice(this, out, effects, sends, || {
        let format = Format::read(format)?;
        let max_ratio = if flags & (VOICE_NOPITCH | VOICE_NOSRC) != 0 {
            1.0
        } else {
            max_ratio
        };
        Ok(Voice::new_source(
            format,
            flags,
            max_ratio,
            callback as usize,
        ))
    })
}

extern "win64" fn CreateSubmixVoice(
    this: *mut XAudio2,
    out: *mut *mut VoiceObject,
    channels: u32,
    rate: u32,
    flags: u32,
    stage: u32,
    sends: *const VoiceSends,
    effects: *const EffectChain,
) -> HRESULT {
    create_voice(this, out, effects, sends, || {
        if !(1..=MAX_CHANNELS).contains(&channels) || !(MIN_RATE..=MAX_RATE).contains(&rate) {
            return Err(invalid(format_args!(
                "CreateSubmixVoice: {channels} channels at {rate} Hz out of range"
            )));
        }
        Ok(Voice::new(Kind::Submix { stage }, flags, channels, rate))
    })
}

extern "win64" fn CreateMasteringVoice(
    this: *mut XAudio2,
    out: *mut *mut VoiceObject,
    channels: u32,
    rate: u32,
    _flags: u32,
    _device: *const u16,
    effects: *const EffectChain,
    _category: u32,
) -> HRESULT {
    create_voice(this, out, effects, ptr::null(), || {
        // XAUDIO2_DEFAULT_CHANNELS: the device's own, the layout WASAPI's mix format reports, so both sinks share one
        // native stream.
        let channels = if channels == 0 {
            u32::from(super::speakers::layout().channels)
        } else {
            channels
        };
        let rate = if rate == 0 { DEFAULT_RATE } else { rate };
        if channels > MAX_MASTER_CHANNELS || !(MIN_RATE..=MAX_RATE).contains(&rate) {
            return Err(invalid(format_args!(
                "CreateMasteringVoice: {channels} channels at {rate} Hz, the most is {MAX_MASTER_CHANNELS}"
            )));
        }
        let mask = super::speakers::mask_for(channels as u16);
        Ok(Voice::new(Kind::Master { mask }, 0, channels, rate))
    })
}

extern "win64" fn StartEngine(this: *mut XAudio2) -> HRESULT {
    let Some(engine) = engine(this) else {
        return XAUDIO2_E_INVALID_CALL;
    };
    let mut g = engine.lock();
    g.running = true;
    if let Some(sink) = &g.sink {
        sink.start();
    }
    engine.wake.notify_all();
    S_OK
}

extern "win64" fn StopEngine(this: *mut XAudio2) {
    let Some(engine) = engine(this) else {
        return;
    };
    engine.quiet(|| {
        let mut g = engine.lock();
        g.running = false;
        if let Some(sink) = &g.sink {
            sink.stop();
        }
    });
}

extern "win64" fn CommitChanges(this: *mut XAudio2, set: u32) -> HRESULT {
    let Some(engine) = engine(this) else {
        return XAUDIO2_E_INVALID_CALL;
    };
    engine.lock().commit(set);
    S_OK
}

extern "win64" fn GetPerformanceData(this: *mut XAudio2, out: *mut PerformanceData) {
    let Some(engine) = engine(this) else {
        return;
    };
    let g = engine.lock();
    let mut data = PerformanceData::default();
    for v in g.voices.values() {
        match &v.kind {
            Kind::Source(s) => {
                data.total_source_voices += 1;
                data.active_source_voices += u32::from(s.running);
            }
            Kind::Submix { .. } => data.active_submix_voices += 1,
            Kind::Master { .. } => {}
        }
    }
    if let Some(sink) = &g.sink {
        let stats = sink.stats();
        data.latency_samples = stats.padding_frames;
        data.glitches = stats.underruns.min(u64::from(u32::MAX)) as u32;
    }
    title_out(out, data);
}

extern "win64" fn SetDebugConfiguration(_: *mut XAudio2, _: *const c_void, _: *mut c_void) {}

static ENGINE_VTBL: Table<13> = Table([
    QueryInterface as *const (),
    AddRef as *const (),
    Release as *const (),
    RegisterForCallbacks as *const (),
    UnregisterForCallbacks as *const (),
    CreateSourceVoice as *const (),
    CreateSubmixVoice as *const (),
    CreateMasteringVoice as *const (),
    StartEngine as *const (),
    StopEngine as *const (),
    CommitChanges as *const (),
    GetPerformanceData as *const (),
    SetDebugConfiguration as *const (),
]);

/// # Safety
///
/// `engine` is an `Arc<Engine>` from `Arc::into_raw` whose count this thread now owns.
unsafe extern "win64" fn mixer_main(engine: *mut c_void) -> u32 {
    // SAFETY: per this fn's contract, `engine` is an `Arc::into_raw` this thread alone owns.
    let engine = unsafe { Arc::from_raw(engine as *const Engine) };
    engine.mix();
    0
}

unsafe fn create(backend: Option<SinkBackend>, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let engine = Arc::new(Engine {
        graph: Mutex::new(Graph {
            running: true,
            ..Graph::default()
        }),
        wake: Condvar::new(),
        dispatch: Mutex::new(()),
        backend,
    });
    let param = Arc::into_raw(Arc::clone(&engine)) as *mut c_void;
    // SAFETY: `mixer_main` is a win64 thread entry that takes ownership of `param`, an
    // `Arc::into_raw` nothing else uses; the thread id pointer is null.
    let thread = unsafe {
        pengvin_win32::thread::CreateThread(
            ptr::null(),
            0,
            Some(mixer_main),
            param,
            0,
            ptr::null_mut(),
        )
    };
    if thread.is_null() {
        // SAFETY: no thread was made, so `param` (an `Arc::into_raw`) was never taken: reclaim it
        // here.
        drop(unsafe { Arc::from_raw(param as *const Engine) });
        tracing::error!("XAudio2: no thread to mix on");
        return XAUDIO2_E_DEVICE_INVALIDATED;
    }
    pengvin_win32::sync::CloseHandle(thread);
    let at = ENGINES.add(XAudio2 {
        vtable: ENGINE_VTBL.0.as_ptr() as usize,
        engine,
    });
    title_out(out, at.cast())
}

unsafe extern "win64" fn xaudio2_create(
    out: *mut *mut c_void,
    flags: u32,
    processor: u32,
) -> HRESULT {
    tracing::info!(
        flags = format_args!("{flags:#x}"),
        processor,
        "XAudio2Create: native engine over the audio sink"
    );
    super::census::xaudio2_create(flags);
    unsafe { create(None, out) }
}

pub fn register() {
    unsafe { pengvin_win32::xaudio2::register_create(xaudio2_create) };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pcm16(samples: &'static [i16]) -> Buffer {
        Buffer {
            flags: 0,
            audio_bytes: (samples.len() * 2) as u32,
            audio_data: samples.as_ptr().cast(),
            play_begin: 0,
            play_length: 0,
            loop_begin: 0,
            loop_length: 0,
            loop_count: 0,
            context: 0x77 as *mut c_void,
        }
    }

    /// A callback count the test thread can wait on.
    struct Count(pengvin_probe::Mutex<usize>, pengvin_probe::Condvar);

    impl Count {
        const fn new() -> Self {
            Count(pengvin_probe::Mutex::new(0), pengvin_probe::Condvar::new())
        }

        fn add(&self) {
            *self.0.lock().unwrap() += 1;
            self.1.notify_all();
        }

        fn get(&self) -> usize {
            *self.0.lock().unwrap()
        }

        fn wait_for(&self, n: usize) -> usize {
            let count = self.0.lock().unwrap();
            *self
                .1
                .wait_timeout_while(count, Duration::from_secs(5), |c| *c < n)
                .unwrap()
                .0
        }
    }

    static DESTROYED_PASSES: Count = Count::new();
    static WITNESS_PASSES: Count = Count::new();

    extern "win64" fn on_destroyed_pass(_: usize, _: u32) {
        DESTROYED_PASSES.add();
    }
    extern "win64" fn on_witness_pass(_: usize, _: u32) {
        WITNESS_PASSES.add();
    }
    extern "win64" fn ignore(_: usize) {}
    extern "win64" fn ignore_context(_: usize, _: usize) {}
    extern "win64" fn on_error(_: usize, _: usize, _: HRESULT) {}

    const fn callbacks(pass_start: *const (), buffer_end: *const ()) -> Table<7> {
        Table([
            pass_start,
            ignore as *const (),
            ignore as *const (),
            ignore_context as *const (),
            buffer_end,
            ignore_context as *const (),
            on_error as *const (),
        ])
    }

    /// A callback object: its first word is the address of its vtable (`Table` is transparent).
    struct Callback {
        _vtable: &'static Table<7>,
    }
    static WITNESS: Callback = Callback {
        _vtable: &callbacks(on_witness_pass as *const (), ignore_context as *const ()),
    };
    static DESTROYED: Callback = Callback {
        _vtable: &callbacks(on_destroyed_pass as *const (), ignore_context as *const ()),
    };

    /// The vtable the title finds at `object`, as the registries record it.
    fn vtable(object: *mut c_void) -> usize {
        ENGINES
            .get(object.cast::<XAudio2>())
            .map(|xaudio2| xaudio2.vtable)
            .or_else(|| {
                VOICES
                    .get(object.cast::<VoiceObject>())
                    .map(|voice| voice.vtable)
            })
            .expect("a live engine or voice")
    }

    /// Checks that slot `index` of `object`'s vtable, `table`, is `f`, which the test then calls.
    fn assert_slot(object: *mut c_void, table: &[*const ()], index: usize, f: *const ()) {
        assert_eq!(vtable(object), table.as_ptr() as usize);
        assert_eq!(table[index], f, "slot {index}");
    }

    fn create_master(xa: *mut c_void, out: &mut *mut VoiceObject) -> HRESULT {
        CreateMasteringVoice(xa.cast(), out, 0, 0, 0, ptr::null(), ptr::null(), 6)
    }

    /// An engine on the null sink with its mastering voice.
    fn engine_with_master() -> (*mut c_void, *mut VoiceObject) {
        let mut xa: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { create(Some(SinkBackend::Null), &mut xa) }, S_OK);
        let mut master = ptr::null_mut();
        assert_slot(xa, &ENGINE_VTBL.0, 7, CreateMasteringVoice as *const ());
        assert_eq!(create_master(xa, &mut master), S_OK);
        (xa, master)
    }

    fn source_voice(xa: *mut c_void, flags: u32, callback: Option<&Callback>) -> *mut VoiceObject {
        let format = WaveFormatEx {
            tag: WAVE_FORMAT_PCM,
            channels: 2,
            rate: 48_000,
            bytes_per_second: 192_000,
            block_align: 4,
            bits: 16,
            extra: 0,
        };
        let callback: *mut c_void =
            callback.map_or(ptr::null_mut(), |c| ptr::from_ref(c).cast_mut().cast());
        let mut voice = ptr::null_mut();
        assert_slot(xa, &ENGINE_VTBL.0, 5, CreateSourceVoice as *const ());
        assert_eq!(
            CreateSourceVoice(
                xa.cast(),
                &mut voice,
                &format,
                flags,
                2.0,
                callback,
                ptr::null(),
                ptr::null()
            ),
            S_OK
        );
        voice
    }

    #[test]
    fn a_voice_destroyed_while_the_mixer_runs_gets_no_callback_after() {
        static SAMPLES: [i16; 96_000] = [256; 96_000];
        let (xa, master) = engine_with_master();
        let voice = source_voice(xa, 0, Some(&DESTROYED));
        assert_slot(
            voice.cast(),
            &SOURCE_VTBL.0,
            21,
            SubmitSourceBuffer as *const (),
        );
        assert_eq!(
            SubmitSourceBuffer(voice, &pcm16(&SAMPLES), ptr::null()),
            S_OK
        );
        assert_slot(voice.cast(), &SOURCE_VTBL.0, 19, Start as *const ());
        assert_eq!(Start(voice, 0, 0), S_OK);
        assert!(DESTROYED_PASSES.wait_for(3) >= 3, "passes ran");
        assert_slot(voice.cast(), &SOURCE_VTBL.0, 18, DestroyVoice as *const ());
        DestroyVoice(voice);
        let at_destroy = DESTROYED_PASSES.get();
        assert_eq!(
            Start(voice, 0, 0),
            XAUDIO2_E_INVALID_CALL,
            "a destroyed voice is refused"
        );
        let witness = source_voice(xa, 0, Some(&WITNESS));
        assert_eq!(
            SubmitSourceBuffer(witness, &pcm16(&SAMPLES), ptr::null()),
            S_OK
        );
        assert_eq!(Start(witness, 0, 0), S_OK);
        assert!(WITNESS_PASSES.wait_for(3) >= 3, "the mixer ran on");
        assert_eq!(
            DESTROYED_PASSES.get(),
            at_destroy,
            "no callback after DestroyVoice returned"
        );
        DestroyVoice(witness);
        assert_slot(master.cast(), &MASTER_VTBL.0, 18, DestroyVoice as *const ());
        DestroyVoice(master);
        assert_slot(xa, &ENGINE_VTBL.0, 2, Release as *const ());
        assert_eq!(Release(xa.cast()), 0);
    }
}
