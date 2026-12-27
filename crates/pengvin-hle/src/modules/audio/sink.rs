use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use pengvin_probe::{Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use super::lock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleFormat {
    F32,
    I16,
}

impl SampleFormat {
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            SampleFormat::F32 => 4,
            SampleFormat::I16 => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioSpec {
    pub sample_rate: u32,
    pub channels: u16,
    pub channel_mask: u32,
    pub format: SampleFormat,
    pub period_frames: u32,
    pub buffer_frames: u32,
    /// Frames the ring keeps beneath `buffer_frames`, unseen by the title ([`PcmRing::with_reserve`]).
    pub reserve_frames: u32,
}

impl Default for AudioSpec {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            channels: 2,
            channel_mask: super::speakers::STEREO,
            format: SampleFormat::F32,
            period_frames: 480,
            buffer_frames: 1920,
            reserve_frames: 0,
        }
    }
}

impl AudioSpec {
    pub fn validate(&self) -> Result<(), SinkError> {
        if !(8_000..=192_000).contains(&self.sample_rate) {
            return Err(SinkError::InvalidSpec("sample_rate out of range 8000..=192000"));
        }
        if !(1..=8).contains(&self.channels) {
            return Err(SinkError::InvalidSpec("channels out of range 1..=8"));
        }
        if !super::speakers::supports(self.channels, self.channel_mask) {
            return Err(SinkError::InvalidSpec("unsupported speaker layout"));
        }
        if self.period_frames == 0 {
            return Err(SinkError::InvalidSpec("period_frames must be non-zero"));
        }
        if self.buffer_frames < self.period_frames {
            return Err(SinkError::InvalidSpec(
                "buffer_frames must be >= period_frames",
            ));
        }
        Ok(())
    }

    pub const fn period_duration(&self) -> Duration {
        let nanos = (self.period_frames as u64) * 1_000_000_000 / (self.sample_rate as u64);
        Duration::from_nanos(if nanos == 0 { 1 } else { nanos })
    }

    pub const fn frame_bytes_f32(&self) -> usize {
        self.channels as usize * 4
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SinkBackend {
    PipeWirePulse,
    Alsa,
    Null,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SinkError {
    InvalidSpec(&'static str),
    BackendUnavailable(&'static str),
    OpenFailed(String),
}

impl fmt::Display for SinkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SinkError::InvalidSpec(msg) => write!(f, "invalid audio spec: {msg}"),
            SinkError::BackendUnavailable(name) => write!(f, "audio backend unavailable: {name}"),
            SinkError::OpenFailed(msg) => write!(f, "audio backend open failed: {msg}"),
        }
    }
}

impl std::error::Error for SinkError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SinkStats {
    pub backend: SinkBackend,
    pub frames_written: u64,
    pub frames_played: u64,
    pub underruns: u64,
    pub padding_frames: u32,
    pub buffer_frames: u32,
}

/// NaN maps to `0`.
#[inline]
pub fn f32_to_i16(sample: f32) -> i16 {
    if !sample.is_finite() {
        return 0;
    }
    let clamped = sample.clamp(-1.0, 1.0);
    if clamped >= 1.0 {
        i16::MAX
    } else if clamped <= -1.0 {
        i16::MIN
    } else {
        (clamped * 32767.0).round() as i16
    }
}

#[inline]
pub fn i16_to_f32(sample: i16) -> f32 {
    (sample as f32) * (1.0 / 32768.0)
}

pub fn convert_i16_to_f32(src: &[i16], dst: &mut [f32]) {
    for (out, &s) in dst.iter_mut().zip(src.iter()) {
        *out = i16_to_f32(s);
    }
}

pub fn convert_f32_to_i16(src: &[f32], dst: &mut [i16]) {
    for (out, &s) in dst.iter_mut().zip(src.iter()) {
        *out = f32_to_i16(s);
    }
}

pub fn mix_add_f32(dst: &mut [f32], src: &[f32], gain: f32) {
    if gain == 0.0 || !gain.is_finite() {
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        if s.is_finite() {
            *d += s * gain;
        }
    }
}

pub fn apply_volume_and_mute(buf: &mut [f32], volume: f32, muted: bool) {
    if muted || volume <= 0.0 || !volume.is_finite() {
        buf.fill(0.0);
        return;
    }
    for s in buf.iter_mut() {
        *s = if s.is_finite() {
            (*s * volume).clamp(-1.0, 1.0)
        } else {
            0.0
        };
    }
}

pub fn remap_channels_f32(
    src: &[f32],
    src_channels: u16,
    dst: &mut [f32],
    dst_channels: u16,
) -> usize {
    let sc = src_channels as usize;
    let dc = dst_channels as usize;
    if sc == 0 || dc == 0 {
        return 0;
    }
    let frames = (src.len() / sc).min(dst.len() / dc);
    if sc == dc {
        let samples = frames * sc;
        dst[..samples].copy_from_slice(&src[..samples]);
        return frames;
    }
    const INV_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    for f in 0..frames {
        let s = &src[f * sc..(f + 1) * sc];
        let d = &mut dst[f * dc..(f + 1) * dc];
        match (sc, dc) {
            (1, 2) => {
                d[0] = s[0];
                d[1] = s[0];
            }
            (2, 1) => {
                d[0] = 0.5 * (s[0] + s[1]);
            }
            (6, 2) => {
                // FL, FR, FC, LFE, BL, BR
                d[0] = s[0] + INV_SQRT_2 * (s[2] + s[4]);
                d[1] = s[1] + INV_SQRT_2 * (s[2] + s[5]);
            }
            (8, 2) => {
                // FL, FR, FC, LFE, BL, BR, SL, SR
                d[0] = s[0] + INV_SQRT_2 * (s[2] + s[4] + s[6]);
                d[1] = s[1] + INV_SQRT_2 * (s[2] + s[5] + s[7]);
            }
            _ => {
                let copy = sc.min(dc);
                d[..copy].copy_from_slice(&s[..copy]);
                d[copy..].fill(0.0);
            }
        }
    }
    frames
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SpatialPass {
    Quiet,
    Audible,
    PendingSilence,
}

pub struct PcmRing {
    data: Vec<f32>,
    channels: usize,
    buffer_frames: usize,
    period_frames: usize,
    cycle_extra: usize,
    read_frame: usize,
    write_frame: usize,
    len_frames: usize,
    total_written: u64,
    total_read: u64,
    underruns: u64,
    /// Frames kept beneath what the title sees ([`Self::padding_frames`]): playback starts once
    /// they are queued, so a write that comes late plays from them instead of leaving a gap. The
    /// title, told the queue is that much emptier, keeps writing as it would.
    reserve_frames: usize,
    primed: bool,
    spatial_pass: SpatialPass,
}

impl PcmRing {
    pub fn new(capacity_frames: usize, channels: usize) -> Self {
        Self::with_reserve(capacity_frames, channels, 0)
    }

    /// A ring for `capacity_frames` the title sees, with `reserve_frames` more kept beneath them.
    pub fn with_reserve(capacity_frames: usize, channels: usize, reserve_frames: usize) -> Self {
        let cap = (capacity_frames + reserve_frames).max(1);
        let ch = channels.max(1);
        Self {
            data: vec![0.0; cap * ch],
            channels: ch,
            buffer_frames: cap - reserve_frames,
            period_frames: 0,
            cycle_extra: 0,
            read_frame: 0,
            write_frame: 0,
            len_frames: 0,
            total_written: 0,
            total_read: 0,
            underruns: 0,
            reserve_frames,
            primed: reserve_frames == 0,
            spatial_pass: SpatialPass::Quiet,
        }
    }

    fn for_sink(spec: AudioSpec, native: bool) -> Self {
        let mut ring = Self::with_reserve(
            spec.buffer_frames as usize,
            spec.channels as usize,
            spec.reserve_frames as usize,
        );
        if native && ring.reserve_frames > 0 {
            ring.period_frames = spec.period_frames as usize;
            let frames = pw_native::SCRATCH_FRAMES + ring.period_frames + ring.reserve_frames;
            ring.data.resize(ring.data.len().max(frames * ring.channels), 0.0);
        }
        ring
    }

    fn read_cycle(&mut self, dst: &mut [f32]) -> usize {
        if self.period_frames > 0 {
            let frames = dst.len() / self.channels;
            self.cycle_extra = (frames + self.period_frames).saturating_sub(self.buffer_frames);
        }
        self.read_frames(dst)
    }

    /// The frames queued as the title sees them: those above the reserve.
    pub fn padding_frames(&self) -> usize {
        self.len_frames
            .saturating_sub(self.reserve_frames + self.cycle_extra)
            .min(self.buffer_frames)
    }

    /// The room as the title sees it: its buffer less [`Self::padding_frames`]. Never more than the
    /// ring's own room, since the reserve's frames are held beneath the title's.
    pub fn visible_write_frames(&self) -> usize {
        self.buffer_frames - self.padding_frames()
    }

    fn queue_limit(&self) -> usize {
        self.buffer_frames + self.reserve_frames + self.cycle_extra
    }

    pub fn capacity_frames(&self) -> usize {
        self.data.len() / self.channels
    }

    pub fn available_read_frames(&self) -> usize {
        self.len_frames
    }

    pub fn available_write_frames(&self) -> usize {
        self.capacity_frames() - self.len_frames
    }

    pub fn frames_written(&self) -> u64 {
        self.total_written
    }

    pub fn frames_read(&self) -> u64 {
        self.total_read
    }

    pub fn underruns(&self) -> u64 {
        self.underruns
    }

    pub fn clear(&mut self) {
        self.read_frame = 0;
        self.write_frame = 0;
        self.len_frames = 0;
        self.cycle_extra = 0;
        self.primed = self.reserve_frames == 0;
        self.spatial_pass = SpatialPass::Quiet;
    }

    fn spans(&self, at: usize, frames: usize) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
        let first = frames.min(self.capacity_frames() - at);
        let ch = self.channels;
        (at * ch..(at + first) * ch, 0..(frames - first) * ch)
    }

    fn spatial_periods(&mut self, silent: bool) -> usize {
        if !silent {
            self.spatial_pass = SpatialPass::Audible;
            return 1;
        }
        if self.spatial_pass == SpatialPass::Audible
            && self.primed
            && self.len_frames >= self.period_frames
            && self.visible_write_frames() >= 2 * self.period_frames
        {
            self.spatial_pass = SpatialPass::PendingSilence;
            return 0;
        }
        let pending = self.spatial_pass == SpatialPass::PendingSilence;
        self.spatial_pass = SpatialPass::Quiet;
        if pending { 2 } else { 1 }
    }

    pub fn write_frames(&mut self, samples: &[f32]) -> usize {
        let incoming = samples.len() / self.channels;
        let to_write = incoming.min(self.available_write_frames());
        if to_write == 0 {
            return 0;
        }
        let (first, second) = self.spans(self.write_frame, to_write);
        let (head, tail) = samples[..to_write * self.channels].split_at(first.len());
        self.data[first].copy_from_slice(head);
        self.data[second].copy_from_slice(tail);
        self.write_frame = (self.write_frame + to_write) % self.capacity_frames();
        self.len_frames += to_write;
        self.total_written += to_write as u64;
        to_write
    }

    pub fn read_frames(&mut self, dst: &mut [f32]) -> usize {
        let want = dst.len() / self.channels;
        let ch = self.channels;
        if !self.primed {
            if self.len_frames < self.reserve_frames {
                // Filling the reserve: silence, not an underrun.
                dst[..want * ch].fill(0.0);
                return 0;
            }
            self.primed = true;
        }
        let to_read = want.min(self.len_frames);
        if to_read > 0 {
            let (first, second) = self.spans(self.read_frame, to_read);
            let (head, tail) = dst[..to_read * ch].split_at_mut(first.len());
            head.copy_from_slice(&self.data[first]);
            tail.copy_from_slice(&self.data[second]);
            self.read_frame = (self.read_frame + to_read) % self.capacity_frames();
            self.len_frames -= to_read;
            self.total_read += to_read as u64;
        }
        if to_read < want {
            dst[to_read * ch..want * ch].fill(0.0);
            self.underruns += 1;
        }
        to_read
    }
}

/// The reserve each sink keeps beneath what the title sees ([`PcmRing::with_reserve`]). The title keeps
/// only a few ms queued ahead of the device; a write a few ms late was a gap (a crackle) before, and in
/// a busy scene its mixing runs a few periods behind for a while, which 25 ms did not cover.
const RESERVE_MS: u32 = 40;

pub(crate) fn reserve_frames(sample_rate: u32) -> usize {
    (u64::from(sample_rate) * u64::from(RESERVE_MS) / 1000) as usize
}

trait AudioBackend: Send {
    fn kind(&self) -> SinkBackend;
    fn write_period(&mut self, samples: &[f32], frames: usize) -> Result<(), String>;
    fn flush(&mut self);
}

struct NullBackend {
    period: Duration,
    next_deadline: Option<Instant>,
}

impl NullBackend {
    fn new(spec: AudioSpec) -> Self {
        Self {
            period: spec.period_duration(),
            next_deadline: None,
        }
    }
}

impl AudioBackend for NullBackend {
    fn kind(&self) -> SinkBackend {
        SinkBackend::Null
    }

    fn write_period(&mut self, _samples: &[f32], _frames: usize) -> Result<(), String> {
        let now = Instant::now();
        let target = match self.next_deadline {
            Some(prev) => {
                let next = prev + self.period;
                if next + self.period * 4 < now {
                    now + self.period
                } else {
                    next
                }
            }
            None => now + self.period,
        };
        if let Some(wait) = target.checked_duration_since(now) {
            thread::sleep(wait);
        }
        self.next_deadline = Some(target);
        Ok(())
    }

    fn flush(&mut self) {
        self.next_deadline = None;
    }
}

mod linux_backends {
    use std::ffi::{CStr, CString, c_char, c_int, c_long, c_uint, c_ulong, c_void};
    use std::ptr::null;

    use super::{AudioBackend, AudioSpec, SinkBackend, SinkError, convert_f32_to_i16};

    struct DynLib {
        handle: *mut c_void,
    }

    // SAFETY: dlopen handles are process-global opaque pointers.
    unsafe impl Send for DynLib {}

    impl DynLib {
        fn open(names: &[&str]) -> Option<Self> {
            for &name in names {
                let Ok(cname) = CString::new(name) else {
                    continue;
                };
                // SAFETY: NUL-terminated library name, RTLD_LAZY | RTLD_LOCAL.
                let handle = unsafe { libc::dlopen(cname.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
                if !handle.is_null() {
                    return Some(Self { handle });
                }
            }
            None
        }

        unsafe fn sym<F: Copy>(&self, name: &CStr) -> Option<F> {
            // SAFETY: live dlopen handle and NUL-terminated symbol name.
            let ptr = unsafe { libc::dlsym(self.handle, name.as_ptr()) };
            if ptr.is_null() {
                return None;
            }
            // SAFETY: caller supplies the exact C function pointer type `F`.
            Some(unsafe { std::mem::transmute_copy(&ptr) })
        }
    }

    impl Drop for DynLib {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: opened by `dlopen` in `DynLib::open`.
                unsafe { libc::dlclose(self.handle) };
            }
        }
    }

    const PA_STREAM_PLAYBACK: c_int = 1;
    const PA_SAMPLE_FLOAT32LE: c_int = 5;

    #[repr(C)]
    struct PaSampleSpec {
        format: c_int,
        rate: u32,
        channels: u8,
    }

    /// `pa_channel_map`.
    #[repr(C)]
    struct PaChannelMap {
        channels: u8,
        map: [c_int; 32],
    }

    #[repr(C)]
    struct PaBufferAttr {
        maxlength: u32,
        tlength: u32,
        prebuf: u32,
        minreq: u32,
        fragsize: u32,
    }

    type PaSimpleNewFn = unsafe extern "C" fn(
        server: *const c_char,
        name: *const c_char,
        dir: c_int,
        dev: *const c_char,
        stream_name: *const c_char,
        ss: *const PaSampleSpec,
        map: *const c_void,
        attr: *const PaBufferAttr,
        error: *mut c_int,
    ) -> *mut c_void;
    type PaSimpleWriteFn = unsafe extern "C" fn(
        s: *mut c_void,
        data: *const c_void,
        bytes: usize,
        error: *mut c_int,
    ) -> c_int;
    type PaSimpleFlushFn = unsafe extern "C" fn(s: *mut c_void, error: *mut c_int) -> c_int;
    type PaSimpleFreeFn = unsafe extern "C" fn(s: *mut c_void);

    pub(super) struct PulseSimpleBackend {
        _lib: DynLib,
        stream: *mut c_void,
        write_fn: PaSimpleWriteFn,
        flush_fn: PaSimpleFlushFn,
        free_fn: PaSimpleFreeFn,
        channels: usize,
    }

    // SAFETY: the `pa_simple` handle is owned exclusively by the audio sink
    // thread once moved into it.
    unsafe impl Send for PulseSimpleBackend {}

    impl PulseSimpleBackend {
        pub(super) fn open(spec: AudioSpec) -> Result<Self, SinkError> {
            let lib = DynLib::open(&["libpulse-simple.so.0", "libpulse-simple.so"])
                .ok_or(SinkError::BackendUnavailable("libpulse-simple.so.0"))?;
            // SAFETY: exact `<pulse/simple.h>` ABI signatures.
            let (new_fn, write_fn, flush_fn, free_fn) = unsafe {
                (
                    lib.sym::<PaSimpleNewFn>(c"pa_simple_new"),
                    lib.sym::<PaSimpleWriteFn>(c"pa_simple_write"),
                    lib.sym::<PaSimpleFlushFn>(c"pa_simple_flush"),
                    lib.sym::<PaSimpleFreeFn>(c"pa_simple_free"),
                )
            };
            let (Some(new_fn), Some(write_fn), Some(flush_fn), Some(free_fn)) =
                (new_fn, write_fn, flush_fn, free_fn)
            else {
                return Err(SinkError::BackendUnavailable("pa_simple_* symbols"));
            };

            let ss = PaSampleSpec {
                format: PA_SAMPLE_FLOAT32LE,
                rate: spec.sample_rate,
                channels: spec.channels as u8,
            };
            let period_bytes = (spec.period_frames as usize * spec.frame_bytes_f32()) as u32;
            let buffer_bytes = (spec.buffer_frames as usize * spec.frame_bytes_f32()) as u32;
            let attr = PaBufferAttr {
                maxlength: buffer_bytes.saturating_mul(2).max(period_bytes.saturating_mul(4)),
                tlength: period_bytes.saturating_mul(2),
                prebuf: u32::MAX,
                minreq: period_bytes,
                fragsize: u32::MAX,
            };
            // Surround names each channel's speaker, in the Windows order the title mixes in;
            // mono and stereo take the server's default map.
            let map = super::super::speakers::pulse_positions(spec.channel_mask).map(|positions| {
                let mut map = PaChannelMap { channels: positions.len() as u8, map: [0; 32] };
                map.map[..positions.len()].copy_from_slice(&positions);
                map
            });
            let mut err: c_int = 0;
            // SAFETY: valid C strings and stack structs; `pa_simple_new` copies them.
            let stream = unsafe {
                new_fn(
                    null(),
                    c"PengVIn".as_ptr(),
                    PA_STREAM_PLAYBACK,
                    null(),
                    c"Audio Output".as_ptr(),
                    &ss,
                    map.as_ref().map_or(null(), |m| (m as *const PaChannelMap).cast()),
                    &attr,
                    &mut err,
                )
            };
            if stream.is_null() {
                return Err(SinkError::OpenFailed(format!(
                    "pa_simple_new failed (error={err})"
                )));
            }
            Ok(Self {
                _lib: lib,
                stream,
                write_fn,
                flush_fn,
                free_fn,
                channels: spec.channels as usize,
            })
        }
    }

    impl AudioBackend for PulseSimpleBackend {
        fn kind(&self) -> SinkBackend {
            SinkBackend::PipeWirePulse
        }

        fn write_period(&mut self, samples: &[f32], frames: usize) -> Result<(), String> {
            let bytes = frames * self.channels * 4;
            let mut err: c_int = 0;
            // SAFETY: `samples` holds at least `frames * channels` f32s.
            let rc = unsafe { (self.write_fn)(self.stream, samples.as_ptr().cast(), bytes, &mut err) };
            if rc < 0 {
                return Err(format!("pa_simple_write failed (error={err})"));
            }
            Ok(())
        }

        fn flush(&mut self) {
            let mut err: c_int = 0;
            // SAFETY: live `pa_simple` handle.
            unsafe {
                (self.flush_fn)(self.stream, &mut err);
            }
        }
    }

    impl Drop for PulseSimpleBackend {
        fn drop(&mut self) {
            if !self.stream.is_null() {
                let mut err: c_int = 0;
                // SAFETY: live `pa_simple` handle; flushed and freed once before `_lib` drops.
                unsafe {
                    (self.flush_fn)(self.stream, &mut err);
                    (self.free_fn)(self.stream);
                }
                self.stream = std::ptr::null_mut();
            }
        }
    }

    const SND_PCM_STREAM_PLAYBACK: c_int = 0;
    const SND_PCM_FORMAT_S16_LE: c_int = 2;
    const SND_PCM_FORMAT_FLOAT_LE: c_int = 14;
    const SND_PCM_ACCESS_RW_INTERLEAVED: c_int = 3;

    type SndPcmOpenFn = unsafe extern "C" fn(
        pcmp: *mut *mut c_void,
        name: *const c_char,
        stream: c_int,
        mode: c_int,
    ) -> c_int;
    type SndPcmSetParamsFn = unsafe extern "C" fn(
        pcm: *mut c_void,
        format: c_int,
        access: c_int,
        channels: c_uint,
        rate: c_uint,
        soft_resample: c_int,
        latency: c_uint,
    ) -> c_int;
    type SndPcmWriteiFn =
        unsafe extern "C" fn(pcm: *mut c_void, buffer: *const c_void, size: c_ulong) -> c_long;
    type SndPcmRecoverFn =
        unsafe extern "C" fn(pcm: *mut c_void, err: c_int, silent: c_int) -> c_int;
    type SndPcmOp = unsafe extern "C" fn(pcm: *mut c_void) -> c_int;

    pub(super) struct AlsaBackend {
        _lib: DynLib,
        pcm: *mut c_void,
        writei_fn: SndPcmWriteiFn,
        recover_fn: SndPcmRecoverFn,
        prepare_fn: SndPcmOp,
        drop_fn: SndPcmOp,
        close_fn: SndPcmOp,
        channels: usize,
        use_s16: bool,
        s16_scratch: Vec<i16>,
        /// For 5.1 and 7.1: the Windows channel each ALSA channel takes (ALSA puts the back pair
        /// before the centre and LFE), and the frames reordered so.
        order: Option<Vec<usize>>,
        reordered: Vec<f32>,
    }

    // SAFETY: the `snd_pcm_t` handle is owned exclusively by the audio sink thread.
    unsafe impl Send for AlsaBackend {}

    impl AlsaBackend {
        pub(super) fn open(spec: AudioSpec) -> Result<Self, SinkError> {
            let lib = DynLib::open(&["libasound.so.2", "libasound.so"])
                .ok_or(SinkError::BackendUnavailable("libasound.so.2"))?;
            // SAFETY: exact `<alsa/pcm.h>` ABI signatures.
            let (open_fn, set_params_fn, writei_fn, recover_fn, prepare_fn, drop_fn, close_fn) = unsafe {
                (
                    lib.sym::<SndPcmOpenFn>(c"snd_pcm_open"),
                    lib.sym::<SndPcmSetParamsFn>(c"snd_pcm_set_params"),
                    lib.sym::<SndPcmWriteiFn>(c"snd_pcm_writei"),
                    lib.sym::<SndPcmRecoverFn>(c"snd_pcm_recover"),
                    lib.sym::<SndPcmOp>(c"snd_pcm_prepare"),
                    lib.sym::<SndPcmOp>(c"snd_pcm_drop"),
                    lib.sym::<SndPcmOp>(c"snd_pcm_close"),
                )
            };
            let (
                Some(open_fn),
                Some(set_params_fn),
                Some(writei_fn),
                Some(recover_fn),
                Some(prepare_fn),
                Some(drop_fn),
                Some(close_fn),
            ) = (open_fn, set_params_fn, writei_fn, recover_fn, prepare_fn, drop_fn, close_fn)
            else {
                return Err(SinkError::BackendUnavailable("snd_pcm_* symbols"));
            };

            let mut pcm: *mut c_void = std::ptr::null_mut();
            // SAFETY: valid device string `"default"` and out pointer.
            let rc = unsafe { open_fn(&mut pcm, c"default".as_ptr(), SND_PCM_STREAM_PLAYBACK, 0) };
            if rc < 0 || pcm.is_null() {
                return Err(SinkError::OpenFailed(format!(
                    "snd_pcm_open(default) failed (rc={rc})"
                )));
            }

            let period_us = (spec.period_frames as u64 * 1_000_000 / spec.sample_rate as u64) as u32;
            let latency_us = period_us.saturating_mul(2).clamp(10_000, 50_000);

            // SAFETY: live `pcm` handle from `snd_pcm_open`.
            let float_rc = unsafe {
                set_params_fn(
                    pcm,
                    SND_PCM_FORMAT_FLOAT_LE,
                    SND_PCM_ACCESS_RW_INTERLEAVED,
                    spec.channels as c_uint,
                    spec.sample_rate as c_uint,
                    1,
                    latency_us as c_uint,
                )
            };
            let use_s16 = if float_rc == 0 {
                false
            } else {
                // SAFETY: live `pcm` handle.
                let s16_rc = unsafe {
                    set_params_fn(
                        pcm,
                        SND_PCM_FORMAT_S16_LE,
                        SND_PCM_ACCESS_RW_INTERLEAVED,
                        spec.channels as c_uint,
                        spec.sample_rate as c_uint,
                        1,
                        latency_us as c_uint,
                    )
                };
                if s16_rc < 0 {
                    // SAFETY: live `pcm` handle.
                    unsafe { close_fn(pcm) };
                    return Err(SinkError::OpenFailed(format!(
                        "snd_pcm_set_params failed (float={float_rc}, s16={s16_rc})"
                    )));
                }
                true
            };

            Ok(Self {
                _lib: lib,
                pcm,
                writei_fn,
                recover_fn,
                prepare_fn,
                drop_fn,
                close_fn,
                channels: spec.channels as usize,
                use_s16,
                s16_scratch: Vec::new(),
                order: super::super::speakers::alsa_order(spec.channel_mask),
                reordered: Vec::new(),
            })
        }
    }

    impl AudioBackend for AlsaBackend {
        fn kind(&self) -> SinkBackend {
            SinkBackend::Alsa
        }

        fn write_period(&mut self, samples: &[f32], frames: usize) -> Result<(), String> {
            let total_samples = frames * self.channels;
            let samples = if let Some(order) = &self.order {
                self.reordered.resize(total_samples, 0.0);
                for (to, from) in self.reordered.chunks_exact_mut(self.channels).zip(samples[..total_samples].chunks_exact(self.channels)) {
                    for (t, &o) in to.iter_mut().zip(order) {
                        *t = from[o];
                    }
                }
                &self.reordered[..]
            } else {
                samples
            };
            let mut offset_frames = 0usize;
            if self.use_s16 {
                if self.s16_scratch.len() < total_samples {
                    self.s16_scratch.resize(total_samples, 0);
                }
                convert_f32_to_i16(&samples[..total_samples], &mut self.s16_scratch[..total_samples]);
            }
            while offset_frames < frames {
                let remaining = (frames - offset_frames) as c_ulong;
                let ptr: *const c_void = if self.use_s16 {
                    // SAFETY: `offset_frames * channels < total_samples <= s16_scratch.len()`.
                    unsafe { self.s16_scratch.as_ptr().add(offset_frames * self.channels).cast() }
                } else {
                    // SAFETY: `offset_frames * channels < total_samples <= samples.len()`.
                    unsafe { samples.as_ptr().add(offset_frames * self.channels).cast() }
                };
                // SAFETY: live `pcm` handle and valid buffer of `remaining` frames.
                let written = unsafe { (self.writei_fn)(self.pcm, ptr, remaining) };
                if written < 0 {
                    // SAFETY: recover XRUN/EINTR/ESTRPIPE silently.
                    let rec = unsafe { (self.recover_fn)(self.pcm, written as c_int, 1) };
                    if rec < 0 {
                        return Err(format!("snd_pcm_writei recovery failed (rc={rec})"));
                    }
                    continue;
                }
                if written == 0 {
                    return Err("snd_pcm_writei made no progress".into());
                }
                offset_frames += written as usize;
            }
            Ok(())
        }

        fn flush(&mut self) {
            // SAFETY: live `pcm` handle.
            unsafe {
                (self.drop_fn)(self.pcm);
                (self.prepare_fn)(self.pcm);
            }
        }
    }

    impl Drop for AlsaBackend {
        fn drop(&mut self) {
            if !self.pcm.is_null() {
                // SAFETY: live `pcm` handle; dropped and closed once before `_lib` drops.
                unsafe {
                    (self.drop_fn)(self.pcm);
                    (self.close_fn)(self.pcm);
                }
                self.pcm = std::ptr::null_mut();
            }
        }
    }
}

/// Whether the sound was muted (1) or not (0) since the title started; 2 while it is as the settings had it.
static MUTED: AtomicU8 = AtomicU8::new(2);

/// Mutes everything the title plays, or plays it again.
pub fn mute(on: bool) {
    MUTED.store(on.into(), Ordering::Relaxed);
}

fn muted() -> bool {
    match MUTED.load(Ordering::Relaxed) {
        2 => crate::settings::try_settings().is_some_and(|settings| settings.mute),
        on => on == 1,
    }
}

const ANSWERS_WITHIN: Duration = Duration::from_secs(2);

type Late = std::sync::Mutex<Option<JoinHandle<()>>>;

static LATE_PULSE: Late = Late::new(None);
static LATE_ALSA: Late = Late::new(None);

fn open_in_time<B: AudioBackend + 'static>(
    kind: SinkBackend,
    late: &'static Late,
    spec: AudioSpec,
    open: fn(AudioSpec) -> Result<B, SinkError>,
) -> Result<Box<dyn AudioBackend>, SinkError> {
    let late = || late.lock().unwrap_or_else(|e| e.into_inner());
    if late().as_ref().is_some_and(|helper| !helper.is_finished()) {
        return Err(SinkError::OpenFailed("the sound server still doesn't answer".into()));
    }
    let (answer, opened) = std::sync::mpsc::sync_channel(1);
    let helper = pengvin_linux::thread::spawn(
        pengvin_linux::thread::Class::Audio,
        "pengvin audio open",
        0,
        move || {
            let _ = answer.send(open(spec));
        },
    )
    .map_err(|e| SinkError::OpenFailed(format!("no thread to open it on: {e}")))?;
    match opened.recv_timeout(ANSWERS_WITHIN) {
        Ok(backend) => Ok(Box::new(backend?)),
        Err(_) => {
            *late() = Some(helper);
            tracing::warn!(backend = ?kind, "audio sink: the sound server didn't answer, so the title goes on without it");
            Err(SinkError::OpenFailed("the sound server didn't answer".into()))
        }
    }
}

fn open_kind(spec: AudioSpec, kind: SinkBackend) -> Result<Box<dyn AudioBackend>, SinkError> {
    match kind {
        SinkBackend::Null => Ok(Box::new(NullBackend::new(spec))),
        SinkBackend::PipeWirePulse => open_in_time(kind, &LATE_PULSE, spec, linux_backends::PulseSimpleBackend::open),
        SinkBackend::Alsa => open_in_time(kind, &LATE_ALSA, spec, linux_backends::AlsaBackend::open),
    }
}

fn open_backend(spec: AudioSpec, preferred: Option<SinkBackend>) -> Result<Box<dyn AudioBackend>, SinkError> {
    if let Some(kind) = preferred {
        return open_kind(spec, kind);
    }

    if muted() {
        tracing::info!("audio sink: using Null backend (audio.mute)");
        return Ok(Box::new(NullBackend::new(spec)));
    }

    for kind in [SinkBackend::PipeWirePulse, SinkBackend::Alsa] {
        match open_kind(spec, kind) {
            Ok(backend) => {
                tracing::info!(
                    backend = ?kind,
                    rate = spec.sample_rate,
                    channels = spec.channels,
                    period_frames = spec.period_frames,
                    "audio sink: opened backend"
                );
                return Ok(backend);
            }
            Err(e) => tracing::debug!(backend = ?kind, "audio sink: backend unavailable: {e}"),
        }
    }

    tracing::info!(
        rate = spec.sample_rate,
        channels = spec.channels,
        "audio sink: falling back to paced Null backend"
    );
    Ok(Box::new(NullBackend::new(spec)))
}

pub(super) struct SharedState {
    id: u64,
    source: &'static str,
    opened_at: Instant,
    ring: Mutex<PcmRing>,
    ctrl_lock: Mutex<CtrlState>,
    ctrl_cv: Condvar,
    /// Mirrors `ctrl_lock.running && !paused` for the period wakes and native mixer, which do not take `ctrl_lock`.
    running: AtomicBool,
    paused: AtomicBool,
    volume_bits: AtomicU32,
    muted: AtomicBool,
    frames_played: AtomicU64,
    backend_kind: Mutex<SinkBackend>,
    period_callback: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    pw_pacer: Mutex<pw_native::Pacer>,
    /// Monotonic count of frames drained by `pw_native::mix_sinks` (never reset on `stop`/`reset`).
    pub(super) pw_drained_frames: AtomicU64,
    /// Last PipeWire cycle length drained by `pw_native::mix_sinks`.
    pub(super) pw_last_cycle_frames: AtomicU32,
}

impl SharedState {
    fn stats(&self) -> SinkStats {
        let (frames_written, underruns, padding_frames, buffer_frames) = {
            let ring = lock(&self.ring);
            (
                ring.frames_written(),
                ring.underruns(),
                ring.available_read_frames() as u32,
                ring.queue_limit() as u32,
            )
        };
        SinkStats {
            backend: *lock(&self.backend_kind),
            frames_written,
            frames_played: self.frames_played.load(Ordering::Relaxed),
            underruns,
            padding_frames,
            buffer_frames,
        }
    }

    pub(super) fn wakes(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }

    fn call_back(&self) {
        let callback = lock(&self.period_callback).clone();
        if let Some(callback) = callback
            && self.wakes()
        {
            callback();
        }
    }

    fn control(&self, running: bool, shutdown: bool) {
        let mut ctrl = lock(&self.ctrl_lock);
        ctrl.running = running;
        ctrl.shutdown |= shutdown;
        let active = running && !self.paused.load(Ordering::Acquire);
        self.running.store(active, Ordering::SeqCst);
        self.ctrl_cv.notify_all();
    }
}

struct CtrlState {
    running: bool,
    shutdown: bool,
}

const SINK_CALLER_DEPTH: usize = 8;

static NEXT_SINK_ID: AtomicU64 = AtomicU64::new(1);
static LIVE_SINKS: AtomicUsize = AtomicUsize::new(0);
static LAST_OPEN: Mutex<Option<Instant>> = Mutex::new(None);
static LIVE: Mutex<Vec<(AudioSpec, std::sync::Weak<SharedState>)>> = Mutex::new(Vec::new());

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiveSink {
    pub source: &'static str,
    pub spec: AudioSpec,
    pub running: bool,
    pub volume: f32,
    pub muted: bool,
    pub stats: SinkStats,
}

pub fn live() -> Vec<LiveSink> {
    let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    live.retain(|(_, shared)| shared.strong_count() > 0);
    live.iter()
        .filter_map(|(spec, shared)| {
            let shared = shared.upgrade()?;
            Some(LiveSink {
                source: shared.source,
                spec: *spec,
                running: shared.running.load(Ordering::Relaxed),
                volume: f32::from_bits(shared.volume_bits.load(Ordering::Relaxed)),
                muted: shared.muted.load(Ordering::Relaxed),
                stats: shared.stats(),
            })
        })
        .collect()
}

pub(super) fn sink_callers() -> String {
    let raw = pengvin_loader::title_callers(SINK_CALLER_DEPTH);
    if raw.is_empty() { "-".to_owned() } else { raw }
}

pub struct AudioSink {
    spec: AudioSpec,
    shared: Arc<SharedState>,
    worker: Option<JoinHandle<()>>,
    native: Arc<Mutex<Option<pw_native::Handle>>>,
}

const INITIAL_REOPEN_BACKOFF: Duration = Duration::from_millis(100);
const MAX_REOPEN_BACKOFF: Duration = Duration::from_secs(5);

type BackendFactory = Box<dyn FnMut() -> Option<Box<dyn AudioBackend>> + Send>;

impl pengvin_runtime::mods::audio::Clip for AudioSink {
    fn volume(&self, level: f32) {
        self.set_volume(level);
    }

    fn is_idle(&self) -> bool {
        AudioSink::is_idle(self)
    }
}

impl pengvin_runtime::mods::audio::StreamSink for AudioSink {
    fn write(&self, samples: &[f32]) -> usize {
        self.write_f32(samples) * usize::from(self.spec.channels)
    }

    fn queued_frames(&self) -> usize {
        lock(&self.shared.ring).available_read_frames()
    }

    fn volume(&self, level: f32) {
        self.set_volume(level);
    }

    fn set_paused(&self, paused: bool) {
        AudioSink::set_paused(self, paused);
    }

    fn flush(&self) {
        AudioSink::flush(self);
    }
}

fn host_spec(rate: u32, channels: u16, buffer_frames: u32) -> AudioSpec {
    let period_frames = rate / 100;
    AudioSpec {
        sample_rate: rate,
        channels,
        channel_mask: super::speakers::mask_for(channels),
        period_frames,
        buffer_frames: buffer_frames.max(period_frames),
        format: SampleFormat::F32,
        reserve_frames: 0,
    }
}

fn open_clip(
    rate: u32,
    channels: u16,
    samples: &[f32],
    gain: f32,
    source: &'static str,
) -> Option<AudioSink> {
    let frames = u32::try_from(samples.len().checked_div(usize::from(channels))?).ok()?;
    let sink = AudioSink::open_for(host_spec(rate, channels, frames), source).ok()?;
    sink.set_volume(gain);
    (sink.write_f32(samples) == frames as usize).then_some(sink)
}

pub fn play_mod_clip(rate: u32, channels: u16, samples: &[f32], gain: f32) -> Option<Box<dyn pengvin_runtime::mods::audio::Clip>> {
    let sink = open_clip(rate, channels, samples, gain, "mod")?;
    // Only the shared control block is upgraded here. Dropping a sink from
    // its own worker would try to join the current thread.
    let weak = Arc::downgrade(&sink.shared);
    sink.set_period_callback(Some(Arc::new(move || {
        if let Some(shared) = weak.upgrade()
            && lock(&shared.ring).available_read_frames() == 0
        {
            shared.control(false, false);
        }
    })));
    sink.start();
    Some(Box::new(sink))
}

/// Registers the host audio chime played whenever an achievement unlocks in-game.
pub fn install_achievement_chime() {
    pengvin_win32::achievements::on_unlock(play_achievement_chime);
}

fn play_achievement_chime() {
    let _ = std::thread::Builder::new()
        .name("pengvin-ach-chime".into())
        .spawn(|| {
            const RATE: u32 = 48_000;
            const CHANNELS: u16 = 2;
            const DURATION_S: f32 = 1.15;
            let frames = (RATE as f32 * DURATION_S) as usize;
            let mut samples = vec![0.0f32; frames * usize::from(CHANNELS)];
            let tau = std::f32::consts::TAU;

            // Fast fluid D-maj9 glassy swell + subtle warm sub bloom (no slow 2-note doorbell cadence)
            let notes: [(f32, f32, f32, f32, f32); 4] = [
                // (start_s, freq_hz, decay, amp, pan [-1..1])
                (0.000, 587.33, 6.2, 0.34, -0.25),  // D5 warm anchor
                (0.045, 880.00, 5.4, 0.32, 0.22),   // A5 fifth
                (0.095, 1174.66, 4.4, 0.30, -0.14), // D6 octave clarity
                (0.140, 1479.98, 2.9, 0.36, 0.12),  // F#6 / glassy major bloom
            ];

            for i in 0..frames {
                let t = i as f32 / RATE as f32;
                let tail_fade = if t > DURATION_S - 0.10 {
                    let u = ((DURATION_S - t) / 0.10).clamp(0.0, 1.0);
                    u * u * (3.0 - 2.0 * u)
                } else {
                    1.0
                };

                // Subtle low velvet thump on arrival for physical presence
                let sub_env = (t / 0.004).min(1.0) * (-t * 14.0).exp();
                let sub = sub_env * 0.22 * (tau * (146.83 - 35.0 * (-t * 25.0).exp()) * t).sin();

                let mut left = sub;
                let mut right = sub;

                for &(start, freq, decay, amp, pan) in &notes {
                    if t < start {
                        continue;
                    }
                    let dt = t - start;
                    let attack = (dt / 0.008).min(1.0);
                    let env = attack * (-dt * decay).exp();
                    let shimmer_env = attack * (-dt * (decay * 2.2)).exp();

                    // Gentle stereo detune gives a modern spatial sheen instead of flat mono tones
                    let base_l = (tau * (freq - 0.8) * dt).sin();
                    let base_r = (tau * (freq + 0.8) * dt).sin();
                    let overtone_l = 0.24 * (tau * (freq * 2.0 - 1.2) * dt).sin();
                    let overtone_r = 0.24 * (tau * (freq * 2.0 + 1.2) * dt).sin();
                    let bite = 0.09 * shimmer_env * (tau * freq * 3.0 * dt).sin();

                    let voice_l = env * (base_l + overtone_l) + bite;
                    let voice_r = env * (base_r + overtone_r) + bite;

                    let gain_l = amp * (1.0 - pan * 0.35);
                    let gain_r = amp * (1.0 + pan * 0.35);
                    left += voice_l * gain_l;
                    right += voice_r * gain_r;
                }

                // Soft bloom halo at 1760 Hz for airy finish
                if t >= 0.140 {
                    let dt = t - 0.140;
                    let halo_env = (dt / 0.06).min(1.0) * (-dt * 2.4).exp();
                    let halo = halo_env * 0.08 * (tau * 1760.0 * dt).sin();
                    left += halo;
                    right += halo;
                }

                samples[i * 2] = (left * tail_fade * 0.48).clamp(-0.9, 0.9);
                samples[i * 2 + 1] = (right * tail_fade * 0.48).clamp(-0.9, 0.9);
            }
            let Some(sink) = open_clip(RATE, CHANNELS, &samples, 0.85, "achievement") else {
                return;
            };
            sink.start();
            std::thread::sleep(std::time::Duration::from_millis(1350));
            drop(sink);
        });
}

pub fn open_mod_stream(
    rate: u32,
    channels: u16,
    gain: f32,
) -> Option<Box<dyn pengvin_runtime::mods::audio::StreamSink>> {
    if !(8_000..=192_000).contains(&rate) || !(1..=2).contains(&channels) || !gain.is_finite() {
        return None;
    }
    let sink = AudioSink::open_for(host_spec(rate, channels, rate / 5), "mod-stream").ok()?;
    sink.set_volume(gain.clamp(0.0, 1.0));
    sink.start();
    Some(Box::new(sink))
}

impl AudioSink {
    pub fn open(spec: AudioSpec) -> Result<Self, SinkError> {
        Self::open_for(spec, "direct")
    }

    pub fn open_for(spec: AudioSpec, source: &'static str) -> Result<Self, SinkError> {
        Self::open_with(spec, None, source)
    }

    pub fn open_with_backend(spec: AudioSpec, backend_kind: SinkBackend) -> Result<Self, SinkError> {
        Self::open_with_backend_for(spec, backend_kind, "direct")
    }

    pub fn open_with_backend_for(
        spec: AudioSpec,
        backend_kind: SinkBackend,
        source: &'static str,
    ) -> Result<Self, SinkError> {
        Self::open_with(spec, Some(backend_kind), source)
    }

    pub(crate) fn open_with(
        spec: AudioSpec,
        backend: Option<SinkBackend>,
        source: &'static str,
    ) -> Result<Self, SinkError> {
        spec.validate()?;
        let native = backend.is_none_or(|kind| kind == SinkBackend::PipeWirePulse);
        let reopen: Option<BackendFactory> = match backend {
            None if native => Some(Box::new(move || {
                open_backend(spec, None)
                    .ok()
                    .filter(|b| b.kind() != SinkBackend::Null)
            })),
            Some(kind) if kind != SinkBackend::Null => {
                Some(Box::new(move || open_backend(spec, backend).ok()))
            }
            _ => None,
        };
        Self::from_backend(spec, || open_backend(spec, backend), reopen, native, source)
    }

    /// `open` connects the worker backend. A sink on the native stream connects nothing else
    /// while that stream plays; its worker backend is opened through `reopen` if the stream fails.
    fn from_backend(
        spec: AudioSpec,
        open: impl FnOnce() -> Result<Box<dyn AudioBackend>, SinkError>,
        mut reopen: Option<BackendFactory>,
        want_native: bool,
        source: &'static str,
    ) -> Result<Self, SinkError> {
        let id = NEXT_SINK_ID.fetch_add(1, Ordering::Relaxed);
        let opened_at = Instant::now();
        let shared = Arc::new(SharedState {
            id,
            source,
            opened_at,
            ring: Mutex::new(PcmRing::for_sink(spec, want_native)),
            ctrl_lock: Mutex::new(CtrlState {
                running: false,
                shutdown: false,
            }),
            ctrl_cv: Condvar::new(),
            running: AtomicBool::new(false),
            paused: AtomicBool::new(false),
            volume_bits: AtomicU32::new(1.0_f32.to_bits()),
            muted: AtomicBool::new(false),
            frames_played: AtomicU64::new(0),
            backend_kind: Mutex::new(SinkBackend::PipeWirePulse),
            period_callback: Mutex::new(None),
            pw_pacer: Mutex::new(pw_native::Pacer::new(spec)),
            pw_drained_frames: AtomicU64::new(0),
            pw_last_cycle_frames: AtomicU32::new(0),
        });
        {
            let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
            live.retain(|(_, shared)| shared.strong_count() > 0);
            live.push((spec, Arc::downgrade(&shared)));
        }

        // PipeWire's realtime thread drives the consumer when the native stream opens; the worker
        // then only watches for the stream failing.
        let silent = reopen.is_some() && muted();
        let native = if want_native && !silent {
            match pw_native::open(spec, Arc::clone(&shared)) {
                Ok(handle) => Some(handle),
                Err(reason) => {
                    tracing::warn!(
                        %reason,
                        "audio pw-native: not opened; the sink plays through its worker backend"
                    );
                    None
                }
            }
        } else {
            None
        };
        let native_on = native.is_some();
        let mut pw_failed = native.as_ref().map(pw_native::Handle::failed_flag);
        let native = Arc::new(Mutex::new(native));
        let thread_native = Arc::clone(&native);
        let backend = if native_on { None } else { Some(open()?) };
        let initial_kind = backend
            .as_ref()
            .map_or(SinkBackend::PipeWirePulse, |b| b.kind());
        *lock(&shared.backend_kind) = initial_kind;

        let since_prev_ms: i64 = {
            let mut last = lock(&LAST_OPEN);
            let delta = last
                .map(|prev| opened_at.saturating_duration_since(prev).as_millis() as i64)
                .unwrap_or(-1);
            *last = Some(opened_at);
            delta
        };
        let live = LIVE_SINKS.fetch_add(1, Ordering::Relaxed) + 1;
        let callers = sink_callers();
        let tid = pengvin_linux::sys::tid();

        tracing::info!(
            id,
            source = %source,
            backend = ?initial_kind,
            pw_native = native_on,
            rate = spec.sample_rate,
            channels = spec.channels,
            period_frames = spec.period_frames,
            buffer_frames = spec.buffer_frames,
            live,
            since_prev_ms,
            tid,
            callers = %callers,
            "audio sink: created"
        );

        let thread_shared = Arc::clone(&shared);
        let worker = match pengvin_linux::thread::spawn(
            pengvin_linux::thread::Class::Audio,
            "pengvin audio sink",
            0,
            move || {
                pengvin_linux::thread::prefer_latency();
                let mut backoff = INITIAL_REOPEN_BACKOFF;
                let mut next_reopen = (initial_kind == SinkBackend::Null && reopen.is_some())
                    .then(|| Instant::now() + backoff);
                let mut backend = backend.unwrap_or_else(|| Box::new(NullBackend::new(spec)));
                let mut probe: Option<JoinHandle<Option<pw_native::Connection>>> = None;
                // Opened muted: nothing is connected until the sound is turned on.
                let mut silent = silent;
                let period_frames = spec.period_frames as usize;
                let channels = spec.channels as usize;
                let mut period_buf = vec![0.0_f32; period_frames * channels];
                let mut was_running = false;

                loop {
                    if let Some(failed) = pw_failed.take() {
                        let ctrl = thread_shared.ctrl_cv.wait_while(lock(&thread_shared.ctrl_lock), |ctrl| {
                            !ctrl.shutdown && !failed.load(Ordering::Acquire)
                        }).unwrap_or_else(|e| e.into_inner());
                        if ctrl.shutdown {
                            break;
                        }
                        drop(ctrl);
                        let lost = lock(&thread_native).take();
                        drop(lost);
                        {
                            let mut ring = lock(&thread_shared.ring);
                            ring.cycle_extra = 0;
                            ring.spatial_pass = SpatialPass::Quiet;
                        }
                        next_reopen = Some(Instant::now());
                        *lock(&thread_shared.backend_kind) = SinkBackend::Null;
                        backend.flush();
                    }
                    {
                        let mut ctrl = lock(&thread_shared.ctrl_lock);
                        while !ctrl.running && !ctrl.shutdown {
                            if was_running {
                                backend.flush();
                                was_running = false;
                            }
                            ctrl = thread_shared
                                .ctrl_cv
                                .wait(ctrl)
                                .unwrap_or_else(|e| e.into_inner());
                        }
                        if ctrl.shutdown {
                            backend.flush();
                            break;
                        }
                    }
                    was_running = true;

                    if probe.as_ref().is_some_and(JoinHandle::is_finished)
                        && let Some(attempt) = probe.take()
                        && let Ok(Some(ready)) = attempt.join()
                        && let Ok(handle) = ready.attach(Arc::clone(&thread_shared))
                    {
                        pw_failed = Some(handle.failed_flag());
                        *lock(&thread_native) = Some(handle);
                        *lock(&thread_shared.backend_kind) = SinkBackend::PipeWirePulse;
                        backoff = INITIAL_REOPEN_BACKOFF;
                        next_reopen = None;
                        continue;
                    }
                    if silent {
                        next_reopen = Some(Instant::now());
                        if !muted() {
                            silent = false;
                            if want_native {
                                probe = pw_native::retry(spec);
                            }
                        }
                    } else if let Some(deadline) = next_reopen
                        && probe.is_none() && Instant::now() >= deadline
                    {
                        if let Some(factory) = reopen.as_mut() {
                            if let Some(recovered) = factory() {
                                let kind = recovered.kind();
                                tracing::info!(?kind, "audio sink: recovered backend after error");
                                backend = recovered;
                                *lock(&thread_shared.backend_kind) = kind;
                                next_reopen = None;
                                backoff = INITIAL_REOPEN_BACKOFF;
                            } else {
                                if want_native {
                                    probe = pw_native::retry(spec);
                                }
                                backoff = (backoff.saturating_mul(2)).min(MAX_REOPEN_BACKOFF);
                                next_reopen = Some(Instant::now() + backoff);
                            }
                        } else {
                            next_reopen = None;
                        }
                    }

                    let paused = thread_shared.paused.load(Ordering::Acquire);
                    if paused {
                        period_buf.fill(0.0);
                    } else {
                        lock(&thread_shared.ring).read_frames(&mut period_buf);
                        thread_shared.call_back();
                    }

                    let volume = f32::from_bits(thread_shared.volume_bits.load(Ordering::Relaxed));
                    let muted = thread_shared.muted.load(Ordering::Relaxed) || muted();
                    apply_volume_and_mute(&mut period_buf, volume, muted);

                    if let Err(err) = backend.write_period(&period_buf, period_frames) {
                        tracing::warn!(
                            backoff_ms = backoff.as_millis() as u64,
                            "audio sink write failed ({err}); falling back to Null and scheduling reopen"
                        );
                        backend = Box::new(NullBackend::new(spec));
                        *lock(&thread_shared.backend_kind) = SinkBackend::Null;
                        if reopen.is_some() {
                            next_reopen = Some(Instant::now() + backoff);
                            backoff = (backoff.saturating_mul(2)).min(MAX_REOPEN_BACKOFF);
                        }
                        let _ = backend.write_period(&period_buf, period_frames);
                    } else if next_reopen.is_none() {
                        backoff = INITIAL_REOPEN_BACKOFF;
                    }

                    thread_shared
                        .frames_played
                        .fetch_add(period_frames as u64, Ordering::Relaxed);
                }
                if let Some(attempt) = probe {
                    let _ = attempt.join();
                }
            },
        ) {
            Ok(handle) => Some(handle),
            Err(err) if native_on => {
                tracing::warn!(%err, "audio sink: no worker available if the native stream fails");
                None
            }
            Err(err) => {
                LIVE_SINKS.fetch_sub(1, Ordering::Relaxed);
                return Err(SinkError::OpenFailed(err.to_string()));
            }
        };

        Ok(Self {
            spec,
            shared,
            worker,
            native,
        })
    }

    pub fn id(&self) -> u64 {
        self.shared.id
    }

    pub fn source(&self) -> &'static str {
        self.shared.source
    }

    pub fn live_sinks() -> usize {
        LIVE_SINKS.load(Ordering::Relaxed)
    }

    pub fn spec(&self) -> AudioSpec {
        self.spec
    }

    pub fn backend(&self) -> SinkBackend {
        *lock(&self.shared.backend_kind)
    }

    pub fn start(&self) {
        self.shared.control(true, false);
    }

    pub fn stop(&self) {
        self.shared.control(false, false);
    }

    /// Pauses or resumes draining the ring buffer. While paused, the render loop
    /// outputs silence without consuming queued frames.
    pub fn set_paused(&self, paused: bool) {
        let ctrl = lock(&self.shared.ctrl_lock);
        self.shared.paused.store(paused, Ordering::Release);
        self.shared
            .running
            .store(ctrl.running && !paused, Ordering::SeqCst);
    }

    /// Clears unread frames from the ring buffer without stopping playback.
    pub fn flush(&self) {
        lock(&self.shared.ring).clear();
    }

    /// Returns `true` when the ring buffer has no unread frames remaining.
    pub fn is_idle(&self) -> bool {
        lock(&self.shared.ring).available_read_frames() == 0
    }

    pub fn reset(&self) {
        self.stop();
        self.flush();
        self.shared.frames_played.store(0, Ordering::Relaxed);
    }

    pub fn set_period_callback(&self, cb: Option<Arc<dyn Fn() + Send + Sync>>) {
        *lock(&self.shared.period_callback) = cb;
    }

    pub fn is_running(&self) -> bool {
        lock(&self.shared.ctrl_lock).running
    }

    pub fn write_f32(&self, interleaved: &[f32]) -> usize {
        let spatial = self.shared.source == "spatial";
        // A replacement stream can be healthy while this sink is already on its worker.
        let native = spatial && lock(&self.native).as_ref().is_some_and(pw_native::Handle::is_live);
        let check_silence = spatial
            && native
            && self.spec.reserve_frames > 0
            && interleaved.len() == self.spec.period_frames as usize * usize::from(self.spec.channels);
        let silent = check_silence && interleaved.iter().all(|&sample| sample == 0.0);
        let mut ring = lock(&self.shared.ring);
        let copies = if check_silence {
            ring.spatial_periods(silent)
        } else {
            1
        };
        let mut written = 0;
        for _ in 0..copies {
            written = ring.write_frames(interleaved);
        }
        let refill = spatial
            && !native
            && written > 0
            && ring.primed
            && ring.len_frames < ring.reserve_frames;
        drop(ring);
        if refill {
            self.shared.call_back();
        }
        if check_silence {
            pw_native::pass_written(&self.shared);
        }
        if written > 0 {
            let samples = &interleaved[..written * usize::from(self.spec.channels)];
            for _ in 0..copies {
                super::capture::played(self, self.spec, samples);
            }
        }
        written
    }

    pub fn write_i16(&self, interleaved: &[i16]) -> usize {
        let ch = self.spec.channels as usize;
        let incoming = interleaved.len() / ch;
        if incoming == 0 {
            return 0;
        }
        let mut tmp = vec![0.0_f32; incoming * ch];
        convert_i16_to_f32(&interleaved[..incoming * ch], &mut tmp);
        self.write_f32(&tmp)
    }

    pub fn set_volume(&self, volume: f32) {
        let v = if volume.is_finite() {
            volume.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.shared.volume_bits.store(v.to_bits(), Ordering::Relaxed);
    }

    pub fn volume(&self) -> f32 {
        f32::from_bits(self.shared.volume_bits.load(Ordering::Relaxed))
    }

    pub fn set_muted(&self, muted: bool) {
        self.shared.muted.store(muted, Ordering::Relaxed);
    }

    pub fn is_muted(&self) -> bool {
        self.shared.muted.load(Ordering::Relaxed)
    }

    /// The frames queued as the title sees them (the reserve beneath them left out).
    pub fn padding_frames(&self) -> u32 {
        lock(&self.shared.ring).padding_frames() as u32
    }

    /// The room the title sees ([`PcmRing::visible_write_frames`]).
    pub fn available_write_frames(&self) -> u32 {
        lock(&self.shared.ring).visible_write_frames() as u32
    }

    pub fn stats(&self) -> SinkStats {
        self.shared.stats()
    }
}

impl Drop for AudioSink {
    fn drop(&mut self) {
        let stats = self.stats();
        let lifetime_ms = self.shared.opened_at.elapsed().as_millis() as u64;
        let callers = sink_callers();
        let live = LIVE_SINKS.fetch_sub(1, Ordering::Relaxed).saturating_sub(1);
        self.shared.control(false, true);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        let native = lock(&self.native).take();
        drop(native);
        tracing::info!(
            id = self.shared.id,
            source = %self.shared.source,
            backend = ?stats.backend,
            live,
            lifetime_ms,
            frames_written = stats.frames_written,
            frames_played = stats.frames_played,
            underruns = stats.underruns,
            callers = %callers,
            "audio sink: closed"
        );
    }
}

pub(crate) mod pw_native;
