//! The console's audio decoder (`xapu.dll`): commands decode on threads of ours while the title goes on, as on the console's audio processor, and results dequeue in command order.
#![allow(non_snake_case)]

use pengvin_runtime::mods::audio::PcmTap;
use pengvin_probe::Mutex;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};

use kodecs_opus::{Decoder, Error};

mod short;
use short::{Clips, Decoders, History};

use super::audio::wasapi::{E_FAIL, E_OUTOFMEMORY};
use super::audio::xaudio2::title_in;
use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK, put};
use crate::{HleModule, hle_export};

mod event {
    use pengvin_win32::sync::{CloseHandle, CreateEventW, FALSE, HANDLE, SetEvent};

    pub(super) type Handle = HANDLE;

    /// An unnamed auto-reset event of ours, closed when dropped; kept as the number its handle
    /// is, which any thread may use.
    pub(super) struct Event(usize);

    impl Event {
        pub(super) fn create() -> Option<Event> {
            // SAFETY: `lpName` is null, which `CreateEventW` allows (an unnamed event).
            let handle = unsafe { CreateEventW(std::ptr::null(), FALSE, FALSE, std::ptr::null()) };
            (!handle.is_null()).then(|| Event(handle as usize))
        }

        pub(super) fn handle(&self) -> Handle {
            self.0 as Handle
        }

        pub(super) fn signal(&self) {
            let _ = SetEvent(self.handle());
        }
    }

    impl Drop for Event {
        fn drop(&mut self) {
            let _ = CloseHandle(self.handle());
        }
    }
}

const QUEUE_FULL: HRESULT = 0x8AC8_1000_u32 as i32;
/// No result yet, which titles poll for.
pub(crate) const PENDING_RESULTS: HRESULT = 0x8AC8_1001_u32 as i32;
const INVALID_COMMAND: HRESULT = 0x8AC8_1002_u32 as i32;
const INVALID_STREAM: HRESULT = 0x8AC8_1003_u32 as i32;
const ALREADY_ACTIVE: HRESULT = 0x8AC8_1005_u32 as i32;
const BAD_PACKET: HRESULT = 0x8AC8_1008_u32 as i32;

const DECODE_OPUS: u32 = 1;

const ACTIVATE: u32 = 1;
const DEACTIVATE: u32 = 2;
const PROCESS: u32 = 3;
const NOTIFY: u32 = 4;
const RESET: u32 = 5;

const SIGNAL: u32 = 1;
const DEINTERLEAVED_OUTPUT: u32 = 4;
const RESULT_EVENT: u32 = 8;

const MAX_FRAMES: usize = 5760;
const MAX_PCM_TAPS: usize = 16;

struct TapEntry {
    handle: u64,
    callback: PcmTap,
}

struct TapRegistry {
    next_handle: u64,
    entries: Vec<TapEntry>,
}

static PCM_TAP_ACTIVE: AtomicBool = AtomicBool::new(false);
static PCM_TAPS: Mutex<TapRegistry> = Mutex::new(TapRegistry {
    next_handle: 1,
    entries: Vec::new(),
});

pub fn register_mod_pcm_tap(callback: PcmTap) -> u64 {
    let mut reg = PCM_TAPS.lock().unwrap_or_else(|e| e.into_inner());
    if reg.entries.len() >= MAX_PCM_TAPS {
        return 0;
    }
    let handle = loop {
        let candidate = reg.next_handle;
        reg.next_handle = reg.next_handle.wrapping_add(1).max(1);
        if !reg.entries.iter().any(|e| e.handle == candidate) {
            break candidate;
        }
    };
    reg.entries.push(TapEntry { handle, callback });
    PCM_TAP_ACTIVE.store(true, Ordering::Release);
    handle
}

pub fn unregister_mod_pcm_tap(handle: u64) -> bool {
    if handle == 0 {
        return false;
    }
    let mut reg = PCM_TAPS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(idx) = reg.entries.iter().position(|e| e.handle == handle) else {
        return false;
    };
    reg.entries.remove(idx);
    PCM_TAP_ACTIVE.store(!reg.entries.is_empty(), Ordering::Release);
    true
}

pub fn clear_mod_pcm_taps() {
    let mut reg = PCM_TAPS.lock().unwrap_or_else(|e| e.into_inner());
    reg.entries.clear();
    PCM_TAP_ACTIVE.store(false, Ordering::Release);
}

fn invoke_mod_pcm_taps(stream_id: u32, channels: u16, pcm: &mut [f32]) {
    let mut handles = [0u64; MAX_PCM_TAPS];
    let count = {
        let reg = PCM_TAPS.lock().unwrap_or_else(|e| e.into_inner());
        let n = reg.entries.len().min(MAX_PCM_TAPS);
        for (dst, entry) in handles[..n].iter_mut().zip(&reg.entries[..n]) {
            *dst = entry.handle;
        }
        n
    };
    if count == 0 {
        return;
    }
    for &handle in &handles[..count] {
        let entry = PCM_TAPS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .iter()
            .find(|e| e.handle == handle)
            .map(|entry| entry.callback.clone());
        if let Some(callback) = entry {
            callback(stream_id, channels, pcm);
        }
    }
    for sample in pcm.iter_mut() {
        if !sample.is_finite() {
            *sample = 0.0;
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ConnectInput {
    process: u32,
    streams: u32,
    commands_per_stream: u32,
    memory: u32,
    frames_per_output: u32,
    options: u32,
}

#[repr(C)]
pub(crate) struct ConnectOutput {
    memory: *mut c_void,
    result_event: event::Handle,
}

#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CommandId {
    kind: u32,
    stream: u32,
    sequence: u32,
    options: u32,
    context: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Activate {
    id: CommandId,
    channels: u32,
    init_length: u32,
    init: *const c_void,
    start_pitch: f32,
    processing_length: u32,
    processing: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Process {
    id: CommandId,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_length: u32,
    input: *const u8,
    output_length: u32,
    output: *mut u8,
}

/// What the title dequeues; `output` and `input` are the title's addresses its command gave,
/// carried through as numbers.
#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub(crate) struct ApuResult {
    id: CommandId,
    state: u32,
    state_data: u64,
    usec: u64,
    error: HRESULT,
    frames: u32,
    output_length: u32,
    output: usize,
    pitch: f32,
    input_length: u32,
    input: usize,
}

pub(crate) struct Connection {
    shared: Arc<Shared>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl Drop for Connection {
    fn drop(&mut self) {
        lock(&self.shared).decoders.clear();
        self.shared.made.notify_all();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

/// The memory the title's packets and output live in (16-byte aligned, as the console's is) and
/// the result event, held while a decoder thread still works for the connection.
struct Shared {
    memory: Vec<u128>,
    memory_bytes: usize,
    per_stream: u32,
    event: Option<event::Event>,
    options: u32,
    state: std::sync::Mutex<State>,
    /// Notified as each result is made.
    made: std::sync::Condvar,
}

struct State {
    decoders: Vec<mpsc::Sender<Job>>,
    ready: usize,
    queued: Vec<u32>,
    results: VecDeque<Slot>,
    /// The sequence number of the first of `results`.
    first: u64,
    commands: u32,
    dequeued: u32,
    waiting: u32,
}

/// A queued command's result, made by its decoder thread.
struct Slot {
    result: ApuResult,
    made: bool,
}

/// The console decodes on its audio processor while the title goes on; here a few threads of
/// ours do, each taking the streams that fall to it, so a stream's commands run in order.
const DECODERS: usize = 2;

/// A command for a decoder thread: where its result goes and what to do.
struct Job {
    seq: u64,
    id: CommandId,
    work: Work,
}

enum Work {
    Activate(u32),
    Deactivate,
    Reset,
    Notify,
    Process(Process),
}

// SAFETY: a `Process` carries the title's addresses in the connection memory, which `Shared`
// keeps for as long as a decoder thread holds it.
unsafe impl Send for Job {}

fn lock(shared: &Shared) -> std::sync::MutexGuard<'_, State> {
    shared.state.lock().unwrap_or_else(|e| e.into_inner())
}

impl Shared {
    fn publish(&self, mut state: std::sync::MutexGuard<'_, State>) {
        let before = state.ready;
        let mut signal = false;
        while let Some(slot) = state.results.get(state.ready).filter(|slot| slot.made) {
            signal |= slot.result.id.options & SIGNAL != 0;
            state.ready += 1;
        }
        if state.ready == before {
            return;
        }
        let waiting = state.waiting != 0;
        drop(state);
        if waiting {
            self.made.notify_all();
        }
        if signal && let Some(event) = &self.event {
            event.signal();
        }
    }

    fn fail_decoder(&self, lane: usize) {
        let mut state = lock(self);
        for slot in &mut state.results {
            if !slot.made && slot.result.id.stream as usize % DECODERS == lane {
                slot.result.error = E_FAIL;
                slot.made = true;
            }
        }
        self.publish(state);
    }

    fn contains(&self, ptr: *const u8, len: u32) -> bool {
        let offset = ptr.addr().wrapping_sub(self.memory.as_ptr().addr());
        offset.saturating_add(len as usize) <= self.memory_bytes
    }
}

struct Voice {
    channels: usize,
    decoder: Option<Decoder>,
    history: History,
}

impl Voice {
    fn acquire(channels: u32, decoders: &mut Decoders) -> Result<Self, Error> {
        let channels = channels as usize;
        let mut voice = Self { channels, decoder: None, history: History::default() };
        if !(1..=2).contains(&channels) {
            voice.live(decoders)?;
        }
        Ok(voice)
    }

    fn live(&mut self, decoders: &mut Decoders) -> Result<&mut Decoder, Error> {
        if self.decoder.is_none() {
            self.decoder = Some(decoders.acquire(self.channels)?);
        }
        self.decoder.as_mut().ok_or(Error::BadArg)
    }

    fn release(self, decoders: &mut Decoders) {
        if let Some(decoder) = self.decoder {
            decoders.release(self.channels, decoder);
        }
    }
}

fn decode_streams(shared: &Shared, streams: usize, jobs: mpsc::Receiver<Job>) {
    pengvin_linux::thread::prefer_latency();
    let mut clips = Clips::default();
    let mut voices: Vec<Option<Voice>> = (0..streams).map(|_| None).collect();
    let mut decoders = Decoders::new();
    let mut pcm_scratch = Vec::new();
    for Job { seq, id, work } in jobs {
        let voice = &mut voices[id.stream as usize / DECODERS];
        let mut result = ApuResult {
            id,
            pitch: 1.0,
            ..ApuResult::default()
        };
        match work {
            Work::Activate(_) if voice.is_some() => result.error = ALREADY_ACTIVE,
            Work::Activate(channels) => match Voice::acquire(channels, &mut decoders) {
                Ok(v) => *voice = Some(v),
                Err(Error::AllocFail) => result.error = E_OUTOFMEMORY,
                Err(_) => result.error = E_INVALIDARG,
            },
            Work::Deactivate => {
                if let Some(mut v) = voice.take() {
                    clips.finish(&mut v.history, id.stream);
                    v.release(&mut decoders);
                }
            }
            Work::Reset => {
                if let Some(v) = voice {
                    if v.decoder.as_mut().is_none_or(|decoder| decoder.reset().is_ok()) {
                        clips.finish(&mut v.history, id.stream);
                    } else {
                        result.error = E_FAIL;
                    }
                }
            }
            Work::Notify => {}
            Work::Process(command) => match voice {
                Some(v) => process(v, &mut clips, &mut decoders, &mut pcm_scratch, shared, &command, &mut result),
                None => result.error = INVALID_STREAM,
            },
        }
        let mut state = lock(shared);
        let at = (seq - state.first) as usize;
        state.results[at] = Slot { result, made: true };
        shared.publish(state);
    }
}

/// Every connection the title holds, by the handle it was given. A handle is a number we
/// generate and never reuse, not an address: a call is answered from here, so a disconnected
/// or foreign handle is refused for the rest of the process rather than read.
static CONNECTIONS: Mutex<BTreeMap<usize, Connection>> = Mutex::new(BTreeMap::new());

fn connections() -> pengvin_probe::MutexGuard<'static, BTreeMap<usize, Connection>> {
    CONNECTIONS.lock().unwrap_or_else(|e| e.into_inner())
}

fn connection(handle: *mut Connection) -> Option<Arc<Shared>> {
    connections()
        .get(&(handle as usize))
        .map(|c| Arc::clone(&c.shared))
}

pub(crate) extern "win64" fn XApuConnect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
) -> HRESULT {
    if output.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    let Some(input) = title_in(input) else {
        return E_INVALIDARG;
    };
    if !(1..=500).contains(&input.streams)
        || !(1..=16).contains(&input.commands_per_stream)
        || input.memory == 0
    {
        return E_INVALIDARG;
    }
    if input.process != DECODE_OPUS {
        // shortcut: rate conversion (decode-convert, PCM convert) is not
        // implemented; add a resampler if a title connects for it.
        tracing::warn!(
            process = input.process,
            "audio decoder: processing kind not implemented"
        );
        return E_NOTIMPL;
    }
    if input.frames_per_output != 0 {
        return E_INVALIDARG;
    }
    let words = (input.memory as usize).div_ceil(size_of::<u128>());
    let mut memory = Vec::new();
    if memory.try_reserve_exact(words).is_err() {
        return E_OUTOFMEMORY;
    }
    memory.resize(words, 0u128);
    let event = if input.options & RESULT_EVENT != 0 {
        let Some(event) = event::Event::create() else {
            return E_OUTOFMEMORY;
        };
        Some(event)
    } else {
        None
    };
    let streams = input.streams as usize;
    tracing::info!(
        streams,
        memory = input.memory,
        options = input.options,
        "audio decoder connected"
    );
    let memory_at = memory.as_mut_ptr().cast();
    let result_event = event
        .as_ref()
        .map_or(std::ptr::null_mut(), event::Event::handle);
    let shared = Arc::new(Shared {
        memory,
        memory_bytes: input.memory as usize,
        per_stream: input.commands_per_stream,
        event,
        options: input.options,
        state: std::sync::Mutex::new(State {
            decoders: Vec::with_capacity(DECODERS),
            ready: 0,
            queued: vec![0; streams],
            results: VecDeque::with_capacity(streams.min(64)),
            first: 0,
            commands: 0,
            dequeued: 0,
            waiting: 0,
        }),
        made: std::sync::Condvar::new(),
    });
    let mut connection = Connection {
        shared,
        workers: Vec::with_capacity(DECODERS),
    };
    for i in 0..DECODERS.min(streams) {
        let (sender, jobs) = mpsc::channel();
        let shared = Arc::clone(&connection.shared);
        let count = (streams - i).div_ceil(DECODERS);
        let worker = pengvin_linux::thread::spawn(
            pengvin_linux::thread::Class::Audio,
            &format!("pengvin-apu-{i}"),
            0,
            move || {
                pengvin_gpu::topology::pin_background_worker();
                if std::panic::catch_unwind(|| decode_streams(&shared, count, jobs)).is_err() {
                    shared.fail_decoder(i);
                }
            },
        );
        let Ok(worker) = worker else {
            return E_OUTOFMEMORY;
        };
        connection.workers.push(worker);
        lock(&connection.shared).decoders.push(sender);
    }
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    connections().insert(id, connection);
    let at = std::ptr::without_provenance_mut::<Connection>(id);
    put(
        output,
        ConnectOutput {
            memory: memory_at,
            result_event,
        },
    );
    put(handle, at)
}

pub(crate) extern "win64" fn XApuDisconnect(handle: *mut Connection) -> HRESULT {
    let removed = connections().remove(&(handle as usize));
    if removed.is_some() {
        S_OK
    } else {
        E_INVALIDARG
    }
}

pub(crate) extern "win64" fn XApuEnqueueCommand(
    handle: *mut Connection,
    command: *const CommandId,
    total: *mut u32,
) -> HRESULT {
    let Some(shared) = connection(handle) else {
        return E_INVALIDARG;
    };
    let mut state = lock(&shared);
    if state.decoders.is_empty() {
        return E_INVALIDARG;
    }
    // Every command starts with an id.
    let Some(id) = title_in(command) else {
        return E_INVALIDARG;
    };
    let stream = id.stream as usize;
    if stream >= state.queued.len() {
        return INVALID_STREAM;
    }
    if state.queued[stream] >= shared.per_stream {
        return QUEUE_FULL;
    }
    let work = match id.kind {
        ACTIVATE => {
            // An activate command is this struct.
            let Some(activate) = title_in(command.cast::<Activate>()) else {
                return E_INVALIDARG;
            };
            let channels = activate.channels;
            super::audio::census::apu_activate(activate.start_pitch);
            tracing::debug!(stream, channels, "Opus stream activated");
            Work::Activate(channels)
        }
        DEACTIVATE => Work::Deactivate,
        RESET => Work::Reset,
        NOTIFY => Work::Notify,
        PROCESS => {
            // A process command is this struct.
            let Some(command) = title_in(command.cast::<Process>()) else {
                return E_INVALIDARG;
            };
            super::audio::census::apu_process(command.pitch_ramp, command.target_pitch);
            Work::Process(command)
        }
        _ => return INVALID_COMMAND,
    };
    let seq = state.first + state.results.len() as u64;
    let job = Job { seq, id, work };
    if state.decoders[stream % DECODERS].send(job).is_err() {
        return E_FAIL;
    }
    state.results.push_back(Slot {
        result: ApuResult {
            id,
            ..ApuResult::default()
        },
        made: false,
    });
    state.queued[stream] += 1;
    state.commands = state.commands.wrapping_add(1);
    // An optional out parameter: null is no error.
    put(total, state.commands);
    S_OK
}

fn packet_frames(packet: &[u8]) -> Option<usize> {
    let count = match packet.first()? & 3 {
        0 => 1,
        3 => usize::from(packet.get(1)? & 0x3f),
        _ => 2,
    };
    let frames = count * kodecs_opus::packet::samples_per_frame(packet, 48_000)?;
    (1..=MAX_FRAMES).contains(&frames).then_some(frames)
}

fn process(
    voice: &mut Voice,
    clips: &mut Clips,
    decoders: &mut Decoders,
    pcm_scratch: &mut Vec<f32>,
    shared: &Shared,
    command: &Process,
    result: &mut ApuResult,
) {
    let channels = voice.channels;
    let stream_id = command.id.stream;
    let (input, input_length) = (command.input, command.input_length);
    let (output, output_length) = (command.output, command.output_length);
    result.input = input as usize;
    result.input_length = input_length;
    result.output = output as usize;
    if input_length == 0
        || !shared.contains(input, input_length)
        || !shared.contains(output, output_length)
    {
        result.error = E_INVALIDARG;
        return;
    }
    // SAFETY: the title's packet in its connection memory.
    let packet = unsafe { std::slice::from_raw_parts(input, input_length as usize) };
    let Some(req_frames) = packet_frames(packet) else {
        result.error = BAD_PACKET;
        return;
    };
    let deinterleaved = shared.options & DEINTERLEAVED_OUTPUT != 0 && channels == 2;
    let need = req_frames * channels;
    let in_start = input as usize;
    let in_end = in_start.saturating_add(input_length as usize);
    let out_start = output as usize;
    let out_end = out_start.saturating_add(need * 4);
    let direct = cfg!(target_endian = "little")
        && !deinterleaved
        && command.first_frame == 0
        && (command.frame_count as usize) >= req_frames
        && (output_length as usize) >= need * 4
        && out_start.is_multiple_of(std::mem::align_of::<f32>())
        && (out_end <= in_start || in_end <= out_start);
    let pcm = if direct {
        // SAFETY: `output` is non-null, 4-byte aligned, non-overlapping with `packet`,
        // and holds at least `need` f32s (`need * 4 <= output_length`).
        unsafe { std::slice::from_raw_parts_mut(output.cast::<f32>(), need) }
    } else {
        if pcm_scratch.len() < need {
            pcm_scratch.resize(need, 0.0);
        }
        &mut pcm_scratch[..need]
    };
    let Ok(decoded) = clips.decode(voice, stream_id, packet, pcm, decoders) else {
        result.error = BAD_PACKET;
        return;
    };
    let first = (command.first_frame as usize).min(decoded);
    let frames = (decoded - first)
        .min(command.frame_count as usize)
        .min(output_length as usize / (4 * channels));
    let sample_range = first * channels..(first + frames) * channels;
    if PCM_TAP_ACTIVE.load(Ordering::Relaxed) && frames > 0 {
        invoke_mod_pcm_taps(stream_id, channels as u16, &mut pcm[sample_range.clone()]);
    }
    let kept = &pcm[sample_range];
    let bytes = frames * channels * 4;
    if !direct && bytes > 0 {
        // SAFETY: `output` is non-null and holds at least `bytes <= output_length` bytes;
        // writing raw bytes avoids requiring 4-byte alignment on the title's `*mut u8`.
        let out = unsafe { std::slice::from_raw_parts_mut(output, bytes) };
        if deinterleaved {
            let (left, right) = out.split_at_mut(frames * 4);
            let (left, _) = left.as_chunks_mut::<4>();
            let (right, _) = right.as_chunks_mut::<4>();
            for (i, frame) in kept.as_chunks::<2>().0.iter().enumerate() {
                left[i] = frame[0].to_le_bytes();
                right[i] = frame[1].to_le_bytes();
            }
        } else {
            for (dst, &sample) in out.as_chunks_mut::<4>().0.iter_mut().zip(kept) {
                *dst = sample.to_le_bytes();
            }
        }
    }
    result.frames = frames as u32;
    result.output_length = bytes as u32;
}

pub(crate) extern "win64" fn XApuDequeueResult(
    handle: *mut Connection,
    out: *mut ApuResult,
) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let Some(shared) = connection(handle) else {
        return E_INVALIDARG;
    };
    let mut state = lock(&shared);
    while state.ready == 0 && !state.results.is_empty() && !state.decoders.is_empty() {
        state.waiting += 1;
        state = shared.made.wait(state).unwrap_or_else(|e| e.into_inner());
        state.waiting -= 1;
    }
    if state.decoders.is_empty() {
        return E_INVALIDARG;
    }
    let Some(Slot { result, .. }) = state.results.pop_front() else {
        return PENDING_RESULTS;
    };
    state.ready -= 1;
    state.first += 1;
    let stream = result.id.stream as usize;
    state.queued[stream] -= 1;
    state.dequeued = state.dequeued.wrapping_add(1);
    put(out, result)
}

pub(crate) extern "win64" fn XApuGetResultCount(handle: *mut Connection, total: *mut u32) -> u32 {
    let Some(shared) = connection(handle) else {
        return 0;
    };
    let state = lock(&shared);
    if state.decoders.is_empty() {
        return 0;
    }
    // An optional out parameter: null is no error.
    put(total, state.dequeued);
    state.ready as u32
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "apu",
        dlls: &["xapu.dll"],
        exports: vec![
            hle_export!(XApuConnect),
            hle_export!(XApuDisconnect),
            hle_export!(XApuEnqueueCommand),
            hle_export!(XApuDequeueResult),
            hle_export!(XApuGetResultCount),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kodecs_opus::{Application, Encoder};

    fn id(kind: u32, stream: u32) -> CommandId {
        CommandId {
            kind,
            stream,
            sequence: 7,
            options: 0,
            context: 0x1234,
        }
    }

    fn connect(
        streams: u32,
        commands_per_stream: u32,
        memory: u32,
        options: u32,
    ) -> (*mut Connection, ConnectOutput) {
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams,
            commands_per_stream,
            memory,
            frames_per_output: 0,
            options,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        (handle, output)
    }

    fn activation(stream: u32, channels: u32) -> Activate {
        Activate {
            id: id(ACTIVATE, stream),
            channels,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        }
    }

    fn decode(
        stream: u32,
        input: *const u8,
        input_length: usize,
        output: *mut u8,
        frame_count: u32,
        output_length: u32,
    ) -> Process {
        Process {
            id: id(PROCESS, stream),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count,
            input_length: input_length as u32,
            input,
            output_length,
            output,
        }
    }

    fn run<T>(handle: *mut Connection, command: &T) -> ApuResult {
        assert_eq!(
            XApuEnqueueCommand(
                handle,
                std::ptr::from_ref(command).cast(),
                std::ptr::null_mut()
            ),
            S_OK
        );
        let mut result = ApuResult::default();
        assert_eq!(XApuDequeueResult(handle, &mut result), S_OK);
        result
    }

    fn a440(frame: usize, _channel: usize) -> f32 {
        (frame as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5
    }

    fn encode(channels: usize, sample: impl Fn(usize, usize) -> f32) -> Vec<u8> {
        let pcm: Vec<f32> = (0..960 * channels)
            .map(|i| sample(i / channels, i % channels))
            .collect();
        let mut encoder = Encoder::new(48_000, channels as u8, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode_float(&pcm, &mut packet).unwrap();
        packet[..n].to_vec()
    }

    fn place(base: *mut u8, packet: &[u8]) {
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, packet.len()) };
    }

    #[test]
    fn decodes_opus_as_the_title_drives_it() {
        assert_eq!(size_of::<ApuResult>(), 0x50);
        let (handle, output) = connect(256, 2, 0x10_4000, 1 | RESULT_EVENT);
        let base = output.memory.cast::<u8>();

        let activate = activation(3, 2);
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
            S_OK
        );

        let packet = encode(2, a440);
        place(base, &packet);
        let output_at = base.wrapping_add(0x14000);
        let process = Process {
            id: CommandId {
                options: SIGNAL,
                ..id(PROCESS, 3)
            },
            ..decode(3, base, packet.len(), output_at, 960, 0xf00 * 2)
        };
        let mut total = 0;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            S_OK
        );
        assert_eq!(total, 2);
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            QUEUE_FULL
        );
        assert_eq!(
            pengvin_win32::sync::WaitForSingleObject(output.result_event, 1_000),
            pengvin_win32::sync::WAIT_OBJECT_0
        );
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 2);

        let mut result = ApuResult::default();
        assert_eq!(XApuDequeueResult(handle, &mut result), S_OK);
        let first = result;
        let (kind, error, context) = (first.id.kind, first.error, first.id.context);
        assert_eq!((kind, error, context), (ACTIVATE, S_OK, 0x1234));
        assert_eq!(XApuDequeueResult(handle, &mut result), S_OK);
        let decoded = result;
        let (kind, error, frames, length) = (
            decoded.id.kind,
            decoded.error,
            decoded.frames,
            decoded.output_length,
        );
        assert_eq!((kind, error, frames, length), (PROCESS, S_OK, 960, 960 * 8));
        // SAFETY: the decoder wrote 960 stereo frames there.
        let pcm = unsafe { std::slice::from_raw_parts(output_at.cast::<f32>(), 1920) };
        let energy: f32 = pcm.iter().map(|s| s * s).sum::<f32>() / 1920.0;
        assert!(energy > 0.01, "decoded a tone, energy {energy}");
        assert_eq!(XApuDequeueResult(handle, &mut result), PENDING_RESULTS);
        let mut dequeued = 0;
        assert_eq!(XApuGetResultCount(handle, &mut dequeued), 0);
        assert_eq!(dequeued, 2);

        let mut stray = process;
        stray.id.stream = 4;
        let error = run(handle, &stray).error;
        assert_eq!(error, INVALID_STREAM);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }
}
