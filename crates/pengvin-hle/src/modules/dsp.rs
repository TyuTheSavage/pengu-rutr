//! Status block: second word is the ticket of the last completed command, fourth its result; the title checks it one block later and treats a late command as an overrun.
// shortcut: stereo and other transforms are not computed (short ones pass input through louder, the rest are silent) and ignore gains;
// a convolution ramps its block linearly from the command's first gain towards its second.
#![allow(non_snake_case)]

use pengvin_probe::Mutex;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::{Arc, Condvar, OnceLock};

use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

struct Convolution {
    available: std::sync::Mutex<Option<Box<convolve::Convolver>>>,
    ready: Condvar,
}

impl Convolution {
    fn take(&self, submitting: bool) -> Box<convolve::Convolver> {
        let mut slot = self.available.lock().unwrap_or_else(|e| e.into_inner());
        if submitting && slot.is_none() {
            census::dsp_overrun();
        }
        loop {
            if let Some(convolver) = slot.take() {
                return convolver;
            }
            slot = self.ready.wait(slot).unwrap_or_else(|e| e.into_inner());
        }
    }
}

struct DspJob {
    stream: Arc<Convolution>,
    convolver: Box<convolve::Convolver>,
    status: Arc<Status>,
    output: usize,
    samples: usize,
    gains: [f32; 2],
    ticket: u32,
}

impl DspJob {
    fn run(mut self) {
        let output = if self.output == 0 {
            None
        } else {
            Some(unsafe { std::slice::from_raw_parts_mut(self.output as *mut f32, self.samples) })
        };
        self.convolver.process_scratch(output, self.gains);
        let mut slot = self
            .stream
            .available
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *slot = Some(self.convolver);
        self.status.complete(self.ticket);
        self.stream.ready.notify_one();
    }
}

struct DspWorker {
    queue: std::sync::Mutex<VecDeque<DspJob>>,
    wake: Condvar,
}

fn dsp_worker() -> Option<&'static Arc<DspWorker>> {
    static WORKER: OnceLock<Option<Arc<DspWorker>>> = OnceLock::new();
    WORKER
        .get_or_init(|| {
            let worker = Arc::new(DspWorker {
                queue: std::sync::Mutex::new(VecDeque::new()),
                wake: Condvar::new(),
            });
            let w = Arc::clone(&worker);
            std::thread::Builder::new()
                .name("pengvin-dsp".into())
                .spawn(move || {
                    pengvin_gpu::topology::pin_background_worker();
                    pengvin_linux::thread::prefer_latency();
                    loop {
                        let job = {
                            let mut q = w.queue.lock().unwrap_or_else(|e| e.into_inner());
                            while q.is_empty() {
                                q = w.wake.wait(q).unwrap_or_else(|e| e.into_inner());
                            }
                            q.pop_front().unwrap()
                        };
                        job.run();
                    }
                })
                .ok()
                .map(|_| worker)
        })
        .as_ref()
}

mod convolve;

use super::audio::census;
use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;
const PASS_IR_FLOATS: u32 = 0x1_0000;
const PASS_GAIN: f32 = 5.0;

pub(crate) struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
}

#[derive(Clone, Copy)]
#[repr(C, packed)]
pub(crate) struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

#[repr(C)]
pub(crate) struct Status {
    submitted: AtomicU32,
    completed: AtomicU32,
    reserved: u32,
    result: AtomicI32,
}

impl Status {
    fn submit(&self) -> u32 {
        self.submitted
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1)
    }

    fn complete(&self, ticket: u32) {
        self.result.store(S_OK, Ordering::Relaxed);
        self.completed.store(ticket, Ordering::Release);
    }
}

pub(crate) struct Stream {
    dsp: *mut Dsp,
    frames: u32,
    channels: u32,
    passes: bool,
    convolution: Option<Arc<Convolution>>,
    status: Arc<Status>,
}

#[repr(C)]
pub(crate) struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub(crate) extern "win64" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || !(1..=2).contains(&max_channels)
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::info!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP connected"
    );
    let dsp = Box::new(Dsp {
        max_streams,
        active: Mutex::new(0),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub(crate) extern "win64" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

pub(crate) extern "win64" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        census::dsp_activate(desc.kind, desc.options, desc.channels, census::DSP_REFUSED);
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels, ir_floats) = (
        desc.kind,
        desc.options,
        desc.frames,
        desc.channels,
        desc.ir_floats,
    );
    let passes = kind == CONVOLUTION && ir_floats <= PASS_IR_FLOATS;
    let convolver = convolver(desc);
    let outcome = match (&convolver, passes) {
        (Some(_), _) => census::DSP_DONE,
        (None, true) => census::DSP_PASS,
        (None, false) => census::DSP_SILENT,
    };
    tracing::debug!(
        kind,
        options,
        frames,
        channels,
        ir_floats,
        passes,
        "audio DSP stream activated"
    );
    {
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }
    census::dsp_activate(kind, options, channels, outcome);
    let state = Arc::new(Status {
        submitted: AtomicU32::new(0),
        completed: AtomicU32::new(0),
        reserved: 0,
        result: AtomicI32::new(S_OK),
    });
    let new = Box::new(Stream {
        dsp,
        frames,
        channels,
        passes,
        convolution: convolver.map(|c| {
            Arc::new(Convolution {
                available: std::sync::Mutex::new(Some(c)),
                ready: Condvar::new(),
            })
        }),
        status: state,
    });
    unsafe {
        status.write(Arc::as_ptr(&new.status));
        stream.write(Box::into_raw(new));
    }
    S_OK
}

pub(crate) extern "win64" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    let stream = unsafe { Box::from_raw(stream) };
    if let Some(convolution) = &stream.convolution {
        drop(convolution.take(false));
    }
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

fn convolver(desc: &StreamDesc) -> Option<Box<convolve::Convolver>> {
    let (kind, frames, channels, floats, ir) = (
        desc.kind,
        desc.frames,
        desc.channels,
        desc.ir_floats,
        desc.ir,
    );
    if kind != CONVOLUTION || channels != 1 || ir.is_null() || floats == 0 {
        return None;
    }
    let block = frames as usize;
    // The FFT is radix-2: the title was seen to use blocks of 1024 frames.
    if !block.is_power_of_two() {
        tracing::warn!(
            frames,
            "audio DSP convolution of a block size not a power of two: not convolved"
        );
        return None;
    }
    let fft = convolve::Fft::new(2 * block);
    let Some(response) = convolve::response(ir_floats(ir, floats), block, &fft) else {
        tracing::warn!(
            frames,
            floats,
            "audio DSP response in a layout not known: not convolved"
        );
        return None;
    };
    let convolver = convolve::Convolver::new(&response, block, fft);
    tracing::debug!(
        frames,
        floats,
        partitions = convolver.partitions(),
        "audio DSP convolution"
    );
    Some(Box::new(convolver))
}

pub(crate) extern "win64" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream from `XDspActivate`, the title's command.
    let (stream_ref, command) = unsafe { (&*stream, &*command) };
    let samples = (stream_ref.frames * stream_ref.channels) as usize;
    if let Some(convolution) = &stream_ref.convolution {
        let mut convolver = convolution.take(true);
        let scratch = convolver.input_scratch_mut();
        if command.input.is_null() {
            scratch.fill(0.0);
        } else {
            scratch.copy_from_slice(unsafe { std::slice::from_raw_parts(command.input, samples) });
        }
        let next = stream_ref.status.submit();
        if !ticket.is_null() {
            unsafe { ticket.write(next) };
        }
        let job = DspJob {
            stream: Arc::clone(convolution),
            convolver,
            status: Arc::clone(&stream_ref.status),
            output: command.output as usize,
            samples,
            gains: command.gains,
            ticket: next,
        };
        if let Some(worker) = dsp_worker() {
            worker
                .queue
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_back(job);
            worker.wake.notify_one();
        } else {
            job.run();
        }
        return S_OK;
    }
    if !command.output.is_null() {
        census::dsp_block_undone();
        if stream_ref.passes && !command.input.is_null() {
            unsafe {
                std::ptr::copy(command.input, command.output, samples);
                for sample in std::slice::from_raw_parts_mut(command.output, samples) {
                    *sample = if sample.is_finite() {
                        (*sample * PASS_GAIN).clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                }
            }
        } else {
            // SAFETY: the title's output buffer holds one block of the stream.
            unsafe { std::ptr::write_bytes(command.output, 0, samples) };
        }
    }
    let next = stream_ref.status.submit();
    stream_ref.status.complete(next);
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    S_OK
}

fn ir_floats<'a>(ir: *const f32, floats: u32) -> &'a [f32] {
    // SAFETY: the title's impulse response of `floats` floats, readable
    // while its stream is active.
    unsafe { std::slice::from_raw_parts(ir, floats as usize) }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deactivate_drains_in_flight_convolution_before_returning() {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                30,
                0x80,
                1,
                &mut dsp
            ),
            S_OK
        );
        let block = 0x400;
        let h: Vec<f32> = (0..(block * 4))
            .map(|i| (i as f32 * 0.25).sin() * (-(i as f32) / 600.0).exp())
            .collect();
        let ir = convolve::stored(&h, block);
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 0,
            frames: block as u32,
            channels: 1,
            ir_floats: ir.len() as u32,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        let mut impulse = vec![0f32; block];
        impulse[0] = 1.0;
        let silence = vec![0f32; block];
        let sentinel = -999.0_f32;
        let mut outputs: Vec<Vec<f32>> = (0..4).map(|_| vec![sentinel; block]).collect();
        for (n, out) in outputs.iter_mut().enumerate() {
            let cmd = Command {
                gains: [1.0, 1.0],
                input: if n == 0 {
                    impulse.as_ptr()
                } else {
                    silence.as_ptr()
                },
                output: out.as_mut_ptr(),
                reserved: 0,
            };
            let mut ticket = 0;
            assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
            assert_eq!(ticket, (n + 1) as u32);
        }
        // Deactivate immediately without spinning on `status.completed`; the drain must wait
        // for all queued blocks to finish writing into `outputs` before returning.
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert!(
            outputs.last().unwrap().iter().all(|&s| s != sentinel),
            "last block output still contains sentinel after XDspDeactivate"
        );
        let err = outputs
            .last()
            .unwrap()
            .iter()
            .zip(&h[block * 3..block * 4])
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(err < 1e-2, "largest error {err}");
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }
}
