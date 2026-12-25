//! Captures real frame generation inputs (`backbuffer`, `depth`, `motion vectors`, and `Prepare`
//! metadata) into a `.pvfg` file during live gameplay for deterministic offline A/B replay.

mod sample;

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Arc, mpsc};

use crate::vk::context::{VkBufferAlloc, VkContext};
use crate::vk::ffi::*;

use super::{COLOUR, Generation, OwnImage, Prepare, barrier, buffer_region};

const MAGIC: &[u8; 8] = b"PVFG0001";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileHeader {
    pub width: u32,
    pub height: u32,
    pub depth_size: [u32; 2],
    pub motion_size: [u32; 2],
    pub color_format: VkFormat,
    pub depth_format: VkFormat,
    pub depth_aspect: VkFlags,
    pub motion_format: VkFormat,
    pub frame_count: u32,
    pub duration_ms: u32,
    pub pq: bool,
}

impl FileHeader {
    pub const SIZE: usize = 64;

    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut buf = [0u8; Self::SIZE];
        buf[0..8].copy_from_slice(MAGIC);
        let fields = [
            self.width,
            self.height,
            self.depth_size[0],
            self.depth_size[1],
            self.motion_size[0],
            self.motion_size[1],
            self.color_format as u32,
            self.depth_format as u32,
            self.depth_aspect,
            self.motion_format as u32,
            self.frame_count,
            self.duration_ms,
            u32::from(self.pq),
            0,
        ];
        for (i, v) in fields.iter().enumerate() {
            buf[8 + i * 4..12 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        buf
    }

    pub fn from_bytes(buf: &[u8; Self::SIZE]) -> Result<Self, String> {
        if &buf[0..8] != MAGIC {
            return Err(String::from("not a PVFG0001 capture file"));
        }
        let u = |i: usize| u32::from_le_bytes(buf[8 + i * 4..12 + i * 4].try_into().unwrap());
        Ok(Self {
            width: u(0),
            height: u(1),
            depth_size: [u(2), u(3)],
            motion_size: [u(4), u(5)],
            color_format: u(6) as VkFormat,
            depth_format: u(7) as VkFormat,
            depth_aspect: u(8),
            motion_format: u(9) as VkFormat,
            frame_count: u(10),
            duration_ms: u(11),
            pq: u(12) != 0,
        })
    }

    /// Measured native capture frame rate when `duration_ms` was recorded.
    pub fn captured_fps(&self) -> Option<f64> {
        if self.frame_count >= 2 && self.duration_ms > 0 {
            Some((self.frame_count - 1) as f64 * 1000.0 / self.duration_ms as f64)
        } else {
            None
        }
    }

    pub fn color_bytes(&self) -> usize {
        (self.width as usize) * (self.height as usize) * 4
    }

    pub fn depth_bytes(&self) -> usize {
        (self.depth_size[0] as usize) * (self.depth_size[1] as usize) * 4
    }

    pub fn motion_bytes(&self) -> usize {
        (self.motion_size[0] as usize) * (self.motion_size[1] as usize) * 4
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FrameMeta {
    pub title_frame: u64,
    pub values: Prepare,
}

impl FrameMeta {
    pub const SIZE: usize = 104;

    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let v = &self.values;
        let floats = v.jitter.into_iter().chain(v.motion_scale).chain([v.near, v.far, v.fov]).map(f32::to_bits);
        let camera = v.camera.unwrap_or_default().into_iter().flatten().map(f32::to_bits);
        let words = v.render.into_iter().chain(floats).chain([v.upscaler_flags, u32::from(v.camera.is_some())]).chain(camera).chain([u32::from(v.reset)]);
        let mut buf = [0u8; Self::SIZE];
        buf[0..8].copy_from_slice(&self.title_frame.to_le_bytes());
        for (at, word) in buf[8..].chunks_exact_mut(4).zip(words) {
            at.copy_from_slice(&word.to_le_bytes());
        }
        buf
    }

    pub fn from_bytes(buf: &[u8; Self::SIZE]) -> Self {
        let mut words = buf[8..].as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w));
        let mut next = || words.next().unwrap_or_default();
        let render = [next(), next()];
        let [jitter, motion_scale] = [(); 2].map(|()| [f32::from_bits(next()), f32::from_bits(next())]);
        let [near, far, fov] = [(); 3].map(|()| f32::from_bits(next()));
        let upscaler_flags = next();
        let has_camera = next() != 0;
        let camera = [[(); 3]; 4].map(|row| row.map(|()| f32::from_bits(next())));
        Self {
            title_frame: u64::from_le_bytes(buf[0..8].try_into().unwrap()),
            values: Prepare {
                render,
                jitter,
                motion_scale,
                near,
                far,
                fov,
                upscaler_flags,
                camera: has_camera.then_some(camera),
                reset: next() != 0,
                // Not in the capture format: what FSR frame generation alone reads.
                frame_ms: 0.0,
                metres: 0.0,
            },
        }
    }
}

pub struct CapturedFrame {
    pub meta: FrameMeta,
    pub color: Vec<u8>,
    pub depth: Vec<u8>,
    pub motion: Vec<u8>,
}

pub struct Reader {
    pub header: FileHeader,
    file: File,
    read: u32,
}

impl Reader {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut hbuf = [0u8; FileHeader::SIZE];
        file.read_exact(&mut hbuf).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut header = FileHeader::from_bytes(&hbuf)?;
        if header.frame_count == 0
            && let Ok(meta) = file.metadata()
        {
            let stride = FrameMeta::SIZE + header.color_bytes() + header.depth_bytes() + header.motion_bytes();
            let avail = meta.len().saturating_sub(FileHeader::SIZE as u64) as usize;
            if stride > 0 {
                header.frame_count = (avail / stride) as u32;
            }
        }
        Ok(Self { header, file, read: 0 })
    }

    pub fn next_frame(&mut self) -> Result<Option<CapturedFrame>, String> {
        if self.read >= self.header.frame_count {
            return Ok(None);
        }
        let mut mbuf = [0u8; FrameMeta::SIZE];
        self.file.read_exact(&mut mbuf).map_err(|e| format!("frame {}: {e}", self.read))?;
        let meta = FrameMeta::from_bytes(&mbuf);
        let mut read = |what: &str, bytes: usize| {
            let mut buf = vec![0u8; bytes];
            self.file.read_exact(&mut buf).map(|()| buf).map_err(|e| format!("frame {} {what}: {e}", self.read))
        };
        let color = read("color", self.header.color_bytes())?;
        let depth = read("depth", self.header.depth_bytes())?;
        let motion = read("motion", self.header.motion_bytes())?;
        self.read += 1;
        Ok(Some(CapturedFrame { meta, color, depth, motion }))
    }

    pub fn read_all(path: &Path) -> Result<(FileHeader, Vec<CapturedFrame>), String> {
        let mut reader = Self::open(path)?;
        let header = reader.header;
        let mut frames = Vec::with_capacity(header.frame_count as usize);
        while let Some(frame) = reader.next_frame()? {
            frames.push(frame);
        }
        Ok((header, frames))
    }
}

pub(super) fn readback_buffer(ctx: &'static VkContext, bytes: u64) -> Result<VkBufferAlloc, crate::vk::VkError> {
    let host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    ctx.create_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, false)
        .or_else(|_| ctx.create_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host, false))
}

struct Writer {
    tx: mpsc::SyncSender<Option<Vec<u8>>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Writer {
    fn open(path: &Path, capacity: usize, header: impl Fn(u32, u32) -> [u8; 64] + Send + 'static) -> std::io::Result<Self> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = File::create(path)?;
        file.write_all(&header(0, 0))?;
        let path = path.to_owned();
        let (tx, rx) = mpsc::sync_channel::<Option<Vec<u8>>>(capacity);
        let worker = std::thread::Builder::new().name("pengvin-capture".into()).spawn(move || {
            let write = || -> std::io::Result<u32> {
                let mut out = BufWriter::with_capacity(4 * 1024 * 1024, file);
                let mut count = 0;
                let mut first = None;
                let mut duration = 0;
                while let Ok(Some(frame)) = rx.recv() {
                    let now = std::time::Instant::now();
                    duration = now.duration_since(*first.get_or_insert(now)).as_millis().min(u32::MAX as u128) as u32;
                    out.write_all(&frame)?;
                    count += 1;
                }
                out.seek(SeekFrom::Start(0))?;
                out.write_all(&header(count, duration))?;
                out.flush()?;
                Ok(count)
            };
            match write() {
                Ok(frames) => tracing::info!(%frames, path = %path.display(), "Capture written"),
                Err(why) => tracing::warn!(%why, path = %path.display(), "Capture write failed"),
            }
        })?;
        Ok(Self { tx, worker: Some(worker) })
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        let _ = self.tx.send(None);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

pub struct Pending<const N: usize> {
    writer: Arc<Writer>,
    meta: [u8; N],
    pub bytes: usize,
    remaining: u32,
}

impl<const N: usize> Pending<N> {
    pub fn send(self, pixels: &[u8]) {
        let mut frame = Vec::with_capacity(N + self.bytes);
        frame.extend_from_slice(&self.meta);
        frame.extend_from_slice(pixels);
        let _ = self.writer.tx.send(Some(frame));
    }
}

pub struct Recording<H> {
    cfg: &'static crate::settings::Capture,
    skip: u32,
    remaining: u32,
    stream: Option<(H, Arc<Writer>)>,
}

impl<H: Copy + PartialEq + Send + 'static> Recording<H> {
    pub fn new(cfg: &'static crate::settings::Capture, frames: u32) -> Self {
        Self { cfg, skip: cfg.skip, remaining: frames, stream: None }
    }

    pub fn ready(&mut self) -> bool {
        if let Some((_, writer)) = &self.stream && writer.worker.as_ref().is_some_and(|w| w.is_finished()) {
            self.stop();
        }
        if self.remaining == 0 || (self.cfg.on_measured && !crate::frame::benchmark_measured_active()) {
            return false;
        }
        if self.skip > 0 {
            self.skip -= 1;
            return false;
        }
        true
    }

    pub fn stop(&mut self) {
        self.remaining = 0;
        self.stream = None;
    }

    pub fn next<const N: usize>(&mut self, header: H, meta: [u8; N], bytes: usize, capacity: usize,
        encode: fn(H, u32, u32) -> [u8; 64],
    ) -> Option<Pending<N>> {
        if self.remaining == 0 {
            return None;
        }
        if self.stream.is_none() {
            let path = self.cfg.path.as_ref();
            match Writer::open(path, capacity, move |n, ms| encode(header, n, ms)) {
                Ok(writer) => self.stream = Some((header, Arc::new(writer))),
                Err(why) => {
                    tracing::warn!(%why, path = %path.display(), "Could not start capture");
                    self.stop();
                    return None;
                }
            }
        }
        let (current, writer) = self.stream.as_ref()?;
        if header != *current {
            tracing::warn!("Capture stopped because the image layout changed");
            self.stop();
            return None;
        }
        self.remaining -= 1;
        let pending = Pending { writer: Arc::clone(writer), meta, bytes, remaining: self.remaining };
        if self.remaining == 0 {
            self.stop();
        }
        Some(pending)
    }
}

pub fn capture_images(ctx: &VkContext, cmd: VkCommandBuffer, buffer: VkBuffer, images: &[(VkImage, usize, VkFlags, [u32; 2])]) {
    for &(image, offset, aspect, size) in images {
        let region = buffer_region(offset, aspect, size);
        unsafe { ctx.image_to_buffer(cmd, (image, VK_IMAGE_LAYOUT_GENERAL), buffer, &[region]) };
    }
}

struct SlotBuffer {
    alloc: VkBufferAlloc,
    pending: Option<Pending<{ FrameMeta::SIZE }>>,
    sample: Option<sample::Sample>,
}

pub(crate) struct Recorder {
    ctx: &'static VkContext,
    recording: Recording<FileHeader>,
    waiting: bool,
    last_toggles: u8,
    slots: Vec<Option<SlotBuffer>>,
    sample_at: u32,
    queued: u32,
    preview_writer: Option<std::thread::JoinHandle<()>>,
}

impl Recorder {
    pub fn from_settings(ctx: &'static VkContext, slot_count: usize) -> Option<Self> {
        let cfg = crate::settings::settings().fg_capture.as_ref()?;
        let waiting = cfg.frames == 0;
        let frames = if waiting { 1500 } else { cfg.frames };
        tracing::info!(path = %cfg.path.as_ref().display(), frames, skip = cfg.skip, manual_hotkey = waiting,
            "Frame generation capture armed (Shift+F9 to start/stop)");
        Some(Self {
            ctx,
            recording: Recording::new(cfg, frames),
            sample_at: crate::settings::settings().fg_capture_sample,
            queued: 0,
            preview_writer: None,
            waiting,
            last_toggles: crate::frame::hud().capture_toggles,
            slots: (0..slot_count).map(|_| None).collect(),
        })
    }

    pub fn collect(&mut self, slot: usize) {
        let Some(Some(sb)) = self.slots.get_mut(slot) else { return };
        let Some(frame) = sb.pending.take() else { return };
        // SAFETY: `slot`'s GPU submission has finished; `alloc` is host-visible and coherent.
        let src = unsafe { std::slice::from_raw_parts(sb.alloc.mapped, frame.bytes) };
        frame.send(src);
        if let Some(images) = sb.sample.take().and_then(|sample| sample.collect(src)) {
            let path = self.recording.cfg.path.clone();
            self.preview_writer = std::thread::Builder::new().name("pengvin-fg-preview".into())
                .spawn(move || images.save(path.as_ref()))
                .inspect_err(|why| tracing::warn!(%why, "Cannot start frame preview writer")).ok();
        }
    }

    /// The copy was recorded but never submitted. Do not read this slot at teardown.
    pub(super) fn discard(&mut self, slot: usize) {
        if let Some(Some(sb)) = self.slots.get_mut(slot) {
            if sb.pending.take().is_some() {
                self.queued -= 1;
            }
            sb.sample = None;
        }
    }

    pub(super) fn record(
        &mut self, cmd: VkCommandBuffer, slot: usize, back: &OwnImage, generation: &Generation,
        generated: usize, split: bool,
    ) {
        let inputs = &generation.inputs;
        let rec = &mut self.recording;
        let now = crate::frame::hud().capture_toggles;
        if now != self.last_toggles {
            self.last_toggles = now;
            if self.waiting || rec.skip > 0 {
                self.waiting = false;
                rec.skip = 0;
                tracing::info!("Frame generation capture STARTED (Shift+F9)");
            } else if rec.stream.is_some() {
                rec.stop();
                tracing::info!("Frame generation capture STOPPED (Shift+F9)");
            }
        }
        if self.waiting || !rec.ready() {
            return;
        }
        let header = FileHeader {
            width: back.size[0], height: back.size[1], depth_size: inputs.depth.size, motion_size: inputs.motion.size,
            color_format: back.format, depth_format: inputs.depth.format, depth_aspect: inputs.depth.aspect,
            motion_format: inputs.motion.format, frame_count: 0, duration_ms: 0, pq: generation.pq,
        };
        let (cb, db) = (header.color_bytes(), header.depth_bytes());
        let total = cb + db + header.motion_bytes();
        let meta = FrameMeta { title_frame: generation.title_frame, values: generation.values };
        let Some(frame) = rec.next(header, meta.to_bytes(), total, 64, |h, frame_count, duration_ms| {
            FileHeader { frame_count, duration_ms, ..h }.to_bytes()
        }) else { return };
        if self.slots[slot].is_none() {
            match readback_buffer(self.ctx, total as u64) {
                Ok(alloc) => self.slots[slot] = Some(SlotBuffer { alloc, pending: None, sample: None }),
                Err(why) => {
                    tracing::warn!(%why, "Frame generation capture: could not allocate readback buffer");
                    rec.stop();
                    return;
                }
            }
        }
        let Some(sb) = self.slots[slot].as_mut() else { return };
        capture_images(self.ctx, cmd, sb.alloc.buffer, &[
            (back.image, 0, COLOUR.aspectMask, back.size),
            (inputs.depth.image, cb, inputs.depth.aspect, inputs.depth.size),
            (inputs.motion.image, cb + db, COLOUR.aspectMask, inputs.motion.size),
        ]);
        barrier(self.ctx, cmd, &[]);
        sb.pending = Some(frame);
        self.queued += 1;
        if self.queued == self.sample_at {
            sb.sample = sample::Sample::new(self.ctx, header, generation.title_frame, generated, split);
        }
    }

    pub(super) fn intermediate(&self, slot: usize, cmd: VkCommandBuffer, k: usize, image: VkImage) {
        if let Some(sample) = self.slots[slot].as_ref().and_then(|s| s.sample.as_ref()) {
            sample.intermediate(self.ctx, cmd, k, image);
        }
    }

    pub(in crate::vk) fn composed(
        &mut self, slot: usize, cmd: VkCommandBuffer, format: VkFormat, generated: &[VkImage], real: VkImage, made: usize,
    ) {
        if let Some(sample) = self.slots[slot].as_mut().and_then(|s| s.sample.as_mut()) {
            sample.composed(self.ctx, cmd, format, generated, real, made);
        }
    }

    pub fn finish(&mut self) {
        self.recording.stop();
        if self.sample_at > self.queued {
            tracing::warn!(requested = self.sample_at, captured = self.queued, "Capture ended before the requested frame sample");
            self.sample_at = 0;
        }
        let mut pending: Vec<_> = self.slots.iter().enumerate().filter_map(|(i, s)| {
            Some((s.as_ref()?.pending.as_ref()?.remaining, i))
        }).collect();
        pending.sort_unstable_by_key(|&(left, _)| std::cmp::Reverse(left));
        for (_, i) in pending {
            self.collect(i);
        }
        self.slots.clear();
        if let Some(writer) = self.preview_writer.take() {
            let _ = writer.join();
        }
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        self.finish();
    }
}
