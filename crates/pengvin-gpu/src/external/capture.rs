//! Captures real pre-upscale inputs (`color`, `depth`, `motion vectors`, `output` reference, and
//! dispatch metadata) into a `.pvup` file during live gameplay or benchmark flights for
//! deterministic offline A/B upscaler replay.

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use pengvin_probe::Mutex;

use crate::d3d12x::{backend, readback};
use crate::vk::dlssg::{capture::Recording, input_format};
use crate::vk::ffi::*;
use super::{FFX_R9G9B9E5_SHAREDEXP, FFX_R11G11B10_FLOAT, FFX_R16G16B16A16_FLOAT, Image};

const MAGIC: &[u8; 8] = b"PVUP0001";
const MAX_BUFFERS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileHeader {
    pub render_size: [u32; 2],
    pub output_size: [u32; 2],
    pub color_format: VkFormat,
    pub depth_format: VkFormat,
    pub depth_aspect: VkFlags,
    pub motion_format: VkFormat,
    pub output_format: VkFormat,
    pub upscaler_flags: u32,
    pub frame_count: u32,
    pub color_bpp: u32,
    pub depth_bpp: u32,
    pub motion_bpp: u32,
    pub output_bpp: u32,
}

impl FileHeader {
    pub const SIZE: usize = 64;

    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut buf = [0u8; Self::SIZE];
        buf[0..8].copy_from_slice(MAGIC);
        let fields = [
            self.render_size[0],
            self.render_size[1],
            self.output_size[0],
            self.output_size[1],
            self.color_format as u32,
            self.depth_format as u32,
            self.depth_aspect,
            self.motion_format as u32,
            self.output_format as u32,
            self.upscaler_flags,
            self.frame_count,
            self.color_bpp,
            self.depth_bpp,
            (self.motion_bpp & 0xffff) | ((self.output_bpp & 0xffff) << 16),
        ];
        for (i, v) in fields.iter().enumerate() {
            buf[8 + i * 4..12 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        buf
    }

    pub fn from_bytes(buf: &[u8; Self::SIZE]) -> Result<Self, String> {
        if &buf[0..8] != MAGIC {
            return Err(String::from("not a PVUP0001 upscaler capture file"));
        }
        let u = |i: usize| u32::from_le_bytes(buf[8 + i * 4..12 + i * 4].try_into().unwrap());
        let packed = u(13);
        Ok(Self {
            render_size: [u(0), u(1)],
            output_size: [u(2), u(3)],
            color_format: u(4) as VkFormat,
            depth_format: u(5) as VkFormat,
            depth_aspect: u(6),
            motion_format: u(7) as VkFormat,
            output_format: u(8) as VkFormat,
            upscaler_flags: u(9),
            frame_count: u(10),
            color_bpp: u(11),
            depth_bpp: u(12),
            motion_bpp: packed & 0xffff,
            output_bpp: (packed >> 16) & 0xffff,
        })
    }

    pub fn color_bytes(&self) -> usize {
        self.render_size[0] as usize * self.render_size[1] as usize * self.color_bpp as usize
    }

    pub fn depth_bytes(&self) -> usize {
        self.render_size[0] as usize * self.render_size[1] as usize * self.depth_bpp as usize
    }

    pub fn motion_bytes(&self) -> usize {
        self.render_size[0] as usize * self.render_size[1] as usize * self.motion_bpp as usize
    }

    pub fn output_bytes(&self) -> usize {
        self.output_size[0] as usize * self.output_size[1] as usize * self.output_bpp as usize
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FrameMeta {
    pub render_size: [u32; 2],
    pub output_size: [u32; 2],
    pub jitter: [f32; 2],
    pub motion_scale: [f32; 2],
    pub frame_ms: f32,
    pub pre_exposure: f32,
    pub near: f32,
    pub far: f32,
    pub fov: f32,
    pub reset: u32,
    pub flags: u32,
}

impl FrameMeta {
    pub const SIZE: usize = 64;

    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut buf = [0u8; Self::SIZE];
        let fields = [
            self.render_size[0],
            self.render_size[1],
            self.output_size[0],
            self.output_size[1],
            self.jitter[0].to_bits(),
            self.jitter[1].to_bits(),
            self.motion_scale[0].to_bits(),
            self.motion_scale[1].to_bits(),
            self.frame_ms.to_bits(),
            self.pre_exposure.to_bits(),
            self.near.to_bits(),
            self.far.to_bits(),
            self.fov.to_bits(),
            self.reset,
            self.flags,
            0,
        ];
        for (i, v) in fields.iter().enumerate() {
            buf[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        buf
    }

    pub fn from_bytes(buf: &[u8; Self::SIZE]) -> Self {
        let u = |i: usize| u32::from_le_bytes(buf[i * 4..(i + 1) * 4].try_into().unwrap());
        Self {
            render_size: [u(0), u(1)],
            output_size: [u(2), u(3)],
            jitter: [f32::from_bits(u(4)), f32::from_bits(u(5))],
            motion_scale: [f32::from_bits(u(6)), f32::from_bits(u(7))],
            frame_ms: f32::from_bits(u(8)),
            pre_exposure: f32::from_bits(u(9)),
            near: f32::from_bits(u(10)),
            far: f32::from_bits(u(11)),
            fov: f32::from_bits(u(12)),
            reset: u(13),
            flags: u(14),
        }
    }
}

pub struct CapturedFrame {
    pub meta: FrameMeta,
    pub color: Vec<u8>,
    pub depth: Vec<u8>,
    pub motion: Vec<u8>,
    pub reference_output: Vec<u8>,
}

pub struct Reader;

impl Reader {
    pub fn read_all(path: &Path) -> Result<(FileHeader, Vec<CapturedFrame>), String> {
        let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut hbuf = [0u8; FileHeader::SIZE];
        file.read_exact(&mut hbuf)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let mut header = FileHeader::from_bytes(&hbuf)?;
        if header.render_size.into_iter().chain(header.output_size).any(|n| !(1..=16384).contains(&n))
            || [header.color_bpp, header.depth_bpp, header.motion_bpp, header.output_bpp].into_iter().any(|n| !matches!(n, 4 | 8))
        {
            return Err("Invalid PVUP image dimensions or pixel size".into());
        }
        let (cb, db, mb, ob) = (
            header.color_bytes(),
            header.depth_bytes(),
            header.motion_bytes(),
            header.output_bytes(),
        );
        let stride = FrameMeta::SIZE + cb + db + mb + ob;
        let payload = file.metadata().map_err(|e| e.to_string())?.len() - FileHeader::SIZE as u64;
        if payload == 0 || payload % stride as u64 != 0 {
            return Err("Incomplete PVUP capture".into());
        }
        let count = u32::try_from(payload / stride as u64).map_err(|e| e.to_string())?;
        if header.frame_count != 0 && header.frame_count != count {
            return Err("PVUP frame count does not match the capture".into());
        }
        header.frame_count = count;
        let mut frames = Vec::with_capacity(header.frame_count as usize);
        let mut mbuf = [0u8; FrameMeta::SIZE];
        for _ in 0..header.frame_count {
            file.read_exact(&mut mbuf).map_err(|e| e.to_string())?;
            let meta = FrameMeta::from_bytes(&mbuf);
            let mut color = vec![0u8; cb];
            let mut depth = vec![0u8; db];
            let mut motion = vec![0u8; mb];
            let mut reference_output = vec![0u8; ob];
            for data in [&mut color, &mut depth, &mut motion, &mut reference_output] {
                file.read_exact(data).map_err(|e| e.to_string())?;
            }
            frames.push(CapturedFrame {
                meta,
                color,
                depth,
                motion,
                reference_output,
            });
        }
        Ok((header, frames))
    }
}

fn ffx_to_vk(desc: &[u32; 8]) -> Option<(VkFormat, VkFlags, u32)> {
    match desc[1] {
        FFX_R16G16B16A16_FLOAT => Some((VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, 8)),
        FFX_R11G11B10_FLOAT => Some((VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_IMAGE_ASPECT_COLOR_BIT, 4)),
        FFX_R9G9B9E5_SHAREDEXP => Some((VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, VK_IMAGE_ASPECT_COLOR_BIT, 4)),
        _ => input_format(desc).map(|(format, aspect)| (format, aspect, 4)),
    }
}

struct Recorder {
    recording: Recording<FileHeader>,
    buffers: Arc<()>,
}

static RECORDER: Mutex<Option<Recorder>> = Mutex::new(None);

pub fn record(cmd: VkCommandBuffer, color: &Image, depth: &Image, motion: &Image, output: &Image, meta: FrameMeta) {
    let Some(cfg) = crate::settings::settings().upscaler_capture.as_ref() else { return };
    let Some(vk) = backend::get() else { return };
    let mut guard = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
    let rec = guard.get_or_insert_with(|| {
        tracing::info!(path = %cfg.path.as_ref().display(), frames = cfg.frames, skip = cfg.skip,
            on_measured = cfg.on_measured, "Upscaler capture armed");
        Recorder { recording: Recording::new(cfg, cfg.frames), buffers: Arc::new(()) }
    });
    if !rec.recording.ready() || Arc::strong_count(&rec.buffers) > MAX_BUFFERS {
        return;
    }
    let [Some((cf, ca, cbpp)), Some((df, da, dbpp)), Some((mf, ma, mbpp)), Some((of, oa, obpp))] =
        [color, depth, motion, output].map(|img| ffx_to_vk(&img.description)) else { return };
    let header = FileHeader {
        render_size: [color.description[2], color.description[3]],
        output_size: [output.description[2], output.description[3]],
        color_format: cf,
        depth_format: df,
        depth_aspect: da,
        motion_format: mf,
        output_format: of,
        upscaler_flags: meta.flags,
        frame_count: 0,
        color_bpp: cbpp,
        depth_bpp: dbpp,
        motion_bpp: mbpp,
        output_bpp: obpp,
    };
    let (cb, db, mb) = (header.color_bytes(), header.depth_bytes(), header.motion_bytes());
    let total = cb + db + mb + header.output_bytes();
    let Some(frame) = rec.recording.next(header, meta.to_bytes(), total, 4, |h, frame_count, _| {
        FileHeader { frame_count, ..h }.to_bytes()
    }) else { return };
    let buffers = Arc::clone(&rec.buffers);
    let land = move |pixels: &[u8]| {
        let _held = buffers;
        frame.send(pixels);
    };
    if !readback::capture(vk, cmd, total, Box::new(land), &[
        (color.image, 0, ca, header.render_size),
        (depth.image, cb, da, header.render_size),
        (motion.image, cb + db, ma, header.render_size),
        (output.image, cb + db + mb, oa, header.output_size),
    ]) {
        tracing::warn!("Upscaler capture: could not allocate readback buffer");
        rec.recording.stop();
    }
}
