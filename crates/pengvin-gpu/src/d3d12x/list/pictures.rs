use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::mpsc;

use pengvin_probe::Mutex;

use crate::vk::ffi::*;
use crate::vk::{Plane, VkContext, VkError};

const QUEUED: usize = 6;

static LEFT: AtomicU32 = AtomicU32::new(0);
static UNWRITTEN: AtomicU32 = AtomicU32::new(0);
static OUT: Mutex<Option<mpsc::SyncSender<Picture>>> = Mutex::new(None);

struct Picture {
    frame: u64,
    live: u128,
    format: u32,
    width: u32,
    height: u32,
    texel: u32,
    bytes: Vec<u8>,
}

pub fn open(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|why| format!("{}: {why}", dir.display()))?;
    let (send, pictures) = mpsc::sync_channel::<Picture>(QUEUED);
    let dir = dir.to_path_buf();
    std::thread::Builder::new()
        .name("frame-pictures".into())
        .spawn(move || {
            for picture in pictures {
                if let Err(why) = write(&dir, &picture) {
                    tracing::error!(frame = picture.frame, %why, "picture not written");
                }
                UNWRITTEN.fetch_sub(1, Relaxed);
            }
        })
        .map_err(|why| format!("frame pictures: {why}"))?;
    *OUT.lock().unwrap_or_else(|e| e.into_inner()) = Some(send);
    Ok(())
}

fn write(dir: &Path, picture: &Picture) -> std::io::Result<()> {
    let path: PathBuf = dir.join(format!("picture-{:06}.raw", picture.frame));
    std::fs::write(path, &picture.bytes)?;
    let mut index = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("pictures.tsv"))?;
    let Picture { frame, live, format, width, height, texel, .. } = picture;
    writeln!(index, "{frame}\t{live:x}\t{format}\t{width}\t{height}\t{texel}")
}

pub fn ask(frames: u32) -> Result<(), String> {
    if OUT.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
        return Err("pictures have no folder".into());
    }
    if frames == 0 || LEFT.load(Relaxed) != 0 {
        return Err("pictures are taken a run of frames at a time".into());
    }
    LEFT.store(frames, Relaxed);
    Ok(())
}

pub fn busy() -> bool {
    LEFT.load(Relaxed) != 0 || UNWRITTEN.load(Relaxed) != 0
}

fn live() -> u128 {
    let words = pengvin_core::cuts::live_word();
    unsafe { u128::from(words.read_volatile()) | u128::from(words.add(1).read_volatile()) << 64 }
}

#[inline]
pub(in crate::d3d12x) fn shown(ctx: &'static VkContext, planes: &[Plane<'_>], waits: Option<&[(VkSemaphore, u64)]>) {
    if LEFT.load(Relaxed) != 0 {
        take(ctx, planes, waits);
    }
}

#[cold]
fn take(ctx: &'static VkContext, planes: &[Plane<'_>], waits: Option<&[(VkSemaphore, u64)]>) {
    LEFT.fetch_sub(1, Relaxed);
    let Some((plane, waits)) = planes.first().zip(waits) else {
        tracing::error!("picture: nothing was presented");
        return;
    };
    match read(ctx, plane, waits) {
        Ok(picture) => {
            let send = OUT.lock().unwrap_or_else(|e| e.into_inner()).clone();
            UNWRITTEN.fetch_add(1, Relaxed);
            if send.is_none_or(|send| send.send(picture).is_err()) {
                UNWRITTEN.fetch_sub(1, Relaxed);
            }
        }
        Err(why) => tracing::error!(%why, "picture not read back"),
    }
}

fn read(ctx: &'static VkContext, plane: &Plane<'_>, waits: &[(VkSemaphore, u64)]) -> Result<Picture, VkError> {
    let desc = &plane.image.desc;
    let info = crate::vk::image::dxgi_format_info(desc.dxgi_format).filter(|info| info.block_dim == 1);
    let Some(info) = info.filter(|_| desc.samples == VK_SAMPLE_COUNT_1_BIT && plane.image.effective_usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT != 0) else {
        return Err(VkError::Unsupported("a presented image that cannot be read back".into()));
    };
    let bytes = desc.width as usize * desc.height as usize * info.element_bytes as usize;
    let buffer = ctx.create_buffer(
        bytes as u64,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        false,
    )?;
    if buffer.mapped.is_null() {
        return Err(VkError::Unsupported("unmapped picture readback".into()));
    }
    let region = VkBufferImageCopy2::packed(0, VkImageSubresourceLayers::single(VK_IMAGE_ASPECT_COLOR_BIT, 0, 0), [desc.width, desc.height, 1]);
    let source = plane.image.image;
    let job = ctx.send_once(ctx.graphics_queue(), waits, &[], |cmd| {
        unsafe {
            ctx.order(
                cmd,
                (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT),
                (VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT),
            );
            ctx.image_to_buffer(cmd, (source, VK_IMAGE_LAYOUT_GENERAL), buffer.buffer, &[region]);
            ctx.order(
                cmd,
                (VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT),
                (VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT),
            );
        }
        Ok(buffer)
    })?;
    let buffer = job.wait()?;
    Ok(Picture {
        frame: crate::frame::current(),
        live: live(),
        format: desc.dxgi_format,
        width: desc.width,
        height: desc.height,
        texel: info.element_bytes,
        bytes: unsafe { std::slice::from_raw_parts(buffer.mapped, bytes) }.to_vec(),
    })
}
