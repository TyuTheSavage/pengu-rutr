use crate::vk::compose::{Grid, Space};
use crate::vk::ffi::*;
use crate::vk::{Composer, NativeImage, NativeImageDesc, Plane, VkContext, VkError};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

const MAGIC: &[u8; 8] = b"PVPLAN01";
const LIMIT: usize = 256 << 20;

#[derive(Serialize, Deserialize)]
struct Layer {
    dxgi: u32,
    width: u32,
    height: u32,
    pq: bool,
    source: Option<[i32; 4]>,
    placement: Option<[f32; 4]>,
    key: Option<[f32; 4]>,
}

#[derive(Serialize, Deserialize)]
struct Header {
    frame: String,
    digest: [u8; 32],
    #[serde(default)]
    grade: Option<[u32; 7]>,
    layers: Vec<Layer>,
}

struct Layout {
    extent: VkExtent2D,
    regions: Vec<VkBufferImageCopy2>,
    reference: usize,
    bytes: usize,
}

impl Layout {
    fn new(layers: &[Layer]) -> Result<Self, VkError> {
        let invalid = || VkError::InvalidArgument("invalid or unsupported presentation planes".into());
        if !(1..=8).contains(&layers.len()) {
            return Err(invalid());
        }
        let extent = VkExtent2D {
            width: layers[0].width,
            height: layers[0].height,
        };
        let mut regions = Vec::new();
        let mut bytes = 0;
        for l in layers {
            let info = crate::vk::image::dxgi_format_info(l.dxgi).ok_or_else(invalid)?;
            if info.block_dim != 1
                || info.is_depth_stencil()
                || !matches!(info.element_bytes, 4 | 8)
                || !(1..=16384).contains(&l.width)
                || !(1..=16384).contains(&l.height)
            {
                return Err(invalid());
            }
            bytes = (bytes + 7usize) & !7;
            regions.push(region(bytes, l.width, l.height));
            bytes += l.width as usize * l.height as usize * info.element_bytes as usize;
        }
        let reference = bytes;
        bytes += extent.width as usize * extent.height as usize * 4;
        if bytes > LIMIT {
            return Err(invalid());
        }
        Ok(Self {
            extent,
            regions,
            reference,
            bytes,
        })
    }
}

fn region(offset: usize, width: u32, height: u32) -> VkBufferImageCopy2 {
    VkBufferImageCopy2::packed(
        offset as u64,
        VkImageSubresourceLayers::single(VK_IMAGE_ASPECT_COLOR_BIT, 0, 0),
        [width, height, 1],
    )
}

fn composer(ctx: &'static VkContext, grade: Option<[u32; 7]>) -> Result<Arc<Composer>, VkError> {
    static CURRENT: Mutex<Option<(Option<[u32; 7]>, Arc<Composer>)>> = Mutex::new(None);
    let mut current = CURRENT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((saved, composer)) = current.as_ref() && *saved == grade {
        return Ok(Arc::clone(composer));
    }
    let composer = Arc::new(Composer::for_layers(ctx, grade)?);
    *current = Some((grade, Arc::clone(&composer)));
    Ok(composer)
}

fn compose(
    ctx: &'static VkContext,
    planes: &[Plane<'_>],
    layout: &Layout,
    waits: &[(VkSemaphore, u64)],
    originals: bool,
    grade: Option<[u32; 7]>,
) -> Result<Vec<u8>, VkError> {
    let composer = composer(ctx, grade)?;
    let canvas = Grid::capture(ctx, layout.extent)?;
    let len = if originals {
        layout.bytes
    } else {
        layout.bytes - layout.reference
    };
    let buffer = ctx.create_buffer(
        len as u64,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        false,
    )?;
    if buffer.mapped.is_null() {
        return Err(VkError::Unsupported("unmapped presentation readback".into()));
    }
    unsafe { std::ptr::write_bytes(buffer.mapped, 0, len) };
    let job = ctx.send_once(ctx.graphics_queue(), waits, &[], |cmd| {
        if originals {
            unsafe {
                ctx.order(
                    cmd,
                    (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT),
                    (VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT),
                );
                for (plane, region) in planes.iter().zip(&layout.regions) {
                    ctx.image_to_buffer(
                        cmd,
                        (plane.image.image, VK_IMAGE_LAYOUT_GENERAL),
                        buffer.buffer,
                        std::slice::from_ref(region),
                    );
                }
            }
        }
        let target = canvas.target();
        composer.record_alone(cmd, planes, target, layout.extent, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        let offset = if originals { layout.reference } else { 0 };
        unsafe {
            ctx.image_to_buffer(
                cmd,
                (target.0, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                buffer.buffer,
                &[region(offset, layout.extent.width, layout.extent.height)],
            );
            ctx.order(
                cmd,
                (VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT),
                (VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT),
            );
        }
        Ok((canvas, buffer))
    })?;
    let (_, buffer) = job.wait()?;
    Ok(unsafe { std::slice::from_raw_parts(buffer.mapped, len).to_vec() })
}

pub(super) struct Snapshot {
    grade: Option<[u32; 7]>,
    layers: Vec<Layer>,
    bytes: Vec<u8>,
}

pub(super) fn capture(
    ctx: &'static VkContext,
    planes: &[Plane<'_>],
    waits: &[(VkSemaphore, u64)],
) -> Result<Snapshot, Box<dyn std::error::Error>> {
    let mut layers = Vec::new();
    for p in planes {
        let d = &p.image.desc;
        if d.samples != VK_SAMPLE_COUNT_1_BIT || p.image.effective_usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT == 0 {
            return Err("presented image cannot be read back".into());
        }
        layers.push(Layer {
            width: d.width,
            height: d.height,
            dxgi: d.dxgi_format,
            pq: p.space == Space::Pq,
            source: p.source,
            placement: p.placement,
            key: p.key,
        });
    }
    let layout = Layout::new(&layers)?;
    let grade = Composer::capture_grade();
    let bytes = compose(ctx, planes, &layout, waits, true, grade)?;
    Ok(Snapshot { grade, layers, bytes })
}

pub(super) fn save(path: &Path, frame: String, snapshot: Snapshot) -> std::io::Result<()> {
    let Snapshot { grade, layers, bytes } = snapshot;
    let header = Header {
        frame,
        grade,
        layers,
        digest: *blake3::hash(&bytes).as_bytes(),
    };
    let meta = serde_json::to_vec(&header)?;
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    tmp.write_all(MAGIC)?;
    tmp.write_all(&(meta.len() as u32).to_le_bytes())?;
    tmp.write_all(&meta)?;
    let mut z = zstd::stream::write::Encoder::new(&mut tmp, -2)?;
    z.write_all(&bytes)?;
    z.finish()?;
    tmp.persist_noclobber(path)?;
    Ok(())
}

pub fn recompose(capture: &Path, output: Option<&Path>) -> Result<usize, Box<dyn std::error::Error>> {
    let (_, frame) = super::Frame::read(capture)?;
    let mut file = std::fs::File::open(capture.with_extension("pvplanes"))?;
    let mut start = [0; 12];
    file.read_exact(&mut start)?;
    let len = u32::from_le_bytes(start[8..].try_into().unwrap()) as usize;
    if &start[..8] != MAGIC || len > 8192 {
        return Err("invalid plane header".into());
    }
    let mut meta = vec![0; len];
    file.read_exact(&mut meta)?;
    let header: Header = serde_json::from_slice(&meta)?;
    if header.frame != frame {
        return Err("planes belong to a different recording".into());
    }
    let layout = Layout::new(&header.layers)?;
    let mut bytes = Vec::new();
    let mut reader = zstd::stream::read::Decoder::new(file)?;
    reader.window_log_max(28)?;
    reader.take(layout.bytes as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() != layout.bytes || blake3::hash(&bytes).as_bytes() != &header.digest {
        return Err("damaged presentation recording".into());
    }
    let ctx = VkContext::global()?;
    let staging = ctx.create_buffer(
        layout.reference as u64,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        false,
    )?;
    if staging.mapped.is_null() {
        return Err("unmapped upload buffer".into());
    }
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), staging.mapped, layout.reference) };
    let images = header
        .layers
        .iter()
        .map(|l| NativeImage::create(ctx, NativeImageDesc::tex2d(l.dxgi, l.width, l.height, 1)))
        .collect::<Result<Vec<_>, _>>()?;
    let (images, _) = ctx
        .send_once(ctx.graphics_queue(), &[], &[], |cmd| {
            for (image, region) in images.iter().zip(&layout.regions) {
                let range = VkImageSubresourceRange::whole(VK_IMAGE_ASPECT_COLOR_BIT, 1, 1);
                let copy = (
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COPY_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT,
                );
                let before = VkImageMemoryBarrier2::transition(
                    image.image,
                    range,
                    (VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0),
                    copy,
                );
                let after = VkImageMemoryBarrier2::transition(
                    image.image,
                    range,
                    copy,
                    (
                        VK_IMAGE_LAYOUT_GENERAL,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                        VK_ACCESS_2_SHADER_READ_BIT,
                    ),
                );
                unsafe {
                    ctx.barriers(cmd, &[], &[], &[before]);
                    ctx.buffer_to_image(cmd, staging.buffer, (image.image, copy.0), std::slice::from_ref(region));
                    ctx.barriers(cmd, &[], &[], &[after]);
                }
            }
            Ok((images, staging))
        })?
        .wait()?;
    let planes = images
        .iter()
        .zip(&header.layers)
        .map(|(image, l)| Plane {
            source: l.source,
            placement: l.placement,
            key: l.key,
            ..Plane::new(image, if l.pq { Space::Pq } else { Space::Srgb })
        })
        .collect::<Vec<_>>();
    let actual = compose(ctx, &planes, &layout, &[], false, header.grade)?;
    if let Some(path) = output {
        let mut f = std::fs::File::create_new(path)?;
        f.write_all(&crate::shot::png(layout.extent.width, layout.extent.height, &actual))?;
    }
    let reference = &bytes[layout.reference..];
    if let Some(pixel) = actual
        .as_chunks::<4>()
        .0
        .iter()
        .zip(reference.as_chunks::<4>().0)
        .position(|(a, b)| a != b)
    {
        let width = layout.extent.width as usize;
        return Err(format!("first different pixel: ({}, {})", pixel % width, pixel / width).into());
    }
    Ok(actual.len() / 4)
}
