//! Screens (mod ABI v1.4), the GPU side: when the title stops drawing a picture a mod watches, the
//! list it was drawn in copies the regions due a read into host memory, then lays the mods'
//! paints over the picture: a plain one is copied, one that blends or has a condition goes
//! through `screen_look`. `crate::screens` keeps the watchers; the list decides when.
//!
//! A paint's pixels and a read's are kept in [`HostMemory`], which the mods write and read where
//! the card does. The first list that lays a paint copies it onto the card and lays it from there,
//! as do the lists after that copy is done ([`OnCard`]); the work `screen_look` does stays on the
//! card.
//! Every buffer goes back to a pool of its kind when the last list that uses it has run.

use std::any::Any;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::screens::{Memory, Paint, Rect, Work};

use crate::d3d12x::backend::{
    self, VK_ACCESS_2_MEMORY_READ_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
    VK_ACCESS_2_SHADER_STORAGE_READ_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    VK_ACCESS_2_TRANSFER_READ_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
    VkBuffer,
    VkBufferCopy, VkBufferImageCopy2, VkCommandBuffer, VkImage,
    VkImageSubresourceLayers, VkOffset3D,
};
use crate::d3d12x::screen_look::{self, Look};
use crate::vk::ffi::{
    VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_HOST_READ_BIT,
    VK_PIPELINE_STAGE_2_HOST_BIT,
};
use crate::vk::VkContext;
use super::buffer_pool::{Pool, Pooled, Usage};

/// The picture the title finished drawing: its image and the subresource drawn.
#[derive(Clone, Copy)]
pub(super) struct Screen {
    pub image: VkImage,
    pub mip: u32,
    pub layer: u32,
}

static HOST: Pool = Pool::new(Usage::Paint);
static CARD: Pool = Pool::new(Usage::Scratch);

/// A buffer of the host pool, its first `len` bytes the pixels.
struct HostMemory {
    buffer: Pooled,
    len: usize,
}

impl HostMemory {
    fn new(vk: &'static VkContext, len: usize, room: usize) -> Option<HostMemory> {
        let buffer = HOST.take(vk, room as u64)?;
        Some(HostMemory { buffer, len })
    }
}

impl Memory for HostMemory {
    fn bytes(&self) -> &[u8] {
        // SAFETY: mapped for at least `len` bytes while it is held; the card writes it only in a
        // list that has run before the CPU is handed it.
        unsafe { std::slice::from_raw_parts(self.buffer.mapped, self.len) }
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above, and held by one owner.
        unsafe { std::slice::from_raw_parts_mut(self.buffer.mapped, self.len) }
    }
}

/// Memory for a mod's pixels the card copies from directly, once the card is up.
pub(crate) fn memory(bytes: usize) -> Option<Box<dyn Memory>> {
    Some(Box::new(HostMemory::new(backend::initialized()?.ctx, bytes, bytes)?))
}

/// A paint's pixels and points in host memory, and a copy of them on the card, made by the first
/// list that lays the paint, which lays it from that copy. Other lists lay the paint from host
/// memory until that list has run; if it never ran, the next list to lay the paint copies it
/// again.
struct OnCard {
    host: HostMemory,
    card: Pooled,
    /// The word the copying list writes 1 into once its copy is done, 0 until then.
    done: HostMemory,
    /// True while a list that copies the paint onto the card is held.
    copying: Arc<AtomicBool>,
}

impl OnCard {
    fn done(&self) -> bool {
        // SAFETY: mapped for its 4 bytes while it is held; the card writes it only once.
        unsafe { self.done.buffer.mapped.cast::<u32>().read_volatile() == 1 }
    }

    /// Records the copy onto the card into `cmd`; `done` is filled once [`record`] has put the
    /// copies before it.
    fn copy(&self, vk: &'static VkContext, cmd: VkCommandBuffer, done: &mut Vec<VkBuffer>) -> Copying {
        // SAFETY: mapped for its 4 bytes; no list writes it, as none is copying.
        unsafe { self.done.buffer.mapped.cast::<u32>().write_volatile(0) };
        self.copying.store(true, Ordering::Release);
        let whole = VkBufferCopy {
            srcOffset: 0,
            dstOffset: 0,
            size: self.host.len as u64,
        };
        // SAFETY: both buffers hold `len` bytes and stay alive while the list holds the paint.
        unsafe {
            (vk.dev.cmd_copy_buffer)(cmd, self.host.buffer.buffer, self.card.buffer, 1, &whole)
        };
        done.push(self.done.buffer.buffer);
        Copying(Arc::clone(&self.copying))
    }
}

impl Memory for OnCard {
    fn bytes(&self) -> &[u8] {
        self.host.bytes()
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        self.host.bytes_mut()
    }
}

/// Held by the list that copies a paint onto the card, until it has run or was dropped.
struct Copying(Arc<AtomicBool>);

impl Drop for Copying {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// What a paint's memory holds while it is moved into an [`OnCard`].
struct Moving;

impl Memory for Moving {
    fn bytes(&self) -> &[u8] {
        &[]
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        &mut []
    }
}

/// The buffer `paint` is laid from in `cmd`: its copy on the card once that is done or when `cmd`
/// makes it, or else its host memory. The copy onto the card is recorded when no list is making
/// it, and the word to say it is done pushed onto `done`; [`record`] puts a barrier after the
/// copies before any paint is laid. A paint made before the card was up is in ordinary memory, and
/// moves into host memory first.
fn paint_buffer(
    vk: &'static VkContext,
    cmd: VkCommandBuffer,
    paint: &Arc<Paint>,
    done: &mut Vec<VkBuffer>,
    hold: &mut impl FnMut(Box<dyn Send>),
) -> Option<VkBuffer> {
    let mut memory = paint.memory();
    if let Some(on_card) = (&**memory as &dyn Any).downcast_ref::<OnCard>() {
        if on_card.done() {
            return Some(on_card.card.buffer);
        }
        if on_card.copying.load(Ordering::Acquire) {
            return Some(on_card.host.buffer.buffer);
        }
        hold(Box::new(on_card.copy(vk, cmd, done)));
        hold(Box::new(Arc::clone(paint)));
        return Some(on_card.card.buffer);
    }
    let host = if (&**memory as &dyn Any).is::<HostMemory>() {
        let moving: Box<dyn Memory> = Box::new(Moving);
        let moved = std::mem::replace(&mut *memory, moving) as Box<dyn Any>;
        *moved.downcast::<HostMemory>().ok()?
    } else {
        let len = memory.bytes().len();
        let mut host = HostMemory::new(vk, len, len)?;
        host.bytes_mut().copy_from_slice(memory.bytes());
        host
    };
    let len = host.len as u64;
    let card = CARD.take(vk, len);
    let word = HostMemory::new(vk, 4, 4);
    let (Some(card), Some(word)) = (card, word) else {
        // No room on the card now: laid from host memory, and tried again next time.
        let buffer = host.buffer.buffer;
        *memory = Box::new(host);
        return Some(buffer);
    };
    let on_card = OnCard {
        host,
        card,
        done: word,
        copying: Arc::new(AtomicBool::new(false)),
    };
    hold(Box::new(on_card.copy(vk, cmd, done)));
    hold(Box::new(Arc::clone(paint)));
    let buffer = on_card.card.buffer;
    *memory = Box::new(on_card);
    Some(buffer)
}

/// A read in flight. The list writes 1 after the pixels once it has copied them; a list that never
/// ran leaves 0 there, and that read is dropped.
struct ReadBack {
    watcher: u64,
    screen: u64,
    memory: Option<HostMemory>,
}

impl Drop for ReadBack {
    fn drop(&mut self) {
        let Some(memory) = self.memory.take() else {
            return;
        };
        // SAFETY: held until the list that copies into it has run or was dropped; mapped with room
        // for the pixels and the word after them.
        let done = unsafe {
            memory
                .buffer
                .mapped
                .add(memory.len)
                .cast::<u32>()
                .read_unaligned()
        };
        if done == 1 {
            crate::screens::deliver(self.watcher, self.screen, Box::new(memory));
        } else {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::info!("screens: a read was dropped: its list never ran"));
        }
    }
}

const COPY_READ: (u64, u64) = (VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
const COPY_WRITE: (u64, u64) = (VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
/// Fills of the words that say a copy is done, after the copies: `vkCmdFillBuffer` runs in the
/// clear stage.
const FILL: (u64, u64) = (
    VK_PIPELINE_STAGE_2_CLEAR_BIT,
    VK_ACCESS_2_TRANSFER_WRITE_BIT,
);
/// Copies that read or write after earlier ones.
const COPY_ANY: (u64, u64) = (
    VK_PIPELINE_STAGE_2_COPY_BIT,
    VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
);

fn region(screen: Screen, rect: Rect, buffer_offset: u64) -> VkBufferImageCopy2 {
    let layers = VkImageSubresourceLayers::single(VK_IMAGE_ASPECT_COLOR_BIT, screen.mip, screen.layer);
    VkBufferImageCopy2 {
        imageOffset: VkOffset3D { x: rect.x as i32, y: rect.y as i32, z: 0 },
        ..VkBufferImageCopy2::packed(buffer_offset, layers, [rect.width, rect.height, 1])
    }
}

fn copy_out(
    vk: &'static VkContext,
    cmd: VkCommandBuffer,
    screen: Screen,
    to: VkBuffer,
    regions: &[VkBufferImageCopy2],
) {
    if regions.is_empty() {
        return;
    }
    // SAFETY: the image is alive in GENERAL with `TRANSFER_SRC`; `to` holds every region.
    unsafe { vk.image_to_buffer(cmd, (screen.image, VK_IMAGE_LAYOUT_GENERAL), to, regions) };
}

/// Card memory for `paint`'s pass, holding the screen's pixel at each of its points as the title
/// drew them, before any paint: the region under the paint goes before them once it is laid.
fn look_at_points(
    vk: &'static VkContext,
    cmd: VkCommandBuffer,
    screen: Screen,
    paint: &Paint,
) -> Option<Pooled> {
    let bytes = paint.rect.bytes();
    let work = CARD.take(vk, Paint::bytes(paint.rect, paint.style.when.len()) as u64)?;
    let at = |x, y| Rect {
        x,
        y,
        width: 1,
        height: 1,
    };
    let copies: Vec<_> = paint
        .style
        .when
        .iter()
        .enumerate()
        .map(|(k, point)| region(screen, at(point.x, point.y), (bytes + k * 4) as u64))
        .collect();
    copy_out(vk, cmd, screen, work.buffer, &copies);
    Some(work)
}

/// Copies the region under `paint` into `work`, which holds its points already, and lays the
/// paint there on the card; the caller copies the region back to the screen. False if the pass
/// could not be made, and the paint is skipped this time.
fn look(
    vk: &'static VkContext,
    cmd: VkCommandBuffer,
    screen: Screen,
    paint: &Paint,
    pixels: VkBuffer,
    work: VkBuffer,
) -> bool {
    copy_out(vk, cmd, screen, work, &[region(screen, paint.rect, 0)]);
    let shader = (
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    );
    unsafe { vk.order(cmd, COPY_WRITE, shader) }
    let pass = Look {
        pixels: (paint.rect.bytes() / 4) as u32,
        points: paint.style.when.len() as u32,
        needed: paint.style.needed,
        blend: u32::from(paint.style.blend),
    };
    if let Err(e) = screen_look::record(cmd, pixels, work, &pass) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!("screens: a paint that blends or waits cannot be laid: {e}")
        });
        return false;
    }
    let written = (
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    );
    unsafe { vk.order(cmd, written, COPY_READ) }
    true
}

/// Logs, once, how often a screen was finished more than once in a frame over its first
/// `SPAN` frames: its paints are laid each time, so one that blends lies over itself where the
/// title did not draw again in between.
fn note_finish(screen_id: u64) {
    const SPAN: u32 = 1800;
    struct Seen {
        screen: u64,
        frame: u64,
        times: u32,
        frames: u32,
        repeated: u32,
        most: u32,
    }
    static SEEN: Mutex<Seen> = Mutex::new(Seen {
        screen: 0,
        frame: 0,
        times: 0,
        frames: 0,
        repeated: 0,
        most: 0,
    });
    let frame = crate::frame::current();
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if (seen.screen, seen.frame) == (screen_id, frame) {
        seen.times += 1;
        return;
    }
    if seen.times > 0 && seen.frames < SPAN {
        seen.frames += 1;
        seen.repeated += u32::from(seen.times > 1);
        seen.most = seen.most.max(seen.times);
        if seen.frames == SPAN {
            tracing::info!(
                frames = SPAN,
                repeated = seen.repeated,
                most = seen.most,
                "screens: frames that finished a screen more than once"
            );
        }
    }
    (seen.screen, seen.frame, seen.times) = (screen_id, frame, 1);
}

/// Records `work` on `screen` into `cmd`, which is recording outside a render pass, with the image
/// in `VK_IMAGE_LAYOUT_GENERAL`. `hold` keeps a thing until the list has run. Whether it bound a
/// compute pipeline, which the list must then bind again for the title's own work.
pub(super) fn record(
    vk: &'static VkContext,
    cmd: VkCommandBuffer,
    screen: Screen,
    screen_id: u64,
    work: &Work,
    mut hold: impl FnMut(Box<dyn Send>),
) -> bool {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        let (reads, paints) = (work.reads.len(), work.paints.len());
        tracing::info!(
            screen_id,
            reads,
            paints,
            "screens: the first watched screen is finished"
        );
    });
    note_finish(screen_id);
    let all_writes = (
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        VK_ACCESS_2_MEMORY_WRITE_BIT,
    );
    unsafe { vk.order(cmd, all_writes, COPY_ANY) }

    // Reads: every region is copied, then the word after each says it was.
    let reads: Vec<ReadBack> = work
        .reads
        .iter()
        .filter_map(|read| {
            let bytes = read.rect.bytes();
            let memory = HostMemory::new(vk, bytes, bytes + 4)?;
            // SAFETY: mapped for `bytes + 4`; the card has not touched it yet.
            unsafe {
                memory
                    .buffer
                    .mapped
                    .add(bytes)
                    .cast::<u32>()
                    .write_unaligned(0)
            };
            copy_out(
                vk,
                cmd,
                screen,
                memory.buffer.buffer,
                &[region(screen, read.rect, 0)],
            );
            Some(ReadBack {
                watcher: read.watcher,
                screen: screen_id,
                memory: Some(memory),
            })
        })
        .collect();
    if !reads.is_empty() {
        unsafe { vk.order(cmd, COPY_WRITE, FILL) }
        for read in reads {
            if let Some(memory) = &read.memory {
                // SAFETY: the word after the pixels is in the buffer and 4-byte aligned.
                unsafe {
                    (vk.dev.cmd_fill_buffer)(cmd, memory.buffer.buffer, memory.len as u64, 4, 1)
                };
            }
            hold(Box::new(read));
        }
        let host_read = (VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
        unsafe {
            vk.order(
                cmd,
                (COPY_WRITE.0 | FILL.0, COPY_WRITE.1),
                (host_read.0 | COPY_ANY.0, host_read.1 | COPY_ANY.1),
            )
        }
    }

    // Every paint's points are looked at in the title's picture before any paint covers them.
    let mut points: Vec<Option<Pooled>> = work
        .paints
        .iter()
        .map(|paint| {
            paint
                .style
                .looks()
                .then(|| look_at_points(vk, cmd, screen, paint))
                .flatten()
        })
        .collect();
    if points.iter().any(Option::is_some) {
        unsafe { vk.order(cmd, COPY_WRITE, COPY_ANY) }
    }
    // Every paint's buffer, and the copies onto the card of those laid for the first time: each
    // says it is done once its copy is.
    let mut done = Vec::new();
    let buffers: Vec<Option<VkBuffer>> = work
        .paints
        .iter()
        .map(|paint| paint_buffer(vk, cmd, paint, &mut done, &mut hold))
        .collect();
    if !done.is_empty() {
        // The paints copied onto the card are laid from there below, by a copy or `screen_look`.
        let laid = (
            FILL.0 | COPY_READ.0 | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            FILL.1 | COPY_READ.1 | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
        );
        unsafe { vk.order(cmd, COPY_WRITE, laid) }
        for word in done {
            // SAFETY: a 4-byte buffer the list holds.
            unsafe { (vk.dev.cmd_fill_buffer)(cmd, word, 0, 4, 1) };
        }
        let host_read = (VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
        unsafe { vk.order(cmd, FILL, host_read) }
    }
    let mut computed = false;
    let last = work.paints.len().saturating_sub(1);
    for (i, ((paint, points), pixels)) in work
        .paints
        .iter()
        .zip(points.iter_mut())
        .zip(buffers)
        .enumerate()
    {
        let points = points.take();
        let Some(pixels) = pixels else {
            if let Some(points) = points {
                hold(Box::new(points));
            }
            continue;
        };
        let source = if paint.style.looks() {
            // The list copies into the points' memory whether or not the paint is laid.
            let Some(points) = points else {
                continue;
            };
            let work = points.buffer;
            hold(Box::new(points));
            computed = true;
            if !look(vk, cmd, screen, paint, pixels, work) {
                continue;
            }
            work
        } else {
            pixels
        };
        let copy = region(screen, paint.rect, 0);
        // SAFETY: the image is alive in GENERAL with `TRANSFER_DST`; `source` holds the region.
        unsafe { vk.buffer_to_image(cmd, source, (screen.image, VK_IMAGE_LAYOUT_GENERAL), &[copy]) };
        hold(Box::new(Arc::clone(paint)));
        // Paints overlap in their order, and the next may read what this one wrote.
        if i < last {
            unsafe { vk.order(cmd, COPY_WRITE, COPY_ANY) }
        }
    }
    let everything = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    unsafe {
        vk.order(
            cmd,
            COPY_WRITE,
            (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, everything),
        )
    }
    computed
}
