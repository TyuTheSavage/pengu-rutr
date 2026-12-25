//! The mods' overlay painted on the card (`mod_layer.comp`), into an image the composer samples like any other
//! plane. The CPU only collects what the mods draw and encodes it (`pengvin_canvas::gpu`); the pixels are the ones
//! `DrawList::rasterize` would paint, bit for bit.
//!
//! What items read (decoded images, canvases, the glyph atlases, scaled glyphs) stays on the card between frames in
//! one buffer, uploaded when first drawn and again only where it changed: a canvas sends the regions written since
//! the copy the card holds (`DrawList::canvas_changes`). Entries no frame drew for a while give their room back.
//!
//! Every command is on the graphics queue, in order: the next present's commands wait for this one's with
//! barriers, and whatever a present's commands read is kept until that present's slot comes round again, when its
//! fence (which covers every earlier submission) has been waited for.
use std::collections::HashMap;
use std::sync::{Arc, Weak};

use pengvin_canvas::gpu::{Encoded, GlyphKey, TILE, Texels};
use pengvin_canvas::{DrawList, ModCanvas, ModFrame, Remembered, Texture, font};

use super::overlay::placement;
use super::overlay_worker::Queue;
use super::{BenchmarkLayer, FrameInput, Picture, SampledPanel};
use crate::layers::{Layer, Pass};
use crate::vk::compose::Plane;
use crate::vk::compute::Storage;
use crate::vk::context::{VkBufferAlloc, VkContext};
use crate::vk::ffi::*;
use crate::vk::image::{NativeImage, NativeImageDesc};
use crate::vk::VkError;

/// An entry no frame drew for this many presents is dropped when its room is wanted.
const IDLE_PRESENTS: u64 = 120;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Key {
    Atlas(usize),
    Glyph(GlyphKey),
    /// A decoded image, by its address; `Entry::image` tells a new image at a freed address apart.
    Image(usize),
    /// A canvas's latest copy on the card.
    Canvas(u32),
    /// An older state of a canvas drawn in the same frame as a newer one.
    Snapshot(u32, u64),
}

struct Entry {
    /// In words.
    offset: u32,
    words: u32,
    /// The present that last drew it.
    used: u64,
    /// A canvas's version the copy holds.
    version: u64,
    image: Weak<Texture>,
}

/// One copy from the staging buffer into the texels, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Upload {
    from: u64,
    to: u64,
    size: u64,
}

/// The texels' room, in words: what is taken and what is free.
#[derive(Default)]
struct Arena {
    capacity: u32,
    /// `(offset, words)`, by offset, never touching.
    free: Vec<(u32, u32)>,
    entries: HashMap<Key, Entry>,
}

impl Arena {
    fn take(&mut self, words: u32) -> Option<u32> {
        let at = self.free.iter().position(|&(_, len)| len >= words)?;
        let (offset, len) = self.free[at];
        if len == words {
            self.free.remove(at);
        } else {
            self.free[at] = (offset + words, len - words);
        }
        Some(offset)
    }

    fn give_back(&mut self, offset: u32, words: u32) {
        let at = self.free.partition_point(|&(o, _)| o < offset);
        self.free.insert(at, (offset, words));
        if at + 1 < self.free.len() && self.free[at].0 + self.free[at].1 == self.free[at + 1].0 {
            self.free[at].1 += self.free[at + 1].1;
            self.free.remove(at + 1);
        }
        if at > 0 && self.free[at - 1].0 + self.free[at - 1].1 == self.free[at].0 {
            self.free[at - 1].1 += self.free[at].1;
            self.free.remove(at);
        }
    }

    /// Room for `words`: free room, else room of entries not drawn this present (the longest idle first), else
    /// more room (the caller grows the buffer to `capacity`).
    fn allocate(&mut self, words: u32, present: u64) -> u32 {
        let words = words.max(1);
        loop {
            if let Some(offset) = self.take(words) {
                return offset;
            }
            let idle = self
                .entries
                .iter()
                .filter(|(_, e)| e.used < present)
                .min_by_key(|(_, e)| e.used)
                .map(|(&key, _)| key);
            let Some(key) = idle else { break };
            let entry = self.entries.remove(&key).expect("listed");
            self.give_back(entry.offset, entry.words);
        }
        let grown = self.capacity.saturating_mul(2).max(self.capacity.saturating_add(words)).max(1 << 16);
        let tail = self.capacity;
        self.capacity = grown;
        self.give_back(tail, grown - tail);
        self.take(words).expect("room just made")
    }

    /// Forgets every entry, keeping the room: each is placed and uploaded anew when next drawn.
    fn forget(&mut self) {
        self.entries.clear();
        self.free.clear();
        if self.capacity > 0 {
            self.free.push((0, self.capacity));
        }
    }

    fn drop_idle(&mut self, present: u64) {
        let idle: Vec<Key> = self
            .entries
            .iter()
            .filter(|(_, e)| present.saturating_sub(e.used) > IDLE_PRESENTS)
            .map(|(&key, _)| key)
            .collect();
        for key in idle {
            let entry = self.entries.remove(&key).expect("listed");
            self.give_back(entry.offset, entry.words);
        }
    }
}

/// [`Texels`] for one frame's encoding: places entries and lists what must be uploaded.
struct Placing<'a> {
    arena: &'a mut Arena,
    /// The list being encoded, for the changes its canvases listed.
    list: &'a DrawList,
    present: u64,
    /// Bytes to upload, in the order `uploads` lists them.
    bytes: Vec<u8>,
    uploads: Vec<Upload>,
}

fn words_for(bytes: usize) -> u32 {
    u32::try_from(bytes.div_ceil(4)).expect("texels within 16 GiB")
}

impl Placing<'_> {
    /// Uploads `data` whole at word `offset`.
    fn send(&mut self, offset: u32, data: &[u8]) {
        self.send_at(u64::from(offset) * 4, data);
    }

    fn send_at(&mut self, to: u64, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let from = self.bytes.len() as u64;
        self.bytes.extend_from_slice(data);
        // Each upload starts on a word, as `vkCmdCopyBuffer` likes best.
        self.bytes.resize(self.bytes.len().next_multiple_of(4), 0);
        self.uploads.push(Upload { from, to, size: data.len() as u64 });
    }

    /// The entry under `key` holding `words`, placed anew (and to be filled whole) when it is missing or of
    /// another size; `true` when it was placed anew.
    fn entry(&mut self, key: Key, words: u32) -> (u32, bool) {
        if let Some(entry) = self.arena.entries.get_mut(&key) {
            entry.used = self.present;
            if entry.words == words {
                return (entry.offset, false);
            }
            let entry = self.arena.entries.remove(&key).expect("present");
            self.arena.give_back(entry.offset, entry.words);
        }
        let offset = self.arena.allocate(words, self.present);
        self.arena.entries.insert(
            key,
            Entry {
                offset,
                words,
                used: self.present,
                version: 0,
                image: Weak::new(),
            },
        );
        (offset, true)
    }

    fn canvas(&mut self, texture: &Arc<Texture>, id: u32) -> u32 {
        let words = words_for(texture.as_raw().len());
        let version = texture.version;
        let latest = self.arena.entries.get(&Key::Canvas(id));
        if let Some(entry) = latest
            && entry.version == version
            && entry.words == words
        {
            let offset = entry.offset;
            self.arena.entries.get_mut(&Key::Canvas(id)).expect("present").used = self.present;
            return offset;
        }
        // Drawn already this present at another version: this item reads its own snapshot.
        let key = if latest.is_some_and(|e| e.used == self.present) {
            Key::Snapshot(id, version)
        } else {
            Key::Canvas(id)
        };
        let since = self.arena.entries.get(&key).map(|e| (e.version, e.words == words));
        let (offset, placed) = self.entry(key, words);
        let changes = match since {
            Some((from, true)) if !placed => self.list.canvas_changes(id, from, version),
            _ => None,
        };
        let pixels = texture.as_raw();
        match changes {
            Some(rects) => {
                let row_bytes = texture.width() as usize * 4;
                for [x, y, w, h] in rects {
                    for row in y..y + h {
                        let start = row as usize * row_bytes + x as usize * 4;
                        let to = u64::from(offset) * 4 + start as u64;
                        self.send_at(to, &pixels[start..start + w as usize * 4]);
                    }
                }
            }
            None => self.send(offset, pixels),
        }
        self.arena.entries.get_mut(&key).expect("placed").version = version;
        offset
    }
}

impl Texels for Placing<'_> {
    fn image(&mut self, texture: &Arc<Texture>) -> u32 {
        if let Some(id) = texture.canvas {
            return self.canvas(texture, id);
        }
        let key = Key::Image(Arc::as_ptr(texture) as usize);
        let same = self
            .arena
            .entries
            .get(&key)
            .is_some_and(|e| e.image.upgrade().is_some_and(|held| Arc::ptr_eq(&held, texture)));
        let words = words_for(texture.as_raw().len());
        let (offset, placed) = self.entry(key, words);
        if placed || !same {
            self.send(offset, texture.as_raw());
            self.arena.entries.get_mut(&key).expect("placed").image = Arc::downgrade(texture);
        }
        offset
    }

    fn atlas(&mut self, atlas: usize) -> u32 {
        let coverage = font::atlases()[atlas].coverage;
        let (offset, placed) = self.entry(Key::Atlas(atlas), words_for(coverage.len()));
        if placed {
            self.send(offset, coverage);
        }
        offset * 4
    }

    fn glyph(&mut self, key: GlyphKey, draw: &mut dyn FnMut() -> Vec<u8>) -> u32 {
        if let Some(entry) = self.arena.entries.get_mut(&Key::Glyph(key)) {
            entry.used = self.present;
            return entry.offset * 4;
        }
        let coverage = draw();
        let (offset, _) = self.entry(Key::Glyph(key), words_for(coverage.len()));
        self.send(offset, &coverage);
        offset * 4
    }
}

/// A device-local buffer that only grows, by being made again.
#[derive(Default)]
struct Grown {
    buffer: Option<VkBufferAlloc>,
}

impl Grown {
    /// The buffer, holding at least `bytes`; one it replaces goes to `retired`.
    fn ensure(&mut self, ctx: &'static VkContext, bytes: u64, usage: VkFlags, retired: &mut Vec<VkBufferAlloc>) -> Option<VkBuffer> {
        if self.buffer.as_ref().is_none_or(|b| b.size < bytes) {
            let made = ctx
                .create_buffer(bytes.next_power_of_two().max(1 << 16), usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false)
                .inspect_err(|e| tracing::warn!("mod overlay: no buffer on the card: {e}"))
                .ok()?;
            retired.extend(self.buffer.replace(made));
        }
        self.buffer.as_ref().map(|b| b.buffer)
    }
}

pub(crate) struct ModLayer {
    pass: Option<Storage<1, 3, 3>>,
    /// The card can't run `mod_layer.comp` (no exact float controls, or the pipeline failed): the CPU paints.
    refused: bool,
    arena: Arena,
    texels: Grown,
    scene: Grown,
    tiles: Grown,
    staging: Vec<Option<VkBufferAlloc>>,
    retired: Vec<Vec<VkBufferAlloc>>,
    present: u64,
}

/// What `ModLayer::paint` recorded.
pub(crate) struct Painted {
    pub image: Arc<NativeImage>,
    pub origin: (u32, u32),
    pub size: (u32, u32),
}

impl ModLayer {
    pub(crate) fn new(slots: usize) -> Self {
        Self {
            pass: None,
            refused: false,
            arena: Arena::default(),
            texels: Grown::default(),
            scene: Grown::default(),
            tiles: Grown::default(),
            staging: (0..slots).map(|_| None).collect(),
            retired: (0..slots).map(|_| Vec::new()).collect(),
            present: 0,
        }
    }

    /// Whether the card paints; else the caller paints on the CPU (`DrawList::rasterize`).
    pub(crate) fn available(&mut self, ctx: &'static VkContext) -> bool {
        if self.pass.is_none() && !self.refused {
            if !ctx.exact_floats {
                tracing::info!("mod overlay: the card can't promise exact float rounding; the CPU paints it");
                self.refused = true;
                return false;
            }
            let shader = include_bytes!(concat!(env!("OUT_DIR"), "/mod_layer.raw.spv"));
            match Storage::new(ctx, shader, "mod overlay") {
                Ok(pass) => self.pass = Some(pass),
                Err(e) => {
                    tracing::warn!("mod overlay: no pipeline, the CPU paints it: {e}");
                    self.refused = true;
                }
            }
        }
        self.pass.is_some()
    }

    /// Records the painting of `list` into `current` when it has the panel's size, else into a new image. The slot's
    /// fence has been waited for. `None` when nothing is drawn or the card has no room.
    pub(crate) fn paint(
        &mut self,
        pass: Pass,
        list: &DrawList,
        current: Option<&Arc<NativeImage>>,
    ) -> Option<Painted> {
        self.present += 1;
        self.retired[pass.slot].clear();
        self.arena.drop_idle(self.present);
        let capacity = self.arena.capacity;
        let mut placing = Placing {
            arena: &mut self.arena,
            list,
            present: self.present,
            bytes: Vec::new(),
            uploads: Vec::new(),
        };
        let encoded = {
            let _encoding = pengvin_probe::span!("mod overlay: encode for the card");
            list.encode(&mut placing)?
        };
        let Placing { bytes, uploads, .. } = placing;
        pengvin_probe::count!("mod overlay: bytes uploaded to the texels", bytes.len());
        let painted = self.record(pass, encoded, &bytes, &uploads, capacity, current);
        if painted.is_none() {
            // The entries this present placed were never uploaded: place everything again next time.
            self.arena.forget();
        }
        painted
    }

    /// Records the uploads and the painting `paint` encoded. `None` when the card has no room; nothing is
    /// recorded then.
    fn record(
        &mut self,
        pass: Pass,
        encoded: Encoded,
        bytes: &[u8],
        uploads: &[Upload],
        capacity: u32,
        current: Option<&Arc<NativeImage>>,
    ) -> Option<Painted> {
        let ctx = pass.ctx;
        let pipeline = self.pass.as_ref()?;
        let Encoded { origin, size, tiles_x, scene, tiles } = encoded;
        let scene_bytes = scene.len() as u64 * 4;
        let tiles_bytes = tiles.len() as u64 * 4;
        let staging_bytes = scene_bytes + tiles_bytes + bytes.len() as u64;

        let retired = &mut self.retired[pass.slot];
        let storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        let old_texels = self.texels.buffer.as_ref().map(|b| (b.buffer, b.size));
        let texels = self.texels.ensure(ctx, u64::from(self.arena.capacity) * 4, storage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, retired)?;
        let scene_buffer = self.scene.ensure(ctx, scene_bytes, storage, retired)?;
        let tiles_buffer = self.tiles.ensure(ctx, tiles_bytes, storage, retired)?;
        let staging = super::Hud::buffer(ctx, &mut self.staging[pass.slot], staging_bytes.next_power_of_two(), "mod overlay")?;
        // SAFETY: a mapped buffer of at least `staging_bytes` that nothing reads: its slot's fence has completed.
        let mapped = unsafe { std::slice::from_raw_parts_mut(staging.mapped, staging_bytes as usize) };
        let (scene_part, rest) = mapped.split_at_mut(scene_bytes as usize);
        let (tiles_part, texel_part) = rest.split_at_mut(tiles_bytes as usize);
        scene_part.copy_from_slice(words_as_bytes(&scene));
        tiles_part.copy_from_slice(words_as_bytes(&tiles));
        texel_part.copy_from_slice(bytes);
        let staging = staging.buffer;

        let image = match current {
            Some(image) if (image.desc.width, image.desc.height) == size => (Arc::clone(image), VK_IMAGE_LAYOUT_GENERAL),
            _ => {
                let made = NativeImage::create(ctx, NativeImageDesc::tex2d(28, size.0, size.1, 1))
                    .inspect_err(|error| tracing::warn!(%error, "mod overlay: image unavailable"))
                    .ok()?;
                (Arc::new(made), VK_IMAGE_LAYOUT_UNDEFINED)
            }
        };
        let view = image
            .0
            .storage_view(0, 0)
            .inspect_err(|error| tracing::warn!(%error, "mod overlay: no storage view"))
            .ok()?;

        let cmd = pass.cmd;
        let memory = |src: (VkFlags64, VkFlags64), dst: (VkFlags64, VkFlags64)| {
            // SAFETY: a barrier in a command buffer being recorded, outside a render pass.
            unsafe { ctx.barriers(cmd, &[VkMemoryBarrier2::between(src, dst)], &[], &[]) };
        };
        let copy = |from: VkBuffer, to: VkBuffer, regions: &[VkBufferCopy]| {
            let regions: Vec<VkBufferCopy> = regions.iter().copied().filter(|r| r.size != 0).collect();
            if !regions.is_empty() {
                // SAFETY: every region lies within both buffers; outside a render pass.
                unsafe { (ctx.dev.cmd_copy_buffer)(cmd, from, to, regions.len() as u32, regions.as_ptr()) };
            }
        };
        // Earlier presents' painting read the buffers this one writes, and their uploads wrote what may be copied.
        memory(
            (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT),
            (VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT),
        );
        if let Some((old, old_size)) = old_texels.filter(|&(old, _)| old != texels) {
            // The texels grew: what is placed keeps its offsets.
            let kept = old_size.min(u64::from(capacity) * 4);
            copy(old, texels, &[VkBufferCopy { srcOffset: 0, dstOffset: 0, size: kept }]);
            memory(
                (VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT),
                (VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT),
            );
        }
        copy(staging, scene_buffer, &[VkBufferCopy { srcOffset: 0, dstOffset: 0, size: scene_bytes }]);
        copy(staging, tiles_buffer, &[VkBufferCopy { srcOffset: scene_bytes, dstOffset: 0, size: tiles_bytes }]);
        let base = scene_bytes + tiles_bytes;
        let regions: Vec<VkBufferCopy> = uploads
            .iter()
            .map(|u| VkBufferCopy { srcOffset: base + u.from, dstOffset: u.to, size: u.size })
            .collect();
        copy(staging, texels, &regions);
        memory(
            (VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT),
            (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT),
        );
        let (image, previous) = image;
        let to = |old, new, src_stage, src_access, dst_stage, dst_access| {
            crate::vk::retile::cmd_transition_image(ctx, cmd, image.image, VK_IMAGE_ASPECT_COLOR_BIT,
                old, new, src_stage, src_access, dst_stage, dst_access);
        };
        // Earlier frames sampled it, AMD's shown frames among them.
        to(previous, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        let groups = [tiles_x, size.1.div_ceil(TILE), 1];
        // SAFETY: the views and buffers live until this slot's fence: the image in the layer, buffers retired per slot.
        unsafe {
            pipeline.dispatch(cmd, [view], [scene_buffer, tiles_buffer, texels], [size.0, size.1, tiles_x], groups);
        }
        to(VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        Some(Painted { image, origin, size })
    }

    /// The card must be idle.
    pub(crate) fn destroy(&mut self) {
        self.arena = Arena::default();
        self.texels = Grown::default();
        self.scene = Grown::default();
        self.tiles = Grown::default();
        for staging in &mut self.staging {
            *staging = None;
        }
        for retired in &mut self.retired {
            retired.clear();
        }
    }
}

/// What a present shows of an overlay.
pub(crate) enum Drawn {
    /// Nothing: no overlay, or none drawn recently enough.
    Nothing,
    /// What was shown last, unchanged: no newer list is ready yet.
    Same,
    /// A list drawn for this output.
    List(DrawList),
}

/// An overlay painted on the card (or, where it can't paint exactly, on the CPU) into the image composed as a plane.
pub(crate) struct OverlayLayer {
    layer: Layer<Weak<SampledPanel>>,
    gpu: ModLayer,
    /// What the shown image was painted from; `None` when nothing painted is shown.
    last: Option<Remembered>,
}

impl OverlayLayer {
    fn new(slots: usize) -> Self {
        Self {
            layer: Layer::new(slots),
            gpu: ModLayer::new(slots),
            last: None,
        }
    }

    /// Records what this present shows. The slot's fence has been waited for. A list that paints exactly what the
    /// shown image was painted from shows it again unpainted.
    fn prepare(&mut self, pass: Pass, output: (u32, u32), drawn: Drawn) {
        let list = match drawn {
            Drawn::Nothing => {
                self.last = None;
                self.layer.panel(pass, None);
                return;
            }
            Drawn::Same => {
                self.layer.keep(pass);
                return;
            }
            Drawn::List(list) => list,
        };
        let shown = list.area().is_none() || self.layer.image().is_some();
        let unchanged = shown && {
            let _comparing = pengvin_probe::span!("mod overlay: compared with the last painted");
            self.last.as_ref().is_some_and(|last| list.paints_as(last))
        };
        if unchanged {
            // With `run --profiling`: the presents that show the last painting again.
            pengvin_probe::count!("mod overlay: presents shown unpainted", 1);
            self.layer.keep(pass);
            return;
        }
        let on_card = self.gpu.available(pass.ctx).then(|| self.gpu.paint(pass, &list, self.layer.image()));
        let painted = match on_card {
            Some(Some(p)) => {
                self.layer.show(pass, Some((p.image, placement(p.origin, p.size, output))));
                true
            }
            Some(None) if list.area().is_none() => {
                self.layer.show(pass, None);
                false
            }
            // No card, or it had no room this present: the CPU paints the same pixels. Both leave the image in
            // `GENERAL` with the same description, so either may paint into what the other made.
            _ => {
                let panel = {
                    let _painting = pengvin_probe::span!("mod overlay: painted on the cpu");
                    list.rasterize().map(|frame| Arc::new(SampledPanel::from_frame(frame, output)))
                };
                let ok = panel.is_some();
                self.layer.panel(pass, panel.as_ref());
                ok
            }
        };
        self.last = (painted || list.area().is_none()).then(|| list.remember());
    }

    fn plane(&self) -> Option<Plane<'_>> {
        self.layer.plane()
    }

    fn invalidate_upload(&mut self) {
        self.last = None;
        self.layer.invalidate();
    }

    /// The card must be idle.
    fn destroy(&mut self) {
        self.last = None;
        self.layer.destroy();
        self.gpu.destroy();
    }
}

/// The mods' overlay, composed as the `mod_overlay` plane: the mods draw on a worker (`overlay_worker`), so one that
/// stops drawing doesn't stop presents, and each present paints the latest list it drew for the output.
pub(crate) struct ModOverlay {
    mods: Queue,
    painted: OverlayLayer,
}

impl ModOverlay {
    pub(crate) fn new(slots: usize) -> Self {
        Self { mods: Queue::default(), painted: OverlayLayer::new(slots) }
    }

    /// Asks the worker for what the mods draw on an output of `extent`, before this present waits for its slot.
    pub(crate) fn request(&mut self, extent: VkExtent2D, input: &FrameInput) {
        let draw = input.overlay.as_ref().filter(|_| matches!(input.layer, BenchmarkLayer::None));
        self.mods.request((extent.width, extent.height), draw);
    }

    /// Records this present's painting of the latest list the mods drew. The slot's fence has been waited for.
    pub(crate) fn prepare(&mut self, pass: Pass, picture: &Picture, layer: &BenchmarkLayer) {
        let output = picture.output();
        let drawn = if matches!(layer, BenchmarkLayer::None) { self.mods.take(output) } else { Drawn::Nothing };
        self.painted.prepare(pass, output, drawn);
    }

    pub(crate) fn plane(&self) -> Option<Plane<'_>> {
        self.painted.plane()
    }

    pub(crate) fn invalidate_upload(&mut self) {
        self.painted.invalidate_upload();
    }

    /// The card must be idle.
    pub(crate) fn destroy(&mut self) {
        self.painted.destroy();
    }
}

/// PengVIn's own feedback on the controls (a trigger's partial press), composed as the `controls` plane above the
/// mods' overlay. It is drawn on the presenting thread, so it stays current while a mod is slow to draw.
pub(crate) struct Controls {
    canvas: ModCanvas,
    painted: OverlayLayer,
}

impl Controls {
    pub(crate) fn new(slots: usize) -> Self {
        Self { canvas: ModCanvas::default(), painted: OverlayLayer::new(slots) }
    }

    /// Draws the feedback for this present and records its painting. The slot's fence has been waited for.
    pub(crate) fn prepare(&mut self, pass: Pass, picture: &Picture, layer: &BenchmarkLayer, input: &FrameInput) {
        let output = picture.output();
        let drawn = match input.controls.as_deref().filter(|_| matches!(layer, BenchmarkLayer::None)) {
            Some(draw) => Drawn::List(self.canvas.collect(output, draw)),
            None => Drawn::Nothing,
        };
        self.painted.prepare(pass, output, drawn);
    }

    pub(crate) fn plane(&self) -> Option<Plane<'_>> {
        self.painted.plane()
    }

    pub(crate) fn invalidate_upload(&mut self) {
        self.painted.invalidate_upload();
    }

    /// The card must be idle.
    pub(crate) fn destroy(&mut self) {
        self.painted.destroy();
    }
}

/// Paints draw lists on the card as presents do and reads each panel back: for checking the card's painting
/// against `DrawList::rasterize`. Its texels persist from one list to the next, as across presents.
pub struct CardPainter {
    ctx: &'static VkContext,
    layer: ModLayer,
    image: Option<Arc<NativeImage>>,
    slot: usize,
}

impl CardPainter {
    const SLOTS: usize = 3;

    /// `Err` when the card can't paint the overlay exactly, and presents paint it on the CPU.
    pub fn new(ctx: &'static VkContext) -> Result<Self, VkError> {
        let mut layer = ModLayer::new(Self::SLOTS);
        if !layer.available(ctx) {
            return Err(VkError::InvalidArgument("this card can't paint the mod overlay exactly".into()));
        }
        Ok(Self { ctx, layer, image: None, slot: 0 })
    }

    /// The panel `list` paints, as `DrawList::rasterize` gives it; `None` when nothing is drawn.
    pub fn paint(&mut self, list: &DrawList) -> Result<Option<ModFrame>, VkError> {
        let ctx = self.ctx;
        let slot = self.slot;
        self.slot = (slot + 1) % Self::SLOTS;
        let (layer, current) = (&mut self.layer, self.image.as_ref());
        let painted = ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
            let pass = Pass { ctx, cmd, slot, extent: VkExtent2D { width: 0, height: 0 } };
            Ok(layer.paint(pass, list, current))
        })?;
        let Some(painted) = painted else { return Ok(None) };
        let bytes = crate::vk::harness::Runner::new(ctx)?.read_image(&painted.image)?;
        let pixels = bytes.as_chunks::<4>().0.to_vec();
        self.image = Some(painted.image);
        Ok(Some(ModFrame { origin: painted.origin, size: painted.size, pixels }))
    }
}

fn words_as_bytes(words: &[u32]) -> &[u8] {
    // SAFETY: `u32` has no padding and any byte is a valid `u8`; the length covers the same memory.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 4) }
}
