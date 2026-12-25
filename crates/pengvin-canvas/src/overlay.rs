//! Collect the visible bounds first. A small icon should not allocate or upload
//! an entire 4K frame. Canvas blends into black, so its RGB is already premultiplied.
//!
//! A frame is collected into a [`DrawList`]. [`DrawList::rasterize`] paints it here, on the CPU; the HUD paints the
//! same list on the card (`crate::gpu` encodes it), and both must give the same pixels, bit for bit. So whatever
//! the card cannot compute exactly (a division, an `f64` glyph scale) is worked out once here, by the code the CPU
//! painting uses, and handed over.
use std::collections::HashMap;
use std::ops::Deref;
use std::sync::Arc;

use image::RgbaImage;
use pengvin_mod::overlay::MeshVertex;
use pengvin_mod::overlay::{Overlay, Utf8};

use super::font::{self, Font};
use super::paint::{Canvas, Colour};

const MAX_CLIPS: usize = 64;
/// Holds a canvas the size of the widest output, 7680x2160.
const MAX_CANVAS_DIM: u32 = 8192;
const MAX_CANVASES: usize = 64;
/// Of all canvases together: 18 of 2560x1440, or 8 of 3840x2160.
const MAX_CANVAS_BYTES: usize = 256 << 20;
const MAX_IMAGE_CACHE_BYTES: usize = 256 << 20;
const MAX_TEXT_SCALE: f32 = 16.0;
const MAX_MESH_VERTICES: usize = 65_536;
const MAX_MESH_INDICES: usize = 262_144;
/// A canvas keeps this many of its last changes for a copy elsewhere to catch up with; older ones are forgotten
/// and such a copy is made again whole.
const MAX_CANVAS_CHANGES: usize = 64;

/// A position closer to 0 than this many pixels is 0.
///
/// The card may flush values below `f32::MIN_POSITIVE` to zero (lavapipe always does), the CPU never does. A
/// coordinate of at least 2^-40 has steps of at least 2^-63, so every edge test (a product of two such
/// differences) is 0 or at least 2^-126, never in that range: the CPU and the card decide every pixel alike.
const TINY_COORDINATE: f32 = f32::from_bits((127 - 40) << 23); // 2^-40

/// Pixels a draw item reads: a decoded image, or a snapshot of a streaming canvas.
///
/// A drawn item holds its own `Arc`, so a canvas changed after it was drawn is changed in a copy and the item keeps
/// what it drew. A canvas no item holds is changed in place; `version` then changes, so a copy of its pixels kept
/// elsewhere (the card's) can tell it is out of date. A decoded image never changes.
#[derive(Clone)]
pub struct Texture {
    pub image: RgbaImage,
    /// Unique among one [`ModCanvas`]'s canvas contents; 0 for a decoded image.
    pub version: u64,
    /// The canvas it is, for a canvas.
    pub canvas: Option<u32>,
}

impl Deref for Texture {
    type Target = RgbaImage;

    fn deref(&self) -> &RgbaImage {
        &self.image
    }
}

impl Texture {
    fn decoded(image: RgbaImage) -> Self {
        Self { image, version: 0, canvas: None }
    }
}

struct CachedImage {
    image: Arc<Texture>,
    last_used: u64,
}

/// A streaming canvas and the regions its last changes covered.
struct CanvasEntry {
    texture: Arc<Texture>,
    /// `(version after the change, [x, y, width, height])`, oldest first.
    changes: Vec<(u64, [u32; 4])>,
    /// Changes up to this version are no longer listed.
    forgotten: u64,
}

pub struct ModCanvas {
    files: HashMap<String, CachedImage>,
    memory: HashMap<u64, CachedImage>,
    bytes: usize,
    cache_limit: usize,
    access_seq: u64,
    canvases: HashMap<u32, CanvasEntry>,
    next_canvas: u32,
    canvas_bytes: usize,
    versions: u64,
}

impl Default for ModCanvas {
    fn default() -> Self {
        Self::with_cache_limit(MAX_IMAGE_CACHE_BYTES)
    }
}

impl ModCanvas {
    fn with_cache_limit(cache_limit: usize) -> Self {
        Self {
            files: HashMap::new(),
            memory: HashMap::new(),
            bytes: 0,
            cache_limit,
            access_seq: 0,
            canvases: HashMap::new(),
            next_canvas: 0,
            canvas_bytes: 0,
            versions: 0,
        }
    }

    fn next_version(&mut self) -> u64 {
        self.versions += 1;
        self.versions
    }

    fn record_change(&mut self, id: u32, rect: [u32; 4]) {
        let version = self.next_version();
        let Some(entry) = self.canvases.get_mut(&id) else { return };
        Arc::make_mut(&mut entry.texture).version = version;
        entry.changes.push((version, rect));
        if entry.changes.len() > MAX_CANVAS_CHANGES {
            let (dropped, _) = entry.changes.remove(0);
            entry.forgotten = dropped;
        }
    }

    fn next_seq(&mut self) -> u64 {
        self.access_seq = self.access_seq.wrapping_add(1);
        self.access_seq
    }

    fn evict_one_lru(&mut self) -> bool {
        enum Victim {
            File(String),
            Memory(u64),
        }
        let mut oldest: Option<(u64, Victim)> = None;
        for (path, entry) in &self.files {
            if oldest
                .as_ref()
                .is_none_or(|(seq, _)| entry.last_used < *seq)
            {
                oldest = Some((entry.last_used, Victim::File(path.clone())));
            }
        }
        for (&key, entry) in &self.memory {
            if oldest
                .as_ref()
                .is_none_or(|(seq, _)| entry.last_used < *seq)
            {
                oldest = Some((entry.last_used, Victim::Memory(key)));
            }
        }
        match oldest {
            Some((_, Victim::File(path))) => {
                if let Some(removed) = self.files.remove(&path) {
                    self.bytes = self.bytes.saturating_sub(removed.image.len());
                }
                true
            }
            Some((_, Victim::Memory(key))) => {
                if let Some(removed) = self.memory.remove(&key) {
                    self.bytes = self.bytes.saturating_sub(removed.image.len());
                }
                true
            }
            None => false,
        }
    }

    fn evict_for(&mut self, needed: usize) {
        while self.bytes.saturating_add(needed) > self.cache_limit && self.evict_one_lru() {}
    }

    fn decode_limits() -> image::Limits {
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(4096);
        limits.max_image_height = Some(4096);
        limits.max_alloc = Some(64 << 20);
        limits
    }

    fn get(&mut self, path: &str) -> Option<Arc<Texture>> {
        if self.files.contains_key(path) {
            let seq = self.next_seq();
            let entry = self.files.get_mut(path)?;
            entry.last_used = seq;
            return Some(entry.image.clone());
        }
        let file = std::path::Path::new(path);
        if !file.is_absolute() || !file.is_file() {
            return None;
        }
        let mut reader = image::ImageReader::open(file)
            .ok()?
            .with_guessed_format()
            .ok()?;
        reader.limits(Self::decode_limits());
        let decoded = reader.decode().ok()?.into_rgba8();
        if decoded.width() == 0 || decoded.height() == 0 {
            return None;
        }
        let image = Arc::new(Texture::decoded(decoded));
        self.evict_for(image.len());
        let seq = self.next_seq();
        self.bytes += image.len();
        self.files.insert(
            path.to_owned(),
            CachedImage {
                image: image.clone(),
                last_used: seq,
            },
        );
        Some(image)
    }

    fn release_image(&mut self, path: &str) -> bool {
        if let Some(removed) = self.files.remove(path) {
            self.bytes = self.bytes.saturating_sub(removed.image.len());
            true
        } else {
            false
        }
    }

    fn load_image_memory(&mut self, key: u64, bytes: &[u8]) -> Option<(u32, u32)> {
        if bytes.is_empty() {
            return None;
        }
        let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
            .with_guessed_format()
            .ok()?;
        reader.limits(Self::decode_limits());
        let decoded = reader.decode().ok()?.into_rgba8();
        let dims = (decoded.width(), decoded.height());
        if dims.0 == 0 || dims.1 == 0 {
            return None;
        }
        if let Some(prev) = self.memory.remove(&key) {
            self.bytes = self.bytes.saturating_sub(prev.image.len());
        }
        let image = Arc::new(Texture::decoded(decoded));
        self.evict_for(image.len());
        let seq = self.next_seq();
        self.bytes += image.len();
        self.memory.insert(
            key,
            CachedImage {
                image,
                last_used: seq,
            },
        );
        Some(dims)
    }

    fn get_memory(&mut self, key: u64) -> Option<Arc<Texture>> {
        if self.memory.contains_key(&key) {
            let seq = self.next_seq();
            let entry = self.memory.get_mut(&key)?;
            entry.last_used = seq;
            return Some(entry.image.clone());
        }
        None
    }

    fn release_image_memory(&mut self, key: u64) -> bool {
        if let Some(removed) = self.memory.remove(&key) {
            self.bytes = self.bytes.saturating_sub(removed.image.len());
            true
        } else {
            false
        }
    }

    fn create_canvas(&mut self, width: u32, height: u32) -> u32 {
        if !(1..=MAX_CANVAS_DIM).contains(&width)
            || !(1..=MAX_CANVAS_DIM).contains(&height)
            || self.canvases.len() >= MAX_CANVASES
        {
            return 0;
        }
        let Some(bytes) = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
        else {
            return 0;
        };
        if self
            .canvas_bytes
            .checked_add(bytes)
            .is_none_or(|total| total > MAX_CANVAS_BYTES)
        {
            return 0;
        }
        let mut id = self.next_canvas.wrapping_add(1);
        if id == 0 {
            id = 1;
        }
        while self.canvases.contains_key(&id) {
            id = id.wrapping_add(1);
            if id == 0 {
                id = 1;
            }
        }
        self.next_canvas = id;
        self.canvas_bytes += bytes;
        let version = self.next_version();
        self.canvases.insert(
            id,
            CanvasEntry {
                texture: Arc::new(Texture {
                    image: RgbaImage::new(width, height),
                    version,
                    canvas: Some(id),
                }),
                changes: Vec::new(),
                forgotten: version,
            },
        );
        id
    }

    unsafe fn update_canvas(
        &mut self,
        id: u32,
        rgba: *const u8,
        byte_len: usize,
        stride_bytes: u32,
    ) -> bool {
        if id == 0 || rgba.is_null() {
            return false;
        }
        let Some(entry) = self.canvases.get_mut(&id) else {
            return false;
        };
        let (w, h) = (
            entry.texture.width() as usize,
            entry.texture.height() as usize,
        );
        let row_bytes = w * 4;
        let stride = if stride_bytes == 0 {
            row_bytes
        } else {
            let s = stride_bytes as usize;
            if s < row_bytes {
                return false;
            }
            s
        };
        let Some(needed) = (h - 1)
            .checked_mul(stride)
            .and_then(|off| off.checked_add(row_bytes))
        else {
            return false;
        };
        if byte_len < needed {
            return false;
        }
        // SAFETY: the caller lends at least `byte_len >= needed` readable bytes for this call.
        let src = unsafe { std::slice::from_raw_parts(rgba, needed) };
        let dst: &mut [u8] = Arc::make_mut(&mut entry.texture).image.as_mut();
        if stride == row_bytes {
            dst.copy_from_slice(&src[..row_bytes * h]);
        } else {
            for row in 0..h {
                let s_off = row * stride;
                let d_off = row * row_bytes;
                dst[d_off..d_off + row_bytes].copy_from_slice(&src[s_off..s_off + row_bytes]);
            }
        }
        self.record_change(id, [0, 0, w as u32, h as u32]);
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn canvas_update_rect(
        &mut self,
        id: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        rgba: &[u8],
        stride_bytes: u32,
    ) -> bool {
        if id == 0 || w == 0 || h == 0 {
            return false;
        }
        let Some(entry) = self.canvases.get_mut(&id) else {
            return false;
        };
        let (cw, ch) = (entry.texture.width(), entry.texture.height());
        if x.checked_add(w).is_none_or(|end| end > cw)
            || y.checked_add(h).is_none_or(|end| end > ch)
        {
            return false;
        }
        let Some(sub_row_bytes) = (w as usize).checked_mul(4) else {
            return false;
        };
        let stride = if stride_bytes == 0 {
            sub_row_bytes
        } else {
            let s = stride_bytes as usize;
            if s < sub_row_bytes {
                return false;
            }
            s
        };
        let Some(needed) = (h as usize - 1)
            .checked_mul(stride)
            .and_then(|off| off.checked_add(sub_row_bytes))
        else {
            return false;
        };
        if rgba.len() < needed {
            return false;
        }
        let dst_row_bytes = cw as usize * 4;
        let x_off = x as usize * 4;
        let dst: &mut [u8] = Arc::make_mut(&mut entry.texture).image.as_mut();
        for row in 0..h as usize {
            let s_off = row * stride;
            let d_off = (y as usize + row) * dst_row_bytes + x_off;
            dst[d_off..d_off + sub_row_bytes]
                .copy_from_slice(&rgba[s_off..s_off + sub_row_bytes]);
        }
        self.record_change(id, [x, y, w, h]);
        true
    }

    fn destroy_canvas(&mut self, id: u32) {
        if let Some(removed) = self.canvases.remove(&id) {
            self.canvas_bytes = self.canvas_bytes.saturating_sub(removed.texture.len());
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct TextSpec {
    pub(crate) atlas: &'static font::Atlas,
    pub(crate) font: Font,
    pub(crate) factor: f64,
    pub(crate) ascent: i32,
    height: i32,
}

/// `T` holds the pixels an item reads: the `Arc` itself while it is drawn, a [`Seen`] once remembered.
pub(crate) enum Ink<T = Arc<Texture>> {
    Box(i32, i32),
    Line(i32, i32, i32),
    Text(String, TextSpec),
    Icon(T),
    IconAdd(T, [f32; 4]),
    Circle {
        cx: f32,
        cy: f32,
        radius: f32,
        thickness: f32,
    },
    Triangle {
        p0: (f32, f32),
        p1: (f32, f32),
        p2: (f32, f32),
    },
    RectGradient {
        tl: [f32; 4],
        tr: [f32; 4],
        br: [f32; 4],
        bl: [f32; 4],
    },
    Mesh {
        texture: Option<T>,
        vertices: Vec<MeshVertex>,
        indices: Vec<u32>,
    },
}

pub(crate) struct Item<T = Arc<Texture>> {
    pub(crate) area: [i32; 4],
    pub(crate) clip: [i32; 4],
    pub(crate) tint: Colour,
    pub(crate) ink: Ink<T>,
}

/// A texture a remembered item read. The `Weak` keeps its allocation from being reused, and a texture changed in
/// place moves to a new allocation (`Arc::make_mut` with only `Weak`s left) and takes a new version, so a texture
/// at the same address with the same version holds the same pixels.
pub(crate) struct Seen {
    texture: std::sync::Weak<Texture>,
    version: u64,
}

impl Seen {
    fn of(texture: &Arc<Texture>) -> Self {
        Self { texture: Arc::downgrade(texture), version: texture.version }
    }

    fn holds(&self, texture: &Arc<Texture>) -> bool {
        std::ptr::eq(self.texture.as_ptr(), Arc::as_ptr(texture)) && self.version == texture.version
    }
}

/// A painted [`DrawList`], kept to tell whether the next one paints the same pixels ([`DrawList::paints_as`]). It
/// holds no texture's pixels: a canvas a mod changes later is changed in place, not copied.
pub struct Remembered {
    output: (u32, u32),
    bounds: [i32; 4],
    items: Vec<Item<Seen>>,
}

fn bits<const N: usize>(values: [f32; N]) -> [u32; N] {
    values.map(f32::to_bits)
}

fn vertex_bits(v: &MeshVertex) -> [u32; 8] {
    bits([v.x, v.y, v.u, v.v, v.r, v.g, v.b, v.a])
}

/// Whether `now` paints what `then` painted: every field equal, floats bit for bit.
fn same_item(now: &Item, then: &Item<Seen>) -> bool {
    let Colour(r, g, b, a) = now.tint;
    let Colour(r0, g0, b0, a0) = then.tint;
    if now.area != then.area || now.clip != then.clip || (r, g, b, a) != (r0, g0, b0, a0) {
        return false;
    }
    match (&now.ink, &then.ink) {
        (Ink::Box(r, t), Ink::Box(r0, t0)) => (r, t) == (r0, t0),
        (Ink::Line(x, y, t), Ink::Line(x0, y0, t0)) => (x, y, t) == (x0, y0, t0),
        (Ink::Text(text, spec), Ink::Text(text0, spec0)) => {
            text == text0
                && std::ptr::eq(spec.atlas, spec0.atlas)
                && spec.font == spec0.font
                && spec.factor.to_bits() == spec0.factor.to_bits()
                && (spec.ascent, spec.height) == (spec0.ascent, spec0.height)
        }
        (Ink::Icon(texture), Ink::Icon(seen)) => seen.holds(texture),
        (Ink::IconAdd(texture, tint), Ink::IconAdd(seen, tint0)) => seen.holds(texture) && bits(*tint) == bits(*tint0),
        (
            Ink::Circle { cx, cy, radius, thickness },
            Ink::Circle { cx: cx0, cy: cy0, radius: radius0, thickness: thickness0 },
        ) => bits([*cx, *cy, *radius, *thickness]) == bits([*cx0, *cy0, *radius0, *thickness0]),
        (Ink::Triangle { p0, p1, p2 }, Ink::Triangle { p0: q0, p1: q1, p2: q2 }) => {
            bits([p0.0, p0.1, p1.0, p1.1, p2.0, p2.1]) == bits([q0.0, q0.1, q1.0, q1.1, q2.0, q2.1])
        }
        (Ink::RectGradient { tl, tr, br, bl }, Ink::RectGradient { tl: tl0, tr: tr0, br: br0, bl: bl0 }) => {
            [tl, tr, br, bl].map(|c| bits(*c)) == [tl0, tr0, br0, bl0].map(|c| bits(*c))
        }
        (Ink::Mesh { texture, vertices, indices }, Ink::Mesh { texture: seen, vertices: vertices0, indices: indices0 }) => {
            let texture_same = match (texture, seen) {
                (None, None) => true,
                (Some(texture), Some(seen)) => seen.holds(texture),
                _ => false,
            };
            texture_same
                && indices == indices0
                && vertices.len() == vertices0.len()
                && vertices.iter().zip(vertices0).all(|(v, v0)| vertex_bits(v) == vertex_bits(v0))
        }
        _ => false,
    }
}

/// The changes a canvas listed when a [`DrawList`] drawing it was finished.
struct CanvasLog {
    id: u32,
    /// Changes up to this version are not listed.
    forgotten: u64,
    /// `(version after the change, [x, y, width, height])`, oldest first.
    changes: Vec<(u64, [u32; 4])>,
}

/// One frame's draw calls, in order, with the area of the output they reach.
pub struct DrawList {
    pub(crate) output: (u32, u32),
    /// `[left, top, right, bottom]` of everything visible; meaningless when `items` is empty.
    pub(crate) bounds: [i32; 4],
    pub(crate) items: Vec<Item>,
    /// For each canvas the items read, what it listed of its changes; the list is painted away from the
    /// [`ModCanvas`] that drew it, and later changes to that canvas are not this list's.
    canvases: Vec<CanvasLog>,
}

impl DrawList {
    /// The regions of canvas `id` that changed after version `from` up to and including version `to`, oldest first;
    /// `None` when they are no longer known (or `from` is not of this canvas, or the list reads no canvas `id`),
    /// and the whole canvas must be read.
    pub fn canvas_changes(&self, id: u32, from: u64, to: u64) -> Option<Vec<[u32; 4]>> {
        let log = self.canvases.iter().find(|log| log.id == id)?;
        // `from` must be a version of this canvas whose later changes are all listed: the last one forgotten
        // (at first, its creation) or one a listed change made.
        let known = from == log.forgotten || log.changes.iter().any(|&(version, _)| version == from);
        if !known || from > to {
            return None;
        }
        Some(
            log.changes
                .iter()
                .filter(|&&(version, _)| version > from && version <= to)
                .map(|&(_, rect)| rect)
                .collect(),
        )
    }

    /// This list, kept after painting it to compare the next one with: its items are moved, not copied.
    pub fn remember(self) -> Remembered {
        let items = self
            .items
            .into_iter()
            .map(|item| Item {
                area: item.area,
                clip: item.clip,
                tint: item.tint,
                ink: match item.ink {
                    Ink::Box(radius, thickness) => Ink::Box(radius, thickness),
                    Ink::Line(dx, dy, thickness) => Ink::Line(dx, dy, thickness),
                    Ink::Text(text, spec) => Ink::Text(text, spec),
                    Ink::Icon(texture) => Ink::Icon(Seen::of(&texture)),
                    Ink::IconAdd(texture, tint) => Ink::IconAdd(Seen::of(&texture), tint),
                    Ink::Circle { cx, cy, radius, thickness } => Ink::Circle { cx, cy, radius, thickness },
                    Ink::Triangle { p0, p1, p2 } => Ink::Triangle { p0, p1, p2 },
                    Ink::RectGradient { tl, tr, br, bl } => Ink::RectGradient { tl, tr, br, bl },
                    Ink::Mesh { texture, vertices, indices } => {
                        Ink::Mesh { texture: texture.as_ref().map(Seen::of), vertices, indices }
                    }
                },
            })
            .collect();
        Remembered { output: self.output, bounds: self.bounds, items }
    }

    /// Whether this list paints exactly what `last` painted: the same items, every number bit for bit, reading the
    /// same textures unchanged. Anything else, a NaN or a -0 among them, counts as a change.
    pub fn paints_as(&self, last: &Remembered) -> bool {
        self.output == last.output
            && self.bounds == last.bounds
            && self.items.len() == last.items.len()
            && self.items.iter().zip(&last.items).all(|(now, then)| same_item(now, then))
    }

    /// Where the painted panel sits on the output and its size; `None` when nothing is drawn.
    pub fn area(&self) -> Option<((u32, u32), (u32, u32))> {
        if self.items.is_empty() {
            return None;
        }
        let [l, t, r, b] = self.bounds;
        Some(((l as u32, t as u32), ((r - l) as u32, (b - t) as u32)))
    }
}

struct List<'a> {
    output: (u32, u32),
    bounds: [i32; 4],
    clips: Vec<[i32; 4]>,
    items: Vec<Item>,
    images: &'a mut ModCanvas,
}

fn intersect(a: [i32; 4], b: [i32; 4]) -> [i32; 4] {
    let l = a[0].max(b[0]);
    let t = a[1].max(b[1]);
    let r = a[2].min(b[2]);
    let bt = a[3].min(b[3]);
    if l >= r || t >= bt {
        [0, 0, 0, 0]
    } else {
        [l, t, r, bt]
    }
}

impl<'a> List<'a> {
    pub fn new(output: (u32, u32), images: &'a mut ModCanvas) -> Self {
        Self {
            output,
            bounds: [output.0 as i32, output.1 as i32, 0, 0],
            clips: Vec::new(),
            items: Vec::new(),
            images,
        }
    }

    pub fn push_clip(&mut self, x: f32, y: f32, w: f32, h: f32) {
        if self.clips.len() >= MAX_CLIPS {
            return;
        }
        let next = if x.is_finite()
            && y.is_finite()
            && w.is_finite()
            && h.is_finite()
            && w > 0.
            && h > 0.
        {
            intersect([px(x), px(y), px(x + w), px(y + h)], self.active_clip())
        } else {
            [0, 0, 0, 0]
        };
        self.clips.push(next);
    }

    pub fn pop_clip(&mut self) {
        self.clips.pop();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rect(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
        radius: f32,
    ) {
        self.outline(x, y, w, h, r, g, b, a, radius, 0.0);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn outline(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
        radius: f32,
        thickness: f32,
    ) {
        let (w, h) = (px(w), px(h));
        let radius = px(radius).min(w.min(h) / 2).max(0);
        self.add(
            [px(x), px(y), w, h],
            colour(r, g, b, a),
            Ink::Box(radius, px(thickness).max(0)),
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn line(
        &mut self,
        x: f32,
        y: f32,
        x2: f32,
        y2: f32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
        thickness: f32,
    ) {
        let (x, y, x2, y2) = (px(x), px(y), px(x2), px(y2));
        let (dx, dy) = (x2 - x, y2 - y);
        let thick = px(thickness).clamp(1, 64);
        self.add(
            [x.min(x2), y.min(y2), dx.abs() + 1, dy.abs() + thick],
            colour(r, g, b, a),
            Ink::Line(dx, dy, thick),
        );
    }

    pub fn measure(&self, s: &str, scale: f32) -> (f32, f32) {
        let (_, width, height) = metrics(self.output.1, s, scale);
        (width as f32, height as f32)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn text(
        &mut self,
        x: f32,
        y: f32,
        s: &str,
        scale: f32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
        align: i32,
    ) {
        let (spec, w, h) = metrics(self.output.1, s, scale);
        let left = px(x)
            - match align {
                1 => w / 2,
                2 => w,
                _ => 0,
            };
        self.add(
            [left, px(y), w, h],
            colour(r, g, b, a),
            Ink::Text(s.to_owned(), spec),
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_image(
        &mut self,
        path: &str,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    ) -> bool {
        let Some(icon) = self.images.get(path) else {
            return false;
        };
        self.add([px(x), px(y), px(w), px(h)], colour(r, g, b, a), Ink::Icon(icon));
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_image_add(
        &mut self,
        path: &str,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    ) -> bool {
        let Some(icon) = self.images.get(path) else {
            return false;
        };
        self.push_icon_add(icon, x, y, w, h, overdrive_tint(r, g, b, a));
        true
    }

    pub fn release_image(&mut self, path: &str) -> bool {
        self.images.release_image(path)
    }

    pub fn load_image_memory(&mut self, key: u64, bytes: &[u8]) -> Option<(u32, u32)> {
        self.images.load_image_memory(key, bytes)
    }

    pub fn release_image_memory(&mut self, key: u64) -> bool {
        self.images.release_image_memory(key)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_memory_image(
        &mut self,
        key: u64,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    ) -> bool {
        let Some(icon) = self.images.get_memory(key) else {
            return false;
        };
        self.add([px(x), px(y), px(w), px(h)], colour(r, g, b, a), Ink::Icon(icon));
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_memory_image_add(
        &mut self,
        key: u64,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    ) -> bool {
        let Some(icon) = self.images.get_memory(key) else {
            return false;
        };
        self.push_icon_add(icon, x, y, w, h, overdrive_tint(r, g, b, a));
        true
    }

    pub fn canvas_create(&mut self, width: u32, height: u32) -> u32 {
        self.images.create_canvas(width, height)
    }

    pub unsafe fn canvas_update(
        &mut self,
        id: u32,
        rgba: *const u8,
        byte_len: usize,
        stride_bytes: u32,
    ) -> bool {
        // SAFETY: caller upholds `ModCanvas::update_canvas` buffer preconditions.
        unsafe { self.images.update_canvas(id, rgba, byte_len, stride_bytes) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn canvas_update_rect(
        &mut self,
        id: u32,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        rgba: &[u8],
        stride_bytes: u32,
    ) -> bool {
        self.images
            .canvas_update_rect(id, x, y, w, h, rgba, stride_bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn canvas_draw(
        &mut self,
        id: u32,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    ) -> bool {
        let Some(icon) = self.images.canvases.get(&id).map(|e| e.texture.clone()) else {
            return false;
        };
        self.add([px(x), px(y), px(w), px(h)], colour(r, g, b, a), Ink::Icon(icon));
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub fn canvas_draw_add(
        &mut self,
        id: u32,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    ) -> bool {
        let Some(icon) = self.images.canvases.get(&id).map(|e| e.texture.clone()) else {
            return false;
        };
        self.push_icon_add(icon, x, y, w, h, overdrive_tint(r, g, b, a));
        true
    }

    pub fn canvas_destroy(&mut self, id: u32) {
        self.images.destroy_canvas(id);
    }

    pub fn circle(&mut self, cx: f32, cy: f32, radius: f32, rgba: [f32; 4], thickness: f32) {
        if !cx.is_finite() || !cy.is_finite() || !radius.is_finite() || radius <= 0.0 {
            return;
        }
        let c = colour(rgba[0], rgba[1], rgba[2], rgba[3]);
        if c.3 == 0 {
            return;
        }
        let thickness = if thickness.is_finite() && thickness > 0.0 {
            thickness
        } else {
            0.0
        };
        let outer = if thickness > 0.0 {
            radius + 0.5 * thickness
        } else {
            radius
        };
        let extent = outer + 0.5;
        let min_x = (cx - extent).floor().clamp(-32768.0, 32768.0) as i32;
        let min_y = (cy - extent).floor().clamp(-32768.0, 32768.0) as i32;
        let max_x = (cx + extent).ceil().clamp(-32768.0, 32768.0) as i32;
        let max_y = (cy + extent).ceil().clamp(-32768.0, 32768.0) as i32;
        self.add(
            [min_x, min_y, max_x - min_x, max_y - min_y],
            c,
            Ink::Circle {
                cx,
                cy,
                radius,
                thickness,
            },
        );
    }

    pub fn triangle(&mut self, p0: (f32, f32), p1: (f32, f32), p2: (f32, f32), rgba: [f32; 4]) {
        if !p0.0.is_finite()
            || !p0.1.is_finite()
            || !p1.0.is_finite()
            || !p1.1.is_finite()
            || !p2.0.is_finite()
            || !p2.1.is_finite()
        {
            return;
        }
        let point = |p: (f32, f32)| (coordinate(p.0), coordinate(p.1));
        let (p0, p1, p2) = (point(p0), point(p1), point(p2));
        if edge(p0, p1, p2).abs() <= 1e-6 {
            return;
        }
        let c = colour(rgba[0], rgba[1], rgba[2], rgba[3]);
        if c.3 == 0 {
            return;
        }
        let min_x = p0.0.min(p1.0).min(p2.0).floor().clamp(-32768.0, 32768.0) as i32;
        let min_y = p0.1.min(p1.1).min(p2.1).floor().clamp(-32768.0, 32768.0) as i32;
        let max_x = p0.0.max(p1.0).max(p2.0).ceil().clamp(-32768.0, 32768.0) as i32;
        let max_y = p0.1.max(p1.1).max(p2.1).ceil().clamp(-32768.0, 32768.0) as i32;
        self.add(
            [min_x, min_y, max_x - min_x, max_y - min_y],
            c,
            Ink::Triangle { p0, p1, p2 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rect_gradient(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        tl: [f32; 4],
        tr: [f32; 4],
        br: [f32; 4],
        bl: [f32; 4],
    ) {
        let tl = clamp_rgba_f32(tl);
        let tr = clamp_rgba_f32(tr);
        let br = clamp_rgba_f32(br);
        let bl = clamp_rgba_f32(bl);
        if tl[3] <= 0.0 && tr[3] <= 0.0 && br[3] <= 0.0 && bl[3] <= 0.0 {
            return;
        }
        self.add(
            [px(x), px(y), px(w), px(h)],
            Colour(255, 255, 255, 255),
            Ink::RectGradient { tl, tr, br, bl },
        );
    }

    pub fn draw_mesh(&mut self, canvas_id: u32, vertices: &[MeshVertex], indices: &[u32]) {
        if vertices.is_empty()
            || indices.len() < 3
            || vertices.len() > MAX_MESH_VERTICES
            || indices.len() > MAX_MESH_INDICES
        {
            return;
        }
        let texture = if canvas_id == 0 {
            None
        } else {
            let Some(entry) = self.images.canvases.get(&canvas_id) else {
                return;
            };
            Some(entry.texture.clone())
        };
        // Both painters read these, so the card's flushing of tiny values can't make them differ.
        let vertices: Vec<MeshVertex> = vertices
            .iter()
            .map(|v| MeshVertex {
                x: coordinate(v.x),
                y: coordinate(v.y),
                u: flush(v.u),
                v: flush(v.v),
                r: flush(v.r),
                g: flush(v.g),
                b: flush(v.b),
                a: flush(v.a),
            })
            .collect();
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut valid_indices = Vec::new();
        for tri in indices.as_chunks::<3>().0 {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let (Some(v0), Some(v1), Some(v2)) =
                (vertices.get(i0), vertices.get(i1), vertices.get(i2))
            else {
                continue;
            };
            if !v0.x.is_finite()
                || !v0.y.is_finite()
                || !v1.x.is_finite()
                || !v1.y.is_finite()
                || !v2.x.is_finite()
                || !v2.y.is_finite()
            {
                continue;
            }
            if edge((v0.x, v0.y), (v1.x, v1.y), (v2.x, v2.y)).abs() <= 1e-6 {
                continue;
            }
            for v in [v0, v1, v2] {
                min_x = min_x.min(v.x);
                min_y = min_y.min(v.y);
                max_x = max_x.max(v.x);
                max_y = max_y.max(v.y);
            }
            valid_indices.extend_from_slice(tri);
        }
        if valid_indices.is_empty() {
            return;
        }
        let x0 = min_x.floor().clamp(-32768.0, 32768.0) as i32;
        let y0 = min_y.floor().clamp(-32768.0, 32768.0) as i32;
        let x1 = max_x.ceil().clamp(-32768.0, 32768.0) as i32;
        let y1 = max_y.ceil().clamp(-32768.0, 32768.0) as i32;
        self.add(
            [x0, y0, x1 - x0, y1 - y0],
            Colour(255, 255, 255, 255),
            Ink::Mesh {
                texture,
                vertices,
                indices: valid_indices,
            },
        );
    }

    fn push_icon_add(&mut self, icon: Arc<Texture>, x: f32, y: f32, w: f32, h: f32, tint: [f32; 4]) {
        if tint[3] <= 0.0 || (tint[0] <= 0.0 && tint[1] <= 0.0 && tint[2] <= 0.0) {
            return;
        }
        let alpha_u8 = (tint[3] * 255.0).ceil().clamp(1.0, 255.0) as u8;
        self.add(
            [px(x), px(y), px(w), px(h)],
            Colour(255, 255, 255, alpha_u8),
            Ink::IconAdd(icon, tint),
        );
    }

    fn active_clip(&self) -> [i32; 4] {
        self.clips
            .last()
            .copied()
            .unwrap_or([0, 0, self.output.0 as i32, self.output.1 as i32])
    }

    fn add(&mut self, area: [i32; 4], tint: Colour, ink: Ink) {
        let [x, y, w, h] = area;
        if tint.3 == 0 || w <= 0 || h <= 0 {
            return;
        }
        let clip = self.active_clip();
        let visible = intersect([x, y, x.saturating_add(w), y.saturating_add(h)], clip);
        if visible[0] >= visible[2] || visible[1] >= visible[3] {
            return;
        }
        let [l, t, r, b] = self.bounds;
        self.bounds = [
            l.min(visible[0]),
            t.min(visible[1]),
            r.max(visible[2]),
            b.max(visible[3]),
        ];
        self.items.push(Item {
            area,
            clip,
            tint,
            ink,
        });
    }

    fn finish(self) -> DrawList {
        let mut canvases: Vec<CanvasLog> = Vec::new();
        for item in &self.items {
            let texture = match &item.ink {
                Ink::Icon(texture) | Ink::IconAdd(texture, _) | Ink::Mesh { texture: Some(texture), .. } => texture,
                _ => continue,
            };
            let Some(id) = texture.canvas else { continue };
            if canvases.iter().any(|log| log.id == id) {
                continue;
            }
            // A canvas destroyed after it was drawn lists nothing: it is read whole.
            if let Some(entry) = self.images.canvases.get(&id) {
                canvases.push(CanvasLog { id, forgotten: entry.forgotten, changes: entry.changes.clone() });
            }
        }
        DrawList {
            output: self.output,
            bounds: self.bounds,
            items: self.items,
            canvases,
        }
    }
}

impl Item {
    /// The item's clip in panel pixels (the panel's top-left at `origin`), or `None` when it shows nothing.
    pub(crate) fn local_clip(&self, origin: (i32, i32), size: (i32, i32)) -> Option<[i32; 4]> {
        let clip = [
            (self.clip[0] - origin.0).clamp(0, size.0),
            (self.clip[1] - origin.1).clamp(0, size.1),
            (self.clip[2] - origin.0).clamp(0, size.0),
            (self.clip[3] - origin.1).clamp(0, size.1),
        ];
        (clip[0] < clip[2] && clip[1] < clip[3]).then_some(clip)
    }
}

impl DrawList {
    /// Paints the list on the CPU: the panel [`DrawList::area`] gives, premultiplied RGBA.
    pub fn rasterize(&self) -> Option<ModFrame> {
        if self.items.is_empty() {
            return None;
        }
        let [l, t, r, b] = self.bounds;
        let mut canvas = Canvas::panel(
            (r - l) as usize,
            (b - t) as usize,
            Colour(0, 0, 0, 0),
            font::atlas_for_rows(self.output.1),
        );
        for item in &self.items {
            let Some(local_clip) =
                item.local_clip((l, t), (canvas.width as i32, canvas.height as i32))
            else {
                continue;
            };
            let [cl, ct, cr, cb] = local_clip;
            let [x, y, w, h] = item.area;
            let (x, y) = (x - l, y - t);
            let c = item.tint;
            match &item.ink {
                Ink::Box(0, 0) => {
                    let x0 = x.max(cl);
                    let y0 = y.max(ct);
                    let x1 = (x + w).min(cr);
                    let y1 = (y + h).min(cb);
                    if x0 < x1 && y0 < y1 {
                        canvas.rect(x0, y0, x1 - x0, y1 - y0, c);
                    }
                }
                &Ink::Line(dx, dy, thick) => {
                    let start = (x + (-dx).max(0), y + (-dy).max(0));
                    paint_line(
                        &mut canvas,
                        start,
                        (start.0 + dx, start.1 + dy),
                        thick,
                        c,
                        local_clip,
                    );
                }
                Ink::Text(value, spec) => {
                    paint_text(&mut canvas, (x, y), value, *spec, c, local_clip);
                }
                Ink::IconAdd(image, tint) => {
                    let row_start = (ct - y).max(0);
                    let row_end = (cb - y).min(h);
                    let col_start = (cl - x).max(0);
                    let col_end = (cr - x).min(w);
                    for row in row_start..row_end {
                        let sy = ((u64::from(row as u32) * u64::from(image.height()))
                            / u64::from(h as u32)) as u32;
                        let dst_row = (y + row) as usize * canvas.width;
                        for col in col_start..col_end {
                            let sx = ((u64::from(col as u32) * u64::from(image.width()))
                                / u64::from(w as u32))
                                as u32;
                            let src = image.get_pixel(sx, sy).0;
                            blend_add(&mut canvas, dst_row + (x + col) as usize, src, *tint);
                        }
                    }
                }
                &Ink::Circle {
                    cx,
                    cy,
                    radius,
                    thickness,
                } => {
                    if let Some(circle) =
                        CircleSetup::new(cx - l as f32, cy - t as f32, radius, thickness, local_clip)
                    {
                        paint_circle(&mut canvas, &circle, c);
                    }
                }
                &Ink::Triangle { p0, p1, p2 } => {
                    let local = |p: (f32, f32)| (p.0 - l as f32, p.1 - t as f32);
                    if let Some(tri) = TriangleSetup::new(local(p0), local(p1), local(p2), local_clip) {
                        paint_triangle(&mut canvas, &tri, c);
                    }
                }
                &Ink::RectGradient { tl, tr, br, bl } => {
                    let gradient = GradientSetup::new([x, y, w, h], local_clip);
                    paint_rect_gradient(&mut canvas, &gradient, [tl, tr, br, bl]);
                }
                Ink::Mesh {
                    texture,
                    vertices,
                    indices,
                } => {
                    for tri in indices.as_chunks::<3>().0 {
                        let Some(tri) = MeshTriangle::new((l as f32, t as f32), vertices, *tri, local_clip)
                        else {
                            continue;
                        };
                        paint_mesh_triangle(&mut canvas, texture.as_deref().map(|t| &t.image), &tri);
                    }
                }
                ink => {
                    let row_start = (ct - y).max(0);
                    let row_end = (cb - y).min(h);
                    let col_start = (cl - x).max(0);
                    let col_end = (cr - x).min(w);
                    for row in row_start..row_end {
                        for col in col_start..col_end {
                            let pixel = match ink {
                                &Ink::Box(radius, thick) => {
                                    let edge_x = col.min(w - col - 1);
                                    let edge_y = row.min(h - row - 1);
                                    let dx = (radius - edge_x).max(0);
                                    let dy = (radius - edge_y).max(0);
                                    let d = dx * dx + dy * dy;
                                    if d > radius * radius
                                        || (thick > 0
                                            && edge_x >= thick
                                            && edge_y >= thick
                                            && d <= (radius - thick).max(0).pow(2))
                                    {
                                        continue;
                                    }
                                    c
                                }
                                Ink::Icon(image) => {
                                    let sx = ((u64::from(col as u32) * u64::from(image.width()))
                                        / u64::from(w as u32))
                                        as u32;
                                    let sy = ((u64::from(row as u32) * u64::from(image.height()))
                                        / u64::from(h as u32))
                                        as u32;
                                    let [r, g, b, a] = image.get_pixel(sx, sy).0;
                                    let tint = |v: u8, k: u8| {
                                        ((u16::from(v) * u16::from(k) + 127) / 255) as u8
                                    };
                                    Colour(tint(r, c.0), tint(g, c.1), tint(b, c.2), tint(a, c.3))
                                }
                                _ => unreachable!(),
                            };
                            canvas.blend(
                                (y + row) as usize * canvas.width + (x + col) as usize,
                                pixel,
                                255,
                            );
                        }
                    }
                }
            }
        }
        let pixels = canvas
            .pixels
            .into_iter()
            .zip(canvas.surface?)
            .map(|([r, g, b], background)| [r, g, b, 255 - background])
            .collect();
        Some(ModFrame {
            origin: (l as u32, t as u32),
            size: ((r - l) as u32, (b - t) as u32),
            pixels,
        })
    }
}

/// What an additive icon texel adds to each channel; the card computes the same (`crate::gpu`).
pub(crate) fn additive(src: [u8; 4], tint: [f32; 4]) -> Option<[u16; 3]> {
    let alpha = flush((f32::from(src[3]) / 255.0) * tint[3]);
    if alpha <= 0.0 {
        return None;
    }
    let add = |v: u8, k: f32| flush(flush(f32::from(v) * k) * alpha).round().clamp(0.0, 255.0) as u16;
    Some([add(src[0], tint[0]), add(src[1], tint[1]), add(src[2], tint[2])])
}

fn blend_add(canvas: &mut Canvas, at: usize, src: [u8; 4], tint: [f32; 4]) {
    let Some([add_r, add_g, add_b]) = additive(src, tint) else {
        return;
    };
    let under = &mut canvas.pixels[at];
    under[0] = (u16::from(under[0]) + add_r).min(255) as u8;
    under[1] = (u16::from(under[1]) + add_g).min(255) as u8;
    under[2] = (u16::from(under[2]) + add_b).min(255) as u8;
    if let Some(surface) = &mut canvas.surface {
        let add_a = add_r.max(add_g).max(add_b).min(255) as u8;
        surface[at] = surface[at].saturating_sub(add_a);
    }
}

fn edge(a: (f32, f32), b: (f32, f32), p: (f32, f32)) -> f32 {
    (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0)
}

fn is_top_left(a: (f32, f32), b: (f32, f32)) -> bool {
    let dy = b.1 - a.1;
    let dx = b.0 - a.0;
    dy < 0.0 || (dy == 0.0 && dx > 0.0)
}

/// A circle placed in panel pixels: what both painters need, worked out once.
pub(crate) struct CircleSetup {
    pub(crate) cx: f32,
    pub(crate) cy: f32,
    /// `outer + 0.5`: coverage is `outer_edge - distance`.
    pub(crate) outer_edge: f32,
    /// `inner + 0.5` for a ring (`inner > 0`).
    pub(crate) inner_edge: Option<f32>,
    /// `[x0, y0, x1, y1]`, the pixels visited, never empty.
    pub(crate) region: [i32; 4],
}

impl CircleSetup {
    pub(crate) fn new(cx: f32, cy: f32, radius: f32, thickness: f32, clip: [i32; 4]) -> Option<Self> {
        let [cl, ct, cr, cb] = clip;
        let (outer, inner) = if thickness > 0.0 {
            let half = 0.5 * thickness;
            (radius + half, (radius - half).max(0.0))
        } else {
            (radius, 0.0)
        };
        let extent = outer + 0.5;
        let x0 = ((cx - extent).floor() as i32).max(cl);
        let y0 = ((cy - extent).floor() as i32).max(ct);
        let x1 = ((cx + extent).ceil() as i32).min(cr);
        let y1 = ((cy + extent).ceil() as i32).min(cb);
        (x0 < x1 && y0 < y1).then_some(Self {
            cx,
            cy,
            outer_edge: outer + 0.5,
            inner_edge: (inner > 0.0).then_some(inner + 0.5),
            region: [x0, y0, x1, y1],
        })
    }

    /// Coverage of pixel `(px, py)`, `0..=255`.
    pub(crate) fn coverage(&self, px: i32, py: i32) -> u32 {
        let dy = py as f32 + 0.5 - self.cy;
        let dx = px as f32 + 0.5 - self.cx;
        let dist = distance(dx, dy);
        let outer_cov = (self.outer_edge - dist).clamp(0.0, 1.0);
        let cov_f = match self.inner_edge {
            Some(inner_edge) => {
                let inner_cov = (inner_edge - dist).clamp(0.0, 1.0);
                (outer_cov - inner_cov).clamp(0.0, 1.0)
            }
            None => outer_cov,
        };
        (cov_f * 255.0).round() as u32
    }
}

/// `sqrt(dx² + dy²)`: the square root of the `f64` sum, rounded to `f32`. Spelled out rather than `f32::hypot`,
/// whose algorithm is the C library's; the card computes this exact value (`crate::gpu`). glibc 2.35 and later
/// compute `hypotf` the same way, so nothing drawn changes.
pub(crate) fn distance(dx: f32, dy: f32) -> f32 {
    let (dx, dy) = (f64::from(dx), f64::from(dy));
    (dx * dx + dy * dy).sqrt() as f32
}

fn paint_circle(canvas: &mut Canvas, circle: &CircleSetup, c: Colour) {
    let [x0, y0, x1, y1] = circle.region;
    for py in y0..y1 {
        let row_off = py as usize * canvas.width;
        for px in x0..x1 {
            let coverage = circle.coverage(px, py);
            if coverage > 0 {
                canvas.blend(row_off + px as usize, c, coverage);
            }
        }
    }
}

/// A triangle in panel pixels, wound so its area is positive, with the pixels it may cover.
pub(crate) struct TriangleSetup {
    pub(crate) p: [(f32, f32); 3],
    /// Whether edge `i` (`p[i+1] -> p[i+2]`) is a top or left edge: a pixel centre on it is inside.
    pub(crate) top_left: [bool; 3],
    /// Twice the area, positive.
    pub(crate) area2: f32,
    /// Whether `p[1]` and `p[2]` were swapped to wind it.
    pub(crate) swapped: bool,
    /// `[x0, y0, x1, y1]`, never empty.
    pub(crate) region: [i32; 4],
}

impl TriangleSetup {
    pub(crate) fn new(p0: (f32, f32), mut p1: (f32, f32), mut p2: (f32, f32), clip: [i32; 4]) -> Option<Self> {
        let [cl, ct, cr, cb] = clip;
        let mut area2 = edge(p0, p1, p2);
        if area2.abs() <= 1e-6 {
            return None;
        }
        let swapped = area2 < 0.0;
        if swapped {
            std::mem::swap(&mut p1, &mut p2);
            area2 = -area2;
        }
        let x0 = (p0.0.min(p1.0).min(p2.0).floor() as i32).max(cl);
        let y0 = (p0.1.min(p1.1).min(p2.1).floor() as i32).max(ct);
        let x1 = (p0.0.max(p1.0).max(p2.0).ceil() as i32).min(cr);
        let y1 = (p0.1.max(p1.1).max(p2.1).ceil() as i32).min(cb);
        if x0 >= x1 || y0 >= y1 {
            return None;
        }
        Some(Self {
            p: [p0, p1, p2],
            top_left: [is_top_left(p1, p2), is_top_left(p2, p0), is_top_left(p0, p1)],
            area2,
            swapped,
            region: [x0, y0, x1, y1],
        })
    }

    /// The three edge values at pixel `(px, py)`'s centre when it is inside.
    pub(crate) fn inside(&self, px: i32, py: i32) -> Option<[f32; 3]> {
        let [p0, p1, p2] = self.p;
        let pt = (px as f32 + 0.5, py as f32 + 0.5);
        let e = [edge(p1, p2, pt), edge(p2, p0, pt), edge(p0, p1, pt)];
        let side = |e: f32, top_left: bool| e > 0.0 || (e == 0.0 && top_left);
        (side(e[0], self.top_left[0]) && side(e[1], self.top_left[1]) && side(e[2], self.top_left[2]))
            .then_some(e)
    }
}

fn paint_triangle(canvas: &mut Canvas, tri: &TriangleSetup, c: Colour) {
    let [x0, y0, x1, y1] = tri.region;
    for py in y0..y1 {
        let row_off = py as usize * canvas.width;
        for px in x0..x1 {
            if tri.inside(px, py).is_some() {
                canvas.blend(row_off + px as usize, c, 255);
            }
        }
    }
}

/// A gradient rectangle in panel pixels.
pub(crate) struct GradientSetup {
    /// `[x, y, w, h]`.
    pub(crate) area: [i32; 4],
    pub(crate) inv_w: f32,
    pub(crate) inv_h: f32,
    /// `[x0, y0, x1, y1]` in panel pixels, possibly empty.
    pub(crate) region: [i32; 4],
}

impl GradientSetup {
    pub(crate) fn new(area: [i32; 4], clip: [i32; 4]) -> Self {
        let [x, y, w, h] = area;
        let [cl, ct, cr, cb] = clip;
        let row_start = (ct - y).max(0);
        let row_end = (cb - y).min(h);
        let col_start = (cl - x).max(0);
        let col_end = (cr - x).min(w);
        Self {
            area,
            inv_w: if w > 1 { 1.0 / (w - 1) as f32 } else { 0.0 },
            inv_h: if h > 1 { 1.0 / (h - 1) as f32 } else { 0.0 },
            region: [x + col_start, y + row_start, x + col_end, y + row_end],
        }
    }

    /// The colour at pixel `(px, py)` of the corners `[tl, tr, br, bl]`.
    pub(crate) fn colour(&self, corners: &[[f32; 4]; 4], px: i32, py: i32) -> Colour {
        let [tl, tr, br, bl] = corners;
        let v = flush((py - self.area[1]) as f32 * self.inv_h);
        let u = flush((px - self.area[0]) as f32 * self.inv_w);
        let mut ch = [0_u8; 4];
        for i in 0..4 {
            let top = flush(tl[i] + flush(flush(tr[i] - tl[i]) * u));
            let bot = flush(bl[i] + flush(flush(br[i] - bl[i]) * u));
            let val = flush(top + flush(flush(bot - top) * v));
            ch[i] = (val.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        Colour(ch[0], ch[1], ch[2], ch[3])
    }
}

fn paint_rect_gradient(canvas: &mut Canvas, gradient: &GradientSetup, corners: [[f32; 4]; 4]) {
    let [x0, y0, x1, y1] = gradient.region;
    for py in y0..y1 {
        let row_off = py as usize * canvas.width;
        for px in x0..x1 {
            let pixel = gradient.colour(&corners, px, py);
            if pixel.3 > 0 {
                canvas.blend(row_off + px as usize, pixel, 255);
            }
        }
    }
}

fn sample_bilinear(img: &RgbaImage, u: f32, v: f32) -> [f32; 4] {
    let w = img.width();
    let h = img.height();
    if w == 0 || h == 0 {
        return [0.0; 4];
    }
    let u = if u.is_finite() { u.clamp(0.0, 1.0) } else { 0.0 };
    let v = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    let fx = (u * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as u32;
    let y0 = fy.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let p00 = img.get_pixel(x0, y0).0;
    let p10 = img.get_pixel(x1, y0).0;
    let p01 = img.get_pixel(x0, y1).0;
    let p11 = img.get_pixel(x1, y1).0;

    let mut out = [0.0_f32; 4];
    for c in 0..4 {
        let top = f32::from(p00[c]) + (f32::from(p10[c]) - f32::from(p00[c])) * tx;
        let bot = f32::from(p01[c]) + (f32::from(p11[c]) - f32::from(p01[c])) * tx;
        out[c] = (top + (bot - top) * ty) / 255.0;
    }
    out
}

/// One mesh triangle in panel pixels, its vertices in the order [`TriangleSetup`] wound them.
pub(crate) struct MeshTriangle {
    pub(crate) tri: TriangleSetup,
    pub(crate) vertices: [MeshVertex; 3],
    /// Clamped vertex colours.
    pub(crate) colours: [[f32; 4]; 3],
    pub(crate) inv_area: f32,
}

impl MeshTriangle {
    pub(crate) fn new(
        origin: (f32, f32),
        vertices: &[MeshVertex],
        index: [u32; 3],
        clip: [i32; 4],
    ) -> Option<Self> {
        let (Some(&v0), Some(&v1), Some(&v2)) = (
            vertices.get(index[0] as usize),
            vertices.get(index[1] as usize),
            vertices.get(index[2] as usize),
        ) else {
            return None;
        };
        let local = |v: MeshVertex| (v.x - origin.0, v.y - origin.1);
        let tri = TriangleSetup::new(local(v0), local(v1), local(v2), clip)?;
        let vertices = if tri.swapped { [v0, v2, v1] } else { [v0, v1, v2] };
        let colours = vertices.map(|v| clamp_rgba_f32([v.r, v.g, v.b, v.a]));
        let inv_area = flush(1.0 / tri.area2);
        Some(Self {
            tri,
            vertices,
            colours,
            inv_area,
        })
    }

    /// Pixel `(px, py)`'s colour when it is inside.
    pub(crate) fn shade(&self, texture: Option<&RgbaImage>, px: i32, py: i32) -> Option<Colour> {
        let e = self.tri.inside(px, py)?;
        let b = e.map(|e| flush(e * self.inv_area));
        let mix = |k: [f32; 3]| {
            flush(flush(flush(b[0] * k[0]) + flush(b[1] * k[1])) + flush(b[2] * k[2]))
        };
        let [c0, c1, c2] = self.colours;
        let mut rgba: [f32; 4] = std::array::from_fn(|i| mix([c0[i], c1[i], c2[i]]));
        if let Some(tex) = texture {
            let [v0, v1, v2] = self.vertices;
            let u = mix([v0.u, v1.u, v2.u]);
            let v = mix([v0.v, v1.v, v2.v]);
            let sample = sample_bilinear(tex, u, v);
            for i in 0..4 {
                rgba[i] = flush(rgba[i] * sample[i]);
            }
        }
        Some(colour(rgba[0], rgba[1], rgba[2], rgba[3]))
    }
}

fn paint_mesh_triangle(canvas: &mut Canvas, texture: Option<&RgbaImage>, tri: &MeshTriangle) {
    let [x0, y0, x1, y1] = tri.tri.region;
    for py in y0..y1 {
        let row_off = py as usize * canvas.width;
        for px in x0..x1 {
            if let Some(pixel) = tri.shade(texture, px, py)
                && pixel.3 > 0
            {
                canvas.blend(row_off + px as usize, pixel, 255);
            }
        }
    }
}

fn paint_line(
    canvas: &mut Canvas,
    from: (i32, i32),
    to: (i32, i32),
    thickness: i32,
    colour: Colour,
    clip: [i32; 4],
) {
    let [cl, ct, cr, cb] = clip;
    let (mut lx, mut ly) = from;
    let (dx, dy) = ((to.0 - lx).abs(), -(to.1 - ly).abs());
    let (sx, sy) = ((to.0 - lx).signum(), (to.1 - ly).signum());
    let mut error = dx + dy;
    loop {
        if lx >= cl && lx < cr {
            let y0 = ly.max(ct);
            let y1 = (ly + thickness).min(cb);
            if y0 < y1 {
                canvas.rect(lx, y0, 1, y1 - y0, colour);
            }
        }
        if (lx, ly) == to {
            break;
        }
        let twice = 2 * error;
        if twice >= dy {
            error += dy;
            lx += sx;
        }
        if twice <= dx {
            error += dx;
            ly += sy;
        }
    }
}

fn paint_text(
    canvas: &mut Canvas,
    at: (i32, i32),
    s: &str,
    spec: TextSpec,
    c: Colour,
    clip: [i32; 4],
) {
    let [cl, ct, cr, cb] = clip;
    for place in glyph_places(at, s, &spec) {
        let [left, top, w, h] = place.rect;
        for row in (ct - top).max(0)..(cb - top).min(h) {
            let py = top + row;
            for col in (cl - left).max(0)..(cr - left).min(w) {
                let px = left + col;
                let coverage = u32::from(place.coverage(&spec, row, col));
                if coverage > 0 {
                    canvas.blend(py as usize * canvas.width + px as usize, c, coverage);
                }
            }
        }
    }
}

/// Where one glyph of a text lands, in the text's pixels.
pub(crate) struct GlyphPlace {
    /// `[left, top, width, height]`, width and height positive.
    pub(crate) rect: [i32; 4],
    pub(crate) glyph: font::Glyph,
}

impl GlyphPlace {
    /// Coverage at `(row, col)` of `rect`: the atlas texel, or for a scaled text the bilinear sample in `f64`.
    pub(crate) fn coverage(&self, spec: &TextSpec, row: i32, col: i32) -> u8 {
        let g = self.glyph;
        let width = spec.atlas.width as usize;
        if spec.factor == 1.0 {
            let texel = (i32::from(g.y) + row) as usize * width + (i32::from(g.x) + col) as usize;
            return spec.atlas.coverage[texel];
        }
        let source = |pixel: i32, length: u8| {
            let edge = usize::from(length - 1);
            let coord = ((f64::from(pixel) + 0.5) / spec.factor - 0.5).clamp(0.0, edge as f64);
            let low = coord as usize;
            (low, (low + 1).min(edge), coord.fract())
        };
        let (y0, y1, fy) = source(row, g.h);
        let row_at = |off: usize| (usize::from(g.y) + off) * width + usize::from(g.x);
        let (r0, r1) = (row_at(y0), row_at(y1));
        let (x0, x1, fx) = source(col, g.w);
        let sample = |r: usize| {
            let a = f64::from(spec.atlas.coverage[r + x0]);
            let b = f64::from(spec.atlas.coverage[r + x1]);
            a + (b - a) * fx
        };
        let (upper, lower) = (sample(r0), sample(r1));
        (upper + (lower - upper) * fy).round() as u8
    }
}

/// The glyphs of `s` drawn at `at` (the text box's top-left), in order; empty glyphs left out.
pub(crate) fn glyph_places(at: (i32, i32), s: &str, spec: &TextSpec) -> Vec<GlyphPlace> {
    let (x, y) = at;
    let baseline = y + spec.ascent;
    let mut places = Vec::new();
    if spec.factor == 1.0 {
        let mut pen_64 = x * 64;
        for ch in s.chars() {
            let g = spec.atlas.glyph(spec.font, ch);
            if g.w > 0 && g.h > 0 {
                let left = ((pen_64 + 32) >> 6) + i32::from(g.left);
                let top = baseline + i32::from(g.top);
                places.push(GlyphPlace {
                    rect: [left, top, i32::from(g.w), i32::from(g.h)],
                    glyph: g,
                });
            }
            pen_64 += g.advance_64;
        }
        return places;
    }

    let scaled = |v: f64| (v * spec.factor).round() as i32;
    let mut pen = 0.0_f64;
    for ch in s.chars() {
        let g = spec.atlas.glyph(spec.font, ch);
        if g.w > 0 && g.h > 0 {
            let gw = scaled(f64::from(g.w)).max(1);
            let gh = scaled(f64::from(g.h)).max(1);
            let left = x + scaled(pen + f64::from(g.left));
            let top = baseline + scaled(f64::from(g.top));
            places.push(GlyphPlace {
                rect: [left, top, gw, gh],
                glyph: g,
            });
        }
        pen += f64::from(g.advance_64) / 64.0;
    }
    places
}

// SAFETY: the overlay table is lent synchronously. Each operation has exclusive
// access until it returns, with no callbacks into any plugin from here.
unsafe fn list<'a>(ctx: usize) -> &'a mut List<'a> {
    unsafe { &mut *(ctx as *mut List<'a>) }
}

fn px(n: f32) -> i32 {
    if n.is_finite() {
        n.round().clamp(-32768., 32768.) as i32
    } else {
        0
    }
}

fn clamp_rgba_f32(rgba: [f32; 4]) -> [f32; 4] {
    rgba.map(|v| if v.is_finite() { flush(v.clamp(0.0, 1.0)) } else { 0.0 })
}

fn overdrive_tint(r: f32, g: f32, b: f32, a: f32) -> [f32; 4] {
    let rgb = |v: f32| if v.is_finite() { flush(v.clamp(0.0, 2.0)) } else { 0.0 };
    let alpha = if a.is_finite() { flush(a.clamp(0.0, 1.0)) } else { 0.0 };
    [rgb(r), rgb(g), rgb(b), alpha]
}

/// `v`, or 0 when it is nearer 0 than [`TINY_COORDINATE`].
fn coordinate(v: f32) -> f32 {
    if v.abs() < TINY_COORDINATE { 0.0 } else { v }
}

/// `v`, or +0 when it is nearer 0 than 2^-125.
///
/// A card may flush results below `f32::MIN_POSITIVE` (2^-126) to zero, before or after rounding, or keep them; the
/// CPU keeps them. Flushing every colour and texture-coordinate step at 2^-125 on both sides makes the choice
/// moot: a value below it is 0 either way, and a value at or above it is a normal number both round alike. Such
/// values are far below one 255th, so no colour drawn changes.
pub(crate) fn flush(v: f32) -> f32 {
    if v.abs() < FLUSH_BELOW { 0.0 } else { v }
}

const FLUSH_BELOW: f32 = f32::MIN_POSITIVE * 2.0; // 2^-125

fn colour(r: f32, g: f32, b: f32, a: f32) -> Colour {
    let part = |n: f32| {
        if n.is_finite() {
            (n.clamp(0., 1.) * 255.).round() as u8
        } else {
            0
        }
    };
    Colour(part(r), part(g), part(b), part(a))
}

unsafe extern "C" fn rect(
    ctx: usize,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
    radius: f32,
) {
    unsafe { list(ctx) }.rect(x, y, w, h, r, g, b, a, radius);
}

unsafe extern "C" fn outline(
    ctx: usize,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
    radius: f32,
    thickness: f32,
) {
    unsafe { list(ctx) }.outline(x, y, w, h, r, g, b, a, radius, thickness);
}

unsafe extern "C" fn line(
    ctx: usize,
    x: f32,
    y: f32,
    x2: f32,
    y2: f32,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
    thickness: f32,
) {
    unsafe { list(ctx) }.line(x, y, x2, y2, r, g, b, a, thickness);
}

fn is_display_only(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|ch| matches!(ch, ' ' | '+' | ',' | '-' | '.' | '0'..='9'))
}

fn text_spec(rows: u32, s: &str, raw_scale: f32) -> TextSpec {
    let scale = if raw_scale.is_finite() {
        raw_scale.clamp(0.25, MAX_TEXT_SCALE)
    } else {
        1.0
    };
    let base = font::atlas_for_rows(rows);
    let target_milli = f64::from(base.scale_milli) * f64::from(scale);
    let atlases = font::atlases();

    let (atlas, font, factor) = if scale >= 2.5 && is_display_only(s) {
        let chosen = if target_milli <= 3400.0 {
            &atlases[0]
        } else if target_milli <= 4800.0 && atlases.len() > 1 {
            &atlases[1]
        } else {
            atlases.last().unwrap()
        };
        let native_milli = f64::from(chosen.scale_milli) * 3.0;
        (chosen, Font::Display, target_milli / native_milli)
    } else {
        let font = if scale < 0.95 {
            Font::Label
        } else {
            Font::Value
        };
        let chosen = if target_milli <= 1050.0 {
            &atlases[0]
        } else if target_milli <= 1550.0 && atlases.len() > 1 {
            &atlases[1]
        } else {
            atlases.last().unwrap()
        };
        (chosen, font, target_milli / f64::from(chosen.scale_milli))
    };

    let (raw_ascent, raw_descent) = if font == Font::Display {
        let cap = -i32::from(atlas.glyph(Font::Display, '0').top);
        let comma = atlas.glyph(Font::Display, ',');
        let desc = (i32::from(comma.h) + i32::from(comma.top)).max(0);
        (cap, desc)
    } else {
        let cap =
            (-i32::from(atlas.glyph(font, 'H').top)).max(-i32::from(atlas.glyph(font, '[').top));
        let g = atlas.glyph(font, 'g');
        let desc = (i32::from(g.h) + i32::from(g.top)).max(0);
        (cap, desc)
    };

    let native = (factor - 1.0).abs() <= 0.02;
    let (ascent, descent) = if native {
        (raw_ascent.max(1), raw_descent)
    } else {
        (
            (f64::from(raw_ascent) * factor).round().max(1.0) as i32,
            (f64::from(raw_descent) * factor).round().max(0.0) as i32,
        )
    };
    TextSpec {
        atlas,
        font,
        factor: if native { 1.0 } else { factor },
        ascent,
        height: (ascent + descent).max(1),
    }
}

fn metrics(rows: u32, s: &str, scale: f32) -> (TextSpec, i32, i32) {
    let spec = text_spec(rows, s, scale);
    if s.is_empty() {
        return (spec, 0, spec.height);
    }
    let width = if spec.factor == 1.0 {
        let mut pen_64 = 0_i32;
        let mut right = 0_i32;
        for ch in s.chars() {
            let g = spec.atlas.glyph(spec.font, ch);
            if g.w > 0 {
                let pen_px = (pen_64 + 32) >> 6;
                right = right.max(pen_px + i32::from(g.left) + i32::from(g.w));
            }
            pen_64 += g.advance_64;
        }
        ((pen_64 + 32) >> 6).max(right).max(0)
    } else {
        let scaled = |v: f64| (v * spec.factor).round() as i32;
        let mut pen = 0.0_f64;
        let mut right = 0_i32;
        for ch in s.chars() {
            let g = spec.atlas.glyph(spec.font, ch);
            if g.w > 0 && g.h > 0 {
                let gw = scaled(f64::from(g.w)).max(1);
                let left = scaled(pen + f64::from(g.left));
                right = right.max(left + gw);
            }
            pen += f64::from(g.advance_64) / 64.0;
        }
        scaled(pen).max(right).max(0)
    };
    (spec, width, spec.height)
}

unsafe extern "C" fn measure(ctx: usize, value: Utf8, scale: f32, w: *mut f32, h: *mut f32) {
    let Some(s) = (unsafe { value.text(16384) }) else {
        return;
    };
    let (width, height) = unsafe { list(ctx) }.measure(s, scale);
    if let Some(w) = unsafe { w.as_mut() } {
        *w = width;
    }
    if let Some(h) = unsafe { h.as_mut() } {
        *h = height;
    }
}

unsafe extern "C" fn text(
    ctx: usize,
    x: f32,
    y: f32,
    value: Utf8,
    scale: f32,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
    align: i32,
) {
    let Some(s) = (unsafe { value.text(16384) }) else {
        return;
    };
    unsafe { list(ctx) }.text(x, y, s, scale, r, g, b, a, align);
}

unsafe extern "C" fn image(
    ctx: usize,
    path: Utf8,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
) -> i32 {
    let Some(path) = (unsafe { path.text(4096) }) else {
        return 0;
    };
    i32::from(unsafe { list(ctx) }.draw_image(path, x, y, w, h, r, g, b, a))
}

unsafe extern "C" fn push_clip(ctx: usize, x: f32, y: f32, w: f32, h: f32) {
    unsafe { list(ctx) }.push_clip(x, y, w, h);
}

unsafe extern "C" fn pop_clip(ctx: usize) {
    unsafe { list(ctx) }.pop_clip();
}

unsafe extern "C" fn canvas_create(ctx: usize, width: u32, height: u32) -> u32 {
    unsafe { list(ctx) }.canvas_create(width, height)
}

unsafe extern "C" fn canvas_update(
    ctx: usize,
    id: u32,
    rgba: *const u8,
    byte_len: usize,
    stride_bytes: u32,
) -> i32 {
    i32::from(unsafe { list(ctx).canvas_update(id, rgba, byte_len, stride_bytes) })
}

unsafe extern "C" fn canvas_draw(
    ctx: usize,
    id: u32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
) -> i32 {
    i32::from(unsafe { list(ctx) }.canvas_draw(id, x, y, w, h, r, g, b, a))
}

unsafe extern "C" fn canvas_destroy(ctx: usize, id: u32) {
    unsafe { list(ctx) }.canvas_destroy(id);
}

unsafe extern "C" fn image_add(
    ctx: usize,
    path: Utf8,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
) -> i32 {
    let Some(path) = (unsafe { path.text(4096) }) else {
        return 0;
    };
    i32::from(unsafe { list(ctx) }.draw_image_add(path, x, y, w, h, r, g, b, a))
}

unsafe extern "C" fn image_release(ctx: usize, path: Utf8) -> i32 {
    let Some(path) = (unsafe { path.text(4096) }) else {
        return 0;
    };
    i32::from(unsafe { list(ctx) }.release_image(path))
}

unsafe extern "C" fn image_load_memory(
    ctx: usize,
    key: u64,
    bytes: *const u8,
    len: usize,
    out_w: *mut u32,
    out_h: *mut u32,
) -> i32 {
    if bytes.is_null() || len == 0 || len > (16 << 20) {
        return 0;
    }
    let slice = unsafe { std::slice::from_raw_parts(bytes, len) };
    let Some((w, h)) = unsafe { list(ctx) }.load_image_memory(key, slice) else {
        return 0;
    };
    if !out_w.is_null() {
        unsafe { out_w.write(w) };
    }
    if !out_h.is_null() {
        unsafe { out_h.write(h) };
    }
    1
}

unsafe extern "C" fn image_draw_memory(
    ctx: usize,
    key: u64,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
    additive: i32,
) -> i32 {
    let list = unsafe { list(ctx) };
    let ok = if additive != 0 {
        list.draw_memory_image_add(key, x, y, w, h, r, g, b, a)
    } else {
        list.draw_memory_image(key, x, y, w, h, r, g, b, a)
    };
    i32::from(ok)
}

unsafe extern "C" fn image_release_memory(ctx: usize, key: u64) -> i32 {
    i32::from(unsafe { list(ctx) }.release_image_memory(key))
}

unsafe extern "C" fn canvas_update_rect(
    ctx: usize,
    id: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    rgba: *const u8,
    byte_len: usize,
    stride_bytes: u32,
) -> i32 {
    if rgba.is_null() || byte_len == 0 || byte_len > MAX_CANVAS_BYTES {
        return 0;
    }
    let slice = unsafe { std::slice::from_raw_parts(rgba, byte_len) };
    i32::from(unsafe { list(ctx) }.canvas_update_rect(id, x, y, w, h, slice, stride_bytes))
}

unsafe extern "C" fn canvas_draw_add(
    ctx: usize,
    id: u32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
) -> i32 {
    i32::from(unsafe { list(ctx) }.canvas_draw_add(id, x, y, w, h, r, g, b, a))
}

unsafe extern "C" fn circle(
    ctx: usize,
    cx: f32,
    cy: f32,
    radius: f32,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
    thickness: f32,
) {
    unsafe { list(ctx) }.circle(cx, cy, radius, [r, g, b, a], thickness);
}

unsafe extern "C" fn triangle(
    ctx: usize,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
) {
    unsafe { list(ctx) }.triangle((x0, y0), (x1, y1), (x2, y2), [r, g, b, a]);
}

unsafe extern "C" fn rect_gradient(
    ctx: usize,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    corners: *const [f32; 4],
) {
    if corners.is_null() {
        return;
    }
    let [tl, tr, br, bl] = unsafe { corners.cast::<[[f32; 4]; 4]>().read() };
    unsafe { list(ctx) }.rect_gradient(x, y, w, h, tl, tr, br, bl);
}

unsafe extern "C" fn draw_mesh(
    ctx: usize,
    canvas_id: u32,
    vertices: *const MeshVertex,
    vertex_count: usize,
    indices: *const u32,
    index_count: usize,
) {
    if vertices.is_null()
        || indices.is_null()
        || vertex_count == 0
        || index_count < 3
        || vertex_count > MAX_MESH_VERTICES
        || index_count > MAX_MESH_INDICES
    {
        return;
    }
    let verts = unsafe { std::slice::from_raw_parts(vertices, vertex_count) };
    let idxs = unsafe { std::slice::from_raw_parts(indices, index_count) };
    unsafe { list(ctx) }.draw_mesh(canvas_id, verts, idxs);
}

pub struct ModFrame {
    pub origin: (u32, u32),
    pub size: (u32, u32),
    pub pixels: Vec<[u8; 4]>,
}

impl ModCanvas {
    /// Runs `draw` and paints what it drew on the CPU.
    pub fn render(&mut self, output: (u32, u32), draw: impl FnOnce(&Overlay)) -> Option<ModFrame> {
        self.collect(output, draw).rasterize()
    }

    /// Runs `draw` and keeps what it drew, to be painted on the CPU ([`DrawList::rasterize`]) or the card.
    pub fn collect(&mut self, output: (u32, u32), draw: impl FnOnce(&Overlay)) -> DrawList {
        let (w, h) = output;
        let mut list = List::new(output, self);
        draw(&Overlay {
            size: size_of::<Overlay>() as u32,
            ctx: std::ptr::from_mut(&mut list) as usize,
            width: w as f32,
            height: h as f32,
            rect,
            outline,
            line,
            text,
            measure,
            image,
            push_clip,
            pop_clip,
            canvas_create,
            canvas_update,
            canvas_draw,
            canvas_destroy,
            image_add,
            image_release,
            image_load_memory,
            image_draw_memory,
            image_release_memory,
            canvas_update_rect,
            canvas_draw_add,
            circle,
            triangle,
            rect_gradient,
            draw_mesh,
        });
        list.finish()
    }
}
