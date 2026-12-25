//! ABI v1.2 `draw2d` table: primitives a mod records from its tick or fibers, published when the
//! tick ends and drawn on the following overlay frames until the next tick replaces them.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use pengvin_mod::overlay::{Overlay, Utf8};
use pengvin_mod::retained::{
    Coordinates, Drawing, JpegRead, MAX_PATH_BYTES, MAX_TEXTURES, dimensions, file_dimensions,
};

const MAX_TEXT_SCALE: f32 = 16.0;
const MAX_MEMORY_TEXTURE_BYTES: usize = 16 << 20;
const MAX_PENDING_EVICTIONS: usize = 1024;
/// The overlay's in-memory image cache is shared with mods that pick their own keys.
const MEMORY_KEY_TAG: u64 = 0xD2D0 << 48;

static NEXT_MEMORY_KEY: AtomicU64 = AtomicU64::new(0);

fn client<'a>(ctx: usize) -> Option<&'a Client> {
    // SAFETY: `ctx` is the pinned `ModContext` this table was built for.
    unsafe { super::mod_ctx(ctx) }.map(|c| &c.draw2d)
}

pub(super) unsafe extern "C" fn rect_ffi(ctx: usize, x: f32, y: f32, w: f32, h: f32, rgba: u32) {
    if let Some(c) = client(ctx) {
        c.drawing.rect(x, y, w, h, rgba);
    }
}

pub(super) unsafe extern "C" fn line_ffi(
    ctx: usize,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    thickness: f32,
    rgba: u32,
) {
    if let Some(c) = client(ctx) {
        c.drawing.line(x0, y0, x1, y1, thickness, rgba);
    }
}

pub(super) unsafe extern "C" fn circle_ffi(ctx: usize, cx: f32, cy: f32, radius: f32, rgba: u32) {
    if let Some(c) = client(ctx) {
        c.drawing.circle(cx, cy, radius, rgba);
    }
}

pub(super) unsafe extern "C" fn text_ffi(
    ctx: usize,
    text: Utf8,
    x: f32,
    y: f32,
    scale: f32,
    rgba: u32,
    align: i32,
) {
    // SAFETY: the mod keeps `text` readable for the call.
    if let Some(c) = client(ctx)
        && let Some(text) = unsafe { text.text(64 << 10) }
        && scale.is_finite()
    {
        c.drawing
            .text(text, x, y, scale.min(MAX_TEXT_SCALE), rgba, align);
    }
}

pub(super) unsafe extern "C" fn create_texture_ffi(ctx: usize, path: Utf8) -> i32 {
    // SAFETY: as in `text_ffi`.
    match (client(ctx), unsafe { path.text(MAX_PATH_BYTES) }) {
        (Some(c), Some(path)) => c.create_texture(path),
        _ => -1,
    }
}

pub(super) unsafe extern "C" fn create_texture_memory_ffi(
    ctx: usize,
    data: *const u8,
    len: usize,
) -> i32 {
    let Some(c) = client(ctx) else {
        return -1;
    };
    if data.is_null() || len == 0 || len > MAX_MEMORY_TEXTURE_BYTES {
        return -1;
    }
    // SAFETY: the mod keeps `len` bytes at `data` readable for the call.
    c.create_texture_memory(unsafe { std::slice::from_raw_parts(data, len) })
}

pub(super) unsafe extern "C" fn release_texture_ffi(ctx: usize, id: i32) -> bool {
    client(ctx).is_some_and(|c| c.release_texture(id))
}

pub(super) unsafe extern "C" fn draw_image_ffi(
    ctx: usize,
    id: i32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    alpha: f32,
) {
    if let Some(c) = client(ctx) {
        c.drawing.draw_image(id, x, y, w, h, alpha);
    }
}

pub(super) unsafe extern "C" fn draw_image_add_ffi(
    ctx: usize,
    id: i32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    rgba: u32,
) {
    if let Some(c) = client(ctx) {
        c.drawing.draw_image_add(id, x, y, w, h, rgba);
    }
}

#[derive(Clone)]
enum Source {
    File(Arc<str>),
    Memory { key: u64, bytes: Arc<[u8]> },
}

#[derive(Clone)]
struct Texture {
    source: Source,
    width: u32,
    height: u32,
}

enum Eviction {
    File(Arc<str>),
    Memory(u64),
}

#[derive(Default)]
struct Textures {
    slots: Vec<Option<Texture>>,
    by_path: HashMap<PathBuf, i32>,
    by_hash: HashMap<[u8; 32], i32>,
    live: usize,
    evictions: Vec<Eviction>,
}

impl Textures {
    fn insert(&mut self, texture: Texture) -> Option<i32> {
        if self.live >= MAX_TEXTURES {
            return None;
        }
        let idx = self
            .slots
            .iter()
            .position(Option::is_none)
            .unwrap_or_else(|| {
                self.slots.push(None);
                self.slots.len() - 1
            });
        self.slots[idx] = Some(texture);
        self.live += 1;
        Some(idx as i32 + 1)
    }

    fn get(&self, id: i32) -> Option<&Texture> {
        self.slots
            .get(usize::try_from(id.checked_sub(1)?).ok()?)?
            .as_ref()
    }

    fn remove(&mut self, id: i32) -> bool {
        let idx = id.checked_sub(1).and_then(|v| usize::try_from(v).ok());
        let Some(texture) = idx
            .and_then(|i| self.slots.get_mut(i))
            .and_then(Option::take)
        else {
            return false;
        };
        self.live -= 1;
        let eviction = match texture.source {
            Source::File(path) => {
                self.by_path.retain(|_, &mut v| v != id);
                Eviction::File(path)
            }
            Source::Memory { key, .. } => {
                self.by_hash.retain(|_, &mut v| v != id);
                Eviction::Memory(key)
            }
        };
        if self.evictions.len() < MAX_PENDING_EVICTIONS {
            self.evictions.push(eviction);
        }
        true
    }
}

/// One mod's recorded primitives and textures.
pub(super) struct Client {
    mod_dir: PathBuf,
    data_dir: PathBuf,
    normalized: AtomicBool,
    pub(super) drawing: Drawing,
    textures: Mutex<Textures>,
}

impl Client {
    /// Texture paths resolve against `mod_dir` and must stay inside it or `data_dir`.
    pub(super) fn new(mod_dir: PathBuf, data_dir: PathBuf) -> Self {
        Self {
            mod_dir,
            data_dir,
            normalized: AtomicBool::new(false),
            drawing: Drawing::new(),
            textures: Mutex::default(),
        }
    }

    /// Switches coordinates to ABI 2.x normalized view fractions (`0..1`) instead of output pixels.
    pub(super) fn set_normalized(&self, on: bool) {
        self.normalized.store(on, Ordering::Release);
    }

    fn textures(&self) -> MutexGuard<'_, Textures> {
        self.textures.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn has_content(&self) -> bool {
        self.drawing.has_content()
    }

    /// Drops the lists and every texture; the overlay forgets them on its next frame.
    pub(super) fn close(&self) {
        self.drawing.clear();
        let mut tex = self.textures();
        for id in 1..=tex.slots.len() as i32 {
            tex.remove(id);
        }
    }

    fn create_texture(&self, raw: &str) -> i32 {
        let own = super::own_path(&self.mod_dir, &self.data_dir, raw);
        let Some(canonical) = own.filter(|path| path.is_file()) else {
            return -1;
        };
        let Some(path) = canonical.to_str().map(Arc::<str>::from) else {
            return -1;
        };
        if let Some(&id) = self.textures().by_path.get(&canonical) {
            return id;
        }
        let Some((width, height)) = file_dimensions(&canonical, JpegRead::Dimensions) else {
            return -1;
        };
        let mut tex = self.textures();
        if let Some(&id) = tex.by_path.get(&canonical) {
            return id;
        }
        let Some(id) = tex.insert(Texture {
            source: Source::File(path),
            width,
            height,
        }) else {
            return -1;
        };
        tex.by_path.insert(canonical, id);
        id
    }

    fn create_texture_memory(&self, bytes: &[u8]) -> i32 {
        let Some((width, height)) = dimensions(bytes) else {
            return -1;
        };
        let hash = *blake3::hash(bytes).as_bytes();
        let mut tex = self.textures();
        if let Some(&id) = tex.by_hash.get(&hash) {
            return id;
        }
        let key =
            MEMORY_KEY_TAG | (NEXT_MEMORY_KEY.fetch_add(1, Ordering::Relaxed) & !(0xFFFF << 48));
        let source = Source::Memory {
            key,
            bytes: Arc::from(bytes),
        };
        let Some(id) = tex.insert(Texture {
            source,
            width,
            height,
        }) else {
            return -1;
        };
        tex.by_hash.insert(hash, id);
        id
    }

    fn release_texture(&self, id: i32) -> bool {
        self.textures().remove(id)
    }

    /// Draws the committed list onto `surface`, after evicting released textures from its cache.
    pub(super) fn render(&self, surface: &Overlay) {
        let evictions = std::mem::take(&mut self.textures().evictions);
        for eviction in evictions {
            match eviction {
                Eviction::File(path) => surface.image_release(&path),
                Eviction::Memory(key) => surface.image_release_memory(key),
            };
        }
        let coords = if self.normalized.load(Ordering::Acquire) {
            Coordinates::Viewport
        } else {
            Coordinates::Pixels
        };
        self.drawing
            .render(surface, coords, |id, [x, y, w, h], tint, additive| {
                let Some(texture) = self.textures().get(id).cloned() else {
                    return;
                };
                let h = if h > 0.0 {
                    h
                } else {
                    w * texture.height as f32 / texture.width as f32
                };
                draw_texture(surface, &texture.source, [x, y, w, h], tint, additive);
            });
    }
}

fn draw_texture(
    surface: &Overlay,
    source: &Source,
    [x, y, w, h]: [f32; 4],
    tint: [f32; 4],
    additive: bool,
) {
    match source {
        Source::File(path) if additive => {
            surface.image_add(path, x, y, w, h, tint);
        }
        Source::File(path) => {
            surface.image(path, x, y, w, h, tint);
        }
        Source::Memory { key, bytes } => {
            // The overlay's cache may have dropped it; decode again and retry once.
            if !surface.image_draw_memory(*key, x, y, w, h, tint, additive)
                && surface.image_load_memory(*key, bytes).is_some()
            {
                surface.image_draw_memory(*key, x, y, w, h, tint, additive);
            }
        }
    }
}
