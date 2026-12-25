//! Pictures mods lay over the title's own RGBA8 textures, by size: copied in where the title's
//! barrier takes the texture out of being drawn or copied into (`CommandList::lay_over`).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use crate::resource::ResourceDesc;

/// DXGI R8G8B8A8: typeless, UNORM and UNORM_SRGB.
const RGBA8: [u32; 3] = [27, 28, 29];

#[derive(Clone)]
pub(crate) struct Layer {
    owner: usize,
    width: u32,
    height: u32,
    /// The texels of `boxes`, one box after the other.
    texels: Arc<[u8]>,
    boxes: Arc<[[u32; 4]]>,
    laid: Arc<AtomicU64>,
}

impl Layer {
    fn is(&self, owner: usize, width: u32, height: u32) -> bool {
        (self.owner, self.width, self.height) == (owner, width, height)
    }

    pub(crate) fn upload_bytes(&self) -> usize {
        self.texels.len()
    }

    /// Fills `upload`; gives each box with the offset and length of its texels there.
    pub(crate) fn pack(&self, upload: &mut [u8]) -> impl Iterator<Item = ([u32; 4], usize, usize)> {
        upload.copy_from_slice(&self.texels);
        self.boxes.iter().scan(0, |at, &b| {
            let (offset, size) = (*at, box_bytes(b));
            *at += size;
            Some((b, offset, size))
        })
    }

    pub(crate) fn count(&self) {
        if self.laid.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::info!(width = self.width, height = self.height, "a mod's picture is on the title's texture");
        }
    }
}

static ANY: AtomicBool = AtomicBool::new(false);
static LAYERS: RwLock<Vec<Layer>> = RwLock::new(Vec::new());

fn box_bytes([left, top, right, bottom]: [u32; 4]) -> usize {
    (right - left) as usize * (bottom - top) as usize * 4
}

fn edit<R>(change: impl FnOnce(&mut Vec<Layer>) -> R) -> R {
    let mut layers = LAYERS.write().unwrap_or_else(|e| e.into_inner());
    let out = change(&mut layers);
    ANY.store(!layers.is_empty(), Ordering::Release);
    out
}

/// Whether the title's barriers are worth a look.
#[inline]
pub(crate) fn any() -> bool {
    ANY.load(Ordering::Acquire)
}

/// The layers for a texture of this shape.
pub(crate) fn over(desc: &ResourceDesc) -> Vec<Layer> {
    if desc.dimension != 3 || desc.sample_count > 1 || !RGBA8.contains(&desc.format) {
        return Vec::new();
    }
    let layers = LAYERS.read().unwrap_or_else(|e| e.into_inner());
    layers.iter().filter(|l| (u64::from(l.width), l.height) == (desc.width, desc.height)).cloned().collect()
}

/// `owner`'s picture (`width * height` RGBA8 texels) for textures of that size, in place of its
/// last one; `boxes` are the parts laid and lie within it.
pub fn set(owner: usize, width: u32, height: u32, rgba: Vec<u8>, boxes: Vec<[u32; 4]>) -> bool {
    let pitch = width as usize * 4;
    let mut texels = Vec::with_capacity(boxes.iter().copied().map(box_bytes).sum());
    for &[left, top, right, bottom] in &boxes {
        for y in top as usize..bottom as usize {
            let Some(row) = rgba.get(y * pitch + left as usize * 4..y * pitch + right as usize * 4) else {
                return false;
            };
            texels.extend_from_slice(row);
        }
    }
    edit(|layers| {
        let at = layers.iter().position(|l| l.is(owner, width, height));
        let laid = at.map(|i| Arc::clone(&layers[i].laid)).unwrap_or_default();
        let layer = Layer { owner, width, height, texels: texels.into(), boxes: boxes.into(), laid };
        match at {
            Some(i) => layers[i] = layer,
            None => layers.push(layer),
        }
    });
    true
}

pub fn clear(owner: usize, width: u32, height: u32) -> bool {
    edit(|layers| {
        let before = layers.len();
        layers.retain(|l| !l.is(owner, width, height));
        layers.len() != before
    })
}

pub fn clear_owner(owner: usize) {
    edit(|layers| layers.retain(|l| l.owner != owner));
}

/// How often `owner`'s picture of that size was laid since it was first set.
pub fn laid(owner: usize, width: u32, height: u32) -> u64 {
    let layers = LAYERS.read().unwrap_or_else(|e| e.into_inner());
    layers.iter().find(|l| l.is(owner, width, height)).map_or(0, |l| l.laid.load(Ordering::Relaxed))
}
