use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed},
};
use std::sync::{Arc, OnceLock};
use pengvin_probe::{Condvar, Mutex};

pub mod pieces;
pub mod readback;
pub mod send;
mod staged;
mod staging;

pub use staged::Staged;
pub use staging::Stats as StagingStats;

use crate::d3d12x::streamed_textures::{Op, Streamed};
use crate::d3d12x::textures::ImageViewKey;
use crate::vk::VkError;
use crate::vk::context::VkContext;
use crate::vk::ffi::*;
use crate::vk::image::{NativeImage, NativeImageDesc, dxgi_format_info};
use crate::vk::retile::{writes_directly, writes_staged};
use crate::vk::texture_heap::{HeapImage, MoveTo, TextureHeap};

pub type Model = Streamed<HostTexture, Staged, Option<Box<super::streamed::Shaped>>>;
pub type HostOp = Op<HostTexture, Staged>;

pub struct HostTextures {
    ctx: &'static VkContext,
    heap: TextureHeap,
    staging: staging::Pool<staging::VkBacking>,
    retire: Box<dyn Fn(Retiring) + Send + Sync>,
    title_lanes: bool,
    counts: [AtomicU64; COUNTS],
    ids: AtomicU64,
    shows: Mutex<()>,
    show_moved: Condvar,
    next_show: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub made: u64,
    pub destroyed: u64,
    pub staged: u64,
    pub staged_bytes: u64,
    pub staged_live: u64,
    pub unstaged: u64,
    pub uploads: u64,
    pub retiles: u64,
    pub copies: u64,
    pub regions: u64,
    pub shows: u64,
    pub not_recorded: u64,
    pub unshown: u64,
    pub reads: u64,
    pub read_bytes: u64,
    pub read_waits: u64,
    pub texture_bytes: u64,
    pub retiring_bytes: u64,
    pub staged_live_bytes: u64,
    pub refused: u64,
}

const COUNTS: usize = 20;
const MADE: usize = 0;
const DESTROYED: usize = 1;
const UPLOADS_STAGED: usize = 2;
const STAGED_BYTES: usize = 3;
const STAGED_LIVE: usize = 4;
const UPLOADS: usize = 5;
const RETILES: usize = 6;
const COPIES: usize = 7;
const REGIONS: usize = 8;
const SHOWS: usize = 9;
const NOT_RECORDED: usize = 10;
const READS: usize = 11;
const READ_BYTES: usize = 12;
const READ_WAITS: usize = 13;
const UNSTAGED: usize = 14;
const UNSHOWN: usize = 15;
const TEXTURE_BYTES: usize = 16;
const RETIRING_BYTES: usize = 17;
const STAGED_LIVE_BYTES: usize = 18;
const REFUSED: usize = 19;

struct Placed {
    image: NativeImage,
    heap_image: HeapImage,
}

pub struct HostTexture {
    owner: Arc<HostTextures>,
    desc: NativeImageDesc,
    placed: OnceLock<Option<Placed>>,
    first: u32,
    id: u64,
    born: u64,
    inited: AtomicBool,
    shown: AtomicU8,
    unwritten: AtomicU8,
    ready: Mutex<Ready>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PreparedView {
    pub view: VkImageView,
    pub words: Option<[u32; 8]>,
}

#[derive(Default)]
struct Ready {
    views: Vec<(ImageViewKey, PreparedView)>,
    begun: bool,
    closed: bool,
}

const WRITTEN: u8 = 0;
/// Left out of a recording not yet said submitted. Set at the recording, under `clocks.prologue`, so
/// a later recording leaves the texture's show out too, even when it is said submitted first (two
/// threads' prologues: each is said submitted after letting the lock go). Back to [`WRITTEN`] if
/// the recording is let go unsubmitted (its ops recorded again), which happens under the same lock
/// hold, before any other recording; [`UNWRITTEN`] once it is said submitted.
const RECORDED_UNWRITTEN: u8 = 1;
const UNWRITTEN: u8 = 2;

/// A reader of the texture's levels ([`readback`]) waits only while its show is
/// [`Shown::Recorded`], which ends promptly (the recording is submitted or let go): from
/// [`Shown::Submitted`] on it waits for the lanes' points itself, so it never waits for the show to
/// be made (which a device lost would never do).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Shown {
    No,
    Recorded,
    Submitted,
    Made,
}

pub struct Retiring {
    owner: Arc<HostTextures>,
    placed: Option<Placed>,
    #[cfg(test)]
    id: u64,
}

impl HostTextures {
    #[cfg(test)]
    pub fn new(
        ctx: &'static VkContext,
        retire: impl Fn(Retiring) + Send + Sync + 'static,
    ) -> Arc<Self> {
        Self::made(ctx, Box::new(retire), false)
    }

    fn made(
        ctx: &'static VkContext,
        retire: Box<dyn Fn(Retiring) + Send + Sync>,
        title_lanes: bool,
    ) -> Arc<Self> {
        Arc::new(Self {
            ctx,
            heap: TextureHeap::new(ctx),
            staging: staging::Pool::new(staging::VkBacking(ctx)),
            retire,
            title_lanes,
            counts: std::array::from_fn(|_| AtomicU64::new(0)),
            ids: AtomicU64::new(0),
            shows: Mutex::new(()),
            show_moved: Condvar::new(),
            next_show: AtomicU64::new(0),
        })
    }

    pub fn after_submissions(ctx: &'static VkContext) -> Arc<Self> {
        Self::made(ctx, Box::new(super::sync::retire_submitted), true)
    }

    pub fn create(
        self: &Arc<Self>,
        full: &NativeImageDesc,
        first: u32,
    ) -> Result<Arc<HostTexture>, VkError> {
        let desc = shifted(full, first).ok_or_else(|| {
            VkError::InvalidArgument(format!(
                "a change from level {first} of a texture of {} levels",
                full.mip_levels
            ))
        })?;
        let info = dxgi_format_info(desc.dxgi_format).ok_or_else(|| {
            VkError::InvalidArgument(format!("unsupported DXGI format {}", desc.dxgi_format))
        })?;
        if !writes_staged(&info) {
            return Err(neither(&desc));
        }
        let id = self.ids.fetch_add(1, Relaxed);
        Ok(Arc::new(HostTexture {
            owner: self.clone(),
            desc,
            placed: OnceLock::new(),
            first,
            id,
            born: id,
            inited: AtomicBool::new(false),
            shown: AtomicU8::new(Shown::No as u8),
            unwritten: AtomicU8::new(WRITTEN),
            ready: Mutex::new(Ready::default()),
        }))
    }

    pub fn moved(self: &Arc<Self>, from: &HostTexture, to: MoveTo) -> Result<Arc<HostTexture>, VkError> {
        let placed = self.place(from.desc, Some(to))?;
        Ok(Arc::new(HostTexture {
            owner: self.clone(),
            desc: from.desc,
            placed: OnceLock::from(Some(placed)),
            first: from.first,
            id: self.ids.fetch_add(1, Relaxed),
            born: from.born,
            inited: AtomicBool::new(false),
            shown: AtomicU8::new(Shown::No as u8),
            unwritten: AtomicU8::new(WRITTEN),
            ready: Mutex::new(Ready::default()),
        }))
    }

    fn destroy_view(&self, view: VkImageView) {
        crate::d3d12x::descriptors::indexed::heap::unviewed(view);
        unsafe { (self.ctx.dev.destroy_image_view)(self.ctx.device, view, std::ptr::null()) };
    }

    fn place(&self, desc: NativeImageDesc, to: Option<MoveTo>) -> Result<Placed, VkError> {
        let made = NativeImage::create_in_heap(self.ctx, desc, &self.heap, to).and_then(
            |(mut image, heap_image)| {
                if writes_directly(&image) || writes_staged(&image.format_info) {
                    return Ok(Placed { image, heap_image });
                }
                image.image = VK_NULL_HANDLE;
                drop(image);
                self.heap.destroy(heap_image);
                Err(neither(&desc))
            },
        );
        match made {
            Ok(placed) => {
                self.count(MADE, 1);
                self.count(TEXTURE_BYTES, placed.heap_image.requirements.size);
                Ok(placed)
            }
            Err(why) => {
                if to.is_none() {
                    self.count(REFUSED, 1);
                    tracing::debug!(%why, "streamed: the card refused a texture");
                }
                Err(why)
            }
        }
    }

    pub fn heap(&self) -> &TextureHeap {
        &self.heap
    }

    pub fn ctx(&self) -> &'static VkContext {
        self.ctx
    }

    pub fn stage_ahead(&self) {
        self.staging.make_ahead();
    }

    pub fn staging(&self) -> StagingStats {
        self.staging.stats()
    }

    pub fn counts(&self) -> Counts {
        let c = |i: usize| self.counts[i].load(Relaxed);
        Counts {
            made: c(MADE),
            destroyed: c(DESTROYED),
            staged: c(UPLOADS_STAGED),
            staged_bytes: c(STAGED_BYTES),
            staged_live: c(STAGED_LIVE),
            unstaged: c(UNSTAGED),
            uploads: c(UPLOADS),
            retiles: c(RETILES),
            copies: c(COPIES),
            regions: c(REGIONS),
            shows: c(SHOWS),
            not_recorded: c(NOT_RECORDED),
            unshown: c(UNSHOWN),
            reads: c(READS),
            read_bytes: c(READ_BYTES),
            read_waits: c(READ_WAITS),
            texture_bytes: c(TEXTURE_BYTES),
            retiring_bytes: c(RETIRING_BYTES),
            staged_live_bytes: c(STAGED_LIVE_BYTES),
            refused: c(REFUSED),
        }
    }

    fn count(&self, what: usize, n: u64) {
        self.counts[what].fetch_add(n, Relaxed);
    }

    fn uncount(&self, what: usize, n: u64) {
        self.counts[what].fetch_sub(n, Relaxed);
    }

    /// Where `texture`'s show is, once it is not [`Shown::Recorded`]: a show recorded is waited
    /// for, until the command buffer it is in is said submitted or let go (not until the show is
    /// made). The thread that holds that [`send::Recorded`] must not ask: it would wait for itself.
    pub fn wait_shown(&self, texture: &HostTexture) -> Shown {
        let mut shows = self.shows.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match texture.shown() {
                Shown::Recorded => {
                    shows = self
                        .show_moved
                        .wait(shows)
                        .unwrap_or_else(|e| e.into_inner());
                }
                shown => return shown,
            }
        }
    }

    pub(crate) fn move_shows<'a>(
        &self,
        textures: impl IntoIterator<Item = &'a HostTexture>,
        from: Shown,
        to: Shown,
    ) {
        for t in textures {
            let _ = t
                .shown
                .compare_exchange(from as u8, to as u8, AcqRel, Relaxed);
        }
        // Taken between the moves and the call, so a waiter that saw the show recorded is waiting
        // by then.
        drop(self.shows.lock().unwrap_or_else(|e| e.into_inner()));
        self.show_moved.notify_all();
    }
}

fn neither(desc: &NativeImageDesc) -> VkError {
    VkError::Unsupported(format!(
        "DXGI format {} ({}): the retiler writes it neither itself nor through a staging image",
        desc.dxgi_format,
        if desc.image_type == VK_IMAGE_TYPE_3D {
            "a volume"
        } else {
            "2D"
        },
    ))
}

fn shifted(full: &NativeImageDesc, first: u32) -> Option<NativeImageDesc> {
    let levels = full.mip_levels.max(1);
    (first < levels).then(|| NativeImageDesc {
        width: (full.width >> first).max(1),
        height: (full.height >> first).max(1),
        depth: if full.image_type == VK_IMAGE_TYPE_3D {
            (full.depth >> first).max(1)
        } else {
            full.depth
        },
        mip_levels: levels - first,
        ..*full
    })
}

impl HostTexture {
    pub fn image(&self) -> Option<&NativeImage> {
        self.placed
            .get_or_init(|| self.owner.place(self.desc, None).ok())
            .as_ref()
            .map(|placed| &placed.image)
    }

    pub fn placed(&self) -> bool {
        self.placed.get().is_some()
    }

    pub fn desc(&self) -> &NativeImageDesc {
        &self.desc
    }

    pub fn first(&self) -> u32 {
        self.first
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn born(&self) -> u64 {
        self.born
    }

    pub fn bytes(&self) -> u64 {
        self.placed
            .get()
            .and_then(Option::as_ref)
            .map_or(0, |p| p.heap_image.requirements.size)
    }

    pub fn fits_by(&self) -> (u64, u32) {
        self.placed
            .get()
            .and_then(Option::as_ref)
            .map_or((0, 0), |p| (p.heap_image.requirements.alignment, p.heap_image.requirements.memoryTypeBits))
    }

    pub fn spilled(&self) -> bool {
        self.placed
            .get()
            .and_then(Option::as_ref)
            .is_some_and(|p| p.heap_image.spilled)
    }

    pub fn block(&self) -> Option<usize> {
        self.placed.get().and_then(Option::as_ref).and_then(|p| p.heap_image.block())
    }

    pub fn settled(&self) -> bool {
        self.shown() == Shown::Made && !self.left_out() && self.bytes() != 0
    }

    pub fn shown(&self) -> Shown {
        // Acquire: a show said submitted after its submission is seen after it.
        match self.shown.load(Acquire) {
            0 => Shown::No,
            1 => Shown::Recorded,
            2 => Shown::Submitted,
            _ => Shown::Made,
        }
    }

    pub(crate) fn take_init(&self) -> bool {
        !self.inited.swap(true, Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn has_layout(&self) -> bool {
        self.inited.load(Relaxed)
    }

    pub(crate) fn forget_init(&self) {
        self.inited.store(false, Relaxed);
    }

    pub(crate) fn unwritten(&self) -> bool {
        self.unwritten.load(Relaxed) == UNWRITTEN
    }

    pub(crate) fn left_out(&self) -> bool {
        self.unwritten.load(Relaxed) != WRITTEN
    }

    pub(crate) fn take_unwritten(&self) -> bool {
        self.unwritten
            .compare_exchange(WRITTEN, RECORDED_UNWRITTEN, Relaxed, Relaxed)
            .is_ok()
    }

    pub(crate) fn mark_unwritten(&self) {
        self.unwritten.store(UNWRITTEN, Relaxed);
    }

    pub(crate) fn forget_unwritten(&self) {
        let _ = self
            .unwritten
            .compare_exchange(RECORDED_UNWRITTEN, WRITTEN, Relaxed, Relaxed);
    }

    fn ready(&self) -> pengvin_probe::MutexGuard<'_, Ready> {
        self.ready.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn make_ready(
        &self,
        keys: &[ImageViewKey],
        make: impl Fn(&NativeImage, &ImageViewKey) -> Option<PreparedView>,
    ) {
        if keys.is_empty() {
            return;
        }
        {
            let mut ready = self.ready();
            if ready.begun || ready.closed {
                return;
            }
            ready.begun = true;
            ready.views.reserve_exact(keys.len());
        }
        let Some(image) = self.image() else {
            return;
        };
        for key in keys {
            let Some(view) = make(image, key) else {
                continue;
            };
            let mut ready = self.ready();
            if ready.closed {
                drop(ready);
                self.owner.destroy_view(view.view);
                return;
            }
            ready.views.push((*key, view));
        }
    }

    pub(crate) fn take_ready(&self, key: &ImageViewKey) -> Option<PreparedView> {
        let mut ready = self.ready();
        let at = ready.views.iter().position(|(k, _)| k == key)?;
        Some(ready.views.swap_remove(at).1)
    }

    pub(crate) fn unused_ready(&self) -> Vec<PreparedView> {
        let mut ready = self.ready();
        ready.closed = true;
        std::mem::take(&mut ready.views).into_iter().map(|(_, view)| view).collect()
    }
}

impl Drop for HostTexture {
    fn drop(&mut self) {
        let ready = self.ready.get_mut().unwrap_or_else(|e| e.into_inner());
        for (_, view) in ready.views.drain(..) {
            self.owner.destroy_view(view.view);
        }
        let bytes = self.bytes();
        self.owner.uncount(TEXTURE_BYTES, bytes);
        self.owner.count(RETIRING_BYTES, bytes);
        let retiring = Retiring {
            owner: self.owner.clone(),
            placed: self.placed.take().flatten(),
            #[cfg(test)]
            id: self.id,
        };
        (self.owner.retire)(retiring);
    }
}

impl Retiring {
    #[cfg(test)]
    pub fn id(&self) -> u64 {
        self.id
    }
}

impl Drop for Retiring {
    fn drop(&mut self) {
        let Some(Placed {
            mut image,
            heap_image,
        }) = self.placed.take()
        else {
            return;
        };
        image.image = VK_NULL_HANDLE;
        drop(image);
        let bytes = heap_image.requirements.size;
        self.owner.heap.destroy(heap_image);
        self.owner.count(DESTROYED, 1);
        self.owner.uncount(RETIRING_BYTES, bytes);
    }
}

#[cfg(test)]
mod tests;
