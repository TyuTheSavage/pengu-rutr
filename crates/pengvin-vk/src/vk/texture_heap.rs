//! Optimal-tiling images only: a block holds no linear resource, so `bufferImageGranularity` never separates neighbours.
//! [`TextureHeap::destroy`] runs only after every submission naming the image finished: its range is reused at once and keeps stale bytes.

pub mod ranges;

use pengvin_probe::{Mutex, MutexGuard};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, PoisonError};
use std::time::{Duration, Instant};

const BUDGET_CACHE_TTL: Duration = Duration::from_millis(16);

#[derive(Clone, Copy)]
struct BudgetSample {
    heap: u32,
    at: Instant,
    /// Bytes available under `budget - usage - headroom`, or `None` when the driver reports no budget.
    available: Option<u64>,
}

pub use self::ranges::{BLOCK, Class, Load, Stats};
use self::ranges::{Fit, Key, Place, Ranges};
use super::VkError;
use super::context::VkContext;
use super::ffi::*;

const NOT_PLAIN: VkFlags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT
    | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT
    | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT
    | VK_IMAGE_CREATE_DISJOINT_BIT;

const MEMORY_TYPES: usize = 32;
const KEYS: usize = MEMORY_TYPES * 2;
const KEEP_EMPTY: Duration = Duration::from_secs(2);
const SPILLED_OWN_INFO_LIMIT: u64 = 4;

impl Key {
    fn index(self) -> usize {
        self.memory_type as usize * 2 + self.class as usize
    }
}

pub struct TextureHeap {
    ctx: &'static VkContext,
    state: Mutex<State>,
    expansion: [Mutex<()>; KEYS],
    card_growth: Mutex<()>,
    calls: Arc<DriverCalls>,
    budget_cache: Mutex<Option<BudgetSample>>,
    spilled_blocks: AtomicU64,
    images: AtomicU64,
}

#[derive(Debug, Default)]
pub struct DriverCalls {
    allocated: AtomicU64,
    freed: AtomicU64,
}

impl DriverCalls {
    pub fn allocated(&self) -> u64 {
        self.allocated.load(Ordering::Relaxed)
    }

    pub fn freed(&self) -> u64 {
        self.freed.load(Ordering::Relaxed)
    }
}

struct Slot {
    memory: VkDeviceMemory,
    empty_since: Instant,
}

struct State {
    ranges: Ranges,
    slots: Vec<Slot>,
    spilled_own_logged: u64,
}

impl State {
    fn add_block(&mut self, key: Key, memory: VkDeviceMemory, spilled: bool) -> usize {
        let block = self.ranges.add_block_with_spill(key, spilled);
        let slot = Slot {
            memory,
            empty_since: Instant::now(),
        };
        if block == self.slots.len() {
            self.slots.push(slot);
        } else {
            debug_assert_eq!(self.slots[block].memory, VK_NULL_HANDLE);
            self.slots[block] = slot;
        }
        block
    }

    fn update_spill_count(&self, count: &AtomicU64) {
        count.store(self.ranges.spilled_blocks(), Ordering::Relaxed);
    }

    fn reclaimable(&self, urgent: bool) -> impl Iterator<Item = (usize, Key)> {
        let now = Instant::now();
        let mut spare = [false; MEMORY_TYPES];
        self.ranges.empty().filter(move |&(block, key)| {
            let keep_spare = !self.ranges.is_spilled(block);
            let past_spare =
                !keep_spare || std::mem::replace(&mut spare[key.memory_type as usize], true);
            urgent
                || (past_spare && now.duration_since(self.slots[block].empty_since) >= KEEP_EMPTY)
        })
    }
}

#[must_use = "an image of the heap is given back with TextureHeap::destroy"]
pub struct HeapImage {
    pub image: VkImage,
    pub memory: VkDeviceMemory,
    pub offset: VkDeviceSize,
    pub requirements: VkMemoryRequirements,
    pub memory_type: u32,
    pub spilled: bool,
    place: Option<Place>,
}

impl HeapImage {
    #[cfg(test)]
    pub fn own_memory(&self) -> bool {
        self.place.is_none()
    }

    pub fn block(&self) -> Option<usize> {
        self.place.map(|place| place.block)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveTo {
    Held,
    Card { spare: u64 },
    Ram,
}

impl TextureHeap {
    pub fn new(ctx: &'static VkContext) -> Self {
        let state = State {
            ranges: Ranges::new(BLOCK),
            slots: Vec::new(),
            spilled_own_logged: 0,
        };
        Self {
            ctx,
            state: Mutex::new(state),
            expansion: [const { Mutex::new(()) }; KEYS],
            card_growth: Mutex::new(()),
            calls: Arc::default(),
            budget_cache: Mutex::new(None),
            spilled_blocks: AtomicU64::new(0),
            images: AtomicU64::new(0),
        }
    }

    fn card_fits(&self, memory_type: u32, need: u64) -> bool {
        let types = &self.ctx.memory_properties.memoryTypes;
        let Some(kind) = types.get(memory_type as usize) else {
            return false;
        };
        let heap = kind.heapIndex;
        let mut cache = self
            .budget_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(sample) = *cache
            && sample.heap == heap
            && sample.at.elapsed() < BUDGET_CACHE_TTL
        {
            return sample.available.is_none_or(|avail| need <= avail);
        }
        let available = self.ctx.residency(heap).map(|r| r.available());
        *cache = Some(BudgetSample {
            heap,
            at: Instant::now(),
            available,
        });
        available.is_none_or(|avail| need <= avail)
    }

    fn invalidate_budget_cache(&self) {
        *self
            .budget_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn create(&self, info: &VkImageCreateInfo) -> Result<HeapImage, VkError> {
        self.create_with(info, |size, memory_type, op| {
            self.allocate(size, memory_type, op)
        })
    }

    fn create_with(
        &self,
        info: &VkImageCreateInfo,
        allocate: impl Fn(u64, u32, &'static str) -> Result<VkDeviceMemory, VkError>,
    ) -> Result<HeapImage, VkError> {
        self.create_bound(info, |image, requirements| self.bind(image, requirements, allocate))
    }

    pub fn create_moved(&self, info: &VkImageCreateInfo, to: MoveTo) -> Result<HeapImage, VkError> {
        self.create_bound(info, |image, requirements| self.bind_moved(image, requirements, to))
    }

    fn create_bound(
        &self,
        info: &VkImageCreateInfo,
        bind: impl FnOnce(VkImage, VkMemoryRequirements) -> Result<HeapImage, VkError>,
    ) -> Result<HeapImage, VkError> {
        if info.flags & NOT_PLAIN != 0 {
            return Err(VkError::InvalidArgument(format!(
                "texture heap: image flags {:#x} ask for sparse or disjoint memory",
                info.flags
            )));
        }
        if info.tiling != VK_IMAGE_TILING_OPTIMAL {
            return Err(VkError::InvalidArgument(format!(
                "texture heap: tiling {} is not optimal, and a block holds no linear resource",
                info.tiling
            )));
        }
        let ctx = self.ctx;
        let mut image = VK_NULL_HANDLE;
        let made =
            unsafe { (ctx.dev.create_image)(ctx.device, info, std::ptr::null(), &mut image) };
        VkError::check("vkCreateImage(texture heap)", made)?;
        let mut requirements = VkMemoryRequirements::default();
        unsafe { (ctx.dev.get_image_memory_requirements)(ctx.device, image, &mut requirements) };
        let bound = bind(image, requirements);
        if bound.is_err() {
            unsafe { (ctx.dev.destroy_image)(ctx.device, image, std::ptr::null()) };
        }
        bound
    }

    fn bind(
        &self,
        image: VkImage,
        req: VkMemoryRequirements,
        allocate: impl Fn(u64, u32, &'static str) -> Result<VkDeviceMemory, VkError>,
    ) -> Result<HeapImage, VkError> {
        let ctx = self.ctx;
        let card = ctx
            .find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)
            .ok_or_else(|| {
                VkError::Unsupported(format!(
                    "texture heap: no DEVICE_LOCAL memory type in {:#x}",
                    req.memoryTypeBits
                ))
            })?;
        let pool = &ctx.host().pool;
        let spill = pool.spill_types.select(req.memoryTypeBits);
        let bound = bind_into(
            &self.state,
            &self.expansion,
            image,
            req,
            card,
            spill,
            pool.spill_textures_on_budget
                .then_some((&self.card_growth, |need| self.card_fits(card, need))),
            allocate,
            |img, mem, off| unsafe { (ctx.dev.bind_image_memory)(ctx.device, img, mem, off) },
            |mem| self.free(mem),
        );
        if bound
            .as_ref()
            .is_ok_and(|img| img.spilled && img.place.is_some())
            || bound.is_err()
        {
            self.state().update_spill_count(&self.spilled_blocks);
        }
        if bound.is_ok() {
            self.images.fetch_add(1, Ordering::Relaxed);
        }
        bound
    }

    fn bind_moved(&self, image: VkImage, req: VkMemoryRequirements, to: MoveTo) -> Result<HeapImage, VkError> {
        let ctx = self.ctx;
        let card = ctx.find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
        let spill = ctx.host().pool.spill_types.select(req.memoryTypeBits);
        let bound = move_into(
            &self.state,
            &self.expansion,
            &self.card_growth,
            image,
            req,
            to,
            card,
            spill,
            |need| card.is_some_and(|card| self.card_fits(card, need)),
            |size, memory_type, op| self.allocate(size, memory_type, op),
            |img, mem, off| unsafe { (ctx.dev.bind_image_memory)(ctx.device, img, mem, off) },
            |mem| self.free(mem),
        )
        .unwrap_or(Err(VkError::NoRoom));
        self.state().update_spill_count(&self.spilled_blocks);
        if bound.is_ok() {
            self.images.fetch_add(1, Ordering::Relaxed);
        }
        bound
    }

    pub fn loads(&self) -> Vec<Load> {
        self.state().ranges.loads().collect()
    }

    pub fn drain(&self, block: usize, on: bool) {
        self.state().ranges.drain(block, on);
    }

    pub fn is_empty(&self, block: usize) -> bool {
        self.state().ranges.is_empty(block)
    }

    #[track_caller]
    fn allocate(
        &self,
        size: u64,
        memory_type: u32,
        op: &'static str,
    ) -> Result<VkDeviceMemory, VkError> {
        let ctx = self.ctx;
        let memory = &ctx.memory_properties;
        let heap = memory.memoryTypes[memory_type as usize].heapIndex;
        if size > memory.memoryHeaps[heap as usize].size {
            return Err(VkError::Vulkan(op, VK_ERROR_OUT_OF_DEVICE_MEMORY));
        }
        let info = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: std::ptr::null(),
            allocationSize: size,
            memoryTypeIndex: memory_type,
        };
        let mut memory = VK_NULL_HANDLE;
        crate::footprint::site(crate::footprint::Site::TextureHeap);
        let res =
            unsafe { (ctx.dev.allocate_memory)(ctx.device, &info, std::ptr::null(), &mut memory) };
        VkError::check(op, res)?;
        self.calls.allocated.fetch_add(1, Ordering::Relaxed);
        self.invalidate_budget_cache();
        Ok(memory)
    }

    fn free(&self, memory: VkDeviceMemory) {
        self.calls.freed.fetch_add(1, Ordering::Relaxed);
        unsafe { (self.ctx.dev.free_memory)(self.ctx.device, memory, std::ptr::null()) };
        self.invalidate_budget_cache();
    }

    fn give_back(&self, image: &HeapImage) {
        give_back_into(&self.state, image, |mem| self.free(mem));
    }

    pub fn trim_one(&self, heap: u32, urgent: bool) -> bool {
        let memory = {
            let Ok(mut state) = self.state.try_lock() else {
                return false;
            };
            let types = &self.ctx.memory_properties.memoryTypes;
            let candidate = state
                .reclaimable(urgent)
                .find(|(_, key)| types[key.memory_type as usize].heapIndex == heap);
            let Some((block, _)) = candidate else {
                return false;
            };
            let was_spilled = state.ranges.is_spilled(block);
            state.ranges.retire(block);
            if was_spilled {
                state.update_spill_count(&self.spilled_blocks);
            }
            std::mem::take(&mut state.slots[block].memory)
        };
        self.free(memory);
        pengvin_probe::tally!("streamed: empty texture heap bytes returned", BLOCK);
        true
    }

    pub fn trim_spilled(&self) -> usize {
        let mut freed = 0usize;
        trim_spilled_into(&self.state, &self.spilled_blocks, KEEP_EMPTY, |memory| {
            self.free(memory);
            pengvin_probe::tally!("streamed: empty texture heap bytes returned", BLOCK);
            freed += 1;
        });
        freed
    }

    pub fn destroy(&self, image: HeapImage) {
        unsafe { (self.ctx.dev.destroy_image)(self.ctx.device, image.image, std::ptr::null()) };
        self.give_back(&image);
        self.images.fetch_sub(1, Ordering::Relaxed);
    }

    pub fn stats(&self) -> Stats {
        let state = self.state();
        let mut stats = state.ranges.stats();
        if stats.empty_bytes > 0 {
            stats.reclaimable_bytes = state
                .reclaimable(false)
                .filter(|&(block, _)| !state.ranges.is_spilled(block))
                .count() as u64
                * BLOCK;
        }
        stats
    }

    pub fn images(&self) -> u64 {
        self.images.load(Ordering::Relaxed)
    }

    pub fn driver_calls(&self) -> Arc<DriverCalls> {
        Arc::clone(&self.calls)
    }
}

impl Drop for TextureHeap {
    fn drop(&mut self) {
        let images = *self.images.get_mut();
        if images > 0 {
            tracing::warn!(
                images,
                "texture heap: dropped with images still bound in it"
            );
        }
        let state = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        for slot in std::mem::take(&mut state.slots) {
            if slot.memory != VK_NULL_HANDLE {
                self.free(slot.memory);
            }
        }
    }
}

fn lock_state(state: &Mutex<State>) -> MutexGuard<'_, State> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

fn pack_in(
    state_lock: &Mutex<State>,
    memory_type: u32,
    req: VkMemoryRequirements,
) -> (Fit, VkDeviceMemory) {
    let mut state = lock_state(state_lock);
    let fit = state.ranges.pack(memory_type, req.size, req.alignment);
    let placed_in = match fit {
        Fit::Placed(place) => state.slots[place.block].memory,
        Fit::NewBlock(_) | Fit::Own => VK_NULL_HANDLE,
    };
    (fit, placed_in)
}

fn pack_any_class_in(
    state_lock: &Mutex<State>,
    memory_type: u32,
    req: VkMemoryRequirements,
) -> Option<(Place, VkDeviceMemory)> {
    let mut state = lock_state(state_lock);
    let place = state
        .ranges
        .pack_any_class(memory_type, req.size, req.alignment)?;
    Some((place, state.slots[place.block].memory))
}

fn place_for(
    state_lock: &Mutex<State>,
    expansion: &[Mutex<()>; KEYS],
    req: VkMemoryRequirements,
    memory_type: u32,
    spilled: bool,
    initial: Option<(Fit, VkDeviceMemory)>,
    allocate: &impl Fn(u64, u32, &'static str) -> Result<VkDeviceMemory, VkError>,
) -> Result<(VkDeviceMemory, Option<Place>), VkError> {
    let mut expanding = None;
    let mut next = initial;
    loop {
        let (fit, placed_in) = match next.take() {
            Some(pair) => pair,
            None => pack_in(state_lock, memory_type, req),
        };
        match fit {
            Fit::Placed(place) => return Ok((placed_in, Some(place))),
            Fit::NewBlock(key) if expanding.is_none() => {
                expanding = Some(
                    expansion[key.index()]
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner),
                );
            }
            Fit::NewBlock(key) => {
                let memory = match allocate(BLOCK, memory_type, "vkAllocateMemory(texture block)") {
                    Err(err @ VkError::Vulkan(_, VK_ERROR_OUT_OF_DEVICE_MEMORY)) => {
                        let mut state = lock_state(state_lock);
                        if let Some(place) =
                            state
                                .ranges
                                .pack_any_class(memory_type, req.size, req.alignment)
                        {
                            return Ok((state.slots[place.block].memory, Some(place)));
                        }
                        return Err(err);
                    }
                    other => other?,
                };
                let mut state = lock_state(state_lock);
                let block = state.add_block(key, memory, spilled);
                if spilled {
                    tracing::info!(
                        block,
                        memory_type,
                        class = ?key.class,
                        "texture heap: spilled block of {} MiB to host RAM",
                        BLOCK >> 20
                    );
                } else {
                    tracing::debug!(
                        block,
                        memory_type,
                        class = ?key.class,
                        "texture heap: a block of {} MiB made",
                        BLOCK >> 20
                    );
                }
                let place = state
                    .ranges
                    .take_in(block, req.size, req.alignment)
                    .expect("an empty block holds an image no larger than a block");
                return Ok((state.slots[block].memory, Some(place)));
            }
            Fit::Own => {
                let memory = allocate(req.size, memory_type, "vkAllocateMemory(texture, own)")?;
                if spilled {
                    let logged = {
                        let mut state = lock_state(state_lock);
                        state.ranges.own_spilled(req.size);
                        state.spilled_own_logged += 1;
                        state.spilled_own_logged
                    };
                    if logged <= SPILLED_OWN_INFO_LIMIT {
                        tracing::info!(
                            mb = req.size >> 20,
                            memory_type,
                            count = logged,
                            "texture heap: spilled own texture allocation to host RAM"
                        );
                    } else {
                        tracing::debug!(
                            mb = req.size >> 20,
                            memory_type,
                            count = logged,
                            "texture heap: spilled own texture allocation to host RAM"
                        );
                    }
                } else {
                    lock_state(state_lock).ranges.own(req.size);
                }
                return Ok((memory, None));
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "dependency-injected core of TextureHeap::bind so spill and fallback paths run offline"
)]
fn bind_into(
    state_lock: &Mutex<State>,
    expansion: &[Mutex<()>; KEYS],
    image: VkImage,
    req: VkMemoryRequirements,
    card: u32,
    spill: Option<u32>,
    budget: Option<(&Mutex<()>, impl FnOnce(u64) -> bool)>,
    allocate: impl Fn(u64, u32, &'static str) -> Result<VkDeviceMemory, VkError>,
    bind_memory: impl FnOnce(VkImage, VkDeviceMemory, VkDeviceSize) -> VkResult,
    free: impl FnOnce(VkDeviceMemory),
) -> Result<HeapImage, VkError> {
    // An image of a format the device does not offer may be made with no memory asked (the
    // NVIDIA driver 620.73.04 so makes A2B10G10R10_SNORM_PACK32): a range of 0 bytes is not one
    // the ranges can take and give back.
    if req.size == 0 {
        return Err(VkError::Unsupported(
            "texture heap: the image asks for no memory (a format the device does not offer)"
                .into(),
        ));
    }
    let (mut fit, mut placed_in) = pack_in(state_lock, card, req);
    let mut memory_type = card;
    let mut spilled = false;
    // All size classes and dedicated images share a budget. A per-class
    // expansion lock alone lets two threads spend the same remaining bytes.
    // Hold the gate from the budget check through the allocation that
    // invalidates the cached sample, and release it before binding the image,
    // spilling to host RAM, or retrying on another memory type.
    let mut growing = None;
    let initial = if let Some(spill_type) = spill.filter(|&s| s != card)
        && let Some((gate, fits)) = budget
        && growth_need(fit, req.size) != 0
    {
        let guard = gate.lock().unwrap_or_else(PoisonError::into_inner);
        if matches!(fit, Fit::NewBlock(_)) {
            (fit, placed_in) = pack_in(state_lock, card, req);
        }
        let need = growth_need(fit, req.size);
        if need == 0 {
            drop(guard);
            Some((fit, placed_in))
        } else if fits(need) {
            growing = Some(guard);
            Some((fit, placed_in))
        } else {
            drop(guard);
            // Before spilling to host RAM, try existing card blocks of any size class so
            // already-owned card gaps are reused before allocating a fresh host block.
            if matches!(fit, Fit::NewBlock(_))
                && let Some((place, mem)) = pack_any_class_in(state_lock, card, req)
            {
                Some((Fit::Placed(place), mem))
            } else {
                memory_type = spill_type;
                spilled = true;
                None
            }
        }
    } else {
        Some((fit, placed_in))
    };
    let first = place_for(
        state_lock,
        expansion,
        req,
        memory_type,
        spilled,
        initial,
        &allocate,
    );
    drop(growing);
    let (memory, place) = match first {
        Ok(placed) => placed,
        Err(
            first_err @ VkError::Vulkan(
                _,
                VK_ERROR_OUT_OF_HOST_MEMORY | VK_ERROR_OUT_OF_DEVICE_MEMORY,
            ),
        ) => {
            let fallback = if spilled {
                Some((card, false))
            } else {
                spill.filter(|&s| s != card).map(|s| (s, true))
            };
            let Some((alt_type, alt_spilled)) = fallback else {
                return Err(first_err);
            };
            tracing::warn!(
                memory_type,
                spilled,
                alt_type,
                alt_spilled,
                err = %first_err,
                "texture heap: allocation failed, retrying alternate memory type"
            );
            let placed = place_for(
                state_lock,
                expansion,
                req,
                alt_type,
                alt_spilled,
                None,
                &allocate,
            )?;
            memory_type = alt_type;
            spilled = alt_spilled;
            placed
        }
        Err(err) => return Err(err),
    };
    let offset = place.map_or(0, |p| p.offset);
    let res = bind_memory(image, memory, offset);
    let made = HeapImage {
        image,
        memory,
        offset,
        requirements: req,
        memory_type,
        spilled,
        place,
    };
    if res != VK_SUCCESS {
        give_back_into(state_lock, &made, free);
        return Err(VkError::Vulkan("vkBindImageMemory(texture heap)", res));
    }
    Ok(made)
}

#[expect(clippy::too_many_arguments, reason = "dependency-injected like bind_into")]
fn move_into(
    state_lock: &Mutex<State>,
    expansion: &[Mutex<()>; KEYS],
    card_growth: &Mutex<()>,
    image: VkImage,
    req: VkMemoryRequirements,
    to: MoveTo,
    card: Option<u32>,
    spill: Option<u32>,
    fits_card: impl FnOnce(u64) -> bool,
    allocate: impl Fn(u64, u32, &'static str) -> Result<VkDeviceMemory, VkError>,
    bind_memory: impl FnOnce(VkImage, VkDeviceMemory, VkDeviceSize) -> VkResult,
    free: impl FnOnce(VkDeviceMemory),
) -> Option<Result<HeapImage, VkError>> {
    if req.size == 0 {
        return None;
    }
    let (memory_type, spilled, placed) = match to {
        MoveTo::Held => {
            let card = card?;
            let mut state = lock_state(state_lock);
            let place = state.ranges.pack_held(card, req.size, req.alignment)?;
            (card, false, Ok((state.slots[place.block].memory, Some(place))))
        }
        MoveTo::Card { spare } => {
            let card = card?;
            let (mut fit, mut placed_in) = pack_in(state_lock, card, req);
            let mut growing = None;
            if growth_need(fit, req.size) != 0 {
                let guard = card_growth.lock().unwrap_or_else(PoisonError::into_inner);
                if matches!(fit, Fit::NewBlock(_)) {
                    (fit, placed_in) = pack_in(state_lock, card, req);
                }
                let need = growth_need(fit, req.size);
                if need != 0 {
                    if !fits_card(need + spare) {
                        return None;
                    }
                    growing = Some(guard);
                }
            }
            let placed = place_for(
                state_lock,
                expansion,
                req,
                card,
                false,
                Some((fit, placed_in)),
                &allocate,
            );
            drop(growing);
            (card, false, placed)
        }
        MoveTo::Ram => {
            let spill = spill.filter(|&spill| Some(spill) != card)?;
            (spill, true, place_for(state_lock, expansion, req, spill, true, None, &allocate))
        }
    };
    let (memory, place) = match placed {
        Ok(placed) => placed,
        Err(VkError::Vulkan(_, VK_ERROR_OUT_OF_DEVICE_MEMORY)) => return None,
        Err(why) => return Some(Err(why)),
    };
    let offset = place.map_or(0, |p| p.offset);
    let res = bind_memory(image, memory, offset);
    let made = HeapImage { image, memory, offset, requirements: req, memory_type, spilled, place };
    if res != VK_SUCCESS {
        give_back_into(state_lock, &made, free);
        return Some(Err(VkError::Vulkan("vkBindImageMemory(texture heap)", res)));
    }
    Some(Ok(made))
}

fn give_back_into(state_lock: &Mutex<State>, image: &HeapImage, free: impl FnOnce(VkDeviceMemory)) {
    if let Some(place) = image.place {
        let mut state = lock_state(state_lock);
        state.ranges.give(place);
        if state.ranges.is_empty(place.block) {
            state.slots[place.block].empty_since = Instant::now();
        }
    } else {
        {
            let mut state = lock_state(state_lock);
            if image.spilled {
                state.ranges.own_spilled_gone(image.requirements.size);
            } else {
                state.ranges.own_gone(image.requirements.size);
            }
        }
        free(image.memory);
    }
}

fn trim_spilled_into(
    state_lock: &Mutex<State>,
    spilled_blocks: &AtomicU64,
    keep_empty: Duration,
    mut free: impl FnMut(VkDeviceMemory),
) {
    if spilled_blocks.load(Ordering::Relaxed) == 0 {
        return;
    }
    let memories = {
        let Ok(mut state) = state_lock.try_lock() else {
            return;
        };
        let now = Instant::now();
        let blocks: Vec<usize> = state
            .ranges
            .empty_spilled()
            .filter(|&block| now.duration_since(state.slots[block].empty_since) >= keep_empty)
            .collect();
        let mut memories = Vec::with_capacity(blocks.len());
        for block in blocks {
            state.ranges.retire(block);
            memories.push(std::mem::take(&mut state.slots[block].memory));
        }
        if !memories.is_empty() {
            state.update_spill_count(spilled_blocks);
        }
        memories
    };
    for memory in memories {
        free(memory);
    }
}

fn growth_need(fit: Fit, size: u64) -> u64 {
    match fit {
        Fit::Placed(_) => 0,
        Fit::NewBlock(_) => BLOCK,
        Fit::Own => size,
    }
}

#[cfg(test)]
mod tests;
