use std::alloc::Layout;
use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::ffi::{CStr, c_void};
use std::ptr::{NonNull, null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicUsize, Ordering};

use pengvin_probe::{Condvar, Mutex, MutexGuard};
use smallvec::SmallVec;

use super::ffi::*;

#[inline(always)]
fn run_of<'a, T>(op: *const Head) -> &'a T {
    unsafe { &(*op.cast::<Op<T>>()).run }
}

macro_rules! args {
    ($op:expr, $name:ident) => {
        run_of::<$name::Args>($op)
    };
}

unsafe fn slice<'a, T>(at: *const T, count: usize) -> &'a [T] {
    if count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(at, count) }
    }
}

pub(crate) mod order;
pub mod twin;
pub mod warm;

const MARK: usize = 0xf17a;
const MARK_AT: u32 = 48;
const CHUNK: usize = 32 << 10;
const SPARE_CHUNKS: usize = 512;
const CREW: usize = 2;
const HEAVY: u32 = 48;
const TOGETHER: usize = 12;
const SPINS: u32 = 256;

const KIND: u32 = 7;
const IDLE: u32 = 0;
const WRITING: u32 = 2;
const QUEUED: u32 = 3;
const PLAYING: u32 = 4;
const WAITED: u32 = 8;
const TURN: u32 = 16;

static KNOWN: AtomicBool = AtomicBool::new(false);
static MIXED: AtomicBool = AtomicBool::new(false);
static CHUNKS: Mutex<Vec<Chunk>> = Mutex::new(Vec::new());
static TAPES: Mutex<Vec<&'static Tape>> = Mutex::new(Vec::new());
static LINE: Mutex<Line> = Mutex::new(Line {
    live: VecDeque::new(),
    next: 0,
    idle: 0,
    stopping: false,
    crew: Vec::new(),
});
static BELL: Condvar = Condvar::new();

struct Line {
    live: VecDeque<(&'static Tape, u32)>,
    next: usize,
    idle: usize,
    stopping: bool,
    crew: Vec<std::thread::JoinHandle<()>>,
}

struct Chunk(NonNull<u8>);

unsafe impl Send for Chunk {}

#[repr(C)]
struct Head {
    play: unsafe fn(*const Head, VkCommandBuffer),
    next: *const Head,
    kind: Kind,
}

#[repr(C)]
struct Op<F> {
    head: Head,
    run: F,
}

struct Ink {
    at: usize,
    end: usize,
    first: *const Head,
    last: *mut Head,
    tag: *mut u32,
    ops: u32,
    works: u32,
    plans: [Option<&'static warm::Plan>; 2],
    chunks: SmallVec<[Chunk; 4]>,
    large: Vec<(NonNull<u8>, Layout)>,
}

#[repr(align(64))]
struct Tape {
    state: AtomicU32,
    result: AtomicI32,
    real: AtomicUsize,
    ink: UnsafeCell<Ink>,
}

unsafe impl Sync for Tape {}
unsafe impl Send for Tape {}

enum On {
    Driver(VkCommandBuffer),
    Tape(&'static Tape),
}

fn line() -> MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

#[inline(always)]
fn tape(cmd: VkCommandBuffer) -> Option<&'static Tape> {
    (cmd >> MARK_AT == MARK).then(|| unsafe { &*((cmd & ((1 << MARK_AT) - 1)) as *const Tape) })
}

#[inline(always)]
fn on(cmd: VkCommandBuffer) -> On {
    match tape(cmd) {
        None => On::Driver(cmd),
        Some(tape) if tape.state.load(Ordering::Relaxed) & KIND == WRITING => On::Tape(tape),
        Some(tape) => On::Driver(tape.real.load(Ordering::Relaxed)),
    }
}

fn layout() -> Layout {
    Layout::from_size_align(CHUNK, 64).unwrap()
}

fn allocate(layout: Layout) -> NonNull<u8> {
    NonNull::new(unsafe { std::alloc::alloc(layout) })
        .unwrap_or_else(|| std::alloc::handle_alloc_error(layout))
}

impl Chunk {
    fn take() -> Self {
        let spare = CHUNKS.lock().unwrap_or_else(|e| e.into_inner()).pop();
        spare.unwrap_or_else(|| Self(allocate(layout())))
    }
}

unsafe fn play<F: Fn(VkCommandBuffer)>(op: *const Head, cmd: VkCommandBuffer) {
    unsafe { ((*op.cast::<Op<F>>()).run)(cmd) };
}

impl Ink {
    fn new() -> Self {
        Self {
            at: 0,
            end: 0,
            first: null(),
            last: null_mut(),
            tag: null_mut(),
            ops: 0,
            works: 0,
            plans: [None; 2],
            chunks: SmallVec::new(),
            large: Vec::new(),
        }
    }

    #[inline(always)]
    fn room(&mut self, bytes: usize) -> *mut u8 {
        let bytes = bytes.next_multiple_of(8);
        if self.end - self.at < bytes {
            return self.turn(bytes);
        }
        let at = self.at;
        self.at += bytes;
        at as *mut u8
    }

    #[cold]
    #[inline(never)]
    fn turn(&mut self, bytes: usize) -> *mut u8 {
        if bytes > CHUNK / 4 {
            let layout = Layout::from_size_align(bytes, 64).unwrap();
            let at = allocate(layout);
            self.large.push((at, layout));
            return at.as_ptr();
        }
        let chunk = Chunk::take();
        let at = chunk.0.as_ptr();
        self.chunks.push(chunk);
        self.at = at as usize + bytes;
        self.end = at as usize + CHUNK;
        at
    }

    #[inline(always)]
    fn push<F: Fn(VkCommandBuffer) + Copy>(&mut self, run: F) {
        self.lay(Kind::other, play::<F>, run);
    }

    #[inline(always)]
    fn lay<F: Copy>(&mut self, kind: Kind, play: unsafe fn(*const Head, VkCommandBuffer), run: F) {
        const { assert!(align_of::<Op<F>>() <= 8) };
        let op = self.room(size_of::<Op<F>>()).cast::<Op<F>>();
        unsafe {
            op.write(Op {
                head: Head {
                    play,
                    next: null(),
                    kind,
                },
                run,
            })
        };
        let head = op.cast::<Head>();
        if self.last.is_null() {
            self.first = head;
        } else {
            unsafe { (*self.last).next = head };
        }
        self.last = head;
        self.tag = null_mut();
        self.ops += 1;
        self.works += u32::from(matches!(kind, Kind::dispatch | Kind::dispatch_indirect));
    }

    #[inline(always)]
    unsafe fn copy<T>(&mut self, from: *const T, count: usize) -> *const T {
        const { assert!(align_of::<T>() <= 8) };
        if from.is_null() || count == 0 {
            return null();
        }
        let to = self.room(size_of::<T>() * count).cast::<T>();
        unsafe { to.copy_from_nonoverlapping(from, count) };
        to
    }

    fn put<T>(&mut self, value: T) -> *const T {
        const { assert!(align_of::<T>() <= 8 && !std::mem::needs_drop::<T>()) };
        let to = self.room(size_of::<T>()).cast::<T>();
        unsafe { to.write(value) };
        to
    }

    #[inline(always)]
    unsafe fn chained<T: Chained>(&mut self, from: *const T, count: usize) -> Option<*const T> {
        if from.is_null() || count == 0 {
            return Some(null());
        }
        if (0..count).any(|i| unsafe { &*from.add(i) }.chains()) {
            return None;
        }
        Some(unsafe { self.copy(from, count) })
    }

    unsafe fn play(&mut self, cmd: VkCommandBuffer) {
        if order::wanted() {
            unsafe { order::play(self.first, self.works, cmd) };
            self.clear();
            return;
        }
        let mut op = self.first;
        while let Some(head) = unsafe { op.as_ref() } {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                _mm_prefetch::<_MM_HINT_T0>(op.cast::<i8>().wrapping_add(512));
                _mm_prefetch::<_MM_HINT_T0>(op.cast::<i8>().wrapping_add(576));
            }
            unsafe { (head.play)(op, cmd) };
            op = head.next;
        }
        self.clear();
    }

    fn clear(&mut self) {
        (self.at, self.end, self.first, self.last, self.tag) = (0, 0, null(), null_mut(), null_mut());
        (self.ops, self.works, self.plans) = (0, 0, [None; 2]);
        for (at, layout) in self.large.drain(..) {
            unsafe { std::alloc::dealloc(at.as_ptr(), layout) };
        }
        if self.chunks.is_empty() {
            return;
        }
        let mut spare = CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
        let kept = SPARE_CHUNKS
            .saturating_sub(spare.len())
            .min(self.chunks.len());
        spare.extend(self.chunks.drain(..kept));
        drop(spare);
        for chunk in self.chunks.drain(..) {
            unsafe { std::alloc::dealloc(chunk.0.as_ptr(), layout()) };
        }
    }
}

impl Tape {
    #[allow(clippy::mut_from_ref)]
    #[inline(always)]
    fn ink(&self) -> &mut Ink {
        unsafe { &mut *self.ink.get() }
    }

    fn real(&self) -> VkCommandBuffer {
        self.real.load(Ordering::Relaxed)
    }

    fn set(&self, kind: u32) -> u32 {
        let word = self.state.load(Ordering::Relaxed) & !(KIND | WAITED) | kind;
        self.state.store(word, Ordering::Release);
        word
    }

    fn flush(&self) -> VkCommandBuffer {
        let cmd = self.real();
        unsafe { self.ink().play(cmd) };
        cmd
    }

    fn open(&self) {
        self.cancel();
        self.result.store(VK_SUCCESS, Ordering::Relaxed);
        let word = self.state.load(Ordering::Relaxed);
        self.state.store(
            (word & !(TURN - 1)).wrapping_add(TURN) | WRITING,
            Ordering::Release,
        );
    }

    fn fail(&self, result: VkResult) {
        if result != VK_SUCCESS {
            let _ = self.result.compare_exchange(
                VK_SUCCESS,
                result,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
    }

    fn close(&'static self) {
        let heavy = self.ink().ops >= HEAVY;
        let word = self.set(QUEUED);
        let mut line = line();
        while line.next > 0
            && line
                .live
                .front()
                .is_some_and(|(tape, word)| tape.over(*word))
        {
            line.live.pop_front();
            line.next -= 1;
        }
        line.live.push_back((self, word));
        let ring = line.idle > 0 && (heavy || line.live.len() - line.next >= TOGETHER);
        drop(line);
        if ring {
            BELL.notify_one();
        }
    }

    fn over(&self, word: u32) -> bool {
        let now = self.state.load(Ordering::Acquire) & !WAITED;
        now != word && now != word & !KIND | PLAYING
    }

    fn claim(&self, word: u32) -> bool {
        self.state
            .try_update(Ordering::Acquire, Ordering::Relaxed, |now| {
                (now & !WAITED == word).then_some(now & !KIND | PLAYING)
            })
            .is_ok()
    }

    fn done(&self) {
        let word = self.state.load(Ordering::Relaxed) & !(KIND | WAITED) | IDLE;
        if self.state.swap(word, Ordering::Release) & WAITED != 0 {
            pengvin_linux::futex::wake(&self.state, u32::MAX);
        }
    }

    fn try_play(&self, word: u32) -> bool {
        if !self.claim(word) {
            return false;
        }
        self.flush();
        self.done();
        true
    }

    fn wait(&self, word: u32) {
        let mut spins = 0;
        loop {
            let now = self.state.load(Ordering::Acquire);
            if now & !WAITED != word && now & !WAITED != word & !KIND | PLAYING {
                return;
            }
            if spins < SPINS {
                spins += 1;
                std::hint::spin_loop();
                continue;
            }
            let slept = now | WAITED;
            if now != slept
                && self
                    .state
                    .compare_exchange(now, slept, Ordering::Relaxed, Ordering::Relaxed)
                    .is_err()
            {
                continue;
            }
            pengvin_linux::futex::wait(&self.state, slept, pengvin_linux::clock::Deadline::Never);
        }
    }

    fn cancel(&self) {
        let word = self.state.load(Ordering::Acquire) & !WAITED;
        match word & KIND {
            QUEUED if self.claim(word) => {
                self.ink().clear();
                self.done();
            }
            QUEUED | PLAYING => self.wait(word & !KIND | QUEUED),
            WRITING => {
                self.ink().clear();
                self.set(IDLE);
            }
            _ => {}
        }
    }
}

trait Chained {
    fn chains(&self) -> bool;
}

macro_rules! chained {
    ($($ty:ident)+) => {
        $(impl Chained for $ty {
            #[inline(always)]
            fn chains(&self) -> bool {
                !self.pNext.is_null()
            }
        })+
    };
}

chained! {
    VkMemoryBarrier2 VkBufferMemoryBarrier2 VkImageMemoryBarrier2 VkRenderingAttachmentInfo VkWriteDescriptorSet
    VkImageBlit2 VkImageCopy2 VkDeviceMemoryCopy VkDeviceMemoryImageCopy VkDrawIndirect2Info VkDrawIndirectCount2Info
    VkDispatchIndirect2Info VkMemoryMarkerInfo VkBindIndexBuffer3Info VkConditionalRenderingBeginInfo2
}

impl Chained for VkBufferImageCopy2 {
    fn chains(&self) -> bool {
        self.pNext.is_some()
    }
}

macro_rules! commands {
    (@kept $tape:ident ($($arg:ident)*)) => {
        Some(($($arg,)*))
    };
    (@kept $tape:ident ($($arg:ident)*) |$ink:ident| $keep:block) => {{
        let $ink = $tape.ink();
        (|| -> Option<_> { unsafe { $keep } })()
    }};
    ($($name:literal $wrap:ident($($arg:ident: $ty:ty),*) $(|$ink:ident| $keep:block)?;)+) => {
        #[allow(non_camel_case_types)]
        #[derive(Clone, Copy, PartialEq, Eq)]
        #[repr(u32)]
        enum Kind {
            other,
            begin,
            end,
            tag,
            plan,
            rows,
            targets,
            $($wrap,)+
        }

        $(mod $wrap {
            use super::*;

            type Call = unsafe extern "system" fn(VkCommandBuffer $(, $ty)*);

            pub static REAL: AtomicUsize = AtomicUsize::new(0);

            #[derive(Clone, Copy)]
            pub struct Args {
                $(pub $arg: $ty,)*
            }

            #[inline(always)]
            pub fn real() -> Call {
                unsafe { std::mem::transmute::<usize, Call>(REAL.load(Ordering::Relaxed)) }
            }

            unsafe fn play(op: *const Head, cmd: VkCommandBuffer) {
                let Args { $($arg,)* } = unsafe { (*op.cast::<Op<Args>>()).run };
                unsafe { real()(cmd $(, $arg)*) };
            }

            #[allow(unused_unsafe, clippy::too_many_arguments, clippy::redundant_closure_call)]
            pub unsafe extern "system" fn over(cmd: VkCommandBuffer $(, $arg: $ty)*) {
                let tape = match on(cmd) {
                    On::Driver(cmd) => return unsafe { real()(cmd $(, $arg)*) },
                    On::Tape(tape) => tape,
                };
                if let Some(($($arg,)*)) = commands!(@kept tape ($($arg)*) $(|$ink| $keep)?) {
                    tape.ink().lay(Kind::$wrap, play, Args { $($arg,)* });
                } else {
                    pengvin_probe::count!("vk: tape: a command it cannot hold", 1);
                    unsafe { real()(tape.flush() $(, $arg)*) };
                }
            }

            const _: Call = over;
        })+

        fn known(name: &CStr) -> Option<(&'static AtomicUsize, usize)> {
            $(if name == $name {
                return Some((&$wrap::REAL, $wrap::over as *const () as usize));
            })+
            None
        }
    };
}

commands! {
    c"vkCmdDraw" draw(count: u32, instances: u32, first: u32, first_instance: u32);
    c"vkCmdDrawIndexed" draw_indexed(count: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    c"vkCmdDispatch" dispatch(x: u32, y: u32, z: u32);
    c"vkCmdDrawMeshTasksEXT" draw_mesh_tasks(x: u32, y: u32, z: u32);
    c"vkCmdDrawMeshBatchPENGVIN" draw_mesh_batch(count: u32, draws: *const MeshBatchDraw, words: *const u32) |ink| {
        let bytes: usize = std::slice::from_raw_parts(draws, count as usize).iter().map(|draw| usize::from(draw.size)).sum();
        Some((count, ink.copy(draws, count as usize), ink.copy(words, bytes.div_ceil(4))))
    };
    c"vkCmdDrawIndirect2KHR" draw_indirect(info: *const VkDrawIndirect2Info) |ink| { Some((ink.chained(info, 1)?,)) };
    c"vkCmdDrawIndexedIndirect2KHR" draw_indexed_indirect(info: *const VkDrawIndirect2Info) |ink| { Some((ink.chained(info, 1)?,)) };
    c"vkCmdDrawMeshTasksIndirect2EXT" draw_mesh_indirect(info: *const VkDrawIndirect2Info) |ink| { Some((ink.chained(info, 1)?,)) };
    c"vkCmdDrawIndirectCount2KHR" draw_count(info: *const VkDrawIndirectCount2Info) |ink| { Some((ink.chained(info, 1)?,)) };
    c"vkCmdDrawIndexedIndirectCount2KHR" draw_indexed_count(info: *const VkDrawIndirectCount2Info) |ink| { Some((ink.chained(info, 1)?,)) };
    c"vkCmdDrawMeshTasksIndirectCount2EXT" draw_mesh_count(info: *const VkDrawIndirectCount2Info) |ink| { Some((ink.chained(info, 1)?,)) };
    c"vkCmdDispatchIndirect2KHR" dispatch_indirect(info: *const VkDispatchIndirect2Info) |ink| { Some((ink.chained(info, 1)?,)) };

    c"vkCmdPushConstants" push_constants(layout: VkPipelineLayout, stages: VkFlags, offset: u32, size: u32, values: *const c_void) |ink| {
        Some((layout, stages, offset, size, ink.copy(values.cast::<u8>(), size as usize).cast()))
    };
    c"vkCmdBindShadersEXT" bind_shaders(count: u32, stages: *const VkFlags, shaders: *const VkShaderEXT) |ink| {
        Some((count, ink.copy(stages, count as usize), ink.copy(shaders, count as usize)))
    };
    c"vkCmdBindPipeline" bind_pipeline(point: u32, pipeline: VkPipeline);
    c"vkCmdBindDescriptorSets" bind_sets(point: u32, layout: VkPipelineLayout, first: u32, count: u32, sets: *const VkDescriptorSet, moved: u32, offsets: *const u32) |ink| {
        Some((point, layout, first, count, ink.copy(sets, count as usize), moved, ink.copy(offsets, moved as usize)))
    };
    c"vkCmdPushDescriptorSetKHR" push_set(point: u32, layout: VkPipelineLayout, set: u32, count: u32, writes: *const VkWriteDescriptorSet) |ink| {
        let kept = ink.chained(writes, count as usize)?.cast_mut();
        for i in 0..count as usize {
            let write = &mut *kept.add(i);
            let n = write.descriptorCount as usize;
            write.pImageInfo = ink.copy(write.pImageInfo, n);
            write.pBufferInfo = ink.copy(write.pBufferInfo, n);
            write.pTexelBufferView = ink.copy(write.pTexelBufferView, n);
        }
        Some((point, layout, set, count, kept.cast_const()))
    };
    c"vkCmdBindIndexBuffer3KHR" bind_index(info: *const VkBindIndexBuffer3Info) |ink| { Some((ink.chained(info, 1)?,)) };
    c"vkCmdBindIndexBuffer2KHR" bind_index_buffer(buffer: VkBuffer, offset: VkDeviceSize, size: VkDeviceSize, kind: u32);
    c"vkCmdSetVertexInputEXT" set_vertex_input(bindings: u32, binding: *const c_void, attributes: u32, attribute: *const c_void) |_ink| {
        (bindings == 0 && attributes == 0).then_some((0, null(), 0, null()))
    };

    c"vkCmdPipelineBarrier2" barrier(info: *const VkDependencyInfo) |ink| {
        let mut info = info.read();
        if !info.pNext.is_null() {
            return None;
        }
        info.pMemoryBarriers = ink.chained(info.pMemoryBarriers, info.memoryBarrierCount as usize)?;
        info.pBufferMemoryBarriers = ink.chained(info.pBufferMemoryBarriers, info.bufferMemoryBarrierCount as usize)?;
        info.pImageMemoryBarriers = ink.chained(info.pImageMemoryBarriers, info.imageMemoryBarrierCount as usize)?;
        Some((ink.put(info),))
    };
    c"vkCmdBeginRendering" begin_rendering(info: *const VkRenderingInfo) |ink| {
        let mut info = info.read();
        if !info.pNext.is_null() {
            return None;
        }
        info.pColorAttachments = ink.chained(info.pColorAttachments, info.colorAttachmentCount as usize)?;
        info.pDepthAttachment = ink.chained(info.pDepthAttachment, 1)?;
        info.pStencilAttachment = ink.chained(info.pStencilAttachment, 1)?;
        Some((ink.put(info),))
    };
    c"vkCmdEndRendering" end_rendering();
    c"vkCmdClearAttachments" clear_attachments(count: u32, attachments: *const VkClearAttachment, rects: u32, rect: *const VkClearRect) |ink| {
        Some((count, ink.copy(attachments, count as usize), rects, ink.copy(rect, rects as usize)))
    };

    c"vkCmdSetViewport" set_viewport(first: u32, count: u32, viewports: *const VkViewport) |ink| {
        Some((first, count, ink.copy(viewports, count as usize)))
    };
    c"vkCmdSetScissor" set_scissor(first: u32, count: u32, scissors: *const VkRect2D) |ink| {
        Some((first, count, ink.copy(scissors, count as usize)))
    };
    c"vkCmdSetViewportWithCount" set_viewports(count: u32, viewports: *const VkViewport) |ink| {
        Some((count, ink.copy(viewports, count as usize)))
    };
    c"vkCmdSetScissorWithCount" set_scissors(count: u32, scissors: *const VkRect2D) |ink| {
        Some((count, ink.copy(scissors, count as usize)))
    };
    c"vkCmdSetBlendConstants" set_blend_constants(constants: *const [f32; 4]) |ink| { Some((ink.copy(constants, 1),)) };
    c"vkCmdSetSampleMaskEXT" set_sample_mask(samples: u32, mask: *const u32) |ink| {
        Some((samples, ink.copy(mask, samples.div_ceil(32).max(1) as usize)))
    };
    c"vkCmdSetColorBlendEnableEXT" set_blend_enable(first: u32, count: u32, values: *const u32) |ink| {
        Some((first, count, ink.copy(values, count as usize)))
    };
    c"vkCmdSetColorBlendEquationEXT" set_blend_equation(first: u32, count: u32, values: *const [u32; 6]) |ink| {
        Some((first, count, ink.copy(values, count as usize)))
    };
    c"vkCmdSetColorWriteMaskEXT" set_write_mask(first: u32, count: u32, values: *const u32) |ink| {
        Some((first, count, ink.copy(values, count as usize)))
    };
    c"vkCmdSetPrimitiveRestartEnable" set_restart(value: u32);
    c"vkCmdSetPrimitiveTopology" set_topology(value: u32);
    c"vkCmdSetCullMode" set_cull_mode(value: u32);
    c"vkCmdSetFrontFace" set_front_face(value: u32);
    c"vkCmdSetStencilReference" set_stencil_reference(faces: u32, value: u32);
    c"vkCmdSetStencilCompareMask" set_stencil_compare(faces: u32, value: u32);
    c"vkCmdSetStencilWriteMask" set_stencil_write(faces: u32, value: u32);
    c"vkCmdSetStencilOp" set_stencil_op(faces: u32, fail: u32, pass: u32, depth_fail: u32, compare: u32);
    c"vkCmdSetStencilTestEnable" set_stencil_test(value: u32);
    c"vkCmdSetDepthBounds" set_depth_bounds(low: f32, high: f32);
    c"vkCmdSetDepthBoundsTestEnable" set_depth_bounds_test(value: u32);
    c"vkCmdSetDepthBias" set_depth_bias(constant: f32, clamp: f32, slope: f32);
    c"vkCmdSetDepthBiasEnable" set_depth_bias_enable(value: u32);
    c"vkCmdSetDepthTestEnable" set_depth_test(value: u32);
    c"vkCmdSetDepthWriteEnable" set_depth_write(value: u32);
    c"vkCmdSetDepthCompareOp" set_depth_compare(value: u32);
    c"vkCmdSetDepthClampEnableEXT" set_depth_clamp(value: u32);
    c"vkCmdSetDepthClipEnableEXT" set_depth_clip(value: u32);
    c"vkCmdSetPolygonModeEXT" set_polygon_mode(value: u32);
    c"vkCmdSetAlphaToCoverageEnableEXT" set_alpha_to_coverage(value: u32);
    c"vkCmdSetAlphaToOneEnableEXT" set_alpha_to_one(value: u32);
    c"vkCmdSetLogicOpEnableEXT" set_logic_enable(value: u32);
    c"vkCmdSetLogicOpEXT" set_logic_op(value: u32);
    c"vkCmdSetRasterizationSamplesEXT" set_samples(value: u32);
    c"vkCmdSetRasterizerDiscardEnable" set_discard(value: u32);
    c"vkCmdSetConservativeRasterizationModeEXT" set_conservative(value: u32);
    c"vkCmdSetFragmentShadingRateKHR" set_fragment_shading_rate(size: *const VkExtent2D, combiner_ops: *const [u32; 2]) |ink| {
        Some((ink.copy(size, 1), ink.copy(combiner_ops, 1)))
    };
    c"vkCmdSetLineWidth" set_line_width(value: f32);
    c"vkCmdSetQuadMaskPENGVIN" set_quad_mask(mask: u64);

    c"vkCmdResolveImage" resolve_image(from: VkImage, from_layout: VkImageLayout, to: VkImage, to_layout: VkImageLayout, count: u32, regions: *const VkImageResolve) |ink| {
        Some((from, from_layout, to, to_layout, count, ink.copy(regions, count as usize)))
    };
    c"vkCmdClearColorImage" clear_color_image(image: VkImage, layout: VkImageLayout, color: *const VkClearColorValue, count: u32, ranges: *const VkImageSubresourceRange) |ink| {
        Some((image, layout, ink.copy(color, 1), count, ink.copy(ranges, count as usize)))
    };
    c"vkCmdBlitImage2" blit_image(info: *const VkBlitImageInfo2) |ink| {
        let mut info = info.read();
        if !info.pNext.is_null() {
            return None;
        }
        info.pRegions = ink.chained(info.pRegions, info.regionCount as usize)?;
        Some((ink.put(info),))
    };
    c"vkCmdCopyImage2" copy_image(info: *const VkCopyImageInfo2) |ink| {
        let mut info = info.read();
        if !info.pNext.is_null() {
            return None;
        }
        info.pRegions = ink.chained(info.pRegions, info.regionCount as usize)?;
        Some((ink.put(info),))
    };
    c"vkCmdCopyImageToBuffer2" copy_image_to_buffer(info: *const VkCopyImageToBufferInfo2) |ink| {
        let mut info = info.read();
        if !info.pNext.is_null() {
            return None;
        }
        info.pRegions = ink.chained(info.pRegions, info.regionCount as usize)?;
        Some((ink.put(info),))
    };
    c"vkCmdCopyBufferToImage2" copy_buffer_to_image(info: *const VkCopyBufferToImageInfo2) |ink| {
        let mut info = info.read();
        if !info.pNext.is_null() {
            return None;
        }
        info.pRegions = ink.chained(info.pRegions, info.regionCount as usize)?;
        Some((ink.put(info),))
    };
    c"vkCmdCopyMemoryKHR" copy_memory(info: *const VkCopyDeviceMemoryInfo) |ink| {
        let mut info = info.read();
        if !info.pNext.is_null() {
            return None;
        }
        info.regions = ink.chained(info.regions, info.regionCount as usize)?;
        Some((ink.put(info),))
    };
    c"vkCmdCopyMemoryToImageKHR" copy_memory_to_image(info: *const VkCopyDeviceMemoryImageInfo) |ink| {
        let mut info = info.read();
        if !info.pNext.is_null() {
            return None;
        }
        info.regions = ink.chained(info.regions, info.regionCount as usize)?;
        Some((ink.put(info),))
    };
    c"vkCmdCopyImageToMemoryKHR" copy_image_to_memory(info: *const VkCopyDeviceMemoryImageInfo) |ink| {
        let mut info = info.read();
        if !info.pNext.is_null() {
            return None;
        }
        info.regions = ink.chained(info.regions, info.regionCount as usize)?;
        Some((ink.put(info),))
    };
    c"vkCmdUpdateMemoryKHR" update_memory(range: *const VkDeviceAddressRange, flags: u32, size: u64, data: *const c_void) |ink| {
        Some((ink.copy(range, 1), flags, size, ink.copy(data.cast::<u8>(), size as usize).cast()))
    };
    c"vkCmdFillMemoryKHR" fill_memory(range: *const VkDeviceAddressRange, flags: u32, value: u32) |ink| {
        Some((ink.copy(range, 1), flags, value))
    };
    c"vkCmdWriteMarkerToMemoryAMD" write_marker(info: *const VkMemoryMarkerInfo) |ink| { Some((ink.chained(info, 1)?,)) };
    c"vkCmdCopyBuffer" copy_buffer(from: VkBuffer, to: VkBuffer, count: u32, regions: *const VkBufferCopy) |ink| {
        Some((from, to, count, ink.copy(regions, count as usize)))
    };
    c"vkCmdUpdateBuffer" update_buffer(buffer: VkBuffer, offset: VkDeviceSize, size: VkDeviceSize, data: *const c_void) |ink| {
        Some((buffer, offset, size, ink.copy(data.cast::<u8>(), size as usize).cast()))
    };
    c"vkCmdFillBuffer" fill_buffer(buffer: VkBuffer, offset: VkDeviceSize, size: VkDeviceSize, value: u32);

    c"vkCmdBeginQuery" begin_query(pool: VkQueryPool, query: u32, flags: u32);
    c"vkCmdEndQuery" end_query(pool: VkQueryPool, query: u32);
    c"vkCmdResetQueryPool" reset_queries(pool: VkQueryPool, first: u32, count: u32);
    c"vkCmdWriteTimestamp2" write_timestamp(stage: VkFlags64, pool: VkQueryPool, query: u32);
    c"vkCmdCopyQueryPoolResults" copy_queries(pool: VkQueryPool, first: u32, count: u32, to: VkBuffer, offset: VkDeviceSize, stride: VkDeviceSize, flags: VkFlags);
    c"vkCmdCopyQueryPoolResultsToMemoryKHR" copy_queries_to_memory(pool: VkQueryPool, first: u32, count: u32, range: *const VkStridedDeviceAddressRange, flags: u32, results: u32) |ink| {
        Some((pool, first, count, ink.copy(range, 1), flags, results))
    };
    c"vkCmdBeginConditionalRendering2EXT" begin_predicate(info: *const VkConditionalRenderingBeginInfo2) |ink| { Some((ink.chained(info, 1)?,)) };
    c"vkCmdEndConditionalRenderingEXT" end_predicate();

    c"vkCmdBuildAccelerationStructuresKHR" build_structures(count: u32, infos: *const VkAccelerationStructureBuildGeometryInfoKHR, ranges: *const *const VkAccelerationStructureBuildRangeInfoKHR) |_ink| { None };
    c"vkCmdCopyAccelerationStructureKHR" copy_structure(info: *const VkCopyAccelerationStructureInfoKHR) |_ink| { None };
    c"vkCmdWriteAccelerationStructuresPropertiesKHR" write_structures(count: u32, structures: *const VkAccelerationStructureKHR, kind: u32, pool: VkQueryPool, first: u32) |_ink| { None };
}

static BEGIN: AtomicUsize = AtomicUsize::new(0);
static END: AtomicUsize = AtomicUsize::new(0);
static RESET: AtomicUsize = AtomicUsize::new(0);
static SUBMIT: AtomicUsize = AtomicUsize::new(0);
static SCOPE: AtomicUsize = AtomicUsize::new(0);
static SCOPE_DEP: AtomicUsize = AtomicUsize::new(0);

unsafe fn entry<F: Copy>(at: &AtomicUsize) -> F {
    const { assert!(size_of::<F>() == size_of::<usize>()) };
    unsafe { std::mem::transmute_copy(&at.load(Ordering::Relaxed)) }
}

#[inline(always)]
fn laid_as<F: Fn(VkCommandBuffer) + Copy>(tape: &Tape, kind: Kind, run: F) {
    tape.ink().lay(kind, play::<F>, run);
}

unsafe extern "system" fn begin(
    cmd: VkCommandBuffer,
    info: *const VkCommandBufferBeginInfo,
) -> VkResult {
    let real = || unsafe { entry::<PFN_vkBeginCommandBuffer>(&BEGIN) };
    let tape = match on(cmd) {
        On::Driver(cmd) => return unsafe { real()(cmd, info) },
        On::Tape(tape) => tape,
    };
    let kept = unsafe { info.read() };
    if !kept.pNext.is_null() || !kept.pInheritanceInfo.is_null() {
        return unsafe { real()(tape.flush(), info) };
    }
    let kept = tape.ink().put(kept);
    laid_as(tape, Kind::begin, move |cmd| tape.fail(unsafe { real()(cmd, kept) }));
    VK_SUCCESS
}

unsafe extern "system" fn end(cmd: VkCommandBuffer) -> VkResult {
    let real = || unsafe { entry::<PFN_vkEndCommandBuffer>(&END) };
    match on(cmd) {
        On::Driver(cmd) => unsafe { real()(cmd) },
        On::Tape(tape) => {
            laid_as(tape, Kind::end, move |cmd| tape.fail(unsafe { real()(cmd) }));
            tape.close();
            VK_SUCCESS
        }
    }
}

unsafe extern "system" fn reset(cmd: VkCommandBuffer, flags: VkFlags) -> VkResult {
    cancel(cmd);
    unsafe { entry::<PFN_vkResetCommandBuffer>(&RESET)(driver(cmd), flags) }
}

unsafe extern "system" fn submit(
    queue: VkQueue,
    count: u32,
    submits: *const VkSubmitInfo2,
    fence: VkFence,
) -> VkResult {
    let real = unsafe { entry::<PFN_vkQueueSubmit2>(&SUBMIT) };
    let given = if count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(submits, count as usize) }
    };
    let cmds = |s: &VkSubmitInfo2| match s.commandBufferInfoCount {
        0 => &[][..],
        n => unsafe { std::slice::from_raw_parts(s.pCommandBufferInfos, n as usize) },
    };
    if !given
        .iter()
        .flat_map(cmds)
        .any(|info| tape(info.commandBuffer).is_some())
    {
        return unsafe { real(queue, count, submits, fence) };
    }
    let mut infos = SmallVec::<[VkCommandBufferSubmitInfo; 16]>::new();
    for info in given.iter().flat_map(cmds) {
        if let Err(result) = settle([info.commandBuffer]) {
            return result;
        }
        infos.push(VkCommandBufferSubmitInfo {
            commandBuffer: driver(info.commandBuffer),
            ..unsafe { std::ptr::read(info) }
        });
    }
    let mut at = infos.as_ptr();
    let mut raw = SmallVec::<[VkSubmitInfo2; 4]>::new();
    for s in given {
        raw.push(VkSubmitInfo2 {
            pCommandBufferInfos: at,
            ..unsafe { std::ptr::read(s) }
        });
        at = unsafe { at.add(s.commandBufferInfoCount as usize) };
    }
    unsafe { real(queue, count, raw.as_ptr(), fence) }
}

unsafe extern "system" fn scope(cmd: VkCommandBuffer, barrier: *const VkMemoryBarrier2) -> u32 {
    unsafe { entry::<BufferScope>(&SCOPE)(driver(cmd), barrier) }
}

unsafe extern "system" fn scope_dep(cmd: VkCommandBuffer, info: *const VkDependencyInfo) -> u32 {
    unsafe { entry::<BufferScopeDep>(&SCOPE_DEP)(driver(cmd), info) }
}

pub(crate) fn laid<F: Copy>(found: Option<F>, name: &CStr) -> Option<F> {
    const { assert!(size_of::<F>() == size_of::<usize>()) };
    let found = found?;
    let own = match name.to_bytes() {
        b"vkBeginCommandBuffer" => Some((&BEGIN, begin as *const () as usize)),
        b"vkEndCommandBuffer" => Some((&END, end as *const () as usize)),
        b"vkResetCommandBuffer" => Some((&RESET, reset as *const () as usize)),
        b"vkQueueSubmit2" => Some((&SUBMIT, submit as *const () as usize)),
        b"vkCmdBufferScopePENGVIN" => Some((&SCOPE, scope as *const () as usize)),
        b"vkCmdBufferScopeDepPENGVIN" => Some((&SCOPE_DEP, scope_dep as *const () as usize)),
        _ => known(name),
    };
    let Some((real, over)) = own else {
        if name.to_bytes().starts_with(b"vkCmd") {
            MIXED.store(true, Ordering::Relaxed);
        }
        return Some(found);
    };
    let address = unsafe { std::mem::transmute_copy::<F, usize>(&found) };
    if address != over
        && let Err(before) = real.compare_exchange(0, address, Ordering::Relaxed, Ordering::Relaxed)
        && pengvin_probe::target(before) != pengvin_probe::target(address)
    {
        MIXED.store(true, Ordering::Relaxed);
        return Some(found);
    }
    if name == c"vkCmdDrawMeshBatchPENGVIN" {
        KNOWN.store(true, Ordering::Relaxed);
    }
    Some(unsafe { std::mem::transmute_copy::<usize, F>(&over) })
}

pub fn over(cmd: VkCommandBuffer) -> VkCommandBuffer {
    #[cfg(feature = "frame-work")]
    if super::recorded::enabled() {
        return cmd;
    }
    if !KNOWN.load(Ordering::Relaxed) || MIXED.load(Ordering::Relaxed) || cmd == 0 || !crewed() {
        return cmd;
    }
    let spare = TAPES.lock().unwrap_or_else(|e| e.into_inner()).pop();
    let tape = spare.unwrap_or_else(|| {
        Box::leak(Box::new(Tape {
            state: AtomicU32::new(IDLE),
            result: AtomicI32::new(VK_SUCCESS),
            real: AtomicUsize::new(0),
            ink: UnsafeCell::new(Ink::new()),
        }))
    });
    tape.real.store(cmd, Ordering::Relaxed);
    MARK << MARK_AT | std::ptr::from_ref(tape) as usize
}

pub fn give_back(cmd: VkCommandBuffer) {
    if let Some(tape) = tape(cmd) {
        tape.cancel();
        TAPES.lock().unwrap_or_else(|e| e.into_inner()).push(tape);
    }
}

pub fn open(cmd: VkCommandBuffer) {
    if let Some(tape) = tape(cmd) {
        tape.open();
    }
}

pub(crate) fn handle(cmd: VkCommandBuffer) -> VkCommandBuffer {
    tape(cmd).map_or(cmd, Tape::real)
}

pub(crate) fn writes(cmd: VkCommandBuffer) -> bool {
    matches!(on(cmd), On::Tape(_))
}

pub fn cancel(cmd: VkCommandBuffer) {
    if let Some(tape) = tape(cmd) {
        tape.cancel();
    }
}

pub fn driver(cmd: VkCommandBuffer) -> VkCommandBuffer {
    match on(cmd) {
        On::Driver(cmd) => cmd,
        On::Tape(tape) => tape.flush(),
    }
}

#[inline(always)]
pub(crate) fn run<F: Fn(VkCommandBuffer) + Copy>(cmd: VkCommandBuffer, run: F) {
    match on(cmd) {
        On::Driver(cmd) => run(cmd),
        On::Tape(tape) => {
            tape.ink().push(run);
        }
    }
}

type SetTag = unsafe extern "system" fn(VkCommandBuffer, u32);

#[derive(Clone, Copy)]
struct Tag {
    set: SetTag,
    call: *const u32,
}

impl Tag {
    unsafe fn play(op: *const Head, cmd: VkCommandBuffer) {
        let Tag { set, call } = unsafe { (*op.cast::<Op<Tag>>()).run };
        unsafe { set(cmd, *call) };
    }
}

#[inline(always)]
pub(crate) fn tag(cmd: VkCommandBuffer, set: SetTag, call: u32) {
    let tape = match on(cmd) {
        On::Driver(cmd) => return unsafe { set(cmd, call) },
        On::Tape(tape) => tape,
    };
    let ink = tape.ink();
    if !ink.tag.is_null() {
        unsafe { *ink.tag = call };
        return;
    }
    let at = ink.room(size_of::<u32>()).cast::<u32>();
    unsafe { at.write(call) };
    ink.lay(Kind::tag, Tag::play, Tag { set, call: at });
    ink.tag = at;
}

pub fn settle(cmds: impl IntoIterator<Item = VkCommandBuffer> + Clone) -> Result<(), VkResult> {
    for tape in cmds.clone().into_iter().filter_map(tape) {
        let word = tape.state.load(Ordering::Acquire) & !WAITED;
        if word & KIND == QUEUED {
            let _playing = pengvin_probe::span!("vk: tape: played by who sends it");
            tape.try_play(word);
        }
    }
    for tape in cmds.into_iter().filter_map(tape) {
        let word = tape.state.load(Ordering::Acquire) & !WAITED;
        if matches!(word & KIND, QUEUED | PLAYING) {
            let _waiting = pengvin_probe::span!("vk: tape: waited for by who sends it");
            tape.wait(word & !KIND | QUEUED);
        }
        match tape.result.load(Ordering::Relaxed) {
            VK_SUCCESS => {}
            result => return Err(result),
        }
    }
    Ok(())
}

pub fn drain() {
    let live: SmallVec<[(&'static Tape, u32); 32]> = {
        let line = line();
        if line.stopping || line.live.is_empty() {
            return;
        }
        if line.idle > 0 && line.next < line.live.len() {
            BELL.notify_one();
        }
        line.live.iter().copied().collect()
    };
    for (tape, word) in live {
        tape.wait(word);
    }
}

fn crewed() -> bool {
    static CREWED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CREWED.get_or_init(|| {
        for _ in 0..CREW {
            match pengvin_linux::thread::spawn(
                pengvin_linux::thread::Class::Present,
                "pengvin-tape",
                0,
                playing,
            ) {
                Ok(player) => line().crew.push(player),
                Err(error) => {
                    tracing::error!(%error, "could not start a thread that plays recorded lists")
                }
            }
        }
        let crew = line().crew.len();
        if crew != 0 && unsafe { libc::atexit(stop) } != 0 {
            tracing::warn!("the threads that play recorded lists are not stopped at exit");
        }
        tracing::info!(
            crew,
            "lists are recorded on tape and played into the driver by threads of ours"
        );
        crew != 0
    })
}

extern "C" fn stop() {
    let crew = {
        let mut line = line();
        line.stopping = true;
        std::mem::take(&mut line.crew)
    };
    BELL.notify_all();
    for player in crew {
        let _ = player.join();
    }
}

fn playing() {
    crate::topology::pin_background_worker();
    let mut line = line();
    while !line.stopping {
        if let Some(&(tape, word)) = line.live.get(line.next) {
            line.next += 1;
            drop(line);
            {
                let _playing = pengvin_probe::span!("vk: tape: a list is played");
                tape.try_play(word);
            }
            line = self::line();
        } else {
            line.idle += 1;
            line = BELL.wait(line).unwrap_or_else(|e| e.into_inner());
            line.idle -= 1;
        }
    }
}
