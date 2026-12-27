pub(crate) use pengvin_vk::d3d12x::accounts;
pub(crate) use pengvin_vk::d3d12x::usage;
pub(crate) mod backend;
pub(crate) mod barriers;
mod binoculars;
pub mod waves;
mod frame;
mod fog_tiles;
mod reach;
pub(crate) mod bindless_split;
mod buffer_pool;
pub(crate) mod bound;
pub(crate) mod last_binds;
mod reached;
mod standstill;
mod stood;
mod fault;
mod lost;
pub use lost::on_lost_measured;
pub use fault::{on_device_fault, on_fault_note};
pub mod marks;
pub(crate) mod capture;
mod c2;
pub use c2::{SunMaps, configure_sun_maps};
pub mod command_stats;
pub(crate) mod compiler;
mod console_side;
pub(crate) mod crumbs;
pub(crate) mod descriptors;
pub mod dispatch_time;
pub mod pass_time;
pub mod readback_probe;
pub use pengvin_vk::d3d12x::discard_zero;
pub mod draw_probe;
pub(crate) mod draw_state;
pub(crate) mod dxgi;
pub(crate) mod fence;
pub(crate) mod first_use;
mod floating_ui;
pub use floating_ui::{WorldWidget, begin_world_widget, end_world_widget};
pub(crate) mod heap;
pub(crate) mod card_formats;
mod hit_cutouts;
mod imposters;
pub use imposters::world_mip_bias as tree_mip_bias;
pub(crate) mod indirect;
mod light_cache;
pub(crate) mod list;
pub use list::aside;
#[cfg(feature = "frame-work")]
pub use list::{pictures, witness, work};
mod native;
pub(crate) mod object_store;
pub(crate) mod objects;
pub use objects::warm::{frontend as shader_frontend, start as warm_objects};
pub(crate) mod readback;
pub mod loop_cap;
pub use crate::vk::warps::on_told as on_trail;
pub(crate) mod rq_null_tlas;
pub(crate) mod sample_mask;
mod screen_look;
pub(crate) mod screens;
pub mod sky;
pub(crate) mod streamed_textures;
pub(crate) mod host_textures;
pub mod streamed;
pub mod texture_layers;
pub mod texture_override;
pub(crate) mod kernels;
mod warm_plans;
pub(crate) mod pipeline;
pub mod precompile;
pub(crate) mod queue;
pub(crate) mod sends;
pub mod shipped;
pub(crate) mod sync;
pub(crate) mod textures;
pub(crate) mod release_slots;
pub mod pro_shadows;
pub mod sun_rays;
mod rt_shadow_denoise;
pub(crate) mod slot_map;
pub(crate) mod ui_layouts;
pub(crate) mod code_layouts;
mod twins;
pub(crate) mod views;
pub use descriptors::{encode_typed_buffer_vsharp, encode_vertex_buffer_vsharp, staged};

#[cfg(test)]
mod tests;

#[doc(hidden)]
pub use backend::set_compile_concurrency;
#[doc(hidden)]
pub use compiler::{building, compiled, drain_pool, on_urgent_compile, set_pool_workers, title_shaders};
#[doc(hidden)]
pub use pipeline::{
    DumpCompile, DumpStage, PooledPso, census_shipped_stencil_back_masks,
    compile_dump_pso_radv, measure_compute_object, set_translate_only,
    compile_shipped_compute_indices_radv, create_dump_pso,
};

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU64, Ordering};

use crate::object::HRESULT;
pub(crate) use crate::frame::drawn;

pub(crate) const GRAPHICS_FIRST_USER: u32 = 8;
pub(crate) const COMPUTE_FIRST_USER: u32 = 4;
pub(crate) const GRAPHICS_USER_LIMIT: u32 = 32;
pub(crate) const COMPUTE_USER_LIMIT: u32 = 16;
const FORCE_MEMORY_BASED_ABI: u32 = 0x0100_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RootLocation {
    UserSgpr(u32),
    Spill(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RootSlot {
    pub kind: u32,
    pub dwords: u32,
    pub location: RootLocation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UavTableRange {
    pub param: usize,
    pub offset: u32,
    pub count: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RootLayout {
    pub params: Vec<RootSlot>,
    pub uav_tables: Vec<UavTableRange>,
    pub end: u32,
    pub spill_dwords: u32,
    pub memory: bool,
}

pub(crate) fn root_layout(rts0: &[u8], compute: bool) -> Option<RootLayout> {
    use crate::root_signature::{read_u32 as rd_u32, table_ranges, PARAM_32BIT_CONSTANTS, PARAM_DESCRIPTOR_TABLE, RANGE_UAV};

    let version = rd_u32(rts0, 0)?;
    let count = rd_u32(rts0, 4)? as usize;
    let table_at = rd_u32(rts0, 8)? as usize;
    let (mut user, limit) = if compute {
        (COMPUTE_FIRST_USER, COMPUTE_USER_LIMIT)
    } else {
        (GRAPHICS_FIRST_USER, GRAPHICS_USER_LIMIT)
    };
    let memory = rd_u32(rts0, 20).is_some_and(|f| f & FORCE_MEMORY_BASED_ABI != 0);
    if memory {
        user = limit;
    }
    let mut spill = 0u32;
    let mut params = Vec::with_capacity(count.min(128));
    let mut uav_tables = Vec::new();
    for i in 0..count.min(128) {
        let kind = rd_u32(rts0, table_at + 12 * i)?;
        let data = rd_u32(rts0, table_at + 12 * i + 8)? as usize;
        let dwords = match kind {
            PARAM_DESCRIPTOR_TABLE => {
                if let Some(ranges) = table_ranges(rts0, data, version) {
                    let mut running = 0;
                    for r in ranges.take(256).map_while(|r| r) {
                        let offset = match r.offset_in_descriptors_from_table_start {
                            u32::MAX => running,
                            n => n,
                        };
                        let count = r.num_descriptors;
                        if r.range_type == RANGE_UAV && count != 0 {
                            uav_tables.push(UavTableRange { param: i, offset, count });
                        }
                        if count != u32::MAX {
                            running = offset.saturating_add(count);
                        }
                    }
                }
                1
            }
            PARAM_32BIT_CONSTANTS => rd_u32(rts0, data + 8)?,
            _ => 2,
        };
        let location = if dwords <= limit - user {
            let loc = RootLocation::UserSgpr(user);
            user += dwords;
            loc
        } else {
            let loc = RootLocation::Spill(spill);
            spill = spill.checked_add(dwords)?;
            loc
        };
        params.push(RootSlot {
            kind,
            dwords,
            location,
        });
    }
    Some(RootLayout {
        params,
        uav_tables,
        end: user,
        spill_dwords: spill,
        memory,
    })
}

static FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();
static LOST_REASON: AtomicI32 = AtomicI32::new(0);
static GUARDED: AtomicBool = AtomicBool::new(false);
static SHADOW_BATCH: AtomicBool = AtomicBool::new(false);

mod tree_visibility;
pub use tree_visibility::{selected_tree_roots, tree_child_alpha};

pub fn tree_view_frame() -> u32 {
    backend::presents_completed() as u32
}

// Publish the live multiplier and fade end as one snapshot per dispatch.
static TREE_HANDOFF: AtomicU64 = AtomicU64::new(0);

pub fn set_tree_handoff(multiplier: f32, limit: f32) {
    let pair = u64::from(multiplier.to_bits()) | (u64::from(limit.to_bits()) << 32);
    if TREE_HANDOFF.swap(pair, Ordering::Relaxed) != pair {
        tree_visibility::reset();
    }
}

// Shared vertical depth atlas for the enhanced sun shadow presets.
pub const SHADOW_TILE: u32 = 4096;
/// The resolve must undo this projection stretch on normalized depth offsets.
pub const LONG_SHADOW_DEPTH_FACTOR: f32 = 6.;
// Publish the two decisions together so each resolve sees a consistent pair.
static SUN_FIT: AtomicU8 = AtomicU8::new(0);
const OUTER: u8 = 1;
const MIDDLE: u8 = 2;

pub fn set_sun_fit(middle: bool, outer: bool) {
    SUN_FIT.store(u8::from(outer) * OUTER | u8::from(middle) * MIDDLE, Ordering::Relaxed);
}

fn sun_resolve_words(fit: u8) -> [u32; 2] {
    // At low sun the last few metres of enlarged C2 can lack blockers.
    // Reserve 1% of the tile (1.55 m on a 155 m fit) for the extended C3.
    let scale = if fit & OUTER != 0 { LONG_SHADOW_DEPTH_FACTOR.recip() } else { 1.0 };
    let inset = if fit == (OUTER | MIDDLE) {
        pengvin_shader::spirv::SUN_INSET
    } else {
        0.0
    };
    [scale.to_bits(), inset.to_bits()]
}

pub use object_store::filled_beside;
pub fn enable_shadow_batch() {
    list::depth::TABLES.register("shadows-tables");
    list::rows::ROWS.register("rows-color");
    list::rows::LOOSE.register("rows-any-order");
    SHADOW_BATCH.store(true, Ordering::Relaxed);
}

pub(crate) fn on_failure(report: fn(&str) -> !) {
    let _ = FAILURE.set(report);
}

static ON_DEVICE_LOST: std::sync::OnceLock<fn(&str)> = std::sync::OnceLock::new();
static ON_CARD_STOPPED: std::sync::OnceLock<fn(String)> = std::sync::OnceLock::new();

pub fn on_shader_object_cache_opened(report: fn(pengvin_core::bench_stats::ShaderObjectCache)) {
    object_store::on_cache_opened(report);
}

pub fn shader_object_cache() -> Option<pengvin_core::bench_stats::ShaderObjectCache> {
    backend::initialized()?.shader_object_cache()
}

pub fn on_device_lost(tell: fn(&str)) {
    let _ = ON_DEVICE_LOST.set(tell);
}

pub fn on_card_stopped(tell: fn(String)) {
    let _ = ON_CARD_STOPPED.set(tell);
}

const LOSS_REPORT_PATIENCE: std::time::Duration = std::time::Duration::from_secs(1);

static LOSS_REPORT: LossReport = LossReport::new();

/// How far the "gpu loss" thread is, for a thread that crashes meanwhile and would end the process under it.
/// The crashed thread may hold any lock, so it only looks at these.
struct LossReport {
    named: AtomicBool,
    finished: AtomicBool,
}

impl LossReport {
    const fn new() -> Self {
        Self { named: AtomicBool::new(false), finished: AtomicBool::new(false) }
    }

    fn write(&self, report: impl FnOnce()) {
        WRITES_LOSS_REPORT.set(true);
        report();
        self.finished.store(true, Ordering::Release);
    }

    /// What a crash has to add: nothing once the report has named the recent binds, else what `list` says.
    fn names_the_binds_or(&self, list: impl FnOnce() -> Option<String>, patience: std::time::Duration) -> Option<String> {
        let until = std::time::Instant::now() + patience;
        while !self.finished.load(Ordering::Acquire) && !WRITES_LOSS_REPORT.get() && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        if self.named.load(Ordering::Acquire) { None } else { list() }
    }

    /// What the report found, and what the log still needs when it did not finish in time. The process ends soon
    /// after, so a thread that crashed meanwhile may not get to list the binds itself.
    fn found<T>(
        &self,
        done: &std::sync::mpsc::Receiver<T>,
        list: impl FnOnce() -> Option<String>,
        patience: std::time::Duration,
    ) -> (Option<T>, Option<String>) {
        let until = std::time::Instant::now() + patience;
        let found = done.recv_timeout(patience).ok();
        let left = until.saturating_duration_since(std::time::Instant::now());
        if found.is_some() && matches!(done.recv_timeout(left), Err(std::sync::mpsc::RecvTimeoutError::Disconnected)) {
            return (found, None);
        }
        tracing::warn!("device fault: diagnostics did not finish");
        (found, self.names_the_binds_or(list, std::time::Duration::ZERO))
    }
}

thread_local! {
    static WRITES_LOSS_REPORT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cold]
pub(crate) fn report_failure(why: &'static str, device_lost: bool) {
    if LOST_REASON.swap(0x887A_0006_u32 as i32, Ordering::AcqRel) != 0 {
        return;
    }
    loop_cap::report();
    if device_lost {
        marks::lost();
        crate::vk::warps::lost(marks::oldest_programs());
        crate::vk::warps::queue_report(&sync::told_at_loss());
    }
    GUARDED.store(true, Ordering::Release);
    let card = device_lost.then(|| accounts::refresh_budget_sample(std::time::Duration::ZERO));
    let told = card.and_then(|card| ram_side_full(why, card.gtt_used, card.gtt_total, crate::um::card_unreached()));
    let card = card.map(|card| (card, told.is_some()));
    let told = told.as_deref().unwrap_or(why);
    if device_lost && let Some(tell) = ON_DEVICE_LOST.get() {
        tell(told);
    }
    if device_lost && let Some(tell) = ON_CARD_STOPPED.get() {
        tell(sync::stopped_at());
    }
    let (send, done) = std::sync::mpsc::channel();
    let report = move || {
        LOSS_REPORT.write(|| {
            if device_lost {
                lost::measure(fault::operation(why));
            }
            report_diagnostics(why, card, send);
        });
    };
    let _ = std::thread::Builder::new().name("gpu loss".into()).spawn(report);
    let list = || device_lost.then(last_binds::at_crash).flatten();
    let (facts, binds) = LOSS_REPORT.found(&done, list, LOSS_REPORT_PATIENCE);
    if let Some(binds) = binds {
        tracing::error!(why, "device fault: {binds}");
    }
    if device_lost && fault::enabled() {
        fault::tell(&facts.unwrap_or_else(|| fault::unfinished(why, card)));
    }
    if let Some(f) = FAILURE.get() {
        f(told);
    }
    tracing::error!(why = told, "d3d12x device failure");
}

/// [`report_failure`] for a thread that would end the process itself after a device loss: when another thread is
/// already writing the report, this waits for it, so that thread can end the title.
#[cold]
pub(crate) fn report_loss(why: &'static str) {
    let until = std::time::Instant::now() + LOSS_REPORT_PATIENCE;
    report_failure(why, true);
    if let Some(binds) = at_crash() {
        tracing::error!(why, "device fault: {binds}");
    }
    std::thread::sleep(until.saturating_duration_since(std::time::Instant::now()));
}

/// The words a device loss carries when the kernel's RAM side for the card was full; the launcher looks for them.
pub const RAM_SIDE_FULL: &str = "the GPU ran out of system RAM it may use";

/// What a device loss says when the kernel's RAM side for the card was full: amdgpu then refuses command
/// submissions ("Not enough memory for command submission") and the driver reports the device lost.
fn ram_side_full(why: &str, used: u64, cap: u64, card_unreached: bool) -> Option<String> {
    const FULL_WITHIN: u64 = 256 << 20;
    if cap == 0 || cap.saturating_sub(used) >= FULL_WITHIN {
        return None;
    }
    let (used, cap) = (accounts::mb(used), accounts::mb(cap));
    let hint = if card_unreached {
        "resizable BAR is off, so the title's memory lives there: turn on Above 4G Decoding and Re-Size BAR in the BIOS, \
         with CSM off"
    } else {
        "close other programs using the GPU and try again"
    };
    Some(format!("{why}: {RAM_SIDE_FULL} ({used} of {cap} MB); {hint}"))
}

fn report_diagnostics(
    why: &str,
    card: Option<(accounts::BudgetSample, bool)>,
    send: std::sync::mpsc::Sender<pengvin_core::diagnostics::gpu::Title>,
) {
    use pengvin_core::diagnostics::gpu::{Owner, Resources, State};
    let device_lost = card.is_some();
    let mut title = fault::unfinished(why, card);
    let mut found = Resources::default();
    let faults = if device_lost { crate::vk::context::report_device_fault(&mut title.vulkan, fault::note) } else { Vec::new() };
    if device_lost {
        lost::faults();
    }
    let looked = !faults.is_empty();
    for (index, reported, precision, alias) in faults {
        let (at, len) = crate::vk::context::fault_window(reported, precision);
        if let Some(alias) = alias {
            tracing::error!(address = format_args!("{reported:#x}"), ?alias, "device fault: looking up where the scalar load meant to read");
        }
        match crate::host_rt::report_fault(at, len) {
            Some(owners) => owners.into_iter().for_each(|owner| found.overlap(index, owner, State::Live, None)),
            None => found.unchecked(Owner::RayTracingBuffer),
        }
        let owners = textures::owners_of(at, len);
        let gone = crate::vk::image::let_go_over(at, len);
        let blocks = crate::vk::memory::whose(at, len);
        let range = format!("{at:#x}..={:#x}", at + (len - 1));
        if owners.is_none() {
            found.unchecked(Owner::Texture);
            tracing::error!(address = format_args!("{reported:#x}"), %range, "device fault: the texture store is held by another thread, our images not looked at");
        }
        if gone.is_none() {
            found.unchecked(Owner::ImageMemory);
            tracing::error!(address = format_args!("{reported:#x}"), %range, "device fault: the ring of image memory let go is held by another thread, not looked at");
        }
        let (textures_looked, ring_looked) = (owners.is_some(), gone.is_some());
        let (owners, gone) = (owners.unwrap_or_default(), gone.unwrap_or_default());
        for owner in &owners {
            found.overlap(index, owner.owner, owner.state, None);
            tracing::error!(address = format_args!("{reported:#x}"), %range, %owner, "device fault: one of our images overlaps the possible fault range now");
        }
        for what in &gone {
            let state = if what.destroyed { State::Destroyed } else { State::LetGo };
            found.overlap(index, Owner::ImageMemory, state, Some(what.frames_since));
            tracing::error!(address = format_args!("{reported:#x}"), %range, %what, "device fault: image memory let go recently overlaps the possible fault range");
        }
        for block in &blocks {
            match block {
                crate::vk::memory::Whose::Live(block) => {
                    found.overlap(index, block.owner, if block.in_use { State::Live } else { State::LiveFree }, None)
                }
                crate::vk::memory::Whose::Freed(block) => found.overlap(index, block.owner, State::Freed, block.frames_since),
                crate::vk::memory::Whose::Skipped(block) => found.unchecked(block.owner),
            }
            match block {
                crate::vk::memory::Whose::Live(block) => tracing::error!(
                    address = format_args!("{reported:#x}"),
                    %range,
                    %block,
                    "device fault: a block of our heaps overlaps the possible fault range now"
                ),
                crate::vk::memory::Whose::Freed(block) => tracing::error!(
                    address = format_args!("{reported:#x}"),
                    %range,
                    %block,
                    "device fault: a block of our heaps given back recently overlapped the possible fault range"
                ),
                crate::vk::memory::Whose::Skipped(what) => tracing::error!(
                    address = format_args!("{reported:#x}"),
                    %range,
                    %what,
                    "device fault: a part of our heaps was not looked at"
                ),
            }
        }
        let looked = textures_looked && ring_looked;
        if looked && owners.is_empty() && gone.is_empty() && blocks.is_empty() {
            tracing::error!(
                address = format_args!("{reported:#x}"),
                %range,
                "device fault: no memory of ours overlaps the possible fault range now, and none given back recently did"
            );
        }
    }
    if device_lost {
        if fault::enabled() {
            title.execution = Some(fault::execution());
            if let Some(memory) = &mut title.memory {
                memory.budget = fault::budget();
            }
        }
        title.shaders = last_binds::tell("device fault", why);
        reached::tell();
        LOSS_REPORT.named.store(true, Ordering::Release);
    }
    title.resources = looked.then_some(found);
    title.finished = true;
    let _ = send.send(title);
    crate::host_rt::run_ends();
    accounts::tell(AT_DEVICE_LOSS);
}

const FREEZE_REPORT_PATIENCE: std::time::Duration = std::time::Duration::from_secs(1);
static TITLE_FROZE: AtomicBool = AtomicBool::new(false);

pub fn title_froze() {
    if lost().is_none() {
        let _ = std::thread::Builder::new().name("card stopped".into()).spawn(|| {
            if let Some(tell) = ON_CARD_STOPPED.get() {
                tell(sync::stopped_at());
            }
            lost::measure(pengvin_core::diagnostics::gpu::Operation::Other);
        });
    }
    if !fault::enabled() || lost().is_some() || TITLE_FROZE.swap(true, Ordering::AcqRel) {
        return;
    }
    let (send, done) = std::sync::mpsc::channel();
    let look = move || {
        let _ = send.send(fault::frozen());
    };
    let _ = std::thread::Builder::new().name("title froze".into()).spawn(look);
    match done.recv_timeout(FREEZE_REPORT_PATIENCE) {
        Ok(title) => fault::tell(&title),
        Err(_) => tracing::warn!("title froze: what the card had left was not read in time"),
    }
}

pub(crate) fn card_moves() {
    TITLE_FROZE.store(false, Ordering::Release);
    if fault::enabled() && lost().is_none() {
        fault::tell(&Default::default());
    }
}

pub use crate::AT_DEVICE_LOSS;

pub fn at_crash() -> Option<String> {
    match lost() {
        Some(_) => LOSS_REPORT.names_the_binds_or(last_binds::at_crash, LOSS_REPORT_PATIENCE),
        None => last_binds::at_crash(),
    }
}

pub(crate) fn lost() -> Option<HRESULT> {
    let hr = LOST_REASON.load(Ordering::Acquire);
    (hr != 0).then_some(hr)
}

pub(crate) fn guarded() -> bool {
    GUARDED.load(Ordering::Acquire)
}

pub(crate) fn ready() -> Result<(), String> {
    backend::ready()
}

pub(crate) const fn device_methods(mut f: [*const (); 160]) -> [*const (); 160] {
    f[8] = queue::create as *const ();
    f[9] = list::create_allocator as *const ();
    f[10] = pipeline::create_graphics as *const ();
    f[11] = pipeline::create_compute as *const ();
    f[12] = list::create_list as *const ();
    f[14] = heap::create_heap as *const ();
    f[15] = heap::increment_size as *const ();
    f[17] = views::create_cbv as *const ();
    f[18] = views::create_srv as *const ();
    f[19] = views::create_uav as *const ();
    f[20] = views::create_rtv as *const ();
    f[21] = views::create_dsv as *const ();
    f[22] = views::create_sampler as *const ();
    f[23] = heap::copy as *const ();
    f[24] = heap::copy_simple as *const ();
    f[36] = fence::create as *const ();
    f[48] = queue::create_x as *const ();
    f[55] = pipeline::create_derived as *const ();
    f[57] = pipeline::create_native_graphics as *const ();
    f[61] = views::create_sampler_x as *const ();
    f[62] = pipeline::create_compute_x as *const ();
    f[67] = pipeline::create_native_compute as *const ();
    f[70] = views::create_placed_srv as *const ();
    f[71] = views::create_placed_uav as *const ();
    f[73] = list::create_list_x as *const ();
    f[86] = pipeline::create_stream as *const ();
    f[93] = pipeline::create_state_object as *const ();
    f
}
