#![recursion_limit = "256"]

use pengvin_vk::vk::shader_words;

macro_rules! programs {
    ($vis:vis enum $kind:ident in $folder:literal;
     $($(#[$doc:meta])* pub const $key:ident: $ty:ty = $value:expr;)*
     => $($name:ident($source:literal, $label:literal $(, $flag:literal)*),)*) => {
        $($(#[$doc])* $vis const $key: $ty = $value;)*

        #[cfg_attr(feature = "frame-work", derive(serde::Serialize, serde::Deserialize))]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        $vis enum $kind { $($name,)* }

        impl $kind {
            const ALL: &'static [Self] = &[$(Self::$name,)*];

            fn module(self) -> (Vec<u32>, &'static str) {
                match self {
                    $(Self::$name => {
                        let bytes = include_bytes!(concat!(env!("OUT_DIR"), "/", stringify!($name), ".raw.spv"));
                        (crate::shader_words(bytes), $label)
                    },)*
                }
            }
        }
    };
}

#[cfg(test)]
fn compile_glsl(stage: &str, source: &str) -> Vec<u32> {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join(format!("shader.{stage}"));
    let binary = dir.path().join("shader.spv");
    std::fs::write(&input, source).unwrap();
    let result = std::process::Command::new("glslangValidator")
        .args(["-V", "--target-env", "vulkan1.3", "-o"])
        .arg(&binary)
        .arg(&input)
        .output()
        .unwrap();
    assert!(result.status.success(), "{result:?}");
    crate::vk::shader_words(&std::fs::read(binary).unwrap())
}

pub use pengvin_vk::console;
pub(crate) use pengvin_vk::console_side;
pub mod d3d12x;
pub use pengvin_vk::footprint;
pub mod device;
pub mod external;
pub(crate) use pengvin_vk::fast_hash;
pub use pengvin_vk::frame;
pub use pengvin_vk::frame_cost;
pub mod host_rt;
pub(crate) mod host_thread;
pub use pengvin_vk::hud;
pub use pengvin_vk::light;
pub use pengvin_vk::layers;
pub use pengvin_vk::layers::ExternalFrame;
pub use pengvin_vk::object;
pub use pengvin_vk::pacing;
pub use pengvin_vk::topology;
pub use pengvin_vk::upscaler;
pub use pengvin_vk::vk;
pub mod replay;
pub use d3d12x::textures::{
    held as texture_held, held_bytes as texture_held_bytes,
    in_sync as texture_in_sync,
    stamp as texture_stamp, page_landed as texture_page_landed,
    pages_mapped as texture_pages_mapped,
    pages_mapped_later as texture_pages_mapped_later, read as texture_read,
    fill as title_fill, rewritten as texture_rewritten, write as texture_write,
    notify_unmapped as texture_unmapped,
};
pub use um::rewritten_all_views;
pub use d3d12x::streamed;
pub(crate) mod query;
pub mod resource;
pub mod rt_shadow_unpack;
pub use pengvin_vk::settings;
pub mod screens;
mod shot;
pub mod card_grab;
pub mod splash;
pub(crate) mod splash_font;
pub(crate) mod splash_layout;
pub mod root;
pub(crate) use pengvin_vk::root_signature;
pub mod mapping_record;
pub(crate) mod signature;
use pengvin_vk::cpu_only;
pub use pengvin_vk::gpu_only;
pub use pengvin_vk::um;
pub mod pager_vram;

mod clock;

pub fn program_names(game: &std::path::Path) -> Result<Vec<(u64, String)>, String> {
    d3d12x::shipped::program_names(game)
}

pub fn probe_boundaries(namer: &dyn Fn(usize) -> Option<String>) {
    macro_rules! tables {
        ($($label:literal => $table:path),* $(,)?) => {
            $(
                // SAFETY: a table of ours, patched before the title holds any object.
                unsafe {
                    pengvin_probe::wrap_table(pengvin_probe::Boundary::D3d12x, $label, $table.0.as_ptr(), $table.0.len(), namer)
                };
            )*
        };
    }
    if !pengvin_probe::attached() {
        return;
    }
    tables!(
        "d3d12x.device" => device::FUNCTIONS,
        "d3d12x.list" => d3d12x::list::FUNCTIONS,
        "d3d12x.list" => d3d12x::list::NEWER_FUNCTIONS,
        "d3d12x.allocator" => d3d12x::list::ALLOCATOR_FUNCTIONS,
        "d3d12x.queue" => d3d12x::queue::FUNCTIONS,
        "d3d12x.queue" => d3d12x::queue::NEWER_FUNCTIONS,
        "d3d12x.fence" => d3d12x::fence::FENCE_FUNCTIONS,
        "d3d12x.heap" => d3d12x::heap::HEAP_FUNCTIONS,
        "d3d12x.pipeline" => d3d12x::pipeline::PIPELINE_FUNCTIONS,
        "d3d12x.state_object" => d3d12x::pipeline::STATE_OBJECT_FUNCTIONS,
        "d3d12x.dxgi_device" => d3d12x::dxgi::DEVICE_FUNCTIONS,
        "d3d12x.dxgi_adapter" => d3d12x::dxgi::ADAPTER_FUNCTIONS,
        "d3d12x.dxgi_factory" => d3d12x::dxgi::FACTORY_FUNCTIONS,
        "d3d12x.dxgi_output" => d3d12x::dxgi::OUTPUT_FUNCTIONS,
        "d3d12x.query_heap" => query::FUNCTIONS,
        "d3d12x.memory_heap" => resource::HEAP_FUNCTIONS,
        "d3d12x.resource" => resource::RESOURCE_FUNCTIONS,
        "d3d12x.blob" => root::BLOB_FUNCTIONS,
        "d3d12x.deserializer" => root::DESERIALIZER_FUNCTIONS,
        "d3d12x.versioned_deserializer" => root::VERSIONED_DESERIALIZER_FUNCTIONS,
        "d3d12x.root_signature" => root::FUNCTIONS,
        "d3d12x.command_signature" => signature::FUNCTIONS,
    );
}

pub fn on_failure(report: fn(&str) -> !) {
    d3d12x::on_failure(report);
}

pub fn title_memory_off_limits() -> Option<String> {
    d3d12x::lost().map(|why| format!("our device was lost or the run was stopped ({:#010x})", why as u32))
}

pub fn set_table_drain(drain: fn(), issued: fn() -> u64) {
    d3d12x::slot_map::set_table_drain(drain, issued);
}

pub type TableCopyHold = fn(u64, &mut dyn FnMut() -> Option<bool>) -> Option<bool>;

pub type TableCopyBatch = fn(&mut dyn FnMut());

pub fn set_table_copy_hold(hold: TableCopyHold, batch: TableCopyBatch) {
    d3d12x::slot_map::set_table_copy_hold(hold, batch);
}

/// A table scan over a pool: its start and end, what marks a write and what ends the scan.
pub type PoolTableScan = fn(u64, u64, fn(u64), fn());

pub fn set_pool_table_scan(scan: PoolTableScan, ahead: PoolTableScan) {
    d3d12x::bindless_split::set_pool_table_scan(scan, ahead);
}

pub fn scan_table_writes_ahead() {
    d3d12x::bindless_split::scan_table_writes_ahead();
}

pub use pengvin_vk::{AT_DEVICE_LOSS, frame_generation_running, generated_frames};

pub fn lowest_descriptor_heap() -> usize {
    if d3d12x::descriptors::mirror::is_open() { pengvin_vk::vk::native_heap::LOWEST_HEAP } else { 0 }
}

pub fn set_xmem_teller(tell: fn(&str)) {
    d3d12x::accounts::set_xmem_teller(tell);
}

pub fn start_memory_accounts() -> std::io::Result<impl Drop> {
    d3d12x::accounts::start()
}

pub fn start_marks() -> impl Drop {
    d3d12x::marks::start()
}

pub use d3d12x::accounts::{device_budget, device_generation, device_pci_pdev, device_vendor_id, nvk_page_bytes, refresh_budget};

pub fn start_slot_map() {
    d3d12x::list::boxes::register();
    d3d12x::barriers::register_cuts();
    d3d12x::slot_map::start();
}

pub fn slot_sources_seen(frees: bool, tables: bool) {
    d3d12x::slot_map::set_sources_seen(frees, tables);
}

pub extern "win64" fn title_freed(slot: u64) {
    d3d12x::slot_map::title_freed(slot);
}

pub extern "win64" fn title_fence_polled(address: u64, target: u64) -> bool {
    d3d12x::fence::wait_polled(address, target)
}

/// It takes no lock of the queue order and spawns nothing.
pub extern "win64" fn title_stored(at: u64, value: u64, init: bool) {
    d3d12x::queue::title_stored(at, value, init);
}

pub fn plain_descriptors_by_sign() -> bool {
    d3d12x::slot_map::plain_by_sign()
}

pub fn begin_table_drain() -> u64 {
    d3d12x::slot_map::begin_table_drain()
}

pub fn table_copies_compact(
    copies: &[(u64, [u32; 8])],
    plain: &[u64],
    lost: u64,
    next: u64,
    prev_epoch: u64,
    stragglers: &[u64],
) {
    d3d12x::slot_map::table_copied_compact(copies, plain, lost, next, prev_epoch, stragglers);
}

pub fn frames_begun() -> u64 {
    frame::current()
}

pub fn close_compile_window() {
    d3d12x::compiler::close_window();
}

pub fn presents() -> u64 {
    d3d12x::backend::presents_completed()
}

pub fn switch_frame_generation(on: bool) {
    vk::framegen::switch(on);
}

pub fn frame_generation_can_run() -> bool {
    vk::framegen::can_stand()
}

/// Whether the card offers AMD Anti-Lag 2 (`VK_AMD_anti_lag`): it is enabled then, and the menu switches to it live.
pub fn anti_lag_offered() -> bool {
    vk::anti_lag::offered()
}

pub fn reflex_offered() -> bool {
    vk::reflex::offered()
}
