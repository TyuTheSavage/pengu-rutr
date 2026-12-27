pub use rico::prompts;
pub mod hooks;
pub mod pager;

pub const RETAIL_BLAKE3: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

pub const RETAIL_KEY_PROMPTS: prompts::HookOffsets = prompts::HookOffsets {
    movie_address_builder: prompts::PointerOffset(0x62f_3388),
    string_assign: prompts::CodeOffset(0xeb_ba60),
};

pub use hooks::{SupportedBuild, identify};

mod pad_speaker;
mod sony_pad;
mod vehicle_notch;
pub mod archives;
pub mod async_job_pool;
pub mod at_pool;
pub mod ccd_pair_lookup;
pub mod console_preset;
pub mod constant_heap;
pub mod cull_area;
pub mod entity_components;
pub mod entity_lookup;
pub mod event_pool;
pub mod fast_turn;
pub mod fence_polls;
pub mod first_person;
pub mod frame_rate;
pub mod gate_store;
pub mod graphics_settings;
pub mod haptics;
pub mod hdr_calibration;
pub mod job_workers;
pub mod leg_ik_bound;
pub mod main_heap;
pub mod mips;
pub mod model_lists;
pub mod native_pause;
pub mod pad_effects;
pub mod page_transitions;
pub mod phone_exposure;
pub mod photo_flash;
pub mod rain;
pub mod rainrange;
pub mod raw_reflections;
pub mod ray_instances;
pub mod recording_threads;
pub mod pool_sizes;
pub mod render_phases;
pub mod resolution;
pub mod resource_pointers;
pub mod rt_local_shadows;
pub mod scene_pool;
pub mod scene_tables;
pub mod script_heap;
pub mod script_shutdown_gc;
pub mod secmo_colliders;
pub mod skeleton_bone_lookup;
pub mod spin_fixes;
pub mod table_copies;
pub mod task_delete_sync;
pub mod title_frees;
pub mod transient_pages;
pub mod tupdate;
pub mod ultrawide;
pub mod vehicle_lod_distances;
pub mod vehicle_pool;
pub mod watchdog;
pub mod water_order;
pub mod weather;
pub mod world_clear_sync;
pub mod x3d_fixes;

pub fn rico_image(base: usize, info: &pengvin_pe::ImageInfo) -> rico::image::Image {
    const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
    let sections = info
        .sections
        .iter()
        .map(|s| rico::image::Section {
            rva: s.rva..s.rva.saturating_add(s.virtual_size),
            code: s.characteristics & SCN_MEM_EXECUTE != 0,
        })
        .collect();
    rico::image::Image::new(base, info.size_of_image, sections)
}

pub fn access_fault(at: usize, address: usize, gpr: &[u64; 16]) -> Vec<String> {
    let mut lines = script_heap::explain(at, address, gpr);
    lines.extend(model_lists::explain(at, address, gpr));
    lines.extend(vehicle_pool::explain(at, address, gpr));
    lines
}

pub mod settings;
