//! Audit of `villain-wear-render.txt`: every key the code reads (`KNOWN_KEYS`), a typo finder over them
//! (`unknown_keys`, logged at start), and tests that the shipped release defaults (`../release-render.txt`, copied
//! by tools/release-pengvin.sh) carry no dev / diagnostic behaviour and that a missing, empty or garbled file
//! falls back to the code defaults. Villain Wear never writes this file (it is the owner's hand-edited config, and
//! `install-data.sh` keeps an existing one), so there is no save path that could drop comments or unknown lines.
//! Std only. Keep `KNOWN_KEYS` in step with the readers when a key is added.

/// Every key of villain-wear-render.txt that some reader in this crate (or cac-core / cac-body-pure) looks up.
pub const KNOWN_KEYS: &[&str] = &[
    "add_items", "anim_unfreeze", "anim_wheel", "anim_wheel_key", "anim_wheel_mode", "anim_wheel_pad", "anims_file",
    "appearance", "auto_hide", "body_shape", "card_capture", "card_capture_all_variations", "card_capture_dir", "card_capture_facing_turn_deg",
    "card_capture_fast", "card_capture_idle_s", "card_capture_ignore_input", "card_capture_only", "card_capture_order",
    "card_capture_prefetch", "card_capture_retake", "card_capture_retake_since", "card_capture_salon", "card_capture_session",
    "card_capture_settle_ms", "card_capture_skip", "card_capture_slow_time_scale", "card_capture_stream_check",
    "card_capture_target", "character_hooks", "eye_tint_scope", "face_sculpt", "frame_hook", "frame_work",
    "fur_capture", "furry_aggro", "furry_aggro_radius_m", "furry_aggro_source", "furry_aggro_task", "furry_hostility",
    "furry_hostility_armed", "furry_hostility_npc", "furry_hostility_npc_radius_m", "furry_hostility_police",
    "furry_hostility_police_radius_m", "furry_hostility_star", "furry_hostility_unverified", "gate_feed",
    "hair_colour", "hold_exposure", "jiggle", "look_swap", "mask_vignette", "mask_vignette_mesh",
    "mask_vignette_strength", "menu_block_calls", "menu_block_notifications", "menu_calm", "menu_do_not_disturb",
    "mesh_patch", "mesh_patch_clamp_mm", "mesh_patch_header", "mesh_patch_strands", "minimap_zoom", "mode",
    "model_swap", "nails_pose", "native_trace", "native_trace_rate", "native_trace_set", "noon", "noon_hour", "npc_items",
    "pack_hold", "parlor_model", "phone_diag", "photo_fade", "photo_heading", "photo_spot", "photo_stream_ms",
    "photo_weather", "preview_copy", "preview_copy_keep", "preview_dress", "preview_dress_single", "probe",
    "probe_capture", "probe_capture_dir", "probe_e0", "probe_e0_items", "probe_force_save", "probe_hat", "probe_hat_alt_item",
    "probe_hat_alt_model", "probe_hat_hold", "probe_hat_item", "probe_hat_lod", "probe_hat_model", "probe_hat_pack",
    "probe_hat_request_flag", "probe_scene", "probe_takeover", "protag_swap", "recolor_fur", "recolor_fur_hold_ms",
    "recolor_fur_index", "recolor_fur_items", "recolor_fur_zones", "recolor_item", "recolor_test", "script_host",
    "script_host_skip", "section_cam", "shop_cam_log", "skin_tone", "strand_zones", "studio_adapter", "studio_ui",
    "takeover_cycle_s", "takeover_items", "texture_override", "tint_test", "tint_test_value", "tint_test_view",
    "world_freeze", "world_freeze_time_scale",
];

/// The `key = value` lines (comments stripped, `#` starts one) whose key no reader knows: typos or keys of an older
/// build. Each is (1-based line number, key as written). Case-insensitive like the readers.
pub fn unknown_keys(text: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("");
        let Some((k, _)) = line.split_once('=') else { continue };
        let k = k.trim();
        if !k.is_empty() && !KNOWN_KEYS.iter().any(|n| n.eq_ignore_ascii_case(k)) {
            out.push((i + 1, k.to_string()));
        }
    }
    out
}
